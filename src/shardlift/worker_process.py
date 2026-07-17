"""Production child-process entry point for one ShardLift worker rank."""

from __future__ import annotations

import argparse
import os
import sys
import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import NoReturn

# PyTorch probes for an optional NumPy bridge while importing. ShardLift's worker
# protocol deliberately has no NumPy dependency, so this one upstream warning is
# expected and must not contaminate otherwise-empty child-process stderr evidence.
warnings.filterwarnings(
    "ignore",
    message=r"Failed to initialize NumPy: No module named 'numpy'.*",
    category=UserWarning,
    module=r"torch\..*",
)

from shardlift.fashion_mnist import load_fashion_mnist  # noqa: E402
from shardlift.ledger import GLOBAL_BATCH_SIZE  # noqa: E402
from shardlift.step_faults import (  # noqa: E402
    MAX_STEP_FAULT_TIMEOUT_SECONDS,
    StepFaultControl,
)
from shardlift.worker_session import (  # noqa: E402
    MAX_WORKER_SESSION_CONFIG_BYTES,
    WorkerSessionConfig,
    WorkerSessionConfigError,
    run_connected_worker,
)
from shardlift.workload import MAX_RUN_SEED, FashionMNISTWorkload  # noqa: E402

EXIT_SUCCESS = 0
EXIT_RUNTIME_FAILURE = 1
EXIT_USAGE_ERROR = 2
MAX_STDERR_BYTES = 512
_MAX_CONFIG_HEX_CHARACTERS = 2 * MAX_WORKER_SESSION_CONFIG_BYTES
_MAX_CONTROL_FILE_DESCRIPTOR = (1 << 31) - 1
_STEP_FAULT_CONTROL_OPTION = "--step-fault-control-fd"


class WorkerProcessUsageError(ValueError):
    """The production worker command line is incomplete or invalid."""


class _WorkerArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        raise WorkerProcessUsageError(message)


def _parser() -> _WorkerArgumentParser:
    parser = _WorkerArgumentParser(
        prog="python -m shardlift.worker_process",
        description="Run one credential-fenced ShardLift worker process.",
        allow_abbrev=False,
    )
    parser.add_argument(
        "--session-config-hex",
        required=True,
        help="lowercase hex of WorkerSessionConfig.encode()",
    )
    parser.add_argument(
        "--cache-directory",
        required=True,
        help="absolute cache directory for the pinned Fashion-MNIST resources",
    )
    parser.add_argument(
        "--subset-count",
        required=True,
        help=f"positive Fashion-MNIST train subset size, divisible by {GLOBAL_BATCH_SIZE}",
    )
    parser.add_argument(
        "--run-seed",
        required=True,
        help="non-negative decimal data-ledger permutation seed",
    )
    parser.add_argument(
        _STEP_FAULT_CONTROL_OPTION,
        required=False,
        help="inherited connected AF_UNIX SOCK_SEQPACKET control descriptor",
    )
    return parser


def _session_config(encoded_hex: str) -> WorkerSessionConfig:
    if (
        not encoded_hex
        or len(encoded_hex) > _MAX_CONFIG_HEX_CHARACTERS
        or len(encoded_hex) % 2 != 0
        or any(character not in "0123456789abcdef" for character in encoded_hex)
    ):
        raise WorkerProcessUsageError("session config must be bounded lowercase hexadecimal")
    try:
        return WorkerSessionConfig.decode(bytes.fromhex(encoded_hex))
    except WorkerSessionConfigError as error:
        raise WorkerProcessUsageError("session config is invalid") from error


def _absolute_cache_directory(raw: str) -> Path:
    if not raw or "\0" in raw:
        raise WorkerProcessUsageError("cache directory must be a non-empty path")
    candidate = Path(raw)
    if not candidate.is_absolute():
        raise WorkerProcessUsageError("cache directory must be absolute")
    if ".." in candidate.parts or str(candidate) != raw:
        raise WorkerProcessUsageError("cache directory must use an exact normalized spelling")
    return candidate


def _decimal_integer(
    raw: str,
    *,
    name: str,
    minimum: int,
    maximum: int,
) -> int:
    if raw == "0":
        value = 0
    elif (
        raw
        and len(raw) <= len(str(maximum))
        and raw.isascii()
        and raw.isdecimal()
        and raw[0] != "0"
    ):
        value = int(raw)
    else:
        raise WorkerProcessUsageError(f"{name} must use canonical non-negative decimal spelling")
    if not minimum <= value <= maximum:
        raise WorkerProcessUsageError(f"{name} is outside its permitted range")
    return value


def _emit_stderr(message: str) -> None:
    prefix = "shardlift-worker: "
    sanitized = message.replace("\r", " ").replace("\n", " ")
    encoded = (prefix + sanitized + "\n").encode("utf-8", errors="replace")
    if len(encoded) > MAX_STDERR_BYTES:
        encoded = encoded[: MAX_STDERR_BYTES - 1]
        encoded = encoded.decode("utf-8", errors="ignore").encode("utf-8") + b"\n"
    sys.stderr.write(encoded.decode("utf-8", errors="strict"))


def _closed_arguments(argv: Sequence[str] | None) -> list[str]:
    raw_arguments = list(sys.argv[1:] if argv is None else argv)
    if any(type(argument) is not str for argument in raw_arguments):
        raise WorkerProcessUsageError("worker arguments must be exact strings")
    occurrences = 0
    for argument in raw_arguments:
        if argument == _STEP_FAULT_CONTROL_OPTION:
            occurrences += 1
        elif argument.startswith(f"{_STEP_FAULT_CONTROL_OPTION}="):
            raise WorkerProcessUsageError(
                "step fault control fd must use the separate exact argument form"
            )
    if occurrences > 1:
        raise WorkerProcessUsageError("step fault control fd must occur at most once")
    return raw_arguments


def _optional_control_fd(raw: str | None) -> int | None:
    if raw is None:
        return None
    return _decimal_integer(
        raw,
        name="step_fault_control_fd",
        minimum=3,
        maximum=_MAX_CONTROL_FILE_DESCRIPTOR,
    )


def _adopt_control_fd(
    file_descriptor: int,
    *,
    timeout_seconds: float,
) -> StepFaultControl:
    if timeout_seconds > MAX_STEP_FAULT_TIMEOUT_SECONDS:
        try:
            os.close(file_descriptor)
        except OSError:
            pass
        raise _WorkerSessionFailure
    return StepFaultControl.adopt(
        file_descriptor,
        timeout_seconds=timeout_seconds,
    )


class _PinnedDatasetLoadFailure(RuntimeError):
    pass


class _SubsetCountExceedsDataset(ValueError):
    pass


class _WorkerSessionFailure(RuntimeError):
    pass


def _execute_worker(
    *,
    config: WorkerSessionConfig,
    cache_directory: Path,
    subset_count: int,
    run_seed: int,
    step_fault_control: StepFaultControl | None,
) -> None:
    try:
        dataset = load_fashion_mnist(cache_directory)
        train_count = dataset.train.count
    except Exception as error:
        raise _PinnedDatasetLoadFailure from error

    if subset_count > train_count:
        raise _SubsetCountExceedsDataset

    try:
        workload = FashionMNISTWorkload(
            dataset.train,
            tuple(range(subset_count)),
            run_seed=run_seed,
            model_seed=config.model_seed,
            source_commit=dataset.source_commit,
        )
        if step_fault_control is None:
            run_connected_worker(config, workload)
        else:
            run_connected_worker(
                config,
                workload,
                step_fault_control=step_fault_control,
            )
    except Exception as error:
        raise _WorkerSessionFailure from error


def main(argv: Sequence[str] | None = None) -> int:
    """Run the production worker, returning bounded conventional process codes."""
    try:
        arguments = _parser().parse_args(_closed_arguments(argv))
        config = _session_config(arguments.session_config_hex)
        cache_directory = _absolute_cache_directory(arguments.cache_directory)
        subset_count = _decimal_integer(
            arguments.subset_count,
            name="subset_count",
            minimum=1,
            maximum=MAX_RUN_SEED,
        )
        if subset_count % GLOBAL_BATCH_SIZE != 0:
            raise WorkerProcessUsageError(f"subset_count must be divisible by {GLOBAL_BATCH_SIZE}")
        run_seed = _decimal_integer(
            arguments.run_seed,
            name="run_seed",
            minimum=0,
            maximum=MAX_RUN_SEED,
        )
        step_fault_control_fd = _optional_control_fd(arguments.step_fault_control_fd)
    except WorkerProcessUsageError as error:
        del error
        _emit_stderr("invalid worker invocation")
        return EXIT_USAGE_ERROR
    except SystemExit as error:
        # ``--help`` is the only ordinary argparse exit because ``error`` is overridden.
        return int(error.code) if isinstance(error.code, int) else EXIT_USAGE_ERROR

    try:
        if step_fault_control_fd is None:
            _execute_worker(
                config=config,
                cache_directory=cache_directory,
                subset_count=subset_count,
                run_seed=run_seed,
                step_fault_control=None,
            )
        else:
            with _adopt_control_fd(
                step_fault_control_fd,
                timeout_seconds=config.timeout_seconds,
            ) as step_fault_control:
                _execute_worker(
                    config=config,
                    cache_directory=cache_directory,
                    subset_count=subset_count,
                    run_seed=run_seed,
                    step_fault_control=step_fault_control,
                )
    except _PinnedDatasetLoadFailure:
        _emit_stderr("pinned Fashion-MNIST load failed")
        return EXIT_RUNTIME_FAILURE
    except _SubsetCountExceedsDataset:
        _emit_stderr("subset_count exceeds the pinned Fashion-MNIST train split")
        return EXIT_USAGE_ERROR
    except Exception:
        _emit_stderr("worker session failed")
        return EXIT_RUNTIME_FAILURE
    return EXIT_SUCCESS


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "EXIT_RUNTIME_FAILURE",
    "EXIT_SUCCESS",
    "EXIT_USAGE_ERROR",
    "MAX_STDERR_BYTES",
    "WorkerProcessUsageError",
    "main",
]
