"""Standalone test-only child entry point for the real local-cluster gate."""

from __future__ import annotations

import argparse
import sys
import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import NoReturn, cast

# Direct execution sets sys.path[0] to this helper directory.  Add the repository
# root deterministically so the shared test fixture is imported under one package name.
_REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
for _import_root in (
    _REPOSITORY_ROOT / "src",
    _REPOSITORY_ROOT / "tests",
    _REPOSITORY_ROOT,
):
    if str(_import_root) not in sys.path:
        sys.path.insert(0, str(_import_root))

warnings.filterwarnings(
    "ignore",
    message=r"Failed to initialize NumPy: No module named 'numpy'.*",
    category=UserWarning,
    module=r"torch\..*",
)

from helpers.fashion_mnist_fixture import (  # noqa: E402
    MAX_FIXTURE_SEED,
    deterministic_fashion_mnist_workload,
    deterministic_fixture_ledger,
)
from shardlift.worker_session import (  # noqa: E402
    MAX_WORKER_SESSION_CONFIG_BYTES,
    WorkerSessionConfig,
    WorkerSessionConfigError,
    run_connected_worker,
)
from shardlift.workload import MAX_RUN_SEED  # noqa: E402

EXIT_SUCCESS = 0
EXIT_RUNTIME_FAILURE = 1
EXIT_USAGE_ERROR = 2
MAX_STDERR_BYTES = 128
_MAX_CONFIG_HEX_CHARACTERS = 2 * MAX_WORKER_SESSION_CONFIG_BYTES


class _UsageError(ValueError):
    pass


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        del message
        raise _UsageError("invalid helper invocation")


def _parser() -> _Parser:
    parser = _Parser(
        prog="worker_fixture_exec.py",
        allow_abbrev=False,
        add_help=False,
    )
    parser.add_argument("--session-config-hex", required=True)
    parser.add_argument("--fixture-seed", required=True)
    parser.add_argument("--run-seed", required=True)
    return parser


def _config(raw: str) -> WorkerSessionConfig:
    if (
        not raw
        or len(raw) > _MAX_CONFIG_HEX_CHARACTERS
        or len(raw) % 2 != 0
        or any(character not in "0123456789abcdef" for character in raw)
    ):
        raise _UsageError("invalid session config encoding")
    try:
        return WorkerSessionConfig.decode(bytes.fromhex(raw))
    except WorkerSessionConfigError as error:
        raise _UsageError("invalid session config") from error


def _decimal(raw: str, *, maximum: int) -> int:
    if raw == "0":
        return 0
    if (
        not raw
        or len(raw) > len(str(maximum))
        or not raw.isascii()
        or not raw.isdecimal()
        or raw[0] == "0"
    ):
        raise _UsageError("invalid decimal argument")
    value = int(raw)
    if value > maximum:
        raise _UsageError("decimal argument exceeds its bound")
    return value


def _stderr(message: str) -> None:
    encoded = f"shardlift-fixture-worker: {message}\n".encode("ascii", errors="strict")
    sys.stderr.write(encoded[:MAX_STDERR_BYTES].decode("ascii", errors="strict"))


def main(argv: Sequence[str] | None = None) -> int:
    try:
        arguments = _parser().parse_args(None if argv is None else list(argv))
        config = _config(cast(str, arguments.session_config_hex))
        fixture_seed = _decimal(
            cast(str, arguments.fixture_seed),
            maximum=MAX_FIXTURE_SEED,
        )
        run_seed = _decimal(cast(str, arguments.run_seed), maximum=MAX_RUN_SEED)
    except (_UsageError, SystemExit):
        _stderr("invalid invocation")
        return EXIT_USAGE_ERROR

    try:
        workload = deterministic_fashion_mnist_workload(
            fixture_seed=fixture_seed,
            run_seed=run_seed,
            model_seed=config.model_seed,
        )
        ledger = deterministic_fixture_ledger(workload)
        ledger.plan(ledger.initial_cursor(), world_size=config.world_size)
        run_connected_worker(config, workload)
    except Exception:
        _stderr("worker failed")
        return EXIT_RUNTIME_FAILURE
    return EXIT_SUCCESS


if __name__ == "__main__":
    raise SystemExit(main())
