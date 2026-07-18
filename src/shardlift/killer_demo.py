"""Public configuration boundary for the ShardLift fail-stop demonstration.

The orchestration deliberately exposes only the two commit barriers whose
recovery meaning is useful to a reader: a commit that is still staged and a
commit whose directory entry is visible while ``LATEST`` is stale.  World
sizes, worker entry point, and dataset ordering are fixed by the v0.1 contract.
"""

from __future__ import annotations

import math
import os
import stat
import sys
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Final, Protocol, cast

from shardlift.checkpoint_faults import CheckpointBarrier
from shardlift.checkpoint_store import CheckpointScanLimits
from shardlift.ledger import GLOBAL_BATCH_SIZE
from shardlift.processes import MAX_TERMINATE_GRACE_SECONDS

DEMO_WORLD_SIZE: Final = 4
DEMO_RECOVERY_WORLD_SIZE: Final = 3
DEMO_SUBSET_COUNT: Final = 9_600
DEMO_RUN_SEED: Final = 211
DEMO_MODEL_SEED: Final = 307
DEMO_MAX_SAMPLE_COUNT: Final = 60_000
DEMO_MAX_SEED: Final = (1 << 63) - 1
DEMO_AUDIT_FILENAME: Final = "audit.json"
DEMO_CHECKPOINT_DIRECTORY: Final = "checkpoint"
DEMO_RUNTIME_DIRECTORY: Final = "runtime"
MAX_DEMO_PATH_BYTES: Final = 4_096
MAX_SESSION_CONFIG_BYTES: Final = 4_096
_MAX_CONTROL_FILE_DESCRIPTOR: Final = (1 << 31) - 1
_LOWER_HEX: Final = frozenset("0123456789abcdef")
DEMO_SCAN_LIMITS: Final = CheckpointScanLimits(
    max_commit_entries=8,
    max_manifest_entries=8,
    max_object_fanout_entries=256,
    max_object_entries_per_fanout=512,
    max_total_object_entries=512,
    max_staging_entries=8,
    max_staged_entries_per_transaction=16,
    max_total_staged_entries=32,
    max_ref_entries=4,
    max_total_content_read_bytes=16 * 1_024 * 1_024,
)


class KillerDemoValidationError(ValueError):
    """The public demo configuration or worker command is unsafe."""


class DemoCrashBarrier(StrEnum):
    """The two process-crash outcomes promised by the public demo."""

    COMMIT_AFTER_FILE_FSYNC = "commit-after-file-fsync"
    COMMIT_AFTER_RENAME = "commit-after-rename"

    @property
    def checkpoint_barrier(self) -> CheckpointBarrier:
        """Return the exact writer event at which the publisher is killed."""
        if self is DemoCrashBarrier.COMMIT_AFTER_FILE_FSYNC:
            return CheckpointBarrier.COMMIT_AFTER_FILE_FSYNC
        return CheckpointBarrier.COMMIT_AFTER_RENAME


class EncodableWorkerSession(Protocol):
    """The narrow parent-side surface needed to launch a worker."""

    def encode(self) -> bytes: ...


def _absolute_path(value: object, *, name: str) -> Path:
    try:
        raw = os.fspath(cast(str | os.PathLike[str], value))
    except TypeError as error:
        raise KillerDemoValidationError(f"{name} must be a path") from error
    if type(raw) is not str or not raw or "\x00" in raw:
        raise KillerDemoValidationError(f"{name} must be a non-empty text path")
    path = Path(raw)
    if not path.is_absolute() or ".." in path.parts or str(path) != raw:
        raise KillerDemoValidationError(f"{name} must use an exact normalized absolute spelling")
    try:
        encoded = os.fsencode(raw)
    except UnicodeEncodeError as error:
        raise KillerDemoValidationError(f"{name} must be filesystem-encodable") from error
    if len(encoded) > MAX_DEMO_PATH_BYTES:
        raise KillerDemoValidationError(f"{name} exceeds its encoded path budget")
    return path


def _integer(value: object, *, name: str, minimum: int, maximum: int) -> int:
    if type(value) is not int or not minimum <= value <= maximum:
        raise KillerDemoValidationError(f"{name} must be an integer in [{minimum}, {maximum}]")
    return value


def _existing_directory(value: object, *, name: str) -> Path:
    path = _absolute_path(value, name=name)
    try:
        metadata = path.stat(follow_symlinks=False)
        resolved = path.resolve(strict=True)
    except OSError as error:
        raise KillerDemoValidationError(f"{name} must be an existing directory") from error
    if not stat.S_ISDIR(metadata.st_mode) or resolved != path:
        raise KillerDemoValidationError(
            f"{name} must be an existing physical directory without symlink aliases"
        )
    return path


def _revision(value: object, *, name: str) -> str:
    if type(value) is not str or len(value) != 40 or not set(value) <= _LOWER_HEX:
        raise KillerDemoValidationError(
            f"{name} must be exactly 40 lowercase hexadecimal characters"
        )
    return value


def _timeout(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise KillerDemoValidationError("timeout_seconds must be a finite positive number")
    converted = float(value)
    if not math.isfinite(converted) or converted <= 0.0 or converted > MAX_TERMINATE_GRACE_SECONDS:
        raise KillerDemoValidationError(
            f"timeout_seconds must be in (0, {MAX_TERMINATE_GRACE_SECONDS}]"
        )
    return converted


@dataclass(frozen=True, slots=True)
class SourceCheckout:
    """One physical Git checkout and the exact commit the demo must observe."""

    repository: Path
    expected_revision: str

    def __post_init__(self) -> None:
        if type(self) is not SourceCheckout:
            raise KillerDemoValidationError(
                "source_checkout must use the exact SourceCheckout type"
            )
        repository = _existing_directory(self.repository, name="repository")
        expected_revision = _revision(self.expected_revision, name="expected_revision")
        object.__setattr__(self, "repository", repository)
        object.__setattr__(self, "expected_revision", expected_revision)


@dataclass(frozen=True, slots=True)
class KillerDemoConfig:
    """Validated filesystem and deterministic workload inputs for one demo run."""

    run_directory: Path
    cache_directory: Path
    barrier: DemoCrashBarrier
    subset_count: int = DEMO_SUBSET_COUNT
    run_seed: int = DEMO_RUN_SEED
    model_seed: int = DEMO_MODEL_SEED
    timeout_seconds: float = MAX_TERMINATE_GRACE_SECONDS
    source_checkout: SourceCheckout | None = None

    def __post_init__(self) -> None:
        run_directory = _absolute_path(self.run_directory, name="run_directory")
        cache_directory = _absolute_path(self.cache_directory, name="cache_directory")
        if run_directory == cache_directory:
            raise KillerDemoValidationError("run_directory and cache_directory must differ")
        if type(self.barrier) is not DemoCrashBarrier:
            raise KillerDemoValidationError("barrier must be an exact DemoCrashBarrier")
        subset_count = _integer(
            self.subset_count,
            name="subset_count",
            minimum=GLOBAL_BATCH_SIZE,
            maximum=DEMO_MAX_SAMPLE_COUNT,
        )
        if subset_count % GLOBAL_BATCH_SIZE != 0:
            raise KillerDemoValidationError(
                f"subset_count must be divisible by {GLOBAL_BATCH_SIZE}"
            )
        run_seed = _integer(
            self.run_seed,
            name="run_seed",
            minimum=0,
            maximum=DEMO_MAX_SEED,
        )
        model_seed = _integer(
            self.model_seed,
            name="model_seed",
            minimum=0,
            maximum=DEMO_MAX_SEED,
        )
        timeout_seconds = _timeout(self.timeout_seconds)
        source_checkout = self.source_checkout
        if source_checkout is not None:
            if type(source_checkout) is not SourceCheckout:
                raise KillerDemoValidationError(
                    "source_checkout must use the exact SourceCheckout type"
                )
            source_checkout.__post_init__()
        object.__setattr__(self, "run_directory", run_directory)
        object.__setattr__(self, "cache_directory", cache_directory)
        object.__setattr__(self, "subset_count", subset_count)
        object.__setattr__(self, "run_seed", run_seed)
        object.__setattr__(self, "model_seed", model_seed)
        object.__setattr__(self, "timeout_seconds", timeout_seconds)
        object.__setattr__(self, "source_checkout", source_checkout)

    @property
    def checkpoint_directory(self) -> Path:
        return self.run_directory / DEMO_CHECKPOINT_DIRECTORY

    @property
    def runtime_directory(self) -> Path:
        return self.run_directory / DEMO_RUNTIME_DIRECTORY

    @property
    def audit_path(self) -> Path:
        return self.run_directory / DEMO_AUDIT_FILENAME


@dataclass(frozen=True, slots=True)
class ProductionWorkerCommand:
    """Build the one fixed direct-exec argv accepted by production workers."""

    cache_directory: Path
    subset_count: int
    run_seed: int
    executable: str = sys.executable

    def __post_init__(self) -> None:
        cache_directory = _absolute_path(self.cache_directory, name="cache_directory")
        subset_count = _integer(
            self.subset_count,
            name="subset_count",
            minimum=GLOBAL_BATCH_SIZE,
            maximum=DEMO_MAX_SAMPLE_COUNT,
        )
        if subset_count % GLOBAL_BATCH_SIZE != 0:
            raise KillerDemoValidationError(
                f"subset_count must be divisible by {GLOBAL_BATCH_SIZE}"
            )
        run_seed = _integer(
            self.run_seed,
            name="run_seed",
            minimum=0,
            maximum=DEMO_MAX_SEED,
        )
        executable = _absolute_path(self.executable, name="executable")
        object.__setattr__(self, "cache_directory", cache_directory)
        object.__setattr__(self, "subset_count", subset_count)
        object.__setattr__(self, "run_seed", run_seed)
        object.__setattr__(self, "executable", os.fspath(executable))

    def __call__(self, config: EncodableWorkerSession) -> tuple[str, ...]:
        try:
            encoded = config.encode()
        except (AttributeError, TypeError, ValueError) as error:
            raise KillerDemoValidationError("worker session could not be encoded") from error
        if type(encoded) is not bytes or not encoded or len(encoded) > MAX_SESSION_CONFIG_BYTES:
            raise KillerDemoValidationError("worker session encoding violates its byte budget")
        return (
            self.executable,
            "-I",
            "-B",
            "-m",
            "shardlift.worker_process",
            "--session-config-hex",
            encoded.hex(),
            "--cache-directory",
            os.fspath(self.cache_directory),
            "--subset-count",
            str(self.subset_count),
            "--run-seed",
            str(self.run_seed),
        )

    def fault_argv(
        self,
        config: EncodableWorkerSession,
        *,
        control_fd: int,
    ) -> tuple[str, ...]:
        """Append one exact inherited step-fault control descriptor argument."""

        validated_fd = _integer(
            control_fd,
            name="control_fd",
            minimum=3,
            maximum=_MAX_CONTROL_FILE_DESCRIPTOR,
        )
        return (
            *self(config),
            "--step-fault-control-fd",
            str(validated_fd),
        )


__all__ = [
    "DEMO_AUDIT_FILENAME",
    "DEMO_CHECKPOINT_DIRECTORY",
    "DEMO_MAX_SAMPLE_COUNT",
    "DEMO_MODEL_SEED",
    "DEMO_RECOVERY_WORLD_SIZE",
    "DEMO_RUNTIME_DIRECTORY",
    "DEMO_RUN_SEED",
    "DEMO_SCAN_LIMITS",
    "DEMO_SUBSET_COUNT",
    "DEMO_WORLD_SIZE",
    "DemoCrashBarrier",
    "EncodableWorkerSession",
    "KillerDemoConfig",
    "KillerDemoValidationError",
    "ProductionWorkerCommand",
    "SourceCheckout",
]
