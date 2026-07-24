"""Fresh direct-exec recovery verifier for the public killer demo.

The child accepts only bounded identities and paths, reloads the pinned dataset,
reconstructs the frozen workload, and opens the checkpoint store after exec.  Its
stdout is one closed canonical evidence document; successful runs leave stderr
empty.

This verifier is deliberately scoped to the crash point in the public demo.  The
publisher is attempting the second global batch, so a selected step-one head
proves one replayed batch and a selected step-two head proves zero.  The replay
count is derived from the independently validated ledger cursor rather than
trusted as an arbitrary caller assertion.
"""

from __future__ import annotations

import os
import sys
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Final, cast

from shardlift.canonical import (
    CanonicalJSONError,
    JSONValue,
    decode_canonical_json,
    encode_canonical_json,
)
from shardlift.killer_demo import (
    DEMO_MAX_SAMPLE_COUNT,
    DEMO_MAX_SEED,
    DEMO_SCAN_LIMITS,
    DEMO_WORLD_SIZE,
    MAX_DEMO_PATH_BYTES,
    DemoCrashBarrier,
)
from shardlift.ledger import GLOBAL_BATCH_SIZE

warnings.filterwarnings(
    "ignore",
    message=r"Failed to initialize NumPy: No module named 'numpy'.*",
    category=UserWarning,
    module=r"torch\..*",
)

RECOVERY_CONFIG_SCHEMA: Final = "shardlift.demo-recovery-config.v1"
RECOVERY_EVIDENCE_SCHEMA: Final = "shardlift.demo-recovery-evidence.v1"
RECOVERY_CONFIG_MAX_BYTES: Final = 8 * 1_024
RECOVERY_EVIDENCE_MAX_BYTES: Final = 8 * 1_024
RECOVERY_MAX_DEPTH: Final = 1
# One extra top-level item is admitted by the generic parser so the closed
# schema check, rather than a shape-budget error, rejects unknown fields.
RECOVERY_CONFIG_MAX_ITEMS: Final = 26
RECOVERY_EVIDENCE_MAX_ITEMS: Final = 28
EXIT_SUCCESS: Final = 0
EXIT_RUNTIME_FAILURE: Final = 1
EXIT_USAGE_ERROR: Final = 2
MAX_STDERR_BYTES: Final = 512
MAX_PROCESS_ID: Final = (1 << 31) - 1
DEMO_ATTEMPTED_GLOBAL_STEP: Final = 2

_LOWER_HEX: Final = frozenset("0123456789abcdef")
_POINTER_STATUSES: Final = frozenset(("current", "stale"))
_CONFIG_FIELDS: Final = frozenset(
    (
        "schema",
        "barrier",
        "checkpoint_root",
        "cache_directory",
        "run_id",
        "run_seed",
        "model_seed",
        "subset_count",
        "dataset_sha256",
        "config_sha256",
        "workload_sha256",
        "minimum_generation",
        "required_ancestor_commit_sha256",
        "genesis_commit_sha256",
        "genesis_manifest_sha256",
        "expected_generation",
        "expected_global_step",
        "expected_world_size",
        "expected_pointer_status",
        "expected_commit_sha256",
        "expected_manifest_sha256",
        "expected_logical_state_sha256",
        "expected_latest_commit_sha256",
        "expected_latest_manifest_sha256",
        "expected_replayed_batches",
    )
)
_EVIDENCE_FIELDS: Final = frozenset(
    (
        "schema",
        "process_pid",
        "barrier",
        "recovery_config_sha256",
        "run_id",
        "dataset_sha256",
        "config_sha256",
        "workload_sha256",
        "minimum_generation",
        "required_ancestor_commit_sha256",
        "genesis_commit_sha256",
        "genesis_manifest_sha256",
        "generation",
        "global_step",
        "world_size",
        "pointer_status",
        "commit_sha256",
        "manifest_sha256",
        "logical_state_sha256",
        "cursor_epoch",
        "cursor_batch",
        "cursor_sha256",
        "replayed_batches",
        "chain_length",
        "latest_generation",
        "latest_commit_sha256",
        "latest_manifest_sha256",
    )
)


class DemoRecoveryProcessError(RuntimeError):
    """The isolated child could not prove the expected recovery outcome."""


class DemoRecoveryProcessUsageError(ValueError):
    """The isolated recovery invocation or canonical document is invalid."""


def _path(value: object, *, name: str) -> Path:
    try:
        raw = os.fspath(cast(str | os.PathLike[str], value))
    except TypeError as error:
        raise DemoRecoveryProcessUsageError(f"{name} must be a path") from error
    if type(raw) is not str or not raw or "\x00" in raw:
        raise DemoRecoveryProcessUsageError(f"{name} must be a non-empty text path")
    path = Path(raw)
    if not path.is_absolute() or ".." in path.parts or str(path) != raw:
        raise DemoRecoveryProcessUsageError(
            f"{name} must use an exact normalized absolute spelling"
        )
    try:
        encoded = os.fsencode(raw)
    except UnicodeEncodeError as error:
        raise DemoRecoveryProcessUsageError(f"{name} is not filesystem-encodable") from error
    if len(encoded) > MAX_DEMO_PATH_BYTES:
        raise DemoRecoveryProcessUsageError(f"{name} exceeds its path byte budget")
    return path


def _paths_overlap(first: Path, second: Path) -> bool:
    return first == second or first.is_relative_to(second) or second.is_relative_to(first)


def _require_separate_roots(checkpoint_root: Path, cache_directory: Path) -> None:
    if _paths_overlap(checkpoint_root, cache_directory):
        raise DemoRecoveryProcessUsageError(
            "checkpoint_root and cache_directory must not contain one another"
        )
    try:
        resolved_checkpoint = checkpoint_root.resolve(strict=False)
        resolved_cache = cache_directory.resolve(strict=False)
    except (OSError, RuntimeError) as error:
        raise DemoRecoveryProcessUsageError(
            "checkpoint_root and cache_directory cannot be resolved safely"
        ) from error
    if _paths_overlap(resolved_checkpoint, resolved_cache):
        raise DemoRecoveryProcessUsageError(
            "checkpoint_root and cache_directory must not contain one another"
        )


def _integer(value: object, *, name: str, minimum: int, maximum: int) -> int:
    if type(value) is not int or not minimum <= value <= maximum:
        raise DemoRecoveryProcessUsageError(f"{name} must be an integer in [{minimum}, {maximum}]")
    return value


def _digest(value: object, *, name: str) -> str:
    if type(value) is not str or len(value) != 64 or not set(value) <= _LOWER_HEX:
        raise DemoRecoveryProcessUsageError(f"{name} must be a lowercase SHA-256 digest")
    return value


def _pointer_status(value: object, *, name: str) -> str:
    if type(value) is not str or value not in _POINTER_STATUSES:
        raise DemoRecoveryProcessUsageError(f"{name} must be 'current' or 'stale'")
    return value


def _barrier(value: object, *, name: str) -> DemoCrashBarrier:
    if type(value) is DemoCrashBarrier:
        return value
    if type(value) is not str:
        raise DemoRecoveryProcessUsageError(f"{name} must be an exact demo crash barrier")
    try:
        return DemoCrashBarrier(value)
    except ValueError as error:
        raise DemoRecoveryProcessUsageError(
            f"{name} must be an exact demo crash barrier"
        ) from error


@dataclass(frozen=True, slots=True, kw_only=True)
class DemoRecoveryConfig:
    """Trusted identities for one fresh post-crash recovery verification."""

    barrier: DemoCrashBarrier
    checkpoint_root: Path
    cache_directory: Path
    run_id: str
    run_seed: int
    model_seed: int
    subset_count: int
    dataset_sha256: str
    config_sha256: str
    workload_sha256: str
    minimum_generation: int
    required_ancestor_commit_sha256: str
    genesis_commit_sha256: str
    genesis_manifest_sha256: str
    expected_generation: int
    expected_global_step: int
    expected_world_size: int
    expected_pointer_status: str
    expected_commit_sha256: str
    expected_manifest_sha256: str
    expected_logical_state_sha256: str
    expected_latest_commit_sha256: str
    expected_latest_manifest_sha256: str
    expected_replayed_batches: int

    def __post_init__(self) -> None:
        if type(self) is not DemoRecoveryConfig:
            raise DemoRecoveryProcessUsageError("recovery config must use the exact type")
        if type(self.barrier) is not DemoCrashBarrier:
            raise DemoRecoveryProcessUsageError("barrier must be an exact DemoCrashBarrier")
        barrier = self.barrier
        checkpoint_root = _path(self.checkpoint_root, name="checkpoint_root")
        cache_directory = _path(self.cache_directory, name="cache_directory")
        _require_separate_roots(checkpoint_root, cache_directory)
        subset_count = _integer(
            self.subset_count,
            name="subset_count",
            minimum=GLOBAL_BATCH_SIZE,
            maximum=DEMO_MAX_SAMPLE_COUNT,
        )
        if subset_count % GLOBAL_BATCH_SIZE != 0:
            raise DemoRecoveryProcessUsageError(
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
        for name in (
            "run_id",
            "dataset_sha256",
            "config_sha256",
            "workload_sha256",
            "required_ancestor_commit_sha256",
            "genesis_commit_sha256",
            "genesis_manifest_sha256",
            "expected_commit_sha256",
            "expected_manifest_sha256",
            "expected_logical_state_sha256",
            "expected_latest_commit_sha256",
            "expected_latest_manifest_sha256",
        ):
            _digest(getattr(self, name), name=name)
        minimum_generation = _integer(
            self.minimum_generation,
            name="minimum_generation",
            minimum=0,
            maximum=1,
        )
        generation = _integer(
            self.expected_generation,
            name="expected_generation",
            minimum=0,
            maximum=1,
        )
        global_step = _integer(
            self.expected_global_step,
            name="expected_global_step",
            minimum=1,
            maximum=DEMO_ATTEMPTED_GLOBAL_STEP,
        )
        world_size = _integer(
            self.expected_world_size,
            name="expected_world_size",
            minimum=DEMO_WORLD_SIZE,
            maximum=DEMO_WORLD_SIZE,
        )
        pointer_status = _pointer_status(
            self.expected_pointer_status,
            name="expected_pointer_status",
        )
        replayed = _integer(
            self.expected_replayed_batches,
            name="expected_replayed_batches",
            minimum=0,
            maximum=1,
        )
        expected_outcome = (
            (0, 1, "current", 1)
            if barrier is DemoCrashBarrier.COMMIT_AFTER_FILE_FSYNC
            else (1, 2, "stale", 0)
        )
        if (generation, global_step, pointer_status, replayed) != expected_outcome:
            raise DemoRecoveryProcessUsageError(
                "barrier and expected crash-recovery outcome disagree"
            )
        if minimum_generation != generation:
            raise DemoRecoveryProcessUsageError(
                "minimum_generation must equal the expected crash-recovery generation"
            )
        if self.required_ancestor_commit_sha256 != self.expected_commit_sha256:
            raise DemoRecoveryProcessUsageError(
                "the rollback ancestor must equal the exact expected recovered head"
            )
        if (
            self.expected_latest_commit_sha256 != self.genesis_commit_sha256
            or self.expected_latest_manifest_sha256 != self.genesis_manifest_sha256
        ):
            raise DemoRecoveryProcessUsageError(
                "expected LATEST must identify the exact genesis commit and manifest"
            )
        selected_is_genesis = (
            self.expected_commit_sha256 == self.genesis_commit_sha256
            and self.expected_manifest_sha256 == self.genesis_manifest_sha256
        )
        if selected_is_genesis != (generation == 0):
            raise DemoRecoveryProcessUsageError(
                "selected and genesis identities disagree with the recovery generation"
            )
        if generation == 1 and (
            self.expected_commit_sha256 == self.genesis_commit_sha256
            or self.expected_manifest_sha256 == self.genesis_manifest_sha256
        ):
            raise DemoRecoveryProcessUsageError(
                "generation-one commit and manifest identities must differ from genesis"
            )
        object.__setattr__(self, "barrier", barrier)
        object.__setattr__(self, "checkpoint_root", checkpoint_root)
        object.__setattr__(self, "cache_directory", cache_directory)
        object.__setattr__(self, "subset_count", subset_count)
        object.__setattr__(self, "run_seed", run_seed)
        object.__setattr__(self, "model_seed", model_seed)
        object.__setattr__(self, "minimum_generation", minimum_generation)
        object.__setattr__(self, "expected_generation", generation)
        object.__setattr__(self, "expected_global_step", global_step)
        object.__setattr__(self, "expected_world_size", world_size)
        object.__setattr__(self, "expected_pointer_status", pointer_status)
        object.__setattr__(self, "expected_replayed_batches", replayed)


def _config_document(value: DemoRecoveryConfig) -> dict[str, JSONValue]:
    value.__post_init__()
    return {
        "schema": RECOVERY_CONFIG_SCHEMA,
        "barrier": value.barrier.value,
        "checkpoint_root": os.fspath(value.checkpoint_root),
        "cache_directory": os.fspath(value.cache_directory),
        "run_id": value.run_id,
        "run_seed": value.run_seed,
        "model_seed": value.model_seed,
        "subset_count": value.subset_count,
        "dataset_sha256": value.dataset_sha256,
        "config_sha256": value.config_sha256,
        "workload_sha256": value.workload_sha256,
        "minimum_generation": value.minimum_generation,
        "required_ancestor_commit_sha256": value.required_ancestor_commit_sha256,
        "genesis_commit_sha256": value.genesis_commit_sha256,
        "genesis_manifest_sha256": value.genesis_manifest_sha256,
        "expected_generation": value.expected_generation,
        "expected_global_step": value.expected_global_step,
        "expected_world_size": value.expected_world_size,
        "expected_pointer_status": value.expected_pointer_status,
        "expected_commit_sha256": value.expected_commit_sha256,
        "expected_manifest_sha256": value.expected_manifest_sha256,
        "expected_logical_state_sha256": value.expected_logical_state_sha256,
        "expected_latest_commit_sha256": value.expected_latest_commit_sha256,
        "expected_latest_manifest_sha256": value.expected_latest_manifest_sha256,
        "expected_replayed_batches": value.expected_replayed_batches,
    }


def encode_recovery_config(value: DemoRecoveryConfig) -> bytes:
    """Encode one closed child config under the direct-exec byte budget."""
    if type(value) is not DemoRecoveryConfig:
        raise DemoRecoveryProcessUsageError("recovery config must use the exact type")
    try:
        return encode_canonical_json(
            _config_document(value),
            max_bytes=RECOVERY_CONFIG_MAX_BYTES,
            max_depth=RECOVERY_MAX_DEPTH,
            max_items=RECOVERY_CONFIG_MAX_ITEMS,
        )
    except DemoRecoveryProcessUsageError:
        raise
    except (CanonicalJSONError, TypeError, ValueError) as error:
        raise DemoRecoveryProcessUsageError(
            "recovery config cannot be encoded canonically"
        ) from error


def recovery_config_sha256(value: DemoRecoveryConfig) -> str:
    """Hash the exact canonical direct-exec config bytes."""
    return sha256(encode_recovery_config(value)).hexdigest()


def decode_recovery_config(encoded: bytes) -> DemoRecoveryConfig:
    """Decode one exact, closed, canonical recovery config."""
    if type(encoded) is not bytes or not encoded or len(encoded) > RECOVERY_CONFIG_MAX_BYTES:
        raise DemoRecoveryProcessUsageError("recovery config exceeds its byte budget")
    try:
        decoded = decode_canonical_json(
            encoded,
            max_bytes=RECOVERY_CONFIG_MAX_BYTES,
            max_depth=RECOVERY_MAX_DEPTH,
            max_items=RECOVERY_CONFIG_MAX_ITEMS,
        )
    except (CanonicalJSONError, TypeError, ValueError) as error:
        raise DemoRecoveryProcessUsageError("recovery config is not canonical JSON") from error
    if type(decoded) is not dict or set(decoded) != _CONFIG_FIELDS:
        raise DemoRecoveryProcessUsageError("recovery config schema is closed")
    document = cast(dict[str, object], decoded)
    if document["schema"] != RECOVERY_CONFIG_SCHEMA or type(document["schema"]) is not str:
        raise DemoRecoveryProcessUsageError("recovery config schema is unsupported")
    try:
        return DemoRecoveryConfig(
            barrier=_barrier(document["barrier"], name="barrier"),
            checkpoint_root=_path(document["checkpoint_root"], name="checkpoint_root"),
            cache_directory=_path(document["cache_directory"], name="cache_directory"),
            run_id=_digest(document["run_id"], name="run_id"),
            run_seed=_integer(
                document["run_seed"], name="run_seed", minimum=0, maximum=DEMO_MAX_SEED
            ),
            model_seed=_integer(
                document["model_seed"], name="model_seed", minimum=0, maximum=DEMO_MAX_SEED
            ),
            subset_count=_integer(
                document["subset_count"],
                name="subset_count",
                minimum=GLOBAL_BATCH_SIZE,
                maximum=DEMO_MAX_SAMPLE_COUNT,
            ),
            dataset_sha256=_digest(document["dataset_sha256"], name="dataset_sha256"),
            config_sha256=_digest(document["config_sha256"], name="config_sha256"),
            workload_sha256=_digest(document["workload_sha256"], name="workload_sha256"),
            minimum_generation=_integer(
                document["minimum_generation"],
                name="minimum_generation",
                minimum=0,
                maximum=1,
            ),
            required_ancestor_commit_sha256=_digest(
                document["required_ancestor_commit_sha256"],
                name="required_ancestor_commit_sha256",
            ),
            genesis_commit_sha256=_digest(
                document["genesis_commit_sha256"], name="genesis_commit_sha256"
            ),
            genesis_manifest_sha256=_digest(
                document["genesis_manifest_sha256"], name="genesis_manifest_sha256"
            ),
            expected_generation=_integer(
                document["expected_generation"],
                name="expected_generation",
                minimum=0,
                maximum=1,
            ),
            expected_global_step=_integer(
                document["expected_global_step"],
                name="expected_global_step",
                minimum=1,
                maximum=DEMO_ATTEMPTED_GLOBAL_STEP,
            ),
            expected_world_size=_integer(
                document["expected_world_size"],
                name="expected_world_size",
                minimum=DEMO_WORLD_SIZE,
                maximum=DEMO_WORLD_SIZE,
            ),
            expected_pointer_status=_pointer_status(
                document["expected_pointer_status"],
                name="expected_pointer_status",
            ),
            expected_commit_sha256=_digest(
                document["expected_commit_sha256"], name="expected_commit_sha256"
            ),
            expected_manifest_sha256=_digest(
                document["expected_manifest_sha256"], name="expected_manifest_sha256"
            ),
            expected_logical_state_sha256=_digest(
                document["expected_logical_state_sha256"],
                name="expected_logical_state_sha256",
            ),
            expected_latest_commit_sha256=_digest(
                document["expected_latest_commit_sha256"],
                name="expected_latest_commit_sha256",
            ),
            expected_latest_manifest_sha256=_digest(
                document["expected_latest_manifest_sha256"],
                name="expected_latest_manifest_sha256",
            ),
            expected_replayed_batches=_integer(
                document["expected_replayed_batches"],
                name="expected_replayed_batches",
                minimum=0,
                maximum=1,
            ),
        )
    except KeyError as error:  # pragma: no cover - exact field-set check above
        raise DemoRecoveryProcessUsageError("recovery config schema is incomplete") from error


@dataclass(frozen=True, slots=True, kw_only=True)
class DemoRecoveryEvidence:
    """Canonical proof emitted only after the child revalidates recovered state."""

    process_pid: int
    barrier: DemoCrashBarrier
    recovery_config_sha256: str
    run_id: str
    dataset_sha256: str
    config_sha256: str
    workload_sha256: str
    minimum_generation: int
    required_ancestor_commit_sha256: str
    genesis_commit_sha256: str
    genesis_manifest_sha256: str
    generation: int
    global_step: int
    world_size: int
    pointer_status: str
    commit_sha256: str
    manifest_sha256: str
    logical_state_sha256: str
    cursor_epoch: int
    cursor_batch: int
    cursor_sha256: str
    replayed_batches: int
    chain_length: int
    latest_generation: int
    latest_commit_sha256: str
    latest_manifest_sha256: str

    def __post_init__(self) -> None:
        if type(self) is not DemoRecoveryEvidence:
            raise DemoRecoveryProcessUsageError("recovery evidence must use the exact type")
        if type(self.barrier) is not DemoCrashBarrier:
            raise DemoRecoveryProcessUsageError(
                "evidence barrier must be an exact DemoCrashBarrier"
            )
        barrier = self.barrier
        _integer(self.process_pid, name="process_pid", minimum=1, maximum=MAX_PROCESS_ID)
        for name in (
            "recovery_config_sha256",
            "run_id",
            "dataset_sha256",
            "config_sha256",
            "workload_sha256",
            "required_ancestor_commit_sha256",
            "genesis_commit_sha256",
            "genesis_manifest_sha256",
            "commit_sha256",
            "manifest_sha256",
            "logical_state_sha256",
            "cursor_sha256",
            "latest_commit_sha256",
            "latest_manifest_sha256",
        ):
            _digest(getattr(self, name), name=name)
        minimum_generation = _integer(
            self.minimum_generation, name="minimum_generation", minimum=0, maximum=1
        )
        generation = _integer(self.generation, name="generation", minimum=0, maximum=1)
        global_step = _integer(
            self.global_step,
            name="global_step",
            minimum=1,
            maximum=DEMO_ATTEMPTED_GLOBAL_STEP,
        )
        _integer(
            self.world_size,
            name="world_size",
            minimum=DEMO_WORLD_SIZE,
            maximum=DEMO_WORLD_SIZE,
        )
        pointer_status = _pointer_status(self.pointer_status, name="pointer_status")
        _integer(self.cursor_epoch, name="cursor_epoch", minimum=0, maximum=(1 << 63) - 1)
        _integer(self.cursor_batch, name="cursor_batch", minimum=0, maximum=(1 << 63) - 1)
        replayed = _integer(self.replayed_batches, name="replayed_batches", minimum=0, maximum=1)
        chain_length = _integer(self.chain_length, name="chain_length", minimum=1, maximum=2)
        _integer(self.latest_generation, name="latest_generation", minimum=0, maximum=0)
        expected_outcome = (
            (0, 1, "current", 1)
            if barrier is DemoCrashBarrier.COMMIT_AFTER_FILE_FSYNC
            else (1, 2, "stale", 0)
        )
        if (generation, global_step, pointer_status, replayed) != expected_outcome:
            raise DemoRecoveryProcessUsageError(
                "recovery evidence barrier and outcome are inconsistent"
            )
        if minimum_generation != generation:
            raise DemoRecoveryProcessUsageError("recovery evidence generation is inconsistent")
        if chain_length != generation + 1:
            raise DemoRecoveryProcessUsageError("recovery evidence chain length is inconsistent")
        if self.required_ancestor_commit_sha256 != self.commit_sha256:
            raise DemoRecoveryProcessUsageError("recovery evidence does not match its anchor")
        if (
            self.latest_commit_sha256 != self.genesis_commit_sha256
            or self.latest_manifest_sha256 != self.genesis_manifest_sha256
        ):
            raise DemoRecoveryProcessUsageError(
                "recovery evidence LATEST does not identify genesis"
            )
        selected_is_genesis = (
            self.commit_sha256 == self.genesis_commit_sha256
            and self.manifest_sha256 == self.genesis_manifest_sha256
        )
        if selected_is_genesis != (generation == 0):
            raise DemoRecoveryProcessUsageError(
                "recovery evidence selected and genesis identities are inconsistent"
            )
        if generation == 1 and (
            self.commit_sha256 == self.genesis_commit_sha256
            or self.manifest_sha256 == self.genesis_manifest_sha256
        ):
            raise DemoRecoveryProcessUsageError(
                "generation-one evidence identities must differ from genesis"
            )


def _evidence_document(value: DemoRecoveryEvidence) -> dict[str, JSONValue]:
    value.__post_init__()
    return {
        "schema": RECOVERY_EVIDENCE_SCHEMA,
        "process_pid": value.process_pid,
        "barrier": value.barrier.value,
        "recovery_config_sha256": value.recovery_config_sha256,
        "run_id": value.run_id,
        "dataset_sha256": value.dataset_sha256,
        "config_sha256": value.config_sha256,
        "workload_sha256": value.workload_sha256,
        "minimum_generation": value.minimum_generation,
        "required_ancestor_commit_sha256": value.required_ancestor_commit_sha256,
        "genesis_commit_sha256": value.genesis_commit_sha256,
        "genesis_manifest_sha256": value.genesis_manifest_sha256,
        "generation": value.generation,
        "global_step": value.global_step,
        "world_size": value.world_size,
        "pointer_status": value.pointer_status,
        "commit_sha256": value.commit_sha256,
        "manifest_sha256": value.manifest_sha256,
        "logical_state_sha256": value.logical_state_sha256,
        "cursor_epoch": value.cursor_epoch,
        "cursor_batch": value.cursor_batch,
        "cursor_sha256": value.cursor_sha256,
        "replayed_batches": value.replayed_batches,
        "chain_length": value.chain_length,
        "latest_generation": value.latest_generation,
        "latest_commit_sha256": value.latest_commit_sha256,
        "latest_manifest_sha256": value.latest_manifest_sha256,
    }


def encode_recovery_evidence(value: DemoRecoveryEvidence) -> bytes:
    """Encode exact verified recovery evidence."""
    if type(value) is not DemoRecoveryEvidence:
        raise DemoRecoveryProcessUsageError("recovery evidence must use the exact type")
    try:
        return encode_canonical_json(
            _evidence_document(value),
            max_bytes=RECOVERY_EVIDENCE_MAX_BYTES,
            max_depth=RECOVERY_MAX_DEPTH,
            max_items=RECOVERY_EVIDENCE_MAX_ITEMS,
        )
    except DemoRecoveryProcessUsageError:
        raise
    except (CanonicalJSONError, TypeError, ValueError) as error:
        raise DemoRecoveryProcessUsageError(
            "recovery evidence cannot be encoded canonically"
        ) from error


def decode_recovery_evidence(encoded: bytes) -> DemoRecoveryEvidence:
    """Structurally decode evidence; parent trust requires validation against config and PID."""
    if type(encoded) is not bytes or not encoded or len(encoded) > RECOVERY_EVIDENCE_MAX_BYTES:
        raise DemoRecoveryProcessUsageError("recovery evidence exceeds its byte budget")
    try:
        decoded = decode_canonical_json(
            encoded,
            max_bytes=RECOVERY_EVIDENCE_MAX_BYTES,
            max_depth=RECOVERY_MAX_DEPTH,
            max_items=RECOVERY_EVIDENCE_MAX_ITEMS,
        )
    except (CanonicalJSONError, TypeError, ValueError) as error:
        raise DemoRecoveryProcessUsageError("recovery evidence is not canonical JSON") from error
    if type(decoded) is not dict or set(decoded) != _EVIDENCE_FIELDS:
        raise DemoRecoveryProcessUsageError("recovery evidence schema is closed")
    document = cast(dict[str, object], decoded)
    if document["schema"] != RECOVERY_EVIDENCE_SCHEMA or type(document["schema"]) is not str:
        raise DemoRecoveryProcessUsageError("recovery evidence schema is unsupported")
    try:
        return DemoRecoveryEvidence(
            process_pid=_integer(
                document["process_pid"], name="process_pid", minimum=1, maximum=MAX_PROCESS_ID
            ),
            barrier=_barrier(document["barrier"], name="barrier"),
            recovery_config_sha256=_digest(
                document["recovery_config_sha256"], name="recovery_config_sha256"
            ),
            run_id=_digest(document["run_id"], name="run_id"),
            dataset_sha256=_digest(document["dataset_sha256"], name="dataset_sha256"),
            config_sha256=_digest(document["config_sha256"], name="config_sha256"),
            workload_sha256=_digest(document["workload_sha256"], name="workload_sha256"),
            minimum_generation=_integer(
                document["minimum_generation"],
                name="minimum_generation",
                minimum=0,
                maximum=1,
            ),
            required_ancestor_commit_sha256=_digest(
                document["required_ancestor_commit_sha256"],
                name="required_ancestor_commit_sha256",
            ),
            genesis_commit_sha256=_digest(
                document["genesis_commit_sha256"], name="genesis_commit_sha256"
            ),
            genesis_manifest_sha256=_digest(
                document["genesis_manifest_sha256"], name="genesis_manifest_sha256"
            ),
            generation=_integer(document["generation"], name="generation", minimum=0, maximum=1),
            global_step=_integer(
                document["global_step"],
                name="global_step",
                minimum=1,
                maximum=DEMO_ATTEMPTED_GLOBAL_STEP,
            ),
            world_size=_integer(
                document["world_size"],
                name="world_size",
                minimum=DEMO_WORLD_SIZE,
                maximum=DEMO_WORLD_SIZE,
            ),
            pointer_status=_pointer_status(document["pointer_status"], name="pointer_status"),
            commit_sha256=_digest(document["commit_sha256"], name="commit_sha256"),
            manifest_sha256=_digest(document["manifest_sha256"], name="manifest_sha256"),
            logical_state_sha256=_digest(
                document["logical_state_sha256"], name="logical_state_sha256"
            ),
            cursor_epoch=_integer(
                document["cursor_epoch"],
                name="cursor_epoch",
                minimum=0,
                maximum=(1 << 63) - 1,
            ),
            cursor_batch=_integer(
                document["cursor_batch"],
                name="cursor_batch",
                minimum=0,
                maximum=(1 << 63) - 1,
            ),
            cursor_sha256=_digest(document["cursor_sha256"], name="cursor_sha256"),
            replayed_batches=_integer(
                document["replayed_batches"],
                name="replayed_batches",
                minimum=0,
                maximum=1,
            ),
            chain_length=_integer(
                document["chain_length"], name="chain_length", minimum=1, maximum=2
            ),
            latest_generation=_integer(
                document["latest_generation"],
                name="latest_generation",
                minimum=0,
                maximum=0,
            ),
            latest_commit_sha256=_digest(
                document["latest_commit_sha256"], name="latest_commit_sha256"
            ),
            latest_manifest_sha256=_digest(
                document["latest_manifest_sha256"], name="latest_manifest_sha256"
            ),
        )
    except KeyError as error:  # pragma: no cover - exact field-set check above
        raise DemoRecoveryProcessUsageError("recovery evidence schema is incomplete") from error


def validate_recovery_evidence(
    evidence: DemoRecoveryEvidence,
    config: DemoRecoveryConfig,
    process_pid: int,
) -> DemoRecoveryEvidence:
    """Bind structurally decoded evidence to trusted config and the observed child PID."""
    from shardlift.ledger import DataLedger, step_cursor_sha256

    if type(evidence) is not DemoRecoveryEvidence:
        raise DemoRecoveryProcessError("recovery evidence must use the exact type")
    if type(config) is not DemoRecoveryConfig:
        raise DemoRecoveryProcessError("recovery config must use the exact type")
    try:
        evidence.__post_init__()
        config.__post_init__()
        observed_pid = _integer(
            process_pid,
            name="process_pid",
            minimum=1,
            maximum=MAX_PROCESS_ID,
        )
        ledger = DataLedger(
            tuple(range(config.subset_count)),
            run_seed=config.run_seed,
            dataset_sha256=config.dataset_sha256,
            config_sha256=config.config_sha256,
        )
        cursor = DataLedger.initial_cursor()
        for _ in range(config.expected_global_step):
            cursor = ledger.next_cursor(cursor)
        cursor_sha256 = step_cursor_sha256(epoch=cursor.epoch, batch=cursor.batch)
        expected = DemoRecoveryEvidence(
            process_pid=observed_pid,
            barrier=config.barrier,
            recovery_config_sha256=recovery_config_sha256(config),
            run_id=config.run_id,
            dataset_sha256=config.dataset_sha256,
            config_sha256=config.config_sha256,
            workload_sha256=config.workload_sha256,
            minimum_generation=config.minimum_generation,
            required_ancestor_commit_sha256=config.required_ancestor_commit_sha256,
            genesis_commit_sha256=config.genesis_commit_sha256,
            genesis_manifest_sha256=config.genesis_manifest_sha256,
            generation=config.expected_generation,
            global_step=config.expected_global_step,
            world_size=config.expected_world_size,
            pointer_status=config.expected_pointer_status,
            commit_sha256=config.expected_commit_sha256,
            manifest_sha256=config.expected_manifest_sha256,
            logical_state_sha256=config.expected_logical_state_sha256,
            cursor_epoch=cursor.epoch,
            cursor_batch=cursor.batch,
            cursor_sha256=cursor_sha256,
            replayed_batches=config.expected_replayed_batches,
            chain_length=config.expected_generation + 1,
            latest_generation=0,
            latest_commit_sha256=config.expected_latest_commit_sha256,
            latest_manifest_sha256=config.expected_latest_manifest_sha256,
        )
    except (AttributeError, TypeError, ValueError) as error:
        raise DemoRecoveryProcessError(
            "recovery evidence could not be bound to trusted inputs"
        ) from error
    if evidence != expected:
        raise DemoRecoveryProcessError(
            "recovery evidence differs from trusted config, cursor, or child PID"
        )
    return evidence


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise DemoRecoveryProcessError(message)


def _cursor_after_steps(ledger: object, steps: int) -> object:
    from shardlift.ledger import DataLedger, LedgerCursor

    _require(type(ledger) is DataLedger, "internal ledger type differs")
    typed_ledger = cast(DataLedger, ledger)
    _integer(steps, name="steps", minimum=0, maximum=DEMO_ATTEMPTED_GLOBAL_STEP)
    cursor = DataLedger.initial_cursor()
    for _ in range(steps):
        cursor = typed_ledger.next_cursor(cursor)
    _require(type(cursor) is LedgerCursor, "derived cursor type differs")
    return cursor


def _recover(config: DemoRecoveryConfig) -> DemoRecoveryEvidence:
    from shardlift.checkpoint_authority import (
        CheckpointExpectations,
        PointerStatus,
        RollbackAnchors,
        VerifiedCheckpointHead,
    )
    from shardlift.checkpoint_store import CheckpointStore
    from shardlift.fashion_mnist import load_fashion_mnist
    from shardlift.ledger import DataLedger, LedgerCursor, step_cursor_sha256
    from shardlift.workload import FashionMNISTWorkload

    if type(config) is not DemoRecoveryConfig:
        raise DemoRecoveryProcessUsageError("recovery config must use the exact type")
    config.__post_init__()
    dataset = load_fashion_mnist(config.cache_directory)
    _require(dataset.train.count == DEMO_MAX_SAMPLE_COUNT, "train split count differs")
    _require(dataset.test.count == 10_000, "test split count differs")
    _require(config.subset_count <= dataset.train.count, "subset exceeds train split")
    workload = FashionMNISTWorkload(
        dataset.train,
        tuple(range(config.subset_count)),
        run_seed=config.run_seed,
        model_seed=config.model_seed,
        source_commit=dataset.source_commit,
    )
    observed_identity = (
        workload.dataset_sha256,
        workload.config_sha256,
        workload.workload_sha256,
    )
    expected_identity = (
        config.dataset_sha256,
        config.config_sha256,
        config.workload_sha256,
    )
    _require(observed_identity == expected_identity, "workload identity differs")
    ledger = DataLedger(
        workload.sample_ids,
        run_seed=workload.run_seed,
        dataset_sha256=workload.dataset_sha256,
        config_sha256=workload.config_sha256,
    )
    expectations = CheckpointExpectations(
        run_id=config.run_id,
        config_sha256=workload.config_sha256,
        dataset_sha256=workload.dataset_sha256,
        ledger=ledger,
        model_spec=workload.model_spec,
        optimizer=workload.adamw,
    )
    anchors = RollbackAnchors(
        minimum_generation=config.minimum_generation,
        required_ancestor_commit_sha256=config.required_ancestor_commit_sha256,
    )
    with CheckpointStore.open(config.checkpoint_root) as store:
        recovered = store.recover(
            expectations,
            limits=DEMO_SCAN_LIMITS,
            anchors=anchors,
            lock_timeout_seconds=30.0,
        )
    _require(type(recovered) is VerifiedCheckpointHead, "recovery did not select a head")
    head = cast(VerifiedCheckpointHead, recovered)
    manifest = head.manifest
    manifest_sha256 = head.head.verified_manifest.manifest_sha256
    observed_head = (
        manifest.generation,
        manifest.global_step,
        manifest.topology.world_size,
        head.pointer_status.value,
        head.head.commit_sha256,
        manifest_sha256,
        manifest.roots.logical_state_sha256,
    )
    expected_head = (
        config.expected_generation,
        config.expected_global_step,
        config.expected_world_size,
        config.expected_pointer_status,
        config.expected_commit_sha256,
        config.expected_manifest_sha256,
        config.expected_logical_state_sha256,
    )
    _require(observed_head == expected_head, "recovered head identity differs")
    _require(manifest.run_id == config.run_id, "manifest run identity differs")
    _require(manifest.config_sha256 == config.config_sha256, "manifest config differs")
    _require(manifest.dataset_sha256 == config.dataset_sha256, "manifest dataset differs")
    _require(
        tuple(node.generation for node in head.chain)
        == tuple(range(config.expected_generation + 1)),
        "authority chain generations differ",
    )
    _require(
        head.chain[-1].commit_sha256 == config.required_ancestor_commit_sha256,
        "selected head differs from the rollback anchor",
    )

    cursor = manifest.data_cursor.cursor
    _require(type(cursor) is LedgerCursor, "manifest cursor type differs")
    derived_cursor = _cursor_after_steps(ledger, config.expected_global_step)
    _require(cursor == derived_cursor, "manifest cursor differs from the ledger")
    cursor_global_step = cursor.epoch * ledger.batches_per_epoch + cursor.batch
    _require(
        cursor_global_step == config.expected_global_step,
        "cursor-derived global step differs",
    )
    replayed_batches = DEMO_ATTEMPTED_GLOBAL_STEP - cursor_global_step
    _require(
        replayed_batches == config.expected_replayed_batches,
        "cursor-derived replay count differs",
    )

    latest = head.latest
    _require(latest is not None, "crash-recovery LATEST is missing")
    if latest is None:  # pragma: no cover - _require above already rejects None
        raise DemoRecoveryProcessError("crash-recovery LATEST is missing")
    genesis = head.chain[0]
    genesis_manifest_sha256 = genesis.verified_manifest.manifest_sha256
    _require(
        genesis.commit_sha256 == config.genesis_commit_sha256,
        "genesis commit identity differs",
    )
    _require(
        genesis_manifest_sha256 == config.genesis_manifest_sha256,
        "genesis manifest identity differs",
    )
    _require(latest.generation == 0, "crash-recovery LATEST generation differs")
    _require(latest.run_id == config.run_id, "LATEST run identity differs")
    _require(
        latest.commit_sha256 == config.expected_latest_commit_sha256,
        "LATEST commit differs",
    )
    _require(
        latest.manifest_sha256 == config.expected_latest_manifest_sha256,
        "LATEST manifest differs",
    )
    expected_pointer = (
        PointerStatus.CURRENT if config.expected_generation == 0 else PointerStatus.STALE
    )
    _require(head.pointer_status is expected_pointer, "LATEST classification differs")

    cursor_digest = step_cursor_sha256(epoch=cursor.epoch, batch=cursor.batch)
    evidence = DemoRecoveryEvidence(
        process_pid=os.getpid(),
        barrier=config.barrier,
        recovery_config_sha256=recovery_config_sha256(config),
        run_id=config.run_id,
        dataset_sha256=config.dataset_sha256,
        config_sha256=config.config_sha256,
        workload_sha256=config.workload_sha256,
        minimum_generation=config.minimum_generation,
        required_ancestor_commit_sha256=config.required_ancestor_commit_sha256,
        genesis_commit_sha256=genesis.commit_sha256,
        genesis_manifest_sha256=genesis_manifest_sha256,
        generation=manifest.generation,
        global_step=manifest.global_step,
        world_size=manifest.topology.world_size,
        pointer_status=head.pointer_status.value,
        commit_sha256=head.head.commit_sha256,
        manifest_sha256=manifest_sha256,
        logical_state_sha256=manifest.roots.logical_state_sha256,
        cursor_epoch=cursor.epoch,
        cursor_batch=cursor.batch,
        cursor_sha256=cursor_digest,
        replayed_batches=replayed_batches,
        chain_length=len(head.chain),
        latest_generation=latest.generation,
        latest_commit_sha256=latest.commit_sha256,
        latest_manifest_sha256=latest.manifest_sha256,
    )
    return validate_recovery_evidence(evidence, config, os.getpid())


def _config_hex(raw: object) -> bytes:
    maximum_characters = 2 * RECOVERY_CONFIG_MAX_BYTES
    if (
        type(raw) is not str
        or not raw
        or len(raw) > maximum_characters
        or len(raw) % 2 != 0
        or any(character not in "0123456789abcdef" for character in raw)
    ):
        raise DemoRecoveryProcessUsageError("config must be bounded lowercase hexadecimal")
    return bytes.fromhex(raw)


def _arguments(argv: Sequence[str] | None) -> DemoRecoveryConfig:
    raw = tuple(sys.argv[1:] if argv is None else argv)
    if len(raw) != 2 or any(type(item) is not str for item in raw) or raw[0] != "--config-hex":
        raise DemoRecoveryProcessUsageError("recovery argument vector is not canonical")
    return decode_recovery_config(_config_hex(raw[1]))


def recovery_argv(
    config: DemoRecoveryConfig,
    *,
    executable: str | os.PathLike[str] = sys.executable,
) -> tuple[str, ...]:
    """Return the exact isolated module invocation for a validated config."""
    executable_path = _path(executable, name="executable")
    return (
        os.fspath(executable_path),
        "-I",
        "-B",
        "-m",
        "shardlift.demo_recovery_process",
        "--config-hex",
        encode_recovery_config(config).hex(),
    )


def _require_isolated_invocation() -> None:
    if sys.flags.isolated != 1 or not sys.dont_write_bytecode:
        raise DemoRecoveryProcessUsageError(
            "recovery requires an isolated bytecode-free interpreter"
        )


def _stderr(message: str) -> None:
    encoded = f"shardlift-demo-recovery: {message}\n".encode(
        "ascii",
        errors="backslashreplace",
    )
    try:
        os.write(2, encoded[:MAX_STDERR_BYTES])
    except OSError:
        pass


def _stdout(encoded: bytes) -> None:
    offset = 0
    while offset < len(encoded):
        written = os.write(1, encoded[offset:])
        if written <= 0:
            raise DemoRecoveryProcessError("stdout write made no progress")
        offset += written


def main(argv: Sequence[str] | None = None) -> int:
    """Run fresh recovery and emit one exact evidence document on success."""
    try:
        _require_isolated_invocation()
        config = _arguments(argv)
    except DemoRecoveryProcessUsageError:
        _stderr("invalid invocation")
        return EXIT_USAGE_ERROR

    try:
        evidence = _recover(config)
        validated = validate_recovery_evidence(evidence, config, os.getpid())
        _stdout(encode_recovery_evidence(validated))
    except Exception:
        _stderr("runtime failure")
        return EXIT_RUNTIME_FAILURE
    return EXIT_SUCCESS


if __name__ == "__main__":  # pragma: no cover - exercised by subprocess tests
    raise SystemExit(main())


__all__ = [
    "DEMO_ATTEMPTED_GLOBAL_STEP",
    "EXIT_RUNTIME_FAILURE",
    "EXIT_SUCCESS",
    "EXIT_USAGE_ERROR",
    "MAX_STDERR_BYTES",
    "RECOVERY_CONFIG_MAX_BYTES",
    "RECOVERY_CONFIG_SCHEMA",
    "RECOVERY_EVIDENCE_MAX_BYTES",
    "RECOVERY_EVIDENCE_SCHEMA",
    "DemoRecoveryConfig",
    "DemoRecoveryEvidence",
    "DemoRecoveryProcessError",
    "DemoRecoveryProcessUsageError",
    "decode_recovery_config",
    "decode_recovery_evidence",
    "encode_recovery_config",
    "encode_recovery_evidence",
    "main",
    "recovery_argv",
    "recovery_config_sha256",
    "validate_recovery_evidence",
]
