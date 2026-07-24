"""Isolated checkpoint-publisher child for the public killer demo.

Only bounded identities, deterministic seeds, paths, and one owned fault-control
descriptor cross the exec boundary.  The child reloads the pinned dataset,
rebuilds the expected training state, and refuses to publish unless its derived
candidate matches the parent supervisor's independently predicted identities.
"""

from __future__ import annotations

import os
import sys
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final, cast

from shardlift.canonical import (
    CanonicalJSONError,
    JSONValue,
    decode_canonical_json,
    encode_canonical_json,
)
from shardlift.checkpoint_faults import MAX_FAULT_TIMEOUT_SECONDS, CheckpointFaultControl
from shardlift.killer_demo import (
    DEMO_MAX_SAMPLE_COUNT,
    DEMO_MAX_SEED,
    DEMO_SCAN_LIMITS,
    DEMO_WORLD_SIZE,
    MAX_DEMO_PATH_BYTES,
)
from shardlift.ledger import GLOBAL_BATCH_SIZE

warnings.filterwarnings(
    "ignore",
    message=r"Failed to initialize NumPy: No module named 'numpy'.*",
    category=UserWarning,
    module=r"torch\..*",
)

PUBLISHER_CONFIG_SCHEMA: Final = "shardlift.demo-checkpoint-publisher.v1"
PUBLISHER_CONFIG_MAX_BYTES: Final = 8 * 1_024
PUBLISHER_CONFIG_MAX_DEPTH: Final = 1
PUBLISHER_CONFIG_MAX_ITEMS: Final = 16
EXIT_SUCCESS: Final = 0
EXIT_RUNTIME_FAILURE: Final = 1
EXIT_USAGE_ERROR: Final = 2
MAX_STDERR_BYTES: Final = 512
MAX_CONTROL_FD: Final = (1 << 31) - 1

_LOWER_HEX: Final = frozenset("0123456789abcdef")
_CONFIG_FIELDS: Final = frozenset(
    (
        "schema",
        "checkpoint_root",
        "cache_directory",
        "run_id",
        "run_seed",
        "model_seed",
        "subset_count",
        "dataset_sha256",
        "config_sha256",
        "workload_sha256",
        "parent_commit_sha256",
        "parent_manifest_sha256",
        "expected_candidate_commit_sha256",
        "expected_candidate_manifest_sha256",
        "expected_candidate_logical_state_sha256",
    )
)


class DemoCheckpointProcessError(RuntimeError):
    """The isolated publisher could not prove or publish its exact candidate."""


class DemoCheckpointProcessUsageError(ValueError):
    """The isolated publisher invocation or canonical config is invalid."""


def _path(value: object, *, name: str) -> Path:
    try:
        raw = os.fspath(cast(str | os.PathLike[str], value))
    except TypeError as error:
        raise DemoCheckpointProcessUsageError(f"{name} must be a path") from error
    if type(raw) is not str or not raw or "\x00" in raw:
        raise DemoCheckpointProcessUsageError(f"{name} must be a non-empty text path")
    path = Path(raw)
    if not path.is_absolute() or ".." in path.parts or str(path) != raw:
        raise DemoCheckpointProcessUsageError(
            f"{name} must use an exact normalized absolute spelling"
        )
    try:
        encoded = os.fsencode(raw)
    except UnicodeEncodeError as error:
        raise DemoCheckpointProcessUsageError(f"{name} is not filesystem-encodable") from error
    if len(encoded) > MAX_DEMO_PATH_BYTES:
        raise DemoCheckpointProcessUsageError(f"{name} exceeds its path byte budget")
    return path


def _paths_overlap(first: Path, second: Path) -> bool:
    return first == second or first.is_relative_to(second) or second.is_relative_to(first)


def _require_separate_roots(checkpoint_root: Path, cache_directory: Path) -> None:
    if _paths_overlap(checkpoint_root, cache_directory):
        raise DemoCheckpointProcessUsageError(
            "checkpoint_root and cache_directory must not contain one another"
        )
    try:
        resolved_checkpoint = checkpoint_root.resolve(strict=False)
        resolved_cache = cache_directory.resolve(strict=False)
    except (OSError, RuntimeError) as error:
        raise DemoCheckpointProcessUsageError(
            "checkpoint_root and cache_directory cannot be resolved safely"
        ) from error
    if _paths_overlap(resolved_checkpoint, resolved_cache):
        raise DemoCheckpointProcessUsageError(
            "checkpoint_root and cache_directory must not contain one another"
        )


def _integer(value: object, *, name: str, minimum: int, maximum: int) -> int:
    if type(value) is not int or not minimum <= value <= maximum:
        raise DemoCheckpointProcessUsageError(
            f"{name} must be an integer in [{minimum}, {maximum}]"
        )
    return value


def _digest(value: object, *, name: str) -> str:
    if type(value) is not str or len(value) != 64 or not set(value) <= _LOWER_HEX:
        raise DemoCheckpointProcessUsageError(f"{name} must be a lowercase SHA-256 digest")
    return value


@dataclass(frozen=True, slots=True, kw_only=True)
class DemoPublisherConfig:
    """All non-secret identities needed to reconstruct one generation-one commit."""

    checkpoint_root: Path
    cache_directory: Path
    run_id: str
    run_seed: int
    model_seed: int
    subset_count: int
    dataset_sha256: str
    config_sha256: str
    workload_sha256: str
    parent_commit_sha256: str
    parent_manifest_sha256: str
    expected_candidate_commit_sha256: str
    expected_candidate_manifest_sha256: str
    expected_candidate_logical_state_sha256: str

    def __post_init__(self) -> None:
        if type(self) is not DemoPublisherConfig:
            raise DemoCheckpointProcessUsageError("publisher config must use the exact type")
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
            raise DemoCheckpointProcessUsageError(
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
            "parent_commit_sha256",
            "parent_manifest_sha256",
            "expected_candidate_commit_sha256",
            "expected_candidate_manifest_sha256",
            "expected_candidate_logical_state_sha256",
        ):
            _digest(getattr(self, name), name=name)
        object.__setattr__(self, "checkpoint_root", checkpoint_root)
        object.__setattr__(self, "cache_directory", cache_directory)
        object.__setattr__(self, "subset_count", subset_count)
        object.__setattr__(self, "run_seed", run_seed)
        object.__setattr__(self, "model_seed", model_seed)


def _config_document(value: DemoPublisherConfig) -> dict[str, JSONValue]:
    value.__post_init__()
    return {
        "schema": PUBLISHER_CONFIG_SCHEMA,
        "checkpoint_root": os.fspath(value.checkpoint_root),
        "cache_directory": os.fspath(value.cache_directory),
        "run_id": value.run_id,
        "run_seed": value.run_seed,
        "model_seed": value.model_seed,
        "subset_count": value.subset_count,
        "dataset_sha256": value.dataset_sha256,
        "config_sha256": value.config_sha256,
        "workload_sha256": value.workload_sha256,
        "parent_commit_sha256": value.parent_commit_sha256,
        "parent_manifest_sha256": value.parent_manifest_sha256,
        "expected_candidate_commit_sha256": value.expected_candidate_commit_sha256,
        "expected_candidate_manifest_sha256": value.expected_candidate_manifest_sha256,
        "expected_candidate_logical_state_sha256": (value.expected_candidate_logical_state_sha256),
    }


def encode_publisher_config(value: DemoPublisherConfig) -> bytes:
    """Encode one exact child config using the bounded canonical profile."""
    if type(value) is not DemoPublisherConfig:
        raise DemoCheckpointProcessUsageError("publisher config must use the exact type")
    try:
        return encode_canonical_json(
            _config_document(value),
            max_bytes=PUBLISHER_CONFIG_MAX_BYTES,
            max_depth=PUBLISHER_CONFIG_MAX_DEPTH,
            max_items=PUBLISHER_CONFIG_MAX_ITEMS,
        )
    except DemoCheckpointProcessUsageError:
        raise
    except (CanonicalJSONError, TypeError, ValueError) as error:
        raise DemoCheckpointProcessUsageError(
            "publisher config cannot be encoded canonically"
        ) from error


def decode_publisher_config(encoded: bytes) -> DemoPublisherConfig:
    """Decode one closed, canonical child config under hard byte/shape limits."""
    if type(encoded) is not bytes or not encoded or len(encoded) > PUBLISHER_CONFIG_MAX_BYTES:
        raise DemoCheckpointProcessUsageError("publisher config exceeds its byte budget")
    try:
        decoded = decode_canonical_json(
            encoded,
            max_bytes=PUBLISHER_CONFIG_MAX_BYTES,
            max_depth=PUBLISHER_CONFIG_MAX_DEPTH,
            max_items=PUBLISHER_CONFIG_MAX_ITEMS,
        )
    except (CanonicalJSONError, TypeError, ValueError) as error:
        raise DemoCheckpointProcessUsageError("publisher config is not canonical JSON") from error
    if type(decoded) is not dict or set(decoded) != _CONFIG_FIELDS:
        raise DemoCheckpointProcessUsageError("publisher config schema is closed")
    document = cast(dict[str, object], decoded)
    if document["schema"] != PUBLISHER_CONFIG_SCHEMA or type(document["schema"]) is not str:
        raise DemoCheckpointProcessUsageError("publisher config schema is unsupported")
    try:
        return DemoPublisherConfig(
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
            parent_commit_sha256=_digest(
                document["parent_commit_sha256"], name="parent_commit_sha256"
            ),
            parent_manifest_sha256=_digest(
                document["parent_manifest_sha256"], name="parent_manifest_sha256"
            ),
            expected_candidate_commit_sha256=_digest(
                document["expected_candidate_commit_sha256"],
                name="expected_candidate_commit_sha256",
            ),
            expected_candidate_manifest_sha256=_digest(
                document["expected_candidate_manifest_sha256"],
                name="expected_candidate_manifest_sha256",
            ),
            expected_candidate_logical_state_sha256=_digest(
                document["expected_candidate_logical_state_sha256"],
                name="expected_candidate_logical_state_sha256",
            ),
        )
    except KeyError as error:
        raise DemoCheckpointProcessUsageError("publisher config schema is incomplete") from error


def _logical_root(expectations: object, oracle: object) -> str:
    from shardlift.checkpoint_authority import CheckpointExpectations
    from shardlift.messages import step_cursor_sha256
    from shardlift.oracle import OracleStepResult
    from shardlift.tensor_runtime import logical_run_state_root

    if type(expectations) is not CheckpointExpectations or type(oracle) is not OracleStepResult:
        raise DemoCheckpointProcessError("internal oracle context is invalid")
    return logical_run_state_root(
        run_id=expectations.run_id,
        config_sha256=expectations.config_sha256,
        dataset_sha256=expectations.dataset_sha256,
        model_schema_sha256=expectations.model_spec.sha256,
        global_step=oracle.global_step,
        next_cursor_sha256=step_cursor_sha256(
            epoch=oracle.next_cursor.epoch,
            batch=oracle.next_cursor.batch,
        ),
        model_root=oracle.model_root,
        optimizer_root=oracle.optimizer_root,
    )


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise DemoCheckpointProcessError(message)


def _publish(config: DemoPublisherConfig, control_fd: int) -> None:
    from shardlift.checkpoint_authority import (
        CheckpointExpectations,
        PointerStatus,
        RollbackAnchors,
        VerifiedCheckpointHead,
    )
    from shardlift.checkpoint_plans import (
        CommittedCheckpointState,
        prepare_training_publication,
    )
    from shardlift.checkpoint_schema import (
        CheckpointCommit,
        ManifestObjectState,
        ManifestRoots,
        manifest_sha256,
    )
    from shardlift.checkpoint_store import CheckpointStore
    from shardlift.checkpoint_writer import CheckpointWriter
    from shardlift.fashion_mnist import load_fashion_mnist
    from shardlift.ledger import DataLedger
    from shardlift.oracle import run_oracle_step
    from shardlift.workload import FashionMNISTWorkload

    with CheckpointFaultControl.adopt(
        control_fd,
        timeout_seconds=MAX_FAULT_TIMEOUT_SECONDS,
    ) as control:
        dataset = load_fashion_mnist(config.cache_directory)
        _require(dataset.train.count == DEMO_MAX_SAMPLE_COUNT, "train split count differs")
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
            minimum_generation=0,
            required_ancestor_commit_sha256=config.parent_commit_sha256,
        )
        with CheckpointStore.open(config.checkpoint_root) as store:
            recovered = store.recover(
                expectations,
                limits=DEMO_SCAN_LIMITS,
                anchors=anchors,
                lock_timeout_seconds=30.0,
            )
        _require(type(recovered) is VerifiedCheckpointHead, "genesis was not recovered")
        parent = cast(VerifiedCheckpointHead, recovered)
        _require(parent.manifest.generation == 0, "parent generation is not zero")
        _require(parent.manifest.global_step == 1, "genesis global step is not one")
        _require(parent.manifest.topology.world_size == DEMO_WORLD_SIZE, "parent is not W4")
        _require(parent.manifest.lineage.operation == "snapshot", "parent is not a snapshot")
        _require(parent.pointer_status is PointerStatus.CURRENT, "genesis LATEST is not current")
        _require(len(parent.chain) == 1, "genesis authority contains extra generations")
        _require(
            parent.head.commit_sha256 == config.parent_commit_sha256,
            "parent commit differs",
        )
        _require(
            parent.head.verified_manifest.manifest_sha256 == config.parent_manifest_sha256,
            "parent manifest differs",
        )

        first_plan = ledger.plan(ledger.initial_cursor(), world_size=DEMO_WORLD_SIZE)
        step_one = run_oracle_step(workload, first_plan)
        _require(
            parent.manifest.data_cursor.cursor == step_one.next_cursor, "genesis cursor differs"
        )
        _require(parent.object_state.model_chunks == step_one.model_chunks, "genesis model differs")
        _require(parent.object_state.optimizer_states == step_one.states, "genesis state differs")
        _require(
            parent.manifest.roots.model_state_sha256 == step_one.model_root, "model root differs"
        )
        _require(
            parent.manifest.roots.optimizer_state_sha256 == step_one.optimizer_root,
            "optimizer root differs",
        )
        _require(
            parent.manifest.roots.training_state_sha256 == step_one.training_root,
            "training root differs",
        )
        _require(
            parent.manifest.roots.logical_state_sha256 == _logical_root(expectations, step_one),
            "logical root differs",
        )

        second_plan = ledger.plan(step_one.next_cursor, world_size=DEMO_WORLD_SIZE)
        step_two = run_oracle_step(workload, second_plan, prior_states=step_one.states)
        candidate_logical_root = _logical_root(expectations, step_two)
        state = CommittedCheckpointState(
            source_logical_state_sha256=parent.manifest.roots.logical_state_sha256,
            world_size=DEMO_WORLD_SIZE,
            global_step=step_two.global_step,
            next_cursor=step_two.next_cursor,
            object_state=ManifestObjectState(
                model_chunks=step_two.model_chunks,
                optimizer_states=step_two.states,
            ),
            roots=ManifestRoots(
                model_state_sha256=step_two.model_root,
                optimizer_state_sha256=step_two.optimizer_root,
                training_state_sha256=step_two.training_root,
                logical_state_sha256=candidate_logical_root,
            ),
        )
        publication = prepare_training_publication(state, parent, expectations)
        candidate_manifest_sha256 = manifest_sha256(publication.plan.manifest)
        candidate_commit = CheckpointCommit(
            run_id=config.run_id,
            generation=publication.plan.manifest.generation,
            parent_commit_sha256=parent.head.commit_sha256,
            parent_manifest_sha256=parent.head.verified_manifest.manifest_sha256,
            manifest_sha256=candidate_manifest_sha256,
            state_root_sha256=publication.plan.manifest.roots.logical_state_sha256,
        )
        _require(
            candidate_commit.sha256 == config.expected_candidate_commit_sha256,
            "candidate commit differs",
        )
        _require(
            candidate_manifest_sha256 == config.expected_candidate_manifest_sha256,
            "candidate manifest differs",
        )
        _require(
            candidate_logical_root == config.expected_candidate_logical_state_sha256,
            "candidate logical root differs",
        )

        with CheckpointWriter.open(config.checkpoint_root) as writer:
            result = writer.publish(
                publication.plan,
                expectations,
                expected_parent=publication.expected_parent,
                limits=DEMO_SCAN_LIMITS,
                anchors=anchors,
                lock_timeout_seconds=30.0,
                fault_callback=control.emit,
            )
        _require(result.pointer_warning is None, "publisher completed with pointer warning")
        _require(result.cleanup_warning is None, "publisher completed with cleanup warning")
        _require(result.head.head.commit == candidate_commit, "published commit differs")
        _require(result.head.manifest == publication.plan.manifest, "published manifest differs")
        _require(result.head.pointer_status is PointerStatus.CURRENT, "published LATEST differs")


def _control_fd(raw: object) -> int:
    if type(raw) is not str or not raw or not raw.isascii() or not raw.isdecimal():
        raise DemoCheckpointProcessUsageError("control fd is not canonical decimal")
    if len(raw) > 10 or (raw != "0" and raw.startswith("0")):
        raise DemoCheckpointProcessUsageError("control fd is not canonical decimal")
    value = int(raw)
    if value <= 2 or value > MAX_CONTROL_FD:
        raise DemoCheckpointProcessUsageError("control fd is outside its permitted range")
    return value


def _config_hex(raw: object) -> bytes:
    maximum_characters = 2 * PUBLISHER_CONFIG_MAX_BYTES
    if (
        type(raw) is not str
        or not raw
        or len(raw) > maximum_characters
        or len(raw) % 2 != 0
        or any(character not in "0123456789abcdef" for character in raw)
    ):
        raise DemoCheckpointProcessUsageError("config must be bounded lowercase hexadecimal")
    return bytes.fromhex(raw)


def _arguments(argv: Sequence[str] | None) -> tuple[DemoPublisherConfig, int]:
    raw = tuple(sys.argv[1:] if argv is None else argv)
    if (
        len(raw) != 4
        or any(type(item) is not str for item in raw)
        or raw[0] != "--config-hex"
        or raw[2] != "--control-fd"
    ):
        raise DemoCheckpointProcessUsageError("publisher argument vector is not canonical")
    return decode_publisher_config(_config_hex(raw[1])), _control_fd(raw[3])


def publisher_argv(
    config: DemoPublisherConfig,
    control_fd: int,
    *,
    executable: str | os.PathLike[str] = sys.executable,
) -> tuple[str, ...]:
    """Return the exact isolated direct-exec invocation for one publisher."""

    executable_path = _path(executable, name="executable")
    descriptor = _control_fd(str(control_fd))
    return (
        os.fspath(executable_path),
        "-I",
        "-B",
        "-m",
        "shardlift.demo_checkpoint_process",
        "--config-hex",
        encode_publisher_config(config).hex(),
        "--control-fd",
        str(descriptor),
    )


def _require_isolated_invocation() -> None:
    if sys.flags.isolated != 1 or not sys.dont_write_bytecode:
        raise DemoCheckpointProcessUsageError(
            "publisher requires an isolated bytecode-free interpreter"
        )


def _stderr(message: str) -> None:
    encoded = f"shardlift-demo-publisher: {message}\n".encode(
        "ascii",
        errors="backslashreplace",
    )
    try:
        os.write(2, encoded[:MAX_STDERR_BYTES])
    except OSError:
        pass


def main(argv: Sequence[str] | None = None) -> int:
    """Run the isolated publisher with bounded conventional exit codes."""
    try:
        _require_isolated_invocation()
        config, control_fd = _arguments(argv)
    except DemoCheckpointProcessUsageError:
        _stderr("invalid invocation")
        return EXIT_USAGE_ERROR

    try:
        _publish(config, control_fd)
    except Exception as error:
        _stderr(f"runtime failure: {type(error).__name__}")
        return EXIT_RUNTIME_FAILURE
    return EXIT_SUCCESS


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "EXIT_RUNTIME_FAILURE",
    "EXIT_SUCCESS",
    "EXIT_USAGE_ERROR",
    "MAX_CONTROL_FD",
    "MAX_STDERR_BYTES",
    "PUBLISHER_CONFIG_MAX_BYTES",
    "PUBLISHER_CONFIG_SCHEMA",
    "DemoCheckpointProcessError",
    "DemoCheckpointProcessUsageError",
    "DemoPublisherConfig",
    "decode_publisher_config",
    "encode_publisher_config",
    "main",
    "publisher_argv",
]
