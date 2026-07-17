"""Direct-exec child for the real training-checkpoint crash gate.

The command line carries only the checkpoint path, a rollback anchor, and the
owned fault-control descriptor.  Workload data and tensor state are rebuilt
inside this fresh interpreter from the fixed deterministic fixture seeds.
"""

from __future__ import annotations

import argparse
import os
import sys
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal, NoReturn, cast

_REPOSITORY_ROOT: Final = Path(__file__).resolve().parents[2]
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
    deterministic_fashion_mnist_workload,
    deterministic_fixture_ledger,
)
from shardlift.checkpoint_authority import (  # noqa: E402
    CheckpointExpectations,
    PointerStatus,
    RollbackAnchors,
    VerifiedCheckpointHead,
)
from shardlift.checkpoint_faults import CheckpointFaultControl  # noqa: E402
from shardlift.checkpoint_plans import (  # noqa: E402
    CommittedCheckpointState,
    prepare_training_publication,
)
from shardlift.checkpoint_schema import (  # noqa: E402
    CheckpointCommit,
    CheckpointManifest,
    ManifestObjectState,
    ManifestRoots,
    manifest_sha256,
)
from shardlift.checkpoint_store import CheckpointScanLimits, CheckpointStore  # noqa: E402
from shardlift.checkpoint_writer import CheckpointWriter  # noqa: E402
from shardlift.ledger import DataLedger  # noqa: E402
from shardlift.messages import step_cursor_sha256  # noqa: E402
from shardlift.oracle import OracleStepResult, run_oracle_step  # noqa: E402
from shardlift.tensor_runtime import logical_run_state_root  # noqa: E402
from shardlift.workload import FashionMNISTWorkload  # noqa: E402

Mode = Literal["publish", "recover"]
RecoveryOutcome = Literal["precommit-current", "postrename-stale"]

FIXTURE_SEED: Final = 101
RUN_SEED: Final = 211
MODEL_SEED: Final = 307
RUN_ID: Final = "a" * 64
WORLD_SIZE: Final = 4

EXIT_SUCCESS: Final = 0
EXIT_RUNTIME_FAILURE: Final = 1
EXIT_USAGE_ERROR: Final = 2
MAX_STDERR_BYTES: Final = 512
MAX_CONTROL_FD: Final = (1 << 31) - 1
_LOWER_HEX: Final = frozenset("0123456789abcdef")
_GATE_SCAN_LIMITS: Final = CheckpointScanLimits(
    max_commit_entries=4,
    max_manifest_entries=8,
    max_object_fanout_entries=256,
    max_object_entries_per_fanout=512,
    max_total_object_entries=512,
    max_staging_entries=4,
    max_staged_entries_per_transaction=8,
    max_total_staged_entries=16,
    max_ref_entries=4,
    max_total_content_read_bytes=16 * 1024 * 1024,
)
_PUBLISH_OPTIONS: Final = frozenset(("--mode", "--root", "--genesis-commit-sha256", "--control-fd"))
_RECOVER_OPTIONS: Final = frozenset(
    (
        "--mode",
        "--root",
        "--recovery-outcome",
        "--minimum-generation",
        "--required-ancestor-commit-sha256",
    )
)
_ALL_OPTIONS: Final = _PUBLISH_OPTIONS | _RECOVER_OPTIONS


class _UsageError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class _Invocation:
    mode: Mode
    root: Path
    genesis_commit_sha256: str | None
    control_fd: int | None
    recovery_outcome: RecoveryOutcome | None
    minimum_generation: int | None
    required_ancestor_commit_sha256: str | None


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        del message
        raise _UsageError("invalid helper invocation")


def _parser() -> _Parser:
    parser = _Parser(
        prog="real_checkpoint_crash_exec.py",
        allow_abbrev=False,
        add_help=False,
    )
    parser.add_argument("--mode", required=True)
    parser.add_argument("--root", required=True)
    parser.add_argument("--genesis-commit-sha256")
    parser.add_argument("--control-fd")
    parser.add_argument("--recovery-outcome")
    parser.add_argument("--minimum-generation")
    parser.add_argument("--required-ancestor-commit-sha256")
    return parser


def _root_path(raw: object) -> Path:
    if type(raw) is not str or not raw or "\x00" in raw:
        raise _UsageError("invalid checkpoint root")
    try:
        encoded = os.fsencode(raw)
    except UnicodeEncodeError as error:
        raise _UsageError("invalid checkpoint root") from error
    if len(encoded) > 4_096:
        raise _UsageError("checkpoint root is too long")
    path = Path(raw)
    if not path.is_absolute():
        raise _UsageError("checkpoint root must be absolute")
    return path


def _digest(raw: object) -> str:
    if type(raw) is not str or len(raw) != 64 or not set(raw) <= _LOWER_HEX:
        raise _UsageError("invalid commit digest")
    return raw


def _minimum_generation(raw: object) -> int:
    if type(raw) is not str or not raw or not raw.isascii() or not raw.isdecimal():
        raise _UsageError("invalid minimum generation")
    if len(raw) > 19 or (raw != "0" and raw.startswith("0")):
        raise _UsageError("minimum generation is not canonical")
    try:
        value = int(raw)
    except ValueError as error:
        raise _UsageError("invalid minimum generation") from error
    if value < 0 or value > (1 << 63) - 1:
        raise _UsageError("minimum generation is out of range")
    return value


def _control_fd(raw: object) -> int:
    if type(raw) is not str or not raw or not raw.isascii() or not raw.isdecimal():
        raise _UsageError("invalid control fd")
    if len(raw) > 10:
        raise _UsageError("control fd is too long")
    if raw != "0" and raw.startswith("0"):
        raise _UsageError("control fd is not canonical")
    try:
        value = int(raw)
    except ValueError as error:
        raise _UsageError("invalid control fd") from error
    if value <= 2 or value > MAX_CONTROL_FD:
        raise _UsageError("control fd is out of range")
    return value


def _require_isolated_invocation() -> None:
    if sys.flags.isolated != 1 or not sys.dont_write_bytecode:
        raise _UsageError("helper requires an isolated bytecode-free interpreter")


def _stderr(message: str) -> None:
    encoded = f"shardlift-real-crash-child: {message}\n".encode(
        "ascii",
        errors="backslashreplace",
    )
    try:
        os.write(2, encoded[:MAX_STDERR_BYTES])
    except OSError:
        pass


def _context() -> tuple[CheckpointExpectations, FashionMNISTWorkload, DataLedger]:
    workload = deterministic_fashion_mnist_workload(
        fixture_seed=FIXTURE_SEED,
        run_seed=RUN_SEED,
        model_seed=MODEL_SEED,
    )
    ledger = deterministic_fixture_ledger(workload)
    expectations = CheckpointExpectations(
        run_id=RUN_ID,
        config_sha256=workload.config_sha256,
        dataset_sha256=workload.dataset_sha256,
        ledger=ledger,
        model_spec=workload.model_spec,
        optimizer=workload.adamw,
    )
    return expectations, workload, ledger


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def _logical_root(
    expectations: CheckpointExpectations,
    oracle: OracleStepResult,
) -> str:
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


def _require_checkpoint_state(
    manifest: CheckpointManifest,
    object_state: ManifestObjectState,
    oracle: OracleStepResult,
    expectations: CheckpointExpectations,
    *,
    label: str,
) -> None:
    _require(manifest.global_step == oracle.global_step, f"{label} global step differs")
    _require(
        manifest.data_cursor.cursor == oracle.next_cursor,
        f"{label} cursor differs",
    )
    _require(object_state.model_chunks == oracle.model_chunks, f"{label} model bytes differ")
    _require(object_state.optimizer_states == oracle.states, f"{label} optimizer bytes differ")
    _require(
        manifest.roots.model_state_sha256 == oracle.model_root,
        f"{label} model root differs",
    )
    _require(
        manifest.roots.optimizer_state_sha256 == oracle.optimizer_root,
        f"{label} optimizer root differs",
    )
    _require(
        manifest.roots.training_state_sha256 == oracle.training_root,
        f"{label} training root differs",
    )
    _require(
        manifest.roots.logical_state_sha256 == _logical_root(expectations, oracle),
        f"{label} logical root differs",
    )


def _require_latest_points_to(
    head: VerifiedCheckpointHead,
    *,
    generation: int,
    commit_sha256: str,
    manifest_sha256_value: str,
) -> None:
    latest = head.latest
    _require(latest is not None, "LATEST is missing")
    if latest is None:
        raise RuntimeError("LATEST is missing")
    _require(latest.run_id == RUN_ID, "LATEST run ID differs")
    _require(latest.generation == generation, "LATEST generation differs")
    _require(latest.commit_sha256 == commit_sha256, "LATEST commit differs")
    _require(latest.manifest_sha256 == manifest_sha256_value, "LATEST manifest differs")


def _recover_and_verify(
    root: Path,
    *,
    outcome: RecoveryOutcome,
    minimum_generation: int,
    required_ancestor_commit_sha256: str,
) -> tuple[
    VerifiedCheckpointHead,
    CheckpointExpectations,
    FashionMNISTWorkload,
    DataLedger,
]:
    expectations, workload, ledger = _context()
    anchors = RollbackAnchors(
        minimum_generation=minimum_generation,
        required_ancestor_commit_sha256=required_ancestor_commit_sha256,
    )
    with CheckpointStore.open(root) as store:
        recovered = store.recover(
            expectations,
            limits=_GATE_SCAN_LIMITS,
            anchors=anchors,
            lock_timeout_seconds=30.0,
        )
    _require(type(recovered) is VerifiedCheckpointHead, "recovery did not select a verified head")
    head = cast(VerifiedCheckpointHead, recovered)
    _require(
        head.head.commit_sha256 == required_ancestor_commit_sha256,
        "selected head differs from the external rollback anchor",
    )

    initial_plan = ledger.plan(ledger.initial_cursor(), world_size=WORLD_SIZE)
    step_one = run_oracle_step(workload, initial_plan)
    genesis_node = head.chain[0]
    genesis_manifest = genesis_node.verified_manifest.manifest
    _require(genesis_node.generation == 0, "authority does not begin at generation zero")
    _require(genesis_node.parent_commit_sha256 is None, "genesis commit has a parent")
    _require(genesis_manifest.parent_manifest_sha256 is None, "genesis manifest has a parent")
    _require(genesis_manifest.topology.world_size == WORLD_SIZE, "genesis topology is not four")
    _require(genesis_manifest.lineage.operation == "snapshot", "genesis is not a snapshot")
    _require(genesis_manifest.lineage.source_world_size is None, "genesis has a source topology")
    _require(genesis_manifest.lineage.target_world_size == WORLD_SIZE, "genesis target differs")
    _require_checkpoint_state(
        genesis_manifest,
        genesis_node.verified_manifest.object_state,
        step_one,
        expectations,
        label="genesis",
    )
    _require_latest_points_to(
        head,
        generation=0,
        commit_sha256=genesis_node.commit_sha256,
        manifest_sha256_value=genesis_node.verified_manifest.manifest_sha256,
    )

    if outcome == "precommit-current":
        _require(minimum_generation == 0, "precommit recovery minimum is not zero")
        _require(len(head.chain) == 1, "precommit authority is not exactly genesis")
        _require(head.head is genesis_node, "precommit head is not genesis")
        _require(head.pointer_status is PointerStatus.CURRENT, "genesis LATEST is not current")
    else:
        _require(outcome == "postrename-stale", "recovery outcome is invalid")
        _require(minimum_generation == 1, "post-rename recovery minimum is not one")
        _require(len(head.chain) == 2, "post-rename authority is not two generations")
        training_node = head.chain[1]
        training_manifest = training_node.verified_manifest.manifest
        _require(training_node is head.head, "post-rename head is not generation one")
        _require(training_node.generation == 1, "post-rename generation is not one")
        _require(
            training_node.parent_commit_sha256 == genesis_node.commit_sha256,
            "training commit parent differs",
        )
        _require(
            training_node.commit.parent_manifest_sha256
            == genesis_node.verified_manifest.manifest_sha256,
            "training commit parent manifest differs",
        )
        _require(
            training_manifest.parent_manifest_sha256
            == genesis_node.verified_manifest.manifest_sha256,
            "training manifest parent differs",
        )
        _require(
            training_manifest.topology.world_size == WORLD_SIZE,
            "training topology is not four",
        )
        _require(
            training_manifest.lineage.operation == "training_checkpoint",
            "generation one is not a training checkpoint",
        )
        _require(
            training_manifest.lineage.source_world_size == WORLD_SIZE,
            "training source topology differs",
        )
        _require(
            training_manifest.lineage.target_world_size == WORLD_SIZE,
            "training target topology differs",
        )
        step_two_plan = ledger.plan(step_one.next_cursor, world_size=WORLD_SIZE)
        step_two = run_oracle_step(
            workload,
            step_two_plan,
            prior_states=step_one.states,
        )
        _require_checkpoint_state(
            training_manifest,
            training_node.verified_manifest.object_state,
            step_two,
            expectations,
            label="training checkpoint",
        )
        _require(head.pointer_status is PointerStatus.STALE, "post-rename LATEST is not stale")
    return head, expectations, workload, ledger


def _publish(root: Path, genesis_commit_sha256: str, control_fd: int) -> None:
    with CheckpointFaultControl.adopt(control_fd, timeout_seconds=300.0) as control:
        parent, expectations, workload, ledger = _recover_and_verify(
            root,
            outcome="precommit-current",
            minimum_generation=0,
            required_ancestor_commit_sha256=genesis_commit_sha256,
        )
        plan = ledger.plan(parent.manifest.data_cursor.cursor, world_size=WORLD_SIZE)
        oracle = run_oracle_step(
            workload,
            plan,
            prior_states=parent.object_state.optimizer_states,
        )
        logical_root = _logical_root(expectations, oracle)
        state = CommittedCheckpointState(
            source_logical_state_sha256=parent.manifest.roots.logical_state_sha256,
            world_size=WORLD_SIZE,
            global_step=oracle.global_step,
            next_cursor=oracle.next_cursor,
            object_state=ManifestObjectState(
                model_chunks=oracle.model_chunks,
                optimizer_states=oracle.states,
            ),
            roots=ManifestRoots(
                model_state_sha256=oracle.model_root,
                optimizer_state_sha256=oracle.optimizer_root,
                training_state_sha256=oracle.training_root,
                logical_state_sha256=logical_root,
            ),
        )
        publication = prepare_training_publication(state, parent, expectations)
        anchors = RollbackAnchors(
            minimum_generation=0,
            required_ancestor_commit_sha256=genesis_commit_sha256,
        )
        expected_commit = CheckpointCommit(
            run_id=RUN_ID,
            generation=publication.plan.manifest.generation,
            parent_commit_sha256=parent.head.commit_sha256,
            parent_manifest_sha256=parent.head.verified_manifest.manifest_sha256,
            manifest_sha256=manifest_sha256(publication.plan.manifest),
            state_root_sha256=publication.plan.manifest.roots.logical_state_sha256,
        )
        with CheckpointWriter.open(root) as writer:
            published = writer.publish(
                publication.plan,
                expectations,
                expected_parent=publication.expected_parent,
                limits=_GATE_SCAN_LIMITS,
                anchors=anchors,
                lock_timeout_seconds=30.0,
                fault_callback=control.emit,
            )
        _require(published.pointer_warning is None, "publication pointer warning is not empty")
        _require(published.cleanup_warning is None, "publication cleanup warning is not empty")
        _require(published.head.head.commit == expected_commit, "published commit differs")
        _require(
            published.head.manifest == publication.plan.manifest,
            "published manifest differs",
        )
        _require(published.head.pointer_status is PointerStatus.CURRENT, "LATEST is not current")
        _require(
            tuple(node.generation for node in published.head.chain) == (0, 1),
            "published authority chain differs",
        )


def _closed_argv(argv: Sequence[str] | None) -> tuple[str, ...]:
    source = sys.argv[1:] if argv is None else argv
    raw = tuple(source)
    if not raw or len(raw) > 10 or len(raw) % 2 != 0 or any(type(item) is not str for item in raw):
        raise _UsageError("invalid helper argument vector")
    options = raw[::2]
    if any(option not in _ALL_OPTIONS for option in options):
        raise _UsageError("invalid helper option")
    if len(set(options)) != len(options):
        raise _UsageError("duplicate helper option")
    return raw


def _arguments(argv: Sequence[str] | None) -> _Invocation:
    raw = _closed_argv(argv)
    namespace = _parser().parse_args(list(raw))
    raw_mode = namespace.mode
    if type(raw_mode) is not str or raw_mode not in ("publish", "recover"):
        raise _UsageError("invalid mode")
    mode = cast(Mode, raw_mode)
    root = _root_path(namespace.root)
    options = frozenset(raw[::2])
    if mode == "publish":
        if options != _PUBLISH_OPTIONS:
            raise _UsageError("publication options are incomplete or mixed")
        return _Invocation(
            mode=mode,
            root=root,
            genesis_commit_sha256=_digest(namespace.genesis_commit_sha256),
            control_fd=_control_fd(namespace.control_fd),
            recovery_outcome=None,
            minimum_generation=None,
            required_ancestor_commit_sha256=None,
        )

    if options != _RECOVER_OPTIONS:
        raise _UsageError("recovery options are incomplete or mixed")
    raw_outcome = namespace.recovery_outcome
    if type(raw_outcome) is not str or raw_outcome not in (
        "precommit-current",
        "postrename-stale",
    ):
        raise _UsageError("invalid recovery outcome")
    outcome = cast(RecoveryOutcome, raw_outcome)
    minimum_generation = _minimum_generation(namespace.minimum_generation)
    expected_minimum = 0 if outcome == "precommit-current" else 1
    if minimum_generation != expected_minimum:
        raise _UsageError("recovery outcome and minimum generation disagree")
    return _Invocation(
        mode=mode,
        root=root,
        genesis_commit_sha256=None,
        control_fd=None,
        recovery_outcome=outcome,
        minimum_generation=minimum_generation,
        required_ancestor_commit_sha256=_digest(namespace.required_ancestor_commit_sha256),
    )


def main(argv: Sequence[str] | None = None) -> int:
    try:
        _require_isolated_invocation()
        invocation = _arguments(argv)
    except (_UsageError, SystemExit):
        _stderr("invalid invocation")
        return EXIT_USAGE_ERROR

    try:
        if invocation.mode == "publish":
            if invocation.control_fd is None or invocation.genesis_commit_sha256 is None:
                raise _UsageError("publication control fd is missing")
            _publish(
                invocation.root,
                invocation.genesis_commit_sha256,
                invocation.control_fd,
            )
        else:
            if (
                invocation.recovery_outcome is None
                or invocation.minimum_generation is None
                or invocation.required_ancestor_commit_sha256 is None
            ):
                raise _UsageError("recovery contract is missing")
            _recover_and_verify(
                invocation.root,
                outcome=invocation.recovery_outcome,
                minimum_generation=invocation.minimum_generation,
                required_ancestor_commit_sha256=invocation.required_ancestor_commit_sha256,
            )
    except Exception as error:
        _stderr(f"runtime failure: {type(error).__name__}")
        return EXIT_RUNTIME_FAILURE
    return EXIT_SUCCESS


if __name__ == "__main__":
    raise SystemExit(main())
