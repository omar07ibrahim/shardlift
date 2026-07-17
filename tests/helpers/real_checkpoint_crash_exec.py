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
    max_object_entries_per_fanout=256,
    max_total_object_entries=256,
    max_staging_entries=4,
    max_staged_entries_per_transaction=8,
    max_total_staged_entries=16,
    max_ref_entries=4,
    max_total_content_read_bytes=16 * 1024 * 1024,
)


class _UsageError(ValueError):
    pass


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
    parser.add_argument("--genesis-commit-sha256", required=True)
    parser.add_argument("--control-fd")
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
        raise _UsageError("invalid genesis commit digest")
    return raw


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


def _recover_genesis(
    root: Path,
    genesis_commit_sha256: str,
) -> tuple[VerifiedCheckpointHead, FashionMNISTWorkload]:
    expectations, workload, ledger = _context()
    anchors = RollbackAnchors(
        minimum_generation=0,
        required_ancestor_commit_sha256=genesis_commit_sha256,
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
    _require(head.head.commit_sha256 == genesis_commit_sha256, "selected commit is not genesis")
    _require(head.manifest.generation == 0, "selected generation is not zero")
    _require(head.manifest.global_step == 1, "selected checkpoint is not step one")
    _require(head.manifest.topology.world_size == WORLD_SIZE, "selected topology is not four")
    _require(head.pointer_status is PointerStatus.CURRENT, "LATEST is not current at genesis")
    _require(len(head.chain) == 1, "selected authority is not the single genesis node")

    initial_plan = ledger.plan(ledger.initial_cursor(), world_size=WORLD_SIZE)
    oracle = run_oracle_step(workload, initial_plan)
    logical_root = _logical_root(expectations, oracle)
    _require(head.object_state.model_chunks == oracle.model_chunks, "genesis model bytes differ")
    _require(head.object_state.optimizer_states == oracle.states, "genesis optimizer bytes differ")
    _require(head.manifest.roots.model_state_sha256 == oracle.model_root, "model root differs")
    _require(
        head.manifest.roots.optimizer_state_sha256 == oracle.optimizer_root,
        "optimizer root differs",
    )
    _require(
        head.manifest.roots.training_state_sha256 == oracle.training_root,
        "training root differs",
    )
    _require(head.manifest.roots.logical_state_sha256 == logical_root, "logical root differs")
    return head, workload


def _publish(root: Path, genesis_commit_sha256: str, control_fd: int) -> None:
    with CheckpointFaultControl.adopt(control_fd, timeout_seconds=300.0) as control:
        expectations, _workload, ledger = _context()
        parent, workload = _recover_genesis(root, genesis_commit_sha256)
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


def _arguments(argv: Sequence[str] | None) -> tuple[Mode, Path, str, int | None]:
    namespace = _parser().parse_args(None if argv is None else list(argv))
    raw_mode = namespace.mode
    if type(raw_mode) is not str or raw_mode not in ("publish", "recover"):
        raise _UsageError("invalid mode")
    mode = cast(Mode, raw_mode)
    root = _root_path(namespace.root)
    genesis_commit_sha256 = _digest(namespace.genesis_commit_sha256)
    raw_control_fd = namespace.control_fd
    if mode == "publish":
        if raw_control_fd is None:
            raise _UsageError("publication requires a control fd")
        return mode, root, genesis_commit_sha256, _control_fd(raw_control_fd)
    if raw_control_fd is not None:
        raise _UsageError("recovery does not accept a control fd")
    return mode, root, genesis_commit_sha256, None


def main(argv: Sequence[str] | None = None) -> int:
    try:
        _require_isolated_invocation()
        mode, root, genesis_commit_sha256, control_fd = _arguments(argv)
    except (_UsageError, SystemExit):
        _stderr("invalid invocation")
        return EXIT_USAGE_ERROR

    try:
        if mode == "publish":
            if control_fd is None:
                raise _UsageError("publication control fd is missing")
            _publish(root, genesis_commit_sha256, control_fd)
        else:
            _recover_genesis(root, genesis_commit_sha256)
    except Exception as error:
        _stderr(f"runtime failure: {type(error).__name__}")
        return EXIT_RUNTIME_FAILURE
    return EXIT_SUCCESS


if __name__ == "__main__":
    raise SystemExit(main())
