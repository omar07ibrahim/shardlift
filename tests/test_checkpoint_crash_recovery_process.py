from __future__ import annotations

import hashlib
import os
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, Final, Literal

import pytest
from helpers.checkpoint_fixture import initialize_store_root
from helpers.fashion_mnist_fixture import (
    deterministic_fashion_mnist_workload,
    deterministic_fixture_ledger,
)

import shardlift.processes as processes_module
from shardlift.checkpoint_authority import (
    CheckpointExpectations,
    PointerStatus,
    RollbackAnchors,
    VerifiedCheckpointHead,
)
from shardlift.checkpoint_faults import (
    FAULT_ACK_BYTES,
    FAULT_EVENT_MAX_BYTES,
    CheckpointBarrier,
    CheckpointFaultEvent,
    decode_fault_event,
)
from shardlift.checkpoint_fs import DIRECTORY_MODE, REGULAR_FILE_MODE
from shardlift.checkpoint_plans import (
    CommittedCheckpointState,
    PreparedCheckpointPublication,
    prepare_offline_reshard_publication,
    prepare_snapshot_publication,
    prepare_training_publication,
)
from shardlift.checkpoint_schema import (
    CheckpointCommit,
    CommitLocator,
    LatestPointer,
    ManifestLocator,
    ObjectLocator,
    TensorObject,
    encode_commit,
    encode_latest,
    encode_manifest,
    encode_object_frame,
    manifest_sha256,
    object_sha256,
)
from shardlift.checkpoint_store import CheckpointScanLimits, CheckpointStore
from shardlift.checkpoint_writer import CheckpointWriter
from shardlift.ledger import BatchPlan
from shardlift.local_cluster import LocalClusterResult, LocalProcessCluster, WorkerEvidence
from shardlift.messages import step_cursor_sha256
from shardlift.oracle import OracleStepResult, run_oracle_step
from shardlift.tensor_runtime import logical_run_state_root
from shardlift.worker_session import WorkerSessionConfig
from shardlift.workload import FashionMNISTWorkload

pytestmark = [pytest.mark.ml, pytest.mark.process, pytest.mark.slow]

WORLD_SIZE = 4
RECOVERY_WORLD_SIZE = 3
FIXTURE_SEED = 101
RUN_SEED = 211
MODEL_SEED = 307
RUN_ID = "a" * 64

COLD_SESSION_ID = "b" * 32
RESTORED_FOUR_SESSION_ID = "c" * 32
RESTORED_THREE_SESSION_ID = "d" * 32
COLD_MEMBERSHIP_EPOCH = 3
RESTORED_FOUR_MEMBERSHIP_EPOCH = 4
RESTORED_THREE_MEMBERSHIP_EPOCH = 5

_REPOSITORY_ROOT: Final = Path(__file__).resolve().parents[1]
_WORKER_HELPER: Final = (Path(__file__).parent / "helpers" / "worker_fixture_exec.py").resolve()
_CRASH_HELPER: Final = (
    Path(__file__).parent / "helpers" / "real_checkpoint_crash_exec.py"
).resolve()
_CLUSTER_TIMEOUT_SECONDS: Final = 60.0
_FAULT_DEADLINE_SECONDS: Final = 300.0
_REAP_TIMEOUT_SECONDS: Final = 15.0
_RECOVERY_TIMEOUT_SECONDS: Final = 180.0
_MAX_CHILD_STDERR_BYTES: Final = 64 * 1024
_LOWER_HEX: Final = frozenset("0123456789abcdef")

RecoveryOutcome = Literal["precommit-current", "postrename-stale"]


@dataclass(slots=True)
class _FixtureCommandFactory:
    calls: list[tuple[WorkerSessionConfig, tuple[str, ...]]] = field(default_factory=list)

    def __call__(self, config: WorkerSessionConfig) -> tuple[str, ...]:
        argv = (
            sys.executable,
            str(_WORKER_HELPER),
            "--session-config-hex",
            config.encode().hex(),
            "--fixture-seed",
            str(FIXTURE_SEED),
            "--run-seed",
            str(RUN_SEED),
        )
        self.calls.append((config, argv))
        return argv


@dataclass(frozen=True, slots=True)
class _PathIdentity:
    device: int
    inode: int
    mode: int
    uid: int
    gid: int
    links: int
    size: int
    modified_ns: int
    changed_ns: int


@dataclass(frozen=True, slots=True)
class _StagingFileEvidence:
    name: str
    identity: _PathIdentity
    payload: bytes


@dataclass(frozen=True, slots=True)
class _StagingEvidence:
    name: str
    identity: _PathIdentity
    files: tuple[_StagingFileEvidence, ...]


@dataclass(frozen=True, slots=True)
class _ContinuationExpectation:
    four_plan: BatchPlan
    three_plan: BatchPlan
    oracle: OracleStepResult


@dataclass(frozen=True, slots=True)
class _FourWorkerBaseline:
    workload: FashionMNISTWorkload
    expectations: CheckpointExpectations
    limits: CheckpointScanLimits
    genesis_commit_sha256: str
    step_one_state: CommittedCheckpointState
    step_two_state: CommittedCheckpointState
    continuations: tuple[_ContinuationExpectation, _ContinuationExpectation]


@dataclass(frozen=True, slots=True)
class _CrashPaths:
    gate_root: Path
    checkpoint_root: Path
    runtime_three: Path


@dataclass(frozen=True, slots=True)
class _CrashCase:
    barrier: CheckpointBarrier
    commit_visible: bool
    recovery_outcome: RecoveryOutcome
    selected_generation: int
    pointer_status: PointerStatus
    replayed_steps: int


_CRASH_CASES: Final = (
    _CrashCase(
        barrier=CheckpointBarrier.COMMIT_AFTER_FILE_FSYNC,
        commit_visible=False,
        recovery_outcome="precommit-current",
        selected_generation=0,
        pointer_status=PointerStatus.CURRENT,
        replayed_steps=1,
    ),
    _CrashCase(
        barrier=CheckpointBarrier.COMMIT_AFTER_RENAME,
        commit_visible=True,
        recovery_outcome="postrename-stale",
        selected_generation=1,
        pointer_status=PointerStatus.STALE,
        replayed_steps=0,
    ),
)


def _start_bounded_output_drain(
    pipe: IO[bytes] | None,
    *,
    label: str,
    process_pid: int,
    limit: int,
) -> processes_module._BoundedStderrDrain:
    if pipe is None:
        raise AssertionError(f"{label} pipe was not created")
    return processes_module._BoundedStderrDrain(
        pipe,
        limit=limit,
        thread_name=f"shardlift-{label}-pid-{process_pid}",
    )


def _finish_empty_output_drain(
    drain: processes_module._BoundedStderrDrain,
    *,
    label: str,
    timeout_seconds: float,
) -> None:
    deadline = time.monotonic() + timeout_seconds
    if not drain.join(max(0.0, deadline - time.monotonic())):
        drain.stop_until(time.monotonic() + 1.0)
        raise AssertionError(f"{label} drain did not reach EOF")
    if not drain.close():
        raise AssertionError(f"{label} drain did not close")
    payload, bytes_seen, truncated, complete, drain_error = drain.snapshot()
    if drain_error is not None:
        raise AssertionError(f"{label} drain failed with {drain_error}")
    if not complete or truncated:
        raise AssertionError(f"{label} drain evidence is incomplete")
    if bytes_seen != 0 or payload:
        raise AssertionError(f"{label} was not empty ({bytes_seen} bytes observed)")


def _assert_reaped(pid: int) -> None:
    with pytest.raises(ChildProcessError):
        os.waitpid(pid, os.WNOHANG)


def _assert_runtime_clean(runtime_directory: Path) -> None:
    assert not tuple(runtime_directory.glob("*.sock"))
    assert not tuple(runtime_directory.glob(".*.sock"))


def _assert_worker_success(worker: WorkerEvidence) -> None:
    assert not worker.running
    assert worker.returncode == 0
    assert worker.stderr == b""
    assert worker.stderr_bytes_seen == 0
    assert not worker.stderr_truncated
    assert worker.stderr_complete
    assert worker.stderr_drain_error is None
    assert worker.peer_pid == worker.pid
    assert worker.peer_uid == os.geteuid()
    assert worker.peer_gid == os.getegid()
    assert worker.sent_frame_bytes is not None and worker.sent_frame_bytes > 0
    assert worker.received_frame_bytes is not None and worker.received_frame_bytes > 0
    assert worker.channel_closed


def _assert_cluster_success(result: LocalClusterResult) -> None:
    assert tuple(worker.rank for worker in result.workers) == tuple(range(len(result.workers)))
    for worker in result.workers:
        _assert_worker_success(worker)


def _path_identity(path: Path) -> _PathIdentity:
    metadata = path.lstat()
    return _PathIdentity(
        device=metadata.st_dev,
        inode=metadata.st_ino,
        mode=metadata.st_mode,
        uid=metadata.st_uid,
        gid=metadata.st_gid,
        links=metadata.st_nlink,
        size=metadata.st_size,
        modified_ns=metadata.st_mtime_ns,
        changed_ns=metadata.st_ctime_ns,
    )


def _assert_directory(path: Path) -> None:
    metadata = path.lstat()
    assert stat.S_ISDIR(metadata.st_mode)
    assert stat.S_IMODE(metadata.st_mode) == DIRECTORY_MODE
    assert metadata.st_uid == os.geteuid()
    assert metadata.st_gid == os.getegid()
    assert metadata.st_nlink >= 2


def _assert_regular_bytes(path: Path, expected: bytes) -> None:
    metadata = path.lstat()
    assert stat.S_ISREG(metadata.st_mode)
    assert stat.S_IMODE(metadata.st_mode) == REGULAR_FILE_MODE
    assert metadata.st_uid == os.geteuid()
    assert metadata.st_gid == os.getegid()
    assert metadata.st_nlink == 1
    assert path.read_bytes() == expected


def _capture_staging_evidence(path: Path) -> _StagingEvidence:
    entries = tuple(sorted(path.iterdir(), key=lambda entry: entry.name))
    files: list[_StagingFileEvidence] = []
    for entry in entries:
        payload = entry.read_bytes()
        files.append(
            _StagingFileEvidence(
                name=entry.name,
                identity=_path_identity(entry),
                payload=payload,
            )
        )
    return _StagingEvidence(
        name=path.name,
        identity=_path_identity(path),
        files=tuple(files),
    )


def _assert_staging_unchanged(checkpoint_root: Path, expected: _StagingEvidence) -> None:
    transaction = checkpoint_root / "staging" / expected.name
    assert _capture_staging_evidence(transaction) == expected


def _manifest_object_digests(head: VerifiedCheckpointHead) -> frozenset[str]:
    return frozenset(
        digest
        for chunk in head.manifest.chunks
        for digest in (
            chunk.parameter_object_sha256,
            chunk.first_moment_object_sha256,
            chunk.second_moment_object_sha256,
        )
    )


def _assert_object_namespace(
    checkpoint_root: Path,
    expected_digests: frozenset[str],
) -> None:
    object_root = checkpoint_root / "objects" / "sha256"
    expected_fanouts = {digest[:2] for digest in expected_digests}
    fanouts = tuple(sorted(object_root.iterdir(), key=lambda entry: entry.name))
    assert {path.name for path in fanouts} == expected_fanouts
    for fanout in fanouts:
        _assert_directory(fanout)
        expected_names = {digest[2:] for digest in expected_digests if digest[:2] == fanout.name}
        installed = tuple(sorted(fanout.iterdir(), key=lambda entry: entry.name))
        assert {path.name for path in installed} == expected_names
        for path in installed:
            metadata = path.lstat()
            assert stat.S_ISREG(metadata.st_mode)
            assert stat.S_IMODE(metadata.st_mode) == REGULAR_FILE_MODE
            assert metadata.st_uid == os.geteuid()
            assert metadata.st_gid == os.getegid()
            assert metadata.st_nlink == 1


def _assert_topology_independent_plan_equal(left: BatchPlan, right: BatchPlan) -> None:
    assert left.world_size != right.world_size
    assert (
        left.ledger_sha256,
        left.config_sha256,
        left.dataset_sha256,
        left.cursor,
        left.next_cursor,
        left.sample_ids,
        left.slots,
    ) == (
        right.ledger_sha256,
        right.config_sha256,
        right.dataset_sha256,
        right.cursor,
        right.next_cursor,
        right.sample_ids,
        right.slots,
    )
    assert tuple(
        slot_index for placement in left.placements for slot_index in placement.slot_indices
    ) != tuple(
        slot_index for placement in right.placements for slot_index in placement.slot_indices
    )


def _oracle_logical_root(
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


def _assert_head_matches_state(
    head: VerifiedCheckpointHead,
    state: CommittedCheckpointState,
) -> None:
    assert head.manifest.global_step == state.global_step
    assert head.manifest.data_cursor.cursor == state.next_cursor
    assert head.manifest.topology.world_size == state.world_size
    assert head.object_state == state.object_state
    assert head.manifest.roots == state.roots


def _simple_event(barrier: CheckpointBarrier, generation: int) -> CheckpointFaultEvent:
    return CheckpointFaultEvent(barrier=barrier, generation=generation, occurrence=0)


def _object_event(
    barrier: CheckpointBarrier,
    generation: int,
    checkpoint_object: TensorObject,
) -> CheckpointFaultEvent:
    return CheckpointFaultEvent(
        barrier=barrier,
        generation=generation,
        occurrence=0,
        ordinal=checkpoint_object.header.ordinal,
        object_kind=checkpoint_object.header.object_kind,
    )


def _expected_events(
    publication: PreparedCheckpointPublication,
) -> tuple[CheckpointFaultEvent, ...]:
    generation = publication.plan.manifest.generation
    events = [_simple_event(CheckpointBarrier.STAGING_CREATED, generation)]
    for checkpoint_object in publication.plan.objects:
        for barrier in (
            CheckpointBarrier.OBJECT_MID_WRITE,
            CheckpointBarrier.OBJECT_AFTER_FILE_FSYNC,
            CheckpointBarrier.OBJECT_AFTER_INSTALL,
            CheckpointBarrier.OBJECT_AFTER_DIRECTORY_FSYNC,
        ):
            events.append(_object_event(barrier, generation, checkpoint_object))
    for barrier in (
        CheckpointBarrier.MANIFEST_AFTER_FILE_FSYNC,
        CheckpointBarrier.MANIFEST_AFTER_RENAME,
        CheckpointBarrier.MANIFEST_AFTER_DIRECTORY_FSYNC,
        CheckpointBarrier.COMMIT_MID_WRITE,
        CheckpointBarrier.COMMIT_AFTER_FILE_FSYNC,
        CheckpointBarrier.COMMIT_AFTER_RENAME,
        CheckpointBarrier.COMMIT_AFTER_DIRECTORY_FSYNC,
        CheckpointBarrier.LATEST_MID_WRITE,
        CheckpointBarrier.LATEST_AFTER_FILE_FSYNC,
        CheckpointBarrier.LATEST_AFTER_RENAME,
        CheckpointBarrier.LATEST_AFTER_DIRECTORY_FSYNC,
    ):
        events.append(_simple_event(barrier, generation))
    return tuple(events)


def _publisher_argv(root: Path, genesis_commit_sha256: str, control_fd: int) -> tuple[str, ...]:
    return (
        sys.executable,
        "-I",
        "-B",
        os.fspath(_CRASH_HELPER),
        "--mode",
        "publish",
        "--root",
        os.fspath(root),
        "--genesis-commit-sha256",
        genesis_commit_sha256,
        "--control-fd",
        str(control_fd),
    )


def _spawn_publisher(
    root: Path,
    genesis_commit_sha256: str,
) -> tuple[
    subprocess.Popen[bytes],
    socket.socket,
    tuple[str, ...],
    processes_module._BoundedStderrDrain,
]:
    parent_endpoint, child_endpoint = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
    child_fd = child_endpoint.fileno()
    argv = _publisher_argv(root, genesis_commit_sha256, child_fd)
    try:
        process = subprocess.Popen(
            argv,
            shell=False,
            cwd=_REPOSITORY_ROOT,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            close_fds=True,
            pass_fds=(child_fd,),
            bufsize=0,
        )
    except BaseException:
        parent_endpoint.close()
        child_endpoint.close()
        raise
    child_endpoint.close()
    try:
        stderr_drain = _start_bounded_output_drain(
            process.stderr,
            label="publisher-stderr",
            process_pid=process.pid,
            limit=_MAX_CHILD_STDERR_BYTES,
        )
    except BaseException:
        parent_endpoint.close()
        _abort_and_reap(process)
        raise
    return process, parent_endpoint, argv, stderr_drain


def _abort_and_reap(process: subprocess.Popen[bytes]) -> None:
    if process.poll() is None:
        process.kill()
    try:
        process.wait(timeout=_REAP_TIMEOUT_SECONDS)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=_REAP_TIMEOUT_SECONDS)


def _kill_publisher_at_barrier(
    process: subprocess.Popen[bytes],
    endpoint: socket.socket,
    stderr_drain: processes_module._BoundedStderrDrain,
    expected_events: tuple[CheckpointFaultEvent, ...],
    target_barrier: CheckpointBarrier,
) -> tuple[CheckpointFaultEvent, ...]:
    assert target_barrier in (
        CheckpointBarrier.COMMIT_AFTER_FILE_FSYNC,
        CheckpointBarrier.COMMIT_AFTER_RENAME,
    )
    target = _simple_event(target_barrier, generation=1)
    deadline = time.monotonic() + _FAULT_DEADLINE_SECONDS
    observed: list[CheckpointFaultEvent] = []
    killed = False
    try:
        for expected in expected_events:
            remaining = deadline - time.monotonic()
            assert remaining > 0, f"publisher did not reach {target_barrier.value} before deadline"
            endpoint.settimeout(remaining)
            packet, ancillary, message_flags, _address = endpoint.recvmsg(FAULT_EVENT_MAX_BYTES + 1)
            assert packet, "publisher closed its fault channel before the target barrier"
            assert not ancillary
            truncated = getattr(socket, "MSG_TRUNC", 0) | getattr(socket, "MSG_CTRUNC", 0)
            assert message_flags & truncated == 0
            assert len(packet) <= FAULT_EVENT_MAX_BYTES
            event = decode_fault_event(packet)
            observed.append(event)
            assert event == expected
            if event == target:
                assert process.poll() is None
                os.kill(process.pid, signal.SIGKILL)
                killed = True
                break
            acknowledgement = hashlib.sha256(packet).digest()
            assert len(acknowledgement) == FAULT_ACK_BYTES
            assert endpoint.send(acknowledgement) == FAULT_ACK_BYTES
        assert killed
        process.wait(timeout=_REAP_TIMEOUT_SECONDS)
    except BaseException:
        _abort_and_reap(process)
        raise
    finally:
        endpoint.close()
        _finish_empty_output_drain(
            stderr_drain,
            label="publisher stderr",
            timeout_seconds=_REAP_TIMEOUT_SECONDS,
        )

    assert endpoint.fileno() == -1
    assert process.returncode == -signal.SIGKILL
    _assert_reaped(process.pid)
    return tuple(observed)


def _recovery_argv(
    root: Path,
    *,
    outcome: RecoveryOutcome,
    minimum_generation: int,
    required_ancestor_commit_sha256: str,
) -> tuple[str, ...]:
    return (
        sys.executable,
        "-I",
        "-B",
        os.fspath(_CRASH_HELPER),
        "--mode",
        "recover",
        "--root",
        os.fspath(root),
        "--recovery-outcome",
        outcome,
        "--minimum-generation",
        str(minimum_generation),
        "--required-ancestor-commit-sha256",
        required_ancestor_commit_sha256,
    )


def _start_recovery_output_drains(
    process: subprocess.Popen[bytes],
) -> tuple[
    processes_module._BoundedStderrDrain,
    processes_module._BoundedStderrDrain,
]:
    stdout_drain: processes_module._BoundedStderrDrain | None = None
    stderr_drain: processes_module._BoundedStderrDrain | None = None
    try:
        stdout_drain = _start_bounded_output_drain(
            process.stdout,
            label="recovery-stdout",
            process_pid=process.pid,
            limit=1,
        )
        stderr_drain = _start_bounded_output_drain(
            process.stderr,
            label="recovery-stderr",
            process_pid=process.pid,
            limit=_MAX_CHILD_STDERR_BYTES,
        )
    except BaseException:
        _abort_and_reap(process)
        cleanup_deadline = time.monotonic() + 1.0
        for drain in (stdout_drain, stderr_drain):
            if drain is not None:
                drain.stop_until(cleanup_deadline)
        if stdout_drain is None and process.stdout is not None:
            process.stdout.close()
        if stderr_drain is None and process.stderr is not None:
            process.stderr.close()
        raise
    return stdout_drain, stderr_drain


def _run_fresh_recovery_child(
    root: Path,
    *,
    outcome: RecoveryOutcome,
    minimum_generation: int,
    required_ancestor_commit_sha256: str,
) -> tuple[int, tuple[str, ...]]:
    argv = _recovery_argv(
        root,
        outcome=outcome,
        minimum_generation=minimum_generation,
        required_ancestor_commit_sha256=required_ancestor_commit_sha256,
    )
    process = subprocess.Popen(
        argv,
        shell=False,
        cwd=_REPOSITORY_ROOT,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        close_fds=True,
        bufsize=0,
    )
    stdout_drain, stderr_drain = _start_recovery_output_drains(process)
    try:
        process.wait(timeout=_RECOVERY_TIMEOUT_SECONDS)
    except BaseException:
        _abort_and_reap(process)
        raise
    finally:
        try:
            _finish_empty_output_drain(
                stdout_drain,
                label="recovery stdout",
                timeout_seconds=_REAP_TIMEOUT_SECONDS,
            )
        finally:
            _finish_empty_output_drain(
                stderr_drain,
                label="recovery stderr",
                timeout_seconds=_REAP_TIMEOUT_SECONDS,
            )
    assert process.returncode == 0
    _assert_reaped(process.pid)
    return process.pid, argv


def _expected_commit(
    publication: PreparedCheckpointPublication,
    parent: VerifiedCheckpointHead,
) -> CheckpointCommit:
    return CheckpointCommit(
        run_id=RUN_ID,
        generation=publication.plan.manifest.generation,
        parent_commit_sha256=parent.head.commit_sha256,
        parent_manifest_sha256=parent.head.verified_manifest.manifest_sha256,
        manifest_sha256=manifest_sha256(publication.plan.manifest),
        state_root_sha256=publication.plan.manifest.roots.logical_state_sha256,
    )


def _assert_commit_crash_evidence(
    checkpoint_root: Path,
    publication: PreparedCheckpointPublication,
    parent: VerifiedCheckpointHead,
    *,
    commit_visible: bool,
) -> _StagingEvidence:
    expected_commit = _expected_commit(publication, parent)
    commit_locator = CommitLocator(
        generation=expected_commit.generation,
        commit_sha256=expected_commit.sha256,
    )
    manifest_locator = ManifestLocator(
        generation=publication.plan.manifest.generation,
        manifest_sha256=manifest_sha256(publication.plan.manifest),
    )
    transactions = tuple(sorted((checkpoint_root / "staging").iterdir()))
    assert len(transactions) == 1
    transaction = transactions[0]
    _assert_directory(transaction)
    transaction_prefix = f"{RUN_ID}-{expected_commit.generation:020d}-"
    assert transaction.name.startswith(transaction_prefix)
    nonce = transaction.name[len(transaction_prefix) :]
    assert len(nonce) == 32
    assert set(nonce) <= _LOWER_HEX

    staged_commit = transaction / f"commit-{commit_locator.commit_sha256}.json.tmp"
    installed_commit = checkpoint_root / "commits" / commit_locator.filename
    if commit_visible:
        assert tuple(transaction.iterdir()) == ()
        _assert_regular_bytes(installed_commit, encode_commit(expected_commit))
    else:
        assert tuple(transaction.iterdir()) == (staged_commit,)
        _assert_regular_bytes(staged_commit, encode_commit(expected_commit))
        assert not os.path.lexists(installed_commit)
    _assert_regular_bytes(
        checkpoint_root / "manifests" / manifest_locator.filename,
        encode_manifest(publication.plan.manifest),
    )

    candidate_object_bytes: dict[str, bytes] = {}
    for checkpoint_object in publication.plan.objects:
        encoded = encode_object_frame(checkpoint_object)
        digest = object_sha256(encoded)
        assert digest not in candidate_object_bytes
        candidate_object_bytes[digest] = encoded
        locator = ObjectLocator(object_sha256=digest)
        _assert_regular_bytes(
            checkpoint_root / "objects" / "sha256" / locator.fanout / locator.object_name,
            encoded,
        )
    candidate_references = frozenset(
        digest
        for chunk in publication.plan.manifest.chunks
        for digest in (
            chunk.parameter_object_sha256,
            chunk.first_moment_object_sha256,
            chunk.second_moment_object_sha256,
        )
    )
    assert len(candidate_object_bytes) == len(candidate_references) == 84
    assert frozenset(candidate_object_bytes) == candidate_references
    parent_references = _manifest_object_digests(parent)
    assert len(parent_references) == 84
    assert parent_references.isdisjoint(candidate_references)

    parent_commit_locator = CommitLocator(
        generation=parent.manifest.generation,
        commit_sha256=parent.head.commit_sha256,
    )
    parent_manifest_locator = ManifestLocator(
        generation=parent.manifest.generation,
        manifest_sha256=parent.head.verified_manifest.manifest_sha256,
    )
    expected_commits = {parent_commit_locator.filename}
    if commit_visible:
        expected_commits.add(commit_locator.filename)
    assert {path.name for path in (checkpoint_root / "commits").iterdir()} == expected_commits
    assert {path.name for path in (checkpoint_root / "manifests").iterdir()} == {
        parent_manifest_locator.filename,
        manifest_locator.filename,
    }
    _assert_regular_bytes(
        checkpoint_root / "commits" / parent_commit_locator.filename,
        encode_commit(parent.head.commit),
    )
    _assert_regular_bytes(
        checkpoint_root / "manifests" / parent_manifest_locator.filename,
        encode_manifest(parent.manifest),
    )
    _assert_object_namespace(
        checkpoint_root,
        parent_references | candidate_references,
    )

    assert type(parent.latest) is LatestPointer
    _assert_regular_bytes(checkpoint_root / "refs" / "LATEST", encode_latest(parent.latest))
    assert {path.name for path in (checkpoint_root / "refs").iterdir()} == {"LATEST"}
    assert not tuple((checkpoint_root / "refs").glob(".LATEST-*"))
    return _capture_staging_evidence(transaction)


@pytest.mark.parametrize(
    "raw_control_fd",
    ("9" * 11, "9" * 5_000),
    ids=("11-digits", "5000-digits"),
)
def test_real_crash_helper_rejects_oversized_control_descriptor_without_traceback(
    raw_control_fd: str,
) -> None:
    completed = subprocess.run(
        (
            sys.executable,
            "-I",
            "-B",
            os.fspath(_CRASH_HELPER),
            "--mode",
            "publish",
            "--root",
            os.fspath(Path.cwd()),
            "--genesis-commit-sha256",
            "a" * 64,
            "--control-fd",
            raw_control_fd,
        ),
        shell=False,
        cwd=_REPOSITORY_ROOT,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        check=False,
        timeout=15.0,
    )
    assert completed.returncode == 2
    assert completed.stdout == b""
    assert completed.stderr == b"shardlift-real-crash-child: invalid invocation\n"


@pytest.mark.parametrize(
    "arguments",
    (
        (
            "--mode",
            "recover",
            "--root",
            os.fspath(Path.cwd()),
            "--recovery-outcome",
            "postrename-stale",
            "--minimum-generation",
            "0",
            "--required-ancestor-commit-sha256",
            "a" * 64,
        ),
        (
            "--mode",
            "publish",
            "--root",
            os.fspath(Path.cwd()),
            "--genesis-commit-sha256",
            "a" * 64,
            "--control-fd",
            "3",
            "--mode",
            "publish",
        ),
        (
            "--mode",
            "publish",
            "--root",
            os.fspath(Path.cwd()),
            "--genesis-commit-sha256",
            "a" * 64,
            "--control-fd",
            "3",
            "--recovery-outcome",
            "postrename-stale",
        ),
    ),
    ids=("outcome-generation-mismatch", "duplicate-option", "mixed-mode-options"),
)
def test_real_crash_helper_rejects_noncanonical_recovery_contracts(
    arguments: tuple[str, ...],
) -> None:
    completed = subprocess.run(
        (sys.executable, "-I", "-B", os.fspath(_CRASH_HELPER), *arguments),
        shell=False,
        cwd=_REPOSITORY_ROOT,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        check=False,
        timeout=15.0,
    )
    assert completed.returncode == 2
    assert completed.stdout == b""
    assert completed.stderr == b"shardlift-real-crash-child: invalid invocation\n"


@pytest.fixture(scope="module")
def four_worker_baseline() -> _FourWorkerBaseline:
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
    limits = CheckpointScanLimits()
    factory = _FixtureCommandFactory()

    with tempfile.TemporaryDirectory(
        prefix=".sb-",
        dir=_REPOSITORY_ROOT,
    ) as raw_baseline:
        gate_root = Path(raw_baseline)
        checkpoint_root = gate_root / "q"
        runtime_cold = gate_root / "c"
        runtime_four = gate_root / "f"
        for runtime_directory in (runtime_cold, runtime_four):
            runtime_directory.mkdir(mode=0o700)
        initialize_store_root(checkpoint_root)

        cold_cluster = LocalProcessCluster(
            workload,
            world_size=WORLD_SIZE,
            runtime_directory=runtime_cold,
            command_factory=factory,
            run_id=RUN_ID,
            session_id=COLD_SESSION_ID,
            membership_epoch=COLD_MEMBERSHIP_EPOCH,
            timeout_seconds=_CLUSTER_TIMEOUT_SECONDS,
        )
        step_one_result = cold_cluster.run_one_step()
        step_one = step_one_result.distributed_step
        _assert_cluster_success(step_one_result)
        _assert_runtime_clean(runtime_cold)

        snapshot = prepare_snapshot_publication(
            step_one_result.checkpoint_state(expectations),
            expectations,
        )
        with CheckpointWriter.open(checkpoint_root) as writer:
            published_snapshot = writer.publish(
                snapshot.plan,
                expectations,
                expected_parent=snapshot.expected_parent,
                limits=limits,
            )
        assert published_snapshot.pointer_warning is None
        assert published_snapshot.cleanup_warning is None
        genesis_commit_sha256 = published_snapshot.head.head.commit_sha256
        genesis_anchors = RollbackAnchors(
            minimum_generation=0,
            required_ancestor_commit_sha256=genesis_commit_sha256,
        )
        with CheckpointStore.open(checkpoint_root) as store:
            recovered_genesis = store.recover(
                expectations,
                limits=limits,
                anchors=genesis_anchors,
            )
        assert type(recovered_genesis) is VerifiedCheckpointHead
        recovered_genesis = recovered_genesis
        assert recovered_genesis.manifest.generation == 0
        assert recovered_genesis.pointer_status is PointerStatus.CURRENT
        assert recovered_genesis.object_state.model_chunks == step_one.model_chunks
        assert recovered_genesis.object_state.optimizer_states == step_one.states

        continuation_plan = ledger.plan(step_one.next_cursor, world_size=WORLD_SIZE)
        recovery_plan = ledger.plan(
            step_one.next_cursor,
            world_size=RECOVERY_WORLD_SIZE,
        )
        _assert_topology_independent_plan_equal(continuation_plan, recovery_plan)
        oracle = run_oracle_step(
            workload,
            continuation_plan,
            prior_states=step_one.states,
        )
        recovery_oracle = run_oracle_step(
            workload,
            recovery_plan,
            prior_states=step_one.states,
        )
        assert recovery_oracle == oracle
        restored_four_cluster = LocalProcessCluster(
            workload,
            world_size=WORLD_SIZE,
            runtime_directory=runtime_four,
            command_factory=factory,
            run_id=RUN_ID,
            session_id=RESTORED_FOUR_SESSION_ID,
            membership_epoch=RESTORED_FOUR_MEMBERSHIP_EPOCH,
            timeout_seconds=_CLUSTER_TIMEOUT_SECONDS,
            recovery_head=recovered_genesis,
        )
        step_two_four_result = restored_four_cluster.run_one_step()
        step_two_four = step_two_four_result.distributed_step
        _assert_cluster_success(step_two_four_result)
        _assert_runtime_clean(runtime_four)
        assert step_two_four_result.initial_logical_root == step_one.logical_root
        assert step_two_four.global_step == oracle.global_step == 2
        assert step_two_four.next_cursor == oracle.next_cursor
        assert step_two_four.states == oracle.states
        assert step_two_four.model_chunks == oracle.model_chunks
        assert step_two_four.model_root == oracle.model_root
        assert step_two_four.optimizer_root == oracle.optimizer_root
        assert step_two_four.training_root == oracle.training_root
        assert step_two_four.logical_root == _oracle_logical_root(expectations, oracle)

        step_three_four_plan = ledger.plan(
            step_two_four.next_cursor,
            world_size=WORLD_SIZE,
        )
        step_three_three_plan = ledger.plan(
            step_two_four.next_cursor,
            world_size=RECOVERY_WORLD_SIZE,
        )
        _assert_topology_independent_plan_equal(
            step_three_four_plan,
            step_three_three_plan,
        )
        step_three_oracle = run_oracle_step(
            workload,
            step_three_four_plan,
            prior_states=step_two_four.states,
        )
        step_three_recovery_oracle = run_oracle_step(
            workload,
            step_three_three_plan,
            prior_states=step_two_four.states,
        )
        assert step_three_recovery_oracle == step_three_oracle

        workers = (*step_one_result.workers, *step_two_four_result.workers)
        for worker in workers:
            _assert_reaped(worker.pid)
        assert len(workers) == 2 * WORLD_SIZE
        assert len(factory.calls) == 2 * WORLD_SIZE
        assert tuple(config.rank for config, _ in factory.calls[:WORLD_SIZE]) == tuple(
            range(WORLD_SIZE)
        )
        assert tuple(config.rank for config, _ in factory.calls[WORLD_SIZE:]) == tuple(
            range(WORLD_SIZE)
        )
        assert all(not config.restore_required for config, _ in factory.calls[:WORLD_SIZE])
        assert all(config.restore_required for config, _ in factory.calls[WORLD_SIZE:])
        assert all(len(argv) == 8 for _, argv in factory.calls)
        assert all("--session-config-hex" in argv for _, argv in factory.calls)
        baseline = _FourWorkerBaseline(
            workload=workload,
            expectations=expectations,
            limits=limits,
            genesis_commit_sha256=genesis_commit_sha256,
            step_one_state=step_one_result.checkpoint_state(expectations),
            step_two_state=step_two_four_result.checkpoint_state(expectations),
            continuations=(
                _ContinuationExpectation(
                    four_plan=continuation_plan,
                    three_plan=recovery_plan,
                    oracle=oracle,
                ),
                _ContinuationExpectation(
                    four_plan=step_three_four_plan,
                    three_plan=step_three_three_plan,
                    oracle=step_three_oracle,
                ),
            ),
        )
    assert not gate_root.exists()
    return baseline


@pytest.fixture
def crash_paths() -> Iterator[_CrashPaths]:
    with tempfile.TemporaryDirectory(
        prefix=".sc-",
        dir=_REPOSITORY_ROOT,
    ) as raw_gate:
        gate_root = Path(raw_gate)
        checkpoint_root = gate_root / "q"
        runtime_three = gate_root / "t"
        runtime_three.mkdir(mode=0o700)
        initialize_store_root(checkpoint_root)
        paths = _CrashPaths(
            gate_root=gate_root,
            checkpoint_root=checkpoint_root,
            runtime_three=runtime_three,
        )
        yield paths
    assert not paths.gate_root.exists()


@pytest.mark.parametrize(
    "crash_case",
    _CRASH_CASES,
    ids=("commit-file-fsync", "commit-rename"),
)
def test_sigkill_checkpoint_commit_recovers_and_continues_after_four_to_three_reshard(
    four_worker_baseline: _FourWorkerBaseline,
    crash_paths: _CrashPaths,
    crash_case: _CrashCase,
) -> None:
    baseline = four_worker_baseline
    workload = baseline.workload
    expectations = baseline.expectations
    limits = baseline.limits
    checkpoint_root = crash_paths.checkpoint_root

    snapshot = prepare_snapshot_publication(baseline.step_one_state, expectations)
    with CheckpointWriter.open(checkpoint_root) as writer:
        published_snapshot = writer.publish(
            snapshot.plan,
            expectations,
            expected_parent=snapshot.expected_parent,
            limits=limits,
        )
    assert published_snapshot.pointer_warning is None
    assert published_snapshot.cleanup_warning is None
    genesis_commit_sha256 = published_snapshot.head.head.commit_sha256
    assert genesis_commit_sha256 == baseline.genesis_commit_sha256
    genesis_anchors = RollbackAnchors(
        minimum_generation=0,
        required_ancestor_commit_sha256=genesis_commit_sha256,
    )
    with CheckpointStore.open(checkpoint_root) as store:
        recovered_genesis = store.recover(
            expectations,
            limits=limits,
            anchors=genesis_anchors,
        )
    assert type(recovered_genesis) is VerifiedCheckpointHead
    recovered_genesis = recovered_genesis
    assert recovered_genesis.manifest == snapshot.plan.manifest
    assert recovered_genesis.pointer_status is PointerStatus.CURRENT
    _assert_head_matches_state(recovered_genesis, baseline.step_one_state)

    training_publication = prepare_training_publication(
        baseline.step_two_state,
        recovered_genesis,
        expectations,
    )
    expected_training_commit = _expected_commit(training_publication, recovered_genesis)
    expected_events = _expected_events(training_publication)
    target = _simple_event(crash_case.barrier, generation=1)
    publisher, endpoint, publisher_argv, publisher_stderr = _spawn_publisher(
        checkpoint_root,
        genesis_commit_sha256,
    )
    publisher_pid = publisher.pid
    observed = _kill_publisher_at_barrier(
        publisher,
        endpoint,
        publisher_stderr,
        expected_events,
        crash_case.barrier,
    )
    assert observed == expected_events[: expected_events.index(target) + 1]
    assert publisher_argv == _publisher_argv(
        checkpoint_root,
        genesis_commit_sha256,
        int(publisher_argv[-1]),
    )
    assert len(publisher_argv) == 12
    killed_staging = _assert_commit_crash_evidence(
        checkpoint_root,
        training_publication,
        recovered_genesis,
        commit_visible=crash_case.commit_visible,
    )

    selected_commit_sha256 = (
        expected_training_commit.sha256 if crash_case.commit_visible else genesis_commit_sha256
    )
    selected_anchors = RollbackAnchors(
        minimum_generation=crash_case.selected_generation,
        required_ancestor_commit_sha256=selected_commit_sha256,
    )
    recovery_child_pid, recovery_argv = _run_fresh_recovery_child(
        checkpoint_root,
        outcome=crash_case.recovery_outcome,
        minimum_generation=crash_case.selected_generation,
        required_ancestor_commit_sha256=selected_commit_sha256,
    )
    assert recovery_argv == _recovery_argv(
        checkpoint_root,
        outcome=crash_case.recovery_outcome,
        minimum_generation=crash_case.selected_generation,
        required_ancestor_commit_sha256=selected_commit_sha256,
    )
    assert len(recovery_argv) == 14
    _assert_staging_unchanged(checkpoint_root, killed_staging)

    with CheckpointStore.open(checkpoint_root) as store:
        recovered_after_crash = store.recover(
            expectations,
            limits=limits,
            anchors=selected_anchors,
        )
    assert type(recovered_after_crash) is VerifiedCheckpointHead
    recovered_after_crash = recovered_after_crash
    assert recovered_after_crash.head.commit_sha256 == selected_commit_sha256
    assert recovered_after_crash.manifest.generation == crash_case.selected_generation
    assert recovered_after_crash.pointer_status is crash_case.pointer_status
    assert recovered_after_crash.latest == recovered_genesis.latest
    assert tuple(node.generation for node in recovered_after_crash.chain) == tuple(
        range(crash_case.selected_generation + 1)
    )
    selected_state = (
        baseline.step_two_state if crash_case.commit_visible else baseline.step_one_state
    )
    _assert_head_matches_state(recovered_after_crash, selected_state)
    if crash_case.commit_visible:
        assert recovered_after_crash.head.commit == expected_training_commit
        assert recovered_after_crash.manifest == training_publication.plan.manifest
    else:
        assert recovered_after_crash.manifest == snapshot.plan.manifest
    assert (
        baseline.step_two_state.global_step - recovered_after_crash.manifest.global_step
        == crash_case.replayed_steps
    )
    _assert_staging_unchanged(checkpoint_root, killed_staging)

    reshard = prepare_offline_reshard_publication(
        recovered_after_crash,
        expectations,
        target_world_size=RECOVERY_WORLD_SIZE,
    )
    with CheckpointWriter.open(checkpoint_root) as writer:
        published_reshard = writer.publish(
            reshard.plan,
            expectations,
            expected_parent=reshard.expected_parent,
            limits=limits,
            anchors=selected_anchors,
        )
    assert published_reshard.pointer_warning is None
    assert published_reshard.cleanup_warning is None
    assert published_reshard.head.manifest.generation == crash_case.selected_generation + 1
    _assert_staging_unchanged(checkpoint_root, killed_staging)
    reshard_commit_sha256 = published_reshard.head.head.commit_sha256
    reshard_generation = published_reshard.head.manifest.generation
    reshard_anchors = RollbackAnchors(
        minimum_generation=reshard_generation,
        required_ancestor_commit_sha256=reshard_commit_sha256,
    )
    with CheckpointStore.open(checkpoint_root) as store:
        recovered_reshard = store.recover(
            expectations,
            limits=limits,
            anchors=reshard_anchors,
        )
    assert type(recovered_reshard) is VerifiedCheckpointHead
    recovered_reshard = recovered_reshard
    assert recovered_reshard.head.commit_sha256 == reshard_commit_sha256
    assert recovered_reshard.manifest.generation == reshard_generation
    assert recovered_reshard.manifest.lineage.operation == "offline_reshard"
    assert recovered_reshard.manifest.lineage.source_world_size == WORLD_SIZE
    assert recovered_reshard.manifest.lineage.target_world_size == RECOVERY_WORLD_SIZE
    assert recovered_reshard.manifest.topology.world_size == RECOVERY_WORLD_SIZE
    assert recovered_reshard.manifest.global_step == selected_state.global_step
    assert recovered_reshard.manifest.data_cursor.cursor == selected_state.next_cursor
    assert recovered_reshard.object_state == selected_state.object_state
    assert recovered_reshard.manifest.roots == selected_state.roots
    assert recovered_reshard.pointer_status is PointerStatus.CURRENT
    assert tuple(node.generation for node in recovered_reshard.chain) == tuple(
        range(reshard_generation + 1)
    )
    _assert_staging_unchanged(checkpoint_root, killed_staging)

    continuation = baseline.continuations[crash_case.selected_generation]
    _assert_topology_independent_plan_equal(
        continuation.four_plan,
        continuation.three_plan,
    )
    assert continuation.four_plan.cursor == selected_state.next_cursor
    assert continuation.three_plan.cursor == selected_state.next_cursor
    factory = _FixtureCommandFactory()
    restored_three_cluster = LocalProcessCluster(
        workload,
        world_size=RECOVERY_WORLD_SIZE,
        runtime_directory=crash_paths.runtime_three,
        command_factory=factory,
        run_id=RUN_ID,
        session_id=RESTORED_THREE_SESSION_ID,
        membership_epoch=RESTORED_THREE_MEMBERSHIP_EPOCH,
        timeout_seconds=_CLUSTER_TIMEOUT_SECONDS,
        recovery_head=recovered_reshard,
    )
    continued_result = restored_three_cluster.run_one_step()
    continued = continued_result.distributed_step
    _assert_cluster_success(continued_result)
    _assert_runtime_clean(crash_paths.runtime_three)
    assert continued_result.initial_logical_root == selected_state.roots.logical_state_sha256
    assert continued.global_step == continuation.oracle.global_step
    assert continued.next_cursor == continuation.oracle.next_cursor
    assert continued.states == continuation.oracle.states
    assert continued.model_chunks == continuation.oracle.model_chunks
    assert continued.model_root == continuation.oracle.model_root
    assert continued.optimizer_root == continuation.oracle.optimizer_root
    assert continued.training_root == continuation.oracle.training_root
    assert continued.logical_root == _oracle_logical_root(expectations, continuation.oracle)
    assert continued.global_step - recovered_after_crash.manifest.global_step == 1
    if not crash_case.commit_visible:
        assert continued.global_step == baseline.step_two_state.global_step
        assert continued.states == baseline.step_two_state.object_state.optimizer_states
        assert continued.model_chunks == baseline.step_two_state.object_state.model_chunks

    final_state = continued_result.checkpoint_state(expectations)
    final_publication = prepare_training_publication(
        final_state,
        recovered_reshard,
        expectations,
    )
    with CheckpointWriter.open(checkpoint_root) as writer:
        published_final = writer.publish(
            final_publication.plan,
            expectations,
            expected_parent=final_publication.expected_parent,
            limits=limits,
            anchors=reshard_anchors,
        )
    assert published_final.pointer_warning is None
    assert published_final.cleanup_warning is None
    _assert_staging_unchanged(checkpoint_root, killed_staging)

    final_commit_sha256 = published_final.head.head.commit_sha256
    final_generation = published_final.head.manifest.generation
    assert final_generation == crash_case.selected_generation + 2
    final_anchors = RollbackAnchors(
        minimum_generation=final_generation,
        required_ancestor_commit_sha256=final_commit_sha256,
    )
    with CheckpointStore.open(checkpoint_root) as store:
        recovered_final = store.recover(
            expectations,
            limits=limits,
            anchors=final_anchors,
        )
    assert type(recovered_final) is VerifiedCheckpointHead
    recovered_final = recovered_final
    assert recovered_final.head.commit_sha256 == final_commit_sha256
    assert recovered_final.manifest == final_publication.plan.manifest
    assert recovered_final.pointer_status is PointerStatus.CURRENT
    assert tuple(node.generation for node in recovered_final.chain) == tuple(
        range(final_generation + 1)
    )
    expected_operations = (
        ("snapshot", "training_checkpoint", "offline_reshard", "training_checkpoint")
        if crash_case.commit_visible
        else ("snapshot", "offline_reshard", "training_checkpoint")
    )
    assert (
        tuple(node.verified_manifest.manifest.lineage.operation for node in recovered_final.chain)
        == expected_operations
    )
    _assert_head_matches_state(recovered_final, final_state)
    assert recovered_final.latest is not None
    assert recovered_final.latest.commit_sha256 == final_commit_sha256
    assert recovered_final.latest.manifest_sha256 == manifest_sha256(recovered_final.manifest)
    _assert_regular_bytes(
        checkpoint_root / "refs" / "LATEST",
        encode_latest(recovered_final.latest),
    )
    assert {path.name for path in (checkpoint_root / "refs").iterdir()} == {"LATEST"}
    _assert_staging_unchanged(checkpoint_root, killed_staging)
    assert {path.name for path in (checkpoint_root / "staging").iterdir()} == {killed_staging.name}

    worker_pids = tuple(worker.pid for worker in continued_result.workers)
    assert len(worker_pids) == RECOVERY_WORLD_SIZE
    assert os.getpid() not in {*worker_pids, publisher_pid, recovery_child_pid}
    for pid in worker_pids:
        _assert_reaped(pid)
    _assert_reaped(publisher_pid)
    _assert_reaped(recovery_child_pid)
    assert len(factory.calls) == RECOVERY_WORLD_SIZE
    assert tuple(config.rank for config, _ in factory.calls) == tuple(range(RECOVERY_WORLD_SIZE))
    assert all(config.restore_required for config, _ in factory.calls)
    assert all(len(argv) == 8 for _, argv in factory.calls)
    assert all("--session-config-hex" in argv for _, argv in factory.calls)
