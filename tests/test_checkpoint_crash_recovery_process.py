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
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final

import pytest
from helpers.checkpoint_fixture import initialize_store_root
from helpers.fashion_mnist_fixture import (
    deterministic_fashion_mnist_workload,
    deterministic_fixture_ledger,
)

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
from shardlift.oracle import run_oracle_step
from shardlift.worker_session import WorkerSessionConfig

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
) -> tuple[subprocess.Popen[bytes], socket.socket, tuple[str, ...]]:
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
    return process, parent_endpoint, argv


def _abort_and_reap(process: subprocess.Popen[bytes]) -> None:
    if process.poll() is None:
        process.kill()
    try:
        process.communicate(timeout=_REAP_TIMEOUT_SECONDS)
    except subprocess.TimeoutExpired:
        process.kill()
        process.communicate(timeout=_REAP_TIMEOUT_SECONDS)


def _kill_publisher_at_commit_fsync(
    process: subprocess.Popen[bytes],
    endpoint: socket.socket,
    expected_events: tuple[CheckpointFaultEvent, ...],
) -> tuple[CheckpointFaultEvent, ...]:
    target = _simple_event(CheckpointBarrier.COMMIT_AFTER_FILE_FSYNC, generation=1)
    deadline = time.monotonic() + _FAULT_DEADLINE_SECONDS
    observed: list[CheckpointFaultEvent] = []
    killed = False
    stderr = b""
    try:
        for expected in expected_events:
            remaining = deadline - time.monotonic()
            assert remaining > 0, "publisher did not reach COMMIT_AFTER_FILE_FSYNC before deadline"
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
        _stdout, captured_stderr = process.communicate(timeout=_REAP_TIMEOUT_SECONDS)
        stderr = b"" if captured_stderr is None else captured_stderr
    except BaseException:
        _abort_and_reap(process)
        raise
    finally:
        endpoint.close()

    assert endpoint.fileno() == -1
    assert process.returncode == -signal.SIGKILL, stderr.decode("utf-8", errors="replace")
    assert len(stderr) <= _MAX_CHILD_STDERR_BYTES
    if process.stderr is not None:
        process.stderr.close()
        assert process.stderr.closed
    _assert_reaped(process.pid)
    return tuple(observed)


def _run_fresh_recovery_child(root: Path, genesis_commit_sha256: str) -> int:
    argv = (
        sys.executable,
        "-I",
        "-B",
        os.fspath(_CRASH_HELPER),
        "--mode",
        "recover",
        "--root",
        os.fspath(root),
        "--genesis-commit-sha256",
        genesis_commit_sha256,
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
    try:
        stdout, stderr = process.communicate(timeout=_RECOVERY_TIMEOUT_SECONDS)
    except BaseException:
        _abort_and_reap(process)
        raise
    assert process.returncode == 0, stderr.decode("utf-8", errors="replace")
    assert stdout == b""
    assert len(stderr) <= _MAX_CHILD_STDERR_BYTES
    if process.stdout is not None:
        process.stdout.close()
        assert process.stdout.closed
    if process.stderr is not None:
        process.stderr.close()
        assert process.stderr.closed
    _assert_reaped(process.pid)
    return process.pid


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


def _assert_precommit_crash_evidence(
    checkpoint_root: Path,
    publication: PreparedCheckpointPublication,
    parent: VerifiedCheckpointHead,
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
    assert tuple(transaction.iterdir()) == (staged_commit,)
    _assert_regular_bytes(staged_commit, encode_commit(expected_commit))
    assert not (checkpoint_root / "commits" / commit_locator.filename).exists()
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

    parent_commit_locator = CommitLocator(
        generation=parent.manifest.generation,
        commit_sha256=parent.head.commit_sha256,
    )
    parent_manifest_locator = ManifestLocator(
        generation=parent.manifest.generation,
        manifest_sha256=parent.head.verified_manifest.manifest_sha256,
    )
    assert {path.name for path in (checkpoint_root / "commits").iterdir()} == {
        parent_commit_locator.filename
    }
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
        _manifest_object_digests(parent) | candidate_references,
    )

    assert type(parent.latest) is LatestPointer
    _assert_regular_bytes(checkpoint_root / "refs" / "LATEST", encode_latest(parent.latest))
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


def test_sigkill_before_commit_recovers_genesis_and_replays_step_two_after_four_to_three_reshard() -> (
    None
):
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
        prefix=".sg-",
        dir=Path.cwd(),
    ) as raw_gate:
        gate_root = Path(raw_gate)
        checkpoint_root = gate_root / "checkpoints"
        runtime_cold = gate_root / "c"
        runtime_four = gate_root / "f"
        runtime_three = gate_root / "t"
        for runtime_directory in (runtime_cold, runtime_four, runtime_three):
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

        training_publication = prepare_training_publication(
            step_two_four_result.checkpoint_state(expectations),
            recovered_genesis,
            expectations,
        )
        expected_events = _expected_events(training_publication)
        target = _simple_event(CheckpointBarrier.COMMIT_AFTER_FILE_FSYNC, generation=1)
        publisher, endpoint, publisher_argv = _spawn_publisher(
            checkpoint_root,
            genesis_commit_sha256,
        )
        publisher_pid = publisher.pid
        observed = _kill_publisher_at_commit_fsync(publisher, endpoint, expected_events)
        assert observed == expected_events[: expected_events.index(target) + 1]
        assert publisher_argv == _publisher_argv(
            checkpoint_root,
            genesis_commit_sha256,
            int(publisher_argv[-1]),
        )
        assert len(publisher_argv) == 12
        killed_staging = _assert_precommit_crash_evidence(
            checkpoint_root,
            training_publication,
            recovered_genesis,
        )

        recovery_child_pid = _run_fresh_recovery_child(
            checkpoint_root,
            genesis_commit_sha256,
        )
        with CheckpointStore.open(checkpoint_root) as store:
            recovered_after_crash = store.recover(
                expectations,
                limits=limits,
                anchors=genesis_anchors,
            )
        assert type(recovered_after_crash) is VerifiedCheckpointHead
        recovered_after_crash = recovered_after_crash
        assert recovered_after_crash.head.commit_sha256 == genesis_commit_sha256
        assert recovered_after_crash.manifest.generation == 0
        assert recovered_after_crash.pointer_status is PointerStatus.CURRENT
        assert recovered_after_crash.object_state == recovered_genesis.object_state
        assert recovered_after_crash.manifest == recovered_genesis.manifest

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
                anchors=genesis_anchors,
            )
        assert published_reshard.pointer_warning is None
        assert published_reshard.cleanup_warning is None
        _assert_staging_unchanged(checkpoint_root, killed_staging)
        reshard_commit_sha256 = published_reshard.head.head.commit_sha256
        reshard_anchors = RollbackAnchors(
            minimum_generation=1,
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
        assert recovered_reshard.manifest.generation == 1
        assert recovered_reshard.manifest.topology.world_size == RECOVERY_WORLD_SIZE
        assert recovered_reshard.object_state == recovered_genesis.object_state
        assert recovered_reshard.pointer_status is PointerStatus.CURRENT
        assert tuple(node.generation for node in recovered_reshard.chain) == (0, 1)
        assert recovered_reshard.manifest.data_cursor.cursor == recovery_plan.cursor

        restored_three_cluster = LocalProcessCluster(
            workload,
            world_size=RECOVERY_WORLD_SIZE,
            runtime_directory=runtime_three,
            command_factory=factory,
            run_id=RUN_ID,
            session_id=RESTORED_THREE_SESSION_ID,
            membership_epoch=RESTORED_THREE_MEMBERSHIP_EPOCH,
            timeout_seconds=_CLUSTER_TIMEOUT_SECONDS,
            recovery_head=recovered_reshard,
        )
        step_two_three_result = restored_three_cluster.run_one_step()
        step_two_three = step_two_three_result.distributed_step
        _assert_cluster_success(step_two_three_result)
        _assert_runtime_clean(runtime_three)

        assert step_two_three_result.initial_logical_root == step_one.logical_root
        assert step_two_three.global_step == step_two_four.global_step == oracle.global_step
        assert step_two_three.next_cursor == step_two_four.next_cursor == oracle.next_cursor
        assert step_two_three.states == step_two_four.states == oracle.states
        assert step_two_three.model_chunks == step_two_four.model_chunks == oracle.model_chunks
        assert step_two_three.model_root == step_two_four.model_root == oracle.model_root
        assert (
            step_two_three.optimizer_root == step_two_four.optimizer_root == oracle.optimizer_root
        )
        assert step_two_three.training_root == step_two_four.training_root == oracle.training_root
        assert step_two_three.logical_root == step_two_four.logical_root
        assert (step_two_three.global_step - recovered_after_crash.manifest.global_step) == 1

        final_publication = prepare_training_publication(
            step_two_three_result.checkpoint_state(expectations),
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
        final_anchors = RollbackAnchors(
            minimum_generation=2,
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
        assert recovered_final.manifest.generation == 2
        assert recovered_final.manifest.global_step == step_two_three.global_step == 2
        assert recovered_final.manifest.data_cursor.cursor == step_two_three.next_cursor
        assert recovered_final.manifest.topology.world_size == RECOVERY_WORLD_SIZE
        assert recovered_final.object_state.model_chunks == step_two_three.model_chunks
        assert recovered_final.object_state.optimizer_states == step_two_three.states
        assert recovered_final.manifest.roots.model_state_sha256 == oracle.model_root
        assert recovered_final.manifest.roots.optimizer_state_sha256 == oracle.optimizer_root
        assert recovered_final.manifest.roots.training_state_sha256 == oracle.training_root
        assert recovered_final.manifest.roots.logical_state_sha256 == step_two_three.logical_root
        assert tuple(node.generation for node in recovered_final.chain) == (0, 1, 2)
        assert recovered_final.pointer_status is PointerStatus.CURRENT
        _assert_staging_unchanged(checkpoint_root, killed_staging)

        all_workers = (
            *step_one_result.workers,
            *step_two_four_result.workers,
            *step_two_three_result.workers,
        )
        all_pids = tuple(worker.pid for worker in all_workers)
        assert len(all_workers) == WORLD_SIZE + WORLD_SIZE + RECOVERY_WORLD_SIZE
        assert os.getpid() not in {*all_pids, publisher_pid, recovery_child_pid}
        for pid in all_pids:
            _assert_reaped(pid)
        _assert_reaped(publisher_pid)
        _assert_reaped(recovery_child_pid)
        for runtime_directory in (runtime_cold, runtime_four, runtime_three):
            _assert_runtime_clean(runtime_directory)

        assert len(factory.calls) == WORLD_SIZE + WORLD_SIZE + RECOVERY_WORLD_SIZE
        assert tuple(config.rank for config, _ in factory.calls[:WORLD_SIZE]) == tuple(
            range(WORLD_SIZE)
        )
        assert tuple(
            config.rank for config, _ in factory.calls[WORLD_SIZE : 2 * WORLD_SIZE]
        ) == tuple(range(WORLD_SIZE))
        assert tuple(config.rank for config, _ in factory.calls[2 * WORLD_SIZE :]) == tuple(
            range(RECOVERY_WORLD_SIZE)
        )
        assert all(not config.restore_required for config, _ in factory.calls[:WORLD_SIZE])
        assert all(config.restore_required for config, _ in factory.calls[WORLD_SIZE:])
        assert all(len(argv) == 8 for _, argv in factory.calls)
        assert all("--session-config-hex" in argv for _, argv in factory.calls)

    assert not gate_root.exists()
