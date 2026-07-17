from __future__ import annotations

import os
import socket
from collections.abc import Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, replace
from typing import cast

import pytest
from helpers.checkpoint_fixture import make_candidate, make_latest
from helpers.fashion_mnist_fixture import (
    deterministic_fashion_mnist_workload,
    deterministic_fixture_ledger,
)

import shardlift.checkpoint_recovery as checkpoint_recovery
from shardlift.channel import PeerChannel
from shardlift.checkpoint_authority import (
    CheckpointExpectations,
    VerifiedCheckpointHead,
    finalize_recovery,
    select_authority,
)
from shardlift.checkpoint_recovery import (
    WorkerRecoveryAnchor,
    WorkerRecoveryAssignment,
    coordinator_recovery_anchor,
    worker_recovery_assignment,
)
from shardlift.checkpoint_schema import MAX_SCHEMA_INTEGER
from shardlift.ledger import LedgerCursor
from shardlift.messages import (
    ControlKind,
    ControlMessage,
    TensorChunkMessage,
    TensorRole,
)
from shardlift.protocol import MessageType, SessionFence
from shardlift.transport import UnixFrameTransport
from shardlift.worker_loop import WorkerLoopError, WorkerLoopResult, run_worker_loop
from shardlift.worker_runtime import WorkerPhase, WorkerRuntime
from shardlift.workload import FashionMNISTWorkload

RUN_ID = "a" * 64
SESSION_ID = "b" * 32
MODEL_SEED = 307
RUN_SEED = 211
FIXTURE_SEED = 101
RANK = 1
WORLD_SIZE = 3
TIMEOUT = 10.0


@dataclass(frozen=True, slots=True)
class _RecoveryCase:
    workload: FashionMNISTWorkload
    expectations: CheckpointExpectations
    assignment: WorkerRecoveryAssignment
    anchor: WorkerRecoveryAnchor


@pytest.fixture(scope="module")
def recovery_case() -> _RecoveryCase:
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
    candidate = make_candidate(
        expectations,
        generation=0,
        cursor=LedgerCursor(epoch=1, batch=0),
        target_world_size=WORLD_SIZE,
        parameter_value=0.25,
        first_moment_value=1.0,
        second_moment_value=2.0,
        chunk_value_stride=0.001,
    )
    authority = select_authority((candidate,), expectations, None)
    recovered = finalize_recovery(authority, make_latest(candidate))
    assert type(recovered) is VerifiedCheckpointHead
    assignment = worker_recovery_assignment(
        recovered,
        expectations,
        rank=RANK,
    )
    return _RecoveryCase(
        workload=workload,
        expectations=expectations,
        assignment=assignment,
        anchor=coordinator_recovery_anchor(assignment),
    )


@dataclass(frozen=True, slots=True)
class _ChannelPair:
    coordinator: PeerChannel
    worker: PeerChannel

    def close(self) -> None:
        self.coordinator.close()
        self.worker.close()


def _channel_pair() -> _ChannelPair:
    coordinator_socket, worker_socket = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    pid = os.getpid()
    uid = os.geteuid()
    gid = os.getegid()
    fence = SessionFence(
        run_id=RUN_ID,
        session_id=SESSION_ID,
        membership_epoch=3,
        world_size=WORLD_SIZE,
    )
    coordinator_transport: UnixFrameTransport | None = None
    try:
        coordinator_transport = UnixFrameTransport.from_connected_socket(
            coordinator_socket,
            expected_peer_pid=pid,
            expected_peer_uid=uid,
            expected_peer_gid=gid,
            fence=fence,
        )
        worker_transport = UnixFrameTransport.from_connected_socket(
            worker_socket,
            expected_peer_pid=pid,
            expected_peer_uid=uid,
            expected_peer_gid=gid,
            fence=fence,
        )
    except Exception:
        if coordinator_transport is None:
            coordinator_socket.close()
        else:
            coordinator_transport.close()
        worker_socket.close()
        raise
    return _ChannelPair(
        coordinator=PeerChannel(
            coordinator_transport,
            run_id=RUN_ID,
            session_id=SESSION_ID,
            membership_epoch=3,
            world_size=WORLD_SIZE,
            rank=RANK,
        ),
        worker=PeerChannel(
            worker_transport,
            run_id=RUN_ID,
            session_id=SESSION_ID,
            membership_epoch=3,
            world_size=WORLD_SIZE,
            rank=RANK,
        ),
    )


def _runtime(case: _RecoveryCase) -> WorkerRuntime:
    return WorkerRuntime(
        rank=RANK,
        world_size=WORLD_SIZE,
        run_id=RUN_ID,
        ledger=deterministic_fixture_ledger(case.workload),
        model_seed=MODEL_SEED,
        hyperparameters=case.workload.adamw,
    )


def _welcome(runtime: WorkerRuntime, state_root: str) -> ControlMessage:
    return ControlMessage(
        ControlKind.WELCOME,
        {
            "model_schema_sha256": runtime.registry.model_schema_sha256,
            "rank": runtime.rank,
            "state_root": state_root,
            "world_size": runtime.world_size,
        },
    )


def _restore_begin(anchor: WorkerRecoveryAnchor, cursor: LedgerCursor) -> ControlMessage:
    return ControlMessage(
        ControlKind.RESTORE_BEGIN,
        {
            "global_step": anchor.global_step,
            "logical_root": anchor.logical_root,
            "model_root": anchor.model_root,
            "next_cursor": {"batch": cursor.batch, "epoch": cursor.epoch},
            "next_cursor_sha256": anchor.next_cursor_sha256,
            "optimizer_root": anchor.optimizer_root,
            "owner_root": anchor.owner_root,
            "rank": anchor.rank,
            "source_commit_sha256": anchor.source_commit_sha256,
            "source_generation": anchor.source_generation,
            "source_manifest_sha256": anchor.source_manifest_sha256,
            "training_root": anchor.training_root,
            "world_size": anchor.world_size,
        },
    )


def _restore_tensor(
    runtime: WorkerRuntime,
    *,
    role: TensorRole,
    ordinal: int,
    payload: bytes,
    global_step: int,
    chunk_id: str | None = None,
    declared_ordinal: int | None = None,
    element_count: int | None = None,
) -> TensorChunkMessage:
    chunk = runtime.registry.chunks[ordinal]
    return TensorChunkMessage(
        role=role,
        chunk_id=chunk.chunk_id if chunk_id is None else chunk_id,
        chunk_ordinal=chunk.ordinal if declared_ordinal is None else declared_ordinal,
        global_step=global_step,
        element_count=(
            chunk.element_end - chunk.element_start if element_count is None else element_count
        ),
        tensor=payload,
    )


def _send_begin(
    running: _RunningWorker,
    case: _RecoveryCase,
    *,
    anchor: WorkerRecoveryAnchor | None = None,
) -> WorkerRecoveryAnchor:
    selected = case.anchor if anchor is None else anchor
    running.pair.coordinator.send_control(
        MessageType.RESTORE_BEGIN,
        _restore_begin(selected, case.assignment.next_cursor),
        step=0,
        timeout_seconds=TIMEOUT,
    )
    return selected


def _send_model_chunks(
    running: _RunningWorker,
    case: _RecoveryCase,
    *,
    anchor: WorkerRecoveryAnchor | None = None,
    payload_overrides: dict[int, bytes] | None = None,
) -> None:
    selected = case.anchor if anchor is None else anchor
    for ordinal, payload in enumerate(case.assignment.model_chunks):
        running.pair.coordinator.send_tensor(
            MessageType.RESTORE_CHUNK,
            _restore_tensor(
                running.runtime,
                role=TensorRole.PARAMETER,
                ordinal=ordinal,
                payload=(
                    payload.payload
                    if payload_overrides is None
                    else payload_overrides.get(ordinal, payload.payload)
                ),
                global_step=selected.global_step,
            ),
            step=selected.global_step,
            timeout_seconds=TIMEOUT,
        )


def _send_owned_moments(running: _RunningWorker, case: _RecoveryCase) -> None:
    for offset, state in enumerate(case.assignment.owned_states):
        ordinal = case.assignment.ownership.start + offset
        for role, payload in (
            (TensorRole.FIRST_MOMENT, state.first_moment),
            (TensorRole.SECOND_MOMENT, state.second_moment),
        ):
            running.pair.coordinator.send_tensor(
                MessageType.RESTORE_CHUNK,
                _restore_tensor(
                    running.runtime,
                    role=role,
                    ordinal=ordinal,
                    payload=payload,
                    global_step=case.anchor.global_step,
                ),
                step=case.anchor.global_step,
                timeout_seconds=TIMEOUT,
            )


@dataclass(frozen=True, slots=True)
class _RunningWorker:
    pair: _ChannelPair
    runtime: WorkerRuntime
    future: Future[WorkerLoopResult]
    executor: ThreadPoolExecutor


@contextmanager
def _running_worker(
    case: _RecoveryCase,
    *,
    max_steps: int = 0,
    welcome_root: str | None = None,
) -> Iterator[_RunningWorker]:
    pair = _channel_pair()
    runtime = _runtime(case)
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="restore-worker")
    future = executor.submit(
        run_worker_loop,
        pair.worker,
        runtime,
        case.workload,
        max_steps=max_steps,
        timeout_seconds=TIMEOUT,
        restore_required=True,
        recovery_expectations=case.expectations,
    )
    running = _RunningWorker(pair, runtime, future, executor)
    try:
        hello = pair.coordinator.recv_control(
            MessageType.HELLO,
            step=0,
            timeout_seconds=TIMEOUT,
        )
        assert hello.body == {
            "model_schema_sha256": runtime.registry.model_schema_sha256,
            "pid": os.getpid(),
            "uid": os.geteuid(),
        }
        pair.coordinator.send_control(
            MessageType.WELCOME,
            _welcome(runtime, case.anchor.logical_root if welcome_root is None else welcome_root),
            step=0,
            timeout_seconds=TIMEOUT,
        )
        yield running
    finally:
        pair.close()
        executor.shutdown(wait=True, cancel_futures=True)


def _assert_pristine_failure(running: _RunningWorker, *, match: str) -> None:
    with pytest.raises(WorkerLoopError, match=match):
        running.future.result(timeout=TIMEOUT)
    assert running.runtime.phase is WorkerPhase.IDLE
    assert running.runtime.committed_step == 0
    assert running.runtime.committed_state_root is None


def test_authenticated_restore_stream_installs_and_acknowledges_exact_state(
    recovery_case: _RecoveryCase,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def forbidden(_: WorkerRecoveryAssignment) -> WorkerRecoveryAnchor:
        raise AssertionError("worker must never derive its anchor from streamed state")

    monkeypatch.setattr(
        checkpoint_recovery,
        "coordinator_recovery_anchor",
        forbidden,
    )
    with _running_worker(recovery_case) as running:
        _send_begin(running, recovery_case)
        _send_model_chunks(running, recovery_case)
        _send_owned_moments(running, recovery_case)
        expected_ack = ControlMessage(
            ControlKind.RESTORE_ACK,
            {
                "global_step": recovery_case.anchor.global_step,
                "logical_root": recovery_case.anchor.logical_root,
                "model_root": recovery_case.anchor.model_root,
                "owner_root": recovery_case.anchor.owner_root,
                "source_commit_sha256": recovery_case.anchor.source_commit_sha256,
                "source_generation": recovery_case.anchor.source_generation,
                "source_manifest_sha256": recovery_case.anchor.source_manifest_sha256,
            },
        )
        assert (
            running.pair.coordinator.recv_control(
                MessageType.RESTORE_ACK,
                step=recovery_case.anchor.global_step,
                timeout_seconds=TIMEOUT,
            )
            == expected_ack
        )

        shutdown = ControlMessage(ControlKind.SHUTDOWN, {"reason": "restored test complete"})
        running.pair.coordinator.send_control(
            MessageType.SHUTDOWN,
            shutdown,
            step=recovery_case.anchor.global_step,
            timeout_seconds=TIMEOUT,
        )
        assert (
            running.pair.coordinator.recv_control(
                MessageType.SHUTDOWN,
                step=recovery_case.anchor.global_step,
                timeout_seconds=TIMEOUT,
            )
            == shutdown
        )
        result = running.future.result(timeout=TIMEOUT)

    assert result.committed_step == recovery_case.assignment.global_step
    assert result.committed_cursor == recovery_case.assignment.next_cursor
    assert result.model_root == recovery_case.assignment.model_root
    assert result.owner_state_root == recovery_case.assignment.owner_root
    assert result.global_state_root == recovery_case.assignment.logical_root
    assert running.runtime.owned_states == recovery_case.assignment.owned_states
    assert result.counts.restore_begins == 1
    assert result.counts.restore_chunks == 28 + 2 * recovery_case.assignment.ownership.count
    assert result.counts.restore_acks_sent == 1
    assert result.counts.step_plans == 0
    assert result.counts.shutdown_received == result.counts.shutdown_acks_sent == 1


def test_restore_rejects_moment_role_before_parameter_stream(
    recovery_case: _RecoveryCase,
) -> None:
    with _running_worker(recovery_case) as running:
        anchor = _send_begin(running, recovery_case)
        first_chunk = recovery_case.assignment.model_chunks[0]
        running.pair.coordinator.send_tensor(
            MessageType.RESTORE_CHUNK,
            _restore_tensor(
                running.runtime,
                role=TensorRole.FIRST_MOMENT,
                ordinal=0,
                payload=first_chunk.payload,
                global_step=anchor.global_step,
            ),
            step=anchor.global_step,
            timeout_seconds=TIMEOUT,
        )
        _assert_pristine_failure(running, match="pending step was aborted")


@pytest.mark.parametrize("mutation", ["chunk_id", "ordinal", "truncated"])
def test_restore_rejects_parameter_identity_and_reports_recovered_error_step(
    recovery_case: _RecoveryCase,
    mutation: str,
) -> None:
    with _running_worker(recovery_case) as running:
        anchor = _send_begin(running, recovery_case)
        chunk = running.runtime.registry.chunks[0]
        payload = recovery_case.assignment.model_chunks[0].payload
        kwargs: dict[str, object] = {}
        if mutation == "chunk_id":
            kwargs["chunk_id"] = running.runtime.registry.chunks[1].chunk_id
        elif mutation == "ordinal":
            kwargs["declared_ordinal"] = 1
        else:
            count = chunk.element_end - chunk.element_start - 1
            kwargs["element_count"] = count
            payload = payload[: count * 4]
        message = _restore_tensor(
            running.runtime,
            role=TensorRole.PARAMETER,
            ordinal=0,
            payload=payload,
            global_step=anchor.global_step,
            chunk_id=cast(str | None, kwargs.get("chunk_id")),
            declared_ordinal=cast(int | None, kwargs.get("declared_ordinal")),
            element_count=cast(int | None, kwargs.get("element_count")),
        )
        running.pair.coordinator.send_tensor(
            MessageType.RESTORE_CHUNK,
            message,
            step=anchor.global_step,
            timeout_seconds=TIMEOUT,
        )
        error = running.pair.coordinator.recv_control(
            MessageType.ERROR,
            step=anchor.global_step,
            timeout_seconds=TIMEOUT,
        )
        assert "RESTORE_CHUNK" in cast(str, error.body["message"])
        _assert_pristine_failure(running, match="canonical registry schedule")


def test_restore_rejects_second_moment_before_first_moment(
    recovery_case: _RecoveryCase,
) -> None:
    with _running_worker(recovery_case) as running:
        anchor = _send_begin(running, recovery_case)
        _send_model_chunks(running, recovery_case)
        state = recovery_case.assignment.owned_states[0]
        ordinal = recovery_case.assignment.ownership.start
        running.pair.coordinator.send_tensor(
            MessageType.RESTORE_CHUNK,
            _restore_tensor(
                running.runtime,
                role=TensorRole.SECOND_MOMENT,
                ordinal=ordinal,
                payload=state.second_moment,
                global_step=anchor.global_step,
            ),
            step=anchor.global_step,
            timeout_seconds=TIMEOUT,
        )
        _assert_pristine_failure(running, match="pending step was aborted")


def test_restore_rejects_full_length_tensor_tamper_by_authenticated_roots(
    recovery_case: _RecoveryCase,
) -> None:
    tampered_ordinal = 0
    ownership = recovery_case.assignment.ownership
    assert not ownership.start <= tampered_ordinal < ownership.end
    original = recovery_case.assignment.model_chunks[tampered_ordinal].payload
    tampered = bytes((original[0] ^ 1,)) + original[1:]
    assert len(tampered) == len(original)
    assert tampered != original

    with _running_worker(recovery_case) as running:
        pristine = (
            running.runtime.committed_cursor,
            running.runtime.committed_model_root,
            running.runtime.committed_owner_state_root,
            running.runtime.owned_states,
        )
        anchor = _send_begin(running, recovery_case)
        _send_model_chunks(
            running,
            recovery_case,
            payload_overrides={tampered_ordinal: tampered},
        )
        _send_owned_moments(running, recovery_case)

        error = running.pair.coordinator.recv_control(
            MessageType.ERROR,
            step=anchor.global_step,
            timeout_seconds=TIMEOUT,
        )
        assert "state does not match recovery anchor" in cast(str, error.body["message"])
        _assert_pristine_failure(running, match="pending step was aborted")
        assert (
            running.runtime.committed_cursor,
            running.runtime.committed_model_root,
            running.runtime.committed_owner_state_root,
            running.runtime.owned_states,
        ) == pristine


@pytest.mark.parametrize(
    ("rank", "world_size"),
    [
        (0, WORLD_SIZE),
        (RANK, WORLD_SIZE - 1),
    ],
)
def test_restore_begin_topology_mismatch_is_rejected_before_tensors(
    recovery_case: _RecoveryCase,
    rank: int,
    world_size: int,
) -> None:
    mismatched_anchor = replace(
        recovery_case.anchor,
        rank=rank,
        world_size=world_size,
    )
    with _running_worker(recovery_case) as running:
        _send_begin(running, recovery_case, anchor=mismatched_anchor)
        error = running.pair.coordinator.recv_control(
            MessageType.ERROR,
            step=mismatched_anchor.global_step,
            timeout_seconds=TIMEOUT,
        )
        assert "topology differs" in cast(str, error.body["message"])
        _assert_pristine_failure(running, match="topology differs")


def test_welcome_root_mismatch_is_rejected_before_any_tensor(
    recovery_case: _RecoveryCase,
) -> None:
    mismatched_root = "f" * 64
    assert mismatched_root != recovery_case.anchor.logical_root
    with _running_worker(recovery_case, welcome_root=mismatched_root) as running:
        _send_begin(running, recovery_case)
        error = running.pair.coordinator.recv_control(
            MessageType.ERROR,
            step=recovery_case.anchor.global_step,
            timeout_seconds=TIMEOUT,
        )
        assert "WELCOME state root" in cast(str, error.body["message"])
        _assert_pristine_failure(running, match="WELCOME state root")


def test_eof_after_restore_begin_aborts_pristine_runtime(
    recovery_case: _RecoveryCase,
) -> None:
    with _running_worker(recovery_case) as running:
        _send_begin(running, recovery_case)
        running.pair.coordinator.close()
        _assert_pristine_failure(running, match="pending step was aborted")


@pytest.mark.parametrize(
    ("restore_required", "expectations_kind"),
    [
        (True, "none"),
        (False, "exact"),
        (cast(bool, 1), "none"),
        (True, "wrong"),
    ],
)
def test_restore_configuration_pair_fails_closed_before_hello(
    recovery_case: _RecoveryCase,
    restore_required: bool,
    expectations_kind: str,
) -> None:
    pair = _channel_pair()
    runtime = _runtime(recovery_case)
    expectations: CheckpointExpectations | None
    if expectations_kind == "exact":
        expectations = recovery_case.expectations
    elif expectations_kind == "wrong":
        expectations = cast(CheckpointExpectations, object())
    else:
        expectations = None
    try:
        with pytest.raises(WorkerLoopError, match=r"restore_required|expectations"):
            run_worker_loop(
                pair.worker,
                runtime,
                recovery_case.workload,
                max_steps=0,
                timeout_seconds=TIMEOUT,
                restore_required=restore_required,
                recovery_expectations=expectations,
            )
        error = pair.coordinator.recv_control(
            MessageType.ERROR,
            step=0,
            timeout_seconds=TIMEOUT,
        )
        assert error.body["code"] == "worker_loop_failure"
        assert runtime.committed_step == 0
        assert runtime.committed_state_root is None
    finally:
        pair.close()


@pytest.mark.parametrize(
    ("remaining_capacity", "max_steps", "accepted"),
    [
        (1, 1, True),
        (1, 2, False),
    ],
)
def test_restore_step_capacity_is_checked_before_tensor_receipt(
    recovery_case: _RecoveryCase,
    remaining_capacity: int,
    max_steps: int,
    accepted: bool,
) -> None:
    anchor = replace(
        recovery_case.anchor,
        global_step=MAX_SCHEMA_INTEGER - remaining_capacity,
    )
    with _running_worker(
        recovery_case,
        max_steps=max_steps,
        welcome_root=anchor.logical_root,
    ) as running:
        _send_begin(running, recovery_case, anchor=anchor)
        if not accepted:
            error = running.pair.coordinator.recv_control(
                MessageType.ERROR,
                step=anchor.global_step,
                timeout_seconds=TIMEOUT,
            )
            assert "step capacity" in cast(str, error.body["message"])
            _assert_pristine_failure(running, match="step capacity")
            return

        chunk = running.runtime.registry.chunks[0]
        full = recovery_case.assignment.model_chunks[0].payload
        truncated_count = chunk.element_end - chunk.element_start - 1
        running.pair.coordinator.send_tensor(
            MessageType.RESTORE_CHUNK,
            _restore_tensor(
                running.runtime,
                role=TensorRole.PARAMETER,
                ordinal=0,
                payload=full[: truncated_count * 4],
                global_step=anchor.global_step,
                element_count=truncated_count,
            ),
            step=anchor.global_step,
            timeout_seconds=TIMEOUT,
        )
        error = running.pair.coordinator.recv_control(
            MessageType.ERROR,
            step=anchor.global_step,
            timeout_seconds=TIMEOUT,
        )
        assert "RESTORE_CHUNK" in cast(str, error.body["message"])
        _assert_pristine_failure(running, match="canonical registry schedule")
