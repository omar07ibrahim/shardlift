from __future__ import annotations

import os
import socket
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from threading import Event
from typing import cast

import pytest

from shardlift.channel import ChannelReceiveError, PeerChannel
from shardlift.distributed_step import DistributedStepResult, run_distributed_step
from shardlift.fashion_mnist import IMAGE_COLUMNS, IMAGE_ROWS, FashionMNISTSplit
from shardlift.ledger import DataLedger
from shardlift.messages import (
    ControlKind,
    ControlMessage,
    step_cursor_sha256,
    step_sample_ids_sha256,
)
from shardlift.oracle import run_oracle_step
from shardlift.protocol import MessageType, SessionFence
from shardlift.step_faults import (
    StepFaultBarrier,
    StepFaultEmitter,
    StepFaultEvent,
    StepFaultRole,
)
from shardlift.tensor_runtime import (
    ChunkPayload,
    FashionMLP,
    TensorAdamWChunkState,
    TensorRegistry,
    configure_deterministic_torch,
    logical_run_state_root,
    model_state_root_from_chunks,
    optimizer_state_root,
)
from shardlift.transport import TransportClosedError, UnixFrameTransport
from shardlift.worker_loop import WorkerLoopError, WorkerLoopResult, run_worker_loop
from shardlift.worker_runtime import WorkerPhase, WorkerRuntime
from shardlift.workload import FashionMNISTWorkload

RUN_ID = "a" * 64
SESSION_ID = "b" * 32
MODEL_SEED = 37
RUN_SEED = 59
TIMEOUT = 10.0


@pytest.fixture(scope="module", autouse=True)
def deterministic_torch() -> None:
    configure_deterministic_torch(MODEL_SEED)


@pytest.fixture(scope="module")
def workload() -> FashionMNISTWorkload:
    feature_count = IMAGE_ROWS * IMAGE_COLUMNS
    pixels = bytes(
        (sample_id * 19 + feature * 11 + feature // 31) % 256
        for sample_id in range(96)
        for feature in range(feature_count)
    )
    labels = bytes((sample_id * 3 + 7) % 10 for sample_id in range(96))
    split = FashionMNISTSplit(
        name="train",
        count=96,
        rows=IMAGE_ROWS,
        columns=IMAGE_COLUMNS,
        pixels=pixels,
        labels=labels,
    )
    return FashionMNISTWorkload(
        split,
        tuple(range(96)),
        run_seed=RUN_SEED,
        model_seed=MODEL_SEED,
    )


def _ledger(workload: FashionMNISTWorkload) -> DataLedger:
    return DataLedger(
        workload.sample_ids,
        run_seed=workload.run_seed,
        dataset_sha256=workload.dataset_sha256,
        config_sha256=workload.config_sha256,
    )


@dataclass(frozen=True, slots=True)
class _InitialState:
    registry: TensorRegistry
    states: tuple[TensorAdamWChunkState, ...]
    chunks: tuple[ChunkPayload, ...]
    logical_root: str


def _initial_state(workload: FashionMNISTWorkload, ledger: DataLedger) -> _InitialState:
    model = FashionMLP(seed=workload.model_seed)
    registry = TensorRegistry.from_model(model, model_spec=workload.model_spec)
    states = registry.initialize_owned_state(model, world_size=1, rank=0)
    chunks = tuple(ChunkPayload(state.chunk_id, state.parameter) for state in states)
    model_root = model_state_root_from_chunks(chunks, registry)
    optimizer_root = optimizer_state_root(states, registry, workload.adamw)
    cursor = ledger.initial_cursor()
    logical_root = logical_run_state_root(
        run_id=RUN_ID,
        config_sha256=workload.config_sha256,
        dataset_sha256=workload.dataset_sha256,
        model_schema_sha256=registry.model_schema_sha256,
        global_step=0,
        next_cursor_sha256=step_cursor_sha256(epoch=cursor.epoch, batch=cursor.batch),
        model_root=model_root,
        optimizer_root=optimizer_root,
    )
    return _InitialState(registry, states, chunks, logical_root)


def _runtime(
    workload: FashionMNISTWorkload,
    ledger: DataLedger,
    initial: _InitialState,
) -> WorkerRuntime:
    return WorkerRuntime(
        rank=0,
        world_size=1,
        run_id=RUN_ID,
        ledger=ledger,
        model_seed=workload.model_seed,
        hyperparameters=workload.adamw,
    )


@dataclass(frozen=True, slots=True)
class _ChannelPair:
    coordinator: PeerChannel
    worker: PeerChannel

    def close(self) -> None:
        self.coordinator.close()
        self.worker.close()


@dataclass(frozen=True, slots=True)
class _EmptyRegistry:
    model_schema_sha256: str = "c" * 64
    chunks: tuple[()] = ()


class _DerivedStepFaultEmitter(StepFaultEmitter):
    pass


class _HookRuntime:
    """Minimal structural runtime for deterministic fault-path scheduling tests."""

    def __init__(self, ledger: DataLedger) -> None:
        self.rank = 0
        self.world_size = 1
        self.registry = _EmptyRegistry()
        self.committed_step = 0
        self.committed_cursor = ledger.initial_cursor()
        self.committed_model_root = "d" * 64
        self.committed_owner_state_root = "e" * 64
        self.committed_state_root: str | None = None
        self.phase = WorkerPhase.IDLE

    def prepare_step(self, plan: ControlMessage, _provider: object) -> ControlMessage:
        self.phase = WorkerPhase.READY
        return ControlMessage(
            ControlKind.GRADIENT_READY,
            {
                "model_root": self.committed_model_root,
                "sample_ids_sha256": plan.body["sample_ids_sha256"],
                "slot_indices": plan.body["slot_indices"],
            },
        )

    def produce_step_ready(self) -> ControlMessage:
        return ControlMessage(
            ControlKind.STEP_READY,
            {
                "model_root": "1" * 64,
                "owner_state_root": "2" * 64,
            },
        )

    def commit(self, message: ControlMessage) -> ControlMessage:
        state_root = cast(str, message.body["state_root"])
        self.committed_step = 1
        self.committed_state_root = state_root
        self.phase = WorkerPhase.IDLE
        return ControlMessage(
            ControlKind.STEP_COMMIT_ACK,
            {"state_root": state_root},
        )

    def abort(self) -> None:
        self.phase = WorkerPhase.IDLE


def _channel_pair() -> _ChannelPair:
    coordinator_socket, worker_socket = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    pid = os.getpid()
    uid = os.getuid()
    gid = os.getgid()
    fence = SessionFence(
        run_id=RUN_ID,
        session_id=SESSION_ID,
        membership_epoch=0,
        world_size=1,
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
        if coordinator_transport is not None:
            coordinator_transport.close()
        else:
            coordinator_socket.close()
        worker_socket.close()
        raise
    return _ChannelPair(
        PeerChannel(
            coordinator_transport,
            run_id=RUN_ID,
            session_id=SESSION_ID,
            membership_epoch=0,
            world_size=1,
            rank=0,
        ),
        PeerChannel(
            worker_transport,
            run_id=RUN_ID,
            session_id=SESSION_ID,
            membership_epoch=0,
            world_size=1,
            rank=0,
        ),
    )


def _welcome(
    runtime: WorkerRuntime,
    *,
    state_root: str,
    model_schema_sha256: str | None = None,
) -> ControlMessage:
    return ControlMessage(
        ControlKind.WELCOME,
        {
            "model_schema_sha256": (
                runtime.registry.model_schema_sha256
                if model_schema_sha256 is None
                else model_schema_sha256
            ),
            "rank": runtime.rank,
            "state_root": state_root,
            "world_size": runtime.world_size,
        },
    )


def _handshake(
    pair: _ChannelPair,
    runtime: WorkerRuntime,
    *,
    state_root: str,
) -> ControlMessage:
    hello = pair.coordinator.recv_control(
        MessageType.HELLO,
        step=runtime.committed_step,
        timeout_seconds=TIMEOUT,
    )
    pair.coordinator.send_control(
        MessageType.WELCOME,
        _welcome(runtime, state_root=state_root),
        step=runtime.committed_step,
        timeout_seconds=TIMEOUT,
    )
    return hello


def _step_plan(runtime: WorkerRuntime, ledger: DataLedger) -> ControlMessage:
    plan = ledger.plan(runtime.committed_cursor, world_size=runtime.world_size)
    return ControlMessage(
        ControlKind.STEP_PLAN,
        {
            "cursor": {"batch": plan.cursor.batch, "epoch": plan.cursor.epoch},
            "cursor_sha256": step_cursor_sha256(
                epoch=plan.cursor.epoch,
                batch=plan.cursor.batch,
            ),
            "ledger_sha256": ledger.ledger_sha256,
            "model_root": runtime.committed_model_root,
            "next_cursor": {
                "batch": plan.next_cursor.batch,
                "epoch": plan.next_cursor.epoch,
            },
            "next_cursor_sha256": step_cursor_sha256(
                epoch=plan.next_cursor.epoch,
                batch=plan.next_cursor.batch,
            ),
            "sample_ids": list(plan.sample_ids),
            "sample_ids_sha256": step_sample_ids_sha256(plan.sample_ids),
            "slot_indices": list(plan.placements[runtime.rank].slot_indices),
        },
    )


def _start_worker(
    executor: ThreadPoolExecutor,
    pair: _ChannelPair,
    runtime: WorkerRuntime,
    workload: FashionMNISTWorkload,
    *,
    max_steps: int,
) -> Future[WorkerLoopResult]:
    return executor.submit(
        run_worker_loop,
        pair.worker,
        runtime,
        workload,
        max_steps=max_steps,
        timeout_seconds=TIMEOUT,
    )


def test_real_world_one_loop_matches_distributed_coordinator_and_oracle(
    workload: FashionMNISTWorkload,
) -> None:
    ledger = _ledger(workload)
    initial = _initial_state(workload, ledger)
    runtime = _runtime(workload, ledger, initial)
    plan = ledger.plan(ledger.initial_cursor(), world_size=1)
    oracle = run_oracle_step(workload, plan)
    pair = _channel_pair()
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="worker-loop-test")
    future = _start_worker(executor, pair, runtime, workload, max_steps=1)
    distributed: DistributedStepResult | None = None
    worker_result: WorkerLoopResult | None = None
    try:
        hello = _handshake(pair, runtime, state_root=initial.logical_root)
        assert hello.body == {
            "model_schema_sha256": runtime.registry.model_schema_sha256,
            "pid": os.getpid(),
            "uid": os.getuid(),
        }
        distributed = run_distributed_step(
            (pair.coordinator,),
            world_size=1,
            ledger=ledger,
            cursor=ledger.initial_cursor(),
            run_id=RUN_ID,
            config_sha256=workload.config_sha256,
            dataset_sha256=workload.dataset_sha256,
            registry=initial.registry,
            hyperparameters=workload.adamw,
            committed_states=initial.states,
            committed_model_chunks=initial.chunks,
            global_step=0,
            timeout_seconds=TIMEOUT,
        )
        shutdown = ControlMessage(ControlKind.SHUTDOWN, {"reason": "test complete"})
        pair.coordinator.send_control(
            MessageType.SHUTDOWN,
            shutdown,
            step=distributed.global_step,
            timeout_seconds=TIMEOUT,
        )
        echoed = pair.coordinator.recv_control(
            MessageType.SHUTDOWN,
            step=distributed.global_step,
            timeout_seconds=TIMEOUT,
        )
        assert echoed == shutdown
        worker_result = future.result(timeout=TIMEOUT)
    finally:
        pair.coordinator.close()
        if not future.done():
            pair.worker.close()
        executor.shutdown(wait=True, cancel_futures=True)

    assert distributed is not None
    assert worker_result is not None
    assert distributed.states == oracle.states
    assert distributed.model_chunks == oracle.model_chunks
    assert distributed.model_root == oracle.model_root
    assert distributed.optimizer_root == oracle.optimizer_root
    assert distributed.training_root == oracle.training_root
    assert worker_result.global_state_root == distributed.logical_root
    assert worker_result.model_root == distributed.model_root
    assert worker_result.committed_cursor == distributed.next_cursor
    assert worker_result.committed_step == distributed.global_step == 1
    assert worker_result.completed_steps == 1
    assert worker_result.shutdown_reason == "test complete"
    assert worker_result.sent_frame_bytes > 0
    assert worker_result.received_frame_bytes > 0
    assert pair.worker.closed
    counts = worker_result.counts
    assert counts.hello_sent == counts.welcome_received == 1
    assert counts.restore_begins == counts.restore_chunks == counts.restore_acks_sent == 0
    assert counts.step_plans == counts.gradient_ready_sent == 1
    assert counts.gradient_pulls == counts.gradient_chunks_sent == 28 * 12
    assert counts.gradient_relays_received == 28 * 12
    assert counts.owner_update_tensors_sent == 28 * 3
    assert counts.install_chunks == counts.install_acks_sent == 28
    assert counts.step_ready_sent == counts.step_commits == counts.step_commit_acks_sent == 1
    assert counts.shutdown_received == counts.shutdown_acks_sent == 1
    assert runtime.phase is WorkerPhase.IDLE


def test_step_fault_events_bracket_local_commit_before_ack(
    workload: FashionMNISTWorkload,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ledger = _ledger(workload)
    initial = _initial_state(workload, ledger)
    runtime = _runtime(workload, ledger, initial)
    pair = _channel_pair()
    ack_count = 0
    original_send_control = PeerChannel.send_control

    def tracked_send_control(
        channel: PeerChannel,
        message_type: MessageType,
        message: ControlMessage,
        *,
        step: int,
        timeout_seconds: float | None = None,
    ) -> None:
        nonlocal ack_count
        if channel is pair.worker and message_type is MessageType.STEP_COMMIT_ACK:
            ack_count += 1
        original_send_control(
            channel,
            message_type,
            message,
            step=step,
            timeout_seconds=timeout_seconds,
        )

    monkeypatch.setattr(PeerChannel, "send_control", tracked_send_control)
    observed: list[tuple[StepFaultEvent, int, str | None, WorkerPhase, int]] = []

    def observe(event: StepFaultEvent) -> None:
        observed.append(
            (
                event,
                runtime.committed_step,
                runtime.committed_state_root,
                runtime.phase,
                ack_count,
            )
        )

    emitter = StepFaultEmitter(
        run_id=RUN_ID,
        session_id=SESSION_ID,
        membership_epoch=0,
        world_size=1,
        role=StepFaultRole.WORKER,
        rank=0,
        callback=observe,
    )
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="worker-fault-test")
    future = executor.submit(
        run_worker_loop,
        pair.worker,
        runtime,
        workload,
        max_steps=1,
        timeout_seconds=TIMEOUT,
        step_fault_emitter=emitter,
    )
    distributed: DistributedStepResult | None = None
    result: WorkerLoopResult | None = None
    try:
        _handshake(pair, runtime, state_root=initial.logical_root)
        distributed = run_distributed_step(
            (pair.coordinator,),
            world_size=1,
            ledger=ledger,
            cursor=ledger.initial_cursor(),
            run_id=RUN_ID,
            config_sha256=workload.config_sha256,
            dataset_sha256=workload.dataset_sha256,
            registry=initial.registry,
            hyperparameters=workload.adamw,
            committed_states=initial.states,
            committed_model_chunks=initial.chunks,
            global_step=0,
            timeout_seconds=TIMEOUT,
        )
        shutdown = ControlMessage(ControlKind.SHUTDOWN, {"reason": "fault hooks complete"})
        pair.coordinator.send_control(
            MessageType.SHUTDOWN,
            shutdown,
            step=distributed.global_step,
            timeout_seconds=TIMEOUT,
        )
        assert (
            pair.coordinator.recv_control(
                MessageType.SHUTDOWN,
                step=distributed.global_step,
                timeout_seconds=TIMEOUT,
            )
            == shutdown
        )
        result = future.result(timeout=TIMEOUT)
    finally:
        pair.coordinator.close()
        if not future.done():
            pair.worker.close()
        executor.shutdown(wait=True, cancel_futures=True)

    assert distributed is not None
    assert result is not None
    assert len(observed) == 2
    before, after = observed
    assert before[0].barrier is StepFaultBarrier.WORKER_BEFORE_LOCAL_COMMIT
    assert before[0].prior_step == before[0].committed_step == 0
    assert before[0].target_step == 1
    assert before[0].target_state_root == distributed.logical_root
    assert before[1:] == (0, None, WorkerPhase.READY, 0)
    assert after[0].barrier is StepFaultBarrier.WORKER_AFTER_LOCAL_COMMIT_BEFORE_ACK
    assert after[0].prior_step == 0
    assert after[0].target_step == after[0].committed_step == 1
    assert after[0].target_state_root == distributed.logical_root
    assert after[1:] == (1, distributed.logical_root, WorkerPhase.IDLE, 0)
    assert ack_count == 1
    assert result.counts.step_ready_sent == 1
    assert result.counts.step_commits == 1
    assert result.counts.step_commit_acks_sent == 1


@pytest.mark.parametrize(
    ("failing_barrier", "failure_type"),
    [
        (StepFaultBarrier.WORKER_BEFORE_LOCAL_COMMIT, RuntimeError),
        (StepFaultBarrier.WORKER_AFTER_LOCAL_COMMIT_BEFORE_ACK, RuntimeError),
        (StepFaultBarrier.WORKER_BEFORE_LOCAL_COMMIT, KeyboardInterrupt),
        (StepFaultBarrier.WORKER_AFTER_LOCAL_COMMIT_BEFORE_ACK, SystemExit),
    ],
)
def test_blocked_fault_callback_failure_prevents_ack_aborts_and_closes(
    workload: FashionMNISTWorkload,
    monkeypatch: pytest.MonkeyPatch,
    failing_barrier: StepFaultBarrier,
    failure_type: type[BaseException],
) -> None:
    ledger = _ledger(workload)
    runtime = _HookRuntime(ledger)
    worker_runtime = cast(WorkerRuntime, runtime)
    pair = _channel_pair()
    ack_count = 0
    original_send_control = PeerChannel.send_control

    def tracked_send_control(
        channel: PeerChannel,
        message_type: MessageType,
        message: ControlMessage,
        *,
        step: int,
        timeout_seconds: float | None = None,
    ) -> None:
        nonlocal ack_count
        if channel is pair.worker and message_type is MessageType.STEP_COMMIT_ACK:
            ack_count += 1
        original_send_control(
            channel,
            message_type,
            message,
            step=step,
            timeout_seconds=timeout_seconds,
        )

    monkeypatch.setattr(PeerChannel, "send_control", tracked_send_control)
    entered = Event()
    release = Event()
    observed: list[StepFaultEvent] = []

    def block_then_fail(event: StepFaultEvent) -> None:
        observed.append(event)
        if event.barrier is not failing_barrier:
            return
        entered.set()
        if not release.wait(timeout=TIMEOUT):
            raise AssertionError("test did not release the fault callback")
        raise failure_type("injected step fault callback failure")

    emitter = StepFaultEmitter(
        run_id=RUN_ID,
        session_id=SESSION_ID,
        membership_epoch=0,
        world_size=1,
        role=StepFaultRole.WORKER,
        rank=0,
        callback=block_then_fail,
    )
    executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="worker-fault-test")
    worker_future = executor.submit(
        run_worker_loop,
        pair.worker,
        worker_runtime,
        workload,
        max_steps=1,
        timeout_seconds=TIMEOUT,
        step_fault_emitter=emitter,
    )
    worker_closed_before_cleanup = False
    try:
        _handshake(pair, worker_runtime, state_root="3" * 64)
        plan = _step_plan(worker_runtime, ledger)

        def coordinate_step() -> None:
            pair.coordinator.send_control(
                MessageType.STEP_PLAN,
                plan,
                step=1,
                timeout_seconds=TIMEOUT,
            )
            pair.coordinator.recv_control(
                MessageType.GRADIENT_READY,
                step=1,
                timeout_seconds=TIMEOUT,
            )
            ready = pair.coordinator.recv_control(
                MessageType.STEP_READY,
                step=1,
                timeout_seconds=TIMEOUT,
            )
            pair.coordinator.send_control(
                MessageType.STEP_COMMIT,
                ControlMessage(
                    ControlKind.STEP_COMMIT,
                    {
                        "model_root": ready.body["model_root"],
                        "next_cursor_sha256": plan.body["next_cursor_sha256"],
                        "optimizer_root": "4" * 64,
                        "state_root": "5" * 64,
                    },
                ),
                step=1,
                timeout_seconds=TIMEOUT,
            )
            pair.coordinator.recv_control(
                MessageType.STEP_COMMIT_ACK,
                step=1,
                timeout_seconds=TIMEOUT,
            )

        coordinator_future = executor.submit(coordinate_step)
        assert entered.wait(timeout=TIMEOUT)
        expected_step = (
            1 if failing_barrier is StepFaultBarrier.WORKER_AFTER_LOCAL_COMMIT_BEFORE_ACK else 0
        )
        expected_state_root = observed[-1].target_state_root if expected_step == 1 else None
        assert runtime.committed_step == expected_step
        assert runtime.committed_state_root == expected_state_root
        assert observed[-1].barrier is failing_barrier
        assert ack_count == 0
        assert not coordinator_future.done()
        release.set()
        if issubclass(failure_type, Exception):
            with pytest.raises(WorkerLoopError, match="pending step was aborted") as failure:
                worker_future.result(timeout=TIMEOUT)
            assert isinstance(failure.value.__cause__, failure_type)
        else:
            with pytest.raises(failure_type, match="injected step fault"):
                worker_future.result(timeout=TIMEOUT)
        coordinator_error = (
            ChannelReceiveError if issubclass(failure_type, Exception) else TransportClosedError
        )
        with pytest.raises(coordinator_error):
            coordinator_future.result(timeout=TIMEOUT)
        worker_closed_before_cleanup = pair.worker.closed
    finally:
        release.set()
        pair.close()
        executor.shutdown(wait=True, cancel_futures=True)

    assert worker_closed_before_cleanup
    assert ack_count == 0
    assert runtime.phase is WorkerPhase.IDLE
    assert runtime.committed_step == expected_step
    assert runtime.committed_state_root == expected_state_root


def test_non_exact_step_fault_emitter_fails_closed_before_handshake(
    workload: FashionMNISTWorkload,
) -> None:
    ledger = _ledger(workload)
    initial = _initial_state(workload, ledger)
    runtime = _runtime(workload, ledger, initial)
    pair = _channel_pair()
    emitter = _DerivedStepFaultEmitter(
        run_id=RUN_ID,
        session_id=SESSION_ID,
        membership_epoch=0,
        world_size=1,
        role=StepFaultRole.WORKER,
        rank=0,
    )
    try:
        with pytest.raises(WorkerLoopError, match="exact StepFaultEmitter"):
            run_worker_loop(
                pair.worker,
                runtime,
                workload,
                max_steps=0,
                timeout_seconds=TIMEOUT,
                step_fault_emitter=emitter,
            )
        error = pair.coordinator.recv_control(
            MessageType.ERROR,
            step=0,
            timeout_seconds=TIMEOUT,
        )
        assert error.body["code"] == "worker_loop_failure"
        assert "exact StepFaultEmitter" in str(error.body["message"])
    finally:
        pair.close()

    assert runtime.phase is WorkerPhase.IDLE
    assert runtime.committed_step == 0
    assert pair.worker.closed


def test_mismatched_welcome_sends_bounded_error_aborts_and_closes(
    workload: FashionMNISTWorkload,
) -> None:
    ledger = _ledger(workload)
    initial = _initial_state(workload, ledger)
    runtime = _runtime(workload, ledger, initial)
    pair = _channel_pair()
    executor = ThreadPoolExecutor(max_workers=1)
    future = _start_worker(executor, pair, runtime, workload, max_steps=1)
    try:
        pair.coordinator.recv_control(MessageType.HELLO, step=0, timeout_seconds=TIMEOUT)
        pair.coordinator.send_control(
            MessageType.WELCOME,
            _welcome(
                runtime,
                state_root=initial.logical_root,
                model_schema_sha256="f" * 64,
            ),
            step=0,
            timeout_seconds=TIMEOUT,
        )
        error = pair.coordinator.recv_control(
            MessageType.ERROR,
            step=0,
            timeout_seconds=TIMEOUT,
        )
        assert error.body["code"] == "worker_loop_failure"
        assert "WELCOME" in str(error.body["message"])
        with pytest.raises(WorkerLoopError, match="WELCOME"):
            future.result(timeout=TIMEOUT)
    finally:
        pair.close()
        executor.shutdown(wait=True, cancel_futures=True)
    assert pair.worker.closed
    assert runtime.phase is WorkerPhase.IDLE
    assert runtime.committed_step == 0
    assert runtime.committed_state_root is None


def test_peer_eof_after_prepare_rolls_back_pending_step_and_closes(
    workload: FashionMNISTWorkload,
) -> None:
    ledger = _ledger(workload)
    initial = _initial_state(workload, ledger)
    runtime = _runtime(workload, ledger, initial)
    committed = (
        runtime.committed_cursor,
        runtime.committed_model_root,
        runtime.committed_state_root,
        runtime.owned_states,
    )
    pair = _channel_pair()
    executor = ThreadPoolExecutor(max_workers=1)
    future = _start_worker(executor, pair, runtime, workload, max_steps=1)
    try:
        _handshake(pair, runtime, state_root=initial.logical_root)
        pair.coordinator.send_control(
            MessageType.STEP_PLAN,
            _step_plan(runtime, ledger),
            step=1,
            timeout_seconds=TIMEOUT,
        )
        pair.coordinator.recv_control(
            MessageType.GRADIENT_READY,
            step=1,
            timeout_seconds=TIMEOUT,
        )
        pair.coordinator.close()
        with pytest.raises(WorkerLoopError, match="pending step was aborted"):
            future.result(timeout=TIMEOUT)
    finally:
        pair.close()
        executor.shutdown(wait=True, cancel_futures=True)

    assert pair.worker.closed
    assert runtime.phase is WorkerPhase.IDLE
    assert runtime.committed_step == 0
    assert committed == (
        runtime.committed_cursor,
        runtime.committed_model_root,
        runtime.committed_state_root,
        runtime.owned_states,
    )


@pytest.mark.parametrize(
    ("max_steps", "timeout_seconds", "message"),
    [
        (-1, TIMEOUT, "max_steps"),
        (0, 0.0, "timeout_seconds"),
        (0, float("nan"), "timeout_seconds"),
        (0, True, "timeout_seconds"),
        (0, "bad", "timeout_seconds"),
    ],
)
def test_invalid_loop_bounds_send_error_and_close(
    workload: FashionMNISTWorkload,
    max_steps: int,
    timeout_seconds: object,
    message: str,
) -> None:
    ledger = _ledger(workload)
    initial = _initial_state(workload, ledger)
    runtime = _runtime(workload, ledger, initial)
    pair = _channel_pair()
    try:
        with pytest.raises(WorkerLoopError, match=message):
            run_worker_loop(
                pair.worker,
                runtime,
                workload,
                max_steps=max_steps,
                timeout_seconds=cast(float, timeout_seconds),
            )
        error = pair.coordinator.recv_control(
            MessageType.ERROR,
            step=0,
            timeout_seconds=TIMEOUT,
        )
        assert error.body["code"] == "worker_loop_failure"
    finally:
        pair.close()
    assert runtime.phase is WorkerPhase.IDLE
    assert pair.worker.closed


def test_error_send_failure_is_best_effort_and_original_error_survives(
    workload: FashionMNISTWorkload,
) -> None:
    ledger = _ledger(workload)
    initial = _initial_state(workload, ledger)
    runtime = _runtime(workload, ledger, initial)
    pair = _channel_pair()
    pair.coordinator.close()

    with pytest.raises(WorkerLoopError, match="max_steps"):
        run_worker_loop(
            pair.worker,
            runtime,
            workload,
            max_steps=-1,
            timeout_seconds=TIMEOUT,
        )

    assert pair.worker.closed
    assert runtime.phase is WorkerPhase.IDLE


def test_non_peer_channel_is_rejected_before_session_use(
    workload: FashionMNISTWorkload,
) -> None:
    ledger = _ledger(workload)
    initial = _initial_state(workload, ledger)
    runtime = _runtime(workload, ledger, initial)

    with pytest.raises(WorkerLoopError, match="PeerChannel"):
        run_worker_loop(
            cast(PeerChannel, object()),
            runtime,
            workload,
            max_steps=0,
            timeout_seconds=TIMEOUT,
        )


def test_zero_step_session_handshakes_and_gracefully_shuts_down(
    workload: FashionMNISTWorkload,
) -> None:
    ledger = _ledger(workload)
    initial = _initial_state(workload, ledger)
    runtime = _runtime(workload, ledger, initial)
    pair = _channel_pair()
    executor = ThreadPoolExecutor(max_workers=1)
    future = _start_worker(executor, pair, runtime, workload, max_steps=0)
    try:
        _handshake(pair, runtime, state_root=initial.logical_root)
        shutdown = ControlMessage(ControlKind.SHUTDOWN, {"reason": "zero steps"})
        pair.coordinator.send_control(
            MessageType.SHUTDOWN,
            shutdown,
            step=0,
            timeout_seconds=TIMEOUT,
        )
        assert (
            pair.coordinator.recv_control(
                MessageType.SHUTDOWN,
                step=0,
                timeout_seconds=TIMEOUT,
            )
            == shutdown
        )
        result = future.result(timeout=TIMEOUT)
    finally:
        pair.close()
        executor.shutdown(wait=True, cancel_futures=True)
    assert result.completed_steps == 0
    assert result.committed_step == 0
    assert result.global_state_root == initial.logical_root
