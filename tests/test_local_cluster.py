from __future__ import annotations

import hashlib
import os
import signal
from collections.abc import Sequence
from copy import copy
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import pytest
from helpers.checkpoint_fixture import make_candidate, make_latest

import shardlift.local_cluster as local_cluster_module
from shardlift.canonical import JSONValue
from shardlift.checkpoint_authority import (
    CheckpointExpectations,
    VerifiedCheckpointHead,
    finalize_recovery,
    select_authority,
)
from shardlift.distributed_step import (
    ChannelByteDelta,
    DistributedCommitUncertainError,
    DistributedStepResult,
    StepEventCounts,
)
from shardlift.fashion_mnist import IMAGE_COLUMNS, IMAGE_ROWS, FashionMNISTSplit
from shardlift.ledger import DataLedger, LedgerCursor
from shardlift.local_cluster import (
    LocalClusterCleanupEvidence,
    LocalClusterCommitUncertainError,
    LocalClusterPostcommitError,
    LocalClusterPrecommitError,
    LocalClusterProtocolError,
    LocalClusterValidationError,
    LocalProcessCluster,
    LocalStepCoordinator,
)
from shardlift.messages import (
    ControlKind,
    ControlMessage,
    TensorChunkMessage,
    TensorRole,
    encode_control_message,
    step_cursor_sha256,
)
from shardlift.placement import balanced_ownership
from shardlift.processes import MAX_TERMINATE_GRACE_SECONDS, WorkerStatus
from shardlift.protocol import Envelope, MessageType, SessionFence
from shardlift.tensor_runtime import (
    MAX_STEP,
    FashionMLP,
    TensorAdamWChunkState,
    TensorRegistry,
    owner_state_root,
)
from shardlift.transport import PeerCredentials
from shardlift.worker_session import WorkerSessionConfig
from shardlift.workload import FashionMNISTWorkload

RUN_ID = "a" * 64
SESSION_ID = "b" * 32
WORLD_SIZE = 3
TIMEOUT = 2.0
RUNTIME_DIRECTORY = Path("/tmp/shardlift-local-cluster-tests")


@pytest.fixture(scope="module")
def workload() -> FashionMNISTWorkload:
    count = 96
    split = FashionMNISTSplit(
        name="train",
        count=count,
        rows=IMAGE_ROWS,
        columns=IMAGE_COLUMNS,
        pixels=bytes(count * IMAGE_ROWS * IMAGE_COLUMNS),
        labels=bytes(sample_id % 10 for sample_id in range(count)),
    )
    return FashionMNISTWorkload(
        split,
        tuple(range(count)),
        run_seed=17,
        model_seed=23,
    )


def _expectations(workload: FashionMNISTWorkload) -> CheckpointExpectations:
    return CheckpointExpectations(
        run_id=RUN_ID,
        config_sha256=workload.config_sha256,
        dataset_sha256=workload.dataset_sha256,
        ledger=DataLedger(
            workload.sample_ids,
            run_seed=workload.run_seed,
            dataset_sha256=workload.dataset_sha256,
            config_sha256=workload.config_sha256,
        ),
        model_spec=workload.model_spec,
        optimizer=workload.adamw,
    )


def _recovery_head(
    workload: FashionMNISTWorkload,
    *,
    world_size: int = WORLD_SIZE,
    cursor: LedgerCursor | None = None,
) -> VerifiedCheckpointHead:
    expectations = _expectations(workload)
    selected_cursor = LedgerCursor(1, 0) if cursor is None else cursor
    candidate = make_candidate(
        expectations,
        generation=0,
        cursor=selected_cursor,
        target_world_size=world_size,
        parameter_value=0.25,
        first_moment_value=0.125,
        second_moment_value=0.5,
        chunk_value_stride=0.001,
    )
    authority = select_authority((candidate,), expectations, None)
    recovered = finalize_recovery(authority, make_latest(candidate))
    assert type(recovered) is VerifiedCheckpointHead
    return recovered


def _two_generation_recovery_head(
    workload: FashionMNISTWorkload,
) -> VerifiedCheckpointHead:
    expectations = _expectations(workload)
    genesis = make_candidate(
        expectations,
        generation=0,
        cursor=LedgerCursor(1, 0),
        target_world_size=4,
        parameter_value=0.25,
        first_moment_value=0.125,
        second_moment_value=0.5,
        chunk_value_stride=0.001,
    )
    resharded = make_candidate(
        expectations,
        generation=1,
        cursor=genesis.manifest.data_cursor.cursor,
        target_world_size=WORLD_SIZE,
        parameter_value=0.25,
        first_moment_value=0.125,
        second_moment_value=0.5,
        chunk_value_stride=0.001,
        parent=genesis,
    )
    authority = select_authority((genesis, resharded), expectations, None)
    recovered = finalize_recovery(authority, make_latest(resharded))
    assert type(recovered) is VerifiedCheckpointHead
    return recovered


def _status(rank: int, *, running: bool, returncode: int | None) -> WorkerStatus:
    stderr = b"" if running else f"rank {rank} evidence\n".encode()
    return WorkerStatus(
        rank=rank,
        argv=("/worker", str(rank)),
        pid=4100 + rank,
        running=running,
        returncode=returncode,
        stderr=stderr,
        stderr_bytes_seen=len(stderr),
        stderr_truncated=False,
        stderr_complete=not running,
        stderr_drain_error=None,
    )


class _FakeProcessSet:
    def __init__(self, environment: _FakeEnvironment) -> None:
        self.environment = environment
        self._statuses: dict[int, WorkerStatus] = {}
        self._closed = False

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def statuses(self) -> tuple[WorkerStatus, ...]:
        return tuple(self._statuses[rank] for rank in sorted(self._statuses))

    def launch(self, rank: int, argv: Sequence[str]) -> WorkerStatus:
        self.environment.events.append(f"launch:{rank}")
        assert tuple(argv) == ("/worker", str(rank))
        status = _status(rank, running=True, returncode=None)
        self._statuses[rank] = status
        return status

    def wait(self, rank: int, *, timeout_seconds: float) -> WorkerStatus:
        assert timeout_seconds == TIMEOUT
        self.environment.events.append(f"wait:{rank}")
        status = _status(rank, running=False, returncode=0)
        self._statuses[rank] = status
        return status

    def close(self) -> tuple[WorkerStatus, ...]:
        self.environment.events.append("processes:close")
        for rank, status in tuple(self._statuses.items()):
            if status.running:
                self._statuses[rank] = _status(
                    rank,
                    running=False,
                    returncode=-signal.SIGKILL,
                )
        self._closed = True
        return self.statuses


class _FakeTransport:
    def __init__(self, rank: int) -> None:
        self.rank = rank
        self.peer = PeerCredentials(4100 + rank, os.geteuid(), os.getegid())
        self.closed = False

    def close(self) -> None:
        self.closed = True


class _FakeChannel:
    def __init__(self, environment: _FakeEnvironment, transport: _FakeTransport, rank: int) -> None:
        self.environment = environment
        self.rank = rank
        self._transport = transport
        self._closed = False
        self._sent = 100 + rank
        self._received = 200 + rank
        self._first_received_envelope: Envelope | None = None

    @property
    def peer(self) -> PeerCredentials:
        return self._transport.peer

    @property
    def sent_frame_bytes(self) -> int:
        return self._sent

    @property
    def received_frame_bytes(self) -> int:
        return self._received

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def first_received_envelope(self) -> Envelope | None:
        return self._first_received_envelope

    def send_control(
        self,
        message_type: MessageType,
        message: ControlMessage,
        *,
        step: int,
        timeout_seconds: float | None = None,
    ) -> None:
        assert timeout_seconds == TIMEOUT
        self._sent += 11
        self.environment.sent_controls.append((self.rank, message_type, step, message))
        self.environment.events.append(f"send:{self.rank}:{message_type.name}")

    def send_tensor(
        self,
        message_type: MessageType,
        message: TensorChunkMessage,
        *,
        step: int,
        timeout_seconds: float | None = None,
    ) -> None:
        assert timeout_seconds == TIMEOUT
        if self.environment.tensor_send_failure == (
            self.rank,
            message.role,
            message.chunk_ordinal,
        ):
            self.environment.events.append(
                f"tensor-fail:{self.rank}:{message.role.value}:{message.chunk_ordinal}"
            )
            raise OSError("injected restore tensor send failure")
        self._sent += 17
        self.environment.sent_tensors.append((self.rank, message_type, step, message))
        self.environment.events.append(
            f"tensor:{self.rank}:{message_type.name}:{message.role.value}:{message.chunk_ordinal}"
        )

    def recv_control(
        self,
        message_type: MessageType,
        *,
        step: int,
        timeout_seconds: float | None = None,
    ) -> ControlMessage:
        assert timeout_seconds == TIMEOUT
        self._received += 13
        self.environment.events.append(f"recv:{self.rank}:{message_type.name}")
        if message_type is MessageType.HELLO:
            if self._first_received_envelope is None:
                self._first_received_envelope = Envelope(
                    run_id=RUN_ID,
                    session_id=SESSION_ID,
                    membership_epoch=7,
                    worker_id=f"worker-{self.rank:03d}",
                    rank=self.rank,
                    world_size=WORLD_SIZE,
                    step=0,
                )
            pid = 4100 + self.rank
            if self.environment.bad_hello_rank == self.rank:
                pid += 99
            return ControlMessage(
                ControlKind.HELLO,
                {
                    "model_schema_sha256": self.environment.model_schema_sha256,
                    "pid": pid,
                    "uid": os.geteuid(),
                },
            )
        if message_type is MessageType.SHUTDOWN:
            reason = "one distributed step committed"
            if self.environment.bad_shutdown_rank == self.rank:
                reason = "wrong shutdown"
            return ControlMessage(ControlKind.SHUTDOWN, {"reason": reason})
        if message_type is MessageType.RESTORE_ACK:
            begins = [
                message
                for rank, kind, _, message in self.environment.sent_controls
                if rank == self.rank and kind is MessageType.RESTORE_BEGIN
            ]
            assert len(begins) == 1
            begin = begins[0].body
            acknowledgement: dict[str, JSONValue] = {
                "global_step": cast(int, begin["global_step"]),
                "logical_root": cast(str, begin["logical_root"]),
                "model_root": cast(str, begin["model_root"]),
                "owner_root": cast(str, begin["owner_root"]),
                "source_commit_sha256": cast(str, begin["source_commit_sha256"]),
                "source_generation": cast(int, begin["source_generation"]),
                "source_manifest_sha256": cast(str, begin["source_manifest_sha256"]),
            }
            if self.environment.bad_restore_ack_rank == self.rank:
                field = self.environment.bad_restore_ack_field or "logical_root"
                value = acknowledgement[field]
                acknowledgement[field] = (
                    value + 1
                    if type(value) is int
                    else ("0" * 64 if value != "0" * 64 else "1" * 64)
                )
            return ControlMessage(
                ControlKind.RESTORE_ACK,
                acknowledgement,
            )
        raise AssertionError(f"unexpected receive {message_type.name} at step {step}")

    def close(self) -> None:
        if not self._closed:
            self.environment.events.append(f"channel:close:{self.rank}")
            self._closed = True
            self._transport.close()


class _FakeListener:
    def __init__(self, environment: _FakeEnvironment, path: Path) -> None:
        self.environment = environment
        self.socket_path = path
        self.closed = False
        self.path_cleanup_complete = False

    @property
    def cleanup_complete(self) -> bool:
        return self.closed and self.path_cleanup_complete

    def accept(
        self,
        *,
        expected_peer_pid: int,
        expected_peer_uid: int,
        expected_peer_gid: int | None = None,
        expected_sequence: int = 0,
        fence: SessionFence | None = None,
        timeout_seconds: float | None = None,
        **kwargs: object,
    ) -> _FakeTransport:
        del kwargs
        rank = expected_peer_pid - 4100
        assert expected_peer_uid == os.geteuid()
        assert expected_peer_gid == os.getegid()
        assert expected_sequence == 0
        assert fence is not None and fence.session_id == SESSION_ID
        assert timeout_seconds == TIMEOUT
        self.environment.events.append(f"accept:{rank}")
        return _FakeTransport(rank)

    def close(self) -> None:
        if not self.closed:
            self.environment.events.append("listener:close")
            self.closed = True
            self.path_cleanup_complete = True


class _FakeEnvironment:
    def __init__(self) -> None:
        self.events: list[str] = []
        self.configs: list[WorkerSessionConfig] = []
        self.sent_controls: list[tuple[int, MessageType, int, ControlMessage]] = []
        self.sent_tensors: list[tuple[int, MessageType, int, TensorChunkMessage]] = []
        self.model_schema_sha256 = ""
        self.bad_hello_rank: int | None = None
        self.bad_restore_ack_rank: int | None = None
        self.bad_restore_ack_field: str | None = None
        self.bad_shutdown_rank: int | None = None
        self.tensor_send_failure: tuple[int, TensorRole, int] | None = None
        self.interrupt_factory_rank: int | None = None
        self.step_uncertain = False
        self.interrupt_after_commit_callback = False
        self.step_calls: list[dict[str, Any]] = []
        self.processes = _FakeProcessSet(self)
        self.listener: _FakeListener | None = None

    def command(self, config: WorkerSessionConfig) -> tuple[str, ...]:
        self.events.append(f"command:{config.rank}")
        self.configs.append(config)
        if self.interrupt_factory_rank == config.rank:
            raise KeyboardInterrupt("injected command cancellation")
        return ("/worker", str(config.rank))

    def distributed_step(self, channels: Sequence[object], **kwargs: Any) -> DistributedStepResult:
        self.events.append("distributed-step")
        self.step_calls.append(dict(kwargs))
        if self.step_uncertain:
            raise DistributedCommitUncertainError("injected uncertain commit")
        world_size = cast(int, kwargs["world_size"])
        ledger = cast(DataLedger, kwargs["ledger"])
        cursor = cast(LedgerCursor, kwargs["cursor"])
        states = cast(tuple[TensorAdamWChunkState, ...], tuple(kwargs["committed_states"]))
        prior_step = cast(int, kwargs["global_step"])
        next_step = prior_step + 1
        next_states = tuple(
            TensorAdamWChunkState(
                state.chunk_id,
                state.parameter,
                state.first_moment,
                state.second_moment,
                next_step,
            )
            for state in states
        )
        assert len(channels) == world_size
        result = DistributedStepResult(
            global_step=next_step,
            next_cursor=ledger.next_cursor(cursor),
            states=next_states,
            model_chunks=tuple(kwargs["committed_model_chunks"]),
            model_root="c" * 64,
            optimizer_root="d" * 64,
            training_root="e" * 64,
            logical_root="f" * 64,
            events=StepEventCounts(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
            channel_bytes=tuple(ChannelByteDelta(rank, 1, 2) for rank in range(world_size)),
        )
        on_commit = kwargs["on_commit"]
        assert callable(on_commit)
        on_commit(result)
        if self.interrupt_after_commit_callback:
            raise KeyboardInterrupt("injected post-ACK return cancellation")
        return result


def _install_fakes(monkeypatch: pytest.MonkeyPatch, environment: _FakeEnvironment) -> None:
    class ListenerFactory:
        @classmethod
        def bind(
            cls,
            runtime_directory: str | os.PathLike[str],
            socket_name: str,
            *,
            expected_uid: int | None = None,
            backlog: int = 32,
        ) -> _FakeListener:
            del cls
            assert expected_uid == os.geteuid()
            assert backlog == WORLD_SIZE
            environment.events.append("listener:bind")
            listener = _FakeListener(environment, Path(runtime_directory) / socket_name)
            environment.listener = listener
            return listener

    def process_factory() -> _FakeProcessSet:
        return environment.processes

    def channel_factory(
        transport: _FakeTransport,
        *,
        run_id: str,
        session_id: str,
        membership_epoch: int,
        world_size: int,
        rank: int,
    ) -> _FakeChannel:
        assert (run_id, session_id, membership_epoch, world_size) == (
            RUN_ID,
            SESSION_ID,
            7,
            WORLD_SIZE,
        )
        return _FakeChannel(environment, transport, rank)

    monkeypatch.setattr(local_cluster_module, "UnixFrameListener", ListenerFactory)
    monkeypatch.setattr(local_cluster_module, "WorkerProcessSet", process_factory)
    monkeypatch.setattr(local_cluster_module, "PeerChannel", channel_factory)
    monkeypatch.setattr(local_cluster_module, "run_distributed_step", environment.distributed_step)


def _cluster(
    workload: FashionMNISTWorkload,
    monkeypatch: pytest.MonkeyPatch,
    *,
    recovery_head: VerifiedCheckpointHead | None = None,
) -> tuple[LocalProcessCluster, _FakeEnvironment]:
    environment = _FakeEnvironment()
    environment.model_schema_sha256 = workload.model_spec.sha256
    _install_fakes(monkeypatch, environment)
    cluster = LocalProcessCluster(
        workload,
        world_size=WORLD_SIZE,
        runtime_directory=RUNTIME_DIRECTORY,
        command_factory=environment.command,
        run_id=RUN_ID,
        session_id=SESSION_ID,
        membership_epoch=7,
        timeout_seconds=TIMEOUT,
        recovery_head=recovery_head,
    )
    return cluster, environment


class _EvidenceProbeChannel:
    def __init__(
        self,
        *,
        peer: object,
        envelope: object,
        sent: object = 10,
        received: object = 20,
        closed: object = False,
        close_failures: Sequence[BaseException] = (),
    ) -> None:
        self.peer_value = peer
        self.envelope_value = envelope
        self.sent_value = sent
        self.received_value = received
        self.closed_value = closed
        self.close_failures = list(close_failures)
        self.close_calls = 0
        self.reads: dict[str, int] = {}

    def _read(self, name: str, value: object) -> Any:
        self.reads[name] = self.reads.get(name, 0) + 1
        if isinstance(value, BaseException):
            raise value
        return value

    @property
    def peer(self) -> Any:
        return self._read("peer", self.peer_value)

    @property
    def first_received_envelope(self) -> Any:
        return self._read("first_received_envelope", self.envelope_value)

    @property
    def sent_frame_bytes(self) -> Any:
        return self._read("sent_frame_bytes", self.sent_value)

    @property
    def received_frame_bytes(self) -> Any:
        return self._read("received_frame_bytes", self.received_value)

    @property
    def closed(self) -> Any:
        return self._read("closed", self.closed_value)

    def close(self) -> None:
        self.close_calls += 1
        if self.close_failures:
            raise self.close_failures.pop(0)
        self.closed_value = True


class _CleanupProbeListener:
    def __init__(self, *close_failures: BaseException) -> None:
        self.close_failures = list(close_failures)
        self.close_calls = 0
        self.closed = False
        self.path_cleanup_complete = False

    @property
    def cleanup_complete(self) -> bool:
        return self.closed and self.path_cleanup_complete

    def close(self) -> None:
        self.close_calls += 1
        if self.close_failures:
            raise self.close_failures.pop(0)
        self.closed = True
        self.path_cleanup_complete = True


class _CleanupProbeProcesses:
    def __init__(
        self,
        statuses: tuple[WorkerStatus, ...] | BaseException,
        *,
        close_result: tuple[WorkerStatus, ...] = (),
        close_failures: Sequence[BaseException] = (),
    ) -> None:
        self.statuses_value = statuses
        self.close_result = close_result
        self.close_failures = list(close_failures)
        self.close_calls = 0
        self.status_reads = 0
        self._closed = False

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def statuses(self) -> tuple[WorkerStatus, ...]:
        self.status_reads += 1
        if isinstance(self.statuses_value, BaseException):
            raise self.statuses_value
        return self.statuses_value

    def close(self) -> tuple[WorkerStatus, ...]:
        self.close_calls += 1
        if self.close_failures:
            raise self.close_failures.pop(0)
        self._closed = True
        return self.close_result


def _coordinator_envelope() -> Envelope:
    return Envelope(
        run_id=RUN_ID,
        session_id=SESSION_ID,
        membership_epoch=7,
        worker_id="worker-000",
        rank=0,
        world_size=1,
        step=0,
    )


def _new_step_coordinator(
    workload: FashionMNISTWorkload,
    tmp_path: Path,
) -> LocalStepCoordinator:
    return LocalStepCoordinator(
        workload,
        world_size=1,
        runtime_directory=tmp_path,
        run_id=RUN_ID,
        session_id=SESSION_ID,
        membership_epoch=7,
        timeout_seconds=TIMEOUT,
    )


def _authenticated_step_coordinator(
    workload: FashionMNISTWorkload,
    tmp_path: Path,
) -> tuple[LocalStepCoordinator, tuple[Any, ...], _EvidenceProbeChannel]:
    coordinator = _new_step_coordinator(workload, tmp_path)
    peer = PeerCredentials(5100, os.geteuid(), os.getegid())
    envelope = _coordinator_envelope()
    channel = _EvidenceProbeChannel(peer=peer, envelope=envelope)
    snapshot = local_cluster_module._CoordinatorWorkerSnapshot(
        rank=0,
        peer_pid=peer.pid,
        peer_uid=peer.uid,
        peer_gid=peer.gid,
        sent_frame_bytes=10,
        received_frame_bytes=20,
        channel_closed=False,
        hello_envelope=envelope,
        hello_control_sha256="0" * 64,
        authenticated=True,
    )
    owned = cast(Any, coordinator)
    owned._channels = {0: channel}
    owned._evidence_snapshots = {0: snapshot}
    owned._roster_authenticated = True
    owned._acceptance_complete = True
    owned._listener_created = True
    owned._listener_closed = True
    owned._listener_path_cleanup_complete = True
    return coordinator, (channel,), channel


def _coordinator_result(
    coordinator: LocalStepCoordinator,
    workload: FashionMNISTWorkload,
) -> DistributedStepResult:
    prior = coordinator.committed_state
    ledger = DataLedger(
        workload.sample_ids,
        run_seed=workload.run_seed,
        dataset_sha256=workload.dataset_sha256,
        config_sha256=workload.config_sha256,
    )
    return DistributedStepResult(
        global_step=prior.global_step + 1,
        next_cursor=ledger.plan(prior.cursor, world_size=1).next_cursor,
        states=prior.states,
        model_chunks=prior.model_chunks,
        model_root="c" * 64,
        optimizer_root="d" * 64,
        training_root="e" * 64,
        logical_root="f" * 64,
        events=StepEventCounts(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
        channel_bytes=(ChannelByteDelta(0, 1, 2),),
    )


def test_success_runs_sequential_exact_pid_handshakes_and_returns_complete_evidence(
    workload: FashionMNISTWorkload,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cluster, environment = _cluster(workload, monkeypatch)
    initial = cluster.committed_state

    result = cluster.run_one_step()

    assert result.distributed_step.logical_root == "f" * 64
    assert result.committed_plan.cursor == initial.cursor
    assert result.committed_plan.next_cursor == result.distributed_step.next_cursor
    assert result.committed_plan.world_size == WORLD_SIZE
    assert result.initial_logical_root == initial.logical_root
    assert result.authenticated_fence == SessionFence(
        run_id=RUN_ID,
        session_id=SESSION_ID,
        membership_epoch=7,
        world_size=WORLD_SIZE,
    )
    assert cluster.committed_state.logical_root == result.distributed_step.logical_root
    assert cluster.committed_state.global_step == 1
    assert tuple(config.rank for config in environment.configs) == (0, 1, 2)
    assert all(config.max_steps == 1 for config in environment.configs)
    assert all(not config.restore_required for config in environment.configs)
    assert all(config.socket_path.endswith(f"/{SESSION_ID}.sock") for config in environment.configs)
    assert all(config.coordinator_pid == os.getpid() for config in environment.configs)
    assert environment.events.index("launch:0") < environment.events.index("accept:0")
    assert environment.events.index("accept:0") < environment.events.index("launch:1")
    assert environment.events.index("accept:1") < environment.events.index("launch:2")
    assert environment.events.index("listener:close") < environment.events.index("distributed-step")
    assert tuple(worker.rank for worker in result.workers) == (0, 1, 2)
    assert tuple(worker.pid for worker in result.workers) == (4100, 4101, 4102)
    assert all(worker.returncode == 0 and worker.channel_closed for worker in result.workers)
    assert all(worker.peer_pid == worker.pid for worker in result.workers)
    assert all(type(worker.hello_envelope) is Envelope for worker in result.workers)
    assert all(worker.sent_frame_bytes is not None for worker in result.workers)

    missing_hello = replace(result.workers[0], hello_envelope=None)
    with pytest.raises(LocalClusterProtocolError, match="HELLO envelope evidence"):
        replace(result, workers=(missing_hello, *result.workers[1:]))

    first_envelope = result.workers[0].hello_envelope
    assert type(first_envelope) is Envelope
    wrong_session = replace(
        result.workers[0],
        hello_envelope=replace(first_envelope, session_id="f" * 32),
    )
    with pytest.raises(LocalClusterProtocolError, match="one session fence"):
        replace(result, workers=(wrong_session, *result.workers[1:]))
    welcomes = [
        message
        for _, message_type, _, message in environment.sent_controls
        if message_type is MessageType.WELCOME
    ]
    assert tuple(message.body["rank"] for message in welcomes) == (0, 1, 2)
    assert all(message.body["state_root"] == initial.logical_root for message in welcomes)
    assert not environment.sent_tensors
    assert not any(
        message_type in (MessageType.RESTORE_BEGIN, MessageType.RESTORE_ACK)
        for _, message_type, _, _ in environment.sent_controls
    )
    with pytest.raises(LocalClusterProtocolError, match="every step channel"):
        replace(result, workers=result.workers[:-1])
    with pytest.raises(LocalClusterProtocolError, match="rank order"):
        replace(result, workers=tuple(reversed(result.workers)))
    duplicate_pid = replace(result.workers[1], pid=result.workers[0].pid)
    with pytest.raises(LocalClusterProtocolError, match="duplicate"):
        replace(result, workers=(result.workers[0], duplicate_pid, result.workers[2]))
    failed_exit = replace(result.workers[0], returncode=1)
    with pytest.raises(LocalClusterProtocolError, match="incomplete"):
        replace(result, workers=(failed_exit, *result.workers[1:]))
    ledger = cast(DataLedger, environment.step_calls[0]["ledger"])
    with pytest.raises(LocalClusterProtocolError, match="exact BatchPlan"):
        replace(result, committed_plan=object())  # type: ignore[arg-type]
    with pytest.raises(LocalClusterProtocolError, match="worker topology"):
        replace(
            result,
            committed_plan=ledger.plan(result.committed_plan.cursor, world_size=1),
        )
    with pytest.raises(LocalClusterProtocolError, match="resulting cursor"):
        replace(
            result,
            committed_plan=ledger.plan(result.committed_plan.next_cursor, world_size=WORLD_SIZE),
        )
    with pytest.raises(LocalClusterValidationError, match="only once"):
        cluster.run_one_step()


def test_recovered_cluster_sends_exact_owner_only_restore_before_any_step(
    workload: FashionMNISTWorkload,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    head = _recovery_head(workload)
    cluster, environment = _cluster(workload, monkeypatch, recovery_head=head)
    recovered = cluster.committed_state

    assert recovered.global_step == head.manifest.global_step == 1
    assert recovered.cursor == head.manifest.data_cursor.cursor
    assert recovered.states == head.object_state.optimizer_states
    assert recovered.model_chunks == head.object_state.model_chunks
    assert recovered.logical_root == head.manifest.roots.logical_state_sha256

    result = cluster.run_one_step()

    assert all(config.restore_required for config in environment.configs)
    assert result.initial_logical_root == recovered.logical_root
    assert environment.step_calls[0]["global_step"] == recovered.global_step
    assert tuple(environment.step_calls[0]["committed_states"]) == recovered.states
    assert tuple(environment.step_calls[0]["committed_model_chunks"]) == recovered.model_chunks
    welcomes = [
        message
        for _, message_type, _, message in environment.sent_controls
        if message_type is MessageType.WELCOME
    ]
    assert len(welcomes) == WORLD_SIZE
    assert all(message.body["state_root"] == recovered.logical_root for message in welcomes)

    begins = [
        (rank, step, message)
        for rank, message_type, step, message in environment.sent_controls
        if message_type is MessageType.RESTORE_BEGIN
    ]
    assert tuple(rank for rank, _, _ in begins) == tuple(range(WORLD_SIZE))
    assert all(step == 0 for _, step, _ in begins)
    registry = TensorRegistry.from_model(
        FashionMLP(seed=workload.model_seed),
        model_spec=workload.model_spec,
    )
    for rank, _, begin in begins:
        owner_range = balanced_ownership(len(head.manifest.chunks), WORLD_SIZE)[rank]
        assert begin.body == {
            "global_step": head.manifest.global_step,
            "logical_root": head.manifest.roots.logical_state_sha256,
            "model_root": head.manifest.roots.model_state_sha256,
            "next_cursor": {
                "batch": head.manifest.data_cursor.cursor.batch,
                "epoch": head.manifest.data_cursor.cursor.epoch,
            },
            "next_cursor_sha256": step_cursor_sha256(
                epoch=head.manifest.data_cursor.cursor.epoch,
                batch=head.manifest.data_cursor.cursor.batch,
            ),
            "optimizer_root": head.manifest.roots.optimizer_state_sha256,
            "owner_root": owner_state_root(
                head.object_state.optimizer_states[owner_range.start : owner_range.end],
                registry,
                workload.adamw,
                world_size=WORLD_SIZE,
                rank=rank,
                expected_step=head.manifest.global_step,
            ),
            "rank": rank,
            "source_commit_sha256": head.head.commit_sha256,
            "source_generation": head.manifest.generation,
            "source_manifest_sha256": head.head.verified_manifest.manifest_sha256,
            "training_root": head.manifest.roots.training_state_sha256,
            "world_size": WORLD_SIZE,
        }

        sent = [
            (step, message)
            for tensor_rank, message_type, step, message in environment.sent_tensors
            if tensor_rank == rank and message_type is MessageType.RESTORE_CHUNK
        ]
        parameter_count = len(head.manifest.chunks)
        assert len(sent) == parameter_count + owner_range.count * 2
        assert all(step == head.manifest.global_step for step, _ in sent)
        assert tuple(message.role for _, message in sent[:parameter_count]) == (
            (TensorRole.PARAMETER,) * parameter_count
        )
        assert tuple(message.chunk_ordinal for _, message in sent[:parameter_count]) == tuple(
            range(parameter_count)
        )
        assert tuple(message.tensor for _, message in sent[:parameter_count]) == tuple(
            chunk.payload for chunk in head.object_state.model_chunks
        )
        moment_messages = tuple(message for _, message in sent[parameter_count:])
        assert tuple(message.role for message in moment_messages) == (
            (TensorRole.FIRST_MOMENT, TensorRole.SECOND_MOMENT) * owner_range.count
        )
        assert tuple(message.chunk_ordinal for message in moment_messages) == tuple(
            ordinal for ordinal in range(owner_range.start, owner_range.end) for _ in range(2)
        )
        expected_moments = tuple(
            payload
            for state in head.object_state.optimizer_states[owner_range.start : owner_range.end]
            for payload in (state.first_moment, state.second_moment)
        )
        assert tuple(message.tensor for message in moment_messages) == expected_moments

    distributed_index = environment.events.index("distributed-step")
    assert all(
        environment.events.index(f"recv:{rank}:RESTORE_ACK") < distributed_index
        for rank in range(WORLD_SIZE)
    )


def test_recovered_cluster_owns_copies_independent_of_the_supplied_head(
    workload: FashionMNISTWorkload,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    head = _two_generation_recovery_head(workload)
    cluster, environment = _cluster(workload, monkeypatch, recovery_head=head)
    prior = cluster.committed_state
    retained_prefix = head.chain[:1]

    object.__setattr__(head, "head", retained_prefix[0])
    object.__setattr__(head, "chain", retained_prefix)

    assert cluster.committed_state == prior
    result = cluster.run_one_step()

    assert result.initial_logical_root == prior.logical_root
    assert environment.step_calls[0]["global_step"] == prior.global_step
    assert tuple(environment.step_calls[0]["committed_states"]) == prior.states
    assert tuple(environment.step_calls[0]["committed_model_chunks"]) == prior.model_chunks


@pytest.mark.parametrize(
    "field",
    (
        "source_generation",
        "source_commit_sha256",
        "source_manifest_sha256",
        "global_step",
        "model_root",
        "owner_root",
        "logical_root",
    ),
)
def test_bad_later_rank_restore_ack_is_precommit_and_preserves_recovered_state(
    workload: FashionMNISTWorkload,
    monkeypatch: pytest.MonkeyPatch,
    field: str,
) -> None:
    cluster, environment = _cluster(
        workload,
        monkeypatch,
        recovery_head=_recovery_head(workload),
    )
    prior = cluster.committed_state
    environment.bad_restore_ack_rank = 1
    environment.bad_restore_ack_field = field

    with pytest.raises(LocalClusterPrecommitError) as captured:
        cluster.run_one_step()

    assert isinstance(captured.value.__cause__, LocalClusterProtocolError)
    assert cluster.committed_state == prior
    assert captured.value.prior_state == prior
    assert captured.value.cleanup.complete
    assert tuple(worker.rank for worker in captured.value.cleanup.workers) == (0, 1)
    assert all(worker.returncode == -signal.SIGKILL for worker in captured.value.cleanup.workers)
    assert "distributed-step" not in environment.events
    assert "launch:2" not in environment.events


@pytest.mark.parametrize("failure_point", ("parameter", "moment"))
def test_restore_tensor_send_failure_is_precommit_and_reaps_partial_group(
    workload: FashionMNISTWorkload,
    monkeypatch: pytest.MonkeyPatch,
    failure_point: str,
) -> None:
    head = _recovery_head(workload)
    cluster, environment = _cluster(workload, monkeypatch, recovery_head=head)
    prior = cluster.committed_state
    owner = balanced_ownership(len(head.manifest.chunks), WORLD_SIZE)[1]
    environment.tensor_send_failure = (
        1,
        TensorRole.PARAMETER if failure_point == "parameter" else TensorRole.SECOND_MOMENT,
        5 if failure_point == "parameter" else owner.start,
    )

    with pytest.raises(LocalClusterPrecommitError) as captured:
        cluster.run_one_step()

    assert isinstance(captured.value.__cause__, OSError)
    assert cluster.committed_state == prior
    assert captured.value.prior_state == prior
    assert captured.value.cleanup.complete
    assert tuple(worker.rank for worker in captured.value.cleanup.workers) == (0, 1)
    assert all(worker.returncode == -signal.SIGKILL for worker in captured.value.cleanup.workers)
    assert f"tensor-fail:1:{environment.tensor_send_failure[1].value}" in "\n".join(
        environment.events
    )
    assert any(rank == 1 for rank, _, _, _ in environment.sent_tensors)
    assert "distributed-step" not in environment.events
    assert "launch:2" not in environment.events


def test_recovery_constructor_rejects_tampered_prefix_before_spawn(
    workload: FashionMNISTWorkload,
) -> None:
    commands: list[WorkerSessionConfig] = []

    def command(config: WorkerSessionConfig) -> tuple[str, ...]:
        commands.append(config)
        return ("/worker", str(config.rank))

    head = _two_generation_recovery_head(workload)
    stale_prefix = copy(head)
    prefix = head.chain[:1]
    object.__setattr__(stale_prefix, "head", prefix[0])
    object.__setattr__(stale_prefix, "chain", prefix)

    with pytest.raises(LocalClusterValidationError, match="initial parent state"):
        LocalProcessCluster(
            workload,
            world_size=WORLD_SIZE,
            runtime_directory=RUNTIME_DIRECTORY,
            command_factory=command,
            run_id=RUN_ID,
            session_id=SESSION_ID,
            timeout_seconds=TIMEOUT,
            recovery_head=stale_prefix,
        )

    assert commands == []


def test_recovery_constructor_rejects_run_and_workload_expectation_mismatches(
    workload: FashionMNISTWorkload,
) -> None:
    commands: list[WorkerSessionConfig] = []

    def command(config: WorkerSessionConfig) -> tuple[str, ...]:
        commands.append(config)
        return ("/worker", str(config.rank))

    head = _recovery_head(workload)
    with pytest.raises(LocalClusterValidationError, match="initial parent state"):
        LocalProcessCluster(
            workload,
            world_size=WORLD_SIZE,
            runtime_directory=RUNTIME_DIRECTORY,
            command_factory=command,
            run_id="b" * 64,
            session_id=SESSION_ID,
            timeout_seconds=TIMEOUT,
            recovery_head=head,
        )

    mismatched_workload = FashionMNISTWorkload(
        workload.split,
        workload.sample_ids,
        run_seed=workload.run_seed + 1,
        model_seed=workload.model_seed,
    )
    with pytest.raises(LocalClusterValidationError, match="initial parent state"):
        LocalProcessCluster(
            mismatched_workload,
            world_size=WORLD_SIZE,
            runtime_directory=RUNTIME_DIRECTORY,
            command_factory=command,
            run_id=RUN_ID,
            session_id=SESSION_ID,
            timeout_seconds=TIMEOUT,
            recovery_head=head,
        )

    assert commands == []


def test_recovery_constructor_rejects_bad_head_topology_and_max_step_before_spawn(
    workload: FashionMNISTWorkload,
) -> None:
    commands: list[WorkerSessionConfig] = []

    def command(config: WorkerSessionConfig) -> tuple[str, ...]:
        commands.append(config)
        return ("/worker", str(config.rank))

    common: dict[str, object] = {
        "workload": workload,
        "world_size": WORLD_SIZE,
        "runtime_directory": RUNTIME_DIRECTORY,
        "command_factory": command,
        "run_id": RUN_ID,
        "session_id": SESSION_ID,
        "timeout_seconds": TIMEOUT,
    }
    with pytest.raises(LocalClusterValidationError, match="exact VerifiedCheckpointHead"):
        LocalProcessCluster(
            **cast(Any, common),
            recovery_head=cast(VerifiedCheckpointHead, object()),
        )
    with pytest.raises(LocalClusterValidationError, match="topology"):
        LocalProcessCluster(
            **cast(Any, common),
            recovery_head=_recovery_head(workload, world_size=4),
        )
    with pytest.raises(LocalClusterValidationError, match="cannot advance"):
        LocalProcessCluster(
            **cast(Any, common),
            recovery_head=_recovery_head(
                workload,
                cursor=LedgerCursor(epoch=MAX_STEP, batch=0),
            ),
        )
    assert commands == []


def test_bad_hello_is_precommit_and_reaps_the_exact_partial_group(
    workload: FashionMNISTWorkload,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cluster, environment = _cluster(workload, monkeypatch)
    initial = cluster.committed_state
    environment.bad_hello_rank = 1

    with pytest.raises(LocalClusterPrecommitError) as captured:
        cluster.run_one_step()

    error = captured.value
    assert isinstance(error.__cause__, LocalClusterProtocolError)
    assert cluster.committed_state == initial
    assert error.prior_state == initial
    assert error.cleanup.complete
    assert tuple(worker.rank for worker in error.cleanup.workers) == (0, 1)
    assert all(worker.returncode == -signal.SIGKILL for worker in error.cleanup.workers)
    assert all(worker.peer_pid == worker.pid for worker in error.cleanup.workers)
    assert "distributed-step" not in environment.events
    assert environment.listener is not None and environment.listener.closed


def test_keyboard_interrupt_from_command_factory_is_typed_and_cleans_prior_rank(
    workload: FashionMNISTWorkload,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cluster, environment = _cluster(workload, monkeypatch)
    initial = cluster.committed_state
    environment.interrupt_factory_rank = 1

    with pytest.raises(LocalClusterPrecommitError) as captured:
        cluster.run_one_step()

    assert isinstance(captured.value.__cause__, KeyboardInterrupt)
    assert cluster.committed_state == initial
    assert captured.value.cleanup.complete
    assert tuple(worker.rank for worker in captured.value.cleanup.workers) == (0,)
    assert captured.value.cleanup.workers[0].returncode == -signal.SIGKILL


def test_uncertain_commit_kills_all_workers_and_retains_prior_authority(
    workload: FashionMNISTWorkload,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cluster, environment = _cluster(workload, monkeypatch)
    initial = cluster.committed_state
    environment.step_uncertain = True

    with pytest.raises(LocalClusterCommitUncertainError) as captured:
        cluster.run_one_step()

    error = captured.value
    assert isinstance(error.__cause__, DistributedCommitUncertainError)
    assert cluster.committed_state == initial
    assert error.prior_state == initial
    assert error.cleanup.complete
    assert len(error.cleanup.workers) == WORLD_SIZE
    assert all(worker.returncode == -signal.SIGKILL for worker in error.cleanup.workers)


def test_shutdown_failure_is_postcommit_and_carries_new_authoritative_result(
    workload: FashionMNISTWorkload,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cluster, environment = _cluster(workload, monkeypatch)
    initial = cluster.committed_state
    environment.bad_shutdown_rank = 2

    with pytest.raises(LocalClusterPostcommitError) as captured:
        cluster.run_one_step()

    error = captured.value
    assert isinstance(error.__cause__, LocalClusterProtocolError)
    assert error.prior_state == initial
    assert error.committed_result.logical_root == "f" * 64
    assert cluster.committed_state.logical_root == error.committed_result.logical_root
    assert cluster.committed_state.global_step == 1
    assert error.cleanup.complete
    assert all(worker.returncode == -signal.SIGKILL for worker in error.cleanup.workers)


def test_cancellation_after_commit_callback_cannot_be_misclassified_as_precommit(
    workload: FashionMNISTWorkload,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cluster, environment = _cluster(workload, monkeypatch)
    initial = cluster.committed_state
    environment.interrupt_after_commit_callback = True

    with pytest.raises(LocalClusterPostcommitError) as captured:
        cluster.run_one_step()

    error = captured.value
    assert isinstance(error.__cause__, KeyboardInterrupt)
    assert error.prior_state == initial
    assert error.committed_result.logical_root == "f" * 64
    assert cluster.committed_state.logical_root == error.committed_result.logical_root
    assert cluster.committed_state.global_step == 1
    assert error.cleanup.complete
    assert all(worker.returncode == -signal.SIGKILL for worker in error.cleanup.workers)


@pytest.mark.parametrize(
    ("world_size", "timeout", "message"),
    [
        (0, TIMEOUT, "world_size"),
        (13, TIMEOUT, "world_size"),
        (1, 0.0, "timeout_seconds"),
        (1, float("nan"), "timeout_seconds"),
        (1, float("inf"), "timeout_seconds"),
        (1, 10**1000, "timeout_seconds"),
        (1, MAX_TERMINATE_GRACE_SECONDS + 0.001, "cannot exceed"),
    ],
)
def test_constructor_rejects_unsafe_topology_or_timeout(
    workload: FashionMNISTWorkload,
    world_size: int,
    timeout: int | float,
    message: str,
) -> None:
    with pytest.raises(LocalClusterValidationError, match=message):
        LocalProcessCluster(
            workload,
            world_size=world_size,
            runtime_directory=RUNTIME_DIRECTORY,
            command_factory=lambda config: ("/worker", str(config.rank)),
            run_id=RUN_ID,
            session_id=SESSION_ID,
            timeout_seconds=timeout,
        )


def test_constructor_accepts_worker_wait_timeout_upper_boundary(
    workload: FashionMNISTWorkload,
) -> None:
    cluster = LocalProcessCluster(
        workload,
        world_size=1,
        runtime_directory=RUNTIME_DIRECTORY,
        command_factory=lambda config: ("/worker", str(config.rank)),
        run_id=RUN_ID,
        session_id=SESSION_ID,
        timeout_seconds=MAX_TERMINATE_GRACE_SECONDS,
    )

    assert cluster.committed_state.global_step == 0


def test_cleanup_evidence_requires_owned_listener_path_proof() -> None:
    unproved = LocalClusterCleanupEvidence(
        listener_closed=True,
        listener_path_cleanup_complete=False,
        process_set_closed=True,
        workers=(),
        cleanup_errors=(),
    )

    assert not unproved.complete
    assert replace(unproved, listener_path_cleanup_complete=True).complete


def test_constructor_rejects_non_workload_or_relative_runtime_path(
    workload: FashionMNISTWorkload,
) -> None:
    with pytest.raises(LocalClusterValidationError, match="workload"):
        LocalProcessCluster(
            cast(FashionMNISTWorkload, object()),
            world_size=1,
            runtime_directory=RUNTIME_DIRECTORY,
            command_factory=lambda _: ("/worker",),
            run_id=RUN_ID,
            session_id=SESSION_ID,
        )
    with pytest.raises(LocalClusterValidationError, match="command_factory"):
        LocalProcessCluster(
            workload,
            world_size=1,
            runtime_directory=RUNTIME_DIRECTORY,
            command_factory=cast(Any, object()),
            run_id=RUN_ID,
            session_id=SESSION_ID,
        )
    with pytest.raises(LocalClusterValidationError, match="runtime_directory"):
        LocalProcessCluster(
            workload,
            world_size=1,
            runtime_directory=Path("relative"),
            command_factory=lambda _: ("/worker",),
            run_id=RUN_ID,
            session_id=SESSION_ID,
        )
    with pytest.raises(LocalClusterValidationError, match="runtime_directory"):
        LocalProcessCluster(
            workload,
            world_size=1,
            runtime_directory=cast(os.PathLike[str], object()),
            command_factory=lambda _: ("/worker",),
            run_id=RUN_ID,
            session_id=SESSION_ID,
        )


def test_authenticated_channel_rejects_unavailable_or_wrong_hello_envelope(
    workload: FashionMNISTWorkload,
    tmp_path: Path,
) -> None:
    peer = PeerCredentials(5100, os.geteuid(), os.getegid())
    hello = ControlMessage(
        ControlKind.HELLO,
        {
            "model_schema_sha256": workload.model_spec.sha256,
            "pid": peer.pid,
            "uid": peer.uid,
        },
    )
    unavailable = RuntimeError("HELLO envelope getter failed")
    coordinator = _new_step_coordinator(workload, tmp_path)
    cast(Any, coordinator)._evidence_snapshots = {
        0: local_cluster_module._CoordinatorWorkerSnapshot(rank=0)
    }
    channel = _EvidenceProbeChannel(peer=peer, envelope=unavailable)

    with pytest.raises(LocalClusterProtocolError, match="evidence is unavailable") as caught:
        coordinator._capture_authenticated_channel(
            cast(Any, channel),
            rank=0,
            peer=peer,
            hello=hello,
        )

    assert caught.value.__cause__ is unavailable
    assert any("rank 0.hello_envelope" in error for error in coordinator.evidence().cleanup_errors)
    coordinator.close()

    wrong_coordinator = _new_step_coordinator(workload, tmp_path)
    cast(Any, wrong_coordinator)._evidence_snapshots = {
        0: local_cluster_module._CoordinatorWorkerSnapshot(rank=0)
    }
    wrong_envelope = replace(_coordinator_envelope(), session_id="c" * 32)
    wrong_channel = _EvidenceProbeChannel(peer=peer, envelope=wrong_envelope)

    with pytest.raises(LocalClusterProtocolError, match="differs from its session fence"):
        wrong_coordinator._capture_authenticated_channel(
            cast(Any, wrong_channel),
            rank=0,
            peer=peer,
            hello=hello,
        )

    assert not cast(Any, wrong_coordinator)._evidence_snapshots[0].authenticated
    assert not wrong_coordinator.evidence().cleanup_errors
    wrong_coordinator.close()


def test_authenticated_channel_normalizes_control_encoding_failure(
    workload: FashionMNISTWorkload,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    coordinator = _new_step_coordinator(workload, tmp_path)
    cast(Any, coordinator)._evidence_snapshots = {
        0: local_cluster_module._CoordinatorWorkerSnapshot(rank=0)
    }
    peer = PeerCredentials(5100, os.geteuid(), os.getegid())
    channel = _EvidenceProbeChannel(peer=peer, envelope=_coordinator_envelope())
    hello = ControlMessage(
        ControlKind.HELLO,
        {
            "model_schema_sha256": workload.model_spec.sha256,
            "pid": peer.pid,
            "uid": peer.uid,
        },
    )
    failure = ValueError("control encoding failed")

    def fail_encoding(message: ControlMessage) -> bytes:
        del message
        raise failure

    monkeypatch.setattr(local_cluster_module, "encode_control_message", fail_encoding)
    with pytest.raises(
        LocalClusterProtocolError, match="control evidence is unavailable"
    ) as caught:
        coordinator._capture_authenticated_channel(
            cast(Any, channel),
            rank=0,
            peer=peer,
            hello=hello,
        )

    assert caught.value.__cause__ is failure
    assert any("rank 0.hello_control" in error for error in coordinator.evidence().cleanup_errors)
    assert not cast(Any, coordinator)._evidence_snapshots[0].authenticated
    coordinator.close()


def test_authenticated_channel_keeps_identity_when_live_telemetry_is_malformed(
    workload: FashionMNISTWorkload,
    tmp_path: Path,
) -> None:
    coordinator = _new_step_coordinator(workload, tmp_path)
    cast(Any, coordinator)._evidence_snapshots = {
        0: local_cluster_module._CoordinatorWorkerSnapshot(rank=0)
    }
    peer = PeerCredentials(5100, os.geteuid(), os.getegid())
    envelope = _coordinator_envelope()
    channel = _EvidenceProbeChannel(
        peer=peer,
        envelope=envelope,
        sent=True,
        received=-1,
        closed=0,
    )
    hello = ControlMessage(
        ControlKind.HELLO,
        {
            "model_schema_sha256": workload.model_spec.sha256,
            "pid": peer.pid,
            "uid": peer.uid,
        },
    )

    coordinator._capture_authenticated_channel(
        cast(Any, channel),
        rank=0,
        peer=peer,
        hello=hello,
    )

    worker = coordinator.evidence().workers[0]
    assert (worker.peer_pid, worker.peer_uid, worker.peer_gid) == (
        peer.pid,
        peer.uid,
        peer.gid,
    )
    assert worker.hello_envelope == envelope
    assert worker.hello_control_sha256 == hashlib.sha256(encode_control_message(hello)).hexdigest()
    assert worker.sent_frame_bytes is None
    assert worker.received_frame_bytes is None
    assert worker.channel_closed is None
    errors = coordinator.evidence().cleanup_errors
    assert any("sent_frame_bytes@hello" in error for error in errors)
    assert any("received_frame_bytes@hello" in error for error in errors)
    assert any("closed@hello" in error for error in errors)
    assert cast(Any, coordinator)._evidence_snapshots[0].authenticated
    coordinator.close()


def test_channel_cleanup_quarantines_malformed_live_evidence_and_is_idempotent(
    workload: FashionMNISTWorkload,
    tmp_path: Path,
) -> None:
    coordinator = _new_step_coordinator(workload, tmp_path)
    channel = _EvidenceProbeChannel(
        peer=object(),
        envelope=object(),
        sent=True,
        received=-1,
        closed=0,
    )

    coordinator._capture_channel_cleanup(0, cast(Any, channel))
    first_reads = dict(channel.reads)
    first = coordinator.evidence()
    coordinator._capture_channel_cleanup(0, cast(Any, channel))

    assert channel.reads == first_reads
    assert coordinator.evidence() == first
    worker = first.workers[0]
    assert worker.peer_pid is None
    assert worker.sent_frame_bytes is None
    assert worker.received_frame_bytes is None
    assert worker.channel_closed is None
    assert worker.hello_envelope is None
    assert all(
        any(operation in error for error in first.cleanup_errors)
        for operation in (
            "peer@cleanup",
            "sent_frame_bytes@cleanup",
            "received_frame_bytes@cleanup",
            "closed@cleanup",
            "hello_envelope@cleanup",
        )
    )
    coordinator.close()


def test_channel_cleanup_never_regresses_closed_evidence_and_retries_close(
    workload: FashionMNISTWorkload,
    tmp_path: Path,
) -> None:
    peer = PeerCredentials(5100, os.geteuid(), os.getegid())
    coordinator = _new_step_coordinator(workload, tmp_path)
    cast(Any, coordinator)._evidence_snapshots = {
        0: local_cluster_module._CoordinatorWorkerSnapshot(rank=0, channel_closed=True)
    }
    reopened = _EvidenceProbeChannel(peer=peer, envelope=None, closed=False)

    coordinator._capture_channel_cleanup(0, cast(Any, reopened))

    evidence = coordinator.evidence()
    assert evidence.workers[0].channel_closed is True
    assert any("cannot revert to open" in error for error in evidence.cleanup_errors)
    coordinator.close()

    retrying = _new_step_coordinator(workload, tmp_path)
    cast(Any, retrying)._evidence_snapshots = {
        0: local_cluster_module._CoordinatorWorkerSnapshot(rank=0)
    }
    failure = KeyboardInterrupt("first channel close interrupted")
    channel = _EvidenceProbeChannel(
        peer=peer,
        envelope=None,
        close_failures=(failure,),
    )

    retrying._close_channel(0, cast(Any, channel))

    retry_evidence = retrying.evidence()
    assert channel.close_calls == 2
    assert retry_evidence.workers[0].channel_closed is True
    assert any(
        "channel.close: KeyboardInterrupt" in error for error in retry_evidence.cleanup_errors
    )
    retrying.close()


def test_listener_and_inflight_cleanup_reject_non_boolean_status(
    workload: FashionMNISTWorkload,
    tmp_path: Path,
) -> None:
    class InvalidListener:
        closed = 1
        path_cleanup_complete = 0

    class RetryingTransport:
        def __init__(self) -> None:
            self.close_calls = 0
            self.closed = 1

        def close(self) -> None:
            self.close_calls += 1
            if self.close_calls == 1:
                raise SystemExit("first transport close exited")

    coordinator = _new_step_coordinator(workload, tmp_path)
    owned = cast(Any, coordinator)
    owned._listener = InvalidListener()
    coordinator._capture_listener_status()
    transport = RetryingTransport()
    owned._inflight_transport = transport
    owned._inflight_transport_present = True
    coordinator._close_inflight_transport()

    evidence = coordinator.evidence()
    assert not evidence.listener_closed
    assert not evidence.listener_path_cleanup_complete
    assert evidence.inflight_transport_closed is None
    assert transport.close_calls == 2
    assert any("listener.closed" in error for error in evidence.cleanup_errors)
    assert any("listener.path_cleanup_complete" in error for error in evidence.cleanup_errors)
    assert any("inflight_transport.close: SystemExit" in error for error in evidence.cleanup_errors)
    assert any("inflight_transport.closed" in error for error in evidence.cleanup_errors)
    owned._listener = None
    owned._inflight_transport = None
    coordinator.close()


def test_process_cluster_cleanup_retries_owner_resources_and_preserves_all_errors() -> None:
    peer = PeerCredentials(5100, os.geteuid(), os.getegid())
    failed_channel = _EvidenceProbeChannel(
        peer=peer,
        envelope=None,
        close_failures=(OSError("channel close failed"),),
    )
    unreadable_channel = _EvidenceProbeChannel(
        peer=RuntimeError("peer evidence failed"),
        envelope=None,
    )
    listener = _CleanupProbeListener(SystemExit("listener close exited"))
    statuses = (
        _status(1, running=False, returncode=-signal.SIGKILL),
        _status(0, running=False, returncode=-signal.SIGKILL),
    )
    processes = _CleanupProbeProcesses(
        statuses,
        close_failures=(KeyboardInterrupt("process close interrupted"),),
    )

    cleanup = LocalProcessCluster._cleanup(
        cast(Any, listener),
        cast(Any, processes),
        cast(Any, {0: failed_channel, 1: unreadable_channel}),
    )

    assert failed_channel.close_calls == 1
    assert unreadable_channel.close_calls == 1
    assert listener.close_calls == 2
    assert listener.cleanup_complete
    assert processes.close_calls == 2
    assert processes.status_reads == 1
    assert processes.closed
    assert tuple(worker.rank for worker in cleanup.workers) == (0, 1)
    assert cleanup.workers[0].channel_closed is False
    assert cleanup.workers[1].peer_pid is None
    assert cleanup.workers[1].channel_closed is None
    assert not cleanup.complete
    assert all(
        any(operation in error for error in cleanup.cleanup_errors)
        for operation in (
            "worker channel close",
            "listener close",
            "process set close",
            "worker evidence",
        )
    )


def test_process_cluster_cleanup_retains_status_lookup_baseexception() -> None:
    failure = SystemExit("status lookup exited")
    processes = _CleanupProbeProcesses(failure)

    cleanup = LocalProcessCluster._cleanup(None, cast(Any, processes), {})

    assert processes.close_calls == 1
    assert processes.status_reads == 1
    assert cleanup.listener_closed
    assert cleanup.listener_path_cleanup_complete
    assert cleanup.process_set_closed
    assert cleanup.workers == ()
    assert any("process status: SystemExit" in error for error in cleanup.cleanup_errors)


def test_run_step_duplicate_commit_is_protocol_failure_after_first_promotion(
    workload: FashionMNISTWorkload,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    coordinator, channels, channel = _authenticated_step_coordinator(workload, tmp_path)
    result = _coordinator_result(coordinator, workload)
    observed_commits: list[DistributedStepResult] = []

    def duplicate_commit(*args: object, **kwargs: Any) -> DistributedStepResult:
        del args
        callback = kwargs["on_commit"]
        callback(result)
        callback(result)
        return result

    monkeypatch.setattr(local_cluster_module, "run_distributed_step", duplicate_commit)
    with pytest.raises(LocalClusterProtocolError, match="promoted authoritatively") as caught:
        coordinator.run_step(channels, on_commit=observed_commits.append)

    assert isinstance(caught.value.__cause__, LocalClusterProtocolError)
    assert "more than one committed result" in str(caught.value.__cause__)
    assert len(observed_commits) == 1
    assert coordinator.committed_state.logical_root == result.logical_root
    assert channel.close_calls == 1
    assert coordinator.evidence().cleanup_complete


def test_run_step_without_commit_callback_preserves_prior_authority(
    workload: FashionMNISTWorkload,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    coordinator, channels, _ = _authenticated_step_coordinator(workload, tmp_path)
    prior = coordinator.committed_state
    result = _coordinator_result(coordinator, workload)

    def omit_commit(*args: object, **kwargs: Any) -> DistributedStepResult:
        del args, kwargs
        return result

    monkeypatch.setattr(local_cluster_module, "run_distributed_step", omit_commit)
    with pytest.raises(LocalClusterProtocolError, match="without reporting"):
        coordinator.run_step(channels)

    assert coordinator.committed_state == prior
    assert coordinator.evidence().cleanup_complete


def test_run_step_promotion_baseexception_is_wrapped_and_prior_state_survives(
    workload: FashionMNISTWorkload,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    coordinator, channels, _ = _authenticated_step_coordinator(workload, tmp_path)
    prior = coordinator.committed_state
    result = _coordinator_result(coordinator, workload)
    failure = KeyboardInterrupt("promotion interrupted")

    def fail_promotion(
        owner: LocalStepCoordinator,
        committed: DistributedStepResult,
    ) -> DistributedStepResult:
        del owner, committed
        raise failure

    def report_commit(*args: object, **kwargs: Any) -> DistributedStepResult:
        del args
        kwargs["on_commit"](result)
        return result

    monkeypatch.setattr(LocalStepCoordinator, "_promote", fail_promotion)
    monkeypatch.setattr(local_cluster_module, "run_distributed_step", report_commit)
    with pytest.raises(LocalClusterProtocolError, match="promoted authoritatively") as caught:
        coordinator.run_step(channels)

    assert caught.value.__cause__ is failure
    assert coordinator.committed_state == prior
    assert coordinator.evidence().cleanup_complete


def test_run_step_validates_callbacks_before_starting_or_closing(
    workload: FashionMNISTWorkload,
    tmp_path: Path,
) -> None:
    coordinator, channels, channel = _authenticated_step_coordinator(workload, tmp_path)

    with pytest.raises(LocalClusterValidationError, match="on_prepared"):
        coordinator.run_step(channels, on_prepared=cast(Any, object()))
    with pytest.raises(LocalClusterValidationError, match="on_commit"):
        coordinator.run_step(channels, on_commit=cast(Any, object()))

    assert not cast(Any, coordinator)._step_started
    assert channel.close_calls == 0
    assert coordinator.close().cleanup_complete


def test_run_step_can_start_once_and_closed_state_wins_validation(
    workload: FashionMNISTWorkload,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    coordinator, channels, channel = _authenticated_step_coordinator(workload, tmp_path)
    result = _coordinator_result(coordinator, workload)
    run_calls = 0

    def report_commit(*args: object, **kwargs: Any) -> DistributedStepResult:
        nonlocal run_calls
        del args
        run_calls += 1
        kwargs["on_commit"](result)
        return result

    monkeypatch.setattr(local_cluster_module, "run_distributed_step", report_commit)
    assert coordinator.run_step(channels) == result

    with pytest.raises(LocalClusterValidationError, match="only one step"):
        coordinator.run_step(channels)
    assert channel.close_calls == 0
    assert coordinator.close().cleanup_complete
    with pytest.raises(LocalClusterValidationError, match="is closed"):
        coordinator.run_step(channels)
    assert run_calls == 1


@pytest.mark.parametrize("invalid_kind", ("scalar", "incomplete", "foreign"))
def test_run_step_rejects_channels_outside_exact_authenticated_order(
    workload: FashionMNISTWorkload,
    tmp_path: Path,
    invalid_kind: str,
) -> None:
    coordinator, channels, channel = _authenticated_step_coordinator(workload, tmp_path)
    if invalid_kind == "scalar":
        supplied: Any = "channel"
        message = "rank-ordered sequence"
    elif invalid_kind == "incomplete":
        supplied = ()
        message = "cover the authenticated"
    else:
        supplied = (object(),)
        message = "exact authenticated"

    with pytest.raises(LocalClusterValidationError, match=message):
        coordinator.run_step(supplied)

    assert channel.close_calls == 1
    assert coordinator.evidence().cleanup_complete
    assert channels == (channel,)
