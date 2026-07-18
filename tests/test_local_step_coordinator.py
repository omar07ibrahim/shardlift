from __future__ import annotations

import hashlib
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, cast

import pytest
from helpers.checkpoint_fixture import make_candidate, make_latest

import shardlift.local_cluster as local_cluster_module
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
    PreparedStepCandidate,
    StepEventCounts,
)
from shardlift.fashion_mnist import IMAGE_COLUMNS, IMAGE_ROWS, FashionMNISTSplit
from shardlift.ledger import DataLedger, LedgerCursor
from shardlift.local_cluster import (
    LocalClusterProtocolError,
    LocalClusterValidationError,
    LocalStepCoordinator,
)
from shardlift.messages import (
    ControlKind,
    ControlMessage,
    TensorChunkMessage,
    encode_control_message,
)
from shardlift.protocol import Envelope, MessageType, SessionFence
from shardlift.step_faults import StepFaultEmitter, StepFaultRole
from shardlift.transport import PeerCredentials
from shardlift.workload import FashionMNISTWorkload

RUN_ID = "a" * 64
SESSION_ID = "b" * 32
WORLD_SIZE = 3
TIMEOUT = 2.0
RUNTIME_DIRECTORY = Path("/home/ubuntu/gitcode/shardlift/.shardlift/lsc-tests")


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


def _copy_workload(workload: FashionMNISTWorkload) -> FashionMNISTWorkload:
    split = workload.split
    return FashionMNISTWorkload(
        FashionMNISTSplit(
            name=split.name,
            count=split.count,
            rows=split.rows,
            columns=split.columns,
            pixels=split.pixels,
            labels=split.labels,
        ),
        tuple(workload.sample_ids),
        run_seed=workload.run_seed,
        model_seed=workload.model_seed,
        source_commit=workload.source_commit,
        model_spec=workload.model_spec,
        adamw=workload.adamw,
    )


def _recovery_head(workload: FashionMNISTWorkload) -> VerifiedCheckpointHead:
    expectations = _expectations(workload)
    candidate = make_candidate(
        expectations,
        generation=0,
        cursor=LedgerCursor(1, 0),
        target_world_size=WORLD_SIZE,
        parameter_value=0.25,
        first_moment_value=0.125,
        second_moment_value=0.5,
        chunk_value_stride=0.001,
    )
    recovered = finalize_recovery(
        select_authority((candidate,), expectations, None),
        make_latest(candidate),
    )
    assert type(recovered) is VerifiedCheckpointHead
    return recovered


@dataclass(slots=True)
class _Environment:
    schema_sha256: str = ""
    events: list[str] = field(default_factory=list)
    restore_begins: dict[int, ControlMessage] = field(default_factory=dict)
    shutdown_messages: dict[int, ControlMessage] = field(default_factory=dict)
    channels: dict[int, _FakeChannel] = field(default_factory=dict)


class _FakeTransport:
    def __init__(self, peer: PeerCredentials) -> None:
        self.peer = peer
        self.closed = False

    def close(self) -> None:
        self.closed = True


class _FakeListener:
    def __init__(
        self,
        environment: _Environment,
        socket_path: Path,
        accepted_order: Sequence[PeerCredentials],
    ) -> None:
        self._environment = environment
        self.socket_path = socket_path
        self._accepted_order = list(accepted_order)
        self.accepted_transports: list[_FakeTransport] = []
        self.pending_snapshots: list[tuple[int, ...]] = []
        self._socket_device = 101
        self._socket_inode = 202
        self.closed = False
        self.path_cleanup_complete = False

    @property
    def cleanup_complete(self) -> bool:
        return self.closed and self.path_cleanup_complete

    @property
    def socket_device(self) -> int:
        return self._socket_device

    @property
    def socket_inode(self) -> int:
        return self._socket_inode

    def accept_from_pending(
        self,
        pending_peers: Sequence[PeerCredentials],
        *,
        fence: SessionFence,
        timeout_seconds: float,
    ) -> _FakeTransport:
        assert fence == SessionFence(RUN_ID, SESSION_ID, 0, WORLD_SIZE)
        assert timeout_seconds == TIMEOUT
        self.pending_snapshots.append(tuple(peer.pid for peer in pending_peers))
        peer = self._accepted_order.pop(0)
        assert peer in pending_peers
        self._environment.events.append(f"accept:{peer.pid}")
        transport = _FakeTransport(peer)
        self.accepted_transports.append(transport)
        return transport

    def close(self) -> None:
        if not self.closed:
            self._environment.events.append("listener:close")
        self.closed = True
        self.path_cleanup_complete = True


class _FakeChannel:
    def __init__(
        self,
        environment: _Environment,
        transport: _FakeTransport,
        *,
        run_id: str,
        session_id: str,
        membership_epoch: int,
        world_size: int,
        rank: int,
    ) -> None:
        self._environment = environment
        self._transport = transport
        self._envelope = Envelope(
            run_id=run_id,
            session_id=session_id,
            membership_epoch=membership_epoch,
            worker_id=f"worker-{rank:03d}",
            rank=rank,
            world_size=world_size,
            step=0,
        )
        self.rank = rank
        self._sent = 0
        self._received = 0
        self._closed = False
        self._first_received_envelope: Envelope | None = None
        environment.channels[rank] = self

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
        self._sent += 1
        self._environment.events.append(f"send:{self.rank}:{message_type.name}")
        if message_type is MessageType.RESTORE_BEGIN:
            assert step == 0
            self._environment.restore_begins[self.rank] = message
        elif message_type is MessageType.SHUTDOWN:
            self._environment.shutdown_messages[self.rank] = message

    def recv_control(
        self,
        message_type: MessageType,
        *,
        step: int,
        timeout_seconds: float | None = None,
    ) -> ControlMessage:
        assert timeout_seconds == TIMEOUT
        self._received += 1
        self._environment.events.append(f"recv:{self.rank}:{message_type.name}")
        if message_type is MessageType.HELLO:
            assert step == 0
            self._first_received_envelope = self._envelope
            return ControlMessage(
                ControlKind.HELLO,
                {
                    "model_schema_sha256": self._environment.schema_sha256,
                    "pid": self.peer.pid,
                    "uid": self.peer.uid,
                },
            )
        if message_type is MessageType.RESTORE_ACK:
            begin = self._environment.restore_begins[self.rank].body
            return ControlMessage(
                ControlKind.RESTORE_ACK,
                {
                    "global_step": begin["global_step"],
                    "logical_root": begin["logical_root"],
                    "model_root": begin["model_root"],
                    "owner_root": begin["owner_root"],
                    "source_commit_sha256": begin["source_commit_sha256"],
                    "source_generation": begin["source_generation"],
                    "source_manifest_sha256": begin["source_manifest_sha256"],
                },
            )
        if message_type is MessageType.SHUTDOWN:
            return self._environment.shutdown_messages[self.rank]
        raise AssertionError(f"unexpected receive: {message_type}")

    def send_tensor(
        self,
        message_type: MessageType,
        message: TensorChunkMessage,
        *,
        step: int,
        timeout_seconds: float | None = None,
    ) -> None:
        assert message_type is MessageType.RESTORE_CHUNK
        assert message.global_step == step
        assert timeout_seconds == TIMEOUT
        self._sent += 1
        self._environment.events.append(f"tensor:{self.rank}")

    def close(self) -> None:
        self._closed = True
        self._transport.close()


def _peers() -> tuple[PeerCredentials, ...]:
    return tuple(
        PeerCredentials(pid=41_000 + rank, uid=os.geteuid(), gid=os.getegid())
        for rank in range(WORLD_SIZE)
    )


def _install_fakes(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    accepted_order: Sequence[PeerCredentials],
) -> tuple[_Environment, _FakeListener]:
    del tmp_path
    environment = _Environment()
    listener = _FakeListener(
        environment,
        RUNTIME_DIRECTORY / f"{SESSION_ID}.sock",
        accepted_order,
    )

    class _ListenerFactory:
        @staticmethod
        def bind(
            runtime_directory: str | os.PathLike[str],
            socket_name: str,
            *,
            expected_uid: int,
            backlog: int,
        ) -> _FakeListener:
            assert Path(runtime_directory) == RUNTIME_DIRECTORY
            assert socket_name == f"{SESSION_ID}.sock"
            assert expected_uid == os.geteuid()
            assert backlog == WORLD_SIZE
            return listener

    def channel_factory(
        transport: object,
        *,
        run_id: str,
        session_id: str,
        membership_epoch: int,
        world_size: int,
        rank: int,
    ) -> _FakeChannel:
        assert type(transport) is _FakeTransport
        return _FakeChannel(
            environment,
            transport,
            run_id=run_id,
            session_id=session_id,
            membership_epoch=membership_epoch,
            world_size=world_size,
            rank=rank,
        )

    monkeypatch.setattr(local_cluster_module, "UnixFrameListener", _ListenerFactory)
    monkeypatch.setattr(local_cluster_module, "PeerChannel", channel_factory)
    return environment, listener


def _new_coordinator(
    workload: FashionMNISTWorkload,
    tmp_path: Path,
    *,
    recovery_head: VerifiedCheckpointHead | None = None,
) -> LocalStepCoordinator:
    del tmp_path
    return LocalStepCoordinator(
        workload,
        world_size=WORLD_SIZE,
        runtime_directory=RUNTIME_DIRECTORY,
        run_id=RUN_ID,
        session_id=SESSION_ID,
        timeout_seconds=TIMEOUT,
        recovery_head=recovery_head,
    )


def _accept(
    coordinator: LocalStepCoordinator,
    environment: _Environment,
    peers: Sequence[PeerCredentials],
) -> tuple[Any, ...]:
    advertisement = coordinator.bind()
    environment.schema_sha256 = advertisement.registry.model_schema_sha256
    roster = {2: peers[2], 0: peers[0], 1: peers[1]}
    return cast(tuple[Any, ...], coordinator.accept_roster(roster))


def _step_candidate_and_result(
    coordinator: LocalStepCoordinator,
    workload: FashionMNISTWorkload,
    *,
    logical_root: str = "4" * 64,
) -> tuple[PreparedStepCandidate, DistributedStepResult]:
    prior = coordinator.committed_state
    ledger = DataLedger(
        workload.sample_ids,
        run_seed=workload.run_seed,
        dataset_sha256=workload.dataset_sha256,
        config_sha256=workload.config_sha256,
    )
    next_cursor = ledger.plan(prior.cursor, world_size=WORLD_SIZE).next_cursor
    candidate = PreparedStepCandidate(
        global_step=prior.global_step + 1,
        next_cursor=next_cursor,
        states=prior.states,
        model_root="1" * 64,
        optimizer_root="2" * 64,
        training_root="3" * 64,
        logical_root=logical_root,
    )
    return candidate, DistributedStepResult(
        global_step=candidate.global_step,
        next_cursor=next_cursor,
        states=prior.states,
        model_chunks=prior.model_chunks,
        model_root=candidate.model_root,
        optimizer_root=candidate.optimizer_root,
        training_root=candidate.training_root,
        logical_root=candidate.logical_root,
        events=StepEventCounts(1, 3, 3, 84, 84, 84, 84, 3, 3, 3, 3),
        channel_bytes=tuple(ChannelByteDelta(rank, 1, 1) for rank in range(WORLD_SIZE)),
    )


def _run_fake_committed_step(
    monkeypatch: pytest.MonkeyPatch,
    coordinator: LocalStepCoordinator,
    channels: Sequence[object],
    workload: FashionMNISTWorkload,
) -> DistributedStepResult:
    _, result = _step_candidate_and_result(coordinator, workload)

    def fake_run(*args: object, **kwargs: object) -> DistributedStepResult:
        del args
        cast(Callable[[DistributedStepResult], None], kwargs["on_commit"])(result)
        return result

    monkeypatch.setattr(local_cluster_module, "run_distributed_step", fake_run)
    return coordinator.run_step(cast(Sequence[Any], channels))


def test_bind_configs_accept_reversed_roster_and_run_hooks(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    workload: FashionMNISTWorkload,
) -> None:
    peers = _peers()
    environment, listener = _install_fakes(
        monkeypatch,
        tmp_path,
        (peers[2], peers[0], peers[1]),
    )
    coordinator = _new_coordinator(workload, tmp_path)
    advertisement = coordinator.bind()
    environment.schema_sha256 = advertisement.registry.model_schema_sha256

    assert advertisement.socket_path == os.fspath(RUNTIME_DIRECTORY / f"{SESSION_ID}.sock")
    assert advertisement.fence == SessionFence(RUN_ID, SESSION_ID, 0, WORLD_SIZE)
    assert advertisement.prior_state == coordinator.committed_state
    assert advertisement.registry == coordinator.registry
    assert advertisement.registry is not coordinator.registry
    assert advertisement.socket_device == 101
    assert advertisement.socket_inode == 202
    assert not advertisement.restore_required
    configs = coordinator.worker_session_configs(coordinator_pid=advertisement.coordinator_pid)
    assert tuple(config.rank for config in configs) == (0, 1, 2)
    assert all(
        config.coordinator_pid == advertisement.coordinator_pid
        and config.socket_path == advertisement.socket_path
        and not config.restore_required
        for config in configs
    )
    with pytest.raises(LocalClusterValidationError, match="advertised"):
        coordinator.worker_session_config(
            0,
            coordinator_pid=advertisement.coordinator_pid + 1,
        )

    channels = coordinator.accept_roster({2: peers[2], 0: peers[0], 1: peers[1]})
    assert tuple(cast(_FakeChannel, channel).rank for channel in channels) == (0, 1, 2)
    assert tuple(listener.pending_snapshots) == (
        (peers[0].pid, peers[1].pid, peers[2].pid),
        (peers[0].pid, peers[1].pid),
        (peers[1].pid,),
    )
    first_welcome = environment.events.index("send:0:WELCOME")
    assert environment.events.index("listener:close") < environment.events.index("recv:0:HELLO")
    assert [event for event in environment.events if event.endswith(":HELLO")] == [
        "recv:0:HELLO",
        "recv:1:HELLO",
        "recv:2:HELLO",
    ]
    assert all(
        environment.events.index(f"recv:{rank}:HELLO") < first_welcome for rank in range(WORLD_SIZE)
    )
    assert listener.cleanup_complete

    prior = coordinator.committed_state
    ledger = DataLedger(
        workload.sample_ids,
        run_seed=workload.run_seed,
        dataset_sha256=workload.dataset_sha256,
        config_sha256=workload.config_sha256,
    )
    next_cursor = ledger.plan(prior.cursor, world_size=WORLD_SIZE).next_cursor
    candidate = PreparedStepCandidate(
        global_step=1,
        next_cursor=next_cursor,
        states=prior.states,
        model_root="1" * 64,
        optimizer_root="2" * 64,
        training_root="3" * 64,
        logical_root="4" * 64,
    )
    result = DistributedStepResult(
        global_step=1,
        next_cursor=next_cursor,
        states=prior.states,
        model_chunks=prior.model_chunks,
        model_root=candidate.model_root,
        optimizer_root=candidate.optimizer_root,
        training_root=candidate.training_root,
        logical_root=candidate.logical_root,
        events=StepEventCounts(1, 3, 3, 84, 84, 84, 84, 3, 3, 3, 3),
        channel_bytes=tuple(ChannelByteDelta(rank, 1, 1) for rank in range(WORLD_SIZE)),
    )
    emitter = StepFaultEmitter(
        run_id=RUN_ID,
        session_id=SESSION_ID,
        membership_epoch=0,
        world_size=WORLD_SIZE,
        role=StepFaultRole.COORDINATOR,
        rank=None,
    )
    observed_hooks: list[object] = []

    def fake_run(*args: object, **kwargs: object) -> DistributedStepResult:
        assert args[0] == channels
        assert kwargs["step_fault_emitter"] is emitter
        cast(Callable[[PreparedStepCandidate], None], kwargs["on_prepared"])(candidate)
        cast(Callable[[DistributedStepResult], None], kwargs["on_commit"])(result)
        return result

    monkeypatch.setattr(local_cluster_module, "run_distributed_step", fake_run)
    observed = coordinator.run_step(
        channels,
        on_prepared=observed_hooks.append,
        on_commit=observed_hooks.append,
        step_fault_emitter=emitter,
    )
    assert observed == result
    assert observed is not result
    assert observed_hooks == [candidate, result]
    assert coordinator.committed_state.logical_root == result.logical_root

    coordinator.shutdown(channels, step=result.global_step)
    evidence = coordinator.close()
    assert evidence.roster_authenticated
    assert evidence.acceptance_complete
    assert evidence.cleanup_complete
    assert tuple(worker.rank for worker in evidence.workers) == (0, 1, 2)
    assert tuple(worker.peer_pid for worker in evidence.workers) == tuple(
        peer.pid for peer in peers
    )
    assert tuple(worker.hello_control_sha256 for worker in evidence.workers) == tuple(
        hashlib.sha256(
            encode_control_message(
                ControlMessage(
                    ControlKind.HELLO,
                    {
                        "model_schema_sha256": environment.schema_sha256,
                        "pid": peer.pid,
                        "uid": peer.uid,
                    },
                )
            )
        ).hexdigest()
        for peer in peers
    )
    assert not evidence.cleanup_errors


def test_shutdown_before_commit_fails_closed_without_sending(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    workload: FashionMNISTWorkload,
) -> None:
    peers = _peers()
    environment, _ = _install_fakes(monkeypatch, tmp_path, peers)
    coordinator = _new_coordinator(workload, tmp_path)
    channels = _accept(coordinator, environment, peers)
    with pytest.raises(LocalClusterValidationError, match="committed step"):
        coordinator.shutdown(channels, step=coordinator.committed_state.global_step)
    assert not any(event.endswith(":SHUTDOWN") for event in environment.events)
    assert coordinator.evidence().cleanup_complete


def test_shutdown_exchange_can_begin_only_once(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    workload: FashionMNISTWorkload,
) -> None:
    peers = _peers()
    environment, _ = _install_fakes(monkeypatch, tmp_path, peers)
    coordinator = _new_coordinator(workload, tmp_path)
    channels = _accept(coordinator, environment, peers)
    result = _run_fake_committed_step(monkeypatch, coordinator, channels, workload)
    coordinator.shutdown(channels, step=result.global_step)
    first_exchange = tuple(event for event in environment.events if event.endswith(":SHUTDOWN"))
    assert len(first_exchange) == WORLD_SIZE * 2
    with pytest.raises(LocalClusterValidationError, match="only once"):
        coordinator.shutdown(channels, step=result.global_step)
    assert (
        tuple(event for event in environment.events if event.endswith(":SHUTDOWN"))
        == first_exchange
    )
    assert coordinator.evidence().cleanup_complete


def test_partial_shutdown_send_preserves_baseexception_and_closes_every_channel(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    workload: FashionMNISTWorkload,
) -> None:
    peers = _peers()
    environment, _ = _install_fakes(monkeypatch, tmp_path, peers)
    coordinator = _new_coordinator(workload, tmp_path)
    channels = _accept(coordinator, environment, peers)
    result = _run_fake_committed_step(monkeypatch, coordinator, channels, workload)
    original_send = _FakeChannel.send_control

    def interrupt_second_send(
        channel: _FakeChannel,
        message_type: MessageType,
        message: ControlMessage,
        *,
        step: int,
        timeout_seconds: float | None = None,
    ) -> None:
        if message_type is MessageType.SHUTDOWN and channel.rank == 1:
            raise KeyboardInterrupt("shutdown send interrupted")
        original_send(
            channel,
            message_type,
            message,
            step=step,
            timeout_seconds=timeout_seconds,
        )

    monkeypatch.setattr(_FakeChannel, "send_control", interrupt_second_send)
    with pytest.raises(KeyboardInterrupt, match="shutdown send interrupted"):
        coordinator.shutdown(channels, step=result.global_step)
    shutdown_events = tuple(event for event in environment.events if event.endswith(":SHUTDOWN"))
    assert shutdown_events == ("send:0:SHUTDOWN",)
    evidence = coordinator.evidence()
    assert evidence.cleanup_complete
    assert all(worker.channel_closed for worker in evidence.workers)


def test_wrong_shutdown_echo_fails_closed_after_one_exchange(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    workload: FashionMNISTWorkload,
) -> None:
    peers = _peers()
    environment, _ = _install_fakes(monkeypatch, tmp_path, peers)
    coordinator = _new_coordinator(workload, tmp_path)
    channels = _accept(coordinator, environment, peers)
    result = _run_fake_committed_step(monkeypatch, coordinator, channels, workload)
    original_receive = _FakeChannel.recv_control

    def wrong_second_echo(
        channel: _FakeChannel,
        message_type: MessageType,
        *,
        step: int,
        timeout_seconds: float | None = None,
    ) -> ControlMessage:
        message = original_receive(
            channel,
            message_type,
            step=step,
            timeout_seconds=timeout_seconds,
        )
        if message_type is MessageType.SHUTDOWN and channel.rank == 1:
            return ControlMessage(ControlKind.SHUTDOWN, {"reason": "wrong"})
        return message

    monkeypatch.setattr(_FakeChannel, "recv_control", wrong_second_echo)
    with pytest.raises(LocalClusterProtocolError, match="echo SHUTDOWN"):
        coordinator.shutdown(channels, step=result.global_step)
    shutdown_events = tuple(event for event in environment.events if event.endswith(":SHUTDOWN"))
    assert shutdown_events == (
        "send:0:SHUTDOWN",
        "send:1:SHUTDOWN",
        "send:2:SHUTDOWN",
        "recv:0:SHUTDOWN",
        "recv:1:SHUTDOWN",
    )
    assert coordinator.evidence().cleanup_complete


@pytest.mark.parametrize(
    "invalid_kind",
    ["noncontiguous", "duplicate-pid", "invalid-peer", "non-dict"],
)
def test_invalid_roster_fails_closed_and_cleans_listener(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    workload: FashionMNISTWorkload,
    invalid_kind: str,
) -> None:
    peers = _peers()
    environment, listener = _install_fakes(monkeypatch, tmp_path, ())
    coordinator = _new_coordinator(workload, tmp_path)
    advertisement = coordinator.bind()
    environment.schema_sha256 = advertisement.registry.model_schema_sha256
    roster: object
    if invalid_kind == "noncontiguous":
        roster = {0: peers[0], 1: peers[1], 3: peers[2]}
    elif invalid_kind == "duplicate-pid":
        roster = {
            0: peers[0],
            1: PeerCredentials(peers[0].pid, peers[1].uid, peers[1].gid),
            2: peers[2],
        }
    elif invalid_kind == "invalid-peer":
        invalid_peer = PeerCredentials(peers[1].pid, peers[1].uid, peers[1].gid)
        object.__setattr__(invalid_peer, "pid", 0)
        roster = {0: peers[0], 1: invalid_peer, 2: peers[2]}
    else:
        roster = cast(Mapping[int, PeerCredentials], {rank: peers[rank] for rank in range(3)})

        class _Roster(dict[int, PeerCredentials]):
            pass

        roster = _Roster(roster)

    with pytest.raises(LocalClusterValidationError):
        coordinator.accept_roster(cast(Mapping[int, PeerCredentials], roster))
    assert listener.cleanup_complete
    assert not listener.pending_snapshots
    assert coordinator.evidence().cleanup_complete
    with pytest.raises(LocalClusterValidationError, match="closed"):
        coordinator.accept_roster({rank: peers[rank] for rank in range(WORLD_SIZE)})


def test_recovery_broadcasts_all_begin_frames_before_any_bulk_payload(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    workload: FashionMNISTWorkload,
) -> None:
    peers = _peers()
    environment, listener = _install_fakes(
        monkeypatch,
        tmp_path,
        (peers[1], peers[2], peers[0]),
    )
    coordinator = _new_coordinator(
        workload,
        tmp_path,
        recovery_head=_recovery_head(workload),
    )
    channels = _accept(coordinator, environment, peers)

    begin_indices = [
        environment.events.index(f"send:{rank}:RESTORE_BEGIN") for rank in range(WORLD_SIZE)
    ]
    first_tensor = next(
        index for index, event in enumerate(environment.events) if event.startswith("tensor:")
    )
    last_tensor = max(
        index for index, event in enumerate(environment.events) if event.startswith("tensor:")
    )
    ack_indices = [
        environment.events.index(f"recv:{rank}:RESTORE_ACK") for rank in range(WORLD_SIZE)
    ]
    assert max(begin_indices) < first_tensor
    assert last_tensor < min(ack_indices)
    assert tuple(environment.restore_begins) == (0, 1, 2)
    assert listener.cleanup_complete
    assert all(
        cast(_FakeChannel, channel).peer == peers[rank] for rank, channel in enumerate(channels)
    )
    assert coordinator.close().cleanup_complete


def test_handshake_base_exception_closes_listener_and_every_accepted_channel(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    workload: FashionMNISTWorkload,
) -> None:
    peers = _peers()
    environment, listener = _install_fakes(monkeypatch, tmp_path, peers)
    coordinator = _new_coordinator(workload, tmp_path)
    advertisement = coordinator.bind()
    environment.schema_sha256 = advertisement.registry.model_schema_sha256
    original_receive = _FakeChannel.recv_control

    def interrupted_receive(
        channel: _FakeChannel,
        message_type: MessageType,
        *,
        step: int,
        timeout_seconds: float | None = None,
    ) -> ControlMessage:
        if message_type is MessageType.HELLO and channel.rank == 1:
            raise KeyboardInterrupt
        return original_receive(
            channel,
            message_type,
            step=step,
            timeout_seconds=timeout_seconds,
        )

    monkeypatch.setattr(_FakeChannel, "recv_control", interrupted_receive)
    with pytest.raises(KeyboardInterrupt):
        coordinator.accept_roster({rank: peers[rank] for rank in range(WORLD_SIZE)})
    evidence = coordinator.evidence()
    assert listener.cleanup_complete
    assert evidence.cleanup_complete
    assert len(evidence.workers) == WORLD_SIZE
    assert all(worker.channel_closed for worker in evidence.workers)


def test_routine_listener_close_preserves_cancellation_and_sends_no_protocol(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    workload: FashionMNISTWorkload,
) -> None:
    peers = _peers()
    environment, listener = _install_fakes(monkeypatch, tmp_path, peers)
    coordinator = _new_coordinator(workload, tmp_path)
    advertisement = coordinator.bind()
    environment.schema_sha256 = advertisement.registry.model_schema_sha256
    original_close = listener.close
    close_calls = 0

    def interrupt_first_close() -> None:
        nonlocal close_calls
        close_calls += 1
        if close_calls == 1:
            raise KeyboardInterrupt("listener cancellation")
        original_close()

    monkeypatch.setattr(listener, "close", interrupt_first_close)
    with pytest.raises(KeyboardInterrupt, match="listener cancellation"):
        coordinator.accept_roster({rank: peers[rank] for rank in range(WORLD_SIZE)})
    assert not any(event.endswith(":HELLO") for event in environment.events)
    assert not any(event.endswith(":WELCOME") for event in environment.events)
    evidence = coordinator.evidence()
    assert evidence.cleanup_complete
    assert all(worker.channel_closed for worker in evidence.workers)
    assert any("listener.close: KeyboardInterrupt" in error for error in evidence.cleanup_errors)


def test_corrupt_unauthenticated_channel_evidence_cannot_replace_primary_or_abort_cleanup(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    workload: FashionMNISTWorkload,
) -> None:
    peers = _peers()
    environment, listener = _install_fakes(monkeypatch, tmp_path, peers)
    coordinator = _new_coordinator(workload, tmp_path)
    advertisement = coordinator.bind()
    environment.schema_sha256 = advertisement.registry.model_schema_sha256
    original_receive = _FakeChannel.recv_control

    def corrupt_then_fail(
        channel: _FakeChannel,
        message_type: MessageType,
        *,
        step: int,
        timeout_seconds: float | None = None,
    ) -> ControlMessage:
        if message_type is MessageType.HELLO and channel.rank == 0:
            corrupted_envelope = Envelope(
                run_id=RUN_ID,
                session_id=SESSION_ID,
                membership_epoch=0,
                worker_id="worker-000",
                rank=0,
                world_size=WORLD_SIZE,
                step=0,
            )
            object.__setattr__(corrupted_envelope, "rank", -1)
            channel._first_received_envelope = corrupted_envelope
            corrupted_peer = PeerCredentials(
                pid=peers[0].pid,
                uid=peers[0].uid,
                gid=peers[0].gid,
            )
            object.__delattr__(corrupted_peer, "gid")
            channel._transport.peer = corrupted_peer
            raise RuntimeError("primary HELLO failure")
        return original_receive(
            channel,
            message_type,
            step=step,
            timeout_seconds=timeout_seconds,
        )

    monkeypatch.setattr(_FakeChannel, "recv_control", corrupt_then_fail)
    with pytest.raises(RuntimeError, match="primary HELLO failure"):
        coordinator.accept_roster({rank: peers[rank] for rank in range(WORLD_SIZE)})
    evidence = coordinator.evidence()
    assert listener.cleanup_complete
    assert evidence.cleanup_complete
    assert len(evidence.workers) == WORLD_SIZE
    assert all(worker.channel_closed for worker in evidence.workers)
    assert any("peer@cleanup" in error for error in evidence.cleanup_errors)
    assert any("hello_envelope@cleanup" in error for error in evidence.cleanup_errors)


@pytest.mark.parametrize("identity_getter", ["getpid", "geteuid", "getegid"])
def test_identity_drift_after_blocking_accept_fails_before_hello(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    workload: FashionMNISTWorkload,
    identity_getter: str,
) -> None:
    peers = _peers()
    environment, listener = _install_fakes(monkeypatch, tmp_path, peers)
    coordinator = _new_coordinator(workload, tmp_path)
    advertisement = coordinator.bind()
    environment.schema_sha256 = advertisement.registry.model_schema_sha256
    original_accept = listener.accept_from_pending
    original_identity = cast(Callable[[], int], getattr(os, identity_getter))
    drifted = False

    def accept_and_drift(
        pending_peers: Sequence[PeerCredentials],
        *,
        fence: SessionFence,
        timeout_seconds: float,
    ) -> _FakeTransport:
        nonlocal drifted
        transport = original_accept(
            pending_peers,
            fence=fence,
            timeout_seconds=timeout_seconds,
        )
        if len(listener.accepted_transports) == WORLD_SIZE:
            drifted = True
        return transport

    monkeypatch.setattr(listener, "accept_from_pending", accept_and_drift)
    monkeypatch.setattr(
        os,
        identity_getter,
        lambda: original_identity() + int(drifted),
    )
    with pytest.raises(LocalClusterValidationError, match="differs"):
        coordinator.accept_roster({rank: peers[rank] for rank in range(WORLD_SIZE)})
    assert not any(event.endswith(":HELLO") for event in environment.events)
    assert not any(event.endswith(":WELCOME") for event in environment.events)
    assert all(transport.closed for transport in listener.accepted_transports)
    assert coordinator.evidence().cleanup_complete


def test_workload_is_rebuilt_exactly_and_owned_after_construction(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    workload: FashionMNISTWorkload,
) -> None:
    corrupted = _copy_workload(workload)
    object.__setattr__(
        corrupted.split,
        "labels",
        bytes([9]) + corrupted.split.labels[1:],
    )
    with pytest.raises(LocalClusterValidationError, match="independent rebuild"):
        _new_coordinator(corrupted, tmp_path)

    source = _copy_workload(workload)
    expected = _copy_workload(source)
    peers = _peers()
    environment, _ = _install_fakes(monkeypatch, tmp_path, peers)
    coordinator = _new_coordinator(source, tmp_path)
    object.__setattr__(source, "model_seed", 999)
    object.__setattr__(source, "sample_ids", tuple(reversed(source.sample_ids)))
    object.__setattr__(source, "_config_sha256", "f" * 64)
    advertisement = coordinator.bind()
    environment.schema_sha256 = advertisement.registry.model_schema_sha256
    configs = coordinator.worker_session_configs(coordinator_pid=advertisement.coordinator_pid)
    assert all(config.model_seed == expected.model_seed for config in configs)
    channels = coordinator.accept_roster({rank: peers[rank] for rank in range(WORLD_SIZE)})
    _, result = _step_candidate_and_result(coordinator, expected)

    def fake_run(*args: object, **kwargs: object) -> DistributedStepResult:
        del args
        assert kwargs["config_sha256"] == expected.config_sha256
        assert kwargs["dataset_sha256"] == expected.dataset_sha256
        cast(Callable[[DistributedStepResult], None], kwargs["on_commit"])(result)
        return result

    monkeypatch.setattr(local_cluster_module, "run_distributed_step", fake_run)
    assert coordinator.run_step(channels) == result
    assert coordinator.close().cleanup_complete


def test_exported_state_identity_registry_and_advertisement_are_detached(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    workload: FashionMNISTWorkload,
) -> None:
    peers = _peers()
    environment, _ = _install_fakes(monkeypatch, tmp_path, peers)
    coordinator = _new_coordinator(workload, tmp_path)
    assert not coordinator.evidence().cleanup_complete

    state = coordinator.committed_state
    fence = coordinator.fence
    registry = coordinator.registry
    expected_root = state.logical_root
    expected_run_id = fence.run_id
    expected_chunk_id = registry.chunks[0].chunk_id
    object.__setattr__(state, "logical_root", "f" * 64)
    object.__setattr__(state.cursor, "epoch", 999)
    object.__setattr__(state.states[0], "step", 999)
    object.__setattr__(fence, "run_id", "f" * 64)
    object.__setattr__(registry.chunks[0], "chunk_id", "f" * 64)
    assert coordinator.committed_state.logical_root == expected_root
    assert coordinator.committed_state.cursor.epoch == 0
    assert coordinator.committed_state.states[0].step == 0
    assert coordinator.fence.run_id == expected_run_id
    assert coordinator.registry.chunks[0].chunk_id == expected_chunk_id

    advertisement = coordinator.bind()
    environment.schema_sha256 = advertisement.registry.model_schema_sha256
    owner_pid = advertisement.coordinator_pid
    socket_path = advertisement.socket_path
    object.__setattr__(advertisement, "coordinator_pid", owner_pid + 1)
    object.__setattr__(advertisement, "socket_path", "/tmp/attacker.sock")
    object.__setattr__(advertisement.fence, "run_id", "e" * 64)
    object.__setattr__(advertisement.prior_state, "logical_root", "e" * 64)
    object.__setattr__(advertisement.registry.chunks[0], "chunk_id", "e" * 64)
    config = coordinator.worker_session_config(0, coordinator_pid=owner_pid)
    assert config.coordinator_pid == owner_pid
    assert config.socket_path == socket_path
    channels = coordinator.accept_roster({rank: peers[rank] for rank in range(WORLD_SIZE)})
    assert len(channels) == WORLD_SIZE
    assert coordinator.close().cleanup_complete


def test_bind_tracks_listener_before_accessor_failure_and_preserves_cleanup_error(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    workload: FashionMNISTWorkload,
) -> None:
    environment, listener = _install_fakes(monkeypatch, tmp_path, ())
    del environment
    coordinator = _new_coordinator(workload, tmp_path)
    close_calls = 0
    original_close = _FakeListener.close

    def flaky_close(value: _FakeListener) -> None:
        nonlocal close_calls
        close_calls += 1
        if close_calls == 1:
            raise SystemExit("cleanup interruption")
        original_close(value)

    def broken_inode(value: _FakeListener) -> int:
        del value
        raise RuntimeError("inode accessor failed")

    monkeypatch.setattr(_FakeListener, "close", flaky_close)
    monkeypatch.setattr(_FakeListener, "socket_inode", property(broken_inode))
    with pytest.raises(RuntimeError, match="inode accessor failed"):
        coordinator.bind()
    evidence = coordinator.evidence()
    assert listener.cleanup_complete
    assert evidence.listener_created
    assert evidence.cleanup_complete
    assert any("listener.close: SystemExit" in error for error in evidence.cleanup_errors)
    assert coordinator.close() == evidence


def test_inflight_transport_constructor_failure_is_closed_without_replacing_primary(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    workload: FashionMNISTWorkload,
) -> None:
    peers = _peers()
    environment, listener = _install_fakes(monkeypatch, tmp_path, peers)
    coordinator = _new_coordinator(workload, tmp_path)
    advertisement = coordinator.bind()
    environment.schema_sha256 = advertisement.registry.model_schema_sha256

    def interrupted_channel(*args: object, **kwargs: object) -> None:
        del args, kwargs
        raise KeyboardInterrupt

    monkeypatch.setattr(local_cluster_module, "PeerChannel", interrupted_channel)
    with pytest.raises(KeyboardInterrupt):
        coordinator.accept_roster({rank: peers[rank] for rank in range(WORLD_SIZE)})
    assert len(listener.accepted_transports) == 1
    assert listener.accepted_transports[0].closed
    evidence = coordinator.evidence()
    assert evidence.inflight_transport_present
    assert evidence.inflight_transport_closed is True
    assert evidence.cleanup_complete


def test_inflight_peer_and_close_base_exceptions_preserve_primary_and_evidence(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    workload: FashionMNISTWorkload,
) -> None:
    peers = _peers()
    environment, _ = _install_fakes(monkeypatch, tmp_path, peers)
    coordinator = _new_coordinator(workload, tmp_path)
    advertisement = coordinator.bind()
    environment.schema_sha256 = advertisement.registry.model_schema_sha256

    class _BrokenTransport:
        def __init__(self) -> None:
            self.closed = False
            self.close_calls = 0

        @property
        def peer(self) -> PeerCredentials:
            raise RuntimeError("peer getter failed")

        def close(self) -> None:
            self.close_calls += 1
            if self.close_calls == 1:
                raise SystemExit("first close failed")
            self.closed = True

    broken = _BrokenTransport()

    def broken_accept(
        listener: _FakeListener,
        pending_peers: Sequence[PeerCredentials],
        *,
        fence: SessionFence,
        timeout_seconds: float,
    ) -> object:
        del listener, pending_peers, fence, timeout_seconds
        return broken

    monkeypatch.setattr(_FakeListener, "accept_from_pending", broken_accept)
    with pytest.raises(RuntimeError, match="peer getter failed"):
        coordinator.accept_roster({rank: peers[rank] for rank in range(WORLD_SIZE)})
    evidence = coordinator.evidence()
    assert broken.closed
    assert evidence.inflight_transport_present
    assert evidence.inflight_transport_closed is True
    assert evidence.cleanup_complete
    assert any("inflight_transport.peer" in error for error in evidence.cleanup_errors)
    assert any("inflight_transport.close: SystemExit" in error for error in evidence.cleanup_errors)


def test_evidence_is_deep_stable_and_live_getter_failures_never_escape(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    workload: FashionMNISTWorkload,
) -> None:
    peers = _peers()
    environment, _ = _install_fakes(monkeypatch, tmp_path, peers)
    coordinator = _new_coordinator(workload, tmp_path)
    channels = _accept(coordinator, environment, peers)
    before = coordinator.evidence()
    assert not before.cleanup_complete
    assert not before.cleanup_errors

    def broken_counter(value: _FakeChannel) -> int:
        del value
        raise KeyboardInterrupt

    def broken_closed(value: _FakeChannel) -> bool:
        del value
        raise SystemExit("closed getter failed")

    monkeypatch.setattr(_FakeChannel, "sent_frame_bytes", property(broken_counter))
    monkeypatch.setattr(_FakeChannel, "received_frame_bytes", property(broken_counter))
    monkeypatch.setattr(_FakeChannel, "closed", property(broken_closed))
    assert coordinator.evidence() == before
    final = coordinator.close()
    assert not final.cleanup_complete
    assert 1 <= len(final.cleanup_errors) <= 64
    assert any("sent_frame_bytes@cleanup" in error for error in final.cleanup_errors)
    assert any("received_frame_bytes@cleanup" in error for error in final.cleanup_errors)
    assert any("closed@cleanup" in error for error in final.cleanup_errors)
    assert coordinator.close() == final
    assert coordinator.evidence() == final
    exported_envelope = final.workers[0].hello_envelope
    assert exported_envelope is not None
    object.__setattr__(final, "acceptance_complete", False)
    object.__setattr__(final.workers[0], "hello_control_sha256", "f" * 64)
    object.__setattr__(exported_envelope, "run_id", "f" * 64)
    stable = coordinator.evidence()
    assert stable.acceptance_complete
    assert stable.workers[0].hello_envelope is not None
    assert stable.workers[0].hello_envelope.run_id == RUN_ID
    assert stable.workers[0].hello_control_sha256 != "f" * 64
    assert tuple(cast(_FakeChannel, channel).rank for channel in channels) == (0, 1, 2)


def test_cleanup_errors_escape_lone_surrogates_before_export(
    tmp_path: Path,
    workload: FashionMNISTWorkload,
) -> None:
    coordinator = _new_coordinator(workload, tmp_path)
    coordinator._record_cleanup_error("probe", RuntimeError("bad \ud800 value"))

    error = coordinator.evidence().cleanup_errors[0]

    assert "bad \\ud800 value" in error
    assert error.encode("utf-8").decode("utf-8") == error


def test_cleanup_byte_evidence_is_monotonic_under_regressing_live_counters(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    workload: FashionMNISTWorkload,
) -> None:
    peers = _peers()
    environment, _ = _install_fakes(monkeypatch, tmp_path, peers)
    coordinator = _new_coordinator(workload, tmp_path)
    original_receive = _FakeChannel.recv_control

    def receive_with_existing_sent_bytes(
        channel: _FakeChannel,
        message_type: MessageType,
        *,
        step: int,
        timeout_seconds: float | None = None,
    ) -> ControlMessage:
        if message_type is MessageType.HELLO:
            channel._sent = 5
        return original_receive(
            channel,
            message_type,
            step=step,
            timeout_seconds=timeout_seconds,
        )

    monkeypatch.setattr(_FakeChannel, "recv_control", receive_with_existing_sent_bytes)
    _accept(coordinator, environment, peers)
    before = coordinator.evidence()
    assert all(worker.sent_frame_bytes is not None for worker in before.workers)
    assert all(worker.received_frame_bytes is not None for worker in before.workers)

    monkeypatch.setattr(_FakeChannel, "sent_frame_bytes", property(lambda value: 0))
    monkeypatch.setattr(_FakeChannel, "received_frame_bytes", property(lambda value: 0))
    final = coordinator.close()
    assert tuple(worker.sent_frame_bytes for worker in final.workers) == tuple(
        worker.sent_frame_bytes for worker in before.workers
    )
    assert tuple(worker.received_frame_bytes for worker in final.workers) == tuple(
        worker.received_frame_bytes for worker in before.workers
    )
    assert final.cleanup_complete
    assert any(
        "sent frame byte evidence cannot decrease" in error for error in final.cleanup_errors
    )
    assert any(
        "received frame byte evidence cannot decrease" in error for error in final.cleanup_errors
    )


def test_cleanup_error_registry_is_bounded_and_reports_truncation(
    tmp_path: Path,
    workload: FashionMNISTWorkload,
) -> None:
    coordinator = _new_coordinator(workload, tmp_path)
    for index in range(80):
        coordinator._record_cleanup_error(
            f"synthetic cleanup {index}",
            RuntimeError("bounded"),
        )
    evidence = coordinator.evidence()
    assert len(evidence.cleanup_errors) == 64
    assert evidence.cleanup_errors_truncated
    assert not evidence.cleanup_complete


@pytest.mark.parametrize(
    ("exception_type", "message"),
    [
        (RuntimeError, "callback runtime failure"),
        (KeyboardInterrupt, "callback interrupt"),
        (SystemExit, "callback exit"),
    ],
)
def test_on_commit_base_exception_surfaces_after_isolated_promotion(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    workload: FashionMNISTWorkload,
    exception_type: type[BaseException],
    message: str,
) -> None:
    peers = _peers()
    environment, _ = _install_fakes(monkeypatch, tmp_path, peers)
    coordinator = _new_coordinator(workload, tmp_path)
    channels = _accept(coordinator, environment, peers)
    _, result = _step_candidate_and_result(coordinator, workload)
    callback_values: list[DistributedStepResult] = []

    def fake_run(*args: object, **kwargs: object) -> DistributedStepResult:
        del args
        cast(Callable[[DistributedStepResult], None], kwargs["on_commit"])(result)
        return result

    def fail_after_mutation(value: DistributedStepResult) -> None:
        callback_values.append(value)
        object.__setattr__(value, "logical_root", "f" * 64)
        object.__setattr__(value.next_cursor, "epoch", 999)
        raise exception_type(message)

    monkeypatch.setattr(local_cluster_module, "run_distributed_step", fake_run)
    with pytest.raises(exception_type, match=message):
        coordinator.run_step(channels, on_commit=fail_after_mutation)
    assert callback_values[0] is not result
    assert result.logical_root == "4" * 64
    assert coordinator.committed_state.logical_root == result.logical_root
    assert coordinator.committed_state.cursor == result.next_cursor
    assert coordinator.evidence().cleanup_complete


@pytest.mark.parametrize(
    "failure",
    [
        RuntimeError("precommit failure"),
        DistributedCommitUncertainError("commit delivery uncertain"),
    ],
    ids=["precommit", "uncertain"],
)
def test_failure_before_authoritative_commit_preserves_deep_prior_state(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    workload: FashionMNISTWorkload,
    failure: BaseException,
) -> None:
    peers = _peers()
    environment, _ = _install_fakes(monkeypatch, tmp_path, peers)
    coordinator = _new_coordinator(workload, tmp_path)
    channels = _accept(coordinator, environment, peers)
    prior = coordinator.committed_state

    def fake_run(*args: object, **kwargs: object) -> DistributedStepResult:
        del args, kwargs
        raise failure

    monkeypatch.setattr(local_cluster_module, "run_distributed_step", fake_run)
    with pytest.raises(type(failure), match=str(failure)):
        coordinator.run_step(channels)
    observed = coordinator.committed_state
    assert observed == prior
    assert observed is not prior
    assert observed.cursor is not prior.cursor
    assert observed.states[0] is not prior.states[0]
    assert observed.model_chunks[0] is not prior.model_chunks[0]
    assert coordinator.evidence().cleanup_complete


def test_mismatched_returned_result_is_postcommit_failure_without_repromotion(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    workload: FashionMNISTWorkload,
) -> None:
    peers = _peers()
    environment, _ = _install_fakes(monkeypatch, tmp_path, peers)
    coordinator = _new_coordinator(workload, tmp_path)
    channels = _accept(coordinator, environment, peers)
    _, committed = _step_candidate_and_result(coordinator, workload)
    _, mismatched = _step_candidate_and_result(
        coordinator,
        workload,
        logical_root="e" * 64,
    )

    def fake_run(*args: object, **kwargs: object) -> DistributedStepResult:
        del args
        cast(Callable[[DistributedStepResult], None], kwargs["on_commit"])(committed)
        return mismatched

    monkeypatch.setattr(local_cluster_module, "run_distributed_step", fake_run)
    with pytest.raises(LocalClusterProtocolError, match="differs from the promoted"):
        coordinator.run_step(channels)
    assert coordinator.committed_state.logical_root == committed.logical_root
    assert coordinator.evidence().cleanup_complete


def test_returned_channel_telemetry_may_enrich_the_promoted_commit(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    workload: FashionMNISTWorkload,
) -> None:
    peers = _peers()
    environment, _ = _install_fakes(monkeypatch, tmp_path, peers)
    coordinator = _new_coordinator(workload, tmp_path)
    channels = _accept(coordinator, environment, peers)
    _, returned = _step_candidate_and_result(coordinator, workload)
    staged = replace(
        returned,
        channel_bytes=tuple(ChannelByteDelta(rank, None, None) for rank in range(WORLD_SIZE)),
    )

    def fake_run(*args: object, **kwargs: object) -> DistributedStepResult:
        del args
        cast(Callable[[DistributedStepResult], None], kwargs["on_commit"])(staged)
        return returned

    monkeypatch.setattr(local_cluster_module, "run_distributed_step", fake_run)
    observed = coordinator.run_step(channels)
    assert observed == returned
    assert observed.channel_bytes != staged.channel_bytes
    assert coordinator.committed_state.logical_root == staged.logical_root
    object.__setattr__(observed, "logical_root", "f" * 64)
    object.__setattr__(observed.next_cursor, "epoch", 999)
    assert coordinator.committed_state.logical_root == staged.logical_root
    assert coordinator.committed_state.cursor == staged.next_cursor
    assert coordinator.close().cleanup_complete


def test_wrong_hello_sends_zero_welcomes_and_does_not_authenticate_roster(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    workload: FashionMNISTWorkload,
) -> None:
    peers = _peers()
    environment, _ = _install_fakes(monkeypatch, tmp_path, peers)
    coordinator = _new_coordinator(workload, tmp_path)
    advertisement = coordinator.bind()
    environment.schema_sha256 = advertisement.registry.model_schema_sha256
    original_receive = _FakeChannel.recv_control

    def wrong_hello(
        channel: _FakeChannel,
        message_type: MessageType,
        *,
        step: int,
        timeout_seconds: float | None = None,
    ) -> ControlMessage:
        message = original_receive(
            channel,
            message_type,
            step=step,
            timeout_seconds=timeout_seconds,
        )
        if message_type is MessageType.HELLO and channel.rank == 1:
            return ControlMessage(
                ControlKind.HELLO,
                {**message.body, "pid": peers[1].pid + 99},
            )
        return message

    monkeypatch.setattr(_FakeChannel, "recv_control", wrong_hello)
    with pytest.raises(LocalClusterProtocolError, match="HELLO"):
        coordinator.accept_roster({rank: peers[rank] for rank in range(WORLD_SIZE)})
    evidence = coordinator.evidence()
    assert not any(event.endswith(":WELCOME") for event in environment.events)
    assert not evidence.roster_authenticated
    assert not evidence.acceptance_complete
    assert evidence.workers[0].hello_control_sha256 is not None
    assert evidence.workers[1].hello_control_sha256 is None
    assert evidence.workers[2].hello_control_sha256 is None
    assert evidence.cleanup_complete


@pytest.mark.parametrize(
    "failure",
    (KeyboardInterrupt("HELLO evidence interrupted"), SystemExit("HELLO evidence exited")),
)
def test_hello_evidence_encoding_preserves_baseexception_and_closes_every_channel(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    workload: FashionMNISTWorkload,
    failure: BaseException,
) -> None:
    peers = _peers()
    environment, _ = _install_fakes(monkeypatch, tmp_path, peers)
    coordinator = _new_coordinator(workload, tmp_path)
    advertisement = coordinator.bind()
    environment.schema_sha256 = advertisement.registry.model_schema_sha256

    def interrupted_encoding(message: ControlMessage) -> bytes:
        del message
        raise failure

    monkeypatch.setattr(local_cluster_module, "encode_control_message", interrupted_encoding)
    with pytest.raises(type(failure)) as caught:
        coordinator.accept_roster({rank: peers[rank] for rank in range(WORLD_SIZE)})

    assert caught.value is failure
    evidence = coordinator.evidence()
    assert not evidence.roster_authenticated
    assert not evidence.acceptance_complete
    assert evidence.cleanup_complete
    assert all(worker.hello_control_sha256 is None for worker in evidence.workers)


def test_recovery_ack_failure_retains_authenticated_roster_evidence(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    workload: FashionMNISTWorkload,
) -> None:
    peers = _peers()
    environment, _ = _install_fakes(monkeypatch, tmp_path, peers)
    coordinator = _new_coordinator(
        workload,
        tmp_path,
        recovery_head=_recovery_head(workload),
    )
    advertisement = coordinator.bind()
    environment.schema_sha256 = advertisement.registry.model_schema_sha256
    original_receive = _FakeChannel.recv_control

    def wrong_restore_ack(
        channel: _FakeChannel,
        message_type: MessageType,
        *,
        step: int,
        timeout_seconds: float | None = None,
    ) -> ControlMessage:
        message = original_receive(
            channel,
            message_type,
            step=step,
            timeout_seconds=timeout_seconds,
        )
        if message_type is MessageType.RESTORE_ACK and channel.rank == 1:
            return ControlMessage(
                ControlKind.RESTORE_ACK,
                {**message.body, "logical_root": "f" * 64},
            )
        return message

    monkeypatch.setattr(_FakeChannel, "recv_control", wrong_restore_ack)
    with pytest.raises(LocalClusterProtocolError, match="RESTORE_ACK"):
        coordinator.accept_roster({rank: peers[rank] for rank in range(WORLD_SIZE)})
    evidence = coordinator.evidence()
    assert evidence.roster_authenticated
    assert not evidence.acceptance_complete
    assert evidence.cleanup_complete
    assert tuple(worker.peer_pid for worker in evidence.workers) == tuple(
        peer.pid for peer in peers
    )
    assert all(worker.hello_control_sha256 is not None for worker in evidence.workers)


def test_corrupt_recovery_assignment_sends_zero_restore_begin_frames(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    workload: FashionMNISTWorkload,
) -> None:
    peers = _peers()
    environment, _ = _install_fakes(monkeypatch, tmp_path, peers)
    coordinator = _new_coordinator(
        workload,
        tmp_path,
        recovery_head=_recovery_head(workload),
    )
    advertisement = coordinator.bind()
    environment.schema_sha256 = advertisement.registry.model_schema_sha256
    object.__setattr__(coordinator._recovery_assignments[1], "rank", WORLD_SIZE + 1)
    with pytest.raises(LocalClusterProtocolError, match="revalidation"):
        coordinator.accept_roster({rank: peers[rank] for rank in range(WORLD_SIZE)})
    assert not environment.restore_begins
    assert not any(event.endswith(":RESTORE_BEGIN") for event in environment.events)
    evidence = coordinator.evidence()
    assert evidence.roster_authenticated
    assert not evidence.acceptance_complete
    assert evidence.cleanup_complete


@pytest.mark.parametrize("identity_getter", ["getpid", "geteuid", "getegid"])
def test_live_process_identity_drift_fails_closed_after_bind(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    workload: FashionMNISTWorkload,
    identity_getter: str,
) -> None:
    peers = _peers()
    environment, listener = _install_fakes(monkeypatch, tmp_path, peers)
    coordinator = _new_coordinator(workload, tmp_path)
    advertisement = coordinator.bind()
    environment.schema_sha256 = advertisement.registry.model_schema_sha256
    original = cast(Callable[[], int], getattr(os, identity_getter))
    monkeypatch.setattr(
        os,
        identity_getter,
        lambda: original() + 1,
    )
    with pytest.raises(LocalClusterValidationError, match="differs"):
        coordinator.worker_session_config(
            0,
            coordinator_pid=advertisement.coordinator_pid,
        )
    assert listener.cleanup_complete
    assert coordinator.evidence().cleanup_complete
