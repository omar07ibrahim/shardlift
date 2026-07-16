from __future__ import annotations

import os
import signal
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import pytest

import shardlift.local_cluster as local_cluster_module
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
)
from shardlift.messages import ControlKind, ControlMessage
from shardlift.processes import MAX_TERMINATE_GRACE_SECONDS, WorkerStatus
from shardlift.protocol import MessageType, SessionFence
from shardlift.tensor_runtime import TensorAdamWChunkState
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
        self.model_schema_sha256 = ""
        self.bad_hello_rank: int | None = None
        self.bad_shutdown_rank: int | None = None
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
        next_states = tuple(
            TensorAdamWChunkState(
                state.chunk_id,
                state.parameter,
                state.first_moment,
                state.second_moment,
                1,
            )
            for state in states
        )
        assert len(channels) == world_size
        result = DistributedStepResult(
            global_step=1,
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
    )
    return cluster, environment


def test_success_runs_sequential_exact_pid_handshakes_and_returns_complete_evidence(
    workload: FashionMNISTWorkload,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cluster, environment = _cluster(workload, monkeypatch)
    initial = cluster.committed_state

    result = cluster.run_one_step()

    assert result.distributed_step.logical_root == "f" * 64
    assert result.initial_logical_root == initial.logical_root
    assert cluster.committed_state.logical_root == result.distributed_step.logical_root
    assert cluster.committed_state.global_step == 1
    assert tuple(config.rank for config in environment.configs) == (0, 1, 2)
    assert all(config.max_steps == 1 for config in environment.configs)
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
    assert all(worker.sent_frame_bytes is not None for worker in result.workers)
    welcomes = [
        message
        for _, message_type, _, message in environment.sent_controls
        if message_type is MessageType.WELCOME
    ]
    assert tuple(message.body["rank"] for message in welcomes) == (0, 1, 2)
    assert all(message.body["state_root"] == initial.logical_root for message in welcomes)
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
    with pytest.raises(LocalClusterValidationError, match="only once"):
        cluster.run_one_step()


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
