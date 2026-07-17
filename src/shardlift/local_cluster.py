"""Fail-closed parent supervisor for one local distributed training step."""

from __future__ import annotations

import math
import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import NoReturn, Protocol

from shardlift.channel import PeerChannel
from shardlift.checkpoint_authority import (
    CheckpointExpectations,
    VerifiedCheckpointHead,
    validate_verified_checkpoint_head,
)
from shardlift.checkpoint_plans import (
    CommittedCheckpointState,
    capture_committed_state,
    committed_state_from_head,
)
from shardlift.checkpoint_recovery import (
    WorkerRecoveryAnchor,
    WorkerRecoveryAssignment,
    coordinator_recovery_anchor,
    validate_worker_recovery_assignment,
    worker_recovery_assignments,
)
from shardlift.checkpoint_schema import ManifestObjectState, ManifestRoots
from shardlift.distributed_step import (
    DistributedCommitUncertainError,
    DistributedStepResult,
    run_distributed_step,
)
from shardlift.ledger import LOGICAL_SLOT_COUNT, BatchPlan, DataLedger, LedgerCursor
from shardlift.messages import (
    ControlKind,
    ControlMessage,
    TensorChunkMessage,
    TensorRole,
    step_cursor_sha256,
)
from shardlift.processes import (
    MAX_TERMINATE_GRACE_SECONDS,
    WorkerProcessSet,
    WorkerSpec,
    WorkerStatus,
)
from shardlift.protocol import Envelope, MessageType, SessionFence
from shardlift.tensor_runtime import (
    MAX_STEP,
    ChunkPayload,
    FashionMLP,
    TensorAdamWChunkState,
    TensorRegistry,
    configure_deterministic_torch,
    logical_run_state_root,
    model_state_root_from_chunks,
    optimizer_state_root,
)
from shardlift.transport import PeerCredentials, UnixFrameListener
from shardlift.worker_session import WorkerSessionConfig
from shardlift.workload import FashionMNISTWorkload

_SHUTDOWN_REASON = "one distributed step committed"


class WorkerCommandFactory(Protocol):
    """Map one closed worker session configuration to a direct-exec argv."""

    def __call__(self, config: WorkerSessionConfig) -> Sequence[str]: ...


class LocalClusterError(RuntimeError):
    """Base class for parent-side local cluster failures."""


class LocalClusterValidationError(LocalClusterError, ValueError):
    """The supervisor configuration is invalid."""


class LocalClusterProtocolError(LocalClusterError):
    """A connected worker violated the exact handshake or shutdown contract."""


@dataclass(frozen=True, slots=True)
class ParentStateSnapshot:
    """One immutable authoritative coordinator state."""

    global_step: int
    cursor: LedgerCursor
    states: tuple[TensorAdamWChunkState, ...]
    model_chunks: tuple[ChunkPayload, ...]
    logical_root: str


@dataclass(frozen=True, slots=True)
class WorkerEvidence:
    """Direct-child, peer-credential, stderr, and IPC evidence for one rank."""

    rank: int
    pid: int
    running: bool
    returncode: int | None
    stderr: bytes
    stderr_bytes_seen: int
    stderr_truncated: bool
    stderr_complete: bool
    stderr_drain_error: str | None
    peer_pid: int | None
    peer_uid: int | None
    peer_gid: int | None
    sent_frame_bytes: int | None
    received_frame_bytes: int | None
    channel_closed: bool | None
    hello_envelope: Envelope | None


@dataclass(frozen=True, slots=True)
class LocalClusterCleanupEvidence:
    """Best-effort proof collected after closing all owned resources."""

    listener_closed: bool
    listener_path_cleanup_complete: bool
    process_set_closed: bool
    workers: tuple[WorkerEvidence, ...]
    cleanup_errors: tuple[str, ...]

    @property
    def complete(self) -> bool:
        return (
            self.listener_closed
            and self.listener_path_cleanup_complete
            and self.process_set_closed
            and all(
                not worker.running
                and worker.returncode is not None
                and worker.stderr_complete
                and worker.channel_closed is not False
                for worker in self.workers
            )
        )


class LocalClusterExecutionError(LocalClusterError):
    """A cluster attempt failed after deterministic cleanup was attempted."""

    def __init__(
        self,
        message: str,
        *,
        prior_state: ParentStateSnapshot,
        cleanup: LocalClusterCleanupEvidence,
    ) -> None:
        super().__init__(message)
        self.prior_state = prior_state
        self.cleanup = cleanup


class LocalClusterPrecommitError(LocalClusterExecutionError):
    """The step did not cross the all-acknowledgement commit barrier."""


class LocalClusterCommitUncertainError(LocalClusterExecutionError):
    """Commit delivery began; all workers were killed and prior state must be reloaded."""


class LocalClusterPostcommitError(LocalClusterExecutionError):
    """The step committed authoritatively, but shutdown or reap failed."""

    def __init__(
        self,
        message: str,
        *,
        prior_state: ParentStateSnapshot,
        committed_result: DistributedStepResult,
        cleanup: LocalClusterCleanupEvidence,
    ) -> None:
        super().__init__(message, prior_state=prior_state, cleanup=cleanup)
        self.committed_result = committed_result


@dataclass(frozen=True, slots=True)
class LocalClusterResult:
    """A committed distributed step plus complete local-process evidence."""

    distributed_step: DistributedStepResult
    committed_plan: BatchPlan
    initial_logical_root: str
    workers: tuple[WorkerEvidence, ...]

    def __post_init__(self) -> None:
        if type(self.committed_plan) is not BatchPlan:
            raise LocalClusterProtocolError("committed plan must be an exact BatchPlan")
        self.committed_plan.__post_init__()
        ranks = tuple(worker.rank for worker in self.workers)
        pids = tuple(worker.pid for worker in self.workers)
        if len(self.workers) != len(self.distributed_step.channel_bytes):
            raise LocalClusterProtocolError("worker evidence does not cover every step channel")
        if ranks != tuple(range(len(self.workers))):
            raise LocalClusterProtocolError("worker evidence is not in complete rank order")
        if len(set(pids)) != len(pids):
            raise LocalClusterProtocolError("worker evidence contains duplicate direct PIDs")
        fence = self.authenticated_fence
        if (
            self.committed_plan.world_size != len(self.workers)
            or fence.world_size != len(self.workers)
            or self.committed_plan.next_cursor != self.distributed_step.next_cursor
        ):
            raise LocalClusterProtocolError(
                "committed plan does not bind the worker topology and resulting cursor"
            )
        for worker in self.workers:
            if (
                worker.running
                or worker.returncode != 0
                or not worker.stderr_complete
                or worker.stderr_drain_error is not None
                or worker.peer_pid != worker.pid
                or worker.peer_uid is None
                or worker.peer_gid is None
                or worker.sent_frame_bytes is None
                or worker.received_frame_bytes is None
                or not worker.channel_closed
            ):
                raise LocalClusterProtocolError("worker success evidence is incomplete")

    @property
    def authenticated_fence(self) -> SessionFence:
        """Reconstruct the launch identity from every accepted worker HELLO."""

        identities: set[tuple[str, str, int, int]] = set()
        for rank, worker in enumerate(self.workers):
            if type(worker) is not WorkerEvidence:
                raise LocalClusterProtocolError("worker evidence must use the exact type")
            envelope = worker.hello_envelope
            if type(envelope) is not Envelope:
                raise LocalClusterProtocolError("worker HELLO envelope evidence is incomplete")
            envelope.__post_init__()
            if envelope.rank != rank or envelope.step != 0:
                raise LocalClusterProtocolError("worker HELLO envelope has the wrong rank or step")
            identities.add(
                (
                    envelope.run_id,
                    envelope.session_id,
                    envelope.membership_epoch,
                    envelope.world_size,
                )
            )
        if len(identities) != 1:
            raise LocalClusterProtocolError("worker HELLO envelopes do not share one session fence")
        run_id, session_id, membership_epoch, world_size = next(iter(identities))
        if world_size != len(self.workers):
            raise LocalClusterProtocolError("worker HELLO topology is inconsistent")
        return SessionFence(
            run_id=run_id,
            session_id=session_id,
            membership_epoch=membership_epoch,
            world_size=world_size,
        )

    def checkpoint_state(
        self,
        expectations: CheckpointExpectations,
    ) -> CommittedCheckpointState:
        """Return independently verified torch-free bytes for durable publication."""
        step = self.distributed_step
        return capture_committed_state(
            CommittedCheckpointState(
                source_logical_state_sha256=self.initial_logical_root,
                world_size=len(self.workers),
                global_step=step.global_step,
                next_cursor=step.next_cursor,
                object_state=ManifestObjectState(
                    model_chunks=step.model_chunks,
                    optimizer_states=step.states,
                ),
                roots=ManifestRoots(
                    model_state_sha256=step.model_root,
                    optimizer_state_sha256=step.optimizer_root,
                    training_state_sha256=step.training_root,
                    logical_state_sha256=step.logical_root,
                ),
            ),
            expectations,
        )


def _timeout(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise LocalClusterValidationError("timeout_seconds must be finite and positive")
    try:
        converted = float(value)
    except (OverflowError, ValueError) as error:
        raise LocalClusterValidationError("timeout_seconds must be finite and positive") from error
    if not math.isfinite(converted) or converted <= 0.0:
        raise LocalClusterValidationError("timeout_seconds must be finite and positive")
    if converted > MAX_TERMINATE_GRACE_SECONDS:
        raise LocalClusterValidationError(
            f"timeout_seconds cannot exceed {MAX_TERMINATE_GRACE_SECONDS} seconds"
        )
    return converted


def _world_size(value: object) -> int:
    if type(value) is not int or not 1 <= value <= LOGICAL_SLOT_COUNT:
        raise LocalClusterValidationError(
            f"world_size must be an integer in [1, {LOGICAL_SLOT_COUNT}]"
        )
    return value


def _runtime_directory(value: str | os.PathLike[str]) -> Path:
    try:
        path = Path(os.fspath(value))
    except TypeError as error:
        raise LocalClusterValidationError("runtime_directory must be a path") from error
    if not path.is_absolute() or ".." in path.parts:
        raise LocalClusterValidationError("runtime_directory must be absolute without traversal")
    return path


def _initial_state(
    workload: FashionMNISTWorkload, run_id: str
) -> tuple[
    DataLedger,
    TensorRegistry,
    ParentStateSnapshot,
]:
    configure_deterministic_torch(workload.model_seed)
    ledger = DataLedger(
        workload.sample_ids,
        run_seed=workload.run_seed,
        dataset_sha256=workload.dataset_sha256,
        config_sha256=workload.config_sha256,
    )
    model = FashionMLP(seed=workload.model_seed)
    registry = TensorRegistry.from_model(model, model_spec=workload.model_spec)
    states = registry.initialize_owned_state(model, world_size=1, rank=0)
    model_chunks = tuple(ChunkPayload(state.chunk_id, state.parameter) for state in states)
    model_root = model_state_root_from_chunks(model_chunks, registry)
    optimizer_root = optimizer_state_root(states, registry, workload.adamw)
    cursor = ledger.initial_cursor()
    logical_root = logical_run_state_root(
        run_id=run_id,
        config_sha256=workload.config_sha256,
        dataset_sha256=workload.dataset_sha256,
        model_schema_sha256=registry.model_schema_sha256,
        global_step=0,
        next_cursor_sha256=step_cursor_sha256(epoch=cursor.epoch, batch=cursor.batch),
        model_root=model_root,
        optimizer_root=optimizer_root,
    )
    return ledger, registry, ParentStateSnapshot(0, cursor, states, model_chunks, logical_root)


def _recovered_state(
    head: VerifiedCheckpointHead,
    *,
    workload: FashionMNISTWorkload,
    ledger: DataLedger,
    run_id: str,
    world_size: int,
) -> tuple[
    CheckpointExpectations,
    ParentStateSnapshot,
    tuple[WorkerRecoveryAssignment, ...],
    tuple[WorkerRecoveryAnchor, ...],
]:
    expectations = CheckpointExpectations(
        run_id=run_id,
        config_sha256=workload.config_sha256,
        dataset_sha256=workload.dataset_sha256,
        ledger=ledger,
        model_spec=workload.model_spec,
        optimizer=workload.adamw,
    )
    verified = validate_verified_checkpoint_head(head, expectations)
    committed = committed_state_from_head(verified, expectations)
    if committed.world_size != world_size:
        raise LocalClusterValidationError("recovery checkpoint topology does not match world_size")
    if committed.global_step >= MAX_STEP:
        raise LocalClusterValidationError(
            "recovery checkpoint global_step cannot advance another optimizer step"
        )
    assignments = worker_recovery_assignments(verified, expectations)
    if (
        len(assignments) != world_size
        or tuple(assignment.rank for assignment in assignments) != tuple(range(world_size))
        or any(
            assignment.world_size != world_size
            or assignment.global_step != committed.global_step
            or assignment.next_cursor != committed.next_cursor
            or assignment.logical_root != committed.roots.logical_state_sha256
            or assignment.model_chunks != committed.object_state.model_chunks
            for assignment in assignments
        )
        or tuple(state for assignment in assignments for state in assignment.owned_states)
        != committed.object_state.optimizer_states
    ):
        raise LocalClusterValidationError(
            "recovery assignments do not reproduce the complete committed state"
        )
    anchors = tuple(coordinator_recovery_anchor(assignment) for assignment in assignments)
    state = ParentStateSnapshot(
        global_step=committed.global_step,
        cursor=LedgerCursor(
            epoch=committed.next_cursor.epoch,
            batch=committed.next_cursor.batch,
        ),
        states=tuple(
            TensorAdamWChunkState(
                chunk_id=item.chunk_id,
                parameter=item.parameter,
                first_moment=item.first_moment,
                second_moment=item.second_moment,
                step=item.step,
            )
            for item in committed.object_state.optimizer_states
        ),
        model_chunks=tuple(
            ChunkPayload(chunk_id=item.chunk_id, payload=item.payload)
            for item in committed.object_state.model_chunks
        ),
        logical_root=committed.roots.logical_state_sha256,
    )
    return expectations, state, assignments, anchors


def _error_text(error: BaseException) -> str:
    return f"{type(error).__name__}: {error}"[:1024]


class LocalProcessCluster:
    """Own direct workers and run exactly one fresh, transactional local step."""

    __slots__ = (
        "_checkpoint_expectations",
        "_command_factory",
        "_fence",
        "_ledger",
        "_recovery_anchors",
        "_recovery_assignments",
        "_registry",
        "_restore_required",
        "_runtime_directory",
        "_started",
        "_state",
        "_timeout_seconds",
        "_workload",
        "_world_size",
    )

    def __init__(
        self,
        workload: FashionMNISTWorkload,
        *,
        world_size: int,
        runtime_directory: str | os.PathLike[str],
        command_factory: WorkerCommandFactory,
        run_id: str,
        session_id: str,
        membership_epoch: int = 0,
        timeout_seconds: float = 30.0,
        recovery_head: VerifiedCheckpointHead | None = None,
    ) -> None:
        """Construct one cold or recovered single-step process cluster.

        A supplied head must come from a fresh store recovery with caller-owned
        external rollback anchors where required.  Revalidation here detects
        mutation and expectation mismatches, but cannot establish freshness.
        """
        if not isinstance(workload, FashionMNISTWorkload):
            raise LocalClusterValidationError("workload must be FashionMNISTWorkload")
        if not callable(command_factory):
            raise LocalClusterValidationError("command_factory must be callable")
        validated_world_size = _world_size(world_size)
        try:
            fence = SessionFence(
                run_id=run_id,
                session_id=session_id,
                membership_epoch=membership_epoch,
                world_size=validated_world_size,
            )
            ledger, registry, state = _initial_state(workload, run_id)
            checkpoint_expectations: CheckpointExpectations | None = None
            recovery_assignments: tuple[WorkerRecoveryAssignment, ...] = ()
            recovery_anchors: tuple[WorkerRecoveryAnchor, ...] = ()
            if recovery_head is not None:
                if type(recovery_head) is not VerifiedCheckpointHead:
                    raise LocalClusterValidationError(
                        "recovery_head must be an exact VerifiedCheckpointHead"
                    )
                (
                    checkpoint_expectations,
                    state,
                    recovery_assignments,
                    recovery_anchors,
                ) = _recovered_state(
                    recovery_head,
                    workload=workload,
                    ledger=ledger,
                    run_id=run_id,
                    world_size=validated_world_size,
                )
        except LocalClusterError:
            raise
        except Exception as error:
            raise LocalClusterValidationError(
                "could not construct the initial parent state"
            ) from error
        self._workload = workload
        self._world_size = validated_world_size
        self._runtime_directory = _runtime_directory(runtime_directory)
        self._command_factory = command_factory
        self._fence = fence
        self._timeout_seconds = _timeout(timeout_seconds)
        self._ledger = ledger
        self._registry = registry
        self._state = state
        self._checkpoint_expectations = checkpoint_expectations
        self._recovery_assignments = recovery_assignments
        self._recovery_anchors = recovery_anchors
        self._restore_required = recovery_head is not None
        self._started = False

    @property
    def committed_state(self) -> ParentStateSnapshot:
        return self._state

    def _session_config(self, rank: int, socket_path: Path) -> WorkerSessionConfig:
        return WorkerSessionConfig(
            socket_path=os.fspath(socket_path),
            coordinator_pid=os.getpid(),
            coordinator_uid=os.geteuid(),
            coordinator_gid=os.getegid(),
            run_id=self._fence.run_id,
            session_id=self._fence.session_id,
            membership_epoch=self._fence.membership_epoch,
            rank=rank,
            world_size=self._world_size,
            model_seed=self._workload.model_seed,
            max_steps=1,
            timeout_seconds=self._timeout_seconds,
            restore_required=self._restore_required,
        )

    def _restore_rank(self, channel: PeerChannel, rank: int) -> None:
        expectations = self._checkpoint_expectations
        if (
            not self._restore_required
            or expectations is None
            or len(self._recovery_assignments) != self._world_size
            or len(self._recovery_anchors) != self._world_size
        ):
            raise LocalClusterProtocolError("recovery session state is incomplete")
        anchor = self._recovery_anchors[rank]
        try:
            assignment = validate_worker_recovery_assignment(
                self._recovery_assignments[rank],
                expectations,
                anchor=anchor,
                expected_rank=rank,
                expected_world_size=self._world_size,
            )
        except (AttributeError, TypeError, ValueError) as error:
            raise LocalClusterProtocolError(
                f"rank {rank} recovery assignment failed pre-send revalidation"
            ) from error

        begin = ControlMessage(
            ControlKind.RESTORE_BEGIN,
            {
                "global_step": anchor.global_step,
                "logical_root": anchor.logical_root,
                "model_root": anchor.model_root,
                "next_cursor": {
                    "batch": assignment.next_cursor.batch,
                    "epoch": assignment.next_cursor.epoch,
                },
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
        channel.send_control(
            MessageType.RESTORE_BEGIN,
            begin,
            step=0,
            timeout_seconds=self._timeout_seconds,
        )

        for chunk, payload in zip(
            self._registry.chunks,
            assignment.model_chunks,
            strict=True,
        ):
            channel.send_tensor(
                MessageType.RESTORE_CHUNK,
                TensorChunkMessage(
                    role=TensorRole.PARAMETER,
                    chunk_id=chunk.chunk_id,
                    chunk_ordinal=chunk.ordinal,
                    global_step=anchor.global_step,
                    element_count=chunk.element_end - chunk.element_start,
                    tensor=payload.payload,
                ),
                step=anchor.global_step,
                timeout_seconds=self._timeout_seconds,
            )
        for ordinal, state in zip(
            range(assignment.ownership.start, assignment.ownership.end),
            assignment.owned_states,
            strict=True,
        ):
            chunk = self._registry.chunks[ordinal]
            element_count = chunk.element_end - chunk.element_start
            for role, moment_bytes in (
                (TensorRole.FIRST_MOMENT, state.first_moment),
                (TensorRole.SECOND_MOMENT, state.second_moment),
            ):
                channel.send_tensor(
                    MessageType.RESTORE_CHUNK,
                    TensorChunkMessage(
                        role=role,
                        chunk_id=chunk.chunk_id,
                        chunk_ordinal=chunk.ordinal,
                        global_step=anchor.global_step,
                        element_count=element_count,
                        tensor=moment_bytes,
                    ),
                    step=anchor.global_step,
                    timeout_seconds=self._timeout_seconds,
                )

        acknowledgement = channel.recv_control(
            MessageType.RESTORE_ACK,
            step=anchor.global_step,
            timeout_seconds=self._timeout_seconds,
        )
        expected_acknowledgement = {
            "global_step": anchor.global_step,
            "logical_root": anchor.logical_root,
            "model_root": anchor.model_root,
            "owner_root": anchor.owner_root,
            "source_commit_sha256": anchor.source_commit_sha256,
            "source_generation": anchor.source_generation,
            "source_manifest_sha256": anchor.source_manifest_sha256,
        }
        if acknowledgement.body != expected_acknowledgement:
            raise LocalClusterProtocolError(
                f"rank {rank} RESTORE_ACK does not match authenticated recovery state"
            )

    def _accept_rank(
        self,
        listener: UnixFrameListener,
        processes: WorkerProcessSet,
        channels: dict[int, PeerChannel],
        rank: int,
    ) -> PeerChannel:
        config = self._session_config(rank, listener.socket_path)
        argv = WorkerSpec(rank, self._command_factory(config)).argv
        launched = processes.launch(rank, argv)
        transport = listener.accept(
            expected_peer_pid=launched.pid,
            expected_peer_uid=os.geteuid(),
            expected_peer_gid=os.getegid(),
            fence=self._fence,
            timeout_seconds=self._timeout_seconds,
        )
        try:
            channel = PeerChannel(
                transport,
                run_id=self._fence.run_id,
                session_id=self._fence.session_id,
                membership_epoch=self._fence.membership_epoch,
                world_size=self._world_size,
                rank=rank,
            )
        except BaseException:
            transport.close()
            raise
        channels[rank] = channel
        try:
            hello = channel.recv_control(
                MessageType.HELLO,
                step=0,
                timeout_seconds=self._timeout_seconds,
            )
            peer = channel.peer
            expected_hello = {
                "model_schema_sha256": self._registry.model_schema_sha256,
                "pid": launched.pid,
                "uid": os.geteuid(),
            }
            if (
                hello.body != expected_hello
                or peer.pid != launched.pid
                or peer.uid != os.geteuid()
                or peer.gid != os.getegid()
            ):
                raise LocalClusterProtocolError(
                    f"rank {rank} HELLO does not match its exact process credentials"
                )
            channel.send_control(
                MessageType.WELCOME,
                ControlMessage(
                    ControlKind.WELCOME,
                    {
                        "model_schema_sha256": self._registry.model_schema_sha256,
                        "rank": rank,
                        "state_root": self._state.logical_root,
                        "world_size": self._world_size,
                    },
                ),
                step=0,
                timeout_seconds=self._timeout_seconds,
            )
            if self._restore_required:
                self._restore_rank(channel, rank)
            return channel
        except BaseException:
            channel.close()
            raise

    def _run_step(
        self,
        channels: Sequence[PeerChannel],
        *,
        on_commit: Callable[[DistributedStepResult], None],
    ) -> DistributedStepResult:
        state = self._state
        return run_distributed_step(
            channels,
            world_size=self._world_size,
            ledger=self._ledger,
            cursor=state.cursor,
            run_id=self._fence.run_id,
            config_sha256=self._workload.config_sha256,
            dataset_sha256=self._workload.dataset_sha256,
            registry=self._registry,
            hyperparameters=self._workload.adamw,
            committed_states=state.states,
            committed_model_chunks=state.model_chunks,
            global_step=state.global_step,
            timeout_seconds=self._timeout_seconds,
            on_commit=on_commit,
        )

    def _promote(self, result: DistributedStepResult) -> None:
        self._state = ParentStateSnapshot(
            result.global_step,
            result.next_cursor,
            result.states,
            result.model_chunks,
            result.logical_root,
        )

    def _shutdown(self, channels: Sequence[PeerChannel], *, step: int) -> None:
        message = ControlMessage(ControlKind.SHUTDOWN, {"reason": _SHUTDOWN_REASON})
        for channel in channels:
            channel.send_control(
                MessageType.SHUTDOWN,
                message,
                step=step,
                timeout_seconds=self._timeout_seconds,
            )
        for rank, channel in enumerate(channels):
            echoed = channel.recv_control(
                MessageType.SHUTDOWN,
                step=step,
                timeout_seconds=self._timeout_seconds,
            )
            if echoed != message:
                raise LocalClusterProtocolError(f"rank {rank} did not echo SHUTDOWN exactly")

    @staticmethod
    def _evidence(
        statuses: Sequence[WorkerStatus],
        channels: dict[int, PeerChannel],
        cleanup_errors: list[str],
    ) -> tuple[WorkerEvidence, ...]:
        evidence: list[WorkerEvidence] = []
        for status in sorted(statuses, key=lambda item: item.rank):
            peer: PeerCredentials | None = None
            sent: int | None = None
            received: int | None = None
            closed: bool | None = None
            hello_envelope: Envelope | None = None
            channel = channels.get(status.rank)
            if channel is not None:
                try:
                    peer = channel.peer
                    sent = channel.sent_frame_bytes
                    received = channel.received_frame_bytes
                    closed = channel.closed
                    hello_envelope = channel.first_received_envelope
                except BaseException as error:
                    cleanup_errors.append(_error_text(error))
            evidence.append(
                WorkerEvidence(
                    rank=status.rank,
                    pid=status.pid,
                    running=status.running,
                    returncode=status.returncode,
                    stderr=status.stderr,
                    stderr_bytes_seen=status.stderr_bytes_seen,
                    stderr_truncated=status.stderr_truncated,
                    stderr_complete=status.stderr_complete,
                    stderr_drain_error=status.stderr_drain_error,
                    peer_pid=None if peer is None else peer.pid,
                    peer_uid=None if peer is None else peer.uid,
                    peer_gid=None if peer is None else peer.gid,
                    sent_frame_bytes=sent,
                    received_frame_bytes=received,
                    channel_closed=closed,
                    hello_envelope=hello_envelope,
                )
            )
        return tuple(evidence)

    @classmethod
    def _cleanup(
        cls,
        listener: UnixFrameListener | None,
        processes: WorkerProcessSet,
        channels: dict[int, PeerChannel],
    ) -> LocalClusterCleanupEvidence:
        errors: list[str] = []
        for channel in channels.values():
            try:
                channel.close()
            except BaseException as error:
                errors.append(_error_text(error))
        if listener is not None:
            for _ in range(2):
                try:
                    listener.close()
                except BaseException as error:
                    errors.append(_error_text(error))
                if listener.cleanup_complete:
                    break
        statuses: tuple[WorkerStatus, ...] = ()
        for _ in range(2):
            try:
                statuses = processes.close()
            except BaseException as error:
                errors.append(_error_text(error))
                continue
            break
        if not statuses:
            try:
                statuses = processes.statuses
            except BaseException as error:
                errors.append(_error_text(error))
        evidence = cls._evidence(statuses, channels, errors)
        return LocalClusterCleanupEvidence(
            listener_closed=listener is None or listener.closed,
            listener_path_cleanup_complete=(listener is None or listener.path_cleanup_complete),
            process_set_closed=processes.closed,
            workers=evidence,
            cleanup_errors=tuple(errors),
        )

    @staticmethod
    def _raise_failure(
        error: BaseException,
        *,
        prior_state: ParentStateSnapshot,
        committed_result: DistributedStepResult | None,
        cleanup: LocalClusterCleanupEvidence,
    ) -> NoReturn:
        if isinstance(error, DistributedCommitUncertainError):
            raise LocalClusterCommitUncertainError(
                "distributed commit is uncertain; workers were terminated and prior state "
                "must be reloaded",
                prior_state=prior_state,
                cleanup=cleanup,
            ) from error
        if committed_result is not None:
            raise LocalClusterPostcommitError(
                "distributed step committed, but local shutdown or reap failed",
                prior_state=prior_state,
                committed_result=committed_result,
                cleanup=cleanup,
            ) from error
        raise LocalClusterPrecommitError(
            "local cluster failed before the distributed commit barrier",
            prior_state=prior_state,
            cleanup=cleanup,
        ) from error

    def run_one_step(self) -> LocalClusterResult:
        """Launch, credential-fence, commit, shut down, and reap one fresh worker group."""

        if self._started:
            raise LocalClusterValidationError("LocalProcessCluster can run only once")
        self._started = True
        prior_state = self._state
        committed_plan = self._ledger.plan(prior_state.cursor, world_size=self._world_size)
        listener: UnixFrameListener | None = None
        processes = WorkerProcessSet()
        channels: dict[int, PeerChannel] = {}
        committed_result: DistributedStepResult | None = None
        observed_commit: list[DistributedStepResult | None] = [None]

        def record_commit(result: DistributedStepResult) -> None:
            # Store commit evidence before promotion so cancellation in promotion
            # cannot make an all-ACK step look precommit to the outer supervisor.
            observed_commit[0] = result
            self._promote(result)

        try:
            listener = UnixFrameListener.bind(
                self._runtime_directory,
                f"{self._fence.session_id}.sock",
                expected_uid=os.geteuid(),
                backlog=self._world_size,
            )
            for rank in range(self._world_size):
                self._accept_rank(listener, processes, channels, rank)
            listener.close()
            if not listener.cleanup_complete:
                raise LocalClusterProtocolError("listener cleanup is incomplete")
            ordered_channels = tuple(channels[rank] for rank in range(self._world_size))
            committed_result = self._run_step(ordered_channels, on_commit=record_commit)
            observed_commit[0] = committed_result
            self._promote(committed_result)
            self._shutdown(ordered_channels, step=committed_result.global_step)
            for channel in ordered_channels:
                channel.close()
            for rank in range(self._world_size):
                processes.wait(rank, timeout_seconds=self._timeout_seconds)
            statuses = processes.close()
            errors: list[str] = []
            workers = self._evidence(statuses, channels, errors)
            if errors:
                raise LocalClusterProtocolError("could not collect complete success evidence")
            return LocalClusterResult(
                distributed_step=committed_result,
                committed_plan=committed_plan,
                initial_logical_root=prior_state.logical_root,
                workers=workers,
            )
        except BaseException as error:
            cleanup = self._cleanup(listener, processes, channels)
            if committed_result is None and observed_commit[0] is not None:
                committed_result = observed_commit[0]
                self._promote(committed_result)
            if committed_result is None:
                self._state = prior_state
            self._raise_failure(
                error,
                prior_state=prior_state,
                committed_result=committed_result,
                cleanup=cleanup,
            )


__all__ = [
    "LocalClusterCleanupEvidence",
    "LocalClusterCommitUncertainError",
    "LocalClusterError",
    "LocalClusterExecutionError",
    "LocalClusterPostcommitError",
    "LocalClusterPrecommitError",
    "LocalClusterProtocolError",
    "LocalClusterResult",
    "LocalClusterValidationError",
    "LocalProcessCluster",
    "ParentStateSnapshot",
    "WorkerCommandFactory",
    "WorkerEvidence",
]
