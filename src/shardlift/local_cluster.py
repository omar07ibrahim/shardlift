"""Fail-closed parent supervisor for one local distributed training step."""

from __future__ import annotations

import hashlib
import math
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import NoReturn, Protocol

from shardlift.adamw import AdamWHyperparameters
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
    ChannelByteDelta,
    DistributedCommitUncertainError,
    DistributedStepResult,
    PreparedStepCandidate,
    StepEventCounts,
    run_distributed_step,
)
from shardlift.fashion_mnist import FashionMNISTSplit
from shardlift.ledger import LOGICAL_SLOT_COUNT, BatchPlan, DataLedger, LedgerCursor
from shardlift.messages import (
    ControlKind,
    ControlMessage,
    TensorChunkMessage,
    TensorRole,
    encode_control_message,
    step_cursor_sha256,
)
from shardlift.model_spec import ModelSpec
from shardlift.placement import ChunkSpec
from shardlift.processes import (
    MAX_TERMINATE_GRACE_SECONDS,
    WorkerProcessSet,
    WorkerSpec,
    WorkerStatus,
)
from shardlift.protocol import Envelope, MessageType, SessionFence
from shardlift.step_faults import StepFaultEmitter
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
from shardlift.transport import (
    PeerCredentialError,
    PeerCredentials,
    UnixFrameListener,
    UnixFrameTransport,
)
from shardlift.worker_session import WorkerSessionConfig
from shardlift.workload import FashionMNISTWorkload

_SHUTDOWN_REASON = "one distributed step committed"
_MAX_COORDINATOR_CLEANUP_ERRORS = 64
_MAX_COORDINATOR_ERROR_TEXT = 1_024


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
class LocalCoordinatorAdvertisement:
    """Trusted child-owned endpoint and authoritative state advertised to its parent."""

    socket_path: str
    coordinator_pid: int
    coordinator_uid: int
    coordinator_gid: int
    socket_device: int
    socket_inode: int
    fence: SessionFence
    prior_state: ParentStateSnapshot
    registry: TensorRegistry
    restore_required: bool


@dataclass(frozen=True, slots=True)
class CoordinatorWorkerEvidence:
    """Credential, handshake, byte-count, and closure evidence for one accepted rank."""

    rank: int
    peer_pid: int | None
    peer_uid: int | None
    peer_gid: int | None
    sent_frame_bytes: int | None
    received_frame_bytes: int | None
    channel_closed: bool | None
    hello_envelope: Envelope | None
    hello_control_sha256: str | None


@dataclass(frozen=True, slots=True)
class LocalStepCoordinatorEvidence:
    """Best-effort resource and authenticated-channel evidence without process ownership."""

    cleanup_attempted: bool
    listener_created: bool
    listener_closed: bool
    listener_path_cleanup_complete: bool
    inflight_transport_present: bool
    inflight_transport_closed: bool | None
    roster_authenticated: bool
    acceptance_complete: bool
    workers: tuple[CoordinatorWorkerEvidence, ...]
    cleanup_errors: tuple[str, ...]
    cleanup_errors_truncated: bool

    @property
    def cleanup_complete(self) -> bool:
        """Return whether every resource owned by the coordinator was closed."""

        return (
            self.cleanup_attempted
            and self.listener_created
            and self.listener_closed
            and self.listener_path_cleanup_complete
            and (not self.inflight_transport_present or self.inflight_transport_closed is True)
            and all(worker.channel_closed is True for worker in self.workers)
        )


@dataclass(slots=True)
class _CoordinatorWorkerSnapshot:
    """Private monotonic evidence retained independently from live channel objects."""

    rank: int
    peer_pid: int | None = None
    peer_uid: int | None = None
    peer_gid: int | None = None
    sent_frame_bytes: int | None = None
    received_frame_bytes: int | None = None
    channel_closed: bool | None = None
    hello_envelope: Envelope | None = None
    hello_control_sha256: str | None = None
    authenticated: bool = False
    cleanup_captured: bool = False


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


def _error_text(operation: str, error: BaseException) -> str:
    try:
        rendered = str(error)
    except BaseException:
        rendered = "<unprintable>"
    raw = f"{operation}: {type(error).__name__}: {rendered}"
    safe = raw.encode("utf-8", errors="backslashreplace").decode("utf-8")
    return safe[:_MAX_COORDINATOR_ERROR_TEXT]


def _copy_envelope(value: Envelope | None) -> Envelope | None:
    if value is None:
        return None
    if type(value) is not Envelope:
        raise LocalClusterProtocolError("channel HELLO evidence must be an exact Envelope")
    return Envelope(
        run_id=value.run_id,
        session_id=value.session_id,
        membership_epoch=value.membership_epoch,
        worker_id=value.worker_id,
        rank=value.rank,
        world_size=value.world_size,
        step=value.step,
    )


def _copy_registry(value: TensorRegistry) -> TensorRegistry:
    if type(value) is not TensorRegistry:
        raise LocalClusterProtocolError("tensor registry must use the exact type")
    return TensorRegistry(
        model_spec=ModelSpec(),
        chunks=tuple(
            ChunkSpec(
                ordinal=chunk.ordinal,
                parameter_name=chunk.parameter_name,
                parameter_shape=tuple(chunk.parameter_shape),
                element_start=chunk.element_start,
                element_end=chunk.element_end,
                chunk_id=chunk.chunk_id,
                dtype=chunk.dtype,
            )
            for chunk in value.chunks
        ),
        chunk_elements=value.chunk_elements,
    )


def _copy_chunk_state(value: TensorAdamWChunkState) -> TensorAdamWChunkState:
    if type(value) is not TensorAdamWChunkState:
        raise LocalClusterProtocolError("optimizer state must use the exact type")
    return TensorAdamWChunkState(
        chunk_id=value.chunk_id,
        parameter=value.parameter,
        first_moment=value.first_moment,
        second_moment=value.second_moment,
        step=value.step,
    )


def _copy_chunk_payload(value: ChunkPayload) -> ChunkPayload:
    if type(value) is not ChunkPayload:
        raise LocalClusterProtocolError("model chunk must use the exact type")
    return ChunkPayload(chunk_id=value.chunk_id, payload=value.payload)


def _copy_parent_state(value: ParentStateSnapshot) -> ParentStateSnapshot:
    if type(value) is not ParentStateSnapshot:
        raise LocalClusterProtocolError("parent state must use the exact type")
    return ParentStateSnapshot(
        global_step=value.global_step,
        cursor=LedgerCursor(epoch=value.cursor.epoch, batch=value.cursor.batch),
        states=tuple(_copy_chunk_state(state) for state in value.states),
        model_chunks=tuple(_copy_chunk_payload(chunk) for chunk in value.model_chunks),
        logical_root=value.logical_root,
    )


def _copy_fence(value: SessionFence) -> SessionFence:
    if type(value) is not SessionFence:
        raise LocalClusterProtocolError("session fence must use the exact type")
    return SessionFence(
        run_id=value.run_id,
        session_id=value.session_id,
        membership_epoch=value.membership_epoch,
        world_size=value.world_size,
    )


def _copy_advertisement(
    value: LocalCoordinatorAdvertisement,
) -> LocalCoordinatorAdvertisement:
    if type(value) is not LocalCoordinatorAdvertisement:
        raise LocalClusterProtocolError("advertisement must use the exact type")
    return LocalCoordinatorAdvertisement(
        socket_path=value.socket_path,
        coordinator_pid=value.coordinator_pid,
        coordinator_uid=value.coordinator_uid,
        coordinator_gid=value.coordinator_gid,
        socket_device=value.socket_device,
        socket_inode=value.socket_inode,
        fence=_copy_fence(value.fence),
        prior_state=_copy_parent_state(value.prior_state),
        registry=_copy_registry(value.registry),
        restore_required=value.restore_required,
    )


def _copy_distributed_result(value: DistributedStepResult) -> DistributedStepResult:
    if type(value) is not DistributedStepResult:
        raise LocalClusterProtocolError("committed result must use the exact type")
    if type(value.events) is not StepEventCounts:
        raise LocalClusterProtocolError("step event counts must use the exact type")
    events = value.events
    channel_bytes: list[ChannelByteDelta] = []
    for delta in value.channel_bytes:
        if type(delta) is not ChannelByteDelta:
            raise LocalClusterProtocolError("channel byte evidence must use exact entries")
        channel_bytes.append(
            ChannelByteDelta(
                rank=delta.rank,
                sent_frame_bytes=delta.sent_frame_bytes,
                received_frame_bytes=delta.received_frame_bytes,
            )
        )
    return DistributedStepResult(
        global_step=value.global_step,
        next_cursor=LedgerCursor(
            epoch=value.next_cursor.epoch,
            batch=value.next_cursor.batch,
        ),
        states=tuple(_copy_chunk_state(state) for state in value.states),
        model_chunks=tuple(_copy_chunk_payload(chunk) for chunk in value.model_chunks),
        model_root=value.model_root,
        optimizer_root=value.optimizer_root,
        training_root=value.training_root,
        logical_root=value.logical_root,
        events=StepEventCounts(
            step_plans=events.step_plans,
            gradient_ready=events.gradient_ready,
            gradient_pulls=events.gradient_pulls,
            gradient_chunks_received=events.gradient_chunks_received,
            gradient_relays=events.gradient_relays,
            owner_update_tensors=events.owner_update_tensors,
            install_chunks=events.install_chunks,
            install_acks=events.install_acks,
            step_ready=events.step_ready,
            step_commits=events.step_commits,
            step_commit_acks=events.step_commit_acks,
        ),
        channel_bytes=tuple(channel_bytes),
    )


def _authoritative_result_fields(value: DistributedStepResult) -> tuple[object, ...]:
    return (
        value.global_step,
        value.next_cursor,
        value.states,
        value.model_chunks,
        value.model_root,
        value.optimizer_root,
        value.training_root,
        value.logical_root,
        value.events,
    )


def _workload_observation(value: FashionMNISTWorkload) -> tuple[object, ...]:
    if type(value) is not FashionMNISTWorkload:
        raise LocalClusterValidationError("workload must be an exact FashionMNISTWorkload")
    split = value.split
    model = value.model_spec
    optimizer = value.adamw
    if type(split) is not FashionMNISTSplit:
        raise LocalClusterValidationError("workload split must use the exact type")
    if type(model) is not ModelSpec:
        raise LocalClusterValidationError("workload model spec must use the exact type")
    if type(optimizer) is not AdamWHyperparameters:
        raise LocalClusterValidationError("workload optimizer must use the exact type")
    return (
        split.name,
        split.count,
        split.rows,
        split.columns,
        split.pixels,
        split.labels,
        tuple(value.sample_ids),
        value.run_seed,
        value.model_seed,
        value.source_commit,
        model.schema_version,
        model.input_features,
        model.hidden_features,
        model.output_features,
        model.activation,
        model.dtype,
        optimizer.learning_rate,
        optimizer.beta1,
        optimizer.beta2,
        optimizer.epsilon,
        optimizer.weight_decay,
        value.dataset_sha256,
        value.config_sha256,
        value.workload_sha256,
        value.sample_ids_sha256,
    )


def _snapshot_workload(value: FashionMNISTWorkload) -> FashionMNISTWorkload:
    try:
        before = _workload_observation(value)
        split = FashionMNISTSplit(
            name=value.split.name,
            count=value.split.count,
            rows=value.split.rows,
            columns=value.split.columns,
            pixels=value.split.pixels,
            labels=value.split.labels,
        )
        optimizer = value.adamw
        copied_optimizer = AdamWHyperparameters(
            learning_rate=optimizer.learning_rate,
            beta1=optimizer.beta1,
            beta2=optimizer.beta2,
            epsilon=optimizer.epsilon,
            weight_decay=optimizer.weight_decay,
        )
        rebuilt = FashionMNISTWorkload(
            split,
            tuple(value.sample_ids),
            run_seed=value.run_seed,
            model_seed=value.model_seed,
            source_commit=value.source_commit,
            model_spec=ModelSpec(),
            adamw=copied_optimizer,
        )
        after = _workload_observation(value)
        copied = _workload_observation(rebuilt)
    except LocalClusterValidationError:
        raise
    except (AttributeError, TypeError, ValueError) as error:
        raise LocalClusterValidationError("workload could not be independently rebuilt") from error
    if before != after or after != copied:
        raise LocalClusterValidationError(
            "workload identity changed or disagrees with its independent rebuild"
        )
    return rebuilt


def _copy_worker_evidence(value: CoordinatorWorkerEvidence) -> CoordinatorWorkerEvidence:
    return CoordinatorWorkerEvidence(
        rank=value.rank,
        peer_pid=value.peer_pid,
        peer_uid=value.peer_uid,
        peer_gid=value.peer_gid,
        sent_frame_bytes=value.sent_frame_bytes,
        received_frame_bytes=value.received_frame_bytes,
        channel_closed=value.channel_closed,
        hello_envelope=_copy_envelope(value.hello_envelope),
        hello_control_sha256=value.hello_control_sha256,
    )


def _copy_coordinator_evidence(
    value: LocalStepCoordinatorEvidence,
) -> LocalStepCoordinatorEvidence:
    return LocalStepCoordinatorEvidence(
        cleanup_attempted=value.cleanup_attempted,
        listener_created=value.listener_created,
        listener_closed=value.listener_closed,
        listener_path_cleanup_complete=value.listener_path_cleanup_complete,
        inflight_transport_present=value.inflight_transport_present,
        inflight_transport_closed=value.inflight_transport_closed,
        roster_authenticated=value.roster_authenticated,
        acceptance_complete=value.acceptance_complete,
        workers=tuple(_copy_worker_evidence(worker) for worker in value.workers),
        cleanup_errors=tuple(value.cleanup_errors),
        cleanup_errors_truncated=value.cleanup_errors_truncated,
    )


class LocalStepCoordinator:
    """Own coordinator state and worker channels, but never launch or signal processes.

    The lifecycle is deliberately split in two.  :meth:`bind` creates the
    child-owned endpoint and returns the trusted identity that a parent needs
    before launching sibling workers.  :meth:`accept_roster` then consumes one
    complete, parent-selected rank-to-credential roster in connection order.
    """

    __slots__ = (
        "_acceptance_complete",
        "_advertisement",
        "_channels",
        "_checkpoint_expectations",
        "_cleanup_attempted",
        "_cleanup_errors",
        "_cleanup_errors_truncated",
        "_closed",
        "_evidence_snapshots",
        "_fence",
        "_final_evidence",
        "_inflight_transport",
        "_inflight_transport_closed",
        "_inflight_transport_present",
        "_ledger",
        "_listener",
        "_listener_closed",
        "_listener_created",
        "_listener_path_cleanup_complete",
        "_owner_gid",
        "_owner_pid",
        "_owner_uid",
        "_recovery_anchors",
        "_recovery_assignments",
        "_registry",
        "_restore_required",
        "_roster_authenticated",
        "_runtime_directory",
        "_shutdown_started",
        "_socket_device",
        "_socket_inode",
        "_socket_path",
        "_state",
        "_step_committed",
        "_step_started",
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
        run_id: str,
        session_id: str,
        membership_epoch: int = 0,
        timeout_seconds: float = 30.0,
        recovery_head: VerifiedCheckpointHead | None = None,
    ) -> None:
        """Construct one cold or recovered, launch-independent coordinator."""

        owned_workload = _snapshot_workload(workload)
        validated_world_size = _world_size(world_size)
        owner_pid = os.getpid()
        owner_uid = os.geteuid()
        owner_gid = os.getegid()
        if (
            type(owner_pid) is not int
            or owner_pid <= 0
            or type(owner_uid) is not int
            or owner_uid < 0
            or type(owner_gid) is not int
            or owner_gid < 0
        ):
            raise LocalClusterValidationError("coordinator process identity is invalid")
        try:
            fence = SessionFence(
                run_id=run_id,
                session_id=session_id,
                membership_epoch=membership_epoch,
                world_size=validated_world_size,
            )
            ledger, registry, state = _initial_state(owned_workload, run_id)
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
                    workload=owned_workload,
                    ledger=ledger,
                    run_id=run_id,
                    world_size=validated_world_size,
                )
        except LocalClusterError:
            raise
        except Exception as error:
            raise LocalClusterValidationError(
                "could not construct the initial coordinator state"
            ) from error

        self._workload = owned_workload
        self._world_size = validated_world_size
        self._runtime_directory = _runtime_directory(runtime_directory)
        self._fence = fence
        self._timeout_seconds = _timeout(timeout_seconds)
        self._ledger = ledger
        self._registry = registry
        self._state = state
        self._checkpoint_expectations = checkpoint_expectations
        self._recovery_assignments = recovery_assignments
        self._recovery_anchors = recovery_anchors
        self._restore_required = recovery_head is not None
        self._owner_pid = owner_pid
        self._owner_uid = owner_uid
        self._owner_gid = owner_gid
        self._listener: UnixFrameListener | None = None
        self._advertisement: LocalCoordinatorAdvertisement | None = None
        self._socket_path: str | None = None
        self._socket_device: int | None = None
        self._socket_inode: int | None = None
        self._channels: dict[int, PeerChannel] = {}
        self._inflight_transport: UnixFrameTransport | None = None
        self._inflight_transport_present = False
        self._inflight_transport_closed: bool | None = None
        self._evidence_snapshots: dict[int, _CoordinatorWorkerSnapshot] = {}
        self._cleanup_errors: list[str] = []
        self._cleanup_errors_truncated = False
        self._cleanup_attempted = False
        self._listener_created = False
        self._listener_closed = False
        self._listener_path_cleanup_complete = False
        self._roster_authenticated = False
        self._acceptance_complete = False
        self._step_started = False
        self._step_committed = False
        self._shutdown_started = False
        self._closed = False
        self._final_evidence: LocalStepCoordinatorEvidence | None = None

    @property
    def committed_state(self) -> ParentStateSnapshot:
        """Return the current authoritative coordinator state."""

        return _copy_parent_state(self._state)

    @property
    def fence(self) -> SessionFence:
        """Return the immutable session fence used by every worker channel."""

        return _copy_fence(self._fence)

    @property
    def registry(self) -> TensorRegistry:
        """Return the authoritative frozen tensor registry."""

        return _copy_registry(self._registry)

    @property
    def restore_required(self) -> bool:
        """Return whether workers must install authenticated recovery state."""

        return self._restore_required

    def _record_cleanup_error(self, operation: str, error: BaseException) -> None:
        if len(self._cleanup_errors) < _MAX_COORDINATOR_CLEANUP_ERRORS:
            self._cleanup_errors.append(_error_text(operation, error))
        else:
            self._cleanup_errors_truncated = True

    def _safe_value(
        self,
        operation: str,
        getter: Callable[[], object],
        fallback: object,
    ) -> object:
        try:
            return getter()
        except BaseException as error:
            self._record_cleanup_error(operation, error)
            return fallback

    def _require_owner_identity(self) -> None:
        try:
            observed = (os.getpid(), os.geteuid(), os.getegid())
        except BaseException as error:
            raise LocalClusterValidationError(
                "could not inspect the live coordinator identity"
            ) from error
        expected = (self._owner_pid, self._owner_uid, self._owner_gid)
        if observed != expected:
            raise LocalClusterValidationError(
                "live coordinator PID, UID, or GID differs from its captured identity"
            )

    def _capture_listener_status(self) -> None:
        listener = self._listener
        if listener is None:
            return
        closed = self._safe_value(
            "listener.closed",
            lambda: listener.closed,
            False,
        )
        if type(closed) is not bool:
            self._record_cleanup_error(
                "listener.closed",
                TypeError("listener.closed must be an exact boolean"),
            )
        else:
            self._listener_closed = self._listener_closed or closed
        cleaned = self._safe_value(
            "listener.path_cleanup_complete",
            lambda: listener.path_cleanup_complete,
            False,
        )
        if type(cleaned) is not bool:
            self._record_cleanup_error(
                "listener.path_cleanup_complete",
                TypeError("listener path cleanup status must be an exact boolean"),
            )
        else:
            self._listener_path_cleanup_complete = self._listener_path_cleanup_complete or cleaned

    def _close_listener(self, *, propagate_first_error: bool = False) -> None:
        listener = self._listener
        if listener is None:
            return
        first_error: BaseException | None = None
        for _ in range(2):
            try:
                listener.close()
            except BaseException as error:
                self._record_cleanup_error("listener.close", error)
                if first_error is None:
                    first_error = error
            self._capture_listener_status()
            if self._listener_closed and self._listener_path_cleanup_complete:
                break
        if propagate_first_error and first_error is not None:
            raise first_error

    def bind(self) -> LocalCoordinatorAdvertisement:
        """Bind exactly one child-owned listener and advertise its trusted context."""

        if self._closed:
            raise LocalClusterValidationError("LocalStepCoordinator is closed")
        if self._advertisement is not None or self._listener is not None:
            raise LocalClusterValidationError("LocalStepCoordinator can bind only once")
        try:
            self._require_owner_identity()
            listener = UnixFrameListener.bind(
                self._runtime_directory,
                f"{self._fence.session_id}.sock",
                expected_uid=self._owner_uid,
                backlog=self._world_size,
            )
            self._listener = listener
            self._listener_created = True
            self._require_owner_identity()
            socket_path = os.fspath(listener.socket_path)
            socket_device = listener.socket_device
            socket_inode = listener.socket_inode
            if (
                type(socket_path) is not str
                or type(socket_device) is not int
                or socket_device < 0
                or type(socket_inode) is not int
                or socket_inode <= 0
            ):
                raise LocalClusterProtocolError(
                    "bound listener identity is not an exact path/device/inode tuple"
                )
            self._socket_path = socket_path
            self._socket_device = socket_device
            self._socket_inode = socket_inode
            advertisement = LocalCoordinatorAdvertisement(
                socket_path=socket_path,
                coordinator_pid=self._owner_pid,
                coordinator_uid=self._owner_uid,
                coordinator_gid=self._owner_gid,
                socket_device=socket_device,
                socket_inode=socket_inode,
                fence=_copy_fence(self._fence),
                prior_state=_copy_parent_state(self._state),
                registry=_copy_registry(self._registry),
                restore_required=self._restore_required,
            )
        except BaseException:
            self.close()
            raise
        self._advertisement = _copy_advertisement(advertisement)
        return _copy_advertisement(self._advertisement)

    def worker_session_config(
        self,
        rank: int,
        *,
        coordinator_pid: int,
    ) -> WorkerSessionConfig:
        """Build one sibling-worker config bound to the advertised coordinator PID."""

        if self._closed or self._advertisement is None or self._listener is None:
            raise LocalClusterValidationError("coordinator must be bound before making configs")
        try:
            self._require_owner_identity()
        except BaseException:
            self.close()
            raise
        if type(rank) is not int or not 0 <= rank < self._world_size:
            raise LocalClusterValidationError("rank is outside the coordinator topology")
        if type(coordinator_pid) is not int or coordinator_pid != self._owner_pid:
            raise LocalClusterValidationError(
                "coordinator_pid must match the exact advertised coordinator process"
            )
        socket_path = self._socket_path
        if socket_path is None:
            raise LocalClusterProtocolError("bound coordinator socket identity is incomplete")
        return WorkerSessionConfig(
            socket_path=socket_path,
            coordinator_pid=coordinator_pid,
            coordinator_uid=self._owner_uid,
            coordinator_gid=self._owner_gid,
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

    def worker_session_configs(
        self,
        *,
        coordinator_pid: int,
    ) -> tuple[WorkerSessionConfig, ...]:
        """Build the complete rank-ordered sibling-worker configuration set."""

        return tuple(
            self.worker_session_config(rank, coordinator_pid=coordinator_pid)
            for rank in range(self._world_size)
        )

    def _validated_roster(
        self,
        roster: Mapping[int, PeerCredentials],
    ) -> dict[int, PeerCredentials]:
        if type(roster) is not dict:
            raise LocalClusterValidationError(
                "worker roster must be an exact rank-to-PeerCredentials dict"
            )
        if len(roster) != self._world_size:
            raise LocalClusterValidationError("worker roster does not cover world_size")
        ranks: list[int] = []
        peers: list[PeerCredentials] = []
        copied: dict[int, PeerCredentials] = {}
        for rank, peer in tuple(roster.items()):
            if type(rank) is not int:
                raise LocalClusterValidationError("worker roster ranks must be plain integers")
            if type(peer) is not PeerCredentials:
                raise LocalClusterValidationError(
                    "worker roster values must be exact PeerCredentials"
                )
            try:
                peer.__post_init__()
                snapshot = PeerCredentials(pid=peer.pid, uid=peer.uid, gid=peer.gid)
            except (PeerCredentialError, TypeError, ValueError) as error:
                raise LocalClusterValidationError(
                    "worker roster contains invalid peer credentials"
                ) from error
            if snapshot.uid != self._owner_uid or snapshot.gid != self._owner_gid:
                raise LocalClusterValidationError(
                    "worker roster credentials must match the coordinator user and group"
                )
            ranks.append(rank)
            peers.append(snapshot)
            copied[rank] = snapshot
        if tuple(sorted(ranks)) != tuple(range(self._world_size)):
            raise LocalClusterValidationError("worker roster ranks must be complete and contiguous")
        if len({peer.pid for peer in peers}) != self._world_size:
            raise LocalClusterValidationError("worker roster must contain unique PIDs")
        return {rank: copied[rank] for rank in range(self._world_size)}

    def _new_channel(self, transport: UnixFrameTransport, rank: int) -> PeerChannel:
        return PeerChannel(
            transport,
            run_id=self._fence.run_id,
            session_id=self._fence.session_id,
            membership_epoch=self._fence.membership_epoch,
            world_size=self._world_size,
            rank=rank,
        )

    def _capture_authenticated_channel(
        self,
        channel: PeerChannel,
        *,
        rank: int,
        peer: PeerCredentials,
        hello: ControlMessage,
    ) -> None:
        snapshot = self._evidence_snapshots[rank]
        try:
            envelope = channel.first_received_envelope
            copied_envelope = _copy_envelope(envelope)
        except BaseException as error:
            self._record_cleanup_error(f"rank {rank}.hello_envelope", error)
            raise LocalClusterProtocolError(
                f"rank {rank} HELLO envelope evidence is unavailable"
            ) from error
        expected_envelope = Envelope(
            run_id=self._fence.run_id,
            session_id=self._fence.session_id,
            membership_epoch=self._fence.membership_epoch,
            worker_id=f"worker-{rank:03d}",
            rank=rank,
            world_size=self._world_size,
            step=0,
        )
        if copied_envelope != expected_envelope:
            raise LocalClusterProtocolError(
                f"rank {rank} HELLO envelope evidence differs from its session fence"
            )
        try:
            hello_control_sha256 = hashlib.sha256(encode_control_message(hello)).hexdigest()
        except Exception as error:
            self._record_cleanup_error(f"rank {rank}.hello_control", error)
            raise LocalClusterProtocolError(
                f"rank {rank} HELLO control evidence is unavailable"
            ) from error
        snapshot.peer_pid = peer.pid
        snapshot.peer_uid = peer.uid
        snapshot.peer_gid = peer.gid
        snapshot.hello_envelope = copied_envelope
        snapshot.hello_control_sha256 = hello_control_sha256
        sent = self._safe_value(
            f"rank {rank}.sent_frame_bytes@hello",
            lambda: channel.sent_frame_bytes,
            None,
        )
        if type(sent) is int and sent >= 0:
            snapshot.sent_frame_bytes = sent
        elif sent is not None:
            self._record_cleanup_error(
                f"rank {rank}.sent_frame_bytes@hello",
                TypeError("sent frame bytes must be a non-negative plain integer"),
            )
        received = self._safe_value(
            f"rank {rank}.received_frame_bytes@hello",
            lambda: channel.received_frame_bytes,
            None,
        )
        if type(received) is int and received >= 0:
            snapshot.received_frame_bytes = received
        elif received is not None:
            self._record_cleanup_error(
                f"rank {rank}.received_frame_bytes@hello",
                TypeError("received frame bytes must be a non-negative plain integer"),
            )
        closed = self._safe_value(
            f"rank {rank}.closed@hello",
            lambda: channel.closed,
            None,
        )
        if type(closed) is bool:
            snapshot.channel_closed = closed
        elif closed is not None:
            self._record_cleanup_error(
                f"rank {rank}.closed@hello",
                TypeError("channel closed status must be an exact boolean"),
            )
        snapshot.authenticated = True

    def _capture_channel_cleanup(self, rank: int, channel: PeerChannel) -> None:
        snapshot = self._evidence_snapshots.setdefault(
            rank,
            _CoordinatorWorkerSnapshot(rank=rank),
        )
        if snapshot.cleanup_captured:
            return
        if snapshot.peer_pid is None:
            peer = self._safe_value(
                f"rank {rank}.peer@cleanup",
                lambda: channel.peer,
                None,
            )
            if type(peer) is PeerCredentials:
                try:
                    copied_peer = PeerCredentials(peer.pid, peer.uid, peer.gid)
                except BaseException as error:
                    self._record_cleanup_error(f"rank {rank}.peer@cleanup", error)
                else:
                    snapshot.peer_pid = copied_peer.pid
                    snapshot.peer_uid = copied_peer.uid
                    snapshot.peer_gid = copied_peer.gid
            elif peer is not None:
                self._record_cleanup_error(
                    f"rank {rank}.peer@cleanup",
                    TypeError("channel peer must be exact PeerCredentials"),
                )
        sent = self._safe_value(
            f"rank {rank}.sent_frame_bytes@cleanup",
            lambda: channel.sent_frame_bytes,
            None,
        )
        if type(sent) is int and sent >= 0:
            if snapshot.sent_frame_bytes is not None and sent < snapshot.sent_frame_bytes:
                self._record_cleanup_error(
                    f"rank {rank}.sent_frame_bytes@cleanup",
                    ValueError("sent frame byte evidence cannot decrease"),
                )
            else:
                snapshot.sent_frame_bytes = sent
        elif sent is not None:
            self._record_cleanup_error(
                f"rank {rank}.sent_frame_bytes@cleanup",
                TypeError("sent frame bytes must be a non-negative plain integer"),
            )
        received = self._safe_value(
            f"rank {rank}.received_frame_bytes@cleanup",
            lambda: channel.received_frame_bytes,
            None,
        )
        if type(received) is int and received >= 0:
            if (
                snapshot.received_frame_bytes is not None
                and received < snapshot.received_frame_bytes
            ):
                self._record_cleanup_error(
                    f"rank {rank}.received_frame_bytes@cleanup",
                    ValueError("received frame byte evidence cannot decrease"),
                )
            else:
                snapshot.received_frame_bytes = received
        elif received is not None:
            self._record_cleanup_error(
                f"rank {rank}.received_frame_bytes@cleanup",
                TypeError("received frame bytes must be a non-negative plain integer"),
            )
        closed = self._safe_value(
            f"rank {rank}.closed@cleanup",
            lambda: channel.closed,
            None,
        )
        if type(closed) is bool:
            if snapshot.channel_closed is True and not closed:
                self._record_cleanup_error(
                    f"rank {rank}.closed@cleanup",
                    ValueError("closed channel evidence cannot revert to open"),
                )
            else:
                snapshot.channel_closed = closed
        elif closed is not None:
            self._record_cleanup_error(
                f"rank {rank}.closed@cleanup",
                TypeError("channel closed status must be an exact boolean"),
            )
        if snapshot.hello_envelope is None:
            envelope = self._safe_value(
                f"rank {rank}.hello_envelope@cleanup",
                lambda: channel.first_received_envelope,
                None,
            )
            if envelope is None:
                pass
            elif type(envelope) is Envelope:
                try:
                    snapshot.hello_envelope = _copy_envelope(envelope)
                except BaseException as error:
                    self._record_cleanup_error(
                        f"rank {rank}.hello_envelope@cleanup",
                        error,
                    )
            else:
                self._record_cleanup_error(
                    f"rank {rank}.hello_envelope@cleanup",
                    TypeError("channel HELLO evidence must be an exact Envelope or None"),
                )
        snapshot.cleanup_captured = True

    def _close_inflight_transport(self) -> None:
        transport = self._inflight_transport
        if transport is None:
            return
        for _ in range(2):
            try:
                transport.close()
            except BaseException as error:
                self._record_cleanup_error("inflight_transport.close", error)
                continue
            break
        closed = self._safe_value(
            "inflight_transport.closed",
            lambda: transport.closed,
            None,
        )
        if type(closed) is bool:
            self._inflight_transport_closed = closed
        elif closed is not None:
            self._record_cleanup_error(
                "inflight_transport.closed",
                TypeError("transport closed status must be an exact boolean"),
            )

    def _close_channel(self, rank: int, channel: PeerChannel) -> None:
        for _ in range(2):
            try:
                channel.close()
            except BaseException as error:
                self._record_cleanup_error(f"rank {rank}.channel.close", error)
                continue
            break
        self._capture_channel_cleanup(rank, channel)

    def _validate_hello(
        self,
        channel: PeerChannel,
        *,
        rank: int,
        expected_peer: PeerCredentials,
    ) -> None:
        hello = channel.recv_control(
            MessageType.HELLO,
            step=0,
            timeout_seconds=self._timeout_seconds,
        )
        try:
            peer = channel.peer
            copied_peer = PeerCredentials(peer.pid, peer.uid, peer.gid)
        except BaseException as error:
            self._record_cleanup_error(f"rank {rank}.peer@hello", error)
            raise LocalClusterProtocolError(
                f"rank {rank} peer credentials are unavailable"
            ) from error
        expected_hello = {
            "model_schema_sha256": self._registry.model_schema_sha256,
            "pid": expected_peer.pid,
            "uid": expected_peer.uid,
        }
        if hello.body != expected_hello or copied_peer != expected_peer:
            raise LocalClusterProtocolError(
                f"rank {rank} HELLO does not match its exact roster credentials"
            )
        self._capture_authenticated_channel(
            channel,
            rank=rank,
            peer=copied_peer,
            hello=hello,
        )

    def _send_welcome(self, channel: PeerChannel, *, rank: int) -> None:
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

    def _validated_recovery_assignments(
        self,
    ) -> tuple[WorkerRecoveryAssignment, ...]:
        expectations = self._checkpoint_expectations
        if (
            not self._restore_required
            or expectations is None
            or len(self._recovery_assignments) != self._world_size
            or len(self._recovery_anchors) != self._world_size
        ):
            raise LocalClusterProtocolError("recovery session state is incomplete")
        validated: list[WorkerRecoveryAssignment] = []
        for rank in range(self._world_size):
            try:
                assignment = validate_worker_recovery_assignment(
                    self._recovery_assignments[rank],
                    expectations,
                    anchor=self._recovery_anchors[rank],
                    expected_rank=rank,
                    expected_world_size=self._world_size,
                )
            except (AttributeError, TypeError, ValueError) as error:
                raise LocalClusterProtocolError(
                    f"rank {rank} recovery assignment failed pre-send revalidation"
                ) from error
            validated.append(assignment)
        return tuple(validated)

    @staticmethod
    def _restore_begin_message(
        assignment: WorkerRecoveryAssignment,
        anchor: WorkerRecoveryAnchor,
    ) -> ControlMessage:
        return ControlMessage(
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

    def _send_restore_payload(
        self,
        channel: PeerChannel,
        assignment: WorkerRecoveryAssignment,
        anchor: WorkerRecoveryAnchor,
    ) -> None:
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

    def _verify_restore_ack(
        self,
        channel: PeerChannel,
        *,
        rank: int,
        anchor: WorkerRecoveryAnchor,
    ) -> None:
        acknowledgement = channel.recv_control(
            MessageType.RESTORE_ACK,
            step=anchor.global_step,
            timeout_seconds=self._timeout_seconds,
        )
        expected = {
            "global_step": anchor.global_step,
            "logical_root": anchor.logical_root,
            "model_root": anchor.model_root,
            "owner_root": anchor.owner_root,
            "source_commit_sha256": anchor.source_commit_sha256,
            "source_generation": anchor.source_generation,
            "source_manifest_sha256": anchor.source_manifest_sha256,
        }
        if acknowledgement.body != expected:
            raise LocalClusterProtocolError(
                f"rank {rank} RESTORE_ACK does not match authenticated recovery state"
            )

    def _restore_all(self, channels: tuple[PeerChannel, ...]) -> None:
        assignments = self._validated_recovery_assignments()
        for rank, channel in enumerate(channels):
            anchor = self._recovery_anchors[rank]
            channel.send_control(
                MessageType.RESTORE_BEGIN,
                self._restore_begin_message(assignments[rank], anchor),
                step=0,
                timeout_seconds=self._timeout_seconds,
            )
        for rank, channel in enumerate(channels):
            self._send_restore_payload(
                channel,
                assignments[rank],
                self._recovery_anchors[rank],
            )
        for rank, channel in enumerate(channels):
            self._verify_restore_ack(
                channel,
                rank=rank,
                anchor=self._recovery_anchors[rank],
            )

    def accept_roster(
        self,
        roster: Mapping[int, PeerCredentials],
    ) -> tuple[PeerChannel, ...]:
        """Accept, authenticate, welcome, and optionally restore one closed roster."""

        if self._closed:
            raise LocalClusterValidationError("LocalStepCoordinator is closed")
        listener = self._listener
        if listener is None or self._advertisement is None:
            raise LocalClusterValidationError("coordinator must bind before accepting a roster")
        if self._channels or self._roster_authenticated:
            raise LocalClusterValidationError("worker roster can be accepted only once")
        try:
            self._require_owner_identity()
            validated = self._validated_roster(roster)
            pending = dict(validated)
            rank_by_pid = {peer.pid: rank for rank, peer in validated.items()}
            while pending:
                transport = listener.accept_from_pending(
                    tuple(pending.values()),
                    fence=self._fence,
                    timeout_seconds=self._timeout_seconds,
                )
                self._inflight_transport = transport
                self._inflight_transport_present = True
                self._inflight_transport_closed = None
                self._require_owner_identity()
                try:
                    peer = transport.peer
                    observed = PeerCredentials(peer.pid, peer.uid, peer.gid)
                except BaseException as error:
                    self._record_cleanup_error("inflight_transport.peer", error)
                    raise
                try:
                    rank = rank_by_pid[observed.pid]
                except KeyError as error:
                    raise LocalClusterProtocolError(
                        "accepted peer PID is absent from the trusted roster"
                    ) from error
                if rank not in pending or observed != pending[rank]:
                    raise LocalClusterProtocolError(
                        "accepted peer is not an exact pending roster member"
                    )
                channel = self._new_channel(transport, rank)
                self._channels[rank] = channel
                self._evidence_snapshots[rank] = _CoordinatorWorkerSnapshot(rank=rank)
                self._inflight_transport = None
                self._inflight_transport_present = False
                self._inflight_transport_closed = None
                pending.pop(rank)

            channels = tuple(self._channels[rank] for rank in range(self._world_size))
            self._require_owner_identity()
            self._close_listener(propagate_first_error=True)
            if not self._listener_closed or not self._listener_path_cleanup_complete:
                raise LocalClusterProtocolError("listener cleanup is incomplete")
            for rank, channel in enumerate(channels):
                self._validate_hello(
                    channel,
                    rank=rank,
                    expected_peer=validated[rank],
                )
            self._require_owner_identity()
            self._roster_authenticated = True
            for rank, channel in enumerate(channels):
                self._send_welcome(channel, rank=rank)
            if self._restore_required:
                self._restore_all(channels)
            self._acceptance_complete = True
            return channels
        except BaseException:
            self.close()
            raise

    def _ordered_channels(
        self,
        channels: object,
    ) -> tuple[PeerChannel, ...]:
        if isinstance(channels, (str, bytes, bytearray)) or not isinstance(channels, Sequence):
            raise LocalClusterValidationError("channels must be a rank-ordered sequence")
        frozen = tuple(channels)
        if not self._roster_authenticated or len(frozen) != self._world_size:
            raise LocalClusterValidationError("channels must cover the authenticated worker roster")
        expected = tuple(self._channels[rank] for rank in range(self._world_size))
        if any(observed is not owned for observed, owned in zip(frozen, expected, strict=True)):
            raise LocalClusterValidationError(
                "channels must be the exact authenticated rank-ordered channels"
            )
        return frozen

    def _promote(self, result: DistributedStepResult) -> DistributedStepResult:
        snapshot = _copy_distributed_result(result)
        self._state = ParentStateSnapshot(
            global_step=snapshot.global_step,
            cursor=LedgerCursor(
                epoch=snapshot.next_cursor.epoch,
                batch=snapshot.next_cursor.batch,
            ),
            states=tuple(_copy_chunk_state(state) for state in snapshot.states),
            model_chunks=tuple(_copy_chunk_payload(chunk) for chunk in snapshot.model_chunks),
            logical_root=snapshot.logical_root,
        )
        return snapshot

    def run_step(
        self,
        channels: Sequence[PeerChannel],
        *,
        on_prepared: Callable[[PreparedStepCandidate], None] | None = None,
        on_commit: Callable[[DistributedStepResult], None] | None = None,
        step_fault_emitter: StepFaultEmitter | None = None,
    ) -> DistributedStepResult:
        """Run one transactional step over the exact authenticated channels."""

        if self._closed:
            raise LocalClusterValidationError("LocalStepCoordinator is closed")
        if self._step_started:
            raise LocalClusterValidationError("LocalStepCoordinator can run only one step")
        if on_prepared is not None and not callable(on_prepared):
            raise LocalClusterValidationError("on_prepared must be callable or None")
        if on_commit is not None and not callable(on_commit):
            raise LocalClusterValidationError("on_commit must be callable or None")
        committed: list[DistributedStepResult | None] = [None]
        callback_failure: list[BaseException | None] = [None]
        internal_failure: list[BaseException | None] = [None]

        def record_commit(result: DistributedStepResult) -> None:
            if committed[0] is not None:
                internal_failure[0] = LocalClusterProtocolError(
                    "distributed step reported more than one committed result"
                )
                return
            try:
                snapshot = self._promote(result)
            except BaseException as error:
                internal_failure[0] = error
                return
            committed[0] = snapshot
            if on_commit is None:
                return
            try:
                on_commit(_copy_distributed_result(snapshot))
            except BaseException as error:
                callback_failure[0] = error

        try:
            self._require_owner_identity()
            ordered = self._ordered_channels(channels)
            self._step_started = True
            state = _copy_parent_state(self._state)
            result = run_distributed_step(
                ordered,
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
                on_prepared=on_prepared,
                on_commit=record_commit,
                step_fault_emitter=step_fault_emitter,
            )
            if internal_failure[0] is not None:
                raise LocalClusterProtocolError(
                    "committed result could not be promoted authoritatively"
                ) from internal_failure[0]
            committed_snapshot = committed[0]
            if committed_snapshot is None:
                raise LocalClusterProtocolError(
                    "distributed step returned without reporting its committed result"
                )
            returned_snapshot = _copy_distributed_result(result)
            if _authoritative_result_fields(returned_snapshot) != _authoritative_result_fields(
                committed_snapshot
            ):
                raise LocalClusterProtocolError(
                    "returned distributed result differs from the promoted commit"
                )
            self._step_committed = True
            if callback_failure[0] is not None:
                raise callback_failure[0]
            return _copy_distributed_result(returned_snapshot)
        except BaseException:
            self.close()
            raise

    def shutdown(
        self,
        channels: Sequence[PeerChannel],
        *,
        step: int,
    ) -> None:
        """Perform the exact shutdown exchange without waiting for or signaling PIDs."""

        if self._closed:
            raise LocalClusterValidationError("LocalStepCoordinator is closed")
        try:
            self._require_owner_identity()
            ordered = self._ordered_channels(channels)
            if not self._step_committed:
                raise LocalClusterValidationError(
                    "shutdown requires one authoritatively committed step"
                )
            if self._shutdown_started:
                raise LocalClusterValidationError("shutdown exchange can begin only once")
            if type(step) is not int or step != self._state.global_step:
                raise LocalClusterValidationError(
                    "shutdown step must equal the authoritative committed global_step"
                )
            self._shutdown_started = True
            message = ControlMessage(ControlKind.SHUTDOWN, {"reason": _SHUTDOWN_REASON})
            for channel in ordered:
                channel.send_control(
                    MessageType.SHUTDOWN,
                    message,
                    step=step,
                    timeout_seconds=self._timeout_seconds,
                )
            for rank, channel in enumerate(ordered):
                echoed = channel.recv_control(
                    MessageType.SHUTDOWN,
                    step=step,
                    timeout_seconds=self._timeout_seconds,
                )
                if echoed != message:
                    raise LocalClusterProtocolError(f"rank {rank} did not echo SHUTDOWN exactly")
        except BaseException:
            self.close()
            raise

    def evidence(self) -> LocalStepCoordinatorEvidence:
        """Return a detached stable snapshot without consulting live resources."""

        if self._final_evidence is not None:
            return _copy_coordinator_evidence(self._final_evidence)
        return _copy_coordinator_evidence(self._build_evidence())

    def _build_evidence(self) -> LocalStepCoordinatorEvidence:
        workers = tuple(
            CoordinatorWorkerEvidence(
                rank=snapshot.rank,
                peer_pid=snapshot.peer_pid,
                peer_uid=snapshot.peer_uid,
                peer_gid=snapshot.peer_gid,
                sent_frame_bytes=snapshot.sent_frame_bytes,
                received_frame_bytes=snapshot.received_frame_bytes,
                channel_closed=snapshot.channel_closed,
                hello_envelope=_copy_envelope(snapshot.hello_envelope),
                hello_control_sha256=snapshot.hello_control_sha256,
            )
            for _, snapshot in sorted(self._evidence_snapshots.items())
        )
        return LocalStepCoordinatorEvidence(
            cleanup_attempted=self._cleanup_attempted,
            listener_created=self._listener_created,
            listener_closed=self._listener_closed,
            listener_path_cleanup_complete=self._listener_path_cleanup_complete,
            inflight_transport_present=self._inflight_transport_present,
            inflight_transport_closed=self._inflight_transport_closed,
            roster_authenticated=self._roster_authenticated,
            acceptance_complete=self._acceptance_complete,
            workers=workers,
            cleanup_errors=tuple(self._cleanup_errors),
            cleanup_errors_truncated=self._cleanup_errors_truncated,
        )

    def close(self) -> LocalStepCoordinatorEvidence:
        """Best-effort close all owned IPC resources without touching processes."""

        if self._final_evidence is not None:
            return _copy_coordinator_evidence(self._final_evidence)
        self._cleanup_attempted = True
        self._close_inflight_transport()
        for rank, channel in sorted(self._channels.items()):
            self._close_channel(rank, channel)
        self._close_listener()
        self._closed = True
        final = self._build_evidence()
        self._final_evidence = _copy_coordinator_evidence(final)
        return _copy_coordinator_evidence(self._final_evidence)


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
                    cleanup_errors.append(_error_text("worker evidence", error))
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
                errors.append(_error_text("worker channel close", error))
        if listener is not None:
            for _ in range(2):
                try:
                    listener.close()
                except BaseException as error:
                    errors.append(_error_text("listener close", error))
                if listener.cleanup_complete:
                    break
        statuses: tuple[WorkerStatus, ...] = ()
        for _ in range(2):
            try:
                statuses = processes.close()
            except BaseException as error:
                errors.append(_error_text("process set close", error))
                continue
            break
        if not statuses:
            try:
                statuses = processes.statuses
            except BaseException as error:
                errors.append(_error_text("process status", error))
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
    "CoordinatorWorkerEvidence",
    "LocalClusterCleanupEvidence",
    "LocalClusterCommitUncertainError",
    "LocalClusterError",
    "LocalClusterExecutionError",
    "LocalClusterPostcommitError",
    "LocalClusterPrecommitError",
    "LocalClusterProtocolError",
    "LocalClusterResult",
    "LocalClusterValidationError",
    "LocalCoordinatorAdvertisement",
    "LocalProcessCluster",
    "LocalStepCoordinator",
    "LocalStepCoordinatorEvidence",
    "ParentStateSnapshot",
    "WorkerCommandFactory",
    "WorkerEvidence",
]
