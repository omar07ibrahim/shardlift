"""Pure coordinator orchestration for one transactional distributed step."""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Protocol

from shardlift.adamw import AdamWHyperparameters
from shardlift.canonical import JSONValue
from shardlift.ledger import LOGICAL_SLOT_COUNT, BatchPlan, DataLedger, LedgerCursor
from shardlift.messages import (
    ControlKind,
    ControlMessage,
    TensorChunkMessage,
    TensorRole,
    step_cursor_sha256,
    step_sample_ids_sha256,
)
from shardlift.placement import balanced_ownership, owner_for_ordinal
from shardlift.protocol import MessageType
from shardlift.step_faults import StepFaultBarrier, StepFaultEmitter
from shardlift.tensor_runtime import (
    MAX_STEP,
    ChunkPayload,
    TensorAdamWChunkState,
    TensorRegistry,
    logical_run_state_root,
    model_state_root_from_chunks,
    optimizer_state_root,
    owner_state_root,
    training_state_root_from_payloads,
)

_HEX_64 = re.compile(r"[0-9a-f]{64}\Z")


class CoordinatorChannel(Protocol):
    """Structural subset of ``PeerChannel`` required by the coordinator."""

    @property
    def sent_frame_bytes(self) -> int: ...

    @property
    def received_frame_bytes(self) -> int: ...

    @property
    def closed(self) -> bool: ...

    def send_control(
        self,
        message_type: MessageType,
        message: ControlMessage,
        *,
        step: int,
        timeout_seconds: float | None = None,
    ) -> None: ...

    def recv_control(
        self,
        message_type: MessageType,
        *,
        step: int,
        timeout_seconds: float | None = None,
    ) -> ControlMessage: ...

    def send_tensor(
        self,
        message_type: MessageType,
        message: TensorChunkMessage,
        *,
        step: int,
        timeout_seconds: float | None = None,
    ) -> None: ...

    def recv_tensor(
        self,
        message_type: MessageType,
        *,
        expected_role: TensorRole,
        step: int,
        timeout_seconds: float | None = None,
    ) -> TensorChunkMessage: ...

    def close(self) -> None: ...


class DistributedStepError(RuntimeError):
    """The coordinator rejected or could not atomically commit one step."""


class DistributedCommitUncertainError(DistributedStepError):
    """A commit frame was attempted, so the worker commit outcome must be reconciled.

    The caller MUST terminate the entire worker session and reload every rank
    from the authoritative prior committed state before attempting more work.
    """


@dataclass(frozen=True, slots=True)
class ChannelByteDelta:
    """Best-effort frame-stream byte change; ``None`` means unavailable."""

    rank: int
    sent_frame_bytes: int | None
    received_frame_bytes: int | None


@dataclass(frozen=True, slots=True)
class StepEventCounts:
    """Exact semantic event counts for one successfully committed step."""

    step_plans: int
    gradient_ready: int
    gradient_pulls: int
    gradient_chunks_received: int
    gradient_relays: int
    owner_update_tensors: int
    install_chunks: int
    install_acks: int
    step_ready: int
    step_commits: int
    step_commit_acks: int


@dataclass(frozen=True, slots=True)
class DistributedStepResult:
    """Immutable logical result exposed only after every commit acknowledgement."""

    global_step: int
    next_cursor: LedgerCursor
    states: tuple[TensorAdamWChunkState, ...]
    model_chunks: tuple[ChunkPayload, ...]
    model_root: str
    optimizer_root: str
    training_root: str
    logical_root: str
    events: StepEventCounts
    channel_bytes: tuple[ChannelByteDelta, ...]


@dataclass(frozen=True, slots=True)
class PreparedStepCandidate:
    """Authoritative target state staged before the first commit frame is attempted."""

    global_step: int
    next_cursor: LedgerCursor
    states: tuple[TensorAdamWChunkState, ...]
    model_root: str
    optimizer_root: str
    training_root: str
    logical_root: str


def _copy_chunk_state(state: TensorAdamWChunkState) -> TensorAdamWChunkState:
    return TensorAdamWChunkState(
        chunk_id=state.chunk_id,
        parameter=state.parameter,
        first_moment=state.first_moment,
        second_moment=state.second_moment,
        step=state.step,
    )


def _copy_prepared_candidate(candidate: PreparedStepCandidate) -> PreparedStepCandidate:
    """Return a callback-owned snapshot with no shared mutable dataclass objects."""

    return PreparedStepCandidate(
        global_step=candidate.global_step,
        next_cursor=LedgerCursor(
            epoch=candidate.next_cursor.epoch,
            batch=candidate.next_cursor.batch,
        ),
        states=tuple(_copy_chunk_state(state) for state in candidate.states),
        model_root=candidate.model_root,
        optimizer_root=candidate.optimizer_root,
        training_root=candidate.training_root,
        logical_root=candidate.logical_root,
    )


def _copy_step_result(result: DistributedStepResult) -> DistributedStepResult:
    """Return an isolated callback view of one already committed result."""

    events = result.events
    return DistributedStepResult(
        global_step=result.global_step,
        next_cursor=LedgerCursor(
            epoch=result.next_cursor.epoch,
            batch=result.next_cursor.batch,
        ),
        states=tuple(_copy_chunk_state(state) for state in result.states),
        model_chunks=tuple(
            ChunkPayload(chunk_id=chunk.chunk_id, payload=chunk.payload)
            for chunk in result.model_chunks
        ),
        model_root=result.model_root,
        optimizer_root=result.optimizer_root,
        training_root=result.training_root,
        logical_root=result.logical_root,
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
        channel_bytes=tuple(
            ChannelByteDelta(
                rank=delta.rank,
                sent_frame_bytes=delta.sent_frame_bytes,
                received_frame_bytes=delta.received_frame_bytes,
            )
            for delta in result.channel_bytes
        ),
    )


@dataclass(slots=True)
class _MutableCounts:
    step_plans: int = 0
    gradient_ready: int = 0
    gradient_pulls: int = 0
    gradient_chunks_received: int = 0
    gradient_relays: int = 0
    owner_update_tensors: int = 0
    install_chunks: int = 0
    install_acks: int = 0
    step_ready: int = 0
    step_commits: int = 0
    step_commit_acks: int = 0

    def freeze(self) -> StepEventCounts:
        return StepEventCounts(
            step_plans=self.step_plans,
            gradient_ready=self.gradient_ready,
            gradient_pulls=self.gradient_pulls,
            gradient_chunks_received=self.gradient_chunks_received,
            gradient_relays=self.gradient_relays,
            owner_update_tensors=self.owner_update_tensors,
            install_chunks=self.install_chunks,
            install_acks=self.install_acks,
            step_ready=self.step_ready,
            step_commits=self.step_commits,
            step_commit_acks=self.step_commit_acks,
        )


def _digest(value: object, *, name: str) -> str:
    if type(value) is not str or _HEX_64.fullmatch(value) is None:
        raise DistributedStepError(f"{name} must be lowercase SHA-256 hexadecimal")
    return value


def _timeout(value: float | None) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise DistributedStepError("timeout_seconds must be finite and positive")
    converted = float(value)
    if not math.isfinite(converted) or converted <= 0.0:
        raise DistributedStepError("timeout_seconds must be finite and positive")
    return converted


def _step_fault_emitter(value: object) -> StepFaultEmitter | None:
    if value is None:
        return None
    if type(value) is not StepFaultEmitter:
        raise DistributedStepError("step_fault_emitter must be an exact StepFaultEmitter or None")
    return value


def _control_body(message: ControlMessage, expected: dict[str, JSONValue], *, name: str) -> None:
    if not isinstance(message, ControlMessage) or message.body != expected:
        raise DistributedStepError(f"{name} payload does not match the active step")


def _tensor_identity(
    message: TensorChunkMessage,
    *,
    chunk_id: str,
    chunk_ordinal: int,
    element_count: int,
    global_step: int,
    role: TensorRole,
    slot_index: int | None,
    name: str,
) -> None:
    if not isinstance(message, TensorChunkMessage):
        raise DistributedStepError(f"{name} must be TensorChunkMessage")
    observed = (
        message.chunk_id,
        message.chunk_ordinal,
        message.element_count,
        message.global_step,
        message.role,
        message.slot_index,
    )
    expected = (
        chunk_id,
        chunk_ordinal,
        element_count,
        global_step,
        role,
        slot_index,
    )
    if observed != expected:
        raise DistributedStepError(f"{name} identity does not match the canonical schedule")


def _close_all(channels: Sequence[CoordinatorChannel]) -> None:
    for channel in channels:
        try:
            channel.close()
        except BaseException:
            pass


def _post_commit_counter_delta(current: object, start: int) -> int | None:
    """Return one non-negative counter delta without jeopardizing a commit."""
    if type(current) is not int:
        return None
    delta = current - start
    return delta if delta >= 0 else None


def _result_with_channel_bytes(
    result: DistributedStepResult,
    channel_bytes: tuple[ChannelByteDelta, ...],
) -> DistributedStepResult:
    """Copy a prebuilt committed result with best-effort transport telemetry."""
    return DistributedStepResult(
        global_step=result.global_step,
        next_cursor=result.next_cursor,
        states=result.states,
        model_chunks=result.model_chunks,
        model_root=result.model_root,
        optimizer_root=result.optimizer_root,
        training_root=result.training_root,
        logical_root=result.logical_root,
        events=result.events,
        channel_bytes=channel_bytes,
    )


def _post_commit_result(
    result: DistributedStepResult,
    channels: tuple[CoordinatorChannel, ...],
    byte_starts: tuple[tuple[int, int], ...],
) -> DistributedStepResult:
    """Enrich an authoritative result without allowing telemetry to reverse commit."""
    try:
        channel_bytes: list[ChannelByteDelta] = []
        for rank, (channel, start) in enumerate(zip(channels, byte_starts, strict=True)):
            try:
                sent_current: object = channel.sent_frame_bytes
            except BaseException:
                sent_current = None
            try:
                received_current: object = channel.received_frame_bytes
            except BaseException:
                received_current = None
            sent = _post_commit_counter_delta(sent_current, start[0])
            received = _post_commit_counter_delta(received_current, start[1])
            channel_bytes.append(ChannelByteDelta(rank, sent, received))
        return _result_with_channel_bytes(result, tuple(channel_bytes))
    except BaseException:
        return result


def _freeze_channels(
    channels: Sequence[CoordinatorChannel], world_size: int
) -> tuple[CoordinatorChannel, ...]:
    frozen = tuple(channels)
    if type(world_size) is not int or not 1 <= world_size <= LOGICAL_SLOT_COUNT:
        raise DistributedStepError("world_size must be an integer in [1, 12]")
    if len(frozen) != world_size:
        raise DistributedStepError("channels must contain exactly one entry per rank")
    if len({id(channel) for channel in frozen}) != world_size:
        raise DistributedStepError("channels must contain distinct rank connections")
    return frozen


def _validate_committed(
    *,
    world_size: int,
    ledger: DataLedger,
    cursor: LedgerCursor,
    run_id: str,
    config_sha256: str,
    dataset_sha256: str,
    registry: TensorRegistry,
    hyperparameters: AdamWHyperparameters,
    committed_states: Sequence[TensorAdamWChunkState],
    committed_model_chunks: Sequence[ChunkPayload],
    global_step: int,
) -> tuple[
    BatchPlan,
    tuple[TensorAdamWChunkState, ...],
    tuple[ChunkPayload, ...],
    str,
]:
    if not isinstance(ledger, DataLedger):
        raise DistributedStepError("ledger must be DataLedger")
    if not isinstance(cursor, LedgerCursor):
        raise DistributedStepError("cursor must be LedgerCursor")
    if not isinstance(registry, TensorRegistry):
        raise DistributedStepError("registry must be TensorRegistry")
    if not isinstance(hyperparameters, AdamWHyperparameters):
        raise DistributedStepError("hyperparameters must be AdamWHyperparameters")
    _digest(run_id, name="run_id")
    validated_config = _digest(config_sha256, name="config_sha256")
    validated_dataset = _digest(dataset_sha256, name="dataset_sha256")
    if validated_config != ledger.config_sha256:
        raise DistributedStepError("config_sha256 does not match the data ledger")
    if validated_dataset != ledger.dataset_sha256:
        raise DistributedStepError("dataset_sha256 does not match the data ledger")
    if type(global_step) is not int or not 0 <= global_step < MAX_STEP:
        raise DistributedStepError("global_step must be a non-negative advanceable integer")
    plan = ledger.plan(cursor, world_size=world_size)
    cursor_step = cursor.epoch * ledger.batches_per_epoch + cursor.batch
    if cursor_step != global_step:
        raise DistributedStepError("global_step does not match the canonical data cursor")

    states = tuple(committed_states)
    model_chunks = tuple(committed_model_chunks)
    if len(states) != len(registry.chunks) or not all(
        isinstance(state, TensorAdamWChunkState) for state in states
    ):
        raise DistributedStepError("committed_states must cover the complete registry")
    if any(state.step != global_step for state in states):
        raise DistributedStepError("committed optimizer steps do not match global_step")
    if len(model_chunks) != len(registry.chunks) or not all(
        isinstance(chunk, ChunkPayload) for chunk in model_chunks
    ):
        raise DistributedStepError("committed_model_chunks must cover the complete registry")
    validated_states = states
    validated_chunks = model_chunks
    training_state_root_from_payloads(
        validated_chunks,
        validated_states,
        registry,
        hyperparameters,
    )
    committed_model_root = model_state_root_from_chunks(validated_chunks, registry)
    return plan, validated_states, validated_chunks, committed_model_root


def _step_plan_body(
    plan: BatchPlan,
    *,
    model_root: str,
    rank: int,
) -> dict[str, JSONValue]:
    sample_ids: list[JSONValue] = [sample_id for sample_id in plan.sample_ids]
    slot_indices: list[JSONValue] = [slot for slot in plan.placements[rank].slot_indices]
    return {
        "cursor": {"batch": plan.cursor.batch, "epoch": plan.cursor.epoch},
        "cursor_sha256": step_cursor_sha256(
            epoch=plan.cursor.epoch,
            batch=plan.cursor.batch,
        ),
        "ledger_sha256": plan.ledger_sha256,
        "model_root": model_root,
        "next_cursor": {
            "batch": plan.next_cursor.batch,
            "epoch": plan.next_cursor.epoch,
        },
        "next_cursor_sha256": step_cursor_sha256(
            epoch=plan.next_cursor.epoch,
            batch=plan.next_cursor.batch,
        ),
        "sample_ids": sample_ids,
        "sample_ids_sha256": step_sample_ids_sha256(plan.sample_ids),
        "slot_indices": slot_indices,
    }


def _run_distributed_step(
    channels: tuple[CoordinatorChannel, ...],
    *,
    world_size: int,
    ledger: DataLedger,
    cursor: LedgerCursor,
    run_id: str,
    config_sha256: str,
    dataset_sha256: str,
    registry: TensorRegistry,
    hyperparameters: AdamWHyperparameters,
    committed_states: Sequence[TensorAdamWChunkState],
    committed_model_chunks: Sequence[ChunkPayload],
    global_step: int,
    timeout_seconds: float | None,
    on_prepared: Callable[[PreparedStepCandidate], None] | None,
    on_commit: Callable[[DistributedStepResult], None] | None,
    step_fault_emitter: StepFaultEmitter | None = None,
) -> DistributedStepResult:
    timeout = _timeout(timeout_seconds)
    if on_commit is not None and not callable(on_commit):
        raise DistributedStepError("on_commit must be callable or None")
    if on_prepared is not None and not callable(on_prepared):
        raise DistributedStepError("on_prepared must be callable or None")
    fault_emitter = _step_fault_emitter(step_fault_emitter)
    plan, _, _, committed_model_root = _validate_committed(
        world_size=world_size,
        ledger=ledger,
        cursor=cursor,
        run_id=run_id,
        config_sha256=config_sha256,
        dataset_sha256=dataset_sha256,
        registry=registry,
        hyperparameters=hyperparameters,
        committed_states=committed_states,
        committed_model_chunks=committed_model_chunks,
        global_step=global_step,
    )
    target_step = global_step + 1
    counts = _MutableCounts()
    byte_starts = tuple(
        (channel.sent_frame_bytes, channel.received_frame_bytes) for channel in channels
    )

    sample_ids_sha256 = step_sample_ids_sha256(plan.sample_ids)
    for rank, channel in enumerate(channels):
        channel.send_control(
            MessageType.STEP_PLAN,
            ControlMessage(
                ControlKind.STEP_PLAN,
                _step_plan_body(plan, model_root=committed_model_root, rank=rank),
            ),
            step=target_step,
            timeout_seconds=timeout,
        )
        counts.step_plans += 1

    for rank, channel in enumerate(channels):
        expected: dict[str, JSONValue] = {
            "model_root": committed_model_root,
            "sample_ids_sha256": sample_ids_sha256,
            "slot_indices": [slot for slot in plan.placements[rank].slot_indices],
        }
        ready = channel.recv_control(
            MessageType.GRADIENT_READY,
            step=target_step,
            timeout_seconds=timeout,
        )
        _control_body(ready, expected, name=f"rank {rank} GRADIENT_READY")
        counts.gradient_ready += 1

    if fault_emitter is not None:
        try:
            fault_emitter.emit(
                StepFaultBarrier.COORDINATOR_AFTER_ALL_GRADIENT_READY,
                prior_step=global_step,
                committed_step=global_step,
                target_state_root=None,
            )
        except BaseException as error:
            raise DistributedStepError(
                "coordinator step fault callback failed before the commit barrier"
            ) from error

    ownership = balanced_ownership(len(registry.chunks), world_size)
    pending_states: list[TensorAdamWChunkState] = []
    pending_model_chunks: list[ChunkPayload] = []
    for chunk in registry.chunks:
        owner = owner_for_ordinal(chunk.ordinal, ownership)
        element_count = chunk.element_end - chunk.element_start
        for slot_index in range(LOGICAL_SLOT_COUNT):
            source = slot_index % world_size
            channels[source].send_control(
                MessageType.GRADIENT_PULL,
                ControlMessage(
                    ControlKind.GRADIENT_PULL,
                    {
                        "chunk_id": chunk.chunk_id,
                        "chunk_ordinal": chunk.ordinal,
                        "slot_index": slot_index,
                    },
                ),
                step=target_step,
                timeout_seconds=timeout,
            )
            counts.gradient_pulls += 1
            gradient = channels[source].recv_tensor(
                MessageType.GRADIENT_CHUNK,
                expected_role=TensorRole.GRADIENT,
                step=target_step,
                timeout_seconds=timeout,
            )
            _tensor_identity(
                gradient,
                chunk_id=chunk.chunk_id,
                chunk_ordinal=chunk.ordinal,
                element_count=element_count,
                global_step=target_step,
                role=TensorRole.GRADIENT,
                slot_index=slot_index,
                name="gradient chunk",
            )
            counts.gradient_chunks_received += 1
            channels[owner].send_tensor(
                MessageType.GRADIENT_CHUNK,
                gradient,
                step=target_step,
                timeout_seconds=timeout,
            )
            counts.gradient_relays += 1

        owner_payloads: dict[TensorRole, bytes] = {}
        for role in (
            TensorRole.PARAMETER,
            TensorRole.FIRST_MOMENT,
            TensorRole.SECOND_MOMENT,
        ):
            update = channels[owner].recv_tensor(
                MessageType.OWNER_UPDATE,
                expected_role=role,
                step=target_step,
                timeout_seconds=timeout,
            )
            _tensor_identity(
                update,
                chunk_id=chunk.chunk_id,
                chunk_ordinal=chunk.ordinal,
                element_count=element_count,
                global_step=target_step,
                role=role,
                slot_index=None,
                name="owner update",
            )
            owner_payloads[role] = update.tensor
            counts.owner_update_tensors += 1
        state = TensorAdamWChunkState(
            chunk.chunk_id,
            owner_payloads[TensorRole.PARAMETER],
            owner_payloads[TensorRole.FIRST_MOMENT],
            owner_payloads[TensorRole.SECOND_MOMENT],
            target_step,
        )
        pending_states.append(state)
        pending_model_chunks.append(ChunkPayload(chunk.chunk_id, state.parameter))

    states = tuple(pending_states)
    model_chunks = tuple(pending_model_chunks)
    model_root = model_state_root_from_chunks(model_chunks, registry)
    optimizer_root = optimizer_state_root(states, registry, hyperparameters)
    training_root = training_state_root_from_payloads(
        model_chunks,
        states,
        registry,
        hyperparameters,
    )

    for chunk, payload in zip(registry.chunks, model_chunks, strict=True):
        parameter_sha256 = hashlib.sha256(payload.payload).hexdigest()
        message = TensorChunkMessage(
            role=TensorRole.PARAMETER,
            chunk_id=chunk.chunk_id,
            chunk_ordinal=chunk.ordinal,
            global_step=target_step,
            element_count=chunk.element_end - chunk.element_start,
            tensor=payload.payload,
        )
        for rank, channel in enumerate(channels):
            channel.send_tensor(
                MessageType.INSTALL_CHUNK,
                message,
                step=target_step,
                timeout_seconds=timeout,
            )
            counts.install_chunks += 1
            ack = channel.recv_control(
                MessageType.INSTALL_ACK,
                step=target_step,
                timeout_seconds=timeout,
            )
            _control_body(
                ack,
                {"chunk_id": chunk.chunk_id, "parameter_sha256": parameter_sha256},
                name=f"rank {rank} INSTALL_ACK",
            )
            counts.install_acks += 1

    for rank, channel in enumerate(channels):
        owner_range = ownership[rank]
        expected_owner_root = owner_state_root(
            states[owner_range.start : owner_range.end],
            registry,
            hyperparameters,
            world_size=world_size,
            rank=rank,
            expected_step=target_step,
        )
        ready = channel.recv_control(
            MessageType.STEP_READY,
            step=target_step,
            timeout_seconds=timeout,
        )
        _control_body(
            ready,
            {"model_root": model_root, "owner_state_root": expected_owner_root},
            name=f"rank {rank} STEP_READY",
        )
        counts.step_ready += 1

    next_cursor_sha256 = step_cursor_sha256(
        epoch=plan.next_cursor.epoch,
        batch=plan.next_cursor.batch,
    )
    logical_root = logical_run_state_root(
        run_id=run_id,
        config_sha256=config_sha256,
        dataset_sha256=dataset_sha256,
        model_schema_sha256=registry.model_schema_sha256,
        global_step=target_step,
        next_cursor_sha256=next_cursor_sha256,
        model_root=model_root,
        optimizer_root=optimizer_root,
    )
    prepared_candidate = PreparedStepCandidate(
        global_step=target_step,
        next_cursor=plan.next_cursor,
        states=states,
        model_root=model_root,
        optimizer_root=optimizer_root,
        training_root=training_root,
        logical_root=logical_root,
    )
    if on_prepared is not None:
        try:
            on_prepared(_copy_prepared_candidate(prepared_candidate))
        except BaseException as error:
            raise DistributedStepError(
                "prepared step callback failed before the first commit frame"
            ) from error
    commit = ControlMessage(
        ControlKind.STEP_COMMIT,
        {
            "model_root": model_root,
            "next_cursor_sha256": next_cursor_sha256,
            "optimizer_root": optimizer_root,
            "state_root": logical_root,
        },
    )
    acknowledged_ranks: list[int] = []
    try:
        for channel in channels:
            channel.send_control(
                MessageType.STEP_COMMIT,
                commit,
                step=target_step,
                timeout_seconds=timeout,
            )
            counts.step_commits += 1
        for rank, channel in enumerate(channels):
            ack = channel.recv_control(
                MessageType.STEP_COMMIT_ACK,
                step=target_step,
                timeout_seconds=timeout,
            )
            _control_body(
                ack,
                {"state_root": logical_root},
                name=f"rank {rank} STEP_COMMIT_ACK",
            )
            counts.step_commit_acks += 1
            acknowledged_ranks.append(rank)
            if fault_emitter is not None and len(acknowledged_ranks) < world_size:
                fault_emitter.emit(
                    StepFaultBarrier.COORDINATOR_AFTER_COMMIT_ACKS,
                    prior_step=global_step,
                    committed_step=global_step,
                    target_state_root=logical_root,
                    acknowledged_ranks=tuple(acknowledged_ranks),
                )
    except BaseException as error:
        raise DistributedCommitUncertainError(
            "distributed commit outcome is uncertain; caller MUST terminate the entire "
            "worker session and reload all ranks from the authoritative prior state"
        ) from error
    committed_result = DistributedStepResult(
        global_step=prepared_candidate.global_step,
        next_cursor=prepared_candidate.next_cursor,
        states=prepared_candidate.states,
        model_chunks=model_chunks,
        model_root=prepared_candidate.model_root,
        optimizer_root=prepared_candidate.optimizer_root,
        training_root=prepared_candidate.training_root,
        logical_root=prepared_candidate.logical_root,
        events=counts.freeze(),
        channel_bytes=tuple(ChannelByteDelta(rank, None, None) for rank in range(world_size)),
    )
    try:
        if on_commit is not None:
            on_commit(_copy_step_result(committed_result))
    except BaseException:
        return committed_result
    try:
        return _post_commit_result(committed_result, channels, byte_starts)
    except BaseException:
        return committed_result


def run_distributed_step(
    channels: Sequence[CoordinatorChannel],
    *,
    world_size: int,
    ledger: DataLedger,
    cursor: LedgerCursor,
    run_id: str,
    config_sha256: str,
    dataset_sha256: str,
    registry: TensorRegistry,
    hyperparameters: AdamWHyperparameters,
    committed_states: Sequence[TensorAdamWChunkState],
    committed_model_chunks: Sequence[ChunkPayload],
    global_step: int,
    timeout_seconds: float | None = None,
    on_prepared: Callable[[PreparedStepCandidate], None] | None = None,
    on_commit: Callable[[DistributedStepResult], None] | None = None,
    step_fault_emitter: StepFaultEmitter | None = None,
) -> DistributedStepResult:
    """Run exactly one fail-closed coordinator step over rank-ordered channels."""
    try:
        frozen = _freeze_channels(channels, world_size)
    except BaseException as error:
        try:
            candidates = tuple(channels)
        except BaseException:
            candidates = ()
        _close_all(candidates)
        if isinstance(error, DistributedStepError):
            raise
        if not isinstance(error, Exception):
            raise
        raise DistributedStepError("could not freeze coordinator channels") from error
    try:
        return _run_distributed_step(
            frozen,
            world_size=world_size,
            ledger=ledger,
            cursor=cursor,
            run_id=run_id,
            config_sha256=config_sha256,
            dataset_sha256=dataset_sha256,
            registry=registry,
            hyperparameters=hyperparameters,
            committed_states=committed_states,
            committed_model_chunks=committed_model_chunks,
            global_step=global_step,
            timeout_seconds=timeout_seconds,
            on_prepared=on_prepared,
            on_commit=on_commit,
            step_fault_emitter=step_fault_emitter,
        )
    except BaseException as error:
        _close_all(frozen)
        if isinstance(error, DistributedStepError):
            raise
        if not isinstance(error, Exception):
            raise
        raise DistributedStepError("distributed step failed before the commit barrier") from error


__all__ = [
    "ChannelByteDelta",
    "CoordinatorChannel",
    "DistributedCommitUncertainError",
    "DistributedStepError",
    "DistributedStepResult",
    "PreparedStepCandidate",
    "StepEventCounts",
    "run_distributed_step",
]
