"""Synchronous semantic worker loop over one validated :class:`PeerChannel`."""

from __future__ import annotations

import math
import os
from collections.abc import Callable
from dataclasses import dataclass
from typing import cast

from shardlift.channel import PeerChannel
from shardlift.checkpoint_authority import CheckpointExpectations
from shardlift.checkpoint_recovery import (
    WorkerRecoveryAnchor,
    worker_recovery_assignment_from_stream,
)
from shardlift.checkpoint_schema import MAX_SCHEMA_INTEGER
from shardlift.ledger import LOGICAL_SLOT_COUNT, LedgerCursor
from shardlift.messages import (
    ControlKind,
    ControlMessage,
    TensorChunkMessage,
    TensorRole,
)
from shardlift.placement import ChunkSpec, balanced_ownership, owner_for_ordinal
from shardlift.protocol import MessageType
from shardlift.state_roots import ChunkPayload, TensorAdamWChunkState
from shardlift.step_faults import StepFaultBarrier, StepFaultEmitter
from shardlift.worker_runtime import (
    SlotTensorProvider,
    WorkerRuntime,
)


class WorkerLoopError(RuntimeError):
    """The semantic worker session failed and was closed after rollback."""


@dataclass(frozen=True, slots=True)
class WorkerLoopCounts:
    """Exact semantic message counts for one successful worker session."""

    hello_sent: int
    welcome_received: int
    restore_begins: int
    restore_chunks: int
    restore_acks_sent: int
    step_plans: int
    gradient_ready_sent: int
    gradient_pulls: int
    gradient_chunks_sent: int
    gradient_relays_received: int
    owner_update_tensors_sent: int
    install_chunks: int
    install_acks_sent: int
    step_ready_sent: int
    step_commits: int
    step_commit_acks_sent: int
    shutdown_received: int
    shutdown_acks_sent: int


@dataclass(slots=True)
class _MutableCounts:
    hello_sent: int = 0
    welcome_received: int = 0
    restore_begins: int = 0
    restore_chunks: int = 0
    restore_acks_sent: int = 0
    step_plans: int = 0
    gradient_ready_sent: int = 0
    gradient_pulls: int = 0
    gradient_chunks_sent: int = 0
    gradient_relays_received: int = 0
    owner_update_tensors_sent: int = 0
    install_chunks: int = 0
    install_acks_sent: int = 0
    step_ready_sent: int = 0
    step_commits: int = 0
    step_commit_acks_sent: int = 0
    shutdown_received: int = 0
    shutdown_acks_sent: int = 0

    def freeze(self) -> WorkerLoopCounts:
        return WorkerLoopCounts(
            hello_sent=self.hello_sent,
            welcome_received=self.welcome_received,
            restore_begins=self.restore_begins,
            restore_chunks=self.restore_chunks,
            restore_acks_sent=self.restore_acks_sent,
            step_plans=self.step_plans,
            gradient_ready_sent=self.gradient_ready_sent,
            gradient_pulls=self.gradient_pulls,
            gradient_chunks_sent=self.gradient_chunks_sent,
            gradient_relays_received=self.gradient_relays_received,
            owner_update_tensors_sent=self.owner_update_tensors_sent,
            install_chunks=self.install_chunks,
            install_acks_sent=self.install_acks_sent,
            step_ready_sent=self.step_ready_sent,
            step_commits=self.step_commits,
            step_commit_acks_sent=self.step_commit_acks_sent,
            shutdown_received=self.shutdown_received,
            shutdown_acks_sent=self.shutdown_acks_sent,
        )


@dataclass(frozen=True, slots=True)
class WorkerLoopResult:
    """Committed rank state and transport evidence after graceful shutdown."""

    rank: int
    world_size: int
    completed_steps: int
    committed_step: int
    committed_cursor: LedgerCursor
    model_root: str
    owner_state_root: str
    global_state_root: str
    shutdown_reason: str
    counts: WorkerLoopCounts
    sent_frame_bytes: int
    received_frame_bytes: int


def _step_count(value: object) -> int:
    if type(value) is not int or value < 0:
        raise WorkerLoopError("max_steps must be a non-negative integer")
    return value


def _timeout(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise WorkerLoopError("timeout_seconds must be finite and positive")
    converted = float(value)
    if not math.isfinite(converted) or converted <= 0.0:
        raise WorkerLoopError("timeout_seconds must be finite and positive")
    return converted


def _step_fault_emitter(value: object) -> StepFaultEmitter | None:
    if value is None:
        return None
    if type(value) is not StepFaultEmitter:
        raise WorkerLoopError("step_fault_emitter must be an exact StepFaultEmitter or None")
    return value


def _error_text(error: Exception) -> str:
    raw = f"{type(error).__name__}: {error}"
    safe = raw.encode("utf-8", errors="replace").decode("utf-8")[:1024]
    return safe or "worker loop failed"


def _best_effort_error(
    channel: PeerChannel, *, step: int, timeout: float, error: Exception
) -> None:
    if channel.closed:
        return
    try:
        channel.send_control(
            MessageType.ERROR,
            ControlMessage(
                ControlKind.ERROR,
                {"code": "worker_loop_failure", "message": _error_text(error)},
            ),
            step=step,
            timeout_seconds=timeout,
        )
    except Exception:
        pass


def _validate_welcome(message: ControlMessage, runtime: WorkerRuntime) -> str:
    state_root = cast(str, message.body["state_root"])
    expected = {
        "model_schema_sha256": runtime.registry.model_schema_sha256,
        "rank": runtime.rank,
        "state_root": state_root,
        "world_size": runtime.world_size,
    }
    if message.body != expected:
        raise WorkerLoopError("WELCOME does not match runtime identity or committed state")
    committed_root = runtime.committed_state_root
    if committed_root is not None and committed_root != state_root:
        raise WorkerLoopError("WELCOME global state root differs from committed runtime state")
    return state_root


def _validate_restore_configuration(
    restore_required: object,
    recovery_expectations: object,
) -> tuple[bool, CheckpointExpectations | None]:
    if type(restore_required) is not bool:
        raise WorkerLoopError("restore_required must be an exact boolean")
    if restore_required:
        if type(recovery_expectations) is not CheckpointExpectations:
            raise WorkerLoopError("restore_required=True requires exact checkpoint expectations")
        return True, recovery_expectations
    if recovery_expectations is not None:
        raise WorkerLoopError("checkpoint expectations are forbidden when restore_required=False")
    return False, None


def _restore_anchor(message: ControlMessage) -> tuple[WorkerRecoveryAnchor, LedgerCursor]:
    body = message.body
    cursor_document = cast(dict[str, object], body["next_cursor"])
    anchor = WorkerRecoveryAnchor(
        source_generation=cast(int, body["source_generation"]),
        source_commit_sha256=cast(str, body["source_commit_sha256"]),
        source_manifest_sha256=cast(str, body["source_manifest_sha256"]),
        rank=cast(int, body["rank"]),
        world_size=cast(int, body["world_size"]),
        global_step=cast(int, body["global_step"]),
        next_cursor_sha256=cast(str, body["next_cursor_sha256"]),
        model_root=cast(str, body["model_root"]),
        optimizer_root=cast(str, body["optimizer_root"]),
        training_root=cast(str, body["training_root"]),
        logical_root=cast(str, body["logical_root"]),
        owner_root=cast(str, body["owner_root"]),
    )
    return anchor, LedgerCursor(
        epoch=cast(int, cursor_document["epoch"]),
        batch=cast(int, cursor_document["batch"]),
    )


def _validate_restore_tensor(
    message: TensorChunkMessage,
    chunk: ChunkSpec,
    *,
    global_step: int,
) -> None:
    expected = (
        chunk.chunk_id,
        chunk.ordinal,
        chunk.element_end - chunk.element_start,
        global_step,
        None,
    )
    observed = (
        message.chunk_id,
        message.chunk_ordinal,
        message.element_count,
        message.global_step,
        message.slot_index,
    )
    if observed != expected:
        raise WorkerLoopError("RESTORE_CHUNK does not match the canonical registry schedule")


def _run_recovery(
    channel: PeerChannel,
    runtime: WorkerRuntime,
    expectations: CheckpointExpectations,
    *,
    session_global_root: str,
    max_steps: int,
    timeout: float,
    counts: _MutableCounts,
    on_anchor_step: Callable[[int], None],
) -> None:
    begin = channel.recv_control(
        MessageType.RESTORE_BEGIN,
        step=0,
        timeout_seconds=timeout,
    )
    counts.restore_begins += 1
    on_anchor_step(cast(int, begin.body["global_step"]))
    anchor, next_cursor = _restore_anchor(begin)
    if (anchor.rank, anchor.world_size) != (runtime.rank, runtime.world_size):
        raise WorkerLoopError("RESTORE_BEGIN topology differs from the worker session")
    if session_global_root != anchor.logical_root:
        raise WorkerLoopError("WELCOME state root differs from RESTORE_BEGIN logical root")
    if max_steps > MAX_SCHEMA_INTEGER - anchor.global_step:
        raise WorkerLoopError("recovered global_step has insufficient step capacity")

    registry = runtime.registry
    model_chunks: list[ChunkPayload] = []
    for chunk in registry.chunks:
        parameter = channel.recv_tensor(
            MessageType.RESTORE_CHUNK,
            expected_role=TensorRole.PARAMETER,
            step=anchor.global_step,
            timeout_seconds=timeout,
        )
        _validate_restore_tensor(parameter, chunk, global_step=anchor.global_step)
        model_chunks.append(ChunkPayload(chunk.chunk_id, parameter.tensor))
        counts.restore_chunks += 1

    ownership = balanced_ownership(len(registry.chunks), runtime.world_size)[runtime.rank]
    owned_states: list[TensorAdamWChunkState] = []
    for ordinal in range(ownership.start, ownership.end):
        chunk = registry.chunks[ordinal]
        first_moment = channel.recv_tensor(
            MessageType.RESTORE_CHUNK,
            expected_role=TensorRole.FIRST_MOMENT,
            step=anchor.global_step,
            timeout_seconds=timeout,
        )
        _validate_restore_tensor(first_moment, chunk, global_step=anchor.global_step)
        counts.restore_chunks += 1
        second_moment = channel.recv_tensor(
            MessageType.RESTORE_CHUNK,
            expected_role=TensorRole.SECOND_MOMENT,
            step=anchor.global_step,
            timeout_seconds=timeout,
        )
        _validate_restore_tensor(second_moment, chunk, global_step=anchor.global_step)
        counts.restore_chunks += 1
        owned_states.append(
            TensorAdamWChunkState(
                chunk_id=chunk.chunk_id,
                parameter=model_chunks[ordinal].payload,
                first_moment=first_moment.tensor,
                second_moment=second_moment.tensor,
                step=anchor.global_step,
            )
        )

    assignment = worker_recovery_assignment_from_stream(
        anchor=anchor,
        next_cursor=next_cursor,
        model_chunks=tuple(model_chunks),
        owned_states=tuple(owned_states),
        expectations=expectations,
        expected_rank=runtime.rank,
        expected_world_size=runtime.world_size,
    )
    runtime.install_recovery(assignment, anchor)
    committed_root = runtime.committed_state_root
    observed = (
        runtime.committed_step,
        runtime.committed_cursor,
        runtime.committed_model_root,
        runtime.committed_owner_state_root,
        committed_root,
    )
    expected = (
        anchor.global_step,
        next_cursor,
        anchor.model_root,
        anchor.owner_root,
        anchor.logical_root,
    )
    if observed != expected or committed_root != session_global_root:
        raise WorkerLoopError("installed recovery state differs from authenticated session roots")

    channel.send_control(
        MessageType.RESTORE_ACK,
        ControlMessage(
            ControlKind.RESTORE_ACK,
            {
                "global_step": runtime.committed_step,
                "logical_root": committed_root,
                "model_root": runtime.committed_model_root,
                "owner_root": runtime.committed_owner_state_root,
                "source_commit_sha256": anchor.source_commit_sha256,
                "source_generation": anchor.source_generation,
                "source_manifest_sha256": anchor.source_manifest_sha256,
            },
        ),
        step=anchor.global_step,
        timeout_seconds=timeout,
    )
    counts.restore_acks_sent += 1


def _run_one_step(
    channel: PeerChannel,
    runtime: WorkerRuntime,
    provider: SlotTensorProvider,
    *,
    target_step: int,
    timeout: float,
    counts: _MutableCounts,
    step_fault_emitter: StepFaultEmitter | None = None,
) -> None:
    fault_emitter = _step_fault_emitter(step_fault_emitter)
    plan = channel.recv_control(
        MessageType.STEP_PLAN,
        step=target_step,
        timeout_seconds=timeout,
    )
    counts.step_plans += 1
    ready = runtime.prepare_step(plan, provider)
    channel.send_control(
        MessageType.GRADIENT_READY,
        ready,
        step=target_step,
        timeout_seconds=timeout,
    )
    counts.gradient_ready_sent += 1

    registry = runtime.registry
    ownership = balanced_ownership(len(registry.chunks), runtime.world_size)
    expected_roles = (
        TensorRole.PARAMETER,
        TensorRole.FIRST_MOMENT,
        TensorRole.SECOND_MOMENT,
    )
    for chunk in registry.chunks:
        owner = owner_for_ordinal(chunk.ordinal, ownership)
        for slot_index in range(LOGICAL_SLOT_COUNT):
            source = slot_index % runtime.world_size
            if runtime.rank == source:
                pull = channel.recv_control(
                    MessageType.GRADIENT_PULL,
                    step=target_step,
                    timeout_seconds=timeout,
                )
                counts.gradient_pulls += 1
                gradient = runtime.expose_gradient(pull)
                channel.send_tensor(
                    MessageType.GRADIENT_CHUNK,
                    gradient,
                    step=target_step,
                    timeout_seconds=timeout,
                )
                counts.gradient_chunks_sent += 1

            if runtime.rank == owner:
                relayed = channel.recv_tensor(
                    MessageType.GRADIENT_CHUNK,
                    expected_role=TensorRole.GRADIENT,
                    step=target_step,
                    timeout_seconds=timeout,
                )
                counts.gradient_relays_received += 1
                update = runtime.accept_relayed_gradient(relayed)
                if slot_index + 1 < LOGICAL_SLOT_COUNT:
                    if update is not None:
                        raise WorkerLoopError("owner update was produced before canonical slot 11")
                    continue
                if update is None or tuple(message.role for message in update) != expected_roles:
                    raise WorkerLoopError("owner did not produce the fixed p/m/v update tuple")
                for message in update:
                    channel.send_tensor(
                        MessageType.OWNER_UPDATE,
                        message,
                        step=target_step,
                        timeout_seconds=timeout,
                    )
                    counts.owner_update_tensors_sent += 1

    for _ in registry.chunks:
        parameter = channel.recv_tensor(
            MessageType.INSTALL_CHUNK,
            expected_role=TensorRole.PARAMETER,
            step=target_step,
            timeout_seconds=timeout,
        )
        counts.install_chunks += 1
        ack = runtime.install_parameter(parameter)
        channel.send_control(
            MessageType.INSTALL_ACK,
            ack,
            step=target_step,
            timeout_seconds=timeout,
        )
        counts.install_acks_sent += 1

    step_ready = runtime.produce_step_ready()
    channel.send_control(
        MessageType.STEP_READY,
        step_ready,
        step=target_step,
        timeout_seconds=timeout,
    )
    counts.step_ready_sent += 1
    commit = channel.recv_control(
        MessageType.STEP_COMMIT,
        step=target_step,
        timeout_seconds=timeout,
    )
    counts.step_commits += 1
    prior_step = runtime.committed_step
    target_state_root = cast(str, commit.body["state_root"])
    if fault_emitter is not None:
        fault_emitter.emit(
            StepFaultBarrier.WORKER_BEFORE_LOCAL_COMMIT,
            prior_step=prior_step,
            committed_step=prior_step,
            target_state_root=target_state_root,
        )
    commit_ack = runtime.commit(commit)
    if fault_emitter is not None:
        fault_emitter.emit(
            StepFaultBarrier.WORKER_AFTER_LOCAL_COMMIT_BEFORE_ACK,
            prior_step=prior_step,
            committed_step=runtime.committed_step,
            target_state_root=target_state_root,
        )
    channel.send_control(
        MessageType.STEP_COMMIT_ACK,
        commit_ack,
        step=target_step,
        timeout_seconds=timeout,
    )
    counts.step_commit_acks_sent += 1


def run_worker_loop(
    channel: PeerChannel,
    runtime: WorkerRuntime,
    provider: SlotTensorProvider,
    *,
    max_steps: int,
    timeout_seconds: float,
    restore_required: bool = False,
    recovery_expectations: CheckpointExpectations | None = None,
    step_fault_emitter: StepFaultEmitter | None = None,
) -> WorkerLoopResult:
    """Run a finite worker session and close its channel on every exit path."""
    if not isinstance(channel, PeerChannel):
        raise WorkerLoopError("channel must be PeerChannel")

    counts = _MutableCounts()
    operation_step = runtime.committed_step

    def accept_recovery_step(step: int) -> None:
        nonlocal operation_step
        operation_step = step

    try:
        fault_emitter = _step_fault_emitter(step_fault_emitter)
        steps = _step_count(max_steps)
        timeout = _timeout(timeout_seconds)
        restore, expectations = _validate_restore_configuration(
            restore_required,
            recovery_expectations,
        )
        hello = ControlMessage(
            ControlKind.HELLO,
            {
                "model_schema_sha256": runtime.registry.model_schema_sha256,
                "pid": os.getpid(),
                "uid": os.getuid(),
            },
        )
        channel.send_control(
            MessageType.HELLO,
            hello,
            step=operation_step,
            timeout_seconds=timeout,
        )
        counts.hello_sent += 1
        welcome = channel.recv_control(
            MessageType.WELCOME,
            step=operation_step,
            timeout_seconds=timeout,
        )
        counts.welcome_received += 1
        session_global_root = _validate_welcome(welcome, runtime)
        if restore:
            if expectations is None:
                raise WorkerLoopError("restore session has no checkpoint expectations")
            _run_recovery(
                channel,
                runtime,
                expectations,
                session_global_root=session_global_root,
                max_steps=steps,
                timeout=timeout,
                counts=counts,
                on_anchor_step=accept_recovery_step,
            )
            operation_step = runtime.committed_step

        for _ in range(steps):
            operation_step = runtime.committed_step + 1
            _run_one_step(
                channel,
                runtime,
                provider,
                target_step=operation_step,
                timeout=timeout,
                counts=counts,
                step_fault_emitter=fault_emitter,
            )

        operation_step = runtime.committed_step
        shutdown = channel.recv_control(
            MessageType.SHUTDOWN,
            step=operation_step,
            timeout_seconds=timeout,
        )
        counts.shutdown_received += 1
        channel.send_control(
            MessageType.SHUTDOWN,
            shutdown,
            step=operation_step,
            timeout_seconds=timeout,
        )
        counts.shutdown_acks_sent += 1
        shutdown_reason = cast(str, shutdown.body["reason"])
        global_root = runtime.committed_state_root or session_global_root
        result = WorkerLoopResult(
            rank=runtime.rank,
            world_size=runtime.world_size,
            completed_steps=steps,
            committed_step=runtime.committed_step,
            committed_cursor=runtime.committed_cursor,
            model_root=runtime.committed_model_root,
            owner_state_root=runtime.committed_owner_state_root,
            global_state_root=global_root,
            shutdown_reason=shutdown_reason,
            counts=counts.freeze(),
            sent_frame_bytes=channel.sent_frame_bytes,
            received_frame_bytes=channel.received_frame_bytes,
        )
        channel.close()
        return result
    except BaseException as error:
        runtime.abort()
        if isinstance(error, Exception):
            timeout = (
                float(timeout_seconds)
                if isinstance(timeout_seconds, (int, float))
                and not isinstance(timeout_seconds, bool)
                and math.isfinite(float(timeout_seconds))
                and float(timeout_seconds) > 0.0
                else 1.0
            )
            _best_effort_error(
                channel,
                step=operation_step,
                timeout=timeout,
                error=error,
            )
        channel.close()
        if isinstance(error, WorkerLoopError):
            raise
        if isinstance(error, Exception):
            raise WorkerLoopError("worker loop failed; pending step was aborted") from error
        raise


__all__ = [
    "WorkerLoopCounts",
    "WorkerLoopError",
    "WorkerLoopResult",
    "run_worker_loop",
]
