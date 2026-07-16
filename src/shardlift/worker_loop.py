"""Synchronous semantic worker loop over one validated :class:`PeerChannel`."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import cast

from shardlift.channel import PeerChannel
from shardlift.ledger import LOGICAL_SLOT_COUNT, LedgerCursor
from shardlift.messages import ControlKind, ControlMessage, TensorRole
from shardlift.placement import balanced_ownership, owner_for_ordinal
from shardlift.protocol import MessageType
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


def _run_one_step(
    channel: PeerChannel,
    runtime: WorkerRuntime,
    provider: SlotTensorProvider,
    *,
    target_step: int,
    timeout: float,
    counts: _MutableCounts,
) -> None:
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
    commit_ack = runtime.commit(commit)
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
) -> WorkerLoopResult:
    """Run a finite worker session and close its channel on every exit path."""
    if not isinstance(channel, PeerChannel):
        raise WorkerLoopError("channel must be PeerChannel")

    counts = _MutableCounts()
    operation_step = runtime.committed_step
    try:
        steps = _step_count(max_steps)
        timeout = _timeout(timeout_seconds)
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

        for _ in range(steps):
            operation_step = runtime.committed_step + 1
            _run_one_step(
                channel,
                runtime,
                provider,
                target_step=operation_step,
                timeout=timeout,
                counts=counts,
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
    except Exception as error:
        runtime.abort()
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
        raise WorkerLoopError("worker loop failed; pending step was aborted") from error


__all__ = [
    "WorkerLoopCounts",
    "WorkerLoopError",
    "WorkerLoopResult",
    "run_worker_loop",
]
