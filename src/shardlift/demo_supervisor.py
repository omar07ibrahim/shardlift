"""Parent-owned process-crash control for the public killer demo.

The supervisor acknowledges each exact checkpoint-writer barrier until the
selected commit barrier.  It deliberately withholds that barrier's ACK, sends
``SIGKILL`` only to the direct child PID it just launched, and proves the child
was reaped with an empty stderr stream and a closed control channel.
"""

from __future__ import annotations

import hashlib
import math
import os
import signal
import socket
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Final

from shardlift.checkpoint_faults import (
    FAULT_ACK_BYTES,
    FAULT_EVENT_MAX_BYTES,
    CheckpointBarrier,
    CheckpointFaultEvent,
    decode_fault_event,
)
from shardlift.checkpoint_plans import PreparedCheckpointPublication
from shardlift.checkpoint_schema import CheckpointCommit, manifest_sha256
from shardlift.demo_checkpoint_process import (
    MAX_STDERR_BYTES,
    DemoPublisherConfig,
    publisher_argv,
)
from shardlift.killer_demo import DemoCrashBarrier
from shardlift.processes import (
    MAX_TERMINATE_GRACE_SECONDS,
    WorkerProcessSet,
    WorkerStatus,
)

PUBLISHER_PROCESS_RANK: Final = 0
_SIGKILL_RETURN_CODE: Final = -signal.SIGKILL
_OBJECT_BARRIERS: Final = (
    CheckpointBarrier.OBJECT_MID_WRITE,
    CheckpointBarrier.OBJECT_AFTER_FILE_FSYNC,
    CheckpointBarrier.OBJECT_AFTER_INSTALL,
    CheckpointBarrier.OBJECT_AFTER_DIRECTORY_FSYNC,
)
_TAIL_BARRIERS: Final = (
    CheckpointBarrier.MANIFEST_AFTER_FILE_FSYNC,
    CheckpointBarrier.MANIFEST_AFTER_RENAME,
    CheckpointBarrier.MANIFEST_AFTER_DIRECTORY_FSYNC,
    CheckpointBarrier.COMMIT_MID_WRITE,
    CheckpointBarrier.COMMIT_AFTER_FILE_FSYNC,
    CheckpointBarrier.COMMIT_AFTER_RENAME,
    CheckpointBarrier.COMMIT_AFTER_DIRECTORY_FSYNC,
    CheckpointBarrier.LATEST_MID_WRITE,
    CheckpointBarrier.LATEST_AFTER_FILE_FSYNC,
    CheckpointBarrier.LATEST_AFTER_RENAME,
    CheckpointBarrier.LATEST_AFTER_DIRECTORY_FSYNC,
)

_CommandFactory = Callable[[int], Sequence[str]]


class DemoSupervisorError(RuntimeError):
    """The parent could not prove an exact fail-stop publisher outcome."""


class DemoSupervisorValidationError(DemoSupervisorError, ValueError):
    """A supervisor input violates the frozen public demo contract."""


class DemoSupervisorProtocolError(DemoSupervisorError):
    """The publisher or its fault channel violated the exact protocol."""


def _timeout(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise DemoSupervisorValidationError("timeout_seconds must be a finite positive number")
    converted = float(value)
    if not math.isfinite(converted) or converted <= 0.0 or converted > MAX_TERMINATE_GRACE_SECONDS:
        raise DemoSupervisorValidationError(
            f"timeout_seconds must be in (0, {MAX_TERMINATE_GRACE_SECONDS}]"
        )
    return converted


def _simple_event(barrier: CheckpointBarrier, generation: int) -> CheckpointFaultEvent:
    return CheckpointFaultEvent(barrier=barrier, generation=generation, occurrence=0)


def publication_fault_events(
    publication: PreparedCheckpointPublication,
) -> tuple[CheckpointFaultEvent, ...]:
    """Derive the exact full writer event stream for one prepared publication."""

    if type(publication) is not PreparedCheckpointPublication:
        raise DemoSupervisorValidationError(
            "publication must be an exact PreparedCheckpointPublication"
        )
    try:
        publication.__post_init__()
        publication.plan.__post_init__()
        generation = publication.plan.manifest.generation
        events = [_simple_event(CheckpointBarrier.STAGING_CREATED, generation)]
        for checkpoint_object in publication.plan.objects:
            checkpoint_object.__post_init__()
            header = checkpoint_object.header
            for barrier in _OBJECT_BARRIERS:
                events.append(
                    CheckpointFaultEvent(
                        barrier=barrier,
                        generation=generation,
                        occurrence=0,
                        ordinal=header.ordinal,
                        object_kind=header.object_kind,
                    )
                )
        events.extend(_simple_event(barrier, generation) for barrier in _TAIL_BARRIERS)
    except (AttributeError, TypeError, ValueError) as error:
        raise DemoSupervisorValidationError(
            "prepared publication cannot form an exact fault transcript"
        ) from error
    return tuple(events)


def _publication_commit(publication: PreparedCheckpointPublication) -> CheckpointCommit:
    manifest = publication.plan.manifest
    parent = publication.expected_parent
    if parent.commit_sha256 is None or parent.manifest_sha256 is None:
        raise DemoSupervisorValidationError("publisher candidate must have one exact parent")
    digest = manifest_sha256(manifest)
    return CheckpointCommit(
        run_id=manifest.run_id,
        generation=manifest.generation,
        parent_commit_sha256=parent.commit_sha256,
        parent_manifest_sha256=parent.manifest_sha256,
        manifest_sha256=digest,
        state_root_sha256=manifest.roots.logical_state_sha256,
    )


def _validate_publication_config(
    publication: PreparedCheckpointPublication,
    config: DemoPublisherConfig,
) -> None:
    if type(config) is not DemoPublisherConfig:
        raise DemoSupervisorValidationError("publisher config must use its exact type")
    config.__post_init__()
    commit = _publication_commit(publication)
    manifest = publication.plan.manifest
    observed = (
        manifest.run_id,
        manifest.dataset_sha256,
        manifest.config_sha256,
        publication.expected_parent.commit_sha256,
        publication.expected_parent.manifest_sha256,
        commit.sha256,
        manifest_sha256(manifest),
        manifest.roots.logical_state_sha256,
    )
    expected = (
        config.run_id,
        config.dataset_sha256,
        config.config_sha256,
        config.parent_commit_sha256,
        config.parent_manifest_sha256,
        config.expected_candidate_commit_sha256,
        config.expected_candidate_manifest_sha256,
        config.expected_candidate_logical_state_sha256,
    )
    if observed != expected or manifest.generation != 1 or manifest.global_step != 2:
        raise DemoSupervisorValidationError(
            "publisher config does not bind the fixed generation-one candidate"
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class PublisherCrashEvidence:
    """Parent-observed fail-stop outcome for one deliberately killed publisher.

    The public production wrapper binds this outcome to the exact publication
    transcript.  Persisted audit evidence independently revalidates that full
    342- or 343-event prefix rather than trusting this structural record alone.
    """

    status: WorkerStatus
    transcript: tuple[CheckpointFaultEvent, ...]
    acknowledged_events: int
    target_barrier: CheckpointBarrier
    reaped: bool
    control_closed: bool

    def __post_init__(self) -> None:
        if type(self) is not PublisherCrashEvidence:
            raise DemoSupervisorValidationError("publisher evidence must use the exact type")
        if type(self.status) is not WorkerStatus:
            raise DemoSupervisorValidationError("publisher status must use the exact type")
        status = self.status
        if (
            type(status.rank) is not int
            or status.rank != PUBLISHER_PROCESS_RANK
            or type(status.pid) is not int
            or status.pid <= 0
            or type(status.running) is not bool
            or status.running
            or type(status.returncode) is not int
            or status.returncode != _SIGKILL_RETURN_CODE
            or type(status.stderr) is not bytes
            or status.stderr != b""
            or type(status.stderr_bytes_seen) is not int
            or status.stderr_bytes_seen != 0
            or type(status.stderr_truncated) is not bool
            or status.stderr_truncated
            or type(status.stderr_complete) is not bool
            or not status.stderr_complete
            or (
                status.stderr_drain_error is not None and type(status.stderr_drain_error) is not str
            )
            or status.stderr_drain_error is not None
        ):
            raise DemoSupervisorValidationError("publisher exit evidence is incomplete")
        if (
            type(self.transcript) is not tuple
            or not self.transcript
            or not all(type(event) is CheckpointFaultEvent for event in self.transcript)
        ):
            raise DemoSupervisorValidationError("publisher transcript is not an exact tuple")
        for event in self.transcript:
            event.__post_init__()
        if type(self.target_barrier) is not CheckpointBarrier or self.target_barrier not in (
            CheckpointBarrier.COMMIT_AFTER_FILE_FSYNC,
            CheckpointBarrier.COMMIT_AFTER_RENAME,
        ):
            raise DemoSupervisorValidationError("publisher target barrier is unsupported")
        if self.transcript[-1].barrier is not self.target_barrier:
            raise DemoSupervisorValidationError("publisher transcript does not end at its target")
        if type(self.acknowledged_events) is not int or self.acknowledged_events != (
            len(self.transcript) - 1
        ):
            raise DemoSupervisorValidationError("publisher ACK boundary is inconsistent")
        if self.reaped is not True or self.control_closed is not True:
            raise DemoSupervisorValidationError("publisher cleanup proof is incomplete")

    @property
    def pid(self) -> int:
        """Return the exact direct child PID that received SIGKILL."""

        return self.status.pid


def _receive_event(
    endpoint: socket.socket, *, deadline: float
) -> tuple[bytes, CheckpointFaultEvent]:
    remaining = deadline - time.monotonic()
    if remaining <= 0.0:
        raise DemoSupervisorProtocolError("publisher fault transcript timed out")
    endpoint.settimeout(remaining)
    try:
        packet, ancillary, message_flags, _address = endpoint.recvmsg(FAULT_EVENT_MAX_BYTES + 1)
    except TimeoutError as error:
        raise DemoSupervisorProtocolError("publisher fault transcript timed out") from error
    except OSError as error:
        raise DemoSupervisorProtocolError("publisher fault channel receive failed") from error
    truncated = getattr(socket, "MSG_TRUNC", 0) | getattr(socket, "MSG_CTRUNC", 0)
    if not packet:
        raise DemoSupervisorProtocolError("publisher closed before the selected barrier")
    if ancillary or message_flags & truncated or len(packet) > FAULT_EVENT_MAX_BYTES:
        raise DemoSupervisorProtocolError("publisher sent an invalid fault packet boundary")
    try:
        return packet, decode_fault_event(packet)
    except (TypeError, ValueError) as error:
        raise DemoSupervisorProtocolError("publisher sent an invalid fault event") from error


def _acknowledge(endpoint: socket.socket, packet: bytes) -> None:
    acknowledgement = hashlib.sha256(packet).digest()
    if len(acknowledgement) != FAULT_ACK_BYTES:
        raise DemoSupervisorProtocolError("internal acknowledgement length differs")
    try:
        sent = endpoint.send(acknowledgement)
    except OSError as error:
        raise DemoSupervisorProtocolError("publisher fault acknowledgement failed") from error
    if sent != FAULT_ACK_BYTES:
        raise DemoSupervisorProtocolError("publisher acknowledgement was not one complete packet")


def _require_control_eof(endpoint: socket.socket, *, deadline: float) -> None:
    remaining = deadline - time.monotonic()
    if remaining <= 0.0:
        raise DemoSupervisorProtocolError("publisher control EOF timed out")
    endpoint.settimeout(remaining)
    try:
        packet, ancillary, message_flags, _address = endpoint.recvmsg(1)
    except TimeoutError as error:
        raise DemoSupervisorProtocolError("publisher control EOF timed out") from error
    except OSError as error:
        raise DemoSupervisorProtocolError("publisher control EOF check failed") from error
    truncated = getattr(socket, "MSG_TRUNC", 0) | getattr(socket, "MSG_CTRUNC", 0)
    if packet or ancillary or message_flags & truncated:
        raise DemoSupervisorProtocolError("publisher fault channel did not end at exact EOF")


def _prove_reaped(pid: int) -> bool:
    try:
        os.waitpid(pid, os.WNOHANG)
    except ChildProcessError:
        return True
    return False


def _run_fault_control(
    command_factory: _CommandFactory,
    expected_events: tuple[CheckpointFaultEvent, ...],
    target_barrier: CheckpointBarrier,
    *,
    timeout_seconds: float,
) -> PublisherCrashEvidence:
    """Launch one direct child and kill it at one exact expected event."""

    if not callable(command_factory):
        raise DemoSupervisorValidationError("command_factory must be callable")
    if (
        type(expected_events) is not tuple
        or not expected_events
        or not all(type(event) is CheckpointFaultEvent for event in expected_events)
    ):
        raise DemoSupervisorValidationError("expected_events must be a non-empty exact tuple")
    for event in expected_events:
        event.__post_init__()
    if type(target_barrier) is not CheckpointBarrier or target_barrier not in (
        CheckpointBarrier.COMMIT_AFTER_FILE_FSYNC,
        CheckpointBarrier.COMMIT_AFTER_RENAME,
    ):
        raise DemoSupervisorValidationError("target_barrier is unsupported")
    matching_targets = tuple(
        index for index, event in enumerate(expected_events) if event.barrier is target_barrier
    )
    if len(matching_targets) != 1:
        raise DemoSupervisorValidationError("expected transcript must contain one target barrier")
    target_index = matching_targets[0]
    timeout = _timeout(timeout_seconds)
    deadline = time.monotonic() + timeout
    parent_endpoint, child_endpoint = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
    workers = WorkerProcessSet(
        stderr_limit_bytes=MAX_STDERR_BYTES,
        terminate_grace_seconds=min(1.0, timeout),
    )
    launched = False
    try:
        child_fd = child_endpoint.fileno()
        argv = tuple(command_factory(child_fd))
        launched_status = workers.launch(
            PUBLISHER_PROCESS_RANK,
            argv,
            pass_fds=(child_fd,),
        )
        launched = True
        child_endpoint.close()
        observed: list[CheckpointFaultEvent] = []
        for expected in expected_events[: target_index + 1]:
            packet, event = _receive_event(parent_endpoint, deadline=deadline)
            observed.append(event)
            if event != expected:
                raise DemoSupervisorProtocolError("publisher fault transcript differs")
            if event.barrier is target_barrier:
                live_status = workers.status(PUBLISHER_PROCESS_RANK)
                if (
                    live_status.pid != launched_status.pid
                    or live_status.running is not True
                    or live_status.returncode is not None
                ):
                    raise DemoSupervisorProtocolError(
                        "publisher was not the live direct child at the kill boundary"
                    )
                try:
                    os.kill(launched_status.pid, signal.SIGKILL)
                except OSError as error:
                    raise DemoSupervisorProtocolError(
                        "could not SIGKILL direct publisher"
                    ) from error
                break
            _acknowledge(parent_endpoint, packet)

        remaining = deadline - time.monotonic()
        if remaining <= 0.0:
            raise DemoSupervisorProtocolError("publisher reap timed out")
        status = workers.wait(PUBLISHER_PROCESS_RANK, timeout_seconds=remaining)
        _require_control_eof(parent_endpoint, deadline=deadline)
        parent_endpoint.close()
        statuses = workers.close()
        if len(statuses) != 1 or statuses[0] != status:
            raise DemoSupervisorProtocolError("publisher final status changed during cleanup")
        reaped = _prove_reaped(status.pid)
        return PublisherCrashEvidence(
            status=status,
            transcript=tuple(observed),
            acknowledged_events=len(observed) - 1,
            target_barrier=target_barrier,
            reaped=reaped,
            control_closed=parent_endpoint.fileno() == -1,
        )
    except BaseException as error:
        try:
            parent_endpoint.close()
        except OSError:
            pass
        try:
            child_endpoint.close()
        except OSError:
            pass
        try:
            workers.abort()
        except BaseException as cleanup_error:
            error.add_note(f"publisher cleanup also reported {type(cleanup_error).__name__}")
        raise
    finally:
        if not launched:
            try:
                child_endpoint.close()
            except OSError:
                pass


def kill_checkpoint_publisher(
    publication: PreparedCheckpointPublication,
    config: DemoPublisherConfig,
    barrier: DemoCrashBarrier,
    *,
    timeout_seconds: float,
    executable: str | os.PathLike[str] = sys.executable,
) -> PublisherCrashEvidence:
    """Run the fixed isolated publisher and prove its real SIGKILL outcome."""

    if type(barrier) is not DemoCrashBarrier:
        raise DemoSupervisorValidationError("barrier must be an exact DemoCrashBarrier")
    _validate_publication_config(publication, config)
    events = publication_fault_events(publication)
    target = barrier.checkpoint_barrier

    def command(control_fd: int) -> tuple[str, ...]:
        return publisher_argv(config, control_fd, executable=executable)

    return _run_fault_control(
        command,
        events,
        target,
        timeout_seconds=timeout_seconds,
    )


__all__ = [
    "PUBLISHER_PROCESS_RANK",
    "DemoSupervisorError",
    "DemoSupervisorProtocolError",
    "DemoSupervisorValidationError",
    "PublisherCrashEvidence",
    "kill_checkpoint_publisher",
    "publication_fault_events",
]
