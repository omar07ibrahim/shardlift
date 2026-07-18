"""Parent-owned process authority for one isolated coordinator step.

The supervisor is the only component that launches, signals, and reaps the
coordinator and its worker siblings.  Anonymous pipes carry the closed
coordinator lifecycle protocol; a separate ``SOCK_SEQPACKET`` capability is
created only for an explicitly selected fail-stop trajectory.

Commit certainty is deliberately conservative.  It changes from precommit to
uncertain immediately before the first possible ``COMMIT_GO`` byte, and from
uncertain to postcommit only after a complete authority-bound ``COMMITTED``
frame has been accepted.
"""

from __future__ import annotations

import hashlib
import hmac
import math
import os
import select
import signal
import socket
import stat
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field, replace
from enum import StrEnum
from pathlib import Path
from types import TracebackType
from typing import IO, TYPE_CHECKING, Final, Never, cast

from shardlift.checkpoint_authority import (
    CheckpointExpectations,
    RollbackAnchors,
    VerifiedCheckpointHead,
    validate_verified_checkpoint_head,
)
from shardlift.checkpoint_plans import committed_state_from_head
from shardlift.checkpoint_store import CheckpointScanLimits, CheckpointStore
from shardlift.coordinator_candidate import (
    MAX_PREPARED_CANDIDATE_BYTES,
    PreparedCandidateExpectations,
    decode_prepared_candidate,
    prepared_candidate_sha256,
)
from shardlift.coordinator_evidence import (
    MAX_CHANNEL_EVIDENCE_BYTES,
    ChannelEvidenceContext,
    ChannelEvidenceExpectations,
    CoordinatorChannelEvidence,
    StepChannelByteEvidence,
    decode_channel_evidence,
    expected_accepted_worker_evidence_sha256,
)
from shardlift.coordinator_io import (
    CoordinatorIOEOFError,
    CoordinatorIOError,
    CoordinatorPipeReader,
    CoordinatorPipeWriter,
)
from shardlift.coordinator_wire import (
    ChannelEvidenceLifecyclePayload,
    CommitGoLifecyclePayload,
    CoordinatorLifecycleFrame,
    CoordinatorLifecycleKind,
    CoordinatorLifecyclePayload,
    CoordinatorLifecycleTranscript,
    CoordinatorProcessConfig,
    PreparedResultLifecyclePayload,
    ReadyLifecyclePayload,
    RosterLifecyclePayload,
    WorkerRosterEntry,
    WorkersAcceptedLifecyclePayload,
    coordinator_argv,
    coordinator_roster_sha256,
    lifecycle_kind_sequence,
)
from shardlift.fashion_mnist import FashionMNISTDataset, load_fashion_mnist
from shardlift.killer_demo import ProductionWorkerCommand
from shardlift.ledger import DataLedger, LedgerCursor
from shardlift.messages import step_cursor_sha256
from shardlift.model_spec import ModelSpec
from shardlift.processes import (
    MAX_TERMINATE_GRACE_SECONDS,
    WorkerProcessSet,
    WorkerStatus,
)
from shardlift.state_roots import StateRootRegistry
from shardlift.step_faults import (
    MAX_STEP_FAULT_TIMEOUT_SECONDS,
    STEP_FAULT_ACK_BYTES,
    STEP_FAULT_EVENT_MAX_BYTES,
    StepFaultBarrier,
    StepFaultEvent,
    StepFaultRole,
    decode_step_fault_event,
    encode_step_fault_event,
)
from shardlift.worker_session import WorkerSessionConfig
from shardlift.workload import FashionMNISTWorkload

if TYPE_CHECKING:
    from shardlift.distributed_step import PreparedStepCandidate


_MAX_SIGNED_CREDENTIAL: Final = (1 << 31) - 1
_MAX_CLEANUP_ERRORS: Final = 64
_MAX_CLEANUP_ERROR_CHARACTERS: Final = 1_024
_STDERR_READ_BYTES: Final = 64 * 1_024
_PIPE_FILE_DESCRIPTORS: Final = 4
_SIGKILL_RETURN_CODE: Final = -signal.SIGKILL
_LOWER_HEX: Final = frozenset("0123456789abcdef")
_COORDINATOR_FAILURE_STDERR: Final = b"shardlift-coordinator: coordinator session failed\n"
_WORKER_FAILURE_STDERR: Final = b"shardlift-worker: worker session failed\n"


class CoordinatorSupervisorError(RuntimeError):
    """Base class for isolated coordinator supervision failures."""


class CoordinatorSupervisorValidationError(CoordinatorSupervisorError, ValueError):
    """A caller value or parent-owned authority boundary is invalid."""


class CoordinatorSupervisorProtocolError(CoordinatorSupervisorError):
    """A child stream or process outcome violates the closed protocol."""


class CoordinatorSupervisorTimeoutError(CoordinatorSupervisorProtocolError, TimeoutError):
    """The complete supervised run exceeded its one parent deadline."""


class CoordinatorSupervisorCleanupError(CoordinatorSupervisorError):
    """The supervisor could not prove complete direct-child cleanup."""


class CoordinatorCommitClassification(StrEnum):
    """Parent-observable retry classification for one coordinator session."""

    PRECOMMIT = "precommit"
    UNCERTAIN = "uncertain"
    POSTCOMMIT = "postcommit"


_WORKER_FAULT_BARRIERS: Final = frozenset(
    (
        StepFaultBarrier.WORKER_BEFORE_LOCAL_COMMIT,
        StepFaultBarrier.WORKER_AFTER_LOCAL_COMMIT_BEFORE_ACK,
    )
)
_COORDINATOR_FAULT_BARRIERS: Final = frozenset(
    (
        StepFaultBarrier.COORDINATOR_AFTER_ALL_GRADIENT_READY,
        StepFaultBarrier.COORDINATOR_AFTER_COMMIT_ACKS,
    )
)


def _plain_integer(
    value: object,
    *,
    name: str,
    minimum: int = 0,
    maximum: int = (1 << 64) - 1,
) -> int:
    if type(value) is not int or not minimum <= value <= maximum:
        raise CoordinatorSupervisorValidationError(
            f"{name} must be a plain integer in [{minimum}, {maximum}]"
        )
    return value


def _digest(value: object, *, name: str) -> str:
    if (
        type(value) is not str
        or len(value) != 64
        or any(character not in _LOWER_HEX for character in value)
    ):
        raise CoordinatorSupervisorValidationError(
            f"{name} must be exactly 64 lowercase hexadecimal characters"
        )
    return value


def _timeout(value: object) -> float:
    if type(value) not in (int, float):
        raise CoordinatorSupervisorValidationError(
            "supervisor_timeout_seconds must be an exact int or float"
        )
    try:
        converted = float(cast(int | float, value))
    except (OverflowError, ValueError) as error:
        raise CoordinatorSupervisorValidationError(
            "supervisor_timeout_seconds must be finite and positive"
        ) from error
    if (
        not math.isfinite(converted)
        or converted <= 0.0
        or converted > MAX_STEP_FAULT_TIMEOUT_SECONDS
    ):
        raise CoordinatorSupervisorValidationError(
            "supervisor_timeout_seconds must be finite and in "
            f"(0, {MAX_STEP_FAULT_TIMEOUT_SECONDS}]"
        )
    return converted


@dataclass(frozen=True, slots=True, kw_only=True)
class CoordinatorSIGKILLTarget:
    """One of the four exact distributed-step fail-stop trajectories."""

    barrier: StepFaultBarrier
    worker_rank: int | None = None

    def __post_init__(self) -> None:
        if type(self) is not CoordinatorSIGKILLTarget:
            raise CoordinatorSupervisorValidationError(
                "SIGKILL target must use the exact CoordinatorSIGKILLTarget type"
            )
        if type(self.barrier) is not StepFaultBarrier:
            raise CoordinatorSupervisorValidationError(
                "SIGKILL barrier must be an exact StepFaultBarrier"
            )
        if self.barrier in _WORKER_FAULT_BARRIERS:
            _plain_integer(
                self.worker_rank,
                name="worker_rank",
                maximum=_MAX_SIGNED_CREDENTIAL,
            )
        elif self.barrier in _COORDINATOR_FAULT_BARRIERS:
            if self.worker_rank is not None:
                raise CoordinatorSupervisorValidationError(
                    "coordinator SIGKILL barriers require worker_rank=None"
                )
        else:  # pragma: no cover - the enum is deliberately closed
            raise CoordinatorSupervisorValidationError("SIGKILL barrier is unsupported")


@dataclass(frozen=True, slots=True, kw_only=True)
class CoordinatorChildStatus:
    """Complete bounded observation of the direct coordinator child."""

    argv: tuple[str, ...]
    pid: int
    running: bool
    returncode: int | None
    stderr: bytes
    stderr_bytes_seen: int
    stderr_truncated: bool
    stderr_complete: bool
    stderr_drain_error: str | None
    reaped: bool

    def __post_init__(self) -> None:
        if type(self) is not CoordinatorChildStatus:
            raise CoordinatorSupervisorValidationError("coordinator status must use its exact type")
        if (
            type(self.argv) is not tuple
            or not self.argv
            or not all(type(argument) is str and argument for argument in self.argv)
        ):
            raise CoordinatorSupervisorValidationError(
                "coordinator status argv must be a non-empty exact tuple"
            )
        _plain_integer(self.pid, name="coordinator pid", minimum=1, maximum=_MAX_SIGNED_CREDENTIAL)
        if type(self.running) is not bool:
            raise CoordinatorSupervisorValidationError("coordinator running must be boolean")
        if self.returncode is not None and type(self.returncode) is not int:
            raise CoordinatorSupervisorValidationError(
                "coordinator returncode must be an integer or None"
            )
        if type(self.stderr) is not bytes:
            raise CoordinatorSupervisorValidationError("coordinator stderr must be exact bytes")
        _plain_integer(self.stderr_bytes_seen, name="stderr_bytes_seen")
        if self.stderr_bytes_seen < len(self.stderr):
            raise CoordinatorSupervisorValidationError(
                "stderr byte count cannot be smaller than retained stderr"
            )
        if type(self.stderr_truncated) is not bool or type(self.stderr_complete) is not bool:
            raise CoordinatorSupervisorValidationError(
                "coordinator stderr flags must be exact booleans"
            )
        if self.stderr_drain_error is not None and type(self.stderr_drain_error) is not str:
            raise CoordinatorSupervisorValidationError(
                "stderr_drain_error must be exact text or None"
            )
        if type(self.reaped) is not bool:
            raise CoordinatorSupervisorValidationError("reaped must be an exact boolean")
        if self.reaped and (self.running or self.returncode is None):
            raise CoordinatorSupervisorValidationError(
                "reaped coordinator status must contain a final return code"
            )


@dataclass(frozen=True, slots=True, kw_only=True)
class CoordinatorSupervisorCleanupEvidence:
    """Parent-owned process, pipe, pidfd, and runtime cleanup proof."""

    coordinator: CoordinatorChildStatus | None
    workers: tuple[WorkerStatus, ...]
    coordinator_input_closed: bool
    coordinator_output_closed: bool
    fault_control_closed: bool
    coordinator_pidfd_closed: bool
    worker_pidfds_closed: bool
    process_set_closed: bool
    all_reaped: bool
    runtime_empty: bool
    cleanup_errors: tuple[str, ...]
    cleanup_errors_truncated: bool

    def __post_init__(self) -> None:
        if type(self) is not CoordinatorSupervisorCleanupEvidence:
            raise CoordinatorSupervisorValidationError("cleanup evidence must use its exact type")
        if self.coordinator is not None and type(self.coordinator) is not CoordinatorChildStatus:
            raise CoordinatorSupervisorValidationError(
                "cleanup coordinator status must be exact or None"
            )
        if type(self.workers) is not tuple or not all(
            type(status) is WorkerStatus for status in self.workers
        ):
            raise CoordinatorSupervisorValidationError(
                "cleanup workers must be an exact WorkerStatus tuple"
            )
        for name in (
            "coordinator_input_closed",
            "coordinator_output_closed",
            "fault_control_closed",
            "coordinator_pidfd_closed",
            "worker_pidfds_closed",
            "process_set_closed",
            "all_reaped",
            "runtime_empty",
            "cleanup_errors_truncated",
        ):
            if type(getattr(self, name)) is not bool:
                raise CoordinatorSupervisorValidationError(f"{name} must be an exact boolean")
        if type(self.cleanup_errors) is not tuple or len(self.cleanup_errors) > _MAX_CLEANUP_ERRORS:
            raise CoordinatorSupervisorValidationError(
                "cleanup_errors must be a bounded exact tuple"
            )
        for error in self.cleanup_errors:
            if type(error) is not str or not error or len(error) > _MAX_CLEANUP_ERROR_CHARACTERS:
                raise CoordinatorSupervisorValidationError("cleanup error text is invalid")
        if self.cleanup_errors_truncated and len(self.cleanup_errors) != _MAX_CLEANUP_ERRORS:
            raise CoordinatorSupervisorValidationError(
                "truncated cleanup errors must fill their record budget"
            )

    @property
    def complete(self) -> bool:
        """Return whether every parent-owned resource has final proof."""

        return (
            self.coordinator is not None
            and self.coordinator.reaped
            and self.coordinator.stderr_complete
            and all(status.stderr_complete for status in self.workers)
            and self.coordinator_input_closed
            and self.coordinator_output_closed
            and self.fault_control_closed
            and self.coordinator_pidfd_closed
            and self.worker_pidfds_closed
            and self.process_set_closed
            and self.all_reaped
            and self.runtime_empty
            and not self.cleanup_errors
            and not self.cleanup_errors_truncated
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class CoordinatorStepEvidence:
    """Complete successful parent observation of one committed step."""

    trusted_ready: ReadyLifecyclePayload
    roster: RosterLifecyclePayload
    accepted_evidence_sha256: str
    candidate_wire: bytes
    candidate: PreparedStepCandidate
    channel_evidence_wire: bytes
    channel_evidence: CoordinatorChannelEvidence
    done_observed: bool
    cleanup: CoordinatorSupervisorCleanupEvidence

    def __post_init__(self) -> None:
        if type(self) is not CoordinatorStepEvidence:
            raise CoordinatorSupervisorValidationError("step evidence must use its exact type")
        if type(self.trusted_ready) is not ReadyLifecyclePayload:
            raise CoordinatorSupervisorValidationError("trusted READY must use its exact type")
        self.trusted_ready.__post_init__()
        if type(self.roster) is not RosterLifecyclePayload:
            raise CoordinatorSupervisorValidationError("roster must use its exact type")
        self.roster.__post_init__()
        _digest(self.accepted_evidence_sha256, name="accepted_evidence_sha256")
        if type(self.candidate_wire) is not bytes or not self.candidate_wire:
            raise CoordinatorSupervisorValidationError("candidate wire must be non-empty bytes")
        if type(self.channel_evidence_wire) is not bytes or not self.channel_evidence_wire:
            raise CoordinatorSupervisorValidationError(
                "channel evidence wire must be non-empty bytes"
            )
        if type(self.channel_evidence) is not CoordinatorChannelEvidence:
            raise CoordinatorSupervisorValidationError(
                "channel evidence must use its exact decoded type"
            )
        if self.done_observed is not True:
            raise CoordinatorSupervisorValidationError("successful evidence requires DONE")
        if (
            type(self.cleanup) is not CoordinatorSupervisorCleanupEvidence
            or not self.cleanup.complete
        ):
            raise CoordinatorSupervisorValidationError(
                "successful evidence requires complete parent cleanup"
            )


@dataclass(frozen=True, slots=True, kw_only=True)
class CoordinatorSIGKILLEvidence:
    """Exact event transcript and process proof for one deliberate SIGKILL."""

    target: CoordinatorSIGKILLTarget
    classification: CoordinatorCommitClassification
    trusted_ready: ReadyLifecyclePayload
    roster: RosterLifecyclePayload
    accepted_evidence_sha256: str
    fault_packets: tuple[bytes, ...]
    fault_events: tuple[StepFaultEvent, ...]
    acknowledged_events: int
    target_pid: int
    target_returncode: int
    candidate_wire: bytes | None
    candidate: PreparedStepCandidate | None
    cleanup: CoordinatorSupervisorCleanupEvidence

    def __post_init__(self) -> None:
        if type(self) is not CoordinatorSIGKILLEvidence:
            raise CoordinatorSupervisorValidationError("SIGKILL evidence must use its exact type")
        if type(self.target) is not CoordinatorSIGKILLTarget:
            raise CoordinatorSupervisorValidationError("SIGKILL evidence target is invalid")
        self.target.__post_init__()
        if type(self.classification) is not CoordinatorCommitClassification:
            raise CoordinatorSupervisorValidationError("SIGKILL classification is invalid")
        expected_classification = (
            CoordinatorCommitClassification.PRECOMMIT
            if self.target.barrier is StepFaultBarrier.COORDINATOR_AFTER_ALL_GRADIENT_READY
            else CoordinatorCommitClassification.UNCERTAIN
        )
        if self.classification is not expected_classification:
            raise CoordinatorSupervisorValidationError(
                "SIGKILL classification differs from its exact fault barrier"
            )
        if type(self.trusted_ready) is not ReadyLifecyclePayload:
            raise CoordinatorSupervisorValidationError("SIGKILL trusted READY is invalid")
        self.trusted_ready.__post_init__()
        if type(self.roster) is not RosterLifecyclePayload:
            raise CoordinatorSupervisorValidationError("SIGKILL roster is invalid")
        self.roster.__post_init__()
        _digest(self.accepted_evidence_sha256, name="accepted_evidence_sha256")
        if (
            type(self.fault_packets) is not tuple
            or type(self.fault_events) is not tuple
            or not self.fault_packets
            or len(self.fault_packets) != len(self.fault_events)
            or not all(type(packet) is bytes and packet for packet in self.fault_packets)
            or not all(type(event) is StepFaultEvent for event in self.fault_events)
        ):
            raise CoordinatorSupervisorValidationError("fault transcript is incomplete")
        for packet, event in zip(self.fault_packets, self.fault_events, strict=True):
            event.__post_init__()
            if encode_step_fault_event(event) != packet:
                raise CoordinatorSupervisorValidationError(
                    "fault packet differs from its canonical decoded event"
                )
        if self.acknowledged_events != len(self.fault_events) - 1:
            raise CoordinatorSupervisorValidationError(
                "target event must be the sole unacknowledged transcript suffix"
            )
        _plain_integer(
            self.target_pid, name="target_pid", minimum=1, maximum=_MAX_SIGNED_CREDENTIAL
        )
        if (
            type(self.target_returncode) is not int
            or self.target_returncode != _SIGKILL_RETURN_CODE
        ):
            raise CoordinatorSupervisorValidationError("target return code must prove SIGKILL")
        if (self.candidate_wire is None) != (self.candidate is None):
            raise CoordinatorSupervisorValidationError(
                "candidate wire and decoded candidate must be present together"
            )
        if self.classification is CoordinatorCommitClassification.UNCERTAIN:
            if type(self.candidate_wire) is not bytes or not self.candidate_wire:
                raise CoordinatorSupervisorValidationError(
                    "uncertain SIGKILL evidence requires the retained candidate"
                )
        elif self.candidate_wire is not None:
            raise CoordinatorSupervisorValidationError(
                "gradient-ready precommit SIGKILL must precede candidate retention"
            )
        if (
            type(self.cleanup) is not CoordinatorSupervisorCleanupEvidence
            or not self.cleanup.complete
        ):
            raise CoordinatorSupervisorValidationError(
                "SIGKILL evidence requires complete parent cleanup"
            )


class CoordinatorSupervisorExecutionError(CoordinatorSupervisorError):
    """An unexpected run failure carrying immutable retry classification."""

    def __init__(
        self,
        message: str,
        *,
        classification: CoordinatorCommitClassification,
        cleanup: CoordinatorSupervisorCleanupEvidence,
    ) -> None:
        super().__init__(message)
        self.classification = classification
        self.cleanup = cleanup


class CoordinatorPrecommitError(CoordinatorSupervisorExecutionError):
    """The parent did not begin COMMIT_GO delivery."""


class CoordinatorCommitUncertainError(CoordinatorSupervisorExecutionError):
    """COMMIT_GO may have reached the child, but COMMITTED was not proved."""


class CoordinatorPostcommitError(CoordinatorSupervisorExecutionError):
    """COMMITTED was proved, but later lifecycle or cleanup failed."""


class _MoveOnly:
    __slots__ = ()

    def __copy__(self) -> Never:
        raise TypeError("supervisor ownership values cannot be copied")

    def __deepcopy__(self, memo: object) -> Never:
        del memo
        raise TypeError("supervisor ownership values cannot be deep-copied")

    def __reduce__(self) -> Never:
        raise TypeError("supervisor ownership values cannot be serialized")

    def __reduce_ex__(self, protocol: object) -> Never:
        del protocol
        raise TypeError("supervisor ownership values cannot be serialized")


class _OwnedRawFD(_MoveOnly):
    """Own one numeric descriptor and invalidate before close or transfer."""

    __slots__ = ("_fd",)

    def __init__(self, file_descriptor: int) -> None:
        if type(file_descriptor) is not int or file_descriptor < 0:
            raise CoordinatorSupervisorValidationError("raw descriptor is invalid")
        self._fd = file_descriptor

    @property
    def closed(self) -> bool:
        return self._fd < 0

    def fileno(self) -> int:
        if self._fd < 0:
            raise CoordinatorSupervisorCleanupError("raw descriptor is closed")
        return self._fd

    def take(self) -> int:
        descriptor = self.fileno()
        self._fd = -1
        return descriptor

    def close(self) -> None:
        if self._fd < 0:
            return
        descriptor = self._fd
        self._fd = -1
        try:
            os.close(descriptor)
        except OSError as error:
            raise CoordinatorSupervisorCleanupError(
                "could not close a parent-owned raw descriptor"
            ) from error

    def __enter__(self) -> _OwnedRawFD:
        self.fileno()
        return self

    def __exit__(
        self,
        exception_type: type[BaseException] | None,
        exception: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        del exception, traceback
        try:
            self.close()
        except BaseException:
            if exception_type is None:
                raise

    def __del__(self) -> None:
        try:
            self.close()
        except BaseException:
            pass


def _relocate_descriptor(file_descriptor: int) -> int:
    """Return a CLOEXEC descriptor at least 3, consuming input on every outcome."""

    relocated: int | None = None
    try:
        if file_descriptor >= 3:
            os.set_inheritable(file_descriptor, False)
            return file_descriptor
        import fcntl

        relocated = fcntl.fcntl(file_descriptor, fcntl.F_DUPFD_CLOEXEC, 3)
        os.close(file_descriptor)
        return relocated
    except BaseException:
        for descriptor in (relocated, file_descriptor):
            if descriptor is not None:
                try:
                    os.close(descriptor)
                except BaseException:
                    pass
        raise


def _new_pipe() -> tuple[_OwnedRawFD, _OwnedRawFD]:
    read_owner: _OwnedRawFD | None = None
    write_owner: _OwnedRawFD | None = None
    try:
        read_fd, write_fd = os.pipe2(os.O_CLOEXEC)
        read_owner = _OwnedRawFD(read_fd)
        write_owner = _OwnedRawFD(write_fd)
        read_owner = _OwnedRawFD(_relocate_descriptor(read_owner.take()))
        write_owner = _OwnedRawFD(_relocate_descriptor(write_owner.take()))
    except BaseException as error:
        for owner in (read_owner, write_owner):
            if owner is not None:
                try:
                    owner.close()
                except BaseException:
                    pass
        raise CoordinatorSupervisorError("could not create private coordinator pipes") from error
    return read_owner, write_owner


def _error_text(operation: str, error: BaseException) -> str:
    try:
        rendered = str(error)
    except BaseException:
        rendered = "<unprintable>"
    raw = f"{operation}: {type(error).__name__}: {rendered}"
    safe = raw.encode("utf-8", errors="backslashreplace").decode("utf-8")
    return safe[:_MAX_CLEANUP_ERROR_CHARACTERS]


class _CleanupLog:
    __slots__ = ("errors", "interruption", "truncated")

    def __init__(self) -> None:
        self.errors: list[str] = []
        self.interruption: BaseException | None = None
        self.truncated = False

    def record(self, operation: str, error: BaseException) -> None:
        if not isinstance(error, Exception) and self.interruption is None:
            self.interruption = error
        if len(self.errors) < _MAX_CLEANUP_ERRORS:
            self.errors.append(_error_text(operation, error))
        else:
            self.truncated = True

    def extend(self, errors: tuple[str, ...], *, truncated: bool) -> None:
        """Retain an earlier bounded cleanup record before retrying containment."""

        for error in errors:
            if len(self.errors) < _MAX_CLEANUP_ERRORS:
                self.errors.append(error)
            else:
                self.truncated = True
        if truncated:
            self.truncated = True


class _BoundedStderrDrain(_MoveOnly):
    """Continuously drain one coordinator stderr pipe with bounded retention."""

    __slots__ = (
        "_buffer",
        "_complete",
        "_error",
        "_limit",
        "_lock",
        "_pipe",
        "_seen",
        "_thread",
    )

    def __init__(self, pipe: IO[bytes], *, limit: int, name: str) -> None:
        if type(limit) is not int or limit < 1:
            raise CoordinatorSupervisorValidationError("stderr limit is invalid")
        self._pipe = pipe
        self._limit = limit
        self._buffer = bytearray()
        self._seen = 0
        self._complete = False
        self._error: str | None = None
        self._lock = threading.Lock()
        self._thread = threading.Thread(target=self._run, name=name, daemon=True)
        try:
            self._thread.start()
        except BaseException:
            pipe.close()
            raise

    def _run(self) -> None:
        try:
            descriptor = self._pipe.fileno()
            while True:
                try:
                    chunk = os.read(descriptor, _STDERR_READ_BYTES)
                except InterruptedError:
                    continue
                if not chunk:
                    break
                with self._lock:
                    self._seen += len(chunk)
                    remaining = self._limit - len(self._buffer)
                    if remaining > 0:
                        self._buffer.extend(chunk[:remaining])
        except BaseException as error:
            with self._lock:
                self._error = type(error).__name__
        finally:
            try:
                self._pipe.close()
            except BaseException as error:
                with self._lock:
                    if self._error is None:
                        self._error = type(error).__name__
            with self._lock:
                self._complete = True

    def join_until(self, deadline: float) -> bool:
        remaining = max(0.0, deadline - time.monotonic())
        self._thread.join(remaining)
        return not self._thread.is_alive()

    def snapshot(self) -> tuple[bytes, int, bool, bool, str | None]:
        with self._lock:
            retained = bytes(self._buffer)
            return (
                retained,
                self._seen,
                self._seen > len(retained) or self._error is not None,
                self._complete,
                self._error,
            )


class _PinnedDirectory(_MoveOnly):
    __slots__ = ("device", "file_descriptor", "inode", "path")

    def __init__(self, path: Path, *, private: bool) -> None:
        raw = os.fspath(path)
        try:
            resolved = path.resolve(strict=True)
        except OSError as error:
            raise CoordinatorSupervisorValidationError(
                "directory authority is unavailable"
            ) from error
        if resolved != path:
            raise CoordinatorSupervisorValidationError(
                "directory authority must not traverse symbolic links"
            )
        flags = os.O_RDONLY | os.O_NONBLOCK | os.O_CLOEXEC | os.O_DIRECTORY | os.O_NOFOLLOW
        descriptor_owner: _OwnedRawFD | None = None
        try:
            descriptor_owner = _OwnedRawFD(os.open(raw, flags))
            metadata = os.fstat(descriptor_owner.fileno())
            if (
                not stat.S_ISDIR(metadata.st_mode)
                or metadata.st_uid != os.geteuid()
                or (private and metadata.st_mode & 0o077)
            ):
                raise CoordinatorSupervisorValidationError(
                    "directory authority has unsafe type, owner, or permissions"
                )
        except BaseException as primary:
            cleanup_log = _CleanupLog()
            if descriptor_owner is not None:
                try:
                    descriptor_owner.close()
                except BaseException as error:
                    cleanup_log.record("closing partially pinned directory", error)
            if not isinstance(primary, Exception):
                raise
            if cleanup_log.interruption is not None:
                raise cleanup_log.interruption from None
            for detail in cleanup_log.errors:
                try:
                    primary.add_note(detail)
                except BaseException:
                    break
            if isinstance(primary, OSError):
                raise CoordinatorSupervisorValidationError(
                    "directory authority cannot be pinned"
                ) from primary
            raise
        self.path = path
        self.file_descriptor = descriptor_owner.take()
        self.device = metadata.st_dev
        self.inode = metadata.st_ino

    @property
    def closed(self) -> bool:
        return self.file_descriptor < 0

    def names(self) -> tuple[str, ...]:
        if self.closed:
            raise CoordinatorSupervisorCleanupError("pinned directory is closed")
        try:
            return tuple(sorted(os.listdir(self.file_descriptor)))
        except OSError as error:
            raise CoordinatorSupervisorCleanupError("cannot inspect pinned directory") from error

    def require_path_identity(self) -> None:
        """Prove the configured pathname still names this pinned directory."""

        if self.closed:
            raise CoordinatorSupervisorProtocolError("pinned directory is closed")
        try:
            metadata = os.stat(self.path, follow_symlinks=False)
        except OSError as error:
            raise CoordinatorSupervisorProtocolError(
                "pinned directory pathname is unavailable"
            ) from error
        if (
            not stat.S_ISDIR(metadata.st_mode)
            or metadata.st_uid != os.geteuid()
            or (metadata.st_dev, metadata.st_ino) != (self.device, self.inode)
        ):
            raise CoordinatorSupervisorProtocolError("pinned directory pathname changed identity")

    def socket_identity(self, leaf: str) -> tuple[int, int]:
        if self.closed:
            raise CoordinatorSupervisorProtocolError("runtime directory authority is closed")
        try:
            metadata = os.stat(
                leaf,
                dir_fd=self.file_descriptor,
                follow_symlinks=False,
            )
        except OSError as error:
            raise CoordinatorSupervisorProtocolError(
                "coordinator socket is unavailable through the pinned runtime"
            ) from error
        if (
            not stat.S_ISSOCK(metadata.st_mode)
            or metadata.st_uid != os.geteuid()
            or metadata.st_gid != os.getegid()
            or metadata.st_nlink != 1
            or metadata.st_ino <= 0
        ):
            raise CoordinatorSupervisorProtocolError("coordinator socket metadata is not trusted")
        return metadata.st_dev, metadata.st_ino

    def close(self) -> None:
        if self.closed:
            return
        descriptor = self.file_descriptor
        self.file_descriptor = -1
        try:
            os.close(descriptor)
        except OSError as error:
            raise CoordinatorSupervisorCleanupError("cannot close pinned directory") from error

    def __del__(self) -> None:
        try:
            self.close()
        except BaseException:
            pass


@dataclass(frozen=True, slots=True)
class _ParentIdentity:
    pid: int
    uid: int
    gid: int


@dataclass(frozen=True, slots=True)
class _ExecutableAuthority:
    """Pinned resolved inode behind one possibly-symlinked venv executable."""

    path: str
    device: int
    inode: int
    uid: int
    gid: int

    @classmethod
    def capture(cls, executable: str) -> _ExecutableAuthority:
        if type(executable) is not str or not executable:
            raise CoordinatorSupervisorValidationError("executable must be an exact path string")
        path = Path(executable)
        if (
            not path.is_absolute()
            or executable.startswith("//")
            or ".." in path.parts
            or os.fspath(path) != executable
        ):
            raise CoordinatorSupervisorValidationError(
                "executable must use one normalized absolute executable path"
            )
        try:
            metadata = os.stat(path, follow_symlinks=True)
        except OSError as error:
            raise CoordinatorSupervisorValidationError("executable is unavailable") from error
        if (
            not stat.S_ISREG(metadata.st_mode)
            or metadata.st_uid not in (0, os.geteuid())
            or metadata.st_mode & 0o022
            or not os.access(path, os.X_OK)
            or metadata.st_ino <= 0
        ):
            raise CoordinatorSupervisorValidationError(
                "resolved executable has unsafe type, owner, mode, or permissions"
            )
        return cls(
            executable,
            metadata.st_dev,
            metadata.st_ino,
            metadata.st_uid,
            metadata.st_gid,
        )

    def _matches(self, metadata: os.stat_result) -> bool:
        return (
            stat.S_ISREG(metadata.st_mode)
            and metadata.st_uid == self.uid
            and metadata.st_gid == self.gid
            and (metadata.st_dev, metadata.st_ino) == (self.device, self.inode)
            and not metadata.st_mode & 0o022
        )

    def require_path_identity(self) -> None:
        try:
            metadata = os.stat(self.path, follow_symlinks=True)
        except OSError as error:
            raise CoordinatorSupervisorProtocolError(
                "pinned executable pathname is unavailable"
            ) from error
        if not self._matches(metadata) or not os.access(self.path, os.X_OK):
            raise CoordinatorSupervisorProtocolError(
                "pinned executable pathname changed resolved identity"
            )

    def require_process_executable(self, pid: int) -> None:
        _plain_integer(
            pid,
            name="executable process pid",
            minimum=1,
            maximum=_MAX_SIGNED_CREDENTIAL,
        )
        try:
            metadata = os.stat(f"/proc/{pid}/exe", follow_symlinks=True)
        except OSError as error:
            raise CoordinatorSupervisorProtocolError(
                "direct child executable identity is unavailable"
            ) from error
        if not self._matches(metadata):
            raise CoordinatorSupervisorProtocolError(
                "direct child executable differs from pinned authority"
            )


@dataclass(frozen=True, slots=True)
class _ParentAuthority:
    workload: FashionMNISTWorkload
    ledger: DataLedger
    registry: StateRootRegistry
    prior_global_step: int
    prior_cursor: LedgerCursor
    prior_logical_root: str


def _current_parent_identity(config: CoordinatorProcessConfig) -> _ParentIdentity:
    try:
        identity = _ParentIdentity(os.getpid(), os.geteuid(), os.getegid())
    except BaseException as error:
        raise CoordinatorSupervisorValidationError("cannot inspect parent identity") from error
    if (
        identity.pid != config.supervisor_pid
        or identity.uid != config.supervisor_uid
        or identity.gid != config.supervisor_gid
    ):
        raise CoordinatorSupervisorValidationError(
            "config supervisor identity differs from the live parent"
        )
    return identity


def _require_parent_identity(config: CoordinatorProcessConfig, expected: _ParentIdentity) -> None:
    if _current_parent_identity(config) != expected:
        raise CoordinatorSupervisorProtocolError("parent identity changed during supervision")


def _load_parent_workload(config: CoordinatorProcessConfig) -> FashionMNISTWorkload:
    try:
        dataset = load_fashion_mnist(config.cache_directory)
    except Exception as error:
        raise CoordinatorSupervisorValidationError("pinned Fashion-MNIST load failed") from error
    if type(dataset) is not FashionMNISTDataset or config.subset_count > dataset.train.count:
        raise CoordinatorSupervisorValidationError("pinned Fashion-MNIST result is invalid")
    try:
        workload = FashionMNISTWorkload(
            dataset.train,
            tuple(range(config.subset_count)),
            run_seed=config.run_seed,
            model_seed=config.model_seed,
            source_commit=dataset.source_commit,
        )
    except (TypeError, ValueError) as error:
        raise CoordinatorSupervisorValidationError("parent workload construction failed") from error
    observed = (
        workload.dataset_sha256,
        workload.config_sha256,
        workload.workload_sha256,
    )
    expected = (
        config.dataset_sha256,
        config.config_sha256,
        config.workload_sha256,
    )
    if not all(
        hmac.compare_digest(actual, wanted)
        for actual, wanted in zip(observed, expected, strict=True)
    ):
        raise CoordinatorSupervisorValidationError(
            "parent workload identity differs from coordinator config"
        )
    return workload


def _cold_prior_authority(
    config: CoordinatorProcessConfig,
    workload: FashionMNISTWorkload,
    ledger: DataLedger,
) -> _ParentAuthority:
    # Heavy runtime imports stay behind the explicit production authority build.
    from shardlift.state_roots import ChunkPayload
    from shardlift.tensor_runtime import (
        FashionMLP,
        TensorRegistry,
        configure_deterministic_torch,
        logical_run_state_root,
        model_state_root_from_chunks,
        optimizer_state_root,
    )

    try:
        configure_deterministic_torch(config.model_seed)
        model = FashionMLP(seed=config.model_seed)
        tensor_registry = TensorRegistry.from_model(model, model_spec=workload.model_spec)
        states = tensor_registry.initialize_owned_state(model, world_size=1, rank=0)
        chunks = tuple(ChunkPayload(state.chunk_id, state.parameter) for state in states)
        model_root = model_state_root_from_chunks(chunks, tensor_registry)
        optimizer_root = optimizer_state_root(states, tensor_registry, workload.adamw)
        cursor = ledger.initial_cursor()
        logical_root = logical_run_state_root(
            run_id=config.run_id,
            config_sha256=workload.config_sha256,
            dataset_sha256=workload.dataset_sha256,
            model_schema_sha256=tensor_registry.model_schema_sha256,
            global_step=0,
            next_cursor_sha256=step_cursor_sha256(epoch=cursor.epoch, batch=cursor.batch),
            model_root=model_root,
            optimizer_root=optimizer_root,
        )
        registry = tensor_registry.state_root_registry
    except (AttributeError, TypeError, ValueError) as error:
        raise CoordinatorSupervisorValidationError(
            "cold parent authority could not be independently derived"
        ) from error
    return _ParentAuthority(workload, ledger, registry, 0, cursor, logical_root)


def _recovered_parent_authority(
    config: CoordinatorProcessConfig,
    workload: FashionMNISTWorkload,
    ledger: DataLedger,
) -> _ParentAuthority:
    source = config.recovery
    if source is None:  # pragma: no cover - guarded by the caller
        raise CoordinatorSupervisorValidationError("recovery source is missing")
    expectations = CheckpointExpectations(
        run_id=config.run_id,
        config_sha256=workload.config_sha256,
        dataset_sha256=workload.dataset_sha256,
        ledger=ledger,
        model_spec=workload.model_spec,
        optimizer=workload.adamw,
    )
    anchors = RollbackAnchors(
        minimum_generation=source.minimum_generation,
        required_ancestor_commit_sha256=source.required_ancestor_commit_sha256,
    )
    try:
        with CheckpointStore.open(source.checkpoint_root) as store:
            recovered = store.recover(
                expectations,
                limits=CheckpointScanLimits(),
                anchors=anchors,
                lock_timeout_seconds=config.timeout_seconds,
            )
        if type(recovered) is not VerifiedCheckpointHead:
            raise CoordinatorSupervisorValidationError(
                "parent checkpoint source has no verified head"
            )
        recovered = validate_verified_checkpoint_head(recovered, expectations)
    except Exception as error:
        raise CoordinatorSupervisorValidationError("parent checkpoint recovery failed") from error
    try:
        manifest = recovered.manifest
        state = committed_state_from_head(recovered, expectations)
        chain_digests = tuple(node.commit_sha256 for node in recovered.chain)
        observed = (
            manifest.generation,
            state.global_step,
            recovered.head.commit_sha256,
            recovered.head.verified_manifest.manifest_sha256,
            state.roots.logical_state_sha256,
            manifest.run_id,
            manifest.config_sha256,
            manifest.dataset_sha256,
            manifest.model_schema_sha256,
            state.world_size,
        )
        expected = (
            source.expected_generation,
            source.expected_global_step,
            source.expected_commit_sha256,
            source.expected_manifest_sha256,
            source.expected_logical_state_sha256,
            config.run_id,
            config.config_sha256,
            config.dataset_sha256,
            ModelSpec().sha256,
            config.world_size,
        )
        if observed != expected:
            raise CoordinatorSupervisorValidationError(
                "parent recovery differs from the configured exact head"
            )
        if source.required_ancestor_commit_sha256 not in chain_digests:
            raise CoordinatorSupervisorValidationError(
                "parent recovery chain omits the required ancestor"
            )
        registry = StateRootRegistry(model_spec=workload.model_spec)
    except CoordinatorSupervisorValidationError:
        raise
    except (AttributeError, TypeError, ValueError) as error:
        raise CoordinatorSupervisorValidationError(
            "parent recovery authority cannot be snapshotted"
        ) from error
    return _ParentAuthority(
        workload,
        ledger,
        registry,
        state.global_step,
        LedgerCursor(epoch=state.next_cursor.epoch, batch=state.next_cursor.batch),
        state.roots.logical_state_sha256,
    )


def _build_parent_authority(config: CoordinatorProcessConfig) -> _ParentAuthority:
    workload = _load_parent_workload(config)
    try:
        ledger = DataLedger(
            tuple(workload.sample_ids),
            run_seed=workload.run_seed,
            dataset_sha256=workload.dataset_sha256,
            config_sha256=workload.config_sha256,
        )
    except (TypeError, ValueError) as error:
        raise CoordinatorSupervisorValidationError("parent ledger reconstruction failed") from error
    if config.recovery is None:
        return _cold_prior_authority(config, workload, ledger)
    return _recovered_parent_authority(config, workload, ledger)


def _coordinator_process_contract() -> tuple[int, int, int, int]:
    """Load the child exit/stderr contract only at the launch boundary."""

    from shardlift.coordinator_process import (
        EXIT_RUNTIME_FAILURE,
        EXIT_SUCCESS,
        EXIT_USAGE_ERROR,
        MAX_STDERR_BYTES,
    )

    return EXIT_SUCCESS, EXIT_RUNTIME_FAILURE, EXIT_USAGE_ERROR, MAX_STDERR_BYTES


def _worker_process_contract() -> tuple[int, int, int, int]:
    from shardlift.worker_process import (
        EXIT_RUNTIME_FAILURE,
        EXIT_SUCCESS,
        EXIT_USAGE_ERROR,
        MAX_STDERR_BYTES,
    )

    return EXIT_SUCCESS, EXIT_RUNTIME_FAILURE, EXIT_USAGE_ERROR, MAX_STDERR_BYTES


def _remaining(deadline: float, *, operation: str) -> float:
    now = time.monotonic()
    if not math.isfinite(now) or not math.isfinite(deadline):
        raise CoordinatorSupervisorProtocolError("supervisor monotonic clock is not finite")
    remaining = deadline - now
    if remaining <= 0.0:
        raise CoordinatorSupervisorTimeoutError(f"timed out while {operation}")
    return remaining


def _recv_lifecycle(
    reader: CoordinatorPipeReader,
    *,
    deadline: float,
    operation: str,
) -> CoordinatorLifecycleFrame:
    return reader.recv_lifecycle(
        timeout_seconds=min(
            reader.timeout_seconds,
            _remaining(deadline, operation=operation),
        )
    )


def _send_lifecycle(
    writer: CoordinatorPipeWriter,
    frame: CoordinatorLifecycleFrame,
    *,
    deadline: float,
    operation: str,
) -> None:
    writer.send_lifecycle(
        frame,
        timeout_seconds=min(
            writer.timeout_seconds,
            _remaining(deadline, operation=operation),
        ),
    )


def _recv_blob(
    reader: CoordinatorPipeReader,
    length: int,
    *,
    max_bytes: int,
    deadline: float,
    operation: str,
) -> bytes:
    return reader.recv_blob(
        length,
        max_bytes=max_bytes,
        timeout_seconds=min(
            reader.timeout_seconds,
            _remaining(deadline, operation=operation),
        ),
    )


class _UnpinnedCoordinatorChildError(CoordinatorSupervisorError):
    """A spawned child for which Linux refused to mint PID authority."""

    def __init__(
        self,
        process: subprocess.Popen[bytes],
        argv: tuple[str, ...],
        stderr: IO[bytes],
    ) -> None:
        super().__init__("coordinator spawned without acquirable pidfd authority")
        self.process = process
        self.argv = argv
        self.stderr = stderr


_DEFERRED_COORDINATOR_LOCK = threading.Lock()
_DEFERRED_COORDINATOR_OWNERS: dict[
    int,
    tuple[
        subprocess.Popen[bytes],
        _OwnedRawFD | None,
        _BoundedStderrDrain | None,
        IO[bytes] | None,
    ],
] = {}


def _deferred_coordinator_reap(
    process: subprocess.Popen[bytes],
    authority: _OwnedRawFD | None,
    drain: _BoundedStderrDrain | None,
    stderr: IO[bytes] | None,
) -> None:
    """Own a failed launch until its exact child is reaped, then release authority."""

    while True:
        try:
            returncode = process.poll()
        except BaseException:
            returncode = None
        if returncode is not None:
            break
        if authority is not None and not authority.closed:
            try:
                signal.pidfd_send_signal(authority.fileno(), signal.SIGKILL, None, 0)
            except ProcessLookupError:
                try:
                    process.poll()
                except BaseException:
                    pass
            except BaseException:
                pass
        try:
            process.wait(timeout=1.0)
        except subprocess.TimeoutExpired:
            continue
        except BaseException:
            threading.Event().wait(0.05)
            continue
    if drain is not None:
        try:
            drain.join_until(time.monotonic() + 1.0)
        except BaseException:
            pass
    elif stderr is not None:
        try:
            stderr.close()
        except BaseException:
            pass
    if authority is not None:
        try:
            authority.close()
        except BaseException:
            pass


def _run_registered_coordinator_reaper(
    key: int,
    ownership: tuple[
        subprocess.Popen[bytes],
        _OwnedRawFD | None,
        _BoundedStderrDrain | None,
        IO[bytes] | None,
    ],
) -> None:
    _deferred_coordinator_reap(*ownership)
    with _DEFERRED_COORDINATOR_LOCK:
        if _DEFERRED_COORDINATOR_OWNERS.get(key) is ownership:
            del _DEFERRED_COORDINATOR_OWNERS[key]


def _start_deferred_coordinator_reaper(
    process: subprocess.Popen[bytes],
    authority: _OwnedRawFD | None,
    drain: _BoundedStderrDrain | None,
    stderr: IO[bytes] | None,
) -> None:
    key = id(process)
    ownership = (process, authority, drain, stderr)
    with _DEFERRED_COORDINATOR_LOCK:
        if key in _DEFERRED_COORDINATOR_OWNERS:
            return
        _DEFERRED_COORDINATOR_OWNERS[key] = ownership
        thread = threading.Thread(
            target=_run_registered_coordinator_reaper,
            args=(key, ownership),
            name=f"shardlift-failed-coordinator-reaper-pid-{process.pid}",
            daemon=True,
        )
    # Preserve ownership in the registry even if the runtime cannot start the
    # daemon. Dropping the last exact pidfd would be less safe than leaking it.
    thread.start()


def _coordinator_reaper_owns(process: subprocess.Popen[bytes]) -> bool:
    with _DEFERRED_COORDINATOR_LOCK:
        ownership = _DEFERRED_COORDINATOR_OWNERS.get(id(process))
        return ownership is not None and ownership[0] is process


class _DirectCoordinatorChild(_MoveOnly):
    """Own one direct coordinator process, stderr drain, and pidfd."""

    __slots__ = ("argv", "drain", "pidfd", "process")

    def __init__(
        self,
        process: subprocess.Popen[bytes],
        argv: tuple[str, ...],
        drain: _BoundedStderrDrain,
        pidfd: _OwnedRawFD,
    ) -> None:
        self.process = process
        self.argv = argv
        self.drain = drain
        self.pidfd = pidfd

    @classmethod
    def launch(
        cls,
        config: CoordinatorProcessConfig,
        *,
        child_input_fd: int,
        child_output_fd: int,
        step_fault_fd: int | None,
        executable: str,
    ) -> _DirectCoordinatorChild:
        argv = coordinator_argv(
            config,
            executable=executable,
            step_fault_fd=step_fault_fd,
        )
        pass_fds = () if step_fault_fd is None else (step_fault_fd,)
        process: subprocess.Popen[bytes] | None = None
        pidfd: _OwnedRawFD | None = None
        raw_pidfd_owner: _OwnedRawFD | None = None
        candidate_pidfd_owner: _OwnedRawFD | None = None
        drain: _BoundedStderrDrain | None = None
        try:
            process = subprocess.Popen(
                argv,
                shell=False,
                stdin=child_input_fd,
                stdout=child_output_fd,
                stderr=subprocess.PIPE,
                close_fds=True,
                pass_fds=pass_fds,
                bufsize=0,
                start_new_session=False,
            )
            if type(process.pid) is not int or process.pid <= 0:
                raise CoordinatorSupervisorError("coordinator returned an invalid PID")
            try:
                raw_pidfd = os.pidfd_open(process.pid, 0)
            except (AttributeError, OSError) as error:
                stderr = process.stderr
                if stderr is None:
                    raise CoordinatorSupervisorError(
                        "coordinator stderr pipe was not created"
                    ) from error
                # Ownership is transferred to the launch orchestrator, which
                # first closes every inherited pipe capability and then reaps
                # the child naturally. No raw-PID signal is safe here.
                raise _UnpinnedCoordinatorChildError(process, argv, stderr) from None
            raw_pidfd_owner = _OwnedRawFD(raw_pidfd)
            try:
                os.set_inheritable(raw_pidfd_owner.fileno(), False)
                # Relocate a duplicate so the raw pidfd remains exact rollback
                # authority until the final owner has been constructed.
                candidate_pidfd_owner = _OwnedRawFD(os.dup(raw_pidfd_owner.fileno()))
                pidfd = _OwnedRawFD(_relocate_descriptor(candidate_pidfd_owner.take()))
            finally:
                if candidate_pidfd_owner is not None:
                    candidate_pidfd_owner.close()
            raw_pidfd_owner.close()
            stderr = process.stderr
            if stderr is None:
                raise CoordinatorSupervisorError("coordinator stderr pipe was not created")
            stderr_limit = _coordinator_process_contract()[3]
            drain = _BoundedStderrDrain(
                stderr,
                limit=stderr_limit,
                name=f"shardlift-coordinator-stderr-pid-{process.pid}",
            )
            return cls(process, argv, drain, pidfd)
        except _UnpinnedCoordinatorChildError:
            raise
        except BaseException as primary:
            rollback_log = _CleanupLog()
            transferred_authority: _OwnedRawFD | None = None
            transferred_stderr: IO[bytes] | None = None
            deferred_owned = False
            if process is not None:
                rollback_authority = next(
                    (
                        owner
                        for owner in (pidfd, raw_pidfd_owner, candidate_pidfd_owner)
                        if owner is not None and not owner.closed
                    ),
                    None,
                )
                if rollback_authority is not None:
                    for _ in range(2):
                        try:
                            signal.pidfd_send_signal(
                                rollback_authority.fileno(),
                                signal.SIGKILL,
                                None,
                                0,
                            )
                        except ProcessLookupError:
                            try:
                                process.poll()
                            except BaseException as error:
                                rollback_log.record("polling failed coordinator", error)
                            break
                        except BaseException as error:
                            rollback_log.record("killing failed coordinator", error)
                            continue
                        break
                try:
                    process.wait(timeout=1.0)
                except subprocess.TimeoutExpired:
                    pass
                except BaseException as error:
                    rollback_log.record("reaping failed coordinator", error)
                try:
                    process_live = process.poll() is None
                except BaseException as error:
                    rollback_log.record("polling failed coordinator after wait", error)
                    process_live = True
                if process_live:
                    transferred_authority = rollback_authority
                    transferred_stderr = process.stderr if drain is None else None
                    try:
                        _start_deferred_coordinator_reaper(
                            process,
                            transferred_authority,
                            drain,
                            transferred_stderr,
                        )
                    except BaseException as error:
                        rollback_log.record("starting failed coordinator reaper", error)
                    deferred_owned = _coordinator_reaper_owns(process)
                if drain is not None and not process_live:
                    try:
                        drain.join_until(time.monotonic() + 1.0)
                    except BaseException as error:
                        rollback_log.record("draining failed coordinator stderr", error)
                if drain is None and process.stderr is not None and not deferred_owned:
                    try:
                        process.stderr.close()
                    except BaseException as error:
                        rollback_log.record("closing failed coordinator stderr", error)
            closed_owners: list[_OwnedRawFD] = []
            for owner in (candidate_pidfd_owner, raw_pidfd_owner, pidfd):
                if owner is not None and all(owner is not seen for seen in closed_owners):
                    closed_owners.append(owner)
                    if deferred_owned and owner is transferred_authority:
                        continue
                    try:
                        owner.close()
                    except BaseException as error:
                        rollback_log.record("closing failed coordinator pidfd", error)
            if isinstance(primary, Exception) and rollback_log.interruption is not None:
                raise rollback_log.interruption from None
            raise

    @property
    def pid(self) -> int:
        return self.process.pid

    @property
    def pidfd_closed(self) -> bool:
        return self.pidfd.closed

    def running(self) -> bool:
        return self.process.poll() is None

    def require_executable(self, authority: _ExecutableAuthority) -> None:
        if type(authority) is not _ExecutableAuthority:
            raise CoordinatorSupervisorProtocolError(
                "coordinator executable authority has an inexact type"
            )
        if not self.running() or self._pidfd_exited():
            raise CoordinatorSupervisorProtocolError(
                "coordinator exited before executable identity verification"
            )
        authority.require_process_executable(self.pid)
        if not self.running() or self._pidfd_exited():
            raise CoordinatorSupervisorProtocolError(
                "coordinator exited during executable identity verification"
            )

    def _pidfd_exited(self) -> bool:
        descriptor = self.pidfd.fileno()
        poller = select.poll()
        poller.register(descriptor, select.POLLIN | select.POLLERR | select.POLLHUP)
        return bool(poller.poll(0))

    def deliberate_sigkill(self) -> None:
        if not self.running() or self._pidfd_exited():
            raise CoordinatorSupervisorProtocolError(
                "coordinator was not live at its SIGKILL boundary"
            )
        try:
            signal.pidfd_send_signal(self.pidfd.fileno(), signal.SIGKILL, None, 0)
        except (AttributeError, OSError) as error:
            raise CoordinatorSupervisorProtocolError(
                "could not SIGKILL the pidfd-pinned coordinator"
            ) from error

    def send_cleanup_signal(self, selected_signal: signal.Signals) -> None:
        if not self.running():
            return
        try:
            signal.pidfd_send_signal(self.pidfd.fileno(), selected_signal, None, 0)
        except ProcessLookupError:
            self.process.poll()
        except (AttributeError, OSError) as error:
            raise CoordinatorSupervisorCleanupError(
                "could not signal the direct coordinator during cleanup"
            ) from error

    def wait_until(self, deadline: float) -> int:
        try:
            returncode = self.process.wait(
                timeout=_remaining(deadline, operation="reaping the coordinator")
            )
        except subprocess.TimeoutExpired as error:
            raise CoordinatorSupervisorTimeoutError(
                "timed out while reaping the coordinator"
            ) from error
        except (OSError, subprocess.SubprocessError) as error:
            raise CoordinatorSupervisorCleanupError("could not reap the coordinator") from error
        finally:
            if self.process.returncode is not None:
                self.drain.join_until(deadline)
        return returncode

    def status(self) -> CoordinatorChildStatus:
        returncode = self.process.poll()
        stderr, seen, truncated, complete, drain_error = self.drain.snapshot()
        return CoordinatorChildStatus(
            argv=self.argv,
            pid=self.pid,
            running=returncode is None,
            returncode=returncode,
            stderr=stderr,
            stderr_bytes_seen=seen,
            stderr_truncated=truncated,
            stderr_complete=complete,
            stderr_drain_error=drain_error,
            reaped=returncode is not None,
        )

    def close_pidfd(self) -> None:
        self.pidfd.close()


class _ParentFaultControl(_MoveOnly):
    """Parent owner of the exact one-packet-at-a-time fault capability."""

    __slots__ = ("_closed", "_socket")

    def __init__(self, endpoint: socket.socket) -> None:
        self._socket = endpoint
        self._closed = False
        endpoint.set_inheritable(False)

    @property
    def closed(self) -> bool:
        return self._closed

    def fileno(self) -> int:
        if self._closed:
            raise CoordinatorSupervisorCleanupError("fault control is closed")
        return self._socket.fileno()

    def recv_event(self, *, deadline: float) -> tuple[bytes, StepFaultEvent]:
        if self._closed:
            raise CoordinatorSupervisorProtocolError("fault control is closed")
        try:
            self._socket.settimeout(_remaining(deadline, operation="receiving a step fault event"))
            packet, ancillary, message_flags, _address = self._socket.recvmsg(
                STEP_FAULT_EVENT_MAX_BYTES + 1
            )
        except TimeoutError as error:
            raise CoordinatorSupervisorTimeoutError(
                "timed out while receiving a step fault event"
            ) from error
        except OSError as error:
            raise CoordinatorSupervisorProtocolError("step fault event receive failed") from error
        truncated = getattr(socket, "MSG_TRUNC", 0) | getattr(socket, "MSG_CTRUNC", 0)
        if (
            not packet
            or ancillary
            or message_flags & truncated
            or len(packet) > STEP_FAULT_EVENT_MAX_BYTES
        ):
            raise CoordinatorSupervisorProtocolError(
                "step fault event has an invalid packet boundary"
            )
        try:
            event = decode_step_fault_event(packet)
        except (TypeError, ValueError) as error:
            raise CoordinatorSupervisorProtocolError("step fault event is invalid") from error
        if encode_step_fault_event(event) != packet:
            raise CoordinatorSupervisorProtocolError("step fault event is not canonical")
        return packet, event

    def acknowledge(self, packet: bytes) -> None:
        acknowledgement = hashlib.sha256(packet).digest()
        if len(acknowledgement) != STEP_FAULT_ACK_BYTES:
            raise CoordinatorSupervisorProtocolError(
                "step fault acknowledgement length is inconsistent"
            )
        try:
            sent = self._socket.send(acknowledgement)
        except OSError as error:
            raise CoordinatorSupervisorProtocolError(
                "step fault acknowledgement send failed"
            ) from error
        if sent != STEP_FAULT_ACK_BYTES:
            raise CoordinatorSupervisorProtocolError(
                "step fault acknowledgement was not one complete packet"
            )

    def require_eof(self, *, deadline: float) -> None:
        try:
            self._socket.settimeout(
                _remaining(deadline, operation="proving step fault control EOF")
            )
            packet, ancillary, message_flags, _address = self._socket.recvmsg(1)
        except TimeoutError as error:
            raise CoordinatorSupervisorTimeoutError(
                "timed out while proving step fault control EOF"
            ) from error
        except OSError as error:
            raise CoordinatorSupervisorProtocolError(
                "step fault control EOF check failed"
            ) from error
        truncated = getattr(socket, "MSG_TRUNC", 0) | getattr(socket, "MSG_CTRUNC", 0)
        if packet or ancillary or message_flags & truncated:
            raise CoordinatorSupervisorProtocolError("step fault control did not end at exact EOF")

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._socket.close()
        except OSError as error:
            raise CoordinatorSupervisorCleanupError("could not close fault control") from error

    def __del__(self) -> None:
        try:
            self.close()
        except BaseException:
            pass


def _new_fault_control_pair() -> tuple[_ParentFaultControl, _OwnedRawFD]:
    socket_type = socket.SOCK_SEQPACKET | getattr(socket, "SOCK_CLOEXEC", 0)
    try:
        parent_endpoint, child_endpoint = socket.socketpair(socket.AF_UNIX, socket_type)
    except OSError as error:
        raise CoordinatorSupervisorError(
            "could not create the private step fault control"
        ) from error
    child_fd: _OwnedRawFD | None = None
    try:
        parent_endpoint.set_inheritable(False)
        child_endpoint.set_inheritable(False)
        child_fd = _OwnedRawFD(_relocate_descriptor(child_endpoint.detach()))
        return _ParentFaultControl(parent_endpoint), child_fd
    except BaseException:
        if child_fd is not None:
            try:
                child_fd.close()
            except BaseException:
                pass
        try:
            parent_endpoint.close()
        except BaseException:
            pass
        try:
            child_endpoint.close()
        except BaseException:
            pass
        raise


@dataclass(slots=True)
class _InputPins:
    runtime: _PinnedDirectory
    cache: _PinnedDirectory
    recovery: _PinnedDirectory | None

    @property
    def closed(self) -> bool:
        return (
            self.runtime.closed
            and self.cache.closed
            and (self.recovery is None or self.recovery.closed)
        )

    def require_path_identities(self) -> None:
        self.runtime.require_path_identity()
        self.cache.require_path_identity()
        if self.recovery is not None:
            self.recovery.require_path_identity()

    def close(self, log: _CleanupLog) -> None:
        for name, pinned in (
            ("recovery directory", self.recovery),
            ("cache directory", self.cache),
            ("runtime directory", self.runtime),
        ):
            if pinned is None:
                continue
            try:
                pinned.close()
            except BaseException as error:
                log.record(f"closing {name}", error)


def _paths_overlap(first: Path, second: Path) -> bool:
    return first == second or first in second.parents or second in first.parents


def _pin_inputs(config: CoordinatorProcessConfig) -> _InputPins:
    runtime = _PinnedDirectory(config.runtime_directory, private=True)
    cache: _PinnedDirectory | None = None
    recovery: _PinnedDirectory | None = None
    try:
        if runtime.names():
            raise CoordinatorSupervisorValidationError(
                "private coordinator runtime must be empty before launch"
            )
        cache = _PinnedDirectory(config.cache_directory, private=False)
        if _paths_overlap(runtime.path, cache.path) or (
            runtime.device,
            runtime.inode,
        ) == (cache.device, cache.inode):
            raise CoordinatorSupervisorValidationError(
                "runtime and dataset cache authorities must be disjoint"
            )
        if config.recovery is not None:
            recovery = _PinnedDirectory(config.recovery.checkpoint_root, private=False)
            identities = {
                (runtime.device, runtime.inode),
                (cache.device, cache.inode),
                (recovery.device, recovery.inode),
            }
            if len(identities) != 3 or any(
                _paths_overlap(recovery.path, other) for other in (runtime.path, cache.path)
            ):
                raise CoordinatorSupervisorValidationError(
                    "runtime, cache, and recovery authorities must be disjoint"
                )
        return _InputPins(runtime, cache, recovery)
    except BaseException as primary:
        cleanup_log = _CleanupLog()
        for pinned in (recovery, cache, runtime):
            if pinned is not None:
                try:
                    pinned.close()
                except BaseException as error:
                    cleanup_log.record("closing partially pinned input", error)
        if isinstance(primary, Exception):
            if cleanup_log.interruption is not None:
                raise cleanup_log.interruption from None
            for detail in cleanup_log.errors:
                try:
                    primary.add_note(detail)
                except BaseException:
                    break
        raise


class _WorkerPidfds(_MoveOnly):
    __slots__ = ("_descriptors", "_pids")

    def __init__(self) -> None:
        self._descriptors: dict[int, _OwnedRawFD] = {}
        self._pids: dict[int, int] = {}

    @property
    def closed(self) -> bool:
        return all(descriptor.closed for descriptor in self._descriptors.values())

    @property
    def identities(self) -> tuple[tuple[int, int], ...]:
        """Return the exact rank/PID identities for every retained authority."""

        return tuple((rank, self._pids[rank]) for rank in sorted(self._descriptors))

    def add(self, rank: int, pid: int, /) -> None:
        """Pin exact PID authority at the WorkerProcessSet spawn boundary."""

        if rank in self._descriptors:
            raise CoordinatorSupervisorProtocolError("worker pidfd rank was already recorded")
        raw_owner: _OwnedRawFD | None = None
        descriptor: _OwnedRawFD | None = None
        try:
            raw_owner = _OwnedRawFD(os.pidfd_open(pid, 0))
            os.set_inheritable(raw_owner.fileno(), False)
            if raw_owner.fileno() < 3:
                import fcntl

                descriptor = _OwnedRawFD(fcntl.fcntl(raw_owner.fileno(), fcntl.F_DUPFD_CLOEXEC, 3))
            else:
                descriptor = _OwnedRawFD(raw_owner.take())
            self._pids[rank] = pid
            self._descriptors[rank] = descriptor
            raw_owner.close()
        except BaseException as error:
            self._pids.pop(rank, None)
            stored = self._descriptors.pop(rank, None)
            authorities: list[_OwnedRawFD] = []
            for owner in (stored, descriptor, raw_owner):
                if (
                    owner is not None
                    and not owner.closed
                    and all(owner is not recorded for recorded in authorities)
                ):
                    authorities.append(owner)
            for owner in authorities:
                try:
                    signal.pidfd_send_signal(owner.fileno(), signal.SIGKILL, None, 0)
                except ProcessLookupError:
                    break
                except BaseException as cleanup_error:
                    try:
                        error.add_note(
                            "worker pidfd observer rollback also reported "
                            f"{type(cleanup_error).__name__}"
                        )
                    except BaseException:
                        pass
                    continue
                break
            for owner in authorities:
                try:
                    owner.close()
                except BaseException as cleanup_error:
                    try:
                        error.add_note(
                            "closing worker pidfd observer authority also reported "
                            f"{type(cleanup_error).__name__}"
                        )
                    except BaseException:
                        pass
            if isinstance(error, (AttributeError, OSError)):
                raise CoordinatorSupervisorError(
                    "Linux pidfd authority is required for worker supervision"
                ) from error
            raise

    def send_exact_signal(
        self,
        rank: int,
        pid: int,
        selected_signal: signal.Signals,
        /,
    ) -> None:
        """Signal only the pidfd whose observer-bound rank and PID both match."""

        try:
            descriptor = self._descriptors[rank]
            expected_pid = self._pids[rank]
        except KeyError as error:
            raise CoordinatorSupervisorCleanupError(
                "worker has no pinned pidfd signal authority"
            ) from error
        if expected_pid != pid:
            raise CoordinatorSupervisorProtocolError(
                "worker signal PID differs from its observer-pinned PID"
            )
        if descriptor.closed:
            raise CoordinatorSupervisorCleanupError("worker pidfd signal authority is closed")
        try:
            signal.pidfd_send_signal(descriptor.fileno(), selected_signal, None, 0)
        except ProcessLookupError:
            raise
        except (AttributeError, OSError) as error:
            raise CoordinatorSupervisorCleanupError(
                "could not signal worker through its observer-pinned pidfd"
            ) from error

    def deliberate_sigkill(self, rank: int, processes: WorkerProcessSet) -> None:
        try:
            descriptor = self._descriptors[rank]
            expected_pid = self._pids[rank]
        except KeyError as error:
            raise CoordinatorSupervisorProtocolError("target worker has no pinned pidfd") from error
        status = processes.status(rank)
        poller = select.poll()
        poller.register(
            descriptor.fileno(),
            select.POLLIN | select.POLLERR | select.POLLHUP,
        )
        if (
            status.pid != expected_pid
            or status.running is not True
            or status.returncode is not None
            or poller.poll(0)
        ):
            raise CoordinatorSupervisorProtocolError(
                "target worker was not the live pinned direct child at SIGKILL"
            )
        try:
            self.send_exact_signal(rank, expected_pid, signal.SIGKILL)
        except (CoordinatorSupervisorCleanupError, ProcessLookupError) as error:
            raise CoordinatorSupervisorProtocolError(
                "could not SIGKILL the pidfd-pinned worker"
            ) from error

    def require_executable(
        self,
        rank: int,
        processes: WorkerProcessSet,
        authority: _ExecutableAuthority,
    ) -> None:
        try:
            descriptor = self._descriptors[rank]
            expected_pid = self._pids[rank]
        except KeyError as error:
            raise CoordinatorSupervisorProtocolError(
                "worker executable verification lacks pidfd authority"
            ) from error
        status = processes.status(rank)
        poller = select.poll()
        poller.register(
            descriptor.fileno(),
            select.POLLIN | select.POLLERR | select.POLLHUP,
        )
        if status.pid != expected_pid or not status.running or poller.poll(0):
            raise CoordinatorSupervisorProtocolError(
                "worker exited before executable identity verification"
            )
        authority.require_process_executable(expected_pid)
        status = processes.status(rank)
        if status.pid != expected_pid or not status.running or poller.poll(0):
            raise CoordinatorSupervisorProtocolError(
                "worker exited during executable identity verification"
            )

    def send_cleanup_signal(
        self,
        rank: int,
        selected_signal: signal.Signals,
        processes: WorkerProcessSet,
    ) -> None:
        status = processes.status(rank)
        if not status.running:
            return
        try:
            self.send_exact_signal(rank, status.pid, selected_signal)
        except ProcessLookupError:
            processes.status(rank)

    def close(self, log: _CleanupLog) -> None:
        for rank, descriptor in sorted(self._descriptors.items()):
            try:
                descriptor.close()
            except BaseException as error:
                log.record(f"closing worker rank {rank} pidfd", error)


class _FaultScript:
    """Validate and release only the exact prerequisite fault-event prefix."""

    __slots__ = (
        "_config",
        "_coordinator_pid",
        "_index",
        "_packets",
        "_prior_step",
        "_roster",
        "_target",
        "events",
    )

    def __init__(
        self,
        target: CoordinatorSIGKILLTarget,
        *,
        config: CoordinatorProcessConfig,
        coordinator_pid: int,
        prior_step: int,
        roster: RosterLifecyclePayload,
    ) -> None:
        target.__post_init__()
        if target.worker_rank is not None and target.worker_rank >= config.world_size:
            raise CoordinatorSupervisorValidationError(
                "SIGKILL worker rank is outside configured world_size"
            )
        if (
            target.barrier is StepFaultBarrier.COORDINATOR_AFTER_COMMIT_ACKS
            and config.world_size < 2
        ):
            raise CoordinatorSupervisorValidationError(
                "coordinator commit-ACK SIGKILL requires world_size at least two"
            )
        self._target = target
        self._config = config
        self._coordinator_pid = coordinator_pid
        self._prior_step = prior_step
        self._roster = roster
        self._index = 0
        self._packets: list[bytes] = []
        self.events: list[StepFaultEvent] = []

    @property
    def packets(self) -> tuple[bytes, ...]:
        return tuple(self._packets)

    @property
    def acknowledged_events(self) -> int:
        return max(0, len(self.events) - (1 if self.complete else 0))

    @property
    def complete(self) -> bool:
        return self._index == len(self._barriers())

    @property
    def target_pid(self) -> int:
        if self._target.worker_rank is None:
            return self._coordinator_pid
        return self._roster.workers[self._target.worker_rank].pid

    def _barriers(self) -> tuple[StepFaultBarrier, ...]:
        barrier = self._target.barrier
        if barrier is StepFaultBarrier.WORKER_AFTER_LOCAL_COMMIT_BEFORE_ACK:
            return (
                StepFaultBarrier.WORKER_BEFORE_LOCAL_COMMIT,
                StepFaultBarrier.WORKER_AFTER_LOCAL_COMMIT_BEFORE_ACK,
            )
        if barrier is StepFaultBarrier.COORDINATOR_AFTER_COMMIT_ACKS:
            return (
                StepFaultBarrier.COORDINATOR_AFTER_ALL_GRADIENT_READY,
                StepFaultBarrier.COORDINATOR_AFTER_COMMIT_ACKS,
            )
        return (barrier,)

    def _expected(
        self,
        barrier: StepFaultBarrier,
        *,
        candidate_root: str | None,
    ) -> StepFaultEvent:
        is_worker = barrier in _WORKER_FAULT_BARRIERS
        rank = self._target.worker_rank if is_worker else None
        if is_worker:
            if rank is None:  # pragma: no cover - target validation guarantees this
                raise CoordinatorSupervisorProtocolError("worker fault rank is unavailable")
            pid = self._roster.workers[rank].pid
        else:
            pid = self._coordinator_pid
        if barrier is StepFaultBarrier.COORDINATOR_AFTER_ALL_GRADIENT_READY:
            target_root = None
        else:
            target_root = _digest(candidate_root, name="candidate logical root")
        committed_step = (
            self._prior_step + 1
            if barrier is StepFaultBarrier.WORKER_AFTER_LOCAL_COMMIT_BEFORE_ACK
            else self._prior_step
        )
        acknowledged = (0,) if barrier is StepFaultBarrier.COORDINATOR_AFTER_COMMIT_ACKS else ()
        return StepFaultEvent(
            barrier=barrier,
            run_id=self._config.run_id,
            session_id=self._config.session_id,
            membership_epoch=self._config.membership_epoch,
            world_size=self._config.world_size,
            role=StepFaultRole.WORKER if is_worker else StepFaultRole.COORDINATOR,
            rank=rank,
            pid=pid,
            prior_step=self._prior_step,
            target_step=self._prior_step + 1,
            committed_step=committed_step,
            target_state_root=target_root,
            acknowledged_ranks=acknowledged,
            occurrence=0,
        )

    def accept(
        self,
        packet: bytes,
        event: StepFaultEvent,
        *,
        candidate_root: str | None,
    ) -> bool:
        barriers = self._barriers()
        if self._index >= len(barriers):
            raise CoordinatorSupervisorProtocolError("step fault script is already complete")
        expected = self._expected(barriers[self._index], candidate_root=candidate_root)
        if event != expected or encode_step_fault_event(event) != packet:
            raise CoordinatorSupervisorProtocolError(
                "step fault event differs from its exact expected trajectory"
            )
        self._packets.append(packet)
        self.events.append(event)
        self._index += 1
        return self.complete


@dataclass(slots=True)
class _SessionResources:
    config: CoordinatorProcessConfig
    pins: _InputPins
    processes: WorkerProcessSet
    worker_pidfds: _WorkerPidfds
    child: _DirectCoordinatorChild | None = None
    reader: CoordinatorPipeReader | None = None
    writer: CoordinatorPipeWriter | None = None
    fault_control: _ParentFaultControl | None = None
    _cleanup_evidence: CoordinatorSupervisorCleanupEvidence | None = field(
        default=None,
        init=False,
        repr=False,
    )
    _cleanup_errors: tuple[str, ...] = field(default=(), init=False, repr=False)
    _cleanup_errors_truncated: bool = field(default=False, init=False, repr=False)
    _runtime_empty: bool | None = field(default=None, init=False, repr=False)
    _deferred_cleanup_started: bool = field(default=False, init=False, repr=False)
    _deferred_cleanup_thread: threading.Thread | None = field(
        default=None,
        init=False,
        repr=False,
    )

    def cleanup(self, *, deadline: float) -> CoordinatorSupervisorCleanupEvidence:
        cached = self._cleanup_evidence
        if cached is not None:
            return cached
        log = _CleanupLog()
        log.extend(self._cleanup_errors, truncated=self._cleanup_errors_truncated)
        writer = self.writer
        if writer is not None:
            try:
                writer.close()
            except BaseException as error:
                log.record("closing coordinator input", error)

        child = self.child
        launched_ranks: tuple[int, ...]
        try:
            launched_ranks = tuple(status.rank for status in self.processes.statuses)
        except BaseException as error:
            log.record("collecting launched worker ranks", error)
            launched_ranks = ()
        if child is not None and child.running():
            try:
                child.send_cleanup_signal(signal.SIGTERM)
            except BaseException as error:
                log.record("terminating coordinator", error)
            grace_deadline = min(
                deadline,
                time.monotonic() + min(1.0, MAX_TERMINATE_GRACE_SECONDS),
            )
            for rank in launched_ranks:
                try:
                    self.worker_pidfds.send_cleanup_signal(
                        rank,
                        signal.SIGTERM,
                        self.processes,
                    )
                except BaseException as error:
                    log.record(f"terminating worker rank {rank}", error)
            try:
                child.wait_until(grace_deadline)
            except BaseException as wait_error:
                if not isinstance(wait_error, TimeoutError):
                    log.record("waiting for coordinator termination", wait_error)
                try:
                    child.send_cleanup_signal(signal.SIGKILL)
                except BaseException as error:
                    log.record("killing coordinator", error)
            for rank in launched_ranks:
                try:
                    remaining = grace_deadline - time.monotonic()
                    if remaining <= 0.0:
                        raise CoordinatorSupervisorTimeoutError("worker cleanup grace expired")
                    self.processes.wait(rank, timeout_seconds=remaining)
                except BaseException as wait_error:
                    if not isinstance(wait_error, TimeoutError):
                        log.record(f"waiting for worker rank {rank} termination", wait_error)
                    try:
                        self.worker_pidfds.send_cleanup_signal(
                            rank,
                            signal.SIGKILL,
                            self.processes,
                        )
                    except BaseException as error:
                        log.record(f"killing worker rank {rank}", error)
        else:
            # The coordinator may already have failed while workers remain live.
            for rank in launched_ranks:
                try:
                    self.worker_pidfds.send_cleanup_signal(
                        rank,
                        signal.SIGTERM,
                        self.processes,
                    )
                except BaseException as error:
                    log.record(f"terminating worker rank {rank}", error)
            grace_deadline = min(
                deadline,
                time.monotonic() + min(1.0, MAX_TERMINATE_GRACE_SECONDS),
            )
            for rank in launched_ranks:
                try:
                    remaining = grace_deadline - time.monotonic()
                    if remaining <= 0.0:
                        raise CoordinatorSupervisorTimeoutError("worker cleanup grace expired")
                    self.processes.wait(rank, timeout_seconds=remaining)
                except BaseException as wait_error:
                    if not isinstance(wait_error, TimeoutError):
                        log.record(f"waiting for worker rank {rank} termination", wait_error)
                    try:
                        self.worker_pidfds.send_cleanup_signal(
                            rank,
                            signal.SIGKILL,
                            self.processes,
                        )
                    except BaseException as error:
                        log.record(f"killing worker rank {rank}", error)
        if child is not None and child.process.returncode is None:
            try:
                child.wait_until(deadline)
            except BaseException as error:
                log.record("reaping coordinator", error)

        for rank in launched_ranks:
            try:
                status = self.processes.status(rank)
                if status.running:
                    self.processes.wait(
                        rank,
                        timeout_seconds=_remaining(
                            deadline,
                            operation=f"reaping worker rank {rank} during cleanup",
                        ),
                    )
            except BaseException as error:
                log.record(f"reaping worker rank {rank}", error)

        worker_statuses_collected = False
        try:
            worker_statuses = self.processes.close()
            worker_statuses_collected = True
        except BaseException as error:
            log.record("closing worker process set", error)
            try:
                worker_statuses = self.processes.statuses
                worker_statuses_collected = True
            except BaseException as status_error:
                log.record("collecting worker statuses", status_error)
                worker_statuses = ()

        reader = self.reader
        if reader is not None:
            try:
                reader.close()
            except BaseException as error:
                log.record("closing coordinator output", error)
        control = self.fault_control
        if control is not None:
            try:
                control.close()
            except BaseException as error:
                log.record("closing fault control", error)

        coordinator_status: CoordinatorChildStatus | None = None
        if child is not None:
            try:
                coordinator_status = child.status()
            except BaseException as error:
                log.record("collecting coordinator status", error)

        try:
            process_set_closed = self.processes.closed
        except BaseException as error:
            log.record("checking worker process-set closure", error)
            process_set_closed = False
        try:
            owned_worker_identities = self.processes.owned_identities
            observed_worker_identities = self.processes.observed_identities
            process_set_all_reaped = self.processes.all_reaped
        except BaseException as error:
            log.record("collecting worker process ownership", error)
            owned_worker_identities = ()
            observed_worker_identities = ()
            process_set_all_reaped = False
            worker_statuses_collected = False
        status_identities = tuple((status.rank, status.pid) for status in worker_statuses)
        worker_ownership_accounted = worker_statuses_collected and tuple(
            sorted(status_identities)
        ) == tuple(sorted(owned_worker_identities))
        try:
            pidfd_identities = self.worker_pidfds.identities
        except BaseException as error:
            log.record("collecting worker pidfd authority", error)
            pidfd_identities = ()
            pidfd_authorities_accounted = False
        else:
            pidfd_authorities_accounted = tuple(sorted(observed_worker_identities)) == tuple(
                sorted(pidfd_identities)
            ) and all(
                identity in owned_worker_identities for identity in observed_worker_identities
            )
        if not worker_ownership_accounted:
            log.record(
                "cross-checking worker process ownership",
                CoordinatorSupervisorCleanupError(
                    "worker statuses do not account for every owned direct child"
                ),
            )
        if not pidfd_authorities_accounted:
            log.record(
                "cross-checking worker pidfd authority",
                CoordinatorSupervisorCleanupError(
                    "worker pidfd authority is absent from direct-child ownership"
                ),
            )
        workers_reaped = (
            process_set_closed
            and process_set_all_reaped
            and worker_ownership_accounted
            and pidfd_authorities_accounted
            and all(
                status.running is False and status.returncode is not None
                for status in worker_statuses
            )
        )
        coordinator_reaped = coordinator_status is not None and coordinator_status.reaped
        all_reaped = coordinator_reaped and workers_reaped

        if workers_reaped:
            self.worker_pidfds.close(log)
        if child is not None and coordinator_reaped:
            try:
                child.close_pidfd()
            except BaseException as error:
                log.record("closing coordinator pidfd", error)

        runtime_empty = False
        if all_reaped:
            if self._runtime_empty is True:
                runtime_empty = True
            else:
                try:
                    runtime_empty = not self.pins.runtime.names()
                    if runtime_empty:
                        self._runtime_empty = True
                except BaseException as error:
                    log.record("inspecting runtime cleanup", error)

        input_closed = writer is None or writer.closed
        output_closed = reader is None or reader.closed
        fault_closed = control is None or control.closed
        coordinator_pidfd_closed = child is None or child.pidfd_closed
        worker_pidfds_closed = self.worker_pidfds.closed
        if all_reaped and runtime_empty:
            self.pins.close(log)
        evidence = CoordinatorSupervisorCleanupEvidence(
            coordinator=coordinator_status,
            workers=worker_statuses,
            coordinator_input_closed=input_closed,
            coordinator_output_closed=output_closed,
            fault_control_closed=fault_closed,
            coordinator_pidfd_closed=coordinator_pidfd_closed,
            worker_pidfds_closed=worker_pidfds_closed,
            process_set_closed=process_set_closed,
            all_reaped=all_reaped,
            runtime_empty=runtime_empty,
            cleanup_errors=tuple(log.errors),
            cleanup_errors_truncated=log.truncated,
        )
        self._cleanup_errors = evidence.cleanup_errors
        self._cleanup_errors_truncated = evidence.cleanup_errors_truncated
        if log.interruption is not None:
            raise log.interruption
        if evidence.complete:
            self._cleanup_evidence = evidence
        return evidence


_DEFERRED_SESSION_LOCK = threading.Lock()
_DEFERRED_SESSION_OWNERS: dict[int, _SessionResources] = {}


def _session_containment_complete(
    resources: _SessionResources,
    evidence: CoordinatorSupervisorCleanupEvidence,
) -> bool:
    """Ignore historical diagnostics only after every owned capability is terminal."""

    coordinator = evidence.coordinator
    try:
        pins_closed = resources.pins.closed
    except BaseException:
        pins_closed = False
    return (
        coordinator is not None
        and coordinator.reaped
        and coordinator.stderr_complete
        and evidence.coordinator_input_closed
        and evidence.coordinator_output_closed
        and evidence.fault_control_closed
        and evidence.coordinator_pidfd_closed
        and evidence.worker_pidfds_closed
        and evidence.process_set_closed
        and evidence.all_reaped
        and evidence.runtime_empty
        and pins_closed
    )


def _run_deferred_session_cleanup(key: int, resources: _SessionResources) -> None:
    contained = False
    while not contained:
        try:
            evidence = resources.cleanup(deadline=_cleanup_deadline())
        except BaseException:
            threading.Event().wait(0.05)
            continue
        contained = _session_containment_complete(resources, evidence)
        if not contained:
            threading.Event().wait(0.05)
    with _DEFERRED_SESSION_LOCK:
        if _DEFERRED_SESSION_OWNERS.get(key) is resources:
            del _DEFERRED_SESSION_OWNERS[key]


def _start_deferred_session_cleanup(
    resources: _SessionResources,
    evidence: CoordinatorSupervisorCleanupEvidence,
) -> None:
    """Transfer an incomplete session to one registry-backed daemon owner."""

    if type(resources) is not _SessionResources or _session_containment_complete(
        resources,
        evidence,
    ):
        return
    key = id(resources)
    with _DEFERRED_SESSION_LOCK:
        if resources._deferred_cleanup_started:
            return
        resources._deferred_cleanup_started = True
        _DEFERRED_SESSION_OWNERS[key] = resources
        thread = threading.Thread(
            target=_run_deferred_session_cleanup,
            args=(key, resources),
            name=f"shardlift-deferred-session-cleanup-{key}",
            daemon=True,
        )
        resources._deferred_cleanup_thread = thread
    # The registry is deliberately populated before start. A start failure
    # therefore leaks authority safely instead of destroying live pidfds/pins.
    thread.start()


class _CertaintyLatch:
    """Monotonic parent-only commit certainty state."""

    __slots__ = ("_committed", "_go_started")

    def __init__(self) -> None:
        self._go_started = False
        self._committed = False

    @property
    def classification(self) -> CoordinatorCommitClassification:
        if self._committed:
            return CoordinatorCommitClassification.POSTCOMMIT
        if self._go_started:
            return CoordinatorCommitClassification.UNCERTAIN
        return CoordinatorCommitClassification.PRECOMMIT

    def begin_go_send(self) -> None:
        if self._go_started or self._committed:
            raise CoordinatorSupervisorProtocolError(
                "COMMIT_GO certainty boundary was entered more than once"
            )
        # This assignment must remain the final operation before send_lifecycle.
        self._go_started = True

    def accept_committed(self) -> None:
        if not self._go_started or self._committed:
            raise CoordinatorSupervisorProtocolError(
                "COMMITTED certainty boundary occurred out of order"
            )
        self._committed = True


def _frame(
    kind: CoordinatorLifecycleKind,
    payload: CoordinatorLifecyclePayload,
) -> CoordinatorLifecycleFrame:
    return CoordinatorLifecycleFrame(
        kind=kind,
        sequence=lifecycle_kind_sequence(kind),
        payload=payload,
    )


def _validate_entrypoint(
    config: CoordinatorProcessConfig,
    *,
    target: CoordinatorSIGKILLTarget | None,
    executable: str,
    supervisor_timeout_seconds: float | int | None,
) -> tuple[_ParentIdentity, float, _ExecutableAuthority]:
    if type(config) is not CoordinatorProcessConfig:
        raise CoordinatorSupervisorValidationError(
            "config must be an exact CoordinatorProcessConfig"
        )
    try:
        CoordinatorProcessConfig.__post_init__(config)
    except (TypeError, ValueError) as error:
        raise CoordinatorSupervisorValidationError(
            "coordinator config failed closed validation"
        ) from error
    if target is not None:
        if type(target) is not CoordinatorSIGKILLTarget:
            raise CoordinatorSupervisorValidationError(
                "target must be an exact CoordinatorSIGKILLTarget"
            )
        target.__post_init__()
        if target.worker_rank is not None and target.worker_rank >= config.world_size:
            raise CoordinatorSupervisorValidationError(
                "SIGKILL worker rank is outside configured world_size"
            )
        if (
            target.barrier is StepFaultBarrier.COORDINATOR_AFTER_COMMIT_ACKS
            and config.world_size < 2
        ):
            raise CoordinatorSupervisorValidationError(
                "coordinator commit-ACK SIGKILL requires world_size at least two"
            )
    executable_authority = _ExecutableAuthority.capture(executable)
    timeout = _timeout(
        config.timeout_seconds if supervisor_timeout_seconds is None else supervisor_timeout_seconds
    )
    pidfd_owner: _OwnedRawFD | None = None
    try:
        pidfd_owner = _OwnedRawFD(os.pidfd_open(os.getpid(), 0))
        os.set_inheritable(pidfd_owner.fileno(), False)
    except BaseException as primary:
        cleanup_log = _CleanupLog()
        if pidfd_owner is not None:
            try:
                pidfd_owner.close()
            except BaseException as error:
                cleanup_log.record("closing validation pidfd", error)
        if not isinstance(primary, Exception):
            raise
        if cleanup_log.interruption is not None:
            raise cleanup_log.interruption from None
        for detail in cleanup_log.errors:
            try:
                primary.add_note(detail)
            except BaseException:
                break
        if isinstance(primary, (AttributeError, OSError)):
            raise CoordinatorSupervisorValidationError(
                "Linux pidfd authority is unavailable before launch"
            ) from primary
        raise
    else:
        try:
            pidfd_owner.close()
        except BaseException as error:
            if not isinstance(error, Exception):
                raise
            raise CoordinatorSupervisorValidationError(
                "Linux pidfd authority could not be released before launch"
            ) from error
    return _current_parent_identity(config), timeout, executable_authority


def _launch_session(
    config: CoordinatorProcessConfig,
    *,
    pins: _InputPins,
    target: CoordinatorSIGKILLTarget | None,
    executable: _ExecutableAuthority,
    io_timeout: float,
) -> _SessionResources:
    worker_stderr_limit = _worker_process_contract()[3]
    worker_pidfds = _WorkerPidfds()
    processes = WorkerProcessSet(
        stderr_limit_bytes=worker_stderr_limit,
        terminate_grace_seconds=min(1.0, MAX_TERMINATE_GRACE_SECONDS),
        spawn_observer=worker_pidfds.add,
        signal_sender=worker_pidfds.send_exact_signal,
    )
    resources = _SessionResources(
        config=config,
        pins=pins,
        processes=processes,
        worker_pidfds=worker_pidfds,
    )
    parent_to_child_read: _OwnedRawFD | None = None
    parent_to_child_write: _OwnedRawFD | None = None
    child_to_parent_read: _OwnedRawFD | None = None
    child_to_parent_write: _OwnedRawFD | None = None
    child_fault: _OwnedRawFD | None = None
    try:
        parent_to_child_read, parent_to_child_write = _new_pipe()
        child_to_parent_read, child_to_parent_write = _new_pipe()
        step_fault_fd: int | None = None
        if target is not None and target.barrier in _COORDINATOR_FAULT_BARRIERS:
            resources.fault_control, child_fault = _new_fault_control_pair()
            step_fault_fd = child_fault.fileno()
        executable.require_path_identity()
        resources.child = _DirectCoordinatorChild.launch(
            config,
            child_input_fd=parent_to_child_read.fileno(),
            child_output_fd=child_to_parent_write.fileno(),
            step_fault_fd=step_fault_fd,
            executable=executable.path,
        )
        resources.child.require_executable(executable)
        # Parent ownership is narrowed immediately after fork/exec succeeds.
        parent_to_child_read.close()
        child_to_parent_write.close()
        if child_fault is not None:
            child_fault.close()
        resources.writer = CoordinatorPipeWriter.adopt(
            parent_to_child_write.take(),
            timeout_seconds=io_timeout,
        )
        resources.reader = CoordinatorPipeReader.adopt(
            child_to_parent_read.take(),
            timeout_seconds=io_timeout,
        )
        return resources
    except BaseException as launch_error:
        launch_cleanup_log = _CleanupLog()
        for descriptor in (
            child_fault,
            parent_to_child_read,
            parent_to_child_write,
            child_to_parent_read,
            child_to_parent_write,
        ):
            if descriptor is not None:
                try:
                    descriptor.close()
                except BaseException as cleanup_error:
                    launch_cleanup_log.record("closing failed-launch descriptor", cleanup_error)
        if isinstance(launch_error, _UnpinnedCoordinatorChildError):
            drain: _BoundedStderrDrain | None = None
            try:
                drain = _BoundedStderrDrain(
                    launch_error.stderr,
                    limit=_coordinator_process_contract()[3],
                    name=f"shardlift-unpinned-coordinator-stderr-pid-{launch_error.process.pid}",
                )
                launch_error.process.wait(timeout=min(config.timeout_seconds, io_timeout) + 1.0)
                drain.join_until(time.monotonic() + 1.0)
            except BaseException as cleanup_error:
                if not isinstance(cleanup_error, TimeoutError):
                    launch_cleanup_log.record(
                        "reaping unpinned coordinator after launch failure",
                        cleanup_error,
                    )
                try:
                    _start_deferred_coordinator_reaper(
                        launch_error.process,
                        None,
                        drain,
                        launch_error.stderr,
                    )
                except BaseException as reaper_error:
                    launch_cleanup_log.record(
                        "starting unpinned coordinator reaper",
                        reaper_error,
                    )
        cleanup_outcome = _cleanup_noexcept(resources)
        if resources.child is None:
            pins.close(launch_cleanup_log)
        else:
            try:
                _start_deferred_session_cleanup(resources, cleanup_outcome.evidence)
            except BaseException as cleanup_error:
                launch_cleanup_log.record(
                    "starting deferred failed-session cleanup",
                    cleanup_error,
                )
        if not isinstance(launch_error, Exception):
            raise
        if cleanup_outcome.interruption is not None:
            raise cleanup_outcome.interruption from None
        if launch_cleanup_log.interruption is not None:
            raise launch_cleanup_log.interruption from None
        raise


def _trusted_ready(
    resources: _SessionResources,
    authority: _ParentAuthority,
    identity: _ParentIdentity,
    *,
    deadline: float,
) -> tuple[ReadyLifecyclePayload, CoordinatorLifecycleTranscript]:
    child = resources.child
    reader = resources.reader
    if child is None or reader is None:
        raise CoordinatorSupervisorProtocolError("coordinator session is not fully launched")
    received = _recv_lifecycle(
        reader,
        deadline=deadline,
        operation="receiving READY",
    )
    socket_leaf = f"{resources.config.session_id}.sock"
    socket_device, socket_inode = resources.pins.runtime.socket_identity(socket_leaf)
    config = resources.config
    trusted = ReadyLifecyclePayload(
        coordinator_pid=child.pid,
        coordinator_uid=identity.uid,
        coordinator_gid=identity.gid,
        run_id=config.run_id,
        session_id=config.session_id,
        membership_epoch=config.membership_epoch,
        world_size=config.world_size,
        socket_path=os.fspath(config.runtime_directory / socket_leaf),
        socket_device=socket_device,
        socket_inode=socket_inode,
        model_schema_sha256=authority.registry.model_schema_sha256,
        prior_global_step=authority.prior_global_step,
        prior_cursor_epoch=authority.prior_cursor.epoch,
        prior_cursor_batch=authority.prior_cursor.batch,
        prior_logical_state_sha256=authority.prior_logical_root,
        restore_required=config.recovery is not None,
    )
    transcript = CoordinatorLifecycleTranscript(trusted)
    transcript.accept(received)
    return trusted, transcript


def _launch_workers(
    resources: _SessionResources,
    trusted_ready: ReadyLifecyclePayload,
    *,
    target: CoordinatorSIGKILLTarget | None,
    executable: _ExecutableAuthority,
) -> RosterLifecyclePayload:
    config = resources.config
    command = ProductionWorkerCommand(
        cache_directory=config.cache_directory,
        subset_count=config.subset_count,
        run_seed=config.run_seed,
        executable=executable.path,
    )
    worker_control: _ParentFaultControl | None = None
    child_fault: _OwnedRawFD | None = None
    if target is not None and target.barrier in _WORKER_FAULT_BARRIERS:
        worker_control, child_fault = _new_fault_control_pair()
        resources.fault_control = worker_control
    entries: list[WorkerRosterEntry] = []
    try:
        for rank in range(config.world_size):
            executable.require_path_identity()
            session = WorkerSessionConfig(
                socket_path=trusted_ready.socket_path,
                coordinator_pid=trusted_ready.coordinator_pid,
                coordinator_uid=trusted_ready.coordinator_uid,
                coordinator_gid=trusted_ready.coordinator_gid,
                run_id=config.run_id,
                session_id=config.session_id,
                membership_epoch=config.membership_epoch,
                rank=rank,
                world_size=config.world_size,
                model_seed=config.model_seed,
                max_steps=1,
                timeout_seconds=config.timeout_seconds,
                restore_required=trusted_ready.restore_required,
            )
            is_target = target is not None and target.worker_rank == rank
            if is_target:
                if child_fault is None:
                    raise CoordinatorSupervisorProtocolError(
                        "target worker fault descriptor is unavailable"
                    )
                argv = command.fault_argv(session, control_fd=child_fault.fileno())
                status = resources.processes.launch(
                    rank,
                    argv,
                    pass_fds=(child_fault.fileno(),),
                )
                child_fault.close()
            else:
                status = resources.processes.launch(rank, command(session))
            resources.worker_pidfds.require_executable(
                rank,
                resources.processes,
                executable,
            )
            entries.append(
                WorkerRosterEntry(
                    rank=rank,
                    pid=status.pid,
                    uid=trusted_ready.coordinator_uid,
                    gid=trusted_ready.coordinator_gid,
                )
            )
    finally:
        if child_fault is not None:
            child_fault.close()
    workers = tuple(entries)
    roster_sha256 = coordinator_roster_sha256(
        run_id=config.run_id,
        session_id=config.session_id,
        membership_epoch=config.membership_epoch,
        world_size=config.world_size,
        workers=workers,
    )
    return RosterLifecyclePayload(
        run_id=config.run_id,
        session_id=config.session_id,
        membership_epoch=config.membership_epoch,
        world_size=config.world_size,
        roster_sha256=roster_sha256,
        workers=workers,
    )


def _send_roster_and_accept_workers(
    resources: _SessionResources,
    transcript: CoordinatorLifecycleTranscript,
    trusted_ready: ReadyLifecyclePayload,
    roster: RosterLifecyclePayload,
    *,
    deadline: float,
) -> tuple[ChannelEvidenceContext, str]:
    reader = resources.reader
    writer = resources.writer
    if reader is None or writer is None:
        raise CoordinatorSupervisorProtocolError("coordinator pipes are unavailable")
    socket_identity = resources.pins.runtime.socket_identity(f"{resources.config.session_id}.sock")
    if socket_identity != (trusted_ready.socket_device, trusted_ready.socket_inode):
        raise CoordinatorSupervisorProtocolError(
            "coordinator socket identity changed before roster authorization"
        )
    context = ChannelEvidenceContext(ready=trusted_ready, roster=roster)
    expected_accepted = expected_accepted_worker_evidence_sha256(context)
    roster_frame = _frame(CoordinatorLifecycleKind.ROSTER, roster)
    transcript.accept(roster_frame)
    _send_lifecycle(
        writer,
        roster_frame,
        deadline=deadline,
        operation="sending ROSTER",
    )
    accepted_frame = _recv_lifecycle(
        reader,
        deadline=deadline,
        operation="receiving WORKERS_ACCEPTED",
    )
    if accepted_frame.kind is not CoordinatorLifecycleKind.WORKERS_ACCEPTED:
        raise CoordinatorSupervisorProtocolError(
            "coordinator did not send WORKERS_ACCEPTED after ROSTER"
        )
    accepted = cast(WorkersAcceptedLifecyclePayload, accepted_frame.payload)
    if not hmac.compare_digest(accepted.accepted_evidence_sha256, expected_accepted):
        raise CoordinatorSupervisorProtocolError(
            "WORKERS_ACCEPTED differs from parent-derived worker authority"
        )
    transcript.accept(accepted_frame)
    return context, expected_accepted


def _candidate_expectations(
    resources: _SessionResources,
    authority: _ParentAuthority,
) -> PreparedCandidateExpectations:
    child = resources.child
    if child is None:
        raise CoordinatorSupervisorProtocolError("coordinator child is unavailable")
    config = resources.config
    return PreparedCandidateExpectations(
        coordinator_pid=child.pid,
        run_id=config.run_id,
        session_id=config.session_id,
        membership_epoch=config.membership_epoch,
        world_size=config.world_size,
        config_sha256=config.config_sha256,
        dataset_sha256=config.dataset_sha256,
        prior_global_step=authority.prior_global_step,
        prior_cursor=authority.prior_cursor,
        prior_logical_root=authority.prior_logical_root,
        ledger=authority.ledger,
        registry=authority.registry,
        hyperparameters=authority.workload.adamw,
    )


def _receive_candidate(
    resources: _SessionResources,
    transcript: CoordinatorLifecycleTranscript,
    authority: _ParentAuthority,
    *,
    deadline: float,
) -> tuple[bytes, PreparedStepCandidate, str]:
    reader = resources.reader
    if reader is None:
        raise CoordinatorSupervisorProtocolError("coordinator output is unavailable")
    prepared_frame = _recv_lifecycle(
        reader,
        deadline=deadline,
        operation="receiving PREPARED_RESULT",
    )
    if prepared_frame.kind is not CoordinatorLifecycleKind.PREPARED_RESULT:
        raise CoordinatorSupervisorProtocolError(
            "coordinator did not send PREPARED_RESULT after worker acceptance"
        )
    transcript.accept(prepared_frame)
    prepared = cast(PreparedResultLifecyclePayload, prepared_frame.payload)
    wire = _recv_blob(
        reader,
        prepared.candidate_bytes,
        max_bytes=MAX_PREPARED_CANDIDATE_BYTES,
        deadline=deadline,
        operation="retaining the prepared candidate",
    )
    expectations = _candidate_expectations(resources, authority)
    candidate = transcript.retain_candidate(wire, expectations)
    # Decode twice through the standalone codec so the transcript is not the sole
    # semantic validation path.
    independently_decoded = decode_prepared_candidate(wire, expectations)
    if independently_decoded != candidate:
        raise CoordinatorSupervisorProtocolError(
            "independent candidate decoders produced different values"
        )
    digest = prepared_candidate_sha256(wire)
    if not hmac.compare_digest(digest, prepared.candidate_sha256):
        raise CoordinatorSupervisorProtocolError(
            "retained candidate digest differs from PREPARED_RESULT"
        )
    return wire, candidate, digest


def _accept_fault_event(
    resources: _SessionResources,
    script: _FaultScript,
    *,
    candidate_root: str | None,
    deadline: float,
) -> bool:
    control = resources.fault_control
    if control is None:
        raise CoordinatorSupervisorProtocolError("fault control is unavailable")
    packet, event = control.recv_event(deadline=deadline)
    return script.accept(packet, event, candidate_root=candidate_root)


def _send_commit_go(
    resources: _SessionResources,
    transcript: CoordinatorLifecycleTranscript,
    latch: _CertaintyLatch,
    *,
    candidate_sha256: str,
    deadline: float,
) -> None:
    writer = resources.writer
    if writer is None:
        raise CoordinatorSupervisorProtocolError("coordinator input is unavailable")
    config = resources.config
    frame = _frame(
        CoordinatorLifecycleKind.COMMIT_GO,
        CommitGoLifecyclePayload(
            run_id=config.run_id,
            session_id=config.session_id,
            membership_epoch=config.membership_epoch,
            world_size=config.world_size,
            candidate_sha256=candidate_sha256,
        ),
    )
    transcript.accept(frame)
    operation_timeout = min(
        writer.timeout_seconds,
        _remaining(deadline, operation="sending COMMIT_GO"),
    )
    latch.begin_go_send()
    writer.send_lifecycle(frame, timeout_seconds=operation_timeout)
    writer.close()


def _require_lifecycle_eof(resources: _SessionResources, *, deadline: float) -> None:
    reader = resources.reader
    if reader is None:
        raise CoordinatorSupervisorProtocolError("coordinator output is unavailable")
    try:
        unexpected = _recv_lifecycle(
            reader,
            deadline=deadline,
            operation="proving coordinator lifecycle EOF",
        )
    except CoordinatorIOEOFError:
        return
    except CoordinatorIOError as error:
        raise CoordinatorSupervisorProtocolError(
            "coordinator lifecycle did not end at an exact frame boundary"
        ) from error
    raise CoordinatorSupervisorProtocolError(
        f"coordinator emitted unexpected {unexpected.kind.name} after its terminal boundary"
    )


def _wait_all_naturally(resources: _SessionResources, *, deadline: float) -> None:
    child = resources.child
    if child is None:
        raise CoordinatorSupervisorProtocolError("coordinator child is unavailable")
    child.wait_until(deadline)
    for rank in range(resources.config.world_size):
        resources.processes.wait(
            rank,
            timeout_seconds=min(
                resources.config.timeout_seconds,
                MAX_TERMINATE_GRACE_SECONDS,
                _remaining(deadline, operation=f"reaping worker rank {rank}"),
            ),
        )


def _cleanup_deadline() -> float:
    return time.monotonic() + 4.0


def _failed_cleanup_evidence(error: BaseException) -> CoordinatorSupervisorCleanupEvidence:
    """Return a bounded immutable no-proof record without inspecting resources."""

    return CoordinatorSupervisorCleanupEvidence(
        coordinator=None,
        workers=(),
        coordinator_input_closed=False,
        coordinator_output_closed=False,
        fault_control_closed=False,
        coordinator_pidfd_closed=False,
        worker_pidfds_closed=False,
        process_set_closed=False,
        all_reaped=False,
        runtime_empty=False,
        cleanup_errors=(_error_text("supervisor cleanup failed", error),),
        cleanup_errors_truncated=False,
    )


@dataclass(frozen=True, slots=True)
class _CleanupOutcome:
    evidence: CoordinatorSupervisorCleanupEvidence
    interruption: BaseException | None


def _cleanup_noexcept(resources: _SessionResources) -> _CleanupOutcome:
    """Attempt cleanup twice, retaining any non-Exception interruption for the caller."""

    log = _CleanupLog()
    latest: CoordinatorSupervisorCleanupEvidence | None = None
    first_failure: BaseException | None = None
    interruption: BaseException | None = None
    for attempt in (1, 2):
        try:
            evidence = resources.cleanup(deadline=_cleanup_deadline())
            if type(evidence) is not CoordinatorSupervisorCleanupEvidence:
                raise CoordinatorSupervisorCleanupError(
                    "resource cleanup returned an inexact evidence type"
                )
        except BaseException as error:
            if first_failure is None:
                first_failure = error
            if not isinstance(error, Exception) and interruption is None:
                interruption = error
            log.record(f"supervisor cleanup attempt {attempt} failed", error)
            continue
        latest = evidence
        log.extend(
            evidence.cleanup_errors,
            truncated=evidence.cleanup_errors_truncated,
        )
        if evidence.complete and not log.errors and not log.truncated:
            return _CleanupOutcome(evidence=evidence, interruption=interruption)

    if latest is None:
        if first_failure is None:  # pragma: no cover - the two-attempt loop is closed
            first_failure = CoordinatorSupervisorCleanupError("cleanup produced no evidence")
        latest = _failed_cleanup_evidence(first_failure)
    return _CleanupOutcome(
        evidence=replace(
            latest,
            cleanup_errors=tuple(log.errors),
            cleanup_errors_truncated=log.truncated,
        ),
        interruption=interruption,
    )


def _require_success_cleanup(
    cleanup: CoordinatorSupervisorCleanupEvidence,
    *,
    expected_world_size: int,
) -> None:
    _plain_integer(
        expected_world_size,
        name="expected_world_size",
        minimum=1,
        maximum=_MAX_SIGNED_CREDENTIAL,
    )
    success = _coordinator_process_contract()[0]
    worker_success = _worker_process_contract()[0]
    coordinator = cleanup.coordinator
    if not cleanup.complete or coordinator is None:
        raise CoordinatorSupervisorCleanupError(
            "successful coordinator run lacks complete cleanup proof"
        )
    if (
        coordinator.returncode != success
        or coordinator.stderr != b""
        or coordinator.stderr_bytes_seen != 0
        or coordinator.stderr_truncated
        or coordinator.stderr_drain_error is not None
        or tuple(worker.rank for worker in cleanup.workers) != tuple(range(expected_world_size))
        or any(
            worker.returncode != worker_success
            or worker.running
            or worker.stderr != b""
            or worker.stderr_bytes_seen != 0
            or worker.stderr_truncated
            or not worker.stderr_complete
            or worker.stderr_drain_error is not None
            for worker in cleanup.workers
        )
    ):
        raise CoordinatorSupervisorProtocolError(
            "successful lifecycle has an invalid direct-child exit contract"
        )


def _require_clean_channel_evidence(evidence: CoordinatorChannelEvidence) -> None:
    """Apply the parent success policy beyond the evidence codec's bindings."""

    if type(evidence) is not CoordinatorChannelEvidence:
        raise CoordinatorSupervisorProtocolError("decoded channel evidence has an inexact type")
    snapshot = evidence.snapshot
    try:
        clean = (
            snapshot.acceptance_complete
            and snapshot.cleanup_attempted
            and snapshot.cleanup_complete
            and not snapshot.cleanup_errors
            and not snapshot.cleanup_errors_truncated
        )
    except (AttributeError, TypeError, ValueError) as error:
        raise CoordinatorSupervisorProtocolError(
            "decoded channel cleanup evidence is unusable"
        ) from error
    if not clean:
        raise CoordinatorSupervisorProtocolError(
            "successful lifecycle requires independently clean channel evidence"
        )

    try:
        world_size = evidence.context.world_size
        step_channel_bytes = evidence.step_channel_bytes
        workers = snapshot.workers
    except (AttributeError, TypeError, ValueError) as error:
        raise CoordinatorSupervisorProtocolError(
            "decoded step channel telemetry is unusable"
        ) from error
    if (
        type(world_size) is not int
        or world_size < 1
        or type(step_channel_bytes) is not tuple
        or len(step_channel_bytes) != world_size
        or type(workers) is not tuple
        or len(workers) != world_size
    ):
        raise CoordinatorSupervisorProtocolError(
            "successful lifecycle requires exact per-rank step channel telemetry"
        )

    for expected_rank, (step_bytes, worker) in enumerate(
        zip(step_channel_bytes, workers, strict=True)
    ):
        if type(step_bytes) is not StepChannelByteEvidence:
            raise CoordinatorSupervisorProtocolError(
                "successful lifecycle requires exact per-rank step channel telemetry"
            )
        try:
            step_rank = step_bytes.rank
            worker_rank = worker.rank
            step_sent = step_bytes.sent_frame_bytes
            step_received = step_bytes.received_frame_bytes
            total_sent = worker.sent_frame_bytes
            total_received = worker.received_frame_bytes
        except (AttributeError, TypeError, ValueError) as error:
            raise CoordinatorSupervisorProtocolError(
                "decoded step channel telemetry is unusable"
            ) from error
        if (
            type(step_rank) is not int
            or step_rank != expected_rank
            or type(worker_rank) is not int
            or worker_rank != expected_rank
            or type(step_sent) is not int
            or type(step_received) is not int
            or type(total_sent) is not int
            or type(total_received) is not int
            or not 0 < step_sent < total_sent
            or not 0 < step_received < total_received
        ):
            raise CoordinatorSupervisorProtocolError(
                "successful lifecycle requires positive step bytes below final channel totals"
            )


def _require_fault_cleanup(
    cleanup: CoordinatorSupervisorCleanupEvidence,
    *,
    target: CoordinatorSIGKILLTarget,
    expected_world_size: int,
) -> tuple[int, int]:
    _plain_integer(
        expected_world_size,
        name="expected_world_size",
        minimum=1,
        maximum=_MAX_SIGNED_CREDENTIAL,
    )
    if not cleanup.complete or cleanup.coordinator is None:
        raise CoordinatorSupervisorCleanupError("SIGKILL trajectory lacks complete cleanup proof")
    coordinator = cleanup.coordinator
    worker_by_rank = {worker.rank: worker for worker in cleanup.workers}
    if len(worker_by_rank) != len(cleanup.workers) or tuple(worker_by_rank) != tuple(
        range(expected_world_size)
    ):
        raise CoordinatorSupervisorProtocolError(
            "worker cleanup ranks differ from configured world_size"
        )
    if (
        coordinator.stderr_bytes_seen != len(coordinator.stderr)
        or coordinator.stderr_truncated
        or coordinator.stderr_drain_error is not None
        or any(
            worker.running
            or worker.returncode is None
            or worker.stderr_bytes_seen != len(worker.stderr)
            or worker.stderr_truncated
            or not worker.stderr_complete
            or worker.stderr_drain_error is not None
            for worker in cleanup.workers
        )
    ):
        raise CoordinatorSupervisorProtocolError(
            "SIGKILL trajectory has incomplete or truncated child stderr evidence"
        )
    coordinator_failure = _coordinator_process_contract()[1]
    worker_failure = _worker_process_contract()[1]
    if target.worker_rank is None:
        target_pid = coordinator.pid
        target_returncode = coordinator.returncode
        if (
            target_returncode != _SIGKILL_RETURN_CODE
            or coordinator.stderr != b""
            or coordinator.stderr_bytes_seen != 0
        ):
            raise CoordinatorSupervisorProtocolError(
                "target coordinator exit does not prove deliberate SIGKILL"
            )
    else:
        try:
            selected = worker_by_rank[target.worker_rank]
        except KeyError as error:
            raise CoordinatorSupervisorProtocolError(
                "target worker status is unavailable"
            ) from error
        target_pid = selected.pid
        target_returncode = selected.returncode
        if (
            target_returncode != _SIGKILL_RETURN_CODE
            or selected.stderr != b""
            or selected.stderr_bytes_seen != 0
        ):
            raise CoordinatorSupervisorProtocolError(
                "target worker exit does not prove deliberate SIGKILL"
            )
        if (
            coordinator.returncode != coordinator_failure
            or coordinator.stderr != _COORDINATOR_FAILURE_STDERR
        ):
            raise CoordinatorSupervisorProtocolError(
                "coordinator did not fail closed after target worker SIGKILL"
            )
    for rank, worker in worker_by_rank.items():
        if rank == target.worker_rank:
            continue
        if worker.returncode != worker_failure or worker.stderr != _WORKER_FAILURE_STDERR:
            raise CoordinatorSupervisorProtocolError(
                "non-target worker did not fail closed after deliberate SIGKILL"
            )
    if target_pid <= 0 or target_returncode is None:
        raise CoordinatorSupervisorProtocolError("SIGKILL target status is incomplete")
    return target_pid, target_returncode


def _execution_error(
    classification: CoordinatorCommitClassification,
) -> type[CoordinatorSupervisorExecutionError]:
    return {
        CoordinatorCommitClassification.PRECOMMIT: CoordinatorPrecommitError,
        CoordinatorCommitClassification.UNCERTAIN: CoordinatorCommitUncertainError,
        CoordinatorCommitClassification.POSTCOMMIT: CoordinatorPostcommitError,
    }[classification]


def _run_supervised(
    config: CoordinatorProcessConfig,
    *,
    target: CoordinatorSIGKILLTarget | None,
    executable: str,
    supervisor_timeout_seconds: float | int | None,
) -> CoordinatorStepEvidence | CoordinatorSIGKILLEvidence:
    identity, timeout, executable_authority = _validate_entrypoint(
        config,
        target=target,
        executable=executable,
        supervisor_timeout_seconds=supervisor_timeout_seconds,
    )
    deadline = time.monotonic() + timeout
    pins = _pin_inputs(config)
    try:
        pins.require_path_identities()
        authority = _build_parent_authority(config)
        pins.require_path_identities()
        _require_parent_identity(config, identity)
        _remaining(deadline, operation="building parent authority")
    except BaseException as primary:
        log = _CleanupLog()
        pins.close(log)
        if isinstance(primary, Exception):
            if log.interruption is not None:
                raise log.interruption from None
            for detail in log.errors:
                try:
                    primary.add_note(detail)
                except BaseException:
                    break
        raise
    latch: _CertaintyLatch | None = None
    resources = _launch_session(
        config,
        pins=pins,
        target=target,
        executable=executable_authority,
        io_timeout=min(timeout, config.timeout_seconds),
    )
    try:
        latch = _CertaintyLatch()
        _require_parent_identity(config, identity)
        trusted_ready, transcript = _trusted_ready(
            resources,
            authority,
            identity,
            deadline=deadline,
        )
        pins.require_path_identities()
        _require_parent_identity(config, identity)
        roster = _launch_workers(
            resources,
            trusted_ready,
            target=target,
            executable=executable_authority,
        )
        context, accepted_digest = _send_roster_and_accept_workers(
            resources,
            transcript,
            trusted_ready,
            roster,
            deadline=deadline,
        )
        pins.require_path_identities()
        if not hmac.compare_digest(
            accepted_digest,
            expected_accepted_worker_evidence_sha256(context),
        ):
            raise CoordinatorSupervisorProtocolError(
                "accepted worker authority changed after acceptance"
            )

        script: _FaultScript | None = None
        if target is not None:
            child = resources.child
            if child is None:
                raise CoordinatorSupervisorProtocolError("coordinator child is unavailable")
            script = _FaultScript(
                target,
                config=config,
                coordinator_pid=child.pid,
                prior_step=authority.prior_global_step,
                roster=roster,
            )
            if target.barrier in _COORDINATOR_FAULT_BARRIERS:
                reached_target = _accept_fault_event(
                    resources,
                    script,
                    candidate_root=None,
                    deadline=deadline,
                )
                if reached_target:
                    child.deliberate_sigkill()
                    control = resources.fault_control
                    if control is None:
                        raise CoordinatorSupervisorProtocolError("fault control is unavailable")
                    control.require_eof(deadline=deadline)
                    _require_lifecycle_eof(resources, deadline=deadline)
                    _wait_all_naturally(resources, deadline=deadline)
                    cleanup = resources.cleanup(deadline=_cleanup_deadline())
                    target_pid, target_returncode = _require_fault_cleanup(
                        cleanup,
                        target=target,
                        expected_world_size=config.world_size,
                    )
                    return CoordinatorSIGKILLEvidence(
                        target=target,
                        classification=latch.classification,
                        trusted_ready=trusted_ready,
                        roster=roster,
                        accepted_evidence_sha256=accepted_digest,
                        fault_packets=script.packets,
                        fault_events=tuple(script.events),
                        acknowledged_events=script.acknowledged_events,
                        target_pid=target_pid,
                        target_returncode=target_returncode,
                        candidate_wire=None,
                        candidate=None,
                        cleanup=cleanup,
                    )
                control = resources.fault_control
                if control is None:
                    raise CoordinatorSupervisorProtocolError("fault control is unavailable")
                control.acknowledge(script.packets[-1])

        candidate_wire, candidate, candidate_digest = _receive_candidate(
            resources,
            transcript,
            authority,
            deadline=deadline,
        )
        _require_parent_identity(config, identity)
        if not hmac.compare_digest(
            accepted_digest,
            expected_accepted_worker_evidence_sha256(context),
        ):
            raise CoordinatorSupervisorProtocolError(
                "accepted worker authority changed before COMMIT_GO"
            )
        _send_commit_go(
            resources,
            transcript,
            latch,
            candidate_sha256=candidate_digest,
            deadline=deadline,
        )

        if target is not None:
            if script is None:
                raise CoordinatorSupervisorProtocolError("fault script is unavailable")
            while not script.complete:
                reached_target = _accept_fault_event(
                    resources,
                    script,
                    candidate_root=candidate.logical_root,
                    deadline=deadline,
                )
                if not reached_target:
                    control = resources.fault_control
                    if control is None:
                        raise CoordinatorSupervisorProtocolError("fault control is unavailable")
                    control.acknowledge(script.packets[-1])
            if target.worker_rank is None:
                child = resources.child
                if child is None:
                    raise CoordinatorSupervisorProtocolError("coordinator child is unavailable")
                child.deliberate_sigkill()
            else:
                resources.worker_pidfds.deliberate_sigkill(
                    target.worker_rank,
                    resources.processes,
                )
            control = resources.fault_control
            if control is None:
                raise CoordinatorSupervisorProtocolError("fault control is unavailable")
            control.require_eof(deadline=deadline)
            _require_lifecycle_eof(resources, deadline=deadline)
            _wait_all_naturally(resources, deadline=deadline)
            cleanup = resources.cleanup(deadline=_cleanup_deadline())
            target_pid, target_returncode = _require_fault_cleanup(
                cleanup,
                target=target,
                expected_world_size=config.world_size,
            )
            return CoordinatorSIGKILLEvidence(
                target=target,
                classification=latch.classification,
                trusted_ready=trusted_ready,
                roster=roster,
                accepted_evidence_sha256=accepted_digest,
                fault_packets=script.packets,
                fault_events=tuple(script.events),
                acknowledged_events=script.acknowledged_events,
                target_pid=target_pid,
                target_returncode=target_returncode,
                candidate_wire=candidate_wire,
                candidate=candidate,
                cleanup=cleanup,
            )

        reader = resources.reader
        if reader is None:
            raise CoordinatorSupervisorProtocolError("coordinator output is unavailable")
        committed_frame = _recv_lifecycle(
            reader,
            deadline=deadline,
            operation="receiving COMMITTED",
        )
        transcript.accept(committed_frame)
        if committed_frame.kind is not CoordinatorLifecycleKind.COMMITTED:
            raise CoordinatorSupervisorProtocolError("coordinator did not prove COMMITTED")
        latch.accept_committed()

        evidence_frame = _recv_lifecycle(
            reader,
            deadline=deadline,
            operation="receiving CHANNEL_EVIDENCE",
        )
        transcript.accept(evidence_frame)
        if evidence_frame.kind is not CoordinatorLifecycleKind.CHANNEL_EVIDENCE:
            raise CoordinatorSupervisorProtocolError(
                "coordinator did not send CHANNEL_EVIDENCE after COMMITTED"
            )
        evidence_payload = cast(ChannelEvidenceLifecyclePayload, evidence_frame.payload)
        evidence_wire = _recv_blob(
            reader,
            evidence_payload.channel_evidence_bytes,
            max_bytes=MAX_CHANNEL_EVIDENCE_BYTES,
            deadline=deadline,
            operation="retaining channel evidence",
        )
        transcript.retain_channel_evidence(evidence_wire)
        evidence_expectations = ChannelEvidenceExpectations(
            context=context,
            candidate_sha256=candidate_digest,
            accepted_evidence_sha256=accepted_digest,
        )
        decoded_evidence = decode_channel_evidence(evidence_wire, evidence_expectations)
        _require_clean_channel_evidence(decoded_evidence)

        done_frame = _recv_lifecycle(
            reader,
            deadline=deadline,
            operation="receiving DONE",
        )
        if done_frame.kind is not CoordinatorLifecycleKind.DONE:
            raise CoordinatorSupervisorProtocolError(
                "successful coordinator omitted its exact DONE marker"
            )
        transcript.accept(done_frame)
        _require_lifecycle_eof(resources, deadline=deadline)
        _wait_all_naturally(resources, deadline=deadline)
        cleanup = resources.cleanup(deadline=_cleanup_deadline())
        _require_success_cleanup(cleanup, expected_world_size=config.world_size)
        return CoordinatorStepEvidence(
            trusted_ready=trusted_ready,
            roster=roster,
            accepted_evidence_sha256=accepted_digest,
            candidate_wire=candidate_wire,
            candidate=candidate,
            channel_evidence_wire=evidence_wire,
            channel_evidence=decoded_evidence,
            done_observed=True,
            cleanup=cleanup,
        )
    except BaseException as error:
        cleanup_outcome = _cleanup_noexcept(resources)
        cleanup = cleanup_outcome.evidence
        deferred_log = _CleanupLog()
        try:
            _start_deferred_session_cleanup(resources, cleanup)
        except BaseException as deferred_error:
            deferred_log.record("starting deferred session cleanup", deferred_error)
        if not isinstance(error, Exception):
            raise
        if cleanup_outcome.interruption is not None:
            raise cleanup_outcome.interruption from None
        if deferred_log.interruption is not None:
            raise deferred_log.interruption from None
        classification = (
            CoordinatorCommitClassification.PRECOMMIT if latch is None else latch.classification
        )
        error_type = _execution_error(classification)
        message = f"coordinator supervision failed in {classification.value} state"
        if not cleanup.complete:
            message += "; complete cleanup could not be proved"
        raise error_type(
            message,
            classification=classification,
            cleanup=cleanup,
        ) from None


def run_coordinator_step(
    config: CoordinatorProcessConfig,
    *,
    executable: str = sys.executable,
    supervisor_timeout_seconds: float | int | None = None,
) -> CoordinatorStepEvidence:
    """Launch, authorize, commit, and fully reap one production coordinator step."""

    result = _run_supervised(
        config,
        target=None,
        executable=executable,
        supervisor_timeout_seconds=supervisor_timeout_seconds,
    )
    if type(result) is not CoordinatorStepEvidence:  # pragma: no cover - closed dispatch
        raise CoordinatorSupervisorProtocolError("normal supervision returned fault evidence")
    return result


def run_coordinator_sigkill(
    config: CoordinatorProcessConfig,
    target: CoordinatorSIGKILLTarget,
    *,
    executable: str = sys.executable,
    supervisor_timeout_seconds: float | int | None = None,
) -> CoordinatorSIGKILLEvidence:
    """Run and prove one exact pidfd-based distributed-step SIGKILL trajectory."""

    result = _run_supervised(
        config,
        target=target,
        executable=executable,
        supervisor_timeout_seconds=supervisor_timeout_seconds,
    )
    if type(result) is not CoordinatorSIGKILLEvidence:  # pragma: no cover - closed dispatch
        raise CoordinatorSupervisorProtocolError("fault supervision returned normal evidence")
    return result


# Verb-first aliases make the API discoverable without multiplying behavior.
supervise_coordinator_step = run_coordinator_step
supervise_coordinator_sigkill = run_coordinator_sigkill


__all__ = [
    "CoordinatorChildStatus",
    "CoordinatorCommitClassification",
    "CoordinatorCommitUncertainError",
    "CoordinatorPostcommitError",
    "CoordinatorPrecommitError",
    "CoordinatorSIGKILLEvidence",
    "CoordinatorSIGKILLTarget",
    "CoordinatorStepEvidence",
    "CoordinatorSupervisorCleanupError",
    "CoordinatorSupervisorCleanupEvidence",
    "CoordinatorSupervisorError",
    "CoordinatorSupervisorExecutionError",
    "CoordinatorSupervisorProtocolError",
    "CoordinatorSupervisorTimeoutError",
    "CoordinatorSupervisorValidationError",
    "run_coordinator_sigkill",
    "run_coordinator_step",
    "supervise_coordinator_sigkill",
    "supervise_coordinator_step",
]
