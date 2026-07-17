"""Torch-free named distributed-step fault events and release control.

One child process announces one closed canonical-JSON event over an inherited,
connected ``AF_UNIX SOCK_SEQPACKET`` endpoint.  The supervising peer releases
that exact occurrence with one raw ``SHA256(event_packet).digest()`` packet.
EOF, truncation, ancillary data, extra packets, and digest substitution are
all terminal protocol errors.

This protocol is deliberately independent from :mod:`checkpoint_faults`: step
events have their own schema, enum, lifecycle registry, and descriptor owner.
"""

from __future__ import annotations

import errno
import hashlib
import hmac
import math
import os
import re
import socket
import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from threading import Lock
from types import TracebackType
from typing import Final, Never, TypeAlias, cast
from weakref import WeakSet

from shardlift.canonical import (
    CanonicalJSONError,
    JSONValue,
    decode_canonical_json,
    encode_canonical_json,
)
from shardlift.state_roots import MAX_STEP

STEP_FAULT_EVENT_SCHEMA: Final = "shardlift.step.fault-event.v1"
STEP_FAULT_EVENT_MAX_BYTES: Final = 2_048
STEP_FAULT_EVENT_MAX_DEPTH: Final = 2
STEP_FAULT_MAX_WORLD_SIZE: Final = 12
STEP_FAULT_EVENT_MAX_ITEMS: Final = 15 + STEP_FAULT_MAX_WORLD_SIZE
STEP_FAULT_EVENT_MAX_INTEGER: Final = (1 << 64) - 1
STEP_FAULT_ACK_BYTES: Final = hashlib.sha256().digest_size
DEFAULT_STEP_FAULT_TIMEOUT_SECONDS: Final = 5.0
MAX_STEP_FAULT_TIMEOUT_SECONDS: Final = 300.0

_MAX_SIGNED_CREDENTIAL: Final = (1 << 31) - 1
_HEX_32: Final = re.compile(r"[0-9a-f]{32}\Z")
_HEX_64: Final = re.compile(r"[0-9a-f]{64}\Z")
_EVENT_FIELDS: Final = frozenset(
    (
        "schema",
        "barrier",
        "run_id",
        "session_id",
        "membership_epoch",
        "world_size",
        "role",
        "rank",
        "pid",
        "prior_step",
        "target_step",
        "committed_step",
        "target_state_root",
        "acknowledged_ranks",
        "occurrence",
    )
)
_monotonic: Callable[[], float] = time.monotonic
_CONTROL_FORK_GUARD: Final = Lock()


class StepFaultError(RuntimeError):
    """Base class for distributed-step fault event and control failures."""


class StepFaultSchemaError(StepFaultError, ValueError):
    """An event or its canonical wire document violates the closed schema."""


class StepFaultProtocolError(StepFaultError):
    """The control peer violated the one-event/one-digest packet protocol."""


class StepFaultTimeoutError(StepFaultProtocolError, TimeoutError):
    """The bounded control exchange did not finish before its one deadline."""


class StepFaultLifecycleError(StepFaultError):
    """An owned control or event emitter is closed, invalid, or post-fork."""


class StepFaultOperationError(StepFaultError):
    """An operating-system control-channel operation failed."""

    def __init__(self, message: str, *, error_number: int | None = None) -> None:
        super().__init__(message)
        self.error_number = error_number


class StepFaultBarrier(StrEnum):
    """Exact v0.1 distributed-step fail-stop barriers."""

    WORKER_BEFORE_LOCAL_COMMIT = "WORKER_BEFORE_LOCAL_COMMIT"
    WORKER_AFTER_LOCAL_COMMIT_BEFORE_ACK = "WORKER_AFTER_LOCAL_COMMIT_BEFORE_ACK"
    COORDINATOR_AFTER_ALL_GRADIENT_READY = "COORDINATOR_AFTER_ALL_GRADIENT_READY"
    COORDINATOR_AFTER_COMMIT_ACKS = "COORDINATOR_AFTER_COMMIT_ACKS"


class StepFaultRole(StrEnum):
    """Process role that is permitted to emit a step fault event."""

    WORKER = "worker"
    COORDINATOR = "coordinator"


_WORKER_BARRIERS: Final = frozenset(
    (
        StepFaultBarrier.WORKER_BEFORE_LOCAL_COMMIT,
        StepFaultBarrier.WORKER_AFTER_LOCAL_COMMIT_BEFORE_ACK,
    )
)

StepFaultCallback: TypeAlias = Callable[["StepFaultEvent"], None]


def _plain_integer(
    value: object,
    *,
    name: str,
    minimum: int = 0,
    maximum: int = STEP_FAULT_EVENT_MAX_INTEGER,
) -> int:
    if type(value) is not int or not minimum <= value <= maximum:
        raise StepFaultSchemaError(f"{name} must be a plain integer in [{minimum}, {maximum}]")
    return value


def _lower_hex(value: object, *, name: str, length: int) -> str:
    pattern = _HEX_64 if length == 64 else _HEX_32
    if type(value) is not str or pattern.fullmatch(value) is None:
        raise StepFaultSchemaError(f"{name} must be exactly {length} lowercase hexadecimal chars")
    return value


def _acknowledged_ranks(value: object, *, world_size: int) -> tuple[int, ...]:
    if type(value) is not tuple:
        raise StepFaultSchemaError("acknowledged_ranks must be an exact tuple")
    ranks = cast(tuple[object, ...], value)
    validated = tuple(
        _plain_integer(rank, name=f"acknowledged_ranks[{index}]", maximum=world_size - 1)
        for index, rank in enumerate(ranks)
    )
    if tuple(sorted(set(validated))) != validated:
        raise StepFaultSchemaError("acknowledged_ranks must be unique and strictly increasing")
    return validated


@dataclass(frozen=True, slots=True, kw_only=True)
class StepFaultEvent:
    """One immutable occurrence at an exact distributed-step barrier."""

    barrier: StepFaultBarrier
    run_id: str
    session_id: str
    membership_epoch: int
    world_size: int
    role: StepFaultRole
    rank: int | None
    pid: int
    prior_step: int
    target_step: int
    committed_step: int
    target_state_root: str | None
    acknowledged_ranks: tuple[int, ...]
    occurrence: int

    def __post_init__(self) -> None:
        if type(self) is not StepFaultEvent:
            raise StepFaultSchemaError("step fault event must be an exact StepFaultEvent")
        if type(self.barrier) is not StepFaultBarrier:
            raise StepFaultSchemaError("barrier must be an exact StepFaultBarrier")
        if type(self.role) is not StepFaultRole:
            raise StepFaultSchemaError("role must be an exact StepFaultRole")
        _lower_hex(self.run_id, name="run_id", length=64)
        _lower_hex(self.session_id, name="session_id", length=32)
        _plain_integer(self.membership_epoch, name="membership_epoch")
        world_size = _plain_integer(
            self.world_size,
            name="world_size",
            minimum=1,
            maximum=STEP_FAULT_MAX_WORLD_SIZE,
        )
        _plain_integer(
            self.pid,
            name="pid",
            minimum=1,
            maximum=_MAX_SIGNED_CREDENTIAL,
        )
        prior_step = _plain_integer(
            self.prior_step,
            name="prior_step",
            maximum=MAX_STEP - 1,
        )
        target_step = _plain_integer(
            self.target_step,
            name="target_step",
            minimum=1,
            maximum=MAX_STEP,
        )
        committed_step = _plain_integer(
            self.committed_step,
            name="committed_step",
            maximum=MAX_STEP,
        )
        _plain_integer(self.occurrence, name="occurrence")
        if target_step != prior_step + 1:
            raise StepFaultSchemaError("target_step must equal prior_step + 1")

        is_worker = self.barrier in _WORKER_BARRIERS
        if is_worker != (self.role is StepFaultRole.WORKER):
            raise StepFaultSchemaError("barrier and role must identify the same process kind")
        if is_worker:
            _plain_integer(self.rank, name="rank", maximum=world_size - 1)
        elif self.rank is not None:
            raise StepFaultSchemaError("coordinator rank must be null")

        ranks = _acknowledged_ranks(self.acknowledged_ranks, world_size=world_size)
        if self.barrier is StepFaultBarrier.COORDINATOR_AFTER_COMMIT_ACKS:
            if not 0 < len(ranks) < world_size:
                raise StepFaultSchemaError(
                    "COORDINATOR_AFTER_COMMIT_ACKS requires a strict subset of acknowledged ranks"
                )
        elif ranks:
            raise StepFaultSchemaError(
                "acknowledged_ranks must be empty outside COORDINATOR_AFTER_COMMIT_ACKS"
            )

        if self.barrier is StepFaultBarrier.COORDINATOR_AFTER_ALL_GRADIENT_READY:
            if self.target_state_root is not None:
                raise StepFaultSchemaError(
                    "target_state_root must be null before the target state is assembled"
                )
        else:
            _lower_hex(self.target_state_root, name="target_state_root", length=64)

        expected_committed_step = (
            target_step
            if self.barrier is StepFaultBarrier.WORKER_AFTER_LOCAL_COMMIT_BEFORE_ACK
            else prior_step
        )
        if committed_step != expected_committed_step:
            raise StepFaultSchemaError(
                "committed_step is inconsistent with the exact step fault barrier"
            )


def _event_document(event: StepFaultEvent) -> dict[str, JSONValue]:
    if type(event) is not StepFaultEvent:
        raise StepFaultSchemaError("event must be an exact StepFaultEvent")
    # Frozen instances can still be deliberately tampered with through object.__setattr__.
    event.__post_init__()
    return {
        "schema": STEP_FAULT_EVENT_SCHEMA,
        "barrier": event.barrier.value,
        "run_id": event.run_id,
        "session_id": event.session_id,
        "membership_epoch": event.membership_epoch,
        "world_size": event.world_size,
        "role": event.role.value,
        "rank": event.rank,
        "pid": event.pid,
        "prior_step": event.prior_step,
        "target_step": event.target_step,
        "committed_step": event.committed_step,
        "target_state_root": event.target_state_root,
        "acknowledged_ranks": list(event.acknowledged_ranks),
        "occurrence": event.occurrence,
    }


def encode_step_fault_event(event: StepFaultEvent) -> bytes:
    """Encode one exact event as bounded, closed, canonical JSON."""

    try:
        return encode_canonical_json(
            _event_document(event),
            max_bytes=STEP_FAULT_EVENT_MAX_BYTES,
            max_depth=STEP_FAULT_EVENT_MAX_DEPTH,
            max_items=STEP_FAULT_EVENT_MAX_ITEMS,
        )
    except StepFaultSchemaError:
        raise
    except (CanonicalJSONError, TypeError, ValueError) as error:
        raise StepFaultSchemaError("step fault event cannot be encoded canonically") from error


def decode_step_fault_event(packet: bytes) -> StepFaultEvent:
    """Decode one exact canonical event packet under all byte and shape caps."""

    if type(packet) is not bytes:
        raise StepFaultSchemaError("step fault event packet must be exact bytes")
    if not packet or len(packet) > STEP_FAULT_EVENT_MAX_BYTES:
        raise StepFaultSchemaError("step fault event packet exceeds its canonical byte budget")
    try:
        decoded = decode_canonical_json(
            packet,
            max_bytes=STEP_FAULT_EVENT_MAX_BYTES,
            max_depth=STEP_FAULT_EVENT_MAX_DEPTH,
            max_items=STEP_FAULT_EVENT_MAX_ITEMS,
        )
    except (CanonicalJSONError, TypeError, ValueError) as error:
        raise StepFaultSchemaError(
            "step fault event packet must be exact canonical JSON"
        ) from error
    if type(decoded) is not dict:
        raise StepFaultSchemaError("step fault event document must be an object")
    document = cast(dict[object, object], decoded)
    if not all(type(key) is str for key in document) or set(document) != _EVENT_FIELDS:
        raise StepFaultSchemaError("step fault event document must contain exactly the v1 fields")
    if type(document["schema"]) is not str or document["schema"] != STEP_FAULT_EVENT_SCHEMA:
        raise StepFaultSchemaError("step fault event schema is unsupported")

    raw_barrier = document["barrier"]
    if type(raw_barrier) is not str:
        raise StepFaultSchemaError("barrier must be an exact string")
    try:
        barrier = StepFaultBarrier(raw_barrier)
    except ValueError as error:
        raise StepFaultSchemaError("barrier is not a v0.1 step barrier") from error

    raw_role = document["role"]
    if type(raw_role) is not str:
        raise StepFaultSchemaError("role must be an exact string")
    try:
        role = StepFaultRole(raw_role)
    except ValueError as error:
        raise StepFaultSchemaError("role is not a v0.1 step process role") from error

    raw_rank = document["rank"]
    rank = None if raw_rank is None else _plain_integer(raw_rank, name="rank")
    raw_root = document["target_state_root"]
    target_state_root = (
        None if raw_root is None else _lower_hex(raw_root, name="target_state_root", length=64)
    )
    raw_acknowledged = document["acknowledged_ranks"]
    if type(raw_acknowledged) is not list:
        raise StepFaultSchemaError("acknowledged_ranks must be an exact array")

    return StepFaultEvent(
        barrier=barrier,
        run_id=_lower_hex(document["run_id"], name="run_id", length=64),
        session_id=_lower_hex(document["session_id"], name="session_id", length=32),
        membership_epoch=_plain_integer(document["membership_epoch"], name="membership_epoch"),
        world_size=_plain_integer(document["world_size"], name="world_size"),
        role=role,
        rank=rank,
        pid=_plain_integer(document["pid"], name="pid"),
        prior_step=_plain_integer(document["prior_step"], name="prior_step"),
        target_step=_plain_integer(document["target_step"], name="target_step"),
        committed_step=_plain_integer(document["committed_step"], name="committed_step"),
        target_state_root=target_state_root,
        acknowledged_ranks=tuple(
            _plain_integer(value, name=f"acknowledged_ranks[{index}]")
            for index, value in enumerate(cast(list[object], raw_acknowledged))
        ),
        occurrence=_plain_integer(document["occurrence"], name="occurrence"),
    )


class StepFaultEmitter:
    """Bind process/session identity and assign per-step barrier occurrences."""

    __slots__ = (
        "_callback",
        "_counters",
        "_lock",
        "_membership_epoch",
        "_pid",
        "_rank",
        "_role",
        "_run_id",
        "_session_id",
        "_world_size",
    )

    def __init__(
        self,
        *,
        run_id: str,
        session_id: str,
        membership_epoch: int,
        world_size: int,
        role: StepFaultRole,
        rank: int | None,
        callback: StepFaultCallback | None = None,
    ) -> None:
        if callback is not None and not callable(callback):
            raise TypeError("step fault callback must be callable or None")
        pid = os.getpid()
        # A structurally valid probe centralizes identity and role/rank validation.
        probe_barrier = (
            StepFaultBarrier.WORKER_BEFORE_LOCAL_COMMIT
            if role is StepFaultRole.WORKER
            else StepFaultBarrier.COORDINATOR_AFTER_ALL_GRADIENT_READY
        )
        StepFaultEvent(
            barrier=probe_barrier,
            run_id=run_id,
            session_id=session_id,
            membership_epoch=membership_epoch,
            world_size=world_size,
            role=role,
            rank=rank,
            pid=pid,
            prior_step=0,
            target_step=1,
            committed_step=0,
            target_state_root=("0" * 64 if role is StepFaultRole.WORKER else None),
            acknowledged_ranks=(),
            occurrence=0,
        )
        self._run_id = run_id
        self._session_id = session_id
        self._membership_epoch = membership_epoch
        self._world_size = world_size
        self._role = role
        self._rank = rank
        self._pid = pid
        self._callback = callback
        self._counters: dict[tuple[StepFaultBarrier, int], int] = {}
        self._lock = Lock()

    def _require_live(self) -> None:
        if os.getpid() != self._pid:
            raise StepFaultLifecycleError("step fault emitter cannot continue after fork")

    def emit(
        self,
        barrier: StepFaultBarrier,
        *,
        prior_step: int,
        committed_step: int,
        target_state_root: str | None,
        acknowledged_ranks: tuple[int, ...] = (),
    ) -> StepFaultEvent:
        """Create and announce the next occurrence for one barrier and target step."""

        self._require_live()
        target_step = prior_step + 1 if type(prior_step) is int else prior_step
        probe = StepFaultEvent(
            barrier=barrier,
            run_id=self._run_id,
            session_id=self._session_id,
            membership_epoch=self._membership_epoch,
            world_size=self._world_size,
            role=self._role,
            rank=self._rank,
            pid=self._pid,
            prior_step=prior_step,
            target_step=target_step,
            committed_step=committed_step,
            target_state_root=target_state_root,
            acknowledged_ranks=acknowledged_ranks,
            occurrence=0,
        )
        key = (probe.barrier, probe.target_step)
        with self._lock:
            self._require_live()
            occurrence = self._counters.get(key, 0)
            if occurrence > STEP_FAULT_EVENT_MAX_INTEGER:
                raise StepFaultSchemaError("step fault event occurrence counter is exhausted")
            event = StepFaultEvent(
                barrier=probe.barrier,
                run_id=probe.run_id,
                session_id=probe.session_id,
                membership_epoch=probe.membership_epoch,
                world_size=probe.world_size,
                role=probe.role,
                rank=probe.rank,
                pid=probe.pid,
                prior_step=probe.prior_step,
                target_step=probe.target_step,
                committed_step=probe.committed_step,
                target_state_root=probe.target_state_root,
                acknowledged_ranks=probe.acknowledged_ranks,
                occurrence=occurrence,
            )
            self._counters[key] = occurrence + 1
            if self._callback is not None:
                self._callback(event)
                self._require_live()
            return event


def _validate_timeout_seconds(value: object) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0
        or value > MAX_STEP_FAULT_TIMEOUT_SECONDS
    ):
        raise ValueError(
            f"timeout_seconds must be finite and in (0, {MAX_STEP_FAULT_TIMEOUT_SECONDS}]"
        )
    return float(value)


def _validate_file_descriptor(value: object) -> int:
    if type(value) is not int or value < 0 or value > _MAX_SIGNED_CREDENTIAL:
        raise StepFaultLifecycleError(
            "step fault control fd must be a non-negative descriptor in the C int range"
        )
    return value


def _close_raw_fd(file_descriptor: int) -> None:
    try:
        os.close(file_descriptor)
    except OSError:
        pass


def _acquire_control_fork_guard() -> BaseException | None:
    delayed_error: BaseException | None = None
    while True:
        try:
            _CONTROL_FORK_GUARD.acquire()
        except BaseException as error:
            if delayed_error is None:
                delayed_error = error
            continue
        return delayed_error


def _release_control_fork_guard() -> None:
    _CONTROL_FORK_GUARD.release()


class _ControlForkGuardLease:
    """Release one successfully acquired module guard at most once."""

    __slots__ = ("_released", "delayed_error")

    def __init__(self) -> None:
        self._released = False
        self.delayed_error = _acquire_control_fork_guard()

    def release(self) -> None:
        if self._released:
            return
        self._released = True
        _release_control_fork_guard()


class _OwnedControl:
    __slots__ = ()

    def __copy__(self) -> Never:
        raise TypeError("owned step fault controls cannot be copied")

    def __deepcopy__(self, memo: object) -> Never:
        del memo
        raise TypeError("owned step fault controls cannot be deep-copied")

    def __reduce__(self) -> Never:
        raise TypeError("owned step fault controls cannot be serialized")

    def __reduce_ex__(self, protocol: object) -> Never:
        del protocol
        raise TypeError("owned step fault controls cannot be serialized")


class StepFaultControl(_OwnedControl):
    """Sole owner of an adopted child-side step fault control descriptor."""

    __slots__ = ("__weakref__", "_closed", "_lock", "_pid", "_socket", "_timeout_seconds")

    def __init__(
        self,
        file_descriptor: int,
        *,
        timeout_seconds: float = DEFAULT_STEP_FAULT_TIMEOUT_SECONDS,
    ) -> None:
        timeout = _validate_timeout_seconds(timeout_seconds)
        adopted_fd = _validate_file_descriptor(file_descriptor)
        self._closed = True
        self._pid = os.getpid()
        self._timeout_seconds = timeout
        self._lock = Lock()
        guard_lease = _ControlForkGuardLease()
        try:
            delayed_guard_error = guard_lease.delayed_error
            if delayed_guard_error is not None:
                _close_raw_fd(adopted_fd)
                raise delayed_guard_error
            try:
                owned_socket = socket.socket(fileno=adopted_fd)
            except OSError as error:
                _close_raw_fd(adopted_fd)
                raise StepFaultOperationError(
                    "cannot adopt the step fault control fd",
                    error_number=error.errno,
                ) from error
            self._socket = owned_socket
            try:
                if owned_socket.family != socket.AF_UNIX:
                    raise StepFaultLifecycleError("step fault control fd must use AF_UNIX")
                try:
                    socket_type = owned_socket.getsockopt(socket.SOL_SOCKET, socket.SO_TYPE)
                except OSError as error:
                    raise StepFaultOperationError(
                        "cannot inspect the step fault control socket type",
                        error_number=error.errno,
                    ) from error
                if socket_type != socket.SOCK_SEQPACKET:
                    raise StepFaultLifecycleError("step fault control fd must use SOCK_SEQPACKET")
                try:
                    owned_socket.getpeername()
                    owned_socket.set_inheritable(False)
                    owned_socket.settimeout(timeout)
                except OSError as error:
                    raise StepFaultOperationError(
                        "step fault control fd must be connected and non-inheritable",
                        error_number=error.errno,
                    ) from error
            except BaseException:
                try:
                    owned_socket.close()
                except BaseException:
                    pass
                raise
            self._closed = False
            try:
                _LIVE_CONTROLS.add(self)
            except BaseException:
                self._closed = True
                try:
                    owned_socket.close()
                except BaseException:
                    pass
                raise
        finally:
            guard_lease.release()

    @classmethod
    def adopt(
        cls,
        file_descriptor: int,
        *,
        timeout_seconds: float = DEFAULT_STEP_FAULT_TIMEOUT_SECONDS,
    ) -> StepFaultControl:
        """Adopt one inherited raw descriptor without duplicating it."""

        if cls is not StepFaultControl:
            raise StepFaultLifecycleError("step fault controls must use the exact v1 class")
        return cls(file_descriptor, timeout_seconds=timeout_seconds)

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def timeout_seconds(self) -> float:
        self._require_live()
        return self._timeout_seconds

    def _require_live(self) -> None:
        if self._closed:
            raise StepFaultLifecycleError("step fault control is closed")
        if os.getpid() != self._pid:
            raise StepFaultLifecycleError("step fault control cannot be reused after fork")

    def fileno(self) -> int:
        self._require_live()
        return self._socket.fileno()

    def _deadline(self) -> float:
        started = _monotonic()
        deadline = started + self._timeout_seconds
        if not math.isfinite(started) or not math.isfinite(deadline):
            raise StepFaultTimeoutError("step fault monotonic deadline is not finite")
        return deadline

    def _remaining_timeout(self, deadline: float) -> float:
        now = _monotonic()
        if not math.isfinite(now):
            raise StepFaultTimeoutError("step fault monotonic clock is not finite")
        remaining = deadline - now
        if remaining <= 0:
            raise StepFaultTimeoutError("step fault control deadline expired")
        return remaining

    def _set_operation_timeout(self, deadline: float) -> None:
        try:
            self._socket.settimeout(self._remaining_timeout(deadline))
        except StepFaultTimeoutError:
            raise
        except OSError as error:
            raise StepFaultOperationError(
                "cannot set the step fault control deadline",
                error_number=error.errno,
            ) from error

    def _send_packet(self, packet: bytes, *, deadline: float) -> None:
        while True:
            self._set_operation_timeout(deadline)
            try:
                sent = self._socket.send(packet, getattr(socket, "MSG_NOSIGNAL", 0))
            except InterruptedError:
                continue
            except TimeoutError as error:
                raise StepFaultTimeoutError("timed out sending step fault event") from error
            except OSError as error:
                raise StepFaultOperationError(
                    "cannot send step fault event",
                    error_number=error.errno,
                ) from error
            break
        if sent != len(packet):
            raise StepFaultProtocolError(
                "step fault event was not sent as exactly one complete packet"
            )

    def _receive_acknowledgement(self, packet: bytes, *, deadline: float) -> None:
        while True:
            self._set_operation_timeout(deadline)
            try:
                acknowledgement, ancillary, message_flags, _address = self._socket.recvmsg(
                    STEP_FAULT_ACK_BYTES + 1
                )
            except InterruptedError:
                continue
            except TimeoutError as error:
                raise StepFaultTimeoutError("timed out waiting for step fault release") from error
            except OSError as error:
                raise StepFaultOperationError(
                    "cannot receive step fault release",
                    error_number=error.errno,
                ) from error
            break
        truncated = getattr(socket, "MSG_TRUNC", 0) | getattr(socket, "MSG_CTRUNC", 0)
        if message_flags & truncated or ancillary:
            raise StepFaultProtocolError("step fault release packet was truncated or ancillary")
        if not acknowledgement:
            raise StepFaultProtocolError("step fault control reached EOF")
        if len(acknowledgement) != STEP_FAULT_ACK_BYTES:
            raise StepFaultProtocolError(
                "step fault release must be exactly one raw 32-byte digest packet"
            )
        if not hmac.compare_digest(acknowledgement, hashlib.sha256(packet).digest()):
            raise StepFaultProtocolError("step fault release digest is wrong")
        self._reject_extra_queued_packet(deadline=deadline)

    def _reject_extra_queued_packet(self, *, deadline: float) -> None:
        receive_flags = getattr(socket, "MSG_PEEK", 0) | getattr(socket, "MSG_DONTWAIT", 0)
        while True:
            # The peek itself is nonblocking, but repeated EINTR must still be
            # bounded by the exchange's original monotonic deadline.
            self._remaining_timeout(deadline)
            try:
                self._socket.settimeout(0.0)
                extra, ancillary, message_flags, _address = self._socket.recvmsg(
                    1,
                    0,
                    receive_flags,
                )
            except InterruptedError:
                continue
            except BlockingIOError:
                return
            except OSError as error:
                if error.errno in (errno.EAGAIN, errno.EWOULDBLOCK):
                    return
                raise StepFaultOperationError(
                    "cannot verify the step fault release packet boundary",
                    error_number=error.errno,
                ) from error
            break
        del extra, ancillary, message_flags
        raise StepFaultProtocolError(
            "step fault peer queued an extra packet or closed after release"
        )

    def emit(self, event: StepFaultEvent) -> None:
        """Send one event and await its exact raw-packet SHA-256 release."""

        packet = encode_step_fault_event(event)
        self._require_live()
        if event.pid != self._pid:
            raise StepFaultLifecycleError("step fault event pid is not the emitting process")
        with self._lock:
            self._require_live()
            try:
                deadline = self._deadline()
                self._send_packet(packet, deadline=deadline)
                self._receive_acknowledgement(packet, deadline=deadline)
            except BaseException:
                self._close_locked(suppress_errors=True)
                raise

    def send(self, event: StepFaultEvent) -> None:
        """Alias for explicit control-channel call sites."""

        self.emit(event)

    def __call__(self, event: StepFaultEvent) -> None:
        self.emit(event)

    def _close_socket(self, *, suppress_errors: bool, operation: str) -> None:
        try:
            self._socket.close()
        except BaseException as error:
            if suppress_errors:
                return
            if isinstance(error, OSError):
                raise StepFaultOperationError(
                    f"cannot close step fault control while {operation}",
                    error_number=error.errno,
                ) from error
            raise

    def _close_locked(self, *, suppress_errors: bool) -> None:
        if self._closed:
            return
        delayed_guard_error = _acquire_control_fork_guard()
        try:
            if not self._closed:
                self._closed = True
                _LIVE_CONTROLS.discard(self)
                self._close_socket(
                    suppress_errors=suppress_errors or delayed_guard_error is not None,
                    operation="releasing its owned descriptor",
                )
        finally:
            _release_control_fork_guard()
        if delayed_guard_error is not None and not suppress_errors:
            raise delayed_guard_error

    def close(self) -> None:
        """Idempotently release the one adopted descriptor."""

        if self._closed:
            return
        if os.getpid() != self._pid:
            delayed_guard_error = _acquire_control_fork_guard()
            try:
                if not self._closed:
                    self._closed = True
                    _LIVE_CONTROLS.discard(self)
                    self._close_socket(
                        suppress_errors=delayed_guard_error is not None,
                        operation="closing an inherited post-fork descriptor",
                    )
            finally:
                _release_control_fork_guard()
            if delayed_guard_error is not None:
                raise delayed_guard_error
            return
        with self._lock:
            self._close_locked(suppress_errors=False)

    def __enter__(self) -> StepFaultControl:
        self._require_live()
        return self

    def __exit__(
        self,
        exception_type: type[BaseException] | None,
        exception: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        del exception, traceback
        if exception_type is None:
            self.close()
            return
        try:
            self.close()
        except BaseException:
            pass

    def __del__(self) -> None:
        if getattr(self, "_closed", True):
            return
        try:
            _acquire_control_fork_guard()
            try:
                if self._closed:
                    return
                self._closed = True
                _LIVE_CONTROLS.discard(self)
                self._close_socket(
                    suppress_errors=True,
                    operation="finalizing its owned descriptor",
                )
            finally:
                _release_control_fork_guard()
        except BaseException:
            pass


_LIVE_CONTROLS: WeakSet[StepFaultControl] = WeakSet()


def _prepare_control_fork() -> None:
    _acquire_control_fork_guard()


def _finish_control_fork_in_parent() -> None:
    _release_control_fork_guard()


def _finish_control_fork_in_child() -> None:
    try:
        for control in tuple(_LIVE_CONTROLS):
            if control._closed:
                continue
            control._closed = True
            try:
                control._socket.close()
            except OSError:
                pass
        _LIVE_CONTROLS.clear()
    finally:
        _release_control_fork_guard()


os.register_at_fork(
    before=_prepare_control_fork,
    after_in_parent=_finish_control_fork_in_parent,
    after_in_child=_finish_control_fork_in_child,
)


__all__ = [
    "DEFAULT_STEP_FAULT_TIMEOUT_SECONDS",
    "MAX_STEP_FAULT_TIMEOUT_SECONDS",
    "STEP_FAULT_ACK_BYTES",
    "STEP_FAULT_EVENT_MAX_BYTES",
    "STEP_FAULT_EVENT_MAX_INTEGER",
    "STEP_FAULT_EVENT_SCHEMA",
    "STEP_FAULT_MAX_WORLD_SIZE",
    "StepFaultBarrier",
    "StepFaultCallback",
    "StepFaultControl",
    "StepFaultEmitter",
    "StepFaultError",
    "StepFaultEvent",
    "StepFaultLifecycleError",
    "StepFaultOperationError",
    "StepFaultProtocolError",
    "StepFaultRole",
    "StepFaultSchemaError",
    "StepFaultTimeoutError",
    "decode_step_fault_event",
    "encode_step_fault_event",
]
