"""Torch-free named checkpoint fault events and their release channel.

The wire protocol is deliberately tiny: one canonical JSON event is sent as
one ``AF_UNIX SOCK_SEQPACKET`` packet and the peer releases the writer with one
raw SHA-256 digest packet.  This module owns the adopted control descriptor; it
does not duplicate it and it never treats EOF as a release.
"""

from __future__ import annotations

import errno
import hashlib
import hmac
import math
import os
import socket
import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from threading import Lock
from types import TracebackType
from typing import Final, Literal, Never, TypeAlias, cast
from weakref import WeakSet

from shardlift.canonical import (
    CanonicalJSONError,
    JSONValue,
    decode_canonical_json,
    encode_canonical_json,
)

FAULT_EVENT_SCHEMA: Final = "shardlift.checkpoint.fault-event.v1"
FAULT_EVENT_MAX_BYTES: Final = 2_048
FAULT_EVENT_MAX_DEPTH: Final = 1
FAULT_EVENT_MAX_ITEMS: Final = 6
FAULT_EVENT_MAX_INTEGER: Final = (1 << 63) - 1
FAULT_ACK_BYTES: Final = hashlib.sha256().digest_size
DEFAULT_FAULT_TIMEOUT_SECONDS: Final = 5.0
MAX_FAULT_TIMEOUT_SECONDS: Final = 300.0

_MAX_C_INT: Final = (1 << 31) - 1
_EVENT_FIELDS: Final = frozenset(
    ("schema", "barrier", "generation", "occurrence", "ordinal", "object_kind")
)
_OBJECT_KINDS: Final = frozenset(("parameter", "first_moment", "second_moment"))
_monotonic: Callable[[], float] = time.monotonic
_CONTROL_FORK_GUARD: Final = Lock()

CheckpointObjectKind: TypeAlias = Literal["parameter", "first_moment", "second_moment"]
FaultCallback: TypeAlias = Callable[["CheckpointFaultEvent"], None]


class CheckpointFaultError(RuntimeError):
    """Base class for checkpoint fault-event and control-channel failures."""


class CheckpointFaultSchemaError(CheckpointFaultError, ValueError):
    """A fault event or its canonical wire document violates the closed schema."""


class CheckpointFaultProtocolError(CheckpointFaultError):
    """The control peer violated the one-event/one-digest packet protocol."""


class CheckpointFaultTimeoutError(CheckpointFaultProtocolError, TimeoutError):
    """The bounded control-channel exchange did not finish before its deadline."""


class CheckpointFaultLifecycleError(CheckpointFaultError):
    """An owned control descriptor is invalid, closed, or reused after fork."""


class CheckpointFaultOperationError(CheckpointFaultError):
    """An operating-system control-channel operation failed."""

    def __init__(self, message: str, *, error_number: int | None = None) -> None:
        super().__init__(message)
        self.error_number = error_number


class CheckpointBarrier(StrEnum):
    """The exact v0.1 checkpoint persistence barriers from RFC 0001 section 15.6."""

    STAGING_CREATED = "STAGING_CREATED"
    OBJECT_MID_WRITE = "OBJECT_MID_WRITE"
    OBJECT_AFTER_FILE_FSYNC = "OBJECT_AFTER_FILE_FSYNC"
    OBJECT_AFTER_INSTALL = "OBJECT_AFTER_INSTALL"
    OBJECT_AFTER_DIRECTORY_FSYNC = "OBJECT_AFTER_DIRECTORY_FSYNC"
    MANIFEST_AFTER_FILE_FSYNC = "MANIFEST_AFTER_FILE_FSYNC"
    MANIFEST_AFTER_RENAME = "MANIFEST_AFTER_RENAME"
    MANIFEST_AFTER_DIRECTORY_FSYNC = "MANIFEST_AFTER_DIRECTORY_FSYNC"
    COMMIT_MID_WRITE = "COMMIT_MID_WRITE"
    COMMIT_AFTER_FILE_FSYNC = "COMMIT_AFTER_FILE_FSYNC"
    COMMIT_AFTER_RENAME = "COMMIT_AFTER_RENAME"
    COMMIT_AFTER_DIRECTORY_FSYNC = "COMMIT_AFTER_DIRECTORY_FSYNC"
    LATEST_MID_WRITE = "LATEST_MID_WRITE"
    LATEST_AFTER_FILE_FSYNC = "LATEST_AFTER_FILE_FSYNC"
    LATEST_AFTER_RENAME = "LATEST_AFTER_RENAME"
    LATEST_AFTER_DIRECTORY_FSYNC = "LATEST_AFTER_DIRECTORY_FSYNC"


_OBJECT_BARRIERS: Final = frozenset(
    (
        CheckpointBarrier.OBJECT_MID_WRITE,
        CheckpointBarrier.OBJECT_AFTER_FILE_FSYNC,
        CheckpointBarrier.OBJECT_AFTER_INSTALL,
        CheckpointBarrier.OBJECT_AFTER_DIRECTORY_FSYNC,
    )
)


def _plain_nonnegative_integer(value: object, *, name: str) -> int:
    if type(value) is not int:
        raise CheckpointFaultSchemaError(f"{name} must be a plain integer")
    integer = value
    if integer < 0 or integer > FAULT_EVENT_MAX_INTEGER:
        raise CheckpointFaultSchemaError(f"{name} must be in [0, {FAULT_EVENT_MAX_INTEGER}]")
    return integer


def _validate_object_kind(value: object) -> CheckpointObjectKind:
    if type(value) is not str or value not in _OBJECT_KINDS:
        raise CheckpointFaultSchemaError("object_kind must be one exact v0.1 object kind")
    return cast(CheckpointObjectKind, value)


@dataclass(frozen=True, slots=True, kw_only=True)
class CheckpointFaultEvent:
    """One immutable, exact fault occurrence at a named checkpoint barrier."""

    barrier: CheckpointBarrier
    generation: int
    occurrence: int
    ordinal: int | None = None
    object_kind: CheckpointObjectKind | None = None

    def __post_init__(self) -> None:
        if type(self) is not CheckpointFaultEvent:
            raise CheckpointFaultSchemaError("fault event must be an exact CheckpointFaultEvent")
        if type(self.barrier) is not CheckpointBarrier:
            raise CheckpointFaultSchemaError("barrier must be an exact CheckpointBarrier")
        _plain_nonnegative_integer(self.generation, name="generation")
        _plain_nonnegative_integer(self.occurrence, name="occurrence")

        is_object_barrier = self.barrier in _OBJECT_BARRIERS
        has_ordinal = self.ordinal is not None
        has_object_kind = self.object_kind is not None
        coordinates_are_valid = (
            has_ordinal and has_object_kind
            if is_object_barrier
            else not has_ordinal and not has_object_kind
        )
        if not coordinates_are_valid:
            raise CheckpointFaultSchemaError(
                "ordinal and object_kind must both be non-null only for OBJECT_* barriers"
            )
        if not is_object_barrier:
            return
        _plain_nonnegative_integer(self.ordinal, name="ordinal")
        _validate_object_kind(self.object_kind)


def _event_document(event: CheckpointFaultEvent) -> dict[str, JSONValue]:
    if type(event) is not CheckpointFaultEvent:
        raise CheckpointFaultSchemaError("event must be an exact CheckpointFaultEvent")
    # Re-run validation so a deliberately tampered frozen instance fails closed.
    event.__post_init__()
    return {
        "schema": FAULT_EVENT_SCHEMA,
        "barrier": event.barrier.value,
        "generation": event.generation,
        "occurrence": event.occurrence,
        "ordinal": event.ordinal,
        "object_kind": event.object_kind,
    }


def encode_fault_event(event: CheckpointFaultEvent) -> bytes:
    """Encode one exact event as bounded, closed, canonical JSON."""

    try:
        return encode_canonical_json(
            _event_document(event),
            max_bytes=FAULT_EVENT_MAX_BYTES,
            max_depth=FAULT_EVENT_MAX_DEPTH,
            max_items=FAULT_EVENT_MAX_ITEMS,
        )
    except CheckpointFaultSchemaError:
        raise
    except (CanonicalJSONError, TypeError, ValueError) as error:
        raise CheckpointFaultSchemaError("fault event cannot be encoded canonically") from error


def decode_fault_event(packet: bytes) -> CheckpointFaultEvent:
    """Decode one exact canonical event packet under the v0.1 byte and shape caps."""

    if type(packet) is not bytes:
        raise CheckpointFaultSchemaError("fault event packet must be exact bytes")
    if not packet or len(packet) > FAULT_EVENT_MAX_BYTES:
        raise CheckpointFaultSchemaError("fault event packet exceeds its canonical byte budget")
    try:
        decoded = decode_canonical_json(
            packet,
            max_bytes=FAULT_EVENT_MAX_BYTES,
            max_depth=FAULT_EVENT_MAX_DEPTH,
            max_items=FAULT_EVENT_MAX_ITEMS,
        )
    except (CanonicalJSONError, TypeError, ValueError) as error:
        raise CheckpointFaultSchemaError(
            "fault event packet must be exact canonical JSON"
        ) from error

    if type(decoded) is not dict:
        raise CheckpointFaultSchemaError("fault event document must be an object")
    document = cast(dict[object, object], decoded)
    if not all(type(key) is str for key in document) or set(document) != _EVENT_FIELDS:
        raise CheckpointFaultSchemaError(
            "fault event document must contain exactly the v0.1 fields"
        )
    if type(document["schema"]) is not str or document["schema"] != FAULT_EVENT_SCHEMA:
        raise CheckpointFaultSchemaError("fault event schema is unsupported")
    raw_barrier = document["barrier"]
    if type(raw_barrier) is not str:
        raise CheckpointFaultSchemaError("barrier must be an exact string")
    try:
        barrier = CheckpointBarrier(raw_barrier)
    except ValueError as error:
        raise CheckpointFaultSchemaError("barrier is not a v0.1 checkpoint barrier") from error

    raw_object_kind = document["object_kind"]
    object_kind = None if raw_object_kind is None else _validate_object_kind(raw_object_kind)
    return CheckpointFaultEvent(
        barrier=barrier,
        generation=_plain_nonnegative_integer(document["generation"], name="generation"),
        occurrence=_plain_nonnegative_integer(document["occurrence"], name="occurrence"),
        ordinal=(
            None
            if document["ordinal"] is None
            else _plain_nonnegative_integer(document["ordinal"], name="ordinal")
        ),
        object_kind=object_kind,
    )


class CheckpointFaultEmitter:
    """Assign zero-based occurrence counters and optionally announce each event."""

    __slots__ = ("_callback", "_counters", "_lock", "_pid")

    def __init__(self, callback: FaultCallback | None = None) -> None:
        if callback is not None and not callable(callback):
            raise TypeError("fault callback must be callable or None")
        self._callback = callback
        self._counters: dict[
            tuple[CheckpointBarrier, int, int | None, CheckpointObjectKind | None], int
        ] = {}
        self._lock = Lock()
        self._pid = os.getpid()

    def _require_live(self) -> None:
        if os.getpid() != self._pid:
            raise CheckpointFaultLifecycleError(
                "checkpoint fault emitter cannot continue after fork"
            )

    def emit(
        self,
        barrier: CheckpointBarrier,
        generation: int,
        *,
        ordinal: int | None = None,
        object_kind: CheckpointObjectKind | None = None,
    ) -> CheckpointFaultEvent:
        """Create and announce the next event for one exact barrier identity."""

        self._require_live()
        # A probe event validates the key before it can enter the mutable counter map.
        probe = CheckpointFaultEvent(
            barrier=barrier,
            generation=generation,
            occurrence=0,
            ordinal=ordinal,
            object_kind=object_kind,
        )
        key = (probe.barrier, probe.generation, probe.ordinal, probe.object_kind)
        with self._lock:
            self._require_live()
            occurrence = self._counters.get(key, 0)
            if occurrence > FAULT_EVENT_MAX_INTEGER:
                raise CheckpointFaultSchemaError("fault event occurrence counter is exhausted")
            event = CheckpointFaultEvent(
                barrier=probe.barrier,
                generation=probe.generation,
                occurrence=occurrence,
                ordinal=probe.ordinal,
                object_kind=probe.object_kind,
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
        or value > MAX_FAULT_TIMEOUT_SECONDS
    ):
        raise ValueError(f"timeout_seconds must be finite and in (0, {MAX_FAULT_TIMEOUT_SECONDS}]")
    return float(value)


def _validate_file_descriptor(value: object) -> int:
    if type(value) is not int or value < 0 or value > _MAX_C_INT:
        raise CheckpointFaultLifecycleError(
            "fault control fd must be a non-negative file descriptor in the C int range"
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


class _OwnedControl:
    """Reject operations that could create two owners of one control descriptor."""

    __slots__ = ()

    def __copy__(self) -> Never:
        raise TypeError("owned checkpoint fault controls cannot be copied")

    def __deepcopy__(self, memo: object) -> Never:
        del memo
        raise TypeError("owned checkpoint fault controls cannot be deep-copied")

    def __reduce__(self) -> Never:
        raise TypeError("owned checkpoint fault controls cannot be serialized")

    def __reduce_ex__(self, protocol: object) -> Never:
        del protocol
        raise TypeError("owned checkpoint fault controls cannot be serialized")


class CheckpointFaultControl(_OwnedControl):
    """Owned writer-side endpoint for the bounded fault release handshake."""

    __slots__ = ("__weakref__", "_closed", "_lock", "_pid", "_socket", "_timeout_seconds")

    def __init__(
        self,
        file_descriptor: int,
        *,
        timeout_seconds: float = DEFAULT_FAULT_TIMEOUT_SECONDS,
    ) -> None:
        timeout = _validate_timeout_seconds(timeout_seconds)
        adopted_fd = _validate_file_descriptor(file_descriptor)
        self._closed = True
        self._pid = os.getpid()
        self._timeout_seconds = timeout
        self._lock = Lock()
        delayed_guard_error = _acquire_control_fork_guard()
        try:
            if delayed_guard_error is not None:
                _close_raw_fd(adopted_fd)
                raise delayed_guard_error
            try:
                owned_socket = socket.socket(fileno=adopted_fd)
            except OSError as error:
                _close_raw_fd(adopted_fd)
                raise CheckpointFaultOperationError(
                    "cannot adopt the checkpoint fault control fd",
                    error_number=error.errno,
                ) from error

            self._socket = owned_socket
            try:
                if owned_socket.family != socket.AF_UNIX:
                    raise CheckpointFaultLifecycleError("fault control fd must use AF_UNIX")
                try:
                    socket_type = owned_socket.getsockopt(socket.SOL_SOCKET, socket.SO_TYPE)
                except OSError as error:
                    raise CheckpointFaultOperationError(
                        "cannot inspect the checkpoint fault control socket type",
                        error_number=error.errno,
                    ) from error
                if socket_type != socket.SOCK_SEQPACKET:
                    raise CheckpointFaultLifecycleError("fault control fd must use SOCK_SEQPACKET")
                try:
                    owned_socket.getpeername()
                    owned_socket.set_inheritable(False)
                    owned_socket.settimeout(timeout)
                except OSError as error:
                    raise CheckpointFaultOperationError(
                        "fault control fd must be a connected non-inheritable endpoint",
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
            _release_control_fork_guard()

    @classmethod
    def adopt(
        cls,
        file_descriptor: int,
        *,
        timeout_seconds: float = DEFAULT_FAULT_TIMEOUT_SECONDS,
    ) -> CheckpointFaultControl:
        """Adopt an inherited raw descriptor without duplicating it."""

        if cls is not CheckpointFaultControl:
            raise CheckpointFaultLifecycleError("fault controls must use the exact v0.1 class")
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
            raise CheckpointFaultLifecycleError("checkpoint fault control is closed")
        if os.getpid() != self._pid:
            raise CheckpointFaultLifecycleError(
                "checkpoint fault control cannot be reused after fork"
            )

    def fileno(self) -> int:
        self._require_live()
        return self._socket.fileno()

    def _remaining_timeout(self, deadline: float) -> float:
        remaining = deadline - _monotonic()
        if remaining <= 0:
            raise CheckpointFaultTimeoutError("checkpoint fault control deadline expired")
        return remaining

    def _set_operation_timeout(self, deadline: float) -> None:
        try:
            self._socket.settimeout(self._remaining_timeout(deadline))
        except CheckpointFaultTimeoutError:
            raise
        except OSError as error:
            raise CheckpointFaultOperationError(
                "cannot set the checkpoint fault control deadline",
                error_number=error.errno,
            ) from error

    def _send_packet(self, packet: bytes, *, deadline: float) -> None:
        self._set_operation_timeout(deadline)
        send_flags = getattr(socket, "MSG_NOSIGNAL", 0)
        try:
            sent = self._socket.send(packet, send_flags)
        except TimeoutError as error:
            raise CheckpointFaultTimeoutError("timed out sending checkpoint fault event") from error
        except OSError as error:
            raise CheckpointFaultOperationError(
                "cannot send checkpoint fault event",
                error_number=error.errno,
            ) from error
        if sent != len(packet):
            raise CheckpointFaultProtocolError(
                "checkpoint fault event was not sent as exactly one complete packet"
            )

    def _receive_acknowledgement(self, packet: bytes, *, deadline: float) -> None:
        self._set_operation_timeout(deadline)
        try:
            acknowledgement, ancillary, message_flags, _address = self._socket.recvmsg(
                FAULT_ACK_BYTES + 1
            )
        except TimeoutError as error:
            raise CheckpointFaultTimeoutError(
                "timed out waiting for checkpoint fault release"
            ) from error
        except OSError as error:
            raise CheckpointFaultOperationError(
                "cannot receive checkpoint fault release",
                error_number=error.errno,
            ) from error

        truncated_flags = getattr(socket, "MSG_TRUNC", 0) | getattr(socket, "MSG_CTRUNC", 0)
        if message_flags & truncated_flags or ancillary:
            raise CheckpointFaultProtocolError("checkpoint fault release packet was truncated")
        if not acknowledgement:
            raise CheckpointFaultProtocolError("checkpoint fault control reached EOF")
        if len(acknowledgement) != FAULT_ACK_BYTES:
            raise CheckpointFaultProtocolError(
                "checkpoint fault release must be exactly one raw 32-byte digest packet"
            )
        expected = hashlib.sha256(packet).digest()
        if not hmac.compare_digest(acknowledgement, expected):
            raise CheckpointFaultProtocolError("checkpoint fault release digest is wrong")
        self._reject_extra_queued_packet()

    def _reject_extra_queued_packet(self) -> None:
        receive_flags = getattr(socket, "MSG_PEEK", 0) | getattr(socket, "MSG_DONTWAIT", 0)
        try:
            # CPython performs its own readiness wait for timeout-mode sockets
            # before issuing ``recvmsg``.  Zero timeout is therefore required
            # in addition to ``MSG_DONTWAIT`` for a genuinely immediate peek.
            self._socket.settimeout(0.0)
            extra, ancillary, message_flags, _address = self._socket.recvmsg(
                1,
                0,
                receive_flags,
            )
        except BlockingIOError:
            return
        except OSError as error:
            if error.errno in (errno.EAGAIN, errno.EWOULDBLOCK):
                return
            raise CheckpointFaultOperationError(
                "cannot verify the checkpoint fault release packet boundary",
                error_number=error.errno,
            ) from error
        del extra, ancillary, message_flags
        raise CheckpointFaultProtocolError(
            "checkpoint fault peer queued an extra packet or closed after release"
        )

    def emit(self, event: CheckpointFaultEvent) -> None:
        """Send one event packet and wait for its exact one-packet digest release."""

        packet = encode_fault_event(event)
        self._require_live()
        with self._lock:
            self._require_live()
            deadline = _monotonic() + self._timeout_seconds
            try:
                self._send_packet(packet, deadline=deadline)
                self._receive_acknowledgement(packet, deadline=deadline)
            except CheckpointFaultError:
                self._close_locked(suppress_errors=True)
                raise

    def send(self, event: CheckpointFaultEvent) -> None:
        """Alias suitable for explicit control-channel call sites."""

        self.emit(event)

    def __call__(self, event: CheckpointFaultEvent) -> None:
        self.emit(event)

    def _close_socket(self, *, suppress_errors: bool, operation: str) -> None:
        try:
            self._socket.close()
        except OSError as error:
            if not suppress_errors:
                raise CheckpointFaultOperationError(
                    f"cannot close checkpoint fault control while {operation}",
                    error_number=error.errno,
                ) from error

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
        """Idempotently close the adopted descriptor, surfacing a clean-close error."""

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

    def __enter__(self) -> CheckpointFaultControl:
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


_LIVE_CONTROLS: WeakSet[CheckpointFaultControl] = WeakSet()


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
    "DEFAULT_FAULT_TIMEOUT_SECONDS",
    "FAULT_ACK_BYTES",
    "FAULT_EVENT_MAX_BYTES",
    "FAULT_EVENT_MAX_INTEGER",
    "FAULT_EVENT_SCHEMA",
    "MAX_FAULT_TIMEOUT_SECONDS",
    "CheckpointBarrier",
    "CheckpointFaultControl",
    "CheckpointFaultEmitter",
    "CheckpointFaultError",
    "CheckpointFaultEvent",
    "CheckpointFaultLifecycleError",
    "CheckpointFaultOperationError",
    "CheckpointFaultProtocolError",
    "CheckpointFaultSchemaError",
    "CheckpointFaultTimeoutError",
    "CheckpointObjectKind",
    "decode_fault_event",
    "encode_fault_event",
]
