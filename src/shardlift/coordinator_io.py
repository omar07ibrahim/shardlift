"""Owned, bounded pipe framing for coordinator lifecycle traffic.

This module deliberately owns only byte transport and framing.  It does not
authenticate the peer, establish coordinator authority, or replace
``CoordinatorLifecycleTranscript``.  The launcher must create a private pipe
topology, retain the direct-child handle, and close every unused pipe end.

Endpoints adopt one raw descriptor without duplicating it.  A descriptor meant
for ``subprocess.Popen(pass_fds=...)`` must therefore remain raw until the child
has been launched; otherwise the fork-child cleanup for an already-owned
endpoint will close the inherited copy.  Ordinary adoption rejects descriptors
0, 1, and 2 so protocol traffic cannot accidentally consume or close stdio.
"""

from __future__ import annotations

import errno
import fcntl
import math
import os
import select
import stat
import struct
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from threading import Lock
from types import TracebackType
from typing import Final, Never, Self, cast
from weakref import WeakSet

from shardlift.coordinator_wire import (
    COORDINATOR_LIFECYCLE_HEADER_BYTES,
    MAX_COORDINATOR_CANDIDATE_BYTES,
    MAX_COORDINATOR_LIFECYCLE_FRAME_BYTES,
    MAX_COORDINATOR_LIFECYCLE_JSON_BYTES,
    CoordinatorLifecycleError,
    CoordinatorLifecycleFrame,
    CoordinatorLifecycleLimitError,
    decode_coordinator_lifecycle_frame,
    encode_coordinator_lifecycle_frame,
)

DEFAULT_COORDINATOR_IO_TIMEOUT_SECONDS: Final = 5.0
MAX_COORDINATOR_IO_TIMEOUT_SECONDS: Final = 60.0
MAX_COORDINATOR_IO_BLOB_BYTES: Final = MAX_COORDINATOR_CANDIDATE_BYTES
COORDINATOR_IO_CHUNK_BYTES: Final = 64 * 1024

_MAX_C_INT: Final = (1 << 31) - 1
_STANDARD_FILE_DESCRIPTORS: Final = frozenset((0, 1, 2))
_ADOPTION_TOKEN: Final = object()
_PAYLOAD_LENGTH: Final = struct.Struct(">I")
_PAYLOAD_LENGTH_OFFSET: Final = 8 + 1 + 1 + 2
_FORK_GUARD: Final = Lock()
_monotonic: Callable[[], float] = time.monotonic
_getpid: Callable[[], int] = os.getpid


class CoordinatorIOError(RuntimeError):
    """Base class for coordinator pipe ownership and framing failures."""


class CoordinatorIOValidationError(CoordinatorIOError, ValueError):
    """A caller supplied a non-exact or unsafe API value."""


class CoordinatorIOStateError(CoordinatorIOError):
    """An endpoint is not in a state where an operation may begin."""


class CoordinatorIOClosedError(CoordinatorIOStateError):
    """An endpoint or its adopted descriptor is closed."""


class CoordinatorIOOwnerError(CoordinatorIOStateError):
    """An endpoint was used outside the process that adopted it."""


class CoordinatorIOProtocolError(CoordinatorIOError):
    """The byte stream violated an exact framing requirement."""


class CoordinatorIOLimitError(CoordinatorIOProtocolError):
    """A lifecycle frame or raw blob exceeds its explicit byte cap."""


class CoordinatorIOEOFError(CoordinatorIOProtocolError, EOFError):
    """The peer closed a stream before the next value began."""


class CoordinatorIOTruncatedError(CoordinatorIOEOFError):
    """The peer closed a stream after only part of a value arrived."""


class CoordinatorIOTimeoutError(CoordinatorIOProtocolError, TimeoutError):
    """A complete operation did not finish before one monotonic deadline."""


class CoordinatorIOLifecycleEncodeError(CoordinatorIOProtocolError):
    """A lifecycle frame could not be encoded by the closed wire codec."""


class CoordinatorIOLifecycleDecodeError(CoordinatorIOProtocolError):
    """A complete bounded lifecycle frame failed the closed wire codec."""


class CoordinatorIOOperationError(CoordinatorIOError):
    """A low-level descriptor operation failed without exposing OS text."""

    def __init__(self, message: str, *, error_number: int | None = None) -> None:
        super().__init__(message)
        self.error_number = error_number


class _OwnedEndpoint:
    """Reject operations that could manufacture a second descriptor owner."""

    __slots__ = ()

    def __copy__(self) -> Never:
        raise TypeError("owned coordinator pipe endpoints cannot be copied")

    def __deepcopy__(self, memo: object) -> Never:
        del memo
        raise TypeError("owned coordinator pipe endpoints cannot be deep-copied")

    def __reduce__(self) -> Never:
        raise TypeError("owned coordinator pipe endpoints cannot be serialized")

    def __reduce_ex__(self, protocol: object) -> Never:
        del protocol
        raise TypeError("owned coordinator pipe endpoints cannot be serialized")


@dataclass(slots=True)
class _OperationDeadline:
    expires_at: float
    last_seen: float


def _validate_timeout_seconds(value: object) -> float:
    if type(value) not in (int, float):
        raise CoordinatorIOValidationError("timeout_seconds must be an exact int or float")
    try:
        converted = float(cast(int | float, value))
    except OverflowError as error:
        raise CoordinatorIOValidationError(
            "timeout_seconds must be representable as a finite float"
        ) from error
    if (
        not math.isfinite(converted)
        or converted <= 0.0
        or converted > MAX_COORDINATOR_IO_TIMEOUT_SECONDS
    ):
        raise CoordinatorIOValidationError(
            f"timeout_seconds must be finite and in (0, {MAX_COORDINATOR_IO_TIMEOUT_SECONDS}]"
        )
    return converted


def _operation_timeout_seconds(
    default_timeout_seconds: float,
    override_timeout_seconds: object,
) -> float:
    if override_timeout_seconds is None:
        return default_timeout_seconds
    return _validate_timeout_seconds(override_timeout_seconds)


def _validate_raw_fd(value: object, *, allow_stdio: bool) -> int:
    if type(value) is not int or not 0 <= value <= _MAX_C_INT:
        raise CoordinatorIOValidationError(
            "pipe fd must be an exact non-negative integer in the C int range"
        )
    file_descriptor = value
    if allow_stdio:
        if file_descriptor not in _STANDARD_FILE_DESCRIPTORS:
            raise CoordinatorIOValidationError(
                "explicit stdio adoption accepts only descriptors 0, 1, or 2"
            )
    elif file_descriptor in _STANDARD_FILE_DESCRIPTORS:
        raise CoordinatorIOValidationError("stdio descriptors require explicit adopt_owned_stdio()")
    return file_descriptor


def _is_consumed_fd_candidate(value: object, *, allow_stdio: bool) -> bool:
    """Identify values whose ownership route is valid without running setup hooks."""

    if type(value) is not int or not 0 <= value <= _MAX_C_INT:
        return False
    if allow_stdio:
        return value in _STANDARD_FILE_DESCRIPTORS
    return value not in _STANDARD_FILE_DESCRIPTORS


def _validate_blob_cap(value: object) -> int:
    if type(value) is not int or not 1 <= value <= MAX_COORDINATOR_IO_BLOB_BYTES:
        raise CoordinatorIOValidationError(
            f"max_bytes must be an exact integer in [1, {MAX_COORDINATOR_IO_BLOB_BYTES}]"
        )
    return value


def _validate_blob_length(value: object, *, maximum: int) -> int:
    if type(value) is not int or not 1 <= value <= maximum:
        raise CoordinatorIOLimitError(f"blob length must be an exact integer in [1, {maximum}]")
    return value


def _close_raw_fd(file_descriptor: int) -> None:
    try:
        os.close(file_descriptor)
    except BaseException:
        pass


def _raise_cleanup_interruption(
    primary_error: BaseException,
    *cleanup_errors: BaseException | None,
) -> None:
    if not isinstance(primary_error, Exception):
        return
    for cleanup_error in cleanup_errors:
        if cleanup_error is not None and not isinstance(cleanup_error, Exception):
            raise cleanup_error


def _acquire_fork_guard() -> BaseException | None:
    delayed_error: BaseException | None = None
    while True:
        try:
            _FORK_GUARD.acquire()
        except BaseException as error:
            if delayed_error is None:
                delayed_error = error
            continue
        return delayed_error


def _configure_pipe(file_descriptor: int, *, readable: bool) -> None:
    try:
        metadata = os.fstat(file_descriptor)
        flags = fcntl.fcntl(file_descriptor, fcntl.F_GETFL)
    except OSError as error:
        if error.errno == errno.EBADF:
            raise CoordinatorIOClosedError("cannot adopt a closed pipe descriptor") from error
        raise CoordinatorIOOperationError(
            "cannot inspect the adopted pipe descriptor",
            error_number=error.errno,
        ) from error
    if not stat.S_ISFIFO(metadata.st_mode):
        raise CoordinatorIOValidationError("adopted descriptor must reference an exact pipe")
    access_mode = flags & os.O_ACCMODE
    expected_mode = os.O_RDONLY if readable else os.O_WRONLY
    if access_mode != expected_mode:
        direction = "read-only" if readable else "write-only"
        raise CoordinatorIOValidationError(
            f"endpoint requires an exact {direction} pipe descriptor"
        )
    try:
        os.set_inheritable(file_descriptor, False)
        os.set_blocking(file_descriptor, False)
        inheritable = os.get_inheritable(file_descriptor)
        blocking = os.get_blocking(file_descriptor)
    except OSError as error:
        if error.errno == errno.EBADF:
            raise CoordinatorIOClosedError("adopted pipe descriptor closed during setup") from error
        raise CoordinatorIOOperationError(
            "cannot configure the adopted pipe descriptor",
            error_number=error.errno,
        ) from error
    if inheritable or blocking:
        raise CoordinatorIOOperationError(
            "adopted pipe descriptor did not retain CLOEXEC and nonblocking mode"
        )


def _deadline(timeout_seconds: float) -> _OperationDeadline:
    now = _monotonic()
    if not math.isfinite(now):
        raise CoordinatorIOOperationError("monotonic clock returned a non-finite value")
    deadline = now + timeout_seconds
    if not math.isfinite(deadline):
        raise CoordinatorIOOperationError("monotonic deadline is not finite")
    return _OperationDeadline(expires_at=deadline, last_seen=now)


def _remaining(deadline: _OperationDeadline, *, operation: str) -> float:
    now = _monotonic()
    if not math.isfinite(now):
        raise CoordinatorIOOperationError("monotonic clock returned a non-finite value")
    if now < deadline.last_seen:
        raise CoordinatorIOOperationError("monotonic clock moved backward during pipe I/O")
    deadline.last_seen = now
    remaining = deadline.expires_at - now
    if remaining <= 0.0:
        raise CoordinatorIOTimeoutError(f"timed out while {operation}")
    return remaining


def _poll_ready(
    file_descriptor: int,
    *,
    readable: bool,
    deadline: _OperationDeadline,
    operation: str,
) -> None:
    requested = select.POLLIN if readable else select.POLLOUT
    poller = select.poll()
    try:
        poller.register(
            file_descriptor,
            requested | select.POLLERR | select.POLLHUP | select.POLLNVAL,
        )
    except (OSError, ValueError) as error:
        raise CoordinatorIOClosedError("cannot poll a closed pipe endpoint") from error
    while True:
        timeout_ms = max(1, math.ceil(_remaining(deadline, operation=operation) * 1000.0))
        try:
            events = poller.poll(timeout_ms)
        except InterruptedError:
            continue
        except OSError as error:
            if error.errno == errno.EINTR:
                continue
            if error.errno == errno.EBADF:
                raise CoordinatorIOClosedError("pipe endpoint closed while polling") from error
            raise CoordinatorIOOperationError(
                "cannot poll the pipe endpoint",
                error_number=error.errno,
            ) from error
        if not events:
            continue
        for _, event_mask in events:
            if event_mask & select.POLLNVAL:
                raise CoordinatorIOClosedError("pipe endpoint became invalid while polling")
            if event_mask & (requested | select.POLLERR | select.POLLHUP):
                return


def _read_fd(file_descriptor: int, size: int) -> bytes:
    return os.read(file_descriptor, size)


def _write_fd(file_descriptor: int, value: memoryview) -> int:
    return os.write(file_descriptor, value)


def _read_exact(
    endpoint: _CoordinatorPipeEndpoint,
    length: int,
    *,
    deadline: _OperationDeadline,
    prior_bytes: int,
    operation: str,
) -> bytes:
    result = bytearray(length)
    offset = 0
    while offset < length:
        endpoint._require_live()
        _remaining(deadline, operation=operation)
        request_bytes = min(length - offset, COORDINATOR_IO_CHUNK_BYTES)
        try:
            chunk = _read_fd(endpoint._fd, request_bytes)
        except InterruptedError:
            continue
        except BlockingIOError:
            _poll_ready(
                endpoint._fd,
                readable=True,
                deadline=deadline,
                operation=operation,
            )
            continue
        except OSError as error:
            if error.errno == errno.EINTR:
                continue
            if error.errno in (errno.EAGAIN, errno.EWOULDBLOCK):
                _poll_ready(
                    endpoint._fd,
                    readable=True,
                    deadline=deadline,
                    operation=operation,
                )
                continue
            if error.errno == errno.EBADF:
                raise CoordinatorIOClosedError("pipe reader closed during receive") from error
            raise CoordinatorIOOperationError(
                "cannot read from the coordinator pipe",
                error_number=error.errno,
            ) from error
        if type(chunk) is not bytes or len(chunk) > request_bytes:
            raise CoordinatorIOOperationError("pipe read returned an invalid byte result")
        if not chunk:
            if prior_bytes + offset == 0:
                raise CoordinatorIOEOFError(f"peer reached EOF before {operation} began")
            raise CoordinatorIOTruncatedError(f"peer truncated bytes while {operation}")
        result[offset : offset + len(chunk)] = chunk
        offset += len(chunk)
    _remaining(deadline, operation=operation)
    return bytes(result)


def _write_all(
    endpoint: _CoordinatorPipeEndpoint,
    encoded: bytes,
    *,
    deadline: _OperationDeadline,
    operation: str,
) -> None:
    view = memoryview(encoded)
    offset = 0
    while offset < len(encoded):
        endpoint._require_live()
        _remaining(deadline, operation=operation)
        request = view[offset : offset + COORDINATOR_IO_CHUNK_BYTES]
        try:
            written = _write_fd(endpoint._fd, request)
        except InterruptedError:
            continue
        except BlockingIOError:
            _poll_ready(
                endpoint._fd,
                readable=False,
                deadline=deadline,
                operation=operation,
            )
            continue
        except OSError as error:
            if error.errno == errno.EINTR:
                continue
            if error.errno in (errno.EAGAIN, errno.EWOULDBLOCK):
                _poll_ready(
                    endpoint._fd,
                    readable=False,
                    deadline=deadline,
                    operation=operation,
                )
                continue
            if error.errno in (errno.EBADF, errno.EPIPE):
                raise CoordinatorIOClosedError("pipe writer lost its peer during send") from error
            raise CoordinatorIOOperationError(
                "cannot write to the coordinator pipe",
                error_number=error.errno,
            ) from error
        if type(written) is not int or written <= 0 or written > len(request):
            raise CoordinatorIOClosedError("pipe write made invalid zero or oversized progress")
        offset += written
    _remaining(deadline, operation=operation)


class _CoordinatorPipeEndpoint(_OwnedEndpoint):
    __slots__ = (
        "__weakref__",
        "_closed",
        "_fd",
        "_lock",
        "_pid",
        "_timeout_seconds",
    )

    def __init__(
        self,
        file_descriptor: int,
        *,
        timeout_seconds: float,
        readable: bool,
        allow_stdio: bool,
        _token: object,
    ) -> None:
        if _token is not _ADOPTION_TOKEN:
            raise CoordinatorIOStateError("pipe endpoints must be created through adopt()")
        timeout = _validate_timeout_seconds(timeout_seconds)
        fork_guard_acquired = False
        try:
            endpoint_lock = Lock()
            adopted_fd = _validate_raw_fd(file_descriptor, allow_stdio=allow_stdio)
            self._closed = True
            self._fd = -1
            self._pid = 0
            self._timeout_seconds = timeout
            self._lock = endpoint_lock
            delayed_guard_error = _acquire_fork_guard()
            fork_guard_acquired = True
            if delayed_guard_error is not None:
                raise delayed_guard_error
            self._pid = _getpid()
            _configure_pipe(adopted_fd, readable=readable)
            self._fd = adopted_fd
            self._closed = False
            _LIVE_ENDPOINTS.add(self)
        except BaseException as primary_error:
            rollback_error = self._rollback_adoption(
                file_descriptor,
                allow_stdio=allow_stdio,
            )
            release_error: BaseException | None = None
            if fork_guard_acquired:
                try:
                    _FORK_GUARD.release()
                except BaseException as error:
                    release_error = error
            _raise_cleanup_interruption(primary_error, rollback_error, release_error)
            raise
        if fork_guard_acquired:
            try:
                _FORK_GUARD.release()
            except BaseException as primary_error:
                rollback_error = self._rollback_adoption(
                    file_descriptor,
                    allow_stdio=allow_stdio,
                )
                _raise_cleanup_interruption(primary_error, rollback_error)
                raise

    def _rollback_adoption(
        self,
        file_descriptor: object,
        *,
        allow_stdio: bool,
    ) -> BaseException | None:
        cleanup_error: BaseException | None = None
        if _is_consumed_fd_candidate(file_descriptor, allow_stdio=allow_stdio):
            try:
                # Do not use the suppressing raw-close helper here: an asynchronous
                # interruption delivered after close must participate in adoption
                # exception precedence.  Retrying an ambiguous close could instead
                # close an unrelated descriptor that reused the same integer.
                os.close(cast(int, file_descriptor))
            except BaseException as error:
                cleanup_error = error
        try:
            self._closed = True
        except BaseException as error:
            if cleanup_error is None:
                cleanup_error = error
        try:
            self._fd = -1
        except BaseException as error:
            if cleanup_error is None:
                cleanup_error = error
        try:
            _LIVE_ENDPOINTS.discard(self)
        except BaseException as error:
            if cleanup_error is None:
                cleanup_error = error
        return cleanup_error

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def timeout_seconds(self) -> float:
        self._require_live()
        return self._timeout_seconds

    def _require_live(self) -> None:
        if self._closed or self._fd < 0:
            raise CoordinatorIOClosedError("coordinator pipe endpoint is closed")
        if _getpid() != self._pid:
            raise CoordinatorIOOwnerError(
                "coordinator pipe endpoint cannot be reused after process-owner drift"
            )

    def fileno(self) -> int:
        self._require_live()
        return self._fd

    @contextmanager
    def _operation(self) -> Iterator[None]:
        try:
            self._require_live()
            with self._lock:
                self._require_live()
                try:
                    yield
                except BaseException:
                    self._poison_without_lock()
                    raise
        except CoordinatorIOStateError:
            raise
        except BaseException:
            self._poison_without_lock()
            raise

    def _close_without_lock(self, *, suppress_errors: bool) -> None:
        file_descriptor: int | None = None
        close_error: BaseException | None = None
        try:
            with _FORK_GUARD:
                if self._closed:
                    return
                file_descriptor = self._fd
                try:
                    self._closed = True
                except BaseException as error:
                    close_error = error
                try:
                    self._fd = -1
                except BaseException as error:
                    if close_error is None:
                        close_error = error
                try:
                    _LIVE_ENDPOINTS.discard(self)
                except BaseException as error:
                    if close_error is None:
                        close_error = error
                try:
                    os.close(file_descriptor)
                except BaseException as error:
                    if close_error is None:
                        if isinstance(error, OSError):
                            close_error = CoordinatorIOOperationError(
                                "cannot close the owned coordinator pipe descriptor",
                                error_number=error.errno,
                            )
                        else:
                            close_error = error
        except BaseException:
            if file_descriptor is not None:
                _close_raw_fd(file_descriptor)
                try:
                    self._closed = True
                except BaseException:
                    pass
                try:
                    self._fd = -1
                except BaseException:
                    pass
            raise
        if close_error is not None and not suppress_errors:
            raise close_error

    def _poison_without_lock(self) -> None:
        try:
            self._close_without_lock(suppress_errors=True)
        except BaseException:
            pass

    def close(self) -> None:
        """Idempotently close the descriptor consumed by ``adopt``."""

        if self._closed:
            return
        try:
            with self._lock:
                self._close_without_lock(suppress_errors=False)
        except BaseException:
            self._close_without_lock(suppress_errors=True)
            raise

    def __enter__(self) -> Self:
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
            self._close_without_lock(suppress_errors=True)
        except BaseException:
            pass


class CoordinatorPipeReader(_CoordinatorPipeEndpoint):
    """One exact, process-owned, nonblocking read end of a coordinator pipe."""

    __slots__ = ()

    @classmethod
    def adopt(
        cls,
        file_descriptor: int,
        *,
        timeout_seconds: float = DEFAULT_COORDINATOR_IO_TIMEOUT_SECONDS,
    ) -> CoordinatorPipeReader:
        """Consume one non-stdio raw read descriptor without duplicating it."""

        if cls is not CoordinatorPipeReader:
            raise CoordinatorIOStateError("reader adoption requires the exact v0.1 class")
        return cls(
            file_descriptor,
            timeout_seconds=timeout_seconds,
            readable=True,
            allow_stdio=False,
            _token=_ADOPTION_TOKEN,
        )

    @classmethod
    def adopt_owned_stdio(
        cls,
        file_descriptor: int,
        *,
        timeout_seconds: float = DEFAULT_COORDINATOR_IO_TIMEOUT_SECONDS,
    ) -> CoordinatorPipeReader:
        """Explicitly consume stdin, stdout, or stderr when it is a read pipe."""

        if cls is not CoordinatorPipeReader:
            raise CoordinatorIOStateError("reader adoption requires the exact v0.1 class")
        return cls(
            file_descriptor,
            timeout_seconds=timeout_seconds,
            readable=True,
            allow_stdio=True,
            _token=_ADOPTION_TOKEN,
        )

    def recv_lifecycle(
        self,
        *,
        timeout_seconds: float | int | None = None,
    ) -> CoordinatorLifecycleFrame:
        """Read one frame under the adopted or one-operation timeout."""

        timeout = _operation_timeout_seconds(self._timeout_seconds, timeout_seconds)
        with self._operation():
            try:
                deadline = _deadline(timeout)
                header = _read_exact(
                    self,
                    COORDINATOR_LIFECYCLE_HEADER_BYTES,
                    deadline=deadline,
                    prior_bytes=0,
                    operation="receiving a lifecycle header",
                )
                payload_length = _PAYLOAD_LENGTH.unpack_from(
                    header,
                    _PAYLOAD_LENGTH_OFFSET,
                )[0]
                if payload_length > MAX_COORDINATOR_LIFECYCLE_JSON_BYTES:
                    raise CoordinatorIOLimitError(
                        "lifecycle payload claim exceeds its explicit byte cap"
                    )
                total_length = COORDINATOR_LIFECYCLE_HEADER_BYTES + payload_length
                if total_length > MAX_COORDINATOR_LIFECYCLE_FRAME_BYTES:
                    raise CoordinatorIOLimitError(
                        "lifecycle frame claim exceeds its explicit byte cap"
                    )
                payload = _read_exact(
                    self,
                    payload_length,
                    deadline=deadline,
                    prior_bytes=COORDINATOR_LIFECYCLE_HEADER_BYTES,
                    operation="receiving a lifecycle payload",
                )
                try:
                    frame = decode_coordinator_lifecycle_frame(header + payload)
                except CoordinatorLifecycleLimitError as error:
                    raise CoordinatorIOLimitError(
                        "lifecycle frame violates its closed wire byte budget"
                    ) from error
                except CoordinatorLifecycleError as error:
                    raise CoordinatorIOLifecycleDecodeError(
                        "received lifecycle frame failed closed wire validation"
                    ) from error
                _remaining(deadline, operation="decoding a lifecycle frame")
                return frame
            except BaseException:
                raise

    def recv_blob(
        self,
        length: int,
        *,
        max_bytes: int,
        timeout_seconds: float | int | None = None,
    ) -> bytes:
        """Read one exact blob under a caller cap and optional operation timeout."""

        timeout = _operation_timeout_seconds(self._timeout_seconds, timeout_seconds)
        maximum = _validate_blob_cap(max_bytes)
        exact_length = _validate_blob_length(length, maximum=maximum)
        with self._operation():
            deadline = _deadline(timeout)
            return _read_exact(
                self,
                exact_length,
                deadline=deadline,
                prior_bytes=0,
                operation="receiving a raw coordinator blob",
            )


class CoordinatorPipeWriter(_CoordinatorPipeEndpoint):
    """One exact, process-owned, nonblocking write end of a coordinator pipe."""

    __slots__ = ()

    @classmethod
    def adopt(
        cls,
        file_descriptor: int,
        *,
        timeout_seconds: float = DEFAULT_COORDINATOR_IO_TIMEOUT_SECONDS,
    ) -> CoordinatorPipeWriter:
        """Consume one non-stdio raw write descriptor without duplicating it."""

        if cls is not CoordinatorPipeWriter:
            raise CoordinatorIOStateError("writer adoption requires the exact v0.1 class")
        return cls(
            file_descriptor,
            timeout_seconds=timeout_seconds,
            readable=False,
            allow_stdio=False,
            _token=_ADOPTION_TOKEN,
        )

    @classmethod
    def adopt_owned_stdio(
        cls,
        file_descriptor: int,
        *,
        timeout_seconds: float = DEFAULT_COORDINATOR_IO_TIMEOUT_SECONDS,
    ) -> CoordinatorPipeWriter:
        """Explicitly consume stdin, stdout, or stderr when it is a write pipe."""

        if cls is not CoordinatorPipeWriter:
            raise CoordinatorIOStateError("writer adoption requires the exact v0.1 class")
        return cls(
            file_descriptor,
            timeout_seconds=timeout_seconds,
            readable=False,
            allow_stdio=True,
            _token=_ADOPTION_TOKEN,
        )

    def send_lifecycle(
        self,
        frame: CoordinatorLifecycleFrame,
        *,
        timeout_seconds: float | int | None = None,
    ) -> None:
        """Write one frame under the adopted or one-operation timeout."""

        timeout = _operation_timeout_seconds(self._timeout_seconds, timeout_seconds)
        try:
            encoded = encode_coordinator_lifecycle_frame(frame)
        except CoordinatorLifecycleError as error:
            raise CoordinatorIOLifecycleEncodeError(
                "lifecycle frame failed closed wire encoding"
            ) from error
        with self._operation():
            deadline = _deadline(timeout)
            _write_all(
                self,
                encoded,
                deadline=deadline,
                operation="sending a lifecycle frame",
            )

    def send_blob(
        self,
        encoded: bytes,
        *,
        max_bytes: int,
        timeout_seconds: float | int | None = None,
    ) -> None:
        """Write one exact blob under a caller cap and optional operation timeout."""

        timeout = _operation_timeout_seconds(self._timeout_seconds, timeout_seconds)
        maximum = _validate_blob_cap(max_bytes)
        if type(encoded) is not bytes:
            raise CoordinatorIOValidationError("raw coordinator blob must be exact bytes")
        _validate_blob_length(len(encoded), maximum=maximum)
        with self._operation():
            deadline = _deadline(timeout)
            _write_all(
                self,
                encoded,
                deadline=deadline,
                operation="sending a raw coordinator blob",
            )


_LIVE_ENDPOINTS: WeakSet[_CoordinatorPipeEndpoint] = WeakSet()


def _prepare_fork() -> None:
    _FORK_GUARD.acquire()


def _finish_fork_in_parent() -> None:
    _FORK_GUARD.release()


def _finish_fork_in_child() -> None:
    try:
        for endpoint in tuple(_LIVE_ENDPOINTS):
            if endpoint._closed:
                continue
            file_descriptor = endpoint._fd
            try:
                try:
                    endpoint._closed = True
                except BaseException:
                    pass
                try:
                    endpoint._fd = -1
                except BaseException:
                    pass
            finally:
                _close_raw_fd(file_descriptor)
        try:
            _LIVE_ENDPOINTS.clear()
        except BaseException:
            pass
    finally:
        _FORK_GUARD.release()


os.register_at_fork(
    before=_prepare_fork,
    after_in_parent=_finish_fork_in_parent,
    after_in_child=_finish_fork_in_child,
)


__all__ = [
    "COORDINATOR_IO_CHUNK_BYTES",
    "DEFAULT_COORDINATOR_IO_TIMEOUT_SECONDS",
    "MAX_COORDINATOR_IO_BLOB_BYTES",
    "MAX_COORDINATOR_IO_TIMEOUT_SECONDS",
    "CoordinatorIOClosedError",
    "CoordinatorIOEOFError",
    "CoordinatorIOError",
    "CoordinatorIOLifecycleDecodeError",
    "CoordinatorIOLifecycleEncodeError",
    "CoordinatorIOLimitError",
    "CoordinatorIOOperationError",
    "CoordinatorIOOwnerError",
    "CoordinatorIOProtocolError",
    "CoordinatorIOStateError",
    "CoordinatorIOTimeoutError",
    "CoordinatorIOTruncatedError",
    "CoordinatorIOValidationError",
    "CoordinatorPipeReader",
    "CoordinatorPipeWriter",
]
