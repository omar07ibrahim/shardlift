"""Synchronous bounded Linux ``AF_UNIX`` transport for protocol frames."""

from __future__ import annotations

import errno
import math
import os
import select
import socket
import stat
import struct
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType

from shardlift.protocol import (
    DEFAULT_FRAME_LIMITS,
    HEADER_BYTES,
    Frame,
    FrameDecoder,
    FrameLimits,
    ProtocolError,
    SessionFence,
    encode_frame,
)

MAX_UNIX_PATH_BYTES = 107
DEFAULT_SOCKET_BACKLOG = 32
_PEER_CREDENTIALS = struct.Struct("=3i")
_LENGTHS = struct.Struct(">II")
_LENGTHS_OFFSET = 8
_MAX_PENDING_PEERS = 12


class TransportError(Exception):
    """Base class for local transport failures."""


class TransportTimeoutError(TransportError, TimeoutError):
    """A finite socket operation deadline expired."""


class TransportClosedError(TransportError, ConnectionError):
    """The local transport or its peer is closed."""


class TransportLimitError(TransportError):
    """A transport-level raw byte budget was exceeded."""


class PeerCredentialError(TransportError):
    """Linux peer credentials do not identify the expected spawned process."""


class RuntimeDirectoryError(TransportError):
    """A Unix-socket runtime directory is not private and owner-controlled."""


class SocketPathError(TransportError):
    """A Unix socket pathname is unsafe, occupied, or too long."""


@dataclass(frozen=True, slots=True)
class TransportLimits:
    """Raw byte, receive-buffer, and operation limits for one connection."""

    max_send_bytes: int = 64 * 1024 * 1024
    max_receive_bytes: int = 64 * 1024 * 1024
    receive_chunk_bytes: int = 16 * 1024
    io_timeout_seconds: float = 5.0

    def __post_init__(self) -> None:
        for name, value in (
            ("max_send_bytes", self.max_send_bytes),
            ("max_receive_bytes", self.max_receive_bytes),
            ("receive_chunk_bytes", self.receive_chunk_bytes),
        ):
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.receive_chunk_bytes < HEADER_BYTES:
            raise ValueError("receive_chunk_bytes cannot be smaller than the frame header")
        timeout = self.io_timeout_seconds
        if (
            isinstance(timeout, bool)
            or not isinstance(timeout, (int, float))
            or not math.isfinite(timeout)
            or timeout <= 0
        ):
            raise ValueError("io_timeout_seconds must be finite and positive")


DEFAULT_TRANSPORT_LIMITS = TransportLimits()


@dataclass(frozen=True, slots=True)
class PeerCredentials:
    """Linux ``struct ucred`` extracted from one connected Unix socket."""

    pid: int
    uid: int
    gid: int

    def __post_init__(self) -> None:
        if type(self.pid) is not int or self.pid <= 0:
            raise PeerCredentialError("peer PID must be a positive integer")
        for name, value in (("UID", self.uid), ("GID", self.gid)):
            if type(value) is not int or value < 0:
                raise PeerCredentialError(f"peer {name} must be a non-negative integer")


def _validate_expected_credentials(
    *, expected_peer_pid: int, expected_peer_uid: int, expected_peer_gid: int | None
) -> None:
    if type(expected_peer_pid) is not int or expected_peer_pid <= 0:
        raise ValueError("expected_peer_pid must be a positive integer")
    if type(expected_peer_uid) is not int or expected_peer_uid < 0:
        raise ValueError("expected_peer_uid must be a non-negative integer")
    if expected_peer_gid is not None and (
        type(expected_peer_gid) is not int or expected_peer_gid < 0
    ):
        raise ValueError("expected_peer_gid must be a non-negative integer or None")


def _validate_pending_peers(
    pending_peers: object,
) -> tuple[PeerCredentials, ...]:
    if isinstance(pending_peers, (str, bytes, bytearray)) or not isinstance(
        pending_peers, Sequence
    ):
        raise TypeError("pending_peers must be a sequence of PeerCredentials")
    if not pending_peers:
        raise ValueError("pending_peers must not be empty")
    if len(pending_peers) > _MAX_PENDING_PEERS:
        raise ValueError(f"pending_peers cannot contain more than {_MAX_PENDING_PEERS} entries")
    peers: list[PeerCredentials] = []
    seen_pids: set[int] = set()
    for peer in pending_peers:
        if type(peer) is not PeerCredentials:
            raise TypeError("pending_peers entries must be exact PeerCredentials")
        if peer.pid in seen_pids:
            raise ValueError("pending_peers must contain unique PIDs")
        seen_pids.add(peer.pid)
        peers.append(peer)
    return tuple(peers)


def peer_credentials(connected_socket: socket.socket) -> PeerCredentials:
    """Read immutable Linux peer credentials from a connected ``AF_UNIX`` socket."""

    if not isinstance(connected_socket, socket.socket):
        raise TypeError("connected_socket must be socket.socket")
    if connected_socket.family != socket.AF_UNIX:
        raise PeerCredentialError("peer credentials require an AF_UNIX socket")
    try:
        socket_type = connected_socket.getsockopt(socket.SOL_SOCKET, socket.SO_TYPE)
    except OSError as error:
        raise PeerCredentialError("failed to inspect peer socket type") from error
    if socket_type != socket.SOCK_STREAM:
        raise PeerCredentialError("peer credentials require a SOCK_STREAM socket")
    peercred_option = getattr(socket, "SO_PEERCRED", None)
    if type(peercred_option) is not int:
        raise PeerCredentialError("SO_PEERCRED is unavailable on this platform")
    try:
        raw = connected_socket.getsockopt(
            socket.SOL_SOCKET, peercred_option, _PEER_CREDENTIALS.size
        )
    except OSError as error:
        raise PeerCredentialError("failed to read SO_PEERCRED") from error
    if len(raw) != _PEER_CREDENTIALS.size:
        raise PeerCredentialError("SO_PEERCRED returned an invalid struct ucred")
    pid, uid, gid = _PEER_CREDENTIALS.unpack(raw)
    return PeerCredentials(pid=pid, uid=uid, gid=gid)


def _verify_peer_credentials(
    observed: PeerCredentials,
    *,
    expected_peer_pid: int,
    expected_peer_uid: int,
    expected_peer_gid: int | None,
) -> None:
    _validate_expected_credentials(
        expected_peer_pid=expected_peer_pid,
        expected_peer_uid=expected_peer_uid,
        expected_peer_gid=expected_peer_gid,
    )
    if observed.pid != expected_peer_pid:
        raise PeerCredentialError(
            f"peer PID mismatch: expected {expected_peer_pid}, observed {observed.pid}"
        )
    if observed.uid != expected_peer_uid:
        raise PeerCredentialError(
            f"peer UID mismatch: expected {expected_peer_uid}, observed {observed.uid}"
        )
    if expected_peer_gid is not None and observed.gid != expected_peer_gid:
        raise PeerCredentialError(
            f"peer GID mismatch: expected {expected_peer_gid}, observed {observed.gid}"
        )


def _coerce_absolute_path(path: str | os.PathLike[str], *, kind: str) -> Path:
    try:
        candidate = Path(os.fspath(path))
    except TypeError as error:
        raise TypeError(f"{kind} must be a string path") from error
    if not candidate.is_absolute():
        raise SocketPathError(f"{kind} must be absolute")
    if ".." in candidate.parts:
        raise SocketPathError(f"{kind} must not contain parent traversal")
    encoded = os.fsencode(candidate)
    if b"\0" in encoded:
        raise SocketPathError(f"{kind} must not contain NUL")
    return candidate


def _validate_expected_uid(expected_uid: int) -> None:
    if type(expected_uid) is not int or expected_uid < 0:
        raise ValueError("expected_uid must be a non-negative integer")


def _validate_runtime_directory(path: Path, *, expected_uid: int) -> Path:
    _validate_expected_uid(expected_uid)
    try:
        metadata = path.lstat()
    except FileNotFoundError as error:
        raise RuntimeDirectoryError("runtime directory does not exist") from error
    except OSError as error:
        raise RuntimeDirectoryError("cannot inspect runtime directory") from error
    if not stat.S_ISDIR(metadata.st_mode):
        raise RuntimeDirectoryError("runtime path must be a real directory, not a symlink")
    if metadata.st_uid != expected_uid:
        raise RuntimeDirectoryError(
            f"runtime directory owner mismatch: expected UID {expected_uid}"
        )
    if stat.S_IMODE(metadata.st_mode) != 0o700:
        raise RuntimeDirectoryError("runtime directory mode must be exactly 0700")
    return path


def prepare_runtime_directory(
    path: str | os.PathLike[str], *, expected_uid: int | None = None
) -> Path:
    """Create a private runtime directory or validate an existing one fail-closed."""

    candidate = _coerce_absolute_path(path, kind="runtime directory")
    owner_uid = os.geteuid() if expected_uid is None else expected_uid
    _validate_expected_uid(owner_uid)
    try:
        candidate.mkdir(mode=0o700, parents=False, exist_ok=False)
    except FileExistsError:
        return _validate_runtime_directory(candidate, expected_uid=owner_uid)
    except OSError as error:
        raise RuntimeDirectoryError("failed to create runtime directory") from error
    try:
        os.chmod(candidate, 0o700)
        return _validate_runtime_directory(candidate, expected_uid=owner_uid)
    except Exception:
        try:
            candidate.rmdir()
        except OSError:
            pass
        raise


def validate_socket_path(path: str | os.PathLike[str]) -> Path:
    """Validate a pathname against Linux ``sockaddr_un.sun_path`` bounds."""

    candidate = _coerce_absolute_path(path, kind="socket path")
    encoded = os.fsencode(candidate)
    if len(encoded) > MAX_UNIX_PATH_BYTES:
        raise SocketPathError(
            f"socket path is {len(encoded)} bytes; Linux pathname limit is {MAX_UNIX_PATH_BYTES}"
        )
    return candidate


def _validate_bound_socket(path: Path, *, expected_uid: int) -> os.stat_result:
    try:
        metadata = path.lstat()
    except FileNotFoundError as error:
        raise SocketPathError("Unix socket path does not exist") from error
    except OSError as error:
        raise SocketPathError("cannot inspect Unix socket path") from error
    if not stat.S_ISSOCK(metadata.st_mode):
        raise SocketPathError("Unix socket path is not a socket")
    if metadata.st_uid != expected_uid:
        raise SocketPathError(f"Unix socket owner mismatch: expected UID {expected_uid}")
    if stat.S_IMODE(metadata.st_mode) != 0o600:
        raise SocketPathError("Unix socket mode must be exactly 0600")
    return metadata


def _remove_owned_socket_path(path: Path, *, device: int, inode: int) -> bool:
    """Remove one exact socket inode, or prove that its pathname is already gone."""

    try:
        metadata = path.lstat()
    except FileNotFoundError:
        return True
    except OSError:
        return False
    if not stat.S_ISSOCK(metadata.st_mode) or metadata.st_dev != device or metadata.st_ino != inode:
        return True
    try:
        path.unlink()
    except FileNotFoundError:
        return True
    except OSError:
        return False
    return True


def _operation_deadline(timeout_seconds: float) -> float:
    if (
        isinstance(timeout_seconds, bool)
        or not isinstance(timeout_seconds, (int, float))
        or not math.isfinite(timeout_seconds)
        or timeout_seconds <= 0
    ):
        raise ValueError("timeout_seconds must be finite and positive")
    return time.monotonic() + float(timeout_seconds)


def _require_live_deadline(deadline: float, *, operation: str) -> None:
    if time.monotonic() >= deadline:
        raise TransportTimeoutError(f"{operation} timed out")


def _wait_for_socket(
    target: socket.socket, *, readable: bool, deadline: float, operation: str
) -> None:
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TransportTimeoutError(f"{operation} timed out")
        read_set = [target] if readable else []
        write_set = [] if readable else [target]
        try:
            ready_read, ready_write, _ = select.select(read_set, write_set, [], remaining)
        except InterruptedError:
            continue
        except (OSError, ValueError) as error:
            raise TransportClosedError(f"{operation} failed on a closed socket") from error
        if ready_read or ready_write:
            return


def _close_socket(target: socket.socket) -> None:
    try:
        target.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass
    target.close()


class UnixFrameTransport:
    """One owned, connected, bounded Unix stream carrying protocol frames."""

    __slots__ = (
        "_closed",
        "_current_body_remaining",
        "_decoder",
        "_frame_limits",
        "_limits",
        "_peer_credentials",
        "_peer_eof",
        "_queued_frame",
        "_received_frame_bytes",
        "_sent_frame_bytes",
        "_socket",
        "_wire_buffer",
    )

    def __init__(
        self,
        connected_socket: socket.socket,
        peer: PeerCredentials,
        *,
        limits: TransportLimits,
        frame_limits: FrameLimits,
        expected_sequence: int,
        fence: SessionFence | None,
    ) -> None:
        self._socket = connected_socket
        self._peer_credentials = peer
        self._limits = limits
        self._frame_limits = frame_limits
        self._decoder = FrameDecoder(
            limits=frame_limits,
            expected_sequence=expected_sequence,
            fence=fence,
        )
        self._wire_buffer = bytearray()
        self._current_body_remaining: int | None = None
        self._queued_frame: Frame | None = None
        self._sent_frame_bytes = 0
        self._received_frame_bytes = 0
        self._peer_eof = False
        self._closed = False

    @classmethod
    def _from_verified_socket(
        cls,
        connected_socket: socket.socket,
        peer: PeerCredentials,
        *,
        limits: TransportLimits,
        frame_limits: FrameLimits,
        expected_sequence: int,
        fence: SessionFence | None,
    ) -> UnixFrameTransport:
        connected_socket.set_inheritable(False)
        connected_socket.setblocking(False)
        return cls(
            connected_socket,
            peer,
            limits=limits,
            frame_limits=frame_limits,
            expected_sequence=expected_sequence,
            fence=fence,
        )

    @classmethod
    def from_connected_socket(
        cls,
        connected_socket: socket.socket,
        *,
        expected_peer_pid: int,
        expected_peer_uid: int,
        expected_peer_gid: int | None = None,
        limits: TransportLimits = DEFAULT_TRANSPORT_LIMITS,
        frame_limits: FrameLimits = DEFAULT_FRAME_LIMITS,
        expected_sequence: int = 0,
        fence: SessionFence | None = None,
    ) -> UnixFrameTransport:
        """Consume an owned connected socket after exact peer credential validation."""

        try:
            observed = peer_credentials(connected_socket)
            _verify_peer_credentials(
                observed,
                expected_peer_pid=expected_peer_pid,
                expected_peer_uid=expected_peer_uid,
                expected_peer_gid=expected_peer_gid,
            )
            return cls._from_verified_socket(
                connected_socket,
                observed,
                limits=limits,
                frame_limits=frame_limits,
                expected_sequence=expected_sequence,
                fence=fence,
            )
        except Exception:
            connected_socket.close()
            raise

    @classmethod
    def connect(
        cls,
        path: str | os.PathLike[str],
        *,
        expected_peer_pid: int,
        expected_peer_uid: int,
        expected_peer_gid: int | None = None,
        limits: TransportLimits = DEFAULT_TRANSPORT_LIMITS,
        frame_limits: FrameLimits = DEFAULT_FRAME_LIMITS,
        expected_sequence: int = 0,
        fence: SessionFence | None = None,
        timeout_seconds: float | None = None,
    ) -> UnixFrameTransport:
        """Connect to an owner-controlled pathname and validate the listening peer."""

        _validate_expected_credentials(
            expected_peer_pid=expected_peer_pid,
            expected_peer_uid=expected_peer_uid,
            expected_peer_gid=expected_peer_gid,
        )
        socket_path = validate_socket_path(path)
        _validate_runtime_directory(socket_path.parent, expected_uid=expected_peer_uid)
        _validate_bound_socket(socket_path, expected_uid=expected_peer_uid)
        timeout = limits.io_timeout_seconds if timeout_seconds is None else timeout_seconds
        deadline = _operation_deadline(timeout)
        client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        client.set_inheritable(False)
        client.setblocking(False)
        try:
            result = client.connect_ex(os.fspath(socket_path))
            pending_errors = {
                0,
                errno.EAGAIN,
                errno.EALREADY,
                errno.EINPROGRESS,
                errno.EINTR,
                errno.EWOULDBLOCK,
            }
            if result not in pending_errors:
                raise OSError(result, os.strerror(result))
            if result != 0:
                _wait_for_socket(client, readable=False, deadline=deadline, operation="connect")
                socket_error = client.getsockopt(socket.SOL_SOCKET, socket.SO_ERROR)
                if socket_error != 0:
                    raise OSError(socket_error, os.strerror(socket_error))
            observed = peer_credentials(client)
            _verify_peer_credentials(
                observed,
                expected_peer_pid=expected_peer_pid,
                expected_peer_uid=expected_peer_uid,
                expected_peer_gid=expected_peer_gid,
            )
            return cls._from_verified_socket(
                client,
                observed,
                limits=limits,
                frame_limits=frame_limits,
                expected_sequence=expected_sequence,
                fence=fence,
            )
        except Exception:
            client.close()
            raise

    @property
    def peer(self) -> PeerCredentials:
        """Return the peer identity validated before this transport was exposed."""

        return self._peer_credentials

    @property
    def sent_frame_bytes(self) -> int:
        """Return exact encoded frame bytes successfully written to the socket."""

        return self._sent_frame_bytes

    @property
    def received_frame_bytes(self) -> int:
        """Return exact raw frame-stream bytes read from the socket."""

        return self._received_frame_bytes

    @property
    def queued_frames(self) -> int:
        """Return zero or one; decoded frame queue growth is forbidden."""

        return int(self._queued_frame is not None)

    @property
    def closed(self) -> bool:
        """Return whether local ownership of the socket has ended."""

        return self._closed

    def fileno(self) -> int:
        """Return the owned socket descriptor, or ``-1`` after close."""

        return self._socket.fileno()

    def _require_open(self) -> None:
        if self._closed:
            raise TransportClosedError("transport is closed")

    def _deadline(self, timeout_seconds: float | None) -> float:
        timeout = self._limits.io_timeout_seconds if timeout_seconds is None else timeout_seconds
        return _operation_deadline(timeout)

    def send_frame(self, frame: Frame, *, timeout_seconds: float | None = None) -> None:
        """Encode and send one complete frame under one backpressure deadline."""

        self._require_open()
        encoded = encode_frame(frame, self._frame_limits)
        if self._sent_frame_bytes + len(encoded) > self._limits.max_send_bytes:
            raise TransportLimitError("send session exceeds max_send_bytes")
        deadline = self._deadline(timeout_seconds)
        view = memoryview(encoded)
        offset = 0
        try:
            while offset < len(encoded):
                _require_live_deadline(deadline, operation="send")
                try:
                    written = self._socket.send(view[offset:])
                except (BlockingIOError, InterruptedError):
                    _wait_for_socket(
                        self._socket,
                        readable=False,
                        deadline=deadline,
                        operation="send",
                    )
                    continue
                except (BrokenPipeError, ConnectionResetError, OSError) as error:
                    raise TransportClosedError("peer disconnected during send") from error
                if written == 0:
                    raise TransportClosedError("peer disconnected during send")
                offset += written
                self._sent_frame_bytes += written
        except (TransportTimeoutError, TransportClosedError):
            self.close()
            raise

    def _receive_into_wire_buffer(self, *, deadline: float) -> None:
        _require_live_deadline(deadline, operation="receive")
        receive_budget = min(
            self._limits.max_receive_bytes,
            self._frame_limits.max_session_bytes,
        )
        remaining_budget = receive_budget - self._received_frame_bytes
        if remaining_budget <= 0:
            raise TransportLimitError("receive session exceeds max_receive_bytes")
        buffer_space = self._limits.receive_chunk_bytes - len(self._wire_buffer)
        if buffer_space <= 0:
            raise TransportLimitError("raw receive buffer exceeded receive_chunk_bytes")
        receive_size = min(buffer_space, remaining_budget)
        while True:
            try:
                chunk = self._socket.recv(receive_size)
            except (BlockingIOError, InterruptedError):
                _wait_for_socket(
                    self._socket,
                    readable=True,
                    deadline=deadline,
                    operation="receive",
                )
                continue
            except (ConnectionResetError, OSError) as error:
                raise TransportClosedError("peer disconnected during receive") from error
            break
        if not chunk:
            self._peer_eof = True
            self._finish_eof()
        self._received_frame_bytes += len(chunk)
        self._wire_buffer.extend(chunk)

    def _finish_eof(self) -> None:
        if self._wire_buffer:
            remainder = bytes(self._wire_buffer)
            self._wire_buffer.clear()
            self._decoder.feed(remainder)
        self._decoder.finish()
        raise TransportClosedError("peer closed the frame stream")

    def _queue_decoded(self, frames: tuple[Frame, ...]) -> None:
        if len(frames) != 1 or self._queued_frame is not None:
            raise ProtocolError("transport decoder violated the one-frame queue invariant")
        self._queued_frame = frames[0]

    def _pump_one_frame(self, *, deadline: float) -> None:
        while self._queued_frame is None:
            _require_live_deadline(deadline, operation="receive")
            if self._peer_eof:
                self._finish_eof()

            if self._current_body_remaining is None and len(self._wire_buffer) >= HEADER_BYTES:
                header = bytes(self._wire_buffer[:HEADER_BYTES])
                del self._wire_buffer[:HEADER_BYTES]
                metadata_length, payload_length = _LENGTHS.unpack_from(header, _LENGTHS_OFFSET)
                self._current_body_remaining = metadata_length + payload_length
                frames = self._decoder.feed(header)
                if self._current_body_remaining == 0:
                    self._current_body_remaining = None
                    self._queue_decoded(frames)
                elif frames:
                    raise ProtocolError("decoder emitted a frame before its declared body")
                continue

            if self._current_body_remaining is not None and self._wire_buffer:
                take = min(self._current_body_remaining, len(self._wire_buffer))
                body_part = bytes(self._wire_buffer[:take])
                del self._wire_buffer[:take]
                self._current_body_remaining -= take
                frames = self._decoder.feed(body_part)
                if self._current_body_remaining == 0:
                    self._current_body_remaining = None
                    self._queue_decoded(frames)
                elif frames:
                    raise ProtocolError("decoder emitted a frame before its declared body")
                continue

            self._receive_into_wire_buffer(deadline=deadline)

    def recv_frame(self, *, timeout_seconds: float | None = None) -> Frame:
        """Receive exactly one validated frame while queueing at most one decoded frame."""

        self._require_open()
        deadline = self._deadline(timeout_seconds)
        try:
            if self._queued_frame is None:
                self._pump_one_frame(deadline=deadline)
        except TransportTimeoutError:
            raise
        except (ProtocolError, TransportClosedError, TransportLimitError, ValueError):
            self.close()
            raise
        frame = self._queued_frame
        if frame is None:
            raise ProtocolError("transport failed to produce exactly one frame")
        self._queued_frame = None
        return frame

    def close(self) -> None:
        """Idempotently shutdown and close the owned connected socket."""

        if self._closed:
            return
        self._closed = True
        _close_socket(self._socket)

    def __enter__(self) -> UnixFrameTransport:
        self._require_open()
        return self

    def __exit__(
        self,
        exception_type: type[BaseException] | None,
        exception: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()


class UnixFrameListener:
    """Owned Unix listener whose socket pathname is removed by inode identity."""

    __slots__ = ("_closed", "_device", "_inode", "_owns_path", "_path", "_socket")

    def __init__(
        self,
        listening_socket: socket.socket,
        path: Path,
        *,
        device: int,
        inode: int,
    ) -> None:
        self._socket = listening_socket
        self._path = path
        self._device = device
        self._inode = inode
        self._owns_path = True
        self._closed = False

    @classmethod
    def bind(
        cls,
        runtime_directory: str | os.PathLike[str],
        socket_name: str,
        *,
        expected_uid: int | None = None,
        backlog: int = DEFAULT_SOCKET_BACKLOG,
    ) -> UnixFrameListener:
        """Create a mode-0600 listener below a validated mode-0700 directory."""

        if type(socket_name) is not str or not socket_name:
            raise SocketPathError("socket_name must be a non-empty string")
        if (
            socket_name in {".", ".."}
            or Path(socket_name).name != socket_name
            or "\0" in socket_name
        ):
            raise SocketPathError("socket_name must be one safe path component")
        if type(backlog) is not int or not 1 <= backlog <= 128:
            raise ValueError("backlog must be an integer in [1, 128]")
        owner_uid = os.geteuid() if expected_uid is None else expected_uid
        runtime_path = prepare_runtime_directory(runtime_directory, expected_uid=owner_uid)
        socket_path = validate_socket_path(runtime_path / socket_name)
        try:
            socket_path.lstat()
        except FileNotFoundError:
            pass
        except OSError as error:
            raise SocketPathError("cannot inspect prospective Unix socket path") from error
        else:
            raise SocketPathError("refusing to replace an existing socket path")

        listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        bound = False
        owned_device: int | None = None
        owned_inode: int | None = None
        try:
            listener.set_inheritable(False)
            listener.bind(os.fspath(socket_path))
            bound = True
            bound_metadata = socket_path.lstat()
            if not stat.S_ISSOCK(bound_metadata.st_mode):
                raise SocketPathError("bound Unix socket path is not a socket")
            owned_device = bound_metadata.st_dev
            owned_inode = bound_metadata.st_ino
            os.chmod(socket_path, 0o600)
            metadata = _validate_bound_socket(socket_path, expected_uid=owner_uid)
            if metadata.st_dev != owned_device or metadata.st_ino != owned_inode:
                raise SocketPathError("bound Unix socket pathname was replaced")
            listener.listen(backlog)
            listener.setblocking(False)
            return cls(
                listener,
                socket_path,
                device=metadata.st_dev,
                inode=metadata.st_ino,
            )
        except BaseException:
            try:
                listener.close()
            except BaseException:
                pass
            if owned_device is not None and owned_inode is not None:
                try:
                    _remove_owned_socket_path(
                        socket_path,
                        device=owned_device,
                        inode=owned_inode,
                    )
                except BaseException:
                    pass
            elif bound:
                # Cancellation can land after bind() but before the first inode
                # snapshot.  The mode-0700, current-user-owned runtime directory
                # makes this owner/type fallback safe for that narrow window.
                try:
                    fallback = socket_path.lstat()
                    if stat.S_ISSOCK(fallback.st_mode) and fallback.st_uid == owner_uid:
                        socket_path.unlink()
                except BaseException:
                    pass
            raise

    @property
    def socket_path(self) -> Path:
        """Return the bound pathname."""

        return self._path

    @property
    def socket_device(self) -> int:
        """Return the bound pathname's device captured before publication."""

        return self._device

    @property
    def socket_inode(self) -> int:
        """Return the bound pathname's inode captured before publication."""

        return self._inode

    @property
    def closed(self) -> bool:
        """Return whether the listening descriptor has been closed."""

        return self._closed

    @property
    def path_cleanup_complete(self) -> bool:
        """Return whether removal of the owned pathname has been proved complete."""

        return not self._owns_path

    @property
    def cleanup_complete(self) -> bool:
        """Return whether both the descriptor and owned pathname are cleaned up."""

        return self._closed and not self._owns_path

    def fileno(self) -> int:
        """Return the listener descriptor, or ``-1`` after close."""

        return self._socket.fileno()

    def accept(
        self,
        *,
        expected_peer_pid: int,
        expected_peer_uid: int,
        expected_peer_gid: int | None = None,
        limits: TransportLimits = DEFAULT_TRANSPORT_LIMITS,
        frame_limits: FrameLimits = DEFAULT_FRAME_LIMITS,
        expected_sequence: int = 0,
        fence: SessionFence | None = None,
        timeout_seconds: float | None = None,
    ) -> UnixFrameTransport:
        """Accept only the exact expected spawned peer and return an owned transport."""

        if self._closed:
            raise TransportClosedError("listener is closed")
        _validate_expected_credentials(
            expected_peer_pid=expected_peer_pid,
            expected_peer_uid=expected_peer_uid,
            expected_peer_gid=expected_peer_gid,
        )
        timeout = limits.io_timeout_seconds if timeout_seconds is None else timeout_seconds
        deadline = _operation_deadline(timeout)
        while True:
            try:
                accepted, _ = self._socket.accept()
            except (BlockingIOError, InterruptedError):
                _wait_for_socket(
                    self._socket,
                    readable=True,
                    deadline=deadline,
                    operation="accept",
                )
                continue
            except OSError as error:
                raise TransportClosedError("listener failed during accept") from error
            break
        try:
            accepted.set_inheritable(False)
            observed = peer_credentials(accepted)
            _verify_peer_credentials(
                observed,
                expected_peer_pid=expected_peer_pid,
                expected_peer_uid=expected_peer_uid,
                expected_peer_gid=expected_peer_gid,
            )
            return UnixFrameTransport._from_verified_socket(
                accepted,
                observed,
                limits=limits,
                frame_limits=frame_limits,
                expected_sequence=expected_sequence,
                fence=fence,
            )
        except BaseException:
            accepted.close()
            raise

    def accept_from_pending(
        self,
        pending_peers: Sequence[PeerCredentials],
        *,
        limits: TransportLimits = DEFAULT_TRANSPORT_LIMITS,
        frame_limits: FrameLimits = DEFAULT_FRAME_LIMITS,
        expected_sequence: int = 0,
        fence: SessionFence | None = None,
        timeout_seconds: float | None = None,
    ) -> UnixFrameTransport:
        """Accept one exact member of a bounded, closed pending-peer roster.

        The matched immutable credentials are exposed through the returned
        transport's :attr:`UnixFrameTransport.peer` property.  An outsider is
        rejected after exactly one accept; this method never skips connections.
        """

        if self._closed:
            raise TransportClosedError("listener is closed")
        roster = _validate_pending_peers(pending_peers)
        timeout = limits.io_timeout_seconds if timeout_seconds is None else timeout_seconds
        deadline = _operation_deadline(timeout)
        while True:
            try:
                accepted, _ = self._socket.accept()
            except (BlockingIOError, InterruptedError):
                _wait_for_socket(
                    self._socket,
                    readable=True,
                    deadline=deadline,
                    operation="accept",
                )
                continue
            except OSError as error:
                raise TransportClosedError("listener failed during accept") from error
            break
        try:
            accepted.set_inheritable(False)
            observed = peer_credentials(accepted)
            if observed not in roster:
                raise PeerCredentialError(
                    "peer credentials are not an exact member of pending_peers"
                )
            return UnixFrameTransport._from_verified_socket(
                accepted,
                observed,
                limits=limits,
                frame_limits=frame_limits,
                expected_sequence=expected_sequence,
                fence=fence,
            )
        except BaseException:
            accepted.close()
            raise

    def close(self) -> None:
        """Close and unlink only the exact socket inode created by this listener."""

        if not self._closed:
            try:
                self._socket.close()
            except OSError:
                pass
            self._closed = self._socket.fileno() == -1
        if not self._owns_path:
            return
        self._owns_path = not _remove_owned_socket_path(
            self._path,
            device=self._device,
            inode=self._inode,
        )

    def __enter__(self) -> UnixFrameListener:
        if self._closed:
            raise TransportClosedError("listener is closed")
        return self

    def __exit__(
        self,
        exception_type: type[BaseException] | None,
        exception: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()


__all__ = [
    "DEFAULT_SOCKET_BACKLOG",
    "DEFAULT_TRANSPORT_LIMITS",
    "MAX_UNIX_PATH_BYTES",
    "PeerCredentialError",
    "PeerCredentials",
    "RuntimeDirectoryError",
    "SocketPathError",
    "TransportClosedError",
    "TransportError",
    "TransportLimitError",
    "TransportLimits",
    "TransportTimeoutError",
    "UnixFrameListener",
    "UnixFrameTransport",
    "peer_credentials",
    "prepare_runtime_directory",
    "validate_socket_path",
]
