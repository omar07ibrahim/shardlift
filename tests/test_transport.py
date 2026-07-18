from __future__ import annotations

import multiprocessing
import os
import select
import socket
import stat
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest

import shardlift.transport as transport_module
from shardlift.protocol import (
    HEADER_BYTES,
    Envelope,
    Frame,
    FrameIntegrityError,
    MessageType,
    ProtocolError,
    SessionFence,
    encode_frame,
)
from shardlift.transport import (
    MAX_UNIX_PATH_BYTES,
    PeerCredentialError,
    PeerCredentials,
    RuntimeDirectoryError,
    SocketPathError,
    TransportClosedError,
    TransportLimitError,
    TransportLimits,
    TransportTimeoutError,
    UnixFrameListener,
    UnixFrameTransport,
    peer_credentials,
    prepare_runtime_directory,
    validate_socket_path,
)


def _frame(sequence: int = 0, payload: bytes = b"payload") -> Frame:
    return Frame(
        message_type=MessageType.GRADIENT_CHUNK,
        sequence=sequence,
        envelope=Envelope(
            run_id="a" * 64,
            session_id="b" * 32,
            membership_epoch=7,
            worker_id="worker-000",
            rank=0,
            world_size=1,
            step=19,
        ),
        payload=payload,
    )


def _identity() -> tuple[int, int, int]:
    return os.getpid(), os.geteuid(), os.getegid()


@contextmanager
def _transport_pair(
    *,
    left_limits: TransportLimits | None = None,
    right_limits: TransportLimits | None = None,
) -> Iterator[tuple[UnixFrameTransport, UnixFrameTransport]]:
    left_socket, right_socket = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    pid, uid, gid = _identity()
    left: UnixFrameTransport | None = None
    right: UnixFrameTransport | None = None
    try:
        left = UnixFrameTransport.from_connected_socket(
            left_socket,
            expected_peer_pid=pid,
            expected_peer_uid=uid,
            expected_peer_gid=gid,
            limits=TransportLimits() if left_limits is None else left_limits,
        )
        right = UnixFrameTransport.from_connected_socket(
            right_socket,
            expected_peer_pid=pid,
            expected_peer_uid=uid,
            expected_peer_gid=gid,
            limits=TransportLimits() if right_limits is None else right_limits,
        )
        yield left, right
    finally:
        if left is not None:
            left.close()
        else:
            left_socket.close()
        if right is not None:
            right.close()
        else:
            right_socket.close()


def _spawned_connector(socket_path: str) -> None:
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as child_socket:
        child_socket.connect(socket_path)
        child_socket.recv(1)


def _fd_count() -> int:
    return len(os.listdir("/proc/self/fd"))


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("max_send_bytes", 0),
        ("max_receive_bytes", True),
        ("receive_chunk_bytes", HEADER_BYTES - 1),
        ("io_timeout_seconds", 0.0),
        ("io_timeout_seconds", float("inf")),
    ],
)
def test_transport_limits_reject_invalid_bounds(field: str, value: object) -> None:
    arguments: dict[str, object] = {
        "max_send_bytes": 1024,
        "max_receive_bytes": 1024,
        "receive_chunk_bytes": HEADER_BYTES,
        "io_timeout_seconds": 1.0,
    }
    arguments[field] = value
    with pytest.raises(ValueError):
        TransportLimits(**arguments)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({"pid": 0, "uid": 0, "gid": 0}, "PID"),
        ({"pid": True, "uid": 0, "gid": 0}, "PID"),
        ({"pid": 1, "uid": -1, "gid": 0}, "UID"),
        ({"pid": 1, "uid": 0, "gid": True}, "GID"),
    ],
)
def test_peer_credentials_reject_invalid_kernel_identity(
    arguments: dict[str, object], message: str
) -> None:
    with pytest.raises(PeerCredentialError, match=message):
        PeerCredentials(**arguments)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("expected_peer_pid", 0, "expected_peer_pid"),
        ("expected_peer_pid", True, "expected_peer_pid"),
        ("expected_peer_uid", -1, "expected_peer_uid"),
        ("expected_peer_gid", False, "expected_peer_gid"),
    ],
)
def test_factory_rejects_invalid_expected_identity_and_closes_consumed_socket(
    field: str, value: object, message: str
) -> None:
    pid, uid, gid = _identity()
    arguments: dict[str, object] = {
        "expected_peer_pid": pid,
        "expected_peer_uid": uid,
        "expected_peer_gid": gid,
    }
    arguments[field] = value
    owned, peer = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        with pytest.raises(ValueError, match=message):
            UnixFrameTransport.from_connected_socket(
                owned,
                **arguments,  # type: ignore[arg-type]
            )
        assert owned.fileno() == -1
    finally:
        owned.close()
        peer.close()


def test_prepare_runtime_directory_creates_and_revalidates_private_directory(
    tmp_path: Path,
) -> None:
    runtime = tmp_path / "runtime"

    assert prepare_runtime_directory(runtime) == runtime
    assert stat.S_IMODE(runtime.stat().st_mode) == 0o700
    assert runtime.stat().st_uid == os.geteuid()
    assert prepare_runtime_directory(runtime) == runtime


def test_runtime_directory_rejects_permissions_file_symlink_and_owner_mismatch(
    tmp_path: Path,
) -> None:
    permissive = tmp_path / "permissive"
    permissive.mkdir(mode=0o700)
    permissive.chmod(0o750)
    with pytest.raises(RuntimeDirectoryError, match="0700"):
        prepare_runtime_directory(permissive)

    regular = tmp_path / "regular"
    regular.write_bytes(b"not a directory")
    with pytest.raises(RuntimeDirectoryError, match="real directory"):
        prepare_runtime_directory(regular)

    target = tmp_path / "target"
    target.mkdir(mode=0o700)
    symlink = tmp_path / "symlink"
    symlink.symlink_to(target, target_is_directory=True)
    with pytest.raises(RuntimeDirectoryError, match="symlink"):
        prepare_runtime_directory(symlink)

    with pytest.raises(RuntimeDirectoryError, match="owner mismatch"):
        prepare_runtime_directory(target, expected_uid=os.geteuid() + 1)


def test_runtime_directory_rejects_invalid_owner_missing_parent_and_inspection_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(ValueError, match="expected_uid"):
        prepare_runtime_directory(tmp_path / "bad-owner", expected_uid=True)

    with pytest.raises(RuntimeDirectoryError, match="failed to create"):
        prepare_runtime_directory(tmp_path / "missing" / "runtime")

    inaccessible = tmp_path / "inaccessible"
    inaccessible.mkdir(mode=0o700)
    original_lstat = Path.lstat

    def fail_selected_lstat(path: Path) -> os.stat_result:
        if path == inaccessible:
            raise PermissionError("injected lstat denial")
        return original_lstat(path)

    monkeypatch.setattr(Path, "lstat", fail_selected_lstat)
    with pytest.raises(RuntimeDirectoryError, match="cannot inspect"):
        prepare_runtime_directory(inaccessible)


def test_runtime_directory_removes_new_directory_when_hardening_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = tmp_path / "runtime"
    original_chmod = os.chmod

    def fail_selected_chmod(path: os.PathLike[str] | str, mode: int) -> None:
        if Path(path) == runtime:
            raise PermissionError("injected chmod denial")
        original_chmod(path, mode)

    monkeypatch.setattr(os, "chmod", fail_selected_chmod)
    with pytest.raises(PermissionError, match="injected chmod denial"):
        prepare_runtime_directory(runtime)
    assert not runtime.exists()


def test_socket_path_is_absolute_bounded_and_traversal_free(tmp_path: Path) -> None:
    valid = tmp_path / "worker.sock"
    assert validate_socket_path(valid) == valid

    with pytest.raises(SocketPathError, match="absolute"):
        validate_socket_path("relative.sock")
    with pytest.raises(SocketPathError, match="parent traversal"):
        validate_socket_path(Path("/") / "tmp" / ".." / "worker.sock")
    with pytest.raises(SocketPathError, match="NUL"):
        validate_socket_path("/tmp/worker\0.sock")
    oversized = Path("/") / ("x" * MAX_UNIX_PATH_BYTES)
    with pytest.raises(SocketPathError, match="pathname limit"):
        validate_socket_path(oversized)

    with pytest.raises(TypeError, match="string path"):
        validate_socket_path(None)  # type: ignore[arg-type]


def test_connect_rejects_missing_non_socket_wrong_mode_and_wrong_owner_paths(
    tmp_path: Path,
) -> None:
    pid, uid, gid = _identity()
    runtime = prepare_runtime_directory(tmp_path / "runtime")

    with pytest.raises(RuntimeDirectoryError, match="does not exist"):
        UnixFrameTransport.connect(
            tmp_path / "absent" / "worker.sock",
            expected_peer_pid=pid,
            expected_peer_uid=uid,
            expected_peer_gid=gid,
        )

    with pytest.raises(SocketPathError, match="does not exist"):
        UnixFrameTransport.connect(
            runtime / "missing.sock",
            expected_peer_pid=pid,
            expected_peer_uid=uid,
            expected_peer_gid=gid,
        )

    regular = runtime / "regular.sock"
    regular.write_bytes(b"not a socket")
    with pytest.raises(SocketPathError, match="not a socket"):
        UnixFrameTransport.connect(
            regular,
            expected_peer_pid=pid,
            expected_peer_uid=uid,
            expected_peer_gid=gid,
        )

    raw_listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    wrong_mode = runtime / "wrong-mode.sock"
    try:
        raw_listener.bind(str(wrong_mode))
        wrong_mode.chmod(0o660)
        with pytest.raises(SocketPathError, match="0600"):
            UnixFrameTransport.connect(
                wrong_mode,
                expected_peer_pid=pid,
                expected_peer_uid=uid,
                expected_peer_gid=gid,
            )
        with pytest.raises(SocketPathError, match="owner mismatch"):
            transport_module._validate_bound_socket(wrong_mode, expected_uid=uid + 1)
    finally:
        raw_listener.close()
        wrong_mode.unlink(missing_ok=True)


def test_socket_path_inspection_errors_are_wrapped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = prepare_runtime_directory(tmp_path / "runtime")
    socket_path = runtime / "blocked.sock"
    original_lstat = Path.lstat

    def fail_selected_lstat(path: Path) -> os.stat_result:
        if path == socket_path:
            raise PermissionError("injected lstat denial")
        return original_lstat(path)

    monkeypatch.setattr(Path, "lstat", fail_selected_lstat)
    with pytest.raises(SocketPathError, match="cannot inspect Unix socket"):
        transport_module._validate_bound_socket(socket_path, expected_uid=os.geteuid())
    with pytest.raises(SocketPathError, match="prospective Unix socket"):
        UnixFrameListener.bind(runtime, socket_path.name)


def test_listener_socket_is_private_and_close_unlinks_only_owned_inode(tmp_path: Path) -> None:
    runtime = tmp_path / "runtime"
    listener = UnixFrameListener.bind(runtime, "coordinator.sock")
    socket_path = listener.socket_path
    bound_metadata = socket_path.lstat()

    assert stat.S_ISSOCK(bound_metadata.st_mode)
    assert stat.S_IMODE(bound_metadata.st_mode) == 0o600
    assert listener.socket_device == bound_metadata.st_dev
    assert listener.socket_inode == bound_metadata.st_ino
    assert listener.fileno() >= 0
    listener.close()
    listener.close()
    assert listener.closed
    assert listener.path_cleanup_complete
    assert listener.cleanup_complete
    assert listener.fileno() == -1
    assert listener.socket_device == bound_metadata.st_dev
    assert listener.socket_inode == bound_metadata.st_ino
    assert not socket_path.exists()

    replacement_listener = UnixFrameListener.bind(runtime, "replacement.sock")
    replacement_path = replacement_listener.socket_path
    replacement_path.unlink()
    replacement_path.write_bytes(b"user replacement")
    replacement_listener.close()
    assert replacement_listener.cleanup_complete
    assert replacement_path.read_bytes() == b"user replacement"


def test_listener_refuses_existing_path_and_unsafe_name(tmp_path: Path) -> None:
    runtime = prepare_runtime_directory(tmp_path / "runtime")
    occupied = runtime / "occupied.sock"
    occupied.write_bytes(b"do not replace")
    with pytest.raises(SocketPathError, match="replace"):
        UnixFrameListener.bind(runtime, occupied.name)
    assert occupied.read_bytes() == b"do not replace"

    for unsafe in ("", ".", "..", "nested/socket", "bad\0name"):
        with pytest.raises(SocketPathError):
            UnixFrameListener.bind(runtime, unsafe)

    for invalid_backlog in (True, 0, 129):
        with pytest.raises(ValueError, match="backlog"):
            UnixFrameListener.bind(runtime, "backlog.sock", backlog=invalid_backlog)


def test_listener_bind_failure_after_socket_creation_removes_owned_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = prepare_runtime_directory(tmp_path / "runtime")
    socket_path = runtime / "cleanup.sock"
    original_chmod = os.chmod

    def fail_socket_chmod(path: os.PathLike[str] | str, mode: int) -> None:
        if Path(path) == socket_path:
            raise PermissionError("injected socket chmod denial")
        original_chmod(path, mode)

    monkeypatch.setattr(os, "chmod", fail_socket_chmod)
    with pytest.raises(PermissionError, match="socket chmod denial"):
        UnixFrameListener.bind(runtime, socket_path.name)
    assert not socket_path.exists()


def test_listener_bind_base_exception_closes_descriptor_and_removes_owned_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = prepare_runtime_directory(tmp_path / "runtime")
    socket_path = runtime / "cancelled.sock"
    original_chmod = os.chmod
    descriptors_before = _fd_count()

    def interrupt_socket_chmod(path: os.PathLike[str] | str, mode: int) -> None:
        if Path(path) == socket_path:
            raise KeyboardInterrupt("injected bind cancellation")
        original_chmod(path, mode)

    monkeypatch.setattr(os, "chmod", interrupt_socket_chmod)
    with pytest.raises(KeyboardInterrupt, match="bind cancellation"):
        UnixFrameListener.bind(runtime, socket_path.name)

    assert _fd_count() == descriptors_before
    assert not socket_path.exists()


def test_listener_bind_cancellation_before_inode_snapshot_removes_bound_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = prepare_runtime_directory(tmp_path / "runtime")
    socket_path = runtime / "pre-snapshot-cancel.sock"
    original_lstat = Path.lstat
    selected_calls = 0
    descriptors_before = _fd_count()

    def interrupt_first_bound_lstat(path: Path) -> os.stat_result:
        nonlocal selected_calls
        if path == socket_path and selected_calls == 0:
            selected_calls += 1
            raise KeyboardInterrupt("injected pre-snapshot cancellation")
        return original_lstat(path)

    monkeypatch.setattr(Path, "lstat", interrupt_first_bound_lstat)
    with pytest.raises(KeyboardInterrupt, match="pre-snapshot cancellation"):
        UnixFrameListener.bind(runtime, socket_path.name)

    assert selected_calls == 1
    assert _fd_count() == descriptors_before
    assert not socket_path.exists()


def test_listener_close_tolerates_path_already_removed(tmp_path: Path) -> None:
    listener = UnixFrameListener.bind(tmp_path / "runtime", "removed.sock")
    socket_path = listener.socket_path
    socket_path.unlink()
    listener.close()
    assert listener.closed
    assert not socket_path.exists()


def test_listener_close_leaves_path_untouched_when_inode_cannot_be_verified(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    listener = UnixFrameListener.bind(tmp_path / "runtime", "uninspectable.sock")
    socket_path = listener.socket_path
    original_lstat = Path.lstat

    def fail_selected_lstat(path: Path) -> os.stat_result:
        if path == socket_path:
            raise PermissionError("injected teardown lstat denial")
        return original_lstat(path)

    monkeypatch.setattr(Path, "lstat", fail_selected_lstat)
    listener.close()
    assert listener.closed
    first_path_cleanup_complete = listener.path_cleanup_complete
    assert not first_path_cleanup_complete
    first_cleanup_complete = listener.cleanup_complete
    assert not first_cleanup_complete

    monkeypatch.undo()
    listener.close()
    assert listener.path_cleanup_complete
    retried_cleanup_complete = listener.cleanup_complete
    assert retried_cleanup_complete
    assert not socket_path.exists()


def test_listener_close_retries_failed_owned_inode_unlink(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    listener = UnixFrameListener.bind(tmp_path / "runtime", "unlink-retry.sock")
    socket_path = listener.socket_path
    original_unlink = Path.unlink
    unlink_attempts = 0

    def fail_first_selected_unlink(path: Path, missing_ok: bool = False) -> None:
        nonlocal unlink_attempts
        if path == socket_path and unlink_attempts == 0:
            unlink_attempts += 1
            raise PermissionError("injected unlink denial")
        original_unlink(path, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", fail_first_selected_unlink)
    listener.close()
    assert listener.closed
    first_path_cleanup_complete = listener.path_cleanup_complete
    assert not first_path_cleanup_complete
    first_cleanup_complete = listener.cleanup_complete
    assert not first_cleanup_complete
    assert stat.S_ISSOCK(socket_path.lstat().st_mode)

    listener.close()
    assert unlink_attempts == 1
    retried_cleanup_complete = listener.cleanup_complete
    assert retried_cleanup_complete
    assert not socket_path.exists()


def test_connect_refusal_closes_temporary_client_without_replacing_socket(
    tmp_path: Path,
) -> None:
    pid, uid, gid = _identity()
    runtime = prepare_runtime_directory(tmp_path / "runtime")
    socket_path = runtime / "not-listening.sock"
    raw_socket = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    raw_socket.bind(str(socket_path))
    socket_path.chmod(0o600)
    before = _fd_count()
    try:
        with pytest.raises(OSError):
            UnixFrameTransport.connect(
                socket_path,
                expected_peer_pid=pid,
                expected_peer_uid=uid,
                expected_peer_gid=gid,
                timeout_seconds=1.0,
            )
        assert _fd_count() == before
        assert stat.S_ISSOCK(socket_path.lstat().st_mode)
    finally:
        raw_socket.close()
        socket_path.unlink(missing_ok=True)


def test_listener_and_client_validate_real_peer_credentials_and_exchange_frame(
    tmp_path: Path,
) -> None:
    pid, uid, gid = _identity()
    value = _frame(payload=b"real-listener")
    with UnixFrameListener.bind(tmp_path / "runtime", "worker.sock") as listener:
        with UnixFrameTransport.connect(
            listener.socket_path,
            expected_peer_pid=pid,
            expected_peer_uid=uid,
            expected_peer_gid=gid,
        ) as client:
            with listener.accept(
                expected_peer_pid=pid,
                expected_peer_uid=uid,
                expected_peer_gid=gid,
            ) as server:
                assert client.peer.pid == pid
                assert client.peer.uid == uid
                assert server.peer.pid == pid
                assert server.peer.uid == uid
                assert not os.get_inheritable(client.fileno())
                client.send_frame(value)
                assert server.recv_frame() == value
                encoded_length = len(encode_frame(value))
                assert client.sent_frame_bytes == encoded_length
                assert server.received_frame_bytes == encoded_length


def test_listener_accept_validates_actual_spawned_pid(tmp_path: Path) -> None:
    runtime = tmp_path / "runtime"
    uid = os.geteuid()
    context = multiprocessing.get_context("fork")
    with UnixFrameListener.bind(runtime, "spawned.sock") as listener:
        child = context.Process(target=_spawned_connector, args=(str(listener.socket_path),))
        child.start()
        assert child.pid is not None
        with listener.accept(
            expected_peer_pid=child.pid,
            expected_peer_uid=uid,
            timeout_seconds=2.0,
        ) as accepted:
            assert accepted.peer.pid == child.pid
            assert accepted.peer.uid == uid
        child.join(timeout=2.0)
        assert not child.is_alive()
        assert child.exitcode == 0


def test_accept_from_pending_matches_reversed_roster_before_framing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pid, uid, gid = _identity()
    first = PeerCredentials(pid=pid + 100_000, uid=uid, gid=gid)
    second = PeerCredentials(pid=pid + 200_000, uid=uid, gid=gid)
    value = _frame(sequence=7, payload=b"pending-roster")
    fence = SessionFence(
        run_id=value.envelope.run_id,
        session_id=value.envelope.session_id,
        membership_epoch=value.envelope.membership_epoch,
        world_size=value.envelope.world_size,
    )
    limits = TransportLimits(
        max_send_bytes=4096,
        max_receive_bytes=4096,
        receive_chunk_bytes=HEADER_BYTES,
        io_timeout_seconds=1.0,
    )

    with UnixFrameListener.bind(tmp_path / "runtime", "pending.sock") as listener:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
            client.connect(str(listener.socket_path))
            monkeypatch.setattr(transport_module, "peer_credentials", lambda accepted: second)
            with listener.accept_from_pending(
                (first, second),
                limits=limits,
                expected_sequence=7,
                fence=fence,
            ) as accepted:
                assert accepted.peer == second
                assert not os.get_inheritable(accepted.fileno())
                client.sendall(encode_frame(value))
                assert accepted.recv_frame() == value


def test_accept_from_pending_reads_real_peer_credentials_from_sequence(
    tmp_path: Path,
) -> None:
    pid, uid, gid = _identity()
    expected = PeerCredentials(pid=pid, uid=uid, gid=gid)
    with UnixFrameListener.bind(tmp_path / "runtime", "real-pending.sock") as listener:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
            client.connect(str(listener.socket_path))
            with listener.accept_from_pending([expected]) as accepted:
                assert accepted.peer == expected


def test_accept_from_pending_rejects_one_outsider_fail_closed(tmp_path: Path) -> None:
    pid, uid, gid = _identity()
    pending = (PeerCredentials(pid=pid + 100_000, uid=uid, gid=gid),)
    with UnixFrameListener.bind(tmp_path / "runtime", "outsider.sock") as listener:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
            client.connect(str(listener.socket_path))
            descriptors_before = _fd_count()
            with pytest.raises(PeerCredentialError, match="exact member"):
                listener.accept_from_pending(pending)
            assert _fd_count() == descriptors_before
            client.settimeout(1.0)
            assert client.recv(1) == b""


def test_accept_from_pending_rejects_reconnected_peer_not_remaining(
    tmp_path: Path,
) -> None:
    pid, uid, gid = _identity()
    expected = PeerCredentials(pid=pid, uid=uid, gid=gid)
    other = PeerCredentials(pid=pid + 100_000, uid=uid, gid=gid)
    with UnixFrameListener.bind(tmp_path / "runtime", "reconnected.sock") as listener:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as first_client:
            first_client.connect(str(listener.socket_path))
            listener.accept_from_pending((expected,)).close()

        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as duplicate_client:
            duplicate_client.connect(str(listener.socket_path))
            with pytest.raises(PeerCredentialError, match="exact member"):
                listener.accept_from_pending((other,))
            duplicate_client.settimeout(1.0)
            assert duplicate_client.recv(1) == b""


@pytest.mark.parametrize("pending", [None, object(), {"not-a-sequence"}, "peer", b"peer"])
def test_accept_from_pending_rejects_non_sequence_rosters(tmp_path: Path, pending: object) -> None:
    with UnixFrameListener.bind(tmp_path / "runtime", "bad-type.sock") as listener:
        with pytest.raises(TypeError, match="sequence"):
            listener.accept_from_pending(pending)  # type: ignore[arg-type]


def test_accept_from_pending_rejects_non_exact_peer_entries(tmp_path: Path) -> None:
    class DerivedPeerCredentials(PeerCredentials):
        pass

    pid, uid, gid = _identity()
    derived = DerivedPeerCredentials(pid=pid, uid=uid, gid=gid)
    with UnixFrameListener.bind(tmp_path / "runtime", "bad-entry.sock") as listener:
        for pending in ((object(),), (derived,)):
            with pytest.raises(TypeError, match="exact PeerCredentials"):
                listener.accept_from_pending(pending)  # type: ignore[arg-type]


def test_accept_from_pending_rejects_empty_oversize_and_duplicate_rosters(
    tmp_path: Path,
) -> None:
    pid, uid, gid = _identity()
    oversized = tuple(PeerCredentials(pid=pid + index + 1, uid=uid, gid=gid) for index in range(13))
    duplicate_pid = (
        PeerCredentials(pid=pid + 1, uid=uid, gid=gid),
        PeerCredentials(pid=pid + 1, uid=uid + 1, gid=gid + 1),
    )
    with UnixFrameListener.bind(tmp_path / "runtime", "bad-size.sock") as listener:
        with pytest.raises(ValueError, match="must not be empty"):
            listener.accept_from_pending(())
        with pytest.raises(ValueError, match="must not be empty"):
            listener.accept_from_pending([])
        with pytest.raises(ValueError, match="more than 12"):
            listener.accept_from_pending(oversized)
        with pytest.raises(ValueError, match="unique PIDs"):
            listener.accept_from_pending(duplicate_pid)


def test_wrong_pid_is_rejected_before_accept_returns_and_fd_is_closed(tmp_path: Path) -> None:
    pid, uid, _ = _identity()
    with UnixFrameListener.bind(tmp_path / "runtime", "wrong.sock") as listener:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
            client.connect(str(listener.socket_path))
            with pytest.raises(PeerCredentialError, match="PID mismatch"):
                listener.accept(
                    expected_peer_pid=pid + 100_000,
                    expected_peer_uid=uid,
                )
            client.settimeout(1.0)
            assert client.recv(1) == b""


def test_accept_base_exception_closes_the_consumed_connection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pid, uid, gid = _identity()
    with UnixFrameListener.bind(tmp_path / "runtime", "cancel-accept.sock") as listener:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
            client.connect(str(listener.socket_path))
            descriptors_before = _fd_count()

            def interrupt_peer_credentials(accepted: socket.socket) -> PeerCredentials:
                del accepted
                raise KeyboardInterrupt("injected accept cancellation")

            monkeypatch.setattr(
                transport_module,
                "peer_credentials",
                interrupt_peer_credentials,
            )
            with pytest.raises(KeyboardInterrupt, match="accept cancellation"):
                listener.accept(
                    expected_peer_pid=pid,
                    expected_peer_uid=uid,
                    expected_peer_gid=gid,
                )

            assert _fd_count() == descriptors_before
            client.settimeout(1.0)
            assert client.recv(1) == b""


def test_socketpair_peer_credentials_and_factory_mismatch_close_consumed_fd() -> None:
    pid, uid, gid = _identity()
    left, right = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    assert peer_credentials(left).pid == pid
    assert peer_credentials(left).uid == uid
    assert peer_credentials(left).gid == gid

    with pytest.raises(PeerCredentialError, match="UID mismatch"):
        UnixFrameTransport.from_connected_socket(
            left,
            expected_peer_pid=pid,
            expected_peer_uid=uid + 1,
        )
    assert left.fileno() == -1
    right.close()


def test_factory_rejects_gid_mismatch_and_closes_consumed_fd() -> None:
    pid, uid, gid = _identity()
    left, right = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        with pytest.raises(PeerCredentialError, match="GID mismatch"):
            UnixFrameTransport.from_connected_socket(
                left,
                expected_peer_pid=pid,
                expected_peer_uid=uid,
                expected_peer_gid=gid + 1,
            )
        assert left.fileno() == -1
    finally:
        left.close()
        right.close()


def test_peer_credentials_reject_non_socket_non_unix_and_datagram_inputs() -> None:
    with pytest.raises(TypeError, match=r"socket\.socket"):
        peer_credentials(object())  # type: ignore[arg-type]

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as internet_socket:
        with pytest.raises(PeerCredentialError, match="AF_UNIX"):
            peer_credentials(internet_socket)

    with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as datagram_socket:
        with pytest.raises(PeerCredentialError, match="SOCK_STREAM"):
            peer_credentials(datagram_socket)


def test_peer_credentials_reject_platform_and_kernel_read_failures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    left, right = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        monkeypatch.delattr(socket, "SO_PEERCRED")
        with pytest.raises(PeerCredentialError, match="unavailable"):
            peer_credentials(left)
    finally:
        left.close()
        right.close()

    class InspectFailureSocket(socket.socket):
        def getsockopt(  # type: ignore[override]
            self, level: int, option: int, buffer_length: int = 0
        ) -> int | bytes:
            raise OSError("injected getsockopt failure")

    with InspectFailureSocket(socket.AF_UNIX, socket.SOCK_STREAM) as inspect_failure:
        with pytest.raises(PeerCredentialError, match="inspect peer socket type"):
            peer_credentials(inspect_failure)


@pytest.mark.parametrize("failure", ["read", "short"])
def test_peer_credentials_reject_bad_struct_ucred(failure: str) -> None:
    class BadPeerCredentialSocket(socket.socket):
        def getsockopt(  # type: ignore[override]
            self, level: int, option: int, buffer_length: int = 0
        ) -> int | bytes:
            if option == socket.SO_TYPE:
                return super().getsockopt(level, option)
            if failure == "read":
                raise OSError("injected SO_PEERCRED failure")
            return b"short"

    owned, peer = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    injected = BadPeerCredentialSocket(fileno=owned.detach())
    try:
        match = "read SO_PEERCRED" if failure == "read" else "invalid struct ucred"
        with pytest.raises(PeerCredentialError, match=match):
            peer_credentials(injected)
    finally:
        injected.close()
        peer.close()


def test_fragmented_and_coalesced_real_streams_decode_exactly_once() -> None:
    pid, uid, gid = _identity()
    raw_sender, receiving_socket = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    limits = TransportLimits(receive_chunk_bytes=HEADER_BYTES)
    receiver = UnixFrameTransport.from_connected_socket(
        receiving_socket,
        expected_peer_pid=pid,
        expected_peer_uid=uid,
        expected_peer_gid=gid,
        limits=limits,
    )
    try:
        fragmented = _frame(payload=b"x" * 1024)
        raw_sender.sendall(encode_frame(fragmented))
        assert receiver.recv_frame() == fragmented

        first = _frame(sequence=1, payload=b"first")
        second = _frame(sequence=2, payload=b"second")
        coalesced = encode_frame(first) + encode_frame(second)
        raw_sender.sendall(coalesced)
        assert receiver.recv_frame() == first
        assert receiver.queued_frames == 0
        assert receiver.recv_frame() == second
        assert receiver.received_frame_bytes == len(encode_frame(fragmented)) + len(coalesced)
    finally:
        receiver.close()
        raw_sender.close()


def test_operation_deadlines_reject_invalid_override_without_closing_transport() -> None:
    with _transport_pair() as (_, receiver):
        for invalid in (True, float("nan"), float("inf"), 0.0):
            with pytest.raises(ValueError, match="finite and positive"):
                receiver.recv_frame(timeout_seconds=invalid)
            assert not receiver.closed


def test_wait_for_socket_retries_interrupt_and_wraps_invalid_descriptor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    left, right = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    calls = 0

    def interrupt_once(
        read: list[socket.socket],
        write: list[socket.socket],
        exceptional: list[socket.socket],
        timeout: float,
    ) -> tuple[list[socket.socket], list[socket.socket], list[socket.socket]]:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise InterruptedError
        del read, exceptional, timeout
        return [], write, []

    try:
        monkeypatch.setattr(select, "select", interrupt_once)
        transport_module._wait_for_socket(
            left,
            readable=False,
            deadline=time.monotonic() + 1.0,
            operation="send",
        )
        assert calls == 2

        def fail_select(
            read: list[socket.socket],
            write: list[socket.socket],
            exceptional: list[socket.socket],
            timeout: float,
        ) -> tuple[list[socket.socket], list[socket.socket], list[socket.socket]]:
            del read, write, exceptional, timeout
            raise ValueError("injected invalid descriptor")

        monkeypatch.setattr(select, "select", fail_select)
        with pytest.raises(TransportClosedError, match="closed socket"):
            transport_module._wait_for_socket(
                left,
                readable=True,
                deadline=time.monotonic() + 1.0,
                operation="receive",
            )
    finally:
        left.close()
        right.close()


def test_expired_deadline_and_unconnected_close_fail_cleanly() -> None:
    with pytest.raises(TransportTimeoutError, match="send timed out"):
        transport_module._require_live_deadline(time.monotonic() - 1.0, operation="send")

    unconnected = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    transport_module._close_socket(unconnected)
    assert unconnected.fileno() == -1

    already_closed = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    already_closed.close()
    transport_module._close_socket(already_closed)
    assert already_closed.fileno() == -1


def test_send_recovers_from_real_backpressure_before_deadline() -> None:
    pid, uid, gid = _identity()
    sending_socket, receiving_socket = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    sending_socket.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 1024)
    sender = UnixFrameTransport.from_connected_socket(
        sending_socket,
        expected_peer_pid=pid,
        expected_peer_uid=uid,
        expected_peer_gid=gid,
    )
    value = _frame(payload=b"x" * 32_768)
    encoded = encode_frame(value)
    received = bytearray()

    def delayed_drain() -> None:
        time.sleep(0.02)
        while len(received) < len(encoded):
            chunk = receiving_socket.recv(16 * 1024)
            if not chunk:
                return
            received.extend(chunk)

    drain = threading.Thread(target=delayed_drain)
    drain.start()
    try:
        sender.send_frame(value, timeout_seconds=2.0)
        drain.join(timeout=2.0)
        assert not drain.is_alive()
        assert bytes(received) == encoded
        assert sender.sent_frame_bytes == len(encoded)
    finally:
        sender.close()
        receiving_socket.close()
        drain.join(timeout=2.0)


def test_send_disconnect_is_fail_closed() -> None:
    with _transport_pair() as (sender, peer):
        peer.close()
        with pytest.raises(TransportClosedError, match="disconnected during send"):
            sender.send_frame(_frame(payload=b"x" * 4096), timeout_seconds=1.0)
        assert sender.closed


def test_zero_byte_send_is_treated_as_disconnect_and_poisoned_stream_is_closed() -> None:
    class ZeroSendSocket(socket.socket):
        def send(  # type: ignore[override]
            self, data: bytes | bytearray | memoryview, flags: int = 0
        ) -> int:
            del data, flags
            return 0

    pid, uid, gid = _identity()
    owned, peer = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    injected = ZeroSendSocket(fileno=owned.detach())
    sender = UnixFrameTransport.from_connected_socket(
        injected,
        expected_peer_pid=pid,
        expected_peer_uid=uid,
        expected_peer_gid=gid,
    )
    try:
        with pytest.raises(TransportClosedError, match="disconnected during send"):
            sender.send_frame(_frame())
        assert sender.closed
        assert sender.sent_frame_bytes == 0
    finally:
        sender.close()
        peer.close()


def test_receive_waits_for_delayed_frame_and_resumes_after_readable_signal() -> None:
    with _transport_pair() as (sender, receiver):
        value = _frame(payload=b"delayed")

        def delayed_send() -> None:
            time.sleep(0.02)
            sender.send_frame(value)

        sending = threading.Thread(target=delayed_send)
        sending.start()
        try:
            assert receiver.recv_frame(timeout_seconds=1.0) == value
        finally:
            sending.join(timeout=1.0)
        assert not sending.is_alive()


def test_receive_connection_reset_is_fail_closed() -> None:
    class ResetRecvSocket(socket.socket):
        def recv(self, buffer_size: int, flags: int = 0) -> bytes:
            del buffer_size, flags
            raise ConnectionResetError("injected reset")

    pid, uid, gid = _identity()
    owned, peer = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    injected = ResetRecvSocket(fileno=owned.detach())
    receiver = UnixFrameTransport.from_connected_socket(
        injected,
        expected_peer_pid=pid,
        expected_peer_uid=uid,
        expected_peer_gid=gid,
    )
    try:
        with pytest.raises(TransportClosedError, match="disconnected during receive"):
            receiver.recv_frame(timeout_seconds=1.0)
        assert receiver.closed
        assert receiver.received_frame_bytes == 0
    finally:
        receiver.close()
        peer.close()


def test_partial_header_eof_is_rejected_and_closes_transport() -> None:
    pid, uid, gid = _identity()
    raw_sender, receiving_socket = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    receiver = UnixFrameTransport.from_connected_socket(
        receiving_socket,
        expected_peer_pid=pid,
        expected_peer_uid=uid,
        expected_peer_gid=gid,
    )
    raw_sender.sendall(encode_frame(_frame())[: HEADER_BYTES - 1])
    raw_sender.close()
    with pytest.raises(FrameIntegrityError, match="truncated"):
        receiver.recv_frame(timeout_seconds=1.0)
    assert receiver.closed


def test_decoder_queue_invariant_rejects_zero_or_multiple_pending_frames() -> None:
    with _transport_pair() as (_, receiver):
        with pytest.raises(ProtocolError, match="one-frame queue invariant"):
            receiver._queue_decoded(())

        receiver._queue_decoded((_frame(),))
        assert receiver.queued_frames == 1
        with pytest.raises(ProtocolError, match="one-frame queue invariant"):
            receiver._queue_decoded((_frame(sequence=1),))


def test_receive_timeout_disconnect_and_truncation_are_distinct() -> None:
    with _transport_pair() as (sender, receiver):
        with pytest.raises(TransportTimeoutError, match="receive timed out"):
            receiver.recv_frame(timeout_seconds=0.02)
        assert not receiver.closed
        sender.close()
        with pytest.raises(TransportClosedError, match="closed the frame stream"):
            receiver.recv_frame(timeout_seconds=1.0)

    pid, uid, gid = _identity()
    raw_sender, receiving_socket = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    receiver = UnixFrameTransport.from_connected_socket(
        receiving_socket,
        expected_peer_pid=pid,
        expected_peer_uid=uid,
        expected_peer_gid=gid,
    )
    encoded = encode_frame(_frame())
    raw_sender.sendall(encoded[:-1])
    raw_sender.close()
    try:
        with pytest.raises(FrameIntegrityError, match="truncated"):
            receiver.recv_frame(timeout_seconds=1.0)
    finally:
        receiver.close()


def test_send_session_budget_accepts_exact_cap_and_rejects_cap_plus_one() -> None:
    values = (_frame(sequence=0, payload=b"bounded"), _frame(sequence=1, payload=b"bounded"))
    encoded_lengths = tuple(len(encode_frame(value)) for value in values)
    send_cap = sum(encoded_lengths)

    with _transport_pair(left_limits=TransportLimits(max_send_bytes=send_cap)) as (
        sender,
        receiver,
    ):
        for value in values:
            sender.send_frame(value)
        assert sender.sent_frame_bytes == send_cap
        assert tuple(receiver.recv_frame() for _ in values) == values

    cap_plus_one_limits = TransportLimits(max_send_bytes=send_cap - 1)
    assert sum(encoded_lengths) == cap_plus_one_limits.max_send_bytes + 1
    with _transport_pair(left_limits=cap_plus_one_limits) as (sender, _):
        sender.send_frame(values[0])
        with pytest.raises(TransportLimitError, match="max_send_bytes"):
            sender.send_frame(values[1])
        assert sender.sent_frame_bytes == encoded_lengths[0]


def test_receive_session_budget_accepts_exact_cap_and_rejects_cap_plus_one() -> None:
    values = (_frame(sequence=0, payload=b"bounded"), _frame(sequence=1, payload=b"bounded"))
    encoded_lengths = tuple(len(encode_frame(value)) for value in values)
    receive_cap = sum(encoded_lengths)

    with _transport_pair(right_limits=TransportLimits(max_receive_bytes=receive_cap)) as (
        sender,
        receiver,
    ):
        for value in values:
            sender.send_frame(value)
        assert tuple(receiver.recv_frame() for _ in values) == values
        assert receiver.received_frame_bytes == receive_cap

    cap_plus_one_limits = TransportLimits(max_receive_bytes=receive_cap - 1)
    assert sum(encoded_lengths) == cap_plus_one_limits.max_receive_bytes + 1
    with _transport_pair(right_limits=cap_plus_one_limits) as (sender, receiver):
        for value in values:
            sender.send_frame(value)
        assert receiver.recv_frame() == values[0]
        with pytest.raises(TransportLimitError, match="max_receive_bytes"):
            receiver.recv_frame(timeout_seconds=1.0)
        assert receiver.received_frame_bytes == cap_plus_one_limits.max_receive_bytes


def test_send_all_honors_backpressure_deadline_and_counts_partial_bytes() -> None:
    pid, uid, gid = _identity()
    sending_socket, blocked_peer = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    sending_socket.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 1024)
    limits = TransportLimits(io_timeout_seconds=0.02)
    sender = UnixFrameTransport.from_connected_socket(
        sending_socket,
        expected_peer_pid=pid,
        expected_peer_uid=uid,
        expected_peer_gid=gid,
        limits=limits,
    )
    value = _frame(payload=b"x" * 32_768)
    try:
        with pytest.raises(TransportTimeoutError, match="send timed out"):
            sender.send_frame(value)
        assert 0 < sender.sent_frame_bytes < len(encode_frame(value))
    finally:
        sender.close()
        blocked_peer.close()


def test_graceful_close_is_idempotent_and_operations_fail_after_close() -> None:
    with _transport_pair() as (left, right):
        left.close()
        left.close()
        assert left.closed
        assert left.fileno() == -1
        with pytest.raises(TransportClosedError, match="closed"):
            left.send_frame(_frame())
        with pytest.raises(TransportClosedError, match="closed"):
            left.recv_frame()
        with pytest.raises(TransportClosedError):
            left.__enter__()
        with pytest.raises(TransportClosedError):
            right.recv_frame(timeout_seconds=1.0)


def test_listener_accept_timeout_and_closed_listener_fail_cleanly(tmp_path: Path) -> None:
    listener = UnixFrameListener.bind(tmp_path / "runtime", "timeout.sock")
    pid, uid, _ = _identity()
    with pytest.raises(TransportTimeoutError, match="accept timed out"):
        listener.accept(
            expected_peer_pid=pid,
            expected_peer_uid=uid,
            timeout_seconds=0.02,
        )
    listener.close()
    with pytest.raises(TransportClosedError, match="listener is closed"):
        listener.accept(expected_peer_pid=pid, expected_peer_uid=uid)
    with pytest.raises(TransportClosedError):
        listener.__enter__()


def test_listener_accept_wraps_descriptor_failure_and_close_still_cleans_path(
    tmp_path: Path,
) -> None:
    listener = UnixFrameListener.bind(tmp_path / "runtime", "descriptor.sock")
    socket_path = listener.socket_path
    pid, uid, _ = _identity()
    listener._socket.close()
    with pytest.raises(TransportClosedError, match="listener failed during accept"):
        listener.accept(
            expected_peer_pid=pid,
            expected_peer_uid=uid,
            timeout_seconds=1.0,
        )
    listener.close()
    assert not socket_path.exists()


def test_transport_lifecycle_leaves_no_fd_or_socket_path_leak(tmp_path: Path) -> None:
    before = _fd_count()
    pid, uid, gid = _identity()
    for _ in range(20):
        left_socket, right_socket = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
        left = UnixFrameTransport.from_connected_socket(
            left_socket,
            expected_peer_pid=pid,
            expected_peer_uid=uid,
            expected_peer_gid=gid,
        )
        right = UnixFrameTransport.from_connected_socket(
            right_socket,
            expected_peer_pid=pid,
            expected_peer_uid=uid,
            expected_peer_gid=gid,
        )
        left.close()
        right.close()

    runtime = tmp_path / "runtime"
    for index in range(10):
        listener = UnixFrameListener.bind(runtime, f"worker-{index}.sock")
        socket_path = listener.socket_path
        listener.close()
        assert not socket_path.exists()
    assert _fd_count() == before
