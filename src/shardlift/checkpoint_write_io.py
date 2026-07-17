"""Strict fd-relative I/O helpers for transactional checkpoint publication.

The helpers in this module deliberately do not choose checkpoint authority or
publication order.  They provide the narrow mutable filesystem surface needed
by the writer: exclusive creation, exact write loops, immutable no-replace
installation, pointer replacement, and inode-checked cleanup.
"""

from __future__ import annotations

import errno
import hmac
import os
from collections.abc import Callable
from typing import Final, Literal

from shardlift.checkpoint_fs import (
    REGULAR_FILE_MODE,
    CheckpointFilesystemError,
    CheckpointMetadataError,
    CheckpointOperationError,
    _close_fds,
    _ensure_directory_at,
    _fstat_directory,
    _fstat_regular,
    _fsync,
    _open_created_directory_at,
    _plain_fd,
    _validate_directory_metadata,
    rename_noreplace,
    validate_safe_component,
)

ImmutableInstallStatus = Literal["installed", "reused"]

_CREATE_REGULAR_FLAGS: Final = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC | os.O_NOFOLLOW
_PATH_REGULAR_FLAGS: Final = os.O_PATH | os.O_CLOEXEC | os.O_NOFOLLOW
_READ_REGULAR_FLAGS: Final = os.O_RDONLY | os.O_NONBLOCK | os.O_CLOEXEC | os.O_NOFOLLOW
_READ_CHUNK_BYTES: Final = 64 * 1024
_UNSAFE_PATH_ERRNOS: Final = frozenset((errno.ENOTDIR, errno.ELOOP, errno.ENXIO, errno.ENODEV))


class CheckpointWriteIOError(CheckpointFilesystemError):
    """Base class for writer-specific filesystem contract failures."""


class CheckpointImmutableCollisionError(CheckpointWriteIOError):
    """An immutable destination exists but is not the exact expected file."""


def _operation_error(message: str, error: OSError) -> CheckpointOperationError:
    return CheckpointOperationError(message, error_number=error.errno)


def _same_file_identity(left: os.stat_result, right: os.stat_result) -> bool:
    return (
        left.st_dev,
        left.st_ino,
        left.st_mode,
        left.st_uid,
        left.st_nlink,
        left.st_size,
    ) == (
        right.st_dev,
        right.st_ino,
        right.st_mode,
        right.st_uid,
        right.st_nlink,
        right.st_size,
    )


def _path_metadata(parent_fd: int, name: str, *, label: str) -> os.stat_result:
    try:
        return os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
    except OSError as error:
        raise _operation_error(f"cannot inspect {label} pathname", error) from error


def _unlink_if_same(
    parent_fd: int,
    name: str,
    expected: os.stat_result,
) -> None:
    try:
        current = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
        if (current.st_dev, current.st_ino) != (expected.st_dev, expected.st_ino):
            return
        os.unlink(name, dir_fd=parent_fd)
    except OSError:
        pass


def create_private_directory(
    parent_fd: int,
    name: str,
    *,
    expected_uid: int,
    root_device: int,
    label: str,
) -> int:
    """Exclusively create and pin one exact mode-0700 directory.

    ``EEXIST`` is intentionally never treated as reusable.  Transaction and
    pointer nonces must choose a fresh name instead of adopting prior state.
    """
    parent = _plain_fd(parent_fd, name="parent_fd")
    component = validate_safe_component(name)
    try:
        os.mkdir(component, 0o700, dir_fd=parent)
    except FileExistsError:
        raise
    except OSError as error:
        raise _operation_error(f"cannot create {label}", error) from error
    try:
        return _open_created_directory_at(
            parent,
            component,
            expected_uid=expected_uid,
            root_device=root_device,
        )
    except OSError as error:
        raise _operation_error(f"cannot pin {label}", error) from error


def ensure_managed_directory(
    parent_fd: int,
    name: str,
    *,
    expected_uid: int,
    root_device: int,
) -> int:
    """Create or exactly reopen one managed directory such as an object fanout."""
    return _ensure_directory_at(
        _plain_fd(parent_fd, name="parent_fd"),
        validate_safe_component(name),
        expected_uid=expected_uid,
        root_device=root_device,
    )


def create_regular_file(
    parent_fd: int,
    name: str,
    *,
    expected_uid: int,
    root_device: int,
    label: str,
) -> int:
    """Exclusively create, chmod, and validate one owned mode-0600 file."""
    parent = _plain_fd(parent_fd, name="parent_fd")
    component = validate_safe_component(name)
    try:
        file_fd = os.open(
            component,
            _CREATE_REGULAR_FLAGS,
            REGULAR_FILE_MODE,
            dir_fd=parent,
        )
    except FileExistsError:
        raise
    except OSError as error:
        raise _operation_error(f"cannot create {label}", error) from error

    initial: os.stat_result | None = None
    try:
        try:
            initial = os.fstat(file_fd)
            os.fchmod(file_fd, REGULAR_FILE_MODE)
        except OSError as error:
            raise _operation_error(f"cannot establish metadata for {label}", error) from error
        validated = _fstat_regular(
            file_fd,
            label=label,
            expected_uid=expected_uid,
            root_device=root_device,
        )
        current = _path_metadata(parent, component, label=label)
        if not _same_file_identity(validated, current):
            raise CheckpointMetadataError(f"{label} changed during creation")
    except BaseException:
        _close_fds(
            (file_fd,),
            operation=f"aborting {label} creation",
            suppress_errors=True,
        )
        if initial is not None:
            _unlink_if_same(parent, component, initial)
        raise
    return file_fd


def _write_segment(file_fd: int, view: memoryview, *, label: str) -> None:
    remaining = view
    while remaining:
        try:
            written = os.write(file_fd, remaining)
        except InterruptedError:
            continue
        except OSError as error:
            if error.errno == errno.EINTR:
                continue
            raise _operation_error(f"cannot write {label}", error) from error
        if type(written) is not int or written <= 0 or written > len(remaining):
            raise CheckpointOperationError(f"write made invalid progress for {label}")
        remaining = remaining[written:]


def _read_once(file_fd: int, size: int, *, label: str) -> bytes:
    while True:
        try:
            chunk = os.read(file_fd, size)
        except InterruptedError:
            continue
        except OSError as error:
            if error.errno == errno.EINTR:
                continue
            raise _operation_error(f"cannot read {label} for comparison", error) from error
        if type(chunk) is not bytes or len(chunk) > size:
            raise CheckpointOperationError(f"read returned invalid bytes for {label}")
        return chunk


def write_all(
    file_fd: int,
    data: bytes,
    *,
    label: str,
    after_strict_prefix: Callable[[], None] | None = None,
) -> None:
    """Write exact bytes, optionally pausing after a deterministic strict prefix."""
    descriptor = _plain_fd(file_fd, name="file_fd")
    if type(data) is not bytes:
        raise TypeError("checkpoint write data must be exact bytes")
    if after_strict_prefix is not None and len(data) < 2:
        raise ValueError("a mid-write barrier requires at least two bytes")
    if not data:
        return
    view = memoryview(data)
    if after_strict_prefix is None:
        _write_segment(descriptor, view, label=label)
        return
    split = max(1, len(data) // 2)
    _write_segment(descriptor, view[:split], label=label)
    after_strict_prefix()
    _write_segment(descriptor, view[split:], label=label)


def fsync_descriptor(file_fd: int, *, label: str) -> None:
    """Fsync one validated descriptor with the checkpoint error taxonomy."""
    _fsync(_plain_fd(file_fd, name="file_fd"), label=label)


def close_descriptor(file_fd: int, *, operation: str, suppress_errors: bool = False) -> None:
    """Close one owned descriptor exactly once."""
    _close_fds(
        (_plain_fd(file_fd, name="file_fd"),),
        operation=operation,
        suppress_errors=suppress_errors,
    )


def _open_exact_regular(
    parent_fd: int,
    name: str,
    *,
    expected_uid: int,
    root_device: int,
    label: str,
    missing_ok: bool,
) -> tuple[int, os.stat_result] | None:
    component = validate_safe_component(name)
    try:
        path_fd = os.open(component, _PATH_REGULAR_FLAGS, dir_fd=parent_fd)
    except FileNotFoundError:
        if missing_ok:
            return None
        raise CheckpointImmutableCollisionError(f"{label} is missing") from None
    except OSError as error:
        if error.errno in _UNSAFE_PATH_ERRNOS:
            raise CheckpointImmutableCollisionError(f"{label} pathname is unsafe") from error
        raise _operation_error(f"cannot inspect {label}", error) from error
    try:
        try:
            metadata = _fstat_regular(
                path_fd,
                label=label,
                expected_uid=expected_uid,
                root_device=root_device,
            )
        except CheckpointMetadataError as error:
            raise CheckpointImmutableCollisionError(f"{label} metadata differs") from error
    except BaseException:
        _close_fds(
            (path_fd,),
            operation=f"rejecting {label}",
            suppress_errors=True,
        )
        raise
    return path_fd, metadata


def exact_regular_exists(
    parent_fd: int,
    name: str,
    expected: bytes,
    *,
    expected_uid: int,
    root_device: int,
    label: str,
    missing_ok: bool = False,
) -> bool:
    """Prove one installed regular file has exact metadata, identity, and bytes."""
    parent = _plain_fd(parent_fd, name="parent_fd")
    if type(expected) is not bytes:
        raise TypeError("expected immutable content must be exact bytes")
    opened = _open_exact_regular(
        parent,
        name,
        expected_uid=expected_uid,
        root_device=root_device,
        label=label,
        missing_ok=missing_ok,
    )
    if opened is None:
        return False
    path_fd, path_metadata = opened
    file_fd = -1
    try:
        if path_metadata.st_size != len(expected):
            raise CheckpointImmutableCollisionError(f"{label} size differs")
        try:
            file_fd = os.open(
                validate_safe_component(name),
                _READ_REGULAR_FLAGS,
                dir_fd=parent,
            )
        except OSError as error:
            if error.errno in _UNSAFE_PATH_ERRNOS or error.errno == errno.ENOENT:
                raise CheckpointImmutableCollisionError(
                    f"{label} changed after metadata preflight"
                ) from error
            raise _operation_error(f"cannot open {label} for comparison", error) from error
        try:
            before = _fstat_regular(
                file_fd,
                label=label,
                expected_uid=expected_uid,
                root_device=root_device,
            )
        except CheckpointMetadataError as error:
            raise CheckpointImmutableCollisionError(f"{label} metadata differs") from error
        if not _same_file_identity(path_metadata, before):
            raise CheckpointImmutableCollisionError(f"{label} changed after metadata preflight")
        chunks: list[bytes] = []
        remaining = len(expected)
        while remaining:
            chunk = _read_once(
                file_fd,
                min(remaining, _READ_CHUNK_BYTES),
                label=label,
            )
            if not chunk:
                raise CheckpointImmutableCollisionError(f"{label} is truncated")
            chunks.append(chunk)
            remaining -= len(chunk)
        trailing = _read_once(file_fd, 1, label=label)
        if trailing:
            raise CheckpointImmutableCollisionError(f"{label} has trailing bytes")
        try:
            after = _fstat_regular(
                file_fd,
                label=label,
                expected_uid=expected_uid,
                root_device=root_device,
            )
        except CheckpointMetadataError as error:
            raise CheckpointImmutableCollisionError(f"{label} metadata differs") from error
        if not _same_file_identity(before, after):
            raise CheckpointImmutableCollisionError(f"{label} changed while being read")
        final_path = _path_metadata(parent, validate_safe_component(name), label=label)
        if not _same_file_identity(after, final_path):
            raise CheckpointImmutableCollisionError(f"{label} pathname changed while being read")
        if not hmac.compare_digest(b"".join(chunks), expected):
            raise CheckpointImmutableCollisionError(f"{label} bytes differ")
    except BaseException:
        _close_fds(
            (file_fd, path_fd),
            operation=f"aborting {label} comparison",
            suppress_errors=True,
        )
        raise
    _close_fds(
        (file_fd, path_fd),
        operation=f"comparing {label}",
        suppress_errors=False,
    )
    return True


def unlink_regular(
    parent_fd: int,
    name: str,
    *,
    expected_uid: int,
    root_device: int,
    label: str,
    missing_ok: bool = False,
) -> bool:
    """Unlink one exact managed regular entry after an inode-stability check."""
    parent = _plain_fd(parent_fd, name="parent_fd")
    opened = _open_exact_regular(
        parent,
        name,
        expected_uid=expected_uid,
        root_device=root_device,
        label=label,
        missing_ok=missing_ok,
    )
    if opened is None:
        return False
    path_fd, expected = opened
    removed = True
    try:
        current = _path_metadata(parent, validate_safe_component(name), label=label)
        if not _same_file_identity(expected, current):
            raise CheckpointImmutableCollisionError(f"{label} changed before unlink")
        try:
            os.unlink(validate_safe_component(name), dir_fd=parent)
        except FileNotFoundError:
            if missing_ok:
                removed = False
            else:
                raise CheckpointImmutableCollisionError(
                    f"{label} disappeared before unlink"
                ) from None
        except OSError as error:
            raise _operation_error(f"cannot unlink {label}", error) from error
    except BaseException:
        _close_fds(
            (path_fd,),
            operation=f"aborting {label} unlink",
            suppress_errors=True,
        )
        raise
    _close_fds(
        (path_fd,),
        operation=f"unlinking {label}",
        suppress_errors=False,
    )
    return removed


def install_immutable(
    source_directory_fd: int,
    source_name: str,
    destination_directory_fd: int,
    destination_name: str,
    expected: bytes,
    *,
    expected_uid: int,
    root_device: int,
    label: str,
) -> ImmutableInstallStatus:
    """No-replace install, accepting EEXIST only for one exact destination."""
    if type(expected) is not bytes:
        raise TypeError("expected immutable content must be exact bytes")
    source_fd = _plain_fd(source_directory_fd, name="source_directory_fd")
    destination_fd = _plain_fd(
        destination_directory_fd,
        name="destination_directory_fd",
    )
    try:
        rename_noreplace(
            source_fd,
            validate_safe_component(source_name),
            destination_fd,
            validate_safe_component(destination_name),
        )
    except FileExistsError:
        exact_regular_exists(
            destination_fd,
            destination_name,
            expected,
            expected_uid=expected_uid,
            root_device=root_device,
            label=label,
        )
        unlink_regular(
            source_fd,
            source_name,
            expected_uid=expected_uid,
            root_device=root_device,
            label=f"staged duplicate for {label}",
        )
        return "reused"
    return "installed"


def replace_relative(
    source_directory_fd: int,
    source_name: str,
    destination_directory_fd: int,
    destination_name: str,
    *,
    label: str,
) -> None:
    """Atomically replace one fd-relative destination, used only for LATEST."""
    source_fd = _plain_fd(source_directory_fd, name="source_directory_fd")
    destination_fd = _plain_fd(
        destination_directory_fd,
        name="destination_directory_fd",
    )
    source = validate_safe_component(source_name)
    destination = validate_safe_component(destination_name)
    try:
        os.replace(
            source,
            destination,
            src_dir_fd=source_fd,
            dst_dir_fd=destination_fd,
        )
    except OSError as error:
        raise _operation_error(f"cannot atomically replace {label}", error) from error


def remove_owned_directory(
    parent_fd: int,
    name: str,
    directory_fd: int,
    *,
    expected_uid: int,
    root_device: int,
    label: str,
) -> None:
    """Remove one empty directory only while its parent name still names this FD."""
    parent = _plain_fd(parent_fd, name="parent_fd")
    descriptor = _plain_fd(directory_fd, name="directory_fd")
    component = validate_safe_component(name)
    expected = _fstat_directory(
        descriptor,
        label=label,
        expected_uid=expected_uid,
        root_device=root_device,
    )
    current = _path_metadata(parent, component, label=label)
    try:
        _validate_directory_metadata(
            current,
            label=label,
            expected_uid=expected_uid,
            root_device=root_device,
        )
    except CheckpointMetadataError as error:
        raise CheckpointWriteIOError(f"{label} metadata differs before removal") from error
    if (current.st_dev, current.st_ino) != (expected.st_dev, expected.st_ino):
        raise CheckpointWriteIOError(f"{label} changed before removal")
    try:
        os.rmdir(component, dir_fd=parent)
    except OSError as error:
        raise _operation_error(f"cannot remove {label}", error) from error


__all__ = [
    "CheckpointImmutableCollisionError",
    "CheckpointWriteIOError",
    "ImmutableInstallStatus",
    "close_descriptor",
    "create_private_directory",
    "create_regular_file",
    "ensure_managed_directory",
    "exact_regular_exists",
    "fsync_descriptor",
    "install_immutable",
    "remove_owned_directory",
    "replace_relative",
    "unlink_regular",
    "write_all",
]
