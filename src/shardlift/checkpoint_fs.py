"""Linux-local filesystem capabilities for crash-consistent checkpoints.

This module owns only the pinned-root, metadata, initialization, lock, and
``renameat2(RENAME_NOREPLACE)`` primitives.  It does not scan checkpoint
authority, publish checkpoint records, repair ``LATEST``, or claim NFS safety.
"""

from __future__ import annotations

import ctypes
import errno
import fcntl
import math
import os
import stat
import sys
import time
from collections.abc import Callable
from threading import Lock
from types import TracebackType
from typing import Final, Literal, Never, cast
from weakref import WeakSet

DIRECTORY_MODE: Final = 0o700
REGULAR_FILE_MODE: Final = 0o600
MAX_LOCK_TIMEOUT_SECONDS: Final = 300.0
LOCK_RETRY_INTERVAL_SECONDS: Final = 0.01
RENAME_NOREPLACE: Final = 1
_AT_EMPTY_PATH: Final = 0x1000

LockMode = Literal["shared", "exclusive"]

_DIRECTORY_FLAGS: Final = os.O_RDONLY | os.O_CLOEXEC | os.O_DIRECTORY | os.O_NOFOLLOW
_PATH_DIRECTORY_FLAGS: Final = os.O_PATH | os.O_CLOEXEC | os.O_DIRECTORY | os.O_NOFOLLOW
_LOCK_OPEN_FLAGS: Final = os.O_RDWR | os.O_CLOEXEC | os.O_NOFOLLOW
_LOCK_CREATE_FLAGS: Final = _LOCK_OPEN_FLAGS | os.O_CREAT | os.O_EXCL
_TOP_LEVEL_DIRECTORIES: Final = (
    "objects",
    "manifests",
    "commits",
    "staging",
    "refs",
    "locks",
)
_TOP_LEVEL_ENTRIES: Final = frozenset(_TOP_LEVEL_DIRECTORIES)
_OBJECTS_ENTRIES: Final = frozenset(("sha256",))
_LOCK_ENTRIES: Final = frozenset(("writer.lock",))
_MAX_C_INT: Final = (1 << (ctypes.sizeof(ctypes.c_int) * 8 - 1)) - 1

_monotonic: Callable[[], float] = time.monotonic
_sleep: Callable[[float], None] = time.sleep
_LOCK_CONSTRUCTION_TOKEN: Final = object()
_LOCK_FORK_GUARD: Final = Lock()


class CheckpointFilesystemError(RuntimeError):
    """Base class for checkpoint filesystem failures."""


class CheckpointNameError(CheckpointFilesystemError, ValueError):
    """Raised when an fd-relative component is not one strict ASCII name."""


class CheckpointMetadataError(CheckpointFilesystemError):
    """Raised when an opened filesystem object violates exact metadata."""


class CheckpointLayoutError(CheckpointFilesystemError):
    """Raised when the managed checkpoint tree is absent or malformed."""


class CheckpointLifecycleError(CheckpointFilesystemError):
    """Raised when a closed or inherited capability is used."""


class CheckpointLockTimeoutError(CheckpointFilesystemError, TimeoutError):
    """Raised when a cooperating lock cannot be acquired by its deadline."""


class CheckpointPrimitiveUnsupported(CheckpointFilesystemError):
    """Raised when a required Linux/libc primitive is unavailable."""


class CheckpointOperationError(CheckpointFilesystemError):
    """Raised for an OS operation failure while preserving its errno."""

    def __init__(self, message: str, *, error_number: int | None = None) -> None:
        super().__init__(message)
        self.error_number = error_number


class _OwnedCapability:
    """Reject operations that could create two owners for one raw descriptor."""

    __slots__ = ()

    def __copy__(self) -> Never:
        raise TypeError("owned filesystem capabilities cannot be copied")

    def __deepcopy__(self, memo: object) -> Never:
        del memo
        raise TypeError("owned filesystem capabilities cannot be deep-copied")

    def __reduce__(self) -> Never:
        raise TypeError("owned filesystem capabilities cannot be serialized")

    def __reduce_ex__(self, protocol: object) -> Never:
        del protocol
        raise TypeError("owned filesystem capabilities cannot be serialized")


def validate_safe_component(value: str) -> str:
    """Return one exact portable ASCII component after rejecting path syntax."""
    if type(value) is not str:
        raise CheckpointNameError("filesystem component must be an exact string")
    try:
        encoded = value.encode("ascii", errors="strict")
    except UnicodeEncodeError as error:
        raise CheckpointNameError("filesystem component must contain only ASCII") from error
    if not encoded or len(encoded) > 255:
        raise CheckpointNameError("filesystem component must contain 1..255 ASCII bytes")
    if value in (".", "..") or "/" in value or "\x00" in value:
        raise CheckpointNameError("filesystem component must be one safe relative name")
    return value


def _component_bytes(value: str) -> bytes:
    return validate_safe_component(value).encode("ascii")


def _plain_fd(value: object, *, name: str) -> int:
    if type(value) is not int or value < 0 or value > _MAX_C_INT:
        raise CheckpointLifecycleError(
            f"{name} must be a non-negative file descriptor in the C int range"
        )
    return value


def _close_fds(
    file_descriptors: tuple[int, ...],
    *,
    operation: str,
    suppress_errors: bool,
) -> None:
    first_error: OSError | None = None
    for file_descriptor in file_descriptors:
        if file_descriptor < 0:
            continue
        try:
            os.close(file_descriptor)
        except OSError as error:
            if first_error is None:
                first_error = error
    if first_error is not None and not suppress_errors:
        raise CheckpointOperationError(
            f"cannot close filesystem descriptor after {operation}",
            error_number=first_error.errno,
        ) from first_error


def _acquire_lock_fork_guard() -> BaseException | None:
    delayed_error: BaseException | None = None
    while True:
        try:
            _LOCK_FORK_GUARD.acquire()
        except BaseException as error:
            if delayed_error is None:
                delayed_error = error
            continue
        return delayed_error


def _validate_directory_metadata(
    metadata: os.stat_result,
    *,
    label: str,
    expected_uid: int,
    root_device: int | None,
) -> None:
    _validate_directory_identity(
        metadata,
        label=label,
        expected_uid=expected_uid,
        root_device=root_device,
    )
    if stat.S_IMODE(metadata.st_mode) != DIRECTORY_MODE:
        raise CheckpointMetadataError(f"{label} mode must be exactly 0700")


def _validate_directory_identity(
    metadata: os.stat_result,
    *,
    label: str,
    expected_uid: int,
    root_device: int | None,
) -> None:
    if not stat.S_ISDIR(metadata.st_mode):
        raise CheckpointMetadataError(f"{label} must be a directory")
    if metadata.st_uid != expected_uid:
        raise CheckpointMetadataError(f"{label} must be owned by the effective user")
    if metadata.st_nlink < 2:
        raise CheckpointMetadataError(f"{label} must have at least two directory links")
    if root_device is not None and metadata.st_dev != root_device:
        raise CheckpointMetadataError(f"{label} must remain on the checkpoint root device")


def _validate_regular_metadata(
    metadata: os.stat_result,
    *,
    label: str,
    expected_uid: int,
    root_device: int,
) -> None:
    if not stat.S_ISREG(metadata.st_mode):
        raise CheckpointMetadataError(f"{label} must be a regular file")
    if stat.S_IMODE(metadata.st_mode) != REGULAR_FILE_MODE:
        raise CheckpointMetadataError(f"{label} mode must be exactly 0600")
    if metadata.st_uid != expected_uid:
        raise CheckpointMetadataError(f"{label} must be owned by the effective user")
    if metadata.st_nlink != 1:
        raise CheckpointMetadataError(f"{label} must have exactly one hard link")
    if metadata.st_dev != root_device:
        raise CheckpointMetadataError(f"{label} must remain on the checkpoint root device")


def _fstat_directory(
    directory_fd: int,
    *,
    label: str,
    expected_uid: int,
    root_device: int | None,
) -> os.stat_result:
    try:
        metadata = os.fstat(directory_fd)
    except OSError as error:
        raise CheckpointMetadataError(f"cannot inspect {label}") from error
    _validate_directory_metadata(
        metadata,
        label=label,
        expected_uid=expected_uid,
        root_device=root_device,
    )
    return metadata


def _fstat_regular(
    file_fd: int,
    *,
    label: str,
    expected_uid: int,
    root_device: int,
) -> os.stat_result:
    try:
        metadata = os.fstat(file_fd)
    except OSError as error:
        raise CheckpointMetadataError(f"cannot inspect {label}") from error
    _validate_regular_metadata(
        metadata,
        label=label,
        expected_uid=expected_uid,
        root_device=root_device,
    )
    return metadata


def _open_directory_at(
    parent_fd: int,
    name: str,
    *,
    expected_uid: int,
    root_device: int,
) -> int:
    component = validate_safe_component(name)
    try:
        directory_fd = os.open(component, _DIRECTORY_FLAGS, dir_fd=parent_fd)
    except OSError as error:
        raise CheckpointLayoutError(f"cannot safely open managed directory {component}") from error
    try:
        _fstat_directory(
            directory_fd,
            label=f"managed directory {component}",
            expected_uid=expected_uid,
            root_device=root_device,
        )
    except BaseException:
        _close_fds(
            (directory_fd,),
            operation=f"validating managed directory {component}",
            suppress_errors=True,
        )
        raise
    return directory_fd


_FchmodAt = Callable[[int, bytes, int, int], int]


def _load_fchmodat() -> _FchmodAt:
    try:
        library = ctypes.CDLL(None, use_errno=True)
        function = library.fchmodat
    except (AttributeError, OSError) as error:
        raise CheckpointPrimitiveUnsupported("glibc does not expose fchmodat") from error
    function.argtypes = (
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_uint,
        ctypes.c_int,
    )
    function.restype = ctypes.c_int
    return cast(_FchmodAt, function)


def _fchmod_empty_path(directory_fd: int, *, label: str) -> None:
    function = _load_fchmodat()
    ctypes.set_errno(0)
    result = function(directory_fd, b"", DIRECTORY_MODE, _AT_EMPTY_PATH)
    if result == 0:
        return
    error_number = ctypes.get_errno()
    if error_number in (errno.ENOSYS, errno.EINVAL):
        try:
            os.chmod(f"/proc/self/fd/{directory_fd}", DIRECTORY_MODE)
        except OSError as fallback_error:
            raise CheckpointPrimitiveUnsupported(
                "exact mode requires fchmodat(AT_EMPTY_PATH) or procfs"
            ) from fallback_error
        return
    if error_number == errno.EOPNOTSUPP:
        raise CheckpointPrimitiveUnsupported(
            f"fchmodat(AT_EMPTY_PATH) is unavailable: errno {error_number}"
        )
    raise CheckpointOperationError(
        f"cannot establish exact mode for {label}",
        error_number=error_number,
    )


def _created_directory_metadata(
    directory_fd: int,
    *,
    label: str,
    expected_uid: int,
    root_device: int,
) -> os.stat_result:
    try:
        metadata = os.fstat(directory_fd)
    except OSError as error:
        raise CheckpointMetadataError(f"cannot inspect {label}") from error
    _validate_directory_identity(
        metadata,
        label=label,
        expected_uid=expected_uid,
        root_device=root_device,
    )
    if stat.S_IMODE(metadata.st_mode) & ~DIRECTORY_MODE:
        raise CheckpointMetadataError(f"{label} provisional mode exceeds 0700")
    return metadata


def _require_same_inode(
    expected: os.stat_result,
    actual: os.stat_result,
    *,
    label: str,
) -> None:
    if (actual.st_dev, actual.st_ino) != (expected.st_dev, expected.st_ino):
        raise CheckpointLayoutError(f"{label} changed while it was being initialized")


def _remove_created_directory_if_same(
    parent_fd: int,
    component: str,
    *,
    expected_device: int,
    expected_inode: int,
) -> None:
    try:
        current = os.stat(
            component,
            dir_fd=parent_fd,
            follow_symlinks=False,
        )
        if (current.st_dev, current.st_ino) != (expected_device, expected_inode):
            return
        os.rmdir(component, dir_fd=parent_fd)
    except OSError:
        pass


def _open_created_directory_at(
    parent_fd: int,
    component: str,
    *,
    expected_uid: int,
    root_device: int,
) -> int:
    label = f"managed directory {component}"
    try:
        path_fd = os.open(component, _PATH_DIRECTORY_FLAGS, dir_fd=parent_fd)
    except OSError as error:
        raise CheckpointLayoutError(f"cannot pin newly created {label}") from error

    directory_fd = -1
    mode_established = False
    provisional: os.stat_result | None = None
    try:
        provisional = _created_directory_metadata(
            path_fd,
            label=label,
            expected_uid=expected_uid,
            root_device=root_device,
        )
        try:
            directory_fd = os.open(component, _DIRECTORY_FLAGS, dir_fd=parent_fd)
        except PermissionError as error:
            if error.errno != errno.EACCES:
                raise CheckpointLayoutError(f"cannot safely open {label}") from error
            _fchmod_empty_path(path_fd, label=label)
            mode_established = True
            directory_fd = _open_directory_at(
                parent_fd,
                component,
                expected_uid=expected_uid,
                root_device=root_device,
            )
        except OSError as error:
            raise CheckpointLayoutError(f"cannot safely open {label}") from error
        else:
            opened = _created_directory_metadata(
                directory_fd,
                label=label,
                expected_uid=expected_uid,
                root_device=root_device,
            )
            _require_same_inode(provisional, opened, label=label)
            os.fchmod(directory_fd, DIRECTORY_MODE)
            mode_established = True

        pinned = _fstat_directory(
            path_fd,
            label=label,
            expected_uid=expected_uid,
            root_device=root_device,
        )
        opened = _fstat_directory(
            directory_fd,
            label=label,
            expected_uid=expected_uid,
            root_device=root_device,
        )
        _require_same_inode(pinned, opened, label=label)
    except BaseException:
        _close_fds(
            (directory_fd, path_fd),
            operation=f"initializing {label}",
            suppress_errors=True,
        )
        if not mode_established and provisional is not None:
            _remove_created_directory_if_same(
                parent_fd,
                component,
                expected_device=provisional.st_dev,
                expected_inode=provisional.st_ino,
            )
        raise
    try:
        _close_fds(
            (path_fd,),
            operation=f"initializing {label}",
            suppress_errors=False,
        )
    except BaseException:
        _close_fds(
            (directory_fd,),
            operation=f"aborting initialization of {label}",
            suppress_errors=True,
        )
        raise
    return directory_fd


def _ensure_directory_at(
    parent_fd: int,
    name: str,
    *,
    expected_uid: int,
    root_device: int,
) -> int:
    component = validate_safe_component(name)
    try:
        os.mkdir(component, DIRECTORY_MODE, dir_fd=parent_fd)
    except FileExistsError:
        return _open_directory_at(
            parent_fd,
            component,
            expected_uid=expected_uid,
            root_device=root_device,
        )
    except OSError as error:
        raise CheckpointLayoutError(f"cannot create managed directory {component}") from error
    return _open_created_directory_at(
        parent_fd,
        component,
        expected_uid=expected_uid,
        root_device=root_device,
    )


def _open_lock_file(
    locks_fd: int,
    *,
    expected_uid: int,
    root_device: int,
) -> int:
    try:
        lock_fd = os.open("writer.lock", _LOCK_OPEN_FLAGS, dir_fd=locks_fd)
    except OSError as error:
        raise CheckpointLayoutError("cannot safely open locks/writer.lock") from error
    try:
        _fstat_regular(
            lock_fd,
            label="locks/writer.lock",
            expected_uid=expected_uid,
            root_device=root_device,
        )
    except BaseException:
        _close_fds(
            (lock_fd,),
            operation="validating locks/writer.lock",
            suppress_errors=True,
        )
        raise
    return lock_fd


def _ensure_lock_file(
    locks_fd: int,
    *,
    expected_uid: int,
    root_device: int,
) -> int:
    created = False
    try:
        lock_fd = os.open(
            "writer.lock",
            _LOCK_CREATE_FLAGS,
            REGULAR_FILE_MODE,
            dir_fd=locks_fd,
        )
        created = True
    except FileExistsError:
        lock_fd = _open_lock_file(
            locks_fd,
            expected_uid=expected_uid,
            root_device=root_device,
        )
    except OSError as error:
        raise CheckpointLayoutError("cannot create locks/writer.lock") from error

    try:
        if created:
            os.fchmod(lock_fd, REGULAR_FILE_MODE)
            _fstat_regular(
                lock_fd,
                label="locks/writer.lock",
                expected_uid=expected_uid,
                root_device=root_device,
            )
    except BaseException:
        _close_fds(
            (lock_fd,),
            operation="initializing locks/writer.lock",
            suppress_errors=True,
        )
        raise
    return lock_fd


def _list_entries(
    directory_fd: int,
    *,
    allowed: frozenset[str],
    label: str,
) -> frozenset[str]:
    """Stream one fixed namespace without materializing attacker-sized listings."""
    seen: set[str] = set()
    try:
        with os.scandir(directory_fd) as iterator:
            for entry in iterator:
                name = entry.name
                if type(name) is not str:
                    raise CheckpointLayoutError(f"{label} returned invalid directory entries")
                if name not in allowed:
                    raise CheckpointLayoutError(f"{label} contains an unmanaged entry")
                seen.add(name)
    except CheckpointLayoutError:
        raise
    except (AttributeError, OSError, TypeError) as error:
        raise CheckpointLayoutError(f"cannot enumerate {label}") from error
    return frozenset(seen)


def _validate_exact_entries(directory_fd: int, expected: frozenset[str], *, label: str) -> None:
    entries = _list_entries(directory_fd, allowed=expected, label=label)
    if entries != expected:
        raise CheckpointLayoutError(f"{label} entries do not match the managed layout")


def _preflight_initialization(
    root_fd: int,
    *,
    expected_uid: int,
    root_device: int,
) -> None:
    """Reject every malformed existing fixed entry before creating anything."""
    root_entries = _list_entries(
        root_fd,
        allowed=_TOP_LEVEL_ENTRIES,
        label="checkpoint root",
    )

    opened: dict[str, int] = {}
    sha256_fd = -1
    lock_fd = -1
    try:
        for name in _TOP_LEVEL_DIRECTORIES:
            if name in root_entries:
                opened[name] = _open_directory_at(
                    root_fd,
                    name,
                    expected_uid=expected_uid,
                    root_device=root_device,
                )

        objects_fd = opened.get("objects")
        if objects_fd is not None:
            object_entries = _list_entries(
                objects_fd,
                allowed=_OBJECTS_ENTRIES,
                label="objects",
            )
            if "sha256" in object_entries:
                sha256_fd = _open_directory_at(
                    objects_fd,
                    "sha256",
                    expected_uid=expected_uid,
                    root_device=root_device,
                )

        locks_fd = opened.get("locks")
        if locks_fd is not None:
            lock_entries = _list_entries(
                locks_fd,
                allowed=_LOCK_ENTRIES,
                label="locks",
            )
            if "writer.lock" in lock_entries:
                lock_fd = _open_lock_file(
                    locks_fd,
                    expected_uid=expected_uid,
                    root_device=root_device,
                )
    except BaseException:
        _close_fds(
            (lock_fd, sha256_fd, *reversed(tuple(opened.values()))),
            operation="preflighting checkpoint initialization",
            suppress_errors=True,
        )
        raise
    _close_fds(
        (lock_fd, sha256_fd, *reversed(tuple(opened.values()))),
        operation="preflighting checkpoint initialization",
        suppress_errors=False,
    )


def _fsync(file_fd: int, *, label: str) -> None:
    try:
        os.fsync(file_fd)
    except OSError as error:
        raise CheckpointOperationError(
            f"cannot fsync {label}",
            error_number=error.errno,
        ) from error


def _validate_timeout(value: object) -> float:
    if type(value) not in (int, float):
        raise CheckpointLifecycleError("lock timeout must be a plain number")
    if type(value) is int:
        integer_timeout = value
        if integer_timeout < 0 or integer_timeout > MAX_LOCK_TIMEOUT_SECONDS:
            raise CheckpointLifecycleError(
                f"lock timeout must be finite and in [0, {MAX_LOCK_TIMEOUT_SECONDS}]"
            )
        return float(integer_timeout)
    timeout = cast(float, value)
    if not math.isfinite(timeout) or timeout < 0 or timeout > MAX_LOCK_TIMEOUT_SECONDS:
        raise CheckpointLifecycleError(
            f"lock timeout must be finite and in [0, {MAX_LOCK_TIMEOUT_SECONDS}]"
        )
    return timeout


def _validate_lock_mode(value: object) -> LockMode:
    if type(value) is not str or value not in ("shared", "exclusive"):
        raise CheckpointLifecycleError("lock mode must be 'shared' or 'exclusive'")
    return cast(LockMode, value)


def _wait_for_lock_retry(mode: LockMode, *, deadline: float) -> None:
    now = _monotonic()
    if now >= deadline:
        raise CheckpointLockTimeoutError(f"timed out acquiring {mode} checkpoint lock")
    _sleep(min(LOCK_RETRY_INTERVAL_SECONDS, deadline - now))


class PinnedCheckpointRoot(_OwnedCapability):
    """Owned, process-local capability for one already-existing checkpoint root."""

    __slots__ = ("_closed", "_device", "_fd", "_path", "_pid", "_uid")

    def __init__(self, path: str | os.PathLike[str]) -> None:
        raw_path = os.fspath(path)
        if type(raw_path) is not str:
            raise CheckpointNameError("checkpoint root path must resolve to an exact string")
        try:
            root_fd = os.open(raw_path, _DIRECTORY_FLAGS)
        except OSError as error:
            raise CheckpointMetadataError(
                "checkpoint root must be an existing non-symlink directory"
            ) from error
        uid = os.geteuid()
        try:
            metadata = _fstat_directory(
                root_fd,
                label="checkpoint root",
                expected_uid=uid,
                root_device=None,
            )
        except BaseException:
            _close_fds(
                (root_fd,),
                operation="validating the checkpoint root",
                suppress_errors=True,
            )
            raise
        self._fd = root_fd
        self._device = metadata.st_dev
        self._uid = uid
        self._pid = os.getpid()
        self._path = raw_path
        self._closed = False

    @property
    def device(self) -> int:
        self._require_live()
        return self._device

    @property
    def path(self) -> str:
        self._require_live()
        return self._path

    @property
    def closed(self) -> bool:
        return self._closed

    def _require_live(self) -> None:
        if self._closed:
            raise CheckpointLifecycleError("checkpoint root capability is closed")
        if os.getpid() != self._pid:
            raise CheckpointLifecycleError("checkpoint root capability cannot be reused after fork")
        if os.geteuid() != self._uid:
            raise CheckpointLifecycleError(
                "checkpoint root capability cannot be reused after effective-user change"
            )

    def fileno(self) -> int:
        self._require_live()
        return self._fd

    def _validate_root(self) -> None:
        self._require_live()
        metadata = _fstat_directory(
            self._fd,
            label="checkpoint root",
            expected_uid=self._uid,
            root_device=self._device,
        )
        if metadata.st_dev != self._device:
            raise CheckpointMetadataError("checkpoint root device changed")

    def initialize(self) -> None:
        """Idempotently create and durably validate the fixed managed layout."""
        self._validate_root()
        _preflight_initialization(
            self._fd,
            expected_uid=self._uid,
            root_device=self._device,
        )
        opened: dict[str, int] = {}
        lock_fd = -1
        sha256_fd = -1
        try:
            for name in _TOP_LEVEL_DIRECTORIES:
                opened[name] = _ensure_directory_at(
                    self._fd,
                    name,
                    expected_uid=self._uid,
                    root_device=self._device,
                )
            sha256_fd = _ensure_directory_at(
                opened["objects"],
                "sha256",
                expected_uid=self._uid,
                root_device=self._device,
            )
            lock_fd = _ensure_lock_file(
                opened["locks"],
                expected_uid=self._uid,
                root_device=self._device,
            )
            _validate_exact_entries(self._fd, _TOP_LEVEL_ENTRIES, label="checkpoint root")
            _validate_exact_entries(
                opened["objects"],
                _OBJECTS_ENTRIES,
                label="objects",
            )
            _validate_exact_entries(opened["locks"], _LOCK_ENTRIES, label="locks")

            _fsync(lock_fd, label="locks/writer.lock")
            _fsync(sha256_fd, label="objects/sha256")
            for name in _TOP_LEVEL_DIRECTORIES:
                _fsync(opened[name], label=name)
            _fsync(self._fd, label="checkpoint root")
        except OSError as error:
            _close_fds(
                (lock_fd, sha256_fd, *reversed(tuple(opened.values()))),
                operation="aborting checkpoint initialization",
                suppress_errors=True,
            )
            raise CheckpointOperationError(
                "checkpoint initialization failed",
                error_number=error.errno,
            ) from error
        except BaseException:
            _close_fds(
                (lock_fd, sha256_fd, *reversed(tuple(opened.values()))),
                operation="aborting checkpoint initialization",
                suppress_errors=True,
            )
            raise
        _close_fds(
            (lock_fd, sha256_fd, *reversed(tuple(opened.values()))),
            operation="checkpoint initialization",
            suppress_errors=False,
        )

    def validate_initialized(self) -> None:
        """Read-only validation that refuses missing or partial initialization."""
        self._validate_root()
        opened: dict[str, int] = {}
        lock_fd = -1
        sha256_fd = -1
        try:
            for name in _TOP_LEVEL_DIRECTORIES:
                opened[name] = _open_directory_at(
                    self._fd,
                    name,
                    expected_uid=self._uid,
                    root_device=self._device,
                )
            sha256_fd = _open_directory_at(
                opened["objects"],
                "sha256",
                expected_uid=self._uid,
                root_device=self._device,
            )
            lock_fd = _open_lock_file(
                opened["locks"],
                expected_uid=self._uid,
                root_device=self._device,
            )
            _validate_exact_entries(self._fd, _TOP_LEVEL_ENTRIES, label="checkpoint root")
            _validate_exact_entries(
                opened["objects"],
                _OBJECTS_ENTRIES,
                label="objects",
            )
            _validate_exact_entries(opened["locks"], _LOCK_ENTRIES, label="locks")
        except BaseException:
            _close_fds(
                (lock_fd, sha256_fd, *reversed(tuple(opened.values()))),
                operation="aborting checkpoint validation",
                suppress_errors=True,
            )
            raise
        _close_fds(
            (lock_fd, sha256_fd, *reversed(tuple(opened.values()))),
            operation="checkpoint validation",
            suppress_errors=False,
        )

    def acquire_lock(
        self,
        mode: LockMode,
        *,
        timeout_seconds: float = 10.0,
    ) -> CheckpointLock:
        """Acquire one bounded cooperating lock and return its owned capability."""
        self._require_live()
        selected_mode = _validate_lock_mode(mode)
        timeout = _validate_timeout(timeout_seconds)
        self.validate_initialized()
        locks_fd = _open_directory_at(
            self._fd,
            "locks",
            expected_uid=self._uid,
            root_device=self._device,
        )
        lock_fd = self._open_pending_lock_fd(locks_fd)
        try:
            self._flock_pending_lock(
                lock_fd,
                mode=selected_mode,
                timeout=timeout,
            )
        except BaseException:
            self._close_pending_lock_fd(
                lock_fd,
                operation=f"aborting {selected_mode} checkpoint lock acquisition",
            )
            raise
        return self._promote_pending_lock_fd(lock_fd, mode=selected_mode)

    def _open_pending_lock_fd(self, locks_fd: int) -> int:
        delayed_guard_error = _acquire_lock_fork_guard()
        if delayed_guard_error is not None:
            try:
                _close_fds(
                    (locks_fd,),
                    operation="aborting checkpoint fork-guard acquisition",
                    suppress_errors=True,
                )
            finally:
                _LOCK_FORK_GUARD.release()
            raise delayed_guard_error

        lock_fd = -1
        locks_fd_owned = True
        pending_registered = False
        try:
            lock_fd = _open_lock_file(
                locks_fd,
                expected_uid=self._uid,
                root_device=self._device,
            )
            _PENDING_LOCK_FDS.add(lock_fd)
            pending_registered = True
            locks_fd_owned = False
            _close_fds(
                (locks_fd,),
                operation="opening the checkpoint lock",
                suppress_errors=False,
            )
            return lock_fd
        except BaseException:
            if pending_registered:
                _PENDING_LOCK_FDS.discard(lock_fd)
            _close_fds(
                (lock_fd, locks_fd if locks_fd_owned else -1),
                operation="aborting checkpoint lock open",
                suppress_errors=True,
            )
            raise
        finally:
            _LOCK_FORK_GUARD.release()

    @staticmethod
    def _flock_pending_lock(
        lock_fd: int,
        *,
        mode: LockMode,
        timeout: float,
    ) -> None:
        operation = fcntl.LOCK_SH if mode == "shared" else fcntl.LOCK_EX
        operation |= fcntl.LOCK_NB
        deadline = _monotonic() + timeout
        while True:
            try:
                fcntl.flock(lock_fd, operation)
                return
            except InterruptedError:
                if _monotonic() >= deadline:
                    raise CheckpointLockTimeoutError(
                        f"timed out acquiring {mode} checkpoint lock"
                    ) from None
            except BlockingIOError:
                _wait_for_lock_retry(mode, deadline=deadline)
            except OSError as error:
                if error.errno == errno.EINTR:
                    if _monotonic() >= deadline:
                        raise CheckpointLockTimeoutError(
                            f"timed out acquiring {mode} checkpoint lock"
                        ) from None
                    continue
                if error.errno in (errno.EACCES, errno.EAGAIN):
                    _wait_for_lock_retry(mode, deadline=deadline)
                    continue
                raise CheckpointOperationError(
                    f"cannot acquire {mode} checkpoint lock",
                    error_number=error.errno,
                ) from error

    @staticmethod
    def _close_pending_lock_fd(
        lock_fd: int,
        *,
        operation: str,
    ) -> None:
        _acquire_lock_fork_guard()
        try:
            _PENDING_LOCK_FDS.discard(lock_fd)
            _close_fds(
                (lock_fd,),
                operation=operation,
                suppress_errors=True,
            )
        finally:
            _LOCK_FORK_GUARD.release()

    def _promote_pending_lock_fd(
        self,
        lock_fd: int,
        *,
        mode: LockMode,
    ) -> CheckpointLock:
        delayed_guard_error = _acquire_lock_fork_guard()
        try:
            if delayed_guard_error is not None:
                _PENDING_LOCK_FDS.discard(lock_fd)
                _close_fds(
                    (lock_fd,),
                    operation="aborting interrupted checkpoint lock promotion",
                    suppress_errors=True,
                )
                raise delayed_guard_error
            try:
                lock = CheckpointLock(
                    self,
                    lock_fd,
                    mode,
                    _factory_token=_LOCK_CONSTRUCTION_TOKEN,
                )
            except BaseException:
                _PENDING_LOCK_FDS.discard(lock_fd)
                _close_fds(
                    (lock_fd,),
                    operation="aborting checkpoint lock capability construction",
                    suppress_errors=True,
                )
                raise
            _PENDING_LOCK_FDS.discard(lock_fd)
            return lock
        finally:
            _LOCK_FORK_GUARD.release()

    def close(self) -> None:
        """Idempotently close this process's root descriptor."""
        if self._closed:
            return
        self._closed = True
        _close_fds(
            (self._fd,),
            operation="closing the checkpoint root",
            suppress_errors=False,
        )

    def __del__(self) -> None:
        if getattr(self, "_closed", True):
            return
        self._closed = True
        try:
            os.close(self._fd)
        except (AttributeError, OSError):
            pass

    def __enter__(self) -> PinnedCheckpointRoot:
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
        if self._closed:
            return
        self._closed = True
        _close_fds(
            (self._fd,),
            operation="closing the checkpoint root after an exception",
            suppress_errors=True,
        )


class CheckpointLock(_OwnedCapability):
    """Owned exact open-file-description capability for one held ``flock``."""

    __slots__ = ("__weakref__", "_closed", "_fd", "_mode", "_pid", "_root")

    def __init__(
        self,
        root: PinnedCheckpointRoot,
        lock_fd: int,
        mode: LockMode,
        *,
        _factory_token: object | None = None,
    ) -> None:
        if _factory_token is not _LOCK_CONSTRUCTION_TOKEN:
            raise CheckpointLifecycleError(
                "checkpoint locks can only be created by a pinned checkpoint root"
            )
        self._root = root
        self._fd = lock_fd
        self._mode = mode
        self._pid = os.getpid()
        self._closed = False
        try:
            _LIVE_LOCKS.add(self)
        except BaseException:
            self._closed = True
            raise

    @property
    def mode(self) -> LockMode:
        self._require_live()
        return self._mode

    @property
    def root(self) -> PinnedCheckpointRoot:
        self._require_live()
        return self._root

    @property
    def closed(self) -> bool:
        return self._closed

    def _require_live(self) -> None:
        if self._closed:
            raise CheckpointLifecycleError("checkpoint lock capability is closed")
        if os.getpid() != self._pid:
            raise CheckpointLifecycleError("checkpoint lock capability cannot be reused after fork")
        self._root._require_live()

    def close(self) -> None:
        """Idempotently close the owned descriptor; closing releases its flock."""
        self._close_owned_fd(
            operation="closing the checkpoint lock",
            suppress_errors=False,
        )

    def _close_owned_fd(self, *, operation: str, suppress_errors: bool) -> None:
        if self._closed:
            return
        delayed_guard_error = _acquire_lock_fork_guard()
        try:
            if not self._closed:
                self._closed = True
                try:
                    _LIVE_LOCKS.discard(self)
                except (AttributeError, TypeError):
                    pass
                _close_fds(
                    (self._fd,),
                    operation=operation,
                    suppress_errors=suppress_errors or delayed_guard_error is not None,
                )
        finally:
            _LOCK_FORK_GUARD.release()
        if delayed_guard_error is not None and not suppress_errors:
            raise delayed_guard_error

    def __del__(self) -> None:
        if getattr(self, "_closed", True):
            return
        try:
            self._close_owned_fd(
                operation="finalizing the checkpoint lock",
                suppress_errors=True,
            )
        except BaseException:
            pass

    def __enter__(self) -> CheckpointLock:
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
        self._close_owned_fd(
            operation="closing the checkpoint lock after an exception",
            suppress_errors=True,
        )


_LIVE_LOCKS: WeakSet[CheckpointLock] = WeakSet()
_PENDING_LOCK_FDS: set[int] = set()


def _close_inherited_locks_after_fork() -> None:
    for lock_fd in tuple(_PENDING_LOCK_FDS):
        try:
            os.close(lock_fd)
        except OSError:
            pass
    _PENDING_LOCK_FDS.clear()
    for lock in tuple(_LIVE_LOCKS):
        if lock._closed:
            continue
        lock._closed = True
        try:
            os.close(lock._fd)
        except OSError:
            pass
    _LIVE_LOCKS.clear()


def _prepare_checkpoint_fork() -> None:
    _acquire_lock_fork_guard()


def _finish_checkpoint_fork_in_parent() -> None:
    _LOCK_FORK_GUARD.release()


def _finish_checkpoint_fork_in_child() -> None:
    try:
        _close_inherited_locks_after_fork()
    finally:
        _LOCK_FORK_GUARD.release()


os.register_at_fork(
    before=_prepare_checkpoint_fork,
    after_in_parent=_finish_checkpoint_fork_in_parent,
    after_in_child=_finish_checkpoint_fork_in_child,
)


_RenameAt2 = Callable[[int, bytes, int, bytes, int], int]


def _load_renameat2() -> _RenameAt2:
    if sys.platform != "linux":
        raise CheckpointPrimitiveUnsupported("renameat2 requires Linux")
    try:
        library = ctypes.CDLL(None, use_errno=True)
        function = library.renameat2
    except (AttributeError, OSError) as error:
        raise CheckpointPrimitiveUnsupported("glibc does not expose renameat2") from error
    function.argtypes = (
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_uint,
    )
    function.restype = ctypes.c_int
    return cast(_RenameAt2, function)


def rename_noreplace(
    source_directory_fd: int,
    source_name: str,
    destination_directory_fd: int,
    destination_name: str,
) -> None:
    """Atomically install one relative name with Linux ``RENAME_NOREPLACE``."""
    source_fd = _plain_fd(source_directory_fd, name="source_directory_fd")
    destination_fd = _plain_fd(
        destination_directory_fd,
        name="destination_directory_fd",
    )
    source = _component_bytes(source_name)
    destination = _component_bytes(destination_name)
    function = _load_renameat2()
    ctypes.set_errno(0)
    result = function(
        source_fd,
        source,
        destination_fd,
        destination,
        RENAME_NOREPLACE,
    )
    if result == 0:
        return
    error_number = ctypes.get_errno()
    if error_number == errno.EEXIST:
        raise FileExistsError(
            error_number,
            os.strerror(error_number),
            destination_name,
        )
    if error_number in (errno.ENOSYS, errno.EINVAL, errno.EOPNOTSUPP):
        raise CheckpointPrimitiveUnsupported(
            f"renameat2(RENAME_NOREPLACE) is unavailable: errno {error_number}"
        )
    raise CheckpointOperationError(
        f"renameat2(RENAME_NOREPLACE) failed: errno {error_number}",
        error_number=error_number,
    )


__all__ = [
    "DIRECTORY_MODE",
    "LOCK_RETRY_INTERVAL_SECONDS",
    "MAX_LOCK_TIMEOUT_SECONDS",
    "REGULAR_FILE_MODE",
    "RENAME_NOREPLACE",
    "CheckpointFilesystemError",
    "CheckpointLayoutError",
    "CheckpointLifecycleError",
    "CheckpointLock",
    "CheckpointLockTimeoutError",
    "CheckpointMetadataError",
    "CheckpointNameError",
    "CheckpointOperationError",
    "CheckpointPrimitiveUnsupported",
    "LockMode",
    "PinnedCheckpointRoot",
    "rename_noreplace",
    "validate_safe_component",
]
