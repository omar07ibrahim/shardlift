from __future__ import annotations

import copy
import ctypes
import errno
import fcntl
import gc
import os
import pickle
import signal
import stat
import subprocess
import sys
import threading
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest

import shardlift.checkpoint_fs as checkpoint_fs
from shardlift.checkpoint_fs import (
    DIRECTORY_MODE,
    LOCK_RETRY_INTERVAL_SECONDS,
    MAX_LOCK_TIMEOUT_SECONDS,
    REGULAR_FILE_MODE,
    RENAME_NOREPLACE,
    CheckpointLayoutError,
    CheckpointLifecycleError,
    CheckpointLock,
    CheckpointLockTimeoutError,
    CheckpointMetadataError,
    CheckpointNameError,
    CheckpointOperationError,
    CheckpointPrimitiveUnsupported,
    PinnedCheckpointRoot,
    rename_noreplace,
    validate_safe_component,
)

TOP_LEVEL_DIRECTORIES = (
    "objects",
    "manifests",
    "commits",
    "staging",
    "refs",
    "locks",
)
FSYNC_LABELS = (
    "locks/writer.lock",
    "objects/sha256",
    *TOP_LEVEL_DIRECTORIES,
    "checkpoint root",
)


class _StringSubclass(str):
    pass


class _IntegerSubclass(int):
    pass


class _ScandirStub:
    def __init__(self, entries: Iterable[object]) -> None:
        self._entries = entries

    def __enter__(self) -> _ScandirStub:
        return self

    def __exit__(self, *_args: object) -> None:
        return None

    def __iter__(self) -> Iterator[object]:
        return iter(self._entries)


class _CloseFault:
    def __init__(self, *, error_number: int = errno.EIO) -> None:
        self._real_close = os.close
        self.error_number = error_number
        self.enabled = False
        self.calls: list[int] = []

    def __call__(self, file_fd: int) -> None:
        self._real_close(file_fd)
        if self.enabled:
            self.calls.append(file_fd)
            raise OSError(self.error_number, "injected close failure")


class _GuardSpy:
    def __init__(self) -> None:
        self.depth = 0
        self.events: list[str] = []

    def acquire(self) -> None:
        assert self.depth == 0
        self.depth = 1
        self.events.append("acquire")

    def release(self) -> None:
        assert self.depth == 1
        self.depth = 0
        self.events.append("release")

    def __enter__(self) -> _GuardSpy:
        self.acquire()
        return self

    def __exit__(
        self,
        exception_type: type[BaseException] | None,
        exception: BaseException | None,
        traceback: object,
    ) -> None:
        del exception_type, exception, traceback
        self.release()


class _OneShotFailureGuard:
    def __init__(self, error: BaseException, *, fail_on_attempt: int) -> None:
        self.error = error
        self.fail_on_attempt = fail_on_attempt
        self.attempts = 0
        self.held = False
        self.releases = 0

    def acquire(self) -> None:
        self.attempts += 1
        if self.attempts == self.fail_on_attempt:
            raise self.error
        assert self.held is False
        self.held = True

    def release(self) -> None:
        assert self.held is True
        self.held = False
        self.releases += 1

    def __enter__(self) -> _OneShotFailureGuard:
        self.acquire()
        return self

    def __exit__(
        self,
        exception_type: type[BaseException] | None,
        exception: BaseException | None,
        traceback: object,
    ) -> None:
        del exception_type, exception, traceback
        self.release()


def _checkpoint_directory(tmp_path: Path, *, name: str = "checkpoint") -> Path:
    path = tmp_path / name
    path.mkdir(mode=DIRECTORY_MODE)
    path.chmod(DIRECTORY_MODE)
    return path


def _initialized_root(tmp_path: Path) -> tuple[Path, PinnedCheckpointRoot]:
    path = _checkpoint_directory(tmp_path)
    root = PinnedCheckpointRoot(path)
    root.initialize()
    return path, root


def _run_isolated_script(script: str, *, timeout_seconds: float = 20.0) -> None:
    repository = Path(__file__).resolve().parents[1]
    environment = os.environ.copy()
    environment["PYTHONPATH"] = os.fspath(repository / "src")
    process = subprocess.Popen(
        [sys.executable, "-S", "-c", script],
        cwd=repository,
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        stdout, stderr = process.communicate(timeout=timeout_seconds)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        stdout, stderr = process.communicate()
        pytest.fail(f"isolated script timed out\nstdout:\n{stdout}\nstderr:\n{stderr}")
    assert process.returncode == 0, stdout + stderr


def _metadata(
    original: os.stat_result,
    *,
    mode: int | None = None,
    uid: int | None = None,
    nlink: int | None = None,
    device: int | None = None,
    inode: int | None = None,
) -> os.stat_result:
    return cast(
        os.stat_result,
        SimpleNamespace(
            st_mode=original.st_mode if mode is None else mode,
            st_uid=original.st_uid if uid is None else uid,
            st_nlink=original.st_nlink if nlink is None else nlink,
            st_dev=original.st_dev if device is None else device,
            st_ino=original.st_ino if inode is None else inode,
        ),
    )


def _tree_signature(root: Path) -> tuple[tuple[str, int, int], ...]:
    entries: list[tuple[str, int, int]] = []
    pending = [root]
    while pending:
        parent = pending.pop()
        for entry in sorted(os.scandir(parent), key=lambda item: item.name):
            metadata = entry.stat(follow_symlinks=False)
            entries.append(
                (
                    os.fspath(Path(entry.path).relative_to(root)),
                    stat.S_IFMT(metadata.st_mode),
                    stat.S_IMODE(metadata.st_mode),
                )
            )
            if stat.S_ISDIR(metadata.st_mode):
                pending.append(Path(entry.path))
    return tuple(sorted(entries))


@pytest.mark.parametrize(
    "name",
    ["a", "writer.lock", "A-Z_09", "space allowed", "~", "x" * 255],
)
def test_safe_component_accepts_one_exact_ascii_name(name: str) -> None:
    assert validate_safe_component(name) == name


@pytest.mark.parametrize(
    "name",
    [
        "",
        ".",
        "..",
        "a/b",
        "/absolute",
        "trailing/",
        "nul\x00byte",
        "caf\N{LATIN SMALL LETTER E WITH ACUTE}",
        "x" * 256,
    ],
)
def test_safe_component_rejects_invalid_text(name: str) -> None:
    with pytest.raises(CheckpointNameError):
        validate_safe_component(name)


@pytest.mark.parametrize("name", [b"bytes", 1, True, None, _StringSubclass("child")])
def test_safe_component_requires_an_exact_string(name: object) -> None:
    with pytest.raises(CheckpointNameError):
        validate_safe_component(cast(str, name))


def test_root_capability_pins_path_device_and_descriptor(tmp_path: Path) -> None:
    path = _checkpoint_directory(tmp_path)

    with PinnedCheckpointRoot(path) as root:
        assert root.path == os.fspath(path)
        assert root.device == path.stat().st_dev
        assert root.closed is False
        assert os.fstat(root.fileno()).st_ino == path.stat().st_ino

    assert bool(root.closed)
    with pytest.raises(CheckpointLifecycleError):
        root.fileno()
    with pytest.raises(CheckpointLifecycleError):
        _ = root.path
    with pytest.raises(CheckpointLifecycleError):
        _ = root.device
    root.close()


def test_root_rejects_bytes_paths_even_when_they_name_a_directory(tmp_path: Path) -> None:
    path = _checkpoint_directory(tmp_path)

    with pytest.raises(CheckpointNameError):
        PinnedCheckpointRoot(cast(Any, os.fsencode(path)))


@pytest.mark.parametrize("kind", ["file", "symlink"])
def test_root_rejects_non_directory_or_symlink_paths(tmp_path: Path, kind: str) -> None:
    target = tmp_path / "target"
    if kind == "file":
        target.write_bytes(b"")
    else:
        directory = _checkpoint_directory(tmp_path, name="real")
        target.symlink_to(directory, target_is_directory=True)

    with pytest.raises(CheckpointMetadataError):
        PinnedCheckpointRoot(target)


def test_root_rejects_a_non_exact_mode(tmp_path: Path) -> None:
    path = _checkpoint_directory(tmp_path)
    path.chmod(0o750)

    with pytest.raises(CheckpointMetadataError, match="0700"):
        PinnedCheckpointRoot(path)


@pytest.mark.parametrize(
    ("replacement", "message"),
    [
        ({"mode": stat.S_IFREG | DIRECTORY_MODE}, "directory"),
        ({"mode": stat.S_IFDIR | 0o750}, "0700"),
        ({"uid": os.geteuid() + 1}, "effective user"),
        ({"nlink": 1}, "at least two"),
        ({"device": 999_999_999}, "root device"),
    ],
)
def test_directory_metadata_contract_rejects_each_mismatch(
    tmp_path: Path,
    replacement: dict[str, int],
    message: str,
) -> None:
    path = _checkpoint_directory(tmp_path)
    metadata = _metadata(path.stat(), **replacement)

    with pytest.raises(CheckpointMetadataError, match=message):
        checkpoint_fs._validate_directory_metadata(
            metadata,
            label="test directory",
            expected_uid=os.geteuid(),
            root_device=path.stat().st_dev,
        )


@pytest.mark.parametrize(
    ("replacement", "message"),
    [
        ({"mode": stat.S_IFDIR | REGULAR_FILE_MODE}, "regular file"),
        ({"mode": stat.S_IFREG | 0o640}, "0600"),
        ({"uid": os.geteuid() + 1}, "effective user"),
        ({"nlink": 2}, "exactly one"),
        ({"device": 999_999_999}, "root device"),
    ],
)
def test_regular_file_metadata_contract_rejects_each_mismatch(
    tmp_path: Path,
    replacement: dict[str, int],
    message: str,
) -> None:
    path = tmp_path / "file"
    path.write_bytes(b"")
    path.chmod(REGULAR_FILE_MODE)
    metadata = _metadata(path.stat(), **replacement)

    with pytest.raises(CheckpointMetadataError, match=message):
        checkpoint_fs._validate_regular_metadata(
            metadata,
            label="test file",
            expected_uid=os.geteuid(),
            root_device=path.stat().st_dev,
        )


def test_fstat_helpers_normalize_inspection_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail_fstat(_fd: int) -> os.stat_result:
        raise OSError(errno.EIO, "injected fstat failure")

    monkeypatch.setattr(os, "fstat", fail_fstat)
    with pytest.raises(CheckpointMetadataError, match="cannot inspect directory") as directory:
        checkpoint_fs._fstat_directory(
            7,
            label="directory",
            expected_uid=os.geteuid(),
            root_device=None,
        )
    with pytest.raises(CheckpointMetadataError, match="cannot inspect file") as regular:
        checkpoint_fs._fstat_regular(
            8,
            label="file",
            expected_uid=os.geteuid(),
            root_device=1,
        )
    assert isinstance(directory.value.__cause__, OSError)
    assert isinstance(regular.value.__cause__, OSError)


def test_directory_creation_normalizes_mkdir_failure() -> None:
    with pytest.raises(CheckpointLayoutError, match="cannot create") as captured:
        checkpoint_fs._ensure_directory_at(
            -1,
            "child",
            expected_uid=os.geteuid(),
            root_device=1,
        )
    assert isinstance(captured.value.__cause__, OSError)


def test_directory_creation_normalizes_open_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = _checkpoint_directory(tmp_path)
    parent_fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    real_open = os.open

    def fail_child_open(
        name: str | bytes | os.PathLike[str] | os.PathLike[bytes],
        flags: int,
        mode: int = 0o777,
        *,
        dir_fd: int | None = None,
    ) -> int:
        if name == "child" and flags == checkpoint_fs._DIRECTORY_FLAGS:
            raise OSError(errno.EIO, "injected open failure")
        return real_open(name, flags, mode, dir_fd=dir_fd)

    monkeypatch.setattr(os, "open", fail_child_open)
    try:
        with pytest.raises(CheckpointLayoutError, match="cannot safely open"):
            checkpoint_fs._ensure_directory_at(
                parent_fd,
                "child",
                expected_uid=os.geteuid(),
                root_device=path.stat().st_dev,
            )
    finally:
        os.close(parent_fd)


def test_directory_creation_closes_fd_when_validation_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = _checkpoint_directory(tmp_path)
    parent_fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    opened: list[int] = []
    real_open = os.open

    def record_open(
        name: str | bytes | os.PathLike[str] | os.PathLike[bytes],
        flags: int,
        mode: int = 0o777,
        *,
        dir_fd: int | None = None,
    ) -> int:
        result = real_open(name, flags, mode, dir_fd=dir_fd)
        if name == "child":
            opened.append(result)
        return result

    def reject_metadata(*_args: object, **_kwargs: object) -> os.stat_result:
        raise CheckpointMetadataError("injected metadata failure")

    monkeypatch.setattr(os, "open", record_open)
    monkeypatch.setattr(checkpoint_fs, "_fstat_directory", reject_metadata)
    try:
        with pytest.raises(CheckpointMetadataError, match="injected"):
            checkpoint_fs._ensure_directory_at(
                parent_fd,
                "child",
                expected_uid=os.geteuid(),
                root_device=path.stat().st_dev,
            )
    finally:
        os.close(parent_fd)
    assert len(opened) == 2
    for file_fd in opened:
        with pytest.raises(OSError) as captured:
            os.fstat(file_fd)
        assert captured.value.errno == errno.EBADF


def test_fchmod_empty_path_passes_exact_typed_arguments_and_clears_errno(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[int, bytes, int, int, int]] = []

    def succeed(file_fd: int, path: bytes, mode: int, flags: int) -> int:
        calls.append((file_fd, path, mode, flags, ctypes.get_errno()))
        return 0

    monkeypatch.setattr(checkpoint_fs, "_load_fchmodat", lambda: succeed)
    ctypes.set_errno(errno.EIO)

    checkpoint_fs._fchmod_empty_path(19, label="new directory")

    assert calls == [(19, b"", DIRECTORY_MODE, checkpoint_fs._AT_EMPTY_PATH, 0)]


@pytest.mark.parametrize("error_number", [errno.ENOSYS, errno.EINVAL])
def test_fchmod_empty_path_uses_exact_procfs_fallback_only_for_legacy_errno(
    monkeypatch: pytest.MonkeyPatch,
    error_number: int,
) -> None:
    chmod_calls: list[tuple[str, int]] = []

    def legacy(_fd: int, _path: bytes, _mode: int, _flags: int) -> int:
        ctypes.set_errno(error_number)
        return -1

    def record_chmod(path: str, mode: int) -> None:
        chmod_calls.append((path, mode))

    monkeypatch.setattr(checkpoint_fs, "_load_fchmodat", lambda: legacy)
    monkeypatch.setattr(os, "chmod", record_chmod)

    checkpoint_fs._fchmod_empty_path(29, label="new directory")

    assert chmod_calls == [("/proc/self/fd/29", DIRECTORY_MODE)]


@pytest.mark.parametrize("error_number", [errno.ENOSYS, errno.EINVAL])
def test_fchmod_empty_path_normalizes_failed_procfs_fallback(
    monkeypatch: pytest.MonkeyPatch,
    error_number: int,
) -> None:
    def legacy(_fd: int, _path: bytes, _mode: int, _flags: int) -> int:
        ctypes.set_errno(error_number)
        return -1

    def fail_chmod(_path: str, _mode: int) -> None:
        raise OSError(errno.ENOENT, "procfs unavailable")

    monkeypatch.setattr(checkpoint_fs, "_load_fchmodat", lambda: legacy)
    monkeypatch.setattr(os, "chmod", fail_chmod)

    with pytest.raises(CheckpointPrimitiveUnsupported, match="requires fchmodat") as captured:
        checkpoint_fs._fchmod_empty_path(31, label="new directory")
    assert isinstance(captured.value.__cause__, OSError)
    assert captured.value.__cause__.errno == errno.ENOENT


def test_fchmod_empty_path_maps_eopnotsupp_without_procfs_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unsupported(_fd: int, _path: bytes, _mode: int, _flags: int) -> int:
        ctypes.set_errno(errno.EOPNOTSUPP)
        return -1

    monkeypatch.setattr(checkpoint_fs, "_load_fchmodat", lambda: unsupported)
    monkeypatch.setattr(
        os,
        "chmod",
        lambda *_args, **_kwargs: pytest.fail("procfs fallback must not run for EOPNOTSUPP"),
    )

    with pytest.raises(CheckpointPrimitiveUnsupported, match=f"errno {errno.EOPNOTSUPP}"):
        checkpoint_fs._fchmod_empty_path(37, label="new directory")


@pytest.mark.parametrize("error_number", [errno.EPERM, errno.EIO, errno.EROFS, errno.EBADF, 0])
def test_fchmod_empty_path_preserves_fatal_operation_errno(
    monkeypatch: pytest.MonkeyPatch,
    error_number: int,
) -> None:
    def fail(_fd: int, _path: bytes, _mode: int, _flags: int) -> int:
        ctypes.set_errno(error_number)
        return -1

    monkeypatch.setattr(checkpoint_fs, "_load_fchmodat", lambda: fail)
    monkeypatch.setattr(
        os,
        "chmod",
        lambda *_args, **_kwargs: pytest.fail("procfs fallback must not run for fatal errno"),
    )

    with pytest.raises(CheckpointOperationError) as captured:
        checkpoint_fs._fchmod_empty_path(41, label="new directory")
    assert captured.value.error_number == error_number
    assert "new directory" in str(captured.value)


@pytest.mark.parametrize("failure", ["missing", "load_error"])
def test_fchmodat_loader_normalizes_missing_libc_symbol(
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
) -> None:
    if failure == "missing":
        monkeypatch.setattr(ctypes, "CDLL", lambda *_args, **_kwargs: object())
    else:

        def fail_load(*_args: object, **_kwargs: object) -> object:
            raise OSError(errno.ENOENT, "libc unavailable")

        monkeypatch.setattr(ctypes, "CDLL", fail_load)

    with pytest.raises(CheckpointPrimitiveUnsupported, match="does not expose fchmodat"):
        checkpoint_fs._load_fchmodat()


def test_created_directory_metadata_accepts_umask_restricted_mode(tmp_path: Path) -> None:
    path = _checkpoint_directory(tmp_path)
    child = path / "child"
    child.mkdir(mode=DIRECTORY_MODE)
    child.chmod(0)
    child_fd = os.open(child, os.O_PATH | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        metadata = checkpoint_fs._created_directory_metadata(
            child_fd,
            label="new directory",
            expected_uid=os.geteuid(),
            root_device=path.stat().st_dev,
        )
    finally:
        os.close(child_fd)
        child.chmod(DIRECTORY_MODE)
    assert stat.S_IMODE(metadata.st_mode) == 0


def test_created_directory_metadata_rejects_permissions_outside_0700(tmp_path: Path) -> None:
    path = _checkpoint_directory(tmp_path)
    child = path / "child"
    child.mkdir(mode=DIRECTORY_MODE)
    child.chmod(0o710)
    child_fd = os.open(child, os.O_PATH | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        with pytest.raises(CheckpointMetadataError, match="provisional mode exceeds"):
            checkpoint_fs._created_directory_metadata(
                child_fd,
                label="new directory",
                expected_uid=os.geteuid(),
                root_device=path.stat().st_dev,
            )
    finally:
        os.close(child_fd)


def test_created_directory_metadata_normalizes_fstat_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_fstat(_fd: int) -> os.stat_result:
        raise OSError(errno.EIO, "injected")

    monkeypatch.setattr(os, "fstat", fail_fstat)
    with pytest.raises(CheckpointMetadataError, match="cannot inspect new directory"):
        checkpoint_fs._created_directory_metadata(
            43,
            label="new directory",
            expected_uid=os.geteuid(),
            root_device=1,
        )


def test_same_inode_contract_rejects_device_or_inode_change(tmp_path: Path) -> None:
    path = _checkpoint_directory(tmp_path)
    expected = path.stat()
    changed_device = _metadata(expected, device=expected.st_dev + 1)
    changed_inode = _metadata(expected, inode=expected.st_ino + 1)

    for actual in (changed_device, changed_inode):
        with pytest.raises(CheckpointLayoutError, match="changed while"):
            checkpoint_fs._require_same_inode(expected, actual, label="new directory")


def test_created_directory_failure_before_mode_establishment_removes_same_inode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = _checkpoint_directory(tmp_path)
    child = path / "child"
    child.mkdir(mode=DIRECTORY_MODE)
    child.chmod(0)
    parent_fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)

    def reject_mode(_fd: int, *, label: str) -> None:
        del label
        raise CheckpointOperationError("injected mode failure", error_number=errno.EIO)

    monkeypatch.setattr(checkpoint_fs, "_fchmod_empty_path", reject_mode)
    try:
        with pytest.raises(CheckpointOperationError, match="injected mode"):
            checkpoint_fs._open_created_directory_at(
                parent_fd,
                "child",
                expected_uid=os.geteuid(),
                root_device=path.stat().st_dev,
            )
    finally:
        os.close(parent_fd)
    assert not child.exists()


def test_created_directory_failure_after_mode_establishment_preserves_partial_tree(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = _checkpoint_directory(tmp_path)
    child = path / "child"
    child.mkdir(mode=DIRECTORY_MODE)
    child.chmod(0)
    parent_fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)

    def establish_mode(path_fd: int, *, label: str) -> None:
        del label
        os.chmod(f"/proc/self/fd/{path_fd}", DIRECTORY_MODE)

    def reject_final_metadata(*_args: object, **_kwargs: object) -> os.stat_result:
        raise CheckpointMetadataError("injected final validation failure")

    monkeypatch.setattr(checkpoint_fs, "_fchmod_empty_path", establish_mode)
    monkeypatch.setattr(checkpoint_fs, "_fstat_directory", reject_final_metadata)
    try:
        with pytest.raises(CheckpointMetadataError, match="injected final"):
            checkpoint_fs._open_created_directory_at(
                parent_fd,
                "child",
                expected_uid=os.geteuid(),
                root_device=path.stat().st_dev,
            )
    finally:
        os.close(parent_fd)
    assert child.is_dir()
    assert stat.S_IMODE(child.stat().st_mode) == DIRECTORY_MODE


def test_cleanup_never_removes_a_different_inode(tmp_path: Path) -> None:
    path = _checkpoint_directory(tmp_path)
    child = path / "child"
    child.mkdir(mode=DIRECTORY_MODE)
    child.chmod(DIRECTORY_MODE)
    parent_fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        checkpoint_fs._remove_created_directory_if_same(
            parent_fd,
            "child",
            expected_device=child.stat().st_dev,
            expected_inode=child.stat().st_ino + 1,
        )
    finally:
        os.close(parent_fd)
    assert child.is_dir()


def test_cleanup_suppresses_missing_entry_error(tmp_path: Path) -> None:
    path = _checkpoint_directory(tmp_path)
    parent_fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        checkpoint_fs._remove_created_directory_if_same(
            parent_fd,
            "missing",
            expected_device=path.stat().st_dev,
            expected_inode=1,
        )
    finally:
        os.close(parent_fd)


def test_created_directory_pin_open_failure_is_normalized_without_guessing_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = _checkpoint_directory(tmp_path)
    child = path / "child"
    child.mkdir(mode=DIRECTORY_MODE)
    child.chmod(DIRECTORY_MODE)
    parent_fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    real_open = os.open

    def fail_path_open(
        name: str | bytes | os.PathLike[str] | os.PathLike[bytes],
        flags: int,
        mode: int = 0o777,
        *,
        dir_fd: int | None = None,
    ) -> int:
        if name == "child" and flags == checkpoint_fs._PATH_DIRECTORY_FLAGS:
            raise OSError(errno.EIO, "injected pin failure")
        return real_open(name, flags, mode, dir_fd=dir_fd)

    monkeypatch.setattr(os, "open", fail_path_open)
    try:
        with pytest.raises(CheckpointLayoutError) as captured:
            checkpoint_fs._open_created_directory_at(
                parent_fd,
                "child",
                expected_uid=os.geteuid(),
                root_device=path.stat().st_dev,
            )
    finally:
        os.close(parent_fd)
    assert isinstance(captured.value.__cause__, OSError)
    assert captured.value.__cause__.errno == errno.EIO
    assert child.is_dir()


def test_created_directory_non_eacces_permission_error_is_not_treated_as_umask(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = _checkpoint_directory(tmp_path)
    child = path / "child"
    child.mkdir(mode=DIRECTORY_MODE)
    child.chmod(DIRECTORY_MODE)
    parent_fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    real_open = os.open

    def deny_normal_open(
        name: str | bytes | os.PathLike[str] | os.PathLike[bytes],
        flags: int,
        mode: int = 0o777,
        *,
        dir_fd: int | None = None,
    ) -> int:
        if name == "child" and flags == checkpoint_fs._DIRECTORY_FLAGS:
            raise PermissionError(errno.EPERM, "injected policy denial")
        return real_open(name, flags, mode, dir_fd=dir_fd)

    monkeypatch.setattr(os, "open", deny_normal_open)
    try:
        with pytest.raises(CheckpointLayoutError) as captured:
            checkpoint_fs._open_created_directory_at(
                parent_fd,
                "child",
                expected_uid=os.geteuid(),
                root_device=path.stat().st_dev,
            )
    finally:
        os.close(parent_fd)
    assert isinstance(captured.value.__cause__, PermissionError)
    assert captured.value.__cause__.errno == errno.EPERM
    assert not child.exists()


def test_created_directory_cleanup_close_error_never_masks_primary_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = _checkpoint_directory(tmp_path)
    child = path / "child"
    child.mkdir(mode=DIRECTORY_MODE)
    child.chmod(DIRECTORY_MODE)
    parent_fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    opened: list[int] = []
    normal_fds: set[int] = set()
    close_error_injected = False
    real_open = os.open
    real_close = os.close

    def record_open(
        name: str | bytes | os.PathLike[str] | os.PathLike[bytes],
        flags: int,
        mode: int = 0o777,
        *,
        dir_fd: int | None = None,
    ) -> int:
        result = real_open(name, flags, mode, dir_fd=dir_fd)
        if name == "child":
            opened.append(result)
            if flags == checkpoint_fs._DIRECTORY_FLAGS:
                normal_fds.add(result)
        return result

    def reject_final_metadata(*_args: object, **_kwargs: object) -> os.stat_result:
        raise CheckpointMetadataError("primary validation failure")

    def close_then_fail_once(file_fd: int) -> None:
        nonlocal close_error_injected
        if file_fd in normal_fds and not close_error_injected:
            close_error_injected = True
            real_close(file_fd)
            raise OSError(errno.EIO, "injected cleanup close failure")
        real_close(file_fd)

    monkeypatch.setattr(os, "open", record_open)
    monkeypatch.setattr(os, "close", close_then_fail_once)
    monkeypatch.setattr(checkpoint_fs, "_fstat_directory", reject_final_metadata)
    try:
        with pytest.raises(CheckpointMetadataError, match="primary validation failure"):
            checkpoint_fs._open_created_directory_at(
                parent_fd,
                "child",
                expected_uid=os.geteuid(),
                root_device=path.stat().st_dev,
            )
    finally:
        os.close(parent_fd)
    assert close_error_injected is True
    assert len(opened) == 2
    for file_fd in opened:
        with pytest.raises(OSError) as captured:
            os.fstat(file_fd)
        assert captured.value.errno == errno.EBADF


def test_close_fds_suppresses_multiple_errors_and_skips_negative_sentinels() -> None:
    first_fd = os.open("/dev/null", os.O_RDONLY | os.O_CLOEXEC)
    second_fd = os.open("/dev/null", os.O_RDONLY | os.O_CLOEXEC)
    os.close(first_fd)
    os.close(second_fd)

    checkpoint_fs._close_fds(
        (-1, first_fd, second_fd),
        operation="test cleanup",
        suppress_errors=True,
    )


def test_close_fds_preserves_first_error_when_suppression_is_disabled() -> None:
    file_fd = os.open("/dev/null", os.O_RDONLY | os.O_CLOEXEC)
    os.close(file_fd)

    with pytest.raises(CheckpointOperationError) as captured:
        checkpoint_fs._close_fds(
            (file_fd,),
            operation="test cleanup",
            suppress_errors=False,
        )
    assert captured.value.error_number == errno.EBADF
    assert isinstance(captured.value.__cause__, OSError)


def test_close_fds_attempts_every_descriptor_and_reports_only_first_errno(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    file_fds = tuple(os.open("/dev/null", os.O_RDONLY | os.O_CLOEXEC) for _ in range(3))
    real_close = os.close
    calls: list[int] = []
    injected_errors = (errno.EIO, errno.EPERM, None)

    def close_then_maybe_fail(file_fd: int) -> None:
        call_index = len(calls)
        calls.append(file_fd)
        real_close(file_fd)
        error_number = injected_errors[call_index]
        if error_number is not None:
            raise OSError(error_number, "injected close failure")

    monkeypatch.setattr(os, "close", close_then_maybe_fail)
    with pytest.raises(CheckpointOperationError) as captured:
        checkpoint_fs._close_fds(
            file_fds,
            operation="test multi-close",
            suppress_errors=False,
        )
    assert tuple(calls) == file_fds
    assert captured.value.error_number == errno.EIO
    assert isinstance(captured.value.__cause__, OSError)
    assert captured.value.__cause__.errno == errno.EIO
    for file_fd in file_fds:
        with pytest.raises(OSError) as closed:
            os.fstat(file_fd)
        assert closed.value.errno == errno.EBADF


def test_created_directory_path_fd_close_failure_closes_return_fd_and_propagates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = _checkpoint_directory(tmp_path)
    child = path / "child"
    child.mkdir(mode=DIRECTORY_MODE)
    child.chmod(DIRECTORY_MODE)
    parent_fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    opened: list[int] = []
    path_fds: set[int] = set()
    close_error_injected = False
    real_open = os.open
    real_close = os.close

    def record_open(
        name: str | bytes | os.PathLike[str] | os.PathLike[bytes],
        flags: int,
        mode: int = 0o777,
        *,
        dir_fd: int | None = None,
    ) -> int:
        result = real_open(name, flags, mode, dir_fd=dir_fd)
        if name == "child":
            opened.append(result)
            if flags == checkpoint_fs._PATH_DIRECTORY_FLAGS:
                path_fds.add(result)
        return result

    def close_path_then_fail_once(file_fd: int) -> None:
        nonlocal close_error_injected
        if file_fd in path_fds and not close_error_injected:
            close_error_injected = True
            real_close(file_fd)
            raise OSError(errno.EIO, "injected path close failure")
        real_close(file_fd)

    monkeypatch.setattr(os, "open", record_open)
    monkeypatch.setattr(os, "close", close_path_then_fail_once)
    try:
        with pytest.raises(CheckpointOperationError) as captured:
            checkpoint_fs._open_created_directory_at(
                parent_fd,
                "child",
                expected_uid=os.geteuid(),
                root_device=path.stat().st_dev,
            )
    finally:
        os.close(parent_fd)
    assert captured.value.error_number == errno.EIO
    assert close_error_injected is True
    assert len(opened) == 2
    for file_fd in opened:
        with pytest.raises(OSError) as closed:
            os.fstat(file_fd)
        assert closed.value.errno == errno.EBADF


def test_lock_creation_normalizes_create_failure() -> None:
    with pytest.raises(CheckpointLayoutError, match=r"cannot create locks/writer\.lock"):
        checkpoint_fs._ensure_lock_file(
            -1,
            expected_uid=os.geteuid(),
            root_device=1,
        )


def test_lock_creation_closes_fd_when_exact_metadata_validation_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    locks = _checkpoint_directory(tmp_path, name="locks")
    locks_fd = os.open(locks, os.O_RDONLY | os.O_DIRECTORY)
    opened: list[int] = []
    real_open = os.open

    def record_open(
        name: str | bytes | os.PathLike[str] | os.PathLike[bytes],
        flags: int,
        mode: int = 0o777,
        *,
        dir_fd: int | None = None,
    ) -> int:
        result = real_open(name, flags, mode, dir_fd=dir_fd)
        if name == "writer.lock":
            opened.append(result)
        return result

    def reject_metadata(*_args: object, **_kwargs: object) -> os.stat_result:
        raise CheckpointMetadataError("injected lock metadata failure")

    monkeypatch.setattr(os, "open", record_open)
    monkeypatch.setattr(checkpoint_fs, "_fstat_regular", reject_metadata)
    try:
        with pytest.raises(CheckpointMetadataError, match="injected"):
            checkpoint_fs._ensure_lock_file(
                locks_fd,
                expected_uid=os.geteuid(),
                root_device=locks.stat().st_dev,
            )
    finally:
        os.close(locks_fd)
    assert len(opened) == 1
    with pytest.raises(OSError) as captured:
        os.fstat(opened[0])
    assert captured.value.errno == errno.EBADF


@pytest.mark.parametrize("helper", ["exact", "list"])
def test_directory_enumeration_normalizes_os_errors(tmp_path: Path, helper: str) -> None:
    regular_file = tmp_path / "not-a-directory"
    regular_file.write_bytes(b"")
    file_fd = os.open(regular_file, os.O_RDONLY)
    try:
        with pytest.raises(CheckpointLayoutError, match="cannot enumerate"):
            if helper == "exact":
                checkpoint_fs._validate_exact_entries(
                    file_fd,
                    frozenset(),
                    label="test",
                )
            else:
                checkpoint_fs._list_entries(
                    file_fd,
                    allowed=frozenset(),
                    label="test",
                )
    finally:
        os.close(file_fd)


@pytest.mark.parametrize("entry_name", [b"entry", _StringSubclass("entry")])
@pytest.mark.parametrize("helper", ["exact", "list"])
def test_directory_enumeration_rejects_non_exact_entry_names(
    monkeypatch: pytest.MonkeyPatch,
    entry_name: object,
    helper: str,
) -> None:
    entry = SimpleNamespace(name=entry_name)
    monkeypatch.setattr(os, "scandir", lambda _fd: cast(Any, _ScandirStub((entry,))))
    with pytest.raises(CheckpointLayoutError, match="invalid directory entries"):
        if helper == "exact":
            checkpoint_fs._validate_exact_entries(
                1,
                frozenset(("entry",)),
                label="test",
            )
        else:
            checkpoint_fs._list_entries(
                1,
                allowed=frozenset(("entry",)),
                label="test",
            )


def test_fixed_namespace_scan_stops_at_the_first_unmanaged_entry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    consumed = 0

    def entries() -> Iterator[object]:
        nonlocal consumed
        consumed += 1
        yield SimpleNamespace(name="unexpected")
        raise AssertionError("streaming validation consumed past the decisive entry")

    iterator = _ScandirStub(entries())
    monkeypatch.setattr(os, "scandir", lambda _fd: cast(Any, iterator))

    with pytest.raises(CheckpointLayoutError, match="unmanaged entry"):
        checkpoint_fs._list_entries(
            1,
            allowed=frozenset(("expected",)),
            label="test",
        )
    assert consumed == 1


def test_fixed_namespace_exact_validation_rejects_a_missing_entry(tmp_path: Path) -> None:
    directory_fd = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        with pytest.raises(CheckpointLayoutError, match="do not match"):
            checkpoint_fs._validate_exact_entries(
                directory_fd,
                frozenset(("missing",)),
                label="test",
            )
    finally:
        os.close(directory_fd)


def test_root_detects_metadata_changes_after_open(tmp_path: Path) -> None:
    path = _checkpoint_directory(tmp_path)
    root = PinnedCheckpointRoot(path)
    path.chmod(0o750)
    try:
        with pytest.raises(CheckpointMetadataError, match="0700"):
            root.validate_initialized()
    finally:
        path.chmod(DIRECTORY_MODE)
        root.close()


def test_root_detects_a_device_change_even_after_metadata_helper_returns(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = _checkpoint_directory(tmp_path)
    root = PinnedCheckpointRoot(path)
    original_fstat_directory = checkpoint_fs._fstat_directory
    pinned_device = root.device

    def report_changed_device(
        directory_fd: int,
        *,
        label: str,
        expected_uid: int,
        root_device: int | None,
    ) -> os.stat_result:
        metadata = original_fstat_directory(
            directory_fd,
            label=label,
            expected_uid=expected_uid,
            root_device=None,
        )
        return _metadata(metadata, device=pinned_device + 1)

    monkeypatch.setattr(checkpoint_fs, "_fstat_directory", report_changed_device)
    with pytest.raises(CheckpointMetadataError, match="device changed"):
        root.validate_initialized()
    root.close()


def test_root_capability_rejects_simulated_postfork_use(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = _checkpoint_directory(tmp_path)
    root = PinnedCheckpointRoot(path)
    parent_pid = os.getpid()
    monkeypatch.setattr(os, "getpid", lambda: parent_pid + 1)

    with pytest.raises(CheckpointLifecycleError, match="after fork"):
        root.fileno()
    with pytest.raises(CheckpointLifecycleError, match="after fork"):
        root.initialize()

    root.close()


@pytest.mark.parametrize(
    "copier",
    [copy.copy, copy.deepcopy, pickle.dumps],
    ids=["copy", "deepcopy", "pickle"],
)
def test_root_capability_cannot_be_copied_or_pickled(
    tmp_path: Path,
    copier: Callable[[object], object],
) -> None:
    path = _checkpoint_directory(tmp_path)
    root = PinnedCheckpointRoot(path)

    with pytest.raises(TypeError):
        copier(root)

    assert root.closed is False
    root.close()


def test_root_capability_rejects_direct_reduce_protocol(tmp_path: Path) -> None:
    path = _checkpoint_directory(tmp_path)
    root = PinnedCheckpointRoot(path)

    with pytest.raises(TypeError, match="cannot be serialized"):
        root.__reduce__()

    root.close()


def test_root_capability_rejects_effective_uid_drift(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = _checkpoint_directory(tmp_path)
    root = PinnedCheckpointRoot(path)
    original_euid = os.geteuid()
    monkeypatch.setattr(os, "geteuid", lambda: original_euid + 1)

    with pytest.raises(CheckpointLifecycleError, match=r"effective.?user"):
        root.fileno()
    with pytest.raises(CheckpointLifecycleError, match=r"effective.?user"):
        root.validate_initialized()

    root.close()


def test_abandoned_root_destructor_closes_its_descriptor(tmp_path: Path) -> None:
    path = _checkpoint_directory(tmp_path)
    root = PinnedCheckpointRoot(path)
    root_fd = root.fileno()

    del root
    gc.collect()

    with pytest.raises(OSError) as captured:
        os.fstat(root_fd)
    assert captured.value.errno == errno.EBADF


def test_closed_root_destructor_cannot_close_a_reused_descriptor(tmp_path: Path) -> None:
    path = _checkpoint_directory(tmp_path)
    root = PinnedCheckpointRoot(path)
    root_fd = root.fileno()
    root.close()
    reused_fds: list[int] = []
    try:
        while root_fd not in reused_fds:
            reused_fds.append(os.open("/dev/null", os.O_RDONLY | os.O_CLOEXEC))
            assert len(reused_fds) <= 4
        del root
        gc.collect()
        for reused_fd in reused_fds:
            os.fstat(reused_fd)
    finally:
        for reused_fd in reversed(reused_fds):
            os.close(reused_fd)


def test_root_destructor_suppresses_an_already_closed_fd_error(tmp_path: Path) -> None:
    path = _checkpoint_directory(tmp_path)
    root = PinnedCheckpointRoot(path)
    os.close(root.fileno())

    root.__del__()

    assert root.closed is True


def test_partial_root_destructor_suppresses_a_missing_fd() -> None:
    partial = PinnedCheckpointRoot.__new__(PinnedCheckpointRoot)
    partial._closed = False

    partial.__del__()

    assert partial.closed is True


def test_failed_root_constructor_closes_local_fd_and_is_gc_safe(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = _checkpoint_directory(tmp_path)
    opened_fds: list[int] = []
    partial_instances: list[PinnedCheckpointRoot] = []
    real_open = os.open

    class CapturingRoot(PinnedCheckpointRoot):
        def __new__(cls, constructor_path: object) -> CapturingRoot:
            del constructor_path
            instance = super().__new__(cls)
            partial_instances.append(instance)
            return instance

    def record_open(
        name: str | bytes | os.PathLike[str] | os.PathLike[bytes],
        flags: int,
        mode: int = 0o777,
        *,
        dir_fd: int | None = None,
    ) -> int:
        result = real_open(name, flags, mode, dir_fd=dir_fd)
        if name == os.fspath(path):
            opened_fds.append(result)
        return result

    def reject_root_metadata(*_args: object, **_kwargs: object) -> os.stat_result:
        raise CheckpointMetadataError("injected constructor failure")

    monkeypatch.setattr(os, "open", record_open)
    monkeypatch.setattr(checkpoint_fs, "_fstat_directory", reject_root_metadata)
    with pytest.raises(CheckpointMetadataError, match="injected constructor"):
        CapturingRoot(path)
    assert len(opened_fds) == len(partial_instances) == 1
    with pytest.raises(OSError) as captured:
        os.fstat(opened_fds[0])
    assert captured.value.errno == errno.EBADF
    partial = partial_instances.pop()
    assert not hasattr(partial, "_closed")
    del partial
    gc.collect()


def test_root_direct_close_failure_is_typed_and_marks_capability_closed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = _checkpoint_directory(tmp_path)
    root = PinnedCheckpointRoot(path)
    root_fd = root.fileno()
    close_fault = _CloseFault(error_number=errno.EIO)
    close_fault.enabled = True
    monkeypatch.setattr(os, "close", close_fault)

    with pytest.raises(CheckpointOperationError) as captured:
        root.close()
    assert captured.value.error_number == errno.EIO
    assert root.closed is True
    assert close_fault.calls == [root_fd]
    with pytest.raises(OSError) as closed:
        os.fstat(root_fd)
    assert closed.value.errno == errno.EBADF
    root.close()


def test_root_clean_context_exit_surfaces_typed_close_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = _checkpoint_directory(tmp_path)
    root = PinnedCheckpointRoot(path)
    root_fd = root.fileno()
    close_fault = _CloseFault(error_number=errno.EROFS)
    close_fault.enabled = True
    monkeypatch.setattr(os, "close", close_fault)

    with pytest.raises(CheckpointOperationError) as captured:
        with root:
            pass
    assert captured.value.error_number == errno.EROFS
    assert root.closed is True
    assert close_fault.calls == [root_fd]


def test_root_exception_exit_preserves_body_error_over_close_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = _checkpoint_directory(tmp_path)
    root = PinnedCheckpointRoot(path)
    root_fd = root.fileno()
    close_fault = _CloseFault(error_number=errno.EIO)
    close_fault.enabled = True
    primary = RuntimeError("primary root body failure")
    monkeypatch.setattr(os, "close", close_fault)

    with pytest.raises(RuntimeError, match="primary root body failure") as captured:
        with root:
            raise primary
    assert captured.value is primary
    assert root.closed is True
    assert close_fault.calls == [root_fd]


def test_root_exception_exit_is_a_noop_if_body_already_closed_capability(tmp_path: Path) -> None:
    path = _checkpoint_directory(tmp_path)
    root = PinnedCheckpointRoot(path)
    primary = RuntimeError("primary after root close")

    with pytest.raises(RuntimeError, match="primary after root close") as captured:
        with root:
            root.close()
            raise primary
    assert captured.value is primary
    assert root.closed is True


def test_initialization_builds_the_exact_private_layout(tmp_path: Path) -> None:
    path = _checkpoint_directory(tmp_path)

    with PinnedCheckpointRoot(path) as root:
        root.initialize()
        root.validate_initialized()

    assert {entry.name for entry in path.iterdir()} == set(TOP_LEVEL_DIRECTORIES)
    assert {entry.name for entry in (path / "objects").iterdir()} == {"sha256"}
    assert {entry.name for entry in (path / "locks").iterdir()} == {"writer.lock"}
    for relative in (*TOP_LEVEL_DIRECTORIES, "objects/sha256"):
        metadata = (path / relative).stat()
        assert stat.S_ISDIR(metadata.st_mode)
        assert stat.S_IMODE(metadata.st_mode) == DIRECTORY_MODE
        assert metadata.st_uid == os.geteuid()
        assert metadata.st_dev == path.stat().st_dev
    lock_metadata = (path / "locks" / "writer.lock").stat()
    assert stat.S_ISREG(lock_metadata.st_mode)
    assert stat.S_IMODE(lock_metadata.st_mode) == REGULAR_FILE_MODE
    assert lock_metadata.st_uid == os.geteuid()
    assert lock_metadata.st_nlink == 1
    assert lock_metadata.st_dev == path.stat().st_dev
    assert lock_metadata.st_size == 0


def test_initialization_is_idempotent_without_replacing_entries(tmp_path: Path) -> None:
    path, root = _initialized_root(tmp_path)
    before = {
        os.fspath(entry.relative_to(path)): entry.stat().st_ino
        for entry in (
            *(path / name for name in TOP_LEVEL_DIRECTORIES),
            path / "objects" / "sha256",
            path / "locks" / "writer.lock",
        )
    }

    root.initialize()

    after = {relative: (path / relative).stat().st_ino for relative in before}
    assert after == before
    root.close()


def test_initialization_overrides_a_restrictive_umask_for_exact_modes(tmp_path: Path) -> None:
    path = _checkpoint_directory(tmp_path)
    root = PinnedCheckpointRoot(path)
    previous_umask = os.umask(0o777)
    try:
        root.initialize()
    finally:
        os.umask(previous_umask)
        root.close()

    assert all(
        stat.S_IMODE((path / relative).stat().st_mode) == DIRECTORY_MODE
        for relative in (*TOP_LEVEL_DIRECTORIES, "objects/sha256")
    )
    assert stat.S_IMODE((path / "locks" / "writer.lock").stat().st_mode) == REGULAR_FILE_MODE


def test_initialization_completes_a_valid_partial_tree_without_replacement(tmp_path: Path) -> None:
    path = _checkpoint_directory(tmp_path)
    objects = path / "objects"
    objects.mkdir(mode=DIRECTORY_MODE)
    objects.chmod(DIRECTORY_MODE)
    sha256 = objects / "sha256"
    sha256.mkdir(mode=DIRECTORY_MODE)
    sha256.chmod(DIRECTORY_MODE)
    manifests = path / "manifests"
    manifests.mkdir(mode=DIRECTORY_MODE)
    manifests.chmod(DIRECTORY_MODE)
    preserved = {
        objects: objects.stat().st_ino,
        sha256: sha256.stat().st_ino,
        manifests: manifests.stat().st_ino,
    }

    with PinnedCheckpointRoot(path) as root:
        root.initialize()
        root.validate_initialized()

    assert all(entry.stat().st_ino == inode for entry, inode in preserved.items())


def test_initialization_completes_existing_empty_objects_and_locks_directories(
    tmp_path: Path,
) -> None:
    path = _checkpoint_directory(tmp_path)
    for name in ("objects", "locks"):
        child = path / name
        child.mkdir(mode=DIRECTORY_MODE)
        child.chmod(DIRECTORY_MODE)

    with PinnedCheckpointRoot(path) as root:
        root.initialize()
        root.validate_initialized()

    assert {entry.name for entry in (path / "objects").iterdir()} == {"sha256"}
    assert {entry.name for entry in (path / "locks").iterdir()} == {"writer.lock"}


def test_preflight_rejects_an_unmanaged_root_entry_without_mutation(tmp_path: Path) -> None:
    path = _checkpoint_directory(tmp_path)
    unmanaged = path / "surprise"
    unmanaged.write_bytes(b"do not touch")
    before = _tree_signature(path)

    with PinnedCheckpointRoot(path) as root:
        with pytest.raises(CheckpointLayoutError, match="unmanaged"):
            root.initialize()

    assert _tree_signature(path) == before
    assert unmanaged.read_bytes() == b"do not touch"


@pytest.mark.parametrize("kind", ["file", "symlink", "fifo", "wrong_mode"])
def test_preflight_rejects_a_malformed_fixed_directory_without_mutation(
    tmp_path: Path,
    kind: str,
) -> None:
    path = _checkpoint_directory(tmp_path)
    objects = path / "objects"
    if kind == "file":
        objects.write_bytes(b"not a directory")
    elif kind == "symlink":
        target = _checkpoint_directory(tmp_path, name="outside")
        objects.symlink_to(target, target_is_directory=True)
    elif kind == "fifo":
        os.mkfifo(objects, REGULAR_FILE_MODE)
    else:
        objects.mkdir(mode=0o750)
        objects.chmod(0o750)
    before = _tree_signature(path)

    with PinnedCheckpointRoot(path) as root:
        with pytest.raises((CheckpointLayoutError, CheckpointMetadataError)):
            root.initialize()

    assert _tree_signature(path) == before
    assert {entry.name for entry in path.iterdir()} == {"objects"}


def test_preflight_rejects_unmanaged_objects_content_without_mutation(tmp_path: Path) -> None:
    path = _checkpoint_directory(tmp_path)
    objects = path / "objects"
    objects.mkdir(mode=DIRECTORY_MODE)
    objects.chmod(DIRECTORY_MODE)
    (objects / "unexpected").write_bytes(b"preserve")
    before = _tree_signature(path)

    with PinnedCheckpointRoot(path) as root:
        with pytest.raises(CheckpointLayoutError, match="unmanaged entry"):
            root.initialize()

    assert _tree_signature(path) == before
    assert {entry.name for entry in path.iterdir()} == {"objects"}


@pytest.mark.parametrize("kind", ["directory", "symlink", "wrong_mode", "hard_link"])
def test_preflight_rejects_a_malformed_existing_lock_without_mutation(
    tmp_path: Path,
    kind: str,
) -> None:
    path = _checkpoint_directory(tmp_path)
    locks = path / "locks"
    locks.mkdir(mode=DIRECTORY_MODE)
    locks.chmod(DIRECTORY_MODE)
    lock_path = locks / "writer.lock"
    if kind == "directory":
        lock_path.mkdir(mode=DIRECTORY_MODE)
    elif kind == "symlink":
        target = tmp_path / "outside-lock"
        target.write_bytes(b"")
        lock_path.symlink_to(target)
    else:
        lock_path.write_bytes(b"")
        lock_path.chmod(REGULAR_FILE_MODE if kind == "hard_link" else 0o640)
        if kind == "hard_link":
            os.link(lock_path, tmp_path / "second-link")
    before = _tree_signature(path)

    with PinnedCheckpointRoot(path) as root:
        with pytest.raises((CheckpointLayoutError, CheckpointMetadataError)):
            root.initialize()

    assert _tree_signature(path) == before
    assert {entry.name for entry in path.iterdir()} == {"locks"}


def test_preflight_rejects_unmanaged_locks_content_without_mutation(tmp_path: Path) -> None:
    path = _checkpoint_directory(tmp_path)
    locks = path / "locks"
    locks.mkdir(mode=DIRECTORY_MODE)
    locks.chmod(DIRECTORY_MODE)
    (locks / "other.lock").write_bytes(b"")
    before = _tree_signature(path)

    with PinnedCheckpointRoot(path) as root:
        with pytest.raises(CheckpointLayoutError, match="unmanaged entry"):
            root.initialize()

    assert _tree_signature(path) == before


def test_read_only_validation_refuses_partial_layout_without_creating_entries(
    tmp_path: Path,
) -> None:
    path = _checkpoint_directory(tmp_path)
    objects = path / "objects"
    objects.mkdir(mode=DIRECTORY_MODE)
    objects.chmod(DIRECTORY_MODE)
    before = _tree_signature(path)

    with PinnedCheckpointRoot(path) as root:
        with pytest.raises(CheckpointLayoutError):
            root.validate_initialized()

    assert _tree_signature(path) == before


@pytest.mark.parametrize(
    ("relative", "name"),
    [("", "extra"), ("objects", "extra"), ("locks", "extra")],
)
def test_read_only_validation_rejects_unmanaged_authority_entries(
    tmp_path: Path,
    relative: str,
    name: str,
) -> None:
    path, root = _initialized_root(tmp_path)
    extra = path / relative / name
    extra.write_bytes(b"")

    with pytest.raises(CheckpointLayoutError, match="unmanaged entry"):
        root.validate_initialized()

    assert extra.exists()
    root.close()


def test_preflight_multi_close_continues_and_preserves_primary_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _path, root = _initialized_root(tmp_path)
    close_fault = _CloseFault()
    opened_fds: list[int] = []
    real_open = os.open
    real_list_entries = checkpoint_fs._list_entries

    def record_open(
        name: str | bytes | os.PathLike[str] | os.PathLike[bytes],
        flags: int,
        mode: int = 0o777,
        *,
        dir_fd: int | None = None,
    ) -> int:
        result = real_open(name, flags, mode, dir_fd=dir_fd)
        opened_fds.append(result)
        return result

    def fail_after_multiple_opens(
        directory_fd: int,
        *,
        allowed: frozenset[str],
        label: str,
    ) -> frozenset[str]:
        if label == "locks":
            close_fault.enabled = True
            raise CheckpointLayoutError("primary preflight failure")
        return real_list_entries(directory_fd, allowed=allowed, label=label)

    monkeypatch.setattr(os, "open", record_open)
    monkeypatch.setattr(os, "close", close_fault)
    monkeypatch.setattr(checkpoint_fs, "_list_entries", fail_after_multiple_opens)
    with pytest.raises(CheckpointLayoutError, match="primary preflight failure"):
        root.initialize()
    assert len(opened_fds) >= 7
    assert close_fault.calls == list(reversed(opened_fds))
    for file_fd in opened_fds:
        with pytest.raises(OSError) as closed:
            os.fstat(file_fd)
        assert closed.value.errno == errno.EBADF
    close_fault.enabled = False
    root.close()


def test_initialization_multi_close_continues_and_preserves_primary_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _path, root = _initialized_root(tmp_path)
    close_fault = _CloseFault()
    opened_fds: list[int] = []
    recording = False
    real_open = os.open
    real_preflight = checkpoint_fs._preflight_initialization

    def record_main_open(
        name: str | bytes | os.PathLike[str] | os.PathLike[bytes],
        flags: int,
        mode: int = 0o777,
        *,
        dir_fd: int | None = None,
    ) -> int:
        result = real_open(name, flags, mode, dir_fd=dir_fd)
        if recording:
            opened_fds.append(result)
        return result

    def finish_preflight(
        root_fd: int,
        *,
        expected_uid: int,
        root_device: int,
    ) -> None:
        nonlocal recording
        real_preflight(
            root_fd,
            expected_uid=expected_uid,
            root_device=root_device,
        )
        recording = True

    def fail_fsync(_file_fd: int, *, label: str) -> None:
        del label
        close_fault.enabled = True
        raise CheckpointOperationError("primary initialization failure", error_number=errno.ENOSPC)

    monkeypatch.setattr(os, "open", record_main_open)
    monkeypatch.setattr(os, "close", close_fault)
    monkeypatch.setattr(checkpoint_fs, "_preflight_initialization", finish_preflight)
    monkeypatch.setattr(checkpoint_fs, "_fsync", fail_fsync)
    with pytest.raises(
        CheckpointOperationError, match="primary initialization failure"
    ) as captured:
        root.initialize()
    assert captured.value.error_number == errno.ENOSPC
    assert len(opened_fds) == 8
    assert close_fault.calls == list(reversed(opened_fds))
    for file_fd in opened_fds:
        with pytest.raises(OSError) as closed:
            os.fstat(file_fd)
        assert closed.value.errno == errno.EBADF
    close_fault.enabled = False
    root.close()


def test_validation_multi_close_continues_and_preserves_primary_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _path, root = _initialized_root(tmp_path)
    close_fault = _CloseFault()
    opened_fds: list[int] = []
    real_open = os.open
    real_validate_entries = checkpoint_fs._validate_exact_entries

    def record_open(
        name: str | bytes | os.PathLike[str] | os.PathLike[bytes],
        flags: int,
        mode: int = 0o777,
        *,
        dir_fd: int | None = None,
    ) -> int:
        result = real_open(name, flags, mode, dir_fd=dir_fd)
        opened_fds.append(result)
        return result

    def fail_last_validation(
        directory_fd: int,
        expected: frozenset[str],
        *,
        label: str,
    ) -> None:
        if label == "locks":
            close_fault.enabled = True
            raise CheckpointLayoutError("primary validation failure")
        real_validate_entries(directory_fd, expected, label=label)

    monkeypatch.setattr(os, "open", record_open)
    monkeypatch.setattr(os, "close", close_fault)
    monkeypatch.setattr(checkpoint_fs, "_validate_exact_entries", fail_last_validation)
    with pytest.raises(CheckpointLayoutError, match="primary validation failure"):
        root.validate_initialized()
    assert len(opened_fds) == 8
    assert close_fault.calls == list(reversed(opened_fds))
    for file_fd in opened_fds:
        with pytest.raises(OSError) as closed:
            os.fstat(file_fd)
        assert closed.value.errno == errno.EBADF
    close_fault.enabled = False
    root.close()


def test_every_successful_initialization_fsyncs_the_full_contract_in_order(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = _checkpoint_directory(tmp_path)
    root = PinnedCheckpointRoot(path)
    labels: list[str] = []

    def record_fsync(_fd: int, *, label: str) -> None:
        labels.append(label)

    monkeypatch.setattr(checkpoint_fs, "_fsync", record_fsync)
    root.initialize()
    assert tuple(labels) == FSYNC_LABELS

    labels.clear()
    root.initialize()
    assert tuple(labels) == FSYNC_LABELS
    root.close()


@pytest.mark.parametrize("failure_index", range(len(FSYNC_LABELS)))
def test_fsync_failure_never_suppresses_a_full_retry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure_index: int,
) -> None:
    path = _checkpoint_directory(tmp_path)
    root = PinnedCheckpointRoot(path)
    calls: list[str] = []
    should_fail = True

    def fail_once(_fd: int, *, label: str) -> None:
        nonlocal should_fail
        calls.append(label)
        if should_fail and len(calls) - 1 == failure_index:
            should_fail = False
            raise CheckpointOperationError("injected fsync failure", error_number=errno.EIO)

    monkeypatch.setattr(checkpoint_fs, "_fsync", fail_once)
    with pytest.raises(CheckpointOperationError, match="injected"):
        root.initialize()
    assert tuple(calls) == FSYNC_LABELS[: failure_index + 1]

    calls.clear()
    root.initialize()
    assert tuple(calls) == FSYNC_LABELS
    root.validate_initialized()
    root.close()


def test_real_fsync_error_preserves_errno_and_a_later_retry_succeeds(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _path, root = _initialized_root(tmp_path)
    real_fsync = os.fsync

    def fail_fsync(_fd: int) -> None:
        raise OSError(errno.EIO, "injected")

    monkeypatch.setattr(os, "fsync", fail_fsync)
    with pytest.raises(CheckpointOperationError) as captured:
        root.initialize()
    assert captured.value.error_number == errno.EIO
    assert isinstance(captured.value.__cause__, OSError)

    monkeypatch.setattr(os, "fsync", real_fsync)
    root.initialize()
    root.close()


def test_initialization_wraps_raw_os_errors_and_closes_partial_descriptors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = _checkpoint_directory(tmp_path)
    root = PinnedCheckpointRoot(path)
    sync_fds: list[int] = []

    def fail_with_raw_os_error(file_fd: int, *, label: str) -> None:
        del label
        sync_fds.append(file_fd)
        raise OSError(errno.ENOSPC, "injected raw failure")

    monkeypatch.setattr(checkpoint_fs, "_fsync", fail_with_raw_os_error)
    with pytest.raises(CheckpointOperationError) as captured:
        root.initialize()
    assert captured.value.error_number == errno.ENOSPC
    assert isinstance(captured.value.__cause__, OSError)
    assert len(sync_fds) == 1
    with pytest.raises(OSError) as closed:
        os.fstat(sync_fds[0])
    assert closed.value.errno == errno.EBADF
    root.close()


def test_initialization_closes_no_uncreated_children_after_early_os_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = _checkpoint_directory(tmp_path)
    root = PinnedCheckpointRoot(path)

    def fail_before_opening_children(*_args: object, **_kwargs: object) -> int:
        raise OSError(errno.ENOSPC, "injected early failure")

    monkeypatch.setattr(checkpoint_fs, "_ensure_directory_at", fail_before_opening_children)
    with pytest.raises(CheckpointOperationError) as captured:
        root.initialize()
    assert captured.value.error_number == errno.ENOSPC
    assert tuple(path.iterdir()) == ()
    root.close()


def test_acquire_lock_locks_directory_close_failure_closes_lock_fd(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _path, root = _initialized_root(tmp_path)
    close_fault = _CloseFault()
    opened_fds: list[int] = []
    recording = False
    real_open = os.open
    real_validate = PinnedCheckpointRoot.validate_initialized

    def finish_validation(capability: PinnedCheckpointRoot) -> None:
        nonlocal recording
        real_validate(capability)
        recording = True

    def record_lock_open(
        name: str | bytes | os.PathLike[str] | os.PathLike[bytes],
        flags: int,
        mode: int = 0o777,
        *,
        dir_fd: int | None = None,
    ) -> int:
        result = real_open(name, flags, mode, dir_fd=dir_fd)
        if recording:
            opened_fds.append(result)
            if name == "writer.lock":
                close_fault.enabled = True
        return result

    monkeypatch.setattr(PinnedCheckpointRoot, "validate_initialized", finish_validation)
    monkeypatch.setattr(os, "open", record_lock_open)
    monkeypatch.setattr(os, "close", close_fault)
    monkeypatch.setattr(
        fcntl,
        "flock",
        lambda *_args: pytest.fail("flock must not run after locks-directory close failure"),
    )
    with pytest.raises(CheckpointOperationError) as captured:
        root.acquire_lock("shared", timeout_seconds=0.0)
    assert captured.value.error_number == errno.EIO
    assert len(opened_fds) == 2
    assert close_fault.calls == opened_fds
    for file_fd in opened_fds:
        with pytest.raises(OSError) as closed:
            os.fstat(file_fd)
        assert closed.value.errno == errno.EBADF
    close_fault.enabled = False
    root.close()


def test_acquire_lock_open_primary_error_survives_locks_directory_close_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _path, root = _initialized_root(tmp_path)
    close_fault = _CloseFault()
    opened_fds: list[int] = []
    recording = False
    real_open = os.open
    real_validate = PinnedCheckpointRoot.validate_initialized
    real_open_lock_file = checkpoint_fs._open_lock_file

    def finish_validation(capability: PinnedCheckpointRoot) -> None:
        nonlocal recording
        real_validate(capability)
        recording = True

    def record_open(
        name: str | bytes | os.PathLike[str] | os.PathLike[bytes],
        flags: int,
        mode: int = 0o777,
        *,
        dir_fd: int | None = None,
    ) -> int:
        result = real_open(name, flags, mode, dir_fd=dir_fd)
        if recording:
            opened_fds.append(result)
        return result

    def fail_lock_open(
        locks_fd: int,
        *,
        expected_uid: int,
        root_device: int,
    ) -> int:
        if recording:
            close_fault.enabled = True
            raise CheckpointLayoutError("primary lock-open failure")
        return real_open_lock_file(
            locks_fd,
            expected_uid=expected_uid,
            root_device=root_device,
        )

    monkeypatch.setattr(PinnedCheckpointRoot, "validate_initialized", finish_validation)
    monkeypatch.setattr(os, "open", record_open)
    monkeypatch.setattr(os, "close", close_fault)
    monkeypatch.setattr(checkpoint_fs, "_open_lock_file", fail_lock_open)
    with pytest.raises(CheckpointLayoutError, match="primary lock-open failure"):
        root.acquire_lock("shared", timeout_seconds=0.0)
    assert len(opened_fds) == 1
    assert close_fault.calls == opened_fds
    with pytest.raises(OSError) as closed:
        os.fstat(opened_fds[0])
    assert closed.value.errno == errno.EBADF
    close_fault.enabled = False
    root.close()


def test_shared_locks_coexist_and_block_exclusive_lock(tmp_path: Path) -> None:
    _path, root = _initialized_root(tmp_path)

    with root.acquire_lock("shared", timeout_seconds=0.0) as first:
        with root.acquire_lock("shared", timeout_seconds=0.0) as second:
            assert first.mode == second.mode == "shared"
            assert first.root is second.root is root
            assert first.closed is False
            assert not hasattr(first, "fileno")
            with pytest.raises(CheckpointLockTimeoutError):
                root.acquire_lock("exclusive", timeout_seconds=0.0)

    with root.acquire_lock("exclusive", timeout_seconds=0.0) as acquired:
        assert acquired.mode == "exclusive"
    root.close()


def test_exclusive_lock_blocks_both_lock_modes_until_close(tmp_path: Path) -> None:
    _path, root = _initialized_root(tmp_path)
    exclusive = root.acquire_lock("exclusive", timeout_seconds=0.0)

    for mode in ("shared", "exclusive"):
        with pytest.raises(CheckpointLockTimeoutError):
            root.acquire_lock(mode, timeout_seconds=0.0)

    exclusive.close()
    exclusive.close()
    assert exclusive.closed is True
    with root.acquire_lock("shared", timeout_seconds=0.0):
        pass
    root.close()


@pytest.mark.parametrize("mode", ["", "read", "EXCLUSIVE", 1, True, _StringSubclass("shared")])
def test_lock_mode_must_be_one_exact_supported_string(tmp_path: Path, mode: object) -> None:
    _path, root = _initialized_root(tmp_path)

    with pytest.raises(CheckpointLifecycleError, match="lock mode"):
        root.acquire_lock(cast(Any, mode), timeout_seconds=0.0)

    root.close()


@pytest.mark.parametrize(
    "timeout",
    [
        -1,
        int(MAX_LOCK_TIMEOUT_SECONDS) + 1,
        pytest.param(10**10_000, id="huge-int"),
        -0.1,
        MAX_LOCK_TIMEOUT_SECONDS + 0.1,
        float("nan"),
        float("inf"),
        -float("inf"),
        True,
        "1",
        None,
    ],
)
def test_lock_timeout_is_a_bounded_finite_plain_number(tmp_path: Path, timeout: object) -> None:
    _path, root = _initialized_root(tmp_path)

    with pytest.raises(CheckpointLifecycleError, match="timeout"):
        root.acquire_lock("shared", timeout_seconds=cast(Any, timeout))

    root.close()


def test_lock_accepts_the_timeout_boundaries(tmp_path: Path) -> None:
    _path, root = _initialized_root(tmp_path)

    with root.acquire_lock("shared", timeout_seconds=0):
        pass
    with root.acquire_lock("shared", timeout_seconds=MAX_LOCK_TIMEOUT_SECONDS):
        pass
    root.close()


def test_lock_capability_rejects_closed_and_root_closed_use(tmp_path: Path) -> None:
    _path, root = _initialized_root(tmp_path)
    lock = root.acquire_lock("shared", timeout_seconds=0.0)
    lock.close()

    for operation in (lambda: lock.mode, lambda: lock.root, lock.__enter__):
        with pytest.raises(CheckpointLifecycleError, match="closed"):
            operation()

    second = root.acquire_lock("shared", timeout_seconds=0.0)
    root.close()
    with pytest.raises(CheckpointLifecycleError, match="root capability is closed"):
        _ = second.mode
    second.close()


def test_lock_direct_close_failure_is_typed_and_marks_capability_closed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _path, root = _initialized_root(tmp_path)
    flock_fds: list[int] = []
    real_flock = fcntl.flock

    def record_flock(file_fd: int, operation: int) -> None:
        flock_fds.append(file_fd)
        real_flock(file_fd, operation)

    monkeypatch.setattr(fcntl, "flock", record_flock)
    lock = root.acquire_lock("shared", timeout_seconds=0.0)
    close_fault = _CloseFault(error_number=errno.EIO)
    close_fault.enabled = True
    monkeypatch.setattr(os, "close", close_fault)

    with pytest.raises(CheckpointOperationError) as captured:
        lock.close()
    assert captured.value.error_number == errno.EIO
    assert lock.closed is True
    assert close_fault.calls == flock_fds
    with pytest.raises(OSError) as closed:
        os.fstat(flock_fds[0])
    assert closed.value.errno == errno.EBADF
    lock.close()
    close_fault.enabled = False
    root.close()


def test_lock_clean_context_exit_surfaces_typed_close_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _path, root = _initialized_root(tmp_path)
    flock_fds: list[int] = []
    real_flock = fcntl.flock

    def record_flock(file_fd: int, operation: int) -> None:
        flock_fds.append(file_fd)
        real_flock(file_fd, operation)

    monkeypatch.setattr(fcntl, "flock", record_flock)
    lock = root.acquire_lock("shared", timeout_seconds=0.0)
    close_fault = _CloseFault(error_number=errno.EROFS)
    close_fault.enabled = True
    monkeypatch.setattr(os, "close", close_fault)

    with pytest.raises(CheckpointOperationError) as captured:
        with lock:
            pass
    assert captured.value.error_number == errno.EROFS
    assert lock.closed is True
    assert close_fault.calls == flock_fds
    close_fault.enabled = False
    root.close()


def test_lock_exception_exit_preserves_body_error_over_close_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _path, root = _initialized_root(tmp_path)
    flock_fds: list[int] = []
    real_flock = fcntl.flock

    def record_flock(file_fd: int, operation: int) -> None:
        flock_fds.append(file_fd)
        real_flock(file_fd, operation)

    monkeypatch.setattr(fcntl, "flock", record_flock)
    lock = root.acquire_lock("shared", timeout_seconds=0.0)
    close_fault = _CloseFault(error_number=errno.EIO)
    close_fault.enabled = True
    primary = RuntimeError("primary lock body failure")
    monkeypatch.setattr(os, "close", close_fault)

    with pytest.raises(RuntimeError, match="primary lock body failure") as captured:
        with lock:
            raise primary
    assert captured.value is primary
    assert lock.closed is True
    assert close_fault.calls == flock_fds
    close_fault.enabled = False
    root.close()


def test_lock_exception_exit_is_a_noop_if_body_already_closed_capability(
    tmp_path: Path,
) -> None:
    _path, root = _initialized_root(tmp_path)
    lock = root.acquire_lock("shared", timeout_seconds=0.0)
    primary = RuntimeError("primary after lock close")

    with pytest.raises(RuntimeError, match="primary after lock close") as captured:
        with lock:
            lock.close()
            raise primary
    assert captured.value is primary
    assert lock.closed is True
    root.close()


def test_lock_capability_rejects_simulated_postfork_use(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _path, root = _initialized_root(tmp_path)
    lock = root.acquire_lock("shared", timeout_seconds=0.0)
    parent_pid = os.getpid()
    monkeypatch.setattr(os, "getpid", lambda: parent_pid + 1)

    with pytest.raises(CheckpointLifecycleError, match="after fork"):
        _ = lock.mode

    lock.close()
    root.close()


@pytest.mark.parametrize(
    "copier",
    [copy.copy, copy.deepcopy, pickle.dumps],
    ids=["copy", "deepcopy", "pickle"],
)
def test_lock_capability_cannot_be_copied_or_pickled(
    tmp_path: Path,
    copier: Callable[[object], object],
) -> None:
    _path, root = _initialized_root(tmp_path)
    lock = root.acquire_lock("shared", timeout_seconds=0.0)

    with pytest.raises(TypeError):
        copier(lock)

    assert lock.mode == "shared"
    lock.close()
    root.close()


def test_lock_capability_rejects_direct_reduce_protocol(tmp_path: Path) -> None:
    _path, root = _initialized_root(tmp_path)
    lock = root.acquire_lock("shared", timeout_seconds=0.0)

    with pytest.raises(TypeError, match="cannot be serialized"):
        lock.__reduce__()

    lock.close()
    root.close()


def test_lock_capability_rejects_effective_uid_drift(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _path, root = _initialized_root(tmp_path)
    lock = root.acquire_lock("shared", timeout_seconds=0.0)
    original_euid = os.geteuid()
    monkeypatch.setattr(os, "geteuid", lambda: original_euid + 1)

    with pytest.raises(CheckpointLifecycleError, match=r"effective.?user"):
        _ = lock.mode

    lock.close()
    root.close()


def test_lock_capability_cannot_be_forged_from_a_raw_descriptor(tmp_path: Path) -> None:
    path, root = _initialized_root(tmp_path)
    raw_fd = os.open(path / "locks" / "writer.lock", os.O_RDWR | os.O_CLOEXEC)
    try:
        with pytest.raises(CheckpointLifecycleError):
            CheckpointLock(root, raw_fd, "shared")
        os.fstat(raw_fd)
    finally:
        os.close(raw_fd)
        root.close()


def test_acquire_lock_closes_fd_if_capability_factory_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _path, root = _initialized_root(tmp_path)
    constructed_fds: list[int] = []

    def reject_construction(
        _root: PinnedCheckpointRoot,
        lock_fd: int,
        _mode: str,
        *,
        _factory_token: object,
    ) -> CheckpointLock:
        del _factory_token
        constructed_fds.append(lock_fd)
        raise RuntimeError("injected constructor failure")

    monkeypatch.setattr(checkpoint_fs, "CheckpointLock", reject_construction)
    with pytest.raises(RuntimeError, match="injected constructor"):
        root.acquire_lock("shared", timeout_seconds=0.0)
    assert len(constructed_fds) == 1
    with pytest.raises(OSError) as captured:
        os.fstat(constructed_fds[0])
    assert captured.value.errno == errno.EBADF
    root.close()


def test_registry_add_failure_cannot_double_close_a_reused_descriptor(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _path, root = _initialized_root(tmp_path)
    attempted_fds: list[int] = []
    rejected_locks: list[CheckpointLock] = []
    real_flock = fcntl.flock

    class FailingRegistry:
        def add(self, lock: CheckpointLock) -> None:
            rejected_locks.append(lock)
            raise RuntimeError("injected registry failure")

    def record_flock(file_fd: int, operation: int) -> None:
        attempted_fds.append(file_fd)
        real_flock(file_fd, operation)

    monkeypatch.setattr(checkpoint_fs, "_LIVE_LOCKS", cast(Any, FailingRegistry()))
    monkeypatch.setattr(fcntl, "flock", record_flock)
    with pytest.raises(RuntimeError, match="injected registry"):
        root.acquire_lock("shared", timeout_seconds=0.0)
    assert len(attempted_fds) == len(rejected_locks) == 1
    failed_fd = attempted_fds[0]
    failed_lock = rejected_locks.pop()
    assert failed_lock.closed is True
    with pytest.raises(OSError) as captured:
        os.fstat(failed_fd)
    assert captured.value.errno == errno.EBADF

    reused_fds: list[int] = []
    try:
        while failed_fd not in reused_fds:
            reused_fds.append(os.open("/dev/null", os.O_RDONLY | os.O_CLOEXEC))
            assert len(reused_fds) <= 4
        del failed_lock
        gc.collect()
        for reused_fd in reused_fds:
            os.fstat(reused_fd)
    finally:
        for reused_fd in reversed(reused_fds):
            os.close(reused_fd)
        root.close()


def test_abandoned_lock_destructor_closes_its_descriptor(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _path, root = _initialized_root(tmp_path)
    flock_fds: list[int] = []
    real_flock = fcntl.flock

    def record_flock(file_fd: int, operation: int) -> None:
        flock_fds.append(file_fd)
        real_flock(file_fd, operation)

    monkeypatch.setattr(fcntl, "flock", record_flock)
    lock = root.acquire_lock("shared", timeout_seconds=0.0)
    assert lock.closed is False
    assert len(flock_fds) == 1
    del lock
    gc.collect()

    with pytest.raises(OSError) as captured:
        os.fstat(flock_fds[0])
    assert captured.value.errno == errno.EBADF
    root.close()


def test_lock_destructor_suppresses_an_already_closed_fd_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _path, root = _initialized_root(tmp_path)
    flock_fds: list[int] = []
    real_flock = fcntl.flock

    def record_flock(file_fd: int, operation: int) -> None:
        flock_fds.append(file_fd)
        real_flock(file_fd, operation)

    monkeypatch.setattr(fcntl, "flock", record_flock)
    lock = root.acquire_lock("shared", timeout_seconds=0.0)
    os.close(flock_fds[0])
    del lock
    gc.collect()
    root.close()


def test_lock_destructor_suppresses_registry_discard_failure_and_closes_fd(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _path, root = _initialized_root(tmp_path)
    flock_fds: list[int] = []
    real_flock = fcntl.flock

    class RejectingRegistry:
        def discard(self, _lock: CheckpointLock) -> None:
            raise TypeError("injected registry discard failure")

    def record_flock(file_fd: int, operation: int) -> None:
        flock_fds.append(file_fd)
        real_flock(file_fd, operation)

    monkeypatch.setattr(fcntl, "flock", record_flock)
    lock = root.acquire_lock("shared", timeout_seconds=0.0)
    monkeypatch.setattr(checkpoint_fs, "_LIVE_LOCKS", cast(Any, RejectingRegistry()))

    lock.__del__()

    assert lock.closed is True
    with pytest.raises(OSError) as captured:
        os.fstat(flock_fds[0])
    assert captured.value.errno == errno.EBADF
    root.close()


def test_fork_cleanup_helper_closes_live_lock_and_clears_registry(tmp_path: Path) -> None:
    _path, root = _initialized_root(tmp_path)
    lock = root.acquire_lock("shared", timeout_seconds=0.0)

    checkpoint_fs._close_inherited_locks_after_fork()

    assert lock.closed is True
    with pytest.raises(CheckpointLifecycleError, match="closed"):
        _ = lock.mode
    assert not tuple(checkpoint_fs._LIVE_LOCKS)
    root.close()


def test_fork_cleanup_helper_skips_an_already_closed_registry_entry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _path, root = _initialized_root(tmp_path)
    flock_fds: list[int] = []
    real_flock = fcntl.flock

    def record_flock(file_fd: int, operation: int) -> None:
        flock_fds.append(file_fd)
        real_flock(file_fd, operation)

    monkeypatch.setattr(fcntl, "flock", record_flock)
    lock = root.acquire_lock("shared", timeout_seconds=0.0)
    lock._closed = True

    checkpoint_fs._close_inherited_locks_after_fork()

    os.fstat(flock_fds[0])
    os.close(flock_fds[0])
    assert not tuple(checkpoint_fs._LIVE_LOCKS)
    root.close()


def test_fork_cleanup_helper_suppresses_an_already_closed_fd_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _path, root = _initialized_root(tmp_path)
    flock_fds: list[int] = []
    real_flock = fcntl.flock

    def record_flock(file_fd: int, operation: int) -> None:
        flock_fds.append(file_fd)
        real_flock(file_fd, operation)

    monkeypatch.setattr(fcntl, "flock", record_flock)
    lock = root.acquire_lock("shared", timeout_seconds=0.0)
    os.close(flock_fds[0])

    checkpoint_fs._close_inherited_locks_after_fork()

    assert lock.closed is True
    assert not tuple(checkpoint_fs._LIVE_LOCKS)
    root.close()


def test_flock_retries_interruption_without_sleeping(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _path, root = _initialized_root(tmp_path)
    operations: list[int] = []
    sleeps: list[float] = []

    def interrupted_once(_fd: int, operation: int) -> None:
        operations.append(operation)
        if len(operations) == 1:
            raise InterruptedError(errno.EINTR, "interrupted")

    monkeypatch.setattr(fcntl, "flock", interrupted_once)
    monkeypatch.setattr(checkpoint_fs, "_monotonic", lambda: 0.0)
    monkeypatch.setattr(checkpoint_fs, "_sleep", sleeps.append)

    with root.acquire_lock("exclusive", timeout_seconds=1.0):
        pass
    assert operations == [fcntl.LOCK_EX | fcntl.LOCK_NB] * 2
    assert sleeps == []
    root.close()


def test_flock_retries_generic_eintr_without_sleeping(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _path, root = _initialized_root(tmp_path)
    calls = 0
    sleeps: list[float] = []

    def interrupted_once(_fd: int, _operation: int) -> None:
        nonlocal calls
        calls += 1
        if calls == 1:
            error = OSError("generic interruption")
            error.errno = errno.EINTR
            raise error

    monkeypatch.setattr(fcntl, "flock", interrupted_once)
    monkeypatch.setattr(checkpoint_fs, "_monotonic", lambda: 0.0)
    monkeypatch.setattr(checkpoint_fs, "_sleep", sleeps.append)

    with root.acquire_lock("exclusive", timeout_seconds=1.0):
        pass
    assert calls == 2
    assert sleeps == []
    root.close()


def test_flock_generic_eintr_at_deadline_times_out(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _path, root = _initialized_root(tmp_path)

    def interrupted(_fd: int, _operation: int) -> None:
        error = OSError("generic interruption")
        error.errno = errno.EINTR
        raise error

    monkeypatch.setattr(fcntl, "flock", interrupted)
    monkeypatch.setattr(checkpoint_fs, "_monotonic", lambda: 0.0)

    with pytest.raises(CheckpointLockTimeoutError):
        root.acquire_lock("exclusive", timeout_seconds=0.0)
    root.close()


@pytest.mark.parametrize("error_number", [errno.EAGAIN, errno.EACCES])
def test_flock_retries_generic_contention_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    error_number: int,
) -> None:
    _path, root = _initialized_root(tmp_path)
    calls = 0
    sleeps: list[float] = []

    def contend_once(_fd: int, _operation: int) -> None:
        nonlocal calls
        calls += 1
        if calls == 1:
            error = OSError("contention")
            error.errno = error_number
            raise error

    monkeypatch.setattr(fcntl, "flock", contend_once)
    monkeypatch.setattr(checkpoint_fs, "_monotonic", lambda: 0.0)
    monkeypatch.setattr(checkpoint_fs, "_sleep", sleeps.append)

    with root.acquire_lock("shared", timeout_seconds=1.0):
        pass
    assert calls == 2
    assert sleeps == [LOCK_RETRY_INTERVAL_SECONDS]
    root.close()


def test_flock_retries_blocking_io_until_success(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _path, root = _initialized_root(tmp_path)
    calls = 0
    sleeps: list[float] = []

    def block_once(_fd: int, _operation: int) -> None:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise BlockingIOError(errno.EAGAIN, "busy")

    monkeypatch.setattr(fcntl, "flock", block_once)
    monkeypatch.setattr(checkpoint_fs, "_monotonic", lambda: 4.0)
    monkeypatch.setattr(checkpoint_fs, "_sleep", sleeps.append)

    with root.acquire_lock("shared", timeout_seconds=0.025):
        pass
    assert calls == 2
    assert sleeps == [LOCK_RETRY_INTERVAL_SECONDS]
    root.close()


@pytest.mark.parametrize("failure", ["interrupted", "blocking", "generic"])
def test_flock_contention_at_the_deadline_times_out_and_closes_fd(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
) -> None:
    _path, root = _initialized_root(tmp_path)
    attempted_fds: list[int] = []

    def fail(file_fd: int, _operation: int) -> None:
        attempted_fds.append(file_fd)
        if failure == "interrupted":
            raise InterruptedError(errno.EINTR, "interrupted")
        if failure == "blocking":
            raise BlockingIOError(errno.EAGAIN, "busy")
        error = OSError("busy")
        error.errno = errno.EACCES
        raise error

    monkeypatch.setattr(fcntl, "flock", fail)
    monkeypatch.setattr(checkpoint_fs, "_monotonic", lambda: 10.0)

    with pytest.raises(CheckpointLockTimeoutError):
        root.acquire_lock("shared", timeout_seconds=0.0)
    assert len(attempted_fds) == 1
    with pytest.raises(OSError) as captured:
        os.fstat(attempted_fds[0])
    assert captured.value.errno == errno.EBADF
    root.close()


def test_flock_fatal_error_preserves_errno_and_closes_fd(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _path, root = _initialized_root(tmp_path)
    attempted_fds: list[int] = []

    def fail(file_fd: int, _operation: int) -> None:
        attempted_fds.append(file_fd)
        raise OSError(errno.EIO, "fatal")

    monkeypatch.setattr(fcntl, "flock", fail)

    with pytest.raises(CheckpointOperationError) as captured:
        root.acquire_lock("exclusive", timeout_seconds=1.0)
    assert captured.value.error_number == errno.EIO
    assert isinstance(captured.value.__cause__, OSError)
    with pytest.raises(OSError) as closed:
        os.fstat(attempted_fds[0])
    assert closed.value.errno == errno.EBADF
    root.close()


def test_fork_hooks_acquire_and_release_guard_even_when_child_cleanup_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    guard = threading.Lock()
    monkeypatch.setattr(checkpoint_fs, "_LOCK_FORK_GUARD", guard)

    checkpoint_fs._prepare_checkpoint_fork()
    assert guard.locked()
    checkpoint_fs._finish_checkpoint_fork_in_parent()
    assert not guard.locked()

    checkpoint_fs._prepare_checkpoint_fork()
    assert guard.locked()

    def fail_cleanup() -> None:
        raise RuntimeError("injected child cleanup failure")

    monkeypatch.setattr(checkpoint_fs, "_close_inherited_locks_after_fork", fail_cleanup)
    with pytest.raises(RuntimeError, match="injected child cleanup"):
        checkpoint_fs._finish_checkpoint_fork_in_child()
    assert not guard.locked()


def test_child_cleanup_attempts_every_pending_fd_and_clears_registry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first_fd = os.open("/dev/null", os.O_RDONLY | os.O_CLOEXEC)
    second_fd = os.open("/dev/null", os.O_RDONLY | os.O_CLOEXEC)
    pending = {first_fd, second_fd}
    real_close = os.close
    calls: list[int] = []

    def close_with_first_failure(file_fd: int) -> None:
        calls.append(file_fd)
        real_close(file_fd)
        if len(calls) == 1:
            raise OSError(errno.EIO, "injected child close failure")

    monkeypatch.setattr(checkpoint_fs, "_PENDING_LOCK_FDS", pending)
    monkeypatch.setattr(os, "close", close_with_first_failure)

    checkpoint_fs._close_inherited_locks_after_fork()

    assert set(calls) == {first_fd, second_fd}
    assert pending == set()
    for file_fd in (first_fd, second_fd):
        with pytest.raises(OSError) as closed:
            os.fstat(file_fd)
        assert closed.value.errno == errno.EBADF


def test_one_shot_runtime_guard_failure_closes_preopened_locks_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _path, root = _initialized_root(tmp_path)
    opened_fds: list[int] = []
    recording = False
    real_open = os.open
    real_validate = PinnedCheckpointRoot.validate_initialized
    failure = RuntimeError("injected guard acquisition failure")
    guard = _OneShotFailureGuard(failure, fail_on_attempt=1)

    def finish_validation(capability: PinnedCheckpointRoot) -> None:
        nonlocal recording
        real_validate(capability)
        recording = True

    def record_open(
        name: str | bytes | os.PathLike[str] | os.PathLike[bytes],
        flags: int,
        mode: int = 0o777,
        *,
        dir_fd: int | None = None,
    ) -> int:
        result = real_open(name, flags, mode, dir_fd=dir_fd)
        if recording:
            opened_fds.append(result)
        return result

    monkeypatch.setattr(PinnedCheckpointRoot, "validate_initialized", finish_validation)
    monkeypatch.setattr(os, "open", record_open)
    monkeypatch.setattr(checkpoint_fs, "_LOCK_FORK_GUARD", cast(Any, guard))

    with pytest.raises(RuntimeError) as captured:
        root.acquire_lock("shared", timeout_seconds=0.0)
    assert captured.value is failure
    assert len(opened_fds) == 1
    assert guard.attempts == 2 and guard.releases == 1 and not guard.held
    with pytest.raises(OSError) as closed:
        os.fstat(opened_fds[0])
    assert closed.value.errno == errno.EBADF
    root.close()


@pytest.mark.parametrize(
    "error_kind",
    ["interrupted", "keyboard", "system_exit", "runtime"],
)
def test_delayed_guard_helper_retries_and_returns_first_interrupt(
    monkeypatch: pytest.MonkeyPatch,
    error_kind: str,
) -> None:
    if error_kind == "interrupted":
        error: BaseException = InterruptedError(errno.EINTR, "injected interrupt")
    elif error_kind == "keyboard":
        error = KeyboardInterrupt("injected keyboard interrupt")
    elif error_kind == "system_exit":
        error = SystemExit("injected system exit")
    else:
        error = RuntimeError("injected runtime failure")
    guard = _OneShotFailureGuard(error, fail_on_attempt=1)
    monkeypatch.setattr(checkpoint_fs, "_LOCK_FORK_GUARD", cast(Any, guard))

    delayed = checkpoint_fs._acquire_lock_fork_guard()

    assert delayed is error
    assert guard.attempts == 2
    assert guard.held is True
    guard.release()
    assert guard.held is False


def test_prepare_fork_holds_guard_after_delayed_runtime_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    failure = RuntimeError("injected prepare-fork guard failure")
    guard = _OneShotFailureGuard(failure, fail_on_attempt=1)
    monkeypatch.setattr(checkpoint_fs, "_LOCK_FORK_GUARD", cast(Any, guard))

    checkpoint_fs._prepare_checkpoint_fork()

    assert guard.attempts == 2 and guard.held is True
    checkpoint_fs._finish_checkpoint_fork_in_parent()
    assert guard.releases == 1 and guard.held is False


def test_delayed_guard_helper_preserves_first_of_multiple_interrupts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first = InterruptedError(errno.EINTR, "first interrupt")
    second = KeyboardInterrupt("second interrupt")

    class TwiceInterruptedGuard:
        def __init__(self) -> None:
            self.errors = [first, second]
            self.held = False

        def acquire(self) -> None:
            if self.errors:
                raise self.errors.pop(0)
            self.held = True

        def release(self) -> None:
            assert self.held is True
            self.held = False

    guard = TwiceInterruptedGuard()
    monkeypatch.setattr(checkpoint_fs, "_LOCK_FORK_GUARD", cast(Any, guard))

    delayed = checkpoint_fs._acquire_lock_fork_guard()

    assert delayed is first
    assert guard.held is True
    guard.release()


def test_one_shot_open_guard_interrupt_closes_preopened_directory_and_wins(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _path, root = _initialized_root(tmp_path)
    interrupt = InterruptedError(errno.EINTR, "injected open guard interrupt")
    guard = _OneShotFailureGuard(interrupt, fail_on_attempt=1)
    opened_fds: list[int] = []
    recording = False
    real_open = os.open
    real_validate = PinnedCheckpointRoot.validate_initialized

    def finish_validation(capability: PinnedCheckpointRoot) -> None:
        nonlocal recording
        real_validate(capability)
        recording = True

    def record_open(
        name: str | bytes | os.PathLike[str] | os.PathLike[bytes],
        flags: int,
        mode: int = 0o777,
        *,
        dir_fd: int | None = None,
    ) -> int:
        result = real_open(name, flags, mode, dir_fd=dir_fd)
        if recording:
            opened_fds.append(result)
        return result

    monkeypatch.setattr(PinnedCheckpointRoot, "validate_initialized", finish_validation)
    monkeypatch.setattr(os, "open", record_open)
    monkeypatch.setattr(checkpoint_fs, "_LOCK_FORK_GUARD", cast(Any, guard))

    with pytest.raises(InterruptedError) as captured:
        root.acquire_lock("shared", timeout_seconds=0.0)
    assert captured.value is interrupt
    assert guard.attempts == 2 and guard.releases == 1 and not guard.held
    assert checkpoint_fs._PENDING_LOCK_FDS == set()
    assert len(opened_fds) == 1
    with pytest.raises(OSError) as closed:
        os.fstat(opened_fds[0])
    assert closed.value.errno == errno.EBADF
    root.close()


@pytest.mark.parametrize("failure_kind", ["interrupted", "runtime"])
def test_one_shot_promotion_guard_failure_closes_pending_fd_and_wins(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure_kind: str,
) -> None:
    _path, root = _initialized_root(tmp_path)
    if failure_kind == "interrupted":
        failure: BaseException = InterruptedError(
            errno.EINTR,
            "injected promotion guard interrupt",
        )
    else:
        failure = RuntimeError("injected promotion guard runtime failure")
    guard = _OneShotFailureGuard(failure, fail_on_attempt=2)
    flock_fds: list[int] = []
    real_flock = fcntl.flock

    def record_flock(file_fd: int, operation: int) -> None:
        flock_fds.append(file_fd)
        real_flock(file_fd, operation)

    monkeypatch.setattr(checkpoint_fs, "_LOCK_FORK_GUARD", cast(Any, guard))
    monkeypatch.setattr(fcntl, "flock", record_flock)

    with pytest.raises(BaseException) as captured:
        root.acquire_lock("exclusive", timeout_seconds=0.0)
    assert captured.value is failure
    assert guard.attempts == 3 and guard.releases == 2 and not guard.held
    assert checkpoint_fs._PENDING_LOCK_FDS == set()
    assert not tuple(checkpoint_fs._LIVE_LOCKS)
    assert len(flock_fds) == 1
    with pytest.raises(OSError) as closed:
        os.fstat(flock_fds[0])
    assert closed.value.errno == errno.EBADF
    root.close()


def test_pending_failure_primary_survives_cleanup_guard_interrupt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _path, root = _initialized_root(tmp_path)
    interrupt = InterruptedError(errno.EINTR, "injected cleanup guard interrupt")
    guard = _OneShotFailureGuard(interrupt, fail_on_attempt=2)
    flock_fds: list[int] = []

    def fail_flock(file_fd: int, _operation: int) -> None:
        flock_fds.append(file_fd)
        raise OSError(errno.EIO, "primary flock failure")

    monkeypatch.setattr(checkpoint_fs, "_LOCK_FORK_GUARD", cast(Any, guard))
    monkeypatch.setattr(fcntl, "flock", fail_flock)

    with pytest.raises(CheckpointOperationError) as captured:
        root.acquire_lock("exclusive", timeout_seconds=1.0)
    assert captured.value.error_number == errno.EIO
    assert isinstance(captured.value.__cause__, OSError)
    assert guard.attempts == 3 and guard.releases == 2 and not guard.held
    assert checkpoint_fs._PENDING_LOCK_FDS == set()
    with pytest.raises(OSError) as closed:
        os.fstat(flock_fds[0])
    assert closed.value.errno == errno.EBADF
    root.close()


def test_pending_close_interrupt_is_delayed_until_cleanup_and_suppressed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lock_fd = os.open("/dev/null", os.O_RDONLY | os.O_CLOEXEC)
    pending = {lock_fd}
    interrupt = InterruptedError(errno.EINTR, "injected pending-close interrupt")
    guard = _OneShotFailureGuard(interrupt, fail_on_attempt=1)
    monkeypatch.setattr(checkpoint_fs, "_PENDING_LOCK_FDS", pending)
    monkeypatch.setattr(checkpoint_fs, "_LOCK_FORK_GUARD", cast(Any, guard))

    try:
        PinnedCheckpointRoot._close_pending_lock_fd(
            lock_fd,
            operation="test pending close",
        )
        assert pending == set()
        assert guard.attempts == 2 and guard.releases == 1 and not guard.held
        with pytest.raises(OSError) as closed:
            os.fstat(lock_fd)
        assert closed.value.errno == errno.EBADF
    finally:
        pending.discard(lock_fd)
        try:
            os.close(lock_fd)
        except OSError:
            pass


def test_direct_close_guard_interrupt_cleans_lock_then_re_raises_interrupt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _path, root = _initialized_root(tmp_path)
    flock_fds: list[int] = []
    real_flock = fcntl.flock

    def record_flock(file_fd: int, operation: int) -> None:
        flock_fds.append(file_fd)
        real_flock(file_fd, operation)

    monkeypatch.setattr(fcntl, "flock", record_flock)
    lock = root.acquire_lock("shared", timeout_seconds=0.0)
    interrupt = InterruptedError(errno.EINTR, "injected close guard interrupt")
    guard = _OneShotFailureGuard(interrupt, fail_on_attempt=1)
    monkeypatch.setattr(checkpoint_fs, "_LOCK_FORK_GUARD", cast(Any, guard))

    with pytest.raises(InterruptedError) as captured:
        lock.close()
    assert captured.value is interrupt
    assert lock.closed is True
    assert guard.attempts == 2 and guard.releases == 1 and not guard.held
    assert not tuple(checkpoint_fs._LIVE_LOCKS)
    with pytest.raises(OSError) as closed:
        os.fstat(flock_fds[0])
    assert closed.value.errno == errno.EBADF
    root.close()


def test_body_error_survives_close_guard_interrupt_and_lock_is_cleaned(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _path, root = _initialized_root(tmp_path)
    flock_fds: list[int] = []
    real_flock = fcntl.flock

    def record_flock(file_fd: int, operation: int) -> None:
        flock_fds.append(file_fd)
        real_flock(file_fd, operation)

    monkeypatch.setattr(fcntl, "flock", record_flock)
    lock = root.acquire_lock("shared", timeout_seconds=0.0)
    interrupt = InterruptedError(errno.EINTR, "injected body-close guard interrupt")
    guard = _OneShotFailureGuard(interrupt, fail_on_attempt=1)
    primary = RuntimeError("primary lock body failure")
    monkeypatch.setattr(checkpoint_fs, "_LOCK_FORK_GUARD", cast(Any, guard))

    with pytest.raises(RuntimeError, match="primary lock body failure") as captured:
        with lock:
            raise primary
    assert captured.value is primary
    assert lock.closed is True
    assert guard.attempts == 2 and guard.releases == 1 and not guard.held
    assert not tuple(checkpoint_fs._LIVE_LOCKS)
    with pytest.raises(OSError) as closed:
        os.fstat(flock_fds[0])
    assert closed.value.errno == errno.EBADF
    root.close()


def test_close_observes_concurrent_cleanup_after_guard_acquisition(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _path, root = _initialized_root(tmp_path)
    flock_fds: list[int] = []
    real_flock = fcntl.flock

    def record_flock(file_fd: int, operation: int) -> None:
        flock_fds.append(file_fd)
        real_flock(file_fd, operation)

    monkeypatch.setattr(fcntl, "flock", record_flock)
    lock = root.acquire_lock("shared", timeout_seconds=0.0)
    real_registry = checkpoint_fs._LIVE_LOCKS

    class ConcurrentCleanupGuard:
        def __init__(self) -> None:
            self.held = False
            self.cleaned = False

        def acquire(self) -> None:
            self.held = True
            if not self.cleaned:
                self.cleaned = True
                lock._closed = True
                real_registry.discard(lock)
                os.close(flock_fds[0])

        def release(self) -> None:
            assert self.held is True
            self.held = False

    guard = ConcurrentCleanupGuard()
    monkeypatch.setattr(checkpoint_fs, "_LOCK_FORK_GUARD", cast(Any, guard))

    lock.close()

    assert lock.closed is True
    assert guard.cleaned is True and guard.held is False
    with pytest.raises(OSError) as closed:
        os.fstat(flock_fds[0])
    assert closed.value.errno == errno.EBADF
    root.close()


def test_lock_destructor_suppresses_guard_release_error_after_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _path, root = _initialized_root(tmp_path)
    flock_fds: list[int] = []
    real_flock = fcntl.flock

    def record_flock(file_fd: int, operation: int) -> None:
        flock_fds.append(file_fd)
        real_flock(file_fd, operation)

    class ReleaseFailingGuard:
        def __init__(self) -> None:
            self.held = False
            self.releases = 0

        def acquire(self) -> None:
            assert self.held is False
            self.held = True

        def release(self) -> None:
            assert self.held is True
            self.held = False
            self.releases += 1
            raise RuntimeError("injected guard release failure")

    monkeypatch.setattr(fcntl, "flock", record_flock)
    lock = root.acquire_lock("shared", timeout_seconds=0.0)
    guard = ReleaseFailingGuard()
    monkeypatch.setattr(checkpoint_fs, "_LOCK_FORK_GUARD", cast(Any, guard))

    lock.__del__()

    assert lock.closed is True
    assert guard.releases == 1 and guard.held is False
    assert not tuple(checkpoint_fs._LIVE_LOCKS)
    with pytest.raises(OSError) as closed:
        os.fstat(flock_fds[0])
    assert closed.value.errno == errno.EBADF
    root.close()


def test_successful_acquisition_guards_open_and_promotion_but_not_flock_wait(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _path, root = _initialized_root(tmp_path)
    guard = _GuardSpy()
    stages: list[str] = []
    real_open_lock_file = checkpoint_fs._open_lock_file
    real_flock = fcntl.flock
    real_lock_factory = CheckpointLock
    real_close_fds = checkpoint_fs._close_fds

    def checked_open(
        locks_fd: int,
        *,
        expected_uid: int,
        root_device: int,
    ) -> int:
        if guard.depth == 0:
            return real_open_lock_file(
                locks_fd,
                expected_uid=expected_uid,
                root_device=root_device,
            )
        assert guard.depth == 1
        stages.append("open")
        return real_open_lock_file(
            locks_fd,
            expected_uid=expected_uid,
            root_device=root_device,
        )

    def checked_flock(file_fd: int, operation: int) -> None:
        assert guard.depth == 0
        stages.append("flock")
        real_flock(file_fd, operation)

    def checked_factory(
        capability: PinnedCheckpointRoot,
        lock_fd: int,
        mode: str,
        *,
        _factory_token: object,
    ) -> CheckpointLock:
        assert guard.depth == 1
        stages.append("promote")
        return real_lock_factory(
            capability,
            lock_fd,
            cast(Any, mode),
            _factory_token=_factory_token,
        )

    def checked_close_fds(
        file_descriptors: tuple[int, ...],
        *,
        operation: str,
        suppress_errors: bool,
    ) -> None:
        if operation == "closing the checkpoint lock":
            assert guard.depth == 1
            stages.append("close")
        real_close_fds(
            file_descriptors,
            operation=operation,
            suppress_errors=suppress_errors,
        )

    monkeypatch.setattr(checkpoint_fs, "_LOCK_FORK_GUARD", cast(Any, guard))
    monkeypatch.setattr(checkpoint_fs, "_open_lock_file", checked_open)
    monkeypatch.setattr(fcntl, "flock", checked_flock)
    monkeypatch.setattr(checkpoint_fs, "CheckpointLock", checked_factory)
    monkeypatch.setattr(checkpoint_fs, "_close_fds", checked_close_fds)

    lock = root.acquire_lock("exclusive", timeout_seconds=0.0)
    assert stages == ["open", "flock", "promote"]
    assert guard.events == ["acquire", "release", "acquire", "release"]
    assert checkpoint_fs._PENDING_LOCK_FDS == set()
    lock.close()
    assert stages == ["open", "flock", "promote", "close"]
    assert guard.depth == 0
    assert guard.events == ["acquire", "release"] * 3
    root.close()


@pytest.mark.parametrize("stage", ["open", "locks_close", "flock", "factory"])
def test_acquisition_error_paths_release_guard_and_clear_pending_fd(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    stage: str,
) -> None:
    _path, root = _initialized_root(tmp_path)
    guard = _GuardSpy()
    real_open_lock_file = checkpoint_fs._open_lock_file
    real_close_fds = checkpoint_fs._close_fds

    def maybe_fail_open(
        locks_fd: int,
        *,
        expected_uid: int,
        root_device: int,
    ) -> int:
        if guard.depth == 0:
            return real_open_lock_file(
                locks_fd,
                expected_uid=expected_uid,
                root_device=root_device,
            )
        assert guard.depth == 1
        if stage == "open":
            raise CheckpointLayoutError("injected guarded open failure")
        return real_open_lock_file(
            locks_fd,
            expected_uid=expected_uid,
            root_device=root_device,
        )

    def maybe_fail_close_fds(
        file_descriptors: tuple[int, ...],
        *,
        operation: str,
        suppress_errors: bool,
    ) -> None:
        if stage == "locks_close" and operation == "opening the checkpoint lock":
            assert guard.depth == 1
            real_close_fds(
                file_descriptors,
                operation=operation,
                suppress_errors=True,
            )
            raise CheckpointOperationError("injected locks close failure", error_number=errno.EIO)
        real_close_fds(
            file_descriptors,
            operation=operation,
            suppress_errors=suppress_errors,
        )

    def maybe_fail_flock(_file_fd: int, _operation: int) -> None:
        assert guard.depth == 0
        if stage == "flock":
            raise OSError(errno.EIO, "injected flock failure")

    def maybe_fail_factory(
        _capability: PinnedCheckpointRoot,
        _lock_fd: int,
        _mode: str,
        *,
        _factory_token: object,
    ) -> CheckpointLock:
        del _factory_token
        assert guard.depth == 1
        raise RuntimeError("injected guarded factory failure")

    monkeypatch.setattr(checkpoint_fs, "_LOCK_FORK_GUARD", cast(Any, guard))
    monkeypatch.setattr(checkpoint_fs, "_open_lock_file", maybe_fail_open)
    monkeypatch.setattr(checkpoint_fs, "_close_fds", maybe_fail_close_fds)
    if stage == "flock":
        monkeypatch.setattr(fcntl, "flock", maybe_fail_flock)
    if stage == "factory":
        monkeypatch.setattr(checkpoint_fs, "CheckpointLock", maybe_fail_factory)

    with pytest.raises(
        (CheckpointLayoutError, CheckpointOperationError, RuntimeError),
    ):
        root.acquire_lock("exclusive", timeout_seconds=0.0)
    assert guard.depth == 0
    assert guard.events
    assert len(guard.events) % 2 == 0
    assert guard.events == ["acquire", "release"] * (len(guard.events) // 2)
    assert checkpoint_fs._PENDING_LOCK_FDS == set()
    root.close()


@pytest.mark.parametrize("action", ["close", "exception_exit", "destructor"])
def test_lock_close_paths_hold_guard_across_deregistration_and_fd_close(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    action: str,
) -> None:
    _path, root = _initialized_root(tmp_path)
    lock = root.acquire_lock("shared", timeout_seconds=0.0)
    guard = _GuardSpy()
    real_registry = checkpoint_fs._LIVE_LOCKS
    real_close_fds = checkpoint_fs._close_fds
    stages: list[str] = []

    class CheckedRegistry:
        def discard(self, candidate: CheckpointLock) -> None:
            assert guard.depth == 1
            stages.append("discard")
            real_registry.discard(candidate)

    def checked_close_fds(
        file_descriptors: tuple[int, ...],
        *,
        operation: str,
        suppress_errors: bool,
    ) -> None:
        if "checkpoint lock" in operation:
            assert guard.depth == 1
            stages.append("close")
        real_close_fds(
            file_descriptors,
            operation=operation,
            suppress_errors=suppress_errors,
        )

    monkeypatch.setattr(checkpoint_fs, "_LOCK_FORK_GUARD", cast(Any, guard))
    monkeypatch.setattr(checkpoint_fs, "_LIVE_LOCKS", cast(Any, CheckedRegistry()))
    monkeypatch.setattr(checkpoint_fs, "_close_fds", checked_close_fds)

    if action == "close":
        lock.close()
    elif action == "exception_exit":
        lock.__exit__(RuntimeError, RuntimeError("body"), None)
    else:
        lock.__del__()
    assert lock.closed is True
    assert stages == ["discard", "close"]
    assert guard.events == ["acquire", "release"]
    root.close()


@pytest.mark.process
def test_waiting_contender_does_not_block_current_holder_close() -> None:
    script = r"""
import fcntl
import os
import tempfile
import threading
from pathlib import Path

import shardlift.checkpoint_fs as checkpoint_fs

with tempfile.TemporaryDirectory(prefix="sl-lock-live-", dir="/tmp") as raw:
    path = Path(raw) / "checkpoint"
    path.mkdir(mode=0o700)
    path.chmod(0o700)
    root = checkpoint_fs.PinnedCheckpointRoot(path)
    root.initialize()
    holder = root.acquire_lock("exclusive", timeout_seconds=0.0)
    real_flock = fcntl.flock
    waiting = threading.Event()
    acquired = threading.Event()
    close_done = threading.Event()
    errors = []
    contender_locks = []

    def observed_flock(file_fd, operation):
        try:
            return real_flock(file_fd, operation)
        except BlockingIOError:
            waiting.set()
            raise

    def contend():
        try:
            contender_locks.append(root.acquire_lock("exclusive", timeout_seconds=5.0))
            acquired.set()
        except BaseException as error:
            errors.append(error)

    def close_holder():
        try:
            holder.close()
        except BaseException as error:
            errors.append(error)
        finally:
            close_done.set()

    fcntl.flock = observed_flock
    contender = threading.Thread(target=contend, name="contender", daemon=True)
    contender.start()
    assert waiting.wait(3.0), "contender never reached flock contention"
    closer = threading.Thread(target=close_holder, name="closer", daemon=True)
    closer.start()
    assert close_done.wait(1.0), "holder.close blocked behind contender flock wait"
    assert acquired.wait(3.0), "contender did not acquire after holder close"
    contender.join(1.0)
    closer.join(1.0)
    assert not contender.is_alive() and not closer.is_alive()
    assert not errors, repr(errors)
    assert len(contender_locks) == 1
    contender_locks[0].close()
    root.close()
"""
    _run_isolated_script(script)


@pytest.mark.process
def test_fork_waits_for_pending_registration_and_child_closes_pending_ofd() -> None:
    script = r"""
import fcntl
import os
import select
import signal
import tempfile
import threading
from pathlib import Path

import shardlift.checkpoint_fs as checkpoint_fs

class ObservableGuard:
    def __init__(self):
        self.lock = threading.Lock()
        self.fork_before_entered = threading.Event()

    def acquire(self):
        if threading.current_thread().name == "MainThread":
            self.fork_before_entered.set()
        self.lock.acquire()

    def release(self):
        self.lock.release()

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, *_args):
        self.release()

class BlockingPendingRegistry:
    def __init__(self):
        self.values = set()
        self.last_fd = None
        self.add_entered = threading.Event()
        self.allow_add = threading.Event()

    def add(self, file_fd):
        self.last_fd = file_fd
        self.add_entered.set()
        assert self.allow_add.wait(5.0), "pending registration was never released"
        self.values.add(file_fd)

    def discard(self, file_fd):
        self.values.discard(file_fd)

    def clear(self):
        self.values.clear()

    def __iter__(self):
        return iter(tuple(self.values))

with tempfile.TemporaryDirectory(prefix="sl-fork-pending-", dir="/tmp") as raw:
    path = Path(raw) / "checkpoint"
    path.mkdir(mode=0o700)
    path.chmod(0o700)
    root = checkpoint_fs.PinnedCheckpointRoot(path)
    root.initialize()
    guard = ObservableGuard()
    pending = BlockingPendingRegistry()
    checkpoint_fs._LOCK_FORK_GUARD = guard
    checkpoint_fs._PENDING_LOCK_FDS = pending
    real_flock_pending = checkpoint_fs.PinnedCheckpointRoot._flock_pending_lock
    flock_entered = threading.Event()
    allow_flock = threading.Event()
    acquired = []
    errors = []

    def blocked_flock(file_fd, *, mode, timeout):
        flock_entered.set()
        assert allow_flock.wait(5.0), "flock stage was never released"
        return real_flock_pending(file_fd, mode=mode, timeout=timeout)

    checkpoint_fs.PinnedCheckpointRoot._flock_pending_lock = staticmethod(blocked_flock)

    def acquire_lock():
        try:
            acquired.append(root.acquire_lock("exclusive", timeout_seconds=2.0))
        except BaseException as error:
            errors.append(error)

    worker = threading.Thread(target=acquire_lock, name="acquirer", daemon=True)
    worker.start()
    assert pending.add_entered.wait(3.0), "worker never reached pending registration"

    def release_registration_after_fork_blocks():
        assert guard.fork_before_entered.wait(5.0), "at-fork before hook never entered"
        pending.allow_add.set()

    releaser = threading.Thread(
        target=release_registration_after_fork_blocks,
        name="registration-releaser",
        daemon=True,
    )
    releaser.start()
    child_ready_read, child_ready_write = os.pipe()
    child_exit_read, child_exit_write = os.pipe()
    child_pid = os.fork()
    if child_pid == 0:
        signal.alarm(8)
        os.close(child_ready_read)
        os.close(child_exit_write)
        file_fd = pending.last_fd
        closed = False
        try:
            os.fstat(file_fd)
        except OSError as error:
            closed = error.errno == 9
        status = b"C" if closed and not pending.values else b"F"
        os.write(child_ready_write, status)
        os.close(child_ready_write)
        readable, _, _ = select.select([child_exit_read], [], [], 5.0)
        if readable:
            os.read(child_exit_read, 1)
            os.close(child_exit_read)
            os._exit(0 if status == b"C" else 2)
        os._exit(3)

    os.close(child_ready_write)
    os.close(child_exit_read)
    allow_flock.set()
    worker.join(5.0)
    releaser.join(5.0)
    assert not worker.is_alive() and not releaser.is_alive()
    assert not errors, repr(errors)
    assert len(acquired) == 1
    assert flock_entered.is_set()
    readable, _, _ = select.select([child_ready_read], [], [], 5.0)
    assert readable, "child did not report pending cleanup"
    assert os.read(child_ready_read, 1) == b"C"
    os.close(child_ready_read)
    acquired[0].close()
    replacement = root.acquire_lock("exclusive", timeout_seconds=0.0)
    replacement.close()
    os.write(child_exit_write, b"X")
    os.close(child_exit_write)
    waited_pid, status = os.waitpid(child_pid, 0)
    assert waited_pid == child_pid and os.waitstatus_to_exitcode(status) == 0
    root.close()
"""
    _run_isolated_script(script)


@pytest.mark.process
def test_fork_waits_for_live_promotion_and_child_closes_promoted_ofd() -> None:
    script = r"""
import errno
import os
import select
import signal
import tempfile
import threading
from pathlib import Path

import shardlift.checkpoint_fs as checkpoint_fs

class ObservableGuard:
    def __init__(self):
        self.lock = threading.Lock()
        self.fork_before_entered = threading.Event()

    def acquire(self):
        if threading.current_thread().name == "MainThread":
            self.fork_before_entered.set()
        self.lock.acquire()

    def release(self):
        self.lock.release()

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, *_args):
        self.release()

class BlockingLiveRegistry:
    def __init__(self):
        self.values = set()
        self.last_lock = None
        self.add_entered = threading.Event()
        self.allow_add = threading.Event()

    def add(self, lock):
        self.last_lock = lock
        self.add_entered.set()
        assert self.allow_add.wait(5.0), "live registration was never released"
        self.values.add(lock)

    def discard(self, lock):
        self.values.discard(lock)

    def clear(self):
        self.values.clear()

    def __iter__(self):
        return iter(tuple(self.values))

with tempfile.TemporaryDirectory(prefix="sl-fork-promote-", dir="/tmp") as raw:
    path = Path(raw) / "checkpoint"
    path.mkdir(mode=0o700)
    path.chmod(0o700)
    root = checkpoint_fs.PinnedCheckpointRoot(path)
    root.initialize()
    guard = ObservableGuard()
    live = BlockingLiveRegistry()
    checkpoint_fs._LOCK_FORK_GUARD = guard
    checkpoint_fs._LIVE_LOCKS = live
    acquired = []
    errors = []

    def acquire_lock():
        try:
            acquired.append(root.acquire_lock("exclusive", timeout_seconds=2.0))
        except BaseException as error:
            errors.append(error)

    worker = threading.Thread(target=acquire_lock, name="acquirer", daemon=True)
    worker.start()
    assert live.add_entered.wait(3.0), "worker never reached live promotion"

    def release_promotion_after_fork_blocks():
        assert guard.fork_before_entered.wait(5.0), "at-fork before hook never entered"
        live.allow_add.set()

    releaser = threading.Thread(
        target=release_promotion_after_fork_blocks,
        name="promotion-releaser",
        daemon=True,
    )
    releaser.start()
    child_ready_read, child_ready_write = os.pipe()
    child_exit_read, child_exit_write = os.pipe()
    child_pid = os.fork()
    if child_pid == 0:
        signal.alarm(8)
        os.close(child_ready_read)
        os.close(child_exit_write)
        promoted = live.last_lock
        closed = False
        try:
            os.fstat(promoted._fd)
        except OSError as error:
            closed = error.errno == errno.EBADF
        status = (
            b"C"
            if closed
            and promoted.closed
            and not live.values
            and not checkpoint_fs._PENDING_LOCK_FDS
            else b"F"
        )
        os.write(child_ready_write, status)
        os.close(child_ready_write)
        readable, _, _ = select.select([child_exit_read], [], [], 5.0)
        if readable:
            os.read(child_exit_read, 1)
            os.close(child_exit_read)
            os._exit(0 if status == b"C" else 2)
        os._exit(3)

    os.close(child_ready_write)
    os.close(child_exit_read)
    worker.join(5.0)
    releaser.join(5.0)
    assert not worker.is_alive() and not releaser.is_alive()
    assert not errors, repr(errors)
    assert len(acquired) == 1
    readable, _, _ = select.select([child_ready_read], [], [], 5.0)
    assert readable, "child did not report promoted-live cleanup"
    assert os.read(child_ready_read, 1) == b"C"
    os.close(child_ready_read)
    acquired[0].close()
    replacement = root.acquire_lock("exclusive", timeout_seconds=0.0)
    replacement.close()
    os.write(child_exit_write, b"X")
    os.close(child_exit_write)
    waited_pid, status = os.waitpid(child_pid, 0)
    assert waited_pid == child_pid and os.waitstatus_to_exitcode(status) == 0
    root.close()
"""
    _run_isolated_script(script)


@pytest.mark.process
def test_close_side_fork_child_closes_registered_ofd_before_parent_close() -> None:
    script = r"""
import fcntl
import os
import select
import signal
import tempfile
import threading
from pathlib import Path

import shardlift.checkpoint_fs as checkpoint_fs

class PausingForkGuard:
    def __init__(self):
        self.lock = threading.Lock()
        self.pause_fork = False
        self.before_acquired = threading.Event()
        self.allow_fork = threading.Event()
        self.close_attempted = threading.Event()

    def acquire(self):
        name = threading.current_thread().name
        if name == "closer":
            self.close_attempted.set()
        self.lock.acquire()
        if name == "forker" and self.pause_fork:
            self.before_acquired.set()
            assert self.allow_fork.wait(5.0), "paused fork was never released"

    def release(self):
        self.lock.release()

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, *_args):
        self.release()

with tempfile.TemporaryDirectory(prefix="sl-fork-close-", dir="/tmp") as raw:
    path = Path(raw) / "checkpoint"
    path.mkdir(mode=0o700)
    path.chmod(0o700)
    root = checkpoint_fs.PinnedCheckpointRoot(path)
    root.initialize()
    flock_fds = []
    real_flock = fcntl.flock

    def record_flock(file_fd, operation):
        flock_fds.append(file_fd)
        return real_flock(file_fd, operation)

    fcntl.flock = record_flock
    held = root.acquire_lock("exclusive", timeout_seconds=0.0)
    held_fd = flock_fds[-1]
    guard = PausingForkGuard()
    guard.pause_fork = True
    checkpoint_fs._LOCK_FORK_GUARD = guard
    child_ready_read, child_ready_write = os.pipe()
    child_exit_read, child_exit_write = os.pipe()
    child_pids = []
    fork_returned = threading.Event()
    close_done = threading.Event()
    errors = []

    def fork_process():
        try:
            child_pid = os.fork()
            if child_pid == 0:
                signal.alarm(8)
                os.close(child_ready_read)
                os.close(child_exit_write)
                closed = False
                try:
                    os.fstat(held_fd)
                except OSError as error:
                    closed = error.errno == 9
                status = b"C" if closed and held.closed and not tuple(checkpoint_fs._LIVE_LOCKS) else b"F"
                os.write(child_ready_write, status)
                os.close(child_ready_write)
                readable, _, _ = select.select([child_exit_read], [], [], 5.0)
                if readable:
                    os.read(child_exit_read, 1)
                    os.close(child_exit_read)
                    os._exit(0 if status == b"C" else 2)
                os._exit(3)
            child_pids.append(child_pid)
        except BaseException as error:
            errors.append(error)
        finally:
            fork_returned.set()

    def close_lock():
        try:
            held.close()
        except BaseException as error:
            errors.append(error)
        finally:
            close_done.set()

    forker = threading.Thread(target=fork_process, name="forker", daemon=True)
    forker.start()
    assert guard.before_acquired.wait(3.0), "fork before hook did not acquire guard"
    closer = threading.Thread(target=close_lock, name="closer", daemon=True)
    closer.start()
    assert guard.close_attempted.wait(3.0), "close never attempted guarded section"
    assert not close_done.wait(0.1), "close unexpectedly crossed fork guard"
    guard.allow_fork.set()
    assert fork_returned.wait(5.0) and close_done.wait(5.0)
    forker.join(1.0)
    closer.join(1.0)
    assert not forker.is_alive() and not closer.is_alive()
    assert not errors, repr(errors)
    assert len(child_pids) == 1
    os.close(child_ready_write)
    os.close(child_exit_read)
    readable, _, _ = select.select([child_ready_read], [], [], 5.0)
    assert readable, "child did not report live-registry cleanup"
    assert os.read(child_ready_read, 1) == b"C"
    os.close(child_ready_read)
    replacement = root.acquire_lock("exclusive", timeout_seconds=0.0)
    replacement.close()
    os.write(child_exit_write, b"X")
    os.close(child_exit_write)
    waited_pid, status = os.waitpid(child_pids[0], 0)
    assert waited_pid == child_pids[0] and os.waitstatus_to_exitcode(status) == 0
    root.close()
"""
    _run_isolated_script(script)


@pytest.mark.process
def test_inherited_capabilities_are_rejected_without_releasing_parent_lock(tmp_path: Path) -> None:
    path, root = _initialized_root(tmp_path)
    parent_lock = root.acquire_lock("exclusive", timeout_seconds=0.0)
    read_fd, write_fd = os.pipe()
    child_pid = os.fork()
    if child_pid == 0:
        os.close(read_fd)
        results = bytearray()
        try:
            try:
                root.fileno()
            except CheckpointLifecycleError:
                results.extend(b"R")
            try:
                _ = parent_lock.mode
            except CheckpointLifecycleError:
                results.extend(b"L")
            fresh_root = PinnedCheckpointRoot(path)
            try:
                try:
                    fresh_root.acquire_lock("shared", timeout_seconds=0.0)
                except CheckpointLockTimeoutError:
                    results.extend(b"B")
            finally:
                fresh_root.close()
            parent_lock.close()
            root.close()
            os.write(write_fd, bytes(results))
            os.close(write_fd)
            os._exit(0)
        except BaseException:
            os._exit(1)

    os.close(write_fd)
    try:
        result = os.read(read_fd, 16)
        waited_pid, status = os.waitpid(child_pid, 0)
    finally:
        os.close(read_fd)
    assert waited_pid == child_pid
    assert os.waitstatus_to_exitcode(status) == 0
    assert result == b"RLB"

    with pytest.raises(CheckpointLockTimeoutError):
        root.acquire_lock("shared", timeout_seconds=0.0)
    parent_lock.close()
    with root.acquire_lock("shared", timeout_seconds=0.0):
        pass
    root.close()


@pytest.mark.process
def test_fork_hook_closes_child_lock_fd_so_parent_release_is_final(tmp_path: Path) -> None:
    _path, root = _initialized_root(tmp_path)
    parent_lock = root.acquire_lock("exclusive", timeout_seconds=0.0)
    child_ready_read, child_ready_write = os.pipe()
    child_exit_read, child_exit_write = os.pipe()
    child_pid = os.fork()
    if child_pid == 0:
        os.close(child_ready_read)
        os.close(child_exit_write)
        try:
            os.write(child_ready_write, b"R")
            os.close(child_ready_write)
            os.read(child_exit_read, 1)
            os.close(child_exit_read)
            os._exit(0)
        except BaseException:
            os._exit(1)

    os.close(child_ready_write)
    os.close(child_exit_read)
    replacement: CheckpointLock | None = None
    try:
        assert os.read(child_ready_read, 1) == b"R"
        os.close(child_ready_read)
        parent_lock.close()
        replacement = root.acquire_lock("exclusive", timeout_seconds=0.0)
    finally:
        if replacement is not None:
            replacement.close()
        os.write(child_exit_write, b"X")
        os.close(child_exit_write)
        waited_pid, status = os.waitpid(child_pid, 0)
        root.close()
    assert waited_pid == child_pid
    assert os.waitstatus_to_exitcode(status) == 0


def test_rename_noreplace_atomically_moves_a_real_relative_name(tmp_path: Path) -> None:
    source_directory = tmp_path / "source"
    destination_directory = tmp_path / "destination"
    source_directory.mkdir()
    destination_directory.mkdir()
    (source_directory / "pending").write_bytes(b"payload")
    source_fd = os.open(source_directory, os.O_RDONLY | os.O_DIRECTORY)
    destination_fd = os.open(destination_directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        rename_noreplace(source_fd, "pending", destination_fd, "installed")
    finally:
        os.close(destination_fd)
        os.close(source_fd)

    assert not (source_directory / "pending").exists()
    assert (destination_directory / "installed").read_bytes() == b"payload"


def test_rename_noreplace_preserves_both_files_when_destination_exists(tmp_path: Path) -> None:
    source_directory = tmp_path / "source"
    destination_directory = tmp_path / "destination"
    source_directory.mkdir()
    destination_directory.mkdir()
    (source_directory / "pending").write_bytes(b"new")
    (destination_directory / "installed").write_bytes(b"old")
    source_fd = os.open(source_directory, os.O_RDONLY | os.O_DIRECTORY)
    destination_fd = os.open(destination_directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        with pytest.raises(FileExistsError) as captured:
            rename_noreplace(source_fd, "pending", destination_fd, "installed")
    finally:
        os.close(destination_fd)
        os.close(source_fd)

    assert captured.value.errno == errno.EEXIST
    assert captured.value.filename == "installed"
    assert (source_directory / "pending").read_bytes() == b"new"
    assert (destination_directory / "installed").read_bytes() == b"old"


def test_rename_noreplace_passes_exact_fds_bytes_and_flag(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[int, bytes, int, bytes, int]] = []

    def fake_renameat2(
        source_fd: int,
        source: bytes,
        destination_fd: int,
        destination: bytes,
        flags: int,
    ) -> int:
        calls.append((source_fd, source, destination_fd, destination, flags))
        return 0

    monkeypatch.setattr(checkpoint_fs, "_load_renameat2", lambda: fake_renameat2)

    rename_noreplace(17, "source", 23, "destination")

    assert calls == [(17, b"source", 23, b"destination", RENAME_NOREPLACE)]


@pytest.mark.parametrize(
    ("source_fd", "destination_fd"),
    [
        (-1, 0),
        (0, -1),
        (True, 0),
        (0, False),
        (_IntegerSubclass(1), 0),
        (1 << 100, 0),
        (0, 1 << 100),
    ],
)
def test_rename_noreplace_rejects_non_plain_nonnegative_descriptors(
    monkeypatch: pytest.MonkeyPatch,
    source_fd: object,
    destination_fd: object,
) -> None:
    monkeypatch.setattr(
        checkpoint_fs,
        "_load_renameat2",
        lambda: pytest.fail("renameat2 must not load for invalid descriptors"),
    )

    with pytest.raises(CheckpointLifecycleError):
        rename_noreplace(
            cast(Any, source_fd),
            "source",
            cast(Any, destination_fd),
            "destination",
        )


@pytest.mark.parametrize(
    ("source", "destination"),
    [
        ("", "destination"),
        (".", "destination"),
        ("source/path", "destination"),
        ("source", ".."),
        ("source", "destination/path"),
        (cast(str, b"source"), "destination"),
    ],
)
def test_rename_noreplace_rejects_unsafe_components_before_loading_primitive(
    monkeypatch: pytest.MonkeyPatch,
    source: str,
    destination: str,
) -> None:
    monkeypatch.setattr(
        checkpoint_fs,
        "_load_renameat2",
        lambda: pytest.fail("renameat2 must not load for invalid components"),
    )

    with pytest.raises(CheckpointNameError):
        rename_noreplace(1, source, 2, destination)


@pytest.mark.parametrize("error_number", [errno.ENOSYS, errno.EINVAL, errno.EOPNOTSUPP])
def test_rename_noreplace_maps_unavailable_primitive_errors(
    monkeypatch: pytest.MonkeyPatch,
    error_number: int,
) -> None:
    def unsupported(_sfd: int, _src: bytes, _dfd: int, _dst: bytes, _flags: int) -> int:
        ctypes.set_errno(error_number)
        return -1

    monkeypatch.setattr(checkpoint_fs, "_load_renameat2", lambda: unsupported)

    with pytest.raises(CheckpointPrimitiveUnsupported, match=f"errno {error_number}"):
        rename_noreplace(1, "source", 2, "destination")


@pytest.mark.parametrize("error_number", [errno.EXDEV, errno.EIO, errno.ENOENT, 0])
def test_rename_noreplace_preserves_other_operation_errno(
    monkeypatch: pytest.MonkeyPatch,
    error_number: int,
) -> None:
    def fail(_sfd: int, _src: bytes, _dfd: int, _dst: bytes, _flags: int) -> int:
        ctypes.set_errno(error_number)
        return -1

    monkeypatch.setattr(checkpoint_fs, "_load_renameat2", lambda: fail)

    with pytest.raises(CheckpointOperationError) as captured:
        rename_noreplace(1, "source", 2, "destination")
    assert captured.value.error_number == error_number


def test_rename_noreplace_maps_mocked_eexist_to_file_exists(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def exists(_sfd: int, _src: bytes, _dfd: int, _dst: bytes, _flags: int) -> int:
        ctypes.set_errno(errno.EEXIST)
        return -1

    monkeypatch.setattr(checkpoint_fs, "_load_renameat2", lambda: exists)

    with pytest.raises(FileExistsError) as captured:
        rename_noreplace(1, "source", 2, "destination")
    assert captured.value.errno == errno.EEXIST
    assert captured.value.filename == "destination"


def test_renameat2_loader_rejects_non_linux_platform(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", "not-linux")

    with pytest.raises(CheckpointPrimitiveUnsupported, match="requires Linux"):
        checkpoint_fs._load_renameat2()


@pytest.mark.parametrize("failure", ["missing", "load_error"])
def test_renameat2_loader_normalizes_missing_libc_symbol(
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
) -> None:
    if failure == "missing":
        monkeypatch.setattr(ctypes, "CDLL", lambda *_args, **_kwargs: object())
    else:

        def fail_load(*_args: object, **_kwargs: object) -> object:
            raise OSError(errno.ENOENT, "libc unavailable")

        monkeypatch.setattr(ctypes, "CDLL", fail_load)

    with pytest.raises(CheckpointPrimitiveUnsupported, match="does not expose"):
        checkpoint_fs._load_renameat2()


def test_checkpoint_filesystem_import_is_torch_free() -> None:
    repository = Path(__file__).resolve().parents[1]
    environment = os.environ.copy()
    environment["PYTHONPATH"] = os.fspath(repository / "src")
    script = """
import builtins
real_import = builtins.__import__
def guarded(name, globals=None, locals=None, fromlist=(), level=0):
    if name == "torch" or name.startswith("torch."):
        raise AssertionError("checkpoint filesystem imported torch")
    return real_import(name, globals, locals, fromlist, level)
builtins.__import__ = guarded
import shardlift.checkpoint_fs
"""
    completed = subprocess.run(
        [sys.executable, "-S", "-c", script],
        cwd=repository,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
        timeout=20.0,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
