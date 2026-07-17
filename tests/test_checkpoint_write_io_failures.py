from __future__ import annotations

import errno
import os
import stat
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import cast

import pytest

import shardlift.checkpoint_write_io as write_io
from shardlift.checkpoint_fs import (
    DIRECTORY_MODE,
    REGULAR_FILE_MODE,
    CheckpointMetadataError,
    CheckpointOperationError,
    PinnedCheckpointRoot,
    _close_fds,
    _open_directory_at,
)
from shardlift.checkpoint_fs import (
    _fstat_regular as filesystem_fstat_regular,
)
from shardlift.checkpoint_write_io import (
    CheckpointImmutableCollisionError,
    CheckpointWriteIOError,
    close_descriptor,
    create_private_directory,
    create_regular_file,
    exact_regular_exists,
    install_immutable,
    remove_owned_directory,
    replace_relative,
    unlink_regular,
    write_all,
)


@contextmanager
def _initialized_layout(
    tmp_path: Path,
) -> Iterator[tuple[PinnedCheckpointRoot, dict[str, int]]]:
    root_path = tmp_path / "checkpoint"
    root_path.mkdir(mode=DIRECTORY_MODE)
    root_path.chmod(DIRECTORY_MODE)
    root = PinnedCheckpointRoot(root_path)
    root.initialize()
    opened: dict[str, int] = {}
    try:
        for name in ("manifests", "staging", "refs"):
            opened[name] = _open_directory_at(
                root.fileno(),
                name,
                expected_uid=os.geteuid(),
                root_device=root.device,
            )
        yield root, opened
    finally:
        _close_fds(
            tuple(reversed(tuple(opened.values()))),
            operation="closing write-I/O failure layout",
            suppress_errors=True,
        )
        root.close()


def _create_bytes(
    parent_fd: int,
    name: str,
    data: bytes,
    *,
    root: PinnedCheckpointRoot,
) -> None:
    file_fd = create_regular_file(
        parent_fd,
        name,
        expected_uid=os.geteuid(),
        root_device=root.device,
        label=name,
    )
    try:
        write_all(file_fd, data, label=name)
    finally:
        close_descriptor(file_fd, operation=f"creating {name}")


def _changed_stat(
    metadata: os.stat_result,
    index: int,
    value: int,
) -> os.stat_result:
    fields = list(metadata)
    fields[index] = value
    return os.stat_result(fields)


class _RawInterruptedOSError(OSError):
    """An EINTR OSError that is deliberately not InterruptedError."""


def test_create_directory_pin_and_regular_open_errors_preserve_errno(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _initialized_layout(tmp_path) as (root, layout):
        with monkeypatch.context() as scoped:

            def fail_pin(*args: object, **kwargs: object) -> int:
                del args, kwargs
                raise OSError(errno.EIO, "injected pin failure")

            scoped.setattr(write_io, "_open_created_directory_at", fail_pin)
            with pytest.raises(CheckpointOperationError, match="cannot pin") as captured:
                create_private_directory(
                    layout["staging"],
                    "unpinable",
                    expected_uid=os.geteuid(),
                    root_device=root.device,
                    label="unpinable transaction",
                )
            assert captured.value.error_number == errno.EIO

        with monkeypatch.context() as scoped:

            def deny_open(*args: object, **kwargs: object) -> int:
                del args, kwargs
                raise OSError(errno.EACCES, "injected denial")

            scoped.setattr(os, "open", deny_open)
            with pytest.raises(CheckpointOperationError, match="cannot create") as captured:
                create_regular_file(
                    layout["refs"],
                    "denied",
                    expected_uid=os.geteuid(),
                    root_device=root.device,
                    label="denied pointer",
                )
            assert captured.value.error_number == errno.EACCES


def test_create_regular_metadata_error_removes_only_the_created_inode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _initialized_layout(tmp_path) as (root, layout):
        refs_path = tmp_path / "checkpoint" / "refs"
        with monkeypatch.context() as scoped:

            def fail_chmod(file_fd: int, mode: int) -> None:
                del file_fd, mode
                raise OSError(errno.EIO, "injected metadata failure")

            scoped.setattr(os, "fchmod", fail_chmod)
            with pytest.raises(CheckpointOperationError, match="establish metadata") as captured:
                create_regular_file(
                    layout["refs"],
                    "metadata-error",
                    expected_uid=os.geteuid(),
                    root_device=root.device,
                    label="metadata-error pointer",
                )
            assert captured.value.error_number == errno.EIO
        assert not (refs_path / "metadata-error").exists()

        real_path_metadata = write_io._path_metadata

        def changed_path_metadata(parent_fd: int, name: str, *, label: str) -> os.stat_result:
            metadata = real_path_metadata(parent_fd, name, label=label)
            return _changed_stat(metadata, stat.ST_INO, metadata.st_ino + 1)

        with monkeypatch.context() as scoped:
            scoped.setattr(write_io, "_path_metadata", changed_path_metadata)
            with pytest.raises(CheckpointMetadataError, match="changed during creation"):
                create_regular_file(
                    layout["refs"],
                    "identity-race",
                    expected_uid=os.geteuid(),
                    root_device=root.device,
                    label="identity-race pointer",
                )
        assert not (refs_path / "identity-race").exists()


def test_create_regular_initial_fstat_error_cannot_claim_safe_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _initialized_layout(tmp_path) as (root, layout):
        with monkeypatch.context() as scoped:

            def fail_fstat(file_fd: int) -> os.stat_result:
                del file_fd
                raise OSError(errno.EIO, "injected initial fstat failure")

            scoped.setattr(os, "fstat", fail_fstat)
            with pytest.raises(CheckpointOperationError, match="establish metadata") as captured:
                create_regular_file(
                    layout["refs"],
                    "uninspected",
                    expected_uid=os.geteuid(),
                    root_device=root.device,
                    label="uninspected pointer",
                )
            assert captured.value.error_number == errno.EIO

        target = tmp_path / "checkpoint" / "refs" / "uninspected"
        assert target.is_file()
        target.unlink()


@pytest.mark.parametrize("cleanup_mode", ("changed", "stat_error"))
def test_create_regular_cleanup_does_not_unlink_unproven_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cleanup_mode: str,
) -> None:
    with _initialized_layout(tmp_path) as (root, layout):
        real_stat = os.stat

        def fail_chmod(file_fd: int, mode: int) -> None:
            del file_fd, mode
            raise OSError(errno.EIO, "injected metadata failure")

        def untrusted_stat(
            path: str,
            *,
            dir_fd: int | None = None,
            follow_symlinks: bool = True,
        ) -> os.stat_result:
            if cleanup_mode == "stat_error":
                raise OSError(errno.EIO, "injected stat failure")
            metadata = real_stat(path, dir_fd=dir_fd, follow_symlinks=follow_symlinks)
            return _changed_stat(metadata, stat.ST_INO, metadata.st_ino + 1)

        with monkeypatch.context() as scoped:
            scoped.setattr(os, "fchmod", fail_chmod)
            scoped.setattr(os, "stat", untrusted_stat)
            with pytest.raises(CheckpointOperationError, match="establish metadata"):
                create_regular_file(
                    layout["refs"],
                    "unproven",
                    expected_uid=os.geteuid(),
                    root_device=root.device,
                    label="unproven pointer",
                )

        assert (tmp_path / "checkpoint" / "refs" / "unproven").is_file()
        os.unlink("unproven", dir_fd=layout["refs"])


def test_write_all_handles_empty_raw_eintr_short_write_eio_and_zero_progress(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = tmp_path / "write-target"
    file_fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, REGULAR_FILE_MODE)
    real_write = os.write
    calls = 0

    try:
        with monkeypatch.context() as scoped:

            def reject_write(file_descriptor: int, data: bytes | memoryview) -> int:
                del file_descriptor, data
                raise AssertionError("empty writes must not call os.write")

            scoped.setattr(os, "write", reject_write)
            write_all(file_fd, b"", label="empty record")

        with monkeypatch.context() as scoped:

            def interrupted_short_write(
                file_descriptor: int,
                data: bytes | memoryview,
            ) -> int:
                nonlocal calls
                calls += 1
                if calls == 1:
                    raise _RawInterruptedOSError(errno.EINTR, "raw EINTR")
                return real_write(file_descriptor, bytes(data[:1]))

            scoped.setattr(os, "write", interrupted_short_write)
            write_all(file_fd, b"abc", label="interrupted record")

        with monkeypatch.context() as scoped:

            def fail_write(file_descriptor: int, data: bytes | memoryview) -> int:
                del file_descriptor, data
                raise OSError(errno.EIO, "injected write failure")

            scoped.setattr(os, "write", fail_write)
            with pytest.raises(CheckpointOperationError, match="cannot write") as captured:
                write_all(file_fd, b"x", label="failed record")
            assert captured.value.error_number == errno.EIO

        with monkeypatch.context() as scoped:
            scoped.setattr(os, "write", lambda file_descriptor, data: 0)
            with pytest.raises(CheckpointOperationError, match="invalid progress"):
                write_all(file_fd, b"x", label="zero-progress record")
    finally:
        os.close(file_fd)

    assert target.read_bytes() == b"abc"
    assert calls == 4


def test_exact_read_retries_interrupts_and_preserves_read_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _initialized_layout(tmp_path) as (root, layout):
        _create_bytes(layout["manifests"], "record", b"abc", root=root)
        real_read = os.read
        calls = 0

        with monkeypatch.context() as scoped:

            def interrupted_read(file_fd: int, size: int) -> bytes:
                nonlocal calls
                calls += 1
                if calls == 1:
                    raise InterruptedError
                if calls == 2:
                    raise _RawInterruptedOSError(errno.EINTR, "raw EINTR")
                return real_read(file_fd, size)

            scoped.setattr(os, "read", interrupted_read)
            assert exact_regular_exists(
                layout["manifests"],
                "record",
                b"abc",
                expected_uid=os.geteuid(),
                root_device=root.device,
                label="interrupted manifest",
            )
        assert calls == 4

        with monkeypatch.context() as scoped:

            def fail_read(file_fd: int, size: int) -> bytes:
                del file_fd, size
                raise OSError(errno.EIO, "injected read failure")

            scoped.setattr(os, "read", fail_read)
            with pytest.raises(CheckpointOperationError, match="cannot read") as captured:
                exact_regular_exists(
                    layout["manifests"],
                    "record",
                    b"abc",
                    expected_uid=os.geteuid(),
                    root_device=root.device,
                    label="failed manifest",
                )
            assert captured.value.error_number == errno.EIO

        with monkeypatch.context() as scoped:
            scoped.setattr(os, "read", lambda file_fd, size: cast(bytes, object()))
            with pytest.raises(CheckpointOperationError, match="invalid bytes"):
                exact_regular_exists(
                    layout["manifests"],
                    "record",
                    b"abc",
                    expected_uid=os.geteuid(),
                    root_device=root.device,
                    label="invalid-read manifest",
                )


def test_exact_regular_rejects_missing_unsafe_and_unreadable_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _initialized_layout(tmp_path) as (root, layout):
        with pytest.raises(CheckpointImmutableCollisionError, match="is missing"):
            exact_regular_exists(
                layout["manifests"],
                "missing",
                b"abc",
                expected_uid=os.geteuid(),
                root_device=root.device,
                label="missing manifest",
            )
        with pytest.raises(TypeError, match="exact bytes"):
            exact_regular_exists(
                layout["manifests"],
                "missing",
                bytearray(b"abc"),  # type: ignore[arg-type]
                expected_uid=os.geteuid(),
                root_device=root.device,
                label="mutable expectation",
                missing_ok=True,
            )

        _create_bytes(layout["manifests"], "record", b"abc", root=root)
        real_open = os.open

        def fail_selected_open(
            path: str,
            flags: int,
            mode: int = 0o777,
            *,
            dir_fd: int | None = None,
            selected_flags: int,
            error_number: int,
        ) -> int:
            if flags == selected_flags:
                raise OSError(error_number, "injected open failure")
            return real_open(path, flags, mode, dir_fd=dir_fd)

        for error_number, message in (
            (errno.ELOOP, "pathname is unsafe"),
            (errno.EACCES, "cannot inspect"),
        ):
            with monkeypatch.context() as scoped:

                def fail_path_open(
                    path: str,
                    flags: int,
                    mode: int = 0o777,
                    *,
                    dir_fd: int | None = None,
                    injected_error: int = error_number,
                ) -> int:
                    return fail_selected_open(
                        path,
                        flags,
                        mode,
                        dir_fd=dir_fd,
                        selected_flags=write_io._PATH_REGULAR_FLAGS,
                        error_number=injected_error,
                    )

                scoped.setattr(os, "open", fail_path_open)
                expected_error = (
                    CheckpointImmutableCollisionError
                    if error_number == errno.ELOOP
                    else CheckpointOperationError
                )
                with pytest.raises(expected_error, match=message):
                    exact_regular_exists(
                        layout["manifests"],
                        "record",
                        b"abc",
                        expected_uid=os.geteuid(),
                        root_device=root.device,
                        label="uninspectable manifest",
                    )

        for error_number, message in (
            (errno.ENOENT, "changed after metadata preflight"),
            (errno.EACCES, "cannot open"),
        ):
            with monkeypatch.context() as scoped:

                def fail_read_open(
                    path: str,
                    flags: int,
                    mode: int = 0o777,
                    *,
                    dir_fd: int | None = None,
                    injected_error: int = error_number,
                ) -> int:
                    return fail_selected_open(
                        path,
                        flags,
                        mode,
                        dir_fd=dir_fd,
                        selected_flags=write_io._READ_REGULAR_FLAGS,
                        error_number=injected_error,
                    )

                scoped.setattr(os, "open", fail_read_open)
                expected_error = (
                    CheckpointImmutableCollisionError
                    if error_number == errno.ENOENT
                    else CheckpointOperationError
                )
                with pytest.raises(expected_error, match=message):
                    exact_regular_exists(
                        layout["manifests"],
                        "record",
                        b"abc",
                        expected_uid=os.geteuid(),
                        root_device=root.device,
                        label="unreadable manifest",
                    )


def test_exact_regular_detects_truncation_and_trailing_data(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _initialized_layout(tmp_path) as (root, layout):
        _create_bytes(layout["manifests"], "record", b"abc", root=root)
        with monkeypatch.context() as scoped:
            scoped.setattr(os, "read", lambda file_fd, size: b"")
            with pytest.raises(CheckpointImmutableCollisionError, match="truncated"):
                exact_regular_exists(
                    layout["manifests"],
                    "record",
                    b"abc",
                    expected_uid=os.geteuid(),
                    root_device=root.device,
                    label="truncated manifest",
                )

        _create_bytes(layout["manifests"], "long", b"abcd", root=root)
        real_fstat_regular = filesystem_fstat_regular

        def report_three_bytes(
            file_fd: int,
            *,
            label: str,
            expected_uid: int,
            root_device: int,
        ) -> os.stat_result:
            metadata = real_fstat_regular(
                file_fd,
                label=label,
                expected_uid=expected_uid,
                root_device=root_device,
            )
            return _changed_stat(metadata, stat.ST_SIZE, 3)

        with monkeypatch.context() as scoped:
            scoped.setattr(write_io, "_fstat_regular", report_three_bytes)
            with pytest.raises(CheckpointImmutableCollisionError, match="trailing bytes"):
                exact_regular_exists(
                    layout["manifests"],
                    "long",
                    b"abc",
                    expected_uid=os.geteuid(),
                    root_device=root.device,
                    label="appended manifest",
                )


@pytest.mark.parametrize(
    ("race_point", "message"),
    (
        (2, "changed after metadata preflight"),
        (3, "changed while being read"),
    ),
)
def test_exact_regular_detects_descriptor_identity_races(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    race_point: int,
    message: str,
) -> None:
    with _initialized_layout(tmp_path) as (root, layout):
        _create_bytes(layout["manifests"], "record", b"abc", root=root)
        real_fstat_regular = filesystem_fstat_regular
        calls = 0

        def raced_fstat(
            file_fd: int,
            *,
            label: str,
            expected_uid: int,
            root_device: int,
        ) -> os.stat_result:
            nonlocal calls
            calls += 1
            metadata = real_fstat_regular(
                file_fd,
                label=label,
                expected_uid=expected_uid,
                root_device=root_device,
            )
            if calls == race_point:
                return _changed_stat(metadata, stat.ST_INO, metadata.st_ino + 1)
            return metadata

        monkeypatch.setattr(write_io, "_fstat_regular", raced_fstat)
        with pytest.raises(CheckpointImmutableCollisionError, match=message):
            exact_regular_exists(
                layout["manifests"],
                "record",
                b"abc",
                expected_uid=os.geteuid(),
                root_device=root.device,
                label="raced manifest",
            )


def test_exact_regular_detects_final_path_race_and_stat_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _initialized_layout(tmp_path) as (root, layout):
        _create_bytes(layout["manifests"], "record", b"abc", root=root)
        real_path_metadata = write_io._path_metadata

        def changed_path(parent_fd: int, name: str, *, label: str) -> os.stat_result:
            metadata = real_path_metadata(parent_fd, name, label=label)
            return _changed_stat(metadata, stat.ST_INO, metadata.st_ino + 1)

        with monkeypatch.context() as scoped:
            scoped.setattr(write_io, "_path_metadata", changed_path)
            with pytest.raises(CheckpointImmutableCollisionError, match="pathname changed"):
                exact_regular_exists(
                    layout["manifests"],
                    "record",
                    b"abc",
                    expected_uid=os.geteuid(),
                    root_device=root.device,
                    label="path-raced manifest",
                )

        with monkeypatch.context() as scoped:

            def fail_stat(*args: object, **kwargs: object) -> os.stat_result:
                del args, kwargs
                raise OSError(errno.EIO, "injected stat failure")

            scoped.setattr(os, "stat", fail_stat)
            with pytest.raises(CheckpointOperationError, match="cannot inspect") as captured:
                exact_regular_exists(
                    layout["manifests"],
                    "record",
                    b"abc",
                    expected_uid=os.geteuid(),
                    root_device=root.device,
                    label="unstatable manifest",
                )
            assert captured.value.error_number == errno.EIO


def test_exact_regular_wraps_metadata_failure_after_read(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _initialized_layout(tmp_path) as (root, layout):
        _create_bytes(layout["manifests"], "record", b"abc", root=root)
        real_fstat_regular = filesystem_fstat_regular
        calls = 0

        def fail_final_fstat(
            file_fd: int,
            *,
            label: str,
            expected_uid: int,
            root_device: int,
        ) -> os.stat_result:
            nonlocal calls
            calls += 1
            if calls == 3:
                raise CheckpointMetadataError("injected final metadata failure")
            return real_fstat_regular(
                file_fd,
                label=label,
                expected_uid=expected_uid,
                root_device=root_device,
            )

        monkeypatch.setattr(write_io, "_fstat_regular", fail_final_fstat)
        with pytest.raises(CheckpointImmutableCollisionError, match="metadata differs"):
            exact_regular_exists(
                layout["manifests"],
                "record",
                b"abc",
                expected_uid=os.geteuid(),
                root_device=root.device,
                label="metadata-raced manifest",
            )


def test_exact_regular_wraps_metadata_failure_before_read(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _initialized_layout(tmp_path) as (root, layout):
        _create_bytes(layout["manifests"], "record", b"abc", root=root)
        real_fstat_regular = filesystem_fstat_regular
        calls = 0

        def fail_readable_fstat(
            file_fd: int,
            *,
            label: str,
            expected_uid: int,
            root_device: int,
        ) -> os.stat_result:
            nonlocal calls
            calls += 1
            if calls == 2:
                raise CheckpointMetadataError("injected readable metadata failure")
            return real_fstat_regular(
                file_fd,
                label=label,
                expected_uid=expected_uid,
                root_device=root_device,
            )

        monkeypatch.setattr(write_io, "_fstat_regular", fail_readable_fstat)
        with pytest.raises(CheckpointImmutableCollisionError, match="metadata differs"):
            exact_regular_exists(
                layout["manifests"],
                "record",
                b"abc",
                expected_uid=os.geteuid(),
                root_device=root.device,
                label="unreadable-metadata manifest",
            )


@pytest.mark.parametrize(
    ("missing_ok", "expected_message"),
    ((False, "disappeared before unlink"), (True, None)),
)
def test_unlink_regular_handles_disappearance_after_preflight(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    missing_ok: bool,
    expected_message: str | None,
) -> None:
    with _initialized_layout(tmp_path) as (root, layout):
        _create_bytes(layout["refs"], "pointer", b"abc", root=root)

        def disappear(name: str, *, dir_fd: int | None = None) -> None:
            del name, dir_fd
            raise FileNotFoundError(errno.ENOENT, "injected disappearance")

        monkeypatch.setattr(os, "unlink", disappear)
        if expected_message is None:
            assert not unlink_regular(
                layout["refs"],
                "pointer",
                expected_uid=os.geteuid(),
                root_device=root.device,
                label="disappearing pointer",
                missing_ok=missing_ok,
            )
        else:
            with pytest.raises(CheckpointImmutableCollisionError, match=expected_message):
                unlink_regular(
                    layout["refs"],
                    "pointer",
                    expected_uid=os.geteuid(),
                    root_device=root.device,
                    label="disappearing pointer",
                    missing_ok=missing_ok,
                )


def test_unlink_regular_rejects_identity_change_and_preserves_errno(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _initialized_layout(tmp_path) as (root, layout):
        real_path_metadata = write_io._path_metadata
        _create_bytes(layout["refs"], "raced", b"abc", root=root)

        def changed_path(parent_fd: int, name: str, *, label: str) -> os.stat_result:
            metadata = real_path_metadata(parent_fd, name, label=label)
            return _changed_stat(metadata, stat.ST_INO, metadata.st_ino + 1)

        with monkeypatch.context() as scoped:
            scoped.setattr(write_io, "_path_metadata", changed_path)
            with pytest.raises(CheckpointImmutableCollisionError, match="changed before unlink"):
                unlink_regular(
                    layout["refs"],
                    "raced",
                    expected_uid=os.geteuid(),
                    root_device=root.device,
                    label="raced pointer",
                )

        _create_bytes(layout["refs"], "denied", b"abc", root=root)
        with monkeypatch.context() as scoped:

            def deny_unlink(name: str, *, dir_fd: int | None = None) -> None:
                del name, dir_fd
                raise OSError(errno.EACCES, "injected denial")

            scoped.setattr(os, "unlink", deny_unlink)
            with pytest.raises(CheckpointOperationError, match="cannot unlink") as captured:
                unlink_regular(
                    layout["refs"],
                    "denied",
                    expected_uid=os.geteuid(),
                    root_device=root.device,
                    label="denied pointer",
                )
            assert captured.value.error_number == errno.EACCES


def test_install_and_replace_reject_invalid_content_and_syscall_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _initialized_layout(tmp_path) as (root, layout):
        with pytest.raises(TypeError, match="exact bytes"):
            install_immutable(
                layout["staging"],
                "source",
                layout["manifests"],
                "destination",
                bytearray(b"abc"),  # type: ignore[arg-type]
                expected_uid=os.geteuid(),
                root_device=root.device,
                label="mutable manifest",
            )

        with monkeypatch.context() as scoped:

            def fail_replace(*args: object, **kwargs: object) -> None:
                del args, kwargs
                raise OSError(errno.EXDEV, "injected cross-device replace")

            scoped.setattr(os, "replace", fail_replace)
            with pytest.raises(CheckpointOperationError, match="atomically replace") as captured:
                replace_relative(
                    layout["refs"],
                    "source",
                    layout["refs"],
                    "LATEST",
                    label="refs/LATEST",
                )
            assert captured.value.error_number == errno.EXDEV


def test_remove_owned_directory_wraps_metadata_and_rmdir_failures(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _initialized_layout(tmp_path) as (root, layout):
        directory_fd = create_private_directory(
            layout["staging"],
            "owned",
            expected_uid=os.geteuid(),
            root_device=root.device,
            label="owned transaction",
        )
        try:
            with monkeypatch.context() as scoped:

                def reject_metadata(
                    metadata: os.stat_result,
                    *,
                    label: str,
                    expected_uid: int,
                    root_device: int | None,
                ) -> None:
                    del metadata, label, expected_uid, root_device
                    raise CheckpointMetadataError("injected metadata mismatch")

                scoped.setattr(write_io, "_validate_directory_metadata", reject_metadata)
                with pytest.raises(CheckpointWriteIOError, match="metadata differs before removal"):
                    remove_owned_directory(
                        layout["staging"],
                        "owned",
                        directory_fd,
                        expected_uid=os.geteuid(),
                        root_device=root.device,
                        label="owned transaction",
                    )

            _create_bytes(directory_fd, "child", b"abc", root=root)
            with pytest.raises(CheckpointOperationError, match="cannot remove") as captured:
                remove_owned_directory(
                    layout["staging"],
                    "owned",
                    directory_fd,
                    expected_uid=os.geteuid(),
                    root_device=root.device,
                    label="nonempty transaction",
                )
            assert captured.value.error_number in (errno.ENOTEMPTY, errno.EEXIST)
        finally:
            close_descriptor(
                directory_fd,
                operation="closing owned transaction",
                suppress_errors=True,
            )


def test_remove_owned_directory_reports_missing_parent_name(
    tmp_path: Path,
) -> None:
    with _initialized_layout(tmp_path) as (root, layout):
        directory_fd = create_private_directory(
            layout["staging"],
            "owned",
            expected_uid=os.geteuid(),
            root_device=root.device,
            label="owned transaction",
        )
        staging_path = tmp_path / "checkpoint" / "staging"
        os.rename(staging_path / "owned", staging_path / "moved")
        try:
            with pytest.raises(CheckpointOperationError, match="cannot inspect") as captured:
                remove_owned_directory(
                    layout["staging"],
                    "owned",
                    directory_fd,
                    expected_uid=os.geteuid(),
                    root_device=root.device,
                    label="missing transaction",
                )
            assert captured.value.error_number == errno.ENOENT
        finally:
            close_descriptor(
                directory_fd,
                operation="closing moved transaction",
                suppress_errors=True,
            )
