from __future__ import annotations

import errno
import os
import stat
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest

import shardlift.checkpoint_write_io as write_io
from shardlift.checkpoint_fs import (
    DIRECTORY_MODE,
    REGULAR_FILE_MODE,
    CheckpointMetadataError,
    CheckpointOperationError,
    CheckpointPrimitiveUnsupported,
    PinnedCheckpointRoot,
    _close_fds,
    _open_directory_at,
)
from shardlift.checkpoint_write_io import (
    CheckpointImmutableCollisionError,
    CheckpointWriteIOError,
    close_descriptor,
    create_private_directory,
    create_regular_file,
    ensure_managed_directory,
    exact_regular_exists,
    fsync_descriptor,
    install_immutable,
    remove_owned_directory,
    replace_relative,
    unlink_regular,
    write_all,
)


@contextmanager
def _initialized_root(tmp_path: Path) -> Iterator[tuple[PinnedCheckpointRoot, dict[str, int]]]:
    root_path = tmp_path / "checkpoint"
    root_path.mkdir(mode=DIRECTORY_MODE)
    root_path.chmod(DIRECTORY_MODE)
    root = PinnedCheckpointRoot(root_path)
    root.initialize()
    opened: dict[str, int] = {}
    try:
        for name in ("objects", "manifests", "commits", "staging", "refs"):
            opened[name] = _open_directory_at(
                root.fileno(),
                name,
                expected_uid=os.geteuid(),
                root_device=root.device,
            )
        opened["sha256"] = _open_directory_at(
            opened["objects"],
            "sha256",
            expected_uid=os.geteuid(),
            root_device=root.device,
        )
        yield root, opened
    finally:
        _close_fds(
            tuple(reversed(tuple(opened.values()))),
            operation="closing write I/O test layout",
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
    descriptor = create_regular_file(
        parent_fd,
        name,
        expected_uid=os.geteuid(),
        root_device=root.device,
        label=name,
    )
    try:
        write_all(descriptor, data, label=name)
    finally:
        close_descriptor(descriptor, operation=f"writing {name}")


def test_exclusive_directory_regular_write_and_cleanup_contract(tmp_path: Path) -> None:
    with _initialized_root(tmp_path) as (root, layout):
        transaction_fd = create_private_directory(
            layout["staging"],
            "transaction",
            expected_uid=os.geteuid(),
            root_device=root.device,
            label="test transaction",
        )
        try:
            metadata = os.fstat(transaction_fd)
            assert stat.S_ISDIR(metadata.st_mode)
            assert stat.S_IMODE(metadata.st_mode) == DIRECTORY_MODE
            with pytest.raises(FileExistsError):
                create_private_directory(
                    layout["staging"],
                    "transaction",
                    expected_uid=os.geteuid(),
                    root_device=root.device,
                    label="colliding transaction",
                )

            observed_sizes: list[int] = []
            file_fd = create_regular_file(
                transaction_fd,
                "record.tmp",
                expected_uid=os.geteuid(),
                root_device=root.device,
                label="staged record",
            )
            try:
                write_all(
                    file_fd,
                    b"abcdef",
                    label="staged record",
                    after_strict_prefix=lambda: observed_sizes.append(os.fstat(file_fd).st_size),
                )
                fsync_descriptor(file_fd, label="staged record")
                file_metadata = os.fstat(file_fd)
                assert stat.S_ISREG(file_metadata.st_mode)
                assert stat.S_IMODE(file_metadata.st_mode) == REGULAR_FILE_MODE
            finally:
                close_descriptor(file_fd, operation="writing staged record")

            assert observed_sizes == [3]
            assert exact_regular_exists(
                transaction_fd,
                "record.tmp",
                b"abcdef",
                expected_uid=os.geteuid(),
                root_device=root.device,
                label="staged record",
            )
            with pytest.raises(FileExistsError):
                create_regular_file(
                    transaction_fd,
                    "record.tmp",
                    expected_uid=os.geteuid(),
                    root_device=root.device,
                    label="colliding staged record",
                )
            assert unlink_regular(
                transaction_fd,
                "record.tmp",
                expected_uid=os.geteuid(),
                root_device=root.device,
                label="staged record",
            )
            assert not unlink_regular(
                transaction_fd,
                "record.tmp",
                expected_uid=os.geteuid(),
                root_device=root.device,
                label="missing staged record",
                missing_ok=True,
            )
            remove_owned_directory(
                layout["staging"],
                "transaction",
                transaction_fd,
                expected_uid=os.geteuid(),
                root_device=root.device,
                label="test transaction",
            )
        finally:
            close_descriptor(
                transaction_fd,
                operation="closing test transaction",
                suppress_errors=True,
            )


def test_write_all_retries_interrupts_and_short_writes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = tmp_path / "target"
    descriptor = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, REGULAR_FILE_MODE)
    real_write = os.write
    calls = 0

    def interrupted_short_write(file_fd: int, data: bytes | memoryview) -> int:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise InterruptedError
        if calls == 2:
            raise OSError(errno.EINTR, "interrupted")
        return real_write(file_fd, bytes(data[:2]))

    try:
        monkeypatch.setattr(os, "write", interrupted_short_write)
        write_all(descriptor, b"abcdefgh", label="short-write record")
    finally:
        os.close(descriptor)

    assert target.read_bytes() == b"abcdefgh"
    assert calls == 6


@pytest.mark.parametrize("result", (0, -1, 4, True))
def test_write_all_rejects_invalid_progress(
    result: object,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(os, "write", lambda file_fd, data: result)
    with pytest.raises(CheckpointOperationError, match="invalid progress"):
        write_all(123, b"abc", label="invalid write")


def test_write_all_preserves_operation_errno_and_midpoint_requirements(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_write(file_fd: int, data: bytes | memoryview) -> int:
        raise OSError(errno.ENOSPC, "full")

    monkeypatch.setattr(os, "write", fail_write)
    with pytest.raises(CheckpointOperationError, match="cannot write") as captured:
        write_all(123, b"abc", label="full record")
    assert captured.value.error_number == errno.ENOSPC

    with pytest.raises(ValueError, match="at least two"):
        write_all(123, b"x", label="tiny record", after_strict_prefix=lambda: None)
    with pytest.raises(TypeError, match="exact bytes"):
        write_all(123, bytearray(b"x"), label="mutable record")  # type: ignore[arg-type]


def test_exact_regular_comparison_rejects_bytes_size_metadata_and_type(
    tmp_path: Path,
) -> None:
    with _initialized_root(tmp_path) as (root, layout):
        _create_bytes(layout["manifests"], "exact", b"abc", root=root)
        with pytest.raises(CheckpointImmutableCollisionError, match="bytes differ"):
            exact_regular_exists(
                layout["manifests"],
                "exact",
                b"abd",
                expected_uid=os.geteuid(),
                root_device=root.device,
                label="exact manifest",
            )
        with pytest.raises(CheckpointImmutableCollisionError, match="size differs"):
            exact_regular_exists(
                layout["manifests"],
                "exact",
                b"abcd",
                expected_uid=os.geteuid(),
                root_device=root.device,
                label="exact manifest",
            )

        os.chmod(tmp_path / "checkpoint" / "manifests" / "exact", 0o640)
        with pytest.raises(CheckpointImmutableCollisionError, match="metadata differs"):
            exact_regular_exists(
                layout["manifests"],
                "exact",
                b"abc",
                expected_uid=os.geteuid(),
                root_device=root.device,
                label="wrong-mode manifest",
            )

        directory = tmp_path / "checkpoint" / "manifests" / "directory"
        directory.mkdir(mode=DIRECTORY_MODE)
        with pytest.raises(CheckpointImmutableCollisionError, match="metadata differs"):
            exact_regular_exists(
                layout["manifests"],
                "directory",
                b"abc",
                expected_uid=os.geteuid(),
                root_device=root.device,
                label="directory collision",
            )
        assert not exact_regular_exists(
            layout["manifests"],
            "missing",
            b"abc",
            expected_uid=os.geteuid(),
            root_device=root.device,
            label="missing manifest",
            missing_ok=True,
        )


def test_immutable_install_handles_new_exact_reuse_and_mismatch(tmp_path: Path) -> None:
    with _initialized_root(tmp_path) as (root, layout):
        transaction_fd = create_private_directory(
            layout["staging"],
            "transaction",
            expected_uid=os.geteuid(),
            root_device=root.device,
            label="test transaction",
        )
        try:
            _create_bytes(transaction_fd, "new.tmp", b"new", root=root)
            assert (
                install_immutable(
                    transaction_fd,
                    "new.tmp",
                    layout["manifests"],
                    "installed",
                    b"new",
                    expected_uid=os.geteuid(),
                    root_device=root.device,
                    label="installed manifest",
                )
                == "installed"
            )
            assert exact_regular_exists(
                layout["manifests"],
                "installed",
                b"new",
                expected_uid=os.geteuid(),
                root_device=root.device,
                label="installed manifest",
            )

            _create_bytes(transaction_fd, "same.tmp", b"same", root=root)
            _create_bytes(layout["manifests"], "same", b"same", root=root)
            assert (
                install_immutable(
                    transaction_fd,
                    "same.tmp",
                    layout["manifests"],
                    "same",
                    b"same",
                    expected_uid=os.geteuid(),
                    root_device=root.device,
                    label="reused manifest",
                )
                == "reused"
            )
            assert not exact_regular_exists(
                transaction_fd,
                "same.tmp",
                b"same",
                expected_uid=os.geteuid(),
                root_device=root.device,
                label="removed duplicate",
                missing_ok=True,
            )

            _create_bytes(transaction_fd, "different.tmp", b"wanted", root=root)
            _create_bytes(layout["manifests"], "different", b"actual", root=root)
            with pytest.raises(CheckpointImmutableCollisionError, match="bytes differ"):
                install_immutable(
                    transaction_fd,
                    "different.tmp",
                    layout["manifests"],
                    "different",
                    b"wanted",
                    expected_uid=os.geteuid(),
                    root_device=root.device,
                    label="mismatched manifest",
                )
            assert exact_regular_exists(
                transaction_fd,
                "different.tmp",
                b"wanted",
                expected_uid=os.geteuid(),
                root_device=root.device,
                label="preserved staged mismatch",
            )
        finally:
            close_descriptor(
                transaction_fd,
                operation="closing immutable install transaction",
                suppress_errors=True,
            )


def test_immutable_install_never_retries_ambiguous_rename(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _initialized_root(tmp_path) as (root, layout):
        transaction_fd = create_private_directory(
            layout["staging"],
            "transaction",
            expected_uid=os.geteuid(),
            root_device=root.device,
            label="test transaction",
        )
        calls = 0

        def fail_rename(*args: object) -> None:
            nonlocal calls
            calls += 1
            raise CheckpointPrimitiveUnsupported("rename unsupported")

        try:
            _create_bytes(transaction_fd, "source.tmp", b"data", root=root)
            monkeypatch.setattr(write_io, "rename_noreplace", fail_rename)
            with pytest.raises(CheckpointPrimitiveUnsupported, match="unsupported"):
                install_immutable(
                    transaction_fd,
                    "source.tmp",
                    layout["manifests"],
                    "destination",
                    b"data",
                    expected_uid=os.geteuid(),
                    root_device=root.device,
                    label="manifest",
                )
            assert calls == 1
            assert exact_regular_exists(
                transaction_fd,
                "source.tmp",
                b"data",
                expected_uid=os.geteuid(),
                root_device=root.device,
                label="preserved source",
            )
        finally:
            close_descriptor(
                transaction_fd,
                operation="closing rename failure transaction",
                suppress_errors=True,
            )


def test_relative_replace_and_managed_fanout(tmp_path: Path) -> None:
    with _initialized_root(tmp_path) as (root, layout):
        fanout_fd = ensure_managed_directory(
            layout["sha256"],
            "ab",
            expected_uid=os.geteuid(),
            root_device=root.device,
        )
        close_descriptor(fanout_fd, operation="closing fanout")

        _create_bytes(layout["refs"], "LATEST", b"old", root=root)
        _create_bytes(
            layout["refs"], ".LATEST-00000000000000000000000000000000.tmp", b"new", root=root
        )
        replace_relative(
            layout["refs"],
            ".LATEST-00000000000000000000000000000000.tmp",
            layout["refs"],
            "LATEST",
            label="refs/LATEST",
        )
        assert exact_regular_exists(
            layout["refs"],
            "LATEST",
            b"new",
            expected_uid=os.geteuid(),
            root_device=root.device,
            label="refs/LATEST",
        )


def test_remove_owned_directory_rejects_path_inode_replacement(tmp_path: Path) -> None:
    with _initialized_root(tmp_path) as (root, layout):
        original_fd = create_private_directory(
            layout["staging"],
            "owned",
            expected_uid=os.geteuid(),
            root_device=root.device,
            label="owned transaction",
        )
        staging_path = tmp_path / "checkpoint" / "staging"
        os.rename(staging_path / "owned", staging_path / "moved")
        (staging_path / "owned").mkdir(mode=DIRECTORY_MODE)
        try:
            with pytest.raises(CheckpointWriteIOError, match="changed before removal"):
                remove_owned_directory(
                    layout["staging"],
                    "owned",
                    original_fd,
                    expected_uid=os.geteuid(),
                    root_device=root.device,
                    label="owned transaction",
                )
            assert (staging_path / "owned").is_dir()
            assert (staging_path / "moved").is_dir()
        finally:
            close_descriptor(
                original_fd,
                operation="closing moved transaction",
                suppress_errors=True,
            )


def test_creation_and_fsync_failures_preserve_typed_errno(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _initialized_root(tmp_path) as (root, layout):

        def fail_mkdir(*args: object, **kwargs: object) -> None:
            raise OSError(errno.ENOSPC, "full")

        monkeypatch.setattr(os, "mkdir", fail_mkdir)
        with pytest.raises(CheckpointOperationError, match="cannot create") as create_error:
            create_private_directory(
                layout["staging"],
                "transaction",
                expected_uid=os.geteuid(),
                root_device=root.device,
                label="transaction",
            )
        assert create_error.value.error_number == errno.ENOSPC

        monkeypatch.undo()
        file_fd = create_regular_file(
            layout["refs"],
            "temp",
            expected_uid=os.geteuid(),
            root_device=root.device,
            label="temp",
        )
        try:

            def fail_fsync(descriptor: int) -> None:
                raise OSError(errno.EIO, "I/O")

            monkeypatch.setattr(os, "fsync", fail_fsync)
            with pytest.raises(CheckpointOperationError, match="cannot fsync") as fsync_error:
                fsync_descriptor(file_fd, label="temp")
            assert fsync_error.value.error_number == errno.EIO
        finally:
            close_descriptor(file_fd, operation="closing temp")


def test_create_regular_rejects_wrong_metadata_without_leaving_name(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _initialized_root(tmp_path) as (root, layout):
        real_fchmod = os.fchmod

        def wrong_mode(file_fd: int, mode: int) -> None:
            del mode
            real_fchmod(file_fd, 0o640)

        monkeypatch.setattr(os, "fchmod", wrong_mode)
        with pytest.raises(CheckpointMetadataError, match="mode"):
            create_regular_file(
                layout["refs"],
                "bad",
                expected_uid=os.geteuid(),
                root_device=root.device,
                label="bad temp",
            )
        assert not (tmp_path / "checkpoint" / "refs" / "bad").exists()
