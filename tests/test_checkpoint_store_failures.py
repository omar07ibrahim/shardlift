from __future__ import annotations

import errno
import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from types import TracebackType
from typing import Never

import pytest
from helpers.checkpoint_fixture import initialize_store_root

import shardlift.checkpoint_store as checkpoint_store
from shardlift.checkpoint_authority import CheckpointCorruptionError
from shardlift.checkpoint_fs import (
    DIRECTORY_MODE,
    REGULAR_FILE_MODE,
    CheckpointMetadataError,
    CheckpointOperationError,
    PinnedCheckpointRoot,
    _fstat_regular,
    _open_directory_at,
)

PathLike = str | bytes | os.PathLike[str] | os.PathLike[bytes]


def _initialized_path(tmp_path: Path) -> Path:
    root_path = tmp_path / "checkpoint"
    initialize_store_root(root_path)
    return root_path


def _write_exact(path: Path, data: bytes = b"abc") -> None:
    path.write_bytes(data)
    path.chmod(REGULAR_FILE_MODE)


@contextmanager
def _locked_layout(root_path: Path) -> Iterator[checkpoint_store._LockedLayout]:
    with PinnedCheckpointRoot(root_path) as root:
        with root.acquire_lock("shared", timeout_seconds=0.0) as lock:
            with checkpoint_store._LockedLayout(lock) as layout:
                yield layout


@pytest.mark.parametrize("phase", ("path", "readable"))
@pytest.mark.parametrize("error_number", (errno.ENOENT, errno.EIO))
def test_regular_open_classifies_missing_paths_separately_from_io_failures(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    phase: str,
    error_number: int,
) -> None:
    root_path = _initialized_path(tmp_path)
    filename = "record"
    _write_exact(root_path / "commits" / filename)
    real_open = os.open
    opened_target_fds: list[int] = []

    with _locked_layout(root_path) as layout:

        def injected_open(
            path: PathLike,
            flags: int,
            mode: int = 0o777,
            *,
            dir_fd: int | None = None,
        ) -> int:
            is_path_open = flags & os.O_PATH == os.O_PATH
            if path == filename and (
                (phase == "path" and is_path_open) or (phase == "readable" and not is_path_open)
            ):
                raise OSError(error_number, "synthetic open failure")
            descriptor = real_open(path, flags, mode, dir_fd=dir_fd)
            if path == filename:
                opened_target_fds.append(descriptor)
            return descriptor

        monkeypatch.setattr(os, "open", injected_open)
        with pytest.raises((CheckpointCorruptionError, CheckpointOperationError)) as captured:
            checkpoint_store._open_regular(
                layout,
                layout.commits_fd,
                filename,
                label="test record",
            )

        if error_number == errno.ENOENT:
            assert type(captured.value) is CheckpointCorruptionError
            assert "missing or unsafe" in str(captured.value) or "metadata preflight" in str(
                captured.value
            )
        else:
            assert type(captured.value) is CheckpointOperationError
            assert captured.value.error_number == errno.EIO

        for descriptor in opened_target_fds:
            with pytest.raises(OSError) as closed:
                os.fstat(descriptor)
            assert closed.value.errno == errno.EBADF


@pytest.mark.parametrize(
    "failure_site",
    ("regular_path", "regular_readable", "directory", "read_end"),
)
@pytest.mark.parametrize("has_os_cause", (False, True))
def test_fstat_failure_cause_distinguishes_corruption_from_operation_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure_site: str,
    has_os_cause: bool,
) -> None:
    root_path = _initialized_path(tmp_path)
    filename = "record"
    _write_exact(root_path / "commits" / filename)
    fanout_path = root_path / "objects" / "sha256" / "aa"
    fanout_path.mkdir(mode=DIRECTORY_MODE)
    fanout_path.chmod(DIRECTORY_MODE)

    def raise_metadata_failure() -> Never:
        failure = CheckpointMetadataError("synthetic metadata failure")
        if has_os_cause:
            raise failure from OSError(errno.EIO, "synthetic fstat failure")
        raise failure

    regular_fstat_calls = 0
    failing_regular_call = {
        "regular_path": 1,
        "regular_readable": 2,
        "read_end": 3,
    }.get(failure_site)

    def failed_regular_fstat(
        file_fd: int,
        *,
        label: str,
        expected_uid: int,
        root_device: int,
    ) -> os.stat_result:
        nonlocal regular_fstat_calls
        regular_fstat_calls += 1
        if regular_fstat_calls == failing_regular_call:
            raise_metadata_failure()
        return _fstat_regular(
            file_fd,
            label=label,
            expected_uid=expected_uid,
            root_device=root_device,
        )

    def failed_directory_fstat(
        directory_fd: int,
        *,
        label: str,
        expected_uid: int,
        root_device: int | None,
    ) -> Never:
        del directory_fd, label, expected_uid, root_device
        raise_metadata_failure()

    if failure_site == "directory":
        monkeypatch.setattr(
            checkpoint_store,
            "_fstat_directory",
            failed_directory_fstat,
        )
    else:
        monkeypatch.setattr(
            checkpoint_store,
            "_fstat_regular",
            failed_regular_fstat,
        )

    with _locked_layout(root_path) as layout:

        def invoke() -> object:
            if failure_site in ("regular_path", "regular_readable"):
                return checkpoint_store._open_regular(
                    layout,
                    layout.commits_fd,
                    filename,
                    label="test record",
                )
            if failure_site == "read_end":
                responses = iter((b"abc", b""))

                def data_then_eof(file_fd: int, size: int) -> bytes:
                    del file_fd, size
                    return next(responses)

                monkeypatch.setattr(os, "read", data_then_eof)
                return checkpoint_store._read_regular(
                    layout,
                    layout.commits_fd,
                    filename,
                    label="test record",
                    maximum_bytes=3,
                    budget=checkpoint_store._WireBudget(3),
                )
            return checkpoint_store._open_variable_directory(
                layout,
                layout.objects_sha256_fd,
                "aa",
                label="test fanout",
            )

        if has_os_cause:
            with pytest.raises(CheckpointOperationError) as operation_captured:
                invoke()
            assert operation_captured.value.error_number == errno.EIO
            assert isinstance(operation_captured.value.__cause__, CheckpointMetadataError)
            assert isinstance(operation_captured.value.__cause__.__cause__, OSError)
        else:
            with pytest.raises(
                CheckpointCorruptionError, match="metadata is invalid"
            ) as corruption_captured:
                invoke()
            assert isinstance(corruption_captured.value.__cause__, CheckpointMetadataError)
            assert corruption_captured.value.__cause__.__cause__ is None


class _DirectoryEntry:
    def __init__(self, name: object) -> None:
        self.name = name


class _ScandirContext:
    def __init__(self, entries: tuple[object, ...]) -> None:
        self._entries = entries

    def __enter__(self) -> Iterator[object]:
        return iter(self._entries)

    def __exit__(
        self,
        exception_type: type[BaseException] | None,
        exception: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        del exception_type, exception, traceback


def test_scandir_oserror_is_an_operation_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    def failed_scandir(directory_fd: int) -> Never:
        del directory_fd
        raise OSError(errno.EIO, "synthetic scandir failure")

    monkeypatch.setattr(os, "scandir", failed_scandir)

    with pytest.raises(CheckpointOperationError, match="cannot enumerate test entries") as captured:
        checkpoint_store._bounded_names(123, maximum=1, label="test entries")
    assert captured.value.error_number == errno.EIO
    assert isinstance(captured.value.__cause__, OSError)


@pytest.mark.parametrize(
    ("entry", "expected_error"),
    (
        (_DirectoryEntry(b"not-text"), CheckpointCorruptionError),
        (object(), CheckpointOperationError),
    ),
)
def test_scandir_invalid_entries_fail_closed(
    monkeypatch: pytest.MonkeyPatch,
    entry: object,
    expected_error: type[BaseException],
) -> None:
    def invalid_scandir(directory_fd: int) -> _ScandirContext:
        del directory_fd
        return _ScandirContext((entry,))

    monkeypatch.setattr(os, "scandir", invalid_scandir)

    with pytest.raises(expected_error):
        checkpoint_store._bounded_names(123, maximum=1, label="test entries")


def test_read_once_retries_interrupted_reads(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = 0

    def interrupted_then_success(file_fd: int, size: int) -> bytes:
        nonlocal calls
        del file_fd
        calls += 1
        if calls == 1:
            raise InterruptedError(errno.EINTR, "synthetic interruption")
        assert size == 1
        return b"x"

    monkeypatch.setattr(os, "read", interrupted_then_success)

    assert checkpoint_store._read_once(123, 1, label="test record") == b"x"
    assert calls == 2


def test_read_once_wraps_io_failure_with_errno(monkeypatch: pytest.MonkeyPatch) -> None:
    def failed_read(file_fd: int, size: int) -> Never:
        del file_fd, size
        raise OSError(errno.EIO, "synthetic read failure")

    monkeypatch.setattr(os, "read", failed_read)

    with pytest.raises(CheckpointOperationError, match="cannot read test record") as captured:
        checkpoint_store._read_once(123, 1, label="test record")
    assert captured.value.error_number == errno.EIO
    assert isinstance(captured.value.__cause__, OSError)


@pytest.mark.parametrize("invalid_result", (bytearray(b"x"), b"too long"))
def test_read_once_rejects_nonbytes_and_oversized_results(
    monkeypatch: pytest.MonkeyPatch,
    invalid_result: object,
) -> None:
    def invalid_read(file_fd: int, size: int) -> object:
        del file_fd, size
        return invalid_result

    monkeypatch.setattr(os, "read", invalid_read)

    with pytest.raises(CheckpointOperationError, match="read returned invalid bytes"):
        checkpoint_store._read_once(123, 1, label="test record")


def test_regular_read_rejects_truncation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root_path = _initialized_path(tmp_path)
    filename = "record"
    _write_exact(root_path / "commits" / filename)

    def premature_eof(file_fd: int, size: int) -> bytes:
        del file_fd, size
        return b""

    monkeypatch.setattr(os, "read", premature_eof)
    with _locked_layout(root_path) as layout:
        with pytest.raises(CheckpointCorruptionError, match="truncated"):
            checkpoint_store._read_regular(
                layout,
                layout.commits_fd,
                filename,
                label="test record",
                maximum_bytes=3,
                budget=checkpoint_store._WireBudget(3),
            )


def test_regular_read_rejects_trailing_bytes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root_path = _initialized_path(tmp_path)
    filename = "record"
    _write_exact(root_path / "commits" / filename)
    responses = iter((b"abc", b"x"))

    def data_then_trailing(file_fd: int, size: int) -> bytes:
        del file_fd, size
        return next(responses)

    monkeypatch.setattr(os, "read", data_then_trailing)
    with _locked_layout(root_path) as layout:
        with pytest.raises(CheckpointCorruptionError, match="trailing bytes"):
            checkpoint_store._read_regular(
                layout,
                layout.commits_fd,
                filename,
                label="test record",
                maximum_bytes=3,
                budget=checkpoint_store._WireBudget(3),
            )


def test_regular_read_rejects_post_read_identity_change(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root_path = _initialized_path(tmp_path)
    filename = "record"
    record_path = root_path / "commits" / filename
    changed_path = root_path / "commits" / "changed"
    _write_exact(record_path)
    _write_exact(changed_path, b"abcd")
    changed_metadata = changed_path.stat()
    responses = iter((b"abc", b""))
    real_fstat_regular = _fstat_regular
    fstat_calls = 0

    def data_then_eof(file_fd: int, size: int) -> bytes:
        del file_fd, size
        return next(responses)

    def changed_after_read(
        file_fd: int,
        *,
        label: str,
        expected_uid: int,
        root_device: int,
    ) -> os.stat_result:
        nonlocal fstat_calls
        fstat_calls += 1
        if fstat_calls == 3:
            return changed_metadata
        return real_fstat_regular(
            file_fd,
            label=label,
            expected_uid=expected_uid,
            root_device=root_device,
        )

    monkeypatch.setattr(os, "read", data_then_eof)
    monkeypatch.setattr(checkpoint_store, "_fstat_regular", changed_after_read)
    with _locked_layout(root_path) as layout:
        with pytest.raises(CheckpointCorruptionError, match="changed during read"):
            checkpoint_store._read_regular(
                layout,
                layout.commits_fd,
                filename,
                label="test record",
                maximum_bytes=3,
                budget=checkpoint_store._WireBudget(3),
            )
    assert fstat_calls == 3


def test_path_descriptor_close_failure_still_closes_readable_descriptor(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root_path = _initialized_path(tmp_path)
    filename = "record"
    _write_exact(root_path / "commits" / filename)
    real_close_one = checkpoint_store._close_one
    closed_descriptors: list[int] = []

    def close_with_path_failure(
        file_fd: int,
        *,
        operation: str,
        suppress_errors: bool,
    ) -> None:
        real_close_one(
            file_fd,
            operation=operation,
            suppress_errors=suppress_errors,
        )
        closed_descriptors.append(file_fd)
        if operation.startswith("finishing test record"):
            raise CheckpointOperationError(
                "synthetic path descriptor close failure",
                error_number=errno.EIO,
            )

    monkeypatch.setattr(checkpoint_store, "_close_one", close_with_path_failure)
    with _locked_layout(root_path) as layout:
        with pytest.raises(CheckpointOperationError, match="synthetic path descriptor"):
            checkpoint_store._open_regular(
                layout,
                layout.commits_fd,
                filename,
                label="test record",
            )

        assert len(closed_descriptors) == 2
        for descriptor in closed_descriptors:
            with pytest.raises(OSError) as closed:
                os.fstat(descriptor)
            assert closed.value.errno == errno.EBADF


@pytest.mark.parametrize("failing_call", (3, 6))
def test_partial_locked_layout_open_closes_every_acquired_descriptor(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failing_call: int,
) -> None:
    root_path = _initialized_path(tmp_path)
    real_open_directory_at = _open_directory_at
    opened_descriptors: list[int] = []
    calls = 0

    def partially_failed_open(
        parent_fd: int,
        name: str,
        *,
        expected_uid: int,
        root_device: int,
    ) -> int:
        nonlocal calls
        calls += 1
        if calls == failing_call:
            raise CheckpointOperationError(
                "synthetic partial layout failure",
                error_number=errno.EIO,
            )
        descriptor = real_open_directory_at(
            parent_fd,
            name,
            expected_uid=expected_uid,
            root_device=root_device,
        )
        opened_descriptors.append(descriptor)
        return descriptor

    monkeypatch.setattr(checkpoint_store, "_open_directory_at", partially_failed_open)
    with PinnedCheckpointRoot(root_path) as root:
        with root.acquire_lock("shared", timeout_seconds=0.0) as lock:
            with pytest.raises(CheckpointOperationError, match="partial layout failure"):
                checkpoint_store._LockedLayout(lock)

            assert calls == failing_call
            assert len(opened_descriptors) == failing_call - 1
            for descriptor in opened_descriptors:
                with pytest.raises(OSError) as closed:
                    os.fstat(descriptor)
                assert closed.value.errno == errno.EBADF
