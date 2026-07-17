from __future__ import annotations

import os
from copy import copy, deepcopy
from pathlib import Path
from typing import cast

import pytest
from helpers.checkpoint_fixture import initialize_store_root, make_expectations

import shardlift.checkpoint_store as checkpoint_store
from shardlift.checkpoint_fs import (
    CheckpointLifecycleError,
    CheckpointLock,
    PinnedCheckpointRoot,
    _close_fds,
    _open_directory_at,
)
from shardlift.checkpoint_store import (
    CheckpointScanLimitError,
    CheckpointScanLimits,
    CheckpointStore,
)


class _StoreSubclass(CheckpointStore):
    pass


class _RootSubclass(PinnedCheckpointRoot):
    pass


class _LimitsSubclass(CheckpointScanLimits):
    pass


class _PrimaryOpenFailure(RuntimeError):
    pass


class _FatalCleanup(BaseException):
    pass


def _initialized_path(tmp_path: Path) -> Path:
    root_path = tmp_path / "checkpoint"
    initialize_store_root(root_path)
    return root_path


def test_store_constructor_requires_the_exact_factory_token_and_root(
    tmp_path: Path,
) -> None:
    root_path = _initialized_path(tmp_path)

    with PinnedCheckpointRoot(root_path) as root:
        with pytest.raises(
            CheckpointLifecycleError,
            match=r"created by CheckpointStore\.open",
        ):
            CheckpointStore(root)
        with pytest.raises(
            CheckpointLifecycleError,
            match=r"created by CheckpointStore\.open",
        ):
            CheckpointStore(root, _factory_token=object())

    with pytest.raises(CheckpointLifecycleError, match="root must be exact"):
        CheckpointStore(
            cast(PinnedCheckpointRoot, object()),
            _factory_token=checkpoint_store._STORE_CONSTRUCTION_TOKEN,
        )

    with _RootSubclass(root_path) as subclass_root:
        with pytest.raises(CheckpointLifecycleError, match="root must be exact"):
            CheckpointStore(
                subclass_root,
                _factory_token=checkpoint_store._STORE_CONSTRUCTION_TOKEN,
            )

    owned_root = PinnedCheckpointRoot(root_path)
    store = CheckpointStore(
        owned_root,
        _factory_token=checkpoint_store._STORE_CONSTRUCTION_TOKEN,
    )
    assert store.closed is False
    store.close()
    assert owned_root.closed is True


def test_store_open_rejects_subclasses_before_opening_a_root(tmp_path: Path) -> None:
    root_path = _initialized_path(tmp_path)

    with pytest.raises(CheckpointLifecycleError, match="does not permit subclasses"):
        _StoreSubclass.open(root_path)


def test_locked_layout_requires_an_exact_checkpoint_lock() -> None:
    with pytest.raises(CheckpointLifecycleError, match="exact CheckpointLock"):
        checkpoint_store._LockedLayout(cast(CheckpointLock, object()))


def test_store_closed_root_and_postfork_guards_are_terminal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root_path = _initialized_path(tmp_path)
    expectations = make_expectations()

    closed_store = CheckpointStore.open(root_path)
    closed_store.close()
    closed_store.close()
    assert closed_store.closed is True
    with pytest.raises(CheckpointLifecycleError, match="checkpoint store is closed"):
        closed_store.__enter__()
    with pytest.raises(CheckpointLifecycleError, match="checkpoint store is closed"):
        closed_store.recover(expectations, limits=CheckpointScanLimits())

    invalid_root_store = CheckpointStore.open(root_path)
    invalid_root_store._root.close()
    with pytest.raises(CheckpointLifecycleError, match="checkpoint root capability is closed"):
        invalid_root_store.__enter__()
    invalid_root_store.close()

    inherited_store = CheckpointStore.open(root_path)
    original_pid = os.getpid()
    with monkeypatch.context() as patch:
        patch.setattr(os, "getpid", lambda: original_pid + 1)
        with pytest.raises(CheckpointLifecycleError, match="cannot be reused after fork"):
            inherited_store.__enter__()
    inherited_store.close()


def test_locked_layout_closed_invalid_mode_and_postfork_guards(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root_path = _initialized_path(tmp_path)
    with PinnedCheckpointRoot(root_path) as root:
        with root.acquire_lock("shared", timeout_seconds=0.0) as lock:
            layout = checkpoint_store._LockedLayout(lock)
            assert layout.__enter__() is layout
            assert layout.expected_uid == os.geteuid()
            assert layout.root_device == root.device

            object.__setattr__(lock, "_mode", "invalid")
            with pytest.raises(CheckpointLifecycleError, match="invalid lock mode"):
                layout.__enter__()
            object.__setattr__(lock, "_mode", "shared")

            original_pid = os.getpid()
            with monkeypatch.context() as patch:
                patch.setattr(os, "getpid", lambda: original_pid + 1)
                with pytest.raises(CheckpointLifecycleError, match="cannot be reused after fork"):
                    layout.__enter__()

            layout.close()
            layout.close()
            with pytest.raises(CheckpointLifecycleError, match="layout is closed"):
                _ = layout.expected_uid
            with pytest.raises(CheckpointLifecycleError, match="layout is closed"):
                _ = layout.root_device
            with pytest.raises(CheckpointLifecycleError, match="layout is closed"):
                layout.__enter__()


def test_store_copy_and_serialization_protocols_are_rejected(tmp_path: Path) -> None:
    store = CheckpointStore.open(_initialized_path(tmp_path))
    try:
        assert store.__enter__() is store
        with pytest.raises(TypeError, match="cannot be copied"):
            copy(store)
        with pytest.raises(TypeError, match="deep-copied"):
            deepcopy(store)
        with pytest.raises(TypeError, match="cannot be serialized"):
            store.__reduce__()
        with pytest.raises(TypeError, match="cannot be serialized"):
            store.__reduce_ex__(5)
    finally:
        store.close()


def test_locked_layout_copy_and_serialization_protocols_are_rejected(
    tmp_path: Path,
) -> None:
    root_path = _initialized_path(tmp_path)
    with PinnedCheckpointRoot(root_path) as root:
        with root.acquire_lock("shared", timeout_seconds=0.0) as lock:
            layout = checkpoint_store._LockedLayout(lock)
            try:
                with pytest.raises(TypeError, match="cannot be copied"):
                    copy(layout)
                with pytest.raises(TypeError, match="deep-copied"):
                    deepcopy(layout)
                with pytest.raises(TypeError, match="cannot be serialized"):
                    layout.__reduce__()
                with pytest.raises(TypeError, match="cannot be serialized"):
                    layout.__reduce_ex__(5)
            finally:
                layout.close()


def test_store_exit_uses_propagating_normal_close_and_suppressed_exception_close(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root_path = _initialized_path(tmp_path)

    normal_store = CheckpointStore.open(root_path)
    normal_root = normal_store._root
    normal_store.__exit__(None, None, None)
    assert normal_store.closed is True
    assert normal_root.closed is True

    exceptional_store = CheckpointStore.open(root_path)
    exceptional_root = exceptional_store._root
    real_close = PinnedCheckpointRoot.close

    def fail_close(_root: PinnedCheckpointRoot) -> None:
        raise _FatalCleanup("secondary close failure")

    try:
        with monkeypatch.context() as patch:
            patch.setattr(PinnedCheckpointRoot, "close", fail_close)
            exceptional_store.__exit__(
                RuntimeError,
                RuntimeError("body failure"),
                None,
            )
        assert exceptional_store.closed is True
    finally:
        real_close(exceptional_root)

    already_closed = CheckpointStore.open(root_path)
    already_closed.close()
    already_closed.__exit__(RuntimeError, RuntimeError("body failure"), None)


def test_locked_layout_exit_selects_normal_and_exception_cleanup_modes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root_path = _initialized_path(tmp_path)
    real_close_fds = _close_fds
    calls: list[tuple[str, bool]] = []

    def recording_close_fds(
        file_descriptors: tuple[int, ...],
        *,
        operation: str,
        suppress_errors: bool,
    ) -> None:
        calls.append((operation, suppress_errors))
        real_close_fds(
            file_descriptors,
            operation=operation,
            suppress_errors=suppress_errors,
        )

    with monkeypatch.context() as patch:
        patch.setattr(checkpoint_store, "_close_fds", recording_close_fds)
        with PinnedCheckpointRoot(root_path) as root:
            with root.acquire_lock("shared", timeout_seconds=0.0) as lock:
                normal_layout = checkpoint_store._LockedLayout(lock)
                normal_layout.__exit__(None, None, None)
                assert normal_layout._closed is True
                normal_layout.__exit__(RuntimeError, RuntimeError("late failure"), None)

            with root.acquire_lock("shared", timeout_seconds=0.0) as lock:
                exceptional_layout = checkpoint_store._LockedLayout(lock)
                exceptional_layout.__exit__(
                    RuntimeError,
                    RuntimeError("body failure"),
                    None,
                )
                assert exceptional_layout._closed is True

    assert ("closing locked checkpoint layout", False) in calls
    assert ("closing locked checkpoint layout after an exception", True) in calls


def test_store_and_locked_layout_destructors_suppress_base_exceptions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root_path = _initialized_path(tmp_path)
    real_root_close = PinnedCheckpointRoot.close

    store = CheckpointStore.open(root_path)
    owned_root = store._root

    def fail_root_close(_root: PinnedCheckpointRoot) -> None:
        raise _FatalCleanup("root finalizer failure")

    try:
        with monkeypatch.context() as patch:
            patch.setattr(PinnedCheckpointRoot, "close", fail_root_close)
            store.__del__()
        assert store.closed is True
    finally:
        real_root_close(owned_root)

    real_close_fds = _close_fds
    with PinnedCheckpointRoot(root_path) as root:
        with root.acquire_lock("shared", timeout_seconds=0.0) as lock:
            layout = checkpoint_store._LockedLayout(lock)
            layout_fds = (
                layout.objects_sha256_fd,
                layout.refs_fd,
                layout.staging_fd,
                layout.commits_fd,
                layout.manifests_fd,
                layout._objects_fd,
            )

            def fail_layout_close(
                _file_descriptors: tuple[int, ...],
                *,
                operation: str,
                suppress_errors: bool,
            ) -> None:
                del operation, suppress_errors
                raise _FatalCleanup("layout finalizer failure")

            try:
                with monkeypatch.context() as patch:
                    patch.setattr(checkpoint_store, "_close_fds", fail_layout_close)
                    layout.__del__()
                assert layout._closed is True
            finally:
                real_close_fds(
                    layout_fds,
                    operation="cleaning up lifecycle destructor test",
                    suppress_errors=True,
                )

    object.__new__(CheckpointStore).__del__()
    object.__new__(checkpoint_store._LockedLayout).__del__()


def test_store_open_cleanup_preserves_the_primary_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root_path = _initialized_path(tmp_path)
    real_close = PinnedCheckpointRoot.close

    def fail_validation(_root: PinnedCheckpointRoot) -> None:
        raise _PrimaryOpenFailure("primary validation failure")

    def close_then_fail(root: PinnedCheckpointRoot) -> None:
        real_close(root)
        raise _FatalCleanup("secondary cleanup failure")

    with monkeypatch.context() as patch:
        patch.setattr(PinnedCheckpointRoot, "validate_initialized", fail_validation)
        patch.setattr(PinnedCheckpointRoot, "close", close_then_fail)
        with pytest.raises(_PrimaryOpenFailure, match="primary validation failure") as captured:
            CheckpointStore.open(root_path)

    assert type(captured.value) is _PrimaryOpenFailure


def test_locked_layout_open_cleanup_closes_partial_state_and_preserves_primary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root_path = _initialized_path(tmp_path)
    real_open_directory_at = _open_directory_at
    opened_fds: list[int] = []

    def fail_during_layout_open(
        parent_fd: int,
        name: str,
        *,
        expected_uid: int,
        root_device: int,
    ) -> int:
        if name == "commits":
            raise _PrimaryOpenFailure("primary layout open failure")
        opened_fd = real_open_directory_at(
            parent_fd,
            name,
            expected_uid=expected_uid,
            root_device=root_device,
        )
        opened_fds.append(opened_fd)
        return opened_fd

    with PinnedCheckpointRoot(root_path) as root:
        with root.acquire_lock("shared", timeout_seconds=0.0) as lock:
            with monkeypatch.context() as patch:
                patch.setattr(
                    checkpoint_store,
                    "_open_directory_at",
                    fail_during_layout_open,
                )
                with pytest.raises(
                    _PrimaryOpenFailure,
                    match="primary layout open failure",
                ) as captured:
                    checkpoint_store._LockedLayout(lock)

    assert type(captured.value) is _PrimaryOpenFailure
    assert opened_fds
    for opened_fd in opened_fds:
        with pytest.raises(OSError):
            os.fstat(opened_fd)


def test_snapshot_limits_requires_exact_validated_values_and_returns_a_copy() -> None:
    limits = CheckpointScanLimits(max_commit_entries=7, max_ref_entries=11)

    snapshot = checkpoint_store._snapshot_limits(limits)

    assert type(snapshot) is CheckpointScanLimits
    assert snapshot == limits
    assert snapshot is not limits

    subclass_limits = object.__new__(_LimitsSubclass)
    with pytest.raises(CheckpointScanLimitError, match="exact CheckpointScanLimits"):
        checkpoint_store._snapshot_limits(subclass_limits)
    with pytest.raises(CheckpointScanLimitError, match="exact CheckpointScanLimits"):
        _LimitsSubclass()

    tampered = CheckpointScanLimits()
    object.__setattr__(tampered, "max_commit_entries", True)
    with pytest.raises(CheckpointScanLimitError, match="plain integer"):
        checkpoint_store._snapshot_limits(tampered)

    missing_fields = object.__new__(CheckpointScanLimits)
    with pytest.raises(CheckpointScanLimitError, match="limits fields are missing"):
        checkpoint_store._snapshot_limits(missing_fields)
