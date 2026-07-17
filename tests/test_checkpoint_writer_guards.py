from __future__ import annotations

import errno
import os
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Never, cast

import pytest
from helpers.checkpoint_fixture import initialize_store_root, make_candidate, make_expectations

import shardlift.checkpoint_writer as writer_module
from shardlift.checkpoint_authority import (
    MAX_AUTHORITY_GENERATIONS,
    CheckpointCandidate,
    CheckpointExpectations,
    EmptyAuthority,
    MissingCheckpoint,
    RecoveryResult,
    RollbackAnchors,
    SelectedAuthority,
    VerifiedCheckpointHead,
    finalize_recovery,
    select_authority,
)
from shardlift.checkpoint_faults import (
    CheckpointFaultEmitter,
    CheckpointFaultProtocolError,
)
from shardlift.checkpoint_fs import CheckpointLifecycleError, PinnedCheckpointRoot
from shardlift.checkpoint_schema import (
    MAX_SCHEMA_INTEGER,
    ObjectLocator,
    TensorObject,
    object_sha256,
)
from shardlift.checkpoint_store import (
    CheckpointScanLimits,
    _CheckpointInventory,
    _LockedLayout,
    _WireBudget,
)
from shardlift.checkpoint_writer import (
    CheckpointCapacityExceeded,
    CheckpointCommittedError,
    CheckpointLatestRepairError,
    CheckpointLatestRepairResult,
    CheckpointPublishResult,
    CheckpointWritePlan,
    CheckpointWriter,
    CheckpointWriteValidationError,
    ExpectedParent,
    LatestWritePhase,
    PointerReplacementStatus,
    PointerUpdateWarning,
)
from shardlift.ledger import LedgerCursor


def _case() -> tuple[CheckpointExpectations, CheckpointCandidate, CheckpointWritePlan]:
    expectations = make_expectations()
    candidate = make_candidate(
        expectations,
        generation=0,
        cursor=LedgerCursor(0, 0),
        target_world_size=4,
        parameter_value=0.1,
    )
    plan = CheckpointWritePlan(
        manifest=candidate.manifest,
        objects=candidate.objects,
    )
    return expectations, candidate, plan


def _verified_values() -> tuple[VerifiedCheckpointHead, MissingCheckpoint]:
    expectations = make_expectations()
    candidate = make_candidate(
        expectations,
        generation=0,
        cursor=LedgerCursor(0, 0),
        target_world_size=4,
        parameter_value=0.1,
    )
    selected = select_authority((candidate,), expectations, None)
    head = finalize_recovery(selected, None)
    empty = select_authority((), expectations, None)
    missing = finalize_recovery(empty, None)
    assert type(head) is VerifiedCheckpointHead
    assert type(missing) is MissingCheckpoint
    return head, missing


def test_exact_input_value_guards_reject_subclasses_and_inexact_objects() -> None:
    _expectations, candidate, _plan = _case()

    class ParentSubclass(ExpectedParent):
        pass

    class PlanSubclass(CheckpointWritePlan):
        pass

    with pytest.raises(CheckpointWriteValidationError, match="exact ExpectedParent"):
        ParentSubclass(commit_sha256=None, manifest_sha256=None)
    with pytest.raises(CheckpointWriteValidationError, match="exact CheckpointWritePlan"):
        PlanSubclass(manifest=candidate.manifest, objects=candidate.objects)
    with pytest.raises(CheckpointWriteValidationError, match="immutable tuple"):
        CheckpointWritePlan(
            manifest=candidate.manifest,
            objects=cast(tuple[TensorObject, ...], [*candidate.objects]),
        )
    with pytest.raises(CheckpointWriteValidationError, match="immutable tuple"):
        CheckpointWritePlan(
            manifest=candidate.manifest,
            objects=cast(tuple[TensorObject, ...], (object(),)),
        )


def test_pointer_warning_and_public_result_guards_are_exact() -> None:
    head, missing = _verified_values()
    valid_warning = PointerUpdateWarning(
        phase=LatestWritePhase.NOT_STARTED,
        error_type="CheckpointCapacityExceeded",
        error_number=None,
        replacement_status=PointerReplacementStatus.NOT_REPLACED,
    )

    class WarningSubclass(PointerUpdateWarning):
        pass

    class PublishResultSubclass(CheckpointPublishResult):
        pass

    class RepairResultSubclass(CheckpointLatestRepairResult):
        pass

    with pytest.raises(CheckpointWriteValidationError, match="invalid type"):
        WarningSubclass(
            phase=LatestWritePhase.NOT_STARTED,
            error_type="error",
            error_number=None,
            replacement_status=PointerReplacementStatus.NOT_REPLACED,
        )
    with pytest.raises(CheckpointWriteValidationError, match="phase"):
        PointerUpdateWarning(
            phase=cast(LatestWritePhase, "not_started"),
            error_type="error",
            error_number=None,
            replacement_status=PointerReplacementStatus.NOT_REPLACED,
        )
    with pytest.raises(CheckpointWriteValidationError, match="error type"):
        PointerUpdateWarning(
            phase=LatestWritePhase.NOT_STARTED,
            error_type="",
            error_number=None,
            replacement_status=PointerReplacementStatus.NOT_REPLACED,
        )
    with pytest.raises(CheckpointWriteValidationError, match="errno"):
        PointerUpdateWarning(
            phase=LatestWritePhase.NOT_STARTED,
            error_type="error",
            error_number=cast(int, True),
            replacement_status=PointerReplacementStatus.NOT_REPLACED,
        )
    with pytest.raises(CheckpointWriteValidationError, match="replacement"):
        PointerUpdateWarning(
            phase=LatestWritePhase.NOT_STARTED,
            error_type="error",
            error_number=None,
            replacement_status=cast(PointerReplacementStatus, "not_replaced"),
        )
    with pytest.raises(CheckpointWriteValidationError, match="invalid type"):
        PublishResultSubclass(
            head=head,
            pointer_warning=None,
            cleanup_warning=None,
        )
    with pytest.raises(CheckpointWriteValidationError, match="invalid type"):
        RepairResultSubclass(
            recovery=missing,
            changed=False,
            pointer_warning=None,
        )
    with pytest.raises(CheckpointWriteValidationError, match="factory-verified"):
        CheckpointLatestRepairResult(
            recovery=cast(RecoveryResult, object()),
            changed=False,
            pointer_warning=None,
        )
    with pytest.raises(CheckpointWriteValidationError, match="boolean"):
        CheckpointLatestRepairResult(
            recovery=missing,
            changed=cast(bool, 0),
            pointer_warning=None,
        )
    with pytest.raises(CheckpointWriteValidationError, match="pointer warning"):
        CheckpointLatestRepairResult(
            recovery=missing,
            changed=False,
            pointer_warning=cast(PointerUpdateWarning, object()),
        )
    assert valid_warning.error_type == "CheckpointCapacityExceeded"


def test_snapshot_and_nonce_guards_wrap_invalid_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    expectations, _candidate, plan = _case()
    with pytest.raises(CheckpointWriteValidationError, match="exact CheckpointWritePlan"):
        writer_module._snapshot_plan(
            cast(CheckpointWritePlan, object()),
            expectations,
        )
    with pytest.raises(CheckpointWriteValidationError, match="exact ExpectedParent"):
        writer_module._snapshot_expected_parent(cast(ExpectedParent, object()))
    with pytest.raises(CheckpointWriteValidationError, match="nonce"):
        writer_module._validated_nonce("A" * 32)

    def invalid_encode(_value: object) -> Never:
        raise ValueError("injected canonical failure")

    monkeypatch.setattr(writer_module, "encode_object_frame", invalid_encode)
    with pytest.raises(CheckpointWriteValidationError, match="canonical snapshot"):
        writer_module._snapshot_plan(plan, expectations)


def test_latest_nonce_collision_retry_is_bounded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = 0

    def collide(*args: object, **kwargs: object) -> Never:
        nonlocal calls
        del args, kwargs
        calls += 1
        raise FileExistsError

    layout = cast(
        _LockedLayout,
        SimpleNamespace(refs_fd=7, expected_uid=os.geteuid(), root_device=1),
    )
    monkeypatch.setattr(writer_module, "create_regular_file", collide)
    with pytest.raises(CheckpointCapacityExceeded, match="LATEST temp"):
        writer_module._create_unique_latest_temp(layout)
    assert calls == writer_module.MAX_NONCE_ATTEMPTS


def test_parent_and_preparation_defensive_guards() -> None:
    expectations, candidate, plan = _case()
    selected = select_authority((candidate,), expectations, None)
    empty = select_authority((), expectations, None)
    assert type(selected) is SelectedAuthority
    assert type(empty) is EmptyAuthority

    with pytest.raises(writer_module.CheckpointFenceMismatch, match="genesis"):
        writer_module._selected_parent(
            empty,
            ExpectedParent(commit_sha256="0" * 64, manifest_sha256="1" * 64),
        )
    with pytest.raises(CheckpointWriteValidationError, match="invalid authority"):
        writer_module._selected_parent(
            cast(EmptyAuthority | SelectedAuthority, object()),
            ExpectedParent(commit_sha256=None, manifest_sha256=None),
        )

    object.__setattr__(
        selected,
        "chain",
        selected.chain * MAX_AUTHORITY_GENERATIONS,
    )
    with pytest.raises(CheckpointCapacityExceeded, match="65,536"):
        writer_module._selected_parent(
            selected,
            ExpectedParent(
                commit_sha256=candidate.commit.parent_commit_sha256,
                manifest_sha256=candidate.commit.parent_manifest_sha256,
            ),
        )

    selected = select_authority((candidate,), expectations, None)
    assert type(selected) is SelectedAuthority
    object.__setattr__(selected.head, "generation", MAX_SCHEMA_INTEGER)
    with pytest.raises(CheckpointCapacityExceeded, match="cannot advance"):
        writer_module._selected_parent(
            selected,
            ExpectedParent(
                commit_sha256=selected.head.commit_sha256,
                manifest_sha256=selected.head.verified_manifest.manifest_sha256,
            ),
        )

    snapshot = writer_module._snapshot_plan(plan, expectations)
    with pytest.raises(CheckpointWriteValidationError, match="parent manifest"):
        writer_module._prepare_publication(
            snapshot,
            generation=0,
            parent_commit_sha256=None,
            parent_manifest_sha256="f" * 64,
            expectations=expectations,
        )


def test_capacity_reservation_checks_aggregate_and_fanout_limits() -> None:
    expectations, _candidate, plan = _case()
    snapshot = writer_module._snapshot_plan(plan, expectations)
    prepared = writer_module._prepare_publication(
        snapshot,
        generation=0,
        parent_commit_sha256=None,
        parent_manifest_sha256=None,
        expectations=expectations,
    )
    budget = _WireBudget(512 * 1024 * 1024)
    full_commits = _CheckpointInventory(
        commit_entries=1,
        manifest_entries=0,
        manifest_names=(),
        object_fanout_entries=0,
        object_entries=0,
        object_entries_by_fanout=(),
        object_names_by_fanout=(),
        staging_entries=0,
        staged_entries=0,
    )
    with pytest.raises(CheckpointCapacityExceeded, match="commit entry"):
        writer_module._reserve_capacity(
            full_commits,
            CheckpointScanLimits(max_commit_entries=1),
            budget,
            prepared,
            None,
        )

    foreign_fanout = _CheckpointInventory(
        commit_entries=0,
        manifest_entries=0,
        manifest_names=(),
        object_fanout_entries=1,
        object_entries=0,
        object_entries_by_fanout=(("zz", 0),),
        object_names_by_fanout=(("zz", ()),),
        staging_entries=0,
        staged_entries=0,
    )
    with pytest.raises(CheckpointCapacityExceeded, match="fanout recovery"):
        writer_module._reserve_capacity(
            foreign_fanout,
            CheckpointScanLimits(max_object_fanout_entries=1),
            _WireBudget(512 * 1024 * 1024),
            prepared,
            None,
        )


def test_capacity_reservation_counts_content_addressed_orphans_as_reuse() -> None:
    expectations, _candidate, plan = _case()
    snapshot = writer_module._snapshot_plan(plan, expectations)
    prepared = writer_module._prepare_publication(
        snapshot,
        generation=0,
        parent_commit_sha256=None,
        parent_manifest_sha256=None,
        expectations=expectations,
    )
    names: dict[str, set[str]] = {}
    for encoded in prepared.object_bytes:
        locator = ObjectLocator(object_sha256=object_sha256(encoded))
        names.setdefault(locator.fanout, set()).add(locator.object_name)
    frozen_names = tuple(
        (fanout, tuple(sorted(fanout_names))) for fanout, fanout_names in sorted(names.items())
    )
    counts = tuple((fanout, len(fanout_names)) for fanout, fanout_names in frozen_names)
    object_count = sum(count for _fanout, count in counts)
    inventory = _CheckpointInventory(
        commit_entries=0,
        manifest_entries=1,
        manifest_names=(prepared.manifest_locator.filename,),
        object_fanout_entries=len(frozen_names),
        object_entries=object_count,
        object_entries_by_fanout=counts,
        object_names_by_fanout=frozen_names,
        staging_entries=0,
        staged_entries=0,
    )
    limits = CheckpointScanLimits(
        max_commit_entries=1,
        max_manifest_entries=1,
        max_object_fanout_entries=len(frozen_names),
        max_object_entries_per_fanout=max(count for _fanout, count in counts),
        max_total_object_entries=object_count,
        max_staging_entries=1,
        max_staged_entries_per_transaction=1,
        max_total_staged_entries=1,
    )

    writer_module._reserve_capacity(
        inventory,
        limits,
        _WireBudget(512 * 1024 * 1024),
        prepared,
        None,
    )


@pytest.mark.parametrize("error", [OSError(errno.EIO, "io"), KeyboardInterrupt()])
def test_cleanup_does_not_mask_cancellation_but_reports_ordinary_errors(
    monkeypatch: pytest.MonkeyPatch,
    error: BaseException,
) -> None:
    layout = cast(
        _LockedLayout,
        SimpleNamespace(staging_fd=8, expected_uid=os.geteuid(), root_device=1),
    )

    def fail_unlink(*args: object, **kwargs: object) -> Never:
        del args, kwargs
        raise error

    monkeypatch.setattr(writer_module, "unlink_regular", fail_unlink)
    if isinstance(error, KeyboardInterrupt):
        with pytest.raises(KeyboardInterrupt):
            writer_module._cleanup_staging(layout, "owned", 9, {"object-a.tmp"})
    else:
        warning = writer_module._cleanup_staging(
            layout,
            "owned",
            9,
            {"object-a.tmp"},
        )
        assert warning == "OSError: [Errno 5] io"


@pytest.mark.parametrize(
    "error",
    [CheckpointFaultProtocolError("fault"), KeyboardInterrupt(), OSError(errno.EIO, "io")],
)
def test_latest_attempt_closes_temp_for_fault_cancellation_and_io_error(
    monkeypatch: pytest.MonkeyPatch,
    error: BaseException,
) -> None:
    layout = cast(
        _LockedLayout,
        SimpleNamespace(refs_fd=8, expected_uid=os.geteuid(), root_device=1),
    )
    closed: list[int] = []

    monkeypatch.setattr(
        writer_module,
        "_create_unique_latest_temp",
        lambda _layout: (".LATEST-test.tmp", 41),
    )

    def fail_write(*args: object, **kwargs: object) -> Never:
        del args, kwargs
        raise error

    monkeypatch.setattr(writer_module, "write_all", fail_write)
    monkeypatch.setattr(
        writer_module,
        "close_descriptor",
        lambda file_fd, **_kwargs: closed.append(file_fd),
    )

    def fail_unlink(*args: object, **kwargs: object) -> Never:
        del args, kwargs
        raise RuntimeError("injected cleanup error")

    monkeypatch.setattr(writer_module, "unlink_regular", fail_unlink)

    def call() -> PointerUpdateWarning | None:
        return writer_module._attempt_latest(
            layout,
            b"latest-bytes",
            0,
            CheckpointFaultEmitter(None),
            ref_entries=0,
            limits=CheckpointScanLimits(),
            content_capacity_reserved=True,
        )

    if isinstance(error, (CheckpointFaultProtocolError, KeyboardInterrupt)):
        with pytest.raises(type(error)):
            call()
    else:
        warning = call()
        assert warning is not None
        assert warning.error_number == errno.EIO
    assert closed == [41]


def test_latest_attempt_does_not_reclose_descriptor_after_close_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    layout = cast(
        _LockedLayout,
        SimpleNamespace(refs_fd=8, expected_uid=os.geteuid(), root_device=1),
    )
    closed: list[int] = []

    monkeypatch.setattr(
        writer_module,
        "_create_unique_latest_temp",
        lambda _layout: (".LATEST-test.tmp", 41),
    )
    monkeypatch.setattr(writer_module, "write_all", lambda *args, **kwargs: None)
    monkeypatch.setattr(writer_module, "fsync_descriptor", lambda *args, **kwargs: None)
    monkeypatch.setattr(writer_module, "unlink_regular", lambda *args, **kwargs: None)

    def fail_first_close(file_fd: int, **_kwargs: object) -> None:
        closed.append(file_fd)
        if len(closed) == 1:
            raise OSError(errno.EIO, "injected close failure")

    monkeypatch.setattr(writer_module, "close_descriptor", fail_first_close)

    warning = writer_module._attempt_latest(
        layout,
        b"latest-bytes",
        0,
        CheckpointFaultEmitter(None),
        ref_entries=0,
        limits=CheckpointScanLimits(),
        content_capacity_reserved=True,
    )

    assert warning == PointerUpdateWarning(
        phase=LatestWritePhase.FILE_FSYNCED,
        error_type="OSError",
        error_number=errno.EIO,
        replacement_status=PointerReplacementStatus.NOT_REPLACED,
    )
    assert closed == [41]


def test_recover_installed_head_rejects_missing_checkpoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _head, missing = _verified_values()
    monkeypatch.setattr(writer_module, "_recover_installed", lambda *args: missing)
    with pytest.raises(CheckpointWriteValidationError, match="verified checkpoint head"):
        writer_module._recover_installed_head(
            cast(_LockedLayout, object()),
            make_expectations(),
            None,
            CheckpointScanLimits(),
        )


@pytest.mark.parametrize("recovered_kind", ["missing", "not-current"])
def test_repair_latest_rejects_impossible_postwrite_evidence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    recovered_kind: str,
) -> None:
    root = tmp_path / "checkpoint"
    initialize_store_root(root)
    expectations = make_expectations()
    candidate = make_candidate(
        expectations,
        generation=0,
        cursor=LedgerCursor(0, 0),
        target_world_size=4,
        parameter_value=0.1,
    )
    from helpers.checkpoint_fixture import install_candidate

    install_candidate(root, candidate)
    head, missing = _verified_values()
    monkeypatch.setattr(writer_module, "_attempt_latest", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        writer_module,
        "_recover_installed",
        lambda *args, **kwargs: missing if recovered_kind == "missing" else head,
    )

    with CheckpointWriter.open(root) as checkpoint_writer:
        with pytest.raises(CheckpointLatestRepairError):
            checkpoint_writer.repair_latest(
                expectations,
                limits=CheckpointScanLimits(),
            )


def test_publish_rejects_nonselected_extended_authority_before_mutation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "checkpoint"
    initialize_store_root(root)
    expectations = make_expectations()
    candidate = make_candidate(
        expectations,
        generation=0,
        cursor=LedgerCursor(0, 0),
        target_world_size=4,
        parameter_value=0.1,
    )
    real_select = select_authority
    calls = 0

    def select_once(
        candidates: Sequence[CheckpointCandidate],
        selected_expectations: CheckpointExpectations,
        anchors: RollbackAnchors | None,
    ) -> EmptyAuthority | SelectedAuthority:
        nonlocal calls
        calls += 1
        if calls == 2:
            return real_select((), expectations, None)
        return real_select(candidates, selected_expectations, anchors)

    monkeypatch.setattr(writer_module, "select_authority", select_once)
    with CheckpointWriter.open(root) as checkpoint_writer:
        with pytest.raises(CheckpointWriteValidationError, match="selected authority"):
            checkpoint_writer.publish(
                CheckpointWritePlan(
                    manifest=candidate.manifest,
                    objects=candidate.objects,
                ),
                expectations,
                expected_parent=ExpectedParent(
                    commit_sha256=None,
                    manifest_sha256=None,
                ),
                limits=CheckpointScanLimits(),
            )
    assert not tuple((root / "staging").iterdir())


def test_writer_open_fork_reduce_and_exception_exit_guards(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "checkpoint"
    initialize_store_root(root)

    class WriterSubclass(CheckpointWriter):
        pass

    with pytest.raises(CheckpointLifecycleError, match="subclasses"):
        WriterSubclass.open(root)

    checkpoint_writer = CheckpointWriter.open(root)
    with pytest.raises(TypeError, match="serialized"):
        checkpoint_writer.__reduce_ex__(4)
    object.__setattr__(checkpoint_writer, "_pid", os.getpid() + 1)
    with pytest.raises(CheckpointLifecycleError, match="after fork"):
        checkpoint_writer.__enter__()
    object.__setattr__(checkpoint_writer, "_pid", os.getpid())

    real_close = type(checkpoint_writer._root).close

    def close_then_fail(value: PinnedCheckpointRoot) -> Never:
        real_close(value)
        raise OSError(errno.EIO, "injected close failure")

    monkeypatch.setattr(type(checkpoint_writer._root), "close", close_then_fail)
    with pytest.raises(RuntimeError, match="body"):
        with checkpoint_writer:
            raise RuntimeError("body")
    assert checkpoint_writer.closed is True
    checkpoint_writer.__exit__(RuntimeError, RuntimeError("again"), None)


def test_committed_error_is_not_double_wrapped(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "checkpoint"
    initialize_store_root(root)
    expectations = make_expectations()
    candidate = make_candidate(
        expectations,
        generation=0,
        cursor=LedgerCursor(0, 0),
        target_world_size=4,
        parameter_value=0.1,
    )
    expected = CheckpointCommittedError(
        generation=0,
        commit_sha256="0" * 64,
        manifest_sha256="1" * 64,
        error_number=None,
    )

    def fail_head(*args: object, **kwargs: object) -> Never:
        del args, kwargs
        raise expected

    monkeypatch.setattr(writer_module, "_recover_installed_head", fail_head)
    with CheckpointWriter.open(root) as checkpoint_writer:
        with pytest.raises(CheckpointCommittedError) as captured:
            checkpoint_writer.publish(
                CheckpointWritePlan(
                    manifest=candidate.manifest,
                    objects=candidate.objects,
                ),
                expectations,
                expected_parent=ExpectedParent(
                    commit_sha256=None,
                    manifest_sha256=None,
                ),
                limits=CheckpointScanLimits(),
            )
    assert captured.value is expected
