from __future__ import annotations

import errno
import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Never, cast

import pytest
from helpers.checkpoint_fixture import (
    initialize_store_root,
    make_candidate,
    make_expectations,
    make_latest,
)

import shardlift.checkpoint_writer as writer_module
from shardlift.checkpoint_authority import (
    CheckpointCandidate,
    CheckpointExpectations,
    PointerStatus,
    SelectedAuthority,
    VerifiedCheckpointHead,
    finalize_recovery,
    select_authority,
)
from shardlift.checkpoint_fs import CheckpointOperationError
from shardlift.checkpoint_schema import (
    ObjectLocator,
    commit_sha256,
    encode_object_frame,
    manifest_sha256,
    object_sha256,
)
from shardlift.checkpoint_store import CheckpointScanLimits, _LockedLayout
from shardlift.checkpoint_write_io import (
    close_descriptor as real_close_descriptor,
)
from shardlift.checkpoint_write_io import (
    fsync_descriptor as real_fsync_descriptor,
)
from shardlift.checkpoint_write_io import (
    install_immutable as real_install_immutable,
)
from shardlift.checkpoint_write_io import (
    replace_relative as real_replace_relative,
)
from shardlift.checkpoint_write_io import (
    write_all as real_write_all,
)
from shardlift.checkpoint_writer import (
    CheckpointCapacityExceeded,
    CheckpointCommittedError,
    CheckpointPublicationError,
    CheckpointPublishResult,
    CheckpointWritePlan,
    CheckpointWriter,
    CheckpointWriteValidationError,
    CommitOutcomeUncertain,
    ExpectedParent,
    LatestWritePhase,
    PointerReplacementStatus,
    PointerUpdateWarning,
    PublicationPhase,
)
from shardlift.ledger import LedgerCursor


@dataclass(frozen=True, slots=True)
class _PublicationCase:
    root: Path
    expectations: CheckpointExpectations
    candidate: CheckpointCandidate

    @property
    def plan(self) -> CheckpointWritePlan:
        return CheckpointWritePlan(
            manifest=self.candidate.manifest,
            objects=self.candidate.objects,
        )


@pytest.fixture
def publication_case(tmp_path: Path) -> _PublicationCase:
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
    return _PublicationCase(root=root, expectations=expectations, candidate=candidate)


def _publish(case: _PublicationCase) -> CheckpointPublishResult:
    with CheckpointWriter.open(case.root) as checkpoint_writer:
        return checkpoint_writer.publish(
            case.plan,
            case.expectations,
            expected_parent=ExpectedParent(
                commit_sha256=None,
                manifest_sha256=None,
            ),
            limits=CheckpointScanLimits(),
        )


def _verified_head(case: _PublicationCase, *, current: bool) -> VerifiedCheckpointHead:
    authority = select_authority(
        (case.candidate,),
        case.expectations,
        None,
    )
    assert type(authority) is SelectedAuthority
    result = finalize_recovery(
        authority,
        make_latest(case.candidate) if current else None,
    )
    assert type(result) is VerifiedCheckpointHead
    return result


def _skip_object(*args: object, **kwargs: object) -> str:
    del args, kwargs
    return "skipped-object"


def _skip_manifest(*args: object, **kwargs: object) -> str:
    del args, kwargs
    return "skipped-manifest"


def _skip_commit(*args: object, **kwargs: object) -> str:
    del args, kwargs
    return "skipped-commit"


def _skip_install(*args: object, **kwargs: object) -> str:
    del args, kwargs
    return "installed"


def _no_pointer(*args: object, **kwargs: object) -> None:
    del args, kwargs


def _skip_objects_and_manifest(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(writer_module, "_write_object", _skip_object)
    monkeypatch.setattr(writer_module, "_write_manifest", _skip_manifest)


def _stub_late_publication(monkeypatch: pytest.MonkeyPatch) -> None:
    _skip_objects_and_manifest(monkeypatch)
    monkeypatch.setattr(writer_module, "_write_commit_file", _skip_commit)
    monkeypatch.setattr(writer_module, "install_immutable", _skip_install)


def test_staging_parent_fsync_failure_cleans_owned_transaction_and_descriptor(
    publication_case: _PublicationCase,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    closed_descriptors: list[int] = []

    def fail_staging_fsync(file_fd: int, *, label: str) -> None:
        if label == "staging":
            raise CheckpointOperationError(
                "injected staging parent fsync failure",
                error_number=errno.EIO,
            )
        real_fsync_descriptor(file_fd, label=label)

    def record_close(
        file_fd: int,
        *,
        operation: str,
        suppress_errors: bool = False,
    ) -> None:
        closed_descriptors.append(file_fd)
        real_close_descriptor(
            file_fd,
            operation=operation,
            suppress_errors=suppress_errors,
        )

    monkeypatch.setattr(writer_module, "fsync_descriptor", fail_staging_fsync)
    monkeypatch.setattr(writer_module, "close_descriptor", record_close)

    with pytest.raises(CheckpointPublicationError) as captured:
        _publish(publication_case)

    assert captured.value.phase is PublicationPhase.FENCE_VERIFIED
    assert captured.value.error_number == errno.EIO
    assert captured.value.cleanup_warning == (
        "CheckpointOperationError: injected staging parent fsync failure"
    )
    assert len(closed_descriptors) == 1
    with pytest.raises(OSError) as closed:
        os.fstat(closed_descriptors[0])
    assert closed.value.errno == errno.EBADF
    assert not tuple((publication_case.root / "staging").iterdir())


def test_staging_nonce_exhaustion_is_definitive_and_bounded(
    publication_case: _PublicationCase,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    nonce = "a" * 32
    collision = (
        publication_case.root
        / "staging"
        / f"{publication_case.expectations.run_id}-{0:020d}-{nonce}"
    )
    collision.mkdir(mode=0o700)
    collision.chmod(0o700)
    calls = 0

    def repeated_nonce() -> str:
        nonlocal calls
        calls += 1
        return nonce

    monkeypatch.setattr(writer_module, "_nonce", repeated_nonce)
    with pytest.raises(CheckpointPublicationError) as captured:
        _publish(publication_case)

    assert captured.value.phase is PublicationPhase.FENCE_VERIFIED
    assert isinstance(captured.value.__cause__, CheckpointCapacityExceeded)
    assert calls == writer_module.MAX_NONCE_ATTEMPTS
    assert collision.is_dir()


@pytest.mark.parametrize(
    ("target", "phase"),
    (
        ("object", PublicationPhase.STAGING_READY),
        ("manifest", PublicationPhase.OBJECTS_INSTALLED),
        ("commit", PublicationPhase.MANIFEST_INSTALLED),
    ),
)
def test_record_write_failure_is_definitive_at_each_precommit_layer(
    publication_case: _PublicationCase,
    monkeypatch: pytest.MonkeyPatch,
    target: str,
    phase: PublicationPhase,
) -> None:
    if target in ("manifest", "commit"):
        monkeypatch.setattr(writer_module, "_write_object", _skip_object)
    if target == "commit":
        monkeypatch.setattr(writer_module, "_write_manifest", _skip_manifest)

    def fail_selected_write(
        file_fd: int,
        data: bytes,
        *,
        label: str,
        after_strict_prefix: Callable[[], None] | None = None,
    ) -> None:
        if label.startswith(f"staged {target}"):
            raise CheckpointOperationError(
                f"injected {target} write failure",
                error_number=errno.EIO,
            )
        real_write_all(
            file_fd,
            data,
            label=label,
            after_strict_prefix=after_strict_prefix,
        )

    monkeypatch.setattr(writer_module, "write_all", fail_selected_write)
    with pytest.raises(CheckpointPublicationError) as captured:
        _publish(publication_case)

    assert captured.value.phase is phase
    assert captured.value.error_number == errno.EIO
    assert captured.value.head_unchanged is True
    assert not tuple((publication_case.root / "staging").iterdir())
    assert not tuple((publication_case.root / "commits").iterdir())


def test_object_fanout_fsync_failure_leaves_only_an_orphan_object(
    publication_case: _PublicationCase,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_fanout_fsync(file_fd: int, *, label: str) -> None:
        if label.startswith("object fanout "):
            raise CheckpointOperationError(
                "injected object fanout fsync failure",
                error_number=errno.EIO,
            )
        real_fsync_descriptor(file_fd, label=label)

    monkeypatch.setattr(writer_module, "fsync_descriptor", fail_fanout_fsync)
    with pytest.raises(CheckpointPublicationError) as captured:
        _publish(publication_case)

    assert captured.value.phase is PublicationPhase.STAGING_READY
    assert captured.value.error_number == errno.EIO
    first_encoded = encode_object_frame(publication_case.candidate.objects[0])
    locator = ObjectLocator(object_sha256=object_sha256(first_encoded))
    assert (
        publication_case.root / "objects" / "sha256" / locator.fanout / locator.object_name
    ).is_file()
    assert not tuple((publication_case.root / "commits").iterdir())
    assert not tuple((publication_case.root / "staging").iterdir())


@pytest.mark.parametrize(
    ("outcome", "expected_error"),
    (
        ("absent", CheckpointPublicationError),
        ("visible", CommitOutcomeUncertain),
        ("inspection_error", CommitOutcomeUncertain),
    ),
)
def test_commit_install_failure_probes_visibility_before_classification(
    publication_case: _PublicationCase,
    monkeypatch: pytest.MonkeyPatch,
    outcome: str,
    expected_error: type[BaseException],
) -> None:
    _skip_objects_and_manifest(monkeypatch)

    def fail_commit_install(
        source_directory_fd: int,
        source_name: str,
        destination_directory_fd: int,
        destination_name: str,
        expected: bytes,
        *,
        expected_uid: int,
        root_device: int,
        label: str,
    ) -> Never:
        if outcome == "visible":
            real_install_immutable(
                source_directory_fd,
                source_name,
                destination_directory_fd,
                destination_name,
                expected,
                expected_uid=expected_uid,
                root_device=root_device,
                label=label,
            )
        raise CheckpointOperationError(
            "injected commit install failure",
            error_number=errno.EIO,
        )

    monkeypatch.setattr(writer_module, "install_immutable", fail_commit_install)
    if outcome == "inspection_error":

        def fail_inspection(*args: object, **kwargs: object) -> bool:
            del args, kwargs
            raise CheckpointOperationError(
                "injected commit inspection failure",
                error_number=errno.EBADF,
            )

        monkeypatch.setattr(writer_module, "exact_regular_exists", fail_inspection)

    with pytest.raises(expected_error) as captured:
        _publish(publication_case)

    error = captured.value
    assert isinstance(error, (CheckpointPublicationError, CommitOutcomeUncertain))
    assert error.error_number == errno.EIO
    if isinstance(error, CheckpointPublicationError):
        assert error.phase is PublicationPhase.COMMIT_PREPARED
        assert error.head_unchanged is True
    else:
        assert isinstance(error, CommitOutcomeUncertain)
        assert error.commit_sha256 == commit_sha256(publication_case.candidate.commit)
    commit_name = f"{0:020d}-{commit_sha256(publication_case.candidate.commit)}.json"
    assert (publication_case.root / "commits" / commit_name).is_file() is (outcome == "visible")


def test_commits_directory_fsync_errno_is_commit_outcome_uncertain(
    publication_case: _PublicationCase,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _skip_objects_and_manifest(monkeypatch)

    def fail_commits_fsync(file_fd: int, *, label: str) -> None:
        if label == "commits":
            raise CheckpointOperationError(
                "injected commits fsync failure",
                error_number=errno.ENOSPC,
            )
        real_fsync_descriptor(file_fd, label=label)

    monkeypatch.setattr(writer_module, "fsync_descriptor", fail_commits_fsync)
    with pytest.raises(CommitOutcomeUncertain) as captured:
        _publish(publication_case)

    assert captured.value.error_number == errno.ENOSPC
    assert captured.value.commit_sha256 == commit_sha256(publication_case.candidate.commit)
    commit_name = f"{0:020d}-{commit_sha256(publication_case.candidate.commit)}.json"
    assert (publication_case.root / "commits" / commit_name).is_file()


@pytest.mark.parametrize("replace_side_effect", (False, True))
def test_ambiguous_latest_replace_is_reclassified_by_locked_reread(
    publication_case: _PublicationCase,
    monkeypatch: pytest.MonkeyPatch,
    replace_side_effect: bool,
) -> None:
    replace_calls = 0

    def ambiguous_replace(
        source_directory_fd: int,
        source_name: str,
        destination_directory_fd: int,
        destination_name: str,
        *,
        label: str,
    ) -> Never:
        nonlocal replace_calls
        replace_calls += 1
        if replace_side_effect:
            real_replace_relative(
                source_directory_fd,
                source_name,
                destination_directory_fd,
                destination_name,
                label=label,
            )
        raise CheckpointOperationError(
            "injected ambiguous replace",
            error_number=errno.EIO,
        )

    monkeypatch.setattr(writer_module, "replace_relative", ambiguous_replace)
    result = _publish(publication_case)

    assert replace_calls == 1
    assert result.head.head.commit_sha256 == commit_sha256(publication_case.candidate.commit)
    assert result.head.manifest == publication_case.candidate.manifest
    expected_pointer_status = (
        PointerStatus.CURRENT if replace_side_effect else PointerStatus.MISSING
    )
    assert result.head.pointer_status is expected_pointer_status
    assert result.head.latest == (
        make_latest(publication_case.candidate) if replace_side_effect else None
    )
    assert result.pointer_warning is not None
    assert result.pointer_warning.phase is LatestWritePhase.FILE_FSYNCED
    assert result.pointer_warning.error_number == errno.EIO
    expected_status = (
        PointerReplacementStatus.REPLACED
        if replace_side_effect
        else PointerReplacementStatus.NOT_REPLACED
    )
    assert result.pointer_warning.replacement_status is expected_status
    assert result.cleanup_warning is None
    assert not tuple((publication_case.root / "staging").iterdir())
    assert (publication_case.root / "refs" / "LATEST").is_file() is replace_side_effect
    ref_names = tuple(path.name for path in (publication_case.root / "refs").iterdir())
    if replace_side_effect:
        assert ref_names == ("LATEST",)
    else:
        assert len(ref_names) == 1
        assert ref_names[0].startswith(".LATEST-")


def test_postcommit_reread_failure_never_returns_unverified_success(
    publication_case: _PublicationCase,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stub_late_publication(monkeypatch)
    monkeypatch.setattr(writer_module, "_attempt_latest", _no_pointer)

    def fail_reread(*args: object, **kwargs: object) -> VerifiedCheckpointHead:
        del args, kwargs
        raise CheckpointOperationError(
            "injected postcommit reread failure",
            error_number=errno.EIO,
        )

    monkeypatch.setattr(writer_module, "_recover_installed_head", fail_reread)
    with pytest.raises(CheckpointCommittedError) as captured:
        _publish(publication_case)

    assert captured.value.error_number == errno.EIO
    assert captured.value.commit_sha256 == commit_sha256(publication_case.candidate.commit)
    assert captured.value.cleanup_warning is None
    assert not tuple((publication_case.root / "staging").iterdir())


@pytest.mark.parametrize(
    ("certainty", "expected_error"),
    (
        ("definitive", CheckpointPublicationError),
        ("uncertain", CommitOutcomeUncertain),
        ("committed", CheckpointCommittedError),
    ),
)
def test_cleanup_warning_propagates_through_each_certainty_error(
    publication_case: _PublicationCase,
    monkeypatch: pytest.MonkeyPatch,
    certainty: str,
    expected_error: type[BaseException],
) -> None:
    cleanup_warning = "CheckpointOperationError: injected cleanup failure"

    def report_cleanup_failure(*args: object, **kwargs: object) -> str:
        del args, kwargs
        return cleanup_warning

    monkeypatch.setattr(writer_module, "_cleanup_staging", report_cleanup_failure)

    if certainty == "definitive":

        def fail_object(*args: object, **kwargs: object) -> Never:
            del args, kwargs
            raise CheckpointOperationError(
                "injected precommit failure",
                error_number=errno.EIO,
            )

        monkeypatch.setattr(writer_module, "_write_object", fail_object)
    else:
        _stub_late_publication(monkeypatch)
        if certainty == "uncertain":

            def fail_install(*args: object, **kwargs: object) -> Never:
                del args, kwargs
                raise CheckpointOperationError(
                    "injected uncertain install",
                    error_number=errno.EIO,
                )

            monkeypatch.setattr(writer_module, "install_immutable", fail_install)
            monkeypatch.setattr(
                writer_module,
                "exact_regular_exists",
                lambda *args, **kwargs: True,
            )
        else:
            monkeypatch.setattr(writer_module, "_attempt_latest", _no_pointer)

            def fail_reread(*args: object, **kwargs: object) -> VerifiedCheckpointHead:
                del args, kwargs
                raise CheckpointOperationError(
                    "injected committed reread failure",
                    error_number=errno.EIO,
                )

            monkeypatch.setattr(writer_module, "_recover_installed_head", fail_reread)

    with pytest.raises(expected_error) as captured:
        _publish(publication_case)

    error = captured.value
    assert isinstance(
        error,
        (CheckpointPublicationError, CommitOutcomeUncertain, CheckpointCommittedError),
    )
    assert error.cleanup_warning == cleanup_warning


@pytest.mark.parametrize(
    ("certainty", "expected_error"),
    (
        ("uncertain", CommitOutcomeUncertain),
        ("committed", CheckpointCommittedError),
    ),
)
def test_cleanup_cancellation_cannot_mask_commit_certainty_or_skip_close(
    publication_case: _PublicationCase,
    monkeypatch: pytest.MonkeyPatch,
    certainty: str,
    expected_error: type[BaseException],
) -> None:
    _stub_late_publication(monkeypatch)
    closed_staging: list[int] = []

    if certainty == "uncertain":

        def fail_install(*args: object, **kwargs: object) -> Never:
            del args, kwargs
            raise CheckpointOperationError(
                "injected uncertain install",
                error_number=errno.EIO,
            )

        monkeypatch.setattr(writer_module, "install_immutable", fail_install)
        monkeypatch.setattr(
            writer_module,
            "exact_regular_exists",
            lambda *args, **kwargs: True,
        )
    else:
        monkeypatch.setattr(writer_module, "_attempt_latest", _no_pointer)

        def fail_reread(*args: object, **kwargs: object) -> Never:
            del args, kwargs
            raise CheckpointOperationError(
                "injected committed reread failure",
                error_number=errno.EIO,
            )

        monkeypatch.setattr(writer_module, "_recover_installed_head", fail_reread)

    def cancel_cleanup(*args: object, **kwargs: object) -> Never:
        del args, kwargs
        raise KeyboardInterrupt("injected cleanup cancellation")

    def record_close(
        file_fd: int,
        *,
        operation: str,
        suppress_errors: bool = False,
    ) -> None:
        if operation == "closing failed staging transaction":
            closed_staging.append(file_fd)
        real_close_descriptor(
            file_fd,
            operation=operation,
            suppress_errors=suppress_errors,
        )

    monkeypatch.setattr(writer_module, "_cleanup_staging", cancel_cleanup)
    monkeypatch.setattr(writer_module, "close_descriptor", record_close)

    with pytest.raises(expected_error) as captured:
        _publish(publication_case)

    assert isinstance(captured.value, (CommitOutcomeUncertain, CheckpointCommittedError))
    assert captured.value.error_number == errno.EIO
    assert captured.value.cleanup_warning == ("KeyboardInterrupt: injected cleanup cancellation")
    assert len(closed_staging) == 1
    with pytest.raises(OSError) as closed:
        os.fstat(closed_staging[0])
    assert closed.value.errno == errno.EBADF


def test_success_result_carries_cleanup_warning(
    publication_case: _PublicationCase,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stub_late_publication(monkeypatch)
    monkeypatch.setattr(writer_module, "_attempt_latest", _no_pointer)
    recovered_head = _verified_head(publication_case, current=False)
    monkeypatch.setattr(
        writer_module,
        "_recover_installed_head",
        lambda *args, **kwargs: recovered_head,
    )
    cleanup_warning = "CheckpointOperationError: injected cleanup failure"
    monkeypatch.setattr(
        writer_module,
        "_cleanup_staging",
        lambda *args, **kwargs: cleanup_warning,
    )

    result = _publish(publication_case)

    assert result.head is recovered_head
    assert result.cleanup_warning == cleanup_warning


def test_completed_staging_descriptor_is_not_reused_after_close_error(
    publication_case: _PublicationCase,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stub_late_publication(monkeypatch)
    monkeypatch.setattr(writer_module, "_attempt_latest", _no_pointer)
    recovered_head = _verified_head(publication_case, current=False)
    monkeypatch.setattr(
        writer_module,
        "_recover_installed_head",
        lambda *args, **kwargs: recovered_head,
    )
    close_operations: list[tuple[int, str]] = []

    def close_then_report_error(
        file_fd: int,
        *,
        operation: str,
        suppress_errors: bool = False,
    ) -> None:
        if operation == "closing completed staging transaction":
            close_operations.append((file_fd, operation))
            real_close_descriptor(
                file_fd,
                operation=operation,
                suppress_errors=suppress_errors,
            )
            raise CheckpointOperationError(
                "injected post-close failure",
                error_number=errno.EIO,
            )
        if operation == "closing failed staging transaction":
            close_operations.append((file_fd, operation))
            return
        real_close_descriptor(
            file_fd,
            operation=operation,
            suppress_errors=suppress_errors,
        )

    monkeypatch.setattr(writer_module, "close_descriptor", close_then_report_error)

    with pytest.raises(CheckpointCommittedError) as captured:
        _publish(publication_case)

    assert captured.value.error_number == errno.EIO
    assert captured.value.cleanup_warning is None
    assert len(close_operations) == 1
    assert close_operations[0][1] == "closing completed staging transaction"
    with pytest.raises(OSError) as closed:
        os.fstat(close_operations[0][0])
    assert closed.value.errno == errno.EBADF


def test_context_teardown_failure_after_result_is_classified_as_committed(
    publication_case: _PublicationCase,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stub_late_publication(monkeypatch)
    monkeypatch.setattr(writer_module, "_attempt_latest", _no_pointer)
    recovered_head = _verified_head(publication_case, current=False)
    monkeypatch.setattr(
        writer_module,
        "_recover_installed_head",
        lambda *args, **kwargs: recovered_head,
    )
    real_layout_close = _LockedLayout.close

    def close_then_fail(layout: _LockedLayout) -> Never:
        real_layout_close(layout)
        raise CheckpointOperationError(
            "injected layout teardown failure",
            error_number=errno.EIO,
        )

    monkeypatch.setattr(_LockedLayout, "close", close_then_fail)
    with pytest.raises(CheckpointCommittedError) as captured:
        _publish(publication_case)

    assert captured.value.error_number == errno.EIO
    assert captured.value.commit_sha256 == commit_sha256(publication_case.candidate.commit)


def test_publish_result_guards_reject_unverified_or_inexact_fields(
    publication_case: _PublicationCase,
) -> None:
    recovered_head = _verified_head(publication_case, current=False)
    with pytest.raises(CheckpointWriteValidationError, match="factory-verified"):
        CheckpointPublishResult(
            head=cast(VerifiedCheckpointHead, object()),
            pointer_warning=None,
            cleanup_warning=None,
        )
    with pytest.raises(CheckpointWriteValidationError, match="pointer warning"):
        CheckpointPublishResult(
            head=recovered_head,
            pointer_warning=cast(PointerUpdateWarning, object()),
            cleanup_warning=None,
        )
    with pytest.raises(CheckpointWriteValidationError, match="cleanup warning"):
        CheckpointPublishResult(
            head=recovered_head,
            pointer_warning=None,
            cleanup_warning=cast(str, 7),
        )

    warning = PointerUpdateWarning(
        phase=LatestWritePhase.NOT_STARTED,
        error_type="CheckpointCapacityExceeded",
        error_number=None,
        replacement_status=PointerReplacementStatus.NOT_REPLACED,
    )
    result = CheckpointPublishResult(
        head=recovered_head,
        pointer_warning=warning,
        cleanup_warning=None,
    )
    assert result.pointer_warning is warning
    assert result.head.head.commit_sha256 == commit_sha256(publication_case.candidate.commit)
    assert manifest_sha256(result.head.manifest) == manifest_sha256(
        publication_case.candidate.manifest
    )
