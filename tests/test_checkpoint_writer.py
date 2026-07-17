from __future__ import annotations

import os
from copy import copy, deepcopy
from pathlib import Path
from typing import cast

import pytest
from helpers.checkpoint_fixture import (
    initialize_store_root,
    install_candidate,
    install_latest,
    make_candidate,
    make_expectations,
    make_latest,
)

from shardlift.checkpoint_authority import (
    CheckpointCandidate,
    CheckpointExpectations,
    PointerStatus,
    VerifiedCheckpointHead,
)
from shardlift.checkpoint_faults import CheckpointBarrier, CheckpointFaultEvent
from shardlift.checkpoint_fs import CheckpointLifecycleError, PinnedCheckpointRoot
from shardlift.checkpoint_schema import (
    CheckpointManifest,
    commit_sha256,
    encode_commit,
    encode_manifest,
    encode_object_frame,
    manifest_sha256,
    object_sha256,
)
from shardlift.checkpoint_store import CheckpointScanLimits, CheckpointStore
from shardlift.checkpoint_writer import (
    CheckpointCapacityExceeded,
    CheckpointCommittedError,
    CheckpointFenceMismatch,
    CheckpointPublicationError,
    CheckpointWritePlan,
    CheckpointWriter,
    CheckpointWriteValidationError,
    CommitOutcomeUncertain,
    ExpectedParent,
    LatestWritePhase,
    PointerReplacementStatus,
)
from shardlift.ledger import LedgerCursor


def _root(tmp_path: Path) -> Path:
    root = tmp_path / "checkpoint"
    initialize_store_root(root)
    return root


def _recover(root: Path) -> VerifiedCheckpointHead:
    with CheckpointStore.open(root) as store:
        result = store.recover(
            make_expectations(),
            limits=CheckpointScanLimits(),
        )
    assert type(result) is VerifiedCheckpointHead
    return result


def _tree_signature(root: Path) -> tuple[tuple[str, int, bytes], ...]:
    result: list[tuple[str, int, bytes]] = []
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root).as_posix()
        metadata = path.lstat()
        data = path.read_bytes() if path.is_file() else b""
        result.append((relative, metadata.st_mode, data))
    return tuple(result)


def _seed_genesis(
    root: Path,
) -> tuple[CheckpointExpectations, CheckpointCandidate]:
    expectations = make_expectations()
    genesis = make_candidate(
        expectations,
        generation=0,
        cursor=LedgerCursor(0, 0),
        target_world_size=4,
        parameter_value=0.1,
    )
    install_candidate(root, genesis)
    install_latest(root, make_latest(genesis))
    return expectations, genesis


def test_publish_genesis_constructs_commit_and_returns_verified_current_head(
    tmp_path: Path,
) -> None:
    root = _root(tmp_path)
    expectations = make_expectations()
    genesis = make_candidate(
        expectations,
        generation=0,
        cursor=LedgerCursor(0, 0),
        target_world_size=4,
        parameter_value=0.1,
    )
    events: list[CheckpointFaultEvent] = []

    with CheckpointWriter.open(root) as writer:
        result = writer.publish(
            CheckpointWritePlan(manifest=genesis.manifest, objects=genesis.objects),
            expectations,
            expected_parent=ExpectedParent(commit_sha256=None, manifest_sha256=None),
            limits=CheckpointScanLimits(),
            fault_callback=events.append,
        )

    assert result.pointer_warning is None
    assert result.cleanup_warning is None
    assert result.head.head.generation == 0
    assert result.head.pointer_status is PointerStatus.CURRENT
    assert result.head.head.commit_sha256 == commit_sha256(genesis.commit)
    assert result.head.manifest == genesis.manifest
    assert result.head.object_state.model_chunks
    assert not tuple((root / "staging").iterdir())

    recovered = _recover(root)
    assert recovered.head.commit_sha256 == result.head.head.commit_sha256
    assert recovered.object_state == result.head.object_state
    assert recovered.pointer_status is PointerStatus.CURRENT

    assert events[0].barrier is CheckpointBarrier.STAGING_CREATED
    assert events[-1].barrier is CheckpointBarrier.LATEST_AFTER_DIRECTORY_FSYNC
    object_events = [event for event in events if event.ordinal is not None]
    assert len(object_events) == len(genesis.objects) * 4
    assert all(event.occurrence == 0 for event in events)
    for checkpoint_object, group_start in zip(
        genesis.objects,
        range(0, len(object_events), 4),
        strict=True,
    ):
        group = object_events[group_start : group_start + 4]
        assert [event.barrier for event in group] == [
            CheckpointBarrier.OBJECT_MID_WRITE,
            CheckpointBarrier.OBJECT_AFTER_FILE_FSYNC,
            CheckpointBarrier.OBJECT_AFTER_INSTALL,
            CheckpointBarrier.OBJECT_AFTER_DIRECTORY_FSYNC,
        ]
        assert all(event.ordinal == checkpoint_object.header.ordinal for event in group)
        assert all(event.object_kind == checkpoint_object.header.object_kind for event in group)


def test_publish_derives_next_generation_and_binds_both_selected_parents(
    tmp_path: Path,
) -> None:
    root = _root(tmp_path)
    expectations, genesis = _seed_genesis(root)
    child = make_candidate(
        expectations,
        generation=1,
        cursor=LedgerCursor(0, 1),
        target_world_size=4,
        parameter_value=0.2,
        parent=genesis,
    )

    with CheckpointWriter.open(root) as writer:
        result = writer.publish(
            CheckpointWritePlan(manifest=child.manifest, objects=child.objects),
            expectations,
            expected_parent=ExpectedParent(
                commit_sha256=commit_sha256(genesis.commit),
                manifest_sha256=manifest_sha256(genesis.manifest),
            ),
            limits=CheckpointScanLimits(),
        )

    assert tuple(node.generation for node in result.head.chain) == (0, 1)
    assert result.head.head.commit.parent_commit_sha256 == commit_sha256(genesis.commit)
    assert result.head.manifest.parent_manifest_sha256 == manifest_sha256(genesis.manifest)
    assert result.head.pointer_status is PointerStatus.CURRENT
    assert _recover(root).head.commit_sha256 == commit_sha256(child.commit)


@pytest.mark.parametrize("wrong_field", ("commit", "manifest"))
def test_publish_parent_fence_checks_both_digests_without_mutation(
    tmp_path: Path,
    wrong_field: str,
) -> None:
    root = _root(tmp_path)
    expectations, genesis = _seed_genesis(root)
    child = make_candidate(
        expectations,
        generation=1,
        cursor=LedgerCursor(0, 1),
        parent=genesis,
    )
    before = _tree_signature(root)
    expected = ExpectedParent(
        commit_sha256=("f" * 64 if wrong_field == "commit" else commit_sha256(genesis.commit)),
        manifest_sha256=(
            "f" * 64 if wrong_field == "manifest" else manifest_sha256(genesis.manifest)
        ),
    )

    with CheckpointWriter.open(root) as writer:
        with pytest.raises(CheckpointFenceMismatch, match="selected head"):
            writer.publish(
                CheckpointWritePlan(manifest=child.manifest, objects=child.objects),
                expectations,
                expected_parent=expected,
                limits=CheckpointScanLimits(),
            )

    assert _tree_signature(root) == before
    assert _recover(root).head.generation == 0


def test_publish_rejects_wrong_derived_generation_before_staging(tmp_path: Path) -> None:
    root = _root(tmp_path)
    expectations, genesis = _seed_genesis(root)
    wrong_generation = make_candidate(
        expectations,
        generation=2,
        cursor=LedgerCursor(1, 0),
        parent_commit_sha256=commit_sha256(genesis.commit),
        parent_manifest_sha256=manifest_sha256(genesis.manifest),
        source_world_size=4,
    )
    before = _tree_signature(root)

    with CheckpointWriter.open(root) as writer:
        with pytest.raises(CheckpointWriteValidationError, match="derived under lock"):
            writer.publish(
                CheckpointWritePlan(
                    manifest=wrong_generation.manifest,
                    objects=wrong_generation.objects,
                ),
                expectations,
                expected_parent=ExpectedParent(
                    commit_sha256=commit_sha256(genesis.commit),
                    manifest_sha256=manifest_sha256(genesis.manifest),
                ),
                limits=CheckpointScanLimits(),
            )

    assert _tree_signature(root) == before


def test_publish_refuses_corrupt_latest_before_creating_staging(tmp_path: Path) -> None:
    root = _root(tmp_path)
    expectations, genesis = _seed_genesis(root)
    child = make_candidate(
        expectations,
        generation=1,
        cursor=LedgerCursor(0, 1),
        parent=genesis,
    )
    (root / "refs" / "LATEST").write_bytes(b"not canonical")
    os.chmod(root / "refs" / "LATEST", 0o600)
    before = _tree_signature(root)

    with CheckpointWriter.open(root) as writer:
        with pytest.raises(ValueError, match="LATEST"):
            writer.publish(
                CheckpointWritePlan(manifest=child.manifest, objects=child.objects),
                expectations,
                expected_parent=ExpectedParent(
                    commit_sha256=commit_sha256(genesis.commit),
                    manifest_sha256=manifest_sha256(genesis.manifest),
                ),
                limits=CheckpointScanLimits(),
            )

    assert _tree_signature(root) == before
    assert not tuple((root / "staging").iterdir())


def test_precommit_failure_preserves_old_head_and_retry_reuses_orphans(
    tmp_path: Path,
) -> None:
    root = _root(tmp_path)
    expectations, genesis = _seed_genesis(root)
    child = make_candidate(
        expectations,
        generation=1,
        cursor=LedgerCursor(0, 1),
        parent=genesis,
    )

    def stop_after_manifest(event: CheckpointFaultEvent) -> None:
        if event.barrier is CheckpointBarrier.MANIFEST_AFTER_RENAME:
            raise RuntimeError("injected precommit stop")

    with CheckpointWriter.open(root) as writer:
        with pytest.raises(CheckpointPublicationError) as captured:
            writer.publish(
                CheckpointWritePlan(manifest=child.manifest, objects=child.objects),
                expectations,
                expected_parent=ExpectedParent(
                    commit_sha256=commit_sha256(genesis.commit),
                    manifest_sha256=manifest_sha256(genesis.manifest),
                ),
                limits=CheckpointScanLimits(),
                fault_callback=stop_after_manifest,
            )
    assert captured.value.head_unchanged is True
    assert _recover(root).head.generation == 0
    assert (root / "manifests" / f"{1:020d}-{manifest_sha256(child.manifest)}.json").is_file()

    with CheckpointWriter.open(root) as writer:
        retried = writer.publish(
            CheckpointWritePlan(manifest=child.manifest, objects=child.objects),
            expectations,
            expected_parent=ExpectedParent(
                commit_sha256=commit_sha256(genesis.commit),
                manifest_sha256=manifest_sha256(genesis.manifest),
            ),
            limits=CheckpointScanLimits(),
        )
    assert retried.head.head.generation == 1
    assert retried.head.pointer_status is PointerStatus.CURRENT


def test_commit_rename_barrier_failure_is_uncertain_but_recovery_selects_new(
    tmp_path: Path,
) -> None:
    root = _root(tmp_path)
    expectations, genesis = _seed_genesis(root)
    child = make_candidate(
        expectations,
        generation=1,
        cursor=LedgerCursor(0, 1),
        parent=genesis,
    )

    def stop_after_commit_rename(event: CheckpointFaultEvent) -> None:
        if event.barrier is CheckpointBarrier.COMMIT_AFTER_RENAME:
            raise RuntimeError("injected uncertain stop")

    with CheckpointWriter.open(root) as writer:
        with pytest.raises(CommitOutcomeUncertain) as captured:
            writer.publish(
                CheckpointWritePlan(manifest=child.manifest, objects=child.objects),
                expectations,
                expected_parent=ExpectedParent(
                    commit_sha256=commit_sha256(genesis.commit),
                    manifest_sha256=manifest_sha256(genesis.manifest),
                ),
                limits=CheckpointScanLimits(),
                fault_callback=stop_after_commit_rename,
            )
    assert captured.value.commit_sha256 == commit_sha256(child.commit)
    recovered = _recover(root)
    assert recovered.head.generation == 1
    assert recovered.pointer_status is PointerStatus.STALE


def test_post_commit_barrier_failure_reports_committed_and_recovery_selects_new(
    tmp_path: Path,
) -> None:
    root = _root(tmp_path)
    expectations, genesis = _seed_genesis(root)
    child = make_candidate(
        expectations,
        generation=1,
        cursor=LedgerCursor(0, 1),
        parent=genesis,
    )

    def stop_after_commit_fsync(event: CheckpointFaultEvent) -> None:
        if event.barrier is CheckpointBarrier.COMMIT_AFTER_DIRECTORY_FSYNC:
            raise RuntimeError("injected committed stop")

    with CheckpointWriter.open(root) as writer:
        with pytest.raises(CheckpointCommittedError) as captured:
            writer.publish(
                CheckpointWritePlan(manifest=child.manifest, objects=child.objects),
                expectations,
                expected_parent=ExpectedParent(
                    commit_sha256=commit_sha256(genesis.commit),
                    manifest_sha256=manifest_sha256(genesis.manifest),
                ),
                limits=CheckpointScanLimits(),
                fault_callback=stop_after_commit_fsync,
            )
    assert captured.value.commit_sha256 == commit_sha256(child.commit)
    recovered = _recover(root)
    assert recovered.head.generation == 1
    assert recovered.pointer_status is PointerStatus.STALE


def test_latest_failure_returns_committed_head_with_structured_warning(
    tmp_path: Path,
) -> None:
    root = _root(tmp_path)
    expectations, genesis = _seed_genesis(root)
    child = make_candidate(
        expectations,
        generation=1,
        cursor=LedgerCursor(0, 1),
        parent=genesis,
    )

    def stop_mid_latest(event: CheckpointFaultEvent) -> None:
        if event.barrier is CheckpointBarrier.LATEST_MID_WRITE:
            raise RuntimeError("injected pointer failure")

    with CheckpointWriter.open(root) as writer:
        result = writer.publish(
            CheckpointWritePlan(manifest=child.manifest, objects=child.objects),
            expectations,
            expected_parent=ExpectedParent(
                commit_sha256=commit_sha256(genesis.commit),
                manifest_sha256=manifest_sha256(genesis.manifest),
            ),
            limits=CheckpointScanLimits(),
            fault_callback=stop_mid_latest,
        )

    assert result.head.head.generation == 1
    assert result.head.pointer_status is PointerStatus.STALE
    assert result.pointer_warning is not None
    assert result.pointer_warning.phase is LatestWritePhase.MID_WRITE
    assert result.pointer_warning.replacement_status is PointerReplacementStatus.NOT_REPLACED
    assert result.pointer_warning.error_type == "RuntimeError"
    recovered = _recover(root)
    assert recovered.head.generation == 1
    assert recovered.pointer_status is PointerStatus.STALE


def test_publish_reserves_each_object_fanout_before_mutation(tmp_path: Path) -> None:
    root = _root(tmp_path)
    expectations = make_expectations()
    genesis = make_candidate(
        expectations,
        generation=0,
        cursor=LedgerCursor(0, 0),
        target_world_size=4,
        parameter_value=0.1,
    )
    counts: dict[str, int] = {}
    for checkpoint_object in genesis.objects:
        digest = object_sha256(encode_object_frame(checkpoint_object))
        counts[digest[:2]] = counts.get(digest[:2], 0) + 1
    largest_fanout = max(counts.values())
    assert largest_fanout > 1
    limits = CheckpointScanLimits(
        max_object_entries_per_fanout=largest_fanout - 1,
    )
    before = _tree_signature(root)

    with CheckpointWriter.open(root) as writer:
        with pytest.raises(CheckpointCapacityExceeded, match="object fanout"):
            writer.publish(
                CheckpointWritePlan(
                    manifest=genesis.manifest,
                    objects=genesis.objects,
                ),
                expectations,
                expected_parent=ExpectedParent(
                    commit_sha256=None,
                    manifest_sha256=None,
                ),
                limits=limits,
            )

    assert _tree_signature(root) == before


def test_publish_skips_latest_when_only_commit_content_fits_budget(
    tmp_path: Path,
) -> None:
    root = _root(tmp_path)
    expectations = make_expectations()
    genesis = make_candidate(
        expectations,
        generation=0,
        cursor=LedgerCursor(0, 0),
        target_world_size=4,
        parameter_value=0.1,
    )
    candidate_bytes = (
        len(encode_commit(genesis.commit))
        + len(encode_manifest(genesis.manifest))
        + sum(len(encode_object_frame(item)) for item in genesis.objects)
    )
    limits = CheckpointScanLimits(max_total_content_read_bytes=candidate_bytes)

    with CheckpointWriter.open(root) as writer:
        result = writer.publish(
            CheckpointWritePlan(manifest=genesis.manifest, objects=genesis.objects),
            expectations,
            expected_parent=ExpectedParent(
                commit_sha256=None,
                manifest_sha256=None,
            ),
            limits=limits,
        )

    assert result.head.head.generation == 0
    assert result.head.pointer_status is PointerStatus.MISSING
    assert result.pointer_warning is not None
    assert result.pointer_warning.phase is LatestWritePhase.NOT_STARTED
    assert result.pointer_warning.error_type == "CheckpointCapacityExceeded"
    assert result.pointer_warning.replacement_status is (PointerReplacementStatus.NOT_REPLACED)
    with CheckpointStore.open(root) as store:
        recovered = store.recover(expectations, limits=limits)
    assert type(recovered) is VerifiedCheckpointHead
    assert recovered.head.commit_sha256 == commit_sha256(genesis.commit)
    assert recovered.pointer_status is PointerStatus.MISSING


def test_writer_lifecycle_and_factory_boundaries(tmp_path: Path) -> None:
    root = _root(tmp_path)
    writer = CheckpointWriter.open(root)
    assert writer.__enter__() is writer
    with pytest.raises(TypeError, match="cannot be copied"):
        copy(writer)
    with pytest.raises(TypeError, match="deep-copied"):
        deepcopy(writer)
    with pytest.raises(TypeError, match="serialized"):
        writer.__reduce__()
    writer.close()
    writer.close()
    assert writer.closed is True
    with pytest.raises(CheckpointLifecycleError, match="closed"):
        writer.__enter__()
    with pytest.raises(CheckpointLifecycleError, match="created by"):
        CheckpointWriter(cast(PinnedCheckpointRoot, object()))


def test_write_plan_and_expected_parent_reject_inexact_values() -> None:
    with pytest.raises(CheckpointWriteValidationError, match="both be null"):
        ExpectedParent(commit_sha256="0" * 64, manifest_sha256=None)
    with pytest.raises(CheckpointWriteValidationError, match="lowercase"):
        ExpectedParent(commit_sha256="invalid", manifest_sha256="1" * 64)
    with pytest.raises(CheckpointWriteValidationError, match="manifest"):
        CheckpointWritePlan(
            manifest=cast(CheckpointManifest, object()),
            objects=(),
        )
