from __future__ import annotations

import errno
import os
from pathlib import Path

import pytest
from helpers.checkpoint_fixture import (
    initialize_store_root,
    install_candidate,
    install_latest,
    make_candidate,
    make_expectations,
    make_latest,
)

import shardlift.checkpoint_writer as writer_module
from shardlift.checkpoint_authority import (
    CheckpointCorruptionError,
    MissingCheckpoint,
    PointerStatus,
    RollbackAnchors,
    RollbackDetected,
    VerifiedCheckpointHead,
)
from shardlift.checkpoint_faults import CheckpointBarrier, CheckpointFaultEvent
from shardlift.checkpoint_fs import CheckpointOperationError
from shardlift.checkpoint_schema import (
    LATEST_MAX_BYTES,
    ObjectLocator,
    encode_object_frame,
    object_sha256,
)
from shardlift.checkpoint_store import CheckpointScanLimits
from shardlift.checkpoint_write_io import replace_relative as real_replace_relative
from shardlift.checkpoint_writer import (
    CheckpointLatestRepairError,
    CheckpointWriter,
    LatestWritePhase,
    PointerReplacementStatus,
)
from shardlift.ledger import LedgerCursor


def _root(tmp_path: Path) -> Path:
    root = tmp_path / "checkpoint"
    initialize_store_root(root)
    return root


def _strict_file(path: Path, data: bytes) -> None:
    path.write_bytes(data)
    os.chmod(path, 0o600)


def _tree_signature(root: Path) -> tuple[tuple[str, int, bytes], ...]:
    result: list[tuple[str, int, bytes]] = []
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root).as_posix()
        metadata = path.lstat()
        data = path.read_bytes() if path.is_file() else b""
        result.append((relative, metadata.st_mode, data))
    return tuple(result)


@pytest.mark.parametrize(
    "pointer_state",
    ["missing", "stale", "malformed", "zero_bytes", "oversized"],
)
def test_repair_latest_rebuilds_hint_from_verified_selected_head(
    tmp_path: Path,
    pointer_state: str,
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
    child = make_candidate(
        expectations,
        generation=1,
        cursor=LedgerCursor(0, 1),
        parent=genesis,
    )
    install_candidate(root, genesis)
    install_candidate(root, child)
    if pointer_state == "stale":
        install_latest(root, make_latest(genesis))
    elif pointer_state == "malformed":
        _strict_file(root / "refs" / "LATEST", b"{not-canonical-json")
    elif pointer_state == "zero_bytes":
        _strict_file(root / "refs" / "LATEST", b"")
    elif pointer_state == "oversized":
        _strict_file(root / "refs" / "LATEST", b"x" * (LATEST_MAX_BYTES + 1))

    with CheckpointWriter.open(root) as writer:
        result = writer.repair_latest(
            expectations,
            limits=CheckpointScanLimits(),
        )

    assert result.changed is True
    assert result.pointer_warning is None
    assert type(result.recovery) is VerifiedCheckpointHead
    assert result.recovery.head.generation == 1
    assert result.recovery.pointer_status is PointerStatus.CURRENT
    assert result.recovery.latest == make_latest(child)

    before = _tree_signature(root)
    with CheckpointWriter.open(root) as writer:
        repeated = writer.repair_latest(
            expectations,
            limits=CheckpointScanLimits(),
        )
    assert repeated.changed is False
    assert repeated.pointer_warning is None
    assert type(repeated.recovery) is VerifiedCheckpointHead
    assert repeated.recovery.pointer_status is PointerStatus.CURRENT
    assert _tree_signature(root) == before


@pytest.mark.parametrize("pointer_bytes", [b"", b"malformed", b"x" * (LATEST_MAX_BYTES + 1)])
def test_repair_latest_empty_store_removes_only_final_pointer(
    tmp_path: Path,
    pointer_bytes: bytes,
) -> None:
    root = _root(tmp_path)
    diagnostic = root / "refs" / f".LATEST-{'a' * 32}.tmp"
    _strict_file(root / "refs" / "LATEST", pointer_bytes)
    _strict_file(diagnostic, b"diagnostic-prefix")

    with CheckpointWriter.open(root) as writer:
        result = writer.repair_latest(
            make_expectations(),
            limits=CheckpointScanLimits(),
        )

    assert result.changed is True
    assert result.pointer_warning is None
    assert type(result.recovery) is MissingCheckpoint
    assert not (root / "refs" / "LATEST").exists()
    assert diagnostic.read_bytes() == b"diagnostic-prefix"

    with CheckpointWriter.open(root) as writer:
        repeated = writer.repair_latest(
            make_expectations(),
            limits=CheckpointScanLimits(),
        )
    assert repeated.changed is False
    assert type(repeated.recovery) is MissingCheckpoint
    assert diagnostic.read_bytes() == b"diagnostic-prefix"


def test_repair_latest_anchored_empty_store_detects_rollback_without_mutation(
    tmp_path: Path,
) -> None:
    root = _root(tmp_path)
    _strict_file(root / "refs" / "LATEST", b"malformed")
    before = _tree_signature(root)

    with CheckpointWriter.open(root) as writer:
        with pytest.raises(RollbackDetected):
            writer.repair_latest(
                make_expectations(),
                limits=CheckpointScanLimits(),
                anchors=RollbackAnchors(minimum_generation=0),
            )

    assert _tree_signature(root) == before


def test_repair_latest_never_mutates_corrupt_authority(tmp_path: Path) -> None:
    root = _root(tmp_path)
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
    encoded = encode_object_frame(genesis.objects[0])
    locator = ObjectLocator(object_sha256=object_sha256(encoded))
    (root / "objects" / "sha256" / locator.fanout / locator.object_name).write_bytes(b"corrupt")
    before = _tree_signature(root)

    with CheckpointWriter.open(root) as writer:
        with pytest.raises(CheckpointCorruptionError):
            writer.repair_latest(
                expectations,
                limits=CheckpointScanLimits(),
            )

    assert _tree_signature(root) == before


def test_repair_latest_reports_incomplete_malformed_pointer_attempt(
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
    install_candidate(root, genesis)
    _strict_file(root / "refs" / "LATEST", b"malformed")

    def stop_mid_write(event: CheckpointFaultEvent) -> None:
        if event.barrier is CheckpointBarrier.LATEST_MID_WRITE:
            raise RuntimeError("injected repair failure")

    with CheckpointWriter.open(root) as writer:
        with pytest.raises(CheckpointLatestRepairError) as captured:
            writer.repair_latest(
                expectations,
                limits=CheckpointScanLimits(),
                fault_callback=stop_mid_write,
            )

    warning = captured.value.warning
    assert warning is not None
    assert warning.phase is LatestWritePhase.MID_WRITE
    assert warning.error_type == "RuntimeError"
    assert warning.replacement_status is PointerReplacementStatus.NOT_REPLACED
    assert (root / "refs" / "LATEST").read_bytes() == b"malformed"
    assert not tuple((root / "refs").glob(".LATEST-*.tmp"))


@pytest.mark.parametrize(
    ("barrier", "expected_status", "expected_changed", "replacement_status"),
    [
        (
            CheckpointBarrier.LATEST_AFTER_FILE_FSYNC,
            PointerStatus.STALE,
            False,
            PointerReplacementStatus.NOT_REPLACED,
        ),
        (
            CheckpointBarrier.LATEST_AFTER_RENAME,
            PointerStatus.CURRENT,
            True,
            PointerReplacementStatus.REPLACED,
        ),
    ],
)
def test_repair_latest_returns_verified_evidence_with_pointer_warning(
    tmp_path: Path,
    barrier: CheckpointBarrier,
    expected_status: PointerStatus,
    expected_changed: bool,
    replacement_status: PointerReplacementStatus,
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
    child = make_candidate(
        expectations,
        generation=1,
        cursor=LedgerCursor(0, 1),
        parent=genesis,
    )
    install_candidate(root, genesis)
    install_candidate(root, child)
    install_latest(root, make_latest(genesis))

    def stop_at_barrier(event: CheckpointFaultEvent) -> None:
        if event.barrier is barrier:
            raise RuntimeError("injected repair warning")

    with CheckpointWriter.open(root) as writer:
        result = writer.repair_latest(
            expectations,
            limits=CheckpointScanLimits(),
            fault_callback=stop_at_barrier,
        )

    assert result.changed is expected_changed
    assert type(result.recovery) is VerifiedCheckpointHead
    assert result.recovery.pointer_status is expected_status
    assert result.pointer_warning is not None
    expected_phase = (
        LatestWritePhase.FILE_FSYNCED
        if barrier is CheckpointBarrier.LATEST_AFTER_FILE_FSYNC
        else LatestWritePhase.REPLACED
    )
    assert result.pointer_warning.phase is expected_phase
    assert result.pointer_warning.replacement_status is replacement_status
    assert not tuple((root / "refs").glob(".LATEST-*.tmp"))


@pytest.mark.parametrize("replace_side_effect", [False, True])
def test_repair_latest_resolves_ambiguous_replace_by_real_locked_reread(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    replace_side_effect: bool,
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
    child = make_candidate(
        expectations,
        generation=1,
        cursor=LedgerCursor(0, 1),
        parent=genesis,
    )
    install_candidate(root, genesis)
    install_candidate(root, child)
    install_latest(root, make_latest(genesis))

    def ambiguous_replace(
        source_directory_fd: int,
        source_name: str,
        destination_directory_fd: int,
        destination_name: str,
        *,
        label: str,
    ) -> None:
        if replace_side_effect:
            real_replace_relative(
                source_directory_fd,
                source_name,
                destination_directory_fd,
                destination_name,
                label=label,
            )
        raise CheckpointOperationError(
            "injected ambiguous repair replace",
            error_number=errno.EIO,
        )

    monkeypatch.setattr(writer_module, "replace_relative", ambiguous_replace)
    with CheckpointWriter.open(root) as writer:
        result = writer.repair_latest(
            expectations,
            limits=CheckpointScanLimits(),
        )

    assert type(result.recovery) is VerifiedCheckpointHead
    expected_status = PointerStatus.CURRENT if replace_side_effect else PointerStatus.STALE
    assert result.recovery.pointer_status is expected_status
    assert result.recovery.head.commit == child.commit
    assert result.changed is replace_side_effect
    assert result.pointer_warning is not None
    assert result.pointer_warning.error_number == errno.EIO
    expected_replacement = (
        PointerReplacementStatus.REPLACED
        if replace_side_effect
        else PointerReplacementStatus.NOT_REPLACED
    )
    assert result.pointer_warning.replacement_status is expected_replacement
