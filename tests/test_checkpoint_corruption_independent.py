from __future__ import annotations

from pathlib import Path

import helpers.raw_checkpoint_wire_fixture as raw_fixture_module
import pytest
from helpers.raw_checkpoint_wire_fixture import CorruptionKind, install_raw_checkpoint

from shardlift.checkpoint_authority import (
    CheckpointCorruptionError,
    CheckpointExpectations,
    PointerStatus,
    RecoveryResult,
    VerifiedCheckpointHead,
)
from shardlift.checkpoint_store import CheckpointScanLimits, CheckpointStore


def _recover(root_path: Path, expectations: CheckpointExpectations) -> RecoveryResult:
    with CheckpointStore.open(root_path) as store:
        return store.recover(
            expectations,
            limits=CheckpointScanLimits(),
            lock_timeout_seconds=0.0,
        )


def test_raw_fixture_has_no_checkpoint_codec_or_canonical_encoder_dependency() -> None:
    helper_path_text = raw_fixture_module.__file__
    assert helper_path_text is not None
    source = Path(helper_path_text).read_text(encoding="utf-8")
    forbidden_modules = (
        "shardlift." + "checkpoint_schema",
        "shardlift." + "canonical",
    )
    forbidden_functions = (
        "encode_" + "object_frame",
        "encode_" + "manifest",
        "encode_" + "commit",
        "encode_" + "latest",
        "encode_" + "canonical_json",
    )

    assert all(name not in source for name in (*forbidden_modules, *forbidden_functions))


def test_independent_raw_control_checkpoint_recovers(tmp_path: Path) -> None:
    fixture = install_raw_checkpoint(tmp_path / "checkpoint")

    result = _recover(fixture.root_path, fixture.expectations)

    assert type(result) is VerifiedCheckpointHead
    assert result.head.generation == 0
    assert len(result.chain) == 1
    assert result.pointer_status is PointerStatus.CURRENT
    assert result.latest is not None
    assert result.latest.commit_sha256 == fixture.commit_sha256
    assert result.latest.manifest_sha256 == fixture.manifest_sha256
    assert len(result.object_state.model_chunks) == 28
    assert len(result.object_state.optimizer_states) == 28


@pytest.mark.parametrize(
    ("corruption", "message"),
    (
        ("object", r"object [0-9a-f]{64} failed verification"),
        ("manifest", r"reachable manifest .* failed verification"),
        ("commit", "candidate commit does not bind its locally validated manifest"),
        ("latest", "LATEST identifies no commit in the selected authority"),
    ),
)
def test_recovery_rejects_independently_encoded_corruption(
    tmp_path: Path,
    corruption: CorruptionKind,
    message: str,
) -> None:
    fixture = install_raw_checkpoint(
        tmp_path / "checkpoint",
        corruption=corruption,
    )

    with pytest.raises(CheckpointCorruptionError, match=message):
        _recover(fixture.root_path, fixture.expectations)
