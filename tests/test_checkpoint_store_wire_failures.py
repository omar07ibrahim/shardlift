from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path
from typing import Literal

import pytest
from helpers.checkpoint_fixture import (
    RUN_ID,
    initialize_store_root,
    install_candidate,
    make_chain,
    make_expectations,
)

import shardlift.checkpoint_store as checkpoint_store
from shardlift.checkpoint_authority import (
    CheckpointCandidate,
    CheckpointCorruptionError,
    CheckpointExpectations,
)
from shardlift.checkpoint_fs import DIRECTORY_MODE, REGULAR_FILE_MODE
from shardlift.checkpoint_schema import (
    COMMIT_MAX_BYTES,
    MANIFEST_MAX_BYTES,
    OBJECT_HEADER_MAX_BYTES,
    OBJECT_PAYLOAD_MAX_BYTES,
    CheckpointCommit,
    CheckpointManifest,
    CommitLocator,
    ManifestLocator,
    ObjectLocator,
    commit_sha256,
    decode_commit,
    decode_manifest,
    manifest_sha256,
    object_sha256,
)
from shardlift.checkpoint_store import CheckpointScanLimits, CheckpointStore
from shardlift.model_spec import ModelSpec

RecordKind = Literal["commit", "manifest", "object"]

_OBJECT_PREFIX_BYTES = 24
_OBJECT_FRAME_MAX_BYTES = _OBJECT_PREFIX_BYTES + OBJECT_HEADER_MAX_BYTES + OBJECT_PAYLOAD_MAX_BYTES


def _initialized_two_generation_store(
    tmp_path: Path,
) -> tuple[Path, CheckpointExpectations, CheckpointCandidate, CheckpointCandidate]:
    root_path = tmp_path / "checkpoint"
    initialize_store_root(root_path)
    expectations = make_expectations()
    genesis, head, _unused = make_chain(expectations)
    install_candidate(root_path, genesis)
    install_candidate(root_path, head)
    return root_path, expectations, genesis, head


def _recover(root_path: Path, expectations: CheckpointExpectations) -> object:
    with CheckpointStore.open(root_path) as store:
        return store.recover(
            expectations,
            limits=CheckpointScanLimits(),
            lock_timeout_seconds=0.0,
        )


def _write_exact(path: Path, data: bytes) -> None:
    descriptor = os.open(
        path,
        os.O_WRONLY | os.O_TRUNC | os.O_CLOEXEC,
        REGULAR_FILE_MODE,
    )
    try:
        os.fchmod(descriptor, REGULAR_FILE_MODE)
        view = memoryview(data)
        while view:
            written = os.write(descriptor, view)
            if written <= 0:
                raise OSError("test fixture write made no progress")
            view = view[written:]
    finally:
        os.close(descriptor)


def _create_exact(path: Path, data: bytes = b"x") -> None:
    descriptor = os.open(
        path,
        os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC,
        REGULAR_FILE_MODE,
    )
    try:
        os.fchmod(descriptor, REGULAR_FILE_MODE)
        view = memoryview(data)
        while view:
            written = os.write(descriptor, view)
            if written <= 0:
                raise OSError("test fixture write made no progress")
            view = view[written:]
    finally:
        os.close(descriptor)


def _resize_exact(path: Path, size: int) -> None:
    descriptor = os.open(
        path,
        os.O_WRONLY | os.O_TRUNC | os.O_CLOEXEC,
        REGULAR_FILE_MODE,
    )
    try:
        os.fchmod(descriptor, REGULAR_FILE_MODE)
        os.ftruncate(descriptor, size)
    finally:
        os.close(descriptor)


def _mkdir_exact(path: Path) -> None:
    path.mkdir(mode=DIRECTORY_MODE)
    path.chmod(DIRECTORY_MODE)


def _commit_path(root_path: Path, candidate: CheckpointCandidate) -> Path:
    locator = CommitLocator(
        generation=candidate.commit.generation,
        commit_sha256=commit_sha256(candidate.commit),
    )
    return root_path / "commits" / locator.filename


def _manifest_path(root_path: Path, candidate: CheckpointCandidate) -> Path:
    locator = ManifestLocator(
        generation=candidate.manifest.generation,
        manifest_sha256=manifest_sha256(candidate.manifest),
    )
    return root_path / "manifests" / locator.filename


def _object_path(root_path: Path, candidate: CheckpointCandidate) -> Path:
    locator = ObjectLocator(object_sha256=object_sha256(candidate.objects[0]))
    return root_path / "objects" / "sha256" / locator.fanout / locator.object_name


def _record_path(
    root_path: Path,
    candidate: CheckpointCandidate,
    record_kind: RecordKind,
) -> Path:
    if record_kind == "commit":
        return _commit_path(root_path, candidate)
    if record_kind == "manifest":
        return _manifest_path(root_path, candidate)
    return _object_path(root_path, candidate)


def test_reachable_object_with_invalid_prefix_does_not_fallback(tmp_path: Path) -> None:
    root_path, expectations, _genesis, head = _initialized_two_generation_store(tmp_path)
    object_path = _object_path(root_path, head)
    encoded = bytearray(object_path.read_bytes())
    encoded[0] ^= 0xFF
    _write_exact(object_path, bytes(encoded))

    with pytest.raises(CheckpointCorruptionError, match="invalid frame prefix"):
        _recover(root_path, expectations)


def test_reachable_object_with_valid_prefix_and_corrupt_digest_does_not_fallback(
    tmp_path: Path,
) -> None:
    root_path, expectations, _genesis, head = _initialized_two_generation_store(tmp_path)
    object_path = _object_path(root_path, head)
    encoded = bytearray(object_path.read_bytes())
    original_prefix = bytes(encoded[:_OBJECT_PREFIX_BYTES])
    encoded[-1] ^= 0x01
    assert bytes(encoded[:_OBJECT_PREFIX_BYTES]) == original_prefix
    _write_exact(object_path, bytes(encoded))

    with pytest.raises(CheckpointCorruptionError, match="failed verification"):
        _recover(root_path, expectations)


@pytest.mark.parametrize("mismatch", ("generation", "run_id"))
def test_decoded_commit_identity_mismatch_does_not_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mismatch: str,
) -> None:
    root_path, expectations, _genesis, head = _initialized_two_generation_store(tmp_path)
    real_decode_commit = decode_commit

    def decode_with_mismatched_identity(
        data: bytes,
        *,
        expected_sha256: str | None = None,
    ) -> CheckpointCommit:
        commit = real_decode_commit(data, expected_sha256=expected_sha256)
        if commit.generation != head.commit.generation:
            return commit
        if mismatch == "generation":
            return replace(commit, generation=commit.generation + 1)
        return replace(commit, run_id="f" * 64)

    monkeypatch.setattr(checkpoint_store, "decode_commit", decode_with_mismatched_identity)

    expected_message = "generation differs" if mismatch == "generation" else "run ID differs"
    with pytest.raises(CheckpointCorruptionError, match=expected_message):
        _recover(root_path, expectations)


def test_decoded_manifest_generation_mismatch_does_not_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root_path, expectations, _genesis, head = _initialized_two_generation_store(tmp_path)
    real_decode_manifest = decode_manifest

    def decode_with_mismatched_generation(
        data: bytes,
        *,
        model_spec: ModelSpec | None = None,
        expected_sha256: str | None = None,
    ) -> CheckpointManifest:
        manifest = real_decode_manifest(
            data,
            model_spec=model_spec,
            expected_sha256=expected_sha256,
        )
        if manifest.generation == head.manifest.generation:
            return replace(manifest, generation=manifest.generation + 1)
        return manifest

    monkeypatch.setattr(
        checkpoint_store,
        "decode_manifest",
        decode_with_mismatched_generation,
    )

    with pytest.raises(CheckpointCorruptionError, match="generation differs"):
        _recover(root_path, expectations)


@pytest.mark.parametrize(
    ("record_kind", "size"),
    (
        ("commit", 0),
        ("commit", COMMIT_MAX_BYTES + 1),
        ("manifest", 0),
        ("manifest", MANIFEST_MAX_BYTES + 1),
        ("object", 0),
        ("object", _OBJECT_FRAME_MAX_BYTES + 1),
    ),
)
def test_zero_and_oversize_reachable_records_do_not_fallback(
    tmp_path: Path,
    record_kind: RecordKind,
    size: int,
) -> None:
    root_path, expectations, _genesis, head = _initialized_two_generation_store(tmp_path)
    _resize_exact(_record_path(root_path, head, record_kind), size)

    with pytest.raises(CheckpointCorruptionError, match="byte budget"):
        _recover(root_path, expectations)


@pytest.mark.parametrize(
    ("namespace", "name"),
    (
        (
            "commits",
            f"{'0' * 19}x-{'a' * 64}.json",
        ),
        (
            "commits",
            f"09223372036854775808-{'a' * 64}.json",
        ),
        (
            "manifests",
            f"{0:020d}-{'A' * 64}.json",
        ),
    ),
)
def test_strict_commit_and_manifest_locator_errors_do_not_fallback(
    tmp_path: Path,
    namespace: str,
    name: str,
) -> None:
    root_path, expectations, _genesis, _head = _initialized_two_generation_store(tmp_path)
    _create_exact(root_path / namespace / name)

    with pytest.raises(CheckpointCorruptionError, match=r"name .* is invalid"):
        _recover(root_path, expectations)


@pytest.mark.parametrize("object_name", ("A" * 62, "a" * 61))
def test_strict_object_locator_errors_do_not_fallback(
    tmp_path: Path,
    object_name: str,
) -> None:
    root_path, expectations, _genesis, _head = _initialized_two_generation_store(tmp_path)
    fanout_path = root_path / "objects" / "sha256" / "aa"
    if not fanout_path.exists():
        _mkdir_exact(fanout_path)
    _create_exact(fanout_path / object_name)

    with pytest.raises(CheckpointCorruptionError, match=r"object name .* is invalid"):
        _recover(root_path, expectations)


@pytest.mark.parametrize(
    "name",
    (
        f"{'G' * 64}-{0:020d}-{'a' * 32}",
        f"{RUN_ID}-{'x' * 20}-{'a' * 32}",
        f"{RUN_ID}-09223372036854775808-{'a' * 32}",
        f"{RUN_ID}-{0:020d}-{'A' * 32}",
    ),
)
def test_invalid_staging_transaction_names_do_not_fallback(
    tmp_path: Path,
    name: str,
) -> None:
    root_path, expectations, _genesis, _head = _initialized_two_generation_store(tmp_path)
    _mkdir_exact(root_path / "staging" / name)

    message = "generation" if "09223372036854775808" in name else "name"
    with pytest.raises(CheckpointCorruptionError, match=f"staging entry {message}"):
        _recover(root_path, expectations)


@pytest.mark.parametrize(
    "name",
    (
        f"object-{'A' * 64}.tmp",
        f"object-{'a' * 63}.tmp",
        f"manifest-{'a' * 64}.tmp",
        f"commit-{'a' * 64}.json",
        f"unknown-{'a' * 64}.tmp",
    ),
)
def test_invalid_staged_file_names_do_not_fallback(tmp_path: Path, name: str) -> None:
    root_path, expectations, _genesis, _head = _initialized_two_generation_store(tmp_path)
    transaction = root_path / "staging" / f"{RUN_ID}-{1:020d}-{'a' * 32}"
    _mkdir_exact(transaction)
    _create_exact(transaction / name)

    with pytest.raises(CheckpointCorruptionError, match="staged file name"):
        _recover(root_path, expectations)
