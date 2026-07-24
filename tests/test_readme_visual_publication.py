from __future__ import annotations

import fcntl
import os
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest

from tools import render_readme_visuals as visuals


def _configure_publication_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[Path, Path]:
    visual_root = tmp_path / "repository" / "docs" / "visuals"
    visual_root.parent.mkdir(parents=True)
    evidence_directory = visual_root / "evidence"
    generated_directory = visual_root / "generated"
    monkeypatch.setattr(visuals, "EVIDENCE_DIRECTORY", evidence_directory)
    monkeypatch.setattr(visuals, "GENERATED_DIRECTORY", generated_directory)
    return evidence_directory, generated_directory


def _configure_synthetic_capture(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[visuals.VisualEvidence, dict[str, bytes], dict[str, bytes]]:
    evidence_files = {
        name: f"evidence:{name}\n".encode() for name in visuals.EXPECTED_EVIDENCE_FILES
    }
    outputs = {
        name: f"generated:{name}\n".encode()
        for name in (*visuals.SVG_FILENAMES, *visuals.TEXT_FILENAMES)
    }
    fake_evidence = cast(visuals.VisualEvidence, SimpleNamespace(runs=()))

    def accept_evidence(_evidence: visuals.VisualEvidence) -> None:
        return

    def evidence_file_bytes(
        _evidence: visuals.VisualEvidence,
        _captures: dict[str, bytes],
    ) -> dict[str, bytes]:
        return evidence_files

    def render_outputs(_evidence: visuals.VisualEvidence) -> dict[str, bytes]:
        return outputs

    def manifest_bytes(
        _evidence_bytes: bytes,
        _evidence: visuals.VisualEvidence,
        _outputs: dict[str, bytes],
    ) -> bytes:
        return b"manifest:final-marker\n"

    def accept_outputs(_outputs: dict[str, bytes]) -> None:
        return

    monkeypatch.setattr(visuals, "validate_evidence", accept_evidence)
    monkeypatch.setattr(visuals, "_evidence_file_bytes", evidence_file_bytes)
    monkeypatch.setattr(visuals, "render_outputs", render_outputs)
    monkeypatch.setattr(visuals, "_manifest_bytes", manifest_bytes)
    monkeypatch.setattr(visuals, "validate_generated_outputs", accept_outputs)
    return fake_evidence, evidence_files, outputs


def test_regular_reader_rejects_path_replacement_during_read(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = tmp_path / "target.bin"
    replacement = tmp_path / "replacement.bin"
    target.write_bytes(b"a" * (96 * 1024))
    replacement.write_bytes(b"b" * (96 * 1024))
    original_read = os.read
    replaced = False

    def replace_after_first_read(descriptor: int, count: int) -> bytes:
        nonlocal replaced
        chunk = original_read(descriptor, count)
        if chunk and not replaced:
            replaced = True
            os.replace(replacement, target)
        return chunk

    monkeypatch.setattr(os, "read", replace_after_first_read)

    with pytest.raises(visuals.VisualEvidenceError, match="changed while being read"):
        visuals._regular_bytes(
            target,
            label="raced input",
            maximum_bytes=128 * 1024,
        )


def test_atomic_writer_replaces_symlink_without_touching_its_target(tmp_path: Path) -> None:
    external = tmp_path / "external.txt"
    external.write_bytes(b"must remain private")
    publication = tmp_path / "published.txt"
    publication.symlink_to(external)

    visuals._atomic_write(publication, b"safe published bytes")

    assert not publication.is_symlink()
    assert publication.read_bytes() == b"safe published bytes"
    assert external.read_bytes() == b"must remain private"


def test_staged_file_revalidation_detects_pathname_inode_replacement(
    tmp_path: Path,
) -> None:
    directory = tmp_path / "generated"
    directory.mkdir()
    staged = directory / ".artifact.tmp"
    replacement = directory / "replacement.tmp"
    staged.write_bytes(b"first")
    replacement.write_bytes(b"other")
    directory_fd = os.open(
        directory,
        os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC | os.O_NOFOLLOW,
    )
    staged_fd = os.open(
        staged.name,
        os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW,
        dir_fd=directory_fd,
    )
    try:
        os.replace(
            replacement.name,
            staged.name,
            src_dir_fd=directory_fd,
            dst_dir_fd=directory_fd,
        )
        with pytest.raises(
            visuals.VisualEvidenceError,
            match="pathname changed during publication",
        ):
            visuals._revalidate_regular_entry(
                directory_fd,
                staged.name,
                staged_fd,
                label="staged artifact",
                expected_size=5,
            )
    finally:
        os.close(staged_fd)
        os.close(directory_fd)


def test_prepare_directory_rejects_allowed_name_when_it_is_a_symlink(
    tmp_path: Path,
) -> None:
    directory = tmp_path / "generated"
    directory.mkdir()
    external = tmp_path / "external.txt"
    external.write_bytes(b"external")
    (directory / "artifact.svg").symlink_to(external)

    with pytest.raises(visuals.VisualEvidenceError, match="must be a regular file"):
        visuals._prepare_directory(directory, allowed=("artifact.svg",))


def test_capture_locks_exclusively_and_publishes_manifest_last(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    evidence_directory, generated_directory = _configure_publication_paths(
        tmp_path,
        monkeypatch,
    )
    evidence, evidence_files, outputs = _configure_synthetic_capture(monkeypatch)
    write_order: list[str] = []
    lock_operations: list[int] = []
    original_atomic_write = visuals._atomic_write_at
    original_flock = fcntl.flock

    def record_write(directory_fd: int, name: str, data: bytes) -> None:
        write_order.append(name)
        original_atomic_write(directory_fd, name, data)

    def record_lock(descriptor: int, operation: int) -> None:
        lock_operations.append(operation)
        original_flock(descriptor, operation)

    monkeypatch.setattr(visuals, "_atomic_write_at", record_write)
    monkeypatch.setattr(fcntl, "flock", record_lock)

    visuals.write_capture(evidence, {})

    assert write_order[-1] == visuals.MANIFEST_FILENAME
    assert write_order.count(visuals.MANIFEST_FILENAME) == 1
    assert lock_operations == [fcntl.LOCK_EX, fcntl.LOCK_UN]
    for name, expected in evidence_files.items():
        assert (evidence_directory / name).read_bytes() == expected
    for name, expected in outputs.items():
        assert (generated_directory / name).read_bytes() == expected
    assert (generated_directory / visuals.MANIFEST_FILENAME).read_bytes() == (
        b"manifest:final-marker\n"
    )


def test_failed_republication_removes_previous_manifest_marker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _evidence_directory, generated_directory = _configure_publication_paths(
        tmp_path,
        monkeypatch,
    )
    evidence, _evidence_files, outputs = _configure_synthetic_capture(monkeypatch)
    visuals.write_capture(evidence, {})
    assert (generated_directory / visuals.MANIFEST_FILENAME).is_file()

    original_atomic_write = visuals._atomic_write_at
    failed_name = sorted(outputs)[1]

    def fail_during_output_write(directory_fd: int, name: str, data: bytes) -> None:
        if name == failed_name:
            raise OSError("synthetic interrupted publication")
        original_atomic_write(directory_fd, name, data)

    monkeypatch.setattr(visuals, "_atomic_write_at", fail_during_output_write)

    with pytest.raises(OSError, match="synthetic interrupted publication"):
        visuals.write_capture(evidence, {})

    assert not (generated_directory / visuals.MANIFEST_FILENAME).exists()
    with pytest.raises(visuals.VisualEvidenceError, match="stale or unexpected inventory"):
        visuals._load_evidence()


def test_cooperative_reader_waits_for_active_publication_lock(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _evidence_directory, _generated_directory = _configure_publication_paths(
        tmp_path,
        monkeypatch,
    )
    evidence, _evidence_files, _outputs = _configure_synthetic_capture(monkeypatch)
    visuals.write_capture(evidence, {})
    expected_result: tuple[visuals.VisualEvidence, bytes, dict[str, bytes]] = (
        evidence,
        b"synthetic snapshot\n",
        {},
    )
    results: list[tuple[visuals.VisualEvidence, bytes, dict[str, bytes]]] = []
    failures: list[BaseException] = []
    started = threading.Event()
    finished = threading.Event()

    def load_evidence_at(
        _evidence_fd: int,
    ) -> tuple[visuals.VisualEvidence, bytes, dict[str, bytes]]:
        return expected_result

    def read_committed_evidence() -> None:
        started.set()
        try:
            results.append(visuals._load_evidence())
        except BaseException as error:
            failures.append(error)
        finally:
            finished.set()

    monkeypatch.setattr(visuals, "_load_evidence_at", load_evidence_at)

    with visuals._exclusive_publication_lock(create=False):
        reader = threading.Thread(target=read_committed_evidence)
        reader.start()
        assert started.wait(timeout=1.0)
        assert not finished.wait(timeout=0.1)

    assert finished.wait(timeout=2.0)
    reader.join(timeout=1.0)
    assert not reader.is_alive()
    assert failures == []
    assert results == [expected_result]
