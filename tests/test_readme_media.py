from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path
from typing import cast

import pytest

from scripts import verify_readme_media as auditor
from tools import render_readme_media as media

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


def _sources() -> dict[str, bytes]:
    return {path: (REPOSITORY_ROOT / path).read_bytes() for path in media.SOURCE_PATHS}


@lru_cache(maxsize=1)
def _cached_candidate() -> tuple[dict[str, bytes], dict[str, bytes]]:
    sources = _sources()
    return sources, media.render_media(sources)


def _candidate() -> tuple[dict[str, bytes], dict[str, bytes]]:
    sources, candidate = _cached_candidate()
    return dict(sources), dict(candidate)


def test_production_candidate_is_byte_deterministic_and_independently_audited() -> None:
    sources = _sources()

    first = media.render_media(sources)
    second = media.render_media(sources)

    assert first == second
    assert tuple(sorted(first)) == media.EXPECTED_OUTPUTS
    assert sum(map(len, first.values())) <= media.MAX_TOTAL_OUTPUT_BYTES
    report = auditor.verify_bytes(first, sources)
    assert report["status"] == "ok"
    assert report["width"] == 1200
    assert report["height"] == 700
    assert report["frame_count"] == 6


def test_manifest_binds_all_sources_bytes_pixels_and_semantic_frames() -> None:
    sources, outputs = _candidate()
    manifest = json.loads(outputs[media.MANIFEST_NAME])

    assert manifest["schema"] == media.MANIFEST_SCHEMA
    snapshot = json.loads(sources[media.SNAPSHOT_PATH])
    assert manifest["evidence_revision"] == snapshot["runtime_source"]["recorded_git_revision"]
    assert "checkout_revision" not in manifest
    assert manifest["claim_boundary"] == media.CLAIM_BOUNDARY
    assert manifest["disclaimer"] == media.DISCLAIMER
    assert [record["path"] for record in manifest["inputs"]] == list(media.SOURCE_PATHS)
    for record in manifest["inputs"]:
        path = cast(str, record["path"])
        assert record["bytes"] == len(sources[path])
        assert record["sha256"] == hashlib.sha256(sources[path]).hexdigest()

    records = {record["path"]: record for record in manifest["outputs"]}
    assert set(records) == {media.GIF_NAME, media.PNG_NAME}
    assert (
        records[media.PNG_NAME]["source_sha256"]
        == hashlib.sha256(sources[media.TRANSCRIPT_PATH]).hexdigest()
    )
    assert records[media.GIF_NAME]["frame_count"] == 6
    assert records[media.GIF_NAME]["playback"] == "once"
    assert [frame["stage"] for frame in records[media.GIF_NAME]["frames"]] == list(
        media.FRAME_STAGES
    )
    assert [frame["delay_cs"] for frame in records[media.GIF_NAME]["frames"]] == list(
        media.FRAME_DELAYS_CS
    )

    facts = [frame["facts"] for frame in records[media.GIF_NAME]["frames"]]
    assert facts[0]["file_fsync"]["transcript_events"] == 342
    assert facts[0]["rename"]["transcript_events"] == 343
    assert facts[1]["file_fsync"] == {
        "publisher_reaped": True,
        "publisher_returncode": -9,
        "publisher_signal": 9,
        "target_ack": False,
        "target_index": 341,
    }
    assert facts[1]["rename"]["target_index"] == 342
    assert facts[2]["file_fsync"]["candidate_installed"] is False
    assert facts[2]["rename"]["candidate_installed"] is True
    assert facts[3]["file_fsync"]["recovery_source"] == "current"
    assert facts[3]["rename"]["recovery_source"] == "stale"
    assert facts[4]["file_fsync"]["replayed_steps"] == 1
    assert facts[4]["rename"]["replayed_steps"] == 0
    assert facts[5]["file_fsync"] == {
        "exact_logits_match": True,
        "final_generation": 2,
        "final_global_step": 2,
        "final_world_size": 3,
    }
    assert facts[5]["rename"] == {
        "exact_logits_match": True,
        "final_generation": 3,
        "final_global_step": 3,
        "final_world_size": 3,
    }


def test_png_is_exact_indexed_raster_of_the_retained_transcript() -> None:
    sources, outputs = _candidate()
    parsed = auditor.parse_png(outputs[media.PNG_NAME])
    pixels = cast(bytes, parsed["pixels"])
    metadata = cast(dict[str, str], parsed["metadata"])

    assert parsed["width"] == media.WIDTH
    assert parsed["height"] == media.HEIGHT
    assert len(pixels) == media.WIDTH * media.HEIGHT
    assert metadata["Description"] == media.DISCLAIMER
    assert metadata["SourceSHA256"] == hashlib.sha256(sources[media.TRANSCRIPT_PATH]).hexdigest()
    assert sources[media.TRANSCRIPT_PATH] == media._expected_transcript(
        media._validate_sources(sources)
    )
    assert sources[media.TRANSCRIPT_PATH].decode("utf-8").splitlines()[0] == (
        "ShardLift verify-bundle · normalized exact-stdout fields"
    )


def test_gif_has_six_full_frames_once_only_and_exact_evidence_comments() -> None:
    sources, outputs = _candidate()
    parsed = auditor.parse_gif(outputs[media.GIF_NAME])
    frames = cast(list[bytes], parsed["frames"])
    comments = cast(list[bytes], parsed["comments"])
    snapshot = media._validate_sources(sources)
    facts = media._frame_facts(snapshot)

    assert parsed["width"] == media.WIDTH
    assert parsed["height"] == media.HEIGHT
    assert len(frames) == 6
    assert all(len(frame) == media.WIDTH * media.HEIGHT for frame in frames)
    assert parsed["delays"] == list(media.FRAME_DELAYS_CS)
    assert comments == [
        media.FRAME_COMMENT_PREFIX + media._canonical(cast(media.JSONValue, fact)) for fact in facts
    ]
    assert b"NETSCAPE" not in outputs[media.GIF_NAME]
    assert b"ANIMEXTS" not in outputs[media.GIF_NAME]


def test_visible_disclaimer_is_drawn_on_png_and_every_gif_frame(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sources = _sources()
    snapshot = media._validate_sources(sources)
    observed: list[str] = []

    def record_text(
        _pixels: bytearray,
        _x: int,
        _y: int,
        value: str,
        _color: int,
        *,
        scale: int = 2,
    ) -> None:
        assert scale in (1, 2, 3)
        observed.append(value)

    monkeypatch.setattr(media, "_text", record_text)
    media._render_png(sources[media.TRANSCRIPT_PATH])
    assert media.DISCLAIMER in observed
    observed.clear()

    facts = media._frame_facts(snapshot)
    runtime = cast(dict[str, object], snapshot["runtime_source"])
    revision = cast(str, runtime["recorded_git_revision"])
    for index, frame_facts in enumerate(facts):
        media._render_frame(index, frame_facts, revision)
        assert media.DISCLAIMER in observed
        observed.clear()


def test_rendered_facts_exclude_scores_timings_and_benchmark_claims() -> None:
    sources = _sources()
    snapshot = media._validate_sources(sources)
    encoded = media._canonical(cast(media.JSONValue, media._frame_facts(snapshot))).lower()

    assert b"accuracy" not in encoded
    assert b"loss" not in encoded
    assert b"timing" not in encoded
    assert b"latency" not in encoded
    assert b"throughput" not in encoded
    assert media.CLAIM_BOUNDARY["verification_scope"] == "structural"


@pytest.mark.parametrize(
    "path",
    (
        media.SNAPSHOT_PATH,
        media.FILE_FSYNC_CAPTURE_PATH,
        media.RENAME_CAPTURE_PATH,
        media.TRANSCRIPT_PATH,
        media.LEGACY_MANIFEST_PATH,
    ),
)
def test_semantic_source_mutation_is_rejected(path: str) -> None:
    sources = _sources()
    sources[path] = sources[path] + b"x"

    with pytest.raises(media.MediaError):
        media.render_media(sources)


def test_source_inventory_and_checkout_revision_fail_closed() -> None:
    sources = _sources()
    del sources[media.TRANSCRIPT_PATH]
    with pytest.raises(media.MediaError, match="inventory"):
        media.render_media(sources)

    sources = _sources()
    sources["unexpected.txt"] = b"unexpected"
    with pytest.raises(media.MediaError, match="inventory"):
        media.render_media(sources)

    with pytest.raises(media.MediaError, match="revision"):
        media.validate_checkout(Path("."), "abc")


def test_exact_glyph_inventory_covers_transcript_and_all_visible_frame_text() -> None:
    sources = _sources()
    transcript = sources[media.TRANSCRIPT_PATH].decode("utf-8")
    assert set(transcript) <= set(media.FONT) | {"\n"}

    snapshot = media._validate_sources(sources)
    for index, facts in enumerate(media._frame_facts(snapshot)):
        title, left, right = media._frame_lines(index, facts)
        visible = (
            f"{index + 1}/6 {title}",
            media.DISCLAIMER,
            "FILE-FSYNC BARRIER",
            "RENAME BARRIER",
            *left,
            *right,
        )
        assert set("".join(visible)) <= set(media.FONT)


def test_candidate_publication_is_closed_and_check_is_read_only(tmp_path: Path) -> None:
    sources, outputs = _candidate()
    destination = tmp_path / "candidate"

    media._write_candidate(destination, outputs)

    assert tuple(sorted(path.name for path in destination.iterdir())) == media.EXPECTED_OUTPUTS
    assert all(path.stat().st_mode & 0o777 == 0o644 for path in destination.iterdir())
    committed = {name: (destination / name).read_bytes() for name in media.EXPECTED_OUTPUTS}
    assert committed == outputs
    assert auditor.verify_bytes(committed, sources)["status"] == "ok"
    with pytest.raises(FileExistsError):
        media._write_candidate(destination, outputs)


def test_candidate_reader_rejects_unexpected_files_and_symlinks(tmp_path: Path) -> None:
    _sources_value, outputs = _candidate()
    destination = tmp_path / "candidate"
    media._write_candidate(destination, outputs)
    (destination / "unexpected.txt").write_text("unexpected", encoding="utf-8")

    with pytest.raises(media.MediaError, match="inventory"):
        media._read_media_directory(destination)

    (destination / "unexpected.txt").unlink()
    target = destination / media.PNG_NAME
    payload = target.read_bytes()
    target.unlink()
    external = tmp_path / "external.png"
    external.write_bytes(payload)
    target.symlink_to(external)
    with pytest.raises(media.MediaError):
        media._read_media_directory(destination)


def test_binary_byte_budgets_are_bounded() -> None:
    _sources_value, outputs = _candidate()

    assert len(outputs[media.PNG_NAME]) < 512 * 1024
    assert len(outputs[media.GIF_NAME]) < media.MAX_OUTPUT_BYTES
    assert len(outputs[media.MANIFEST_NAME]) < 32 * 1024
    assert sum(map(len, outputs.values())) < media.MAX_TOTAL_OUTPUT_BYTES
