from __future__ import annotations

import binascii
import json
import struct
from functools import lru_cache
from pathlib import Path

import pytest

from scripts import verify_readme_media as auditor
from tools import render_readme_media as media

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


def _sources() -> dict[str, bytes]:
    return {path: (REPOSITORY_ROOT / path).read_bytes() for path in auditor.SOURCE_PATHS}


@lru_cache(maxsize=1)
def _cached_candidate() -> tuple[dict[str, bytes], dict[str, bytes]]:
    sources = _sources()
    return sources, media.render_media(sources)


def _candidate() -> tuple[dict[str, bytes], dict[str, bytes]]:
    sources, candidate = _cached_candidate()
    return dict(sources), dict(candidate)


def _canonical(value: object) -> bytes:
    return (
        json.dumps(value, ensure_ascii=True, separators=(",", ":"), sort_keys=True).encode() + b"\n"
    )


def _replace_png_chunk(data: bytes, kind: bytes, replacement: bytes) -> bytes:
    position = 8
    output = bytearray(data[:8])
    replaced = False
    while position < len(data):
        length = struct.unpack_from(">I", data, position)[0]
        chunk_kind = data[position + 4 : position + 8]
        payload = data[position + 8 : position + 8 + length]
        position += 12 + length
        if chunk_kind == kind and not replaced:
            payload = replacement
            replaced = True
        output.extend(struct.pack(">I", len(payload)))
        output.extend(chunk_kind)
        output.extend(payload)
        output.extend(struct.pack(">I", binascii.crc32(chunk_kind + payload) & 0xFFFFFFFF))
    assert replaced
    return bytes(output)


def _first_image_offset(data: bytes) -> int:
    marker = b"\x2c\x00\x00\x00\x00\xb0\x04\xbc\x02"
    offset = data.find(marker)
    assert offset > 0
    return offset


def test_auditor_is_independent_of_renderer_imports() -> None:
    source = (REPOSITORY_ROOT / auditor.AUDITOR_PATH).read_text(encoding="utf-8")

    assert "from tools" not in source
    assert "import tools" not in source


def test_exact_candidate_passes_independent_byte_and_pixel_audit() -> None:
    sources, candidate = _candidate()

    report = auditor.verify_bytes(candidate, sources)

    snapshot = json.loads(sources[auditor.SNAPSHOT_PATH])
    assert report == {
        "evidence_revision": snapshot["runtime_source"]["recorded_git_revision"],
        "frame_count": 6,
        "gif_sha256": auditor._sha256(candidate[media.GIF_NAME]),
        "height": 700,
        "manifest_sha256": auditor._sha256(candidate[media.MANIFEST_NAME]),
        "png_sha256": auditor._sha256(candidate[media.PNG_NAME]),
        "status": "ok",
        "width": 1200,
    }


@pytest.mark.parametrize("name", auditor.EXPECTED_MEDIA_FILES)
def test_any_candidate_artifact_bit_flip_is_rejected(name: str) -> None:
    sources, candidate = _candidate()
    damaged = bytearray(candidate[name])
    damaged[len(damaged) // 2] ^= 1
    candidate[name] = bytes(damaged)

    with pytest.raises(auditor.AuditError):
        auditor.verify_bytes(candidate, sources)


@pytest.mark.parametrize("name", (auditor.GIF_NAME, auditor.PNG_NAME))
def test_modified_binary_is_rejected_after_manifest_hash_recomputation(name: str) -> None:
    sources, candidate = _candidate()
    damaged = bytearray(candidate[name])
    damaged[len(damaged) // 2] ^= 1
    candidate[name] = bytes(damaged)

    manifest = json.loads(candidate[auditor.MANIFEST_NAME])
    record = next(item for item in manifest["outputs"] if item["path"] == name)
    record["bytes"] = len(candidate[name])
    record["sha256"] = auditor._sha256(candidate[name])
    candidate[auditor.MANIFEST_NAME] = _canonical(manifest)

    with pytest.raises(auditor.AuditError, match="production build"):
        auditor.verify_bytes(candidate, sources)


def test_png_crc_trailing_bytes_and_dimensions_fail_closed() -> None:
    _sources_value, candidate = _candidate()
    png = candidate[media.PNG_NAME]

    damaged_crc = bytearray(png)
    damaged_crc[40] ^= 1
    with pytest.raises(auditor.AuditError, match="CRC"):
        auditor.parse_png(bytes(damaged_crc))

    with pytest.raises(auditor.AuditError, match="trailing"):
        auditor.parse_png(png + b"x")

    ihdr = struct.pack(">IIBBBBB", 1199, 700, 4, 3, 0, 0, 0)
    with pytest.raises(auditor.AuditError, match="IHDR"):
        auditor.parse_png(_replace_png_chunk(png, b"IHDR", ihdr))


def test_png_stored_deflate_bounds_and_adler_are_enforced() -> None:
    _sources_value, candidate = _candidate()
    png = candidate[media.PNG_NAME]
    position = 8
    idat = b""
    while position < len(png):
        length = struct.unpack_from(">I", png, position)[0]
        kind = png[position + 4 : position + 8]
        payload = png[position + 8 : position + 8 + length]
        position += 12 + length
        if kind == b"IDAT":
            idat = payload
            break
    assert idat.startswith(b"\x78\x01")

    wrong_header = b"\x78\x9c" + idat[2:]
    with pytest.raises(auditor.AuditError, match="stored"):
        auditor.parse_png(_replace_png_chunk(png, b"IDAT", wrong_header))

    wrong_adler = idat[:-1] + bytes((idat[-1] ^ 1,))
    with pytest.raises(auditor.AuditError, match="Adler"):
        auditor.parse_png(_replace_png_chunk(png, b"IDAT", wrong_adler))


def test_gif_rejects_truncation_looping_local_palettes_and_bad_lzw_size() -> None:
    _sources_value, candidate = _candidate()
    gif = candidate[media.GIF_NAME]

    with pytest.raises(auditor.AuditError, match="trailer"):
        auditor.parse_gif(gif[:-1])

    loop_extension = b"\x21\xff\x0bNETSCAPE2.0\x03\x01\x00\x00\x00"
    with pytest.raises(auditor.AuditError, match="unsupported extension"):
        auditor.parse_gif(gif[:61] + loop_extension + gif[61:])

    offset = _first_image_offset(gif)
    local_palette = bytearray(gif)
    local_palette[offset + 9] = 0x80
    with pytest.raises(auditor.AuditError, match="descriptor"):
        auditor.parse_gif(bytes(local_palette))

    bad_minimum = bytearray(gif)
    bad_minimum[offset + 10] = 3
    with pytest.raises(auditor.AuditError, match="minimum"):
        auditor.parse_gif(bytes(bad_minimum))


def test_lzw_round_trip_covers_growth_resets_and_long_flat_runs() -> None:
    patterns = (
        bytes(range(16)) * 100,
        bytes([0]) * (auditor.WIDTH * 2),
        bytes((index * 7) % 16 for index in range(20000)),
    )
    for pattern in patterns:
        encoded = media._lzw_encode(pattern)
        assert encoded[0] == 4
        compressed, end = auditor._read_subblocks(encoded, 1)
        assert end == len(encoded)
        assert auditor._lzw_decode(compressed, 4, len(pattern)) == pattern


def test_manifest_duplicate_keys_inventory_and_hash_drift_are_rejected() -> None:
    sources, candidate = _candidate()

    candidate[auditor.MANIFEST_NAME] = b'{"schema":"a","schema":"b"}\n'
    with pytest.raises(auditor.AuditError, match="duplicate"):
        auditor.verify_bytes(candidate, sources)

    sources, candidate = _candidate()
    manifest = json.loads(candidate[auditor.MANIFEST_NAME])
    manifest["outputs"][0]["bytes"] += 1
    candidate[auditor.MANIFEST_NAME] = _canonical(manifest)
    with pytest.raises(auditor.AuditError, match="output binding"):
        auditor.verify_bytes(candidate, sources)

    sources, candidate = _candidate()
    del candidate[auditor.PNG_NAME]
    with pytest.raises(auditor.AuditError, match="inventory"):
        auditor.verify_bytes(candidate, sources)

    sources, candidate = _candidate()
    candidate["unexpected.bin"] = b"x"
    with pytest.raises(auditor.AuditError, match="inventory"):
        auditor.verify_bytes(candidate, sources)


def test_frame_reordering_fact_drift_and_pixel_hash_drift_are_rejected() -> None:
    sources, candidate = _candidate()
    manifest = json.loads(candidate[auditor.MANIFEST_NAME])
    frames = manifest["outputs"][0]["frames"]
    frames[0], frames[1] = frames[1], frames[0]
    candidate[auditor.MANIFEST_NAME] = _canonical(manifest)
    with pytest.raises(auditor.AuditError):
        auditor.verify_bytes(candidate, sources)

    sources, candidate = _candidate()
    manifest = json.loads(candidate[auditor.MANIFEST_NAME])
    manifest["outputs"][0]["frames"][0]["facts"]["file_fsync"]["transcript_events"] = 999
    candidate[auditor.MANIFEST_NAME] = _canonical(manifest)
    with pytest.raises(auditor.AuditError, match=r"comment|binding"):
        auditor.verify_bytes(candidate, sources)

    sources, candidate = _candidate()
    manifest = json.loads(candidate[auditor.MANIFEST_NAME])
    manifest["outputs"][1]["rgb_sha256"] = "0" * 64
    candidate[auditor.MANIFEST_NAME] = _canonical(manifest)
    with pytest.raises(auditor.AuditError, match="pixel"):
        auditor.verify_bytes(candidate, sources)


@pytest.mark.parametrize(
    "path",
    (
        auditor.SNAPSHOT_PATH,
        auditor.FILE_FSYNC_CAPTURE_PATH,
        auditor.RENAME_CAPTURE_PATH,
        auditor.TRANSCRIPT_PATH,
        auditor.LEGACY_MANIFEST_PATH,
    ),
)
def test_source_semantic_drift_is_rejected(path: str) -> None:
    sources, candidate = _candidate()
    sources[path] += b"x"

    with pytest.raises(auditor.AuditError):
        auditor.verify_bytes(candidate, sources)


def test_directory_loader_rejects_symlinks_and_unexpected_inventory(tmp_path: Path) -> None:
    _sources_value, candidate = _candidate()
    directory = tmp_path / "media"
    directory.mkdir()
    for name, body in candidate.items():
        (directory / name).write_bytes(body)
    (directory / "unexpected").write_bytes(b"x")
    with pytest.raises(auditor.AuditError, match="inventory"):
        auditor.load_media(directory)

    (directory / "unexpected").unlink()
    png = directory / auditor.PNG_NAME
    payload = png.read_bytes()
    png.unlink()
    external = tmp_path / "outside.png"
    external.write_bytes(payload)
    png.symlink_to(external)
    with pytest.raises((auditor.AuditError, OSError)):
        auditor.load_media(directory)


@pytest.mark.parametrize(
    "payload",
    (
        b"",
        b"GIF89a",
        b"\x89PNG\r\n\x1a\n",
        b"\x89PNG\r\n\x1a\n" + struct.pack(">I", 2**31),
    ),
)
def test_bounded_parsers_reject_truncated_or_oversized_structures(payload: bytes) -> None:
    if payload.startswith(b"GIF"):
        with pytest.raises(auditor.AuditError):
            auditor.parse_gif(payload)
    else:
        with pytest.raises(auditor.AuditError):
            auditor.parse_png(payload)
