from __future__ import annotations

import argparse
import binascii
import hashlib
import json
import os
import re
import stat
import struct
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Final, TypeAlias, cast

WIDTH: Final = 1200
HEIGHT: Final = 700
PNG_NAME: Final = "terminal-transcript.png"
GIF_NAME: Final = "crash-recovery-workflow.gif"
MANIFEST_NAME: Final = "manifest.sha256.json"
EXPECTED_OUTPUTS: Final = (GIF_NAME, MANIFEST_NAME, PNG_NAME)
MANIFEST_SCHEMA: Final = "shardlift.readme-media-manifest.v1"
SNAPSHOT_SCHEMA: Final = "shardlift.local-visual-evidence.v1"
SUMMARY_SCHEMA: Final = "shardlift.verify-bundle.summary.v1"
DISCLAIMER: Final = "EVIDENCE-DERIVED | NOT OS CAPTURE | NOT BENCHMARK"
FRAME_COMMENT_PREFIX: Final = b"SHARDLIFT-FRAME-V1\x00"
MAX_SOURCE_BYTES: Final = 512 * 1024
MAX_OUTPUT_BYTES: Final = 2 * 1024 * 1024
MAX_TOTAL_OUTPUT_BYTES: Final = 3 * 1024 * 1024
MAX_LINES: Final = 24
MAX_COLUMNS: Final = 79
LOWER_GIT_SHA: Final = re.compile(r"^[0-9a-f]{40}$")
LOWER_SHA256: Final = re.compile(r"^[0-9a-f]{64}$")

SNAPSHOT_PATH: Final = "docs/visuals/evidence/local-capture.json"
FILE_FSYNC_CAPTURE_PATH: Final = "docs/visuals/evidence/commit-after-file-fsync.verify.json"
RENAME_CAPTURE_PATH: Final = "docs/visuals/evidence/commit-after-rename.verify.json"
TRANSCRIPT_PATH: Final = "docs/visuals/generated/terminal-transcript.txt"
LEGACY_MANIFEST_PATH: Final = "docs/visuals/generated/manifest.sha256.json"
GENERATOR_PATH: Final = "tools/render_readme_media.py"
AUDITOR_PATH: Final = "scripts/verify_readme_media.py"
SOURCE_PATHS: Final = tuple(
    sorted(
        (
            AUDITOR_PATH,
            FILE_FSYNC_CAPTURE_PATH,
            GENERATOR_PATH,
            LEGACY_MANIFEST_PATH,
            RENAME_CAPTURE_PATH,
            SNAPSHOT_PATH,
            TRANSCRIPT_PATH,
        )
    )
)

CLAIM_BOUNDARY: Final[dict[str, str | bool]] = {
    "authenticity": "not-established",
    "canonical_release_evidence": False,
    "evidence_class": "local-retained-two-barrier",
    "freshness": "not-established",
    "ml_provenance": "not-recomputed",
    "package_provenance": "not-established",
    "rollback_resistance": "not-established",
    "verification_scope": "structural",
}

PALETTE: Final[tuple[tuple[int, int, int], ...]] = (
    (7, 17, 31),
    (15, 27, 45),
    (19, 34, 56),
    (51, 65, 85),
    (231, 238, 249),
    (159, 176, 199),
    (94, 234, 212),
    (96, 165, 250),
    (167, 139, 250),
    (52, 211, 153),
    (251, 191, 36),
    (251, 113, 133),
    (30, 41, 59),
    (71, 85, 105),
    (203, 213, 225),
    (2, 6, 23),
)
BACKGROUND: Final = 0
PANEL: Final = 1
PANEL_ALT: Final = 2
LINE: Final = 3
TEXT: Final = 4
MUTED: Final = 5
CYAN: Final = 6
BLUE: Final = 7
PURPLE: Final = 8
GREEN: Final = 9
AMBER: Final = 10
RED: Final = 11

FRAME_STAGES: Final = (
    "retained-runs",
    "sigkill-observed",
    "commit-installation",
    "recovery-selection",
    "continuation",
    "reshard-final",
)
FRAME_DELAYS_CS: Final = (140, 140, 140, 160, 160, 300)

_FONT_SOURCE: Final = """
32 00000000000000
33 04040404040004
44 00000000000408
45 0000000e000000
46 00000000000004
47 01020408100000
48 0e11131519110e
49 040c040404040e
50 0e11010204081f
51 1e01010601111e
52 02060a121f0202
53 1f101e0101110e
54 0608101e11110e
55 1f010204080808
56 0e11110e11110e
57 0e11110f01020c
58 00040000040000
59 00040000040408
60 02040810080402
61 001f001f000000
62 08040201020408
63 0e110204040004
65 0e11111f111111
66 1e11111e11111e
67 0f10101010100f
68 1e11111111111e
69 1f10101e10101f
70 1f10101e101010
71 0f10101711110f
72 1111111f111111
73 0e04040404040e
74 0702020212120c
75 11121418141211
76 1010101010101f
77 111b1515111111
78 11191915131311
79 0e11111111110e
80 1e11111e101010
81 0e11111115120d
82 1e11111e141211
83 0f10100e01011e
84 1f040404040404
85 1111111111110e
86 11111111110a04
87 11111115151b11
88 11110a040a1111
89 11110a04040404
90 1f01020408101f
91 0e08080808080e
92 10080402010000
93 0e02020202020e
95 0000000000001f
97 00000e011f111f
98 10101e1111111e
99 00000f1010100f
100 01010f1111110f
101 00000e111f100f
102 0609081c080808
103 000f11110f011e
104 10101e11111111
105 04000c0404040e
106 0200060202120c
107 10101214181211
108 0c04040404040e
109 00001a15151515
110 00001e11111111
111 00000e1111110e
112 00001e111e1010
113 00000f110f0101
114 00001619101010
115 00000f100e011e
116 08081c08080906
117 0000111111110f
118 00001111110a04
119 0000111515150a
120 0000110a040a11
121 000011110f011e
122 00001f0204081f
124 04040404040404
183 00000004000000
"""


JSONScalar: TypeAlias = bool | int | str | None
JSONValue: TypeAlias = JSONScalar | list["JSONValue"] | dict[str, "JSONValue"]


class MediaError(RuntimeError):
    """Raised when deterministic README media cannot be trusted."""


def _font() -> dict[str, tuple[int, ...]]:
    result: dict[str, tuple[int, ...]] = {}
    for line in _FONT_SOURCE.strip().splitlines():
        raw_codepoint, encoded = line.split()
        if len(encoded) != 14:
            raise MediaError("embedded glyph has an invalid row count")
        rows = tuple(int(encoded[index : index + 2], 16) for index in range(0, 14, 2))
        if any(row > 0x1F for row in rows):
            raise MediaError("embedded glyph exceeds five columns")
        result[chr(int(raw_codepoint))] = rows
    return result


FONT: Final = _font()


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canonical(value: JSONValue) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


def _reject_duplicate_keys(pairs: list[tuple[str, JSONValue]]) -> dict[str, JSONValue]:
    result: dict[str, JSONValue] = {}
    for key, value in pairs:
        if key in result:
            raise MediaError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _json(data: bytes, *, label: str) -> dict[str, JSONValue]:
    if not data or len(data) > MAX_SOURCE_BYTES or not data.endswith(b"\n"):
        raise MediaError(f"{label} violates its canonical byte contract")
    try:
        value = json.loads(data, object_pairs_hook=_reject_duplicate_keys)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise MediaError(f"{label} is not valid JSON") from error
    if not isinstance(value, dict) or _canonical(cast(JSONValue, value)) + b"\n" != data:
        raise MediaError(f"{label} is not canonical JSON")
    return cast(dict[str, JSONValue], value)


def _dict(value: JSONValue, *, label: str) -> dict[str, JSONValue]:
    if not isinstance(value, dict):
        raise MediaError(f"{label} must be an object")
    return value


def _list(value: JSONValue, *, label: str) -> list[JSONValue]:
    if not isinstance(value, list):
        raise MediaError(f"{label} must be an array")
    return value


def _str(value: JSONValue, *, label: str) -> str:
    if not isinstance(value, str):
        raise MediaError(f"{label} must be a string")
    return value


def _int(value: JSONValue, *, label: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise MediaError(f"{label} must be an integer")
    return value


def _bool(value: JSONValue, *, label: str) -> bool:
    if not isinstance(value, bool):
        raise MediaError(f"{label} must be a boolean")
    return value


def _checkpoint(run: dict[str, JSONValue], stage: str) -> dict[str, JSONValue]:
    checkpoints = _dict(run["checkpoints"], label="run checkpoints")
    lineage = _list(checkpoints["lineage"], label="checkpoint lineage")
    matches = [
        _dict(item, label="checkpoint")
        for item in lineage
        if _dict(item, label="checkpoint").get("stage") == stage
    ]
    if len(matches) != 1:
        raise MediaError(f"checkpoint stage {stage} is not unique")
    return matches[0]


def _expected_transcript(snapshot: dict[str, JSONValue]) -> bytes:
    runs = _list(snapshot["runs"], label="retained runs")
    lines = [
        "ShardLift verify-bundle · normalized exact-stdout fields",
        "scope=structural authenticity=not-established freshness=not-established",
    ]
    for raw_run in runs:
        run = _dict(raw_run, label="retained run")
        final = _checkpoint(run, "final")
        lines.extend(
            (
                "",
                f"[{_str(run['id'], label='run id')}]",
                "command=shardlift verify-bundle --bundle-directory <private-run>",
                "status=ok",
                f"barrier={_str(run['barrier'], label='barrier')}",
                (
                    "candidate_installed="
                    f"{str(_bool(_dict(run['checkpoints'], label='checkpoints')['candidate_installed'], label='candidate installed')).lower()}"
                ),
                (
                    "recovery_source="
                    f"{_str(_dict(run['checkpoints'], label='checkpoints')['recovery_source'], label='recovery source')}"
                ),
                (
                    "replayed_steps="
                    f"{_int(_dict(run['checkpoints'], label='checkpoints')['replayed_steps'], label='replayed steps')}"
                ),
                (
                    f"final=generation:{_int(final['generation'], label='final generation')},"
                    f"global_step:{_int(final['global_step'], label='final step')},"
                    f"world_size:{_int(final['world_size'], label='final world size')}"
                ),
                (
                    "exact_logits_match="
                    f"{str(_bool(_dict(run['evaluation'], label='evaluation')['exact_logits_match'], label='exact logits')).lower()}"
                ),
                f"capture_sha256={_str(run['cli_capture_sha256'], label='capture digest')}",
            )
        )
    return ("\n".join(lines) + "\n").encode("utf-8")


def _validate_sources(sources: Mapping[str, bytes]) -> dict[str, JSONValue]:
    if tuple(sorted(sources)) != SOURCE_PATHS:
        raise MediaError("source inventory is not closed")
    for path, body in sources.items():
        if not body or len(body) > MAX_SOURCE_BYTES:
            raise MediaError(f"source {path} exceeds its byte budget")

    snapshot = _json(sources[SNAPSHOT_PATH], label="retained evidence snapshot")
    if snapshot.get("schema") != SNAPSHOT_SCHEMA:
        raise MediaError("retained evidence schema differs")
    claim = _dict(snapshot.get("claim_boundary"), label="claim boundary")
    if claim != CLAIM_BOUNDARY:
        raise MediaError("claim boundary differs")

    runs = _list(snapshot.get("runs"), label="retained runs")
    if [_str(_dict(item, label="retained run").get("id"), label="run id") for item in runs] != [
        "file-fsync",
        "rename",
    ]:
        raise MediaError("retained run order differs")

    capture_paths = (FILE_FSYNC_CAPTURE_PATH, RENAME_CAPTURE_PATH)
    for raw_run, path in zip(runs, capture_paths, strict=True):
        run = _dict(raw_run, label="retained run")
        capture = sources[path]
        digest = _str(run.get("cli_capture_sha256"), label="capture digest")
        if LOWER_SHA256.fullmatch(digest) is None or _sha256(capture) != digest:
            raise MediaError("exact CLI capture digest differs")
        summary = _json(capture, label=f"exact CLI capture {path}")
        if summary.get("schema") != SUMMARY_SCHEMA or summary.get("status") != "ok":
            raise MediaError("exact CLI capture status differs")
        recorded_fault = _dict(summary.get("recorded_fault"), label="recorded fault")
        checkpoints = _dict(run.get("checkpoints"), label="checkpoints")
        if (
            recorded_fault.get("barrier") != run.get("barrier")
            or recorded_fault.get("candidate_installed") != checkpoints.get("candidate_installed")
            or recorded_fault.get("recovery_source") != checkpoints.get("recovery_source")
            or recorded_fault.get("replayed_steps") != checkpoints.get("replayed_steps")
        ):
            raise MediaError("exact CLI capture is not bound to retained evidence")

    transcript = sources[TRANSCRIPT_PATH]
    if transcript != _expected_transcript(snapshot):
        raise MediaError("terminal transcript is not the exact normalized retained transcript")
    try:
        decoded = transcript.decode("utf-8", errors="strict")
    except UnicodeDecodeError as error:
        raise MediaError("terminal transcript is not UTF-8") from error
    lines = decoded.splitlines()
    if len(lines) != MAX_LINES or max(map(len, lines)) > MAX_COLUMNS:
        raise MediaError("terminal transcript does not fit the fixed raster contract")
    missing = sorted(set(decoded) - set(FONT) - {"\n"})
    if missing:
        raise MediaError(f"terminal transcript has unsupported glyphs: {missing!r}")

    legacy = _json(sources[LEGACY_MANIFEST_PATH], label="legacy visual manifest")
    if legacy.get("schema") != "shardlift.visual-manifest.v1":
        raise MediaError("legacy visual manifest schema differs")
    if legacy.get("evidence_sha256") != _sha256(sources[SNAPSHOT_PATH]):
        raise MediaError("legacy manifest evidence binding differs")
    output_records = _list(legacy.get("outputs"), label="legacy outputs")
    transcript_records = [
        _dict(item, label="legacy output")
        for item in output_records
        if _dict(item, label="legacy output").get("path") == "terminal-transcript.txt"
    ]
    if len(transcript_records) != 1:
        raise MediaError("legacy manifest transcript record differs")
    transcript_record = transcript_records[0]
    if transcript_record.get("bytes") != len(transcript) or transcript_record.get(
        "sha256"
    ) != _sha256(transcript):
        raise MediaError("legacy manifest transcript binding differs")

    runtime = _dict(snapshot.get("runtime_source"), label="runtime source")
    revision = _str(runtime.get("recorded_git_revision"), label="runtime revision")
    if LOWER_GIT_SHA.fullmatch(revision) is None:
        raise MediaError("runtime revision is not a full Git SHA")
    return snapshot


def _frame_facts(snapshot: dict[str, JSONValue]) -> list[dict[str, JSONValue]]:
    raw_runs = _list(snapshot["runs"], label="retained runs")
    fsync = _dict(raw_runs[0], label="file-fsync run")
    rename = _dict(raw_runs[1], label="rename run")

    def fault(run: dict[str, JSONValue]) -> dict[str, JSONValue]:
        return _dict(run["fault"], label="fault")

    def checkpoints(run: dict[str, JSONValue]) -> dict[str, JSONValue]:
        return _dict(run["checkpoints"], label="checkpoints")

    def processes(run: dict[str, JSONValue]) -> dict[str, JSONValue]:
        return _dict(run["processes"], label="processes")

    def ledger(run: dict[str, JSONValue]) -> dict[str, JSONValue]:
        return _dict(run["ledger"], label="ledger")

    def evaluation(run: dict[str, JSONValue]) -> dict[str, JSONValue]:
        return _dict(run["evaluation"], label="evaluation")

    runtime = _dict(snapshot["runtime_source"], label="runtime source")
    facts: list[dict[str, JSONValue]] = [
        {
            "file_fsync": {
                "barrier": fsync["barrier"],
                "target_index": fault(fsync)["target_index"],
                "transcript_events": fault(fsync)["transcript_events"],
            },
            "rename": {
                "barrier": rename["barrier"],
                "target_index": fault(rename)["target_index"],
                "transcript_events": fault(rename)["transcript_events"],
            },
            "runtime_revision": runtime["recorded_git_revision"],
            "stage": FRAME_STAGES[0],
        },
        {
            "file_fsync": {
                "publisher_reaped": fault(fsync)["publisher_reaped"],
                "publisher_returncode": fault(fsync)["publisher_returncode"],
                "publisher_signal": fault(fsync)["publisher_signal"],
                "target_ack": fault(fsync)["target_ack"],
                "target_index": fault(fsync)["target_index"],
            },
            "rename": {
                "publisher_reaped": fault(rename)["publisher_reaped"],
                "publisher_returncode": fault(rename)["publisher_returncode"],
                "publisher_signal": fault(rename)["publisher_signal"],
                "target_ack": fault(rename)["target_ack"],
                "target_index": fault(rename)["target_index"],
            },
            "stage": FRAME_STAGES[1],
        },
        {
            "file_fsync": {
                "candidate_installed": checkpoints(fsync)["candidate_installed"],
                "candidate_generation": _checkpoint(fsync, "candidate")["generation"],
                "candidate_global_step": _checkpoint(fsync, "candidate")["global_step"],
            },
            "rename": {
                "candidate_installed": checkpoints(rename)["candidate_installed"],
                "candidate_generation": _checkpoint(rename, "candidate")["generation"],
                "candidate_global_step": _checkpoint(rename, "candidate")["global_step"],
            },
            "stage": FRAME_STAGES[2],
        },
        {
            "file_fsync": {
                "recovery_reaped": processes(fsync)["recovery_reaped"],
                "recovery_returncode": processes(fsync)["recovery_returncode"],
                "recovery_source": checkpoints(fsync)["recovery_source"],
                "selected_generation": _checkpoint(fsync, "selected")["generation"],
                "selected_global_step": _checkpoint(fsync, "selected")["global_step"],
                "selected_world_size": _checkpoint(fsync, "selected")["world_size"],
            },
            "rename": {
                "recovery_reaped": processes(rename)["recovery_reaped"],
                "recovery_returncode": processes(rename)["recovery_returncode"],
                "recovery_source": checkpoints(rename)["recovery_source"],
                "selected_generation": _checkpoint(rename, "selected")["generation"],
                "selected_global_step": _checkpoint(rename, "selected")["global_step"],
                "selected_world_size": _checkpoint(rename, "selected")["world_size"],
            },
            "stage": FRAME_STAGES[3],
        },
        {
            "file_fsync": {
                "committed_batches": ledger(fsync)["committed_batches"],
                "recovered_trace_sha256": ledger(fsync)["recovered_trace_sha256"],
                "replayed_batches": ledger(fsync)["replayed_batches"],
                "replayed_steps": checkpoints(fsync)["replayed_steps"],
            },
            "rename": {
                "committed_batches": ledger(rename)["committed_batches"],
                "recovered_trace_sha256": ledger(rename)["recovered_trace_sha256"],
                "replayed_batches": ledger(rename)["replayed_batches"],
                "replayed_steps": checkpoints(rename)["replayed_steps"],
            },
            "stage": FRAME_STAGES[4],
        },
        {
            "file_fsync": {
                "exact_logits_match": evaluation(fsync)["exact_logits_match"],
                "final_generation": _checkpoint(fsync, "final")["generation"],
                "final_global_step": _checkpoint(fsync, "final")["global_step"],
                "final_world_size": _checkpoint(fsync, "final")["world_size"],
            },
            "rename": {
                "exact_logits_match": evaluation(rename)["exact_logits_match"],
                "final_generation": _checkpoint(rename, "final")["generation"],
                "final_global_step": _checkpoint(rename, "final")["global_step"],
                "final_world_size": _checkpoint(rename, "final")["world_size"],
            },
            "stage": FRAME_STAGES[5],
        },
    ]
    if [item["stage"] for item in facts] != list(FRAME_STAGES):
        raise MediaError("frame stage order differs")
    return facts


def _canvas() -> bytearray:
    return bytearray([BACKGROUND]) * (WIDTH * HEIGHT)


def _rect(
    pixels: bytearray,
    x: int,
    y: int,
    width: int,
    height: int,
    color: int,
) -> None:
    if (
        x < 0
        or y < 0
        or width < 0
        or height < 0
        or x + width > WIDTH
        or y + height > HEIGHT
        or not 0 <= color < len(PALETTE)
    ):
        raise MediaError("rectangle exceeds the fixed canvas")
    row = bytes([color]) * width
    for offset_y in range(y, y + height):
        start = offset_y * WIDTH + x
        pixels[start : start + width] = row


def _text_width(text: str, scale: int = 2) -> int:
    return len(text) * 6 * scale


def _text(
    pixels: bytearray,
    x: int,
    y: int,
    value: str,
    color: int,
    *,
    scale: int = 2,
) -> None:
    if scale not in (1, 2, 3) or x < 0 or y < 0:
        raise MediaError("text placement is invalid")
    if x + _text_width(value, scale) > WIDTH or y + 7 * scale > HEIGHT:
        raise MediaError(f"text exceeds the fixed canvas: {value!r}")
    cursor = x
    for character in value:
        rows = FONT.get(character)
        if rows is None:
            raise MediaError(f"unsupported visible glyph: {character!r}")
        for row_index, row in enumerate(rows):
            for column in range(5):
                if row & (1 << (4 - column)):
                    _rect(
                        pixels,
                        cursor + column * scale,
                        y + row_index * scale,
                        scale,
                        scale,
                        color,
                    )
        cursor += 6 * scale


def _palette_bytes() -> bytes:
    return bytes(component for color in PALETTE for component in color)


def _rgb_bytes(indices: bytes | bytearray) -> bytes:
    palette = PALETTE
    output = bytearray(len(indices) * 3)
    cursor = 0
    for index in indices:
        red, green, blue = palette[index]
        output[cursor : cursor + 3] = bytes((red, green, blue))
        cursor += 3
    return bytes(output)


def _png_chunk(kind: bytes, payload: bytes) -> bytes:
    if len(kind) != 4:
        raise MediaError("PNG chunk type length differs")
    return (
        struct.pack(">I", len(payload))
        + kind
        + payload
        + struct.pack(">I", binascii.crc32(kind + payload) & 0xFFFFFFFF)
    )


def _adler32(data: bytes) -> int:
    first = 1
    second = 0
    modulus = 65521
    for start in range(0, len(data), 5552):
        for value in data[start : start + 5552]:
            first += value
            second += first
        first %= modulus
        second %= modulus
    return (second << 16) | first


def _stored_zlib(data: bytes) -> bytes:
    output = bytearray(b"\x78\x01")
    if not data:
        blocks = [b""]
    else:
        blocks = [data[index : index + 65535] for index in range(0, len(data), 65535)]
    for index, block in enumerate(blocks):
        output.append(1 if index == len(blocks) - 1 else 0)
        length = len(block)
        output.extend(struct.pack("<HH", length, 0xFFFF ^ length))
        output.extend(block)
    output.extend(struct.pack(">I", _adler32(data)))
    return bytes(output)


def _render_png(transcript: bytes) -> tuple[bytes, bytes]:
    text = transcript.decode("utf-8", errors="strict")
    lines = text.splitlines()
    pixels = _canvas()
    _rect(pixels, 24, 20, 1152, 660, PANEL)
    _rect(pixels, 24, 20, 1152, 74, PANEL_ALT)
    _rect(pixels, 48, 43, 14, 14, RED)
    _rect(pixels, 72, 43, 14, 14, AMBER)
    _rect(pixels, 96, 43, 14, 14, GREEN)
    _text(pixels, 136, 34, "SHARDLIFT EXACT RETAINED CLI TRANSCRIPT", TEXT)
    _text(pixels, 136, 60, DISCLAIMER, AMBER, scale=1)

    y = 112
    for line in lines:
        color = TEXT
        if line.startswith("["):
            color = CYAN
        elif line.startswith("status=") or line.endswith("=true"):
            color = GREEN
        elif line.startswith("scope="):
            color = AMBER
        elif line.startswith("capture_sha256="):
            color = BLUE
        _text(pixels, 52, y, line, color)
        y += 22
    _text(pixels, 52, 660, DISCLAIMER, AMBER, scale=1)

    packed_rows = bytearray()
    for row_index in range(HEIGHT):
        packed_rows.append(0)
        start = row_index * WIDTH
        row = pixels[start : start + WIDTH]
        for index in range(0, WIDTH, 2):
            packed_rows.append((row[index] << 4) | row[index + 1])

    metadata = (
        ("ClaimBoundary", "structural-local-evidence"),
        ("Description", DISCLAIMER),
        ("SourceSHA256", _sha256(transcript)),
        ("Title", "ShardLift exact retained CLI transcript"),
    )
    chunks = [
        _png_chunk(
            b"IHDR",
            struct.pack(">IIBBBBB", WIDTH, HEIGHT, 4, 3, 0, 0, 0),
        ),
        _png_chunk(b"PLTE", _palette_bytes()),
    ]
    chunks.extend(
        _png_chunk(b"tEXt", key.encode("latin-1") + b"\x00" + value.encode("latin-1"))
        for key, value in metadata
    )
    chunks.extend(
        (
            _png_chunk(b"IDAT", _stored_zlib(bytes(packed_rows))),
            _png_chunk(b"IEND", b""),
        )
    )
    body = b"\x89PNG\r\n\x1a\n" + b"".join(chunks)
    if len(body) > MAX_OUTPUT_BYTES:
        raise MediaError("PNG exceeds its byte budget")
    return body, bytes(pixels)


def _gif_subblocks(payload: bytes) -> bytes:
    output = bytearray()
    for index in range(0, len(payload), 255):
        block = payload[index : index + 255]
        output.append(len(block))
        output.extend(block)
    output.append(0)
    return bytes(output)


def _gif_comment(payload: bytes) -> bytes:
    return b"\x21\xfe" + _gif_subblocks(payload)


def _lzw_encode(indices: bytes) -> bytes:
    if not indices or any(index >= 16 for index in indices):
        raise MediaError("GIF indices violate the fixed palette")
    minimum = 4
    clear = 1 << minimum
    end = clear + 1
    next_code = end + 1
    code_size = minimum + 1
    table: dict[tuple[int, int], int] = {}
    emitted: list[tuple[int, int]] = [(clear, code_size)]
    prefix = indices[0]

    for symbol in indices[1:]:
        key = (prefix, symbol)
        known = table.get(key)
        if known is not None:
            prefix = known
            continue
        emitted.append((prefix, code_size))
        if next_code < 4096:
            table[key] = next_code
            next_code += 1
            if next_code > (1 << code_size) and code_size < 12:
                code_size += 1
        else:
            emitted.append((clear, code_size))
            table.clear()
            next_code = end + 1
            code_size = minimum + 1
        prefix = symbol
    emitted.append((prefix, code_size))
    emitted.append((end, code_size))

    accumulator = 0
    bit_count = 0
    packed = bytearray()
    for code, width in emitted:
        if code >= 1 << width:
            raise MediaError("GIF LZW code exceeds its current width")
        accumulator |= code << bit_count
        bit_count += width
        while bit_count >= 8:
            packed.append(accumulator & 0xFF)
            accumulator >>= 8
            bit_count -= 8
    if bit_count:
        packed.append(accumulator & 0xFF)
    return bytes((minimum,)) + _gif_subblocks(bytes(packed))


def _short(value: JSONValue) -> str:
    text = _str(value, label="display value")
    return text[:12].upper()


def _bool_text(value: JSONValue) -> str:
    return "TRUE" if _bool(value, label="display boolean") else "FALSE"


def _number(value: JSONValue) -> str:
    return str(_int(value, label="display integer"))


def _frame_lines(
    stage_index: int,
    facts: dict[str, JSONValue],
) -> tuple[str, tuple[str, ...], tuple[str, ...]]:
    left = _dict(facts["file_fsync"], label="file-fsync frame facts")
    right = _dict(facts["rename"], label="rename frame facts")
    if stage_index == 0:
        title = "RETAINED TWO-BARRIER RUNS"
        left_lines = (
            f"EVENTS={_number(left['transcript_events'])}",
            f"UNACK TARGET INDEX={_number(left['target_index'])}",
            "BARRIER=COMMIT-AFTER-FILE-FSYNC",
        )
        right_lines = (
            f"EVENTS={_number(right['transcript_events'])}",
            f"UNACK TARGET INDEX={_number(right['target_index'])}",
            "BARRIER=COMMIT-AFTER-RENAME",
        )
    elif stage_index == 1:
        title = "REAL SIGKILL OBSERVED"
        left_lines = (
            f"TARGET INDEX={_number(left['target_index'])} ACK={_bool_text(left['target_ack'])}",
            f"SIGNAL={_number(left['publisher_signal'])} RETURN={_number(left['publisher_returncode'])}",
            f"PUBLISHER REAPED={_bool_text(left['publisher_reaped'])}",
        )
        right_lines = (
            f"TARGET INDEX={_number(right['target_index'])} ACK={_bool_text(right['target_ack'])}",
            f"SIGNAL={_number(right['publisher_signal'])} RETURN={_number(right['publisher_returncode'])}",
            f"PUBLISHER REAPED={_bool_text(right['publisher_reaped'])}",
        )
    elif stage_index == 2:
        title = "COMMIT AUTHORITY DIVERGES"
        left_lines = (
            f"CANDIDATE INSTALLED={_bool_text(left['candidate_installed'])}",
            (
                f"CANDIDATE GEN={_number(left['candidate_generation'])} "
                f"STEP={_number(left['candidate_global_step'])}"
            ),
            "UNINSTALLED CANDIDATE NOT SELECTABLE",
        )
        right_lines = (
            f"CANDIDATE INSTALLED={_bool_text(right['candidate_installed'])}",
            (
                f"CANDIDATE GEN={_number(right['candidate_generation'])} "
                f"STEP={_number(right['candidate_global_step'])}"
            ),
            "INSTALLED IMMUTABLE RECORD SELECTABLE",
        )
    elif stage_index == 3:
        title = "FRESH RECOVERY CHILD SELECTS"
        left_lines = (
            (
                f"SOURCE={_str(left['recovery_source'], label='source').upper()} "
                f"GEN={_number(left['selected_generation'])}"
            ),
            (
                f"STEP={_number(left['selected_global_step'])} "
                f"WORLD SIZE={_number(left['selected_world_size'])}"
            ),
            (
                f"CHILD RETURN={_number(left['recovery_returncode'])} "
                f"REAPED={_bool_text(left['recovery_reaped'])}"
            ),
        )
        right_lines = (
            (
                f"SOURCE={_str(right['recovery_source'], label='source').upper()} "
                f"GEN={_number(right['selected_generation'])}"
            ),
            (
                f"STEP={_number(right['selected_global_step'])} "
                f"WORLD SIZE={_number(right['selected_world_size'])}"
            ),
            (
                f"CHILD RETURN={_number(right['recovery_returncode'])} "
                f"REAPED={_bool_text(right['recovery_reaped'])}"
            ),
        )
    elif stage_index == 4:
        title = "RECORDED CONTINUATION"
        left_lines = (
            f"REPLAYED STEPS={_number(left['replayed_steps'])}",
            f"REPLAYED BATCHES={_number(left['replayed_batches'])}",
            f"TRACE SHA256={_short(left['recovered_trace_sha256'])}",
        )
        right_lines = (
            f"REPLAYED STEPS={_number(right['replayed_steps'])}",
            f"REPLAYED BATCHES={_number(right['replayed_batches'])}",
            f"TRACE SHA256={_short(right['recovered_trace_sha256'])}",
        )
    elif stage_index == 5:
        title = "OFFLINE W4 TO W3 FINAL STATE"
        left_lines = (
            (
                f"FINAL GEN={_number(left['final_generation'])} "
                f"STEP={_number(left['final_global_step'])}"
            ),
            f"WORLD SIZE={_number(left['final_world_size'])}",
            f"EXACT LOGITS MATCH={_bool_text(left['exact_logits_match'])}",
        )
        right_lines = (
            (
                f"FINAL GEN={_number(right['final_generation'])} "
                f"STEP={_number(right['final_global_step'])}"
            ),
            f"WORLD SIZE={_number(right['final_world_size'])}",
            f"EXACT LOGITS MATCH={_bool_text(right['exact_logits_match'])}",
        )
    else:
        raise MediaError("unsupported frame stage")
    return title, left_lines, right_lines


def _render_frame(
    stage_index: int,
    facts: dict[str, JSONValue],
    runtime_revision: str,
) -> bytes:
    pixels = _canvas()
    _rect(pixels, 24, 20, 1152, 660, PANEL)
    _rect(pixels, 24, 20, 1152, 82, PANEL_ALT)
    title, left_lines, right_lines = _frame_lines(stage_index, facts)
    _text(pixels, 48, 36, f"{stage_index + 1}/6 {title}", TEXT)
    _text(pixels, 48, 68, DISCLAIMER, AMBER, scale=1)

    for index in range(6):
        color = GREEN if index < stage_index else CYAN if index == stage_index else LINE
        _rect(pixels, 48 + index * 181, 118, 157, 8, color)

    cards = (
        (48, "FILE-FSYNC BARRIER", left_lines, BLUE),
        (612, "RENAME BARRIER", right_lines, PURPLE),
    )
    for x, heading, lines, accent in cards:
        _rect(pixels, x, 154, 540, 414, PANEL_ALT)
        _rect(pixels, x, 154, 540, 8, accent)
        _text(pixels, x + 28, 188, heading, accent)
        y = 250
        for line in lines:
            _text(pixels, x + 28, y, line, TEXT)
            y += 72
        _rect(pixels, x + 28, 498, 484, 2, LINE)
        _text(
            pixels,
            x + 28,
            524,
            f"RECORDED STAGE={FRAME_STAGES[stage_index].upper()}",
            MUTED,
            scale=1,
        )

    _text(
        pixels,
        48,
        606,
        f"STRUCTURAL LOCAL EVIDENCE | RUNTIME REV {runtime_revision[:12].upper()}",
        MUTED,
        scale=1,
    )
    _text(pixels, 48, 654, DISCLAIMER, AMBER, scale=1)
    return bytes(pixels)


def _render_gif(
    snapshot: dict[str, JSONValue],
) -> tuple[bytes, list[bytes], list[dict[str, JSONValue]]]:
    facts = _frame_facts(snapshot)
    runtime = _dict(snapshot["runtime_source"], label="runtime source")
    revision = _str(runtime["recorded_git_revision"], label="runtime revision")
    frames = [
        _render_frame(index, frame_facts, revision) for index, frame_facts in enumerate(facts)
    ]

    body = bytearray(b"GIF89a")
    body.extend(struct.pack("<HHBBB", WIDTH, HEIGHT, 0xB3, BACKGROUND, 0))
    body.extend(_palette_bytes())
    body.extend(_gif_comment(DISCLAIMER.encode("ascii")))
    for frame, delay, frame_facts in zip(frames, FRAME_DELAYS_CS, facts, strict=True):
        comment = FRAME_COMMENT_PREFIX + _canonical(cast(JSONValue, frame_facts))
        body.extend(_gif_comment(comment))
        body.extend(b"\x21\xf9\x04\x04")
        body.extend(struct.pack("<H", delay))
        body.extend(b"\x00\x00")
        body.append(0x2C)
        body.extend(struct.pack("<HHHHB", 0, 0, WIDTH, HEIGHT, 0))
        body.extend(_lzw_encode(frame))
    body.append(0x3B)
    result = bytes(body)
    if len(result) > MAX_OUTPUT_BYTES:
        raise MediaError("GIF exceeds its byte budget")
    return result, frames, facts


def render_media(sources: Mapping[str, bytes]) -> dict[str, bytes]:
    """Render a closed deterministic media candidate entirely in memory."""

    snapshot = _validate_sources(sources)
    runtime = _dict(snapshot["runtime_source"], label="runtime source")
    evidence_revision = _str(runtime["recorded_git_revision"], label="runtime revision")
    png, png_pixels = _render_png(sources[TRANSCRIPT_PATH])
    gif, gif_frames, frame_facts = _render_gif(snapshot)
    palette = _palette_bytes()

    frame_records: list[JSONValue] = []
    for stage, delay, pixels, facts in zip(
        FRAME_STAGES,
        FRAME_DELAYS_CS,
        gif_frames,
        frame_facts,
        strict=True,
    ):
        frame_records.append(
            {
                "delay_cs": delay,
                "facts": facts,
                "facts_sha256": _sha256(_canonical(cast(JSONValue, facts))),
                "index_sha256": _sha256(pixels),
                "rgb_sha256": _sha256(_rgb_bytes(pixels)),
                "stage": stage,
            }
        )

    input_records: list[JSONValue] = [
        {
            "bytes": len(sources[path]),
            "path": path,
            "sha256": _sha256(sources[path]),
        }
        for path in SOURCE_PATHS
    ]
    output_records: list[JSONValue] = [
        {
            "bytes": len(gif),
            "frame_count": len(gif_frames),
            "frames": frame_records,
            "height": HEIGHT,
            "media_type": "image/gif",
            "palette_sha256": _sha256(palette),
            "path": GIF_NAME,
            "playback": "once",
            "sha256": _sha256(gif),
            "width": WIDTH,
        },
        {
            "bytes": len(png),
            "height": HEIGHT,
            "index_sha256": _sha256(png_pixels),
            "media_type": "image/png",
            "palette_sha256": _sha256(palette),
            "path": PNG_NAME,
            "rgb_sha256": _sha256(_rgb_bytes(png_pixels)),
            "sha256": _sha256(png),
            "source_sha256": _sha256(sources[TRANSCRIPT_PATH]),
            "width": WIDTH,
        },
    ]
    manifest_record: dict[str, JSONValue] = {
        "claim_boundary": cast(JSONValue, CLAIM_BOUNDARY),
        "disclaimer": DISCLAIMER,
        "inputs": input_records,
        "outputs": output_records,
        "schema": MANIFEST_SCHEMA,
        "evidence_revision": evidence_revision,
    }
    manifest = _canonical(cast(JSONValue, manifest_record)) + b"\n"
    result = {GIF_NAME: gif, MANIFEST_NAME: manifest, PNG_NAME: png}
    if (
        tuple(sorted(result)) != EXPECTED_OUTPUTS
        or any(not body or len(body) > MAX_OUTPUT_BYTES for body in result.values())
        or sum(map(len, result.values())) > MAX_TOTAL_OUTPUT_BYTES
    ):
        raise MediaError("rendered media inventory violates its byte contract")
    return result


def _stable_stat(metadata: os.stat_result) -> tuple[int, ...]:
    return (
        metadata.st_dev,
        metadata.st_ino,
        metadata.st_mode,
        metadata.st_nlink,
        metadata.st_uid,
        metadata.st_gid,
        metadata.st_size,
        metadata.st_mtime_ns,
        metadata.st_ctime_ns,
    )


def _read_relative(root: Path, relative: str) -> bytes:
    parts = Path(relative).parts
    if (
        not parts
        or Path(relative).is_absolute()
        or ".." in parts
        or Path(relative).as_posix() != relative
    ):
        raise MediaError(f"unsafe repository path: {relative}")
    descriptor = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC | os.O_NOFOLLOW)
    try:
        current = descriptor
        opened: list[int] = []
        try:
            for part in parts[:-1]:
                child = os.open(
                    part,
                    os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC | os.O_NOFOLLOW,
                    dir_fd=current,
                )
                opened.append(child)
                current = child
            file_descriptor = os.open(
                parts[-1],
                os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW,
                dir_fd=current,
            )
            try:
                metadata = os.fstat(file_descriptor)
                if (
                    not stat.S_ISREG(metadata.st_mode)
                    or metadata.st_nlink != 1
                    or metadata.st_size <= 0
                    or metadata.st_size > MAX_SOURCE_BYTES
                ):
                    raise MediaError(f"source file contract differs: {relative}")
                chunks: list[bytes] = []
                remaining = metadata.st_size
                while remaining:
                    chunk = os.read(file_descriptor, min(65536, remaining))
                    if not chunk:
                        raise MediaError(f"source file was truncated: {relative}")
                    chunks.append(chunk)
                    remaining -= len(chunk)
                if os.read(file_descriptor, 1):
                    raise MediaError(f"source file grew while being read: {relative}")
                if _stable_stat(os.fstat(file_descriptor)) != _stable_stat(metadata):
                    raise MediaError(f"source file changed while being read: {relative}")
                return b"".join(chunks)
            finally:
                os.close(file_descriptor)
        finally:
            for opened_descriptor in reversed(opened):
                os.close(opened_descriptor)
    finally:
        os.close(descriptor)


def load_sources(repository: Path) -> dict[str, bytes]:
    root = repository.resolve(strict=True)
    if not root.is_dir():
        raise MediaError("repository root is not a directory")
    return {path: _read_relative(root, path) for path in SOURCE_PATHS}


def _git(repository: Path, arguments: Sequence[str]) -> bytes:
    try:
        completed = subprocess.run(
            ("git", *arguments),
            cwd=repository,
            check=False,
            capture_output=True,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError) as error:
        raise MediaError("Git provenance command failed") from error
    if completed.returncode != 0 or completed.stderr:
        raise MediaError("Git provenance command failed")
    return completed.stdout


def validate_checkout(repository: Path, expected_revision: str) -> Path:
    if LOWER_GIT_SHA.fullmatch(expected_revision) is None:
        raise MediaError("expected revision must be a full lowercase Git SHA")
    root = repository.resolve(strict=True)
    top = _git(root, ("rev-parse", "--show-toplevel")).decode("utf-8", errors="strict").strip()
    if Path(top).resolve(strict=True) != root:
        raise MediaError("repository argument is not the physical Git root")
    head = _git(root, ("rev-parse", "HEAD")).decode("ascii", errors="strict").strip()
    if head != expected_revision:
        raise MediaError("checked-out revision differs from the expected revision")
    status = _git(
        root,
        ("status", "--porcelain=v1", "--untracked-files=normal", "--ignore-submodules=none"),
    )
    if status:
        raise MediaError("candidate checkout is not clean")
    return root


def _write_candidate(directory: Path, outputs: Mapping[str, bytes]) -> None:
    if tuple(sorted(outputs)) != EXPECTED_OUTPUTS:
        raise MediaError("candidate output inventory differs")
    parent = directory.parent.resolve(strict=True)
    name = directory.name
    if not name or name in (".", "..") or directory.is_absolute() is False:
        raise MediaError("candidate output directory must be an absolute new path")
    parent_fd = os.open(
        parent,
        os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC | os.O_NOFOLLOW,
    )
    directory_fd = -1
    try:
        os.mkdir(name, mode=0o700, dir_fd=parent_fd)
        directory_fd = os.open(
            name,
            os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC | os.O_NOFOLLOW,
            dir_fd=parent_fd,
        )
        for output_name in (GIF_NAME, PNG_NAME, MANIFEST_NAME):
            data = outputs[output_name]
            descriptor = os.open(
                output_name,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC | os.O_NOFOLLOW,
                0o600,
                dir_fd=directory_fd,
            )
            try:
                offset = 0
                while offset < len(data):
                    written = os.write(descriptor, data[offset:])
                    if written <= 0:
                        raise MediaError("candidate output write made no progress")
                    offset += written
                os.fchmod(descriptor, 0o644)
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
        os.fsync(directory_fd)
        observed = tuple(sorted(os.listdir(directory_fd)))
        if observed != EXPECTED_OUTPUTS:
            raise MediaError("published candidate inventory differs")
    except BaseException:
        if directory_fd >= 0:
            for output_name in EXPECTED_OUTPUTS:
                try:
                    os.unlink(output_name, dir_fd=directory_fd)
                except OSError:
                    pass
        try:
            os.rmdir(name, dir_fd=parent_fd)
        except OSError:
            pass
        raise
    finally:
        if directory_fd >= 0:
            os.close(directory_fd)
        os.close(parent_fd)


def _read_media_directory(directory: Path) -> dict[str, bytes]:
    if directory.is_symlink():
        raise MediaError("media directory cannot be a symbolic link")
    try:
        root = directory.resolve(strict=True)
        if not root.is_dir():
            raise MediaError("media directory is not a directory")
        observed = tuple(sorted(entry.name for entry in os.scandir(root)))
        if observed != EXPECTED_OUTPUTS:
            raise MediaError("media directory inventory is not closed")
        return {name: _read_relative(root, name) for name in EXPECTED_OUTPUTS}
    except OSError as error:
        raise MediaError("media directory cannot be read safely") from error


def check_committed(repository: Path, media_directory: Path) -> None:
    sources = load_sources(repository)
    committed = _read_media_directory(media_directory)
    expected = render_media(sources)
    if committed != expected:
        raise MediaError("committed README media differs from deterministic rendering")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Render deterministic evidence-derived ShardLift README media"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    candidate = commands.add_parser("candidate")
    candidate.add_argument("--repository", required=True, type=Path)
    candidate.add_argument("--expected-revision", required=True)
    candidate.add_argument("--output-directory", required=True, type=Path)
    check = commands.add_parser("check")
    check.add_argument("--repository", required=True, type=Path)
    check.add_argument("--media-directory", required=True, type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    arguments = build_parser().parse_args(argv)
    try:
        if arguments.command == "candidate":
            repository = validate_checkout(
                cast(Path, arguments.repository),
                cast(str, arguments.expected_revision),
            )
            outputs = render_media(load_sources(repository))
            _write_candidate(cast(Path, arguments.output_directory), outputs)
            if _git(
                repository,
                (
                    "status",
                    "--porcelain=v1",
                    "--untracked-files=normal",
                    "--ignore-submodules=none",
                ),
            ):
                raise MediaError("candidate rendering changed the checkout")
            print(
                _canonical(
                    {
                        "outputs": [
                            {
                                "bytes": len(outputs[name]),
                                "path": name,
                                "sha256": _sha256(outputs[name]),
                            }
                            for name in EXPECTED_OUTPUTS
                        ],
                        "checkout_revision": cast(str, arguments.expected_revision),
                        "status": "ok",
                    }
                ).decode("ascii")
            )
            return 0
        if arguments.command == "check":
            check_committed(
                cast(Path, arguments.repository),
                cast(Path, arguments.media_directory),
            )
            print("verified 3 committed README media artifacts")
            return 0
        raise MediaError("unsupported command")
    except (MediaError, OSError, UnicodeError) as error:
        message = " ".join(str(error).split())[:512]
        print(f"README media error: {message}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
