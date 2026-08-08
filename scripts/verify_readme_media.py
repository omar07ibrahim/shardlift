from __future__ import annotations

import argparse
import binascii
import hashlib
import json
import os
import stat
import struct
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Final, TypeAlias, cast

WIDTH: Final = 1200
HEIGHT: Final = 700
PNG_NAME: Final = "terminal-transcript.png"
GIF_NAME: Final = "crash-recovery-workflow.gif"
MANIFEST_NAME: Final = "manifest.sha256.json"
EXPECTED_MEDIA_FILES: Final = (GIF_NAME, MANIFEST_NAME, PNG_NAME)
EXPECTED_PRODUCTION_SHA256: Final = {
    GIF_NAME: "6aaa92e5285a3ef81dc4919724a9025f2d4edb8b72715ae5cc55ecec80a5298d",
    PNG_NAME: "36f61aa6e95796a9422e1b387f216133b83abdedc63f07559d10552e288a75cb",
}
MANIFEST_SCHEMA: Final = "shardlift.readme-media-manifest.v1"
DISCLAIMER: Final = "EVIDENCE-DERIVED | NOT OS CAPTURE | NOT BENCHMARK"
FRAME_COMMENT_PREFIX: Final = b"SHARDLIFT-FRAME-V1\x00"
MAX_SOURCE_BYTES: Final = 512 * 1024
MAX_MEDIA_BYTES: Final = 2 * 1024 * 1024
MAX_TOTAL_MEDIA_BYTES: Final = 3 * 1024 * 1024
MAX_PNG_CHUNKS: Final = 16
MAX_GIF_BLOCK_BYTES: Final = 2 * 1024 * 1024
MAX_GIF_CODES: Final = WIDTH * HEIGHT * 2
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
FRAME_STAGES: Final = (
    "retained-runs",
    "sigkill-observed",
    "commit-installation",
    "recovery-selection",
    "continuation",
    "reshard-final",
)
FRAME_DELAYS_CS: Final = (140, 140, 140, 160, 160, 300)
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
LOWER_SHA256: Final = frozenset("0123456789abcdef")

JSONScalar: TypeAlias = bool | int | str | None
JSONValue: TypeAlias = JSONScalar | list["JSONValue"] | dict[str, "JSONValue"]


class AuditError(RuntimeError):
    """Raised when a README media candidate fails independent audit."""


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canonical(value: JSONValue) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


def _pairs(pairs: list[tuple[str, JSONValue]]) -> dict[str, JSONValue]:
    result: dict[str, JSONValue] = {}
    for key, value in pairs:
        if key in result:
            raise AuditError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _parse_json(
    data: bytes, *, label: str, maximum: int = MAX_SOURCE_BYTES
) -> dict[str, JSONValue]:
    if not data or len(data) > maximum or not data.endswith(b"\n"):
        raise AuditError(f"{label} violates its canonical byte contract")
    try:
        value = json.loads(data, object_pairs_hook=_pairs)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise AuditError(f"{label} is invalid JSON") from error
    if not isinstance(value, dict) or _canonical(cast(JSONValue, value)) + b"\n" != data:
        raise AuditError(f"{label} is not canonical JSON")
    return cast(dict[str, JSONValue], value)


def _object(value: JSONValue, label: str) -> dict[str, JSONValue]:
    if not isinstance(value, dict):
        raise AuditError(f"{label} must be an object")
    return value


def _array(value: JSONValue, label: str) -> list[JSONValue]:
    if not isinstance(value, list):
        raise AuditError(f"{label} must be an array")
    return value


def _text(value: JSONValue, label: str) -> str:
    if not isinstance(value, str):
        raise AuditError(f"{label} must be a string")
    return value


def _integer(value: JSONValue, label: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise AuditError(f"{label} must be an integer")
    return value


def _boolean(value: JSONValue, label: str) -> bool:
    if not isinstance(value, bool):
        raise AuditError(f"{label} must be a boolean")
    return value


def _digest(value: JSONValue, label: str) -> str:
    result = _text(value, label)
    if len(result) != 64 or set(result) - LOWER_SHA256:
        raise AuditError(f"{label} is not a lowercase SHA-256")
    return result


def _palette_bytes() -> bytes:
    return bytes(component for color in PALETTE for component in color)


def _rgb_bytes(indices: bytes) -> bytes:
    output = bytearray(len(indices) * 3)
    position = 0
    for index in indices:
        if index >= len(PALETTE):
            raise AuditError("decoded palette index is out of range")
        output[position : position + 3] = bytes(PALETTE[index])
        position += 3
    return bytes(output)


def _find_checkpoint(run: dict[str, JSONValue], stage: str) -> dict[str, JSONValue]:
    checkpoints = _object(run["checkpoints"], "checkpoints")
    matches: list[dict[str, JSONValue]] = []
    for raw in _array(checkpoints["lineage"], "checkpoint lineage"):
        checkpoint = _object(raw, "checkpoint")
        if checkpoint.get("stage") == stage:
            matches.append(checkpoint)
    if len(matches) != 1:
        raise AuditError(f"checkpoint stage {stage} is not unique")
    return matches[0]


def _expected_transcript(snapshot: dict[str, JSONValue]) -> bytes:
    lines = [
        "ShardLift verify-bundle · normalized exact-stdout fields",
        "scope=structural authenticity=not-established freshness=not-established",
    ]
    for raw in _array(snapshot["runs"], "runs"):
        run = _object(raw, "run")
        checkpoints = _object(run["checkpoints"], "checkpoints")
        evaluation = _object(run["evaluation"], "evaluation")
        final = _find_checkpoint(run, "final")
        lines.extend(
            (
                "",
                f"[{_text(run['id'], 'run id')}]",
                "command=shardlift verify-bundle --bundle-directory <private-run>",
                "status=ok",
                f"barrier={_text(run['barrier'], 'barrier')}",
                (
                    "candidate_installed="
                    f"{str(_boolean(checkpoints['candidate_installed'], 'candidate installed')).lower()}"
                ),
                f"recovery_source={_text(checkpoints['recovery_source'], 'recovery source')}",
                f"replayed_steps={_integer(checkpoints['replayed_steps'], 'replayed steps')}",
                (
                    f"final=generation:{_integer(final['generation'], 'final generation')},"
                    f"global_step:{_integer(final['global_step'], 'final step')},"
                    f"world_size:{_integer(final['world_size'], 'final world size')}"
                ),
                (
                    "exact_logits_match="
                    f"{str(_boolean(evaluation['exact_logits_match'], 'exact logits')).lower()}"
                ),
                f"capture_sha256={_digest(run['cli_capture_sha256'], 'capture digest')}",
            )
        )
    return ("\n".join(lines) + "\n").encode("utf-8")


def _semantic_sources(sources: Mapping[str, bytes]) -> dict[str, JSONValue]:
    if tuple(sorted(sources)) != SOURCE_PATHS:
        raise AuditError("audited source inventory is not closed")
    snapshot = _parse_json(sources[SNAPSHOT_PATH], label="retained evidence")
    if snapshot.get("schema") != "shardlift.local-visual-evidence.v1":
        raise AuditError("retained evidence schema differs")
    if _object(snapshot.get("claim_boundary"), "claim boundary") != CLAIM_BOUNDARY:
        raise AuditError("retained claim boundary differs")

    runs = [_object(item, "run") for item in _array(snapshot["runs"], "runs")]
    if [run.get("id") for run in runs] != ["file-fsync", "rename"]:
        raise AuditError("retained run order differs")
    for run, path in zip(
        runs,
        (FILE_FSYNC_CAPTURE_PATH, RENAME_CAPTURE_PATH),
        strict=True,
    ):
        capture = sources[path]
        if _sha256(capture) != _digest(run["cli_capture_sha256"], "capture digest"):
            raise AuditError("exact CLI capture digest differs")
        summary = _parse_json(capture, label=f"exact CLI capture {path}")
        if summary.get("schema") != "shardlift.verify-bundle.summary.v1":
            raise AuditError("exact CLI capture schema differs")
        verification = _object(summary["verification"], "verification")
        if (
            summary.get("status") != "ok"
            or verification.get("scope") != "structural"
            or verification.get("authenticity") != "not-established"
            or verification.get("freshness") != "not-established"
            or verification.get("ml_provenance") != "not-recomputed"
        ):
            raise AuditError("exact CLI capture claim boundary differs")

    if sources[TRANSCRIPT_PATH] != _expected_transcript(snapshot):
        raise AuditError("terminal transcript differs from retained evidence")
    legacy = _parse_json(sources[LEGACY_MANIFEST_PATH], label="legacy visual manifest")
    if legacy.get("schema") != "shardlift.visual-manifest.v1" or legacy.get(
        "evidence_sha256"
    ) != _sha256(sources[SNAPSHOT_PATH]):
        raise AuditError("legacy visual manifest binding differs")
    records = [
        _object(item, "legacy output")
        for item in _array(legacy["outputs"], "legacy outputs")
        if _object(item, "legacy output").get("path") == "terminal-transcript.txt"
    ]
    if len(records) != 1:
        raise AuditError("legacy transcript record differs")
    if records[0].get("bytes") != len(sources[TRANSCRIPT_PATH]) or records[0].get(
        "sha256"
    ) != _sha256(sources[TRANSCRIPT_PATH]):
        raise AuditError("legacy transcript digest differs")
    return snapshot


def _expected_facts(snapshot: dict[str, JSONValue]) -> list[dict[str, JSONValue]]:
    runs = [_object(item, "run") for item in _array(snapshot["runs"], "runs")]
    fsync, rename = runs

    def fault(run: dict[str, JSONValue]) -> dict[str, JSONValue]:
        return _object(run["fault"], "fault")

    def checkpoint_fields(run: dict[str, JSONValue]) -> dict[str, JSONValue]:
        return _object(run["checkpoints"], "checkpoints")

    def process_fields(run: dict[str, JSONValue]) -> dict[str, JSONValue]:
        return _object(run["processes"], "processes")

    def ledger_fields(run: dict[str, JSONValue]) -> dict[str, JSONValue]:
        return _object(run["ledger"], "ledger")

    def evaluation_fields(run: dict[str, JSONValue]) -> dict[str, JSONValue]:
        return _object(run["evaluation"], "evaluation")

    runtime = _object(snapshot["runtime_source"], "runtime source")
    return [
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
                key: fault(fsync)[key]
                for key in (
                    "publisher_reaped",
                    "publisher_returncode",
                    "publisher_signal",
                    "target_ack",
                    "target_index",
                )
            },
            "rename": {
                key: fault(rename)[key]
                for key in (
                    "publisher_reaped",
                    "publisher_returncode",
                    "publisher_signal",
                    "target_ack",
                    "target_index",
                )
            },
            "stage": FRAME_STAGES[1],
        },
        {
            "file_fsync": {
                "candidate_installed": checkpoint_fields(fsync)["candidate_installed"],
                "candidate_generation": _find_checkpoint(fsync, "candidate")["generation"],
                "candidate_global_step": _find_checkpoint(fsync, "candidate")["global_step"],
            },
            "rename": {
                "candidate_installed": checkpoint_fields(rename)["candidate_installed"],
                "candidate_generation": _find_checkpoint(rename, "candidate")["generation"],
                "candidate_global_step": _find_checkpoint(rename, "candidate")["global_step"],
            },
            "stage": FRAME_STAGES[2],
        },
        {
            "file_fsync": {
                "recovery_reaped": process_fields(fsync)["recovery_reaped"],
                "recovery_returncode": process_fields(fsync)["recovery_returncode"],
                "recovery_source": checkpoint_fields(fsync)["recovery_source"],
                "selected_generation": _find_checkpoint(fsync, "selected")["generation"],
                "selected_global_step": _find_checkpoint(fsync, "selected")["global_step"],
                "selected_world_size": _find_checkpoint(fsync, "selected")["world_size"],
            },
            "rename": {
                "recovery_reaped": process_fields(rename)["recovery_reaped"],
                "recovery_returncode": process_fields(rename)["recovery_returncode"],
                "recovery_source": checkpoint_fields(rename)["recovery_source"],
                "selected_generation": _find_checkpoint(rename, "selected")["generation"],
                "selected_global_step": _find_checkpoint(rename, "selected")["global_step"],
                "selected_world_size": _find_checkpoint(rename, "selected")["world_size"],
            },
            "stage": FRAME_STAGES[3],
        },
        {
            "file_fsync": {
                "committed_batches": ledger_fields(fsync)["committed_batches"],
                "recovered_trace_sha256": ledger_fields(fsync)["recovered_trace_sha256"],
                "replayed_batches": ledger_fields(fsync)["replayed_batches"],
                "replayed_steps": checkpoint_fields(fsync)["replayed_steps"],
            },
            "rename": {
                "committed_batches": ledger_fields(rename)["committed_batches"],
                "recovered_trace_sha256": ledger_fields(rename)["recovered_trace_sha256"],
                "replayed_batches": ledger_fields(rename)["replayed_batches"],
                "replayed_steps": checkpoint_fields(rename)["replayed_steps"],
            },
            "stage": FRAME_STAGES[4],
        },
        {
            "file_fsync": {
                "exact_logits_match": evaluation_fields(fsync)["exact_logits_match"],
                "final_generation": _find_checkpoint(fsync, "final")["generation"],
                "final_global_step": _find_checkpoint(fsync, "final")["global_step"],
                "final_world_size": _find_checkpoint(fsync, "final")["world_size"],
            },
            "rename": {
                "exact_logits_match": evaluation_fields(rename)["exact_logits_match"],
                "final_generation": _find_checkpoint(rename, "final")["generation"],
                "final_global_step": _find_checkpoint(rename, "final")["global_step"],
                "final_world_size": _find_checkpoint(rename, "final")["world_size"],
            },
            "stage": FRAME_STAGES[5],
        },
    ]


def _adler32(data: bytes) -> int:
    low = 1
    high = 0
    for value in data:
        low = (low + value) % 65521
        high = (high + low) % 65521
    return (high << 16) | low


def _inflate_stored(payload: bytes, expected_size: int) -> bytes:
    if len(payload) < 11 or payload[:2] != b"\x78\x01":
        raise AuditError("PNG IDAT is not canonical stored zlib")
    position = 2
    output = bytearray()
    final = False
    blocks = 0
    while not final:
        if position + 5 > len(payload) - 4 or blocks > 32:
            raise AuditError("PNG stored block header is invalid")
        header = payload[position]
        position += 1
        if header & 0xFE:
            raise AuditError("PNG deflate block is not byte-aligned stored data")
        final = bool(header & 1)
        length, complement = struct.unpack_from("<HH", payload, position)
        position += 4
        if complement != (0xFFFF ^ length) or position + length > len(payload) - 4:
            raise AuditError("PNG stored block length is invalid")
        output.extend(payload[position : position + length])
        position += length
        blocks += 1
        if len(output) > expected_size:
            raise AuditError("PNG inflated data exceeds its exact bound")
    if position != len(payload) - 4:
        raise AuditError("PNG zlib stream has trailing data")
    checksum = struct.unpack_from(">I", payload, position)[0]
    if checksum != _adler32(bytes(output)) or len(output) != expected_size:
        raise AuditError("PNG Adler-32 or inflated length differs")
    return bytes(output)


def parse_png(data: bytes) -> dict[str, JSONValue | bytes]:
    if not data or len(data) > MAX_MEDIA_BYTES or not data.startswith(b"\x89PNG\r\n\x1a\n"):
        raise AuditError("PNG signature or byte budget differs")
    position = 8
    chunks: list[tuple[bytes, bytes]] = []
    while position < len(data):
        if len(chunks) >= MAX_PNG_CHUNKS or position + 12 > len(data):
            raise AuditError("PNG chunk inventory exceeds its bound")
        length = struct.unpack_from(">I", data, position)[0]
        position += 4
        kind = data[position : position + 4]
        position += 4
        if length > MAX_MEDIA_BYTES or position + length + 4 > len(data):
            raise AuditError("PNG chunk length exceeds its bound")
        payload = data[position : position + length]
        position += length
        expected_crc = struct.unpack_from(">I", data, position)[0]
        position += 4
        if expected_crc != binascii.crc32(kind + payload) & 0xFFFFFFFF:
            raise AuditError("PNG chunk CRC differs")
        chunks.append((kind, payload))
        if kind == b"IEND":
            break
    if position != len(data):
        raise AuditError("PNG has trailing bytes")
    kinds = [kind for kind, _payload in chunks]
    if kinds != [
        b"IHDR",
        b"PLTE",
        b"tEXt",
        b"tEXt",
        b"tEXt",
        b"tEXt",
        b"IDAT",
        b"IEND",
    ]:
        raise AuditError("PNG canonical chunk order differs")
    ihdr = chunks[0][1]
    if len(ihdr) != 13:
        raise AuditError("PNG IHDR length differs")
    width, height, bit_depth, color_type, compression, filtering, interlace = struct.unpack(
        ">IIBBBBB", ihdr
    )
    if (
        width != WIDTH
        or height != HEIGHT
        or bit_depth != 4
        or color_type != 3
        or compression != 0
        or filtering != 0
        or interlace != 0
    ):
        raise AuditError("PNG IHDR contract differs")
    palette = chunks[1][1]
    if palette != _palette_bytes():
        raise AuditError("PNG palette differs")

    metadata: dict[str, str] = {}
    for _kind, payload in chunks[2:6]:
        if b"\x00" not in payload:
            raise AuditError("PNG text chunk lacks a separator")
        raw_key, raw_value = payload.split(b"\x00", 1)
        try:
            key = raw_key.decode("latin-1")
            value = raw_value.decode("latin-1")
        except UnicodeDecodeError as error:
            raise AuditError("PNG text metadata is invalid") from error
        if key in metadata:
            raise AuditError("PNG text key is duplicated")
        metadata[key] = value
    if tuple(metadata) != ("ClaimBoundary", "Description", "SourceSHA256", "Title"):
        raise AuditError("PNG text metadata order differs")

    row_bytes = WIDTH // 2
    raw = _inflate_stored(chunks[6][1], HEIGHT * (row_bytes + 1))
    pixels = bytearray(WIDTH * HEIGHT)
    source_position = 0
    target_position = 0
    for _row in range(HEIGHT):
        if raw[source_position] != 0:
            raise AuditError("PNG row uses a noncanonical filter")
        source_position += 1
        packed = raw[source_position : source_position + row_bytes]
        source_position += row_bytes
        for packed_value in packed:
            pixels[target_position] = packed_value >> 4
            pixels[target_position + 1] = packed_value & 0x0F
            target_position += 2
    if any(index >= len(PALETTE) for index in pixels):
        raise AuditError("PNG pixel index exceeds the palette")
    return {
        "height": height,
        "metadata": cast(JSONValue, metadata),
        "palette_sha256": _sha256(palette),
        "pixels": bytes(pixels),
        "width": width,
    }


def _read_subblocks(data: bytes, position: int) -> tuple[bytes, int]:
    output = bytearray()
    while True:
        if position >= len(data):
            raise AuditError("GIF sub-block stream is truncated")
        size = data[position]
        position += 1
        if size == 0:
            return bytes(output), position
        if position + size > len(data):
            raise AuditError("GIF sub-block exceeds the file")
        output.extend(data[position : position + size])
        position += size
        if len(output) > MAX_GIF_BLOCK_BYTES:
            raise AuditError("GIF sub-block stream exceeds its byte bound")


def _lzw_decode(payload: bytes, minimum: int, expected_pixels: int) -> bytes:
    if minimum != 4 or not payload:
        raise AuditError("GIF LZW minimum code size differs")
    clear = 1 << minimum
    end = clear + 1
    code_size = minimum + 1
    next_code = end + 1
    table: dict[int, bytes] = {index: bytes((index,)) for index in range(clear)}
    previous: bytes | None = None
    output = bytearray()
    bit_position = 0
    codes = 0
    saw_end = False

    def read_code(width: int) -> int | None:
        nonlocal bit_position
        if bit_position + width > len(payload) * 8:
            return None
        value = 0
        for offset in range(width):
            byte = payload[(bit_position + offset) // 8]
            bit = (byte >> ((bit_position + offset) % 8)) & 1
            value |= bit << offset
        bit_position += width
        return value

    while codes < MAX_GIF_CODES:
        code = read_code(code_size)
        if code is None:
            break
        codes += 1
        if code == clear:
            table = {index: bytes((index,)) for index in range(clear)}
            code_size = minimum + 1
            next_code = end + 1
            previous = None
            continue
        if code == end:
            saw_end = True
            break
        if code in table:
            value = table[code]
        elif code == next_code and previous is not None:
            value = previous + previous[:1]
        else:
            raise AuditError("GIF LZW code is invalid")
        output.extend(value)
        if len(output) > expected_pixels:
            raise AuditError("GIF LZW output exceeds the canvas")
        if previous is not None and next_code < 4096:
            table[next_code] = previous + value[:1]
            next_code += 1
            if next_code == (1 << code_size) and code_size < 12:
                code_size += 1
        previous = value
    if not saw_end or len(output) != expected_pixels:
        raise AuditError("GIF LZW termination or pixel count differs")
    return bytes(output)


def parse_gif(data: bytes) -> dict[str, JSONValue | bytes | list[bytes]]:
    if not data or len(data) > MAX_MEDIA_BYTES or not data.startswith(b"GIF89a"):
        raise AuditError("GIF signature or byte budget differs")
    if len(data) < 13:
        raise AuditError("GIF logical screen is truncated")
    width, height, packed, background, aspect = struct.unpack_from("<HHBBB", data, 6)
    if width != WIDTH or height != HEIGHT or packed != 0xB3 or background != 0 or aspect != 0:
        raise AuditError("GIF logical screen contract differs")
    position = 13
    palette = data[position : position + 48]
    position += 48
    if palette != _palette_bytes():
        raise AuditError("GIF global palette differs")

    global_comments: list[bytes] = []
    frame_comments: list[bytes] = []
    frames: list[bytes] = []
    delays: list[int] = []
    pending_comment: bytes | None = None
    pending_delay: int | None = None
    while position < len(data):
        marker = data[position]
        position += 1
        if marker == 0x3B:
            if position != len(data):
                raise AuditError("GIF has trailing bytes")
            break
        if marker == 0x21:
            if position >= len(data):
                raise AuditError("GIF extension is truncated")
            label = data[position]
            position += 1
            if label == 0xFE:
                comment, position = _read_subblocks(data, position)
                if not frames and pending_delay is None and not frame_comments:
                    if comment == DISCLAIMER.encode("ascii") and not global_comments:
                        global_comments.append(comment)
                    else:
                        pending_comment = comment
                else:
                    pending_comment = comment
                continue
            if label != 0xF9 or position + 6 > len(data):
                raise AuditError("GIF contains an unsupported extension")
            block_size = data[position]
            gce_packed = data[position + 1]
            delay = struct.unpack_from("<H", data, position + 2)[0]
            transparent = data[position + 4]
            terminator = data[position + 5]
            position += 6
            if (
                block_size != 4
                or gce_packed != 0x04
                or transparent != 0
                or terminator != 0
                or pending_delay is not None
            ):
                raise AuditError("GIF graphics control contract differs")
            pending_delay = delay
            continue
        if marker != 0x2C:
            raise AuditError("GIF block marker is unsupported")
        if pending_comment is None or pending_delay is None or position + 9 > len(data):
            raise AuditError("GIF frame metadata is incomplete")
        left, top, frame_width, frame_height, descriptor = struct.unpack_from(
            "<HHHHB", data, position
        )
        position += 9
        if (
            left != 0
            or top != 0
            or frame_width != WIDTH
            or frame_height != HEIGHT
            or descriptor != 0
        ):
            raise AuditError("GIF image descriptor differs")
        if position >= len(data):
            raise AuditError("GIF image data is truncated")
        minimum = data[position]
        position += 1
        compressed, position = _read_subblocks(data, position)
        frames.append(_lzw_decode(compressed, minimum, WIDTH * HEIGHT))
        delays.append(pending_delay)
        frame_comments.append(pending_comment)
        pending_delay = None
        pending_comment = None
        if len(frames) > len(FRAME_STAGES):
            raise AuditError("GIF frame count exceeds its bound")
    else:
        raise AuditError("GIF trailer is missing")

    if (
        global_comments != [DISCLAIMER.encode("ascii")]
        or pending_comment is not None
        or pending_delay is not None
        or len(frames) != len(FRAME_STAGES)
        or tuple(delays) != FRAME_DELAYS_CS
    ):
        raise AuditError("GIF comment, frame, or timing inventory differs")
    return {
        "comments": frame_comments,
        "delays": cast(JSONValue, delays),
        "frames": frames,
        "height": height,
        "palette_sha256": _sha256(palette),
        "width": width,
    }


def verify_bytes(
    media: Mapping[str, bytes],
    sources: Mapping[str, bytes],
) -> dict[str, JSONValue]:
    """Independently audit candidate bytes without importing the renderer."""

    if tuple(sorted(media)) != EXPECTED_MEDIA_FILES:
        raise AuditError("README media inventory is not closed")
    if (
        any(not body or len(body) > MAX_MEDIA_BYTES for body in media.values())
        or sum(map(len, media.values())) > MAX_TOTAL_MEDIA_BYTES
    ):
        raise AuditError("README media exceeds its aggregate byte budget")
    for path, expected_digest in EXPECTED_PRODUCTION_SHA256.items():
        if _sha256(media[path]) != expected_digest:
            raise AuditError(f"production build output differs: {path}")
    snapshot = _semantic_sources(sources)
    expected_facts = _expected_facts(snapshot)
    manifest = _parse_json(
        media[MANIFEST_NAME],
        label="README media manifest",
        maximum=MAX_MEDIA_BYTES,
    )
    if (
        manifest.get("schema") != MANIFEST_SCHEMA
        or manifest.get("claim_boundary") != CLAIM_BOUNDARY
        or manifest.get("disclaimer") != DISCLAIMER
    ):
        raise AuditError("README media manifest boundary differs")
    evidence_revision = _text(manifest.get("evidence_revision"), "evidence revision")
    runtime = _object(snapshot.get("runtime_source"), "runtime source")
    expected_revision = _text(runtime.get("recorded_git_revision"), "runtime revision")
    if evidence_revision != expected_revision:
        raise AuditError("manifest evidence revision differs from the retained snapshot")

    input_records = [
        _object(item, "input record") for item in _array(manifest.get("inputs"), "input records")
    ]
    if [record.get("path") for record in input_records] != list(SOURCE_PATHS):
        raise AuditError("manifest input inventory differs")
    for record, path in zip(input_records, SOURCE_PATHS, strict=True):
        if record.get("bytes") != len(sources[path]) or record.get("sha256") != _sha256(
            sources[path]
        ):
            raise AuditError(f"manifest input binding differs: {path}")

    output_records = [
        _object(item, "output record") for item in _array(manifest.get("outputs"), "output records")
    ]
    if [record.get("path") for record in output_records] != [GIF_NAME, PNG_NAME]:
        raise AuditError("manifest output order differs")
    output_by_path = {_text(record["path"], "output path"): record for record in output_records}
    for path in (GIF_NAME, PNG_NAME):
        record = output_by_path[path]
        if (
            record.get("bytes") != len(media[path])
            or record.get("sha256") != _sha256(media[path])
            or record.get("width") != WIDTH
            or record.get("height") != HEIGHT
        ):
            raise AuditError(f"manifest output binding differs: {path}")

    png = parse_png(media[PNG_NAME])
    png_record = output_by_path[PNG_NAME]
    png_pixels = cast(bytes, png["pixels"])
    metadata = _object(cast(JSONValue, png["metadata"]), "PNG metadata")
    if metadata != {
        "ClaimBoundary": "structural-local-evidence",
        "Description": DISCLAIMER,
        "SourceSHA256": _sha256(sources[TRANSCRIPT_PATH]),
        "Title": "ShardLift exact retained CLI transcript",
    }:
        raise AuditError("PNG evidence metadata differs")
    if (
        png_record.get("media_type") != "image/png"
        or png_record.get("source_sha256") != _sha256(sources[TRANSCRIPT_PATH])
        or png_record.get("palette_sha256") != png.get("palette_sha256")
        or png_record.get("index_sha256") != _sha256(png_pixels)
        or png_record.get("rgb_sha256") != _sha256(_rgb_bytes(png_pixels))
    ):
        raise AuditError("PNG decoded pixel binding differs")

    gif = parse_gif(media[GIF_NAME])
    gif_record = output_by_path[GIF_NAME]
    gif_frames = cast(list[bytes], gif["frames"])
    gif_comments = cast(list[bytes], gif["comments"])
    frame_records = [
        _object(item, "frame record") for item in _array(gif_record.get("frames"), "frame records")
    ]
    if (
        gif_record.get("media_type") != "image/gif"
        or gif_record.get("frame_count") != len(FRAME_STAGES)
        or gif_record.get("playback") != "once"
        or gif_record.get("palette_sha256") != gif.get("palette_sha256")
        or len(frame_records) != len(FRAME_STAGES)
    ):
        raise AuditError("GIF manifest contract differs")

    for index, (stage, delay, facts, frame, comment, record) in enumerate(
        zip(
            FRAME_STAGES,
            FRAME_DELAYS_CS,
            expected_facts,
            gif_frames,
            gif_comments,
            frame_records,
            strict=True,
        )
    ):
        encoded_facts = _canonical(cast(JSONValue, facts))
        if comment != FRAME_COMMENT_PREFIX + encoded_facts:
            raise AuditError(f"GIF frame {index} evidence comment differs")
        if (
            record.get("stage") != stage
            or record.get("delay_cs") != delay
            or record.get("facts") != facts
            or record.get("facts_sha256") != _sha256(encoded_facts)
            or record.get("index_sha256") != _sha256(frame)
            or record.get("rgb_sha256") != _sha256(_rgb_bytes(frame))
        ):
            raise AuditError(f"GIF frame {index} manifest binding differs")

    return {
        "frame_count": len(gif_frames),
        "gif_sha256": _sha256(media[GIF_NAME]),
        "height": HEIGHT,
        "manifest_sha256": _sha256(media[MANIFEST_NAME]),
        "png_sha256": _sha256(media[PNG_NAME]),
        "evidence_revision": evidence_revision,
        "status": "ok",
        "width": WIDTH,
    }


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


def _read_relative(root: Path, relative: str, maximum: int) -> bytes:
    parts = Path(relative).parts
    if (
        not parts
        or Path(relative).is_absolute()
        or ".." in parts
        or Path(relative).as_posix() != relative
    ):
        raise AuditError(f"unsafe path: {relative}")
    root_fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC | os.O_NOFOLLOW)
    current = root_fd
    opened: list[int] = []
    try:
        for part in parts[:-1]:
            descriptor = os.open(
                part,
                os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC | os.O_NOFOLLOW,
                dir_fd=current,
            )
            opened.append(descriptor)
            current = descriptor
        descriptor = os.open(
            parts[-1],
            os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW,
            dir_fd=current,
        )
        try:
            metadata = os.fstat(descriptor)
            if (
                not stat.S_ISREG(metadata.st_mode)
                or metadata.st_nlink != 1
                or metadata.st_size <= 0
                or metadata.st_size > maximum
            ):
                raise AuditError(f"file contract differs: {relative}")
            chunks: list[bytes] = []
            remaining = metadata.st_size
            while remaining:
                chunk = os.read(descriptor, min(65536, remaining))
                if not chunk:
                    raise AuditError(f"file was truncated: {relative}")
                chunks.append(chunk)
                remaining -= len(chunk)
            if os.read(descriptor, 1) or _stable_stat(os.fstat(descriptor)) != _stable_stat(
                metadata
            ):
                raise AuditError(f"file changed while being read: {relative}")
            return b"".join(chunks)
        finally:
            os.close(descriptor)
    finally:
        for descriptor in reversed(opened):
            os.close(descriptor)
        os.close(root_fd)


def load_sources(repository: Path) -> dict[str, bytes]:
    root = repository.resolve(strict=True)
    return {path: _read_relative(root, path, MAX_SOURCE_BYTES) for path in SOURCE_PATHS}


def load_media(directory: Path) -> dict[str, bytes]:
    if directory.is_symlink():
        raise AuditError("candidate media directory cannot be a symbolic link")
    try:
        root = directory.resolve(strict=True)
        if not root.is_dir():
            raise AuditError("candidate media path is not a directory")
        entries = tuple(sorted(entry.name for entry in os.scandir(root)))
        if entries != EXPECTED_MEDIA_FILES:
            raise AuditError("candidate media directory inventory is not closed")
        return {name: _read_relative(root, name, MAX_MEDIA_BYTES) for name in EXPECTED_MEDIA_FILES}
    except OSError as error:
        raise AuditError("candidate media directory cannot be read safely") from error


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Independently audit deterministic ShardLift README media"
    )
    parser.add_argument("--repository", required=True, type=Path)
    parser.add_argument("--directory", required=True, type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    arguments = build_parser().parse_args(argv)
    try:
        report = verify_bytes(
            load_media(cast(Path, arguments.directory)),
            load_sources(cast(Path, arguments.repository)),
        )
        print(_canonical(cast(JSONValue, report)).decode("ascii"))
        return 0
    except (AuditError, OSError, UnicodeError) as error:
        message = " ".join(str(error).split())[:512]
        print(f"README media audit error: {message}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
