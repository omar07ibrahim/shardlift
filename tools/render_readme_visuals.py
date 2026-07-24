#!/usr/bin/env python3
"""Capture, sanitize, and deterministically render ShardLift README evidence.

``capture`` is the only mode that reads retained killer-demo directories.  It
first calls the production bundle verifier, captures exact path-free
``verify-bundle`` stdout, and writes a closed local-evidence snapshot.  ``check``
is read-only: it regenerates every visual in memory and byte-compares the
committed inventory.

The snapshot deliberately records structural local evidence, not authenticity,
freshness, rollback resistance, package provenance, or recomputed ML
provenance.  Those nonclaims are data, not footnotes, and appear in the rendered
artifacts.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import html
import json
import os
import re
import stat
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Final, TypeAlias, cast
from xml.etree import ElementTree

REPOSITORY_ROOT: Final = Path(__file__).resolve().parents[1]
EVIDENCE_DIRECTORY: Final = REPOSITORY_ROOT / "docs" / "visuals" / "evidence"
GENERATED_DIRECTORY: Final = REPOSITORY_ROOT / "docs" / "visuals" / "generated"

SNAPSHOT_FILENAME: Final = "local-capture.json"
CAPTURE_FILENAMES: Final = {
    "file-fsync": "commit-after-file-fsync.verify.json",
    "rename": "commit-after-rename.verify.json",
}
SVG_FILENAMES: Final = (
    "setup-workflow.svg",
    "commit-protocol.svg",
    "terminal-evidence.svg",
    "process-topology.svg",
    "recovery-outcomes.svg",
    "fault-transcript.svg",
    "checkpoint-lineage.svg",
    "state-equivalence.svg",
    "ledger-continuity.svg",
    "evidence-bundle.svg",
)
TEXT_FILENAMES: Final = (
    "terminal-transcript.txt",
    "evidence-summary.txt",
)
MANIFEST_FILENAME: Final = "manifest.sha256.json"
EXPECTED_EVIDENCE_FILES: Final = tuple(sorted((SNAPSHOT_FILENAME, *CAPTURE_FILENAMES.values())))
EXPECTED_GENERATED_FILES: Final = tuple(
    sorted((*SVG_FILENAMES, *TEXT_FILENAMES, MANIFEST_FILENAME))
)

SNAPSHOT_SCHEMA: Final = "shardlift.local-visual-evidence.v1"
SUMMARY_SCHEMA: Final = "shardlift.verify-bundle.summary.v1"
MANIFEST_SCHEMA: Final = "shardlift.visual-manifest.v1"
RUNTIME_TREE_DOMAIN: Final = b"SHARDLIFT-VISUAL-RUNTIME-SOURCE-V1\x00"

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

RUN_IDS: Final = ("file-fsync", "rename")
BARRIERS: Final = {
    "file-fsync": "commit-after-file-fsync",
    "rename": "commit-after-rename",
}
WORKER_GROUPS: Final = (
    ("w4-cold", 4),
    ("w4-step2", 4),
    ("w4-step3", 4),
    ("w4-recovered", 4),
    ("w3-continuation", 3),
)
CHECKPOINT_STAGES: Final = (
    "genesis",
    "candidate",
    "selected",
    "reshard",
    "final",
    "reference",
)
STATE_STAGES: Final = (
    "selected_w4",
    "resharded_w3",
    "recovered_w4",
    "final_w3",
)
ARTIFACT_NAMES: Final = (
    "reference-evaluation.json",
    "recovered-evaluation.json",
    "recovery-evidence.json",
    "audit.json",
)

MAX_JSON_BYTES: Final = 256 * 1024
MAX_SOURCE_BYTES: Final = 1024 * 1024
MAX_GENERATED_BYTES: Final = 256 * 1024
MAX_TOTAL_GENERATED_BYTES: Final = 2 * 1024 * 1024
MAX_CLI_BYTES: Final = 8 * 1024
COMMAND_TIMEOUT_SECONDS: Final = 30
MIN_FONT_SIZE: Final = 18

BACKGROUND: Final = "#07111f"
PANEL: Final = "#0f1b2d"
PANEL_ALT: Final = "#132238"
LINE: Final = "#334155"
TEXT: Final = "#e7eef9"
MUTED: Final = "#9fb0c7"
CYAN: Final = "#5eead4"
BLUE: Final = "#60a5fa"
PURPLE: Final = "#a78bfa"
GREEN: Final = "#34d399"
AMBER: Final = "#fbbf24"
RED: Final = "#fb7185"

LOWER_SHA256: Final = re.compile(r"^[0-9a-f]{64}$")
LOWER_GIT_SHA: Final = re.compile(r"^[0-9a-f]{40}$")
SAFE_VERSION: Final = re.compile(r"^[0-9A-Za-z.+_-]{1,64}$")
UNSAFE_PATTERNS: Final = (
    ("Unix host path", re.compile(r"(?<![A-Za-z0-9_.-])/(?:home|root|Users|tmp)(?:/|$)")),
    ("Windows user path", re.compile(r"\b[A-Za-z]:\\Users\\", re.IGNORECASE)),
    ("email address", re.compile(r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b")),
    ("AWS access key", re.compile(r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b")),
    (
        "GitHub token",
        re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9_]{20,}|github_pat_[A-Za-z0-9_]{20,})\b"),
    ),
    ("Hugging Face token", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")),
    ("Slack token", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{20,}\b")),
    ("OpenAI-style key", re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b")),
    (
        "JWT-like credential",
        re.compile(r"\beyJ[A-Za-z0-9_-]{20,}\.[A-Za-z0-9_-]{10,}\."),
    ),
    (
        "private key",
        re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----", re.IGNORECASE),
    ),
    (
        "authorization header",
        re.compile(r"\bauthorization:\s*(?:bearer|basic)\s+\S+", re.IGNORECASE),
    ),
    (
        "credential assignment",
        re.compile(
            r"\b(?:api[_-]?key|password|passwd|secret|access[_-]?token)"
            r"\s*[=:]\s*\S+",
            re.IGNORECASE,
        ),
    ),
    ("AWS ARN", re.compile(r"\barn:aws:[A-Za-z0-9_:/.-]+")),
)
ALLOWED_SVG_TAGS: Final = frozenset(
    ("svg", "g", "rect", "line", "path", "polyline", "circle", "text", "tspan", "title", "desc")
)

JSONScalar: TypeAlias = None | bool | int | str
JSONValue: TypeAlias = JSONScalar | list["JSONValue"] | dict[str, "JSONValue"]


class VisualEvidenceError(RuntimeError):
    """Raised when retained evidence or generated documentation is unsafe."""


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canonical_bytes(value: JSONValue) -> bytes:
    return json.dumps(
        value,
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


def _safe_text(label: str, text: str) -> None:
    try:
        encoded = text.encode("utf-8", errors="strict")
    except UnicodeEncodeError as error:
        raise VisualEvidenceError(f"{label} is not valid UTF-8") from error
    if len(encoded) > MAX_JSON_BYTES:
        raise VisualEvidenceError(f"{label} exceeds its byte budget")
    for character in text:
        codepoint = ord(character)
        if (codepoint < 32 and character not in "\n\t") or codepoint == 127:
            raise VisualEvidenceError(f"{label} contains a control character")
    for description, pattern in UNSAFE_PATTERNS:
        if pattern.search(text):
            raise VisualEvidenceError(f"{label} contains {description}")


def _validate_json_value(value: object, *, depth: int = 0) -> JSONValue:
    if depth > 8:
        raise VisualEvidenceError("JSON evidence exceeds its depth budget")
    if value is None or type(value) in (bool, int, str):
        if type(value) is str:
            _safe_text("JSON string", value)
        return cast(JSONScalar, value)
    if type(value) is list:
        sequence = cast(list[object], value)
        if len(sequence) > 1_000:
            raise VisualEvidenceError("JSON evidence list exceeds its item budget")
        return [_validate_json_value(item, depth=depth + 1) for item in sequence]
    if type(value) is dict:
        mapping = cast(dict[object, object], value)
        if len(mapping) > 1_000 or any(type(key) is not str for key in mapping):
            raise VisualEvidenceError("JSON evidence object is not a bounded text-key mapping")
        result: dict[str, JSONValue] = {}
        for raw_key, raw_value in mapping.items():
            key = cast(str, raw_key)
            _safe_text("JSON key", key)
            result[key] = _validate_json_value(raw_value, depth=depth + 1)
        return result
    raise VisualEvidenceError("JSON evidence contains a non-canonical scalar")


def _decode_canonical(data: bytes, *, label: str, exact_stdout: bool = False) -> JSONValue:
    if not data or len(data) > MAX_JSON_BYTES:
        raise VisualEvidenceError(f"{label} exceeds its byte budget")
    payload = data
    if exact_stdout:
        if not data.endswith(b"\n") or data.count(b"\n") != 1:
            raise VisualEvidenceError(f"{label} must be exactly one newline-terminated JSON record")
        payload = data[:-1]
    elif data.endswith(b"\n"):
        if data.count(b"\n") != 1:
            raise VisualEvidenceError(f"{label} has non-canonical trailing data")
        payload = data[:-1]
    try:
        decoded = json.loads(payload.decode("utf-8", errors="strict"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise VisualEvidenceError(f"{label} is not valid JSON") from error
    value = _validate_json_value(decoded)
    if _canonical_bytes(value) != payload:
        raise VisualEvidenceError(f"{label} is not canonical JSON")
    return value


def _closed(value: JSONValue, *, label: str, fields: frozenset[str]) -> dict[str, JSONValue]:
    if type(value) is not dict or set(value) != fields:
        raise VisualEvidenceError(f"{label} must use the exact closed schema")
    return value


def _items(value: JSONValue, *, label: str, count: int | None = None) -> list[JSONValue]:
    if type(value) is not list or (count is not None and len(value) != count):
        qualifier = "" if count is None else f" exactly {count}"
        raise VisualEvidenceError(f"{label} must contain{qualifier} items")
    return value


def _text(value: JSONValue, *, label: str, choices: tuple[str, ...] | None = None) -> str:
    if type(value) is not str or (choices is not None and value not in choices):
        raise VisualEvidenceError(f"{label} must be an exact bounded string")
    return value


def _integer(
    value: JSONValue,
    *,
    label: str,
    minimum: int = 0,
    maximum: int = (1 << 63) - 1,
) -> int:
    if type(value) is not int or not minimum <= value <= maximum:
        raise VisualEvidenceError(f"{label} must be an integer in [{minimum}, {maximum}]")
    return value


def _boolean(value: JSONValue, *, label: str) -> bool:
    if type(value) is not bool:
        raise VisualEvidenceError(f"{label} must be an exact boolean")
    return value


def _digest(value: JSONValue, *, label: str) -> str:
    text = _text(value, label=label)
    if LOWER_SHA256.fullmatch(text) is None:
        raise VisualEvidenceError(f"{label} must be a lowercase SHA-256 digest")
    return text


def _revision(value: JSONValue, *, label: str) -> str:
    text = _text(value, label=label)
    if LOWER_GIT_SHA.fullmatch(text) is None:
        raise VisualEvidenceError(f"{label} must be a full lowercase Git revision")
    return text


@dataclass(frozen=True, slots=True)
class FileDigest:
    path: str
    sha256: str

    def to_record(self) -> dict[str, JSONValue]:
        return {"path": self.path, "sha256": self.sha256}

    @classmethod
    def from_record(cls, value: JSONValue) -> FileDigest:
        record = _closed(
            value,
            label="runtime file",
            fields=frozenset(("path", "sha256")),
        )
        path = _text(record["path"], label="runtime file path")
        if path.startswith("/") or ".." in Path(path).parts or "\\" in path:
            raise VisualEvidenceError("runtime file path must be repository-relative")
        return cls(path=path, sha256=_digest(record["sha256"], label="runtime file digest"))


@dataclass(frozen=True, slots=True)
class WorkerGroupEvidence:
    group: str
    workers: int

    def to_record(self) -> dict[str, JSONValue]:
        return {"group": self.group, "workers": self.workers}

    @classmethod
    def from_record(cls, value: JSONValue) -> WorkerGroupEvidence:
        record = _closed(
            value,
            label="worker group",
            fields=frozenset(("group", "workers")),
        )
        return cls(
            group=_text(
                record["group"],
                label="worker group name",
                choices=tuple(name for name, _count in WORKER_GROUPS),
            ),
            workers=_integer(record["workers"], label="worker count", minimum=1, maximum=12),
        )


@dataclass(frozen=True, slots=True)
class CheckpointEvidence:
    stage: str
    generation: int
    global_step: int
    world_size: int
    commit_sha256: str
    logical_state_sha256: str

    def to_record(self) -> dict[str, JSONValue]:
        return {
            "commit_sha256": self.commit_sha256,
            "generation": self.generation,
            "global_step": self.global_step,
            "logical_state_sha256": self.logical_state_sha256,
            "stage": self.stage,
            "world_size": self.world_size,
        }

    @classmethod
    def from_record(cls, value: JSONValue) -> CheckpointEvidence:
        record = _closed(
            value,
            label="checkpoint",
            fields=frozenset(
                (
                    "stage",
                    "generation",
                    "global_step",
                    "world_size",
                    "commit_sha256",
                    "logical_state_sha256",
                )
            ),
        )
        return cls(
            stage=_text(record["stage"], label="checkpoint stage", choices=CHECKPOINT_STAGES),
            generation=_integer(record["generation"], label="checkpoint generation", maximum=3),
            global_step=_integer(
                record["global_step"],
                label="checkpoint global step",
                minimum=1,
                maximum=3,
            ),
            world_size=_integer(
                record["world_size"],
                label="checkpoint world size",
                minimum=3,
                maximum=4,
            ),
            commit_sha256=_digest(record["commit_sha256"], label="checkpoint commit digest"),
            logical_state_sha256=_digest(
                record["logical_state_sha256"],
                label="checkpoint logical-state digest",
            ),
        )


@dataclass(frozen=True, slots=True)
class StateEvidence:
    stage: str
    world_size: int
    logical_state_sha256: str

    def to_record(self) -> dict[str, JSONValue]:
        return {
            "logical_state_sha256": self.logical_state_sha256,
            "stage": self.stage,
            "world_size": self.world_size,
        }

    @classmethod
    def from_record(cls, value: JSONValue) -> StateEvidence:
        record = _closed(
            value,
            label="state",
            fields=frozenset(("stage", "world_size", "logical_state_sha256")),
        )
        return cls(
            stage=_text(record["stage"], label="state stage", choices=STATE_STAGES),
            world_size=_integer(
                record["world_size"],
                label="state world size",
                minimum=3,
                maximum=4,
            ),
            logical_state_sha256=_digest(
                record["logical_state_sha256"],
                label="state logical digest",
            ),
        )


@dataclass(frozen=True, slots=True)
class ArtifactEvidence:
    name: str
    bytes_count: int
    sha256: str

    def to_record(self) -> dict[str, JSONValue]:
        return {
            "bytes": self.bytes_count,
            "name": self.name,
            "sha256": self.sha256,
        }

    @classmethod
    def from_record(cls, value: JSONValue) -> ArtifactEvidence:
        record = _closed(
            value,
            label="artifact",
            fields=frozenset(("name", "bytes", "sha256")),
        )
        return cls(
            name=_text(record["name"], label="artifact name", choices=ARTIFACT_NAMES),
            bytes_count=_integer(
                record["bytes"],
                label="artifact byte count",
                minimum=1,
                maximum=MAX_JSON_BYTES,
            ),
            sha256=_digest(record["sha256"], label="artifact digest"),
        )


@dataclass(frozen=True, slots=True)
class RuntimeEvidence:
    recorded_git_revision: str
    recorded_git_dirty: bool
    python_version: str
    torch_version: str
    tree_sha256: str
    files: tuple[FileDigest, ...]

    def to_record(self) -> dict[str, JSONValue]:
        return {
            "files": [item.to_record() for item in self.files],
            "python_version": self.python_version,
            "recorded_git_dirty": self.recorded_git_dirty,
            "recorded_git_revision": self.recorded_git_revision,
            "torch_version": self.torch_version,
            "tree_sha256": self.tree_sha256,
        }

    @classmethod
    def from_record(cls, value: JSONValue) -> RuntimeEvidence:
        record = _closed(
            value,
            label="runtime source",
            fields=frozenset(
                (
                    "recorded_git_revision",
                    "recorded_git_dirty",
                    "python_version",
                    "torch_version",
                    "tree_sha256",
                    "files",
                )
            ),
        )
        python_version = _text(record["python_version"], label="Python version")
        torch_version = _text(record["torch_version"], label="Torch version")
        if (
            SAFE_VERSION.fullmatch(python_version) is None
            or SAFE_VERSION.fullmatch(torch_version) is None
        ):
            raise VisualEvidenceError("runtime versions must use bounded safe spelling")
        files = tuple(
            FileDigest.from_record(item) for item in _items(record["files"], label="runtime files")
        )
        return cls(
            recorded_git_revision=_revision(
                record["recorded_git_revision"],
                label="recorded Git revision",
            ),
            recorded_git_dirty=_boolean(
                record["recorded_git_dirty"],
                label="recorded Git dirty flag",
            ),
            python_version=python_version,
            torch_version=torch_version,
            tree_sha256=_digest(record["tree_sha256"], label="runtime tree digest"),
            files=files,
        )


@dataclass(frozen=True, slots=True)
class RunEvidence:
    run_id: str
    barrier: str
    cli_capture_sha256: str
    audit_body_sha256: str
    transcript_sha256: str
    transcript_events: int
    acknowledged_events: int
    target_index: int
    target_ack: bool
    publisher_signal: int
    publisher_returncode: int
    publisher_reaped: bool
    recovery_returncode: int
    recovery_reaped: bool
    worker_groups: tuple[WorkerGroupEvidence, ...]
    candidate_installed: bool
    recovery_source: str
    replayed_steps: int
    checkpoints: tuple[CheckpointEvidence, ...]
    baseline_trace_sha256: str
    recovered_trace_sha256: str
    continued_trace_sha256: str
    committed_batches: int
    replayed_batches: int
    states: tuple[StateEvidence, ...]
    sample_count: int
    exact_logits_match: bool
    probe_sha256: str
    reference_logits_sha256: str
    recovered_logits_sha256: str
    artifacts: tuple[ArtifactEvidence, ...]

    def to_record(self) -> dict[str, JSONValue]:
        fault: dict[str, JSONValue] = {
            "acknowledged_events": self.acknowledged_events,
            "publisher_reaped": self.publisher_reaped,
            "publisher_returncode": self.publisher_returncode,
            "publisher_signal": self.publisher_signal,
            "target_ack": self.target_ack,
            "target_index": self.target_index,
            "transcript_events": self.transcript_events,
            "transcript_sha256": self.transcript_sha256,
        }
        processes: dict[str, JSONValue] = {
            "recovery_reaped": self.recovery_reaped,
            "recovery_returncode": self.recovery_returncode,
            "worker_groups": [item.to_record() for item in self.worker_groups],
        }
        checkpoints: dict[str, JSONValue] = {
            "candidate_installed": self.candidate_installed,
            "lineage": [item.to_record() for item in self.checkpoints],
            "recovery_source": self.recovery_source,
            "replayed_steps": self.replayed_steps,
        }
        ledger: dict[str, JSONValue] = {
            "baseline_trace_sha256": self.baseline_trace_sha256,
            "committed_batches": self.committed_batches,
            "continued_trace_sha256": self.continued_trace_sha256,
            "recovered_trace_sha256": self.recovered_trace_sha256,
            "replayed_batches": self.replayed_batches,
        }
        evaluation: dict[str, JSONValue] = {
            "exact_logits_match": self.exact_logits_match,
            "probe_sha256": self.probe_sha256,
            "recovered_logits_sha256": self.recovered_logits_sha256,
            "reference_logits_sha256": self.reference_logits_sha256,
            "sample_count": self.sample_count,
        }
        return {
            "artifacts": [item.to_record() for item in self.artifacts],
            "audit_body_sha256": self.audit_body_sha256,
            "barrier": self.barrier,
            "checkpoints": checkpoints,
            "cli_capture_sha256": self.cli_capture_sha256,
            "evaluation": evaluation,
            "fault": fault,
            "id": self.run_id,
            "ledger": ledger,
            "processes": processes,
            "states": [item.to_record() for item in self.states],
        }

    @classmethod
    def from_record(cls, value: JSONValue) -> RunEvidence:
        record = _closed(
            value,
            label="run",
            fields=frozenset(
                (
                    "id",
                    "barrier",
                    "cli_capture_sha256",
                    "audit_body_sha256",
                    "fault",
                    "processes",
                    "checkpoints",
                    "ledger",
                    "states",
                    "evaluation",
                    "artifacts",
                )
            ),
        )
        fault = _closed(
            record["fault"],
            label="fault evidence",
            fields=frozenset(
                (
                    "transcript_sha256",
                    "transcript_events",
                    "acknowledged_events",
                    "target_index",
                    "target_ack",
                    "publisher_signal",
                    "publisher_returncode",
                    "publisher_reaped",
                )
            ),
        )
        processes = _closed(
            record["processes"],
            label="process evidence",
            fields=frozenset(("worker_groups", "recovery_returncode", "recovery_reaped")),
        )
        checkpoints = _closed(
            record["checkpoints"],
            label="checkpoint evidence",
            fields=frozenset(
                ("candidate_installed", "recovery_source", "replayed_steps", "lineage")
            ),
        )
        ledger = _closed(
            record["ledger"],
            label="ledger evidence",
            fields=frozenset(
                (
                    "baseline_trace_sha256",
                    "recovered_trace_sha256",
                    "continued_trace_sha256",
                    "committed_batches",
                    "replayed_batches",
                )
            ),
        )
        evaluation = _closed(
            record["evaluation"],
            label="evaluation evidence",
            fields=frozenset(
                (
                    "sample_count",
                    "exact_logits_match",
                    "probe_sha256",
                    "reference_logits_sha256",
                    "recovered_logits_sha256",
                )
            ),
        )
        return cls(
            run_id=_text(record["id"], label="run ID", choices=RUN_IDS),
            barrier=_text(
                record["barrier"],
                label="run barrier",
                choices=tuple(BARRIERS.values()),
            ),
            cli_capture_sha256=_digest(
                record["cli_capture_sha256"],
                label="CLI capture digest",
            ),
            audit_body_sha256=_digest(
                record["audit_body_sha256"],
                label="audit body digest",
            ),
            transcript_sha256=_digest(
                fault["transcript_sha256"],
                label="fault transcript digest",
            ),
            transcript_events=_integer(
                fault["transcript_events"],
                label="fault transcript events",
                minimum=1,
                maximum=512,
            ),
            acknowledged_events=_integer(
                fault["acknowledged_events"],
                label="acknowledged events",
                maximum=512,
            ),
            target_index=_integer(
                fault["target_index"],
                label="fault target index",
                maximum=511,
            ),
            target_ack=_boolean(fault["target_ack"], label="fault target ack"),
            publisher_signal=_integer(
                fault["publisher_signal"],
                label="publisher signal",
                minimum=1,
                maximum=64,
            ),
            publisher_returncode=_integer(
                fault["publisher_returncode"],
                label="publisher return code",
                minimum=-255,
                maximum=255,
            ),
            publisher_reaped=_boolean(
                fault["publisher_reaped"],
                label="publisher reaped flag",
            ),
            recovery_returncode=_integer(
                processes["recovery_returncode"],
                label="recovery return code",
                minimum=0,
                maximum=255,
            ),
            recovery_reaped=_boolean(
                processes["recovery_reaped"],
                label="recovery reaped flag",
            ),
            worker_groups=tuple(
                WorkerGroupEvidence.from_record(item)
                for item in _items(
                    processes["worker_groups"],
                    label="worker groups",
                    count=len(WORKER_GROUPS),
                )
            ),
            candidate_installed=_boolean(
                checkpoints["candidate_installed"],
                label="candidate installed",
            ),
            recovery_source=_text(
                checkpoints["recovery_source"],
                label="recovery source",
                choices=("current", "stale"),
            ),
            replayed_steps=_integer(
                checkpoints["replayed_steps"],
                label="replayed steps",
                maximum=1,
            ),
            checkpoints=tuple(
                CheckpointEvidence.from_record(item)
                for item in _items(
                    checkpoints["lineage"],
                    label="checkpoint lineage",
                    count=len(CHECKPOINT_STAGES),
                )
            ),
            baseline_trace_sha256=_digest(
                ledger["baseline_trace_sha256"],
                label="baseline trace digest",
            ),
            recovered_trace_sha256=_digest(
                ledger["recovered_trace_sha256"],
                label="recovered trace digest",
            ),
            continued_trace_sha256=_digest(
                ledger["continued_trace_sha256"],
                label="continued trace digest",
            ),
            committed_batches=_integer(
                ledger["committed_batches"],
                label="committed batches",
                minimum=1,
                maximum=3,
            ),
            replayed_batches=_integer(
                ledger["replayed_batches"],
                label="replayed batches",
                maximum=1,
            ),
            states=tuple(
                StateEvidence.from_record(item)
                for item in _items(
                    record["states"],
                    label="states",
                    count=len(STATE_STAGES),
                )
            ),
            sample_count=_integer(
                evaluation["sample_count"],
                label="evaluation sample count",
                minimum=1,
                maximum=100_000,
            ),
            exact_logits_match=_boolean(
                evaluation["exact_logits_match"],
                label="exact logits match",
            ),
            probe_sha256=_digest(
                evaluation["probe_sha256"],
                label="probe digest",
            ),
            reference_logits_sha256=_digest(
                evaluation["reference_logits_sha256"],
                label="reference logits digest",
            ),
            recovered_logits_sha256=_digest(
                evaluation["recovered_logits_sha256"],
                label="recovered logits digest",
            ),
            artifacts=tuple(
                ArtifactEvidence.from_record(item)
                for item in _items(
                    record["artifacts"],
                    label="artifacts",
                    count=len(ARTIFACT_NAMES),
                )
            ),
        )


@dataclass(frozen=True, slots=True)
class VisualEvidence:
    runtime: RuntimeEvidence
    runs: tuple[RunEvidence, ...]

    def to_record(self) -> dict[str, JSONValue]:
        claim_boundary: dict[str, JSONValue] = dict(CLAIM_BOUNDARY)
        return {
            "claim_boundary": claim_boundary,
            "runs": [item.to_record() for item in self.runs],
            "runtime_source": self.runtime.to_record(),
            "schema": SNAPSHOT_SCHEMA,
        }

    @classmethod
    def from_record(cls, value: JSONValue) -> VisualEvidence:
        record = _closed(
            value,
            label="visual evidence",
            fields=frozenset(("schema", "claim_boundary", "runtime_source", "runs")),
        )
        if _text(record["schema"], label="snapshot schema") != SNAPSHOT_SCHEMA:
            raise VisualEvidenceError("visual evidence schema is unsupported")
        boundary = _closed(
            record["claim_boundary"],
            label="claim boundary",
            fields=frozenset(CLAIM_BOUNDARY),
        )
        if boundary != CLAIM_BOUNDARY:
            raise VisualEvidenceError("claim boundary must retain every exact nonclaim")
        evidence = cls(
            runtime=RuntimeEvidence.from_record(record["runtime_source"]),
            runs=tuple(
                RunEvidence.from_record(item)
                for item in _items(
                    record["runs"],
                    label="runs",
                    count=len(RUN_IDS),
                )
            ),
        )
        validate_evidence(evidence)
        return evidence


def _checkpoint(run: RunEvidence, stage: str) -> CheckpointEvidence:
    matches = tuple(item for item in run.checkpoints if item.stage == stage)
    if len(matches) != 1:
        raise VisualEvidenceError(f"{run.run_id} must contain exactly one {stage} checkpoint")
    return matches[0]


def _state(run: RunEvidence, stage: str) -> StateEvidence:
    matches = tuple(item for item in run.states if item.stage == stage)
    if len(matches) != 1:
        raise VisualEvidenceError(f"{run.run_id} must contain exactly one {stage} state")
    return matches[0]


def _checkpoint_identity(
    checkpoint: CheckpointEvidence,
) -> tuple[int, int, int, str, str]:
    """Project the fields that make a checkpoint reference an exact alias."""

    return (
        checkpoint.generation,
        checkpoint.global_step,
        checkpoint.world_size,
        checkpoint.commit_sha256,
        checkpoint.logical_state_sha256,
    )


def _validate_run_topology(run: RunEvidence) -> None:
    expected_checkpoints = {
        "file-fsync": (
            ("genesis", 0, 1, 4),
            ("candidate", 1, 2, 4),
            ("selected", 0, 1, 4),
            ("reshard", 1, 1, 3),
            ("final", 2, 2, 3),
            ("reference", 1, 2, 4),
        ),
        "rename": (
            ("genesis", 0, 1, 4),
            ("candidate", 1, 2, 4),
            ("selected", 1, 2, 4),
            ("reshard", 2, 2, 3),
            ("final", 3, 3, 3),
            ("reference", 2, 3, 4),
        ),
    }
    projected_checkpoints = tuple(
        (item.stage, item.generation, item.global_step, item.world_size) for item in run.checkpoints
    )
    if projected_checkpoints != expected_checkpoints[run.run_id]:
        raise VisualEvidenceError(f"{run.run_id} checkpoint topology is inconsistent")

    projected_states = tuple((item.stage, item.world_size) for item in run.states)
    expected_states = (
        ("selected_w4", 4),
        ("resharded_w3", 3),
        ("recovered_w4", 4),
        ("final_w3", 3),
    )
    if projected_states != expected_states:
        raise VisualEvidenceError(f"{run.run_id} state topology is inconsistent")

    selected_source = "genesis" if run.run_id == "file-fsync" else "candidate"
    if _checkpoint_identity(_checkpoint(run, "selected")) != _checkpoint_identity(
        _checkpoint(run, selected_source)
    ):
        raise VisualEvidenceError(
            f"{run.run_id} selected checkpoint is not an exact {selected_source} alias"
        )

    state_bindings = (
        ("selected", "selected_w4"),
        ("reshard", "resharded_w3"),
        ("reference", "recovered_w4"),
        ("final", "final_w3"),
    )
    for checkpoint_stage, state_stage in state_bindings:
        checkpoint = _checkpoint(run, checkpoint_stage)
        state = _state(run, state_stage)
        if (
            checkpoint.world_size != state.world_size
            or checkpoint.logical_state_sha256 != state.logical_state_sha256
        ):
            raise VisualEvidenceError(
                f"{run.run_id} {checkpoint_stage} checkpoint is not bound to {state_stage} state"
            )

    candidate_state = "recovered_w4" if run.run_id == "file-fsync" else "selected_w4"
    if (
        _checkpoint(run, "candidate").logical_state_sha256
        != _state(run, candidate_state).logical_state_sha256
    ):
        raise VisualEvidenceError(
            f"{run.run_id} candidate checkpoint is not bound to {candidate_state} state"
        )


def validate_evidence(evidence: VisualEvidence) -> None:
    """Fail closed unless the snapshot is the exact two-barrier local proof."""

    runtime = evidence.runtime
    if runtime.recorded_git_dirty:
        raise VisualEvidenceError("captured source checkout must have recorded git_dirty=false")
    if not runtime.files:
        raise VisualEvidenceError("runtime source inventory must not be empty")
    paths = tuple(item.path for item in runtime.files)
    if paths != tuple(sorted(paths)) or len(set(paths)) != len(paths):
        raise VisualEvidenceError("runtime source inventory must be unique and sorted")
    if _runtime_tree_sha256(runtime.files) != runtime.tree_sha256:
        raise VisualEvidenceError("runtime source tree digest is inconsistent")
    if tuple(run.run_id for run in evidence.runs) != RUN_IDS:
        raise VisualEvidenceError("runs must use the exact file-fsync, rename order")

    for run in evidence.runs:
        if run.barrier != BARRIERS[run.run_id]:
            raise VisualEvidenceError(f"{run.run_id} barrier is inconsistent")
        expected_groups = tuple(
            WorkerGroupEvidence(group=name, workers=count) for name, count in WORKER_GROUPS
        )
        if (
            run.worker_groups != expected_groups
            or sum(item.workers for item in run.worker_groups) != 19
        ):
            raise VisualEvidenceError(f"{run.run_id} worker topology is inconsistent")
        if (
            run.publisher_signal != 9
            or run.publisher_returncode != -9
            or not run.publisher_reaped
            or run.recovery_returncode != 0
            or not run.recovery_reaped
        ):
            raise VisualEvidenceError(f"{run.run_id} process outcome is inconsistent")
        if (
            run.target_ack
            or run.target_index != run.transcript_events - 1
            or run.acknowledged_events != run.target_index
        ):
            raise VisualEvidenceError(f"{run.run_id} fault transcript boundary is inconsistent")
        if tuple(item.stage for item in run.checkpoints) != CHECKPOINT_STAGES:
            raise VisualEvidenceError(f"{run.run_id} checkpoint order is inconsistent")
        if tuple(item.stage for item in run.states) != STATE_STAGES:
            raise VisualEvidenceError(f"{run.run_id} state order is inconsistent")
        if tuple(item.name for item in run.artifacts) != ARTIFACT_NAMES:
            raise VisualEvidenceError(f"{run.run_id} artifact order is inconsistent")
        _validate_run_topology(run)
        if not (
            run.baseline_trace_sha256 == run.recovered_trace_sha256 == run.continued_trace_sha256
        ):
            raise VisualEvidenceError(f"{run.run_id} ledger traces differ")
        if (
            _state(run, "selected_w4").logical_state_sha256
            != _state(run, "resharded_w3").logical_state_sha256
            or _state(run, "recovered_w4").logical_state_sha256
            != _state(run, "final_w3").logical_state_sha256
        ):
            raise VisualEvidenceError(f"{run.run_id} W4/W3 semantic roots differ")
        if (
            run.sample_count != 10_000
            or not run.exact_logits_match
            or run.reference_logits_sha256 != run.recovered_logits_sha256
        ):
            raise VisualEvidenceError(f"{run.run_id} exact evaluation evidence is inconsistent")
        if run.committed_batches != _checkpoint(run, "final").global_step:
            raise VisualEvidenceError(f"{run.run_id} committed batch count is inconsistent")
        if run.replayed_batches != run.replayed_steps:
            raise VisualEvidenceError(f"{run.run_id} replay counts differ")

    file_fsync, rename = evidence.runs
    expected_outcomes = (
        (file_fsync, False, "current", 1, 342, 0, 2, 2),
        (rename, True, "stale", 0, 343, 1, 3, 3),
    )
    for (
        run,
        installed,
        source,
        replayed,
        transcript_events,
        selected_generation,
        final_generation,
        final_step,
    ) in expected_outcomes:
        if (
            run.candidate_installed is not installed
            or run.recovery_source != source
            or run.replayed_steps != replayed
            or run.transcript_events != transcript_events
            or _checkpoint(run, "selected").generation != selected_generation
            or _checkpoint(run, "final").generation != final_generation
            or _checkpoint(run, "final").global_step != final_step
            or _checkpoint(run, "final").world_size != 3
        ):
            raise VisualEvidenceError(f"{run.run_id} recovery outcome is inconsistent")

    for stage in ("genesis", "candidate"):
        if _checkpoint_identity(_checkpoint(file_fsync, stage)) != _checkpoint_identity(
            _checkpoint(rename, stage)
        ):
            raise VisualEvidenceError(f"two-barrier {stage} checkpoint identity differs")


def _same_identity(left: os.stat_result, right: os.stat_result) -> bool:
    return left.st_dev == right.st_dev and left.st_ino == right.st_ino


def _same_file_state(left: os.stat_result, right: os.stat_result) -> bool:
    return (
        _same_identity(left, right)
        and left.st_mode == right.st_mode
        and left.st_size == right.st_size
        and left.st_mtime_ns == right.st_mtime_ns
        and left.st_ctime_ns == right.st_ctime_ns
    )


def _open_directory_fd(directory: Path, *, label: str) -> int:
    """Open one directory without following its final pathname component."""

    try:
        before = directory.lstat()
        descriptor = os.open(
            directory,
            os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC | os.O_NOFOLLOW,
        )
    except OSError as error:
        raise VisualEvidenceError(f"cannot open {label}") from error
    try:
        opened = os.fstat(descriptor)
        after = directory.lstat()
        if (
            not stat.S_ISDIR(before.st_mode)
            or not stat.S_ISDIR(opened.st_mode)
            or not stat.S_ISDIR(after.st_mode)
            or not _same_identity(before, opened)
            or not _same_identity(opened, after)
        ):
            raise VisualEvidenceError(f"{label} changed while being opened")
        return descriptor
    except BaseException:
        os.close(descriptor)
        raise


def _revalidate_directory_entry(
    parent_fd: int,
    name: str,
    descriptor: int,
    *,
    label: str,
) -> None:
    try:
        opened = os.fstat(descriptor)
        current = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
    except OSError as error:
        raise VisualEvidenceError(f"cannot revalidate {label}") from error
    if (
        not stat.S_ISDIR(opened.st_mode)
        or not stat.S_ISDIR(current.st_mode)
        or not _same_identity(opened, current)
    ):
        raise VisualEvidenceError(f"{label} pathname changed during publication")


def _revalidate_directory_path(directory: Path, descriptor: int, *, label: str) -> None:
    try:
        opened = os.fstat(descriptor)
        current = directory.lstat()
    except OSError as error:
        raise VisualEvidenceError(f"cannot revalidate {label}") from error
    if (
        not stat.S_ISDIR(opened.st_mode)
        or not stat.S_ISDIR(current.st_mode)
        or not _same_identity(opened, current)
    ):
        raise VisualEvidenceError(f"{label} pathname changed during access")


def _revalidate_regular_entry(
    directory_fd: int,
    name: str,
    descriptor: int,
    *,
    label: str,
    expected_size: int,
) -> None:
    try:
        opened = os.fstat(descriptor)
        current = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
    except OSError as error:
        raise VisualEvidenceError(f"cannot revalidate {label}") from error
    if (
        not stat.S_ISREG(opened.st_mode)
        or not stat.S_ISREG(current.st_mode)
        or opened.st_size != expected_size
        or not _same_file_state(opened, current)
    ):
        raise VisualEvidenceError(f"{label} pathname changed during publication")


def _regular_bytes_at(
    directory_fd: int,
    name: str,
    *,
    label: str,
    maximum_bytes: int,
) -> bytes:
    """Read a bounded regular file through a pinned directory descriptor."""

    if not name or Path(name).name != name:
        raise VisualEvidenceError(f"{label} has an unsafe filename")
    descriptor = -1
    try:
        before = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
        if not stat.S_ISREG(before.st_mode) or before.st_size < 0 or before.st_size > maximum_bytes:
            raise VisualEvidenceError(f"{label} must be a bounded regular non-symlink file")
        descriptor = os.open(
            name,
            os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW,
            dir_fd=directory_fd,
        )
        opened = os.fstat(descriptor)
    except OSError as error:
        if descriptor >= 0:
            os.close(descriptor)
        raise VisualEvidenceError(f"cannot inspect {label}") from error
    try:
        if (
            not stat.S_ISREG(before.st_mode)
            or not stat.S_ISREG(opened.st_mode)
            or not _same_identity(before, opened)
            or opened.st_size < 0
            or opened.st_size > maximum_bytes
        ):
            raise VisualEvidenceError(f"{label} must be a bounded regular non-symlink file")

        chunks: list[bytes] = []
        remaining = maximum_bytes + 1
        while remaining > 0:
            chunk = os.read(descriptor, min(64 * 1024, remaining))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        data = b"".join(chunks)
        after_read = os.fstat(descriptor)
        try:
            current = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
        except OSError as error:
            raise VisualEvidenceError(f"{label} changed while being read") from error
        if (
            len(data) > maximum_bytes
            or len(data) != opened.st_size
            or not _same_file_state(opened, after_read)
            or not _same_file_state(after_read, current)
        ):
            raise VisualEvidenceError(f"{label} changed while being read")
        return data
    except OSError as error:
        raise VisualEvidenceError(f"cannot read {label}") from error
    finally:
        os.close(descriptor)


def _regular_bytes(path: Path, *, label: str, maximum_bytes: int) -> bytes:
    parent_fd = _open_directory_fd(path.parent, label=f"{label} parent directory")
    try:
        data = _regular_bytes_at(
            parent_fd,
            path.name,
            label=label,
            maximum_bytes=maximum_bytes,
        )
        _revalidate_directory_path(
            path.parent,
            parent_fd,
            label=f"{label} parent directory",
        )
        return data
    finally:
        os.close(parent_fd)


def _runtime_paths() -> tuple[Path, ...]:
    paths = [REPOSITORY_ROOT / "pyproject.toml"]
    paths.extend(sorted((REPOSITORY_ROOT / "src" / "shardlift").glob("*.py")))
    paths.append(REPOSITORY_ROOT / "src" / "shardlift" / "py.typed")
    relative = tuple(
        sorted(
            (path.relative_to(REPOSITORY_ROOT) for path in paths),
            key=lambda item: item.as_posix(),
        )
    )
    if len(relative) != len(set(relative)):
        raise VisualEvidenceError("runtime source inventory contains duplicate paths")
    return relative


def _runtime_tree_sha256(files: tuple[FileDigest, ...]) -> str:
    digest = hashlib.sha256()
    digest.update(RUNTIME_TREE_DOMAIN)
    for item in files:
        encoded_path = item.path.encode("utf-8", errors="strict")
        digest.update(len(encoded_path).to_bytes(4, "big"))
        digest.update(encoded_path)
        digest.update(bytes.fromhex(item.sha256))
    return digest.hexdigest()


def _current_runtime_files() -> tuple[FileDigest, ...]:
    records: list[FileDigest] = []
    for relative in _runtime_paths():
        data = _regular_bytes(
            REPOSITORY_ROOT / relative,
            label=f"runtime source {relative.as_posix()}",
            maximum_bytes=MAX_SOURCE_BYTES,
        )
        records.append(FileDigest(path=relative.as_posix(), sha256=_sha256(data)))
    return tuple(records)


def _git_command(
    arguments: tuple[str, ...], *, check: bool = True
) -> subprocess.CompletedProcess[bytes]:
    try:
        completed = subprocess.run(
            ("git", *arguments),
            cwd=REPOSITORY_ROOT,
            check=False,
            capture_output=True,
            timeout=COMMAND_TIMEOUT_SECONDS,
        )
    except (OSError, subprocess.SubprocessError) as error:
        raise VisualEvidenceError("Git provenance check could not execute") from error
    if check and (completed.returncode != 0 or completed.stderr):
        raise VisualEvidenceError("Git provenance check failed")
    return completed


def _bind_runtime_to_revision(revision: str, files: tuple[FileDigest, ...]) -> None:
    if LOWER_GIT_SHA.fullmatch(revision) is None:
        raise VisualEvidenceError("expected runtime revision must be a full lowercase Git SHA")
    ancestor = _git_command(("merge-base", "--is-ancestor", revision, "HEAD"), check=False)
    if ancestor.returncode != 0:
        raise VisualEvidenceError("captured runtime revision is not an ancestor of HEAD")
    for item in files:
        current = _regular_bytes(
            REPOSITORY_ROOT / item.path,
            label=f"runtime source {item.path}",
            maximum_bytes=MAX_SOURCE_BYTES,
        )
        try:
            retained = subprocess.run(
                ("git", "show", f"{revision}:{item.path}"),
                cwd=REPOSITORY_ROOT,
                check=False,
                capture_output=True,
                timeout=COMMAND_TIMEOUT_SECONDS,
            )
        except (OSError, subprocess.SubprocessError) as error:
            raise VisualEvidenceError("cannot read captured runtime source from Git") from error
        if retained.returncode != 0 or retained.stderr or retained.stdout != current:
            raise VisualEvidenceError(
                f"current runtime source {item.path} differs from the captured revision"
            )


def _capture_cli_summary(directory: Path) -> tuple[bytes, dict[str, JSONValue]]:
    script = (
        "import sys\n"
        "from shardlift.cli import main\n"
        "raise SystemExit(main(['verify-bundle','--bundle-directory',sys.argv[1]]))\n"
    )
    environment = {
        "LC_ALL": "C.UTF-8",
        "PATH": os.environ.get("PATH", ""),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONHASHSEED": "0",
        "PYTHONNOUSERSITE": "1",
        "PYTHONSAFEPATH": "1",
        "TZ": "UTC",
    }
    try:
        completed = subprocess.run(
            (sys.executable, "-I", "-B", "-c", script, os.fspath(directory)),
            cwd=REPOSITORY_ROOT,
            env=environment,
            check=False,
            capture_output=True,
            timeout=COMMAND_TIMEOUT_SECONDS,
        )
    except (OSError, subprocess.SubprocessError) as error:
        raise VisualEvidenceError("verify-bundle capture could not execute") from error
    if (
        completed.returncode != 0
        or completed.stderr
        or not completed.stdout
        or len(completed.stdout) > MAX_CLI_BYTES
    ):
        raise VisualEvidenceError("verify-bundle capture failed or emitted unsafe streams")
    value = _decode_canonical(completed.stdout, label="verify-bundle stdout", exact_stdout=True)
    summary = _closed(
        value,
        label="verify-bundle summary",
        fields=frozenset(
            (
                "schema",
                "status",
                "verification",
                "evidence",
                "recorded_fault",
                "recorded_final_checkpoint",
                "recorded_evaluation",
                "recorded_source",
            )
        ),
    )
    if (
        summary["schema"] != SUMMARY_SCHEMA
        or summary["status"] != "ok"
        or "/home/" in completed.stdout.decode("utf-8")
    ):
        raise VisualEvidenceError("verify-bundle stdout has unexpected semantics")
    return completed.stdout, summary


def _summary_claims(summary: dict[str, JSONValue]) -> dict[str, JSONValue]:
    return _closed(
        summary["verification"],
        label="summary verification",
        fields=frozenset(
            (
                "authenticity",
                "canonical_bytes",
                "cross_record_bindings",
                "freshness",
                "local_file_identity_stable",
                "ml_provenance",
                "rollback_resistance",
                "scope",
            )
        ),
    )


def _validate_summary(
    summary: dict[str, JSONValue],
    run: RunEvidence,
    runtime: RuntimeEvidence,
) -> None:
    summary = _closed(
        summary,
        label="verify-bundle summary",
        fields=frozenset(
            (
                "schema",
                "status",
                "verification",
                "evidence",
                "recorded_fault",
                "recorded_final_checkpoint",
                "recorded_evaluation",
                "recorded_source",
            )
        ),
    )
    if summary["schema"] != SUMMARY_SCHEMA or summary["status"] != "ok":
        raise VisualEvidenceError(f"{run.run_id} summary schema or status changed")
    claims = _summary_claims(summary)
    expected_claims: dict[str, JSONValue] = {
        "authenticity": "not-established",
        "canonical_bytes": True,
        "cross_record_bindings": True,
        "freshness": "not-established",
        "local_file_identity_stable": True,
        "ml_provenance": "not-recomputed",
        "rollback_resistance": "not-established",
        "scope": "structural",
    }
    if claims != expected_claims:
        raise VisualEvidenceError(f"{run.run_id} summary claim boundary changed")
    evidence_hashes = _closed(
        summary["evidence"],
        label="summary evidence hashes",
        fields=frozenset(
            (
                "audit_body_sha256",
                "recovered_evaluation_sha256",
                "recovery_evidence_sha256",
                "reference_evaluation_sha256",
            )
        ),
    )
    artifacts = {item.name: item.sha256 for item in run.artifacts}
    # The audit summary exposes its canonical body digest; the other three
    # fields expose whole-file identities and therefore bind to artifact rows.
    expected_evidence_hashes: dict[str, JSONValue] = {
        "audit_body_sha256": run.audit_body_sha256,
        "recovered_evaluation_sha256": artifacts["recovered-evaluation.json"],
        "recovery_evidence_sha256": artifacts["recovery-evidence.json"],
        "reference_evaluation_sha256": artifacts["reference-evaluation.json"],
    }
    if evidence_hashes != expected_evidence_hashes:
        raise VisualEvidenceError(f"{run.run_id} summary evidence hashes differ")
    recorded_fault = _closed(
        summary["recorded_fault"],
        label="recorded fault summary",
        fields=frozenset(("barrier", "candidate_installed", "recovery_source", "replayed_steps")),
    )
    final = _closed(
        summary["recorded_final_checkpoint"],
        label="recorded final checkpoint summary",
        fields=frozenset(
            (
                "commit_sha256",
                "generation",
                "global_step",
                "logical_state_sha256",
                "world_size",
            )
        ),
    )
    evaluation = _closed(
        summary["recorded_evaluation"],
        label="recorded evaluation summary",
        fields=frozenset(
            (
                "accuracy_binary64",
                "exact_logits_match",
                "loss_binary64",
                "macro_f1_binary64",
                "probe_logits_sha256",
                "sample_count",
            )
        ),
    )
    source = _closed(
        summary["recorded_source"],
        label="recorded source summary",
        fields=frozenset(("git_dirty", "git_revision")),
    )
    expected_final = _checkpoint(run, "final")
    if (
        recorded_fault["barrier"] != run.barrier
        or recorded_fault["candidate_installed"] is not run.candidate_installed
        or recorded_fault["recovery_source"] != run.recovery_source
        or recorded_fault["replayed_steps"] != run.replayed_steps
        or final["commit_sha256"] != expected_final.commit_sha256
        or final["generation"] != expected_final.generation
        or final["global_step"] != expected_final.global_step
        or final["logical_state_sha256"] != expected_final.logical_state_sha256
        or final["world_size"] != expected_final.world_size
        or evaluation["sample_count"] != run.sample_count
        or evaluation["exact_logits_match"] is not run.exact_logits_match
        or evaluation["probe_logits_sha256"] != run.reference_logits_sha256
        or source["git_dirty"] is not False
        or source["git_revision"] != runtime.recorded_git_revision
    ):
        raise VisualEvidenceError(f"{run.run_id} CLI summary differs from captured evidence")


def _run_from_bundle(
    *,
    run_id: str,
    bundle: object,
    cli_capture: bytes,
) -> RunEvidence:
    from shardlift.audit import AuditWorkerGroup, encode_audit
    from shardlift.demo_artifacts import DemoArtifactBundle
    from shardlift.demo_recovery_process import encode_recovery_evidence
    from shardlift.evaluation import encode_evaluation_evidence

    if type(bundle) is not DemoArtifactBundle:
        raise VisualEvidenceError("bundle verifier returned an unexpected type")
    verified = bundle
    body = verified.audit.body
    groups: list[WorkerGroupEvidence] = []
    for raw_group, expected_count in (
        (AuditWorkerGroup.W4_COLD, 4),
        (AuditWorkerGroup.W4_STEP2, 4),
        (AuditWorkerGroup.W4_STEP3, 4),
        (AuditWorkerGroup.W4_RECOVERED, 4),
        (AuditWorkerGroup.W3_CONTINUATION, 3),
    ):
        ranks = sorted(
            worker.rank for worker in body.processes.workers if worker.group is raw_group
        )
        if ranks != list(range(expected_count)):
            raise VisualEvidenceError(f"{run_id} worker ranks are not complete")
        groups.append(WorkerGroupEvidence(group=raw_group.value, workers=len(ranks)))
    checkpoints = tuple(
        CheckpointEvidence(
            stage=stage,
            generation=getattr(body.checkpoints, stage).generation,
            global_step=getattr(body.checkpoints, stage).global_step,
            world_size=getattr(body.checkpoints, stage).world_size,
            commit_sha256=getattr(body.checkpoints, stage).commit_sha256,
            logical_state_sha256=getattr(body.checkpoints, stage).logical_state_sha256,
        )
        for stage in CHECKPOINT_STAGES
    )
    states = tuple(
        StateEvidence(
            stage=stage,
            world_size=getattr(body.states, stage).world_size,
            logical_state_sha256=getattr(body.states, stage).logical_state_sha256,
        )
        for stage in STATE_STAGES
    )
    encoded_artifacts = (
        encode_evaluation_evidence(verified.reference_evaluation),
        encode_evaluation_evidence(verified.recovered_evaluation),
        encode_recovery_evidence(verified.recovery_evidence),
        encode_audit(verified.audit),
    )
    artifacts = tuple(
        ArtifactEvidence(name=name, bytes_count=len(data), sha256=_sha256(data))
        for name, data in zip(ARTIFACT_NAMES, encoded_artifacts, strict=True)
    )
    publisher = body.processes.publisher
    recovery = body.processes.recovery
    return RunEvidence(
        run_id=run_id,
        barrier=verified.recovery_evidence.barrier.value,
        cli_capture_sha256=_sha256(cli_capture),
        audit_body_sha256=verified.audit.body_sha256,
        transcript_sha256=body.fault.transcript_sha256,
        transcript_events=len(body.fault.transcript),
        acknowledged_events=body.fault.acknowledged_events,
        target_index=body.fault.target_index,
        target_ack=body.fault.target_ack,
        publisher_signal=publisher.signal,
        publisher_returncode=publisher.returncode,
        publisher_reaped=publisher.reaped,
        recovery_returncode=recovery.returncode,
        recovery_reaped=recovery.reaped,
        worker_groups=tuple(groups),
        candidate_installed=body.checkpoints.candidate_installed,
        recovery_source=body.checkpoints.recovery_source,
        replayed_steps=body.checkpoints.replayed_steps,
        checkpoints=checkpoints,
        baseline_trace_sha256=body.ledger.baseline_trace_sha256,
        recovered_trace_sha256=body.ledger.recovered_trace_sha256,
        continued_trace_sha256=body.ledger.continued_trace_sha256,
        committed_batches=body.ledger.committed_batches,
        replayed_batches=body.ledger.replayed_batches,
        states=states,
        sample_count=body.evaluation.sample_count,
        exact_logits_match=body.evaluation.exact_logits_match,
        probe_sha256=body.evaluation.probe_sha256,
        reference_logits_sha256=body.evaluation.reference_logits_sha256,
        recovered_logits_sha256=body.evaluation.recovered_logits_sha256,
        artifacts=artifacts,
    )


def capture_evidence(
    file_fsync_directory: Path,
    rename_directory: Path,
    *,
    expected_runtime_revision: str,
) -> tuple[VisualEvidence, dict[str, bytes]]:
    """Verify two retained runs and return a path-free local snapshot."""

    from shardlift.cli import _verify_bundle_summary
    from shardlift.demo_artifacts import DemoArtifactBundle, verify_bundle

    directories = {
        "file-fsync": file_fsync_directory,
        "rename": rename_directory,
    }
    bundles: dict[str, DemoArtifactBundle] = {}
    captures: dict[str, bytes] = {}
    summaries: dict[str, dict[str, JSONValue]] = {}
    for run_id in RUN_IDS:
        directory = directories[run_id]
        if not directory.is_absolute() or ".." in directory.parts:
            raise VisualEvidenceError("retained run paths must be normalized absolute paths")
        bundles[run_id] = verify_bundle(directory)
        cli_capture, summary = _capture_cli_summary(directory)
        direct_summary = cast(JSONValue, _verify_bundle_summary(bundles[run_id]))
        if _canonical_bytes(direct_summary) + b"\n" != cli_capture:
            raise VisualEvidenceError(f"{run_id} CLI capture differs from direct summary")
        captures[run_id] = cli_capture
        summaries[run_id] = summary

    runs = tuple(
        _run_from_bundle(
            run_id=run_id,
            bundle=bundles[run_id],
            cli_capture=captures[run_id],
        )
        for run_id in RUN_IDS
    )
    environments = tuple(bundles[run_id].audit.body.environment for run_id in RUN_IDS)
    first_environment = environments[0]
    if (
        any(environment != first_environment for environment in environments[1:])
        or first_environment.git_revision != expected_runtime_revision
        or first_environment.git_dirty
    ):
        raise VisualEvidenceError("retained runs do not share the expected clean runtime")
    runtime_files = _current_runtime_files()
    _bind_runtime_to_revision(expected_runtime_revision, runtime_files)
    runtime = RuntimeEvidence(
        recorded_git_revision=expected_runtime_revision,
        recorded_git_dirty=False,
        python_version=first_environment.python_version,
        torch_version=first_environment.torch_version,
        tree_sha256=_runtime_tree_sha256(runtime_files),
        files=runtime_files,
    )
    evidence = VisualEvidence(runtime=runtime, runs=runs)
    validate_evidence(evidence)
    for run in runs:
        _validate_summary(summaries[run.run_id], run, runtime)
    return evidence, captures


def _escape(value: object) -> str:
    return html.escape(str(value), quote=True)


def _svg_text(
    x: int,
    y: int,
    value: object,
    *,
    size: int = MIN_FONT_SIZE,
    color: str = TEXT,
    weight: int = 400,
    anchor: str = "start",
) -> str:
    if size < MIN_FONT_SIZE:
        raise VisualEvidenceError("renderer requested text below the minimum font size")
    return (
        f'<text x="{x}" y="{y}" fill="{color}" font-family="ui-monospace, '
        f'SFMono-Regular, Menlo, Consolas, monospace" font-size="{size}" '
        f'font-weight="{weight}" text-anchor="{anchor}">{_escape(value)}</text>'
    )


def _rect(
    x: int,
    y: int,
    width: int,
    height: int,
    *,
    fill: str = PANEL,
    stroke: str = LINE,
    radius: int = 14,
) -> str:
    return (
        f'<rect x="{x}" y="{y}" width="{width}" height="{height}" rx="{radius}" '
        f'fill="{fill}" stroke="{stroke}" stroke-width="2"/>'
    )


def _line(x1: int, y1: int, x2: int, y2: int, *, color: str = LINE, width: int = 2) -> str:
    return (
        f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{width}"/>'
    )


def _arrow(x1: int, y1: int, x2: int, y2: int, *, color: str = CYAN) -> str:
    direction = 1 if x2 >= x1 else -1
    tip = x2
    base = x2 - direction * 10
    return (
        _line(x1, y1, x2, y2, color=color, width=3)
        + f'<polyline points="{base},{y2 - 6} {tip},{y2} {base},{y2 + 6}" '
        f'fill="none" stroke="{color}" stroke-width="3"/>'
    )


def _arrow_down(x: int, y1: int, y2: int, *, color: str = CYAN) -> str:
    direction = 1 if y2 >= y1 else -1
    tip = y2
    base = y2 - direction * 10
    return (
        _line(x, y1, x, y2, color=color, width=3)
        + f'<polyline points="{x - 6},{base} {x},{tip} {x + 6},{base}" '
        f'fill="none" stroke="{color}" stroke-width="3"/>'
    )


def _elbow_arrow_up(
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    *,
    color: str = CYAN,
) -> str:
    route_y = max(y1, y2) + 20
    base = y2 + 10
    return (
        f'<polyline points="{x1},{y1} {x1},{route_y} {x2},{route_y} {x2},{y2}" '
        f'fill="none" stroke="{color}" stroke-width="3"/>'
        + f'<polyline points="{x2 - 6},{base} {x2},{y2} {x2 + 6},{base}" '
        f'fill="none" stroke="{color}" stroke-width="3"/>'
    )


def _footer(width: int, height: int, revision: str) -> str:
    return (
        _line(40, height - 90, width - 40, height - 90)
        + _svg_text(
            40,
            height - 57,
            f"Captured local structural evidence · runtime rev {revision[:7]}",
            color=MUTED,
        )
        + _svg_text(
            40,
            height - 24,
            "Not established: authenticity · freshness · rollback · package binding · ML recomputation",
            color=MUTED,
        )
    )


def _source_footer(width: int, height: int, revision: str) -> str:
    return (
        _line(40, height - 90, width - 40, height - 90)
        + _svg_text(
            40,
            height - 57,
            f"Source-derived protocol · runtime rev {revision[:7]} · RFC 0001",
            color=MUTED,
        )
        + _svg_text(
            40,
            height - 24,
            "Explains the implemented path; does not attest that every retained run reached every step",
            color=MUTED,
        )
    )


def _mixed_footer(width: int, height: int, revision: str) -> str:
    return (
        _line(40, height - 90, width - 40, height - 90)
        + _svg_text(
            40,
            height - 57,
            f"Mixed view · runtime rev {revision[:7]} · recorded fields + source/tool structure",
            color=MUTED,
        )
        + _svg_text(
            40,
            height - 24,
            "Not established: authenticity · freshness · rollback · package binding · ML recomputation",
            color=MUTED,
        )
    )


def _svg_document(
    *,
    title: str,
    description: str,
    width: int,
    height: int,
    body: str,
) -> bytes:
    document = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-labelledby="title desc">'
        f'<title id="title">{_escape(title)}</title>'
        f'<desc id="desc">{_escape(description)}</desc>'
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="{BACKGROUND}"/>'
        f"{body}</svg>\n"
    )
    encoded = document.encode("utf-8")
    validate_svg(encoded, label=title)
    return encoded


def _digest_prefix(value: str) -> str:
    return f"{value[:12]}…"


def _run_title(run: RunEvidence) -> str:
    return "file-fsync kill" if run.run_id == "file-fsync" else "rename kill"


def render_setup_workflow(evidence: VisualEvidence) -> bytes:
    width, height = 1200, 490
    revision = evidence.runtime.recorded_git_revision
    body = _svg_text(
        40, 52, "Reproduce the local evidence workflow", size=28, weight=700
    ) + _svg_text(
        40,
        82,
        "Captured and mixed result views start from two structurally verified retained bundles.",
        color=MUTED,
    )
    cards = (
        ("1", "Clean source", f"rev {revision[:7]}"),
        ("2", "Retained runs", "two barriers"),
        ("3", "Structural check", "bound records"),
        ("4", "Path-free data", "exact stdout"),
        ("5", "Render + check", "byte equality"),
    )
    x_positions = (40, 267, 494, 721, 948)
    for index, ((number, heading, detail), x) in enumerate(zip(cards, x_positions, strict=True)):
        body += _rect(x, 145, 210, 150, fill=PANEL if index % 2 == 0 else PANEL_ALT)
        body += _svg_text(x + 18, 178, number, size=20, color=CYAN, weight=700)
        body += _svg_text(x + 18, 218, heading, size=18, weight=700)
        body += _svg_text(x + 18, 254, detail, color=MUTED)
        if index < len(cards) - 1:
            body += _arrow(x + 210, 220, x_positions[index + 1] - 8, 220)
    body += _svg_text(
        40,
        335,
        f"Recorded runtime: Python {evidence.runtime.python_version} · Torch {evidence.runtime.torch_version}",
        color=BLUE,
        weight=700,
    )
    body += _mixed_footer(width, height, revision)
    return _svg_document(
        title="ShardLift local evidence reproduction workflow",
        description=(
            "Clean runtime source is bound to two retained run records, structural bundle "
            "verification, path-free capture, and deterministic rendering checks."
        ),
        width=width,
        height=height,
        body=body,
    )


def render_commit_protocol(evidence: VisualEvidence) -> bytes:
    width, height = 1200, 700
    body = _svg_text(
        40,
        52,
        "Checkpoint commit protocol + two fail-stop barriers",
        size=28,
        weight=700,
    ) + _svg_text(
        40,
        82,
        "Source-derived writer order; red labels mark the two retained demo targets.",
        color=MUTED,
    )
    top_cards = (
        ("1 · staging", "private staging", "parent dir fsync", PURPLE),
        ("2 · objects", "fsync + install", "fanout dir fsync", BLUE),
        ("3 · manifest", "fsync + install", "manifests/ fsync", BLUE),
        ("4 · commit file", "staged file fsync", "KILL A · uninstalled", RED),
    )
    x_positions = (40, 320, 600, 880)
    for index, ((heading, first, second, accent), x) in enumerate(
        zip(top_cards, x_positions, strict=True)
    ):
        body += _rect(x, 125, 240, 155, fill=PANEL if index % 2 == 0 else PANEL_ALT, stroke=accent)
        body += _svg_text(x + 18, 164, heading, color=accent, weight=700)
        body += _svg_text(x + 18, 205, first)
        body += _svg_text(x + 18, 241, second, color=RED if accent == RED else MUTED)
        if index < len(top_cards) - 1:
            body += _arrow(x + 240, 203, x_positions[index + 1] - 8, 203, color=LINE)
    body += _arrow_down(1000, 280, 350, color=LINE)

    bottom_cards = (
        ("recovery", "scan commit chain", "hint cannot promote", GREEN),
        ("7 · LATEST", "best-effort hint", "replace + refs fsync", PURPLE),
        ("6 · commits/ fsync", "durability barrier", "transaction complete", GREEN),
        ("5 · commit install", "no-replace rename", "KILL B · visible", RED),
    )
    for index, ((heading, first, second, accent), x) in enumerate(
        zip(bottom_cards, x_positions, strict=True)
    ):
        body += _rect(x, 360, 240, 155, fill=PANEL if index % 2 == 0 else PANEL_ALT, stroke=accent)
        body += _svg_text(x + 18, 399, heading, color=accent, weight=700)
        body += _svg_text(x + 18, 440, first)
        body += _svg_text(x + 18, 476, second, color=RED if accent == RED else MUTED)
        if index > 0:
            body += _arrow(x, 438, x_positions[index - 1] + 248, 438, color=LINE)
    body += _svg_text(
        600,
        560,
        "Commit records are authority · refs/LATEST is rebuildable · rename is not a power-cut claim",
        color=CYAN,
        weight=700,
        anchor="middle",
    )
    body += _source_footer(width, height, evidence.runtime.recorded_git_revision)
    return _svg_document(
        title="ShardLift checkpoint commit protocol",
        description=(
            "A source-derived two-row sequence shows private staging, immutable objects and "
            "manifest, commit file fsync, commit installation, directory fsync, the LATEST "
            "hint, recovery authority, and both fail-stop barriers."
        ),
        width=width,
        height=height,
        body=body,
    )


def render_terminal_evidence(evidence: VisualEvidence) -> bytes:
    width, height = 1200, 700
    body = _svg_text(
        40, 52, "Exact verify-bundle captures · normalized view", size=28, weight=700
    ) + _svg_text(
        40,
        82,
        "The committed JSON files preserve exact stdout; this view selects only bounded fields.",
        color=MUTED,
    )
    for run, x in zip(evidence.runs, (40, 620), strict=True):
        final = _checkpoint(run, "final")
        body += _rect(x, 120, 540, 455, fill="#091521", stroke=LINE)
        body += _svg_text(x + 22, 158, "$ shardlift verify-bundle", color=GREEN)
        body += _svg_text(
            x + 22,
            188,
            f"  --bundle-directory <{run.run_id}-run>",
            color=GREEN,
        )
        lines = (
            ("status", "ok", GREEN),
            ("scope", "structural", CYAN),
            ("barrier", run.barrier, TEXT),
            ("candidate_installed", str(run.candidate_installed).lower(), TEXT),
            ("recovery_source", run.recovery_source, TEXT),
            ("replayed_steps", run.replayed_steps, AMBER if run.replayed_steps else GREEN),
            (
                "final",
                f"generation={final.generation} step={final.global_step} W{final.world_size}",
                BLUE,
            ),
            ("exact_logits_match", "true", GREEN),
            ("capture sha256", _digest_prefix(run.cli_capture_sha256), MUTED),
        )
        for line_index, (label, value, color) in enumerate(lines):
            y = 230 + line_index * 34
            body += _svg_text(x + 22, y, f"{label}:", color=MUTED)
            body += _svg_text(x + 245, y, value, color=color, weight=700)
    body += _footer(width, height, evidence.runtime.recorded_git_revision)
    return _svg_document(
        title="Structurally verified ShardLift CLI evidence",
        description=(
            "Two normalized terminal panels show path-free fields from exact canonical "
            "verify-bundle stdout for both crash barriers."
        ),
        width=width,
        height=height,
        body=body,
    )


def render_process_topology(evidence: VisualEvidence) -> bytes:
    width, height = 1200, 700
    run = evidence.runs[0]
    body = (
        _svg_text(40, 52, "Process topology + recorded exits", size=28, weight=700)
        + _svg_text(
            40,
            82,
            "Source-derived order · 19 recorded exits (4 + 4 + 4 + 4 + 3)",
            color=MUTED,
        )
        + _rect(350, 115, 500, 75, fill=PANEL_ALT, stroke=PURPLE)
        + _svg_text(
            600, 148, "parent orchestrator / supervisor", size=20, weight=700, anchor="middle"
        )
        + _svg_text(600, 177, "owns lifecycle and evidence authority", color=MUTED, anchor="middle")
        + _svg_text(
            600,
            230,
            "Sequential coordinator children — these sessions are not concurrent",
            color=CYAN,
            weight=700,
            anchor="middle",
        )
    )
    x_positions = (40, 270, 500, 730, 960)
    for index, (group, x) in enumerate(zip(run.worker_groups, x_positions, strict=True)):
        body += _rect(x, 255, 200, 125, fill=PANEL if index % 2 == 0 else PANEL_ALT)
        body += _svg_text(x + 100, 292, group.group, color=CYAN, weight=700, anchor="middle")
        body += _svg_text(x + 100, 330, "coordinator", color=MUTED, anchor="middle")
        body += _svg_text(
            x + 100,
            362,
            f"{group.workers} direct workers",
            size=20,
            weight=700,
            anchor="middle",
        )
        if index < len(run.worker_groups) - 1:
            body += _arrow(x + 200, 318, x_positions[index + 1] - 8, 318, color=LINE)
    body += _svg_text(
        600,
        425,
        "Crash / recovery boundary between w4-step3 and w4-recovered",
        color=MUTED,
        anchor="middle",
    )
    body += _rect(190, 450, 350, 100, fill=PANEL, stroke=RED)
    body += _svg_text(365, 486, "isolated checkpoint publisher", weight=700, anchor="middle")
    body += _svg_text(
        365,
        522,
        f"SIGKILL {run.publisher_signal} · return {run.publisher_returncode} · reaped",
        color=RED,
        anchor="middle",
    )
    body += _rect(660, 450, 350, 100, fill=PANEL, stroke=GREEN)
    body += _svg_text(835, 486, "fresh recovery child", weight=700, anchor="middle")
    body += _svg_text(
        835,
        514,
        f"return {run.recovery_returncode} · reaped",
        color=GREEN,
        anchor="middle",
    )
    body += _svg_text(835, 540, "evidence complete", color=GREEN, anchor="middle")
    body += _arrow(550, 500, 650, 500)
    body += _mixed_footer(width, height, evidence.runtime.recorded_git_revision)
    return _svg_document(
        title="ShardLift process topology and recorded exits",
        description=(
            "Source-derived relationships connect the parent, five sequential coordinator "
            "children, publisher, and recovery child; counts and exits are recorded fields."
        ),
        width=width,
        height=height,
        body=body,
    )


def render_recovery_outcomes(evidence: VisualEvidence) -> bytes:
    width, height = 1200, 600
    body = _svg_text(
        40, 52, "Two barriers · two recorded recovery outcomes", size=28, weight=700
    ) + _svg_text(
        40,
        82,
        "Candidate visibility, selected generation, and replay are recorded together.",
        color=MUTED,
    )
    for run, x, accent in zip(evidence.runs, (40, 620), (AMBER, GREEN), strict=True):
        selected = _checkpoint(run, "selected")
        final = _checkpoint(run, "final")
        body += _rect(x, 120, 540, 330, fill=PANEL, stroke=accent)
        body += _svg_text(x + 25, 160, _run_title(run), size=22, color=accent, weight=700)
        rows = (
            ("barrier", run.barrier),
            ("candidate installed", str(run.candidate_installed).lower()),
            ("selected", f"g{selected.generation} · step {selected.global_step} · W4"),
            ("recovery source", run.recovery_source),
            ("replayed batches", str(run.replayed_steps)),
            ("final", f"g{final.generation} · step {final.global_step} · W3"),
        )
        for row_index, (label, value) in enumerate(rows):
            y = 205 + row_index * 40
            body += _svg_text(x + 25, y, label, color=MUTED)
            body += _svg_text(x + 250, y, value, weight=700)
    body += _footer(width, height, evidence.runtime.recorded_git_revision)
    return _svg_document(
        title="ShardLift recorded recovery outcomes",
        description=(
            "Side-by-side cards compare candidate visibility, selected checkpoint, recovery "
            "source, replay count, and final state for both crash barriers."
        ),
        width=width,
        height=height,
        body=body,
    )


def render_fault_transcript(evidence: VisualEvidence) -> bytes:
    width, height = 1200, 620
    body = _svg_text(
        40,
        52,
        "Fault transcript · acknowledged prefix + terminal target",
        size=28,
        weight=700,
    ) + _svg_text(
        40,
        82,
        "The target callout is widened for legibility; counts and indices are recorded exactly.",
        color=MUTED,
    )
    for row, run in enumerate(evidence.runs):
        y = 145 + row * 155
        body += _svg_text(40, y, _run_title(run), size=20, weight=700)
        body += _svg_text(
            1160,
            y,
            f"{run.transcript_events} events · sha256 prefix {_digest_prefix(run.transcript_sha256)}",
            color=MUTED,
            anchor="end",
        )
        body += _rect(40, y + 28, 820, 52, fill=BLUE, stroke=BLUE, radius=8)
        body += _svg_text(
            55,
            y + 61,
            f"events 0…{run.target_index - 1} · {run.acknowledged_events} acknowledged",
            color=BACKGROUND,
            weight=700,
        )
        body += _rect(872, y + 22, 16, 64, fill=RED, stroke=RED, radius=4)
        body += _arrow(900, y + 54, 940, y + 54, color=RED)
        body += _svg_text(
            955,
            y + 47,
            f"event {run.target_index} · no ACK",
            color=RED,
            weight=700,
        )
        body += _svg_text(
            955,
            y + 76,
            f"SIGKILL {run.publisher_signal} · reaped",
            color=GREEN,
            weight=700,
        )
    body += _svg_text(
        40,
        465,
        (
            "Recorded target delta: rename reaches one additional acknowledged event "
            "after file-fsync"
        ),
        color=CYAN,
    )
    body += _footer(width, height, evidence.runtime.recorded_git_revision)
    return _svg_document(
        title="ShardLift recorded fault transcripts",
        description=(
            "Two transcript diagrams show exact acknowledged prefixes, legibility-widened "
            "terminal targets, signal nine, and successful process reaping."
        ),
        width=width,
        height=height,
        body=body,
    )


def render_checkpoint_lineage(evidence: VisualEvidence) -> bytes:
    width, height = 1200, 850
    body = _svg_text(40, 52, "Recorded checkpoint lineage", size=28, weight=700) + _svg_text(
        40,
        82,
        (
            "Candidate installation status and selected alias are recorded for both runs; "
            "W4 → W3 roots match."
        ),
        color=MUTED,
    )
    node_x = (40, 275, 510, 745, 980)
    stages = ("genesis", "candidate", "selected", "reshard", "final")
    for row, run in enumerate(evidence.runs):
        y = 130 + row * 300
        body += _svg_text(40, y, _run_title(run), size=20, color=CYAN, weight=700)
        alias_source = "candidate" if run.candidate_installed else "genesis"
        body += _svg_text(
            1160,
            y,
            (
                f"candidate {'installed' if run.candidate_installed else 'uninstalled'} · "
                f"selected aliases {alias_source}"
            ),
            color=GREEN if run.candidate_installed else AMBER,
            anchor="end",
        )
        for index, (stage, x) in enumerate(zip(stages, node_x, strict=True)):
            checkpoint = _checkpoint(run, stage)
            selected = stage == "selected"
            uninstalled = stage == "candidate" and not run.candidate_installed
            stroke = (
                RED
                if uninstalled
                else (AMBER if selected else (GREEN if stage == "final" else LINE))
            )
            body += _rect(
                x,
                y + 28,
                180,
                145,
                fill=PANEL_ALT if selected else PANEL,
                stroke=stroke,
            )
            title_color = stroke if uninstalled or selected or stage == "final" else TEXT
            body += _svg_text(x + 14, y + 59, stage, color=title_color, weight=700)
            body += _svg_text(
                x + 14,
                y + 91,
                f"g{checkpoint.generation} · s{checkpoint.global_step} · W{checkpoint.world_size}",
            )
            body += _svg_text(x + 14, y + 122, "commit sha256", color=MUTED)
            body += _svg_text(
                x + 14,
                y + 151,
                _digest_prefix(checkpoint.commit_sha256),
                color=BLUE,
                weight=700,
            )
            if stage in ("genesis", "selected", "reshard"):
                next_index = index + 1
                body += _arrow(
                    x + 180,
                    y + 100,
                    node_x[next_index] - 8,
                    y + 100,
                    color=GREEN if stage != "genesis" else LINE,
                )
            elif stage == "candidate" and run.candidate_installed:
                body += _arrow(x + 180, y + 100, node_x[index + 1] - 8, y + 100, color=GREEN)
            elif stage == "candidate":
                body += _svg_text(
                    x + 205,
                    y + 107,
                    "X",
                    size=28,
                    color=RED,
                    weight=700,
                    anchor="middle",
                )
        if not run.candidate_installed:
            body += _elbow_arrow_up(
                node_x[0] + 90,
                y + 173,
                node_x[2] + 90,
                y + 173,
                color=GREEN,
            )
        reference = _checkpoint(run, "reference")
        body += _svg_text(
            40,
            y + 225,
            (
                f"uninterrupted W4 reference · g{reference.generation} · "
                f"step {reference.global_step} · logical sha256 prefix "
                f"{_digest_prefix(reference.logical_state_sha256)}"
            ),
            color=MUTED,
        )
    body += _footer(width, height, evidence.runtime.recorded_git_revision)
    return _svg_document(
        title="ShardLift recorded checkpoint lineage",
        description=(
            "The file-fsync lineage branches around an uninstalled candidate so selected aliases "
            "genesis; the rename lineage installs the candidate before reshard and continuation."
        ),
        width=width,
        height=height,
        body=body,
    )


def render_state_equivalence(evidence: VisualEvidence) -> bytes:
    width, height = 1200, 740
    body = _svg_text(
        40,
        52,
        "Projected logical-state continuity + fixed-probe logits",
        size=28,
        weight=700,
    ) + _svg_text(
        40,
        82,
        "This bounded projection records digest equality; ML provenance is not recomputed here.",
        color=MUTED,
    )
    for row, run in enumerate(evidence.runs):
        y = 125 + row * 235
        selected = _state(run, "selected_w4")
        resharded = _state(run, "resharded_w3")
        recovered = _state(run, "recovered_w4")
        final = _state(run, "final_w3")
        body += _rect(40, y, 1120, 205, fill=PANEL)
        body += _svg_text(65, y + 38, _run_title(run), size=20, color=CYAN, weight=700)
        pairs = (
            (
                "reshard preservation",
                f"selected W{selected.world_size}",
                f"resharded W{resharded.world_size}",
                selected.logical_state_sha256,
            ),
            (
                "continuation equivalence",
                f"recovered W{recovered.world_size}",
                f"final W{final.world_size}",
                recovered.logical_state_sha256,
            ),
        )
        for index, (label, left, right, digest) in enumerate(pairs):
            x = 65 + index * 390
            body += _svg_text(x, y + 78, label, color=MUTED)
            body += _svg_text(x, y + 111, left, weight=700)
            body += _svg_text(x + 178, y + 111, "=", color=GREEN, size=22, weight=700)
            body += _svg_text(x + 215, y + 111, right, weight=700)
            body += _svg_text(
                x, y + 143, f"logical sha256 prefix {_digest_prefix(digest)}", color=BLUE
            )
        body += _svg_text(865, y + 78, "fixed probes", color=MUTED)
        body += _svg_text(865, y + 111, "reference = recovered", color=GREEN, weight=700)
        body += _svg_text(865, y + 143, "128 x 10 FP32 logits", weight=700)
        body += _svg_text(
            865,
            y + 175,
            f"sha256 prefix {_digest_prefix(run.reference_logits_sha256)}",
            color=BLUE,
            weight=700,
        )
    body += _footer(width, height, evidence.runtime.recorded_git_revision)
    return _svg_document(
        title="ShardLift projected state equivalence",
        description=(
            "For each crash barrier, the projected selected and resharded logical roots match, "
            "the recovered and final roots match, and reference and recovered logits match."
        ),
        width=width,
        height=height,
        body=body,
    )


def render_ledger_continuity(evidence: VisualEvidence) -> bytes:
    width, height = 1200, 660
    body = _svg_text(
        40, 52, "Topology-normalized ledger continuity", size=28, weight=700
    ) + _svg_text(
        40,
        82,
        "Baseline, recovered, and W4→W3 continued traces bind the same committed sample sequence.",
        color=MUTED,
    )
    for column, run in enumerate(evidence.runs):
        x = 40 + column * 580
        body += _rect(x, 120, 540, 400, fill=PANEL)
        body += _svg_text(x + 24, 160, _run_title(run), size=21, color=CYAN, weight=700)
        traces = (
            ("baseline", run.baseline_trace_sha256),
            ("recovered", run.recovered_trace_sha256),
            ("continued W4→W3", run.continued_trace_sha256),
        )
        for index, (label, digest) in enumerate(traces):
            y = 212 + index * 82
            body += _svg_text(x + 24, y, label, color=MUTED)
            body += _svg_text(x + 210, y, _digest_prefix(digest), color=BLUE, weight=700)
            body += _svg_text(x + 455, y, "MATCH", color=GREEN, weight=700)
            if index < len(traces) - 1:
                body += _line(x + 30, y + 28, x + 510, y + 28)
        body += _rect(x + 24, 440, 225, 52, fill=PANEL_ALT, stroke=LINE, radius=8)
        body += _svg_text(
            x + 136,
            473,
            f"committed {run.committed_batches}",
            weight=700,
            anchor="middle",
        )
        body += _rect(x + 270, 440, 225, 52, fill=PANEL_ALT, stroke=LINE, radius=8)
        body += _svg_text(
            x + 382,
            473,
            f"replayed {run.replayed_batches}",
            color=AMBER if run.replayed_batches else GREEN,
            weight=700,
            anchor="middle",
        )
    body += _footer(width, height, evidence.runtime.recorded_git_revision)
    return _svg_document(
        title="ShardLift recorded ledger continuity",
        description=(
            "Both run cards show equal baseline, recovered, and continued trace digest "
            "prefixes with recorded committed and replayed batch counts."
        ),
        width=width,
        height=height,
        body=body,
    )


def render_evidence_bundle(evidence: VisualEvidence) -> bytes:
    width, height = 1200, 750
    body = _svg_text(
        40, 52, "Adjacent evidence bundle · audit commit marker", size=28, weight=700
    ) + _svg_text(
        40,
        82,
        "Exact canonical encodings are re-derived from verified DTOs; pathname data is never copied.",
        color=MUTED,
    )
    for column, run in enumerate(evidence.runs):
        x = 40 + column * 580
        body += _rect(x, 120, 540, 490, fill=PANEL)
        body += _svg_text(x + 24, 160, _run_title(run), size=21, color=CYAN, weight=700)
        for index, artifact in enumerate(run.artifacts):
            y = 195 + index * 90
            commit_marker = artifact.name == "audit.json"
            stroke = GREEN if commit_marker else LINE
            body += _rect(x + 24, y, 492, 70, fill=PANEL_ALT, stroke=stroke, radius=9)
            body += _svg_text(
                x + 42,
                y + 29,
                artifact.name,
                size=18,
                color=GREEN if commit_marker else TEXT,
                weight=700,
            )
            body += _svg_text(
                x + 42,
                y + 55,
                f"{artifact.bytes_count:,} bytes · sha256 prefix {_digest_prefix(artifact.sha256)}",
                color=MUTED,
            )
            if index < len(run.artifacts) - 1:
                body += _arrow_down(x + 270, y + 70, y + 88, color=LINE)
        body += _svg_text(
            x + 24,
            585,
            f"audit body sha256 prefix {_digest_prefix(run.audit_body_sha256)}",
            color=BLUE,
        )
    body += _mixed_footer(width, height, evidence.runtime.recorded_git_revision)
    return _svg_document(
        title="ShardLift recorded evidence bundles",
        description=(
            "Each run contains reference evaluation, recovered evaluation, recovery "
            "evidence, and an audit JSON commit marker, with recorded byte counts."
        ),
        width=width,
        height=height,
        body=body,
    )


def _terminal_transcript(evidence: VisualEvidence) -> bytes:
    lines = [
        "ShardLift verify-bundle · normalized exact-stdout fields",
        "scope=structural authenticity=not-established freshness=not-established",
    ]
    for run in evidence.runs:
        final = _checkpoint(run, "final")
        lines.extend(
            (
                "",
                f"[{run.run_id}]",
                "command=shardlift verify-bundle --bundle-directory <private-run>",
                "status=ok",
                f"barrier={run.barrier}",
                f"candidate_installed={str(run.candidate_installed).lower()}",
                f"recovery_source={run.recovery_source}",
                f"replayed_steps={run.replayed_steps}",
                (
                    f"final=generation:{final.generation},global_step:{final.global_step},"
                    f"world_size:{final.world_size}"
                ),
                f"exact_logits_match={str(run.exact_logits_match).lower()}",
                f"capture_sha256={run.cli_capture_sha256}",
            )
        )
    return ("\n".join(lines) + "\n").encode("utf-8")


def _evidence_summary(evidence: VisualEvidence) -> bytes:
    lines = [
        "ShardLift local retained visual evidence",
        f"runtime_revision={evidence.runtime.recorded_git_revision}",
        f"runtime_tree_sha256={evidence.runtime.tree_sha256}",
        f"python={evidence.runtime.python_version}",
        f"torch={evidence.runtime.torch_version}",
        "canonical_release_evidence=false",
        "verification_scope=structural",
        "authenticity=not-established",
        "freshness=not-established",
        "rollback_resistance=not-established",
        "package_provenance=not-established",
        "ml_provenance=not-recomputed",
    ]
    for run in evidence.runs:
        final = _checkpoint(run, "final")
        lines.append(
            f"{run.run_id}: events={run.transcript_events} workers=19 "
            f"installed={str(run.candidate_installed).lower()} "
            f"source={run.recovery_source} replay={run.replayed_steps} "
            f"final=gen{final.generation}/step{final.global_step}/W{final.world_size} "
            f"exact_logits={str(run.exact_logits_match).lower()}"
        )
    return ("\n".join(lines) + "\n").encode("utf-8")


def render_outputs(evidence: VisualEvidence) -> dict[str, bytes]:
    """Render every non-manifest generated artifact in deterministic order."""

    outputs = {
        "setup-workflow.svg": render_setup_workflow(evidence),
        "commit-protocol.svg": render_commit_protocol(evidence),
        "terminal-evidence.svg": render_terminal_evidence(evidence),
        "process-topology.svg": render_process_topology(evidence),
        "recovery-outcomes.svg": render_recovery_outcomes(evidence),
        "fault-transcript.svg": render_fault_transcript(evidence),
        "checkpoint-lineage.svg": render_checkpoint_lineage(evidence),
        "state-equivalence.svg": render_state_equivalence(evidence),
        "ledger-continuity.svg": render_ledger_continuity(evidence),
        "evidence-bundle.svg": render_evidence_bundle(evidence),
        "terminal-transcript.txt": _terminal_transcript(evidence),
        "evidence-summary.txt": _evidence_summary(evidence),
    }
    if tuple(sorted(outputs)) != tuple(sorted((*SVG_FILENAMES, *TEXT_FILENAMES))):
        raise VisualEvidenceError("renderer output inventory is incomplete")
    validate_generated_outputs(outputs)
    return outputs


def validate_svg(data: bytes, *, label: str) -> None:
    if not data or len(data) > MAX_GENERATED_BYTES:
        raise VisualEvidenceError(f"{label} SVG exceeds its byte budget")
    try:
        root = ElementTree.fromstring(data)
    except ElementTree.ParseError as error:
        raise VisualEvidenceError(f"{label} SVG is not well-formed XML") from error

    title_count = 0
    description_count = 0
    for element in root.iter():
        tag = element.tag.rsplit("}", 1)[-1]
        if tag not in ALLOWED_SVG_TAGS:
            raise VisualEvidenceError(f"{label} SVG contains active or unsupported element {tag}")
        if tag == "title":
            title_count += 1
        elif tag == "desc":
            description_count += 1
        for raw_name, raw_value in element.attrib.items():
            name = raw_name.rsplit("}", 1)[-1].lower()
            value = raw_value.lower()
            if (
                name.startswith("on")
                or name in ("href", "style")
                or "javascript:" in value
                or "url(" in value
            ):
                raise VisualEvidenceError(f"{label} SVG contains an active attribute")
        if tag in ("text", "tspan"):
            raw_size = element.attrib.get("font-size")
            if raw_size is None:
                if tag == "text":
                    raise VisualEvidenceError(f"{label} SVG text lacks an explicit font size")
            else:
                try:
                    size = float(raw_size)
                except ValueError as error:
                    raise VisualEvidenceError(f"{label} SVG has invalid font size") from error
                if size < MIN_FONT_SIZE:
                    raise VisualEvidenceError(f"{label} SVG text is smaller than {MIN_FONT_SIZE}px")
    if title_count != 1 or description_count != 1:
        raise VisualEvidenceError(f"{label} SVG requires exactly one title and description")


def validate_generated_outputs(outputs: dict[str, bytes]) -> None:
    total = 0
    for name, data in outputs.items():
        if (
            not name
            or Path(name).name != name
            or len(data) > MAX_GENERATED_BYTES
            or not data.endswith(b"\n")
        ):
            raise VisualEvidenceError(f"generated output {name!r} violates its file contract")
        try:
            text = data.decode("utf-8", errors="strict")
        except UnicodeDecodeError as error:
            raise VisualEvidenceError(f"generated output {name!r} is not UTF-8") from error
        _safe_text(f"generated output {name}", text)
        if name.endswith(".svg"):
            validate_svg(data, label=name)
        total += len(data)
    if total > MAX_TOTAL_GENERATED_BYTES:
        raise VisualEvidenceError("generated output set exceeds its aggregate byte budget")


def _manifest_bytes(
    evidence_bytes: bytes,
    evidence: VisualEvidence,
    outputs: dict[str, bytes],
) -> bytes:
    renderer = _regular_bytes(
        Path(__file__).resolve(),
        label="visual renderer",
        maximum_bytes=MAX_SOURCE_BYTES,
    )
    contract = _regular_bytes(
        REPOSITORY_ROOT / "docs" / "rfcs" / "0001-v0.1-contract.md",
        label="RFC 0001",
        maximum_bytes=MAX_SOURCE_BYTES,
    )
    output_records: list[JSONValue] = [
        {
            "bytes": len(outputs[name]),
            "path": name,
            "sha256": _sha256(outputs[name]),
        }
        for name in sorted(outputs)
    ]
    record: dict[str, JSONValue] = {
        "contract_sha256": _sha256(contract),
        "evidence_sha256": _sha256(evidence_bytes),
        "outputs": output_records,
        "renderer_sha256": _sha256(renderer),
        "runtime_tree_sha256": evidence.runtime.tree_sha256,
        "schema": MANIFEST_SCHEMA,
    }
    return _canonical_bytes(record) + b"\n"


def _directory_inventory(directory: Path, *, expected: tuple[str, ...]) -> tuple[str, ...]:
    descriptor = _open_directory_fd(
        directory,
        label=f"documentation directory {directory.name}",
    )
    try:
        inventory = _directory_inventory_at(
            descriptor,
            label=f"documentation directory {directory.name}",
            expected=expected,
        )
        _revalidate_directory_path(
            directory,
            descriptor,
            label=f"documentation directory {directory.name}",
        )
        return inventory
    finally:
        os.close(descriptor)


def _directory_inventory_at(
    directory_fd: int,
    *,
    label: str,
    expected: tuple[str, ...],
) -> tuple[str, ...]:
    try:
        names = os.listdir(directory_fd)
    except OSError as error:
        raise VisualEvidenceError(f"cannot inventory {label}") from error
    for name in names:
        if not name or Path(name).name != name:
            raise VisualEvidenceError(f"{label} contains an unsafe filename")
        try:
            entry_metadata = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
        except OSError as error:
            raise VisualEvidenceError(f"cannot inspect {label} entry {name}") from error
        if not stat.S_ISREG(entry_metadata.st_mode):
            raise VisualEvidenceError(f"{label} entry {name} must be a regular file")
    actual = tuple(sorted(names))
    if actual != expected:
        raise VisualEvidenceError(f"{label} has a stale or unexpected inventory")
    return actual


def _open_directory_at(
    parent_fd: int,
    name: str,
    *,
    label: str,
    create: bool,
) -> int:
    if not name or Path(name).name != name:
        raise VisualEvidenceError(f"{label} has an unsafe directory name")
    if create:
        try:
            os.mkdir(name, mode=0o755, dir_fd=parent_fd)
        except FileExistsError:
            pass
        except OSError as error:
            raise VisualEvidenceError(f"cannot create {label}") from error
    descriptor = -1
    try:
        before = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
        descriptor = os.open(
            name,
            os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC | os.O_NOFOLLOW,
            dir_fd=parent_fd,
        )
        opened = os.fstat(descriptor)
        after = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
    except OSError as error:
        if descriptor >= 0:
            os.close(descriptor)
        raise VisualEvidenceError(f"cannot open {label}") from error
    if (
        not stat.S_ISDIR(before.st_mode)
        or not stat.S_ISDIR(opened.st_mode)
        or not stat.S_ISDIR(after.st_mode)
        or not _same_identity(before, opened)
        or not _same_identity(opened, after)
    ):
        os.close(descriptor)
        raise VisualEvidenceError(f"{label} changed while being opened")
    return descriptor


def _prepare_directory_at(
    directory_fd: int,
    *,
    label: str,
    allowed: tuple[str, ...],
) -> None:
    try:
        names = os.listdir(directory_fd)
    except OSError as error:
        raise VisualEvidenceError(f"cannot inventory {label}") from error
    unexpected = tuple(sorted(name for name in names if name not in allowed))
    if unexpected:
        raise VisualEvidenceError(f"{label} contains unexpected files")
    for name in names:
        try:
            metadata = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
        except OSError as error:
            raise VisualEvidenceError(f"cannot inspect {label} entry {name}") from error
        if not stat.S_ISREG(metadata.st_mode):
            raise VisualEvidenceError(f"{label} entry {name} must be a regular file")


def _prepare_directory(directory: Path, *, allowed: tuple[str, ...]) -> None:
    parent_fd = _open_directory_fd(
        directory.parent,
        label=f"output parent directory for {directory.name}",
    )
    descriptor = -1
    try:
        descriptor = _open_directory_at(
            parent_fd,
            directory.name,
            label=f"output directory {directory.name}",
            create=True,
        )
        _prepare_directory_at(
            descriptor,
            label=f"output directory {directory.name}",
            allowed=allowed,
        )
        _revalidate_directory_entry(
            parent_fd,
            directory.name,
            descriptor,
            label=f"output directory {directory.name}",
        )
        _revalidate_directory_path(
            directory.parent,
            parent_fd,
            label=f"output parent directory for {directory.name}",
        )
    finally:
        if descriptor >= 0:
            os.close(descriptor)
        os.close(parent_fd)


def _atomic_write_at(directory_fd: int, name: str, data: bytes) -> None:
    if not name or Path(name).name != name:
        raise VisualEvidenceError("visual artifact has an unsafe filename")
    temporary = f".{name}.{os.getpid()}.tmp"
    descriptor = -1
    try:
        descriptor = os.open(
            temporary,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC | os.O_NOFOLLOW,
            0o600,
            dir_fd=directory_fd,
        )
        offset = 0
        while offset < len(data):
            written = os.write(descriptor, data[offset:])
            if written <= 0:
                raise OSError("short visual artifact write")
            offset += written
        os.fchmod(descriptor, 0o644)
        os.fsync(descriptor)
        _revalidate_regular_entry(
            directory_fd,
            temporary,
            descriptor,
            label=f"staged visual artifact {name}",
            expected_size=len(data),
        )
        os.replace(
            temporary,
            name,
            src_dir_fd=directory_fd,
            dst_dir_fd=directory_fd,
        )
        _revalidate_regular_entry(
            directory_fd,
            name,
            descriptor,
            label=f"published visual artifact {name}",
            expected_size=len(data),
        )
        os.close(descriptor)
        descriptor = -1
        os.fsync(directory_fd)
        try:
            committed = _regular_bytes_at(
                directory_fd,
                name,
                label=f"published visual artifact {name}",
                maximum_bytes=len(data),
            )
        except VisualEvidenceError as error:
            raise VisualEvidenceError(f"post-write verification failed for {name}") from error
        if committed != data:
            raise VisualEvidenceError(f"post-write verification failed for {name}")
    except BaseException:
        if descriptor >= 0:
            os.close(descriptor)
        try:
            os.unlink(temporary, dir_fd=directory_fd)
        except FileNotFoundError:
            pass
        except OSError:
            pass
        raise


def _atomic_write(path: Path, data: bytes) -> None:
    directory_fd = _open_directory_fd(
        path.parent,
        label=f"visual artifact parent for {path.name}",
    )
    try:
        _atomic_write_at(directory_fd, path.name, data)
        _revalidate_directory_path(
            path.parent,
            directory_fd,
            label=f"visual artifact parent for {path.name}",
        )
    finally:
        os.close(directory_fd)


def _publication_layout() -> tuple[Path, str, str]:
    root = EVIDENCE_DIRECTORY.parent
    if (
        GENERATED_DIRECTORY.parent != root
        or EVIDENCE_DIRECTORY.name == GENERATED_DIRECTORY.name
        or not EVIDENCE_DIRECTORY.name
        or not GENERATED_DIRECTORY.name
    ):
        raise VisualEvidenceError("visual publication directories do not share a safe root")
    return root, EVIDENCE_DIRECTORY.name, GENERATED_DIRECTORY.name


@contextmanager
def _exclusive_publication_lock(*, create: bool) -> Iterator[int]:
    """Hold the cooperative writer/check lock on the pinned visual root directory."""

    root, _evidence_name, _generated_name = _publication_layout()
    parent_fd = _open_directory_fd(root.parent, label="visual publication parent")
    root_fd = -1
    locked = False
    try:
        root_fd = _open_directory_at(
            parent_fd,
            root.name,
            label="visual publication root",
            create=create,
        )
        try:
            fcntl.flock(root_fd, fcntl.LOCK_EX)
            locked = True
        except OSError as error:
            raise VisualEvidenceError("cannot lock visual publication root") from error
        _revalidate_directory_entry(
            parent_fd,
            root.name,
            root_fd,
            label="visual publication root",
        )
        _revalidate_directory_path(
            root.parent,
            parent_fd,
            label="visual publication parent",
        )
        yield root_fd
        _revalidate_directory_entry(
            parent_fd,
            root.name,
            root_fd,
            label="visual publication root",
        )
        _revalidate_directory_path(
            root.parent,
            parent_fd,
            label="visual publication parent",
        )
    finally:
        if locked:
            fcntl.flock(root_fd, fcntl.LOCK_UN)
        if root_fd >= 0:
            os.close(root_fd)
        os.close(parent_fd)


def _remove_manifest_marker(generated_fd: int) -> None:
    try:
        metadata = os.stat(
            MANIFEST_FILENAME,
            dir_fd=generated_fd,
            follow_symlinks=False,
        )
    except FileNotFoundError:
        return
    except OSError as error:
        raise VisualEvidenceError("cannot inspect visual manifest marker") from error
    if not stat.S_ISREG(metadata.st_mode):
        raise VisualEvidenceError("visual manifest marker must be a regular file")
    try:
        os.unlink(MANIFEST_FILENAME, dir_fd=generated_fd)
        os.fsync(generated_fd)
    except OSError as error:
        raise VisualEvidenceError("cannot invalidate visual manifest marker") from error
    try:
        os.stat(
            MANIFEST_FILENAME,
            dir_fd=generated_fd,
            follow_symlinks=False,
        )
    except FileNotFoundError:
        return
    except OSError as error:
        raise VisualEvidenceError("cannot revalidate visual manifest marker") from error
    raise VisualEvidenceError("visual manifest marker remained after invalidation")


def _verify_published_files(
    directory_fd: int,
    files: dict[str, bytes],
    *,
    label: str,
) -> None:
    for name in sorted(files):
        try:
            committed = _regular_bytes_at(
                directory_fd,
                name,
                label=f"{label} {name}",
                maximum_bytes=len(files[name]),
            )
        except VisualEvidenceError as error:
            raise VisualEvidenceError(f"published {label} {name} failed verification") from error
        if committed != files[name]:
            raise VisualEvidenceError(f"published {label} {name} differs from rendered bytes")


def _evidence_file_bytes(
    evidence: VisualEvidence,
    captures: dict[str, bytes],
) -> dict[str, bytes]:
    snapshot = _canonical_bytes(evidence.to_record()) + b"\n"
    files = {
        SNAPSHOT_FILENAME: snapshot,
        CAPTURE_FILENAMES["file-fsync"]: captures["file-fsync"],
        CAPTURE_FILENAMES["rename"]: captures["rename"],
    }
    if tuple(sorted(files)) != EXPECTED_EVIDENCE_FILES:
        raise VisualEvidenceError("evidence file inventory is incomplete")
    for name, data in files.items():
        if len(data) > MAX_JSON_BYTES:
            raise VisualEvidenceError(f"evidence file {name} exceeds its byte budget")
        _safe_text(f"evidence file {name}", data.decode("utf-8", errors="strict"))
    return files


def write_capture(evidence: VisualEvidence, captures: dict[str, bytes]) -> None:
    """Publish one verified inventory with an exclusive lock and manifest marker.

    The individual file replacements are atomic, but the multi-file inventory
    is not.  The previous manifest is therefore removed before the first write,
    every published byte string is re-read, and the new manifest is installed
    and verified last.  Cooperative readers hold the same lock and reject an
    inventory without that final marker.
    """

    validate_evidence(evidence)
    evidence_files = _evidence_file_bytes(evidence, captures)
    for run in evidence.runs:
        capture = captures.get(run.run_id)
        if capture is None or _sha256(capture) != run.cli_capture_sha256:
            raise VisualEvidenceError(f"{run.run_id} CLI capture digest differs")
        summary_value = _decode_canonical(
            capture,
            label=f"{run.run_id} CLI capture",
            exact_stdout=True,
        )
        summary = cast(dict[str, JSONValue], summary_value)
        _validate_summary(summary, run, evidence.runtime)
    outputs = render_outputs(evidence)
    manifest = _manifest_bytes(
        evidence_files[SNAPSHOT_FILENAME],
        evidence,
        outputs,
    )
    generated = {**outputs, MANIFEST_FILENAME: manifest}
    validate_generated_outputs(generated)

    _root, evidence_name, generated_name = _publication_layout()
    with _exclusive_publication_lock(create=True) as root_fd:
        evidence_fd = -1
        generated_fd = -1
        publication_started = False
        try:
            evidence_fd = _open_directory_at(
                root_fd,
                evidence_name,
                label="visual evidence directory",
                create=True,
            )
            generated_fd = _open_directory_at(
                root_fd,
                generated_name,
                label="generated visual directory",
                create=True,
            )
            _prepare_directory_at(
                evidence_fd,
                label="visual evidence directory",
                allowed=EXPECTED_EVIDENCE_FILES,
            )
            _prepare_directory_at(
                generated_fd,
                label="generated visual directory",
                allowed=EXPECTED_GENERATED_FILES,
            )

            _remove_manifest_marker(generated_fd)
            publication_started = True
            for name in EXPECTED_EVIDENCE_FILES:
                _atomic_write_at(evidence_fd, name, evidence_files[name])
            for name in sorted(outputs):
                _atomic_write_at(generated_fd, name, outputs[name])

            _directory_inventory_at(
                evidence_fd,
                label="visual evidence directory",
                expected=EXPECTED_EVIDENCE_FILES,
            )
            _directory_inventory_at(
                generated_fd,
                label="generated visual directory before manifest",
                expected=tuple(sorted(outputs)),
            )
            _verify_published_files(
                evidence_fd,
                evidence_files,
                label="visual evidence file",
            )
            _verify_published_files(
                generated_fd,
                outputs,
                label="generated visual artifact",
            )
            _revalidate_directory_entry(
                root_fd,
                evidence_name,
                evidence_fd,
                label="visual evidence directory",
            )
            _revalidate_directory_entry(
                root_fd,
                generated_name,
                generated_fd,
                label="generated visual directory",
            )

            _atomic_write_at(generated_fd, MANIFEST_FILENAME, manifest)
            _directory_inventory_at(
                evidence_fd,
                label="visual evidence directory",
                expected=EXPECTED_EVIDENCE_FILES,
            )
            _directory_inventory_at(
                generated_fd,
                label="generated visual directory",
                expected=EXPECTED_GENERATED_FILES,
            )
            _verify_published_files(
                evidence_fd,
                evidence_files,
                label="visual evidence file",
            )
            _verify_published_files(
                generated_fd,
                generated,
                label="generated visual artifact",
            )
            _revalidate_directory_entry(
                root_fd,
                evidence_name,
                evidence_fd,
                label="visual evidence directory",
            )
            _revalidate_directory_entry(
                root_fd,
                generated_name,
                generated_fd,
                label="generated visual directory",
            )
        except BaseException:
            if publication_started and generated_fd >= 0:
                try:
                    _remove_manifest_marker(generated_fd)
                except VisualEvidenceError as error:
                    raise VisualEvidenceError(
                        "publication failed and its manifest could not be invalidated"
                    ) from error
            raise
        finally:
            if generated_fd >= 0:
                os.close(generated_fd)
            if evidence_fd >= 0:
                os.close(evidence_fd)


def _load_evidence_at(
    evidence_fd: int,
) -> tuple[VisualEvidence, bytes, dict[str, bytes]]:
    _directory_inventory_at(
        evidence_fd,
        label="visual evidence directory",
        expected=EXPECTED_EVIDENCE_FILES,
    )
    snapshot_bytes = _regular_bytes_at(
        evidence_fd,
        SNAPSHOT_FILENAME,
        label="visual evidence snapshot",
        maximum_bytes=MAX_JSON_BYTES,
    )
    snapshot_value = _decode_canonical(snapshot_bytes, label="visual evidence snapshot")
    evidence = VisualEvidence.from_record(snapshot_value)
    captures: dict[str, bytes] = {}
    for run in evidence.runs:
        capture = _regular_bytes_at(
            evidence_fd,
            CAPTURE_FILENAMES[run.run_id],
            label=f"{run.run_id} CLI capture",
            maximum_bytes=MAX_CLI_BYTES,
        )
        if _sha256(capture) != run.cli_capture_sha256:
            raise VisualEvidenceError(f"{run.run_id} CLI capture digest changed")
        summary_value = _decode_canonical(
            capture,
            label=f"{run.run_id} CLI capture",
            exact_stdout=True,
        )
        summary = cast(dict[str, JSONValue], summary_value)
        _validate_summary(summary, run, evidence.runtime)
        captures[run.run_id] = capture
    return evidence, snapshot_bytes, captures


def _load_evidence() -> tuple[VisualEvidence, bytes, dict[str, bytes]]:
    _root, evidence_name, generated_name = _publication_layout()
    with _exclusive_publication_lock(create=False) as root_fd:
        evidence_fd = _open_directory_at(
            root_fd,
            evidence_name,
            label="visual evidence directory",
            create=False,
        )
        generated_fd = -1
        try:
            generated_fd = _open_directory_at(
                root_fd,
                generated_name,
                label="generated visual directory",
                create=False,
            )
            _directory_inventory_at(
                generated_fd,
                label="generated visual directory",
                expected=EXPECTED_GENERATED_FILES,
            )
            _regular_bytes_at(
                generated_fd,
                MANIFEST_FILENAME,
                label="visual manifest marker",
                maximum_bytes=MAX_GENERATED_BYTES,
            )
            return _load_evidence_at(evidence_fd)
        finally:
            if generated_fd >= 0:
                os.close(generated_fd)
            os.close(evidence_fd)


def check_committed_outputs() -> None:
    """Regenerate all evidence outputs in memory without writing the filesystem."""

    _root, evidence_name, generated_name = _publication_layout()
    with _exclusive_publication_lock(create=False) as root_fd:
        evidence_fd = _open_directory_at(
            root_fd,
            evidence_name,
            label="visual evidence directory",
            create=False,
        )
        generated_fd = -1
        try:
            generated_fd = _open_directory_at(
                root_fd,
                generated_name,
                label="generated visual directory",
                create=False,
            )
            _directory_inventory_at(
                generated_fd,
                label="generated visual directory",
                expected=EXPECTED_GENERATED_FILES,
            )
            _regular_bytes_at(
                generated_fd,
                MANIFEST_FILENAME,
                label="visual manifest marker",
                maximum_bytes=MAX_GENERATED_BYTES,
            )

            evidence, snapshot_bytes, _captures = _load_evidence_at(evidence_fd)
            current_runtime = _current_runtime_files()
            if (
                current_runtime != evidence.runtime.files
                or _runtime_tree_sha256(current_runtime) != evidence.runtime.tree_sha256
            ):
                raise VisualEvidenceError(
                    "current runtime source differs from captured runtime bytes"
                )
            outputs = render_outputs(evidence)
            manifest = _manifest_bytes(snapshot_bytes, evidence, outputs)
            expected = {**outputs, MANIFEST_FILENAME: manifest}
            for name in EXPECTED_GENERATED_FILES:
                committed = _regular_bytes_at(
                    generated_fd,
                    name,
                    label=f"generated artifact {name}",
                    maximum_bytes=MAX_GENERATED_BYTES,
                )
                if committed != expected[name]:
                    raise VisualEvidenceError(f"generated artifact {name} is stale")
            validate_generated_outputs(expected)
            _directory_inventory_at(
                evidence_fd,
                label="visual evidence directory",
                expected=EXPECTED_EVIDENCE_FILES,
            )
            _directory_inventory_at(
                generated_fd,
                label="generated visual directory",
                expected=EXPECTED_GENERATED_FILES,
            )
            _revalidate_directory_entry(
                root_fd,
                evidence_name,
                evidence_fd,
                label="visual evidence directory",
            )
            _revalidate_directory_entry(
                root_fd,
                generated_name,
                generated_fd,
                label="generated visual directory",
            )
        finally:
            if generated_fd >= 0:
                os.close(generated_fd)
            os.close(evidence_fd)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Capture or verify deterministic ShardLift README evidence"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    capture = commands.add_parser(
        "capture",
        help="capture two retained verified runs and write sanitized visuals",
    )
    capture.add_argument("--file-fsync-run", required=True, type=Path)
    capture.add_argument("--rename-run", required=True, type=Path)
    capture.add_argument("--expected-runtime-revision", required=True)
    commands.add_parser(
        "check",
        help="read-only byte comparison of the committed snapshot and visuals",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    arguments = build_parser().parse_args(argv)
    try:
        if arguments.command == "capture":
            file_fsync = cast(Path, arguments.file_fsync_run)
            rename = cast(Path, arguments.rename_run)
            revision = cast(str, arguments.expected_runtime_revision)
            evidence, captures = capture_evidence(
                file_fsync,
                rename,
                expected_runtime_revision=revision,
            )
            write_capture(evidence, captures)
            print(
                f"captured {len(evidence.runs)} runs and rendered "
                f"{len(EXPECTED_GENERATED_FILES)} artifacts"
            )
            return 0
        if arguments.command == "check":
            check_committed_outputs()
            print(f"verified {len(EXPECTED_GENERATED_FILES)} committed visual artifacts")
            return 0
        raise VisualEvidenceError("unsupported renderer command")
    except VisualEvidenceError as error:
        message = " ".join(str(error).split())[:512]
        print(f"visual evidence error: {message}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
