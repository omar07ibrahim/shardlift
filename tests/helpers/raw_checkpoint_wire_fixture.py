"""Independent RFC 0001 wire fixture for checkpoint corruption tests.

This module deliberately implements the frozen byte layout with only stdlib
JSON, hashing, and struct primitives.  Checkpoint codec modules are not used to
construct either the valid control fixture or its corrupt variants.
"""

from __future__ import annotations

import hashlib
import json
import os
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal, TypeAlias

from shardlift.checkpoint_authority import CheckpointExpectations
from shardlift.checkpoint_fs import DIRECTORY_MODE, REGULAR_FILE_MODE, PinnedCheckpointRoot
from shardlift.ledger import DataLedger

RUN_ID: Final = "0" * 64
CONFIG_SHA256: Final = "1" * 64
DATASET_SHA256: Final = "2" * 64

CorruptionKind: TypeAlias = Literal["object", "manifest", "commit", "latest"]
JSONObject: TypeAlias = dict[str, object]

_U64: Final = struct.Struct(">Q")
_OBJECT_PREFIX: Final = struct.Struct(">8sHHIQ")
_PARAMETERS: Final = (
    ("fc1.weight", (128, 784)),
    ("fc1.bias", (128,)),
    ("fc2.weight", (10, 128)),
    ("fc2.bias", (10,)),
)


@dataclass(frozen=True, slots=True)
class RawCheckpointFixture:
    """Installed raw checkpoint and the trusted recovery inputs for it."""

    root_path: Path
    expectations: CheckpointExpectations
    manifest_sha256: str
    commit_sha256: str


@dataclass(frozen=True, slots=True)
class _Chunk:
    ordinal: int
    parameter_name: str
    parameter_shape: tuple[int, ...]
    element_start: int
    element_end: int
    chunk_id: str


@dataclass(frozen=True, slots=True)
class _ChunkState:
    chunk: _Chunk
    parameter: bytes
    first_moment: bytes
    second_moment: bytes


def _json_bytes(value: object) -> bytes:
    text = json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return text.encode("utf-8", errors="strict")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _model_schema_sha256() -> str:
    parameters = [{"name": name, "shape": list(shape)} for name, shape in _PARAMETERS]
    document = {
        "architecture": {
            "activation": "relu",
            "hidden_features": 128,
            "input_features": 784,
            "output_features": 10,
        },
        "domain": "shardlift.model-spec",
        "dtype": "f32le",
        "parameters": parameters,
        "schema_version": 1,
    }
    return _sha256(_json_bytes(document))


def _chunk_registry(model_schema_sha256: str) -> tuple[_Chunk, ...]:
    chunks: list[_Chunk] = []
    for parameter_name, parameter_shape in _PARAMETERS:
        element_count = 1
        for dimension in parameter_shape:
            element_count *= dimension
        start = 0
        while start < element_count:
            end = min(start + 4096, element_count)
            identity = {
                "dtype": "f32le",
                "element_end": end,
                "element_start": start,
                "model_schema_sha256": model_schema_sha256,
                "parameter_name": parameter_name,
                "parameter_shape": list(parameter_shape),
                "schema_version": 1,
            }
            chunks.append(
                _Chunk(
                    ordinal=len(chunks),
                    parameter_name=parameter_name,
                    parameter_shape=parameter_shape,
                    element_start=start,
                    element_end=end,
                    chunk_id=_sha256(_json_bytes(identity)),
                )
            )
            start = end
    return tuple(chunks)


def _optimizer_hyperparameters() -> JSONObject:
    return {
        "learning_rate_binary64": (1e-3).hex(),
        "beta1_binary64": (0.9).hex(),
        "beta2_binary64": (0.999).hex(),
        "epsilon_binary64": (1e-8).hex(),
        "weight_decay_binary64": (1e-2).hex(),
    }


def _chunk_states(chunks: tuple[_Chunk, ...]) -> tuple[_ChunkState, ...]:
    states: list[_ChunkState] = []
    for chunk in chunks:
        element_count = chunk.element_end - chunk.element_start
        states.append(
            _ChunkState(
                chunk=chunk,
                parameter=struct.pack("<f", 0.25) * element_count,
                first_moment=struct.pack("<f", 0.0) * element_count,
                second_moment=struct.pack("<f", 0.0) * element_count,
            )
        )
    return tuple(states)


def _root_prefix(domain: bytes, model_schema_sha256: str, chunk_count: int) -> hashlib._Hash:
    digest = hashlib.sha256()
    digest.update(domain)
    digest.update(b"\x00")
    digest.update(bytes.fromhex(model_schema_sha256))
    digest.update(_U64.pack(chunk_count))
    return digest


def _semantic_roots(
    states: tuple[_ChunkState, ...],
    model_schema_sha256: str,
) -> tuple[str, str, str, str]:
    model_digest = _root_prefix(
        b"shardlift-model-state-v1",
        model_schema_sha256,
        len(states),
    )
    for state in states:
        model_digest.update(_U64.pack(state.chunk.ordinal))
        model_digest.update(bytes.fromhex(state.chunk.chunk_id))
        model_digest.update(_U64.pack(len(state.parameter)))
        model_digest.update(state.parameter)
    model_root = model_digest.hexdigest()

    optimizer_digest = _root_prefix(
        b"shardlift-optimizer-state-v1",
        model_schema_sha256,
        len(states),
    )
    optimizer_configuration = _json_bytes(_optimizer_hyperparameters())
    optimizer_digest.update(_U64.pack(len(optimizer_configuration)))
    optimizer_digest.update(optimizer_configuration)
    for state in states:
        optimizer_digest.update(_U64.pack(state.chunk.ordinal))
        optimizer_digest.update(bytes.fromhex(state.chunk.chunk_id))
        optimizer_digest.update(_U64.pack(0))
        for tag, payload in (
            (b"p", state.parameter),
            (b"m", state.first_moment),
            (b"v", state.second_moment),
        ):
            optimizer_digest.update(tag)
            optimizer_digest.update(_U64.pack(len(payload)))
            optimizer_digest.update(payload)
    optimizer_root = optimizer_digest.hexdigest()

    training_digest = hashlib.sha256(b"shardlift-training-state-v1\x00")
    training_digest.update(bytes.fromhex(model_schema_sha256))
    training_digest.update(bytes.fromhex(model_root))
    training_digest.update(bytes.fromhex(optimizer_root))
    training_root = training_digest.hexdigest()

    cursor_sha256 = _sha256(
        _json_bytes(
            {
                "batch": 0,
                "epoch": 0,
                "schema": "shardlift.step-cursor.v1",
            }
        )
    )
    logical_root = _sha256(
        _json_bytes(
            {
                "config_sha256": CONFIG_SHA256,
                "dataset_sha256": DATASET_SHA256,
                "domain": "shardlift.logical-run-state",
                "global_step": 0,
                "model_root": model_root,
                "model_schema_sha256": model_schema_sha256,
                "next_cursor_sha256": cursor_sha256,
                "optimizer_root": optimizer_root,
                "run_id": RUN_ID,
                "schema_version": 1,
            }
        )
    )
    return model_root, optimizer_root, training_root, logical_root


def _object_header(
    state: _ChunkState,
    *,
    object_kind: str,
    payload_length: int,
    model_schema_sha256: str,
) -> JSONObject:
    return {
        "chunk_id": state.chunk.chunk_id,
        "config_sha256": CONFIG_SHA256,
        "dataset_sha256": DATASET_SHA256,
        "dtype": "f32le",
        "element_end": state.chunk.element_end,
        "element_start": state.chunk.element_start,
        "generation": 0,
        "global_step": 0,
        "model_schema_sha256": model_schema_sha256,
        "object_kind": object_kind,
        "ordinal": state.chunk.ordinal,
        "parameter_name": state.chunk.parameter_name,
        "parameter_shape": list(state.chunk.parameter_shape),
        "payload_length": payload_length,
        "run_id": RUN_ID,
        "schema": "shardlift.checkpoint.object.v1",
    }


def _object_frame(header: JSONObject, payload: bytes) -> bytes:
    encoded_header = _json_bytes(header)
    prefix = _OBJECT_PREFIX.pack(
        b"SLCKOBJ1",
        1,
        0,
        len(encoded_header),
        len(payload),
    )
    return prefix + encoded_header + payload


def _ledger_documents() -> tuple[str, str]:
    sample_ids_sha256 = _sha256(
        _json_bytes(
            {
                "sample_ids": list(range(192)),
                "schema": "shardlift.data-ledger.sample-ids.v1",
            }
        )
    )
    identity = {
        "batch_size": 96,
        "config_sha256": CONFIG_SHA256,
        "dataset_sha256": DATASET_SHA256,
        "drop_last": False,
        "permutation_algorithm": "sha256-counter-fisher-yates-v1",
        "run_seed_hex": "0000000000000001",
        "sample_count": 192,
        "sample_ids_sha256": sample_ids_sha256,
        "schema": "shardlift.data-ledger.v1",
        "slot_count": 12,
        "slot_size": 8,
    }
    return sample_ids_sha256, _sha256(_json_bytes(identity))


def _data_cursor() -> JSONObject:
    sample_ids_sha256, ledger_sha256 = _ledger_documents()
    return {
        "batch_size": 96,
        "config_sha256": CONFIG_SHA256,
        "cursor": {"batch": 0, "epoch": 0},
        "dataset_sha256": DATASET_SHA256,
        "drop_last": False,
        "ledger_sha256": ledger_sha256,
        "permutation_algorithm": "sha256-counter-fisher-yates-v1",
        "run_seed_hex": "0000000000000001",
        "sample_count": 192,
        "sample_ids_sha256": sample_ids_sha256,
        "schema": "shardlift.data-ledger.cursor.v1",
        "slot_count": 12,
        "slot_size": 8,
    }


def _write_exact(path: Path, data: bytes) -> None:
    descriptor = os.open(
        path,
        os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC,
        REGULAR_FILE_MODE,
    )
    try:
        os.fchmod(descriptor, REGULAR_FILE_MODE)
        remaining = memoryview(data)
        while remaining:
            written = os.write(descriptor, remaining)
            if written <= 0:
                raise OSError("raw fixture write made no progress")
            remaining = remaining[written:]
    finally:
        os.close(descriptor)


def _initialize_root(root_path: Path) -> None:
    root_path.mkdir(mode=DIRECTORY_MODE)
    root_path.chmod(DIRECTORY_MODE)
    with PinnedCheckpointRoot(root_path) as root:
        root.initialize()


def install_raw_checkpoint(
    root_path: Path,
    *,
    corruption: CorruptionKind | None = None,
) -> RawCheckpointFixture:
    """Install a valid or intentionally corrupt genesis checkpoint from raw bytes."""

    _initialize_root(root_path)
    model_schema_sha256 = _model_schema_sha256()
    chunks = _chunk_registry(model_schema_sha256)
    states = _chunk_states(chunks)
    model_root, optimizer_root, training_root, logical_root = _semantic_roots(
        states,
        model_schema_sha256,
    )

    object_files: list[tuple[str, bytes]] = []
    manifest_chunks: list[JSONObject] = []
    for state in states:
        references: dict[str, str] = {}
        for object_kind, payload, reference_name in (
            ("parameter", state.parameter, "parameter_object_sha256"),
            ("first_moment", state.first_moment, "first_moment_object_sha256"),
            ("second_moment", state.second_moment, "second_moment_object_sha256"),
        ):
            header = _object_header(
                state,
                object_kind=object_kind,
                payload_length=len(payload),
                model_schema_sha256=model_schema_sha256,
            )
            if corruption == "object" and state.chunk.ordinal == 0 and object_kind == "parameter":
                header["payload_length"] = len(payload) + 4
            frame = _object_frame(header, payload)
            object_digest = _sha256(frame)
            references[reference_name] = object_digest
            object_files.append((object_digest, frame))
        manifest_chunks.append(
            {
                "chunk_id": state.chunk.chunk_id,
                "dtype": "f32le",
                "element_end": state.chunk.element_end,
                "element_start": state.chunk.element_start,
                "first_moment_object_sha256": references["first_moment_object_sha256"],
                "ordinal": state.chunk.ordinal,
                "parameter_name": state.chunk.parameter_name,
                "parameter_object_sha256": references["parameter_object_sha256"],
                "parameter_shape": list(state.chunk.parameter_shape),
                "second_moment_object_sha256": references["second_moment_object_sha256"],
            }
        )

    ownership = (
        "round-robin-test-corruption"
        if corruption == "manifest"
        else "balanced-contiguous-ordinal-v1"
    )
    manifest: JSONObject = {
        "chunk_elements": 4096,
        "chunk_schema_version": 1,
        "chunks": manifest_chunks,
        "config_sha256": CONFIG_SHA256,
        "data_cursor": _data_cursor(),
        "dataset_sha256": DATASET_SHA256,
        "generation": 0,
        "global_step": 0,
        "lineage": {
            "operation": "snapshot",
            "source_world_size": None,
            "target_world_size": 4,
        },
        "model_schema_sha256": model_schema_sha256,
        "optimizer": {
            "algorithm": "adamw",
            "hyperparameters": _optimizer_hyperparameters(),
        },
        "parent_manifest_sha256": None,
        "roots": {
            "logical_state_sha256": logical_root,
            "model_state_sha256": model_root,
            "optimizer_state_sha256": optimizer_root,
            "training_state_sha256": training_root,
        },
        "run_id": RUN_ID,
        "runtime_state": {
            "cpu_rng_state": None,
            "deterministic_algorithms": True,
            "deterministic_warn_only": False,
            "inter_op_threads": 1,
            "intra_op_threads": 1,
            "metric_accumulators": [],
            "mkldnn_deterministic": True,
            "profile": "cpu-single-thread-deterministic-v1",
        },
        "schema": "shardlift.checkpoint.manifest.v1",
        "topology": {"ownership": ownership, "world_size": 4},
    }
    manifest_bytes = _json_bytes(manifest)
    manifest_sha256 = _sha256(manifest_bytes)

    state_root = "f" * 64 if corruption == "commit" else logical_root
    commit: JSONObject = {
        "generation": 0,
        "manifest_sha256": manifest_sha256,
        "parent_commit_sha256": None,
        "parent_manifest_sha256": None,
        "run_id": RUN_ID,
        "schema": "shardlift.checkpoint.commit.v1",
        "state_root_sha256": state_root,
    }
    commit_bytes = _json_bytes(commit)
    commit_sha256 = _sha256(commit_bytes)

    latest_commit_sha256 = "f" * 64 if corruption == "latest" else commit_sha256
    latest_bytes = _json_bytes(
        {
            "commit_sha256": latest_commit_sha256,
            "generation": 0,
            "manifest_sha256": manifest_sha256,
            "run_id": RUN_ID,
            "schema": "shardlift.checkpoint.latest.v1",
        }
    )

    objects_root = root_path / "objects" / "sha256"
    for object_digest, frame in object_files:
        fanout = objects_root / object_digest[:2]
        fanout.mkdir(mode=DIRECTORY_MODE, exist_ok=True)
        fanout.chmod(DIRECTORY_MODE)
        _write_exact(fanout / object_digest[2:], frame)
    generation_name = f"{0:020d}"
    _write_exact(
        root_path / "manifests" / f"{generation_name}-{manifest_sha256}.json",
        manifest_bytes,
    )
    _write_exact(
        root_path / "commits" / f"{generation_name}-{commit_sha256}.json",
        commit_bytes,
    )
    _write_exact(root_path / "refs" / "LATEST", latest_bytes)

    ledger = DataLedger(
        tuple(range(192)),
        run_seed=1,
        config_sha256=CONFIG_SHA256,
        dataset_sha256=DATASET_SHA256,
    )
    expectations = CheckpointExpectations(
        run_id=RUN_ID,
        config_sha256=CONFIG_SHA256,
        dataset_sha256=DATASET_SHA256,
        ledger=ledger,
    )
    return RawCheckpointFixture(
        root_path=root_path,
        expectations=expectations,
        manifest_sha256=manifest_sha256,
        commit_sha256=commit_sha256,
    )


__all__ = [
    "CorruptionKind",
    "RawCheckpointFixture",
    "install_raw_checkpoint",
]
