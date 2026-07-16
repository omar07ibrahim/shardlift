from __future__ import annotations

import hashlib
import math
import os
import struct
import subprocess
import sys
from dataclasses import FrozenInstanceError, replace
from pathlib import Path
from typing import cast

import pytest

import shardlift.checkpoint_schema as checkpoint_schema
from shardlift.adamw import AdamWHyperparameters
from shardlift.canonical import JSONValue, decode_canonical_json, encode_canonical_json
from shardlift.checkpoint_schema import (
    COMMIT_MAX_BYTES,
    MANIFEST_MAX_DEPTH,
    MAX_SCHEMA_INTEGER,
    OBJECT_HEADER_MAX_BYTES,
    OBJECT_MAGIC,
    OBJECT_PAYLOAD_MAX_BYTES,
    CheckpointCommit,
    CheckpointManifest,
    CheckpointSchemaError,
    CommitLocator,
    DataCursorRecord,
    LatestPointer,
    ManifestChunk,
    ManifestLineage,
    ManifestLocator,
    ManifestObjectState,
    ManifestRoots,
    ManifestTopology,
    ObjectFrameLayout,
    ObjectKind,
    ObjectLocator,
    TensorObject,
    TensorObjectHeader,
    commit_sha256,
    decode_bounded_canonical_json,
    decode_commit,
    decode_latest,
    decode_manifest,
    decode_object_frame,
    decode_object_prefix,
    encode_commit,
    encode_data_cursor,
    encode_latest,
    encode_manifest,
    encode_object_frame,
    manifest_sha256,
    object_sha256,
    validate_commit_manifest_link,
    validate_latest_link,
    validate_manifest_objects,
    validate_manifest_transition_metadata,
)
from shardlift.ledger import DataLedger, LedgerCursor, step_cursor_sha256
from shardlift.model_spec import ModelSpec
from shardlift.placement import ChunkSpec, chunk_id_for
from shardlift.runtime_policy import FROZEN_RUNTIME_POLICY
from shardlift.state_roots import (
    ChunkPayload,
    StateRootRegistry,
    TensorAdamWChunkState,
    logical_run_state_root,
    model_state_root_from_chunks,
    optimizer_state_root,
    training_state_root_from_payloads,
)

RUN_ID = "0" * 64
CONFIG_SHA256 = "1" * 64
DATASET_SHA256 = "2" * 64
MODEL_ROOT = "a" * 64
OPTIMIZER_ROOT = "b" * 64
_PREFIX = struct.Struct(">8sHHIQ")


def _digest(label: str) -> str:
    return hashlib.sha256(label.encode("ascii")).hexdigest()


def _training_root(model_schema: str, model_root: str, optimizer_root: str) -> str:
    digest = hashlib.sha256(b"shardlift-training-state-v1\x00")
    digest.update(bytes.fromhex(model_schema))
    digest.update(bytes.fromhex(model_root))
    digest.update(bytes.fromhex(optimizer_root))
    return digest.hexdigest()


def _ledger() -> DataLedger:
    return DataLedger(
        tuple(range(96)),
        run_seed=1,
        dataset_sha256=DATASET_SHA256,
        config_sha256=CONFIG_SHA256,
    )


def _references(registry: StateRootRegistry, namespace: str) -> tuple[ManifestChunk, ...]:
    return tuple(
        ManifestChunk.from_chunk_spec(
            chunk,
            parameter_object_sha256=_digest(f"{namespace}:{chunk.ordinal}:parameter"),
            first_moment_object_sha256=_digest(f"{namespace}:{chunk.ordinal}:first"),
            second_moment_object_sha256=_digest(f"{namespace}:{chunk.ordinal}:second"),
        )
        for chunk in registry.chunks
    )


def _manifest(
    *,
    generation: int = 0,
    cursor: LedgerCursor | None = None,
    parent_manifest_sha256: str | None = None,
    operation: checkpoint_schema.CheckpointOperation = "snapshot",
    source_world_size: int | None = None,
    target_world_size: int = 4,
    namespace: str = "genesis",
    model_root: str = MODEL_ROOT,
    optimizer_root: str = OPTIMIZER_ROOT,
) -> CheckpointManifest:
    ledger = _ledger()
    selected_cursor = LedgerCursor(0, 0) if cursor is None else cursor
    data_cursor = DataCursorRecord.from_ledger(ledger, selected_cursor)
    registry = StateRootRegistry(model_spec=ModelSpec(), chunk_elements=4096)
    global_step = selected_cursor.epoch * ledger.batches_per_epoch + selected_cursor.batch
    training_root = _training_root(registry.model_schema_sha256, model_root, optimizer_root)
    logical_root = logical_run_state_root(
        run_id=RUN_ID,
        config_sha256=CONFIG_SHA256,
        dataset_sha256=DATASET_SHA256,
        model_schema_sha256=registry.model_schema_sha256,
        global_step=global_step,
        next_cursor_sha256=step_cursor_sha256(
            epoch=selected_cursor.epoch,
            batch=selected_cursor.batch,
        ),
        model_root=model_root,
        optimizer_root=optimizer_root,
    )
    return CheckpointManifest(
        run_id=RUN_ID,
        generation=generation,
        parent_manifest_sha256=parent_manifest_sha256,
        config_sha256=CONFIG_SHA256,
        dataset_sha256=DATASET_SHA256,
        model_schema_sha256=registry.model_schema_sha256,
        chunk_schema_version=1,
        chunk_elements=4096,
        global_step=global_step,
        data_cursor=data_cursor,
        optimizer=AdamWHyperparameters(),
        roots=ManifestRoots(
            model_state_sha256=model_root,
            optimizer_state_sha256=optimizer_root,
            training_state_sha256=training_root,
            logical_state_sha256=logical_root,
        ),
        runtime_state=FROZEN_RUNTIME_POLICY,
        topology=ManifestTopology(world_size=target_world_size),
        lineage=ManifestLineage(
            operation=operation,
            source_world_size=source_world_size,
            target_world_size=target_world_size,
        ),
        chunks=_references(registry, namespace),
    )


def _small_object(
    *,
    kind: ObjectKind = "parameter",
    payload: bytes = struct.pack("<f", 1.0),
) -> TensorObject:
    model_schema = "3" * 64
    chunk_id = chunk_id_for(
        model_schema_sha256=model_schema,
        parameter_name="w",
        parameter_shape=(1,),
        element_start=0,
        element_end=1,
    )
    return TensorObject(
        header=TensorObjectHeader(
            object_kind=kind,
            run_id=RUN_ID,
            generation=0,
            global_step=0,
            config_sha256=CONFIG_SHA256,
            dataset_sha256=DATASET_SHA256,
            model_schema_sha256=model_schema,
            ordinal=0,
            chunk_id=chunk_id,
            parameter_name="w",
            parameter_shape=(1,),
            dtype="f32le",
            element_start=0,
            element_end=1,
            payload_length=4,
        ),
        payload=payload,
    )


def _frame_with_document(frame: bytes, document: dict[str, JSONValue]) -> bytes:
    _, version, flags, _, payload_length = _PREFIX.unpack_from(frame)
    header = encode_canonical_json(document)
    payload = frame[-payload_length:]
    return (
        _PREFIX.pack(OBJECT_MAGIC, version, flags, len(header), payload_length) + header + payload
    )


def _frame_document(frame: bytes) -> dict[str, JSONValue]:
    _, _, _, header_length, _ = _PREFIX.unpack_from(frame)
    decoded = decode_canonical_json(frame[_PREFIX.size : _PREFIX.size + header_length])
    return cast(dict[str, JSONValue], decoded)


@pytest.fixture(scope="module")
def object_bundle() -> tuple[CheckpointManifest, tuple[TensorObject, ...]]:
    registry = StateRootRegistry(model_spec=ModelSpec(), chunk_elements=4096)
    model_chunks: list[ChunkPayload] = []
    states: list[TensorAdamWChunkState] = []
    objects: list[TensorObject] = []
    manifest_chunks: list[ManifestChunk] = []
    kinds: tuple[ObjectKind, ObjectKind, ObjectKind] = (
        "parameter",
        "first_moment",
        "second_moment",
    )
    for chunk in registry.chunks:
        payload = b"\x00" * ((chunk.element_end - chunk.element_start) * 4)
        triple = tuple(
            TensorObject(
                header=TensorObjectHeader.for_chunk(
                    object_kind=kind,
                    run_id=RUN_ID,
                    generation=0,
                    global_step=0,
                    config_sha256=CONFIG_SHA256,
                    dataset_sha256=DATASET_SHA256,
                    model_schema_sha256=registry.model_schema_sha256,
                    chunk=chunk,
                ),
                payload=payload,
            )
            for kind in kinds
        )
        objects.extend(triple)
        manifest_chunks.append(
            ManifestChunk.from_chunk_spec(
                chunk,
                parameter_object_sha256=triple[0].sha256,
                first_moment_object_sha256=triple[1].sha256,
                second_moment_object_sha256=triple[2].sha256,
            )
        )
        model_chunks.append(ChunkPayload(chunk.chunk_id, payload))
        states.append(TensorAdamWChunkState(chunk.chunk_id, payload, payload, payload, 0))
    frozen_chunks = tuple(model_chunks)
    frozen_states = tuple(states)
    hyperparameters = AdamWHyperparameters()
    model_root = model_state_root_from_chunks(frozen_chunks, registry)
    optimizer_root = optimizer_state_root(frozen_states, registry, hyperparameters)
    training_root = training_state_root_from_payloads(
        frozen_chunks,
        frozen_states,
        registry,
        hyperparameters,
    )
    logical_root = logical_run_state_root(
        run_id=RUN_ID,
        config_sha256=CONFIG_SHA256,
        dataset_sha256=DATASET_SHA256,
        model_schema_sha256=registry.model_schema_sha256,
        global_step=0,
        next_cursor_sha256=step_cursor_sha256(epoch=0, batch=0),
        model_root=model_root,
        optimizer_root=optimizer_root,
    )
    manifest = CheckpointManifest(
        run_id=RUN_ID,
        generation=0,
        parent_manifest_sha256=None,
        config_sha256=CONFIG_SHA256,
        dataset_sha256=DATASET_SHA256,
        model_schema_sha256=registry.model_schema_sha256,
        chunk_schema_version=1,
        chunk_elements=4096,
        global_step=0,
        data_cursor=DataCursorRecord.from_ledger(_ledger(), LedgerCursor(0, 0)),
        optimizer=hyperparameters,
        roots=ManifestRoots(
            model_state_sha256=model_root,
            optimizer_state_sha256=optimizer_root,
            training_state_sha256=training_root,
            logical_state_sha256=logical_root,
        ),
        runtime_state=FROZEN_RUNTIME_POLICY,
        topology=ManifestTopology(world_size=4),
        lineage=ManifestLineage(operation="snapshot", source_world_size=None, target_world_size=4),
        chunks=tuple(manifest_chunks),
    )
    return manifest, tuple(objects)


def test_object_frame_golden_round_trip_and_raw_byte_preservation() -> None:
    value = _small_object()
    encoded = encode_object_frame(value)

    assert encoded[: _PREFIX.size].hex() == "534c434b4f424a31000100000000027a0000000000000004"
    assert (
        object_sha256(encoded) == "5aad575d970cf37aa00fbf5622e82dbb200ead7614595153cdf8edbd8f69d736"
    )
    assert value.sha256 == object_sha256(encoded)
    assert decode_object_frame(encoded, expected_sha256=value.sha256) == value
    assert encode_object_frame(decode_object_frame(encoded)) == encoded
    assert decode_object_frame(encoded).payload is not None
    assert decode_object_frame(encoded).payload == struct.pack("<f", 1.0)


def test_object_frame_accepts_exact_bounds_scalar_and_negative_zero() -> None:
    model_schema = "3" * 64
    chunk_id = chunk_id_for(
        model_schema_sha256=model_schema,
        parameter_name="x" * 256,
        parameter_shape=(4096,),
        element_start=0,
        element_end=4096,
    )
    payload = struct.pack("<f", -0.0) + b"\x00" * (OBJECT_PAYLOAD_MAX_BYTES - 4)
    value = TensorObject(
        header=TensorObjectHeader(
            object_kind="second_moment",
            run_id=RUN_ID,
            generation=(1 << 63) - 1,
            global_step=(1 << 63) - 1,
            config_sha256=CONFIG_SHA256,
            dataset_sha256=DATASET_SHA256,
            model_schema_sha256=model_schema,
            ordinal=(1 << 63) - 1,
            chunk_id=chunk_id,
            parameter_name="x" * 256,
            parameter_shape=(4096,),
            dtype="f32le",
            element_start=0,
            element_end=4096,
            payload_length=OBJECT_PAYLOAD_MAX_BYTES,
        ),
        payload=payload,
    )
    decoded = decode_object_frame(encode_object_frame(value))
    assert decoded.payload == payload

    scalar_id = chunk_id_for(
        model_schema_sha256=model_schema,
        parameter_name="scalar",
        parameter_shape=(),
        element_start=0,
        element_end=1,
    )
    scalar = replace(
        value.header,
        ordinal=0,
        chunk_id=scalar_id,
        parameter_name="scalar",
        parameter_shape=(),
        element_end=1,
        payload_length=4,
    )
    assert (
        decode_object_frame(
            encode_object_frame(TensorObject(header=scalar, payload=b"\x00" * 4))
        ).header.parameter_shape
        == ()
    )


@pytest.mark.parametrize("bits", (0x7F800000, 0xFF800000, 0x7FC00000))
def test_object_frame_rejects_every_nonfinite_category(bits: int) -> None:
    with pytest.raises(CheckpointSchemaError, match="f32le"):
        _small_object(payload=struct.pack("<I", bits))


def test_object_frame_rejects_negative_second_moment() -> None:
    with pytest.raises(CheckpointSchemaError, match="f32le"):
        _small_object(kind="second_moment", payload=struct.pack("<f", -1.0))


def test_object_prefix_budgets_fail_before_json_decode(monkeypatch: pytest.MonkeyPatch) -> None:
    def forbidden(*args: object, **kwargs: object) -> JSONValue:
        raise AssertionError("JSON decoder was reached")

    monkeypatch.setattr(checkpoint_schema, "decode_bounded_canonical_json", forbidden)
    oversized_header = _PREFIX.pack(
        OBJECT_MAGIC,
        1,
        0,
        OBJECT_HEADER_MAX_BYTES + 1,
        4,
    )
    with pytest.raises(CheckpointSchemaError, match="header length"):
        decode_object_frame(oversized_header, expected_sha256="f" * 64)
    oversized_payload = _PREFIX.pack(
        OBJECT_MAGIC,
        1,
        0,
        1,
        OBJECT_PAYLOAD_MAX_BYTES + 4,
    )
    with pytest.raises(CheckpointSchemaError, match="payload length"):
        decode_object_frame(oversized_payload, expected_sha256="f" * 64)


def test_expected_object_digest_is_rejected_before_header_decode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    encoded = encode_object_frame(_small_object())

    def forbidden(*args: object, **kwargs: object) -> JSONValue:
        raise AssertionError("canonical object header decoder was reached")

    monkeypatch.setattr(checkpoint_schema, "decode_bounded_canonical_json", forbidden)
    with pytest.raises(CheckpointSchemaError, match="object frame digest"):
        decode_object_frame(encoded, expected_sha256="f" * 64)


def test_public_object_prefix_layout_is_exact_and_preallocation_safe() -> None:
    encoded = encode_object_frame(_small_object())
    layout = decode_object_prefix(encoded[: _PREFIX.size], len(encoded))

    assert type(layout) is ObjectFrameLayout
    assert layout == ObjectFrameLayout(
        json_header_length=len(encoded) - _PREFIX.size - 4,
        payload_length=4,
        total_length=len(encoded),
    )
    assert layout.header_start == _PREFIX.size
    assert layout.header_end == layout.payload_start
    assert layout.payload_end == len(encoded)
    assert encoded[layout.payload_start : layout.payload_end] == struct.pack("<f", 1.0)

    with pytest.raises(CheckpointSchemaError, match="exact bytes"):
        decode_object_prefix(cast(bytes, bytearray(encoded[: _PREFIX.size])), len(encoded))
    with pytest.raises(CheckpointSchemaError, match="exactly 24"):
        decode_object_prefix(encoded[: _PREFIX.size - 1], len(encoded))
    with pytest.raises(CheckpointSchemaError, match="plain integer"):
        decode_object_prefix(encoded[: _PREFIX.size], cast(int, False))
    with pytest.raises(CheckpointSchemaError, match="total_length"):
        decode_object_prefix(encoded[: _PREFIX.size], MAX_SCHEMA_INTEGER + 1)
    with pytest.raises(CheckpointSchemaError, match="truncated or trailing"):
        decode_object_prefix(encoded[: _PREFIX.size], len(encoded) + 1)

    non_aligned = _PREFIX.pack(OBJECT_MAGIC, 1, 0, 1, 3)
    with pytest.raises(CheckpointSchemaError, match="divisible by four"):
        decode_object_prefix(non_aligned, _PREFIX.size + 4)


def test_object_decoder_checks_header_payload_agreement_before_payload_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    encoded = encode_object_frame(_small_object())
    document = _frame_document(encoded)
    header = encode_canonical_json(document)
    payload = encoded[-4:] + b"\x00" * 4
    candidate = _PREFIX.pack(OBJECT_MAGIC, 1, 0, len(header), len(payload)) + header + payload

    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("payload validation was reached before header/prefix agreement")

    monkeypatch.setattr(checkpoint_schema, "validate_f32le_payload", forbidden)
    with pytest.raises(CheckpointSchemaError, match="payload lengths disagree"):
        decode_object_frame(candidate)


@pytest.mark.parametrize(
    "candidate, message",
    (
        (b"", "length"),
        (_PREFIX.pack(b"BADMAGIC", 1, 0, 1, 4) + b"{}" + b"\x00" * 3, "magic"),
        (_PREFIX.pack(OBJECT_MAGIC, 2, 0, 1, 4) + b"0" + b"\x00" * 4, "version"),
        (_PREFIX.pack(OBJECT_MAGIC, 1, 1, 1, 4) + b"0" + b"\x00" * 4, "flags"),
    ),
)
def test_object_frame_rejects_bad_fixed_prefix(candidate: bytes, message: str) -> None:
    with pytest.raises(CheckpointSchemaError, match=message):
        decode_object_frame(candidate)


def test_object_frame_rejects_trailing_noncanonical_and_closed_header_violations() -> None:
    encoded = encode_object_frame(_small_object())
    with pytest.raises(CheckpointSchemaError, match="trailing"):
        decode_object_frame(encoded + b"x")
    with pytest.raises(CheckpointSchemaError, match="digest"):
        decode_object_frame(encoded, expected_sha256="f" * 64)

    magic, version, flags, header_length, payload_length = _PREFIX.unpack_from(encoded)
    header = encoded[_PREFIX.size : _PREFIX.size + header_length]
    payload = encoded[-payload_length:]
    noncanonical = b" " + header
    candidate = _PREFIX.pack(magic, version, flags, len(noncanonical), payload_length)
    with pytest.raises(CheckpointSchemaError, match="canonical"):
        decode_object_frame(candidate + noncanonical + payload)

    document = _frame_document(encoded)
    document["extra"] = 0
    with pytest.raises(CheckpointSchemaError, match="exactly"):
        decode_object_frame(_frame_with_document(encoded, document))

    document = _frame_document(encoded)
    document["generation"] = False
    with pytest.raises(CheckpointSchemaError, match="plain integer"):
        decode_object_frame(_frame_with_document(encoded, document))


def test_object_domain_records_are_exact_and_frozen() -> None:
    value = _small_object()
    attribute = "generation"
    with pytest.raises(FrozenInstanceError):
        setattr(value.header, attribute, 1)

    class StringSubclass(str):
        pass

    with pytest.raises(CheckpointSchemaError, match="object_kind"):
        replace(value.header, object_kind=cast(ObjectKind, StringSubclass("parameter")))
    with pytest.raises(CheckpointSchemaError, match="plain integer"):
        replace(value.header, generation=cast(int, False))
    with pytest.raises(CheckpointSchemaError, match="exact bytes"):
        replace(value, payload=cast(bytes, bytearray(value.payload)))


def test_public_identity_records_reject_subclass_construction() -> None:
    class LayoutSubclass(ObjectFrameLayout):
        pass

    class ObjectLocatorSubclass(ObjectLocator):
        pass

    class ManifestLocatorSubclass(ManifestLocator):
        pass

    class CommitLocatorSubclass(CommitLocator):
        pass

    class RootsSubclass(ManifestRoots):
        pass

    class TopologySubclass(ManifestTopology):
        pass

    class LineageSubclass(ManifestLineage):
        pass

    class LatestSubclass(LatestPointer):
        pass

    digest = _digest("subclass")
    with pytest.raises(CheckpointSchemaError, match="layout"):
        LayoutSubclass(json_header_length=1, payload_length=4, total_length=_PREFIX.size + 5)
    with pytest.raises(CheckpointSchemaError, match="object locator"):
        ObjectLocatorSubclass(object_sha256=digest)
    with pytest.raises(CheckpointSchemaError, match="manifest locator"):
        ManifestLocatorSubclass(generation=0, manifest_sha256=digest)
    with pytest.raises(CheckpointSchemaError, match="commit locator"):
        CommitLocatorSubclass(generation=0, commit_sha256=digest)
    with pytest.raises(CheckpointSchemaError, match="roots"):
        RootsSubclass(
            model_state_sha256=digest,
            optimizer_state_sha256=digest,
            training_state_sha256=digest,
            logical_state_sha256=digest,
        )
    with pytest.raises(CheckpointSchemaError, match="topology"):
        TopologySubclass(world_size=1)
    with pytest.raises(CheckpointSchemaError, match="lineage"):
        LineageSubclass(operation="snapshot", source_world_size=None, target_world_size=1)
    with pytest.raises(CheckpointSchemaError, match="LATEST"):
        LatestSubclass(
            run_id=digest,
            generation=0,
            commit_sha256=digest,
            manifest_sha256=digest,
        )


def test_object_header_rejects_adversarial_shapes_ranges_and_identity_drift() -> None:
    invalid_changes: tuple[tuple[dict[str, object], str], ...] = (
        ({"parameter_name": cast(str, object())}, "string"),
        ({"parameter_name": "\ud800"}, "Unicode"),
        ({"parameter_shape": cast(tuple[int, ...], [1])}, "immutable tuple"),
        ({"parameter_shape": (1,) * 9}, "rank"),
        (
            {"parameter_shape": (MAX_SCHEMA_INTEGER, 2)},
            "product",
        ),
        ({"parameter_shape": (0, 1)}, "range"),
        ({"dtype": "f64le"}, "dtype"),
        ({"element_start": 1}, "range"),
        (
            {
                "parameter_shape": (4097,),
                "element_end": 4097,
                "payload_length": OBJECT_PAYLOAD_MAX_BYTES,
            },
            "4,096",
        ),
        ({"payload_length": 8}, "payload_length"),
        ({"chunk_id": "f" * 64}, "chunk_id"),
    )
    for changes, message in invalid_changes:
        candidate = _small_object()
        for field, replacement in changes.items():
            object.__setattr__(candidate.header, field, replacement)
        with pytest.raises(CheckpointSchemaError, match=message):
            encode_object_frame(candidate)

    with pytest.raises(CheckpointSchemaError, match="payload length"):
        replace(_small_object(), payload=b"\x00" * 8)
    with pytest.raises(CheckpointSchemaError, match="exact TensorObject"):
        encode_object_frame(cast(TensorObject, object()))
    with pytest.raises(CheckpointSchemaError, match="digest input"):
        object_sha256(cast(TensorObject, object()))
    with pytest.raises(CheckpointSchemaError, match="expected_sha256"):
        decode_object_frame(encode_object_frame(_small_object()), expected_sha256="bad")

    header_document = _frame_document(encode_object_frame(_small_object()))
    header_document["schema"] = "wrong"
    with pytest.raises(CheckpointSchemaError, match="schema"):
        decode_object_frame(
            _frame_with_document(encode_object_frame(_small_object()), header_document)
        )

    header_document = _frame_document(encode_object_frame(_small_object()))
    header_document["object_kind"] = "gradient"
    with pytest.raises(CheckpointSchemaError, match="object_kind"):
        decode_object_frame(
            _frame_with_document(encode_object_frame(_small_object()), header_document)
        )

    header_document = _frame_document(encode_object_frame(_small_object()))
    header_document["parameter_shape"] = cast(JSONValue, {})
    with pytest.raises(CheckpointSchemaError, match="array"):
        decode_object_frame(
            _frame_with_document(encode_object_frame(_small_object()), header_document)
        )


def test_object_chunk_factories_require_exact_chunk_specs() -> None:
    with pytest.raises(CheckpointSchemaError, match="exact ChunkSpec"):
        TensorObjectHeader.for_chunk(
            object_kind="parameter",
            run_id=RUN_ID,
            generation=0,
            global_step=0,
            config_sha256=CONFIG_SHA256,
            dataset_sha256=DATASET_SHA256,
            model_schema_sha256="3" * 64,
            chunk=cast(ChunkSpec, object()),
        )
    with pytest.raises(CheckpointSchemaError, match="exact ChunkSpec"):
        ManifestChunk.from_chunk_spec(
            cast(ChunkSpec, object()),
            parameter_object_sha256="3" * 64,
            first_moment_object_sha256="4" * 64,
            second_moment_object_sha256="5" * 64,
        )


def test_object_and_manifest_chunk_records_reject_subclass_instances() -> None:
    value = _small_object()

    class HeaderSubclass(TensorObjectHeader):
        pass

    class ObjectSubclass(TensorObject):
        pass

    class ChunkSubclass(ManifestChunk):
        pass

    header = value.header
    with pytest.raises(CheckpointSchemaError, match="object header"):
        HeaderSubclass(
            object_kind=header.object_kind,
            run_id=header.run_id,
            generation=header.generation,
            global_step=header.global_step,
            config_sha256=header.config_sha256,
            dataset_sha256=header.dataset_sha256,
            model_schema_sha256=header.model_schema_sha256,
            ordinal=header.ordinal,
            chunk_id=header.chunk_id,
            parameter_name=header.parameter_name,
            parameter_shape=header.parameter_shape,
            dtype=header.dtype,
            element_start=header.element_start,
            element_end=header.element_end,
            payload_length=header.payload_length,
        )
    with pytest.raises(CheckpointSchemaError, match="exact TensorObjectHeader"):
        ObjectSubclass(header=header, payload=value.payload)

    chunk = _manifest().chunks[0]
    with pytest.raises(CheckpointSchemaError, match="manifest chunk"):
        ChunkSubclass(
            ordinal=chunk.ordinal,
            chunk_id=chunk.chunk_id,
            parameter_name=chunk.parameter_name,
            parameter_shape=chunk.parameter_shape,
            dtype=chunk.dtype,
            element_start=chunk.element_start,
            element_end=chunk.element_end,
            parameter_object_sha256=chunk.parameter_object_sha256,
            first_moment_object_sha256=chunk.first_moment_object_sha256,
            second_moment_object_sha256=chunk.second_moment_object_sha256,
        )


def test_data_cursor_records_reject_alternate_ledger_contracts_and_bounds() -> None:
    invalid_changes: tuple[tuple[dict[str, object], str], ...] = (
        ({"batch_size": 95}, "batch_size"),
        ({"cursor": cast(LedgerCursor, object())}, "cursor"),
        ({"drop_last": True}, "drop_last"),
        ({"permutation_algorithm": "alternate"}, "permutation"),
        ({"run_seed_hex": "F" * 16}, "run_seed_hex"),
        ({"sample_count": 97}, "complete batches"),
        ({"slot_count": 11}, "slot_count"),
        ({"slot_size": 7}, "slot_size"),
        ({"cursor": LedgerCursor(0, 1)}, "outside"),
        (
            {"sample_count": 192, "cursor": LedgerCursor(MAX_SCHEMA_INTEGER, 0)},
            "global step",
        ),
        ({"ledger_sha256": "f" * 64}, "does not bind"),
    )
    for changes, message in invalid_changes:
        candidate = DataCursorRecord.from_ledger(_ledger(), LedgerCursor(0, 0))
        for field, replacement in changes.items():
            object.__setattr__(candidate, field, replacement)
        with pytest.raises(CheckpointSchemaError, match=message):
            encode_data_cursor(candidate)

    with pytest.raises(CheckpointSchemaError, match="exact ledger"):
        DataCursorRecord.from_ledger(cast(DataLedger, object()), LedgerCursor(0, 0))
    with pytest.raises(CheckpointSchemaError, match="exact ledger"):
        DataCursorRecord.from_ledger(_ledger(), cast(LedgerCursor, object()))


def test_manifest_commit_and_latest_frozen_goldens_round_trip() -> None:
    manifest = _manifest()
    manifest_bytes = encode_manifest(manifest)
    assert len(manifest_bytes) == 15_951
    assert manifest_sha256(manifest_bytes) == (
        "c1657908bb5e3984ee217c70a954cfaae89180fc6aec8615ae903f8a8509bba3"
    )
    assert decode_manifest(manifest_bytes, expected_sha256=manifest.sha256) == manifest
    assert encode_manifest(decode_manifest(manifest_bytes)) == manifest_bytes

    commit = CheckpointCommit(
        run_id=RUN_ID,
        generation=0,
        parent_commit_sha256=None,
        parent_manifest_sha256=None,
        manifest_sha256=manifest.sha256,
        state_root_sha256=manifest.roots.logical_state_sha256,
    )
    commit_bytes = encode_commit(commit)
    assert commit_bytes == (
        b'{"generation":0,"manifest_sha256":"c1657908bb5e3984ee217c70a954cfaae89180fc6aec8615ae903f8a8509bba3",'
        b'"parent_commit_sha256":null,"parent_manifest_sha256":null,"run_id":"0000000000000000000000000000000000000000000000000000000000000000",'
        b'"schema":"shardlift.checkpoint.commit.v1","state_root_sha256":"196379a63093ce74f6360590ebedda063affd7bd6dd4b0a6d8dedc77fa72c92e"}'
    )
    assert commit.sha256 == "ca573dcc779ff8602ea3445fcc36155e2fac4646afe26ff5f8a48977e85f19b2"
    assert decode_commit(commit_bytes, expected_sha256=commit.sha256) == commit

    latest = LatestPointer(
        run_id=RUN_ID,
        generation=0,
        commit_sha256=commit.sha256,
        manifest_sha256=manifest.sha256,
    )
    latest_bytes = encode_latest(latest)
    assert latest_bytes == (
        b'{"commit_sha256":"ca573dcc779ff8602ea3445fcc36155e2fac4646afe26ff5f8a48977e85f19b2",'
        b'"generation":0,"manifest_sha256":"c1657908bb5e3984ee217c70a954cfaae89180fc6aec8615ae903f8a8509bba3",'
        b'"run_id":"0000000000000000000000000000000000000000000000000000000000000000",'
        b'"schema":"shardlift.checkpoint.latest.v1"}'
    )
    assert decode_latest(latest_bytes) == latest
    validate_latest_link(latest, commit, manifest)


def test_expected_manifest_and_commit_digests_are_rejected_before_json_decode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manifest = _manifest()
    manifest_bytes = encode_manifest(manifest)
    commit = CheckpointCommit(
        run_id=RUN_ID,
        generation=0,
        parent_commit_sha256=None,
        parent_manifest_sha256=None,
        manifest_sha256=manifest.sha256,
        state_root_sha256=manifest.roots.logical_state_sha256,
    )
    commit_bytes = encode_commit(commit)

    def forbidden(*args: object, **kwargs: object) -> JSONValue:
        raise AssertionError("canonical JSON decoder was reached")

    monkeypatch.setattr(checkpoint_schema, "decode_bounded_canonical_json", forbidden)
    with pytest.raises(CheckpointSchemaError, match="manifest digest"):
        decode_manifest(manifest_bytes, expected_sha256="f" * 64)
    with pytest.raises(CheckpointSchemaError, match="commit digest"):
        decode_commit(commit_bytes, expected_sha256="f" * 64)


def test_manifest_and_commit_physical_budgets_precede_expected_digest_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def forbidden(*args: object, **kwargs: object) -> JSONValue:
        raise AssertionError("canonical JSON decoder was reached")

    monkeypatch.setattr(checkpoint_schema, "decode_bounded_canonical_json", forbidden)
    with pytest.raises(CheckpointSchemaError, match="exact bytes"):
        decode_manifest(cast(bytes, bytearray(b"{}")), expected_sha256="f" * 64)
    with pytest.raises(CheckpointSchemaError, match="byte budget"):
        decode_manifest(b"", expected_sha256="f" * 64)
    with pytest.raises(CheckpointSchemaError, match="byte budget"):
        decode_commit(b"x" * (COMMIT_MAX_BYTES + 1), expected_sha256="f" * 64)


def test_shared_bounded_decoder_enforces_bytes_depth_items_and_canonical_equality() -> None:
    with pytest.raises(CheckpointSchemaError, match="exact bytes"):
        decode_bounded_canonical_json(
            cast(bytes, bytearray(b"{}")),
            name="record",
            max_bytes=2,
            max_depth=1,
            max_items=1,
        )
    with pytest.raises(CheckpointSchemaError, match="byte budget"):
        decode_bounded_canonical_json(
            b"{}",
            name="record",
            max_bytes=1,
            max_depth=1,
            max_items=1,
        )
    with pytest.raises(CheckpointSchemaError, match="canonical"):
        decode_bounded_canonical_json(
            b'{ "a":1}',
            name="record",
            max_bytes=16,
            max_depth=1,
            max_items=2,
        )
    with pytest.raises(CheckpointSchemaError, match="canonical"):
        decode_bounded_canonical_json(
            b"[[[0]]]",
            name="record",
            max_bytes=16,
            max_depth=2,
            max_items=4,
        )
    with pytest.raises(CheckpointSchemaError, match="canonical"):
        decode_bounded_canonical_json(
            b"[0,1]",
            name="record",
            max_bytes=16,
            max_depth=1,
            max_items=1,
        )


def test_manifest_rejects_noncanonical_extra_nested_and_wrong_primitive_types() -> None:
    encoded = encode_manifest(_manifest())
    with pytest.raises(CheckpointSchemaError, match="canonical"):
        decode_manifest(encoded + b"\n")
    document = cast(dict[str, JSONValue], decode_canonical_json(encoded))
    topology = cast(dict[str, JSONValue], document["topology"])
    topology["extra"] = 0
    with pytest.raises(CheckpointSchemaError, match=r"topology.*exactly"):
        decode_manifest(encode_canonical_json(document))

    document = cast(dict[str, JSONValue], decode_canonical_json(encoded))
    document["generation"] = False
    with pytest.raises(CheckpointSchemaError, match="plain integer"):
        decode_manifest(encode_canonical_json(document))


def test_manifest_decoder_rejects_closed_nested_schema_and_algorithm_drift() -> None:
    encoded = encode_manifest(_manifest())

    with pytest.raises(CheckpointSchemaError, match="manifest must be an object"):
        decode_manifest(b"[]")

    def document() -> dict[str, JSONValue]:
        return cast(dict[str, JSONValue], decode_canonical_json(encoded))

    candidate = document()
    candidate["schema"] = "shardlift.checkpoint.manifest.v2"
    with pytest.raises(CheckpointSchemaError, match="manifest schema"):
        decode_manifest(encode_canonical_json(candidate))

    candidate = document()
    candidate.pop("roots")
    with pytest.raises(CheckpointSchemaError, match="exactly"):
        decode_manifest(encode_canonical_json(candidate))

    candidate = document()
    optimizer = cast(dict[str, JSONValue], candidate["optimizer"])
    optimizer["algorithm"] = "sgd"
    with pytest.raises(CheckpointSchemaError, match="adamw"):
        decode_manifest(encode_canonical_json(candidate))

    candidate = document()
    optimizer = cast(dict[str, JSONValue], candidate["optimizer"])
    hyperparameters = cast(dict[str, JSONValue], optimizer["hyperparameters"])
    hyperparameters["learning_rate_binary64"] = "not-a-float"
    with pytest.raises(CheckpointSchemaError, match=r"float\.hex"):
        decode_manifest(encode_canonical_json(candidate))

    candidate = document()
    optimizer = cast(dict[str, JSONValue], candidate["optimizer"])
    hyperparameters = cast(dict[str, JSONValue], optimizer["hyperparameters"])
    hyperparameters["learning_rate_binary64"] = "0x1.0p-10"
    with pytest.raises(CheckpointSchemaError, match="not canonical"):
        decode_manifest(encode_canonical_json(candidate))

    candidate = document()
    data_cursor = cast(dict[str, JSONValue], candidate["data_cursor"])
    data_cursor["schema"] = "shardlift.data-ledger.cursor.v2"
    with pytest.raises(CheckpointSchemaError, match="data_cursor schema"):
        decode_manifest(encode_canonical_json(candidate))

    candidate = document()
    runtime = cast(dict[str, JSONValue], candidate["runtime_state"])
    runtime["intra_op_threads"] = 2
    with pytest.raises(CheckpointSchemaError, match="runtime_state"):
        decode_manifest(encode_canonical_json(candidate))

    candidate = document()
    topology = cast(dict[str, JSONValue], candidate["topology"])
    topology["ownership"] = "rendezvous"
    with pytest.raises(CheckpointSchemaError, match="ownership"):
        decode_manifest(encode_canonical_json(candidate))

    candidate = document()
    lineage = cast(dict[str, JSONValue], candidate["lineage"])
    lineage["operation"] = "live_reshard"
    with pytest.raises(CheckpointSchemaError, match=r"lineage\.operation"):
        decode_manifest(encode_canonical_json(candidate))

    candidate = document()
    candidate["chunks"] = cast(JSONValue, {})
    with pytest.raises(CheckpointSchemaError, match="array"):
        decode_manifest(encode_canonical_json(candidate))


def test_manifest_rebuilds_frozen_registry_and_rejects_cursor_and_root_drift() -> None:
    manifest = _manifest()
    encoded = encode_manifest(manifest)
    document = cast(dict[str, JSONValue], decode_canonical_json(encoded))
    chunks = cast(list[JSONValue], document["chunks"])
    chunks[0], chunks[1] = chunks[1], chunks[0]
    with pytest.raises(CheckpointSchemaError, match="frozen registry"):
        decode_manifest(encode_canonical_json(document))

    document = cast(dict[str, JSONValue], decode_canonical_json(encoded))
    data_cursor = cast(dict[str, JSONValue], document["data_cursor"])
    data_cursor["ledger_sha256"] = "f" * 64
    with pytest.raises(CheckpointSchemaError, match="ledger_sha256"):
        decode_manifest(encode_canonical_json(document))

    document = cast(dict[str, JSONValue], decode_canonical_json(encoded))
    document["global_step"] = 1
    with pytest.raises(CheckpointSchemaError, match="global_step"):
        decode_manifest(encode_canonical_json(document))

    document = cast(dict[str, JSONValue], decode_canonical_json(encoded))
    roots = cast(dict[str, JSONValue], document["roots"])
    roots["training_state_sha256"] = "f" * 64
    with pytest.raises(CheckpointSchemaError, match="training root"):
        decode_manifest(encode_canonical_json(document))


def test_manifest_rejects_alternate_model_spec_and_chunk_constants() -> None:
    manifest = _manifest()
    with pytest.raises(CheckpointSchemaError, match="chunk_elements"):
        replace(manifest, chunk_elements=2048)
    with pytest.raises(CheckpointSchemaError, match="chunk_schema_version"):
        replace(manifest, chunk_schema_version=2)
    with pytest.raises(CheckpointSchemaError, match="model schema"):
        replace(manifest, model_schema_sha256="f" * 64)

    class ModelSpecSubclass(ModelSpec):
        pass

    with pytest.raises(CheckpointSchemaError, match="exact frozen"):
        decode_manifest(encode_manifest(manifest), model_spec=ModelSpecSubclass())


def test_manifest_chunk_and_topology_records_reject_invalid_public_values() -> None:
    manifest = _manifest()
    chunk = manifest.chunks[0]
    with pytest.raises(CheckpointSchemaError, match="dtype"):
        replace(chunk, dtype="f64le")
    with pytest.raises(CheckpointSchemaError, match="element range"):
        replace(chunk, element_end=chunk.element_start)
    with pytest.raises(CheckpointSchemaError, match="distinct"):
        replace(chunk, first_moment_object_sha256=chunk.parameter_object_sha256)

    splittable = next(
        item
        for item in manifest.chunks
        if item.element_end - item.element_start == 4096
        and item.element_end < max(1, math.prod(item.parameter_shape))
    )
    with pytest.raises(CheckpointSchemaError, match="4,096"):
        replace(splittable, element_end=splittable.element_end + 1)

    with pytest.raises(CheckpointSchemaError, match=r"topology\.world_size"):
        ManifestTopology(world_size=0)
    with pytest.raises(CheckpointSchemaError, match=r"topology\.world_size"):
        ManifestTopology(world_size=13)
    with pytest.raises(CheckpointSchemaError, match=r"lineage\.operation"):
        ManifestLineage(
            operation=cast(checkpoint_schema.CheckpointOperation, "live_reshard"),
            source_world_size=None,
            target_world_size=4,
        )
    with pytest.raises(CheckpointSchemaError, match="source_world_size"):
        ManifestLineage(operation="offline_reshard", source_world_size=0, target_world_size=4)


def test_manifest_validation_rejects_mutated_frozen_records_and_reference_sets() -> None:
    manifest = _manifest()
    object.__setattr__(manifest, "data_cursor", object())
    with pytest.raises(CheckpointSchemaError, match="data_cursor"):
        encode_manifest(manifest)

    manifest = _manifest()
    object.__setattr__(manifest, "config_sha256", "f" * 64)
    with pytest.raises(CheckpointSchemaError, match="data_cursor config"):
        encode_manifest(manifest)

    manifest = _manifest()
    object.__setattr__(manifest, "dataset_sha256", "f" * 64)
    with pytest.raises(CheckpointSchemaError, match="data_cursor dataset"):
        encode_manifest(manifest)

    manifest = _manifest()
    object.__setattr__(manifest, "roots", object())
    with pytest.raises(CheckpointSchemaError, match="roots"):
        encode_manifest(manifest)

    manifest = _manifest()
    object.__setattr__(manifest, "optimizer", object())
    with pytest.raises(CheckpointSchemaError, match="AdamWHyperparameters"):
        encode_manifest(manifest)

    manifest = _manifest()
    bad_optimizer = AdamWHyperparameters()
    object.__setattr__(bad_optimizer, "learning_rate", 1)
    object.__setattr__(manifest, "optimizer", bad_optimizer)
    with pytest.raises(CheckpointSchemaError, match="exact floats"):
        encode_manifest(manifest)

    manifest = _manifest()
    bad_optimizer = AdamWHyperparameters()
    object.__setattr__(bad_optimizer, "learning_rate", -1.0)
    object.__setattr__(manifest, "optimizer", bad_optimizer)
    with pytest.raises(CheckpointSchemaError, match="invalid"):
        encode_manifest(manifest)

    manifest = _manifest()
    bad_runtime = replace(FROZEN_RUNTIME_POLICY)
    object.__setattr__(bad_runtime, "profile", "alternate")
    object.__setattr__(manifest, "runtime_state", bad_runtime)
    with pytest.raises(CheckpointSchemaError, match="runtime_state"):
        encode_manifest(manifest)

    manifest = _manifest()
    object.__setattr__(manifest, "topology", object())
    with pytest.raises(CheckpointSchemaError, match="topology"):
        encode_manifest(manifest)

    manifest = _manifest()
    object.__setattr__(manifest, "lineage", object())
    with pytest.raises(CheckpointSchemaError, match="lineage"):
        encode_manifest(manifest)

    manifest = _manifest()
    object.__setattr__(
        manifest,
        "lineage",
        ManifestLineage(operation="snapshot", source_world_size=None, target_world_size=3),
    )
    with pytest.raises(CheckpointSchemaError, match="lineage target"):
        encode_manifest(manifest)

    manifest = _manifest()
    object.__setattr__(
        manifest,
        "lineage",
        ManifestLineage(operation="training_checkpoint", source_world_size=4, target_world_size=4),
    )
    with pytest.raises(CheckpointSchemaError, match="generation zero"):
        encode_manifest(manifest)

    manifest = _manifest()
    object.__setattr__(manifest, "chunks", list(manifest.chunks))
    with pytest.raises(CheckpointSchemaError, match="immutable tuple"):
        encode_manifest(manifest)

    manifest = _manifest()
    object.__setattr__(manifest, "chunks", manifest.chunks[:-1])
    with pytest.raises(CheckpointSchemaError, match="frozen registry"):
        encode_manifest(manifest)

    manifest = _manifest()
    object.__setattr__(manifest, "chunks", (object(), *manifest.chunks[1:]))
    with pytest.raises(CheckpointSchemaError, match="exact ManifestChunk"):
        encode_manifest(manifest)

    manifest = _manifest()
    drifted_chunk = replace(manifest.chunks[0], parameter_name="different")
    with pytest.raises(CheckpointSchemaError, match="frozen registry"):
        replace(manifest, chunks=(drifted_chunk, *manifest.chunks[1:]))

    manifest = _manifest()
    duplicate = replace(
        manifest.chunks[1],
        parameter_object_sha256=manifest.chunks[0].parameter_object_sha256,
    )
    with pytest.raises(CheckpointSchemaError, match="globally distinct"):
        replace(manifest, chunks=(manifest.chunks[0], duplicate, *manifest.chunks[2:]))

    manifest = _manifest()
    with pytest.raises(CheckpointSchemaError, match="logical root"):
        replace(
            manifest,
            roots=replace(manifest.roots, logical_state_sha256="f" * 64),
        )

    with pytest.raises(CheckpointSchemaError, match="exact CheckpointManifest"):
        encode_manifest(cast(CheckpointManifest, object()))
    with pytest.raises(CheckpointSchemaError, match="digest input"):
        manifest_sha256(cast(CheckpointManifest, object()))


def test_manifest_lineage_rejects_locally_impossible_generation_operations() -> None:
    parent_digest = "f" * 64
    with pytest.raises(CheckpointSchemaError, match="lineage parents"):
        _manifest(
            generation=1,
            parent_manifest_sha256=None,
            operation="training_checkpoint",
            source_world_size=4,
        )
    with pytest.raises(CheckpointSchemaError, match="lineage parents"):
        _manifest(
            generation=1,
            parent_manifest_sha256=parent_digest,
            operation="snapshot",
            source_world_size=None,
        )
    with pytest.raises(CheckpointSchemaError, match="cannot change topology"):
        _manifest(
            generation=1,
            parent_manifest_sha256=parent_digest,
            operation="training_checkpoint",
            source_world_size=3,
            target_world_size=4,
        )
    with pytest.raises(CheckpointSchemaError, match="must change topology"):
        _manifest(
            generation=1,
            parent_manifest_sha256=parent_digest,
            operation="offline_reshard",
            source_world_size=4,
            target_world_size=4,
        )


def test_commit_and_latest_closed_schemas_budgets_and_parent_rules() -> None:
    manifest = _manifest()
    commit = CheckpointCommit(
        run_id=RUN_ID,
        generation=0,
        parent_commit_sha256=None,
        parent_manifest_sha256=None,
        manifest_sha256=manifest.sha256,
        state_root_sha256=manifest.roots.logical_state_sha256,
    )
    with pytest.raises(CheckpointSchemaError, match="byte budget"):
        decode_commit(b"x" * (COMMIT_MAX_BYTES + 1))
    document = cast(dict[str, JSONValue], decode_canonical_json(encode_commit(commit)))
    document["extra"] = 0
    with pytest.raises(CheckpointSchemaError, match="canonical"):
        decode_commit(encode_canonical_json(document))
    with pytest.raises(CheckpointSchemaError, match="genesis"):
        replace(commit, parent_commit_sha256="f" * 64)
    with pytest.raises(CheckpointSchemaError, match="non-genesis"):
        replace(commit, generation=1)
    with pytest.raises(CheckpointSchemaError, match="digest"):
        decode_commit(encode_commit(commit), expected_sha256="f" * 64)

    latest = LatestPointer(
        run_id=RUN_ID,
        generation=0,
        commit_sha256=commit.sha256,
        manifest_sha256=manifest.sha256,
    )
    latest_document = cast(dict[str, JSONValue], decode_canonical_json(encode_latest(latest)))
    latest_document["extra"] = 0
    with pytest.raises(CheckpointSchemaError, match="canonical"):
        decode_latest(encode_canonical_json(latest_document))
    with pytest.raises(CheckpointSchemaError, match="supplied"):
        validate_latest_link(replace(latest, commit_sha256="f" * 64), commit, manifest)


def test_commit_and_latest_public_codecs_reject_wrong_types_and_schema_versions() -> None:
    manifest = _manifest()
    commit = CheckpointCommit(
        run_id=RUN_ID,
        generation=0,
        parent_commit_sha256=None,
        parent_manifest_sha256=None,
        manifest_sha256=manifest.sha256,
        state_root_sha256=manifest.roots.logical_state_sha256,
    )
    encoded_commit = encode_commit(commit)
    assert commit_sha256(encoded_commit) == commit.sha256
    with pytest.raises(CheckpointSchemaError, match="digest input"):
        commit_sha256(cast(CheckpointCommit, object()))
    with pytest.raises(CheckpointSchemaError, match="exact CheckpointCommit"):
        encode_commit(cast(CheckpointCommit, object()))

    commit_document = cast(dict[str, JSONValue], decode_canonical_json(encoded_commit))
    commit_document["schema"] = "shardlift.checkpoint.commit.v2"
    with pytest.raises(CheckpointSchemaError, match="commit schema"):
        decode_commit(encode_canonical_json(commit_document))

    latest = LatestPointer(
        run_id=RUN_ID,
        generation=0,
        commit_sha256=commit.sha256,
        manifest_sha256=manifest.sha256,
    )
    latest_document = cast(dict[str, JSONValue], decode_canonical_json(encode_latest(latest)))
    latest_document["schema"] = "shardlift.checkpoint.latest.v2"
    with pytest.raises(CheckpointSchemaError, match="LATEST schema"):
        decode_latest(encode_canonical_json(latest_document))
    with pytest.raises(CheckpointSchemaError, match="exact LatestPointer"):
        encode_latest(cast(LatestPointer, object()))


def test_public_encoders_normalize_canonical_serializer_failures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manifest = _manifest()
    commit = CheckpointCommit(
        run_id=RUN_ID,
        generation=0,
        parent_commit_sha256=None,
        parent_manifest_sha256=None,
        manifest_sha256=manifest.sha256,
        state_root_sha256=manifest.roots.logical_state_sha256,
    )
    latest = LatestPointer(
        run_id=RUN_ID,
        generation=0,
        commit_sha256=commit.sha256,
        manifest_sha256=manifest.sha256,
    )
    cursor = DataCursorRecord.from_ledger(_ledger(), LedgerCursor(0, 0))

    def exploding_encoder(*args: object, **kwargs: object) -> bytes:
        raise ValueError("injected canonical serializer failure")

    monkeypatch.setattr(checkpoint_schema, "encode_canonical_json", exploding_encoder)
    with pytest.raises(CheckpointSchemaError, match="object header"):
        encode_object_frame(_small_object())
    with pytest.raises(CheckpointSchemaError, match="data cursor"):
        encode_data_cursor(cursor)
    with pytest.raises(CheckpointSchemaError, match="manifest"):
        encode_manifest(manifest)
    with pytest.raises(CheckpointSchemaError, match="commit"):
        encode_commit(commit)
    with pytest.raises(CheckpointSchemaError, match="LATEST"):
        encode_latest(latest)


def test_latest_link_rejects_duck_type_before_virtual_validation() -> None:
    manifest = _manifest()
    commit = CheckpointCommit(
        run_id=RUN_ID,
        generation=0,
        parent_commit_sha256=None,
        parent_manifest_sha256=None,
        manifest_sha256=manifest.sha256,
        state_root_sha256=manifest.roots.logical_state_sha256,
    )

    class LatestSpoof:
        run_id = commit.run_id
        generation = commit.generation
        commit_sha256 = commit.sha256
        manifest_sha256 = commit.manifest_sha256

        def __post_init__(self) -> None:
            return

    with pytest.raises(CheckpointSchemaError, match="latest must be LatestPointer"):
        validate_latest_link(cast(LatestPointer, LatestSpoof()), commit, manifest)


def test_full_object_set_validates_order_headers_references_bytes_and_roots(
    object_bundle: tuple[CheckpointManifest, tuple[TensorObject, ...]],
) -> None:
    manifest, objects = object_bundle
    object_state = validate_manifest_objects(manifest, objects)
    assert type(object_state) is ManifestObjectState
    assert len(object_state.model_chunks) == len(manifest.chunks)
    assert len(object_state.optimizer_states) == len(manifest.chunks)
    assert tuple(chunk.payload for chunk in object_state.model_chunks) == tuple(
        state.parameter for state in object_state.optimizer_states
    )

    swapped = (objects[1], objects[0], *objects[2:])
    with pytest.raises(CheckpointSchemaError, match="header"):
        validate_manifest_objects(manifest, swapped)

    changed_payload = b"\x01" + objects[0].payload[1:]
    changed = (replace(objects[0], payload=changed_payload), *objects[1:])
    with pytest.raises(CheckpointSchemaError, match="digest"):
        validate_manifest_objects(manifest, changed)

    changed_model_root = "c" * 64
    changed_training = _training_root(
        manifest.model_schema_sha256,
        changed_model_root,
        manifest.roots.optimizer_state_sha256,
    )
    changed_logical = logical_run_state_root(
        run_id=manifest.run_id,
        config_sha256=manifest.config_sha256,
        dataset_sha256=manifest.dataset_sha256,
        model_schema_sha256=manifest.model_schema_sha256,
        global_step=manifest.global_step,
        next_cursor_sha256=step_cursor_sha256(epoch=0, batch=0),
        model_root=changed_model_root,
        optimizer_root=manifest.roots.optimizer_state_sha256,
    )
    drifted = replace(
        manifest,
        roots=replace(
            manifest.roots,
            model_state_sha256=changed_model_root,
            training_state_sha256=changed_training,
            logical_state_sha256=changed_logical,
        ),
    )
    with pytest.raises(CheckpointSchemaError, match="payload roots"):
        validate_manifest_objects(drifted, objects)


def test_object_set_validator_rejects_non_sequences_counts_types_and_root_failures(
    object_bundle: tuple[CheckpointManifest, tuple[TensorObject, ...]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manifest, objects = object_bundle
    with pytest.raises(CheckpointSchemaError, match="sequence"):
        validate_manifest_objects(manifest, cast(tuple[TensorObject, ...], "objects"))
    with pytest.raises(CheckpointSchemaError, match="exactly three"):
        validate_manifest_objects(manifest, ())
    with pytest.raises(CheckpointSchemaError, match="exactly three"):
        validate_manifest_objects(manifest, (cast(TensorObject, object()), *objects[1:]))

    with pytest.raises(CheckpointSchemaError, match="model chunks"):
        ManifestObjectState(model_chunks=cast(tuple[ChunkPayload, ...], []), optimizer_states=())
    with pytest.raises(CheckpointSchemaError, match="optimizer states"):
        ManifestObjectState(
            model_chunks=(),
            optimizer_states=(cast(TensorAdamWChunkState, object()),),
        )

    def invalid_model_root(*args: object, **kwargs: object) -> str:
        raise ValueError("injected logical-state failure")

    monkeypatch.setattr(checkpoint_schema, "model_state_root_from_chunks", invalid_model_root)
    with pytest.raises(CheckpointSchemaError, match="valid logical state"):
        validate_manifest_objects(manifest, objects)


def test_manifest_parent_commit_chain_and_offline_reshard_rules() -> None:
    parent = _manifest()
    child = _manifest(
        generation=1,
        cursor=LedgerCursor(1, 0),
        parent_manifest_sha256=parent.sha256,
        operation="training_checkpoint",
        source_world_size=4,
        target_world_size=4,
        namespace="training-1",
    )
    validate_manifest_transition_metadata(child, parent)

    parent_commit = CheckpointCommit(
        run_id=RUN_ID,
        generation=0,
        parent_commit_sha256=None,
        parent_manifest_sha256=None,
        manifest_sha256=parent.sha256,
        state_root_sha256=parent.roots.logical_state_sha256,
    )
    child_commit = CheckpointCommit(
        run_id=RUN_ID,
        generation=1,
        parent_commit_sha256=parent_commit.sha256,
        parent_manifest_sha256=parent.sha256,
        manifest_sha256=child.sha256,
        state_root_sha256=child.roots.logical_state_sha256,
    )
    validate_commit_manifest_link(
        child_commit,
        child,
        parent_commit=parent_commit,
        parent_manifest=parent,
    )

    offline = _manifest(
        generation=1,
        cursor=LedgerCursor(0, 0),
        parent_manifest_sha256=parent.sha256,
        operation="offline_reshard",
        source_world_size=4,
        target_world_size=3,
        namespace="reshard-1",
    )
    validate_manifest_transition_metadata(offline, parent)

    not_advanced = replace(
        child,
        global_step=0,
        data_cursor=parent.data_cursor,
        roots=parent.roots,
    )
    with pytest.raises(CheckpointSchemaError, match="strictly advance"):
        validate_manifest_transition_metadata(not_advanced, parent)
    with pytest.raises(CheckpointSchemaError, match="evidence"):
        validate_commit_manifest_link(child_commit, child, parent_commit=parent_commit)


def test_new_generation_cannot_reuse_generation_bound_object_references() -> None:
    parent = _manifest()
    child = _manifest(
        generation=1,
        cursor=LedgerCursor(1, 0),
        parent_manifest_sha256=parent.sha256,
        operation="training_checkpoint",
        source_world_size=4,
        target_world_size=4,
        namespace="new",
    )
    reused = replace(child, chunks=parent.chunks)
    with pytest.raises(CheckpointSchemaError, match="rewrite"):
        validate_manifest_transition_metadata(reused, parent)


def test_transition_validator_rejects_chain_identity_and_offline_reshard_drift() -> None:
    parent = _manifest()
    valid_child = _manifest(
        generation=1,
        cursor=LedgerCursor(1, 0),
        parent_manifest_sha256=parent.sha256,
        operation="training_checkpoint",
        source_world_size=4,
        target_world_size=4,
        namespace="transition-child",
    )

    jumped = _manifest(
        generation=2,
        cursor=LedgerCursor(1, 0),
        parent_manifest_sha256=parent.sha256,
        operation="training_checkpoint",
        source_world_size=4,
        target_world_size=4,
        namespace="jumped",
    )
    with pytest.raises(CheckpointSchemaError, match="generation plus one"):
        validate_manifest_transition_metadata(jumped, parent)

    wrong_parent = _manifest(
        generation=1,
        cursor=LedgerCursor(1, 0),
        parent_manifest_sha256="f" * 64,
        operation="training_checkpoint",
        source_world_size=4,
        target_world_size=4,
        namespace="wrong-parent",
    )
    with pytest.raises(CheckpointSchemaError, match="bind the parent"):
        validate_manifest_transition_metadata(wrong_parent, parent)

    changed_optimizer = replace(
        valid_child,
        optimizer=AdamWHyperparameters(learning_rate=2e-3),
    )
    with pytest.raises(CheckpointSchemaError, match="chain invariants"):
        validate_manifest_transition_metadata(changed_optimizer, parent)

    alternate_ledger = DataLedger(
        tuple(reversed(range(96))),
        run_seed=1,
        dataset_sha256=DATASET_SHA256,
        config_sha256=CONFIG_SHA256,
    )
    changed_ledger = replace(
        valid_child,
        data_cursor=DataCursorRecord.from_ledger(alternate_ledger, LedgerCursor(1, 0)),
    )
    with pytest.raises(CheckpointSchemaError, match="data-ledger identity"):
        validate_manifest_transition_metadata(changed_ledger, parent)

    wrong_source = _manifest(
        generation=1,
        cursor=LedgerCursor(0, 0),
        parent_manifest_sha256=parent.sha256,
        operation="offline_reshard",
        source_world_size=3,
        target_world_size=4,
        namespace="wrong-source",
    )
    with pytest.raises(CheckpointSchemaError, match="source topology"):
        validate_manifest_transition_metadata(wrong_source, parent)

    advanced_offline = _manifest(
        generation=1,
        cursor=LedgerCursor(1, 0),
        parent_manifest_sha256=parent.sha256,
        operation="offline_reshard",
        source_world_size=4,
        target_world_size=3,
        namespace="advanced-offline",
    )
    with pytest.raises(CheckpointSchemaError, match="preserve step"):
        validate_manifest_transition_metadata(advanced_offline, parent)

    drifted_offline = _manifest(
        generation=1,
        cursor=LedgerCursor(0, 0),
        parent_manifest_sha256=parent.sha256,
        operation="offline_reshard",
        source_world_size=4,
        target_world_size=3,
        namespace="drifted-offline",
        model_root="c" * 64,
    )
    with pytest.raises(CheckpointSchemaError, match="preserve all semantic roots"):
        validate_manifest_transition_metadata(drifted_offline, parent)

    with pytest.raises(CheckpointSchemaError, match="manifest must be"):
        validate_manifest_transition_metadata(cast(CheckpointManifest, object()), parent)


def test_commit_link_rejects_record_binding_and_parent_commit_mismatch() -> None:
    parent = _manifest()
    child = _manifest(
        generation=1,
        cursor=LedgerCursor(1, 0),
        parent_manifest_sha256=parent.sha256,
        operation="training_checkpoint",
        source_world_size=4,
        target_world_size=4,
        namespace="commit-child",
    )
    parent_commit = CheckpointCommit(
        run_id=RUN_ID,
        generation=0,
        parent_commit_sha256=None,
        parent_manifest_sha256=None,
        manifest_sha256=parent.sha256,
        state_root_sha256=parent.roots.logical_state_sha256,
    )
    wrong_binding = replace(parent_commit, run_id="f" * 64)
    with pytest.raises(CheckpointSchemaError, match="does not bind"):
        validate_commit_manifest_link(wrong_binding, parent)

    wrong_parent_commit = CheckpointCommit(
        run_id=RUN_ID,
        generation=1,
        parent_commit_sha256="f" * 64,
        parent_manifest_sha256=parent.sha256,
        manifest_sha256=child.sha256,
        state_root_sha256=child.roots.logical_state_sha256,
    )
    with pytest.raises(CheckpointSchemaError, match="parent links"):
        validate_commit_manifest_link(
            wrong_parent_commit,
            child,
            parent_commit=parent_commit,
            parent_manifest=parent,
        )

    with pytest.raises(CheckpointSchemaError, match="commit must be"):
        validate_commit_manifest_link(cast(CheckpointCommit, object()), parent)


def test_checkpoint_schema_import_and_object_roundtrip_are_torch_free() -> None:
    repository = Path(__file__).resolve().parents[1]
    environment = os.environ.copy()
    environment["PYTHONPATH"] = os.fspath(repository / "src")
    script = """
import builtins
import struct
real_import = builtins.__import__
def guarded(name, globals=None, locals=None, fromlist=(), level=0):
    if name == "torch" or name.startswith("torch."):
        raise AssertionError("checkpoint schema imported torch")
    return real_import(name, globals, locals, fromlist, level)
builtins.__import__ = guarded
from shardlift.checkpoint_schema import TensorObject, TensorObjectHeader, decode_object_frame, encode_object_frame
from shardlift.placement import chunk_id_for
model = "3" * 64
chunk = chunk_id_for(model_schema_sha256=model, parameter_name="w", parameter_shape=(1,), element_start=0, element_end=1)
header = TensorObjectHeader(object_kind="parameter", run_id="0" * 64, generation=0, global_step=0, config_sha256="1" * 64, dataset_sha256="2" * 64, model_schema_sha256=model, ordinal=0, chunk_id=chunk, parameter_name="w", parameter_shape=(1,), dtype="f32le", element_start=0, element_end=1, payload_length=4)
value = TensorObject(header=header, payload=struct.pack("<f", 1.0))
assert decode_object_frame(encode_object_frame(value)) == value
"""
    completed = subprocess.run(
        [sys.executable, "-S", "-c", script],
        cwd=repository,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
        timeout=20.0,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr


def test_manifest_depth_constant_covers_exact_v1_shape_nesting() -> None:
    assert MANIFEST_MAX_DEPTH == 4


def test_object_locator_round_trip_and_strict_component_rejection() -> None:
    digest = _digest("object-locator")
    locator = ObjectLocator(object_sha256=digest)

    assert locator.fanout == digest[:2]
    assert locator.object_name == digest[2:]
    assert locator.components == (digest[:2], digest[2:])
    assert ObjectLocator.parse(*locator.components) == locator

    invalid_components = (
        ("a", digest[2:]),
        ("abc", digest[2:]),
        ("A0", digest[2:]),
        ("..", digest[2:]),
        ("a/", digest[2:]),
        (digest[:2], digest[2:-1]),
        (digest[:2], digest[2:] + "0"),
        (digest[:2], digest[2:-1] + "A"),
        (digest[:2], digest[2:-1] + "/"),
    )
    for fanout, object_name in invalid_components:
        with pytest.raises(CheckpointSchemaError):
            ObjectLocator.parse(fanout, object_name)


def test_manifest_and_commit_locators_render_and_parse_exact_ascii_filenames() -> None:
    manifest_digest = _digest("manifest-locator")
    commit_digest = _digest("commit-locator")
    manifest = ManifestLocator(generation=7, manifest_sha256=manifest_digest)
    commit = CommitLocator(generation=7, commit_sha256=commit_digest)

    assert manifest.filename == f"00000000000000000007-{manifest_digest}.json"
    assert commit.filename == f"00000000000000000007-{commit_digest}.json"
    assert ManifestLocator.parse(manifest.filename) == manifest
    assert CommitLocator.parse(commit.filename) == commit

    maximum = ManifestLocator(generation=MAX_SCHEMA_INTEGER, manifest_sha256=manifest_digest)
    assert maximum.filename.startswith("09223372036854775807-")
    assert ManifestLocator.parse(maximum.filename) == maximum
    with pytest.raises(CheckpointSchemaError, match="generation"):
        CommitLocator(generation=MAX_SCHEMA_INTEGER + 1, commit_sha256=commit_digest)


def test_generation_digest_locators_reject_width_unicode_case_and_path_characters() -> None:
    digest = _digest("strict-locator")
    unicode_zero = "\N{ARABIC-INDIC DIGIT ZERO}"
    invalid_filenames = (
        f"{'0' * 19}-{digest}.json",
        f"{'0' * 21}-{digest}.json",
        f"{unicode_zero * 20}-{digest}.json",
        f"{'0' * 20}-{digest.upper()}.json",
        f"{'0' * 20}-{digest[:-1]}/.json",
        f"{'0' * 20}-{digest}.JSON",
        f"{'9' * 20}-{digest}.json",
        f"../{'0' * 20}-{digest}.json",
    )
    for filename in invalid_filenames:
        with pytest.raises(CheckpointSchemaError):
            ManifestLocator.parse(filename)
        with pytest.raises(CheckpointSchemaError):
            CommitLocator.parse(filename)

    class StringSubclass(str):
        pass

    canonical = f"{'0' * 20}-{digest}.json"
    with pytest.raises(CheckpointSchemaError, match="exact string"):
        ManifestLocator.parse(cast(str, StringSubclass(canonical)))


def test_data_cursor_public_encoder_matches_ledger_and_uses_exact_caps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ledger = _ledger()
    cursor = LedgerCursor(0, 0)
    decode_limits: dict[str, int] = {}
    encode_limits: dict[str, int] = {}
    real_bounded_decode = checkpoint_schema.decode_bounded_canonical_json

    def bounded_decode_spy(
        data: bytes,
        *,
        name: str,
        max_bytes: int,
        max_depth: int,
        max_items: int,
    ) -> JSONValue:
        decode_limits.update(bytes=max_bytes, depth=max_depth, items=max_items)
        return real_bounded_decode(
            data,
            name=name,
            max_bytes=max_bytes,
            max_depth=max_depth,
            max_items=max_items,
        )

    monkeypatch.setattr(checkpoint_schema, "decode_bounded_canonical_json", bounded_decode_spy)
    record = DataCursorRecord.from_ledger(ledger, cursor)

    def encode_spy(
        value: JSONValue,
        *,
        max_bytes: int,
        max_depth: int,
        max_items: int,
    ) -> bytes:
        encode_limits.update(bytes=max_bytes, depth=max_depth, items=max_items)
        return encode_canonical_json(
            value,
            max_bytes=max_bytes,
            max_depth=max_depth,
            max_items=max_items,
        )

    monkeypatch.setattr(checkpoint_schema, "encode_canonical_json", encode_spy)
    assert encode_data_cursor(record) == ledger.encode_cursor(cursor)
    assert decode_limits == {"bytes": 4_096, "depth": 2, "items": 15}
    assert encode_limits == {"bytes": 4_096, "depth": 2, "items": 15}
    with pytest.raises(CheckpointSchemaError, match="exact DataCursorRecord"):
        encode_data_cursor(cast(DataCursorRecord, object()))


def test_public_api_exports_only_neutral_checkpoint_validation_names() -> None:
    exported = set(checkpoint_schema.__all__)
    assert {
        "CommitLocator",
        "ManifestLocator",
        "ManifestObjectState",
        "MAX_SCHEMA_INTEGER",
        "ObjectFrameLayout",
        "ObjectLocator",
        "decode_object_prefix",
        "encode_data_cursor",
        "validate_commit_manifest_link",
        "validate_latest_link",
        "validate_manifest_objects",
        "validate_manifest_transition_metadata",
    } <= exported
    assert {
        "CheckpointObject",
        "CheckpointObjectHeader",
        "CommitRecord",
        "Manifest",
        "VerifiedManifestObjects",
        "verify_commit_manifest",
        "verify_latest",
        "verify_manifest_objects",
        "verify_manifest_parent",
    }.isdisjoint(exported)
