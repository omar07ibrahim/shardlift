"""Torch-free in-memory checkpoint records and v0.1 wire codecs.

This module owns only closed schema validation, canonical encoding, raw object
frames, and semantic checks between records already present in memory.  It does
not name, open, install, or mutate filesystem entries.
"""

from __future__ import annotations

import hashlib
import hmac
import struct
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final, Literal, TypeAlias, cast

from shardlift.adamw import AdamWHyperparameters
from shardlift.canonical import (
    CanonicalJSONError,
    JSONValue,
    canonical_sha256,
    decode_canonical_json,
    encode_canonical_json,
)
from shardlift.ledger import (
    GLOBAL_BATCH_SIZE,
    LOGICAL_SLOT_COUNT,
    PERMUTATION_ALGORITHM,
    SLOT_SIZE,
    DataLedger,
    LedgerCursor,
    step_cursor_sha256,
)
from shardlift.model_spec import ModelSpec
from shardlift.placement import (
    CHUNK_SCHEMA_VERSION,
    DEFAULT_CHUNK_ELEMENTS,
    F32LE_DTYPE,
    MAX_CHUNK_COUNT,
    ChunkSpec,
    chunk_id_for,
)
from shardlift.runtime_policy import FROZEN_RUNTIME_POLICY, RuntimePolicy
from shardlift.state_roots import (
    ChunkPayload,
    StateRootRegistry,
    TensorAdamWChunkState,
    logical_run_state_root,
    model_state_root_from_chunks,
    optimizer_state_root,
    training_state_root_from_payloads,
    validate_f32le_payload,
)

OBJECT_MAGIC: Final = b"SLCKOBJ1"
OBJECT_VERSION: Final = 1
OBJECT_FLAGS: Final = 0
OBJECT_HEADER_MAX_BYTES: Final = 8_192
OBJECT_PAYLOAD_MAX_BYTES: Final = 16_384
DATA_CURSOR_MAX_BYTES: Final = 4_096
MANIFEST_MAX_BYTES: Final = 64 * 1024 * 1024
MANIFEST_MAX_ITEMS: Final = 2_000_000
MANIFEST_MAX_DEPTH: Final = 4
COMMIT_MAX_BYTES: Final = 4_096
LATEST_MAX_BYTES: Final = 4_096
CHECKPOINT_MAX_WORLD_SIZE: Final = 12
MAX_SCHEMA_INTEGER: Final = (1 << 63) - 1

OBJECT_SCHEMA: Final = "shardlift.checkpoint.object.v1"
MANIFEST_SCHEMA: Final = "shardlift.checkpoint.manifest.v1"
COMMIT_SCHEMA: Final = "shardlift.checkpoint.commit.v1"
LATEST_SCHEMA: Final = "shardlift.checkpoint.latest.v1"
CURSOR_SCHEMA: Final = "shardlift.data-ledger.cursor.v1"
LEDGER_SCHEMA: Final = "shardlift.data-ledger.v1"
OWNERSHIP_ALGORITHM: Final = "balanced-contiguous-ordinal-v1"

ObjectKind: TypeAlias = Literal["parameter", "first_moment", "second_moment"]
CheckpointOperation: TypeAlias = Literal["snapshot", "training_checkpoint", "offline_reshard"]

_OBJECT_KINDS: Final = frozenset(("parameter", "first_moment", "second_moment"))
_OPERATIONS: Final = frozenset(("snapshot", "training_checkpoint", "offline_reshard"))
_LOWER_HEX: Final = frozenset("0123456789abcdef")
_ASCII_DIGITS: Final = frozenset("0123456789")
_OBJECT_PREFIX: Final = struct.Struct(">8sHHIQ")


class CheckpointSchemaError(ValueError):
    """Raised when an in-memory checkpoint record or wire value is invalid."""


def _plain_int(
    value: object,
    *,
    name: str,
    minimum: int = 0,
    maximum: int = MAX_SCHEMA_INTEGER,
) -> int:
    if type(value) is not int:
        raise CheckpointSchemaError(f"{name} must be a plain integer")
    integer = value
    if integer < minimum or integer > maximum:
        raise CheckpointSchemaError(f"{name} must be in [{minimum}, {maximum}]")
    return integer


def _plain_bool(value: object, *, name: str) -> bool:
    if type(value) is not bool:
        raise CheckpointSchemaError(f"{name} must be a boolean")
    return value


def _exact_string(value: object, *, name: str, min_bytes: int = 1, max_bytes: int) -> str:
    if type(value) is not str:
        raise CheckpointSchemaError(f"{name} must be a string")
    string = value
    try:
        encoded = string.encode("utf-8", errors="strict")
    except UnicodeEncodeError as error:
        raise CheckpointSchemaError(f"{name} must contain valid Unicode scalars") from error
    if len(encoded) < min_bytes or len(encoded) > max_bytes:
        raise CheckpointSchemaError(f"{name} must contain {min_bytes}..{max_bytes} UTF-8 bytes")
    return string


def _digest(value: object, *, name: str) -> str:
    if type(value) is not str or len(value) != 64 or not set(value) <= _LOWER_HEX:
        raise CheckpointSchemaError(f"{name} must be a 64-character lowercase SHA-256 digest")
    return value


def _optional_digest(value: object, *, name: str) -> str | None:
    if value is None:
        return None
    return _digest(value, name=name)


def _mapping(value: object, *, name: str) -> dict[str, object]:
    if type(value) is not dict:
        raise CheckpointSchemaError(f"{name} must be an object")
    mapping = cast(dict[object, object], value)
    if not all(type(key) is str for key in mapping):
        raise CheckpointSchemaError(f"{name} keys must be exact strings")
    return cast(dict[str, object], mapping)


def _closed_mapping(
    value: object,
    *,
    name: str,
    fields: frozenset[str],
) -> dict[str, object]:
    mapping = _mapping(value, name=name)
    if set(mapping) != fields:
        raise CheckpointSchemaError(f"{name} must contain exactly the v0.1 fields")
    return mapping


def _list(value: object, *, name: str) -> list[object]:
    if type(value) is not list:
        raise CheckpointSchemaError(f"{name} must be an array")
    return cast(list[object], value)


def _shape(value: object, *, name: str = "parameter_shape") -> tuple[int, ...]:
    if type(value) is not tuple:
        raise CheckpointSchemaError(f"{name} must be an immutable tuple")
    raw = cast(tuple[object, ...], value)
    if len(raw) > 8:
        raise CheckpointSchemaError(f"{name} rank exceeds eight")
    dimensions = tuple(_plain_int(item, name=f"{name}[{index}]") for index, item in enumerate(raw))
    product = 1
    for dimension in dimensions:
        if dimension == 0:
            product = 0
            continue
        if product != 0 and product > MAX_SCHEMA_INTEGER // dimension:
            raise CheckpointSchemaError(f"{name} product exceeds signed 63-bit arithmetic")
        product *= dimension
    return dimensions


def _shape_from_json(value: object) -> tuple[int, ...]:
    raw = _list(value, name="parameter_shape")
    return _shape(tuple(raw))


def _shape_product(shape: tuple[int, ...]) -> int:
    product = 1
    for dimension in shape:
        product *= dimension
    return product


def _snapshot(value: object, *, name: str) -> tuple[object, ...]:
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, Sequence):
        raise CheckpointSchemaError(f"{name} must be a sequence")
    return tuple(value)


def decode_bounded_canonical_json(
    data: bytes,
    *,
    name: str,
    max_bytes: int,
    max_depth: int,
    max_items: int,
) -> JSONValue:
    """Decode exact canonical JSON only after enforcing the caller's byte cap."""
    if type(data) is not bytes:
        raise CheckpointSchemaError(f"{name} must be exact bytes")
    if not data or len(data) > max_bytes:
        raise CheckpointSchemaError(f"{name} exceeds its canonical byte budget")
    try:
        return decode_canonical_json(
            data,
            max_bytes=max_bytes,
            max_depth=max_depth,
            max_items=max_items,
        )
    except (CanonicalJSONError, TypeError, ValueError) as error:
        raise CheckpointSchemaError(f"{name} must be exact canonical JSON") from error


def _validate_wire_bytes(data: object, *, name: str, max_bytes: int) -> bytes:
    """Validate an exact, non-empty bounded wire value without decoding it."""
    if type(data) is not bytes:
        raise CheckpointSchemaError(f"{name} must be exact bytes")
    encoded = data
    if not encoded or len(encoded) > max_bytes:
        raise CheckpointSchemaError(f"{name} exceeds its canonical byte budget")
    return encoded


def _validate_expected_sha256(data: bytes, expected_sha256: str | None, *, name: str) -> None:
    """Reject a content-address mismatch before parsing untrusted structured bytes."""
    if expected_sha256 is None:
        return
    wanted = _digest(expected_sha256, name="expected_sha256")
    if not hmac.compare_digest(hashlib.sha256(data).hexdigest(), wanted):
        raise CheckpointSchemaError(f"{name} digest does not match expected_sha256")


@dataclass(frozen=True, slots=True, kw_only=True)
class ObjectFrameLayout:
    """Validated byte offsets for one complete in-memory object frame."""

    json_header_length: int
    payload_length: int
    total_length: int

    def __post_init__(self) -> None:
        if type(self) is not ObjectFrameLayout:
            raise CheckpointSchemaError("object frame layout must be ObjectFrameLayout")
        header_length = _plain_int(
            self.json_header_length,
            name="object header length",
            minimum=1,
            maximum=OBJECT_HEADER_MAX_BYTES,
        )
        payload_length = _plain_int(
            self.payload_length,
            name="object payload length",
            minimum=1,
            maximum=OBJECT_PAYLOAD_MAX_BYTES,
        )
        if payload_length % 4 != 0:
            raise CheckpointSchemaError("object payload length must be divisible by four")
        total_length = _plain_int(self.total_length, name="total_length")
        if total_length != _OBJECT_PREFIX.size + header_length + payload_length:
            raise CheckpointSchemaError("object frame has truncated or trailing data")

    @property
    def header_start(self) -> int:
        return _OBJECT_PREFIX.size

    @property
    def header_end(self) -> int:
        return self.header_start + self.json_header_length

    @property
    def payload_start(self) -> int:
        return self.header_end

    @property
    def payload_end(self) -> int:
        return self.total_length


def decode_object_prefix(prefix: bytes, total_length: int) -> ObjectFrameLayout:
    """Validate an exact fixed prefix and its complete-frame length before decoding JSON."""
    if type(prefix) is not bytes:
        raise CheckpointSchemaError("object prefix must be exact bytes")
    if len(prefix) != _OBJECT_PREFIX.size:
        raise CheckpointSchemaError("object prefix length must be exactly 24 bytes")
    checked_total = _plain_int(total_length, name="total_length")
    magic, version, flags, header_length, payload_length = _OBJECT_PREFIX.unpack(prefix)
    if magic != OBJECT_MAGIC:
        raise CheckpointSchemaError("object frame magic is invalid")
    if version != OBJECT_VERSION:
        raise CheckpointSchemaError("object frame version is invalid")
    if flags != OBJECT_FLAGS:
        raise CheckpointSchemaError("object frame flags must be zero")
    return ObjectFrameLayout(
        json_header_length=header_length,
        payload_length=payload_length,
        total_length=checked_total,
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class ObjectLocator:
    """Pure content-addressed object locator split into exact 2+62 hex components."""

    object_sha256: str

    def __post_init__(self) -> None:
        if type(self) is not ObjectLocator:
            raise CheckpointSchemaError("object locator must be ObjectLocator")
        _digest(self.object_sha256, name="object_sha256")

    @classmethod
    def parse(cls, fanout: str, object_name: str) -> ObjectLocator:
        if type(fanout) is not str or len(fanout) != 2 or not set(fanout) <= _LOWER_HEX:
            raise CheckpointSchemaError("object fanout must be exactly two lowercase hex digits")
        if (
            type(object_name) is not str
            or len(object_name) != 62
            or not set(object_name) <= _LOWER_HEX
        ):
            raise CheckpointSchemaError("object name must be exactly 62 lowercase hex digits")
        return cls(object_sha256=fanout + object_name)

    @property
    def fanout(self) -> str:
        return self.object_sha256[:2]

    @property
    def object_name(self) -> str:
        return self.object_sha256[2:]

    @property
    def components(self) -> tuple[str, str]:
        return self.fanout, self.object_name


def _parse_generation_digest_filename(value: object, *, name: str) -> tuple[int, str]:
    if type(value) is not str:
        raise CheckpointSchemaError(f"{name} must be an exact string")
    filename = value
    if len(filename) != 90 or filename[20] != "-" or filename[85:] != ".json":
        raise CheckpointSchemaError(f"{name} does not match the strict v0.1 filename format")
    generation_text = filename[:20]
    digest = filename[21:85]
    if not set(generation_text) <= _ASCII_DIGITS:
        raise CheckpointSchemaError(f"{name} generation must contain exactly 20 ASCII digits")
    generation = _plain_int(int(generation_text), name=f"{name} generation")
    if f"{generation:020d}" != generation_text:
        raise CheckpointSchemaError(f"{name} generation is not canonical")
    return generation, _digest(digest, name=f"{name} digest")


@dataclass(frozen=True, slots=True, kw_only=True)
class ManifestLocator:
    """Pure strict filename identity for one manifest record."""

    generation: int
    manifest_sha256: str

    def __post_init__(self) -> None:
        if type(self) is not ManifestLocator:
            raise CheckpointSchemaError("manifest locator must be ManifestLocator")
        _plain_int(self.generation, name="generation")
        _digest(self.manifest_sha256, name="manifest_sha256")

    @classmethod
    def parse(cls, filename: str) -> ManifestLocator:
        generation, digest = _parse_generation_digest_filename(filename, name="manifest filename")
        return cls(generation=generation, manifest_sha256=digest)

    @property
    def filename(self) -> str:
        return f"{self.generation:020d}-{self.manifest_sha256}.json"


@dataclass(frozen=True, slots=True, kw_only=True)
class CommitLocator:
    """Pure strict filename identity for one commit record."""

    generation: int
    commit_sha256: str

    def __post_init__(self) -> None:
        if type(self) is not CommitLocator:
            raise CheckpointSchemaError("commit locator must be CommitLocator")
        _plain_int(self.generation, name="generation")
        _digest(self.commit_sha256, name="commit_sha256")

    @classmethod
    def parse(cls, filename: str) -> CommitLocator:
        generation, digest = _parse_generation_digest_filename(filename, name="commit filename")
        return cls(generation=generation, commit_sha256=digest)

    @property
    def filename(self) -> str:
        return f"{self.generation:020d}-{self.commit_sha256}.json"


@dataclass(frozen=True, slots=True, kw_only=True)
class TensorObjectHeader:
    """Closed metadata header for one raw f32le checkpoint object."""

    object_kind: ObjectKind
    run_id: str
    generation: int
    global_step: int
    config_sha256: str
    dataset_sha256: str
    model_schema_sha256: str
    ordinal: int
    chunk_id: str
    parameter_name: str
    parameter_shape: tuple[int, ...]
    dtype: str
    element_start: int
    element_end: int
    payload_length: int

    def __post_init__(self) -> None:
        _validate_object_header(self)

    @classmethod
    def for_chunk(
        cls,
        *,
        object_kind: ObjectKind,
        run_id: str,
        generation: int,
        global_step: int,
        config_sha256: str,
        dataset_sha256: str,
        model_schema_sha256: str,
        chunk: ChunkSpec,
    ) -> TensorObjectHeader:
        if type(chunk) is not ChunkSpec:
            raise CheckpointSchemaError("chunk must be an exact ChunkSpec")
        return cls(
            object_kind=object_kind,
            run_id=run_id,
            generation=generation,
            global_step=global_step,
            config_sha256=config_sha256,
            dataset_sha256=dataset_sha256,
            model_schema_sha256=model_schema_sha256,
            ordinal=chunk.ordinal,
            chunk_id=chunk.chunk_id,
            parameter_name=chunk.parameter_name,
            parameter_shape=chunk.parameter_shape,
            dtype=chunk.dtype,
            element_start=chunk.element_start,
            element_end=chunk.element_end,
            payload_length=(chunk.element_end - chunk.element_start) * 4,
        )


def _validate_object_header(header: TensorObjectHeader) -> None:
    if type(header) is not TensorObjectHeader:
        raise CheckpointSchemaError("object header must be TensorObjectHeader")
    object_kind: object = header.object_kind
    if type(object_kind) is not str or object_kind not in _OBJECT_KINDS:
        raise CheckpointSchemaError("object_kind is not a v0.1 object kind")
    _digest(header.run_id, name="run_id")
    _plain_int(header.generation, name="generation")
    _plain_int(header.global_step, name="global_step")
    _digest(header.config_sha256, name="config_sha256")
    _digest(header.dataset_sha256, name="dataset_sha256")
    _digest(header.model_schema_sha256, name="model_schema_sha256")
    _plain_int(header.ordinal, name="ordinal")
    _digest(header.chunk_id, name="chunk_id")
    _exact_string(header.parameter_name, name="parameter_name", max_bytes=256)
    shape = _shape(header.parameter_shape)
    if type(header.dtype) is not str or header.dtype != F32LE_DTYPE:
        raise CheckpointSchemaError("dtype must be exactly 'f32le'")
    start = _plain_int(header.element_start, name="element_start")
    end = _plain_int(header.element_end, name="element_end")
    if start >= end or end > _shape_product(shape):
        raise CheckpointSchemaError("object element range is invalid for parameter_shape")
    elements = end - start
    if elements > DEFAULT_CHUNK_ELEMENTS:
        raise CheckpointSchemaError("object chunk exceeds 4,096 elements")
    expected_payload = elements * 4
    payload_length = _plain_int(
        header.payload_length,
        name="payload_length",
        minimum=1,
        maximum=OBJECT_PAYLOAD_MAX_BYTES,
    )
    if payload_length != expected_payload or payload_length % 4 != 0:
        raise CheckpointSchemaError("payload_length does not match the object element range")
    try:
        expected_chunk_id = chunk_id_for(
            model_schema_sha256=header.model_schema_sha256,
            parameter_name=header.parameter_name,
            parameter_shape=shape,
            dtype=header.dtype,
            element_start=start,
            element_end=end,
            schema_version=CHUNK_SCHEMA_VERSION,
        )
    except ValueError as error:
        raise CheckpointSchemaError("object chunk identity is invalid") from error
    if not hmac.compare_digest(header.chunk_id, expected_chunk_id):
        raise CheckpointSchemaError("chunk_id does not bind the object chunk metadata")


@dataclass(frozen=True, slots=True, kw_only=True)
class TensorObject:
    """One complete in-memory checkpoint object with untouched payload bytes."""

    header: TensorObjectHeader
    payload: bytes

    def __post_init__(self) -> None:
        _validate_tensor_object(self)

    @property
    def sha256(self) -> str:
        return object_sha256(self)


def _validate_tensor_object(value: TensorObject) -> None:
    if type(value) is not TensorObject or type(value.header) is not TensorObjectHeader:
        raise CheckpointSchemaError("object must contain an exact TensorObjectHeader")
    _validate_object_header(value.header)
    if type(value.payload) is not bytes:
        raise CheckpointSchemaError("object payload must be exact bytes")
    if len(value.payload) != value.header.payload_length:
        raise CheckpointSchemaError("object payload length does not match its header")
    try:
        validate_f32le_payload(
            value.payload,
            value.header.payload_length // 4,
            name="object payload",
            non_negative=value.header.object_kind == "second_moment",
        )
    except ValueError as error:
        raise CheckpointSchemaError("object payload violates the f32le contract") from error


def _object_header_document(header: TensorObjectHeader) -> dict[str, JSONValue]:
    _validate_object_header(header)
    return {
        "schema": OBJECT_SCHEMA,
        "object_kind": header.object_kind,
        "run_id": header.run_id,
        "generation": header.generation,
        "global_step": header.global_step,
        "config_sha256": header.config_sha256,
        "dataset_sha256": header.dataset_sha256,
        "model_schema_sha256": header.model_schema_sha256,
        "ordinal": header.ordinal,
        "chunk_id": header.chunk_id,
        "parameter_name": header.parameter_name,
        "parameter_shape": list(header.parameter_shape),
        "dtype": header.dtype,
        "element_start": header.element_start,
        "element_end": header.element_end,
        "payload_length": header.payload_length,
    }


_OBJECT_HEADER_FIELDS: Final = frozenset(
    (
        "schema",
        "object_kind",
        "run_id",
        "generation",
        "global_step",
        "config_sha256",
        "dataset_sha256",
        "model_schema_sha256",
        "ordinal",
        "chunk_id",
        "parameter_name",
        "parameter_shape",
        "dtype",
        "element_start",
        "element_end",
        "payload_length",
    )
)


def _object_header_from_document(value: object) -> TensorObjectHeader:
    record = _closed_mapping(
        value,
        name="object header",
        fields=_OBJECT_HEADER_FIELDS,
    )
    if type(record["schema"]) is not str or record["schema"] != OBJECT_SCHEMA:
        raise CheckpointSchemaError("object header schema is invalid")
    kind = record["object_kind"]
    if type(kind) is not str or kind not in _OBJECT_KINDS:
        raise CheckpointSchemaError("object_kind is not a v0.1 object kind")
    return TensorObjectHeader(
        object_kind=cast(ObjectKind, kind),
        run_id=_digest(record["run_id"], name="run_id"),
        generation=_plain_int(record["generation"], name="generation"),
        global_step=_plain_int(record["global_step"], name="global_step"),
        config_sha256=_digest(record["config_sha256"], name="config_sha256"),
        dataset_sha256=_digest(record["dataset_sha256"], name="dataset_sha256"),
        model_schema_sha256=_digest(record["model_schema_sha256"], name="model_schema_sha256"),
        ordinal=_plain_int(record["ordinal"], name="ordinal"),
        chunk_id=_digest(record["chunk_id"], name="chunk_id"),
        parameter_name=_exact_string(
            record["parameter_name"], name="parameter_name", max_bytes=256
        ),
        parameter_shape=_shape_from_json(record["parameter_shape"]),
        dtype=_exact_string(record["dtype"], name="dtype", max_bytes=16),
        element_start=_plain_int(record["element_start"], name="element_start"),
        element_end=_plain_int(record["element_end"], name="element_end"),
        payload_length=_plain_int(
            record["payload_length"],
            name="payload_length",
            minimum=1,
            maximum=OBJECT_PAYLOAD_MAX_BYTES,
        ),
    )


def encode_object_frame(value: TensorObject) -> bytes:
    """Encode one canonical ``SLCKOBJ1`` object frame."""
    if type(value) is not TensorObject:
        raise CheckpointSchemaError("value must be an exact TensorObject")
    _validate_tensor_object(value)
    try:
        header = encode_canonical_json(
            _object_header_document(value.header),
            max_bytes=OBJECT_HEADER_MAX_BYTES,
            max_depth=2,
            max_items=24,
        )
    except (CanonicalJSONError, TypeError, ValueError) as error:
        raise CheckpointSchemaError("object header cannot be encoded canonically") from error
    if not header or len(header) > OBJECT_HEADER_MAX_BYTES:
        raise CheckpointSchemaError("object header exceeds its byte budget")
    prefix = _OBJECT_PREFIX.pack(
        OBJECT_MAGIC,
        OBJECT_VERSION,
        OBJECT_FLAGS,
        len(header),
        len(value.payload),
    )
    return b"".join((prefix, header, value.payload))


def decode_object_frame(
    data: bytes,
    *,
    expected_sha256: str | None = None,
) -> TensorObject:
    """Decode a complete object after prefix budgets and exact length checks."""
    if type(data) is not bytes:
        raise CheckpointSchemaError("object frame must be exact bytes")
    layout = decode_object_prefix(data[: _OBJECT_PREFIX.size], len(data))
    _validate_expected_sha256(data, expected_sha256, name="object frame")
    header_bytes = data[layout.header_start : layout.header_end]
    document = decode_bounded_canonical_json(
        header_bytes,
        name="object header",
        max_bytes=OBJECT_HEADER_MAX_BYTES,
        max_depth=2,
        max_items=24,
    )
    header = _object_header_from_document(document)
    if header.payload_length != layout.payload_length:
        raise CheckpointSchemaError("prefix and header payload lengths disagree")
    payload = data[layout.payload_start : layout.payload_end]
    value = TensorObject(header=header, payload=payload)
    return value


def object_sha256(value: TensorObject | bytes) -> str:
    """Return the SHA-256 of one complete canonical object frame."""
    if type(value) is TensorObject:
        encoded = encode_object_frame(value)
    elif type(value) is bytes:
        encoded = value
        decode_object_frame(encoded)
    else:
        raise CheckpointSchemaError("object digest input must be TensorObject or exact bytes")
    return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True, slots=True, kw_only=True)
class DataCursorRecord:
    """The complete immutable DataLedger cursor envelope embedded in a manifest."""

    batch_size: int
    config_sha256: str
    cursor: LedgerCursor
    dataset_sha256: str
    drop_last: bool
    ledger_sha256: str
    permutation_algorithm: str
    run_seed_hex: str
    sample_count: int
    sample_ids_sha256: str
    slot_count: int
    slot_size: int

    def __post_init__(self) -> None:
        _validate_data_cursor(self)

    @classmethod
    def from_ledger(cls, ledger: DataLedger, cursor: LedgerCursor) -> DataCursorRecord:
        if type(ledger) is not DataLedger or type(cursor) is not LedgerCursor:
            raise CheckpointSchemaError("ledger and cursor must be exact ledger values")
        document = decode_bounded_canonical_json(
            ledger.encode_cursor(cursor),
            name="data cursor",
            max_bytes=DATA_CURSOR_MAX_BYTES,
            max_depth=2,
            max_items=15,
        )
        return _data_cursor_from_document(document)


def _validate_data_cursor(value: DataCursorRecord) -> None:
    if type(value) is not DataCursorRecord:
        raise CheckpointSchemaError("data_cursor must be DataCursorRecord")
    if type(value.batch_size) is not int or value.batch_size != GLOBAL_BATCH_SIZE:
        raise CheckpointSchemaError("data_cursor.batch_size must be 96")
    _digest(value.config_sha256, name="data_cursor.config_sha256")
    if type(value.cursor) is not LedgerCursor:
        raise CheckpointSchemaError("data_cursor.cursor must be LedgerCursor")
    epoch = _plain_int(value.cursor.epoch, name="data_cursor.cursor.epoch")
    batch = _plain_int(value.cursor.batch, name="data_cursor.cursor.batch")
    _digest(value.dataset_sha256, name="data_cursor.dataset_sha256")
    if type(value.drop_last) is not bool or value.drop_last is not False:
        raise CheckpointSchemaError("data_cursor.drop_last must be false")
    _digest(value.ledger_sha256, name="data_cursor.ledger_sha256")
    if (
        type(value.permutation_algorithm) is not str
        or value.permutation_algorithm != PERMUTATION_ALGORITHM
    ):
        raise CheckpointSchemaError("data_cursor permutation algorithm is invalid")
    if (
        type(value.run_seed_hex) is not str
        or len(value.run_seed_hex) != 16
        or not set(value.run_seed_hex) <= _LOWER_HEX
    ):
        raise CheckpointSchemaError("data_cursor.run_seed_hex must be 16 lowercase hex digits")
    sample_count = _plain_int(
        value.sample_count,
        name="data_cursor.sample_count",
        minimum=GLOBAL_BATCH_SIZE,
    )
    if sample_count % GLOBAL_BATCH_SIZE != 0:
        raise CheckpointSchemaError("data_cursor.sample_count must contain complete batches")
    _digest(value.sample_ids_sha256, name="data_cursor.sample_ids_sha256")
    if type(value.slot_count) is not int or value.slot_count != LOGICAL_SLOT_COUNT:
        raise CheckpointSchemaError("data_cursor.slot_count must be 12")
    if type(value.slot_size) is not int or value.slot_size != SLOT_SIZE:
        raise CheckpointSchemaError("data_cursor.slot_size must be 8")
    if batch >= sample_count // GLOBAL_BATCH_SIZE:
        raise CheckpointSchemaError("data_cursor batch is outside its epoch")
    if epoch > MAX_SCHEMA_INTEGER // (sample_count // GLOBAL_BATCH_SIZE):
        raise CheckpointSchemaError("data_cursor global step exceeds signed 63-bit arithmetic")
    identity: dict[str, JSONValue] = {
        "batch_size": value.batch_size,
        "config_sha256": value.config_sha256,
        "dataset_sha256": value.dataset_sha256,
        "drop_last": value.drop_last,
        "permutation_algorithm": value.permutation_algorithm,
        "run_seed_hex": value.run_seed_hex,
        "sample_count": value.sample_count,
        "sample_ids_sha256": value.sample_ids_sha256,
        "schema": LEDGER_SCHEMA,
        "slot_count": value.slot_count,
        "slot_size": value.slot_size,
    }
    if not hmac.compare_digest(value.ledger_sha256, canonical_sha256(identity)):
        raise CheckpointSchemaError("data_cursor.ledger_sha256 does not bind the envelope")


_DATA_CURSOR_FIELDS: Final = frozenset(
    (
        "batch_size",
        "config_sha256",
        "cursor",
        "dataset_sha256",
        "drop_last",
        "ledger_sha256",
        "permutation_algorithm",
        "run_seed_hex",
        "sample_count",
        "sample_ids_sha256",
        "schema",
        "slot_count",
        "slot_size",
    )
)


def _data_cursor_document(value: DataCursorRecord) -> dict[str, JSONValue]:
    _validate_data_cursor(value)
    return {
        "batch_size": value.batch_size,
        "config_sha256": value.config_sha256,
        "cursor": {"batch": value.cursor.batch, "epoch": value.cursor.epoch},
        "dataset_sha256": value.dataset_sha256,
        "drop_last": value.drop_last,
        "ledger_sha256": value.ledger_sha256,
        "permutation_algorithm": value.permutation_algorithm,
        "run_seed_hex": value.run_seed_hex,
        "sample_count": value.sample_count,
        "sample_ids_sha256": value.sample_ids_sha256,
        "schema": CURSOR_SCHEMA,
        "slot_count": value.slot_count,
        "slot_size": value.slot_size,
    }


def encode_data_cursor(value: DataCursorRecord) -> bytes:
    """Encode one complete ledger cursor envelope with its exact v0.1 limits."""
    if type(value) is not DataCursorRecord:
        raise CheckpointSchemaError("value must be an exact DataCursorRecord")
    try:
        return encode_canonical_json(
            _data_cursor_document(value),
            max_bytes=DATA_CURSOR_MAX_BYTES,
            max_depth=2,
            max_items=15,
        )
    except (CanonicalJSONError, TypeError, ValueError) as error:
        if isinstance(error, CheckpointSchemaError):
            raise
        raise CheckpointSchemaError("data cursor cannot be encoded canonically") from error


def _data_cursor_from_document(value: object) -> DataCursorRecord:
    record = _closed_mapping(value, name="data_cursor", fields=_DATA_CURSOR_FIELDS)
    if type(record["schema"]) is not str or record["schema"] != CURSOR_SCHEMA:
        raise CheckpointSchemaError("data_cursor schema is invalid")
    cursor = _closed_mapping(
        record["cursor"],
        name="data_cursor.cursor",
        fields=frozenset(("batch", "epoch")),
    )
    return DataCursorRecord(
        batch_size=_plain_int(record["batch_size"], name="data_cursor.batch_size"),
        config_sha256=_digest(record["config_sha256"], name="data_cursor.config_sha256"),
        cursor=LedgerCursor(
            epoch=_plain_int(cursor["epoch"], name="data_cursor.cursor.epoch"),
            batch=_plain_int(cursor["batch"], name="data_cursor.cursor.batch"),
        ),
        dataset_sha256=_digest(record["dataset_sha256"], name="data_cursor.dataset_sha256"),
        drop_last=_plain_bool(record["drop_last"], name="data_cursor.drop_last"),
        ledger_sha256=_digest(record["ledger_sha256"], name="data_cursor.ledger_sha256"),
        permutation_algorithm=_exact_string(
            record["permutation_algorithm"],
            name="data_cursor.permutation_algorithm",
            max_bytes=64,
        ),
        run_seed_hex=_exact_string(
            record["run_seed_hex"], name="data_cursor.run_seed_hex", max_bytes=16
        ),
        sample_count=_plain_int(record["sample_count"], name="data_cursor.sample_count", minimum=1),
        sample_ids_sha256=_digest(
            record["sample_ids_sha256"], name="data_cursor.sample_ids_sha256"
        ),
        slot_count=_plain_int(record["slot_count"], name="data_cursor.slot_count"),
        slot_size=_plain_int(record["slot_size"], name="data_cursor.slot_size"),
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class ManifestChunk:
    """One closed manifest chunk entry with three typed object references."""

    ordinal: int
    chunk_id: str
    parameter_name: str
    parameter_shape: tuple[int, ...]
    dtype: str
    element_start: int
    element_end: int
    parameter_object_sha256: str
    first_moment_object_sha256: str
    second_moment_object_sha256: str

    def __post_init__(self) -> None:
        _validate_manifest_chunk(self)

    @classmethod
    def from_chunk_spec(
        cls,
        chunk: ChunkSpec,
        *,
        parameter_object_sha256: str,
        first_moment_object_sha256: str,
        second_moment_object_sha256: str,
    ) -> ManifestChunk:
        if type(chunk) is not ChunkSpec:
            raise CheckpointSchemaError("chunk must be an exact ChunkSpec")
        return cls(
            ordinal=chunk.ordinal,
            chunk_id=chunk.chunk_id,
            parameter_name=chunk.parameter_name,
            parameter_shape=chunk.parameter_shape,
            dtype=chunk.dtype,
            element_start=chunk.element_start,
            element_end=chunk.element_end,
            parameter_object_sha256=parameter_object_sha256,
            first_moment_object_sha256=first_moment_object_sha256,
            second_moment_object_sha256=second_moment_object_sha256,
        )


def _validate_manifest_chunk(value: ManifestChunk) -> None:
    if type(value) is not ManifestChunk:
        raise CheckpointSchemaError("manifest chunk must be ManifestChunk")
    _plain_int(value.ordinal, name="chunk.ordinal")
    _digest(value.chunk_id, name="chunk.chunk_id")
    _exact_string(value.parameter_name, name="chunk.parameter_name", max_bytes=256)
    shape = _shape(value.parameter_shape, name="chunk.parameter_shape")
    if type(value.dtype) is not str or value.dtype != F32LE_DTYPE:
        raise CheckpointSchemaError("chunk.dtype must be exactly 'f32le'")
    start = _plain_int(value.element_start, name="chunk.element_start")
    end = _plain_int(value.element_end, name="chunk.element_end")
    if start >= end or end > _shape_product(shape):
        raise CheckpointSchemaError("manifest chunk element range is invalid")
    if end - start > DEFAULT_CHUNK_ELEMENTS:
        raise CheckpointSchemaError("manifest chunk exceeds 4,096 elements")
    references = (
        _digest(value.parameter_object_sha256, name="parameter_object_sha256"),
        _digest(value.first_moment_object_sha256, name="first_moment_object_sha256"),
        _digest(value.second_moment_object_sha256, name="second_moment_object_sha256"),
    )
    if len(set(references)) != 3:
        raise CheckpointSchemaError("a manifest chunk requires three distinct object references")


_MANIFEST_CHUNK_FIELDS: Final = frozenset(
    (
        "ordinal",
        "chunk_id",
        "parameter_name",
        "parameter_shape",
        "dtype",
        "element_start",
        "element_end",
        "parameter_object_sha256",
        "first_moment_object_sha256",
        "second_moment_object_sha256",
    )
)


def _manifest_chunk_document(value: ManifestChunk) -> dict[str, JSONValue]:
    _validate_manifest_chunk(value)
    return {
        "ordinal": value.ordinal,
        "chunk_id": value.chunk_id,
        "parameter_name": value.parameter_name,
        "parameter_shape": list(value.parameter_shape),
        "dtype": value.dtype,
        "element_start": value.element_start,
        "element_end": value.element_end,
        "parameter_object_sha256": value.parameter_object_sha256,
        "first_moment_object_sha256": value.first_moment_object_sha256,
        "second_moment_object_sha256": value.second_moment_object_sha256,
    }


def _manifest_chunk_from_document(value: object) -> ManifestChunk:
    record = _closed_mapping(value, name="manifest chunk", fields=_MANIFEST_CHUNK_FIELDS)
    return ManifestChunk(
        ordinal=_plain_int(record["ordinal"], name="chunk.ordinal"),
        chunk_id=_digest(record["chunk_id"], name="chunk.chunk_id"),
        parameter_name=_exact_string(
            record["parameter_name"], name="chunk.parameter_name", max_bytes=256
        ),
        parameter_shape=_shape_from_json(record["parameter_shape"]),
        dtype=_exact_string(record["dtype"], name="chunk.dtype", max_bytes=16),
        element_start=_plain_int(record["element_start"], name="chunk.element_start"),
        element_end=_plain_int(record["element_end"], name="chunk.element_end"),
        parameter_object_sha256=_digest(
            record["parameter_object_sha256"], name="parameter_object_sha256"
        ),
        first_moment_object_sha256=_digest(
            record["first_moment_object_sha256"], name="first_moment_object_sha256"
        ),
        second_moment_object_sha256=_digest(
            record["second_moment_object_sha256"], name="second_moment_object_sha256"
        ),
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class ManifestRoots:
    """The four semantic state identities bound by a manifest."""

    model_state_sha256: str
    optimizer_state_sha256: str
    training_state_sha256: str
    logical_state_sha256: str

    def __post_init__(self) -> None:
        if type(self) is not ManifestRoots:
            raise CheckpointSchemaError("roots must be ManifestRoots")
        _digest(self.model_state_sha256, name="roots.model_state_sha256")
        _digest(self.optimizer_state_sha256, name="roots.optimizer_state_sha256")
        _digest(self.training_state_sha256, name="roots.training_state_sha256")
        _digest(self.logical_state_sha256, name="roots.logical_state_sha256")


@dataclass(frozen=True, slots=True, kw_only=True)
class ManifestTopology:
    """The persisted v0.1 owner topology."""

    world_size: int

    def __post_init__(self) -> None:
        if type(self) is not ManifestTopology:
            raise CheckpointSchemaError("topology must be ManifestTopology")
        _plain_int(
            self.world_size,
            name="topology.world_size",
            minimum=1,
            maximum=CHECKPOINT_MAX_WORLD_SIZE,
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class ManifestLineage:
    """The operation and source/target topology declared by a manifest."""

    operation: CheckpointOperation
    source_world_size: int | None
    target_world_size: int

    def __post_init__(self) -> None:
        if type(self) is not ManifestLineage:
            raise CheckpointSchemaError("lineage must be ManifestLineage")
        operation: object = self.operation
        if type(operation) is not str or operation not in _OPERATIONS:
            raise CheckpointSchemaError("lineage.operation is invalid")
        if self.source_world_size is not None:
            _plain_int(
                self.source_world_size,
                name="lineage.source_world_size",
                minimum=1,
                maximum=CHECKPOINT_MAX_WORLD_SIZE,
            )
        _plain_int(
            self.target_world_size,
            name="lineage.target_world_size",
            minimum=1,
            maximum=CHECKPOINT_MAX_WORLD_SIZE,
        )


def _validate_adamw(value: AdamWHyperparameters) -> None:
    if type(value) is not AdamWHyperparameters:
        raise CheckpointSchemaError("optimizer hyperparameters must be AdamWHyperparameters")
    fields = (
        value.learning_rate,
        value.beta1,
        value.beta2,
        value.epsilon,
        value.weight_decay,
    )
    if not all(type(item) is float for item in fields):
        raise CheckpointSchemaError("optimizer hyperparameters must contain exact floats")
    try:
        rebuilt = AdamWHyperparameters(
            learning_rate=value.learning_rate,
            beta1=value.beta1,
            beta2=value.beta2,
            epsilon=value.epsilon,
            weight_decay=value.weight_decay,
        )
    except (TypeError, ValueError) as error:
        raise CheckpointSchemaError("optimizer hyperparameters are invalid") from error
    if rebuilt != value:
        raise CheckpointSchemaError("optimizer hyperparameters are not canonical")


_HYPERPARAMETER_FIELDS: Final = frozenset(
    (
        "learning_rate_binary64",
        "beta1_binary64",
        "beta2_binary64",
        "epsilon_binary64",
        "weight_decay_binary64",
    )
)


def _adamw_from_document(value: object) -> AdamWHyperparameters:
    record = _closed_mapping(
        value,
        name="optimizer.hyperparameters",
        fields=_HYPERPARAMETER_FIELDS,
    )
    strings: dict[str, str] = {
        key: _exact_string(item, name=f"optimizer.hyperparameters.{key}", max_bytes=128)
        for key, item in record.items()
    }
    try:
        hyperparameters = AdamWHyperparameters(
            learning_rate=float.fromhex(strings["learning_rate_binary64"]),
            beta1=float.fromhex(strings["beta1_binary64"]),
            beta2=float.fromhex(strings["beta2_binary64"]),
            epsilon=float.fromhex(strings["epsilon_binary64"]),
            weight_decay=float.fromhex(strings["weight_decay_binary64"]),
        )
    except (OverflowError, TypeError, ValueError) as error:
        raise CheckpointSchemaError(
            "optimizer hyperparameters are not valid float.hex values"
        ) from error
    if hyperparameters.canonical_digest_input() != strings:
        raise CheckpointSchemaError("optimizer hyperparameter encodings are not canonical")
    return hyperparameters


@dataclass(frozen=True, slots=True, kw_only=True)
class CheckpointManifest:
    """A locally validated topology-bound manifest record."""

    run_id: str
    generation: int
    parent_manifest_sha256: str | None
    config_sha256: str
    dataset_sha256: str
    model_schema_sha256: str
    chunk_schema_version: int
    chunk_elements: int
    global_step: int
    data_cursor: DataCursorRecord
    optimizer: AdamWHyperparameters
    roots: ManifestRoots
    runtime_state: RuntimePolicy
    topology: ManifestTopology
    lineage: ManifestLineage
    chunks: tuple[ManifestChunk, ...]

    def __post_init__(self) -> None:
        _validate_manifest(self)

    @property
    def sha256(self) -> str:
        return manifest_sha256(self)


def _training_root(model_root: str, optimizer_root: str, model_schema_sha256: str) -> str:
    digest = hashlib.sha256(b"shardlift-training-state-v1\x00")
    digest.update(bytes.fromhex(model_schema_sha256))
    digest.update(bytes.fromhex(model_root))
    digest.update(bytes.fromhex(optimizer_root))
    return digest.hexdigest()


def _cursor_global_step(value: DataCursorRecord) -> int:
    batches = value.sample_count // value.batch_size
    epoch = value.cursor.epoch
    if epoch > MAX_SCHEMA_INTEGER // batches:
        raise CheckpointSchemaError("cursor global step exceeds signed 63-bit arithmetic")
    step = epoch * batches + value.cursor.batch
    if step > MAX_SCHEMA_INTEGER:
        raise CheckpointSchemaError("cursor global step exceeds signed 63-bit arithmetic")
    return step


def _state_root_registry(model_spec: ModelSpec) -> StateRootRegistry:
    if type(model_spec) is not ModelSpec or model_spec != ModelSpec():
        raise CheckpointSchemaError("model_spec must be the exact frozen v0.1 ModelSpec")
    try:
        return StateRootRegistry(model_spec=model_spec, chunk_elements=DEFAULT_CHUNK_ELEMENTS)
    except ValueError as error:
        raise CheckpointSchemaError("could not rebuild the frozen chunk registry") from error


def _validate_manifest(
    value: CheckpointManifest,
    *,
    model_spec: ModelSpec | None = None,
) -> StateRootRegistry:
    if type(value) is not CheckpointManifest:
        raise CheckpointSchemaError("manifest must be CheckpointManifest")
    spec = ModelSpec() if model_spec is None else model_spec
    registry = _state_root_registry(spec)
    _digest(value.run_id, name="run_id")
    generation = _plain_int(value.generation, name="generation")
    parent = _optional_digest(
        value.parent_manifest_sha256,
        name="parent_manifest_sha256",
    )
    _digest(value.config_sha256, name="config_sha256")
    _digest(value.dataset_sha256, name="dataset_sha256")
    if (
        _digest(value.model_schema_sha256, name="model_schema_sha256")
        != registry.model_schema_sha256
    ):
        raise CheckpointSchemaError("manifest model schema does not match the frozen ModelSpec")
    if type(value.chunk_schema_version) is not int or value.chunk_schema_version != 1:
        raise CheckpointSchemaError("chunk_schema_version must be exactly one")
    if type(value.chunk_elements) is not int or value.chunk_elements != DEFAULT_CHUNK_ELEMENTS:
        raise CheckpointSchemaError("chunk_elements must be exactly 4,096")
    global_step = _plain_int(value.global_step, name="global_step")
    if type(value.data_cursor) is not DataCursorRecord:
        raise CheckpointSchemaError("data_cursor must be DataCursorRecord")
    _validate_data_cursor(value.data_cursor)
    if value.data_cursor.config_sha256 != value.config_sha256:
        raise CheckpointSchemaError("data_cursor config digest does not match the manifest")
    if value.data_cursor.dataset_sha256 != value.dataset_sha256:
        raise CheckpointSchemaError("data_cursor dataset digest does not match the manifest")
    if _cursor_global_step(value.data_cursor) != global_step:
        raise CheckpointSchemaError("global_step does not equal the embedded ledger cursor")
    _validate_adamw(value.optimizer)
    if type(value.roots) is not ManifestRoots:
        raise CheckpointSchemaError("roots must be ManifestRoots")
    value.roots.__post_init__()
    if (
        type(value.runtime_state) is not RuntimePolicy
        or value.runtime_state != FROZEN_RUNTIME_POLICY
    ):
        raise CheckpointSchemaError("runtime_state must equal the frozen runtime policy")
    if type(value.topology) is not ManifestTopology:
        raise CheckpointSchemaError("topology must be ManifestTopology")
    value.topology.__post_init__()
    if type(value.lineage) is not ManifestLineage:
        raise CheckpointSchemaError("lineage must be ManifestLineage")
    value.lineage.__post_init__()
    if value.lineage.target_world_size != value.topology.world_size:
        raise CheckpointSchemaError("lineage target must equal topology.world_size")
    if generation == 0:
        if (
            value.lineage.operation != "snapshot"
            or parent is not None
            or value.lineage.source_world_size is not None
        ):
            raise CheckpointSchemaError("generation zero must be the unique parentless snapshot")
    else:
        if (
            value.lineage.operation == "snapshot"
            or parent is None
            or value.lineage.source_world_size is None
        ):
            raise CheckpointSchemaError("non-genesis manifests require lineage parents")
        if value.lineage.operation == "training_checkpoint" and (
            value.lineage.source_world_size != value.lineage.target_world_size
        ):
            raise CheckpointSchemaError("training_checkpoint cannot change topology")
        if value.lineage.operation == "offline_reshard" and (
            value.lineage.source_world_size == value.lineage.target_world_size
        ):
            raise CheckpointSchemaError("offline_reshard must change topology")
    if type(value.chunks) is not tuple or len(value.chunks) > MAX_CHUNK_COUNT:
        raise CheckpointSchemaError("chunks must be a bounded immutable tuple")
    if len(value.chunks) != len(registry.chunks):
        raise CheckpointSchemaError("manifest chunks do not cover the frozen registry")
    references: list[str] = []
    for manifest_chunk, expected in zip(value.chunks, registry.chunks, strict=True):
        if type(manifest_chunk) is not ManifestChunk:
            raise CheckpointSchemaError("chunks must contain exact ManifestChunk values")
        _validate_manifest_chunk(manifest_chunk)
        metadata = (
            manifest_chunk.ordinal,
            manifest_chunk.chunk_id,
            manifest_chunk.parameter_name,
            manifest_chunk.parameter_shape,
            manifest_chunk.dtype,
            manifest_chunk.element_start,
            manifest_chunk.element_end,
        )
        expected_metadata = (
            expected.ordinal,
            expected.chunk_id,
            expected.parameter_name,
            expected.parameter_shape,
            expected.dtype,
            expected.element_start,
            expected.element_end,
        )
        if metadata != expected_metadata:
            raise CheckpointSchemaError("manifest chunk differs from the frozen registry")
        references.extend(
            (
                manifest_chunk.parameter_object_sha256,
                manifest_chunk.first_moment_object_sha256,
                manifest_chunk.second_moment_object_sha256,
            )
        )
    if len(references) > 196_608 or len(set(references)) != len(references):
        raise CheckpointSchemaError("manifest object references must be globally distinct")
    expected_training = _training_root(
        value.roots.model_state_sha256,
        value.roots.optimizer_state_sha256,
        value.model_schema_sha256,
    )
    if not hmac.compare_digest(value.roots.training_state_sha256, expected_training):
        raise CheckpointSchemaError("training root does not bind model and optimizer roots")
    expected_logical = logical_run_state_root(
        run_id=value.run_id,
        config_sha256=value.config_sha256,
        dataset_sha256=value.dataset_sha256,
        model_schema_sha256=value.model_schema_sha256,
        global_step=value.global_step,
        next_cursor_sha256=step_cursor_sha256(
            epoch=value.data_cursor.cursor.epoch,
            batch=value.data_cursor.cursor.batch,
        ),
        model_root=value.roots.model_state_sha256,
        optimizer_root=value.roots.optimizer_state_sha256,
    )
    if not hmac.compare_digest(value.roots.logical_state_sha256, expected_logical):
        raise CheckpointSchemaError("logical root does not bind the manifest semantic state")
    return registry


_MANIFEST_FIELDS: Final = frozenset(
    (
        "schema",
        "run_id",
        "generation",
        "parent_manifest_sha256",
        "config_sha256",
        "dataset_sha256",
        "model_schema_sha256",
        "chunk_schema_version",
        "chunk_elements",
        "global_step",
        "data_cursor",
        "optimizer",
        "roots",
        "runtime_state",
        "topology",
        "lineage",
        "chunks",
    )
)


def _manifest_document(value: CheckpointManifest) -> dict[str, JSONValue]:
    _validate_manifest(value)
    return {
        "schema": MANIFEST_SCHEMA,
        "run_id": value.run_id,
        "generation": value.generation,
        "parent_manifest_sha256": value.parent_manifest_sha256,
        "config_sha256": value.config_sha256,
        "dataset_sha256": value.dataset_sha256,
        "model_schema_sha256": value.model_schema_sha256,
        "chunk_schema_version": value.chunk_schema_version,
        "chunk_elements": value.chunk_elements,
        "global_step": value.global_step,
        "data_cursor": _data_cursor_document(value.data_cursor),
        "optimizer": {
            "algorithm": "adamw",
            "hyperparameters": value.optimizer.canonical_digest_input(),
        },
        "roots": {
            "model_state_sha256": value.roots.model_state_sha256,
            "optimizer_state_sha256": value.roots.optimizer_state_sha256,
            "training_state_sha256": value.roots.training_state_sha256,
            "logical_state_sha256": value.roots.logical_state_sha256,
        },
        "runtime_state": value.runtime_state.canonical_record(),
        "topology": {
            "world_size": value.topology.world_size,
            "ownership": OWNERSHIP_ALGORITHM,
        },
        "lineage": {
            "operation": value.lineage.operation,
            "source_world_size": value.lineage.source_world_size,
            "target_world_size": value.lineage.target_world_size,
        },
        "chunks": [_manifest_chunk_document(chunk) for chunk in value.chunks],
    }


def _manifest_from_document(
    value: object,
    *,
    model_spec: ModelSpec,
) -> CheckpointManifest:
    record = _closed_mapping(value, name="manifest", fields=_MANIFEST_FIELDS)
    if type(record["schema"]) is not str or record["schema"] != MANIFEST_SCHEMA:
        raise CheckpointSchemaError("manifest schema is invalid")

    optimizer = _closed_mapping(
        record["optimizer"],
        name="optimizer",
        fields=frozenset(("algorithm", "hyperparameters")),
    )
    if type(optimizer["algorithm"]) is not str or optimizer["algorithm"] != "adamw":
        raise CheckpointSchemaError("optimizer.algorithm must be exactly 'adamw'")
    hyperparameters = _adamw_from_document(optimizer["hyperparameters"])

    roots = _closed_mapping(
        record["roots"],
        name="roots",
        fields=frozenset(
            (
                "model_state_sha256",
                "optimizer_state_sha256",
                "training_state_sha256",
                "logical_state_sha256",
            )
        ),
    )
    root_record = ManifestRoots(
        model_state_sha256=_digest(roots["model_state_sha256"], name="roots.model_state_sha256"),
        optimizer_state_sha256=_digest(
            roots["optimizer_state_sha256"], name="roots.optimizer_state_sha256"
        ),
        training_state_sha256=_digest(
            roots["training_state_sha256"], name="roots.training_state_sha256"
        ),
        logical_state_sha256=_digest(
            roots["logical_state_sha256"], name="roots.logical_state_sha256"
        ),
    )

    runtime = _closed_mapping(
        record["runtime_state"],
        name="runtime_state",
        fields=frozenset(FROZEN_RUNTIME_POLICY.canonical_record()),
    )
    expected_runtime = FROZEN_RUNTIME_POLICY.canonical_record()
    if any(
        type(runtime[key]) is not type(expected) or runtime[key] != expected
        for key, expected in expected_runtime.items()
    ):
        raise CheckpointSchemaError("runtime_state differs from the frozen v0.1 policy")

    topology = _closed_mapping(
        record["topology"],
        name="topology",
        fields=frozenset(("world_size", "ownership")),
    )
    if type(topology["ownership"]) is not str or topology["ownership"] != OWNERSHIP_ALGORITHM:
        raise CheckpointSchemaError("topology.ownership is invalid")
    topology_record = ManifestTopology(
        world_size=_plain_int(
            topology["world_size"],
            name="topology.world_size",
            minimum=1,
            maximum=CHECKPOINT_MAX_WORLD_SIZE,
        )
    )

    lineage = _closed_mapping(
        record["lineage"],
        name="lineage",
        fields=frozenset(("operation", "source_world_size", "target_world_size")),
    )
    operation = lineage["operation"]
    if type(operation) is not str or operation not in _OPERATIONS:
        raise CheckpointSchemaError("lineage.operation is invalid")
    source_raw = lineage["source_world_size"]
    source_world_size = (
        None
        if source_raw is None
        else _plain_int(
            source_raw,
            name="lineage.source_world_size",
            minimum=1,
            maximum=CHECKPOINT_MAX_WORLD_SIZE,
        )
    )
    lineage_record = ManifestLineage(
        operation=cast(CheckpointOperation, operation),
        source_world_size=source_world_size,
        target_world_size=_plain_int(
            lineage["target_world_size"],
            name="lineage.target_world_size",
            minimum=1,
            maximum=CHECKPOINT_MAX_WORLD_SIZE,
        ),
    )

    raw_chunks = _list(record["chunks"], name="chunks")
    if len(raw_chunks) > MAX_CHUNK_COUNT:
        raise CheckpointSchemaError("manifest exceeds the 65,536 chunk limit")
    chunks = tuple(_manifest_chunk_from_document(chunk) for chunk in raw_chunks)
    manifest = CheckpointManifest(
        run_id=_digest(record["run_id"], name="run_id"),
        generation=_plain_int(record["generation"], name="generation"),
        parent_manifest_sha256=_optional_digest(
            record["parent_manifest_sha256"], name="parent_manifest_sha256"
        ),
        config_sha256=_digest(record["config_sha256"], name="config_sha256"),
        dataset_sha256=_digest(record["dataset_sha256"], name="dataset_sha256"),
        model_schema_sha256=_digest(record["model_schema_sha256"], name="model_schema_sha256"),
        chunk_schema_version=_plain_int(
            record["chunk_schema_version"], name="chunk_schema_version"
        ),
        chunk_elements=_plain_int(record["chunk_elements"], name="chunk_elements"),
        global_step=_plain_int(record["global_step"], name="global_step"),
        data_cursor=_data_cursor_from_document(record["data_cursor"]),
        optimizer=hyperparameters,
        roots=root_record,
        runtime_state=FROZEN_RUNTIME_POLICY,
        topology=topology_record,
        lineage=lineage_record,
        chunks=chunks,
    )
    _validate_manifest(manifest, model_spec=model_spec)
    return manifest


def encode_manifest(value: CheckpointManifest) -> bytes:
    """Encode one strict manifest as canonical JSON without a newline."""
    if type(value) is not CheckpointManifest:
        raise CheckpointSchemaError("value must be an exact CheckpointManifest")
    try:
        encoded = encode_canonical_json(
            _manifest_document(value),
            max_bytes=MANIFEST_MAX_BYTES,
            max_depth=MANIFEST_MAX_DEPTH,
            max_items=MANIFEST_MAX_ITEMS,
        )
    except (CanonicalJSONError, TypeError, ValueError) as error:
        if isinstance(error, CheckpointSchemaError):
            raise
        raise CheckpointSchemaError("manifest cannot be encoded canonically") from error
    if len(encoded) > MANIFEST_MAX_BYTES:
        raise CheckpointSchemaError("manifest exceeds its canonical byte budget")
    return encoded


def decode_manifest(
    data: bytes,
    *,
    model_spec: ModelSpec | None = None,
    expected_sha256: str | None = None,
) -> CheckpointManifest:
    """Decode and locally validate one complete in-memory manifest."""
    encoded = _validate_wire_bytes(data, name="manifest", max_bytes=MANIFEST_MAX_BYTES)
    _validate_expected_sha256(encoded, expected_sha256, name="manifest")
    spec = ModelSpec() if model_spec is None else model_spec
    _state_root_registry(spec)
    document = decode_bounded_canonical_json(
        encoded,
        name="manifest",
        max_bytes=MANIFEST_MAX_BYTES,
        max_depth=MANIFEST_MAX_DEPTH,
        max_items=MANIFEST_MAX_ITEMS,
    )
    manifest = _manifest_from_document(document, model_spec=spec)
    return manifest


def manifest_sha256(value: CheckpointManifest | bytes) -> str:
    """Return the digest of exact canonical manifest bytes."""
    if type(value) is CheckpointManifest:
        encoded = encode_manifest(value)
    elif type(value) is bytes:
        encoded = value
        decode_manifest(encoded)
    else:
        raise CheckpointSchemaError("manifest digest input is invalid")
    return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True, slots=True, kw_only=True)
class CheckpointCommit:
    """One immutable, locally validated checkpoint commit record."""

    run_id: str
    generation: int
    parent_commit_sha256: str | None
    parent_manifest_sha256: str | None
    manifest_sha256: str
    state_root_sha256: str

    def __post_init__(self) -> None:
        _validate_commit(self)

    @property
    def sha256(self) -> str:
        return commit_sha256(self)


def _validate_commit(value: CheckpointCommit) -> None:
    if type(value) is not CheckpointCommit:
        raise CheckpointSchemaError("commit must be CheckpointCommit")
    _digest(value.run_id, name="run_id")
    generation = _plain_int(value.generation, name="generation")
    parent_commit = _optional_digest(value.parent_commit_sha256, name="parent_commit_sha256")
    parent_manifest = _optional_digest(
        value.parent_manifest_sha256,
        name="parent_manifest_sha256",
    )
    _digest(value.manifest_sha256, name="manifest_sha256")
    _digest(value.state_root_sha256, name="state_root_sha256")
    if generation == 0:
        if parent_commit is not None or parent_manifest is not None:
            raise CheckpointSchemaError("genesis commit parents must both be null")
    elif parent_commit is None or parent_manifest is None:
        raise CheckpointSchemaError("non-genesis commit parents must both be present")


_COMMIT_FIELDS: Final = frozenset(
    (
        "schema",
        "run_id",
        "generation",
        "parent_commit_sha256",
        "parent_manifest_sha256",
        "manifest_sha256",
        "state_root_sha256",
    )
)


def _commit_document(value: CheckpointCommit) -> dict[str, JSONValue]:
    _validate_commit(value)
    return {
        "schema": COMMIT_SCHEMA,
        "run_id": value.run_id,
        "generation": value.generation,
        "parent_commit_sha256": value.parent_commit_sha256,
        "parent_manifest_sha256": value.parent_manifest_sha256,
        "manifest_sha256": value.manifest_sha256,
        "state_root_sha256": value.state_root_sha256,
    }


def _commit_from_document(value: object) -> CheckpointCommit:
    record = _closed_mapping(value, name="commit", fields=_COMMIT_FIELDS)
    if type(record["schema"]) is not str or record["schema"] != COMMIT_SCHEMA:
        raise CheckpointSchemaError("commit schema is invalid")
    return CheckpointCommit(
        run_id=_digest(record["run_id"], name="run_id"),
        generation=_plain_int(record["generation"], name="generation"),
        parent_commit_sha256=_optional_digest(
            record["parent_commit_sha256"], name="parent_commit_sha256"
        ),
        parent_manifest_sha256=_optional_digest(
            record["parent_manifest_sha256"], name="parent_manifest_sha256"
        ),
        manifest_sha256=_digest(record["manifest_sha256"], name="manifest_sha256"),
        state_root_sha256=_digest(record["state_root_sha256"], name="state_root_sha256"),
    )


def encode_commit(value: CheckpointCommit) -> bytes:
    """Encode one closed commit record as at most 4,096 canonical bytes."""
    if type(value) is not CheckpointCommit:
        raise CheckpointSchemaError("value must be an exact CheckpointCommit")
    try:
        return encode_canonical_json(
            _commit_document(value),
            max_bytes=COMMIT_MAX_BYTES,
            max_depth=1,
            max_items=7,
        )
    except (CanonicalJSONError, TypeError, ValueError) as error:
        if isinstance(error, CheckpointSchemaError):
            raise
        raise CheckpointSchemaError("commit cannot be encoded canonically") from error


def decode_commit(
    data: bytes,
    *,
    expected_sha256: str | None = None,
) -> CheckpointCommit:
    """Decode one strict commit record."""
    encoded = _validate_wire_bytes(data, name="commit", max_bytes=COMMIT_MAX_BYTES)
    _validate_expected_sha256(encoded, expected_sha256, name="commit")
    document = decode_bounded_canonical_json(
        encoded,
        name="commit",
        max_bytes=COMMIT_MAX_BYTES,
        max_depth=1,
        max_items=7,
    )
    commit = _commit_from_document(document)
    return commit


def commit_sha256(value: CheckpointCommit | bytes) -> str:
    """Return the digest of exact canonical commit bytes."""
    if type(value) is CheckpointCommit:
        encoded = encode_commit(value)
    elif type(value) is bytes:
        encoded = value
        decode_commit(encoded)
    else:
        raise CheckpointSchemaError("commit digest input is invalid")
    return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True, slots=True, kw_only=True)
class LatestPointer:
    """A rebuildable non-authoritative ``refs/LATEST`` hint."""

    run_id: str
    generation: int
    commit_sha256: str
    manifest_sha256: str

    def __post_init__(self) -> None:
        if type(self) is not LatestPointer:
            raise CheckpointSchemaError("LATEST must be LatestPointer")
        _digest(self.run_id, name="run_id")
        _plain_int(self.generation, name="generation")
        _digest(self.commit_sha256, name="commit_sha256")
        _digest(self.manifest_sha256, name="manifest_sha256")


_LATEST_FIELDS: Final = frozenset(
    ("schema", "run_id", "generation", "commit_sha256", "manifest_sha256")
)


def _latest_document(value: LatestPointer) -> dict[str, JSONValue]:
    value.__post_init__()
    return {
        "schema": LATEST_SCHEMA,
        "run_id": value.run_id,
        "generation": value.generation,
        "commit_sha256": value.commit_sha256,
        "manifest_sha256": value.manifest_sha256,
    }


def encode_latest(value: LatestPointer) -> bytes:
    """Encode one strict LATEST hint as canonical JSON."""
    if type(value) is not LatestPointer:
        raise CheckpointSchemaError("value must be an exact LatestPointer")
    try:
        return encode_canonical_json(
            _latest_document(value),
            max_bytes=LATEST_MAX_BYTES,
            max_depth=1,
            max_items=5,
        )
    except (CanonicalJSONError, TypeError, ValueError) as error:
        if isinstance(error, CheckpointSchemaError):
            raise
        raise CheckpointSchemaError("LATEST cannot be encoded canonically") from error


def decode_latest(data: bytes) -> LatestPointer:
    """Decode one strict LATEST hint without granting it authority."""
    document = decode_bounded_canonical_json(
        data,
        name="LATEST",
        max_bytes=LATEST_MAX_BYTES,
        max_depth=1,
        max_items=5,
    )
    record = _closed_mapping(document, name="LATEST", fields=_LATEST_FIELDS)
    if type(record["schema"]) is not str or record["schema"] != LATEST_SCHEMA:
        raise CheckpointSchemaError("LATEST schema is invalid")
    return LatestPointer(
        run_id=_digest(record["run_id"], name="run_id"),
        generation=_plain_int(record["generation"], name="generation"),
        commit_sha256=_digest(record["commit_sha256"], name="commit_sha256"),
        manifest_sha256=_digest(record["manifest_sha256"], name="manifest_sha256"),
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class ManifestObjectState:
    """Raw object state locally matched to one manifest record."""

    model_chunks: tuple[ChunkPayload, ...]
    optimizer_states: tuple[TensorAdamWChunkState, ...]

    def __post_init__(self) -> None:
        if type(self.model_chunks) is not tuple or not all(
            type(chunk) is ChunkPayload for chunk in self.model_chunks
        ):
            raise CheckpointSchemaError("model chunks must be exact ChunkPayload values")
        if type(self.optimizer_states) is not tuple or not all(
            type(state) is TensorAdamWChunkState for state in self.optimizer_states
        ):
            raise CheckpointSchemaError(
                "optimizer states must be exact TensorAdamWChunkState values"
            )


def _validate_object_header_binding(
    header: TensorObjectHeader,
    *,
    manifest: CheckpointManifest,
    chunk: ManifestChunk,
    object_kind: ObjectKind,
) -> None:
    expected = (
        object_kind,
        manifest.run_id,
        manifest.generation,
        manifest.global_step,
        manifest.config_sha256,
        manifest.dataset_sha256,
        manifest.model_schema_sha256,
        chunk.ordinal,
        chunk.chunk_id,
        chunk.parameter_name,
        chunk.parameter_shape,
        chunk.dtype,
        chunk.element_start,
        chunk.element_end,
        (chunk.element_end - chunk.element_start) * 4,
    )
    actual = (
        header.object_kind,
        header.run_id,
        header.generation,
        header.global_step,
        header.config_sha256,
        header.dataset_sha256,
        header.model_schema_sha256,
        header.ordinal,
        header.chunk_id,
        header.parameter_name,
        header.parameter_shape,
        header.dtype,
        header.element_start,
        header.element_end,
        header.payload_length,
    )
    if actual != expected:
        raise CheckpointSchemaError("object header does not match its manifest chunk")


def validate_manifest_objects(
    manifest: CheckpointManifest,
    objects: Sequence[TensorObject],
    *,
    model_spec: ModelSpec | None = None,
) -> ManifestObjectState:
    """Validate deterministic object order, references, bytes, steps, and roots."""
    spec = ModelSpec() if model_spec is None else model_spec
    registry = _validate_manifest(manifest, model_spec=spec)
    raw_objects = _snapshot(objects, name="objects")
    if len(raw_objects) != len(manifest.chunks) * 3 or not all(
        type(item) is TensorObject for item in raw_objects
    ):
        raise CheckpointSchemaError("objects must contain exactly three TensorObjects per chunk")
    typed_objects = cast(tuple[TensorObject, ...], raw_objects)
    model_chunks: list[ChunkPayload] = []
    states: list[TensorAdamWChunkState] = []
    kinds: tuple[ObjectKind, ObjectKind, ObjectKind] = (
        "parameter",
        "first_moment",
        "second_moment",
    )
    for index, chunk in enumerate(manifest.chunks):
        triple = typed_objects[index * 3 : index * 3 + 3]
        references = (
            chunk.parameter_object_sha256,
            chunk.first_moment_object_sha256,
            chunk.second_moment_object_sha256,
        )
        for obj, kind, reference in zip(triple, kinds, references, strict=True):
            _validate_tensor_object(obj)
            _validate_object_header_binding(
                obj.header,
                manifest=manifest,
                chunk=chunk,
                object_kind=kind,
            )
            if not hmac.compare_digest(object_sha256(obj), reference):
                raise CheckpointSchemaError("object digest does not match its manifest reference")
        parameter, first_moment, second_moment = triple
        model_chunks.append(ChunkPayload(chunk.chunk_id, parameter.payload))
        states.append(
            TensorAdamWChunkState(
                chunk.chunk_id,
                parameter.payload,
                first_moment.payload,
                second_moment.payload,
                manifest.global_step,
            )
        )
    frozen_chunks = tuple(model_chunks)
    frozen_states = tuple(states)
    try:
        model_root = model_state_root_from_chunks(frozen_chunks, registry)
        optimizer_root = optimizer_state_root(frozen_states, registry, manifest.optimizer)
        training_root = training_state_root_from_payloads(
            frozen_chunks,
            frozen_states,
            registry,
            manifest.optimizer,
        )
    except ValueError as error:
        raise CheckpointSchemaError("object payloads do not form valid logical state") from error
    expected_roots = (
        manifest.roots.model_state_sha256,
        manifest.roots.optimizer_state_sha256,
        manifest.roots.training_state_sha256,
    )
    if (model_root, optimizer_root, training_root) != expected_roots:
        raise CheckpointSchemaError("object payload roots do not match the manifest")
    return ManifestObjectState(
        model_chunks=frozen_chunks,
        optimizer_states=frozen_states,
    )


def _cursor_invariants(value: DataCursorRecord) -> tuple[object, ...]:
    return (
        value.batch_size,
        value.config_sha256,
        value.dataset_sha256,
        value.drop_last,
        value.ledger_sha256,
        value.permutation_algorithm,
        value.run_seed_hex,
        value.sample_count,
        value.sample_ids_sha256,
        value.slot_count,
        value.slot_size,
    )


def validate_manifest_transition_metadata(
    child: CheckpointManifest,
    parent: CheckpointManifest,
) -> None:
    """Validate lineage metadata decidable from two locally validated manifests."""
    _validate_manifest(child)
    _validate_manifest(parent)
    if parent.generation == MAX_SCHEMA_INTEGER or child.generation != parent.generation + 1:
        raise CheckpointSchemaError("child manifest generation must be parent generation plus one")
    if child.parent_manifest_sha256 != manifest_sha256(parent):
        raise CheckpointSchemaError("child manifest does not bind the parent manifest")
    invariants = (
        "run_id",
        "config_sha256",
        "dataset_sha256",
        "model_schema_sha256",
        "chunk_schema_version",
        "chunk_elements",
        "optimizer",
        "runtime_state",
    )
    if any(getattr(child, field) != getattr(parent, field) for field in invariants):
        raise CheckpointSchemaError("checkpoint-chain invariants changed across manifests")
    if _cursor_invariants(child.data_cursor) != _cursor_invariants(parent.data_cursor):
        raise CheckpointSchemaError("data-ledger identity changed across manifests")
    child_references = {
        reference
        for chunk in child.chunks
        for reference in (
            chunk.parameter_object_sha256,
            chunk.first_moment_object_sha256,
            chunk.second_moment_object_sha256,
        )
    }
    parent_references = {
        reference
        for chunk in parent.chunks
        for reference in (
            chunk.parameter_object_sha256,
            chunk.first_moment_object_sha256,
            chunk.second_moment_object_sha256,
        )
    }
    if not child_references.isdisjoint(parent_references):
        raise CheckpointSchemaError("new generation must rewrite every generation-bound object")
    if child.lineage.source_world_size != parent.topology.world_size:
        raise CheckpointSchemaError("lineage source topology does not match the parent")
    child_cursor = (child.data_cursor.cursor.epoch, child.data_cursor.cursor.batch)
    parent_cursor = (parent.data_cursor.cursor.epoch, parent.data_cursor.cursor.batch)
    if child.lineage.operation == "training_checkpoint":
        if child.topology != parent.topology:
            raise CheckpointSchemaError("training_checkpoint changed topology")
        if child.global_step <= parent.global_step or child_cursor <= parent_cursor:
            raise CheckpointSchemaError("training_checkpoint must strictly advance step and cursor")
    elif child.lineage.operation == "offline_reshard":
        if child.topology == parent.topology:
            raise CheckpointSchemaError("offline_reshard must change topology")
        if child.global_step != parent.global_step or child_cursor != parent_cursor:
            raise CheckpointSchemaError("offline_reshard must preserve step and cursor")
        if child.roots != parent.roots:
            raise CheckpointSchemaError("offline_reshard must preserve all semantic roots")
    else:
        raise CheckpointSchemaError("only genesis may use the snapshot operation")


def validate_commit_manifest_link(
    commit: CheckpointCommit,
    manifest: CheckpointManifest,
    *,
    parent_commit: CheckpointCommit | None = None,
    parent_manifest: CheckpointManifest | None = None,
) -> None:
    """Validate local commit/manifest links and optional parent metadata."""
    _validate_commit(commit)
    _validate_manifest(manifest)
    if (
        commit.run_id != manifest.run_id
        or commit.generation != manifest.generation
        or commit.manifest_sha256 != manifest_sha256(manifest)
        or commit.parent_manifest_sha256 != manifest.parent_manifest_sha256
        or commit.state_root_sha256 != manifest.roots.logical_state_sha256
    ):
        raise CheckpointSchemaError("commit does not bind the referenced manifest")
    if (parent_commit is None) != (parent_manifest is None):
        raise CheckpointSchemaError("parent commit and manifest evidence must be supplied together")
    if parent_commit is None or parent_manifest is None:
        return
    _validate_commit(parent_commit)
    validate_commit_manifest_link(parent_commit, parent_manifest)
    validate_manifest_transition_metadata(manifest, parent_manifest)
    if commit.parent_commit_sha256 != commit_sha256(
        parent_commit
    ) or parent_commit.manifest_sha256 != manifest_sha256(parent_manifest):
        raise CheckpointSchemaError("commit parent links do not match supplied parent records")


def validate_latest_link(
    latest: LatestPointer,
    commit: CheckpointCommit,
    manifest: CheckpointManifest,
) -> None:
    """Validate a LATEST hint against supplied local commit and manifest records."""
    if type(latest) is not LatestPointer:
        raise CheckpointSchemaError("latest must be LatestPointer")
    LatestPointer.__post_init__(latest)
    validate_commit_manifest_link(commit, manifest)
    if (
        latest.run_id != commit.run_id
        or latest.generation != commit.generation
        or latest.commit_sha256 != commit_sha256(commit)
        or latest.manifest_sha256 != commit.manifest_sha256
    ):
        raise CheckpointSchemaError("LATEST does not identify the supplied commit and manifest")


__all__ = [
    "CHECKPOINT_MAX_WORLD_SIZE",
    "COMMIT_MAX_BYTES",
    "COMMIT_SCHEMA",
    "CURSOR_SCHEMA",
    "DATA_CURSOR_MAX_BYTES",
    "LATEST_MAX_BYTES",
    "LATEST_SCHEMA",
    "MANIFEST_MAX_BYTES",
    "MANIFEST_MAX_DEPTH",
    "MANIFEST_MAX_ITEMS",
    "MANIFEST_SCHEMA",
    "MAX_SCHEMA_INTEGER",
    "OBJECT_FLAGS",
    "OBJECT_HEADER_MAX_BYTES",
    "OBJECT_MAGIC",
    "OBJECT_PAYLOAD_MAX_BYTES",
    "OBJECT_SCHEMA",
    "OBJECT_VERSION",
    "CheckpointCommit",
    "CheckpointManifest",
    "CheckpointOperation",
    "CheckpointSchemaError",
    "CommitLocator",
    "DataCursorRecord",
    "LatestPointer",
    "ManifestChunk",
    "ManifestLineage",
    "ManifestLocator",
    "ManifestObjectState",
    "ManifestRoots",
    "ManifestTopology",
    "ObjectFrameLayout",
    "ObjectKind",
    "ObjectLocator",
    "TensorObject",
    "TensorObjectHeader",
    "commit_sha256",
    "decode_bounded_canonical_json",
    "decode_commit",
    "decode_latest",
    "decode_manifest",
    "decode_object_frame",
    "decode_object_prefix",
    "encode_commit",
    "encode_data_cursor",
    "encode_latest",
    "encode_manifest",
    "encode_object_frame",
    "manifest_sha256",
    "object_sha256",
    "validate_commit_manifest_link",
    "validate_latest_link",
    "validate_manifest_objects",
    "validate_manifest_transition_metadata",
]
