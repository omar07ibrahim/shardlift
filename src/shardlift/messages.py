"""Closed semantic payloads carried inside validated protocol frames."""

from __future__ import annotations

import hashlib
import hmac
import re
import struct
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import StrEnum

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
    LedgerValidationError,
)
from shardlift.ledger import (
    step_cursor_sha256 as _ledger_step_cursor_sha256,
)
from shardlift.placement import DEFAULT_CHUNK_ELEMENTS, F32LE_DTYPE

_LENGTH = struct.Struct(">I")
_HEX_64 = re.compile(r"[0-9a-f]{64}\Z")
_MAX_U64 = (1 << 64) - 1
_MAX_SCHEMA_INTEGER = (1 << 63) - 1
_MAX_RECOVERY_WORLD_SIZE = 12
_TENSOR_SCHEMA = "shardlift.tensor-chunk.v1"
_CONTROL_SCHEMA = "shardlift.control.v1"
_STEP_SAMPLE_IDS_SCHEMA = "shardlift.step-sample-ids.v1"


class MessagePayloadError(ValueError):
    """A semantic payload violates its closed schema or integrity binding."""


class ControlKind(StrEnum):
    """Control-plane payload variants."""

    HELLO = "hello"
    WELCOME = "welcome"
    STEP_PLAN = "step_plan"
    GRADIENT_READY = "gradient_ready"
    GRADIENT_PULL = "gradient_pull"
    INSTALL_ACK = "install_ack"
    STEP_READY = "step_ready"
    STEP_COMMIT = "step_commit"
    STEP_COMMIT_ACK = "step_commit_ack"
    RESTORE_BEGIN = "restore_begin"
    RESTORE_ACK = "restore_ack"
    ERROR = "error"
    SHUTDOWN = "shutdown"


class TensorRole(StrEnum):
    """Logical meaning of one float32 chunk payload."""

    GRADIENT = "gradient"
    PARAMETER = "parameter"
    FIRST_MOMENT = "first_moment"
    SECOND_MOMENT = "second_moment"


@dataclass(frozen=True, slots=True)
class MessagePayloadLimits:
    """Bounds for the nested semantic payload codec."""

    max_control_bytes: int = 16_384
    max_tensor_header_bytes: int = 8_192
    max_tensor_bytes: int = DEFAULT_CHUNK_ELEMENTS * 4
    max_total_bytes: int = 32_768

    def __post_init__(self) -> None:
        values = (
            self.max_control_bytes,
            self.max_tensor_header_bytes,
            self.max_tensor_bytes,
            self.max_total_bytes,
        )
        if any(type(value) is not int or value <= 0 for value in values):
            raise ValueError("message payload limits must be positive integers")
        if self.max_total_bytes < _LENGTH.size:
            raise ValueError("max_total_bytes is too small for the tensor prefix")


DEFAULT_MESSAGE_LIMITS = MessagePayloadLimits()


def _digest(value: object, *, name: str) -> str:
    if type(value) is not str or _HEX_64.fullmatch(value) is None:
        raise MessagePayloadError(f"{name} must be lowercase SHA-256 hexadecimal")
    return value


def _integer(
    value: object,
    *,
    name: str,
    minimum: int = 0,
    maximum: int = _MAX_U64,
) -> int:
    if type(value) is not int or not minimum <= value <= maximum:
        raise MessagePayloadError(f"{name} must be an integer in [{minimum}, {maximum}]")
    return value


def _string(value: object, *, name: str, maximum_length: int = 1024) -> str:
    if type(value) is not str or not value or len(value) > maximum_length:
        raise MessagePayloadError(
            f"{name} must be a non-empty string of at most {maximum_length} characters"
        )
    try:
        value.encode("utf-8", errors="strict")
    except UnicodeEncodeError as error:
        raise MessagePayloadError(f"{name} must contain valid Unicode scalars") from error
    return value


def _slots(value: object, *, name: str = "slot_indices") -> tuple[int, ...]:
    if type(value) is not list:
        raise MessagePayloadError(f"{name} must be an array")
    slots = tuple(
        _integer(item, name=f"{name}[{index}]", maximum=LOGICAL_SLOT_COUNT - 1)
        for index, item in enumerate(value)
    )
    if tuple(sorted(set(slots))) != slots:
        raise MessagePayloadError(f"{name} must be unique and increasing")
    return slots


def _mapping(value: JSONValue, *, name: str) -> dict[str, JSONValue]:
    if type(value) is not dict:
        raise MessagePayloadError(f"{name} must be an object")
    return value


def _normalized_control_body(body: dict[str, JSONValue]) -> dict[str, JSONValue]:
    try:
        value = decode_canonical_json(encode_canonical_json(body))
    except CanonicalJSONError as error:
        raise MessagePayloadError("control message body is not canonical JSON") from error
    return _mapping(value, name="control message body")


def _closed(
    document: dict[str, JSONValue],
    expected: set[str],
    *,
    name: str,
) -> None:
    if set(document) != expected:
        missing = sorted(expected - set(document))
        extra = sorted(set(document) - expected)
        raise MessagePayloadError(f"{name} schema mismatch: missing={missing}, extra={extra}")


def _cursor(
    value: JSONValue,
    *,
    name: str,
    maximum: int = _MAX_U64,
) -> tuple[int, int]:
    cursor = _mapping(value, name=name)
    _closed(cursor, {"batch", "epoch"}, name=name)
    epoch = _integer(cursor["epoch"], name=f"{name}.epoch", maximum=maximum)
    batch = _integer(cursor["batch"], name=f"{name}.batch", maximum=maximum)
    return epoch, batch


def step_cursor_sha256(*, epoch: int, batch: int) -> str:
    """Expose the ledger-owned cursor digest with message-layer errors."""
    try:
        return _ledger_step_cursor_sha256(epoch=epoch, batch=batch)
    except LedgerValidationError as error:
        raise MessagePayloadError(str(error)) from error


def _sample_ids(value: JSONValue) -> tuple[int, ...]:
    if type(value) is not list:
        raise MessagePayloadError("sample_ids must be an array")
    if len(value) != GLOBAL_BATCH_SIZE:
        raise MessagePayloadError(f"sample_ids must contain exactly {GLOBAL_BATCH_SIZE} entries")
    sample_ids = tuple(
        _integer(item, name=f"sample_ids[{index}]") for index, item in enumerate(value)
    )
    if len(set(sample_ids)) != len(sample_ids):
        raise MessagePayloadError("sample_ids must be unique")
    return sample_ids


def step_sample_ids_sha256(sample_ids: Sequence[int]) -> str:
    """Bind the exact ordered 96-sample global batch to a canonical digest."""
    if isinstance(sample_ids, (str, bytes, bytearray)) or not isinstance(sample_ids, Sequence):
        raise MessagePayloadError("sample_ids must be a sequence")
    validated = _sample_ids(list(sample_ids))
    return canonical_sha256(
        {
            "sample_ids": list(validated),
            "schema": _STEP_SAMPLE_IDS_SCHEMA,
        }
    )


_CONTROL_FIELDS: dict[ControlKind, frozenset[str]] = {
    ControlKind.HELLO: frozenset({"model_schema_sha256", "pid", "uid"}),
    ControlKind.WELCOME: frozenset({"model_schema_sha256", "rank", "state_root", "world_size"}),
    ControlKind.STEP_PLAN: frozenset(
        {
            "cursor",
            "cursor_sha256",
            "ledger_sha256",
            "model_root",
            "next_cursor",
            "next_cursor_sha256",
            "sample_ids",
            "sample_ids_sha256",
            "slot_indices",
        }
    ),
    ControlKind.GRADIENT_READY: frozenset({"model_root", "sample_ids_sha256", "slot_indices"}),
    ControlKind.GRADIENT_PULL: frozenset({"chunk_id", "chunk_ordinal", "slot_index"}),
    ControlKind.INSTALL_ACK: frozenset({"chunk_id", "parameter_sha256"}),
    ControlKind.STEP_READY: frozenset({"model_root", "owner_state_root"}),
    ControlKind.STEP_COMMIT: frozenset(
        {"model_root", "next_cursor_sha256", "optimizer_root", "state_root"}
    ),
    ControlKind.STEP_COMMIT_ACK: frozenset({"state_root"}),
    ControlKind.RESTORE_BEGIN: frozenset(
        {
            "global_step",
            "logical_root",
            "model_root",
            "next_cursor",
            "next_cursor_sha256",
            "optimizer_root",
            "owner_root",
            "rank",
            "source_commit_sha256",
            "source_generation",
            "source_manifest_sha256",
            "training_root",
            "world_size",
        }
    ),
    ControlKind.RESTORE_ACK: frozenset(
        {
            "global_step",
            "logical_root",
            "model_root",
            "owner_root",
            "source_commit_sha256",
            "source_generation",
            "source_manifest_sha256",
        }
    ),
    ControlKind.ERROR: frozenset({"code", "message"}),
    ControlKind.SHUTDOWN: frozenset({"reason"}),
}


@dataclass(frozen=True, slots=True)
class ControlMessage:
    """One validated control-plane document."""

    kind: ControlKind
    body: dict[str, JSONValue]
    _body_sha256: str = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.kind, ControlKind):
            raise TypeError("kind must be ControlKind")
        if type(self.body) is not dict:
            raise TypeError("body must be an exact dict")
        normalized = _normalized_control_body(self.body)
        _validate_control_body(self.kind, normalized)
        object.__setattr__(self, "body", normalized)
        object.__setattr__(self, "_body_sha256", canonical_sha256(normalized))

    def document(self) -> dict[str, JSONValue]:
        """Return the exact canonical wrapper."""
        body_copy = _normalized_control_body(self.body)
        _validate_control_body(self.kind, body_copy)
        if canonical_sha256(body_copy) != self._body_sha256:
            raise MessagePayloadError("control message body was mutated after validation")
        return {
            "body": body_copy,
            "kind": self.kind.value,
            "schema": _CONTROL_SCHEMA,
        }


def _validate_control_body(kind: ControlKind, body: dict[str, JSONValue]) -> None:
    _closed(body, set(_CONTROL_FIELDS[kind]), name=f"{kind.value} body")
    if kind is ControlKind.HELLO:
        _digest(body["model_schema_sha256"], name="model_schema_sha256")
        _integer(body["pid"], name="pid", minimum=1, maximum=(1 << 31) - 1)
        _integer(body["uid"], name="uid", maximum=(1 << 31) - 1)
    elif kind is ControlKind.WELCOME:
        _digest(body["model_schema_sha256"], name="model_schema_sha256")
        _digest(body["state_root"], name="state_root")
        rank = _integer(body["rank"], name="rank", maximum=31)
        world_size = _integer(body["world_size"], name="world_size", minimum=1, maximum=32)
        if rank >= world_size:
            raise MessagePayloadError("rank must identify a member of world_size")
    elif kind is ControlKind.STEP_PLAN:
        _digest(body["ledger_sha256"], name="ledger_sha256")
        _digest(body["model_root"], name="model_root")
        cursor_epoch, cursor_batch = _cursor(body["cursor"], name="cursor")
        next_epoch, next_batch = _cursor(body["next_cursor"], name="next_cursor")
        cursor_digest = _digest(body["cursor_sha256"], name="cursor_sha256")
        next_cursor_digest = _digest(body["next_cursor_sha256"], name="next_cursor_sha256")
        if not hmac.compare_digest(
            cursor_digest,
            step_cursor_sha256(epoch=cursor_epoch, batch=cursor_batch),
        ):
            raise MessagePayloadError("cursor_sha256 does not bind cursor")
        if not hmac.compare_digest(
            next_cursor_digest,
            step_cursor_sha256(epoch=next_epoch, batch=next_batch),
        ):
            raise MessagePayloadError("next_cursor_sha256 does not bind next_cursor")
        sample_ids = _sample_ids(body["sample_ids"])
        sample_ids_digest = _digest(body["sample_ids_sha256"], name="sample_ids_sha256")
        if not hmac.compare_digest(
            sample_ids_digest,
            step_sample_ids_sha256(sample_ids),
        ):
            raise MessagePayloadError("sample_ids_sha256 does not bind sample_ids")
        _slots(body["slot_indices"])
    elif kind is ControlKind.GRADIENT_READY:
        _digest(body["model_root"], name="model_root")
        _digest(body["sample_ids_sha256"], name="sample_ids_sha256")
        _slots(body["slot_indices"])
    elif kind is ControlKind.GRADIENT_PULL:
        _digest(body["chunk_id"], name="chunk_id")
        _integer(body["chunk_ordinal"], name="chunk_ordinal", maximum=(1 << 31) - 1)
        _integer(body["slot_index"], name="slot_index", maximum=LOGICAL_SLOT_COUNT - 1)
    elif kind is ControlKind.INSTALL_ACK:
        _digest(body["chunk_id"], name="chunk_id")
        _digest(body["parameter_sha256"], name="parameter_sha256")
    elif kind is ControlKind.STEP_READY:
        _digest(body["model_root"], name="model_root")
        _digest(body["owner_state_root"], name="owner_state_root")
    elif kind is ControlKind.STEP_COMMIT:
        _digest(body["model_root"], name="model_root")
        _digest(body["next_cursor_sha256"], name="next_cursor_sha256")
        _digest(body["optimizer_root"], name="optimizer_root")
        _digest(body["state_root"], name="state_root")
    elif kind is ControlKind.STEP_COMMIT_ACK:
        _digest(body["state_root"], name="state_root")
    elif kind is ControlKind.RESTORE_BEGIN:
        _integer(
            body["source_generation"],
            name="source_generation",
            maximum=_MAX_SCHEMA_INTEGER,
        )
        world_size = _integer(
            body["world_size"],
            name="world_size",
            minimum=1,
            maximum=_MAX_RECOVERY_WORLD_SIZE,
        )
        rank = _integer(
            body["rank"],
            name="rank",
            maximum=_MAX_RECOVERY_WORLD_SIZE - 1,
        )
        if rank >= world_size:
            raise MessagePayloadError("rank must identify a member of world_size")
        _integer(body["global_step"], name="global_step", maximum=_MAX_SCHEMA_INTEGER)
        next_epoch, next_batch = _cursor(
            body["next_cursor"],
            name="next_cursor",
            maximum=_MAX_SCHEMA_INTEGER,
        )
        next_cursor_digest = _digest(
            body["next_cursor_sha256"],
            name="next_cursor_sha256",
        )
        if not hmac.compare_digest(
            next_cursor_digest,
            step_cursor_sha256(epoch=next_epoch, batch=next_batch),
        ):
            raise MessagePayloadError("next_cursor_sha256 does not bind next_cursor")
        for name in (
            "source_commit_sha256",
            "source_manifest_sha256",
            "model_root",
            "optimizer_root",
            "training_root",
            "logical_root",
            "owner_root",
        ):
            _digest(body[name], name=name)
    elif kind is ControlKind.RESTORE_ACK:
        _integer(
            body["source_generation"],
            name="source_generation",
            maximum=_MAX_SCHEMA_INTEGER,
        )
        _integer(body["global_step"], name="global_step", maximum=_MAX_SCHEMA_INTEGER)
        for name in (
            "source_commit_sha256",
            "source_manifest_sha256",
            "model_root",
            "owner_root",
            "logical_root",
        ):
            _digest(body[name], name=name)
    elif kind is ControlKind.ERROR:
        _string(body["code"], name="code", maximum_length=64)
        _string(body["message"], name="message", maximum_length=1024)
    elif kind is ControlKind.SHUTDOWN:
        _string(body["reason"], name="reason", maximum_length=256)


def encode_control_message(
    message: ControlMessage,
    limits: MessagePayloadLimits = DEFAULT_MESSAGE_LIMITS,
) -> bytes:
    """Encode a closed control message within its byte budget."""
    if not isinstance(message, ControlMessage):
        raise TypeError("message must be ControlMessage")
    encoded = encode_canonical_json(message.document(), max_bytes=limits.max_control_bytes)
    if len(encoded) > limits.max_total_bytes:
        raise MessagePayloadError("control message exceeds max_total_bytes")
    return encoded


def decode_control_message(
    encoded: bytes,
    limits: MessagePayloadLimits = DEFAULT_MESSAGE_LIMITS,
) -> ControlMessage:
    """Decode and validate a closed canonical control message."""
    if type(encoded) is not bytes:
        raise TypeError("encoded control message must be exact bytes")
    if not encoded or len(encoded) > min(limits.max_control_bytes, limits.max_total_bytes):
        raise MessagePayloadError("encoded control message violates its byte budget")
    document = _mapping(
        decode_canonical_json(encoded, max_bytes=limits.max_control_bytes),
        name="control message",
    )
    _closed(document, {"body", "kind", "schema"}, name="control message")
    if document["schema"] != _CONTROL_SCHEMA:
        raise MessagePayloadError("unsupported control message schema")
    kind_value = document["kind"]
    if type(kind_value) is not str:
        raise MessagePayloadError("control message kind must be a string")
    try:
        kind = ControlKind(kind_value)
    except ValueError as error:
        raise MessagePayloadError("unknown control message kind") from error
    body = _mapping(document["body"], name="control message body")
    return ControlMessage(kind=kind, body=body)


@dataclass(frozen=True, slots=True)
class TensorChunkMessage:
    """One stable logical chunk encoded as exact little-endian float32 bytes."""

    role: TensorRole
    chunk_id: str
    chunk_ordinal: int
    global_step: int
    element_count: int
    tensor: bytes
    slot_index: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.role, TensorRole):
            raise TypeError("role must be TensorRole")
        _digest(self.chunk_id, name="chunk_id")
        _integer(self.chunk_ordinal, name="chunk_ordinal", maximum=(1 << 31) - 1)
        _integer(self.global_step, name="global_step")
        _integer(
            self.element_count,
            name="element_count",
            minimum=1,
            maximum=DEFAULT_CHUNK_ELEMENTS,
        )
        if type(self.tensor) is not bytes:
            raise TypeError("tensor must be exact bytes")
        if len(self.tensor) != self.element_count * 4:
            raise MessagePayloadError("tensor byte length does not match float32 element_count")
        if self.role is TensorRole.GRADIENT:
            _integer(
                self.slot_index,
                name="slot_index",
                maximum=LOGICAL_SLOT_COUNT - 1,
            )
        elif self.slot_index is not None:
            raise MessagePayloadError("slot_index is permitted only for gradient chunks")

    def header(self) -> dict[str, JSONValue]:
        """Return the canonical tensor header bound to the exact bytes."""
        return {
            "chunk_id": self.chunk_id,
            "chunk_ordinal": self.chunk_ordinal,
            "dtype": F32LE_DTYPE,
            "element_count": self.element_count,
            "global_step": self.global_step,
            "role": self.role.value,
            "schema": _TENSOR_SCHEMA,
            "slot_index": self.slot_index,
            "tensor_nbytes": len(self.tensor),
            "tensor_sha256": hashlib.sha256(self.tensor).hexdigest(),
        }


def encode_tensor_message(
    message: TensorChunkMessage,
    limits: MessagePayloadLimits = DEFAULT_MESSAGE_LIMITS,
) -> bytes:
    """Encode a canonical header followed by one bounded tensor payload."""
    if not isinstance(message, TensorChunkMessage):
        raise TypeError("message must be TensorChunkMessage")
    if len(message.tensor) > limits.max_tensor_bytes:
        raise MessagePayloadError("tensor exceeds max_tensor_bytes")
    header = encode_canonical_json(message.header(), max_bytes=limits.max_tensor_header_bytes)
    total_length = _LENGTH.size + len(header) + len(message.tensor)
    if total_length > limits.max_total_bytes:
        raise MessagePayloadError("tensor message exceeds max_total_bytes")
    return _LENGTH.pack(len(header)) + header + message.tensor


def decode_tensor_message(
    encoded: bytes,
    limits: MessagePayloadLimits = DEFAULT_MESSAGE_LIMITS,
) -> TensorChunkMessage:
    """Decode a tensor message after checking lengths before payload extraction."""
    if type(encoded) is not bytes:
        raise TypeError("encoded tensor message must be exact bytes")
    if len(encoded) < _LENGTH.size or len(encoded) > limits.max_total_bytes:
        raise MessagePayloadError("encoded tensor message violates its total byte budget")
    (header_length,) = _LENGTH.unpack(encoded[: _LENGTH.size])
    if header_length == 0 or header_length > limits.max_tensor_header_bytes:
        raise MessagePayloadError("declared tensor header violates its byte budget")
    tensor_start = _LENGTH.size + header_length
    if tensor_start > len(encoded):
        raise MessagePayloadError("tensor message header is truncated")
    tensor_length = len(encoded) - tensor_start
    if tensor_length > limits.max_tensor_bytes:
        raise MessagePayloadError("declared tensor payload exceeds max_tensor_bytes")
    header = _mapping(
        decode_canonical_json(
            encoded[_LENGTH.size : tensor_start],
            max_bytes=limits.max_tensor_header_bytes,
        ),
        name="tensor header",
    )
    _closed(
        header,
        {
            "chunk_id",
            "chunk_ordinal",
            "dtype",
            "element_count",
            "global_step",
            "role",
            "schema",
            "slot_index",
            "tensor_nbytes",
            "tensor_sha256",
        },
        name="tensor header",
    )
    if header["schema"] != _TENSOR_SCHEMA:
        raise MessagePayloadError("unsupported tensor message schema")
    if header["dtype"] != F32LE_DTYPE:
        raise MessagePayloadError("tensor message dtype must be f32le")
    role_value = header["role"]
    if type(role_value) is not str:
        raise MessagePayloadError("tensor role must be a string")
    try:
        role = TensorRole(role_value)
    except ValueError as error:
        raise MessagePayloadError("unknown tensor role") from error
    tensor = encoded[tensor_start:]
    tensor_nbytes = _integer(header["tensor_nbytes"], name="tensor_nbytes")
    if tensor_nbytes != len(tensor):
        raise MessagePayloadError("tensor_nbytes does not match the payload")
    tensor_sha256 = _digest(header["tensor_sha256"], name="tensor_sha256")
    if not hmac.compare_digest(tensor_sha256, hashlib.sha256(tensor).hexdigest()):
        raise MessagePayloadError("tensor SHA-256 mismatch")
    slot_value = header["slot_index"]
    if slot_value is not None and type(slot_value) is not int:
        raise MessagePayloadError("slot_index must be an integer or null")
    chunk_id = header["chunk_id"]
    if type(chunk_id) is not str:
        raise MessagePayloadError("chunk_id must be a string")
    return TensorChunkMessage(
        role=role,
        chunk_id=chunk_id,
        chunk_ordinal=_integer(
            header["chunk_ordinal"],
            name="chunk_ordinal",
            maximum=(1 << 31) - 1,
        ),
        global_step=_integer(header["global_step"], name="global_step"),
        element_count=_integer(
            header["element_count"],
            name="element_count",
            minimum=1,
            maximum=DEFAULT_CHUNK_ELEMENTS,
        ),
        tensor=tensor,
        slot_index=slot_value,
    )


__all__ = [
    "DEFAULT_MESSAGE_LIMITS",
    "ControlKind",
    "ControlMessage",
    "MessagePayloadError",
    "MessagePayloadLimits",
    "TensorChunkMessage",
    "TensorRole",
    "decode_control_message",
    "decode_tensor_message",
    "encode_control_message",
    "encode_tensor_message",
    "step_cursor_sha256",
    "step_sample_ids_sha256",
]
