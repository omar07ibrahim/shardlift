"""Torch-free logical state records and authoritative raw-byte state roots.

Every digest in this module consumes immutable f32le payload bytes directly.
The registry is derived from the frozen :class:`ModelSpec` and an explicit
validated chunk size; callers cannot substitute an attacker-selected, merely
self-consistent chunk list. Checkpoint-schema validation remains responsible for
fixing that size to 4,096, enforcing the v0.1 run/topology bounds, and proving
that every object step equals the manifest's global step before invoking roots.
"""

from __future__ import annotations

import hashlib
import math
import struct
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Final, cast

from shardlift.adamw import AdamWHyperparameters
from shardlift.canonical import JSONValue, encode_canonical_json
from shardlift.errors import TensorRuntimeError
from shardlift.model_spec import ModelSpec
from shardlift.placement import (
    DEFAULT_CHUNK_ELEMENTS,
    MAX_ELEMENT_COUNT,
    ChunkSpec,
    balanced_ownership,
    build_chunk_registry,
)

MAX_STEP: Final = (1 << 63) - 1

_U64: Final = struct.Struct(">Q")
_F32LE: Final = struct.Struct("<f")
_HEX_DIGITS: Final = frozenset("0123456789abcdef")


def _require_integer(name: str, value: int, *, minimum: int, maximum: int) -> int:
    if type(value) is not int:
        raise TensorRuntimeError(f"{name} must be an integer")
    if value < minimum or value > maximum:
        raise TensorRuntimeError(f"{name} must be in [{minimum}, {maximum}]")
    return value


def _require_digest(name: str, value: str) -> str:
    if type(value) is not str or len(value) != 64 or not set(value) <= _HEX_DIGITS:
        raise TensorRuntimeError(f"{name} must be a lowercase SHA-256 digest")
    return value


def _require_run_id(run_id: str) -> str:
    if type(run_id) is not str or not run_id:
        raise TensorRuntimeError("run_id must be a non-empty string")
    try:
        encoded = run_id.encode("utf-8", errors="strict")
    except UnicodeEncodeError as error:
        raise TensorRuntimeError("run_id must contain valid Unicode scalars") from error
    if len(encoded) > 256:
        raise TensorRuntimeError("run_id exceeds the 256-byte UTF-8 limit")
    return run_id


def _snapshot_sequence(value: object, *, name: str) -> tuple[object, ...]:
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, Sequence):
        raise TensorRuntimeError(f"{name} must be a sequence")
    return tuple(value)


@dataclass(frozen=True, slots=True)
class ChunkPayload:
    """One immutable logical chunk encoded as exact little-endian FP32 bytes."""

    chunk_id: str
    payload: bytes

    def __post_init__(self) -> None:
        _require_digest("chunk_id", self.chunk_id)
        if type(self.payload) is not bytes:
            raise TensorRuntimeError("chunk payload must be exact bytes")


@dataclass(frozen=True, slots=True)
class TensorAdamWChunkState:
    """Immutable serialized p/m/v state for one logical optimizer chunk."""

    chunk_id: str
    parameter: bytes
    first_moment: bytes
    second_moment: bytes
    step: int

    def __post_init__(self) -> None:
        _require_digest("chunk_id", self.chunk_id)
        for name, payload in (
            ("parameter", self.parameter),
            ("first_moment", self.first_moment),
            ("second_moment", self.second_moment),
        ):
            if type(payload) is not bytes:
                raise TensorRuntimeError(f"{name} payload must be exact bytes")
        _require_integer("step", self.step, minimum=0, maximum=MAX_STEP)


@dataclass(frozen=True, slots=True, kw_only=True)
class StateRootRegistry:
    """Trusted chunk registry derived solely from an exact frozen ModelSpec."""

    model_spec: ModelSpec
    chunk_elements: int = DEFAULT_CHUNK_ELEMENTS
    chunks: tuple[ChunkSpec, ...] = field(init=False)
    _model_schema_sha256: str = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if type(self.model_spec) is not ModelSpec or self.model_spec != ModelSpec():
            raise TensorRuntimeError("model_spec must be ModelSpec")
        chunk_elements = _require_integer(
            "chunk_elements",
            self.chunk_elements,
            minimum=1,
            maximum=MAX_ELEMENT_COUNT,
        )
        try:
            model_schema_sha256 = self.model_spec.sha256
            chunks = build_chunk_registry(
                self.model_spec.parameter_schema,
                model_schema_sha256=model_schema_sha256,
                chunk_elements=chunk_elements,
            )
        except ValueError as error:
            raise TensorRuntimeError("could not build state-root chunk registry") from error
        object.__setattr__(self, "chunks", chunks)
        object.__setattr__(self, "_model_schema_sha256", model_schema_sha256)

    @property
    def model_schema_sha256(self) -> str:
        """Return the frozen ModelSpec digest bound into every chunk."""
        return self._model_schema_sha256


def validate_f32le_payload(
    payload: bytes,
    element_count: int,
    *,
    name: str = "payload",
    non_negative: bool = False,
) -> bytes:
    """Validate exact finite f32le bytes without decoding through a tensor library."""
    if type(payload) is not bytes:
        raise TensorRuntimeError(f"{name} must be exact bytes")
    count = _require_integer(
        "element_count",
        element_count,
        minimum=0,
        maximum=MAX_ELEMENT_COUNT,
    )
    if type(name) is not str or not name:
        raise TensorRuntimeError("payload name must be a non-empty string")
    if type(non_negative) is not bool:
        raise TensorRuntimeError("non_negative must be a boolean")
    if len(payload) != count * _F32LE.size:
        raise TensorRuntimeError(f"{name} has the wrong byte length")
    for (value,) in _F32LE.iter_unpack(payload):
        if not math.isfinite(value):
            raise TensorRuntimeError(f"{name} contains a non-finite float32 value")
        if non_negative and value < 0.0:
            raise TensorRuntimeError(f"{name} must be non-negative")
    return payload


def _validate_chunk_payloads(
    chunks: Sequence[ChunkPayload],
    registry: StateRootRegistry,
    *,
    complete: bool,
) -> tuple[ChunkPayload, ...]:
    if type(registry) is not StateRootRegistry:
        raise TensorRuntimeError("registry must be StateRootRegistry")
    raw_chunks = _snapshot_sequence(chunks, name="chunks")
    if not all(type(chunk) is ChunkPayload for chunk in raw_chunks):
        raise TensorRuntimeError("chunks must contain only ChunkPayload values")
    validated = cast(tuple[ChunkPayload, ...], raw_chunks)
    ordinal_by_id = {chunk.chunk_id: chunk.ordinal for chunk in registry.chunks}
    ordinals: list[int] = []
    for payload in validated:
        ordinal = ordinal_by_id.get(payload.chunk_id)
        if ordinal is None:
            raise TensorRuntimeError("payload chunk_id is not in the registry")
        expected_bytes = (
            registry.chunks[ordinal].element_end - registry.chunks[ordinal].element_start
        ) * _F32LE.size
        if len(payload.payload) != expected_bytes:
            raise TensorRuntimeError("chunk payload has the wrong byte length")
        ordinals.append(ordinal)
    if ordinals != sorted(set(ordinals)):
        raise TensorRuntimeError("chunk payloads must be unique and in registry order")
    if complete and ordinals != list(range(len(registry.chunks))):
        raise TensorRuntimeError("chunk payloads do not cover the complete registry")
    return validated


def _root_prefix(domain: bytes, registry: StateRootRegistry) -> hashlib._Hash:
    digest = hashlib.sha256()
    digest.update(domain)
    digest.update(b"\x00")
    digest.update(bytes.fromhex(registry.model_schema_sha256))
    digest.update(_U64.pack(len(registry.chunks)))
    return digest


def model_state_root_from_chunks(
    chunks: Sequence[ChunkPayload],
    registry: StateRootRegistry,
) -> str:
    """Hash a complete ordered model payload from authoritative raw bytes."""
    validated = _validate_chunk_payloads(chunks, registry, complete=True)
    return _model_state_root_from_validated(validated, registry)


def _model_state_root_from_validated(
    chunks: tuple[ChunkPayload, ...],
    registry: StateRootRegistry,
) -> str:
    digest = _root_prefix(b"shardlift-model-state-v1", registry)
    for chunk, payload in zip(registry.chunks, chunks, strict=True):
        element_count = chunk.element_end - chunk.element_start
        validate_f32le_payload(
            payload.payload,
            element_count,
            name="model chunk payload",
        )
        digest.update(_U64.pack(chunk.ordinal))
        digest.update(bytes.fromhex(chunk.chunk_id))
        digest.update(_U64.pack(len(payload.payload)))
        digest.update(payload.payload)
    return digest.hexdigest()


def _update_optimizer_chunk_digest(
    digest: hashlib._Hash,
    chunk: ChunkSpec,
    state: TensorAdamWChunkState,
) -> None:
    element_count = chunk.element_end - chunk.element_start
    expected_bytes = element_count * _F32LE.size
    payloads = (state.parameter, state.first_moment, state.second_moment)
    if any(len(payload) != expected_bytes for payload in payloads):
        raise TensorRuntimeError("optimizer state payload has the wrong byte length")
    validate_f32le_payload(state.parameter, element_count, name="optimizer parameter")
    validate_f32le_payload(state.first_moment, element_count, name="optimizer first moment")
    validate_f32le_payload(
        state.second_moment,
        element_count,
        name="optimizer second moment",
        non_negative=True,
    )
    digest.update(_U64.pack(chunk.ordinal))
    digest.update(bytes.fromhex(state.chunk_id))
    digest.update(_U64.pack(state.step))
    for tag, payload in zip((b"p", b"m", b"v"), payloads, strict=True):
        digest.update(tag)
        digest.update(_U64.pack(len(payload)))
        digest.update(payload)


def optimizer_state_root(
    states: Sequence[TensorAdamWChunkState],
    registry: StateRootRegistry,
    hyperparameters: AdamWHyperparameters,
) -> str:
    """Hash complete ordered p/m/v bytes, per-chunk steps, and optimizer configuration.

    This raw transcript primitive intentionally hashes mixed per-chunk steps as
    distinct identities. A checkpoint verifier must first require every step to
    equal the externally declared manifest step.
    """
    if type(registry) is not StateRootRegistry:
        raise TensorRuntimeError("registry must be StateRootRegistry")
    if type(hyperparameters) is not AdamWHyperparameters:
        raise TensorRuntimeError("hyperparameters must be AdamWHyperparameters")
    raw_states = _snapshot_sequence(states, name="states")
    if len(raw_states) != len(registry.chunks) or not all(
        type(state) is TensorAdamWChunkState for state in raw_states
    ):
        raise TensorRuntimeError("optimizer root requires the complete chunk state")
    validated_states = cast(tuple[TensorAdamWChunkState, ...], raw_states)
    return _optimizer_state_root_from_validated(validated_states, registry, hyperparameters)


def _optimizer_state_root_from_validated(
    states: tuple[TensorAdamWChunkState, ...],
    registry: StateRootRegistry,
    hyperparameters: AdamWHyperparameters,
) -> str:
    digest = _root_prefix(b"shardlift-optimizer-state-v1", registry)
    configuration = encode_canonical_json(hyperparameters.canonical_digest_input())
    digest.update(_U64.pack(len(configuration)))
    digest.update(configuration)
    for chunk, state in zip(registry.chunks, states, strict=True):
        if state.chunk_id != chunk.chunk_id:
            raise TensorRuntimeError("optimizer states must follow complete registry order")
        _update_optimizer_chunk_digest(digest, chunk, state)
    return digest.hexdigest()


def owner_state_root(
    states: Sequence[TensorAdamWChunkState],
    registry: StateRootRegistry,
    hyperparameters: AdamWHyperparameters,
    *,
    world_size: int,
    rank: int,
    expected_step: int,
) -> str:
    """Hash one canonical owner's exact p/m/v bytes and ownership identity."""
    if type(registry) is not StateRootRegistry:
        raise TensorRuntimeError("registry must be StateRootRegistry")
    if type(hyperparameters) is not AdamWHyperparameters:
        raise TensorRuntimeError("hyperparameters must be AdamWHyperparameters")
    step = _require_integer("expected_step", expected_step, minimum=0, maximum=MAX_STEP)
    try:
        validated_world_size = _require_integer(
            "world_size",
            world_size,
            minimum=1,
            maximum=MAX_ELEMENT_COUNT,
        )
        ownership = balanced_ownership(len(registry.chunks), validated_world_size)
    except ValueError as error:
        raise TensorRuntimeError("invalid owner topology") from error
    validated_rank = _require_integer("rank", rank, minimum=0, maximum=validated_world_size - 1)
    owner_range = ownership[validated_rank]
    raw_states = _snapshot_sequence(states, name="states")
    if not all(type(state) is TensorAdamWChunkState for state in raw_states):
        raise TensorRuntimeError("states must contain only TensorAdamWChunkState values")
    validated_states = cast(tuple[TensorAdamWChunkState, ...], raw_states)
    expected_chunks = registry.chunks[owner_range.start : owner_range.end]
    if len(validated_states) != len(expected_chunks):
        raise TensorRuntimeError("owner states do not cover the canonical ownership range")

    digest = _root_prefix(b"shardlift-owner-state-v1", registry)
    digest.update(_U64.pack(validated_world_size))
    digest.update(_U64.pack(validated_rank))
    digest.update(_U64.pack(owner_range.start))
    digest.update(_U64.pack(owner_range.end))
    digest.update(_U64.pack(step))
    configuration = encode_canonical_json(hyperparameters.canonical_digest_input())
    digest.update(_U64.pack(len(configuration)))
    digest.update(configuration)
    for chunk, state in zip(expected_chunks, validated_states, strict=True):
        if state.chunk_id != chunk.chunk_id:
            raise TensorRuntimeError("owner states do not follow canonical ownership order")
        if state.step != step:
            raise TensorRuntimeError("owner state step does not match expected_step")
        _update_optimizer_chunk_digest(digest, chunk, state)
    return digest.hexdigest()


def _combine_training_roots(
    model_root: str,
    optimizer_root: str,
    registry: StateRootRegistry,
) -> str:
    digest = hashlib.sha256(b"shardlift-training-state-v1\x00")
    digest.update(bytes.fromhex(registry.model_schema_sha256))
    digest.update(bytes.fromhex(model_root))
    digest.update(bytes.fromhex(optimizer_root))
    return digest.hexdigest()


def training_state_root_from_roots(
    model_root: str,
    optimizer_root: str,
    registry: StateRootRegistry,
) -> str:
    """Bind already-verified model and optimizer roots to one training identity."""
    if type(registry) is not StateRootRegistry:
        raise TensorRuntimeError("registry must be StateRootRegistry")
    validated_model = _require_digest("model_root", model_root)
    validated_optimizer = _require_digest("optimizer_root", optimizer_root)
    return _combine_training_roots(validated_model, validated_optimizer, registry)


def training_state_root_from_payloads(
    model_chunks: Sequence[ChunkPayload],
    states: Sequence[TensorAdamWChunkState],
    registry: StateRootRegistry,
    hyperparameters: AdamWHyperparameters,
) -> str:
    """Bind matching complete model and optimizer raw-byte state.

    Per-chunk steps retain the raw-transcript semantics of
    :func:`optimizer_state_root`; checkpoint-global step validation belongs to
    the checkpoint schema verifier.
    """
    validated_chunks = _validate_chunk_payloads(model_chunks, registry, complete=True)
    raw_states = _snapshot_sequence(states, name="states")
    if len(raw_states) != len(registry.chunks) or not all(
        type(state) is TensorAdamWChunkState for state in raw_states
    ):
        raise TensorRuntimeError("training state requires complete optimizer state")
    validated_states = cast(tuple[TensorAdamWChunkState, ...], raw_states)
    for chunk, payload, state in zip(
        registry.chunks,
        validated_chunks,
        validated_states,
        strict=True,
    ):
        if state.chunk_id != chunk.chunk_id:
            raise TensorRuntimeError("training state chunk order does not match registry")
        if payload.payload != state.parameter:
            raise TensorRuntimeError("model parameter bytes do not match optimizer state")
    if type(hyperparameters) is not AdamWHyperparameters:
        raise TensorRuntimeError("hyperparameters must be AdamWHyperparameters")
    model_root = _model_state_root_from_validated(validated_chunks, registry)
    optimizer_root = _optimizer_state_root_from_validated(
        validated_states,
        registry,
        hyperparameters,
    )
    return _combine_training_roots(model_root, optimizer_root, registry)


def logical_run_state_root(
    *,
    run_id: str,
    config_sha256: str,
    dataset_sha256: str,
    model_schema_sha256: str,
    global_step: int,
    next_cursor_sha256: str,
    model_root: str,
    optimizer_root: str,
) -> str:
    """Hash the complete topology-independent logical run-state identity."""
    identity: dict[str, JSONValue] = {
        "domain": "shardlift.logical-run-state",
        "schema_version": 1,
        "run_id": _require_run_id(run_id),
        "config_sha256": _require_digest("config_sha256", config_sha256),
        "dataset_sha256": _require_digest("dataset_sha256", dataset_sha256),
        "model_schema_sha256": _require_digest("model_schema_sha256", model_schema_sha256),
        "global_step": _require_integer("global_step", global_step, minimum=0, maximum=MAX_STEP),
        "next_cursor_sha256": _require_digest("next_cursor_sha256", next_cursor_sha256),
        "model_root": _require_digest("model_root", model_root),
        "optimizer_root": _require_digest("optimizer_root", optimizer_root),
    }
    return hashlib.sha256(encode_canonical_json(identity)).hexdigest()


__all__ = [
    "MAX_STEP",
    "ChunkPayload",
    "StateRootRegistry",
    "TensorAdamWChunkState",
    "TensorRuntimeError",
    "logical_run_state_root",
    "model_state_root_from_chunks",
    "optimizer_state_root",
    "owner_state_root",
    "training_state_root_from_payloads",
    "training_state_root_from_roots",
    "validate_f32le_payload",
]
