"""Stable logical chunks and deterministic balanced owner placement."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from shardlift.canonical import JSONValue, canonical_sha256

CHUNK_SCHEMA_VERSION = 1
DEFAULT_CHUNK_ELEMENTS = 4096
F32LE_DTYPE = "f32le"
MAX_ELEMENT_COUNT = (1 << 63) - 1
MAX_CHUNK_COUNT = 1 << 16
MAX_WORLD_SIZE = 4096


class PlacementError(ValueError):
    """Raised when a chunk registry or ownership placement is malformed."""


def _require_bounded_integer(name: str, value: int, *, minimum: int, maximum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum or value > maximum:
        raise PlacementError(f"{name} must be an integer in [{minimum}, {maximum}]")


def _validate_digest(name: str, digest: str) -> None:
    if not isinstance(digest, str) or len(digest) != 64:
        raise PlacementError(f"{name} must be a lowercase SHA-256 hex digest")
    if any(character not in "0123456789abcdef" for character in digest):
        raise PlacementError(f"{name} must be a lowercase SHA-256 hex digest")


def _validate_parameter_name(name: str) -> None:
    if not isinstance(name, str) or not name:
        raise PlacementError("parameter_name must be a non-empty string")
    try:
        name.encode("utf-8", errors="strict")
    except UnicodeEncodeError as error:
        raise PlacementError("parameter_name must contain valid Unicode scalars") from error


def _validated_shape(shape: Sequence[int]) -> tuple[int, ...]:
    if isinstance(shape, (str, bytes, bytearray)) or not isinstance(shape, Sequence):
        raise PlacementError("parameter_shape must be a sequence of dimensions")
    result: list[int] = []
    for index, dimension in enumerate(shape):
        _require_bounded_integer(
            f"parameter_shape[{index}]", dimension, minimum=0, maximum=MAX_ELEMENT_COUNT
        )
        result.append(dimension)
    if 0 in result:
        return tuple(result)
    element_count = 1
    for dimension in result:
        if element_count > MAX_ELEMENT_COUNT // dimension:
            raise PlacementError("parameter_shape element count overflows the v0.1 limit")
        element_count *= dimension
    return tuple(result)


def _element_count(shape: tuple[int, ...]) -> int:
    count = 1
    for dimension in shape:
        count *= dimension
    return count


@dataclass(frozen=True, slots=True)
class ChunkSpec:
    """One rank-independent half-open chunk of a named parameter."""

    ordinal: int
    parameter_name: str
    parameter_shape: tuple[int, ...]
    element_start: int
    element_end: int
    chunk_id: str
    dtype: str = F32LE_DTYPE

    def __post_init__(self) -> None:
        _require_bounded_integer("ordinal", self.ordinal, minimum=0, maximum=MAX_ELEMENT_COUNT - 1)
        _validate_parameter_name(self.parameter_name)
        if not isinstance(self.parameter_shape, tuple):
            raise PlacementError("parameter_shape must be an immutable tuple")
        shape = _validated_shape(self.parameter_shape)
        if self.dtype != F32LE_DTYPE:
            raise PlacementError(f"dtype must be {F32LE_DTYPE!r} in v0.1")
        count = _element_count(shape)
        _require_bounded_integer(
            "element_start", self.element_start, minimum=0, maximum=MAX_ELEMENT_COUNT
        )
        _require_bounded_integer(
            "element_end", self.element_end, minimum=0, maximum=MAX_ELEMENT_COUNT
        )
        if self.element_start >= self.element_end:
            raise PlacementError("chunk element range must be non-empty and half-open")
        if self.element_end > count:
            raise PlacementError("chunk element range exceeds its parameter shape")
        _validate_digest("chunk_id", self.chunk_id)


@dataclass(frozen=True, slots=True)
class OwnershipRange:
    """The half-open chunk-ordinal range owned by one rank."""

    rank: int
    start: int
    end: int

    def __post_init__(self) -> None:
        _require_bounded_integer("rank", self.rank, minimum=0, maximum=MAX_ELEMENT_COUNT - 1)
        _require_bounded_integer("start", self.start, minimum=0, maximum=MAX_ELEMENT_COUNT)
        _require_bounded_integer("end", self.end, minimum=0, maximum=MAX_ELEMENT_COUNT)
        if self.start > self.end:
            raise PlacementError("ownership range start must not exceed end")

    @property
    def count(self) -> int:
        """Number of chunks in this range."""

        return self.end - self.start


def chunk_id_for(
    *,
    model_schema_sha256: str,
    parameter_name: str,
    parameter_shape: Sequence[int],
    element_start: int,
    element_end: int,
    dtype: str = F32LE_DTYPE,
    schema_version: int = CHUNK_SCHEMA_VERSION,
) -> str:
    """Compute a stable chunk ID from exactly the identity fields in RFC 0001."""

    _validate_digest("model_schema_sha256", model_schema_sha256)
    _validate_parameter_name(parameter_name)
    shape = _validated_shape(parameter_shape)
    if dtype != F32LE_DTYPE:
        raise PlacementError(f"dtype must be {F32LE_DTYPE!r} in v0.1")
    _require_bounded_integer("schema_version", schema_version, minimum=1, maximum=MAX_ELEMENT_COUNT)
    count = _element_count(shape)
    _require_bounded_integer("element_start", element_start, minimum=0, maximum=MAX_ELEMENT_COUNT)
    _require_bounded_integer("element_end", element_end, minimum=0, maximum=MAX_ELEMENT_COUNT)
    if element_start >= element_end or element_end > count:
        raise PlacementError("chunk identity has an invalid half-open element range")

    identity: dict[str, JSONValue] = {
        "dtype": dtype,
        "element_end": element_end,
        "element_start": element_start,
        "model_schema_sha256": model_schema_sha256,
        "parameter_name": parameter_name,
        "parameter_shape": list(shape),
        "schema_version": schema_version,
    }
    return canonical_sha256(identity)


def build_chunk_registry(
    parameters: Sequence[tuple[str, Sequence[int]]],
    *,
    model_schema_sha256: str,
    chunk_elements: int = DEFAULT_CHUNK_ELEMENTS,
    dtype: str = F32LE_DTYPE,
    schema_version: int = CHUNK_SCHEMA_VERSION,
) -> tuple[ChunkSpec, ...]:
    """Build ordinal-sorted chunks from explicit model parameter order."""

    _validate_digest("model_schema_sha256", model_schema_sha256)
    _require_bounded_integer("chunk_elements", chunk_elements, minimum=1, maximum=MAX_ELEMENT_COUNT)
    _require_bounded_integer("schema_version", schema_version, minimum=1, maximum=MAX_ELEMENT_COUNT)
    if dtype != F32LE_DTYPE:
        raise PlacementError(f"dtype must be {F32LE_DTYPE!r} in v0.1")

    chunks: list[ChunkSpec] = []
    seen_names: set[str] = set()
    for parameter in parameters:
        if not isinstance(parameter, tuple) or len(parameter) != 2:
            raise PlacementError("each parameter must be an exact (name, shape) tuple")
        parameter_name, parameter_shape = parameter
        _validate_parameter_name(parameter_name)
        if parameter_name in seen_names:
            raise PlacementError(f"duplicate parameter name: {parameter_name!r}")
        seen_names.add(parameter_name)
        shape = _validated_shape(parameter_shape)
        count = _element_count(shape)
        required_chunks = (count + chunk_elements - 1) // chunk_elements
        if len(chunks) + required_chunks > MAX_CHUNK_COUNT:
            raise PlacementError(
                f"chunk registry exceeds the v0.1 limit of {MAX_CHUNK_COUNT} chunks"
            )
        start = 0
        while start < count:
            end = min(start + chunk_elements, count)
            chunks.append(
                ChunkSpec(
                    ordinal=len(chunks),
                    parameter_name=parameter_name,
                    parameter_shape=shape,
                    dtype=dtype,
                    element_start=start,
                    element_end=end,
                    chunk_id=chunk_id_for(
                        model_schema_sha256=model_schema_sha256,
                        parameter_name=parameter_name,
                        parameter_shape=shape,
                        dtype=dtype,
                        element_start=start,
                        element_end=end,
                        schema_version=schema_version,
                    ),
                )
            )
            start = end

    registry = tuple(chunks)
    validate_chunk_registry(
        registry,
        model_schema_sha256=model_schema_sha256,
        chunk_elements=chunk_elements,
        schema_version=schema_version,
    )
    return registry


def validate_chunk_registry(
    chunks: Sequence[ChunkSpec],
    *,
    model_schema_sha256: str,
    chunk_elements: int = DEFAULT_CHUNK_ELEMENTS,
    schema_version: int = CHUNK_SCHEMA_VERSION,
) -> None:
    """Reject gaps, duplicates, reordered chunks, bad sizes, and identity drift."""

    _validate_digest("model_schema_sha256", model_schema_sha256)
    _require_bounded_integer("chunk_elements", chunk_elements, minimum=1, maximum=MAX_ELEMENT_COUNT)
    _require_bounded_integer("schema_version", schema_version, minimum=1, maximum=MAX_ELEMENT_COUNT)
    if len(chunks) > MAX_CHUNK_COUNT:
        raise PlacementError(f"chunk registry exceeds the v0.1 limit of {MAX_CHUNK_COUNT} chunks")
    seen_ids: set[str] = set()
    completed_parameters: set[str] = set()
    previous: ChunkSpec | None = None

    for expected_ordinal, chunk in enumerate(chunks):
        if not isinstance(chunk, ChunkSpec):
            raise PlacementError("chunk registry entries must be ChunkSpec values")
        if chunk.ordinal != expected_ordinal:
            raise PlacementError("chunk ordinals must be contiguous and start at zero")
        if chunk.chunk_id in seen_ids:
            raise PlacementError("chunk registry contains a duplicate chunk_id")
        seen_ids.add(chunk.chunk_id)
        expected_id = chunk_id_for(
            model_schema_sha256=model_schema_sha256,
            parameter_name=chunk.parameter_name,
            parameter_shape=chunk.parameter_shape,
            dtype=chunk.dtype,
            element_start=chunk.element_start,
            element_end=chunk.element_end,
            schema_version=schema_version,
        )
        if chunk.chunk_id != expected_id:
            raise PlacementError("chunk_id does not bind the declared chunk identity")
        if chunk.element_end - chunk.element_start > chunk_elements:
            raise PlacementError("chunk exceeds the configured fixed chunk size")

        if previous is None or previous.parameter_name != chunk.parameter_name:
            if previous is not None:
                if previous.element_end != _element_count(previous.parameter_shape):
                    raise PlacementError("the previous parameter has incomplete chunk coverage")
                completed_parameters.add(previous.parameter_name)
            if chunk.parameter_name in completed_parameters:
                raise PlacementError("a parameter appears in multiple non-contiguous groups")
            if chunk.element_start != 0:
                raise PlacementError("the first chunk of a parameter must start at zero")
        else:
            if chunk.parameter_shape != previous.parameter_shape or chunk.dtype != previous.dtype:
                raise PlacementError("all chunks of a parameter must share shape and dtype")
            if previous.element_end != chunk.element_start:
                raise PlacementError("parameter chunks contain a gap or overlap")
            if previous.element_end - previous.element_start != chunk_elements:
                raise PlacementError(
                    "only the final parameter chunk may be shorter than chunk size"
                )
        previous = chunk

    if previous is not None and previous.element_end != _element_count(previous.parameter_shape):
        raise PlacementError("the final parameter has incomplete chunk coverage")


def balanced_ownership(chunk_count: int, world_size: int) -> tuple[OwnershipRange, ...]:
    """Return the unique deterministic balanced contiguous partition."""

    _require_bounded_integer("chunk_count", chunk_count, minimum=0, maximum=MAX_ELEMENT_COUNT)
    _require_bounded_integer("world_size", world_size, minimum=1, maximum=MAX_WORLD_SIZE)
    base, extra = divmod(chunk_count, world_size)
    start = 0
    ranges: list[OwnershipRange] = []
    for rank in range(world_size):
        count = base + (1 if rank < extra else 0)
        end = start + count
        ranges.append(OwnershipRange(rank=rank, start=start, end=end))
        start = end
    result = tuple(ranges)
    validate_ownership(result, chunk_count=chunk_count, world_size=world_size)
    return result


def validate_ownership(
    ownership: Sequence[OwnershipRange], *, chunk_count: int, world_size: int
) -> None:
    """Prove exact coverage and reject every non-canonical owner partition."""

    _require_bounded_integer("chunk_count", chunk_count, minimum=0, maximum=MAX_ELEMENT_COUNT)
    _require_bounded_integer("world_size", world_size, minimum=1, maximum=MAX_WORLD_SIZE)
    if len(ownership) != world_size:
        raise PlacementError("ownership must contain exactly one range per rank")

    base, extra = divmod(chunk_count, world_size)
    expected_start = 0
    counts: list[int] = []
    for rank, owner_range in enumerate(ownership):
        if not isinstance(owner_range, OwnershipRange):
            raise PlacementError("ownership entries must be OwnershipRange values")
        expected_count = base + (1 if rank < extra else 0)
        expected_end = expected_start + expected_count
        if owner_range.rank != rank:
            raise PlacementError("ownership ranks must be unique, ordered, and start at zero")
        if owner_range.start != expected_start:
            raise PlacementError("ownership contains a gap, overlap, or reordered range")
        if owner_range.end != expected_end:
            raise PlacementError("ownership is not the canonical balanced partition")
        counts.append(owner_range.count)
        expected_start = expected_end

    if ownership[0].start != 0 or ownership[-1].end != chunk_count:
        raise PlacementError("ownership does not cover the complete chunk registry")
    if max(counts) - min(counts) > 1:
        raise PlacementError("ownership is not balanced")


def owner_for_ordinal(ordinal: int, ownership: Sequence[OwnershipRange]) -> int:
    """Resolve one chunk ordinal after validating the complete placement."""

    if not ownership:
        raise PlacementError("ownership must contain at least one rank")
    final_range = ownership[-1]
    if not isinstance(final_range, OwnershipRange):
        raise PlacementError("ownership entries must be OwnershipRange values")
    chunk_count = final_range.end
    validate_ownership(ownership, chunk_count=chunk_count, world_size=len(ownership))
    _require_bounded_integer("ordinal", ordinal, minimum=0, maximum=max(0, chunk_count - 1))
    if ordinal >= chunk_count:
        raise PlacementError("ordinal is outside the owned chunk range")
    for owner_range in ownership:
        if owner_range.start <= ordinal < owner_range.end:
            return owner_range.rank
    raise PlacementError("ordinal has no owner")


__all__ = [
    "CHUNK_SCHEMA_VERSION",
    "DEFAULT_CHUNK_ELEMENTS",
    "F32LE_DTYPE",
    "MAX_CHUNK_COUNT",
    "MAX_ELEMENT_COUNT",
    "MAX_WORLD_SIZE",
    "ChunkSpec",
    "OwnershipRange",
    "PlacementError",
    "balanced_ownership",
    "build_chunk_registry",
    "chunk_id_for",
    "owner_for_ordinal",
    "validate_chunk_registry",
    "validate_ownership",
]
