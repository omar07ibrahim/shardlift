"""Bounded canonical JSON and SHA-256 identity helpers.

ShardLift's canonical JSON profile is intentionally small: values must be
ordinary JSON primitives, object keys are sorted, UTF-8 is emitted directly,
and insignificant whitespace is forbidden.  Decoding is fail-closed: accepted
input must be byte-for-byte equal to its canonical re-encoding.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterator
from typing import NoReturn, TypeAlias, cast

JSONScalar: TypeAlias = None | bool | int | float | str
JSONValue: TypeAlias = JSONScalar | list["JSONValue"] | dict[str, "JSONValue"]

DEFAULT_MAX_CANONICAL_BYTES = 1 << 20
DEFAULT_MAX_CANONICAL_DEPTH = 64
DEFAULT_MAX_CANONICAL_ITEMS = 100_000


class CanonicalJSONError(ValueError):
    """Raised when a value is invalid or bytes are not canonical JSON."""


def _require_limit(name: str, value: int, *, allow_zero: bool) -> None:
    minimum = 0 if allow_zero else 1
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        qualifier = "non-negative" if allow_zero else "positive"
        raise ValueError(f"{name} must be a {qualifier} integer")


def _validate_limits(*, max_bytes: int, max_depth: int, max_items: int) -> None:
    _require_limit("max_bytes", max_bytes, allow_zero=False)
    _require_limit("max_depth", max_depth, allow_zero=True)
    _require_limit("max_items", max_items, allow_zero=True)


def _validate_value(value: object, *, max_depth: int, max_items: int) -> None:
    active_containers: set[int] = set()
    item_count = 0

    def visit(current: object, depth: int) -> None:
        nonlocal item_count
        if depth > max_depth:
            raise CanonicalJSONError(f"canonical JSON exceeds maximum depth {max_depth}")

        current_type = type(current)
        if current is None or current_type is bool or current_type is str:
            if current_type is str:
                string = cast(str, current)
                try:
                    string.encode("utf-8", errors="strict")
                except UnicodeEncodeError as error:
                    raise CanonicalJSONError(
                        "strings must contain valid Unicode scalars"
                    ) from error
            return
        if current_type is int:
            return
        if current_type is float:
            if not math.isfinite(cast(float, current)):
                raise CanonicalJSONError("non-finite floats are not canonical JSON")
            return

        if current_type is not list and current_type is not dict:
            raise CanonicalJSONError(
                f"unsupported canonical JSON value type: {type(current).__name__}"
            )

        identity = id(current)
        if identity in active_containers:
            raise CanonicalJSONError("cyclic containers are not canonical JSON")
        active_containers.add(identity)
        try:
            if current_type is list:
                sequence = cast(list[object], current)
                item_count += len(sequence)
                if item_count > max_items:
                    raise CanonicalJSONError(
                        f"canonical JSON exceeds maximum item count {max_items}"
                    )
                for child in sequence:
                    visit(child, depth + 1)
                return

            mapping = cast(dict[object, object], current)
            item_count += len(mapping)
            if item_count > max_items:
                raise CanonicalJSONError(f"canonical JSON exceeds maximum item count {max_items}")
            for key, child in mapping.items():
                if type(key) is not str:
                    raise CanonicalJSONError("canonical JSON object keys must be strings")
                try:
                    key.encode("utf-8", errors="strict")
                except UnicodeEncodeError as error:
                    raise CanonicalJSONError(
                        "object keys must contain valid Unicode scalars"
                    ) from error
                visit(child, depth + 1)
        finally:
            active_containers.remove(identity)

    visit(value, 0)


def _bounded_utf8_parts(parts: Iterator[str], *, max_bytes: int) -> bytes:
    encoded_parts: list[bytes] = []
    encoded_length = 0
    try:
        for part in parts:
            encoded = part.encode("utf-8", errors="strict")
            encoded_length += len(encoded)
            if encoded_length > max_bytes:
                raise CanonicalJSONError(
                    f"canonical JSON exceeds maximum encoded size {max_bytes} bytes"
                )
            encoded_parts.append(encoded)
    except (UnicodeEncodeError, ValueError, RecursionError) as error:
        if isinstance(error, CanonicalJSONError):
            raise
        raise CanonicalJSONError("value cannot be encoded as canonical JSON") from error
    return b"".join(encoded_parts)


def encode_canonical_json(
    value: JSONValue,
    *,
    max_bytes: int = DEFAULT_MAX_CANONICAL_BYTES,
    max_depth: int = DEFAULT_MAX_CANONICAL_DEPTH,
    max_items: int = DEFAULT_MAX_CANONICAL_ITEMS,
) -> bytes:
    """Encode a closed JSON value using ShardLift's bounded canonical profile."""

    _validate_limits(max_bytes=max_bytes, max_depth=max_depth, max_items=max_items)
    _validate_value(value, max_depth=max_depth, max_items=max_items)
    encoder = json.JSONEncoder(
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return _bounded_utf8_parts(encoder.iterencode(value), max_bytes=max_bytes)


def _reject_constant(token: str) -> NoReturn:
    raise CanonicalJSONError(f"non-finite JSON number is forbidden: {token}")


def _reject_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise CanonicalJSONError(f"duplicate canonical JSON object key: {key!r}")
        result[key] = value
    return result


def decode_canonical_json(
    data: bytes,
    *,
    max_bytes: int = DEFAULT_MAX_CANONICAL_BYTES,
    max_depth: int = DEFAULT_MAX_CANONICAL_DEPTH,
    max_items: int = DEFAULT_MAX_CANONICAL_ITEMS,
) -> JSONValue:
    """Decode canonical UTF-8 JSON, rejecting alternate spellings and duplicates."""

    _validate_limits(max_bytes=max_bytes, max_depth=max_depth, max_items=max_items)
    if not isinstance(data, bytes):
        raise TypeError("canonical JSON input must be bytes")
    if len(data) > max_bytes:
        raise CanonicalJSONError(f"canonical JSON exceeds maximum encoded size {max_bytes} bytes")
    try:
        text = data.decode("utf-8", errors="strict")
        decoded = json.loads(
            text,
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_constant,
        )
    except CanonicalJSONError:
        raise
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError, ValueError) as error:
        raise CanonicalJSONError("input is not valid bounded JSON") from error

    _validate_value(decoded, max_depth=max_depth, max_items=max_items)
    value = cast(JSONValue, decoded)
    canonical = encode_canonical_json(
        value,
        max_bytes=max_bytes,
        max_depth=max_depth,
        max_items=max_items,
    )
    if canonical != data:
        raise CanonicalJSONError("input is valid JSON but is not canonical")
    return value


def sha256_hex(data: bytes) -> str:
    """Return the lowercase SHA-256 digest of an exact byte string."""

    if not isinstance(data, bytes):
        raise TypeError("SHA-256 input must be bytes")
    return hashlib.sha256(data).hexdigest()


def canonical_sha256(
    value: JSONValue,
    *,
    max_bytes: int = DEFAULT_MAX_CANONICAL_BYTES,
    max_depth: int = DEFAULT_MAX_CANONICAL_DEPTH,
    max_items: int = DEFAULT_MAX_CANONICAL_ITEMS,
) -> str:
    """Hash the exact canonical JSON encoding of ``value``."""

    return sha256_hex(
        encode_canonical_json(
            value,
            max_bytes=max_bytes,
            max_depth=max_depth,
            max_items=max_items,
        )
    )


__all__ = [
    "DEFAULT_MAX_CANONICAL_BYTES",
    "DEFAULT_MAX_CANONICAL_DEPTH",
    "DEFAULT_MAX_CANONICAL_ITEMS",
    "CanonicalJSONError",
    "JSONScalar",
    "JSONValue",
    "canonical_sha256",
    "decode_canonical_json",
    "encode_canonical_json",
    "sha256_hex",
]
