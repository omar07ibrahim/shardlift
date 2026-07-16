from __future__ import annotations

import hashlib
import json
from typing import cast

import pytest

from shardlift.canonical import (
    CanonicalJSONError,
    JSONValue,
    canonical_sha256,
    decode_canonical_json,
    encode_canonical_json,
    sha256_hex,
)


def test_encoding_is_sorted_compact_utf8_and_round_trips() -> None:
    value: JSONValue = {"z": [True, None, 1.5], "é": "雪", "a": {"b": -2}}

    encoded = encode_canonical_json(value)

    assert encoded == b'{"a":{"b":-2},"z":[true,null,1.5],"\xc3\xa9":"\xe9\x9b\xaa"}'
    assert decode_canonical_json(encoded) == value


@pytest.mark.parametrize(
    "data",
    [
        b'{"a":1, "b":2}',
        b'{"b":2,"a":1}',
        b'{"a":1}\n',
        b'{"a":"\\u0062"}',
        b'"\\/"',
        b"\xef\xbb\xbf{}",
    ],
)
def test_decoder_rejects_valid_but_noncanonical_json(data: bytes) -> None:
    with pytest.raises(CanonicalJSONError, match=r"not canonical|not valid"):
        decode_canonical_json(data)


@pytest.mark.parametrize(
    "data",
    [
        b'{"a":1,"a":2}',
        b'{"a":1,"\\u0061":2}',
        b'{"outer":{"x":1,"x":2}}',
    ],
)
def test_decoder_rejects_duplicate_keys_before_dict_collapse(data: bytes) -> None:
    with pytest.raises(CanonicalJSONError, match="duplicate"):
        decode_canonical_json(data)


@pytest.mark.parametrize("data", [b"NaN", b"Infinity", b"-Infinity", b"1e999"])
def test_decoder_rejects_nonfinite_numbers(data: bytes) -> None:
    with pytest.raises(CanonicalJSONError):
        decode_canonical_json(data)


def test_byte_limits_are_exact_for_encoding_and_checked_before_decode() -> None:
    value: JSONValue = {"key": "value"}
    encoded = encode_canonical_json(value)

    assert encode_canonical_json(value, max_bytes=len(encoded)) == encoded
    assert decode_canonical_json(encoded, max_bytes=len(encoded)) == value
    with pytest.raises(CanonicalJSONError, match="maximum encoded size"):
        encode_canonical_json(value, max_bytes=len(encoded) - 1)
    with pytest.raises(CanonicalJSONError, match="maximum encoded size"):
        decode_canonical_json(encoded, max_bytes=len(encoded) - 1)


def test_depth_and_item_limits_are_enforced_on_both_paths() -> None:
    value: JSONValue = {"a": [{"b": 1}]}
    encoded = encode_canonical_json(value)

    with pytest.raises(CanonicalJSONError, match="maximum depth"):
        encode_canonical_json(value, max_depth=2)
    with pytest.raises(CanonicalJSONError, match="maximum depth"):
        decode_canonical_json(encoded, max_depth=2)
    with pytest.raises(CanonicalJSONError, match="item count"):
        encode_canonical_json(value, max_items=2)
    with pytest.raises(CanonicalJSONError, match="item count"):
        decode_canonical_json(encoded, max_items=2)


def test_encoder_rejects_cycles_foreign_types_keys_and_surrogates() -> None:
    cycle: list[JSONValue] = []
    cycle.append(cycle)
    with pytest.raises(CanonicalJSONError, match="cyclic"):
        encode_canonical_json(cycle)
    with pytest.raises(CanonicalJSONError, match="unsupported"):
        encode_canonical_json(cast(JSONValue, (1, 2)))
    with pytest.raises(CanonicalJSONError, match="keys"):
        encode_canonical_json(cast(JSONValue, {1: "value"}))
    with pytest.raises(CanonicalJSONError, match="Unicode"):
        encode_canonical_json("\ud800")

    class IntegerSubclass(int):
        pass

    with pytest.raises(CanonicalJSONError, match="unsupported"):
        encode_canonical_json(cast(JSONValue, IntegerSubclass(1)))


def test_encoder_rejects_nonfinite_float_and_surrogate_key() -> None:
    with pytest.raises(CanonicalJSONError, match="non-finite"):
        encode_canonical_json(float("nan"))
    with pytest.raises(CanonicalJSONError, match="object keys"):
        encode_canonical_json({"\ud800": None})


def test_list_item_limit_and_shared_noncyclic_container() -> None:
    with pytest.raises(CanonicalJSONError, match="item count"):
        encode_canonical_json([1, 2], max_items=1)

    shared: list[JSONValue] = [1]
    value: JSONValue = [shared, shared]
    assert decode_canonical_json(encode_canonical_json(value)) == value


def test_encoder_wraps_integer_conversion_limit_as_canonical_error() -> None:
    huge_integer = 10**9_999
    with pytest.raises(CanonicalJSONError, match="cannot be encoded"):
        encode_canonical_json(huge_integer, max_bytes=20_000)


@pytest.mark.parametrize(
    ("keyword", "value"),
    [
        ("max_bytes", 0),
        ("max_bytes", True),
        ("max_depth", -1),
        ("max_depth", False),
        ("max_items", -1),
    ],
)
def test_invalid_limits_are_rejected(keyword: str, value: int) -> None:
    with pytest.raises(ValueError):
        encode_canonical_json(None, **{keyword: value})


def test_decoder_requires_exact_bytes_and_valid_utf8() -> None:
    with pytest.raises(TypeError, match="bytes"):
        decode_canonical_json(cast(bytes, bytearray(b"null")))
    with pytest.raises(CanonicalJSONError, match="not valid"):
        decode_canonical_json(b'"\xff"')


def test_sha256_helpers_bind_exact_canonical_bytes() -> None:
    value: JSONValue = {"schema": 1, "value": [3, 2, 1]}
    encoded = b'{"schema":1,"value":[3,2,1]}'
    expected = hashlib.sha256(encoded).hexdigest()

    assert encode_canonical_json(value) == encoded
    assert sha256_hex(encoded) == expected
    assert canonical_sha256(value) == expected
    assert len(expected) == 64
    assert expected == expected.lower()

    with pytest.raises(TypeError, match="bytes"):
        sha256_hex(cast(bytes, bytearray(encoded)))


def test_decoder_rejects_extreme_integer_tokens_cleanly() -> None:
    oversized_integer = b"1" * 10_000
    with pytest.raises(CanonicalJSONError, match="not valid"):
        decode_canonical_json(oversized_integer, max_bytes=len(oversized_integer))


def test_independent_standard_library_decode_sees_only_json_primitives() -> None:
    value: JSONValue = {"nested": [0, -0.0, "text", False]}
    encoded = encode_canonical_json(value)

    assert json.loads(encoded) == value
