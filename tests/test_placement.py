from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import replace
from typing import cast

import pytest

from shardlift.placement import (
    DEFAULT_CHUNK_ELEMENTS,
    MAX_CHUNK_COUNT,
    MAX_ELEMENT_COUNT,
    ChunkSpec,
    OwnershipRange,
    PlacementError,
    balanced_ownership,
    build_chunk_registry,
    chunk_id_for,
    owner_for_ordinal,
    validate_chunk_registry,
    validate_ownership,
)

MODEL_SCHEMA_SHA256 = "ab" * 32


def _chunk(
    ordinal: int,
    parameter_name: str,
    parameter_shape: tuple[int, ...],
    element_start: int,
    element_end: int,
) -> ChunkSpec:
    return ChunkSpec(
        ordinal=ordinal,
        parameter_name=parameter_name,
        parameter_shape=parameter_shape,
        element_start=element_start,
        element_end=element_end,
        chunk_id=chunk_id_for(
            model_schema_sha256=MODEL_SCHEMA_SHA256,
            parameter_name=parameter_name,
            parameter_shape=parameter_shape,
            element_start=element_start,
            element_end=element_end,
        ),
    )


def test_registry_uses_explicit_parameter_order_and_fixed_chunks() -> None:
    registry = build_chunk_registry(
        [("large.weight", (2, 4097)), ("scalar", ()), ("empty", (0, 9))],
        model_schema_sha256=MODEL_SCHEMA_SHA256,
    )

    assert [chunk.ordinal for chunk in registry] == [0, 1, 2, 3]
    assert [chunk.parameter_name for chunk in registry] == [
        "large.weight",
        "large.weight",
        "large.weight",
        "scalar",
    ]
    assert [(chunk.element_start, chunk.element_end) for chunk in registry] == [
        (0, 4096),
        (4096, 8192),
        (8192, 8194),
        (0, 1),
    ]
    assert all(chunk.dtype == "f32le" for chunk in registry)
    assert len({chunk.chunk_id for chunk in registry}) == len(registry)
    validate_chunk_registry(registry, model_schema_sha256=MODEL_SCHEMA_SHA256)


def test_chunk_id_matches_independent_literal_encoding() -> None:
    canonical_identity = (
        b'{"dtype":"f32le","element_end":17,"element_start":0,'
        b'"model_schema_sha256":"' + MODEL_SCHEMA_SHA256.encode() + b'",'
        b'"parameter_name":"layer.weight","parameter_shape":[17],"schema_version":1}'
    )
    expected = hashlib.sha256(canonical_identity).hexdigest()

    assert (
        chunk_id_for(
            model_schema_sha256=MODEL_SCHEMA_SHA256,
            parameter_name="layer.weight",
            parameter_shape=(17,),
            element_start=0,
            element_end=17,
        )
        == expected
    )


def test_chunk_identity_excludes_rank_and_world_size() -> None:
    registry = build_chunk_registry(
        [("weight", (10_000,))], model_schema_sha256=MODEL_SCHEMA_SHA256
    )

    for world_size in (1, 2, 3, 4, 32):
        ownership = balanced_ownership(len(registry), world_size)
        assert tuple(chunk.chunk_id for chunk in registry) == tuple(
            registry[ordinal].chunk_id
            for owner_range in ownership
            for ordinal in range(owner_range.start, owner_range.end)
        )


@pytest.mark.parametrize(
    "parameters",
    [
        [("duplicate", (1,)), ("duplicate", (2,))],
        [("", (1,))],
        [("x", (-1,))],
        [("x", (MAX_ELEMENT_COUNT, 2))],
    ],
)
def test_registry_rejects_ambiguous_or_overflowing_parameter_schemas(
    parameters: list[tuple[str, tuple[int, ...]]],
) -> None:
    with pytest.raises(PlacementError):
        build_chunk_registry(parameters, model_schema_sha256=MODEL_SCHEMA_SHA256)


@pytest.mark.parametrize("chunk_elements", [0, -1, True, MAX_ELEMENT_COUNT + 1])
def test_registry_rejects_invalid_chunk_sizes(chunk_elements: int) -> None:
    with pytest.raises(PlacementError, match="chunk_elements"):
        build_chunk_registry(
            [("weight", (1,))],
            model_schema_sha256=MODEL_SCHEMA_SHA256,
            chunk_elements=chunk_elements,
        )


def test_zero_dimension_short_circuits_shape_product_without_order_dependence() -> None:
    assert (
        build_chunk_registry(
            [("empty", (MAX_ELEMENT_COUNT, 2, 0))],
            model_schema_sha256=MODEL_SCHEMA_SHA256,
        )
        == ()
    )


def test_registry_rejects_unbounded_chunk_materialization_before_looping() -> None:
    with pytest.raises(PlacementError, match="chunk registry exceeds"):
        build_chunk_registry(
            [("huge", (MAX_CHUNK_COUNT + 1,))],
            model_schema_sha256=MODEL_SCHEMA_SHA256,
            chunk_elements=1,
        )


def test_registry_validation_rejects_identity_range_and_ordinal_corruption() -> None:
    registry = build_chunk_registry(
        [("weight", (9,))], model_schema_sha256=MODEL_SCHEMA_SHA256, chunk_elements=4
    )
    corruptions: list[tuple[ChunkSpec, ...]] = [
        (replace(registry[0], chunk_id="00" * 32), *registry[1:]),
        (registry[0], replace(registry[1], ordinal=7), registry[2]),
        (registry[0], replace(registry[1], element_start=3), registry[2]),
        (registry[0], registry[1], replace(registry[2], parameter_shape=(10,))),
        (registry[0], registry[0], registry[2]),
    ]

    for corrupted in corruptions:
        with pytest.raises(PlacementError):
            validate_chunk_registry(
                corrupted,
                model_schema_sha256=MODEL_SCHEMA_SHA256,
                chunk_elements=4,
            )


@pytest.mark.parametrize(
    "malformed",
    [
        (_chunk(0, "a", (5,), 0, 5),),
        (_chunk(0, "a", (5,), 0, 4), _chunk(1, "b", (1,), 0, 1)),
        (
            _chunk(0, "a", (1,), 0, 1),
            _chunk(1, "b", (1,), 0, 1),
            _chunk(2, "a", (2,), 0, 2),
        ),
        (_chunk(0, "a", (5,), 1, 5),),
        (_chunk(0, "a", (4,), 0, 2), _chunk(1, "a", (5,), 2, 5)),
        (_chunk(0, "a", (5,), 0, 2), _chunk(1, "a", (5,), 3, 5)),
        (_chunk(0, "a", (5,), 0, 1), _chunk(1, "a", (5,), 1, 5)),
        (_chunk(0, "a", (5,), 0, 4),),
    ],
)
def test_registry_validation_rejects_each_structural_malformation(
    malformed: tuple[ChunkSpec, ...],
) -> None:
    with pytest.raises(PlacementError):
        validate_chunk_registry(
            malformed,
            model_schema_sha256=MODEL_SCHEMA_SHA256,
            chunk_elements=4,
        )


def test_registry_validation_rejects_duplicate_id_foreign_entry_and_count_cap() -> None:
    first = _chunk(0, "a", (5,), 0, 4)
    second = replace(_chunk(1, "a", (5,), 4, 5), chunk_id=first.chunk_id)
    with pytest.raises(PlacementError, match="duplicate chunk_id"):
        validate_chunk_registry(
            (first, second),
            model_schema_sha256=MODEL_SCHEMA_SHA256,
            chunk_elements=4,
        )
    with pytest.raises(PlacementError, match="ChunkSpec"):
        validate_chunk_registry(
            cast(Sequence[ChunkSpec], (object(),)),
            model_schema_sha256=MODEL_SCHEMA_SHA256,
        )
    with pytest.raises(PlacementError, match="chunk registry exceeds"):
        validate_chunk_registry(
            (first,) * (MAX_CHUNK_COUNT + 1),
            model_schema_sha256=MODEL_SCHEMA_SHA256,
        )


@pytest.mark.parametrize(
    "model_digest",
    ["ab", "AB" * 32, "zz" * 32],
)
def test_chunk_identity_rejects_noncanonical_model_digest(model_digest: str) -> None:
    with pytest.raises(PlacementError, match="lowercase SHA-256"):
        chunk_id_for(
            model_schema_sha256=model_digest,
            parameter_name="weight",
            parameter_shape=(1,),
            element_start=0,
            element_end=1,
        )


def test_chunk_identity_rejects_invalid_dtype_schema_range_and_shape() -> None:
    with pytest.raises(PlacementError, match="dtype"):
        chunk_id_for(
            model_schema_sha256=MODEL_SCHEMA_SHA256,
            parameter_name="weight",
            parameter_shape=(1,),
            element_start=0,
            element_end=1,
            dtype="float32",
        )
    with pytest.raises(PlacementError, match="schema_version"):
        chunk_id_for(
            model_schema_sha256=MODEL_SCHEMA_SHA256,
            parameter_name="weight",
            parameter_shape=(1,),
            element_start=0,
            element_end=1,
            schema_version=0,
        )
    with pytest.raises(PlacementError, match="range"):
        chunk_id_for(
            model_schema_sha256=MODEL_SCHEMA_SHA256,
            parameter_name="weight",
            parameter_shape=(1,),
            element_start=1,
            element_end=1,
        )
    with pytest.raises(PlacementError, match="parameter_shape"):
        chunk_id_for(
            model_schema_sha256=MODEL_SCHEMA_SHA256,
            parameter_name="weight",
            parameter_shape=cast(Sequence[int], "1"),
            element_start=0,
            element_end=1,
        )


def test_builder_rejects_unsupported_dtype_and_malformed_parameter_entry() -> None:
    with pytest.raises(PlacementError, match="dtype"):
        build_chunk_registry(
            [("weight", (1,))],
            model_schema_sha256=MODEL_SCHEMA_SHA256,
            dtype="float32",
        )
    with pytest.raises(PlacementError, match="exact"):
        build_chunk_registry(
            cast(Sequence[tuple[str, Sequence[int]]], [("weight",)]),
            model_schema_sha256=MODEL_SCHEMA_SHA256,
        )


def test_exhaustive_balanced_ownership_invariants() -> None:
    for chunk_count in range(258):
        for world_size in range(1, 33):
            ownership = balanced_ownership(chunk_count, world_size)
            counts = [owner_range.count for owner_range in ownership]

            assert ownership[0].start == 0
            assert ownership[-1].end == chunk_count
            assert all(
                ownership[rank].end == ownership[rank + 1].start for rank in range(world_size - 1)
            )
            assert sum(counts) == chunk_count
            assert max(counts) - min(counts) <= 1
            assert [owner_for_ordinal(ordinal, ownership) for ordinal in range(chunk_count)] == [
                owner_range.rank
                for owner_range in ownership
                for _ in range(owner_range.start, owner_range.end)
            ]
            validate_ownership(ownership, chunk_count=chunk_count, world_size=world_size)


def test_large_arithmetic_boundaries_do_not_overflow() -> None:
    ownership = balanced_ownership(MAX_ELEMENT_COUNT, 32)

    assert ownership[0].start == 0
    assert ownership[-1].end == MAX_ELEMENT_COUNT
    assert max(owner.count for owner in ownership) - min(owner.count for owner in ownership) <= 1
    assert owner_for_ordinal(MAX_ELEMENT_COUNT - 1, ownership) == 31


@pytest.mark.parametrize(
    "ownership",
    [
        (OwnershipRange(0, 0, 2), OwnershipRange(1, 3, 4)),
        (OwnershipRange(0, 0, 3), OwnershipRange(1, 2, 4)),
        (OwnershipRange(1, 0, 2), OwnershipRange(0, 2, 4)),
        (OwnershipRange(0, 0, 1), OwnershipRange(1, 1, 4)),
        (OwnershipRange(0, 0, 2), OwnershipRange(1, 2, 3)),
    ],
)
def test_malformed_ownership_is_rejected(
    ownership: tuple[OwnershipRange, OwnershipRange],
) -> None:
    with pytest.raises(PlacementError):
        validate_ownership(ownership, chunk_count=4, world_size=2)


def test_ownership_constructors_and_foreign_entries_fail_closed() -> None:
    with pytest.raises(PlacementError, match="start"):
        OwnershipRange(rank=0, start=2, end=1)
    with pytest.raises(PlacementError, match="exactly one"):
        validate_ownership((OwnershipRange(0, 0, 1),), chunk_count=2, world_size=2)
    with pytest.raises(PlacementError, match="OwnershipRange"):
        validate_ownership(
            cast(Sequence[OwnershipRange], (object(),)),
            chunk_count=1,
            world_size=1,
        )
    with pytest.raises(PlacementError, match="OwnershipRange"):
        owner_for_ordinal(0, cast(Sequence[OwnershipRange], (object(),)))


@pytest.mark.parametrize(
    ("chunk_count", "world_size"),
    [
        (-1, 1),
        (0, 0),
        (1, -1),
        (True, 1),
        (1, False),
        (MAX_ELEMENT_COUNT + 1, 1),
        (1, 4097),
    ],
)
def test_invalid_ownership_dimensions_are_rejected(chunk_count: int, world_size: int) -> None:
    with pytest.raises(PlacementError):
        balanced_ownership(chunk_count, world_size)


def test_owner_lookup_rejects_empty_out_of_range_and_malformed_placement() -> None:
    with pytest.raises(PlacementError, match="at least one"):
        owner_for_ordinal(0, ())
    with pytest.raises(PlacementError):
        owner_for_ordinal(0, balanced_ownership(0, 3))
    with pytest.raises(PlacementError):
        owner_for_ordinal(3, balanced_ownership(3, 2))
    with pytest.raises(PlacementError):
        owner_for_ordinal(
            0,
            (OwnershipRange(0, 0, 1), OwnershipRange(1, 2, 3)),
        )


def test_chunk_spec_is_immutable_and_requires_an_immutable_shape() -> None:
    registry = build_chunk_registry([("weight", (1,))], model_schema_sha256=MODEL_SCHEMA_SHA256)
    with pytest.raises(AttributeError):
        registry[0].ordinal = 1  # type: ignore[misc]
    with pytest.raises(PlacementError, match="immutable tuple"):
        ChunkSpec(
            ordinal=0,
            parameter_name="weight",
            parameter_shape=[1],  # type: ignore[arg-type]
            element_start=0,
            element_end=1,
            chunk_id="00" * 32,
        )


def test_chunk_spec_rejects_invalid_direct_fields() -> None:
    valid = _chunk(0, "weight", (2,), 0, 1)
    with pytest.raises(PlacementError, match="dtype"):
        replace(valid, dtype="float32")
    with pytest.raises(PlacementError, match="non-empty"):
        replace(valid, element_end=0)
    with pytest.raises(PlacementError, match="exceeds"):
        replace(valid, element_end=3)
    with pytest.raises(PlacementError, match="ordinal"):
        replace(valid, ordinal=True)
    with pytest.raises(PlacementError, match="Unicode"):
        replace(valid, parameter_name="\ud800")
    with pytest.raises(PlacementError, match="lowercase SHA-256"):
        replace(valid, chunk_id="AB" * 32)


def test_default_chunk_size_is_contractual() -> None:
    assert DEFAULT_CHUNK_ELEMENTS == 4096
