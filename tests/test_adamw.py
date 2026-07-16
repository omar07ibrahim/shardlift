from __future__ import annotations

import math
import struct
from array import array
from collections.abc import Iterator, Sequence
from dataclasses import FrozenInstanceError
from typing import cast

import pytest

from shardlift import adamw as adamw_module
from shardlift.adamw import (
    AdamWChunkState,
    AdamWHyperparameters,
    adamw_update,
    adamw_update_scalar,
    canonical_state_digest_input,
    scalar_adamw_oracle,
)
from shardlift.canonical import canonical_sha256

_F32 = struct.Struct(">f")
_CHUNK_ID = "43" * 32
_REL_TOLERANCE = 3e-5
_ABS_TOLERANCE = 2e-7


def _f32(value: float) -> float:
    return float(_F32.unpack(_F32.pack(value))[0])


def _logical_ranges(length: int) -> list[tuple[int, int]]:
    widths = (1, 3, 2, 5)
    ranges: list[tuple[int, int]] = []
    start = 0
    width_index = 0
    while start < length:
        end = min(length, start + widths[width_index % len(widths)])
        ranges.append((start, end))
        start = end
        width_index += 1
    return ranges


def _owner_ranges(chunk_count: int, world_size: int) -> Iterator[range]:
    base, remainder = divmod(chunk_count, world_size)
    start = 0
    for rank in range(world_size):
        count = base + (1 if rank < remainder else 0)
        yield range(start, start + count)
        start += count


def _gradient(step: int, index: int) -> float:
    sign = -1.0 if (step + index) % 2 else 1.0
    if (step * 5 + index) % 11 == 0:
        return 0.0
    return sign * (0.015625 + ((step * 13 + index * 7) % 29) / 32.0)


def _assign(instance: object, field: str, value: object) -> None:
    setattr(instance, field, value)


@pytest.mark.parametrize("world_size", [1, 2, 3, 4])
@pytest.mark.parametrize("length", [1, 2, 3, 5, 7, 11, 16, 17, 31, 32, 33])
@pytest.mark.parametrize("steps", [1, 2, 17])
def test_logical_partitions_match_independent_scalar_oracle(
    world_size: int,
    length: int,
    steps: int,
) -> None:
    hyperparameters = AdamWHyperparameters()
    initial_parameter = [_f32(((index % 9) - 4) / 8.0) for index in range(length)]
    ranges = _logical_ranges(length)
    chunks = [
        AdamWChunkState(
            initial_parameter[start:end],
            [0.0] * (end - start),
            [0.0] * (end - start),
        )
        for start, end in ranges
    ]
    oracle = [(float(value), 0.0, 0.0) for value in initial_parameter]

    for step in range(1, steps + 1):
        gradients = [_gradient(step, index) for index in range(length)]
        next_chunks = chunks.copy()
        for owned_ordinals in _owner_ranges(len(chunks), world_size):
            for ordinal in owned_ordinals:
                start, end = ranges[ordinal]
                next_chunks[ordinal] = adamw_update(
                    chunks[ordinal],
                    array("f", gradients[start:end]),
                    hyperparameters,
                )
        chunks = next_chunks
        oracle = [
            scalar_adamw_oracle(
                parameter,
                gradients[index],
                first_moment,
                second_moment,
                step=step,
                hyperparameters=hyperparameters,
            )
            for index, (parameter, first_moment, second_moment) in enumerate(oracle)
        ]

    actual_parameter = [value for chunk in chunks for value in chunk.parameter]
    actual_first = [value for chunk in chunks for value in chunk.first_moment]
    actual_second = [value for chunk in chunks for value in chunk.second_moment]
    for actual_values, oracle_index in (
        (actual_parameter, 0),
        (actual_first, 1),
        (actual_second, 2),
    ):
        assert len(actual_values) == length
        for actual, expected in zip(actual_values, oracle, strict=True):
            assert math.isclose(
                actual,
                expected[oracle_index],
                rel_tol=_REL_TOLERANCE,
                abs_tol=_ABS_TOLERANCE,
            )
    assert all(chunk.step == steps for chunk in chunks)


def test_vector_and_scalar_production_paths_are_identical() -> None:
    hyperparameters = AdamWHyperparameters()
    state = AdamWChunkState(array("f", [0.25, -0.75]), [0.0, 0.125], [0.0, 0.25], 1)
    gradient = array("d", [0.5, -0.25])

    updated = adamw_update(state, gradient, hyperparameters)
    expected = [
        adamw_update_scalar(
            state.parameter[index],
            gradient[index],
            state.first_moment[index],
            state.second_moment[index],
            step=2,
            hyperparameters=hyperparameters,
        )
        for index in range(2)
    ]

    assert updated.parameter == tuple(value[0] for value in expected)
    assert updated.first_moment == tuple(value[1] for value in expected)
    assert updated.second_moment == tuple(value[2] for value in expected)
    assert updated.step == 2


def test_zero_gradient_still_applies_decoupled_weight_decay() -> None:
    hyperparameters = AdamWHyperparameters(weight_decay=0.25)
    state = AdamWChunkState([2.0, -4.0], [0.0, 0.0], [0.0, 0.0])

    updated = adamw_update(state, [0.0, 0.0], hyperparameters)

    assert updated.first_moment == (0.0, 0.0)
    assert updated.second_moment == (0.0, 0.0)
    for before, after in zip(state.parameter, updated.parameter, strict=True):
        expected, _, _ = scalar_adamw_oracle(
            before,
            0.0,
            0.0,
            0.0,
            step=1,
            hyperparameters=hyperparameters,
        )
        assert after == pytest.approx(expected, rel=_REL_TOLERANCE, abs=_ABS_TOLERANCE)
        assert abs(after) < abs(before)
    assert state.parameter == (2.0, -4.0)
    assert state.step == 0


def test_zero_weight_decay_does_not_decay_a_zero_gradient_parameter() -> None:
    state = AdamWChunkState([2.0], [0.0], [0.0])
    updated = adamw_update(state, [0.0], AdamWHyperparameters(weight_decay=0.0))
    assert updated.parameter == state.parameter
    assert updated.first_moment == (0.0,)
    assert updated.second_moment == (0.0,)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("learning_rate", 0.0),
        ("learning_rate", math.inf),
        ("learning_rate", math.nan),
        ("beta1", -0.1),
        ("beta1", 1.0),
        ("beta2", -0.1),
        ("beta2", 1.0),
        ("epsilon", 0.0),
        ("epsilon", math.inf),
        ("weight_decay", -0.1),
        ("weight_decay", math.nan),
    ],
)
def test_hyperparameters_reject_invalid_values(field: str, value: float) -> None:
    values = {
        "learning_rate": 1e-3,
        "beta1": 0.9,
        "beta2": 0.999,
        "epsilon": 1e-8,
        "weight_decay": 1e-2,
    }
    values[field] = value
    with pytest.raises(ValueError):
        AdamWHyperparameters(**values)


def test_hyperparameters_reject_boolean_and_non_numeric_fields() -> None:
    with pytest.raises(TypeError):
        AdamWHyperparameters(learning_rate=True)
    with pytest.raises(TypeError):
        AdamWHyperparameters(epsilon="1e-8")  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("learning_rate", math.ldexp(1.0, -150), "learning_rate.*underflow"),
        ("beta1", 1.0 - math.ldexp(1.0, -25), "beta1.*less than one"),
        ("beta2", 1.0 - math.ldexp(1.0, -25), "beta2.*less than one"),
        ("epsilon", math.ldexp(1.0, -150), "epsilon.*underflow"),
        ("weight_decay", math.ldexp(1.0, -150), "weight_decay.*underflow"),
    ],
)
def test_hyperparameters_reject_values_that_are_not_operational_in_float32(
    field: str,
    value: float,
    message: str,
) -> None:
    values = {
        "learning_rate": 1e-3,
        "beta1": 0.9,
        "beta2": 0.999,
        "epsilon": 1e-8,
        "weight_decay": 1e-2,
    }
    values[field] = value
    with pytest.raises(ValueError, match=message):
        AdamWHyperparameters(**values)


@pytest.mark.parametrize(
    ("parameter", "first", "second", "step", "error"),
    [
        ([1.0], [], [0.0], 0, ValueError),
        ([1.0], [0.0], [], 0, ValueError),
        ([math.nan], [0.0], [0.0], 0, ValueError),
        ([1.0], [math.inf], [0.0], 0, ValueError),
        ([1.0], [0.0], [-0.1], 0, ValueError),
        ([1.0], [0.0], [-1e-50], 0, ValueError),
        ([1.0], [0.0], [0.0], -1, ValueError),
        ([1.0], [0.0], [0.0], True, TypeError),
        ([1.0], [0.0], [0.0], 1 << 63, ValueError),
    ],
)
def test_chunk_state_rejects_invalid_input(
    parameter: Sequence[float],
    first: Sequence[float],
    second: Sequence[float],
    step: int,
    error: type[Exception],
) -> None:
    with pytest.raises(error):
        AdamWChunkState(parameter, first, second, step)


def test_update_validates_the_whole_gradient_before_returning_state() -> None:
    state = AdamWChunkState([1.0, 2.0], [0.0, 0.0], [0.0, 0.0])
    snapshot = (state.parameter, state.first_moment, state.second_moment, state.step)

    with pytest.raises(ValueError, match="length"):
        adamw_update(state, [0.25], AdamWHyperparameters())
    with pytest.raises(ValueError, match="finite"):
        adamw_update(state, [0.25, math.nan], AdamWHyperparameters())
    with pytest.raises(ValueError, match="finite"):
        adamw_update(state, [math.inf, 0.25], AdamWHyperparameters())

    assert (state.parameter, state.first_moment, state.second_moment, state.step) == snapshot


def test_oversized_integer_is_rejected_as_non_finite_input() -> None:
    with pytest.raises(ValueError, match="finite"):
        AdamWChunkState([10**1000], [0.0], [0.0])


def test_float32_input_overflow_is_rejected_before_state_creation() -> None:
    with pytest.raises(ValueError, match="representable"):
        AdamWChunkState([3.5e38], [0.0], [0.0])


@pytest.mark.parametrize(
    "values",
    [
        cast(Sequence[float], "not-a-numeric-sequence"),
        cast(Sequence[float], 1.0),
    ],
)
def test_non_numeric_vector_container_is_rejected(values: Sequence[float]) -> None:
    with pytest.raises(TypeError, match="numeric sequence"):
        AdamWChunkState(values, [], [])


def test_state_and_hyperparameters_are_immutable() -> None:
    state = AdamWChunkState([1.0], [0.0], [0.0])
    hyperparameters = AdamWHyperparameters()
    with pytest.raises(FrozenInstanceError):
        _assign(state, "step", 2)
    with pytest.raises(FrozenInstanceError):
        _assign(hyperparameters, "learning_rate", 2e-3)


def test_computed_float32_overflow_fails_closed() -> None:
    state = AdamWChunkState([3.0e38], [0.0], [0.0])
    with pytest.raises(FloatingPointError):
        adamw_update(
            state,
            [0.0],
            AdamWHyperparameters(learning_rate=3.0e38, weight_decay=3.0e38),
        )
    assert state.parameter == (_f32(3.0e38),)
    assert state.step == 0


class _NonFiniteUnpackStruct:
    def pack(self, value: float) -> bytes:
        return b"packed"

    def unpack(self, payload: bytes) -> tuple[float]:
        return (math.inf,)


def test_float32_helpers_reject_non_finite_rounding_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(adamw_module, "_F32", _NonFiniteUnpackStruct())
    with pytest.raises(ValueError, match="representable"):
        adamw_module._input_f32(1.0, name="value")
    with pytest.raises(FloatingPointError, match="overflowed"):
        adamw_module._computed_f32(1.0, operation="test")


def test_computed_float32_rejects_non_finite_value_before_encoding() -> None:
    with pytest.raises(FloatingPointError, match="non-finite"):
        adamw_module._computed_f32(math.inf, operation="test")


def test_internal_numerical_invariant_guards_fail_closed() -> None:
    hyperparameters = AdamWHyperparameters()
    with pytest.raises(FloatingPointError, match="correction became negative"):
        adamw_module._production_component(
            0.0,
            0.0,
            0.0,
            -1.0,
            step=1,
            hyperparameters=hyperparameters,
        )

    zero_epsilon = AdamWHyperparameters()
    object.__setattr__(zero_epsilon, "epsilon", 0.0)
    with pytest.raises(FloatingPointError, match="denominator became zero"):
        adamw_module._production_component(
            0.0,
            0.0,
            0.0,
            0.0,
            step=1,
            hyperparameters=zero_epsilon,
        )


def test_public_update_entry_points_reject_wrong_objects_and_max_step() -> None:
    hyperparameters = AdamWHyperparameters()
    state = AdamWChunkState([1.0], [0.0], [0.0])
    wrong_hyperparameters = cast(AdamWHyperparameters, object())
    wrong_state = cast(AdamWChunkState, object())

    with pytest.raises(TypeError, match="hyperparameters"):
        adamw_update_scalar(
            1.0,
            0.0,
            0.0,
            0.0,
            step=1,
            hyperparameters=wrong_hyperparameters,
        )
    with pytest.raises(ValueError, match="non-negative"):
        adamw_update_scalar(
            1.0,
            0.0,
            0.0,
            -1e-50,
            step=1,
            hyperparameters=hyperparameters,
        )
    with pytest.raises(TypeError, match="state"):
        adamw_update(wrong_state, [0.0], hyperparameters)
    with pytest.raises(TypeError, match="hyperparameters"):
        adamw_update(state, [0.0], wrong_hyperparameters)
    with pytest.raises(ValueError, match="cannot advance"):
        adamw_update(
            AdamWChunkState([1.0], [0.0], [0.0], (1 << 63) - 1),
            [0.0],
            hyperparameters,
        )


def test_scalar_oracle_rejects_non_finite_and_invalid_step() -> None:
    hyperparameters = AdamWHyperparameters()
    with pytest.raises(ValueError, match="positive"):
        scalar_adamw_oracle(1.0, 0.0, 0.0, 0.0, step=0, hyperparameters=hyperparameters)
    with pytest.raises(ValueError, match="finite"):
        scalar_adamw_oracle(
            1.0,
            math.nan,
            0.0,
            0.0,
            step=1,
            hyperparameters=hyperparameters,
        )


def test_scalar_oracle_rejects_wrong_configuration_and_negative_second_moment() -> None:
    hyperparameters = AdamWHyperparameters()
    with pytest.raises(TypeError, match="hyperparameters"):
        scalar_adamw_oracle(
            1.0,
            0.0,
            0.0,
            0.0,
            step=1,
            hyperparameters=cast(AdamWHyperparameters, object()),
        )
    with pytest.raises(ValueError, match="non-negative"):
        scalar_adamw_oracle(
            1.0,
            0.0,
            0.0,
            -1.0,
            step=1,
            hyperparameters=hyperparameters,
        )


def test_scalar_oracle_fails_closed_on_non_finite_output() -> None:
    with pytest.raises(FloatingPointError, match="non-finite"):
        scalar_adamw_oracle(
            0.0,
            1e308,
            0.0,
            0.0,
            step=1,
            hyperparameters=AdamWHyperparameters(),
        )


def test_scalar_oracle_rejects_negative_moment_from_corrupt_configuration() -> None:
    corrupt_hyperparameters = AdamWHyperparameters()
    object.__setattr__(corrupt_hyperparameters, "beta2", 2.0)
    with pytest.raises(FloatingPointError, match="negative second moment"):
        scalar_adamw_oracle(
            0.0,
            1.0,
            0.0,
            0.0,
            step=1,
            hyperparameters=corrupt_hyperparameters,
        )


def test_canonical_digest_input_binds_every_state_component() -> None:
    hyperparameters = AdamWHyperparameters()
    state = AdamWChunkState([1.0, -0.0], [0.25, -0.5], [0.125, 0.75], 17)

    digest_input = canonical_state_digest_input(_CHUNK_ID, state, hyperparameters)

    assert digest_input["domain"] == "shardlift.adamw.chunk-state"
    assert digest_input["schema_version"] == 1
    assert digest_input["chunk_id"] == _CHUNK_ID
    assert digest_input["step"] == 17
    assert digest_input["hyperparameters"] == hyperparameters.canonical_digest_input()
    assert digest_input["element_count"] == 2
    assert digest_input["parameter_bytes"] == "3f80000080000000"
    assert digest_input["first_moment_bytes"] == "3e800000bf000000"
    assert digest_input["second_moment_bytes"] == "3e0000003f400000"

    changed = AdamWChunkState([1.0, 0.0], [0.25, -0.5], [0.125, 0.75], 17)
    assert canonical_state_digest_input(_CHUNK_ID, changed, hyperparameters) != digest_input

    digest = canonical_sha256(digest_input)
    variants = [
        canonical_state_digest_input("44" * 32, state, hyperparameters),
        canonical_state_digest_input(
            _CHUNK_ID,
            AdamWChunkState([1.0, -0.0], [0.5, -0.5], [0.125, 0.75], 17),
            hyperparameters,
        ),
        canonical_state_digest_input(
            _CHUNK_ID,
            AdamWChunkState([1.0, -0.0], [0.25, -0.5], [0.25, 0.75], 17),
            hyperparameters,
        ),
        canonical_state_digest_input(
            _CHUNK_ID,
            AdamWChunkState([1.0, -0.0], [0.25, -0.5], [0.125, 0.75], 16),
            hyperparameters,
        ),
        canonical_state_digest_input(
            _CHUNK_ID,
            state,
            AdamWHyperparameters(weight_decay=0.0),
        ),
    ]
    assert all(canonical_sha256(variant) != digest for variant in variants)


@pytest.mark.parametrize("chunk_id", ["", "a" * 63, "A" * 64, "g" * 64])
def test_canonical_digest_input_rejects_noncanonical_chunk_id(chunk_id: str) -> None:
    with pytest.raises(ValueError):
        canonical_state_digest_input(
            chunk_id,
            AdamWChunkState([], [], []),
            AdamWHyperparameters(),
        )


def test_canonical_digest_input_rejects_wrong_object_types() -> None:
    state = AdamWChunkState([], [], [])
    hyperparameters = AdamWHyperparameters()
    with pytest.raises(TypeError, match="chunk_id"):
        canonical_state_digest_input(cast(str, b"43" * 32), state, hyperparameters)
    with pytest.raises(TypeError, match="state"):
        canonical_state_digest_input(
            _CHUNK_ID,
            cast(AdamWChunkState, object()),
            hyperparameters,
        )
    with pytest.raises(TypeError, match="hyperparameters"):
        canonical_state_digest_input(
            _CHUNK_ID,
            state,
            cast(AdamWHyperparameters, object()),
        )


def test_canonical_digest_input_encodes_empty_state_unambiguously() -> None:
    digest_input = canonical_state_digest_input(
        _CHUNK_ID,
        AdamWChunkState([], [], []),
        AdamWHyperparameters(),
    )
    assert digest_input["element_count"] == 0
    assert digest_input["parameter_bytes"] == ""
    assert digest_input["first_moment_bytes"] == ""
    assert digest_input["second_moment_bytes"] == ""
