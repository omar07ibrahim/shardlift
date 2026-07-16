"""Deterministic, torch-free AdamW updates for logical optimizer chunks.

The production kernel deliberately rounds every tensor-like arithmetic result to
IEEE-754 binary32.  Python scalars used as optimizer configuration remain
binary64, matching the distinction between host-side hyperparameters and FP32
chunk state.  Inputs are validated in full before an update is evaluated and an
update always returns a new immutable state.
"""

from __future__ import annotations

import math
import struct
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

from shardlift.canonical import JSONValue

_F32: Final[struct.Struct] = struct.Struct(">f")
_MAX_STEP: Final[int] = (1 << 63) - 1
_HEX_DIGITS: Final[frozenset[str]] = frozenset("0123456789abcdef")


def _finite_float(value: float, *, name: str) -> float:
    if type(value) is not int and type(value) is not float:
        raise TypeError(f"{name} must be an int or float, not {type(value).__name__}")
    try:
        converted = float(value)
    except OverflowError as error:
        raise ValueError(f"{name} must be finite") from error
    if not math.isfinite(converted):
        raise ValueError(f"{name} must be finite")
    return converted


def _input_f32(value: float, *, name: str) -> float:
    converted = _finite_float(value, name=name)
    try:
        encoded = _F32.pack(converted)
    except OverflowError as error:
        raise ValueError(f"{name} must be representable as finite float32") from error
    rounded = float(_F32.unpack(encoded)[0])
    if not math.isfinite(rounded):
        raise ValueError(f"{name} must be representable as finite float32")
    return rounded


def _computed_f32(value: float, *, operation: str) -> float:
    if not math.isfinite(value):
        raise FloatingPointError(f"AdamW {operation} produced a non-finite value")
    try:
        encoded = _F32.pack(value)
    except OverflowError as error:
        raise FloatingPointError(f"AdamW {operation} overflowed float32") from error
    rounded = float(_F32.unpack(encoded)[0])
    if not math.isfinite(rounded):
        raise FloatingPointError(f"AdamW {operation} overflowed float32")
    return rounded


def _validated_step(step: int, *, allow_zero: bool) -> int:
    if isinstance(step, bool) or not isinstance(step, int):
        raise TypeError("step must be an int")
    minimum = 0 if allow_zero else 1
    if step < minimum or step > _MAX_STEP:
        qualifier = "non-negative" if allow_zero else "positive"
        raise ValueError(f"step must be a {qualifier} signed 64-bit integer")
    return step


def _validated_vector(
    values: Sequence[float],
    *,
    name: str,
    non_negative: bool = False,
) -> tuple[float, ...]:
    if isinstance(values, (str, bytes, bytearray)) or not isinstance(values, Sequence):
        raise TypeError(f"{name} must be a numeric sequence")
    validated: list[float] = []
    for index, value in enumerate(values):
        item_name = f"{name}[{index}]"
        converted = _finite_float(value, name=item_name)
        if non_negative and converted < 0.0:
            raise ValueError(f"{item_name} must be non-negative")
        validated.append(_input_f32(converted, name=item_name))
    return tuple(validated)


@dataclass(frozen=True, slots=True)
class AdamWHyperparameters:
    """Validated AdamW host-side scalar configuration.

    Values are retained as Python floats for canonical configuration identity.
    Validation additionally proves that coefficients needed by the FP32 kernel
    do not overflow, underflow to an unusable zero, or round a beta to one.
    """

    learning_rate: float = 1e-3
    beta1: float = 0.9
    beta2: float = 0.999
    epsilon: float = 1e-8
    weight_decay: float = 1e-2

    def __post_init__(self) -> None:
        learning_rate = _finite_float(self.learning_rate, name="learning_rate")
        beta1 = _finite_float(self.beta1, name="beta1")
        beta2 = _finite_float(self.beta2, name="beta2")
        epsilon = _finite_float(self.epsilon, name="epsilon")
        weight_decay = _finite_float(self.weight_decay, name="weight_decay")

        if learning_rate <= 0.0:
            raise ValueError("learning_rate must be greater than zero")
        if not 0.0 <= beta1 < 1.0:
            raise ValueError("beta1 must be in [0, 1)")
        if not 0.0 <= beta2 < 1.0:
            raise ValueError("beta2 must be in [0, 1)")
        if epsilon <= 0.0:
            raise ValueError("epsilon must be greater than zero")
        if weight_decay < 0.0:
            raise ValueError("weight_decay must be non-negative")

        learning_rate_f32 = _input_f32(learning_rate, name="learning_rate")
        beta1_f32 = _input_f32(beta1, name="beta1")
        beta2_f32 = _input_f32(beta2, name="beta2")
        epsilon_f32 = _input_f32(epsilon, name="epsilon")
        weight_decay_f32 = _input_f32(weight_decay, name="weight_decay")
        if learning_rate_f32 == 0.0:
            raise ValueError("learning_rate must not underflow to zero in float32")
        if beta1_f32 == 1.0:
            raise ValueError("beta1 must remain less than one in float32")
        if beta2_f32 == 1.0:
            raise ValueError("beta2 must remain less than one in float32")
        if epsilon_f32 == 0.0:
            raise ValueError("epsilon must not underflow to zero in float32")
        if weight_decay > 0.0 and weight_decay_f32 == 0.0:
            raise ValueError("positive weight_decay must not underflow to zero in float32")

        object.__setattr__(self, "learning_rate", learning_rate)
        object.__setattr__(self, "beta1", beta1)
        object.__setattr__(self, "beta2", beta2)
        object.__setattr__(self, "epsilon", epsilon)
        object.__setattr__(self, "weight_decay", weight_decay)

    def canonical_digest_input(self) -> dict[str, JSONValue]:
        """Return exact, JSON-compatible configuration input for a digest."""
        return {
            "learning_rate_binary64": self.learning_rate.hex(),
            "beta1_binary64": self.beta1.hex(),
            "beta2_binary64": self.beta2.hex(),
            "epsilon_binary64": self.epsilon.hex(),
            "weight_decay_binary64": self.weight_decay.hex(),
        }


@dataclass(frozen=True, slots=True, init=False)
class AdamWChunkState:
    """Immutable FP32 parameter and AdamW-moment state for one logical chunk."""

    parameter: tuple[float, ...]
    first_moment: tuple[float, ...]
    second_moment: tuple[float, ...]
    step: int

    def __init__(
        self,
        parameter: Sequence[float],
        first_moment: Sequence[float],
        second_moment: Sequence[float],
        step: int = 0,
    ) -> None:
        validated_parameter = _validated_vector(parameter, name="parameter")
        validated_first = _validated_vector(first_moment, name="first_moment")
        validated_second = _validated_vector(
            second_moment,
            name="second_moment",
            non_negative=True,
        )
        validated_step = _validated_step(step, allow_zero=True)

        expected_length = len(validated_parameter)
        if len(validated_first) != expected_length or len(validated_second) != expected_length:
            raise ValueError("parameter, first_moment, and second_moment lengths must match")
        object.__setattr__(self, "parameter", validated_parameter)
        object.__setattr__(self, "first_moment", validated_first)
        object.__setattr__(self, "second_moment", validated_second)
        object.__setattr__(self, "step", validated_step)


def _production_component(
    parameter: float,
    gradient: float,
    first_moment: float,
    second_moment: float,
    *,
    step: int,
    hyperparameters: AdamWHyperparameters,
) -> tuple[float, float, float]:
    learning_rate = hyperparameters.learning_rate
    beta1 = hyperparameters.beta1
    beta2 = hyperparameters.beta2

    decay_coefficient = _computed_f32(
        learning_rate * hyperparameters.weight_decay,
        operation="decay coefficient",
    )
    decay = _computed_f32(decay_coefficient * parameter, operation="parameter decay")
    decayed_parameter = _computed_f32(parameter - decay, operation="parameter decay")

    retained_first = _computed_f32(beta1 * first_moment, operation="first moment")
    gradient_first = _computed_f32((1.0 - beta1) * gradient, operation="first moment")
    next_first = _computed_f32(retained_first + gradient_first, operation="first moment")

    gradient_square = _computed_f32(gradient * gradient, operation="gradient square")
    retained_second = _computed_f32(beta2 * second_moment, operation="second moment")
    gradient_second = _computed_f32(
        (1.0 - beta2) * gradient_square,
        operation="second moment",
    )
    next_second = _computed_f32(retained_second + gradient_second, operation="second moment")

    first_correction = 1.0 - beta1**step
    second_correction = 1.0 - beta2**step
    corrected_first = _computed_f32(next_first / first_correction, operation="first correction")
    corrected_second = _computed_f32(
        next_second / second_correction,
        operation="second correction",
    )
    if corrected_second < 0.0:
        raise FloatingPointError("AdamW second moment correction became negative")
    root_second = _computed_f32(math.sqrt(corrected_second), operation="second moment root")
    denominator = _computed_f32(
        root_second + hyperparameters.epsilon,
        operation="update denominator",
    )
    if denominator == 0.0:
        raise FloatingPointError("AdamW update denominator became zero")
    numerator = _computed_f32(learning_rate * corrected_first, operation="update numerator")
    update = _computed_f32(numerator / denominator, operation="parameter update")
    next_parameter = _computed_f32(decayed_parameter - update, operation="parameter update")
    return next_parameter, next_first, next_second


def adamw_update_scalar(
    parameter: float,
    gradient: float,
    first_moment: float,
    second_moment: float,
    *,
    step: int,
    hyperparameters: AdamWHyperparameters,
) -> tuple[float, float, float]:
    """Apply the production FP32 AdamW kernel to one scalar state element."""
    if not isinstance(hyperparameters, AdamWHyperparameters):
        raise TypeError("hyperparameters must be AdamWHyperparameters")
    validated_step = _validated_step(step, allow_zero=False)
    validated_parameter = _input_f32(parameter, name="parameter")
    validated_gradient = _input_f32(gradient, name="gradient")
    validated_first = _input_f32(first_moment, name="first_moment")
    raw_second = _finite_float(second_moment, name="second_moment")
    if raw_second < 0.0:
        raise ValueError("second_moment must be non-negative")
    validated_second = _input_f32(raw_second, name="second_moment")
    return _production_component(
        validated_parameter,
        validated_gradient,
        validated_first,
        validated_second,
        step=validated_step,
        hyperparameters=hyperparameters,
    )


def adamw_update(
    state: AdamWChunkState,
    gradient: Sequence[float],
    hyperparameters: AdamWHyperparameters,
) -> AdamWChunkState:
    """Return one atomically updated logical chunk without mutating its inputs."""
    if not isinstance(state, AdamWChunkState):
        raise TypeError("state must be AdamWChunkState")
    if not isinstance(hyperparameters, AdamWHyperparameters):
        raise TypeError("hyperparameters must be AdamWHyperparameters")
    if state.step == _MAX_STEP:
        raise ValueError("step cannot advance beyond the signed 64-bit range")

    validated_gradient = _validated_vector(gradient, name="gradient")
    if len(validated_gradient) != len(state.parameter):
        raise ValueError("gradient length must match the logical chunk length")
    next_step = state.step + 1

    parameter: list[float] = []
    first_moment: list[float] = []
    second_moment: list[float] = []
    for values in zip(
        state.parameter,
        validated_gradient,
        state.first_moment,
        state.second_moment,
        strict=True,
    ):
        updated_parameter, updated_first, updated_second = _production_component(
            *values,
            step=next_step,
            hyperparameters=hyperparameters,
        )
        parameter.append(updated_parameter)
        first_moment.append(updated_first)
        second_moment.append(updated_second)

    return AdamWChunkState(parameter, first_moment, second_moment, next_step)


def scalar_adamw_oracle(
    parameter: float,
    gradient: float,
    first_moment: float,
    second_moment: float,
    *,
    step: int,
    hyperparameters: AdamWHyperparameters,
) -> tuple[float, float, float]:
    """Evaluate AdamW independently in binary64 for differential tests.

    This uses an incremental moment form and a combined bias-adjusted step size,
    rather than calling or mirroring the production binary32 component kernel.
    """
    if not isinstance(hyperparameters, AdamWHyperparameters):
        raise TypeError("hyperparameters must be AdamWHyperparameters")
    validated_step = _validated_step(step, allow_zero=False)
    validated_parameter = _finite_float(parameter, name="parameter")
    validated_gradient = _finite_float(gradient, name="gradient")
    validated_first = _finite_float(first_moment, name="first_moment")
    validated_second = _finite_float(second_moment, name="second_moment")
    if validated_second < 0.0:
        raise ValueError("second_moment must be non-negative")

    beta1_gap = 1.0 - hyperparameters.beta1
    beta2_gap = 1.0 - hyperparameters.beta2
    next_first = validated_first + beta1_gap * (validated_gradient - validated_first)
    gradient_square = validated_gradient * validated_gradient
    next_second = validated_second + beta2_gap * (gradient_square - validated_second)
    decayed_parameter = validated_parameter * (
        1.0 - hyperparameters.learning_rate * hyperparameters.weight_decay
    )
    first_bias = 1.0 - hyperparameters.beta1**validated_step
    second_bias = 1.0 - hyperparameters.beta2**validated_step
    denominator = math.sqrt(next_second / second_bias) + hyperparameters.epsilon
    step_size = hyperparameters.learning_rate / first_bias
    next_parameter = decayed_parameter - step_size * next_first / denominator

    outputs = (next_parameter, next_first, next_second)
    if not all(math.isfinite(value) for value in outputs):
        raise FloatingPointError("scalar AdamW oracle produced a non-finite value")
    if next_second < 0.0:
        raise FloatingPointError("scalar AdamW oracle produced a negative second moment")
    return outputs


def canonical_state_digest_input(
    chunk_id: str,
    state: AdamWChunkState,
    hyperparameters: AdamWHyperparameters,
) -> dict[str, JSONValue]:
    """Bind logical identity, configuration, step, and exact FP32 state bytes."""
    if not isinstance(chunk_id, str):
        raise TypeError("chunk_id must be a string")
    if len(chunk_id) != 64 or not set(chunk_id) <= _HEX_DIGITS:
        raise ValueError("chunk_id must be 64 lowercase hexadecimal characters")
    if not isinstance(state, AdamWChunkState):
        raise TypeError("state must be AdamWChunkState")
    if not isinstance(hyperparameters, AdamWHyperparameters):
        raise TypeError("hyperparameters must be AdamWHyperparameters")

    def packed_hex(values: tuple[float, ...]) -> str:
        return b"".join(_F32.pack(value) for value in values).hex()

    return {
        "domain": "shardlift.adamw.chunk-state",
        "schema_version": 1,
        "chunk_id": chunk_id,
        "step": state.step,
        "hyperparameters": hyperparameters.canonical_digest_input(),
        "dtype": "float32",
        "byte_order": "big",
        "element_count": len(state.parameter),
        "parameter_bytes": packed_hex(state.parameter),
        "first_moment_bytes": packed_hex(state.first_moment),
        "second_moment_bytes": packed_hex(state.second_moment),
    }


__all__ = [
    "AdamWChunkState",
    "AdamWHyperparameters",
    "adamw_update",
    "adamw_update_scalar",
    "canonical_state_digest_input",
    "scalar_adamw_oracle",
]
