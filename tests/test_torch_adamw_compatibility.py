from __future__ import annotations

import struct
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Final, Literal, TypeAlias, cast

import pytest
import torch

from shardlift.adamw import AdamWHyperparameters, scalar_adamw_oracle
from shardlift.placement import ChunkSpec
from shardlift.tensor_runtime import (
    ChunkPayload,
    FashionMLP,
    TensorAdamWChunkState,
    TensorRegistry,
    adamw_owner_update,
    configure_deterministic_torch,
    tensor_from_f32le,
    tensor_to_f32le,
)

pytestmark = pytest.mark.ml

_PINNED_TORCH_VERSION: Final = "2.13.0+cpu"
_MODEL_SEED: Final = 20_260_717
_PRIME_CHUNK_ELEMENTS: Final = 17
_COMPARISON_STEPS: Final = frozenset((1, 2, 17))

# PyTorch's single-tensor AdamW uses in-place lerp/addcmul/addcdiv kernels. ShardLift
# instead rounds every named expression in RFC 0001 section 3.3 to FP32. The two
# implementations are mathematically equivalent but are deliberately not required
# to be bitwise identical. Compatibility requires both this relative/absolute bound
# and a small FP32 ULP distance on the exact pinned CPU runtime.
_RELATIVE_TOLERANCE: Final = 2e-6
_MAX_ULP_DISTANCE: Final = 16

_ComponentName: TypeAlias = Literal["parameter", "first_moment", "second_moment"]
_COMPONENT_NAMES: Final[tuple[_ComponentName, ...]] = (
    "parameter",
    "first_moment",
    "second_moment",
)
_ABSOLUTE_TOLERANCE: Final[dict[_ComponentName, float]] = {
    "parameter": 2e-7,
    "first_moment": 2e-9,
    "second_moment": 5e-11,
}

_ScalarTriple: TypeAlias = tuple[float, float, float]
_ScalarChunk: TypeAlias = tuple[_ScalarTriple, ...]
_ScalarState: TypeAlias = tuple[_ScalarChunk, ...]
_TensorComponents: TypeAlias = tuple[torch.Tensor, torch.Tensor, torch.Tensor]


@dataclass(frozen=True, slots=True)
class _CompatibilityCase:
    registry: TensorRegistry
    chunks: tuple[ChunkSpec, ...]
    initial_parameters: tuple[torch.Tensor, ...]


@pytest.fixture(scope="module", autouse=True)
def deterministic_pinned_cpu_runtime() -> Iterator[None]:
    configure_deterministic_torch(_MODEL_SEED)
    assert str(torch.__version__) == _PINNED_TORCH_VERSION
    assert torch.get_num_threads() == 1
    assert torch.get_num_interop_threads() == 1
    assert torch.are_deterministic_algorithms_enabled()
    assert not torch.is_deterministic_algorithms_warn_only_enabled()
    assert torch.cuda.is_available() is False
    yield


@pytest.fixture(scope="module")
def compatibility_case() -> _CompatibilityCase:
    registry = TensorRegistry.from_model(
        FashionMLP(seed=_MODEL_SEED),
        chunk_elements=_PRIME_CHUNK_ELEMENTS,
    )

    def chunks_for(parameter_name: str) -> tuple[ChunkSpec, ...]:
        return tuple(chunk for chunk in registry.chunks if chunk.parameter_name == parameter_name)

    fc1_weight = chunks_for("fc1.weight")
    fc1_bias = chunks_for("fc1.bias")
    fc2_weight = chunks_for("fc2.weight")
    fc2_bias = chunks_for("fc2.bias")
    chunks = (
        fc1_weight[0],
        fc1_weight[-1],
        fc1_bias[-1],
        fc2_weight[-1],
        fc2_bias[-1],
    )
    lengths = tuple(chunk.element_end - chunk.element_start for chunk in chunks)
    assert lengths == (17, 1, 9, 5, 10)
    assert tuple(chunk.ordinal for chunk in chunks) == tuple(
        sorted(chunk.ordinal for chunk in chunks)
    )

    initial_parameters = tuple(
        _initial_parameter(chunk_index, length) for chunk_index, length in enumerate(lengths)
    )
    return _CompatibilityCase(
        registry=registry,
        chunks=chunks,
        initial_parameters=initial_parameters,
    )


def _initial_parameter(chunk_index: int, length: int) -> torch.Tensor:
    values = [
        (-1.0 if (chunk_index + index) % 2 else 1.0)
        * (0.125 + ((chunk_index * 7 + index) % 13) / 32.0)
        for index in range(length)
    ]
    return torch.tensor(values, dtype=torch.float32, device="cpu")


def _gradient(step: int, chunk_index: int, length: int) -> torch.Tensor:
    values: list[float] = []
    for index in range(length):
        code = step * 11 + chunk_index * 7 + index
        if code % 6 == 0:
            values.append(0.0)
        else:
            sign = -1.0 if code % 2 else 1.0
            values.append(sign * (1 + code % 9) / 64.0)
    return torch.tensor(values, dtype=torch.float32, device="cpu")


def _initial_production_state(case: _CompatibilityCase) -> tuple[TensorAdamWChunkState, ...]:
    result: list[TensorAdamWChunkState] = []
    for chunk, parameter in zip(case.chunks, case.initial_parameters, strict=True):
        encoded = tensor_to_f32le(parameter)
        zeros = bytes(len(encoded))
        result.append(
            TensorAdamWChunkState(
                chunk_id=chunk.chunk_id,
                parameter=encoded,
                first_moment=zeros,
                second_moment=zeros,
                step=0,
            )
        )
    return tuple(result)


def _initial_scalar_state(parameters: Sequence[torch.Tensor]) -> _ScalarState:
    result: list[_ScalarChunk] = []
    for parameter in parameters:
        values = cast(list[float], parameter.tolist())
        result.append(tuple((value, 0.0, 0.0) for value in values))
    return tuple(result)


def _advance_scalar_state(
    state: _ScalarState,
    gradients: tuple[torch.Tensor, ...],
    hyperparameters: AdamWHyperparameters,
    *,
    step: int,
) -> _ScalarState:
    result: list[_ScalarChunk] = []
    for chunk, gradient in zip(state, gradients, strict=True):
        gradient_values = cast(list[float], gradient.tolist())
        result.append(
            tuple(
                scalar_adamw_oracle(
                    parameter,
                    gradient_value,
                    first_moment,
                    second_moment,
                    step=step,
                    hyperparameters=hyperparameters,
                )
                for (parameter, first_moment, second_moment), gradient_value in zip(
                    chunk,
                    gradient_values,
                    strict=True,
                )
            )
        )
    return tuple(result)


def _production_components(state: TensorAdamWChunkState) -> _TensorComponents:
    shape = (len(state.parameter) // 4,)
    return (
        tensor_from_f32le(state.parameter, shape),
        tensor_from_f32le(state.first_moment, shape),
        tensor_from_f32le(state.second_moment, shape),
    )


def _torch_components(
    optimizer: torch.optim.AdamW,
    parameter: torch.nn.Parameter,
    *,
    expected_step: int,
) -> _TensorComponents:
    state = optimizer.state[parameter]
    raw_step = state["step"]
    first_moment = state["exp_avg"]
    second_moment = state["exp_avg_sq"]
    assert isinstance(raw_step, torch.Tensor)
    assert isinstance(first_moment, torch.Tensor)
    assert isinstance(second_moment, torch.Tensor)
    assert int(raw_step.item()) == expected_step
    return (
        parameter.detach().clone(),
        first_moment.detach().clone(),
        second_moment.detach().clone(),
    )


def _scalar_components(state: _ScalarChunk) -> _TensorComponents:
    return (
        torch.tensor([item[0] for item in state], dtype=torch.float32, device="cpu"),
        torch.tensor([item[1] for item in state], dtype=torch.float32, device="cpu"),
        torch.tensor([item[2] for item in state], dtype=torch.float32, device="cpu"),
    )


def _ordered_f32(value: float) -> int:
    if value == 0.0:
        return 1 << 31
    bits = int(struct.unpack("<I", struct.pack("<f", value))[0])
    if bits & (1 << 31):
        return (~bits) & 0xFFFF_FFFF
    return bits | (1 << 31)


def _maximum_ulp_distance(actual: torch.Tensor, expected: torch.Tensor) -> int:
    actual_values = cast(list[float], actual.reshape(-1).tolist())
    expected_values = cast(list[float], expected.reshape(-1).tolist())
    return max(
        abs(_ordered_f32(left) - _ordered_f32(right))
        for left, right in zip(actual_values, expected_values, strict=True)
    )


def _assert_compatible(
    actual: torch.Tensor,
    expected: torch.Tensor,
    *,
    component: _ComponentName,
) -> None:
    assert actual.dtype is torch.float32
    assert expected.dtype is torch.float32
    assert actual.device.type == expected.device.type == "cpu"
    assert actual.shape == expected.shape
    torch.testing.assert_close(
        actual,
        expected,
        rtol=_RELATIVE_TOLERANCE,
        atol=_ABSOLUTE_TOLERANCE[component],
        equal_nan=False,
    )
    assert _maximum_ulp_distance(actual, expected) <= _MAX_ULP_DISTANCE


def _assert_optimizer_configuration(
    optimizer: torch.optim.AdamW,
    hyperparameters: AdamWHyperparameters,
) -> None:
    assert len(optimizer.param_groups) == 1
    group = optimizer.param_groups[0]
    assert group["lr"] == hyperparameters.learning_rate
    assert group["betas"] == (hyperparameters.beta1, hyperparameters.beta2)
    assert group["eps"] == hyperparameters.epsilon
    assert group["weight_decay"] == hyperparameters.weight_decay
    assert group["amsgrad"] is False
    assert group["maximize"] is False
    assert group["foreach"] is False
    assert group["capturable"] is False
    assert group["differentiable"] is False
    assert group["fused"] is False


@pytest.mark.parametrize(
    "weight_decay",
    (0.0, 1e-2),
    ids=("zero-weight-decay", "contract-weight-decay"),
)
def test_production_adamw_matches_pinned_torch_and_independent_scalar_oracle(
    compatibility_case: _CompatibilityCase,
    weight_decay: float,
) -> None:
    case = compatibility_case
    hyperparameters = AdamWHyperparameters(weight_decay=weight_decay)
    production_state = _initial_production_state(case)
    scalar_state = _initial_scalar_state(case.initial_parameters)
    torch_parameters = tuple(
        torch.nn.Parameter(parameter.clone(), requires_grad=True)
        for parameter in case.initial_parameters
    )
    optimizer = torch.optim.AdamW(
        torch_parameters,
        lr=hyperparameters.learning_rate,
        betas=(hyperparameters.beta1, hyperparameters.beta2),
        eps=hyperparameters.epsilon,
        weight_decay=hyperparameters.weight_decay,
        amsgrad=False,
        maximize=False,
        foreach=False,
        capturable=False,
        differentiable=False,
        fused=False,
    )
    _assert_optimizer_configuration(optimizer, hyperparameters)

    for step in range(1, max(_COMPARISON_STEPS) + 1):
        gradients = tuple(
            _gradient(step, chunk_index, parameter.numel())
            for chunk_index, parameter in enumerate(case.initial_parameters)
        )
        gradient_values = [
            value for gradient in gradients for value in cast(list[float], gradient.tolist())
        ]
        assert any(value == 0.0 for value in gradient_values)
        assert any(value > 0.0 for value in gradient_values)
        assert any(value < 0.0 for value in gradient_values)

        production_state = adamw_owner_update(
            production_state,
            tuple(
                ChunkPayload(chunk.chunk_id, tensor_to_f32le(gradient))
                for chunk, gradient in zip(case.chunks, gradients, strict=True)
            ),
            case.registry,
            hyperparameters,
            expected_step=step,
        )
        scalar_state = _advance_scalar_state(
            scalar_state,
            gradients,
            hyperparameters,
            step=step,
        )
        for parameter, gradient in zip(torch_parameters, gradients, strict=True):
            parameter.grad = gradient.clone()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        if step == 1:
            for initial, gradient, state in zip(
                case.initial_parameters,
                gradients,
                production_state,
                strict=True,
            ):
                actual = _production_components(state)[0]
                zero_mask = gradient == 0.0
                if weight_decay == 0.0:
                    assert torch.equal(actual[zero_mask], initial[zero_mask])
                else:
                    assert bool((actual[zero_mask].abs() < initial[zero_mask].abs()).all().item())

        if step not in _COMPARISON_STEPS:
            continue
        for production, scalar, torch_parameter in zip(
            production_state,
            scalar_state,
            torch_parameters,
            strict=True,
        ):
            assert production.step == step
            production_components = _production_components(production)
            reference_components = _torch_components(
                optimizer,
                torch_parameter,
                expected_step=step,
            )
            oracle_components = _scalar_components(scalar)
            for component, actual, reference, oracle in zip(
                _COMPONENT_NAMES,
                production_components,
                reference_components,
                oracle_components,
                strict=True,
            ):
                _assert_compatible(actual, reference, component=component)
                _assert_compatible(oracle, reference, component=component)
