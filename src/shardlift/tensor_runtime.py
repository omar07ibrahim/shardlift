"""Optional PyTorch CPU runtime for the v0.1 Fashion-MNIST proof lane.

This module is deliberately outside the package root and is the only layer in
this file set that imports PyTorch.  Logical identities and optimizer contracts
remain owned by the torch-free core modules.
"""

from __future__ import annotations

import hashlib
import math
import struct
import sys
from array import array
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final, cast

import torch
from torch import nn
from torch.nn import functional as functional

from shardlift.adamw import AdamWHyperparameters
from shardlift.canonical import JSONValue, encode_canonical_json
from shardlift.placement import (
    DEFAULT_CHUNK_ELEMENTS,
    ChunkSpec,
    balanced_ownership,
    build_chunk_registry,
    validate_chunk_registry,
)

MODEL_SCHEMA_VERSION: Final = 1
INPUT_FEATURES: Final = 784
HIDDEN_FEATURES: Final = 128
OUTPUT_FEATURES: Final = 10
SLOT_SIZE: Final = 8
LOGICAL_SLOT_COUNT: Final = 12
MAX_TENSOR_ELEMENTS: Final = 1 << 28
MAX_STEP: Final = (1 << 63) - 1

_U64: Final = struct.Struct(">Q")
_HEX_DIGITS: Final = frozenset("0123456789abcdef")
_PARAMETER_SCHEMA: Final = (
    ("fc1.weight", (HIDDEN_FEATURES, INPUT_FEATURES)),
    ("fc1.bias", (HIDDEN_FEATURES,)),
    ("fc2.weight", (OUTPUT_FEATURES, HIDDEN_FEATURES)),
    ("fc2.bias", (OUTPUT_FEATURES,)),
)


class TensorRuntimeError(ValueError):
    """Raised when an ML-lane tensor or logical binding is unsafe."""


def _require_integer(name: str, value: int, *, minimum: int, maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TensorRuntimeError(f"{name} must be an integer")
    if value < minimum or value > maximum:
        raise TensorRuntimeError(f"{name} must be in [{minimum}, {maximum}]")
    return value


def _require_digest(name: str, value: str) -> str:
    if not isinstance(value, str) or len(value) != 64 or not set(value) <= _HEX_DIGITS:
        raise TensorRuntimeError(f"{name} must be a lowercase SHA-256 digest")
    return value


def _require_run_id(run_id: str) -> str:
    if not isinstance(run_id, str) or not run_id:
        raise TensorRuntimeError("run_id must be a non-empty string")
    try:
        encoded = run_id.encode("utf-8", errors="strict")
    except UnicodeEncodeError as error:
        raise TensorRuntimeError("run_id must contain valid Unicode scalars") from error
    if len(encoded) > 256:
        raise TensorRuntimeError("run_id exceeds the 256-byte UTF-8 limit")
    return run_id


def _validated_shape(shape: Sequence[int]) -> tuple[int, ...]:
    if isinstance(shape, (str, bytes, bytearray)) or not isinstance(shape, Sequence):
        raise TensorRuntimeError("shape must be a sequence of dimensions")
    result: list[int] = []
    count = 1
    for index, dimension in enumerate(shape):
        validated = _require_integer(
            f"shape[{index}]",
            dimension,
            minimum=0,
            maximum=MAX_TENSOR_ELEMENTS,
        )
        result.append(validated)
        if validated == 0:
            count = 0
        elif count != 0:
            if count > MAX_TENSOR_ELEMENTS // validated:
                raise TensorRuntimeError("shape exceeds the tensor element budget")
            count *= validated
    return tuple(result)


def _shape_element_count(shape: tuple[int, ...]) -> int:
    count = 1
    for dimension in shape:
        count *= dimension
    return count


def _runtime_sequence(value: object, *, name: str) -> tuple[object, ...]:
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, Sequence):
        raise TensorRuntimeError(f"{name} must be a sequence")
    return tuple(value)


def _set_backend_flag(backend: object, name: str, value: bool) -> None:
    setattr(backend, name, value)


def _is_strided_tensor(value: object) -> bool:
    return bool(getattr(value, "layout", None) == torch.strided)


def _is_unindexed_cpu_tensor(value: object) -> bool:
    device = getattr(value, "device", None)
    return bool(getattr(device, "type", None) == "cpu" and getattr(device, "index", 0) is None)


def _require_tensor(
    tensor: torch.Tensor,
    *,
    name: str,
    dtype: torch.dtype,
    shape: tuple[int, ...] | None = None,
    owning: bool,
    finite: bool,
) -> torch.Tensor:
    if not isinstance(tensor, torch.Tensor):
        raise TensorRuntimeError(f"{name} must be a torch.Tensor")
    if not _is_unindexed_cpu_tensor(tensor):
        raise TensorRuntimeError(f"{name} must be on the unindexed CPU device")
    if not _is_strided_tensor(tensor):
        raise TensorRuntimeError(f"{name} must have strided layout")
    if tensor.dtype is not dtype:
        raise TensorRuntimeError(f"{name} must have dtype {dtype}")
    if shape is not None and tuple(tensor.shape) != shape:
        raise TensorRuntimeError(f"{name} has the wrong shape")
    if not tensor.is_contiguous():
        raise TensorRuntimeError(f"{name} must be contiguous")
    if owning:
        if tensor._base is not None or tensor.storage_offset() != 0:
            raise TensorRuntimeError(f"{name} must not be a view or storage-offset alias")
        expected_bytes = tensor.numel() * tensor.element_size()
        if tensor.untyped_storage().nbytes() != expected_bytes:
            raise TensorRuntimeError(f"{name} storage must contain exactly its tensor bytes")
    if finite and tensor.numel() != 0 and not bool(torch.isfinite(tensor).all().item()):
        raise TensorRuntimeError(f"{name} must contain only finite values")
    return tensor


def _storage_identity(tensor: torch.Tensor) -> tuple[int, int]:
    storage = tensor.untyped_storage()
    return storage.data_ptr(), storage.nbytes()


def configure_deterministic_torch(seed: int = 0) -> None:
    """Configure the declared one-thread deterministic CPU execution lane."""
    validated_seed = _require_integer("seed", seed, minimum=0, maximum=(1 << 63) - 1)
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError as error:
            raise TensorRuntimeError(
                "PyTorch inter-op threads were initialized before deterministic configuration"
            ) from error
    torch.use_deterministic_algorithms(True, warn_only=False)
    _set_backend_flag(torch.backends.mkldnn, "deterministic", True)
    torch.manual_seed(validated_seed)


@dataclass(frozen=True, slots=True)
class ModelSpec:
    """The complete architecture identity for the v0.1 deterministic MLP."""

    schema_version: int = MODEL_SCHEMA_VERSION
    input_features: int = INPUT_FEATURES
    hidden_features: int = HIDDEN_FEATURES
    output_features: int = OUTPUT_FEATURES
    activation: str = "relu"
    dtype: str = "f32le"

    def __post_init__(self) -> None:
        expected = (
            MODEL_SCHEMA_VERSION,
            INPUT_FEATURES,
            HIDDEN_FEATURES,
            OUTPUT_FEATURES,
            "relu",
            "f32le",
        )
        actual = (
            self.schema_version,
            self.input_features,
            self.hidden_features,
            self.output_features,
            self.activation,
            self.dtype,
        )
        if actual != expected:
            raise TensorRuntimeError("ModelSpec must exactly match the frozen v0.1 architecture")

    @property
    def parameter_schema(self) -> tuple[tuple[str, tuple[int, ...]], ...]:
        """Return the explicit framework-independent parameter order and shapes."""
        return _PARAMETER_SCHEMA

    def canonical_digest_input(self) -> dict[str, JSONValue]:
        """Return the complete canonical model-schema identity."""
        parameters: list[JSONValue] = [
            {"name": name, "shape": list(shape)} for name, shape in self.parameter_schema
        ]
        return {
            "domain": "shardlift.model-spec",
            "schema_version": self.schema_version,
            "architecture": {
                "activation": self.activation,
                "hidden_features": self.hidden_features,
                "input_features": self.input_features,
                "output_features": self.output_features,
            },
            "dtype": self.dtype,
            "parameters": parameters,
        }

    @property
    def sha256(self) -> str:
        """Return the canonical SHA-256 model-schema digest."""
        return hashlib.sha256(encode_canonical_json(self.canonical_digest_input())).hexdigest()


class FashionMLP(nn.Module):
    """The exact ``784 -> 128 -> ReLU -> 10`` v0.1 model, without dropout."""

    fc1: nn.Linear
    fc2: nn.Linear

    def __init__(self, *, seed: int = 0) -> None:
        super().__init__()
        validated_seed = _require_integer("seed", seed, minimum=0, maximum=(1 << 63) - 1)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(validated_seed)
            self.fc1 = nn.Linear(INPUT_FEATURES, HIDDEN_FEATURES, bias=True, device="cpu")
            self.fc2 = nn.Linear(HIDDEN_FEATURES, OUTPUT_FEATURES, bias=True, device="cpu")

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Evaluate the fixed architecture."""
        return cast(torch.Tensor, self.fc2(torch.relu(self.fc1(inputs))))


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
class SlotGradients:
    """All stable logical gradient chunks produced by one eight-sample slot."""

    slot_index: int
    model_schema_sha256: str
    chunks: tuple[ChunkPayload, ...]
    loss: float

    def __post_init__(self) -> None:
        _require_integer(
            "slot_index",
            self.slot_index,
            minimum=0,
            maximum=LOGICAL_SLOT_COUNT - 1,
        )
        _require_digest("model_schema_sha256", self.model_schema_sha256)
        if not isinstance(self.chunks, tuple) or not all(
            isinstance(chunk, ChunkPayload) for chunk in self.chunks
        ):
            raise TensorRuntimeError("slot chunks must be an immutable tuple of ChunkPayload")
        if type(self.loss) is not float or not math.isfinite(self.loss):
            raise TensorRuntimeError("slot loss must be a finite float")


@dataclass(frozen=True, slots=True)
class TensorAdamWChunkState:
    """Immutable serialized p/m/v state for one logical owner chunk."""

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


@dataclass(frozen=True, slots=True)
class TensorRegistry:
    """Validated mapping from named model tensors to stable logical chunks."""

    model_spec: ModelSpec
    chunks: tuple[ChunkSpec, ...]
    chunk_elements: int

    def __post_init__(self) -> None:
        if not isinstance(self.model_spec, ModelSpec):
            raise TensorRuntimeError("model_spec must be ModelSpec")
        if not isinstance(self.chunks, tuple):
            raise TensorRuntimeError("chunks must be an immutable tuple")
        _require_integer(
            "chunk_elements",
            self.chunk_elements,
            minimum=1,
            maximum=MAX_TENSOR_ELEMENTS,
        )
        try:
            validate_chunk_registry(
                self.chunks,
                model_schema_sha256=self.model_spec.sha256,
                chunk_elements=self.chunk_elements,
            )
        except ValueError as error:
            raise TensorRuntimeError("invalid placement chunk registry") from error

    @classmethod
    def from_model(
        cls,
        model: nn.Module,
        *,
        model_spec: ModelSpec | None = None,
        chunk_elements: int = DEFAULT_CHUNK_ELEMENTS,
    ) -> TensorRegistry:
        """Validate a model and build its rank-independent logical registry."""
        spec = ModelSpec() if model_spec is None else model_spec
        if not isinstance(spec, ModelSpec):
            raise TensorRuntimeError("model_spec must be ModelSpec")
        try:
            chunks = build_chunk_registry(
                spec.parameter_schema,
                model_schema_sha256=spec.sha256,
                chunk_elements=chunk_elements,
            )
        except ValueError as error:
            raise TensorRuntimeError("could not build tensor chunk registry") from error
        registry = cls(spec, chunks, chunk_elements)
        registry.validate_model(model)
        return registry

    @property
    def model_schema_sha256(self) -> str:
        """Return the ModelSpec digest bound into every ChunkSpec."""
        return self.model_spec.sha256

    def _parameter_map(self, model: nn.Module) -> dict[str, nn.Parameter]:
        if not isinstance(model, nn.Module):
            raise TensorRuntimeError("model must be a torch.nn.Module")
        named = tuple(model.named_parameters(recurse=True, remove_duplicate=False))
        expected_names = tuple(name for name, _ in self.model_spec.parameter_schema)
        if tuple(name for name, _ in named) != expected_names:
            raise TensorRuntimeError("model parameter names or order do not match ModelSpec")
        if tuple(model.named_buffers(recurse=True, remove_duplicate=False)):
            raise TensorRuntimeError("v0.1 FashionMLP must not contain persistent buffers")

        parameters: dict[str, nn.Parameter] = {}
        storage_owners: dict[tuple[int, int], str] = {}
        for (expected_name, expected_shape), (actual_name, parameter) in zip(
            self.model_spec.parameter_schema,
            named,
            strict=True,
        ):
            if actual_name != expected_name or not isinstance(parameter, nn.Parameter):
                raise TensorRuntimeError("model parameters must be exact named Parameter values")
            _require_tensor(
                parameter,
                name=f"parameter {actual_name!r}",
                dtype=torch.float32,
                shape=expected_shape,
                owning=True,
                finite=True,
            )
            if not parameter.requires_grad:
                raise TensorRuntimeError(f"parameter {actual_name!r} must require gradients")
            storage_identity = _storage_identity(parameter)
            previous_owner = storage_owners.get(storage_identity)
            if previous_owner is not None:
                raise TensorRuntimeError(
                    f"parameters {previous_owner!r} and {actual_name!r} alias one storage"
                )
            storage_owners[storage_identity] = actual_name
            parameters[actual_name] = parameter
        return parameters

    def validate_model(self, model: nn.Module) -> None:
        """Fail closed unless the complete model matches this registry."""
        self._parameter_map(model)

    def _chunk(self, chunk_id: str) -> ChunkSpec:
        _require_digest("chunk_id", chunk_id)
        for chunk in self.chunks:
            if chunk.chunk_id == chunk_id:
                return chunk
        raise TensorRuntimeError("chunk_id is not present in this TensorRegistry")

    def chunk_slice(self, chunk_id: str) -> slice:
        """Return the stable half-open flat slice for one logical chunk."""
        chunk = self._chunk(chunk_id)
        return slice(chunk.element_start, chunk.element_end)

    def parameter_for_chunk(self, model: nn.Module, chunk_id: str) -> nn.Parameter:
        """Resolve the validated named Parameter containing a logical chunk."""
        parameters = self._parameter_map(model)
        chunk = self._chunk(chunk_id)
        return parameters[chunk.parameter_name]

    def initialize_owned_state(
        self,
        model: nn.Module,
        *,
        world_size: int,
        rank: int,
    ) -> tuple[TensorAdamWChunkState, ...]:
        """Create step-zero p/m/v payloads for one canonical owner range."""
        parameters = self._parameter_map(model)
        try:
            ownership = balanced_ownership(len(self.chunks), world_size)
        except ValueError as error:
            raise TensorRuntimeError("invalid owner topology") from error
        _require_integer("rank", rank, minimum=0, maximum=world_size - 1)
        owner_range = ownership[rank]
        states: list[TensorAdamWChunkState] = []
        for ordinal in range(owner_range.start, owner_range.end):
            chunk = self.chunks[ordinal]
            flat = parameters[chunk.parameter_name].detach().reshape(-1)
            payload = tensor_to_f32le(flat[chunk.element_start : chunk.element_end].clone())
            zeros = b"\x00" * len(payload)
            states.append(TensorAdamWChunkState(chunk.chunk_id, payload, zeros, zeros, 0))
        return tuple(states)


def tensor_to_f32le(tensor: torch.Tensor) -> bytes:
    """Encode one owning, finite CPU FP32 tensor without pickle, NumPy, or aliases."""
    validated = _require_tensor(
        tensor,
        name="tensor",
        dtype=torch.float32,
        owning=True,
        finite=True,
    )
    element_count = validated.numel()
    if element_count > MAX_TENSOR_ELEMENTS:
        raise TensorRuntimeError("tensor exceeds the element budget")
    values = array("f", cast(list[float], validated.detach().reshape(-1).tolist()))
    if sys.byteorder != "little":
        values.byteswap()
    encoded = values.tobytes()
    if len(encoded) != element_count * 4:
        raise TensorRuntimeError("FP32 encoder produced an invalid byte length")
    return encoded


def tensor_from_f32le(payload: bytes, shape: Sequence[int]) -> torch.Tensor:
    """Decode exact finite f32le bytes into a new owning CPU tensor."""
    if type(payload) is not bytes:
        raise TensorRuntimeError("tensor payload must be exact bytes")
    validated_shape = _validated_shape(shape)
    element_count = _shape_element_count(validated_shape)
    if len(payload) != element_count * 4:
        raise TensorRuntimeError("tensor payload length does not match shape")
    values = array("f")
    values.frombytes(payload)
    if sys.byteorder != "little":
        values.byteswap()
    if not all(math.isfinite(value) for value in values):
        raise TensorRuntimeError("tensor payload contains a non-finite float32 value")
    tensor = (
        torch.tensor(values, dtype=torch.float32, device="cpu").reshape(validated_shape).clone()
    )
    return _require_tensor(
        tensor,
        name="decoded tensor",
        dtype=torch.float32,
        shape=validated_shape,
        owning=True,
        finite=True,
    )


def _validate_chunk_payloads(
    chunks: Sequence[ChunkPayload],
    registry: TensorRegistry,
    *,
    complete: bool,
) -> tuple[ChunkPayload, ...]:
    raw_chunks = _runtime_sequence(chunks, name="chunks")
    if not all(isinstance(chunk, ChunkPayload) for chunk in raw_chunks):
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
        ) * 4
        if len(payload.payload) != expected_bytes:
            raise TensorRuntimeError("chunk payload has the wrong byte length")
        ordinals.append(ordinal)
    if ordinals != sorted(set(ordinals)):
        raise TensorRuntimeError("chunk payloads must be unique and in registry order")
    if complete and ordinals != list(range(len(registry.chunks))):
        raise TensorRuntimeError("chunk payloads do not cover the complete registry")
    return validated


def extract_slot_gradients(
    model: nn.Module,
    registry: TensorRegistry,
    inputs: torch.Tensor,
    targets: torch.Tensor,
    *,
    slot_index: int,
) -> SlotGradients:
    """Differentiate exactly one eight-sample slot into stable logical chunks."""
    if not isinstance(registry, TensorRegistry):
        raise TensorRuntimeError("registry must be TensorRegistry")
    validated_slot = _require_integer(
        "slot_index", slot_index, minimum=0, maximum=LOGICAL_SLOT_COUNT - 1
    )
    parameters = registry._parameter_map(model)
    validated_inputs = _require_tensor(
        inputs,
        name="slot inputs",
        dtype=torch.float32,
        shape=(SLOT_SIZE, INPUT_FEATURES),
        owning=True,
        finite=True,
    )
    validated_targets = _require_tensor(
        targets,
        name="slot targets",
        dtype=torch.int64,
        shape=(SLOT_SIZE,),
        owning=True,
        finite=False,
    )
    if bool(((validated_targets < 0) | (validated_targets >= OUTPUT_FEATURES)).any().item()):
        raise TensorRuntimeError("slot targets must be class indices in [0, 10)")
    input_storage = _storage_identity(validated_inputs)
    target_storage = _storage_identity(validated_targets)
    parameter_storages = {_storage_identity(parameter) for parameter in parameters.values()}
    if input_storage == target_storage or input_storage in parameter_storages:
        raise TensorRuntimeError("slot inputs alias another runtime tensor")
    if target_storage in parameter_storages:
        raise TensorRuntimeError("slot targets alias a model parameter")

    model.zero_grad(set_to_none=True)
    try:
        logits = model(validated_inputs)
        _require_tensor(
            logits,
            name="model logits",
            dtype=torch.float32,
            shape=(SLOT_SIZE, OUTPUT_FEATURES),
            owning=True,
            finite=True,
        )
        loss_tensor = functional.cross_entropy(logits, validated_targets, reduction="mean")
        _require_tensor(
            loss_tensor,
            name="slot loss",
            dtype=torch.float32,
            shape=(),
            owning=True,
            finite=True,
        )
        torch.autograd.backward(loss_tensor)

        gradient_storages: set[tuple[int, int]] = set()
        gradients: dict[str, torch.Tensor] = {}
        for parameter_name, parameter in parameters.items():
            gradient = parameter.grad
            if gradient is None:
                raise TensorRuntimeError(f"parameter {parameter_name!r} has no gradient")
            _require_tensor(
                gradient,
                name=f"gradient {parameter_name!r}",
                dtype=torch.float32,
                shape=tuple(parameter.shape),
                owning=True,
                finite=True,
            )
            storage_identity = _storage_identity(gradient)
            if storage_identity in parameter_storages or storage_identity in gradient_storages:
                raise TensorRuntimeError("gradient tensors alias parameters or one another")
            gradient_storages.add(storage_identity)
            gradients[parameter_name] = gradient

        chunks: list[ChunkPayload] = []
        for chunk in registry.chunks:
            gradient = gradients[chunk.parameter_name]
            flat = gradient.detach().reshape(-1)
            chunk_tensor = flat[chunk.element_start : chunk.element_end].clone()
            chunks.append(ChunkPayload(chunk.chunk_id, tensor_to_f32le(chunk_tensor)))
        loss = float(loss_tensor.detach().item())
        return SlotGradients(validated_slot, registry.model_schema_sha256, tuple(chunks), loss)
    finally:
        model.zero_grad(set_to_none=True)


def reduce_slot_gradients(
    slots: Sequence[SlotGradients],
    registry: TensorRegistry,
) -> tuple[ChunkPayload, ...]:
    """Reduce exactly slots 0..11 in index order using FP64 and cast once to FP32."""
    if not isinstance(registry, TensorRegistry):
        raise TensorRuntimeError("registry must be TensorRegistry")
    raw_slots = _runtime_sequence(slots, name="slots")
    if len(raw_slots) != LOGICAL_SLOT_COUNT or not all(
        isinstance(slot, SlotGradients) for slot in raw_slots
    ):
        raise TensorRuntimeError("reduction requires exactly 12 SlotGradients")
    validated_slots = cast(tuple[SlotGradients, ...], raw_slots)
    ordered = tuple(sorted(validated_slots, key=lambda slot: slot.slot_index))
    if tuple(slot.slot_index for slot in ordered) != tuple(range(LOGICAL_SLOT_COUNT)):
        raise TensorRuntimeError("slot indices must be unique and cover 0 through 11")
    for slot in ordered:
        if slot.model_schema_sha256 != registry.model_schema_sha256:
            raise TensorRuntimeError("slot gradients bind a different ModelSpec")
        _validate_chunk_payloads(slot.chunks, registry, complete=True)

    reduced: list[ChunkPayload] = []
    for ordinal, chunk in enumerate(registry.chunks):
        reduced.append(
            reduce_chunk_slot_gradients(
                tuple((slot.slot_index, slot.chunks[ordinal]) for slot in ordered),
                chunk.chunk_id,
                registry,
            )
        )
    return tuple(reduced)


def reduce_chunk_slot_gradients(
    contributions: Sequence[tuple[int, ChunkPayload]],
    chunk_id: str,
    registry: TensorRegistry,
) -> ChunkPayload:
    """Canonically reduce one chunk's exact slot set, independent of arrival order."""
    if not isinstance(registry, TensorRegistry):
        raise TensorRuntimeError("registry must be TensorRegistry")
    chunk = registry._chunk(chunk_id)
    raw_contributions = _runtime_sequence(contributions, name="contributions")
    if len(raw_contributions) != LOGICAL_SLOT_COUNT:
        raise TensorRuntimeError("chunk reduction requires exactly 12 contributions")

    validated: list[tuple[int, ChunkPayload]] = []
    expected_bytes = (chunk.element_end - chunk.element_start) * 4
    for contribution in raw_contributions:
        if not isinstance(contribution, tuple) or len(contribution) != 2:
            raise TensorRuntimeError("each contribution must be an exact (slot, payload) tuple")
        raw_slot, raw_payload = contribution
        slot = _require_integer(
            "slot_index",
            raw_slot,
            minimum=0,
            maximum=LOGICAL_SLOT_COUNT - 1,
        )
        if not isinstance(raw_payload, ChunkPayload):
            raise TensorRuntimeError("contribution payload must be ChunkPayload")
        if raw_payload.chunk_id != chunk.chunk_id:
            raise TensorRuntimeError("contribution payload binds a different chunk_id")
        if len(raw_payload.payload) != expected_bytes:
            raise TensorRuntimeError("contribution payload has the wrong byte length")
        validated.append((slot, raw_payload))

    ordered = tuple(sorted(validated, key=lambda contribution: contribution[0]))
    if tuple(slot for slot, _ in ordered) != tuple(range(LOGICAL_SLOT_COUNT)):
        raise TensorRuntimeError("contribution slots must uniquely cover 0 through 11")

    element_count = expected_bytes // 4
    accumulator = torch.zeros(element_count, dtype=torch.float64, device="cpu")
    for _, contribution in ordered:
        decoded = tensor_from_f32le(contribution.payload, (element_count,))
        accumulator.add_(decoded.to(dtype=torch.float64))
    result = (accumulator / float(LOGICAL_SLOT_COUNT)).to(dtype=torch.float32)
    _require_tensor(
        result,
        name="reduced gradient",
        dtype=torch.float32,
        shape=(element_count,),
        owning=True,
        finite=True,
    )
    return ChunkPayload(chunk.chunk_id, tensor_to_f32le(result))


def _tensor_adamw_component(
    parameter: torch.Tensor,
    gradient: torch.Tensor,
    first_moment: torch.Tensor,
    second_moment: torch.Tensor,
    *,
    step: int,
    hyperparameters: AdamWHyperparameters,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    def rounded_scalar(value: float) -> torch.Tensor:
        return torch.tensor(value, dtype=torch.float64, device="cpu").to(torch.float32)

    def multiply(left: torch.Tensor, right: torch.Tensor | float) -> torch.Tensor:
        right_f64 = right.to(torch.float64) if isinstance(right, torch.Tensor) else right
        return (left.to(torch.float64) * right_f64).to(torch.float32)

    def add(left: torch.Tensor, right: torch.Tensor | float) -> torch.Tensor:
        right_f64 = right.to(torch.float64) if isinstance(right, torch.Tensor) else right
        return (left.to(torch.float64) + right_f64).to(torch.float32)

    def subtract(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        return (left.to(torch.float64) - right.to(torch.float64)).to(torch.float32)

    def divide(left: torch.Tensor, right: torch.Tensor | float) -> torch.Tensor:
        right_f64 = right.to(torch.float64) if isinstance(right, torch.Tensor) else right
        return (left.to(torch.float64) / right_f64).to(torch.float32)

    decay_coefficient = rounded_scalar(hyperparameters.learning_rate * hyperparameters.weight_decay)
    decay = multiply(parameter, decay_coefficient)
    next_parameter = subtract(parameter, decay)

    retained_first = multiply(first_moment, hyperparameters.beta1)
    gradient_first = multiply(gradient, 1.0 - hyperparameters.beta1)
    next_first = add(retained_first, gradient_first)

    gradient_square = multiply(gradient, gradient)
    retained_second = multiply(second_moment, hyperparameters.beta2)
    gradient_second = multiply(gradient_square, 1.0 - hyperparameters.beta2)
    next_second = add(retained_second, gradient_second)

    first_correction = 1.0 - hyperparameters.beta1**step
    second_correction = 1.0 - hyperparameters.beta2**step
    corrected_first = divide(next_first, first_correction)
    corrected_second = divide(next_second, second_correction)
    if bool((corrected_second < 0.0).any().item()):
        raise TensorRuntimeError("AdamW corrected second moment became negative")
    root_second = torch.sqrt(corrected_second.to(torch.float64)).to(torch.float32)
    denominator = add(root_second, hyperparameters.epsilon)
    if bool((denominator == 0.0).any().item()):
        raise TensorRuntimeError("AdamW denominator became zero")
    numerator = multiply(corrected_first, hyperparameters.learning_rate)
    update = divide(numerator, denominator)
    next_parameter = subtract(next_parameter, update)

    for name, value in (
        ("parameter", next_parameter),
        ("first moment", next_first),
        ("second moment", next_second),
    ):
        _require_tensor(
            value,
            name=f"updated {name}",
            dtype=torch.float32,
            shape=tuple(parameter.shape),
            owning=True,
            finite=True,
        )
    return next_parameter, next_first, next_second


def adamw_owner_update(
    states: Sequence[TensorAdamWChunkState],
    gradients: Sequence[ChunkPayload],
    registry: TensorRegistry,
    hyperparameters: AdamWHyperparameters,
    *,
    expected_step: int,
) -> tuple[TensorAdamWChunkState, ...]:
    """Vectorize the explicit core AdamW order over one owner's logical chunks."""
    if not isinstance(registry, TensorRegistry):
        raise TensorRuntimeError("registry must be TensorRegistry")
    if not isinstance(hyperparameters, AdamWHyperparameters):
        raise TensorRuntimeError("hyperparameters must be AdamWHyperparameters")
    step = _require_integer("expected_step", expected_step, minimum=1, maximum=MAX_STEP)
    raw_states = _runtime_sequence(states, name="states")
    if not all(isinstance(state, TensorAdamWChunkState) for state in raw_states):
        raise TensorRuntimeError("states must contain only TensorAdamWChunkState values")
    validated_states = cast(tuple[TensorAdamWChunkState, ...], raw_states)
    validated_gradients = _validate_chunk_payloads(gradients, registry, complete=False)
    if len(validated_states) != len(validated_gradients):
        raise TensorRuntimeError("states and gradients must contain the same chunks")

    ordinal_by_id = {chunk.chunk_id: chunk.ordinal for chunk in registry.chunks}
    state_ordinals: list[int] = []
    for state, gradient in zip(validated_states, validated_gradients, strict=True):
        ordinal = ordinal_by_id.get(state.chunk_id)
        if ordinal is None or gradient.chunk_id != state.chunk_id:
            raise TensorRuntimeError("state and gradient chunk identities do not match")
        state_ordinals.append(ordinal)
        if state.step != step - 1:
            raise TensorRuntimeError("owner state step does not precede expected_step")
        expected_bytes = (
            registry.chunks[ordinal].element_end - registry.chunks[ordinal].element_start
        ) * 4
        if any(
            len(payload) != expected_bytes
            for payload in (state.parameter, state.first_moment, state.second_moment)
        ):
            raise TensorRuntimeError("owner state payload has the wrong byte length")
    if state_ordinals != sorted(set(state_ordinals)):
        raise TensorRuntimeError("owner states must be unique and in registry order")

    updated: list[TensorAdamWChunkState] = []
    for state, gradient in zip(validated_states, validated_gradients, strict=True):
        ordinal = ordinal_by_id[state.chunk_id]
        chunk = registry.chunks[ordinal]
        shape = (chunk.element_end - chunk.element_start,)
        parameter = tensor_from_f32le(state.parameter, shape)
        first_moment = tensor_from_f32le(state.first_moment, shape)
        second_moment = tensor_from_f32le(state.second_moment, shape)
        if bool((second_moment < 0.0).any().item()):
            raise TensorRuntimeError("owner second moment must be non-negative")
        gradient_tensor = tensor_from_f32le(gradient.payload, shape)
        next_parameter, next_first, next_second = _tensor_adamw_component(
            parameter,
            gradient_tensor,
            first_moment,
            second_moment,
            step=step,
            hyperparameters=hyperparameters,
        )
        updated.append(
            TensorAdamWChunkState(
                state.chunk_id,
                tensor_to_f32le(next_parameter),
                tensor_to_f32le(next_first),
                tensor_to_f32le(next_second),
                step,
            )
        )
    return tuple(updated)


def load_model_chunks(
    model: nn.Module,
    registry: TensorRegistry,
    chunks: Sequence[ChunkPayload],
) -> None:
    """Validate a complete all-gather before atomically copying it into a model."""
    parameters = registry._parameter_map(model)
    validated = _validate_chunk_payloads(chunks, registry, complete=True)
    decoded: list[torch.Tensor] = []
    for chunk, payload in zip(registry.chunks, validated, strict=True):
        count = chunk.element_end - chunk.element_start
        decoded.append(tensor_from_f32le(payload.payload, (count,)))
    with torch.no_grad():
        for chunk, value in zip(registry.chunks, decoded, strict=True):
            flat = parameters[chunk.parameter_name].reshape(-1)
            flat[chunk.element_start : chunk.element_end].copy_(value)
    registry.validate_model(model)


def _root_prefix(domain: bytes, registry: TensorRegistry) -> hashlib._Hash:
    digest = hashlib.sha256()
    digest.update(domain)
    digest.update(b"\x00")
    digest.update(bytes.fromhex(registry.model_schema_sha256))
    digest.update(_U64.pack(len(registry.chunks)))
    return digest


def _model_chunk_payloads(model: nn.Module, registry: TensorRegistry) -> tuple[ChunkPayload, ...]:
    parameters = registry._parameter_map(model)
    payloads: list[ChunkPayload] = []
    for chunk in registry.chunks:
        flat = parameters[chunk.parameter_name].detach().reshape(-1)
        payload = tensor_to_f32le(flat[chunk.element_start : chunk.element_end].clone())
        payloads.append(ChunkPayload(chunk.chunk_id, payload))
    return tuple(payloads)


def model_state_root_from_chunks(
    chunks: Sequence[ChunkPayload],
    registry: TensorRegistry,
) -> str:
    """Hash a complete ordered model payload without requiring a live module."""
    if not isinstance(registry, TensorRegistry):
        raise TensorRuntimeError("registry must be TensorRegistry")
    validated = _validate_chunk_payloads(chunks, registry, complete=True)
    digest = _root_prefix(b"shardlift-model-state-v1", registry)
    for chunk, payload in zip(registry.chunks, validated, strict=True):
        element_count = chunk.element_end - chunk.element_start
        tensor_from_f32le(payload.payload, (element_count,))
        digest.update(_U64.pack(chunk.ordinal))
        digest.update(bytes.fromhex(chunk.chunk_id))
        digest.update(_U64.pack(len(payload.payload)))
        digest.update(payload.payload)
    return digest.hexdigest()


def model_state_root(model: nn.Module, registry: TensorRegistry) -> str:
    """Hash ModelSpec identity and every ordered raw parameter chunk byte."""
    return model_state_root_from_chunks(_model_chunk_payloads(model, registry), registry)


def _update_optimizer_chunk_digest(
    digest: hashlib._Hash,
    chunk: ChunkSpec,
    state: TensorAdamWChunkState,
) -> None:
    expected_bytes = (chunk.element_end - chunk.element_start) * 4
    payloads = (state.parameter, state.first_moment, state.second_moment)
    if any(len(payload) != expected_bytes for payload in payloads):
        raise TensorRuntimeError("optimizer state payload has the wrong byte length")
    for payload in payloads:
        tensor_from_f32le(payload, (expected_bytes // 4,))
    digest.update(_U64.pack(chunk.ordinal))
    digest.update(bytes.fromhex(state.chunk_id))
    digest.update(_U64.pack(state.step))
    for tag, payload in zip((b"p", b"m", b"v"), payloads, strict=True):
        digest.update(tag)
        digest.update(_U64.pack(len(payload)))
        digest.update(payload)


def optimizer_state_root(
    states: Sequence[TensorAdamWChunkState],
    registry: TensorRegistry,
    hyperparameters: AdamWHyperparameters,
) -> str:
    """Hash the complete ordered p/m/v logical state and optimizer configuration."""
    if not isinstance(hyperparameters, AdamWHyperparameters):
        raise TensorRuntimeError("hyperparameters must be AdamWHyperparameters")
    if len(states) != len(registry.chunks) or not all(
        isinstance(state, TensorAdamWChunkState) for state in states
    ):
        raise TensorRuntimeError("optimizer root requires the complete chunk state")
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
    registry: TensorRegistry,
    hyperparameters: AdamWHyperparameters,
    *,
    world_size: int,
    rank: int,
    expected_step: int,
) -> str:
    """Hash one canonical owner's exact p/m/v state and ownership identity."""
    if not isinstance(registry, TensorRegistry):
        raise TensorRuntimeError("registry must be TensorRegistry")
    if not isinstance(hyperparameters, AdamWHyperparameters):
        raise TensorRuntimeError("hyperparameters must be AdamWHyperparameters")
    step = _require_integer("expected_step", expected_step, minimum=0, maximum=MAX_STEP)
    try:
        ownership = balanced_ownership(len(registry.chunks), world_size)
    except ValueError as error:
        raise TensorRuntimeError("invalid owner topology") from error
    validated_rank = _require_integer("rank", rank, minimum=0, maximum=world_size - 1)
    owner_range = ownership[validated_rank]
    raw_states = _runtime_sequence(states, name="states")
    if not all(isinstance(state, TensorAdamWChunkState) for state in raw_states):
        raise TensorRuntimeError("states must contain only TensorAdamWChunkState values")
    validated_states = cast(tuple[TensorAdamWChunkState, ...], raw_states)
    expected_chunks = registry.chunks[owner_range.start : owner_range.end]
    if len(validated_states) != len(expected_chunks):
        raise TensorRuntimeError("owner states do not cover the canonical ownership range")

    digest = _root_prefix(b"shardlift-owner-state-v1", registry)
    digest.update(_U64.pack(world_size))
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
    registry: TensorRegistry,
) -> str:
    digest = hashlib.sha256(b"shardlift-training-state-v1\x00")
    digest.update(bytes.fromhex(registry.model_schema_sha256))
    digest.update(bytes.fromhex(model_root))
    digest.update(bytes.fromhex(optimizer_root))
    return digest.hexdigest()


def training_state_root_from_payloads(
    model_chunks: Sequence[ChunkPayload],
    states: Sequence[TensorAdamWChunkState],
    registry: TensorRegistry,
    hyperparameters: AdamWHyperparameters,
) -> str:
    """Bind complete matching model payloads and optimizer p/m/v state."""
    validated_chunks = _validate_chunk_payloads(model_chunks, registry, complete=True)
    if len(states) != len(registry.chunks) or not all(
        isinstance(state, TensorAdamWChunkState) for state in states
    ):
        raise TensorRuntimeError("training state requires complete optimizer state")
    for chunk, payload, state in zip(registry.chunks, validated_chunks, states, strict=True):
        if state.chunk_id != chunk.chunk_id:
            raise TensorRuntimeError("training state chunk order does not match registry")
        if payload.payload != state.parameter:
            raise TensorRuntimeError("model parameter bytes do not match optimizer state")
    model_root = model_state_root_from_chunks(validated_chunks, registry)
    optimizer_root = optimizer_state_root(states, registry, hyperparameters)
    return _combine_training_roots(model_root, optimizer_root, registry)


def training_state_root(
    model: nn.Module,
    states: Sequence[TensorAdamWChunkState],
    registry: TensorRegistry,
    hyperparameters: AdamWHyperparameters,
) -> str:
    """Bind matching full model parameters and optimizer state roots."""
    return training_state_root_from_payloads(
        _model_chunk_payloads(model, registry),
        states,
        registry,
        hyperparameters,
    )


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
    "HIDDEN_FEATURES",
    "INPUT_FEATURES",
    "LOGICAL_SLOT_COUNT",
    "MAX_TENSOR_ELEMENTS",
    "MODEL_SCHEMA_VERSION",
    "OUTPUT_FEATURES",
    "SLOT_SIZE",
    "ChunkPayload",
    "FashionMLP",
    "ModelSpec",
    "SlotGradients",
    "TensorAdamWChunkState",
    "TensorRegistry",
    "TensorRuntimeError",
    "adamw_owner_update",
    "configure_deterministic_torch",
    "extract_slot_gradients",
    "load_model_chunks",
    "logical_run_state_root",
    "model_state_root",
    "model_state_root_from_chunks",
    "optimizer_state_root",
    "owner_state_root",
    "reduce_chunk_slot_gradients",
    "reduce_slot_gradients",
    "tensor_from_f32le",
    "tensor_to_f32le",
    "training_state_root",
    "training_state_root_from_payloads",
]
