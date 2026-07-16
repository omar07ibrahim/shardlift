from __future__ import annotations

import math
import struct
from collections.abc import Iterator, Sequence
from dataclasses import replace
from types import SimpleNamespace
from typing import cast

import pytest
import torch
from torch import nn
from torch.nn import functional

import shardlift.tensor_runtime as tensor_runtime_module
from shardlift.adamw import AdamWChunkState, AdamWHyperparameters, adamw_update
from shardlift.errors import TensorRuntimeError as PureTensorRuntimeError
from shardlift.model_spec import ModelSpec as PureModelSpec
from shardlift.placement import ChunkSpec, balanced_ownership
from shardlift.runtime_policy import FROZEN_RUNTIME_POLICY
from shardlift.tensor_runtime import (
    INPUT_FEATURES,
    LOGICAL_SLOT_COUNT,
    OUTPUT_FEATURES,
    SLOT_SIZE,
    ChunkPayload,
    FashionMLP,
    ModelSpec,
    SlotGradients,
    TensorAdamWChunkState,
    TensorRegistry,
    TensorRuntimeError,
    adamw_owner_update,
    configure_deterministic_torch,
    extract_slot_gradients,
    load_model_chunks,
    logical_run_state_root,
    model_state_root,
    model_state_root_from_chunks,
    optimizer_state_root,
    owner_state_root,
    reduce_chunk_slot_gradients,
    reduce_slot_gradients,
    tensor_from_f32le,
    tensor_to_f32le,
    training_state_root,
    training_state_root_from_payloads,
)


@pytest.fixture(scope="module", autouse=True)
def deterministic_torch_runtime() -> Iterator[None]:
    configure_deterministic_torch(1729)
    yield


@pytest.fixture
def model_and_registry() -> tuple[FashionMLP, TensorRegistry]:
    model = FashionMLP(seed=23)
    return model, TensorRegistry.from_model(model, chunk_elements=20_000)


def _slot_batch() -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator(device="cpu").manual_seed(91)
    inputs = torch.randn(
        LOGICAL_SLOT_COUNT * SLOT_SIZE,
        INPUT_FEATURES,
        generator=generator,
        dtype=torch.float32,
    )
    targets = torch.arange(LOGICAL_SLOT_COUNT * SLOT_SIZE, dtype=torch.int64) % OUTPUT_FEATURES
    return inputs, targets


def _extract_all_slots(
    model: FashionMLP,
    registry: TensorRegistry,
) -> tuple[SlotGradients, ...]:
    inputs, targets = _slot_batch()
    slots: list[SlotGradients] = []
    for slot_index in range(LOGICAL_SLOT_COUNT):
        start = slot_index * SLOT_SIZE
        end = start + SLOT_SIZE
        slots.append(
            extract_slot_gradients(
                model,
                registry,
                inputs[start:end].clone(),
                targets[start:end].clone(),
                slot_index=slot_index,
            )
        )
    return tuple(slots)


def _arrival_order(slots: tuple[SlotGradients, ...], world_size: int) -> list[SlotGradients]:
    return [
        slots[slot_index]
        for rank in range(world_size)
        for slot_index in range(rank, LOGICAL_SLOT_COUNT, world_size)
    ]


def test_runtime_configuration_and_model_are_exact_and_deterministic() -> None:
    configure_deterministic_torch(1729)
    policy = FROZEN_RUNTIME_POLICY
    assert torch.get_num_threads() == policy.intra_op_threads
    assert torch.get_num_interop_threads() == policy.inter_op_threads
    assert torch.are_deterministic_algorithms_enabled() is policy.deterministic_algorithms
    assert torch.is_deterministic_algorithms_warn_only_enabled() is policy.deterministic_warn_only
    assert bool(torch.backends.mkldnn.deterministic) is policy.mkldnn_deterministic

    first = FashionMLP(seed=7)
    second = FashionMLP(seed=7)
    spec = ModelSpec()
    assert ModelSpec is PureModelSpec
    assert TensorRuntimeError is PureTensorRuntimeError
    registry = TensorRegistry.from_model(first)
    assert spec.parameter_schema == (
        ("fc1.weight", (128, 784)),
        ("fc1.bias", (128,)),
        ("fc2.weight", (10, 128)),
        ("fc2.bias", (10,)),
    )
    assert spec.sha256 == "7570d90329094cd8030186e76e11755a7dda9a3abecfc51f525b958565467815"
    assert registry.model_schema_sha256 == spec.sha256
    assert model_state_root(first, registry) == model_state_root(second, registry)
    assert not any(isinstance(module, nn.Dropout) for module in first.modules())
    assert first(torch.zeros(2, INPUT_FEATURES)).shape == (2, OUTPUT_FEATURES)


def test_registry_maps_stable_chunks_and_owner_state(
    model_and_registry: tuple[FashionMLP, TensorRegistry],
) -> None:
    model, registry = model_and_registry
    assert tuple(chunk.ordinal for chunk in registry.chunks) == tuple(range(len(registry.chunks)))
    assert len({chunk.chunk_id for chunk in registry.chunks}) == len(registry.chunks)
    first = registry.chunks[0]
    assert registry.chunk_slice(first.chunk_id) == slice(first.element_start, first.element_end)
    assert registry.parameter_for_chunk(model, first.chunk_id) is model.fc1.weight

    for world_size in (1, 2, 3, 4):
        ownership = balanced_ownership(len(registry.chunks), world_size)
        states = [
            registry.initialize_owned_state(model, world_size=world_size, rank=rank)
            for rank in range(world_size)
        ]
        flattened = tuple(state for owner in states for state in owner)
        assert tuple(state.chunk_id for state in flattened) == tuple(
            chunk.chunk_id for chunk in registry.chunks
        )
        assert tuple(len(owner) for owner in states) == tuple(
            owner_range.count for owner_range in ownership
        )
        assert all(state.step == 0 for state in flattened)
        assert all(set(state.first_moment) <= {0} for state in flattened)


def test_f32le_round_trip_is_exact_and_owning() -> None:
    tensor = torch.tensor([[1.0, -0.0], [0.25, -2.5]], dtype=torch.float32)
    payload = tensor_to_f32le(tensor)
    assert payload == struct.pack("<4f", 1.0, -0.0, 0.25, -2.5)

    decoded = tensor_from_f32le(payload, (2, 2))
    assert tensor_to_f32le(decoded) == payload
    assert decoded._base is None
    assert decoded.storage_offset() == 0
    assert decoded.untyped_storage().nbytes() == len(payload)


def test_f32le_codec_rejects_unsafe_tensor_and_payloads() -> None:
    base = torch.arange(6, dtype=torch.float32)
    unsafe = [
        base[1:5],
        base.reshape(2, 3).transpose(0, 1),
        torch.tensor([1.0], dtype=torch.float64),
        torch.tensor([math.nan], dtype=torch.float32),
        torch.empty(1, device="meta", dtype=torch.float32),
    ]
    for tensor in unsafe:
        with pytest.raises(TensorRuntimeError):
            tensor_to_f32le(tensor)

    with pytest.raises(TensorRuntimeError, match="exact bytes"):
        tensor_from_f32le(cast(bytes, bytearray(4)), (1,))
    with pytest.raises(TensorRuntimeError, match="length"):
        tensor_from_f32le(b"\x00" * 3, (1,))
    with pytest.raises(TensorRuntimeError, match="non-finite"):
        tensor_from_f32le(struct.pack("<f", math.inf), (1,))
    with pytest.raises(TensorRuntimeError, match="shape"):
        tensor_from_f32le(b"", (-1,))


def test_registry_rejects_dtype_nonfinite_and_parameter_aliases() -> None:
    wrong_dtype = FashionMLP(seed=1)
    wrong_dtype.fc2.bias = nn.Parameter(wrong_dtype.fc2.bias.detach().to(torch.float64))
    with pytest.raises(TensorRuntimeError, match="dtype"):
        TensorRegistry.from_model(wrong_dtype)

    nonfinite = FashionMLP(seed=1)
    with torch.no_grad():
        nonfinite.fc2.bias[0] = math.inf
    with pytest.raises(TensorRuntimeError, match="finite"):
        TensorRegistry.from_model(nonfinite)

    aliased = FashionMLP(seed=1)
    aliased.fc2.weight = nn.Parameter(aliased.fc1.weight.reshape(-1)[: 10 * 128].view(10, 128))
    with pytest.raises(TensorRuntimeError, match=r"alias|view|storage"):
        TensorRegistry.from_model(aliased)


def test_slot_gradient_extraction_is_chunk_stable_and_clears_gradients(
    model_and_registry: tuple[FashionMLP, TensorRegistry],
) -> None:
    model, registry = model_and_registry
    inputs, targets = _slot_batch()
    result = extract_slot_gradients(
        model,
        registry,
        inputs[:SLOT_SIZE].clone(),
        targets[:SLOT_SIZE].clone(),
        slot_index=0,
    )
    assert result.slot_index == 0
    assert result.model_schema_sha256 == registry.model_schema_sha256
    assert tuple(chunk.chunk_id for chunk in result.chunks) == tuple(
        chunk.chunk_id for chunk in registry.chunks
    )
    assert math.isfinite(result.loss)
    assert all(parameter.grad is None for parameter in model.parameters())
    for spec, payload in zip(registry.chunks, result.chunks, strict=True):
        count = spec.element_end - spec.element_start
        gradient = tensor_from_f32le(payload.payload, (count,))
        assert bool(torch.isfinite(gradient).all().item())


def test_slot_gradient_extraction_rejects_wrong_shape_labels_and_views(
    model_and_registry: tuple[FashionMLP, TensorRegistry],
) -> None:
    model, registry = model_and_registry
    inputs, targets = _slot_batch()
    with pytest.raises(TensorRuntimeError, match="shape"):
        extract_slot_gradients(
            model, registry, inputs[:7].clone(), targets[:7].clone(), slot_index=0
        )
    bad_targets = targets[:SLOT_SIZE].clone()
    bad_targets[0] = OUTPUT_FEATURES
    with pytest.raises(TensorRuntimeError, match="class indices"):
        extract_slot_gradients(
            model,
            registry,
            inputs[:SLOT_SIZE].clone(),
            bad_targets,
            slot_index=0,
        )
    with pytest.raises(TensorRuntimeError, match=r"view|alias"):
        extract_slot_gradients(
            model,
            registry,
            inputs[:SLOT_SIZE],
            targets[:SLOT_SIZE].clone(),
            slot_index=0,
        )


def test_fp64_slot_reduction_is_topology_and_arrival_order_independent(
    model_and_registry: tuple[FashionMLP, TensorRegistry],
) -> None:
    model, registry = model_and_registry
    slots = _extract_all_slots(model, registry)

    reduced_three = reduce_slot_gradients(_arrival_order(slots, 3), registry)
    reduced_four = reduce_slot_gradients(_arrival_order(slots, 4), registry)
    reduced_reverse = reduce_slot_gradients(tuple(reversed(slots)), registry)
    assert reduced_three == reduced_four == reduced_reverse

    first_values = [
        tensor_from_f32le(slot.chunks[0].payload, (20_000,))[0].to(torch.float64) for slot in slots
    ]
    expected = torch.zeros((), dtype=torch.float64)
    for value in first_values:
        expected.add_(value)
    expected = (expected / 12.0).to(torch.float32)
    actual = tensor_from_f32le(reduced_three[0].payload, (20_000,))[0]
    assert actual.item() == expected.item()


def test_reduction_requires_exact_unique_slot_set(
    model_and_registry: tuple[FashionMLP, TensorRegistry],
) -> None:
    model, registry = model_and_registry
    slots = _extract_all_slots(model, registry)
    with pytest.raises(TensorRuntimeError, match="exactly 12"):
        reduce_slot_gradients(slots[:-1], registry)
    duplicate = list(slots)
    duplicate[-1] = replace(duplicate[-1], slot_index=0)
    with pytest.raises(TensorRuntimeError, match="unique"):
        reduce_slot_gradients(duplicate, registry)
    wrong_schema = list(slots)
    wrong_schema[0] = replace(wrong_schema[0], model_schema_sha256="0" * 64)
    with pytest.raises(TensorRuntimeError, match="different ModelSpec"):
        reduce_slot_gradients(wrong_schema, registry)


def test_vectorized_owner_adamw_matches_torch_free_core_oracle(
    model_and_registry: tuple[FashionMLP, TensorRegistry],
) -> None:
    model, registry = model_and_registry
    gradients = reduce_slot_gradients(_extract_all_slots(model, registry), registry)
    states = registry.initialize_owned_state(model, world_size=3, rank=1)
    gradient_by_id = {gradient.chunk_id: gradient for gradient in gradients}
    owned_gradients = tuple(gradient_by_id[state.chunk_id] for state in states)
    hyperparameters = AdamWHyperparameters()

    updated = adamw_owner_update(
        states,
        owned_gradients,
        registry,
        hyperparameters,
        expected_step=1,
    )

    for before, gradient, after in zip(states, owned_gradients, updated, strict=True):
        count = len(before.parameter) // 4
        core_before = AdamWChunkState(
            tensor_from_f32le(before.parameter, (count,)).tolist(),
            tensor_from_f32le(before.first_moment, (count,)).tolist(),
            tensor_from_f32le(before.second_moment, (count,)).tolist(),
        )
        core_after = adamw_update(
            core_before,
            tensor_from_f32le(gradient.payload, (count,)).tolist(),
            hyperparameters,
        )
        assert after.parameter == tensor_to_f32le(torch.tensor(core_after.parameter))
        assert after.first_moment == tensor_to_f32le(torch.tensor(core_after.first_moment))
        assert after.second_moment == tensor_to_f32le(torch.tensor(core_after.second_moment))
        assert after.step == 1


def test_full_roots_bind_raw_model_optimizer_state_and_configuration(
    model_and_registry: tuple[FashionMLP, TensorRegistry],
) -> None:
    model, registry = model_and_registry
    hyperparameters = AdamWHyperparameters()
    states = registry.initialize_owned_state(model, world_size=1, rank=0)
    model_root = model_state_root(model, registry)
    optimizer_root = optimizer_state_root(states, registry, hyperparameters)
    combined_root = training_state_root(model, states, registry, hyperparameters)
    assert all(len(root) == 64 for root in (model_root, optimizer_root, combined_root))
    assert optimizer_state_root(states, registry, AdamWHyperparameters(weight_decay=0.0)) != (
        optimizer_root
    )

    first = states[0]
    changed_bytes = bytearray(first.first_moment)
    changed_bytes[0] = 1
    changed = (replace(first, first_moment=bytes(changed_bytes)), *states[1:])
    assert optimizer_state_root(changed, registry, hyperparameters) != optimizer_root

    with torch.no_grad():
        model.fc1.weight[0, 0].add_(1.0)
    assert model_state_root(model, registry) != model_root
    with pytest.raises(TensorRuntimeError, match="do not match"):
        training_state_root(model, states, registry, hyperparameters)


def test_loading_chunks_validates_complete_payloads_before_model_mutation(
    model_and_registry: tuple[FashionMLP, TensorRegistry],
) -> None:
    model, registry = model_and_registry
    before = model_state_root(model, registry)
    states = registry.initialize_owned_state(model, world_size=1, rank=0)
    payloads = tuple(ChunkPayload(state.chunk_id, state.parameter) for state in states)
    load_model_chunks(model, registry, payloads)
    assert model_state_root(model, registry) == before

    malformed = list(payloads)
    malformed[-1] = replace(malformed[-1], payload=malformed[-1].payload[:-1])
    with pytest.raises(TensorRuntimeError, match="wrong byte length"):
        load_model_chunks(model, registry, malformed)
    assert model_state_root(model, registry) == before


def test_state_and_payload_records_reject_noncanonical_values() -> None:
    with pytest.raises(TensorRuntimeError, match="digest"):
        ChunkPayload("A" * 64, b"")
    with pytest.raises(TensorRuntimeError, match="exact bytes"):
        ChunkPayload("0" * 64, cast(bytes, bytearray()))
    with pytest.raises(TensorRuntimeError, match="finite"):
        SlotGradients(0, "0" * 64, (), math.nan)
    with pytest.raises(TensorRuntimeError, match="step"):
        TensorAdamWChunkState("0" * 64, b"", b"", b"", -1)


def test_integer_model_spec_and_record_boundaries_are_strict() -> None:
    with pytest.raises(TensorRuntimeError, match=r"seed.*integer"):
        FashionMLP(seed=True)
    with pytest.raises(TensorRuntimeError, match=r"frozen v0\.1"):
        ModelSpec(hidden_features=127)
    with pytest.raises(TensorRuntimeError, match="immutable tuple"):
        SlotGradients(
            0,
            "0" * 64,
            cast(tuple[ChunkPayload, ...], []),
            0.0,
        )
    with pytest.raises(TensorRuntimeError, match="payload must be exact bytes"):
        TensorAdamWChunkState(
            "0" * 64,
            cast(bytes, bytearray()),
            b"",
            b"",
            0,
        )


def test_shape_validation_handles_zero_dimensions_overflow_and_foreign_values() -> None:
    decoded = tensor_from_f32le(b"", (0, tensor_runtime_module.MAX_TENSOR_ELEMENTS))
    assert decoded.shape == (0, tensor_runtime_module.MAX_TENSOR_ELEMENTS)
    with pytest.raises(TensorRuntimeError, match="sequence"):
        tensor_from_f32le(b"", cast(Sequence[int], "not-a-shape"))
    with pytest.raises(TensorRuntimeError, match="element budget"):
        tensor_from_f32le(
            b"",
            (tensor_runtime_module.MAX_TENSOR_ELEMENTS, 2),
        )
    with pytest.raises(TensorRuntimeError, match="must be exact bytes"):
        tensor_from_f32le(cast(bytes, bytearray(4)), (1,))
    with pytest.raises(TensorRuntimeError, match="length does not match shape"):
        tensor_from_f32le(b"\x00" * 3, (1,))


def test_tensor_validation_rejects_foreign_layout_and_honors_nonowning_mode() -> None:
    with pytest.raises(TensorRuntimeError, match=r"torch\.Tensor"):
        tensor_to_f32le(cast(torch.Tensor, object()))
    indices = torch.tensor([[0], [0]], dtype=torch.int64)
    sparse = torch.sparse_coo_tensor(
        indices,
        torch.tensor([1.0]),
        (1, 1),
        check_invariants=True,
    )
    with pytest.raises(TensorRuntimeError, match="strided layout"):
        tensor_to_f32le(sparse)

    view = torch.arange(4, dtype=torch.float32)[1:]
    assert (
        tensor_runtime_module._require_tensor(
            view,
            name="borrowed",
            dtype=torch.float32,
            owning=False,
            finite=True,
        )
        is view
    )


def test_tensor_codec_budget_and_big_endian_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tensor_runtime_module, "MAX_TENSOR_ELEMENTS", 1)
    with pytest.raises(TensorRuntimeError, match="element budget"):
        tensor_to_f32le(torch.tensor([1.0, 2.0]))

    monkeypatch.setattr(tensor_runtime_module, "MAX_TENSOR_ELEMENTS", 1 << 28)
    monkeypatch.setattr(tensor_runtime_module, "sys", SimpleNamespace(byteorder="big"))
    original = torch.tensor([1.0, -2.0], dtype=torch.float32)
    payload = tensor_to_f32le(original)
    assert payload == struct.pack(">2f", 1.0, -2.0)
    assert torch.equal(tensor_from_f32le(payload, (2,)), original)


def test_deterministic_configuration_wraps_late_interop_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(torch, "get_num_interop_threads", lambda: 2)

    def fail_set_num_interop_threads(threads: int) -> None:
        raise RuntimeError(f"already initialized with {threads}")

    monkeypatch.setattr(torch, "set_num_interop_threads", fail_set_num_interop_threads)
    with pytest.raises(TensorRuntimeError, match="initialized before"):
        configure_deterministic_torch(0)


def test_registry_constructors_reject_foreign_and_corrupt_inputs(
    model_and_registry: tuple[FashionMLP, TensorRegistry],
) -> None:
    model, registry = model_and_registry
    with pytest.raises(TensorRuntimeError, match="model_spec"):
        TensorRegistry(
            cast(ModelSpec, object()),
            registry.chunks,
            registry.chunk_elements,
        )
    with pytest.raises(TensorRuntimeError, match="immutable tuple"):
        TensorRegistry(
            registry.model_spec,
            cast(tuple[ChunkSpec, ...], list(registry.chunks)),
            registry.chunk_elements,
        )
    corrupted = (replace(registry.chunks[0], chunk_id="0" * 64), *registry.chunks[1:])
    with pytest.raises(TensorRuntimeError, match="invalid placement"):
        TensorRegistry(registry.model_spec, corrupted, registry.chunk_elements)
    with pytest.raises(TensorRuntimeError, match="model_spec"):
        TensorRegistry.from_model(model, model_spec=cast(ModelSpec, object()))
    with pytest.raises(TensorRuntimeError, match="could not build"):
        TensorRegistry.from_model(model, chunk_elements=0)


def test_registry_model_validation_rejects_structure_buffers_and_disabled_gradients(
    model_and_registry: tuple[FashionMLP, TensorRegistry],
) -> None:
    _, registry = model_and_registry
    with pytest.raises(TensorRuntimeError, match=r"torch\.nn\.Module"):
        registry.validate_model(cast(nn.Module, object()))

    extra_parameter = FashionMLP(seed=3)
    extra_parameter.register_parameter("extra", nn.Parameter(torch.zeros(1)))
    with pytest.raises(TensorRuntimeError, match="names or order"):
        registry.validate_model(extra_parameter)

    buffered = FashionMLP(seed=3)
    buffered.register_buffer("unexpected", torch.zeros(1))
    with pytest.raises(TensorRuntimeError, match="buffers"):
        registry.validate_model(buffered)

    frozen = FashionMLP(seed=3)
    frozen.fc2.bias.requires_grad_(False)
    with pytest.raises(TensorRuntimeError, match="require gradients"):
        registry.validate_model(frozen)


def test_registry_detects_cross_parameter_storage_identity(
    model_and_registry: tuple[FashionMLP, TensorRegistry],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model, registry = model_and_registry
    monkeypatch.setattr(tensor_runtime_module, "_storage_identity", lambda tensor: (7, 7))
    with pytest.raises(TensorRuntimeError, match="alias one storage"):
        registry.validate_model(model)


def test_registry_lookup_and_owner_topology_errors(
    model_and_registry: tuple[FashionMLP, TensorRegistry],
) -> None:
    model, registry = model_and_registry
    last = registry.chunks[-1]
    assert registry.parameter_for_chunk(model, last.chunk_id) is model.fc2.bias
    with pytest.raises(TensorRuntimeError, match="not present"):
        registry.chunk_slice("0" * 64)
    with pytest.raises(TensorRuntimeError, match="owner topology"):
        registry.initialize_owned_state(model, world_size=0, rank=0)
    with pytest.raises(TensorRuntimeError, match="rank"):
        registry.initialize_owned_state(model, world_size=2, rank=2)


def _complete_payloads(
    model: FashionMLP,
    registry: TensorRegistry,
) -> tuple[ChunkPayload, ...]:
    states = registry.initialize_owned_state(model, world_size=1, rank=0)
    return tuple(ChunkPayload(state.chunk_id, state.parameter) for state in states)


def test_chunk_payload_validation_rejects_foreign_duplicate_and_incomplete_sets(
    model_and_registry: tuple[FashionMLP, TensorRegistry],
) -> None:
    model, registry = model_and_registry
    payloads = _complete_payloads(model, registry)
    with pytest.raises(TensorRuntimeError, match="only ChunkPayload"):
        load_model_chunks(
            model,
            registry,
            cast(Sequence[ChunkPayload], (object(),)),
        )
    foreign = (ChunkPayload("0" * 64, b""), *payloads[1:])
    with pytest.raises(TensorRuntimeError, match="not in the registry"):
        load_model_chunks(model, registry, foreign)
    with pytest.raises(TensorRuntimeError, match="unique and in registry order"):
        load_model_chunks(model, registry, tuple(reversed(payloads)))
    with pytest.raises(TensorRuntimeError, match="complete registry"):
        load_model_chunks(model, registry, payloads[:-1])


def test_slot_entry_points_reject_foreign_registry_and_runtime_aliases(
    model_and_registry: tuple[FashionMLP, TensorRegistry],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model, registry = model_and_registry
    inputs, targets = _slot_batch()
    slot_inputs = inputs[:SLOT_SIZE].clone()
    slot_targets = targets[:SLOT_SIZE].clone()
    with pytest.raises(TensorRuntimeError, match="registry"):
        extract_slot_gradients(
            model,
            cast(TensorRegistry, object()),
            slot_inputs,
            slot_targets,
            slot_index=0,
        )
    with pytest.raises(TensorRuntimeError, match="registry"):
        reduce_slot_gradients((), cast(TensorRegistry, object()))
    with pytest.raises(TensorRuntimeError, match="sequence"):
        reduce_slot_gradients(cast(Sequence[SlotGradients], "slots"), registry)

    real_identity = tensor_runtime_module._storage_identity
    parameter_identity = real_identity(model.fc1.weight)

    def alias_inputs(tensor: torch.Tensor) -> tuple[int, int]:
        return parameter_identity if tensor is slot_inputs else real_identity(tensor)

    monkeypatch.setattr(tensor_runtime_module, "_storage_identity", alias_inputs)
    with pytest.raises(TensorRuntimeError, match="inputs alias"):
        extract_slot_gradients(
            model,
            registry,
            slot_inputs,
            slot_targets,
            slot_index=0,
        )


def test_slot_target_and_gradient_alias_guards(
    model_and_registry: tuple[FashionMLP, TensorRegistry],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model, registry = model_and_registry
    inputs, targets = _slot_batch()
    slot_inputs = inputs[:SLOT_SIZE].clone()
    slot_targets = targets[:SLOT_SIZE].clone()
    real_identity = tensor_runtime_module._storage_identity
    parameter_identity = real_identity(model.fc1.weight)

    def alias_targets(tensor: torch.Tensor) -> tuple[int, int]:
        return parameter_identity if tensor is slot_targets else real_identity(tensor)

    monkeypatch.setattr(tensor_runtime_module, "_storage_identity", alias_targets)
    with pytest.raises(TensorRuntimeError, match="targets alias"):
        extract_slot_gradients(
            model,
            registry,
            slot_inputs,
            slot_targets,
            slot_index=0,
        )

    monkeypatch.setattr(tensor_runtime_module, "_storage_identity", real_identity)

    def alias_gradients(tensor: torch.Tensor) -> tuple[int, int]:
        if any(parameter.grad is tensor for parameter in model.parameters()):
            return (99, 99)
        return real_identity(tensor)

    monkeypatch.setattr(tensor_runtime_module, "_storage_identity", alias_gradients)
    with pytest.raises(TensorRuntimeError, match="gradient tensors alias"):
        extract_slot_gradients(
            model,
            registry,
            slot_inputs,
            slot_targets,
            slot_index=0,
        )
    assert all(parameter.grad is None for parameter in model.parameters())


class _MissingBiasGradientMLP(FashionMLP):
    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        hidden = torch.relu(self.fc1(inputs))
        return functional.linear(hidden, self.fc2.weight, None)


def test_slot_extraction_rejects_missing_parameter_gradient() -> None:
    model = _MissingBiasGradientMLP(seed=5)
    registry = TensorRegistry.from_model(model, chunk_elements=20_000)
    inputs, targets = _slot_batch()
    with pytest.raises(TensorRuntimeError, match="has no gradient"):
        extract_slot_gradients(
            model,
            registry,
            inputs[:SLOT_SIZE].clone(),
            targets[:SLOT_SIZE].clone(),
            slot_index=0,
        )
    assert all(parameter.grad is None for parameter in model.parameters())


def _zero_gradients(
    states: Sequence[TensorAdamWChunkState],
) -> tuple[ChunkPayload, ...]:
    return tuple(ChunkPayload(state.chunk_id, b"\x00" * len(state.parameter)) for state in states)


def test_owner_update_rejects_foreign_types_lengths_identity_and_step(
    model_and_registry: tuple[FashionMLP, TensorRegistry],
) -> None:
    model, registry = model_and_registry
    states = registry.initialize_owned_state(model, world_size=1, rank=0)
    gradients = _zero_gradients(states)
    hyperparameters = AdamWHyperparameters()
    with pytest.raises(TensorRuntimeError, match="registry"):
        adamw_owner_update(
            states, gradients, cast(TensorRegistry, object()), hyperparameters, expected_step=1
        )
    with pytest.raises(TensorRuntimeError, match="hyperparameters"):
        adamw_owner_update(
            states,
            gradients,
            registry,
            cast(AdamWHyperparameters, object()),
            expected_step=1,
        )
    with pytest.raises(TensorRuntimeError, match="only TensorAdamWChunkState"):
        adamw_owner_update(
            cast(Sequence[TensorAdamWChunkState], (object(),)),
            gradients[:1],
            registry,
            hyperparameters,
            expected_step=1,
        )
    with pytest.raises(TensorRuntimeError, match="same chunks"):
        adamw_owner_update(states[:1], (), registry, hyperparameters, expected_step=1)
    with pytest.raises(TensorRuntimeError, match="identities"):
        adamw_owner_update(
            states[:1],
            gradients[1:2],
            registry,
            hyperparameters,
            expected_step=1,
        )
    with pytest.raises(TensorRuntimeError, match="does not precede"):
        adamw_owner_update(
            (replace(states[0], step=1),),
            gradients[:1],
            registry,
            hyperparameters,
            expected_step=1,
        )
    with pytest.raises(TensorRuntimeError, match="wrong byte length"):
        adamw_owner_update(
            (replace(states[0], first_moment=b""),),
            gradients[:1],
            registry,
            hyperparameters,
            expected_step=1,
        )


def test_owner_update_rejects_negative_second_moment_and_nonfinite_result(
    model_and_registry: tuple[FashionMLP, TensorRegistry],
) -> None:
    model, registry = model_and_registry
    state = registry.initialize_owned_state(model, world_size=1, rank=0)[0]
    gradient = ChunkPayload(state.chunk_id, b"\x00" * len(state.parameter))
    negative_second = struct.pack("<f", -1.0) + state.second_moment[4:]
    with pytest.raises(TensorRuntimeError, match="second moment must be non-negative"):
        adamw_owner_update(
            (replace(state, second_moment=negative_second),),
            (gradient,),
            registry,
            AdamWHyperparameters(),
            expected_step=1,
        )

    huge_parameter = struct.pack("<f", 3e38) * (len(state.parameter) // 4)
    with pytest.raises(TensorRuntimeError, match="finite"):
        adamw_owner_update(
            (replace(state, parameter=huge_parameter),),
            (gradient,),
            registry,
            AdamWHyperparameters(learning_rate=3e38, weight_decay=3e38),
            expected_step=1,
        )


def test_internal_adamw_invariant_guards_reject_corrupt_inputs() -> None:
    zero = torch.zeros(1, dtype=torch.float32)
    with pytest.raises(TensorRuntimeError, match="corrected second moment"):
        tensor_runtime_module._tensor_adamw_component(
            zero,
            zero,
            zero,
            torch.tensor([-1.0]),
            step=1,
            hyperparameters=AdamWHyperparameters(),
        )
    zero_epsilon = AdamWHyperparameters()
    object.__setattr__(zero_epsilon, "epsilon", 0.0)
    with pytest.raises(TensorRuntimeError, match="denominator"):
        tensor_runtime_module._tensor_adamw_component(
            zero,
            zero,
            zero,
            zero,
            step=1,
            hyperparameters=zero_epsilon,
        )


def test_optimizer_and_training_roots_reject_incomplete_misordered_and_bad_state(
    model_and_registry: tuple[FashionMLP, TensorRegistry],
) -> None:
    model, registry = model_and_registry
    states = registry.initialize_owned_state(model, world_size=1, rank=0)
    hyperparameters = AdamWHyperparameters()
    with pytest.raises(TensorRuntimeError, match="hyperparameters"):
        optimizer_state_root(states, registry, cast(AdamWHyperparameters, object()))
    with pytest.raises(TensorRuntimeError, match="complete chunk state"):
        optimizer_state_root(states[:-1], registry, hyperparameters)
    with pytest.raises(TensorRuntimeError, match="complete chunk state"):
        optimizer_state_root(
            cast(Sequence[TensorAdamWChunkState], (*states[:-1], object())),
            registry,
            hyperparameters,
        )
    misordered = (states[1], states[0], *states[2:])
    with pytest.raises(TensorRuntimeError, match="registry order"):
        optimizer_state_root(misordered, registry, hyperparameters)
    with pytest.raises(TensorRuntimeError, match="wrong byte length"):
        optimizer_state_root(
            (replace(states[0], first_moment=b""), *states[1:]),
            registry,
            hyperparameters,
        )
    with pytest.raises(TensorRuntimeError, match="complete optimizer state"):
        training_state_root(model, states[:-1], registry, hyperparameters)
    with pytest.raises(TensorRuntimeError, match="chunk order"):
        training_state_root(model, misordered, registry, hyperparameters)


def test_single_chunk_reducer_matches_full_reducer_and_fp64_oracle(
    model_and_registry: tuple[FashionMLP, TensorRegistry],
) -> None:
    model, registry = model_and_registry
    slots = _extract_all_slots(model, registry)
    chunk = registry.chunks[0]
    contributions = tuple((slot.slot_index, slot.chunks[0]) for slot in reversed(slots))

    reduced = reduce_chunk_slot_gradients(contributions, chunk.chunk_id, registry)
    assert reduced == reduce_slot_gradients(slots, registry)[0]

    element_count = chunk.element_end - chunk.element_start
    accumulator = torch.zeros(element_count, dtype=torch.float64)
    for slot in slots:
        accumulator.add_(
            tensor_from_f32le(slot.chunks[0].payload, (element_count,)).to(torch.float64)
        )
    expected = (accumulator / 12.0).to(torch.float32)
    assert reduced.payload == tensor_to_f32le(expected)


def test_single_chunk_reducer_rejects_malformed_slot_sets_and_payloads(
    model_and_registry: tuple[FashionMLP, TensorRegistry],
) -> None:
    model, registry = model_and_registry
    slots = _extract_all_slots(model, registry)
    chunk = registry.chunks[0]
    contributions = [(slot.slot_index, slot.chunks[0]) for slot in slots]

    with pytest.raises(TensorRuntimeError, match="exactly 12"):
        reduce_chunk_slot_gradients(contributions[:-1], chunk.chunk_id, registry)
    duplicate = contributions.copy()
    duplicate[-1] = (0, duplicate[-1][1])
    with pytest.raises(TensorRuntimeError, match="uniquely cover"):
        reduce_chunk_slot_gradients(duplicate, chunk.chunk_id, registry)
    malformed = contributions.copy()
    malformed[0] = cast(tuple[int, ChunkPayload], [0, malformed[0][1]])
    with pytest.raises(TensorRuntimeError, match=r"exact.*tuple"):
        reduce_chunk_slot_gradients(malformed, chunk.chunk_id, registry)
    wrong_chunk = contributions.copy()
    wrong_chunk[0] = (0, slots[0].chunks[1])
    with pytest.raises(TensorRuntimeError, match="different chunk_id"):
        reduce_chunk_slot_gradients(wrong_chunk, chunk.chunk_id, registry)
    short = contributions.copy()
    short[0] = (0, replace(short[0][1], payload=b""))
    with pytest.raises(TensorRuntimeError, match="wrong byte length"):
        reduce_chunk_slot_gradients(short, chunk.chunk_id, registry)
    nonfinite = contributions.copy()
    nonfinite_payload = struct.pack("<f", math.inf) + nonfinite[0][1].payload[4:]
    nonfinite[0] = (0, replace(nonfinite[0][1], payload=nonfinite_payload))
    with pytest.raises(TensorRuntimeError, match="non-finite"):
        reduce_chunk_slot_gradients(nonfinite, chunk.chunk_id, registry)
    with pytest.raises(TensorRuntimeError, match="registry"):
        reduce_chunk_slot_gradients(
            contributions,
            chunk.chunk_id,
            cast(TensorRegistry, object()),
        )


def test_model_and_training_payload_roots_equal_live_roots(
    model_and_registry: tuple[FashionMLP, TensorRegistry],
) -> None:
    model, registry = model_and_registry
    states = registry.initialize_owned_state(model, world_size=1, rank=0)
    chunks = tuple(ChunkPayload(state.chunk_id, state.parameter) for state in states)
    hyperparameters = AdamWHyperparameters()

    assert model_state_root_from_chunks(chunks, registry) == model_state_root(model, registry)
    assert training_state_root_from_payloads(chunks, states, registry, hyperparameters) == (
        training_state_root(model, states, registry, hyperparameters)
    )

    changed_bytes = bytearray(chunks[0].payload)
    changed_bytes[0] ^= 1
    changed = (replace(chunks[0], payload=bytes(changed_bytes)), *chunks[1:])
    assert model_state_root_from_chunks(changed, registry) != model_state_root_from_chunks(
        chunks, registry
    )
    with pytest.raises(TensorRuntimeError, match="do not match"):
        training_state_root_from_payloads(changed, states, registry, hyperparameters)
    with pytest.raises(TensorRuntimeError, match="complete registry"):
        model_state_root_from_chunks(chunks[:-1], registry)
    with pytest.raises(TensorRuntimeError, match="complete optimizer state"):
        training_state_root_from_payloads(chunks, states[:-1], registry, hyperparameters)


def test_owner_state_root_binds_canonical_topology_step_and_configuration(
    model_and_registry: tuple[FashionMLP, TensorRegistry],
) -> None:
    model, registry = model_and_registry
    hyperparameters = AdamWHyperparameters()
    roots: list[str] = []
    for rank in range(4):
        states = registry.initialize_owned_state(model, world_size=4, rank=rank)
        root = owner_state_root(
            states,
            registry,
            hyperparameters,
            world_size=4,
            rank=rank,
            expected_step=0,
        )
        assert root == owner_state_root(
            states,
            registry,
            hyperparameters,
            world_size=4,
            rank=rank,
            expected_step=0,
        )
        roots.append(root)
    assert len(set(roots)) == 4

    states = registry.initialize_owned_state(model, world_size=4, rank=0)
    assert (
        owner_state_root(
            states,
            registry,
            AdamWHyperparameters(weight_decay=0.0),
            world_size=4,
            rank=0,
            expected_step=0,
        )
        != roots[0]
    )
    empty = registry.initialize_owned_state(model, world_size=32, rank=31)
    assert empty == ()
    assert (
        len(
            owner_state_root(
                empty,
                registry,
                hyperparameters,
                world_size=32,
                rank=31,
                expected_step=17,
            )
        )
        == 64
    )


def test_owner_state_root_rejects_noncanonical_coverage_order_step_and_payload(
    model_and_registry: tuple[FashionMLP, TensorRegistry],
) -> None:
    model, registry = model_and_registry
    hyperparameters = AdamWHyperparameters()
    states = registry.initialize_owned_state(model, world_size=2, rank=0)

    def root(candidate: Sequence[TensorAdamWChunkState]) -> str:
        return owner_state_root(
            candidate,
            registry,
            hyperparameters,
            world_size=2,
            rank=0,
            expected_step=0,
        )

    with pytest.raises(TensorRuntimeError, match="ownership range"):
        root(states[:-1])
    with pytest.raises(TensorRuntimeError, match="ownership order"):
        root(tuple(reversed(states)))
    with pytest.raises(TensorRuntimeError, match="expected_step"):
        root((replace(states[0], step=1), *states[1:]))
    with pytest.raises(TensorRuntimeError, match="wrong byte length"):
        root((replace(states[0], first_moment=b""), *states[1:]))
    with pytest.raises(TensorRuntimeError, match="owner topology"):
        owner_state_root(
            (),
            registry,
            hyperparameters,
            world_size=0,
            rank=0,
            expected_step=0,
        )
    with pytest.raises(TensorRuntimeError, match="rank"):
        owner_state_root(
            (),
            registry,
            hyperparameters,
            world_size=2,
            rank=2,
            expected_step=0,
        )


def _logical_root(
    *,
    run_id: str = "run-001",
    config: str = "1" * 64,
    dataset: str = "2" * 64,
    model_schema: str = "3" * 64,
    step: int = 17,
    cursor: str = "4" * 64,
    model: str = "5" * 64,
    optimizer: str = "6" * 64,
) -> str:
    return logical_run_state_root(
        run_id=run_id,
        config_sha256=config,
        dataset_sha256=dataset,
        model_schema_sha256=model_schema,
        global_step=step,
        next_cursor_sha256=cursor,
        model_root=model,
        optimizer_root=optimizer,
    )


def test_logical_run_state_root_binds_every_identity_field() -> None:
    baseline = _logical_root()
    assert len(baseline) == 64
    assert baseline == _logical_root()
    variants = (
        _logical_root(run_id="run-002"),
        _logical_root(config="7" * 64),
        _logical_root(dataset="7" * 64),
        _logical_root(model_schema="7" * 64),
        _logical_root(step=18),
        _logical_root(cursor="7" * 64),
        _logical_root(model="7" * 64),
        _logical_root(optimizer="7" * 64),
    )
    assert all(root != baseline for root in variants)
    with pytest.raises(TensorRuntimeError, match="run_id"):
        _logical_root(run_id="")
    with pytest.raises(TensorRuntimeError, match="config_sha256"):
        _logical_root(config="invalid")
    with pytest.raises(TensorRuntimeError, match="global_step"):
        _logical_root(step=-1)
