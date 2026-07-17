from __future__ import annotations

import os
import struct
import subprocess
import sys
from collections.abc import Iterator, Sequence
from dataclasses import replace
from pathlib import Path
from typing import TypeVar, cast, overload

import pytest

from shardlift.adamw import AdamWHyperparameters
from shardlift.errors import TensorRuntimeError as SharedTensorRuntimeError
from shardlift.ledger import step_cursor_sha256
from shardlift.model_spec import ModelSpec
from shardlift.placement import ChunkSpec, balanced_ownership, build_chunk_registry
from shardlift.state_roots import (
    ChunkPayload,
    StateRootRegistry,
    TensorAdamWChunkState,
    TensorRuntimeError,
    logical_run_state_root,
    model_state_root_from_chunks,
    optimizer_state_root,
    owner_state_root,
    training_state_root_from_payloads,
    training_state_root_from_roots,
    validate_f32le_payload,
)

MODEL_ROOT = "4dc9aa5b0bf0e15877d7090691b4b9506f875d7fb09644e013daa887a0926e02"
OPTIMIZER_ROOT = "22737c070f8b127d4f491296b484d4332593c04429153839fea61b4ae8d4ff27"
TRAINING_ROOT = "a08f0945a3ab2ce953cc26da894a50e4bb55b64e1028b20c86d577565bb6e9b8"
OWNER_ROOTS = (
    "114bf253c1bc4e9c86ef3dcaa913a3ec8c6c3a86c1e9ee75837f911b0584bb3a",
    "c103679c4c3f77c9d770177ae8fbe3fed985d27ca2309df00b26dcc0d96c1fd6",
    "076110ce2bf8b5dd2f0109a4712881c9c9478fae96d0a245bea03c026838bb10",
    "fc522c44cef066f24f7ee1871076565b74518877933b85945a83dc1280b5b390",
)

STRONG_MODEL_ROOT = "2003bfa9b11dcae8b6fb5cfa52b1d6ed405667f0898a798cf93c0e475319fb88"
STRONG_OPTIMIZER_ROOT = "9d9960e275629eefdc20221328d8c26551cbb9595bf389fe6f03cf4c3a7c4736"
STRONG_TRAINING_ROOT = "4ab30651a5a9452459833a703a3737f357bc6aab7b33be52ed186f218342d566"
STRONG_OWNER_ROOTS = (
    "440fd4daaec219c38b241cb7a215948cefad3e7f205aac9852d28b87c068bb1c",
    "b05b20f0bd3e967380ddcf9ac4c46871ddf9884bf087e356c595d5d39b036e39",
    "cef6480c22911e736e010d2879ec4642eeda4f6952099321d60dd6f447a87c63",
    "441c77fdc4b868a725c3bfd1e2ab09a57be1ccb41caaa0a4384b0f19dbd35d22",
)

_PARAMETER_BITS = (
    0x00000000,
    0x80000000,
    0x00000001,
    0x80000001,
    0x00800000,
    0x80800000,
    0x3F800000,
    0xC0200000,
    0x7F7FFFFF,
    0xFF7FFFFF,
)
_FIRST_MOMENT_BITS = (
    0x3E800000,
    0xBE800000,
    0x40490FDB,
    0xC0490FDB,
    0x00000002,
    0x80000002,
    0x7F000000,
    0xFF000000,
)
_SECOND_MOMENT_BITS = (
    0x00000000,
    0x80000000,
    0x00000001,
    0x007FFFFF,
    0x00800000,
    0x3F000000,
    0x3F800000,
    0x7F7FFFFF,
)
_NONFINITE_BITS = (
    0x7F800000,
    0xFF800000,
    0x7F800001,
    0xFF800001,
    0x7FBFFFFF,
    0xFFBFFFFF,
    0x7FC00000,
    0xFFC00000,
    0x7FFFFFFF,
    0xFFFFFFFF,
)
_NEGATIVE_FINITE_BITS = (
    0x80000001,
    0x807FFFFF,
    0x80800000,
    0xBF800000,
    0xFF7FFFFF,
)
_NONNEGATIVE_FINITE_BITS = (
    0x00000000,
    0x80000000,
    0x00000001,
    0x007FFFFF,
    0x00800000,
    0x7F7FFFFF,
)

RootFixture = tuple[
    StateRootRegistry,
    tuple[ChunkPayload, ...],
    tuple[TensorAdamWChunkState, ...],
]


def _encode_pattern(
    pattern: tuple[int, ...],
    ordinal: int,
    count: int,
    *,
    stride: int,
    offset: int,
) -> bytes:
    return b"".join(
        struct.pack("<I", pattern[(ordinal * offset + index * stride) % len(pattern)])
        for index in range(count)
    )


def _strong_fixture() -> RootFixture:
    registry = StateRootRegistry(model_spec=ModelSpec(), chunk_elements=4096)
    payloads: list[ChunkPayload] = []
    states: list[TensorAdamWChunkState] = []
    for chunk in registry.chunks:
        count = chunk.element_end - chunk.element_start
        ordinal = chunk.ordinal
        parameter = _encode_pattern(
            _PARAMETER_BITS,
            ordinal,
            count,
            stride=1,
            offset=3,
        )
        first_moment = _encode_pattern(
            _FIRST_MOMENT_BITS,
            ordinal,
            count,
            stride=3,
            offset=5,
        )
        second_moment = _encode_pattern(
            _SECOND_MOMENT_BITS,
            ordinal,
            count,
            stride=5,
            offset=7,
        )
        payloads.append(ChunkPayload(chunk.chunk_id, parameter))
        states.append(
            TensorAdamWChunkState(
                chunk.chunk_id,
                parameter,
                first_moment,
                second_moment,
                17,
            )
        )
    return registry, tuple(payloads), tuple(states)


@pytest.fixture(scope="module")
def strong_fixture() -> RootFixture:
    return _strong_fixture()


def test_historical_28_chunk_repeated_value_goldens_are_frozen() -> None:
    registry = StateRootRegistry(model_spec=ModelSpec(), chunk_elements=4096)
    payloads: list[ChunkPayload] = []
    states: list[TensorAdamWChunkState] = []
    for chunk in registry.chunks:
        count = chunk.element_end - chunk.element_start
        ordinal = chunk.ordinal
        parameter = struct.pack("<f", float((ordinal % 7) - 3)) * count
        first_moment = struct.pack("<f", float(ordinal) / 16.0) * count
        second_moment = struct.pack("<f", float(ordinal + 1) / 32.0) * count
        payloads.append(ChunkPayload(chunk.chunk_id, parameter))
        states.append(
            TensorAdamWChunkState(
                chunk.chunk_id,
                parameter,
                first_moment,
                second_moment,
                17,
            )
        )
    frozen_payloads = tuple(payloads)
    frozen_states = tuple(states)
    hyperparameters = AdamWHyperparameters()

    assert len(registry.chunks) == 28
    assert model_state_root_from_chunks(frozen_payloads, registry) == MODEL_ROOT
    assert optimizer_state_root(frozen_states, registry, hyperparameters) == OPTIMIZER_ROOT
    assert (
        training_state_root_from_payloads(
            frozen_payloads,
            frozen_states,
            registry,
            hyperparameters,
        )
        == TRAINING_ROOT
    )
    assert training_state_root_from_roots(MODEL_ROOT, OPTIMIZER_ROOT, registry) == TRAINING_ROOT
    ownership = balanced_ownership(len(registry.chunks), 4)
    assert (
        tuple(
            owner_state_root(
                frozen_states[owner.start : owner.end],
                registry,
                hyperparameters,
                world_size=4,
                rank=rank,
                expected_step=17,
            )
            for rank, owner in enumerate(ownership)
        )
        == OWNER_ROOTS
    )


def test_raw_bit_patterns_freeze_element_order_and_all_authoritative_roots(
    strong_fixture: RootFixture,
) -> None:
    registry, payloads, states = strong_fixture
    hyperparameters = AdamWHyperparameters()

    assert len(registry.chunks) == 28
    assert model_state_root_from_chunks(payloads, registry) == STRONG_MODEL_ROOT
    assert optimizer_state_root(states, registry, hyperparameters) == STRONG_OPTIMIZER_ROOT
    assert (
        training_state_root_from_payloads(payloads, states, registry, hyperparameters)
        == STRONG_TRAINING_ROOT
    )
    ownership = balanced_ownership(len(registry.chunks), 4)
    assert (
        tuple(
            owner_state_root(
                states[owner.start : owner.end],
                registry,
                hyperparameters,
                world_size=4,
                rank=rank,
                expected_step=17,
            )
            for rank, owner in enumerate(ownership)
        )
        == STRONG_OWNER_ROOTS
    )
    assert (
        owner_state_root(
            (),
            registry,
            hyperparameters,
            world_size=32,
            rank=31,
            expected_step=17,
        )
        == "ba2bde7b3e303fcce6795ca2d7b99128993e6b23d13e0364a83bba7f991263c8"
    )

    assert (
        logical_run_state_root(
            run_id="a" * 64,
            config_sha256="1" * 64,
            dataset_sha256="2" * 64,
            model_schema_sha256=registry.model_schema_sha256,
            global_step=17,
            next_cursor_sha256=step_cursor_sha256(epoch=1, batch=2),
            model_root=STRONG_MODEL_ROOT,
            optimizer_root=STRONG_OPTIMIZER_ROOT,
        )
        == "e2d1726bc0647a32c41933768bfea89dff84a0a10996f98d964cd1be410e76e6"
    )


@pytest.mark.parametrize("bits", _NONFINITE_BITS)
def test_f32le_validation_rejects_every_nonfinite_bit_category(bits: int) -> None:
    with pytest.raises(TensorRuntimeError, match="non-finite"):
        validate_f32le_payload(struct.pack("<I", bits), 1)


def test_model_roots_reject_nonfinite_values_across_chunk_boundaries(
    strong_fixture: RootFixture,
) -> None:
    registry, payloads, _ = strong_fixture
    locations = (
        (0, 0),
        (len(payloads) // 2, len(payloads[len(payloads) // 2].payload) // 8 * 4),
        (len(payloads) - 1, len(payloads[-1].payload) - 4),
    )
    for chunk_index, offset in locations:
        original = payloads[chunk_index].payload
        malformed = original[:offset] + struct.pack("<I", 0x7FC00000) + original[offset + 4 :]
        candidates = list(payloads)
        candidates[chunk_index] = replace(payloads[chunk_index], payload=malformed)
        with pytest.raises(TensorRuntimeError, match="non-finite"):
            model_state_root_from_chunks(tuple(candidates), registry)


@pytest.mark.parametrize("delta", (-4, -3, -2, -1, 1, 2, 3, 4))
def test_f32le_validation_rejects_every_nearby_wrong_length(delta: int) -> None:
    expected_elements = 2
    correct_length = expected_elements * 4
    candidate = b"\x00" * (correct_length + delta)
    with pytest.raises(TensorRuntimeError, match="wrong byte length"):
        validate_f32le_payload(candidate, expected_elements)


@pytest.mark.parametrize("candidate", (bytearray(4), memoryview(b"\x00" * 4)))
def test_f32le_validation_rejects_non_bytes(candidate: object) -> None:
    with pytest.raises(TensorRuntimeError, match="exact bytes"):
        validate_f32le_payload(cast(bytes, candidate), 1)


@pytest.mark.parametrize("bits", _NEGATIVE_FINITE_BITS)
def test_f32le_validation_rejects_every_negative_second_moment_category(bits: int) -> None:
    with pytest.raises(TensorRuntimeError, match="non-negative"):
        validate_f32le_payload(struct.pack("<I", bits), 1, non_negative=True)


@pytest.mark.parametrize("bits", _NONNEGATIVE_FINITE_BITS)
def test_f32le_validation_accepts_nonnegative_boundaries_and_negative_zero(bits: int) -> None:
    payload = struct.pack("<I", bits)
    assert validate_f32le_payload(payload, 1, non_negative=True) is payload


def test_negative_second_moments_fail_all_optimizer_bearing_roots(
    strong_fixture: RootFixture,
) -> None:
    registry, payloads, states = strong_fixture
    negative_second = states[-1].second_moment[:-4] + struct.pack("<I", 0x80000001)
    invalid_states = (*states[:-1], replace(states[-1], second_moment=negative_second))
    hyperparameters = AdamWHyperparameters()

    with pytest.raises(TensorRuntimeError, match=r"second moment.*non-negative"):
        optimizer_state_root(invalid_states, registry, hyperparameters)
    owner = balanced_ownership(len(registry.chunks), 4)[-1]
    with pytest.raises(TensorRuntimeError, match=r"second moment.*non-negative"):
        owner_state_root(
            invalid_states[owner.start : owner.end],
            registry,
            hyperparameters,
            world_size=4,
            rank=3,
            expected_step=17,
        )
    with pytest.raises(TensorRuntimeError, match=r"second moment.*non-negative"):
        training_state_root_from_payloads(
            payloads,
            invalid_states,
            registry,
            hyperparameters,
        )


def test_optimizer_root_rejects_nonfinite_values_in_every_state_role(
    strong_fixture: RootFixture,
) -> None:
    registry, _, states = strong_fixture
    hyperparameters = AdamWHyperparameters()
    nonfinite = struct.pack("<I", 0x7FC00000)
    final = states[-1]
    candidates = (
        replace(final, parameter=final.parameter[:-4] + nonfinite),
        replace(final, first_moment=final.first_moment[:-4] + nonfinite),
        replace(final, second_moment=final.second_moment[:-4] + nonfinite),
    )
    for candidate in candidates:
        with pytest.raises(TensorRuntimeError, match="non-finite"):
            optimizer_state_root((*states[:-1], candidate), registry, hyperparameters)


def test_negative_first_moments_and_parameters_remain_valid(
    strong_fixture: RootFixture,
) -> None:
    registry, payloads, states = strong_fixture
    negative_first = struct.pack("<f", -1.0) + states[0].first_moment[4:]
    changed_states = (replace(states[0], first_moment=negative_first), *states[1:])
    hyperparameters = AdamWHyperparameters()

    assert optimizer_state_root(changed_states, registry, hyperparameters) != STRONG_OPTIMIZER_ROOT
    assert (
        training_state_root_from_payloads(
            payloads,
            changed_states,
            registry,
            hyperparameters,
        )
        != STRONG_TRAINING_ROOT
    )


def test_negative_zero_second_moment_is_valid_and_hashed_byte_exactly(
    strong_fixture: RootFixture,
) -> None:
    registry, _, states = strong_fixture
    zeros = b"\x00" * len(states[0].second_moment)
    negative_zero = struct.pack("<f", -0.0) + zeros[4:]
    positive_states = (replace(states[0], second_moment=zeros), *states[1:])
    negative_zero_states = (replace(states[0], second_moment=negative_zero), *states[1:])
    hyperparameters = AdamWHyperparameters()

    assert (
        validate_f32le_payload(
            negative_zero,
            len(negative_zero) // 4,
            non_negative=True,
        )
        is negative_zero
    )
    positive_root = optimizer_state_root(positive_states, registry, hyperparameters)
    negative_zero_root = optimizer_state_root(negative_zero_states, registry, hyperparameters)
    assert positive_root != negative_zero_root


def test_mixed_optimizer_steps_are_distinct_raw_identity_not_checkpoint_validation(
    strong_fixture: RootFixture,
) -> None:
    registry, payloads, states = strong_fixture
    hyperparameters = AdamWHyperparameters()
    mixed_states = (replace(states[0], step=18), *states[1:])

    assert optimizer_state_root(mixed_states, registry, hyperparameters) != STRONG_OPTIMIZER_ROOT
    assert (
        training_state_root_from_payloads(
            payloads,
            mixed_states,
            registry,
            hyperparameters,
        )
        != STRONG_TRAINING_ROOT
    )


def test_pure_and_legacy_classes_errors_and_adapters_share_identity(
    strong_fixture: RootFixture,
) -> None:
    import shardlift.tensor_runtime as tensor_runtime

    registry, payloads, states = strong_fixture
    legacy_registry = tensor_runtime.TensorRegistry(
        registry.model_spec,
        registry.chunks,
        registry.chunk_elements,
    )
    hyperparameters = AdamWHyperparameters()

    assert TensorRuntimeError is SharedTensorRuntimeError
    assert tensor_runtime.TensorRuntimeError is TensorRuntimeError
    assert tensor_runtime.ChunkPayload is ChunkPayload
    assert tensor_runtime.TensorAdamWChunkState is TensorAdamWChunkState
    assert tensor_runtime.logical_run_state_root is logical_run_state_root
    assert legacy_registry.state_root_registry == registry
    assert tensor_runtime.model_state_root_from_chunks(payloads, legacy_registry) == (
        model_state_root_from_chunks(payloads, registry)
    )
    assert tensor_runtime.optimizer_state_root(states, legacy_registry, hyperparameters) == (
        optimizer_state_root(states, registry, hyperparameters)
    )
    assert tensor_runtime.training_state_root_from_payloads(
        payloads,
        states,
        legacy_registry,
        hyperparameters,
    ) == training_state_root_from_payloads(payloads, states, registry, hyperparameters)


def test_legacy_registry_rejects_empty_or_alternate_self_consistent_chunks() -> None:
    from shardlift.tensor_runtime import TensorRegistry

    spec = ModelSpec()
    with pytest.raises(TensorRuntimeError, match="invalid placement"):
        TensorRegistry(spec, (), 4096)
    alternate = build_chunk_registry(
        (("attacker", (4,)),),
        model_schema_sha256=spec.sha256,
        chunk_elements=4096,
    )
    with pytest.raises(TensorRuntimeError, match="invalid placement"):
        TensorRegistry(spec, alternate, 4096)

    tampered = ModelSpec()
    object.__setattr__(tampered, "hidden_features", 127)
    with pytest.raises(TensorRuntimeError, match="model_spec"):
        StateRootRegistry(model_spec=tampered, chunk_elements=4096)


def test_legacy_registry_rejects_objects_that_spoof_chunk_equality() -> None:
    from shardlift.tensor_runtime import TensorRegistry

    class AlwaysEqual:
        def __eq__(self, other: object) -> bool:
            return True

    canonical = StateRootRegistry(model_spec=ModelSpec(), chunk_elements=4096)
    spoofed = cast(
        tuple[ChunkSpec, ...],
        tuple(AlwaysEqual() for _ in canonical.chunks),
    )

    with pytest.raises(TensorRuntimeError, match="invalid placement"):
        TensorRegistry(ModelSpec(), spoofed, 4096)

    tampered = replace(canonical.chunks[0])
    object.__setattr__(tampered, "parameter_name", AlwaysEqual())
    spoofed_fields = (tampered, *canonical.chunks[1:])

    with pytest.raises(TensorRuntimeError, match="invalid placement"):
        TensorRegistry(ModelSpec(), spoofed_fields, 4096)


class _IntSubclass(int):
    pass


class _StrSubclass(str):
    pass


def test_pure_boundary_rejects_primitive_subclasses() -> None:
    with pytest.raises(TensorRuntimeError, match=r"step.*integer"):
        TensorAdamWChunkState("0" * 64, b"", b"", b"", _IntSubclass(0))
    with pytest.raises(TensorRuntimeError, match="run_id"):
        logical_run_state_root(
            run_id=_StrSubclass("run"),
            config_sha256="1" * 64,
            dataset_sha256="2" * 64,
            model_schema_sha256="3" * 64,
            global_step=0,
            next_cursor_sha256="4" * 64,
            model_root="5" * 64,
            optimizer_root="6" * 64,
        )
    with pytest.raises(TensorRuntimeError, match=r"global_step.*integer"):
        logical_run_state_root(
            run_id="run",
            config_sha256="1" * 64,
            dataset_sha256="2" * 64,
            model_schema_sha256="3" * 64,
            global_step=_IntSubclass(0),
            next_cursor_sha256="4" * 64,
            model_root="5" * 64,
            optimizer_root="6" * 64,
        )


def test_pure_boundary_rejects_domain_type_subclasses(strong_fixture: RootFixture) -> None:
    registry, payloads, states = strong_fixture

    class ModelSpecSubclass(ModelSpec):
        pass

    class HyperparametersSubclass(AdamWHyperparameters):
        pass

    class ChunkPayloadSubclass(ChunkPayload):
        pass

    class ChunkStateSubclass(TensorAdamWChunkState):
        pass

    class RegistrySubclass(StateRootRegistry):
        pass

    with pytest.raises(TensorRuntimeError, match="model_spec"):
        StateRootRegistry(model_spec=ModelSpecSubclass(), chunk_elements=4096)
    with pytest.raises(TensorRuntimeError, match="hyperparameters"):
        optimizer_state_root(states, registry, HyperparametersSubclass())
    with pytest.raises(TensorRuntimeError, match="only ChunkPayload"):
        model_state_root_from_chunks(
            (
                ChunkPayloadSubclass(payloads[0].chunk_id, payloads[0].payload),
                *payloads[1:],
            ),
            registry,
        )
    with pytest.raises(TensorRuntimeError, match="complete chunk state"):
        optimizer_state_root(
            (
                ChunkStateSubclass(
                    states[0].chunk_id,
                    states[0].parameter,
                    states[0].first_moment,
                    states[0].second_moment,
                    states[0].step,
                ),
                *states[1:],
            ),
            registry,
            AdamWHyperparameters(),
        )
    with pytest.raises(TensorRuntimeError, match="StateRootRegistry"):
        model_state_root_from_chunks(
            payloads,
            RegistrySubclass(model_spec=ModelSpec(), chunk_elements=4096),
        )


_T = TypeVar("_T")


class _SinglePassSequence(Sequence[_T]):
    def __init__(self, values: tuple[_T, ...]) -> None:
        self._values = values
        self.iterations = 0

    def __len__(self) -> int:
        return len(self._values)

    @overload
    def __getitem__(self, index: int) -> _T: ...

    @overload
    def __getitem__(self, index: slice) -> Sequence[_T]: ...

    def __getitem__(self, index: int | slice) -> _T | Sequence[_T]:
        return self._values[index]

    def __iter__(self) -> Iterator[_T]:
        self.iterations += 1
        if self.iterations > 1:
            raise AssertionError("external sequence was consumed more than once")
        return iter(self._values)


def test_external_sequences_are_snapshotted_once(strong_fixture: RootFixture) -> None:
    registry, payloads, states = strong_fixture
    hyperparameters = AdamWHyperparameters()
    model_sequence = _SinglePassSequence(payloads)
    state_sequence = _SinglePassSequence(states)

    assert (
        training_state_root_from_payloads(
            model_sequence,
            state_sequence,
            registry,
            hyperparameters,
        )
        == STRONG_TRAINING_ROOT
    )
    assert model_sequence.iterations == state_sequence.iterations == 1


def test_torch_blocked_process_computes_authoritative_root() -> None:
    repository = Path(__file__).resolve().parents[1]
    environment = os.environ.copy()
    source_path = os.fspath(repository / "src")
    environment["PYTHONPATH"] = source_path
    script = f"""
import builtins
import struct
import sys

real_import = builtins.__import__

def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
    if name == "torch" or name.startswith("torch."):
        raise AssertionError("state_roots attempted to import torch")
    return real_import(name, globals, locals, fromlist, level)

builtins.__import__ = guarded_import

from shardlift.adamw import AdamWHyperparameters
from shardlift.ledger import step_cursor_sha256
from shardlift.model_spec import ModelSpec
from shardlift.placement import balanced_ownership
from shardlift.state_roots import (
    ChunkPayload,
    StateRootRegistry,
    TensorAdamWChunkState,
    logical_run_state_root,
    model_state_root_from_chunks,
    optimizer_state_root,
    owner_state_root,
    training_state_root_from_payloads,
)

U32 = struct.Struct("<I")
P = {_PARAMETER_BITS!r}
M = {_FIRST_MOMENT_BITS!r}
V = {_SECOND_MOMENT_BITS!r}

def encoded(pattern, ordinal, count, stride, offset):
    return b"".join(
        U32.pack(pattern[(ordinal * offset + index * stride) % len(pattern)])
        for index in range(count)
    )

registry = StateRootRegistry(model_spec=ModelSpec(), chunk_elements=4096)
payloads = []
states = []
for chunk in registry.chunks:
    count = chunk.element_end - chunk.element_start
    parameter = encoded(P, chunk.ordinal, count, 1, 3)
    first_moment = encoded(M, chunk.ordinal, count, 3, 5)
    second_moment = encoded(V, chunk.ordinal, count, 5, 7)
    payloads.append(ChunkPayload(chunk.chunk_id, parameter))
    states.append(
        TensorAdamWChunkState(
            chunk.chunk_id,
            parameter,
            first_moment,
            second_moment,
            17,
        )
    )

payloads = tuple(payloads)
states = tuple(states)
hyperparameters = AdamWHyperparameters()
model_root = model_state_root_from_chunks(payloads, registry)
optimizer_root = optimizer_state_root(states, registry, hyperparameters)

assert len(registry.chunks) == 28
assert model_root == "{STRONG_MODEL_ROOT}"
assert optimizer_root == "{STRONG_OPTIMIZER_ROOT}"
assert training_state_root_from_payloads(
    payloads,
    states,
    registry,
    hyperparameters,
) == "{STRONG_TRAINING_ROOT}"
ownership = balanced_ownership(len(registry.chunks), 4)
owner_roots = tuple(
    owner_state_root(
        states[owner.start:owner.end],
        registry,
        hyperparameters,
        world_size=4,
        rank=rank,
        expected_step=17,
    )
    for rank, owner in enumerate(ownership)
)
assert owner_roots == {STRONG_OWNER_ROOTS!r}
assert owner_state_root(
    (),
    registry,
    hyperparameters,
    world_size=32,
    rank=31,
    expected_step=17,
) == "ba2bde7b3e303fcce6795ca2d7b99128993e6b23d13e0364a83bba7f991263c8"
assert logical_run_state_root(
    run_id="a" * 64,
    config_sha256="1" * 64,
    dataset_sha256="2" * 64,
    model_schema_sha256=registry.model_schema_sha256,
    global_step=17,
    next_cursor_sha256=step_cursor_sha256(epoch=1, batch=2),
    model_root=model_root,
    optimizer_root=optimizer_root,
) == "e2d1726bc0647a32c41933768bfea89dff84a0a10996f98d964cd1be410e76e6"
assert sys.flags.no_site == 1
assert not any(name == "torch" or name.startswith("torch.") for name in sys.modules)
assert "shardlift.tensor_runtime" not in sys.modules
"""
    completed = subprocess.run(
        [sys.executable, "-S", "-c", script],
        cwd=repository,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
        timeout=20.0,
    )

    assert completed.returncode == 0, completed.stdout + completed.stderr
