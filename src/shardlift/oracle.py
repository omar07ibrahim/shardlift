"""Monolithic one-step reference for ShardLift's frozen Fashion-MNIST lane.

The reference deliberately shares the canonical autograd and slot-reduction
contract with workers, but it does not call the tensor AdamW kernel.  Optimizer
state is decoded and encoded with this module's strict little-endian struct
codec, and every element is updated through the torch-free scalar core.
"""

from __future__ import annotations

import math
import struct
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final, cast

import torch
from torch import nn

from shardlift.adamw import adamw_update_scalar
from shardlift.ledger import BatchPlan, DataLedger, LedgerCursor, LedgerError
from shardlift.tensor_runtime import (
    MAX_STEP,
    ChunkPayload,
    FashionMLP,
    TensorAdamWChunkState,
    TensorRegistry,
    TensorRuntimeError,
    configure_deterministic_torch,
    extract_slot_gradients,
    model_state_root_from_chunks,
    optimizer_state_root,
    reduce_slot_gradients,
    training_state_root_from_payloads,
)
from shardlift.workload import MAX_MODEL_SEED, FashionMNISTWorkload, WorkloadError

_F32LE: Final = struct.Struct("<f")


class OracleError(ValueError):
    """An oracle input or intermediate state violates the frozen contract."""


@dataclass(frozen=True, slots=True)
class OracleStepResult:
    """Immutable topology-independent result of one monolithic optimizer step."""

    global_step: int
    next_cursor: LedgerCursor
    states: tuple[TensorAdamWChunkState, ...]
    model_chunks: tuple[ChunkPayload, ...]
    slot_losses: tuple[float, ...]
    model_root: str
    optimizer_root: str
    training_root: str


def _decode_f32le(
    payload: bytes,
    *,
    element_count: int,
    name: str,
    non_negative: bool = False,
) -> tuple[float, ...]:
    if type(payload) is not bytes:
        raise OracleError(f"{name} must be exact bytes")
    expected_bytes = element_count * _F32LE.size
    if len(payload) != expected_bytes:
        raise OracleError(f"{name} byte length does not match its logical chunk")
    values: list[float] = []
    for index, unpacked in enumerate(_F32LE.iter_unpack(payload)):
        value = float(unpacked[0])
        if not math.isfinite(value):
            raise OracleError(f"{name}[{index}] must be finite float32")
        if non_negative and value < 0.0:
            raise OracleError(f"{name}[{index}] must be non-negative")
        values.append(value)
    return tuple(values)


def _encode_f32le(values: Sequence[float], *, name: str) -> bytes:
    encoded = bytearray()
    for index, value in enumerate(values):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise OracleError(f"{name}[{index}] must be numeric")
        converted = float(value)
        if not math.isfinite(converted):
            raise OracleError(f"{name}[{index}] must be finite")
        try:
            item = _F32LE.pack(converted)
        except (OverflowError, struct.error) as error:
            raise OracleError(f"{name}[{index}] must be representable as float32") from error
        encoded.extend(item)
    return bytes(encoded)


def _parameter_map(model: nn.Module, registry: TensorRegistry) -> dict[str, nn.Parameter]:
    registry.validate_model(model)
    parameters = dict(model.named_parameters(recurse=True, remove_duplicate=False))
    return parameters


def _model_chunks(model: nn.Module, registry: TensorRegistry) -> tuple[ChunkPayload, ...]:
    parameters = _parameter_map(model, registry)
    chunks: list[ChunkPayload] = []
    for chunk in registry.chunks:
        parameter = parameters[chunk.parameter_name].detach().reshape(-1)
        values = parameter[chunk.element_start : chunk.element_end].tolist()
        chunks.append(
            ChunkPayload(
                chunk.chunk_id,
                _encode_f32le(values, name=f"model chunk {chunk.ordinal}"),
            )
        )
    return tuple(chunks)


def _initial_states(
    model: nn.Module,
    registry: TensorRegistry,
) -> tuple[TensorAdamWChunkState, ...]:
    states: list[TensorAdamWChunkState] = []
    for chunk in _model_chunks(model, registry):
        zeros = b"\x00" * len(chunk.payload)
        states.append(
            TensorAdamWChunkState(
                chunk.chunk_id,
                chunk.payload,
                zeros,
                zeros,
                0,
            )
        )
    return tuple(states)


def _validate_prior_states(
    prior_states: object,
    registry: TensorRegistry,
    *,
    expected_step: int,
) -> tuple[TensorAdamWChunkState, ...]:
    if isinstance(prior_states, (str, bytes, bytearray)) or not isinstance(prior_states, Sequence):
        raise OracleError("prior_states must be a sequence")
    raw_states = tuple(prior_states)
    if len(raw_states) != len(registry.chunks):
        raise OracleError("prior_states must cover the complete chunk registry")
    if not all(isinstance(state, TensorAdamWChunkState) for state in raw_states):
        raise OracleError("prior_states must contain only TensorAdamWChunkState values")
    states = cast(tuple[TensorAdamWChunkState, ...], raw_states)
    for chunk, state in zip(registry.chunks, states, strict=True):
        if state.chunk_id != chunk.chunk_id:
            raise OracleError("prior_states must follow complete registry order")
        if state.step != expected_step:
            raise OracleError("prior state step does not match the batch cursor")
        element_count = chunk.element_end - chunk.element_start
        _decode_f32le(
            state.parameter,
            element_count=element_count,
            name=f"parameter chunk {chunk.ordinal}",
        )
        _decode_f32le(
            state.first_moment,
            element_count=element_count,
            name=f"first moment chunk {chunk.ordinal}",
        )
        _decode_f32le(
            state.second_moment,
            element_count=element_count,
            name=f"second moment chunk {chunk.ordinal}",
            non_negative=True,
        )
    return states


def _load_state_parameters(
    model: nn.Module,
    registry: TensorRegistry,
    states: Sequence[TensorAdamWChunkState],
) -> None:
    parameters = _parameter_map(model, registry)
    decoded: list[tuple[float, ...]] = []
    for chunk, state in zip(registry.chunks, states, strict=True):
        decoded.append(
            _decode_f32le(
                state.parameter,
                element_count=chunk.element_end - chunk.element_start,
                name=f"parameter chunk {chunk.ordinal}",
            )
        )
    with torch.no_grad():
        for chunk, values in zip(registry.chunks, decoded, strict=True):
            parameter = parameters[chunk.parameter_name].reshape(-1)
            value = torch.tensor(values, dtype=torch.float32, device="cpu")
            parameter[chunk.element_start : chunk.element_end].copy_(value)
    registry.validate_model(model)
    loaded = _model_chunks(model, registry)
    if any(chunk.payload != state.parameter for chunk, state in zip(loaded, states, strict=True)):
        raise OracleError("loaded model bytes do not match prior optimizer parameters")


def _update_states_scalar(
    states: Sequence[TensorAdamWChunkState],
    gradients: Sequence[ChunkPayload],
    registry: TensorRegistry,
    workload: FashionMNISTWorkload,
    *,
    step: int,
) -> tuple[TensorAdamWChunkState, ...]:
    if len(states) != len(registry.chunks) or len(gradients) != len(registry.chunks):
        raise OracleError("state and gradient coverage must equal the complete registry")
    updated: list[TensorAdamWChunkState] = []
    for chunk, state, gradient in zip(registry.chunks, states, gradients, strict=True):
        if state.chunk_id != chunk.chunk_id or gradient.chunk_id != chunk.chunk_id:
            raise OracleError("state or gradient chunk order differs from the registry")
        element_count = chunk.element_end - chunk.element_start
        parameter = _decode_f32le(
            state.parameter,
            element_count=element_count,
            name=f"parameter chunk {chunk.ordinal}",
        )
        first_moment = _decode_f32le(
            state.first_moment,
            element_count=element_count,
            name=f"first moment chunk {chunk.ordinal}",
        )
        second_moment = _decode_f32le(
            state.second_moment,
            element_count=element_count,
            name=f"second moment chunk {chunk.ordinal}",
            non_negative=True,
        )
        gradient_values = _decode_f32le(
            gradient.payload,
            element_count=element_count,
            name=f"gradient chunk {chunk.ordinal}",
        )
        next_parameter: list[float] = []
        next_first: list[float] = []
        next_second: list[float] = []
        for values in zip(
            parameter,
            gradient_values,
            first_moment,
            second_moment,
            strict=True,
        ):
            value, first, second = adamw_update_scalar(
                *values,
                step=step,
                hyperparameters=workload.adamw,
            )
            next_parameter.append(value)
            next_first.append(first)
            next_second.append(second)
        updated.append(
            TensorAdamWChunkState(
                chunk.chunk_id,
                _encode_f32le(next_parameter, name=f"updated parameter chunk {chunk.ordinal}"),
                _encode_f32le(next_first, name=f"updated first moment chunk {chunk.ordinal}"),
                _encode_f32le(next_second, name=f"updated second moment chunk {chunk.ordinal}"),
                step,
            )
        )
    return tuple(updated)


def _run_oracle_step(
    workload: FashionMNISTWorkload,
    plan: BatchPlan,
    *,
    model_seed: int,
    prior_states: Sequence[TensorAdamWChunkState] | None,
) -> OracleStepResult:
    ledger = DataLedger(
        workload.sample_ids,
        run_seed=workload.run_seed,
        dataset_sha256=workload.dataset_sha256,
        config_sha256=workload.config_sha256,
    )
    ledger.validate_plan(plan)
    prior_step = plan.cursor.epoch * ledger.batches_per_epoch + plan.cursor.batch
    if prior_step >= MAX_STEP:
        raise OracleError("batch cursor cannot advance the signed optimizer step")
    next_step = prior_step + 1

    configure_deterministic_torch(model_seed)
    model = FashionMLP(seed=model_seed)
    registry = TensorRegistry.from_model(model, model_spec=workload.model_spec)
    if prior_states is None:
        if prior_step != 0:
            raise OracleError("a non-initial cursor requires complete prior optimizer state")
        states = _initial_states(model, registry)
    else:
        states = _validate_prior_states(prior_states, registry, expected_step=prior_step)
        _load_state_parameters(model, registry, states)

    slot_gradients = []
    for slot in plan.slots:
        materialized = workload.materialize_slot(slot.sample_ids)
        slot_gradients.append(
            extract_slot_gradients(
                model,
                registry,
                materialized.inputs,
                materialized.targets,
                slot_index=slot.index,
            )
        )
    reduced = reduce_slot_gradients(tuple(slot_gradients), registry)
    updated_states = _update_states_scalar(
        states,
        reduced,
        registry,
        workload,
        step=next_step,
    )
    _load_state_parameters(model, registry, updated_states)
    model_chunks = _model_chunks(model, registry)

    model_root = model_state_root_from_chunks(model_chunks, registry)
    optimizer_root = optimizer_state_root(updated_states, registry, workload.adamw)
    training_root = training_state_root_from_payloads(
        model_chunks,
        updated_states,
        registry,
        workload.adamw,
    )
    return OracleStepResult(
        global_step=next_step,
        next_cursor=plan.next_cursor,
        states=updated_states,
        model_chunks=model_chunks,
        slot_losses=tuple(slot.loss for slot in slot_gradients),
        model_root=model_root,
        optimizer_root=optimizer_root,
        training_root=training_root,
    )


def _resolve_model_seed(workload: FashionMNISTWorkload, model_seed: int | None) -> int:
    if model_seed is None:
        return workload.model_seed
    if type(model_seed) is not int or not 0 <= model_seed <= MAX_MODEL_SEED:
        raise OracleError(f"model_seed must be an integer in [0, {MAX_MODEL_SEED}]")
    if model_seed != workload.model_seed:
        raise OracleError("model_seed does not match the workload identity")
    return model_seed


def run_oracle_step(
    workload: FashionMNISTWorkload,
    plan: BatchPlan,
    *,
    model_seed: int | None = None,
    prior_states: Sequence[TensorAdamWChunkState] | None = None,
) -> OracleStepResult:
    """Evaluate one canonical global batch with a monolithic scalar optimizer."""
    if not isinstance(workload, FashionMNISTWorkload):
        raise OracleError("workload must be FashionMNISTWorkload")
    if not isinstance(plan, BatchPlan):
        raise OracleError("plan must be BatchPlan")
    validated_model_seed = _resolve_model_seed(workload, model_seed)
    try:
        return _run_oracle_step(
            workload,
            plan,
            model_seed=validated_model_seed,
            prior_states=prior_states,
        )
    except OracleError:
        raise
    except (LedgerError, TensorRuntimeError, WorkloadError, TypeError, ArithmeticError) as error:
        raise OracleError("oracle step rejected invalid workload, plan, or tensor state") from error


__all__ = ["OracleError", "OracleStepResult", "run_oracle_step"]
