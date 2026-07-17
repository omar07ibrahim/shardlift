from __future__ import annotations

import struct
from collections.abc import Sequence
from copy import copy
from dataclasses import dataclass
from typing import cast

import pytest
import torch
from helpers.checkpoint_fixture import make_candidate, make_expectations, make_latest

from shardlift.adamw import AdamWHyperparameters
from shardlift.canonical import JSONValue
from shardlift.checkpoint_authority import (
    CheckpointExpectations,
    VerifiedCheckpointHead,
    finalize_recovery,
    select_authority,
)
from shardlift.checkpoint_recovery import (
    WorkerRecoveryAnchor,
    WorkerRecoveryAssignment,
    coordinator_recovery_anchor,
    worker_recovery_assignment,
)
from shardlift.ledger import DataLedger, LedgerCursor
from shardlift.messages import (
    ControlKind,
    ControlMessage,
    step_cursor_sha256,
    step_sample_ids_sha256,
)
from shardlift.model_spec import ModelSpec
from shardlift.placement import DEFAULT_CHUNK_ELEMENTS
from shardlift.state_roots import (
    ChunkPayload,
    StateRootRegistry,
    TensorAdamWChunkState,
    logical_run_state_root,
    model_state_root_from_chunks,
    owner_state_root,
    training_state_root_from_roots,
)
from shardlift.tensor_runtime import configure_deterministic_torch, tensor_to_f32le
from shardlift.worker_runtime import WorkerPhase, WorkerRuntime, WorkerRuntimeError

MODEL_SEED = 19


@pytest.fixture(scope="module", autouse=True)
def deterministic_torch() -> None:
    configure_deterministic_torch(2026)


def _head(
    expectations: CheckpointExpectations,
    *,
    world_size: int = 4,
) -> VerifiedCheckpointHead:
    candidate = make_candidate(
        expectations,
        generation=0,
        cursor=LedgerCursor(0, 1),
        target_world_size=world_size,
        parameter_value=0.25,
        first_moment_value=0.125,
        second_moment_value=0.5,
        chunk_value_stride=0.001,
    )
    authority = select_authority((candidate,), expectations, None)
    result = finalize_recovery(authority, make_latest(candidate))
    assert type(result) is VerifiedCheckpointHead
    return result


def _assignment(
    expectations: CheckpointExpectations,
    *,
    rank: int = 0,
    world_size: int = 4,
) -> WorkerRecoveryAssignment:
    return worker_recovery_assignment(
        _head(expectations, world_size=world_size),
        expectations,
        rank=rank,
    )


def _runtime(
    expectations: CheckpointExpectations,
    *,
    rank: int = 0,
    world_size: int = 4,
    hyperparameters: AdamWHyperparameters | None = None,
) -> WorkerRuntime:
    return WorkerRuntime(
        rank=rank,
        world_size=world_size,
        run_id=expectations.run_id,
        ledger=expectations.ledger,
        model_seed=MODEL_SEED,
        hyperparameters=hyperparameters,
    )


def _assert_phase(runtime: WorkerRuntime, expected: WorkerPhase) -> None:
    assert runtime.phase is expected


def _runtime_bytes(runtime: WorkerRuntime) -> tuple[object, ...]:
    model = cast(torch.nn.Module, runtime._model)
    parameters = tuple(
        (name, tensor_to_f32le(parameter.detach().reshape(-1).clone()))
        for name, parameter in model.named_parameters(recurse=True, remove_duplicate=False)
    )
    return (
        runtime.phase,
        runtime.pending_step,
        runtime.committed_cursor,
        runtime.committed_step,
        runtime.committed_model_root,
        runtime.committed_owner_state_root,
        runtime.committed_state_root,
        runtime.registry,
        parameters,
        runtime.owned_states,
    )


def _coherently_tampered_assignment(
    assignment: WorkerRecoveryAssignment,
) -> WorkerRecoveryAssignment:
    tampered = copy(assignment)
    registry = StateRootRegistry(
        model_spec=ModelSpec(),
        chunk_elements=DEFAULT_CHUNK_ELEMENTS,
    )
    ordinal = assignment.ownership.start
    original_chunk = assignment.model_chunks[ordinal]
    payload = struct.pack("<f", 0.75) * (len(original_chunk.payload) // 4)
    model_chunks = list(assignment.model_chunks)
    model_chunks[ordinal] = ChunkPayload(original_chunk.chunk_id, payload)
    owned_states = list(assignment.owned_states)
    original_state = owned_states[0]
    owned_states[0] = TensorAdamWChunkState(
        original_state.chunk_id,
        payload,
        original_state.first_moment,
        original_state.second_moment,
        original_state.step,
    )
    frozen_model = tuple(model_chunks)
    frozen_states = tuple(owned_states)
    model_root = model_state_root_from_chunks(frozen_model, registry)
    owner_root = owner_state_root(
        frozen_states,
        registry,
        AdamWHyperparameters(),
        world_size=assignment.world_size,
        rank=assignment.rank,
        expected_step=assignment.global_step,
    )
    training_root = training_state_root_from_roots(
        model_root,
        assignment.optimizer_root,
        registry,
    )
    logical_root = logical_run_state_root(
        run_id=assignment.run_id,
        config_sha256=assignment.config_sha256,
        dataset_sha256=assignment.dataset_sha256,
        model_schema_sha256=assignment.model_schema_sha256,
        global_step=assignment.global_step,
        next_cursor_sha256=step_cursor_sha256(
            epoch=assignment.next_cursor.epoch,
            batch=assignment.next_cursor.batch,
        ),
        model_root=model_root,
        optimizer_root=assignment.optimizer_root,
    )
    for name, value in (
        ("model_chunks", frozen_model),
        ("owned_states", frozen_states),
        ("model_root", model_root),
        ("owner_root", owner_root),
        ("training_root", training_root),
        ("logical_root", logical_root),
    ):
        object.__setattr__(tampered, name, value)
    return tampered


def test_install_recovery_atomically_promotes_nonzero_worker_state_once() -> None:
    expectations = make_expectations()
    assignment = _assignment(expectations, rank=2)
    anchor = coordinator_recovery_anchor(assignment)
    runtime = _runtime(expectations, rank=2)

    runtime.install_recovery(assignment, anchor)

    assert runtime.phase is WorkerPhase.IDLE
    assert runtime.pending_step is None
    assert runtime.committed_step == assignment.global_step == 1
    assert runtime.committed_cursor == assignment.next_cursor
    assert runtime.committed_model_root == assignment.model_root
    assert runtime.committed_owner_state_root == assignment.owner_root
    assert runtime.committed_state_root == assignment.logical_root
    assert runtime.registry.model_schema_sha256 == assignment.model_schema_sha256
    assert runtime.owned_states == assignment.owned_states
    assert all(state.step == assignment.global_step for state in runtime.owned_states)

    installed = _runtime_bytes(runtime)
    with pytest.raises(WorkerRuntimeError, match="only once"):
        runtime.install_recovery(assignment, anchor)
    assert _runtime_bytes(runtime) == installed


def test_coherent_stream_tamper_is_rejected_by_separate_anchor_without_mutation() -> None:
    expectations = make_expectations()
    assignment = _assignment(expectations)
    anchor = coordinator_recovery_anchor(assignment)
    runtime = _runtime(expectations)
    pristine = _runtime_bytes(runtime)

    with pytest.raises(WorkerRuntimeError, match="invalid"):
        runtime.install_recovery(_coherently_tampered_assignment(assignment), anchor)

    assert _runtime_bytes(runtime) == pristine
    runtime.install_recovery(assignment, anchor)
    assert runtime.committed_state_root == assignment.logical_root


@pytest.mark.parametrize("failure", ("assignment", "anchor", "rank", "optimizer"))
def test_recovery_validation_failures_leave_pristine_bytes_unchanged(failure: str) -> None:
    expectations = make_expectations()
    assignment = _assignment(expectations)
    anchor = coordinator_recovery_anchor(assignment)
    runtime = _runtime(
        expectations,
        rank=1 if failure == "rank" else 0,
        hyperparameters=(
            AdamWHyperparameters(learning_rate=5e-4) if failure == "optimizer" else None
        ),
    )
    pristine = _runtime_bytes(runtime)
    selected_assignment = (
        cast(WorkerRecoveryAssignment, object()) if failure == "assignment" else assignment
    )
    selected_anchor = cast(WorkerRecoveryAnchor, object()) if failure == "anchor" else anchor

    with pytest.raises(WorkerRuntimeError):
        runtime.install_recovery(selected_assignment, selected_anchor)

    assert _runtime_bytes(runtime) == pristine


@dataclass(frozen=True, slots=True)
class _Slot:
    sample_ids: tuple[int, ...]
    inputs: torch.Tensor
    targets: torch.Tensor


class _Provider:
    adamw = AdamWHyperparameters()

    def __init__(self, ledger: DataLedger) -> None:
        self.dataset_sha256 = ledger.dataset_sha256
        self.config_sha256 = ledger.config_sha256
        self.model_seed = MODEL_SEED

    def materialize_slot(self, sample_ids: Sequence[int]) -> _Slot:
        return _Slot(
            tuple(sample_ids),
            torch.zeros((8, 784), dtype=torch.float32),
            torch.zeros(8, dtype=torch.int64),
        )


def _step_plan(runtime: WorkerRuntime, ledger: DataLedger) -> ControlMessage:
    plan = ledger.plan(runtime.committed_cursor, world_size=runtime.world_size)
    body: dict[str, JSONValue] = {
        "cursor": {"batch": plan.cursor.batch, "epoch": plan.cursor.epoch},
        "cursor_sha256": step_cursor_sha256(
            epoch=plan.cursor.epoch,
            batch=plan.cursor.batch,
        ),
        "ledger_sha256": ledger.ledger_sha256,
        "model_root": runtime.committed_model_root,
        "next_cursor": {
            "batch": plan.next_cursor.batch,
            "epoch": plan.next_cursor.epoch,
        },
        "next_cursor_sha256": step_cursor_sha256(
            epoch=plan.next_cursor.epoch,
            batch=plan.next_cursor.batch,
        ),
        "sample_ids": list(plan.sample_ids),
        "sample_ids_sha256": step_sample_ids_sha256(plan.sample_ids),
        "slot_indices": list(plan.placements[runtime.rank].slot_indices),
    }
    return ControlMessage(ControlKind.STEP_PLAN, body)


def test_recovered_runtime_can_prepare_the_exact_next_ledger_step() -> None:
    expectations = make_expectations()
    assignment = _assignment(expectations)
    runtime = _runtime(expectations)
    runtime.install_recovery(assignment, coordinator_recovery_anchor(assignment))

    ready = runtime.prepare_step(
        _step_plan(runtime, expectations.ledger), _Provider(expectations.ledger)
    )

    assert ready.kind is ControlKind.GRADIENT_READY
    _assert_phase(runtime, WorkerPhase.ACTIVE)
    assert runtime.pending_step == assignment.global_step + 1
    assert runtime.committed_step == assignment.global_step
    runtime.abort()
    _assert_phase(runtime, WorkerPhase.IDLE)
    assert runtime.committed_state_root == assignment.logical_root


def test_recovery_requires_idle_target_and_does_not_disturb_active_transaction() -> None:
    expectations = make_expectations()
    assignment = _assignment(expectations)
    runtime = _runtime(expectations)
    runtime.prepare_step(_step_plan(runtime, expectations.ledger), _Provider(expectations.ledger))
    active = _runtime_bytes(runtime)

    with pytest.raises(WorkerRuntimeError, match="requires phase 'idle'"):
        runtime.install_recovery(assignment, coordinator_recovery_anchor(assignment))

    assert _runtime_bytes(runtime) == active
    runtime.abort()
    runtime.install_recovery(assignment, coordinator_recovery_anchor(assignment))
    assert runtime.committed_step == assignment.global_step
