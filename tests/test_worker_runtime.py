from __future__ import annotations

import struct
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import cast

import pytest
import torch

from shardlift.adamw import AdamWHyperparameters
from shardlift.canonical import JSONValue
from shardlift.ledger import DataLedger, LedgerCursor
from shardlift.messages import (
    ControlKind,
    ControlMessage,
    TensorChunkMessage,
    TensorRole,
    step_cursor_sha256,
    step_sample_ids_sha256,
)
from shardlift.placement import balanced_ownership
from shardlift.tensor_runtime import configure_deterministic_torch, logical_run_state_root
from shardlift.worker_runtime import (
    MaterializedSlot,
    SlotTensorProvider,
    WorkerPhase,
    WorkerRuntime,
    WorkerRuntimeError,
)

DATASET_SHA256 = "1" * 64
CONFIG_SHA256 = "2" * 64
OTHER_SHA256 = "f" * 64
RUN_ID = "a" * 64
MODEL_SEED = 19
HYPERPARAMETERS = AdamWHyperparameters(learning_rate=5e-4)
GLOBAL_OPTIMIZER_ROOT = "b" * 64


@dataclass(frozen=True, slots=True)
class _Slot:
    sample_ids: tuple[int, ...]
    inputs: torch.Tensor
    targets: torch.Tensor


class _Provider:
    dataset_sha256 = DATASET_SHA256
    config_sha256 = CONFIG_SHA256
    model_seed = MODEL_SEED
    adamw = HYPERPARAMETERS

    def __init__(self) -> None:
        self.calls: list[tuple[int, ...]] = []

    def materialize_slot(self, sample_ids: Sequence[int]) -> _Slot:
        ids = tuple(sample_ids)
        self.calls.append(ids)
        value = float((ids[0] % 17) - 8) / 16.0
        inputs = torch.full((8, 784), value, dtype=torch.float32)
        targets = torch.tensor([sample_id % 10 for sample_id in ids], dtype=torch.int64)
        return _Slot(ids, inputs, targets)


class _WrongIdsProvider(_Provider):
    def materialize_slot(self, sample_ids: Sequence[int]) -> _Slot:
        ids = tuple(sample_ids)
        return _Slot(tuple(reversed(ids)), torch.zeros((8, 784)), torch.zeros(8, dtype=torch.int64))


class _ReusingProvider(_Provider):
    def __init__(self) -> None:
        self.inputs = torch.zeros((8, 784), dtype=torch.float32)
        self.targets = torch.zeros(8, dtype=torch.int64)

    def materialize_slot(self, sample_ids: Sequence[int]) -> _Slot:
        return _Slot(tuple(sample_ids), self.inputs, self.targets)


class _WrongIdentityProvider(_Provider):
    dataset_sha256 = "3" * 64


class _WrongModelSeedProvider(_Provider):
    model_seed = MODEL_SEED + 1


class _WrongAdamWProvider(_Provider):
    adamw = AdamWHyperparameters()


class _MissingSlotFieldsProvider(_Provider):
    def materialize_slot(self, sample_ids: Sequence[int]) -> _Slot:
        del sample_ids
        return cast(_Slot, object())


class _NonTensorProvider(_Provider):
    def materialize_slot(self, sample_ids: Sequence[int]) -> _Slot:
        ids = tuple(sample_ids)
        return _Slot(
            ids,
            cast(torch.Tensor, object()),
            torch.zeros(8, dtype=torch.int64),
        )


@pytest.fixture(scope="module", autouse=True)
def deterministic_torch() -> None:
    configure_deterministic_torch(2026)


@pytest.fixture
def ledger() -> DataLedger:
    return DataLedger(
        tuple(range(96)),
        run_seed=71,
        dataset_sha256=DATASET_SHA256,
        config_sha256=CONFIG_SHA256,
    )


def _runtime(ledger: DataLedger, *, rank: int = 0, world_size: int = 12) -> WorkerRuntime:
    return WorkerRuntime(
        rank=rank,
        world_size=world_size,
        run_id=RUN_ID,
        ledger=ledger,
        model_seed=MODEL_SEED,
        hyperparameters=HYPERPARAMETERS,
    )


def _plan_message(runtime: WorkerRuntime, ledger: DataLedger) -> ControlMessage:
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


def _placeholder_commit() -> ControlMessage:
    return ControlMessage(
        ControlKind.STEP_COMMIT,
        {
            "model_root": OTHER_SHA256,
            "next_cursor_sha256": OTHER_SHA256,
            "optimizer_root": OTHER_SHA256,
            "state_root": OTHER_SHA256,
        },
    )


def _commit_message(
    runtime: WorkerRuntime,
    ledger: DataLedger,
    *,
    model_root: str,
    optimizer_root: str = GLOBAL_OPTIMIZER_ROOT,
) -> ControlMessage:
    plan = ledger.plan(runtime.committed_cursor, world_size=runtime.world_size)
    next_cursor_sha256 = step_cursor_sha256(
        epoch=plan.next_cursor.epoch,
        batch=plan.next_cursor.batch,
    )
    pending_step = runtime.pending_step
    assert pending_step is not None
    state_root = logical_run_state_root(
        run_id=runtime.run_id,
        config_sha256=ledger.config_sha256,
        dataset_sha256=ledger.dataset_sha256,
        model_schema_sha256=runtime.registry.model_schema_sha256,
        global_step=pending_step,
        next_cursor_sha256=next_cursor_sha256,
        model_root=model_root,
        optimizer_root=optimizer_root,
    )
    return ControlMessage(
        ControlKind.STEP_COMMIT,
        {
            "model_root": model_root,
            "next_cursor_sha256": next_cursor_sha256,
            "optimizer_root": optimizer_root,
            "state_root": state_root,
        },
    )


def _pull(runtime: WorkerRuntime, *, ordinal: int, slot_index: int) -> ControlMessage:
    chunk = runtime.registry.chunks[ordinal]
    return ControlMessage(
        ControlKind.GRADIENT_PULL,
        {
            "chunk_id": chunk.chunk_id,
            "chunk_ordinal": ordinal,
            "slot_index": slot_index,
        },
    )


def _gradient(
    runtime: WorkerRuntime,
    *,
    ordinal: int,
    slot_index: int,
    payload: bytes | None = None,
) -> TensorChunkMessage:
    chunk = runtime.registry.chunks[ordinal]
    count = chunk.element_end - chunk.element_start
    return TensorChunkMessage(
        TensorRole.GRADIENT,
        chunk.chunk_id,
        ordinal,
        cast(int, runtime.pending_step),
        count,
        b"\x00" * (count * 4) if payload is None else payload,
        slot_index,
    )


def _advance_to_gather(runtime: WorkerRuntime, ledger: DataLedger) -> dict[int, TensorChunkMessage]:
    runtime.prepare_step(_plan_message(runtime, ledger), _Provider())
    local_slots = (
        ledger.plan(runtime.committed_cursor, world_size=runtime.world_size)
        .placements[runtime.rank]
        .slot_indices
    )
    for chunk in runtime.registry.chunks:
        for slot_index in local_slots:
            runtime.expose_gradient(_pull(runtime, ordinal=chunk.ordinal, slot_index=slot_index))

    owner_range = balanced_ownership(len(runtime.registry.chunks), runtime.world_size)[runtime.rank]
    parameters: dict[int, TensorChunkMessage] = {}
    for ordinal in range(owner_range.start, owner_range.end):
        update = None
        for slot_index in range(12):
            update = runtime.accept_relayed_gradient(
                _gradient(runtime, ordinal=ordinal, slot_index=slot_index)
            )
        assert update is not None
        parameters[ordinal] = update[0]
    _assert_phase(runtime, WorkerPhase.GATHER)
    return parameters


def _parameter(
    runtime: WorkerRuntime,
    *,
    ordinal: int,
    owned: dict[int, TensorChunkMessage],
) -> TensorChunkMessage:
    message = owned.get(ordinal)
    if message is not None:
        return message
    chunk = runtime.registry.chunks[ordinal]
    count = chunk.element_end - chunk.element_start
    return TensorChunkMessage(
        TensorRole.PARAMETER,
        chunk.chunk_id,
        ordinal,
        cast(int, runtime.pending_step),
        count,
        b"\x00" * (count * 4),
    )


def _assert_phase(runtime: WorkerRuntime, expected: WorkerPhase) -> None:
    assert runtime.phase is expected


def test_full_single_rank_transaction_is_atomic(ledger: DataLedger) -> None:
    runtime = _runtime(ledger, world_size=1)
    provider = _Provider()
    initial_model_root = runtime.committed_model_root
    initial_state_root = runtime.committed_state_root
    initial_cursor = runtime.committed_cursor
    plan = ledger.plan(initial_cursor, world_size=1)

    ready = runtime.prepare_step(_plan_message(runtime, ledger), provider)
    assert ready.kind is ControlKind.GRADIENT_READY
    assert ready.body["slot_indices"] == list(range(12))
    assert provider.calls == [slot.sample_ids for slot in plan.slots]
    _assert_phase(runtime, WorkerPhase.ACTIVE)
    assert runtime.pending_step == 1
    assert runtime.committed_state_root == initial_state_root

    owner_parameters: list[TensorChunkMessage] = []
    for chunk in runtime.registry.chunks:
        update = None
        for slot_index in range(12):
            exposed = runtime.expose_gradient(
                _pull(runtime, ordinal=chunk.ordinal, slot_index=slot_index)
            )
            assert exposed.slot_index == slot_index
            update = runtime.accept_relayed_gradient(exposed)
        assert update is not None
        assert tuple(message.role for message in update) == (
            TensorRole.PARAMETER,
            TensorRole.FIRST_MOMENT,
            TensorRole.SECOND_MOMENT,
        )
        owner_parameters.append(update[0])

    _assert_phase(runtime, WorkerPhase.GATHER)
    assert runtime.committed_model_root == initial_model_root
    for chunk, parameter in zip(runtime.registry.chunks, owner_parameters, strict=True):
        ack = runtime.install_parameter(parameter)
        assert ack.kind is ControlKind.INSTALL_ACK
        assert ack.body["chunk_id"] == chunk.chunk_id

    _assert_phase(runtime, WorkerPhase.READY)
    step_ready = runtime.produce_step_ready()
    assert step_ready.kind is ControlKind.STEP_READY
    assert step_ready == runtime.produce_step_ready()
    assert runtime.committed_step == 0

    commit = _commit_message(
        runtime,
        ledger,
        model_root=cast(str, step_ready.body["model_root"]),
    )
    ack = runtime.commit(commit)
    assert ack == ControlMessage(
        ControlKind.STEP_COMMIT_ACK,
        {"state_root": commit.body["state_root"]},
    )
    _assert_phase(runtime, WorkerPhase.IDLE)
    assert runtime.committed_step == 1
    assert runtime.committed_cursor == plan.next_cursor
    assert runtime.committed_model_root == step_ready.body["model_root"]
    assert runtime.committed_model_root != initial_model_root
    assert runtime.committed_state_root == commit.body["state_root"]
    assert all(state.step == 1 for state in runtime.owned_states)


def test_constructor_identity_validation_and_read_only_properties(ledger: DataLedger) -> None:
    runtime = _runtime(ledger)
    assert runtime.rank == 0
    assert runtime.world_size == 12
    assert runtime.run_id == RUN_ID
    assert runtime.ledger_sha256 == ledger.ledger_sha256
    assert runtime.model_seed == MODEL_SEED
    assert runtime.hyperparameters.learning_rate == 5e-4
    assert runtime.committed_owner_state_root
    assert runtime.committed_state_root is None
    _assert_phase(runtime, WorkerPhase.IDLE)
    runtime.abort()

    with pytest.raises(WorkerRuntimeError, match="world_size"):
        WorkerRuntime(rank=0, world_size=0, run_id=RUN_ID, ledger=ledger)
    with pytest.raises(WorkerRuntimeError, match="rank"):
        WorkerRuntime(rank=2, world_size=2, run_id=RUN_ID, ledger=ledger)
    with pytest.raises(WorkerRuntimeError, match="DataLedger"):
        WorkerRuntime(
            rank=0,
            world_size=1,
            run_id=RUN_ID,
            ledger=cast(DataLedger, object()),
        )
    with pytest.raises(WorkerRuntimeError, match="step-zero"):
        WorkerRuntime(rank=0, world_size=1, run_id=RUN_ID, ledger=ledger, committed_step=1)
    with pytest.raises(WorkerRuntimeError, match="LedgerCursor"):
        WorkerRuntime(
            rank=0,
            world_size=1,
            run_id=RUN_ID,
            ledger=ledger,
            committed_cursor=cast(LedgerCursor, object()),
        )
    with pytest.raises(WorkerRuntimeError, match="hyperparameters"):
        WorkerRuntime(
            rank=0,
            world_size=1,
            run_id=RUN_ID,
            ledger=ledger,
            hyperparameters=cast(AdamWHyperparameters, object()),
        )
    for invalid_model_seed in (True, -1, 1 << 63):
        with pytest.raises(WorkerRuntimeError, match="model_seed"):
            WorkerRuntime(
                rank=0,
                world_size=1,
                run_id=RUN_ID,
                ledger=ledger,
                model_seed=invalid_model_seed,
            )
    with pytest.raises(WorkerRuntimeError, match="committed_state_root"):
        WorkerRuntime(
            rank=0,
            world_size=1,
            run_id=RUN_ID,
            ledger=ledger,
            committed_state_root=OTHER_SHA256,
        )
    noninitial = ledger.plan(ledger.initial_cursor(), world_size=1).next_cursor
    with pytest.raises(WorkerRuntimeError, match="initial cursor"):
        WorkerRuntime(
            rank=0,
            world_size=1,
            run_id=RUN_ID,
            ledger=ledger,
            committed_cursor=noninitial,
        )
    for invalid_run_id in ("", "a" * 63, "A" * 64, "x" * 64, "\ud800"):
        with pytest.raises(WorkerRuntimeError, match="run_id"):
            WorkerRuntime(rank=0, world_size=1, run_id=invalid_run_id, ledger=ledger)


def test_prepare_rejects_phase_plan_provider_and_storage_errors(ledger: DataLedger) -> None:
    runtime = _runtime(ledger, world_size=6)
    snapshot = (
        runtime.committed_cursor,
        runtime.committed_step,
        runtime.committed_model_root,
        runtime.committed_state_root,
        runtime.owned_states,
    )
    with pytest.raises(WorkerRuntimeError, match="step_plan"):
        runtime.prepare_step(
            ControlMessage(ControlKind.SHUTDOWN, {"reason": "test"}),
            _Provider(),
        )

    wrong_body = _plan_message(runtime, ledger).body.copy()
    wrong_body["model_root"] = OTHER_SHA256
    with pytest.raises(WorkerRuntimeError, match="does not match"):
        runtime.prepare_step(ControlMessage(ControlKind.STEP_PLAN, wrong_body), _Provider())
    with pytest.raises(WorkerRuntimeError, match="ControlMessage"):
        runtime.prepare_step(
            cast(ControlMessage, object()),
            _Provider(),
        )
    with pytest.raises(WorkerRuntimeError, match="identity"):
        runtime.prepare_step(
            _plan_message(runtime, ledger),
            cast(SlotTensorProvider, object()),
        )
    with pytest.raises(WorkerRuntimeError, match="does not match the ledger"):
        runtime.prepare_step(_plan_message(runtime, ledger), _WrongIdentityProvider())
    with pytest.raises(WorkerRuntimeError, match="model/optimizer identity"):
        runtime.prepare_step(_plan_message(runtime, ledger), _WrongModelSeedProvider())
    with pytest.raises(WorkerRuntimeError, match="model/optimizer identity"):
        runtime.prepare_step(_plan_message(runtime, ledger), _WrongAdamWProvider())
    with pytest.raises(WorkerRuntimeError, match="sample IDs"):
        runtime.prepare_step(_plan_message(runtime, ledger), _WrongIdsProvider())
    with pytest.raises(WorkerRuntimeError, match="invalid materialized"):
        runtime.prepare_step(_plan_message(runtime, ledger), _MissingSlotFieldsProvider())
    with pytest.raises(WorkerRuntimeError, match="must be tensors"):
        runtime.prepare_step(_plan_message(runtime, ledger), _NonTensorProvider())
    with pytest.raises(WorkerRuntimeError, match="fresh storage"):
        runtime.prepare_step(_plan_message(runtime, ledger), _ReusingProvider())
    _assert_phase(runtime, WorkerPhase.IDLE)
    assert snapshot == (
        runtime.committed_cursor,
        runtime.committed_step,
        runtime.committed_model_root,
        runtime.committed_state_root,
        runtime.owned_states,
    )

    frozen_runtime = _runtime(ledger)
    frozen_plan = _plan_message(frozen_runtime, ledger)
    ledger._config_sha256 = "4" * 64
    with pytest.raises(WorkerRuntimeError, match="identity changed"):
        frozen_runtime.prepare_step(frozen_plan, _Provider())
    ledger._config_sha256 = CONFIG_SHA256

    runtime.prepare_step(_plan_message(runtime, ledger), _Provider())
    with pytest.raises(WorkerRuntimeError, match="idle"):
        runtime.prepare_step(_plan_message(runtime, ledger), _Provider())
    runtime.abort()
    _assert_phase(runtime, WorkerPhase.IDLE)
    assert snapshot == (
        runtime.committed_cursor,
        runtime.committed_step,
        runtime.committed_model_root,
        runtime.committed_state_root,
        runtime.owned_states,
    )


def test_gradient_pull_rejects_wrong_phase_identity_assignment_and_duplicate(
    ledger: DataLedger,
) -> None:
    runtime = _runtime(ledger)
    with pytest.raises(WorkerRuntimeError, match="active"):
        runtime.expose_gradient(_pull(runtime, ordinal=0, slot_index=0))
    runtime.prepare_step(_plan_message(runtime, ledger), _Provider())
    with pytest.raises(WorkerRuntimeError, match="gradient_pull"):
        runtime.expose_gradient(ControlMessage(ControlKind.SHUTDOWN, {"reason": "test"}))

    outside = ControlMessage(
        ControlKind.GRADIENT_PULL,
        {"chunk_id": OTHER_SHA256, "chunk_ordinal": 99_999, "slot_index": 0},
    )
    with pytest.raises(WorkerRuntimeError, match="outside"):
        runtime.expose_gradient(outside)
    mismatched = ControlMessage(
        ControlKind.GRADIENT_PULL,
        {"chunk_id": OTHER_SHA256, "chunk_ordinal": 0, "slot_index": 0},
    )
    with pytest.raises(WorkerRuntimeError, match="identity"):
        runtime.expose_gradient(mismatched)
    with pytest.raises(WorkerRuntimeError, match="not assigned"):
        runtime.expose_gradient(_pull(runtime, ordinal=0, slot_index=1))

    pull = _pull(runtime, ordinal=0, slot_index=0)
    exposed = runtime.expose_gradient(pull)
    assert exposed.role is TensorRole.GRADIENT
    with pytest.raises(WorkerRuntimeError, match="already exposed"):
        runtime.expose_gradient(pull)
    runtime.abort()


def test_relayed_gradient_rejects_order_role_step_chunk_shape_and_nonfinite(
    ledger: DataLedger,
) -> None:
    runtime = _runtime(ledger)
    runtime.prepare_step(_plan_message(runtime, ledger), _Provider())
    valid = _gradient(runtime, ordinal=0, slot_index=0)
    with pytest.raises(WorkerRuntimeError, match="TensorChunkMessage"):
        runtime.accept_relayed_gradient(cast(TensorChunkMessage, object()))
    with pytest.raises(WorkerRuntimeError, match="gradient role"):
        runtime.accept_relayed_gradient(replace(valid, role=TensorRole.PARAMETER, slot_index=None))
    with pytest.raises(WorkerRuntimeError, match="stale or future"):
        runtime.accept_relayed_gradient(replace(valid, global_step=2))
    with pytest.raises(WorkerRuntimeError, match="non-current or nonowned"):
        runtime.accept_relayed_gradient(_gradient(runtime, ordinal=1, slot_index=0))
    with pytest.raises(WorkerRuntimeError, match="slot order"):
        runtime.accept_relayed_gradient(replace(valid, slot_index=1))

    count = valid.element_count - 1
    with pytest.raises(WorkerRuntimeError, match="element count"):
        runtime.accept_relayed_gradient(
            replace(valid, element_count=count, tensor=valid.tensor[: count * 4])
        )
    nan_payload = struct.pack("<f", float("nan")) * valid.element_count
    with pytest.raises(ValueError, match="non-finite"):
        runtime.accept_relayed_gradient(replace(valid, tensor=nan_payload))

    assert runtime.accept_relayed_gradient(valid) is None
    with pytest.raises(WorkerRuntimeError, match="slot order"):
        runtime.accept_relayed_gradient(valid)
    runtime.abort()
    with pytest.raises(WorkerRuntimeError, match="active"):
        runtime.accept_relayed_gradient(valid)


def test_owner_rejects_any_gradient_after_its_canonical_range(ledger: DataLedger) -> None:
    runtime = _runtime(ledger)
    runtime.prepare_step(_plan_message(runtime, ledger), _Provider())
    owner_range = balanced_ownership(len(runtime.registry.chunks), runtime.world_size)[runtime.rank]
    for ordinal in range(owner_range.start, owner_range.end):
        update = None
        for slot_index in range(12):
            update = runtime.accept_relayed_gradient(
                _gradient(runtime, ordinal=ordinal, slot_index=slot_index)
            )
        assert update is not None
    _assert_phase(runtime, WorkerPhase.ACTIVE)
    with pytest.raises(WorkerRuntimeError, match="already updated"):
        runtime.accept_relayed_gradient(
            _gradient(runtime, ordinal=owner_range.end - 1, slot_index=0)
        )
    runtime.abort()


def test_gather_ready_commit_validation_and_abort_preserve_committed_state(
    ledger: DataLedger,
) -> None:
    runtime = _runtime(ledger)
    initial = (
        runtime.committed_cursor,
        runtime.committed_step,
        runtime.committed_model_root,
        runtime.committed_state_root,
        runtime.owned_states,
    )
    with pytest.raises(WorkerRuntimeError, match="gather"):
        runtime.install_parameter(
            TensorChunkMessage(
                TensorRole.PARAMETER,
                runtime.registry.chunks[0].chunk_id,
                0,
                1,
                4096,
                b"\x00" * (4096 * 4),
            )
        )
    with pytest.raises(WorkerRuntimeError, match="ready"):
        runtime.produce_step_ready()
    with pytest.raises(WorkerRuntimeError, match="ready"):
        runtime.commit(_placeholder_commit())

    owned = _advance_to_gather(runtime, ledger)
    first = _parameter(runtime, ordinal=0, owned=owned)
    with pytest.raises(WorkerRuntimeError, match="TensorChunkMessage"):
        runtime.install_parameter(cast(TensorChunkMessage, object()))
    with pytest.raises(WorkerRuntimeError, match="parameter role"):
        runtime.install_parameter(replace(first, role=TensorRole.GRADIENT, slot_index=0))
    with pytest.raises(WorkerRuntimeError, match="stale or future"):
        runtime.install_parameter(replace(first, global_step=2))
    with pytest.raises(WorkerRuntimeError, match="registry order"):
        runtime.install_parameter(_parameter(runtime, ordinal=1, owned=owned))
    with pytest.raises(WorkerRuntimeError, match="element count"):
        runtime.install_parameter(
            replace(
                first,
                element_count=first.element_count - 1,
                tensor=first.tensor[:-4],
            )
        )
    with pytest.raises(WorkerRuntimeError, match="differs from owner"):
        runtime.install_parameter(replace(first, tensor=b"\x00" * len(first.tensor)))

    runtime.install_parameter(first)
    with pytest.raises(WorkerRuntimeError, match="registry order"):
        runtime.install_parameter(first)
    for ordinal in range(1, len(runtime.registry.chunks)):
        runtime.install_parameter(_parameter(runtime, ordinal=ordinal, owned=owned))
    _assert_phase(runtime, WorkerPhase.READY)
    with pytest.raises(WorkerRuntimeError, match="gather"):
        runtime.install_parameter(first)
    with pytest.raises(WorkerRuntimeError, match="produce_step_ready"):
        runtime.commit(_placeholder_commit())

    runtime.abort()
    assert initial == (
        runtime.committed_cursor,
        runtime.committed_step,
        runtime.committed_model_root,
        runtime.committed_state_root,
        runtime.owned_states,
    )


def test_multi_rank_commit_binds_and_echoes_coordinator_global_root(ledger: DataLedger) -> None:
    runtime = _runtime(ledger)
    owned = _advance_to_gather(runtime, ledger)
    for ordinal in range(len(runtime.registry.chunks)):
        runtime.install_parameter(_parameter(runtime, ordinal=ordinal, owned=owned))
    ready = runtime.produce_step_ready()
    assert ready.body["owner_state_root"] != GLOBAL_OPTIMIZER_ROOT
    valid = _commit_message(
        runtime,
        ledger,
        model_root=cast(str, ready.body["model_root"]),
    )

    with pytest.raises(WorkerRuntimeError, match="next cursor"):
        body = valid.body.copy()
        body["next_cursor_sha256"] = OTHER_SHA256
        runtime.commit(ControlMessage(ControlKind.STEP_COMMIT, body))
    with pytest.raises(WorkerRuntimeError, match="model root"):
        body = valid.body.copy()
        body["model_root"] = OTHER_SHA256
        runtime.commit(ControlMessage(ControlKind.STEP_COMMIT, body))
    with pytest.raises(WorkerRuntimeError, match="state root"):
        body = valid.body.copy()
        body["optimizer_root"] = OTHER_SHA256
        runtime.commit(ControlMessage(ControlKind.STEP_COMMIT, body))
    with pytest.raises(WorkerRuntimeError, match="state root"):
        body = valid.body.copy()
        body["state_root"] = OTHER_SHA256
        runtime.commit(ControlMessage(ControlKind.STEP_COMMIT, body))
    with pytest.raises(WorkerRuntimeError, match="state root"):
        body = valid.body.copy()
        pending_step = runtime.pending_step
        assert pending_step is not None
        body["state_root"] = logical_run_state_root(
            run_id="c" * 64,
            config_sha256=ledger.config_sha256,
            dataset_sha256=ledger.dataset_sha256,
            model_schema_sha256=runtime.registry.model_schema_sha256,
            global_step=pending_step,
            next_cursor_sha256=cast(str, body["next_cursor_sha256"]),
            model_root=cast(str, body["model_root"]),
            optimizer_root=cast(str, body["optimizer_root"]),
        )
        runtime.commit(ControlMessage(ControlKind.STEP_COMMIT, body))
    assert runtime.committed_step == 0
    ack = runtime.commit(valid)
    assert ack.body["state_root"] == valid.body["state_root"]
    assert runtime.committed_state_root == valid.body["state_root"]
    assert runtime.committed_step == 1


def test_slot_protocol_is_structurally_compatible() -> None:
    provider: SlotTensorProvider = _Provider()
    materialized: MaterializedSlot = provider.materialize_slot(tuple(range(8)))
    assert materialized.sample_ids == tuple(range(8))
