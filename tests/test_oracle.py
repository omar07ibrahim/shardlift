from __future__ import annotations

import math
import struct
from dataclasses import replace

import pytest

import shardlift.oracle as oracle_module
from shardlift.fashion_mnist import IMAGE_COLUMNS, IMAGE_ROWS, FashionMNISTSplit
from shardlift.ledger import BatchPlan, DataLedger, LedgerCursor, LedgerSlot
from shardlift.oracle import (
    OracleError,
    OracleStepResult,
    _decode_f32le,
    _encode_f32le,
    _load_state_parameters,
    _update_states_scalar,
    run_oracle_step,
)
from shardlift.tensor_runtime import (
    MAX_STEP,
    ChunkPayload,
    FashionMLP,
    TensorAdamWChunkState,
    TensorRegistry,
    adamw_owner_update,
    configure_deterministic_torch,
    extract_slot_gradients,
    load_model_chunks,
    model_state_root_from_chunks,
    optimizer_state_root,
    reduce_slot_gradients,
    training_state_root_from_payloads,
)
from shardlift.workload import FashionMNISTWorkload

MODEL_SEED = 41
RUN_SEED = 23
SAMPLE_COUNT = 192


@pytest.fixture(scope="module")
def workload() -> FashionMNISTWorkload:
    """Build a complete deterministic IDX-equivalent fixture without network access."""
    feature_count = IMAGE_ROWS * IMAGE_COLUMNS
    pixels = bytes(
        (sample_id * 17 + feature * 13 + feature // 29) % 256
        for sample_id in range(SAMPLE_COUNT)
        for feature in range(feature_count)
    )
    labels = bytes((sample_id * 7 + 3) % 10 for sample_id in range(SAMPLE_COUNT))
    split = FashionMNISTSplit(
        name="train",
        count=SAMPLE_COUNT,
        rows=IMAGE_ROWS,
        columns=IMAGE_COLUMNS,
        pixels=pixels,
        labels=labels,
    )
    return FashionMNISTWorkload(
        split,
        tuple(range(SAMPLE_COUNT)),
        run_seed=RUN_SEED,
        model_seed=MODEL_SEED,
    )


def ledger_for(workload: FashionMNISTWorkload, *, run_seed: int = RUN_SEED) -> DataLedger:
    return DataLedger(
        workload.sample_ids,
        run_seed=run_seed,
        dataset_sha256=workload.dataset_sha256,
        config_sha256=workload.config_sha256,
    )


@pytest.fixture(scope="module")
def plans(workload: FashionMNISTWorkload) -> tuple[BatchPlan, BatchPlan]:
    ledger = ledger_for(workload)
    first = ledger.plan(ledger.initial_cursor(), world_size=4)
    second = ledger.plan(first.next_cursor, world_size=3)
    return first, second


@pytest.fixture(scope="module")
def first_result(
    workload: FashionMNISTWorkload,
    plans: tuple[BatchPlan, BatchPlan],
) -> OracleStepResult:
    return run_oracle_step(workload, plans[0])


@pytest.fixture(scope="module")
def second_result(
    workload: FashionMNISTWorkload,
    plans: tuple[BatchPlan, BatchPlan],
    first_result: OracleStepResult,
) -> OracleStepResult:
    return run_oracle_step(
        workload,
        plans[1],
        prior_states=first_result.states,
    )


def production_step(
    workload: FashionMNISTWorkload,
    plan: BatchPlan,
    *,
    prior_states: tuple[TensorAdamWChunkState, ...] | None = None,
) -> tuple[TensorAdamWChunkState, ...]:
    configure_deterministic_torch(workload.model_seed)
    model = FashionMLP(seed=workload.model_seed)
    registry = TensorRegistry.from_model(model, model_spec=workload.model_spec)
    if prior_states is None:
        states = registry.initialize_owned_state(model, world_size=1, rank=0)
        expected_step = 1
    else:
        states = prior_states
        load_model_chunks(
            model,
            registry,
            tuple(ChunkPayload(state.chunk_id, state.parameter) for state in states),
        )
        expected_step = states[0].step + 1
    slots = tuple(
        extract_slot_gradients(
            model,
            registry,
            workload.materialize_slot(slot.sample_ids).inputs,
            workload.materialize_slot(slot.sample_ids).targets,
            slot_index=slot.index,
        )
        for slot in plan.slots
    )
    gradients = reduce_slot_gradients(slots, registry)
    return adamw_owner_update(
        states,
        gradients,
        registry,
        workload.adamw,
        expected_step=expected_step,
    )


def test_oracle_returns_complete_immutable_roots_and_losses(
    workload: FashionMNISTWorkload,
    plans: tuple[BatchPlan, BatchPlan],
    first_result: OracleStepResult,
) -> None:
    model = FashionMLP(seed=MODEL_SEED)
    registry = TensorRegistry.from_model(model, model_spec=workload.model_spec)

    assert first_result.global_step == 1
    assert first_result.next_cursor == plans[0].next_cursor
    assert len(first_result.states) == len(first_result.model_chunks) == len(registry.chunks)
    assert len(first_result.slot_losses) == 12
    assert all(math.isfinite(loss) and loss > 0.0 for loss in first_result.slot_losses)
    assert all(state.step == 1 for state in first_result.states)
    assert tuple(chunk.chunk_id for chunk in first_result.model_chunks) == tuple(
        chunk.chunk_id for chunk in registry.chunks
    )
    assert all(
        chunk.payload == state.parameter
        for chunk, state in zip(first_result.model_chunks, first_result.states, strict=True)
    )
    assert first_result.model_root == model_state_root_from_chunks(
        first_result.model_chunks, registry
    )
    assert first_result.optimizer_root == optimizer_state_root(
        first_result.states, registry, workload.adamw
    )
    assert first_result.training_root == training_state_root_from_payloads(
        first_result.model_chunks,
        first_result.states,
        registry,
        workload.adamw,
    )


def test_scalar_oracle_is_byte_exact_with_tensor_production_update(
    workload: FashionMNISTWorkload,
    plans: tuple[BatchPlan, BatchPlan],
    first_result: OracleStepResult,
) -> None:
    production_states = production_step(workload, plans[0])

    assert first_result.states == production_states


def test_scalar_oracle_continuation_is_byte_exact_with_production_step_two(
    workload: FashionMNISTWorkload,
    plans: tuple[BatchPlan, BatchPlan],
    first_result: OracleStepResult,
    second_result: OracleStepResult,
) -> None:
    production_states = production_step(
        workload,
        plans[1],
        prior_states=first_result.states,
    )

    assert second_result.states == production_states


def test_scalar_oracle_matches_direct_production_update_at_step_seventeen(
    workload: FashionMNISTWorkload,
    first_result: OracleStepResult,
) -> None:
    model = FashionMLP(seed=workload.model_seed)
    registry = TensorRegistry.from_model(model, model_spec=workload.model_spec)
    step_sixteen_states = tuple(replace(state, step=16) for state in first_result.states)
    gradients = tuple(
        ChunkPayload(state.chunk_id, state.first_moment) for state in first_result.states
    )

    scalar = _update_states_scalar(
        step_sixteen_states,
        gradients,
        registry,
        workload,
        step=17,
    )
    production = adamw_owner_update(
        step_sixteen_states,
        gradients,
        registry,
        workload.adamw,
        expected_step=17,
    )

    assert scalar == production


def test_repeated_initial_step_is_deterministic(
    workload: FashionMNISTWorkload,
    plans: tuple[BatchPlan, BatchPlan],
    first_result: OracleStepResult,
) -> None:
    repeated = run_oracle_step(workload, plans[0])

    assert repeated == first_result


def test_continuation_loads_prior_model_and_advances_cursor(
    workload: FashionMNISTWorkload,
    plans: tuple[BatchPlan, BatchPlan],
    first_result: OracleStepResult,
    second_result: OracleStepResult,
) -> None:
    repeated = run_oracle_step(
        workload,
        plans[1],
        model_seed=MODEL_SEED,
        prior_states=first_result.states,
    )

    assert second_result == repeated
    assert second_result.global_step == 2
    assert second_result.next_cursor == LedgerCursor(epoch=1, batch=0)
    assert all(state.step == 2 for state in second_result.states)
    assert second_result.training_root != first_result.training_root


def test_oracle_rejects_explicit_model_seed_mismatch_for_initial_and_continuation(
    workload: FashionMNISTWorkload,
    plans: tuple[BatchPlan, BatchPlan],
    first_result: OracleStepResult,
) -> None:
    mismatched_seed = workload.model_seed + 1
    with pytest.raises(OracleError, match="does not match the workload"):
        run_oracle_step(workload, plans[0], model_seed=mismatched_seed)
    with pytest.raises(OracleError, match="does not match the workload"):
        run_oracle_step(
            workload,
            plans[1],
            model_seed=mismatched_seed,
            prior_states=first_result.states,
        )


@pytest.mark.parametrize("field", ["ledger_sha256", "config_sha256", "dataset_sha256"])
def test_oracle_rejects_plan_identity_from_another_binding(
    workload: FashionMNISTWorkload,
    plans: tuple[BatchPlan, BatchPlan],
    field: str,
) -> None:
    if field == "ledger_sha256":
        plan = replace(plans[0], ledger_sha256="d" * 64)
    elif field == "config_sha256":
        plan = replace(plans[0], config_sha256="d" * 64)
    else:
        plan = replace(plans[0], dataset_sha256="d" * 64)

    with pytest.raises(OracleError, match="rejected invalid"):
        run_oracle_step(workload, plan, model_seed=MODEL_SEED)


def test_oracle_rejects_plan_from_another_ledger_seed(
    workload: FashionMNISTWorkload,
) -> None:
    alien = ledger_for(workload, run_seed=RUN_SEED + 1)
    plan = alien.plan(alien.initial_cursor(), world_size=4)

    with pytest.raises(OracleError, match="rejected invalid"):
        run_oracle_step(workload, plan, model_seed=MODEL_SEED)


def test_oracle_rejects_structurally_valid_noncanonical_batch(
    workload: FashionMNISTWorkload,
    plans: tuple[BatchPlan, BatchPlan],
) -> None:
    sample_ids = tuple(reversed(plans[0].sample_ids))
    slots = tuple(
        LedgerSlot(index=index, sample_ids=sample_ids[index * 8 : (index + 1) * 8])
        for index in range(12)
    )
    plan = replace(plans[0], sample_ids=sample_ids, slots=slots)

    with pytest.raises(OracleError, match="rejected invalid"):
        run_oracle_step(workload, plan, model_seed=MODEL_SEED)


def test_oracle_rejects_noncanonical_next_cursor(
    workload: FashionMNISTWorkload,
    plans: tuple[BatchPlan, BatchPlan],
) -> None:
    plan = replace(plans[0], next_cursor=plans[0].cursor)

    with pytest.raises(OracleError, match="rejected invalid"):
        run_oracle_step(workload, plan, model_seed=MODEL_SEED)


def mutate_state(
    states: tuple[TensorAdamWChunkState, ...],
    index: int,
    *,
    parameter: bytes | None = None,
    first_moment: bytes | None = None,
    second_moment: bytes | None = None,
    step: int | None = None,
) -> tuple[TensorAdamWChunkState, ...]:
    values = list(states)
    original = values[index]
    values[index] = TensorAdamWChunkState(
        original.chunk_id,
        original.parameter if parameter is None else parameter,
        original.first_moment if first_moment is None else first_moment,
        original.second_moment if second_moment is None else second_moment,
        original.step if step is None else step,
    )
    return tuple(values)


def test_oracle_rejects_incomplete_reordered_and_wrong_type_states(
    workload: FashionMNISTWorkload,
    plans: tuple[BatchPlan, BatchPlan],
    first_result: OracleStepResult,
) -> None:
    invalid: list[object] = [
        first_result.states[:-1],
        (first_result.states[1], first_result.states[0], *first_result.states[2:]),
        ("not-a-state", *first_result.states[1:]),
        b"not-a-state-sequence",
    ]
    for states in invalid:
        with pytest.raises(OracleError, match="prior_states"):
            run_oracle_step(
                workload,
                plans[1],
                model_seed=MODEL_SEED,
                prior_states=states,  # type: ignore[arg-type]
            )


def test_oracle_rejects_state_step_that_does_not_match_cursor(
    workload: FashionMNISTWorkload,
    plans: tuple[BatchPlan, BatchPlan],
    first_result: OracleStepResult,
) -> None:
    states = mutate_state(first_result.states, 0, step=2)

    with pytest.raises(OracleError, match="step does not match"):
        run_oracle_step(workload, plans[1], model_seed=MODEL_SEED, prior_states=states)


@pytest.mark.parametrize(
    ("field", "payload", "message"),
    [
        ("parameter", b"", "byte length"),
        ("first_moment", struct.pack("<f", math.nan), "byte length|finite"),
        ("second_moment", struct.pack("<f", -1.0), "byte length|non-negative"),
    ],
)
def test_oracle_rejects_malformed_state_payloads(
    workload: FashionMNISTWorkload,
    plans: tuple[BatchPlan, BatchPlan],
    first_result: OracleStepResult,
    field: str,
    payload: bytes,
    message: str,
) -> None:
    original = first_result.states[0]
    if field != "parameter":
        existing = getattr(original, field)
        payload = payload + existing[4:]
    if field == "parameter":
        states = mutate_state(first_result.states, 0, parameter=payload)
    elif field == "first_moment":
        states = mutate_state(first_result.states, 0, first_moment=payload)
    else:
        states = mutate_state(first_result.states, 0, second_moment=payload)

    with pytest.raises(OracleError, match=message):
        run_oracle_step(workload, plans[1], model_seed=MODEL_SEED, prior_states=states)


def test_noninitial_cursor_requires_prior_state(
    workload: FashionMNISTWorkload,
    plans: tuple[BatchPlan, BatchPlan],
) -> None:
    with pytest.raises(OracleError, match="requires complete prior"):
        run_oracle_step(workload, plans[1], model_seed=MODEL_SEED)


def test_oracle_rejects_invalid_public_argument_types(
    workload: FashionMNISTWorkload,
    plans: tuple[BatchPlan, BatchPlan],
) -> None:
    with pytest.raises(OracleError, match="workload"):
        run_oracle_step("workload", plans[0], model_seed=MODEL_SEED)  # type: ignore[arg-type]
    with pytest.raises(OracleError, match="plan"):
        run_oracle_step(workload, "plan", model_seed=MODEL_SEED)  # type: ignore[arg-type]
    with pytest.raises(OracleError, match="model_seed"):
        run_oracle_step(workload, plans[0], model_seed=True)


def test_oracle_struct_codec_rejects_runtime_types_nonfinite_and_overflow() -> None:
    with pytest.raises(OracleError, match="exact bytes"):
        _decode_f32le(
            bytearray(struct.pack("<f", 1.0)),  # type: ignore[arg-type]
            element_count=1,
            name="value",
        )
    with pytest.raises(OracleError, match="must be numeric"):
        _encode_f32le([True], name="value")
    with pytest.raises(OracleError, match="must be finite"):
        _encode_f32le([math.inf], name="value")
    with pytest.raises(OracleError, match="representable as float32"):
        _encode_f32le([1.0e300], name="value")


def test_oracle_model_loader_compares_exact_reencoded_bytes(
    workload: FashionMNISTWorkload,
    first_result: OracleStepResult,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = FashionMLP(seed=MODEL_SEED)
    registry = TensorRegistry.from_model(model, model_spec=workload.model_spec)
    mismatched = (
        ChunkPayload(first_result.model_chunks[0].chunk_id, b""),
        *first_result.model_chunks[1:],
    )
    monkeypatch.setattr(oracle_module, "_model_chunks", lambda _model, _registry: mismatched)

    with pytest.raises(OracleError, match="loaded model bytes"):
        _load_state_parameters(model, registry, first_result.states)


def test_scalar_update_rejects_incomplete_and_reordered_internal_coverage(
    workload: FashionMNISTWorkload,
    first_result: OracleStepResult,
) -> None:
    model = FashionMLP(seed=MODEL_SEED)
    registry = TensorRegistry.from_model(model, model_spec=workload.model_spec)
    with pytest.raises(OracleError, match="coverage"):
        _update_states_scalar((), (), registry, workload, step=2)

    reordered = (
        first_result.states[1],
        first_result.states[0],
        *first_result.states[2:],
    )
    with pytest.raises(OracleError, match="chunk order"):
        _update_states_scalar(
            reordered,
            first_result.model_chunks,
            registry,
            workload,
            step=2,
        )


def test_oracle_rejects_cursor_that_would_overflow_optimizer_step(
    workload: FashionMNISTWorkload,
) -> None:
    ledger = ledger_for(workload)
    plan = ledger.plan(LedgerCursor(epoch=MAX_STEP, batch=0), world_size=1)

    with pytest.raises(OracleError, match="cannot advance"):
        run_oracle_step(workload, plan, model_seed=MODEL_SEED)
