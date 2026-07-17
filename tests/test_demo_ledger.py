from __future__ import annotations

import hashlib
import subprocess
import sys
from dataclasses import FrozenInstanceError
from typing import cast

import pytest

import shardlift.demo_ledger as demo_ledger_module
from shardlift.canonical import JSONValue, encode_canonical_json
from shardlift.demo_ledger import (
    COMMITTED_LEDGER_TRACE_SCHEMA,
    DEMO_MAX_COMMITTED_BATCHES,
    CommittedBatchReceipt,
    CommittedLedgerTrace,
    DemoLedgerError,
    build_committed_ledger_trace,
    committed_batch_receipt_from_plan,
    verify_committed_ledger_trace,
)
from shardlift.ledger import (
    GLOBAL_BATCH_SIZE,
    BatchPlan,
    DataLedger,
    LedgerCursor,
    LedgerSlot,
    LedgerValidationError,
    WorkerPlacement,
)

_CONFIG_SHA256 = "a" * 64
_DATASET_SHA256 = "b" * 64
_THREE_BATCH_GOLDEN_SHA256 = "f4eb9cdf999bc053de4f247d5ac5de8144a5ee7beb84bb0b11e6135e17a47dfc"


class _DerivedLedger(DataLedger):
    pass


class _DerivedBatchPlan(BatchPlan):
    pass


class _DerivedCursor(LedgerCursor):
    pass


class _DerivedSlot(LedgerSlot):
    pass


class _DerivedPlacement(WorkerPlacement):
    pass


class _DerivedReceipt(CommittedBatchReceipt):
    pass


class _DerivedTrace(CommittedLedgerTrace):
    pass


class _PlanTuple(tuple[BatchPlan, ...]):
    pass


class _SampleTuple(tuple[int, ...]):
    pass


class _Digest(str):
    pass


def _ledger(*, run_seed: int = 0x5A17) -> DataLedger:
    return DataLedger(
        tuple(range(GLOBAL_BATCH_SIZE * 4)),
        run_seed=run_seed,
        dataset_sha256=_DATASET_SHA256,
        config_sha256=_CONFIG_SHA256,
    )


def _plans(
    ledger: DataLedger,
    *,
    count: int,
    world_size: int,
) -> tuple[BatchPlan, ...]:
    cursor = DataLedger.initial_cursor()
    result: list[BatchPlan] = []
    for _ in range(count):
        plan = ledger.plan(cursor, world_size=world_size)
        result.append(plan)
        cursor = plan.next_cursor
    return tuple(result)


def _copy_plan(plan: BatchPlan, *, field: str, value: object) -> BatchPlan:
    result = object.__new__(BatchPlan)
    for name in BatchPlan.__dataclass_fields__:
        object.__setattr__(result, name, getattr(plan, name))
    object.__setattr__(result, field, value)
    return result


def _copy_receipt(
    receipt: CommittedBatchReceipt,
    *,
    field: str,
    value: object,
) -> CommittedBatchReceipt:
    result = object.__new__(CommittedBatchReceipt)
    for name in CommittedBatchReceipt.__dataclass_fields__:
        object.__setattr__(result, name, getattr(receipt, name))
    object.__setattr__(result, field, value)
    return result


def _copy_slot(slot: LedgerSlot, *, field: str, value: object) -> LedgerSlot:
    result = object.__new__(LedgerSlot)
    for name in LedgerSlot.__dataclass_fields__:
        object.__setattr__(result, name, getattr(slot, name))
    object.__setattr__(result, field, value)
    return result


def _copy_placement(
    placement: WorkerPlacement,
    *,
    field: str,
    value: object,
) -> WorkerPlacement:
    result = object.__new__(WorkerPlacement)
    for name in WorkerPlacement.__dataclass_fields__:
        object.__setattr__(result, name, getattr(placement, name))
    object.__setattr__(result, field, value)
    return result


def _copy_as_derived_slot(slot: LedgerSlot) -> _DerivedSlot:
    result = object.__new__(_DerivedSlot)
    for name in LedgerSlot.__dataclass_fields__:
        object.__setattr__(result, name, getattr(slot, name))
    return result


def _copy_as_derived_placement(placement: WorkerPlacement) -> _DerivedPlacement:
    result = object.__new__(_DerivedPlacement)
    for name in WorkerPlacement.__dataclass_fields__:
        object.__setattr__(result, name, getattr(placement, name))
    return result


def _copy_trace(
    trace: CommittedLedgerTrace,
    *,
    field: str,
    value: object,
) -> CommittedLedgerTrace:
    result = object.__new__(CommittedLedgerTrace)
    for name in CommittedLedgerTrace.__dataclass_fields__:
        object.__setattr__(result, name, getattr(trace, name))
    object.__setattr__(result, field, value)
    return result


def _copy_as_derived_plan(plan: BatchPlan) -> _DerivedBatchPlan:
    result = object.__new__(_DerivedBatchPlan)
    for name in BatchPlan.__dataclass_fields__:
        object.__setattr__(result, name, getattr(plan, name))
    return result


def _copy_as_derived_receipt(receipt: CommittedBatchReceipt) -> _DerivedReceipt:
    result = object.__new__(_DerivedReceipt)
    for name in CommittedBatchReceipt.__dataclass_fields__:
        object.__setattr__(result, name, getattr(receipt, name))
    return result


def _copy_as_derived_trace(trace: CommittedLedgerTrace) -> _DerivedTrace:
    result = object.__new__(_DerivedTrace)
    for name in CommittedLedgerTrace.__dataclass_fields__:
        object.__setattr__(result, name, getattr(trace, name))
    return result


def _trace_document(plans: tuple[BatchPlan, ...]) -> dict[str, JSONValue]:
    return {
        "batches": [
            {
                "batch": plan.cursor.batch,
                "epoch": plan.cursor.epoch,
                "sample_ids": list(plan.sample_ids),
            }
            for plan in plans
        ],
        "schema": COMMITTED_LEDGER_TRACE_SCHEMA,
    }


def _retarget_trace_receipts(
    trace: CommittedLedgerTrace,
    receipts: tuple[CommittedBatchReceipt, ...],
) -> CommittedLedgerTrace:
    document: dict[str, JSONValue] = {
        "batches": [
            {
                "batch": receipt.cursor_batch,
                "epoch": receipt.cursor_epoch,
                "sample_ids": list(receipt.sample_ids),
            }
            for receipt in receipts
        ],
        "schema": COMMITTED_LEDGER_TRACE_SCHEMA,
    }
    canonical = encode_canonical_json(document)
    changed = _copy_trace(trace, field="receipts", value=receipts)
    changed = _copy_trace(changed, field="_canonical_bytes", value=canonical)
    return _copy_trace(
        changed,
        field="sha256",
        value=hashlib.sha256(canonical).hexdigest(),
    )


def test_receipt_is_exact_frozen_factory_owned_evidence() -> None:
    ledger = _ledger()
    plan = _plans(ledger, count=1, world_size=4)[0]

    receipt = committed_batch_receipt_from_plan(ledger, plan)

    assert type(receipt) is CommittedBatchReceipt
    assert receipt.cursor_epoch == plan.cursor.epoch
    assert receipt.cursor_batch == plan.cursor.batch
    assert receipt.sample_ids == plan.sample_ids
    with pytest.raises(TypeError, match="validated BatchPlan"):
        CommittedBatchReceipt()
    with pytest.raises(FrozenInstanceError):
        receipt.__setattr__("cursor_batch", 7)


def test_trace_is_exact_frozen_bounded_factory_owned_evidence() -> None:
    ledger = _ledger()
    plans = _plans(ledger, count=3, world_size=4)

    trace = build_committed_ledger_trace(
        ledger,
        plans,
        expected_final_cursor=plans[-1].next_cursor,
    )

    assert type(trace) is CommittedLedgerTrace
    assert trace.committed_batches == 3
    assert trace.final_cursor == plans[-1].next_cursor
    assert len(trace.receipts) == DEMO_MAX_COMMITTED_BATCHES
    with pytest.raises(TypeError, match="trusted plans"):
        CommittedLedgerTrace()
    with pytest.raises(FrozenInstanceError):
        trace.__setattr__("sha256", "0" * 64)


def test_digest_is_frozen_canonical_logical_sequence_only() -> None:
    ledger = _ledger()
    plans = _plans(ledger, count=3, world_size=4)

    trace = build_committed_ledger_trace(
        ledger,
        plans,
        expected_final_cursor=plans[-1].next_cursor,
    )
    canonical = encode_canonical_json(_trace_document(plans))

    assert trace._canonical_bytes == canonical
    assert trace.sha256 == hashlib.sha256(canonical).hexdigest()
    assert trace.sha256 == _THREE_BATCH_GOLDEN_SHA256
    assert COMMITTED_LEDGER_TRACE_SCHEMA.encode() in canonical
    assert b"world_size" not in canonical
    assert b"placement" not in canonical
    assert b"ledger_sha256" not in canonical
    assert b"config_sha256" not in canonical
    assert b"dataset_sha256" not in canonical
    alternate_domain = canonical.replace(
        COMMITTED_LEDGER_TRACE_SCHEMA.encode(),
        b"shardlift.killer-demo.committed-ledger-trace.v2",
    )
    assert hashlib.sha256(alternate_domain).hexdigest() != trace.sha256


def test_w4_and_w3_have_identical_committed_hashes() -> None:
    ledger = _ledger()
    plans_w4 = _plans(ledger, count=3, world_size=4)
    plans_w3 = _plans(ledger, count=3, world_size=3)

    trace_w4 = build_committed_ledger_trace(
        ledger,
        plans_w4,
        expected_final_cursor=plans_w4[-1].next_cursor,
    )
    trace_w3 = build_committed_ledger_trace(
        ledger,
        plans_w3,
        expected_final_cursor=plans_w3[-1].next_cursor,
    )

    assert plans_w4[0].placements != plans_w3[0].placements
    assert trace_w4.receipts == trace_w3.receipts
    assert trace_w4.sha256 == trace_w3.sha256
    assert trace_w4.sha256 == _THREE_BATCH_GOLDEN_SHA256
    assert trace_w4._canonical_bytes == trace_w3._canonical_bytes
    verified = verify_committed_ledger_trace(
        trace_w4,
        ledger,
        plans_w3,
        expected_final_cursor=plans_w3[-1].next_cursor,
    )
    assert verified == trace_w3
    assert verified is not trace_w4


@pytest.mark.parametrize(
    "count",
    [1, 2, 3],
)
def test_supported_trace_lengths_round_trip(count: int) -> None:
    ledger = _ledger()
    plans = _plans(ledger, count=count, world_size=4)
    trace = build_committed_ledger_trace(
        ledger,
        plans,
        expected_final_cursor=plans[-1].next_cursor,
    )

    assert (
        verify_committed_ledger_trace(
            trace,
            ledger,
            plans,
            expected_final_cursor=plans[-1].next_cursor,
        )
        == trace
    )


@pytest.mark.parametrize(
    "plans",
    [(), [], (None,)],
)
def test_builder_rejects_empty_inexact_or_nonplan_sequences(plans: object) -> None:
    ledger = _ledger()

    with pytest.raises(DemoLedgerError):
        build_committed_ledger_trace(
            ledger,
            cast(tuple[BatchPlan, ...], plans),
            expected_final_cursor=DataLedger.initial_cursor(),
        )


def test_builder_rejects_tuple_subclasses_and_more_than_three_plans() -> None:
    ledger = _ledger()
    plans = _plans(ledger, count=4, world_size=4)

    with pytest.raises(DemoLedgerError, match="exact nonempty tuple"):
        build_committed_ledger_trace(
            ledger,
            _PlanTuple(plans[:1]),
            expected_final_cursor=plans[0].next_cursor,
        )
    with pytest.raises(DemoLedgerError, match="at most 3"):
        build_committed_ledger_trace(
            ledger,
            plans,
            expected_final_cursor=plans[-1].next_cursor,
        )


def test_public_apis_require_exact_ledger_and_plan_types() -> None:
    ledger = _ledger()
    plan = _plans(ledger, count=1, world_size=4)[0]
    derived_ledger = _DerivedLedger(
        tuple(range(GLOBAL_BATCH_SIZE * 4)),
        run_seed=0x5A17,
        dataset_sha256=_DATASET_SHA256,
        config_sha256=_CONFIG_SHA256,
    )
    derived_plan = _copy_as_derived_plan(plan)

    with pytest.raises(DemoLedgerError, match="exact DataLedger"):
        committed_batch_receipt_from_plan(derived_ledger, plan)
    with pytest.raises(DemoLedgerError, match="exact DataLedger"):
        build_committed_ledger_trace(
            derived_ledger,
            (plan,),
            expected_final_cursor=plan.next_cursor,
        )
    with pytest.raises(DemoLedgerError, match="exact BatchPlan"):
        committed_batch_receipt_from_plan(ledger, derived_plan)
    with pytest.raises(DemoLedgerError, match="exact BatchPlan"):
        build_committed_ledger_trace(
            ledger,
            (derived_plan,),
            expected_final_cursor=plan.next_cursor,
        )


def test_builder_requires_exact_valid_expected_final_cursor() -> None:
    ledger = _ledger()
    plan = _plans(ledger, count=1, world_size=4)[0]
    derived_cursor = _DerivedCursor(
        epoch=plan.next_cursor.epoch,
        batch=plan.next_cursor.batch,
    )
    invalid_cursor = object.__new__(LedgerCursor)
    object.__setattr__(invalid_cursor, "epoch", True)
    object.__setattr__(invalid_cursor, "batch", plan.next_cursor.batch)

    with pytest.raises(DemoLedgerError, match="exact LedgerCursor"):
        build_committed_ledger_trace(
            ledger,
            (plan,),
            expected_final_cursor=derived_cursor,
        )
    with pytest.raises(DemoLedgerError, match="is invalid"):
        build_committed_ledger_trace(
            ledger,
            (plan,),
            expected_final_cursor=invalid_cursor,
        )


def test_builder_rejects_duplicate_missing_reordered_and_skipped_plans() -> None:
    ledger = _ledger()
    plans = _plans(ledger, count=3, world_size=4)

    with pytest.raises(DemoLedgerError, match="cursor chain"):
        build_committed_ledger_trace(
            ledger,
            (plans[0], plans[0]),
            expected_final_cursor=plans[1].next_cursor,
        )
    with pytest.raises(DemoLedgerError, match="does not reach"):
        build_committed_ledger_trace(
            ledger,
            (plans[0],),
            expected_final_cursor=plans[1].next_cursor,
        )
    with pytest.raises(DemoLedgerError, match="cursor chain"):
        build_committed_ledger_trace(
            ledger,
            (plans[1], plans[0]),
            expected_final_cursor=plans[1].next_cursor,
        )
    with pytest.raises(DemoLedgerError, match="cursor chain"):
        build_committed_ledger_trace(
            ledger,
            (plans[0], plans[2]),
            expected_final_cursor=plans[2].next_cursor,
        )


@pytest.mark.parametrize(
    ("field", "replacement"),
    [
        ("ledger_sha256", "0" * 64),
        ("config_sha256", "1" * 64),
        ("dataset_sha256", "2" * 64),
        ("sample_ids", tuple([0] * GLOBAL_BATCH_SIZE)),
        ("sample_ids", list(range(GLOBAL_BATCH_SIZE))),
        ("world_size", True),
        ("cursor", LedgerCursor(epoch=0, batch=1)),
        ("next_cursor", LedgerCursor(epoch=0, batch=3)),
    ],
)
def test_receipt_builder_rejects_forged_plan_fields(field: str, replacement: object) -> None:
    ledger = _ledger()
    plan = _plans(ledger, count=1, world_size=4)[0]
    forged = _copy_plan(plan, field=field, value=replacement)

    with pytest.raises(DemoLedgerError):
        committed_batch_receipt_from_plan(ledger, forged)


def test_every_plan_is_revalidated_by_the_trusted_ledger(monkeypatch: pytest.MonkeyPatch) -> None:
    ledger = _ledger()
    plans = _plans(ledger, count=3, world_size=4)
    calls: list[tuple[DataLedger, BatchPlan]] = []
    original = DataLedger.validate_plan

    def recording_validate_plan(self: DataLedger, plan: BatchPlan) -> None:
        calls.append((self, plan))
        original(self, plan)

    monkeypatch.setattr(DataLedger, "validate_plan", recording_validate_plan)

    build_committed_ledger_trace(
        ledger,
        plans,
        expected_final_cursor=plans[-1].next_cursor,
    )

    assert [plan for owner, plan in calls if owner is ledger] == list(plans)
    assert [plan for owner, plan in calls if owner is not ledger] == list(plans)


def test_deep_inexact_and_forged_plan_fields_are_rejected() -> None:
    ledger = _ledger()
    plan = _plans(ledger, count=1, world_size=4)[0]
    bool_cursor = object.__new__(LedgerCursor)
    object.__setattr__(bool_cursor, "epoch", 0)
    object.__setattr__(bool_cursor, "batch", True)
    list_slot = _copy_slot(plan.slots[0], field="sample_ids", value=list(plan.slots[0].sample_ids))
    list_placement = _copy_placement(
        plan.placements[0],
        field="slot_indices",
        value=list(plan.placements[0].slot_indices),
    )
    forged_plans = (
        _copy_plan(plan, field="ledger_sha256", value=_Digest(plan.ledger_sha256)),
        _copy_plan(
            plan,
            field="cursor",
            value=_DerivedCursor(epoch=plan.cursor.epoch, batch=plan.cursor.batch),
        ),
        _copy_plan(plan, field="next_cursor", value=bool_cursor),
        _copy_plan(plan, field="slots", value=list(plan.slots)),
        _copy_plan(
            plan,
            field="slots",
            value=(_copy_as_derived_slot(plan.slots[0]), *plan.slots[1:]),
        ),
        _copy_plan(plan, field="slots", value=(list_slot, *plan.slots[1:])),
        _copy_plan(plan, field="placements", value=list(plan.placements)),
        _copy_plan(
            plan,
            field="placements",
            value=(_copy_as_derived_placement(plan.placements[0]), *plan.placements[1:]),
        ),
        _copy_plan(
            plan,
            field="placements",
            value=(list_placement, *plan.placements[1:]),
        ),
    )

    for forged in forged_plans:
        with pytest.raises(DemoLedgerError):
            committed_batch_receipt_from_plan(ledger, forged)


def test_changed_sample_universe_cannot_reuse_declared_ledger_identity() -> None:
    ledger = _ledger()
    object.__setattr__(ledger, "_sample_ids", tuple(reversed(ledger._sample_ids)))
    object.__setattr__(ledger, "_cached_epoch", None)
    object.__setattr__(ledger, "_cached_sample_order", None)
    forged_plan = ledger.plan(DataLedger.initial_cursor(), world_size=4)

    with pytest.raises(DemoLedgerError, match="declared identity"):
        committed_batch_receipt_from_plan(ledger, forged_plan)


def test_duplicate_sample_universe_is_rejected_before_reconstruction() -> None:
    ledger = _ledger()
    plan = _plans(ledger, count=1, world_size=4)[0]
    object.__setattr__(
        ledger,
        "_sample_ids",
        (ledger._sample_ids[0], ledger._sample_ids[0], *ledger._sample_ids[2:]),
    )

    with pytest.raises(DemoLedgerError, match="must be unique"):
        committed_batch_receipt_from_plan(ledger, plan)


def test_changed_sample_digest_cannot_reuse_declared_ledger_identity() -> None:
    ledger = _ledger()
    plan = _plans(ledger, count=1, world_size=4)[0]
    object.__setattr__(ledger, "_sample_ids_sha256", "c" * 64)

    with pytest.raises(DemoLedgerError, match="declared identity"):
        committed_batch_receipt_from_plan(ledger, plan)


def test_changed_run_seed_is_detected_even_with_a_warm_epoch_cache() -> None:
    ledger = _ledger()
    plan = _plans(ledger, count=1, world_size=4)[0]
    object.__setattr__(ledger, "_run_seed", ledger.run_seed + 1)

    with pytest.raises(DemoLedgerError, match="declared identity"):
        committed_batch_receipt_from_plan(ledger, plan)


def test_clean_ledger_rejects_a_plan_from_a_corrupted_epoch_cache() -> None:
    ledger = _ledger()
    cached = ledger.epoch_sample_ids(0)
    object.__setattr__(ledger, "_cached_sample_order", tuple(reversed(cached)))
    forged_plan = ledger.plan(DataLedger.initial_cursor(), world_size=4)

    with pytest.raises(DemoLedgerError, match="trusted ledger validation"):
        committed_batch_receipt_from_plan(ledger, forged_plan)


def test_snapshot_runtime_failure_is_wrapped(monkeypatch: pytest.MonkeyPatch) -> None:
    ledger = _ledger()
    plan = _plans(ledger, count=1, world_size=4)[0]

    def reject_initial_cursor() -> LedgerCursor:
        raise TypeError("injected cursor failure")

    monkeypatch.setattr(DataLedger, "initial_cursor", staticmethod(reject_initial_cursor))

    with pytest.raises(DemoLedgerError, match="could not be snapshotted"):
        committed_batch_receipt_from_plan(ledger, plan)


def test_clean_ledger_reconstruction_failure_is_wrapped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ledger = _ledger()
    plan = _plans(ledger, count=1, world_size=4)[0]

    def reject_init(self: DataLedger, *args: object, **kwargs: object) -> None:
        del self, args, kwargs
        raise LedgerValidationError("injected reconstruction failure")

    monkeypatch.setattr(DataLedger, "__init__", reject_init)

    with pytest.raises(DemoLedgerError, match="cannot reconstruct"):
        committed_batch_receipt_from_plan(ledger, plan)


def test_receipt_rejects_identity_change_between_valid_snapshots(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ledger = _ledger()
    plan = _plans(ledger, count=1, world_size=4)[0]
    original = demo_ledger_module._trusted_ledger_snapshot
    calls = 0

    def changing_snapshot(selected: DataLedger) -> object:
        nonlocal calls
        calls += 1
        snapshot = original(selected)
        if calls == 2:
            object.__setattr__(snapshot.identity, "run_seed", snapshot.identity.run_seed + 1)
        return snapshot

    monkeypatch.setattr(demo_ledger_module, "_trusted_ledger_snapshot", changing_snapshot)

    with pytest.raises(DemoLedgerError, match="identity changed"):
        committed_batch_receipt_from_plan(ledger, plan)


def test_trace_rejects_identity_change_between_valid_snapshots(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ledger = _ledger()
    plan = _plans(ledger, count=1, world_size=4)[0]
    original = demo_ledger_module._trusted_ledger_snapshot
    calls = 0

    def changing_snapshot(selected: DataLedger) -> object:
        nonlocal calls
        calls += 1
        snapshot = original(selected)
        if calls == 2:
            object.__setattr__(snapshot.identity, "run_seed", snapshot.identity.run_seed + 1)
        return snapshot

    monkeypatch.setattr(demo_ledger_module, "_trusted_ledger_snapshot", changing_snapshot)

    with pytest.raises(DemoLedgerError, match="identity changed"):
        build_committed_ledger_trace(
            ledger,
            (plan,),
            expected_final_cursor=plan.next_cursor,
        )


def test_trusted_ledger_validation_failure_is_fail_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ledger = _ledger()
    plan = _plans(ledger, count=1, world_size=4)[0]

    def reject(self: DataLedger, selected: BatchPlan) -> None:
        del self, selected
        raise LedgerValidationError("injected trusted rejection")

    monkeypatch.setattr(DataLedger, "validate_plan", reject)

    with pytest.raises(DemoLedgerError, match="trusted ledger validation"):
        committed_batch_receipt_from_plan(ledger, plan)


def test_ledger_identity_must_remain_stable_during_receipt_build(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ledger = _ledger()
    plan = _plans(ledger, count=1, world_size=4)[0]
    original = DataLedger.validate_plan

    def mutate_identity(self: DataLedger, selected: BatchPlan) -> None:
        original(self, selected)
        object.__setattr__(self, "_run_seed", self.run_seed + 1)

    monkeypatch.setattr(DataLedger, "validate_plan", mutate_identity)

    with pytest.raises(DemoLedgerError, match="identity changed"):
        committed_batch_receipt_from_plan(ledger, plan)


def test_ledger_identity_must_remain_stable_during_trace_build(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ledger = _ledger()
    plan = _plans(ledger, count=1, world_size=4)[0]
    original = DataLedger.validate_plan

    def mutate_identity(self: DataLedger, selected: BatchPlan) -> None:
        original(self, selected)
        object.__setattr__(self, "_run_seed", self.run_seed + 1)

    monkeypatch.setattr(DataLedger, "validate_plan", mutate_identity)

    with pytest.raises(DemoLedgerError, match="identity changed"):
        build_committed_ledger_trace(
            ledger,
            (plan,),
            expected_final_cursor=plan.next_cursor,
        )


def test_inexact_sample_id_tuple_is_rejected_after_trusted_validation() -> None:
    ledger = _ledger()
    plan = _plans(ledger, count=1, world_size=4)[0]
    forged = _copy_plan(plan, field="sample_ids", value=_SampleTuple(plan.sample_ids))

    with pytest.raises(DemoLedgerError, match="exact tuple"):
        committed_batch_receipt_from_plan(ledger, forged)


def test_ledger_identity_requires_a_complete_batch(monkeypatch: pytest.MonkeyPatch) -> None:
    ledger = _ledger()
    plan = _plans(ledger, count=1, world_size=4)[0]
    object.__setattr__(ledger, "_sample_ids", tuple(range(GLOBAL_BATCH_SIZE - 1)))

    def encode_cursor(self: DataLedger, cursor: LedgerCursor) -> bytes:
        del self, cursor
        return b"identity"

    monkeypatch.setattr(DataLedger, "encode_cursor", encode_cursor)

    with pytest.raises(DemoLedgerError, match="one complete batch"):
        committed_batch_receipt_from_plan(ledger, plan)


def test_ledger_identity_requires_nonempty_exact_cursor_bytes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ledger = _ledger()
    plan = _plans(ledger, count=1, world_size=4)[0]

    def encode_cursor(self: DataLedger, cursor: LedgerCursor) -> bytes:
        del self, cursor
        return b""

    monkeypatch.setattr(DataLedger, "encode_cursor", encode_cursor)

    with pytest.raises(DemoLedgerError, match="cursor encoding"):
        committed_batch_receipt_from_plan(ledger, plan)


def test_canonical_encoding_failure_is_fail_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    ledger = _ledger()
    plan = _plans(ledger, count=1, world_size=4)[0]

    def reject_encoding(*args: object, **kwargs: object) -> bytes:
        del args, kwargs
        raise ValueError("injected encoder rejection")

    monkeypatch.setattr(demo_ledger_module, "encode_canonical_json", reject_encoding)

    with pytest.raises(DemoLedgerError, match="cannot be encoded canonically"):
        build_committed_ledger_trace(
            ledger,
            (plan,),
            expected_final_cursor=plan.next_cursor,
        )


@pytest.mark.parametrize(
    ("field", "replacement"),
    [
        ("_config_sha256", True),
        ("_dataset_sha256", "A" * 64),
        ("_run_seed", -1),
        ("_sample_ids", None),
    ],
)
def test_corrupted_ledger_identity_is_rejected(field: str, replacement: object) -> None:
    ledger = _ledger()
    plan = _plans(ledger, count=1, world_size=4)[0]
    object.__setattr__(ledger, field, replacement)

    with pytest.raises(DemoLedgerError):
        committed_batch_receipt_from_plan(ledger, plan)


def test_verifier_rejects_non_factory_and_inexact_trace_objects() -> None:
    ledger = _ledger()
    plans = _plans(ledger, count=1, world_size=4)
    trace = build_committed_ledger_trace(
        ledger,
        plans,
        expected_final_cursor=plans[-1].next_cursor,
    )
    unowned = _copy_trace(trace, field="_seal", value=object())
    derived = _copy_as_derived_trace(trace)

    for forged in (unowned, derived, cast(CommittedLedgerTrace, object())):
        with pytest.raises(DemoLedgerError, match="factory-owned"):
            verify_committed_ledger_trace(
                forged,
                ledger,
                plans,
                expected_final_cursor=plans[-1].next_cursor,
            )


@pytest.mark.parametrize(
    ("field", "replacement", "message"),
    [
        ("receipts", [], "exact tuple"),
        ("receipts", (), "1..3"),
        ("receipts", (None,), "factory-owned"),
        ("sha256", "A" * 64, "lowercase SHA-256"),
        ("sha256", "0" * 64, "does not match"),
        ("_canonical_bytes", b"{}", "snapshot changed"),
        ("_canonical_bytes", bytearray(b"{}"), "snapshot changed"),
        ("final_cursor", object(), "exact LedgerCursor"),
    ],
)
def test_verifier_rejects_forged_trace_fields(
    field: str,
    replacement: object,
    message: str,
) -> None:
    ledger = _ledger()
    plans = _plans(ledger, count=1, world_size=4)
    trace = build_committed_ledger_trace(
        ledger,
        plans,
        expected_final_cursor=plans[-1].next_cursor,
    )
    forged = _copy_trace(trace, field=field, value=replacement)

    with pytest.raises(DemoLedgerError, match=message):
        verify_committed_ledger_trace(
            forged,
            ledger,
            plans,
            expected_final_cursor=plans[-1].next_cursor,
        )


@pytest.mark.parametrize(
    ("field", "replacement"),
    [
        ("_seal", object()),
        ("cursor_epoch", True),
        ("cursor_batch", -1),
        ("sample_ids", []),
        ("sample_ids", tuple(range(GLOBAL_BATCH_SIZE - 1))),
        ("sample_ids", tuple([0] * GLOBAL_BATCH_SIZE)),
        ("sample_ids", (True, *tuple(range(1, GLOBAL_BATCH_SIZE)))),
    ],
)
def test_verifier_rejects_forged_receipt_fields(field: str, replacement: object) -> None:
    ledger = _ledger()
    plans = _plans(ledger, count=1, world_size=4)
    trace = build_committed_ledger_trace(
        ledger,
        plans,
        expected_final_cursor=plans[-1].next_cursor,
    )
    forged_receipt = _copy_receipt(trace.receipts[0], field=field, value=replacement)
    forged = _copy_trace(trace, field="receipts", value=(forged_receipt,))

    with pytest.raises(DemoLedgerError):
        verify_committed_ledger_trace(
            forged,
            ledger,
            plans,
            expected_final_cursor=plans[-1].next_cursor,
        )


def test_verifier_rejects_inexact_receipts_and_too_many_receipts() -> None:
    ledger = _ledger()
    plans = _plans(ledger, count=3, world_size=4)
    trace = build_committed_ledger_trace(
        ledger,
        plans,
        expected_final_cursor=plans[-1].next_cursor,
    )
    derived = _copy_as_derived_receipt(trace.receipts[0])
    inexact = _copy_trace(trace, field="receipts", value=(derived,))
    too_many = _copy_trace(
        trace,
        field="receipts",
        value=(*trace.receipts, trace.receipts[0]),
    )

    for forged in (inexact, too_many):
        with pytest.raises(DemoLedgerError):
            verify_committed_ledger_trace(
                forged,
                ledger,
                plans,
                expected_final_cursor=plans[-1].next_cursor,
            )


def test_verifier_rejects_self_consistent_duplicate_missing_and_reordered_traces() -> None:
    ledger = _ledger()
    plans = _plans(ledger, count=3, world_size=4)
    trace = build_committed_ledger_trace(
        ledger,
        plans,
        expected_final_cursor=plans[-1].next_cursor,
    )
    forged_traces = (
        _retarget_trace_receipts(trace, (trace.receipts[0], trace.receipts[0])),
        _retarget_trace_receipts(trace, trace.receipts[:2]),
        _retarget_trace_receipts(trace, tuple(reversed(trace.receipts))),
    )

    for forged in forged_traces:
        with pytest.raises(DemoLedgerError, match="differs from trusted plan"):
            verify_committed_ledger_trace(
                forged,
                ledger,
                plans,
                expected_final_cursor=plans[-1].next_cursor,
            )


def test_verifier_rejects_trace_from_a_different_trusted_plan_sequence() -> None:
    ledger = _ledger()
    two_plans = _plans(ledger, count=2, world_size=4)
    three_plans = _plans(ledger, count=3, world_size=3)
    trace = build_committed_ledger_trace(
        ledger,
        two_plans,
        expected_final_cursor=two_plans[-1].next_cursor,
    )

    with pytest.raises(DemoLedgerError, match="differs from trusted plan"):
        verify_committed_ledger_trace(
            trace,
            ledger,
            three_plans,
            expected_final_cursor=three_plans[-1].next_cursor,
        )


def test_module_import_does_not_load_torch() -> None:
    completed = subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            "import sys; import shardlift.demo_ledger; assert 'torch' not in sys.modules",
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr
