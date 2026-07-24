from __future__ import annotations

import copy
import pickle
import threading
from dataclasses import replace
from typing import Final, cast

import pytest

import shardlift.ledger as ledger_module
from shardlift.canonical import (
    JSONValue,
    canonical_sha256,
    decode_canonical_json,
    encode_canonical_json,
)
from shardlift.ledger import (
    GLOBAL_BATCH_SIZE,
    LOGICAL_SLOT_COUNT,
    SLOT_SIZE,
    BatchPlan,
    DataLedger,
    LedgerConfigurationError,
    LedgerCursor,
    LedgerSerializationError,
    LedgerSlot,
    LedgerValidationError,
    WorkerPlacement,
    step_cursor_sha256,
)

DATASET_SHA256: Final = "1" * 64
CONFIG_SHA256: Final = "2" * 64
RUN_SEED: Final = 0x0123456789ABCDEF


def make_ledger(
    sample_count: int = GLOBAL_BATCH_SIZE * 3,
    *,
    sample_offset: int = 0,
    run_seed: int = RUN_SEED,
    dataset_sha256: str = DATASET_SHA256,
    config_sha256: str = CONFIG_SHA256,
) -> DataLedger:
    return DataLedger(
        tuple(range(sample_offset, sample_offset + sample_count)),
        run_seed=run_seed,
        dataset_sha256=dataset_sha256,
        config_sha256=config_sha256,
    )


def consume(
    ledger: DataLedger,
    cursor: LedgerCursor,
    *,
    count: int,
    world_size: int,
) -> tuple[list[tuple[int, int, int]], LedgerCursor]:
    records: list[tuple[int, int, int]] = []
    for _ in range(count):
        plan = ledger.plan(cursor, world_size=world_size)
        ledger.validate_plan(plan)
        records.extend((cursor.epoch, cursor.batch, sample_id) for sample_id in plan.sample_ids)
        cursor = plan.next_cursor
    return records, cursor


def decode_cursor_record(encoded: bytes) -> dict[str, JSONValue]:
    value = decode_canonical_json(encoded)
    assert isinstance(value, dict)
    return value


def test_step_cursor_digest_is_canonical_and_rejects_ambiguous_integers() -> None:
    class IntSubclass(int):
        pass

    assert step_cursor_sha256(epoch=1, batch=2) == canonical_sha256(
        {"batch": 2, "epoch": 1, "schema": "shardlift.step-cursor.v1"}
    )
    with pytest.raises(LedgerValidationError, match=r"cursor\.epoch"):
        step_cursor_sha256(epoch=True, batch=0)
    with pytest.raises(LedgerValidationError, match=r"cursor\.batch"):
        step_cursor_sha256(epoch=0, batch=-1)
    with pytest.raises(LedgerValidationError, match=r"cursor\.epoch"):
        step_cursor_sha256(epoch=IntSubclass(1), batch=0)


def test_epoch_permutation_is_owned_stable_and_seeded() -> None:
    first = make_ledger()
    restarted = make_ledger()

    epoch_zero = first.epoch_sample_ids(0)
    assert epoch_zero == first.epoch_sample_ids(0)
    assert epoch_zero == restarted.epoch_sample_ids(0)
    assert epoch_zero[:24] == (
        124,
        89,
        26,
        14,
        141,
        285,
        79,
        55,
        182,
        152,
        229,
        212,
        155,
        154,
        201,
        177,
        92,
        235,
        63,
        43,
        140,
        231,
        187,
        260,
    )
    assert len(epoch_zero) == first.sample_count
    assert set(epoch_zero) == set(range(first.sample_count))
    assert first.epoch_sample_ids(1) != epoch_zero
    assert make_ledger(run_seed=RUN_SEED + 1).epoch_sample_ids(0) != epoch_zero


def test_epoch_cache_publication_cannot_mix_concurrent_epochs() -> None:
    class FormerTwoFieldInterleavingLedger(DataLedger):
        __slots__ = ("_epoch_one_written", "_epoch_two_order_written")

        _epoch_one_written: threading.Event
        _epoch_two_order_written: threading.Event

        def __init__(self) -> None:
            self._epoch_one_written = threading.Event()
            self._epoch_two_order_written = threading.Event()
            super().__init__(
                tuple(range(GLOBAL_BATCH_SIZE * 3)),
                run_seed=RUN_SEED,
                dataset_sha256=DATASET_SHA256,
                config_sha256=CONFIG_SHA256,
            )

        def __setattr__(self, name: str, value: object) -> None:
            # Recreate the former two-field cache publication deterministically.
            # The atomic cache entry never enters these compatibility hooks.
            if name == "_cached_epoch" and value == 1:
                object.__setattr__(self, name, value)
                self._epoch_one_written.set()
                assert self._epoch_two_order_written.wait(timeout=5)
                return
            if name == "_cached_epoch" and value == 2:
                assert self._epoch_one_written.wait(timeout=5)
                object.__setattr__(self, name, value)
                return
            if (
                name == "_cached_sample_order"
                and threading.current_thread().name == "ledger-epoch-two"
            ):
                object.__setattr__(self, name, value)
                self._epoch_two_order_written.set()
                return
            object.__setattr__(self, name, value)

    ledger = FormerTwoFieldInterleavingLedger()
    results: dict[int, tuple[int, ...]] = {}
    errors: list[BaseException] = []

    def calculate(epoch: int) -> None:
        try:
            results[epoch] = ledger.epoch_sample_ids(epoch)
        except BaseException as error:  # pragma: no cover - asserted below
            errors.append(error)

    threads = (
        threading.Thread(target=calculate, args=(1,), name="ledger-epoch-one"),
        threading.Thread(target=calculate, args=(2,), name="ledger-epoch-two"),
    )
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)

    assert all(not thread.is_alive() for thread in threads)
    assert errors == []
    assert results[1] == make_ledger().epoch_sample_ids(1)
    assert results[2] == make_ledger().epoch_sample_ids(2)
    assert ledger.plan(LedgerCursor(epoch=2, batch=0), world_size=4).sample_ids == (
        make_ledger().plan(LedgerCursor(epoch=2, batch=0), world_size=4).sample_ids
    )


def test_warm_epoch_cache_preserves_copy_and_pickle_compatibility() -> None:
    ledger = make_ledger()
    expected = ledger.epoch_sample_ids(2)

    restored_ledgers = (
        copy.copy(ledger),
        copy.deepcopy(ledger),
        pickle.loads(pickle.dumps(ledger)),
    )

    for restored in restored_ledgers:
        assert restored.epoch_sample_ids(2) == expected
        assert restored.ledger_sha256 == ledger.ledger_sha256


def test_batch_slots_do_not_depend_on_world_size() -> None:
    ledger = make_ledger()
    cursor = LedgerCursor(epoch=2, batch=1)

    four = ledger.plan(cursor, world_size=4)
    three = ledger.plan(cursor, world_size=3)

    assert four.sample_ids == three.sample_ids
    assert four.slots == three.slots
    assert len(four.sample_ids) == GLOBAL_BATCH_SIZE
    assert tuple(len(slot.sample_ids) for slot in four.slots) == (SLOT_SIZE,) * 12
    assert tuple(placement.slot_indices for placement in four.placements) == (
        (0, 4, 8),
        (1, 5, 9),
        (2, 6, 10),
        (3, 7, 11),
    )
    assert tuple(placement.slot_indices for placement in three.placements) == (
        (0, 3, 6, 9),
        (1, 4, 7, 10),
        (2, 5, 8, 11),
    )

    assigned_four = [slot for placement in four.placements for slot in placement.slot_indices]
    assigned_three = [slot for placement in three.placements for slot in placement.slot_indices]
    assert sorted(assigned_four) == list(range(LOGICAL_SLOT_COUNT))
    assert sorted(assigned_three) == list(range(LOGICAL_SLOT_COUNT))
    assert len(assigned_four) == len(set(assigned_four))
    assert len(assigned_three) == len(set(assigned_three))


def test_uninterrupted_matches_restart_and_four_to_three() -> None:
    uninterrupted = make_ledger()
    uninterrupted_records, uninterrupted_cursor = consume(
        uninterrupted,
        uninterrupted.initial_cursor(),
        count=8,
        world_size=4,
    )

    before_restart = make_ledger()
    prefix, checkpoint_cursor = consume(
        before_restart,
        before_restart.initial_cursor(),
        count=3,
        world_size=4,
    )
    encoded_cursor = before_restart.encode_cursor(checkpoint_cursor)

    after_restart = make_ledger()
    restored_cursor = after_restart.decode_cursor(encoded_cursor)
    suffix, resumed_cursor = consume(
        after_restart,
        restored_cursor,
        count=5,
        world_size=3,
    )

    assert prefix + suffix == uninterrupted_records
    assert resumed_cursor == uninterrupted_cursor


def test_cursor_names_next_batch_across_epoch_rollover() -> None:
    ledger = make_ledger(GLOBAL_BATCH_SIZE * 2)

    first = ledger.plan(ledger.initial_cursor(), world_size=4)
    second = ledger.plan(first.next_cursor, world_size=4)

    assert first.cursor == LedgerCursor(epoch=0, batch=0)
    assert first.next_cursor == LedgerCursor(epoch=0, batch=1)
    assert second.cursor == LedgerCursor(epoch=0, batch=1)
    assert second.next_cursor == LedgerCursor(epoch=1, batch=0)
    assert ledger.decode_cursor(ledger.encode_cursor(second.next_cursor)) == LedgerCursor(
        epoch=1,
        batch=0,
    )


def test_cursor_serialization_is_canonical_and_bound_to_all_inputs() -> None:
    ledger = make_ledger()
    cursor = LedgerCursor(epoch=7, batch=2)
    encoded = ledger.encode_cursor(cursor)

    assert ledger.encode_cursor(cursor) == encoded
    assert ledger.decode_cursor(encoded) == cursor
    with pytest.raises(LedgerSerializationError, match="canonical JSON"):
        ledger.decode_cursor(encoded + b"\n")
    with pytest.raises(LedgerSerializationError, match=r"config_sha256|ledger"):
        make_ledger(config_sha256="3" * 64).decode_cursor(encoded)
    with pytest.raises(LedgerSerializationError, match=r"dataset_sha256|ledger"):
        make_ledger(dataset_sha256="4" * 64).decode_cursor(encoded)
    with pytest.raises(LedgerSerializationError, match="ledger"):
        make_ledger(run_seed=RUN_SEED + 1).decode_cursor(encoded)
    with pytest.raises(LedgerSerializationError, match="ledger"):
        make_ledger(sample_offset=1).decode_cursor(encoded)


def test_cursor_decoder_rejects_malformed_envelopes_and_values() -> None:
    ledger = make_ledger()
    encoded = ledger.encode_cursor(ledger.initial_cursor())

    with pytest.raises(LedgerSerializationError, match="must be bytes"):
        ledger.decode_cursor(cast(bytes, bytearray(encoded)))
    for over_budget in (b"", b"x" * 4_097):
        with pytest.raises(LedgerSerializationError, match="byte budget"):
            ledger.decode_cursor(over_budget)
    with pytest.raises(LedgerSerializationError, match="envelope must be an object"):
        ledger.decode_cursor(encode_canonical_json([]))

    missing_field = decode_cursor_record(encoded)
    del missing_field["slot_size"]
    with pytest.raises(LedgerSerializationError, match="fields do not match"):
        ledger.decode_cursor(encode_canonical_json(missing_field))

    wrong_cursor_type = decode_cursor_record(encoded)
    wrong_cursor_type["cursor"] = []
    with pytest.raises(LedgerSerializationError, match="cursor must be an object"):
        ledger.decode_cursor(encode_canonical_json(wrong_cursor_type))

    extra_cursor_field = decode_cursor_record(encoded)
    extra_cursor_field["cursor"] = {"batch": 0, "epoch": 0, "last_completed": 0}
    with pytest.raises(LedgerSerializationError, match="cursor fields"):
        ledger.decode_cursor(encode_canonical_json(extra_cursor_field))

    boolean_epoch = decode_cursor_record(encoded)
    boolean_epoch["cursor"] = {"batch": 0, "epoch": True}
    with pytest.raises(LedgerSerializationError, match=r"cursor\.epoch must be an integer"):
        ledger.decode_cursor(encode_canonical_json(boolean_epoch))

    out_of_range_batch = decode_cursor_record(encoded)
    out_of_range_batch["cursor"] = {"batch": ledger.batches_per_epoch, "epoch": 0}
    with pytest.raises(LedgerSerializationError, match=r"cursor\.batch"):
        ledger.decode_cursor(encode_canonical_json(out_of_range_batch))


def test_mapping_boundary_rejects_non_string_keys_from_foreign_decoder() -> None:
    foreign_decoder_result = {1: "not-a-json-object-key"}

    with pytest.raises(LedgerSerializationError, match="foreign decoder keys must be strings"):
        ledger_module._mapping(foreign_decoder_result, name="foreign decoder")


@pytest.mark.parametrize("sample_count", [1, GLOBAL_BATCH_SIZE - 1, GLOBAL_BATCH_SIZE + 1])
def test_partial_batches_are_rejected(sample_count: int) -> None:
    with pytest.raises(LedgerConfigurationError, match="divisible"):
        make_ledger(sample_count)


def test_empty_and_duplicate_sample_ids_are_rejected() -> None:
    with pytest.raises(LedgerConfigurationError, match="complete batch"):
        DataLedger(
            (),
            run_seed=RUN_SEED,
            dataset_sha256=DATASET_SHA256,
            config_sha256=CONFIG_SHA256,
        )

    duplicate_ids = list(range(GLOBAL_BATCH_SIZE))
    duplicate_ids[-1] = duplicate_ids[0]
    with pytest.raises(LedgerConfigurationError, match="unique"):
        DataLedger(
            duplicate_ids,
            run_seed=RUN_SEED,
            dataset_sha256=DATASET_SHA256,
            config_sha256=CONFIG_SHA256,
        )


@pytest.mark.parametrize(
    "sample_id",
    [True, -1, 1 << 64],
)
def test_invalid_sample_ids_are_rejected(sample_id: int) -> None:
    sample_ids = list(range(GLOBAL_BATCH_SIZE))
    sample_ids[-1] = sample_id
    with pytest.raises(LedgerConfigurationError, match="sample_ids"):
        DataLedger(
            sample_ids,
            run_seed=RUN_SEED,
            dataset_sha256=DATASET_SHA256,
            config_sha256=CONFIG_SHA256,
        )


@pytest.mark.parametrize("digest", ["", "a" * 63, "A" * 64, "g" * 64])
def test_invalid_binding_digests_are_rejected(digest: str) -> None:
    with pytest.raises(LedgerConfigurationError, match="lowercase SHA-256"):
        make_ledger(dataset_sha256=digest)


@pytest.mark.parametrize("run_seed", [True, -1, 1 << 64])
def test_invalid_run_seeds_are_rejected(run_seed: int) -> None:
    with pytest.raises(LedgerConfigurationError, match="run_seed"):
        make_ledger(run_seed=run_seed)


def test_bad_cursors_and_world_sizes_are_rejected() -> None:
    ledger = make_ledger()

    with pytest.raises(LedgerValidationError, match=r"cursor\.batch"):
        ledger.plan(LedgerCursor(epoch=0, batch=ledger.batches_per_epoch), world_size=4)
    with pytest.raises(LedgerValidationError, match="world_size"):
        ledger.plan(ledger.initial_cursor(), world_size=0)
    with pytest.raises(LedgerValidationError, match="world_size"):
        ledger.plan(ledger.initial_cursor(), world_size=LOGICAL_SLOT_COUNT + 1)

    with pytest.raises(LedgerValidationError, match=r"cursor\.epoch"):
        LedgerCursor(epoch=-1, batch=0)
    with pytest.raises(LedgerValidationError, match=r"cursor\.batch"):
        LedgerCursor(epoch=0, batch=-1)
    with pytest.raises(LedgerValidationError, match="LedgerCursor"):
        ledger.plan(cast(LedgerCursor, object()), world_size=4)


def test_cursor_refuses_uint64_epoch_rollover() -> None:
    ledger = make_ledger(GLOBAL_BATCH_SIZE)

    with pytest.raises(LedgerValidationError, match="beyond uint64"):
        ledger.next_cursor(LedgerCursor(epoch=(1 << 64) - 1, batch=0))


def test_batch_plan_rejects_non_disjoint_or_noncanonical_placement() -> None:
    ledger = make_ledger()
    plan = ledger.plan(ledger.initial_cursor(), world_size=4)

    placements = list(plan.placements)
    placements[0] = WorkerPlacement(rank=0, slot_indices=(0, 4))
    with pytest.raises(LedgerValidationError, match="disjoint slot union"):
        replace(plan, placements=tuple(placements))

    placements[3] = WorkerPlacement(rank=3, slot_indices=(3, 7, 8, 11))
    with pytest.raises(LedgerValidationError, match="slot % world_size"):
        replace(plan, placements=tuple(placements))

    with pytest.raises(LedgerValidationError, match="unique and increasing"):
        WorkerPlacement(rank=0, slot_indices=(0, 0, 4))


def test_batch_plan_rejects_each_structural_mismatch() -> None:
    ledger = make_ledger()
    plan = ledger.plan(ledger.initial_cursor(), world_size=4)

    with pytest.raises(LedgerConfigurationError, match="lowercase SHA-256"):
        replace(plan, config_sha256=cast(str, 1))
    with pytest.raises(LedgerValidationError, match="exactly 96"):
        replace(plan, sample_ids=plan.sample_ids[:-1])

    duplicate_ids = list(plan.sample_ids)
    duplicate_ids[-1] = duplicate_ids[0]
    with pytest.raises(LedgerValidationError, match="duplicate sample"):
        replace(plan, sample_ids=tuple(duplicate_ids))

    with pytest.raises(LedgerValidationError, match="slots 0 through 11"):
        replace(plan, slots=tuple(reversed(plan.slots)))

    changed_slot = LedgerSlot(index=0, sample_ids=tuple(reversed(plan.slots[0].sample_ids)))
    with pytest.raises(LedgerValidationError, match="slot-ordered sample union"):
        replace(plan, slots=(changed_slot, *plan.slots[1:]))

    with pytest.raises(LedgerValidationError, match="one placement"):
        replace(plan, placements=plan.placements[:-1])
    with pytest.raises(LedgerValidationError, match="exact rank order"):
        replace(plan, placements=(plan.placements[1], plan.placements[0], *plan.placements[2:]))

    with pytest.raises(LedgerValidationError, match="exactly 8"):
        LedgerSlot(index=0, sample_ids=tuple(range(7)))
    with pytest.raises(LedgerValidationError, match="duplicate sample"):
        LedgerSlot(index=0, sample_ids=(0, 1, 2, 3, 4, 5, 6, 6))


def test_plan_from_another_sample_universe_is_rejected() -> None:
    source = make_ledger()
    other = make_ledger(sample_offset=1)
    plan: BatchPlan = source.plan(source.initial_cursor(), world_size=3)

    with pytest.raises(LedgerValidationError, match="another ledger"):
        other.validate_plan(plan)


def test_plan_validation_checks_every_binding_cursor_and_sample() -> None:
    ledger = make_ledger()
    plan = ledger.plan(ledger.initial_cursor(), world_size=4)

    with pytest.raises(LedgerValidationError, match="configuration digest"):
        ledger.validate_plan(replace(plan, config_sha256="3" * 64))
    with pytest.raises(LedgerValidationError, match="dataset digest"):
        ledger.validate_plan(replace(plan, dataset_sha256="4" * 64))
    with pytest.raises(LedgerValidationError, match="next cursor"):
        ledger.validate_plan(replace(plan, next_cursor=LedgerCursor(epoch=0, batch=2)))

    second = ledger.plan(LedgerCursor(epoch=0, batch=1), world_size=4)
    wrong_samples = replace(second, cursor=plan.cursor, next_cursor=plan.next_cursor)
    with pytest.raises(LedgerValidationError, match="sample IDs"):
        ledger.validate_plan(wrong_samples)


class _FakeDigest:
    def __init__(self, value: int) -> None:
        self._value = value

    def digest(self) -> bytes:
        return self._value.to_bytes(32, "big")


def test_rejection_sampler_retries_without_modulo_bias(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ledger = make_ledger()
    candidates = iter(((1 << 256) - 1, 0))

    def fake_sha256(_: bytes) -> _FakeDigest:
        return _FakeDigest(next(candidates))

    monkeypatch.setattr(ledger_module, "sha256", fake_sha256)
    selected, next_counter = ledger._draw_below(3, epoch=0, counter=0)

    assert selected == 0
    assert next_counter == 2


def test_rejection_sampler_rejects_invalid_bound_and_counter() -> None:
    ledger = make_ledger()

    with pytest.raises(AssertionError, match="bound"):
        ledger._draw_below(0, epoch=0, counter=0)
    with pytest.raises(LedgerValidationError, match="counter exhausted"):
        ledger._draw_below(1, epoch=0, counter=1 << 128)
