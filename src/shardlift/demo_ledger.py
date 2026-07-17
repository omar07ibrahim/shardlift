"""Topology-independent committed-ledger evidence for the killer demo.

The demo records only the logical work that became committed: the cursor of
each batch and its exact ordered sample IDs.  Worker count, rank placement,
process identity, and replay attempts are deliberately outside the digest.

Receipts and traces are factory-owned runtime DTOs, not signatures or durable
authority.  Trusted verification always requires the caller's exact
``DataLedger`` and the exact committed ``BatchPlan`` sequence.  Verification
also reconstructs a clean ledger from its immutable inputs, so mutable caches
and stale declared digests cannot redefine the trusted sample sequence.
"""

from __future__ import annotations

import hmac
from dataclasses import dataclass, field
from typing import Final

from shardlift.canonical import JSONValue, encode_canonical_json, sha256_hex
from shardlift.ledger import (
    GLOBAL_BATCH_SIZE,
    BatchPlan,
    DataLedger,
    LedgerCursor,
    LedgerError,
    LedgerSlot,
    WorkerPlacement,
)

COMMITTED_LEDGER_TRACE_SCHEMA: Final = "shardlift.killer-demo.committed-ledger-trace.v1"
DEMO_MAX_COMMITTED_BATCHES: Final = 3

_TRACE_MAX_BYTES: Final = 16 * 1_024
_TRACE_MAX_DEPTH: Final = 4
_TRACE_MAX_ITEMS: Final = 512
_MAX_UINT64: Final = (1 << 64) - 1
_LOWER_HEX: Final = frozenset("0123456789abcdef")
_RECEIPT_SEAL: Final = object()
_TRACE_SEAL: Final = object()


class DemoLedgerError(ValueError):
    """Committed demo plans or trace evidence violate the frozen contract."""


@dataclass(frozen=True, slots=True, init=False)
class CommittedBatchReceipt:
    """One topology-free committed batch identity derived from a trusted plan."""

    cursor_epoch: int
    cursor_batch: int
    sample_ids: tuple[int, ...]
    _seal: object = field(repr=False, compare=False)

    def __init__(self, *args: object, **kwargs: object) -> None:
        del args, kwargs
        raise TypeError("CommittedBatchReceipt values require a validated BatchPlan")


@dataclass(frozen=True, slots=True, init=False)
class CommittedLedgerTrace:
    """A bounded committed receipt sequence and its canonical logical digest."""

    receipts: tuple[CommittedBatchReceipt, ...]
    final_cursor: LedgerCursor
    sha256: str
    _canonical_bytes: bytes = field(repr=False, compare=False)
    _seal: object = field(repr=False, compare=False)

    def __init__(self, *args: object, **kwargs: object) -> None:
        del args, kwargs
        raise TypeError("CommittedLedgerTrace values require trusted plans and a DataLedger")

    @property
    def committed_batches(self) -> int:
        """Return the exact number of committed logical batches in the trace."""

        return len(self.receipts)


@dataclass(frozen=True, slots=True)
class _LedgerIdentity:
    ledger_sha256: str
    config_sha256: str
    dataset_sha256: str
    sample_ids_sha256: str
    run_seed: int
    sample_count: int
    batches_per_epoch: int
    initial_cursor_bytes: bytes
    sample_ids: tuple[int, ...] = field(repr=False)


@dataclass(frozen=True, slots=True)
class _TrustedLedgerSnapshot:
    identity: _LedgerIdentity
    verifier: DataLedger = field(repr=False, compare=False)


def _plain_integer(value: object, *, name: str) -> int:
    if type(value) is not int or not 0 <= value <= _MAX_UINT64:
        raise DemoLedgerError(f"{name} must be a plain uint64 integer")
    return value


def _digest(value: object, *, name: str) -> str:
    if type(value) is not str or len(value) != 64 or not set(value) <= _LOWER_HEX:
        raise DemoLedgerError(f"{name} must be a lowercase SHA-256 digest")
    return value


def _exact_ledger(value: object) -> DataLedger:
    if type(value) is not DataLedger:
        raise DemoLedgerError("ledger must be an exact DataLedger")
    return value


def _trusted_ledger_snapshot(ledger: DataLedger) -> _TrustedLedgerSnapshot:
    try:
        initial_cursor = DataLedger.initial_cursor()
        raw_sample_ids = ledger._sample_ids
        if type(raw_sample_ids) is not tuple:
            raise DemoLedgerError("ledger sample IDs must be an exact immutable tuple")
        sample_ids = tuple(
            _plain_integer(sample_id, name=f"ledger.sample_ids[{index}]")
            for index, sample_id in enumerate(raw_sample_ids)
        )
        if len(set(sample_ids)) != len(sample_ids):
            raise DemoLedgerError("ledger sample IDs must be unique")
        identity = _LedgerIdentity(
            ledger_sha256=_digest(ledger.ledger_sha256, name="ledger.ledger_sha256"),
            config_sha256=_digest(ledger.config_sha256, name="ledger.config_sha256"),
            dataset_sha256=_digest(ledger.dataset_sha256, name="ledger.dataset_sha256"),
            sample_ids_sha256=_digest(
                ledger.sample_ids_sha256,
                name="ledger.sample_ids_sha256",
            ),
            run_seed=_plain_integer(ledger.run_seed, name="ledger.run_seed"),
            sample_count=_plain_integer(ledger.sample_count, name="ledger.sample_count"),
            batches_per_epoch=_plain_integer(
                ledger.batches_per_epoch,
                name="ledger.batches_per_epoch",
            ),
            initial_cursor_bytes=ledger.encode_cursor(initial_cursor),
            sample_ids=sample_ids,
        )
    except DemoLedgerError:
        raise
    except (AttributeError, LedgerError, TypeError, ValueError) as error:
        raise DemoLedgerError("ledger identity could not be snapshotted") from error
    if identity.sample_count < GLOBAL_BATCH_SIZE or identity.batches_per_epoch < 1:
        raise DemoLedgerError("ledger identity does not contain one complete batch")
    if type(identity.initial_cursor_bytes) is not bytes or not identity.initial_cursor_bytes:
        raise DemoLedgerError("ledger initial cursor encoding is invalid")
    try:
        verifier = DataLedger(
            identity.sample_ids,
            run_seed=identity.run_seed,
            dataset_sha256=identity.dataset_sha256,
            config_sha256=identity.config_sha256,
        )
        verifier_cursor_bytes = verifier.encode_cursor(DataLedger.initial_cursor())
    except (AttributeError, LedgerError, TypeError, ValueError) as error:
        raise DemoLedgerError("ledger immutable inputs cannot reconstruct its identity") from error
    reconstructed = (
        verifier.ledger_sha256,
        verifier.config_sha256,
        verifier.dataset_sha256,
        verifier.sample_ids_sha256,
        verifier.run_seed,
        verifier.sample_count,
        verifier.batches_per_epoch,
        verifier_cursor_bytes,
    )
    declared = (
        identity.ledger_sha256,
        identity.config_sha256,
        identity.dataset_sha256,
        identity.sample_ids_sha256,
        identity.run_seed,
        identity.sample_count,
        identity.batches_per_epoch,
        identity.initial_cursor_bytes,
    )
    if reconstructed != declared:
        raise DemoLedgerError("ledger declared identity does not match its immutable inputs")
    return _TrustedLedgerSnapshot(identity=identity, verifier=verifier)


def _validate_cursor(value: object, *, name: str) -> LedgerCursor:
    if type(value) is not LedgerCursor:
        raise DemoLedgerError(f"{name} must be an exact LedgerCursor")
    cursor = value
    try:
        cursor.__post_init__()
    except (AttributeError, TypeError, ValueError) as error:
        raise DemoLedgerError(f"{name} is invalid") from error
    return cursor


def _validate_plan(
    ledger: DataLedger,
    plan: object,
    *,
    trusted_snapshot: _TrustedLedgerSnapshot,
    name: str,
) -> BatchPlan:
    if type(plan) is not BatchPlan:
        raise DemoLedgerError(f"{name} must be an exact BatchPlan")
    selected = plan
    try:
        _digest(selected.ledger_sha256, name=f"{name}.ledger_sha256")
        _digest(selected.config_sha256, name=f"{name}.config_sha256")
        _digest(selected.dataset_sha256, name=f"{name}.dataset_sha256")
        _validate_cursor(selected.cursor, name=f"{name}.cursor")
        _validate_cursor(selected.next_cursor, name=f"{name}.next_cursor")
        _plain_integer(selected.world_size, name=f"{name}.world_size")
        if type(selected.sample_ids) is not tuple:
            raise DemoLedgerError(f"{name}.sample_ids must be an exact tuple")
        for index, sample_id in enumerate(selected.sample_ids):
            _plain_integer(sample_id, name=f"{name}.sample_ids[{index}]")
        if type(selected.slots) is not tuple:
            raise DemoLedgerError(f"{name}.slots must be an exact tuple")
        for index, slot in enumerate(selected.slots):
            if type(slot) is not LedgerSlot:
                raise DemoLedgerError(f"{name}.slots[{index}] must be an exact LedgerSlot")
            if type(slot.sample_ids) is not tuple:
                raise DemoLedgerError(f"{name}.slots[{index}].sample_ids must be an exact tuple")
            slot.__post_init__()
        if type(selected.placements) is not tuple:
            raise DemoLedgerError(f"{name}.placements must be an exact tuple")
        for index, placement in enumerate(selected.placements):
            if type(placement) is not WorkerPlacement:
                raise DemoLedgerError(
                    f"{name}.placements[{index}] must be an exact WorkerPlacement"
                )
            if type(placement.slot_indices) is not tuple:
                raise DemoLedgerError(
                    f"{name}.placements[{index}].slot_indices must be an exact tuple"
                )
            placement.__post_init__()
        selected.__post_init__()
        observed_identity = (
            selected.ledger_sha256,
            selected.config_sha256,
            selected.dataset_sha256,
        )
        expected_identity = (
            trusted_snapshot.identity.ledger_sha256,
            trusted_snapshot.identity.config_sha256,
            trusted_snapshot.identity.dataset_sha256,
        )
        if observed_identity != expected_identity:
            raise DemoLedgerError(f"{name} belongs to another trusted ledger")
        ledger.validate_plan(selected)
        trusted_snapshot.verifier.validate_plan(selected)
    except DemoLedgerError:
        raise
    except (AttributeError, LedgerError, TypeError, ValueError) as error:
        raise DemoLedgerError(f"{name} failed trusted ledger validation") from error
    return selected


def _new_receipt(plan: BatchPlan) -> CommittedBatchReceipt:
    result = object.__new__(CommittedBatchReceipt)
    object.__setattr__(result, "cursor_epoch", plan.cursor.epoch)
    object.__setattr__(result, "cursor_batch", plan.cursor.batch)
    object.__setattr__(result, "sample_ids", tuple(plan.sample_ids))
    object.__setattr__(result, "_seal", _RECEIPT_SEAL)
    _validate_receipt(result)
    return result


def _validate_receipt(value: object) -> CommittedBatchReceipt:
    if type(value) is not CommittedBatchReceipt or getattr(value, "_seal", None) is not (
        _RECEIPT_SEAL
    ):
        raise DemoLedgerError("receipt is not factory-owned CommittedBatchReceipt evidence")
    receipt = value
    _plain_integer(receipt.cursor_epoch, name="receipt.cursor_epoch")
    _plain_integer(receipt.cursor_batch, name="receipt.cursor_batch")
    sample_ids = receipt.sample_ids
    if type(sample_ids) is not tuple or len(sample_ids) != GLOBAL_BATCH_SIZE:
        raise DemoLedgerError(
            f"receipt.sample_ids must contain exactly {GLOBAL_BATCH_SIZE} ordered IDs"
        )
    for index, sample_id in enumerate(sample_ids):
        _plain_integer(sample_id, name=f"receipt.sample_ids[{index}]")
    if len(set(sample_ids)) != len(sample_ids):
        raise DemoLedgerError("receipt.sample_ids must be unique")
    return receipt


def _receipt_document(receipt: CommittedBatchReceipt) -> dict[str, JSONValue]:
    selected = _validate_receipt(receipt)
    return {
        "batch": selected.cursor_batch,
        "epoch": selected.cursor_epoch,
        "sample_ids": list(selected.sample_ids),
    }


def _trace_bytes(receipts: tuple[CommittedBatchReceipt, ...]) -> bytes:
    document: dict[str, JSONValue] = {
        "batches": [_receipt_document(receipt) for receipt in receipts],
        "schema": COMMITTED_LEDGER_TRACE_SCHEMA,
    }
    try:
        return encode_canonical_json(
            document,
            max_bytes=_TRACE_MAX_BYTES,
            max_depth=_TRACE_MAX_DEPTH,
            max_items=_TRACE_MAX_ITEMS,
        )
    except (TypeError, ValueError) as error:
        raise DemoLedgerError("committed ledger trace cannot be encoded canonically") from error


def _new_trace(
    receipts: tuple[CommittedBatchReceipt, ...],
    final_cursor: LedgerCursor,
) -> CommittedLedgerTrace:
    canonical_bytes = _trace_bytes(receipts)
    result = object.__new__(CommittedLedgerTrace)
    object.__setattr__(result, "receipts", receipts)
    object.__setattr__(result, "final_cursor", final_cursor)
    object.__setattr__(result, "sha256", sha256_hex(canonical_bytes))
    object.__setattr__(result, "_canonical_bytes", canonical_bytes)
    object.__setattr__(result, "_seal", _TRACE_SEAL)
    _validate_trace(result)
    return result


def _validate_trace(value: object) -> CommittedLedgerTrace:
    if type(value) is not CommittedLedgerTrace or getattr(value, "_seal", None) is not _TRACE_SEAL:
        raise DemoLedgerError("trace is not factory-owned CommittedLedgerTrace evidence")
    trace = value
    receipts = trace.receipts
    if type(receipts) is not tuple or not 1 <= len(receipts) <= DEMO_MAX_COMMITTED_BATCHES:
        raise DemoLedgerError(
            f"trace receipts must be an exact tuple of 1..{DEMO_MAX_COMMITTED_BATCHES} items"
        )
    for receipt in receipts:
        _validate_receipt(receipt)
    _validate_cursor(trace.final_cursor, name="trace.final_cursor")
    declared = _digest(trace.sha256, name="trace.sha256")
    canonical_bytes = _trace_bytes(receipts)
    if type(trace._canonical_bytes) is not bytes or trace._canonical_bytes != canonical_bytes:
        raise DemoLedgerError("trace canonical byte snapshot changed")
    actual = sha256_hex(canonical_bytes)
    if not hmac.compare_digest(declared, actual):
        raise DemoLedgerError("trace SHA-256 does not match its canonical logical sequence")
    return trace


def committed_batch_receipt_from_plan(
    ledger: DataLedger,
    plan: BatchPlan,
) -> CommittedBatchReceipt:
    """Revalidate one exact plan and return its topology-free logical receipt."""

    selected_ledger = _exact_ledger(ledger)
    snapshot_before = _trusted_ledger_snapshot(selected_ledger)
    selected_plan = _validate_plan(
        selected_ledger,
        plan,
        trusted_snapshot=snapshot_before,
        name="plan",
    )
    try:
        snapshot_after = _trusted_ledger_snapshot(selected_ledger)
    except DemoLedgerError as error:
        raise DemoLedgerError("ledger identity changed while the receipt was built") from error
    if snapshot_after != snapshot_before:
        raise DemoLedgerError("ledger identity changed while the receipt was built")
    return _new_receipt(selected_plan)


def build_committed_ledger_trace(
    ledger: DataLedger,
    plans: tuple[BatchPlan, ...],
    *,
    expected_final_cursor: LedgerCursor,
) -> CommittedLedgerTrace:
    """Build a verified contiguous trace from initial cursor to an expected cursor.

    Only cursor epoch, cursor batch, and ordered sample IDs enter the digest.
    The trusted ledger/configuration/dataset binding is revalidated but is not
    duplicated in that topology-independent digest.
    """

    selected_ledger = _exact_ledger(ledger)
    if type(plans) is not tuple or not 1 <= len(plans) <= DEMO_MAX_COMMITTED_BATCHES:
        raise DemoLedgerError(
            f"plans must be an exact nonempty tuple of at most {DEMO_MAX_COMMITTED_BATCHES} items"
        )
    selected_final_cursor = _validate_cursor(
        expected_final_cursor,
        name="expected_final_cursor",
    )
    snapshot_before = _trusted_ledger_snapshot(selected_ledger)
    cursor = DataLedger.initial_cursor()
    receipts: list[CommittedBatchReceipt] = []
    for index, raw_plan in enumerate(plans):
        plan = _validate_plan(
            selected_ledger,
            raw_plan,
            trusted_snapshot=snapshot_before,
            name=f"plans[{index}]",
        )
        if plan.cursor != cursor:
            raise DemoLedgerError(
                f"plans[{index}] does not continue the exact committed cursor chain"
            )
        receipts.append(_new_receipt(plan))
        cursor = plan.next_cursor
    if cursor != selected_final_cursor:
        raise DemoLedgerError("plan sequence does not reach expected_final_cursor")
    try:
        snapshot_after = _trusted_ledger_snapshot(selected_ledger)
    except DemoLedgerError as error:
        raise DemoLedgerError("ledger identity changed while the trace was built") from error
    if snapshot_after != snapshot_before:
        raise DemoLedgerError("ledger identity changed while the trace was built")
    return _new_trace(tuple(receipts), selected_final_cursor)


def verify_committed_ledger_trace(
    trace: CommittedLedgerTrace,
    ledger: DataLedger,
    plans: tuple[BatchPlan, ...],
    *,
    expected_final_cursor: LedgerCursor,
) -> CommittedLedgerTrace:
    """Recompute and bind one in-memory trace to trusted ledger plans.

    Factory ownership is only a misuse diagnostic.  Equality with this fresh
    recomputation is the operation that establishes the trusted binding.
    """

    supplied = _validate_trace(trace)
    recomputed = build_committed_ledger_trace(
        ledger,
        plans,
        expected_final_cursor=expected_final_cursor,
    )
    if (
        supplied.receipts != recomputed.receipts
        or supplied.final_cursor != recomputed.final_cursor
        or not hmac.compare_digest(supplied.sha256, recomputed.sha256)
        or supplied._canonical_bytes != recomputed._canonical_bytes
    ):
        raise DemoLedgerError("committed ledger trace differs from trusted plan recomputation")
    return recomputed


__all__ = [
    "COMMITTED_LEDGER_TRACE_SCHEMA",
    "DEMO_MAX_COMMITTED_BATCHES",
    "CommittedBatchReceipt",
    "CommittedLedgerTrace",
    "DemoLedgerError",
    "build_committed_ledger_trace",
    "committed_batch_receipt_from_plan",
    "verify_committed_ledger_trace",
]
