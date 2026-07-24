"""Topology-independent deterministic data planning for ShardLift.

The ledger deliberately owns its permutation algorithm instead of delegating to
``random`` or a tensor runtime.  A cursor always identifies the *next* global
batch.  Planning is pure: callers advance a cursor only after a successful step
commit.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from hashlib import sha256
from typing import Final

from .canonical import (
    CanonicalJSONError,
    JSONValue,
    canonical_sha256,
    decode_canonical_json,
    encode_canonical_json,
)

GLOBAL_BATCH_SIZE: Final = 96
LOGICAL_SLOT_COUNT: Final = 12
SLOT_SIZE: Final = 8
PERMUTATION_ALGORITHM: Final = "sha256-counter-fisher-yates-v1"

_LEDGER_SCHEMA: Final = "shardlift.data-ledger.v1"
_CURSOR_SCHEMA: Final = "shardlift.data-ledger.cursor.v1"
_STEP_CURSOR_SCHEMA: Final = "shardlift.step-cursor.v1"
_PERMUTATION_DOMAIN: Final = b"shardlift.data-ledger.permutation.v1\x00"
_LOWER_HEX: Final = frozenset("0123456789abcdef")
_MAX_UINT64: Final = (1 << 64) - 1
_MAX_UINT128: Final = (1 << 128) - 1
_MAX_CURSOR_BYTES: Final = 4_096


class LedgerError(ValueError):
    """Base class for an invalid ledger definition, plan, or cursor."""


class LedgerConfigurationError(LedgerError):
    """Raised when immutable ledger inputs violate the v0.1 contract."""


class LedgerValidationError(LedgerError):
    """Raised when a cursor or batch plan is invalid for a ledger."""


class LedgerSerializationError(LedgerError):
    """Raised when a serialized cursor is malformed or bound elsewhere."""


def _plain_int(
    value: object,
    *,
    name: str,
    minimum: int = 0,
    maximum: int = _MAX_UINT64,
    error_type: type[LedgerError] = LedgerValidationError,
) -> int:
    if type(value) is not int:
        raise error_type(f"{name} must be an integer")
    if value < minimum or value > maximum:
        raise error_type(f"{name} must be in [{minimum}, {maximum}]")
    return value


def _digest(value: object, *, name: str) -> str:
    if not isinstance(value, str):
        raise LedgerConfigurationError(f"{name} must be a lowercase SHA-256 hex digest")
    if len(value) != 64 or any(character not in _LOWER_HEX for character in value):
        raise LedgerConfigurationError(f"{name} must be a lowercase SHA-256 hex digest")
    return value


def _mapping(value: object, *, name: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise LedgerSerializationError(f"{name} must be an object")

    result: dict[str, object] = {}
    for key, item in value.items():
        if not isinstance(key, str):
            raise LedgerSerializationError(f"{name} keys must be strings")
        result[key] = item
    return result


def step_cursor_sha256(*, epoch: int, batch: int) -> str:
    """Bind one exact next-work cursor to its topology-independent digest."""
    validated_epoch = _plain_int(epoch, name="cursor.epoch")
    validated_batch = _plain_int(batch, name="cursor.batch")
    return canonical_sha256(
        {
            "batch": validated_batch,
            "epoch": validated_epoch,
            "schema": _STEP_CURSOR_SCHEMA,
        }
    )


@dataclass(frozen=True, slots=True)
class LedgerCursor:
    """The epoch and batch that must be processed next."""

    epoch: int
    batch: int

    def __post_init__(self) -> None:
        _plain_int(self.epoch, name="cursor.epoch")
        _plain_int(self.batch, name="cursor.batch")


@dataclass(frozen=True, slots=True)
class LedgerSlot:
    """One topology-independent, ordered eight-sample gradient slot."""

    index: int
    sample_ids: tuple[int, ...]

    def __post_init__(self) -> None:
        _plain_int(
            self.index,
            name="slot.index",
            maximum=LOGICAL_SLOT_COUNT - 1,
        )
        if len(self.sample_ids) != SLOT_SIZE:
            raise LedgerValidationError(
                f"slot {self.index} must contain exactly {SLOT_SIZE} samples"
            )
        for offset, sample_id in enumerate(self.sample_ids):
            _plain_int(sample_id, name=f"slot[{self.index}].sample_ids[{offset}]")
        if len(set(self.sample_ids)) != len(self.sample_ids):
            raise LedgerValidationError(f"slot {self.index} contains duplicate sample IDs")


@dataclass(frozen=True, slots=True)
class WorkerPlacement:
    """The ordered logical slots assigned to one worker rank."""

    rank: int
    slot_indices: tuple[int, ...]

    def __post_init__(self) -> None:
        _plain_int(self.rank, name="placement.rank")
        previous = -1
        for offset, slot_index in enumerate(self.slot_indices):
            _plain_int(
                slot_index,
                name=f"placement[{self.rank}].slot_indices[{offset}]",
                maximum=LOGICAL_SLOT_COUNT - 1,
            )
            if slot_index <= previous:
                raise LedgerValidationError("worker slot indices must be unique and increasing")
            previous = slot_index


@dataclass(frozen=True, slots=True)
class BatchPlan:
    """A canonical batch plus topology-specific placement of canonical slots."""

    ledger_sha256: str
    config_sha256: str
    dataset_sha256: str
    cursor: LedgerCursor
    next_cursor: LedgerCursor
    world_size: int
    sample_ids: tuple[int, ...]
    slots: tuple[LedgerSlot, ...]
    placements: tuple[WorkerPlacement, ...]

    def __post_init__(self) -> None:
        _digest(self.ledger_sha256, name="ledger_sha256")
        _digest(self.config_sha256, name="config_sha256")
        _digest(self.dataset_sha256, name="dataset_sha256")
        _plain_int(
            self.world_size,
            name="world_size",
            minimum=1,
            maximum=LOGICAL_SLOT_COUNT,
        )
        if len(self.sample_ids) != GLOBAL_BATCH_SIZE:
            raise LedgerValidationError(
                f"global batch must contain exactly {GLOBAL_BATCH_SIZE} samples"
            )
        if len(set(self.sample_ids)) != len(self.sample_ids):
            raise LedgerValidationError("global batch contains duplicate sample IDs")
        for offset, sample_id in enumerate(self.sample_ids):
            _plain_int(sample_id, name=f"batch.sample_ids[{offset}]")

        expected_slot_indices = tuple(range(LOGICAL_SLOT_COUNT))
        if tuple(slot.index for slot in self.slots) != expected_slot_indices:
            raise LedgerValidationError("batch must contain slots 0 through 11 in order")
        flattened = tuple(sample_id for slot in self.slots for sample_id in slot.sample_ids)
        if flattened != self.sample_ids:
            raise LedgerValidationError("slot-ordered sample union does not equal the global batch")

        if len(self.placements) != self.world_size:
            raise LedgerValidationError("batch must contain one placement for every worker")
        if tuple(placement.rank for placement in self.placements) != tuple(range(self.world_size)):
            raise LedgerValidationError("worker placements must be in exact rank order")

        assigned = [
            slot_index for placement in self.placements for slot_index in placement.slot_indices
        ]
        if sorted(assigned) != list(expected_slot_indices):
            raise LedgerValidationError("worker placements are not an exact disjoint slot union")

        for placement in self.placements:
            expected = tuple(
                slot_index
                for slot_index in expected_slot_indices
                if slot_index % self.world_size == placement.rank
            )
            if placement.slot_indices != expected:
                raise LedgerValidationError(
                    f"worker {placement.rank} placement does not follow slot % world_size"
                )


class DataLedger:
    """Deterministically maps an immutable sample universe to global batches."""

    __slots__ = (
        "_cached_permutation",
        "_config_sha256",
        "_dataset_sha256",
        "_ledger_sha256",
        "_run_seed",
        "_sample_ids",
        "_sample_ids_sha256",
    )

    def __init__(
        self,
        sample_ids: Sequence[int],
        *,
        run_seed: int,
        dataset_sha256: str,
        config_sha256: str,
    ) -> None:
        ids = tuple(sample_ids)
        if not ids:
            raise LedgerConfigurationError("the ledger requires at least one complete batch")
        if len(ids) % GLOBAL_BATCH_SIZE != 0:
            raise LedgerConfigurationError(
                f"sample count must be divisible by {GLOBAL_BATCH_SIZE}; partial batches are forbidden"
            )
        for offset, sample_id in enumerate(ids):
            _plain_int(
                sample_id,
                name=f"sample_ids[{offset}]",
                error_type=LedgerConfigurationError,
            )
        if len(set(ids)) != len(ids):
            raise LedgerConfigurationError("sample IDs must be unique")

        self._sample_ids = ids
        self._run_seed = _plain_int(
            run_seed,
            name="run_seed",
            error_type=LedgerConfigurationError,
        )
        self._dataset_sha256 = _digest(dataset_sha256, name="dataset_sha256")
        self._config_sha256 = _digest(config_sha256, name="config_sha256")
        self._sample_ids_sha256 = canonical_sha256(
            {
                "schema": "shardlift.data-ledger.sample-ids.v1",
                "sample_ids": list(ids),
            }
        )
        self._ledger_sha256 = canonical_sha256(self._identity_record())
        self._cached_permutation: tuple[int, tuple[int, ...]] | None = None

    @property
    def sample_count(self) -> int:
        return len(self._sample_ids)

    @property
    def batches_per_epoch(self) -> int:
        return self.sample_count // GLOBAL_BATCH_SIZE

    @property
    def run_seed(self) -> int:
        return self._run_seed

    @property
    def dataset_sha256(self) -> str:
        return self._dataset_sha256

    @property
    def config_sha256(self) -> str:
        return self._config_sha256

    @property
    def sample_ids_sha256(self) -> str:
        return self._sample_ids_sha256

    @property
    def ledger_sha256(self) -> str:
        return self._ledger_sha256

    @staticmethod
    def initial_cursor() -> LedgerCursor:
        return LedgerCursor(epoch=0, batch=0)

    def epoch_sample_ids(self, epoch: int) -> tuple[int, ...]:
        """Return the owned SHA-256 Fisher-Yates permutation for ``epoch``."""

        validated_epoch = _plain_int(epoch, name="epoch")
        cached = self._cached_permutation
        if cached is not None and cached[0] == validated_epoch:
            return cached[1]

        positions = list(range(self.sample_count))
        counter = 0
        for upper in range(len(positions) - 1, 0, -1):
            selected, counter = self._draw_below(
                upper + 1,
                epoch=validated_epoch,
                counter=counter,
            )
            positions[upper], positions[selected] = positions[selected], positions[upper]

        sample_order = tuple(self._sample_ids[position] for position in positions)
        # Publish the epoch and its order as one CPython reference assignment.
        # A lock would make this otherwise immutable object unsafe across fork
        # and would break its existing copy/pickle behaviour.
        self._cached_permutation = (validated_epoch, sample_order)
        return sample_order

    def plan(self, cursor: LedgerCursor, *, world_size: int) -> BatchPlan:
        """Plan the cursor's full batch without advancing any committed state."""

        self._validate_cursor(cursor)
        validated_world_size = _plain_int(
            world_size,
            name="world_size",
            minimum=1,
            maximum=LOGICAL_SLOT_COUNT,
        )
        order = self.epoch_sample_ids(cursor.epoch)
        start = cursor.batch * GLOBAL_BATCH_SIZE
        batch_ids = order[start : start + GLOBAL_BATCH_SIZE]

        slots = tuple(
            LedgerSlot(
                index=slot_index,
                sample_ids=batch_ids[slot_index * SLOT_SIZE : (slot_index + 1) * SLOT_SIZE],
            )
            for slot_index in range(LOGICAL_SLOT_COUNT)
        )
        placements = tuple(
            WorkerPlacement(
                rank=rank,
                slot_indices=tuple(
                    slot_index
                    for slot_index in range(LOGICAL_SLOT_COUNT)
                    if slot_index % validated_world_size == rank
                ),
            )
            for rank in range(validated_world_size)
        )
        plan = BatchPlan(
            ledger_sha256=self.ledger_sha256,
            config_sha256=self.config_sha256,
            dataset_sha256=self.dataset_sha256,
            cursor=cursor,
            next_cursor=self.next_cursor(cursor),
            world_size=validated_world_size,
            sample_ids=batch_ids,
            slots=slots,
            placements=placements,
        )
        self.validate_plan(plan)
        return plan

    def next_cursor(self, cursor: LedgerCursor) -> LedgerCursor:
        """Return the cursor to persist only after ``cursor`` commits."""

        self._validate_cursor(cursor)
        if cursor.batch + 1 == self.batches_per_epoch:
            if cursor.epoch == _MAX_UINT64:
                raise LedgerValidationError("cursor epoch cannot advance beyond uint64")
            return LedgerCursor(epoch=cursor.epoch + 1, batch=0)
        return LedgerCursor(epoch=cursor.epoch, batch=cursor.batch + 1)

    def validate_plan(self, plan: BatchPlan) -> None:
        """Validate both structural invariants and this ledger's exact identity."""

        if plan.ledger_sha256 != self.ledger_sha256:
            raise LedgerValidationError("batch plan belongs to another ledger")
        if plan.config_sha256 != self.config_sha256:
            raise LedgerValidationError("batch plan configuration digest mismatch")
        if plan.dataset_sha256 != self.dataset_sha256:
            raise LedgerValidationError("batch plan dataset digest mismatch")
        self._validate_cursor(plan.cursor)
        if plan.next_cursor != self.next_cursor(plan.cursor):
            raise LedgerValidationError("batch plan next cursor is not canonical")

        order = self.epoch_sample_ids(plan.cursor.epoch)
        start = plan.cursor.batch * GLOBAL_BATCH_SIZE
        expected_ids = order[start : start + GLOBAL_BATCH_SIZE]
        if plan.sample_ids != expected_ids:
            raise LedgerValidationError("batch plan sample IDs do not match the ledger")

    def encode_cursor(self, cursor: LedgerCursor) -> bytes:
        """Serialize a next-batch cursor with complete immutable ledger binding."""

        self._validate_cursor(cursor)
        return encode_canonical_json(
            {
                "batch_size": GLOBAL_BATCH_SIZE,
                "config_sha256": self.config_sha256,
                "cursor": {"batch": cursor.batch, "epoch": cursor.epoch},
                "dataset_sha256": self.dataset_sha256,
                "drop_last": False,
                "ledger_sha256": self.ledger_sha256,
                "permutation_algorithm": PERMUTATION_ALGORITHM,
                "run_seed_hex": f"{self.run_seed:016x}",
                "sample_count": self.sample_count,
                "sample_ids_sha256": self.sample_ids_sha256,
                "schema": _CURSOR_SCHEMA,
                "slot_count": LOGICAL_SLOT_COUNT,
                "slot_size": SLOT_SIZE,
            }
        )

    def decode_cursor(self, encoded: bytes) -> LedgerCursor:
        """Decode a canonical cursor and fail closed on any binding mismatch."""

        if not isinstance(encoded, bytes):
            raise LedgerSerializationError("serialized cursor must be bytes")
        if not encoded or len(encoded) > _MAX_CURSOR_BYTES:
            raise LedgerSerializationError("serialized cursor exceeds its byte budget")
        try:
            decoded = decode_canonical_json(encoded)
        except CanonicalJSONError as error:
            raise LedgerSerializationError("serialized cursor is not canonical JSON") from error

        record = _mapping(decoded, name="cursor envelope")
        expected_keys = {
            "batch_size",
            "config_sha256",
            "cursor",
            "dataset_sha256",
            "drop_last",
            "ledger_sha256",
            "permutation_algorithm",
            "run_seed_hex",
            "sample_count",
            "sample_ids_sha256",
            "schema",
            "slot_count",
            "slot_size",
        }
        if set(record) != expected_keys:
            raise LedgerSerializationError("serialized cursor fields do not match the schema")

        expected_bindings: dict[str, object] = {
            "batch_size": GLOBAL_BATCH_SIZE,
            "config_sha256": self.config_sha256,
            "dataset_sha256": self.dataset_sha256,
            "drop_last": False,
            "ledger_sha256": self.ledger_sha256,
            "permutation_algorithm": PERMUTATION_ALGORITHM,
            "run_seed_hex": f"{self.run_seed:016x}",
            "sample_count": self.sample_count,
            "sample_ids_sha256": self.sample_ids_sha256,
            "schema": _CURSOR_SCHEMA,
            "slot_count": LOGICAL_SLOT_COUNT,
            "slot_size": SLOT_SIZE,
        }
        for key, expected in expected_bindings.items():
            if type(record[key]) is not type(expected) or record[key] != expected:
                raise LedgerSerializationError(f"serialized cursor {key} binding mismatch")

        cursor_record = _mapping(record["cursor"], name="cursor")
        if set(cursor_record) != {"batch", "epoch"}:
            raise LedgerSerializationError("serialized cursor fields are invalid")
        epoch = _plain_int(
            cursor_record["epoch"],
            name="cursor.epoch",
            error_type=LedgerSerializationError,
        )
        batch = _plain_int(
            cursor_record["batch"],
            name="cursor.batch",
            error_type=LedgerSerializationError,
        )
        cursor = LedgerCursor(epoch=epoch, batch=batch)
        self._validate_cursor(cursor, error_type=LedgerSerializationError)
        return cursor

    def _identity_record(self) -> JSONValue:
        return {
            "batch_size": GLOBAL_BATCH_SIZE,
            "config_sha256": self.config_sha256,
            "dataset_sha256": self.dataset_sha256,
            "drop_last": False,
            "permutation_algorithm": PERMUTATION_ALGORITHM,
            "run_seed_hex": f"{self.run_seed:016x}",
            "sample_count": self.sample_count,
            "sample_ids_sha256": self.sample_ids_sha256,
            "schema": _LEDGER_SCHEMA,
            "slot_count": LOGICAL_SLOT_COUNT,
            "slot_size": SLOT_SIZE,
        }

    def _validate_cursor(
        self,
        cursor: LedgerCursor,
        *,
        error_type: type[LedgerError] = LedgerValidationError,
    ) -> None:
        if not isinstance(cursor, LedgerCursor):
            raise error_type("cursor must be a LedgerCursor")
        if cursor.batch >= self.batches_per_epoch:
            raise error_type(
                f"cursor.batch must be less than {self.batches_per_epoch} for this ledger"
            )

    def _draw_below(self, bound: int, *, epoch: int, counter: int) -> tuple[int, int]:
        if bound < 1 or bound > self.sample_count:
            raise AssertionError("permutation bound is outside the sample universe")

        sample_space = 1 << 256
        acceptance_limit = sample_space - (sample_space % bound)
        while True:
            if counter > _MAX_UINT128:
                raise LedgerValidationError("permutation counter exhausted")
            material = b"".join(
                (
                    _PERMUTATION_DOMAIN,
                    self.run_seed.to_bytes(8, "big"),
                    epoch.to_bytes(8, "big"),
                    counter.to_bytes(16, "big"),
                )
            )
            candidate = int.from_bytes(sha256(material).digest(), "big")
            counter += 1
            if candidate < acceptance_limit:
                return candidate % bound, counter


__all__ = [
    "GLOBAL_BATCH_SIZE",
    "LOGICAL_SLOT_COUNT",
    "PERMUTATION_ALGORITHM",
    "SLOT_SIZE",
    "BatchPlan",
    "DataLedger",
    "LedgerConfigurationError",
    "LedgerCursor",
    "LedgerError",
    "LedgerSerializationError",
    "LedgerSlot",
    "LedgerValidationError",
    "WorkerPlacement",
    "step_cursor_sha256",
]
