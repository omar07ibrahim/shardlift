"""Closed raw-byte wire format for a coordinator's precommit state candidate."""

from __future__ import annotations

import hashlib
import hmac
import struct
from dataclasses import dataclass, field
from typing import Final, cast

from shardlift.adamw import AdamWHyperparameters
from shardlift.canonical import (
    CanonicalJSONError,
    JSONValue,
    decode_canonical_json,
    encode_canonical_json,
)
from shardlift.distributed_step import PreparedStepCandidate
from shardlift.ledger import DataLedger, LedgerCursor
from shardlift.messages import step_cursor_sha256
from shardlift.model_spec import ModelSpec
from shardlift.placement import DEFAULT_CHUNK_ELEMENTS
from shardlift.protocol import SessionFence
from shardlift.state_roots import (
    MAX_STEP,
    ChunkPayload,
    StateRootRegistry,
    TensorAdamWChunkState,
    logical_run_state_root,
    model_state_root_from_chunks,
    optimizer_state_root,
    training_state_root_from_payloads,
    validate_f32le_payload,
)

PREPARED_CANDIDATE_SCHEMA: Final = "shardlift.coordinator.prepared-candidate.v1"
PREPARED_CANDIDATE_HEADER_MAX_BYTES: Final = 8_192
PREPARED_CANDIDATE_HEADER_MAX_DEPTH: Final = 3
PREPARED_CANDIDATE_HEADER_MAX_ITEMS: Final = 64
PREPARED_CANDIDATE_PREFIX_BYTES: Final = 24
PREPARED_CANDIDATE_STATE_BYTES: Final = 1_221_240
MAX_PREPARED_CANDIDATE_BYTES: Final = (
    PREPARED_CANDIDATE_PREFIX_BYTES
    + PREPARED_CANDIDATE_HEADER_MAX_BYTES
    + PREPARED_CANDIDATE_STATE_BYTES
)

_MAGIC: Final = b"SLCAND01"
_VERSION: Final = 1
_PREFIX: Final = struct.Struct(">8sHHIQ")
_MAX_SIGNED_CREDENTIAL: Final = (1 << 31) - 1
_MAX_U64: Final = (1 << 64) - 1
_HEADER_FIELDS: Final = frozenset(
    (
        "schema",
        "coordinator_pid",
        "run_id",
        "session_id",
        "membership_epoch",
        "world_size",
        "config_sha256",
        "dataset_sha256",
        "model_schema_sha256",
        "prior_global_step",
        "prior_cursor",
        "prior_logical_root",
        "target_global_step",
        "next_cursor",
        "model_root",
        "optimizer_root",
        "training_root",
        "logical_root",
        "state_payload_bytes",
        "state_payload_sha256",
    )
)


class CoordinatorCandidateError(ValueError):
    """A prepared candidate or its wire representation is not authoritative."""


def _plain_integer(
    value: object,
    *,
    name: str,
    minimum: int = 0,
    maximum: int = _MAX_U64,
) -> int:
    if type(value) is not int or not minimum <= value <= maximum:
        raise CoordinatorCandidateError(f"{name} must be a plain integer in [{minimum}, {maximum}]")
    return value


def _digest(value: object, *, name: str, length: int = 64) -> str:
    if (
        type(value) is not str
        or len(value) != length
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise CoordinatorCandidateError(
            f"{name} must be exactly {length} lowercase hexadecimal characters"
        )
    return value


def _cursor(value: object, *, name: str) -> LedgerCursor:
    if type(value) is not dict:
        raise CoordinatorCandidateError(f"{name} must be an exact cursor object")
    document = cast(dict[object, object], value)
    if set(document) != {"epoch", "batch"}:
        raise CoordinatorCandidateError(f"{name} cursor schema is not closed")
    return LedgerCursor(
        epoch=_plain_integer(document["epoch"], name=f"{name}.epoch", maximum=MAX_STEP),
        batch=_plain_integer(document["batch"], name=f"{name}.batch", maximum=MAX_STEP),
    )


def _cursor_document(cursor: LedgerCursor) -> dict[str, JSONValue]:
    return {"batch": cursor.batch, "epoch": cursor.epoch}


@dataclass(frozen=True, slots=True)
class _LedgerSnapshot:
    sample_ids: tuple[int, ...]
    run_seed: int
    config_sha256: str
    dataset_sha256: str
    ledger_sha256: str
    sample_ids_sha256: str
    initial_envelope: bytes


def _ledger_snapshot(ledger: DataLedger) -> _LedgerSnapshot:
    if type(ledger) is not DataLedger:
        raise CoordinatorCandidateError("ledger must be an exact DataLedger")
    raw_sample_ids = getattr(ledger, "_sample_ids", None)
    if type(raw_sample_ids) is not tuple or not all(
        type(sample_id) is int for sample_id in raw_sample_ids
    ):
        raise CoordinatorCandidateError(
            "ledger semantic sample IDs must be an immutable integer tuple"
        )
    sample_ids = cast(tuple[int, ...], raw_sample_ids)
    try:
        rebuilt = DataLedger(
            sample_ids,
            run_seed=ledger.run_seed,
            config_sha256=ledger.config_sha256,
            dataset_sha256=ledger.dataset_sha256,
        )
        initial_cursor = DataLedger.initial_cursor()
        initial_envelope = ledger.encode_cursor(initial_cursor)
        rebuilt_envelope = rebuilt.encode_cursor(initial_cursor)
        declared_identity = (
            ledger.ledger_sha256,
            ledger.sample_ids_sha256,
            initial_envelope,
        )
        rebuilt_identity = (
            rebuilt.ledger_sha256,
            rebuilt.sample_ids_sha256,
            rebuilt_envelope,
        )
    except (AttributeError, TypeError, ValueError) as error:
        raise CoordinatorCandidateError("ledger identity is not usable") from error
    if declared_identity != rebuilt_identity:
        raise CoordinatorCandidateError(
            "ledger cached identity differs from its semantic source"
        )
    return _LedgerSnapshot(
        sample_ids=sample_ids,
        run_seed=rebuilt.run_seed,
        config_sha256=rebuilt.config_sha256,
        dataset_sha256=rebuilt.dataset_sha256,
        ledger_sha256=rebuilt.ledger_sha256,
        sample_ids_sha256=rebuilt.sample_ids_sha256,
        initial_envelope=rebuilt_envelope,
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class PreparedCandidateExpectations:
    """Trusted process, session, ledger, and prior-state identity for one candidate."""

    coordinator_pid: int
    run_id: str
    session_id: str
    membership_epoch: int
    world_size: int
    config_sha256: str
    dataset_sha256: str
    prior_global_step: int
    prior_cursor: LedgerCursor
    prior_logical_root: str
    ledger: DataLedger
    registry: StateRootRegistry
    hyperparameters: AdamWHyperparameters
    _ledger_identity: _LedgerSnapshot = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if type(self) is not PreparedCandidateExpectations:
            raise CoordinatorCandidateError("candidate expectations must use the exact v1 type")
        _plain_integer(
            self.coordinator_pid,
            name="coordinator_pid",
            minimum=1,
            maximum=_MAX_SIGNED_CREDENTIAL,
        )
        try:
            SessionFence(
                run_id=self.run_id,
                session_id=self.session_id,
                membership_epoch=self.membership_epoch,
                world_size=self.world_size,
            )
        except (TypeError, ValueError) as error:
            raise CoordinatorCandidateError("candidate session fence is invalid") from error
        ledger_identity = _ledger_snapshot(self.ledger)
        try:
            prior_ledger_identity = self._ledger_identity
        except AttributeError:
            object.__setattr__(self, "_ledger_identity", ledger_identity)
        else:
            if prior_ledger_identity != ledger_identity:
                raise CoordinatorCandidateError(
                    "ledger identity changed after candidate expectations were created"
                )
        if type(self.registry) is not StateRootRegistry:
            raise CoordinatorCandidateError("registry must be an exact StateRootRegistry")
        try:
            frozen_registry = StateRootRegistry(
                model_spec=ModelSpec(),
                chunk_elements=DEFAULT_CHUNK_ELEMENTS,
            )
            registry_is_frozen = (
                self.registry == frozen_registry
                and self.registry.model_schema_sha256
                == frozen_registry.model_schema_sha256
            )
        except (AttributeError, TypeError, ValueError) as error:
            raise CoordinatorCandidateError(
                "registry must be a valid frozen v0.1 model layout"
            ) from error
        if not registry_is_frozen:
            raise CoordinatorCandidateError("registry must use the frozen v0.1 model layout")
        if type(self.hyperparameters) is not AdamWHyperparameters:
            raise CoordinatorCandidateError("hyperparameters must be exact AdamWHyperparameters")
        try:
            AdamWHyperparameters.__post_init__(self.hyperparameters)
        except (AttributeError, TypeError, ValueError) as error:
            raise CoordinatorCandidateError(
                "hyperparameters must be a valid frozen v0.1 AdamW configuration"
            ) from error
        if self.hyperparameters != AdamWHyperparameters():
            raise CoordinatorCandidateError(
                "hyperparameters must use the frozen v0.1 AdamW configuration"
            )
        config_sha256 = _digest(self.config_sha256, name="config_sha256")
        dataset_sha256 = _digest(self.dataset_sha256, name="dataset_sha256")
        if (
            config_sha256 != self.ledger.config_sha256
            or dataset_sha256 != self.ledger.dataset_sha256
        ):
            raise CoordinatorCandidateError("candidate digests do not bind the data ledger")
        prior_step = _plain_integer(
            self.prior_global_step,
            name="prior_global_step",
            maximum=MAX_STEP - 1,
        )
        if type(self.prior_cursor) is not LedgerCursor:
            raise CoordinatorCandidateError("prior_cursor must be an exact LedgerCursor")
        try:
            self.ledger.plan(self.prior_cursor, world_size=self.world_size)
        except (TypeError, ValueError) as error:
            raise CoordinatorCandidateError("prior_cursor is invalid for the ledger") from error
        cursor_step = (
            self.prior_cursor.epoch * self.ledger.batches_per_epoch + self.prior_cursor.batch
        )
        if cursor_step != prior_step:
            raise CoordinatorCandidateError(
                "prior_global_step does not match the canonical ledger cursor"
            )
        _digest(self.prior_logical_root, name="prior_logical_root")


def _validate_context(value: object) -> PreparedCandidateExpectations:
    if type(value) is not PreparedCandidateExpectations:
        raise CoordinatorCandidateError("expectations must be exact PreparedCandidateExpectations")
    if type(getattr(value, "_ledger_identity", None)) is not _LedgerSnapshot:
        raise CoordinatorCandidateError("candidate expectations ledger snapshot is missing")
    value.__post_init__()
    return value


def _candidate_body(
    candidate: PreparedStepCandidate,
    expectations: PreparedCandidateExpectations,
) -> bytes:
    if type(candidate) is not PreparedStepCandidate:
        raise CoordinatorCandidateError("candidate must be an exact PreparedStepCandidate")
    target_step = expectations.prior_global_step + 1
    if candidate.global_step != target_step:
        raise CoordinatorCandidateError("candidate target step does not advance prior step")
    plan = expectations.ledger.plan(
        expectations.prior_cursor,
        world_size=expectations.world_size,
    )
    if type(candidate.next_cursor) is not LedgerCursor or candidate.next_cursor != plan.next_cursor:
        raise CoordinatorCandidateError("candidate next cursor differs from the ledger plan")
    if type(candidate.states) is not tuple or len(candidate.states) != len(
        expectations.registry.chunks
    ):
        raise CoordinatorCandidateError("candidate states do not cover the frozen registry")

    body_parts: list[bytes] = []
    model_chunks: list[ChunkPayload] = []
    for chunk, state in zip(
        expectations.registry.chunks,
        candidate.states,
        strict=True,
    ):
        if type(state) is not TensorAdamWChunkState:
            raise CoordinatorCandidateError(
                "candidate states must contain exact TensorAdamWChunkState values"
            )
        element_count = chunk.element_end - chunk.element_start
        if state.chunk_id != chunk.chunk_id or state.step != target_step:
            raise CoordinatorCandidateError(
                "candidate state order or step differs from the frozen registry"
            )
        try:
            validate_f32le_payload(
                state.parameter,
                element_count,
                name="candidate parameter",
            )
            validate_f32le_payload(
                state.first_moment,
                element_count,
                name="candidate first moment",
            )
            validate_f32le_payload(
                state.second_moment,
                element_count,
                name="candidate second moment",
                non_negative=True,
            )
        except ValueError as error:
            raise CoordinatorCandidateError("candidate contains invalid f32le state") from error
        body_parts.extend((state.parameter, state.first_moment, state.second_moment))
        model_chunks.append(ChunkPayload(state.chunk_id, state.parameter))

    chunks = tuple(model_chunks)
    try:
        model_root = model_state_root_from_chunks(chunks, expectations.registry)
        optimizer_root = optimizer_state_root(
            candidate.states,
            expectations.registry,
            expectations.hyperparameters,
        )
        training_root = training_state_root_from_payloads(
            chunks,
            candidate.states,
            expectations.registry,
            expectations.hyperparameters,
        )
        logical_root = logical_run_state_root(
            run_id=expectations.run_id,
            config_sha256=expectations.config_sha256,
            dataset_sha256=expectations.dataset_sha256,
            model_schema_sha256=expectations.registry.model_schema_sha256,
            global_step=target_step,
            next_cursor_sha256=step_cursor_sha256(
                epoch=plan.next_cursor.epoch,
                batch=plan.next_cursor.batch,
            ),
            model_root=model_root,
            optimizer_root=optimizer_root,
        )
    except ValueError as error:
        raise CoordinatorCandidateError("candidate roots cannot be recomputed") from error
    claimed = (
        candidate.model_root,
        candidate.optimizer_root,
        candidate.training_root,
        candidate.logical_root,
    )
    actual = (model_root, optimizer_root, training_root, logical_root)
    if not all(
        type(claim) is str and hmac.compare_digest(claim, root)
        for claim, root in zip(claimed, actual, strict=True)
    ):
        raise CoordinatorCandidateError("candidate roots do not match its raw state")

    body = b"".join(body_parts)
    if len(body) != PREPARED_CANDIDATE_STATE_BYTES:
        raise CoordinatorCandidateError(
            "candidate raw state length differs from the frozen v0.1 layout"
        )
    return body


def _header_document(
    candidate: PreparedStepCandidate,
    expectations: PreparedCandidateExpectations,
    body: bytes,
) -> dict[str, JSONValue]:
    return {
        "schema": PREPARED_CANDIDATE_SCHEMA,
        "coordinator_pid": expectations.coordinator_pid,
        "run_id": expectations.run_id,
        "session_id": expectations.session_id,
        "membership_epoch": expectations.membership_epoch,
        "world_size": expectations.world_size,
        "config_sha256": expectations.config_sha256,
        "dataset_sha256": expectations.dataset_sha256,
        "model_schema_sha256": expectations.registry.model_schema_sha256,
        "prior_global_step": expectations.prior_global_step,
        "prior_cursor": _cursor_document(expectations.prior_cursor),
        "prior_logical_root": expectations.prior_logical_root,
        "target_global_step": candidate.global_step,
        "next_cursor": _cursor_document(candidate.next_cursor),
        "model_root": candidate.model_root,
        "optimizer_root": candidate.optimizer_root,
        "training_root": candidate.training_root,
        "logical_root": candidate.logical_root,
        "state_payload_bytes": len(body),
        "state_payload_sha256": hashlib.sha256(body).hexdigest(),
    }


def encode_prepared_candidate(
    candidate: PreparedStepCandidate,
    expectations: PreparedCandidateExpectations,
) -> bytes:
    """Encode one independently validated p/m/v candidate without model duplication."""

    trusted = _validate_context(expectations)
    body = _candidate_body(candidate, trusted)
    try:
        header = encode_canonical_json(
            _header_document(candidate, trusted, body),
            max_bytes=PREPARED_CANDIDATE_HEADER_MAX_BYTES,
            max_depth=PREPARED_CANDIDATE_HEADER_MAX_DEPTH,
            max_items=PREPARED_CANDIDATE_HEADER_MAX_ITEMS,
        )
    except (CanonicalJSONError, TypeError, ValueError) as error:
        raise CoordinatorCandidateError("candidate header cannot be encoded") from error
    return _PREFIX.pack(_MAGIC, _VERSION, 0, len(header), len(body)) + header + body


def _decode_header(header: bytes) -> dict[str, JSONValue]:
    try:
        decoded = decode_canonical_json(
            header,
            max_bytes=PREPARED_CANDIDATE_HEADER_MAX_BYTES,
            max_depth=PREPARED_CANDIDATE_HEADER_MAX_DEPTH,
            max_items=PREPARED_CANDIDATE_HEADER_MAX_ITEMS,
        )
    except (CanonicalJSONError, TypeError, ValueError) as error:
        raise CoordinatorCandidateError("candidate header is not canonical JSON") from error
    if type(decoded) is not dict:
        raise CoordinatorCandidateError("candidate header must be an object")
    document = decoded
    if set(document) != _HEADER_FIELDS:
        raise CoordinatorCandidateError("candidate header schema is not closed")
    if document["schema"] != PREPARED_CANDIDATE_SCHEMA:
        raise CoordinatorCandidateError("candidate header schema is unsupported")
    return document


def decode_prepared_candidate(
    encoded: bytes,
    expectations: PreparedCandidateExpectations,
) -> PreparedStepCandidate:
    """Decode and independently rederive every state byte, cursor, and root claim."""

    trusted = _validate_context(expectations)
    if type(encoded) is not bytes:
        raise CoordinatorCandidateError("candidate wire value must be exact bytes")
    if len(encoded) < _PREFIX.size or len(encoded) > MAX_PREPARED_CANDIDATE_BYTES:
        raise CoordinatorCandidateError("candidate wire length is outside its exact bounds")
    try:
        magic, version, flags, header_length, body_length = _PREFIX.unpack_from(encoded)
    except struct.error as error:
        raise CoordinatorCandidateError("candidate prefix is truncated") from error
    if magic != _MAGIC or version != _VERSION or flags != 0:
        raise CoordinatorCandidateError("candidate prefix identity is unsupported")
    if not 0 < header_length <= PREPARED_CANDIDATE_HEADER_MAX_BYTES:
        raise CoordinatorCandidateError("candidate header length exceeds its bound")
    if body_length != PREPARED_CANDIDATE_STATE_BYTES:
        raise CoordinatorCandidateError("candidate body length is not the frozen v0.1 size")
    expected_total = _PREFIX.size + header_length + body_length
    if len(encoded) != expected_total:
        raise CoordinatorCandidateError("candidate is truncated or has trailing bytes")

    header_end = _PREFIX.size + header_length
    header_bytes = encoded[_PREFIX.size : header_end]
    body = encoded[header_end:]
    document = _decode_header(header_bytes)
    target_step = _plain_integer(
        document["target_global_step"],
        name="target_global_step",
        minimum=1,
        maximum=MAX_STEP,
    )
    next_cursor = _cursor(document["next_cursor"], name="next_cursor")
    roots = tuple(
        _digest(document[name], name=name)
        for name in ("model_root", "optimizer_root", "training_root", "logical_root")
    )

    states: list[TensorAdamWChunkState] = []
    offset = 0
    for chunk in trusted.registry.chunks:
        payload_bytes = (chunk.element_end - chunk.element_start) * 4
        parameter = body[offset : offset + payload_bytes]
        offset += payload_bytes
        first_moment = body[offset : offset + payload_bytes]
        offset += payload_bytes
        second_moment = body[offset : offset + payload_bytes]
        offset += payload_bytes
        states.append(
            TensorAdamWChunkState(
                chunk_id=chunk.chunk_id,
                parameter=parameter,
                first_moment=first_moment,
                second_moment=second_moment,
                step=target_step,
            )
        )
    if offset != len(body):
        raise CoordinatorCandidateError("candidate body was not consumed exactly")

    candidate = PreparedStepCandidate(
        global_step=target_step,
        next_cursor=next_cursor,
        states=tuple(states),
        model_root=roots[0],
        optimizer_root=roots[1],
        training_root=roots[2],
        logical_root=roots[3],
    )
    canonical = encode_prepared_candidate(candidate, trusted)
    if not hmac.compare_digest(canonical, encoded):
        raise CoordinatorCandidateError(
            "candidate header does not match trusted context or raw state"
        )
    return candidate


def prepared_candidate_sha256(encoded: bytes) -> str:
    """Return the lifecycle commit identity of one bounded candidate frame."""

    if type(encoded) is not bytes or not encoded or len(encoded) > MAX_PREPARED_CANDIDATE_BYTES:
        raise CoordinatorCandidateError("candidate digest input is outside its wire bounds")
    return hashlib.sha256(encoded).hexdigest()


__all__ = [
    "MAX_PREPARED_CANDIDATE_BYTES",
    "PREPARED_CANDIDATE_HEADER_MAX_BYTES",
    "PREPARED_CANDIDATE_PREFIX_BYTES",
    "PREPARED_CANDIDATE_SCHEMA",
    "PREPARED_CANDIDATE_STATE_BYTES",
    "CoordinatorCandidateError",
    "PreparedCandidateExpectations",
    "decode_prepared_candidate",
    "encode_prepared_candidate",
    "prepared_candidate_sha256",
]
