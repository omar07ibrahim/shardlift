"""Torch-free per-rank recovery assignments from one verified checkpoint head."""

from __future__ import annotations

import hmac
from dataclasses import dataclass, field
from typing import Final

from shardlift.checkpoint_authority import (
    CheckpointExpectations,
    VerifiedCheckpointHead,
    validate_recovery_inputs,
    validate_verified_checkpoint_head,
)
from shardlift.checkpoint_schema import (
    CHECKPOINT_MAX_WORLD_SIZE,
    MAX_SCHEMA_INTEGER,
    DataCursorRecord,
    ManifestRoots,
    commit_sha256,
    decode_manifest,
    encode_manifest,
    manifest_sha256,
)
from shardlift.ledger import LedgerCursor, step_cursor_sha256
from shardlift.placement import DEFAULT_CHUNK_ELEMENTS, OwnershipRange, balanced_ownership
from shardlift.state_roots import (
    ChunkPayload,
    StateRootRegistry,
    TensorAdamWChunkState,
    logical_run_state_root,
    model_state_root_from_chunks,
    optimizer_state_root,
    owner_state_root,
    training_state_root_from_payloads,
    training_state_root_from_roots,
)

_ASSIGNMENT_SEAL: Final = object()
_LOWER_HEX: Final = frozenset("0123456789abcdef")


class CheckpointRecoveryError(ValueError):
    """Raised when verified checkpoint state cannot form a worker assignment."""


def _plain_integer(
    value: object,
    *,
    name: str,
    minimum: int,
    maximum: int,
) -> int:
    if type(value) is not int or not minimum <= value <= maximum:
        raise CheckpointRecoveryError(f"{name} must be a plain integer in [{minimum}, {maximum}]")
    return value


def _digest(value: object, *, name: str) -> str:
    if type(value) is not str or len(value) != 64 or not set(value) <= _LOWER_HEX:
        raise CheckpointRecoveryError(f"{name} must be a lowercase SHA-256 digest")
    return value


@dataclass(frozen=True, slots=True, kw_only=True)
class WorkerRecoveryAnchor:
    """Coordinator-authenticated metadata held separately from streamed state bytes.

    The worker loop must construct this value only from the credential-fenced
    recovery control envelope, before receiving tensor frames. It is the trust
    anchor for global optimizer state that one owner rank cannot recompute.
    """

    source_generation: int
    source_commit_sha256: str
    source_manifest_sha256: str
    rank: int
    world_size: int
    global_step: int
    next_cursor_sha256: str
    model_root: str
    optimizer_root: str
    training_root: str
    logical_root: str
    owner_root: str

    def __post_init__(self) -> None:
        if type(self) is not WorkerRecoveryAnchor:
            raise CheckpointRecoveryError("recovery anchor must be exact WorkerRecoveryAnchor")
        _plain_integer(
            self.source_generation,
            name="source_generation",
            minimum=0,
            maximum=MAX_SCHEMA_INTEGER,
        )
        world_size = _plain_integer(
            self.world_size,
            name="world_size",
            minimum=1,
            maximum=CHECKPOINT_MAX_WORLD_SIZE,
        )
        _plain_integer(self.rank, name="rank", minimum=0, maximum=world_size - 1)
        _plain_integer(
            self.global_step,
            name="global_step",
            minimum=0,
            maximum=MAX_SCHEMA_INTEGER,
        )
        for name, value in (
            ("source_commit_sha256", self.source_commit_sha256),
            ("source_manifest_sha256", self.source_manifest_sha256),
            ("next_cursor_sha256", self.next_cursor_sha256),
            ("model_root", self.model_root),
            ("optimizer_root", self.optimizer_root),
            ("training_root", self.training_root),
            ("logical_root", self.logical_root),
            ("owner_root", self.owner_root),
        ):
            _digest(value, name=name)


@dataclass(frozen=True, slots=True, init=False)
class WorkerRecoveryAssignment:
    """Factory-owned replicated model plus one rank's exact optimizer slice."""

    source_generation: int
    source_commit_sha256: str
    source_manifest_sha256: str
    rank: int
    world_size: int
    ownership: OwnershipRange
    run_id: str
    config_sha256: str
    dataset_sha256: str
    ledger_sha256: str
    model_schema_sha256: str
    global_step: int
    next_cursor: LedgerCursor
    model_chunks: tuple[ChunkPayload, ...]
    owned_states: tuple[TensorAdamWChunkState, ...]
    model_root: str
    optimizer_root: str
    training_root: str
    logical_root: str
    owner_root: str
    _seal: object = field(repr=False, compare=False)

    def __init__(self, *args: object, **kwargs: object) -> None:
        raise TypeError("worker recovery assignments are factory-created")


def _new_assignment(
    *,
    source_generation: int,
    source_commit_sha256: str,
    source_manifest_sha256: str,
    rank: int,
    world_size: int,
    ownership: OwnershipRange,
    run_id: str,
    config_sha256: str,
    dataset_sha256: str,
    ledger_sha256: str,
    model_schema_sha256: str,
    global_step: int,
    next_cursor: LedgerCursor,
    model_chunks: tuple[ChunkPayload, ...],
    owned_states: tuple[TensorAdamWChunkState, ...],
    model_root: str,
    optimizer_root: str,
    training_root: str,
    logical_root: str,
    owner_root: str,
) -> WorkerRecoveryAssignment:
    result = object.__new__(WorkerRecoveryAssignment)
    for name, value in (
        ("source_generation", source_generation),
        ("source_commit_sha256", source_commit_sha256),
        ("source_manifest_sha256", source_manifest_sha256),
        ("rank", rank),
        ("world_size", world_size),
        ("ownership", ownership),
        ("run_id", run_id),
        ("config_sha256", config_sha256),
        ("dataset_sha256", dataset_sha256),
        ("ledger_sha256", ledger_sha256),
        ("model_schema_sha256", model_schema_sha256),
        ("global_step", global_step),
        ("next_cursor", next_cursor),
        ("model_chunks", model_chunks),
        ("owned_states", owned_states),
        ("model_root", model_root),
        ("optimizer_root", optimizer_root),
        ("training_root", training_root),
        ("logical_root", logical_root),
        ("owner_root", owner_root),
    ):
        object.__setattr__(result, name, value)
    object.__setattr__(result, "_seal", _ASSIGNMENT_SEAL)
    return result


def _snapshot_expectations(value: CheckpointExpectations) -> CheckpointExpectations:
    try:
        return validate_recovery_inputs(value).expectations
    except (AttributeError, TypeError, ValueError) as error:
        raise CheckpointRecoveryError(
            "checkpoint expectations could not be independently snapshotted"
        ) from error


def _copy_anchor(value: WorkerRecoveryAnchor) -> WorkerRecoveryAnchor:
    if type(value) is not WorkerRecoveryAnchor:
        raise CheckpointRecoveryError("recovery anchor must be exact WorkerRecoveryAnchor")
    try:
        value.__post_init__()
        return WorkerRecoveryAnchor(
            source_generation=value.source_generation,
            source_commit_sha256=value.source_commit_sha256,
            source_manifest_sha256=value.source_manifest_sha256,
            rank=value.rank,
            world_size=value.world_size,
            global_step=value.global_step,
            next_cursor_sha256=value.next_cursor_sha256,
            model_root=value.model_root,
            optimizer_root=value.optimizer_root,
            training_root=value.training_root,
            logical_root=value.logical_root,
            owner_root=value.owner_root,
        )
    except CheckpointRecoveryError:
        raise
    except (AttributeError, TypeError, ValueError) as error:
        raise CheckpointRecoveryError("recovery anchor could not be snapshotted") from error


def coordinator_recovery_anchor(
    assignment: WorkerRecoveryAssignment,
) -> WorkerRecoveryAnchor:
    """Build metadata for a coordinator to authenticate before tensor transport.

    This helper does not authenticate anything by itself.  It belongs on the
    credential-fenced coordinator side of the recovery protocol; a worker must
    never call it on a received assignment.
    """
    if type(assignment) is not WorkerRecoveryAssignment or getattr(
        assignment, "_seal", None
    ) is not (_ASSIGNMENT_SEAL):
        raise CheckpointRecoveryError("worker assignment is not factory-verified")
    try:
        return WorkerRecoveryAnchor(
            source_generation=assignment.source_generation,
            source_commit_sha256=assignment.source_commit_sha256,
            source_manifest_sha256=assignment.source_manifest_sha256,
            rank=assignment.rank,
            world_size=assignment.world_size,
            global_step=assignment.global_step,
            next_cursor_sha256=step_cursor_sha256(
                epoch=assignment.next_cursor.epoch,
                batch=assignment.next_cursor.batch,
            ),
            model_root=assignment.model_root,
            optimizer_root=assignment.optimizer_root,
            training_root=assignment.training_root,
            logical_root=assignment.logical_root,
            owner_root=assignment.owner_root,
        )
    except CheckpointRecoveryError:
        raise
    except (AttributeError, TypeError, ValueError) as error:
        raise CheckpointRecoveryError("worker assignment anchor could not be built") from error


def _copy_model_chunks(
    value: object,
    registry: StateRootRegistry,
) -> tuple[ChunkPayload, ...]:
    if type(value) is not tuple or len(value) != len(registry.chunks):
        raise CheckpointRecoveryError("model chunks do not cover the exact bounded registry")
    source = value
    try:
        result = tuple(
            ChunkPayload(chunk_id=chunk.chunk_id, payload=chunk.payload) for chunk in source
        )
    except (AttributeError, TypeError, ValueError) as error:
        raise CheckpointRecoveryError("model chunks could not be independently copied") from error
    if not all(type(chunk) is ChunkPayload for chunk in source):
        raise CheckpointRecoveryError("model chunks must contain exact ChunkPayload values")
    return result


def _copy_optimizer_states(
    value: object,
    *,
    expected_count: int,
) -> tuple[TensorAdamWChunkState, ...]:
    if type(value) is not tuple or len(value) != expected_count:
        raise CheckpointRecoveryError("optimizer states do not cover the expected chunk range")
    source = value
    try:
        result = tuple(
            TensorAdamWChunkState(
                chunk_id=state.chunk_id,
                parameter=state.parameter,
                first_moment=state.first_moment,
                second_moment=state.second_moment,
                step=state.step,
            )
            for state in source
        )
    except (AttributeError, TypeError, ValueError) as error:
        raise CheckpointRecoveryError(
            "optimizer states could not be independently copied"
        ) from error
    if not all(type(state) is TensorAdamWChunkState for state in source):
        raise CheckpointRecoveryError(
            "optimizer states must contain exact TensorAdamWChunkState values"
        )
    return result


def _validate_cursor(
    cursor: LedgerCursor,
    *,
    global_step: int,
    expectations: CheckpointExpectations,
) -> LedgerCursor:
    if type(cursor) is not LedgerCursor:
        raise CheckpointRecoveryError("next_cursor must be an exact LedgerCursor")
    try:
        copied = LedgerCursor(epoch=cursor.epoch, batch=cursor.batch)
        DataCursorRecord.from_ledger(expectations.ledger, copied)
        batches = expectations.ledger.batches_per_epoch
    except (AttributeError, TypeError, ValueError) as error:
        raise CheckpointRecoveryError(
            "next_cursor does not belong to the trusted ledger"
        ) from error
    if copied.epoch > MAX_SCHEMA_INTEGER // batches:
        raise CheckpointRecoveryError("next_cursor global step exceeds signed 63-bit arithmetic")
    if copied.epoch * batches + copied.batch != global_step:
        raise CheckpointRecoveryError("global_step does not equal the next-work cursor")
    return copied


def _validate_assignment(
    value: WorkerRecoveryAssignment,
    expectations: CheckpointExpectations,
    *,
    anchor: WorkerRecoveryAnchor,
    expected_rank: int,
    expected_world_size: int,
) -> WorkerRecoveryAssignment:
    if type(value) is not WorkerRecoveryAssignment or getattr(value, "_seal", None) is not (
        _ASSIGNMENT_SEAL
    ):
        raise CheckpointRecoveryError("worker assignment is not factory-verified")
    trusted = _copy_anchor(anchor)
    world_size = _plain_integer(
        expected_world_size,
        name="expected_world_size",
        minimum=1,
        maximum=CHECKPOINT_MAX_WORLD_SIZE,
    )
    rank = _plain_integer(
        expected_rank,
        name="expected_rank",
        minimum=0,
        maximum=world_size - 1,
    )
    if value.rank != rank or value.world_size != world_size:
        raise CheckpointRecoveryError("worker assignment rank or world_size was altered")
    source_generation = _plain_integer(
        value.source_generation,
        name="source_generation",
        minimum=0,
        maximum=MAX_SCHEMA_INTEGER,
    )
    source_commit = _digest(value.source_commit_sha256, name="source_commit_sha256")
    source_manifest = _digest(value.source_manifest_sha256, name="source_manifest_sha256")
    global_step = _plain_integer(
        value.global_step,
        name="global_step",
        minimum=0,
        maximum=MAX_SCHEMA_INTEGER,
    )
    try:
        cursor_sha256 = step_cursor_sha256(
            epoch=value.next_cursor.epoch,
            batch=value.next_cursor.batch,
        )
    except (AttributeError, TypeError, ValueError) as error:
        raise CheckpointRecoveryError("worker assignment cursor identity is invalid") from error
    assignment_anchor = (
        source_generation,
        source_commit,
        source_manifest,
        value.rank,
        value.world_size,
        global_step,
        cursor_sha256,
        value.model_root,
        value.optimizer_root,
        value.training_root,
        value.logical_root,
        value.owner_root,
    )
    trusted_anchor = (
        trusted.source_generation,
        trusted.source_commit_sha256,
        trusted.source_manifest_sha256,
        trusted.rank,
        trusted.world_size,
        trusted.global_step,
        trusted.next_cursor_sha256,
        trusted.model_root,
        trusted.optimizer_root,
        trusted.training_root,
        trusted.logical_root,
        trusted.owner_root,
    )
    if assignment_anchor != trusted_anchor:
        raise CheckpointRecoveryError(
            "worker assignment does not match the authenticated recovery anchor"
        )
    registry = StateRootRegistry(
        model_spec=expectations.model_spec,
        chunk_elements=DEFAULT_CHUNK_ELEMENTS,
    )
    ownership = balanced_ownership(len(registry.chunks), world_size)[rank]
    if type(value.ownership) is not OwnershipRange or value.ownership != ownership:
        raise CheckpointRecoveryError("worker assignment ownership is not canonical")
    identities = (
        ("run_id", value.run_id, expectations.run_id),
        ("config_sha256", value.config_sha256, expectations.config_sha256),
        ("dataset_sha256", value.dataset_sha256, expectations.dataset_sha256),
        ("ledger_sha256", value.ledger_sha256, expectations.ledger.ledger_sha256),
        ("model_schema_sha256", value.model_schema_sha256, registry.model_schema_sha256),
    )
    for name, actual, wanted in identities:
        if not hmac.compare_digest(_digest(actual, name=name), wanted):
            raise CheckpointRecoveryError(f"worker assignment {name} does not match expectations")
    cursor = _validate_cursor(
        value.next_cursor,
        global_step=global_step,
        expectations=expectations,
    )
    model_chunks = _copy_model_chunks(value.model_chunks, registry)
    owned_states = _copy_optimizer_states(
        value.owned_states,
        expected_count=ownership.count,
    )
    expected_chunks = registry.chunks[ownership.start : ownership.end]
    for offset, (chunk, state) in enumerate(zip(expected_chunks, owned_states, strict=True)):
        ordinal = ownership.start + offset
        if state.chunk_id != chunk.chunk_id:
            raise CheckpointRecoveryError("owned optimizer states are not in registry order")
        if state.step != global_step:
            raise CheckpointRecoveryError("owned optimizer state step does not match global_step")
        if not hmac.compare_digest(state.parameter, model_chunks[ordinal].payload):
            raise CheckpointRecoveryError("owned optimizer parameter differs from model replica")

    model_root = model_state_root_from_chunks(model_chunks, registry)
    optimizer_root_value = trusted.optimizer_root
    training_root_value = training_state_root_from_roots(
        model_root,
        optimizer_root_value,
        registry,
    )
    logical_root_value = logical_run_state_root(
        run_id=expectations.run_id,
        config_sha256=expectations.config_sha256,
        dataset_sha256=expectations.dataset_sha256,
        model_schema_sha256=registry.model_schema_sha256,
        global_step=global_step,
        next_cursor_sha256=step_cursor_sha256(epoch=cursor.epoch, batch=cursor.batch),
        model_root=model_root,
        optimizer_root=optimizer_root_value,
    )
    owner_root_value = owner_state_root(
        owned_states,
        registry,
        expectations.optimizer,
        world_size=world_size,
        rank=rank,
        expected_step=global_step,
    )
    claimed_roots = (
        model_root,
        training_root_value,
        logical_root_value,
        owner_root_value,
    )
    anchored_roots = (
        trusted.model_root,
        trusted.training_root,
        trusted.logical_root,
        trusted.owner_root,
    )
    if not all(
        hmac.compare_digest(actual, anchored)
        for actual, anchored in zip(claimed_roots, anchored_roots, strict=True)
    ):
        raise CheckpointRecoveryError("worker assignment state does not match recovery anchor")
    return _new_assignment(
        source_generation=source_generation,
        source_commit_sha256=source_commit,
        source_manifest_sha256=source_manifest,
        rank=rank,
        world_size=world_size,
        ownership=ownership,
        run_id=expectations.run_id,
        config_sha256=expectations.config_sha256,
        dataset_sha256=expectations.dataset_sha256,
        ledger_sha256=expectations.ledger.ledger_sha256,
        model_schema_sha256=registry.model_schema_sha256,
        global_step=global_step,
        next_cursor=cursor,
        model_chunks=model_chunks,
        owned_states=owned_states,
        model_root=model_root,
        optimizer_root=optimizer_root_value,
        training_root=training_root_value,
        logical_root=logical_root_value,
        owner_root=owner_root_value,
    )


def validate_worker_recovery_assignment(
    assignment: WorkerRecoveryAssignment,
    expectations: CheckpointExpectations,
    *,
    anchor: WorkerRecoveryAnchor,
    expected_rank: int,
    expected_world_size: int,
) -> WorkerRecoveryAssignment:
    """Return an independently copied assignment after local semantic validation.

    A rank receives only its own moments and cannot recompute the global
    optimizer transcript. ``anchor`` must therefore be held separately from the
    streamed assignment and originate in authenticated coordinator metadata.
    """
    selected_expectations = _snapshot_expectations(expectations)
    try:
        return _validate_assignment(
            assignment,
            selected_expectations,
            anchor=anchor,
            expected_rank=expected_rank,
            expected_world_size=expected_world_size,
        )
    except CheckpointRecoveryError:
        raise
    except (AttributeError, TypeError, ValueError) as error:
        raise CheckpointRecoveryError("worker assignment validation failed") from error


def worker_recovery_assignment_from_stream(
    *,
    anchor: WorkerRecoveryAnchor,
    next_cursor: LedgerCursor,
    model_chunks: tuple[ChunkPayload, ...],
    owned_states: tuple[TensorAdamWChunkState, ...],
    expectations: CheckpointExpectations,
    expected_rank: int,
    expected_world_size: int,
) -> WorkerRecoveryAssignment:
    """Assemble and validate one worker assignment from untrusted stream values.

    ``anchor`` must have arrived in separately authenticated coordinator control
    metadata before any state frames.  The streamed values supply no source or
    root claims: those come only from the copied anchor, while local identities
    and ownership come only from copied expectations and expected topology.
    """
    selected_expectations = _snapshot_expectations(expectations)
    try:
        trusted = _copy_anchor(anchor)
        world_size = _plain_integer(
            expected_world_size,
            name="expected_world_size",
            minimum=1,
            maximum=CHECKPOINT_MAX_WORLD_SIZE,
        )
        rank = _plain_integer(
            expected_rank,
            name="expected_rank",
            minimum=0,
            maximum=world_size - 1,
        )
        if trusted.rank != rank or trusted.world_size != world_size:
            raise CheckpointRecoveryError(
                "worker stream topology does not match the authenticated recovery anchor"
            )
        registry = StateRootRegistry(
            model_spec=selected_expectations.model_spec,
            chunk_elements=DEFAULT_CHUNK_ELEMENTS,
        )
        ownership = balanced_ownership(len(registry.chunks), world_size)[rank]
        cursor = _validate_cursor(
            next_cursor,
            global_step=trusted.global_step,
            expectations=selected_expectations,
        )
        copied_model = _copy_model_chunks(model_chunks, registry)
        copied_states = _copy_optimizer_states(
            owned_states,
            expected_count=ownership.count,
        )
        candidate = _new_assignment(
            source_generation=trusted.source_generation,
            source_commit_sha256=trusted.source_commit_sha256,
            source_manifest_sha256=trusted.source_manifest_sha256,
            rank=rank,
            world_size=world_size,
            ownership=ownership,
            run_id=selected_expectations.run_id,
            config_sha256=selected_expectations.config_sha256,
            dataset_sha256=selected_expectations.dataset_sha256,
            ledger_sha256=selected_expectations.ledger.ledger_sha256,
            model_schema_sha256=registry.model_schema_sha256,
            global_step=trusted.global_step,
            next_cursor=cursor,
            model_chunks=copied_model,
            owned_states=copied_states,
            model_root=trusted.model_root,
            optimizer_root=trusted.optimizer_root,
            training_root=trusted.training_root,
            logical_root=trusted.logical_root,
            owner_root=trusted.owner_root,
        )
        return validate_worker_recovery_assignment(
            candidate,
            selected_expectations,
            anchor=trusted,
            expected_rank=rank,
            expected_world_size=world_size,
        )
    except CheckpointRecoveryError:
        raise
    except (AttributeError, TypeError, ValueError) as error:
        raise CheckpointRecoveryError("worker stream assembly failed") from error


def worker_recovery_assignments(
    head: VerifiedCheckpointHead,
    expectations: CheckpointExpectations,
) -> tuple[WorkerRecoveryAssignment, ...]:
    """Derive every canonical rank assignment from one freshly verified head."""
    selected_expectations = _snapshot_expectations(expectations)
    try:
        verified = validate_verified_checkpoint_head(head, selected_expectations)
        manifest = decode_manifest(encode_manifest(verified.manifest))
    except (AttributeError, TypeError, ValueError) as error:
        raise CheckpointRecoveryError("checkpoint head could not be revalidated") from error
    registry = StateRootRegistry(
        model_spec=selected_expectations.model_spec,
        chunk_elements=DEFAULT_CHUNK_ELEMENTS,
    )
    model_chunks = _copy_model_chunks(verified.object_state.model_chunks, registry)
    optimizer_states = _copy_optimizer_states(
        verified.object_state.optimizer_states,
        expected_count=len(registry.chunks),
    )
    global_step = manifest.global_step
    cursor = _validate_cursor(
        manifest.data_cursor.cursor,
        global_step=global_step,
        expectations=selected_expectations,
    )
    if DataCursorRecord.from_ledger(selected_expectations.ledger, cursor) != manifest.data_cursor:
        raise CheckpointRecoveryError("manifest cursor envelope differs from trusted ledger")
    if any(state.step != global_step for state in optimizer_states):
        raise CheckpointRecoveryError("recovered optimizer steps do not match manifest step")
    model_root = model_state_root_from_chunks(model_chunks, registry)
    optimizer_root_value = optimizer_state_root(
        optimizer_states,
        registry,
        selected_expectations.optimizer,
    )
    training_root_value = training_state_root_from_payloads(
        model_chunks,
        optimizer_states,
        registry,
        selected_expectations.optimizer,
    )
    logical_root_value = logical_run_state_root(
        run_id=selected_expectations.run_id,
        config_sha256=selected_expectations.config_sha256,
        dataset_sha256=selected_expectations.dataset_sha256,
        model_schema_sha256=registry.model_schema_sha256,
        global_step=global_step,
        next_cursor_sha256=step_cursor_sha256(epoch=cursor.epoch, batch=cursor.batch),
        model_root=model_root,
        optimizer_root=optimizer_root_value,
    )
    computed_roots = ManifestRoots(
        model_state_sha256=model_root,
        optimizer_state_sha256=optimizer_root_value,
        training_state_sha256=training_root_value,
        logical_state_sha256=logical_root_value,
    )
    if computed_roots != manifest.roots:
        raise CheckpointRecoveryError("recovered raw bytes do not match manifest roots")
    world_size = manifest.topology.world_size
    ownership = balanced_ownership(len(registry.chunks), world_size)
    source_commit = commit_sha256(verified.head.commit)
    source_manifest = manifest_sha256(manifest)
    assignments: list[WorkerRecoveryAssignment] = []
    for owner in ownership:
        rank_model = tuple(
            ChunkPayload(chunk_id=chunk.chunk_id, payload=chunk.payload) for chunk in model_chunks
        )
        rank_states = tuple(
            TensorAdamWChunkState(
                chunk_id=state.chunk_id,
                parameter=state.parameter,
                first_moment=state.first_moment,
                second_moment=state.second_moment,
                step=state.step,
            )
            for state in optimizer_states[owner.start : owner.end]
        )
        owner_root_value = owner_state_root(
            rank_states,
            registry,
            selected_expectations.optimizer,
            world_size=world_size,
            rank=owner.rank,
            expected_step=global_step,
        )
        candidate = _new_assignment(
            source_generation=manifest.generation,
            source_commit_sha256=source_commit,
            source_manifest_sha256=source_manifest,
            rank=owner.rank,
            world_size=world_size,
            ownership=owner,
            run_id=selected_expectations.run_id,
            config_sha256=selected_expectations.config_sha256,
            dataset_sha256=selected_expectations.dataset_sha256,
            ledger_sha256=selected_expectations.ledger.ledger_sha256,
            model_schema_sha256=registry.model_schema_sha256,
            global_step=global_step,
            next_cursor=LedgerCursor(epoch=cursor.epoch, batch=cursor.batch),
            model_chunks=rank_model,
            owned_states=rank_states,
            model_root=model_root,
            optimizer_root=optimizer_root_value,
            training_root=training_root_value,
            logical_root=logical_root_value,
            owner_root=owner_root_value,
        )
        assignments.append(
            _validate_assignment(
                candidate,
                selected_expectations,
                anchor=coordinator_recovery_anchor(candidate),
                expected_rank=owner.rank,
                expected_world_size=world_size,
            )
        )
    result = tuple(assignments)
    if tuple(assignment.rank for assignment in result) != tuple(range(world_size)):
        raise CheckpointRecoveryError("worker assignments are not in canonical rank order")
    if tuple(state for assignment in result for state in assignment.owned_states) != (
        optimizer_states
    ):
        raise CheckpointRecoveryError("worker assignments do not exactly partition optimizer state")
    return result


def worker_recovery_assignment(
    head: VerifiedCheckpointHead,
    expectations: CheckpointExpectations,
    *,
    rank: int,
) -> WorkerRecoveryAssignment:
    """Return one rank from the complete canonical assignment set."""
    selected_rank = _plain_integer(
        rank,
        name="rank",
        minimum=0,
        maximum=CHECKPOINT_MAX_WORLD_SIZE - 1,
    )
    assignments = worker_recovery_assignments(head, expectations)
    if selected_rank >= len(assignments):
        raise CheckpointRecoveryError("rank is outside the recovered topology")
    return assignments[selected_rank]


__all__ = [
    "CheckpointRecoveryError",
    "WorkerRecoveryAnchor",
    "WorkerRecoveryAssignment",
    "coordinator_recovery_anchor",
    "validate_worker_recovery_assignment",
    "worker_recovery_assignment",
    "worker_recovery_assignment_from_stream",
    "worker_recovery_assignments",
]
