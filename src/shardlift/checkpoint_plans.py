"""Torch-free factories for deterministic checkpoint publications.

The runtime boundary exposes logical committed bytes and roots, never a
caller-assembled manifest.  These factories independently snapshot trusted
expectations, re-hash the complete state, derive lineage and parent fences, and
rewrite every generation-bound object header before handing a plan to the
transactional writer.
"""

from __future__ import annotations

import hmac
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final, cast

from shardlift.checkpoint_authority import (
    MAX_AUTHORITY_GENERATIONS,
    CheckpointExpectations,
    VerifiedCheckpointHead,
    validate_candidate_manifest,
    validate_recovery_inputs,
    validate_verified_checkpoint_head,
    verify_manifest,
)
from shardlift.checkpoint_schema import (
    CHECKPOINT_MAX_WORLD_SIZE,
    MAX_SCHEMA_INTEGER,
    CheckpointManifest,
    CheckpointOperation,
    DataCursorRecord,
    ManifestChunk,
    ManifestLineage,
    ManifestObjectState,
    ManifestRoots,
    ManifestTopology,
    ObjectKind,
    TensorObject,
    TensorObjectHeader,
    commit_sha256,
    decode_manifest,
    encode_manifest,
    manifest_sha256,
    object_sha256,
    validate_manifest_transition_metadata,
)
from shardlift.checkpoint_writer import CheckpointWritePlan, ExpectedParent
from shardlift.ledger import LedgerCursor, step_cursor_sha256
from shardlift.model_spec import ModelSpec
from shardlift.placement import CHUNK_SCHEMA_VERSION, DEFAULT_CHUNK_ELEMENTS, balanced_ownership
from shardlift.state_roots import (
    ChunkPayload,
    StateRootRegistry,
    TensorAdamWChunkState,
    logical_run_state_root,
    model_state_root_from_chunks,
    optimizer_state_root,
    training_state_root_from_payloads,
)

_LOWER_HEX: Final = frozenset("0123456789abcdef")


class CheckpointPlanError(ValueError):
    """Raised when runtime state cannot form one safe checkpoint publication."""


def _digest(value: object, *, name: str, optional: bool = False) -> str | None:
    if optional and value is None:
        return None
    if type(value) is not str or len(value) != 64 or not set(value) <= _LOWER_HEX:
        raise CheckpointPlanError(f"{name} must be a lowercase SHA-256 digest")
    return value


def _plain_integer(
    value: object,
    *,
    name: str,
    minimum: int,
    maximum: int,
) -> int:
    if type(value) is not int or not minimum <= value <= maximum:
        raise CheckpointPlanError(f"{name} must be a plain integer in [{minimum}, {maximum}]")
    return value


@dataclass(frozen=True, slots=True, kw_only=True)
class CommittedCheckpointState:
    """Coordinator-claimed topology-tagged bytes awaiting independent semantic checks.

    ``source_logical_state_sha256`` records prior runtime provenance. A snapshot
    does not persist that hint; a training publication requires it to equal the
    selected durable parent before deriving the writer fence.
    """

    source_logical_state_sha256: str | None
    world_size: int
    global_step: int
    next_cursor: LedgerCursor
    object_state: ManifestObjectState
    roots: ManifestRoots

    def __post_init__(self) -> None:
        if type(self) is not CommittedCheckpointState:
            raise CheckpointPlanError("committed state must be exact CommittedCheckpointState")
        _digest(
            self.source_logical_state_sha256,
            name="source_logical_state_sha256",
            optional=True,
        )
        _plain_integer(
            self.world_size,
            name="world_size",
            minimum=1,
            maximum=CHECKPOINT_MAX_WORLD_SIZE,
        )
        _plain_integer(
            self.global_step,
            name="global_step",
            minimum=0,
            maximum=MAX_SCHEMA_INTEGER,
        )
        if type(self.next_cursor) is not LedgerCursor:
            raise CheckpointPlanError("next_cursor must be an exact LedgerCursor")
        if type(self.object_state) is not ManifestObjectState:
            raise CheckpointPlanError("object_state must be an exact ManifestObjectState")
        if type(self.roots) is not ManifestRoots:
            raise CheckpointPlanError("roots must be exact ManifestRoots")


@dataclass(frozen=True, slots=True, kw_only=True)
class PreparedCheckpointPublication:
    """One derived writer plan and its independent two-digest parent fence."""

    plan: CheckpointWritePlan
    expected_parent: ExpectedParent

    def __post_init__(self) -> None:
        if type(self) is not PreparedCheckpointPublication:
            raise CheckpointPlanError(
                "prepared publication must be exact PreparedCheckpointPublication"
            )
        if type(self.plan) is not CheckpointWritePlan:
            raise CheckpointPlanError("prepared publication plan has an invalid type")
        if type(self.expected_parent) is not ExpectedParent:
            raise CheckpointPlanError("prepared publication parent fence has an invalid type")


@dataclass(frozen=True, slots=True)
class _ParentSnapshot:
    manifest: CheckpointManifest
    object_state: ManifestObjectState
    commit_sha256: str
    manifest_sha256: str
    source_logical_state_sha256: str | None


def _copy_object_state(
    value: ManifestObjectState,
    *,
    expected_chunk_count: int,
) -> ManifestObjectState:
    if type(value) is not ManifestObjectState:
        raise CheckpointPlanError("object_state must be an exact ManifestObjectState")
    try:
        source_model_chunks = value.model_chunks
        source_optimizer_states = value.optimizer_states
        if (
            type(source_model_chunks) is not tuple
            or type(source_optimizer_states) is not tuple
            or len(source_model_chunks) != expected_chunk_count
            or len(source_optimizer_states) != expected_chunk_count
        ):
            raise CheckpointPlanError(
                "object_state must contain the exact bounded registry chunk count"
            )
        model_chunks = tuple(
            ChunkPayload(chunk_id=chunk.chunk_id, payload=chunk.payload)
            for chunk in source_model_chunks
        )
        optimizer_states = tuple(
            TensorAdamWChunkState(
                chunk_id=state.chunk_id,
                parameter=state.parameter,
                first_moment=state.first_moment,
                second_moment=state.second_moment,
                step=state.step,
            )
            for state in source_optimizer_states
        )
        if (
            value.model_chunks is not source_model_chunks
            or value.optimizer_states is not source_optimizer_states
        ):
            raise CheckpointPlanError("object_state changed while it was being snapshotted")
    except CheckpointPlanError:
        raise
    except (AttributeError, TypeError, ValueError) as error:
        raise CheckpointPlanError("object_state could not be independently snapshotted") from error
    return ManifestObjectState(
        model_chunks=model_chunks,
        optimizer_states=optimizer_states,
    )


def _copy_roots(value: ManifestRoots) -> ManifestRoots:
    if type(value) is not ManifestRoots:
        raise CheckpointPlanError("roots must be exact ManifestRoots")
    try:
        return ManifestRoots(
            model_state_sha256=value.model_state_sha256,
            optimizer_state_sha256=value.optimizer_state_sha256,
            training_state_sha256=value.training_state_sha256,
            logical_state_sha256=value.logical_state_sha256,
        )
    except (AttributeError, TypeError, ValueError) as error:
        raise CheckpointPlanError("roots could not be independently snapshotted") from error


def _copy_state(
    value: CommittedCheckpointState,
    *,
    expected_chunk_count: int,
) -> CommittedCheckpointState:
    if type(value) is not CommittedCheckpointState:
        raise CheckpointPlanError("state must be an exact CommittedCheckpointState")
    try:
        CommittedCheckpointState.__post_init__(value)
        source = value.source_logical_state_sha256
        world_size = value.world_size
        global_step = value.global_step
        source_cursor = value.next_cursor
        source_object_state = value.object_state
        source_roots = value.roots
        cursor = LedgerCursor(epoch=source_cursor.epoch, batch=source_cursor.batch)
        result = CommittedCheckpointState(
            source_logical_state_sha256=source,
            world_size=world_size,
            global_step=global_step,
            next_cursor=cursor,
            object_state=_copy_object_state(
                source_object_state,
                expected_chunk_count=expected_chunk_count,
            ),
            roots=_copy_roots(source_roots),
        )
        if (
            value.source_logical_state_sha256 != source
            or value.world_size != world_size
            or value.global_step != global_step
            or value.next_cursor is not source_cursor
            or value.object_state is not source_object_state
            or value.roots is not source_roots
        ):
            raise CheckpointPlanError("committed state changed while it was being snapshotted")
        return result
    except CheckpointPlanError:
        raise
    except (AttributeError, TypeError, ValueError) as error:
        raise CheckpointPlanError(
            "committed state could not be independently snapshotted"
        ) from error


def _validate_state(
    value: CommittedCheckpointState,
    expectations: CheckpointExpectations,
) -> CommittedCheckpointState:
    try:
        registry = StateRootRegistry(
            model_spec=expectations.model_spec,
            chunk_elements=DEFAULT_CHUNK_ELEMENTS,
        )
    except (AttributeError, TypeError, ValueError) as error:
        raise CheckpointPlanError("trusted model registry could not be rebuilt") from error
    state = _copy_state(value, expected_chunk_count=len(registry.chunks))
    try:
        cursor_record = DataCursorRecord.from_ledger(expectations.ledger, state.next_cursor)
        batches_per_epoch = expectations.ledger.batches_per_epoch
        if state.next_cursor.epoch > MAX_SCHEMA_INTEGER // batches_per_epoch:
            raise CheckpointPlanError("next_cursor global step exceeds signed 63-bit arithmetic")
        cursor_step = state.next_cursor.epoch * batches_per_epoch + state.next_cursor.batch
        if cursor_step != state.global_step:
            raise CheckpointPlanError("global_step does not equal the next-work ledger cursor")
        if any(
            optimizer_state.step != state.global_step
            for optimizer_state in state.object_state.optimizer_states
        ):
            raise CheckpointPlanError("every optimizer chunk step must equal global_step")

        model_root = model_state_root_from_chunks(state.object_state.model_chunks, registry)
        optimizer_root = optimizer_state_root(
            state.object_state.optimizer_states,
            registry,
            expectations.optimizer,
        )
        training_root = training_state_root_from_payloads(
            state.object_state.model_chunks,
            state.object_state.optimizer_states,
            registry,
            expectations.optimizer,
        )
        logical_root = logical_run_state_root(
            run_id=expectations.run_id,
            config_sha256=expectations.config_sha256,
            dataset_sha256=expectations.dataset_sha256,
            model_schema_sha256=registry.model_schema_sha256,
            global_step=state.global_step,
            next_cursor_sha256=step_cursor_sha256(
                epoch=cursor_record.cursor.epoch,
                batch=cursor_record.cursor.batch,
            ),
            model_root=model_root,
            optimizer_root=optimizer_root,
        )
    except CheckpointPlanError:
        raise
    except (AttributeError, TypeError, ValueError) as error:
        raise CheckpointPlanError("committed state bytes are invalid") from error

    computed = (model_root, optimizer_root, training_root, logical_root)
    claimed = (
        state.roots.model_state_sha256,
        state.roots.optimizer_state_sha256,
        state.roots.training_state_sha256,
        state.roots.logical_state_sha256,
    )
    if not all(
        hmac.compare_digest(left, right) for left, right in zip(computed, claimed, strict=True)
    ):
        raise CheckpointPlanError("claimed roots do not match the complete committed state")
    return state


def _snapshot_expectations(value: CheckpointExpectations) -> CheckpointExpectations:
    try:
        return validate_recovery_inputs(value).expectations
    except (AttributeError, TypeError, ValueError) as error:
        raise CheckpointPlanError("expectations could not be independently snapshotted") from error


def _snapshot_parent(
    value: VerifiedCheckpointHead,
    expectations: CheckpointExpectations,
) -> _ParentSnapshot:
    if type(value) is not VerifiedCheckpointHead:
        raise CheckpointPlanError("parent must be an exact VerifiedCheckpointHead")
    try:
        value = validate_verified_checkpoint_head(value, expectations)
        recovered_manifest = value.manifest
        node = value.head
        manifest = decode_manifest(encode_manifest(recovered_manifest))
        validate_candidate_manifest(node.commit, manifest, expectations)
        parent_state = _validate_state(
            CommittedCheckpointState(
                source_logical_state_sha256=None,
                world_size=manifest.topology.world_size,
                global_step=manifest.global_step,
                next_cursor=manifest.data_cursor.cursor,
                object_state=value.object_state,
                roots=manifest.roots,
            ),
            expectations,
        )
        objects, chunks = _objects_and_chunks(
            parent_state,
            expectations,
            generation=manifest.generation,
        )
        if chunks != manifest.chunks:
            raise CheckpointPlanError("parent object references changed after recovery")
        verified = verify_manifest(manifest, objects, expectations)
        object_state = _copy_object_state(
            verified.object_state,
            expected_chunk_count=len(manifest.chunks),
        )
        if object_state != _copy_object_state(
            value.object_state,
            expected_chunk_count=len(manifest.chunks),
        ):
            raise CheckpointPlanError("parent object-state proof changed after recovery")
        selected_commit_sha256 = commit_sha256(node.commit)
        selected_manifest_sha256 = manifest_sha256(manifest)
        if node.commit_sha256 != selected_commit_sha256:
            raise CheckpointPlanError("parent commit digest changed after recovery")
        if node.verified_manifest.manifest_sha256 != selected_manifest_sha256:
            raise CheckpointPlanError("parent manifest digest changed after recovery")
        source_logical_state_sha256: str | None = None
        if manifest.generation > 0:
            previous = value.chain[-2].verified_manifest.manifest
            if manifest.parent_manifest_sha256 != manifest_sha256(previous):
                raise CheckpointPlanError("recovered head parent chain changed after verification")
            source_logical_state_sha256 = previous.roots.logical_state_sha256
    except CheckpointPlanError:
        raise
    except (AttributeError, TypeError, ValueError) as error:
        raise CheckpointPlanError("parent checkpoint proof is no longer valid") from error
    return _ParentSnapshot(
        manifest=manifest,
        object_state=object_state,
        commit_sha256=selected_commit_sha256,
        manifest_sha256=selected_manifest_sha256,
        source_logical_state_sha256=source_logical_state_sha256,
    )


def _next_generation(parent_generation: int) -> int:
    if parent_generation == MAX_SCHEMA_INTEGER:
        raise CheckpointPlanError("parent generation cannot advance beyond signed 63-bit range")
    if parent_generation >= MAX_AUTHORITY_GENERATIONS - 1:
        raise CheckpointPlanError("parent generation reached the authority chain limit")
    return parent_generation + 1


def _objects_and_chunks(
    state: CommittedCheckpointState,
    expectations: CheckpointExpectations,
    *,
    generation: int,
) -> tuple[tuple[TensorObject, ...], tuple[ManifestChunk, ...]]:
    registry = StateRootRegistry(
        model_spec=expectations.model_spec,
        chunk_elements=DEFAULT_CHUNK_ELEMENTS,
    )
    objects: list[TensorObject] = []
    manifest_chunks: list[ManifestChunk] = []
    object_kinds: tuple[ObjectKind, ObjectKind, ObjectKind] = (
        "parameter",
        "first_moment",
        "second_moment",
    )
    for chunk, optimizer_state in zip(
        registry.chunks,
        state.object_state.optimizer_states,
        strict=True,
    ):
        payloads = (
            optimizer_state.parameter,
            optimizer_state.first_moment,
            optimizer_state.second_moment,
        )
        triple = tuple(
            TensorObject(
                header=TensorObjectHeader.for_chunk(
                    object_kind=kind,
                    run_id=expectations.run_id,
                    generation=generation,
                    global_step=state.global_step,
                    config_sha256=expectations.config_sha256,
                    dataset_sha256=expectations.dataset_sha256,
                    model_schema_sha256=registry.model_schema_sha256,
                    chunk=chunk,
                ),
                payload=payload,
            )
            for kind, payload in zip(object_kinds, payloads, strict=True)
        )
        objects.extend(triple)
        manifest_chunks.append(
            ManifestChunk.from_chunk_spec(
                chunk,
                parameter_object_sha256=object_sha256(triple[0]),
                first_moment_object_sha256=object_sha256(triple[1]),
                second_moment_object_sha256=object_sha256(triple[2]),
            )
        )
    return tuple(objects), tuple(manifest_chunks)


def _build_publication(
    state: CommittedCheckpointState,
    expectations: CheckpointExpectations,
    *,
    generation: int,
    parent: _ParentSnapshot | None,
    operation: CheckpointOperation,
    target_world_size: int,
) -> PreparedCheckpointPublication:
    objects, chunks = _objects_and_chunks(state, expectations, generation=generation)
    parent_manifest_sha256 = None if parent is None else parent.manifest_sha256
    source_world_size = None if parent is None else parent.manifest.topology.world_size
    manifest = CheckpointManifest(
        run_id=expectations.run_id,
        generation=generation,
        parent_manifest_sha256=parent_manifest_sha256,
        config_sha256=expectations.config_sha256,
        dataset_sha256=expectations.dataset_sha256,
        model_schema_sha256=StateRootRegistry(
            model_spec=expectations.model_spec,
            chunk_elements=DEFAULT_CHUNK_ELEMENTS,
        ).model_schema_sha256,
        chunk_schema_version=CHUNK_SCHEMA_VERSION,
        chunk_elements=DEFAULT_CHUNK_ELEMENTS,
        global_step=state.global_step,
        data_cursor=DataCursorRecord.from_ledger(expectations.ledger, state.next_cursor),
        optimizer=expectations.optimizer,
        roots=state.roots,
        runtime_state=expectations.runtime_policy,
        topology=ManifestTopology(world_size=target_world_size),
        lineage=ManifestLineage(
            operation=operation,
            source_world_size=source_world_size,
            target_world_size=target_world_size,
        ),
        chunks=chunks,
    )
    try:
        verified = verify_manifest(manifest, objects, expectations)
        if verified.object_state != state.object_state:
            raise CheckpointPlanError("prepared objects changed committed state bytes")
        if parent is not None:
            validate_manifest_transition_metadata(manifest, parent.manifest)
    except CheckpointPlanError:
        raise
    except (AttributeError, TypeError, ValueError) as error:
        raise CheckpointPlanError("derived checkpoint publication is invalid") from error
    return PreparedCheckpointPublication(
        plan=CheckpointWritePlan(manifest=manifest, objects=objects),
        expected_parent=ExpectedParent(
            commit_sha256=None if parent is None else parent.commit_sha256,
            manifest_sha256=parent_manifest_sha256,
        ),
    )


def prepare_snapshot_publication(
    state: CommittedCheckpointState,
    expectations: CheckpointExpectations,
) -> PreparedCheckpointPublication:
    """Derive the unique parentless generation-zero snapshot publication."""
    selected_expectations = _snapshot_expectations(expectations)
    selected_state = _validate_state(state, selected_expectations)
    return _build_publication(
        selected_state,
        selected_expectations,
        generation=0,
        parent=None,
        operation="snapshot",
        target_world_size=selected_state.world_size,
    )


def capture_committed_state(
    state: CommittedCheckpointState,
    expectations: CheckpointExpectations,
) -> CommittedCheckpointState:
    """Snapshot and verify one trusted coordinator's claimed committed bytes."""
    selected_expectations = _snapshot_expectations(expectations)
    return _validate_state(state, selected_expectations)


def prepare_training_publication(
    state: CommittedCheckpointState,
    parent: VerifiedCheckpointHead,
    expectations: CheckpointExpectations,
) -> PreparedCheckpointPublication:
    """Derive one exact next-step checkpoint against a verified parent head."""
    selected_expectations = _snapshot_expectations(expectations)
    selected_parent = _snapshot_parent(parent, selected_expectations)
    selected_state = _validate_state(state, selected_expectations)
    parent_manifest = selected_parent.manifest
    next_generation = _next_generation(parent_manifest.generation)
    if selected_state.source_logical_state_sha256 != (parent_manifest.roots.logical_state_sha256):
        raise CheckpointPlanError("committed state does not bind the selected parent logical root")
    if selected_state.world_size != parent_manifest.topology.world_size:
        raise CheckpointPlanError("training checkpoint cannot change world_size")
    if parent_manifest.global_step == MAX_SCHEMA_INTEGER or selected_state.global_step != (
        parent_manifest.global_step + 1
    ):
        raise CheckpointPlanError("training checkpoint must advance exactly one global step")
    try:
        expected_cursor = selected_expectations.ledger.next_cursor(
            parent_manifest.data_cursor.cursor
        )
    except (AttributeError, TypeError, ValueError) as error:
        raise CheckpointPlanError("parent cursor cannot advance in the trusted ledger") from error
    if selected_state.next_cursor != expected_cursor:
        raise CheckpointPlanError("training checkpoint cursor is not the parent's exact successor")
    return _build_publication(
        selected_state,
        selected_expectations,
        generation=next_generation,
        parent=selected_parent,
        operation="training_checkpoint",
        target_world_size=selected_state.world_size,
    )


def prepare_offline_reshard_publication(
    parent: VerifiedCheckpointHead,
    expectations: CheckpointExpectations,
    *,
    target_world_size: int,
) -> PreparedCheckpointPublication:
    """Rewrite a verified head for a new owner topology without changing state."""
    selected_target = _plain_integer(
        target_world_size,
        name="target_world_size",
        minimum=1,
        maximum=CHECKPOINT_MAX_WORLD_SIZE,
    )
    selected_expectations = _snapshot_expectations(expectations)
    selected_parent = _snapshot_parent(parent, selected_expectations)
    parent_manifest = selected_parent.manifest
    next_generation = _next_generation(parent_manifest.generation)
    if selected_target == parent_manifest.topology.world_size:
        raise CheckpointPlanError("offline reshard must change world_size")
    try:
        balanced_ownership(len(parent_manifest.chunks), selected_target)
    except (TypeError, ValueError) as error:
        raise CheckpointPlanError("target topology has no canonical ownership partition") from error
    selected_state = _validate_state(
        CommittedCheckpointState(
            source_logical_state_sha256=parent_manifest.roots.logical_state_sha256,
            world_size=selected_target,
            global_step=parent_manifest.global_step,
            next_cursor=parent_manifest.data_cursor.cursor,
            object_state=selected_parent.object_state,
            roots=parent_manifest.roots,
        ),
        selected_expectations,
    )
    publication = _build_publication(
        selected_state,
        selected_expectations,
        generation=next_generation,
        parent=selected_parent,
        operation="offline_reshard",
        target_world_size=selected_target,
    )
    old_references = {
        reference
        for chunk in parent_manifest.chunks
        for reference in (
            chunk.parameter_object_sha256,
            chunk.first_moment_object_sha256,
            chunk.second_moment_object_sha256,
        )
    }
    new_references = {
        object_sha256(checkpoint_object) for checkpoint_object in publication.plan.objects
    }
    if not old_references.isdisjoint(new_references):
        raise CheckpointPlanError("offline reshard did not rewrite every generation-bound object")
    return publication


def committed_state_from_head(
    head: VerifiedCheckpointHead,
    expectations: CheckpointExpectations,
) -> CommittedCheckpointState:
    """Copy a verified recovered head into the runtime/checkpoint boundary DTO."""
    selected_expectations = _snapshot_expectations(expectations)
    selected_parent = _snapshot_parent(head, selected_expectations)
    manifest = selected_parent.manifest
    return _validate_state(
        CommittedCheckpointState(
            source_logical_state_sha256=(selected_parent.source_logical_state_sha256),
            world_size=manifest.topology.world_size,
            global_step=manifest.global_step,
            next_cursor=manifest.data_cursor.cursor,
            object_state=selected_parent.object_state,
            roots=manifest.roots,
        ),
        selected_expectations,
    )


def snapshot_object_state(
    *,
    model_chunks: object,
    optimizer_states: object,
) -> ManifestObjectState:
    """Build an exact immutable object-state boundary from runtime sequences."""
    if isinstance(model_chunks, (str, bytes, bytearray)) or not isinstance(model_chunks, Sequence):
        raise CheckpointPlanError("model_chunks must be a sequence")
    if isinstance(optimizer_states, (str, bytes, bytearray)) or not isinstance(
        optimizer_states, Sequence
    ):
        raise CheckpointPlanError("optimizer_states must be a sequence")
    try:
        expected_chunk_count = len(
            StateRootRegistry(
                model_spec=ModelSpec(),
                chunk_elements=DEFAULT_CHUNK_ELEMENTS,
            ).chunks
        )
        if (
            len(model_chunks) != expected_chunk_count
            or len(optimizer_states) != expected_chunk_count
        ):
            raise CheckpointPlanError(
                "runtime object state must contain the exact bounded registry chunk count"
            )
        model_snapshot = tuple(model_chunks[index] for index in range(expected_chunk_count))
        optimizer_snapshot = tuple(optimizer_states[index] for index in range(expected_chunk_count))
        if (
            len(model_chunks) != expected_chunk_count
            or len(optimizer_states) != expected_chunk_count
        ):
            raise CheckpointPlanError("runtime object sequences changed while being snapshotted")
        value = ManifestObjectState(
            model_chunks=cast(tuple[ChunkPayload, ...], model_snapshot),
            optimizer_states=cast(tuple[TensorAdamWChunkState, ...], optimizer_snapshot),
        )
        return _copy_object_state(value, expected_chunk_count=expected_chunk_count)
    except CheckpointPlanError:
        raise
    except (TypeError, ValueError) as error:
        raise CheckpointPlanError(
            "runtime object state could not be independently snapshotted"
        ) from error


__all__ = [
    "CheckpointPlanError",
    "CommittedCheckpointState",
    "PreparedCheckpointPublication",
    "capture_committed_state",
    "committed_state_from_head",
    "prepare_offline_reshard_publication",
    "prepare_snapshot_publication",
    "prepare_training_publication",
    "snapshot_object_state",
]
