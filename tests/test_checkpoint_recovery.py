from __future__ import annotations

import os
import struct
import subprocess
import sys
from copy import copy
from dataclasses import replace
from pathlib import Path
from typing import cast

import pytest
from helpers.checkpoint_fixture import make_candidate, make_expectations, make_latest

import shardlift.checkpoint_recovery as checkpoint_recovery
from shardlift.checkpoint_authority import (
    CheckpointCandidate,
    CheckpointExpectations,
    VerifiedCheckpointHead,
    finalize_recovery,
    select_authority,
)
from shardlift.checkpoint_recovery import (
    CheckpointRecoveryError,
    WorkerRecoveryAnchor,
    WorkerRecoveryAssignment,
    coordinator_recovery_anchor,
    validate_worker_recovery_assignment,
    worker_recovery_assignment,
    worker_recovery_assignment_from_stream,
    worker_recovery_assignments,
)
from shardlift.checkpoint_schema import (
    ManifestObjectState,
    commit_sha256,
    manifest_sha256,
)
from shardlift.ledger import LedgerCursor, step_cursor_sha256
from shardlift.model_spec import ModelSpec
from shardlift.placement import DEFAULT_CHUNK_ELEMENTS, OwnershipRange
from shardlift.state_roots import (
    ChunkPayload,
    StateRootRegistry,
    TensorAdamWChunkState,
    logical_run_state_root,
    model_state_root_from_chunks,
    owner_state_root,
    training_state_root_from_roots,
)


def _genesis(expectations: CheckpointExpectations) -> CheckpointCandidate:
    return make_candidate(
        expectations,
        generation=0,
        cursor=LedgerCursor(0, 1),
        target_world_size=4,
        parameter_value=0.25,
        first_moment_value=1.0,
        second_moment_value=2.0,
        chunk_value_stride=0.001,
    )


def _offline_three(
    expectations: CheckpointExpectations,
    genesis: CheckpointCandidate,
) -> CheckpointCandidate:
    return make_candidate(
        expectations,
        generation=1,
        cursor=genesis.manifest.data_cursor.cursor,
        target_world_size=3,
        parameter_value=0.25,
        first_moment_value=1.0,
        second_moment_value=2.0,
        chunk_value_stride=0.001,
        parent=genesis,
    )


def _head(
    expectations: CheckpointExpectations,
    *candidates: CheckpointCandidate,
) -> VerifiedCheckpointHead:
    authority = select_authority(candidates, expectations, None)
    recovered = finalize_recovery(authority, make_latest(candidates[-1]))
    assert type(recovered) is VerifiedCheckpointHead
    return recovered


@pytest.fixture(scope="module")
def streamed_rank_zero() -> tuple[
    CheckpointExpectations,
    WorkerRecoveryAssignment,
    WorkerRecoveryAnchor,
]:
    expectations = make_expectations()
    assignment = worker_recovery_assignment(
        _head(expectations, _genesis(expectations)),
        expectations,
        rank=0,
    )
    return expectations, assignment, coordinator_recovery_anchor(assignment)


def test_world_four_assignments_replicate_model_and_partition_only_owned_state() -> None:
    expectations = make_expectations()
    genesis = _genesis(expectations)
    head = _head(expectations, genesis)

    assignments = worker_recovery_assignments(head, expectations)

    assert tuple(assignment.rank for assignment in assignments) == (0, 1, 2, 3)
    assert tuple((item.ownership.start, item.ownership.end) for item in assignments) == (
        (0, 7),
        (7, 14),
        (14, 21),
        (21, 28),
    )
    assert all(assignment.world_size == 4 for assignment in assignments)
    assert all(
        assignment.model_chunks == head.object_state.model_chunks for assignment in assignments
    )
    assert tuple(state for item in assignments for state in item.owned_states) == (
        head.object_state.optimizer_states
    )
    assert len({id(item.model_chunks) for item in assignments}) == 4
    assert all(
        item.owned_states
        == head.object_state.optimizer_states[item.ownership.start : item.ownership.end]
        for item in assignments
    )


def test_offline_four_to_three_assignments_are_uneven_complete_and_byte_exact() -> None:
    expectations = make_expectations()
    genesis = _genesis(expectations)
    reshard = _offline_three(expectations, genesis)
    head = _head(expectations, genesis, reshard)

    assignments = worker_recovery_assignments(head, expectations)

    assert tuple(item.ownership.count for item in assignments) == (10, 9, 9)
    assert tuple((item.ownership.start, item.ownership.end) for item in assignments) == (
        (0, 10),
        (10, 19),
        (19, 28),
    )
    assert tuple(state for item in assignments for state in item.owned_states) == (
        head.object_state.optimizer_states
    )
    assert all(item.model_chunks == head.object_state.model_chunks for item in assignments)
    assert head.object_state == _head(expectations, genesis).object_state


def test_every_assignment_binds_source_identity_roots_cursor_and_owner_slice() -> None:
    expectations = make_expectations()
    genesis = _genesis(expectations)
    head = _head(expectations, genesis)
    registry = StateRootRegistry(model_spec=ModelSpec(), chunk_elements=DEFAULT_CHUNK_ELEMENTS)

    for assignment in worker_recovery_assignments(head, expectations):
        assert assignment.source_generation == head.manifest.generation
        assert assignment.source_commit_sha256 == commit_sha256(head.head.commit)
        assert assignment.source_manifest_sha256 == manifest_sha256(head.manifest)
        assert assignment.run_id == expectations.run_id
        assert assignment.config_sha256 == expectations.config_sha256
        assert assignment.dataset_sha256 == expectations.dataset_sha256
        assert assignment.ledger_sha256 == expectations.ledger.ledger_sha256
        assert assignment.model_schema_sha256 == registry.model_schema_sha256
        assert assignment.global_step == head.manifest.global_step
        assert assignment.next_cursor == head.manifest.data_cursor.cursor
        assert assignment.model_root == head.manifest.roots.model_state_sha256
        assert assignment.optimizer_root == head.manifest.roots.optimizer_state_sha256
        assert assignment.training_root == head.manifest.roots.training_state_sha256
        assert assignment.logical_root == head.manifest.roots.logical_state_sha256
        assert assignment.owner_root == owner_state_root(
            assignment.owned_states,
            registry,
            expectations.optimizer,
            world_size=assignment.world_size,
            rank=assignment.rank,
            expected_step=assignment.global_step,
        )


def test_single_rank_factory_selects_from_the_complete_canonical_set() -> None:
    expectations = make_expectations()
    genesis = _genesis(expectations)
    head = _head(expectations, genesis)
    all_assignments = worker_recovery_assignments(head, expectations)

    assert worker_recovery_assignment(head, expectations, rank=2) == all_assignments[2]


def test_assignment_validator_returns_an_independent_local_semantic_copy() -> None:
    expectations = make_expectations()
    assignment = worker_recovery_assignment(
        _head(expectations, _genesis(expectations)),
        expectations,
        rank=1,
    )

    copied = validate_worker_recovery_assignment(
        assignment,
        expectations,
        anchor=coordinator_recovery_anchor(assignment),
        expected_rank=1,
        expected_world_size=4,
    )

    assert copied == assignment
    assert copied is not assignment
    assert copied.next_cursor is not assignment.next_cursor
    assert copied.model_chunks is not assignment.model_chunks
    assert copied.owned_states is not assignment.owned_states


def test_stream_factory_uses_separate_anchor_without_coordinator_helper(
    monkeypatch: pytest.MonkeyPatch,
    streamed_rank_zero: tuple[
        CheckpointExpectations,
        WorkerRecoveryAssignment,
        WorkerRecoveryAnchor,
    ],
) -> None:
    expectations, assignment, anchor = streamed_rank_zero

    def forbidden_helper(_: WorkerRecoveryAssignment) -> WorkerRecoveryAnchor:
        raise AssertionError("worker stream assembly called the coordinator-only helper")

    monkeypatch.setattr(checkpoint_recovery, "coordinator_recovery_anchor", forbidden_helper)
    assembled = worker_recovery_assignment_from_stream(
        anchor=anchor,
        next_cursor=assignment.next_cursor,
        model_chunks=assignment.model_chunks,
        owned_states=assignment.owned_states,
        expectations=expectations,
        expected_rank=0,
        expected_world_size=4,
    )

    assert assembled == assignment
    assert assembled is not assignment
    assert assembled.next_cursor is not assignment.next_cursor
    assert assembled.model_chunks is not assignment.model_chunks
    assert assembled.model_chunks[0] is not assignment.model_chunks[0]
    assert assembled.owned_states is not assignment.owned_states
    assert assembled.owned_states[0] is not assignment.owned_states[0]


def test_stream_factory_rejects_wrong_coverage_order_types_and_tampering(
    streamed_rank_zero: tuple[
        CheckpointExpectations,
        WorkerRecoveryAssignment,
        WorkerRecoveryAnchor,
    ],
) -> None:
    expectations, assignment, anchor = streamed_rank_zero

    def assemble(
        *,
        model_chunks: tuple[ChunkPayload, ...] = assignment.model_chunks,
        owned_states: tuple[TensorAdamWChunkState, ...] = assignment.owned_states,
    ) -> WorkerRecoveryAssignment:
        return worker_recovery_assignment_from_stream(
            anchor=anchor,
            next_cursor=assignment.next_cursor,
            model_chunks=model_chunks,
            owned_states=owned_states,
            expectations=expectations,
            expected_rank=0,
            expected_world_size=4,
        )

    with pytest.raises(CheckpointRecoveryError, match="bounded registry"):
        assemble(model_chunks=assignment.model_chunks[:-1])
    with pytest.raises(CheckpointRecoveryError, match="bounded registry"):
        assemble(model_chunks=cast(tuple[ChunkPayload, ...], list(assignment.model_chunks)))
    with pytest.raises(CheckpointRecoveryError):
        assemble(
            model_chunks=(
                assignment.model_chunks[1],
                assignment.model_chunks[0],
                *assignment.model_chunks[2:],
            )
        )
    with pytest.raises(CheckpointRecoveryError, match="expected chunk range"):
        assemble(owned_states=assignment.owned_states[:-1])
    with pytest.raises(CheckpointRecoveryError, match="independently copied"):
        assemble(
            owned_states=cast(
                tuple[TensorAdamWChunkState, ...],
                (*assignment.owned_states[:-1], object()),
            )
        )
    with pytest.raises(CheckpointRecoveryError, match="registry order"):
        assemble(
            owned_states=(
                assignment.owned_states[1],
                assignment.owned_states[0],
                *assignment.owned_states[2:],
            )
        )
    first = assignment.owned_states[0]
    changed_moment = bytes([first.first_moment[0] ^ 1]) + first.first_moment[1:]
    with pytest.raises(CheckpointRecoveryError, match="state does not match recovery anchor"):
        assemble(
            owned_states=(
                replace(first, first_moment=changed_moment),
                *assignment.owned_states[1:],
            )
        )


def test_stream_factory_rejects_bad_anchor_cursor_expectations_and_topology(
    streamed_rank_zero: tuple[
        CheckpointExpectations,
        WorkerRecoveryAssignment,
        WorkerRecoveryAnchor,
    ],
) -> None:
    expectations, assignment, anchor = streamed_rank_zero

    def assemble(
        *,
        selected_anchor: WorkerRecoveryAnchor = anchor,
        cursor: LedgerCursor = assignment.next_cursor,
        selected_expectations: CheckpointExpectations = expectations,
        rank: int = 0,
        world_size: int = 4,
    ) -> WorkerRecoveryAssignment:
        return worker_recovery_assignment_from_stream(
            anchor=selected_anchor,
            next_cursor=cursor,
            model_chunks=assignment.model_chunks,
            owned_states=assignment.owned_states,
            expectations=selected_expectations,
            expected_rank=rank,
            expected_world_size=world_size,
        )

    with pytest.raises(CheckpointRecoveryError, match="exact WorkerRecoveryAnchor"):
        assemble(selected_anchor=cast(WorkerRecoveryAnchor, object()))
    with pytest.raises(CheckpointRecoveryError, match="recovery anchor"):
        assemble(selected_anchor=replace(anchor, owner_root="f" * 64))
    with pytest.raises(CheckpointRecoveryError, match="exact LedgerCursor"):
        assemble(cursor=cast(LedgerCursor, object()))
    with pytest.raises(CheckpointRecoveryError, match="next-work cursor"):
        assemble(cursor=LedgerCursor(1, 0))
    with pytest.raises(CheckpointRecoveryError, match="authenticated recovery anchor"):
        assemble(rank=1)
    with pytest.raises(CheckpointRecoveryError, match="authenticated recovery anchor"):
        assemble(world_size=3)
    with pytest.raises(CheckpointRecoveryError, match="plain integer"):
        assemble(rank=cast(int, True))
    with pytest.raises(CheckpointRecoveryError, match="state does not match recovery anchor"):
        assemble(selected_expectations=replace(expectations, run_id="f" * 64))


@pytest.mark.parametrize(
    ("field", "value", "message"),
    (
        ("rank", 2, "rank or world_size"),
        ("world_size", 3, "rank or world_size"),
        ("ownership", OwnershipRange(rank=1, start=0, end=7), "ownership"),
        ("run_id", "f" * 64, "does not match expectations"),
        ("source_commit_sha256", "F" * 64, "lowercase SHA-256"),
        ("global_step", True, "plain integer"),
        ("model_root", "f" * 64, "authenticated recovery anchor"),
        ("optimizer_root", "f" * 64, "authenticated recovery anchor"),
        ("training_root", "f" * 64, "authenticated recovery anchor"),
        ("logical_root", "f" * 64, "authenticated recovery anchor"),
        ("owner_root", "f" * 64, "authenticated recovery anchor"),
    ),
)
def test_assignment_validator_rejects_tampered_scalar_fields(
    field: str,
    value: object,
    message: str,
) -> None:
    expectations = make_expectations()
    original = worker_recovery_assignment(
        _head(expectations, _genesis(expectations)),
        expectations,
        rank=1,
    )
    tampered = copy(original)
    object.__setattr__(tampered, field, value)

    with pytest.raises(CheckpointRecoveryError, match=message):
        validate_worker_recovery_assignment(
            tampered,
            expectations,
            anchor=coordinator_recovery_anchor(original),
            expected_rank=1,
            expected_world_size=4,
        )


def test_assignment_validator_rejects_model_and_owned_state_tampering() -> None:
    expectations = make_expectations()
    original = worker_recovery_assignment(
        _head(expectations, _genesis(expectations)),
        expectations,
        rank=0,
    )
    damaged_model = copy(original)
    first_model = original.model_chunks[0]
    changed_payload = bytes([first_model.payload[0] ^ 1]) + first_model.payload[1:]
    object.__setattr__(
        damaged_model,
        "model_chunks",
        (replace(first_model, payload=changed_payload), *original.model_chunks[1:]),
    )
    with pytest.raises(CheckpointRecoveryError, match=r"parameter differs|roots do not match"):
        validate_worker_recovery_assignment(
            damaged_model,
            expectations,
            anchor=coordinator_recovery_anchor(original),
            expected_rank=0,
            expected_world_size=4,
        )

    damaged_state = copy(original)
    first_state = original.owned_states[0]
    object.__setattr__(
        damaged_state,
        "owned_states",
        (replace(first_state, step=first_state.step + 1), *original.owned_states[1:]),
    )
    with pytest.raises(CheckpointRecoveryError, match="step does not match"):
        validate_worker_recovery_assignment(
            damaged_state,
            expectations,
            anchor=coordinator_recovery_anchor(original),
            expected_rank=0,
            expected_world_size=4,
        )


def test_authenticated_anchor_rejects_coherent_partial_state_and_source_tampering() -> None:
    expectations = make_expectations()
    original = worker_recovery_assignment(
        _head(expectations, _genesis(expectations)),
        expectations,
        rank=0,
    )
    anchor = coordinator_recovery_anchor(original)
    registry = StateRootRegistry(model_spec=ModelSpec(), chunk_elements=DEFAULT_CHUNK_ELEMENTS)

    changed_moments = copy(original)
    first = original.owned_states[0]
    changed_first = replace(first, first_moment=b"\x00" * len(first.first_moment))
    changed_states = (changed_first, *original.owned_states[1:])
    changed_owner_root = owner_state_root(
        changed_states,
        registry,
        expectations.optimizer,
        world_size=4,
        rank=0,
        expected_step=original.global_step,
    )
    object.__setattr__(changed_moments, "owned_states", changed_states)
    object.__setattr__(changed_moments, "owner_root", changed_owner_root)
    with pytest.raises(CheckpointRecoveryError, match="authenticated recovery anchor"):
        validate_worker_recovery_assignment(
            changed_moments,
            expectations,
            anchor=anchor,
            expected_rank=0,
            expected_world_size=4,
        )

    changed_model = copy(original)
    ordinal = 10
    prior = original.model_chunks[ordinal]
    replacement_payload = b"\x00\x00\x80?" * (len(prior.payload) // 4)
    replacement = replace(prior, payload=replacement_payload)
    model_chunks = (
        *original.model_chunks[:ordinal],
        replacement,
        *original.model_chunks[ordinal + 1 :],
    )
    model_root = model_state_root_from_chunks(model_chunks, registry)
    training_root = training_state_root_from_roots(
        model_root,
        original.optimizer_root,
        registry,
    )
    logical_root = logical_run_state_root(
        run_id=expectations.run_id,
        config_sha256=expectations.config_sha256,
        dataset_sha256=expectations.dataset_sha256,
        model_schema_sha256=registry.model_schema_sha256,
        global_step=original.global_step,
        next_cursor_sha256=step_cursor_sha256(
            epoch=original.next_cursor.epoch,
            batch=original.next_cursor.batch,
        ),
        model_root=model_root,
        optimizer_root=original.optimizer_root,
    )
    object.__setattr__(changed_model, "model_chunks", model_chunks)
    object.__setattr__(changed_model, "model_root", model_root)
    object.__setattr__(changed_model, "training_root", training_root)
    object.__setattr__(changed_model, "logical_root", logical_root)
    with pytest.raises(CheckpointRecoveryError, match="authenticated recovery anchor"):
        validate_worker_recovery_assignment(
            changed_model,
            expectations,
            anchor=anchor,
            expected_rank=0,
            expected_world_size=4,
        )

    changed_source = copy(original)
    object.__setattr__(changed_source, "source_generation", 999)
    object.__setattr__(changed_source, "source_commit_sha256", "e" * 64)
    object.__setattr__(changed_source, "source_manifest_sha256", "f" * 64)
    with pytest.raises(CheckpointRecoveryError, match="authenticated recovery anchor"):
        validate_worker_recovery_assignment(
            changed_source,
            expectations,
            anchor=anchor,
            expected_rank=0,
            expected_world_size=4,
        )


def test_public_assignment_validation_normalizes_malformed_payload_failures() -> None:
    expectations = make_expectations()
    original = worker_recovery_assignment(
        _head(expectations, _genesis(expectations)),
        expectations,
        rank=0,
    )
    anchor = coordinator_recovery_anchor(original)

    truncated = copy(original)
    tenth = original.model_chunks[10]
    object.__setattr__(
        truncated,
        "model_chunks",
        (
            *original.model_chunks[:10],
            replace(tenth, payload=tenth.payload[:-4]),
            *original.model_chunks[11:],
        ),
    )
    with pytest.raises(CheckpointRecoveryError, match="validation failed"):
        validate_worker_recovery_assignment(
            truncated,
            expectations,
            anchor=anchor,
            expected_rank=0,
            expected_world_size=4,
        )

    nonfinite = copy(original)
    first = original.owned_states[0]
    nan_moment = struct.pack("<I", 0x7FC00000) + first.first_moment[4:]
    object.__setattr__(
        nonfinite,
        "owned_states",
        (replace(first, first_moment=nan_moment), *original.owned_states[1:]),
    )
    with pytest.raises(CheckpointRecoveryError, match="validation failed"):
        validate_worker_recovery_assignment(
            nonfinite,
            expectations,
            anchor=anchor,
            expected_rank=0,
            expected_world_size=4,
        )


def test_assignment_copy_guards_reject_wrong_containers_counts_and_members() -> None:
    expectations = make_expectations()
    original = worker_recovery_assignment(
        _head(expectations, _genesis(expectations)),
        expectations,
        rank=0,
    )
    anchor = coordinator_recovery_anchor(original)

    cases = (
        ("model_chunks", original.model_chunks[:-1], "bounded registry"),
        (
            "model_chunks",
            (*original.model_chunks[:-1], object()),
            "independently copied",
        ),
        ("owned_states", original.owned_states[:-1], "expected chunk range"),
        (
            "owned_states",
            (*original.owned_states[:-1], object()),
            "independently copied",
        ),
    )
    for field, value, message in cases:
        damaged = copy(original)
        object.__setattr__(damaged, field, value)
        with pytest.raises(CheckpointRecoveryError, match=message):
            validate_worker_recovery_assignment(
                damaged,
                expectations,
                anchor=anchor,
                expected_rank=0,
                expected_world_size=4,
            )

    class PayloadSubclass(ChunkPayload):
        pass

    subclassed = copy(original)
    last = original.model_chunks[-1]
    object.__setattr__(
        subclassed,
        "model_chunks",
        (*original.model_chunks[:-1], PayloadSubclass(last.chunk_id, last.payload)),
    )
    with pytest.raises(CheckpointRecoveryError, match="exact ChunkPayload"):
        validate_worker_recovery_assignment(
            subclassed,
            expectations,
            anchor=anchor,
            expected_rank=0,
            expected_world_size=4,
        )


def test_assignment_cursor_and_order_guards_fail_closed_against_matching_anchor_metadata() -> None:
    expectations = make_expectations()
    original = worker_recovery_assignment(
        _head(expectations, _genesis(expectations)),
        expectations,
        rank=0,
    )
    original_anchor = coordinator_recovery_anchor(original)

    invalid_cursor = copy(original)
    object.__setattr__(invalid_cursor, "next_cursor", LedgerCursor(0, 99))
    invalid_cursor_anchor = replace(
        original_anchor,
        next_cursor_sha256=step_cursor_sha256(epoch=0, batch=99),
    )
    with pytest.raises(CheckpointRecoveryError, match="trusted ledger"):
        validate_worker_recovery_assignment(
            invalid_cursor,
            expectations,
            anchor=invalid_cursor_anchor,
            expected_rank=0,
            expected_world_size=4,
        )

    wrong_step_cursor = copy(original)
    object.__setattr__(wrong_step_cursor, "next_cursor", LedgerCursor(1, 0))
    wrong_step_anchor = replace(
        original_anchor,
        next_cursor_sha256=step_cursor_sha256(epoch=1, batch=0),
    )
    with pytest.raises(CheckpointRecoveryError, match="next-work cursor"):
        validate_worker_recovery_assignment(
            wrong_step_cursor,
            expectations,
            anchor=wrong_step_anchor,
            expected_rank=0,
            expected_world_size=4,
        )

    reordered = copy(original)
    object.__setattr__(
        reordered,
        "owned_states",
        (original.owned_states[1], original.owned_states[0], *original.owned_states[2:]),
    )
    with pytest.raises(CheckpointRecoveryError, match="registry order"):
        validate_worker_recovery_assignment(
            reordered,
            expectations,
            anchor=original_anchor,
            expected_rank=0,
            expected_world_size=4,
        )


def test_public_recovery_boundaries_normalize_bad_expectations_anchor_and_assignment_types() -> (
    None
):
    expectations = make_expectations()
    original = worker_recovery_assignment(
        _head(expectations, _genesis(expectations)),
        expectations,
        rank=0,
    )
    anchor = coordinator_recovery_anchor(original)

    with pytest.raises(CheckpointRecoveryError, match="expectations"):
        validate_worker_recovery_assignment(
            original,
            cast(CheckpointExpectations, object()),
            anchor=anchor,
            expected_rank=0,
            expected_world_size=4,
        )
    with pytest.raises(CheckpointRecoveryError, match="exact WorkerRecoveryAnchor"):
        validate_worker_recovery_assignment(
            original,
            expectations,
            anchor=cast(WorkerRecoveryAnchor, object()),
            expected_rank=0,
            expected_world_size=4,
        )
    malformed_root = copy(original)
    object.__setattr__(malformed_root, "model_root", object())
    with pytest.raises(CheckpointRecoveryError, match="authenticated recovery anchor"):
        validate_worker_recovery_assignment(
            malformed_root,
            expectations,
            anchor=anchor,
            expected_rank=0,
            expected_world_size=4,
        )
    with pytest.raises(CheckpointRecoveryError, match="not factory-verified"):
        coordinator_recovery_anchor(object.__new__(WorkerRecoveryAssignment))


def test_recovery_anchor_is_an_exact_closed_authenticated_metadata_record() -> None:
    expectations = make_expectations()
    assignment = worker_recovery_assignment(
        _head(expectations, _genesis(expectations)),
        expectations,
        rank=0,
    )
    anchor = coordinator_recovery_anchor(assignment)

    assert type(anchor) is WorkerRecoveryAnchor
    assert anchor.source_commit_sha256 == assignment.source_commit_sha256
    assert anchor.owner_root == assignment.owner_root
    with pytest.raises(CheckpointRecoveryError, match="plain integer"):
        replace(anchor, world_size=True)

    class AnchorSubclass(WorkerRecoveryAnchor):
        pass

    with pytest.raises(CheckpointRecoveryError, match="exact WorkerRecoveryAnchor"):
        AnchorSubclass(
            source_generation=anchor.source_generation,
            source_commit_sha256=anchor.source_commit_sha256,
            source_manifest_sha256=anchor.source_manifest_sha256,
            rank=anchor.rank,
            world_size=anchor.world_size,
            global_step=anchor.global_step,
            next_cursor_sha256=anchor.next_cursor_sha256,
            model_root=anchor.model_root,
            optimizer_root=anchor.optimizer_root,
            training_root=anchor.training_root,
            logical_root=anchor.logical_root,
            owner_root=anchor.owner_root,
        )


def test_assignment_and_head_factory_guards_reject_unsealed_or_wrong_expectations() -> None:
    expectations = make_expectations()
    genesis = _genesis(expectations)
    head = _head(expectations, genesis)
    assignment = worker_recovery_assignment(head, expectations, rank=0)

    with pytest.raises(TypeError, match="factory-created"):
        WorkerRecoveryAssignment()
    with pytest.raises(CheckpointRecoveryError, match="not factory-verified"):
        validate_worker_recovery_assignment(
            object.__new__(WorkerRecoveryAssignment),
            expectations,
            anchor=coordinator_recovery_anchor(assignment),
            expected_rank=0,
            expected_world_size=4,
        )
    other = replace(expectations, run_id="f" * 64)
    with pytest.raises(CheckpointRecoveryError, match="does not match expectations"):
        validate_worker_recovery_assignment(
            assignment,
            other,
            anchor=coordinator_recovery_anchor(assignment),
            expected_rank=0,
            expected_world_size=4,
        )
    reshard = _offline_three(expectations, genesis)
    recovered_reshard = _head(expectations, genesis, reshard)
    stale = copy(recovered_reshard)
    object.__setattr__(stale, "head", recovered_reshard.chain[0])
    with pytest.raises(CheckpointRecoveryError, match="head could not be revalidated"):
        worker_recovery_assignments(stale, expectations)


@pytest.mark.parametrize("rank", (True, -1, 4, 12, 13))
def test_single_assignment_rejects_invalid_or_out_of_topology_rank(rank: object) -> None:
    expectations = make_expectations()
    head = _head(expectations, _genesis(expectations))

    with pytest.raises(CheckpointRecoveryError, match=r"plain integer|outside"):
        worker_recovery_assignment(head, expectations, rank=cast(int, rank))


@pytest.mark.parametrize(
    ("expected_rank", "expected_world_size"),
    ((True, 4), (0, True), (-1, 4), (4, 4), (0, 0), (0, 13)),
)
def test_local_validator_rejects_invalid_expected_topology(
    expected_rank: object,
    expected_world_size: object,
) -> None:
    expectations = make_expectations()
    assignment = worker_recovery_assignment(
        _head(expectations, _genesis(expectations)),
        expectations,
        rank=0,
    )

    with pytest.raises(CheckpointRecoveryError, match="plain integer"):
        validate_worker_recovery_assignment(
            assignment,
            expectations,
            anchor=coordinator_recovery_anchor(assignment),
            expected_rank=cast(int, expected_rank),
            expected_world_size=cast(int, expected_world_size),
        )


def test_semantically_identical_heads_produce_identical_assignments() -> None:
    first_expectations = make_expectations()
    first = worker_recovery_assignments(
        _head(first_expectations, _genesis(first_expectations)),
        first_expectations,
    )
    second_expectations = make_expectations()
    second = worker_recovery_assignments(
        _head(second_expectations, _genesis(second_expectations)),
        second_expectations,
    )

    assert first == second


def test_training_root_from_roots_matches_manifest_and_rejects_bad_inputs() -> None:
    expectations = make_expectations()
    head = _head(expectations, _genesis(expectations))
    registry = StateRootRegistry(model_spec=ModelSpec(), chunk_elements=DEFAULT_CHUNK_ELEMENTS)

    assert (
        training_state_root_from_roots(
            head.manifest.roots.model_state_sha256,
            head.manifest.roots.optimizer_state_sha256,
            registry,
        )
        == head.manifest.roots.training_state_sha256
    )
    with pytest.raises(ValueError, match="model_root"):
        training_state_root_from_roots("F" * 64, "0" * 64, registry)
    with pytest.raises(ValueError, match="registry"):
        training_state_root_from_roots(
            "0" * 64,
            "1" * 64,
            cast(StateRootRegistry, object()),
        )


def test_checkpoint_recovery_import_is_torch_free_under_python_no_site() -> None:
    repository = Path(__file__).resolve().parents[1]
    environment = os.environ.copy()
    environment["PYTHONPATH"] = os.fspath(repository / "src")
    script = """
import builtins
import sys
real_import = builtins.__import__
def guarded(name, globals=None, locals=None, fromlist=(), level=0):
    if name == "torch" or name.startswith("torch."):
        raise AssertionError("checkpoint recovery imported torch")
    return real_import(name, globals, locals, fromlist, level)
builtins.__import__ = guarded
import shardlift.checkpoint_recovery
assert "torch" not in sys.modules
"""
    completed = subprocess.run(
        [sys.executable, "-S", "-c", script],
        cwd=repository,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
        timeout=20.0,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr


def test_assignment_contains_no_foreign_optimizer_state() -> None:
    expectations = make_expectations()
    head = _head(expectations, _genesis(expectations))
    assignment = worker_recovery_assignment(head, expectations, rank=2)
    all_states = head.object_state.optimizer_states

    assert assignment.owned_states == all_states[14:21]
    assert not set(state.chunk_id for state in assignment.owned_states) & set(
        state.chunk_id for state in (*all_states[:14], *all_states[21:])
    )


def test_complete_head_object_state_remains_unchanged_by_assignment_building() -> None:
    expectations = make_expectations()
    head = _head(expectations, _genesis(expectations))
    before = ManifestObjectState(
        model_chunks=tuple(
            ChunkPayload(chunk.chunk_id, chunk.payload) for chunk in head.object_state.model_chunks
        ),
        optimizer_states=tuple(
            TensorAdamWChunkState(
                state.chunk_id,
                state.parameter,
                state.first_moment,
                state.second_moment,
                state.step,
            )
            for state in head.object_state.optimizer_states
        ),
    )

    worker_recovery_assignments(head, expectations)

    assert head.object_state == before
