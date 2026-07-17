from __future__ import annotations

import os
import struct
import subprocess
import sys
from collections.abc import Sequence
from copy import copy
from dataclasses import replace
from pathlib import Path
from typing import cast

import pytest

import shardlift.checkpoint_authority as checkpoint_authority
from shardlift.adamw import AdamWHyperparameters
from shardlift.checkpoint_authority import (
    CheckpointCandidate,
    CheckpointCorruptionError,
    CheckpointExpectationError,
    CheckpointExpectations,
    EmptyAuthority,
    MissingCheckpoint,
    PointerStatus,
    RecoveryInputSnapshot,
    RollbackAnchors,
    RollbackDetected,
    SelectedAuthority,
    VerifiedCheckpointHead,
    VerifiedCommitNode,
    VerifiedManifest,
    finalize_recovery,
    select_authority,
    validate_candidate_manifest,
    validate_recovery_inputs,
    validate_verified_checkpoint_head,
    verify_commit_node,
    verify_manifest,
)
from shardlift.checkpoint_schema import (
    CheckpointCommit,
    CheckpointManifest,
    CheckpointOperation,
    DataCursorRecord,
    LatestPointer,
    ManifestChunk,
    ManifestLineage,
    ManifestObjectState,
    ManifestRoots,
    ManifestTopology,
    ObjectKind,
    TensorObject,
    TensorObjectHeader,
    commit_sha256,
    encode_latest,
    manifest_sha256,
    object_sha256,
    validate_manifest_objects,
)
from shardlift.ledger import DataLedger, LedgerCursor, step_cursor_sha256
from shardlift.model_spec import ModelSpec
from shardlift.runtime_policy import FROZEN_RUNTIME_POLICY, RuntimePolicy
from shardlift.state_roots import (
    ChunkPayload,
    StateRootRegistry,
    TensorAdamWChunkState,
    logical_run_state_root,
    model_state_root_from_chunks,
    optimizer_state_root,
    training_state_root_from_payloads,
)

RUN_ID = "0" * 64
CONFIG_SHA256 = "1" * 64
DATASET_SHA256 = "2" * 64


def _ledger(*, run_seed: int = 1) -> DataLedger:
    return DataLedger(
        tuple(range(192)),
        run_seed=run_seed,
        config_sha256=CONFIG_SHA256,
        dataset_sha256=DATASET_SHA256,
    )


def _expectations(*, run_seed: int = 1) -> CheckpointExpectations:
    return CheckpointExpectations(
        run_id=RUN_ID,
        config_sha256=CONFIG_SHA256,
        dataset_sha256=DATASET_SHA256,
        ledger=_ledger(run_seed=run_seed),
    )


def _payload(value: float, count: int) -> bytes:
    return struct.pack("<f", value) * count


def _candidate(
    expectations: CheckpointExpectations,
    *,
    generation: int,
    cursor: LedgerCursor,
    target_world_size: int = 4,
    parameter_value: float = 0.25,
    first_moment_value: float = 0.0,
    second_moment_value: float = 0.0,
    parent: CheckpointCandidate | None = None,
    parent_commit_sha256: str | None = None,
    parent_manifest_sha256: str | None = None,
    source_world_size: int | None = None,
    optimizer: AdamWHyperparameters | None = None,
    roots_override: ManifestRoots | None = None,
) -> CheckpointCandidate:
    selected_optimizer = AdamWHyperparameters() if optimizer is None else optimizer
    registry = StateRootRegistry(model_spec=expectations.model_spec, chunk_elements=4096)
    model_chunks: list[ChunkPayload] = []
    states: list[TensorAdamWChunkState] = []
    global_step = cursor.epoch * expectations.ledger.batches_per_epoch + cursor.batch
    for chunk in registry.chunks:
        count = chunk.element_end - chunk.element_start
        parameter = _payload(parameter_value, count)
        first_moment = _payload(first_moment_value, count)
        second_moment = _payload(second_moment_value, count)
        model_chunks.append(ChunkPayload(chunk.chunk_id, parameter))
        states.append(
            TensorAdamWChunkState(
                chunk.chunk_id,
                parameter,
                first_moment,
                second_moment,
                global_step,
            )
        )
    frozen_chunks = tuple(model_chunks)
    frozen_states = tuple(states)
    model_root = model_state_root_from_chunks(frozen_chunks, registry)
    optimizer_root = optimizer_state_root(frozen_states, registry, selected_optimizer)
    training_root = training_state_root_from_payloads(
        frozen_chunks,
        frozen_states,
        registry,
        selected_optimizer,
    )
    logical_root = logical_run_state_root(
        run_id=expectations.run_id,
        config_sha256=expectations.config_sha256,
        dataset_sha256=expectations.dataset_sha256,
        model_schema_sha256=registry.model_schema_sha256,
        global_step=global_step,
        next_cursor_sha256=step_cursor_sha256(epoch=cursor.epoch, batch=cursor.batch),
        model_root=model_root,
        optimizer_root=optimizer_root,
    )
    roots = (
        ManifestRoots(
            model_state_sha256=model_root,
            optimizer_state_sha256=optimizer_root,
            training_state_sha256=training_root,
            logical_state_sha256=logical_root,
        )
        if roots_override is None
        else roots_override
    )

    objects: list[TensorObject] = []
    manifest_chunks: list[ManifestChunk] = []
    for chunk, state in zip(registry.chunks, frozen_states, strict=True):
        triple: list[TensorObject] = []
        raw_objects: tuple[tuple[ObjectKind, bytes], ...] = (
            ("parameter", state.parameter),
            ("first_moment", state.first_moment),
            ("second_moment", state.second_moment),
        )
        for kind, raw in raw_objects:
            triple.append(
                TensorObject(
                    header=TensorObjectHeader.for_chunk(
                        object_kind=kind,
                        run_id=expectations.run_id,
                        generation=generation,
                        global_step=global_step,
                        config_sha256=expectations.config_sha256,
                        dataset_sha256=expectations.dataset_sha256,
                        model_schema_sha256=registry.model_schema_sha256,
                        chunk=chunk,
                    ),
                    payload=raw,
                )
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

    selected_parent_commit: str | None
    selected_parent_manifest: str | None
    selected_source_world: int | None
    if parent is not None:
        selected_parent_commit = commit_sha256(parent.commit)
        selected_parent_manifest = manifest_sha256(parent.manifest)
        selected_source_world = parent.manifest.topology.world_size
    else:
        selected_parent_commit = parent_commit_sha256
        selected_parent_manifest = parent_manifest_sha256
        selected_source_world = source_world_size
    operation_name: CheckpointOperation = (
        "snapshot"
        if generation == 0
        else "offline_reshard"
        if cursor == (parent.manifest.data_cursor.cursor if parent is not None else None)
        and target_world_size
        != (parent.manifest.topology.world_size if parent is not None else selected_source_world)
        else "training_checkpoint"
    )
    manifest = CheckpointManifest(
        run_id=expectations.run_id,
        generation=generation,
        parent_manifest_sha256=selected_parent_manifest,
        config_sha256=expectations.config_sha256,
        dataset_sha256=expectations.dataset_sha256,
        model_schema_sha256=registry.model_schema_sha256,
        chunk_schema_version=1,
        chunk_elements=4096,
        global_step=global_step,
        data_cursor=DataCursorRecord.from_ledger(expectations.ledger, cursor),
        optimizer=selected_optimizer,
        roots=roots,
        runtime_state=FROZEN_RUNTIME_POLICY,
        topology=ManifestTopology(world_size=target_world_size),
        lineage=ManifestLineage(
            operation=operation_name,
            source_world_size=selected_source_world,
            target_world_size=target_world_size,
        ),
        chunks=tuple(manifest_chunks),
    )
    commit = CheckpointCommit(
        run_id=expectations.run_id,
        generation=generation,
        parent_commit_sha256=selected_parent_commit,
        parent_manifest_sha256=selected_parent_manifest,
        manifest_sha256=manifest_sha256(manifest),
        state_root_sha256=manifest.roots.logical_state_sha256,
    )
    return CheckpointCandidate(commit=commit, manifest=manifest, objects=tuple(objects))


def _chain(
    expectations: CheckpointExpectations,
) -> tuple[CheckpointCandidate, CheckpointCandidate, CheckpointCandidate]:
    genesis = _candidate(
        expectations,
        generation=0,
        cursor=LedgerCursor(0, 0),
        target_world_size=4,
        parameter_value=0.1,
    )
    first = _candidate(
        expectations,
        generation=1,
        cursor=LedgerCursor(0, 1),
        target_world_size=4,
        parameter_value=0.2,
        parent=genesis,
    )
    second = _candidate(
        expectations,
        generation=2,
        cursor=LedgerCursor(1, 0),
        target_world_size=4,
        parameter_value=0.3,
        parent=first,
    )
    return genesis, first, second


def _latest(candidate: CheckpointCandidate) -> LatestPointer:
    return LatestPointer(
        run_id=candidate.commit.run_id,
        generation=candidate.commit.generation,
        commit_sha256=commit_sha256(candidate.commit),
        manifest_sha256=manifest_sha256(candidate.manifest),
    )


def _raw_state(
    manifest: CheckpointManifest, objects: Sequence[TensorObject]
) -> ManifestObjectState:
    frozen = tuple(objects)
    model_chunks: list[ChunkPayload] = []
    states: list[TensorAdamWChunkState] = []
    for index, chunk in enumerate(manifest.chunks):
        parameter, first_moment, second_moment = frozen[index * 3 : index * 3 + 3]
        model_chunks.append(ChunkPayload(chunk.chunk_id, parameter.payload))
        states.append(
            TensorAdamWChunkState(
                chunk.chunk_id,
                parameter.payload,
                first_moment.payload,
                second_moment.payload,
                manifest.global_step,
            )
        )
    return ManifestObjectState(model_chunks=tuple(model_chunks), optimizer_states=tuple(states))


VerifiedAuthorityCase = tuple[
    CheckpointExpectations,
    tuple[CheckpointCandidate, CheckpointCandidate, CheckpointCandidate],
    SelectedAuthority,
]


@pytest.fixture(scope="module")
def verified_authority_case() -> VerifiedAuthorityCase:
    expectations = _expectations()
    candidates = _chain(expectations)
    authority = select_authority(candidates, expectations)
    assert type(authority) is SelectedAuthority
    return expectations, candidates, authority


def test_expectations_and_manifest_are_bound_to_exact_ledger_and_default_adamw(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    expected = _expectations(run_seed=1)
    alternate_ledger_candidate = _candidate(
        _expectations(run_seed=2),
        generation=0,
        cursor=LedgerCursor(0, 0),
    )
    with pytest.raises(CheckpointCorruptionError, match="expected ledger"):
        verify_manifest(
            alternate_ledger_candidate.manifest,
            alternate_ledger_candidate.objects,
            expected,
        )

    alternate_adamw = AdamWHyperparameters(weight_decay=0.0)
    with pytest.raises(CheckpointExpectationError, match=r"default v0\.1 AdamW"):
        CheckpointExpectations(
            run_id=RUN_ID,
            config_sha256=CONFIG_SHA256,
            dataset_sha256=DATASET_SHA256,
            ledger=_ledger(),
            optimizer=alternate_adamw,
        )
    alternate_optimizer_candidate = _candidate(
        expected,
        generation=0,
        cursor=LedgerCursor(0, 0),
        optimizer=alternate_adamw,
    )

    def forbidden(*args: object, **kwargs: object) -> ManifestObjectState:
        raise AssertionError("objects were reached before expectation mismatch")

    monkeypatch.setattr(checkpoint_authority, "validate_manifest_objects", forbidden)
    with pytest.raises(CheckpointCorruptionError, match="optimizer"):
        verify_manifest(
            alternate_optimizer_candidate.manifest,
            alternate_optimizer_candidate.objects,
            expected,
        )

    equivalent_runtime = CheckpointExpectations(
        run_id=RUN_ID,
        config_sha256=CONFIG_SHA256,
        dataset_sha256=DATASET_SHA256,
        ledger=_ledger(),
        runtime_policy=RuntimePolicy(),
    )
    assert equivalent_runtime.runtime_policy == FROZEN_RUNTIME_POLICY


def test_verified_manifest_is_factory_only_and_commit_requires_object_proof() -> None:
    expectations = _expectations()
    genesis, first, _ = _chain(expectations)
    with pytest.raises(TypeError, match="verify_manifest"):
        VerifiedManifest()
    forged = object.__new__(VerifiedManifest)
    with pytest.raises(CheckpointCorruptionError, match="factory-verified"):
        verify_commit_node(genesis.commit, forged)
    neutral_state = ManifestObjectState(model_chunks=(), optimizer_states=())
    with pytest.raises(CheckpointCorruptionError, match="factory-verified"):
        verify_commit_node(genesis.commit, cast(VerifiedManifest, neutral_state))

    verified_genesis = verify_manifest(genesis.manifest, genesis.objects, expectations)
    genesis_node = verify_commit_node(genesis.commit, verified_genesis)
    verified_first = verify_manifest(first.manifest, first.objects, expectations)
    with pytest.raises(CheckpointCorruptionError, match="requires verified parent"):
        verify_commit_node(first.commit, verified_first)
    assert verify_commit_node(first.commit, verified_first, parent=genesis_node).generation == 1


def test_select_authority_snapshots_unordered_input_and_builds_one_chain() -> None:
    expectations = _expectations()
    genesis, first, second = _chain(expectations)
    mutable_candidates = [second, genesis, first]
    authority = select_authority(mutable_candidates, expectations)
    mutable_candidates.clear()
    assert type(authority) is SelectedAuthority
    assert tuple(node.generation for node in authority.chain) == (0, 1, 2)
    assert authority.head.commit_sha256 == commit_sha256(second.commit)


def test_graph_rejects_missing_parent_duplicate_and_fork() -> None:
    expectations = _expectations()
    genesis, first, second = _chain(expectations)
    with pytest.raises(CheckpointCorruptionError, match="missing parent"):
        select_authority((genesis, second), expectations)
    with pytest.raises(CheckpointCorruptionError, match="duplicate supplied commit"):
        select_authority((genesis, genesis), expectations)

    fork = _candidate(
        expectations,
        generation=1,
        cursor=LedgerCursor(0, 1),
        target_world_size=4,
        parameter_value=0.9,
        parent=genesis,
    )
    with pytest.raises(CheckpointCorruptionError):
        select_authority((genesis, first, fork), expectations)

    jumped = _candidate(
        expectations,
        generation=2,
        cursor=LedgerCursor(1, 0),
        target_world_size=4,
        parameter_value=0.7,
        parent=genesis,
    )
    with pytest.raises(CheckpointCorruptionError, match="increment by one"):
        select_authority((genesis, jumped), expectations)


def test_parent_manifest_mismatch_and_corrupt_newest_never_fall_back() -> None:
    expectations = _expectations()
    genesis, first, second = _chain(expectations)
    mismatched_manifest = replace(first.manifest, parent_manifest_sha256="f" * 64)
    mismatched_commit = replace(
        first.commit,
        parent_manifest_sha256="f" * 64,
        manifest_sha256=manifest_sha256(mismatched_manifest),
    )
    mismatched = CheckpointCandidate(
        commit=mismatched_commit,
        manifest=mismatched_manifest,
        objects=first.objects,
    )
    with pytest.raises(CheckpointCorruptionError, match="parent transition"):
        select_authority((genesis, mismatched), expectations)

    changed_payload = struct.pack("<f", 0.4) + second.objects[0].payload[4:]
    corrupt_object = replace(second.objects[0], payload=changed_payload)
    corrupt_second = CheckpointCandidate(
        commit=second.commit,
        manifest=second.manifest,
        objects=(corrupt_object, *second.objects[1:]),
    )
    with pytest.raises(CheckpointCorruptionError, match="objects failed"):
        select_authority((genesis, first, corrupt_second), expectations)


def test_graph_cycle_is_rejected_even_with_one_genesis(monkeypatch: pytest.MonkeyPatch) -> None:
    expectations = _expectations()
    genesis = _candidate(
        expectations,
        generation=0,
        cursor=LedgerCursor(0, 0),
    )
    first_digest = "a" * 64
    second_digest = "b" * 64
    first = _candidate(
        expectations,
        generation=1,
        cursor=LedgerCursor(0, 1),
        parent_commit_sha256=second_digest,
        parent_manifest_sha256="c" * 64,
        source_world_size=4,
    )
    second = _candidate(
        expectations,
        generation=2,
        cursor=LedgerCursor(1, 0),
        parent_commit_sha256=first_digest,
        parent_manifest_sha256="d" * 64,
        source_world_size=4,
    )
    real_digest = commit_sha256

    def cycle_digest(commit: CheckpointCommit) -> str:
        if commit is first.commit:
            return first_digest
        if commit is second.commit:
            return second_digest
        return real_digest(commit)

    monkeypatch.setattr(checkpoint_authority, "commit_sha256", cycle_digest)
    with pytest.raises(CheckpointCorruptionError, match="cycle"):
        select_authority((genesis, first, second), expectations)


def test_scan_limit_is_enforced_before_candidate_verification(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    expectations = _expectations()
    genesis, first, _ = _chain(expectations)
    monkeypatch.setattr(checkpoint_authority, "MAX_AUTHORITY_GENERATIONS", 1)
    with pytest.raises(CheckpointCorruptionError, match="65,536"):
        select_authority((genesis, first), expectations)


def test_rollback_anchors_are_conjunctive_and_anchor_empty_including_zero() -> None:
    expectations = _expectations()
    genesis, first, second = _chain(expectations)
    with pytest.raises(RollbackDetected, match="empty"):
        select_authority((), expectations, RollbackAnchors(minimum_generation=0))

    authority = select_authority(
        (second, genesis, first),
        expectations,
        RollbackAnchors(
            minimum_generation=2,
            required_ancestor_commit_sha256=commit_sha256(genesis.commit),
        ),
    )
    assert type(authority) is SelectedAuthority
    with pytest.raises(RollbackDetected, match="minimum_generation"):
        select_authority(
            (genesis, first, second),
            expectations,
            RollbackAnchors(minimum_generation=3),
        )
    with pytest.raises(RollbackDetected, match="ancestor"):
        select_authority(
            (genesis, first, second),
            expectations,
            RollbackAnchors(required_ancestor_commit_sha256="f" * 64),
        )


def test_finalize_reapplies_retained_anchors_after_same_expectations_chain_swap(
    verified_authority_case: VerifiedAuthorityCase,
) -> None:
    expectations, (genesis, first, second), _ = verified_authority_case
    anchored = select_authority(
        (genesis, first, second),
        expectations,
        RollbackAnchors(minimum_generation=2),
    )
    shorter = select_authority((genesis, first), expectations)
    assert type(anchored) is SelectedAuthority
    assert type(shorter) is SelectedAuthority
    object.__setattr__(anchored, "chain", shorter.chain)
    object.__setattr__(anchored, "head", shorter.head)

    with pytest.raises(RollbackDetected, match="minimum_generation"):
        finalize_recovery(anchored, None)


def test_selected_authority_retains_an_independent_caller_anchor_snapshot(
    verified_authority_case: VerifiedAuthorityCase,
) -> None:
    expectations, (genesis, first, second), _ = verified_authority_case
    caller_anchors = RollbackAnchors(
        minimum_generation=2,
        required_ancestor_commit_sha256=commit_sha256(genesis.commit),
    )
    authority = select_authority(
        (genesis, first, second),
        expectations,
        caller_anchors,
    )
    assert type(authority) is SelectedAuthority
    object.__setattr__(caller_anchors, "minimum_generation", 3)
    object.__setattr__(caller_anchors, "required_ancestor_commit_sha256", "f" * 64)

    result = finalize_recovery(authority, None)
    assert type(result) is VerifiedCheckpointHead
    assert result.head.generation == 2


def test_validate_recovery_inputs_returns_factory_owned_independent_snapshots() -> None:
    expectations = _expectations()
    first_default = validate_recovery_inputs(expectations)
    second_default = validate_recovery_inputs(expectations)
    assert type(first_default) is RecoveryInputSnapshot
    assert type(first_default.expectations) is CheckpointExpectations
    assert type(first_default.anchors) is RollbackAnchors
    assert first_default.expectations is not expectations
    assert first_default.expectations.ledger is not expectations.ledger
    assert first_default.expectations.model_spec is not expectations.model_spec
    assert first_default.expectations.optimizer is not expectations.optimizer
    assert first_default.expectations.runtime_policy is not expectations.runtime_policy
    assert first_default.anchors == RollbackAnchors()
    assert first_default is not second_default
    assert first_default.expectations is not second_default.expectations
    assert first_default.anchors is not second_default.anchors
    with pytest.raises(TypeError, match="validate_recovery_inputs"):
        RecoveryInputSnapshot()

    caller_anchors = RollbackAnchors(
        minimum_generation=2,
        required_ancestor_commit_sha256="a" * 64,
    )
    snapshot = validate_recovery_inputs(expectations, caller_anchors)
    assert snapshot.anchors == caller_anchors
    assert snapshot.anchors is not caller_anchors

    object.__setattr__(caller_anchors, "minimum_generation", 3)
    object.__setattr__(caller_anchors, "required_ancestor_commit_sha256", "b" * 64)
    object.__setattr__(expectations, "run_id", "f" * 64)
    object.__setattr__(expectations.ledger, "_sample_ids", tuple(reversed(range(192))))
    object.__setattr__(expectations.runtime_policy, "intra_op_threads", 99)
    assert snapshot.anchors.minimum_generation == 2
    assert snapshot.anchors.required_ancestor_commit_sha256 == "a" * 64
    assert snapshot.expectations.run_id == RUN_ID
    assert snapshot.expectations.ledger.ledger_sha256 == _ledger().ledger_sha256
    assert snapshot.expectations.runtime_policy.intra_op_threads == 1


def test_select_authority_proof_is_independent_of_later_caller_mutation() -> None:
    expectations = _expectations()
    genesis, first, second = _chain(expectations)
    authority = select_authority((genesis, first, second), expectations)
    assert type(authority) is SelectedAuthority
    assert authority._expectations is not expectations
    assert authority.head.verified_manifest._expectations is authority._expectations

    object.__setattr__(expectations, "run_id", "f" * 64)
    object.__setattr__(expectations.ledger, "_ledger_sha256", "e" * 64)
    object.__setattr__(expectations.runtime_policy, "intra_op_threads", 99)

    result = finalize_recovery(authority, None)
    assert type(result) is VerifiedCheckpointHead
    assert result.head.generation == 2


def test_validate_recovery_inputs_rejects_source_tamper_during_snapshot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    expectations = _expectations()
    original_snapshot_anchors = checkpoint_authority._snapshot_anchors

    def tampering_snapshot(anchors: RollbackAnchors) -> RollbackAnchors:
        sample_ids = cast(
            tuple[int, ...],
            object.__getattribute__(expectations.ledger, "_sample_ids"),
        )
        object.__setattr__(expectations.ledger, "_sample_ids", tuple(reversed(sample_ids)))
        return original_snapshot_anchors(anchors)

    monkeypatch.setattr(checkpoint_authority, "_snapshot_anchors", tampering_snapshot)
    with pytest.raises(CheckpointExpectationError, match="changed"):
        validate_recovery_inputs(expectations)


def test_validate_recovery_inputs_rejects_a_semantically_different_aba_snapshot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    expectations = _expectations()
    original_snapshot_expectations = checkpoint_authority._snapshot_expectations

    def aba_snapshot(value: CheckpointExpectations) -> CheckpointExpectations:
        original_run_id = value.run_id
        object.__setattr__(value, "run_id", "f" * 64)
        try:
            return original_snapshot_expectations(value)
        finally:
            object.__setattr__(value, "run_id", original_run_id)

    monkeypatch.setattr(checkpoint_authority, "_snapshot_expectations", aba_snapshot)
    with pytest.raises(CheckpointExpectationError, match="changed while"):
        validate_recovery_inputs(expectations)


def test_validate_recovery_inputs_rejects_a_tampered_runtime_policy() -> None:
    expectations = _expectations()
    object.__setattr__(expectations.runtime_policy, "intra_op_threads", 99)

    with pytest.raises(CheckpointExpectationError, match="runtime_policy"):
        validate_recovery_inputs(expectations)


def test_validate_recovery_inputs_rejects_tampered_and_inexact_inputs() -> None:
    expectations = _expectations()
    object.__setattr__(expectations.ledger, "_ledger_sha256", "f" * 64)
    with pytest.raises(CheckpointExpectationError, match="identity changed"):
        validate_recovery_inputs(expectations)

    with pytest.raises(CheckpointExpectationError, match="expectations must be exact"):
        validate_recovery_inputs(cast(CheckpointExpectations, object()))

    damaged_anchors = RollbackAnchors()
    object.__setattr__(damaged_anchors, "minimum_generation", True)
    with pytest.raises(CheckpointExpectationError, match="plain integer"):
        validate_recovery_inputs(_expectations(), damaged_anchors)

    with pytest.raises(CheckpointExpectationError, match="anchors must be exact"):
        validate_recovery_inputs(_expectations(), cast(RollbackAnchors, object()))


def test_recovery_input_snapshot_rejects_unsealed_and_retyped_fields() -> None:
    unsealed = object.__new__(RecoveryInputSnapshot)
    with pytest.raises(CheckpointExpectationError, match="not factory-snapshotted"):
        checkpoint_authority._validate_recovery_input_snapshot(unsealed)

    invalid_expectations = copy(validate_recovery_inputs(_expectations()))
    object.__setattr__(invalid_expectations, "expectations", object())
    with pytest.raises(CheckpointExpectationError, match="expectations snapshot"):
        checkpoint_authority._validate_recovery_input_snapshot(invalid_expectations)

    invalid_anchors = copy(validate_recovery_inputs(_expectations()))
    object.__setattr__(invalid_anchors, "anchors", object())
    with pytest.raises(CheckpointExpectationError, match="anchor snapshot"):
        checkpoint_authority._validate_recovery_input_snapshot(invalid_anchors)


def test_authority_preflight_rejects_exact_type_and_semantic_mismatches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    expectations = _expectations()
    genesis = _candidate(expectations, generation=0, cursor=LedgerCursor(0, 0))

    with pytest.raises(CheckpointExpectationError, match="exact DataLedger"):
        checkpoint_authority._ledger_fingerprint(cast(DataLedger, object()))
    with pytest.raises(CheckpointCorruptionError, match="exact CheckpointCommit"):
        validate_candidate_manifest(
            cast(CheckpointCommit, object()),
            genesis.manifest,
            expectations,
        )

    monkeypatch.setattr(
        DataLedger,
        "decode_cursor",
        lambda self, encoded: cast(LedgerCursor, object()),
    )
    with pytest.raises(CheckpointCorruptionError, match="cursor changed"):
        validate_candidate_manifest(genesis.commit, genesis.manifest, expectations)


def test_candidate_manifest_preflight_checks_links_and_expectations_before_objects(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    expectations = _expectations()
    genesis = _candidate(
        expectations,
        generation=0,
        cursor=LedgerCursor(0, 0),
    )

    def forbidden(*args: object, **kwargs: object) -> ManifestObjectState:
        raise AssertionError("candidate preflight reached object verification")

    monkeypatch.setattr(checkpoint_authority, "validate_manifest_objects", forbidden)
    validate_candidate_manifest(
        genesis.commit,
        genesis.manifest,
        expectations,
    )

    bad_link = replace(genesis.commit, manifest_sha256="f" * 64)
    with pytest.raises(CheckpointCorruptionError, match="locally validated manifest"):
        validate_candidate_manifest(bad_link, genesis.manifest, expectations)

    wrong_run = CheckpointExpectations(
        run_id="9" * 64,
        config_sha256=CONFIG_SHA256,
        dataset_sha256=DATASET_SHA256,
        ledger=_ledger(),
    )
    with pytest.raises(CheckpointCorruptionError, match="commit run ID"):
        validate_candidate_manifest(genesis.commit, genesis.manifest, wrong_run)

    alternate_config = "3" * 64
    wrong_config = CheckpointExpectations(
        run_id=RUN_ID,
        config_sha256=alternate_config,
        dataset_sha256=DATASET_SHA256,
        ledger=DataLedger(
            tuple(range(192)),
            run_seed=1,
            config_sha256=alternate_config,
            dataset_sha256=DATASET_SHA256,
        ),
    )
    with pytest.raises(CheckpointCorruptionError, match="configuration"):
        validate_candidate_manifest(genesis.commit, genesis.manifest, wrong_config)

    wrong_ledger = _expectations(run_seed=2)
    with pytest.raises(CheckpointCorruptionError, match="expected ledger"):
        validate_candidate_manifest(genesis.commit, genesis.manifest, wrong_ledger)


def test_candidate_manifest_preflight_rejects_tampered_snapshot_expectations() -> None:
    expectations = _expectations()
    genesis = _candidate(
        expectations,
        generation=0,
        cursor=LedgerCursor(0, 0),
    )
    recovery_inputs = validate_recovery_inputs(expectations)
    object.__setattr__(recovery_inputs.expectations.ledger, "_ledger_sha256", "f" * 64)
    with pytest.raises(CheckpointExpectationError, match="identity changed"):
        validate_candidate_manifest(
            genesis.commit,
            genesis.manifest,
            recovery_inputs.expectations,
        )


def test_finalize_recovery_classifies_missing_current_stale_and_corrupt_latest() -> None:
    expectations = _expectations()
    genesis, first, second = _chain(expectations)
    authority = select_authority((first, second, genesis), expectations)
    assert type(authority) is SelectedAuthority

    missing = finalize_recovery(authority, None)
    assert type(missing) is VerifiedCheckpointHead
    assert missing.pointer_status is PointerStatus.MISSING
    current = finalize_recovery(authority, _latest(second))
    assert type(current) is VerifiedCheckpointHead
    assert current.pointer_status is PointerStatus.CURRENT
    stale = finalize_recovery(authority, _latest(genesis))
    assert type(stale) is VerifiedCheckpointHead
    assert stale.pointer_status is PointerStatus.STALE

    unknown = LatestPointer(
        run_id=RUN_ID,
        generation=2,
        commit_sha256="f" * 64,
        manifest_sha256=manifest_sha256(second.manifest),
    )
    with pytest.raises(CheckpointCorruptionError, match="no commit"):
        finalize_recovery(authority, unknown)
    mixed = LatestPointer(
        run_id=RUN_ID,
        generation=second.commit.generation,
        commit_sha256=commit_sha256(first.commit),
        manifest_sha256=manifest_sha256(second.manifest),
    )
    with pytest.raises(CheckpointCorruptionError, match="one exact"):
        finalize_recovery(authority, mixed)
    with pytest.raises(CheckpointCorruptionError, match="malformed"):
        finalize_recovery(authority, b'{"not":"canonical pointer"}')


@pytest.mark.parametrize("field", ("object_state", "_objects"))
def test_finalize_rechecks_factory_proof_against_post_factory_tamper(field: str) -> None:
    expectations = _expectations()
    genesis = _candidate(
        expectations,
        generation=0,
        cursor=LedgerCursor(0, 0),
    )
    authority = select_authority((genesis,), expectations)
    assert type(authority) is SelectedAuthority
    proof = authority.head.verified_manifest
    if field == "object_state":
        object.__setattr__(
            proof,
            field,
            ManifestObjectState(model_chunks=(), optimizer_states=()),
        )
    else:
        object.__setattr__(proof, field, ())
    with pytest.raises(CheckpointCorruptionError, match="object"):
        finalize_recovery(authority, None)


def test_finalize_normalizes_deleted_nested_object_state_field() -> None:
    expectations = _expectations()
    genesis = _candidate(
        expectations,
        generation=0,
        cursor=LedgerCursor(0, 0),
    )
    authority = select_authority((genesis,), expectations)
    assert type(authority) is SelectedAuthority
    object.__delattr__(authority.head.verified_manifest.object_state, "model_chunks")

    with pytest.raises(CheckpointCorruptionError, match="object state no longer validates"):
        finalize_recovery(authority, None)


def test_finalize_rechecks_commit_manifest_link_after_node_tamper() -> None:
    expectations = _expectations()
    genesis = _candidate(
        expectations,
        generation=0,
        cursor=LedgerCursor(0, 0),
    )
    authority = select_authority((genesis,), expectations)
    assert type(authority) is SelectedAuthority
    node = authority.head
    altered_commit = replace(node.commit, manifest_sha256="f" * 64)
    object.__setattr__(node, "commit", altered_commit)
    object.__setattr__(node, "commit_sha256", commit_sha256(altered_commit))

    with pytest.raises(CheckpointCorruptionError, match="no longer binds"):
        finalize_recovery(authority, None)


def test_finalize_rebinds_every_selected_node_to_authority_expectations() -> None:
    first_expectations = _expectations(run_seed=1)
    second_expectations = _expectations(run_seed=2)
    first_genesis = _candidate(
        first_expectations,
        generation=0,
        cursor=LedgerCursor(0, 0),
    )
    second_genesis = _candidate(
        second_expectations,
        generation=0,
        cursor=LedgerCursor(0, 0),
    )
    first_authority = select_authority((first_genesis,), first_expectations)
    second_authority = select_authority((second_genesis,), second_expectations)
    assert type(first_authority) is SelectedAuthority
    assert type(second_authority) is SelectedAuthority
    object.__setattr__(first_authority, "chain", second_authority.chain)
    object.__setattr__(first_authority, "head", second_authority.head)

    with pytest.raises(CheckpointCorruptionError, match="different trusted expectations"):
        finalize_recovery(first_authority, None)


def test_expectations_detect_post_construction_ledger_semantic_source_tamper() -> None:
    expectations = _expectations()
    genesis = _candidate(
        expectations,
        generation=0,
        cursor=LedgerCursor(0, 0),
    )
    sample_ids = cast(
        tuple[int, ...],
        object.__getattribute__(expectations.ledger, "_sample_ids"),
    )
    object.__setattr__(expectations.ledger, "_sample_ids", tuple(reversed(sample_ids)))

    with pytest.raises(CheckpointExpectationError, match="ledger identity changed"):
        verify_manifest(genesis.manifest, genesis.objects, expectations)


def test_finalize_normalizes_tampered_record_type_errors_to_corruption() -> None:
    expectations = _expectations()
    genesis = _candidate(
        expectations,
        generation=0,
        cursor=LedgerCursor(0, 0),
    )
    authority = select_authority((genesis,), expectations)
    assert type(authority) is SelectedAuthority
    object.__setattr__(authority.head.verified_manifest.manifest, "run_id", 7)

    with pytest.raises(CheckpointCorruptionError):
        finalize_recovery(authority, None)


def test_all_commit_links_preflight_before_any_manifest_object_verification(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    expectations = _expectations()
    genesis, first, _ = _chain(expectations)
    altered_commit = replace(first.commit, manifest_sha256="f" * 64)
    altered_first = CheckpointCandidate(
        commit=altered_commit,
        manifest=first.manifest,
        objects=first.objects,
    )

    def forbidden(*args: object, **kwargs: object) -> VerifiedManifest:
        raise AssertionError("manifest objects were reached before commit preflight completed")

    monkeypatch.setattr(checkpoint_authority, "verify_manifest", forbidden)
    with pytest.raises(CheckpointCorruptionError, match="locally validated manifest"):
        select_authority((genesis, altered_first), expectations)


def test_empty_authority_requires_absent_latest() -> None:
    expectations = _expectations()
    authority = select_authority((), expectations)
    assert type(authority) is EmptyAuthority
    missing = finalize_recovery(authority, None)
    assert type(missing) is MissingCheckpoint
    genesis = _candidate(
        expectations,
        generation=0,
        cursor=LedgerCursor(0, 0),
    )
    with pytest.raises(CheckpointCorruptionError, match="must not have LATEST"):
        finalize_recovery(authority, _latest(genesis))


def test_offline_reshard_requires_exact_raw_state_beyond_equal_roots(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    expectations = _expectations()
    genesis = _candidate(
        expectations,
        generation=0,
        cursor=LedgerCursor(0, 0),
        target_world_size=4,
        parameter_value=0.1,
    )
    reshard = _candidate(
        expectations,
        generation=1,
        cursor=LedgerCursor(0, 0),
        target_world_size=3,
        parameter_value=0.9,
        parent=genesis,
        roots_override=genesis.manifest.roots,
    )
    real_validator = validate_manifest_objects

    def allow_equal_root_collision(
        manifest: CheckpointManifest,
        objects: Sequence[TensorObject],
        *,
        model_spec: ModelSpec | None = None,
    ) -> ManifestObjectState:
        if manifest is reshard.manifest:
            return _raw_state(manifest, objects)
        return real_validator(manifest, objects, model_spec=model_spec)

    monkeypatch.setattr(
        checkpoint_authority,
        "validate_manifest_objects",
        allow_equal_root_collision,
    )
    with pytest.raises(CheckpointCorruptionError, match="exact raw p/m/v"):
        select_authority((reshard, genesis), expectations)


def test_trusted_input_boundaries_reject_invalid_exact_types_and_values() -> None:
    with pytest.raises(CheckpointExpectationError, match="run_id"):
        CheckpointExpectations(
            run_id="not-a-digest",
            config_sha256=CONFIG_SHA256,
            dataset_sha256=DATASET_SHA256,
            ledger=_ledger(),
        )
    with pytest.raises(CheckpointExpectationError, match="model_spec"):
        CheckpointExpectations(
            run_id=RUN_ID,
            config_sha256=CONFIG_SHA256,
            dataset_sha256=DATASET_SHA256,
            ledger=_ledger(),
            model_spec=cast(ModelSpec, object()),
        )
    with pytest.raises(CheckpointExpectationError, match="runtime_policy"):
        CheckpointExpectations(
            run_id=RUN_ID,
            config_sha256=CONFIG_SHA256,
            dataset_sha256=DATASET_SHA256,
            ledger=_ledger(),
            runtime_policy=cast(RuntimePolicy, object()),
        )
    with pytest.raises(CheckpointExpectationError, match="exact DataLedger"):
        CheckpointExpectations(
            run_id=RUN_ID,
            config_sha256=CONFIG_SHA256,
            dataset_sha256=DATASET_SHA256,
            ledger=cast(DataLedger, object()),
        )
    with pytest.raises(CheckpointExpectationError, match="configuration digest"):
        CheckpointExpectations(
            run_id=RUN_ID,
            config_sha256="3" * 64,
            dataset_sha256=DATASET_SHA256,
            ledger=_ledger(),
        )
    with pytest.raises(CheckpointExpectationError, match="dataset digest"):
        CheckpointExpectations(
            run_id=RUN_ID,
            config_sha256=CONFIG_SHA256,
            dataset_sha256="3" * 64,
            ledger=_ledger(),
        )
    with pytest.raises(CheckpointExpectationError, match="plain integer"):
        RollbackAnchors(minimum_generation=True)
    with pytest.raises(CheckpointExpectationError, match="required_ancestor"):
        RollbackAnchors(required_ancestor_commit_sha256="not-a-digest")
    with pytest.raises(CheckpointExpectationError, match="expectations must be exact"):
        select_authority((), cast(CheckpointExpectations, object()))
    with pytest.raises(CheckpointExpectationError, match="anchors must be exact"):
        select_authority((), _expectations(), cast(RollbackAnchors, object()))


def test_ledger_snapshot_rejects_invalid_source_cache_and_post_creation_tamper() -> None:
    invalid_source = _ledger()
    object.__setattr__(invalid_source, "_sample_ids", [0])
    with pytest.raises(CheckpointExpectationError, match="identity is not usable"):
        CheckpointExpectations(
            run_id=RUN_ID,
            config_sha256=CONFIG_SHA256,
            dataset_sha256=DATASET_SHA256,
            ledger=invalid_source,
        )

    stale_cache = _ledger()
    object.__setattr__(stale_cache, "_ledger_sha256", "f" * 64)
    with pytest.raises(CheckpointExpectationError, match="cached identity"):
        CheckpointExpectations(
            run_id=RUN_ID,
            config_sha256=CONFIG_SHA256,
            dataset_sha256=DATASET_SHA256,
            ledger=stale_cache,
        )

    invalid_snapshot = _expectations()
    object.__setattr__(invalid_snapshot, "_ledger_identity", object())
    with pytest.raises(CheckpointExpectationError, match="snapshot has an invalid"):
        select_authority((), invalid_snapshot)

    missing_snapshot = _expectations()
    object.__delattr__(missing_snapshot, "_ledger_identity")
    with pytest.raises(CheckpointExpectationError, match="snapshot is missing"):
        select_authority((), missing_snapshot)

    changed_source = _expectations()
    object.__setattr__(changed_source.ledger, "_sample_ids", (True,))
    with pytest.raises(CheckpointExpectationError, match="identity changed"):
        select_authority((), changed_source)


def test_candidate_and_sequence_boundaries_reject_malformed_evidence(
    verified_authority_case: VerifiedAuthorityCase,
) -> None:
    expectations, (genesis, _, _), _ = verified_authority_case
    with pytest.raises(CheckpointCorruptionError, match="candidate commit"):
        CheckpointCandidate(
            commit=cast(CheckpointCommit, object()),
            manifest=genesis.manifest,
            objects=genesis.objects,
        )
    with pytest.raises(CheckpointCorruptionError, match="candidate manifest"):
        CheckpointCandidate(
            commit=genesis.commit,
            manifest=cast(CheckpointManifest, object()),
            objects=genesis.objects,
        )
    with pytest.raises(CheckpointCorruptionError, match="immutable tuple"):
        CheckpointCandidate(
            commit=genesis.commit,
            manifest=genesis.manifest,
            objects=cast(tuple[TensorObject, ...], []),
        )

    mutated = copy(genesis)
    object.__setattr__(mutated, "manifest", object())
    with pytest.raises(CheckpointCorruptionError, match="candidate manifest"):
        select_authority((mutated,), expectations)
    with pytest.raises(CheckpointCorruptionError, match="candidates must be a sequence"):
        select_authority(cast(Sequence[CheckpointCandidate], b"not-a-sequence"), expectations)
    with pytest.raises(CheckpointCorruptionError, match="exact CheckpointCandidate"):
        select_authority((cast(CheckpointCandidate, object()),), expectations)
    with pytest.raises(CheckpointCorruptionError, match="objects must be a sequence"):
        verify_manifest(
            genesis.manifest,
            cast(Sequence[TensorObject], b"not-a-sequence"),
            expectations,
        )
    with pytest.raises(CheckpointCorruptionError, match="only exact TensorObject"):
        verify_manifest(
            genesis.manifest,
            (cast(TensorObject, object()),),
            expectations,
        )


def test_manifest_boundary_rejects_wrong_type_local_schema_and_trusted_identities(
    verified_authority_case: VerifiedAuthorityCase,
) -> None:
    expectations, (genesis, _, _), _ = verified_authority_case
    with pytest.raises(CheckpointCorruptionError, match="exact CheckpointManifest"):
        verify_manifest(
            cast(CheckpointManifest, object()),
            genesis.objects,
            expectations,
        )

    invalid_local = copy(genesis.manifest)
    object.__setattr__(invalid_local, "generation", -1)
    with pytest.raises(CheckpointCorruptionError, match="local schema"):
        verify_manifest(invalid_local, genesis.objects, expectations)

    replacements = (
        ("run_id", "3" * 64, "run ID"),
        ("config_sha256", "4" * 64, "configuration"),
        ("dataset_sha256", "5" * 64, "dataset"),
    )
    for field, altered_value, message in replacements:
        run_id = altered_value if field == "run_id" else genesis.manifest.run_id
        config_sha256 = (
            altered_value if field == "config_sha256" else genesis.manifest.config_sha256
        )
        dataset_sha256 = (
            altered_value if field == "dataset_sha256" else genesis.manifest.dataset_sha256
        )
        cursor = genesis.manifest.data_cursor
        if field != "run_id":
            altered_ledger = DataLedger(
                tuple(range(192)),
                run_seed=expectations.ledger.run_seed,
                config_sha256=config_sha256,
                dataset_sha256=dataset_sha256,
            )
            cursor = DataCursorRecord.from_ledger(altered_ledger, LedgerCursor(0, 0))
        roots = replace(
            genesis.manifest.roots,
            logical_state_sha256=logical_run_state_root(
                run_id=run_id,
                config_sha256=config_sha256,
                dataset_sha256=dataset_sha256,
                model_schema_sha256=genesis.manifest.model_schema_sha256,
                global_step=genesis.manifest.global_step,
                next_cursor_sha256=step_cursor_sha256(
                    epoch=cursor.cursor.epoch,
                    batch=cursor.cursor.batch,
                ),
                model_root=genesis.manifest.roots.model_state_sha256,
                optimizer_root=genesis.manifest.roots.optimizer_state_sha256,
            ),
        )
        altered = replace(
            genesis.manifest,
            run_id=run_id,
            config_sha256=config_sha256,
            dataset_sha256=dataset_sha256,
            data_cursor=cursor,
            roots=roots,
        )
        with pytest.raises(CheckpointCorruptionError, match=message):
            verify_manifest(altered, genesis.objects, expectations)


def test_manifest_validator_wrong_return_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
    verified_authority_case: VerifiedAuthorityCase,
) -> None:
    expectations, (genesis, _, _), _ = verified_authority_case

    def wrong_state(*args: object, **kwargs: object) -> object:
        return object()

    monkeypatch.setattr(checkpoint_authority, "validate_manifest_objects", wrong_state)
    with pytest.raises(CheckpointCorruptionError, match="invalid manifest object state"):
        verify_manifest(genesis.manifest, genesis.objects, expectations)


@pytest.mark.parametrize(
    ("case", "message"),
    (
        ("unsealed_node", "commit node is not factory-verified"),
        ("invalid_commit", "invalid commit"),
        ("unsealed_manifest", "manifest is not factory-verified"),
        ("invalid_manifest", "invalid manifest"),
        ("invalid_object_state", "invalid runtime types"),
        ("manifest_mirror", "identity fields were altered"),
        ("commit_mirror", "identity fields were altered"),
    ),
)
def test_finalize_rejects_forged_or_mutated_sealed_proofs(
    case: str,
    message: str,
    verified_authority_case: VerifiedAuthorityCase,
) -> None:
    _, _, authority = verified_authority_case
    node = copy(authority.chain[0])
    proof = copy(node.verified_manifest)
    if case == "unsealed_node":
        node = object.__new__(VerifiedCommitNode)
    elif case == "invalid_commit":
        object.__setattr__(node, "commit", object())
    elif case == "unsealed_manifest":
        object.__setattr__(node, "verified_manifest", object.__new__(VerifiedManifest))
    elif case == "invalid_manifest":
        object.__setattr__(proof, "manifest", object())
        object.__setattr__(node, "verified_manifest", proof)
    elif case == "invalid_object_state":
        object.__setattr__(proof, "object_state", object())
        object.__setattr__(node, "verified_manifest", proof)
    elif case == "manifest_mirror":
        object.__setattr__(proof, "manifest_sha256", "f" * 64)
        object.__setattr__(node, "verified_manifest", proof)
    else:
        object.__setattr__(node, "commit_sha256", "f" * 64)

    forged = copy(authority)
    chain = (node, *authority.chain[1:])
    object.__setattr__(forged, "chain", chain)
    object.__setattr__(forged, "head", chain[-1])
    with pytest.raises(CheckpointCorruptionError, match=message):
        finalize_recovery(forged, None)


def test_commit_node_public_boundaries_reject_wrong_commit_parent_and_link(
    verified_authority_case: VerifiedAuthorityCase,
) -> None:
    _, (genesis, _, _), authority = verified_authority_case
    proof = authority.chain[0].verified_manifest
    with pytest.raises(CheckpointCorruptionError, match="commit must be an exact"):
        verify_commit_node(cast(CheckpointCommit, object()), proof)
    with pytest.raises(CheckpointCorruptionError, match="must not receive parent"):
        verify_commit_node(genesis.commit, proof, parent=authority.chain[0])
    altered_commit = replace(genesis.commit, manifest_sha256="f" * 64)
    with pytest.raises(CheckpointCorruptionError, match="does not bind verified state"):
        verify_commit_node(altered_commit, proof)


def test_candidate_commit_run_id_is_preflighted_before_manifest_objects(
    verified_authority_case: VerifiedAuthorityCase,
) -> None:
    expectations, (genesis, _, _), _ = verified_authority_case
    altered_commit = replace(genesis.commit, run_id="3" * 64)
    altered = CheckpointCandidate(
        commit=altered_commit,
        manifest=genesis.manifest,
        objects=genesis.objects,
    )
    with pytest.raises(CheckpointCorruptionError, match="commit run ID"):
        select_authority((altered,), expectations)


def test_graph_rejects_chain_without_genesis(
    verified_authority_case: VerifiedAuthorityCase,
) -> None:
    expectations, (_, first, _), _ = verified_authority_case
    with pytest.raises(CheckpointCorruptionError, match="exactly one genesis"):
        select_authority((first,), expectations)


def test_selected_and_empty_authority_shell_tamper_is_rejected(
    verified_authority_case: VerifiedAuthorityCase,
) -> None:
    expectations, _, authority = verified_authority_case
    with pytest.raises(CheckpointCorruptionError, match="not factory-selected"):
        finalize_recovery(object.__new__(SelectedAuthority), None)

    invalid_chain = copy(authority)
    object.__setattr__(invalid_chain, "chain", [])
    with pytest.raises(CheckpointCorruptionError, match="chain is invalid"):
        finalize_recovery(invalid_chain, None)

    invalid_expectations = _expectations()
    object.__delattr__(invalid_expectations, "_ledger_identity")
    altered_authority = copy(authority)
    object.__setattr__(altered_authority, "_expectations", invalid_expectations)
    with pytest.raises(CheckpointCorruptionError, match="expectations were altered"):
        finalize_recovery(altered_authority, None)

    nonzero_start = copy(authority)
    object.__setattr__(nonzero_start, "chain", authority.chain[1:])
    object.__setattr__(nonzero_start, "head", authority.chain[-1])
    with pytest.raises(CheckpointCorruptionError, match="generations are not contiguous"):
        finalize_recovery(nonzero_start, None)

    wrong_parent_node = copy(authority.chain[1])
    wrong_parent_commit = replace(
        wrong_parent_node.commit,
        parent_commit_sha256="f" * 64,
    )
    object.__setattr__(wrong_parent_node, "commit", wrong_parent_commit)
    object.__setattr__(wrong_parent_node, "commit_sha256", commit_sha256(wrong_parent_commit))
    object.__setattr__(wrong_parent_node, "parent_commit_sha256", "f" * 64)
    wrong_parent = copy(authority)
    object.__setattr__(wrong_parent, "chain", (authority.chain[0], wrong_parent_node))
    object.__setattr__(wrong_parent, "head", wrong_parent_node)
    with pytest.raises(CheckpointCorruptionError, match="parent order was altered"):
        finalize_recovery(wrong_parent, None)

    empty = select_authority((), expectations)
    assert type(empty) is EmptyAuthority
    with pytest.raises(CheckpointCorruptionError, match="not factory-selected"):
        finalize_recovery(object.__new__(EmptyAuthority), None)
    invalid_empty_expectations = _expectations()
    object.__delattr__(invalid_empty_expectations, "_ledger_identity")
    altered_empty = copy(empty)
    object.__setattr__(altered_empty, "_expectations", invalid_empty_expectations)
    with pytest.raises(CheckpointCorruptionError, match="expectations were altered"):
        finalize_recovery(altered_empty, None)


def test_deleted_selected_authority_slot_is_normalized_to_corruption(
    verified_authority_case: VerifiedAuthorityCase,
) -> None:
    _, _, authority = verified_authority_case
    damaged = copy(authority)
    object.__delattr__(damaged, "chain")
    with pytest.raises(CheckpointCorruptionError, match="chain is invalid"):
        finalize_recovery(damaged, None)

    missing_expectations = copy(authority)
    object.__delattr__(missing_expectations, "_expectations")
    with pytest.raises(CheckpointCorruptionError, match="expectations were altered"):
        finalize_recovery(missing_expectations, None)

    missing_anchors = copy(authority)
    object.__delattr__(missing_anchors, "_anchors")
    with pytest.raises(CheckpointCorruptionError, match="rollback anchors were altered"):
        finalize_recovery(missing_anchors, None)

    damaged_anchor_value = RollbackAnchors()
    object.__delattr__(damaged_anchor_value, "minimum_generation")
    invalid_anchors = copy(authority)
    object.__setattr__(invalid_anchors, "_anchors", damaged_anchor_value)
    with pytest.raises(CheckpointCorruptionError, match="rollback anchors were altered"):
        finalize_recovery(invalid_anchors, None)


def test_nested_missing_fields_preserve_public_error_taxonomy(
    verified_authority_case: VerifiedAuthorityCase,
) -> None:
    expectations, (genesis, _, second), authority = verified_authority_case

    malformed_expectations = copy(expectations)
    object.__delattr__(malformed_expectations, "run_id")
    with pytest.raises(CheckpointExpectationError, match="run_id"):
        select_authority((), malformed_expectations)

    missing_commit_run_id = copy(genesis.commit)
    object.__delattr__(missing_commit_run_id, "run_id")
    damaged_candidate = copy(genesis)
    object.__setattr__(damaged_candidate, "commit", missing_commit_run_id)
    with pytest.raises(CheckpointCorruptionError, match="candidate commit"):
        select_authority((damaged_candidate,), expectations)

    node = copy(authority.chain[0])
    proof = copy(node.verified_manifest)
    missing_manifest_roots = copy(proof.manifest)
    object.__delattr__(missing_manifest_roots, "roots")
    object.__setattr__(proof, "manifest", missing_manifest_roots)
    object.__setattr__(node, "verified_manifest", proof)
    damaged_proof_authority = copy(authority)
    damaged_chain = (node, *authority.chain[1:])
    object.__setattr__(damaged_proof_authority, "chain", damaged_chain)
    object.__setattr__(damaged_proof_authority, "head", damaged_chain[-1])
    with pytest.raises(CheckpointCorruptionError, match="verified manifest"):
        finalize_recovery(damaged_proof_authority, None)

    missing_authority_run_id = copy(expectations)
    object.__delattr__(missing_authority_run_id, "run_id")
    damaged_expectations_authority = copy(authority)
    object.__setattr__(
        damaged_expectations_authority,
        "_expectations",
        missing_authority_run_id,
    )
    with pytest.raises(CheckpointCorruptionError, match="expectations were altered"):
        finalize_recovery(damaged_expectations_authority, None)

    missing_latest_commit = copy(_latest(second))
    object.__delattr__(missing_latest_commit, "commit_sha256")
    with pytest.raises(CheckpointCorruptionError, match="LATEST is malformed"):
        finalize_recovery(authority, missing_latest_commit)


def test_latest_and_final_result_public_boundaries(
    verified_authority_case: VerifiedAuthorityCase,
) -> None:
    _, (_, _, head_candidate), authority = verified_authority_case
    current_pointer = _latest(head_candidate)
    result = finalize_recovery(authority, encode_latest(current_pointer))
    assert type(result) is VerifiedCheckpointHead
    assert result.manifest is head_candidate.manifest
    assert result.object_state is authority.head.verified_manifest.object_state

    with pytest.raises(CheckpointCorruptionError, match="bytes, LatestPointer, or absent"):
        finalize_recovery(authority, cast(LatestPointer, object()))
    malformed_pointer = copy(current_pointer)
    object.__setattr__(malformed_pointer, "generation", "not-an-integer")
    with pytest.raises(CheckpointCorruptionError, match="LATEST is malformed"):
        finalize_recovery(authority, malformed_pointer)
    with pytest.raises(CheckpointCorruptionError, match="factory-selected authority"):
        finalize_recovery(cast(SelectedAuthority, object()), None)


def test_verified_head_revalidation_rejects_post_recovery_prefix_substitution(
    verified_authority_case: VerifiedAuthorityCase,
) -> None:
    expectations, (_, _, head_candidate), authority = verified_authority_case
    original = finalize_recovery(authority, _latest(head_candidate))
    assert type(original) is VerifiedCheckpointHead

    rebuilt = validate_verified_checkpoint_head(original, expectations)
    assert rebuilt is not original
    assert rebuilt.head is original.head
    assert rebuilt.chain is original.chain
    assert rebuilt.latest == original.latest
    assert rebuilt.pointer_status is original.pointer_status

    head_only = copy(original)
    object.__setattr__(head_only, "head", original.chain[0])
    with pytest.raises(CheckpointCorruptionError, match="head or chain was altered"):
        validate_verified_checkpoint_head(head_only, expectations)

    shortened = copy(original)
    object.__setattr__(shortened, "chain", original.chain[:-1])
    object.__setattr__(shortened, "head", original.chain[-2])
    with pytest.raises(CheckpointCorruptionError, match="head or chain was altered"):
        validate_verified_checkpoint_head(shortened, expectations)

    diagnostics = copy(original)
    object.__setattr__(diagnostics, "pointer_status", PointerStatus.STALE)
    with pytest.raises(CheckpointCorruptionError, match="creation-time identity was altered"):
        validate_verified_checkpoint_head(diagnostics, expectations)


def test_verified_head_revalidation_rejects_unsealed_or_rebound_evidence(
    verified_authority_case: VerifiedAuthorityCase,
) -> None:
    expectations, (_, _, head_candidate), authority = verified_authority_case
    original = finalize_recovery(authority, _latest(head_candidate))
    assert type(original) is VerifiedCheckpointHead

    with pytest.raises(CheckpointCorruptionError, match="not factory-verified"):
        validate_verified_checkpoint_head(object.__new__(VerifiedCheckpointHead), expectations)

    rebound = copy(original)
    object.__setattr__(rebound, "_authority", object())
    with pytest.raises(CheckpointCorruptionError, match="selected authority was altered"):
        validate_verified_checkpoint_head(rebound, expectations)

    other_expectations = replace(expectations, run_id="f" * 64)
    with pytest.raises(CheckpointCorruptionError, match="different expectations"):
        validate_verified_checkpoint_head(original, other_expectations)


def test_verified_head_creation_mirrors_reject_coordinated_authority_prefix_rebind(
    verified_authority_case: VerifiedAuthorityCase,
) -> None:
    expectations, (genesis, _, head_candidate), authority = verified_authority_case
    original = finalize_recovery(authority, _latest(head_candidate))
    assert type(original) is VerifiedCheckpointHead
    prefix = copy(authority)
    object.__setattr__(prefix, "chain", authority.chain[:1])
    object.__setattr__(prefix, "head", authority.chain[0])
    coordinated = copy(original)
    object.__setattr__(coordinated, "_authority", prefix)
    object.__setattr__(coordinated, "chain", prefix.chain)
    object.__setattr__(coordinated, "head", prefix.head)
    object.__setattr__(coordinated, "latest", _latest(genesis))
    object.__setattr__(coordinated, "pointer_status", PointerStatus.CURRENT)

    with pytest.raises(CheckpointCorruptionError, match="creation-time identity"):
        validate_verified_checkpoint_head(coordinated, expectations)


def test_factory_only_result_and_authority_constructors_are_closed() -> None:
    factories: tuple[type[object], ...] = (
        VerifiedCommitNode,
        SelectedAuthority,
        EmptyAuthority,
        MissingCheckpoint,
        VerifiedCheckpointHead,
    )
    for factory in factories:
        with pytest.raises(TypeError):
            factory()


def test_checkpoint_authority_import_is_torch_free() -> None:
    repository = Path(__file__).resolve().parents[1]
    environment = os.environ.copy()
    environment["PYTHONPATH"] = os.fspath(repository / "src")
    script = """
import builtins
real_import = builtins.__import__
def guarded(name, globals=None, locals=None, fromlist=(), level=0):
    if name == "torch" or name.startswith("torch."):
        raise AssertionError("checkpoint authority imported torch")
    return real_import(name, globals, locals, fromlist, level)
builtins.__import__ = guarded
import shardlift.checkpoint_authority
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
