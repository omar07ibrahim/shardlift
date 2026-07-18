from __future__ import annotations

import os
import subprocess
import sys
from copy import copy
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import pytest
from helpers.checkpoint_fixture import (
    initialize_store_root,
    make_candidate,
    make_expectations,
    make_latest,
)

import shardlift.checkpoint_plans as checkpoint_plans
from shardlift.checkpoint_authority import (
    CheckpointCandidate,
    CheckpointExpectations,
    VerifiedCheckpointHead,
    finalize_recovery,
    select_authority,
)
from shardlift.checkpoint_plans import (
    CheckpointPlanError,
    CommittedCheckpointState,
    PreparedCheckpointPublication,
    capture_committed_state,
    committed_state_from_head,
    prepare_offline_reshard_publication,
    prepare_snapshot_publication,
    prepare_training_publication,
    snapshot_object_state,
)
from shardlift.checkpoint_schema import (
    MAX_SCHEMA_INTEGER,
    DataCursorRecord,
    ManifestObjectState,
    TensorObject,
    commit_sha256,
    manifest_sha256,
    object_sha256,
    validate_manifest_objects,
)
from shardlift.checkpoint_store import CheckpointScanLimits, CheckpointStore
from shardlift.checkpoint_writer import CheckpointWriter
from shardlift.ledger import LedgerCursor
from shardlift.state_roots import ChunkPayload, TensorAdamWChunkState


def _state(
    candidate: CheckpointCandidate,
    *,
    source_root: str | None = None,
) -> CommittedCheckpointState:
    object_state = validate_manifest_objects(candidate.manifest, candidate.objects)
    return CommittedCheckpointState(
        source_logical_state_sha256=source_root,
        world_size=candidate.manifest.topology.world_size,
        global_step=candidate.manifest.global_step,
        next_cursor=candidate.manifest.data_cursor.cursor,
        object_state=object_state,
        roots=candidate.manifest.roots,
    )


def _head(
    expectations: CheckpointExpectations,
    *candidates: CheckpointCandidate,
) -> VerifiedCheckpointHead:
    selected = select_authority(candidates, expectations, None)
    result = finalize_recovery(selected, make_latest(candidates[-1]))
    assert type(result) is VerifiedCheckpointHead
    return result


def _genesis(
    expectations: CheckpointExpectations,
    *,
    world_size: int = 4,
) -> CheckpointCandidate:
    return make_candidate(
        expectations,
        generation=0,
        cursor=LedgerCursor(0, 0),
        target_world_size=world_size,
        parameter_value=0.25,
        first_moment_value=0.5,
        second_moment_value=0.75,
        chunk_value_stride=0.001,
    )


def _child(
    expectations: CheckpointExpectations,
    genesis: CheckpointCandidate,
) -> CheckpointCandidate:
    return make_candidate(
        expectations,
        generation=1,
        cursor=LedgerCursor(0, 1),
        target_world_size=genesis.manifest.topology.world_size,
        parameter_value=1.25,
        first_moment_value=1.5,
        second_moment_value=1.75,
        chunk_value_stride=0.001,
        parent=genesis,
    )


def test_snapshot_publication_matches_the_canonical_fixture_byte_for_byte() -> None:
    expectations = make_expectations()
    genesis = _genesis(expectations)

    publication = prepare_snapshot_publication(_state(genesis), expectations)

    assert type(publication) is PreparedCheckpointPublication
    assert publication.plan.manifest == genesis.manifest
    assert publication.plan.objects == genesis.objects
    assert publication.expected_parent.commit_sha256 is None
    assert publication.expected_parent.manifest_sha256 is None

    with_runtime_provenance = prepare_snapshot_publication(
        replace(_state(genesis), source_logical_state_sha256="f" * 64),
        expectations,
    )
    assert with_runtime_provenance == publication


def test_training_publication_derives_exact_parent_step_cursor_and_fence() -> None:
    expectations = make_expectations()
    genesis = _genesis(expectations)
    child = _child(expectations, genesis)
    head = _head(expectations, genesis)

    publication = prepare_training_publication(
        _state(child, source_root=genesis.manifest.roots.logical_state_sha256),
        head,
        expectations,
    )

    assert publication.plan.manifest == child.manifest
    assert publication.plan.objects == child.objects
    assert publication.expected_parent.commit_sha256 == commit_sha256(genesis.commit)
    assert publication.expected_parent.manifest_sha256 == manifest_sha256(genesis.manifest)


def test_offline_reshard_rewrites_generation_headers_but_preserves_every_raw_byte() -> None:
    expectations = make_expectations()
    genesis = _genesis(expectations)
    head = _head(expectations, genesis)

    publication = prepare_offline_reshard_publication(
        head,
        expectations,
        target_world_size=3,
    )
    manifest = publication.plan.manifest
    rewritten = validate_manifest_objects(manifest, publication.plan.objects)

    assert manifest.generation == 1
    assert manifest.global_step == genesis.manifest.global_step
    assert manifest.data_cursor == genesis.manifest.data_cursor
    assert manifest.roots == genesis.manifest.roots
    assert manifest.topology.world_size == 3
    assert manifest.lineage.operation == "offline_reshard"
    assert manifest.lineage.source_world_size == 4
    assert manifest.lineage.target_world_size == 3
    assert rewritten == head.object_state
    old_references = {object_sha256(item) for item in genesis.objects}
    new_references = {object_sha256(item) for item in publication.plan.objects}
    assert old_references.isdisjoint(new_references)


def test_plan_factories_reject_a_post_recovery_stale_head_substitution() -> None:
    expectations = make_expectations()
    genesis = _genesis(expectations)
    child = _child(expectations, genesis)
    recovered = _head(expectations, genesis, child)
    stale = copy(recovered)
    object.__setattr__(stale, "head", recovered.chain[0])

    with pytest.raises(CheckpointPlanError, match="parent checkpoint proof"):
        prepare_offline_reshard_publication(stale, expectations, target_world_size=3)


def test_plan_factory_rejects_the_absolute_authority_generation_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    expectations = make_expectations()
    genesis = _genesis(expectations)
    head = _head(expectations, genesis)
    monkeypatch.setattr(checkpoint_plans, "MAX_AUTHORITY_GENERATIONS", 1)

    with pytest.raises(CheckpointPlanError, match="authority chain limit"):
        prepare_offline_reshard_publication(head, expectations, target_world_size=3)


def test_writer_round_trip_publishes_snapshot_training_and_offline_reshard(
    tmp_path: Path,
) -> None:
    root = tmp_path / "checkpoints"
    initialize_store_root(root)
    expectations = make_expectations()
    genesis = _genesis(expectations)
    child = _child(expectations, genesis)

    snapshot = prepare_snapshot_publication(_state(genesis), expectations)
    with CheckpointWriter.open(root) as writer:
        first = writer.publish(
            snapshot.plan,
            expectations,
            expected_parent=snapshot.expected_parent,
            limits=CheckpointScanLimits(),
        )
        training = prepare_training_publication(
            _state(child, source_root=first.head.manifest.roots.logical_state_sha256),
            first.head,
            expectations,
        )
        second = writer.publish(
            training.plan,
            expectations,
            expected_parent=training.expected_parent,
            limits=CheckpointScanLimits(),
        )
        reshard = prepare_offline_reshard_publication(
            second.head,
            expectations,
            target_world_size=3,
        )
        third = writer.publish(
            reshard.plan,
            expectations,
            expected_parent=reshard.expected_parent,
            limits=CheckpointScanLimits(),
        )

    with CheckpointStore.open(root) as store:
        recovered = store.recover(expectations, limits=CheckpointScanLimits())
    assert type(recovered) is VerifiedCheckpointHead
    assert tuple(node.generation for node in recovered.chain) == (0, 1, 2)
    assert recovered.manifest.topology.world_size == 3
    assert recovered.object_state == third.head.object_state == second.head.object_state
    copied = committed_state_from_head(recovered, expectations)
    assert copied.object_state == recovered.object_state
    assert copied.roots == recovered.manifest.roots
    assert copied.source_logical_state_sha256 == second.head.manifest.roots.logical_state_sha256
    genesis_copy = committed_state_from_head(first.head, expectations)
    training_copy = committed_state_from_head(second.head, expectations)
    assert genesis_copy.source_logical_state_sha256 is None
    assert (
        training_copy.source_logical_state_sha256 == first.head.manifest.roots.logical_state_sha256
    )


@pytest.mark.parametrize(
    ("change", "message"),
    (
        ("source", "selected parent logical root"),
        ("world", "cannot change world_size"),
        ("step", "next-work ledger cursor"),
        ("cursor", "next-work ledger cursor"),
    ),
)
def test_training_rejects_state_not_exactly_derived_from_parent(
    change: str,
    message: str,
) -> None:
    expectations = make_expectations()
    genesis = _genesis(expectations)
    child = _child(expectations, genesis)
    head = _head(expectations, genesis)
    state = _state(child, source_root=genesis.manifest.roots.logical_state_sha256)
    if change == "source":
        state = replace(state, source_logical_state_sha256="f" * 64)
    elif change == "world":
        state = replace(state, world_size=3)
    elif change == "step":
        state = replace(state, global_step=state.global_step + 1)
    else:
        state = replace(state, next_cursor=LedgerCursor(1, 0))

    with pytest.raises(CheckpointPlanError, match=message):
        prepare_training_publication(state, head, expectations)


def test_training_rejects_a_semantically_valid_two_step_jump() -> None:
    expectations = make_expectations()
    genesis = _genesis(expectations)
    head = _head(expectations, genesis)
    jumped = make_candidate(
        expectations,
        generation=1,
        cursor=LedgerCursor(1, 0),
        target_world_size=4,
        parameter_value=2.0,
        first_moment_value=2.5,
        second_moment_value=3.0,
        parent=genesis,
    )
    state = _state(jumped, source_root=genesis.manifest.roots.logical_state_sha256)

    with pytest.raises(CheckpointPlanError, match="exactly one global step"):
        prepare_training_publication(state, head, expectations)


def test_claimed_root_mismatch_is_rejected_before_plan_construction() -> None:
    expectations = make_expectations()
    genesis = _genesis(expectations)
    state = _state(genesis)
    bad_roots = replace(state.roots, logical_state_sha256="f" * 64)

    with pytest.raises(CheckpointPlanError, match="claimed roots"):
        prepare_snapshot_publication(replace(state, roots=bad_roots), expectations)


def test_capture_committed_state_returns_an_independent_verified_snapshot() -> None:
    expectations = make_expectations()
    original = _state(_genesis(expectations))

    captured = capture_committed_state(original, expectations)

    assert captured == original
    assert captured is not original
    assert captured.next_cursor is not original.next_cursor
    assert captured.object_state is not original.object_state
    assert captured.roots is not original.roots
    with pytest.raises(CheckpointPlanError, match="claimed roots"):
        capture_committed_state(
            replace(original, roots=replace(original.roots, model_state_sha256="f" * 64)),
            expectations,
        )
    with pytest.raises(CheckpointPlanError, match="exact CommittedCheckpointState"):
        capture_committed_state(cast(CommittedCheckpointState, object()), expectations)


def test_optimizer_step_and_parameter_mismatches_are_rejected() -> None:
    expectations = make_expectations()
    genesis = _genesis(expectations)
    state = _state(genesis)
    first = state.object_state.optimizer_states[0]
    wrong_step = replace(first, step=first.step + 1)
    step_state = replace(
        state,
        object_state=ManifestObjectState(
            model_chunks=state.object_state.model_chunks,
            optimizer_states=(wrong_step, *state.object_state.optimizer_states[1:]),
        ),
    )
    with pytest.raises(CheckpointPlanError, match="every optimizer chunk step"):
        prepare_snapshot_publication(step_state, expectations)

    wrong_parameter = bytes([first.parameter[0] ^ 1]) + first.parameter[1:]
    parameter_state = replace(
        state,
        object_state=ManifestObjectState(
            model_chunks=state.object_state.model_chunks,
            optimizer_states=(
                replace(first, parameter=wrong_parameter),
                *state.object_state.optimizer_states[1:],
            ),
        ),
    )
    with pytest.raises(CheckpointPlanError, match="committed state bytes"):
        prepare_snapshot_publication(parameter_state, expectations)


@pytest.mark.parametrize("target", (0, 4, 13, True))
def test_offline_reshard_rejects_invalid_or_unchanged_topology(target: object) -> None:
    expectations = make_expectations()
    genesis = _genesis(expectations)
    head = _head(expectations, genesis)

    with pytest.raises(CheckpointPlanError, match=r"target_world_size|change world_size"):
        prepare_offline_reshard_publication(
            head,
            expectations,
            target_world_size=cast(int, target),
        )


def test_boundary_types_reject_subclasses_and_mutable_or_inexact_members() -> None:
    expectations = make_expectations()
    genesis = _genesis(expectations)
    state = _state(genesis)

    class StateSubclass(CommittedCheckpointState):
        pass

    with pytest.raises(CheckpointPlanError, match="exact CommittedCheckpointState"):
        StateSubclass(
            source_logical_state_sha256=None,
            world_size=state.world_size,
            global_step=state.global_step,
            next_cursor=state.next_cursor,
            object_state=state.object_state,
            roots=state.roots,
        )
    with pytest.raises(CheckpointPlanError, match="object_state"):
        CommittedCheckpointState(
            source_logical_state_sha256=None,
            world_size=state.world_size,
            global_step=state.global_step,
            next_cursor=state.next_cursor,
            object_state=cast(ManifestObjectState, object()),
            roots=state.roots,
        )
    with pytest.raises(CheckpointPlanError, match="bounded registry chunk count"):
        snapshot_object_state(
            model_chunks=[object()],
            optimizer_states=state.object_state.optimizer_states,
        )


@pytest.mark.parametrize(
    ("field", "value", "message"),
    (
        ("source_logical_state_sha256", "F" * 64, "lowercase SHA-256"),
        ("world_size", True, "plain integer"),
        ("world_size", 0, "plain integer"),
        ("world_size", 13, "plain integer"),
        ("global_step", True, "plain integer"),
        ("global_step", -1, "plain integer"),
        ("next_cursor", object(), "exact LedgerCursor"),
        ("roots", object(), "exact ManifestRoots"),
    ),
)
def test_committed_state_constructor_guards_closed_domain_fields(
    field: str,
    value: object,
    message: str,
) -> None:
    state = _state(_genesis(make_expectations()))

    with pytest.raises(CheckpointPlanError, match=message):
        cast(Any, replace)(state, **{field: value})


def test_runtime_object_state_rejects_oversized_sequences_before_copying() -> None:
    expectations = make_expectations()
    original = _state(_genesis(expectations)).object_state

    with pytest.raises(CheckpointPlanError, match="bounded registry chunk count"):
        snapshot_object_state(
            model_chunks=(*original.model_chunks, original.model_chunks[0]),
            optimizer_states=original.optimizer_states,
        )

    oversized = ManifestObjectState(
        model_chunks=(*original.model_chunks, original.model_chunks[0]),
        optimizer_states=(*original.optimizer_states, original.optimizer_states[0]),
    )
    state = _state(_genesis(expectations))
    with pytest.raises(CheckpointPlanError, match="bounded registry chunk count"):
        prepare_snapshot_publication(replace(state, object_state=oversized), expectations)


def test_snapshot_object_state_copies_runtime_sequences_into_exact_tuples() -> None:
    expectations = make_expectations()
    genesis = _genesis(expectations)
    original = validate_manifest_objects(genesis.manifest, genesis.objects)
    model_chunks = list(original.model_chunks)
    optimizer_states = list(original.optimizer_states)

    copied = snapshot_object_state(
        model_chunks=model_chunks,
        optimizer_states=optimizer_states,
    )
    model_chunks.clear()
    optimizer_states.clear()

    assert copied == original
    assert type(copied.model_chunks) is tuple
    assert type(copied.optimizer_states) is tuple
    assert all(type(item) is ChunkPayload for item in copied.model_chunks)
    assert all(type(item) is TensorAdamWChunkState for item in copied.optimizer_states)

    with pytest.raises(CheckpointPlanError, match="optimizer_states must be a sequence"):
        snapshot_object_state(model_chunks=original.model_chunks, optimizer_states=b"invalid")
    with pytest.raises(CheckpointPlanError, match="model_chunks must be a sequence"):
        snapshot_object_state(model_chunks="invalid", optimizer_states=original.optimizer_states)
    with pytest.raises(CheckpointPlanError, match="independently snapshotted"):
        snapshot_object_state(
            model_chunks=original.model_chunks,
            optimizer_states=(*original.optimizer_states[:-1], object()),
        )


def test_checkpoint_plans_import_is_torch_free_under_python_no_site() -> None:
    repository = Path(__file__).resolve().parents[1]
    environment = os.environ.copy()
    environment["PYTHONPATH"] = os.fspath(repository / "src")
    script = """
import builtins
import sys
real_import = builtins.__import__
def guarded(name, globals=None, locals=None, fromlist=(), level=0):
    if name == "torch" or name.startswith("torch."):
        raise AssertionError("checkpoint plans imported torch")
    return real_import(name, globals, locals, fromlist, level)
builtins.__import__ = guarded
import shardlift.checkpoint_plans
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


def test_semantically_identical_inputs_produce_identical_publications() -> None:
    expectations = make_expectations()
    genesis = _genesis(expectations)
    first = prepare_snapshot_publication(_state(genesis), expectations)
    second = prepare_snapshot_publication(_state(genesis), make_expectations())

    assert first == second
    assert tuple(object_sha256(item) for item in first.plan.objects) == tuple(
        object_sha256(item) for item in second.plan.objects
    )


def test_exact_tuple_object_state_guard_remains_closed() -> None:
    expectations = make_expectations()
    genesis = _genesis(expectations)
    state = _state(genesis)

    with pytest.raises(ValueError, match="exact ChunkPayload"):
        ManifestObjectState(
            model_chunks=cast(tuple[ChunkPayload, ...], [*state.object_state.model_chunks]),
            optimizer_states=state.object_state.optimizer_states,
        )
    with pytest.raises(ValueError, match="exact TensorAdamWChunkState"):
        ManifestObjectState(
            model_chunks=state.object_state.model_chunks,
            optimizer_states=cast(
                tuple[TensorAdamWChunkState, ...],
                [*state.object_state.optimizer_states],
            ),
        )


def test_publication_plan_contains_only_exact_tensor_objects() -> None:
    expectations = make_expectations()
    publication = prepare_snapshot_publication(_state(_genesis(expectations)), expectations)

    assert type(publication.plan.objects) is tuple
    assert all(type(item) is TensorObject for item in publication.plan.objects)
    assert len(publication.plan.objects) == len(publication.plan.manifest.chunks) * 3


def test_prepared_publication_rejects_subclasses_and_inexact_members() -> None:
    expectations = make_expectations()
    publication = prepare_snapshot_publication(_state(_genesis(expectations)), expectations)

    class PublicationSubclass(PreparedCheckpointPublication):
        pass

    with pytest.raises(CheckpointPlanError, match="exact PreparedCheckpointPublication"):
        PublicationSubclass(
            plan=publication.plan,
            expected_parent=publication.expected_parent,
        )

    invalid_plan = object.__new__(PreparedCheckpointPublication)
    object.__setattr__(invalid_plan, "plan", object())
    object.__setattr__(invalid_plan, "expected_parent", publication.expected_parent)
    with pytest.raises(CheckpointPlanError, match="plan has an invalid type"):
        PreparedCheckpointPublication.__post_init__(invalid_plan)

    invalid_parent = object.__new__(PreparedCheckpointPublication)
    object.__setattr__(invalid_parent, "plan", publication.plan)
    object.__setattr__(invalid_parent, "expected_parent", object())
    with pytest.raises(CheckpointPlanError, match="parent fence has an invalid type"):
        PreparedCheckpointPublication.__post_init__(invalid_parent)


def test_internal_state_copy_normalizes_corrupted_exact_values() -> None:
    expectations = make_expectations()
    state = _state(_genesis(expectations))
    chunk_count = len(state.object_state.model_chunks)

    with pytest.raises(CheckpointPlanError, match="exact ManifestObjectState"):
        checkpoint_plans._copy_object_state(
            cast(ManifestObjectState, object()),
            expected_chunk_count=chunk_count,
        )
    malformed_objects = copy(state.object_state)
    object.__setattr__(
        malformed_objects,
        "model_chunks",
        (*malformed_objects.model_chunks[:-1], object()),
    )
    with pytest.raises(CheckpointPlanError, match="independently snapshotted"):
        checkpoint_plans._copy_object_state(
            malformed_objects,
            expected_chunk_count=chunk_count,
        )

    with pytest.raises(CheckpointPlanError, match="exact ManifestRoots"):
        checkpoint_plans._copy_roots(cast(Any, object()))
    malformed_roots = copy(state.roots)
    object.__setattr__(malformed_roots, "model_state_sha256", object())
    with pytest.raises(CheckpointPlanError, match="independently snapshotted"):
        checkpoint_plans._copy_roots(malformed_roots)

    malformed_state = copy(state)
    malformed_cursor = copy(state.next_cursor)
    object.__setattr__(malformed_cursor, "epoch", object())
    object.__setattr__(malformed_state, "next_cursor", malformed_cursor)
    with pytest.raises(CheckpointPlanError, match="independently snapshotted"):
        checkpoint_plans._copy_state(
            malformed_state,
            expected_chunk_count=chunk_count,
        )


def test_internal_validation_guards_registry_cursor_and_expectation_failures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    expectations = make_expectations()
    state = _state(_genesis(expectations))
    malformed_expectations = copy(expectations)
    object.__setattr__(malformed_expectations, "model_spec", object())

    with pytest.raises(CheckpointPlanError, match="registry could not be rebuilt"):
        checkpoint_plans._validate_state(
            state,
            malformed_expectations,
        )
    with pytest.raises(CheckpointPlanError, match="expectations could not"):
        checkpoint_plans._snapshot_expectations(cast(Any, object()))

    batches_per_epoch = expectations.ledger.batches_per_epoch
    overflowing_cursor = LedgerCursor(
        epoch=MAX_SCHEMA_INTEGER // batches_per_epoch + 1,
        batch=0,
    )
    overflowing_state = replace(state, next_cursor=overflowing_cursor)
    canonical_cursor_record = _genesis(expectations).manifest.data_cursor
    monkeypatch.setattr(
        DataCursorRecord,
        "from_ledger",
        classmethod(lambda _cls, _ledger, _cursor: canonical_cursor_record),
    )
    with pytest.raises(CheckpointPlanError, match="signed 63-bit arithmetic"):
        checkpoint_plans._validate_state(overflowing_state, expectations)


def test_parent_snapshot_rechecks_local_chunk_and_digest_proofs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    expectations = make_expectations()
    genesis = _genesis(expectations)
    head = _head(expectations, genesis)

    with pytest.raises(CheckpointPlanError, match="exact VerifiedCheckpointHead"):
        checkpoint_plans._snapshot_parent(
            cast(VerifiedCheckpointHead, object()),
            expectations,
        )

    real_objects_and_chunks = checkpoint_plans._objects_and_chunks

    def missing_chunks(
        *args: Any, **kwargs: Any
    ) -> tuple[tuple[TensorObject, ...], tuple[Any, ...]]:
        objects, _ = real_objects_and_chunks(*args, **kwargs)
        return objects, ()

    monkeypatch.setattr(checkpoint_plans, "_objects_and_chunks", missing_chunks)
    with pytest.raises(CheckpointPlanError, match="object references changed"):
        checkpoint_plans._snapshot_parent(head, expectations)
    monkeypatch.setattr(checkpoint_plans, "_objects_and_chunks", real_objects_and_chunks)

    monkeypatch.setattr(checkpoint_plans, "commit_sha256", lambda _value: "f" * 64)
    with pytest.raises(CheckpointPlanError, match="commit digest changed"):
        checkpoint_plans._snapshot_parent(head, expectations)
    monkeypatch.undo()

    monkeypatch.setattr(checkpoint_plans, "manifest_sha256", lambda _value: "f" * 64)
    with pytest.raises(CheckpointPlanError, match="manifest digest changed"):
        checkpoint_plans._snapshot_parent(head, expectations)
    monkeypatch.undo()

    def invalid_head(*_args: Any, **_kwargs: Any) -> VerifiedCheckpointHead:
        raise TypeError("corrupted proof")

    monkeypatch.setattr(checkpoint_plans, "validate_verified_checkpoint_head", invalid_head)
    with pytest.raises(CheckpointPlanError, match="proof is no longer valid"):
        checkpoint_plans._snapshot_parent(head, expectations)


def test_generation_and_derived_publication_failures_are_normalized(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    expectations = make_expectations()
    state = _state(_genesis(expectations))

    with pytest.raises(CheckpointPlanError, match="signed 63-bit range"):
        checkpoint_plans._next_generation(MAX_SCHEMA_INTEGER)

    class ChangedVerification:
        object_state = object()

    monkeypatch.setattr(
        checkpoint_plans,
        "verify_manifest",
        lambda *_args, **_kwargs: ChangedVerification(),
    )
    with pytest.raises(CheckpointPlanError, match="changed committed state bytes"):
        checkpoint_plans._build_publication(
            state,
            expectations,
            generation=0,
            parent=None,
            operation="snapshot",
            target_world_size=state.world_size,
        )
    monkeypatch.undo()

    def invalid_publication(*_args: Any, **_kwargs: Any) -> Any:
        raise ValueError("invalid derived manifest")

    monkeypatch.setattr(checkpoint_plans, "verify_manifest", invalid_publication)
    with pytest.raises(CheckpointPlanError, match="derived checkpoint publication is invalid"):
        checkpoint_plans._build_publication(
            state,
            expectations,
            generation=0,
            parent=None,
            operation="snapshot",
            target_world_size=state.world_size,
        )


def test_training_normalizes_ledger_successor_failures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    expectations = make_expectations()
    genesis = _genesis(expectations)
    child = _child(expectations, genesis)
    head = _head(expectations, genesis)
    state = _state(child, source_root=genesis.manifest.roots.logical_state_sha256)
    ledger_type = type(expectations.ledger)

    def failed_successor(_self: object, _cursor: LedgerCursor) -> LedgerCursor:
        raise ValueError("cannot advance")

    monkeypatch.setattr(ledger_type, "next_cursor", failed_successor)
    with pytest.raises(CheckpointPlanError, match="cursor cannot advance"):
        prepare_training_publication(state, head, expectations)
    monkeypatch.undo()

    monkeypatch.setattr(
        ledger_type,
        "next_cursor",
        lambda _self, _cursor: genesis.manifest.data_cursor.cursor,
    )
    with pytest.raises(CheckpointPlanError, match="exact successor"):
        prepare_training_publication(state, head, expectations)


def test_offline_reshard_normalizes_partition_and_rewrite_failures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    expectations = make_expectations()
    genesis = _genesis(expectations)
    head = _head(expectations, genesis)

    def invalid_partition(*_args: Any, **_kwargs: Any) -> Any:
        raise ValueError("no partition")

    monkeypatch.setattr(checkpoint_plans, "balanced_ownership", invalid_partition)
    with pytest.raises(CheckpointPlanError, match="no canonical ownership partition"):
        prepare_offline_reshard_publication(head, expectations, target_world_size=3)
    monkeypatch.undo()

    real_build = checkpoint_plans._build_publication
    collision = genesis.manifest.chunks[0].parameter_object_sha256

    def build_then_collide(*args: Any, **kwargs: Any) -> PreparedCheckpointPublication:
        publication = real_build(*args, **kwargs)
        monkeypatch.setattr(checkpoint_plans, "object_sha256", lambda _value: collision)
        return publication

    monkeypatch.setattr(checkpoint_plans, "_build_publication", build_then_collide)
    with pytest.raises(CheckpointPlanError, match="did not rewrite every"):
        prepare_offline_reshard_publication(head, expectations, target_world_size=3)


def test_runtime_object_sequences_reject_a_length_race() -> None:
    expectations = make_expectations()
    original = _state(_genesis(expectations)).object_state

    class ShrinkingList(list[ChunkPayload]):
        calls = 0

        def __len__(self) -> int:
            self.calls += 1
            length = super().__len__()
            return length if self.calls == 1 else length - 1

    with pytest.raises(CheckpointPlanError, match="changed while being snapshotted"):
        snapshot_object_state(
            model_chunks=ShrinkingList(original.model_chunks),
            optimizer_states=original.optimizer_states,
        )
