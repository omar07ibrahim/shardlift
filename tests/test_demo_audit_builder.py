from __future__ import annotations

import copy
import hashlib
import struct
import subprocess
import sys
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import NoReturn, TypeVar, cast

import pytest
from helpers.checkpoint_fixture import make_candidate, make_latest

import shardlift.demo_audit_builder as builder_module
import shardlift.evaluation as evaluation_module
from shardlift.audit import AuditWorkerGroup, encode_audit
from shardlift.canonical import JSONValue, encode_canonical_json
from shardlift.checkpoint_authority import (
    CheckpointCandidate,
    CheckpointExpectations,
    PointerStatus,
    VerifiedCheckpointHead,
    finalize_recovery,
    select_authority,
)
from shardlift.checkpoint_plans import (
    CommittedCheckpointState,
    PreparedCheckpointPublication,
    prepare_offline_reshard_publication,
    prepare_training_publication,
)
from shardlift.checkpoint_schema import (
    CheckpointCommit,
    LatestPointer,
    ManifestObjectState,
    ManifestRoots,
    commit_sha256,
    encode_commit,
    encode_manifest,
    encode_object_frame,
    manifest_sha256,
    validate_manifest_objects,
)
from shardlift.demo_audit_builder import (
    DEMO_INVOCATION_ARGV_SCHEMA,
    DemoAuditBuilderError,
    DemoAuditBuilderInputs,
    DemoCheckpointArtifacts,
    DemoClusterResults,
    DemoDatasetFileObservation,
    DemoEnvironmentObservation,
    DemoEnvironmentSnapshot,
    DemoInvocationObservation,
    DemoLedgerPaths,
    DemoPhaseTimings,
    build_killer_demo_audit,
    invocation_argv_sha256,
)
from shardlift.demo_checkpoint_process import DemoPublisherConfig
from shardlift.demo_recovery_process import (
    DemoRecoveryConfig,
    DemoRecoveryEvidence,
    encode_recovery_evidence,
    recovery_config_sha256,
)
from shardlift.demo_recovery_supervisor import FreshRecoveryObservation
from shardlift.demo_supervisor import PublisherCrashEvidence, publication_fault_events
from shardlift.distributed_step import (
    ChannelByteDelta,
    DistributedStepResult,
    StepEventCounts,
)
from shardlift.evaluation import FIXED_PROBE_SAMPLE_IDS, FIXED_PROBE_TARGETS, EvaluationEvidence
from shardlift.fashion_mnist import (
    FASHION_MNIST_COMMIT,
    FASHION_MNIST_RESOURCES,
    IMAGE_COLUMNS,
    IMAGE_ROWS,
    FashionMNISTSplit,
)
from shardlift.killer_demo import (
    DEMO_MODEL_SEED,
    DEMO_RUN_SEED,
    DEMO_SUBSET_COUNT,
    DemoCrashBarrier,
)
from shardlift.ledger import LOGICAL_SLOT_COUNT, BatchPlan, DataLedger, step_cursor_sha256
from shardlift.local_cluster import LocalClusterResult, WorkerEvidence
from shardlift.processes import WorkerStatus
from shardlift.protocol import Envelope
from shardlift.workload import FashionMNISTWorkload

_RUN_ID = "a" * 64
_INVOCATION_ID = "c" * 32
_CHECKPOINT_ROOT = Path("/tmp/shardlift-builder-checkpoint")
_CACHE_ROOT = Path("/tmp/shardlift-builder-cache")
_EMPTY_SHA256 = hashlib.sha256(b"").hexdigest()
_SESSION_DOMAIN = b"SHARDLIFT-KILLER-DEMO-SESSION-V1\x00"
_GROUP_MEMBERSHIP_EPOCHS = {
    AuditWorkerGroup.W4_COLD: 0,
    AuditWorkerGroup.W4_STEP2: 1,
    AuditWorkerGroup.W4_STEP3: 2,
    AuditWorkerGroup.W4_RECOVERED: 3,
    AuditWorkerGroup.W3_CONTINUATION: 4,
}
_T = TypeVar("_T")


def _unsafe_replace(value: _T, **changes: object) -> _T:
    clone = copy.copy(value)
    for name, replacement in changes.items():
        object.__setattr__(clone, name, replacement)
    return clone


def _replace_hello_fence(
    result: LocalClusterResult,
    **changes: object,
) -> LocalClusterResult:
    workers: list[WorkerEvidence] = []
    for worker in result.workers:
        envelope = worker.hello_envelope
        assert type(envelope) is Envelope
        workers.append(
            replace(
                worker,
                hello_envelope=_unsafe_replace(envelope, **changes),
            )
        )
    return replace(result, workers=tuple(workers))


def _raise_value_error(*_args: object, **_kwargs: object) -> NoReturn:
    raise ValueError("injected validation failure")


def _raise_runtime_error(*_args: object, **_kwargs: object) -> NoReturn:
    raise RuntimeError("injected protocol failure")


def _publication_candidate(publication: PreparedCheckpointPublication) -> CheckpointCandidate:
    manifest = publication.plan.manifest
    commit = CheckpointCommit(
        run_id=manifest.run_id,
        generation=manifest.generation,
        parent_commit_sha256=publication.expected_parent.commit_sha256,
        parent_manifest_sha256=publication.expected_parent.manifest_sha256,
        manifest_sha256=manifest_sha256(manifest),
        state_root_sha256=manifest.roots.logical_state_sha256,
    )
    return CheckpointCandidate(
        commit=commit,
        manifest=manifest,
        objects=publication.plan.objects,
    )


def _head(
    expectations: CheckpointExpectations,
    candidates: tuple[CheckpointCandidate, ...],
    latest: CheckpointCandidate,
) -> VerifiedCheckpointHead:
    authority = select_authority(candidates, expectations, None)
    result = finalize_recovery(authority, make_latest(latest))
    assert type(result) is VerifiedCheckpointHead
    return result


def _state(
    candidate: CheckpointCandidate,
    *,
    source_root: str | None,
    world_size: int | None = None,
) -> CommittedCheckpointState:
    manifest = candidate.manifest
    return CommittedCheckpointState(
        source_logical_state_sha256=source_root,
        world_size=(manifest.topology.world_size if world_size is None else world_size),
        global_step=manifest.global_step,
        next_cursor=manifest.data_cursor.cursor,
        object_state=validate_manifest_objects(manifest, candidate.objects),
        roots=manifest.roots,
    )


def _cluster(
    plan: BatchPlan,
    state: CommittedCheckpointState,
    *,
    run_id: str,
    group: AuditWorkerGroup,
    initial_logical_root: str,
    pid_base: int,
) -> LocalClusterResult:
    chunk_count = len(state.object_state.model_chunks)
    session_id = hashlib.sha256(
        _SESSION_DOMAIN + bytes.fromhex(_INVOCATION_ID) + b"\x00" + group.value.encode("ascii")
    ).hexdigest()[:32]
    workers = tuple(
        WorkerEvidence(
            rank=rank,
            pid=pid_base + rank,
            running=False,
            returncode=0,
            stderr=b"",
            stderr_bytes_seen=0,
            stderr_truncated=False,
            stderr_complete=True,
            stderr_drain_error=None,
            peer_pid=pid_base + rank,
            peer_uid=1000,
            peer_gid=1000,
            sent_frame_bytes=1_000 + rank,
            received_frame_bytes=2_000 + rank,
            channel_closed=True,
            hello_envelope=Envelope(
                run_id=run_id,
                session_id=session_id,
                membership_epoch=_GROUP_MEMBERSHIP_EPOCHS[group],
                worker_id=f"worker-{rank:03d}",
                rank=rank,
                world_size=plan.world_size,
                step=0,
            ),
        )
        for rank in range(plan.world_size)
    )
    deltas = tuple(
        ChannelByteDelta(
            rank=worker.rank,
            sent_frame_bytes=cast(int, worker.sent_frame_bytes) - 100,
            received_frame_bytes=cast(int, worker.received_frame_bytes) - 100,
        )
        for worker in workers
    )
    return LocalClusterResult(
        distributed_step=DistributedStepResult(
            global_step=state.global_step,
            next_cursor=state.next_cursor,
            states=state.object_state.optimizer_states,
            model_chunks=state.object_state.model_chunks,
            model_root=state.roots.model_state_sha256,
            optimizer_root=state.roots.optimizer_state_sha256,
            training_root=state.roots.training_state_sha256,
            logical_root=state.roots.logical_state_sha256,
            events=StepEventCounts(
                step_plans=plan.world_size,
                gradient_ready=plan.world_size,
                gradient_pulls=chunk_count * LOGICAL_SLOT_COUNT,
                gradient_chunks_received=chunk_count * LOGICAL_SLOT_COUNT,
                gradient_relays=chunk_count * LOGICAL_SLOT_COUNT,
                owner_update_tensors=chunk_count * 3,
                install_chunks=chunk_count * plan.world_size,
                install_acks=chunk_count * plan.world_size,
                step_ready=plan.world_size,
                step_commits=plan.world_size,
                step_commit_acks=plan.world_size,
            ),
            channel_bytes=deltas,
        ),
        committed_plan=plan,
        initial_logical_root=initial_logical_root,
        workers=workers,
    )


def _evaluated_evidence(
    *,
    run_id: str,
    generation: int,
    commit: str,
    manifest: str,
    global_step: int,
    config_sha256: str,
    dataset_sha256: str,
    model_schema_sha256: str,
    roots: ManifestRoots,
) -> EvaluationEvidence:
    row_counts = (1_000,) * 10
    confusion = tuple(
        tuple(row_counts[actual] if actual == predicted else 0 for predicted in range(10))
        for actual in range(10)
    )
    probe_rows = tuple(
        tuple(1.0 if column == target else 0.0 for column in range(10))
        for target in FIXED_PROBE_TARGETS
    )
    probe_bytes = b"".join(struct.pack("<10f", *row) for row in probe_rows)
    factory = cast(Callable[..., EvaluationEvidence], evaluation_module.__dict__["_new_evidence"])
    origin = evaluation_module.__dict__["_EVALUATED_EVIDENCE_ORIGIN"]
    return factory(
        origin=origin,
        run_id=run_id,
        source_generation=generation,
        source_commit_sha256=commit,
        source_manifest_sha256=manifest,
        global_step=global_step,
        config_sha256=config_sha256,
        dataset_sha256=dataset_sha256,
        model_schema_sha256=model_schema_sha256,
        model_state_sha256=roots.model_state_sha256,
        optimizer_state_sha256=roots.optimizer_state_sha256,
        training_state_sha256=roots.training_state_sha256,
        logical_state_sha256=roots.logical_state_sha256,
        evaluation_pixels_sha256="1" * 64,
        evaluation_labels_sha256="2" * 64,
        sample_count=10_000,
        correct_count=10_000,
        loss_hex=(0.0).hex(),
        accuracy_hex=(1.0).hex(),
        per_class_f1_hex=((1.0).hex(),) * 10,
        macro_f1_hex=(1.0).hex(),
        confusion_matrix=confusion,
        probe_sample_ids=FIXED_PROBE_SAMPLE_IDS,
        probe_targets=FIXED_PROBE_TARGETS,
        probe_predictions=FIXED_PROBE_TARGETS,
        probe_logits_f32le=probe_bytes,
        probe_logits_sha256=hashlib.sha256(probe_bytes).hexdigest(),
        probe_logits_hex=tuple(tuple(value.hex() for value in row) for row in probe_rows),
    )


def _recovery_evidence(config: DemoRecoveryConfig, *, process_pid: int) -> DemoRecoveryEvidence:
    ledger = DataLedger(
        tuple(range(config.subset_count)),
        run_seed=config.run_seed,
        dataset_sha256=config.dataset_sha256,
        config_sha256=config.config_sha256,
    )
    cursor = DataLedger.initial_cursor()
    for _ in range(config.expected_global_step):
        cursor = ledger.next_cursor(cursor)
    return DemoRecoveryEvidence(
        process_pid=process_pid,
        barrier=config.barrier,
        recovery_config_sha256=recovery_config_sha256(config),
        run_id=config.run_id,
        dataset_sha256=config.dataset_sha256,
        config_sha256=config.config_sha256,
        workload_sha256=config.workload_sha256,
        minimum_generation=config.minimum_generation,
        required_ancestor_commit_sha256=config.required_ancestor_commit_sha256,
        genesis_commit_sha256=config.genesis_commit_sha256,
        genesis_manifest_sha256=config.genesis_manifest_sha256,
        generation=config.expected_generation,
        global_step=config.expected_global_step,
        world_size=config.expected_world_size,
        pointer_status=config.expected_pointer_status,
        commit_sha256=config.expected_commit_sha256,
        manifest_sha256=config.expected_manifest_sha256,
        logical_state_sha256=config.expected_logical_state_sha256,
        cursor_epoch=cursor.epoch,
        cursor_batch=cursor.batch,
        cursor_sha256=step_cursor_sha256(epoch=cursor.epoch, batch=cursor.batch),
        replayed_batches=config.expected_replayed_batches,
        chain_length=config.expected_generation + 1,
        latest_generation=0,
        latest_commit_sha256=config.expected_latest_commit_sha256,
        latest_manifest_sha256=config.expected_latest_manifest_sha256,
    )


def _recovery_observation(
    config: DemoRecoveryConfig,
    *,
    process_pid: int,
) -> FreshRecoveryObservation:
    evidence = _recovery_evidence(config, process_pid=process_pid)
    return FreshRecoveryObservation(
        evidence=evidence,
        process_pid=process_pid,
        returncode=0,
        stdout=encode_recovery_evidence(evidence),
        stderr=b"",
        reaped=True,
        stdout_truncated=False,
        stdout_complete=True,
        stderr_truncated=False,
        stderr_complete=True,
        output_closed=True,
    )


@pytest.fixture(scope="module")
def workload_case() -> tuple[FashionMNISTWorkload, CheckpointExpectations]:
    split = FashionMNISTSplit(
        name="train",
        count=60_000,
        rows=IMAGE_ROWS,
        columns=IMAGE_COLUMNS,
        pixels=bytes(60_000 * IMAGE_ROWS * IMAGE_COLUMNS),
        labels=bytes(index % 10 for index in range(60_000)),
    )
    workload = FashionMNISTWorkload(
        split,
        tuple(range(DEMO_SUBSET_COUNT)),
        run_seed=DEMO_RUN_SEED,
        model_seed=DEMO_MODEL_SEED,
        source_commit=FASHION_MNIST_COMMIT,
    )
    ledger = DataLedger(
        workload.sample_ids,
        run_seed=workload.run_seed,
        dataset_sha256=workload.dataset_sha256,
        config_sha256=workload.config_sha256,
    )
    expectations = CheckpointExpectations(
        run_id=_RUN_ID,
        config_sha256=workload.config_sha256,
        dataset_sha256=workload.dataset_sha256,
        ledger=ledger,
        model_spec=workload.model_spec,
        optimizer=workload.adamw,
    )
    return workload, expectations


def _inputs(
    barrier: DemoCrashBarrier,
    workload_case: tuple[FashionMNISTWorkload, CheckpointExpectations],
) -> DemoAuditBuilderInputs:
    workload, expectations = workload_case
    ledger = expectations.ledger
    cursor0 = DataLedger.initial_cursor()
    cursor1 = ledger.next_cursor(cursor0)
    cursor2 = ledger.next_cursor(cursor1)
    cursor3 = ledger.next_cursor(cursor2)
    genesis_candidate = make_candidate(
        expectations,
        generation=0,
        cursor=cursor1,
        target_world_size=4,
        parameter_value=0.1,
        first_moment_value=0.01,
        second_moment_value=0.02,
    )
    genesis_head = _head(expectations, (genesis_candidate,), genesis_candidate)
    step2_candidate = make_candidate(
        expectations,
        generation=1,
        cursor=cursor2,
        target_world_size=4,
        parameter_value=0.2,
        first_moment_value=0.03,
        second_moment_value=0.04,
        parent=genesis_candidate,
    )
    candidate_publication = prepare_training_publication(
        _state(
            step2_candidate,
            source_root=genesis_candidate.manifest.roots.logical_state_sha256,
        ),
        genesis_head,
        expectations,
    )
    published_candidate = _publication_candidate(candidate_publication)
    step3_candidate = make_candidate(
        expectations,
        generation=2,
        cursor=cursor3,
        target_world_size=4,
        parameter_value=0.3,
        first_moment_value=0.05,
        second_moment_value=0.06,
        parent=published_candidate,
    )
    installed = barrier is DemoCrashBarrier.COMMIT_AFTER_RENAME
    reference_candidate = step3_candidate if installed else published_candidate
    reference_candidates = (
        (genesis_candidate, published_candidate, step3_candidate)
        if installed
        else (genesis_candidate, published_candidate)
    )
    reference_head = _head(
        expectations,
        reference_candidates,
        reference_candidate,
    )
    selected_candidates = (
        (genesis_candidate, published_candidate) if installed else (genesis_candidate,)
    )
    selected_head = _head(expectations, selected_candidates, genesis_candidate)
    reshard_publication = prepare_offline_reshard_publication(
        selected_head,
        expectations,
        target_world_size=3,
    )
    reshard_candidate = _publication_candidate(reshard_publication)
    reshard_head = _head(
        expectations,
        (*selected_candidates, reshard_candidate),
        reshard_candidate,
    )
    target_candidate = step3_candidate if installed else published_candidate
    recovered_w4_state = _state(
        target_candidate,
        source_root=selected_head.manifest.roots.logical_state_sha256,
        world_size=4,
    )
    target_state = _state(
        target_candidate,
        source_root=reshard_head.manifest.roots.logical_state_sha256,
        world_size=3,
    )
    final_publication = prepare_training_publication(
        target_state,
        reshard_head,
        expectations,
    )
    final_candidate = _publication_candidate(final_publication)
    final_head = _head(
        expectations,
        (*selected_candidates, reshard_candidate, final_candidate),
        final_candidate,
    )

    cold_plan = ledger.plan(cursor0, world_size=4)
    step2_plan = ledger.plan(cursor1, world_size=4)
    step3_plan = ledger.plan(cursor2, world_size=4)
    recovered_w4_plan = ledger.plan(selected_head.manifest.data_cursor.cursor, world_size=4)
    continuation_plan = ledger.plan(selected_head.manifest.data_cursor.cursor, world_size=3)
    clusters = DemoClusterResults(
        w4_cold=_cluster(
            cold_plan,
            _state(genesis_candidate, source_root=None),
            run_id=expectations.run_id,
            group=AuditWorkerGroup.W4_COLD,
            initial_logical_root="0" * 64,
            pid_base=1_100,
        ),
        w4_step2=_cluster(
            step2_plan,
            _state(
                published_candidate,
                source_root=genesis_head.manifest.roots.logical_state_sha256,
            ),
            run_id=expectations.run_id,
            group=AuditWorkerGroup.W4_STEP2,
            initial_logical_root=genesis_head.manifest.roots.logical_state_sha256,
            pid_base=1_200,
        ),
        w4_step3=_cluster(
            step3_plan,
            _state(
                step3_candidate,
                source_root=published_candidate.manifest.roots.logical_state_sha256,
            ),
            run_id=expectations.run_id,
            group=AuditWorkerGroup.W4_STEP3,
            initial_logical_root=published_candidate.manifest.roots.logical_state_sha256,
            pid_base=1_300,
        ),
        w4_recovered=_cluster(
            recovered_w4_plan,
            recovered_w4_state,
            run_id=expectations.run_id,
            group=AuditWorkerGroup.W4_RECOVERED,
            initial_logical_root=selected_head.manifest.roots.logical_state_sha256,
            pid_base=1_400,
        ),
        w3_continuation=_cluster(
            continuation_plan,
            target_state,
            run_id=expectations.run_id,
            group=AuditWorkerGroup.W3_CONTINUATION,
            initial_logical_root=reshard_head.manifest.roots.logical_state_sha256,
            pid_base=1_500,
        ),
    )
    publisher_config = DemoPublisherConfig(
        checkpoint_root=_CHECKPOINT_ROOT,
        cache_directory=_CACHE_ROOT,
        run_id=expectations.run_id,
        run_seed=workload.run_seed,
        model_seed=workload.model_seed,
        subset_count=len(workload.sample_ids),
        dataset_sha256=workload.dataset_sha256,
        config_sha256=workload.config_sha256,
        workload_sha256=workload.workload_sha256,
        parent_commit_sha256=genesis_head.head.commit_sha256,
        parent_manifest_sha256=genesis_head.head.verified_manifest.manifest_sha256,
        expected_candidate_commit_sha256=commit_sha256(published_candidate.commit),
        expected_candidate_manifest_sha256=manifest_sha256(published_candidate.manifest),
        expected_candidate_logical_state_sha256=(
            published_candidate.manifest.roots.logical_state_sha256
        ),
    )
    full_events = publication_fault_events(candidate_publication)
    target_barrier = barrier.checkpoint_barrier
    target_index = next(
        index for index, event in enumerate(full_events) if event.barrier is target_barrier
    )
    transcript = full_events[: target_index + 1]
    crash = PublisherCrashEvidence(
        status=WorkerStatus(
            rank=0,
            argv=("/python", "publisher"),
            pid=1_001,
            running=False,
            returncode=-9,
            stderr=b"",
            stderr_bytes_seen=0,
            stderr_truncated=False,
            stderr_complete=True,
            stderr_drain_error=None,
        ),
        transcript=transcript,
        acknowledged_events=len(transcript) - 1,
        target_barrier=target_barrier,
        reaped=True,
        control_closed=True,
    )
    selected_commit, selected_manifest = (
        (commit_sha256(published_candidate.commit), manifest_sha256(published_candidate.manifest))
        if installed
        else (commit_sha256(genesis_candidate.commit), manifest_sha256(genesis_candidate.manifest))
    )
    recovery_config = DemoRecoveryConfig(
        barrier=barrier,
        checkpoint_root=_CHECKPOINT_ROOT,
        cache_directory=_CACHE_ROOT,
        run_id=expectations.run_id,
        run_seed=workload.run_seed,
        model_seed=workload.model_seed,
        subset_count=len(workload.sample_ids),
        dataset_sha256=workload.dataset_sha256,
        config_sha256=workload.config_sha256,
        workload_sha256=workload.workload_sha256,
        minimum_generation=1 if installed else 0,
        required_ancestor_commit_sha256=selected_commit,
        genesis_commit_sha256=commit_sha256(genesis_candidate.commit),
        genesis_manifest_sha256=manifest_sha256(genesis_candidate.manifest),
        expected_generation=1 if installed else 0,
        expected_global_step=2 if installed else 1,
        expected_world_size=4,
        expected_pointer_status="stale" if installed else "current",
        expected_commit_sha256=selected_commit,
        expected_manifest_sha256=selected_manifest,
        expected_logical_state_sha256=selected_head.manifest.roots.logical_state_sha256,
        expected_latest_commit_sha256=commit_sha256(genesis_candidate.commit),
        expected_latest_manifest_sha256=manifest_sha256(genesis_candidate.manifest),
        expected_replayed_batches=0 if installed else 1,
    )
    recovery_observation = _recovery_observation(recovery_config, process_pid=1_002)
    reference_evaluation = _evaluated_evidence(
        run_id=expectations.run_id,
        generation=reference_candidate.manifest.generation,
        commit=commit_sha256(reference_candidate.commit),
        manifest=manifest_sha256(reference_candidate.manifest),
        global_step=reference_candidate.manifest.global_step,
        config_sha256=expectations.config_sha256,
        dataset_sha256=expectations.dataset_sha256,
        model_schema_sha256=expectations.model_spec.sha256,
        roots=reference_candidate.manifest.roots,
    )
    recovered_evaluation = _evaluated_evidence(
        run_id=expectations.run_id,
        generation=final_head.manifest.generation,
        commit=final_head.head.commit_sha256,
        manifest=final_head.head.verified_manifest.manifest_sha256,
        global_step=final_head.manifest.global_step,
        config_sha256=expectations.config_sha256,
        dataset_sha256=expectations.dataset_sha256,
        model_schema_sha256=expectations.model_spec.sha256,
        roots=final_head.manifest.roots,
    )
    continuation = (
        (clusters.w4_cold.committed_plan, clusters.w3_continuation.committed_plan)
        if not installed
        else (
            clusters.w4_cold.committed_plan,
            clusters.w4_step2.committed_plan,
            clusters.w3_continuation.committed_plan,
        )
    )
    recovered = (
        (clusters.w4_cold.committed_plan, clusters.w4_recovered.committed_plan)
        if not installed
        else (
            clusters.w4_cold.committed_plan,
            clusters.w4_step2.committed_plan,
            clusters.w4_recovered.committed_plan,
        )
    )
    baseline = (
        (clusters.w4_cold.committed_plan, clusters.w4_step2.committed_plan)
        if not installed
        else (
            clusters.w4_cold.committed_plan,
            clusters.w4_step2.committed_plan,
            clusters.w4_step3.committed_plan,
        )
    )
    environment = DemoEnvironmentSnapshot(
        git_revision="b" * 40,
        git_dirty=False,
        python_version="3.14.0",
        torch_version="2.13.0+cpu",
        platform="Linux-x86_64",
        kernel="6.8.0",
        cpu_count=8,
        intra_op_threads=1,
        inter_op_threads=1,
    )
    return DemoAuditBuilderInputs(
        invocation=DemoInvocationObservation(
            invocation_id=_INVOCATION_ID,
            argv=("shardlift", "killer-demo", "--barrier", barrier.value),
            started_at_utc="2026-07-17T12:00:00Z",
            finished_at_utc="2026-07-17T12:01:00Z",
            timings=DemoPhaseTimings(
                baseline_seconds=1.0,
                fault_seconds=2.0,
                recovery_seconds=3.0,
                reshard_seconds=4.0,
                continuation_seconds=5.0,
            ),
        ),
        environment=DemoEnvironmentObservation(start=environment, end=environment),
        dataset_files=tuple(
            DemoDatasetFileObservation(
                filename=resource.filename,
                sha256=resource.sha256,
                compressed_bytes=100 + index,
            )
            for index, resource in enumerate(FASHION_MNIST_RESOURCES)
        ),
        clusters=clusters,
        checkpoints=DemoCheckpointArtifacts(
            genesis_head=genesis_head,
            candidate_publication=candidate_publication,
            reference_head=reference_head,
            publisher_config=publisher_config,
            publisher_crash=crash,
            recovery_config=recovery_config,
            recovery_observation=recovery_observation,
            latest_before_crash=cast(LatestPointer, genesis_head.latest),
            recovered_head=selected_head,
            reshard_publication=reshard_publication,
            reshard_head=reshard_head,
            final_publication=final_publication,
            final_head=final_head,
        ),
        ledger_paths=DemoLedgerPaths(
            baseline=baseline,
            recovered=recovered,
            continued=continuation,
        ),
        expectations=expectations,
        workload=workload,
        reference_evaluation=reference_evaluation,
        recovered_evaluation=recovered_evaluation,
    )


@pytest.mark.parametrize(
    "barrier",
    [
        DemoCrashBarrier.COMMIT_AFTER_FILE_FSYNC,
        DemoCrashBarrier.COMMIT_AFTER_RENAME,
    ],
)
def test_builder_constructs_exact_canonical_audit_for_both_crash_outcomes(
    barrier: DemoCrashBarrier,
    workload_case: tuple[FashionMNISTWorkload, CheckpointExpectations],
) -> None:
    inputs = _inputs(barrier, workload_case)

    audit = build_killer_demo_audit(inputs)

    installed = barrier is DemoCrashBarrier.COMMIT_AFTER_RENAME
    assert audit.body.checkpoints.candidate_installed is installed
    assert audit.body.checkpoints.replayed_steps == (0 if installed else 1)
    assert audit.body.checkpoints.final.global_step == (3 if installed else 2)
    assert audit.body.checkpoints.reference == builder_module._checkpoint_identity(
        inputs.checkpoints.reference_head
    )
    assert audit.body.checkpoints.reference.world_size == 4
    assert audit.body.states.recovered_w4.world_size == 4
    assert (
        audit.body.states.recovered_w4.logical_state_sha256
        == audit.body.states.final_w3.logical_state_sha256
    )
    observation = inputs.checkpoints.recovery_observation
    assert audit.body.processes.recovery.pid == observation.process_pid
    assert (
        audit.body.processes.recovery.evidence_sha256
        == hashlib.sha256(observation.stdout).hexdigest()
    )
    assert audit.body.processes.recovery.evidence_bytes_seen == len(observation.stdout)
    assert audit.body.resources.checkpoint_object_count == 84
    final = inputs.checkpoints.final_publication
    manifest = final.plan.manifest
    expected_commit = CheckpointCommit(
        run_id=manifest.run_id,
        generation=manifest.generation,
        parent_commit_sha256=final.expected_parent.commit_sha256,
        parent_manifest_sha256=final.expected_parent.manifest_sha256,
        manifest_sha256=manifest_sha256(manifest),
        state_root_sha256=manifest.roots.logical_state_sha256,
    )
    assert audit.body.resources.checkpoint_bytes == (
        sum(len(encode_object_frame(item)) for item in final.plan.objects)
        + len(encode_manifest(manifest))
        + len(encode_commit(expected_commit))
    )
    assert tuple((worker.group, worker.rank) for worker in audit.body.processes.workers) == tuple(
        (group, rank)
        for group, world_size in (
            (AuditWorkerGroup.W4_COLD, 4),
            (AuditWorkerGroup.W4_STEP2, 4),
            (AuditWorkerGroup.W4_STEP3, 4),
            (AuditWorkerGroup.W4_RECOVERED, 4),
            (AuditWorkerGroup.W3_CONTINUATION, 3),
        )
        for rank in range(world_size)
    )


@pytest.mark.parametrize("barrier", tuple(DemoCrashBarrier))
def test_builder_rejects_relabeling_an_uninterrupted_launch_as_recovery(
    barrier: DemoCrashBarrier,
    workload_case: tuple[FashionMNISTWorkload, CheckpointExpectations],
) -> None:
    inputs = _inputs(barrier, workload_case)
    uninterrupted = (
        inputs.clusters.w4_step3
        if barrier is DemoCrashBarrier.COMMIT_AFTER_RENAME
        else inputs.clusters.w4_step2
    )
    changed = replace(
        inputs,
        clusters=replace(inputs.clusters, w4_recovered=uninterrupted),
        ledger_paths=replace(
            inputs.ledger_paths,
            recovered=inputs.ledger_paths.baseline,
        ),
    )

    with pytest.raises(DemoAuditBuilderError, match="launch fence"):
        build_killer_demo_audit(changed)


@pytest.mark.parametrize(
    "changes",
    (
        {"run_id": "f" * 64},
        {"session_id": "f" * 32},
        {"membership_epoch": 4},
    ),
)
def test_builder_rejects_forged_authenticated_launch_identity(
    changes: dict[str, object],
    workload_case: tuple[FashionMNISTWorkload, CheckpointExpectations],
) -> None:
    inputs = _inputs(DemoCrashBarrier.COMMIT_AFTER_FILE_FSYNC, workload_case)
    forged = _replace_hello_fence(inputs.clusters.w4_cold, **changes)

    with pytest.raises(DemoAuditBuilderError):
        build_killer_demo_audit(
            replace(
                inputs,
                clusters=replace(inputs.clusters, w4_cold=forged),
            )
        )


def test_invocation_argv_digest_uses_the_frozen_canonical_rule() -> None:
    argv = ("shardlift", "killer-demo", "--barrier", "commit-after-rename")
    expected = hashlib.sha256(
        encode_canonical_json(
            cast(
                JSONValue,
                {"argv": list(argv), "schema": DEMO_INVOCATION_ARGV_SCHEMA},
            )
        )
    ).hexdigest()
    assert invocation_argv_sha256(argv) == expected
    assert invocation_argv_sha256(argv) != invocation_argv_sha256(tuple(reversed(argv)))


def test_builder_rejects_cross_artifact_tampering(
    workload_case: tuple[FashionMNISTWorkload, CheckpointExpectations],
) -> None:
    inputs = _inputs(DemoCrashBarrier.COMMIT_AFTER_FILE_FSYNC, workload_case)
    mutations: list[DemoAuditBuilderInputs] = []
    mutations.append(replace(inputs, dataset_files=tuple(reversed(inputs.dataset_files))))
    mutations.append(
        replace(
            inputs,
            checkpoints=replace(
                inputs.checkpoints,
                reference_head=inputs.checkpoints.genesis_head,
            ),
        )
    )
    mutations.append(
        replace(
            inputs,
            checkpoints=replace(
                inputs.checkpoints,
                publisher_config=replace(
                    inputs.checkpoints.publisher_config,
                    expected_candidate_logical_state_sha256="f" * 64,
                ),
            ),
        )
    )
    mutations.append(
        replace(
            inputs,
            checkpoints=replace(
                inputs.checkpoints,
                latest_before_crash=make_latest(
                    _publication_candidate(inputs.checkpoints.candidate_publication)
                ),
            ),
        )
    )
    mutations.append(
        replace(
            inputs,
            ledger_paths=replace(
                inputs.ledger_paths,
                baseline=inputs.ledger_paths.continued,
            ),
        )
    )
    mutations.append(
        replace(
            inputs,
            ledger_paths=replace(
                inputs.ledger_paths,
                recovered=inputs.ledger_paths.continued,
            ),
        )
    )
    mutations.append(
        replace(
            inputs,
            clusters=replace(
                inputs.clusters,
                w4_step2=inputs.clusters.w4_step3,
            ),
        )
    )
    mutations.append(
        replace(
            inputs,
            clusters=replace(
                inputs.clusters,
                w4_recovered=replace(
                    inputs.clusters.w4_recovered,
                    initial_logical_root="f" * 64,
                ),
            ),
        )
    )
    for changed in mutations:
        with pytest.raises(DemoAuditBuilderError):
            build_killer_demo_audit(changed)


def test_file_fsync_rejects_forged_step3_sample_sequence(
    workload_case: tuple[FashionMNISTWorkload, CheckpointExpectations],
) -> None:
    inputs = _inputs(DemoCrashBarrier.COMMIT_AFTER_FILE_FSYNC, workload_case)
    step2_plan = inputs.clusters.w4_step2.committed_plan
    step3 = inputs.clusters.w4_step3
    forged_plan = replace(
        step3.committed_plan,
        sample_ids=step2_plan.sample_ids,
        slots=step2_plan.slots,
    )
    changed = replace(
        inputs,
        clusters=replace(inputs.clusters, w4_step3=replace(step3, committed_plan=forged_plan)),
    )

    with pytest.raises(DemoAuditBuilderError, match="uninterrupted W4 plans"):
        build_killer_demo_audit(changed)


def test_builder_rejects_reference_evaluation_source_crossbinding(
    workload_case: tuple[FashionMNISTWorkload, CheckpointExpectations],
) -> None:
    inputs = _inputs(DemoCrashBarrier.COMMIT_AFTER_RENAME, workload_case)
    head = inputs.checkpoints.reference_head
    wrong_source = _evaluated_evidence(
        run_id=inputs.expectations.run_id,
        generation=head.manifest.generation,
        commit="f" * 64,
        manifest=head.head.verified_manifest.manifest_sha256,
        global_step=head.manifest.global_step,
        config_sha256=inputs.expectations.config_sha256,
        dataset_sha256=inputs.expectations.dataset_sha256,
        model_schema_sha256=inputs.expectations.model_spec.sha256,
        roots=head.manifest.roots,
    )

    with pytest.raises(DemoAuditBuilderError, match="exact W4 checkpoint"):
        build_killer_demo_audit(replace(inputs, reference_evaluation=wrong_source))


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -1.0, -0.0, 1])
def test_phase_timings_reject_noncanonical_values(value: object) -> None:
    with pytest.raises(DemoAuditBuilderError):
        DemoPhaseTimings(
            baseline_seconds=cast(float, value),
            fault_seconds=0.0,
            recovery_seconds=0.0,
            reshard_seconds=0.0,
            continuation_seconds=0.0,
        )


def test_environment_must_be_stable_and_argv_is_bounded() -> None:
    snapshot = DemoEnvironmentSnapshot(
        git_revision="a" * 40,
        git_dirty=False,
        python_version="3.14",
        torch_version="2.13",
        platform="Linux",
        kernel="6.8",
        cpu_count=1,
        intra_op_threads=1,
        inter_op_threads=1,
    )
    with pytest.raises(DemoAuditBuilderError, match="changed"):
        DemoEnvironmentObservation(
            start=snapshot,
            end=replace(snapshot, cpu_count=2),
        )
    for argv in ((), ("",), cast(tuple[str, ...], ("ok", 1)), ("x",) * 65):
        with pytest.raises(DemoAuditBuilderError):
            invocation_argv_sha256(argv)


def test_module_import_is_torch_free() -> None:
    completed = subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            "-c",
            (
                "import sys; sys.path.insert(0, 'src'); "
                "import shardlift.demo_audit_builder; "
                "assert 'torch' not in sys.modules"
            ),
        ],
        check=False,
        cwd=Path.cwd(),
        capture_output=True,
        text=True,
        timeout=10.0,
    )
    assert completed.returncode == 0, completed.stderr


def test_builder_rejects_wrong_top_level_type() -> None:
    with pytest.raises(DemoAuditBuilderError, match="exact DemoAuditBuilderInputs"):
        build_killer_demo_audit(cast(DemoAuditBuilderInputs, object()))


@pytest.mark.parametrize(
    "operation",
    [
        lambda: builder_module._exact(1, str, name="value"),
        lambda: builder_module._plain_integer(True, name="value"),
        lambda: builder_module._plain_integer(-1, name="value"),
        lambda: builder_module._digest(1, name="value"),
        lambda: builder_module._digest("A" * 64, name="value"),
        lambda: builder_module._safe_text(1, name="value", maximum_bytes=8),
        lambda: builder_module._safe_text("\ud800", name="value", maximum_bytes=8),
        lambda: builder_module._safe_text("", name="value", maximum_bytes=8),
        lambda: builder_module._safe_text("x\n", name="value", maximum_bytes=8),
        lambda: builder_module._timestamp("not-a-time", name="value"),
        lambda: builder_module._timestamp("1969-01-01T00:00:00Z", name="value"),
        lambda: builder_module._nonnegative_float(1, name="value"),
    ],
)
def test_primitive_boundary_validators_fail_closed(
    operation: Callable[[], object],
) -> None:
    with pytest.raises(DemoAuditBuilderError):
        operation()


def test_invocation_metadata_rejects_invalid_identity_and_time_order() -> None:
    timings = DemoPhaseTimings(
        baseline_seconds=0.0,
        fault_seconds=0.0,
        recovery_seconds=0.0,
        reshard_seconds=0.0,
        continuation_seconds=0.0,
    )
    with pytest.raises(DemoAuditBuilderError, match="invocation_id"):
        DemoInvocationObservation(
            invocation_id="z" * 32,
            argv=("shardlift",),
            started_at_utc="2026-07-17T12:00:00Z",
            finished_at_utc="2026-07-17T12:00:00Z",
            timings=timings,
        )
    with pytest.raises(DemoAuditBuilderError, match="must not precede"):
        DemoInvocationObservation(
            invocation_id="a" * 32,
            argv=("shardlift",),
            started_at_utc="2026-07-17T12:00:01Z",
            finished_at_utc="2026-07-17T12:00:00Z",
            timings=timings,
        )


def test_argv_canonical_encoder_errors_are_normalized(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(builder_module, "encode_canonical_json", _raise_value_error)
    with pytest.raises(DemoAuditBuilderError, match="canonical budget"):
        invocation_argv_sha256(("shardlift",))


def test_environment_and_dataset_dtos_normalize_schema_errors() -> None:
    with pytest.raises(DemoAuditBuilderError, match="environment snapshot"):
        DemoEnvironmentSnapshot(
            git_revision="invalid",
            git_dirty=False,
            python_version="3.14",
            torch_version="2.13",
            platform="Linux",
            kernel="6.8",
            cpu_count=1,
            intra_op_threads=1,
            inter_op_threads=1,
        )
    with pytest.raises(DemoAuditBuilderError, match="dataset file observation"):
        DemoDatasetFileObservation(filename="", sha256="x", compressed_bytes=-1)


def test_plan_tuple_rejects_shape_type_and_deep_validation(
    monkeypatch: pytest.MonkeyPatch,
    workload_case: tuple[FashionMNISTWorkload, CheckpointExpectations],
) -> None:
    plan = workload_case[1].ledger.plan(DataLedger.initial_cursor(), world_size=4)
    with pytest.raises(DemoAuditBuilderError, match=r"1\.\.3"):
        builder_module._plan_tuple((), name="plans")
    with pytest.raises(DemoAuditBuilderError, match="exact BatchPlan"):
        builder_module._plan_tuple((object(),), name="plans")
    monkeypatch.setattr(BatchPlan, "__post_init__", _raise_value_error)
    with pytest.raises(DemoAuditBuilderError, match="invalid plan"):
        builder_module._plan_tuple((plan,), name="plans")


def test_builder_inputs_reject_non_observation_dataset_tuple(
    workload_case: tuple[FashionMNISTWorkload, CheckpointExpectations],
) -> None:
    inputs = _inputs(DemoCrashBarrier.COMMIT_AFTER_FILE_FSYNC, workload_case)
    with pytest.raises(DemoAuditBuilderError, match="dataset_files"):
        replace(
            inputs,
            dataset_files=cast(tuple[DemoDatasetFileObservation, ...], (object(),)),
        )


def test_head_and_publication_helpers_fail_closed(
    monkeypatch: pytest.MonkeyPatch,
    workload_case: tuple[FashionMNISTWorkload, CheckpointExpectations],
) -> None:
    inputs = _inputs(DemoCrashBarrier.COMMIT_AFTER_FILE_FSYNC, workload_case)
    checkpoints = inputs.checkpoints
    expectations = inputs.expectations
    with pytest.raises(DemoAuditBuilderError, match="factory-verified"):
        builder_module._validated_head(object(), expectations, name="head")
    with monkeypatch.context() as scoped:
        scoped.setattr(builder_module, "validate_verified_checkpoint_head", _raise_value_error)
        with pytest.raises(DemoAuditBuilderError, match="revalidation"):
            builder_module._validated_head(checkpoints.genesis_head, expectations, name="head")

    with pytest.raises(DemoAuditBuilderError, match="PreparedCheckpointPublication"):
        builder_module._validate_publication(
            object(), expectations, checkpoints.genesis_head, name="publication"
        )
    with pytest.raises(DemoAuditBuilderError, match="exact verified parent"):
        builder_module._validate_publication(
            checkpoints.candidate_publication,
            expectations,
            checkpoints.reshard_head,
            name="publication",
        )
    with monkeypatch.context() as scoped:
        scoped.setattr(builder_module, "verify_manifest", _raise_value_error)
        with pytest.raises(DemoAuditBuilderError, match="deep publication"):
            builder_module._validate_publication(
                checkpoints.candidate_publication,
                expectations,
                checkpoints.genesis_head,
                name="publication",
            )

    publication, commit, state = builder_module._validate_publication(
        checkpoints.candidate_publication,
        expectations,
        checkpoints.genesis_head,
        name="publication",
    )
    with pytest.raises(DemoAuditBuilderError, match="exact publication"):
        builder_module._bind_publication_head(
            publication,
            commit,
            state,
            checkpoints.genesis_head,
            name="publication",
        )


def test_workload_snapshot_rejects_types_failures_and_mismatched_expectations(
    monkeypatch: pytest.MonkeyPatch,
    workload_case: tuple[FashionMNISTWorkload, CheckpointExpectations],
) -> None:
    workload, expectations = workload_case
    with pytest.raises(DemoAuditBuilderError, match="expectations must"):
        builder_module._snapshot_workload_and_expectations(object(), workload)
    with pytest.raises(DemoAuditBuilderError, match="workload must"):
        builder_module._snapshot_workload_and_expectations(expectations, object())
    with monkeypatch.context() as scoped:
        scoped.setattr(builder_module, "validate_recovery_inputs", _raise_value_error)
        with pytest.raises(DemoAuditBuilderError, match="snapshotted"):
            builder_module._snapshot_workload_and_expectations(expectations, workload)

    mismatched_ledger = DataLedger(
        workload.sample_ids,
        run_seed=workload.run_seed,
        dataset_sha256="f" * 64,
        config_sha256=workload.config_sha256,
    )
    mismatched = CheckpointExpectations(
        run_id=expectations.run_id,
        config_sha256=workload.config_sha256,
        dataset_sha256="f" * 64,
        ledger=mismatched_ledger,
    )

    class _Selected:
        def __init__(self, selected: CheckpointExpectations) -> None:
            self.expectations = selected

    with monkeypatch.context() as scoped:
        scoped.setattr(
            builder_module,
            "validate_recovery_inputs",
            lambda _value: _Selected(mismatched),
        )
        with pytest.raises(DemoAuditBuilderError, match="does not bind"):
            builder_module._snapshot_workload_and_expectations(expectations, workload)


def test_cluster_helper_rejects_protocol_topology_channel_and_worker_tampering(
    monkeypatch: pytest.MonkeyPatch,
    workload_case: tuple[FashionMNISTWorkload, CheckpointExpectations],
) -> None:
    inputs = _inputs(DemoCrashBarrier.COMMIT_AFTER_FILE_FSYNC, workload_case)
    expectations = inputs.expectations
    result = inputs.clusters.w4_cold
    state = result.checkpoint_state(expectations)
    with pytest.raises(DemoAuditBuilderError, match="exact LocalClusterResult"):
        builder_module._cluster_state_and_workers(
            object(), expectations, AuditWorkerGroup.W4_COLD, world_size=4
        )
    with monkeypatch.context() as scoped:
        scoped.setattr(LocalClusterResult, "__post_init__", _raise_runtime_error)
        with pytest.raises(DemoAuditBuilderError, match="committed-state"):
            builder_module._cluster_state_and_workers(
                result, expectations, AuditWorkerGroup.W4_COLD, world_size=4
            )

    with monkeypatch.context() as scoped:
        scoped.setattr(LocalClusterResult, "__post_init__", lambda _self: None)
        scoped.setattr(
            LocalClusterResult,
            "checkpoint_state",
            lambda _self, _expectations: state,
        )
        short_workers = _unsafe_replace(result, workers=result.workers[:-1])
        with pytest.raises(DemoAuditBuilderError, match="committed-state"):
            builder_module._cluster_state_and_workers(
                short_workers, expectations, AuditWorkerGroup.W4_COLD, world_size=4
            )

        bad_events = replace(result.distributed_step.events, step_plans=0)
        event_step = replace(result.distributed_step, events=bad_events)
        incomplete_events = _unsafe_replace(result, distributed_step=event_step)
        with pytest.raises(DemoAuditBuilderError, match="semantic event counts"):
            builder_module._cluster_state_and_workers(
                incomplete_events,
                expectations,
                AuditWorkerGroup.W4_COLD,
                world_size=4,
            )

        short_step = _unsafe_replace(
            result.distributed_step,
            channel_bytes=result.distributed_step.channel_bytes[:-1],
        )
        short_channels = _unsafe_replace(result, distributed_step=short_step)
        with pytest.raises(DemoAuditBuilderError, match="channel evidence"):
            builder_module._cluster_state_and_workers(
                short_channels, expectations, AuditWorkerGroup.W4_COLD, world_size=4
            )

        invalid_workers = _unsafe_replace(
            result,
            workers=cast(tuple[WorkerEvidence, ...], (object(), *result.workers[1:])),
        )
        with pytest.raises(DemoAuditBuilderError, match="committed-state"):
            builder_module._cluster_state_and_workers(
                invalid_workers, expectations, AuditWorkerGroup.W4_COLD, world_size=4
            )

        bad_worker = _unsafe_replace(result.workers[0], stderr=b"tampered")
        incomplete = _unsafe_replace(result, workers=(bad_worker, *result.workers[1:]))
        with pytest.raises(DemoAuditBuilderError, match="success evidence"):
            builder_module._cluster_state_and_workers(
                incomplete, expectations, AuditWorkerGroup.W4_COLD, world_size=4
            )

        equal_delta = replace(
            result.distributed_step.channel_bytes[0],
            sent_frame_bytes=result.workers[0].sent_frame_bytes,
        )
        equal_step = replace(
            result.distributed_step,
            channel_bytes=(equal_delta, *result.distributed_step.channel_bytes[1:]),
        )
        equal_lifetime = _unsafe_replace(result, distributed_step=equal_step)
        with pytest.raises(DemoAuditBuilderError, match="success evidence"):
            builder_module._cluster_state_and_workers(
                equal_lifetime, expectations, AuditWorkerGroup.W4_COLD, world_size=4
            )


def test_cluster_accepts_real_shaped_lifetime_ipc_above_step_deltas(
    workload_case: tuple[FashionMNISTWorkload, CheckpointExpectations],
) -> None:
    inputs = _inputs(DemoCrashBarrier.COMMIT_AFTER_FILE_FSYNC, workload_case)
    result = inputs.clusters.w4_cold
    worker = replace(
        result.workers[0],
        sent_frame_bytes=1_904_388,
        received_frame_bytes=1_653_963,
    )
    delta = replace(
        result.distributed_step.channel_bytes[0],
        sent_frame_bytes=1_903_360,
        received_frame_bytes=1_653_017,
    )
    step = replace(
        result.distributed_step,
        channel_bytes=(delta, *result.distributed_step.channel_bytes[1:]),
    )
    observed = replace(result, distributed_step=step, workers=(worker, *result.workers[1:]))

    _, audit_workers = builder_module._cluster_state_and_workers(
        observed,
        inputs.expectations,
        AuditWorkerGroup.W4_COLD,
        world_size=4,
    )

    assert audit_workers[0].sent_frame_bytes == worker.sent_frame_bytes
    assert audit_workers[0].received_frame_bytes == worker.received_frame_bytes
    assert cast(int, delta.sent_frame_bytes) < worker.sent_frame_bytes
    assert cast(int, delta.received_frame_bytes) < worker.received_frame_bytes


def test_state_dataset_and_resource_helpers_reject_tampering(
    monkeypatch: pytest.MonkeyPatch,
    workload_case: tuple[FashionMNISTWorkload, CheckpointExpectations],
) -> None:
    inputs = _inputs(DemoCrashBarrier.COMMIT_AFTER_FILE_FSYNC, workload_case)
    final = inputs.checkpoints.final_publication
    final_head = inputs.checkpoints.final_head
    with pytest.raises(DemoAuditBuilderError, match="state does not match"):
        builder_module._require_state_matches(
            object(),
            world_size=3,
            global_step=final_head.manifest.global_step,
            cursor=final_head.manifest.data_cursor.cursor,
            object_state=final_head.object_state,
            roots=final_head.manifest.roots,
            name="final",
        )

    with pytest.raises(DemoAuditBuilderError, match="four pinned"):
        builder_module._validate_dataset_files(inputs.dataset_files[:-1])
    with pytest.raises(DemoAuditBuilderError, match="invalid type"):
        builder_module._validate_dataset_files(
            cast(tuple[DemoDatasetFileObservation, ...], (object(), *inputs.dataset_files[1:]))
        )
    with pytest.raises(DemoAuditBuilderError, match="pinned order"):
        builder_module._validate_dataset_files(tuple(reversed(inputs.dataset_files)))
    oversized = replace(
        inputs.dataset_files[0],
        compressed_bytes=FASHION_MNIST_RESOURCES[0].max_compressed_bytes + 1,
    )
    with pytest.raises(DemoAuditBuilderError, match="byte budget"):
        builder_module._validate_dataset_files((oversized, *inputs.dataset_files[1:]))

    commit = builder_module._publication_commit(final)
    short_plan = _unsafe_replace(final.plan, objects=final.plan.objects[:-1])
    short_publication = _unsafe_replace(final, plan=short_plan)
    with pytest.raises(DemoAuditBuilderError, match="exactly 84"):
        builder_module._final_generation_resources(short_publication, commit)
    monkeypatch.setattr(builder_module, "encode_object_frame", _raise_value_error)
    with pytest.raises(DemoAuditBuilderError, match="cannot be encoded"):
        builder_module._final_generation_resources(final, commit)


def test_public_wrapper_normalizes_unexpected_protocol_failures(
    monkeypatch: pytest.MonkeyPatch,
    workload_case: tuple[FashionMNISTWorkload, CheckpointExpectations],
) -> None:
    inputs = _inputs(DemoCrashBarrier.COMMIT_AFTER_FILE_FSYNC, workload_case)
    monkeypatch.setattr(builder_module, "_build", _raise_runtime_error)
    with pytest.raises(DemoAuditBuilderError, match="production artifacts"):
        build_killer_demo_audit(inputs)


def _install_fast_checkpoint_prefix(
    monkeypatch: pytest.MonkeyPatch,
    inputs: DemoAuditBuilderInputs,
) -> None:
    def snapshot(
        _expectations: object,
        _workload: object,
    ) -> tuple[CheckpointExpectations, FashionMNISTWorkload]:
        return inputs.expectations, inputs.workload

    def head(
        value: object,
        _expectations: CheckpointExpectations,
        *,
        name: str,
    ) -> VerifiedCheckpointHead:
        del name
        return cast(VerifiedCheckpointHead, value)

    def publication(
        value: object,
        _expectations: CheckpointExpectations,
        _parent: VerifiedCheckpointHead,
        *,
        name: str,
    ) -> tuple[PreparedCheckpointPublication, CheckpointCommit, ManifestObjectState]:
        selected = cast(PreparedCheckpointPublication, value)
        object_states = {
            "candidate_publication": (
                inputs.checkpoints.reference_head.chain[1].verified_manifest.object_state
            ),
            "reshard_publication": inputs.checkpoints.reshard_head.object_state,
            "final_publication": inputs.checkpoints.final_head.object_state,
        }
        return (
            selected,
            builder_module._publication_commit(selected),
            object_states[name],
        )

    monkeypatch.setattr(builder_module, "_snapshot_workload_and_expectations", snapshot)
    monkeypatch.setattr(builder_module, "_validated_head", head)
    monkeypatch.setattr(builder_module, "_validate_publication", publication)


def test_build_exact_type_and_canonical_failure_gates(
    monkeypatch: pytest.MonkeyPatch,
    workload_case: tuple[FashionMNISTWorkload, CheckpointExpectations],
) -> None:
    inputs = _inputs(DemoCrashBarrier.COMMIT_AFTER_FILE_FSYNC, workload_case)
    checkpoints = inputs.checkpoints
    _install_fast_checkpoint_prefix(monkeypatch, inputs)

    invalid_fields = (
        replace(
            checkpoints,
            publisher_config=cast(DemoPublisherConfig, object()),
        ),
        replace(
            checkpoints,
            recovery_observation=cast(FreshRecoveryObservation, object()),
        ),
        replace(
            checkpoints,
            publisher_crash=cast(PublisherCrashEvidence, object()),
        ),
        replace(
            checkpoints,
            latest_before_crash=cast(LatestPointer, object()),
        ),
    )
    for changed_checkpoints in invalid_fields:
        with pytest.raises(DemoAuditBuilderError):
            build_killer_demo_audit(replace(inputs, checkpoints=changed_checkpoints))

    with monkeypatch.context() as scoped:
        _install_fast_checkpoint_prefix(scoped, inputs)
        scoped.setattr(builder_module, "encode_publisher_config", _raise_value_error)
        with pytest.raises(DemoAuditBuilderError, match="publisher_config"):
            build_killer_demo_audit(inputs)

    with monkeypatch.context() as scoped:
        _install_fast_checkpoint_prefix(scoped, inputs)
        scoped.setattr(builder_module, "validate_recovery_evidence", _raise_value_error)
        with pytest.raises(DemoAuditBuilderError, match="trusted binding"):
            build_killer_demo_audit(inputs)

    with monkeypatch.context() as scoped:
        _install_fast_checkpoint_prefix(scoped, inputs)
        scoped.setattr(
            builder_module,
            "validate_recovery_evidence",
            lambda *_args, **_kwargs: None,
        )
        changed_config = replace(
            checkpoints.recovery_config,
            checkpoint_root=Path("/different/checkpoint-root"),
        )
        changed = replace(
            inputs,
            checkpoints=replace(checkpoints, recovery_config=changed_config),
        )
        with pytest.raises(DemoAuditBuilderError, match="publisher/workload/genesis"):
            build_killer_demo_audit(changed)

    with monkeypatch.context() as scoped:
        _install_fast_checkpoint_prefix(scoped, inputs)
        scoped.setattr(PublisherCrashEvidence, "__post_init__", _raise_runtime_error)
        with pytest.raises(DemoAuditBuilderError, match="crash evidence"):
            build_killer_demo_audit(inputs)

    with monkeypatch.context() as scoped:
        _install_fast_checkpoint_prefix(scoped, inputs)
        scoped.setattr(builder_module, "publication_fault_events", lambda _value: ())
        with pytest.raises(DemoAuditBuilderError, match="transcript"):
            build_killer_demo_audit(inputs)

    with monkeypatch.context() as scoped:
        _install_fast_checkpoint_prefix(scoped, inputs)
        scoped.setattr(PublisherCrashEvidence, "__post_init__", lambda _self: None)
        other_barrier = DemoCrashBarrier.COMMIT_AFTER_RENAME.checkpoint_barrier
        wrong_barrier = _unsafe_replace(
            checkpoints.publisher_crash,
            target_barrier=other_barrier,
        )
        changed = replace(
            inputs,
            checkpoints=replace(checkpoints, publisher_crash=wrong_barrier),
        )
        with pytest.raises(DemoAuditBuilderError, match="barrier differs"):
            build_killer_demo_audit(changed)

    with monkeypatch.context() as scoped:
        _install_fast_checkpoint_prefix(scoped, inputs)
        scoped.setattr(builder_module, "encode_latest", _raise_value_error)
        with pytest.raises(DemoAuditBuilderError, match="latest_before_crash"):
            build_killer_demo_audit(inputs)


def test_build_rejects_recovered_head_crossbinding(
    monkeypatch: pytest.MonkeyPatch,
    workload_case: tuple[FashionMNISTWorkload, CheckpointExpectations],
) -> None:
    inputs = _inputs(DemoCrashBarrier.COMMIT_AFTER_RENAME, workload_case)
    _install_fast_checkpoint_prefix(monkeypatch, inputs)
    changed = replace(
        inputs,
        checkpoints=replace(
            inputs.checkpoints,
            recovered_head=inputs.checkpoints.genesis_head,
        ),
    )
    with pytest.raises(DemoAuditBuilderError, match="selected head"):
        build_killer_demo_audit(changed)


def test_remaining_success_returns_and_stage_semantics(
    monkeypatch: pytest.MonkeyPatch,
    workload_case: tuple[FashionMNISTWorkload, CheckpointExpectations],
) -> None:
    assert builder_module._plain_integer(7, name="value") == 7
    assert builder_module._digest("a" * 64, name="value") == "a" * 64
    inputs = _inputs(DemoCrashBarrier.COMMIT_AFTER_FILE_FSYNC, workload_case)

    with monkeypatch.context() as scoped:
        _install_fast_checkpoint_prefix(scoped, inputs)

        def stale_genesis(
            value: object,
            _expectations: CheckpointExpectations,
            *,
            name: str,
        ) -> VerifiedCheckpointHead:
            selected = cast(VerifiedCheckpointHead, value)
            return (
                _unsafe_replace(selected, pointer_status=PointerStatus.STALE)
                if name == "genesis_head"
                else selected
            )

        scoped.setattr(builder_module, "_validated_head", stale_genesis)
        with pytest.raises(DemoAuditBuilderError, match="step-one snapshot"):
            build_killer_demo_audit(inputs)

    candidate = inputs.checkpoints.candidate_publication
    short_candidate = _unsafe_replace(
        candidate,
        plan=_unsafe_replace(candidate.plan, objects=candidate.plan.objects[:-1]),
    )
    changed_candidate = replace(
        inputs,
        checkpoints=replace(
            inputs.checkpoints,
            candidate_publication=short_candidate,
        ),
    )
    with monkeypatch.context() as scoped:
        _install_fast_checkpoint_prefix(scoped, changed_candidate)
        with pytest.raises(DemoAuditBuilderError, match="step-two commit"):
            build_killer_demo_audit(changed_candidate)

    with monkeypatch.context() as scoped:
        _install_fast_checkpoint_prefix(scoped, inputs)
        scoped.setattr(builder_module, "_bind_publication_head", lambda *_args, **_kwargs: None)
        scoped.setattr(builder_module, "DEMO_RECOVERY_WORLD_SIZE", 99)
        with pytest.raises(DemoAuditBuilderError, match="preserve selected W4 state"):
            build_killer_demo_audit(inputs)

    final = inputs.checkpoints.final_publication
    wrong_lineage = _unsafe_replace(
        final.plan.manifest.lineage,
        operation="offline_reshard",
    )
    wrong_manifest = _unsafe_replace(final.plan.manifest, lineage=wrong_lineage)
    wrong_final = _unsafe_replace(
        final,
        plan=_unsafe_replace(final.plan, manifest=wrong_manifest),
    )
    final_commit = builder_module._publication_commit(final)
    changed_final = replace(
        inputs,
        checkpoints=replace(inputs.checkpoints, final_publication=wrong_final),
    )
    with monkeypatch.context() as scoped:
        _install_fast_checkpoint_prefix(scoped, changed_final)
        fast_publication = builder_module._validate_publication

        def select_final_publication(
            value: object,
            expectations: CheckpointExpectations,
            parent: VerifiedCheckpointHead,
            *,
            name: str,
        ) -> tuple[PreparedCheckpointPublication, CheckpointCommit, ManifestObjectState]:
            if name == "final_publication":
                return wrong_final, final_commit, inputs.checkpoints.final_head.object_state
            return fast_publication(value, expectations, parent, name=name)

        scoped.setattr(builder_module, "_validate_publication", select_final_publication)
        scoped.setattr(builder_module, "_bind_publication_head", lambda *_args, **_kwargs: None)
        with pytest.raises(DemoAuditBuilderError, match="next W3 training checkpoint"):
            build_killer_demo_audit(changed_final)


def test_golden_audit_bytes_are_stable(
    workload_case: tuple[FashionMNISTWorkload, CheckpointExpectations],
) -> None:
    audit = build_killer_demo_audit(
        _inputs(DemoCrashBarrier.COMMIT_AFTER_FILE_FSYNC, workload_case)
    )
    assert (
        hashlib.sha256(encode_audit(audit)).hexdigest()
        == "66011b75bd6beed3d417cecf2e9255beb8f08cc6c71ec8cb870a661929bc88ac"
    )
