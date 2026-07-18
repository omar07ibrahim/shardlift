from __future__ import annotations

import hashlib
import os
import secrets
import stat
import struct
import subprocess
import sys
import tempfile
import time
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest
from helpers.fashion_mnist_fixture import deterministic_fashion_mnist_workload

import shardlift.demo_orchestrator as orchestrator
from shardlift.checkpoint_authority import (
    CheckpointExpectations,
    PointerStatus,
    RollbackAnchors,
    VerifiedCheckpointHead,
)
from shardlift.checkpoint_plans import PreparedCheckpointPublication
from shardlift.checkpoint_store import CheckpointStore
from shardlift.coordinator_candidate import (
    PreparedCandidateExpectations,
    encode_prepared_candidate,
    prepared_candidate_sha256,
)
from shardlift.coordinator_evidence import (
    ChannelEvidenceContext,
    ChannelEvidenceExpectations,
    ChannelEvidenceSnapshot,
    ChannelHelloEvidence,
    ChannelWorkerEvidence,
    CoordinatorChannelEvidence,
    StepChannelByteEvidence,
    accepted_worker_evidence_sha256,
    encode_channel_evidence,
)
from shardlift.coordinator_supervisor import (
    CoordinatorChildStatus,
    CoordinatorStepEvidence,
    CoordinatorSupervisorCleanupEvidence,
)
from shardlift.coordinator_wire import (
    CoordinatorProcessConfig,
    CoordinatorRecoverySource,
    ReadyLifecyclePayload,
    RosterLifecyclePayload,
    WorkerRosterEntry,
    coordinator_roster_sha256,
)
from shardlift.demo_artifacts import (
    AUDIT_FILENAME,
    RECOVERED_EVALUATION_FILENAME,
    RECOVERY_EVIDENCE_FILENAME,
    REFERENCE_EVALUATION_FILENAME,
    DemoArtifactBundle,
    verify_bundle,
)
from shardlift.demo_audit_builder import DemoClusterResults
from shardlift.distributed_step import PreparedStepCandidate
from shardlift.fashion_mnist import FASHION_MNIST_RESOURCES
from shardlift.killer_demo import (
    DEMO_SCAN_LIMITS,
    DemoCrashBarrier,
    KillerDemoConfig,
    ProductionWorkerCommand,
    SourceCheckout,
)
from shardlift.ledger import LOGICAL_SLOT_COUNT, DataLedger, LedgerCursor
from shardlift.messages import (
    ControlKind,
    ControlMessage,
    encode_control_message,
    step_cursor_sha256,
)
from shardlift.processes import WorkerStatus
from shardlift.state_roots import (
    ChunkPayload,
    StateRootRegistry,
    TensorAdamWChunkState,
    logical_run_state_root,
    model_state_root_from_chunks,
    optimizer_state_root,
    training_state_root_from_payloads,
)
from shardlift.tensor_runtime import configure_deterministic_torch
from shardlift.workload import FashionMNISTWorkload

_REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
_CACHE_DIRECTORY = (_REPOSITORY_ROOT / "data" / "fashion-mnist").resolve()


def _config(
    base: Path,
    *,
    barrier: DemoCrashBarrier = DemoCrashBarrier.COMMIT_AFTER_FILE_FSYNC,
    run_directory: Path | None = None,
    cache_directory: Path | None = None,
) -> KillerDemoConfig:
    return KillerDemoConfig(
        run_directory=(base / "run" if run_directory is None else run_directory),
        cache_directory=(base / "cache" if cache_directory is None else cache_directory),
        barrier=barrier,
    )


def _coordinator_material(
    base: Path,
) -> tuple[
    FashionMNISTWorkload,
    CoordinatorProcessConfig,
    CoordinatorStepEvidence,
]:
    workload = deterministic_fashion_mnist_workload(
        fixture_seed=109,
        run_seed=223,
        model_seed=311,
    )
    layout_config = _config(base)
    layout = orchestrator._create_run_layout(layout_config)
    command = ProductionWorkerCommand(
        cache_directory=layout_config.cache_directory,
        subset_count=len(workload.sample_ids),
        run_seed=workload.run_seed,
    )
    run_id = orchestrator._run_id(workload)
    session_id = "b" * 32
    config = orchestrator._coordinator_process_config(
        workload,
        world_size=2,
        layout=layout,
        command=command,
        run_id=run_id,
        session_id=session_id,
        membership_epoch=7,
        timeout_seconds=2.0,
    )
    coordinator_pid = os.getpid() + 10_000
    ready = ReadyLifecyclePayload(
        coordinator_pid=coordinator_pid,
        coordinator_uid=config.supervisor_uid,
        coordinator_gid=config.supervisor_gid,
        run_id=config.run_id,
        session_id=config.session_id,
        membership_epoch=config.membership_epoch,
        world_size=config.world_size,
        socket_path=os.fspath(config.runtime_directory / f"{config.session_id}.sock"),
        socket_device=31,
        socket_inode=41,
        model_schema_sha256=workload.model_spec.sha256,
        prior_global_step=0,
        prior_cursor_epoch=0,
        prior_cursor_batch=0,
        prior_logical_state_sha256="1" * 64,
        restore_required=False,
    )
    roster_workers = tuple(
        WorkerRosterEntry(
            rank=rank,
            pid=coordinator_pid + rank + 1,
            uid=config.supervisor_uid,
            gid=config.supervisor_gid,
        )
        for rank in range(config.world_size)
    )
    roster = RosterLifecyclePayload(
        run_id=config.run_id,
        session_id=config.session_id,
        membership_epoch=config.membership_epoch,
        world_size=config.world_size,
        roster_sha256=coordinator_roster_sha256(
            run_id=config.run_id,
            session_id=config.session_id,
            membership_epoch=config.membership_epoch,
            world_size=config.world_size,
            workers=roster_workers,
        ),
        workers=roster_workers,
    )
    context = ChannelEvidenceContext(ready=ready, roster=roster)
    channel_workers = tuple(
        ChannelWorkerEvidence(
            rank=worker.rank,
            peer_pid=worker.pid,
            peer_uid=worker.uid,
            peer_gid=worker.gid,
            sent_frame_bytes=1_000 + worker.rank,
            received_frame_bytes=2_000 + worker.rank,
            channel_closed=True,
            hello=ChannelHelloEvidence(
                run_id=config.run_id,
                session_id=config.session_id,
                membership_epoch=config.membership_epoch,
                worker_id=f"worker-{worker.rank:03d}",
                rank=worker.rank,
                world_size=config.world_size,
                step=0,
            ),
            hello_control_sha256=hashlib.sha256(
                encode_control_message(
                    ControlMessage(
                        ControlKind.HELLO,
                        {
                            "model_schema_sha256": ready.model_schema_sha256,
                            "pid": worker.pid,
                            "uid": worker.uid,
                        },
                    )
                )
            ).hexdigest(),
        )
        for worker in roster_workers
    )
    snapshot = ChannelEvidenceSnapshot(
        cleanup_attempted=True,
        listener_created=True,
        listener_closed=True,
        listener_path_cleanup_complete=True,
        inflight_transport_present=False,
        inflight_transport_closed=None,
        roster_authenticated=True,
        acceptance_complete=True,
        workers=channel_workers,
        cleanup_errors=(),
        cleanup_errors_truncated=False,
    )
    ledger = DataLedger(
        workload.sample_ids,
        run_seed=workload.run_seed,
        dataset_sha256=workload.dataset_sha256,
        config_sha256=workload.config_sha256,
    )
    prior_cursor = ledger.initial_cursor()
    plan = ledger.plan(prior_cursor, world_size=config.world_size)
    registry = StateRootRegistry(model_spec=workload.model_spec)
    states = tuple(
        TensorAdamWChunkState(
            chunk_id=chunk.chunk_id,
            parameter=struct.pack("<f", 0.25) * (chunk.element_end - chunk.element_start),
            first_moment=struct.pack("<f", 0.125) * (chunk.element_end - chunk.element_start),
            second_moment=struct.pack("<f", 0.5) * (chunk.element_end - chunk.element_start),
            step=1,
        )
        for chunk in registry.chunks
    )
    model_chunks = tuple(ChunkPayload(state.chunk_id, state.parameter) for state in states)
    model_root = model_state_root_from_chunks(model_chunks, registry)
    optimizer_root = optimizer_state_root(states, registry, workload.adamw)
    training_root = training_state_root_from_payloads(
        model_chunks,
        states,
        registry,
        workload.adamw,
    )
    logical_root = logical_run_state_root(
        run_id=config.run_id,
        config_sha256=config.config_sha256,
        dataset_sha256=config.dataset_sha256,
        model_schema_sha256=registry.model_schema_sha256,
        global_step=1,
        next_cursor_sha256=step_cursor_sha256(
            epoch=plan.next_cursor.epoch,
            batch=plan.next_cursor.batch,
        ),
        model_root=model_root,
        optimizer_root=optimizer_root,
    )
    candidate = PreparedStepCandidate(
        global_step=1,
        next_cursor=plan.next_cursor,
        states=states,
        model_root=model_root,
        optimizer_root=optimizer_root,
        training_root=training_root,
        logical_root=logical_root,
    )
    candidate_expectations = PreparedCandidateExpectations(
        coordinator_pid=ready.coordinator_pid,
        run_id=config.run_id,
        session_id=config.session_id,
        membership_epoch=config.membership_epoch,
        world_size=config.world_size,
        config_sha256=config.config_sha256,
        dataset_sha256=config.dataset_sha256,
        prior_global_step=ready.prior_global_step,
        prior_cursor=prior_cursor,
        prior_logical_root=ready.prior_logical_state_sha256,
        ledger=ledger,
        registry=registry,
        hyperparameters=workload.adamw,
    )
    candidate_wire = encode_prepared_candidate(candidate, candidate_expectations)
    candidate_digest = prepared_candidate_sha256(candidate_wire)
    accepted = accepted_worker_evidence_sha256(snapshot, context)
    step_channel_bytes = tuple(
        StepChannelByteEvidence(
            rank=rank,
            sent_frame_bytes=100 + rank,
            received_frame_bytes=200 + rank,
        )
        for rank in range(config.world_size)
    )
    channel_expectations = ChannelEvidenceExpectations(
        context=context,
        candidate_sha256=candidate_digest,
        accepted_evidence_sha256=accepted,
    )
    channel_wire = encode_channel_evidence(
        snapshot,
        channel_expectations,
        step_channel_bytes=step_channel_bytes,
    )
    channel_evidence = CoordinatorChannelEvidence(
        context=context,
        candidate_sha256=candidate_digest,
        accepted_evidence_sha256=accepted,
        snapshot=snapshot,
        step_channel_bytes=step_channel_bytes,
    )
    worker_statuses = tuple(
        WorkerStatus(
            rank=worker.rank,
            argv=(sys.executable, "-m", "shardlift.worker_process"),
            pid=worker.pid,
            running=False,
            returncode=0,
            stderr=b"",
            stderr_bytes_seen=0,
            stderr_truncated=False,
            stderr_complete=True,
            stderr_drain_error=None,
        )
        for worker in roster_workers
    )
    cleanup = CoordinatorSupervisorCleanupEvidence(
        coordinator=CoordinatorChildStatus(
            argv=(sys.executable, "-m", "shardlift.coordinator_process"),
            pid=coordinator_pid,
            running=False,
            returncode=0,
            stderr=b"",
            stderr_bytes_seen=0,
            stderr_truncated=False,
            stderr_complete=True,
            stderr_drain_error=None,
            reaped=True,
        ),
        workers=worker_statuses,
        coordinator_input_closed=True,
        coordinator_output_closed=True,
        fault_control_closed=True,
        coordinator_pidfd_closed=True,
        worker_pidfds_closed=True,
        process_set_closed=True,
        all_reaped=True,
        runtime_empty=True,
        cleanup_errors=(),
        cleanup_errors_truncated=False,
    )
    evidence = CoordinatorStepEvidence(
        trusted_ready=ready,
        roster=roster,
        accepted_evidence_sha256=accepted,
        candidate_wire=candidate_wire,
        candidate=candidate,
        channel_evidence_wire=channel_wire,
        channel_evidence=channel_evidence,
        done_observed=True,
        cleanup=cleanup,
    )
    return workload, config, evidence


def _candidate_expectations_for_material(
    workload: FashionMNISTWorkload,
    config: CoordinatorProcessConfig,
    evidence: CoordinatorStepEvidence,
    *,
    coordinator_pid: int | None = None,
) -> PreparedCandidateExpectations:
    ready = evidence.trusted_ready
    return PreparedCandidateExpectations(
        coordinator_pid=(ready.coordinator_pid if coordinator_pid is None else coordinator_pid),
        run_id=config.run_id,
        session_id=config.session_id,
        membership_epoch=config.membership_epoch,
        world_size=config.world_size,
        config_sha256=config.config_sha256,
        dataset_sha256=config.dataset_sha256,
        prior_global_step=ready.prior_global_step,
        prior_cursor=LedgerCursor(
            epoch=ready.prior_cursor_epoch,
            batch=ready.prior_cursor_batch,
        ),
        prior_logical_root=ready.prior_logical_state_sha256,
        ledger=DataLedger(
            workload.sample_ids,
            run_seed=workload.run_seed,
            dataset_sha256=workload.dataset_sha256,
            config_sha256=workload.config_sha256,
        ),
        registry=StateRootRegistry(model_spec=workload.model_spec),
        hyperparameters=workload.adamw,
    )


class _FakeLatestPointer:
    pass


def _keyword_namespace(**values: object) -> SimpleNamespace:
    return SimpleNamespace(**values)


def _fake_demo_dependencies(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    barrier: DemoCrashBarrier,
) -> tuple[KillerDemoConfig, tuple[str, ...], dict[str, list[object]]]:
    config = _config(tmp_path, barrier=barrier)
    argv = (
        "shardlift",
        "killer-demo",
        "--barrier",
        barrier.value,
        "--cache-directory",
        os.fspath(config.cache_directory),
        "--run-directory",
        os.fspath(config.run_directory),
    )
    workload = deterministic_fashion_mnist_workload(
        fixture_seed=109,
        run_seed=223,
        model_seed=311,
    )
    layout = SimpleNamespace(
        root=config.run_directory,
        checkpoint=config.checkpoint_directory,
        reference_checkpoint=(
            config.run_directory / orchestrator.DEMO_REFERENCE_CHECKPOINT_DIRECTORY
        ),
        runtime=config.runtime_directory,
    )
    latest = _FakeLatestPointer()
    manifest = SimpleNamespace(
        generation=0,
        global_step=1,
        roots=SimpleNamespace(logical_state_sha256="c" * 64),
    )
    head = cast(
        VerifiedCheckpointHead,
        SimpleNamespace(
            pointer_status=PointerStatus.CURRENT,
            latest=latest,
            manifest=manifest,
            object_state=object(),
            head=SimpleNamespace(
                commit_sha256="d" * 64,
                verified_manifest=SimpleNamespace(manifest_sha256="e" * 64),
            ),
        ),
    )
    publication = cast(
        PreparedCheckpointPublication,
        SimpleNamespace(plan=SimpleNamespace(), expected_parent=SimpleNamespace()),
    )
    step = SimpleNamespace(
        global_step=2,
        next_cursor=object(),
        model_chunks=(),
        states=(),
        model_root="1" * 64,
        optimizer_root="2" * 64,
        training_root="3" * 64,
        logical_root="4" * 64,
    )
    cluster = SimpleNamespace(
        checkpoint_state=lambda _expectations: object(),
        distributed_step=step,
        committed_plan=object(),
    )
    environment = SimpleNamespace(git_dirty=False)
    dataset_files = (object(),)
    reference_evaluation = object()
    recovered_evaluation = object()
    evaluations = iter((reference_evaluation, recovered_evaluation))
    recovery_observation = SimpleNamespace(evidence=object())
    recovery_config = SimpleNamespace(
        minimum_generation=0,
        required_ancestor_commit_sha256="d" * 64,
    )
    audit = object()
    calls: dict[str, list[object]] = {
        "cluster": [],
        "dataset_files": [dataset_files],
        "environment": [environment],
        "head": [head],
        "publication": [publication],
        "publish": [],
        "recover": [],
        "bundles": [],
        "published": [],
    }

    for name in (
        "DemoArtifactBundle",
        "DemoAuditBuilderInputs",
        "DemoCheckpointArtifacts",
        "DemoClusterResults",
        "DemoEnvironmentObservation",
        "DemoInvocationObservation",
        "DemoLedgerPaths",
        "DemoPhaseTimings",
    ):
        monkeypatch.setattr(orchestrator, name, _keyword_namespace)
    monkeypatch.setattr(orchestrator, "LatestPointer", _FakeLatestPointer)
    monkeypatch.setattr(secrets, "token_hex", lambda _size: "01" * 16)
    monkeypatch.setattr(orchestrator, "configure_deterministic_torch", lambda _seed: None)
    monkeypatch.setattr(
        orchestrator,
        "_repository_root",
        lambda _source_checkout=None: tmp_path,
    )
    monkeypatch.setattr(
        orchestrator,
        "_require_ignored_if_inside_repository",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(orchestrator, "_environment_snapshot", lambda _root: environment)
    monkeypatch.setattr(orchestrator, "_create_run_layout", lambda _config: layout)
    monkeypatch.setattr(orchestrator, "_load_workload", lambda _config: (object(), workload))
    monkeypatch.setattr(orchestrator, "_observe_dataset_files", lambda _cache: dataset_files)
    monkeypatch.setattr(orchestrator, "_expectations", lambda *_args: object())
    monkeypatch.setattr(orchestrator, "_validate_layout", lambda _layout: None)
    monkeypatch.setattr(orchestrator, "_require_empty_runtime", lambda _runtime: None)

    def fake_cluster(*_args: object, **kwargs: object) -> SimpleNamespace:
        calls["cluster"].append(kwargs)
        return cluster

    def fake_publish(*args: object, **kwargs: object) -> SimpleNamespace:
        calls["publish"].append((args, kwargs))
        return SimpleNamespace(head=head)

    def fake_recover(*args: object, **kwargs: object) -> VerifiedCheckpointHead:
        calls["recover"].append((args, kwargs))
        return head

    monkeypatch.setattr(orchestrator, "_run_cluster", fake_cluster)
    monkeypatch.setattr(orchestrator, "prepare_snapshot_publication", lambda *_args: publication)
    monkeypatch.setattr(orchestrator, "prepare_training_publication", lambda *_args: publication)
    monkeypatch.setattr(
        orchestrator,
        "prepare_offline_reshard_publication",
        lambda *_args, **_kwargs: publication,
    )
    monkeypatch.setattr(orchestrator, "_publish", fake_publish)
    monkeypatch.setattr(orchestrator, "_recover", fake_recover)
    monkeypatch.setattr(orchestrator, "_publisher_config", lambda *_args, **_kwargs: object())
    monkeypatch.setattr(
        orchestrator,
        "_recovery_config",
        lambda *_args, **_kwargs: recovery_config,
    )
    monkeypatch.setattr(
        orchestrator,
        "kill_checkpoint_publisher",
        lambda *_args, **_kwargs: object(),
    )
    monkeypatch.setattr(
        orchestrator,
        "run_fresh_recovery_observed",
        lambda *_args, **_kwargs: recovery_observation,
    )
    monkeypatch.setattr(
        orchestrator,
        "evaluate_verified_checkpoint",
        lambda *_args: next(evaluations),
    )
    monkeypatch.setattr(orchestrator, "build_killer_demo_audit", lambda _inputs: audit)

    def bundle_factory(**values: object) -> SimpleNamespace:
        bundle = _keyword_namespace(**values)
        calls["bundles"].append(bundle)
        return bundle

    monkeypatch.setattr(orchestrator, "DemoArtifactBundle", bundle_factory)
    monkeypatch.setattr(
        orchestrator,
        "verify_evaluation_evidence",
        lambda evidence, *_args: evidence,
    )
    monkeypatch.setattr(
        orchestrator,
        "verify_audit_evaluation_binding",
        lambda *_args: None,
    )

    def fake_publish_bundle(root: Path, bundle: object) -> None:
        calls["published"].append((root, bundle))

    monkeypatch.setattr(orchestrator, "publish_bundle", fake_publish_bundle)
    return config, argv, calls


@pytest.fixture(scope="module")
def supervisor_material(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[FashionMNISTWorkload, CoordinatorProcessConfig, CoordinatorStepEvidence]:
    return _coordinator_material(tmp_path_factory.mktemp("s"))


def test_coordinator_config_maps_exact_inputs_and_recovery_is_explicitly_paired(
    monkeypatch: pytest.MonkeyPatch,
    supervisor_material: tuple[
        FashionMNISTWorkload,
        CoordinatorProcessConfig,
        CoordinatorStepEvidence,
    ],
) -> None:
    workload, config, _evidence = supervisor_material

    assert config.runtime_directory.name == "runtime"
    assert config.runtime_directory.parent.name == "run"
    assert config.cache_directory == config.runtime_directory.parents[1] / "cache"
    assert config.supervisor_pid == os.getpid()
    assert config.supervisor_uid == os.geteuid()
    assert config.supervisor_gid == os.getegid()
    assert config.subset_count == len(workload.sample_ids)
    assert config.run_seed == workload.run_seed
    assert config.model_seed == workload.model_seed
    assert config.dataset_sha256 == workload.dataset_sha256
    assert config.config_sha256 == workload.config_sha256
    assert config.workload_sha256 == workload.workload_sha256
    assert config.recovery is None

    expectations = orchestrator._expectations(workload, config.run_id)
    fake_head = cast(
        VerifiedCheckpointHead,
        SimpleNamespace(
            manifest=SimpleNamespace(
                generation=7,
                global_step=11,
                roots=SimpleNamespace(logical_state_sha256="c" * 64),
            ),
            head=SimpleNamespace(
                commit_sha256="d" * 64,
                verified_manifest=SimpleNamespace(manifest_sha256="e" * 64),
            ),
        ),
    )
    calls: list[tuple[VerifiedCheckpointHead, CheckpointExpectations]] = []

    def fake_validate(
        head: VerifiedCheckpointHead,
        supplied: CheckpointExpectations,
    ) -> VerifiedCheckpointHead:
        calls.append((head, supplied))
        return head

    monkeypatch.setattr(orchestrator, "validate_verified_checkpoint_head", fake_validate)
    checkpoint_root = config.runtime_directory.parent / "checkpoint"
    source = orchestrator._coordinator_recovery_source(
        checkpoint_root,
        fake_head,
        expectations,
    )

    assert source is not None
    assert calls == [(fake_head, expectations)]
    assert source.minimum_generation == source.expected_generation == 7
    assert source.expected_global_step == 11
    assert source.required_ancestor_commit_sha256 == source.expected_commit_sha256 == "d" * 64
    assert source.expected_manifest_sha256 == "e" * 64
    assert source.expected_logical_state_sha256 == "c" * 64

    with pytest.raises(orchestrator.DemoOrchestratorError, match="root and head pair"):
        orchestrator._coordinator_recovery_source(
            checkpoint_root,
            None,
            expectations,
        )
    with pytest.raises(orchestrator.DemoOrchestratorError, match="root and head pair"):
        orchestrator._coordinator_recovery_source(None, fake_head, expectations)


def test_coordinator_config_rejects_untrusted_types_command_drift_and_constructor_failures(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workload = deterministic_fashion_mnist_workload(
        fixture_seed=109,
        run_seed=223,
        model_seed=311,
    )
    short_base = tmp_path.parent / "cc"
    short_base.mkdir()
    layout = orchestrator._create_run_layout(_config(short_base))
    command = ProductionWorkerCommand(
        cache_directory=tmp_path / "cache",
        subset_count=len(workload.sample_ids),
        run_seed=workload.run_seed,
    )

    def build(
        selected_workload: object = workload,
        selected_command: object = command,
    ) -> CoordinatorProcessConfig:
        return orchestrator._coordinator_process_config(
            cast(FashionMNISTWorkload, selected_workload),
            world_size=2,
            layout=layout,
            command=cast(ProductionWorkerCommand, selected_command),
            run_id="a" * 64,
            session_id="b" * 32,
            membership_epoch=7,
            timeout_seconds=2.0,
        )

    with pytest.raises(orchestrator.DemoOrchestratorError, match="workload"):
        build(selected_workload=object())
    with pytest.raises(orchestrator.DemoOrchestratorError, match="worker command"):
        build(selected_command=object())
    with pytest.raises(orchestrator.DemoOrchestratorError, match="trusted workload"):
        build(selected_command=replace(command, run_seed=command.run_seed + 1))

    def reject_config(**_kwargs: object) -> object:
        raise ValueError("synthetic config failure")

    monkeypatch.setattr(orchestrator, "CoordinatorProcessConfig", reject_config)
    with pytest.raises(orchestrator.DemoOrchestratorError, match="configuration is invalid"):
        build()


def test_coordinator_recovery_wraps_verified_head_validation_failures(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    supervisor_material: tuple[
        FashionMNISTWorkload,
        CoordinatorProcessConfig,
        CoordinatorStepEvidence,
    ],
) -> None:
    workload, config, _evidence = supervisor_material
    expectations = orchestrator._expectations(workload, config.run_id)
    fake_head = cast(VerifiedCheckpointHead, SimpleNamespace())

    def reject_head(*_args: object, **_kwargs: object) -> VerifiedCheckpointHead:
        raise ValueError("synthetic verification failure")

    monkeypatch.setattr(orchestrator, "validate_verified_checkpoint_head", reject_head)
    with pytest.raises(orchestrator.DemoOrchestratorError, match="independently bound"):
        orchestrator._coordinator_recovery_source(tmp_path, fake_head, expectations)


def test_supervisor_evidence_maps_to_the_existing_local_cluster_contract(
    supervisor_material: tuple[
        FashionMNISTWorkload,
        CoordinatorProcessConfig,
        CoordinatorStepEvidence,
    ],
) -> None:
    workload, config, evidence = supervisor_material

    result = orchestrator._local_result_from_supervisor(evidence, config, workload)

    assert result.initial_logical_root == evidence.trusted_ready.prior_logical_state_sha256
    assert result.distributed_step.global_step == evidence.candidate.global_step == 1
    assert result.distributed_step.next_cursor == evidence.candidate.next_cursor
    assert result.distributed_step.states == evidence.candidate.states
    assert result.distributed_step.model_chunks[0].payload == (
        evidence.candidate.states[0].parameter
    )
    assert result.committed_plan.next_cursor == evidence.candidate.next_cursor
    assert result.authenticated_fence.run_id == config.run_id
    assert result.authenticated_fence.session_id == config.session_id
    assert result.authenticated_fence.membership_epoch == config.membership_epoch
    assert result.authenticated_fence.world_size == config.world_size
    events = result.distributed_step.events
    chunk_count = len(evidence.candidate.states)
    assert events.step_plans == events.gradient_ready == config.world_size
    assert events.gradient_pulls == chunk_count * LOGICAL_SLOT_COUNT
    assert events.gradient_chunks_received == chunk_count * LOGICAL_SLOT_COUNT
    assert events.gradient_relays == chunk_count * LOGICAL_SLOT_COUNT
    assert events.owner_update_tensors == chunk_count * 3
    assert events.install_chunks == events.install_acks == chunk_count * config.world_size
    assert events.step_ready == events.step_commits == events.step_commit_acks == config.world_size
    assert tuple(
        (delta.rank, delta.sent_frame_bytes, delta.received_frame_bytes)
        for delta in result.distributed_step.channel_bytes
    ) == ((0, 100, 200), (1, 101, 201))
    assert tuple(worker.pid for worker in result.workers) == tuple(
        worker.pid for worker in evidence.roster.workers
    )


def test_reference_guards_reject_non_current_and_divergent_states(
    supervisor_material: tuple[
        FashionMNISTWorkload,
        CoordinatorProcessConfig,
        CoordinatorStepEvidence,
    ],
) -> None:
    workload, config, evidence = supervisor_material
    result = orchestrator._local_result_from_supervisor(evidence, config, workload)
    non_current = cast(
        VerifiedCheckpointHead,
        SimpleNamespace(pointer_status=None, latest=None),
    )
    with pytest.raises(orchestrator.DemoOrchestratorError, match="current LATEST"):
        orchestrator._require_current(non_current, name="reference")

    divergent = replace(
        result,
        distributed_step=replace(
            result.distributed_step,
            global_step=result.distributed_step.global_step + 1,
        ),
    )
    with pytest.raises(orchestrator.DemoOrchestratorError, match="matching W4 reference"):
        orchestrator._require_same_reference_state(
            divergent,
            result,
            name="recovered continuation",
        )


def test_workload_loader_rejects_unfrozen_dataset_cardinality(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset = SimpleNamespace(
        train=SimpleNamespace(count=59_999),
        test=SimpleNamespace(count=10_000),
        source_commit="a" * 40,
    )
    monkeypatch.setattr(orchestrator, "load_fashion_mnist", lambda _cache: dataset)

    with pytest.raises(orchestrator.DemoOrchestratorError, match="split counts"):
        orchestrator._load_workload(_config(tmp_path))


@pytest.mark.parametrize("mismatch", ("pid", "cursor", "delta"))
def test_supervisor_adapter_rejects_pid_cursor_and_delta_mismatches(
    mismatch: str,
    supervisor_material: tuple[
        FashionMNISTWorkload,
        CoordinatorProcessConfig,
        CoordinatorStepEvidence,
    ],
) -> None:
    workload, config, evidence = supervisor_material
    changed = evidence
    if mismatch == "pid":
        statuses = list(evidence.cleanup.workers)
        statuses[0] = replace(statuses[0], pid=statuses[0].pid + 100)
        changed = replace(
            evidence,
            cleanup=replace(evidence.cleanup, workers=tuple(statuses)),
        )
    elif mismatch == "cursor":
        changed = replace(
            evidence,
            candidate=replace(evidence.candidate, next_cursor=LedgerCursor(epoch=0, batch=0)),
        )
    else:
        deltas = list(evidence.channel_evidence.step_channel_bytes)
        deltas[0] = replace(deltas[0], sent_frame_bytes=0)
        changed = replace(
            evidence,
            channel_evidence=replace(
                evidence.channel_evidence,
                step_channel_bytes=tuple(deltas),
            ),
        )

    with pytest.raises(orchestrator.DemoOrchestratorError, match="coordinator"):
        orchestrator._local_result_from_supervisor(changed, config, workload)


def test_supervisor_adapter_rejects_a_canonical_foreign_candidate_wire(
    supervisor_material: tuple[
        FashionMNISTWorkload,
        CoordinatorProcessConfig,
        CoordinatorStepEvidence,
    ],
) -> None:
    workload, config, evidence = supervisor_material
    foreign_expectations = _candidate_expectations_for_material(
        workload,
        config,
        evidence,
        coordinator_pid=evidence.trusted_ready.coordinator_pid + 100,
    )
    foreign_wire = encode_prepared_candidate(evidence.candidate, foreign_expectations)
    assert foreign_wire != evidence.candidate_wire

    with pytest.raises(orchestrator.DemoOrchestratorError, match="coordinator"):
        orchestrator._local_result_from_supervisor(
            replace(evidence, candidate_wire=foreign_wire),
            config,
            workload,
        )


def test_supervisor_adapter_rejects_an_independently_valid_channel_wire_substitution(
    supervisor_material: tuple[
        FashionMNISTWorkload,
        CoordinatorProcessConfig,
        CoordinatorStepEvidence,
    ],
) -> None:
    workload, config, evidence = supervisor_material
    context = ChannelEvidenceContext(
        ready=evidence.trusted_ready,
        roster=evidence.roster,
    )
    expectations = ChannelEvidenceExpectations(
        context=context,
        candidate_sha256=prepared_candidate_sha256(evidence.candidate_wire),
        accepted_evidence_sha256=evidence.accepted_evidence_sha256,
    )
    changed_deltas = list(evidence.channel_evidence.step_channel_bytes)
    first = changed_deltas[0]
    assert first.sent_frame_bytes is not None
    changed_deltas[0] = replace(
        first,
        sent_frame_bytes=first.sent_frame_bytes + 1,
    )
    substituted_wire = encode_channel_evidence(
        evidence.channel_evidence.snapshot,
        expectations,
        step_channel_bytes=tuple(changed_deltas),
    )
    assert substituted_wire != evidence.channel_evidence_wire

    with pytest.raises(orchestrator.DemoOrchestratorError, match="canonical wire"):
        orchestrator._local_result_from_supervisor(
            replace(evidence, channel_evidence_wire=substituted_wire),
            config,
            workload,
        )


def test_supervisor_adapter_binds_recovered_step_to_its_deterministic_prior_cursor(
    supervisor_material: tuple[
        FashionMNISTWorkload,
        CoordinatorProcessConfig,
        CoordinatorStepEvidence,
    ],
) -> None:
    workload, config, evidence = supervisor_material
    recovery = CoordinatorRecoverySource(
        checkpoint_root=config.runtime_directory.parent / "checkpoint",
        minimum_generation=1,
        required_ancestor_commit_sha256="8" * 64,
        expected_generation=1,
        expected_global_step=1,
        expected_commit_sha256="8" * 64,
        expected_manifest_sha256="9" * 64,
        expected_logical_state_sha256="a" * 64,
    )
    recovered_config = replace(config, recovery=recovery)
    wrong_cursor_ready = replace(
        evidence.trusted_ready,
        prior_global_step=1,
        prior_cursor_epoch=0,
        prior_cursor_batch=0,
        prior_logical_state_sha256=recovery.expected_logical_state_sha256,
        restore_required=True,
    )

    with pytest.raises(orchestrator.DemoOrchestratorError, match="step and cursor"):
        orchestrator._local_result_from_supervisor(
            replace(evidence, trusted_ready=wrong_cursor_ready),
            recovered_config,
            workload,
        )


@pytest.mark.parametrize(
    ("mutation", "message"),
    (
        ("workload", "trusted workload"),
        ("fence", "configured fence"),
        ("authority", "READY authority"),
        ("roster", "roster differs"),
        ("topology", "does not cover"),
        ("coordinator-exit", "coordinator process exit"),
        ("worker-exit", "worker 0 process exit"),
    ),
)
def test_supervisor_adapter_rejects_cross_boundary_authority_and_exit_mutations(
    mutation: str,
    message: str,
    supervisor_material: tuple[
        FashionMNISTWorkload,
        CoordinatorProcessConfig,
        CoordinatorStepEvidence,
    ],
) -> None:
    workload, config, evidence = supervisor_material
    changed_config = config
    changed_evidence = evidence

    if mutation == "workload":
        changed_config = replace(config, workload_sha256="f" * 64)
    elif mutation == "fence":
        changed_config = replace(config, session_id="c" * 32)
    elif mutation == "authority":
        changed_config = replace(config, supervisor_uid=config.supervisor_uid + 1)
    elif mutation == "roster":
        run_id = "e" * 64
        workers = evidence.roster.workers
        changed_evidence = replace(
            evidence,
            roster=RosterLifecyclePayload(
                run_id=run_id,
                session_id=evidence.roster.session_id,
                membership_epoch=evidence.roster.membership_epoch,
                world_size=evidence.roster.world_size,
                roster_sha256=coordinator_roster_sha256(
                    run_id=run_id,
                    session_id=evidence.roster.session_id,
                    membership_epoch=evidence.roster.membership_epoch,
                    world_size=evidence.roster.world_size,
                    workers=workers,
                ),
                workers=workers,
            ),
        )
    elif mutation == "topology":
        changed_evidence = replace(
            evidence,
            cleanup=replace(evidence.cleanup, workers=evidence.cleanup.workers[:-1]),
        )
    elif mutation == "coordinator-exit":
        assert evidence.cleanup.coordinator is not None
        changed_evidence = replace(
            evidence,
            cleanup=replace(
                evidence.cleanup,
                coordinator=replace(evidence.cleanup.coordinator, returncode=1),
            ),
        )
    else:
        worker_statuses = list(evidence.cleanup.workers)
        worker_statuses[0] = replace(worker_statuses[0], returncode=1)
        changed_evidence = replace(
            evidence,
            cleanup=replace(evidence.cleanup, workers=tuple(worker_statuses)),
        )

    with pytest.raises(orchestrator.DemoOrchestratorError, match=message):
        orchestrator._local_result_from_supervisor(
            changed_evidence,
            changed_config,
            workload,
        )


def test_supervisor_adapter_exact_types_and_error_normalization(
    monkeypatch: pytest.MonkeyPatch,
    supervisor_material: tuple[
        FashionMNISTWorkload,
        CoordinatorProcessConfig,
        CoordinatorStepEvidence,
    ],
) -> None:
    workload, config, evidence = supervisor_material
    with pytest.raises(orchestrator.DemoOrchestratorError, match="exact step evidence"):
        orchestrator._local_result_from_supervisor(
            cast(CoordinatorStepEvidence, object()),
            config,
            workload,
        )
    with pytest.raises(orchestrator.DemoOrchestratorError, match="config must use"):
        orchestrator._local_result_from_supervisor(
            evidence,
            cast(CoordinatorProcessConfig, object()),
            workload,
        )
    with pytest.raises(orchestrator.DemoOrchestratorError, match="workload must use"):
        orchestrator._local_result_from_supervisor(
            evidence,
            config,
            cast(FashionMNISTWorkload, object()),
        )

    unsafe = replace(evidence)
    object.__setattr__(unsafe, "channel_evidence", object())
    original_post_init = CoordinatorStepEvidence.__post_init__
    monkeypatch.setattr(CoordinatorStepEvidence, "__post_init__", lambda _value: None)
    with pytest.raises(orchestrator.DemoOrchestratorError, match="exact decoded type"):
        orchestrator._local_result_from_supervisor(unsafe, config, workload)

    def invalid_evidence(_value: CoordinatorStepEvidence) -> None:
        raise TypeError("synthetic evidence failure")

    monkeypatch.setattr(CoordinatorStepEvidence, "__post_init__", invalid_evidence)
    with pytest.raises(orchestrator.DemoOrchestratorError, match="could not be adapted"):
        orchestrator._local_result_from_supervisor(evidence, config, workload)
    monkeypatch.setattr(CoordinatorStepEvidence, "__post_init__", original_post_init)


@pytest.mark.parametrize(
    ("mutation", "message"),
    (
        ("context", "trusted READY and roster"),
        ("accepted", "accepted-worker evidence"),
        ("cleanup", "cleanup is incomplete"),
        ("truncated", "evidence is truncated"),
        ("advance", "advance the trusted prior state"),
        ("none-status", "coordinator process exit"),
        ("worker-type", "invalid exact type"),
        ("credentials", "credentials differ"),
        ("fence", "channel fence"),
        ("channel", "channel evidence is incomplete"),
        ("empty-candidate", "contains no model chunks"),
    ),
)
def test_supervisor_adapter_rejects_late_decoded_boundary_mutations(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mutation: str,
    message: str,
) -> None:
    with tempfile.TemporaryDirectory(prefix="sl-late-", dir="/tmp") as raw:
        workload, config, evidence = _coordinator_material(Path(raw))
        candidate = evidence.candidate
        channel = evidence.channel_evidence

        def late_candidate(*_args: object, **_kwargs: object) -> PreparedStepCandidate:
            if mutation == "advance":
                object.__setattr__(candidate, "next_cursor", LedgerCursor(epoch=99, batch=0))
            elif mutation == "empty-candidate":
                object.__setattr__(candidate, "states", ())
            return candidate

        def late_channel(*_args: object, **_kwargs: object) -> CoordinatorChannelEvidence:
            if mutation == "context":
                object.__setattr__(channel.context.ready, "socket_inode", 999)
            elif mutation == "accepted":
                object.__setattr__(channel, "accepted_evidence_sha256", "0" * 64)
            elif mutation == "cleanup":
                object.__setattr__(channel.snapshot.workers[0], "channel_closed", False)
            elif mutation == "truncated":
                object.__setattr__(channel.snapshot, "cleanup_errors_truncated", True)
            elif mutation == "none-status":
                object.__setattr__(evidence.cleanup, "coordinator", None)
            elif mutation == "worker-type":
                substitute = SimpleNamespace(channel_closed=True)
                object.__setattr__(
                    channel.snapshot,
                    "workers",
                    (substitute, *channel.snapshot.workers[1:]),
                )
            elif mutation == "credentials":
                changed_uid = config.supervisor_uid + 1
                object.__setattr__(evidence.roster.workers[0], "uid", changed_uid)
                object.__setattr__(channel.context.roster.workers[0], "uid", changed_uid)
                object.__setattr__(channel.snapshot.workers[0], "peer_uid", changed_uid)
            elif mutation == "fence":
                object.__setattr__(channel.snapshot.workers[0].hello, "step", 1)
            elif mutation == "channel":
                object.__setattr__(channel.step_channel_bytes[0], "sent_frame_bytes", 0)
            return channel

        if mutation in {"advance", "empty-candidate"}:
            monkeypatch.setattr(orchestrator, "decode_prepared_candidate", late_candidate)
        else:
            monkeypatch.setattr(orchestrator, "decode_channel_evidence", late_channel)

        with pytest.raises(orchestrator.DemoOrchestratorError, match=message):
            orchestrator._local_result_from_supervisor(evidence, config, workload)


def test_supervisor_adapter_rejects_cold_and_recovered_prior_state_divergence(
    monkeypatch: pytest.MonkeyPatch,
    supervisor_material: tuple[
        FashionMNISTWorkload,
        CoordinatorProcessConfig,
        CoordinatorStepEvidence,
    ],
) -> None:
    workload, config, evidence = supervisor_material
    monkeypatch.setattr(
        DataLedger,
        "initial_cursor",
        lambda _ledger: LedgerCursor(epoch=99, batch=0),
    )
    with pytest.raises(orchestrator.DemoOrchestratorError, match="not the genesis state"):
        orchestrator._local_result_from_supervisor(evidence, config, workload)

    monkeypatch.undo()
    with tempfile.TemporaryDirectory(prefix="sl-recovered-", dir="/tmp") as raw:
        workload, config, evidence = _coordinator_material(Path(raw))
        recovery = CoordinatorRecoverySource(
            checkpoint_root=config.runtime_directory.parent / "checkpoint",
            minimum_generation=0,
            required_ancestor_commit_sha256="8" * 64,
            expected_generation=0,
            expected_global_step=0,
            expected_commit_sha256="8" * 64,
            expected_manifest_sha256="9" * 64,
            expected_logical_state_sha256="a" * 64,
        )
        recovered_config = replace(config, recovery=recovery)
        original_post_init = CoordinatorStepEvidence.__post_init__

        def validate_then_mark_restored(value: CoordinatorStepEvidence) -> None:
            original_post_init(value)
            object.__setattr__(value.trusted_ready, "restore_required", True)

        monkeypatch.setattr(
            CoordinatorStepEvidence,
            "__post_init__",
            validate_then_mark_restored,
        )
        with pytest.raises(orchestrator.DemoOrchestratorError, match="configured checkpoint"):
            orchestrator._local_result_from_supervisor(
                evidence,
                recovered_config,
                workload,
            )


def test_deterministic_run_and_session_identities_are_domain_separated() -> None:
    workload = deterministic_fashion_mnist_workload(
        fixture_seed=101,
        run_seed=211,
        model_seed=307,
    )

    first = orchestrator._run_id(workload)
    second = orchestrator._run_id(workload)
    cold = orchestrator._session_id("ab" * 16, "w4-cold")
    continued = orchestrator._session_id("ab" * 16, "w3-continuation")

    assert first == second
    assert len(first) == 64 and set(first) <= set("0123456789abcdef")
    assert cold != continued
    assert len(cold) == len(continued) == 32


def test_identity_derivation_wraps_canonical_and_session_failures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workload = deterministic_fashion_mnist_workload(
        fixture_seed=101,
        run_seed=211,
        model_seed=307,
    )

    def reject_document(*_args: object, **_kwargs: object) -> bytes:
        raise TypeError("synthetic canonical failure")

    monkeypatch.setattr(orchestrator, "encode_canonical_json", reject_document)
    with pytest.raises(orchestrator.DemoOrchestratorError, match="run identity"):
        orchestrator._run_id(workload)

    def reject_session(*_args: object, **_kwargs: object) -> str:
        raise ValueError("synthetic session failure")

    monkeypatch.setattr(orchestrator, "killer_demo_session_id", reject_session)
    with pytest.raises(orchestrator.DemoOrchestratorError, match="session identity"):
        orchestrator._session_id("ab" * 16, "w4-cold")


@pytest.mark.parametrize(
    ("run_parts", "cache_parts"),
    [
        (("shared", "run"), ("shared",)),
        (("shared",), ("shared", "cache")),
    ],
)
def test_run_and_cache_namespaces_cannot_contain_one_another(
    tmp_path: Path,
    run_parts: tuple[str, ...],
    cache_parts: tuple[str, ...],
) -> None:
    run = tmp_path.joinpath(*run_parts)
    cache = tmp_path.joinpath(*cache_parts)
    cache.mkdir(parents=True, exist_ok=True)
    config = _config(tmp_path, run_directory=run, cache_directory=cache)

    with pytest.raises(orchestrator.DemoRunDirectoryError, match="contain"):
        orchestrator._validate_path_separation(config)


def test_runtime_socket_path_budget_is_checked_before_directory_creation(tmp_path: Path) -> None:
    parent = tmp_path
    while len(os.fsencode(parent / "run/runtime" / ("f" * 32 + ".sock"))) <= 107:
        parent /= "long-component"
    parent.mkdir(parents=True, exist_ok=True)
    config = _config(parent)

    with pytest.raises(orchestrator.DemoRunDirectoryError, match="socket path"):
        orchestrator._create_run_layout(config)

    assert not config.run_directory.exists()


def test_directory_metadata_and_path_identity_fail_closed(tmp_path: Path) -> None:
    with pytest.raises(orchestrator.DemoRunDirectoryError, match="cannot inspect"):
        orchestrator._validate_directory_fd(-1, expected_device=None, label="closed directory")

    regular = tmp_path / "regular"
    regular.write_bytes(b"not a directory")
    regular_fd = os.open(regular, os.O_RDONLY)
    try:
        with pytest.raises(orchestrator.DemoRunDirectoryError, match="mode-0700 directory"):
            orchestrator._validate_directory_fd(
                regular_fd,
                expected_device=None,
                label="regular file",
            )
    finally:
        os.close(regular_fd)

    child = tmp_path / "child"
    child.mkdir(mode=0o700)
    expected = child.stat()
    parent_fd = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        with pytest.raises(orchestrator.DemoRunDirectoryError, match="cannot revalidate"):
            orchestrator._require_directory_path_identity(
                parent_fd,
                "missing",
                expected,
                label="missing child",
            )
        with pytest.raises(orchestrator.DemoRunDirectoryError, match="pathname changed"):
            orchestrator._require_directory_path_identity(
                parent_fd,
                regular.name,
                expected,
                label="replaced child",
            )
    finally:
        os.close(parent_fd)

    child.chmod(0o755)
    with pytest.raises(orchestrator.DemoRunDirectoryError, match="mode-0700 directory"):
        orchestrator._directory_identity(child, expected_device=None, label="unsafe child")
    with pytest.raises(orchestrator.DemoRunDirectoryError, match="cannot safely open"):
        orchestrator._directory_identity(
            tmp_path / "absent",
            expected_device=None,
            label="absent child",
        )


@pytest.mark.parametrize("fault", ("open", "unsafe", "chmod", "replaced"))
def test_private_directory_creation_closes_descriptors_on_each_fault(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fault: str,
) -> None:
    parent_descriptor = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY)
    parent_metadata = os.fstat(parent_descriptor)
    try:
        if fault == "open":
            monkeypatch.setattr(
                os,
                "open",
                lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError("synthetic open")),
            )
            message = "synthetic open"
        elif fault == "unsafe":
            monkeypatch.setattr(
                os,
                "fstat",
                lambda _descriptor: SimpleNamespace(
                    st_mode=stat.S_IFREG | 0o600,
                    st_uid=os.geteuid(),
                    st_nlink=1,
                    st_dev=parent_metadata.st_dev,
                    st_ino=1,
                ),
            )
            message = "unsafe provisional metadata"
        elif fault == "chmod":
            monkeypatch.setattr(
                os,
                "chmod",
                lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError("synthetic chmod")),
            )
            message = "cannot establish exact mode"
        else:
            monkeypatch.setattr(
                orchestrator,
                "_validate_directory_fd",
                lambda *_args, **_kwargs: SimpleNamespace(
                    st_dev=parent_metadata.st_dev,
                    st_ino=-1,
                ),
            )
            message = "changed while its mode was established"

        with pytest.raises((OSError, orchestrator.DemoRunDirectoryError), match=message):
            orchestrator._create_private_directory_at(
                parent_descriptor,
                f"child-{fault}",
                expected_device=parent_metadata.st_dev,
                label="test child",
            )
    finally:
        os.close(parent_descriptor)


@pytest.mark.parametrize(
    ("fault", "message"),
    (
        ("parent-open", "durably initialize"),
        ("root-create", "exclusive run_directory"),
        ("child-create", "create private run entry"),
        ("child-fsync", "durably initialize run entry"),
        ("parent-fstat", "durably initialize"),
        ("checkpoint", "initialize a private checkpoint root"),
    ),
)
def test_run_layout_normalizes_platform_failures_by_phase(
    monkeypatch: pytest.MonkeyPatch,
    fault: str,
    message: str,
) -> None:
    with tempfile.TemporaryDirectory(prefix="sl-layout-fault-", dir="/tmp") as raw:
        config = _config(Path(raw))
        original_create = orchestrator._create_private_directory_at
        original_fstat = os.fstat
        original_fsync = os.fsync
        original_open = os.open
        if fault == "parent-open":
            monkeypatch.setattr(
                os,
                "open",
                lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError("synthetic open")),
            )
        elif fault == "root-create":
            monkeypatch.setattr(
                orchestrator,
                "_create_private_directory_at",
                lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError("synthetic root")),
            )
        elif fault == "child-create":
            create_calls = 0

            def reject_child(
                parent_descriptor: int,
                name: str,
                *,
                expected_device: int,
                label: str,
            ) -> int:
                nonlocal create_calls
                create_calls += 1
                if create_calls == 2:
                    raise OSError("synthetic child")
                return original_create(
                    parent_descriptor,
                    name,
                    expected_device=expected_device,
                    label=label,
                )

            monkeypatch.setattr(orchestrator, "_create_private_directory_at", reject_child)
        elif fault == "child-fsync":
            monkeypatch.setattr(
                os,
                "fsync",
                lambda _descriptor: (_ for _ in ()).throw(OSError("synthetic fsync")),
            )
        elif fault == "parent-fstat":
            monkeypatch.setattr(
                os,
                "fstat",
                lambda _descriptor: (_ for _ in ()).throw(OSError("synthetic fstat")),
            )
        else:

            class RejectPinnedRoot:
                def __init__(self, _path: Path) -> None:
                    pass

                def __enter__(self) -> RejectPinnedRoot:
                    return self

                def __exit__(self, *_args: object) -> None:
                    return None

                def initialize(self) -> None:
                    raise ValueError("synthetic checkpoint root")

            monkeypatch.setattr(orchestrator, "PinnedCheckpointRoot", RejectPinnedRoot)

        with pytest.raises(orchestrator.DemoRunDirectoryError, match=message):
            orchestrator._create_run_layout(config)
        monkeypatch.setattr(os, "fstat", original_fstat)
        monkeypatch.setattr(os, "fsync", original_fsync)
        monkeypatch.setattr(os, "open", original_open)


def test_path_and_clock_validation_wrap_platform_failures(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config(tmp_path)

    def reject_path(_value: object) -> bytes:
        raise UnicodeEncodeError("utf-8", "x", 0, 1, "synthetic")

    monkeypatch.setattr(os, "fsencode", reject_path)
    with pytest.raises(orchestrator.DemoRunDirectoryError, match="filesystem-encodable"):
        orchestrator._validate_path_separation(config)

    monkeypatch.setattr(time, "monotonic", lambda: 1.0)
    with pytest.raises(orchestrator.DemoOrchestratorError, match="moved backwards"):
        orchestrator._duration(2.0)


def test_run_layout_is_exclusive_private_durable_and_checkpoint_ready() -> None:
    with tempfile.TemporaryDirectory(prefix="sl-layout-", dir="/tmp") as raw:
        config = _config(Path(raw))
        layout = orchestrator._create_run_layout(config)

        assert layout.root == config.run_directory
        assert layout.checkpoint == config.checkpoint_directory
        assert layout.reference_checkpoint.name == "reference-checkpoint"
        assert layout.runtime == config.runtime_directory
        for directory in (
            layout.root,
            layout.checkpoint,
            layout.reference_checkpoint,
            layout.runtime,
        ):
            metadata = directory.stat()
            assert stat.S_ISDIR(metadata.st_mode)
            assert stat.S_IMODE(metadata.st_mode) == 0o700
            assert metadata.st_uid == os.geteuid()
        assert {item.name for item in layout.checkpoint.iterdir()} == {
            "commits",
            "locks",
            "manifests",
            "objects",
            "refs",
            "staging",
        }

        with pytest.raises(orchestrator.DemoRunDirectoryError, match="already exists"):
            orchestrator._create_run_layout(config)


def test_cross_phase_run_namespace_replacement_is_detected() -> None:
    with tempfile.TemporaryDirectory(prefix="sl-layout-", dir="/tmp") as raw:
        base = Path(raw)
        config = _config(base)
        original = orchestrator._create_run_layout(config)
        config.run_directory.rename(base / "moved-original")
        replacement = orchestrator._create_run_layout(config)

        orchestrator._validate_layout(replacement)
        with pytest.raises(orchestrator.DemoRunDirectoryError, match="namespace changed"):
            orchestrator._validate_layout(original)


def test_private_layout_establishes_exact_modes_under_a_hardened_umask() -> None:
    with tempfile.TemporaryDirectory(prefix="sl-layout-", dir="/tmp") as raw:
        config = _config(Path(raw))
        previous = os.umask(0o777)
        try:
            layout = orchestrator._create_run_layout(config)
        finally:
            os.umask(previous)

        for directory in (
            layout.root,
            layout.checkpoint,
            layout.reference_checkpoint,
            layout.runtime,
        ):
            assert stat.S_IMODE(directory.stat().st_mode) == 0o700


def test_environment_snapshot_binds_the_source_checkout_and_one_thread_runtime() -> None:
    configure_deterministic_torch(307)

    snapshot = orchestrator._environment_snapshot(orchestrator._repository_root())

    assert len(snapshot.git_revision) == 40
    assert snapshot.intra_op_threads == snapshot.inter_op_threads == 1
    assert snapshot.python_version
    assert snapshot.torch_version
    assert snapshot.cpu_count >= 1


def test_git_provenance_helpers_reject_execution_output_and_encoding_failures(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unavailable(*_args: object, **_kwargs: object) -> object:
        raise OSError("synthetic git failure")

    monkeypatch.setattr(subprocess, "run", unavailable)
    with pytest.raises(orchestrator.DemoOrchestratorError, match="cannot inspect"):
        orchestrator._run_git(tmp_path, ("status",))

    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *_args, **_kwargs: SimpleNamespace(
            returncode=2,
            stdout=b"",
            stderr=b"synthetic failure",
        ),
    )
    with pytest.raises(orchestrator.DemoOrchestratorError, match="exceeded its budget"):
        orchestrator._run_git(tmp_path, ("status",))

    monkeypatch.setattr(orchestrator, "_run_git", lambda *_args: b"\xff")
    with pytest.raises(orchestrator.DemoOrchestratorError, match="not valid UTF-8"):
        orchestrator._repository_root()

    monkeypatch.setattr(orchestrator, "_run_git", lambda *_args: b"")
    with pytest.raises(orchestrator.DemoOrchestratorError, match="not rooted"):
        orchestrator._repository_root()

    def invalid_revision(_repository: Path, arguments: tuple[str, ...]) -> bytes:
        return b"\xff" if arguments[0] == "rev-parse" else b""

    monkeypatch.setattr(orchestrator, "_run_git", invalid_revision)
    with pytest.raises(orchestrator.DemoOrchestratorError, match="not ASCII"):
        orchestrator._environment_snapshot(tmp_path)

    with pytest.raises(orchestrator.DemoOrchestratorError, match="canonical full object"):
        orchestrator._decode_git_revision(b"a" * 40)


def test_git_provenance_commands_scrub_inherited_routing_and_config(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observed: dict[str, object] = {}
    monkeypatch.setenv("GIT_DIR", os.fspath(tmp_path / "attacker.git"))
    monkeypatch.setenv("GIT_WORK_TREE", os.fspath(tmp_path / "attacker-worktree"))
    monkeypatch.setenv("GIT_CONFIG_COUNT", "1")

    def successful(command: tuple[str, ...], **kwargs: object) -> SimpleNamespace:
        observed["command"] = command
        observed["environment"] = kwargs["env"]
        return SimpleNamespace(returncode=0, stdout=b"", stderr=b"")

    monkeypatch.setattr(subprocess, "run", successful)

    assert orchestrator._run_git(tmp_path, ("status",)) == b""
    environment = cast(dict[str, str], observed["environment"])
    assert all(
        not name.startswith("GIT_")
        for name in environment
        if name
        not in {
            "GIT_CONFIG_GLOBAL",
            "GIT_CONFIG_NOSYSTEM",
            "GIT_NO_REPLACE_OBJECTS",
            "GIT_OPTIONAL_LOCKS",
            "GIT_TERMINAL_PROMPT",
        }
    )
    assert environment["GIT_CONFIG_GLOBAL"] == os.devnull
    assert environment["GIT_CONFIG_NOSYSTEM"] == "1"
    assert environment["HOME"] == os.fspath(tmp_path / ".shardlift-git-environment")
    assert environment["XDG_CONFIG_HOME"] == environment["HOME"]
    assert observed["command"] == orchestrator._git_command(tmp_path, ("status",))


def test_explicit_source_checkout_binds_repository_revision_and_invocation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    revision = "a" * 40
    checkout = SourceCheckout(
        repository=_REPOSITORY_ROOT,
        expected_revision=revision,
    )

    def fake_git(_repository: Path, arguments: tuple[str, ...]) -> bytes:
        if arguments[-1] == "--show-toplevel":
            return os.fsencode(_REPOSITORY_ROOT) + b"\n"
        return revision.encode("ascii") + b"\n"

    monkeypatch.setattr(orchestrator, "_run_git", fake_git)
    assert orchestrator._repository_root(checkout) == _REPOSITORY_ROOT

    config = replace(_config(_REPOSITORY_ROOT / ".shardlift"), source_checkout=checkout)
    argv = (
        "shardlift",
        "killer-demo",
        "--run-directory",
        os.fspath(config.run_directory),
        "--cache-directory",
        os.fspath(config.cache_directory),
        "--barrier",
        config.barrier.value,
        "--repository",
        os.fspath(checkout.repository),
        "--expected-revision",
        checkout.expected_revision,
    )
    orchestrator._validate_invocation_semantics(config, argv)


def test_explicit_source_checkout_rejects_type_mutation_encoding_and_revision_drift(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    revision = "a" * 40
    checkout = SourceCheckout(
        repository=_REPOSITORY_ROOT,
        expected_revision=revision,
    )
    with pytest.raises(orchestrator.DemoOrchestratorError, match="exact SourceCheckout"):
        orchestrator._repository_root(cast(SourceCheckout, object()))

    object.__setattr__(checkout, "expected_revision", "invalid")
    with pytest.raises(orchestrator.DemoOrchestratorError, match="no longer valid"):
        orchestrator._repository_root(checkout)
    object.__setattr__(checkout, "expected_revision", revision)

    calls = 0

    def invalid_revision(_repository: Path, _arguments: tuple[str, ...]) -> bytes:
        nonlocal calls
        calls += 1
        return os.fsencode(_REPOSITORY_ROOT) + b"\n" if calls % 2 else b"\xff"

    monkeypatch.setattr(orchestrator, "_run_git", invalid_revision)
    with pytest.raises(orchestrator.DemoOrchestratorError, match="revision is not ASCII"):
        orchestrator._repository_root(checkout)

    calls = 0

    def changed_revision(_repository: Path, _arguments: tuple[str, ...]) -> bytes:
        nonlocal calls
        calls += 1
        return os.fsencode(_REPOSITORY_ROOT) + b"\n" if calls % 2 else b"b" * 40 + b"\n"

    monkeypatch.setattr(orchestrator, "_run_git", changed_revision)
    with pytest.raises(orchestrator.DemoOrchestratorError, match="differs from expected"):
        orchestrator._repository_root(checkout)


def test_git_ignore_provenance_wraps_resolution_and_subprocess_failures(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(orchestrator.DemoOrchestratorError, match="cannot resolve"):
        orchestrator._require_ignored_if_inside_repository(
            tmp_path / "missing-repository",
            tmp_path / "future",
            fresh_leaf=True,
            label="run directory",
        )

    def unavailable(*_args: object, **_kwargs: object) -> object:
        raise OSError("synthetic git failure")

    monkeypatch.setattr(subprocess, "run", unavailable)
    with pytest.raises(orchestrator.DemoOrchestratorError, match="ignore provenance"):
        orchestrator._require_ignored_if_inside_repository(
            tmp_path,
            tmp_path / "future",
            fresh_leaf=True,
            label="run directory",
        )

    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *_args, **_kwargs: SimpleNamespace(
            returncode=2,
            stdout=b"",
            stderr=b"",
        ),
    )
    with pytest.raises(orchestrator.DemoOrchestratorError, match="exceeded its budget"):
        orchestrator._require_ignored_if_inside_repository(
            tmp_path,
            tmp_path / "future",
            fresh_leaf=True,
            label="run directory",
        )


def test_ignored_run_namespace_inside_repository_is_accepted(tmp_path: Path) -> None:
    repository = tmp_path / "repository"
    ignored_parent = repository / ".shardlift"
    ignored_parent.mkdir(parents=True)
    (repository / ".gitignore").write_text("/.shardlift/\n", encoding="utf-8")
    subprocess.run(
        ("git", "init", "--quiet"),
        cwd=repository,
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    orchestrator._require_ignored_if_inside_repository(
        repository,
        ignored_parent / "future-demo",
        fresh_leaf=True,
        label="run directory",
    )


def test_unignored_run_namespace_inside_repository_is_rejected() -> None:
    with pytest.raises(orchestrator.DemoRunDirectoryError, match=r"\.gitignore"):
        orchestrator._require_ignored_if_inside_repository(
            _REPOSITORY_ROOT,
            _REPOSITORY_ROOT / "future-demo-unignored",
            fresh_leaf=True,
            label="run directory",
        )


def test_run_namespace_outside_repository_does_not_require_ignore_rule(
    tmp_path: Path,
) -> None:
    orchestrator._require_ignored_if_inside_repository(
        _REPOSITORY_ROOT,
        tmp_path,
        fresh_leaf=False,
        label="run directory",
    )


def test_ignore_provenance_follows_a_symlinked_parent_into_repository(
    tmp_path: Path,
) -> None:
    checkout_link = tmp_path / "checkout-link"
    checkout_link.symlink_to(_REPOSITORY_ROOT, target_is_directory=True)

    with pytest.raises(orchestrator.DemoRunDirectoryError, match=r"\.gitignore"):
        orchestrator._require_ignored_if_inside_repository(
            _REPOSITORY_ROOT,
            checkout_link / "future-demo-unignored",
            fresh_leaf=True,
            label="run directory",
        )


def test_ignore_provenance_follows_a_symlinked_parent_out_of_repository(
    tmp_path: Path,
) -> None:
    synthetic_repository = tmp_path / "repository"
    external = tmp_path / "external"
    synthetic_repository.mkdir()
    external.mkdir()
    (synthetic_repository / "outside-link").symlink_to(
        external,
        target_is_directory=True,
    )

    orchestrator._require_ignored_if_inside_repository(
        synthetic_repository,
        synthetic_repository / "outside-link" / "future-demo",
        fresh_leaf=True,
        label="run directory",
    )


def test_invalid_public_inputs_fail_before_creating_a_run_directory(tmp_path: Path) -> None:
    config = _config(tmp_path)

    with pytest.raises(orchestrator.DemoOrchestratorError, match="config"):
        orchestrator.run_killer_demo(
            object(),  # type: ignore[arg-type]
            invocation_argv=("shardlift",),
        )
    with pytest.raises(orchestrator.DemoOrchestratorError, match="invocation_argv"):
        orchestrator.run_killer_demo(
            config,
            invocation_argv=["shardlift"],  # type: ignore[arg-type]
        )
    assert not config.run_directory.exists()


def test_runtime_cleanup_requires_an_empty_readable_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    (runtime / "leftover").write_bytes(b"diagnostic")
    with pytest.raises(orchestrator.DemoOrchestratorError, match="not empty"):
        orchestrator._require_empty_runtime(runtime)

    def unreadable(_path: Path) -> object:
        raise OSError("synthetic scandir failure")

    monkeypatch.setattr(os, "scandir", unreadable)
    with pytest.raises(orchestrator.DemoOrchestratorError, match="cannot inspect"):
        orchestrator._require_empty_runtime(runtime)


def test_runtime_cleanup_accepts_an_empty_directory(tmp_path: Path) -> None:
    runtime = tmp_path / "runtime"
    runtime.mkdir()

    orchestrator._require_empty_runtime(runtime)


def test_dataset_observation_and_workload_construction_are_fake_and_bounded(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        orchestrator,
        "acquire_resource",
        lambda resource, _cache: resource.filename.encode("ascii"),
    )
    observed = orchestrator._observe_dataset_files(tmp_path)
    assert tuple(item.filename for item in observed) == tuple(
        resource.filename for resource in FASHION_MNIST_RESOURCES
    )

    trusted_workload = deterministic_fashion_mnist_workload(
        fixture_seed=101,
        run_seed=211,
        model_seed=307,
    )
    dataset = SimpleNamespace(
        train=SimpleNamespace(count=60_000),
        test=SimpleNamespace(count=10_000),
        source_commit="a" * 40,
    )
    captured: list[tuple[object, tuple[int, ...], int, int, str]] = []

    def fake_workload(
        train: object,
        sample_ids: tuple[int, ...],
        *,
        run_seed: int,
        model_seed: int,
        source_commit: str,
    ) -> FashionMNISTWorkload:
        captured.append((train, sample_ids, run_seed, model_seed, source_commit))
        return trusted_workload

    monkeypatch.setattr(orchestrator, "load_fashion_mnist", lambda _cache: dataset)
    monkeypatch.setattr(orchestrator, "FashionMNISTWorkload", fake_workload)
    loaded_dataset, loaded_workload = orchestrator._load_workload(_config(tmp_path))

    assert cast(object, loaded_dataset) is dataset
    assert cast(object, loaded_workload) is trusted_workload
    assert captured[0][1] == tuple(range(9_600))


def test_coordinator_recovery_preserves_already_normalized_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    supervisor_material: tuple[
        FashionMNISTWorkload,
        CoordinatorProcessConfig,
        CoordinatorStepEvidence,
    ],
) -> None:
    workload, config, _evidence = supervisor_material
    expected = orchestrator.DemoOrchestratorError("normalized")

    def reject_head(*_args: object, **_kwargs: object) -> VerifiedCheckpointHead:
        raise expected

    monkeypatch.setattr(orchestrator, "validate_verified_checkpoint_head", reject_head)
    with pytest.raises(orchestrator.DemoOrchestratorError) as captured:
        orchestrator._coordinator_recovery_source(
            tmp_path,
            cast(VerifiedCheckpointHead, SimpleNamespace()),
            orchestrator._expectations(workload, config.run_id),
        )
    assert captured.value is expected


def test_cluster_publish_and_recover_helpers_use_only_fake_effect_boundaries(
    monkeypatch: pytest.MonkeyPatch,
    supervisor_material: tuple[
        FashionMNISTWorkload,
        CoordinatorProcessConfig,
        CoordinatorStepEvidence,
    ],
) -> None:
    workload, coordinator_config, evidence = supervisor_material
    expected_cluster = orchestrator._local_result_from_supervisor(
        evidence,
        coordinator_config,
        workload,
    )
    with tempfile.TemporaryDirectory(prefix="sl-helper-", dir="/tmp") as raw:
        layout_config = _config(Path(raw))
        layout = orchestrator._create_run_layout(layout_config)
        command = ProductionWorkerCommand(
            cache_directory=coordinator_config.cache_directory,
            subset_count=len(workload.sample_ids),
            run_seed=workload.run_seed,
        )
        supervisor_calls: list[tuple[CoordinatorProcessConfig, str, float]] = []

        def fake_step(
            selected: CoordinatorProcessConfig,
            *,
            executable: str,
            supervisor_timeout_seconds: float,
        ) -> CoordinatorStepEvidence:
            supervisor_calls.append((selected, executable, supervisor_timeout_seconds))
            return evidence

        monkeypatch.setattr(
            orchestrator,
            "_coordinator_process_config",
            lambda *_args, **_kwargs: coordinator_config,
        )
        monkeypatch.setattr(orchestrator, "run_coordinator_step", fake_step)
        monkeypatch.setattr(
            orchestrator,
            "_local_result_from_supervisor",
            lambda *_args: expected_cluster,
        )
        cluster = orchestrator._run_cluster(
            workload,
            world_size=2,
            layout=layout,
            command=command,
            run_id=coordinator_config.run_id,
            session_id=coordinator_config.session_id,
            membership_epoch=coordinator_config.membership_epoch,
            timeout_seconds=2.0,
        )
        assert cluster is expected_cluster
        assert supervisor_calls[0][0] is coordinator_config

        validation_calls: list[object] = []
        monkeypatch.setattr(
            orchestrator,
            "_validate_layout",
            lambda value: validation_calls.append(value),
        )
        expectations = orchestrator._expectations(workload, coordinator_config.run_id)
        anchors = RollbackAnchors(
            minimum_generation=0,
            required_ancestor_commit_sha256="a" * 64,
        )
        publication = cast(
            PreparedCheckpointPublication,
            SimpleNamespace(plan=object(), expected_parent=object()),
        )
        publish_result = SimpleNamespace(pointer_warning=None, cleanup_warning=None)
        writer_calls: list[tuple[object, object, dict[str, object]]] = []

        def fake_writer_publish(
            plan: object,
            selected_expectations: object,
            **kwargs: object,
        ) -> SimpleNamespace:
            writer_calls.append((plan, selected_expectations, kwargs))
            return publish_result

        writer = SimpleNamespace(publish=fake_writer_publish)
        monkeypatch.setattr(
            orchestrator,
            "CheckpointWriter",
            SimpleNamespace(open=lambda _root: nullcontext(writer)),
        )
        published = orchestrator._publish(
            layout,
            layout.checkpoint,
            publication,
            expectations,
            anchors=anchors,
            timeout_seconds=2.0,
        )
        assert cast(object, published) is publish_result
        assert writer_calls[0][0] is publication.plan

        for warning_name in ("pointer_warning", "cleanup_warning"):
            object.__setattr__(publish_result, warning_name, "synthetic warning")
            with pytest.raises(orchestrator.DemoOrchestratorError, match="non-clean diagnostic"):
                orchestrator._publish(
                    layout,
                    layout.checkpoint,
                    publication,
                    expectations,
                    timeout_seconds=2.0,
                )
            object.__setattr__(publish_result, warning_name, None)

        class FakeVerifiedHead:
            pass

        recovered: object = FakeVerifiedHead()
        store = SimpleNamespace(recover=lambda *_args, **_kwargs: recovered)
        monkeypatch.setattr(orchestrator, "VerifiedCheckpointHead", FakeVerifiedHead)
        monkeypatch.setattr(
            orchestrator,
            "CheckpointStore",
            SimpleNamespace(open=lambda _root: nullcontext(store)),
        )
        assert (
            orchestrator._recover(
                layout,
                layout.checkpoint,
                expectations,
                anchors,
                timeout_seconds=2.0,
            )
            is recovered
        )
        recovered = object()
        with pytest.raises(orchestrator.DemoOrchestratorError, match="verified head"):
            orchestrator._recover(
                layout,
                layout.checkpoint,
                expectations,
                anchors,
                timeout_seconds=2.0,
            )


def test_publication_and_recovery_config_helpers_bind_both_barriers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workload = deterministic_fashion_mnist_workload(
        fixture_seed=101,
        run_seed=211,
        model_seed=307,
    )
    manifest = SimpleNamespace(
        run_id="a" * 64,
        generation=1,
        roots=SimpleNamespace(logical_state_sha256="b" * 64),
    )
    publication = cast(
        PreparedCheckpointPublication,
        SimpleNamespace(
            plan=SimpleNamespace(manifest=manifest),
            expected_parent=SimpleNamespace(
                commit_sha256="c" * 64,
                manifest_sha256="d" * 64,
            ),
        ),
    )
    genesis = cast(
        VerifiedCheckpointHead,
        SimpleNamespace(
            manifest=SimpleNamespace(
                generation=0,
                roots=SimpleNamespace(logical_state_sha256="e" * 64),
            ),
            head=SimpleNamespace(
                commit_sha256="f" * 64,
                verified_manifest=SimpleNamespace(manifest_sha256="1" * 64),
            ),
        ),
    )
    commit_values: list[dict[str, object]] = []

    def fake_commit(**values: object) -> SimpleNamespace:
        commit_values.append(values)
        return SimpleNamespace(sha256="2" * 64, **values)

    monkeypatch.setattr(orchestrator, "manifest_sha256", lambda _manifest: "3" * 64)
    monkeypatch.setattr(orchestrator, "CheckpointCommit", fake_commit)
    commit = orchestrator._publication_commit(publication)
    assert commit_values[0]["generation"] == 1
    assert commit.sha256 == "2" * 64

    monkeypatch.setattr(orchestrator, "DemoRecoveryConfig", _keyword_namespace)
    monkeypatch.setattr(orchestrator, "DemoPublisherConfig", _keyword_namespace)
    for barrier in DemoCrashBarrier:
        config = _config(tmp_path, barrier=barrier)
        recovery = orchestrator._recovery_config(
            config,
            workload,
            run_id="a" * 64,
            genesis=genesis,
            candidate=publication,
        )
        installed = barrier is DemoCrashBarrier.COMMIT_AFTER_RENAME
        assert recovery.expected_generation == (1 if installed else 0)
        assert recovery.expected_global_step == (2 if installed else 1)
        assert recovery.expected_pointer_status == ("stale" if installed else "current")
        assert recovery.expected_replayed_batches == (0 if installed else 1)

    publisher = orchestrator._publisher_config(
        _config(tmp_path),
        workload,
        run_id="a" * 64,
        genesis=genesis,
        candidate=publication,
    )
    assert publisher.expected_candidate_commit_sha256 == "2" * 64
    assert publisher.expected_candidate_manifest_sha256 == "3" * 64


def test_ledger_paths_select_each_barrier_trajectory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plans = tuple(object() for _ in range(5))
    clusters = cast(
        DemoClusterResults,
        SimpleNamespace(
            w4_cold=SimpleNamespace(committed_plan=plans[0]),
            w4_step2=SimpleNamespace(committed_plan=plans[1]),
            w4_step3=SimpleNamespace(committed_plan=plans[2]),
            w4_recovered=SimpleNamespace(committed_plan=plans[3]),
            w3_continuation=SimpleNamespace(committed_plan=plans[4]),
        ),
    )
    monkeypatch.setattr(orchestrator, "DemoLedgerPaths", _keyword_namespace)

    fsync = orchestrator._ledger_paths(DemoCrashBarrier.COMMIT_AFTER_FILE_FSYNC, clusters)
    renamed = orchestrator._ledger_paths(DemoCrashBarrier.COMMIT_AFTER_RENAME, clusters)

    assert fsync.baseline == (plans[0], plans[1])
    assert fsync.recovered == (plans[0], plans[3])
    assert renamed.baseline == plans[:3]
    assert renamed.recovered == (plans[0], plans[1], plans[3])


def test_invocation_vector_is_semantically_bound_to_the_validated_config(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path)
    valid = (
        "shardlift",
        "killer-demo",
        "--barrier",
        config.barrier.value,
        "--cache-directory",
        os.fspath(config.cache_directory),
        "--run-directory",
        os.fspath(config.run_directory),
    )
    orchestrator._validate_invocation_semantics(config, valid)
    orchestrator._validate_invocation_semantics(
        config,
        (*valid, "--timeout-seconds", "60.0"),
    )

    invalid = (
        (*valid[:-1], "/tmp/different-run"),
        (*valid[:3], "commit-after-rename", *valid[4:]),
        (*valid, "--timeout-seconds", "30"),
        valid[:-2],
        (*valid[:-2], "--cache-directory", os.fspath(config.cache_directory)),
    )
    for argv in invalid:
        with pytest.raises(orchestrator.DemoOrchestratorError, match="invocation_argv"):
            orchestrator._validate_invocation_semantics(config, argv)


def test_invocation_vector_rejects_missing_and_non_numeric_timeout_values(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path)
    missing_barrier = (
        "shardlift",
        "killer-demo",
        "--run-directory",
        os.fspath(config.run_directory),
        "--cache-directory",
        os.fspath(config.cache_directory),
        "--timeout-seconds",
        "60",
    )
    with pytest.raises(orchestrator.DemoOrchestratorError, match="omits"):
        orchestrator._validate_invocation_semantics(config, missing_barrier)

    invalid_timeout = (
        "shardlift",
        "killer-demo",
        "--run-directory",
        os.fspath(config.run_directory),
        "--cache-directory",
        os.fspath(config.cache_directory),
        "--barrier",
        config.barrier.value,
        "--timeout-seconds",
        "not-a-number",
    )
    with pytest.raises(orchestrator.DemoOrchestratorError, match="timeout disagrees"):
        orchestrator._validate_invocation_semantics(config, invalid_timeout)


@pytest.mark.parametrize("barrier", tuple(DemoCrashBarrier))
def test_fake_killer_demo_runs_every_phase_without_processes_or_training(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    barrier: DemoCrashBarrier,
) -> None:
    config, argv, calls = _fake_demo_dependencies(monkeypatch, tmp_path, barrier)

    bundle = orchestrator.run_killer_demo(config, invocation_argv=argv)

    assert calls["bundles"] == [bundle]
    assert calls["published"] == [(config.run_directory, bundle)]
    assert len(calls["cluster"]) == 5
    assert len(calls["publish"]) == (6 if barrier is DemoCrashBarrier.COMMIT_AFTER_RENAME else 5)
    assert len(calls["recover"]) == (8 if barrier is DemoCrashBarrier.COMMIT_AFTER_RENAME else 7)


@pytest.mark.parametrize(
    ("failure", "message"),
    (
        ("sessions", "session identities are not unique"),
        ("dirty", "source checkout must be clean"),
        ("genesis", "genesis stores selected different"),
        ("candidate", "candidate differs"),
        ("authority", "authority changed"),
        ("latest", "LATEST evidence is missing"),
        ("dataset", "dataset cache changed"),
        ("environment", "environment changed"),
    ),
)
def test_fake_killer_demo_fails_closed_at_each_retained_boundary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
    message: str,
) -> None:
    config, argv, calls = _fake_demo_dependencies(
        monkeypatch,
        tmp_path,
        DemoCrashBarrier.COMMIT_AFTER_FILE_FSYNC,
    )
    head = cast(VerifiedCheckpointHead, calls["head"][0])
    head_values = vars(cast(SimpleNamespace, head)).copy()

    def changed_head(**changes: object) -> VerifiedCheckpointHead:
        values = head_values.copy()
        values.update(changes)
        return cast(VerifiedCheckpointHead, SimpleNamespace(**values))

    if failure == "sessions":
        monkeypatch.setattr(orchestrator, "_session_id", lambda *_args: "0" * 32)
    elif failure == "dirty":
        monkeypatch.setattr(
            orchestrator,
            "_environment_snapshot",
            lambda _root: SimpleNamespace(git_dirty=True),
        )
    elif failure in {"genesis", "authority", "latest"}:
        recover_calls = 0
        if failure == "genesis":
            replacement = changed_head(manifest=object())
            target_call = 2
        elif failure == "authority":
            inner = vars(cast(SimpleNamespace, head.head)).copy()
            inner["commit_sha256"] = "9" * 64
            replacement = changed_head(head=SimpleNamespace(**inner))
            target_call = 4
        else:
            replacement = changed_head(latest=object())
            target_call = 4

        def changed_recovery(*args: object, **kwargs: object) -> VerifiedCheckpointHead:
            nonlocal recover_calls
            recover_calls += 1
            calls["recover"].append((args, kwargs))
            return replacement if recover_calls == target_call else head

        monkeypatch.setattr(orchestrator, "_recover", changed_recovery)
    elif failure == "candidate":
        publication = calls["publication"][0]
        publication_calls = 0

        def changed_publication(*_args: object) -> object:
            nonlocal publication_calls
            publication_calls += 1
            return publication if publication_calls == 1 else object()

        monkeypatch.setattr(orchestrator, "prepare_training_publication", changed_publication)
    elif failure == "dataset":
        dataset_files = calls["dataset_files"][0]
        observation_calls = 0

        def changed_dataset(_cache: Path) -> object:
            nonlocal observation_calls
            observation_calls += 1
            return dataset_files if observation_calls == 1 else (object(), object())

        monkeypatch.setattr(orchestrator, "_observe_dataset_files", changed_dataset)
    else:
        environment = calls["environment"][0]
        environment_calls = 0

        def changed_environment(_root: Path) -> object:
            nonlocal environment_calls
            environment_calls += 1
            return (
                environment
                if environment_calls < 3
                else SimpleNamespace(git_dirty=False, changed=True)
            )

        monkeypatch.setattr(orchestrator, "_environment_snapshot", changed_environment)

    with pytest.raises(orchestrator.DemoOrchestratorError, match=message):
        orchestrator.run_killer_demo(config, invocation_argv=argv)
    assert calls["published"] == []


def test_fake_killer_demo_rechecks_explicit_revision_before_creating_layout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config, argv, calls = _fake_demo_dependencies(
        monkeypatch,
        tmp_path,
        DemoCrashBarrier.COMMIT_AFTER_FILE_FSYNC,
    )
    checkout = SourceCheckout(repository=tmp_path, expected_revision="a" * 40)
    config = replace(config, source_checkout=checkout)
    argv = (
        *argv,
        "--repository",
        os.fspath(checkout.repository),
        "--expected-revision",
        checkout.expected_revision,
    )
    monkeypatch.setattr(
        orchestrator,
        "_environment_snapshot",
        lambda _root: SimpleNamespace(git_dirty=False, git_revision="b" * 40),
    )

    with pytest.raises(orchestrator.DemoOrchestratorError, match="revision changed"):
        orchestrator.run_killer_demo(config, invocation_argv=argv)
    assert calls["cluster"] == []


@pytest.mark.ml
@pytest.mark.process
@pytest.mark.slow
@pytest.mark.parametrize("barrier", tuple(DemoCrashBarrier))
def test_real_fashion_mnist_killer_demo_publishes_verified_bundle(
    barrier: DemoCrashBarrier,
) -> None:
    with tempfile.TemporaryDirectory(prefix="sl-demo-", dir="/tmp") as raw:
        run_directory = Path(raw) / barrier.value
        config = KillerDemoConfig(
            run_directory=run_directory,
            cache_directory=_CACHE_DIRECTORY,
            barrier=barrier,
            timeout_seconds=60.0,
        )
        argv = (
            "shardlift",
            "killer-demo",
            "--run-directory",
            os.fspath(run_directory),
            "--cache-directory",
            os.fspath(_CACHE_DIRECTORY),
            "--barrier",
            barrier.value,
        )

        bundle = orchestrator.run_killer_demo(config, invocation_argv=argv)

        assert type(bundle) is DemoArtifactBundle
        assert verify_bundle(run_directory) == bundle
        assert bundle.audit.body.checkpoints.candidate_installed is (
            barrier is DemoCrashBarrier.COMMIT_AFTER_RENAME
        )
        assert bundle.audit.body.checkpoints.final.world_size == 3
        assert bundle.audit.body.checkpoints.final.global_step == (
            3 if barrier is DemoCrashBarrier.COMMIT_AFTER_RENAME else 2
        )
        assert bundle.audit.body.checkpoints.reference.world_size == 4
        assert (
            bundle.audit.body.checkpoints.reference.global_step
            == bundle.audit.body.checkpoints.final.global_step
        )
        assert (
            bundle.audit.body.checkpoints.reference.logical_state_sha256
            == bundle.audit.body.checkpoints.final.logical_state_sha256
        )
        assert bundle.audit.body.states.recovered_w4.world_size == 4
        assert (
            bundle.audit.body.states.recovered_w4.logical_state_sha256
            == bundle.audit.body.states.final_w3.logical_state_sha256
        )
        _, trusted_workload = orchestrator._load_workload(config)
        trusted_expectations = orchestrator._expectations(
            trusted_workload,
            bundle.audit.body.inputs.run_id,
        )
        reference_identity = bundle.audit.body.checkpoints.reference
        with CheckpointStore.open(run_directory / "reference-checkpoint") as store:
            retained_reference = store.recover(
                trusted_expectations,
                limits=DEMO_SCAN_LIMITS,
                anchors=RollbackAnchors(
                    minimum_generation=reference_identity.generation,
                    required_ancestor_commit_sha256=reference_identity.commit_sha256,
                ),
            )
        assert type(retained_reference) is VerifiedCheckpointHead
        assert retained_reference.head.commit_sha256 == reference_identity.commit_sha256
        assert (
            retained_reference.head.verified_manifest.manifest_sha256
            == reference_identity.manifest_sha256
        )
        assert retained_reference.manifest.generation == reference_identity.generation
        assert retained_reference.manifest.global_step == reference_identity.global_step
        assert len(retained_reference.chain) == (
            3 if barrier is DemoCrashBarrier.COMMIT_AFTER_RENAME else 2
        )
        assert len(bundle.audit.body.processes.workers) == 19
        assert bundle.audit.body.processes.recovery.returncode == 0
        assert bundle.audit.body.processes.recovery.reaped is True
        assert bundle.audit.body.processes.recovery.evidence_bytes_seen > 0
        assert bundle.audit.body.processes.recovery.output_closed is True
        assert bundle.audit.body.evaluation.exact_logits_match is True
        assert not tuple(config.runtime_directory.iterdir())
        for name in (
            REFERENCE_EVALUATION_FILENAME,
            RECOVERED_EVALUATION_FILENAME,
            RECOVERY_EVIDENCE_FILENAME,
            AUDIT_FILENAME,
        ):
            metadata = (run_directory / name).stat()
            assert stat.S_ISREG(metadata.st_mode)
            assert stat.S_IMODE(metadata.st_mode) == 0o600
