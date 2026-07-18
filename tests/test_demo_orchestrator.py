from __future__ import annotations

import hashlib
import os
import stat
import struct
import sys
import tempfile
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest
from helpers.fashion_mnist_fixture import deterministic_fashion_mnist_workload

import shardlift.demo_orchestrator as orchestrator
from shardlift.checkpoint_authority import (
    CheckpointExpectations,
    RollbackAnchors,
    VerifiedCheckpointHead,
)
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
from shardlift.distributed_step import PreparedStepCandidate
from shardlift.killer_demo import (
    DEMO_SCAN_LIMITS,
    DemoCrashBarrier,
    KillerDemoConfig,
    ProductionWorkerCommand,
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


def test_ignored_run_namespace_inside_repository_is_accepted() -> None:
    orchestrator._require_ignored_if_inside_repository(
        _REPOSITORY_ROOT,
        _REPOSITORY_ROOT / ".shardlift" / "future-demo",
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
