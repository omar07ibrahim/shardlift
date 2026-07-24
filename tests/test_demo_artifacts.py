from __future__ import annotations

import errno
import hashlib
import math
import os
import secrets
import stat
import struct
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import pytest

import shardlift.demo_artifacts as artifacts_module
from shardlift.audit import (
    AUDIT_MAX_BYTES,
    AuditCheckpointEvidence,
    AuditCheckpointIdentity,
    AuditContractEvidence,
    AuditDatasetFile,
    AuditEnvironment,
    AuditEvaluation,
    AuditFaultEvidence,
    AuditInputs,
    AuditInvocation,
    AuditLedgerEvidence,
    AuditProcessEvidence,
    AuditPublisherExit,
    AuditRecoveryExit,
    AuditResources,
    AuditResult,
    AuditStateIdentity,
    AuditStates,
    AuditTimings,
    AuditWorkerExit,
    AuditWorkerGroup,
    KillerDemoAudit,
    KillerDemoAuditBody,
    decode_audit,
    encode_audit,
    fault_transcript_sha256,
    killer_demo_fault_transcript,
    killer_demo_session_id,
)
from shardlift.canonical import JSONValue, decode_canonical_json, encode_canonical_json
from shardlift.checkpoint_faults import CheckpointBarrier
from shardlift.checkpoint_fs import CheckpointOperationError, PinnedCheckpointRoot
from shardlift.checkpoint_write_io import (
    close_descriptor as production_close_descriptor,
)
from shardlift.checkpoint_write_io import (
    create_regular_file as production_create_regular_file,
)
from shardlift.checkpoint_write_io import (
    fsync_descriptor as production_fsync_descriptor,
)
from shardlift.checkpoint_write_io import (
    install_immutable as production_install_immutable,
)
from shardlift.cli import _verify_bundle_summary
from shardlift.demo_artifacts import (
    AUDIT_FILENAME,
    RECOVERED_EVALUATION_FILENAME,
    RECOVERY_EVIDENCE_FILENAME,
    REFERENCE_EVALUATION_FILENAME,
    DemoArtifactBundle,
    DemoArtifactCollisionError,
    DemoArtifactFilesystemError,
    DemoArtifactPublicationUncertainError,
    DemoArtifactValidationError,
    publish_bundle,
    verify_bundle,
)
from shardlift.demo_recovery_process import (
    RECOVERY_EVIDENCE_MAX_BYTES,
    DemoRecoveryEvidence,
    encode_recovery_evidence,
)
from shardlift.evaluation import (
    EVALUATION_BATCH_SIZE,
    EVALUATION_SCHEMA,
    FIXED_PROBE_COUNT,
    FIXED_PROBE_SAMPLE_IDS,
    FIXED_PROBE_TARGETS,
    MAX_EVALUATION_EVIDENCE_BYTES,
    decode_evaluation_evidence,
    encode_evaluation_evidence,
)
from shardlift.fashion_mnist import (
    FASHION_MNIST_COMMIT,
    FASHION_MNIST_RESOURCES,
    IMAGE_COLUMNS,
    IMAGE_ROWS,
    TEST_IMAGES_RESOURCE,
    TEST_LABELS_RESOURCE,
)
from shardlift.killer_demo import DemoCrashBarrier
from shardlift.model_spec import ModelSpec
from shardlift.state_roots import (
    StateRootRegistry,
    logical_run_state_root,
    training_state_root_from_roots,
)
from shardlift.workload import NORMALIZATION_RULE

_STATE_ROOTS = StateRootRegistry(model_spec=ModelSpec())
_EMPTY_SHA256 = hashlib.sha256(b"").hexdigest()


def _hex(character: str) -> str:
    return character * 64


def _private_directory(tmp_path: Path) -> Path:
    directory = tmp_path / "bundle"
    directory.mkdir(mode=0o700, parents=True)
    directory.chmod(0o700)
    return directory


def _state(
    *,
    world_size: int,
    model_root: str,
    optimizer_root: str,
    logical_root: str,
) -> AuditStateIdentity:
    return AuditStateIdentity(
        world_size=world_size,
        model_state_sha256=model_root,
        optimizer_state_sha256=optimizer_root,
        training_state_sha256=training_state_root_from_roots(
            model_root,
            optimizer_root,
            _STATE_ROOTS,
        ),
        logical_state_sha256=logical_root,
    )


def _checkpoint(
    *,
    generation: int,
    commit: str,
    manifest: str,
    logical_root: str,
    world_size: int,
    global_step: int,
) -> AuditCheckpointIdentity:
    return AuditCheckpointIdentity(
        generation=generation,
        commit_sha256=commit,
        manifest_sha256=manifest,
        logical_state_sha256=logical_root,
        world_size=world_size,
        global_step=global_step,
    )


def _evaluation_record(
    *,
    run_id: str,
    generation: int,
    commit_sha256: str,
    manifest_sha256: str,
    global_step: int,
    config_sha256: str,
    dataset_sha256: str,
    model_schema_sha256: str,
    state: AuditStateIdentity,
) -> dict[str, JSONValue]:
    zero_logits = b"\x00" * (FIXED_PROBE_COUNT * 10 * 4)
    f1 = (2.0 / 11.0,) + (0.0,) * 9
    confusion = [[1_000 if column == 0 else 0 for column in range(10)] for _ in range(10)]
    resources: list[JSONValue] = [
        {
            "expected_count": resource.expected_count,
            "filename": resource.filename,
            "kind": resource.kind,
            "sha256": resource.sha256,
        }
        for resource in (TEST_IMAGES_RESOURCE, TEST_LABELS_RESOURCE)
    ]
    return {
        "contract": {
            "batch_size": EVALUATION_BATCH_SIZE,
            "confusion_matrix": "rows-true-columns-predicted-argmax-first-index-v1",
            "fixed_probe_rule": "first-128-pinned-test-samples-in-source-order-v1",
            "loss": "per-sample-cross-entropy-f32-ordered-math-fsum-f64-mean-v1",
            "macro_f1": "unweighted-10-classes-zero-denominator-is-zero-v1",
            "normalization": NORMALIZATION_RULE,
        },
        "dataset": {
            "columns": IMAGE_COLUMNS,
            "content": {
                "labels_sha256": _hex("2"),
                "pixels_sha256": _hex("1"),
            },
            "count": 10_000,
            "name": "test",
            "resources": resources,
            "rows": IMAGE_ROWS,
            "source_commit": FASHION_MNIST_COMMIT,
        },
        "fixed_probes": {
            "logits": {
                "encoding": "ieee754-f32le-row-major",
                "float_hex": [[(0.0).hex()] * 10 for _ in range(FIXED_PROBE_COUNT)],
                "sha256": hashlib.sha256(zero_logits).hexdigest(),
                "shape": [FIXED_PROBE_COUNT, 10],
            },
            "predictions": [0] * FIXED_PROBE_COUNT,
            "sample_ids": list(FIXED_PROBE_SAMPLE_IDS),
            "targets": list(FIXED_PROBE_TARGETS),
        },
        "metrics": {
            "accuracy_hex": (0.1).hex(),
            "confusion_matrix": cast(JSONValue, confusion),
            "correct_count": 1_000,
            "loss_hex": struct.unpack("<f", struct.pack("<f", math.log(10.0)))[0].hex(),
            "macro_f1_hex": (math.fsum(f1) / 10).hex(),
            "per_class_f1_hex": [item.hex() for item in f1],
            "sample_count": 10_000,
        },
        "schema": EVALUATION_SCHEMA,
        "source_checkpoint": {
            "commit_sha256": commit_sha256,
            "config_sha256": config_sha256,
            "dataset_sha256": dataset_sha256,
            "generation": generation,
            "global_step": global_step,
            "logical_state_sha256": state.logical_state_sha256,
            "manifest_sha256": manifest_sha256,
            "model_schema_sha256": model_schema_sha256,
            "model_state_sha256": state.model_state_sha256,
            "optimizer_state_sha256": state.optimizer_state_sha256,
            "run_id": run_id,
            "training_state_sha256": state.training_state_sha256,
        },
    }


def _bundle() -> DemoArtifactBundle:
    run_id = _hex("a")
    config_sha256 = _hex("e")
    dataset_sha256 = _hex("d")
    next_cursor_sha256 = _hex("9")
    selected_logical = _hex("b")
    final_model = _hex("c")
    final_optimizer = _hex("0")
    final_logical = logical_run_state_root(
        run_id=run_id,
        config_sha256=config_sha256,
        dataset_sha256=dataset_sha256,
        model_schema_sha256=_STATE_ROOTS.model_schema_sha256,
        global_step=2,
        next_cursor_sha256=next_cursor_sha256,
        model_root=final_model,
        optimizer_root=final_optimizer,
    )
    selected_state = _state(
        world_size=4,
        model_root=_hex("4"),
        optimizer_root=_hex("5"),
        logical_root=selected_logical,
    )
    resharded_state = replace(selected_state, world_size=3)
    final_state = _state(
        world_size=3,
        model_root=final_model,
        optimizer_root=final_optimizer,
        logical_root=final_logical,
    )
    recovered_w4_state = replace(final_state, world_size=4)
    genesis = _checkpoint(
        generation=0,
        commit=_hex("1"),
        manifest=_hex("5"),
        logical_root=selected_logical,
        world_size=4,
        global_step=1,
    )
    candidate = _checkpoint(
        generation=1,
        commit=_hex("2"),
        manifest=_hex("6"),
        logical_root=final_logical,
        world_size=4,
        global_step=2,
    )
    reshard = _checkpoint(
        generation=1,
        commit=_hex("3"),
        manifest=_hex("7"),
        logical_root=selected_logical,
        world_size=3,
        global_step=1,
    )
    final = _checkpoint(
        generation=2,
        commit=_hex("4"),
        manifest=_hex("8"),
        logical_root=final_logical,
        world_size=3,
        global_step=2,
    )

    recovered = decode_evaluation_evidence(
        encode_canonical_json(
            _evaluation_record(
                run_id=run_id,
                generation=final.generation,
                commit_sha256=final.commit_sha256,
                manifest_sha256=final.manifest_sha256,
                global_step=final.global_step,
                config_sha256=config_sha256,
                dataset_sha256=dataset_sha256,
                model_schema_sha256=_STATE_ROOTS.model_schema_sha256,
                state=final_state,
            )
        )
    )
    reference = decode_evaluation_evidence(
        encode_canonical_json(
            _evaluation_record(
                run_id=run_id,
                generation=candidate.generation,
                commit_sha256=candidate.commit_sha256,
                manifest_sha256=candidate.manifest_sha256,
                global_step=final.global_step,
                config_sha256=config_sha256,
                dataset_sha256=dataset_sha256,
                model_schema_sha256=_STATE_ROOTS.model_schema_sha256,
                state=final_state,
            )
        )
    )
    reference_bytes = encode_evaluation_evidence(reference)
    recovered_bytes = encode_evaluation_evidence(recovered)
    probe_identity: dict[str, JSONValue] = {
        "schema": "shardlift.fixed-probe.identity.v1",
        "evaluation_pixels_sha256": recovered.evaluation_pixels_sha256,
        "evaluation_labels_sha256": recovered.evaluation_labels_sha256,
        "sample_ids": list(recovered.probe_sample_ids),
        "targets": list(recovered.probe_targets),
    }
    evaluation = AuditEvaluation(
        probe_sha256=hashlib.sha256(encode_canonical_json(probe_identity)).hexdigest(),
        reference_evidence_sha256=hashlib.sha256(reference_bytes).hexdigest(),
        recovered_evidence_sha256=hashlib.sha256(recovered_bytes).hexdigest(),
        reference_logits_sha256=reference.probe_logits_sha256,
        recovered_logits_sha256=recovered.probe_logits_sha256,
        sample_count=recovered.sample_count,
        loss=float.fromhex(recovered.loss_hex),
        accuracy=float.fromhex(recovered.accuracy_hex),
        macro_f1=float.fromhex(recovered.macro_f1_hex),
    )

    transcript = killer_demo_fault_transcript(CheckpointBarrier.COMMIT_AFTER_FILE_FSYNC)
    invocation_id = "0" * 32
    membership_epochs = {
        AuditWorkerGroup.W4_COLD: 0,
        AuditWorkerGroup.W4_STEP2: 1,
        AuditWorkerGroup.W4_STEP3: 2,
        AuditWorkerGroup.W4_RECOVERED: 3,
        AuditWorkerGroup.W3_CONTINUATION: 4,
    }
    worker_ranks = tuple(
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
    workers = tuple(
        AuditWorkerExit(
            group=group,
            rank=rank,
            run_id=run_id,
            session_id=killer_demo_session_id(invocation_id, group),
            membership_epoch=membership_epochs[group],
            pid=1_000 + index,
            peer_pid=1_000 + index,
            peer_uid=os.geteuid(),
            peer_gid=os.getegid(),
            sent_frame_bytes=1,
            received_frame_bytes=2,
            stderr_sha256=_EMPTY_SHA256,
            stderr_bytes_seen=0,
        )
        for index, (group, rank) in enumerate(worker_ranks)
    )
    workload_sha256 = _hex("3")
    recovery_evidence = DemoRecoveryEvidence(
        process_pid=901,
        barrier=DemoCrashBarrier.COMMIT_AFTER_FILE_FSYNC,
        recovery_config_sha256=_hex("6"),
        run_id=run_id,
        dataset_sha256=dataset_sha256,
        config_sha256=config_sha256,
        workload_sha256=workload_sha256,
        minimum_generation=genesis.generation,
        required_ancestor_commit_sha256=genesis.commit_sha256,
        genesis_commit_sha256=genesis.commit_sha256,
        genesis_manifest_sha256=genesis.manifest_sha256,
        generation=genesis.generation,
        global_step=genesis.global_step,
        world_size=genesis.world_size,
        pointer_status="current",
        commit_sha256=genesis.commit_sha256,
        manifest_sha256=genesis.manifest_sha256,
        logical_state_sha256=genesis.logical_state_sha256,
        cursor_epoch=0,
        cursor_batch=1,
        cursor_sha256=_hex("9"),
        replayed_batches=1,
        chain_length=1,
        latest_generation=genesis.generation,
        latest_commit_sha256=genesis.commit_sha256,
        latest_manifest_sha256=genesis.manifest_sha256,
    )
    recovery_bytes = encode_recovery_evidence(recovery_evidence)
    body = KillerDemoAuditBody(
        contract=AuditContractEvidence(),
        invocation=AuditInvocation(
            invocation_id=invocation_id,
            argv_sha256=_hex("7"),
            started_at_utc="2026-01-01T00:00:00Z",
            finished_at_utc="2026-01-01T00:00:01Z",
            model_seed=7,
        ),
        inputs=AuditInputs(
            run_id=run_id,
            dataset_sha256=dataset_sha256,
            configuration_sha256=config_sha256,
            workload_sha256=workload_sha256,
            model_schema_sha256=_STATE_ROOTS.model_schema_sha256,
        ),
        fault=AuditFaultEvidence(
            transcript=transcript,
            transcript_sha256=fault_transcript_sha256(transcript),
            acknowledged_events=len(transcript) - 1,
            target_index=len(transcript) - 1,
        ),
        processes=AuditProcessEvidence(
            publisher=AuditPublisherExit(
                pid=900,
                stderr_sha256=_EMPTY_SHA256,
                stderr_bytes_seen=0,
            ),
            recovery=AuditRecoveryExit(
                pid=901,
                evidence_sha256=hashlib.sha256(recovery_bytes).hexdigest(),
                evidence_bytes_seen=len(recovery_bytes),
            ),
            workers=workers,
        ),
        checkpoints=AuditCheckpointEvidence(
            genesis=genesis,
            candidate=candidate,
            reference=candidate,
            candidate_installed=False,
            selected=genesis,
            recovery_source="current",
            latest_before_crash_commit_sha256=genesis.commit_sha256,
            latest_at_recovery_commit_sha256=genesis.commit_sha256,
            replayed_steps=1,
            reshard=reshard,
            final=final,
        ),
        ledger=AuditLedgerEvidence(
            baseline_trace_sha256=_hex("8"),
            recovered_trace_sha256=_hex("8"),
            continued_trace_sha256=_hex("8"),
            next_cursor_sha256=next_cursor_sha256,
            committed_batches=2,
            replayed_batches=1,
        ),
        states=AuditStates(
            selected_w4=selected_state,
            resharded_w3=resharded_state,
            recovered_w4=recovered_w4_state,
            final_w3=final_state,
        ),
        evaluation=evaluation,
        resources=AuditResources(
            dataset_files=tuple(
                AuditDatasetFile(
                    filename=resource.filename,
                    sha256=resource.sha256,
                    compressed_bytes=1,
                )
                for resource in FASHION_MNIST_RESOURCES
            ),
            checkpoint_object_count=84,
            checkpoint_bytes=1,
            application_ipc_bytes=sum(
                worker.sent_frame_bytes + worker.received_frame_bytes for worker in workers
            ),
            timings=AuditTimings(
                baseline_seconds=0.1,
                fault_seconds=0.1,
                recovery_seconds=0.1,
                reshard_seconds=0.1,
                continuation_seconds=0.1,
            ),
        ),
        environment=AuditEnvironment(
            git_revision="a" * 40,
            git_dirty=False,
            python_version="3.12",
            torch_version="2.13",
            platform="linux-x86_64",
            kernel="test",
            cpu_count=1,
            intra_op_threads=1,
            inter_op_threads=1,
        ),
        result=AuditResult(),
    )
    return DemoArtifactBundle(
        reference_evaluation=reference,
        recovered_evaluation=recovered,
        recovery_evidence=recovery_evidence,
        audit=KillerDemoAudit(body=body),
    )


@pytest.fixture
def bundle() -> DemoArtifactBundle:
    return _bundle()


def _audit_with_recovery_record(
    audit: KillerDemoAudit,
    evidence: DemoRecoveryEvidence,
    *,
    evidence_bytes_seen: int | None = None,
) -> KillerDemoAudit:
    encoded = encode_recovery_evidence(evidence)
    recovery = replace(
        audit.body.processes.recovery,
        evidence_sha256=hashlib.sha256(encoded).hexdigest(),
        evidence_bytes_seen=(len(encoded) if evidence_bytes_seen is None else evidence_bytes_seen),
    )
    processes = replace(audit.body.processes, recovery=recovery)
    return KillerDemoAudit(body=replace(audit.body, processes=processes))


def _rename_recovery_evidence(bundle: DemoArtifactBundle) -> DemoRecoveryEvidence:
    checkpoints = bundle.audit.body.checkpoints
    selected = checkpoints.candidate
    original = bundle.recovery_evidence
    return DemoRecoveryEvidence(
        process_pid=original.process_pid,
        barrier=DemoCrashBarrier.COMMIT_AFTER_RENAME,
        recovery_config_sha256=original.recovery_config_sha256,
        run_id=original.run_id,
        dataset_sha256=original.dataset_sha256,
        config_sha256=original.config_sha256,
        workload_sha256=original.workload_sha256,
        minimum_generation=selected.generation,
        required_ancestor_commit_sha256=selected.commit_sha256,
        genesis_commit_sha256=checkpoints.genesis.commit_sha256,
        genesis_manifest_sha256=checkpoints.genesis.manifest_sha256,
        generation=selected.generation,
        global_step=selected.global_step,
        world_size=selected.world_size,
        pointer_status="stale",
        commit_sha256=selected.commit_sha256,
        manifest_sha256=selected.manifest_sha256,
        logical_state_sha256=selected.logical_state_sha256,
        cursor_epoch=0,
        cursor_batch=2,
        cursor_sha256=_hex("a"),
        replayed_batches=0,
        chain_length=2,
        latest_generation=checkpoints.genesis.generation,
        latest_commit_sha256=checkpoints.genesis.commit_sha256,
        latest_manifest_sha256=checkpoints.genesis.manifest_sha256,
    )


def test_round_trip_uses_exact_names_private_modes_and_immutable_marker(
    tmp_path: Path,
    bundle: DemoArtifactBundle,
) -> None:
    directory = _private_directory(tmp_path)

    publish_bundle(directory, bundle)

    assert sorted(item.name for item in directory.iterdir()) == sorted(
        (
            REFERENCE_EVALUATION_FILENAME,
            RECOVERED_EVALUATION_FILENAME,
            RECOVERY_EVIDENCE_FILENAME,
            AUDIT_FILENAME,
        )
    )
    for path in directory.iterdir():
        metadata = path.stat()
        assert stat.S_ISREG(metadata.st_mode)
        assert stat.S_IMODE(metadata.st_mode) == 0o600
        assert metadata.st_uid == os.geteuid()
        assert metadata.st_nlink == 1
    assert (directory / REFERENCE_EVALUATION_FILENAME).read_bytes() == (
        encode_evaluation_evidence(bundle.reference_evaluation)
    )
    assert (directory / RECOVERED_EVALUATION_FILENAME).read_bytes() == (
        encode_evaluation_evidence(bundle.recovered_evaluation)
    )
    assert (directory / RECOVERY_EVIDENCE_FILENAME).read_bytes() == (
        encode_recovery_evidence(bundle.recovery_evidence)
    )
    assert (directory / AUDIT_FILENAME).read_bytes() == encode_audit(bundle.audit)
    assert verify_bundle(directory) == bundle
    with pytest.raises(DemoArtifactCollisionError, match="already contains an audit marker"):
        publish_bundle(directory, bundle)


def test_verified_bundle_summary_is_structural_path_free_and_user_facing(
    tmp_path: Path,
    bundle: DemoArtifactBundle,
) -> None:
    directory = _private_directory(tmp_path)
    publish_bundle(directory, bundle)

    summary = _verify_bundle_summary(verify_bundle(directory))
    fault = cast(dict[str, JSONValue], summary["recorded_fault"])
    verification = cast(dict[str, JSONValue], summary["verification"])
    encoded = encode_canonical_json(summary)

    assert fault == {
        "barrier": "commit-after-file-fsync",
        "candidate_installed": False,
        "recovery_source": "current",
        "replayed_steps": 1,
    }
    assert verification["scope"] == "structural"
    assert verification["ml_provenance"] == "not-recomputed"
    assert verification["authenticity"] == "not-established"
    assert verification["freshness"] == "not-established"
    assert verification["rollback_resistance"] == "not-established"
    assert verification["local_file_identity_stable"] is True
    assert os.fsencode(directory) not in encoded


def test_verify_bundle_command_runs_with_torch_import_blocked(
    tmp_path: Path,
    bundle: DemoArtifactBundle,
) -> None:
    directory = _private_directory(tmp_path)
    publish_bundle(directory, bundle)
    script = """
import importlib.abc
import sys

class BlockTorch(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        del path, target
        if fullname == "torch" or fullname.startswith("torch."):
            raise ModuleNotFoundError("torch imports are blocked in this core-only check")
        return None

assert "torch" not in sys.modules
sys.meta_path.insert(0, BlockTorch())
from shardlift.cli import main
result = main(["verify-bundle", "--bundle-directory", sys.argv[1]])
assert "torch" not in sys.modules
raise SystemExit(result)
"""

    completed = subprocess.run(
        (sys.executable, "-I", "-B", "-c", script, os.fspath(directory)),
        check=True,
        capture_output=True,
    )

    assert completed.stderr == b""
    assert completed.stdout.endswith(b"\n")
    assert completed.stdout.count(b"\n") == 1
    summary = decode_canonical_json(completed.stdout[:-1])
    assert cast(dict[str, JSONValue], summary)["status"] == "ok"


def test_audit_is_installed_last(
    tmp_path: Path, bundle: DemoArtifactBundle, monkeypatch: pytest.MonkeyPatch
) -> None:
    directory = _private_directory(tmp_path)
    installed: list[str] = []
    real_install = production_install_immutable

    def recording_install(*args: Any, **kwargs: Any) -> object:
        installed.append(cast(str, args[3]))
        return real_install(*args, **kwargs)

    monkeypatch.setattr(artifacts_module, "install_immutable", recording_install)
    publish_bundle(directory, bundle)
    assert installed == [
        REFERENCE_EVALUATION_FILENAME,
        RECOVERED_EVALUATION_FILENAME,
        RECOVERY_EVIDENCE_FILENAME,
        AUDIT_FILENAME,
    ]


def _rewrite_relative(directory_fd: int, name: str, data: bytes) -> None:
    descriptor = os.open(name, os.O_WRONLY | os.O_TRUNC | os.O_CLOEXEC, dir_fd=directory_fd)
    try:
        assert os.write(descriptor, data) == len(data)
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def test_post_seal_preinstall_mutation_is_detected_after_successful_rename(
    tmp_path: Path,
    bundle: DemoArtifactBundle,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    directory = _private_directory(tmp_path)

    def mutate_then_install(*args: Any, **kwargs: Any) -> object:
        if args[3] == REFERENCE_EVALUATION_FILENAME:
            _rewrite_relative(cast(int, args[0]), cast(str, args[1]), b"mutated")
        return production_install_immutable(*args, **kwargs)

    monkeypatch.setattr(artifacts_module, "install_immutable", mutate_then_install)
    with pytest.raises(DemoArtifactFilesystemError, match="durably confirmed"):
        publish_bundle(directory, bundle)
    assert (directory / REFERENCE_EVALUATION_FILENAME).read_bytes() == b"mutated"
    assert not (directory / AUDIT_FILENAME).exists()


def test_reused_evaluation_is_reverified_after_install_helper_returns(
    tmp_path: Path,
    bundle: DemoArtifactBundle,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    directory = _private_directory(tmp_path)
    reference = directory / REFERENCE_EVALUATION_FILENAME
    reference.write_bytes(encode_evaluation_evidence(bundle.reference_evaluation))
    reference.chmod(0o600)

    def mutate_after_reuse(*args: Any, **kwargs: Any) -> object:
        result = production_install_immutable(*args, **kwargs)
        if args[3] == REFERENCE_EVALUATION_FILENAME:
            _rewrite_relative(cast(int, args[2]), cast(str, args[3]), b"changed-after-reuse")
        return result

    monkeypatch.setattr(artifacts_module, "install_immutable", mutate_after_reuse)
    with pytest.raises(DemoArtifactFilesystemError, match="durably confirmed"):
        publish_bundle(directory, bundle)
    assert reference.read_bytes() == b"changed-after-reuse"
    assert not (directory / AUDIT_FILENAME).exists()


@pytest.mark.parametrize(
    "mutated_filename",
    (
        REFERENCE_EVALUATION_FILENAME,
        RECOVERED_EVALUATION_FILENAME,
        RECOVERY_EVIDENCE_FILENAME,
    ),
)
def test_all_evidence_is_reverified_together_immediately_before_audit(
    tmp_path: Path,
    bundle: DemoArtifactBundle,
    monkeypatch: pytest.MonkeyPatch,
    mutated_filename: str,
) -> None:
    directory = _private_directory(tmp_path)
    real_publish_file = artifacts_module._publish_immutable_file

    def mutate_reference_after_recovered(
        directory_fd: int,
        root_device: int,
        destination: str,
        encoded: bytes,
        *,
        maximum_bytes: int,
        commit_marker: bool,
    ) -> None:
        real_publish_file(
            directory_fd,
            root_device,
            destination,
            encoded,
            maximum_bytes=maximum_bytes,
            commit_marker=commit_marker,
        )
        if destination == RECOVERY_EVIDENCE_FILENAME:
            _rewrite_relative(
                directory_fd,
                mutated_filename,
                b"changed-before-audit",
            )

    monkeypatch.setattr(
        artifacts_module,
        "_publish_immutable_file",
        mutate_reference_after_recovered,
    )
    with pytest.raises(DemoArtifactFilesystemError, match="cannot publish"):
        publish_bundle(directory, bundle)
    assert not (directory / AUDIT_FILENAME).exists()


def test_audit_postinstall_mutation_and_root_close_failure_are_uncertain(
    tmp_path: Path,
    bundle: DemoArtifactBundle,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mutated_directory = _private_directory(tmp_path / "mutated")

    def mutate_audit_then_install(*args: Any, **kwargs: Any) -> object:
        if args[3] == AUDIT_FILENAME:
            _rewrite_relative(cast(int, args[0]), cast(str, args[1]), b"mutated-audit")
        return production_install_immutable(*args, **kwargs)

    with monkeypatch.context() as scoped:
        scoped.setattr(artifacts_module, "install_immutable", mutate_audit_then_install)
        with pytest.raises(DemoArtifactPublicationUncertainError, match="durable bytes"):
            publish_bundle(mutated_directory, bundle)
    assert (mutated_directory / AUDIT_FILENAME).read_bytes() == b"mutated-audit"

    close_directory = _private_directory(tmp_path / "close")
    real_root_close = PinnedCheckpointRoot.close

    def root_close_then_fail(root: PinnedCheckpointRoot) -> None:
        real_root_close(root)
        raise CheckpointOperationError("injected root close failure")

    with monkeypatch.context() as scoped:
        scoped.setattr(PinnedCheckpointRoot, "close", root_close_then_fail)
        with pytest.raises(DemoArtifactPublicationUncertainError, match="did not finish cleanly"):
            publish_bundle(close_directory, bundle)
    assert verify_bundle(close_directory) == bundle


def test_partial_failure_leaves_only_orphan_evidence_and_retry_reuses_it(
    tmp_path: Path,
    bundle: DemoArtifactBundle,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    directory = _private_directory(tmp_path)
    real_create = production_create_regular_file
    calls = 0

    def fail_second(*args: Any, **kwargs: Any) -> int:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise CheckpointOperationError("injected create failure")
        return real_create(*args, **kwargs)

    with monkeypatch.context() as scoped:
        scoped.setattr(artifacts_module, "create_regular_file", fail_second)
        with pytest.raises(DemoArtifactFilesystemError, match="cannot publish"):
            publish_bundle(directory, bundle)

    assert (directory / REFERENCE_EVALUATION_FILENAME).is_file()
    assert not (directory / RECOVERED_EVALUATION_FILENAME).exists()
    assert not (directory / AUDIT_FILENAME).exists()
    publish_bundle(directory, bundle)
    assert verify_bundle(directory) == bundle


def test_foreign_exclusive_temporary_collision_is_never_removed(
    tmp_path: Path,
    bundle: DemoArtifactBundle,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    directory = _private_directory(tmp_path)
    token = "f" * 32
    foreign = directory / f".demo-artifact-{os.getpid()}-{token}.tmp"
    foreign.write_bytes(b"foreign")
    foreign.chmod(0o600)
    monkeypatch.setattr(secrets, "token_hex", lambda count: token)

    with pytest.raises(DemoArtifactCollisionError, match="temporary"):
        publish_bundle(directory, bundle)

    assert foreign.read_bytes() == b"foreign"
    assert not (directory / AUDIT_FILENAME).exists()


def test_different_orphan_collision_is_preserved_and_cannot_commit(
    tmp_path: Path,
    bundle: DemoArtifactBundle,
) -> None:
    directory = _private_directory(tmp_path)
    foreign = directory / REFERENCE_EVALUATION_FILENAME
    foreign.write_bytes(b"foreign")
    foreign.chmod(0o600)

    with pytest.raises(DemoArtifactCollisionError, match="differs"):
        publish_bundle(directory, bundle)

    assert foreign.read_bytes() == b"foreign"
    assert not (directory / AUDIT_FILENAME).exists()
    staged = [path for path in directory.iterdir() if path.name.startswith(".demo-artifact-")]
    assert len(staged) == 1
    assert staged[0].read_bytes() == encode_evaluation_evidence(bundle.reference_evaluation)


def test_commit_marker_fsync_failure_is_explicitly_uncertain(
    tmp_path: Path,
    bundle: DemoArtifactBundle,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    directory = _private_directory(tmp_path)
    real_fsync = production_fsync_descriptor
    directory_fsyncs = 0

    def fail_final_directory_fsync(file_fd: int, *, label: str) -> None:
        nonlocal directory_fsyncs
        if label == "demo artifact directory":
            directory_fsyncs += 1
            if directory_fsyncs == 4:
                raise CheckpointOperationError("injected directory fsync failure")
        real_fsync(file_fd, label=label)

    monkeypatch.setattr(artifacts_module, "fsync_descriptor", fail_final_directory_fsync)
    with pytest.raises(DemoArtifactPublicationUncertainError, match="durable bytes"):
        publish_bundle(directory, bundle)
    assert (directory / AUDIT_FILENAME).is_file()
    assert verify_bundle(directory) == bundle


def test_swapped_evaluations_fail_the_audit_hash_binding(
    tmp_path: Path,
    bundle: DemoArtifactBundle,
) -> None:
    directory = _private_directory(tmp_path)
    publish_bundle(directory, bundle)
    reference = directory / REFERENCE_EVALUATION_FILENAME
    recovered = directory / RECOVERED_EVALUATION_FILENAME
    temporary = directory / "swap.tmp"
    reference.rename(temporary)
    recovered.rename(reference)
    temporary.rename(recovered)

    with pytest.raises(DemoArtifactValidationError, match="reference evaluation digest"):
        verify_bundle(directory)


def test_missing_swapped_and_tampered_recovery_evidence_are_rejected(
    tmp_path: Path,
    bundle: DemoArtifactBundle,
) -> None:
    missing_directory = _private_directory(tmp_path / "missing")
    publish_bundle(missing_directory, bundle)
    (missing_directory / RECOVERY_EVIDENCE_FILENAME).unlink()
    with pytest.raises(
        DemoArtifactFilesystemError,
        match="cannot open required artifact recovery-evidence",
    ):
        verify_bundle(missing_directory)

    swapped_directory = _private_directory(tmp_path / "swapped")
    publish_bundle(swapped_directory, bundle)
    recovery = swapped_directory / RECOVERY_EVIDENCE_FILENAME
    reference = swapped_directory / REFERENCE_EVALUATION_FILENAME
    temporary = swapped_directory / "swap.tmp"
    recovery.rename(temporary)
    reference.rename(recovery)
    temporary.rename(reference)
    with pytest.raises(DemoArtifactFilesystemError, match=r"recovery-evidence.*byte budget"):
        verify_bundle(swapped_directory)

    tampered_directory = _private_directory(tmp_path / "tampered")
    publish_bundle(tampered_directory, bundle)
    tampered = replace(bundle.recovery_evidence, run_id=_hex("f"))
    (tampered_directory / RECOVERY_EVIDENCE_FILENAME).write_bytes(
        encode_recovery_evidence(tampered)
    )
    with pytest.raises(DemoArtifactValidationError, match="recovery evidence digest"):
        verify_bundle(tampered_directory)


def test_verify_rejects_symlink_mode_oversize_and_hard_link(
    tmp_path: Path,
    bundle: DemoArtifactBundle,
) -> None:
    symlink_directory = _private_directory(tmp_path / "symlink")
    publish_bundle(symlink_directory, bundle)
    recovered = symlink_directory / RECOVERED_EVALUATION_FILENAME
    recovered.unlink()
    recovered.symlink_to(REFERENCE_EVALUATION_FILENAME)
    with pytest.raises(DemoArtifactFilesystemError, match="unsafe"):
        verify_bundle(symlink_directory)

    mode_directory = _private_directory(tmp_path / "mode")
    publish_bundle(mode_directory, bundle)
    (mode_directory / AUDIT_FILENAME).chmod(0o640)
    with pytest.raises(DemoArtifactFilesystemError, match="mode-0600"):
        verify_bundle(mode_directory)

    oversized_directory = _private_directory(tmp_path / "oversized")
    publish_bundle(oversized_directory, bundle)
    oversized_audit = oversized_directory / AUDIT_FILENAME
    oversized_audit.unlink()
    oversized_audit.write_bytes(b"x" * (AUDIT_MAX_BYTES + 1))
    oversized_audit.chmod(0o600)
    with pytest.raises(DemoArtifactFilesystemError, match="byte budget"):
        verify_bundle(oversized_directory)

    oversized_recovery_directory = _private_directory(tmp_path / "oversized-recovery")
    publish_bundle(oversized_recovery_directory, bundle)
    oversized_recovery = oversized_recovery_directory / RECOVERY_EVIDENCE_FILENAME
    oversized_recovery.unlink()
    oversized_recovery.write_bytes(b"x" * (RECOVERY_EVIDENCE_MAX_BYTES + 1))
    oversized_recovery.chmod(0o600)
    with pytest.raises(DemoArtifactFilesystemError, match="byte budget"):
        verify_bundle(oversized_recovery_directory)

    hard_link_directory = _private_directory(tmp_path / "hard-link")
    publish_bundle(hard_link_directory, bundle)
    os.link(
        hard_link_directory / AUDIT_FILENAME,
        hard_link_directory / "second-link.json",
    )
    with pytest.raises(DemoArtifactFilesystemError, match="mode-0600"):
        verify_bundle(hard_link_directory)


def test_verify_detects_path_identity_race(
    tmp_path: Path,
    bundle: DemoArtifactBundle,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    directory = _private_directory(tmp_path)
    publish_bundle(directory, bundle)
    real_stat = os.stat
    changed = False

    def raced_stat(path: Any, *args: Any, **kwargs: Any) -> os.stat_result:
        nonlocal changed
        result = real_stat(path, *args, **kwargs)
        if path == AUDIT_FILENAME and kwargs.get("follow_symlinks") is False and not changed:
            changed = True
            values = list(result)
            values[stat.ST_INO] += 1
            return os.stat_result(values)
        return result

    monkeypatch.setattr(os, "stat", raced_stat)
    with pytest.raises(DemoArtifactFilesystemError, match="changed while being opened"):
        verify_bundle(directory)


@pytest.mark.parametrize(
    "filename",
    (
        AUDIT_FILENAME,
        REFERENCE_EVALUATION_FILENAME,
        RECOVERED_EVALUATION_FILENAME,
        RECOVERY_EVIDENCE_FILENAME,
    ),
)
@pytest.mark.parametrize("action", ("remove", "replace"))
def test_verify_rejects_removal_or_replacement_of_every_path_after_read(
    tmp_path: Path,
    bundle: DemoArtifactBundle,
    monkeypatch: pytest.MonkeyPatch,
    filename: str,
    action: str,
) -> None:
    directory = _private_directory(tmp_path)
    publish_bundle(directory, bundle)
    real_decode = decode_audit
    mutated = False

    def decode_then_mutate(encoded: bytes) -> KillerDemoAudit:
        nonlocal mutated
        if not mutated:
            mutated = True
            target = directory / filename
            if action == "remove":
                target.unlink()
            else:
                replacement = directory / f"replacement-{filename}"
                replacement.write_bytes(target.read_bytes())
                replacement.chmod(0o600)
                os.replace(replacement, target)
        return real_decode(encoded)

    monkeypatch.setattr(artifacts_module, "decode_audit", decode_then_mutate)
    with pytest.raises(
        DemoArtifactFilesystemError,
        match=r"cannot finish artifact identity check|changed during verification",
    ):
        verify_bundle(directory)
    assert mutated


def test_verify_rejects_bundle_root_path_replacement_after_read(
    tmp_path: Path,
    bundle: DemoArtifactBundle,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    directory = _private_directory(tmp_path)
    publish_bundle(directory, bundle)
    moved = directory.with_name("moved-bundle")
    real_decode = decode_audit

    def decode_then_replace_root(encoded: bytes) -> KillerDemoAudit:
        directory.rename(moved)
        directory.mkdir(mode=0o700)
        directory.chmod(0o700)
        return real_decode(encoded)

    monkeypatch.setattr(artifacts_module, "decode_audit", decode_then_replace_root)
    with pytest.raises(DemoArtifactFilesystemError, match="directory identity is unsafe"):
        verify_bundle(directory)


def test_missing_marker_and_invalid_dto_are_rejected(
    tmp_path: Path,
    bundle: DemoArtifactBundle,
) -> None:
    directory = _private_directory(tmp_path)
    with pytest.raises(DemoArtifactFilesystemError, match="cannot open required artifact audit"):
        verify_bundle(directory)
    with pytest.raises(DemoArtifactValidationError, match="exact bundle DTO"):
        publish_bundle(directory, cast(Any, object()))
    with pytest.raises(DemoArtifactValidationError, match="exact DTO types"):
        DemoArtifactBundle(
            reference_evaluation=cast(Any, object()),
            recovered_evaluation=bundle.recovered_evaluation,
            recovery_evidence=bundle.recovery_evidence,
            audit=bundle.audit,
        )
    with pytest.raises(DemoArtifactValidationError, match="exact DTO types"):
        DemoArtifactBundle(
            reference_evaluation=bundle.reference_evaluation,
            recovered_evaluation=bundle.recovered_evaluation,
            recovery_evidence=cast(Any, object()),
            audit=bundle.audit,
        )


def test_bundle_dto_rejects_an_audit_with_different_evidence_digest(
    bundle: DemoArtifactBundle,
) -> None:
    mismatched_evaluation = replace(
        bundle.audit.body.evaluation,
        reference_evidence_sha256=_hex("f"),
    )
    mismatched_audit = KillerDemoAudit(
        body=replace(bundle.audit.body, evaluation=mismatched_evaluation)
    )
    with pytest.raises(DemoArtifactValidationError, match="do not match"):
        DemoArtifactBundle(
            reference_evaluation=bundle.reference_evaluation,
            recovered_evaluation=bundle.recovered_evaluation,
            recovery_evidence=bundle.recovery_evidence,
            audit=mismatched_audit,
        )


def test_recovery_binding_rejects_wrong_exact_argument_types(
    bundle: DemoArtifactBundle,
) -> None:
    encoded = encode_recovery_evidence(bundle.recovery_evidence)
    cases = (
        (cast(Any, object()), bundle.recovery_evidence, encoded),
        (bundle.audit, cast(Any, object()), encoded),
        (bundle.audit, bundle.recovery_evidence, cast(Any, bytearray(encoded))),
        (bundle.audit, bundle.recovery_evidence, b""),
    )
    for audit, evidence, recovery_bytes in cases:
        with pytest.raises(DemoArtifactValidationError, match="requires exact"):
            artifacts_module._verify_audit_recovery_binding(
                audit,
                evidence,
                recovery_bytes,
            )


def test_recovery_binding_rejects_process_digest_length_pid_and_barrier(
    bundle: DemoArtifactBundle,
) -> None:
    encoded = encode_recovery_evidence(bundle.recovery_evidence)
    with pytest.raises(DemoArtifactValidationError, match="digest"):
        artifacts_module._verify_audit_recovery_binding(
            bundle.audit,
            bundle.recovery_evidence,
            b"different",
        )

    wrong_length_audit = _audit_with_recovery_record(
        bundle.audit,
        bundle.recovery_evidence,
        evidence_bytes_seen=len(encoded) + 1,
    )
    with pytest.raises(DemoArtifactValidationError, match="byte count"):
        artifacts_module._verify_audit_recovery_binding(
            wrong_length_audit,
            bundle.recovery_evidence,
            encoded,
        )

    wrong_pid = replace(bundle.recovery_evidence, process_pid=902)
    wrong_pid_audit = _audit_with_recovery_record(bundle.audit, wrong_pid)
    with pytest.raises(DemoArtifactValidationError, match="PID"):
        artifacts_module._verify_audit_recovery_binding(
            wrong_pid_audit,
            wrong_pid,
            encode_recovery_evidence(wrong_pid),
        )

    wrong_barrier = _rename_recovery_evidence(bundle)
    wrong_barrier_audit = _audit_with_recovery_record(bundle.audit, wrong_barrier)
    with pytest.raises(DemoArtifactValidationError, match="barrier"):
        artifacts_module._verify_audit_recovery_binding(
            wrong_barrier_audit,
            wrong_barrier,
            encode_recovery_evidence(wrong_barrier),
        )


@pytest.mark.parametrize(
    ("field", "different"),
    (
        ("run_id", _hex("f")),
        ("dataset_sha256", _hex("f")),
        ("config_sha256", _hex("f")),
        ("workload_sha256", _hex("f")),
        ("minimum_generation", 1),
        ("required_ancestor_commit_sha256", _hex("f")),
        ("generation", 1),
        ("global_step", 2),
        ("world_size", 3),
        ("commit_sha256", _hex("f")),
        ("manifest_sha256", _hex("f")),
        ("logical_state_sha256", _hex("f")),
        ("pointer_status", "stale"),
        ("genesis_commit_sha256", _hex("f")),
        ("genesis_manifest_sha256", _hex("f")),
        ("chain_length", 2),
        ("latest_generation", 1),
        ("latest_commit_sha256", _hex("f")),
        ("latest_manifest_sha256", _hex("f")),
        ("replayed_batches", 0),
    ),
)
def test_recovery_binding_checks_every_reconstructible_semantic_field(
    bundle: DemoArtifactBundle,
    field: str,
    different: object,
) -> None:
    # The binding helper is called only after canonical decoding/encoding.  An
    # unsafe exact-type clone lets this unit test isolate each individual audit
    # comparison, including combinations the recovery DTO itself rejects first.
    mismatched = replace(bundle.recovery_evidence)
    object.__setattr__(mismatched, field, different)
    with pytest.raises(DemoArtifactValidationError, match="differs from audit"):
        artifacts_module._verify_audit_recovery_binding(
            bundle.audit,
            mismatched,
            encode_recovery_evidence(bundle.recovery_evidence),
        )


def test_recovery_binding_checks_outcome_precrash_latest_and_both_replay_views(
    bundle: DemoArtifactBundle,
) -> None:
    rename_evidence = _rename_recovery_evidence(bundle)
    rename_audit = _audit_with_recovery_record(bundle.audit, rename_evidence)
    transcript = killer_demo_fault_transcript(CheckpointBarrier.COMMIT_AFTER_RENAME)
    rename_fault = AuditFaultEvidence(
        transcript=transcript,
        transcript_sha256=fault_transcript_sha256(transcript),
        acknowledged_events=len(transcript) - 1,
        target_index=len(transcript) - 1,
    )
    inconsistent_checkpoints = replace(rename_audit.body.checkpoints)
    object.__setattr__(
        inconsistent_checkpoints,
        "selected",
        inconsistent_checkpoints.candidate,
    )
    object.__setattr__(inconsistent_checkpoints, "recovery_source", "stale")
    object.__setattr__(inconsistent_checkpoints, "replayed_steps", 0)
    zero_replay_ledger = replace(rename_audit.body.ledger, replayed_batches=0)
    inconsistent_body = replace(rename_audit.body)
    object.__setattr__(inconsistent_body, "fault", rename_fault)
    object.__setattr__(inconsistent_body, "checkpoints", inconsistent_checkpoints)
    object.__setattr__(inconsistent_body, "ledger", zero_replay_ledger)
    inconsistent_audit = replace(rename_audit)
    object.__setattr__(inconsistent_audit, "body", inconsistent_body)
    with pytest.raises(DemoArtifactValidationError, match="outcome"):
        artifacts_module._verify_audit_recovery_binding(
            inconsistent_audit,
            rename_evidence,
            encode_recovery_evidence(rename_evidence),
        )

    precrash_checkpoints = replace(bundle.audit.body.checkpoints)
    object.__setattr__(
        precrash_checkpoints,
        "latest_before_crash_commit_sha256",
        _hex("f"),
    )
    precrash_body = replace(bundle.audit.body)
    object.__setattr__(precrash_body, "checkpoints", precrash_checkpoints)
    precrash_audit = replace(bundle.audit)
    object.__setattr__(precrash_audit, "body", precrash_body)
    with pytest.raises(DemoArtifactValidationError, match="pre-crash LATEST"):
        artifacts_module._verify_audit_recovery_binding(
            precrash_audit,
            bundle.recovery_evidence,
            encode_recovery_evidence(bundle.recovery_evidence),
        )

    mismatched_ledger = replace(bundle.audit.body.ledger, replayed_batches=0)
    ledger_body = replace(bundle.audit.body)
    object.__setattr__(ledger_body, "ledger", mismatched_ledger)
    ledger_audit = replace(bundle.audit)
    object.__setattr__(ledger_audit, "body", ledger_body)
    with pytest.raises(DemoArtifactValidationError, match="ledger replay count"):
        artifacts_module._verify_audit_recovery_binding(
            ledger_audit,
            bundle.recovery_evidence,
            encode_recovery_evidence(bundle.recovery_evidence),
        )


def test_recovery_config_digest_and_cursor_remain_opaque_but_are_persisted(
    bundle: DemoArtifactBundle,
) -> None:
    opaque = replace(
        bundle.recovery_evidence,
        recovery_config_sha256=_hex("f"),
        cursor_epoch=1,
        cursor_batch=0,
        cursor_sha256=_hex("e"),
    )
    rebound_audit = _audit_with_recovery_record(bundle.audit, opaque)
    rebound = DemoArtifactBundle(
        reference_evaluation=bundle.reference_evaluation,
        recovered_evaluation=bundle.recovered_evaluation,
        recovery_evidence=opaque,
        audit=rebound_audit,
    )
    assert encode_recovery_evidence(rebound.recovery_evidence) != encode_recovery_evidence(
        bundle.recovery_evidence
    )


def test_verify_checks_recovery_byte_count_before_decoding(
    tmp_path: Path,
    bundle: DemoArtifactBundle,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    directory = _private_directory(tmp_path)
    publish_bundle(directory, bundle)
    encoded = encode_recovery_evidence(bundle.recovery_evidence)
    wrong_length_audit = _audit_with_recovery_record(
        bundle.audit,
        bundle.recovery_evidence,
        evidence_bytes_seen=len(encoded) + 1,
    )
    monkeypatch.setattr(artifacts_module, "decode_audit", lambda _: wrong_length_audit)
    with pytest.raises(DemoArtifactValidationError, match="byte count"):
        verify_bundle(directory)


def test_oversized_internal_publication_input_is_rejected(tmp_path: Path) -> None:
    directory = _private_directory(tmp_path)
    descriptor = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        with pytest.raises(DemoArtifactValidationError, match="publication budget"):
            artifacts_module._publish_immutable_file(
                descriptor,
                os.fstat(descriptor).st_dev,
                "oversized.json",
                b"x" * (MAX_EVALUATION_EVIDENCE_BYTES + 1),
                maximum_bytes=MAX_EVALUATION_EVIDENCE_BYTES,
                commit_marker=False,
            )
    finally:
        os.close(descriptor)


def test_exact_bundle_type_and_recovered_digest_are_enforced(
    tmp_path: Path,
    bundle: DemoArtifactBundle,
) -> None:
    class BundleSubclass(DemoArtifactBundle):
        pass

    with pytest.raises(DemoArtifactValidationError, match="exact DemoArtifactBundle type"):
        BundleSubclass(
            reference_evaluation=bundle.reference_evaluation,
            recovered_evaluation=bundle.recovered_evaluation,
            recovery_evidence=bundle.recovery_evidence,
            audit=bundle.audit,
        )

    directory = _private_directory(tmp_path)
    publish_bundle(directory, bundle)
    (directory / RECOVERED_EVALUATION_FILENAME).write_bytes(
        encode_evaluation_evidence(bundle.reference_evaluation)
    )
    with pytest.raises(DemoArtifactValidationError, match="recovered evaluation digest"):
        verify_bundle(directory)


def test_evaluation_directory_fsync_failure_never_creates_marker(
    tmp_path: Path,
    bundle: DemoArtifactBundle,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    directory = _private_directory(tmp_path)
    real_fsync = production_fsync_descriptor

    def fail_first_directory_fsync(file_fd: int, *, label: str) -> None:
        if label == "demo artifact directory":
            raise CheckpointOperationError("injected evaluation directory fsync failure")
        real_fsync(file_fd, label=label)

    monkeypatch.setattr(artifacts_module, "fsync_descriptor", fail_first_directory_fsync)
    with pytest.raises(DemoArtifactFilesystemError, match="could not be durably confirmed"):
        publish_bundle(directory, bundle)
    assert (directory / REFERENCE_EVALUATION_FILENAME).is_file()
    assert not (directory / AUDIT_FILENAME).exists()


def test_staged_failures_leave_private_random_temps_without_destructive_cleanup(
    tmp_path: Path,
    bundle: DemoArtifactBundle,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    directory = _private_directory(tmp_path)
    descriptor = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        with monkeypatch.context() as scoped:
            scoped.setattr(artifacts_module, "write_all", lambda *args, **kwargs: None)
            with pytest.raises(DemoArtifactFilesystemError, match="metadata changed"):
                artifacts_module._publish_immutable_file(
                    descriptor,
                    os.fstat(descriptor).st_dev,
                    "empty-stage.json",
                    b"expected",
                    maximum_bytes=100,
                    commit_marker=False,
                )
        staged_after_write = [
            path for path in directory.iterdir() if path.name.startswith(".demo-artifact-")
        ]
        assert len(staged_after_write) == 1
        assert staged_after_write[0].read_bytes() == b""

        with monkeypatch.context() as scoped:
            real_path_metadata = artifacts_module._path_metadata

            def changed_path_metadata(
                directory_fd: int,
                name: str,
                *,
                label: str,
            ) -> os.stat_result:
                metadata = real_path_metadata(directory_fd, name, label=label)
                values = list(metadata)
                values[stat.ST_INO] += 1
                return os.stat_result(values)

            scoped.setattr(artifacts_module, "_path_metadata", changed_path_metadata)
            with pytest.raises(DemoArtifactFilesystemError, match="pathname changed"):
                artifacts_module._publish_immutable_file(
                    descriptor,
                    os.fstat(descriptor).st_dev,
                    "changed-stage.json",
                    b"expected",
                    maximum_bytes=100,
                    commit_marker=False,
                )
        staged_after_race = [
            path for path in directory.iterdir() if path.name.startswith(".demo-artifact-")
        ]
        assert len(staged_after_race) == 2
        assert sorted(path.read_bytes() for path in staged_after_race) == [b"", b"expected"]
    finally:
        os.close(descriptor)


def test_audit_marker_preflight_and_private_directory_errors_are_wrapped(
    tmp_path: Path,
    bundle: DemoArtifactBundle,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    directory = _private_directory(tmp_path)
    descriptor = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        with monkeypatch.context() as scoped:
            scoped.setattr(
                os,
                "stat",
                lambda *args, **kwargs: (_ for _ in ()).throw(PermissionError("injected")),
            )
            with pytest.raises(DemoArtifactFilesystemError, match="preflight"):
                artifacts_module._require_absent_audit_marker(descriptor)
    finally:
        os.close(descriptor)

    directory.chmod(0o755)
    with pytest.raises(DemoArtifactFilesystemError, match="cannot publish"):
        publish_bundle(directory, bundle)
    with pytest.raises(DemoArtifactFilesystemError, match="cannot read"):
        verify_bundle(directory)


def test_bounded_reader_retries_trailing_read_interrupts(
    tmp_path: Path,
    bundle: DemoArtifactBundle,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    directory = _private_directory(tmp_path)
    publish_bundle(directory, bundle)
    real_read = os.read
    interrupted = False

    def interrupted_trailing_read(file_fd: int, size: int) -> bytes:
        nonlocal interrupted
        if size == 1 and not interrupted:
            interrupted = True
            raise InterruptedError(errno.EINTR, "injected trailing EINTR")
        return real_read(file_fd, size)

    monkeypatch.setattr(os, "read", interrupted_trailing_read)
    assert verify_bundle(directory) == bundle
    assert interrupted


def test_bounded_reader_rejects_io_error_and_early_eof(
    tmp_path: Path,
    bundle: DemoArtifactBundle,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    directory = _private_directory(tmp_path)
    publish_bundle(directory, bundle)
    with monkeypatch.context() as scoped:
        scoped.setattr(
            os,
            "read",
            lambda *args, **kwargs: (_ for _ in ()).throw(OSError(errno.EIO, "injected")),
        )
        with pytest.raises(DemoArtifactFilesystemError, match="cannot read"):
            verify_bundle(directory)
    with monkeypatch.context() as scoped:
        scoped.setattr(os, "read", lambda *args, **kwargs: b"")
        with pytest.raises(DemoArtifactFilesystemError, match="changed or ended"):
            verify_bundle(directory)


def test_open_and_final_identity_failures_are_rejected(
    tmp_path: Path,
    bundle: DemoArtifactBundle,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    directory = _private_directory(tmp_path)
    publish_bundle(directory, bundle)
    descriptor = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    root_device = os.fstat(descriptor).st_dev
    try:
        with monkeypatch.context() as scoped:
            scoped.setattr(
                os,
                "fstat",
                lambda *args, **kwargs: (_ for _ in ()).throw(OSError("injected fstat")),
            )
            with pytest.raises(DemoArtifactFilesystemError, match="cannot inspect artifact"):
                artifacts_module._open_pinned_artifact(
                    descriptor,
                    root_device,
                    AUDIT_FILENAME,
                    maximum_bytes=AUDIT_MAX_BYTES,
                )

        pinned = artifacts_module._open_pinned_artifact(
            descriptor,
            root_device,
            AUDIT_FILENAME,
            maximum_bytes=AUDIT_MAX_BYTES,
        )
        try:
            with monkeypatch.context() as scoped:
                scoped.setattr(
                    os,
                    "stat",
                    lambda *args, **kwargs: (_ for _ in ()).throw(OSError("injected stat")),
                )
                with pytest.raises(DemoArtifactFilesystemError, match="cannot finish"):
                    artifacts_module._read_pinned_artifact(descriptor, pinned)
        finally:
            production_close_descriptor(
                pinned.descriptor,
                operation="closing direct pinned test artifact",
            )
    finally:
        os.close(descriptor)


def test_close_failure_is_propagated_only_without_a_primary_error(
    tmp_path: Path,
    bundle: DemoArtifactBundle,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    success_directory = _private_directory(tmp_path / "success")
    publish_bundle(success_directory, bundle)
    real_close = production_close_descriptor

    def close_then_fail(file_fd: int, *, operation: str, suppress_errors: bool = False) -> None:
        real_close(file_fd, operation=operation, suppress_errors=suppress_errors)
        raise OSError("injected close")

    with monkeypatch.context() as scoped:
        scoped.setattr(artifacts_module, "close_descriptor", close_then_fail)
        with pytest.raises(DemoArtifactFilesystemError, match="cannot close"):
            verify_bundle(success_directory)

    invalid_directory = _private_directory(tmp_path / "primary")
    publish_bundle(invalid_directory, bundle)
    (invalid_directory / AUDIT_FILENAME).write_bytes(b"{}")
    (invalid_directory / AUDIT_FILENAME).chmod(0o600)
    with monkeypatch.context() as scoped:
        scoped.setattr(artifacts_module, "close_descriptor", close_then_fail)
        with pytest.raises(DemoArtifactValidationError, match="persisted demo artifact"):
            verify_bundle(invalid_directory)


def test_invalid_canonical_audit_is_reported_as_bundle_validation_error(
    tmp_path: Path,
    bundle: DemoArtifactBundle,
) -> None:
    directory = _private_directory(tmp_path)
    publish_bundle(directory, bundle)
    audit = directory / AUDIT_FILENAME
    audit.write_bytes(b"{}")
    audit.chmod(0o600)
    with pytest.raises(
        DemoArtifactValidationError, match="persisted demo artifact bundle is invalid"
    ):
        verify_bundle(directory)


def test_install_errors_are_bounded_and_audit_install_is_uncertain(
    tmp_path: Path,
    bundle: DemoArtifactBundle,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    evaluation_directory = _private_directory(tmp_path / "evaluation")

    def fail_all_installs(*args: Any, **kwargs: Any) -> object:
        raise CheckpointOperationError("injected install error")

    with monkeypatch.context() as scoped:
        scoped.setattr(artifacts_module, "install_immutable", fail_all_installs)
        with pytest.raises(DemoArtifactFilesystemError, match="cannot publish"):
            publish_bundle(evaluation_directory, bundle)
    assert not (evaluation_directory / AUDIT_FILENAME).exists()

    audit_directory = _private_directory(tmp_path / "audit")

    def fail_only_audit(*args: Any, **kwargs: Any) -> object:
        if args[3] == AUDIT_FILENAME:
            raise CheckpointOperationError("injected audit install error")
        return production_install_immutable(*args, **kwargs)

    with monkeypatch.context() as scoped:
        scoped.setattr(artifacts_module, "install_immutable", fail_only_audit)
        with pytest.raises(DemoArtifactPublicationUncertainError, match="outcome is uncertain"):
            publish_bundle(audit_directory, bundle)


def test_exceptional_closes_never_replace_the_primary_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    directory = _private_directory(tmp_path)
    descriptor = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    real_close = production_close_descriptor

    def close_then_fail(file_fd: int, *, operation: str, suppress_errors: bool = False) -> None:
        real_close(file_fd, operation=operation, suppress_errors=suppress_errors)
        raise OSError("injected close error")

    try:
        with monkeypatch.context() as scoped:
            scoped.setattr(
                artifacts_module,
                "write_all",
                lambda *args, **kwargs: (_ for _ in ()).throw(ValueError("primary write error")),
            )
            scoped.setattr(artifacts_module, "close_descriptor", close_then_fail)
            with pytest.raises(ValueError, match="primary write error"):
                artifacts_module._publish_immutable_file(
                    descriptor,
                    os.fstat(descriptor).st_dev,
                    "failed-write.json",
                    b"value",
                    maximum_bytes=100,
                    commit_marker=False,
                )

        unsafe = directory / "unsafe.json"
        unsafe.write_bytes(b"unsafe")
        unsafe.chmod(0o640)
        with monkeypatch.context() as scoped:
            scoped.setattr(artifacts_module, "close_descriptor", close_then_fail)
            with pytest.raises(DemoArtifactFilesystemError, match="mode-0600"):
                artifacts_module._open_pinned_artifact(
                    descriptor,
                    os.fstat(descriptor).st_dev,
                    unsafe.name,
                    maximum_bytes=100,
                )
    finally:
        os.close(descriptor)


def test_retryable_oserror_invalid_read_and_trailing_bytes_are_rejected(
    tmp_path: Path,
    bundle: DemoArtifactBundle,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    directory = _private_directory(tmp_path)
    publish_bundle(directory, bundle)
    real_read = os.read

    class RetryableOSError(OSError):
        pass

    retry_error = RetryableOSError("injected EINTR")
    retry_error.errno = errno.EINTR
    retried = False

    def retry_once(file_fd: int, size: int) -> bytes:
        nonlocal retried
        if not retried:
            retried = True
            raise retry_error
        return real_read(file_fd, size)

    with monkeypatch.context() as scoped:
        scoped.setattr(os, "read", retry_once)
        assert verify_bundle(directory) == bundle
    assert retried

    with monkeypatch.context() as scoped:
        scoped.setattr(os, "read", lambda *args, **kwargs: cast(bytes, bytearray(b"x")))
        with pytest.raises(DemoArtifactFilesystemError, match="invalid read bytes"):
            verify_bundle(directory)

    directory_fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    pinned = artifacts_module._open_pinned_artifact(
        directory_fd,
        os.fstat(directory_fd).st_dev,
        AUDIT_FILENAME,
        maximum_bytes=AUDIT_MAX_BYTES,
    )
    try:
        with (directory / AUDIT_FILENAME).open("ab") as stream:
            stream.write(b"trailing")
            stream.flush()
            os.fsync(stream.fileno())
        with pytest.raises(DemoArtifactFilesystemError, match="trailing bytes"):
            artifacts_module._read_pinned_artifact(directory_fd, pinned)
    finally:
        production_close_descriptor(
            pinned.descriptor,
            operation="closing trailing-byte test artifact",
        )
        os.close(directory_fd)


def test_root_inspection_and_same_inode_directory_change_are_rejected(
    tmp_path: Path,
    bundle: DemoArtifactBundle,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    inspect_directory = _private_directory(tmp_path / "inspect")
    with PinnedCheckpointRoot(inspect_directory) as root:
        with monkeypatch.context() as scoped:
            scoped.setattr(
                os,
                "stat",
                lambda *args, **kwargs: (_ for _ in ()).throw(OSError("injected root stat")),
            )
            with pytest.raises(
                DemoArtifactFilesystemError, match="cannot inspect bundle directory"
            ):
                artifacts_module._root_snapshot(root)

    changed_directory = _private_directory(tmp_path / "changed")
    publish_bundle(changed_directory, bundle)
    real_decode = decode_audit

    def decode_then_change_directory(encoded: bytes) -> KillerDemoAudit:
        extra = changed_directory / "extra.json"
        extra.write_bytes(b"extra")
        extra.chmod(0o600)
        return real_decode(encoded)

    monkeypatch.setattr(artifacts_module, "decode_audit", decode_then_change_directory)
    with pytest.raises(DemoArtifactFilesystemError, match="directory changed"):
        verify_bundle(changed_directory)


def test_demo_artifact_error_after_marker_is_also_uncertain(
    tmp_path: Path,
    bundle: DemoArtifactBundle,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    directory = _private_directory(tmp_path)
    real_close = PinnedCheckpointRoot.close

    def close_then_demo_error(root: PinnedCheckpointRoot) -> None:
        real_close(root)
        raise DemoArtifactFilesystemError("injected demo close error")

    monkeypatch.setattr(PinnedCheckpointRoot, "close", close_then_demo_error)
    with pytest.raises(DemoArtifactPublicationUncertainError, match="did not finish cleanly"):
        publish_bundle(directory, bundle)


def test_path_metadata_error_is_bounded(tmp_path: Path) -> None:
    directory = _private_directory(tmp_path)
    descriptor = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        with pytest.raises(DemoArtifactFilesystemError, match="cannot inspect missing pathname"):
            artifacts_module._path_metadata(descriptor, "missing", label="missing")
    finally:
        os.close(descriptor)
