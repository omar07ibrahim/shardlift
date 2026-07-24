from __future__ import annotations

import hashlib
from dataclasses import replace

import pytest

from tools import render_readme_visuals as visuals


def _digest(label: str) -> str:
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


def _checkpoint(
    stage: str,
    *,
    generation: int,
    global_step: int,
    world_size: int,
    commit_label: str,
    logical_state_sha256: str,
) -> visuals.CheckpointEvidence:
    return visuals.CheckpointEvidence(
        stage=stage,
        generation=generation,
        global_step=global_step,
        world_size=world_size,
        commit_sha256=_digest(commit_label),
        logical_state_sha256=logical_state_sha256,
    )


def _run(run_id: str) -> visuals.RunEvidence:
    genesis_root = _digest("genesis-root")
    candidate_root = _digest("candidate-root")
    continued_root = _digest("continued-root")
    if run_id == "file-fsync":
        barrier = "commit-after-file-fsync"
        candidate_installed = False
        recovery_source = "current"
        replayed_steps = 1
        transcript_events = 342
        checkpoints = (
            _checkpoint(
                "genesis",
                generation=0,
                global_step=1,
                world_size=4,
                commit_label="genesis-commit",
                logical_state_sha256=genesis_root,
            ),
            _checkpoint(
                "candidate",
                generation=1,
                global_step=2,
                world_size=4,
                commit_label="candidate-commit",
                logical_state_sha256=candidate_root,
            ),
            _checkpoint(
                "selected",
                generation=0,
                global_step=1,
                world_size=4,
                commit_label="genesis-commit",
                logical_state_sha256=genesis_root,
            ),
            _checkpoint(
                "reshard",
                generation=1,
                global_step=1,
                world_size=3,
                commit_label="file-reshard-commit",
                logical_state_sha256=genesis_root,
            ),
            _checkpoint(
                "final",
                generation=2,
                global_step=2,
                world_size=3,
                commit_label="file-final-commit",
                logical_state_sha256=candidate_root,
            ),
            _checkpoint(
                "reference",
                generation=1,
                global_step=2,
                world_size=4,
                commit_label="candidate-commit",
                logical_state_sha256=candidate_root,
            ),
        )
        states = (
            visuals.StateEvidence("selected_w4", 4, genesis_root),
            visuals.StateEvidence("resharded_w3", 3, genesis_root),
            visuals.StateEvidence("recovered_w4", 4, candidate_root),
            visuals.StateEvidence("final_w3", 3, candidate_root),
        )
        final_batches = 2
    else:
        assert run_id == "rename"
        barrier = "commit-after-rename"
        candidate_installed = True
        recovery_source = "stale"
        replayed_steps = 0
        transcript_events = 343
        checkpoints = (
            _checkpoint(
                "genesis",
                generation=0,
                global_step=1,
                world_size=4,
                commit_label="genesis-commit",
                logical_state_sha256=genesis_root,
            ),
            _checkpoint(
                "candidate",
                generation=1,
                global_step=2,
                world_size=4,
                commit_label="candidate-commit",
                logical_state_sha256=candidate_root,
            ),
            _checkpoint(
                "selected",
                generation=1,
                global_step=2,
                world_size=4,
                commit_label="candidate-commit",
                logical_state_sha256=candidate_root,
            ),
            _checkpoint(
                "reshard",
                generation=2,
                global_step=2,
                world_size=3,
                commit_label="rename-reshard-commit",
                logical_state_sha256=candidate_root,
            ),
            _checkpoint(
                "final",
                generation=3,
                global_step=3,
                world_size=3,
                commit_label="rename-final-commit",
                logical_state_sha256=continued_root,
            ),
            _checkpoint(
                "reference",
                generation=2,
                global_step=3,
                world_size=4,
                commit_label="reference-commit",
                logical_state_sha256=continued_root,
            ),
        )
        states = (
            visuals.StateEvidence("selected_w4", 4, candidate_root),
            visuals.StateEvidence("resharded_w3", 3, candidate_root),
            visuals.StateEvidence("recovered_w4", 4, continued_root),
            visuals.StateEvidence("final_w3", 3, continued_root),
        )
        final_batches = 3

    return visuals.RunEvidence(
        run_id=run_id,
        barrier=barrier,
        cli_capture_sha256=_digest(f"{run_id}-capture"),
        audit_body_sha256=_digest(f"{run_id}-audit-body"),
        transcript_sha256=_digest(f"{run_id}-transcript"),
        transcript_events=transcript_events,
        acknowledged_events=transcript_events - 1,
        target_index=transcript_events - 1,
        target_ack=False,
        publisher_signal=9,
        publisher_returncode=-9,
        publisher_reaped=True,
        recovery_returncode=0,
        recovery_reaped=True,
        worker_groups=tuple(
            visuals.WorkerGroupEvidence(group=name, workers=count)
            for name, count in visuals.WORKER_GROUPS
        ),
        candidate_installed=candidate_installed,
        recovery_source=recovery_source,
        replayed_steps=replayed_steps,
        checkpoints=checkpoints,
        baseline_trace_sha256=_digest(f"{run_id}-trace"),
        recovered_trace_sha256=_digest(f"{run_id}-trace"),
        continued_trace_sha256=_digest(f"{run_id}-trace"),
        committed_batches=final_batches,
        replayed_batches=replayed_steps,
        states=states,
        sample_count=10_000,
        exact_logits_match=True,
        probe_sha256=_digest("probe"),
        reference_logits_sha256=_digest(f"{run_id}-logits"),
        recovered_logits_sha256=_digest(f"{run_id}-logits"),
        artifacts=tuple(
            visuals.ArtifactEvidence(
                name=name,
                bytes_count=1_000 + index,
                sha256=_digest(f"{run_id}-{name}"),
            )
            for index, name in enumerate(visuals.ARTIFACT_NAMES)
        ),
    )


def _evidence() -> visuals.VisualEvidence:
    files = (
        visuals.FileDigest(path="pyproject.toml", sha256=_digest("pyproject")),
        visuals.FileDigest(path="src/shardlift/cli.py", sha256=_digest("cli")),
    )
    runtime = visuals.RuntimeEvidence(
        recorded_git_revision="1" * 40,
        recorded_git_dirty=False,
        python_version="3.14.4",
        torch_version="2.13.0+cpu",
        tree_sha256=visuals._runtime_tree_sha256(files),
        files=files,
    )
    return visuals.VisualEvidence(runtime=runtime, runs=(_run("file-fsync"), _run("rename")))


def _replace_checkpoint(
    run: visuals.RunEvidence,
    stage: str,
    replacement: visuals.CheckpointEvidence,
) -> visuals.RunEvidence:
    return replace(
        run,
        checkpoints=tuple(
            replacement if checkpoint.stage == stage else checkpoint
            for checkpoint in run.checkpoints
        ),
    )


def _replace_state(
    run: visuals.RunEvidence,
    stage: str,
    replacement: visuals.StateEvidence,
) -> visuals.RunEvidence:
    return replace(
        run,
        states=tuple(replacement if state.stage == stage else state for state in run.states),
    )


def _replace_run(
    evidence: visuals.VisualEvidence,
    index: int,
    replacement: visuals.RunEvidence,
) -> visuals.VisualEvidence:
    runs = list(evidence.runs)
    runs[index] = replacement
    return replace(evidence, runs=tuple(runs))


def _summary(
    run: visuals.RunEvidence,
    runtime: visuals.RuntimeEvidence,
) -> dict[str, visuals.JSONValue]:
    artifacts = {item.name: item.sha256 for item in run.artifacts}
    final = next(item for item in run.checkpoints if item.stage == "final")
    return {
        "evidence": {
            "audit_body_sha256": run.audit_body_sha256,
            "recovered_evaluation_sha256": artifacts["recovered-evaluation.json"],
            "recovery_evidence_sha256": artifacts["recovery-evidence.json"],
            "reference_evaluation_sha256": artifacts["reference-evaluation.json"],
        },
        "recorded_evaluation": {
            "accuracy_binary64": "0x1.0000000000000p-2",
            "exact_logits_match": run.exact_logits_match,
            "loss_binary64": "0x1.0000000000000p+1",
            "macro_f1_binary64": "0x1.0000000000000p-2",
            "probe_logits_sha256": run.reference_logits_sha256,
            "sample_count": run.sample_count,
        },
        "recorded_fault": {
            "barrier": run.barrier,
            "candidate_installed": run.candidate_installed,
            "recovery_source": run.recovery_source,
            "replayed_steps": run.replayed_steps,
        },
        "recorded_final_checkpoint": {
            "commit_sha256": final.commit_sha256,
            "generation": final.generation,
            "global_step": final.global_step,
            "logical_state_sha256": final.logical_state_sha256,
            "world_size": final.world_size,
        },
        "recorded_source": {
            "git_dirty": False,
            "git_revision": runtime.recorded_git_revision,
        },
        "schema": visuals.SUMMARY_SCHEMA,
        "status": "ok",
        "verification": {
            "authenticity": "not-established",
            "canonical_bytes": True,
            "cross_record_bindings": True,
            "freshness": "not-established",
            "local_file_identity_stable": True,
            "ml_provenance": "not-recomputed",
            "rollback_resistance": "not-established",
            "scope": "structural",
        },
    }


def test_full_checkpoint_and_state_topology_is_required() -> None:
    evidence = _evidence()
    visuals.validate_evidence(evidence)

    for run_index, run in enumerate(evidence.runs):
        for checkpoint in run.checkpoints:
            changed_generation = 0 if checkpoint.generation != 0 else 1
            invalid_run = _replace_checkpoint(
                run,
                checkpoint.stage,
                replace(checkpoint, generation=changed_generation),
            )
            with pytest.raises(visuals.VisualEvidenceError, match="checkpoint topology"):
                visuals.validate_evidence(_replace_run(evidence, run_index, invalid_run))

        for state in run.states:
            invalid_run = _replace_state(
                run,
                state.stage,
                replace(state, world_size=3 if state.world_size == 4 else 4),
            )
            with pytest.raises(visuals.VisualEvidenceError, match="state topology"):
                visuals.validate_evidence(_replace_run(evidence, run_index, invalid_run))


def test_selected_checkpoint_must_be_an_exact_alias() -> None:
    evidence = _evidence()
    for run_index, run in enumerate(evidence.runs):
        selected = next(item for item in run.checkpoints if item.stage == "selected")
        invalid_run = _replace_checkpoint(
            run,
            "selected",
            replace(selected, commit_sha256=_digest(f"{run.run_id}-not-an-alias")),
        )
        with pytest.raises(visuals.VisualEvidenceError, match=r"exact .* alias"):
            visuals.validate_evidence(_replace_run(evidence, run_index, invalid_run))


def test_checkpoint_roots_are_bound_to_projected_states() -> None:
    evidence = _evidence()
    for run_index, run in enumerate(evidence.runs):
        for stage in visuals.STATE_STAGES:
            state = next(item for item in run.states if item.stage == stage)
            invalid_run = _replace_state(
                run,
                stage,
                replace(state, logical_state_sha256=_digest(f"{run.run_id}-{stage}-unbound")),
            )
            with pytest.raises(visuals.VisualEvidenceError, match="not bound"):
                visuals.validate_evidence(_replace_run(evidence, run_index, invalid_run))


def test_candidate_root_is_bound_to_the_matching_recorded_state() -> None:
    evidence = _evidence()
    file_fsync = evidence.runs[0]
    candidate = next(item for item in file_fsync.checkpoints if item.stage == "candidate")
    invalid_file_fsync = _replace_checkpoint(
        file_fsync,
        "candidate",
        replace(candidate, logical_state_sha256=_digest("unbound-file-candidate")),
    )

    with pytest.raises(visuals.VisualEvidenceError, match="candidate checkpoint is not bound"):
        visuals.validate_evidence(_replace_run(evidence, 0, invalid_file_fsync))


def test_two_runs_share_exact_initial_checkpoint_identities() -> None:
    evidence = _evidence()
    rename = evidence.runs[1]
    genesis = next(item for item in rename.checkpoints if item.stage == "genesis")
    invalid_rename = _replace_checkpoint(
        rename,
        "genesis",
        replace(genesis, commit_sha256=_digest("different-genesis-commit")),
    )

    with pytest.raises(visuals.VisualEvidenceError, match="two-barrier genesis"):
        visuals.validate_evidence(_replace_run(evidence, 1, invalid_rename))


def test_summary_schema_status_and_hashes_are_bound_to_snapshot() -> None:
    evidence = _evidence()
    run = evidence.runs[0]
    summary = _summary(run, evidence.runtime)
    visuals._validate_summary(summary, run, evidence.runtime)

    for field, changed in (("schema", "unsupported"), ("status", "not-ok")):
        invalid = {**summary, field: changed}
        with pytest.raises(visuals.VisualEvidenceError, match="schema or status"):
            visuals._validate_summary(invalid, run, evidence.runtime)

    invalid_shape: dict[str, visuals.JSONValue] = {**summary, "unexpected": True}
    with pytest.raises(visuals.VisualEvidenceError, match="exact closed schema"):
        visuals._validate_summary(invalid_shape, run, evidence.runtime)

    evidence_hashes = visuals._closed(
        summary["evidence"],
        label="test summary hashes",
        fields=frozenset(
            (
                "audit_body_sha256",
                "recovered_evaluation_sha256",
                "recovery_evidence_sha256",
                "reference_evaluation_sha256",
            )
        ),
    )
    for field in evidence_hashes:
        invalid_hashes = {**evidence_hashes, field: _digest(f"changed-{field}")}
        invalid = {**summary, "evidence": invalid_hashes}
        with pytest.raises(visuals.VisualEvidenceError, match="evidence hashes differ"):
            visuals._validate_summary(invalid, run, evidence.runtime)

    audit_artifact = next(item for item in run.artifacts if item.name == "audit.json")
    assert evidence_hashes["audit_body_sha256"] == run.audit_body_sha256
    assert evidence_hashes["audit_body_sha256"] != audit_artifact.sha256
