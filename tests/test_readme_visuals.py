from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from xml.etree import ElementTree

import pytest

from tools import render_readme_visuals as visuals


def _digest(character: str) -> str:
    assert len(character) == 1 and character in "0123456789abcdef"
    return character * 64


def _checkpoint(
    stage: str,
    *,
    generation: int,
    global_step: int,
    world_size: int,
    commit: str,
    logical_state: str,
) -> visuals.CheckpointEvidence:
    return visuals.CheckpointEvidence(
        stage=stage,
        generation=generation,
        global_step=global_step,
        world_size=world_size,
        commit_sha256=commit,
        logical_state_sha256=logical_state,
    )


def _file_fsync_run() -> visuals.RunEvidence:
    genesis = _digest("1")
    candidate = _digest("2")
    return visuals.RunEvidence(
        run_id="file-fsync",
        barrier="commit-after-file-fsync",
        cli_capture_sha256=_digest("0"),
        audit_body_sha256=_digest("a"),
        transcript_sha256=_digest("b"),
        transcript_events=342,
        acknowledged_events=341,
        target_index=341,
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
        candidate_installed=False,
        recovery_source="current",
        replayed_steps=1,
        checkpoints=(
            _checkpoint(
                "genesis",
                generation=0,
                global_step=1,
                world_size=4,
                commit=_digest("1"),
                logical_state=genesis,
            ),
            _checkpoint(
                "candidate",
                generation=1,
                global_step=2,
                world_size=4,
                commit=_digest("2"),
                logical_state=candidate,
            ),
            _checkpoint(
                "selected",
                generation=0,
                global_step=1,
                world_size=4,
                commit=_digest("1"),
                logical_state=genesis,
            ),
            _checkpoint(
                "reshard",
                generation=1,
                global_step=1,
                world_size=3,
                commit=_digest("3"),
                logical_state=genesis,
            ),
            _checkpoint(
                "final",
                generation=2,
                global_step=2,
                world_size=3,
                commit=_digest("4"),
                logical_state=candidate,
            ),
            _checkpoint(
                "reference",
                generation=1,
                global_step=2,
                world_size=4,
                commit=_digest("2"),
                logical_state=candidate,
            ),
        ),
        baseline_trace_sha256=_digest("5"),
        recovered_trace_sha256=_digest("5"),
        continued_trace_sha256=_digest("5"),
        committed_batches=2,
        replayed_batches=1,
        states=(
            visuals.StateEvidence(
                stage="selected_w4",
                world_size=4,
                logical_state_sha256=genesis,
            ),
            visuals.StateEvidence(
                stage="resharded_w3",
                world_size=3,
                logical_state_sha256=genesis,
            ),
            visuals.StateEvidence(
                stage="recovered_w4",
                world_size=4,
                logical_state_sha256=candidate,
            ),
            visuals.StateEvidence(
                stage="final_w3",
                world_size=3,
                logical_state_sha256=candidate,
            ),
        ),
        sample_count=10_000,
        exact_logits_match=True,
        probe_sha256=_digest("6"),
        reference_logits_sha256=_digest("7"),
        recovered_logits_sha256=_digest("7"),
        artifacts=tuple(
            visuals.ArtifactEvidence(
                name=name,
                bytes_count=1_024 + index,
                sha256=_digest(character),
            )
            for index, (name, character) in enumerate(
                zip(visuals.ARTIFACT_NAMES, ("8", "9", "a", "b"), strict=True)
            )
        ),
    )


def _rename_run() -> visuals.RunEvidence:
    genesis = _digest("1")
    candidate = _digest("2")
    continued = _digest("3")
    return visuals.RunEvidence(
        run_id="rename",
        barrier="commit-after-rename",
        cli_capture_sha256=_digest("0"),
        audit_body_sha256=_digest("c"),
        transcript_sha256=_digest("d"),
        transcript_events=343,
        acknowledged_events=342,
        target_index=342,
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
        candidate_installed=True,
        recovery_source="stale",
        replayed_steps=0,
        checkpoints=(
            _checkpoint(
                "genesis",
                generation=0,
                global_step=1,
                world_size=4,
                commit=_digest("1"),
                logical_state=genesis,
            ),
            _checkpoint(
                "candidate",
                generation=1,
                global_step=2,
                world_size=4,
                commit=_digest("2"),
                logical_state=candidate,
            ),
            _checkpoint(
                "selected",
                generation=1,
                global_step=2,
                world_size=4,
                commit=_digest("2"),
                logical_state=candidate,
            ),
            _checkpoint(
                "reshard",
                generation=2,
                global_step=2,
                world_size=3,
                commit=_digest("5"),
                logical_state=candidate,
            ),
            _checkpoint(
                "final",
                generation=3,
                global_step=3,
                world_size=3,
                commit=_digest("6"),
                logical_state=continued,
            ),
            _checkpoint(
                "reference",
                generation=2,
                global_step=3,
                world_size=4,
                commit=_digest("7"),
                logical_state=continued,
            ),
        ),
        baseline_trace_sha256=_digest("e"),
        recovered_trace_sha256=_digest("e"),
        continued_trace_sha256=_digest("e"),
        committed_batches=3,
        replayed_batches=0,
        states=(
            visuals.StateEvidence(
                stage="selected_w4",
                world_size=4,
                logical_state_sha256=candidate,
            ),
            visuals.StateEvidence(
                stage="resharded_w3",
                world_size=3,
                logical_state_sha256=candidate,
            ),
            visuals.StateEvidence(
                stage="recovered_w4",
                world_size=4,
                logical_state_sha256=continued,
            ),
            visuals.StateEvidence(
                stage="final_w3",
                world_size=3,
                logical_state_sha256=continued,
            ),
        ),
        sample_count=10_000,
        exact_logits_match=True,
        probe_sha256=_digest("f"),
        reference_logits_sha256=_digest("4"),
        recovered_logits_sha256=_digest("4"),
        artifacts=tuple(
            visuals.ArtifactEvidence(
                name=name,
                bytes_count=2_048 + index,
                sha256=_digest(character),
            )
            for index, (name, character) in enumerate(
                zip(visuals.ARTIFACT_NAMES, ("c", "d", "e", "f"), strict=True)
            )
        ),
    )


def _summary(
    run: visuals.RunEvidence,
    runtime: visuals.RuntimeEvidence,
) -> dict[str, visuals.JSONValue]:
    final = next(item for item in run.checkpoints if item.stage == "final")
    artifacts = {item.name: item.sha256 for item in run.artifacts}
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


def _evidence(
    *,
    runtime_files: tuple[visuals.FileDigest, ...] | None = None,
) -> tuple[visuals.VisualEvidence, dict[str, bytes]]:
    files = runtime_files or (
        visuals.FileDigest(path="pyproject.toml", sha256=_digest("a")),
        visuals.FileDigest(path="src/shardlift/cli.py", sha256=_digest("b")),
    )
    runtime = visuals.RuntimeEvidence(
        recorded_git_revision="1" * 40,
        recorded_git_dirty=False,
        python_version="3.14.4",
        torch_version="2.13.0+cpu",
        tree_sha256=visuals._runtime_tree_sha256(files),
        files=files,
    )
    base_runs = (_file_fsync_run(), _rename_run())
    captures: dict[str, bytes] = {}
    runs: list[visuals.RunEvidence] = []
    for run in base_runs:
        capture = visuals._canonical_bytes(_summary(run, runtime)) + b"\n"
        captures[run.run_id] = capture
        runs.append(replace(run, cli_capture_sha256=visuals._sha256(capture)))
    result = visuals.VisualEvidence(runtime=runtime, runs=tuple(runs))
    visuals.validate_evidence(result)
    return result, captures


def test_ten_svg_outputs_are_deterministic_and_complete() -> None:
    evidence, _captures = _evidence()

    first = visuals.render_outputs(evidence)
    second = visuals.render_outputs(evidence)

    assert first == second
    assert tuple(name for name in visuals.SVG_FILENAMES if name in first) == (visuals.SVG_FILENAMES)
    assert len(tuple(name for name in first if name.endswith(".svg"))) == 10
    assert set(first) == set((*visuals.SVG_FILENAMES, *visuals.TEXT_FILENAMES))
    assert all(body.endswith(b"\n") for body in first.values())
    assert b"/home/" not in b"".join(first.values())


def test_rendered_svgs_are_passive_accessible_and_use_legible_text() -> None:
    evidence, _captures = _evidence()

    for name, body in visuals.render_outputs(evidence).items():
        if not name.endswith(".svg"):
            continue
        visuals.validate_svg(body, label=name)
        root = ElementTree.fromstring(body)
        assert root.tag.rsplit("}", 1)[-1] == "svg"
        assert root.attrib["role"] == "img"
        assert root.attrib["aria-labelledby"] == "title desc"
        tags = tuple(element.tag.rsplit("}", 1)[-1] for element in root.iter())
        assert tags.count("title") == 1
        assert tags.count("desc") == 1
        assert set(tags) <= visuals.ALLOWED_SVG_TAGS
        for element in root.iter():
            tag = element.tag.rsplit("}", 1)[-1]
            if tag == "text":
                assert float(element.attrib["font-size"]) >= visuals.MIN_FONT_SIZE
            for raw_name, raw_value in element.attrib.items():
                attribute = raw_name.rsplit("}", 1)[-1].lower()
                assert not attribute.startswith("on")
                assert attribute not in {"href", "style"}
                assert "javascript:" not in raw_value.lower()
                assert "url(" not in raw_value.lower()


def test_visual_labels_preserve_protocol_and_claim_boundaries() -> None:
    evidence, _captures = _evidence()
    outputs = visuals.render_outputs(evidence)

    setup = outputs["setup-workflow.svg"]
    assert b"Retained runs" in setup
    assert b"wheel" not in setup.lower()
    assert b"Mixed view" in setup

    terminal = outputs["terminal-evidence.svg"]
    assert b"--bundle-directory" in terminal

    topology = outputs["process-topology.svg"]
    assert b"Sequential coordinator children" in topology
    assert b"not concurrent" in topology
    assert b"Mixed view" in topology

    lineage = outputs["checkpoint-lineage.svg"]
    assert b"candidate uninstalled" in lineage
    assert b"selected aliases genesis" in lineage
    assert b"candidate installed" in lineage
    assert b"selected aliases candidate" in lineage

    state = outputs["state-equivalence.svg"]
    assert b"recovered W4" in state
    assert b"final W3" in state
    assert b"reference = recovered" in state

    protocol = outputs["commit-protocol.svg"]
    assert b"KILL A" in protocol
    assert b"KILL B" in protocol
    assert b"hint cannot promote" in protocol
    assert b"not a power-cut claim" in protocol

    mixed_views = {
        "setup-workflow.svg",
        "process-topology.svg",
        "evidence-bundle.svg",
    }
    for name, body in outputs.items():
        if not name.endswith(".svg") or name == "commit-protocol.svg":
            continue
        evidence_prefix = (
            "Mixed view" if name in mixed_views else "Captured local structural evidence"
        )
        root = ElementTree.fromstring(body)
        footer_rows = {
            element.text: element.attrib["y"]
            for element in root.iter()
            if element.tag.rsplit("}", 1)[-1] == "text"
            and element.text is not None
            and (
                element.text.startswith(evidence_prefix)
                or element.text.startswith("Not established:")
            )
        }
        assert len(footer_rows) == 2
        assert len(set(footer_rows.values())) == 2


def test_snapshot_round_trip_preserves_exact_two_run_invariants() -> None:
    evidence, _captures = _evidence()
    encoded = visuals._canonical_bytes(evidence.to_record()) + b"\n"

    decoded = visuals._decode_canonical(encoded, label="synthetic snapshot")
    restored = visuals.VisualEvidence.from_record(decoded)

    assert restored == evidence
    assert visuals._canonical_bytes(restored.to_record()) + b"\n" == encoded
    assert tuple(run.run_id for run in restored.runs) == ("file-fsync", "rename")
    assert restored.runs[0].replayed_steps == 1
    assert restored.runs[1].replayed_steps == 0


def test_snapshot_validation_rejects_semantic_drift() -> None:
    evidence, _captures = _evidence()
    file_fsync, rename = evidence.runs

    invalid_values = (
        replace(evidence, runs=(rename, file_fsync)),
        replace(
            evidence,
            runs=(
                replace(file_fsync, recovered_trace_sha256=_digest("f")),
                rename,
            ),
        ),
        replace(
            evidence,
            runs=(file_fsync, replace(rename, exact_logits_match=False)),
        ),
        replace(
            evidence,
            runtime=replace(evidence.runtime, recorded_git_dirty=True),
        ),
    )

    for invalid in invalid_values:
        with pytest.raises(visuals.VisualEvidenceError):
            visuals.validate_evidence(invalid)


@pytest.mark.parametrize(
    "unsafe",
    (
        "/home/omar/private",
        "owner@example.com",
        "AKIAABCDEFGHIJKLMNOP",
        "github_pat_abcdefghijklmnopqrstuvwxyz",
        "authorization: bearer very-secret-token",
        "secret=do-not-commit",
    ),
)
def test_sanitizer_rejects_private_paths_and_credentials(unsafe: str) -> None:
    with pytest.raises(visuals.VisualEvidenceError):
        visuals._safe_text("synthetic unsafe value", unsafe)


def test_snapshot_path_and_filesystem_readers_reject_unsafe_paths(
    tmp_path: Path,
) -> None:
    with pytest.raises(visuals.VisualEvidenceError):
        visuals.FileDigest.from_record({"path": "../outside.py", "sha256": _digest("a")})
    with pytest.raises(visuals.VisualEvidenceError):
        visuals.FileDigest.from_record({"path": "/home/omar/outside.py", "sha256": _digest("a")})

    target = tmp_path / "target.txt"
    target.write_bytes(b"bounded")
    link = tmp_path / "linked.txt"
    link.symlink_to(target)
    with pytest.raises(visuals.VisualEvidenceError, match="non-symlink"):
        visuals._regular_bytes(link, label="linked input", maximum_bytes=64)


def test_svg_and_generated_output_validation_rejects_active_or_unsafe_content() -> None:
    active = (
        b'<svg xmlns="http://www.w3.org/2000/svg">'
        b"<title>title</title><desc>description</desc><script/></svg>\n"
    )
    with pytest.raises(visuals.VisualEvidenceError, match="unsupported element"):
        visuals.validate_svg(active, label="active")

    small_text = (
        b'<svg xmlns="http://www.w3.org/2000/svg">'
        b"<title>title</title><desc>description</desc>"
        b'<text font-size="15">too small</text></svg>\n'
    )
    with pytest.raises(
        visuals.VisualEvidenceError,
        match=f"smaller than {visuals.MIN_FONT_SIZE}px",
    ):
        visuals.validate_svg(small_text, label="small")

    with pytest.raises(visuals.VisualEvidenceError, match="AWS access key"):
        visuals.validate_generated_outputs({"unsafe.txt": b"AKIAABCDEFGHIJKLMNOP\n"})


def _configure_temporary_repository(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[Path, visuals.VisualEvidence, dict[str, bytes]]:
    root = tmp_path / "repository"
    package = root / "src" / "shardlift"
    rfc = root / "docs" / "rfcs" / "0001-v0.1-contract.md"
    package.mkdir(parents=True)
    rfc.parent.mkdir(parents=True)
    (root / "pyproject.toml").write_text("[project]\nname='shardlift-test'\n", encoding="utf-8")
    (package / "__init__.py").write_text('__version__ = "test"\n', encoding="utf-8")
    (package / "cli.py").write_text("def main() -> int:\n    return 0\n", encoding="utf-8")
    (package / "py.typed").write_bytes(b"")
    rfc.write_text("# Synthetic renderer contract\n", encoding="utf-8")

    monkeypatch.setattr(visuals, "REPOSITORY_ROOT", root)
    monkeypatch.setattr(
        visuals,
        "EVIDENCE_DIRECTORY",
        root / "docs" / "visuals" / "evidence",
    )
    monkeypatch.setattr(
        visuals,
        "GENERATED_DIRECTORY",
        root / "docs" / "visuals" / "generated",
    )
    evidence, captures = _evidence(runtime_files=visuals._current_runtime_files())
    return root, evidence, captures


def test_committed_output_check_detects_stale_svg_manifest_and_runtime(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root, evidence, captures = _configure_temporary_repository(tmp_path, monkeypatch)
    visuals.write_capture(evidence, captures)

    visuals.check_committed_outputs()
    manifest_path = visuals.GENERATED_DIRECTORY / visuals.MANIFEST_FILENAME
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    output_records = manifest["outputs"]
    assert manifest["schema"] == visuals.MANIFEST_SCHEMA
    assert [record["path"] for record in output_records] == sorted(
        (*visuals.SVG_FILENAMES, *visuals.TEXT_FILENAMES)
    )

    svg_path = visuals.GENERATED_DIRECTORY / "checkpoint-lineage.svg"
    original_svg = svg_path.read_bytes()
    svg_path.write_bytes(original_svg.replace(b"Recorded", b"Tampered", 1))
    with pytest.raises(visuals.VisualEvidenceError, match="is stale"):
        visuals.check_committed_outputs()
    svg_path.write_bytes(original_svg)

    original_manifest = manifest_path.read_bytes()
    manifest_path.write_bytes(b"{}\n")
    with pytest.raises(visuals.VisualEvidenceError, match="is stale"):
        visuals.check_committed_outputs()
    manifest_path.write_bytes(original_manifest)

    (root / "src" / "shardlift" / "cli.py").write_text(
        "def main() -> int:\n    return 1\n",
        encoding="utf-8",
    )
    with pytest.raises(
        visuals.VisualEvidenceError,
        match="current runtime source differs",
    ):
        visuals.check_committed_outputs()
