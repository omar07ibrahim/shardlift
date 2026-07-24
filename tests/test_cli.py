from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import shardlift.cli as cli
import shardlift.demo_artifacts as demo_artifacts
import shardlift.demo_orchestrator as demo_orchestrator
from shardlift.canonical import JSONValue, encode_canonical_json
from shardlift.cli import build_parser, main


def _verified_bundle_stub() -> SimpleNamespace:
    evaluation = SimpleNamespace(
        reference_evidence_sha256="b" * 64,
        recovered_evidence_sha256="c" * 64,
        reference_logits_sha256="0" * 64,
        sample_count=10_000,
        loss=1.25,
        accuracy=0.5,
        macro_f1=0.25,
        exact_logits_match=True,
    )
    final = SimpleNamespace(
        commit_sha256="e" * 64,
        generation=3,
        global_step=3,
        logical_state_sha256="f" * 64,
        world_size=3,
    )
    body = SimpleNamespace(
        checkpoints=SimpleNamespace(
            candidate_installed=True,
            recovery_source="stale",
            replayed_steps=0,
            final=final,
        ),
        environment=SimpleNamespace(git_dirty=False, git_revision="1" * 40),
        evaluation=evaluation,
        fault=SimpleNamespace(
            event=SimpleNamespace(
                barrier=SimpleNamespace(value="commit-after-rename"),
            )
        ),
        processes=SimpleNamespace(
            recovery=SimpleNamespace(evidence_sha256="d" * 64),
        ),
    )
    return SimpleNamespace(
        audit=SimpleNamespace(body_sha256="a" * 64, body=body),
        recovery_evidence=SimpleNamespace(
            barrier=SimpleNamespace(value="commit-after-rename"),
        ),
    )


def test_parser_has_stable_program_name() -> None:
    assert build_parser().prog == "shardlift"


def test_empty_cli_succeeds() -> None:
    assert main([]) == 0


def test_version_is_exposed(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as error:
        main(["--version"])

    assert error.value.code == 0
    assert capsys.readouterr().out == "shardlift 0.1.0.dev0\n"


def test_killer_demo_parser_exposes_only_the_two_frozen_barriers() -> None:
    arguments = build_parser().parse_args(
        [
            "killer-demo",
            "--run-directory",
            "/tmp/run",
            "--cache-directory",
            "/tmp/cache",
            "--barrier",
            "commit-after-rename",
        ]
    )

    assert arguments.command == "killer-demo"
    assert arguments.barrier == "commit-after-rename"
    assert arguments.timeout_seconds == 60.0
    assert arguments.repository is None
    assert arguments.expected_revision is None


def test_verify_bundle_parser_requires_one_normalized_absolute_directory() -> None:
    arguments = build_parser().parse_args(["verify-bundle", "--bundle-directory", "/tmp/evidence"])

    assert arguments.command == "verify-bundle"
    assert arguments.bundle_directory == "/tmp/evidence"
    with pytest.raises(SystemExit) as error:
        main(["verify-bundle", "--bundle-directory", "relative"])
    assert error.value.code == 2


def test_argument_converters_fail_closed_and_return_exact_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(argparse.ArgumentTypeError, match="non-empty"):
        cli._absolute_path_argument("")
    with pytest.raises(argparse.ArgumentTypeError, match="must be a number"):
        cli._timeout_argument("not-a-number")
    with pytest.raises(argparse.ArgumentTypeError, match="40 lowercase"):
        cli._revision_argument("A" * 40)
    assert cli._timeout_argument("0.5") == 0.5
    assert cli._revision_argument("a" * 40) == "a" * 40

    def reject_encoding(_value: object) -> bytes:
        raise UnicodeEncodeError("utf-8", "x", 0, 1, "synthetic")

    monkeypatch.setattr(os, "fsencode", reject_encoding)
    with pytest.raises(argparse.ArgumentTypeError, match="filesystem-encodable"):
        cli._absolute_path_argument("/tmp/run")


@pytest.mark.parametrize(
    "arguments",
    [
        (
            "killer-demo",
            "--run-directory",
            "relative",
            "--cache-directory",
            "/tmp/cache",
            "--barrier",
            "commit-after-rename",
        ),
        (
            "killer-demo",
            "--run-directory",
            "/tmp/run",
            "--cache-directory",
            "/tmp/cache",
            "--barrier",
            "commit-after-rename",
            "--timeout-seconds",
            "nan",
        ),
    ],
)
def test_invalid_demo_usage_exits_two(arguments: tuple[str, ...]) -> None:
    with pytest.raises(SystemExit) as error:
        main(arguments)

    assert error.value.code == 2


def test_killer_demo_dispatch_preserves_the_exact_invocation_vector(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observed: list[tuple[str, ...]] = []

    def run(_arguments: object, argv: tuple[str, ...]) -> int:
        observed.append(argv)
        return 0

    monkeypatch.setattr(cli, "_run_killer_demo", run)
    argv = (
        "killer-demo",
        "--run-directory",
        "/tmp/run",
        "--cache-directory",
        "/tmp/cache",
        "--barrier",
        "commit-after-file-fsync",
    )

    assert main(argv) == 0
    assert observed == [argv]


def test_killer_demo_internal_dispatch_emits_one_canonical_success_record(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    observed: list[tuple[Path, tuple[str, ...]]] = []
    final = SimpleNamespace(commit_sha256="b" * 64, global_step=3)
    bundle = SimpleNamespace(
        audit=SimpleNamespace(
            body_sha256="a" * 64,
            body=SimpleNamespace(
                checkpoints=SimpleNamespace(final=final),
            ),
        ),
    )

    def run(config: Any, *, invocation_argv: tuple[str, ...]) -> Any:
        observed.append((config.run_directory, invocation_argv))
        return bundle

    monkeypatch.setattr(demo_orchestrator, "run_killer_demo", run)
    argv = (
        "killer-demo",
        "--run-directory",
        "/tmp/run",
        "--cache-directory",
        "/tmp/cache",
        "--barrier",
        "commit-after-rename",
    )
    arguments = build_parser().parse_args(argv)

    assert cli._run_killer_demo(arguments, argv) == 0
    assert observed == [(Path("/tmp/run"), ("shardlift", *argv))]
    assert json.loads(capsys.readouterr().out) == {
        "audit_body_sha256": "a" * 64,
        "audit_path": "/tmp/run/audit.json",
        "barrier": "commit-after-rename",
        "final_commit_sha256": "b" * 64,
        "final_global_step": 3,
        "run_directory": "/tmp/run",
        "status": "ok",
    }


def test_verify_bundle_emits_one_path_free_canonical_structural_summary(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    bundle = _verified_bundle_stub()
    observed: list[Path] = []

    def verify(directory: Path) -> SimpleNamespace:
        observed.append(directory)
        return bundle

    monkeypatch.setattr(demo_artifacts, "verify_bundle", verify)
    arguments = build_parser().parse_args(
        ["verify-bundle", "--bundle-directory", "/tmp/private-evidence"]
    )

    assert cli._run_verify_bundle(arguments) == 0

    expected: dict[str, JSONValue] = {
        "evidence": {
            "audit_body_sha256": "a" * 64,
            "recovered_evaluation_sha256": "c" * 64,
            "recovery_evidence_sha256": "d" * 64,
            "reference_evaluation_sha256": "b" * 64,
        },
        "recorded_fault": {
            "barrier": "commit-after-rename",
            "candidate_installed": True,
            "recovery_source": "stale",
            "replayed_steps": 0,
        },
        "recorded_final_checkpoint": {
            "commit_sha256": "e" * 64,
            "generation": 3,
            "global_step": 3,
            "logical_state_sha256": "f" * 64,
            "world_size": 3,
        },
        "recorded_evaluation": {
            "accuracy_binary64": (0.5).hex(),
            "exact_logits_match": True,
            "loss_binary64": (1.25).hex(),
            "macro_f1_binary64": (0.25).hex(),
            "probe_logits_sha256": "0" * 64,
            "sample_count": 10_000,
        },
        "recorded_source": {
            "git_dirty": False,
            "git_revision": "1" * 40,
        },
        "schema": "shardlift.verify-bundle.summary.v1",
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
    captured = capsys.readouterr()
    assert observed == [Path("/tmp/private-evidence")]
    assert captured.out == encode_canonical_json(expected).decode("utf-8") + "\n"
    assert captured.err == ""
    assert "/tmp/private-evidence" not in captured.out


def test_verify_bundle_internal_dispatch_rejects_incomplete_namespace() -> None:
    with pytest.raises(RuntimeError, match="arguments are incomplete"):
        cli._run_verify_bundle(argparse.Namespace())


def test_killer_demo_dispatch_binds_an_explicit_source_checkout(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    repository = tmp_path / "repository"
    repository.mkdir()
    observed: list[tuple[Path, str, tuple[str, ...]]] = []
    bundle = SimpleNamespace(
        audit=SimpleNamespace(
            body_sha256="a" * 64,
            body=SimpleNamespace(
                checkpoints=SimpleNamespace(
                    final=SimpleNamespace(commit_sha256="b" * 64, global_step=2)
                )
            ),
        )
    )

    def run(config: Any, *, invocation_argv: tuple[str, ...]) -> Any:
        assert config.source_checkout is not None
        observed.append(
            (
                config.source_checkout.repository,
                config.source_checkout.expected_revision,
                invocation_argv,
            )
        )
        return bundle

    monkeypatch.setattr(demo_orchestrator, "run_killer_demo", run)
    argv = (
        "killer-demo",
        "--run-directory",
        os.fspath(tmp_path / "run"),
        "--cache-directory",
        os.fspath(tmp_path / "cache"),
        "--barrier",
        "commit-after-file-fsync",
        "--repository",
        os.fspath(repository),
        "--expected-revision",
        "c" * 40,
    )

    arguments = build_parser().parse_args(argv)
    assert cli._run_killer_demo(arguments, argv) == 0
    assert observed == [(repository, "c" * 40, ("shardlift", *argv))]


@pytest.mark.parametrize("missing", ("repository", "expected_revision"))
def test_killer_demo_dispatch_rejects_an_incomplete_source_pair(
    tmp_path: Path,
    missing: str,
) -> None:
    repository = tmp_path / "repository"
    repository.mkdir()
    values: dict[str, object] = {
        "run_directory": os.fspath(tmp_path / "run"),
        "cache_directory": os.fspath(tmp_path / "cache"),
        "barrier": "commit-after-rename",
        "timeout_seconds": 60.0,
        "repository": os.fspath(repository),
        "expected_revision": "d" * 40,
    }
    values[missing] = None

    with pytest.raises(RuntimeError, match="must be provided together"):
        cli._run_killer_demo(argparse.Namespace(**values), ())


def test_killer_demo_internal_dispatch_rejects_incomplete_namespace() -> None:
    with pytest.raises(RuntimeError, match="arguments are incomplete"):
        cli._run_killer_demo(argparse.Namespace(), ())


def test_keyboard_interrupt_has_a_distinct_exit_status(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def interrupt(_arguments: object, _argv: tuple[str, ...]) -> int:
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "_run_killer_demo", interrupt)
    result = main(
        (
            "killer-demo",
            "--run-directory",
            "/tmp/run",
            "--cache-directory",
            "/tmp/cache",
            "--barrier",
            "commit-after-rename",
        )
    )

    captured = capsys.readouterr()
    assert result == 130
    assert captured.out == ""
    assert captured.err == ("shardlift: killer-demo interrupted; partial run directory retained\n")


def test_runtime_failure_is_bounded_sanitized_and_keeps_stdout_empty(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def fail(_arguments: object, _argv: tuple[str, ...]) -> int:
        raise ValueError("broken\nchild\t" + "x" * 2_000)

    monkeypatch.setattr(cli, "_run_killer_demo", fail)

    result = main(
        (
            "killer-demo",
            "--run-directory",
            "/tmp/run",
            "--cache-directory",
            "/tmp/cache",
            "--barrier",
            "commit-after-rename",
        )
    )

    captured = capsys.readouterr()
    assert result == 1
    assert captured.out == ""
    assert captured.err.startswith("shardlift: killer-demo failed: broken child ")
    assert "\t" not in captured.err
    assert len(captured.err.encode()) < 600


def test_verify_bundle_keyboard_interrupt_has_a_distinct_exit_status(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def interrupt(_arguments: object) -> int:
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "_run_verify_bundle", interrupt)

    result = main(("verify-bundle", "--bundle-directory", "/tmp/evidence"))

    captured = capsys.readouterr()
    assert result == 130
    assert captured.out == ""
    assert captured.err == "shardlift: verify-bundle interrupted\n"


def test_verify_bundle_failure_is_bounded_sanitized_and_keeps_stdout_empty(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def fail(_arguments: object) -> int:
        raise ValueError("broken\nbundle\t" + "x" * 2_000)

    monkeypatch.setattr(cli, "_run_verify_bundle", fail)

    result = main(("verify-bundle", "--bundle-directory", "/tmp/evidence"))

    captured = capsys.readouterr()
    assert result == 1
    assert captured.out == ""
    assert captured.err.startswith("shardlift: verify-bundle failed: broken bundle ")
    assert "\t" not in captured.err
    assert len(captured.err.encode()) < 600


def test_version_path_is_torch_free_in_an_isolated_interpreter() -> None:
    script = """
import sys
from shardlift.cli import main
try:
    main(["--version"])
except SystemExit as error:
    assert error.code == 0
print("torch" in sys.modules)
"""

    completed = subprocess.run(
        (sys.executable, "-I", "-B", "-c", script),
        check=True,
        capture_output=True,
        text=True,
    )

    assert completed.stdout == "shardlift 0.1.0.dev0\nFalse\n"
    assert completed.stderr == ""


def test_verify_bundle_help_is_torch_free_in_an_isolated_interpreter() -> None:
    script = """
import sys
from shardlift.cli import main
try:
    main(["verify-bundle", "--help"])
except SystemExit as error:
    assert error.code == 0
print("torch" in sys.modules)
"""

    completed = subprocess.run(
        (sys.executable, "-I", "-B", "-c", script),
        check=True,
        capture_output=True,
        text=True,
    )

    assert completed.stdout.endswith("False\n")
    assert "Verify canonical bytes" in completed.stdout
    assert completed.stderr == ""
