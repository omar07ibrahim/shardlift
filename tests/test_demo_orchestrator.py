from __future__ import annotations

import os
import stat
import tempfile
from pathlib import Path

import pytest
from helpers.fashion_mnist_fixture import deterministic_fashion_mnist_workload

import shardlift.demo_orchestrator as orchestrator
from shardlift.checkpoint_authority import RollbackAnchors, VerifiedCheckpointHead
from shardlift.checkpoint_store import CheckpointStore
from shardlift.demo_artifacts import (
    AUDIT_FILENAME,
    RECOVERED_EVALUATION_FILENAME,
    RECOVERY_EVIDENCE_FILENAME,
    REFERENCE_EVALUATION_FILENAME,
    DemoArtifactBundle,
    verify_bundle,
)
from shardlift.killer_demo import DEMO_SCAN_LIMITS, DemoCrashBarrier, KillerDemoConfig
from shardlift.tensor_runtime import configure_deterministic_torch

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
