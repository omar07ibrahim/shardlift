from __future__ import annotations

import sys
from dataclasses import FrozenInstanceError, replace
from pathlib import Path

import pytest

from shardlift.checkpoint_faults import CheckpointBarrier
from shardlift.killer_demo import (
    DEMO_MODEL_SEED,
    DEMO_RECOVERY_WORLD_SIZE,
    DEMO_RUN_SEED,
    DEMO_SUBSET_COUNT,
    DEMO_WORLD_SIZE,
    DemoCrashBarrier,
    KillerDemoConfig,
    KillerDemoValidationError,
    ProductionWorkerCommand,
    SourceCheckout,
)


class _Session:
    def __init__(self, encoded: object = b'{"schema":"test"}') -> None:
        self.encoded = encoded

    def encode(self) -> bytes:
        if isinstance(self.encoded, Exception):
            raise self.encoded
        return self.encoded  # type: ignore[return-value]


def _config(tmp_path: Path, **changes: object) -> KillerDemoConfig:
    values: dict[str, object] = {
        "run_directory": tmp_path / "run",
        "cache_directory": tmp_path / "cache",
        "barrier": DemoCrashBarrier.COMMIT_AFTER_FILE_FSYNC,
    }
    values.update(changes)
    return KillerDemoConfig(**values)  # type: ignore[arg-type]


def test_public_config_freezes_the_official_topology_and_paths(tmp_path: Path) -> None:
    config = _config(tmp_path)

    assert DEMO_WORLD_SIZE == 4
    assert DEMO_RECOVERY_WORLD_SIZE == 3
    assert config.subset_count == DEMO_SUBSET_COUNT == 9_600
    assert config.run_seed == DEMO_RUN_SEED
    assert config.model_seed == DEMO_MODEL_SEED
    assert config.checkpoint_directory == tmp_path / "run/checkpoint"
    assert config.runtime_directory == tmp_path / "run/runtime"
    assert config.audit_path == tmp_path / "run/audit.json"
    with pytest.raises(FrozenInstanceError):
        config.run_seed = 1  # type: ignore[misc]


def test_public_barriers_map_only_to_the_two_documented_writer_events() -> None:
    assert (
        DemoCrashBarrier.COMMIT_AFTER_FILE_FSYNC.checkpoint_barrier
        is CheckpointBarrier.COMMIT_AFTER_FILE_FSYNC
    )
    assert (
        DemoCrashBarrier.COMMIT_AFTER_RENAME.checkpoint_barrier
        is CheckpointBarrier.COMMIT_AFTER_RENAME
    )
    assert tuple(DemoCrashBarrier) == (
        DemoCrashBarrier.COMMIT_AFTER_FILE_FSYNC,
        DemoCrashBarrier.COMMIT_AFTER_RENAME,
    )


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"run_directory": Path("relative")}, "run_directory"),
        ({"cache_directory": Path("relative")}, "cache_directory"),
        ({"barrier": "commit-after-rename"}, "barrier"),
        ({"subset_count": True}, "subset_count"),
        ({"subset_count": 95}, "subset_count"),
        ({"subset_count": 60_096}, "subset_count"),
        ({"run_seed": -1}, "run_seed"),
        ({"model_seed": 1 << 63}, "model_seed"),
        ({"timeout_seconds": float("nan")}, "timeout_seconds"),
        ({"timeout_seconds": 60.1}, "timeout_seconds"),
    ],
)
def test_public_config_rejects_noncanonical_or_out_of_contract_values(
    tmp_path: Path,
    changes: dict[str, object],
    match: str,
) -> None:
    with pytest.raises(KillerDemoValidationError, match=match):
        _config(tmp_path, **changes)


def test_public_config_keeps_run_and_cache_namespaces_separate(tmp_path: Path) -> None:
    shared = tmp_path / "shared"
    with pytest.raises(KillerDemoValidationError, match="must differ"):
        _config(tmp_path, run_directory=shared, cache_directory=shared)


def test_source_checkout_binds_one_physical_directory_and_full_revision(tmp_path: Path) -> None:
    repository = tmp_path / "repository"
    repository.mkdir()
    checkout = SourceCheckout(repository=repository, expected_revision="a" * 40)

    config = _config(tmp_path, source_checkout=checkout)

    assert checkout.repository == repository
    assert checkout.expected_revision == "a" * 40
    assert config.source_checkout is checkout


@pytest.mark.parametrize("revision", ("a" * 39, "A" * 40, "g" * 40, 1))
def test_source_checkout_rejects_noncanonical_revisions(
    tmp_path: Path,
    revision: object,
) -> None:
    repository = tmp_path / "repository"
    repository.mkdir()

    with pytest.raises(KillerDemoValidationError, match="expected_revision"):
        SourceCheckout(
            repository=repository,
            expected_revision=revision,  # type: ignore[arg-type]
        )


def test_source_checkout_rejects_missing_and_symlinked_directories(tmp_path: Path) -> None:
    physical = tmp_path / "physical"
    physical.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(physical, target_is_directory=True)

    for repository in (tmp_path / "missing", alias):
        with pytest.raises(KillerDemoValidationError, match="repository"):
            SourceCheckout(repository=repository, expected_revision="a" * 40)


def test_public_config_revalidates_the_exact_source_checkout_type(tmp_path: Path) -> None:
    repository = tmp_path / "repository"
    repository.mkdir()
    checkout = SourceCheckout(repository=repository, expected_revision="a" * 40)
    object.__setattr__(checkout, "expected_revision", "A" * 40)

    with pytest.raises(KillerDemoValidationError, match="expected_revision"):
        _config(tmp_path, source_checkout=checkout)
    with pytest.raises(KillerDemoValidationError, match="exact SourceCheckout"):
        _config(tmp_path, source_checkout=object())


def test_worker_command_is_one_closed_isolated_direct_exec_vector(tmp_path: Path) -> None:
    command = ProductionWorkerCommand(
        cache_directory=tmp_path / "cache",
        subset_count=192,
        run_seed=17,
    )

    argv = command(_Session(b"canonical-session"))

    assert argv == (
        sys.executable,
        "-I",
        "-B",
        "-m",
        "shardlift.worker_process",
        "--session-config-hex",
        b"canonical-session".hex(),
        "--cache-directory",
        str(tmp_path / "cache"),
        "--subset-count",
        "192",
        "--run-seed",
        "17",
    )
    assert len(argv) == 13


def test_worker_command_appends_one_exact_fault_control_descriptor(tmp_path: Path) -> None:
    command = ProductionWorkerCommand(
        cache_directory=tmp_path / "cache",
        subset_count=192,
        run_seed=17,
    )

    ordinary = command(_Session(b"canonical-session"))
    fault = command.fault_argv(_Session(b"canonical-session"), control_fd=37)

    assert fault == (*ordinary, "--step-fault-control-fd", "37")
    assert len(ordinary) == 13
    assert len(fault) == 15


@pytest.mark.parametrize("control_fd", [True, 2, -1, 1 << 31, 3.0])
def test_worker_command_rejects_invalid_fault_control_descriptors(
    tmp_path: Path,
    control_fd: object,
) -> None:
    command = ProductionWorkerCommand(
        cache_directory=tmp_path / "cache",
        subset_count=96,
        run_seed=0,
    )

    with pytest.raises(KillerDemoValidationError, match="control_fd"):
        command.fault_argv(
            _Session(),
            control_fd=control_fd,  # type: ignore[arg-type]
        )


@pytest.mark.parametrize(
    "session",
    [
        object(),
        _Session(b""),
        _Session("not bytes"),
        _Session(b"x" * 4_097),
        _Session(ValueError("secret state must not leak")),
    ],
)
def test_worker_command_rejects_missing_or_unbounded_session_encodings(
    tmp_path: Path,
    session: object,
) -> None:
    command = ProductionWorkerCommand(
        cache_directory=tmp_path / "cache",
        subset_count=96,
        run_seed=0,
    )

    with pytest.raises(KillerDemoValidationError, match="worker session") as captured:
        command(session)  # type: ignore[arg-type]
    assert "secret" not in str(captured.value)


def test_worker_command_revalidates_replaced_values(tmp_path: Path) -> None:
    command = ProductionWorkerCommand(
        cache_directory=tmp_path / "cache",
        subset_count=96,
        run_seed=0,
    )

    with pytest.raises(KillerDemoValidationError, match="subset_count"):
        replace(command, subset_count=97)
    with pytest.raises(KillerDemoValidationError, match="executable"):
        replace(command, executable="python")
