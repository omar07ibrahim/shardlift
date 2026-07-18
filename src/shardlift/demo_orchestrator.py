"""Production orchestration for the public ShardLift fail-stop demonstration.

One invocation owns a fresh private directory and exercises one of the two
documented commit barriers.  The uninterrupted reference and the crashed path
share only immutable logical inputs; checkpoint authority is recovered
independently in two stores.  A failed invocation deliberately leaves its
private directory in place for inspection and can never be resumed in situ.
"""

from __future__ import annotations

import hashlib
import os
import platform as platform_module
import secrets
import stat
import subprocess
import time
import warnings
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

with warnings.catch_warnings():
    warnings.filterwarnings(
        "ignore",
        message=r"Failed to initialize NumPy:.*",
        category=UserWarning,
    )
    import torch

from shardlift.audit import (
    AUDIT_CONTRACT_SHA256,
    AuditWorkerGroup,
    killer_demo_session_id,
    verify_audit_evaluation_binding,
)
from shardlift.canonical import JSONValue, encode_canonical_json
from shardlift.checkpoint_authority import (
    CheckpointExpectations,
    PointerStatus,
    RollbackAnchors,
    VerifiedCheckpointHead,
    validate_verified_checkpoint_head,
)
from shardlift.checkpoint_fs import DIRECTORY_MODE, PinnedCheckpointRoot
from shardlift.checkpoint_plans import (
    PreparedCheckpointPublication,
    prepare_offline_reshard_publication,
    prepare_snapshot_publication,
    prepare_training_publication,
)
from shardlift.checkpoint_schema import CheckpointCommit, LatestPointer, manifest_sha256
from shardlift.checkpoint_store import CheckpointStore
from shardlift.checkpoint_writer import CheckpointPublishResult, CheckpointWriter
from shardlift.coordinator_candidate import (
    PreparedCandidateExpectations,
    decode_prepared_candidate,
    prepared_candidate_sha256,
)
from shardlift.coordinator_evidence import (
    ChannelEvidenceContext,
    ChannelEvidenceExpectations,
    ChannelWorkerEvidence,
    CoordinatorChannelEvidence,
    StepChannelByteEvidence,
    decode_channel_evidence,
)
from shardlift.coordinator_supervisor import (
    CoordinatorStepEvidence,
    CoordinatorSupervisorCleanupEvidence,
    run_coordinator_step,
)
from shardlift.coordinator_wire import CoordinatorProcessConfig, CoordinatorRecoverySource
from shardlift.demo_artifacts import DemoArtifactBundle, publish_bundle
from shardlift.demo_audit_builder import (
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
from shardlift.demo_recovery_process import DemoRecoveryConfig
from shardlift.demo_recovery_supervisor import (
    FreshRecoveryObservation,
    run_fresh_recovery_observed,
)
from shardlift.demo_supervisor import PublisherCrashEvidence, kill_checkpoint_publisher
from shardlift.distributed_step import (
    ChannelByteDelta,
    DistributedStepResult,
    PreparedStepCandidate,
    StepEventCounts,
)
from shardlift.evaluation import (
    EvaluationEvidence,
    evaluate_verified_checkpoint,
    verify_evaluation_evidence,
)
from shardlift.fashion_mnist import (
    FASHION_MNIST_RESOURCES,
    FashionMNISTDataset,
    acquire_resource,
    load_fashion_mnist,
)
from shardlift.killer_demo import (
    DEMO_RECOVERY_WORLD_SIZE,
    DEMO_SCAN_LIMITS,
    DEMO_WORLD_SIZE,
    DemoCrashBarrier,
    KillerDemoConfig,
    ProductionWorkerCommand,
    SourceCheckout,
)
from shardlift.ledger import LOGICAL_SLOT_COUNT, BatchPlan, DataLedger, LedgerCursor
from shardlift.local_cluster import LocalClusterResult, WorkerEvidence
from shardlift.processes import MAX_TERMINATE_GRACE_SECONDS, WorkerStatus
from shardlift.protocol import Envelope
from shardlift.state_roots import ChunkPayload, StateRootRegistry
from shardlift.step_faults import MAX_STEP_FAULT_TIMEOUT_SECONDS
from shardlift.tensor_runtime import configure_deterministic_torch
from shardlift.workload import FashionMNISTWorkload

DEMO_REFERENCE_CHECKPOINT_DIRECTORY: Final = "reference-checkpoint"
DEMO_RUN_ID_SCHEMA: Final = "shardlift.killer-demo.run-id.v1"

_GIT_OUTPUT_MAX_BYTES: Final = 1 * 1_024 * 1_024
_GIT_TIMEOUT_SECONDS: Final = 10.0
_UNIX_PATH_MAX_BYTES: Final = 107
_RUN_DIRECTORY_ENTRIES: Final = (
    "checkpoint",
    DEMO_REFERENCE_CHECKPOINT_DIRECTORY,
    "runtime",
)
_DIRECTORY_FLAGS: Final = os.O_RDONLY | os.O_CLOEXEC | os.O_DIRECTORY | os.O_NOFOLLOW
_PATH_DIRECTORY_FLAGS: Final = os.O_PATH | os.O_CLOEXEC | os.O_DIRECTORY | os.O_NOFOLLOW


class DemoOrchestratorError(RuntimeError):
    """A production demo phase could not establish its promised evidence."""


class DemoRunDirectoryError(DemoOrchestratorError):
    """The exclusive private demo directory is unsafe or already exists."""


@dataclass(frozen=True, slots=True)
class _DirectoryIdentity:
    device: int
    inode: int


@dataclass(frozen=True, slots=True)
class _RunLayout:
    root: Path
    checkpoint: Path
    reference_checkpoint: Path
    runtime: Path
    root_identity: _DirectoryIdentity
    checkpoint_identity: _DirectoryIdentity
    reference_checkpoint_identity: _DirectoryIdentity
    runtime_identity: _DirectoryIdentity


def _utc_timestamp() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _validate_invocation_semantics(
    config: KillerDemoConfig,
    argv: tuple[str, ...],
) -> None:
    invocation_argv_sha256(argv)
    if len(argv) not in (8, 10, 12, 14) or argv[:2] != ("shardlift", "killer-demo"):
        raise DemoOrchestratorError("invocation_argv does not name one exact killer-demo")
    required = {
        "--run-directory",
        "--cache-directory",
        "--barrier",
    }
    source_options = {"--repository", "--expected-revision"}
    allowed = {*required, "--timeout-seconds", *source_options}
    values: dict[str, str] = {}
    for index in range(2, len(argv), 2):
        flag, value = argv[index : index + 2]
        if flag not in allowed or flag in values:
            raise DemoOrchestratorError("invocation_argv contains an unknown or duplicate option")
        values[flag] = value
    expected_options = set(required)
    if config.source_checkout is not None:
        expected_options.update(source_options)
    if set(values) not in (expected_options, {*expected_options, "--timeout-seconds"}):
        raise DemoOrchestratorError("invocation_argv omits a required killer-demo option")
    expected = {
        "--run-directory": os.fspath(config.run_directory),
        "--cache-directory": os.fspath(config.cache_directory),
        "--barrier": config.barrier.value,
    }
    if config.source_checkout is not None:
        expected.update(
            {
                "--repository": os.fspath(config.source_checkout.repository),
                "--expected-revision": config.source_checkout.expected_revision,
            }
        )
    if any(values[name] != value for name, value in expected.items()):
        raise DemoOrchestratorError("invocation_argv disagrees with the validated demo config")
    timeout_text = values.get("--timeout-seconds")
    if timeout_text is None:
        timeout_matches = config.timeout_seconds == MAX_TERMINATE_GRACE_SECONDS
    else:
        try:
            timeout_matches = float(timeout_text) == config.timeout_seconds
        except ValueError:
            timeout_matches = False
    if not timeout_matches:
        raise DemoOrchestratorError("invocation_argv timeout disagrees with the demo config")


def _duration(started: float) -> float:
    elapsed = time.monotonic() - started
    if elapsed < 0.0:
        raise DemoOrchestratorError("the monotonic clock moved backwards")
    return float(elapsed)


def _paths_overlap(first: Path, second: Path) -> bool:
    return first == second or first.is_relative_to(second) or second.is_relative_to(first)


def _validate_path_separation(config: KillerDemoConfig) -> None:
    lexical_run = config.run_directory
    lexical_cache = config.cache_directory
    resolved_run = lexical_run.parent.resolve(strict=True) / lexical_run.name
    resolved_cache = lexical_cache.resolve(strict=False)
    if _paths_overlap(lexical_run, lexical_cache) or _paths_overlap(resolved_run, resolved_cache):
        raise DemoRunDirectoryError(
            "run_directory and cache_directory must not contain one another"
        )
    socket_path = config.runtime_directory / ("f" * 32 + ".sock")
    try:
        socket_bytes = os.fsencode(socket_path)
    except UnicodeEncodeError as error:
        raise DemoRunDirectoryError("runtime socket path is not filesystem-encodable") from error
    if len(socket_bytes) > _UNIX_PATH_MAX_BYTES:
        raise DemoRunDirectoryError(
            f"runtime socket path must fit in {_UNIX_PATH_MAX_BYTES} encoded bytes"
        )


def _validate_directory_fd(
    descriptor: int,
    *,
    expected_device: int | None,
    label: str,
) -> os.stat_result:
    try:
        metadata = os.fstat(descriptor)
    except OSError as error:
        raise DemoRunDirectoryError(f"cannot inspect {label}") from error
    if (
        not stat.S_ISDIR(metadata.st_mode)
        or stat.S_IMODE(metadata.st_mode) != DIRECTORY_MODE
        or metadata.st_uid != os.geteuid()
        or metadata.st_nlink < 2
        or (expected_device is not None and metadata.st_dev != expected_device)
    ):
        raise DemoRunDirectoryError(
            f"{label} must be one owned mode-0700 directory on the run filesystem"
        )
    return metadata


def _require_directory_path_identity(
    parent_descriptor: int,
    name: str,
    expected: os.stat_result,
    *,
    label: str,
) -> None:
    try:
        current = os.stat(name, dir_fd=parent_descriptor, follow_symlinks=False)
    except OSError as error:
        raise DemoRunDirectoryError(f"cannot revalidate {label} pathname") from error
    if (
        not stat.S_ISDIR(current.st_mode)
        or stat.S_IMODE(current.st_mode) != DIRECTORY_MODE
        or current.st_uid != os.geteuid()
        or current.st_dev != expected.st_dev
        or current.st_ino != expected.st_ino
    ):
        raise DemoRunDirectoryError(f"{label} pathname changed during initialization")


def _create_private_directory_at(
    parent_descriptor: int,
    name: str,
    *,
    expected_device: int,
    label: str,
) -> int:
    """Exclusively create and pin a mode-0700 directory under any caller umask."""

    os.mkdir(name, DIRECTORY_MODE, dir_fd=parent_descriptor)
    path_descriptor = -1
    directory_descriptor = -1
    try:
        path_descriptor = os.open(name, _PATH_DIRECTORY_FLAGS, dir_fd=parent_descriptor)
        provisional = os.fstat(path_descriptor)
        if (
            not stat.S_ISDIR(provisional.st_mode)
            or provisional.st_uid != os.geteuid()
            or provisional.st_nlink < 2
            or provisional.st_dev != expected_device
            or stat.S_IMODE(provisional.st_mode) & ~DIRECTORY_MODE
        ):
            raise DemoRunDirectoryError(f"new {label} has unsafe provisional metadata")
        try:
            os.chmod(f"/proc/self/fd/{path_descriptor}", DIRECTORY_MODE)
        except OSError as error:
            raise DemoRunDirectoryError(f"cannot establish exact mode for {label}") from error
        directory_descriptor = os.open(name, _DIRECTORY_FLAGS, dir_fd=parent_descriptor)
        opened = _validate_directory_fd(
            directory_descriptor,
            expected_device=expected_device,
            label=label,
        )
        if (opened.st_dev, opened.st_ino) != (provisional.st_dev, provisional.st_ino):
            raise DemoRunDirectoryError(f"{label} changed while its mode was established")
        _require_directory_path_identity(
            parent_descriptor,
            name,
            opened,
            label=label,
        )
    except BaseException:
        if directory_descriptor >= 0:
            os.close(directory_descriptor)
        raise
    finally:
        if path_descriptor >= 0:
            os.close(path_descriptor)
    return directory_descriptor


def _directory_identity(
    path: Path,
    *,
    expected_device: int | None,
    label: str,
) -> _DirectoryIdentity:
    descriptor = -1
    try:
        descriptor = os.open(path, _DIRECTORY_FLAGS)
        metadata = _validate_directory_fd(
            descriptor,
            expected_device=expected_device,
            label=label,
        )
        return _DirectoryIdentity(metadata.st_dev, metadata.st_ino)
    except DemoRunDirectoryError:
        raise
    except OSError as error:
        raise DemoRunDirectoryError(f"cannot safely open {label}") from error
    finally:
        if descriptor >= 0:
            os.close(descriptor)


def _validate_layout(layout: _RunLayout) -> None:
    root = _directory_identity(
        layout.root,
        expected_device=layout.root_identity.device,
        label="run_directory",
    )
    observed = (
        root,
        _directory_identity(
            layout.checkpoint,
            expected_device=root.device,
            label="checkpoint directory",
        ),
        _directory_identity(
            layout.reference_checkpoint,
            expected_device=root.device,
            label="reference checkpoint directory",
        ),
        _directory_identity(
            layout.runtime,
            expected_device=root.device,
            label="runtime directory",
        ),
    )
    expected = (
        layout.root_identity,
        layout.checkpoint_identity,
        layout.reference_checkpoint_identity,
        layout.runtime_identity,
    )
    if observed != expected:
        raise DemoRunDirectoryError("the private run namespace changed between phases")


def _create_run_layout(config: KillerDemoConfig) -> _RunLayout:
    _validate_path_separation(config)
    parent_descriptor = -1
    root_descriptor = -1
    try:
        parent_descriptor = os.open(config.run_directory.parent, _DIRECTORY_FLAGS)
        parent_metadata = os.fstat(parent_descriptor)
        try:
            root_descriptor = _create_private_directory_at(
                parent_descriptor,
                config.run_directory.name,
                expected_device=parent_metadata.st_dev,
                label="run_directory",
            )
        except FileExistsError as error:
            raise DemoRunDirectoryError("run_directory already exists; use a fresh path") from error
        except OSError as error:
            raise DemoRunDirectoryError("cannot create the exclusive run_directory") from error
        root_metadata = _validate_directory_fd(
            root_descriptor,
            expected_device=None,
            label="run_directory",
        )
        _require_directory_path_identity(
            parent_descriptor,
            config.run_directory.name,
            root_metadata,
            label="run_directory",
        )
        for name in _RUN_DIRECTORY_ENTRIES:
            try:
                child_descriptor = _create_private_directory_at(
                    root_descriptor,
                    name,
                    expected_device=root_metadata.st_dev,
                    label=f"run entry {name}",
                )
            except OSError as error:
                raise DemoRunDirectoryError(f"cannot create private run entry {name}") from error
            try:
                child_metadata = _validate_directory_fd(
                    child_descriptor,
                    expected_device=root_metadata.st_dev,
                    label=f"run entry {name}",
                )
                _require_directory_path_identity(
                    root_descriptor,
                    name,
                    child_metadata,
                    label=f"run entry {name}",
                )
                os.fsync(child_descriptor)
            except OSError as error:
                raise DemoRunDirectoryError(
                    f"cannot durably initialize run entry {name}"
                ) from error
            finally:
                os.close(child_descriptor)
        _require_directory_path_identity(
            parent_descriptor,
            config.run_directory.name,
            root_metadata,
            label="run_directory",
        )
        os.fsync(root_descriptor)
        os.fsync(parent_descriptor)
    except DemoRunDirectoryError:
        raise
    except OSError as error:
        raise DemoRunDirectoryError("cannot durably initialize run_directory") from error
    finally:
        if root_descriptor >= 0:
            os.close(root_descriptor)
        if parent_descriptor >= 0:
            os.close(parent_descriptor)

    checkpoint = config.checkpoint_directory
    reference_checkpoint = config.run_directory / DEMO_REFERENCE_CHECKPOINT_DIRECTORY
    runtime = config.runtime_directory
    for checkpoint_root in (checkpoint, reference_checkpoint):
        try:
            with PinnedCheckpointRoot(checkpoint_root) as root:
                root.initialize()
        except (OSError, RuntimeError, ValueError) as error:
            raise DemoRunDirectoryError("cannot initialize a private checkpoint root") from error
    root_identity = _directory_identity(
        config.run_directory,
        expected_device=None,
        label="run_directory",
    )
    layout = _RunLayout(
        root=config.run_directory,
        checkpoint=checkpoint,
        reference_checkpoint=reference_checkpoint,
        runtime=runtime,
        root_identity=root_identity,
        checkpoint_identity=_directory_identity(
            checkpoint,
            expected_device=root_identity.device,
            label="checkpoint directory",
        ),
        reference_checkpoint_identity=_directory_identity(
            reference_checkpoint,
            expected_device=root_identity.device,
            label="reference checkpoint directory",
        ),
        runtime_identity=_directory_identity(
            runtime,
            expected_device=root_identity.device,
            label="runtime directory",
        ),
    )
    _validate_layout(layout)
    return layout


def _git_environment(repository: Path) -> dict[str, str]:
    isolated_home = repository / ".shardlift-git-environment"
    try:
        os.lstat(isolated_home)
    except FileNotFoundError:
        pass
    except OSError as error:
        raise DemoOrchestratorError("cannot inspect the isolated Git environment") from error
    else:
        raise DemoOrchestratorError("isolated Git environment path already exists")
    environment = {name: value for name, value in os.environ.items() if not name.startswith("GIT_")}
    environment.update(
        {
            "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_NO_REPLACE_OBJECTS": "1",
            "GIT_OPTIONAL_LOCKS": "0",
            "GIT_TERMINAL_PROMPT": "0",
            "HOME": os.fspath(isolated_home),
            "LC_ALL": "C",
            "XDG_CONFIG_HOME": os.fspath(isolated_home),
        }
    )
    return environment


def _git_command(repository: Path, arguments: tuple[str, ...]) -> tuple[str, ...]:
    return (
        "git",
        "-c",
        "core.fsmonitor=false",
        "-c",
        f"core.hooksPath={os.devnull}",
        "-C",
        os.fspath(repository),
        *arguments,
    )


def _run_git(repository: Path, arguments: tuple[str, ...]) -> bytes:
    command = _git_command(repository, arguments)
    try:
        completed = subprocess.run(
            command,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            env=_git_environment(repository),
            timeout=_GIT_TIMEOUT_SECONDS,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise DemoOrchestratorError("cannot inspect the Git environment") from error
    if (
        completed.returncode != 0
        or len(completed.stdout) > _GIT_OUTPUT_MAX_BYTES
        or completed.stderr
    ):
        raise DemoOrchestratorError("Git environment inspection failed or exceeded its budget")
    return completed.stdout


def _require_ignored_if_inside_repository(
    repository: Path,
    path: Path,
    *,
    fresh_leaf: bool,
    label: str,
) -> None:
    try:
        physical_repository = repository.resolve(strict=True)
        physical_path = (
            path.parent.resolve(strict=True) / path.name
            if fresh_leaf
            else path.resolve(strict=False)
        )
    except OSError as error:
        raise DemoOrchestratorError("cannot resolve Git provenance paths") from error
    try:
        physical_path.relative_to(physical_repository)
    except ValueError:
        return
    command = _git_command(
        physical_repository,
        (
            "check-ignore",
            "--quiet",
            "--no-index",
            "--",
            os.fspath(physical_path),
        ),
    )
    try:
        completed = subprocess.run(
            command,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            env=_git_environment(physical_repository),
            timeout=_GIT_TIMEOUT_SECONDS,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise DemoOrchestratorError("cannot inspect Git ignore provenance") from error
    if completed.returncode not in (0, 1) or completed.stdout or completed.stderr:
        raise DemoOrchestratorError("Git ignore inspection failed or exceeded its budget")
    if completed.returncode == 1:
        raise DemoRunDirectoryError(
            f"{label} inside the source checkout must be covered by .gitignore"
        )


def _repository_root(source_checkout: SourceCheckout | None = None) -> Path:
    if source_checkout is None:
        package_source = Path(__file__).resolve(strict=True)
        source_root = package_source.parents[2]
        if package_source != source_root / "src/shardlift/demo_orchestrator.py":
            raise DemoOrchestratorError(
                "implicit source checkout discovery is available only from the repository src layout"
            )
        expected_revision = None
    else:
        if type(source_checkout) is not SourceCheckout:
            raise DemoOrchestratorError("source_checkout must use the exact SourceCheckout type")
        try:
            source_checkout.__post_init__()
        except (TypeError, ValueError) as error:
            raise DemoOrchestratorError("source_checkout is no longer valid") from error
        source_root = source_checkout.repository
        expected_revision = source_checkout.expected_revision
    encoded = _run_git(source_root, ("rev-parse", "--show-toplevel"))
    try:
        text = encoded.decode("utf-8", errors="strict")
    except UnicodeDecodeError as error:
        raise DemoOrchestratorError("Git root is not valid UTF-8") from error
    source_text = os.fspath(source_root)
    if (
        not source_text
        or "\n" in source_text
        or text != f"{source_text}\n"
        or Path(source_text).resolve(strict=True) != source_root
    ):
        raise DemoOrchestratorError("package source is not rooted in the inspected Git checkout")
    if expected_revision is not None:
        encoded_revision = _run_git(source_root, ("rev-parse", "--verify", "HEAD^{commit}"))
        revision = _decode_git_revision(encoded_revision)
        if revision != expected_revision:
            raise DemoOrchestratorError("source checkout revision differs from expected_revision")
    return source_root


def _decode_git_revision(encoded: bytes) -> str:
    try:
        text = encoded.decode("ascii", errors="strict")
    except UnicodeDecodeError as error:
        raise DemoOrchestratorError("Git revision is not ASCII") from error
    if (
        len(text) != 41
        or not text.endswith("\n")
        or any(character not in "0123456789abcdef" for character in text[:-1])
    ):
        raise DemoOrchestratorError("Git revision is not one canonical full object ID")
    return text[:-1]


def _environment_snapshot(repository: Path) -> DemoEnvironmentSnapshot:
    revision_bytes = _run_git(repository, ("rev-parse", "--verify", "HEAD^{commit}"))
    status = _run_git(
        repository,
        (
            "status",
            "--porcelain=v1",
            "--untracked-files=normal",
            "--ignore-submodules=none",
        ),
    )
    revision = _decode_git_revision(revision_bytes)
    return DemoEnvironmentSnapshot(
        git_revision=revision,
        git_dirty=bool(status),
        python_version=platform_module.python_version(),
        torch_version=str(torch.__version__),
        platform=platform_module.platform(),
        kernel=platform_module.release(),
        cpu_count=os.cpu_count() or 1,
        intra_op_threads=torch.get_num_threads(),
        inter_op_threads=torch.get_num_interop_threads(),
    )


def _observe_dataset_files(cache_directory: Path) -> tuple[DemoDatasetFileObservation, ...]:
    observations: list[DemoDatasetFileObservation] = []
    for resource in FASHION_MNIST_RESOURCES:
        compressed = acquire_resource(resource, cache_directory)
        observations.append(
            DemoDatasetFileObservation(
                filename=resource.filename,
                sha256=resource.sha256,
                compressed_bytes=len(compressed),
            )
        )
    return tuple(observations)


def _run_id(workload: FashionMNISTWorkload) -> str:
    document: dict[str, JSONValue] = {
        "configuration_sha256": workload.config_sha256,
        "contract_sha256": AUDIT_CONTRACT_SHA256,
        "dataset_sha256": workload.dataset_sha256,
        "model_schema_sha256": workload.model_spec.sha256,
        "schema": DEMO_RUN_ID_SCHEMA,
        "workload_sha256": workload.workload_sha256,
    }
    try:
        return hashlib.sha256(encode_canonical_json(document)).hexdigest()
    except (TypeError, ValueError) as error:
        raise DemoOrchestratorError("cannot derive the deterministic run identity") from error


def _session_id(invocation_id: str, group: str) -> str:
    try:
        worker_group = AuditWorkerGroup(group)
        return killer_demo_session_id(invocation_id, worker_group)
    except (TypeError, ValueError) as error:
        raise DemoOrchestratorError("cannot derive a worker session identity") from error


def _expectations(workload: FashionMNISTWorkload, run_id: str) -> CheckpointExpectations:
    ledger = DataLedger(
        workload.sample_ids,
        run_seed=workload.run_seed,
        dataset_sha256=workload.dataset_sha256,
        config_sha256=workload.config_sha256,
    )
    return CheckpointExpectations(
        run_id=run_id,
        config_sha256=workload.config_sha256,
        dataset_sha256=workload.dataset_sha256,
        ledger=ledger,
        model_spec=workload.model_spec,
        optimizer=workload.adamw,
    )


def _require_empty_runtime(runtime: Path) -> None:
    try:
        with os.scandir(runtime) as entries:
            if next(entries, None) is not None:
                raise DemoOrchestratorError("runtime directory is not empty after worker cleanup")
    except DemoOrchestratorError:
        raise
    except OSError as error:
        raise DemoOrchestratorError("cannot inspect worker runtime cleanup") from error


def _coordinator_recovery_source(
    checkpoint_root: Path | None,
    head: VerifiedCheckpointHead | None,
    expectations: CheckpointExpectations,
) -> CoordinatorRecoverySource | None:
    """Bind one explicit checkpoint namespace to one independently verified head."""

    if (checkpoint_root is None) != (head is None):
        raise DemoOrchestratorError(
            "coordinator recovery requires an explicit checkpoint root and head pair"
        )
    if checkpoint_root is None or head is None:
        return None
    try:
        verified = validate_verified_checkpoint_head(head, expectations)
        return CoordinatorRecoverySource(
            checkpoint_root=checkpoint_root,
            minimum_generation=verified.manifest.generation,
            required_ancestor_commit_sha256=verified.head.commit_sha256,
            expected_generation=verified.manifest.generation,
            expected_global_step=verified.manifest.global_step,
            expected_commit_sha256=verified.head.commit_sha256,
            expected_manifest_sha256=verified.head.verified_manifest.manifest_sha256,
            expected_logical_state_sha256=(verified.manifest.roots.logical_state_sha256),
        )
    except DemoOrchestratorError:
        raise
    except (AttributeError, RuntimeError, TypeError, ValueError) as error:
        raise DemoOrchestratorError(
            "coordinator recovery head could not be independently bound"
        ) from error


def _coordinator_process_config(
    workload: FashionMNISTWorkload,
    *,
    world_size: int,
    layout: _RunLayout,
    command: ProductionWorkerCommand,
    run_id: str,
    session_id: str,
    membership_epoch: int,
    timeout_seconds: float,
    recovery_root: Path | None = None,
    recovery_head: VerifiedCheckpointHead | None = None,
) -> CoordinatorProcessConfig:
    """Map one demo phase to the closed isolated-coordinator configuration."""

    if type(workload) is not FashionMNISTWorkload:
        raise DemoOrchestratorError("coordinator workload must use its exact type")
    if type(command) is not ProductionWorkerCommand:
        raise DemoOrchestratorError("coordinator worker command must use its exact type")
    if command.subset_count != len(workload.sample_ids) or command.run_seed != workload.run_seed:
        raise DemoOrchestratorError("worker command differs from the trusted workload")
    expectations = _expectations(workload, run_id)
    recovery = _coordinator_recovery_source(
        recovery_root,
        recovery_head,
        expectations,
    )
    try:
        return CoordinatorProcessConfig(
            runtime_directory=layout.runtime,
            cache_directory=command.cache_directory,
            supervisor_pid=os.getpid(),
            supervisor_uid=os.geteuid(),
            supervisor_gid=os.getegid(),
            run_id=run_id,
            session_id=session_id,
            membership_epoch=membership_epoch,
            world_size=world_size,
            subset_count=len(workload.sample_ids),
            run_seed=workload.run_seed,
            model_seed=workload.model_seed,
            timeout_seconds=timeout_seconds,
            dataset_sha256=workload.dataset_sha256,
            config_sha256=workload.config_sha256,
            workload_sha256=workload.workload_sha256,
            recovery=recovery,
        )
    except (AttributeError, RuntimeError, TypeError, ValueError) as error:
        raise DemoOrchestratorError("coordinator process configuration is invalid") from error


def _local_result_from_supervisor(
    evidence: CoordinatorStepEvidence,
    config: CoordinatorProcessConfig,
    workload: FashionMNISTWorkload,
) -> LocalClusterResult:
    """Adapt retained supervisor evidence without weakening the public audit contract."""

    if type(evidence) is not CoordinatorStepEvidence:
        raise DemoOrchestratorError("coordinator result must use exact step evidence")
    if type(config) is not CoordinatorProcessConfig:
        raise DemoOrchestratorError("coordinator config must use its exact type")
    if type(workload) is not FashionMNISTWorkload:
        raise DemoOrchestratorError("coordinator workload must use its exact type")
    try:
        evidence.__post_init__()
        CoordinatorProcessConfig.__post_init__(config)
        ready = evidence.trusted_ready
        roster = evidence.roster
        candidate = evidence.candidate
        channel = evidence.channel_evidence
        cleanup = evidence.cleanup
        if type(channel) is not CoordinatorChannelEvidence:
            raise DemoOrchestratorError(
                "coordinator channel evidence must use its exact decoded type"
            )
        CoordinatorChannelEvidence.__post_init__(channel)
        CoordinatorSupervisorCleanupEvidence.__post_init__(cleanup)

        workload_identity = (
            len(workload.sample_ids),
            workload.run_seed,
            workload.model_seed,
            workload.dataset_sha256,
            workload.config_sha256,
            workload.workload_sha256,
        )
        config_identity = (
            config.subset_count,
            config.run_seed,
            config.model_seed,
            config.dataset_sha256,
            config.config_sha256,
            config.workload_sha256,
        )
        if workload_identity != config_identity:
            raise DemoOrchestratorError("coordinator config differs from the trusted workload")
        ready_fence = (
            ready.run_id,
            ready.session_id,
            ready.membership_epoch,
            ready.world_size,
        )
        config_fence = (
            config.run_id,
            config.session_id,
            config.membership_epoch,
            config.world_size,
        )
        if ready_fence != config_fence:
            raise DemoOrchestratorError("coordinator READY differs from the configured fence")
        if (
            ready.coordinator_uid != config.supervisor_uid
            or ready.coordinator_gid != config.supervisor_gid
            or ready.model_schema_sha256 != workload.model_spec.sha256
            or ready.restore_required is not (config.recovery is not None)
        ):
            raise DemoOrchestratorError("coordinator READY authority is inconsistent")
        if (
            roster.run_id,
            roster.session_id,
            roster.membership_epoch,
            roster.world_size,
        ) != config_fence:
            raise DemoOrchestratorError("coordinator roster differs from the configured fence")

        prior_cursor = LedgerCursor(
            epoch=ready.prior_cursor_epoch,
            batch=ready.prior_cursor_batch,
        )
        ledger = DataLedger(
            workload.sample_ids,
            run_seed=workload.run_seed,
            dataset_sha256=workload.dataset_sha256,
            config_sha256=workload.config_sha256,
        )
        recovery = config.recovery
        expected_prior_step = 0 if recovery is None else recovery.expected_global_step
        expected_prior_cursor = LedgerCursor(
            epoch=expected_prior_step // ledger.batches_per_epoch,
            batch=expected_prior_step % ledger.batches_per_epoch,
        )
        if ready.prior_global_step != expected_prior_step or prior_cursor != expected_prior_cursor:
            raise DemoOrchestratorError(
                "coordinator READY step and cursor differ from deterministic recovery state"
            )
        if recovery is None:
            if prior_cursor != ledger.initial_cursor():
                raise DemoOrchestratorError("cold coordinator READY is not the genesis state")
        elif ready.prior_logical_state_sha256 != recovery.expected_logical_state_sha256:
            raise DemoOrchestratorError(
                "recovered coordinator READY differs from the configured checkpoint"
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
            registry=StateRootRegistry(model_spec=workload.model_spec),
            hyperparameters=workload.adamw,
        )
        decoded_candidate = decode_prepared_candidate(
            evidence.candidate_wire,
            candidate_expectations,
        )
        candidate_digest = prepared_candidate_sha256(evidence.candidate_wire)
        if (
            type(candidate) is not PreparedStepCandidate
            or decoded_candidate != candidate
            or channel.candidate_sha256 != candidate_digest
        ):
            raise DemoOrchestratorError(
                "retained coordinator candidate differs from its canonical wire evidence"
            )
        candidate = decoded_candidate

        channel_context = ChannelEvidenceContext(ready=ready, roster=roster)
        channel_expectations = ChannelEvidenceExpectations(
            context=channel_context,
            candidate_sha256=candidate_digest,
            accepted_evidence_sha256=evidence.accepted_evidence_sha256,
        )
        decoded_channel = decode_channel_evidence(
            evidence.channel_evidence_wire,
            channel_expectations,
        )
        if decoded_channel != channel:
            raise DemoOrchestratorError(
                "retained coordinator channel evidence differs from its canonical wire"
            )
        channel = decoded_channel
        snapshot = channel.snapshot
        if roster != channel.context.roster or ready != channel.context.ready:
            raise DemoOrchestratorError(
                "coordinator channel evidence differs from trusted READY and roster"
            )
        if evidence.accepted_evidence_sha256 != channel.accepted_evidence_sha256:
            raise DemoOrchestratorError(
                "coordinator accepted-worker evidence binding is inconsistent"
            )
        if not snapshot.cleanup_complete or snapshot.cleanup_errors:
            raise DemoOrchestratorError("coordinator channel cleanup is incomplete")
        if snapshot.cleanup_errors_truncated:
            raise DemoOrchestratorError("coordinator channel cleanup evidence is truncated")

        committed_plan = ledger.plan(prior_cursor, world_size=config.world_size)
        if (
            candidate.global_step != ready.prior_global_step + 1
            or candidate.next_cursor != committed_plan.next_cursor
        ):
            raise DemoOrchestratorError(
                "coordinator candidate does not advance the trusted prior state exactly once"
            )

        workers = snapshot.workers
        deltas = channel.step_channel_bytes
        statuses = cleanup.workers
        if not (
            len(roster.workers) == len(workers) == len(deltas) == len(statuses) == config.world_size
        ):
            raise DemoOrchestratorError(
                "coordinator worker evidence does not cover the configured topology"
            )
        coordinator_status = cleanup.coordinator
        if coordinator_status is not None:
            coordinator_status.__post_init__()
        if (
            coordinator_status is None
            or coordinator_status.pid != ready.coordinator_pid
            or coordinator_status.running
            or coordinator_status.returncode != 0
            or coordinator_status.stderr != b""
            or coordinator_status.stderr_bytes_seen != 0
            or coordinator_status.stderr_truncated
            or not coordinator_status.stderr_complete
            or coordinator_status.stderr_drain_error is not None
            or not coordinator_status.reaped
        ):
            raise DemoOrchestratorError("coordinator process exit evidence is incomplete")

        worker_evidence: list[WorkerEvidence] = []
        channel_bytes: list[ChannelByteDelta] = []
        for rank, (roster_worker, worker, delta, status) in enumerate(
            zip(roster.workers, workers, deltas, statuses, strict=True)
        ):
            if (
                type(worker) is not ChannelWorkerEvidence
                or type(delta) is not StepChannelByteEvidence
                or type(status) is not WorkerStatus
            ):
                raise DemoOrchestratorError(
                    f"coordinator worker {rank} evidence uses an invalid exact type"
                )
            worker.__post_init__()
            delta.__post_init__()
            hello = worker.hello
            identity = (rank, roster_worker.pid, roster_worker.uid, roster_worker.gid)
            if (
                (
                    roster_worker.rank,
                    worker.peer_pid,
                    worker.peer_uid,
                    worker.peer_gid,
                )
                != identity
                or type(status.rank) is not int
                or status.rank != rank
                or type(status.pid) is not int
                or status.pid != roster_worker.pid
            ):
                raise DemoOrchestratorError(
                    f"coordinator worker {rank} identity evidence is inconsistent"
                )
            if (
                roster_worker.uid != config.supervisor_uid
                or roster_worker.gid != config.supervisor_gid
            ):
                raise DemoOrchestratorError(
                    f"coordinator worker {rank} credentials differ from the supervisor"
                )
            if (
                worker.rank != rank
                or hello.rank != rank
                or delta.rank != rank
                or (
                    hello.run_id,
                    hello.session_id,
                    hello.membership_epoch,
                    hello.world_size,
                )
                != config_fence
                or hello.step != 0
            ):
                raise DemoOrchestratorError(
                    f"coordinator worker {rank} channel fence is inconsistent"
                )
            sent_total = worker.sent_frame_bytes
            received_total = worker.received_frame_bytes
            sent_delta = delta.sent_frame_bytes
            received_delta = delta.received_frame_bytes
            if (
                type(sent_total) is not int
                or sent_total <= 0
                or type(received_total) is not int
                or received_total <= 0
                or type(sent_delta) is not int
                or sent_delta <= 0
                or sent_delta >= sent_total
                or type(received_delta) is not int
                or received_delta <= 0
                or received_delta >= received_total
                or worker.channel_closed is not True
            ):
                raise DemoOrchestratorError(
                    f"coordinator worker {rank} channel evidence is incomplete"
                )
            if (
                type(status.argv) is not tuple
                or not status.argv
                or not all(type(argument) is str and argument for argument in status.argv)
                or status.running is not False
                or type(status.returncode) is not int
                or status.returncode != 0
                or type(status.stderr) is not bytes
                or status.stderr != b""
                or type(status.stderr_bytes_seen) is not int
                or status.stderr_bytes_seen != 0
                or status.stderr_truncated is not False
                or status.stderr_complete is not True
                or status.stderr_drain_error is not None
            ):
                raise DemoOrchestratorError(
                    f"coordinator worker {rank} process exit evidence is incomplete"
                )
            hello_envelope = Envelope(
                run_id=hello.run_id,
                session_id=hello.session_id,
                membership_epoch=hello.membership_epoch,
                worker_id=hello.worker_id,
                rank=hello.rank,
                world_size=hello.world_size,
                step=hello.step,
            )
            worker_evidence.append(
                WorkerEvidence(
                    rank=rank,
                    pid=roster_worker.pid,
                    running=status.running,
                    returncode=status.returncode,
                    stderr=status.stderr,
                    stderr_bytes_seen=status.stderr_bytes_seen,
                    stderr_truncated=status.stderr_truncated,
                    stderr_complete=status.stderr_complete,
                    stderr_drain_error=status.stderr_drain_error,
                    peer_pid=worker.peer_pid,
                    peer_uid=worker.peer_uid,
                    peer_gid=worker.peer_gid,
                    sent_frame_bytes=sent_total,
                    received_frame_bytes=received_total,
                    channel_closed=worker.channel_closed,
                    hello_envelope=hello_envelope,
                )
            )
            channel_bytes.append(
                ChannelByteDelta(
                    rank=rank,
                    sent_frame_bytes=sent_delta,
                    received_frame_bytes=received_delta,
                )
            )

        chunk_count = len(candidate.states)
        if chunk_count == 0:
            raise DemoOrchestratorError("coordinator candidate contains no model chunks")
        distributed_step = DistributedStepResult(
            global_step=candidate.global_step,
            next_cursor=candidate.next_cursor,
            states=candidate.states,
            model_chunks=tuple(
                ChunkPayload(chunk_id=state.chunk_id, payload=state.parameter)
                for state in candidate.states
            ),
            model_root=candidate.model_root,
            optimizer_root=candidate.optimizer_root,
            training_root=candidate.training_root,
            logical_root=candidate.logical_root,
            events=StepEventCounts(
                step_plans=config.world_size,
                gradient_ready=config.world_size,
                gradient_pulls=chunk_count * LOGICAL_SLOT_COUNT,
                gradient_chunks_received=chunk_count * LOGICAL_SLOT_COUNT,
                gradient_relays=chunk_count * LOGICAL_SLOT_COUNT,
                owner_update_tensors=chunk_count * 3,
                install_chunks=chunk_count * config.world_size,
                install_acks=chunk_count * config.world_size,
                step_ready=config.world_size,
                step_commits=config.world_size,
                step_commit_acks=config.world_size,
            ),
            channel_bytes=tuple(channel_bytes),
        )
        return LocalClusterResult(
            distributed_step=distributed_step,
            committed_plan=committed_plan,
            initial_logical_root=ready.prior_logical_state_sha256,
            workers=tuple(worker_evidence),
        )
    except DemoOrchestratorError:
        raise
    except (AttributeError, RuntimeError, TypeError, ValueError) as error:
        raise DemoOrchestratorError(
            "coordinator evidence could not be adapted to the demo audit contract"
        ) from error


def _run_cluster(
    workload: FashionMNISTWorkload,
    *,
    world_size: int,
    layout: _RunLayout,
    command: ProductionWorkerCommand,
    run_id: str,
    session_id: str,
    membership_epoch: int,
    timeout_seconds: float,
    recovery_root: Path | None = None,
    recovery_head: VerifiedCheckpointHead | None = None,
) -> LocalClusterResult:
    _validate_layout(layout)
    coordinator_config = _coordinator_process_config(
        workload,
        world_size=world_size,
        layout=layout,
        command=command,
        run_id=run_id,
        session_id=session_id,
        membership_epoch=membership_epoch,
        timeout_seconds=timeout_seconds,
        recovery_root=recovery_root,
        recovery_head=recovery_head,
    )
    coordinator_evidence = run_coordinator_step(
        coordinator_config,
        executable=command.executable,
        # The CLI value bounds each blocking operation; this independently caps
        # the complete multi-operation supervisor trajectory.
        supervisor_timeout_seconds=MAX_STEP_FAULT_TIMEOUT_SECONDS,
    )
    result = _local_result_from_supervisor(
        coordinator_evidence,
        coordinator_config,
        workload,
    )
    _require_empty_runtime(layout.runtime)
    _validate_layout(layout)
    return result


def _publish(
    layout: _RunLayout,
    root: Path,
    publication: PreparedCheckpointPublication,
    expectations: CheckpointExpectations,
    *,
    timeout_seconds: float,
    anchors: RollbackAnchors | None = None,
) -> CheckpointPublishResult:
    _validate_layout(layout)
    with CheckpointWriter.open(root) as writer:
        result = writer.publish(
            publication.plan,
            expectations,
            expected_parent=publication.expected_parent,
            limits=DEMO_SCAN_LIMITS,
            anchors=anchors,
            lock_timeout_seconds=timeout_seconds,
        )
    if result.pointer_warning is not None or result.cleanup_warning is not None:
        raise DemoOrchestratorError("checkpoint publication returned a non-clean diagnostic")
    _validate_layout(layout)
    return result


def _recover(
    layout: _RunLayout,
    root: Path,
    expectations: CheckpointExpectations,
    anchors: RollbackAnchors,
    *,
    timeout_seconds: float,
) -> VerifiedCheckpointHead:
    _validate_layout(layout)
    with CheckpointStore.open(root) as store:
        result = store.recover(
            expectations,
            limits=DEMO_SCAN_LIMITS,
            anchors=anchors,
            lock_timeout_seconds=timeout_seconds,
        )
    if type(result) is not VerifiedCheckpointHead:
        raise DemoOrchestratorError("checkpoint recovery did not select a verified head")
    _validate_layout(layout)
    return result


def _anchors(head: VerifiedCheckpointHead) -> RollbackAnchors:
    return RollbackAnchors(
        minimum_generation=head.manifest.generation,
        required_ancestor_commit_sha256=head.head.commit_sha256,
    )


def _publication_commit(publication: PreparedCheckpointPublication) -> CheckpointCommit:
    manifest = publication.plan.manifest
    return CheckpointCommit(
        run_id=manifest.run_id,
        generation=manifest.generation,
        parent_commit_sha256=publication.expected_parent.commit_sha256,
        parent_manifest_sha256=publication.expected_parent.manifest_sha256,
        manifest_sha256=manifest_sha256(manifest),
        state_root_sha256=manifest.roots.logical_state_sha256,
    )


def _recovery_config(
    config: KillerDemoConfig,
    workload: FashionMNISTWorkload,
    *,
    run_id: str,
    genesis: VerifiedCheckpointHead,
    candidate: PreparedCheckpointPublication,
) -> DemoRecoveryConfig:
    candidate_commit = _publication_commit(candidate)
    candidate_manifest_sha256 = manifest_sha256(candidate.plan.manifest)
    installed = config.barrier is DemoCrashBarrier.COMMIT_AFTER_RENAME
    selected_generation = 1 if installed else 0
    selected_step = 2 if installed else 1
    selected_commit = candidate_commit.sha256 if installed else genesis.head.commit_sha256
    selected_manifest = (
        candidate_manifest_sha256 if installed else genesis.head.verified_manifest.manifest_sha256
    )
    selected_logical = (
        candidate.plan.manifest.roots.logical_state_sha256
        if installed
        else genesis.manifest.roots.logical_state_sha256
    )
    return DemoRecoveryConfig(
        barrier=config.barrier,
        checkpoint_root=config.checkpoint_directory,
        cache_directory=config.cache_directory,
        run_id=run_id,
        run_seed=config.run_seed,
        model_seed=config.model_seed,
        subset_count=config.subset_count,
        dataset_sha256=workload.dataset_sha256,
        config_sha256=workload.config_sha256,
        workload_sha256=workload.workload_sha256,
        minimum_generation=selected_generation,
        required_ancestor_commit_sha256=selected_commit,
        genesis_commit_sha256=genesis.head.commit_sha256,
        genesis_manifest_sha256=genesis.head.verified_manifest.manifest_sha256,
        expected_generation=selected_generation,
        expected_global_step=selected_step,
        expected_world_size=DEMO_WORLD_SIZE,
        expected_pointer_status="stale" if installed else "current",
        expected_commit_sha256=selected_commit,
        expected_manifest_sha256=selected_manifest,
        expected_logical_state_sha256=selected_logical,
        expected_latest_commit_sha256=genesis.head.commit_sha256,
        expected_latest_manifest_sha256=genesis.head.verified_manifest.manifest_sha256,
        expected_replayed_batches=0 if installed else 1,
    )


def _ledger_paths(
    barrier: DemoCrashBarrier,
    clusters: DemoClusterResults,
) -> DemoLedgerPaths:
    baseline: tuple[BatchPlan, ...]
    recovered: tuple[BatchPlan, ...]
    continued: tuple[BatchPlan, ...]
    if barrier is DemoCrashBarrier.COMMIT_AFTER_FILE_FSYNC:
        baseline = (clusters.w4_cold.committed_plan, clusters.w4_step2.committed_plan)
        recovered = (clusters.w4_cold.committed_plan, clusters.w4_recovered.committed_plan)
        continued = (clusters.w4_cold.committed_plan, clusters.w3_continuation.committed_plan)
    else:
        baseline = (
            clusters.w4_cold.committed_plan,
            clusters.w4_step2.committed_plan,
            clusters.w4_step3.committed_plan,
        )
        continued = (
            clusters.w4_cold.committed_plan,
            clusters.w4_step2.committed_plan,
            clusters.w3_continuation.committed_plan,
        )
        recovered = (
            clusters.w4_cold.committed_plan,
            clusters.w4_step2.committed_plan,
            clusters.w4_recovered.committed_plan,
        )
    return DemoLedgerPaths(
        baseline=baseline,
        recovered=recovered,
        continued=continued,
    )


def _publisher_config(
    config: KillerDemoConfig,
    workload: FashionMNISTWorkload,
    *,
    run_id: str,
    genesis: VerifiedCheckpointHead,
    candidate: PreparedCheckpointPublication,
) -> DemoPublisherConfig:
    candidate_commit = _publication_commit(candidate)
    return DemoPublisherConfig(
        checkpoint_root=config.checkpoint_directory,
        cache_directory=config.cache_directory,
        run_id=run_id,
        run_seed=config.run_seed,
        model_seed=config.model_seed,
        subset_count=config.subset_count,
        dataset_sha256=workload.dataset_sha256,
        config_sha256=workload.config_sha256,
        workload_sha256=workload.workload_sha256,
        parent_commit_sha256=genesis.head.commit_sha256,
        parent_manifest_sha256=genesis.head.verified_manifest.manifest_sha256,
        expected_candidate_commit_sha256=candidate_commit.sha256,
        expected_candidate_manifest_sha256=manifest_sha256(candidate.plan.manifest),
        expected_candidate_logical_state_sha256=(
            candidate.plan.manifest.roots.logical_state_sha256
        ),
    )


def _require_current(head: VerifiedCheckpointHead, *, name: str) -> None:
    if head.pointer_status is not PointerStatus.CURRENT or head.latest is None:
        raise DemoOrchestratorError(f"{name} must have one current LATEST pointer")


def _require_same_reference_state(
    result: LocalClusterResult,
    reference: LocalClusterResult,
    *,
    name: str,
) -> None:
    if (
        result.distributed_step.global_step != reference.distributed_step.global_step
        or result.distributed_step.next_cursor != reference.distributed_step.next_cursor
        or result.distributed_step.model_chunks != reference.distributed_step.model_chunks
        or result.distributed_step.states != reference.distributed_step.states
        or result.distributed_step.model_root != reference.distributed_step.model_root
        or result.distributed_step.optimizer_root != reference.distributed_step.optimizer_root
        or result.distributed_step.training_root != reference.distributed_step.training_root
        or result.distributed_step.logical_root != reference.distributed_step.logical_root
    ):
        raise DemoOrchestratorError(f"{name} differs from the matching W4 reference")


def _load_workload(
    config: KillerDemoConfig,
) -> tuple[FashionMNISTDataset, FashionMNISTWorkload]:
    dataset = load_fashion_mnist(config.cache_directory)
    if dataset.train.count != 60_000 or dataset.test.count != 10_000:
        raise DemoOrchestratorError("Fashion-MNIST split counts differ from the frozen contract")
    workload = FashionMNISTWorkload(
        dataset.train,
        tuple(range(config.subset_count)),
        run_seed=config.run_seed,
        model_seed=config.model_seed,
        source_commit=dataset.source_commit,
    )
    return dataset, workload


def run_killer_demo(
    config: KillerDemoConfig,
    *,
    invocation_argv: tuple[str, ...],
) -> DemoArtifactBundle:
    """Run one real crash/recovery branch and return its persisted verified bundle.

    ``run_directory`` must not exist.  Any failure leaves that private directory
    untouched for forensic inspection; callers must choose a new path to retry.
    """

    if type(config) is not KillerDemoConfig:
        raise DemoOrchestratorError("config must use the exact KillerDemoConfig type")
    config.__post_init__()
    if type(invocation_argv) is not tuple:
        raise DemoOrchestratorError("invocation_argv must be an exact tuple")
    _validate_invocation_semantics(config, invocation_argv)

    started_at = _utc_timestamp()
    invocation_id = secrets.token_hex(16)
    sessions = {
        name: _session_id(invocation_id, name)
        for name in (
            "w4-cold",
            "w4-step2",
            "w4-step3",
            "w4-recovered",
            "w3-continuation",
        )
    }
    if len(set(sessions.values())) != len(sessions):
        raise DemoOrchestratorError("derived worker session identities are not unique")
    configure_deterministic_torch(config.model_seed)
    repository = _repository_root(config.source_checkout)
    _require_ignored_if_inside_repository(
        repository,
        config.run_directory,
        fresh_leaf=True,
        label="run_directory",
    )
    _require_ignored_if_inside_repository(
        repository,
        config.cache_directory,
        fresh_leaf=False,
        label="cache_directory",
    )
    environment_start = _environment_snapshot(repository)
    if (
        config.source_checkout is not None
        and environment_start.git_revision != config.source_checkout.expected_revision
    ):
        raise DemoOrchestratorError(
            "source checkout revision changed before the environment snapshot"
        )
    if environment_start.git_dirty:
        raise DemoOrchestratorError("source checkout must be clean before the killer demo")
    layout = _create_run_layout(config)
    _dataset, workload = _load_workload(config)
    dataset_files = _observe_dataset_files(config.cache_directory)
    run_id = _run_id(workload)
    expectations = _expectations(workload, run_id)
    command = ProductionWorkerCommand(
        cache_directory=config.cache_directory,
        subset_count=config.subset_count,
        run_seed=config.run_seed,
    )

    baseline_started = time.monotonic()
    cold = _run_cluster(
        workload,
        world_size=DEMO_WORLD_SIZE,
        layout=layout,
        command=command,
        run_id=run_id,
        session_id=sessions["w4-cold"],
        membership_epoch=0,
        timeout_seconds=config.timeout_seconds,
    )
    genesis_publication = prepare_snapshot_publication(
        cold.checkpoint_state(expectations),
        expectations,
    )
    crash_genesis_result = _publish(
        layout,
        layout.checkpoint,
        genesis_publication,
        expectations,
        timeout_seconds=config.timeout_seconds,
    )
    reference_genesis_result = _publish(
        layout,
        layout.reference_checkpoint,
        genesis_publication,
        expectations,
        timeout_seconds=config.timeout_seconds,
    )
    genesis_anchors = _anchors(crash_genesis_result.head)
    crash_genesis = _recover(
        layout,
        layout.checkpoint,
        expectations,
        genesis_anchors,
        timeout_seconds=config.timeout_seconds,
    )
    reference_genesis = _recover(
        layout,
        layout.reference_checkpoint,
        expectations,
        _anchors(reference_genesis_result.head),
        timeout_seconds=config.timeout_seconds,
    )
    _require_current(crash_genesis, name="crash genesis")
    _require_current(reference_genesis, name="reference genesis")
    if (
        crash_genesis.manifest != reference_genesis.manifest
        or crash_genesis.object_state != reference_genesis.object_state
        or crash_genesis.head.commit_sha256 != reference_genesis.head.commit_sha256
    ):
        raise DemoOrchestratorError("independent genesis stores selected different authority")

    w4_step2 = _run_cluster(
        workload,
        world_size=DEMO_WORLD_SIZE,
        layout=layout,
        command=command,
        run_id=run_id,
        session_id=sessions["w4-step2"],
        membership_epoch=1,
        timeout_seconds=config.timeout_seconds,
        recovery_root=layout.reference_checkpoint,
        recovery_head=reference_genesis,
    )
    reference_step2_publication = prepare_training_publication(
        w4_step2.checkpoint_state(expectations),
        reference_genesis,
        expectations,
    )
    reference_step2_result = _publish(
        layout,
        layout.reference_checkpoint,
        reference_step2_publication,
        expectations,
        anchors=_anchors(reference_genesis),
        timeout_seconds=config.timeout_seconds,
    )
    reference_step2 = _recover(
        layout,
        layout.reference_checkpoint,
        expectations,
        _anchors(reference_step2_result.head),
        timeout_seconds=config.timeout_seconds,
    )
    _require_current(reference_step2, name="reference step two")

    w4_step3 = _run_cluster(
        workload,
        world_size=DEMO_WORLD_SIZE,
        layout=layout,
        command=command,
        run_id=run_id,
        session_id=sessions["w4-step3"],
        membership_epoch=2,
        timeout_seconds=config.timeout_seconds,
        recovery_root=layout.reference_checkpoint,
        recovery_head=reference_step2,
    )
    # Retain exactly the W4 head that is evaluated and recorded in the bundle.
    # The file-fsync branch stops at step two; advancing this store to step three
    # would leave only a historical evaluation target while recovery selects the
    # newer sole authority head.  The rename branch needs the third step and
    # therefore publishes it normally.
    reference_head = reference_step2
    if config.barrier is DemoCrashBarrier.COMMIT_AFTER_RENAME:
        reference_step3_publication = prepare_training_publication(
            w4_step3.checkpoint_state(expectations),
            reference_step2,
            expectations,
        )
        reference_step3_result = _publish(
            layout,
            layout.reference_checkpoint,
            reference_step3_publication,
            expectations,
            anchors=_anchors(reference_step2),
            timeout_seconds=config.timeout_seconds,
        )
        reference_head = _recover(
            layout,
            layout.reference_checkpoint,
            expectations,
            _anchors(reference_step3_result.head),
            timeout_seconds=config.timeout_seconds,
        )
        _require_current(reference_head, name="reference step three")

    candidate = prepare_training_publication(
        w4_step2.checkpoint_state(expectations),
        crash_genesis,
        expectations,
    )
    if candidate != reference_step2_publication:
        raise DemoOrchestratorError("crash candidate differs from the W4 reference commit")
    precrash = _recover(
        layout,
        layout.checkpoint,
        expectations,
        genesis_anchors,
        timeout_seconds=config.timeout_seconds,
    )
    _require_current(precrash, name="pre-crash checkpoint")
    if precrash.head.commit_sha256 != crash_genesis.head.commit_sha256:
        raise DemoOrchestratorError("checkpoint authority changed before fault injection")
    latest_before_crash = precrash.latest
    if type(latest_before_crash) is not LatestPointer:
        raise DemoOrchestratorError("pre-crash LATEST evidence is missing")

    publisher_config = _publisher_config(
        config,
        workload,
        run_id=run_id,
        genesis=crash_genesis,
        candidate=candidate,
    )
    recovery_config = _recovery_config(
        config,
        workload,
        run_id=run_id,
        genesis=crash_genesis,
        candidate=candidate,
    )
    _validate_layout(layout)
    baseline_seconds = _duration(baseline_started)
    fault_started = time.monotonic()
    publisher_crash: PublisherCrashEvidence = kill_checkpoint_publisher(
        candidate,
        publisher_config,
        config.barrier,
        timeout_seconds=config.timeout_seconds,
    )
    fault_seconds = _duration(fault_started)

    # The isolated child is intentionally the first checkpoint reader after the
    # publisher has been reaped.  Do not insert parent-side store inspection here.
    recovery_started = time.monotonic()
    recovery_observation: FreshRecoveryObservation = run_fresh_recovery_observed(
        recovery_config,
        timeout_seconds=config.timeout_seconds,
    )
    _validate_layout(layout)
    selected_anchors = RollbackAnchors(
        minimum_generation=recovery_config.minimum_generation,
        required_ancestor_commit_sha256=(recovery_config.required_ancestor_commit_sha256),
    )
    recovered = _recover(
        layout,
        layout.checkpoint,
        expectations,
        selected_anchors,
        timeout_seconds=config.timeout_seconds,
    )
    recovery_seconds = _duration(recovery_started)

    reference_cluster = (
        w4_step3 if config.barrier is DemoCrashBarrier.COMMIT_AFTER_RENAME else w4_step2
    )
    recovered_continuation_started = time.monotonic()
    w4_recovered = _run_cluster(
        workload,
        world_size=DEMO_WORLD_SIZE,
        layout=layout,
        command=command,
        run_id=run_id,
        session_id=sessions["w4-recovered"],
        membership_epoch=3,
        timeout_seconds=config.timeout_seconds,
        recovery_root=layout.checkpoint,
        recovery_head=recovered,
    )
    _require_same_reference_state(
        w4_recovered,
        reference_cluster,
        name="recovered W4 continuation",
    )
    recovered_continuation_seconds = _duration(recovered_continuation_started)

    reshard_started = time.monotonic()
    reshard_publication = prepare_offline_reshard_publication(
        recovered,
        expectations,
        target_world_size=DEMO_RECOVERY_WORLD_SIZE,
    )
    reshard_result = _publish(
        layout,
        layout.checkpoint,
        reshard_publication,
        expectations,
        anchors=selected_anchors,
        timeout_seconds=config.timeout_seconds,
    )
    reshard_head = _recover(
        layout,
        layout.checkpoint,
        expectations,
        _anchors(reshard_result.head),
        timeout_seconds=config.timeout_seconds,
    )
    _require_current(reshard_head, name="resharded checkpoint")
    reshard_seconds = _duration(reshard_started)

    continuation_started = time.monotonic()
    w3_continuation = _run_cluster(
        workload,
        world_size=DEMO_RECOVERY_WORLD_SIZE,
        layout=layout,
        command=command,
        run_id=run_id,
        session_id=sessions["w3-continuation"],
        membership_epoch=4,
        timeout_seconds=config.timeout_seconds,
        recovery_root=layout.checkpoint,
        recovery_head=reshard_head,
    )
    _require_same_reference_state(
        w3_continuation,
        reference_cluster,
        name="W3 continuation",
    )
    final_publication = prepare_training_publication(
        w3_continuation.checkpoint_state(expectations),
        reshard_head,
        expectations,
    )
    final_result = _publish(
        layout,
        layout.checkpoint,
        final_publication,
        expectations,
        anchors=_anchors(reshard_head),
        timeout_seconds=config.timeout_seconds,
    )
    final_head = _recover(
        layout,
        layout.checkpoint,
        expectations,
        _anchors(final_result.head),
        timeout_seconds=config.timeout_seconds,
    )
    _require_current(final_head, name="final checkpoint")
    # This phase is the aggregate training-continuation cost for the independent
    # W4 recovery proof and the W3 reshard proof.  Recovery and reshard time are
    # measured separately and therefore do not include either optimizer step.
    continuation_seconds = recovered_continuation_seconds + _duration(continuation_started)
    reference_evaluation: EvaluationEvidence = evaluate_verified_checkpoint(
        reference_head,
        expectations,
        workload,
        config.cache_directory,
    )
    recovered_evaluation: EvaluationEvidence = evaluate_verified_checkpoint(
        final_head,
        expectations,
        workload,
        config.cache_directory,
    )

    clusters = DemoClusterResults(
        w4_cold=cold,
        w4_step2=w4_step2,
        w4_step3=w4_step3,
        w4_recovered=w4_recovered,
        w3_continuation=w3_continuation,
    )
    if _observe_dataset_files(config.cache_directory) != dataset_files:
        raise DemoOrchestratorError("dataset cache changed during the invocation")
    environment_end = _environment_snapshot(repository)
    finished_at = _utc_timestamp()
    audit = build_killer_demo_audit(
        DemoAuditBuilderInputs(
            invocation=DemoInvocationObservation(
                invocation_id=invocation_id,
                argv=invocation_argv,
                started_at_utc=started_at,
                finished_at_utc=finished_at,
                timings=DemoPhaseTimings(
                    baseline_seconds=baseline_seconds,
                    fault_seconds=fault_seconds,
                    recovery_seconds=recovery_seconds,
                    reshard_seconds=reshard_seconds,
                    continuation_seconds=continuation_seconds,
                ),
            ),
            environment=DemoEnvironmentObservation(
                start=environment_start,
                end=environment_end,
            ),
            dataset_files=dataset_files,
            clusters=clusters,
            checkpoints=DemoCheckpointArtifacts(
                genesis_head=precrash,
                candidate_publication=candidate,
                reference_head=reference_head,
                publisher_config=publisher_config,
                publisher_crash=publisher_crash,
                recovery_config=recovery_config,
                recovery_observation=recovery_observation,
                latest_before_crash=latest_before_crash,
                recovered_head=recovered,
                reshard_publication=reshard_publication,
                reshard_head=reshard_head,
                final_publication=final_publication,
                final_head=final_head,
            ),
            ledger_paths=_ledger_paths(config.barrier, clusters),
            expectations=expectations,
            workload=workload,
            reference_evaluation=reference_evaluation,
            recovered_evaluation=recovered_evaluation,
        )
    )
    bundle = DemoArtifactBundle(
        reference_evaluation=reference_evaluation,
        recovered_evaluation=recovered_evaluation,
        recovery_evidence=recovery_observation.evidence,
        audit=audit,
    )
    trusted_reference = verify_evaluation_evidence(
        bundle.reference_evaluation,
        reference_head,
        expectations,
        workload,
        config.cache_directory,
    )
    trusted_recovered = verify_evaluation_evidence(
        bundle.recovered_evaluation,
        final_head,
        expectations,
        workload,
        config.cache_directory,
    )
    verify_audit_evaluation_binding(
        bundle.audit,
        trusted_reference,
        trusted_recovered,
    )
    if _environment_snapshot(repository) != environment_end:
        raise DemoOrchestratorError("environment changed during artifact verification")
    _require_empty_runtime(layout.runtime)
    _validate_layout(layout)
    # ``audit.json`` is the durable commit marker.  Everything that can fail
    # under the caller's trust model must finish before publication installs it.
    publish_bundle(layout.root, bundle)
    return bundle


__all__ = [
    "DEMO_REFERENCE_CHECKPOINT_DIRECTORY",
    "DEMO_RUN_ID_SCHEMA",
    "DemoOrchestratorError",
    "DemoRunDirectoryError",
    "run_killer_demo",
]
