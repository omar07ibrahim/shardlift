"""Pure, fail-closed construction of the public killer-demo audit.

The orchestrator performs every effect before calling this module.  The builder
accepts only immutable observations and factory-owned production artifacts; it
does not read files, inspect clocks, launch processes, access the network, or
mutate checkpoint storage.  Every supplied head, publication, workload, ledger
path, process result, and evaluation record is revalidated and cross-bound.

``checkpoint_bytes`` has one deliberately portable meaning: the sum of the
canonical object frames, manifest, and commit for the final immutable
generation.  It excludes ``LATEST``, staging names, directory entries, and
filesystem allocation overhead.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Final, cast

from shardlift.audit import (
    AuditCheckpointEvidence,
    AuditCheckpointIdentity,
    AuditContractEvidence,
    AuditDatasetFile,
    AuditEnvironment,
    AuditFaultEvidence,
    AuditInputs,
    AuditInvocation,
    AuditLedgerEvidence,
    AuditProcessEvidence,
    AuditPublisherExit,
    AuditRecoveryExit,
    AuditResources,
    AuditResult,
    AuditSchemaError,
    AuditStateIdentity,
    AuditStates,
    AuditTimings,
    AuditWorkerExit,
    AuditWorkerGroup,
    KillerDemoAudit,
    KillerDemoAuditBody,
    audit_evaluation_from_evidence,
    decode_audit,
    encode_audit,
    fault_transcript_sha256,
    verify_audit_evaluation_binding,
)
from shardlift.canonical import JSONValue, encode_canonical_json
from shardlift.checkpoint_authority import (
    CheckpointExpectations,
    PointerStatus,
    VerifiedCheckpointHead,
    validate_recovery_inputs,
    validate_verified_checkpoint_head,
    verify_manifest,
)
from shardlift.checkpoint_plans import CommittedCheckpointState, PreparedCheckpointPublication
from shardlift.checkpoint_schema import (
    CheckpointCommit,
    LatestPointer,
    ManifestObjectState,
    ManifestRoots,
    commit_sha256,
    encode_commit,
    encode_latest,
    encode_manifest,
    encode_object_frame,
    manifest_sha256,
)
from shardlift.demo_checkpoint_process import (
    DemoPublisherConfig,
    encode_publisher_config,
)
from shardlift.demo_ledger import build_committed_ledger_trace
from shardlift.demo_recovery_process import (
    DemoRecoveryConfig,
    encode_recovery_config,
    encode_recovery_evidence,
    validate_recovery_evidence,
)
from shardlift.demo_recovery_supervisor import FreshRecoveryObservation
from shardlift.demo_supervisor import (
    PublisherCrashEvidence,
    publication_fault_events,
)
from shardlift.fashion_mnist import FASHION_MNIST_COMMIT, FASHION_MNIST_RESOURCES
from shardlift.killer_demo import (
    DEMO_RECOVERY_WORLD_SIZE,
    DEMO_WORLD_SIZE,
    DemoCrashBarrier,
)
from shardlift.ledger import (
    LOGICAL_SLOT_COUNT,
    BatchPlan,
    DataLedger,
    LedgerCursor,
    step_cursor_sha256,
)

if TYPE_CHECKING:
    from shardlift.evaluation import EvaluationEvidence
    from shardlift.local_cluster import LocalClusterResult
    from shardlift.workload import FashionMNISTWorkload

DEMO_INVOCATION_ARGV_SCHEMA: Final = "shardlift.killer-demo.argv.v1"
DEMO_INVOCATION_ARGV_MAX_BYTES: Final = 16 * 1_024
DEMO_INVOCATION_ARGV_MAX_ITEMS: Final = 65
DEMO_INVOCATION_ARGV_MAX_ARGUMENTS: Final = 64

_LOWER_HEX: Final = frozenset("0123456789abcdef")
_EMPTY_SHA256: Final = hashlib.sha256(b"").hexdigest()
_MAX_INTEGER: Final = (1 << 63) - 1
_EXPECTED_FINAL_OBJECTS: Final = 84
_OWNER_UPDATE_TENSORS_PER_CHUNK: Final = 3
_GROUP_MEMBERSHIP_EPOCHS: Final = {
    AuditWorkerGroup.W4_COLD: 0,
    AuditWorkerGroup.W4_STEP2: 1,
    AuditWorkerGroup.W4_STEP3: 2,
    AuditWorkerGroup.W4_RECOVERED: 3,
    AuditWorkerGroup.W3_CONTINUATION: 4,
}


class DemoAuditBuilderError(ValueError):
    """Supplied production observations cannot prove one exact demo audit."""


def _exact(value: object, expected: type[object], *, name: str) -> None:
    if type(value) is not expected:
        raise DemoAuditBuilderError(f"{name} must use the exact {expected.__name__} type")


def _plain_integer(
    value: object,
    *,
    name: str,
    minimum: int = 0,
    maximum: int = _MAX_INTEGER,
) -> int:
    if type(value) is not int or not minimum <= value <= maximum:
        raise DemoAuditBuilderError(f"{name} must be a plain integer in [{minimum}, {maximum}]")
    return value


def _digest(value: object, *, name: str) -> str:
    if type(value) is not str or len(value) != 64 or not set(value) <= _LOWER_HEX:
        raise DemoAuditBuilderError(f"{name} must be a lowercase SHA-256 digest")
    return value


def _safe_text(value: object, *, name: str, maximum_bytes: int) -> str:
    if type(value) is not str:
        raise DemoAuditBuilderError(f"{name} must be an exact string")
    try:
        encoded = value.encode("utf-8", errors="strict")
    except UnicodeEncodeError as error:
        raise DemoAuditBuilderError(f"{name} must contain valid Unicode scalars") from error
    if not encoded or len(encoded) > maximum_bytes or any(ord(item) < 0x20 for item in value):
        raise DemoAuditBuilderError(f"{name} is empty, unsafe, or exceeds its byte budget")
    return value


def _timestamp(value: object, *, name: str) -> str:
    text = _safe_text(value, name=name, maximum_bytes=20)
    try:
        parsed = datetime.strptime(text, "%Y-%m-%dT%H:%M:%SZ")
    except ValueError as error:
        raise DemoAuditBuilderError(f"{name} must use valid YYYY-MM-DDTHH:MM:SSZ") from error
    if parsed.year < 1970 or parsed.strftime("%Y-%m-%dT%H:%M:%SZ") != text:
        raise DemoAuditBuilderError(f"{name} is outside the canonical UTC range")
    return text


def _nonnegative_float(value: object, *, name: str) -> float:
    if type(value) is not float:
        raise DemoAuditBuilderError(f"{name} must be an exact binary64 value")
    negative_zero = value == 0.0 and math.copysign(1.0, value) < 0.0
    if not math.isfinite(value) or value < 0.0 or negative_zero:
        raise DemoAuditBuilderError(f"{name} must be finite, non-negative, and not -0.0")
    return value


def _validated_argv(argv: object) -> tuple[str, ...]:
    if type(argv) is not tuple or not 1 <= len(argv) <= DEMO_INVOCATION_ARGV_MAX_ARGUMENTS:
        raise DemoAuditBuilderError(
            f"argv must be an exact tuple of 1..{DEMO_INVOCATION_ARGV_MAX_ARGUMENTS} items"
        )
    return tuple(
        _safe_text(item, name=f"argv[{index}]", maximum_bytes=4_096)
        for index, item in enumerate(cast(tuple[object, ...], argv))
    )


def invocation_argv_sha256(argv: tuple[str, ...]) -> str:
    """Hash the exact invocation vector under the frozen canonical JSON rule."""

    selected = _validated_argv(argv)
    document: dict[str, JSONValue] = {
        "argv": list(selected),
        "schema": DEMO_INVOCATION_ARGV_SCHEMA,
    }
    try:
        encoded = encode_canonical_json(
            document,
            max_bytes=DEMO_INVOCATION_ARGV_MAX_BYTES,
            max_depth=2,
            max_items=DEMO_INVOCATION_ARGV_MAX_ITEMS,
        )
    except (TypeError, ValueError) as error:
        raise DemoAuditBuilderError("argv cannot be encoded under its canonical budget") from error
    return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True, slots=True, kw_only=True)
class DemoPhaseTimings:
    """Already-observed wall-clock phase durations; no performance claim is made."""

    baseline_seconds: float
    fault_seconds: float
    recovery_seconds: float
    reshard_seconds: float
    continuation_seconds: float

    def __post_init__(self) -> None:
        _exact(self, DemoPhaseTimings, name="timings")
        for name in (
            "baseline_seconds",
            "fault_seconds",
            "recovery_seconds",
            "reshard_seconds",
            "continuation_seconds",
        ):
            _nonnegative_float(getattr(self, name), name=f"timings.{name}")


@dataclass(frozen=True, slots=True, kw_only=True)
class DemoInvocationObservation:
    """Exact outer invocation identity and caller-observed start/end times."""

    invocation_id: str
    argv: tuple[str, ...]
    started_at_utc: str
    finished_at_utc: str
    timings: DemoPhaseTimings

    def __post_init__(self) -> None:
        _exact(self, DemoInvocationObservation, name="invocation")
        if (
            type(self.invocation_id) is not str
            or len(self.invocation_id) != 32
            or not set(self.invocation_id) <= _LOWER_HEX
        ):
            raise DemoAuditBuilderError("invocation_id must be 32 lowercase hexadecimal characters")
        _validated_argv(self.argv)
        started = _timestamp(self.started_at_utc, name="started_at_utc")
        finished = _timestamp(self.finished_at_utc, name="finished_at_utc")
        if finished < started:
            raise DemoAuditBuilderError("finished_at_utc must not precede started_at_utc")
        _exact(self.timings, DemoPhaseTimings, name="timings")
        self.timings.__post_init__()

    @property
    def argv_sha256(self) -> str:
        return invocation_argv_sha256(self.argv)


@dataclass(frozen=True, slots=True, kw_only=True)
class DemoEnvironmentSnapshot:
    """Caller-captured stable environment fields used by the audit."""

    git_revision: str
    git_dirty: bool
    python_version: str
    torch_version: str
    platform: str
    kernel: str
    cpu_count: int
    intra_op_threads: int
    inter_op_threads: int

    def __post_init__(self) -> None:
        _exact(self, DemoEnvironmentSnapshot, name="environment snapshot")
        try:
            _audit_environment(self)
        except AuditSchemaError as error:
            raise DemoAuditBuilderError("environment snapshot is invalid") from error


@dataclass(frozen=True, slots=True, kw_only=True)
class DemoEnvironmentObservation:
    """Environment snapshots bracketing the run; they must be exactly stable."""

    start: DemoEnvironmentSnapshot
    end: DemoEnvironmentSnapshot

    def __post_init__(self) -> None:
        _exact(self, DemoEnvironmentObservation, name="environment")
        _exact(self.start, DemoEnvironmentSnapshot, name="environment.start")
        _exact(self.end, DemoEnvironmentSnapshot, name="environment.end")
        self.start.__post_init__()
        self.end.__post_init__()
        if self.start != self.end:
            raise DemoAuditBuilderError("environment changed between start and end snapshots")


@dataclass(frozen=True, slots=True, kw_only=True)
class DemoDatasetFileObservation:
    """Observed compressed byte length for one pinned dataset resource."""

    filename: str
    sha256: str
    compressed_bytes: int

    def __post_init__(self) -> None:
        _exact(self, DemoDatasetFileObservation, name="dataset file observation")
        try:
            AuditDatasetFile(
                filename=self.filename,
                sha256=self.sha256,
                compressed_bytes=self.compressed_bytes,
            )
        except AuditSchemaError as error:
            raise DemoAuditBuilderError("dataset file observation is invalid") from error


@dataclass(frozen=True, slots=True, kw_only=True)
class DemoClusterResults:
    """The exact five direct-worker launches whose exits enter the audit."""

    w4_cold: LocalClusterResult
    w4_step2: LocalClusterResult
    w4_step3: LocalClusterResult
    w4_recovered: LocalClusterResult
    w3_continuation: LocalClusterResult

    def __post_init__(self) -> None:
        _exact(self, DemoClusterResults, name="clusters")


@dataclass(frozen=True, slots=True, kw_only=True)
class DemoCheckpointArtifacts:
    """All immutable checkpoint and isolated-process artifacts for one run."""

    genesis_head: VerifiedCheckpointHead
    candidate_publication: PreparedCheckpointPublication
    reference_head: VerifiedCheckpointHead
    publisher_config: DemoPublisherConfig
    publisher_crash: PublisherCrashEvidence
    recovery_config: DemoRecoveryConfig
    recovery_observation: FreshRecoveryObservation
    latest_before_crash: LatestPointer
    recovered_head: VerifiedCheckpointHead
    reshard_publication: PreparedCheckpointPublication
    reshard_head: VerifiedCheckpointHead
    final_publication: PreparedCheckpointPublication
    final_head: VerifiedCheckpointHead

    def __post_init__(self) -> None:
        _exact(self, DemoCheckpointArtifacts, name="checkpoints")


def _plan_tuple(value: object, *, name: str) -> tuple[BatchPlan, ...]:
    if type(value) is not tuple or not 1 <= len(value) <= 3:
        raise DemoAuditBuilderError(f"{name} must be an exact tuple of 1..3 plans")
    plans = cast(tuple[object, ...], value)
    if any(type(item) is not BatchPlan for item in plans):
        raise DemoAuditBuilderError(f"{name} must contain exact BatchPlan values")
    result = cast(tuple[BatchPlan, ...], plans)
    for plan in result:
        try:
            plan.__post_init__()
        except (AttributeError, TypeError, ValueError) as error:
            raise DemoAuditBuilderError(f"{name} contains an invalid plan") from error
    return result


@dataclass(frozen=True, slots=True, kw_only=True)
class DemoLedgerPaths:
    """Uninterrupted, kill/restart, and post-reshard committed plan paths."""

    baseline: tuple[BatchPlan, ...]
    recovered: tuple[BatchPlan, ...]
    continued: tuple[BatchPlan, ...]

    def __post_init__(self) -> None:
        _exact(self, DemoLedgerPaths, name="ledger paths")
        _plan_tuple(self.baseline, name="ledger_paths.baseline")
        _plan_tuple(self.recovered, name="ledger_paths.recovered")
        _plan_tuple(self.continued, name="ledger_paths.continued")


@dataclass(frozen=True, slots=True, kw_only=True)
class DemoAuditBuilderInputs:
    """One complete, effect-free input boundary for audit construction."""

    invocation: DemoInvocationObservation
    environment: DemoEnvironmentObservation
    dataset_files: tuple[DemoDatasetFileObservation, ...]
    clusters: DemoClusterResults
    checkpoints: DemoCheckpointArtifacts
    ledger_paths: DemoLedgerPaths
    expectations: CheckpointExpectations
    workload: FashionMNISTWorkload
    reference_evaluation: EvaluationEvidence
    recovered_evaluation: EvaluationEvidence

    def __post_init__(self) -> None:
        _exact(self, DemoAuditBuilderInputs, name="builder inputs")
        for name, value, expected in (
            ("invocation", self.invocation, DemoInvocationObservation),
            ("environment", self.environment, DemoEnvironmentObservation),
            ("clusters", self.clusters, DemoClusterResults),
            ("checkpoints", self.checkpoints, DemoCheckpointArtifacts),
            ("ledger_paths", self.ledger_paths, DemoLedgerPaths),
        ):
            _exact(value, expected, name=name)
            value.__post_init__()
        if type(self.dataset_files) is not tuple or any(
            type(item) is not DemoDatasetFileObservation for item in self.dataset_files
        ):
            raise DemoAuditBuilderError("dataset_files must be an exact observation tuple")


def _audit_environment(value: DemoEnvironmentSnapshot) -> AuditEnvironment:
    return AuditEnvironment(
        git_revision=value.git_revision,
        git_dirty=value.git_dirty,
        python_version=value.python_version,
        torch_version=value.torch_version,
        platform=value.platform,
        kernel=value.kernel,
        cpu_count=value.cpu_count,
        intra_op_threads=value.intra_op_threads,
        inter_op_threads=value.inter_op_threads,
    )


def _head_identity(head: VerifiedCheckpointHead) -> tuple[str, str]:
    return head.head.commit_sha256, head.head.verified_manifest.manifest_sha256


def _checkpoint_identity(head: VerifiedCheckpointHead) -> AuditCheckpointIdentity:
    manifest = head.manifest
    return AuditCheckpointIdentity(
        generation=manifest.generation,
        commit_sha256=head.head.commit_sha256,
        manifest_sha256=head.head.verified_manifest.manifest_sha256,
        logical_state_sha256=manifest.roots.logical_state_sha256,
        world_size=manifest.topology.world_size,
        global_step=manifest.global_step,
    )


def _state_identity(
    roots: ManifestRoots,
    *,
    world_size: int,
) -> AuditStateIdentity:
    return AuditStateIdentity(
        world_size=world_size,
        model_state_sha256=roots.model_state_sha256,
        optimizer_state_sha256=roots.optimizer_state_sha256,
        training_state_sha256=roots.training_state_sha256,
        logical_state_sha256=roots.logical_state_sha256,
    )


def _publication_commit(publication: PreparedCheckpointPublication) -> CheckpointCommit:
    manifest = publication.plan.manifest
    parent = publication.expected_parent
    return CheckpointCommit(
        run_id=manifest.run_id,
        generation=manifest.generation,
        parent_commit_sha256=parent.commit_sha256,
        parent_manifest_sha256=parent.manifest_sha256,
        manifest_sha256=manifest_sha256(manifest),
        state_root_sha256=manifest.roots.logical_state_sha256,
    )


def _validated_head(
    value: object,
    expectations: CheckpointExpectations,
    *,
    name: str,
) -> VerifiedCheckpointHead:
    if type(value) is not VerifiedCheckpointHead:
        raise DemoAuditBuilderError(f"{name} must be a factory-verified checkpoint head")
    try:
        return validate_verified_checkpoint_head(value, expectations)
    except (AttributeError, TypeError, ValueError) as error:
        raise DemoAuditBuilderError(f"{name} failed factory-head revalidation") from error


def _validate_publication(
    value: object,
    expectations: CheckpointExpectations,
    parent: VerifiedCheckpointHead,
    *,
    name: str,
) -> tuple[PreparedCheckpointPublication, CheckpointCommit, ManifestObjectState]:
    if type(value) is not PreparedCheckpointPublication:
        raise DemoAuditBuilderError(f"{name} must be an exact PreparedCheckpointPublication")
    publication = value
    try:
        publication.__post_init__()
        publication.plan.__post_init__()
        parent_commit, parent_manifest = _head_identity(parent)
        if (
            publication.expected_parent.commit_sha256,
            publication.expected_parent.manifest_sha256,
        ) != (parent_commit, parent_manifest):
            raise DemoAuditBuilderError(f"{name} does not extend its exact verified parent")
        verified = verify_manifest(
            publication.plan.manifest, publication.plan.objects, expectations
        )
        commit = _publication_commit(publication)
        encode_commit(commit)
        encode_manifest(publication.plan.manifest)
        for checkpoint_object in publication.plan.objects:
            encode_object_frame(checkpoint_object)
    except DemoAuditBuilderError:
        raise
    except (AttributeError, TypeError, ValueError) as error:
        raise DemoAuditBuilderError(f"{name} failed deep publication validation") from error
    return publication, commit, verified.object_state


def _bind_publication_head(
    publication: PreparedCheckpointPublication,
    commit: CheckpointCommit,
    object_state: ManifestObjectState,
    head: VerifiedCheckpointHead,
    *,
    name: str,
) -> None:
    if (
        head.head.commit != commit
        or head.manifest != publication.plan.manifest
        or head.object_state != object_state
        or head.pointer_status is not PointerStatus.CURRENT
        or head.latest is None
        or head.latest.commit_sha256 != commit_sha256(commit)
        or head.latest.manifest_sha256 != manifest_sha256(publication.plan.manifest)
    ):
        raise DemoAuditBuilderError(f"{name} head does not equal its exact publication")


def _snapshot_workload_and_expectations(
    expectations: object,
    workload: object,
) -> tuple[CheckpointExpectations, FashionMNISTWorkload]:
    from shardlift.workload import FashionMNISTWorkload

    if type(expectations) is not CheckpointExpectations:
        raise DemoAuditBuilderError("expectations must use the exact CheckpointExpectations type")
    if type(workload) is not FashionMNISTWorkload:
        raise DemoAuditBuilderError("workload must use the exact FashionMNISTWorkload type")
    try:
        selected_expectations = validate_recovery_inputs(expectations).expectations
        rebuilt = FashionMNISTWorkload(
            workload.split,
            workload.sample_ids,
            run_seed=workload.run_seed,
            model_seed=workload.model_seed,
            source_commit=workload.source_commit,
            model_spec=workload.model_spec,
            adamw=workload.adamw,
        )
        observed = (
            workload.split,
            workload.sample_ids,
            workload.run_seed,
            workload.model_seed,
            workload.source_commit,
            workload.dataset_sha256,
            workload.config_sha256,
            workload.workload_sha256,
        )
        copied = (
            rebuilt.split,
            rebuilt.sample_ids,
            rebuilt.run_seed,
            rebuilt.model_seed,
            rebuilt.source_commit,
            rebuilt.dataset_sha256,
            rebuilt.config_sha256,
            rebuilt.workload_sha256,
        )
        expected_ledger = DataLedger(
            rebuilt.sample_ids,
            run_seed=rebuilt.run_seed,
            dataset_sha256=rebuilt.dataset_sha256,
            config_sha256=rebuilt.config_sha256,
        )
    except (AttributeError, TypeError, ValueError) as error:
        raise DemoAuditBuilderError("workload or expectations could not be snapshotted") from error
    if observed != copied:
        raise DemoAuditBuilderError("workload identity changed while it was rebuilt")
    if (
        selected_expectations.config_sha256 != rebuilt.config_sha256
        or selected_expectations.dataset_sha256 != rebuilt.dataset_sha256
        or selected_expectations.model_spec != rebuilt.model_spec
        or selected_expectations.optimizer != rebuilt.adamw
        or selected_expectations.ledger.ledger_sha256 != expected_ledger.ledger_sha256
        or selected_expectations.ledger.sample_ids_sha256 != expected_ledger.sample_ids_sha256
        or selected_expectations.ledger.sample_count != expected_ledger.sample_count
        or selected_expectations.ledger.run_seed != expected_ledger.run_seed
    ):
        raise DemoAuditBuilderError("workload does not bind the trusted checkpoint expectations")
    return selected_expectations, rebuilt


def _cluster_state_and_workers(
    result: object,
    expectations: CheckpointExpectations,
    group: AuditWorkerGroup,
    *,
    world_size: int,
) -> tuple[CommittedCheckpointState, tuple[AuditWorkerExit, ...]]:
    from shardlift.distributed_step import (
        ChannelByteDelta,
        DistributedStepResult,
        StepEventCounts,
    )
    from shardlift.local_cluster import LocalClusterResult, WorkerEvidence
    from shardlift.protocol import SessionFence

    if type(result) is not LocalClusterResult:
        raise DemoAuditBuilderError(f"{group.value} must be an exact LocalClusterResult")
    try:
        result.__post_init__()
        fence = result.authenticated_fence
        state = result.checkpoint_state(expectations)
    except (AttributeError, RuntimeError, TypeError, ValueError) as error:
        raise DemoAuditBuilderError(f"{group.value} failed committed-state validation") from error
    if (
        type(fence) is not SessionFence
        or fence.run_id != expectations.run_id
        or fence.membership_epoch != _GROUP_MEMBERSHIP_EPOCHS[group]
        or fence.world_size != world_size
    ):
        raise DemoAuditBuilderError(f"{group.value} launch fence is inconsistent")
    if (
        type(result.distributed_step) is not DistributedStepResult
        or type(result.workers) is not tuple
        or len(result.workers) != world_size
        or result.committed_plan.world_size != world_size
        or state.world_size != world_size
    ):
        raise DemoAuditBuilderError(f"{group.value} topology is inconsistent")
    chunk_count = len(state.object_state.model_chunks)
    expected_events = StepEventCounts(
        step_plans=world_size,
        gradient_ready=world_size,
        gradient_pulls=chunk_count * LOGICAL_SLOT_COUNT,
        gradient_chunks_received=chunk_count * LOGICAL_SLOT_COUNT,
        gradient_relays=chunk_count * LOGICAL_SLOT_COUNT,
        owner_update_tensors=chunk_count * _OWNER_UPDATE_TENSORS_PER_CHUNK,
        install_chunks=chunk_count * world_size,
        install_acks=chunk_count * world_size,
        step_ready=world_size,
        step_commits=world_size,
        step_commit_acks=world_size,
    )
    if (
        type(result.distributed_step.events) is not StepEventCounts
        or result.distributed_step.events != expected_events
    ):
        raise DemoAuditBuilderError(f"{group.value} semantic event counts are incomplete")
    deltas = result.distributed_step.channel_bytes
    if type(deltas) is not tuple or len(deltas) != world_size:
        raise DemoAuditBuilderError(f"{group.value} channel evidence is incomplete")
    audit_workers: list[AuditWorkerExit] = []
    for rank, (worker, delta) in enumerate(zip(result.workers, deltas, strict=True)):
        if type(worker) is not WorkerEvidence or type(delta) is not ChannelByteDelta:
            raise DemoAuditBuilderError(f"{group.value} worker evidence uses an invalid type")
        if (
            type(worker.rank) is not int
            or worker.rank != rank
            or type(worker.pid) is not int
            or worker.pid <= 0
            or worker.running is not False
            or type(worker.returncode) is not int
            or worker.returncode != 0
            or type(worker.stderr) is not bytes
            or worker.stderr != b""
            or worker.stderr_bytes_seen != 0
            or worker.stderr_truncated is not False
            or worker.stderr_complete is not True
            or worker.stderr_drain_error is not None
            or worker.peer_pid != worker.pid
            or type(worker.peer_uid) is not int
            or worker.peer_uid < 0
            or type(worker.peer_gid) is not int
            or worker.peer_gid < 0
            or type(worker.sent_frame_bytes) is not int
            or worker.sent_frame_bytes <= 0
            or type(worker.received_frame_bytes) is not int
            or worker.received_frame_bytes <= 0
            or worker.channel_closed is not True
            or type(delta.rank) is not int
            or delta.rank != rank
            or type(delta.sent_frame_bytes) is not int
            or delta.sent_frame_bytes <= 0
            or delta.sent_frame_bytes >= worker.sent_frame_bytes
            or type(delta.received_frame_bytes) is not int
            or delta.received_frame_bytes <= 0
            or delta.received_frame_bytes >= worker.received_frame_bytes
        ):
            raise DemoAuditBuilderError(f"{group.value} worker success evidence is incomplete")
        audit_workers.append(
            AuditWorkerExit(
                group=group,
                rank=rank,
                run_id=fence.run_id,
                session_id=fence.session_id,
                membership_epoch=fence.membership_epoch,
                pid=worker.pid,
                peer_pid=worker.pid,
                peer_uid=worker.peer_uid,
                peer_gid=worker.peer_gid,
                sent_frame_bytes=worker.sent_frame_bytes,
                received_frame_bytes=worker.received_frame_bytes,
                stderr_sha256=_EMPTY_SHA256,
                stderr_bytes_seen=0,
            )
        )
    return state, tuple(audit_workers)


def _require_state_matches(
    state: object,
    *,
    world_size: int,
    global_step: int,
    cursor: LedgerCursor,
    object_state: ManifestObjectState,
    roots: ManifestRoots,
    name: str,
) -> None:
    observed = (
        getattr(state, "world_size", None),
        getattr(state, "global_step", None),
        getattr(state, "next_cursor", None),
        getattr(state, "object_state", None),
        getattr(state, "roots", None),
    )
    expected = (world_size, global_step, cursor, object_state, roots)
    if observed != expected:
        raise DemoAuditBuilderError(f"{name} state does not match its checkpoint artifact")


def _validate_dataset_files(
    values: tuple[DemoDatasetFileObservation, ...],
) -> tuple[AuditDatasetFile, ...]:
    if type(values) is not tuple or len(values) != len(FASHION_MNIST_RESOURCES):
        raise DemoAuditBuilderError("dataset_files must contain the four pinned resources")
    results: list[AuditDatasetFile] = []
    for index, (value, resource) in enumerate(zip(values, FASHION_MNIST_RESOURCES, strict=True)):
        if type(value) is not DemoDatasetFileObservation:
            raise DemoAuditBuilderError(f"dataset_files[{index}] uses an invalid type")
        value.__post_init__()
        if value.filename != resource.filename or value.sha256 != resource.sha256:
            raise DemoAuditBuilderError("dataset_files differ from the exact pinned order")
        if value.compressed_bytes > resource.max_compressed_bytes:
            raise DemoAuditBuilderError("a dataset observation exceeds its compressed-byte budget")
        results.append(
            AuditDatasetFile(
                filename=value.filename,
                sha256=value.sha256,
                compressed_bytes=value.compressed_bytes,
            )
        )
    return tuple(results)


def _evaluation_state_binding(evidence: object) -> tuple[object, ...]:
    return (
        getattr(evidence, "run_id", None),
        getattr(evidence, "source_generation", None),
        getattr(evidence, "source_commit_sha256", None),
        getattr(evidence, "source_manifest_sha256", None),
        getattr(evidence, "global_step", None),
        getattr(evidence, "config_sha256", None),
        getattr(evidence, "dataset_sha256", None),
        getattr(evidence, "model_schema_sha256", None),
        getattr(evidence, "model_state_sha256", None),
        getattr(evidence, "optimizer_state_sha256", None),
        getattr(evidence, "training_state_sha256", None),
        getattr(evidence, "logical_state_sha256", None),
    )


def _state_evaluation_binding(
    expectations: CheckpointExpectations,
    *,
    head: VerifiedCheckpointHead,
) -> tuple[object, ...]:
    manifest = head.manifest
    return (
        expectations.run_id,
        manifest.generation,
        head.head.commit_sha256,
        head.head.verified_manifest.manifest_sha256,
        manifest.global_step,
        expectations.config_sha256,
        expectations.dataset_sha256,
        expectations.model_spec.sha256,
        manifest.roots.model_state_sha256,
        manifest.roots.optimizer_state_sha256,
        manifest.roots.training_state_sha256,
        manifest.roots.logical_state_sha256,
    )


def _final_generation_resources(
    publication: PreparedCheckpointPublication,
    commit: CheckpointCommit,
) -> tuple[int, int]:
    objects = publication.plan.objects
    if len(objects) != _EXPECTED_FINAL_OBJECTS:
        raise DemoAuditBuilderError("final generation must contain exactly 84 immutable objects")
    try:
        payload_bytes = sum(len(encode_object_frame(item)) for item in objects)
        payload_bytes += len(encode_manifest(publication.plan.manifest))
        payload_bytes += len(encode_commit(commit))
    except (AttributeError, TypeError, ValueError) as error:
        raise DemoAuditBuilderError("final generation resources cannot be encoded") from error
    return len(objects), payload_bytes


def _build(inputs: DemoAuditBuilderInputs) -> KillerDemoAudit:
    from shardlift.evaluation import EvaluationEvidence, encode_evaluation_evidence

    inputs.__post_init__()
    expectations, workload = _snapshot_workload_and_expectations(
        inputs.expectations,
        inputs.workload,
    )
    checkpoints = inputs.checkpoints

    genesis = _validated_head(checkpoints.genesis_head, expectations, name="genesis_head")
    if (
        genesis.manifest.generation != 0
        or genesis.manifest.global_step != 1
        or genesis.manifest.topology.world_size != DEMO_WORLD_SIZE
        or genesis.manifest.lineage.operation != "snapshot"
        or genesis.pointer_status is not PointerStatus.CURRENT
        or genesis.latest is None
        or len(genesis.chain) != 1
    ):
        raise DemoAuditBuilderError("genesis_head is not the exact W4 step-one snapshot")
    genesis_commit_sha256, genesis_manifest_sha256 = _head_identity(genesis)

    candidate, candidate_commit, candidate_state = _validate_publication(
        checkpoints.candidate_publication,
        expectations,
        genesis,
        name="candidate_publication",
    )
    candidate_manifest = candidate.plan.manifest
    if (
        candidate_manifest.generation != 1
        or candidate_manifest.global_step != 2
        or candidate_manifest.topology.world_size != DEMO_WORLD_SIZE
        or candidate_manifest.lineage.operation != "training_checkpoint"
        or len(candidate.plan.objects) != _EXPECTED_FINAL_OBJECTS
    ):
        raise DemoAuditBuilderError("candidate_publication is not the fixed W4 step-two commit")

    reference = _validated_head(
        checkpoints.reference_head,
        expectations,
        name="reference_head",
    )
    if (
        reference.pointer_status is not PointerStatus.CURRENT
        or reference.latest is None
        or reference.manifest.topology.world_size != DEMO_WORLD_SIZE
        or reference.manifest.lineage.operation != "training_checkpoint"
        or len(reference.chain) != reference.manifest.generation + 1
    ):
        raise DemoAuditBuilderError("reference_head is not one complete current W4 lineage")

    publisher_config = checkpoints.publisher_config
    if type(publisher_config) is not DemoPublisherConfig:
        raise DemoAuditBuilderError("publisher_config must use the exact DemoPublisherConfig type")
    try:
        publisher_config.__post_init__()
        encode_publisher_config(publisher_config)
    except (AttributeError, TypeError, ValueError) as error:
        raise DemoAuditBuilderError("publisher_config failed canonical validation") from error
    candidate_binding = (
        publisher_config.run_id,
        publisher_config.run_seed,
        publisher_config.model_seed,
        publisher_config.subset_count,
        publisher_config.dataset_sha256,
        publisher_config.config_sha256,
        publisher_config.workload_sha256,
        publisher_config.parent_commit_sha256,
        publisher_config.parent_manifest_sha256,
        publisher_config.expected_candidate_commit_sha256,
        publisher_config.expected_candidate_manifest_sha256,
        publisher_config.expected_candidate_logical_state_sha256,
    )
    expected_candidate_binding = (
        expectations.run_id,
        workload.run_seed,
        workload.model_seed,
        len(workload.sample_ids),
        workload.dataset_sha256,
        workload.config_sha256,
        workload.workload_sha256,
        genesis_commit_sha256,
        genesis_manifest_sha256,
        commit_sha256(candidate_commit),
        manifest_sha256(candidate_manifest),
        candidate_manifest.roots.logical_state_sha256,
    )
    if candidate_binding != expected_candidate_binding:
        raise DemoAuditBuilderError("publisher_config does not bind the exact candidate")

    recovery_config = checkpoints.recovery_config
    recovery_observation = checkpoints.recovery_observation
    if type(recovery_config) is not DemoRecoveryConfig or type(recovery_observation) is not (
        FreshRecoveryObservation
    ):
        raise DemoAuditBuilderError("recovery config/observation use invalid exact types")
    try:
        recovery_config.__post_init__()
        recovery_observation.__post_init__()
        recovery_evidence = recovery_observation.evidence
        recovery_evidence.__post_init__()
        encode_recovery_config(recovery_config)
        if encode_recovery_evidence(recovery_evidence) != recovery_observation.stdout:
            raise DemoAuditBuilderError("recovery observation stdout is not exact evidence")
        validate_recovery_evidence(
            recovery_evidence,
            recovery_config,
            recovery_observation.process_pid,
        )
    except DemoAuditBuilderError:
        raise
    except (AttributeError, TypeError, ValueError) as error:
        raise DemoAuditBuilderError(
            "recovery config/observation failed their trusted binding"
        ) from error
    if (
        recovery_config.checkpoint_root != publisher_config.checkpoint_root
        or recovery_config.cache_directory != publisher_config.cache_directory
        or (
            recovery_config.run_id,
            recovery_config.run_seed,
            recovery_config.model_seed,
            recovery_config.subset_count,
            recovery_config.dataset_sha256,
            recovery_config.config_sha256,
            recovery_config.workload_sha256,
            recovery_config.genesis_commit_sha256,
            recovery_config.genesis_manifest_sha256,
        )
        != (
            expectations.run_id,
            workload.run_seed,
            workload.model_seed,
            len(workload.sample_ids),
            workload.dataset_sha256,
            workload.config_sha256,
            workload.workload_sha256,
            genesis_commit_sha256,
            genesis_manifest_sha256,
        )
    ):
        raise DemoAuditBuilderError("recovery config does not bind publisher/workload/genesis")

    barrier = recovery_config.barrier
    candidate_installed = barrier is DemoCrashBarrier.COMMIT_AFTER_RENAME
    expected_reference_generation = 2 if candidate_installed else 1
    expected_reference_step = 3 if candidate_installed else 2
    if (
        reference.manifest.generation != expected_reference_generation
        or reference.manifest.global_step != expected_reference_step
        or len(reference.chain) <= 1
        or reference.chain[1].commit != candidate_commit
        or reference.chain[1].verified_manifest.manifest != candidate_manifest
        or reference.chain[1].verified_manifest.object_state != candidate_state
        or (
            not candidate_installed
            and (
                reference.head.commit != candidate_commit
                or reference.manifest != candidate_manifest
                or reference.object_state != candidate_state
            )
        )
    ):
        raise DemoAuditBuilderError("reference_head does not extend the exact W4 candidate")
    crash = checkpoints.publisher_crash
    if type(crash) is not PublisherCrashEvidence:
        raise DemoAuditBuilderError("publisher_crash must use the exact evidence type")
    try:
        crash.__post_init__()
        all_events = publication_fault_events(candidate)
    except (AttributeError, RuntimeError, TypeError, ValueError) as error:
        raise DemoAuditBuilderError("publisher crash evidence is invalid") from error
    target = barrier.checkpoint_barrier
    target_indices = tuple(
        index for index, event in enumerate(all_events) if event.barrier is target
    )
    if len(target_indices) != 1 or crash.transcript != all_events[: target_indices[0] + 1]:
        raise DemoAuditBuilderError("publisher crash transcript differs from its exact publication")
    if crash.target_barrier is not target:
        raise DemoAuditBuilderError("publisher crash barrier differs from recovery config")

    latest = checkpoints.latest_before_crash
    if type(latest) is not LatestPointer:
        raise DemoAuditBuilderError("latest_before_crash must be an exact LatestPointer")
    try:
        encode_latest(latest)
    except (AttributeError, TypeError, ValueError) as error:
        raise DemoAuditBuilderError("latest_before_crash is invalid") from error
    if (
        latest != genesis.latest
        or latest.generation != 0
        or latest.commit_sha256 != genesis_commit_sha256
        or latest.manifest_sha256 != genesis_manifest_sha256
    ):
        raise DemoAuditBuilderError("LATEST before crash must identify exact genesis")

    recovered = _validated_head(checkpoints.recovered_head, expectations, name="recovered_head")
    expected_selected_commit = (
        commit_sha256(candidate_commit) if candidate_installed else (genesis_commit_sha256)
    )
    expected_selected_manifest = (
        manifest_sha256(candidate_manifest) if candidate_installed else genesis_manifest_sha256
    )
    expected_status = PointerStatus.STALE if candidate_installed else PointerStatus.CURRENT
    selected_state = candidate_state if candidate_installed else genesis.object_state
    selected_manifest = candidate_manifest if candidate_installed else genesis.manifest
    if (
        _head_identity(recovered) != (expected_selected_commit, expected_selected_manifest)
        or recovered.manifest != selected_manifest
        or recovered.object_state != selected_state
        or recovered.pointer_status is not expected_status
        or recovered.latest != latest
        or recovery_evidence.commit_sha256 != expected_selected_commit
        or recovery_evidence.manifest_sha256 != expected_selected_manifest
        or recovery_evidence.logical_state_sha256 != selected_manifest.roots.logical_state_sha256
    ):
        raise DemoAuditBuilderError("fresh recovery artifacts do not identify the selected head")

    reshard, reshard_commit, reshard_state = _validate_publication(
        checkpoints.reshard_publication,
        expectations,
        recovered,
        name="reshard_publication",
    )
    reshard_head = _validated_head(checkpoints.reshard_head, expectations, name="reshard_head")
    _bind_publication_head(
        reshard,
        reshard_commit,
        reshard_state,
        reshard_head,
        name="reshard",
    )
    if (
        reshard.plan.manifest.lineage.operation != "offline_reshard"
        or reshard.plan.manifest.topology.world_size != DEMO_RECOVERY_WORLD_SIZE
        or reshard.plan.manifest.global_step != recovered.manifest.global_step
        or reshard.plan.manifest.data_cursor.cursor != recovered.manifest.data_cursor.cursor
        or reshard.plan.manifest.roots != recovered.manifest.roots
    ):
        raise DemoAuditBuilderError("reshard publication does not preserve selected W4 state")

    final, final_commit, final_state = _validate_publication(
        checkpoints.final_publication,
        expectations,
        reshard_head,
        name="final_publication",
    )
    final_head = _validated_head(checkpoints.final_head, expectations, name="final_head")
    _bind_publication_head(final, final_commit, final_state, final_head, name="final")
    if (
        final.plan.manifest.lineage.operation != "training_checkpoint"
        or final.plan.manifest.topology.world_size != DEMO_RECOVERY_WORLD_SIZE
        or final.plan.manifest.global_step != reshard_head.manifest.global_step + 1
    ):
        raise DemoAuditBuilderError("final publication is not the next W3 training checkpoint")

    clusters = inputs.clusters
    cold_state, cold_workers = _cluster_state_and_workers(
        clusters.w4_cold,
        expectations,
        AuditWorkerGroup.W4_COLD,
        world_size=DEMO_WORLD_SIZE,
    )
    step2_state, step2_workers = _cluster_state_and_workers(
        clusters.w4_step2,
        expectations,
        AuditWorkerGroup.W4_STEP2,
        world_size=DEMO_WORLD_SIZE,
    )
    step3_state, step3_workers = _cluster_state_and_workers(
        clusters.w4_step3,
        expectations,
        AuditWorkerGroup.W4_STEP3,
        world_size=DEMO_WORLD_SIZE,
    )
    recovered_w4_state, recovered_w4_workers = _cluster_state_and_workers(
        clusters.w4_recovered,
        expectations,
        AuditWorkerGroup.W4_RECOVERED,
        world_size=DEMO_WORLD_SIZE,
    )
    continued_state, continued_workers = _cluster_state_and_workers(
        clusters.w3_continuation,
        expectations,
        AuditWorkerGroup.W3_CONTINUATION,
        world_size=DEMO_RECOVERY_WORLD_SIZE,
    )
    _require_state_matches(
        cold_state,
        world_size=DEMO_WORLD_SIZE,
        global_step=genesis.manifest.global_step,
        cursor=genesis.manifest.data_cursor.cursor,
        object_state=genesis.object_state,
        roots=genesis.manifest.roots,
        name="w4_cold",
    )
    _require_state_matches(
        step2_state,
        world_size=DEMO_WORLD_SIZE,
        global_step=candidate_manifest.global_step,
        cursor=candidate_manifest.data_cursor.cursor,
        object_state=candidate_state,
        roots=candidate_manifest.roots,
        name="w4_step2",
    )
    if (
        clusters.w4_step2.initial_logical_root != genesis.manifest.roots.logical_state_sha256
        or clusters.w4_step3.initial_logical_root != candidate_manifest.roots.logical_state_sha256
        or clusters.w4_recovered.initial_logical_root
        != recovered.manifest.roots.logical_state_sha256
        or clusters.w3_continuation.initial_logical_root
        != reshard_head.manifest.roots.logical_state_sha256
    ):
        raise DemoAuditBuilderError(
            "cluster initial logical roots do not follow checkpoint lineage"
        )
    if (
        getattr(step3_state, "global_step", None) != candidate_manifest.global_step + 1
        or getattr(step3_state, "next_cursor", None) != clusters.w4_step3.committed_plan.next_cursor
    ):
        raise DemoAuditBuilderError("w4_step3 is not the exact uninterrupted next step")
    try:
        build_committed_ledger_trace(
            expectations.ledger,
            (
                clusters.w4_cold.committed_plan,
                clusters.w4_step2.committed_plan,
                clusters.w4_step3.committed_plan,
            ),
            expected_final_cursor=clusters.w4_step3.committed_plan.next_cursor,
        )
    except (AttributeError, TypeError, ValueError) as error:
        raise DemoAuditBuilderError(
            "the uninterrupted W4 plans failed trusted ledger reconstruction"
        ) from error
    _require_state_matches(
        recovered_w4_state,
        world_size=DEMO_WORLD_SIZE,
        global_step=reference.manifest.global_step,
        cursor=reference.manifest.data_cursor.cursor,
        object_state=reference.object_state,
        roots=reference.manifest.roots,
        name="w4_recovered",
    )
    _require_state_matches(
        continued_state,
        world_size=DEMO_RECOVERY_WORLD_SIZE,
        global_step=final_head.manifest.global_step,
        cursor=final_head.manifest.data_cursor.cursor,
        object_state=final_head.object_state,
        roots=final_head.manifest.roots,
        name="w3_continuation",
    )

    baseline_plans = (
        (clusters.w4_cold.committed_plan, clusters.w4_step2.committed_plan)
        if not candidate_installed
        else (
            clusters.w4_cold.committed_plan,
            clusters.w4_step2.committed_plan,
            clusters.w4_step3.committed_plan,
        )
    )
    recovered_plans = (
        (clusters.w4_cold.committed_plan, clusters.w4_recovered.committed_plan)
        if not candidate_installed
        else (
            clusters.w4_cold.committed_plan,
            clusters.w4_step2.committed_plan,
            clusters.w4_recovered.committed_plan,
        )
    )
    continuation_plans = (
        (clusters.w4_cold.committed_plan, clusters.w3_continuation.committed_plan)
        if not candidate_installed
        else (
            clusters.w4_cold.committed_plan,
            clusters.w4_step2.committed_plan,
            clusters.w3_continuation.committed_plan,
        )
    )
    paths = inputs.ledger_paths
    if (
        paths.baseline != baseline_plans
        or paths.recovered != recovered_plans
        or paths.continued != continuation_plans
    ):
        raise DemoAuditBuilderError("ledger path tuples do not match the exact crash branch")
    final_cursor = final_head.manifest.data_cursor.cursor
    try:
        baseline_trace = build_committed_ledger_trace(
            expectations.ledger,
            paths.baseline,
            expected_final_cursor=final_cursor,
        )
        recovered_trace = build_committed_ledger_trace(
            expectations.ledger,
            paths.recovered,
            expected_final_cursor=final_cursor,
        )
        continued_trace = build_committed_ledger_trace(
            expectations.ledger,
            paths.continued,
            expected_final_cursor=final_cursor,
        )
    except (AttributeError, TypeError, ValueError) as error:
        raise DemoAuditBuilderError("ledger traces failed trusted plan reconstruction") from error
    if not (
        baseline_trace.sha256 == recovered_trace.sha256 == continued_trace.sha256
        and baseline_trace.committed_batches == final_head.manifest.global_step
    ):
        raise DemoAuditBuilderError("topology-normalized committed ledger traces differ")

    if (
        type(inputs.reference_evaluation) is not EvaluationEvidence
        or type(inputs.recovered_evaluation) is not EvaluationEvidence
    ):
        raise DemoAuditBuilderError("evaluation records must use exact EvaluationEvidence types")
    try:
        encode_evaluation_evidence(inputs.reference_evaluation)
        encode_evaluation_evidence(inputs.recovered_evaluation)
    except (AttributeError, TypeError, ValueError) as error:
        raise DemoAuditBuilderError("evaluation records failed canonical validation") from error
    reference_state = step3_state if candidate_installed else step2_state
    _require_state_matches(
        reference_state,
        world_size=DEMO_WORLD_SIZE,
        global_step=reference.manifest.global_step,
        cursor=reference.manifest.data_cursor.cursor,
        object_state=reference.object_state,
        roots=reference.manifest.roots,
        name="reference_head",
    )
    if _evaluation_state_binding(inputs.reference_evaluation) != _state_evaluation_binding(
        expectations,
        head=reference,
    ):
        raise DemoAuditBuilderError("reference evaluation does not bind its exact W4 checkpoint")
    if _evaluation_state_binding(inputs.recovered_evaluation) != _state_evaluation_binding(
        expectations,
        head=final_head,
    ):
        raise DemoAuditBuilderError("recovered evaluation does not bind the final W3 state")
    try:
        evaluation = audit_evaluation_from_evidence(
            inputs.reference_evaluation,
            inputs.recovered_evaluation,
        )
    except (AuditSchemaError, TypeError, ValueError) as error:
        raise DemoAuditBuilderError("evaluation records cannot form one audit summary") from error

    publisher = crash.status
    processes = AuditProcessEvidence(
        publisher=AuditPublisherExit(
            pid=publisher.pid,
            stderr_sha256=_EMPTY_SHA256,
            stderr_bytes_seen=0,
        ),
        recovery=AuditRecoveryExit(
            pid=recovery_observation.process_pid,
            returncode=recovery_observation.returncode,
            reaped=recovery_observation.reaped,
            evidence_sha256=hashlib.sha256(recovery_observation.stdout).hexdigest(),
            evidence_bytes_seen=len(recovery_observation.stdout),
            evidence_truncated=recovery_observation.stdout_truncated,
            evidence_complete=recovery_observation.stdout_complete,
            stderr_sha256=hashlib.sha256(recovery_observation.stderr).hexdigest(),
            stderr_bytes_seen=len(recovery_observation.stderr),
            stderr_truncated=recovery_observation.stderr_truncated,
            stderr_complete=recovery_observation.stderr_complete,
            output_closed=recovery_observation.output_closed,
        ),
        workers=(
            *cold_workers,
            *step2_workers,
            *step3_workers,
            *recovered_w4_workers,
            *continued_workers,
        ),
    )
    fault = AuditFaultEvidence(
        transcript=crash.transcript,
        transcript_sha256=fault_transcript_sha256(crash.transcript),
        acknowledged_events=crash.acknowledged_events,
        target_index=len(crash.transcript) - 1,
    )
    checkpoint_object_count, checkpoint_bytes = _final_generation_resources(final, final_commit)
    dataset_files = _validate_dataset_files(inputs.dataset_files)
    timings = inputs.invocation.timings
    audit = KillerDemoAudit(
        body=KillerDemoAuditBody(
            contract=AuditContractEvidence(),
            invocation=AuditInvocation(
                invocation_id=inputs.invocation.invocation_id,
                argv_sha256=inputs.invocation.argv_sha256,
                started_at_utc=inputs.invocation.started_at_utc,
                finished_at_utc=inputs.invocation.finished_at_utc,
                model_seed=workload.model_seed,
            ),
            inputs=AuditInputs(
                run_id=expectations.run_id,
                dataset_sha256=workload.dataset_sha256,
                configuration_sha256=workload.config_sha256,
                workload_sha256=workload.workload_sha256,
                model_schema_sha256=expectations.model_spec.sha256,
            ),
            fault=fault,
            processes=processes,
            checkpoints=AuditCheckpointEvidence(
                genesis=_checkpoint_identity(genesis),
                candidate=AuditCheckpointIdentity(
                    generation=candidate_manifest.generation,
                    commit_sha256=commit_sha256(candidate_commit),
                    manifest_sha256=manifest_sha256(candidate_manifest),
                    logical_state_sha256=candidate_manifest.roots.logical_state_sha256,
                    world_size=candidate_manifest.topology.world_size,
                    global_step=candidate_manifest.global_step,
                ),
                reference=_checkpoint_identity(reference),
                candidate_installed=candidate_installed,
                selected=_checkpoint_identity(recovered),
                recovery_source=recovered.pointer_status.value,
                latest_before_crash_commit_sha256=latest.commit_sha256,
                latest_at_recovery_commit_sha256=recovery_evidence.latest_commit_sha256,
                replayed_steps=recovery_evidence.replayed_batches,
                reshard=_checkpoint_identity(reshard_head),
                final=_checkpoint_identity(final_head),
            ),
            ledger=AuditLedgerEvidence(
                baseline_trace_sha256=baseline_trace.sha256,
                recovered_trace_sha256=recovered_trace.sha256,
                continued_trace_sha256=continued_trace.sha256,
                next_cursor_sha256=step_cursor_sha256(
                    epoch=final_cursor.epoch,
                    batch=final_cursor.batch,
                ),
                committed_batches=baseline_trace.committed_batches,
                replayed_batches=recovery_evidence.replayed_batches,
            ),
            states=AuditStates(
                selected_w4=_state_identity(
                    recovered.manifest.roots,
                    world_size=DEMO_WORLD_SIZE,
                ),
                resharded_w3=_state_identity(
                    reshard_head.manifest.roots,
                    world_size=DEMO_RECOVERY_WORLD_SIZE,
                ),
                recovered_w4=_state_identity(
                    recovered_w4_state.roots,
                    world_size=DEMO_WORLD_SIZE,
                ),
                final_w3=_state_identity(
                    final_head.manifest.roots,
                    world_size=DEMO_RECOVERY_WORLD_SIZE,
                ),
            ),
            evaluation=evaluation,
            resources=AuditResources(
                dataset_files=dataset_files,
                checkpoint_object_count=checkpoint_object_count,
                checkpoint_bytes=checkpoint_bytes,
                application_ipc_bytes=sum(
                    worker.sent_frame_bytes + worker.received_frame_bytes
                    for worker in processes.workers
                ),
                timings=AuditTimings(
                    baseline_seconds=timings.baseline_seconds,
                    fault_seconds=timings.fault_seconds,
                    recovery_seconds=timings.recovery_seconds,
                    reshard_seconds=timings.reshard_seconds,
                    continuation_seconds=timings.continuation_seconds,
                ),
                dataset_commit=FASHION_MNIST_COMMIT,
            ),
            environment=_audit_environment(inputs.environment.start),
            result=AuditResult(),
        )
    )
    verify_audit_evaluation_binding(
        audit,
        inputs.reference_evaluation,
        inputs.recovered_evaluation,
    )
    encoded = encode_audit(audit)
    decoded = decode_audit(encoded)
    if decoded != audit or encode_audit(decoded) != encoded:
        raise DemoAuditBuilderError("constructed audit failed canonical round-trip equality")
    return audit


def build_killer_demo_audit(inputs: DemoAuditBuilderInputs) -> KillerDemoAudit:
    """Build one canonical audit from already-observed production artifacts."""

    if type(inputs) is not DemoAuditBuilderInputs:
        raise DemoAuditBuilderError("inputs must use the exact DemoAuditBuilderInputs type")
    try:
        return _build(inputs)
    except DemoAuditBuilderError:
        raise
    except (AttributeError, AuditSchemaError, RuntimeError, TypeError, ValueError) as error:
        raise DemoAuditBuilderError("production artifacts failed audit construction") from error


__all__ = [
    "DEMO_INVOCATION_ARGV_MAX_ARGUMENTS",
    "DEMO_INVOCATION_ARGV_MAX_BYTES",
    "DEMO_INVOCATION_ARGV_SCHEMA",
    "DemoAuditBuilderError",
    "DemoAuditBuilderInputs",
    "DemoCheckpointArtifacts",
    "DemoClusterResults",
    "DemoDatasetFileObservation",
    "DemoEnvironmentObservation",
    "DemoEnvironmentSnapshot",
    "DemoInvocationObservation",
    "DemoLedgerPaths",
    "DemoPhaseTimings",
    "build_killer_demo_audit",
    "invocation_argv_sha256",
]
