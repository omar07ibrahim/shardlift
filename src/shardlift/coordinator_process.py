"""Isolated direct-child entry point for one transactional coordinator step.

The process owns coordinator IPC and deterministic state, but never launches,
signals, waits for, or reaps another process.  Its stdin and stdout are private
supervisor-created pipes carrying only the bounded coordinator lifecycle wire.
"""

from __future__ import annotations

import hmac
import os
import sys
import warnings
from collections.abc import Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from typing import Final, cast

# Importing the runtime reaches PyTorch, which probes for an optional NumPy
# bridge.  ShardLift does not use that bridge and protocol stderr must remain
# deterministic and bounded.
warnings.filterwarnings(
    "ignore",
    message=r"Failed to initialize NumPy: No module named 'numpy'.*",
    category=UserWarning,
    module=r"torch\..*",
)

from shardlift.checkpoint_authority import (  # noqa: E402
    CheckpointExpectations,
    RollbackAnchors,
    VerifiedCheckpointHead,
    validate_verified_checkpoint_head,
)
from shardlift.checkpoint_store import (  # noqa: E402
    CheckpointScanLimits,
    CheckpointStore,
)
from shardlift.coordinator_candidate import (  # noqa: E402
    PreparedCandidateExpectations,
    encode_prepared_candidate,
    prepared_candidate_sha256,
)
from shardlift.coordinator_evidence import (  # noqa: E402
    MAX_CHANNEL_EVIDENCE_BYTES,
    ChannelEvidenceContext,
    ChannelEvidenceExpectations,
    StepChannelByteEvidence,
    accepted_local_step_coordinator_evidence_sha256,
    channel_evidence_sha256,
    decode_channel_evidence,
    encode_local_step_coordinator_evidence,
    expected_accepted_worker_evidence_sha256,
)
from shardlift.coordinator_io import (  # noqa: E402
    CoordinatorPipeReader,
    CoordinatorPipeWriter,
)
from shardlift.coordinator_wire import (  # noqa: E402
    MAX_COORDINATOR_CANDIDATE_BYTES,
    MAX_COORDINATOR_CONFIG_BYTES,
    ChannelEvidenceLifecyclePayload,
    CommitGoLifecyclePayload,
    CommittedLifecyclePayload,
    CoordinatorLifecycleFrame,
    CoordinatorLifecycleKind,
    CoordinatorLifecyclePayload,
    CoordinatorProcessConfig,
    DoneLifecyclePayload,
    PreparedResultLifecyclePayload,
    ReadyLifecyclePayload,
    RosterLifecyclePayload,
    WorkerRosterEntry,
    WorkersAcceptedLifecyclePayload,
    decode_coordinator_config,
    lifecycle_kind_sequence,
)
from shardlift.distributed_step import (  # noqa: E402
    ChannelByteDelta,
    DistributedStepResult,
    PreparedStepCandidate,
)
from shardlift.fashion_mnist import (  # noqa: E402
    FashionMNISTDataset,
    load_fashion_mnist,
)
from shardlift.ledger import DataLedger, LedgerCursor  # noqa: E402
from shardlift.local_cluster import (  # noqa: E402
    LocalCoordinatorAdvertisement,
    LocalStepCoordinator,
    LocalStepCoordinatorEvidence,
    ParentStateSnapshot,
)
from shardlift.messages import step_cursor_sha256  # noqa: E402
from shardlift.model_spec import ModelSpec  # noqa: E402
from shardlift.protocol import SessionFence  # noqa: E402
from shardlift.state_roots import ChunkPayload  # noqa: E402
from shardlift.step_faults import (  # noqa: E402
    StepFaultControl,
    StepFaultEmitter,
    StepFaultRole,
)
from shardlift.tensor_runtime import (  # noqa: E402
    FashionMLP,
    TensorRegistry,
    configure_deterministic_torch,
    logical_run_state_root,
    model_state_root_from_chunks,
    optimizer_state_root,
)
from shardlift.transport import PeerCredentials  # noqa: E402
from shardlift.workload import FashionMNISTWorkload  # noqa: E402

EXIT_SUCCESS: Final = 0
EXIT_RUNTIME_FAILURE: Final = 1
EXIT_USAGE_ERROR: Final = 2
MAX_STDERR_BYTES: Final = 512

_CONFIG_OPTION: Final = "--coordinator-config-hex"
_STEP_FAULT_OPTION: Final = "--step-fault-control-fd"
_MAX_CONFIG_HEX_CHARACTERS: Final = 2 * MAX_COORDINATOR_CONFIG_BYTES
_MAX_CONTROL_FILE_DESCRIPTOR: Final = (1 << 31) - 1
_LOWER_HEX: Final = frozenset("0123456789abcdef")


class CoordinatorProcessUsageError(ValueError):
    """The isolated coordinator invocation violates its closed grammar."""


class CoordinatorProcessError(RuntimeError):
    """The coordinator could not complete its exact child lifecycle."""


class CoordinatorProcessIdentityError(CoordinatorProcessError):
    """The live process is not the configured direct supervisor child."""


class CoordinatorProcessProtocolError(CoordinatorProcessError):
    """The supervisor lifecycle stream or local result is inconsistent."""


class CoordinatorProcessRecoveryError(CoordinatorProcessError):
    """Durable recovery did not reproduce the configured exact head."""


@dataclass(frozen=True, slots=True)
class _Invocation:
    config_hex: str
    step_fault_fd: int | None


@dataclass(frozen=True, slots=True)
class _ProcessIdentity:
    pid: int
    uid: int
    gid: int


@dataclass(frozen=True, slots=True)
class _RecoveryIdentity:
    generation: int
    global_step: int
    commit_sha256: str
    manifest_sha256: str
    logical_state_sha256: str
    run_id: str
    config_sha256: str
    dataset_sha256: str
    model_schema_sha256: str
    world_size: int
    cursor: LedgerCursor
    chain_commit_sha256s: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class _PreparedCoordinator:
    coordinator: LocalStepCoordinator
    ready: ReadyLifecyclePayload
    candidate_expectations: PreparedCandidateExpectations


def _decimal_file_descriptor(raw: str) -> int:
    if raw and raw.isascii() and raw.isdecimal() and raw[0] != "0":
        if len(raw) <= len(str(_MAX_CONTROL_FILE_DESCRIPTOR)):
            value = int(raw)
            if 3 <= value <= _MAX_CONTROL_FILE_DESCRIPTOR:
                return value
    raise CoordinatorProcessUsageError(
        "step fault control fd must use canonical bounded decimal spelling"
    )


def _closed_invocation(argv: Sequence[str] | None) -> _Invocation:
    selected: object = sys.argv[1:] if argv is None else argv
    if isinstance(selected, (str, bytes, bytearray)) or not isinstance(selected, Sequence):
        raise CoordinatorProcessUsageError("coordinator arguments must be a sequence")
    arguments = list(selected)
    if any(type(argument) is not str for argument in arguments):
        raise CoordinatorProcessUsageError("coordinator arguments must be exact strings")
    if len(arguments) not in (2, 4):
        raise CoordinatorProcessUsageError("coordinator invocation has the wrong arity")
    if arguments[0] != _CONFIG_OPTION:
        raise CoordinatorProcessUsageError("coordinator config option is missing or reordered")
    if any("\x00" in argument for argument in arguments):
        raise CoordinatorProcessUsageError("coordinator arguments must not contain NUL")
    control_fd: int | None = None
    if len(arguments) == 4:
        if arguments[2] != _STEP_FAULT_OPTION:
            raise CoordinatorProcessUsageError("step fault control option is missing or reordered")
        control_fd = _decimal_file_descriptor(arguments[3])
    return _Invocation(config_hex=arguments[1], step_fault_fd=control_fd)


def _decode_config_hex(encoded_hex: str) -> CoordinatorProcessConfig:
    if (
        type(encoded_hex) is not str
        or not encoded_hex
        or len(encoded_hex) > _MAX_CONFIG_HEX_CHARACTERS
        or len(encoded_hex) % 2 != 0
        or any(character not in _LOWER_HEX for character in encoded_hex)
    ):
        raise CoordinatorProcessUsageError(
            "coordinator config must be bounded lowercase hexadecimal"
        )
    try:
        return decode_coordinator_config(bytes.fromhex(encoded_hex))
    except (TypeError, ValueError) as error:
        raise CoordinatorProcessUsageError("coordinator config is invalid") from error


def _close_raw_fd(file_descriptor: int) -> None:
    try:
        os.close(file_descriptor)
    except BaseException:
        pass


def _emit_stderr(message: str) -> None:
    encoded = ("shardlift-coordinator: " + message + "\n").encode(
        "utf-8",
        errors="replace",
    )
    if len(encoded) > MAX_STDERR_BYTES:
        encoded = encoded[: MAX_STDERR_BYTES - 1]
        encoded = encoded.decode("utf-8", errors="ignore").encode("utf-8") + b"\n"
    try:
        sys.stderr.write(encoded.decode("utf-8", errors="strict"))
    except BaseException:
        pass


def _live_identity(config: CoordinatorProcessConfig) -> _ProcessIdentity:
    try:
        pid = os.getpid()
        parent_pid = os.getppid()
        uid = os.geteuid()
        gid = os.getegid()
    except BaseException as error:
        raise CoordinatorProcessIdentityError("cannot inspect coordinator identity") from error
    observed = (pid, parent_pid, uid, gid)
    if any(type(value) is not int or value < 0 for value in observed) or pid < 1:
        raise CoordinatorProcessIdentityError("coordinator identity is outside kernel bounds")
    expected = (config.supervisor_pid, config.supervisor_uid, config.supervisor_gid)
    if (parent_pid, uid, gid) != expected or pid == config.supervisor_pid:
        raise CoordinatorProcessIdentityError(
            "coordinator is not the configured direct supervisor child"
        )
    return _ProcessIdentity(pid=pid, uid=uid, gid=gid)


def _require_live_identity(
    config: CoordinatorProcessConfig,
    expected: _ProcessIdentity,
) -> None:
    if _live_identity(config) != expected:
        raise CoordinatorProcessIdentityError("coordinator identity changed during execution")


def _load_exact_workload(config: CoordinatorProcessConfig) -> FashionMNISTWorkload:
    try:
        dataset = load_fashion_mnist(config.cache_directory)
    except Exception as error:
        raise CoordinatorProcessError("pinned Fashion-MNIST load failed") from error
    if type(dataset) is not FashionMNISTDataset:
        raise CoordinatorProcessError("dataset loader returned a non-exact value")
    if config.subset_count > dataset.train.count:
        raise CoordinatorProcessError("configured subset exceeds the pinned train split")
    try:
        workload = FashionMNISTWorkload(
            dataset.train,
            tuple(range(config.subset_count)),
            run_seed=config.run_seed,
            model_seed=config.model_seed,
            source_commit=dataset.source_commit,
        )
    except (TypeError, ValueError) as error:
        raise CoordinatorProcessError("pinned workload construction failed") from error
    observed = (
        workload.dataset_sha256,
        workload.config_sha256,
        workload.workload_sha256,
    )
    expected = (
        config.dataset_sha256,
        config.config_sha256,
        config.workload_sha256,
    )
    if not all(
        hmac.compare_digest(actual, wanted)
        for actual, wanted in zip(observed, expected, strict=True)
    ):
        raise CoordinatorProcessError("reconstructed workload identity differs from config")
    return workload


def _ledger_for_workload(workload: FashionMNISTWorkload) -> DataLedger:
    try:
        return DataLedger(
            tuple(workload.sample_ids),
            run_seed=workload.run_seed,
            config_sha256=workload.config_sha256,
            dataset_sha256=workload.dataset_sha256,
        )
    except (TypeError, ValueError) as error:
        raise CoordinatorProcessError("workload ledger reconstruction failed") from error


def _recovery_identity(head: VerifiedCheckpointHead) -> _RecoveryIdentity:
    if type(head) is not VerifiedCheckpointHead:
        raise CoordinatorProcessRecoveryError("recovery did not return an exact verified head")
    try:
        manifest = head.manifest
        return _RecoveryIdentity(
            generation=manifest.generation,
            global_step=manifest.global_step,
            commit_sha256=head.head.commit_sha256,
            manifest_sha256=head.head.verified_manifest.manifest_sha256,
            logical_state_sha256=manifest.roots.logical_state_sha256,
            run_id=manifest.run_id,
            config_sha256=manifest.config_sha256,
            dataset_sha256=manifest.dataset_sha256,
            model_schema_sha256=manifest.model_schema_sha256,
            world_size=manifest.topology.world_size,
            cursor=LedgerCursor(
                epoch=manifest.data_cursor.cursor.epoch,
                batch=manifest.data_cursor.cursor.batch,
            ),
            chain_commit_sha256s=tuple(node.commit_sha256 for node in head.chain),
        )
    except (AttributeError, TypeError, ValueError) as error:
        raise CoordinatorProcessRecoveryError(
            "verified recovery head cannot be snapshotted"
        ) from error


def _validate_recovery_identity(
    observed: _RecoveryIdentity,
    config: CoordinatorProcessConfig,
    ledger: DataLedger,
) -> None:
    source = config.recovery
    if source is None:
        raise CoordinatorProcessRecoveryError("recovery identity has no configured source")
    batches = ledger.batches_per_epoch
    expected_cursor = LedgerCursor(
        epoch=source.expected_global_step // batches,
        batch=source.expected_global_step % batches,
    )
    expected = (
        source.expected_generation,
        source.expected_global_step,
        source.expected_commit_sha256,
        source.expected_manifest_sha256,
        source.expected_logical_state_sha256,
        config.run_id,
        config.config_sha256,
        config.dataset_sha256,
        ModelSpec().sha256,
        config.world_size,
        expected_cursor,
    )
    actual = (
        observed.generation,
        observed.global_step,
        observed.commit_sha256,
        observed.manifest_sha256,
        observed.logical_state_sha256,
        observed.run_id,
        observed.config_sha256,
        observed.dataset_sha256,
        observed.model_schema_sha256,
        observed.world_size,
        observed.cursor,
    )
    if actual != expected:
        raise CoordinatorProcessRecoveryError(
            "verified recovery head differs from the configured exact identity"
        )
    if source.required_ancestor_commit_sha256 not in observed.chain_commit_sha256s:
        raise CoordinatorProcessRecoveryError("verified recovery chain omits the required ancestor")


def _recover_exact_head(
    config: CoordinatorProcessConfig,
    workload: FashionMNISTWorkload,
    ledger: DataLedger,
) -> VerifiedCheckpointHead | None:
    source = config.recovery
    if source is None:
        return None
    expectations = CheckpointExpectations(
        run_id=config.run_id,
        config_sha256=workload.config_sha256,
        dataset_sha256=workload.dataset_sha256,
        ledger=ledger,
        model_spec=workload.model_spec,
        optimizer=workload.adamw,
    )
    anchors = RollbackAnchors(
        minimum_generation=source.minimum_generation,
        required_ancestor_commit_sha256=source.required_ancestor_commit_sha256,
    )
    try:
        with CheckpointStore.open(source.checkpoint_root) as store:
            recovered = store.recover(
                expectations,
                limits=CheckpointScanLimits(),
                anchors=anchors,
                lock_timeout_seconds=config.timeout_seconds,
            )
        if type(recovered) is not VerifiedCheckpointHead:
            raise CoordinatorProcessRecoveryError("checkpoint source has no exact verified head")
        recovered = validate_verified_checkpoint_head(recovered, expectations)
    except Exception as error:
        raise CoordinatorProcessRecoveryError("checkpoint recovery failed") from error
    _validate_recovery_identity(_recovery_identity(recovered), config, ledger)
    return recovered


def _cold_prior_state(
    *,
    run_id: str,
    workload: FashionMNISTWorkload,
) -> tuple[TensorRegistry, ParentStateSnapshot]:
    try:
        configure_deterministic_torch(workload.model_seed)
        model = FashionMLP(seed=workload.model_seed)
        registry = TensorRegistry.from_model(model, model_spec=workload.model_spec)
        states = registry.initialize_owned_state(model, world_size=1, rank=0)
        model_chunks = tuple(
            ChunkPayload(chunk_id=state.chunk_id, payload=state.parameter) for state in states
        )
        model_root = model_state_root_from_chunks(model_chunks, registry)
        optimizer_root = optimizer_state_root(states, registry, workload.adamw)
        cursor = LedgerCursor(epoch=0, batch=0)
        logical_root = logical_run_state_root(
            run_id=run_id,
            config_sha256=workload.config_sha256,
            dataset_sha256=workload.dataset_sha256,
            model_schema_sha256=registry.model_schema_sha256,
            global_step=0,
            next_cursor_sha256=step_cursor_sha256(
                epoch=cursor.epoch,
                batch=cursor.batch,
            ),
            model_root=model_root,
            optimizer_root=optimizer_root,
        )
        return registry, ParentStateSnapshot(
            global_step=0,
            cursor=cursor,
            states=states,
            model_chunks=model_chunks,
            logical_root=logical_root,
        )
    except (AttributeError, RuntimeError, TypeError, ValueError) as error:
        raise CoordinatorProcessProtocolError(
            "trusted cold prior state cannot be rederived"
        ) from error


def _ready_from_advertisement(
    config: CoordinatorProcessConfig,
    identity: _ProcessIdentity,
    workload: FashionMNISTWorkload,
    advertisement: LocalCoordinatorAdvertisement,
) -> ReadyLifecyclePayload:
    if type(advertisement) is not LocalCoordinatorAdvertisement:
        raise CoordinatorProcessProtocolError("coordinator advertisement has the wrong type")
    if (
        type(advertisement.fence) is not SessionFence
        or type(advertisement.registry) is not TensorRegistry
        or type(advertisement.prior_state) is not ParentStateSnapshot
    ):
        raise CoordinatorProcessProtocolError(
            "coordinator advertisement contains non-exact authority values"
        )
    expected_fence = SessionFence(
        run_id=config.run_id,
        session_id=config.session_id,
        membership_epoch=config.membership_epoch,
        world_size=config.world_size,
    )
    expected_socket = os.fspath(config.runtime_directory / f"{config.session_id}.sock")
    if (
        advertisement.coordinator_pid != identity.pid
        or advertisement.coordinator_uid != identity.uid
        or advertisement.coordinator_gid != identity.gid
        or advertisement.fence != expected_fence
        or advertisement.socket_path != expected_socket
        or advertisement.registry.model_schema_sha256 != ModelSpec().sha256
        or advertisement.restore_required != (config.recovery is not None)
    ):
        raise CoordinatorProcessProtocolError(
            "coordinator advertisement differs from trusted process config"
        )
    prior = advertisement.prior_state
    if config.recovery is None:
        expected_registry, expected_prior = _cold_prior_state(
            run_id=config.run_id,
            workload=workload,
        )
        if advertisement.registry != expected_registry or prior != expected_prior:
            raise CoordinatorProcessProtocolError(
                "coordinator cold prior differs from trusted model-seed genesis"
            )
        expected_cursor = expected_prior.cursor
        expected_step = expected_prior.global_step
        expected_root = expected_prior.logical_root
    else:
        source = config.recovery
        ledger = _ledger_for_workload(workload)
        expected_cursor = LedgerCursor(
            epoch=source.expected_global_step // ledger.batches_per_epoch,
            batch=source.expected_global_step % ledger.batches_per_epoch,
        )
        expected_step = source.expected_global_step
        expected_root = source.expected_logical_state_sha256
    if (
        prior.global_step != expected_step
        or prior.cursor != expected_cursor
        or not hmac.compare_digest(prior.logical_root, expected_root)
    ):
        raise CoordinatorProcessProtocolError(
            "coordinator prior state differs from trusted cold or recovery authority"
        )
    return ReadyLifecyclePayload(
        coordinator_pid=identity.pid,
        coordinator_uid=identity.uid,
        coordinator_gid=identity.gid,
        run_id=config.run_id,
        session_id=config.session_id,
        membership_epoch=config.membership_epoch,
        world_size=config.world_size,
        socket_path=advertisement.socket_path,
        socket_device=advertisement.socket_device,
        socket_inode=advertisement.socket_inode,
        model_schema_sha256=advertisement.registry.model_schema_sha256,
        prior_global_step=prior.global_step,
        prior_cursor_epoch=prior.cursor.epoch,
        prior_cursor_batch=prior.cursor.batch,
        prior_logical_state_sha256=prior.logical_root,
        restore_required=advertisement.restore_required,
    )


def _prepare_coordinator(
    config: CoordinatorProcessConfig,
    identity: _ProcessIdentity,
) -> _PreparedCoordinator:
    _require_live_identity(config, identity)
    workload = _load_exact_workload(config)
    ledger = _ledger_for_workload(workload)
    _require_live_identity(config, identity)
    recovery_head = _recover_exact_head(config, workload, ledger)
    _require_live_identity(config, identity)
    coordinator = LocalStepCoordinator(
        workload,
        world_size=config.world_size,
        runtime_directory=config.runtime_directory,
        run_id=config.run_id,
        session_id=config.session_id,
        membership_epoch=config.membership_epoch,
        timeout_seconds=config.timeout_seconds,
        recovery_head=recovery_head,
    )
    try:
        advertisement = coordinator.bind()
        _require_live_identity(config, identity)
        ready = _ready_from_advertisement(
            config,
            identity,
            workload,
            advertisement,
        )
        expectations = PreparedCandidateExpectations(
            coordinator_pid=identity.pid,
            run_id=config.run_id,
            session_id=config.session_id,
            membership_epoch=config.membership_epoch,
            world_size=config.world_size,
            config_sha256=workload.config_sha256,
            dataset_sha256=workload.dataset_sha256,
            prior_global_step=advertisement.prior_state.global_step,
            prior_cursor=advertisement.prior_state.cursor,
            prior_logical_root=advertisement.prior_state.logical_root,
            ledger=ledger,
            registry=advertisement.registry.state_root_registry,
            hyperparameters=workload.adamw,
        )
        return _PreparedCoordinator(
            coordinator=coordinator,
            ready=ready,
            candidate_expectations=expectations,
        )
    except BaseException:
        try:
            coordinator.close()
        except BaseException:
            pass
        raise


def _frame(
    kind: CoordinatorLifecycleKind,
    payload: CoordinatorLifecyclePayload,
) -> CoordinatorLifecycleFrame:
    return CoordinatorLifecycleFrame(
        kind=kind,
        sequence=lifecycle_kind_sequence(kind),
        payload=payload,
    )


def _require_fence(
    payload: RosterLifecyclePayload | CommitGoLifecyclePayload,
    config: CoordinatorProcessConfig,
) -> None:
    observed = (
        payload.run_id,
        payload.session_id,
        payload.membership_epoch,
        payload.world_size,
    )
    expected = (
        config.run_id,
        config.session_id,
        config.membership_epoch,
        config.world_size,
    )
    if observed != expected:
        raise CoordinatorProcessProtocolError(
            "supervisor lifecycle frame changed the configured session fence"
        )


def _receive_roster(
    reader: CoordinatorPipeReader,
    config: CoordinatorProcessConfig,
    identity: _ProcessIdentity,
) -> RosterLifecyclePayload:
    frame = reader.recv_lifecycle()
    _require_live_identity(config, identity)
    if frame.kind is not CoordinatorLifecycleKind.ROSTER:
        raise CoordinatorProcessProtocolError("expected ROSTER after READY")
    payload = cast(RosterLifecyclePayload, frame.payload)
    _require_fence(payload, config)
    forbidden_pids = {identity.pid, config.supervisor_pid}
    if any(worker.pid in forbidden_pids for worker in payload.workers):
        raise CoordinatorProcessProtocolError(
            "worker roster aliases the coordinator or supervisor PID"
        )
    return payload


def _peer_roster(
    workers: tuple[WorkerRosterEntry, ...],
) -> dict[int, PeerCredentials]:
    return {
        worker.rank: PeerCredentials(
            pid=worker.pid,
            uid=worker.uid,
            gid=worker.gid,
        )
        for worker in workers
    }


def _accepted_evidence_adapter(
    evidence: LocalStepCoordinatorEvidence,
    context: ChannelEvidenceContext,
) -> str:
    observed = accepted_local_step_coordinator_evidence_sha256(evidence, context)
    expected = expected_accepted_worker_evidence_sha256(context)
    if not hmac.compare_digest(observed, expected):
        raise CoordinatorProcessProtocolError(
            "local accepted-worker evidence differs from trusted READY and ROSTER"
        )
    return observed


def _encode_candidate_adapter(
    candidate: PreparedStepCandidate,
    expectations: PreparedCandidateExpectations,
) -> tuple[bytes, str]:
    encoded = encode_prepared_candidate(candidate, expectations)
    return encoded, prepared_candidate_sha256(encoded)


def _encode_final_evidence_adapter(
    evidence: LocalStepCoordinatorEvidence,
    *,
    context: ChannelEvidenceContext,
    candidate_sha256: str,
    accepted_evidence_sha256: str,
    step_channel_bytes: tuple[ChannelByteDelta, ...],
) -> tuple[bytes, str, bool]:
    expectations = ChannelEvidenceExpectations(
        context=context,
        candidate_sha256=candidate_sha256,
        accepted_evidence_sha256=accepted_evidence_sha256,
    )
    detached_step_channel_bytes = _step_channel_bytes_adapter(
        step_channel_bytes,
        world_size=context.world_size,
    )
    encoded = encode_local_step_coordinator_evidence(
        evidence,
        expectations,
        step_channel_bytes=detached_step_channel_bytes,
    )
    digest = channel_evidence_sha256(encoded)
    decoded = decode_channel_evidence(encoded, expectations)
    snapshot = decoded.snapshot
    complete_step_channel_bytes = len(decoded.step_channel_bytes) == context.world_size and all(
        type(item.sent_frame_bytes) is int
        and item.sent_frame_bytes > 0
        and type(item.received_frame_bytes) is int
        and item.received_frame_bytes > 0
        for item in decoded.step_channel_bytes
    )
    clean = (
        snapshot.acceptance_complete
        and snapshot.cleanup_complete
        and not snapshot.cleanup_errors
        and not snapshot.cleanup_errors_truncated
        and complete_step_channel_bytes
    )
    return encoded, digest, clean


def _step_channel_bytes_adapter(
    value: object,
    *,
    world_size: int,
) -> tuple[StepChannelByteEvidence, ...]:
    if type(value) is not tuple or len(value) != world_size:
        raise CoordinatorProcessProtocolError(
            "committed step byte evidence must cover the exact worker topology"
        )
    detached: list[StepChannelByteEvidence] = []
    for rank, item in enumerate(value):
        if type(item) is not ChannelByteDelta:
            raise CoordinatorProcessProtocolError(
                "committed step byte evidence must contain exact ChannelByteDelta values"
            )
        if type(item.rank) is not int or item.rank != rank:
            raise CoordinatorProcessProtocolError(
                "committed step byte evidence must be in canonical rank order"
            )
        for name, counter in (
            ("sent", item.sent_frame_bytes),
            ("received", item.received_frame_bytes),
        ):
            if counter is not None and type(counter) is not int:
                raise CoordinatorProcessProtocolError(
                    f"committed step {name} byte delta must be an exact integer or None"
                )
        try:
            detached.append(
                StepChannelByteEvidence(
                    rank=item.rank,
                    sent_frame_bytes=item.sent_frame_bytes,
                    received_frame_bytes=item.received_frame_bytes,
                )
            )
        except (TypeError, ValueError) as error:
            raise CoordinatorProcessProtocolError(
                "committed step byte evidence is invalid"
            ) from error
    return tuple(detached)


def _unavailable_step_channel_bytes(
    world_size: int,
) -> tuple[ChannelByteDelta, ...]:
    return tuple(
        ChannelByteDelta(
            rank=rank,
            sent_frame_bytes=None,
            received_frame_bytes=None,
        )
        for rank in range(world_size)
    )


def _encode_result_candidate_adapter(
    result: DistributedStepResult,
    expectations: PreparedCandidateExpectations,
) -> bytes:
    candidate = PreparedStepCandidate(
        global_step=result.global_step,
        next_cursor=result.next_cursor,
        states=result.states,
        model_root=result.model_root,
        optimizer_root=result.optimizer_root,
        training_root=result.training_root,
        logical_root=result.logical_root,
    )
    return encode_prepared_candidate(candidate, expectations)


class _CommitHandshake:
    __slots__ = (
        "_candidate_sha256",
        "_candidate_wire",
        "_committed_sent",
        "_config",
        "_expectations",
        "_go_accepted",
        "_identity",
        "_reader",
        "_writer",
    )

    def __init__(
        self,
        *,
        config: CoordinatorProcessConfig,
        identity: _ProcessIdentity,
        expectations: PreparedCandidateExpectations,
        reader: CoordinatorPipeReader,
        writer: CoordinatorPipeWriter,
    ) -> None:
        self._config = config
        self._identity = identity
        self._expectations = expectations
        self._reader = reader
        self._writer = writer
        self._candidate_wire: bytes | None = None
        self._candidate_sha256: str | None = None
        self._go_accepted = False
        self._committed_sent = False

    @property
    def candidate_sha256(self) -> str:
        if self._candidate_sha256 is None:
            raise CoordinatorProcessProtocolError("prepared candidate is unavailable")
        return self._candidate_sha256

    @property
    def committed_sent(self) -> bool:
        return self._committed_sent

    def on_prepared(self, candidate: PreparedStepCandidate) -> None:
        if self._candidate_wire is not None or self._candidate_sha256 is not None:
            raise CoordinatorProcessProtocolError("coordinator prepared more than one candidate")
        _require_live_identity(self._config, self._identity)
        encoded, digest = _encode_candidate_adapter(candidate, self._expectations)
        if not encoded or len(encoded) > MAX_COORDINATOR_CANDIDATE_BYTES:
            raise CoordinatorProcessProtocolError("prepared candidate exceeds its wire budget")
        self._candidate_wire = encoded
        self._candidate_sha256 = digest
        self._writer.send_lifecycle(
            _frame(
                CoordinatorLifecycleKind.PREPARED_RESULT,
                PreparedResultLifecyclePayload(
                    coordinator_pid=self._identity.pid,
                    run_id=self._config.run_id,
                    session_id=self._config.session_id,
                    membership_epoch=self._config.membership_epoch,
                    world_size=self._config.world_size,
                    candidate_sha256=digest,
                    candidate_bytes=len(encoded),
                ),
            )
        )
        self._writer.send_blob(encoded, max_bytes=MAX_COORDINATOR_CANDIDATE_BYTES)
        frame = self._reader.recv_lifecycle()
        if frame.kind is not CoordinatorLifecycleKind.COMMIT_GO:
            raise CoordinatorProcessProtocolError(
                "expected COMMIT_GO after the prepared candidate blob"
            )
        payload = cast(CommitGoLifecyclePayload, frame.payload)
        _require_fence(payload, self._config)
        if not hmac.compare_digest(payload.candidate_sha256, digest):
            raise CoordinatorProcessProtocolError(
                "COMMIT_GO does not authorize the exact prepared candidate"
            )
        _require_live_identity(self._config, self._identity)
        self._go_accepted = True

    def on_commit(self, result: DistributedStepResult) -> None:
        candidate_wire = self._candidate_wire
        digest = self._candidate_sha256
        if (
            not self._go_accepted
            or candidate_wire is None
            or digest is None
            or self._committed_sent
        ):
            raise CoordinatorProcessProtocolError(
                "commit callback occurred outside one authorized candidate"
            )
        try:
            result_wire = _encode_result_candidate_adapter(result, self._expectations)
        except Exception as error:
            raise CoordinatorProcessProtocolError(
                "committed result cannot be encoded as the authorized candidate"
            ) from error
        if not hmac.compare_digest(candidate_wire, result_wire):
            raise CoordinatorProcessProtocolError(
                "committed result differs from the authorized candidate"
            )
        _require_live_identity(self._config, self._identity)
        self._writer.send_lifecycle(
            _frame(
                CoordinatorLifecycleKind.COMMITTED,
                CommittedLifecyclePayload(
                    coordinator_pid=self._identity.pid,
                    run_id=self._config.run_id,
                    session_id=self._config.session_id,
                    membership_epoch=self._config.membership_epoch,
                    world_size=self._config.world_size,
                    candidate_sha256=digest,
                ),
            )
        )
        self._committed_sent = True


def _coordinator_fault_emitter(
    config: CoordinatorProcessConfig,
    control: StepFaultControl | None,
) -> StepFaultEmitter | None:
    if control is None:
        return None
    return StepFaultEmitter(
        run_id=config.run_id,
        session_id=config.session_id,
        membership_epoch=config.membership_epoch,
        world_size=config.world_size,
        role=StepFaultRole.COORDINATOR,
        rank=None,
        callback=control,
    )


def _drive_lifecycle(
    config: CoordinatorProcessConfig,
    identity: _ProcessIdentity,
    prepared: _PreparedCoordinator,
    reader: CoordinatorPipeReader,
    writer: CoordinatorPipeWriter,
    *,
    step_fault_control: StepFaultControl | None,
) -> None:
    coordinator = prepared.coordinator
    final_evidence: LocalStepCoordinatorEvidence | None = None
    try:
        _require_live_identity(config, identity)
        writer.send_lifecycle(_frame(CoordinatorLifecycleKind.READY, prepared.ready))
        roster = _receive_roster(reader, config, identity)
        _require_live_identity(config, identity)
        context = ChannelEvidenceContext(
            ready=prepared.ready,
            roster=roster,
        )
        channels = coordinator.accept_roster(_peer_roster(roster.workers))
        _require_live_identity(config, identity)
        accepted_sha256 = _accepted_evidence_adapter(coordinator.evidence(), context)
        writer.send_lifecycle(
            _frame(
                CoordinatorLifecycleKind.WORKERS_ACCEPTED,
                WorkersAcceptedLifecyclePayload(
                    coordinator_pid=identity.pid,
                    run_id=config.run_id,
                    session_id=config.session_id,
                    membership_epoch=config.membership_epoch,
                    world_size=config.world_size,
                    roster_sha256=roster.roster_sha256,
                    accepted_evidence_sha256=accepted_sha256,
                ),
            )
        )
        handshake = _CommitHandshake(
            config=config,
            identity=identity,
            expectations=prepared.candidate_expectations,
            reader=reader,
            writer=writer,
        )
        result: DistributedStepResult | None = None
        step_channel_bytes = _unavailable_step_channel_bytes(config.world_size)
        postcommit_error: BaseException | None = None
        try:
            result = coordinator.run_step(
                channels,
                on_prepared=handshake.on_prepared,
                on_commit=handshake.on_commit,
                step_fault_emitter=_coordinator_fault_emitter(config, step_fault_control),
            )
        except BaseException as error:
            if not handshake.committed_sent:
                raise
            postcommit_error = error
        if not handshake.committed_sent:
            raise CoordinatorProcessProtocolError(
                "distributed step returned without a COMMITTED lifecycle frame"
            )

        if postcommit_error is None:
            if result is None:
                postcommit_error = CoordinatorProcessProtocolError(
                    "distributed step returned no committed result"
                )
            else:
                step_channel_bytes = result.channel_bytes
                try:
                    _require_live_identity(config, identity)
                    coordinator.shutdown(channels, step=result.global_step)
                except BaseException as error:
                    postcommit_error = error
        try:
            final_evidence = coordinator.close()
            encoded_evidence, evidence_digest, clean = _encode_final_evidence_adapter(
                final_evidence,
                context=context,
                candidate_sha256=handshake.candidate_sha256,
                accepted_evidence_sha256=accepted_sha256,
                step_channel_bytes=step_channel_bytes,
            )
            writer.send_lifecycle(
                _frame(
                    CoordinatorLifecycleKind.CHANNEL_EVIDENCE,
                    ChannelEvidenceLifecyclePayload(
                        coordinator_pid=identity.pid,
                        run_id=config.run_id,
                        session_id=config.session_id,
                        membership_epoch=config.membership_epoch,
                        world_size=config.world_size,
                        candidate_sha256=handshake.candidate_sha256,
                        roster_sha256=roster.roster_sha256,
                        accepted_evidence_sha256=accepted_sha256,
                        channel_evidence_sha256=evidence_digest,
                        channel_evidence_bytes=len(encoded_evidence),
                    ),
                )
            )
            writer.send_blob(encoded_evidence, max_bytes=MAX_CHANNEL_EVIDENCE_BYTES)
        except BaseException:
            if postcommit_error is not None:
                raise postcommit_error from None
            raise
        if postcommit_error is not None:
            raise postcommit_error
        if not clean:
            raise CoordinatorProcessError("postcommit shutdown or cleanup is incomplete") from (
                None
            )
        _require_live_identity(config, identity)
        writer.send_lifecycle(
            _frame(
                CoordinatorLifecycleKind.DONE,
                DoneLifecyclePayload(
                    coordinator_pid=identity.pid,
                    run_id=config.run_id,
                    session_id=config.session_id,
                    membership_epoch=config.membership_epoch,
                    world_size=config.world_size,
                    candidate_sha256=handshake.candidate_sha256,
                ),
            )
        )
    finally:
        if final_evidence is None:
            try:
                coordinator.close()
            except BaseException:
                pass


def _execute(
    config: CoordinatorProcessConfig,
    reader: CoordinatorPipeReader,
    writer: CoordinatorPipeWriter,
    *,
    step_fault_control: StepFaultControl | None,
) -> None:
    if type(config) is not CoordinatorProcessConfig:
        raise CoordinatorProcessError("config must be an exact CoordinatorProcessConfig")
    try:
        CoordinatorProcessConfig.__post_init__(config)
    except (AttributeError, TypeError, ValueError) as error:
        raise CoordinatorProcessError("coordinator config changed after decoding") from error
    identity = _live_identity(config)
    prepared = _prepare_coordinator(config, identity)
    _drive_lifecycle(
        config,
        identity,
        prepared,
        reader,
        writer,
        step_fault_control=step_fault_control,
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Run one exact coordinator lifecycle and return a conventional exit code."""

    control_fd: int | None = None
    try:
        invocation = _closed_invocation(argv)
        control_fd = invocation.step_fault_fd
        config = _decode_config_hex(invocation.config_hex)
    except CoordinatorProcessUsageError:
        if control_fd is not None:
            _close_raw_fd(control_fd)
        _emit_stderr("invalid coordinator invocation")
        return EXIT_USAGE_ERROR
    except BaseException:
        if control_fd is not None:
            _close_raw_fd(control_fd)
        _emit_stderr("coordinator session failed")
        return EXIT_RUNTIME_FAILURE

    try:
        with ExitStack() as stack:
            reader = stack.enter_context(
                CoordinatorPipeReader.adopt_owned_stdio(
                    0,
                    timeout_seconds=config.timeout_seconds,
                )
            )
            writer = stack.enter_context(
                CoordinatorPipeWriter.adopt_owned_stdio(
                    1,
                    timeout_seconds=config.timeout_seconds,
                )
            )
            control: StepFaultControl | None = None
            if control_fd is not None:
                control = stack.enter_context(
                    StepFaultControl.adopt(
                        control_fd,
                        timeout_seconds=config.timeout_seconds,
                    )
                )
                control_fd = None
            _execute(
                config,
                reader,
                writer,
                step_fault_control=control,
            )
    except BaseException:
        if control_fd is not None:
            _close_raw_fd(control_fd)
        _emit_stderr("coordinator session failed")
        return EXIT_RUNTIME_FAILURE
    return EXIT_SUCCESS


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "EXIT_RUNTIME_FAILURE",
    "EXIT_SUCCESS",
    "EXIT_USAGE_ERROR",
    "MAX_STDERR_BYTES",
    "CoordinatorProcessError",
    "CoordinatorProcessIdentityError",
    "CoordinatorProcessProtocolError",
    "CoordinatorProcessRecoveryError",
    "CoordinatorProcessUsageError",
    "main",
]
