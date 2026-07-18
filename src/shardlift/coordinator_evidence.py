"""Torch-free canonical worker-channel evidence for an isolated coordinator.

The authenticated worker identity is hashed before a step candidate exists.
The final evidence document then continuity-binds that immutable accepted
identity to the exact committed candidate while preserving bounded cleanup
telemetry.  This module deliberately does not decide process ownership or
commit authority; callers must obtain every value in :class:`ChannelEvidenceContext`
from trusted supervisor observations.
"""

from __future__ import annotations

import hashlib
import hmac
from dataclasses import dataclass, field
from typing import Final, cast

from shardlift.canonical import (
    CanonicalJSONError,
    JSONValue,
    decode_canonical_json,
    encode_canonical_json,
)
from shardlift.coordinator_wire import (
    ReadyLifecyclePayload,
    RosterLifecyclePayload,
    WorkerRosterEntry,
)
from shardlift.messages import ControlKind, ControlMessage, encode_control_message
from shardlift.protocol import Envelope, EnvelopeError

ACCEPTED_WORKER_EVIDENCE_SCHEMA: Final = "shardlift.coordinator.accepted-worker-evidence.v1"
CHANNEL_EVIDENCE_SCHEMA: Final = "shardlift.coordinator.channel-evidence-blob.v2"

# The lifecycle payload permits up to 1 MiB.  This semantic format is much
# smaller even at every v2 maximum (12 workers and 64 cleanup errors).
MAX_CHANNEL_EVIDENCE_BYTES: Final = 512 * 1024
MAX_CHANNEL_EVIDENCE_DEPTH: Final = 4
MAX_CHANNEL_EVIDENCE_ITEMS: Final = 512
MAX_CHANNEL_CLEANUP_ERRORS: Final = 64
MAX_CHANNEL_CLEANUP_ERROR_CHARACTERS: Final = 1_024
MAX_CHANNEL_FRAME_BYTES: Final = 64 * 1024 * 1024

_MAX_SIGNED_CREDENTIAL: Final = (1 << 31) - 1
_MAX_U64: Final = (1 << 64) - 1
_LOWER_HEX: Final = frozenset("0123456789abcdef")
_ROOT_KEYS: Final = frozenset(
    (
        "accepted_evidence_sha256",
        "acceptance_complete",
        "candidate_sha256",
        "cleanup_attempted",
        "cleanup_errors",
        "cleanup_errors_truncated",
        "coordinator_pid",
        "inflight_transport_closed",
        "inflight_transport_present",
        "listener_closed",
        "listener_created",
        "listener_path_cleanup_complete",
        "membership_epoch",
        "roster_authenticated",
        "roster_sha256",
        "run_id",
        "schema",
        "session_id",
        "step_channel_bytes",
        "workers",
        "world_size",
    )
)
_WORKER_KEYS: Final = frozenset(
    (
        "channel_closed",
        "hello_envelope",
        "hello_control_sha256",
        "peer_gid",
        "peer_pid",
        "peer_uid",
        "rank",
        "received_frame_bytes",
        "sent_frame_bytes",
    )
)
_HELLO_KEYS: Final = frozenset(
    (
        "membership_epoch",
        "rank",
        "run_id",
        "session_id",
        "step",
        "worker_id",
        "world_size",
    )
)
_STEP_CHANNEL_BYTE_KEYS: Final = frozenset(
    (
        "rank",
        "received_frame_bytes",
        "sent_frame_bytes",
    )
)


class CoordinatorEvidenceError(ValueError):
    """Channel evidence is non-canonical or semantically untrusted."""


class CoordinatorEvidenceLimitError(CoordinatorEvidenceError):
    """Channel evidence exceeds a frozen v1 resource bound."""


def _plain_integer(
    value: object,
    *,
    name: str,
    minimum: int = 0,
    maximum: int = _MAX_U64,
) -> int:
    if type(value) is not int or not minimum <= value <= maximum:
        raise CoordinatorEvidenceError(f"{name} must be a plain integer in [{minimum}, {maximum}]")
    return value


def _optional_integer(
    value: object,
    *,
    name: str,
    maximum: int,
) -> int | None:
    if value is None:
        return None
    return _plain_integer(value, name=name, maximum=maximum)


def _exact_boolean(value: object, *, name: str) -> bool:
    if type(value) is not bool:
        raise CoordinatorEvidenceError(f"{name} must be an exact boolean")
    return value


def _optional_boolean(value: object, *, name: str) -> bool | None:
    if value is None:
        return None
    return _exact_boolean(value, name=name)


def _digest(value: object, *, name: str) -> str:
    if (
        type(value) is not str
        or len(value) != 64
        or any(character not in _LOWER_HEX for character in value)
    ):
        raise CoordinatorEvidenceError(
            f"{name} must be exactly 64 lowercase hexadecimal characters"
        )
    return value


def _string(value: object, *, name: str) -> str:
    if type(value) is not str:
        raise CoordinatorEvidenceError(f"{name} must be an exact string")
    try:
        value.encode("utf-8", errors="strict")
    except UnicodeEncodeError as error:
        raise CoordinatorEvidenceError(f"{name} must contain Unicode scalars") from error
    return value


@dataclass(frozen=True, slots=True)
class _ContextIdentity:
    ready: tuple[object, ...]
    roster_sha256: str
    workers: tuple[tuple[int, int, int, int], ...]


def _context_identity(value: ChannelEvidenceContext) -> _ContextIdentity:
    if type(value) is not ChannelEvidenceContext:
        raise CoordinatorEvidenceError("context must be an exact ChannelEvidenceContext")
    if type(value.ready) is not ReadyLifecyclePayload:
        raise CoordinatorEvidenceError("context ready must be an exact ReadyLifecyclePayload")
    try:
        ReadyLifecyclePayload.__post_init__(value.ready)
        ready = _copy_ready(value.ready)
    except (TypeError, ValueError) as error:
        raise CoordinatorEvidenceError("trusted READY authority is invalid") from error
    ready_identity: tuple[object, ...] = (
        ready.coordinator_pid,
        ready.coordinator_uid,
        ready.coordinator_gid,
        ready.run_id,
        ready.session_id,
        ready.membership_epoch,
        ready.world_size,
        ready.socket_path,
        ready.socket_device,
        ready.socket_inode,
        ready.model_schema_sha256,
        ready.prior_global_step,
        ready.prior_cursor_epoch,
        ready.prior_cursor_batch,
        ready.prior_logical_state_sha256,
        ready.restore_required,
    )
    if type(value.roster) is not RosterLifecyclePayload:
        raise CoordinatorEvidenceError("context roster must be an exact RosterLifecyclePayload")
    try:
        RosterLifecyclePayload.__post_init__(value.roster)
        roster = _copy_roster(value.roster)
    except (TypeError, ValueError) as error:
        raise CoordinatorEvidenceError("trusted ROSTER authority is invalid") from error
    if (
        roster.run_id,
        roster.session_id,
        roster.membership_epoch,
        roster.world_size,
    ) != (
        ready.run_id,
        ready.session_id,
        ready.membership_epoch,
        ready.world_size,
    ):
        raise CoordinatorEvidenceError("trusted READY and ROSTER fences differ")
    records: list[tuple[int, int, int, int]] = []
    for worker in roster.workers:
        if worker.pid == ready.coordinator_pid:
            raise CoordinatorEvidenceError(
                "worker PID must differ from the trusted coordinator PID"
            )
        if worker.uid != ready.coordinator_uid or worker.gid != ready.coordinator_gid:
            raise CoordinatorEvidenceError(
                "worker UID/GID must match the trusted coordinator authority"
            )
        records.append((worker.rank, worker.pid, worker.uid, worker.gid))
    return _ContextIdentity(
        ready=ready_identity,
        roster_sha256=roster.roster_sha256,
        workers=tuple(records),
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class ChannelEvidenceContext:
    """Trusted exact READY authority and direct-worker roster."""

    ready: ReadyLifecyclePayload
    roster: RosterLifecyclePayload
    _identity: _ContextIdentity = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if type(self) is not ChannelEvidenceContext:
            raise CoordinatorEvidenceError("context must be an exact ChannelEvidenceContext")
        current_identity = _context_identity(self)
        original = getattr(self, "_identity", None)
        if original is None:
            ready_snapshot = _copy_ready(self.ready)
            roster_snapshot = _copy_roster(self.roster)
            final_source_identity = _context_identity(self)
            if final_source_identity != current_identity:
                raise CoordinatorEvidenceError(
                    "trusted channel evidence context changed while being snapshotted"
                )
            object.__setattr__(self, "ready", ready_snapshot)
            object.__setattr__(self, "roster", roster_snapshot)
            snapshot_identity = _context_identity(self)
            if snapshot_identity != current_identity:
                raise CoordinatorEvidenceError(
                    "trusted channel evidence context changed while being snapshotted"
                )
            object.__setattr__(self, "_identity", current_identity)
        else:
            if original != current_identity:
                raise CoordinatorEvidenceError(
                    "trusted channel evidence context changed after construction"
                )

    @property
    def coordinator_pid(self) -> int:
        return self.ready.coordinator_pid

    @property
    def run_id(self) -> str:
        return self.ready.run_id

    @property
    def session_id(self) -> str:
        return self.ready.session_id

    @property
    def membership_epoch(self) -> int:
        return self.ready.membership_epoch

    @property
    def world_size(self) -> int:
        return self.ready.world_size

    @property
    def roster_sha256(self) -> str:
        return self.roster.roster_sha256

    @property
    def workers(self) -> tuple[WorkerRosterEntry, ...]:
        return self.roster.workers


def _validated_context(value: object) -> ChannelEvidenceContext:
    if type(value) is not ChannelEvidenceContext:
        raise CoordinatorEvidenceError("context must be an exact ChannelEvidenceContext")
    if type(getattr(value, "_identity", None)) is not _ContextIdentity:
        raise CoordinatorEvidenceError("trusted channel evidence context is incomplete")
    value.__post_init__()
    return value


@dataclass(frozen=True, slots=True, kw_only=True)
class ChannelEvidenceExpectations:
    """Trusted final bindings added after acceptance and candidate retention."""

    context: ChannelEvidenceContext
    candidate_sha256: str
    accepted_evidence_sha256: str
    _identity: tuple[_ContextIdentity, str, str] = field(
        init=False,
        repr=False,
        compare=False,
    )

    def __post_init__(self) -> None:
        if type(self) is not ChannelEvidenceExpectations:
            raise CoordinatorEvidenceError("expectations must be exact ChannelEvidenceExpectations")
        context = _validated_context(self.context)
        candidate_sha256 = _digest(
            self.candidate_sha256,
            name="candidate_sha256",
        )
        accepted_evidence_sha256 = _digest(
            self.accepted_evidence_sha256,
            name="accepted_evidence_sha256",
        )
        expected_accepted_evidence_sha256 = expected_accepted_worker_evidence_sha256(context)
        if not hmac.compare_digest(
            accepted_evidence_sha256,
            expected_accepted_evidence_sha256,
        ):
            raise CoordinatorEvidenceError(
                "accepted_evidence_sha256 differs from trusted READY and roster"
            )
        original = getattr(self, "_identity", None)
        if original is None:
            source_identity = _context_identity(context)
            context_snapshot = _copy_context(context)
            final_source_identity = _context_identity(context)
            snapshot_identity = _context_identity(context_snapshot)
            if (
                final_source_identity != source_identity
                or snapshot_identity != source_identity
                or not hmac.compare_digest(
                    expected_accepted_worker_evidence_sha256(context_snapshot),
                    accepted_evidence_sha256,
                )
            ):
                raise CoordinatorEvidenceError(
                    "trusted channel evidence expectations changed while being snapshotted"
                )
            object.__setattr__(self, "context", context_snapshot)
            identity = (
                snapshot_identity,
                candidate_sha256,
                accepted_evidence_sha256,
            )
            object.__setattr__(self, "_identity", identity)
        else:
            identity = (
                _context_identity(context),
                candidate_sha256,
                accepted_evidence_sha256,
            )
            if original != identity:
                raise CoordinatorEvidenceError(
                    "trusted channel evidence expectations changed after construction"
                )


def _validated_expectations(value: object) -> ChannelEvidenceExpectations:
    if type(value) is not ChannelEvidenceExpectations:
        raise CoordinatorEvidenceError("expectations must be exact ChannelEvidenceExpectations")
    if type(getattr(value, "_identity", None)) is not tuple:
        raise CoordinatorEvidenceError("trusted channel evidence expectations are incomplete")
    value.__post_init__()
    return value


def _copy_expectations(value: ChannelEvidenceExpectations) -> ChannelEvidenceExpectations:
    trusted = _validated_expectations(value)
    initial_identity = trusted._identity
    context_snapshot = _copy_context(trusted.context)
    snapshot = ChannelEvidenceExpectations(
        context=context_snapshot,
        candidate_sha256=trusted.candidate_sha256,
        accepted_evidence_sha256=trusted.accepted_evidence_sha256,
    )
    final_identity = _validated_expectations(trusted)._identity
    if final_identity != initial_identity or snapshot._identity != initial_identity:
        raise CoordinatorEvidenceError(
            "trusted channel evidence expectations changed while being snapshotted"
        )
    return snapshot


@dataclass(frozen=True, slots=True, kw_only=True)
class ChannelHelloEvidence:
    """Detached exact identity envelope from a worker's first HELLO frame."""

    run_id: str
    session_id: str
    membership_epoch: int
    worker_id: str
    rank: int
    world_size: int
    step: int

    def __post_init__(self) -> None:
        if type(self) is not ChannelHelloEvidence:
            raise CoordinatorEvidenceError("HELLO evidence must be exact ChannelHelloEvidence")
        try:
            Envelope(
                run_id=self.run_id,
                session_id=self.session_id,
                membership_epoch=self.membership_epoch,
                worker_id=self.worker_id,
                rank=self.rank,
                world_size=self.world_size,
                step=self.step,
            )
        except (EnvelopeError, TypeError, ValueError) as error:
            raise CoordinatorEvidenceError("HELLO evidence is invalid") from error


@dataclass(frozen=True, slots=True, kw_only=True)
class ChannelWorkerEvidence:
    """Detached authenticated identity and evolving telemetry for one rank."""

    rank: int
    peer_pid: int
    peer_uid: int
    peer_gid: int
    sent_frame_bytes: int | None
    received_frame_bytes: int | None
    channel_closed: bool | None
    hello: ChannelHelloEvidence
    hello_control_sha256: str

    def __post_init__(self) -> None:
        if type(self) is not ChannelWorkerEvidence:
            raise CoordinatorEvidenceError("worker evidence must be exact ChannelWorkerEvidence")
        rank = _plain_integer(self.rank, name="worker.rank", maximum=31)
        _plain_integer(
            self.peer_pid,
            name=f"workers[{rank}].peer_pid",
            minimum=1,
            maximum=_MAX_SIGNED_CREDENTIAL,
        )
        _plain_integer(
            self.peer_uid,
            name=f"workers[{rank}].peer_uid",
            maximum=_MAX_SIGNED_CREDENTIAL,
        )
        _plain_integer(
            self.peer_gid,
            name=f"workers[{rank}].peer_gid",
            maximum=_MAX_SIGNED_CREDENTIAL,
        )
        _optional_integer(
            self.sent_frame_bytes,
            name=f"workers[{rank}].sent_frame_bytes",
            maximum=MAX_CHANNEL_FRAME_BYTES,
        )
        _optional_integer(
            self.received_frame_bytes,
            name=f"workers[{rank}].received_frame_bytes",
            maximum=MAX_CHANNEL_FRAME_BYTES,
        )
        _optional_boolean(
            self.channel_closed,
            name=f"workers[{rank}].channel_closed",
        )
        if type(self.hello) is not ChannelHelloEvidence:
            raise CoordinatorEvidenceError(
                f"workers[{rank}].hello must be exact ChannelHelloEvidence"
            )
        self.hello.__post_init__()
        if self.hello.rank != rank:
            raise CoordinatorEvidenceError("worker rank differs from its HELLO rank")
        _digest(
            self.hello_control_sha256,
            name=f"workers[{rank}].hello_control_sha256",
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class StepChannelByteEvidence:
    """Canonical frame-byte deltas for one worker during the retained step."""

    rank: int
    sent_frame_bytes: int | None
    received_frame_bytes: int | None

    def __post_init__(self) -> None:
        if type(self) is not StepChannelByteEvidence:
            raise CoordinatorEvidenceError(
                "step channel byte evidence must be exact StepChannelByteEvidence"
            )
        rank = _plain_integer(self.rank, name="step_channel_bytes.rank", maximum=31)
        sent = _optional_integer(
            self.sent_frame_bytes,
            name=f"step_channel_bytes[{rank}].sent_frame_bytes",
            maximum=MAX_CHANNEL_FRAME_BYTES,
        )
        received = _optional_integer(
            self.received_frame_bytes,
            name=f"step_channel_bytes[{rank}].received_frame_bytes",
            maximum=MAX_CHANNEL_FRAME_BYTES,
        )
        if (sent is None) != (received is None):
            raise CoordinatorEvidenceError(
                "step channel sent and received frame-byte deltas must both be integers "
                "or both be None"
            )


def _cleanup_error(value: object, *, index: int) -> str:
    rendered = _string(value, name=f"cleanup_errors[{index}]")
    if not rendered or len(rendered) > MAX_CHANNEL_CLEANUP_ERROR_CHARACTERS:
        raise CoordinatorEvidenceError(
            "cleanup error text must contain 1 to "
            f"{MAX_CHANNEL_CLEANUP_ERROR_CHARACTERS} characters"
        )
    return rendered


@dataclass(frozen=True, slots=True, kw_only=True)
class ChannelEvidenceSnapshot:
    """Detached local coordinator evidence, independent of live channels."""

    cleanup_attempted: bool
    listener_created: bool
    listener_closed: bool
    listener_path_cleanup_complete: bool
    inflight_transport_present: bool
    inflight_transport_closed: bool | None
    roster_authenticated: bool
    acceptance_complete: bool
    workers: tuple[ChannelWorkerEvidence, ...]
    cleanup_errors: tuple[str, ...]
    cleanup_errors_truncated: bool

    def __post_init__(self) -> None:
        if type(self) is not ChannelEvidenceSnapshot:
            raise CoordinatorEvidenceError("snapshot must be exact ChannelEvidenceSnapshot")
        for name in (
            "cleanup_attempted",
            "listener_created",
            "listener_closed",
            "listener_path_cleanup_complete",
            "inflight_transport_present",
            "roster_authenticated",
            "acceptance_complete",
            "cleanup_errors_truncated",
        ):
            _exact_boolean(getattr(self, name), name=name)
        _optional_boolean(
            self.inflight_transport_closed,
            name="inflight_transport_closed",
        )
        if not self.roster_authenticated:
            raise CoordinatorEvidenceError(
                "channel evidence requires an authenticated worker roster"
            )
        if not self.acceptance_complete:
            raise CoordinatorEvidenceError(
                "channel evidence requires completed WELCOME and restore acceptance"
            )
        if not (
            self.listener_created and self.listener_closed and self.listener_path_cleanup_complete
        ):
            raise CoordinatorEvidenceError(
                "authenticated roster requires complete listener cleanup"
            )
        if self.inflight_transport_present or self.inflight_transport_closed is not None:
            raise CoordinatorEvidenceError(
                "authenticated roster cannot retain an in-flight transport"
            )
        if type(self.workers) is not tuple or not self.workers:
            raise CoordinatorEvidenceError("workers must be a non-empty exact tuple")
        for rank, worker in enumerate(self.workers):
            if type(worker) is not ChannelWorkerEvidence:
                raise CoordinatorEvidenceError(
                    "workers must contain exact ChannelWorkerEvidence values"
                )
            worker.__post_init__()
            if worker.rank != rank:
                raise CoordinatorEvidenceError("workers must be contiguous in canonical rank order")
            if worker.hello.world_size != len(self.workers):
                raise CoordinatorEvidenceError(
                    "worker HELLO world_size differs from evidence topology"
                )
        if (
            type(self.cleanup_errors) is not tuple
            or len(self.cleanup_errors) > MAX_CHANNEL_CLEANUP_ERRORS
        ):
            raise CoordinatorEvidenceError(
                f"cleanup_errors must be an exact tuple of at most {MAX_CHANNEL_CLEANUP_ERRORS}"
            )
        for index, error in enumerate(self.cleanup_errors):
            _cleanup_error(error, index=index)
        if self.cleanup_errors_truncated and len(self.cleanup_errors) != MAX_CHANNEL_CLEANUP_ERRORS:
            raise CoordinatorEvidenceError(
                "truncated cleanup evidence must fill its error record budget"
            )

    @property
    def cleanup_complete(self) -> bool:
        """Return the exact closure predicate used by LocalStepCoordinator."""

        return (
            self.cleanup_attempted
            and self.listener_created
            and self.listener_closed
            and self.listener_path_cleanup_complete
            and (not self.inflight_transport_present or self.inflight_transport_closed is True)
            and all(worker.channel_closed is True for worker in self.workers)
        )


def _copy_ready(value: ReadyLifecyclePayload) -> ReadyLifecyclePayload:
    if type(value) is not ReadyLifecyclePayload:
        raise CoordinatorEvidenceError("READY authority must be exact ReadyLifecyclePayload")
    value.__post_init__()
    return ReadyLifecyclePayload(
        coordinator_pid=value.coordinator_pid,
        coordinator_uid=value.coordinator_uid,
        coordinator_gid=value.coordinator_gid,
        run_id=value.run_id,
        session_id=value.session_id,
        membership_epoch=value.membership_epoch,
        world_size=value.world_size,
        socket_path=value.socket_path,
        socket_device=value.socket_device,
        socket_inode=value.socket_inode,
        model_schema_sha256=value.model_schema_sha256,
        prior_global_step=value.prior_global_step,
        prior_cursor_epoch=value.prior_cursor_epoch,
        prior_cursor_batch=value.prior_cursor_batch,
        prior_logical_state_sha256=value.prior_logical_state_sha256,
        restore_required=value.restore_required,
    )


def _copy_roster(value: RosterLifecyclePayload) -> RosterLifecyclePayload:
    if type(value) is not RosterLifecyclePayload:
        raise CoordinatorEvidenceError("ROSTER authority must be exact RosterLifecyclePayload")
    value.__post_init__()
    return RosterLifecyclePayload(
        run_id=value.run_id,
        session_id=value.session_id,
        membership_epoch=value.membership_epoch,
        world_size=value.world_size,
        roster_sha256=value.roster_sha256,
        workers=tuple(
            WorkerRosterEntry(
                rank=worker.rank,
                pid=worker.pid,
                uid=worker.uid,
                gid=worker.gid,
            )
            for worker in value.workers
        ),
    )


def _copy_context(value: ChannelEvidenceContext) -> ChannelEvidenceContext:
    trusted = _validated_context(value)
    initial_identity = _context_identity(trusted)
    snapshot = ChannelEvidenceContext(
        ready=_copy_ready(trusted.ready),
        roster=_copy_roster(trusted.roster),
    )
    final_identity = _context_identity(trusted)
    if final_identity != initial_identity or snapshot._identity != initial_identity:
        raise CoordinatorEvidenceError(
            "trusted channel evidence context changed while being snapshotted"
        )
    return snapshot


def _copy_hello(value: ChannelHelloEvidence) -> ChannelHelloEvidence:
    return ChannelHelloEvidence(
        run_id=value.run_id,
        session_id=value.session_id,
        membership_epoch=value.membership_epoch,
        worker_id=value.worker_id,
        rank=value.rank,
        world_size=value.world_size,
        step=value.step,
    )


def _copy_worker(value: ChannelWorkerEvidence) -> ChannelWorkerEvidence:
    return ChannelWorkerEvidence(
        rank=value.rank,
        peer_pid=value.peer_pid,
        peer_uid=value.peer_uid,
        peer_gid=value.peer_gid,
        sent_frame_bytes=value.sent_frame_bytes,
        received_frame_bytes=value.received_frame_bytes,
        channel_closed=value.channel_closed,
        hello=_copy_hello(value.hello),
        hello_control_sha256=value.hello_control_sha256,
    )


def _step_channel_bytes_observation(value: object) -> tuple[tuple[object, ...], ...]:
    if type(value) is not tuple:
        raise CoordinatorEvidenceError("step_channel_bytes must be an exact tuple")
    records: list[tuple[object, ...]] = []
    for item in value:
        if type(item) is not StepChannelByteEvidence:
            raise CoordinatorEvidenceError(
                "step_channel_bytes must contain exact StepChannelByteEvidence values"
            )
        records.append(
            (
                item.rank,
                item.sent_frame_bytes,
                item.received_frame_bytes,
            )
        )
    return tuple(records)


def _copy_step_channel_bytes(
    value: object,
    *,
    snapshot: ChannelEvidenceSnapshot,
    world_size: int,
) -> tuple[StepChannelByteEvidence, ...]:
    initial_observation = _step_channel_bytes_observation(value)
    if len(initial_observation) != world_size:
        raise CoordinatorEvidenceError("step_channel_bytes must cover the trusted world_size")
    for rank, item in enumerate(cast(tuple[StepChannelByteEvidence, ...], value)):
        item.__post_init__()
        if item.rank != rank:
            raise CoordinatorEvidenceError(
                "step_channel_bytes must be contiguous in canonical rank order"
            )
    validated_observation = _step_channel_bytes_observation(value)
    if validated_observation != initial_observation:
        raise CoordinatorEvidenceError("step channel byte evidence changed while being snapshotted")
    copied = tuple(
        StepChannelByteEvidence(
            rank=cast(int, record[0]),
            sent_frame_bytes=cast(int | None, record[1]),
            received_frame_bytes=cast(int | None, record[2]),
        )
        for record in initial_observation
    )
    final_observation = _step_channel_bytes_observation(value)
    if (
        final_observation != initial_observation
        or _step_channel_bytes_observation(copied) != initial_observation
    ):
        raise CoordinatorEvidenceError("step channel byte evidence changed while being snapshotted")
    for rank, (delta, worker) in enumerate(zip(copied, snapshot.workers, strict=True)):
        if delta.sent_frame_bytes is None:
            continue
        sent_total = worker.sent_frame_bytes
        received_total = worker.received_frame_bytes
        if type(sent_total) is not int or type(received_total) is not int:
            raise CoordinatorEvidenceError(
                f"step_channel_bytes[{rank}] requires exact final worker byte totals"
            )
        if (
            delta.sent_frame_bytes >= sent_total
            or cast(int, delta.received_frame_bytes) >= received_total
        ):
            raise CoordinatorEvidenceError(
                f"step_channel_bytes[{rank}] deltas must be less than final worker totals"
            )
    return copied


def _snapshot_observation(value: object) -> tuple[object, ...]:
    if type(value) is not ChannelEvidenceSnapshot:
        raise CoordinatorEvidenceError("snapshot must be exact ChannelEvidenceSnapshot")
    workers = value.workers
    if type(workers) is not tuple:
        raise CoordinatorEvidenceError("workers must be a non-empty exact tuple")
    worker_records: list[tuple[object, ...]] = []
    for worker in workers:
        if type(worker) is not ChannelWorkerEvidence:
            raise CoordinatorEvidenceError(
                "workers must contain exact ChannelWorkerEvidence values"
            )
        hello = worker.hello
        if type(hello) is not ChannelHelloEvidence:
            raise CoordinatorEvidenceError("workers must contain exact ChannelHelloEvidence values")
        worker_records.append(
            (
                worker.rank,
                worker.peer_pid,
                worker.peer_uid,
                worker.peer_gid,
                worker.sent_frame_bytes,
                worker.received_frame_bytes,
                worker.channel_closed,
                worker.hello_control_sha256,
                hello.run_id,
                hello.session_id,
                hello.membership_epoch,
                hello.worker_id,
                hello.rank,
                hello.world_size,
                hello.step,
            )
        )
    cleanup_errors = value.cleanup_errors
    if type(cleanup_errors) is not tuple:
        raise CoordinatorEvidenceError("cleanup_errors must be an exact tuple")
    return (
        value.cleanup_attempted,
        value.listener_created,
        value.listener_closed,
        value.listener_path_cleanup_complete,
        value.inflight_transport_present,
        value.inflight_transport_closed,
        value.roster_authenticated,
        value.acceptance_complete,
        tuple(worker_records),
        tuple(cleanup_errors),
        value.cleanup_errors_truncated,
    )


def _copy_snapshot(value: ChannelEvidenceSnapshot) -> ChannelEvidenceSnapshot:
    initial_observation = _snapshot_observation(value)
    value.__post_init__()
    validated_observation = _snapshot_observation(value)
    if validated_observation != initial_observation:
        raise CoordinatorEvidenceError("channel evidence snapshot changed while being snapshotted")
    snapshot = ChannelEvidenceSnapshot(
        cleanup_attempted=value.cleanup_attempted,
        listener_created=value.listener_created,
        listener_closed=value.listener_closed,
        listener_path_cleanup_complete=value.listener_path_cleanup_complete,
        inflight_transport_present=value.inflight_transport_present,
        inflight_transport_closed=value.inflight_transport_closed,
        roster_authenticated=value.roster_authenticated,
        acceptance_complete=value.acceptance_complete,
        workers=tuple(_copy_worker(worker) for worker in value.workers),
        cleanup_errors=tuple(value.cleanup_errors),
        cleanup_errors_truncated=value.cleanup_errors_truncated,
    )
    final_observation = _snapshot_observation(value)
    if (
        final_observation != initial_observation
        or _snapshot_observation(snapshot) != initial_observation
    ):
        raise CoordinatorEvidenceError("channel evidence snapshot changed while being snapshotted")
    return snapshot


def _expected_hello_control_sha256(
    *,
    model_schema_sha256: str,
    worker: WorkerRosterEntry,
) -> str:
    try:
        encoded = encode_control_message(
            ControlMessage(
                ControlKind.HELLO,
                {
                    "model_schema_sha256": model_schema_sha256,
                    "pid": worker.pid,
                    "uid": worker.uid,
                },
            )
        )
    except (TypeError, ValueError) as error:
        raise CoordinatorEvidenceError(
            "trusted READY and roster cannot reconstruct the exact HELLO control"
        ) from error
    return hashlib.sha256(encoded).hexdigest()


def _validate_snapshot_against_context(
    snapshot: object,
    context: ChannelEvidenceContext,
) -> ChannelEvidenceSnapshot:
    trusted = _copy_context(context)
    copied = _copy_snapshot(cast(ChannelEvidenceSnapshot, snapshot))
    if len(copied.workers) != trusted.world_size:
        raise CoordinatorEvidenceError("worker evidence does not cover the trusted world_size")
    for rank, (observed, expected) in enumerate(zip(copied.workers, trusted.workers, strict=True)):
        if (
            observed.rank,
            observed.peer_pid,
            observed.peer_uid,
            observed.peer_gid,
        ) != (expected.rank, expected.pid, expected.uid, expected.gid):
            raise CoordinatorEvidenceError(
                f"workers[{rank}] credentials differ from the trusted roster"
            )
        expected_hello = ChannelHelloEvidence(
            run_id=trusted.run_id,
            session_id=trusted.session_id,
            membership_epoch=trusted.membership_epoch,
            worker_id=f"worker-{rank:03d}",
            rank=rank,
            world_size=trusted.world_size,
            step=0,
        )
        if observed.hello != expected_hello:
            raise CoordinatorEvidenceError(f"workers[{rank}] HELLO differs from the trusted fence")
        expected_hello_control_sha256 = _expected_hello_control_sha256(
            model_schema_sha256=trusted.ready.model_schema_sha256,
            worker=expected,
        )
        if not hmac.compare_digest(
            observed.hello_control_sha256,
            expected_hello_control_sha256,
        ):
            raise CoordinatorEvidenceError(
                f"workers[{rank}] HELLO control differs from trusted READY and roster"
            )
    return copied


def _hello_document(value: ChannelHelloEvidence) -> dict[str, JSONValue]:
    return {
        "membership_epoch": value.membership_epoch,
        "rank": value.rank,
        "run_id": value.run_id,
        "session_id": value.session_id,
        "step": value.step,
        "worker_id": value.worker_id,
        "world_size": value.world_size,
    }


def _ready_document(value: ReadyLifecyclePayload) -> dict[str, JSONValue]:
    return {
        "coordinator_gid": value.coordinator_gid,
        "coordinator_pid": value.coordinator_pid,
        "coordinator_uid": value.coordinator_uid,
        "membership_epoch": value.membership_epoch,
        "model_schema_sha256": value.model_schema_sha256,
        "prior_cursor_batch": value.prior_cursor_batch,
        "prior_cursor_epoch": value.prior_cursor_epoch,
        "prior_global_step": value.prior_global_step,
        "prior_logical_state_sha256": value.prior_logical_state_sha256,
        "restore_required": value.restore_required,
        "run_id": value.run_id,
        "session_id": value.session_id,
        "socket_device": value.socket_device,
        "socket_inode": value.socket_inode,
        "socket_path": value.socket_path,
        "world_size": value.world_size,
    }


def _accepted_document(context: ChannelEvidenceContext) -> dict[str, JSONValue]:
    return {
        "acceptance_complete": True,
        "ready": _ready_document(context.ready),
        "roster_authenticated": True,
        "roster_sha256": context.roster_sha256,
        "schema": ACCEPTED_WORKER_EVIDENCE_SCHEMA,
        "workers": [
            {
                "hello_control_sha256": _expected_hello_control_sha256(
                    model_schema_sha256=context.ready.model_schema_sha256,
                    worker=worker,
                ),
                "hello_envelope": _hello_document(
                    ChannelHelloEvidence(
                        run_id=context.run_id,
                        session_id=context.session_id,
                        membership_epoch=context.membership_epoch,
                        worker_id=f"worker-{worker.rank:03d}",
                        rank=worker.rank,
                        world_size=context.world_size,
                        step=0,
                    )
                ),
                "peer_gid": worker.gid,
                "peer_pid": worker.pid,
                "peer_uid": worker.uid,
                "rank": worker.rank,
            }
            for worker in context.workers
        ],
    }


def expected_accepted_worker_evidence_sha256(
    context: ChannelEvidenceContext,
) -> str:
    """Compute the pre-candidate anchor from supervisor-trusted authority only."""

    trusted = _copy_context(context)
    try:
        encoded = encode_canonical_json(
            _accepted_document(trusted),
            max_bytes=MAX_CHANNEL_EVIDENCE_BYTES,
            max_depth=MAX_CHANNEL_EVIDENCE_DEPTH,
            max_items=MAX_CHANNEL_EVIDENCE_ITEMS,
        )
    except (CanonicalJSONError, TypeError, ValueError) as error:
        raise CoordinatorEvidenceError(
            "expected accepted worker evidence cannot be canonically encoded"
        ) from error
    return hashlib.sha256(encoded).hexdigest()


def accepted_worker_evidence_sha256(
    snapshot: ChannelEvidenceSnapshot,
    context: ChannelEvidenceContext,
) -> str:
    """Hash only immutable authenticated identity, never evolving telemetry."""

    trusted = _copy_context(context)
    detached = _validate_snapshot_against_context(snapshot, trusted)
    _ = detached
    return expected_accepted_worker_evidence_sha256(trusted)


def _local_observation(value: object) -> tuple[object, ...]:
    # Lazy imports keep the isolated coordinator codec torch-free until an
    # in-process LocalStepCoordinator adapter is explicitly requested.
    from shardlift.local_cluster import (
        CoordinatorWorkerEvidence,
        LocalStepCoordinatorEvidence,
    )
    from shardlift.protocol import Envelope as LocalEnvelope

    if type(value) is not LocalStepCoordinatorEvidence:
        raise CoordinatorEvidenceError("local evidence must be exact LocalStepCoordinatorEvidence")
    if type(value.workers) is not tuple:
        raise CoordinatorEvidenceError("local workers must be an exact tuple")
    worker_records: list[tuple[object, ...]] = []
    for worker in value.workers:
        if type(worker) is not CoordinatorWorkerEvidence:
            raise CoordinatorEvidenceError(
                "local workers must contain exact CoordinatorWorkerEvidence values"
            )
        hello = worker.hello_envelope
        if type(hello) is not LocalEnvelope:
            raise CoordinatorEvidenceError(
                "authenticated local worker evidence requires an exact HELLO envelope"
            )
        worker_records.append(
            (
                worker.rank,
                worker.peer_pid,
                worker.peer_uid,
                worker.peer_gid,
                worker.sent_frame_bytes,
                worker.received_frame_bytes,
                worker.channel_closed,
                worker.hello_control_sha256,
                hello.run_id,
                hello.session_id,
                hello.membership_epoch,
                hello.worker_id,
                hello.rank,
                hello.world_size,
                hello.step,
            )
        )
    if type(value.cleanup_errors) is not tuple:
        raise CoordinatorEvidenceError("local cleanup_errors must be an exact tuple")
    return (
        value.cleanup_attempted,
        value.listener_created,
        value.listener_closed,
        value.listener_path_cleanup_complete,
        value.inflight_transport_present,
        value.inflight_transport_closed,
        value.roster_authenticated,
        value.acceptance_complete,
        tuple(worker_records),
        tuple(value.cleanup_errors),
        value.cleanup_errors_truncated,
    )


def _safe_local_observation(value: object) -> tuple[object, ...]:
    try:
        return _local_observation(value)
    except CoordinatorEvidenceError:
        raise
    except Exception as error:
        raise CoordinatorEvidenceError(
            "local coordinator evidence is incomplete or unavailable"
        ) from error


def snapshot_local_step_coordinator_evidence(
    value: object,
    context: ChannelEvidenceContext,
) -> ChannelEvidenceSnapshot:
    """Deep-snapshot an exact local evidence value through a lazy adapter."""

    trusted = _copy_context(context)
    before = _safe_local_observation(value)
    worker_records = cast(tuple[tuple[object, ...], ...], before[8])
    workers = tuple(
        ChannelWorkerEvidence(
            rank=cast(int, record[0]),
            peer_pid=cast(int, record[1]),
            peer_uid=cast(int, record[2]),
            peer_gid=cast(int, record[3]),
            sent_frame_bytes=cast(int | None, record[4]),
            received_frame_bytes=cast(int | None, record[5]),
            channel_closed=cast(bool | None, record[6]),
            hello_control_sha256=cast(str, record[7]),
            hello=ChannelHelloEvidence(
                run_id=cast(str, record[8]),
                session_id=cast(str, record[9]),
                membership_epoch=cast(int, record[10]),
                worker_id=cast(str, record[11]),
                rank=cast(int, record[12]),
                world_size=cast(int, record[13]),
                step=cast(int, record[14]),
            ),
        )
        for record in worker_records
    )
    snapshot = ChannelEvidenceSnapshot(
        cleanup_attempted=cast(bool, before[0]),
        listener_created=cast(bool, before[1]),
        listener_closed=cast(bool, before[2]),
        listener_path_cleanup_complete=cast(bool, before[3]),
        inflight_transport_present=cast(bool, before[4]),
        inflight_transport_closed=cast(bool | None, before[5]),
        roster_authenticated=cast(bool, before[6]),
        acceptance_complete=cast(bool, before[7]),
        workers=workers,
        cleanup_errors=cast(tuple[str, ...], before[9]),
        cleanup_errors_truncated=cast(bool, before[10]),
    )
    if before != _safe_local_observation(value):
        raise CoordinatorEvidenceError(
            "local coordinator evidence changed while it was being snapshotted"
        )
    return _validate_snapshot_against_context(snapshot, trusted)


def accepted_local_step_coordinator_evidence_sha256(
    value: object,
    context: ChannelEvidenceContext,
) -> str:
    """Snapshot local accepted channels and hash their immutable identity."""

    snapshot = snapshot_local_step_coordinator_evidence(value, context)
    return accepted_worker_evidence_sha256(snapshot, context)


def _evidence_document(
    snapshot: ChannelEvidenceSnapshot,
    expectations: ChannelEvidenceExpectations,
    step_channel_bytes: tuple[StepChannelByteEvidence, ...],
) -> dict[str, JSONValue]:
    context = expectations.context
    return {
        "accepted_evidence_sha256": expectations.accepted_evidence_sha256,
        "acceptance_complete": snapshot.acceptance_complete,
        "candidate_sha256": expectations.candidate_sha256,
        "cleanup_attempted": snapshot.cleanup_attempted,
        "cleanup_errors": list(snapshot.cleanup_errors),
        "cleanup_errors_truncated": snapshot.cleanup_errors_truncated,
        "coordinator_pid": context.coordinator_pid,
        "inflight_transport_closed": snapshot.inflight_transport_closed,
        "inflight_transport_present": snapshot.inflight_transport_present,
        "listener_closed": snapshot.listener_closed,
        "listener_created": snapshot.listener_created,
        "listener_path_cleanup_complete": snapshot.listener_path_cleanup_complete,
        "membership_epoch": context.membership_epoch,
        "roster_authenticated": snapshot.roster_authenticated,
        "roster_sha256": context.roster_sha256,
        "run_id": context.run_id,
        "schema": CHANNEL_EVIDENCE_SCHEMA,
        "session_id": context.session_id,
        "step_channel_bytes": [
            {
                "rank": item.rank,
                "received_frame_bytes": item.received_frame_bytes,
                "sent_frame_bytes": item.sent_frame_bytes,
            }
            for item in step_channel_bytes
        ],
        "workers": [
            {
                "channel_closed": worker.channel_closed,
                "hello_envelope": _hello_document(worker.hello),
                "hello_control_sha256": worker.hello_control_sha256,
                "peer_gid": worker.peer_gid,
                "peer_pid": worker.peer_pid,
                "peer_uid": worker.peer_uid,
                "rank": worker.rank,
                "received_frame_bytes": worker.received_frame_bytes,
                "sent_frame_bytes": worker.sent_frame_bytes,
            }
            for worker in snapshot.workers
        ],
        "world_size": context.world_size,
    }


def encode_channel_evidence(
    snapshot: ChannelEvidenceSnapshot,
    expectations: ChannelEvidenceExpectations,
    *,
    step_channel_bytes: tuple[StepChannelByteEvidence, ...],
) -> bytes:
    """Encode final postcommit evidence under exact trusted continuity anchors."""

    trusted = _copy_expectations(expectations)
    detached = _validate_snapshot_against_context(snapshot, trusted.context)
    detached_step_channel_bytes = _copy_step_channel_bytes(
        step_channel_bytes,
        snapshot=detached,
        world_size=trusted.context.world_size,
    )
    if not detached.cleanup_attempted:
        raise CoordinatorEvidenceError(
            "final channel evidence requires an attempted coordinator cleanup"
        )
    accepted_sha256 = accepted_worker_evidence_sha256(detached, trusted.context)
    if not hmac.compare_digest(
        accepted_sha256,
        trusted.accepted_evidence_sha256,
    ):
        raise CoordinatorEvidenceError(
            "final channels do not match the trusted WORKERS_ACCEPTED evidence"
        )
    try:
        return encode_canonical_json(
            _evidence_document(detached, trusted, detached_step_channel_bytes),
            max_bytes=MAX_CHANNEL_EVIDENCE_BYTES,
            max_depth=MAX_CHANNEL_EVIDENCE_DEPTH,
            max_items=MAX_CHANNEL_EVIDENCE_ITEMS,
        )
    except CanonicalJSONError as error:
        message = str(error)
        error_type: type[CoordinatorEvidenceError] = (
            CoordinatorEvidenceLimitError
            if "exceeds maximum" in message
            else CoordinatorEvidenceError
        )
        raise error_type("channel evidence cannot be canonically encoded") from error


def encode_local_step_coordinator_evidence(
    value: object,
    expectations: ChannelEvidenceExpectations,
    *,
    step_channel_bytes: tuple[StepChannelByteEvidence, ...],
) -> bytes:
    """Snapshot and encode an exact LocalStepCoordinatorEvidence instance."""

    trusted = _copy_expectations(expectations)
    snapshot = snapshot_local_step_coordinator_evidence(value, trusted.context)
    return encode_channel_evidence(
        snapshot,
        trusted,
        step_channel_bytes=step_channel_bytes,
    )


def _exact_document(value: JSONValue, *, name: str) -> dict[str, JSONValue]:
    if type(value) is not dict:
        raise CoordinatorEvidenceError(f"{name} must be an exact object")
    return value


def _document_string(document: dict[str, JSONValue], key: str) -> str:
    return _string(document[key], name=key)


def _decode_hello(value: JSONValue, *, rank: int) -> ChannelHelloEvidence:
    document = _exact_document(value, name=f"workers[{rank}].hello")
    if set(document) != _HELLO_KEYS:
        raise CoordinatorEvidenceError("HELLO evidence schema is not closed")
    return ChannelHelloEvidence(
        run_id=_document_string(document, "run_id"),
        session_id=_document_string(document, "session_id"),
        membership_epoch=_plain_integer(
            document["membership_epoch"],
            name="hello.membership_epoch",
        ),
        worker_id=_document_string(document, "worker_id"),
        rank=_plain_integer(document["rank"], name="hello.rank", maximum=31),
        world_size=_plain_integer(
            document["world_size"],
            name="hello.world_size",
            minimum=1,
            maximum=32,
        ),
        step=_plain_integer(document["step"], name="hello.step"),
    )


def _decode_workers(value: JSONValue) -> tuple[ChannelWorkerEvidence, ...]:
    if type(value) is not list:
        raise CoordinatorEvidenceError("workers must be an exact array")
    workers: list[ChannelWorkerEvidence] = []
    for index, item in enumerate(value):
        document = _exact_document(item, name=f"workers[{index}]")
        if set(document) != _WORKER_KEYS:
            raise CoordinatorEvidenceError("worker evidence schema is not closed")
        rank = _plain_integer(document["rank"], name="worker.rank", maximum=31)
        workers.append(
            ChannelWorkerEvidence(
                rank=rank,
                peer_pid=_plain_integer(
                    document["peer_pid"],
                    name=f"workers[{index}].peer_pid",
                    minimum=1,
                    maximum=_MAX_SIGNED_CREDENTIAL,
                ),
                peer_uid=_plain_integer(
                    document["peer_uid"],
                    name=f"workers[{index}].peer_uid",
                    maximum=_MAX_SIGNED_CREDENTIAL,
                ),
                peer_gid=_plain_integer(
                    document["peer_gid"],
                    name=f"workers[{index}].peer_gid",
                    maximum=_MAX_SIGNED_CREDENTIAL,
                ),
                sent_frame_bytes=_optional_integer(
                    document["sent_frame_bytes"],
                    name=f"workers[{index}].sent_frame_bytes",
                    maximum=MAX_CHANNEL_FRAME_BYTES,
                ),
                received_frame_bytes=_optional_integer(
                    document["received_frame_bytes"],
                    name=f"workers[{index}].received_frame_bytes",
                    maximum=MAX_CHANNEL_FRAME_BYTES,
                ),
                channel_closed=_optional_boolean(
                    document["channel_closed"],
                    name=f"workers[{index}].channel_closed",
                ),
                hello=_decode_hello(document["hello_envelope"], rank=rank),
                hello_control_sha256=_digest(
                    document["hello_control_sha256"],
                    name=f"workers[{index}].hello_control_sha256",
                ),
            )
        )
    return tuple(workers)


def _decode_step_channel_bytes(
    value: JSONValue,
) -> tuple[StepChannelByteEvidence, ...]:
    if type(value) is not list:
        raise CoordinatorEvidenceError("step_channel_bytes must be an exact array")
    evidence: list[StepChannelByteEvidence] = []
    for index, item in enumerate(value):
        document = _exact_document(item, name=f"step_channel_bytes[{index}]")
        if set(document) != _STEP_CHANNEL_BYTE_KEYS:
            raise CoordinatorEvidenceError("step channel byte evidence schema is not closed")
        rank = _plain_integer(
            document["rank"],
            name=f"step_channel_bytes[{index}].rank",
            maximum=31,
        )
        evidence.append(
            StepChannelByteEvidence(
                rank=rank,
                sent_frame_bytes=_optional_integer(
                    document["sent_frame_bytes"],
                    name=f"step_channel_bytes[{index}].sent_frame_bytes",
                    maximum=MAX_CHANNEL_FRAME_BYTES,
                ),
                received_frame_bytes=_optional_integer(
                    document["received_frame_bytes"],
                    name=f"step_channel_bytes[{index}].received_frame_bytes",
                    maximum=MAX_CHANNEL_FRAME_BYTES,
                ),
            )
        )
    return tuple(evidence)


@dataclass(frozen=True, slots=True, kw_only=True)
class CoordinatorChannelEvidence:
    """Fully decoded and independently continuity-validated evidence blob."""

    context: ChannelEvidenceContext
    candidate_sha256: str
    accepted_evidence_sha256: str
    snapshot: ChannelEvidenceSnapshot
    step_channel_bytes: tuple[StepChannelByteEvidence, ...]

    def __post_init__(self) -> None:
        if type(self) is not CoordinatorChannelEvidence:
            raise CoordinatorEvidenceError(
                "decoded evidence must be exact CoordinatorChannelEvidence"
            )
        context = _validated_context(self.context)
        candidate_sha256 = _digest(
            self.candidate_sha256,
            name="candidate_sha256",
        )
        accepted_evidence_sha256 = _digest(
            self.accepted_evidence_sha256,
            name="accepted_evidence_sha256",
        )
        snapshot = _validate_snapshot_against_context(self.snapshot, context)
        step_channel_bytes = _copy_step_channel_bytes(
            self.step_channel_bytes,
            snapshot=snapshot,
            world_size=context.world_size,
        )
        if not snapshot.cleanup_attempted:
            raise CoordinatorEvidenceError("decoded final evidence must record attempted cleanup")
        actual_accepted = accepted_worker_evidence_sha256(snapshot, context)
        if not hmac.compare_digest(actual_accepted, accepted_evidence_sha256):
            raise CoordinatorEvidenceError(
                "decoded evidence does not bind its accepted worker identity"
            )
        # Make accidental removal of these validations visible to strict tools.
        _ = candidate_sha256
        object.__setattr__(self, "step_channel_bytes", step_channel_bytes)


def decode_channel_evidence(
    encoded: bytes,
    expectations: ChannelEvidenceExpectations,
) -> CoordinatorChannelEvidence:
    """Decode closed canonical JSON and validate every trusted semantic binding."""

    trusted = _copy_expectations(expectations)
    if type(encoded) is not bytes:
        raise CoordinatorEvidenceError("channel evidence wire value must be exact bytes")
    if not encoded:
        raise CoordinatorEvidenceError("channel evidence wire value must not be empty")
    if len(encoded) > MAX_CHANNEL_EVIDENCE_BYTES:
        raise CoordinatorEvidenceLimitError("channel evidence exceeds its frozen byte budget")
    try:
        value = decode_canonical_json(
            encoded,
            max_bytes=MAX_CHANNEL_EVIDENCE_BYTES,
            max_depth=MAX_CHANNEL_EVIDENCE_DEPTH,
            max_items=MAX_CHANNEL_EVIDENCE_ITEMS,
        )
    except CanonicalJSONError as error:
        message = str(error)
        error_type: type[CoordinatorEvidenceError] = (
            CoordinatorEvidenceLimitError
            if "exceeds maximum" in message
            else CoordinatorEvidenceError
        )
        raise error_type("channel evidence is not bounded canonical JSON") from error
    document = _exact_document(value, name="channel evidence")
    if set(document) != _ROOT_KEYS:
        raise CoordinatorEvidenceError("channel evidence schema is not closed")
    if document["schema"] != CHANNEL_EVIDENCE_SCHEMA:
        raise CoordinatorEvidenceError("channel evidence schema is unsupported")

    context = trusted.context
    exact_bindings: tuple[tuple[object, object, str], ...] = (
        (document["coordinator_pid"], context.coordinator_pid, "coordinator_pid"),
        (document["run_id"], context.run_id, "run_id"),
        (document["session_id"], context.session_id, "session_id"),
        (
            document["membership_epoch"],
            context.membership_epoch,
            "membership_epoch",
        ),
        (document["world_size"], context.world_size, "world_size"),
        (document["roster_sha256"], context.roster_sha256, "roster_sha256"),
        (
            document["candidate_sha256"],
            trusted.candidate_sha256,
            "candidate_sha256",
        ),
        (
            document["accepted_evidence_sha256"],
            trusted.accepted_evidence_sha256,
            "accepted_evidence_sha256",
        ),
    )
    for observed, expected, name in exact_bindings:
        if type(observed) is not type(expected) or observed != expected:
            raise CoordinatorEvidenceError(
                f"channel evidence {name} differs from trusted expectations"
            )

    errors_value = document["cleanup_errors"]
    if type(errors_value) is not list:
        raise CoordinatorEvidenceError("cleanup_errors must be an exact array")
    cleanup_errors = tuple(
        _cleanup_error(error, index=index) for index, error in enumerate(errors_value)
    )
    snapshot = ChannelEvidenceSnapshot(
        cleanup_attempted=_exact_boolean(
            document["cleanup_attempted"],
            name="cleanup_attempted",
        ),
        listener_created=_exact_boolean(
            document["listener_created"],
            name="listener_created",
        ),
        listener_closed=_exact_boolean(
            document["listener_closed"],
            name="listener_closed",
        ),
        listener_path_cleanup_complete=_exact_boolean(
            document["listener_path_cleanup_complete"],
            name="listener_path_cleanup_complete",
        ),
        inflight_transport_present=_exact_boolean(
            document["inflight_transport_present"],
            name="inflight_transport_present",
        ),
        inflight_transport_closed=_optional_boolean(
            document["inflight_transport_closed"],
            name="inflight_transport_closed",
        ),
        roster_authenticated=_exact_boolean(
            document["roster_authenticated"],
            name="roster_authenticated",
        ),
        acceptance_complete=_exact_boolean(
            document["acceptance_complete"],
            name="acceptance_complete",
        ),
        workers=_decode_workers(document["workers"]),
        cleanup_errors=cleanup_errors,
        cleanup_errors_truncated=_exact_boolean(
            document["cleanup_errors_truncated"],
            name="cleanup_errors_truncated",
        ),
    )
    detached = _validate_snapshot_against_context(snapshot, context)
    step_channel_bytes = _copy_step_channel_bytes(
        _decode_step_channel_bytes(document["step_channel_bytes"]),
        snapshot=detached,
        world_size=context.world_size,
    )
    actual_accepted_sha256 = accepted_worker_evidence_sha256(detached, context)
    if not hmac.compare_digest(
        actual_accepted_sha256,
        trusted.accepted_evidence_sha256,
    ):
        raise CoordinatorEvidenceError(
            "channel evidence differs from trusted WORKERS_ACCEPTED identity"
        )
    return CoordinatorChannelEvidence(
        context=_copy_context(context),
        candidate_sha256=trusted.candidate_sha256,
        accepted_evidence_sha256=trusted.accepted_evidence_sha256,
        snapshot=_copy_snapshot(detached),
        step_channel_bytes=step_channel_bytes,
    )


def channel_evidence_sha256(encoded: bytes) -> str:
    """Return the lifecycle identity of one bounded non-empty evidence blob."""

    if type(encoded) is not bytes or not encoded:
        raise CoordinatorEvidenceError(
            "channel evidence digest input must be exact non-empty bytes"
        )
    if len(encoded) > MAX_CHANNEL_EVIDENCE_BYTES:
        raise CoordinatorEvidenceLimitError(
            "channel evidence digest input exceeds its frozen byte budget"
        )
    return hashlib.sha256(encoded).hexdigest()


__all__ = [
    "ACCEPTED_WORKER_EVIDENCE_SCHEMA",
    "CHANNEL_EVIDENCE_SCHEMA",
    "MAX_CHANNEL_CLEANUP_ERRORS",
    "MAX_CHANNEL_CLEANUP_ERROR_CHARACTERS",
    "MAX_CHANNEL_EVIDENCE_BYTES",
    "MAX_CHANNEL_EVIDENCE_DEPTH",
    "MAX_CHANNEL_EVIDENCE_ITEMS",
    "MAX_CHANNEL_FRAME_BYTES",
    "ChannelEvidenceContext",
    "ChannelEvidenceExpectations",
    "ChannelEvidenceSnapshot",
    "ChannelHelloEvidence",
    "ChannelWorkerEvidence",
    "CoordinatorChannelEvidence",
    "CoordinatorEvidenceError",
    "CoordinatorEvidenceLimitError",
    "StepChannelByteEvidence",
    "accepted_local_step_coordinator_evidence_sha256",
    "accepted_worker_evidence_sha256",
    "channel_evidence_sha256",
    "decode_channel_evidence",
    "encode_channel_evidence",
    "encode_local_step_coordinator_evidence",
    "expected_accepted_worker_evidence_sha256",
    "snapshot_local_step_coordinator_evidence",
]
