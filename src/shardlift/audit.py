"""Torch-free, canonical evidence envelope for the v0.1 killer demo.

The audit is deliberately an evidence record, not a signature.  Its body digest
detects accidental or adversarial byte changes after publication, while the
closed schema and cross-section checks prevent a decoder from silently
reinterpreting an older record.  Authenticity still comes from the environment
that publishes and distributes the audit.

Publication is Linux/local-filesystem scoped.  A private, owner-controlled
directory is pinned first; a mode-0600 temporary file is written and fsynced;
``replace`` atomically installs it; and the directory is fsynced.  This is a
process-crash publication guarantee, not a claim about arbitrary network filesystems.
"""

from __future__ import annotations

import errno
import hashlib
import hmac
import math
import os
import secrets
import stat
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from typing import Final, TypeAlias, cast

from shardlift.canonical import (
    CanonicalJSONError,
    JSONValue,
    decode_canonical_json,
    encode_canonical_json,
)
from shardlift.checkpoint_faults import (
    CheckpointBarrier,
    CheckpointFaultEvent,
    CheckpointObjectKind,
    encode_fault_event,
)
from shardlift.checkpoint_fs import (
    REGULAR_FILE_MODE,
    CheckpointFilesystemError,
    PinnedCheckpointRoot,
    validate_safe_component,
)
from shardlift.checkpoint_write_io import (
    close_descriptor,
    create_regular_file,
    fsync_descriptor,
    replace_relative,
    unlink_regular,
    write_all,
)
from shardlift.fashion_mnist import (
    FASHION_MNIST_COMMIT,
    FASHION_MNIST_RESOURCES,
    TEST_IMAGES_RESOURCE,
)
from shardlift.model_spec import ModelSpec
from shardlift.state_roots import (
    StateRootRegistry,
    logical_run_state_root,
    training_state_root_from_roots,
)

AUDIT_SCHEMA: Final = "shardlift.killer-demo.audit.v1"
AUDIT_CONTRACT: Final = "shardlift-rfc-0001-v0.1"
AUDIT_CONTRACT_SHA256: Final = "e892f36d0d3ea58ad2f3160063e0255597edea65680b35a9401d46c8f3226fe4"
AUDIT_MAX_BYTES: Final = 128 * 1_024
# Envelope -> body section -> array -> item object -> scalar is depth five.
AUDIT_MAX_DEPTH: Final = 5
AUDIT_MAX_ITEMS: Final = 10_000
AUDIT_MAX_PROCESSES: Final = 19
AUDIT_MAX_FAULT_EVENTS: Final = 512
AUDIT_MAX_RESOURCE_BYTES: Final = 64 * 1_024 * 1_024
AUDIT_MAX_INTEGER: Final = (1 << 63) - 1

_BODY_MAX_DEPTH: Final = AUDIT_MAX_DEPTH - 1
_BODY_MAX_ITEMS: Final = AUDIT_MAX_ITEMS - 3
_LOWER_HEX: Final = frozenset("0123456789abcdef")
_READ_CHUNK_BYTES: Final = 64 * 1_024
_READ_FLAGS: Final = os.O_RDONLY | os.O_NONBLOCK | os.O_CLOEXEC | os.O_NOFOLLOW
_SIGKILL: Final = 9
_EMPTY_SHA256: Final = hashlib.sha256(b"").hexdigest()
_FROZEN_STATE_ROOTS: Final = StateRootRegistry(model_spec=ModelSpec())
_FROZEN_MODEL_SCHEMA_SHA256: Final = _FROZEN_STATE_ROOTS.model_schema_sha256
_FROZEN_CHUNK_COUNT: Final = len(_FROZEN_STATE_ROOTS.chunks)
_FAULT_OBJECT_KINDS: Final[tuple[CheckpointObjectKind, ...]] = (
    "parameter",
    "first_moment",
    "second_moment",
)
_FAULT_OBJECT_BARRIERS: Final = (
    CheckpointBarrier.OBJECT_MID_WRITE,
    CheckpointBarrier.OBJECT_AFTER_FILE_FSYNC,
    CheckpointBarrier.OBJECT_AFTER_INSTALL,
    CheckpointBarrier.OBJECT_AFTER_DIRECTORY_FSYNC,
)
_FAULT_MANIFEST_BARRIERS: Final = (
    CheckpointBarrier.MANIFEST_AFTER_FILE_FSYNC,
    CheckpointBarrier.MANIFEST_AFTER_RENAME,
    CheckpointBarrier.MANIFEST_AFTER_DIRECTORY_FSYNC,
)
_ENVELOPE_FIELDS: Final = frozenset(("schema", "body_sha256", "body"))
_BODY_FIELDS: Final = frozenset(
    (
        "contract",
        "invocation",
        "inputs",
        "fault",
        "processes",
        "checkpoints",
        "ledger",
        "states",
        "evaluation",
        "resources",
        "environment",
        "result",
    )
)
_CONTRACT_FIELDS: Final = frozenset(("id", "sha256", "nonclaims"))
_INVOCATION_FIELDS: Final = frozenset(
    (
        "id",
        "command",
        "argv_sha256",
        "started_at_utc",
        "finished_at_utc",
        "source_world_size",
        "target_world_size",
        "model_seed",
    )
)
_INPUT_FIELDS: Final = frozenset(
    (
        "run_id",
        "dataset_sha256",
        "configuration_sha256",
        "workload_sha256",
        "model_schema_sha256",
    )
)
_FAULT_FIELDS: Final = frozenset(
    (
        "transcript",
        "transcript_sha256",
        "acknowledged_events",
        "target_index",
        "target_ack",
    )
)
_FAULT_EVENT_FIELDS: Final = frozenset(
    ("barrier", "generation", "occurrence", "ordinal", "object_kind")
)
_PROCESS_FIELDS: Final = frozenset(("publisher", "recovery", "workers"))
_PUBLISHER_FIELDS: Final = frozenset(
    (
        "pid",
        "returncode",
        "signal",
        "reaped",
        "stderr_sha256",
        "stderr_bytes_seen",
        "stderr_truncated",
        "stderr_complete",
        "target_control_closed",
    )
)
_RECOVERY_FIELDS: Final = frozenset(
    (
        "pid",
        "returncode",
        "reaped",
        "evidence_sha256",
        "evidence_bytes_seen",
        "evidence_truncated",
        "evidence_complete",
        "stderr_sha256",
        "stderr_bytes_seen",
        "stderr_truncated",
        "stderr_complete",
        "output_closed",
    )
)
_WORKER_FIELDS: Final = frozenset(
    (
        "group",
        "rank",
        "session_id",
        "membership_epoch",
        "run_id",
        "pid",
        "peer_pid",
        "peer_uid",
        "peer_gid",
        "returncode",
        "reaped",
        "sent_frame_bytes",
        "received_frame_bytes",
        "stderr_sha256",
        "stderr_bytes_seen",
        "stderr_truncated",
        "stderr_complete",
        "channel_closed",
    )
)
_CHECKPOINT_FIELDS: Final = frozenset(
    (
        "genesis",
        "candidate",
        "reference",
        "candidate_installed",
        "selected",
        "recovery_source",
        "latest_before_crash_commit_sha256",
        "latest_at_recovery_commit_sha256",
        "replayed_steps",
        "reshard",
        "final",
    )
)
_CHECKPOINT_IDENTITY_FIELDS: Final = frozenset(
    (
        "generation",
        "commit_sha256",
        "manifest_sha256",
        "logical_state_sha256",
        "world_size",
        "global_step",
    )
)
_LEDGER_FIELDS: Final = frozenset(
    (
        "baseline_trace_sha256",
        "recovered_trace_sha256",
        "continued_trace_sha256",
        "next_cursor_sha256",
        "committed_batches",
        "replayed_batches",
    )
)
_STATES_FIELDS: Final = frozenset(("selected_w4", "resharded_w3", "recovered_w4", "final_w3"))
_STATE_FIELDS: Final = frozenset(
    (
        "world_size",
        "model_state_sha256",
        "optimizer_state_sha256",
        "training_state_sha256",
        "logical_state_sha256",
    )
)
_EVALUATION_FIELDS: Final = frozenset(
    (
        "probe_sha256",
        "reference_evidence_sha256",
        "recovered_evidence_sha256",
        "reference_logits_sha256",
        "recovered_logits_sha256",
        "sample_count",
        "loss_binary64",
        "accuracy_binary64",
        "macro_f1_binary64",
        "exact_logits_match",
    )
)
_RESOURCES_FIELDS: Final = frozenset(
    (
        "dataset_commit",
        "dataset_files",
        "checkpoint_object_count",
        "checkpoint_bytes",
        "application_ipc_bytes",
        "timings",
    )
)
_DATASET_FILE_FIELDS: Final = frozenset(("filename", "sha256", "compressed_bytes"))
_TIMINGS_FIELDS: Final = frozenset(
    (
        "baseline_seconds_binary64",
        "fault_seconds_binary64",
        "recovery_seconds_binary64",
        "reshard_seconds_binary64",
        "continuation_seconds_binary64",
    )
)
_ENVIRONMENT_FIELDS: Final = frozenset(
    (
        "git_revision",
        "git_dirty",
        "python_version",
        "torch_version",
        "platform",
        "kernel",
        "cpu_count",
        "intra_op_threads",
        "inter_op_threads",
    )
)
_RESULT_FIELDS: Final = frozenset(("status",))

AuditRecoverySource: TypeAlias = str


class AuditError(RuntimeError):
    """Base class for killer-demo audit failures."""


class AuditSchemaError(AuditError, ValueError):
    """The audit DTO or canonical wire document violates the frozen v1 schema."""


class AuditFilesystemError(AuditError):
    """Private audit publication or file verification failed."""


class AuditPublicationUncertainError(AuditFilesystemError):
    """The audit is visible, but final directory durability could not be proven."""


class AuditWorkerGroup(StrEnum):
    """Every distinct direct-worker launch whose exits are demo evidence."""

    W4_COLD = "w4-cold"
    W4_STEP2 = "w4-step2"
    W4_STEP3 = "w4-step3"
    W4_RECOVERED = "w4-recovered"
    W3_CONTINUATION = "w3-continuation"


_WORKER_GROUPS_BY_MEMBERSHIP_EPOCH: Final = (
    AuditWorkerGroup.W4_COLD,
    AuditWorkerGroup.W4_STEP2,
    AuditWorkerGroup.W4_STEP3,
    AuditWorkerGroup.W4_RECOVERED,
    AuditWorkerGroup.W3_CONTINUATION,
)
_KILLER_DEMO_SESSION_DOMAIN: Final = b"SHARDLIFT-KILLER-DEMO-SESSION-V1\x00"


_CANONICAL_WORKER_ORDER: Final = tuple(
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


class AuditNonclaim(StrEnum):
    """Claims that the v0.1 local killer demo explicitly does not make."""

    LOCAL_LINUX_ONLY = "local-linux-only"
    PROCESS_CRASH_NOT_POWER_LOSS = "process-crash-not-power-loss"
    COOPERATING_WRITER_LOCK = "cooperating-writer-lock"
    CPU_ONLY = "cpu-only"
    NO_WALL_CLOCK_PERFORMANCE_CLAIM = "no-wall-clock-performance-claim"
    OFFLINE_RESHARD_NOT_LIVE_ELASTICITY = "offline-reshard-not-live-elasticity"
    SHA256_INTEGRITY_NOT_SIGNATURE_OR_ROLLBACK_ANCHOR = (
        "sha256-integrity-not-signature-or-rollback-anchor"
    )
    NO_MULTI_NODE_NETWORK_FILESYSTEM_OR_OBJECT_STORE = (
        "no-multi-node-network-filesystem-or-object-store"
    )


REQUIRED_NONCLAIMS: Final = tuple(AuditNonclaim)


def _exact_instance(value: object, expected: type[object], *, name: str) -> None:
    if type(value) is not expected:
        raise AuditSchemaError(f"{name} must be an exact {expected.__name__}")


def _plain_integer(
    value: object,
    *,
    name: str,
    minimum: int = 0,
    maximum: int = AUDIT_MAX_INTEGER,
) -> int:
    if type(value) is not int:
        raise AuditSchemaError(f"{name} must be a plain integer")
    integer = value
    if integer < minimum or integer > maximum:
        raise AuditSchemaError(f"{name} must be in [{minimum}, {maximum}]")
    return integer


def _exact_boolean(value: object, *, name: str) -> bool:
    if type(value) is not bool:
        raise AuditSchemaError(f"{name} must be an exact boolean")
    return value


def _bounded_text(value: object, *, name: str, maximum_bytes: int = 512) -> str:
    if type(value) is not str:
        raise AuditSchemaError(f"{name} must be an exact string")
    text = value
    try:
        encoded = text.encode("utf-8", errors="strict")
    except UnicodeEncodeError as error:
        raise AuditSchemaError(f"{name} must contain valid Unicode scalars") from error
    if (
        not encoded
        or len(encoded) > maximum_bytes
        or any(ord(character) < 0x20 for character in text)
    ):
        raise AuditSchemaError(f"{name} must contain 1..{maximum_bytes} safe UTF-8 bytes")
    return text


def _lower_hex(value: object, *, name: str, length: int) -> str:
    if type(value) is not str:
        raise AuditSchemaError(f"{name} must be {length} lowercase hexadecimal characters")
    text = value
    if len(text) != length or any(character not in _LOWER_HEX for character in text):
        raise AuditSchemaError(f"{name} must be {length} lowercase hexadecimal characters")
    return text


def killer_demo_session_id(invocation_id: str, group: AuditWorkerGroup) -> str:
    """Derive the exact invocation-scoped session ID for one demo worker group."""

    invocation = _lower_hex(
        invocation_id,
        name="killer-demo invocation ID",
        length=32,
    )
    _exact_instance(group, AuditWorkerGroup, name="killer-demo worker group")
    packet = (
        _KILLER_DEMO_SESSION_DOMAIN
        + bytes.fromhex(invocation)
        + b"\x00"
        + group.value.encode("ascii")
    )
    return hashlib.sha256(packet).hexdigest()[:32]


def _digest(value: object, *, name: str) -> str:
    return _lower_hex(value, name=name, length=64)


def _finite_float(value: object, *, name: str, minimum: float = 0.0) -> float:
    if type(value) is not float:
        raise AuditSchemaError(f"{name} must be an exact binary64 value")
    number = value
    is_negative_zero = number == 0.0 and math.copysign(1.0, number) < 0.0
    if not math.isfinite(number) or number < minimum or (minimum >= 0.0 and is_negative_zero):
        raise AuditSchemaError(f"{name} must be finite and at least {minimum}")
    return number


def _unit_float(value: object, *, name: str) -> float:
    number = _finite_float(value, name=name)
    if number > 1.0:
        raise AuditSchemaError(f"{name} must be in [0.0, 1.0]")
    return number


def _binary64_from_document(value: object, *, name: str, unit: bool = False) -> float:
    if type(value) is not str:
        raise AuditSchemaError(f"{name} must use canonical binary64 spelling")
    spelling = value
    try:
        number = float.fromhex(spelling)
    except (OverflowError, ValueError) as error:
        raise AuditSchemaError(f"{name} must use canonical binary64 spelling") from error
    if number.hex() != spelling:
        raise AuditSchemaError(f"{name} must use canonical binary64 spelling")
    return _unit_float(number, name=name) if unit else _finite_float(number, name=name)


def _closed_mapping(
    value: object,
    *,
    name: str,
    fields: frozenset[str],
) -> dict[str, object]:
    if type(value) is not dict:
        raise AuditSchemaError(f"{name} must be an object")
    mapping = cast(dict[object, object], value)
    if not all(type(key) is str for key in mapping) or set(mapping) != fields:
        raise AuditSchemaError(f"{name} schema is closed and must contain exactly {sorted(fields)}")
    return cast(dict[str, object], mapping)


def _tuple_of_exact(
    value: object,
    expected: type[object],
    *,
    name: str,
    minimum: int,
    maximum: int,
) -> tuple[object, ...]:
    if type(value) is not tuple:
        raise AuditSchemaError(f"{name} must be an exact tuple")
    sequence = cast(tuple[object, ...], value)
    if len(sequence) < minimum or len(sequence) > maximum:
        raise AuditSchemaError(f"{name} must contain {minimum}..{maximum} items")
    if any(type(item) is not expected for item in sequence):
        raise AuditSchemaError(f"{name} items must be exact {expected.__name__} values")
    return sequence


def _utc_timestamp(value: object, *, name: str) -> str:
    text = _bounded_text(value, name=name, maximum_bytes=20)
    if (
        len(text) != 20
        or text[4] != "-"
        or text[7] != "-"
        or text[10] != "T"
        or text[13] != ":"
        or text[16] != ":"
        or text[19] != "Z"
        or not (
            text[0:4] + text[5:7] + text[8:10] + text[11:13] + text[14:16] + text[17:19]
        ).isdigit()
    ):
        raise AuditSchemaError(f"{name} must use YYYY-MM-DDTHH:MM:SSZ spelling")
    try:
        parsed = datetime.strptime(text, "%Y-%m-%dT%H:%M:%SZ")
    except ValueError as error:
        raise AuditSchemaError(f"{name} is not a valid UTC timestamp") from error
    if parsed.year < 1970:
        raise AuditSchemaError(f"{name} is outside the supported UTC timestamp range")
    return text


@dataclass(frozen=True, slots=True, kw_only=True)
class AuditContractEvidence:
    """Frozen contract identity plus the exact scope exclusions."""

    contract_sha256: str = AUDIT_CONTRACT_SHA256
    nonclaims: tuple[AuditNonclaim, ...] = REQUIRED_NONCLAIMS

    def __post_init__(self) -> None:
        _exact_instance(self, AuditContractEvidence, name="contract")
        digest = _digest(self.contract_sha256, name="contract.sha256")
        if not hmac.compare_digest(digest, AUDIT_CONTRACT_SHA256):
            raise AuditSchemaError("contract.sha256 must identify the frozen RFC 0001 v0.1 bytes")
        sequence = _tuple_of_exact(
            self.nonclaims,
            AuditNonclaim,
            name="contract.nonclaims",
            minimum=len(REQUIRED_NONCLAIMS),
            maximum=len(REQUIRED_NONCLAIMS),
        )
        if sequence != REQUIRED_NONCLAIMS:
            raise AuditSchemaError("contract.nonclaims must be the exact ordered v0.1 set")


@dataclass(frozen=True, slots=True, kw_only=True)
class AuditInvocation:
    """Bounded identity of the one public killer-demo invocation."""

    invocation_id: str
    argv_sha256: str
    started_at_utc: str
    finished_at_utc: str
    model_seed: int
    source_world_size: int = 4
    target_world_size: int = 3

    def __post_init__(self) -> None:
        _exact_instance(self, AuditInvocation, name="invocation")
        _lower_hex(self.invocation_id, name="invocation.id", length=32)
        _digest(self.argv_sha256, name="invocation.argv_sha256")
        started = _utc_timestamp(self.started_at_utc, name="invocation.started_at_utc")
        finished = _utc_timestamp(self.finished_at_utc, name="invocation.finished_at_utc")
        if finished < started:
            raise AuditSchemaError("invocation.finished_at_utc must not precede its start")
        if self.source_world_size != 4 or type(self.source_world_size) is not int:
            raise AuditSchemaError("invocation.source_world_size must be exactly 4")
        if self.target_world_size != 3 or type(self.target_world_size) is not int:
            raise AuditSchemaError("invocation.target_world_size must be exactly 3")
        _plain_integer(self.model_seed, name="invocation.model_seed")


@dataclass(frozen=True, slots=True, kw_only=True)
class AuditInputs:
    """Content identities that make the run reproducible and non-ambiguous."""

    run_id: str
    dataset_sha256: str
    configuration_sha256: str
    workload_sha256: str
    model_schema_sha256: str

    def __post_init__(self) -> None:
        _exact_instance(self, AuditInputs, name="inputs")
        _digest(self.run_id, name="inputs.run_id")
        _digest(self.dataset_sha256, name="inputs.dataset_sha256")
        _digest(self.configuration_sha256, name="inputs.configuration_sha256")
        _digest(self.workload_sha256, name="inputs.workload_sha256")
        schema = _digest(self.model_schema_sha256, name="inputs.model_schema_sha256")
        if not hmac.compare_digest(schema, _FROZEN_MODEL_SCHEMA_SHA256):
            raise AuditSchemaError("inputs.model_schema_sha256 must identify frozen ModelSpec")


def fault_transcript_sha256(events: tuple[CheckpointFaultEvent, ...]) -> str:
    """Hash an ordered sequence of exact canonical fault-event packets."""

    sequence = _tuple_of_exact(
        events,
        CheckpointFaultEvent,
        name="fault transcript",
        minimum=1,
        maximum=AUDIT_MAX_FAULT_EVENTS,
    )
    digest = hashlib.sha256(b"SHARDLIFT-FAULT-TRANSCRIPT-V1\x00")
    for raw_event in sequence:
        event = cast(CheckpointFaultEvent, raw_event)
        event.__post_init__()
        packet = encode_fault_event(event)
        digest.update(len(packet).to_bytes(4, "big"))
        digest.update(packet)
    return digest.hexdigest()


def killer_demo_fault_transcript(
    target_barrier: CheckpointBarrier,
) -> tuple[CheckpointFaultEvent, ...]:
    """Return the only production event prefix accepted by the v1 killer demo.

    The frozen writer emits generation 1 staging, then every canonical object
    (28 chunks times three object kinds) at all four persistence barriers,
    followed by manifest and commit barriers.  The deliberately unacknowledged
    target is either commit file-fsync (342 events) or commit rename (343).
    """

    if type(target_barrier) is not CheckpointBarrier or target_barrier not in (
        CheckpointBarrier.COMMIT_AFTER_FILE_FSYNC,
        CheckpointBarrier.COMMIT_AFTER_RENAME,
    ):
        raise AuditSchemaError("killer-demo target must be commit file-fsync or rename")
    events = [
        CheckpointFaultEvent(
            barrier=CheckpointBarrier.STAGING_CREATED,
            generation=1,
            occurrence=0,
        )
    ]
    for ordinal in range(_FROZEN_CHUNK_COUNT):
        for object_kind in _FAULT_OBJECT_KINDS:
            for barrier in _FAULT_OBJECT_BARRIERS:
                events.append(
                    CheckpointFaultEvent(
                        barrier=barrier,
                        generation=1,
                        occurrence=0,
                        ordinal=ordinal,
                        object_kind=object_kind,
                    )
                )
    events.extend(
        CheckpointFaultEvent(barrier=barrier, generation=1, occurrence=0)
        for barrier in _FAULT_MANIFEST_BARRIERS
    )
    events.extend(
        (
            CheckpointFaultEvent(
                barrier=CheckpointBarrier.COMMIT_MID_WRITE,
                generation=1,
                occurrence=0,
            ),
            CheckpointFaultEvent(
                barrier=CheckpointBarrier.COMMIT_AFTER_FILE_FSYNC,
                generation=1,
                occurrence=0,
            ),
        )
    )
    if target_barrier is CheckpointBarrier.COMMIT_AFTER_RENAME:
        events.append(
            CheckpointFaultEvent(
                barrier=CheckpointBarrier.COMMIT_AFTER_RENAME,
                generation=1,
                occurrence=0,
            )
        )
    return tuple(events)


@dataclass(frozen=True, slots=True, kw_only=True)
class AuditFaultEvidence:
    """The bounded observed event transcript and final no-ack kill decision."""

    transcript: tuple[CheckpointFaultEvent, ...]
    transcript_sha256: str
    acknowledged_events: int
    target_index: int
    target_ack: bool = False

    def __post_init__(self) -> None:
        _exact_instance(self, AuditFaultEvidence, name="fault")
        events = _tuple_of_exact(
            self.transcript,
            CheckpointFaultEvent,
            name="fault.transcript",
            minimum=1,
            maximum=AUDIT_MAX_FAULT_EVENTS,
        )
        for raw_event in events:
            cast(CheckpointFaultEvent, raw_event).__post_init__()
        target = cast(CheckpointFaultEvent, events[-1])
        try:
            expected = killer_demo_fault_transcript(target.barrier)
        except AuditSchemaError as error:
            raise AuditSchemaError(
                "fault transcript must end at an exact killer-demo commit target"
            ) from error
        if events != expected:
            raise AuditSchemaError(
                "fault transcript must equal the complete ordered production killer-demo prefix"
            )
        target_index = _plain_integer(
            self.target_index,
            name="fault.target_index",
            maximum=len(events) - 1,
        )
        acknowledged = _plain_integer(
            self.acknowledged_events,
            name="fault.acknowledged_events",
            maximum=len(events),
        )
        if target_index != len(events) - 1:
            raise AuditSchemaError("fault target must be the final observed transcript event")
        if acknowledged != target_index:
            raise AuditSchemaError("fault acknowledged_events must equal target_index")
        declared = _digest(self.transcript_sha256, name="fault.transcript_sha256")
        actual = fault_transcript_sha256(self.transcript)
        if not hmac.compare_digest(declared, actual):
            raise AuditSchemaError("fault transcript SHA-256 does not match its canonical packets")
        if self.target_ack is not False:
            raise AuditSchemaError("fault.target_ack must be exactly false")

    @property
    def event(self) -> CheckpointFaultEvent:
        """Return the final, deliberately unacknowledged target event."""

        return self.transcript[self.target_index]


@dataclass(frozen=True, slots=True, kw_only=True)
class AuditPublisherExit:
    """Evidence that the direct publisher child was SIGKILLed and reaped."""

    pid: int
    stderr_sha256: str
    stderr_bytes_seen: int
    returncode: int = -_SIGKILL
    signal: int = _SIGKILL
    reaped: bool = True
    stderr_truncated: bool = False
    stderr_complete: bool = True
    target_control_closed: bool = True

    def __post_init__(self) -> None:
        _exact_instance(self, AuditPublisherExit, name="processes.publisher")
        _plain_integer(self.pid, name="processes.publisher.pid", minimum=1)
        if type(self.returncode) is not int or self.returncode != -_SIGKILL:
            raise AuditSchemaError("processes.publisher.returncode must be exactly -9")
        if type(self.signal) is not int or self.signal != _SIGKILL:
            raise AuditSchemaError("processes.publisher.signal must be exactly SIGKILL (9)")
        if self.reaped is not True:
            raise AuditSchemaError("processes.publisher.reaped must be exactly true")
        stderr_digest = _digest(
            self.stderr_sha256,
            name="processes.publisher.stderr_sha256",
        )
        stderr_bytes = _plain_integer(
            self.stderr_bytes_seen,
            name="processes.publisher.stderr_bytes_seen",
        )
        if stderr_bytes == 0 and not hmac.compare_digest(stderr_digest, _EMPTY_SHA256):
            raise AuditSchemaError("empty publisher stderr must use SHA-256 of empty bytes")
        if self.stderr_truncated is not False:
            raise AuditSchemaError("processes.publisher.stderr_truncated must be false")
        if self.stderr_complete is not True:
            raise AuditSchemaError("processes.publisher.stderr_complete must be true")
        if self.target_control_closed is not True:
            raise AuditSchemaError("processes.publisher.target_control_closed must be true")


@dataclass(frozen=True, slots=True, kw_only=True)
class AuditRecoveryExit:
    """Evidence that isolated recovery emitted one complete canonical record."""

    pid: int
    evidence_sha256: str
    evidence_bytes_seen: int
    stderr_sha256: str = _EMPTY_SHA256
    returncode: int = 0
    reaped: bool = True
    evidence_truncated: bool = False
    evidence_complete: bool = True
    stderr_bytes_seen: int = 0
    stderr_truncated: bool = False
    stderr_complete: bool = True
    output_closed: bool = True

    def __post_init__(self) -> None:
        _exact_instance(self, AuditRecoveryExit, name="processes.recovery")
        _plain_integer(self.pid, name="processes.recovery.pid", minimum=1)
        if type(self.returncode) is not int or self.returncode != 0:
            raise AuditSchemaError("processes.recovery.returncode must be exactly zero")
        if self.reaped is not True:
            raise AuditSchemaError("processes.recovery.reaped must be exactly true")
        _digest(self.evidence_sha256, name="processes.recovery.evidence_sha256")
        _plain_integer(
            self.evidence_bytes_seen,
            name="processes.recovery.evidence_bytes_seen",
            minimum=1,
        )
        if self.evidence_truncated is not False:
            raise AuditSchemaError("processes.recovery.evidence_truncated must be false")
        if self.evidence_complete is not True:
            raise AuditSchemaError("processes.recovery.evidence_complete must be true")
        stderr_digest = _digest(
            self.stderr_sha256,
            name="processes.recovery.stderr_sha256",
        )
        if not hmac.compare_digest(stderr_digest, _EMPTY_SHA256):
            raise AuditSchemaError("processes.recovery.stderr_sha256 must identify empty bytes")
        if type(self.stderr_bytes_seen) is not int or self.stderr_bytes_seen != 0:
            raise AuditSchemaError("processes.recovery.stderr_bytes_seen must be exactly zero")
        if self.stderr_truncated is not False:
            raise AuditSchemaError("processes.recovery.stderr_truncated must be false")
        if self.stderr_complete is not True:
            raise AuditSchemaError("processes.recovery.stderr_complete must be true")
        if self.output_closed is not True:
            raise AuditSchemaError("processes.recovery.output_closed must be true")


@dataclass(frozen=True, slots=True, kw_only=True)
class AuditWorkerExit:
    """One successful, directly reaped worker exit in a named topology."""

    group: AuditWorkerGroup
    rank: int
    session_id: str
    membership_epoch: int
    run_id: str
    pid: int
    peer_pid: int
    peer_uid: int
    peer_gid: int
    sent_frame_bytes: int
    received_frame_bytes: int
    stderr_sha256: str
    stderr_bytes_seen: int
    returncode: int = 0
    reaped: bool = True
    stderr_truncated: bool = False
    stderr_complete: bool = True
    channel_closed: bool = True

    def __post_init__(self) -> None:
        _exact_instance(self, AuditWorkerExit, name="worker exit")
        _exact_instance(self.group, AuditWorkerGroup, name="worker.group")
        world_size = 3 if self.group is AuditWorkerGroup.W3_CONTINUATION else 4
        _plain_integer(self.rank, name="worker.rank", maximum=world_size - 1)
        _lower_hex(self.session_id, name="worker.session_id", length=32)
        membership_epoch = _plain_integer(
            self.membership_epoch,
            name="worker.membership_epoch",
            maximum=4,
        )
        if self.group is not _WORKER_GROUPS_BY_MEMBERSHIP_EPOCH[membership_epoch]:
            raise AuditSchemaError("worker.membership_epoch does not match its canonical group")
        _digest(self.run_id, name="worker.run_id")
        pid = _plain_integer(self.pid, name="worker.pid", minimum=1)
        peer_pid = _plain_integer(self.peer_pid, name="worker.peer_pid", minimum=1)
        if peer_pid != pid:
            raise AuditSchemaError("worker.peer_pid must equal the direct child pid")
        _plain_integer(self.peer_uid, name="worker.peer_uid")
        _plain_integer(self.peer_gid, name="worker.peer_gid")
        _plain_integer(self.sent_frame_bytes, name="worker.sent_frame_bytes", minimum=1)
        _plain_integer(self.received_frame_bytes, name="worker.received_frame_bytes", minimum=1)
        stderr_digest = _digest(self.stderr_sha256, name="worker.stderr_sha256")
        stderr_bytes = _plain_integer(self.stderr_bytes_seen, name="worker.stderr_bytes_seen")
        if stderr_bytes == 0 and not hmac.compare_digest(stderr_digest, _EMPTY_SHA256):
            raise AuditSchemaError("empty worker stderr must use SHA-256 of empty bytes")
        if type(self.returncode) is not int or self.returncode != 0:
            raise AuditSchemaError("worker.returncode must be exactly zero")
        if self.reaped is not True:
            raise AuditSchemaError("worker.reaped must be exactly true")
        if self.stderr_truncated is not False:
            raise AuditSchemaError("worker.stderr_truncated must be false")
        if self.stderr_complete is not True:
            raise AuditSchemaError("worker.stderr_complete must be true")
        if self.channel_closed is not True:
            raise AuditSchemaError("worker.channel_closed must be true")


@dataclass(frozen=True, slots=True, kw_only=True)
class AuditProcessEvidence:
    """All four complete W4 launches and the complete W3 continuation."""

    publisher: AuditPublisherExit
    recovery: AuditRecoveryExit
    workers: tuple[AuditWorkerExit, ...]

    def __post_init__(self) -> None:
        _exact_instance(self, AuditProcessEvidence, name="processes")
        _exact_instance(self.publisher, AuditPublisherExit, name="processes.publisher")
        self.publisher.__post_init__()
        _exact_instance(self.recovery, AuditRecoveryExit, name="processes.recovery")
        self.recovery.__post_init__()
        workers = _tuple_of_exact(
            self.workers,
            AuditWorkerExit,
            name="processes.workers",
            minimum=AUDIT_MAX_PROCESSES,
            maximum=AUDIT_MAX_PROCESSES,
        )
        actual_order = tuple(
            (cast(AuditWorkerExit, worker).group, cast(AuditWorkerExit, worker).rank)
            for worker in workers
        )
        if actual_order != _CANONICAL_WORKER_ORDER:
            raise AuditSchemaError("process workers must use exact canonical group/rank order")
        seen_ranks: set[tuple[AuditWorkerGroup, int]] = set()
        # Groups are fully reaped before the next launch, so the kernel may
        # legally recycle a numeric PID between groups.
        pids_by_group: dict[AuditWorkerGroup, set[int]] = {
            group: set() for group in AuditWorkerGroup
        }
        sessions_by_group: dict[AuditWorkerGroup, str] = {}
        for raw_worker in workers:
            worker = cast(AuditWorkerExit, raw_worker)
            worker.__post_init__()
            prior_session = sessions_by_group.setdefault(worker.group, worker.session_id)
            if not hmac.compare_digest(prior_session, worker.session_id):
                raise AuditSchemaError("each worker group must use one shared session ID")
            rank_identity = (worker.group, worker.rank)
            if rank_identity in seen_ranks or worker.pid in pids_by_group[worker.group]:
                raise AuditSchemaError("process evidence contains a duplicate process identity")
            seen_ranks.add(rank_identity)
            pids_by_group[worker.group].add(worker.pid)
        if len(set(sessions_by_group.values())) != len(AuditWorkerGroup):
            raise AuditSchemaError("every worker group must use a distinct session ID")
        if len({worker.run_id for worker in self.workers}) != 1:
            raise AuditSchemaError("all demo workers must use one shared run ID")
        expected_ranks = {
            AuditWorkerGroup.W4_COLD: set(range(4)),
            AuditWorkerGroup.W4_STEP2: set(range(4)),
            AuditWorkerGroup.W4_STEP3: set(range(4)),
            AuditWorkerGroup.W4_RECOVERED: set(range(4)),
            AuditWorkerGroup.W3_CONTINUATION: set(range(3)),
        }
        actual_ranks = {
            group: {worker.rank for worker in self.workers if worker.group is group}
            for group in AuditWorkerGroup
        }
        if actual_ranks != expected_ranks:
            raise AuditSchemaError("process evidence must contain every exact demo worker rank")
        if (
            len({worker.peer_uid for worker in self.workers}) != 1
            or len({worker.peer_gid for worker in self.workers}) != 1
        ):
            raise AuditSchemaError("all worker peer credentials must use one effective uid/gid")


@dataclass(frozen=True, slots=True, kw_only=True)
class AuditCheckpointIdentity:
    """One commit/manifest/logical-state identity in the demo lineage."""

    generation: int
    commit_sha256: str
    manifest_sha256: str
    logical_state_sha256: str
    world_size: int
    global_step: int

    def __post_init__(self) -> None:
        _exact_instance(self, AuditCheckpointIdentity, name="checkpoint identity")
        _plain_integer(self.generation, name="checkpoint.generation")
        _digest(self.commit_sha256, name="checkpoint.commit_sha256")
        _digest(self.manifest_sha256, name="checkpoint.manifest_sha256")
        _digest(self.logical_state_sha256, name="checkpoint.logical_state_sha256")
        _plain_integer(self.world_size, name="checkpoint.world_size", minimum=1, maximum=12)
        _plain_integer(self.global_step, name="checkpoint.global_step", minimum=1)


@dataclass(frozen=True, slots=True, kw_only=True)
class AuditCheckpointEvidence:
    """The complete genesis/candidate/recovery/reshard/final lineage proof."""

    genesis: AuditCheckpointIdentity
    candidate: AuditCheckpointIdentity
    reference: AuditCheckpointIdentity
    candidate_installed: bool
    selected: AuditCheckpointIdentity
    recovery_source: AuditRecoverySource
    latest_before_crash_commit_sha256: str
    latest_at_recovery_commit_sha256: str
    replayed_steps: int
    reshard: AuditCheckpointIdentity
    final: AuditCheckpointIdentity

    def __post_init__(self) -> None:
        _exact_instance(self, AuditCheckpointEvidence, name="checkpoints")
        for name in ("genesis", "candidate", "reference", "selected", "reshard", "final"):
            checkpoint = getattr(self, name)
            _exact_instance(checkpoint, AuditCheckpointIdentity, name=f"checkpoints.{name}")
            checkpoint.__post_init__()
        installed = _exact_boolean(
            self.candidate_installed,
            name="checkpoints.candidate_installed",
        )
        if type(self.recovery_source) is not str or self.recovery_source not in (
            "current",
            "stale",
        ):
            raise AuditSchemaError("checkpoints.recovery_source must be 'current' or 'stale'")
        before = _digest(
            self.latest_before_crash_commit_sha256,
            name="checkpoints.latest_before_crash_commit_sha256",
        )
        at_recovery = _digest(
            self.latest_at_recovery_commit_sha256,
            name="checkpoints.latest_at_recovery_commit_sha256",
        )
        replayed = _plain_integer(self.replayed_steps, name="checkpoints.replayed_steps", maximum=1)

        if self.genesis.generation != 0 or self.genesis.world_size != 4:
            raise AuditSchemaError("checkpoints.genesis must be W4 generation zero")
        if (
            self.candidate.generation != 1
            or self.candidate.world_size != 4
            or self.candidate.global_step != self.genesis.global_step + 1
        ):
            raise AuditSchemaError("checkpoints.candidate must be the next W4 training commit")
        expected_selected = self.candidate if installed else self.genesis
        expected_source = "stale" if installed else "current"
        expected_replayed = 0 if installed else 1
        if self.selected != expected_selected:
            raise AuditSchemaError("checkpoints.selected does not match crash visibility")
        if self.recovery_source != expected_source or replayed != expected_replayed:
            raise AuditSchemaError("checkpoint recovery source/replay evidence is inconsistent")
        if not hmac.compare_digest(before, self.genesis.commit_sha256) or not hmac.compare_digest(
            at_recovery,
            self.genesis.commit_sha256,
        ):
            raise AuditSchemaError("LATEST must remain bound to genesis at crash and recovery")
        if (
            self.reshard.generation != self.selected.generation + 1
            or self.reshard.world_size != 3
            or self.reshard.global_step != self.selected.global_step
            or not hmac.compare_digest(
                self.reshard.logical_state_sha256,
                self.selected.logical_state_sha256,
            )
        ):
            raise AuditSchemaError(
                "checkpoints.reshard must preserve the selected logical W4 state"
            )
        if (
            self.final.generation != self.reshard.generation + 1
            or self.final.world_size != 3
            or self.final.global_step != self.reshard.global_step + 1
        ):
            raise AuditSchemaError("checkpoints.final must be the next W3 training commit")
        if (
            self.reference.world_size != 4
            or self.reference.global_step != self.final.global_step
            or not hmac.compare_digest(
                self.reference.logical_state_sha256,
                self.final.logical_state_sha256,
            )
        ):
            raise AuditSchemaError(
                "checkpoints.reference must bind the final semantic state and step in W4"
            )
        installed_lineage: tuple[AuditCheckpointIdentity, ...]
        if installed:
            if (
                self.reference.generation != self.candidate.generation + 1
                or self.reference.global_step != self.candidate.global_step + 1
            ):
                raise AuditSchemaError(
                    "rename recovery reference must be the next W4 generation and step"
                )
            installed_lineage = (
                self.genesis,
                self.candidate,
                self.reference,
                self.reshard,
                self.final,
            )
        else:
            if self.reference != self.candidate:
                raise AuditSchemaError(
                    "file-fsync recovery reference must exactly equal the candidate"
                )
            installed_lineage = (self.genesis, self.candidate, self.reshard, self.final)
        if len({item.commit_sha256 for item in installed_lineage}) != len(installed_lineage):
            raise AuditSchemaError("distinct checkpoint stages must have distinct commit digests")
        if len({item.manifest_sha256 for item in installed_lineage}) != len(installed_lineage):
            raise AuditSchemaError("distinct checkpoint stages must have distinct manifest digests")


@dataclass(frozen=True, slots=True, kw_only=True)
class AuditLedgerEvidence:
    """Three topology-normalized cumulative traces through one final cursor.

    Every trace hashes the committed ``(epoch, batch, ordered sample_ids)``
    sequence from genesis through the same final cursor.  The uninterrupted
    baseline, crash recovery, and W4-to-W3 continuation must therefore match.
    """

    baseline_trace_sha256: str
    recovered_trace_sha256: str
    continued_trace_sha256: str
    next_cursor_sha256: str
    committed_batches: int
    replayed_batches: int

    def __post_init__(self) -> None:
        _exact_instance(self, AuditLedgerEvidence, name="ledger")
        baseline = _digest(self.baseline_trace_sha256, name="ledger.baseline_trace_sha256")
        recovered = _digest(self.recovered_trace_sha256, name="ledger.recovered_trace_sha256")
        continued = _digest(self.continued_trace_sha256, name="ledger.continued_trace_sha256")
        if not hmac.compare_digest(baseline, recovered) or not hmac.compare_digest(
            baseline,
            continued,
        ):
            raise AuditSchemaError(
                "all topology-normalized cumulative committed ledger traces must match"
            )
        _digest(self.next_cursor_sha256, name="ledger.next_cursor_sha256")
        _plain_integer(self.committed_batches, name="ledger.committed_batches", minimum=1)
        _plain_integer(self.replayed_batches, name="ledger.replayed_batches", maximum=1)


@dataclass(frozen=True, slots=True, kw_only=True)
class AuditStateIdentity:
    """Topology plus all four semantic roots for one verified state."""

    world_size: int
    model_state_sha256: str
    optimizer_state_sha256: str
    training_state_sha256: str
    logical_state_sha256: str

    def __post_init__(self) -> None:
        _exact_instance(self, AuditStateIdentity, name="state identity")
        _plain_integer(self.world_size, name="state.world_size", minimum=1, maximum=12)
        _digest(self.model_state_sha256, name="state.model_state_sha256")
        _digest(self.optimizer_state_sha256, name="state.optimizer_state_sha256")
        _digest(self.training_state_sha256, name="state.training_state_sha256")
        _digest(self.logical_state_sha256, name="state.logical_state_sha256")


@dataclass(frozen=True, slots=True, kw_only=True)
class AuditStates:
    """W4 selection, reshard, and independently continued W4/W3 roots."""

    selected_w4: AuditStateIdentity
    resharded_w3: AuditStateIdentity
    recovered_w4: AuditStateIdentity
    final_w3: AuditStateIdentity

    def __post_init__(self) -> None:
        _exact_instance(self, AuditStates, name="states")
        for name in ("selected_w4", "resharded_w3", "recovered_w4", "final_w3"):
            state = getattr(self, name)
            _exact_instance(state, AuditStateIdentity, name=f"states.{name}")
            state.__post_init__()
        if self.selected_w4.world_size != 4:
            raise AuditSchemaError("states.selected_w4 must have world size 4")
        if self.recovered_w4.world_size != 4:
            raise AuditSchemaError("states.recovered_w4 must have world size 4")
        if self.resharded_w3.world_size != 3 or self.final_w3.world_size != 3:
            raise AuditSchemaError("states W3 records must have world size 3")
        if (
            self.selected_w4.model_state_sha256 != self.resharded_w3.model_state_sha256
            or self.selected_w4.optimizer_state_sha256 != self.resharded_w3.optimizer_state_sha256
            or self.selected_w4.training_state_sha256 != self.resharded_w3.training_state_sha256
            or self.selected_w4.logical_state_sha256 != self.resharded_w3.logical_state_sha256
        ):
            raise AuditSchemaError("offline W4-to-W3 reshard must preserve all semantic roots")
        if (
            self.recovered_w4.model_state_sha256 != self.final_w3.model_state_sha256
            or self.recovered_w4.optimizer_state_sha256 != self.final_w3.optimizer_state_sha256
            or self.recovered_w4.training_state_sha256 != self.final_w3.training_state_sha256
            or self.recovered_w4.logical_state_sha256 != self.final_w3.logical_state_sha256
        ):
            raise AuditSchemaError(
                "independently recovered W4 and final W3 must have identical semantic roots"
            )


@dataclass(frozen=True, slots=True, kw_only=True)
class AuditEvaluation:
    """Fixed-probe logits identity and bounded final quality metrics."""

    probe_sha256: str
    reference_evidence_sha256: str
    recovered_evidence_sha256: str
    reference_logits_sha256: str
    recovered_logits_sha256: str
    sample_count: int
    loss: float
    accuracy: float
    macro_f1: float
    exact_logits_match: bool = True

    def __post_init__(self) -> None:
        _exact_instance(self, AuditEvaluation, name="evaluation")
        _digest(self.probe_sha256, name="evaluation.probe_sha256")
        _digest(self.reference_evidence_sha256, name="evaluation.reference_evidence_sha256")
        _digest(self.recovered_evidence_sha256, name="evaluation.recovered_evidence_sha256")
        reference = _digest(
            self.reference_logits_sha256,
            name="evaluation.reference_logits_sha256",
        )
        recovered = _digest(
            self.recovered_logits_sha256,
            name="evaluation.recovered_logits_sha256",
        )
        if (
            _plain_integer(self.sample_count, name="evaluation.sample_count", minimum=1)
            != TEST_IMAGES_RESOURCE.expected_count
        ):
            raise AuditSchemaError("evaluation.sample_count must cover all 10,000 test samples")
        _finite_float(self.loss, name="evaluation.loss")
        _unit_float(self.accuracy, name="evaluation.accuracy")
        _unit_float(self.macro_f1, name="evaluation.macro_f1")
        if self.exact_logits_match is not True or not hmac.compare_digest(reference, recovered):
            raise AuditSchemaError(
                "evaluation logits must match their fixed-probe reference exactly"
            )


def _audit_evaluation_summary(
    reference_evidence: object,
    recovered_evidence: object,
    *,
    require_evaluator_origin: bool,
) -> AuditEvaluation:
    from shardlift.evaluation import (
        EvaluationError,
        EvaluationEvidence,
        encode_evaluation_evidence,
    )

    if (
        type(reference_evidence) is not EvaluationEvidence
        or type(recovered_evidence) is not EvaluationEvidence
    ):
        raise AuditSchemaError("evaluation summaries require exact factory-created evidence")
    reference = reference_evidence
    recovered = recovered_evidence
    if require_evaluator_origin and (
        reference.produced_by_evaluator is not True or recovered.produced_by_evaluator is not True
    ):
        raise AuditSchemaError(
            "public audit construction requires evaluator-produced evidence; "
            "this diagnostic origin gate is not an authenticity claim"
        )
    try:
        reference_bytes = encode_evaluation_evidence(reference)
        recovered_bytes = encode_evaluation_evidence(recovered)
    except (EvaluationError, TypeError, ValueError) as error:
        raise AuditSchemaError("evaluation evidence failed its deep verifier") from error

    comparable_fields = (
        "run_id",
        "global_step",
        "config_sha256",
        "dataset_sha256",
        "model_schema_sha256",
        "model_state_sha256",
        "optimizer_state_sha256",
        "training_state_sha256",
        "logical_state_sha256",
        "evaluation_pixels_sha256",
        "evaluation_labels_sha256",
        "sample_count",
        "correct_count",
        "loss_hex",
        "accuracy_hex",
        "per_class_f1_hex",
        "macro_f1_hex",
        "confusion_matrix",
        "probe_sample_ids",
        "probe_targets",
        "probe_predictions",
        "probe_logits_sha256",
        "probe_logits_hex",
    )
    if any(getattr(reference, name) != getattr(recovered, name) for name in comparable_fields):
        raise AuditSchemaError(
            "reference and recovered evaluation evidence must be semantically identical"
        )
    probe_identity: dict[str, JSONValue] = {
        "schema": "shardlift.fixed-probe.identity.v1",
        "evaluation_pixels_sha256": recovered.evaluation_pixels_sha256,
        "evaluation_labels_sha256": recovered.evaluation_labels_sha256,
        "sample_ids": list(recovered.probe_sample_ids),
        "targets": list(recovered.probe_targets),
    }
    return AuditEvaluation(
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


def audit_evaluation_from_evidence(
    reference_evidence: object,
    recovered_evidence: object,
) -> AuditEvaluation:
    """Build a summary from two records produced by the evaluator in this process.

    The origin requirement is a diagnostic misuse gate, not authentication.
    Callers handling persisted evidence must first use
    :func:`shardlift.evaluation.verify_evaluation_evidence` against trusted
    checkpoint, expectation, workload, and cache inputs.  The import remains
    local so importing :mod:`shardlift.audit` stays Torch-free.
    """

    return _audit_evaluation_summary(
        reference_evidence,
        recovered_evidence,
        require_evaluator_origin=True,
    )


def verify_audit_evaluation_binding(
    audit: KillerDemoAudit,
    reference_evidence: object,
    recovered_evidence: object,
) -> AuditEvaluation:
    """Structurally verify adjacent evidence and bind its bytes to one audit.

    This integrity check validates canonical evaluation records, both stored
    evidence digests, semantic equality, and the recovered final-checkpoint
    binding.  It does *not* recompute ML evaluation and does not authenticate
    provenance.  Trusted persisted verification requires callers to invoke
    :func:`shardlift.evaluation.verify_evaluation_evidence` first.
    """

    if type(audit) is not KillerDemoAudit:
        raise AuditSchemaError("evaluation verification requires an exact KillerDemoAudit")
    audit.__post_init__()
    from shardlift.evaluation import (
        EvaluationError,
        EvaluationEvidence,
        decode_evaluation_evidence,
    )

    def load(value: object, *, name: str) -> EvaluationEvidence:
        if type(value) is EvaluationEvidence:
            return value
        if type(value) is not bytes:
            raise AuditSchemaError(f"{name} must be exact evaluation evidence bytes or DTO")
        try:
            return decode_evaluation_evidence(value)
        except (EvaluationError, TypeError, ValueError) as error:
            raise AuditSchemaError(f"{name} failed evaluation evidence verification") from error

    reference = load(reference_evidence, name="reference_evidence")
    recovered = load(recovered_evidence, name="recovered_evidence")
    summary = _audit_evaluation_summary(
        reference,
        recovered,
        require_evaluator_origin=False,
    )
    if summary != audit.body.evaluation:
        raise AuditSchemaError("adjacent evaluation evidence does not match the audit summary")

    expected = audit.body

    def evidence_binding(value: EvaluationEvidence) -> tuple[object, ...]:
        return (
            value.run_id,
            value.config_sha256,
            value.dataset_sha256,
            value.model_schema_sha256,
            value.source_generation,
            value.source_commit_sha256,
            value.source_manifest_sha256,
            value.global_step,
            value.model_state_sha256,
            value.optimizer_state_sha256,
            value.training_state_sha256,
            value.logical_state_sha256,
        )

    reference_binding = (
        expected.inputs.run_id,
        expected.inputs.configuration_sha256,
        expected.inputs.dataset_sha256,
        expected.inputs.model_schema_sha256,
        expected.checkpoints.reference.generation,
        expected.checkpoints.reference.commit_sha256,
        expected.checkpoints.reference.manifest_sha256,
        expected.checkpoints.reference.global_step,
        expected.states.final_w3.model_state_sha256,
        expected.states.final_w3.optimizer_state_sha256,
        expected.states.final_w3.training_state_sha256,
        expected.states.final_w3.logical_state_sha256,
    )
    if evidence_binding(reference) != reference_binding:
        raise AuditSchemaError(
            "reference evaluation evidence is not bound to the W4 reference checkpoint"
        )
    recovered_binding = (
        expected.inputs.run_id,
        expected.inputs.configuration_sha256,
        expected.inputs.dataset_sha256,
        expected.inputs.model_schema_sha256,
        expected.checkpoints.final.generation,
        expected.checkpoints.final.commit_sha256,
        expected.checkpoints.final.manifest_sha256,
        expected.checkpoints.final.global_step,
        expected.states.final_w3.model_state_sha256,
        expected.states.final_w3.optimizer_state_sha256,
        expected.states.final_w3.training_state_sha256,
        expected.states.final_w3.logical_state_sha256,
    )
    if evidence_binding(recovered) != recovered_binding:
        raise AuditSchemaError("recovered evaluation evidence is not bound to the final checkpoint")
    return summary


@dataclass(frozen=True, slots=True, kw_only=True)
class AuditDatasetFile:
    """One exact pinned Fashion-MNIST compressed resource."""

    filename: str
    sha256: str
    compressed_bytes: int

    def __post_init__(self) -> None:
        _exact_instance(self, AuditDatasetFile, name="dataset file")
        _bounded_text(self.filename, name="dataset_file.filename", maximum_bytes=128)
        _digest(self.sha256, name="dataset_file.sha256")
        _plain_integer(
            self.compressed_bytes,
            name="dataset_file.compressed_bytes",
            minimum=1,
            maximum=AUDIT_MAX_RESOURCE_BYTES,
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class AuditTimings:
    """Raw wall-clock observations; v0.1 makes no performance threshold claim."""

    baseline_seconds: float
    fault_seconds: float
    recovery_seconds: float
    reshard_seconds: float
    continuation_seconds: float

    def __post_init__(self) -> None:
        _exact_instance(self, AuditTimings, name="resources.timings")
        for name in (
            "baseline_seconds",
            "fault_seconds",
            "recovery_seconds",
            "reshard_seconds",
            "continuation_seconds",
        ):
            _finite_float(getattr(self, name), name=f"resources.timings.{name}")


@dataclass(frozen=True, slots=True, kw_only=True)
class AuditResources:
    """Pinned dataset files plus bounded storage, IPC, object, and timing evidence."""

    dataset_files: tuple[AuditDatasetFile, ...]
    checkpoint_object_count: int
    checkpoint_bytes: int
    application_ipc_bytes: int
    timings: AuditTimings
    dataset_commit: str = FASHION_MNIST_COMMIT

    def __post_init__(self) -> None:
        _exact_instance(self, AuditResources, name="resources")
        if self.dataset_commit != FASHION_MNIST_COMMIT or type(self.dataset_commit) is not str:
            raise AuditSchemaError(
                "resources.dataset_commit must be the pinned Fashion-MNIST commit"
            )
        files = _tuple_of_exact(
            self.dataset_files,
            AuditDatasetFile,
            name="resources.dataset_files",
            minimum=len(FASHION_MNIST_RESOURCES),
            maximum=len(FASHION_MNIST_RESOURCES),
        )
        for raw_file, resource in zip(files, FASHION_MNIST_RESOURCES, strict=True):
            dataset_file = cast(AuditDatasetFile, raw_file)
            dataset_file.__post_init__()
            if dataset_file.filename != resource.filename or not hmac.compare_digest(
                dataset_file.sha256,
                resource.sha256,
            ):
                raise AuditSchemaError(
                    "resources.dataset_files must be the exact pinned ordered set"
                )
            if dataset_file.compressed_bytes > resource.max_compressed_bytes:
                raise AuditSchemaError("a dataset file exceeds its pinned compressed-byte budget")
        _plain_integer(
            self.checkpoint_object_count,
            name="resources.checkpoint_object_count",
            minimum=1,
            maximum=1_000_000,
        )
        _plain_integer(self.checkpoint_bytes, name="resources.checkpoint_bytes", minimum=1)
        _plain_integer(
            self.application_ipc_bytes, name="resources.application_ipc_bytes", minimum=1
        )
        _exact_instance(self.timings, AuditTimings, name="resources.timings")
        self.timings.__post_init__()


@dataclass(frozen=True, slots=True, kw_only=True)
class AuditEnvironment:
    """Git and platform identity needed to interpret one local evidence run."""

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
        _exact_instance(self, AuditEnvironment, name="environment")
        _lower_hex(self.git_revision, name="environment.git_revision", length=40)
        _exact_boolean(self.git_dirty, name="environment.git_dirty")
        _bounded_text(self.python_version, name="environment.python_version", maximum_bytes=64)
        _bounded_text(self.torch_version, name="environment.torch_version", maximum_bytes=64)
        _bounded_text(self.platform, name="environment.platform", maximum_bytes=256)
        _bounded_text(self.kernel, name="environment.kernel", maximum_bytes=256)
        _plain_integer(self.cpu_count, name="environment.cpu_count", minimum=1, maximum=1_048_576)
        if self.intra_op_threads != 1 or type(self.intra_op_threads) is not int:
            raise AuditSchemaError("environment.intra_op_threads must be exactly 1")
        if self.inter_op_threads != 1 or type(self.inter_op_threads) is not int:
            raise AuditSchemaError("environment.inter_op_threads must be exactly 1")


@dataclass(frozen=True, slots=True, kw_only=True)
class AuditResult:
    """A verified v1 audit can record only the successful terminal result."""

    def __post_init__(self) -> None:
        _exact_instance(self, AuditResult, name="result")


@dataclass(frozen=True, slots=True, kw_only=True)
class KillerDemoAuditBody:
    """The exact 12-section killer-demo audit body."""

    contract: AuditContractEvidence
    invocation: AuditInvocation
    inputs: AuditInputs
    fault: AuditFaultEvidence
    processes: AuditProcessEvidence
    checkpoints: AuditCheckpointEvidence
    ledger: AuditLedgerEvidence
    states: AuditStates
    evaluation: AuditEvaluation
    resources: AuditResources
    environment: AuditEnvironment
    result: AuditResult

    def __post_init__(self) -> None:
        _exact_instance(self, KillerDemoAuditBody, name="audit body")
        sections = (
            ("contract", self.contract, AuditContractEvidence),
            ("invocation", self.invocation, AuditInvocation),
            ("inputs", self.inputs, AuditInputs),
            ("fault", self.fault, AuditFaultEvidence),
            ("processes", self.processes, AuditProcessEvidence),
            ("checkpoints", self.checkpoints, AuditCheckpointEvidence),
            ("ledger", self.ledger, AuditLedgerEvidence),
            ("states", self.states, AuditStates),
            ("evaluation", self.evaluation, AuditEvaluation),
            ("resources", self.resources, AuditResources),
            ("environment", self.environment, AuditEnvironment),
            ("result", self.result, AuditResult),
        )
        for name, section, expected in sections:
            _exact_instance(section, expected, name=name)
            section.__post_init__()

        for worker in self.processes.workers:
            expected_session = killer_demo_session_id(
                self.invocation.invocation_id,
                worker.group,
            )
            if not hmac.compare_digest(worker.session_id, expected_session):
                raise AuditSchemaError(
                    "worker session ID is not bound to the invocation and canonical group"
                )
            if not hmac.compare_digest(worker.run_id, self.inputs.run_id):
                raise AuditSchemaError("worker run ID is not bound to audit inputs.run_id")

        for name in ("selected_w4", "resharded_w3", "recovered_w4", "final_w3"):
            state = getattr(self.states, name)
            expected_training = training_state_root_from_roots(
                state.model_state_sha256,
                state.optimizer_state_sha256,
                _FROZEN_STATE_ROOTS,
            )
            if not hmac.compare_digest(state.training_state_sha256, expected_training):
                raise AuditSchemaError(
                    f"states.{name}.training_state_sha256 is not derived from its roots"
                )

        final = self.states.final_w3
        expected_final_logical = logical_run_state_root(
            run_id=self.inputs.run_id,
            config_sha256=self.inputs.configuration_sha256,
            dataset_sha256=self.inputs.dataset_sha256,
            model_schema_sha256=self.inputs.model_schema_sha256,
            global_step=self.checkpoints.final.global_step,
            next_cursor_sha256=self.ledger.next_cursor_sha256,
            model_root=final.model_state_sha256,
            optimizer_root=final.optimizer_state_sha256,
        )
        if not hmac.compare_digest(final.logical_state_sha256, expected_final_logical):
            raise AuditSchemaError(
                "states.final_w3.logical_state_sha256 is not bound to inputs, step, cursor, and roots"
            )
        if self.fault.event.generation != self.checkpoints.candidate.generation:
            raise AuditSchemaError("fault generation must identify the candidate checkpoint")
        expected_barrier = (
            CheckpointBarrier.COMMIT_AFTER_RENAME
            if self.checkpoints.candidate_installed
            else CheckpointBarrier.COMMIT_AFTER_FILE_FSYNC
        )
        if self.fault.event.barrier is not expected_barrier:
            raise AuditSchemaError("fault target barrier does not match candidate visibility")
        if self.ledger.replayed_batches != self.checkpoints.replayed_steps:
            raise AuditSchemaError(
                "ledger replay count must equal checkpoint recovery replay evidence"
            )
        if self.ledger.committed_batches != self.checkpoints.final.global_step:
            raise AuditSchemaError(
                "ledger.committed_batches must equal the final checkpoint global step"
            )
        expected_ipc_bytes = sum(
            worker.sent_frame_bytes + worker.received_frame_bytes
            for worker in self.processes.workers
        )
        if self.resources.application_ipc_bytes != expected_ipc_bytes:
            raise AuditSchemaError(
                "resources.application_ipc_bytes must equal all worker frame bytes"
            )
        bindings = (
            (
                self.states.selected_w4.logical_state_sha256,
                self.checkpoints.selected.logical_state_sha256,
                "selected W4",
            ),
            (
                self.states.resharded_w3.logical_state_sha256,
                self.checkpoints.reshard.logical_state_sha256,
                "resharded W3",
            ),
            (
                self.states.final_w3.logical_state_sha256,
                self.checkpoints.final.logical_state_sha256,
                "final W3",
            ),
        )
        for state_digest, checkpoint_digest, name in bindings:
            if not hmac.compare_digest(state_digest, checkpoint_digest):
                raise AuditSchemaError(f"{name} state root is not checkpoint-bound")


@dataclass(frozen=True, slots=True, kw_only=True)
class KillerDemoAudit:
    """One immutable audit whose body digest is derived, never caller supplied."""

    body: KillerDemoAuditBody

    def __post_init__(self) -> None:
        _exact_instance(self, KillerDemoAudit, name="audit")
        _exact_instance(self.body, KillerDemoAuditBody, name="audit.body")
        self.body.__post_init__()

    @property
    def body_sha256(self) -> str:
        """Return the SHA-256 of the exact canonical body bytes."""

        return hashlib.sha256(encode_audit_body(self.body)).hexdigest()


def _fault_event_document(value: CheckpointFaultEvent) -> dict[str, JSONValue]:
    value.__post_init__()
    return {
        "barrier": value.barrier.value,
        "generation": value.generation,
        "occurrence": value.occurrence,
        "ordinal": value.ordinal,
        "object_kind": value.object_kind,
    }


def _checkpoint_document(value: AuditCheckpointIdentity) -> dict[str, JSONValue]:
    value.__post_init__()
    return {
        "generation": value.generation,
        "commit_sha256": value.commit_sha256,
        "manifest_sha256": value.manifest_sha256,
        "logical_state_sha256": value.logical_state_sha256,
        "world_size": value.world_size,
        "global_step": value.global_step,
    }


def _state_document(value: AuditStateIdentity) -> dict[str, JSONValue]:
    value.__post_init__()
    return {
        "world_size": value.world_size,
        "model_state_sha256": value.model_state_sha256,
        "optimizer_state_sha256": value.optimizer_state_sha256,
        "training_state_sha256": value.training_state_sha256,
        "logical_state_sha256": value.logical_state_sha256,
    }


def _body_document(value: KillerDemoAuditBody) -> dict[str, JSONValue]:
    value.__post_init__()
    return {
        "contract": {
            "id": AUDIT_CONTRACT,
            "sha256": value.contract.contract_sha256,
            "nonclaims": [item.value for item in value.contract.nonclaims],
        },
        "invocation": {
            "id": value.invocation.invocation_id,
            "command": "killer-demo",
            "argv_sha256": value.invocation.argv_sha256,
            "started_at_utc": value.invocation.started_at_utc,
            "finished_at_utc": value.invocation.finished_at_utc,
            "source_world_size": value.invocation.source_world_size,
            "target_world_size": value.invocation.target_world_size,
            "model_seed": value.invocation.model_seed,
        },
        "inputs": {
            "run_id": value.inputs.run_id,
            "dataset_sha256": value.inputs.dataset_sha256,
            "configuration_sha256": value.inputs.configuration_sha256,
            "workload_sha256": value.inputs.workload_sha256,
            "model_schema_sha256": value.inputs.model_schema_sha256,
        },
        "fault": {
            "transcript": [_fault_event_document(event) for event in value.fault.transcript],
            "transcript_sha256": value.fault.transcript_sha256,
            "acknowledged_events": value.fault.acknowledged_events,
            "target_index": value.fault.target_index,
            "target_ack": value.fault.target_ack,
        },
        "processes": {
            "publisher": {
                "pid": value.processes.publisher.pid,
                "returncode": value.processes.publisher.returncode,
                "signal": value.processes.publisher.signal,
                "reaped": value.processes.publisher.reaped,
                "stderr_sha256": value.processes.publisher.stderr_sha256,
                "stderr_bytes_seen": value.processes.publisher.stderr_bytes_seen,
                "stderr_truncated": value.processes.publisher.stderr_truncated,
                "stderr_complete": value.processes.publisher.stderr_complete,
                "target_control_closed": value.processes.publisher.target_control_closed,
            },
            "recovery": {
                "pid": value.processes.recovery.pid,
                "returncode": value.processes.recovery.returncode,
                "reaped": value.processes.recovery.reaped,
                "evidence_sha256": value.processes.recovery.evidence_sha256,
                "evidence_bytes_seen": value.processes.recovery.evidence_bytes_seen,
                "evidence_truncated": value.processes.recovery.evidence_truncated,
                "evidence_complete": value.processes.recovery.evidence_complete,
                "stderr_sha256": value.processes.recovery.stderr_sha256,
                "stderr_bytes_seen": value.processes.recovery.stderr_bytes_seen,
                "stderr_truncated": value.processes.recovery.stderr_truncated,
                "stderr_complete": value.processes.recovery.stderr_complete,
                "output_closed": value.processes.recovery.output_closed,
            },
            "workers": [
                {
                    "group": worker.group.value,
                    "rank": worker.rank,
                    "session_id": worker.session_id,
                    "membership_epoch": worker.membership_epoch,
                    "run_id": worker.run_id,
                    "pid": worker.pid,
                    "peer_pid": worker.peer_pid,
                    "peer_uid": worker.peer_uid,
                    "peer_gid": worker.peer_gid,
                    "returncode": worker.returncode,
                    "reaped": worker.reaped,
                    "sent_frame_bytes": worker.sent_frame_bytes,
                    "received_frame_bytes": worker.received_frame_bytes,
                    "stderr_sha256": worker.stderr_sha256,
                    "stderr_bytes_seen": worker.stderr_bytes_seen,
                    "stderr_truncated": worker.stderr_truncated,
                    "stderr_complete": worker.stderr_complete,
                    "channel_closed": worker.channel_closed,
                }
                for worker in value.processes.workers
            ],
        },
        "checkpoints": {
            "genesis": _checkpoint_document(value.checkpoints.genesis),
            "candidate": _checkpoint_document(value.checkpoints.candidate),
            "reference": _checkpoint_document(value.checkpoints.reference),
            "candidate_installed": value.checkpoints.candidate_installed,
            "selected": _checkpoint_document(value.checkpoints.selected),
            "recovery_source": value.checkpoints.recovery_source,
            "latest_before_crash_commit_sha256": (
                value.checkpoints.latest_before_crash_commit_sha256
            ),
            "latest_at_recovery_commit_sha256": (
                value.checkpoints.latest_at_recovery_commit_sha256
            ),
            "replayed_steps": value.checkpoints.replayed_steps,
            "reshard": _checkpoint_document(value.checkpoints.reshard),
            "final": _checkpoint_document(value.checkpoints.final),
        },
        "ledger": {
            "baseline_trace_sha256": value.ledger.baseline_trace_sha256,
            "recovered_trace_sha256": value.ledger.recovered_trace_sha256,
            "continued_trace_sha256": value.ledger.continued_trace_sha256,
            "next_cursor_sha256": value.ledger.next_cursor_sha256,
            "committed_batches": value.ledger.committed_batches,
            "replayed_batches": value.ledger.replayed_batches,
        },
        "states": {
            "selected_w4": _state_document(value.states.selected_w4),
            "resharded_w3": _state_document(value.states.resharded_w3),
            "recovered_w4": _state_document(value.states.recovered_w4),
            "final_w3": _state_document(value.states.final_w3),
        },
        "evaluation": {
            "probe_sha256": value.evaluation.probe_sha256,
            "reference_evidence_sha256": value.evaluation.reference_evidence_sha256,
            "recovered_evidence_sha256": value.evaluation.recovered_evidence_sha256,
            "reference_logits_sha256": value.evaluation.reference_logits_sha256,
            "recovered_logits_sha256": value.evaluation.recovered_logits_sha256,
            "sample_count": value.evaluation.sample_count,
            "loss_binary64": value.evaluation.loss.hex(),
            "accuracy_binary64": value.evaluation.accuracy.hex(),
            "macro_f1_binary64": value.evaluation.macro_f1.hex(),
            "exact_logits_match": value.evaluation.exact_logits_match,
        },
        "resources": {
            "dataset_commit": value.resources.dataset_commit,
            "dataset_files": [
                {
                    "filename": item.filename,
                    "sha256": item.sha256,
                    "compressed_bytes": item.compressed_bytes,
                }
                for item in value.resources.dataset_files
            ],
            "checkpoint_object_count": value.resources.checkpoint_object_count,
            "checkpoint_bytes": value.resources.checkpoint_bytes,
            "application_ipc_bytes": value.resources.application_ipc_bytes,
            "timings": {
                "baseline_seconds_binary64": value.resources.timings.baseline_seconds.hex(),
                "fault_seconds_binary64": value.resources.timings.fault_seconds.hex(),
                "recovery_seconds_binary64": value.resources.timings.recovery_seconds.hex(),
                "reshard_seconds_binary64": value.resources.timings.reshard_seconds.hex(),
                "continuation_seconds_binary64": value.resources.timings.continuation_seconds.hex(),
            },
        },
        "environment": {
            "git_revision": value.environment.git_revision,
            "git_dirty": value.environment.git_dirty,
            "python_version": value.environment.python_version,
            "torch_version": value.environment.torch_version,
            "platform": value.environment.platform,
            "kernel": value.environment.kernel,
            "cpu_count": value.environment.cpu_count,
            "intra_op_threads": value.environment.intra_op_threads,
            "inter_op_threads": value.environment.inter_op_threads,
        },
        "result": {"status": "passed"},
    }


def encode_audit_body(value: KillerDemoAuditBody) -> bytes:
    """Encode the exact closed v1 body under its independent canonical budget."""

    if type(value) is not KillerDemoAuditBody:
        raise AuditSchemaError("audit body must be an exact KillerDemoAuditBody")
    try:
        return encode_canonical_json(
            _body_document(value),
            max_bytes=AUDIT_MAX_BYTES,
            max_depth=_BODY_MAX_DEPTH,
            max_items=_BODY_MAX_ITEMS,
        )
    except AuditSchemaError:
        raise
    except (CanonicalJSONError, TypeError, ValueError) as error:
        raise AuditSchemaError("audit body cannot be encoded canonically") from error


def _fault_event_from_document(value: object) -> CheckpointFaultEvent:
    document = _closed_mapping(value, name="fault.event", fields=_FAULT_EVENT_FIELDS)
    raw_barrier = document["barrier"]
    if type(raw_barrier) is not str:
        raise AuditSchemaError("fault.event.barrier must be an exact string")
    try:
        barrier = CheckpointBarrier(raw_barrier)
    except ValueError as error:
        raise AuditSchemaError("fault.event.barrier is unsupported") from error
    raw_kind = document["object_kind"]
    object_kind: CheckpointObjectKind | None
    if raw_kind is None:
        object_kind = None
    elif type(raw_kind) is str and raw_kind in ("parameter", "first_moment", "second_moment"):
        object_kind = cast(CheckpointObjectKind, raw_kind)
    else:
        raise AuditSchemaError("fault.event.object_kind is unsupported")
    raw_ordinal = document["ordinal"]
    ordinal = (
        None if raw_ordinal is None else _plain_integer(raw_ordinal, name="fault.event.ordinal")
    )
    try:
        return CheckpointFaultEvent(
            barrier=barrier,
            generation=_plain_integer(document["generation"], name="fault.event.generation"),
            occurrence=_plain_integer(document["occurrence"], name="fault.event.occurrence"),
            ordinal=ordinal,
            object_kind=object_kind,
        )
    except ValueError as error:
        raise AuditSchemaError("fault.event violates the checkpoint barrier schema") from error


def _checkpoint_from_document(value: object, *, name: str) -> AuditCheckpointIdentity:
    document = _closed_mapping(value, name=name, fields=_CHECKPOINT_IDENTITY_FIELDS)
    return AuditCheckpointIdentity(
        generation=_plain_integer(document["generation"], name=f"{name}.generation"),
        commit_sha256=_digest(document["commit_sha256"], name=f"{name}.commit_sha256"),
        manifest_sha256=_digest(document["manifest_sha256"], name=f"{name}.manifest_sha256"),
        logical_state_sha256=_digest(
            document["logical_state_sha256"],
            name=f"{name}.logical_state_sha256",
        ),
        world_size=_plain_integer(document["world_size"], name=f"{name}.world_size"),
        global_step=_plain_integer(document["global_step"], name=f"{name}.global_step"),
    )


def _state_from_document(value: object, *, name: str) -> AuditStateIdentity:
    document = _closed_mapping(value, name=name, fields=_STATE_FIELDS)
    return AuditStateIdentity(
        world_size=_plain_integer(document["world_size"], name=f"{name}.world_size"),
        model_state_sha256=_digest(
            document["model_state_sha256"],
            name=f"{name}.model_state_sha256",
        ),
        optimizer_state_sha256=_digest(
            document["optimizer_state_sha256"],
            name=f"{name}.optimizer_state_sha256",
        ),
        training_state_sha256=_digest(
            document["training_state_sha256"],
            name=f"{name}.training_state_sha256",
        ),
        logical_state_sha256=_digest(
            document["logical_state_sha256"],
            name=f"{name}.logical_state_sha256",
        ),
    )


def _body_from_document(value: object) -> KillerDemoAuditBody:
    body = _closed_mapping(value, name="audit.body", fields=_BODY_FIELDS)

    contract = _closed_mapping(body["contract"], name="contract", fields=_CONTRACT_FIELDS)
    if contract["id"] != AUDIT_CONTRACT or type(contract["id"]) is not str:
        raise AuditSchemaError("contract.id is unsupported")
    raw_nonclaims = contract["nonclaims"]
    if type(raw_nonclaims) is not list:
        raise AuditSchemaError("contract.nonclaims must be an array")
    try:
        nonclaims = tuple(
            AuditNonclaim(item) for item in cast(list[object], raw_nonclaims) if type(item) is str
        )
    except (TypeError, ValueError) as error:
        raise AuditSchemaError("contract.nonclaims contains an unsupported value") from error

    invocation = _closed_mapping(
        body["invocation"],
        name="invocation",
        fields=_INVOCATION_FIELDS,
    )
    if invocation["command"] != "killer-demo" or type(invocation["command"]) is not str:
        raise AuditSchemaError("invocation.command must be exactly 'killer-demo'")

    inputs = _closed_mapping(body["inputs"], name="inputs", fields=_INPUT_FIELDS)
    fault = _closed_mapping(body["fault"], name="fault", fields=_FAULT_FIELDS)
    raw_transcript = fault["transcript"]
    if type(raw_transcript) is not list:
        raise AuditSchemaError("fault.transcript must be an array")
    transcript = tuple(
        _fault_event_from_document(raw_event) for raw_event in cast(list[object], raw_transcript)
    )
    processes = _closed_mapping(body["processes"], name="processes", fields=_PROCESS_FIELDS)
    publisher = _closed_mapping(
        processes["publisher"],
        name="processes.publisher",
        fields=_PUBLISHER_FIELDS,
    )
    recovery = _closed_mapping(
        processes["recovery"],
        name="processes.recovery",
        fields=_RECOVERY_FIELDS,
    )
    raw_workers = processes["workers"]
    if type(raw_workers) is not list:
        raise AuditSchemaError("processes.workers must be an array")
    workers: list[AuditWorkerExit] = []
    for index, raw_worker in enumerate(cast(list[object], raw_workers)):
        name = f"processes.workers[{index}]"
        worker = _closed_mapping(raw_worker, name=name, fields=_WORKER_FIELDS)
        raw_group = worker["group"]
        if type(raw_group) is not str:
            raise AuditSchemaError(f"{name}.group must be an exact string")
        try:
            group = AuditWorkerGroup(raw_group)
        except ValueError as error:
            raise AuditSchemaError(f"{name}.group is unsupported") from error
        workers.append(
            AuditWorkerExit(
                group=group,
                rank=_plain_integer(worker["rank"], name=f"{name}.rank"),
                session_id=_lower_hex(
                    worker["session_id"],
                    name=f"{name}.session_id",
                    length=32,
                ),
                membership_epoch=_plain_integer(
                    worker["membership_epoch"],
                    name=f"{name}.membership_epoch",
                    maximum=4,
                ),
                run_id=_digest(worker["run_id"], name=f"{name}.run_id"),
                pid=_plain_integer(worker["pid"], name=f"{name}.pid"),
                peer_pid=_plain_integer(worker["peer_pid"], name=f"{name}.peer_pid"),
                peer_uid=_plain_integer(worker["peer_uid"], name=f"{name}.peer_uid"),
                peer_gid=_plain_integer(worker["peer_gid"], name=f"{name}.peer_gid"),
                sent_frame_bytes=_plain_integer(
                    worker["sent_frame_bytes"],
                    name=f"{name}.sent_frame_bytes",
                ),
                received_frame_bytes=_plain_integer(
                    worker["received_frame_bytes"],
                    name=f"{name}.received_frame_bytes",
                ),
                stderr_sha256=_digest(
                    worker["stderr_sha256"],
                    name=f"{name}.stderr_sha256",
                ),
                stderr_bytes_seen=_plain_integer(
                    worker["stderr_bytes_seen"],
                    name=f"{name}.stderr_bytes_seen",
                ),
                returncode=_plain_integer(
                    worker["returncode"],
                    name=f"{name}.returncode",
                ),
                reaped=_exact_boolean(worker["reaped"], name=f"{name}.reaped"),
                stderr_truncated=_exact_boolean(
                    worker["stderr_truncated"],
                    name=f"{name}.stderr_truncated",
                ),
                stderr_complete=_exact_boolean(
                    worker["stderr_complete"],
                    name=f"{name}.stderr_complete",
                ),
                channel_closed=_exact_boolean(
                    worker["channel_closed"],
                    name=f"{name}.channel_closed",
                ),
            )
        )

    checkpoints = _closed_mapping(
        body["checkpoints"],
        name="checkpoints",
        fields=_CHECKPOINT_FIELDS,
    )
    ledger = _closed_mapping(body["ledger"], name="ledger", fields=_LEDGER_FIELDS)
    states = _closed_mapping(body["states"], name="states", fields=_STATES_FIELDS)
    evaluation = _closed_mapping(
        body["evaluation"],
        name="evaluation",
        fields=_EVALUATION_FIELDS,
    )
    resources = _closed_mapping(
        body["resources"],
        name="resources",
        fields=_RESOURCES_FIELDS,
    )
    raw_dataset_files = resources["dataset_files"]
    if type(raw_dataset_files) is not list:
        raise AuditSchemaError("resources.dataset_files must be an array")
    dataset_files: list[AuditDatasetFile] = []
    for index, raw_file in enumerate(cast(list[object], raw_dataset_files)):
        name = f"resources.dataset_files[{index}]"
        item = _closed_mapping(raw_file, name=name, fields=_DATASET_FILE_FIELDS)
        dataset_files.append(
            AuditDatasetFile(
                filename=_bounded_text(
                    item["filename"], name=f"{name}.filename", maximum_bytes=128
                ),
                sha256=_digest(item["sha256"], name=f"{name}.sha256"),
                compressed_bytes=_plain_integer(
                    item["compressed_bytes"],
                    name=f"{name}.compressed_bytes",
                ),
            )
        )
    timings = _closed_mapping(
        resources["timings"],
        name="resources.timings",
        fields=_TIMINGS_FIELDS,
    )
    environment = _closed_mapping(
        body["environment"],
        name="environment",
        fields=_ENVIRONMENT_FIELDS,
    )
    result = _closed_mapping(body["result"], name="result", fields=_RESULT_FIELDS)
    if result["status"] != "passed" or type(result["status"]) is not str:
        raise AuditSchemaError("result.status must be exactly 'passed'")

    return KillerDemoAuditBody(
        contract=AuditContractEvidence(
            contract_sha256=_digest(contract["sha256"], name="contract.sha256"),
            nonclaims=nonclaims,
        ),
        invocation=AuditInvocation(
            invocation_id=_lower_hex(invocation["id"], name="invocation.id", length=32),
            argv_sha256=_digest(invocation["argv_sha256"], name="invocation.argv_sha256"),
            started_at_utc=_utc_timestamp(
                invocation["started_at_utc"],
                name="invocation.started_at_utc",
            ),
            finished_at_utc=_utc_timestamp(
                invocation["finished_at_utc"],
                name="invocation.finished_at_utc",
            ),
            source_world_size=_plain_integer(
                invocation["source_world_size"],
                name="invocation.source_world_size",
            ),
            target_world_size=_plain_integer(
                invocation["target_world_size"],
                name="invocation.target_world_size",
            ),
            model_seed=_plain_integer(invocation["model_seed"], name="invocation.model_seed"),
        ),
        inputs=AuditInputs(
            run_id=_digest(inputs["run_id"], name="inputs.run_id"),
            dataset_sha256=_digest(inputs["dataset_sha256"], name="inputs.dataset_sha256"),
            configuration_sha256=_digest(
                inputs["configuration_sha256"],
                name="inputs.configuration_sha256",
            ),
            workload_sha256=_digest(inputs["workload_sha256"], name="inputs.workload_sha256"),
            model_schema_sha256=_digest(
                inputs["model_schema_sha256"],
                name="inputs.model_schema_sha256",
            ),
        ),
        fault=AuditFaultEvidence(
            transcript=transcript,
            transcript_sha256=_digest(
                fault["transcript_sha256"],
                name="fault.transcript_sha256",
            ),
            acknowledged_events=_plain_integer(
                fault["acknowledged_events"],
                name="fault.acknowledged_events",
            ),
            target_index=_plain_integer(
                fault["target_index"],
                name="fault.target_index",
            ),
            target_ack=_exact_boolean(fault["target_ack"], name="fault.target_ack"),
        ),
        processes=AuditProcessEvidence(
            publisher=AuditPublisherExit(
                pid=_plain_integer(publisher["pid"], name="processes.publisher.pid"),
                stderr_sha256=_digest(
                    publisher["stderr_sha256"],
                    name="processes.publisher.stderr_sha256",
                ),
                stderr_bytes_seen=_plain_integer(
                    publisher["stderr_bytes_seen"],
                    name="processes.publisher.stderr_bytes_seen",
                ),
                returncode=_plain_integer(
                    publisher["returncode"],
                    name="processes.publisher.returncode",
                    minimum=-AUDIT_MAX_INTEGER,
                ),
                signal=_plain_integer(
                    publisher["signal"],
                    name="processes.publisher.signal",
                ),
                reaped=_exact_boolean(
                    publisher["reaped"],
                    name="processes.publisher.reaped",
                ),
                stderr_truncated=_exact_boolean(
                    publisher["stderr_truncated"],
                    name="processes.publisher.stderr_truncated",
                ),
                stderr_complete=_exact_boolean(
                    publisher["stderr_complete"],
                    name="processes.publisher.stderr_complete",
                ),
                target_control_closed=_exact_boolean(
                    publisher["target_control_closed"],
                    name="processes.publisher.target_control_closed",
                ),
            ),
            recovery=AuditRecoveryExit(
                pid=_plain_integer(recovery["pid"], name="processes.recovery.pid"),
                evidence_sha256=_digest(
                    recovery["evidence_sha256"],
                    name="processes.recovery.evidence_sha256",
                ),
                evidence_bytes_seen=_plain_integer(
                    recovery["evidence_bytes_seen"],
                    name="processes.recovery.evidence_bytes_seen",
                    minimum=1,
                ),
                stderr_sha256=_digest(
                    recovery["stderr_sha256"],
                    name="processes.recovery.stderr_sha256",
                ),
                returncode=_plain_integer(
                    recovery["returncode"],
                    name="processes.recovery.returncode",
                    minimum=-AUDIT_MAX_INTEGER,
                ),
                reaped=_exact_boolean(
                    recovery["reaped"],
                    name="processes.recovery.reaped",
                ),
                evidence_truncated=_exact_boolean(
                    recovery["evidence_truncated"],
                    name="processes.recovery.evidence_truncated",
                ),
                evidence_complete=_exact_boolean(
                    recovery["evidence_complete"],
                    name="processes.recovery.evidence_complete",
                ),
                stderr_bytes_seen=_plain_integer(
                    recovery["stderr_bytes_seen"],
                    name="processes.recovery.stderr_bytes_seen",
                ),
                stderr_truncated=_exact_boolean(
                    recovery["stderr_truncated"],
                    name="processes.recovery.stderr_truncated",
                ),
                stderr_complete=_exact_boolean(
                    recovery["stderr_complete"],
                    name="processes.recovery.stderr_complete",
                ),
                output_closed=_exact_boolean(
                    recovery["output_closed"],
                    name="processes.recovery.output_closed",
                ),
            ),
            workers=tuple(workers),
        ),
        checkpoints=AuditCheckpointEvidence(
            genesis=_checkpoint_from_document(checkpoints["genesis"], name="checkpoints.genesis"),
            candidate=_checkpoint_from_document(
                checkpoints["candidate"],
                name="checkpoints.candidate",
            ),
            reference=_checkpoint_from_document(
                checkpoints["reference"],
                name="checkpoints.reference",
            ),
            candidate_installed=_exact_boolean(
                checkpoints["candidate_installed"],
                name="checkpoints.candidate_installed",
            ),
            selected=_checkpoint_from_document(
                checkpoints["selected"],
                name="checkpoints.selected",
            ),
            recovery_source=_bounded_text(
                checkpoints["recovery_source"],
                name="checkpoints.recovery_source",
                maximum_bytes=7,
            ),
            latest_before_crash_commit_sha256=_digest(
                checkpoints["latest_before_crash_commit_sha256"],
                name="checkpoints.latest_before_crash_commit_sha256",
            ),
            latest_at_recovery_commit_sha256=_digest(
                checkpoints["latest_at_recovery_commit_sha256"],
                name="checkpoints.latest_at_recovery_commit_sha256",
            ),
            replayed_steps=_plain_integer(
                checkpoints["replayed_steps"],
                name="checkpoints.replayed_steps",
            ),
            reshard=_checkpoint_from_document(
                checkpoints["reshard"],
                name="checkpoints.reshard",
            ),
            final=_checkpoint_from_document(checkpoints["final"], name="checkpoints.final"),
        ),
        ledger=AuditLedgerEvidence(
            baseline_trace_sha256=_digest(
                ledger["baseline_trace_sha256"],
                name="ledger.baseline_trace_sha256",
            ),
            recovered_trace_sha256=_digest(
                ledger["recovered_trace_sha256"],
                name="ledger.recovered_trace_sha256",
            ),
            continued_trace_sha256=_digest(
                ledger["continued_trace_sha256"],
                name="ledger.continued_trace_sha256",
            ),
            next_cursor_sha256=_digest(
                ledger["next_cursor_sha256"],
                name="ledger.next_cursor_sha256",
            ),
            committed_batches=_plain_integer(
                ledger["committed_batches"],
                name="ledger.committed_batches",
            ),
            replayed_batches=_plain_integer(
                ledger["replayed_batches"],
                name="ledger.replayed_batches",
            ),
        ),
        states=AuditStates(
            selected_w4=_state_from_document(states["selected_w4"], name="states.selected_w4"),
            resharded_w3=_state_from_document(
                states["resharded_w3"],
                name="states.resharded_w3",
            ),
            recovered_w4=_state_from_document(
                states["recovered_w4"],
                name="states.recovered_w4",
            ),
            final_w3=_state_from_document(states["final_w3"], name="states.final_w3"),
        ),
        evaluation=AuditEvaluation(
            probe_sha256=_digest(evaluation["probe_sha256"], name="evaluation.probe_sha256"),
            reference_evidence_sha256=_digest(
                evaluation["reference_evidence_sha256"],
                name="evaluation.reference_evidence_sha256",
            ),
            recovered_evidence_sha256=_digest(
                evaluation["recovered_evidence_sha256"],
                name="evaluation.recovered_evidence_sha256",
            ),
            reference_logits_sha256=_digest(
                evaluation["reference_logits_sha256"],
                name="evaluation.reference_logits_sha256",
            ),
            recovered_logits_sha256=_digest(
                evaluation["recovered_logits_sha256"],
                name="evaluation.recovered_logits_sha256",
            ),
            sample_count=_plain_integer(
                evaluation["sample_count"],
                name="evaluation.sample_count",
            ),
            loss=_binary64_from_document(
                evaluation["loss_binary64"],
                name="evaluation.loss_binary64",
            ),
            accuracy=_binary64_from_document(
                evaluation["accuracy_binary64"],
                name="evaluation.accuracy_binary64",
                unit=True,
            ),
            macro_f1=_binary64_from_document(
                evaluation["macro_f1_binary64"],
                name="evaluation.macro_f1_binary64",
                unit=True,
            ),
            exact_logits_match=_exact_boolean(
                evaluation["exact_logits_match"],
                name="evaluation.exact_logits_match",
            ),
        ),
        resources=AuditResources(
            dataset_commit=_bounded_text(
                resources["dataset_commit"],
                name="resources.dataset_commit",
                maximum_bytes=40,
            ),
            dataset_files=tuple(dataset_files),
            checkpoint_object_count=_plain_integer(
                resources["checkpoint_object_count"],
                name="resources.checkpoint_object_count",
            ),
            checkpoint_bytes=_plain_integer(
                resources["checkpoint_bytes"],
                name="resources.checkpoint_bytes",
            ),
            application_ipc_bytes=_plain_integer(
                resources["application_ipc_bytes"],
                name="resources.application_ipc_bytes",
            ),
            timings=AuditTimings(
                baseline_seconds=_binary64_from_document(
                    timings["baseline_seconds_binary64"],
                    name="resources.timings.baseline_seconds_binary64",
                ),
                fault_seconds=_binary64_from_document(
                    timings["fault_seconds_binary64"],
                    name="resources.timings.fault_seconds_binary64",
                ),
                recovery_seconds=_binary64_from_document(
                    timings["recovery_seconds_binary64"],
                    name="resources.timings.recovery_seconds_binary64",
                ),
                reshard_seconds=_binary64_from_document(
                    timings["reshard_seconds_binary64"],
                    name="resources.timings.reshard_seconds_binary64",
                ),
                continuation_seconds=_binary64_from_document(
                    timings["continuation_seconds_binary64"],
                    name="resources.timings.continuation_seconds_binary64",
                ),
            ),
        ),
        environment=AuditEnvironment(
            git_revision=_lower_hex(
                environment["git_revision"],
                name="environment.git_revision",
                length=40,
            ),
            git_dirty=_exact_boolean(environment["git_dirty"], name="environment.git_dirty"),
            python_version=_bounded_text(
                environment["python_version"],
                name="environment.python_version",
                maximum_bytes=64,
            ),
            torch_version=_bounded_text(
                environment["torch_version"],
                name="environment.torch_version",
                maximum_bytes=64,
            ),
            platform=_bounded_text(
                environment["platform"],
                name="environment.platform",
                maximum_bytes=256,
            ),
            kernel=_bounded_text(
                environment["kernel"],
                name="environment.kernel",
                maximum_bytes=256,
            ),
            cpu_count=_plain_integer(environment["cpu_count"], name="environment.cpu_count"),
            intra_op_threads=_plain_integer(
                environment["intra_op_threads"],
                name="environment.intra_op_threads",
            ),
            inter_op_threads=_plain_integer(
                environment["inter_op_threads"],
                name="environment.inter_op_threads",
            ),
        ),
        result=AuditResult(),
    )


def encode_audit(value: KillerDemoAudit) -> bytes:
    """Encode one canonical v1 envelope with a SHA-256-bound canonical body."""

    if type(value) is not KillerDemoAudit:
        raise AuditSchemaError("audit must be an exact KillerDemoAudit")
    value.__post_init__()
    body = _body_document(value.body)
    body_bytes = encode_audit_body(value.body)
    document: dict[str, JSONValue] = {
        "schema": AUDIT_SCHEMA,
        "body_sha256": hashlib.sha256(body_bytes).hexdigest(),
        "body": body,
    }
    try:
        return encode_canonical_json(
            document,
            max_bytes=AUDIT_MAX_BYTES,
            max_depth=AUDIT_MAX_DEPTH,
            max_items=AUDIT_MAX_ITEMS,
        )
    except (CanonicalJSONError, TypeError, ValueError) as error:
        raise AuditSchemaError("audit cannot be encoded within the v1 canonical budget") from error


def decode_audit(encoded: bytes) -> KillerDemoAudit:
    """Verify and decode one exact canonical, body-digest-bound v1 envelope."""

    if type(encoded) is not bytes:
        raise AuditSchemaError("audit input must be exact bytes")
    if not encoded or len(encoded) > AUDIT_MAX_BYTES:
        raise AuditSchemaError("audit input exceeds its canonical byte budget")
    try:
        decoded = decode_canonical_json(
            encoded,
            max_bytes=AUDIT_MAX_BYTES,
            max_depth=AUDIT_MAX_DEPTH,
            max_items=AUDIT_MAX_ITEMS,
        )
    except (CanonicalJSONError, TypeError, ValueError) as error:
        raise AuditSchemaError("audit input must be exact bounded canonical JSON") from error
    envelope = _closed_mapping(decoded, name="audit envelope", fields=_ENVELOPE_FIELDS)
    if envelope["schema"] != AUDIT_SCHEMA or type(envelope["schema"]) is not str:
        raise AuditSchemaError("audit schema is unsupported")
    declared_digest = _digest(envelope["body_sha256"], name="audit.body_sha256")
    try:
        raw_body_bytes = encode_canonical_json(
            cast(JSONValue, envelope["body"]),
            max_bytes=AUDIT_MAX_BYTES,
            max_depth=_BODY_MAX_DEPTH,
            max_items=_BODY_MAX_ITEMS,
        )
    except (CanonicalJSONError, TypeError, ValueError) as error:
        raise AuditSchemaError("audit body exceeds its canonical shape budget") from error
    actual_digest = hashlib.sha256(raw_body_bytes).hexdigest()
    if not hmac.compare_digest(declared_digest, actual_digest):
        raise AuditSchemaError("audit body SHA-256 does not match its canonical bytes")

    body = _body_from_document(envelope["body"])
    normalized_body_bytes = encode_audit_body(body)
    if not hmac.compare_digest(raw_body_bytes, normalized_body_bytes):
        raise AuditSchemaError("audit body is not the exact canonical v1 DTO representation")
    audit = KillerDemoAudit(body=body)
    if encode_audit(audit) != encoded:
        raise AuditSchemaError("audit decode/re-encode identity check failed")
    return audit


def verify_audit_bytes(encoded: bytes) -> KillerDemoAudit:
    """Public verification alias emphasizing that decode performs all v1 checks."""

    return decode_audit(encoded)


def _split_audit_path(path: str | os.PathLike[str]) -> tuple[str, str]:
    raw = os.fspath(path)
    if type(raw) is not str:
        raise AuditFilesystemError("audit path must resolve to an exact string")
    parent, name = os.path.split(raw)
    if not parent:
        parent = "."
    try:
        component = validate_safe_component(name)
    except CheckpointFilesystemError as error:
        raise AuditFilesystemError("audit filename must be one safe ASCII component") from error
    return parent, component


def _path_identity(parent_fd: int, name: str) -> tuple[int, int]:
    try:
        metadata = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
    except OSError as error:
        raise AuditFilesystemError("cannot verify the staged audit pathname") from error
    return metadata.st_dev, metadata.st_ino


def _cleanup_temporary(
    parent_fd: int,
    name: str,
    *,
    expected_identity: tuple[int, int],
    expected_uid: int,
    root_device: int,
) -> None:
    try:
        actual_identity = _path_identity(parent_fd, name)
    except AuditFilesystemError:
        return
    if actual_identity != expected_identity:
        return
    try:
        unlink_regular(
            parent_fd,
            name,
            expected_uid=expected_uid,
            root_device=root_device,
            label="staged audit",
            missing_ok=True,
        )
    except BaseException:
        pass


def publish_audit(path: str | os.PathLike[str], audit: KillerDemoAudit) -> None:
    """Atomically publish canonical bytes in one existing private directory."""

    encoded = encode_audit(audit)
    parent_path, name = _split_audit_path(path)
    temporary_name = f".audit-{os.getpid()}-{secrets.token_hex(16)}.tmp"
    descriptor = -1
    try:
        with PinnedCheckpointRoot(parent_path) as root:
            parent_fd = root.fileno()
            expected_uid = os.geteuid()
            temporary_created = False
            temporary_identity: tuple[int, int] | None = None
            try:
                descriptor = create_regular_file(
                    parent_fd,
                    temporary_name,
                    expected_uid=expected_uid,
                    root_device=root.device,
                    label="staged audit",
                )
                temporary_created = True
                metadata = os.fstat(descriptor)
                temporary_identity = (metadata.st_dev, metadata.st_ino)
                try:
                    write_all(descriptor, encoded, label="staged audit")
                    fsync_descriptor(descriptor, label="staged audit")
                finally:
                    close_descriptor(
                        descriptor,
                        operation="writing staged audit",
                        suppress_errors=bool(descriptor < 0),
                    )
                    descriptor = -1
                if _path_identity(parent_fd, temporary_name) != temporary_identity:
                    raise AuditFilesystemError(
                        "staged audit pathname changed before atomic replacement"
                    )
                replace_relative(
                    parent_fd,
                    temporary_name,
                    parent_fd,
                    name,
                    label="audit",
                )
                temporary_created = False
                try:
                    fsync_descriptor(parent_fd, label="audit directory")
                except CheckpointFilesystemError as error:
                    raise AuditPublicationUncertainError(
                        "audit was installed but directory durability is uncertain"
                    ) from error
            finally:
                if descriptor >= 0:
                    try:
                        close_descriptor(
                            descriptor,
                            operation="aborting staged audit",
                            suppress_errors=True,
                        )
                    except BaseException:
                        pass
                    descriptor = -1
                if temporary_created and temporary_identity is not None:
                    _cleanup_temporary(
                        parent_fd,
                        temporary_name,
                        expected_identity=temporary_identity,
                        expected_uid=expected_uid,
                        root_device=root.device,
                    )
    except (CheckpointFilesystemError, OSError) as error:
        raise AuditFilesystemError("cannot atomically publish the private audit") from error


def _read_verified_audit_file(
    parent_fd: int,
    name: str,
    *,
    expected_uid: int,
    root_device: int,
) -> bytes:
    try:
        descriptor = os.open(name, _READ_FLAGS, dir_fd=parent_fd)
    except OSError as error:
        if error.errno in (errno.ELOOP, errno.ENOTDIR, errno.ENXIO, errno.ENODEV):
            raise AuditFilesystemError("audit pathname is unsafe") from error
        raise AuditFilesystemError("cannot open audit for verification") from error
    try:
        try:
            before = os.fstat(descriptor)
        except OSError as error:
            raise AuditFilesystemError("cannot inspect audit metadata") from error
        if (
            not stat.S_ISREG(before.st_mode)
            or stat.S_IMODE(before.st_mode) != REGULAR_FILE_MODE
            or before.st_uid != expected_uid
            or before.st_nlink != 1
            or before.st_dev != root_device
        ):
            raise AuditFilesystemError("audit must be one owned mode-0600 regular file")
        if before.st_size < 1 or before.st_size > AUDIT_MAX_BYTES:
            raise AuditFilesystemError("audit file exceeds its byte budget")

        remaining = before.st_size
        chunks: list[bytes] = []
        while remaining:
            try:
                chunk = os.read(descriptor, min(remaining, _READ_CHUNK_BYTES))
            except InterruptedError:
                continue
            except OSError as error:
                if error.errno == errno.EINTR:
                    continue
                raise AuditFilesystemError("cannot read audit for verification") from error
            if type(chunk) is not bytes or not chunk or len(chunk) > remaining:
                raise AuditFilesystemError("audit changed or ended during verification")
            chunks.append(chunk)
            remaining -= len(chunk)
        try:
            trailing = os.read(descriptor, 1)
            after = os.fstat(descriptor)
            pathname = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
        except OSError as error:
            raise AuditFilesystemError("cannot finish audit identity verification") from error

        def identity(item: os.stat_result) -> tuple[int, int, int, int, int, int, int, int]:
            return (
                item.st_dev,
                item.st_ino,
                item.st_mode,
                item.st_uid,
                item.st_nlink,
                item.st_size,
                item.st_mtime_ns,
                item.st_ctime_ns,
            )

        if trailing or identity(before) != identity(after) or identity(after) != identity(pathname):
            raise AuditFilesystemError("audit changed during verification")
        return b"".join(chunks)
    finally:
        try:
            os.close(descriptor)
        except OSError:
            pass


def verify_audit(path: str | os.PathLike[str]) -> KillerDemoAudit:
    """Safely read and structurally verify one private audit file.

    Call :func:`verify_audit_evaluation_binding` to check adjacent record
    integrity. Trusted ML recomputation remains the caller's responsibility.
    """

    parent_path, name = _split_audit_path(path)
    try:
        with PinnedCheckpointRoot(parent_path) as root:
            encoded = _read_verified_audit_file(
                root.fileno(),
                name,
                expected_uid=os.geteuid(),
                root_device=root.device,
            )
    except AuditFilesystemError:
        raise
    except CheckpointFilesystemError as error:
        raise AuditFilesystemError("audit parent must be an owned private directory") from error
    return decode_audit(encoded)


__all__ = [
    "AUDIT_CONTRACT",
    "AUDIT_CONTRACT_SHA256",
    "AUDIT_MAX_BYTES",
    "AUDIT_MAX_DEPTH",
    "AUDIT_MAX_FAULT_EVENTS",
    "AUDIT_MAX_ITEMS",
    "AUDIT_SCHEMA",
    "REQUIRED_NONCLAIMS",
    "AuditCheckpointEvidence",
    "AuditCheckpointIdentity",
    "AuditContractEvidence",
    "AuditDatasetFile",
    "AuditEnvironment",
    "AuditError",
    "AuditEvaluation",
    "AuditFaultEvidence",
    "AuditFilesystemError",
    "AuditInputs",
    "AuditInvocation",
    "AuditLedgerEvidence",
    "AuditNonclaim",
    "AuditProcessEvidence",
    "AuditPublicationUncertainError",
    "AuditPublisherExit",
    "AuditRecoveryExit",
    "AuditResources",
    "AuditResult",
    "AuditSchemaError",
    "AuditStateIdentity",
    "AuditStates",
    "AuditTimings",
    "AuditWorkerExit",
    "AuditWorkerGroup",
    "KillerDemoAudit",
    "KillerDemoAuditBody",
    "audit_evaluation_from_evidence",
    "decode_audit",
    "encode_audit",
    "encode_audit_body",
    "fault_transcript_sha256",
    "killer_demo_fault_transcript",
    "killer_demo_session_id",
    "publish_audit",
    "verify_audit",
    "verify_audit_bytes",
    "verify_audit_evaluation_binding",
]
