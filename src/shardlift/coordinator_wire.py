"""Torch-free bounded wire contracts for the isolated coordinator process.

The supervisor passes only a closed canonical configuration through ``argv``.
Lifecycle messages use a small binary envelope around closed canonical JSON.
The envelope checksum is IEEE CRC-32 (the checksum available in the Python
standard library), not CRC32C and not an authenticity mechanism.  Process
ownership and pipe/descriptor capabilities must be established by the caller.
"""

from __future__ import annotations

import binascii
import hashlib
import hmac
import math
import os
import struct
import sys
from dataclasses import dataclass
from enum import IntEnum, StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Final, Protocol, TypeAlias, TypedDict, cast

from shardlift.canonical import (
    CanonicalJSONError,
    JSONValue,
    canonical_sha256,
    decode_canonical_json,
    encode_canonical_json,
)
from shardlift.checkpoint_schema import MAX_SCHEMA_INTEGER
from shardlift.ledger import GLOBAL_BATCH_SIZE, LOGICAL_SLOT_COUNT
from shardlift.processes import MAX_ARG_BYTES, MAX_TERMINATE_GRACE_SECONDS
from shardlift.state_roots import MAX_STEP
from shardlift.transport import SocketPathError, validate_socket_path

if TYPE_CHECKING:
    from shardlift.coordinator_candidate import PreparedCandidateExpectations
    from shardlift.distributed_step import PreparedStepCandidate

COORDINATOR_CONFIG_SCHEMA: Final = "shardlift.coordinator-process.v1"
MAX_COORDINATOR_CONFIG_BYTES: Final = 64 * 1024
# Includes the terminating NUL required by filesystem-facing C APIs.
MAX_COORDINATOR_PATH_BYTES: Final = 4_096
MAX_COORDINATOR_SUBSET_COUNT: Final = 60_000
MAX_COORDINATOR_SEED: Final = (1 << 63) - 1
MAX_COORDINATOR_CANDIDATE_BYTES: Final = 1_229_456

COORDINATOR_LIFECYCLE_MAGIC: Final = b"SHLCOORD"
COORDINATOR_LIFECYCLE_VERSION: Final = 1
MAX_COORDINATOR_LIFECYCLE_JSON_BYTES: Final = 8_192
MAX_COORDINATOR_LIFECYCLE_ITEMS: Final = 96
MAX_COORDINATOR_LIFECYCLE_DEPTH: Final = 4

_MAX_U64: Final = (1 << 64) - 1
_MAX_SIGNED_CREDENTIAL: Final = (1 << 31) - 1
_MAX_CONTROL_FILE_DESCRIPTOR: Final = (1 << 31) - 1
_CONFIG_MAX_ITEMS: Final = 32
_CONFIG_MAX_DEPTH: Final = 2
_LOWER_HEX: Final = frozenset("0123456789abcdef")
_LIFECYCLE_PREFIX_WITHOUT_CRC: Final = struct.Struct(">8sBBHIQ")
_LIFECYCLE_CRC32: Final = struct.Struct(">I")
COORDINATOR_LIFECYCLE_HEADER_BYTES: Final = (
    _LIFECYCLE_PREFIX_WITHOUT_CRC.size + _LIFECYCLE_CRC32.size
)
MAX_COORDINATOR_LIFECYCLE_FRAME_BYTES: Final = (
    COORDINATOR_LIFECYCLE_HEADER_BYTES + MAX_COORDINATOR_LIFECYCLE_JSON_BYTES
)

_RECOVERY_KEYS: Final = frozenset(
    (
        "checkpoint_root",
        "expected_commit_sha256",
        "expected_generation",
        "expected_global_step",
        "expected_logical_state_sha256",
        "expected_manifest_sha256",
        "minimum_generation",
        "required_ancestor_commit_sha256",
    )
)
_CONFIG_KEYS: Final = frozenset(
    (
        "cache_directory",
        "config_sha256",
        "dataset_sha256",
        "membership_epoch",
        "model_seed",
        "recovery",
        "run_id",
        "run_seed",
        "runtime_directory",
        "schema",
        "session_id",
        "subset_count",
        "supervisor_gid",
        "supervisor_pid",
        "supervisor_uid",
        "timeout_seconds_binary64",
        "workload_sha256",
        "world_size",
    )
)


class CoordinatorWireError(ValueError):
    """Base class for coordinator configuration and lifecycle wire errors."""


class CoordinatorConfigError(CoordinatorWireError):
    """A coordinator process configuration is unsafe or non-canonical."""


class CoordinatorLifecycleError(CoordinatorWireError):
    """A coordinator lifecycle frame or sequence violates the closed protocol."""


class CoordinatorLifecycleLimitError(CoordinatorLifecycleError):
    """A coordinator lifecycle frame exceeds an explicit byte budget."""


class CoordinatorLifecycleChecksumError(CoordinatorLifecycleError):
    """A lifecycle frame has an invalid IEEE CRC-32 checksum."""


class CoordinatorLifecycleDirection(StrEnum):
    """The two independently sequenced lifecycle directions."""

    CHILD_TO_PARENT = "child-to-parent"
    PARENT_TO_CHILD = "parent-to-child"


class CoordinatorLifecycleKind(IntEnum):
    """Closed binary kind codes; high-bit kinds travel parent to child."""

    READY = 0x01
    WORKERS_ACCEPTED = 0x02
    PREPARED_RESULT = 0x03
    COMMITTED = 0x04
    CHANNEL_EVIDENCE = 0x05
    DONE = 0x06
    ROSTER = 0x81
    COMMIT_GO = 0x82


_CHILD_KINDS: Final = (
    CoordinatorLifecycleKind.READY,
    CoordinatorLifecycleKind.WORKERS_ACCEPTED,
    CoordinatorLifecycleKind.PREPARED_RESULT,
    CoordinatorLifecycleKind.COMMITTED,
    CoordinatorLifecycleKind.CHANNEL_EVIDENCE,
    CoordinatorLifecycleKind.DONE,
)
_PARENT_KINDS: Final = (
    CoordinatorLifecycleKind.ROSTER,
    CoordinatorLifecycleKind.COMMIT_GO,
)


def _plain_integer(
    value: object,
    *,
    name: str,
    minimum: int = 0,
    maximum: int = _MAX_U64,
    error_type: type[CoordinatorWireError] = CoordinatorConfigError,
) -> int:
    if type(value) is not int or not minimum <= value <= maximum:
        raise error_type(f"{name} must be a plain integer in [{minimum}, {maximum}]")
    return value


def _lower_hex(
    value: object,
    *,
    name: str,
    length: int,
    error_type: type[CoordinatorWireError] = CoordinatorConfigError,
) -> str:
    if (
        type(value) is not str
        or len(value) != length
        or any(character not in _LOWER_HEX for character in value)
    ):
        raise error_type(f"{name} must be exactly {length} lowercase hexadecimal characters")
    return value


def _absolute_path(
    value: object,
    *,
    name: str,
    error_type: type[CoordinatorWireError] = CoordinatorConfigError,
) -> Path:
    try:
        raw = os.fspath(cast(str | os.PathLike[str], value))
    except TypeError as error:
        raise error_type(f"{name} must be a path") from error
    if type(raw) is not str or not raw or "\x00" in raw:
        raise error_type(f"{name} must be a non-empty text path")
    path = Path(raw)
    if not path.is_absolute() or raw.startswith("//") or ".." in path.parts or str(path) != raw:
        raise error_type(f"{name} must use an exact normalized absolute spelling")
    try:
        raw.encode("utf-8", errors="strict")
        encoded = os.fsencode(raw)
    except UnicodeEncodeError as error:
        raise error_type(
            f"{name} must contain Unicode scalars accepted by canonical JSON"
        ) from error
    if len(encoded) >= MAX_COORDINATOR_PATH_BYTES:
        raise error_type(
            f"{name} must leave one byte in its encoded path budget for a terminating NUL"
        )
    return path


def _timeout(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CoordinatorConfigError("timeout_seconds must be a finite positive number")
    try:
        converted = float(value)
    except (OverflowError, ValueError) as error:
        raise CoordinatorConfigError("timeout_seconds must be a finite positive number") from error
    if not math.isfinite(converted) or converted <= 0.0 or converted > MAX_TERMINATE_GRACE_SECONDS:
        raise CoordinatorConfigError(
            f"timeout_seconds must be in (0, {MAX_TERMINATE_GRACE_SECONDS}]"
        )
    return converted


def _exact_string(document: dict[str, JSONValue], name: str) -> str:
    value = document[name]
    if type(value) is not str:
        raise CoordinatorWireError(f"{name} must be a string")
    return value


def _exact_integer(document: dict[str, JSONValue], name: str) -> int:
    value = document[name]
    if type(value) is not int:
        raise CoordinatorWireError(f"{name} must be an integer")
    return value


def _exact_boolean(document: dict[str, JSONValue], name: str) -> bool:
    value = document[name]
    if type(value) is not bool:
        raise CoordinatorWireError(f"{name} must be a boolean")
    return value


@dataclass(frozen=True, slots=True, kw_only=True)
class CoordinatorRecoverySource:
    """Exact independently selected durable head the child must recover.

    This wire type validates lexical path safety only.  The supervisor must
    separately keep the resolved checkpoint root disjoint from runtime and
    dataset-cache storage; doing that correctly requires filesystem authority
    and symlink checks that an argv codec cannot provide.
    """

    checkpoint_root: Path
    minimum_generation: int
    required_ancestor_commit_sha256: str
    expected_generation: int
    expected_global_step: int
    expected_commit_sha256: str
    expected_manifest_sha256: str
    expected_logical_state_sha256: str

    def __post_init__(self) -> None:
        if type(self) is not CoordinatorRecoverySource:
            raise CoordinatorConfigError(
                "recovery source must be an exact CoordinatorRecoverySource"
            )
        checkpoint_root = _absolute_path(self.checkpoint_root, name="checkpoint_root")
        minimum_generation = _plain_integer(
            self.minimum_generation,
            name="minimum_generation",
            maximum=MAX_SCHEMA_INTEGER,
        )
        expected_generation = _plain_integer(
            self.expected_generation,
            name="expected_generation",
            maximum=MAX_SCHEMA_INTEGER,
        )
        if expected_generation < minimum_generation:
            raise CoordinatorConfigError("expected_generation must not precede minimum_generation")
        _plain_integer(
            self.expected_global_step,
            name="expected_global_step",
            maximum=MAX_STEP,
        )
        for name, value in (
            ("required_ancestor_commit_sha256", self.required_ancestor_commit_sha256),
            ("expected_commit_sha256", self.expected_commit_sha256),
            ("expected_manifest_sha256", self.expected_manifest_sha256),
            ("expected_logical_state_sha256", self.expected_logical_state_sha256),
        ):
            _lower_hex(value, name=name, length=64)
        object.__setattr__(self, "checkpoint_root", checkpoint_root)


@dataclass(frozen=True, slots=True, kw_only=True)
class CoordinatorProcessConfig:
    """Closed bounded configuration passed to one isolated coordinator exec."""

    runtime_directory: Path
    cache_directory: Path
    supervisor_pid: int
    supervisor_uid: int
    supervisor_gid: int
    run_id: str
    session_id: str
    membership_epoch: int
    world_size: int
    subset_count: int
    run_seed: int
    model_seed: int
    timeout_seconds: float
    dataset_sha256: str
    config_sha256: str
    workload_sha256: str
    recovery: CoordinatorRecoverySource | None

    def __post_init__(self) -> None:
        if type(self) is not CoordinatorProcessConfig:
            raise CoordinatorConfigError("config must be an exact CoordinatorProcessConfig")
        runtime_directory = _absolute_path(
            self.runtime_directory,
            name="runtime_directory",
        )
        cache_directory = _absolute_path(self.cache_directory, name="cache_directory")
        if runtime_directory == cache_directory:
            raise CoordinatorConfigError("runtime_directory and cache_directory must differ")
        _plain_integer(
            self.supervisor_pid,
            name="supervisor_pid",
            minimum=1,
            maximum=_MAX_SIGNED_CREDENTIAL,
        )
        _plain_integer(
            self.supervisor_uid,
            name="supervisor_uid",
            maximum=_MAX_SIGNED_CREDENTIAL,
        )
        _plain_integer(
            self.supervisor_gid,
            name="supervisor_gid",
            maximum=_MAX_SIGNED_CREDENTIAL,
        )
        _lower_hex(self.run_id, name="run_id", length=64)
        _lower_hex(self.session_id, name="session_id", length=32)
        _plain_integer(self.membership_epoch, name="membership_epoch")
        _plain_integer(
            self.world_size,
            name="world_size",
            minimum=1,
            maximum=LOGICAL_SLOT_COUNT,
        )
        subset_count = _plain_integer(
            self.subset_count,
            name="subset_count",
            minimum=GLOBAL_BATCH_SIZE,
            maximum=MAX_COORDINATOR_SUBSET_COUNT,
        )
        if subset_count % GLOBAL_BATCH_SIZE != 0:
            raise CoordinatorConfigError(f"subset_count must be divisible by {GLOBAL_BATCH_SIZE}")
        _plain_integer(
            self.run_seed,
            name="run_seed",
            maximum=MAX_COORDINATOR_SEED,
        )
        _plain_integer(
            self.model_seed,
            name="model_seed",
            maximum=MAX_COORDINATOR_SEED,
        )
        timeout_seconds = _timeout(self.timeout_seconds)
        for name, value in (
            ("dataset_sha256", self.dataset_sha256),
            ("config_sha256", self.config_sha256),
            ("workload_sha256", self.workload_sha256),
        ):
            _lower_hex(value, name=name, length=64)
        if self.recovery is not None:
            if type(self.recovery) is not CoordinatorRecoverySource:
                raise CoordinatorConfigError(
                    "recovery must be an exact CoordinatorRecoverySource or None"
                )
            CoordinatorRecoverySource.__post_init__(self.recovery)
        object.__setattr__(self, "runtime_directory", runtime_directory)
        object.__setattr__(self, "cache_directory", cache_directory)
        object.__setattr__(self, "timeout_seconds", timeout_seconds)


def _recovery_document(source: CoordinatorRecoverySource) -> dict[str, JSONValue]:
    if type(source) is not CoordinatorRecoverySource:
        raise CoordinatorConfigError("recovery must be an exact CoordinatorRecoverySource")
    CoordinatorRecoverySource.__post_init__(source)
    return {
        "checkpoint_root": os.fspath(source.checkpoint_root),
        "expected_commit_sha256": source.expected_commit_sha256,
        "expected_generation": source.expected_generation,
        "expected_global_step": source.expected_global_step,
        "expected_logical_state_sha256": source.expected_logical_state_sha256,
        "expected_manifest_sha256": source.expected_manifest_sha256,
        "minimum_generation": source.minimum_generation,
        "required_ancestor_commit_sha256": source.required_ancestor_commit_sha256,
    }


def _config_document(config: CoordinatorProcessConfig) -> dict[str, JSONValue]:
    if type(config) is not CoordinatorProcessConfig:
        raise CoordinatorConfigError("config must be an exact CoordinatorProcessConfig")
    CoordinatorProcessConfig.__post_init__(config)
    return {
        "cache_directory": os.fspath(config.cache_directory),
        "config_sha256": config.config_sha256,
        "dataset_sha256": config.dataset_sha256,
        "membership_epoch": config.membership_epoch,
        "model_seed": config.model_seed,
        "recovery": None if config.recovery is None else _recovery_document(config.recovery),
        "run_id": config.run_id,
        "run_seed": config.run_seed,
        "runtime_directory": os.fspath(config.runtime_directory),
        "schema": COORDINATOR_CONFIG_SCHEMA,
        "session_id": config.session_id,
        "subset_count": config.subset_count,
        "supervisor_gid": config.supervisor_gid,
        "supervisor_pid": config.supervisor_pid,
        "supervisor_uid": config.supervisor_uid,
        "timeout_seconds_binary64": config.timeout_seconds.hex(),
        "workload_sha256": config.workload_sha256,
        "world_size": config.world_size,
    }


def encode_coordinator_config(config: CoordinatorProcessConfig) -> bytes:
    """Encode one exact coordinator process configuration."""

    try:
        return encode_canonical_json(
            _config_document(config),
            max_bytes=MAX_COORDINATOR_CONFIG_BYTES,
            max_depth=_CONFIG_MAX_DEPTH,
            max_items=_CONFIG_MAX_ITEMS,
        )
    except CanonicalJSONError as error:
        raise CoordinatorConfigError("coordinator config could not be encoded") from error


def _decode_recovery(value: JSONValue) -> CoordinatorRecoverySource | None:
    if value is None:
        return None
    if type(value) is not dict or set(value) != _RECOVERY_KEYS:
        raise CoordinatorConfigError("recovery source schema is not closed")
    document = value
    return CoordinatorRecoverySource(
        checkpoint_root=Path(_exact_string(document, "checkpoint_root")),
        minimum_generation=_exact_integer(document, "minimum_generation"),
        required_ancestor_commit_sha256=_exact_string(
            document,
            "required_ancestor_commit_sha256",
        ),
        expected_generation=_exact_integer(document, "expected_generation"),
        expected_global_step=_exact_integer(document, "expected_global_step"),
        expected_commit_sha256=_exact_string(document, "expected_commit_sha256"),
        expected_manifest_sha256=_exact_string(document, "expected_manifest_sha256"),
        expected_logical_state_sha256=_exact_string(
            document,
            "expected_logical_state_sha256",
        ),
    )


def decode_coordinator_config(encoded: bytes) -> CoordinatorProcessConfig:
    """Decode only canonical bytes matching the exact v1 coordinator schema."""

    if type(encoded) is not bytes or not encoded:
        raise CoordinatorConfigError("coordinator config must be non-empty exact bytes")
    try:
        value = decode_canonical_json(
            encoded,
            max_bytes=MAX_COORDINATOR_CONFIG_BYTES,
            max_depth=_CONFIG_MAX_DEPTH,
            max_items=_CONFIG_MAX_ITEMS,
        )
        if type(value) is not dict or set(value) != _CONFIG_KEYS:
            raise CoordinatorConfigError("coordinator config schema is not closed")
        document = value
        if _exact_string(document, "schema") != COORDINATOR_CONFIG_SCHEMA:
            raise CoordinatorConfigError("coordinator config schema is unsupported")
        timeout_hex = _exact_string(document, "timeout_seconds_binary64")
        timeout_seconds = float.fromhex(timeout_hex)
        if timeout_seconds.hex() != timeout_hex:
            raise CoordinatorConfigError(
                "timeout_seconds_binary64 must use canonical binary64 spelling"
            )
        config = CoordinatorProcessConfig(
            runtime_directory=Path(_exact_string(document, "runtime_directory")),
            cache_directory=Path(_exact_string(document, "cache_directory")),
            supervisor_pid=_exact_integer(document, "supervisor_pid"),
            supervisor_uid=_exact_integer(document, "supervisor_uid"),
            supervisor_gid=_exact_integer(document, "supervisor_gid"),
            run_id=_exact_string(document, "run_id"),
            session_id=_exact_string(document, "session_id"),
            membership_epoch=_exact_integer(document, "membership_epoch"),
            world_size=_exact_integer(document, "world_size"),
            subset_count=_exact_integer(document, "subset_count"),
            run_seed=_exact_integer(document, "run_seed"),
            model_seed=_exact_integer(document, "model_seed"),
            timeout_seconds=timeout_seconds,
            dataset_sha256=_exact_string(document, "dataset_sha256"),
            config_sha256=_exact_string(document, "config_sha256"),
            workload_sha256=_exact_string(document, "workload_sha256"),
            recovery=_decode_recovery(document["recovery"]),
        )
    except (CanonicalJSONError, KeyError, OverflowError, TypeError, ValueError) as error:
        if isinstance(error, CoordinatorConfigError):
            raise
        raise CoordinatorConfigError("coordinator config is invalid") from error
    if encode_coordinator_config(config) != encoded:
        raise CoordinatorConfigError("coordinator config did not round-trip exactly")
    return config


def coordinator_argv(
    config: CoordinatorProcessConfig,
    *,
    executable: str = sys.executable,
    step_fault_fd: int | None = None,
) -> tuple[str, ...]:
    """Build the fixed isolated direct-exec argv for a coordinator child."""

    executable_path = _absolute_path(executable, name="executable")
    encoded = encode_coordinator_config(config)
    arguments: tuple[str, ...] = (
        os.fspath(executable_path),
        "-I",
        "-B",
        "-m",
        "shardlift.coordinator_process",
        "--coordinator-config-hex",
        encoded.hex(),
    )
    if step_fault_fd is not None:
        descriptor = _plain_integer(
            step_fault_fd,
            name="step_fault_fd",
            minimum=3,
            maximum=_MAX_CONTROL_FILE_DESCRIPTOR,
        )
        arguments = (*arguments, "--step-fault-control-fd", str(descriptor))
    encoded_size = sum(len(os.fsencode(argument)) + 1 for argument in arguments)
    if encoded_size > MAX_ARG_BYTES:
        raise CoordinatorConfigError(f"coordinator argv exceeds {MAX_ARG_BYTES} encoded bytes")
    return arguments


def _lifecycle_integer(
    value: object,
    *,
    name: str,
    minimum: int = 0,
    maximum: int = _MAX_U64,
) -> int:
    return _plain_integer(
        value,
        name=name,
        minimum=minimum,
        maximum=maximum,
        error_type=CoordinatorLifecycleError,
    )


def _lifecycle_digest(value: object, *, name: str) -> str:
    return _lower_hex(
        value,
        name=name,
        length=64,
        error_type=CoordinatorLifecycleError,
    )


def _validate_lifecycle_fence(
    *,
    run_id: object,
    session_id: object,
    membership_epoch: object,
    world_size: object,
) -> None:
    _lifecycle_digest(run_id, name="run_id")
    _lower_hex(
        session_id,
        name="session_id",
        length=32,
        error_type=CoordinatorLifecycleError,
    )
    _lifecycle_integer(membership_epoch, name="membership_epoch")
    _lifecycle_integer(
        world_size,
        name="world_size",
        minimum=1,
        maximum=LOGICAL_SLOT_COUNT,
    )


def _validate_coordinator_identity(
    *,
    coordinator_pid: object,
    coordinator_uid: object,
    coordinator_gid: object,
) -> None:
    _lifecycle_integer(
        coordinator_pid,
        name="coordinator_pid",
        minimum=1,
        maximum=_MAX_SIGNED_CREDENTIAL,
    )
    _lifecycle_integer(
        coordinator_uid,
        name="coordinator_uid",
        maximum=_MAX_SIGNED_CREDENTIAL,
    )
    _lifecycle_integer(
        coordinator_gid,
        name="coordinator_gid",
        maximum=_MAX_SIGNED_CREDENTIAL,
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class ReadyLifecyclePayload:
    """Child evidence that recovery and the worker listener are ready."""

    coordinator_pid: int
    coordinator_uid: int
    coordinator_gid: int
    run_id: str
    session_id: str
    membership_epoch: int
    world_size: int
    socket_path: str
    socket_device: int
    socket_inode: int
    model_schema_sha256: str
    prior_global_step: int
    prior_cursor_epoch: int
    prior_cursor_batch: int
    prior_logical_state_sha256: str
    restore_required: bool

    def __post_init__(self) -> None:
        if type(self) is not ReadyLifecyclePayload:
            raise CoordinatorLifecycleError("READY payload must be an exact ReadyLifecyclePayload")
        _validate_coordinator_identity(
            coordinator_pid=self.coordinator_pid,
            coordinator_uid=self.coordinator_uid,
            coordinator_gid=self.coordinator_gid,
        )
        _validate_lifecycle_fence(
            run_id=self.run_id,
            session_id=self.session_id,
            membership_epoch=self.membership_epoch,
            world_size=self.world_size,
        )
        if type(self.socket_path) is not str:
            raise CoordinatorLifecycleError("socket_path must be an exact string")
        if self.socket_path.startswith("//"):
            raise CoordinatorLifecycleError(
                "socket_path must not use an implementation-defined double-slash root"
            )
        try:
            self.socket_path.encode("utf-8", errors="strict")
        except UnicodeEncodeError as error:
            raise CoordinatorLifecycleError(
                "socket_path must contain Unicode scalars accepted by canonical JSON"
            ) from error
        try:
            socket_path = validate_socket_path(self.socket_path)
        except (SocketPathError, TypeError, UnicodeEncodeError) as error:
            raise CoordinatorLifecycleError(
                "socket_path must be a safe absolute Unix path"
            ) from error
        if str(socket_path) != self.socket_path:
            raise CoordinatorLifecycleError(
                "socket_path must use its exact normalized absolute spelling"
            )
        _lifecycle_integer(self.socket_device, name="socket_device")
        _lifecycle_integer(self.socket_inode, name="socket_inode", minimum=1)
        _lifecycle_digest(self.model_schema_sha256, name="model_schema_sha256")
        _lifecycle_integer(
            self.prior_global_step,
            name="prior_global_step",
            maximum=MAX_STEP,
        )
        _lifecycle_integer(self.prior_cursor_epoch, name="prior_cursor_epoch")
        _lifecycle_integer(self.prior_cursor_batch, name="prior_cursor_batch")
        _lifecycle_digest(
            self.prior_logical_state_sha256,
            name="prior_logical_state_sha256",
        )
        if type(self.restore_required) is not bool:
            raise CoordinatorLifecycleError("restore_required must be an exact boolean")


@dataclass(frozen=True, slots=True, kw_only=True)
class WorkersAcceptedLifecyclePayload:
    """Child evidence that the exact roster completed authentication/restore."""

    coordinator_pid: int
    run_id: str
    session_id: str
    membership_epoch: int
    world_size: int
    roster_sha256: str
    accepted_evidence_sha256: str

    def __post_init__(self) -> None:
        if type(self) is not WorkersAcceptedLifecyclePayload:
            raise CoordinatorLifecycleError(
                "WORKERS_ACCEPTED payload must be exact WorkersAcceptedLifecyclePayload"
            )
        _lifecycle_integer(
            self.coordinator_pid,
            name="coordinator_pid",
            minimum=1,
            maximum=_MAX_SIGNED_CREDENTIAL,
        )
        _validate_lifecycle_fence(
            run_id=self.run_id,
            session_id=self.session_id,
            membership_epoch=self.membership_epoch,
            world_size=self.world_size,
        )
        _lifecycle_digest(self.roster_sha256, name="roster_sha256")
        _lifecycle_digest(
            self.accepted_evidence_sha256,
            name="accepted_evidence_sha256",
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class PreparedResultLifecyclePayload:
    """Metadata for a separately transferred, fully retained step candidate."""

    coordinator_pid: int
    run_id: str
    session_id: str
    membership_epoch: int
    world_size: int
    candidate_sha256: str
    candidate_bytes: int

    def __post_init__(self) -> None:
        if type(self) is not PreparedResultLifecyclePayload:
            raise CoordinatorLifecycleError(
                "PREPARED_RESULT payload must be exact PreparedResultLifecyclePayload"
            )
        _lifecycle_integer(
            self.coordinator_pid,
            name="coordinator_pid",
            minimum=1,
            maximum=_MAX_SIGNED_CREDENTIAL,
        )
        _validate_lifecycle_fence(
            run_id=self.run_id,
            session_id=self.session_id,
            membership_epoch=self.membership_epoch,
            world_size=self.world_size,
        )
        _lifecycle_digest(self.candidate_sha256, name="candidate_sha256")
        _lifecycle_integer(
            self.candidate_bytes,
            name="candidate_bytes",
            minimum=1,
            maximum=MAX_COORDINATOR_CANDIDATE_BYTES,
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class CommittedLifecyclePayload:
    """First child action after all exact worker commit acknowledgements."""

    coordinator_pid: int
    run_id: str
    session_id: str
    membership_epoch: int
    world_size: int
    candidate_sha256: str

    def __post_init__(self) -> None:
        if type(self) is not CommittedLifecyclePayload:
            raise CoordinatorLifecycleError(
                "COMMITTED payload must be an exact CommittedLifecyclePayload"
            )
        _lifecycle_integer(
            self.coordinator_pid,
            name="coordinator_pid",
            minimum=1,
            maximum=_MAX_SIGNED_CREDENTIAL,
        )
        _validate_lifecycle_fence(
            run_id=self.run_id,
            session_id=self.session_id,
            membership_epoch=self.membership_epoch,
            world_size=self.world_size,
        )
        _lifecycle_digest(self.candidate_sha256, name="candidate_sha256")


@dataclass(frozen=True, slots=True, kw_only=True)
class ChannelEvidenceLifecyclePayload:
    """Digest bindings for postcommit worker-channel telemetry."""

    coordinator_pid: int
    run_id: str
    session_id: str
    membership_epoch: int
    world_size: int
    candidate_sha256: str
    roster_sha256: str
    accepted_evidence_sha256: str
    channel_evidence_sha256: str
    channel_evidence_bytes: int

    def __post_init__(self) -> None:
        if type(self) is not ChannelEvidenceLifecyclePayload:
            raise CoordinatorLifecycleError(
                "CHANNEL_EVIDENCE payload must be exact ChannelEvidenceLifecyclePayload"
            )
        _lifecycle_integer(
            self.coordinator_pid,
            name="coordinator_pid",
            minimum=1,
            maximum=_MAX_SIGNED_CREDENTIAL,
        )
        _validate_lifecycle_fence(
            run_id=self.run_id,
            session_id=self.session_id,
            membership_epoch=self.membership_epoch,
            world_size=self.world_size,
        )
        _lifecycle_digest(self.candidate_sha256, name="candidate_sha256")
        _lifecycle_digest(self.roster_sha256, name="roster_sha256")
        _lifecycle_digest(
            self.accepted_evidence_sha256,
            name="accepted_evidence_sha256",
        )
        _lifecycle_digest(
            self.channel_evidence_sha256,
            name="channel_evidence_sha256",
        )
        _lifecycle_integer(
            self.channel_evidence_bytes,
            name="channel_evidence_bytes",
            minimum=1,
            maximum=MAX_ARG_BYTES,
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class DoneLifecyclePayload:
    """Optional final postcommit child marker."""

    coordinator_pid: int
    run_id: str
    session_id: str
    membership_epoch: int
    world_size: int
    candidate_sha256: str

    def __post_init__(self) -> None:
        if type(self) is not DoneLifecyclePayload:
            raise CoordinatorLifecycleError("DONE payload must be an exact DoneLifecyclePayload")
        _lifecycle_integer(
            self.coordinator_pid,
            name="coordinator_pid",
            minimum=1,
            maximum=_MAX_SIGNED_CREDENTIAL,
        )
        _validate_lifecycle_fence(
            run_id=self.run_id,
            session_id=self.session_id,
            membership_epoch=self.membership_epoch,
            world_size=self.world_size,
        )
        _lifecycle_digest(self.candidate_sha256, name="candidate_sha256")


@dataclass(frozen=True, slots=True, kw_only=True)
class WorkerRosterEntry:
    """One exact direct-child worker credential expectation."""

    rank: int
    pid: int
    uid: int
    gid: int

    def __post_init__(self) -> None:
        if type(self) is not WorkerRosterEntry:
            raise CoordinatorLifecycleError(
                "worker roster entry must be an exact WorkerRosterEntry"
            )
        _lifecycle_integer(
            self.rank,
            name="rank",
            maximum=LOGICAL_SLOT_COUNT - 1,
        )
        _lifecycle_integer(
            self.pid,
            name="pid",
            minimum=1,
            maximum=_MAX_SIGNED_CREDENTIAL,
        )
        _lifecycle_integer(self.uid, name="uid", maximum=_MAX_SIGNED_CREDENTIAL)
        _lifecycle_integer(self.gid, name="gid", maximum=_MAX_SIGNED_CREDENTIAL)


def coordinator_roster_sha256(
    *,
    run_id: str,
    session_id: str,
    membership_epoch: int,
    world_size: int,
    workers: tuple[WorkerRosterEntry, ...],
) -> str:
    """Hash the exact canonical fence and rank-ordered worker roster."""

    _validate_lifecycle_fence(
        run_id=run_id,
        session_id=session_id,
        membership_epoch=membership_epoch,
        world_size=world_size,
    )
    if type(workers) is not tuple or len(workers) != world_size:
        raise CoordinatorLifecycleError("workers must be an exact tuple with one entry per rank")
    records: list[JSONValue] = []
    seen_pids: set[int] = set()
    for rank, entry in enumerate(workers):
        if type(entry) is not WorkerRosterEntry:
            raise CoordinatorLifecycleError("workers must contain exact WorkerRosterEntry values")
        WorkerRosterEntry.__post_init__(entry)
        if entry.rank != rank:
            raise CoordinatorLifecycleError(
                "workers must be contiguous and sorted in canonical rank order"
            )
        if entry.pid in seen_pids:
            raise CoordinatorLifecycleError("worker PIDs must be unique")
        seen_pids.add(entry.pid)
        records.append(
            {
                "gid": entry.gid,
                "pid": entry.pid,
                "rank": entry.rank,
                "uid": entry.uid,
            }
        )
    return canonical_sha256(
        {
            "membership_epoch": membership_epoch,
            "run_id": run_id,
            "schema": "shardlift.coordinator-roster.v1",
            "session_id": session_id,
            "workers": records,
            "world_size": world_size,
        },
        max_bytes=MAX_COORDINATOR_LIFECYCLE_JSON_BYTES,
        max_depth=MAX_COORDINATOR_LIFECYCLE_DEPTH,
        max_items=MAX_COORDINATOR_LIFECYCLE_ITEMS,
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class RosterLifecyclePayload:
    """Parent-selected closed worker roster in canonical rank order."""

    run_id: str
    session_id: str
    membership_epoch: int
    world_size: int
    roster_sha256: str
    workers: tuple[WorkerRosterEntry, ...]

    def __post_init__(self) -> None:
        if type(self) is not RosterLifecyclePayload:
            raise CoordinatorLifecycleError(
                "ROSTER payload must be an exact RosterLifecyclePayload"
            )
        _validate_lifecycle_fence(
            run_id=self.run_id,
            session_id=self.session_id,
            membership_epoch=self.membership_epoch,
            world_size=self.world_size,
        )
        _lifecycle_digest(self.roster_sha256, name="roster_sha256")
        if type(self.workers) is not tuple or len(self.workers) != self.world_size:
            raise CoordinatorLifecycleError(
                "workers must be an exact tuple with one entry per rank"
            )
        seen_pids: set[int] = set()
        for rank, entry in enumerate(self.workers):
            if type(entry) is not WorkerRosterEntry:
                raise CoordinatorLifecycleError(
                    "workers must contain exact WorkerRosterEntry values"
                )
            WorkerRosterEntry.__post_init__(entry)
            if entry.rank != rank:
                raise CoordinatorLifecycleError(
                    "workers must be contiguous and sorted in canonical rank order"
                )
            if entry.pid in seen_pids:
                raise CoordinatorLifecycleError("worker PIDs must be unique")
            seen_pids.add(entry.pid)
        expected_digest = coordinator_roster_sha256(
            run_id=self.run_id,
            session_id=self.session_id,
            membership_epoch=self.membership_epoch,
            world_size=self.world_size,
            workers=self.workers,
        )
        if not hmac.compare_digest(self.roster_sha256, expected_digest):
            raise CoordinatorLifecycleError(
                "roster_sha256 does not bind the exact canonical roster"
            )


@dataclass(frozen=True, slots=True, kw_only=True)
class CommitGoLifecyclePayload:
    """Parent authorization to commit one fully retained candidate digest."""

    run_id: str
    session_id: str
    membership_epoch: int
    world_size: int
    candidate_sha256: str

    def __post_init__(self) -> None:
        if type(self) is not CommitGoLifecyclePayload:
            raise CoordinatorLifecycleError(
                "COMMIT_GO payload must be an exact CommitGoLifecyclePayload"
            )
        _validate_lifecycle_fence(
            run_id=self.run_id,
            session_id=self.session_id,
            membership_epoch=self.membership_epoch,
            world_size=self.world_size,
        )
        _lifecycle_digest(self.candidate_sha256, name="candidate_sha256")


CoordinatorLifecyclePayload: TypeAlias = (
    ReadyLifecyclePayload
    | WorkersAcceptedLifecyclePayload
    | PreparedResultLifecyclePayload
    | CommittedLifecyclePayload
    | ChannelEvidenceLifecyclePayload
    | DoneLifecyclePayload
    | RosterLifecyclePayload
    | CommitGoLifecyclePayload
)


_PAYLOAD_TYPE_BY_KIND: Final[dict[CoordinatorLifecycleKind, type[CoordinatorLifecyclePayload]]] = {
    CoordinatorLifecycleKind.READY: ReadyLifecyclePayload,
    CoordinatorLifecycleKind.WORKERS_ACCEPTED: WorkersAcceptedLifecyclePayload,
    CoordinatorLifecycleKind.PREPARED_RESULT: PreparedResultLifecyclePayload,
    CoordinatorLifecycleKind.COMMITTED: CommittedLifecyclePayload,
    CoordinatorLifecycleKind.CHANNEL_EVIDENCE: ChannelEvidenceLifecyclePayload,
    CoordinatorLifecycleKind.DONE: DoneLifecyclePayload,
    CoordinatorLifecycleKind.ROSTER: RosterLifecyclePayload,
    CoordinatorLifecycleKind.COMMIT_GO: CommitGoLifecyclePayload,
}


@dataclass(frozen=True, slots=True, kw_only=True)
class CoordinatorLifecycleFrame:
    """One direction-local, exactly sequenced lifecycle message."""

    kind: CoordinatorLifecycleKind
    sequence: int
    payload: CoordinatorLifecyclePayload

    def __post_init__(self) -> None:
        if type(self) is not CoordinatorLifecycleFrame:
            raise CoordinatorLifecycleError("frame must be an exact CoordinatorLifecycleFrame")
        if type(self.kind) is not CoordinatorLifecycleKind:
            raise CoordinatorLifecycleError("kind must be an exact CoordinatorLifecycleKind")
        _lifecycle_integer(self.sequence, name="sequence")
        expected_type = _PAYLOAD_TYPE_BY_KIND[self.kind]
        if type(self.payload) is not expected_type:
            raise CoordinatorLifecycleError(
                f"{self.kind.name} requires an exact {expected_type.__name__} payload"
            )
        expected_sequence = lifecycle_kind_sequence(self.kind)
        if self.sequence != expected_sequence:
            raise CoordinatorLifecycleError(
                f"{self.kind.name} requires direction-local sequence {expected_sequence}"
            )
        self.payload.__post_init__()


def lifecycle_kind_direction(
    kind: CoordinatorLifecycleKind,
) -> CoordinatorLifecycleDirection:
    """Return the only permitted direction for an exact lifecycle kind."""

    if type(kind) is not CoordinatorLifecycleKind:
        raise CoordinatorLifecycleError("kind must be an exact CoordinatorLifecycleKind")
    if kind in _CHILD_KINDS:
        return CoordinatorLifecycleDirection.CHILD_TO_PARENT
    return CoordinatorLifecycleDirection.PARENT_TO_CHILD


def lifecycle_kind_sequence(kind: CoordinatorLifecycleKind) -> int:
    """Return the fixed zero-based sequence number for a lifecycle kind."""

    direction = lifecycle_kind_direction(kind)
    kinds = (
        _CHILD_KINDS
        if direction is CoordinatorLifecycleDirection.CHILD_TO_PARENT
        else _PARENT_KINDS
    )
    return kinds.index(kind)


_PAYLOAD_SCHEMAS: Final = {
    CoordinatorLifecycleKind.READY: "shardlift.coordinator-lifecycle.ready.v1",
    CoordinatorLifecycleKind.WORKERS_ACCEPTED: (
        "shardlift.coordinator-lifecycle.workers-accepted.v1"
    ),
    CoordinatorLifecycleKind.PREPARED_RESULT: (
        "shardlift.coordinator-lifecycle.prepared-result.v1"
    ),
    CoordinatorLifecycleKind.COMMITTED: "shardlift.coordinator-lifecycle.committed.v1",
    CoordinatorLifecycleKind.CHANNEL_EVIDENCE: (
        "shardlift.coordinator-lifecycle.channel-evidence.v2"
    ),
    CoordinatorLifecycleKind.DONE: "shardlift.coordinator-lifecycle.done.v1",
    CoordinatorLifecycleKind.ROSTER: "shardlift.coordinator-lifecycle.roster.v1",
    CoordinatorLifecycleKind.COMMIT_GO: "shardlift.coordinator-lifecycle.commit-go.v1",
}
_PAYLOAD_KEYS: Final = {
    CoordinatorLifecycleKind.READY: frozenset(
        (
            "coordinator_gid",
            "coordinator_pid",
            "coordinator_uid",
            "membership_epoch",
            "model_schema_sha256",
            "prior_cursor_batch",
            "prior_cursor_epoch",
            "prior_global_step",
            "prior_logical_state_sha256",
            "restore_required",
            "run_id",
            "schema",
            "session_id",
            "socket_device",
            "socket_inode",
            "socket_path",
            "world_size",
        )
    ),
    CoordinatorLifecycleKind.WORKERS_ACCEPTED: frozenset(
        (
            "accepted_evidence_sha256",
            "coordinator_pid",
            "membership_epoch",
            "roster_sha256",
            "run_id",
            "schema",
            "session_id",
            "world_size",
        )
    ),
    CoordinatorLifecycleKind.PREPARED_RESULT: frozenset(
        (
            "candidate_bytes",
            "candidate_sha256",
            "coordinator_pid",
            "membership_epoch",
            "run_id",
            "schema",
            "session_id",
            "world_size",
        )
    ),
    CoordinatorLifecycleKind.COMMITTED: frozenset(
        (
            "candidate_sha256",
            "coordinator_pid",
            "membership_epoch",
            "run_id",
            "schema",
            "session_id",
            "world_size",
        )
    ),
    CoordinatorLifecycleKind.CHANNEL_EVIDENCE: frozenset(
        (
            "accepted_evidence_sha256",
            "candidate_sha256",
            "channel_evidence_bytes",
            "channel_evidence_sha256",
            "coordinator_pid",
            "membership_epoch",
            "roster_sha256",
            "run_id",
            "schema",
            "session_id",
            "world_size",
        )
    ),
    CoordinatorLifecycleKind.DONE: frozenset(
        (
            "candidate_sha256",
            "coordinator_pid",
            "membership_epoch",
            "run_id",
            "schema",
            "session_id",
            "world_size",
        )
    ),
    CoordinatorLifecycleKind.ROSTER: frozenset(
        (
            "membership_epoch",
            "roster_sha256",
            "run_id",
            "schema",
            "session_id",
            "workers",
            "world_size",
        )
    ),
    CoordinatorLifecycleKind.COMMIT_GO: frozenset(
        (
            "candidate_sha256",
            "membership_epoch",
            "run_id",
            "schema",
            "session_id",
            "world_size",
        )
    ),
}


class _FencedPayload(Protocol):
    @property
    def membership_epoch(self) -> int: ...

    @property
    def run_id(self) -> str: ...

    @property
    def session_id(self) -> str: ...

    @property
    def world_size(self) -> int: ...


def _fence_document(payload: _FencedPayload) -> dict[str, JSONValue]:
    return {
        "membership_epoch": payload.membership_epoch,
        "run_id": payload.run_id,
        "session_id": payload.session_id,
        "world_size": payload.world_size,
    }


def _payload_document(
    kind: CoordinatorLifecycleKind,
    payload: CoordinatorLifecyclePayload,
) -> dict[str, JSONValue]:
    expected_type = _PAYLOAD_TYPE_BY_KIND[kind]
    if type(payload) is not expected_type:
        raise CoordinatorLifecycleError(
            f"{kind.name} requires an exact {expected_type.__name__} payload"
        )
    payload.__post_init__()
    document = _fence_document(cast(_FencedPayload, payload))
    document["schema"] = _PAYLOAD_SCHEMAS[kind]
    if kind is CoordinatorLifecycleKind.READY:
        ready = cast(ReadyLifecyclePayload, payload)
        document.update(
            {
                "coordinator_gid": ready.coordinator_gid,
                "coordinator_pid": ready.coordinator_pid,
                "coordinator_uid": ready.coordinator_uid,
                "model_schema_sha256": ready.model_schema_sha256,
                "prior_cursor_batch": ready.prior_cursor_batch,
                "prior_cursor_epoch": ready.prior_cursor_epoch,
                "prior_global_step": ready.prior_global_step,
                "prior_logical_state_sha256": ready.prior_logical_state_sha256,
                "restore_required": ready.restore_required,
                "socket_device": ready.socket_device,
                "socket_inode": ready.socket_inode,
                "socket_path": ready.socket_path,
            }
        )
    elif kind is CoordinatorLifecycleKind.WORKERS_ACCEPTED:
        accepted = cast(WorkersAcceptedLifecyclePayload, payload)
        document.update(
            {
                "accepted_evidence_sha256": accepted.accepted_evidence_sha256,
                "coordinator_pid": accepted.coordinator_pid,
                "roster_sha256": accepted.roster_sha256,
            }
        )
    elif kind is CoordinatorLifecycleKind.PREPARED_RESULT:
        prepared = cast(PreparedResultLifecyclePayload, payload)
        document.update(
            {
                "candidate_bytes": prepared.candidate_bytes,
                "candidate_sha256": prepared.candidate_sha256,
                "coordinator_pid": prepared.coordinator_pid,
            }
        )
    elif kind is CoordinatorLifecycleKind.COMMITTED:
        committed = cast(CommittedLifecyclePayload, payload)
        document.update(
            {
                "candidate_sha256": committed.candidate_sha256,
                "coordinator_pid": committed.coordinator_pid,
            }
        )
    elif kind is CoordinatorLifecycleKind.CHANNEL_EVIDENCE:
        evidence = cast(ChannelEvidenceLifecyclePayload, payload)
        document.update(
            {
                "accepted_evidence_sha256": evidence.accepted_evidence_sha256,
                "candidate_sha256": evidence.candidate_sha256,
                "channel_evidence_bytes": evidence.channel_evidence_bytes,
                "channel_evidence_sha256": evidence.channel_evidence_sha256,
                "coordinator_pid": evidence.coordinator_pid,
                "roster_sha256": evidence.roster_sha256,
            }
        )
    elif kind is CoordinatorLifecycleKind.DONE:
        done = cast(DoneLifecyclePayload, payload)
        document.update(
            {
                "candidate_sha256": done.candidate_sha256,
                "coordinator_pid": done.coordinator_pid,
            }
        )
    elif kind is CoordinatorLifecycleKind.ROSTER:
        roster = cast(RosterLifecyclePayload, payload)
        document.update(
            {
                "roster_sha256": roster.roster_sha256,
                "workers": [
                    {
                        "gid": worker.gid,
                        "pid": worker.pid,
                        "rank": worker.rank,
                        "uid": worker.uid,
                    }
                    for worker in roster.workers
                ],
            }
        )
    else:
        commit_go = cast(CommitGoLifecyclePayload, payload)
        document["candidate_sha256"] = commit_go.candidate_sha256
    if set(document) != _PAYLOAD_KEYS[kind]:
        raise CoordinatorLifecycleError("internal lifecycle payload schema mismatch")
    return document


def _frame_crc32(prefix_without_crc: bytes, payload: bytes) -> int:
    """Return unsigned IEEE CRC-32 over the header fields and payload."""

    return binascii.crc32(payload, binascii.crc32(prefix_without_crc)) & 0xFFFF_FFFF


def encode_coordinator_lifecycle_frame(frame: CoordinatorLifecycleFrame) -> bytes:
    """Encode one exact lifecycle frame with an IEEE CRC-32 checksum."""

    if type(frame) is not CoordinatorLifecycleFrame:
        raise CoordinatorLifecycleError("frame must be an exact CoordinatorLifecycleFrame")
    CoordinatorLifecycleFrame.__post_init__(frame)
    try:
        payload = encode_canonical_json(
            _payload_document(frame.kind, frame.payload),
            max_bytes=MAX_COORDINATOR_LIFECYCLE_JSON_BYTES,
            max_depth=MAX_COORDINATOR_LIFECYCLE_DEPTH,
            max_items=MAX_COORDINATOR_LIFECYCLE_ITEMS,
        )
    except CanonicalJSONError as error:
        raise CoordinatorLifecycleLimitError(
            "lifecycle payload violates its canonical JSON budget"
        ) from error
    prefix = _LIFECYCLE_PREFIX_WITHOUT_CRC.pack(
        COORDINATOR_LIFECYCLE_MAGIC,
        COORDINATOR_LIFECYCLE_VERSION,
        frame.kind.value,
        0,
        len(payload),
        frame.sequence,
    )
    checksum = _LIFECYCLE_CRC32.pack(_frame_crc32(prefix, payload))
    return prefix + checksum + payload


def _payload_object(kind: CoordinatorLifecycleKind, payload: bytes) -> dict[str, JSONValue]:
    try:
        value = decode_canonical_json(
            payload,
            max_bytes=MAX_COORDINATOR_LIFECYCLE_JSON_BYTES,
            max_depth=MAX_COORDINATOR_LIFECYCLE_DEPTH,
            max_items=MAX_COORDINATOR_LIFECYCLE_ITEMS,
        )
    except CanonicalJSONError as error:
        raise CoordinatorLifecycleError("lifecycle payload is not canonical JSON") from error
    if type(value) is not dict or set(value) != _PAYLOAD_KEYS[kind]:
        raise CoordinatorLifecycleError(f"{kind.name} payload schema is not closed")
    document = value
    if _exact_string(document, "schema") != _PAYLOAD_SCHEMAS[kind]:
        raise CoordinatorLifecycleError(f"{kind.name} payload schema is unsupported")
    return document


def _decode_workers(value: JSONValue) -> tuple[WorkerRosterEntry, ...]:
    if type(value) is not list:
        raise CoordinatorLifecycleError("workers must be a canonical list")
    workers: list[WorkerRosterEntry] = []
    keys = {"gid", "pid", "rank", "uid"}
    for item in value:
        if type(item) is not dict or set(item) != keys:
            raise CoordinatorLifecycleError("worker roster entry schema is not closed")
        workers.append(
            WorkerRosterEntry(
                rank=_exact_integer(item, "rank"),
                pid=_exact_integer(item, "pid"),
                uid=_exact_integer(item, "uid"),
                gid=_exact_integer(item, "gid"),
            )
        )
    return tuple(workers)


class _FenceArguments(TypedDict):
    run_id: str
    session_id: str
    membership_epoch: int
    world_size: int


def _decode_payload(
    kind: CoordinatorLifecycleKind,
    encoded: bytes,
) -> CoordinatorLifecyclePayload:
    document = _payload_object(kind, encoded)
    common: _FenceArguments = {
        "run_id": _exact_string(document, "run_id"),
        "session_id": _exact_string(document, "session_id"),
        "membership_epoch": _exact_integer(document, "membership_epoch"),
        "world_size": _exact_integer(document, "world_size"),
    }
    if kind is CoordinatorLifecycleKind.READY:
        return ReadyLifecyclePayload(
            coordinator_pid=_exact_integer(document, "coordinator_pid"),
            coordinator_uid=_exact_integer(document, "coordinator_uid"),
            coordinator_gid=_exact_integer(document, "coordinator_gid"),
            socket_path=_exact_string(document, "socket_path"),
            socket_device=_exact_integer(document, "socket_device"),
            socket_inode=_exact_integer(document, "socket_inode"),
            model_schema_sha256=_exact_string(document, "model_schema_sha256"),
            prior_global_step=_exact_integer(document, "prior_global_step"),
            prior_cursor_epoch=_exact_integer(document, "prior_cursor_epoch"),
            prior_cursor_batch=_exact_integer(document, "prior_cursor_batch"),
            prior_logical_state_sha256=_exact_string(
                document,
                "prior_logical_state_sha256",
            ),
            restore_required=_exact_boolean(document, "restore_required"),
            **common,
        )
    if kind is CoordinatorLifecycleKind.WORKERS_ACCEPTED:
        return WorkersAcceptedLifecyclePayload(
            coordinator_pid=_exact_integer(document, "coordinator_pid"),
            roster_sha256=_exact_string(document, "roster_sha256"),
            accepted_evidence_sha256=_exact_string(
                document,
                "accepted_evidence_sha256",
            ),
            **common,
        )
    if kind is CoordinatorLifecycleKind.PREPARED_RESULT:
        return PreparedResultLifecyclePayload(
            coordinator_pid=_exact_integer(document, "coordinator_pid"),
            candidate_sha256=_exact_string(document, "candidate_sha256"),
            candidate_bytes=_exact_integer(document, "candidate_bytes"),
            **common,
        )
    if kind is CoordinatorLifecycleKind.COMMITTED:
        return CommittedLifecyclePayload(
            coordinator_pid=_exact_integer(document, "coordinator_pid"),
            candidate_sha256=_exact_string(document, "candidate_sha256"),
            **common,
        )
    if kind is CoordinatorLifecycleKind.CHANNEL_EVIDENCE:
        return ChannelEvidenceLifecyclePayload(
            coordinator_pid=_exact_integer(document, "coordinator_pid"),
            accepted_evidence_sha256=_exact_string(
                document,
                "accepted_evidence_sha256",
            ),
            candidate_sha256=_exact_string(document, "candidate_sha256"),
            roster_sha256=_exact_string(document, "roster_sha256"),
            channel_evidence_sha256=_exact_string(
                document,
                "channel_evidence_sha256",
            ),
            channel_evidence_bytes=_exact_integer(document, "channel_evidence_bytes"),
            **common,
        )
    if kind is CoordinatorLifecycleKind.DONE:
        return DoneLifecyclePayload(
            coordinator_pid=_exact_integer(document, "coordinator_pid"),
            candidate_sha256=_exact_string(document, "candidate_sha256"),
            **common,
        )
    if kind is CoordinatorLifecycleKind.ROSTER:
        return RosterLifecyclePayload(
            roster_sha256=_exact_string(document, "roster_sha256"),
            workers=_decode_workers(document["workers"]),
            **common,
        )
    return CommitGoLifecyclePayload(
        candidate_sha256=_exact_string(document, "candidate_sha256"),
        **common,
    )


def decode_coordinator_lifecycle_frame(encoded: bytes) -> CoordinatorLifecycleFrame:
    """Decode one complete frame, rejecting truncation, trailing bytes, and corruption."""

    if type(encoded) is not bytes:
        raise CoordinatorLifecycleError("lifecycle frame must be exact bytes")
    if len(encoded) < COORDINATOR_LIFECYCLE_HEADER_BYTES:
        raise CoordinatorLifecycleError("lifecycle frame is truncated before its header")
    prefix = encoded[: _LIFECYCLE_PREFIX_WITHOUT_CRC.size]
    checksum_bytes = encoded[
        _LIFECYCLE_PREFIX_WITHOUT_CRC.size : COORDINATOR_LIFECYCLE_HEADER_BYTES
    ]
    magic, version, raw_kind, flags, payload_length, sequence = (
        _LIFECYCLE_PREFIX_WITHOUT_CRC.unpack(prefix)
    )
    if magic != COORDINATOR_LIFECYCLE_MAGIC:
        raise CoordinatorLifecycleError("lifecycle frame magic is invalid")
    if version != COORDINATOR_LIFECYCLE_VERSION:
        raise CoordinatorLifecycleError("lifecycle frame version is unsupported")
    if flags != 0:
        raise CoordinatorLifecycleError("lifecycle frame flags must be zero")
    try:
        kind = CoordinatorLifecycleKind(raw_kind)
    except ValueError as error:
        raise CoordinatorLifecycleError("lifecycle frame kind is unsupported") from error
    if payload_length > MAX_COORDINATOR_LIFECYCLE_JSON_BYTES:
        raise CoordinatorLifecycleLimitError(
            "lifecycle JSON payload exceeds its explicit byte budget"
        )
    expected_length = COORDINATOR_LIFECYCLE_HEADER_BYTES + payload_length
    if len(encoded) < expected_length:
        raise CoordinatorLifecycleError("lifecycle frame payload is truncated")
    if len(encoded) > expected_length:
        raise CoordinatorLifecycleError("lifecycle frame has trailing bytes")
    payload = encoded[COORDINATOR_LIFECYCLE_HEADER_BYTES:]
    claimed_checksum = _LIFECYCLE_CRC32.unpack(checksum_bytes)[0]
    expected_checksum = _frame_crc32(prefix, payload)
    if not hmac.compare_digest(
        claimed_checksum.to_bytes(4, "big"),
        expected_checksum.to_bytes(4, "big"),
    ):
        raise CoordinatorLifecycleChecksumError("lifecycle IEEE CRC-32 checksum is invalid")
    try:
        decoded_payload = _decode_payload(kind, payload)
        frame = CoordinatorLifecycleFrame(
            kind=kind,
            sequence=sequence,
            payload=decoded_payload,
        )
    except (KeyError, TypeError, ValueError) as error:
        if isinstance(error, CoordinatorLifecycleError):
            raise
        raise CoordinatorLifecycleError("lifecycle payload is invalid") from error
    if encode_coordinator_lifecycle_frame(frame) != encoded:
        raise CoordinatorLifecycleError("lifecycle frame did not round-trip exactly")
    return frame


_LifecycleFence: TypeAlias = tuple[str, str, int, int]


def _lifecycle_fence(payload: CoordinatorLifecyclePayload) -> _LifecycleFence:
    fenced = cast(_FencedPayload, payload)
    return (
        fenced.run_id,
        fenced.session_id,
        fenced.membership_epoch,
        fenced.world_size,
    )


def _child_coordinator_pid(payload: CoordinatorLifecyclePayload) -> int | None:
    if type(payload) in (
        ReadyLifecyclePayload,
        WorkersAcceptedLifecyclePayload,
        PreparedResultLifecyclePayload,
        CommittedLifecyclePayload,
        ChannelEvidenceLifecyclePayload,
        DoneLifecyclePayload,
    ):
        return cast(
            ReadyLifecyclePayload
            | WorkersAcceptedLifecyclePayload
            | PreparedResultLifecyclePayload
            | CommittedLifecyclePayload
            | ChannelEvidenceLifecyclePayload
            | DoneLifecyclePayload,
            payload,
        ).coordinator_pid
    return None


class CoordinatorLifecycleSequence:
    """Low-level continuity checker for one lifecycle direction.

    This helper binds the fence and every identity repeated within its one
    direction, but it cannot enforce parent/child interleaving or bind a
    parent's ``COMMIT_GO`` to a child's prepared candidate.  It is therefore
    not an authority validator.  Security-sensitive callers must use
    :class:`CoordinatorLifecycleTranscript`.
    """

    __slots__ = (
        "_accepted_evidence_sha256",
        "_candidate_sha256",
        "_coordinator_pid",
        "_direction",
        "_fence",
        "_next_index",
        "_roster_sha256",
    )

    def __init__(self, direction: CoordinatorLifecycleDirection) -> None:
        if type(direction) is not CoordinatorLifecycleDirection:
            raise CoordinatorLifecycleError(
                "direction must be an exact CoordinatorLifecycleDirection"
            )
        self._direction = direction
        self._next_index = 0
        self._fence: _LifecycleFence | None = None
        self._coordinator_pid: int | None = None
        self._roster_sha256: str | None = None
        self._accepted_evidence_sha256: str | None = None
        self._candidate_sha256: str | None = None

    @property
    def direction(self) -> CoordinatorLifecycleDirection:
        return self._direction

    @property
    def expected_kind(self) -> CoordinatorLifecycleKind | None:
        kinds = (
            _CHILD_KINDS
            if self._direction is CoordinatorLifecycleDirection.CHILD_TO_PARENT
            else _PARENT_KINDS
        )
        if self._next_index == len(kinds):
            return None
        return kinds[self._next_index]

    @property
    def complete(self) -> bool:
        if self._direction is CoordinatorLifecycleDirection.CHILD_TO_PARENT:
            return self._next_index in (len(_CHILD_KINDS) - 1, len(_CHILD_KINDS))
        return self._next_index == len(_PARENT_KINDS)

    def accept(self, frame: CoordinatorLifecycleFrame) -> None:
        """Advance only for the exact next kind and continuous local identities."""

        if type(frame) is not CoordinatorLifecycleFrame:
            raise CoordinatorLifecycleError("frame must be an exact CoordinatorLifecycleFrame")
        CoordinatorLifecycleFrame.__post_init__(frame)
        expected = self.expected_kind
        if expected is None:
            raise CoordinatorLifecycleError("lifecycle sequence is already complete")
        if frame.kind is not expected:
            raise CoordinatorLifecycleError(
                f"expected {expected.name} at sequence {self._next_index}, got {frame.kind.name}"
            )

        observed_fence = _lifecycle_fence(frame.payload)
        next_fence = self._fence
        if next_fence is None:
            next_fence = observed_fence
        elif observed_fence != next_fence:
            raise CoordinatorLifecycleError(
                "lifecycle direction changed its run/session membership fence"
            )

        observed_pid = _child_coordinator_pid(frame.payload)
        next_pid = self._coordinator_pid
        if observed_pid is not None:
            if next_pid is None:
                next_pid = observed_pid
            elif observed_pid != next_pid:
                raise CoordinatorLifecycleError("child lifecycle direction changed coordinator_pid")

        next_roster = self._roster_sha256
        next_accepted_evidence = self._accepted_evidence_sha256
        if frame.kind is CoordinatorLifecycleKind.ROSTER:
            next_roster = cast(RosterLifecyclePayload, frame.payload).roster_sha256
        elif frame.kind is CoordinatorLifecycleKind.WORKERS_ACCEPTED:
            accepted = cast(
                WorkersAcceptedLifecyclePayload,
                frame.payload,
            )
            next_roster = accepted.roster_sha256
            next_accepted_evidence = accepted.accepted_evidence_sha256
        elif frame.kind is CoordinatorLifecycleKind.CHANNEL_EVIDENCE:
            evidence = cast(
                ChannelEvidenceLifecyclePayload,
                frame.payload,
            )
            observed_roster = evidence.roster_sha256
            if next_roster is None or not hmac.compare_digest(observed_roster, next_roster):
                raise CoordinatorLifecycleError(
                    "channel evidence changed the direction-local roster digest"
                )
            accepted_evidence_sha256 = next_accepted_evidence
            if accepted_evidence_sha256 is None or not hmac.compare_digest(
                evidence.accepted_evidence_sha256,
                accepted_evidence_sha256,
            ):
                raise CoordinatorLifecycleError(
                    "channel evidence changed the accepted-worker evidence digest"
                )

        next_candidate = self._candidate_sha256
        if frame.kind in (
            CoordinatorLifecycleKind.PREPARED_RESULT,
            CoordinatorLifecycleKind.COMMIT_GO,
        ):
            next_candidate = cast(
                PreparedResultLifecyclePayload | CommitGoLifecyclePayload,
                frame.payload,
            ).candidate_sha256
        elif frame.kind in (
            CoordinatorLifecycleKind.COMMITTED,
            CoordinatorLifecycleKind.CHANNEL_EVIDENCE,
            CoordinatorLifecycleKind.DONE,
        ):
            observed_candidate = cast(
                CommittedLifecyclePayload | ChannelEvidenceLifecyclePayload | DoneLifecyclePayload,
                frame.payload,
            ).candidate_sha256
            if next_candidate is None or not hmac.compare_digest(
                observed_candidate,
                next_candidate,
            ):
                raise CoordinatorLifecycleError(
                    "child lifecycle direction changed the prepared candidate digest"
                )

        self._fence = next_fence
        self._coordinator_pid = next_pid
        self._roster_sha256 = next_roster
        self._accepted_evidence_sha256 = next_accepted_evidence
        self._candidate_sha256 = next_candidate
        self._next_index += 1

    def finish(self) -> None:
        """Assert that all required frames arrived (DONE is optional)."""

        if not self.complete:
            expected = self.expected_kind
            name = "none" if expected is None else expected.name
            raise CoordinatorLifecycleError(
                f"lifecycle sequence is incomplete; next required kind is {name}"
            )


class _CoordinatorTranscriptStage(IntEnum):
    READY = 0
    ROSTER = 1
    WORKERS_ACCEPTED = 2
    PREPARED_RESULT = 3
    CANDIDATE_RETENTION = 4
    COMMIT_GO = 5
    COMMITTED = 6
    CHANNEL_EVIDENCE = 7
    CHANNEL_EVIDENCE_RETENTION = 8
    OPTIONAL_DONE = 9
    COMPLETE = 10


_TRANSCRIPT_KIND_BY_STAGE: Final = {
    _CoordinatorTranscriptStage.READY: CoordinatorLifecycleKind.READY,
    _CoordinatorTranscriptStage.ROSTER: CoordinatorLifecycleKind.ROSTER,
    _CoordinatorTranscriptStage.WORKERS_ACCEPTED: (CoordinatorLifecycleKind.WORKERS_ACCEPTED),
    _CoordinatorTranscriptStage.PREPARED_RESULT: (CoordinatorLifecycleKind.PREPARED_RESULT),
    _CoordinatorTranscriptStage.COMMIT_GO: CoordinatorLifecycleKind.COMMIT_GO,
    _CoordinatorTranscriptStage.COMMITTED: CoordinatorLifecycleKind.COMMITTED,
    _CoordinatorTranscriptStage.CHANNEL_EVIDENCE: (CoordinatorLifecycleKind.CHANNEL_EVIDENCE),
    _CoordinatorTranscriptStage.OPTIONAL_DONE: CoordinatorLifecycleKind.DONE,
}


def _snapshot_trusted_ready(value: ReadyLifecyclePayload) -> ReadyLifecyclePayload:
    if type(value) is not ReadyLifecyclePayload:
        raise CoordinatorLifecycleError(
            "trusted_ready must be an exact independently constructed READY payload"
        )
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


class CoordinatorLifecycleTranscript:
    """Validate one complete duplex lifecycle against independent authority.

    ``trusted_ready`` must be assembled from supervisor-owned configuration,
    the direct child handle, and independently checked endpoint/recovery state;
    it must never be copied blindly from the received ``READY`` frame.  This
    class compares lifecycle claims with that snapshot.  It does not inspect OS
    peer credentials and makes no ``SO_PEERCRED`` claim for inherited pipes or
    socketpairs.

    Candidate bytes are retained and decoded before ``COMMIT_GO`` is accepted.
    Channel-evidence bytes are retained and hash/length checked before the
    transcript may finish; their semantic codec must externally validate the
    retained roster, candidate, and accepted-worker evidence anchors.
    """

    __slots__ = (
        "_accepted_evidence_sha256",
        "_candidate_bytes",
        "_candidate_sha256",
        "_candidate_validated",
        "_channel_evidence_bytes",
        "_channel_evidence_sha256",
        "_retained_candidate_wire",
        "_retained_channel_evidence",
        "_roster_sha256",
        "_stage",
        "_trusted_ready",
    )

    def __init__(self, trusted_ready: ReadyLifecyclePayload) -> None:
        self._trusted_ready = _snapshot_trusted_ready(trusted_ready)
        self._stage = _CoordinatorTranscriptStage.READY
        self._roster_sha256: str | None = None
        self._accepted_evidence_sha256: str | None = None
        self._candidate_sha256: str | None = None
        self._candidate_bytes: int | None = None
        self._retained_candidate_wire: bytes | None = None
        self._candidate_validated = False
        self._channel_evidence_sha256: str | None = None
        self._channel_evidence_bytes: int | None = None
        self._retained_channel_evidence: bytes | None = None

    @property
    def trusted_ready(self) -> ReadyLifecyclePayload:
        """Return the independent immutable READY expectation snapshot."""

        return _snapshot_trusted_ready(self._trusted_ready)

    @property
    def expected_kind(self) -> CoordinatorLifecycleKind | None:
        """Return the next frame kind, or ``None`` while bytes must be retained."""

        return _TRANSCRIPT_KIND_BY_STAGE.get(self._stage)

    @property
    def candidate_retention_required(self) -> bool:
        return self._stage is _CoordinatorTranscriptStage.CANDIDATE_RETENTION

    @property
    def roster_sha256(self) -> str | None:
        """Return the parent-authorized roster anchor once accepted."""

        return self._roster_sha256

    @property
    def accepted_evidence_sha256(self) -> str | None:
        """Return the worker-acceptance evidence anchor once announced."""

        return self._accepted_evidence_sha256

    @property
    def candidate_sha256(self) -> str | None:
        """Return the retained candidate anchor once announced."""

        return self._candidate_sha256

    @property
    def channel_evidence_retention_required(self) -> bool:
        return self._stage is _CoordinatorTranscriptStage.CHANNEL_EVIDENCE_RETENTION

    @property
    def finishable(self) -> bool:
        return self._stage in (
            _CoordinatorTranscriptStage.OPTIONAL_DONE,
            _CoordinatorTranscriptStage.COMPLETE,
        )

    @property
    def complete(self) -> bool:
        return self._stage is _CoordinatorTranscriptStage.COMPLETE

    def _require_fence(self, payload: CoordinatorLifecyclePayload) -> None:
        if _lifecycle_fence(payload) != _lifecycle_fence(self._trusted_ready):
            raise CoordinatorLifecycleError(
                "lifecycle frame does not match the trusted run/session membership fence"
            )

    def _require_child_identity(self, payload: CoordinatorLifecyclePayload) -> None:
        observed = _child_coordinator_pid(payload)
        if observed != self._trusted_ready.coordinator_pid:
            raise CoordinatorLifecycleError(
                "child lifecycle frame does not match trusted coordinator_pid"
            )

    def _require_candidate_digest(self, observed: str) -> None:
        expected = self._candidate_sha256
        if expected is None or not hmac.compare_digest(observed, expected):
            raise CoordinatorLifecycleError(
                "lifecycle frame does not match the retained candidate digest"
            )

    def accept(self, frame: CoordinatorLifecycleFrame) -> None:
        """Accept exactly the next globally interleaved and authority-bound frame."""

        if type(frame) is not CoordinatorLifecycleFrame:
            raise CoordinatorLifecycleError("frame must be an exact CoordinatorLifecycleFrame")
        CoordinatorLifecycleFrame.__post_init__(frame)
        expected = self.expected_kind
        if expected is None:
            if self._stage is _CoordinatorTranscriptStage.CANDIDATE_RETENTION:
                raise CoordinatorLifecycleError(
                    "prepared candidate bytes must be retained before another frame"
                )
            if self._stage is _CoordinatorTranscriptStage.CHANNEL_EVIDENCE_RETENTION:
                raise CoordinatorLifecycleError(
                    "channel evidence bytes must be retained before another frame"
                )
            raise CoordinatorLifecycleError("coordinator lifecycle transcript is complete")
        if frame.kind is not expected:
            raise CoordinatorLifecycleError(
                f"expected globally interleaved {expected.name}, got {frame.kind.name}"
            )

        payload = frame.payload
        if frame.kind is CoordinatorLifecycleKind.READY:
            ready = cast(ReadyLifecyclePayload, payload)
            if ready != self._trusted_ready:
                raise CoordinatorLifecycleError(
                    "READY does not match independently trusted coordinator expectations"
                )
            self._stage = _CoordinatorTranscriptStage.ROSTER
            return

        self._require_fence(payload)
        if frame.kind is CoordinatorLifecycleKind.ROSTER:
            roster = cast(RosterLifecyclePayload, payload)
            self._roster_sha256 = roster.roster_sha256
            self._stage = _CoordinatorTranscriptStage.WORKERS_ACCEPTED
            return

        if frame.kind is CoordinatorLifecycleKind.WORKERS_ACCEPTED:
            accepted = cast(WorkersAcceptedLifecyclePayload, payload)
            self._require_child_identity(accepted)
            roster_sha256 = self._roster_sha256
            if roster_sha256 is None or not hmac.compare_digest(
                accepted.roster_sha256,
                roster_sha256,
            ):
                raise CoordinatorLifecycleError(
                    "WORKERS_ACCEPTED does not match the parent-authorized roster"
                )
            self._accepted_evidence_sha256 = accepted.accepted_evidence_sha256
            self._stage = _CoordinatorTranscriptStage.PREPARED_RESULT
            return

        if frame.kind is CoordinatorLifecycleKind.PREPARED_RESULT:
            prepared = cast(PreparedResultLifecyclePayload, payload)
            self._require_child_identity(prepared)
            self._candidate_sha256 = prepared.candidate_sha256
            self._candidate_bytes = prepared.candidate_bytes
            self._stage = _CoordinatorTranscriptStage.CANDIDATE_RETENTION
            return

        if frame.kind is CoordinatorLifecycleKind.COMMIT_GO:
            commit_go = cast(CommitGoLifecyclePayload, payload)
            self._require_candidate_digest(commit_go.candidate_sha256)
            if self._retained_candidate_wire is None or not self._candidate_validated:
                raise CoordinatorLifecycleError(
                    "COMMIT_GO requires a retained and decoded candidate"
                )
            self._stage = _CoordinatorTranscriptStage.COMMITTED
            return

        if frame.kind is CoordinatorLifecycleKind.COMMITTED:
            committed = cast(CommittedLifecyclePayload, payload)
            self._require_child_identity(committed)
            self._require_candidate_digest(committed.candidate_sha256)
            self._stage = _CoordinatorTranscriptStage.CHANNEL_EVIDENCE
            return

        if frame.kind is CoordinatorLifecycleKind.CHANNEL_EVIDENCE:
            evidence = cast(ChannelEvidenceLifecyclePayload, payload)
            self._require_child_identity(evidence)
            self._require_candidate_digest(evidence.candidate_sha256)
            roster_sha256 = self._roster_sha256
            if roster_sha256 is None or not hmac.compare_digest(
                evidence.roster_sha256,
                roster_sha256,
            ):
                raise CoordinatorLifecycleError(
                    "CHANNEL_EVIDENCE does not match the parent-authorized roster"
                )
            accepted_evidence_sha256 = self._accepted_evidence_sha256
            if accepted_evidence_sha256 is None or not hmac.compare_digest(
                evidence.accepted_evidence_sha256,
                accepted_evidence_sha256,
            ):
                raise CoordinatorLifecycleError(
                    "CHANNEL_EVIDENCE does not match WORKERS_ACCEPTED evidence"
                )
            self._channel_evidence_sha256 = evidence.channel_evidence_sha256
            self._channel_evidence_bytes = evidence.channel_evidence_bytes
            self._stage = _CoordinatorTranscriptStage.CHANNEL_EVIDENCE_RETENTION
            return

        done = cast(DoneLifecyclePayload, payload)
        self._require_child_identity(done)
        self._require_candidate_digest(done.candidate_sha256)
        self._stage = _CoordinatorTranscriptStage.COMPLETE

    def retain_candidate(
        self,
        encoded: bytes,
        expectations: PreparedCandidateExpectations,
    ) -> PreparedStepCandidate:
        """Retain and independently decode the exact announced candidate bytes."""

        if self._stage is not _CoordinatorTranscriptStage.CANDIDATE_RETENTION:
            raise CoordinatorLifecycleError(
                "candidate bytes can be retained only after PREPARED_RESULT"
            )
        if type(encoded) is not bytes:
            raise CoordinatorLifecycleError("candidate wire value must be exact bytes")
        expected_bytes = self._candidate_bytes
        expected_digest = self._candidate_sha256
        if expected_bytes is None or expected_digest is None:
            raise CoordinatorLifecycleError("prepared candidate metadata is unavailable")
        if len(encoded) != expected_bytes:
            raise CoordinatorLifecycleError("candidate byte length differs from PREPARED_RESULT")
        observed_digest = hashlib.sha256(encoded).hexdigest()
        if not hmac.compare_digest(observed_digest, expected_digest):
            raise CoordinatorLifecycleError("candidate digest differs from PREPARED_RESULT")

        from shardlift.coordinator_candidate import (
            CoordinatorCandidateError,
            decode_prepared_candidate,
        )
        from shardlift.coordinator_candidate import (
            PreparedCandidateExpectations as RuntimePreparedCandidateExpectations,
        )

        if type(expectations) is not RuntimePreparedCandidateExpectations:
            raise CoordinatorLifecycleError(
                "candidate expectations must be exact PreparedCandidateExpectations"
            )
        ready = self._trusted_ready
        try:
            prior_cursor = expectations.prior_cursor
            observed_authority = (
                expectations.coordinator_pid,
                expectations.run_id,
                expectations.session_id,
                expectations.membership_epoch,
                expectations.world_size,
                expectations.prior_global_step,
                prior_cursor.epoch,
                prior_cursor.batch,
                expectations.prior_logical_root,
                expectations.registry.model_schema_sha256,
            )
        except (AttributeError, TypeError, ValueError) as error:
            raise CoordinatorLifecycleError("candidate expectations are not usable") from error
        trusted_authority = (
            ready.coordinator_pid,
            ready.run_id,
            ready.session_id,
            ready.membership_epoch,
            ready.world_size,
            ready.prior_global_step,
            ready.prior_cursor_epoch,
            ready.prior_cursor_batch,
            ready.prior_logical_state_sha256,
            ready.model_schema_sha256,
        )
        if observed_authority != trusted_authority:
            raise CoordinatorLifecycleError(
                "candidate expectations do not match trusted READY authority"
            )
        try:
            candidate = decode_prepared_candidate(encoded, expectations)
        except (AttributeError, TypeError, ValueError) as error:
            if isinstance(error, CoordinatorCandidateError):
                raise CoordinatorLifecycleError(
                    "retained candidate failed independent validation"
                ) from error
            raise CoordinatorLifecycleError("candidate expectations are not usable") from error

        self._retained_candidate_wire = encoded
        self._candidate_validated = True
        self._stage = _CoordinatorTranscriptStage.COMMIT_GO
        return candidate

    def retain_channel_evidence(self, encoded: bytes) -> None:
        """Retain exact evidence bytes; semantic decoding belongs to its own codec."""

        if self._stage is not _CoordinatorTranscriptStage.CHANNEL_EVIDENCE_RETENTION:
            raise CoordinatorLifecycleError(
                "channel evidence can be retained only after CHANNEL_EVIDENCE"
            )
        if type(encoded) is not bytes:
            raise CoordinatorLifecycleError("channel evidence must be exact bytes")
        expected_bytes = self._channel_evidence_bytes
        expected_digest = self._channel_evidence_sha256
        if expected_bytes is None or expected_digest is None:
            raise CoordinatorLifecycleError("channel evidence metadata is unavailable")
        if len(encoded) != expected_bytes:
            raise CoordinatorLifecycleError(
                "channel evidence byte length differs from its lifecycle claim"
            )
        observed_digest = hashlib.sha256(encoded).hexdigest()
        if not hmac.compare_digest(observed_digest, expected_digest):
            raise CoordinatorLifecycleError(
                "channel evidence digest differs from its lifecycle claim"
            )
        self._retained_channel_evidence = encoded
        self._stage = _CoordinatorTranscriptStage.OPTIONAL_DONE

    def finish(self) -> None:
        """Finish after retained evidence when the optional DONE frame is absent."""

        if self._stage is _CoordinatorTranscriptStage.OPTIONAL_DONE:
            self._stage = _CoordinatorTranscriptStage.COMPLETE
            return
        if self._stage is _CoordinatorTranscriptStage.COMPLETE:
            return
        expected = self.expected_kind
        if expected is not None:
            raise CoordinatorLifecycleError(
                f"lifecycle transcript is incomplete; next required kind is {expected.name}"
            )
        if self._stage is _CoordinatorTranscriptStage.CANDIDATE_RETENTION:
            raise CoordinatorLifecycleError(
                "lifecycle transcript is incomplete; candidate bytes are not retained"
            )
        raise CoordinatorLifecycleError(
            "lifecycle transcript is incomplete; channel evidence bytes are not retained"
        )


__all__ = [
    "COORDINATOR_CONFIG_SCHEMA",
    "COORDINATOR_LIFECYCLE_HEADER_BYTES",
    "COORDINATOR_LIFECYCLE_MAGIC",
    "COORDINATOR_LIFECYCLE_VERSION",
    "MAX_COORDINATOR_CANDIDATE_BYTES",
    "MAX_COORDINATOR_CONFIG_BYTES",
    "MAX_COORDINATOR_LIFECYCLE_FRAME_BYTES",
    "MAX_COORDINATOR_LIFECYCLE_JSON_BYTES",
    "MAX_COORDINATOR_PATH_BYTES",
    "ChannelEvidenceLifecyclePayload",
    "CommitGoLifecyclePayload",
    "CommittedLifecyclePayload",
    "CoordinatorConfigError",
    "CoordinatorLifecycleChecksumError",
    "CoordinatorLifecycleDirection",
    "CoordinatorLifecycleError",
    "CoordinatorLifecycleFrame",
    "CoordinatorLifecycleKind",
    "CoordinatorLifecycleLimitError",
    "CoordinatorLifecyclePayload",
    "CoordinatorLifecycleSequence",
    "CoordinatorLifecycleTranscript",
    "CoordinatorProcessConfig",
    "CoordinatorRecoverySource",
    "CoordinatorWireError",
    "DoneLifecyclePayload",
    "PreparedResultLifecyclePayload",
    "ReadyLifecyclePayload",
    "RosterLifecyclePayload",
    "WorkerRosterEntry",
    "WorkersAcceptedLifecyclePayload",
    "coordinator_argv",
    "coordinator_roster_sha256",
    "decode_coordinator_config",
    "decode_coordinator_lifecycle_frame",
    "encode_coordinator_config",
    "encode_coordinator_lifecycle_frame",
    "lifecycle_kind_direction",
    "lifecycle_kind_sequence",
]
