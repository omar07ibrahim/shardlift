"""Strict child-side configuration and connection boundary for one worker."""

from __future__ import annotations

import math
from dataclasses import dataclass

from shardlift.canonical import (
    CanonicalJSONError,
    JSONValue,
    decode_canonical_json,
    encode_canonical_json,
)
from shardlift.channel import PeerChannel
from shardlift.checkpoint_authority import CheckpointExpectations
from shardlift.ledger import LOGICAL_SLOT_COUNT, DataLedger
from shardlift.protocol import SessionFence
from shardlift.step_faults import StepFaultControl, StepFaultEmitter, StepFaultRole
from shardlift.tensor_runtime import configure_deterministic_torch
from shardlift.transport import SocketPathError, UnixFrameTransport, validate_socket_path
from shardlift.worker_loop import WorkerLoopResult, run_worker_loop
from shardlift.worker_runtime import WorkerRuntime
from shardlift.workload import MAX_MODEL_SEED, FashionMNISTWorkload

WORKER_SESSION_SCHEMA = "shardlift.worker-session.v2"
MAX_WORKER_SESSION_CONFIG_BYTES = 4096
_MAX_SIGNED_CREDENTIAL = (1 << 31) - 1
_MAX_U64 = (1 << 64) - 1
_CONFIG_KEYS = {
    "coordinator_gid",
    "coordinator_pid",
    "coordinator_uid",
    "max_steps",
    "membership_epoch",
    "model_seed",
    "rank",
    "restore_required",
    "run_id",
    "schema",
    "session_id",
    "socket_path",
    "timeout_seconds_binary64",
    "world_size",
}


class WorkerSessionConfigError(ValueError):
    """A child process session configuration is invalid or non-canonical."""


def _plain_integer(name: str, value: object, *, minimum: int, maximum: int) -> int:
    if type(value) is not int or not minimum <= value <= maximum:
        raise WorkerSessionConfigError(f"{name} must be an integer in [{minimum}, {maximum}]")
    return value


def _lower_hex(name: str, value: object, *, length: int) -> str:
    if (
        type(value) is not str
        or len(value) != length
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise WorkerSessionConfigError(
            f"{name} must be exactly {length} lowercase hexadecimal characters"
        )
    return value


def _exact_string(document: dict[str, JSONValue], name: str) -> str:
    value = document[name]
    if type(value) is not str:
        raise WorkerSessionConfigError(f"{name} must be a string")
    return value


def _exact_integer(document: dict[str, JSONValue], name: str) -> int:
    value = document[name]
    if type(value) is not int:
        raise WorkerSessionConfigError(f"{name} must be an integer")
    return value


def _exact_boolean(document: dict[str, JSONValue], name: str) -> bool:
    value = document[name]
    if type(value) is not bool:
        raise WorkerSessionConfigError(f"{name} must be a boolean")
    return value


@dataclass(frozen=True, slots=True)
class WorkerSessionConfig:
    """Closed, bounded identity passed from a coordinator to one spawned rank."""

    socket_path: str
    coordinator_pid: int
    coordinator_uid: int
    coordinator_gid: int
    run_id: str
    session_id: str
    membership_epoch: int
    rank: int
    world_size: int
    model_seed: int
    max_steps: int
    timeout_seconds: float
    restore_required: bool = False

    def __post_init__(self) -> None:
        if type(self.socket_path) is not str:
            raise WorkerSessionConfigError("socket_path must be an exact string")
        try:
            self.socket_path.encode("utf-8", errors="strict")
            validated_path = validate_socket_path(self.socket_path)
        except (SocketPathError, UnicodeEncodeError) as error:
            raise WorkerSessionConfigError(
                "socket_path must be a safe absolute Unix path"
            ) from error
        if str(validated_path) != self.socket_path:
            raise WorkerSessionConfigError("socket_path must use its exact normalized spelling")

        _plain_integer(
            "coordinator_pid",
            self.coordinator_pid,
            minimum=1,
            maximum=_MAX_SIGNED_CREDENTIAL,
        )
        _plain_integer(
            "coordinator_uid",
            self.coordinator_uid,
            minimum=0,
            maximum=_MAX_SIGNED_CREDENTIAL,
        )
        _plain_integer(
            "coordinator_gid",
            self.coordinator_gid,
            minimum=0,
            maximum=_MAX_SIGNED_CREDENTIAL,
        )
        _lower_hex("run_id", self.run_id, length=64)
        _lower_hex("session_id", self.session_id, length=32)
        _plain_integer(
            "membership_epoch",
            self.membership_epoch,
            minimum=0,
            maximum=_MAX_U64,
        )
        validated_world_size = _plain_integer(
            "world_size",
            self.world_size,
            minimum=1,
            maximum=LOGICAL_SLOT_COUNT,
        )
        _plain_integer(
            "rank",
            self.rank,
            minimum=0,
            maximum=validated_world_size - 1,
        )
        _plain_integer(
            "model_seed",
            self.model_seed,
            minimum=0,
            maximum=MAX_MODEL_SEED,
        )
        _plain_integer("max_steps", self.max_steps, minimum=0, maximum=_MAX_U64)
        if type(self.restore_required) is not bool:
            raise WorkerSessionConfigError("restore_required must be an exact boolean")

        timeout = self.timeout_seconds
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)):
            raise WorkerSessionConfigError("timeout_seconds must be finite and positive")
        try:
            converted_timeout = float(timeout)
        except (OverflowError, ValueError) as error:
            raise WorkerSessionConfigError("timeout_seconds must be finite and positive") from error
        if not math.isfinite(converted_timeout) or converted_timeout <= 0.0:
            raise WorkerSessionConfigError("timeout_seconds must be finite and positive")
        object.__setattr__(self, "timeout_seconds", converted_timeout)

    def encode(self) -> bytes:
        """Return the byte-exact bounded canonical representation of this config."""
        document: dict[str, JSONValue] = {
            "coordinator_gid": self.coordinator_gid,
            "coordinator_pid": self.coordinator_pid,
            "coordinator_uid": self.coordinator_uid,
            "max_steps": self.max_steps,
            "membership_epoch": self.membership_epoch,
            "model_seed": self.model_seed,
            "rank": self.rank,
            "restore_required": self.restore_required,
            "run_id": self.run_id,
            "schema": WORKER_SESSION_SCHEMA,
            "session_id": self.session_id,
            "socket_path": self.socket_path,
            "timeout_seconds_binary64": self.timeout_seconds.hex(),
            "world_size": self.world_size,
        }
        return encode_canonical_json(
            document,
            max_bytes=MAX_WORKER_SESSION_CONFIG_BYTES,
            max_depth=2,
            max_items=len(_CONFIG_KEYS),
        )

    @classmethod
    def decode(cls, encoded: bytes) -> WorkerSessionConfig:
        """Decode only the exact closed canonical schema accepted by :meth:`encode`."""
        if not isinstance(encoded, bytes):
            raise WorkerSessionConfigError("worker session config must be exact bytes")
        if not encoded:
            raise WorkerSessionConfigError("worker session config must not be empty")
        try:
            value = decode_canonical_json(
                encoded,
                max_bytes=MAX_WORKER_SESSION_CONFIG_BYTES,
                max_depth=2,
                max_items=len(_CONFIG_KEYS),
            )
            if type(value) is not dict:
                raise WorkerSessionConfigError("worker session config must be an object")
            document = value
            if set(document) != _CONFIG_KEYS:
                raise WorkerSessionConfigError("worker session config schema is not closed")
            if _exact_string(document, "schema") != WORKER_SESSION_SCHEMA:
                raise WorkerSessionConfigError("worker session config schema is unsupported")

            timeout_hex = _exact_string(document, "timeout_seconds_binary64")
            timeout = float.fromhex(timeout_hex)
            if timeout.hex() != timeout_hex:
                raise WorkerSessionConfigError(
                    "timeout_seconds_binary64 must use canonical binary64 spelling"
                )
            config = cls(
                socket_path=_exact_string(document, "socket_path"),
                coordinator_pid=_exact_integer(document, "coordinator_pid"),
                coordinator_uid=_exact_integer(document, "coordinator_uid"),
                coordinator_gid=_exact_integer(document, "coordinator_gid"),
                run_id=_exact_string(document, "run_id"),
                session_id=_exact_string(document, "session_id"),
                membership_epoch=_exact_integer(document, "membership_epoch"),
                rank=_exact_integer(document, "rank"),
                world_size=_exact_integer(document, "world_size"),
                model_seed=_exact_integer(document, "model_seed"),
                max_steps=_exact_integer(document, "max_steps"),
                timeout_seconds=timeout,
                restore_required=_exact_boolean(document, "restore_required"),
            )
        except (CanonicalJSONError, KeyError, OverflowError, TypeError, ValueError) as error:
            if isinstance(error, WorkerSessionConfigError):
                raise
            raise WorkerSessionConfigError("worker session config is invalid") from error

        if config.encode() != encoded:
            raise WorkerSessionConfigError("worker session config did not round-trip exactly")
        return config


def run_connected_worker(
    config: WorkerSessionConfig,
    workload: FashionMNISTWorkload,
    *,
    step_fault_control: StepFaultControl | None = None,
) -> WorkerLoopResult:
    """Build deterministic rank state, credential-fence the peer, and run the loop."""
    if not isinstance(config, WorkerSessionConfig):
        raise TypeError("config must be WorkerSessionConfig")
    if not isinstance(workload, FashionMNISTWorkload):
        raise TypeError("workload must be FashionMNISTWorkload")
    if step_fault_control is not None and type(step_fault_control) is not StepFaultControl:
        raise TypeError("step_fault_control must be an exact StepFaultControl or None")
    if workload.model_seed != config.model_seed:
        raise WorkerSessionConfigError("workload model_seed differs from the worker session")

    # This must remain before WorkerRuntime: its constructor creates FashionMLP.
    configure_deterministic_torch(config.model_seed)
    ledger = DataLedger(
        workload.sample_ids,
        run_seed=workload.run_seed,
        dataset_sha256=workload.dataset_sha256,
        config_sha256=workload.config_sha256,
    )
    runtime = WorkerRuntime(
        rank=config.rank,
        world_size=config.world_size,
        run_id=config.run_id,
        ledger=ledger,
        model_seed=config.model_seed,
        hyperparameters=workload.adamw,
    )
    recovery_expectations = (
        CheckpointExpectations(
            run_id=config.run_id,
            config_sha256=workload.config_sha256,
            dataset_sha256=workload.dataset_sha256,
            ledger=ledger,
            model_spec=workload.model_spec,
            optimizer=workload.adamw,
        )
        if config.restore_required
        else None
    )
    fence = SessionFence(
        run_id=config.run_id,
        session_id=config.session_id,
        membership_epoch=config.membership_epoch,
        world_size=config.world_size,
    )

    transport: UnixFrameTransport | None = None
    channel: PeerChannel | None = None
    try:
        transport = UnixFrameTransport.connect(
            config.socket_path,
            expected_peer_pid=config.coordinator_pid,
            expected_peer_uid=config.coordinator_uid,
            expected_peer_gid=config.coordinator_gid,
            fence=fence,
            timeout_seconds=config.timeout_seconds,
        )
        channel = PeerChannel(
            transport,
            run_id=config.run_id,
            session_id=config.session_id,
            membership_epoch=config.membership_epoch,
            world_size=config.world_size,
            rank=config.rank,
        )
        if step_fault_control is None:
            return run_worker_loop(
                channel,
                runtime,
                workload,
                max_steps=config.max_steps,
                timeout_seconds=config.timeout_seconds,
                restore_required=config.restore_required,
                recovery_expectations=recovery_expectations,
            )
        fault_emitter = StepFaultEmitter(
            run_id=config.run_id,
            session_id=config.session_id,
            membership_epoch=config.membership_epoch,
            world_size=config.world_size,
            role=StepFaultRole.WORKER,
            rank=config.rank,
            callback=step_fault_control,
        )
        return run_worker_loop(
            channel,
            runtime,
            workload,
            step_fault_emitter=fault_emitter,
            max_steps=config.max_steps,
            timeout_seconds=config.timeout_seconds,
            restore_required=config.restore_required,
            recovery_expectations=recovery_expectations,
        )
    finally:
        try:
            if channel is not None:
                channel.close()
            elif transport is not None:
                transport.close()
        except Exception:
            # Closing must never replace the semantic failure that caused cleanup.
            pass


__all__ = [
    "MAX_WORKER_SESSION_CONFIG_BYTES",
    "WORKER_SESSION_SCHEMA",
    "WorkerSessionConfig",
    "WorkerSessionConfigError",
    "run_connected_worker",
]
