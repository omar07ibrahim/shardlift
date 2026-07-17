from __future__ import annotations

import socket
from dataclasses import FrozenInstanceError
from typing import Any, cast

import pytest

import shardlift.worker_session as worker_session_module
from shardlift.canonical import JSONValue, decode_canonical_json, encode_canonical_json
from shardlift.fashion_mnist import IMAGE_COLUMNS, IMAGE_ROWS, FashionMNISTSplit
from shardlift.protocol import SessionFence
from shardlift.step_faults import StepFaultControl, StepFaultRole
from shardlift.worker_loop import WorkerLoopResult
from shardlift.worker_session import (
    MAX_WORKER_SESSION_CONFIG_BYTES,
    WORKER_SESSION_SCHEMA,
    WorkerSessionConfig,
    WorkerSessionConfigError,
    run_connected_worker,
)
from shardlift.workload import FashionMNISTWorkload

RUN_ID = "a" * 64
SESSION_ID = "b" * 32
MODEL_SEED = 37


def _config(**changes: object) -> WorkerSessionConfig:
    values: dict[str, object] = {
        "socket_path": "/tmp/shardlift-worker/session.sock",
        "coordinator_pid": 1234,
        "coordinator_uid": 1000,
        "coordinator_gid": 1001,
        "run_id": RUN_ID,
        "session_id": SESSION_ID,
        "membership_epoch": 9,
        "rank": 1,
        "world_size": 3,
        "model_seed": MODEL_SEED,
        "max_steps": 7,
        "timeout_seconds": 2.5,
        "restore_required": False,
    }
    values.update(changes)
    return WorkerSessionConfig(**cast(Any, values))


def _document(config: WorkerSessionConfig) -> dict[str, JSONValue]:
    value = decode_canonical_json(config.encode())
    assert isinstance(value, dict)
    return value


@pytest.fixture(scope="module")
def workload() -> FashionMNISTWorkload:
    count = 96
    split = FashionMNISTSplit(
        name="train",
        count=count,
        rows=IMAGE_ROWS,
        columns=IMAGE_COLUMNS,
        pixels=bytes(count * IMAGE_ROWS * IMAGE_COLUMNS),
        labels=bytes(sample_id % 10 for sample_id in range(count)),
    )
    return FashionMNISTWorkload(
        split,
        tuple(range(count)),
        run_seed=53,
        model_seed=MODEL_SEED,
    )


@pytest.mark.parametrize("restore_required", [False, True])
def test_config_has_deterministic_bounded_canonical_round_trip(
    restore_required: bool,
) -> None:
    config = _config(timeout_seconds=1, restore_required=restore_required)

    first = config.encode()
    second = config.encode()

    assert first == second
    assert len(first) < MAX_WORKER_SESSION_CONFIG_BYTES
    assert WorkerSessionConfig.decode(first) == config
    assert config.timeout_seconds == 1.0
    assert _document(config)["schema"] == WORKER_SESSION_SCHEMA
    assert _document(config)["restore_required"] is restore_required
    with pytest.raises(FrozenInstanceError):
        config.rank = 0  # type: ignore[misc]


@pytest.mark.parametrize(
    ("field", "invalid"),
    [
        ("socket_path", 7),
        ("socket_path", "relative/session.sock"),
        ("socket_path", "/tmp/shardlift/../session.sock"),
        ("socket_path", "/tmp//session.sock"),
        ("socket_path", "/tmp/session\0.sock"),
        ("socket_path", "/" + "x" * 108),
        ("coordinator_pid", False),
        ("coordinator_pid", 0),
        ("coordinator_pid", 1 << 31),
        ("coordinator_uid", -1),
        ("coordinator_uid", True),
        ("coordinator_gid", -1),
        ("coordinator_gid", 1 << 31),
        ("run_id", "A" * 64),
        ("run_id", "a" * 63),
        ("session_id", "g" * 32),
        ("session_id", "b" * 31),
        ("membership_epoch", -1),
        ("membership_epoch", 1 << 64),
        ("world_size", 0),
        ("world_size", 13),
        ("rank", -1),
        ("rank", 3),
        ("model_seed", -1),
        ("model_seed", 1 << 63),
        ("max_steps", -1),
        ("max_steps", 1 << 64),
        ("restore_required", 0),
        ("restore_required", 1),
        ("restore_required", None),
        ("timeout_seconds", False),
        ("timeout_seconds", "2"),
        ("timeout_seconds", 0.0),
        ("timeout_seconds", float("inf")),
        ("timeout_seconds", 10**1000),
    ],
)
def test_config_rejects_invalid_fields(field: str, invalid: object) -> None:
    with pytest.raises(WorkerSessionConfigError):
        _config(**{field: invalid})


@pytest.mark.parametrize(
    "encoded",
    [
        b"[]",
        b"{}\n",
        b'{"schema":"shardlift.worker-session.v1","schema":"duplicate"}',
        b"not-json",
        b"x" * (MAX_WORKER_SESSION_CONFIG_BYTES + 1),
    ],
)
def test_decode_rejects_noncanonical_or_wrong_shaped_bytes(encoded: bytes) -> None:
    with pytest.raises(WorkerSessionConfigError):
        WorkerSessionConfig.decode(encoded)


def test_decode_rejects_non_bytes_and_empty_input() -> None:
    with pytest.raises(WorkerSessionConfigError):
        WorkerSessionConfig.decode(bytearray())  # type: ignore[arg-type]
    with pytest.raises(WorkerSessionConfigError):
        WorkerSessionConfig.decode(b"")


@pytest.mark.parametrize(
    ("field", "replacement"),
    [
        ("schema", "shardlift.worker-session.v1"),
        ("schema", 1),
        ("timeout_seconds_binary64", "0x1p+0"),
        ("timeout_seconds_binary64", "inf"),
        ("timeout_seconds_binary64", "0x1p+999999999999999999"),
        ("coordinator_pid", True),
        ("world_size", "3"),
        ("restore_required", 1),
    ],
)
def test_decode_rejects_wrong_schema_types_and_timeout_spellings(
    field: str,
    replacement: JSONValue,
) -> None:
    document = _document(_config())
    document[field] = replacement
    encoded = encode_canonical_json(document)

    with pytest.raises(WorkerSessionConfigError):
        WorkerSessionConfig.decode(encoded)


def test_decode_rejects_missing_and_unknown_fields() -> None:
    missing = _document(_config())
    del missing["restore_required"]
    unknown = _document(_config())
    unknown["checkpoint_state"] = "f" * 64

    with pytest.raises(WorkerSessionConfigError):
        WorkerSessionConfig.decode(encode_canonical_json(missing))
    with pytest.raises(WorkerSessionConfigError):
        WorkerSessionConfig.decode(encode_canonical_json(unknown))


def test_decode_rejects_complete_legacy_v1_document() -> None:
    legacy = _document(_config())
    del legacy["restore_required"]
    legacy["schema"] = "shardlift.worker-session.v1"

    with pytest.raises(WorkerSessionConfigError):
        WorkerSessionConfig.decode(encode_canonical_json(legacy))


def test_restore_negotiation_adds_no_checkpoint_payload_to_bounded_config() -> None:
    expected_keys = {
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
    cold = _config(restore_required=False)
    restore = _config(restore_required=True)

    assert set(_document(cold)) == expected_keys
    assert set(_document(restore)) == expected_keys
    assert len(cold.encode()) < MAX_WORKER_SESSION_CONFIG_BYTES
    assert len(restore.encode()) < MAX_WORKER_SESSION_CONFIG_BYTES
    assert len(restore.encode()) <= len(cold.encode())


class _FakeTransport:
    def __init__(self, events: list[str], *, close_raises: bool = False) -> None:
        self.events = events
        self.close_raises = close_raises
        self.close_count = 0

    def close(self) -> None:
        self.events.append("transport-close")
        self.close_count += 1
        if self.close_raises:
            raise RuntimeError("close failed")


class _FakeChannel:
    def __init__(self, events: list[str], transport: _FakeTransport) -> None:
        self.events = events
        self.transport = transport
        self.close_count = 0
        self.close_raises = False

    def close(self) -> None:
        self.events.append("channel-close")
        self.close_count += 1
        if self.close_raises:
            raise RuntimeError("close failed")


@pytest.mark.parametrize("restore_required", [False, True])
def test_run_connected_worker_builds_determinism_before_runtime_and_connects_exactly(
    monkeypatch: pytest.MonkeyPatch,
    workload: FashionMNISTWorkload,
    restore_required: bool,
) -> None:
    config = _config(restore_required=restore_required)
    events: list[str] = []
    observed: dict[str, object] = {}
    transport = _FakeTransport(events)
    channel = _FakeChannel(events, transport)
    ledger = object()
    runtime = object()
    expectations = object()
    result = cast(WorkerLoopResult, object())

    def deterministic(seed: int) -> None:
        events.append("deterministic")
        observed["deterministic_seed"] = seed

    def data_ledger(
        sample_ids: object,
        *,
        run_seed: int,
        dataset_sha256: str,
        config_sha256: str,
    ) -> object:
        events.append("ledger")
        observed["ledger_args"] = (
            sample_ids,
            run_seed,
            dataset_sha256,
            config_sha256,
        )
        return ledger

    def worker_runtime(**kwargs: object) -> object:
        events.append("runtime")
        observed["runtime_kwargs"] = kwargs
        return runtime

    def checkpoint_expectations(**kwargs: object) -> object:
        events.append("expectations")
        observed["expectations_kwargs"] = kwargs
        return expectations

    class TransportFactory:
        @classmethod
        def connect(cls, path: str, **kwargs: object) -> _FakeTransport:
            del cls
            events.append("connect")
            observed["connect_path"] = path
            observed["connect_kwargs"] = kwargs
            return transport

    def peer_channel(target: object, **kwargs: object) -> _FakeChannel:
        events.append("channel")
        assert target is transport
        observed["channel_kwargs"] = kwargs
        return channel

    def worker_loop(
        target_channel: object,
        target_runtime: object,
        provider: object,
        **kwargs: object,
    ) -> WorkerLoopResult:
        events.append("loop")
        assert target_channel is channel
        assert target_runtime is runtime
        assert provider is workload
        observed["loop_kwargs"] = kwargs
        return result

    monkeypatch.setattr(worker_session_module, "configure_deterministic_torch", deterministic)
    monkeypatch.setattr(worker_session_module, "DataLedger", data_ledger)
    monkeypatch.setattr(worker_session_module, "WorkerRuntime", worker_runtime)
    monkeypatch.setattr(
        worker_session_module,
        "CheckpointExpectations",
        checkpoint_expectations,
    )
    monkeypatch.setattr(worker_session_module, "UnixFrameTransport", TransportFactory)
    monkeypatch.setattr(worker_session_module, "PeerChannel", peer_channel)
    monkeypatch.setattr(worker_session_module, "run_worker_loop", worker_loop)

    assert run_connected_worker(config, workload) is result
    expected_events = [
        "deterministic",
        "ledger",
        "runtime",
    ]
    if restore_required:
        expected_events.append("expectations")
    expected_events.extend(["connect", "channel", "loop", "channel-close"])
    assert events == expected_events
    assert observed["deterministic_seed"] == MODEL_SEED
    assert observed["ledger_args"] == (
        workload.sample_ids,
        workload.run_seed,
        workload.dataset_sha256,
        workload.config_sha256,
    )
    assert observed["runtime_kwargs"] == {
        "rank": config.rank,
        "world_size": config.world_size,
        "run_id": config.run_id,
        "ledger": ledger,
        "model_seed": config.model_seed,
        "hyperparameters": workload.adamw,
    }
    if restore_required:
        assert observed["expectations_kwargs"] == {
            "run_id": config.run_id,
            "config_sha256": workload.config_sha256,
            "dataset_sha256": workload.dataset_sha256,
            "ledger": ledger,
            "model_spec": workload.model_spec,
            "optimizer": workload.adamw,
        }
    else:
        assert "expectations_kwargs" not in observed
    fence = SessionFence(
        run_id=config.run_id,
        session_id=config.session_id,
        membership_epoch=config.membership_epoch,
        world_size=config.world_size,
    )
    assert observed["connect_path"] == config.socket_path
    assert observed["connect_kwargs"] == {
        "expected_peer_pid": config.coordinator_pid,
        "expected_peer_uid": config.coordinator_uid,
        "expected_peer_gid": config.coordinator_gid,
        "fence": fence,
        "timeout_seconds": config.timeout_seconds,
    }
    assert observed["channel_kwargs"] == {
        "run_id": config.run_id,
        "session_id": config.session_id,
        "membership_epoch": config.membership_epoch,
        "world_size": config.world_size,
        "rank": config.rank,
    }
    assert observed["loop_kwargs"] == {
        "max_steps": config.max_steps,
        "timeout_seconds": config.timeout_seconds,
        "restore_required": restore_required,
        "recovery_expectations": expectations if restore_required else None,
    }


def test_run_connected_worker_binds_fault_emitter_to_authenticated_session_identity(
    monkeypatch: pytest.MonkeyPatch,
    workload: FashionMNISTWorkload,
) -> None:
    config = _config()
    events: list[str] = []
    observed: dict[str, object] = {}
    transport = _FakeTransport(events)
    channel = _FakeChannel(events, transport)
    runtime = object()
    sentinel_emitter = object()
    result = cast(WorkerLoopResult, object())

    monkeypatch.setattr(worker_session_module, "configure_deterministic_torch", lambda seed: None)
    monkeypatch.setattr(worker_session_module, "DataLedger", lambda *args, **kwargs: object())
    monkeypatch.setattr(worker_session_module, "WorkerRuntime", lambda **kwargs: runtime)

    class TransportFactory:
        @classmethod
        def connect(cls, path: str, **kwargs: object) -> _FakeTransport:
            del cls, path, kwargs
            return transport

    def emitter_factory(**kwargs: object) -> object:
        observed["emitter_kwargs"] = kwargs
        return sentinel_emitter

    def worker_loop(
        target_channel: object,
        target_runtime: object,
        provider: object,
        **kwargs: object,
    ) -> WorkerLoopResult:
        assert target_channel is channel
        assert target_runtime is runtime
        assert provider is workload
        observed["loop_kwargs"] = kwargs
        return result

    monkeypatch.setattr(worker_session_module, "UnixFrameTransport", TransportFactory)
    monkeypatch.setattr(worker_session_module, "PeerChannel", lambda *args, **kwargs: channel)
    monkeypatch.setattr(worker_session_module, "StepFaultEmitter", emitter_factory)
    monkeypatch.setattr(worker_session_module, "run_worker_loop", worker_loop)

    peer_socket, child_socket = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
    control = StepFaultControl.adopt(child_socket.detach(), timeout_seconds=1.0)
    try:
        assert run_connected_worker(config, workload, step_fault_control=control) is result
        assert observed["emitter_kwargs"] == {
            "run_id": config.run_id,
            "session_id": config.session_id,
            "membership_epoch": config.membership_epoch,
            "world_size": config.world_size,
            "role": StepFaultRole.WORKER,
            "rank": config.rank,
            "callback": control,
        }
        assert observed["loop_kwargs"] == {
            "step_fault_emitter": sentinel_emitter,
            "max_steps": config.max_steps,
            "timeout_seconds": config.timeout_seconds,
            "restore_required": False,
            "recovery_expectations": None,
        }
    finally:
        control.close()
        peer_socket.close()


def _patch_until_connect(
    monkeypatch: pytest.MonkeyPatch,
    transport: _FakeTransport,
) -> None:
    monkeypatch.setattr(worker_session_module, "configure_deterministic_torch", lambda seed: None)
    monkeypatch.setattr(worker_session_module, "DataLedger", lambda *args, **kwargs: object())
    monkeypatch.setattr(worker_session_module, "WorkerRuntime", lambda **kwargs: object())

    class TransportFactory:
        @classmethod
        def connect(cls, path: str, **kwargs: object) -> _FakeTransport:
            del cls, path, kwargs
            return transport

    monkeypatch.setattr(worker_session_module, "UnixFrameTransport", TransportFactory)


def test_run_connected_worker_closes_transport_if_channel_construction_fails(
    monkeypatch: pytest.MonkeyPatch,
    workload: FashionMNISTWorkload,
) -> None:
    events: list[str] = []
    transport = _FakeTransport(events)
    _patch_until_connect(monkeypatch, transport)

    def reject_channel(*args: object, **kwargs: object) -> object:
        del args, kwargs
        raise LookupError("channel rejected")

    monkeypatch.setattr(worker_session_module, "PeerChannel", reject_channel)

    with pytest.raises(LookupError, match="channel rejected"):
        run_connected_worker(_config(), workload)
    assert transport.close_count == 1


def test_run_connected_worker_preserves_loop_failure_when_channel_close_fails(
    monkeypatch: pytest.MonkeyPatch,
    workload: FashionMNISTWorkload,
) -> None:
    events: list[str] = []
    transport = _FakeTransport(events)
    channel = _FakeChannel(events, transport)
    channel.close_raises = True
    _patch_until_connect(monkeypatch, transport)
    monkeypatch.setattr(worker_session_module, "PeerChannel", lambda *args, **kwargs: channel)

    class LoopFailure(RuntimeError):
        pass

    def fail_loop(*args: object, **kwargs: object) -> WorkerLoopResult:
        del args, kwargs
        raise LoopFailure("semantic failure")

    monkeypatch.setattr(worker_session_module, "run_worker_loop", fail_loop)

    with pytest.raises(LoopFailure, match="semantic failure"):
        run_connected_worker(_config(), workload)
    assert channel.close_count == 1


def test_run_connected_worker_rejects_types_and_model_seed_mismatch_before_setup(
    monkeypatch: pytest.MonkeyPatch,
    workload: FashionMNISTWorkload,
) -> None:
    calls: list[int] = []
    monkeypatch.setattr(
        worker_session_module,
        "configure_deterministic_torch",
        lambda seed: calls.append(seed),
    )
    with pytest.raises(TypeError, match="config"):
        run_connected_worker(cast(Any, object()), workload)
    with pytest.raises(TypeError, match="workload"):
        run_connected_worker(_config(), cast(Any, object()))
    with pytest.raises(TypeError, match="step_fault_control"):
        run_connected_worker(
            _config(),
            workload,
            step_fault_control=cast(Any, object()),
        )
    with pytest.raises(WorkerSessionConfigError, match="model_seed"):
        run_connected_worker(_config(model_seed=MODEL_SEED + 1), workload)
    assert calls == []
