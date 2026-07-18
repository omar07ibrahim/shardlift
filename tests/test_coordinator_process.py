from __future__ import annotations

import ast
import hashlib
import hmac
import os
import subprocess
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest

import shardlift.coordinator_process as process_module
from shardlift.coordinator_candidate import (
    PreparedCandidateExpectations,
    decode_prepared_candidate,
)
from shardlift.coordinator_evidence import (
    MAX_CHANNEL_EVIDENCE_BYTES,
    ChannelEvidenceContext,
    ChannelEvidenceExpectations,
    decode_channel_evidence,
    expected_accepted_worker_evidence_sha256,
)
from shardlift.coordinator_io import CoordinatorPipeReader, CoordinatorPipeWriter
from shardlift.coordinator_wire import (
    MAX_COORDINATOR_CANDIDATE_BYTES,
    ChannelEvidenceLifecyclePayload,
    CommitGoLifecyclePayload,
    CommittedLifecyclePayload,
    CoordinatorLifecycleFrame,
    CoordinatorLifecycleKind,
    CoordinatorProcessConfig,
    CoordinatorRecoverySource,
    ReadyLifecyclePayload,
    RosterLifecyclePayload,
    WorkerRosterEntry,
    WorkersAcceptedLifecyclePayload,
    coordinator_argv,
    coordinator_roster_sha256,
    encode_coordinator_config,
    lifecycle_kind_sequence,
)
from shardlift.distributed_step import ChannelByteDelta, PreparedStepCandidate
from shardlift.fashion_mnist import (
    FashionMNISTDataset,
    FashionMNISTSplit,
    load_fashion_mnist,
)
from shardlift.ledger import DataLedger, LedgerCursor
from shardlift.local_cluster import (
    CoordinatorWorkerEvidence,
    LocalCoordinatorAdvertisement,
    LocalStepCoordinatorEvidence,
    ParentStateSnapshot,
)
from shardlift.messages import (
    ControlKind,
    ControlMessage,
    encode_control_message,
    step_cursor_sha256,
)
from shardlift.model_spec import ModelSpec
from shardlift.protocol import Envelope, SessionFence
from shardlift.state_roots import ChunkPayload, StateRootRegistry
from shardlift.tensor_runtime import (
    FashionMLP,
    TensorRegistry,
    configure_deterministic_torch,
    logical_run_state_root,
    model_state_root_from_chunks,
    optimizer_state_root,
)
from shardlift.transport import MAX_UNIX_PATH_BYTES
from shardlift.worker_session import WorkerSessionConfig
from shardlift.workload import FashionMNISTWorkload

RUN_ID = "a" * 64
SESSION_ID = "b" * 32
DATASET_SHA256 = "c" * 64
CONFIG_SHA256 = "d" * 64
WORKLOAD_SHA256 = "e" * 64
PRIOR_SHA256 = "f" * 64
CANDIDATE_SHA256 = "1" * 64
EVIDENCE_SHA256 = "2" * 64


def _recovery(**changes: object) -> CoordinatorRecoverySource:
    values: dict[str, object] = {
        "checkpoint_root": Path("/home/ubuntu/gitcode/shardlift/checkpoints"),
        "minimum_generation": 2,
        "required_ancestor_commit_sha256": "3" * 64,
        "expected_generation": 3,
        "expected_global_step": 1,
        "expected_commit_sha256": "4" * 64,
        "expected_manifest_sha256": "5" * 64,
        "expected_logical_state_sha256": "6" * 64,
    }
    values.update(changes)
    return CoordinatorRecoverySource(**cast(Any, values))


def _config(**changes: object) -> CoordinatorProcessConfig:
    values: dict[str, object] = {
        "runtime_directory": Path("/home/ubuntu/gitcode/sl-runtime"),
        "cache_directory": Path("/home/ubuntu/gitcode/shardlift/data/fashion-mnist"),
        "supervisor_pid": os.getppid(),
        "supervisor_uid": os.geteuid(),
        "supervisor_gid": os.getegid(),
        "run_id": RUN_ID,
        "session_id": SESSION_ID,
        "membership_epoch": 7,
        "world_size": 2,
        "subset_count": 96,
        "run_seed": 211,
        "model_seed": 307,
        "timeout_seconds": 2.0,
        "dataset_sha256": DATASET_SHA256,
        "config_sha256": CONFIG_SHA256,
        "workload_sha256": WORKLOAD_SHA256,
        "recovery": None,
    }
    values.update(changes)
    return CoordinatorProcessConfig(**cast(Any, values))


def _pinned_config(runtime_directory: Path) -> CoordinatorProcessConfig:
    cache_directory = (Path(__file__).parents[1] / "data" / "fashion-mnist").resolve()
    dataset = load_fashion_mnist(cache_directory)
    workload = FashionMNISTWorkload(
        dataset.train,
        tuple(range(96)),
        run_seed=211,
        model_seed=307,
        source_commit=dataset.source_commit,
    )
    return _config(
        runtime_directory=runtime_directory,
        cache_directory=cache_directory,
        dataset_sha256=workload.dataset_sha256,
        config_sha256=workload.config_sha256,
        workload_sha256=workload.workload_sha256,
    )


def _minimal_dataset(*, train_count: int = 96) -> FashionMNISTDataset:
    train = FashionMNISTSplit(
        name="train",
        count=train_count,
        rows=28,
        columns=28,
        pixels=bytes(train_count * 28 * 28),
        labels=bytes(train_count),
    )
    test = FashionMNISTSplit(
        name="test",
        count=1,
        rows=28,
        columns=28,
        pixels=bytes(28 * 28),
        labels=b"\x00",
    )
    return FashionMNISTDataset(source_commit="a" * 40, train=train, test=test)


def _torch_free_registry() -> TensorRegistry:
    root_registry = StateRootRegistry(model_spec=ModelSpec())
    return TensorRegistry(
        model_spec=root_registry.model_spec,
        chunks=root_registry.chunks,
        chunk_elements=root_registry.chunk_elements,
    )


def _ready(config: CoordinatorProcessConfig) -> ReadyLifecyclePayload:
    return ReadyLifecyclePayload(
        coordinator_pid=os.getpid(),
        coordinator_uid=os.geteuid(),
        coordinator_gid=os.getegid(),
        run_id=config.run_id,
        session_id=config.session_id,
        membership_epoch=config.membership_epoch,
        world_size=config.world_size,
        socket_path=os.fspath(config.runtime_directory / f"{config.session_id}.sock"),
        socket_device=11,
        socket_inode=13,
        model_schema_sha256=ModelSpec().sha256,
        prior_global_step=0,
        prior_cursor_epoch=0,
        prior_cursor_batch=0,
        prior_logical_state_sha256=PRIOR_SHA256,
        restore_required=False,
    )


def _workers(config: CoordinatorProcessConfig) -> tuple[WorkerRosterEntry, ...]:
    first_pid = max(os.getpid(), config.supervisor_pid) + 100
    return tuple(
        WorkerRosterEntry(
            rank=rank,
            pid=first_pid + rank,
            uid=os.geteuid(),
            gid=os.getegid(),
        )
        for rank in range(config.world_size)
    )


def _roster(config: CoordinatorProcessConfig) -> RosterLifecyclePayload:
    workers = _workers(config)
    digest = coordinator_roster_sha256(
        run_id=config.run_id,
        session_id=config.session_id,
        membership_epoch=config.membership_epoch,
        world_size=config.world_size,
        workers=workers,
    )
    return RosterLifecyclePayload(
        run_id=config.run_id,
        session_id=config.session_id,
        membership_epoch=config.membership_epoch,
        world_size=config.world_size,
        roster_sha256=digest,
        workers=workers,
    )


def _local_evidence(
    context: ChannelEvidenceContext,
    *,
    cleanup_attempted: bool,
    channel_closed: bool,
) -> LocalStepCoordinatorEvidence:
    workers = tuple(
        CoordinatorWorkerEvidence(
            rank=worker.rank,
            peer_pid=worker.pid,
            peer_uid=worker.uid,
            peer_gid=worker.gid,
            sent_frame_bytes=101 + worker.rank,
            received_frame_bytes=211 + worker.rank,
            channel_closed=channel_closed,
            hello_envelope=Envelope(
                run_id=context.run_id,
                session_id=context.session_id,
                membership_epoch=context.membership_epoch,
                worker_id=f"worker-{worker.rank:03d}",
                rank=worker.rank,
                world_size=context.world_size,
                step=0,
            ),
            hello_control_sha256=hashlib.sha256(
                encode_control_message(
                    ControlMessage(
                        ControlKind.HELLO,
                        {
                            "model_schema_sha256": context.ready.model_schema_sha256,
                            "pid": worker.pid,
                            "uid": worker.uid,
                        },
                    )
                )
            ).hexdigest(),
        )
        for worker in context.workers
    )
    return LocalStepCoordinatorEvidence(
        cleanup_attempted=cleanup_attempted,
        listener_created=True,
        listener_closed=True,
        listener_path_cleanup_complete=True,
        inflight_transport_present=False,
        inflight_transport_closed=None,
        roster_authenticated=True,
        acceptance_complete=True,
        workers=workers,
        cleanup_errors=(),
        cleanup_errors_truncated=False,
    )


def _frame(
    kind: CoordinatorLifecycleKind,
    payload: object,
) -> CoordinatorLifecycleFrame:
    return CoordinatorLifecycleFrame(
        kind=kind,
        sequence=lifecycle_kind_sequence(kind),
        payload=cast(Any, payload),
    )


def _go(
    config: CoordinatorProcessConfig, digest: str = CANDIDATE_SHA256
) -> CoordinatorLifecycleFrame:
    return _frame(
        CoordinatorLifecycleKind.COMMIT_GO,
        CommitGoLifecyclePayload(
            run_id=config.run_id,
            session_id=config.session_id,
            membership_epoch=config.membership_epoch,
            world_size=config.world_size,
            candidate_sha256=digest,
        ),
    )


class _FakeReader:
    def __init__(self, frames: list[CoordinatorLifecycleFrame]) -> None:
        self.frames = frames

    def recv_lifecycle(self) -> CoordinatorLifecycleFrame:
        if not self.frames:
            raise EOFError("fake lifecycle exhausted")
        return self.frames.pop(0)


class _FakeWriter:
    def __init__(self) -> None:
        self.frames: list[CoordinatorLifecycleFrame] = []
        self.blobs: list[tuple[bytes, int]] = []

    def send_lifecycle(self, frame: CoordinatorLifecycleFrame) -> None:
        self.frames.append(frame)

    def send_blob(self, encoded: bytes, *, max_bytes: int) -> None:
        self.blobs.append((encoded, max_bytes))


class _FakeOwnedEndpoint:
    def __init__(self) -> None:
        self.entered = False
        self.closed = False

    def __enter__(self) -> _FakeOwnedEndpoint:
        self.entered = True
        return self

    def __exit__(self, *args: object) -> None:
        del args
        self.closed = True


class _FakeReaderFactory:
    endpoint = _FakeOwnedEndpoint()

    @classmethod
    def adopt_owned_stdio(cls, fd: int, *, timeout_seconds: float) -> _FakeOwnedEndpoint:
        assert fd == 0
        assert timeout_seconds == 2.0
        return cls.endpoint


class _FakeWriterFactory:
    endpoint = _FakeOwnedEndpoint()

    @classmethod
    def adopt_owned_stdio(cls, fd: int, *, timeout_seconds: float) -> _FakeOwnedEndpoint:
        assert fd == 1
        assert timeout_seconds == 2.0
        return cls.endpoint


@dataclass(frozen=True)
class _FakeCandidate:
    global_step: int = 1
    next_cursor: LedgerCursor = field(default_factory=lambda: LedgerCursor(epoch=1, batch=0))
    states: tuple[object, ...] = ()
    model_root: str = "7" * 64
    optimizer_root: str = "8" * 64
    training_root: str = "9" * 64
    logical_root: str = "0" * 64


@dataclass(frozen=True)
class _FakeResult(_FakeCandidate):
    channel_bytes: tuple[ChannelByteDelta, ...] = (
        ChannelByteDelta(
            rank=0,
            sent_frame_bytes=17,
            received_frame_bytes=31,
        ),
        ChannelByteDelta(
            rank=1,
            sent_frame_bytes=19,
            received_frame_bytes=37,
        ),
    )


class _FakeCoordinator:
    def __init__(
        self,
        *,
        shutdown_error: BaseException | None = None,
        run_step_error_after_commit: BaseException | None = None,
        return_none_after_commit: bool = False,
        channel_bytes: tuple[ChannelByteDelta, ...] | None = None,
    ) -> None:
        self.shutdown_error = shutdown_error
        self.run_step_error_after_commit = run_step_error_after_commit
        self.return_none_after_commit = return_none_after_commit
        self.channel_bytes = channel_bytes
        self.accepted_roster: object = None
        self.channels = (object(), object())
        self.accepted_evidence = object()
        self.final_evidence = object()
        self.close_calls = 0
        self.shutdown_calls = 0

    def accept_roster(self, roster: object) -> tuple[object, ...]:
        self.accepted_roster = roster
        return self.channels

    def evidence(self) -> object:
        return self.accepted_evidence

    def run_step(
        self,
        channels: object,
        *,
        on_prepared: object,
        on_commit: object,
        step_fault_emitter: object,
    ) -> _FakeResult | None:
        del channels, step_fault_emitter
        candidate = _FakeCandidate()
        result = (
            _FakeResult()
            if self.channel_bytes is None
            else _FakeResult(channel_bytes=self.channel_bytes)
        )
        cast(Any, on_prepared)(candidate)
        cast(Any, on_commit)(result)
        if self.run_step_error_after_commit is not None:
            raise self.run_step_error_after_commit
        if self.return_none_after_commit:
            return None
        return result

    def shutdown(self, channels: object, *, step: int) -> None:
        del channels
        self.shutdown_calls += 1
        assert step == 1
        if self.shutdown_error is not None:
            raise self.shutdown_error

    def close(self) -> object:
        self.close_calls += 1
        return self.final_evidence


def _drive(
    monkeypatch: pytest.MonkeyPatch,
    *,
    roster_frame: CoordinatorLifecycleFrame | None = None,
    go_frame: CoordinatorLifecycleFrame | None = None,
    coordinator: _FakeCoordinator | None = None,
    writer: _FakeWriter | None = None,
    clean: bool = True,
    real_final_adapter: bool = False,
) -> tuple[_FakeWriter, _FakeCoordinator, str]:
    config = _config()
    ready = _ready(config)
    roster = _roster(config)
    context = ChannelEvidenceContext(ready=ready, roster=roster)
    accepted_sha256 = expected_accepted_worker_evidence_sha256(context)
    fake_coordinator = _FakeCoordinator() if coordinator is None else coordinator
    reader = _FakeReader(
        [
            _frame(CoordinatorLifecycleKind.ROSTER, roster)
            if roster_frame is None
            else roster_frame,
            _go(config) if go_frame is None else go_frame,
        ]
    )
    fake_writer = _FakeWriter() if writer is None else writer
    monkeypatch.setattr(process_module, "_require_live_identity", lambda *args: None)
    monkeypatch.setattr(
        process_module,
        "_accepted_evidence_adapter",
        lambda evidence, observed: (
            accepted_sha256
            if evidence is fake_coordinator.accepted_evidence and observed == context
            else pytest.fail("unexpected accepted-evidence adapter input")
        ),
    )
    monkeypatch.setattr(
        process_module,
        "_encode_candidate_adapter",
        lambda candidate, expectations: (b"candidate-wire", CANDIDATE_SHA256),
    )
    monkeypatch.setattr(
        process_module,
        "_encode_result_candidate_adapter",
        lambda result, expectations: b"candidate-wire",
    )
    if not real_final_adapter:
        monkeypatch.setattr(
            process_module,
            "_encode_final_evidence_adapter",
            lambda evidence, **kwargs: (
                (b"channel-evidence", EVIDENCE_SHA256, clean)
                if evidence is fake_coordinator.final_evidence
                else pytest.fail("unexpected final evidence")
            ),
        )
    prepared = process_module._PreparedCoordinator(
        coordinator=cast(Any, fake_coordinator),
        ready=ready,
        candidate_expectations=cast(Any, object()),
    )
    process_module._drive_lifecycle(
        config,
        process_module._ProcessIdentity(
            pid=ready.coordinator_pid,
            uid=ready.coordinator_uid,
            gid=ready.coordinator_gid,
        ),
        prepared,
        cast(Any, reader),
        cast(Any, fake_writer),
        step_fault_control=None,
    )
    return fake_writer, fake_coordinator, accepted_sha256


@pytest.mark.parametrize(
    "arguments",
    [
        [],
        ["--coordinator-config-hex"],
        ["--coordinator-config-hex=00"],
        ["--step-fault-control-fd", "3", "--coordinator-config-hex", "00"],
        ["--coordinator-config-hex", "00", "--step-fault-control-fd=3"],
        ["--coordinator-config-hex", "00", "--step-fault-control-fd", "3", "extra"],
        ["--coordinator-config-hex", "00", "--step-fault-control-fd", "3\x00"],
    ],
)
def test_closed_invocation_rejects_every_noncanonical_shape(arguments: list[str]) -> None:
    with pytest.raises(process_module.CoordinatorProcessUsageError):
        process_module._closed_invocation(arguments)


@pytest.mark.parametrize(
    "raw",
    ["", "0", "2", "03", "+3", "-3", str(1 << 31), "9" * 100],
)
def test_fault_descriptor_requires_canonical_decimal(raw: str) -> None:
    with pytest.raises(process_module.CoordinatorProcessUsageError):
        process_module._closed_invocation(
            ["--coordinator-config-hex", "00", "--step-fault-control-fd", raw]
        )


def test_exact_invocation_and_config_round_trip() -> None:
    config = _config()
    encoded = encode_coordinator_config(config).hex()
    invocation = process_module._closed_invocation(
        ["--coordinator-config-hex", encoded, "--step-fault-control-fd", "37"]
    )

    assert invocation.step_fault_fd == 37
    assert process_module._decode_config_hex(invocation.config_hex) == config


@pytest.mark.parametrize("encoded", ["", "0", "AB", "gg", "00" * 65_537])
def test_config_hex_rejects_noncanonical_or_oversized_text(encoded: str) -> None:
    with pytest.raises(process_module.CoordinatorProcessUsageError):
        process_module._decode_config_hex(encoded)


def test_invalid_config_closes_a_lexically_owned_fault_descriptor(
    capsys: pytest.CaptureFixture[str],
) -> None:
    read_fd, write_fd = os.pipe()
    try:
        assert (
            process_module.main(
                ["--coordinator-config-hex", "00", "--step-fault-control-fd", str(read_fd)]
            )
            == process_module.EXIT_USAGE_ERROR
        )
        with pytest.raises(OSError):
            os.fstat(read_fd)
        assert capsys.readouterr().err == (
            "shardlift-coordinator: invalid coordinator invocation\n"
        )
    finally:
        try:
            os.close(read_fd)
        except OSError:
            pass
        os.close(write_fd)


def test_config_decode_base_exception_is_bounded_and_closes_owned_fault_fd(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    read_fd, write_fd = os.pipe()

    def interrupt_decode(encoded_hex: str) -> CoordinatorProcessConfig:
        del encoded_hex
        raise KeyboardInterrupt

    monkeypatch.setattr(process_module, "_decode_config_hex", interrupt_decode)
    try:
        assert (
            process_module.main(
                [
                    "--coordinator-config-hex",
                    "00",
                    "--step-fault-control-fd",
                    str(read_fd),
                ]
            )
            == process_module.EXIT_RUNTIME_FAILURE
        )
        with pytest.raises(OSError):
            os.fstat(read_fd)
        assert capsys.readouterr().err == ("shardlift-coordinator: coordinator session failed\n")
    finally:
        try:
            os.close(read_fd)
        except OSError:
            pass
        os.close(write_fd)


def test_main_adopts_owned_stdio_executes_and_closes_both_endpoints(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config = _config()
    reader_endpoint = _FakeOwnedEndpoint()
    writer_endpoint = _FakeOwnedEndpoint()
    _FakeReaderFactory.endpoint = reader_endpoint
    _FakeWriterFactory.endpoint = writer_endpoint
    observed: dict[str, object] = {}
    monkeypatch.setattr(process_module, "CoordinatorPipeReader", _FakeReaderFactory)
    monkeypatch.setattr(process_module, "CoordinatorPipeWriter", _FakeWriterFactory)

    def execute(
        actual_config: CoordinatorProcessConfig,
        reader: object,
        writer: object,
        *,
        step_fault_control: object,
    ) -> None:
        observed.update(
            config=actual_config,
            reader=reader,
            writer=writer,
            control=step_fault_control,
        )

    monkeypatch.setattr(process_module, "_execute", execute)

    assert (
        process_module.main(["--coordinator-config-hex", encode_coordinator_config(config).hex()])
        == process_module.EXIT_SUCCESS
    )
    assert observed == {
        "config": config,
        "reader": reader_endpoint,
        "writer": writer_endpoint,
        "control": None,
    }
    assert reader_endpoint.entered and reader_endpoint.closed
    assert writer_endpoint.entered and writer_endpoint.closed
    assert capsys.readouterr().err == ""


def test_main_adopts_fault_control_and_transfers_exact_owned_endpoint(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config = _config()
    reader_endpoint = _FakeOwnedEndpoint()
    writer_endpoint = _FakeOwnedEndpoint()
    control_endpoint = _FakeOwnedEndpoint()
    _FakeReaderFactory.endpoint = reader_endpoint
    _FakeWriterFactory.endpoint = writer_endpoint
    monkeypatch.setattr(process_module, "CoordinatorPipeReader", _FakeReaderFactory)
    monkeypatch.setattr(process_module, "CoordinatorPipeWriter", _FakeWriterFactory)

    class FakeControlFactory:
        @staticmethod
        def adopt(fd: int, *, timeout_seconds: float) -> _FakeOwnedEndpoint:
            assert fd == 37
            assert timeout_seconds == config.timeout_seconds
            return control_endpoint

    observed: dict[str, object] = {}

    def execute(
        actual_config: CoordinatorProcessConfig,
        reader: object,
        writer: object,
        *,
        step_fault_control: object,
    ) -> None:
        observed.update(
            config=actual_config,
            reader=reader,
            writer=writer,
            control=step_fault_control,
        )

    monkeypatch.setattr(process_module, "StepFaultControl", FakeControlFactory)
    monkeypatch.setattr(process_module, "_execute", execute)

    result = process_module.main(
        [
            "--coordinator-config-hex",
            encode_coordinator_config(config).hex(),
            "--step-fault-control-fd",
            "37",
        ]
    )

    assert result == process_module.EXIT_SUCCESS
    assert observed == {
        "config": config,
        "reader": reader_endpoint,
        "writer": writer_endpoint,
        "control": control_endpoint,
    }
    assert reader_endpoint.entered and reader_endpoint.closed
    assert writer_endpoint.entered and writer_endpoint.closed
    assert control_endpoint.entered and control_endpoint.closed
    assert capsys.readouterr().err == ""


def test_main_fault_control_adoption_failure_closes_raw_fd_and_stdio(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config = _config()
    reader_endpoint = _FakeOwnedEndpoint()
    writer_endpoint = _FakeOwnedEndpoint()
    _FakeReaderFactory.endpoint = reader_endpoint
    _FakeWriterFactory.endpoint = writer_endpoint
    monkeypatch.setattr(process_module, "CoordinatorPipeReader", _FakeReaderFactory)
    monkeypatch.setattr(process_module, "CoordinatorPipeWriter", _FakeWriterFactory)
    read_fd, write_fd = os.pipe()

    class FailingControlFactory:
        @staticmethod
        def adopt(fd: int, *, timeout_seconds: float) -> object:
            assert fd == read_fd
            assert timeout_seconds == config.timeout_seconds
            raise OSError("fault control adoption failed")

    monkeypatch.setattr(process_module, "StepFaultControl", FailingControlFactory)
    monkeypatch.setattr(
        process_module,
        "_execute",
        lambda *args, **kwargs: pytest.fail("execution followed failed control adoption"),
    )
    try:
        result = process_module.main(
            [
                "--coordinator-config-hex",
                encode_coordinator_config(config).hex(),
                "--step-fault-control-fd",
                str(read_fd),
            ]
        )

        assert result == process_module.EXIT_RUNTIME_FAILURE
        with pytest.raises(OSError):
            os.fstat(read_fd)
        assert reader_endpoint.entered and reader_endpoint.closed
        assert writer_endpoint.entered and writer_endpoint.closed
        assert capsys.readouterr().err == ("shardlift-coordinator: coordinator session failed\n")
    finally:
        try:
            os.close(read_fd)
        except OSError:
            pass
        os.close(write_fd)


@pytest.mark.parametrize(
    "failure",
    [
        pytest.param(KeyboardInterrupt(), id="keyboard-interrupt"),
        pytest.param(SystemExit(19), id="system-exit"),
    ],
)
def test_main_normalizes_base_exceptions_without_a_traceback(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    failure: BaseException,
) -> None:
    config = _config()
    reader_endpoint = _FakeOwnedEndpoint()
    writer_endpoint = _FakeOwnedEndpoint()
    _FakeReaderFactory.endpoint = reader_endpoint
    _FakeWriterFactory.endpoint = writer_endpoint
    monkeypatch.setattr(process_module, "CoordinatorPipeReader", _FakeReaderFactory)
    monkeypatch.setattr(process_module, "CoordinatorPipeWriter", _FakeWriterFactory)

    def fail(*args: object, **kwargs: object) -> None:
        del args, kwargs
        raise failure

    monkeypatch.setattr(process_module, "_execute", fail)

    assert (
        process_module.main(["--coordinator-config-hex", encode_coordinator_config(config).hex()])
        == process_module.EXIT_RUNTIME_FAILURE
    )
    assert reader_endpoint.closed
    assert writer_endpoint.closed
    assert capsys.readouterr().err == ("shardlift-coordinator: coordinator session failed\n")


def test_live_identity_requires_the_exact_direct_parent_and_credentials(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config(supervisor_pid=1234, supervisor_uid=56, supervisor_gid=78)
    monkeypatch.setattr(os, "getpid", lambda: 4321)
    monkeypatch.setattr(os, "getppid", lambda: 1234)
    monkeypatch.setattr(os, "geteuid", lambda: 56)
    monkeypatch.setattr(os, "getegid", lambda: 78)

    assert process_module._live_identity(config) == process_module._ProcessIdentity(
        pid=4321,
        uid=56,
        gid=78,
    )
    monkeypatch.setattr(os, "getppid", lambda: 9999)
    with pytest.raises(process_module.CoordinatorProcessIdentityError):
        process_module._live_identity(config)


def test_workload_load_errors_and_non_exact_dataset_are_normalized(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config()

    def fail_load(path: Path) -> FashionMNISTDataset:
        assert path == config.cache_directory
        raise OSError("untrusted loader detail")

    monkeypatch.setattr(process_module, "load_fashion_mnist", fail_load)
    with pytest.raises(process_module.CoordinatorProcessError, match=r"pinned.*load") as caught:
        process_module._load_exact_workload(config)
    assert type(caught.value.__cause__) is OSError
    assert "untrusted" not in str(caught.value)

    monkeypatch.setattr(process_module, "load_fashion_mnist", lambda path: object())
    with pytest.raises(process_module.CoordinatorProcessError, match="non-exact"):
        process_module._load_exact_workload(config)


def test_workload_rejects_subset_before_construction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config()
    dataset = _minimal_dataset(train_count=config.subset_count - 1)
    monkeypatch.setattr(process_module, "load_fashion_mnist", lambda path: dataset)
    monkeypatch.setattr(
        process_module,
        "FashionMNISTWorkload",
        lambda *args, **kwargs: pytest.fail("oversized subset reached workload construction"),
    )

    with pytest.raises(process_module.CoordinatorProcessError, match="subset exceeds"):
        process_module._load_exact_workload(config)


def test_workload_construction_failure_is_normalized(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config()
    dataset = _minimal_dataset(train_count=config.subset_count)
    monkeypatch.setattr(process_module, "load_fashion_mnist", lambda path: dataset)

    def fail_construction(*args: object, **kwargs: object) -> object:
        del args, kwargs
        raise ValueError("untrusted workload detail")

    monkeypatch.setattr(process_module, "FashionMNISTWorkload", fail_construction)

    with pytest.raises(
        process_module.CoordinatorProcessError,
        match="workload construction failed",
    ) as caught:
        process_module._load_exact_workload(config)
    assert type(caught.value.__cause__) is ValueError
    assert "untrusted" not in str(caught.value)


def test_workload_reconstruction_requires_all_three_exact_identities(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config()
    dataset = _minimal_dataset(train_count=config.subset_count)
    workload = SimpleNamespace(
        dataset_sha256=config.dataset_sha256,
        config_sha256=config.config_sha256,
        workload_sha256="0" * 64,
    )
    monkeypatch.setattr(process_module, "load_fashion_mnist", lambda path: dataset)
    monkeypatch.setattr(
        process_module,
        "FashionMNISTWorkload",
        lambda *args, **kwargs: workload,
    )

    with pytest.raises(
        process_module.CoordinatorProcessError,
        match="identity differs from config",
    ):
        process_module._load_exact_workload(config)


def test_recovery_identity_snapshots_only_an_exact_usable_verified_head(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeVerifiedHead:
        def __init__(self, manifest: object, head: object, chain: tuple[object, ...]) -> None:
            self.manifest = manifest
            self.head = head
            self.chain = chain

    source = _recovery()
    manifest = SimpleNamespace(
        generation=source.expected_generation,
        global_step=source.expected_global_step,
        roots=SimpleNamespace(
            logical_state_sha256=source.expected_logical_state_sha256,
        ),
        run_id=RUN_ID,
        config_sha256=CONFIG_SHA256,
        dataset_sha256=DATASET_SHA256,
        model_schema_sha256=ModelSpec().sha256,
        topology=SimpleNamespace(world_size=2),
        data_cursor=SimpleNamespace(
            cursor=SimpleNamespace(epoch=1, batch=0),
        ),
    )
    head_node = SimpleNamespace(
        commit_sha256=source.expected_commit_sha256,
        verified_manifest=SimpleNamespace(
            manifest_sha256=source.expected_manifest_sha256,
        ),
    )
    head = FakeVerifiedHead(
        manifest,
        head_node,
        (
            SimpleNamespace(commit_sha256=source.required_ancestor_commit_sha256),
            head_node,
        ),
    )
    monkeypatch.setattr(process_module, "VerifiedCheckpointHead", FakeVerifiedHead)

    assert process_module._recovery_identity(cast(Any, head)) == (
        process_module._RecoveryIdentity(
            generation=source.expected_generation,
            global_step=source.expected_global_step,
            commit_sha256=source.expected_commit_sha256,
            manifest_sha256=source.expected_manifest_sha256,
            logical_state_sha256=source.expected_logical_state_sha256,
            run_id=RUN_ID,
            config_sha256=CONFIG_SHA256,
            dataset_sha256=DATASET_SHA256,
            model_schema_sha256=ModelSpec().sha256,
            world_size=2,
            cursor=LedgerCursor(epoch=1, batch=0),
            chain_commit_sha256s=(
                source.required_ancestor_commit_sha256,
                source.expected_commit_sha256,
            ),
        )
    )

    with pytest.raises(
        process_module.CoordinatorProcessRecoveryError,
        match="exact verified head",
    ):
        process_module._recovery_identity(cast(Any, object()))

    manifest.data_cursor = SimpleNamespace(
        cursor=SimpleNamespace(epoch=True, batch=0),
    )
    with pytest.raises(
        process_module.CoordinatorProcessRecoveryError,
        match="cannot be snapshotted",
    ) as caught:
        process_module._recovery_identity(cast(Any, head))
    assert isinstance(caught.value.__cause__, ValueError)


def test_real_pinned_workload_ledger_and_cold_ready_are_rederived(
    tmp_path: Path,
) -> None:
    config = _pinned_config(tmp_path / "r")
    identity = process_module._live_identity(config)

    workload = process_module._load_exact_workload(config)
    ledger = process_module._ledger_for_workload(workload)
    prepared = process_module._prepare_coordinator(config, identity)

    try:
        assert workload.dataset_sha256 == config.dataset_sha256
        assert workload.config_sha256 == config.config_sha256
        assert workload.workload_sha256 == config.workload_sha256
        assert (
            ledger.sample_ids_sha256
            == DataLedger(
                tuple(range(config.subset_count)),
                run_seed=config.run_seed,
                config_sha256=config.config_sha256,
                dataset_sha256=config.dataset_sha256,
            ).sample_ids_sha256
        )
        assert prepared.ready.coordinator_pid == os.getpid()
        assert prepared.ready.prior_global_step == 0
        assert prepared.ready.prior_cursor_epoch == 0
        assert prepared.ready.prior_cursor_batch == 0
        assert not prepared.ready.restore_required
        assert prepared.ready.socket_path == os.fspath(
            config.runtime_directory / f"{config.session_id}.sock"
        )
        assert prepared.candidate_expectations.prior_logical_root == (
            prepared.ready.prior_logical_state_sha256
        )
    finally:
        evidence = prepared.coordinator.close()
    assert evidence.listener_closed
    assert evidence.listener_path_cleanup_complete
    assert not Path(prepared.ready.socket_path).exists()


def test_cold_ready_rejects_self_consistent_state_from_an_untrusted_model_seed(
    tmp_path: Path,
) -> None:
    config = _pinned_config(tmp_path / "r")
    identity = process_module._live_identity(config)
    workload = process_module._load_exact_workload(config)
    wrong_seed = workload.model_seed + 1
    configure_deterministic_torch(wrong_seed)
    model = FashionMLP(seed=wrong_seed)
    registry = TensorRegistry.from_model(
        model,
        model_spec=workload.model_spec,
    )
    states = registry.initialize_owned_state(model, world_size=1, rank=0)
    model_chunks = tuple(
        ChunkPayload(chunk_id=state.chunk_id, payload=state.parameter) for state in states
    )
    cursor = LedgerCursor(epoch=0, batch=0)
    logical_root = logical_run_state_root(
        run_id=config.run_id,
        config_sha256=workload.config_sha256,
        dataset_sha256=workload.dataset_sha256,
        model_schema_sha256=registry.model_schema_sha256,
        global_step=0,
        next_cursor_sha256=step_cursor_sha256(epoch=0, batch=0),
        model_root=model_state_root_from_chunks(model_chunks, registry),
        optimizer_root=optimizer_state_root(
            states,
            registry,
            workload.adamw,
        ),
    )
    advertisement = LocalCoordinatorAdvertisement(
        socket_path=os.fspath(config.runtime_directory / f"{config.session_id}.sock"),
        coordinator_pid=identity.pid,
        coordinator_uid=identity.uid,
        coordinator_gid=identity.gid,
        socket_device=11,
        socket_inode=13,
        fence=SessionFence(
            run_id=config.run_id,
            session_id=config.session_id,
            membership_epoch=config.membership_epoch,
            world_size=config.world_size,
        ),
        prior_state=ParentStateSnapshot(
            global_step=0,
            cursor=cursor,
            states=states,
            model_chunks=model_chunks,
            logical_root=logical_root,
        ),
        registry=registry,
        restore_required=False,
    )

    with pytest.raises(
        process_module.CoordinatorProcessProtocolError,
        match="model-seed genesis",
    ):
        process_module._ready_from_advertisement(
            config,
            identity,
            workload,
            advertisement,
        )


def test_recovery_ready_uses_the_configured_authority_without_cold_genesis(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config(recovery=_recovery())
    source = cast(CoordinatorRecoverySource, config.recovery)
    identity = process_module._ProcessIdentity(
        pid=os.getpid(),
        uid=os.geteuid(),
        gid=os.getegid(),
    )
    workload = cast(FashionMNISTWorkload, object())
    ledger = DataLedger(
        tuple(range(config.subset_count)),
        run_seed=config.run_seed,
        config_sha256=config.config_sha256,
        dataset_sha256=config.dataset_sha256,
    )
    expected_cursor = LedgerCursor(
        epoch=source.expected_global_step // ledger.batches_per_epoch,
        batch=source.expected_global_step % ledger.batches_per_epoch,
    )
    registry = _torch_free_registry()
    prior = ParentStateSnapshot(
        global_step=source.expected_global_step,
        cursor=expected_cursor,
        states=(),
        model_chunks=(),
        logical_root=source.expected_logical_state_sha256,
    )
    advertisement = LocalCoordinatorAdvertisement(
        socket_path=os.fspath(config.runtime_directory / f"{config.session_id}.sock"),
        coordinator_pid=identity.pid,
        coordinator_uid=identity.uid,
        coordinator_gid=identity.gid,
        socket_device=11,
        socket_inode=13,
        fence=SessionFence(
            run_id=config.run_id,
            session_id=config.session_id,
            membership_epoch=config.membership_epoch,
            world_size=config.world_size,
        ),
        prior_state=prior,
        registry=registry,
        restore_required=True,
    )

    def ledger_for_workload(actual: FashionMNISTWorkload) -> DataLedger:
        assert actual is workload
        return ledger

    monkeypatch.setattr(process_module, "_ledger_for_workload", ledger_for_workload)
    monkeypatch.setattr(
        process_module,
        "_cold_prior_state",
        lambda **kwargs: pytest.fail("recovery READY rederived cold genesis"),
    )

    ready = process_module._ready_from_advertisement(
        config,
        identity,
        workload,
        advertisement,
    )

    assert (
        ready.prior_global_step,
        ready.prior_cursor_epoch,
        ready.prior_cursor_batch,
        ready.prior_logical_state_sha256,
        ready.restore_required,
    ) == (
        source.expected_global_step,
        expected_cursor.epoch,
        expected_cursor.batch,
        source.expected_logical_state_sha256,
        True,
    )
    assert ready.socket_path == advertisement.socket_path
    assert ready.model_schema_sha256 == registry.model_schema_sha256


def test_ready_rejects_non_exact_config_and_recovery_authority(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config(recovery=_recovery())
    source = cast(CoordinatorRecoverySource, config.recovery)
    identity = process_module._ProcessIdentity(pid=101, uid=102, gid=103)
    workload = cast(FashionMNISTWorkload, object())
    ledger = DataLedger(
        tuple(range(config.subset_count)),
        run_seed=config.run_seed,
        config_sha256=config.config_sha256,
        dataset_sha256=config.dataset_sha256,
    )
    cursor = LedgerCursor(
        epoch=source.expected_global_step // ledger.batches_per_epoch,
        batch=source.expected_global_step % ledger.batches_per_epoch,
    )
    prior = ParentStateSnapshot(
        global_step=source.expected_global_step,
        cursor=cursor,
        states=(),
        model_chunks=(),
        logical_root=source.expected_logical_state_sha256,
    )
    advertisement = LocalCoordinatorAdvertisement(
        socket_path=os.fspath(config.runtime_directory / f"{config.session_id}.sock"),
        coordinator_pid=identity.pid,
        coordinator_uid=identity.uid,
        coordinator_gid=identity.gid,
        socket_device=11,
        socket_inode=13,
        fence=SessionFence(
            run_id=config.run_id,
            session_id=config.session_id,
            membership_epoch=config.membership_epoch,
            world_size=config.world_size,
        ),
        prior_state=prior,
        registry=_torch_free_registry(),
        restore_required=True,
    )
    monkeypatch.setattr(process_module, "_ledger_for_workload", lambda value: ledger)

    with pytest.raises(
        process_module.CoordinatorProcessProtocolError,
        match="wrong type",
    ):
        process_module._ready_from_advertisement(
            config,
            identity,
            workload,
            cast(Any, object()),
        )

    with pytest.raises(
        process_module.CoordinatorProcessProtocolError,
        match="non-exact authority values",
    ):
        process_module._ready_from_advertisement(
            config,
            identity,
            workload,
            replace(advertisement, fence=cast(Any, object())),
        )

    for changed in (
        replace(advertisement, coordinator_pid=identity.pid + 1),
        replace(advertisement, restore_required=False),
    ):
        with pytest.raises(
            process_module.CoordinatorProcessProtocolError,
            match="differs from trusted process config",
        ):
            process_module._ready_from_advertisement(
                config,
                identity,
                workload,
                changed,
            )

    for changed_prior in (
        replace(prior, global_step=source.expected_global_step + 1),
        replace(prior, cursor=LedgerCursor(epoch=0, batch=0)),
        replace(prior, logical_root="7" * 64),
    ):
        with pytest.raises(
            process_module.CoordinatorProcessProtocolError,
            match="differs from trusted cold or recovery authority",
        ):
            process_module._ready_from_advertisement(
                config,
                identity,
                workload,
                replace(advertisement, prior_state=changed_prior),
            )


def test_lifecycle_fence_adapter_accepts_exact_values_and_rejects_drift() -> None:
    config = _config()
    payload = cast(CommitGoLifecyclePayload, _go(config).payload)

    process_module._require_fence(payload, config)

    for changed in (
        replace(payload, run_id="0" * 64),
        replace(payload, session_id="0" * 32),
        replace(payload, membership_epoch=config.membership_epoch + 1),
        replace(payload, world_size=1),
    ):
        with pytest.raises(
            process_module.CoordinatorProcessProtocolError,
            match="changed the configured session fence",
        ):
            process_module._require_fence(changed, config)


def test_result_candidate_adapter_maps_every_committed_authority_field(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result = _FakeResult()
    expectations = cast(PreparedCandidateExpectations, object())
    encoded = b"encoded-prepared-candidate"

    def encode(
        candidate: PreparedStepCandidate,
        actual_expectations: PreparedCandidateExpectations,
    ) -> bytes:
        assert type(candidate) is PreparedStepCandidate
        assert candidate == PreparedStepCandidate(
            global_step=result.global_step,
            next_cursor=result.next_cursor,
            states=cast(Any, result.states),
            model_root=result.model_root,
            optimizer_root=result.optimizer_root,
            training_root=result.training_root,
            logical_root=result.logical_root,
        )
        assert actual_expectations is expectations
        return encoded

    monkeypatch.setattr(process_module, "encode_prepared_candidate", encode)

    assert (
        process_module._encode_result_candidate_adapter(
            cast(Any, result),
            expectations,
        )
        == encoded
    )


def test_complete_fake_lifecycle_is_exact_and_binds_accepted_hash(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    writer, coordinator, accepted_sha256 = _drive(monkeypatch)

    assert [frame.kind for frame in writer.frames] == [
        CoordinatorLifecycleKind.READY,
        CoordinatorLifecycleKind.WORKERS_ACCEPTED,
        CoordinatorLifecycleKind.PREPARED_RESULT,
        CoordinatorLifecycleKind.COMMITTED,
        CoordinatorLifecycleKind.CHANNEL_EVIDENCE,
        CoordinatorLifecycleKind.DONE,
    ]
    assert [blob for blob, _ in writer.blobs] == [b"candidate-wire", b"channel-evidence"]
    accepted = cast(Any, writer.frames[1].payload)
    final = cast(Any, writer.frames[4].payload)
    assert accepted.accepted_evidence_sha256 == accepted_sha256
    assert final.accepted_evidence_sha256 == accepted_sha256
    assert final.candidate_sha256 == CANDIDATE_SHA256
    assert final.channel_evidence_sha256 == EVIDENCE_SHA256
    assert coordinator.shutdown_calls == 1
    assert coordinator.close_calls == 1
    roster = cast(dict[int, object], coordinator.accepted_roster)
    assert tuple(roster) == (0, 1)
    assert tuple(cast(Any, roster[rank]).pid for rank in roster) == tuple(
        worker.pid for worker in _workers(_config())
    )


def test_accepted_adapter_checks_actual_local_peer_hello_evidence() -> None:
    config = _config()
    context = ChannelEvidenceContext(ready=_ready(config), roster=_roster(config))
    evidence = _local_evidence(
        context,
        cleanup_attempted=False,
        channel_closed=False,
    )

    observed = process_module._accepted_evidence_adapter(evidence, context)

    assert hmac.compare_digest(
        observed,
        expected_accepted_worker_evidence_sha256(context),
    )
    first = evidence.workers[0]
    corrupted = replace(
        evidence,
        workers=(replace(first, hello_control_sha256="9" * 64), *evidence.workers[1:]),
    )
    with pytest.raises(ValueError):
        process_module._accepted_evidence_adapter(corrupted, context)


def test_final_evidence_adapter_round_trips_mandatory_accepted_binding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config()
    context = ChannelEvidenceContext(ready=_ready(config), roster=_roster(config))
    accepted_sha256 = expected_accepted_worker_evidence_sha256(context)
    evidence = _local_evidence(
        context,
        cleanup_attempted=True,
        channel_closed=True,
    )
    step_channel_bytes = _FakeResult().channel_bytes

    encoded, digest, clean = process_module._encode_final_evidence_adapter(
        evidence,
        context=context,
        candidate_sha256=CANDIDATE_SHA256,
        accepted_evidence_sha256=accepted_sha256,
        step_channel_bytes=step_channel_bytes,
    )
    expectations = ChannelEvidenceExpectations(
        context=context,
        candidate_sha256=CANDIDATE_SHA256,
        accepted_evidence_sha256=accepted_sha256,
    )
    decoded = decode_channel_evidence(encoded, expectations)

    assert digest == hashlib.sha256(encoded).hexdigest()
    assert clean
    assert decoded.accepted_evidence_sha256 == accepted_sha256
    assert decoded.candidate_sha256 == CANDIDATE_SHA256
    assert tuple(
        (item.rank, item.sent_frame_bytes, item.received_frame_bytes)
        for item in decoded.step_channel_bytes
    ) == tuple(
        (item.rank, item.sent_frame_bytes, item.received_frame_bytes) for item in step_channel_bytes
    )

    incomplete = _local_evidence(
        context,
        cleanup_attempted=True,
        channel_closed=False,
    )
    incomplete_wire, _, incomplete_clean = process_module._encode_final_evidence_adapter(
        incomplete,
        context=context,
        candidate_sha256=CANDIDATE_SHA256,
        accepted_evidence_sha256=accepted_sha256,
        step_channel_bytes=step_channel_bytes,
    )
    assert not incomplete_clean
    monkeypatch.setattr(
        process_module,
        "encode_local_step_coordinator_evidence",
        lambda live, trusted, *, step_channel_bytes: incomplete_wire,
    )

    emitted, _, clean_from_emitted_blob = process_module._encode_final_evidence_adapter(
        evidence,
        context=context,
        candidate_sha256=CANDIDATE_SHA256,
        accepted_evidence_sha256=accepted_sha256,
        step_channel_bytes=step_channel_bytes,
    )

    assert emitted == incomplete_wire
    assert not clean_from_emitted_blob


@pytest.mark.parametrize(
    "step_channel_bytes",
    [
        pytest.param(
            (
                ChannelByteDelta(
                    rank=0,
                    sent_frame_bytes=None,
                    received_frame_bytes=None,
                ),
                ChannelByteDelta(
                    rank=1,
                    sent_frame_bytes=None,
                    received_frame_bytes=None,
                ),
            ),
            id="unavailable",
        ),
        pytest.param(
            (
                ChannelByteDelta(
                    rank=0,
                    sent_frame_bytes=0,
                    received_frame_bytes=31,
                ),
                ChannelByteDelta(
                    rank=1,
                    sent_frame_bytes=19,
                    received_frame_bytes=37,
                ),
            ),
            id="zero-delta",
        ),
    ],
)
def test_final_evidence_is_not_clean_without_positive_full_step_byte_deltas(
    step_channel_bytes: tuple[ChannelByteDelta, ...],
) -> None:
    config = _config()
    context = ChannelEvidenceContext(ready=_ready(config), roster=_roster(config))
    accepted_sha256 = expected_accepted_worker_evidence_sha256(context)
    evidence = _local_evidence(
        context,
        cleanup_attempted=True,
        channel_closed=True,
    )

    encoded, _, clean = process_module._encode_final_evidence_adapter(
        evidence,
        context=context,
        candidate_sha256=CANDIDATE_SHA256,
        accepted_evidence_sha256=accepted_sha256,
        step_channel_bytes=step_channel_bytes,
    )
    decoded = decode_channel_evidence(
        encoded,
        ChannelEvidenceExpectations(
            context=context,
            candidate_sha256=CANDIDATE_SHA256,
            accepted_evidence_sha256=accepted_sha256,
        ),
    )

    assert not clean
    assert tuple(
        (item.sent_frame_bytes, item.received_frame_bytes) for item in decoded.step_channel_bytes
    ) == tuple((item.sent_frame_bytes, item.received_frame_bytes) for item in step_channel_bytes)


@pytest.mark.parametrize(
    "step_channel_bytes",
    [
        pytest.param(
            [
                ChannelByteDelta(0, 17, 31),
                ChannelByteDelta(1, 19, 37),
            ],
            id="non-tuple",
        ),
        pytest.param(
            (
                cast(Any, object()),
                ChannelByteDelta(1, 19, 37),
            ),
            id="non-delta-entry",
        ),
        pytest.param(
            (
                ChannelByteDelta(1, 17, 31),
                ChannelByteDelta(0, 19, 37),
            ),
            id="rank-order",
        ),
        pytest.param(
            (
                ChannelByteDelta(cast(Any, True), 17, 31),
                ChannelByteDelta(1, 19, 37),
            ),
            id="boolean-rank",
        ),
        pytest.param(
            (
                ChannelByteDelta(0, cast(Any, True), 31),
                ChannelByteDelta(1, 19, 37),
            ),
            id="boolean-counter",
        ),
        pytest.param(
            (
                ChannelByteDelta(0, 17, None),
                ChannelByteDelta(1, 19, 37),
            ),
            id="unpaired-counter",
        ),
    ],
)
def test_step_byte_adapter_rejects_rank_and_exact_type_mismatches(
    step_channel_bytes: object,
) -> None:
    with pytest.raises(process_module.CoordinatorProcessProtocolError):
        process_module._step_channel_bytes_adapter(
            step_channel_bytes,
            world_size=2,
        )


def test_real_step_byte_values_reach_the_final_lifecycle_blob(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config()
    context = ChannelEvidenceContext(ready=_ready(config), roster=_roster(config))
    coordinator = _FakeCoordinator()
    coordinator.final_evidence = _local_evidence(
        context,
        cleanup_attempted=True,
        channel_closed=True,
    )

    writer, _, accepted_sha256 = _drive(
        monkeypatch,
        coordinator=coordinator,
        real_final_adapter=True,
    )
    encoded = writer.blobs[-1][0]
    decoded = decode_channel_evidence(
        encoded,
        ChannelEvidenceExpectations(
            context=context,
            candidate_sha256=CANDIDATE_SHA256,
            accepted_evidence_sha256=accepted_sha256,
        ),
    )

    assert tuple(
        (item.rank, item.sent_frame_bytes, item.received_frame_bytes)
        for item in decoded.step_channel_bytes
    ) == (
        (0, 17, 31),
        (1, 19, 37),
    )
    assert writer.frames[-1].kind is CoordinatorLifecycleKind.DONE


def test_missing_result_emits_ranked_none_step_bytes_and_cannot_be_clean(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config()
    context = ChannelEvidenceContext(ready=_ready(config), roster=_roster(config))
    coordinator = _FakeCoordinator(return_none_after_commit=True)
    coordinator.final_evidence = _local_evidence(
        context,
        cleanup_attempted=True,
        channel_closed=True,
    )
    writer = _FakeWriter()
    observed_clean: list[bool] = []
    encode_final = process_module._encode_final_evidence_adapter

    def capture_clean(
        evidence: LocalStepCoordinatorEvidence, **kwargs: object
    ) -> tuple[bytes, str, bool]:
        outcome = encode_final(evidence, **cast(Any, kwargs))
        observed_clean.append(outcome[2])
        return outcome

    monkeypatch.setattr(process_module, "_encode_final_evidence_adapter", capture_clean)

    with pytest.raises(
        process_module.CoordinatorProcessProtocolError,
        match="no committed result",
    ):
        _drive(
            monkeypatch,
            coordinator=coordinator,
            writer=writer,
            real_final_adapter=True,
        )

    accepted_sha256 = expected_accepted_worker_evidence_sha256(context)
    decoded = decode_channel_evidence(
        writer.blobs[-1][0],
        ChannelEvidenceExpectations(
            context=context,
            candidate_sha256=CANDIDATE_SHA256,
            accepted_evidence_sha256=accepted_sha256,
        ),
    )
    assert observed_clean == [False]
    assert tuple(
        (item.rank, item.sent_frame_bytes, item.received_frame_bytes)
        for item in decoded.step_channel_bytes
    ) == (
        (0, None, None),
        (1, None, None),
    )
    assert CoordinatorLifecycleKind.DONE not in [frame.kind for frame in writer.frames]


def test_wrong_first_parent_kind_fails_before_worker_acceptance_and_closes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config()
    coordinator = _FakeCoordinator()
    with pytest.raises(process_module.CoordinatorProcessProtocolError, match="ROSTER"):
        _drive(
            monkeypatch,
            roster_frame=_go(config),
            coordinator=coordinator,
        )
    assert coordinator.accepted_roster is None
    assert coordinator.close_calls == 1


def test_roster_cannot_alias_coordinator_or_supervisor_pid() -> None:
    config = _config()
    identity = process_module._ProcessIdentity(
        pid=os.getpid(),
        uid=os.geteuid(),
        gid=os.getegid(),
    )
    workers = (
        WorkerRosterEntry(
            rank=0,
            pid=identity.pid,
            uid=identity.uid,
            gid=identity.gid,
        ),
        WorkerRosterEntry(
            rank=1,
            pid=max(identity.pid, config.supervisor_pid) + 100,
            uid=identity.uid,
            gid=identity.gid,
        ),
    )
    roster = RosterLifecyclePayload(
        run_id=config.run_id,
        session_id=config.session_id,
        membership_epoch=config.membership_epoch,
        world_size=config.world_size,
        roster_sha256=coordinator_roster_sha256(
            run_id=config.run_id,
            session_id=config.session_id,
            membership_epoch=config.membership_epoch,
            world_size=config.world_size,
            workers=workers,
        ),
        workers=workers,
    )

    with pytest.raises(process_module.CoordinatorProcessProtocolError, match="aliases"):
        process_module._receive_roster(
            cast(Any, _FakeReader([_frame(CoordinatorLifecycleKind.ROSTER, roster)])),
            config,
            identity,
        )


def test_identity_drift_after_blocking_roster_prevents_worker_acceptance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config()
    ready = _ready(config)
    roster = _roster(config)
    coordinator = _FakeCoordinator()
    writer = _FakeWriter()
    checks = 0

    def require_live_identity(*args: object) -> None:
        nonlocal checks
        del args
        checks += 1
        if checks == 2:
            raise process_module.CoordinatorProcessIdentityError("reparented")

    monkeypatch.setattr(process_module, "_require_live_identity", require_live_identity)
    prepared = process_module._PreparedCoordinator(
        coordinator=cast(Any, coordinator),
        ready=ready,
        candidate_expectations=cast(Any, object()),
    )

    with pytest.raises(process_module.CoordinatorProcessIdentityError, match="reparented"):
        process_module._drive_lifecycle(
            config,
            process_module._ProcessIdentity(
                pid=ready.coordinator_pid,
                uid=ready.coordinator_uid,
                gid=ready.coordinator_gid,
            ),
            prepared,
            cast(
                Any,
                _FakeReader([_frame(CoordinatorLifecycleKind.ROSTER, roster)]),
            ),
            cast(Any, writer),
            step_fault_control=None,
        )

    assert checks == 2
    assert coordinator.accepted_roster is None
    assert coordinator.close_calls == 1
    assert [frame.kind for frame in writer.frames] == [CoordinatorLifecycleKind.READY]


def test_wrong_go_digest_never_emits_committed_and_closes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config()
    coordinator = _FakeCoordinator()
    with pytest.raises(process_module.CoordinatorProcessProtocolError, match="authorize"):
        _drive(
            monkeypatch,
            go_frame=_go(config, "9" * 64),
            coordinator=coordinator,
        )
    assert coordinator.shutdown_calls == 0
    assert coordinator.close_calls == 1


def test_handshake_rejects_empty_candidate_and_duplicate_prepare(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config()
    identity = process_module._ProcessIdentity(
        pid=os.getpid(),
        uid=os.geteuid(),
        gid=os.getegid(),
    )
    monkeypatch.setattr(process_module, "_require_live_identity", lambda *args: None)
    reader = _FakeReader([_go(config)])
    writer = _FakeWriter()
    handshake = process_module._CommitHandshake(
        config=config,
        identity=identity,
        expectations=cast(Any, object()),
        reader=cast(Any, reader),
        writer=cast(Any, writer),
    )
    monkeypatch.setattr(
        process_module,
        "_encode_candidate_adapter",
        lambda candidate, expectations: (b"", CANDIDATE_SHA256),
    )
    with pytest.raises(process_module.CoordinatorProcessProtocolError, match="wire budget"):
        handshake.on_prepared(cast(Any, _FakeCandidate()))

    handshake = process_module._CommitHandshake(
        config=config,
        identity=identity,
        expectations=cast(Any, object()),
        reader=cast(Any, _FakeReader([_go(config)])),
        writer=cast(Any, _FakeWriter()),
    )
    monkeypatch.setattr(
        process_module,
        "_encode_candidate_adapter",
        lambda candidate, expectations: (b"candidate", CANDIDATE_SHA256),
    )
    monkeypatch.setattr(
        process_module,
        "_encode_result_candidate_adapter",
        lambda result, expectations: b"different-candidate",
    )
    handshake.on_prepared(cast(Any, _FakeCandidate()))
    with pytest.raises(process_module.CoordinatorProcessProtocolError, match="more than one"):
        handshake.on_prepared(cast(Any, _FakeCandidate()))


def test_handshake_never_commits_before_go_or_for_a_mismatched_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config()
    identity = process_module._ProcessIdentity(
        pid=os.getpid(),
        uid=os.geteuid(),
        gid=os.getegid(),
    )
    monkeypatch.setattr(process_module, "_require_live_identity", lambda *args: None)
    before_go = process_module._CommitHandshake(
        config=config,
        identity=identity,
        expectations=cast(Any, object()),
        reader=cast(Any, _FakeReader([])),
        writer=cast(Any, _FakeWriter()),
    )
    with pytest.raises(process_module.CoordinatorProcessProtocolError, match="authorized"):
        before_go.on_commit(cast(Any, _FakeResult()))

    writer = _FakeWriter()
    handshake = process_module._CommitHandshake(
        config=config,
        identity=identity,
        expectations=cast(Any, object()),
        reader=cast(Any, _FakeReader([_go(config)])),
        writer=cast(Any, writer),
    )
    monkeypatch.setattr(
        process_module,
        "_encode_candidate_adapter",
        lambda candidate, expectations: (b"candidate", CANDIDATE_SHA256),
    )
    monkeypatch.setattr(
        process_module,
        "_encode_result_candidate_adapter",
        lambda result, expectations: b"different-candidate",
    )
    handshake.on_prepared(cast(Any, _FakeCandidate()))
    with pytest.raises(process_module.CoordinatorProcessProtocolError, match="differs"):
        handshake.on_commit(cast(Any, _FakeResult(logical_root="a" * 64)))
    assert [frame.kind for frame in writer.frames] == [CoordinatorLifecycleKind.PREPARED_RESULT]


def test_handshake_retains_wire_authority_when_source_candidate_is_mutated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config()
    identity = process_module._ProcessIdentity(
        pid=os.getpid(),
        uid=os.geteuid(),
        gid=os.getegid(),
    )
    monkeypatch.setattr(process_module, "_require_live_identity", lambda *args: None)
    monkeypatch.setattr(
        process_module,
        "_encode_candidate_adapter",
        lambda candidate, expectations: (b"authorized-wire", CANDIDATE_SHA256),
    )
    monkeypatch.setattr(
        process_module,
        "_encode_result_candidate_adapter",
        lambda result, expectations: b"mutated-wire",
    )
    writer = _FakeWriter()
    handshake = process_module._CommitHandshake(
        config=config,
        identity=identity,
        expectations=cast(Any, object()),
        reader=cast(Any, _FakeReader([_go(config)])),
        writer=cast(Any, writer),
    )
    candidate = _FakeCandidate()
    handshake.on_prepared(cast(Any, candidate))
    object.__setattr__(candidate, "logical_root", "a" * 64)

    with pytest.raises(process_module.CoordinatorProcessProtocolError, match="differs"):
        handshake.on_commit(cast(Any, _FakeResult(logical_root="a" * 64)))

    assert [frame.kind for frame in writer.frames] == [CoordinatorLifecycleKind.PREPARED_RESULT]


def test_postcommit_shutdown_failure_still_emits_final_evidence_without_done(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config()
    ready = _ready(config)
    roster = _roster(config)
    context = ChannelEvidenceContext(ready=ready, roster=roster)
    accepted_sha256 = expected_accepted_worker_evidence_sha256(context)
    shutdown_error = RuntimeError("shutdown failed")
    coordinator = _FakeCoordinator(shutdown_error=shutdown_error)
    reader = _FakeReader([_frame(CoordinatorLifecycleKind.ROSTER, roster), _go(config)])
    writer = _FakeWriter()
    monkeypatch.setattr(process_module, "_require_live_identity", lambda *args: None)
    monkeypatch.setattr(
        process_module,
        "_accepted_evidence_adapter",
        lambda evidence, observed: accepted_sha256,
    )
    monkeypatch.setattr(
        process_module,
        "_encode_candidate_adapter",
        lambda candidate, expectations: (b"candidate-wire", CANDIDATE_SHA256),
    )
    monkeypatch.setattr(
        process_module,
        "_encode_result_candidate_adapter",
        lambda result, expectations: b"candidate-wire",
    )
    monkeypatch.setattr(
        process_module,
        "_encode_final_evidence_adapter",
        lambda evidence, **kwargs: (b"channel-evidence", EVIDENCE_SHA256, True),
    )
    prepared = process_module._PreparedCoordinator(
        coordinator=cast(Any, coordinator),
        ready=ready,
        candidate_expectations=cast(Any, object()),
    )

    with pytest.raises(RuntimeError, match="shutdown failed") as caught:
        process_module._drive_lifecycle(
            config,
            process_module._ProcessIdentity(
                pid=ready.coordinator_pid,
                uid=ready.coordinator_uid,
                gid=ready.coordinator_gid,
            ),
            prepared,
            cast(Any, reader),
            cast(Any, writer),
            step_fault_control=None,
        )

    assert caught.value is shutdown_error
    assert [frame.kind for frame in writer.frames][-2:] == [
        CoordinatorLifecycleKind.COMMITTED,
        CoordinatorLifecycleKind.CHANNEL_EVIDENCE,
    ]
    assert writer.blobs[-1][0] == b"channel-evidence"
    assert coordinator.close_calls == 1


def test_shutdown_failure_preserves_real_step_bytes_and_exact_primary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config()
    context = ChannelEvidenceContext(ready=_ready(config), roster=_roster(config))
    primary = RuntimeError("shutdown failed after real telemetry")
    coordinator = _FakeCoordinator(shutdown_error=primary)
    coordinator.final_evidence = _local_evidence(
        context,
        cleanup_attempted=True,
        channel_closed=True,
    )
    writer = _FakeWriter()

    with pytest.raises(RuntimeError, match="real telemetry") as caught:
        _drive(
            monkeypatch,
            coordinator=coordinator,
            writer=writer,
            real_final_adapter=True,
        )

    decoded = decode_channel_evidence(
        writer.blobs[-1][0],
        ChannelEvidenceExpectations(
            context=context,
            candidate_sha256=CANDIDATE_SHA256,
            accepted_evidence_sha256=expected_accepted_worker_evidence_sha256(context),
        ),
    )
    assert caught.value is primary
    assert tuple(
        (item.rank, item.sent_frame_bytes, item.received_frame_bytes)
        for item in decoded.step_channel_bytes
    ) == (
        (0, 17, 31),
        (1, 19, 37),
    )
    assert CoordinatorLifecycleKind.DONE not in [frame.kind for frame in writer.frames]


def test_invalid_step_bytes_never_replace_the_postcommit_primary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config()
    context = ChannelEvidenceContext(ready=_ready(config), roster=_roster(config))
    primary = RuntimeError("primary shutdown failure")
    coordinator = _FakeCoordinator(
        shutdown_error=primary,
        channel_bytes=(
            ChannelByteDelta(1, 17, 31),
            ChannelByteDelta(0, 19, 37),
        ),
    )
    coordinator.final_evidence = _local_evidence(
        context,
        cleanup_attempted=True,
        channel_closed=True,
    )
    writer = _FakeWriter()

    with pytest.raises(RuntimeError, match="primary shutdown failure") as caught:
        _drive(
            monkeypatch,
            coordinator=coordinator,
            writer=writer,
            real_final_adapter=True,
        )

    assert caught.value is primary
    assert writer.frames[-1].kind is CoordinatorLifecycleKind.COMMITTED
    assert CoordinatorLifecycleKind.CHANNEL_EVIDENCE not in [frame.kind for frame in writer.frames]
    assert CoordinatorLifecycleKind.DONE not in [frame.kind for frame in writer.frames]
    assert coordinator.close_calls == 1


@pytest.mark.parametrize(
    "failure",
    [
        pytest.param(KeyboardInterrupt(), id="keyboard-interrupt"),
        pytest.param(SystemExit(23), id="system-exit"),
    ],
)
def test_postcommit_base_exception_emits_evidence_then_preserves_exact_primary(
    monkeypatch: pytest.MonkeyPatch,
    failure: BaseException,
) -> None:
    coordinator = _FakeCoordinator(shutdown_error=failure)
    writer = _FakeWriter()

    with pytest.raises(BaseException) as caught:
        _drive(monkeypatch, coordinator=coordinator, writer=writer)

    assert caught.value is failure
    assert [frame.kind for frame in writer.frames][-2:] == [
        CoordinatorLifecycleKind.COMMITTED,
        CoordinatorLifecycleKind.CHANNEL_EVIDENCE,
    ]
    assert CoordinatorLifecycleKind.DONE not in [frame.kind for frame in writer.frames]
    assert writer.blobs[-1][0] == b"channel-evidence"
    assert coordinator.close_calls == 1


def test_run_step_failure_after_committed_still_emits_evidence_and_skips_shutdown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    failure = RuntimeError("failed after committed callback")
    coordinator = _FakeCoordinator(run_step_error_after_commit=failure)
    writer = _FakeWriter()

    with pytest.raises(RuntimeError, match="failed after committed") as caught:
        _drive(monkeypatch, coordinator=coordinator, writer=writer)

    assert caught.value is failure
    assert [frame.kind for frame in writer.frames][-2:] == [
        CoordinatorLifecycleKind.COMMITTED,
        CoordinatorLifecycleKind.CHANNEL_EVIDENCE,
    ]
    assert CoordinatorLifecycleKind.DONE not in [frame.kind for frame in writer.frames]
    assert coordinator.shutdown_calls == 0
    assert coordinator.close_calls == 1


def test_missing_result_after_committed_still_emits_evidence_and_skips_shutdown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    coordinator = _FakeCoordinator(return_none_after_commit=True)
    writer = _FakeWriter()

    with pytest.raises(
        process_module.CoordinatorProcessProtocolError,
        match="no committed result",
    ) as caught:
        _drive(monkeypatch, coordinator=coordinator, writer=writer)

    assert str(caught.value) == "distributed step returned no committed result"
    assert [frame.kind for frame in writer.frames][-2:] == [
        CoordinatorLifecycleKind.COMMITTED,
        CoordinatorLifecycleKind.CHANNEL_EVIDENCE,
    ]
    assert CoordinatorLifecycleKind.DONE not in [frame.kind for frame in writer.frames]
    assert coordinator.shutdown_calls == 0
    assert coordinator.close_calls == 1


def test_evidence_send_failure_never_replaces_the_postcommit_primary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class EvidenceFailingWriter(_FakeWriter):
        def send_blob(self, encoded: bytes, *, max_bytes: int) -> None:
            if encoded == b"channel-evidence":
                raise OSError("evidence pipe failed")
            super().send_blob(encoded, max_bytes=max_bytes)

    primary = RuntimeError("primary shutdown failure")
    coordinator = _FakeCoordinator(shutdown_error=primary)
    writer = EvidenceFailingWriter()

    with pytest.raises(RuntimeError, match="primary shutdown failure") as caught:
        _drive(monkeypatch, coordinator=coordinator, writer=writer)

    assert caught.value is primary
    assert writer.frames[-1].kind is CoordinatorLifecycleKind.CHANNEL_EVIDENCE
    assert CoordinatorLifecycleKind.DONE not in [frame.kind for frame in writer.frames]


def test_incomplete_cleanup_emits_evidence_but_never_done(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config()
    ready = _ready(config)
    roster = _roster(config)
    coordinator = _FakeCoordinator()
    reader = _FakeReader([_frame(CoordinatorLifecycleKind.ROSTER, roster), _go(config)])
    writer = _FakeWriter()
    monkeypatch.setattr(process_module, "_require_live_identity", lambda *args: None)
    context = ChannelEvidenceContext(ready=ready, roster=roster)
    accepted_sha256 = expected_accepted_worker_evidence_sha256(context)
    monkeypatch.setattr(
        process_module,
        "_accepted_evidence_adapter",
        lambda evidence, observed: accepted_sha256,
    )
    monkeypatch.setattr(
        process_module,
        "_encode_candidate_adapter",
        lambda candidate, expectations: (b"candidate-wire", CANDIDATE_SHA256),
    )
    monkeypatch.setattr(
        process_module,
        "_encode_result_candidate_adapter",
        lambda result, expectations: b"candidate-wire",
    )
    monkeypatch.setattr(
        process_module,
        "_encode_final_evidence_adapter",
        lambda evidence, **kwargs: (b"channel-evidence", EVIDENCE_SHA256, False),
    )
    prepared = process_module._PreparedCoordinator(
        coordinator=cast(Any, coordinator),
        ready=ready,
        candidate_expectations=cast(Any, object()),
    )

    with pytest.raises(process_module.CoordinatorProcessError, match="cleanup"):
        process_module._drive_lifecycle(
            config,
            process_module._ProcessIdentity(
                pid=ready.coordinator_pid,
                uid=ready.coordinator_uid,
                gid=ready.coordinator_gid,
            ),
            prepared,
            cast(Any, reader),
            cast(Any, writer),
            step_fault_control=None,
        )
    assert writer.frames[-1].kind is CoordinatorLifecycleKind.CHANNEL_EVIDENCE


def test_recovery_identity_accepts_only_the_configured_exact_head() -> None:
    config = _config(recovery=_recovery())
    ledger = DataLedger(
        tuple(range(config.subset_count)),
        run_seed=config.run_seed,
        config_sha256=config.config_sha256,
        dataset_sha256=config.dataset_sha256,
    )
    source = cast(CoordinatorRecoverySource, config.recovery)
    observed = process_module._RecoveryIdentity(
        generation=source.expected_generation,
        global_step=source.expected_global_step,
        commit_sha256=source.expected_commit_sha256,
        manifest_sha256=source.expected_manifest_sha256,
        logical_state_sha256=source.expected_logical_state_sha256,
        run_id=config.run_id,
        config_sha256=config.config_sha256,
        dataset_sha256=config.dataset_sha256,
        model_schema_sha256=ModelSpec().sha256,
        world_size=config.world_size,
        cursor=LedgerCursor(epoch=1, batch=0),
        chain_commit_sha256s=(
            source.required_ancestor_commit_sha256,
            source.expected_commit_sha256,
        ),
    )

    process_module._validate_recovery_identity(observed, config, ledger)
    for changed in (
        replace(observed, generation=2),
        replace(observed, global_step=0),
        replace(observed, commit_sha256="7" * 64),
        replace(observed, manifest_sha256="7" * 64),
        replace(observed, logical_state_sha256="7" * 64),
        replace(observed, world_size=1),
        replace(observed, cursor=LedgerCursor(epoch=0, batch=0)),
        replace(observed, chain_commit_sha256s=(source.expected_commit_sha256,)),
    ):
        with pytest.raises(process_module.CoordinatorProcessRecoveryError):
            process_module._validate_recovery_identity(changed, config, ledger)


def test_recovered_head_is_revalidated_before_any_identity_snapshot(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    config = replace(
        _pinned_config(tmp_path / "runtime"),
        recovery=_recovery(checkpoint_root=tmp_path / "checkpoints"),
    )
    workload = process_module._load_exact_workload(config)
    ledger = process_module._ledger_for_workload(workload)
    events: list[str] = []

    class FakeHead:
        pass

    head = FakeHead()

    class FakeStore:
        def __enter__(self) -> FakeStore:
            return self

        def __exit__(self, *args: object) -> None:
            del args

        def recover(self, *args: object, **kwargs: object) -> FakeHead:
            del args, kwargs
            return head

    class FakeCheckpointStore:
        @staticmethod
        def open(root: object) -> FakeStore:
            del root
            return FakeStore()

    def reject_revalidation(value: object, expectations: object) -> object:
        assert value is head
        del expectations
        events.append("revalidate")
        raise ValueError("verified head changed after store recovery")

    def forbidden_snapshot(value: object) -> object:
        del value
        events.append("snapshot")
        raise AssertionError("identity snapshot ran before revalidation")

    monkeypatch.setattr(process_module, "CheckpointStore", FakeCheckpointStore)
    monkeypatch.setattr(process_module, "VerifiedCheckpointHead", FakeHead)
    monkeypatch.setattr(
        process_module,
        "validate_verified_checkpoint_head",
        reject_revalidation,
    )
    monkeypatch.setattr(process_module, "_recovery_identity", forbidden_snapshot)

    with pytest.raises(
        process_module.CoordinatorProcessRecoveryError,
        match="checkpoint recovery failed",
    ):
        process_module._recover_exact_head(config, workload, ledger)

    assert events == ["revalidate"]


def test_execute_revalidates_config_then_passes_one_identity_through_lifecycle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config()
    identity = process_module._ProcessIdentity(pid=101, uid=102, gid=103)
    prepared = cast(process_module._PreparedCoordinator, object())
    reader = cast(CoordinatorPipeReader, object())
    writer = cast(CoordinatorPipeWriter, object())
    control = cast(Any, object())
    events: list[str] = []

    def live_identity(actual: CoordinatorProcessConfig) -> process_module._ProcessIdentity:
        assert actual is config
        events.append("identity")
        return identity

    def prepare(
        actual_config: CoordinatorProcessConfig,
        actual_identity: process_module._ProcessIdentity,
    ) -> process_module._PreparedCoordinator:
        assert actual_config is config
        assert actual_identity is identity
        events.append("prepare")
        return prepared

    def drive(
        actual_config: CoordinatorProcessConfig,
        actual_identity: process_module._ProcessIdentity,
        actual_prepared: process_module._PreparedCoordinator,
        actual_reader: CoordinatorPipeReader,
        actual_writer: CoordinatorPipeWriter,
        *,
        step_fault_control: object,
    ) -> None:
        assert actual_config is config
        assert actual_identity is identity
        assert actual_prepared is prepared
        assert actual_reader is reader
        assert actual_writer is writer
        assert step_fault_control is control
        events.append("drive")

    monkeypatch.setattr(process_module, "_live_identity", live_identity)
    monkeypatch.setattr(process_module, "_prepare_coordinator", prepare)
    monkeypatch.setattr(process_module, "_drive_lifecycle", drive)

    process_module._execute(
        config,
        reader,
        writer,
        step_fault_control=control,
    )

    assert events == ["identity", "prepare", "drive"]


def test_execute_rejects_non_exact_or_mutated_config_before_identity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reader = cast(CoordinatorPipeReader, object())
    writer = cast(CoordinatorPipeWriter, object())
    monkeypatch.setattr(
        process_module,
        "_live_identity",
        lambda config: pytest.fail("identity read followed invalid config"),
    )

    with pytest.raises(
        process_module.CoordinatorProcessError,
        match="exact CoordinatorProcessConfig",
    ):
        process_module._execute(
            cast(Any, object()),
            reader,
            writer,
            step_fault_control=None,
        )

    config = _config()
    object.__setattr__(config, "world_size", 0)
    with pytest.raises(
        process_module.CoordinatorProcessError,
        match="changed after decoding",
    ) as caught:
        process_module._execute(
            config,
            reader,
            writer,
            step_fault_control=None,
        )
    assert isinstance(caught.value.__cause__, ValueError)


def test_entry_point_ast_has_no_process_ownership_or_signal_operations() -> None:
    source_path = Path(process_module.__file__).resolve()
    tree = ast.parse(source_path.read_text(encoding="utf-8"))
    imported_roots: set[str] = set()
    called_attributes: set[str] = set()
    called_names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported_roots.update(alias.name.split(".", 1)[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            imported_roots.add(node.module.split(".", 1)[0])
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute):
                called_attributes.add(node.func.attr)
            elif isinstance(node.func, ast.Name):
                called_names.add(node.func.id)

    assert not {"subprocess", "signal"} & imported_roots
    assert not {"kill", "killpg", "wait", "waitpid", "fork", "posix_spawn"} & called_attributes
    assert not {"Popen", "WorkerProcessSet", "LocalProcessCluster"} & called_names


def test_real_isolated_invalid_invocation_has_empty_stdout_and_bounded_stderr(
    tmp_path: Path,
) -> None:
    completed = subprocess.run(
        [sys.executable, "-I", "-B", "-m", "shardlift.coordinator_process"],
        cwd=tmp_path,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        check=False,
        timeout=30.0,
    )

    assert completed.returncode == process_module.EXIT_USAGE_ERROR
    assert completed.stdout == b""
    assert completed.stderr == b"shardlift-coordinator: invalid coordinator invocation\n"
    assert len(completed.stderr) <= process_module.MAX_STDERR_BYTES


def test_real_direct_child_owns_protocol_pipes_and_rejects_workload_identity(
    tmp_path: Path,
) -> None:
    runtime_directory = tmp_path / "runtime"
    cache_directory = (Path(__file__).parents[1] / "data" / "fashion-mnist").resolve()
    config = _config(
        runtime_directory=runtime_directory,
        cache_directory=cache_directory,
        supervisor_pid=os.getpid(),
        timeout_seconds=5.0,
    )
    process = subprocess.Popen(
        [
            sys.executable,
            "-I",
            "-B",
            "-m",
            "shardlift.coordinator_process",
            "--coordinator-config-hex",
            encode_coordinator_config(config).hex(),
        ],
        cwd=tmp_path,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    stdout, stderr = process.communicate(timeout=30.0)

    assert process.returncode == process_module.EXIT_RUNTIME_FAILURE
    assert stdout == b""
    assert stderr == b"shardlift-coordinator: coordinator session failed\n"
    assert not runtime_directory.exists()


@pytest.mark.ml
@pytest.mark.process
@pytest.mark.slow
def test_real_direct_coordinator_and_sibling_worker_complete_exact_lifecycle(
    tmp_path: Path,
) -> None:
    runtime_directory = tmp_path / "r"
    config = replace(
        _pinned_config(runtime_directory),
        supervisor_pid=os.getpid(),
        world_size=1,
        timeout_seconds=60.0,
    )
    socket_path = runtime_directory / f"{config.session_id}.sock"
    if len(os.fsencode(socket_path)) > MAX_UNIX_PATH_BYTES:
        pytest.skip("real UDS topology requires a short --basetemp path within the workspace")
    parent_to_child_read, parent_to_child_write = os.pipe()
    child_to_parent_read, child_to_parent_write = os.pipe()
    coordinator: subprocess.Popen[bytes] | None = None
    worker: subprocess.Popen[bytes] | None = None
    reader: CoordinatorPipeReader | None = None
    writer: CoordinatorPipeWriter | None = None
    try:
        coordinator = subprocess.Popen(
            coordinator_argv(config, executable=sys.executable),
            cwd=tmp_path,
            stdin=parent_to_child_read,
            stdout=child_to_parent_write,
            stderr=subprocess.PIPE,
            close_fds=True,
        )
        os.close(parent_to_child_read)
        parent_to_child_read = -1
        os.close(child_to_parent_write)
        child_to_parent_write = -1
        writer = CoordinatorPipeWriter.adopt(
            parent_to_child_write,
            timeout_seconds=config.timeout_seconds,
        )
        parent_to_child_write = -1
        reader = CoordinatorPipeReader.adopt(
            child_to_parent_read,
            timeout_seconds=config.timeout_seconds,
        )
        child_to_parent_read = -1

        ready_frame = reader.recv_lifecycle()
        assert ready_frame.kind is CoordinatorLifecycleKind.READY
        ready = cast(ReadyLifecyclePayload, ready_frame.payload)
        assert ready.coordinator_pid == coordinator.pid
        assert ready.coordinator_uid == os.geteuid()
        assert ready.coordinator_gid == os.getegid()
        assert ready.prior_global_step == 0
        assert not ready.restore_required
        socket_metadata = Path(ready.socket_path).lstat()
        assert socket_metadata.st_dev == ready.socket_device
        assert socket_metadata.st_ino == ready.socket_inode

        worker_config = WorkerSessionConfig(
            socket_path=ready.socket_path,
            coordinator_pid=coordinator.pid,
            coordinator_uid=ready.coordinator_uid,
            coordinator_gid=ready.coordinator_gid,
            run_id=config.run_id,
            session_id=config.session_id,
            membership_epoch=config.membership_epoch,
            rank=0,
            world_size=1,
            model_seed=config.model_seed,
            max_steps=1,
            timeout_seconds=config.timeout_seconds,
            restore_required=False,
        )
        worker = subprocess.Popen(
            [
                sys.executable,
                "-I",
                "-B",
                "-m",
                "shardlift.worker_process",
                "--session-config-hex",
                worker_config.encode().hex(),
                "--cache-directory",
                os.fspath(config.cache_directory),
                "--subset-count",
                str(config.subset_count),
                "--run-seed",
                str(config.run_seed),
            ],
            cwd=tmp_path,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            close_fds=True,
        )
        workers = (
            WorkerRosterEntry(
                rank=0,
                pid=worker.pid,
                uid=os.geteuid(),
                gid=os.getegid(),
            ),
        )
        roster = RosterLifecyclePayload(
            run_id=config.run_id,
            session_id=config.session_id,
            membership_epoch=config.membership_epoch,
            world_size=1,
            roster_sha256=coordinator_roster_sha256(
                run_id=config.run_id,
                session_id=config.session_id,
                membership_epoch=config.membership_epoch,
                world_size=1,
                workers=workers,
            ),
            workers=workers,
        )
        writer.send_lifecycle(_frame(CoordinatorLifecycleKind.ROSTER, roster))

        accepted_frame = reader.recv_lifecycle()
        assert accepted_frame.kind is CoordinatorLifecycleKind.WORKERS_ACCEPTED
        accepted = cast(WorkersAcceptedLifecyclePayload, accepted_frame.payload)
        context = ChannelEvidenceContext(ready=ready, roster=roster)
        expected_accepted = expected_accepted_worker_evidence_sha256(context)
        assert hmac.compare_digest(
            accepted.accepted_evidence_sha256,
            expected_accepted,
        )

        prepared_frame = reader.recv_lifecycle()
        assert prepared_frame.kind is CoordinatorLifecycleKind.PREPARED_RESULT
        prepared_payload = cast(Any, prepared_frame.payload)
        candidate_wire = reader.recv_blob(
            prepared_payload.candidate_bytes,
            max_bytes=MAX_COORDINATOR_CANDIDATE_BYTES,
        )
        assert hashlib.sha256(candidate_wire).hexdigest() == (prepared_payload.candidate_sha256)
        dataset = load_fashion_mnist(config.cache_directory)
        workload = FashionMNISTWorkload(
            dataset.train,
            tuple(range(config.subset_count)),
            run_seed=config.run_seed,
            model_seed=config.model_seed,
            source_commit=dataset.source_commit,
        )
        ledger = DataLedger(
            workload.sample_ids,
            run_seed=workload.run_seed,
            config_sha256=workload.config_sha256,
            dataset_sha256=workload.dataset_sha256,
        )
        candidate_expectations = PreparedCandidateExpectations(
            coordinator_pid=coordinator.pid,
            run_id=config.run_id,
            session_id=config.session_id,
            membership_epoch=config.membership_epoch,
            world_size=1,
            config_sha256=config.config_sha256,
            dataset_sha256=config.dataset_sha256,
            prior_global_step=ready.prior_global_step,
            prior_cursor=LedgerCursor(
                epoch=ready.prior_cursor_epoch,
                batch=ready.prior_cursor_batch,
            ),
            prior_logical_root=ready.prior_logical_state_sha256,
            ledger=ledger,
            registry=StateRootRegistry(model_spec=ModelSpec()),
            hyperparameters=workload.adamw,
        )
        candidate = decode_prepared_candidate(candidate_wire, candidate_expectations)
        assert candidate.global_step == 1
        writer.send_lifecycle(_go(config, prepared_payload.candidate_sha256))

        committed_frame = reader.recv_lifecycle()
        assert committed_frame.kind is CoordinatorLifecycleKind.COMMITTED
        committed = cast(CommittedLifecyclePayload, committed_frame.payload)
        assert committed.candidate_sha256 == prepared_payload.candidate_sha256

        channel_frame = reader.recv_lifecycle()
        assert channel_frame.kind is CoordinatorLifecycleKind.CHANNEL_EVIDENCE
        channel = cast(ChannelEvidenceLifecyclePayload, channel_frame.payload)
        assert channel.accepted_evidence_sha256 == expected_accepted
        channel_wire = reader.recv_blob(
            channel.channel_evidence_bytes,
            max_bytes=MAX_CHANNEL_EVIDENCE_BYTES,
        )
        decoded_channel = decode_channel_evidence(
            channel_wire,
            ChannelEvidenceExpectations(
                context=context,
                candidate_sha256=prepared_payload.candidate_sha256,
                accepted_evidence_sha256=expected_accepted,
            ),
        )
        assert decoded_channel.snapshot.cleanup_complete
        done_frame = reader.recv_lifecycle()
        assert done_frame.kind is CoordinatorLifecycleKind.DONE

        writer.close()
        writer = None
        reader.close()
        reader = None
        assert coordinator.wait(timeout=30.0) == 0
        assert worker.wait(timeout=30.0) == 0
        coordinator_stderr = cast(Any, coordinator.stderr).read()
        worker_stderr = cast(Any, worker.stderr).read()
        assert coordinator_stderr == b""
        assert worker_stderr == b""
        assert not Path(ready.socket_path).exists()
    finally:
        for endpoint in (reader, writer):
            if endpoint is not None:
                try:
                    endpoint.close()
                except BaseException:
                    pass
        for descriptor in (
            parent_to_child_read,
            parent_to_child_write,
            child_to_parent_read,
            child_to_parent_write,
        ):
            if descriptor >= 0:
                try:
                    os.close(descriptor)
                except OSError:
                    pass
        for process in (worker, coordinator):
            if process is None:
                continue
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5.0)
