from __future__ import annotations

import copy
import hashlib
import inspect
import os
import pickle
import select
import signal
import socket
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar, cast

import pytest

import shardlift.coordinator_supervisor as supervisor
import shardlift.processes as processes_module
from shardlift.coordinator_evidence import (
    ChannelEvidenceContext,
    CoordinatorChannelEvidence,
    StepChannelByteEvidence,
    expected_accepted_worker_evidence_sha256,
)
from shardlift.coordinator_io import (
    CoordinatorIOTimeoutError,
    CoordinatorPipeReader,
    CoordinatorPipeWriter,
)
from shardlift.coordinator_wire import (
    CoordinatorLifecycleError,
    CoordinatorLifecycleFrame,
    CoordinatorLifecycleKind,
    CoordinatorProcessConfig,
    CoordinatorRecoverySource,
    ReadyLifecyclePayload,
    RosterLifecyclePayload,
    WorkerRosterEntry,
    coordinator_roster_sha256,
    lifecycle_kind_sequence,
)
from shardlift.ledger import GLOBAL_BATCH_SIZE, LedgerCursor
from shardlift.model_spec import ModelSpec
from shardlift.processes import WorkerProcessSet, WorkerSpawnError, WorkerStatus
from shardlift.state_roots import StateRootRegistry
from shardlift.step_faults import (
    STEP_FAULT_EVENT_MAX_BYTES,
    StepFaultBarrier,
    encode_step_fault_event,
)
from shardlift.transport import MAX_UNIX_PATH_BYTES

RUN_ID = "a" * 64
SESSION_ID = "b" * 32
DATASET_SHA256 = "c" * 64
CONFIG_SHA256 = "d" * 64
WORKLOAD_SHA256 = "e" * 64
PRIOR_SHA256 = "f" * 64
CANDIDATE_SHA256 = "1" * 64


def _observed_flag(owner: object, name: str) -> bool:
    value = getattr(owner, name)
    assert type(value) is bool
    return value


def _config(tmp_path: Path, **changes: object) -> CoordinatorProcessConfig:
    runtime = tmp_path / "runtime"
    cache = tmp_path / "cache"
    runtime.mkdir(mode=0o700, parents=True, exist_ok=True)
    cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    values: dict[str, object] = {
        "runtime_directory": runtime,
        "cache_directory": cache,
        "supervisor_pid": os.getpid(),
        "supervisor_uid": os.geteuid(),
        "supervisor_gid": os.getegid(),
        "run_id": RUN_ID,
        "session_id": SESSION_ID,
        "membership_epoch": 7,
        "world_size": 2,
        "subset_count": GLOBAL_BATCH_SIZE,
        "run_seed": 11,
        "model_seed": 13,
        "timeout_seconds": 2.0,
        "dataset_sha256": DATASET_SHA256,
        "config_sha256": CONFIG_SHA256,
        "workload_sha256": WORKLOAD_SHA256,
        "recovery": None,
    }
    values.update(changes)
    return CoordinatorProcessConfig(**cast(Any, values))


def _roster(config: CoordinatorProcessConfig) -> RosterLifecyclePayload:
    workers = (
        WorkerRosterEntry(rank=0, pid=5_001, uid=os.geteuid(), gid=os.getegid()),
        WorkerRosterEntry(rank=1, pid=5_002, uid=os.geteuid(), gid=os.getegid()),
    )
    return RosterLifecyclePayload(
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


def _ready(
    config: CoordinatorProcessConfig,
    *,
    coordinator_pid: int = 4_001,
    socket_device: int = 20,
    socket_inode: int = 30,
) -> ReadyLifecyclePayload:
    registry = StateRootRegistry(model_spec=ModelSpec())
    return ReadyLifecyclePayload(
        coordinator_pid=coordinator_pid,
        coordinator_uid=os.geteuid(),
        coordinator_gid=os.getegid(),
        run_id=config.run_id,
        session_id=config.session_id,
        membership_epoch=config.membership_epoch,
        world_size=config.world_size,
        socket_path=os.fspath(config.runtime_directory / f"{config.session_id}.sock"),
        socket_device=socket_device,
        socket_inode=socket_inode,
        model_schema_sha256=registry.model_schema_sha256,
        prior_global_step=0,
        prior_cursor_epoch=0,
        prior_cursor_batch=0,
        prior_logical_state_sha256=PRIOR_SHA256,
        restore_required=False,
    )


def _coordinator_status(
    *,
    returncode: int,
    stderr: bytes,
) -> supervisor.CoordinatorChildStatus:
    return supervisor.CoordinatorChildStatus(
        argv=(sys.executable, "-m", "shardlift.coordinator_process"),
        pid=4_001,
        running=False,
        returncode=returncode,
        stderr=stderr,
        stderr_bytes_seen=len(stderr),
        stderr_truncated=False,
        stderr_complete=True,
        stderr_drain_error=None,
        reaped=True,
    )


def _worker_status(
    rank: int,
    *,
    returncode: int,
    stderr: bytes,
) -> WorkerStatus:
    return WorkerStatus(
        rank=rank,
        argv=(sys.executable, "-m", "shardlift.worker_process"),
        pid=5_001 + rank,
        running=False,
        returncode=returncode,
        stderr=stderr,
        stderr_bytes_seen=len(stderr),
        stderr_truncated=False,
        stderr_complete=True,
        stderr_drain_error=None,
    )


def _cleanup(
    coordinator: supervisor.CoordinatorChildStatus,
    workers: tuple[WorkerStatus, ...],
) -> supervisor.CoordinatorSupervisorCleanupEvidence:
    return supervisor.CoordinatorSupervisorCleanupEvidence(
        coordinator=coordinator,
        workers=workers,
        coordinator_input_closed=True,
        coordinator_output_closed=True,
        fault_control_closed=True,
        coordinator_pidfd_closed=True,
        worker_pidfds_closed=True,
        process_set_closed=True,
        all_reaped=True,
        runtime_empty=True,
        cleanup_errors=(),
        cleanup_errors_truncated=False,
    )


def _successful_cleanup() -> supervisor.CoordinatorSupervisorCleanupEvidence:
    return _cleanup(
        _coordinator_status(returncode=0, stderr=b""),
        (
            _worker_status(0, returncode=0, stderr=b""),
            _worker_status(1, returncode=0, stderr=b""),
        ),
    )


def _valid_step_evidence(config: CoordinatorProcessConfig) -> supervisor.CoordinatorStepEvidence:
    return supervisor.CoordinatorStepEvidence(
        trusted_ready=_ready(config),
        roster=_roster(config),
        accepted_evidence_sha256=CANDIDATE_SHA256,
        candidate_wire=b"retained candidate",
        candidate=cast(Any, SimpleNamespace(logical_root=CANDIDATE_SHA256)),
        channel_evidence_wire=b"retained channel evidence",
        channel_evidence=object.__new__(CoordinatorChannelEvidence),
        done_observed=True,
        cleanup=_successful_cleanup(),
    )


def _valid_sigkill_evidence(
    config: CoordinatorProcessConfig,
    *,
    uncertain: bool,
) -> supervisor.CoordinatorSIGKILLEvidence:
    target = supervisor.CoordinatorSIGKILLTarget(
        barrier=(
            StepFaultBarrier.WORKER_BEFORE_LOCAL_COMMIT
            if uncertain
            else StepFaultBarrier.COORDINATOR_AFTER_ALL_GRADIENT_READY
        ),
        worker_rank=0 if uncertain else None,
    )
    roster = _roster(config)
    script = supervisor._FaultScript(
        target,
        config=config,
        coordinator_pid=4_001,
        prior_step=0,
        roster=roster,
    )
    event = script._expected(
        target.barrier,
        candidate_root=CANDIDATE_SHA256 if uncertain else None,
    )
    packet = encode_step_fault_event(event)
    return supervisor.CoordinatorSIGKILLEvidence(
        target=target,
        classification=(
            supervisor.CoordinatorCommitClassification.UNCERTAIN
            if uncertain
            else supervisor.CoordinatorCommitClassification.PRECOMMIT
        ),
        trusted_ready=_ready(config),
        roster=roster,
        accepted_evidence_sha256=CANDIDATE_SHA256,
        fault_packets=(packet,),
        fault_events=(event,),
        acknowledged_events=0,
        target_pid=script.target_pid,
        target_returncode=-signal.SIGKILL,
        candidate_wire=b"retained candidate" if uncertain else None,
        candidate=(
            cast(Any, SimpleNamespace(logical_root=CANDIDATE_SHA256)) if uncertain else None
        ),
        cleanup=_successful_cleanup(),
    )


class _ProbeCoordinatorChild:
    pid = 4_001

    def __init__(self, *, returncode: int | None, signal_failures: int = 0) -> None:
        self.process = SimpleNamespace(returncode=returncode)
        self.signal_failures = signal_failures
        self.signal_calls: list[signal.Signals] = []
        self.pidfd_closed = False

    def running(self) -> bool:
        return self.process.returncode is None

    def send_cleanup_signal(self, selected_signal: signal.Signals) -> None:
        if not self.running():
            return
        self.signal_calls.append(selected_signal)
        if self.signal_failures:
            self.signal_failures -= 1
            raise RuntimeError("transient coordinator pidfd signal failure")
        self.process.returncode = -selected_signal

    def wait_until(self, _deadline: float) -> int:
        returncode = cast(int | None, self.process.returncode)
        if returncode is None:
            raise supervisor.CoordinatorSupervisorTimeoutError("probe coordinator remains live")
        return returncode

    def status(self) -> supervisor.CoordinatorChildStatus:
        returncode = cast(int | None, self.process.returncode)
        return supervisor.CoordinatorChildStatus(
            argv=(sys.executable, "-m", "shardlift.coordinator_process"),
            pid=self.pid,
            running=returncode is None,
            returncode=returncode,
            stderr=b"",
            stderr_bytes_seen=0,
            stderr_truncated=False,
            stderr_complete=returncode is not None,
            stderr_drain_error=None,
            reaped=returncode is not None,
        )

    def close_pidfd(self) -> None:
        if self.running():
            raise AssertionError("live coordinator pidfd authority was destroyed")
        self.pidfd_closed = True


class _ProbeProcessSet:
    def __init__(
        self,
        statuses: tuple[WorkerStatus, ...],
        *,
        observed_identities: tuple[tuple[int, int], ...] | None = None,
    ) -> None:
        self._statuses = statuses
        self._observed_identities = (
            tuple((status.rank, status.pid) for status in statuses)
            if observed_identities is None
            else observed_identities
        )
        self.closed = not any(status.running for status in statuses)
        self.close_calls = 0

    @property
    def statuses(self) -> tuple[WorkerStatus, ...]:
        return self._statuses

    @property
    def pids(self) -> tuple[int, ...]:
        return tuple(status.pid for status in self._statuses)

    @property
    def owned_identities(self) -> tuple[tuple[int, int], ...]:
        return tuple((status.rank, status.pid) for status in self._statuses)

    @property
    def observed_identities(self) -> tuple[tuple[int, int], ...]:
        return self._observed_identities

    @property
    def all_reaped(self) -> bool:
        return all(
            not status.running and status.returncode is not None for status in self._statuses
        )

    def status(self, rank: int) -> WorkerStatus:
        return next(status for status in self._statuses if status.rank == rank)

    def wait(self, rank: int, *, timeout_seconds: float) -> WorkerStatus:
        assert timeout_seconds > 0.0
        status = self.status(rank)
        if status.running:
            raise supervisor.CoordinatorSupervisorTimeoutError("probe worker remains live")
        return status

    def finish(self, rank: int, returncode: int) -> None:
        self._statuses = tuple(
            replace(status, running=False, returncode=returncode) if status.rank == rank else status
            for status in self._statuses
        )

    def close(self) -> tuple[WorkerStatus, ...]:
        self.close_calls += 1
        self.closed = not any(status.running for status in self._statuses)
        return self._statuses


class _ProbeWorkerPidfds:
    def __init__(
        self,
        processes: _ProbeProcessSet,
        identities: tuple[tuple[int, int], ...],
        *,
        signal_failures: int = 0,
    ) -> None:
        self.processes = processes
        self.identities = identities
        self.signal_failures = signal_failures
        self.signal_calls: list[tuple[int, signal.Signals]] = []
        self.closed = not identities
        self.close_calls = 0

    def send_cleanup_signal(
        self,
        rank: int,
        selected_signal: signal.Signals,
        _processes: object,
    ) -> None:
        status = self.processes.status(rank)
        if not status.running:
            return
        self.signal_calls.append((rank, selected_signal))
        if self.signal_failures:
            self.signal_failures -= 1
            raise RuntimeError("transient worker pidfd signal failure")
        self.processes.finish(rank, -selected_signal)

    def close(self, _log: object) -> None:
        if any(status.running for status in self.processes.statuses):
            raise AssertionError("live worker pidfd authority was destroyed")
        self.close_calls += 1
        self.closed = True


class _ProbePins:
    def __init__(self, names: tuple[tuple[str, ...], ...]) -> None:
        self._names = list(names)
        self.names_calls = 0
        self.close_calls = 0
        self.closed = False
        self.runtime = self

    def names(self) -> tuple[str, ...]:
        self.names_calls += 1
        if self.closed:
            raise AssertionError("closed runtime pin was inspected")
        if not self._names:
            raise AssertionError("unexpected runtime inspection")
        return self._names.pop(0)

    def close(self, _log: object) -> None:
        self.close_calls += 1
        self.closed = True


class _ScriptedPins:
    def __init__(self) -> None:
        self.require_calls = 0
        self.close_calls = 0
        self.closed = False

    def require_path_identities(self) -> None:
        assert not self.closed
        self.require_calls += 1

    def close(self, _log: object) -> None:
        self.close_calls += 1
        self.closed = True


class _ScriptedTranscript:
    def __init__(self) -> None:
        self.accepted_kinds: list[CoordinatorLifecycleKind] = []
        self.channel_wires: list[bytes] = []

    def accept(self, frame: Any) -> None:
        self.accepted_kinds.append(cast(CoordinatorLifecycleKind, frame.kind))

    def retain_channel_evidence(self, wire: bytes) -> None:
        self.channel_wires.append(wire)


class _ScriptedChild:
    pid = 4_001

    def __init__(self) -> None:
        self.sigkill_calls = 0

    def deliberate_sigkill(self) -> None:
        self.sigkill_calls += 1


class _ScriptedFaultControl:
    def __init__(self) -> None:
        self.acknowledged_packets: list[bytes] = []
        self.eof_calls = 0

    def acknowledge(self, packet: bytes) -> None:
        self.acknowledged_packets.append(packet)

    def require_eof(self, *, deadline: float) -> None:
        assert deadline > 0.0
        self.eof_calls += 1


class _ScriptedWorkerPidfds:
    def __init__(self) -> None:
        self.sigkill_calls: list[tuple[int, object]] = []

    def deliberate_sigkill(self, rank: int, processes: object) -> None:
        self.sigkill_calls.append((rank, processes))


class _ScriptedResources:
    def __init__(
        self,
        config: CoordinatorProcessConfig,
        pins: _ScriptedPins,
        cleanup: supervisor.CoordinatorSupervisorCleanupEvidence,
    ) -> None:
        self.config = config
        self.pins = pins
        self.processes = object()
        self.worker_pidfds = _ScriptedWorkerPidfds()
        self.child: _ScriptedChild | None = _ScriptedChild()
        self.reader: object | None = object()
        self.writer: object | None = object()
        self.fault_control: _ScriptedFaultControl | None = _ScriptedFaultControl()
        self.cleanup_evidence = cleanup
        self.cleanup_calls: list[float] = []
        self.lifecycle_eof_calls = 0
        self.natural_wait_calls = 0

    def cleanup(self, *, deadline: float) -> supervisor.CoordinatorSupervisorCleanupEvidence:
        assert deadline > 0.0
        self.cleanup_calls.append(deadline)
        return self.cleanup_evidence


@dataclass(slots=True)
class _ScriptedSupervision:
    config: CoordinatorProcessConfig
    pins: _ScriptedPins
    resources: _ScriptedResources
    ready: ReadyLifecyclePayload
    roster: RosterLifecyclePayload
    context: ChannelEvidenceContext
    accepted_digest: str
    transcript: _ScriptedTranscript
    candidate_wire: bytes
    candidate: Any
    candidate_digest: str
    evidence_wire: bytes
    channel_evidence: CoordinatorChannelEvidence
    frames: dict[str, SimpleNamespace]


def _scripted_fault_cleanup(
    target: supervisor.CoordinatorSIGKILLTarget,
) -> supervisor.CoordinatorSupervisorCleanupEvidence:
    if target.worker_rank is None:
        coordinator = _coordinator_status(returncode=-signal.SIGKILL, stderr=b"")
        workers = tuple(
            _worker_status(
                rank,
                returncode=1,
                stderr=supervisor._WORKER_FAILURE_STDERR,
            )
            for rank in range(2)
        )
    else:
        coordinator = _coordinator_status(
            returncode=1,
            stderr=supervisor._COORDINATOR_FAILURE_STDERR,
        )
        workers = tuple(
            _worker_status(
                rank,
                returncode=-signal.SIGKILL if rank == target.worker_rank else 1,
                stderr=b"" if rank == target.worker_rank else supervisor._WORKER_FAILURE_STDERR,
            )
            for rank in range(2)
        )
    return _cleanup(coordinator, workers)


def _install_scripted_supervision(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    cleanup: supervisor.CoordinatorSupervisorCleanupEvidence,
) -> _ScriptedSupervision:
    config = _config(tmp_path)
    identity = supervisor._ParentIdentity(os.getpid(), os.geteuid(), os.getegid())
    pins = _ScriptedPins()
    ready = _ready(config)
    roster = _roster(config)
    context = ChannelEvidenceContext(ready=ready, roster=roster)
    accepted_digest = expected_accepted_worker_evidence_sha256(context)
    transcript = _ScriptedTranscript()
    candidate_wire = b"scripted retained candidate"
    candidate = SimpleNamespace(logical_root=CANDIDATE_SHA256)
    candidate_digest = CANDIDATE_SHA256
    evidence_wire = b"scripted retained channel evidence"
    channel_evidence = _channel_gate_evidence()
    frames = {
        "receiving COMMITTED": SimpleNamespace(
            kind=CoordinatorLifecycleKind.COMMITTED,
            payload=None,
        ),
        "receiving CHANNEL_EVIDENCE": SimpleNamespace(
            kind=CoordinatorLifecycleKind.CHANNEL_EVIDENCE,
            payload=SimpleNamespace(channel_evidence_bytes=len(evidence_wire)),
        ),
        "receiving DONE": SimpleNamespace(
            kind=CoordinatorLifecycleKind.DONE,
            payload=None,
        ),
    }
    resources = _ScriptedResources(config, pins, cleanup)
    harness = _ScriptedSupervision(
        config=config,
        pins=pins,
        resources=resources,
        ready=ready,
        roster=roster,
        context=context,
        accepted_digest=accepted_digest,
        transcript=transcript,
        candidate_wire=candidate_wire,
        candidate=candidate,
        candidate_digest=candidate_digest,
        evidence_wire=evidence_wire,
        channel_evidence=channel_evidence,
        frames=frames,
    )

    def validate_entrypoint(
        _config: CoordinatorProcessConfig,
        *,
        target: supervisor.CoordinatorSIGKILLTarget | None,
        executable: str,
        supervisor_timeout_seconds: float | int | None,
    ) -> tuple[supervisor._ParentIdentity, float, Any]:
        del target, executable, supervisor_timeout_seconds
        return identity, 2.0, object()

    def launch_session(*_args: object, **_kwargs: object) -> _ScriptedResources:
        return resources

    def trusted_ready(
        *_args: object,
        **_kwargs: object,
    ) -> tuple[ReadyLifecyclePayload, _ScriptedTranscript]:
        return ready, transcript

    def launch_workers(*_args: object, **_kwargs: object) -> RosterLifecyclePayload:
        return roster

    def accept_workers(
        *_args: object,
        **_kwargs: object,
    ) -> tuple[ChannelEvidenceContext, str]:
        return context, accepted_digest

    def receive_candidate(*_args: object, **_kwargs: object) -> tuple[bytes, Any, str]:
        return candidate_wire, candidate, candidate_digest

    def send_commit_go(
        _resources: object,
        _transcript: object,
        latch: supervisor._CertaintyLatch,
        *,
        candidate_sha256: str,
        deadline: float,
    ) -> None:
        assert candidate_sha256 == candidate_digest
        assert deadline > 0.0
        latch.begin_go_send()

    def receive_lifecycle(
        _reader: object,
        *,
        deadline: float,
        operation: str,
    ) -> Any:
        assert deadline > 0.0
        return frames[operation]

    def receive_blob(
        _reader: object,
        length: int,
        *,
        max_bytes: int,
        deadline: float,
        operation: str,
    ) -> bytes:
        assert length == len(evidence_wire)
        assert 0 < length <= max_bytes
        assert deadline > 0.0
        assert operation == "retaining channel evidence"
        return evidence_wire

    def decode_evidence(_wire: bytes, _expectations: object) -> CoordinatorChannelEvidence:
        assert _wire == evidence_wire
        return channel_evidence

    def require_lifecycle_eof(actual: object, *, deadline: float) -> None:
        assert actual is resources
        assert deadline > 0.0
        resources.lifecycle_eof_calls += 1

    def wait_all_naturally(actual: object, *, deadline: float) -> None:
        assert actual is resources
        assert deadline > 0.0
        resources.natural_wait_calls += 1

    monkeypatch.setattr(supervisor, "_validate_entrypoint", validate_entrypoint)
    monkeypatch.setattr(supervisor, "_pin_inputs", lambda _config: pins)
    monkeypatch.setattr(
        supervisor,
        "_build_parent_authority",
        lambda _config: SimpleNamespace(prior_global_step=0),
    )
    monkeypatch.setattr(supervisor, "_require_parent_identity", lambda *_args: None)
    monkeypatch.setattr(supervisor, "_launch_session", launch_session)
    monkeypatch.setattr(supervisor, "_trusted_ready", trusted_ready)
    monkeypatch.setattr(supervisor, "_launch_workers", launch_workers)
    monkeypatch.setattr(supervisor, "_send_roster_and_accept_workers", accept_workers)
    monkeypatch.setattr(supervisor, "_receive_candidate", receive_candidate)
    monkeypatch.setattr(supervisor, "_send_commit_go", send_commit_go)
    monkeypatch.setattr(supervisor, "_recv_lifecycle", receive_lifecycle)
    monkeypatch.setattr(supervisor, "_recv_blob", receive_blob)
    monkeypatch.setattr(supervisor, "decode_channel_evidence", decode_evidence)
    monkeypatch.setattr(supervisor, "_require_lifecycle_eof", require_lifecycle_eof)
    monkeypatch.setattr(supervisor, "_wait_all_naturally", wait_all_naturally)
    return harness


@pytest.mark.parametrize(
    ("barrier", "rank"),
    (
        (StepFaultBarrier.WORKER_BEFORE_LOCAL_COMMIT, None),
        (StepFaultBarrier.WORKER_AFTER_LOCAL_COMMIT_BEFORE_ACK, None),
        (StepFaultBarrier.COORDINATOR_AFTER_ALL_GRADIENT_READY, 0),
        (StepFaultBarrier.COORDINATOR_AFTER_COMMIT_ACKS, 0),
    ),
)
def test_sigkill_target_rejects_role_rank_mismatch(
    barrier: StepFaultBarrier,
    rank: int | None,
) -> None:
    with pytest.raises(supervisor.CoordinatorSupervisorValidationError):
        supervisor.CoordinatorSIGKILLTarget(barrier=barrier, worker_rank=rank)


@pytest.mark.parametrize("case", ("digest", "timeout-type", "timeout-range", "timeout-overflow"))
def test_supervisor_scalar_validators_reject_noncanonical_values(case: str) -> None:
    with pytest.raises(supervisor.CoordinatorSupervisorValidationError):
        if case == "digest":
            supervisor._digest("A" * 64, name="probe digest")
        elif case == "timeout-type":
            supervisor._timeout(True)
        elif case == "timeout-range":
            supervisor._timeout(0.0)
        elif case == "timeout-overflow":
            supervisor._timeout(10**10_000)
        else:
            raise AssertionError(f"unhandled case: {case}")


def test_sigkill_target_rejects_inexact_target_and_barrier() -> None:
    class DerivedTarget(supervisor.CoordinatorSIGKILLTarget):
        pass

    with pytest.raises(supervisor.CoordinatorSupervisorValidationError, match="exact"):
        DerivedTarget(barrier=StepFaultBarrier.COORDINATOR_AFTER_ALL_GRADIENT_READY)
    with pytest.raises(supervisor.CoordinatorSupervisorValidationError, match="barrier"):
        supervisor.CoordinatorSIGKILLTarget(barrier=cast(Any, "not-a-barrier"))


@pytest.mark.parametrize(
    ("case", "match"),
    (
        ("subclass", "exact type"),
        ("argv-list", "argv"),
        ("argv-empty", "argv"),
        ("argv-empty-member", "argv"),
        ("pid", "coordinator pid"),
        ("running", "running"),
        ("returncode", "returncode"),
        ("stderr", "stderr must"),
        ("negative-count", "stderr_bytes_seen"),
        ("short-count", "cannot be smaller"),
        ("truncated-flag", "flags"),
        ("complete-flag", "flags"),
        ("drain-error", "stderr_drain_error"),
        ("reaped-flag", "reaped"),
        ("reaped-running", "final return code"),
        ("reaped-without-returncode", "final return code"),
    ),
)
def test_coordinator_child_status_rejects_each_invalid_schema_boundary(
    case: str,
    match: str,
) -> None:
    valid = _coordinator_status(returncode=0, stderr=b"")
    if case == "subclass":

        class DerivedStatus(supervisor.CoordinatorChildStatus):
            pass

        with pytest.raises(supervisor.CoordinatorSupervisorValidationError, match=match):
            DerivedStatus(
                argv=valid.argv,
                pid=valid.pid,
                running=valid.running,
                returncode=valid.returncode,
                stderr=valid.stderr,
                stderr_bytes_seen=valid.stderr_bytes_seen,
                stderr_truncated=valid.stderr_truncated,
                stderr_complete=valid.stderr_complete,
                stderr_drain_error=valid.stderr_drain_error,
                reaped=valid.reaped,
            )
        return
    changes = cast(
        dict[str, object],
        {
            "argv-list": {"argv": list(valid.argv)},
            "argv-empty": {"argv": ()},
            "argv-empty-member": {"argv": ("",)},
            "pid": {"pid": 0},
            "running": {"running": 1},
            "returncode": {"returncode": "0"},
            "stderr": {"stderr": bytearray()},
            "negative-count": {"stderr_bytes_seen": -1},
            "short-count": {"stderr": b"x"},
            "truncated-flag": {"stderr_truncated": 1},
            "complete-flag": {"stderr_complete": 1},
            "drain-error": {"stderr_drain_error": 1},
            "reaped-flag": {"reaped": 1},
            "reaped-running": {"running": True},
            "reaped-without-returncode": {"returncode": None},
        }[case],
    )
    with pytest.raises(supervisor.CoordinatorSupervisorValidationError, match=match):
        replace(valid, **cast(Any, changes))


@pytest.mark.parametrize(
    ("case", "match"),
    (
        ("subclass", "exact type"),
        ("coordinator", "coordinator status"),
        ("workers-container", "WorkerStatus tuple"),
        ("workers-member", "WorkerStatus tuple"),
        ("boolean", "exact boolean"),
        ("errors-container", "bounded exact tuple"),
        ("too-many-errors", "bounded exact tuple"),
        ("error-type", "error text"),
        ("empty-error", "error text"),
        ("long-error", "error text"),
        ("truncated-budget", "fill their record budget"),
    ),
)
def test_cleanup_evidence_rejects_each_invalid_schema_boundary(
    case: str,
    match: str,
) -> None:
    valid = _successful_cleanup()
    if case == "subclass":

        class DerivedCleanup(supervisor.CoordinatorSupervisorCleanupEvidence):
            pass

        with pytest.raises(supervisor.CoordinatorSupervisorValidationError, match=match):
            DerivedCleanup(
                coordinator=valid.coordinator,
                workers=valid.workers,
                coordinator_input_closed=valid.coordinator_input_closed,
                coordinator_output_closed=valid.coordinator_output_closed,
                fault_control_closed=valid.fault_control_closed,
                coordinator_pidfd_closed=valid.coordinator_pidfd_closed,
                worker_pidfds_closed=valid.worker_pidfds_closed,
                process_set_closed=valid.process_set_closed,
                all_reaped=valid.all_reaped,
                runtime_empty=valid.runtime_empty,
                cleanup_errors=valid.cleanup_errors,
                cleanup_errors_truncated=valid.cleanup_errors_truncated,
            )
        return
    changes = cast(
        dict[str, object],
        {
            "coordinator": {"coordinator": object()},
            "workers-container": {"workers": list(valid.workers)},
            "workers-member": {"workers": (object(),)},
            "boolean": {"runtime_empty": 1},
            "errors-container": {"cleanup_errors": []},
            "too-many-errors": {
                "cleanup_errors": ("error",) * (supervisor._MAX_CLEANUP_ERRORS + 1)
            },
            "error-type": {"cleanup_errors": (1,)},
            "empty-error": {"cleanup_errors": ("",)},
            "long-error": {
                "cleanup_errors": ("x" * (supervisor._MAX_CLEANUP_ERROR_CHARACTERS + 1),)
            },
            "truncated-budget": {
                "cleanup_errors": ("error",),
                "cleanup_errors_truncated": True,
            },
        }[case],
    )
    with pytest.raises(supervisor.CoordinatorSupervisorValidationError, match=match):
        replace(valid, **cast(Any, changes))


@pytest.mark.parametrize(
    ("case", "match"),
    (
        ("subclass", "exact type"),
        ("ready", "READY"),
        ("roster", "roster"),
        ("accepted-digest", "lowercase hexadecimal"),
        ("candidate-wire", "candidate wire"),
        ("channel-wire", "channel evidence wire"),
        ("channel-evidence", "decoded type"),
        ("done", "requires DONE"),
        ("cleanup-type", "complete parent cleanup"),
        ("cleanup-incomplete", "complete parent cleanup"),
    ),
)
def test_step_evidence_rejects_each_invalid_schema_boundary(
    tmp_path: Path,
    case: str,
    match: str,
) -> None:
    valid = _valid_step_evidence(_config(tmp_path))
    if case == "subclass":

        class DerivedEvidence(supervisor.CoordinatorStepEvidence):
            pass

        with pytest.raises(supervisor.CoordinatorSupervisorValidationError, match=match):
            DerivedEvidence(
                trusted_ready=valid.trusted_ready,
                roster=valid.roster,
                accepted_evidence_sha256=valid.accepted_evidence_sha256,
                candidate_wire=valid.candidate_wire,
                candidate=valid.candidate,
                channel_evidence_wire=valid.channel_evidence_wire,
                channel_evidence=valid.channel_evidence,
                done_observed=valid.done_observed,
                cleanup=valid.cleanup,
            )
        return
    changes = cast(
        dict[str, object],
        {
            "ready": {"trusted_ready": object()},
            "roster": {"roster": object()},
            "accepted-digest": {"accepted_evidence_sha256": "A" * 64},
            "candidate-wire": {"candidate_wire": b""},
            "channel-wire": {"channel_evidence_wire": b""},
            "channel-evidence": {"channel_evidence": SimpleNamespace()},
            "done": {"done_observed": False},
            "cleanup-type": {"cleanup": object()},
            "cleanup-incomplete": {
                "cleanup": replace(valid.cleanup, coordinator_input_closed=False)
            },
        }[case],
    )
    with pytest.raises(supervisor.CoordinatorSupervisorValidationError, match=match):
        replace(valid, **cast(Any, changes))


@pytest.mark.parametrize(
    ("case", "match"),
    (
        ("subclass", "exact type"),
        ("target", "target is invalid"),
        ("classification-type", "classification is invalid"),
        ("classification-mismatch", "differs from its exact fault barrier"),
        ("ready", "trusted READY"),
        ("roster", "roster is invalid"),
        ("accepted-digest", "lowercase hexadecimal"),
        ("packet-container", "transcript is incomplete"),
        ("event-container", "transcript is incomplete"),
        ("empty-transcript", "transcript is incomplete"),
        ("length-mismatch", "transcript is incomplete"),
        ("empty-packet", "transcript is incomplete"),
        ("event-type", "transcript is incomplete"),
        ("packet-mismatch", "canonical decoded event"),
        ("ack-count", "sole unacknowledged"),
        ("target-pid", "target_pid"),
        ("returncode", "prove SIGKILL"),
        ("candidate-wire-only", "present together"),
        ("candidate-only", "present together"),
        ("uncertain-empty-wire", "requires the retained candidate"),
        ("precommit-candidate", "must precede candidate retention"),
        ("cleanup-type", "complete parent cleanup"),
        ("cleanup-incomplete", "complete parent cleanup"),
    ),
)
def test_sigkill_evidence_rejects_each_invalid_schema_boundary(
    tmp_path: Path,
    case: str,
    match: str,
) -> None:
    config = _config(tmp_path)
    valid = _valid_sigkill_evidence(config, uncertain=False)
    uncertain = _valid_sigkill_evidence(config, uncertain=True)
    if case == "subclass":

        class DerivedEvidence(supervisor.CoordinatorSIGKILLEvidence):
            pass

        with pytest.raises(supervisor.CoordinatorSupervisorValidationError, match=match):
            DerivedEvidence(
                target=valid.target,
                classification=valid.classification,
                trusted_ready=valid.trusted_ready,
                roster=valid.roster,
                accepted_evidence_sha256=valid.accepted_evidence_sha256,
                fault_packets=valid.fault_packets,
                fault_events=valid.fault_events,
                acknowledged_events=valid.acknowledged_events,
                target_pid=valid.target_pid,
                target_returncode=valid.target_returncode,
                candidate_wire=valid.candidate_wire,
                candidate=valid.candidate,
                cleanup=valid.cleanup,
            )
        return
    base = uncertain if case == "uncertain-empty-wire" else valid
    changes = cast(
        dict[str, object],
        {
            "target": {"target": object()},
            "classification-type": {"classification": object()},
            "classification-mismatch": {
                "classification": supervisor.CoordinatorCommitClassification.UNCERTAIN
            },
            "ready": {"trusted_ready": object()},
            "roster": {"roster": object()},
            "accepted-digest": {"accepted_evidence_sha256": "A" * 64},
            "packet-container": {"fault_packets": list(valid.fault_packets)},
            "event-container": {"fault_events": list(valid.fault_events)},
            "empty-transcript": {"fault_packets": (), "fault_events": ()},
            "length-mismatch": {"fault_events": valid.fault_events * 2},
            "empty-packet": {"fault_packets": (b"",)},
            "event-type": {"fault_events": (object(),)},
            "packet-mismatch": {"fault_packets": (b"not canonical",)},
            "ack-count": {"acknowledged_events": 1},
            "target-pid": {"target_pid": 0},
            "returncode": {"target_returncode": 1},
            "candidate-wire-only": {"candidate_wire": b"candidate"},
            "candidate-only": {"candidate": object()},
            "uncertain-empty-wire": {"candidate_wire": b""},
            "precommit-candidate": {
                "candidate_wire": b"candidate",
                "candidate": object(),
            },
            "cleanup-type": {"cleanup": object()},
            "cleanup-incomplete": {
                "cleanup": replace(valid.cleanup, coordinator_input_closed=False)
            },
        }[case],
    )
    with pytest.raises(supervisor.CoordinatorSupervisorValidationError, match=match):
        replace(base, **cast(Any, changes))


def test_move_only_raw_descriptor_transfer_is_linear() -> None:
    read_owner, write_owner = supervisor._new_pipe()
    try:
        assert read_owner.fileno() >= 3
        assert write_owner.fileno() >= 3
        assert not os.get_inheritable(read_owner.fileno())
        with pytest.raises(TypeError):
            copy.copy(read_owner)
        with pytest.raises(TypeError):
            copy.deepcopy(read_owner)
        with pytest.raises(TypeError):
            pickle.dumps(read_owner)

        transferred = read_owner.take()
        assert read_owner.closed
        read_owner.close()
        os.fstat(transferred)
        os.close(transferred)

        closed_fd = write_owner.fileno()
        write_owner.close()
        assert write_owner.closed
        with pytest.raises(OSError):
            os.fstat(closed_fd)
    finally:
        read_owner.close()
        write_owner.close()


@pytest.mark.parametrize("invalid", (-1, True, 1.5))
def test_owned_raw_fd_rejects_non_descriptor_values(invalid: object) -> None:
    with pytest.raises(supervisor.CoordinatorSupervisorValidationError, match="descriptor"):
        supervisor._OwnedRawFD(cast(Any, invalid))


def test_owned_raw_fd_rejects_access_after_transfer() -> None:
    read_fd, write_fd = os.pipe()
    owner = supervisor._OwnedRawFD(read_fd)
    transferred = owner.take()
    try:
        assert transferred == read_fd
        assert owner.closed
        with pytest.raises(supervisor.CoordinatorSupervisorCleanupError, match="closed"):
            owner.fileno()
    finally:
        os.close(transferred)
        os.close(write_fd)


@pytest.mark.parametrize("active_primary", (False, True))
def test_owned_raw_fd_context_close_failure_preserves_primary_exception(
    monkeypatch: pytest.MonkeyPatch,
    active_primary: bool,
) -> None:
    read_fd, write_fd = os.pipe()
    owner = supervisor._OwnedRawFD(read_fd)
    original_close = os.close
    primary = ValueError("primary body failure")

    def fail_selected_close(file_descriptor: int) -> None:
        if file_descriptor == read_fd:
            raise OSError("injected descriptor close failure")
        original_close(file_descriptor)

    try:
        with monkeypatch.context() as scoped:
            scoped.setattr(os, "close", fail_selected_close)
            if active_primary:
                with pytest.raises(ValueError) as captured:
                    with owner:
                        raise primary
                assert captured.value is primary
            else:
                with pytest.raises(
                    supervisor.CoordinatorSupervisorCleanupError,
                    match="parent-owned raw descriptor",
                ):
                    with owner:
                        pass
        assert owner.closed
    finally:
        original_close(read_fd)
        original_close(write_fd)


def test_cleanup_log_bounds_errors_and_preserves_first_interruption() -> None:
    log = supervisor._CleanupLog()
    for index in range(supervisor._MAX_CLEANUP_ERRORS):
        log.record(f"cleanup {index}", RuntimeError(f"failure {index}"))
    assert len(log.errors) == supervisor._MAX_CLEANUP_ERRORS
    assert _observed_flag(log, "truncated") is False

    log.record("overflow", RuntimeError("not retained"))
    assert len(log.errors) == supervisor._MAX_CLEANUP_ERRORS
    assert _observed_flag(log, "truncated") is True

    first = KeyboardInterrupt("first interruption")
    interruption_log = supervisor._CleanupLog()
    interruption_log.record("first", first)
    interruption_log.record("second", SystemExit(19))
    assert interruption_log.interruption is first

    extended = supervisor._CleanupLog()
    incoming = tuple(
        f"prior cleanup {index}" for index in range(supervisor._MAX_CLEANUP_ERRORS + 1)
    )
    extended.extend(incoming, truncated=False)
    assert extended.errors == list(incoming[: supervisor._MAX_CLEANUP_ERRORS])
    assert extended.truncated

    inherited_truncation = supervisor._CleanupLog()
    inherited_truncation.extend((), truncated=True)
    assert inherited_truncation.truncated


@pytest.mark.parametrize("invalid_limit", (0, -1, True))
def test_bounded_stderr_drain_rejects_invalid_limit(invalid_limit: object) -> None:
    pipe = SimpleNamespace(close=lambda: None)
    with pytest.raises(supervisor.CoordinatorSupervisorValidationError, match="limit"):
        supervisor._BoundedStderrDrain(
            cast(Any, pipe),
            limit=cast(Any, invalid_limit),
            name="invalid-drain",
        )


def test_bounded_stderr_drain_counts_all_bytes_but_retains_only_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class ImmediateThread:
        def __init__(self, *, target: Any, name: str, daemon: bool) -> None:
            del name
            assert daemon
            self._target = target

        def start(self) -> None:
            self._target()

        def join(self, _timeout: float) -> None:
            return None

        def is_alive(self) -> bool:
            return False

    class ProbePipe:
        def __init__(self) -> None:
            self.close_calls = 0

        def fileno(self) -> int:
            return 91_001

        def close(self) -> None:
            self.close_calls += 1

    scripted_reads: list[bytes | BaseException] = [
        InterruptedError(),
        b"abcd",
        b"ef",
        b"",
    ]

    def scripted_read(file_descriptor: int, maximum: int) -> bytes:
        assert file_descriptor == 91_001
        assert maximum == supervisor._STDERR_READ_BYTES
        item = scripted_reads.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item

    pipe = ProbePipe()
    with monkeypatch.context() as scoped:
        scoped.setattr(threading, "Thread", ImmediateThread)
        scoped.setattr(os, "read", scripted_read)
        drain = supervisor._BoundedStderrDrain(
            cast(Any, pipe),
            limit=4,
            name="bounded-probe",
        )
    assert drain.join_until(time.monotonic())
    assert drain.snapshot() == (b"abcd", 6, True, True, None)
    assert not scripted_reads
    assert pipe.close_calls == 1


@pytest.mark.parametrize(
    ("case", "expected_error"),
    (
        ("read", "OSError"),
        ("close", "RuntimeError"),
        ("read-and-close", "OSError"),
    ),
)
def test_bounded_stderr_drain_records_first_io_failure(
    monkeypatch: pytest.MonkeyPatch,
    case: str,
    expected_error: str,
) -> None:
    class ImmediateThread:
        def __init__(self, *, target: Any, name: str, daemon: bool) -> None:
            del name
            assert daemon
            self._target = target

        def start(self) -> None:
            self._target()

        def join(self, _timeout: float) -> None:
            return None

        def is_alive(self) -> bool:
            return False

    class ProbePipe:
        def __init__(self) -> None:
            self.close_calls = 0

        def fileno(self) -> int:
            return 91_002

        def close(self) -> None:
            self.close_calls += 1
            if case in ("close", "read-and-close"):
                raise RuntimeError("injected pipe close failure")

    def scripted_read(file_descriptor: int, _maximum: int) -> bytes:
        assert file_descriptor == 91_002
        if case in ("read", "read-and-close"):
            raise OSError("injected stderr read failure")
        return b""

    pipe = ProbePipe()
    with monkeypatch.context() as scoped:
        scoped.setattr(threading, "Thread", ImmediateThread)
        scoped.setattr(os, "read", scripted_read)
        drain = supervisor._BoundedStderrDrain(
            cast(Any, pipe),
            limit=4,
            name="failing-probe",
        )
    assert drain.snapshot() == (b"", 0, True, True, expected_error)
    assert pipe.close_calls == 1


def test_bounded_stderr_drain_closes_pipe_when_thread_start_is_interrupted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    interruption = KeyboardInterrupt("injected thread start interruption")

    class StartInterruptedThread:
        def __init__(self, *, target: Any, name: str, daemon: bool) -> None:
            del target, name
            assert daemon

        def start(self) -> None:
            raise interruption

    class ProbePipe:
        def __init__(self) -> None:
            self.close_calls = 0

        def close(self) -> None:
            self.close_calls += 1

    pipe = ProbePipe()
    monkeypatch.setattr(threading, "Thread", StartInterruptedThread)
    with pytest.raises(KeyboardInterrupt) as captured:
        supervisor._BoundedStderrDrain(cast(Any, pipe), limit=4, name="start-failure")
    assert captured.value is interruption
    assert pipe.close_calls == 1


def test_relocate_descriptor_consumes_input_when_cloexec_configuration_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    read_fd, write_fd = os.pipe()
    assert read_fd >= 3
    original = os.set_inheritable

    def fail_target(file_descriptor: int, inheritable: bool) -> None:
        if file_descriptor == read_fd:
            raise OSError("adversarial CLOEXEC failure")
        original(file_descriptor, inheritable)

    monkeypatch.setattr(os, "set_inheritable", fail_target)
    try:
        with pytest.raises(OSError, match="adversarial CLOEXEC failure"):
            supervisor._relocate_descriptor(read_fd)
        with pytest.raises(OSError):
            os.fstat(read_fd)
    finally:
        os.close(write_fd)


def test_relocate_descriptor_closes_duplicate_when_low_fd_close_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import fcntl

    original_close = os.close
    original_fcntl = fcntl.fcntl
    saved_stdin = os.dup(0)
    write_fd: int | None = None
    relocated: list[int] = []
    try:
        original_close(0)
        read_fd, write_fd = os.pipe()
        assert read_fd == 0
        injected = False

        def record_duplicate(file_descriptor: int, command: int, argument: int) -> int:
            result = original_fcntl(file_descriptor, command, argument)
            relocated.append(result)
            return result

        def fail_original_close(file_descriptor: int) -> None:
            nonlocal injected
            if file_descriptor == read_fd and not injected:
                injected = True
                original_close(file_descriptor)
                raise OSError("adversarial original close failure")
            original_close(file_descriptor)

        with monkeypatch.context() as scoped:
            scoped.setattr(fcntl, "fcntl", record_duplicate)
            scoped.setattr(os, "close", fail_original_close)
            with pytest.raises(OSError, match="adversarial original close failure"):
                supervisor._relocate_descriptor(read_fd)
        assert relocated
        with pytest.raises(OSError):
            os.fstat(relocated[0])
    finally:
        os.dup2(saved_stdin, 0)
        original_close(saved_stdin)
        if write_fd is not None:
            original_close(write_fd)


def test_fault_control_pair_closes_detached_child_fd_on_parent_owner_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    relocated: list[int] = []
    original_relocate = supervisor._relocate_descriptor

    def record_relocation(file_descriptor: int) -> int:
        result = original_relocate(file_descriptor)
        relocated.append(result)
        return result

    def fail_parent_owner(_endpoint: socket.socket) -> Any:
        raise RuntimeError("adversarial parent owner failure")

    monkeypatch.setattr(supervisor, "_relocate_descriptor", record_relocation)
    monkeypatch.setattr(supervisor, "_ParentFaultControl", fail_parent_owner)
    with pytest.raises(RuntimeError, match="adversarial parent owner failure"):
        supervisor._new_fault_control_pair()
    assert len(relocated) == 1
    with pytest.raises(OSError):
        os.fstat(relocated[0])


def test_certainty_latch_has_only_monotonic_boundaries() -> None:
    latch = supervisor._CertaintyLatch()
    assert str(latch.classification.value) == "precommit"
    with pytest.raises(supervisor.CoordinatorSupervisorProtocolError):
        latch.accept_committed()

    latch.begin_go_send()
    assert str(latch.classification.value) == "uncertain"
    with pytest.raises(supervisor.CoordinatorSupervisorProtocolError):
        latch.begin_go_send()

    latch.accept_committed()
    assert str(latch.classification.value) == "postcommit"
    with pytest.raises(supervisor.CoordinatorSupervisorProtocolError):
        latch.accept_committed()


def test_shared_deadline_narrows_a_blocking_pipe_operation() -> None:
    read_owner, write_owner = supervisor._new_pipe()
    reader = CoordinatorPipeReader.adopt(read_owner.take(), timeout_seconds=2.0)
    started = time.monotonic()
    try:
        with pytest.raises(CoordinatorIOTimeoutError):
            supervisor._recv_lifecycle(
                reader,
                deadline=started + 0.05,
                operation="adversarial stalled read",
            )
        elapsed = time.monotonic() - started
        assert 0.02 <= elapsed < 0.5
        assert reader.closed
    finally:
        reader.close()
        write_owner.close()


def test_direct_launch_source_has_no_raw_pid_signal_fallback() -> None:
    source = inspect.getsource(supervisor._DirectCoordinatorChild.launch)
    assert ".kill(" not in source
    assert "os.kill" not in source
    assert "pidfd_send_signal" in source


@pytest.mark.parametrize("failure_point", ("cloexec", "relocation"))
def test_direct_launch_pidfd_setup_failure_exactly_kills_and_reaps_child(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure_point: str,
) -> None:
    primary = OSError(f"injected pidfd {failure_point} failure")
    original_pidfd_open = os.pidfd_open
    original_set_inheritable = os.set_inheritable
    original_popen = subprocess.Popen
    opened_pidfds: list[int] = []
    spawned: list[subprocess.Popen[bytes]] = []

    def deterministic_argv(*_args: object, **_kwargs: object) -> tuple[str, ...]:
        return (sys.executable, "-I", "-c", "import time; time.sleep(60)")

    def recording_pidfd_open(pid: int, flags: int) -> int:
        descriptor = original_pidfd_open(pid, flags)
        opened_pidfds.append(descriptor)
        return descriptor

    def recording_popen(*args: Any, **kwargs: Any) -> subprocess.Popen[bytes]:
        process: subprocess.Popen[bytes] = cast(Any, original_popen(*args, **kwargs))
        spawned.append(process)
        return process

    def maybe_fail_cloexec(file_descriptor: int, inheritable: bool) -> None:
        if failure_point == "cloexec" and opened_pidfds and file_descriptor == opened_pidfds[-1]:
            raise primary
        original_set_inheritable(file_descriptor, inheritable)

    def fail_relocation(file_descriptor: int) -> int:
        os.close(file_descriptor)
        raise primary

    input_fd = os.open(os.devnull, os.O_RDONLY | os.O_CLOEXEC)
    output_fd = os.open(os.devnull, os.O_WRONLY | os.O_CLOEXEC)
    monkeypatch.setattr(supervisor, "coordinator_argv", deterministic_argv)
    monkeypatch.setattr(os, "pidfd_open", recording_pidfd_open)
    monkeypatch.setattr(os, "set_inheritable", maybe_fail_cloexec)
    monkeypatch.setattr(subprocess, "Popen", recording_popen)
    if failure_point == "relocation":
        monkeypatch.setattr(supervisor, "_relocate_descriptor", fail_relocation)
    try:
        with pytest.raises(OSError) as captured:
            supervisor._DirectCoordinatorChild.launch(
                _config(tmp_path),
                child_input_fd=input_fd,
                child_output_fd=output_fd,
                step_fault_fd=None,
                executable=sys.executable,
            )
        assert captured.value is primary
        assert len(spawned) == 1
        process = spawned[0]
        assert process.wait(timeout=2.0) == -signal.SIGKILL
        assert process.poll() == -signal.SIGKILL
        assert process.stderr is not None and process.stderr.closed
        assert len(opened_pidfds) == 1
        with pytest.raises(OSError):
            os.fstat(opened_pidfds[0])
    finally:
        for process in spawned:
            if process.poll() is None:
                process.kill()
                process.wait(timeout=2.0)
        os.close(input_fd)
        os.close(output_fd)


@pytest.mark.parametrize("authority_mode", ("persistent_signal", "no_authority"))
def test_direct_launch_rollback_waits_and_transfers_deferred_ownership(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    authority_mode: str,
) -> None:
    primary = LookupError(f"injected {authority_mode} launch failure")

    class ProbeStderr:
        def __init__(self) -> None:
            self.closed = False

        def close(self) -> None:
            self.closed = True

    class ProbeProcess:
        pid = 44_001

        def __init__(self) -> None:
            self.returncode: int | None = None
            self.stderr = ProbeStderr()
            self.wait_calls: list[float | None] = []
            self.deferred_phase = False

        def poll(self) -> int | None:
            return self.returncode

        def wait(self, timeout: float | None = None) -> int:
            self.wait_calls.append(timeout)
            if not self.deferred_phase:
                assert timeout is not None
                raise subprocess.TimeoutExpired(("probe",), timeout)
            self.returncode = -signal.SIGKILL
            return self.returncode

    class CapturedThread:
        instances: ClassVar[list[CapturedThread]] = []

        def __init__(
            self,
            *,
            target: Any,
            args: tuple[object, ...],
            name: str,
            daemon: bool,
        ) -> None:
            self.target = target
            self.args = args
            self.name = name
            self.daemon = daemon
            self.started = False
            self.instances.append(self)

        def start(self) -> None:
            self.started = True

    process = ProbeProcess()
    signal_calls: list[int] = []

    def pidfd_open(_pid: int, _flags: int) -> int:
        if authority_mode == "no_authority":
            raise primary
        return os.open(os.devnull, os.O_RDONLY | os.O_CLOEXEC)

    def send_signal(
        descriptor: int,
        _selected_signal: signal.Signals,
        _siginfo: object,
        _flags: int,
    ) -> None:
        signal_calls.append(descriptor)
        if not process.deferred_phase:
            raise OSError("persistent exact-signal failure")

    def process_contract() -> tuple[int, int, int, int]:
        raise primary

    monkeypatch.setattr(subprocess, "Popen", lambda *_args, **_kwargs: process)
    monkeypatch.setattr(os, "pidfd_open", pidfd_open)
    monkeypatch.setattr(signal, "pidfd_send_signal", send_signal)
    monkeypatch.setattr(threading, "Thread", CapturedThread)
    if authority_mode == "persistent_signal":
        monkeypatch.setattr(supervisor, "_coordinator_process_contract", process_contract)
    input_fd = os.open(os.devnull, os.O_RDONLY | os.O_CLOEXEC)
    output_fd = os.open(os.devnull, os.O_WRONLY | os.O_CLOEXEC)
    try:
        with pytest.raises(LookupError) as captured:
            supervisor._DirectCoordinatorChild.launch(
                _config(tmp_path),
                child_input_fd=input_fd,
                child_output_fd=output_fd,
                step_fault_fd=None,
                executable=sys.executable,
            )
        assert captured.value is primary
        assert process.wait_calls == [1.0]
        assert len(CapturedThread.instances) == 1
        thread = CapturedThread.instances[0]
        assert thread.started and thread.daemon
        ownership = supervisor._DEFERRED_COORDINATOR_OWNERS[id(process)]
        assert cast(object, ownership[0]) is process
        authority = ownership[1]
        assert (authority is None) is (authority_mode == "no_authority")
        if authority is not None:
            assert not authority.closed
            assert len(signal_calls) == 2
        else:
            assert signal_calls == []
        assert cast(object, ownership[3]) is process.stderr
        assert _observed_flag(process.stderr, "closed") is False

        process.deferred_phase = True
        thread.target(*thread.args)
        assert process.returncode == -signal.SIGKILL
        assert _observed_flag(process.stderr, "closed") is True
        assert id(process) not in supervisor._DEFERRED_COORDINATOR_OWNERS
        if authority is not None:
            assert authority.closed
    finally:
        cleanup_ownership = supervisor._DEFERRED_COORDINATOR_OWNERS.get(id(process))
        if cleanup_ownership is not None:
            del supervisor._DEFERRED_COORDINATOR_OWNERS[id(process)]
            if cleanup_ownership[1] is not None:
                cleanup_ownership[1].close()
            if cleanup_ownership[3] is not None:
                cleanup_ownership[3].close()
        os.close(input_fd)
        os.close(output_fd)


def test_direct_reaper_start_failure_retains_registered_authority(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    primary = RuntimeError("injected launch failure")
    interruption = KeyboardInterrupt("injected Thread.start interruption")

    class ProbeStderr:
        def __init__(self) -> None:
            self.closed = False

        def close(self) -> None:
            self.closed = True

    class ProbeProcess:
        pid = 44_002

        def __init__(self) -> None:
            self.returncode: int | None = None
            self.stderr = ProbeStderr()
            self.deferred_phase = False
            self.wait_calls = 0

        def poll(self) -> int | None:
            return self.returncode

        def wait(self, timeout: float | None = None) -> int:
            self.wait_calls += 1
            if not self.deferred_phase:
                assert timeout is not None
                raise subprocess.TimeoutExpired(("probe",), timeout)
            self.returncode = -signal.SIGKILL
            return self.returncode

    class StartInterruptedThread:
        instance: StartInterruptedThread | None = None

        def __init__(
            self,
            *,
            target: Any,
            args: tuple[object, ...],
            name: str,
            daemon: bool,
        ) -> None:
            del name
            assert daemon
            self.target = target
            self.args = args
            type(self).instance = self

        def start(self) -> None:
            raise interruption

    process = ProbeProcess()

    def send_signal(*_args: object) -> None:
        if not process.deferred_phase:
            raise OSError("persistent exact-signal failure")

    monkeypatch.setattr(subprocess, "Popen", lambda *_args, **_kwargs: process)
    monkeypatch.setattr(
        os,
        "pidfd_open",
        lambda _pid, _flags: os.open(os.devnull, os.O_RDONLY | os.O_CLOEXEC),
    )
    monkeypatch.setattr(signal, "pidfd_send_signal", send_signal)
    monkeypatch.setattr(threading, "Thread", StartInterruptedThread)
    monkeypatch.setattr(
        supervisor,
        "_coordinator_process_contract",
        lambda: (_ for _ in ()).throw(primary),
    )
    input_fd = os.open(os.devnull, os.O_RDONLY | os.O_CLOEXEC)
    output_fd = os.open(os.devnull, os.O_WRONLY | os.O_CLOEXEC)
    try:
        with pytest.raises(KeyboardInterrupt) as captured:
            supervisor._DirectCoordinatorChild.launch(
                _config(tmp_path),
                child_input_fd=input_fd,
                child_output_fd=output_fd,
                step_fault_fd=None,
                executable=sys.executable,
            )
        assert captured.value is interruption
        ownership = supervisor._DEFERRED_COORDINATOR_OWNERS[id(process)]
        authority = ownership[1]
        assert authority is not None
        assert _observed_flag(authority, "closed") is False
        assert cast(object, ownership[0]) is process
        assert cast(object, ownership[3]) is process.stderr
        assert _observed_flag(process.stderr, "closed") is False

        process.deferred_phase = True
        thread = StartInterruptedThread.instance
        assert thread is not None
        thread.target(*thread.args)
        assert _observed_flag(authority, "closed") is True
        assert _observed_flag(process.stderr, "closed") is True
        assert id(process) not in supervisor._DEFERRED_COORDINATOR_OWNERS
    finally:
        cleanup_ownership = supervisor._DEFERRED_COORDINATOR_OWNERS.get(id(process))
        if cleanup_ownership is not None:
            del supervisor._DEFERRED_COORDINATOR_OWNERS[id(process)]
            if cleanup_ownership[1] is not None:
                cleanup_ownership[1].close()
            if cleanup_ownership[3] is not None:
                cleanup_ownership[3].close()
        os.close(input_fd)
        os.close(output_fd)


def test_supervisor_source_has_no_private_pipe_timeout_access() -> None:
    assert "._timeout_seconds" not in inspect.getsource(supervisor)


def test_supervisor_source_never_reaps_by_unpinned_numeric_pid() -> None:
    assert "os.waitpid" not in inspect.getsource(supervisor)


def test_launch_session_wires_worker_process_set_to_pidfd_callbacks() -> None:
    source = inspect.getsource(supervisor._launch_session)
    assert "spawn_observer=worker_pidfds.add" in source
    assert "signal_sender=worker_pidfds.send_exact_signal" in source


def test_established_worker_signals_share_the_exact_pidfd_sender() -> None:
    source = inspect.getsource(supervisor._WorkerPidfds)
    assert source.count("signal.pidfd_send_signal") == 2
    assert "self.send_exact_signal(rank, expected_pid, signal.SIGKILL)" in source
    assert "self.send_exact_signal(rank, status.pid, selected_signal)" in source


def test_worker_launch_path_does_not_duplicate_observer_pidfd_registration(
    tmp_path: Path,
) -> None:
    short_runtime = tmp_path.parent / "r"
    short_runtime.mkdir(mode=0o700, exist_ok=True)
    config = _config(tmp_path, runtime_directory=short_runtime)

    class ProbePidfds:
        def __init__(self) -> None:
            self.observed: dict[int, int] = {}

        def add(self, rank: int, pid: int, /) -> None:
            if rank in self.observed:
                raise AssertionError("duplicate pidfd registration")
            self.observed[rank] = pid

        def require_executable(self, *_args: object) -> None:
            return None

    class ProbeProcesses:
        def __init__(self, pidfds: ProbePidfds) -> None:
            self.pidfds = pidfds

        def launch(
            self,
            rank: int,
            _argv: object,
            *,
            pass_fds: object = (),
        ) -> WorkerStatus:
            del pass_fds
            status = _worker_status(rank, returncode=0, stderr=b"")
            self.pidfds.add(rank, status.pid)
            return status

    pidfds = ProbePidfds()
    resources = SimpleNamespace(
        config=config,
        processes=ProbeProcesses(pidfds),
        worker_pidfds=pidfds,
    )
    roster = supervisor._launch_workers(
        cast(Any, resources),
        _ready(config),
        target=None,
        executable=supervisor._ExecutableAuthority.capture(sys.executable),
    )
    assert pidfds.observed == {0: 5_001, 1: 5_002}
    assert tuple(entry.pid for entry in roster.workers) == (5_001, 5_002)


def test_worker_process_set_observer_pins_before_return_and_rollback_uses_sender(
    tmp_path: Path,
) -> None:
    marker = tmp_path / "worker-ready"
    pidfds = supervisor._WorkerPidfds()
    observed: list[tuple[int, int]] = []
    sent: list[tuple[int, int, signal.Signals]] = []

    def observer(rank: int, pid: int, /) -> None:
        pidfds.add(rank, pid)
        observed.append((rank, pid))

    def sender(
        rank: int,
        pid: int,
        selected_signal: signal.Signals,
        /,
    ) -> None:
        sent.append((rank, pid, selected_signal))
        pidfds.send_exact_signal(rank, pid, selected_signal)

    processes = WorkerProcessSet(
        terminate_grace_seconds=0.05,
        spawn_observer=observer,
        signal_sender=sender,
    )
    log = supervisor._CleanupLog()
    try:
        status = processes.launch(
            0,
            (
                sys.executable,
                "-c",
                (
                    "import pathlib,signal,sys,time;"
                    "signal.signal(signal.SIGTERM, signal.SIG_IGN);"
                    "pathlib.Path(sys.argv[1]).write_text('ready');"
                    "time.sleep(60)"
                ),
                os.fspath(marker),
            ),
        )
        assert observed == [(0, status.pid)]
        assert pidfds._pids == {0: status.pid}
        deadline = time.monotonic() + 2.0
        while not marker.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert marker.read_text() == "ready"
        with pytest.raises(supervisor.CoordinatorSupervisorProtocolError, match="differs"):
            pidfds.send_exact_signal(0, status.pid + 1, signal.SIGKILL)
        assert processes.status(0).running

        with pytest.raises(WorkerSpawnError):
            processes.launch(1, ("/definitely/missing/shardlift-worker",))
        final = processes.close()
        assert final[0].returncode == -signal.SIGKILL
        assert sent == [
            (0, status.pid, signal.SIGTERM),
            (0, status.pid, signal.SIGKILL),
        ]
    finally:
        try:
            processes.close()
        except BaseException:
            try:
                if observed:
                    pidfds.send_exact_signal(0, observed[0][1], signal.SIGKILL)
            except BaseException:
                pass
        pidfds.close(log)
    assert not log.errors


def test_worker_pidfd_observer_success_does_not_signal_child(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    process = subprocess.Popen(
        (sys.executable, "-c", "import time; time.sleep(60)"),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    pidfds = supervisor._WorkerPidfds()
    log = supervisor._CleanupLog()

    def reject_signal(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("successful observer must not signal")

    try:
        with monkeypatch.context() as scoped:
            scoped.setattr(signal, "pidfd_send_signal", reject_signal)
            pidfds.add(0, process.pid)
        assert process.poll() is None
        pidfds.send_exact_signal(0, process.pid, signal.SIGKILL)
        assert process.wait(timeout=2.0) == -signal.SIGKILL
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=2.0)
        pidfds.close(log)
    assert not log.errors


def test_worker_pidfd_observer_failure_after_transfer_exactly_kills_child(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    process = subprocess.Popen(
        (sys.executable, "-c", "import time; time.sleep(60)"),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    pidfds = supervisor._WorkerPidfds()
    original_close = supervisor._OwnedRawFD.close
    original_send = signal.pidfd_send_signal
    injected = False
    sent: list[signal.Signals] = []

    def fail_post_transfer_close(owner: supervisor._OwnedRawFD) -> None:
        nonlocal injected
        if owner.closed and not injected:
            injected = True
            raise RuntimeError("adversarial post-transfer bookkeeping failure")
        original_close(owner)

    def record_send(*args: Any, **kwargs: Any) -> None:
        sent.append(signal.Signals(args[1]))
        original_send(*args, **kwargs)

    try:
        with monkeypatch.context() as scoped:
            scoped.setattr(supervisor._OwnedRawFD, "close", fail_post_transfer_close)
            scoped.setattr(signal, "pidfd_send_signal", record_send)
            with pytest.raises(RuntimeError, match="post-transfer bookkeeping"):
                pidfds.add(0, process.pid)
        assert process.wait(timeout=2.0) == -signal.SIGKILL
        assert sent == [signal.SIGKILL]
        assert not pidfds._pids
        assert not pidfds._descriptors
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=2.0)


def test_observed_pending_worker_identity_releases_pidfd_only_after_reap(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_worker_initialization(*_args: object, **_kwargs: object) -> Any:
        raise RuntimeError("injected post-observer worker initialization failure")

    pidfds = supervisor._WorkerPidfds()
    processes = WorkerProcessSet(
        terminate_grace_seconds=0.01,
        spawn_observer=pidfds.add,
        signal_sender=pidfds.send_exact_signal,
    )
    monkeypatch.setattr(processes_module, "_WorkerProcess", fail_worker_initialization)
    with pytest.raises(WorkerSpawnError):
        processes.launch(0, (sys.executable, "-c", "import time; time.sleep(60)"))

    assert processes.closed
    assert processes.all_reaped
    assert processes.owned_identities == processes.observed_identities
    assert pidfds.identities == processes.observed_identities
    assert not pidfds.closed

    pins = _ProbePins(((),))
    resources = supervisor._SessionResources(
        config=_config(tmp_path),
        pins=cast(Any, pins),
        processes=processes,
        worker_pidfds=pidfds,
        child=cast(Any, _ProbeCoordinatorChild(returncode=0)),
    )
    evidence = resources.cleanup(deadline=time.monotonic() + 1.0)
    assert evidence.all_reaped
    assert evidence.worker_pidfds_closed
    assert evidence.runtime_empty
    assert not evidence.complete
    assert evidence.workers[0].stderr_complete is False
    assert not any("pidfd authority" in error for error in evidence.cleanup_errors)
    assert pins.close_calls == 1


def test_accepted_digest_is_the_final_validation_before_commit_go() -> None:
    source = inspect.getsource(supervisor._run_supervised)
    go_index = source.index("_send_commit_go(")
    identity_index = source.rfind("_require_parent_identity", 0, go_index)
    digest_index = source.rfind(
        "expected_accepted_worker_evidence_sha256",
        0,
        go_index,
    )
    assert 0 <= identity_index < digest_index < go_index


def test_channel_evidence_is_decoded_postcommit_but_gated_before_done() -> None:
    source = inspect.getsource(supervisor._run_supervised)
    committed_index = source.index("latch.accept_committed()")
    decode_index = source.index("decoded_evidence = decode_channel_evidence(")
    gate_index = source.index("_require_clean_channel_evidence(decoded_evidence)")
    done_index = source.index('operation="receiving DONE"')
    assert committed_index < decode_index < gate_index < done_index


def test_fault_script_accepts_only_exact_prefix_and_leaves_target_unacked(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path)
    target = supervisor.CoordinatorSIGKILLTarget(
        barrier=StepFaultBarrier.WORKER_AFTER_LOCAL_COMMIT_BEFORE_ACK,
        worker_rank=1,
    )
    script = supervisor._FaultScript(
        target,
        config=config,
        coordinator_pid=4_001,
        prior_step=0,
        roster=_roster(config),
    )
    control, child_owner = supervisor._new_fault_control_pair()
    child = socket.socket(fileno=child_owner.take())
    child.settimeout(1.0)
    try:
        first = script._expected(
            StepFaultBarrier.WORKER_BEFORE_LOCAL_COMMIT,
            candidate_root=CANDIDATE_SHA256,
        )
        first_packet = encode_step_fault_event(first)
        child.sendall(first_packet)
        packet, event = control.recv_event(deadline=time.monotonic() + 1.0)
        assert script.accept(packet, event, candidate_root=CANDIDATE_SHA256) is False
        control.acknowledge(packet)
        assert child.recv(32) == hashlib.sha256(first_packet).digest()

        second = script._expected(
            StepFaultBarrier.WORKER_AFTER_LOCAL_COMMIT_BEFORE_ACK,
            candidate_root=CANDIDATE_SHA256,
        )
        second_packet = encode_step_fault_event(second)
        child.sendall(second_packet)
        packet, event = control.recv_event(deadline=time.monotonic() + 1.0)
        assert script.accept(packet, event, candidate_root=CANDIDATE_SHA256) is True
        assert script.complete
        assert script.acknowledged_events == 1
        assert script.packets == (first_packet, second_packet)

        child.close()
        control.require_eof(deadline=time.monotonic() + 1.0)
    finally:
        child.close()
        control.close()


def test_fault_script_rejects_valid_but_wrong_event(tmp_path: Path) -> None:
    config = _config(tmp_path)
    target = supervisor.CoordinatorSIGKILLTarget(
        barrier=StepFaultBarrier.COORDINATOR_AFTER_ALL_GRADIENT_READY
    )
    script = supervisor._FaultScript(
        target,
        config=config,
        coordinator_pid=4_001,
        prior_step=0,
        roster=_roster(config),
    )
    expected = script._expected(
        StepFaultBarrier.COORDINATOR_AFTER_ALL_GRADIENT_READY,
        candidate_root=None,
    )
    wrong = replace(expected, pid=expected.pid + 1)
    packet = encode_step_fault_event(wrong)
    with pytest.raises(supervisor.CoordinatorSupervisorProtocolError, match="trajectory"):
        script.accept(packet, wrong, candidate_root=None)


def test_fault_control_rejects_oversized_seqpacket() -> None:
    control, child_owner = supervisor._new_fault_control_pair()
    child = socket.socket(fileno=child_owner.take())
    try:
        child.sendall(b"x" * (STEP_FAULT_EVENT_MAX_BYTES + 1))
        with pytest.raises(supervisor.CoordinatorSupervisorProtocolError, match="boundary"):
            control.recv_event(deadline=time.monotonic() + 1.0)
    finally:
        child.close()
        control.close()


def test_trusted_ready_rejects_child_claim_not_derived_from_parent(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path, runtime_directory=Path("/tmp"))
    forged = _ready(config, socket_inode=31)
    received = CoordinatorLifecycleFrame(
        kind=CoordinatorLifecycleKind.READY,
        sequence=lifecycle_kind_sequence(CoordinatorLifecycleKind.READY),
        payload=forged,
    )

    read_owner, write_owner = supervisor._new_pipe()
    reader = CoordinatorPipeReader.adopt(read_owner.take(), timeout_seconds=1.0)
    writer = CoordinatorPipeWriter.adopt(write_owner.take(), timeout_seconds=1.0)
    writer.send_lifecycle(received)
    resources = SimpleNamespace(
        child=SimpleNamespace(pid=4_001),
        reader=reader,
        pins=SimpleNamespace(runtime=SimpleNamespace(socket_identity=lambda _leaf: (20, 30))),
        config=config,
    )
    authority = supervisor._ParentAuthority(
        workload=cast(Any, None),
        ledger=cast(Any, None),
        registry=StateRootRegistry(model_spec=ModelSpec()),
        prior_global_step=0,
        prior_cursor=LedgerCursor(epoch=0, batch=0),
        prior_logical_root=PRIOR_SHA256,
    )
    try:
        with pytest.raises(CoordinatorLifecycleError, match="independently trusted"):
            supervisor._trusted_ready(
                cast(Any, resources),
                authority,
                supervisor._ParentIdentity(os.getpid(), os.geteuid(), os.getegid()),
                deadline=time.monotonic() + 1.0,
            )
    finally:
        writer.close()
        reader.close()


def test_pinned_directory_rejects_symlink_authority(tmp_path: Path) -> None:
    target = tmp_path / "target"
    target.mkdir(mode=0o700)
    link = tmp_path / "link"
    link.symlink_to(target, target_is_directory=True)
    with pytest.raises(supervisor.CoordinatorSupervisorValidationError, match="symbolic"):
        supervisor._PinnedDirectory(link, private=True)


def test_pinned_directory_rejects_unsafe_private_permissions(tmp_path: Path) -> None:
    directory = tmp_path / "unsafe"
    directory.mkdir(mode=0o755)
    directory.chmod(0o755)
    with pytest.raises(supervisor.CoordinatorSupervisorValidationError, match="unsafe"):
        supervisor._PinnedDirectory(directory, private=True)


def test_pinned_directory_proves_names_path_and_socket_identity_then_closes(
    tmp_path: Path,
) -> None:
    directory = tmp_path / "authority"
    directory.mkdir(mode=0o700)
    pin = supervisor._PinnedDirectory(directory, private=True)
    endpoint = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        assert pin.names() == ()
        pin.require_path_identity()

        with pytest.raises(supervisor.CoordinatorSupervisorProtocolError, match="unavailable"):
            pin.socket_identity("missing.sock")
        (directory / "ordinary-file").write_bytes(b"not a socket")
        with pytest.raises(supervisor.CoordinatorSupervisorProtocolError, match="metadata"):
            pin.socket_identity("ordinary-file")

        endpoint.bind(os.fspath(directory / "trusted.sock"))
        socket_metadata = os.stat(directory / "trusted.sock", follow_symlinks=False)
        assert pin.socket_identity("trusted.sock") == (
            socket_metadata.st_dev,
            socket_metadata.st_ino,
        )
        assert pin.names() == ("ordinary-file", "trusted.sock")

        moved = tmp_path / "moved-authority"
        directory.rename(moved)
        directory.mkdir(mode=0o700)
        with pytest.raises(supervisor.CoordinatorSupervisorProtocolError, match="changed identity"):
            pin.require_path_identity()

        pin.close()
        assert pin.closed
        pin.close()
        with pytest.raises(supervisor.CoordinatorSupervisorCleanupError, match="closed"):
            pin.names()
        with pytest.raises(supervisor.CoordinatorSupervisorProtocolError, match="closed"):
            pin.require_path_identity()
        with pytest.raises(supervisor.CoordinatorSupervisorProtocolError, match="closed"):
            pin.socket_identity("trusted.sock")
    finally:
        endpoint.close()
        pin.close()


def test_pinned_directory_wraps_names_and_close_failures(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    directory = tmp_path / "authority"
    directory.mkdir(mode=0o700)
    pin = supervisor._PinnedDirectory(directory, private=True)
    descriptor = pin.file_descriptor
    original_listdir = os.listdir
    original_close = os.close

    def fail_selected_listdir(path: Any) -> list[str]:
        if path == descriptor:
            raise OSError("injected directory listing failure")
        return original_listdir(path)

    def fail_selected_close(file_descriptor: int) -> None:
        if file_descriptor == descriptor:
            raise OSError("injected pinned directory close failure")
        original_close(file_descriptor)

    try:
        with monkeypatch.context() as scoped:
            scoped.setattr(os, "listdir", fail_selected_listdir)
            with pytest.raises(supervisor.CoordinatorSupervisorCleanupError, match="inspect"):
                pin.names()
        with monkeypatch.context() as scoped:
            scoped.setattr(os, "close", fail_selected_close)
            with pytest.raises(supervisor.CoordinatorSupervisorCleanupError, match="close"):
                pin.close()
        assert pin.closed
    finally:
        original_close(descriptor)


@pytest.mark.parametrize("case", ("open", "fstat"))
def test_pinned_directory_normalizes_constructor_failures(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case: str,
) -> None:
    directory = tmp_path / "authority"
    directory.mkdir(mode=0o700)
    original_open = os.open
    original_fstat = os.fstat
    opened: list[int] = []

    def scripted_open(path: str, flags: int) -> int:
        if case == "open" and path == os.fspath(directory):
            raise OSError("injected directory open failure")
        descriptor = original_open(path, flags)
        opened.append(descriptor)
        return descriptor

    def scripted_fstat(file_descriptor: int) -> os.stat_result:
        if case == "fstat" and file_descriptor in opened:
            raise RuntimeError("injected directory metadata failure")
        return original_fstat(file_descriptor)

    with monkeypatch.context() as scoped:
        scoped.setattr(os, "open", scripted_open)
        scoped.setattr(os, "fstat", scripted_fstat)
        expected = (
            supervisor.CoordinatorSupervisorValidationError if case == "open" else RuntimeError
        )
        with pytest.raises(expected):
            supervisor._PinnedDirectory(directory, private=True)
    for descriptor in opened:
        with pytest.raises(OSError):
            original_fstat(descriptor)


@pytest.mark.parametrize("case", ("ordinary", "interruption"))
def test_pinned_directory_constructor_preserves_cleanup_failure_precedence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case: str,
) -> None:
    directory = tmp_path / "unsafe"
    directory.mkdir(mode=0o755)
    directory.chmod(0o755)
    leaked: list[int] = []
    cleanup_error: BaseException = (
        RuntimeError("injected partial-pin close failure")
        if case == "ordinary"
        else KeyboardInterrupt("injected partial-pin close interruption")
    )

    def fail_close(owner: supervisor._OwnedRawFD) -> None:
        leaked.append(owner.take())
        raise cleanup_error

    try:
        with monkeypatch.context() as scoped:
            scoped.setattr(supervisor._OwnedRawFD, "close", fail_close)
            if case == "ordinary":
                with pytest.raises(
                    supervisor.CoordinatorSupervisorValidationError
                ) as ordinary_captured:
                    supervisor._PinnedDirectory(directory, private=True)
                notes = cast(list[str], getattr(ordinary_captured.value, "__notes__", []))
                assert len(notes) == 1
                assert "partial-pin close failure" in notes[0]
            else:
                with pytest.raises(KeyboardInterrupt) as interruption_captured:
                    supervisor._PinnedDirectory(directory, private=True)
                assert interruption_captured.value is cleanup_error
    finally:
        for descriptor in leaked:
            os.close(descriptor)


def test_pin_inputs_rejects_nested_runtime_and_cache(tmp_path: Path) -> None:
    runtime = tmp_path / "runtime"
    runtime.mkdir(mode=0o700)
    config = _config(
        tmp_path / "separate",
        runtime_directory=runtime,
        cache_directory=tmp_path,
    )
    with pytest.raises(supervisor.CoordinatorSupervisorValidationError, match="disjoint"):
        supervisor._pin_inputs(config)


@pytest.mark.parametrize(
    ("primary", "cleanup_interruption", "expected"),
    (
        (RuntimeError("ordinary pin failure"), KeyboardInterrupt("cleanup"), "cleanup"),
        (GeneratorExit("primary cancellation"), KeyboardInterrupt("cleanup"), "primary"),
    ),
)
def test_pin_inputs_preserves_cancellation_precedence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    primary: BaseException,
    cleanup_interruption: BaseException,
    expected: str,
) -> None:
    config = _config(tmp_path)

    class ProbePinnedDirectory:
        path = config.runtime_directory
        device = 17
        inode = 19

        def names(self) -> tuple[str, ...]:
            return ()

        def close(self) -> None:
            raise cleanup_interruption

    calls = 0

    def pin(_path: Path, *, private: bool) -> ProbePinnedDirectory:
        nonlocal calls
        del private
        calls += 1
        if calls == 1:
            return ProbePinnedDirectory()
        raise primary

    monkeypatch.setattr(supervisor, "_PinnedDirectory", pin)
    selected = cleanup_interruption if expected == "cleanup" else primary
    with pytest.raises(type(selected)) as captured:
        supervisor._pin_inputs(config)
    assert captured.value is selected


def test_pinned_directory_fstat_cancellation_closes_open_descriptor(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    directory = tmp_path / "authority"
    directory.mkdir(mode=0o700)
    cancellation = KeyboardInterrupt("injected fstat cancellation")
    original_open = os.open
    original_fstat = os.fstat
    opened: list[int] = []

    def recording_open(path: str, flags: int) -> int:
        descriptor = original_open(path, flags)
        opened.append(descriptor)
        return descriptor

    def interrupted_fstat(descriptor: int) -> os.stat_result:
        if opened and descriptor == opened[-1]:
            raise cancellation
        return original_fstat(descriptor)

    monkeypatch.setattr(os, "open", recording_open)
    monkeypatch.setattr(os, "fstat", interrupted_fstat)
    with pytest.raises(KeyboardInterrupt) as captured:
        supervisor._PinnedDirectory(directory, private=True)
    assert captured.value is cancellation
    assert len(opened) == 1
    with pytest.raises(OSError):
        original_fstat(opened[0])


@pytest.mark.parametrize(
    ("primary", "cleanup_interruption", "expected"),
    (
        (RuntimeError("ordinary validation failure"), KeyboardInterrupt("cleanup"), "cleanup"),
        (GeneratorExit("primary cancellation"), SystemExit(23), "primary"),
    ),
)
def test_entrypoint_pidfd_validation_preserves_cancellation_precedence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    primary: BaseException,
    cleanup_interruption: BaseException,
    expected: str,
) -> None:
    descriptor = os.open(os.devnull, os.O_RDONLY | os.O_CLOEXEC)
    original_close = os.close

    def fail_setup(_descriptor: int, _inheritable: bool) -> None:
        raise primary

    def interrupted_close(selected: int) -> None:
        if selected == descriptor:
            raise cleanup_interruption
        original_close(selected)

    monkeypatch.setattr(os, "pidfd_open", lambda _pid, _flags: descriptor)
    monkeypatch.setattr(os, "set_inheritable", fail_setup)
    monkeypatch.setattr(os, "close", interrupted_close)
    selected = cleanup_interruption if expected == "cleanup" else primary
    try:
        with pytest.raises(type(selected)) as captured:
            supervisor._validate_entrypoint(
                _config(tmp_path),
                target=None,
                executable=sys.executable,
                supervisor_timeout_seconds=1.0,
            )
        assert captured.value is selected
    finally:
        original_close(descriptor)


def test_validate_entrypoint_accepts_venv_symlink_but_rejects_dotdot_spelling(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path)
    executable = tmp_path / "python-link"
    executable.symlink_to(Path(sys.executable).resolve())
    identity, _timeout, selected = supervisor._validate_entrypoint(
        config,
        target=None,
        executable=os.fspath(executable),
        supervisor_timeout_seconds=None,
    )
    assert identity.pid == os.getpid()
    assert selected.path == os.fspath(executable)
    selected.require_path_identity()

    executable.unlink()
    executable.symlink_to(Path("/bin/true").resolve())
    with pytest.raises(supervisor.CoordinatorSupervisorProtocolError, match="changed"):
        selected.require_path_identity()

    unnormalized = os.fspath(tmp_path / "cache" / ".." / "python-link")
    with pytest.raises(supervisor.CoordinatorSupervisorValidationError, match="normalized"):
        supervisor._validate_entrypoint(
            config,
            target=None,
            executable=unnormalized,
            supervisor_timeout_seconds=None,
        )


def test_executable_authority_rejects_different_proc_executable() -> None:
    authority = supervisor._ExecutableAuthority.capture("/bin/true")
    with pytest.raises(supervisor.CoordinatorSupervisorProtocolError, match="differs"):
        authority.require_process_executable(os.getpid())


def test_validate_entrypoint_binds_live_parent_identity(tmp_path: Path) -> None:
    config = _config(tmp_path, supervisor_pid=os.getpid() + 1)
    with pytest.raises(supervisor.CoordinatorSupervisorValidationError, match="live parent"):
        supervisor._validate_entrypoint(
            config,
            target=None,
            executable=os.fspath(Path(sys.executable).resolve()),
            supervisor_timeout_seconds=None,
        )


def test_validate_entrypoint_fails_before_spawn_without_pidfd(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config(tmp_path)

    def unavailable(_pid: int, _flags: int) -> int:
        raise OSError("pidfds disabled")

    monkeypatch.setattr(os, "pidfd_open", unavailable)
    with pytest.raises(supervisor.CoordinatorSupervisorValidationError, match="before launch"):
        supervisor._validate_entrypoint(
            config,
            target=None,
            executable=sys.executable,
            supervisor_timeout_seconds=None,
        )


def test_success_exit_contract_rejects_any_worker_stderr() -> None:
    cleanup = _cleanup(
        _coordinator_status(returncode=0, stderr=b""),
        (
            _worker_status(0, returncode=0, stderr=b""),
            _worker_status(1, returncode=0, stderr=b""),
        ),
    )
    supervisor._require_success_cleanup(cleanup, expected_world_size=2)
    bad_worker = replace(cleanup.workers[1], stderr=b"x", stderr_bytes_seen=1)
    with pytest.raises(supervisor.CoordinatorSupervisorProtocolError, match="exit contract"):
        supervisor._require_success_cleanup(
            replace(cleanup, workers=(cleanup.workers[0], bad_worker)),
            expected_world_size=2,
        )


def test_cleanup_completeness_rejects_pending_worker_without_stderr_completion() -> None:
    pending = replace(
        _worker_status(0, returncode=-signal.SIGKILL, stderr=b""),
        stderr_truncated=True,
        stderr_complete=False,
        stderr_drain_error="stderr capture unavailable before worker registration",
    )
    cleanup = _cleanup(_coordinator_status(returncode=1, stderr=b""), (pending,))
    assert cleanup.all_reaped
    assert not cleanup.complete


def test_launch_failure_retries_cleanup_and_explicitly_closes_prechild_pins(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    primary = LookupError("injected prechild pipe failure")
    pins = _ProbePins(((),))
    cleanup_calls = 0
    original_cleanup = supervisor._SessionResources.cleanup

    def fail_pipe() -> tuple[Any, Any]:
        raise primary

    def transient_cleanup(
        resources: supervisor._SessionResources,
        *,
        deadline: float,
    ) -> supervisor.CoordinatorSupervisorCleanupEvidence:
        nonlocal cleanup_calls
        cleanup_calls += 1
        if cleanup_calls == 1:
            raise RuntimeError("injected transient launch cleanup failure")
        return original_cleanup(resources, deadline=deadline)

    monkeypatch.setattr(supervisor, "_new_pipe", fail_pipe)
    monkeypatch.setattr(supervisor._SessionResources, "cleanup", transient_cleanup)
    with pytest.raises(LookupError) as captured:
        supervisor._launch_session(
            _config(tmp_path),
            pins=cast(Any, pins),
            target=None,
            executable=supervisor._ExecutableAuthority.capture(sys.executable),
            io_timeout=1.0,
        )
    assert captured.value is primary
    assert cleanup_calls == 2
    assert pins.names_calls == 0
    assert pins.close_calls == 1
    assert pins.closed


def test_cleanup_cache_preserves_first_complete_postcommit_failure_evidence() -> None:
    first = _cleanup(
        _coordinator_status(returncode=1, stderr=b"unexpected"),
        (
            _worker_status(0, returncode=0, stderr=b""),
            _worker_status(1, returncode=0, stderr=b""),
        ),
    )
    resources = object.__new__(supervisor._SessionResources)
    resources._cleanup_evidence = first
    with pytest.raises(supervisor.CoordinatorSupervisorProtocolError, match="exit contract"):
        supervisor._require_success_cleanup(first, expected_world_size=2)
    second = resources.cleanup(deadline=time.monotonic() + 1.0)
    third = resources.cleanup(deadline=time.monotonic() + 1.0)
    assert second is first
    assert third is first
    assert second.complete


def test_incomplete_session_cleanup_is_retried_and_retains_first_error(
    tmp_path: Path,
) -> None:
    class ProbeWriter:
        def __init__(self) -> None:
            self.calls = 0
            self.closed = False

        def close(self) -> None:
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("transient writer close")
            self.closed = True

    class ProbeProcesses:
        def __init__(self) -> None:
            self.close_calls = 0
            self.closed = True

        @property
        def statuses(self) -> tuple[WorkerStatus, ...]:
            return ()

        @property
        def pids(self) -> tuple[int, ...]:
            return ()

        @property
        def owned_identities(self) -> tuple[tuple[int, int], ...]:
            return ()

        @property
        def observed_identities(self) -> tuple[tuple[int, int], ...]:
            return ()

        @property
        def all_reaped(self) -> bool:
            return True

        def close(self) -> tuple[WorkerStatus, ...]:
            self.close_calls += 1
            return ()

    class ProbePidfds:
        closed = True
        identities: tuple[tuple[int, int], ...] = ()

        def close(self, _log: object) -> None:
            return None

    class ProbeRuntime:
        def names(self) -> tuple[str, ...]:
            return ()

    class ProbePins:
        runtime = ProbeRuntime()

        def close(self, _log: object) -> None:
            return None

    writer = ProbeWriter()
    processes = ProbeProcesses()
    resources = supervisor._SessionResources(
        config=_config(tmp_path),
        pins=cast(Any, ProbePins()),
        processes=cast(Any, processes),
        worker_pidfds=cast(Any, ProbePidfds()),
        writer=cast(Any, writer),
    )
    first = resources.cleanup(deadline=time.monotonic() + 1.0)
    second = resources.cleanup(deadline=time.monotonic() + 1.0)
    assert not first.complete
    assert not second.complete
    assert writer.calls == 2
    assert processes.close_calls == 2
    assert first.cleanup_errors
    assert first.cleanup_errors[0] in second.cleanup_errors


def test_coordinator_pidfd_and_runtime_pin_survive_transient_signal_failure(
    tmp_path: Path,
) -> None:
    child = _ProbeCoordinatorChild(returncode=None, signal_failures=2)
    processes = _ProbeProcessSet(())
    worker_pidfds = _ProbeWorkerPidfds(processes, ())
    pins = _ProbePins(((),))
    resources = supervisor._SessionResources(
        config=_config(tmp_path),
        pins=cast(Any, pins),
        processes=cast(Any, processes),
        worker_pidfds=cast(Any, worker_pidfds),
        child=cast(Any, child),
    )

    first = resources.cleanup(deadline=time.monotonic() + 1.0)
    assert child.running()
    assert not child.pidfd_closed
    assert not first.coordinator_pidfd_closed
    assert not first.all_reaped
    assert not first.runtime_empty
    assert pins.names_calls == 0
    assert pins.close_calls == 0

    second = resources.cleanup(deadline=time.monotonic() + 1.0)
    assert child.process.returncode == -signal.SIGTERM
    assert second.coordinator_pidfd_closed
    assert second.all_reaped
    assert second.runtime_empty
    assert pins.names_calls == 1
    assert pins.close_calls == 1
    assert child.signal_calls == [signal.SIGTERM, signal.SIGKILL, signal.SIGTERM]


def test_cleanup_wait_cancellation_is_retained_exactly_after_containment(
    tmp_path: Path,
) -> None:
    cancellation = GeneratorExit("injected cleanup wait cancellation")

    class InterruptedWaitChild(_ProbeCoordinatorChild):
        def __init__(self) -> None:
            super().__init__(returncode=None)
            self.wait_calls = 0

        def wait_until(self, deadline: float) -> int:
            self.wait_calls += 1
            if self.wait_calls == 1:
                raise cancellation
            return super().wait_until(deadline)

    child = InterruptedWaitChild()
    processes = _ProbeProcessSet(())
    worker_pidfds = _ProbeWorkerPidfds(processes, ())
    pins = _ProbePins(((),))
    resources = supervisor._SessionResources(
        config=_config(tmp_path),
        pins=cast(Any, pins),
        processes=cast(Any, processes),
        worker_pidfds=cast(Any, worker_pidfds),
        child=cast(Any, child),
    )

    outcome = supervisor._cleanup_noexcept(resources)
    assert outcome.interruption is cancellation
    assert child.process.returncode == -signal.SIGTERM
    assert outcome.evidence.all_reaped
    assert outcome.evidence.coordinator_pidfd_closed
    assert outcome.evidence.runtime_empty
    assert not outcome.evidence.complete
    assert any("GeneratorExit" in error for error in outcome.evidence.cleanup_errors)
    assert processes.close_calls == 2


def test_worker_pidfd_survives_transient_signal_failure_until_process_set_closes(
    tmp_path: Path,
) -> None:
    child = _ProbeCoordinatorChild(returncode=0)
    live_worker = replace(
        _worker_status(0, returncode=0, stderr=b""),
        running=True,
        returncode=None,
        stderr_complete=False,
    )
    processes = _ProbeProcessSet((live_worker,))
    worker_pidfds = _ProbeWorkerPidfds(
        processes,
        ((0, live_worker.pid),),
        signal_failures=2,
    )
    pins = _ProbePins(((),))
    resources = supervisor._SessionResources(
        config=_config(tmp_path),
        pins=cast(Any, pins),
        processes=cast(Any, processes),
        worker_pidfds=cast(Any, worker_pidfds),
        child=cast(Any, child),
    )

    first = resources.cleanup(deadline=time.monotonic() + 1.0)
    process_set_closed_after_first = processes.closed
    assert processes.status(0).running
    assert not process_set_closed_after_first
    assert not worker_pidfds.closed
    assert not first.worker_pidfds_closed
    assert not first.all_reaped
    assert pins.names_calls == 0

    second = resources.cleanup(deadline=time.monotonic() + 1.0)
    assert processes.status(0).returncode == -signal.SIGTERM
    assert processes.closed
    assert worker_pidfds.close_calls == 1
    assert second.worker_pidfds_closed
    assert second.all_reaped
    assert second.runtime_empty
    assert pins.close_calls == 1


def test_runtime_nonempty_is_not_cached_and_pins_survive_until_empty(
    tmp_path: Path,
) -> None:
    child = _ProbeCoordinatorChild(returncode=0)
    processes = _ProbeProcessSet(())
    worker_pidfds = _ProbeWorkerPidfds(processes, ())
    pins = _ProbePins((("live.sock",), ()))
    resources = supervisor._SessionResources(
        config=_config(tmp_path),
        pins=cast(Any, pins),
        processes=cast(Any, processes),
        worker_pidfds=cast(Any, worker_pidfds),
        child=cast(Any, child),
    )

    first = resources.cleanup(deadline=time.monotonic() + 1.0)
    cached_after_first = resources._runtime_empty
    pin_close_calls_after_first = pins.close_calls
    assert first.all_reaped
    assert not first.runtime_empty
    assert cached_after_first is None
    assert pin_close_calls_after_first == 0

    second = resources.cleanup(deadline=time.monotonic() + 1.0)
    assert second.runtime_empty
    assert second.complete
    assert pins.names_calls == 2
    assert pins.close_calls == 1
    assert pins.closed


def test_live_child_cannot_reuse_stale_runtime_empty_proof(
    tmp_path: Path,
) -> None:
    child = _ProbeCoordinatorChild(returncode=None, signal_failures=3)
    processes = _ProbeProcessSet(())
    worker_pidfds = _ProbeWorkerPidfds(processes, ())
    pins = _ProbePins(((),))
    resources = supervisor._SessionResources(
        config=_config(tmp_path),
        pins=cast(Any, pins),
        processes=cast(Any, processes),
        worker_pidfds=cast(Any, worker_pidfds),
        child=cast(Any, child),
    )
    resources._runtime_empty = True

    evidence = resources.cleanup(deadline=time.monotonic() + 1.0)
    assert child.running()
    assert not evidence.all_reaped
    assert not evidence.runtime_empty
    assert not evidence.complete
    assert pins.names_calls == 0
    assert pins.close_calls == 0


def test_worker_pidfd_authority_mismatch_cannot_produce_complete_cleanup(
    tmp_path: Path,
) -> None:
    child = _ProbeCoordinatorChild(returncode=0)
    worker = _worker_status(0, returncode=0, stderr=b"")
    processes = _ProbeProcessSet((worker,))
    worker_pidfds = _ProbeWorkerPidfds(processes, ((0, worker.pid + 99),))
    pins = _ProbePins(((),))
    resources = supervisor._SessionResources(
        config=_config(tmp_path),
        pins=cast(Any, pins),
        processes=cast(Any, processes),
        worker_pidfds=cast(Any, worker_pidfds),
        child=cast(Any, child),
    )

    evidence = resources.cleanup(deadline=time.monotonic() + 1.0)
    assert processes.closed
    assert not worker_pidfds.closed
    assert worker_pidfds.close_calls == 0
    assert not evidence.all_reaped
    assert not evidence.worker_pidfds_closed
    assert not evidence.runtime_empty
    assert not evidence.complete
    assert pins.names_calls == 0
    assert pins.close_calls == 0
    assert any("absent from direct-child ownership" in error for error in evidence.cleanup_errors)


def test_cleanup_noexcept_retries_transient_baseexception_and_preserves_it() -> None:
    complete = _cleanup(
        _coordinator_status(returncode=0, stderr=b""),
        (
            _worker_status(0, returncode=0, stderr=b""),
            _worker_status(1, returncode=0, stderr=b""),
        ),
    )

    class ProbeResources:
        def __init__(self) -> None:
            self.calls = 0

        def cleanup(self, *, deadline: float) -> supervisor.CoordinatorSupervisorCleanupEvidence:
            assert deadline > time.monotonic()
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("transient cleanup failure")
            return complete

    resources = ProbeResources()
    outcome = supervisor._cleanup_noexcept(cast(Any, resources))
    result = outcome.evidence
    assert resources.calls == 2
    assert outcome.interruption is None
    assert not result.complete
    assert result.coordinator is complete.coordinator
    assert any("RuntimeError" in error for error in result.cleanup_errors)


def test_cleanup_noexcept_retries_incomplete_evidence_to_completion() -> None:
    complete = _cleanup(
        _coordinator_status(returncode=0, stderr=b""),
        (
            _worker_status(0, returncode=0, stderr=b""),
            _worker_status(1, returncode=0, stderr=b""),
        ),
    )

    class ProbeResources:
        def __init__(self) -> None:
            self.calls = 0

        def cleanup(self, *, deadline: float) -> supervisor.CoordinatorSupervisorCleanupEvidence:
            assert deadline > time.monotonic()
            self.calls += 1
            if self.calls == 1:
                return replace(complete, coordinator_input_closed=False)
            return complete

    resources = ProbeResources()
    outcome = supervisor._cleanup_noexcept(cast(Any, resources))
    result = outcome.evidence
    assert resources.calls == 2
    assert outcome.interruption is None
    assert result is complete
    assert result.complete


def test_deferred_session_owner_is_one_shot_and_retries_until_contained(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    child = _ProbeCoordinatorChild(returncode=None, signal_failures=4)
    processes = _ProbeProcessSet(())
    worker_pidfds = _ProbeWorkerPidfds(processes, ())
    pins = _ProbePins(((),))
    resources = supervisor._SessionResources(
        config=_config(tmp_path),
        pins=cast(Any, pins),
        processes=cast(Any, processes),
        worker_pidfds=cast(Any, worker_pidfds),
        child=cast(Any, child),
    )
    outcome = supervisor._cleanup_noexcept(resources)
    assert child.running()
    assert not child.pidfd_closed
    assert not pins.closed
    assert not outcome.evidence.complete

    class CapturedThread:
        instances: ClassVar[list[CapturedThread]] = []

        def __init__(
            self,
            *,
            target: Any,
            args: tuple[object, ...],
            name: str,
            daemon: bool,
        ) -> None:
            self.target = target
            self.args = args
            self.name = name
            self.daemon = daemon
            self.started = False
            self.instances.append(self)

        def start(self) -> None:
            self.started = True

    monkeypatch.setattr(threading, "Thread", CapturedThread)
    try:
        supervisor._start_deferred_session_cleanup(resources, outcome.evidence)
        supervisor._start_deferred_session_cleanup(resources, outcome.evidence)
        assert len(CapturedThread.instances) == 1
        thread = CapturedThread.instances[0]
        assert thread.started and thread.daemon
        assert supervisor._DEFERRED_SESSION_OWNERS[id(resources)] is resources
        assert child.running()
        assert _observed_flag(child, "pidfd_closed") is False
        assert _observed_flag(pins, "closed") is False

        thread.target(*thread.args)
        assert child.process.returncode == -signal.SIGTERM
        assert _observed_flag(child, "pidfd_closed") is True
        assert _observed_flag(pins, "closed") is True
        assert processes.closed
        assert worker_pidfds.closed
        assert id(resources) not in supervisor._DEFERRED_SESSION_OWNERS
        final = resources.cleanup(deadline=time.monotonic() + 1.0)
        assert supervisor._session_containment_complete(resources, final)
        assert not final.complete
        assert final.cleanup_errors
    finally:
        supervisor._DEFERRED_SESSION_OWNERS.pop(id(resources), None)


def test_deferred_session_thread_start_failure_retains_registry_owner(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    child = _ProbeCoordinatorChild(returncode=None, signal_failures=4)
    processes = _ProbeProcessSet(())
    worker_pidfds = _ProbeWorkerPidfds(processes, ())
    pins = _ProbePins(((),))
    resources = supervisor._SessionResources(
        config=_config(tmp_path),
        pins=cast(Any, pins),
        processes=cast(Any, processes),
        worker_pidfds=cast(Any, worker_pidfds),
        child=cast(Any, child),
    )
    outcome = supervisor._cleanup_noexcept(resources)
    interruption = KeyboardInterrupt("injected deferred start interruption")

    class StartInterruptedThread:
        instance: StartInterruptedThread | None = None

        def __init__(
            self,
            *,
            target: Any,
            args: tuple[object, ...],
            name: str,
            daemon: bool,
        ) -> None:
            del name
            assert daemon
            self.target = target
            self.args = args
            type(self).instance = self

        def start(self) -> None:
            raise interruption

    monkeypatch.setattr(threading, "Thread", StartInterruptedThread)
    try:
        with pytest.raises(KeyboardInterrupt) as captured:
            supervisor._start_deferred_session_cleanup(resources, outcome.evidence)
        assert captured.value is interruption
        assert supervisor._DEFERRED_SESSION_OWNERS[id(resources)] is resources
        assert child.running()
        assert _observed_flag(child, "pidfd_closed") is False
        assert _observed_flag(pins, "closed") is False

        thread = StartInterruptedThread.instance
        assert thread is not None
        thread.target(*thread.args)
        assert child.process.returncode == -signal.SIGTERM
        assert _observed_flag(child, "pidfd_closed") is True
        assert _observed_flag(pins, "closed") is True
        assert id(resources) not in supervisor._DEFERRED_SESSION_OWNERS
    finally:
        supervisor._DEFERRED_SESSION_OWNERS.pop(id(resources), None)


def test_session_containment_accepts_terminal_pending_worker_stderr(
    tmp_path: Path,
) -> None:
    worker = replace(
        _worker_status(0, returncode=1, stderr=b""),
        stderr_complete=False,
    )
    evidence = _cleanup(_coordinator_status(returncode=1, stderr=b""), (worker,))
    pins = _ProbePins(((),))
    pins.closed = True
    resources = supervisor._SessionResources(
        config=_config(tmp_path),
        pins=cast(Any, pins),
        processes=cast(Any, _ProbeProcessSet((worker,))),
        worker_pidfds=cast(Any, _ProbeWorkerPidfds(_ProbeProcessSet((worker,)), ())),
    )
    assert not evidence.complete
    assert supervisor._session_containment_complete(resources, evidence)


def test_launch_session_transfers_incompletely_contained_child_to_deferred_owner(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    primary = RuntimeError("injected executable verification failure")

    class FailingChild(_ProbeCoordinatorChild):
        def require_executable(self, _authority: object) -> None:
            raise primary

    class CapturedThread:
        instance: CapturedThread | None = None

        def __init__(
            self,
            *,
            target: Any,
            args: tuple[object, ...],
            name: str,
            daemon: bool,
        ) -> None:
            del name
            assert daemon
            self.target = target
            self.args = args
            type(self).instance = self

        def start(self) -> None:
            return None

    child = FailingChild(returncode=None, signal_failures=4)
    pins = _ProbePins(((),))
    executable = SimpleNamespace(
        path=sys.executable,
        require_path_identity=lambda: None,
    )
    monkeypatch.setattr(
        supervisor._DirectCoordinatorChild,
        "launch",
        lambda *_args, **_kwargs: child,
    )
    monkeypatch.setattr(threading, "Thread", CapturedThread)
    try:
        with pytest.raises(RuntimeError) as captured:
            supervisor._launch_session(
                _config(tmp_path),
                pins=cast(Any, pins),
                target=None,
                executable=cast(Any, executable),
                io_timeout=1.0,
            )
        assert captured.value is primary
        thread = CapturedThread.instance
        assert thread is not None
        resources = cast(supervisor._SessionResources, thread.args[1])
        assert cast(object, resources.child) is child
        assert supervisor._DEFERRED_SESSION_OWNERS[id(resources)] is resources
        assert child.running()
        assert _observed_flag(child, "pidfd_closed") is False
        assert _observed_flag(pins, "closed") is False

        thread.target(*thread.args)
        assert child.process.returncode == -signal.SIGTERM
        assert _observed_flag(child, "pidfd_closed") is True
        assert _observed_flag(pins, "closed") is True
        assert id(resources) not in supervisor._DEFERRED_SESSION_OWNERS
    finally:
        thread = CapturedThread.instance
        if thread is not None:
            resources = cast(supervisor._SessionResources, thread.args[1])
            supervisor._DEFERRED_SESSION_OWNERS.pop(id(resources), None)


def test_run_supervised_transfers_incomplete_session_before_raising(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    primary = supervisor.CoordinatorSupervisorProtocolError("identity drift")
    child = _ProbeCoordinatorChild(returncode=None, signal_failures=4)
    processes = _ProbeProcessSet(())
    worker_pidfds = _ProbeWorkerPidfds(processes, ())

    class SessionPins(_ProbePins):
        def require_path_identities(self) -> None:
            return None

    class CapturedThread:
        instance: CapturedThread | None = None

        def __init__(
            self,
            *,
            target: Any,
            args: tuple[object, ...],
            name: str,
            daemon: bool,
        ) -> None:
            del name
            assert daemon
            self.target = target
            self.args = args
            type(self).instance = self

        def start(self) -> None:
            return None

    pins = SessionPins(((),))
    config = _config(tmp_path)
    resources = supervisor._SessionResources(
        config=config,
        pins=cast(Any, pins),
        processes=cast(Any, processes),
        worker_pidfds=cast(Any, worker_pidfds),
        child=cast(Any, child),
    )
    identity = supervisor._ParentIdentity(os.getpid(), os.geteuid(), os.getegid())
    identity_checks = 0

    def require_identity(
        _config: CoordinatorProcessConfig,
        _identity: supervisor._ParentIdentity,
    ) -> None:
        nonlocal identity_checks
        identity_checks += 1
        if identity_checks == 2:
            raise primary

    monkeypatch.setattr(
        supervisor,
        "_validate_entrypoint",
        lambda *_args, **_kwargs: (identity, 1.0, object()),
    )
    monkeypatch.setattr(supervisor, "_pin_inputs", lambda _config: pins)
    monkeypatch.setattr(supervisor, "_build_parent_authority", lambda _config: object())
    monkeypatch.setattr(supervisor, "_require_parent_identity", require_identity)
    monkeypatch.setattr(supervisor, "_launch_session", lambda *_args, **_kwargs: resources)
    monkeypatch.setattr(threading, "Thread", CapturedThread)
    try:
        with pytest.raises(supervisor.CoordinatorPrecommitError) as captured:
            supervisor._run_supervised(
                config,
                target=None,
                executable=sys.executable,
                supervisor_timeout_seconds=1.0,
            )
        assert captured.value.classification is supervisor.CoordinatorCommitClassification.PRECOMMIT
        assert supervisor._DEFERRED_SESSION_OWNERS[id(resources)] is resources
        assert child.running()
        assert _observed_flag(child, "pidfd_closed") is False
        assert _observed_flag(pins, "closed") is False

        thread = CapturedThread.instance
        assert thread is not None
        thread.target(*thread.args)
        assert child.process.returncode == -signal.SIGTERM
        assert _observed_flag(child, "pidfd_closed") is True
        assert _observed_flag(pins, "closed") is True
        assert id(resources) not in supervisor._DEFERRED_SESSION_OWNERS
    finally:
        supervisor._DEFERRED_SESSION_OWNERS.pop(id(resources), None)


def _install_postlaunch_failure_probe(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    primary: BaseException,
    cleanup_failure: BaseException | None,
) -> tuple[CoordinatorProcessConfig, Any, Any, supervisor.CoordinatorSupervisorCleanupEvidence]:
    config = _config(tmp_path)
    cleanup = _cleanup(
        _coordinator_status(returncode=0, stderr=b""),
        (
            _worker_status(0, returncode=0, stderr=b""),
            _worker_status(1, returncode=0, stderr=b""),
        ),
    )

    class ProbePins:
        def __init__(self) -> None:
            self.close_calls = 0

        def require_path_identities(self) -> None:
            return None

        def close(self, _log: object) -> None:
            self.close_calls += 1

    class ProbeResources:
        def __init__(self, pins: ProbePins) -> None:
            self.pins = pins
            self.cleanup_calls = 0

        def cleanup(self, *, deadline: float) -> supervisor.CoordinatorSupervisorCleanupEvidence:
            assert deadline > 0.0
            self.cleanup_calls += 1
            self.pins.close(object())
            if cleanup_failure is not None:
                raise cleanup_failure
            return cleanup

    pins = ProbePins()
    resources = ProbeResources(pins)
    identity = supervisor._ParentIdentity(os.getpid(), os.geteuid(), os.getegid())
    executable = supervisor._ExecutableAuthority.capture(sys.executable)
    identity_checks = 0

    def require_identity(
        _config: CoordinatorProcessConfig,
        _identity: supervisor._ParentIdentity,
    ) -> None:
        nonlocal identity_checks
        identity_checks += 1
        if identity_checks == 2:
            raise primary

    monkeypatch.setattr(
        supervisor,
        "_validate_entrypoint",
        lambda *_args, **_kwargs: (identity, 1.0, executable),
    )
    monkeypatch.setattr(supervisor, "_pin_inputs", lambda _config: pins)
    monkeypatch.setattr(supervisor, "_build_parent_authority", lambda _config: object())
    monkeypatch.setattr(supervisor, "_require_parent_identity", require_identity)
    monkeypatch.setattr(
        supervisor,
        "_launch_session",
        lambda *_args, **_kwargs: resources,
    )
    return config, resources, pins, cleanup


@pytest.mark.parametrize(
    ("primary", "cleanup_interruption", "expected"),
    (
        (RuntimeError("ordinary prelaunch failure"), KeyboardInterrupt("cleanup"), "cleanup"),
        (GeneratorExit("primary cancellation"), KeyboardInterrupt("cleanup"), "primary"),
    ),
)
def test_prelaunch_pin_cleanup_preserves_cancellation_precedence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    primary: BaseException,
    cleanup_interruption: BaseException,
    expected: str,
) -> None:
    config = _config(tmp_path)
    identity = supervisor._ParentIdentity(os.getpid(), os.geteuid(), os.getegid())

    class ProbePins:
        def require_path_identities(self) -> None:
            return None

        def close(self, log: Any) -> None:
            log.record("closing prelaunch probe pins", cleanup_interruption)

    def fail_authority(_config: CoordinatorProcessConfig) -> object:
        raise primary

    monkeypatch.setattr(
        supervisor,
        "_validate_entrypoint",
        lambda *_args, **_kwargs: (identity, 1.0, object()),
    )
    monkeypatch.setattr(supervisor, "_pin_inputs", lambda _config: ProbePins())
    monkeypatch.setattr(supervisor, "_build_parent_authority", fail_authority)
    selected = cleanup_interruption if expected == "cleanup" else primary
    with pytest.raises(type(selected)) as captured:
        supervisor._run_supervised(
            config,
            target=None,
            executable=sys.executable,
            supervisor_timeout_seconds=1.0,
        )
    assert captured.value is selected


def test_postlaunch_identity_failure_cleans_once_and_is_precommit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    primary = supervisor.CoordinatorSupervisorProtocolError("identity drift")
    config, resources, pins, cleanup = _install_postlaunch_failure_probe(
        monkeypatch,
        tmp_path,
        primary=primary,
        cleanup_failure=None,
    )
    with pytest.raises(supervisor.CoordinatorPrecommitError) as captured:
        supervisor._run_supervised(
            config,
            target=None,
            executable=sys.executable,
            supervisor_timeout_seconds=1.0,
        )
    assert captured.value.classification is supervisor.CoordinatorCommitClassification.PRECOMMIT
    assert captured.value.cleanup is cleanup
    assert resources.cleanup_calls == 1
    assert pins.close_calls == 1


def test_secondary_cleanup_failure_becomes_incomplete_precommit_evidence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    primary = supervisor.CoordinatorSupervisorProtocolError("primary")
    secondary = RuntimeError("secondary cleanup detail")
    config, resources, pins, _cleanup_value = _install_postlaunch_failure_probe(
        monkeypatch,
        tmp_path,
        primary=primary,
        cleanup_failure=secondary,
    )
    with pytest.raises(supervisor.CoordinatorPrecommitError) as captured:
        supervisor._run_supervised(
            config,
            target=None,
            executable=sys.executable,
            supervisor_timeout_seconds=1.0,
        )
    assert captured.value.classification is supervisor.CoordinatorCommitClassification.PRECOMMIT
    assert not captured.value.cleanup.complete
    assert len(captured.value.cleanup.cleanup_errors) == 2
    assert all("RuntimeError" in error for error in captured.value.cleanup.cleanup_errors)
    assert resources.cleanup_calls == 2
    assert pins.close_calls == 2


@pytest.mark.parametrize(
    "primary",
    (KeyboardInterrupt(), SystemExit(17), GeneratorExit(), BaseException("cancel")),
)
def test_secondary_cleanup_failure_never_masks_cancellation_identity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    primary: BaseException,
) -> None:
    config, resources, pins, _cleanup_value = _install_postlaunch_failure_probe(
        monkeypatch,
        tmp_path,
        primary=primary,
        cleanup_failure=RuntimeError("secondary"),
    )
    with pytest.raises(type(primary)) as captured:
        supervisor._run_supervised(
            config,
            target=None,
            executable=sys.executable,
            supervisor_timeout_seconds=1.0,
        )
    assert captured.value is primary
    assert resources.cleanup_calls == 2
    assert pins.close_calls == 2


@pytest.mark.parametrize("secondary", (KeyboardInterrupt(), GeneratorExit()))
def test_cleanup_interruption_supersedes_ordinary_primary_after_retry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    secondary: BaseException,
) -> None:
    primary = supervisor.CoordinatorSupervisorProtocolError("primary")
    config, resources, pins, _cleanup_value = _install_postlaunch_failure_probe(
        monkeypatch,
        tmp_path,
        primary=primary,
        cleanup_failure=secondary,
    )
    with pytest.raises(type(secondary)) as captured:
        supervisor._run_supervised(
            config,
            target=None,
            executable=sys.executable,
            supervisor_timeout_seconds=1.0,
        )
    assert captured.value is secondary
    assert resources.cleanup_calls == 2
    assert pins.close_calls == 2


def test_fault_exit_contract_requires_sigkill_and_complete_bounded_stderr() -> None:
    target = supervisor.CoordinatorSIGKILLTarget(
        barrier=StepFaultBarrier.WORKER_BEFORE_LOCAL_COMMIT,
        worker_rank=0,
    )
    cleanup = _cleanup(
        _coordinator_status(
            returncode=1,
            stderr=b"shardlift-coordinator: coordinator session failed\n",
        ),
        (
            _worker_status(0, returncode=-signal.SIGKILL, stderr=b""),
            _worker_status(
                1,
                returncode=1,
                stderr=b"shardlift-worker: worker session failed\n",
            ),
        ),
    )
    assert supervisor._require_fault_cleanup(
        cleanup,
        target=target,
        expected_world_size=2,
    ) == (5_001, -9)

    truncated = replace(cleanup.workers[0], stderr_truncated=True)
    with pytest.raises(supervisor.CoordinatorSupervisorProtocolError, match="truncated"):
        supervisor._require_fault_cleanup(
            replace(cleanup, workers=(truncated, cleanup.workers[1])),
            target=target,
            expected_world_size=2,
        )


def _forged_step_channel_bytes(
    rank: object,
    sent_frame_bytes: object,
    received_frame_bytes: object,
) -> StepChannelByteEvidence:
    value = object.__new__(StepChannelByteEvidence)
    object.__setattr__(value, "rank", rank)
    object.__setattr__(value, "sent_frame_bytes", sent_frame_bytes)
    object.__setattr__(value, "received_frame_bytes", received_frame_bytes)
    return value


def _channel_gate_evidence(
    *,
    step_channel_bytes: tuple[StepChannelByteEvidence, ...] | None = None,
    worker_totals: tuple[tuple[object, object, object], ...] | None = None,
    cleanup_errors: tuple[str, ...] = (),
) -> CoordinatorChannelEvidence:
    evidence = object.__new__(CoordinatorChannelEvidence)
    object.__setattr__(evidence, "context", SimpleNamespace(world_size=2))
    object.__setattr__(
        evidence,
        "step_channel_bytes",
        step_channel_bytes
        if step_channel_bytes is not None
        else (
            _forged_step_channel_bytes(0, 101, 103),
            _forged_step_channel_bytes(1, 107, 109),
        ),
    )
    totals = worker_totals or ((0, 201, 203), (1, 207, 211))
    object.__setattr__(
        evidence,
        "snapshot",
        SimpleNamespace(
            acceptance_complete=True,
            cleanup_attempted=True,
            cleanup_complete=True,
            cleanup_errors=cleanup_errors,
            cleanup_errors_truncated=False,
            workers=tuple(
                SimpleNamespace(
                    rank=rank,
                    sent_frame_bytes=sent_frame_bytes,
                    received_frame_bytes=received_frame_bytes,
                )
                for rank, sent_frame_bytes, received_frame_bytes in totals
            ),
        ),
    )
    return evidence


def test_parent_clean_channel_gate_accepts_exact_bounded_step_telemetry() -> None:
    supervisor._require_clean_channel_evidence(_channel_gate_evidence())


def test_parent_clean_channel_gate_rejects_codec_valid_cleanup_warning() -> None:
    evidence = _channel_gate_evidence(cleanup_errors=("warning",))
    with pytest.raises(supervisor.CoordinatorSupervisorProtocolError, match="independently clean"):
        supervisor._require_clean_channel_evidence(evidence)


@pytest.mark.parametrize(
    "case",
    (
        "missing-rank",
        "duplicate-rank",
        "none",
        "zero-sent",
        "zero-received",
        "bool-sent",
        "bool-received",
        "sent-equals-total",
        "received-exceeds-total",
        "final-sent-none",
        "final-received-bool",
        "worker-rank-mismatch",
    ),
)
def test_parent_clean_channel_gate_rejects_incomplete_or_unbounded_step_telemetry(
    case: str,
) -> None:
    steps: tuple[StepChannelByteEvidence, ...] = (
        _forged_step_channel_bytes(0, 101, 103),
        _forged_step_channel_bytes(1, 107, 109),
    )
    totals: tuple[tuple[object, object, object], ...] = (
        (0, 201, 203),
        (1, 207, 211),
    )
    if case == "missing-rank":
        steps = steps[:1]
    elif case == "duplicate-rank":
        steps = (steps[0], _forged_step_channel_bytes(0, 107, 109))
    elif case == "none":
        steps = (_forged_step_channel_bytes(0, None, None), steps[1])
    elif case == "zero-sent":
        steps = (_forged_step_channel_bytes(0, 0, 103), steps[1])
    elif case == "zero-received":
        steps = (_forged_step_channel_bytes(0, 101, 0), steps[1])
    elif case == "bool-sent":
        steps = (_forged_step_channel_bytes(0, True, 103), steps[1])
    elif case == "bool-received":
        steps = (_forged_step_channel_bytes(0, 101, True), steps[1])
    elif case == "sent-equals-total":
        steps = (_forged_step_channel_bytes(0, 201, 103), steps[1])
    elif case == "received-exceeds-total":
        steps = (_forged_step_channel_bytes(0, 101, 204), steps[1])
    elif case == "final-sent-none":
        totals = ((0, None, 203), totals[1])
    elif case == "final-received-bool":
        totals = ((0, 201, True), totals[1])
    elif case == "worker-rank-mismatch":
        totals = ((1, 201, 203), totals[1])
    else:
        raise AssertionError(f"unhandled case: {case}")

    evidence = _channel_gate_evidence(
        step_channel_bytes=steps,
        worker_totals=totals,
    )
    with pytest.raises(
        supervisor.CoordinatorSupervisorProtocolError,
        match=r"step channel telemetry|step bytes",
    ):
        supervisor._require_clean_channel_evidence(evidence)


def test_parent_clean_channel_gate_requires_an_exact_step_telemetry_tuple() -> None:
    evidence = _channel_gate_evidence()
    object.__setattr__(
        evidence,
        "step_channel_bytes",
        list(evidence.step_channel_bytes),
    )
    with pytest.raises(
        supervisor.CoordinatorSupervisorProtocolError,
        match="exact per-rank step channel telemetry",
    ):
        supervisor._require_clean_channel_evidence(evidence)


def test_execution_error_class_mapping_is_closed() -> None:
    assert (
        supervisor._execution_error(supervisor.CoordinatorCommitClassification.PRECOMMIT)
        is supervisor.CoordinatorPrecommitError
    )
    assert (
        supervisor._execution_error(supervisor.CoordinatorCommitClassification.UNCERTAIN)
        is supervisor.CoordinatorCommitUncertainError
    )
    assert (
        supervisor._execution_error(supervisor.CoordinatorCommitClassification.POSTCOMMIT)
        is supervisor.CoordinatorPostcommitError
    )


def test_run_supervised_scripted_normal_lifecycle_returns_exact_evidence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cleanup = _successful_cleanup()
    harness = _install_scripted_supervision(monkeypatch, tmp_path, cleanup=cleanup)

    result = supervisor._run_supervised(
        harness.config,
        target=None,
        executable=sys.executable,
        supervisor_timeout_seconds=2.0,
    )

    assert type(result) is supervisor.CoordinatorStepEvidence
    step = result
    assert step.trusted_ready == harness.ready
    assert step.roster == harness.roster
    assert step.accepted_evidence_sha256 == harness.accepted_digest
    assert step.candidate_wire == harness.candidate_wire
    assert step.candidate is harness.candidate
    assert step.channel_evidence_wire == harness.evidence_wire
    assert step.channel_evidence is harness.channel_evidence
    assert step.done_observed
    assert step.cleanup is cleanup
    assert harness.transcript.accepted_kinds == [
        CoordinatorLifecycleKind.COMMITTED,
        CoordinatorLifecycleKind.CHANNEL_EVIDENCE,
        CoordinatorLifecycleKind.DONE,
    ]
    assert harness.transcript.channel_wires == [harness.evidence_wire]
    assert harness.pins.require_calls == 4
    assert len(harness.resources.cleanup_calls) == 1
    assert harness.resources.lifecycle_eof_calls == 1
    assert harness.resources.natural_wait_calls == 1
    child = harness.resources.child
    assert child is not None and child.sigkill_calls == 0
    assert harness.resources.worker_pidfds.sigkill_calls == []


@pytest.mark.parametrize(
    (
        "barrier",
        "worker_rank",
        "classification",
        "acknowledged_events",
        "candidate_retained",
        "coordinator_target",
    ),
    (
        (
            StepFaultBarrier.COORDINATOR_AFTER_ALL_GRADIENT_READY,
            None,
            supervisor.CoordinatorCommitClassification.PRECOMMIT,
            0,
            False,
            True,
        ),
        (
            StepFaultBarrier.COORDINATOR_AFTER_COMMIT_ACKS,
            None,
            supervisor.CoordinatorCommitClassification.UNCERTAIN,
            1,
            True,
            True,
        ),
        (
            StepFaultBarrier.WORKER_AFTER_LOCAL_COMMIT_BEFORE_ACK,
            1,
            supervisor.CoordinatorCommitClassification.UNCERTAIN,
            1,
            True,
            False,
        ),
    ),
)
def test_run_supervised_scripted_sigkill_trajectories_use_exact_fault_script(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    barrier: StepFaultBarrier,
    worker_rank: int | None,
    classification: supervisor.CoordinatorCommitClassification,
    acknowledged_events: int,
    candidate_retained: bool,
    coordinator_target: bool,
) -> None:
    target = supervisor.CoordinatorSIGKILLTarget(
        barrier=barrier,
        worker_rank=worker_rank,
    )
    cleanup = _scripted_fault_cleanup(target)
    harness = _install_scripted_supervision(monkeypatch, tmp_path, cleanup=cleanup)

    def accept_fault_event(
        resources: object,
        script: supervisor._FaultScript,
        *,
        candidate_root: str | None,
        deadline: float,
    ) -> bool:
        assert resources is harness.resources
        assert deadline > 0.0
        scripted_barrier = script._barriers()[len(script.events)]
        event = script._expected(scripted_barrier, candidate_root=candidate_root)
        packet = encode_step_fault_event(event)
        return script.accept(packet, event, candidate_root=candidate_root)

    monkeypatch.setattr(supervisor, "_accept_fault_event", accept_fault_event)
    result = supervisor._run_supervised(
        harness.config,
        target=target,
        executable=sys.executable,
        supervisor_timeout_seconds=2.0,
    )

    assert type(result) is supervisor.CoordinatorSIGKILLEvidence
    evidence = result
    assert evidence.target is target
    assert evidence.classification is classification
    assert evidence.acknowledged_events == acknowledged_events
    assert len(evidence.fault_events) == acknowledged_events + 1
    assert evidence.cleanup is cleanup
    assert (evidence.candidate_wire is not None) is candidate_retained
    assert (evidence.candidate is not None) is candidate_retained
    control = harness.resources.fault_control
    assert control is not None
    assert control.eof_calls == 1
    assert control.acknowledged_packets == list(evidence.fault_packets[:-1])
    child = harness.resources.child
    assert child is not None
    assert child.sigkill_calls == int(coordinator_target)
    if coordinator_target:
        assert harness.resources.worker_pidfds.sigkill_calls == []
        assert evidence.target_pid == child.pid
    else:
        assert harness.resources.worker_pidfds.sigkill_calls == [
            (cast(int, worker_rank), harness.resources.processes)
        ]
        assert evidence.target_pid == harness.roster.workers[cast(int, worker_rank)].pid
    assert len(harness.resources.cleanup_calls) == 1
    assert harness.resources.lifecycle_eof_calls == 1
    assert harness.resources.natural_wait_calls == 1


@pytest.mark.parametrize(
    ("case", "error_type", "classification"),
    (
        (
            "accepted-after-acceptance",
            supervisor.CoordinatorPrecommitError,
            supervisor.CoordinatorCommitClassification.PRECOMMIT,
        ),
        (
            "accepted-before-go",
            supervisor.CoordinatorPrecommitError,
            supervisor.CoordinatorCommitClassification.PRECOMMIT,
        ),
        (
            "missing-reader",
            supervisor.CoordinatorCommitUncertainError,
            supervisor.CoordinatorCommitClassification.UNCERTAIN,
        ),
        (
            "wrong-committed",
            supervisor.CoordinatorCommitUncertainError,
            supervisor.CoordinatorCommitClassification.UNCERTAIN,
        ),
        (
            "wrong-channel-evidence",
            supervisor.CoordinatorPostcommitError,
            supervisor.CoordinatorCommitClassification.POSTCOMMIT,
        ),
        (
            "wrong-done",
            supervisor.CoordinatorPostcommitError,
            supervisor.CoordinatorCommitClassification.POSTCOMMIT,
        ),
    ),
)
def test_run_supervised_scripted_protocol_gaps_are_classified_at_latch_boundary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case: str,
    error_type: type[supervisor.CoordinatorSupervisorExecutionError],
    classification: supervisor.CoordinatorCommitClassification,
) -> None:
    cleanup = _successful_cleanup()
    harness = _install_scripted_supervision(monkeypatch, tmp_path, cleanup=cleanup)
    digest_calls = 0

    if case in ("accepted-after-acceptance", "accepted-before-go"):

        def expected_digest(context: ChannelEvidenceContext) -> str:
            nonlocal digest_calls
            assert context is harness.context
            digest_calls += 1
            if case == "accepted-before-go" and digest_calls == 1:
                return harness.accepted_digest
            return "0" * 64

        monkeypatch.setattr(
            supervisor,
            "expected_accepted_worker_evidence_sha256",
            expected_digest,
        )
    elif case == "missing-reader":
        harness.resources.reader = None
    elif case == "wrong-committed":
        harness.frames["receiving COMMITTED"] = SimpleNamespace(
            kind=CoordinatorLifecycleKind.DONE,
            payload=None,
        )
    elif case == "wrong-channel-evidence":
        harness.frames["receiving CHANNEL_EVIDENCE"] = SimpleNamespace(
            kind=CoordinatorLifecycleKind.DONE,
            payload=None,
        )
    elif case == "wrong-done":
        harness.frames["receiving DONE"] = SimpleNamespace(
            kind=CoordinatorLifecycleKind.COMMITTED,
            payload=None,
        )
    else:
        raise AssertionError(f"unhandled case: {case}")

    with pytest.raises(error_type) as captured:
        supervisor._run_supervised(
            harness.config,
            target=None,
            executable=sys.executable,
            supervisor_timeout_seconds=2.0,
        )
    assert captured.value.classification is classification
    assert captured.value.cleanup is cleanup
    assert len(harness.resources.cleanup_calls) == 1
    child = harness.resources.child
    assert child is not None and child.sigkill_calls == 0
    assert harness.resources.worker_pidfds.sigkill_calls == []
    if case == "accepted-after-acceptance":
        assert digest_calls == 1
    elif case == "accepted-before-go":
        assert digest_calls == 2


def test_run_supervised_deferred_cleanup_start_interruption_wins(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cleanup = _successful_cleanup()
    harness = _install_scripted_supervision(monkeypatch, tmp_path, cleanup=cleanup)
    primary = RuntimeError("injected ordinary supervision failure")
    interruption = KeyboardInterrupt("injected deferred cleanup start interruption")

    def fail_trusted_ready(*_args: object, **_kwargs: object) -> Any:
        raise primary

    def interrupt_deferred_start(_resources: object, _cleanup: object) -> None:
        raise interruption

    monkeypatch.setattr(supervisor, "_trusted_ready", fail_trusted_ready)
    monkeypatch.setattr(
        supervisor,
        "_start_deferred_session_cleanup",
        interrupt_deferred_start,
    )
    with pytest.raises(KeyboardInterrupt) as captured:
        supervisor._run_supervised(
            harness.config,
            target=None,
            executable=sys.executable,
            supervisor_timeout_seconds=2.0,
        )
    assert captured.value is interruption
    assert len(harness.resources.cleanup_calls) == 1


@pytest.mark.parametrize(
    "case",
    ("running-errors", "running-expired", "terminal-errors", "terminal-expired"),
)
def test_session_cleanup_exercises_worker_grace_and_signal_error_paths(
    tmp_path: Path,
    case: str,
) -> None:
    live_worker = replace(
        _worker_status(0, returncode=0, stderr=b""),
        running=True,
        returncode=None,
        stderr_complete=False,
    )

    class ScriptedWaitProcesses(_ProbeProcessSet):
        def wait(self, rank: int, *, timeout_seconds: float) -> WorkerStatus:
            if case.endswith("errors"):
                raise RuntimeError("worker wait failed")
            return super().wait(rank, timeout_seconds=timeout_seconds)

    processes = ScriptedWaitProcesses((live_worker,))
    worker_pidfds = _ProbeWorkerPidfds(
        processes,
        ((0, live_worker.pid),),
        signal_failures=2 if case.endswith("errors") else 1,
    )
    child = _ProbeCoordinatorChild(
        returncode=None if case.startswith("running") else 0,
    )
    pins = _ProbePins(((),))
    resources = supervisor._SessionResources(
        config=_config(tmp_path),
        pins=cast(Any, pins),
        processes=cast(Any, processes),
        worker_pidfds=cast(Any, worker_pidfds),
        child=cast(Any, child),
    )
    deadline = 0.0 if case.endswith("expired") else time.monotonic() + 1.0

    evidence = resources.cleanup(deadline=deadline)

    assert worker_pidfds.signal_calls[0] == (0, signal.SIGTERM)
    assert any(
        operation in "\n".join(evidence.cleanup_errors)
        for operation in ("terminating worker", "waiting for worker", "worker cleanup grace")
    )
    if case.endswith("errors"):
        assert processes.status(0).running
        assert worker_pidfds.signal_calls[-1] == (0, signal.SIGKILL)
        assert not evidence.all_reaped
    else:
        assert processes.status(0).returncode == -signal.SIGKILL
        assert evidence.all_reaped


def test_session_cleanup_quarantines_every_live_evidence_accessor_failure(
    tmp_path: Path,
) -> None:
    class FailingEndpoint:
        closed = False

        def close(self) -> None:
            raise RuntimeError("endpoint close failed")

    class FailingProcesses:
        @property
        def statuses(self) -> tuple[WorkerStatus, ...]:
            raise RuntimeError("statuses failed")

        def close(self) -> tuple[WorkerStatus, ...]:
            raise RuntimeError("process close failed")

        @property
        def closed(self) -> bool:
            raise RuntimeError("closed failed")

        @property
        def owned_identities(self) -> tuple[tuple[int, int], ...]:
            raise RuntimeError("ownership failed")

    class FailingPidfds:
        closed = False

        @property
        def identities(self) -> tuple[tuple[int, int], ...]:
            raise RuntimeError("pidfd identities failed")

    class FailingChild:
        pidfd_closed = False
        process = SimpleNamespace(returncode=0)

        def running(self) -> bool:
            return False

        def status(self) -> supervisor.CoordinatorChildStatus:
            raise RuntimeError("coordinator status failed")

    pins = _ProbePins(((),))
    endpoint = FailingEndpoint()
    resources = supervisor._SessionResources(
        config=_config(tmp_path),
        pins=cast(Any, pins),
        processes=cast(Any, FailingProcesses()),
        worker_pidfds=cast(Any, FailingPidfds()),
        child=cast(Any, FailingChild()),
        reader=cast(Any, endpoint),
        writer=cast(Any, endpoint),
        fault_control=cast(Any, endpoint),
    )

    evidence = resources.cleanup(deadline=time.monotonic() + 1.0)

    errors = "\n".join(evidence.cleanup_errors)
    assert not evidence.complete
    assert evidence.workers == ()
    assert evidence.coordinator is None
    for operation in (
        "collecting launched worker ranks",
        "closing worker process set",
        "collecting worker statuses",
        "closing coordinator output",
        "closing fault control",
        "collecting coordinator status",
        "checking worker process-set closure",
        "collecting worker process ownership",
        "collecting worker pidfd authority",
        "cross-checking worker process ownership",
    ):
        assert operation in errors


def test_session_cleanup_retains_pidfd_close_and_runtime_inspection_failures(
    tmp_path: Path,
) -> None:
    class CloseFailingChild(_ProbeCoordinatorChild):
        def close_pidfd(self) -> None:
            raise RuntimeError("coordinator pidfd close failed")

    class NamesFailingPins(_ProbePins):
        def names(self) -> tuple[str, ...]:
            raise RuntimeError("runtime names failed")

    child = CloseFailingChild(returncode=0)
    processes = _ProbeProcessSet(())
    worker_pidfds = _ProbeWorkerPidfds(processes, ())
    pins = NamesFailingPins(((),))
    resources = supervisor._SessionResources(
        config=_config(tmp_path),
        pins=cast(Any, pins),
        processes=cast(Any, processes),
        worker_pidfds=cast(Any, worker_pidfds),
        child=cast(Any, child),
    )

    evidence = resources.cleanup(deadline=time.monotonic() + 1.0)

    assert evidence.all_reaped
    assert not evidence.coordinator_pidfd_closed
    assert not evidence.runtime_empty
    assert not evidence.complete
    errors = "\n".join(evidence.cleanup_errors)
    assert "closing coordinator pidfd" in errors
    assert "inspecting runtime cleanup" in errors


def test_deferred_coordinator_reap_suppresses_poll_signal_wait_and_drain_failures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Process:
        pid = 51_001

        def __init__(self) -> None:
            self.poll_calls = 0

        def poll(self) -> int | None:
            self.poll_calls += 1
            if self.poll_calls in (1, 2):
                raise RuntimeError("poll failed")
            return 0

        def wait(self, timeout: float | None = None) -> int:
            raise subprocess.TimeoutExpired(("probe",), 0.0 if timeout is None else timeout)

    class Authority:
        closed = False

        def fileno(self) -> int:
            return 41

        def close(self) -> None:
            raise KeyboardInterrupt("authority close interrupted")

    class Drain:
        def join_until(self, deadline: float) -> bool:
            del deadline
            raise SystemExit(51)

    process = Process()
    monkeypatch.setattr(
        signal,
        "pidfd_send_signal",
        lambda *_args: (_ for _ in ()).throw(ProcessLookupError()),
    )

    supervisor._deferred_coordinator_reap(
        cast(Any, process),
        cast(Any, Authority()),
        cast(Any, Drain()),
        None,
    )

    assert process.poll_calls == 3


def test_deferred_coordinator_reap_retries_generic_signal_and_wait_failures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Process:
        pid = 51_002

        def __init__(self) -> None:
            self.poll_calls = 0

        def poll(self) -> int | None:
            self.poll_calls += 1
            return None if self.poll_calls == 1 else 0

        def wait(self, timeout: float | None = None) -> int:
            del timeout
            raise RuntimeError("wait failed")

    class Authority:
        closed = False

        def fileno(self) -> int:
            return 42

        def close(self) -> None:
            self.closed = True

    waits: list[float | None] = []
    monkeypatch.setattr(
        signal,
        "pidfd_send_signal",
        lambda *_args: (_ for _ in ()).throw(RuntimeError("signal failed")),
    )
    monkeypatch.setattr(threading.Event, "wait", lambda _self, timeout=None: waits.append(timeout))
    authority = Authority()

    supervisor._deferred_coordinator_reap(
        cast(Any, Process()),
        cast(Any, authority),
        None,
        None,
    )

    assert waits == [0.05]
    assert authority.closed


def test_deferred_coordinator_reap_closes_unclaimed_stderr_best_effort() -> None:
    class Process:
        pid = 51_003

        def poll(self) -> int:
            return 0

    class Stderr:
        def __init__(self) -> None:
            self.close_calls = 0

        def close(self) -> None:
            self.close_calls += 1
            raise RuntimeError("stderr close failed")

    stderr = Stderr()
    supervisor._deferred_coordinator_reap(cast(Any, Process()), None, None, cast(Any, stderr))
    assert stderr.close_calls == 1


def test_registered_coordinator_reaper_identity_checks_are_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    process = SimpleNamespace(pid=51_004)
    ownership = (cast(Any, process), None, None, None)
    other = (cast(Any, process), None, None, None)
    key = id(process)
    monkeypatch.setattr(supervisor, "_deferred_coordinator_reap", lambda *_args: None)
    supervisor._DEFERRED_COORDINATOR_OWNERS[key] = other
    try:
        supervisor._run_registered_coordinator_reaper(key, ownership)
        assert supervisor._DEFERRED_COORDINATOR_OWNERS[key] is other
        supervisor._start_deferred_coordinator_reaper(*cast(Any, other))
        assert supervisor._DEFERRED_COORDINATOR_OWNERS[key] is other
    finally:
        supervisor._DEFERRED_COORDINATOR_OWNERS.pop(key, None)


def test_direct_child_method_failures_are_typed_without_real_processes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Descriptor:
        def __init__(self, *, closed: bool = False) -> None:
            self.closed = closed

        def fileno(self) -> int:
            return 43

        def close(self) -> None:
            self.closed = True

    class Drain:
        def __init__(self) -> None:
            self.join_calls = 0

        def join_until(self, deadline: float) -> bool:
            del deadline
            self.join_calls += 1
            return True

        def snapshot(self) -> tuple[bytes, int, bool, bool, str | None]:
            return b"", 0, False, True, None

    class Process:
        pid = 52_001

        def __init__(self, returncode: int | None) -> None:
            self.returncode = returncode
            self.poll_calls = 0
            self.wait_error: BaseException | None = None
            self.leave_returncode_unset = False

        def poll(self) -> int | None:
            self.poll_calls += 1
            return self.returncode

        def wait(self, timeout: float | None = None) -> int:
            del timeout
            if self.wait_error is not None:
                raise self.wait_error
            if not self.leave_returncode_unset:
                self.returncode = 0
            return 0

    descriptor = Descriptor()
    drain = Drain()
    terminal = supervisor._DirectCoordinatorChild(
        cast(Any, Process(0)),
        ("probe",),
        cast(Any, drain),
        cast(Any, descriptor),
    )
    with pytest.raises(supervisor.CoordinatorSupervisorProtocolError, match="inexact type"):
        terminal.require_executable(cast(Any, object()))
    authority = supervisor._ExecutableAuthority(
        sys.executable,
        1,
        1,
        os.geteuid(),
        os.getegid(),
    )
    with pytest.raises(supervisor.CoordinatorSupervisorProtocolError, match="exited before"):
        terminal.require_executable(authority)
    with pytest.raises(supervisor.CoordinatorSupervisorProtocolError, match="not live"):
        terminal.deliberate_sigkill()
    terminal.send_cleanup_signal(signal.SIGTERM)

    live_process = Process(None)
    live = supervisor._DirectCoordinatorChild(
        cast(Any, live_process),
        ("probe",),
        cast(Any, drain),
        cast(Any, Descriptor()),
    )
    monkeypatch.setattr(supervisor._DirectCoordinatorChild, "_pidfd_exited", lambda _self: False)
    monkeypatch.setattr(
        signal,
        "pidfd_send_signal",
        lambda *_args: (_ for _ in ()).throw(ProcessLookupError()),
    )
    live.send_cleanup_signal(signal.SIGTERM)
    assert live_process.poll_calls >= 2
    monkeypatch.setattr(
        signal,
        "pidfd_send_signal",
        lambda *_args: (_ for _ in ()).throw(OSError("signal failed")),
    )
    with pytest.raises(supervisor.CoordinatorSupervisorCleanupError, match="could not signal"):
        live.send_cleanup_signal(signal.SIGTERM)
    with pytest.raises(supervisor.CoordinatorSupervisorProtocolError, match="could not SIGKILL"):
        live.deliberate_sigkill()

    timeout_process = Process(None)
    timeout_process.wait_error = subprocess.TimeoutExpired(("probe",), 1.0)
    timeout_child = supervisor._DirectCoordinatorChild(
        cast(Any, timeout_process),
        ("probe",),
        cast(Any, drain),
        cast(Any, Descriptor()),
    )
    with pytest.raises(supervisor.CoordinatorSupervisorTimeoutError, match="timed out"):
        timeout_child.wait_until(time.monotonic() + 1.0)
    os_error_process = Process(None)
    os_error_process.wait_error = OSError("wait failed")
    os_error_child = supervisor._DirectCoordinatorChild(
        cast(Any, os_error_process),
        ("probe",),
        cast(Any, drain),
        cast(Any, Descriptor()),
    )
    with pytest.raises(supervisor.CoordinatorSupervisorCleanupError, match="could not reap"):
        os_error_child.wait_until(time.monotonic() + 1.0)
    odd_process = Process(None)
    odd_process.leave_returncode_unset = True
    odd_child = supervisor._DirectCoordinatorChild(
        cast(Any, odd_process),
        ("probe",),
        cast(Any, drain),
        cast(Any, Descriptor()),
    )
    before = drain.join_calls
    assert odd_child.wait_until(time.monotonic() + 1.0) == 0
    assert drain.join_calls == before


def test_direct_child_detects_exit_during_executable_verification(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    process = SimpleNamespace(pid=52_002, returncode=None, poll=lambda: None)
    descriptor = SimpleNamespace(closed=False, fileno=lambda: 44, close=lambda: None)
    drain = SimpleNamespace()
    child = supervisor._DirectCoordinatorChild(
        cast(Any, process),
        ("probe",),
        cast(Any, drain),
        cast(Any, descriptor),
    )
    exits = iter((False, True))
    monkeypatch.setattr(
        supervisor._DirectCoordinatorChild,
        "_pidfd_exited",
        lambda _self: next(exits),
    )
    authority = supervisor._ExecutableAuthority(
        sys.executable,
        1,
        1,
        os.geteuid(),
        os.getegid(),
    )
    monkeypatch.setattr(
        supervisor._ExecutableAuthority,
        "require_process_executable",
        lambda _self, _pid: None,
    )

    with pytest.raises(supervisor.CoordinatorSupervisorProtocolError, match="exited during"):
        child.require_executable(authority)


@pytest.mark.parametrize("case", ("popen", "invalid-pid", "missing-stderr", "unpinned"))
def test_direct_launch_rejects_pre_authority_failures_without_real_processes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case: str,
) -> None:
    class Stderr:
        def __init__(self) -> None:
            self.closed = False

        def close(self) -> None:
            self.closed = True

    class Process:
        def __init__(self) -> None:
            self.pid: Any = 0 if case == "invalid-pid" else 62_001
            self.stderr: Any = None if case == "missing-stderr" else Stderr()
            self.returncode: int | None = 0

        def poll(self) -> int | None:
            return self.returncode

        def wait(self, timeout: float | None = None) -> int:
            del timeout
            return 0

    process = Process()
    primary = RuntimeError("popen failed")
    monkeypatch.setattr(
        subprocess,
        "Popen",
        (
            (lambda *_args, **_kwargs: (_ for _ in ()).throw(primary))
            if case == "popen"
            else (lambda *_args, **_kwargs: process)
        ),
    )
    if case in ("missing-stderr", "unpinned"):
        monkeypatch.setattr(
            os,
            "pidfd_open",
            lambda *_args: (_ for _ in ()).throw(OSError("pidfd unavailable")),
        )

    expected: type[BaseException]
    if case == "unpinned":
        expected = supervisor._UnpinnedCoordinatorChildError
    elif case == "popen":
        expected = RuntimeError
    else:
        expected = supervisor.CoordinatorSupervisorError
    with pytest.raises(expected) as captured:
        supervisor._DirectCoordinatorChild.launch(
            _config(tmp_path),
            child_input_fd=70,
            child_output_fd=71,
            step_fault_fd=None,
            executable=sys.executable,
        )

    if case == "unpinned":
        error = cast(supervisor._UnpinnedCoordinatorChildError, captured.value)
        assert cast(object, error.process) is process
        assert cast(object, error.stderr) is process.stderr
        assert error.argv
        cast(Stderr, process.stderr).close()
    elif case == "invalid-pid":
        assert "invalid PID" in str(captured.value)
        assert process.stderr.closed
    elif case == "missing-stderr":
        assert "stderr pipe" in str(captured.value)
    else:
        assert captured.value is primary


def test_direct_launch_rollback_quarantines_poll_wait_stderr_and_pidfd_failures(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    primary = RuntimeError("duplication failed")

    class Stderr:
        def __init__(self) -> None:
            self.close_calls = 0

        def close(self) -> None:
            self.close_calls += 1
            raise RuntimeError("stderr close failed")

    class Process:
        pid = 62_010

        def __init__(self) -> None:
            self.stderr = Stderr()
            self.returncode: int | None = None
            self.poll_calls = 0

        def poll(self) -> int | None:
            self.poll_calls += 1
            raise RuntimeError(f"poll failure {self.poll_calls}")

        def wait(self, timeout: float | None = None) -> int:
            del timeout
            raise RuntimeError("wait failure")

    class Owner:
        def __init__(self, descriptor: int) -> None:
            self.descriptor = descriptor
            self.closed = False

        def fileno(self) -> int:
            return self.descriptor

        def take(self) -> int:
            self.closed = True
            return self.descriptor

        def close(self) -> None:
            raise RuntimeError("owner close failed")

    process = Process()
    monkeypatch.setattr(subprocess, "Popen", lambda *_args, **_kwargs: process)
    monkeypatch.setattr(supervisor, "_OwnedRawFD", Owner)
    monkeypatch.setattr(os, "pidfd_open", lambda *_args: 72)
    monkeypatch.setattr(os, "set_inheritable", lambda *_args: None)
    monkeypatch.setattr(
        os,
        "dup",
        lambda _fd: (_ for _ in ()).throw(primary),
    )
    monkeypatch.setattr(
        signal,
        "pidfd_send_signal",
        lambda *_args: (_ for _ in ()).throw(ProcessLookupError()),
    )
    monkeypatch.setattr(supervisor, "_start_deferred_coordinator_reaper", lambda *_args: None)

    with pytest.raises(RuntimeError) as captured:
        supervisor._DirectCoordinatorChild.launch(
            _config(tmp_path),
            child_input_fd=73,
            child_output_fd=74,
            step_fault_fd=None,
            executable=sys.executable,
        )

    assert captured.value is primary
    assert process.poll_calls == 2
    assert process.stderr.close_calls == 1


def test_direct_launch_rollback_drains_terminal_child_after_constructor_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    primary = RuntimeError("child construction failed")

    class Stderr:
        def close(self) -> None:
            return None

    class Process:
        pid = 62_020
        stderr = Stderr()
        returncode = 0

        def poll(self) -> int:
            return 0

        def wait(self, timeout: float | None = None) -> int:
            del timeout
            return 0

    class Drain:
        def __init__(self, _stderr: object, *, limit: int, name: str) -> None:
            assert limit > 0 and name

        def join_until(self, _deadline: float) -> bool:
            raise RuntimeError("drain join failed")

    process = Process()
    monkeypatch.setattr(subprocess, "Popen", lambda *_args, **_kwargs: process)
    monkeypatch.setattr(
        os,
        "pidfd_open",
        lambda *_args: os.open(os.devnull, os.O_RDONLY | os.O_CLOEXEC),
    )
    monkeypatch.setattr(
        signal,
        "pidfd_send_signal",
        lambda *_args: (_ for _ in ()).throw(ProcessLookupError()),
    )
    monkeypatch.setattr(supervisor, "_BoundedStderrDrain", Drain)
    monkeypatch.setattr(
        supervisor._DirectCoordinatorChild,
        "__init__",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(primary),
    )

    with pytest.raises(RuntimeError) as captured:
        supervisor._DirectCoordinatorChild.launch(
            _config(tmp_path),
            child_input_fd=75,
            child_output_fd=76,
            step_fault_fd=None,
            executable=sys.executable,
        )
    assert captured.value is primary


def test_direct_launch_rejects_missing_stderr_after_pidfd_setup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Process:
        pid = 62_030
        stderr = None
        returncode = 0

        def poll(self) -> int:
            return 0

        def wait(self, timeout: float | None = None) -> int:
            del timeout
            return 0

    monkeypatch.setattr(subprocess, "Popen", lambda *_args, **_kwargs: Process())
    monkeypatch.setattr(
        os,
        "pidfd_open",
        lambda *_args: os.open(os.devnull, os.O_RDONLY | os.O_CLOEXEC),
    )
    monkeypatch.setattr(
        signal,
        "pidfd_send_signal",
        lambda *_args: (_ for _ in ()).throw(ProcessLookupError()),
    )

    with pytest.raises(supervisor.CoordinatorSupervisorError, match="stderr pipe"):
        supervisor._DirectCoordinatorChild.launch(
            _config(tmp_path),
            child_input_fd=77,
            child_output_fd=78,
            step_fault_fd=None,
            executable=sys.executable,
        )


def test_worker_pidfd_exact_signal_failure_contracts_are_typed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pidfds = supervisor._WorkerPidfds()
    with pytest.raises(supervisor.CoordinatorSupervisorCleanupError, match="no pinned"):
        pidfds.send_exact_signal(0, 61_001, signal.SIGTERM)

    descriptor = supervisor._OwnedRawFD(os.open(os.devnull, os.O_RDONLY | os.O_CLOEXEC))
    pidfds._descriptors[0] = descriptor
    pidfds._pids[0] = 61_001
    try:
        with pytest.raises(supervisor.CoordinatorSupervisorProtocolError, match="differs"):
            pidfds.send_exact_signal(0, 61_002, signal.SIGTERM)

        descriptor.close()
        with pytest.raises(supervisor.CoordinatorSupervisorCleanupError, match="closed"):
            pidfds.send_exact_signal(0, 61_001, signal.SIGTERM)

        replacement = supervisor._OwnedRawFD(os.open(os.devnull, os.O_RDONLY | os.O_CLOEXEC))
        pidfds._descriptors[0] = replacement
        monkeypatch.setattr(
            signal,
            "pidfd_send_signal",
            lambda *_args: (_ for _ in ()).throw(ProcessLookupError()),
        )
        with pytest.raises(ProcessLookupError):
            pidfds.send_exact_signal(0, 61_001, signal.SIGTERM)
        monkeypatch.setattr(
            signal,
            "pidfd_send_signal",
            lambda *_args: (_ for _ in ()).throw(OSError("probe signal failure")),
        )
        with pytest.raises(supervisor.CoordinatorSupervisorCleanupError, match="could not signal"):
            pidfds.send_exact_signal(0, 61_001, signal.SIGTERM)
    finally:
        supervisor._OwnedRawFD.close(pidfds._descriptors[0])


def test_worker_pidfd_deliberate_sigkill_rejects_missing_and_stale_authority(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pidfds = supervisor._WorkerPidfds()
    processes = SimpleNamespace(status=lambda _rank: _worker_status(0, returncode=0, stderr=b""))
    with pytest.raises(supervisor.CoordinatorSupervisorProtocolError, match="no pinned"):
        pidfds.deliberate_sigkill(0, cast(Any, processes))

    descriptor = supervisor._OwnedRawFD(os.open(os.devnull, os.O_RDONLY | os.O_CLOEXEC))
    pidfds._descriptors[0] = descriptor
    pidfds._pids[0] = 61_010
    try:
        with pytest.raises(supervisor.CoordinatorSupervisorProtocolError, match="not the live"):
            pidfds.deliberate_sigkill(0, cast(Any, processes))

        live = replace(
            _worker_status(0, returncode=0, stderr=b""),
            pid=61_010,
            running=True,
            returncode=None,
        )
        processes.status = lambda _rank: live

        class Poller:
            def register(self, *_args: object) -> None:
                return None

            def poll(self, _timeout: int) -> list[object]:
                return []

        monkeypatch.setattr(select, "poll", Poller)
        monkeypatch.setattr(
            supervisor._WorkerPidfds,
            "send_exact_signal",
            lambda *_args: (_ for _ in ()).throw(ProcessLookupError()),
        )
        with pytest.raises(
            supervisor.CoordinatorSupervisorProtocolError, match="could not SIGKILL"
        ):
            pidfds.deliberate_sigkill(0, cast(Any, processes))
    finally:
        descriptor.close()


def test_worker_pidfd_executable_verification_guards_both_identity_boundaries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pidfds = supervisor._WorkerPidfds()
    authority = supervisor._ExecutableAuthority(
        sys.executable,
        1,
        1,
        os.geteuid(),
        os.getegid(),
    )
    processes = SimpleNamespace(status=lambda _rank: _worker_status(0, returncode=0, stderr=b""))
    with pytest.raises(supervisor.CoordinatorSupervisorProtocolError, match="lacks pidfd"):
        pidfds.require_executable(0, cast(Any, processes), authority)

    descriptor = supervisor._OwnedRawFD(os.open(os.devnull, os.O_RDONLY | os.O_CLOEXEC))
    pidfds._descriptors[0] = descriptor
    pidfds._pids[0] = 61_020

    class Poller:
        def __init__(self) -> None:
            self.polls = iter(([], [object()]))

        def register(self, *_args: object) -> None:
            return None

        def poll(self, _timeout: int) -> list[object]:
            return next(self.polls)

    live = replace(
        _worker_status(0, returncode=0, stderr=b""),
        pid=61_020,
        running=True,
        returncode=None,
    )
    processes.status = lambda _rank: live
    monkeypatch.setattr(select, "poll", Poller)
    monkeypatch.setattr(
        supervisor._ExecutableAuthority,
        "require_process_executable",
        lambda _self, _pid: None,
    )
    try:
        with pytest.raises(supervisor.CoordinatorSupervisorProtocolError, match="exited during"):
            pidfds.require_executable(0, cast(Any, processes), authority)

        processes.status = lambda _rank: replace(live, pid=61_021)
        with pytest.raises(supervisor.CoordinatorSupervisorProtocolError, match="exited before"):
            pidfds.require_executable(0, cast(Any, processes), authority)
    finally:
        descriptor.close()


def test_worker_pidfd_cleanup_signal_and_close_record_terminal_failures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    descriptor = supervisor._OwnedRawFD(os.open(os.devnull, os.O_RDONLY | os.O_CLOEXEC))
    pidfds = supervisor._WorkerPidfds()
    pidfds._descriptors[0] = descriptor
    pidfds._pids[0] = 61_030
    live = replace(
        _worker_status(0, returncode=0, stderr=b""),
        pid=61_030,
        running=True,
        returncode=None,
    )
    status_calls = 0

    def status(_rank: int) -> WorkerStatus:
        nonlocal status_calls
        status_calls += 1
        return live

    monkeypatch.setattr(
        supervisor._WorkerPidfds,
        "send_exact_signal",
        lambda *_args: (_ for _ in ()).throw(ProcessLookupError()),
    )
    pidfds.send_cleanup_signal(0, signal.SIGTERM, cast(Any, SimpleNamespace(status=status)))
    assert status_calls == 2

    original_close = supervisor._OwnedRawFD.close

    def fail_close(_owner: supervisor._OwnedRawFD) -> None:
        raise KeyboardInterrupt("probe close interruption")

    monkeypatch.setattr(supervisor._OwnedRawFD, "close", fail_close)
    log = supervisor._CleanupLog()
    pidfds.close(log)
    assert log.interruption is not None
    original_close(descriptor)


def test_worker_pidfd_add_covers_low_descriptor_relocation_and_duplicate_rank(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import fcntl

    class FakeOwner:
        def __init__(self, descriptor: int) -> None:
            self.descriptor = descriptor
            self.closed = False

        def fileno(self) -> int:
            if self.closed:
                raise OSError("closed fake owner")
            return self.descriptor

        def take(self) -> int:
            result = self.fileno()
            self.closed = True
            return result

        def close(self) -> None:
            self.closed = True

    monkeypatch.setattr(supervisor, "_OwnedRawFD", FakeOwner)
    monkeypatch.setattr(os, "pidfd_open", lambda _pid, _flags: 2)
    monkeypatch.setattr(os, "set_inheritable", lambda *_args: None)
    monkeypatch.setattr(fcntl, "fcntl", lambda *_args: 63)
    pidfds = supervisor._WorkerPidfds()

    pidfds.add(0, 61_040)

    assert pidfds.identities == ((0, 61_040),)
    assert pidfds._descriptors[0].fileno() == 63
    with pytest.raises(supervisor.CoordinatorSupervisorProtocolError, match="already recorded"):
        pidfds.add(0, 61_041)


def test_worker_pidfd_add_rollback_quarantines_signal_close_and_note_failures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import fcntl

    class PrimaryFailure(RuntimeError):
        def add_note(self, _note: str) -> None:
            raise RuntimeError("note failure")

    class FakeOwner:
        created: ClassVar[list[FakeOwner]] = []

        def __init__(self, descriptor: int) -> None:
            self.descriptor = descriptor
            self.closed = False
            self.created.append(self)

        def fileno(self) -> int:
            return self.descriptor

        def take(self) -> int:
            return self.descriptor

        def close(self) -> None:
            if self.descriptor == 2 and len(self.created) == 2:
                raise PrimaryFailure("post-store rollback")
            self.closed = True
            raise RuntimeError("close failure")

    signals = iter((RuntimeError("signal failure"), ProcessLookupError()))

    def fail_signal(*_args: object) -> None:
        raise next(signals)

    monkeypatch.setattr(supervisor, "_OwnedRawFD", FakeOwner)
    monkeypatch.setattr(os, "pidfd_open", lambda _pid, _flags: 2)
    monkeypatch.setattr(os, "set_inheritable", lambda *_args: None)
    monkeypatch.setattr(fcntl, "fcntl", lambda *_args: 64)
    monkeypatch.setattr(signal, "pidfd_send_signal", fail_signal)
    pidfds = supervisor._WorkerPidfds()

    with pytest.raises(PrimaryFailure, match="post-store rollback"):
        pidfds.add(0, 61_050)

    assert not pidfds._pids
    assert not pidfds._descriptors


@pytest.mark.parametrize("failure", (OSError("pidfd unavailable"), AttributeError("no pidfd")))
def test_worker_pidfd_add_normalizes_linux_authority_failures(
    monkeypatch: pytest.MonkeyPatch,
    failure: BaseException,
) -> None:
    monkeypatch.setattr(
        os,
        "pidfd_open",
        lambda *_args: (_ for _ in ()).throw(failure),
    )
    with pytest.raises(supervisor.CoordinatorSupervisorError, match="authority is required"):
        supervisor._WorkerPidfds().add(0, 61_060)


class _FakeFaultEndpoint:
    def __init__(self) -> None:
        self.closed = False
        self.recv_result: object = (b"packet", [], 0, None)
        self.send_result: int | BaseException = 32
        self.close_error: BaseException | None = None

    def set_inheritable(self, _inheritable: bool) -> None:
        return None

    def settimeout(self, _timeout: float) -> None:
        return None

    def fileno(self) -> int:
        return 65

    def recvmsg(self, _size: int) -> Any:
        if isinstance(self.recv_result, BaseException):
            raise self.recv_result
        return self.recv_result

    def send(self, _packet: bytes) -> int:
        if isinstance(self.send_result, BaseException):
            raise self.send_result
        return self.send_result

    def close(self) -> None:
        self.closed = True
        if self.close_error is not None:
            raise self.close_error


def test_parent_fault_control_closed_and_receive_error_contracts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    endpoint = _FakeFaultEndpoint()
    control = supervisor._ParentFaultControl(cast(Any, endpoint))
    control.close()
    with pytest.raises(supervisor.CoordinatorSupervisorCleanupError, match="closed"):
        control.fileno()
    with pytest.raises(supervisor.CoordinatorSupervisorProtocolError, match="closed"):
        control.recv_event(deadline=time.monotonic() + 1.0)

    for error, expected in (
        (TimeoutError("receive timeout"), supervisor.CoordinatorSupervisorTimeoutError),
        (OSError("receive error"), supervisor.CoordinatorSupervisorProtocolError),
    ):
        endpoint = _FakeFaultEndpoint()
        endpoint.recv_result = error
        control = supervisor._ParentFaultControl(cast(Any, endpoint))
        with pytest.raises(expected):
            control.recv_event(deadline=time.monotonic() + 1.0)
        control.close()

    endpoint = _FakeFaultEndpoint()
    control = supervisor._ParentFaultControl(cast(Any, endpoint))
    monkeypatch.setattr(
        supervisor,
        "decode_step_fault_event",
        lambda _packet: (_ for _ in ()).throw(ValueError("invalid event")),
    )
    with pytest.raises(supervisor.CoordinatorSupervisorProtocolError, match="event is invalid"):
        control.recv_event(deadline=time.monotonic() + 1.0)
    control.close()

    endpoint = _FakeFaultEndpoint()
    control = supervisor._ParentFaultControl(cast(Any, endpoint))
    monkeypatch.setattr(supervisor, "decode_step_fault_event", lambda _packet: object())
    monkeypatch.setattr(supervisor, "encode_step_fault_event", lambda _event: b"different")
    with pytest.raises(supervisor.CoordinatorSupervisorProtocolError, match="not canonical"):
        control.recv_event(deadline=time.monotonic() + 1.0)
    control.close()


def test_parent_fault_control_acknowledgement_and_eof_fail_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    endpoint = _FakeFaultEndpoint()
    control = supervisor._ParentFaultControl(cast(Any, endpoint))

    class BadDigest:
        def digest(self) -> bytes:
            return b"short"

    monkeypatch.setattr(hashlib, "sha256", lambda _packet=b"": BadDigest())
    with pytest.raises(supervisor.CoordinatorSupervisorProtocolError, match="length"):
        control.acknowledge(b"packet")

    monkeypatch.undo()
    endpoint.send_result = OSError("send failed")
    with pytest.raises(supervisor.CoordinatorSupervisorProtocolError, match="send failed"):
        control.acknowledge(b"packet")
    endpoint.send_result = 1
    with pytest.raises(supervisor.CoordinatorSupervisorProtocolError, match="not one complete"):
        control.acknowledge(b"packet")

    for result, expected in (
        (TimeoutError("eof timeout"), supervisor.CoordinatorSupervisorTimeoutError),
        (OSError("eof failed"), supervisor.CoordinatorSupervisorProtocolError),
        ((b"x", [], 0, None), supervisor.CoordinatorSupervisorProtocolError),
        ((b"", [object()], 0, None), supervisor.CoordinatorSupervisorProtocolError),
        (
            (b"", [], getattr(socket, "MSG_TRUNC", 1), None),
            supervisor.CoordinatorSupervisorProtocolError,
        ),
    ):
        endpoint.recv_result = result
        with pytest.raises(expected):
            control.require_eof(deadline=time.monotonic() + 1.0)
    control.close()


def test_parent_fault_control_close_and_destructor_suppress_endpoint_failures() -> None:
    endpoint = _FakeFaultEndpoint()
    endpoint.close_error = OSError("close failed")
    control = supervisor._ParentFaultControl(cast(Any, endpoint))
    with pytest.raises(supervisor.CoordinatorSupervisorCleanupError, match="could not close"):
        control.close()
    assert control.closed

    interrupted_endpoint = _FakeFaultEndpoint()
    interrupted_endpoint.close_error = KeyboardInterrupt("destructor close interrupted")
    interrupted = supervisor._ParentFaultControl(cast(Any, interrupted_endpoint))
    interrupted.__del__()
    assert interrupted.closed


def test_new_fault_control_pair_normalizes_socketpair_and_suppresses_cleanup_failures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        socket,
        "socketpair",
        lambda *_args: (_ for _ in ()).throw(OSError("socketpair failed")),
    )
    with pytest.raises(supervisor.CoordinatorSupervisorError, match="could not create"):
        supervisor._new_fault_control_pair()

    class Endpoint(_FakeFaultEndpoint):
        def detach(self) -> int:
            return 66

    parent = Endpoint()
    child = Endpoint()
    parent.close_error = RuntimeError("parent close failed")
    child.close_error = RuntimeError("child close failed")
    monkeypatch.setattr(socket, "socketpair", lambda *_args: (parent, child))
    monkeypatch.setattr(
        supervisor,
        "_relocate_descriptor",
        lambda _fd: (_ for _ in ()).throw(RuntimeError("relocation failed")),
    )
    with pytest.raises(RuntimeError, match="relocation failed"):
        supervisor._new_fault_control_pair()
    assert parent.closed
    assert child.closed


def test_validate_entrypoint_rejects_inexact_config_target_and_fault_bounds(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(supervisor.CoordinatorSupervisorValidationError, match="exact"):
        supervisor._validate_entrypoint(
            cast(Any, object()),
            target=None,
            executable=sys.executable,
            supervisor_timeout_seconds=1.0,
        )

    config = _config(tmp_path)
    original_post_init = CoordinatorProcessConfig.__post_init__
    monkeypatch.setattr(
        CoordinatorProcessConfig,
        "__post_init__",
        lambda _self: (_ for _ in ()).throw(ValueError("invalid config")),
    )
    with pytest.raises(supervisor.CoordinatorSupervisorValidationError, match="failed closed"):
        supervisor._validate_entrypoint(
            config,
            target=None,
            executable=sys.executable,
            supervisor_timeout_seconds=1.0,
        )
    monkeypatch.setattr(CoordinatorProcessConfig, "__post_init__", original_post_init)

    with pytest.raises(supervisor.CoordinatorSupervisorValidationError, match="target must"):
        supervisor._validate_entrypoint(
            config,
            target=cast(Any, object()),
            executable=sys.executable,
            supervisor_timeout_seconds=1.0,
        )

    outside = supervisor.CoordinatorSIGKILLTarget(
        barrier=StepFaultBarrier.WORKER_BEFORE_LOCAL_COMMIT,
        worker_rank=config.world_size,
    )
    with pytest.raises(supervisor.CoordinatorSupervisorValidationError, match="outside"):
        supervisor._validate_entrypoint(
            config,
            target=outside,
            executable=sys.executable,
            supervisor_timeout_seconds=1.0,
        )

    singleton = _config(tmp_path, world_size=1)
    commit_ack = supervisor.CoordinatorSIGKILLTarget(
        barrier=StepFaultBarrier.COORDINATOR_AFTER_COMMIT_ACKS,
    )
    with pytest.raises(supervisor.CoordinatorSupervisorValidationError, match="at least two"):
        supervisor._validate_entrypoint(
            singleton,
            target=commit_ack,
            executable=sys.executable,
            supervisor_timeout_seconds=1.0,
        )


@pytest.mark.parametrize("failure", (OSError("pidfd unavailable"), AttributeError("no pidfd")))
def test_validate_entrypoint_normalizes_linux_pidfd_setup_failures(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure: BaseException,
) -> None:
    monkeypatch.setattr(
        os,
        "pidfd_open",
        lambda *_args: (_ for _ in ()).throw(failure),
    )
    with pytest.raises(supervisor.CoordinatorSupervisorValidationError, match="unavailable"):
        supervisor._validate_entrypoint(
            _config(tmp_path),
            target=None,
            executable=sys.executable,
            supervisor_timeout_seconds=None,
        )


def test_validate_entrypoint_pidfd_setup_cleanup_interruption_wins(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    interruption = KeyboardInterrupt("validation close interrupted")

    class Owner:
        closed = False

        def __init__(self, _descriptor: int) -> None:
            return None

        def fileno(self) -> int:
            return 81

        def close(self) -> None:
            raise interruption

    monkeypatch.setattr(supervisor, "_OwnedRawFD", Owner)
    monkeypatch.setattr(os, "pidfd_open", lambda *_args: 81)
    monkeypatch.setattr(
        os,
        "set_inheritable",
        lambda *_args: (_ for _ in ()).throw(RuntimeError("setup failed")),
    )
    with pytest.raises(KeyboardInterrupt) as captured:
        supervisor._validate_entrypoint(
            _config(tmp_path),
            target=None,
            executable=sys.executable,
            supervisor_timeout_seconds=1.0,
        )
    assert captured.value is interruption


def test_validate_entrypoint_preserves_generic_setup_error_when_notes_fail(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Primary(RuntimeError):
        def add_note(self, _note: str) -> None:
            raise RuntimeError("note failed")

    primary = Primary("generic setup failure")

    class Owner:
        closed = False

        def __init__(self, _descriptor: int) -> None:
            return None

        def fileno(self) -> int:
            return 82

        def close(self) -> None:
            raise RuntimeError("close failed")

    monkeypatch.setattr(supervisor, "_OwnedRawFD", Owner)
    monkeypatch.setattr(os, "pidfd_open", lambda *_args: 82)
    monkeypatch.setattr(
        os,
        "set_inheritable",
        lambda *_args: (_ for _ in ()).throw(primary),
    )
    with pytest.raises(Primary) as captured:
        supervisor._validate_entrypoint(
            _config(tmp_path),
            target=None,
            executable=sys.executable,
            supervisor_timeout_seconds=1.0,
        )
    assert captured.value is primary


@pytest.mark.parametrize(
    ("failure", "expected"),
    (
        (OSError("success owner close failed"), supervisor.CoordinatorSupervisorValidationError),
        (KeyboardInterrupt("success owner close interrupted"), KeyboardInterrupt),
    ),
)
def test_validate_entrypoint_rejects_success_path_pidfd_close_failures(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure: BaseException,
    expected: type[BaseException],
) -> None:
    class Owner:
        closed = False

        def __init__(self, _descriptor: int) -> None:
            return None

        def fileno(self) -> int:
            return 83

        def close(self) -> None:
            raise failure

    monkeypatch.setattr(supervisor, "_OwnedRawFD", Owner)
    monkeypatch.setattr(os, "pidfd_open", lambda *_args: 83)
    monkeypatch.setattr(os, "set_inheritable", lambda *_args: None)
    with pytest.raises(expected):
        supervisor._validate_entrypoint(
            _config(tmp_path),
            target=None,
            executable=sys.executable,
            supervisor_timeout_seconds=1.0,
        )


@pytest.mark.parametrize(
    "case",
    ("launch-interruption", "cleanup-interruption", "descriptor-interruption"),
)
def test_launch_session_prechild_failure_preserves_interruption_precedence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case: str,
) -> None:
    launch_interruption = KeyboardInterrupt("launch interrupted")
    cleanup_interruption = KeyboardInterrupt("cleanup interrupted")
    descriptor_interruption = KeyboardInterrupt("descriptor cleanup interrupted")
    primary: BaseException = (
        launch_interruption if case == "launch-interruption" else RuntimeError("pipe failed")
    )

    class Descriptor:
        def __init__(self, *, interrupt: bool = False) -> None:
            self.interrupt = interrupt
            self.closed = False

        def close(self) -> None:
            self.closed = True
            if self.interrupt:
                raise descriptor_interruption

    descriptors = (
        Descriptor(interrupt=case == "descriptor-interruption"),
        Descriptor(),
    )
    pipe_calls = 0

    def new_pipe() -> tuple[Any, Any]:
        nonlocal pipe_calls
        pipe_calls += 1
        if pipe_calls == 1:
            return descriptors
        raise primary

    outcome = supervisor._CleanupOutcome(
        evidence=_successful_cleanup(),
        interruption=cleanup_interruption if case == "cleanup-interruption" else None,
    )
    pins = _ProbePins(((),))
    monkeypatch.setattr(supervisor, "_new_pipe", new_pipe)
    monkeypatch.setattr(supervisor, "_cleanup_noexcept", lambda _resources: outcome)

    expected = {
        "launch-interruption": launch_interruption,
        "cleanup-interruption": cleanup_interruption,
        "descriptor-interruption": descriptor_interruption,
    }[case]
    with pytest.raises(KeyboardInterrupt) as captured:
        supervisor._launch_session(
            _config(tmp_path),
            pins=cast(Any, pins),
            target=None,
            executable=supervisor._ExecutableAuthority.capture(sys.executable),
            io_timeout=1.0,
        )
    assert captured.value is expected
    assert all(descriptor.closed for descriptor in descriptors)
    assert pins.closed


@pytest.mark.parametrize("case", ("reaped", "timeout", "failure", "reaper-interruption"))
def test_launch_session_unpinned_child_reap_paths_are_fake_and_bounded(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case: str,
) -> None:
    class Descriptor:
        next_fd = 90

        def __init__(self) -> None:
            self.descriptor = type(self).next_fd
            type(self).next_fd += 1
            self.closed = False

        def fileno(self) -> int:
            return self.descriptor

        def close(self) -> None:
            self.closed = True

    class Stderr:
        def close(self) -> None:
            return None

    class Process:
        pid = 63_001

        def wait(self, timeout: float | None = None) -> int:
            del timeout
            if case == "timeout":
                raise TimeoutError("natural reap timed out")
            if case in ("failure", "reaper-interruption"):
                raise RuntimeError("natural reap failed")
            return 0

    class Drain:
        def __init__(self, _stderr: object, *, limit: int, name: str) -> None:
            assert limit > 0 and name

        def join_until(self, _deadline: float) -> bool:
            return True

    descriptors = [Descriptor() for _ in range(4)]
    pairs = iter(((descriptors[0], descriptors[1]), (descriptors[2], descriptors[3])))
    stderr = Stderr()
    process = Process()
    unpinned = supervisor._UnpinnedCoordinatorChildError(
        cast(Any, process),
        ("probe",),
        cast(Any, stderr),
    )
    reaper_calls = 0
    reaper_interruption = KeyboardInterrupt("reaper start interrupted")

    def start_reaper(*_args: object) -> None:
        nonlocal reaper_calls
        reaper_calls += 1
        if case == "reaper-interruption":
            raise reaper_interruption

    monkeypatch.setattr(supervisor, "_new_pipe", lambda: next(pairs))
    monkeypatch.setattr(
        supervisor._DirectCoordinatorChild,
        "launch",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(unpinned),
    )
    monkeypatch.setattr(supervisor, "_BoundedStderrDrain", Drain)
    monkeypatch.setattr(supervisor, "_start_deferred_coordinator_reaper", start_reaper)
    monkeypatch.setattr(
        supervisor,
        "_cleanup_noexcept",
        lambda _resources: supervisor._CleanupOutcome(_successful_cleanup(), None),
    )
    pins = _ProbePins(((),))
    executable = SimpleNamespace(path=sys.executable, require_path_identity=lambda: None)

    expected = KeyboardInterrupt if case == "reaper-interruption" else type(unpinned)
    with pytest.raises(expected) as captured:
        supervisor._launch_session(
            _config(tmp_path),
            pins=cast(Any, pins),
            target=None,
            executable=cast(Any, executable),
            io_timeout=1.0,
        )
    if case == "reaper-interruption":
        assert captured.value is reaper_interruption
    else:
        assert captured.value is unpinned
    assert reaper_calls == (0 if case == "reaped" else 1)
    assert all(descriptor.closed for descriptor in descriptors)
    assert pins.closed


def test_launch_session_records_deferred_session_start_failure_before_primary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    primary = RuntimeError("executable verification failed")

    class Descriptor:
        next_fd = 100

        def __init__(self) -> None:
            self.descriptor = type(self).next_fd
            type(self).next_fd += 1
            self.closed = False

        def fileno(self) -> int:
            return self.descriptor

        def close(self) -> None:
            self.closed = True

    class Child:
        def require_executable(self, _authority: object) -> None:
            raise primary

    descriptors = [Descriptor() for _ in range(4)]
    pairs = iter(((descriptors[0], descriptors[1]), (descriptors[2], descriptors[3])))
    pins = _ProbePins(((),))
    executable = SimpleNamespace(path=sys.executable, require_path_identity=lambda: None)
    deferred_calls = 0

    def fail_deferred_start(*_args: object) -> None:
        nonlocal deferred_calls
        deferred_calls += 1
        raise RuntimeError("deferred start failed")

    monkeypatch.setattr(supervisor, "_new_pipe", lambda: next(pairs))
    monkeypatch.setattr(
        supervisor._DirectCoordinatorChild, "launch", lambda *_args, **_kwargs: Child()
    )
    monkeypatch.setattr(
        supervisor,
        "_cleanup_noexcept",
        lambda _resources: supervisor._CleanupOutcome(_successful_cleanup(), None),
    )
    monkeypatch.setattr(supervisor, "_start_deferred_session_cleanup", fail_deferred_start)

    with pytest.raises(RuntimeError) as captured:
        supervisor._launch_session(
            _config(tmp_path),
            pins=cast(Any, pins),
            target=None,
            executable=cast(Any, executable),
            io_timeout=1.0,
        )
    assert captured.value is primary
    assert deferred_calls == 1
    assert all(descriptor.closed for descriptor in descriptors)
    assert not pins.closed


def test_clean_channel_policy_quarantines_inexact_and_unreadable_evidence() -> None:
    with pytest.raises(supervisor.CoordinatorSupervisorProtocolError, match="inexact type"):
        supervisor._require_clean_channel_evidence(cast(Any, object()))

    class UnreadableSnapshot:
        @property
        def acceptance_complete(self) -> bool:
            raise AttributeError("snapshot unavailable")

    evidence = _channel_gate_evidence()
    object.__setattr__(evidence, "snapshot", UnreadableSnapshot())
    with pytest.raises(supervisor.CoordinatorSupervisorProtocolError, match="cleanup evidence"):
        supervisor._require_clean_channel_evidence(evidence)

    evidence = _channel_gate_evidence()
    object.__setattr__(evidence, "context", object())
    with pytest.raises(
        supervisor.CoordinatorSupervisorProtocolError, match="telemetry is unusable"
    ):
        supervisor._require_clean_channel_evidence(evidence)


def test_clean_channel_policy_rejects_inexact_and_unreadable_rank_members() -> None:
    evidence = _channel_gate_evidence()
    object.__setattr__(evidence, "step_channel_bytes", cast(Any, (object(), object())))
    with pytest.raises(supervisor.CoordinatorSupervisorProtocolError, match="exact per-rank"):
        supervisor._require_clean_channel_evidence(evidence)

    unreadable = object.__new__(StepChannelByteEvidence)
    evidence = _channel_gate_evidence(
        step_channel_bytes=(unreadable, _forged_step_channel_bytes(1, 107, 109))
    )
    with pytest.raises(
        supervisor.CoordinatorSupervisorProtocolError, match="telemetry is unusable"
    ):
        supervisor._require_clean_channel_evidence(evidence)


@pytest.mark.parametrize(
    "case",
    (
        "incomplete",
        "ranks",
        "coordinator-target",
        "missing-worker",
        "worker-target",
        "coordinator-failclosed",
        "non-target-worker",
        "target-pid",
    ),
)
def test_fault_cleanup_policy_rejects_each_unproved_process_contract(case: str) -> None:
    coordinator_target = supervisor.CoordinatorSIGKILLTarget(
        barrier=StepFaultBarrier.COORDINATOR_AFTER_ALL_GRADIENT_READY,
    )
    worker_target = supervisor.CoordinatorSIGKILLTarget(
        barrier=StepFaultBarrier.WORKER_BEFORE_LOCAL_COMMIT,
        worker_rank=0,
    )
    target = (
        worker_target
        if case
        in {
            "worker-target",
            "coordinator-failclosed",
            "non-target-worker",
        }
        else coordinator_target
    )
    cleanup = _scripted_fault_cleanup(target)

    if case == "incomplete":
        cleanup = replace(cleanup, runtime_empty=False)
    elif case == "ranks":
        cleanup = replace(
            cleanup,
            workers=(cleanup.workers[0], replace(cleanup.workers[1], rank=0)),
        )
    elif case == "coordinator-target":
        assert cleanup.coordinator is not None
        cleanup = replace(cleanup, coordinator=replace(cleanup.coordinator, returncode=1))
    elif case == "missing-worker":
        target = supervisor.CoordinatorSIGKILLTarget(
            barrier=StepFaultBarrier.WORKER_BEFORE_LOCAL_COMMIT,
            worker_rank=2,
        )
        cleanup = _scripted_fault_cleanup(target)
    elif case == "worker-target":
        cleanup = replace(
            cleanup,
            workers=(replace(cleanup.workers[0], returncode=1), cleanup.workers[1]),
        )
    elif case == "coordinator-failclosed":
        assert cleanup.coordinator is not None
        cleanup = replace(cleanup, coordinator=replace(cleanup.coordinator, returncode=0))
    elif case == "non-target-worker":
        cleanup = replace(
            cleanup,
            workers=(cleanup.workers[0], replace(cleanup.workers[1], returncode=0)),
        )
    elif case == "target-pid":
        assert cleanup.coordinator is not None
        object.__setattr__(cleanup.coordinator, "pid", 0)
    else:
        raise AssertionError(f"unhandled case: {case}")

    expected = (
        supervisor.CoordinatorSupervisorCleanupError
        if case == "incomplete"
        else supervisor.CoordinatorSupervisorProtocolError
    )
    with pytest.raises(expected):
        supervisor._require_fault_cleanup(
            cleanup,
            target=target,
            expected_world_size=2,
        )


def test_move_only_and_error_rendering_fail_closed_without_leaking_descriptors() -> None:
    owner = supervisor._OwnedRawFD(os.open(os.devnull, os.O_RDONLY | os.O_CLOEXEC))
    try:
        with pytest.raises(TypeError, match="serialized"):
            owner.__reduce__()
    finally:
        owner.close()

    class Unprintable(RuntimeError):
        def __str__(self) -> str:
            raise RuntimeError("render failed")

    assert "<unprintable>" in supervisor._error_text("probe", Unprintable())


def test_new_pipe_normalizes_creation_and_partial_owner_cleanup_failures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with monkeypatch.context() as scoped:
        scoped.setattr(
            os,
            "pipe2",
            lambda _flags: (_ for _ in ()).throw(OSError("pipe creation failed")),
        )
        with pytest.raises(supervisor.CoordinatorSupervisorError, match="could not create"):
            supervisor._new_pipe()

    class Owner:
        created: ClassVar[list[Owner]] = []

        def __init__(self, descriptor: int) -> None:
            self.descriptor = descriptor
            self.closed = False
            self.created.append(self)

        def take(self) -> int:
            self.closed = True
            return self.descriptor

        def close(self) -> None:
            self.closed = True
            if self.descriptor == 110:
                raise RuntimeError("partial owner close failed")

    with monkeypatch.context() as scoped:
        scoped.setattr(supervisor, "_OwnedRawFD", Owner)
        scoped.setattr(os, "pipe2", lambda _flags: (110, 111))
        scoped.setattr(
            supervisor,
            "_relocate_descriptor",
            lambda _fd: (_ for _ in ()).throw(RuntimeError("relocation failed")),
        )
        with pytest.raises(supervisor.CoordinatorSupervisorError, match="could not create"):
            supervisor._new_pipe()
    assert len(Owner.created) == 2
    assert all(owner.closed for owner in Owner.created)


def test_pinned_directory_reports_missing_construction_and_path_identity(
    tmp_path: Path,
) -> None:
    with pytest.raises(supervisor.CoordinatorSupervisorValidationError, match="unavailable"):
        supervisor._PinnedDirectory(tmp_path / "missing", private=True)

    original = tmp_path / "authority"
    moved = tmp_path / "moved"
    original.mkdir(mode=0o700)
    pinned = supervisor._PinnedDirectory(original, private=True)
    original.rename(moved)
    try:
        with pytest.raises(supervisor.CoordinatorSupervisorProtocolError, match="unavailable"):
            pinned.require_path_identity()
    finally:
        pinned.close()


def test_executable_authority_rejects_bad_input_missing_and_unsafe_paths(
    tmp_path: Path,
) -> None:
    with pytest.raises(supervisor.CoordinatorSupervisorValidationError, match="exact path"):
        supervisor._ExecutableAuthority.capture(cast(Any, None))
    with pytest.raises(supervisor.CoordinatorSupervisorValidationError, match="unavailable"):
        supervisor._ExecutableAuthority.capture(os.fspath(tmp_path / "missing"))

    unsafe = tmp_path / "unsafe-python"
    unsafe.write_bytes(b"probe")
    unsafe.chmod(0o777)
    with pytest.raises(supervisor.CoordinatorSupervisorValidationError, match="unsafe"):
        supervisor._ExecutableAuthority.capture(os.fspath(unsafe))

    safe = tmp_path / "safe-python"
    safe.write_bytes(b"probe")
    safe.chmod(0o700)
    authority = supervisor._ExecutableAuthority.capture(os.fspath(safe))
    safe.unlink()
    with pytest.raises(supervisor.CoordinatorSupervisorProtocolError, match="pathname"):
        authority.require_path_identity()
    with pytest.raises(supervisor.CoordinatorSupervisorProtocolError, match="unavailable"):
        authority.require_process_executable(999_999_999)


def test_parent_identity_and_deadline_helpers_reject_runtime_drift(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config(tmp_path)
    monkeypatch.setattr(
        os,
        "getpid",
        lambda: (_ for _ in ()).throw(RuntimeError("identity unavailable")),
    )
    with pytest.raises(supervisor.CoordinatorSupervisorValidationError, match="cannot inspect"):
        supervisor._current_parent_identity(config)

    monkeypatch.setattr(
        supervisor,
        "_current_parent_identity",
        lambda _config: supervisor._ParentIdentity(
            config.supervisor_pid + 1, os.geteuid(), os.getegid()
        ),
    )
    with pytest.raises(supervisor.CoordinatorSupervisorProtocolError, match="identity changed"):
        supervisor._require_parent_identity(
            config,
            supervisor._ParentIdentity(
                config.supervisor_pid,
                config.supervisor_uid,
                config.supervisor_gid,
            ),
        )

    monkeypatch.setattr(time, "monotonic", lambda: float("nan"))
    with pytest.raises(supervisor.CoordinatorSupervisorProtocolError, match="not finite"):
        supervisor._remaining(1.0, operation="probing time")
    monkeypatch.setattr(time, "monotonic", lambda: 1.0)
    with pytest.raises(supervisor.CoordinatorSupervisorTimeoutError, match="probing time"):
        supervisor._remaining(1.0, operation="probing time")


def test_input_pins_closed_and_close_error_aggregation() -> None:
    class Pin:
        def __init__(self, *, closed: bool, fail: bool = False) -> None:
            self.closed = closed
            self.fail = fail

        def close(self) -> None:
            if self.fail:
                raise RuntimeError("pin close failed")
            self.closed = True

    runtime = Pin(closed=True, fail=True)
    cache = Pin(closed=True)
    pins = supervisor._InputPins(cast(Any, runtime), cast(Any, cache), None)
    assert pins.closed
    log = supervisor._CleanupLog()
    pins.close(log)
    assert len(log.errors) == 1
    assert "runtime directory" in log.errors[0]


def _real_config(
    runtime: Path,
    *,
    session_id: str,
    world_size: int,
    recovery: CoordinatorRecoverySource | None = None,
) -> tuple[CoordinatorProcessConfig, Any]:
    from shardlift.fashion_mnist import load_fashion_mnist
    from shardlift.workload import FashionMNISTWorkload

    cache = (Path(__file__).parents[1] / "data" / "fashion-mnist").resolve()
    dataset = load_fashion_mnist(cache)
    workload = FashionMNISTWorkload(
        dataset.train,
        tuple(range(GLOBAL_BATCH_SIZE)),
        run_seed=211,
        model_seed=307,
        source_commit=dataset.source_commit,
    )
    config = CoordinatorProcessConfig(
        runtime_directory=runtime,
        cache_directory=cache,
        supervisor_pid=os.getpid(),
        supervisor_uid=os.geteuid(),
        supervisor_gid=os.getegid(),
        run_id=RUN_ID,
        session_id=session_id,
        membership_epoch=7,
        world_size=world_size,
        subset_count=GLOBAL_BATCH_SIZE,
        run_seed=workload.run_seed,
        model_seed=workload.model_seed,
        timeout_seconds=60.0,
        dataset_sha256=workload.dataset_sha256,
        config_sha256=workload.config_sha256,
        workload_sha256=workload.workload_sha256,
        recovery=recovery,
    )
    socket_path = runtime / f"{session_id}.sock"
    if len(os.fsencode(socket_path)) > MAX_UNIX_PATH_BYTES:
        pytest.skip("real supervisor topology requires --basetemp below /home/ubuntu/gitcode/.t")
    return config, workload


def _assert_bounded_step_channel_telemetry(evidence: CoordinatorChannelEvidence) -> None:
    world_size = evidence.context.world_size
    assert tuple(item.rank for item in evidence.step_channel_bytes) == tuple(range(world_size))
    assert tuple(worker.rank for worker in evidence.snapshot.workers) == tuple(range(world_size))
    for item, worker in zip(
        evidence.step_channel_bytes,
        evidence.snapshot.workers,
        strict=True,
    ):
        assert type(item.sent_frame_bytes) is int
        assert type(item.received_frame_bytes) is int
        assert type(worker.sent_frame_bytes) is int
        assert type(worker.received_frame_bytes) is int
        assert 0 < item.sent_frame_bytes < worker.sent_frame_bytes
        assert 0 < item.received_frame_bytes < worker.received_frame_bytes


@pytest.mark.ml
@pytest.mark.process
@pytest.mark.slow
def test_real_normal_lifecycle_and_recovery_continuation(tmp_path: Path) -> None:
    from shardlift.checkpoint_authority import CheckpointExpectations
    from shardlift.checkpoint_fs import PinnedCheckpointRoot
    from shardlift.checkpoint_plans import (
        CommittedCheckpointState,
        prepare_snapshot_publication,
    )
    from shardlift.checkpoint_schema import ManifestObjectState, ManifestRoots
    from shardlift.checkpoint_store import CheckpointScanLimits
    from shardlift.checkpoint_writer import CheckpointWriter
    from shardlift.ledger import DataLedger
    from shardlift.state_roots import ChunkPayload

    short_root = tmp_path.parent / "sn"
    short_root.mkdir(mode=0o700)
    first_runtime = short_root / "r1"
    first_runtime.mkdir(mode=0o700)
    first_config, workload = _real_config(
        first_runtime,
        session_id="7" * 32,
        world_size=1,
    )
    first = supervisor.run_coordinator_step(
        first_config,
        supervisor_timeout_seconds=180.0,
    )
    assert first.candidate.global_step == 1
    assert first.cleanup.complete
    assert first.cleanup.coordinator is not None
    assert first.cleanup.coordinator.returncode == 0
    assert tuple(worker.returncode for worker in first.cleanup.workers) == (0,)
    assert first.channel_evidence.snapshot.cleanup_complete
    assert not first.channel_evidence.snapshot.cleanup_errors
    _assert_bounded_step_channel_telemetry(first.channel_evidence)

    ledger = DataLedger(
        workload.sample_ids,
        run_seed=workload.run_seed,
        dataset_sha256=workload.dataset_sha256,
        config_sha256=workload.config_sha256,
    )
    expectations = CheckpointExpectations(
        run_id=first_config.run_id,
        config_sha256=workload.config_sha256,
        dataset_sha256=workload.dataset_sha256,
        ledger=ledger,
        model_spec=workload.model_spec,
        optimizer=workload.adamw,
    )
    candidate = first.candidate
    state = CommittedCheckpointState(
        source_logical_state_sha256=None,
        world_size=1,
        global_step=candidate.global_step,
        next_cursor=candidate.next_cursor,
        object_state=ManifestObjectState(
            model_chunks=tuple(
                ChunkPayload(chunk_id=item.chunk_id, payload=item.parameter)
                for item in candidate.states
            ),
            optimizer_states=candidate.states,
        ),
        roots=ManifestRoots(
            model_state_sha256=candidate.model_root,
            optimizer_state_sha256=candidate.optimizer_root,
            training_state_sha256=candidate.training_root,
            logical_state_sha256=candidate.logical_root,
        ),
    )
    publication = prepare_snapshot_publication(state, expectations)
    checkpoint_root = short_root / "c"
    checkpoint_root.mkdir(mode=0o700)
    with PinnedCheckpointRoot(checkpoint_root) as pinned:
        pinned.initialize()
    with CheckpointWriter.open(checkpoint_root) as writer:
        published = writer.publish(
            publication.plan,
            expectations,
            expected_parent=publication.expected_parent,
            limits=CheckpointScanLimits(),
        )
    head = published.head
    commit_sha256 = head.head.commit_sha256
    recovery = CoordinatorRecoverySource(
        checkpoint_root=checkpoint_root,
        minimum_generation=head.manifest.generation,
        required_ancestor_commit_sha256=commit_sha256,
        expected_generation=head.manifest.generation,
        expected_global_step=head.manifest.global_step,
        expected_commit_sha256=commit_sha256,
        expected_manifest_sha256=(head.head.verified_manifest.manifest_sha256),
        expected_logical_state_sha256=(head.manifest.roots.logical_state_sha256),
    )

    second_runtime = short_root / "r2"
    second_runtime.mkdir(mode=0o700)
    second_config, _ = _real_config(
        second_runtime,
        session_id="8" * 32,
        world_size=1,
        recovery=recovery,
    )
    second = supervisor.run_coordinator_step(
        second_config,
        supervisor_timeout_seconds=180.0,
    )
    assert second.trusted_ready.restore_required
    assert second.trusted_ready.prior_global_step == 1
    assert second.trusted_ready.prior_logical_state_sha256 == candidate.logical_root
    assert second.candidate.global_step == 2
    assert second.cleanup.complete
    _assert_bounded_step_channel_telemetry(second.channel_evidence)


@pytest.mark.ml
@pytest.mark.process
@pytest.mark.slow
@pytest.mark.parametrize(
    ("barrier", "worker_rank", "classification", "acknowledged"),
    (
        (
            StepFaultBarrier.COORDINATOR_AFTER_ALL_GRADIENT_READY,
            None,
            supervisor.CoordinatorCommitClassification.PRECOMMIT,
            0,
        ),
        (
            StepFaultBarrier.WORKER_BEFORE_LOCAL_COMMIT,
            0,
            supervisor.CoordinatorCommitClassification.UNCERTAIN,
            0,
        ),
        (
            StepFaultBarrier.WORKER_AFTER_LOCAL_COMMIT_BEFORE_ACK,
            0,
            supervisor.CoordinatorCommitClassification.UNCERTAIN,
            1,
        ),
        (
            StepFaultBarrier.COORDINATOR_AFTER_COMMIT_ACKS,
            None,
            supervisor.CoordinatorCommitClassification.UNCERTAIN,
            1,
        ),
    ),
)
def test_real_all_four_pidfd_sigkill_trajectories(
    tmp_path: Path,
    barrier: StepFaultBarrier,
    worker_rank: int | None,
    classification: supervisor.CoordinatorCommitClassification,
    acknowledged: int,
) -> None:
    session_digit = {
        StepFaultBarrier.COORDINATOR_AFTER_ALL_GRADIENT_READY: "1",
        StepFaultBarrier.WORKER_BEFORE_LOCAL_COMMIT: "2",
        StepFaultBarrier.WORKER_AFTER_LOCAL_COMMIT_BEFORE_ACK: "3",
        StepFaultBarrier.COORDINATOR_AFTER_COMMIT_ACKS: "4",
    }[barrier]
    short_root = tmp_path.parent / f"sf{session_digit}"
    short_root.mkdir(mode=0o700)
    runtime = short_root / "r"
    runtime.mkdir(mode=0o700)
    config, _ = _real_config(
        runtime,
        session_id=session_digit * 32,
        world_size=2,
    )
    target = supervisor.CoordinatorSIGKILLTarget(
        barrier=barrier,
        worker_rank=worker_rank,
    )
    evidence = supervisor.run_coordinator_sigkill(
        config,
        target,
        supervisor_timeout_seconds=180.0,
    )
    assert evidence.classification is classification
    assert evidence.target_returncode == -signal.SIGKILL
    assert evidence.acknowledged_events == acknowledged
    assert evidence.cleanup.complete
    assert evidence.cleanup.runtime_empty
    assert evidence.cleanup.all_reaped
