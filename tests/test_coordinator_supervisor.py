from __future__ import annotations

import copy
import hashlib
import inspect
import os
import pickle
import signal
import socket
import subprocess
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar, cast

import pytest

import shardlift.coordinator_supervisor as supervisor
import shardlift.processes as processes_module
from shardlift.coordinator_evidence import (
    CoordinatorChannelEvidence,
    StepChannelByteEvidence,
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
