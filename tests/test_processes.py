from __future__ import annotations

import os
import select
import signal
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Sequence
from dataclasses import FrozenInstanceError
from typing import IO, Any, NoReturn, cast

import pytest

import shardlift.processes as processes_module
from shardlift.processes import (
    MAX_ARG_BYTES,
    MAX_ARG_COUNT,
    MAX_RANK,
    MAX_STDERR_LIMIT_BYTES,
    MAX_TERMINATE_GRACE_SECONDS,
    WorkerProcessSet,
    WorkerSpawnError,
    WorkerSpec,
    WorkerStatus,
    WorkerTimeoutError,
    WorkerValidationError,
)

pytestmark = pytest.mark.process


def _python(code: str, *arguments: str) -> tuple[str, ...]:
    return (sys.executable, "-I", "-c", code, *arguments)


def _wait_for_stderr(
    workers: WorkerProcessSet,
    rank: int,
    expected: bytes,
    *,
    timeout_seconds: float = 2.0,
) -> None:
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        status = workers.status(rank)
        if expected in status.stderr:
            return
        if not status.running:
            pytest.fail(f"worker {rank} exited before emitting readiness evidence")
        time.sleep(0.005)
    pytest.fail(f"worker {rank} did not emit readiness evidence")


def _assert_reaped(pid: int) -> None:
    with pytest.raises(ChildProcessError):
        os.waitpid(pid, os.WNOHANG)


def _open_fd_count() -> int:
    return len(os.listdir("/proc/self/fd"))


def _stderr_drain_thread_names() -> set[str]:
    return {
        thread.name
        for thread in threading.enumerate()
        if thread.name.startswith("shardlift-stderr-")
    }


def _all_reaped(workers: WorkerProcessSet) -> bool:
    return workers.all_reaped


def _is_closed(workers: WorkerProcessSet) -> bool:
    return workers.closed


class _FakeTransactionalWorker:
    def __init__(self, rank: int, *, status_failure: BaseException | None = None) -> None:
        self.spec = WorkerSpec(rank, (sys.executable,))
        self.pid = 20_000 + rank
        self.returncode: int | None = None
        self.status_failure = status_failure
        self.status_calls = 0
        self.terminate_calls = 0
        self.kill_calls = 0

    def status(self) -> WorkerStatus:
        self.status_calls += 1
        failure = self.status_failure
        if failure is not None:
            self.status_failure = None
            raise failure
        return WorkerStatus(
            rank=self.spec.rank,
            argv=self.spec.argv,
            pid=self.pid,
            running=self.returncode is None,
            returncode=self.returncode,
            stderr=b"",
            stderr_bytes_seen=0,
            stderr_truncated=False,
            stderr_complete=True,
            stderr_drain_error=None,
        )

    def wait_process_until(self, deadline: float) -> None:
        assert deadline > 0.0
        if self.returncode is None:
            raise WorkerTimeoutError("fake worker remains live")

    def stop_drain_until(self, deadline: float) -> bool:
        assert deadline > 0.0
        return True

    def terminate_if_running(self) -> None:
        if self.returncode is None:
            self.terminate_calls += 1
            self.returncode = -signal.SIGTERM

    def kill_if_running(self) -> None:
        if self.returncode is None:
            self.kill_calls += 1
            self.returncode = -signal.SIGKILL

    @property
    def process_reaped(self) -> bool:
        return self.returncode is not None

    @property
    def cleanup_complete(self) -> bool:
        return self.returncode is not None


def test_worker_spec_copies_argv_and_is_frozen() -> None:
    mutable = [sys.executable, "-I", "-c", "pass"]
    spec = WorkerSpec(3, mutable)
    mutable[-1] = "raise SystemExit(9)"

    assert spec.rank == 3
    assert spec.argv == (sys.executable, "-I", "-c", "pass")
    with pytest.raises(FrozenInstanceError):
        spec.rank = 4  # type: ignore[misc]


@pytest.mark.parametrize("rank", [True, -1, MAX_RANK + 1])
def test_worker_spec_rejects_invalid_rank(rank: object) -> None:
    with pytest.raises(WorkerValidationError, match="rank"):
        WorkerSpec(cast(int, rank), (sys.executable,))


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        ("python", "sequence"),
        ((), "must not be empty"),
        (("",), r"argv\[0\]"),
        ((sys.executable, 7), r"argv\[1\]"),
        ((sys.executable, "bad\0argument"), "NUL"),
        ((sys.executable, *("x" for _ in range(MAX_ARG_COUNT))), "more than"),
        ((sys.executable, "x" * MAX_ARG_BYTES), "encoded size"),
    ],
)
def test_worker_spec_rejects_invalid_or_unbounded_argv(argv: object, message: str) -> None:
    with pytest.raises(WorkerValidationError, match=message):
        WorkerSpec(0, cast(Sequence[str], argv))


def test_worker_spec_wraps_filesystem_encoding_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail_encoding(value: str) -> bytes:
        raise UnicodeEncodeError("utf-8", value, 0, 1, "injected encoding failure")

    monkeypatch.setattr(os, "fsencode", fail_encoding)
    with pytest.raises(WorkerValidationError, match="filesystem-encodable"):
        WorkerSpec(0, (sys.executable,))


@pytest.mark.parametrize("limit", [True, 0, MAX_STDERR_LIMIT_BYTES + 1])
def test_process_set_rejects_invalid_stderr_limit(limit: object) -> None:
    with pytest.raises(WorkerValidationError, match="stderr_limit_bytes"):
        WorkerProcessSet(stderr_limit_bytes=cast(int, limit))


@pytest.mark.parametrize(
    "grace", [True, -0.1, float("nan"), float("inf"), MAX_TERMINATE_GRACE_SECONDS + 1]
)
def test_process_set_rejects_invalid_termination_grace(grace: object) -> None:
    with pytest.raises(WorkerValidationError, match="terminate_grace_seconds"):
        WorkerProcessSet(terminate_grace_seconds=cast(float, grace))


def test_exact_supervision_callbacks_are_required_as_one_callable_pair() -> None:
    def observer(rank: int, pid: int) -> None:
        del rank, pid

    def sender(rank: int, pid: int, selected_signal: signal.Signals) -> None:
        del rank, pid, selected_signal

    with pytest.raises(WorkerValidationError, match="supplied together"):
        WorkerProcessSet(spawn_observer=observer)
    with pytest.raises(WorkerValidationError, match="supplied together"):
        WorkerProcessSet(signal_sender=sender)
    with pytest.raises(WorkerValidationError, match="spawn_observer must be callable"):
        WorkerProcessSet(spawn_observer=cast(Any, 7), signal_sender=sender)
    with pytest.raises(WorkerValidationError, match="signal_sender must be callable"):
        WorkerProcessSet(spawn_observer=observer, signal_sender=cast(Any, 7))

    workers = WorkerProcessSet(spawn_observer=observer, signal_sender=sender)
    assert workers.close() == ()

    ordinary_workers = WorkerProcessSet()
    assert ordinary_workers.observed_identities == ()
    assert ordinary_workers.close() == ()


def test_launch_uses_isolated_standard_streams_and_closes_unlisted_descriptors() -> None:
    read_fd, write_fd = os.pipe()
    os.set_inheritable(read_fd, True)
    code = """
import os
import sys
fd = int(sys.argv[1])
try:
    os.fstat(fd)
except OSError:
    pass
else:
    raise SystemExit(31)
if sys.stdin.buffer.read() != b'':
    raise SystemExit(32)
print('discarded stdout')
"""
    try:
        with WorkerProcessSet() as workers:
            launched = workers.launch(0, _python(code, str(read_fd)))
            assert launched.rank == 0
            assert launched.argv == _python(code, str(read_fd))
            assert launched.pid > 0
            status = workers.wait(0, timeout_seconds=2.0)
            assert status.returncode == 0
            assert not status.running
            assert status.stderr == b""
            assert status.stderr_complete
            pid = status.pid
        _assert_reaped(pid)
    finally:
        os.close(read_fd)
        os.close(write_fd)


@pytest.mark.parametrize("inheritable", [False, True])
def test_launch_snapshots_only_supplied_open_descriptors_and_preserves_ownership(
    inheritable: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    parent_socket, child_socket = socket.socketpair()
    sentinel_read_fd, sentinel_write_fd = os.pipe()
    passed_fd = child_socket.fileno()
    os.set_inheritable(passed_fd, inheritable)
    os.set_inheritable(sentinel_read_fd, True)
    supplied_fds = [passed_fd]
    retained_bytes = 128
    emitted_bytes = 4 * 1024
    workers: WorkerProcessSet | None = None
    real_spawn = processes_module._spawn

    def mutate_source_then_spawn(
        spec: WorkerSpec,
        *,
        pass_fds: tuple[int, ...],
        stderr_limit_bytes: int,
        pending_owner: processes_module._PendingDirectChild | None = None,
    ) -> processes_module._WorkerProcess:
        supplied_fds.clear()
        assert pass_fds == (passed_fd,)
        return real_spawn(
            spec,
            pass_fds=pass_fds,
            stderr_limit_bytes=stderr_limit_bytes,
            pending_owner=pending_owner,
        )

    monkeypatch.setattr(processes_module, "_spawn", mutate_source_then_spawn)
    code = """
import os
import sys
passed_fd = int(sys.argv[1])
sentinel_fd = int(sys.argv[2])
os.fstat(passed_fd)
try:
    os.fstat(sentinel_fd)
except OSError:
    pass
else:
    raise SystemExit(41)
os.write(passed_fd, b'passed-fd-visible')
os.write(2, b'x' * int(sys.argv[3]))
"""
    try:
        parent_socket.settimeout(2.0)
        workers = WorkerProcessSet(stderr_limit_bytes=retained_bytes)
        launched = workers.launch(
            0,
            _python(code, str(passed_fd), str(sentinel_read_fd), str(emitted_bytes)),
            pass_fds=supplied_fds,
        )
        assert supplied_fds == []
        status = workers.wait(0, timeout_seconds=2.0)

        assert parent_socket.recv(64) == b"passed-fd-visible"
        assert os.get_inheritable(passed_fd) is inheritable
        os.fstat(passed_fd)
        assert launched.pid == status.pid
        assert launched.rank == status.rank == 0
        assert status.returncode == 0
        assert not status.running
        assert status.stderr == b"x" * retained_bytes
        assert status.stderr_bytes_seen == emitted_bytes
        assert status.stderr_truncated
        assert status.stderr_complete
        assert status.stderr_drain_error is None

        closed_status = workers.close()[0]
        assert closed_status == status
        _assert_reaped(status.pid)
        os.fstat(passed_fd)
    finally:
        if workers is not None and not workers.closed:
            workers.close()
        parent_socket.close()
        child_socket.close()
        os.close(sentinel_read_fd)
        os.close(sentinel_write_fd)


@pytest.mark.parametrize(
    ("pass_fds", "message"),
    [
        ("3", "sequence of integers"),
        ((True,), r"pass_fds\[0\].*integer"),
        ((0,), r"pass_fds\[0\].*\[3"),
        ((1,), r"pass_fds\[0\].*\[3"),
        ((2,), r"pass_fds\[0\].*\[3"),
        (((1 << 31),), r"pass_fds\[0\].*\[3"),
    ],
)
def test_launch_rejects_non_integer_stdio_and_oversized_pass_fds(
    pass_fds: object,
    message: str,
) -> None:
    with pytest.raises(WorkerValidationError, match=message):
        WorkerProcessSet().launch(
            0,
            _python("pass"),
            pass_fds=cast(Sequence[int], pass_fds),
        )


def test_launch_rejects_duplicate_and_closed_pass_fds() -> None:
    read_fd, write_fd = os.pipe()
    try:
        with pytest.raises(WorkerValidationError, match="duplicate"):
            WorkerProcessSet().launch(
                0,
                _python("pass"),
                pass_fds=(read_fd, read_fd),
            )
    finally:
        os.close(read_fd)
        os.close(write_fd)

    with pytest.raises(WorkerValidationError, match=r"pass_fds\[0\].*open"):
        WorkerProcessSet().launch(0, _python("pass"), pass_fds=(read_fd,))


def test_multiple_ranks_have_distinct_exact_pids_and_sorted_evidence() -> None:
    code = "import os,time; os.write(2,b'ready\\n'); time.sleep(10)"
    workers = WorkerProcessSet(terminate_grace_seconds=0.05)
    second = workers.launch(2, _python(code))
    first = workers.launch(0, _python(code))
    _wait_for_stderr(workers, 2, b"ready")
    _wait_for_stderr(workers, 0, b"ready")

    assert second.pid != first.pid
    assert workers.pids == (first.pid, second.pid)
    assert tuple(status.rank for status in workers.statuses) == (0, 2)
    assert all(status.running for status in workers.statuses)

    statuses = workers.close()
    assert tuple(status.rank for status in statuses) == (0, 2)
    assert all(status.returncode is not None for status in statuses)
    _assert_reaped(first.pid)
    _assert_reaped(second.pid)


def test_async_stderr_drain_is_exactly_bounded_without_deadlock() -> None:
    total_bytes = 512 * 1024
    retained_bytes = 1024
    code = """
import os
import sys
remaining = b'x' * int(sys.argv[1])
while remaining:
    remaining = remaining[os.write(2, remaining):]
"""
    with WorkerProcessSet(stderr_limit_bytes=retained_bytes) as workers:
        workers.launch(0, _python(code, str(total_bytes)))
        status = workers.wait(0, timeout_seconds=3.0)

    assert status.returncode == 0
    assert status.stderr == b"x" * retained_bytes
    assert len(status.stderr) == retained_bytes
    assert status.stderr_bytes_seen == total_bytes
    assert status.stderr_truncated
    assert status.stderr_complete
    assert status.stderr_drain_error is None
    _assert_reaped(status.pid)


def test_stderr_drain_records_read_error_without_losing_completion_evidence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    read_fd, write_fd = os.pipe()
    pipe = cast(IO[bytes], os.fdopen(read_fd, "rb", buffering=0))
    real_read = os.read

    def fail_data_read(descriptor: int, size: int) -> bytes:
        assert size > 0
        if descriptor == read_fd:
            raise OSError("injected drain failure")
        return real_read(descriptor, size)

    monkeypatch.setattr(os, "read", fail_data_read)
    drain = processes_module._BoundedStderrDrain(
        pipe,
        limit=32,
        thread_name="test-failing-stderr-drain",
    )
    try:
        os.write(write_fd, b"trigger")
        assert drain.join(1.0)
        retained, seen, truncated, complete, error = drain.snapshot()
        assert (retained, seen, truncated, complete, error) == (
            b"",
            0,
            True,
            True,
            "OSError",
        )
        assert drain.complete
        assert drain.stop_until(time.monotonic() + 1.0)
        assert drain.lifecycle_complete
        assert pipe.closed
    finally:
        os.close(write_fd)


def test_stderr_drain_setup_and_thread_start_failures_close_every_fd(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    initial_fds = _open_fd_count()
    read_fd, write_fd = os.pipe()
    pipe = cast(IO[bytes], os.fdopen(read_fd, "rb", buffering=0))

    def fail_wakeup_setup(descriptor: int, inheritable: bool) -> NoReturn:
        del descriptor, inheritable
        raise RuntimeError("injected wakeup setup failure")

    monkeypatch.setattr(os, "set_inheritable", fail_wakeup_setup)
    with pytest.raises(RuntimeError, match="wakeup setup failure"):
        processes_module._BoundedStderrDrain(pipe, limit=32, thread_name="unused")
    os.close(write_fd)
    assert pipe.closed
    assert _open_fd_count() == initial_fds

    read_fd, write_fd = os.pipe()
    pipe = cast(IO[bytes], os.fdopen(read_fd, "rb", buffering=0))
    monkeypatch.undo()

    def fail_thread_start(thread: threading.Thread) -> NoReturn:
        del thread
        raise KeyboardInterrupt("injected thread start failure")

    monkeypatch.setattr(threading.Thread, "start", fail_thread_start)
    with pytest.raises(KeyboardInterrupt, match="thread start failure"):
        processes_module._BoundedStderrDrain(pipe, limit=32, thread_name="never-started")
    os.close(write_fd)
    assert pipe.closed
    assert _open_fd_count() == initial_fds


def test_stderr_drain_retries_interruptions_and_records_close_faults(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class CloseFailingPipe:
        def __init__(self, descriptor: int) -> None:
            self.descriptor = descriptor
            self.close_calls = 0

        def fileno(self) -> int:
            return self.descriptor

        def close(self) -> None:
            self.close_calls += 1
            raise OSError("injected data close failure")

    initial_fds = _open_fd_count()
    read_fd, write_fd = os.pipe()
    pipe = CloseFailingPipe(read_fd)
    real_select = select.select
    select_interrupted = False

    def interrupt_select_once(*args: Any, **kwargs: Any) -> Any:
        nonlocal select_interrupted
        if not select_interrupted:
            select_interrupted = True
            raise InterruptedError
        return real_select(*args, **kwargs)

    monkeypatch.setattr(select, "select", interrupt_select_once)
    drain = processes_module._BoundedStderrDrain(
        cast(IO[bytes], pipe),
        limit=32,
        thread_name="test-interrupted-stderr-drain",
    )
    stop_read_fd = drain._stop_read_fd
    real_read = os.read
    read_interrupted = False

    def interrupt_data_read_once(descriptor: int, size: int) -> bytes:
        nonlocal read_interrupted
        if descriptor == read_fd and not read_interrupted:
            read_interrupted = True
            raise InterruptedError
        return real_read(descriptor, size)

    real_close = os.close

    def fail_stop_read_close(descriptor: int) -> None:
        if descriptor == stop_read_fd:
            raise OSError("injected stop-read close failure")
        real_close(descriptor)

    monkeypatch.setattr(os, "read", interrupt_data_read_once)
    monkeypatch.setattr(os, "close", fail_stop_read_close)
    os.write(write_fd, b"evidence")
    os.close(write_fd)
    assert drain.join(1.0)
    assert drain.complete
    assert drain.stop_until(time.monotonic() + 1.0)
    retained, seen, truncated, complete, error = drain.snapshot()
    assert (retained, seen, truncated, complete, error) == (
        b"evidence",
        8,
        True,
        True,
        "OSError",
    )
    assert pipe.close_calls == 1
    monkeypatch.setattr(os, "close", real_close)
    os.close(read_fd)
    os.close(stop_read_fd)
    assert _open_fd_count() == initial_fds


def test_stderr_drain_stop_is_bounded_and_tolerates_control_syscall_faults(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_read = os.read
    real_write = os.write
    real_close = os.close

    read_fd, write_fd = os.pipe()
    pipe = cast(IO[bytes], os.fdopen(read_fd, "rb", buffering=0))
    drain = processes_module._BoundedStderrDrain(
        pipe,
        limit=32,
        thread_name="test-control-read-fault",
    )
    stop_read_fd = drain._stop_read_fd

    def fail_control_read(descriptor: int, size: int) -> bytes:
        if descriptor == stop_read_fd:
            raise BlockingIOError
        return real_read(descriptor, size)

    monkeypatch.setattr(os, "read", fail_control_read)
    assert not drain.close()
    assert drain.stop_until(time.monotonic() + 1.0)
    assert drain.snapshot()[2]
    os.close(write_fd)
    monkeypatch.setattr(os, "read", real_read)

    read_fd, write_fd = os.pipe()
    pipe = cast(IO[bytes], os.fdopen(read_fd, "rb", buffering=0))
    drain = processes_module._BoundedStderrDrain(
        pipe,
        limit=32,
        thread_name="test-control-write-interruption",
    )
    stop_write_fd = drain._stop_write_fd
    write_interrupted = False

    def interrupt_control_write_once(descriptor: int, data: bytes) -> int:
        nonlocal write_interrupted
        if descriptor == stop_write_fd and not write_interrupted:
            write_interrupted = True
            raise InterruptedError
        return real_write(descriptor, data)

    monkeypatch.setattr(os, "write", interrupt_control_write_once)
    assert drain.stop_until(time.monotonic() + 1.0)
    os.close(write_fd)
    monkeypatch.setattr(os, "write", real_write)

    read_fd, write_fd = os.pipe()
    pipe = cast(IO[bytes], os.fdopen(read_fd, "rb", buffering=0))
    drain = processes_module._BoundedStderrDrain(
        pipe,
        limit=32,
        thread_name="test-control-write-full",
    )
    stop_write_fd = drain._stop_write_fd

    def block_control_write(descriptor: int, data: bytes) -> int:
        if descriptor == stop_write_fd:
            raise BlockingIOError
        return real_write(descriptor, data)

    monkeypatch.setattr(os, "write", block_control_write)
    drain.stop()
    monkeypatch.setattr(os, "write", real_write)
    os.close(write_fd)
    assert drain.join(1.0)

    def fail_stop_write_close(descriptor: int) -> None:
        if descriptor == stop_write_fd:
            raise OSError("injected stop-write close failure")
        real_close(descriptor)

    monkeypatch.setattr(os, "close", fail_stop_write_close)
    assert drain.close()
    assert drain.snapshot()[4] == "OSError"
    monkeypatch.setattr(os, "close", real_close)
    os.close(stop_write_fd)

    read_fd, write_fd = os.pipe()
    pipe = cast(IO[bytes], os.fdopen(read_fd, "rb", buffering=0))
    drain = processes_module._BoundedStderrDrain(
        pipe,
        limit=32,
        thread_name="test-control-write-error",
    )
    stop_write_fd = drain._stop_write_fd

    def fail_control_write(descriptor: int, data: bytes) -> int:
        if descriptor == stop_write_fd:
            raise OSError("injected stop-write failure")
        return real_write(descriptor, data)

    monkeypatch.setattr(os, "write", fail_control_write)
    drain.stop()
    assert drain.snapshot()[4] == "OSError"
    monkeypatch.setattr(os, "write", real_write)
    assert drain.stop_until(time.monotonic() + 1.0)
    os.close(write_fd)


def test_close_cuts_off_inherited_stderr_without_thread_or_fd_leak() -> None:
    code = """
import os
import time
if os.fork() == 0:
    time.sleep(0.75)
    os._exit(0)
os.write(2, b'direct-ready\\n')
time.sleep(0.03)
"""
    initial_fds = _open_fd_count()
    initial_drain_threads = _stderr_drain_thread_names()
    workers = WorkerProcessSet(terminate_grace_seconds=0.02)
    launched = workers.launch(0, _python(code))
    _wait_for_stderr(workers, 0, b"direct-ready")
    exit_deadline = time.monotonic() + 0.3
    while workers.status(0).running and time.monotonic() < exit_deadline:
        time.sleep(0.005)
    assert not workers.status(0).running

    started = time.monotonic()
    closed_statuses = workers.close()
    elapsed = time.monotonic() - started
    status = closed_statuses[0]

    assert elapsed < 0.3
    assert status.returncode == 0
    assert status.stderr == b"direct-ready\n"
    assert status.stderr_truncated
    assert status.stderr_complete
    assert status.stderr_drain_error is None
    _assert_reaped(launched.pid)
    assert _stderr_drain_thread_names() == initial_drain_threads
    assert _open_fd_count() == initial_fds


def test_nonzero_exit_and_complete_stderr_are_retained_as_evidence() -> None:
    code = "import os; os.write(2,b'worker failed\\n'); raise SystemExit(7)"
    with WorkerProcessSet() as workers:
        workers.launch(4, _python(code))
        status = workers.wait(4, timeout_seconds=2.0)

    assert status.returncode == 7
    assert not status.running
    assert status.stderr == b"worker failed\n"
    assert status.stderr_bytes_seen == len(status.stderr)
    assert not status.stderr_truncated
    assert status.stderr_complete
    _assert_reaped(status.pid)


def test_worker_internal_error_paths_preserve_exact_process_state() -> None:
    class MissingStderrProcess:
        stderr = None

    with pytest.raises(processes_module.WorkerProcessError, match="stderr pipe"):
        processes_module._WorkerProcess(
            cast(subprocess.Popen[bytes], MissingStderrProcess()),
            WorkerSpec(0, _python("pass")),
            stderr_limit_bytes=32,
        )

    class LookupRaceProcess:
        def __init__(self) -> None:
            self.poll_calls = 0

        def poll(self) -> int | None:
            self.poll_calls += 1
            return None if self.poll_calls == 1 else 0

        def terminate(self) -> NoReturn:
            raise ProcessLookupError

        def kill(self) -> NoReturn:
            raise ProcessLookupError

    worker = object.__new__(processes_module._WorkerProcess)
    terminate_race = LookupRaceProcess()
    cast(Any, worker)._process = terminate_race
    worker.terminate_if_running()
    assert terminate_race.poll_calls == 2

    kill_race = LookupRaceProcess()
    cast(Any, worker)._process = kill_race
    worker.kill_if_running()
    assert kill_race.poll_calls == 2


def test_wait_reports_a_bounded_drain_stop_timeout_and_close_retries_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workers = WorkerProcessSet()
    launched = workers.launch(0, _python("pass"))
    real_stop_drain = processes_module._WorkerProcess.stop_drain_until

    def time_out_drain_stop(worker: processes_module._WorkerProcess, deadline: float) -> bool:
        del worker, deadline
        return False

    monkeypatch.setattr(processes_module._WorkerProcess, "stop_drain_until", time_out_drain_stop)
    with pytest.raises(WorkerTimeoutError, match="stderr drain timed out"):
        workers.wait(0, timeout_seconds=1.0)
    monkeypatch.setattr(processes_module._WorkerProcess, "stop_drain_until", real_stop_drain)
    status = workers.close()[0]
    assert status.pid == launched.pid
    assert status.returncode == 0
    assert status.stderr_complete
    _assert_reaped(launched.pid)


def test_graceful_abort_uses_sigterm_and_reaps_child() -> None:
    code = """
import os
import signal
import sys
import time
signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
os.write(2, b'ready\\n')
while True:
    time.sleep(1)
"""
    workers = WorkerProcessSet(terminate_grace_seconds=0.5)
    launched = workers.launch(0, _python(code))
    _wait_for_stderr(workers, 0, b"ready")
    statuses = workers.abort()

    assert workers.closed
    assert len(statuses) == 1
    assert statuses[0].pid == launched.pid
    assert statuses[0].returncode == 0
    assert statuses[0].stderr_complete
    _assert_reaped(launched.pid)


def test_abort_uses_one_grace_deadline_then_kills_only_exact_survivors() -> None:
    code = """
import os
import signal
import time
signal.signal(signal.SIGTERM, signal.SIG_IGN)
os.write(2, b'ready\\n')
while True:
    time.sleep(1)
"""
    grace = 0.08
    workers = WorkerProcessSet(terminate_grace_seconds=grace)
    first = workers.launch(0, _python(code))
    second = workers.launch(1, _python(code))
    _wait_for_stderr(workers, 0, b"ready")
    _wait_for_stderr(workers, 1, b"ready")

    started = time.monotonic()
    statuses = workers.close()
    elapsed = time.monotonic() - started

    assert elapsed < 0.6
    assert {status.pid for status in statuses} == {first.pid, second.pid}
    assert all(status.returncode == -signal.SIGKILL for status in statuses)
    assert all(status.stderr_complete for status in statuses)
    _assert_reaped(first.pid)
    _assert_reaped(second.pid)


def test_abort_reraises_first_base_exception_after_complete_best_effort_cleanup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    code = """
import os
import signal
import time
signal.signal(signal.SIGTERM, signal.SIG_IGN)
os.write(2, b'ready\\n')
while True:
    time.sleep(1)
"""
    initial_drain_threads = _stderr_drain_thread_names()
    workers = WorkerProcessSet(terminate_grace_seconds=0.03)
    first = workers.launch(0, _python(code))
    second = workers.launch(1, _python(code))
    _wait_for_stderr(workers, 0, b"ready")
    _wait_for_stderr(workers, 1, b"ready")
    real_terminate = processes_module._WorkerProcess.terminate_if_running
    real_kill = processes_module._WorkerProcess.kill_if_running
    real_wait = processes_module._WorkerProcess.wait_process_until
    real_stop_drain = processes_module._WorkerProcess.stop_drain_until
    real_status = processes_module._WorkerProcess.status
    terminate_interrupted = False
    kill_faulted = False
    rank_zero_wait_calls = 0
    stop_faulted = False
    status_faulted = False

    def interrupt_first_terminate(worker: processes_module._WorkerProcess) -> None:
        nonlocal terminate_interrupted
        if worker.spec.rank == 0 and not terminate_interrupted:
            terminate_interrupted = True
            raise KeyboardInterrupt("injected terminate interruption")
        real_terminate(worker)

    def fail_first_kill(worker: processes_module._WorkerProcess) -> None:
        nonlocal kill_faulted
        if worker.spec.rank == 0 and not kill_faulted:
            kill_faulted = True
            raise RuntimeError("injected later kill fault")
        real_kill(worker)

    def fault_waits(worker: processes_module._WorkerProcess, deadline: float) -> None:
        nonlocal rank_zero_wait_calls
        if worker.spec.rank == 0:
            rank_zero_wait_calls += 1
            if rank_zero_wait_calls == 1:
                raise SystemExit("injected terminate-wait fault")
            if rank_zero_wait_calls == 2:
                raise RuntimeError("injected reap-wait fault")
        real_wait(worker, deadline)

    def fail_first_drain_stop(worker: processes_module._WorkerProcess, deadline: float) -> bool:
        nonlocal stop_faulted
        if worker.spec.rank == 0 and not stop_faulted:
            stop_faulted = True
            return False
        return real_stop_drain(worker, deadline)

    def fail_first_status(worker: processes_module._WorkerProcess) -> WorkerStatus:
        nonlocal status_faulted
        if not status_faulted:
            status_faulted = True
            raise LookupError("injected status fault")
        return real_status(worker)

    monkeypatch.setattr(
        processes_module._WorkerProcess,
        "terminate_if_running",
        interrupt_first_terminate,
    )
    monkeypatch.setattr(processes_module._WorkerProcess, "kill_if_running", fail_first_kill)
    monkeypatch.setattr(processes_module._WorkerProcess, "wait_process_until", fault_waits)
    monkeypatch.setattr(processes_module._WorkerProcess, "stop_drain_until", fail_first_drain_stop)
    monkeypatch.setattr(processes_module._WorkerProcess, "status", fail_first_status)

    with pytest.raises(KeyboardInterrupt, match="injected terminate interruption"):
        workers.close()

    assert workers.closed
    statuses = workers.statuses
    assert {status.pid for status in statuses} == {first.pid, second.pid}
    assert all(status.returncode == -signal.SIGKILL for status in statuses)
    assert all(status.stderr_complete for status in statuses)
    assert workers.close() == statuses
    _assert_reaped(first.pid)
    _assert_reaped(second.pid)
    assert _stderr_drain_thread_names() == initial_drain_threads


def test_incomplete_faulted_abort_can_be_retried_to_reap_and_stop_drainer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    code = """
import os
import signal
import time
signal.signal(signal.SIGTERM, signal.SIG_IGN)
os.write(2, b'ready\\n')
while True:
    time.sleep(1)
"""
    initial_drain_threads = _stderr_drain_thread_names()
    workers = WorkerProcessSet(terminate_grace_seconds=0.0)
    launched = workers.launch(0, _python(code))
    _wait_for_stderr(workers, 0, b"ready")
    real_kill = processes_module._WorkerProcess.kill_if_running

    def fail_kill(worker: processes_module._WorkerProcess) -> NoReturn:
        del worker
        raise RuntimeError("injected persistent kill fault")

    monkeypatch.setattr(processes_module, "_KILL_REAP_SECONDS", 0.03)
    monkeypatch.setattr(processes_module._WorkerProcess, "kill_if_running", fail_kill)
    retried_statuses: tuple[WorkerStatus, ...] | None = None
    try:
        with pytest.raises(RuntimeError, match="injected persistent kill fault"):
            workers.close()
        assert not workers.closed
        assert workers.status(0).running
        with pytest.raises(WorkerValidationError, match="closed"):
            workers.launch(1, _python("pass"))

        monkeypatch.setattr(processes_module._WorkerProcess, "kill_if_running", real_kill)
        retried_statuses = workers.close()
    finally:
        monkeypatch.setattr(processes_module._WorkerProcess, "kill_if_running", real_kill)
        if not workers.closed:
            workers.close()

    assert retried_statuses is not None
    assert retried_statuses[0].pid == launched.pid
    assert retried_statuses[0].returncode == -signal.SIGKILL
    assert retried_statuses[0].stderr_complete
    _assert_reaped(launched.pid)
    assert _stderr_drain_thread_names() == initial_drain_threads


def test_wait_timeout_does_not_signal_child_and_close_remains_idempotent() -> None:
    code = "import os,time; os.write(2,b'ready\\n'); time.sleep(10)"
    workers = WorkerProcessSet(terminate_grace_seconds=0.02)
    launched = workers.launch(0, _python(code))
    _wait_for_stderr(workers, 0, b"ready")

    with pytest.raises(WorkerTimeoutError, match="wait timed out"):
        workers.wait(0, timeout_seconds=0.01)
    assert workers.status(0).running

    first_close = workers.close()
    second_close = workers.close()
    assert first_close == second_close
    assert first_close[0].pid == launched.pid
    assert first_close[0].returncode is not None
    _assert_reaped(launched.pid)
    with pytest.raises(WorkerValidationError, match="closed"):
        workers.__enter__()


def test_duplicate_unknown_and_closed_rank_operations_are_rejected_without_leaking() -> None:
    code = "import os,time; os.write(2,b'ready\\n'); time.sleep(10)"
    workers = WorkerProcessSet(terminate_grace_seconds=0.02)
    launched = workers.launch(0, _python(code))
    _wait_for_stderr(workers, 0, b"ready")

    with pytest.raises(WorkerValidationError, match="already launched"):
        workers.launch(0, _python("pass"))
    assert workers.status(0).running
    with pytest.raises(WorkerValidationError, match="was not launched"):
        workers.status(1)
    with pytest.raises(WorkerValidationError, match="was not launched"):
        workers.wait(1, timeout_seconds=0.1)

    workers.close()
    with pytest.raises(WorkerValidationError, match="closed"):
        workers.launch(1, _python("pass"))
    _assert_reaped(launched.pid)


def test_later_spawn_failure_rolls_back_and_reaps_every_prior_child() -> None:
    code = """
import os
import signal
import time
signal.signal(signal.SIGTERM, signal.SIG_IGN)
os.write(2, b'ready\\n')
while True:
    time.sleep(1)
"""
    workers = WorkerProcessSet(terminate_grace_seconds=0.03)
    launched = workers.launch(0, _python(code))
    _wait_for_stderr(workers, 0, b"ready")

    with pytest.raises(WorkerSpawnError, match="rank 1") as captured:
        workers.launch(1, ("/definitely/not/a/shardlift-executable",))

    assert isinstance(captured.value.__cause__, FileNotFoundError)
    assert workers.closed
    assert workers.pids == (launched.pid,)
    status = workers.status(0)
    assert status.returncode == -signal.SIGKILL
    assert status.stderr_complete
    _assert_reaped(launched.pid)


def test_launch_preserves_spawn_or_cancellation_when_rollback_also_faults(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_regular_spawn(
        spec: WorkerSpec,
        *,
        pass_fds: tuple[int, ...],
        stderr_limit_bytes: int,
        pending_owner: processes_module._PendingDirectChild | None = None,
    ) -> NoReturn:
        del spec, pass_fds, stderr_limit_bytes, pending_owner
        raise OSError("injected spawn failure")

    def interrupt_cleanup(workers: WorkerProcessSet) -> NoReturn:
        del workers
        raise KeyboardInterrupt("injected rollback interruption")

    monkeypatch.setattr(processes_module, "_spawn", fail_regular_spawn)
    monkeypatch.setattr(WorkerProcessSet, "_abort_locked", interrupt_cleanup)
    with pytest.raises(WorkerSpawnError) as regular_failure:
        WorkerProcessSet().launch(0, _python("pass"))
    cause = regular_failure.value.__cause__
    assert isinstance(cause, OSError)
    assert "KeyboardInterrupt" in " ".join(getattr(cause, "__notes__", ()))

    def interrupt_spawn(
        spec: WorkerSpec,
        *,
        pass_fds: tuple[int, ...],
        stderr_limit_bytes: int,
        pending_owner: processes_module._PendingDirectChild | None = None,
    ) -> NoReturn:
        del spec, pass_fds, stderr_limit_bytes, pending_owner
        raise KeyboardInterrupt("injected spawn cancellation")

    def fail_cleanup(workers: WorkerProcessSet) -> NoReturn:
        del workers
        raise RuntimeError("injected rollback failure")

    monkeypatch.setattr(processes_module, "_spawn", interrupt_spawn)
    monkeypatch.setattr(WorkerProcessSet, "_abort_locked", fail_cleanup)
    with pytest.raises(KeyboardInterrupt, match="spawn cancellation") as cancellation:
        WorkerProcessSet().launch(0, _python("pass"))
    assert "RuntimeError" in " ".join(getattr(cancellation.value, "__notes__", ()))


def test_partial_spawn_initialization_failure_kills_reaps_and_closes_pipe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_popen = subprocess.Popen
    spawned: list[subprocess.Popen[bytes]] = []

    def recording_popen(*args: Any, **kwargs: Any) -> subprocess.Popen[bytes]:
        process: subprocess.Popen[bytes] = cast(Any, real_popen(*args, **kwargs))
        spawned.append(process)
        return process

    def fail_worker_initialization(*args: Any, **kwargs: Any) -> NoReturn:
        del args, kwargs
        raise RuntimeError("injected worker initialization failure")

    monkeypatch.setattr(subprocess, "Popen", recording_popen)
    monkeypatch.setattr(processes_module, "_WorkerProcess", fail_worker_initialization)
    workers = WorkerProcessSet()
    with pytest.raises(WorkerSpawnError, match="rank 0") as captured:
        workers.launch(0, _python("import time; time.sleep(10)"))

    assert isinstance(captured.value.__cause__, RuntimeError)
    assert workers.closed
    assert len(spawned) == 1
    process = spawned[0]
    assert process.returncode == -signal.SIGTERM
    assert process.stderr is not None and process.stderr.closed
    _assert_reaped(process.pid)


def test_cancellation_during_later_spawn_still_cleans_prior_children(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    code = """
import os
import signal
import time
signal.signal(signal.SIGTERM, signal.SIG_IGN)
os.write(2, b'ready\\n')
while True:
    time.sleep(1)
"""
    workers = WorkerProcessSet(terminate_grace_seconds=0.0)
    launched = workers.launch(0, _python(code))
    _wait_for_stderr(workers, 0, b"ready")

    def interrupt_spawn(
        spec: WorkerSpec,
        *,
        pass_fds: tuple[int, ...],
        stderr_limit_bytes: int,
        pending_owner: processes_module._PendingDirectChild | None = None,
    ) -> NoReturn:
        del spec, pass_fds, stderr_limit_bytes, pending_owner
        raise KeyboardInterrupt

    monkeypatch.setattr(processes_module, "_spawn", interrupt_spawn)
    with pytest.raises(KeyboardInterrupt):
        workers.launch(1, _python("pass"))

    assert workers.closed
    assert workers.status(0).returncode == -signal.SIGKILL
    _assert_reaped(launched.pid)


def test_launch_status_failure_is_transactional_and_retains_exact_cause(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    primary = LookupError("injected initial status failure")
    fake = _FakeTransactionalWorker(3, status_failure=primary)

    def fake_spawn(
        spec: WorkerSpec,
        *,
        pass_fds: tuple[int, ...],
        stderr_limit_bytes: int,
        pending_owner: processes_module._PendingDirectChild | None = None,
    ) -> processes_module._WorkerProcess:
        del pending_owner
        assert (spec.rank, pass_fds) == (3, ())
        assert stderr_limit_bytes > 0
        return cast(processes_module._WorkerProcess, fake)

    monkeypatch.setattr(processes_module, "_spawn", fake_spawn)
    workers = WorkerProcessSet()
    with pytest.raises(WorkerSpawnError) as captured:
        workers.launch(3, _python("pass"))

    assert captured.value.__cause__ is primary
    assert workers.closed
    assert workers.pids == (fake.pid,)
    assert fake.terminate_calls == 1
    assert fake.kill_calls == 0
    assert fake.status_calls == 2
    assert workers.status(3).returncode == -signal.SIGTERM


def test_launch_registration_failure_cleans_unregistered_worker_and_prior_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    primary = MemoryError("injected worker registration failure")
    fake = _FakeTransactionalWorker(5)

    class RejectingWorkerMap(dict[int, processes_module._WorkerProcess]):
        def __setitem__(self, key: int, value: processes_module._WorkerProcess) -> None:
            del key, value
            raise primary

    def fake_spawn(
        spec: WorkerSpec,
        *,
        pass_fds: tuple[int, ...],
        stderr_limit_bytes: int,
        pending_owner: processes_module._PendingDirectChild | None = None,
    ) -> processes_module._WorkerProcess:
        del spec, pass_fds, stderr_limit_bytes, pending_owner
        return cast(processes_module._WorkerProcess, fake)

    monkeypatch.setattr(processes_module, "_spawn", fake_spawn)
    workers = WorkerProcessSet()
    cast(Any, workers)._workers = RejectingWorkerMap()
    with pytest.raises(WorkerSpawnError) as captured:
        workers.launch(5, _python("pass"))

    assert captured.value.__cause__ is primary
    assert workers.closed
    assert workers.pids == (fake.pid,)
    assert fake.terminate_calls == 1
    assert fake.kill_calls == 0
    assert fake.status_calls == 2


def test_exact_observer_failure_closes_capability_and_only_waits_boundedly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    primary = GeneratorExit("injected observer cancellation")

    class Pipe:
        closed = False

        def close(self) -> None:
            self.closed = True

    class PartialProcess:
        pid = 31_337

        def __init__(self) -> None:
            self.stderr = Pipe()
            self.kill_calls = 0
            self.wait_timeouts: list[float | None] = []

        def poll(self) -> None:
            return None

        def kill(self) -> None:
            self.kill_calls += 1

        def wait(self, timeout: float | None = None) -> int:
            self.wait_timeouts.append(timeout)
            assert timeout is not None
            raise subprocess.TimeoutExpired(("fake-worker",), timeout)

    process = PartialProcess()
    deferred: list[tuple[int, BaseException]] = []
    signal_calls: list[tuple[int, int, signal.Signals]] = []

    def fake_popen(*args: Any, **kwargs: Any) -> Any:
        del args, kwargs
        return process

    def observer(rank: int, pid: int) -> NoReturn:
        assert (rank, pid) == (7, process.pid)
        raise primary

    def sender(rank: int, pid: int, selected_signal: signal.Signals) -> None:
        signal_calls.append((rank, pid, selected_signal))

    def defer(
        selected: subprocess.Popen[bytes],
        spec: WorkerSpec,
        error: BaseException,
    ) -> None:
        assert selected is cast(Any, process)
        deferred.append((spec.rank, error))

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    monkeypatch.setattr(processes_module, "_start_deferred_reaper", defer)
    with pytest.raises(GeneratorExit) as captured:
        processes_module._spawn(
            WorkerSpec(7, _python("pass")),
            pass_fds=(),
            stderr_limit_bytes=32,
            spawn_observer=observer,
            signal_sender=sender,
        )

    assert captured.value is primary
    assert process.stderr.closed
    assert process.kill_calls == 0
    assert process.wait_timeouts == [processes_module._SPAWN_ROLLBACK_SECONDS]
    assert signal_calls == []
    assert deferred == [(7, primary)]


def test_partial_spawn_signal_failure_never_masks_initialization_primary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    primary = ValueError("injected worker initialization primary")
    secondary = RuntimeError("injected exact signal failure")

    class Pipe:
        closed = False

        def close(self) -> None:
            self.closed = True

    class PartialProcess:
        pid = 31_338

        def __init__(self) -> None:
            self.stderr = Pipe()
            self.kill_calls = 0
            self.wait_timeouts: list[float | None] = []

        def poll(self) -> None:
            return None

        def kill(self) -> None:
            self.kill_calls += 1
            raise AssertionError("exact mode used raw Popen.kill")

        def wait(self, timeout: float | None = None) -> int:
            self.wait_timeouts.append(timeout)
            return -signal.SIGKILL

    process = PartialProcess()
    observed: list[tuple[int, int]] = []
    signals: list[tuple[int, int, signal.Signals]] = []

    def fake_popen(*args: Any, **kwargs: Any) -> Any:
        del args, kwargs
        return process

    def observer(rank: int, pid: int) -> None:
        observed.append((rank, pid))

    def sender(rank: int, pid: int, selected_signal: signal.Signals) -> NoReturn:
        signals.append((rank, pid, selected_signal))
        raise secondary

    def fail_initialization(*args: Any, **kwargs: Any) -> NoReturn:
        del args, kwargs
        assert observed == [(8, process.pid)]
        raise primary

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    monkeypatch.setattr(processes_module, "_WorkerProcess", fail_initialization)
    with pytest.raises(ValueError) as captured:
        processes_module._spawn(
            WorkerSpec(8, _python("pass")),
            pass_fds=(),
            stderr_limit_bytes=32,
            spawn_observer=observer,
            signal_sender=sender,
        )

    assert captured.value is primary
    assert process.stderr.closed
    assert process.kill_calls == 0
    assert process.wait_timeouts == [processes_module._SPAWN_ROLLBACK_SECONDS]
    assert signals == [(8, process.pid, signal.SIGKILL)]
    assert "RuntimeError" in " ".join(getattr(primary, "__notes__", ()))


def test_interrupted_process_attach_recovers_unobserved_pending_ownership(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    primary = KeyboardInterrupt("injected process-attach interruption")
    spawned: list[subprocess.Popen[bytes]] = []
    observed: list[tuple[int, int]] = []
    sent: list[tuple[int, int, signal.Signals]] = []
    attach_calls = 0
    real_popen = subprocess.Popen

    def recording_popen(*args: Any, **kwargs: Any) -> subprocess.Popen[bytes]:
        process: subprocess.Popen[bytes] = cast(Any, real_popen(*args, **kwargs))
        spawned.append(process)
        return process

    def interrupt_before_attach(
        owner: processes_module._PendingDirectChild,
        process: subprocess.Popen[bytes],
    ) -> NoReturn:
        nonlocal attach_calls
        attach_calls += 1
        assert object.__getattribute__(owner, "_process") is None
        assert process is spawned[0]
        raise primary

    def observer(rank: int, pid: int) -> None:
        observed.append((rank, pid))

    def sender(rank: int, pid: int, selected_signal: signal.Signals) -> None:
        sent.append((rank, pid, selected_signal))

    def forbid_raw_signal(process: subprocess.Popen[bytes]) -> NoReturn:
        del process
        raise AssertionError("unobserved recovered child reached a raw Popen signal")

    monkeypatch.setattr(processes_module, "_KILL_REAP_SECONDS", 0.02)
    monkeypatch.setattr(
        processes_module._PendingDirectChild, "attach_process", interrupt_before_attach
    )
    monkeypatch.setattr(real_popen, "terminate", forbid_raw_signal)
    monkeypatch.setattr(real_popen, "kill", forbid_raw_signal)
    monkeypatch.setattr(subprocess, "Popen", recording_popen)
    workers = WorkerProcessSet(
        terminate_grace_seconds=0.0,
        spawn_observer=observer,
        signal_sender=sender,
    )

    with pytest.raises(KeyboardInterrupt) as captured:
        workers.launch(11, _python("import time; time.sleep(0.2)"))

    assert captured.value is primary
    assert attach_calls == 1
    process = spawned[0]
    assert observed == []
    assert sent == []
    assert workers.owned_identities == ((11, process.pid),)
    assert workers.observed_identities == ()
    assert not _is_closed(workers)
    assert not _all_reaped(workers)
    assert workers.status(11).running

    natural_exit_deadline = time.monotonic() + 1.0
    while process.poll() is None and time.monotonic() < natural_exit_deadline:
        time.sleep(0.005)
    assert process.returncode == 0
    statuses = workers.close()
    assert _is_closed(workers)
    assert _all_reaped(workers)
    assert statuses[0].pid == process.pid
    assert statuses[0].returncode == 0
    assert statuses[0].stderr_truncated
    assert not statuses[0].stderr_complete
    _assert_reaped(process.pid)


def test_interrupted_authority_mark_recovers_observed_pending_ownership(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    primary = KeyboardInterrupt("injected authority-mark interruption")
    spawned: list[subprocess.Popen[bytes]] = []
    observed: list[tuple[int, int]] = []
    sent: list[tuple[int, int, signal.Signals]] = []
    mark_calls = 0
    real_popen = subprocess.Popen

    def recording_popen(*args: Any, **kwargs: Any) -> subprocess.Popen[bytes]:
        process: subprocess.Popen[bytes] = cast(Any, real_popen(*args, **kwargs))
        spawned.append(process)
        return process

    def observer(rank: int, pid: int) -> None:
        observed.append((rank, pid))

    def interrupt_before_mark(owner: processes_module._PendingDirectChild) -> NoReturn:
        nonlocal mark_calls
        mark_calls += 1
        assert not object.__getattribute__(owner, "_authority_acquired")
        raise primary

    def sender(rank: int, pid: int, selected_signal: signal.Signals) -> None:
        sent.append((rank, pid, selected_signal))
        os.kill(pid, selected_signal)

    def forbid_raw_signal(process: subprocess.Popen[bytes]) -> NoReturn:
        del process
        raise AssertionError("observed recovered child reached a raw Popen signal")

    monkeypatch.setattr(
        processes_module._PendingDirectChild,
        "mark_authority_acquired",
        interrupt_before_mark,
    )
    monkeypatch.setattr(real_popen, "terminate", forbid_raw_signal)
    monkeypatch.setattr(real_popen, "kill", forbid_raw_signal)
    monkeypatch.setattr(subprocess, "Popen", recording_popen)
    workers = WorkerProcessSet(
        terminate_grace_seconds=0.0,
        spawn_observer=observer,
        signal_sender=sender,
    )

    with pytest.raises(KeyboardInterrupt) as captured:
        workers.launch(12, _python("import time; time.sleep(10)"))

    assert captured.value is primary
    assert mark_calls == 1
    process = spawned[0]
    identity = (12, process.pid)
    assert observed == [identity]
    assert workers.owned_identities == (identity,)
    assert workers.observed_identities == (identity,)
    assert _is_closed(workers)
    assert _all_reaped(workers)
    assert sent
    assert all((rank, pid) == identity for rank, pid, _ in sent)
    assert workers.status(12).returncode in (-signal.SIGTERM, -signal.SIGKILL)
    _assert_reaped(process.pid)


def test_interrupted_worker_attach_recovers_wrapped_drain_ownership(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    primary = KeyboardInterrupt("injected worker-attach interruption")
    spawned: list[subprocess.Popen[bytes]] = []
    observed: list[tuple[int, int]] = []
    sent: list[tuple[int, int, signal.Signals]] = []
    attach_calls = 0
    real_popen = subprocess.Popen

    def recording_popen(*args: Any, **kwargs: Any) -> subprocess.Popen[bytes]:
        process: subprocess.Popen[bytes] = cast(Any, real_popen(*args, **kwargs))
        spawned.append(process)
        return process

    def observer(rank: int, pid: int) -> None:
        observed.append((rank, pid))

    def interrupt_before_worker_attach(
        owner: processes_module._PendingDirectChild,
        worker: processes_module._WorkerProcess,
    ) -> NoReturn:
        nonlocal attach_calls
        attach_calls += 1
        assert object.__getattribute__(owner, "_worker") is None
        assert worker.pid == spawned[0].pid
        raise primary

    def sender(rank: int, pid: int, selected_signal: signal.Signals) -> None:
        sent.append((rank, pid, selected_signal))
        os.kill(pid, selected_signal)

    def forbid_raw_signal(process: subprocess.Popen[bytes]) -> NoReturn:
        del process
        raise AssertionError("wrapped recovered child reached a raw Popen signal")

    monkeypatch.setattr(
        processes_module._PendingDirectChild,
        "attach_worker",
        interrupt_before_worker_attach,
    )
    monkeypatch.setattr(real_popen, "terminate", forbid_raw_signal)
    monkeypatch.setattr(real_popen, "kill", forbid_raw_signal)
    monkeypatch.setattr(subprocess, "Popen", recording_popen)
    workers = WorkerProcessSet(
        terminate_grace_seconds=0.0,
        spawn_observer=observer,
        signal_sender=sender,
    )

    with pytest.raises(KeyboardInterrupt) as captured:
        workers.launch(13, _python("import time; time.sleep(10)"))

    assert captured.value is primary
    assert attach_calls == 1
    process = spawned[0]
    identity = (13, process.pid)
    assert observed == [identity]
    assert workers.owned_identities == (identity,)
    assert workers.observed_identities == (identity,)
    assert _is_closed(workers)
    assert _all_reaped(workers)
    status = workers.status(13)
    assert status.returncode in (-signal.SIGTERM, -signal.SIGKILL)
    assert status.stderr_complete
    assert status.stderr_drain_error is None
    assert sent
    assert all((rank, pid) == identity for rank, pid, _ in sent)
    _assert_reaped(process.pid)


def test_process_set_retains_unobserved_pending_child_until_natural_reap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    primary = GeneratorExit("injected observer cancellation")
    spawned: list[subprocess.Popen[bytes]] = []
    observed: list[tuple[int, int]] = []
    sent: list[tuple[int, int, signal.Signals]] = []
    real_popen = subprocess.Popen

    def recording_popen(*args: Any, **kwargs: Any) -> subprocess.Popen[bytes]:
        process: subprocess.Popen[bytes] = cast(Any, real_popen(*args, **kwargs))
        spawned.append(process)
        return process

    def observer(rank: int, pid: int) -> NoReturn:
        observed.append((rank, pid))
        assert workers.owned_identities == ((rank, pid),)
        assert workers.observed_identities == ()
        raise primary

    def sender(rank: int, pid: int, selected_signal: signal.Signals) -> None:
        sent.append((rank, pid, selected_signal))

    def forbid_raw_signal(process: subprocess.Popen[bytes]) -> NoReturn:
        del process
        raise AssertionError("unobserved pending child reached a raw Popen signal")

    def forbid_deferred_reaper(*args: Any, **kwargs: Any) -> NoReturn:
        del args, kwargs
        raise AssertionError("set-owned child was handed to a daemon reaper")

    monkeypatch.setattr(processes_module, "_KILL_REAP_SECONDS", 0.02)
    monkeypatch.setattr(processes_module, "_start_deferred_reaper", forbid_deferred_reaper)
    monkeypatch.setattr(real_popen, "terminate", forbid_raw_signal)
    monkeypatch.setattr(real_popen, "kill", forbid_raw_signal)
    monkeypatch.setattr(subprocess, "Popen", recording_popen)
    workers = WorkerProcessSet(
        terminate_grace_seconds=0.0,
        spawn_observer=observer,
        signal_sender=sender,
    )

    with pytest.raises(GeneratorExit) as captured:
        workers.launch(7, _python("import time; time.sleep(0.15)"))

    assert captured.value is primary
    assert len(spawned) == 1
    process = spawned[0]
    assert observed == [(7, process.pid)]
    assert sent == []
    assert workers.owned_identities == ((7, process.pid),)
    assert workers.observed_identities == ()
    assert workers.pids == (process.pid,)
    assert not _is_closed(workers)
    assert not _all_reaped(workers)
    pending_status = workers.status(7)
    assert pending_status.running
    assert pending_status.stderr_truncated
    assert not pending_status.stderr_complete
    assert pending_status.stderr_drain_error == (
        "stderr capture unavailable before worker registration"
    )
    with pytest.raises(WorkerTimeoutError):
        workers.wait(7, timeout_seconds=0.01)

    natural_exit_deadline = time.monotonic() + 1.0
    while process.poll() is None and time.monotonic() < natural_exit_deadline:
        time.sleep(0.005)
    assert process.returncode == 0
    assert _all_reaped(workers)
    assert not _is_closed(workers)

    statuses = workers.close()
    assert _is_closed(workers)
    assert statuses == workers.statuses
    assert statuses[0].returncode == 0
    assert not statuses[0].stderr_complete
    assert sent == []
    _assert_reaped(process.pid)


def test_observed_unwrapped_pending_retries_callback_only_cleanup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    primary = ValueError("injected worker wrapper failure")
    sender_enabled = False
    spawned: list[subprocess.Popen[bytes]] = []
    observed: list[tuple[int, int]] = []
    sent: list[tuple[int, int, signal.Signals]] = []
    real_popen = subprocess.Popen

    def recording_popen(*args: Any, **kwargs: Any) -> subprocess.Popen[bytes]:
        process: subprocess.Popen[bytes] = cast(Any, real_popen(*args, **kwargs))
        spawned.append(process)
        return process

    def observer(rank: int, pid: int) -> None:
        observed.append((rank, pid))
        assert workers.owned_identities == ((rank, pid),)
        assert workers.observed_identities == ()

    def sender(rank: int, pid: int, selected_signal: signal.Signals) -> None:
        sent.append((rank, pid, selected_signal))
        if not sender_enabled:
            raise RuntimeError("injected transient exact-signal failure")
        os.kill(pid, selected_signal)

    def fail_worker_initialization(*args: Any, **kwargs: Any) -> NoReturn:
        del args, kwargs
        raise primary

    def forbid_raw_signal(process: subprocess.Popen[bytes]) -> NoReturn:
        del process
        raise AssertionError("observed pending child reached a raw Popen signal")

    monkeypatch.setattr(processes_module, "_KILL_REAP_SECONDS", 0.02)
    monkeypatch.setattr(processes_module._WorkerProcess, "__init__", fail_worker_initialization)
    monkeypatch.setattr(real_popen, "terminate", forbid_raw_signal)
    monkeypatch.setattr(real_popen, "kill", forbid_raw_signal)
    monkeypatch.setattr(subprocess, "Popen", recording_popen)
    workers = WorkerProcessSet(
        terminate_grace_seconds=0.0,
        spawn_observer=observer,
        signal_sender=sender,
    )

    with pytest.raises(WorkerSpawnError) as captured:
        workers.launch(8, _python("import time; time.sleep(10)"))

    assert captured.value.__cause__ is primary
    process = spawned[0]
    assert observed == [(8, process.pid)]
    assert workers.owned_identities == ((8, process.pid),)
    assert workers.observed_identities == ((8, process.pid),)
    assert not _is_closed(workers)
    assert not _all_reaped(workers)
    assert workers.status(8).running
    assert sent == [
        (8, process.pid, signal.SIGTERM),
        (8, process.pid, signal.SIGKILL),
        (8, process.pid, signal.SIGKILL),
    ]

    sender_enabled = True
    statuses = workers.close()
    assert _is_closed(workers)
    assert _all_reaped(workers)
    assert statuses[0].pid == process.pid
    assert statuses[0].returncode in (-signal.SIGTERM, -signal.SIGKILL)
    assert statuses[0].stderr_truncated
    assert not statuses[0].stderr_complete
    assert any(selected_signal is signal.SIGTERM for _, _, selected_signal in sent[3:])
    _assert_reaped(process.pid)


def test_initial_status_failure_retains_observed_worker_for_cleanup_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    primary = LookupError("injected initial status failure")
    sender_enabled = False
    observed: list[tuple[int, int]] = []
    sent: list[tuple[int, int, signal.Signals]] = []
    real_status = processes_module._WorkerProcess.status
    status_failed = False

    def observer(rank: int, pid: int) -> None:
        observed.append((rank, pid))

    def sender(rank: int, pid: int, selected_signal: signal.Signals) -> None:
        sent.append((rank, pid, selected_signal))
        if not sender_enabled:
            raise RuntimeError("injected transient exact-signal failure")
        os.kill(pid, selected_signal)

    def fail_initial_status(worker: processes_module._WorkerProcess) -> WorkerStatus:
        nonlocal status_failed
        if not status_failed:
            status_failed = True
            raise primary
        return real_status(worker)

    monkeypatch.setattr(processes_module, "_KILL_REAP_SECONDS", 0.02)
    monkeypatch.setattr(processes_module._WorkerProcess, "status", fail_initial_status)
    workers = WorkerProcessSet(
        terminate_grace_seconds=0.0,
        spawn_observer=observer,
        signal_sender=sender,
    )

    with pytest.raises(WorkerSpawnError) as captured:
        workers.launch(9, _python("import time; time.sleep(10)"))

    assert captured.value.__cause__ is primary
    assert len(observed) == 1
    identity = observed[0]
    assert workers.owned_identities == (identity,)
    assert workers.observed_identities == (identity,)
    assert workers.status(9).running
    assert not _is_closed(workers)
    assert not _all_reaped(workers)

    sender_enabled = True
    statuses = workers.close()
    assert _is_closed(workers)
    assert _all_reaped(workers)
    assert statuses[0].pid == identity[1]
    assert statuses[0].returncode in (-signal.SIGTERM, -signal.SIGKILL)
    assert statuses[0].stderr_complete
    _assert_reaped(identity[1])


def test_insert_then_raise_registration_is_cleaned_once_and_reported_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    primary = MemoryError("injected post-insert registration failure")
    observed: list[tuple[int, int]] = []
    sent: list[tuple[int, int, signal.Signals]] = []

    class InsertThenRejectMap(dict[int, processes_module._WorkerProcess]):
        def __setitem__(self, key: int, value: processes_module._WorkerProcess) -> None:
            super().__setitem__(key, value)
            raise primary

    def observer(rank: int, pid: int) -> None:
        observed.append((rank, pid))

    def sender(rank: int, pid: int, selected_signal: signal.Signals) -> None:
        sent.append((rank, pid, selected_signal))
        if selected_signal is signal.SIGKILL:
            os.kill(pid, selected_signal)

    workers = WorkerProcessSet(
        terminate_grace_seconds=0.0,
        spawn_observer=observer,
        signal_sender=sender,
    )
    cast(Any, workers)._workers = InsertThenRejectMap()

    with pytest.raises(WorkerSpawnError) as captured:
        workers.launch(10, _python("import time; time.sleep(10)"))

    assert captured.value.__cause__ is primary
    assert len(observed) == 1
    identity = observed[0]
    assert workers.closed
    assert workers.all_reaped
    assert workers.owned_identities == (identity,)
    assert workers.observed_identities == (identity,)
    assert workers.pids == (identity[1],)
    assert len(workers.statuses) == 1
    assert sent == [
        (10, identity[1], signal.SIGTERM),
        (10, identity[1], signal.SIGKILL),
    ]
    assert len(workers.close()) == 1
    _assert_reaped(identity[1])


def test_exact_mode_uses_callbacks_for_partial_multirank_rollback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    primary = RuntimeError("injected second-rank initialization failure")
    observed: list[tuple[int, int]] = []
    sent: list[tuple[int, int, signal.Signals]] = []
    spawned: list[subprocess.Popen[bytes]] = []
    real_popen = subprocess.Popen
    real_worker_init = processes_module._WorkerProcess.__init__

    def recording_popen(*args: Any, **kwargs: Any) -> Any:
        process = real_popen(*args, **kwargs)
        spawned.append(process)
        return process

    def observer(rank: int, pid: int) -> None:
        observed.append((rank, pid))

    def sender(rank: int, pid: int, selected_signal: signal.Signals) -> None:
        assert (rank, pid) in observed
        sent.append((rank, pid, selected_signal))
        os.kill(pid, selected_signal)

    def init_or_fail(
        worker: processes_module._WorkerProcess,
        process: subprocess.Popen[bytes],
        spec: WorkerSpec,
        *,
        stderr_limit_bytes: int,
    ) -> None:
        if spec.rank == 1:
            assert observed[-1] == (1, process.pid)
            raise primary
        real_worker_init(
            worker,
            process,
            spec,
            stderr_limit_bytes=stderr_limit_bytes,
        )

    def forbid_raw_signal(process: subprocess.Popen[bytes]) -> NoReturn:
        del process
        raise AssertionError("exact mode reached a raw Popen signal")

    monkeypatch.setattr(processes_module._WorkerProcess, "__init__", init_or_fail)
    monkeypatch.setattr(real_popen, "terminate", forbid_raw_signal)
    monkeypatch.setattr(real_popen, "kill", forbid_raw_signal)
    monkeypatch.setattr(subprocess, "Popen", recording_popen)
    code = """
import os
import signal
import time
signal.signal(signal.SIGTERM, signal.SIG_IGN)
os.write(2, b'ready\\n')
while True:
    time.sleep(1)
"""
    workers = WorkerProcessSet(
        terminate_grace_seconds=0.02,
        spawn_observer=observer,
        signal_sender=sender,
    )
    first = workers.launch(0, _python(code))
    _wait_for_stderr(workers, 0, b"ready")
    with pytest.raises(WorkerSpawnError) as captured:
        workers.launch(1, _python("import time; time.sleep(10)"))

    assert captured.value.__cause__ is primary
    assert workers.closed
    assert len(spawned) == 2
    second_pid = spawned[1].pid
    assert observed == [(0, first.pid), (1, second_pid)]
    assert (1, second_pid, signal.SIGTERM) in sent
    assert (0, first.pid, signal.SIGTERM) in sent
    assert (0, first.pid, signal.SIGKILL) in sent
    assert workers.status(0).returncode == -signal.SIGKILL
    _assert_reaped(first.pid)
    _assert_reaped(second_pid)


def test_context_exit_preserves_body_cancellation_when_close_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    primary = KeyboardInterrupt("injected body cancellation")
    cleanup = RuntimeError("injected context cleanup failure")
    close_calls = 0

    def fail_close(workers: WorkerProcessSet) -> NoReturn:
        nonlocal close_calls
        del workers
        close_calls += 1
        raise cleanup

    monkeypatch.setattr(WorkerProcessSet, "close", fail_close)
    workers = WorkerProcessSet()
    with pytest.raises(KeyboardInterrupt) as captured:
        with workers:
            raise primary

    assert captured.value is primary
    assert close_calls == 1
    assert "RuntimeError" in " ".join(getattr(primary, "__notes__", ()))


def test_wait_validates_rank_and_timeout_without_changing_process_set() -> None:
    workers = WorkerProcessSet()
    for rank in (True, -1):
        with pytest.raises(WorkerValidationError, match="rank"):
            workers.status(rank)
    for timeout in (True, 0.0, -1.0, float("nan")):
        with pytest.raises(WorkerValidationError, match="timeout_seconds"):
            workers.wait(0, timeout_seconds=cast(float, timeout))
    assert not workers.closed
    assert workers.close() == ()


def test_context_manager_reaps_normally_exited_child_and_closes_set() -> None:
    workers = WorkerProcessSet()
    with workers:
        launched = workers.launch(0, _python("pass"))
        status = workers.wait(0, timeout_seconds=2.0)
        assert status.returncode == 0

    assert workers.closed
    assert workers.statuses[0].returncode == 0
    _assert_reaped(launched.pid)


def test_stderr_drain_setup_cleans_partial_control_pipe_even_when_close_faults(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    initial_fds = _open_fd_count()
    data_read_fd, data_write_fd = os.pipe()
    data_pipe = cast(IO[bytes], os.fdopen(data_read_fd, "rb", buffering=0))

    def fail_pipe() -> NoReturn:
        raise OSError("injected control-pipe creation failure")

    monkeypatch.setattr(os, "pipe", fail_pipe)
    with pytest.raises(OSError, match="control-pipe creation"):
        processes_module._BoundedStderrDrain(data_pipe, limit=32, thread_name="unused")
    assert data_pipe.closed
    os.close(data_write_fd)
    assert _open_fd_count() == initial_fds

    monkeypatch.undo()
    data_read_fd, data_write_fd = os.pipe()
    data_pipe = cast(IO[bytes], os.fdopen(data_read_fd, "rb", buffering=0))
    real_pipe = os.pipe
    real_set_blocking = os.set_blocking
    real_close = os.close
    control_fds: list[int] = []

    def tracked_pipe() -> tuple[int, int]:
        descriptors = real_pipe()
        control_fds.extend(descriptors)
        return descriptors

    def fail_second_control_setup(descriptor: int, blocking: bool) -> None:
        if len(control_fds) == 2 and descriptor == control_fds[1]:
            raise RuntimeError("injected control setup failure")
        real_set_blocking(descriptor, blocking)

    def close_then_report_error(descriptor: int) -> None:
        real_close(descriptor)
        if control_fds and descriptor == control_fds[0]:
            raise OSError("injected cleanup close failure")

    monkeypatch.setattr(os, "pipe", tracked_pipe)
    monkeypatch.setattr(os, "set_blocking", fail_second_control_setup)
    monkeypatch.setattr(os, "close", close_then_report_error)
    with pytest.raises(RuntimeError, match="control setup failure"):
        processes_module._BoundedStderrDrain(data_pipe, limit=32, thread_name="unused")
    assert data_pipe.closed
    os.close(data_write_fd)
    assert _open_fd_count() == initial_fds


def test_stderr_drain_eof_error_and_preexisting_close_error_branches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Pipe:
        def __init__(self, *, close_failure: bool = False) -> None:
            self.close_failure = close_failure
            self.close_calls = 0

        def close(self) -> None:
            self.close_calls += 1
            if self.close_failure:
                raise OSError("injected data-pipe close failure")

    drain = object.__new__(processes_module._BoundedStderrDrain)
    pipe = Pipe()
    cast(Any, drain)._data_fd = 101
    cast(Any, drain)._stop_read_fd = 102
    cast(Any, drain)._pipe = pipe
    cast(Any, drain)._lock = threading.Lock()
    cast(Any, drain)._error = None
    cast(Any, drain)._complete = False
    cast(Any, drain)._cut_short = False
    monkeypatch.setattr(select, "select", lambda *args: ([102], [], []))
    monkeypatch.setattr(os, "read", lambda descriptor, size: b"\0")
    monkeypatch.setattr(os, "close", lambda descriptor: None)
    monkeypatch.setattr(
        processes_module._BoundedStderrDrain,
        "_drain_available",
        lambda self: True,
    )

    drain._run()

    assert drain.complete
    assert not cast(Any, drain)._cut_short
    assert pipe.close_calls == 1

    failing_drain = object.__new__(processes_module._BoundedStderrDrain)
    failing_pipe = Pipe(close_failure=True)
    cast(Any, failing_drain)._data_fd = 201
    cast(Any, failing_drain)._stop_read_fd = 202
    cast(Any, failing_drain)._pipe = failing_pipe
    cast(Any, failing_drain)._lock = threading.Lock()
    cast(Any, failing_drain)._error = None
    cast(Any, failing_drain)._complete = False
    cast(Any, failing_drain)._cut_short = False

    def fail_select(*args: object) -> NoReturn:
        del args
        raise OSError("injected select failure")

    monkeypatch.setattr(select, "select", fail_select)
    failing_drain._run()
    assert cast(Any, failing_drain)._error == "OSError"
    assert failing_drain.complete

    class StoppedThread:
        @staticmethod
        def is_alive() -> bool:
            return False

    closing_drain = object.__new__(processes_module._BoundedStderrDrain)
    cast(Any, closing_drain)._thread = StoppedThread()
    cast(Any, closing_drain)._lock = threading.Lock()
    cast(Any, closing_drain)._stop_write_fd = 303
    cast(Any, closing_drain)._error = "ValueError"

    def fail_control_close(descriptor: int) -> NoReturn:
        assert descriptor == 303
        raise OSError("injected control close failure")

    monkeypatch.setattr(os, "close", fail_control_close)
    assert closing_drain.close()
    assert cast(Any, closing_drain)._error == "ValueError"
    assert cast(Any, closing_drain)._stop_write_fd == -1


def test_worker_and_pending_signal_cleanup_branches_are_exact() -> None:
    spec = WorkerSpec(4, (sys.executable,))

    class Process:
        def __init__(self, *, returncode: int | None = None, stderr: object = None) -> None:
            self.pid = 24_004
            self.returncode = returncode
            self.stderr = stderr
            self.poll_calls = 0
            self.terminate_calls = 0
            self.kill_calls = 0
            self.lookup_on_terminate = False
            self.lookup_on_kill = False

        def poll(self) -> int | None:
            self.poll_calls += 1
            return self.returncode

        def wait(self, timeout: float | None = None) -> int:
            del timeout
            self.returncode = 0
            return 0

        def terminate(self) -> None:
            self.terminate_calls += 1
            if self.lookup_on_terminate:
                self.returncode = 0
                raise ProcessLookupError
            self.returncode = -signal.SIGTERM

        def kill(self) -> None:
            self.kill_calls += 1
            if self.lookup_on_kill:
                self.returncode = 0
                raise ProcessLookupError
            self.returncode = -signal.SIGKILL

    empty_pending = processes_module._PendingDirectChild(spec, exact_mode=False)
    with pytest.raises(processes_module.WorkerProcessError, match="no spawned process"):
        _ = empty_pending.pid

    finished = Process(returncode=0, stderr=None)
    pending = processes_module._PendingDirectChild(spec, exact_mode=False)
    pending.attach_process(cast(Any, finished))
    pending.prepare_cleanup()
    object.__setattr__(pending, "_stderr_resource_error", "prior drain failure")
    status = pending.status()
    assert status.stderr_drain_error == "prior drain failure"
    assert pending.cleanup_complete and pending.process_reaped

    timed_out = Process(returncode=None, stderr=object())
    pending_timeout = processes_module._PendingDirectChild(spec, exact_mode=False)
    pending_timeout.attach_process(cast(Any, timed_out))
    with pytest.raises(WorkerTimeoutError, match="stderr cleanup timed out"):
        pending_timeout.wait_until(time.monotonic() + 1.0)

    exact = processes_module._PendingDirectChild(spec, exact_mode=True)
    exact.attach_process(cast(Any, Process()))
    with pytest.raises(processes_module.WorkerProcessError, match="raw terminate"):
        exact.terminate_if_running()
    with pytest.raises(processes_module.WorkerProcessError, match="raw kill"):
        exact.kill_if_running()

    stopped = Process(returncode=0)
    stopped_pending = processes_module._PendingDirectChild(spec, exact_mode=False)
    stopped_pending.attach_process(cast(Any, stopped))
    stopped_pending.terminate_if_running()
    stopped_pending.kill_if_running()
    assert stopped.terminate_calls == stopped.kill_calls == 0

    terminate_race = Process()
    terminate_race.lookup_on_terminate = True
    terminate_pending = processes_module._PendingDirectChild(spec, exact_mode=False)
    terminate_pending.attach_process(cast(Any, terminate_race))
    terminate_pending.terminate_if_running()
    assert terminate_race.poll_calls == 2

    kill_race = Process()
    kill_race.lookup_on_kill = True
    kill_pending = processes_module._PendingDirectChild(spec, exact_mode=False)
    kill_pending.attach_process(cast(Any, kill_race))
    kill_pending.kill_if_running()
    assert kill_race.poll_calls == 2

    killed = Process()
    killed_pending = processes_module._PendingDirectChild(spec, exact_mode=False)
    killed_pending.attach_process(cast(Any, killed))
    killed_pending.kill_if_running()
    assert killed.kill_calls == 1

    observed = Process()
    observed_pending = processes_module._PendingDirectChild(spec, exact_mode=True)
    observed_pending.attach_process(cast(Any, observed))
    observed_pending.mark_authority_acquired()

    def vanished_sender(rank: int, pid: int, selected_signal: signal.Signals) -> NoReturn:
        assert (rank, pid, selected_signal) == (spec.rank, observed.pid, signal.SIGKILL)
        observed.returncode = 0
        raise ProcessLookupError

    observed_pending.send_if_running(signal.SIGKILL, vanished_sender)
    assert observed.poll_calls == 2

    worker = object.__new__(processes_module._WorkerProcess)
    cast(Any, worker).spec = spec
    cast(Any, worker)._process = Process(returncode=0)
    worker.send_if_running(signal.SIGTERM, lambda *args: pytest.fail("sent to exited worker"))
    running_process = Process()
    cast(Any, worker)._process = running_process

    def vanished_worker_sender(
        rank: int,
        pid: int,
        selected_signal: signal.Signals,
    ) -> NoReturn:
        assert (rank, pid, selected_signal) == (spec.rank, running_process.pid, signal.SIGTERM)
        running_process.returncode = 0
        raise ProcessLookupError

    worker.send_if_running(signal.SIGTERM, vanished_worker_sender)
    assert running_process.poll_calls == 2


def test_pending_delegates_wait_and_records_stderr_close_failure() -> None:
    spec = WorkerSpec(5, (sys.executable,))

    class WrappedWorker:
        def __init__(self) -> None:
            self.wait_calls = 0

        def wait_until(self, deadline: float) -> None:
            assert deadline > 0.0
            self.wait_calls += 1

    pending = processes_module._PendingDirectChild(spec, exact_mode=False)
    wrapped = WrappedWorker()
    pending.attach_worker(cast(Any, wrapped))
    pending.wait_until(1.0)
    assert wrapped.wait_calls == 1

    class FailingStderr:
        closed = False

        @staticmethod
        def close() -> NoReturn:
            raise OSError("injected stderr close failure")

    class Process:
        pid = 25_005
        returncode = None
        stderr = FailingStderr()

        @staticmethod
        def poll() -> None:
            return None

    unwrapped = processes_module._PendingDirectChild(spec, exact_mode=False)
    unwrapped.attach_process(cast(Any, Process()))
    with pytest.raises(OSError, match="stderr close failure"):
        unwrapped.prepare_cleanup()
    assert cast(Any, unwrapped)._stderr_resource_error == "OSError"
    assert not cast(Any, unwrapped)._stderr_resource_closed


def test_rollback_helpers_preserve_primary_across_every_cleanup_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spec = WorkerSpec(6, (sys.executable,))
    primary = RuntimeError("initialization primary")

    class ImmediateThread:
        def __init__(
            self,
            *,
            target: Any,
            args: tuple[object, ...],
            name: str,
            daemon: bool,
        ) -> None:
            assert name.startswith("shardlift-deferred-reaper")
            assert daemon
            self.target = target
            self.args = args

        def start(self) -> None:
            self.target(*self.args)

    class ReapAfterFailureProcess:
        pid = 26_006
        stderr = None

        def __init__(self) -> None:
            self.kill_calls = 0
            self.wait_calls: list[float | None] = []

        @staticmethod
        def poll() -> NoReturn:
            raise OSError("injected poll failure")

        def kill(self) -> None:
            self.kill_calls += 1

        def wait(self, timeout: float | None = None) -> int:
            self.wait_calls.append(timeout)
            if timeout is not None:
                raise RuntimeError("injected bounded reap failure")
            return 0

    monkeypatch.setattr(threading, "Thread", ImmediateThread)
    process = ReapAfterFailureProcess()
    processes_module._rollback_partial_spawn(
        cast(Any, process),
        spec,
        primary,
        exact_mode=False,
        authority_acquired=False,
        signal_sender=None,
    )
    assert process.kill_calls == 1
    assert process.wait_calls == [processes_module._SPAWN_ROLLBACK_SECONDS, None]
    notes = " ".join(getattr(primary, "__notes__", ()))
    assert "polling partial worker" in notes
    assert "reaping partial worker" in notes

    class FailingStderr:
        @staticmethod
        def close() -> NoReturn:
            raise OSError("injected partial stderr close failure")

    class VanishedProcess:
        pid = 26_106
        stderr = FailingStderr()

        def __init__(self) -> None:
            self.poll_calls = 0

        def poll(self) -> None:
            self.poll_calls += 1
            if self.poll_calls == 1:
                return None
            raise RuntimeError("injected vanished poll failure")

        @staticmethod
        def kill() -> NoReturn:
            raise ProcessLookupError

        @staticmethod
        def wait(timeout: float | None = None) -> int:
            del timeout
            return 0

    vanished_primary = ValueError("vanished primary")
    vanished = VanishedProcess()
    processes_module._rollback_partial_spawn(
        cast(Any, vanished),
        spec,
        vanished_primary,
        exact_mode=False,
        authority_acquired=False,
        signal_sender=None,
    )
    vanished_notes = " ".join(getattr(vanished_primary, "__notes__", ()))
    assert "closing partial worker stderr" in vanished_notes
    assert "polling vanished partial worker" in vanished_notes

    class NoteRejectingError(Exception):
        def add_note(self, note: str) -> None:
            del note
            raise RuntimeError("injected add-note failure")

    processes_module._add_cleanup_note(
        NoteRejectingError(),
        "ignored operation",
        RuntimeError(),
    )

    class ReapFailure:
        @staticmethod
        def wait() -> NoReturn:
            raise KeyboardInterrupt("injected natural reap failure")

    processes_module._deferred_natural_reap(cast(Any, ReapFailure()))

    class StartFailingThread(ImmediateThread):
        def start(self) -> NoReturn:
            raise RuntimeError("injected reaper start failure")

    start_primary = RuntimeError("start primary")
    monkeypatch.setattr(threading, "Thread", StartFailingThread)
    processes_module._start_deferred_reaper(
        cast(Any, process),
        spec,
        start_primary,
    )
    assert "starting deferred natural reaper" in " ".join(getattr(start_primary, "__notes__", ()))


def test_spawn_direct_paths_validate_callbacks_and_recover_broken_pending_owner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spec = WorkerSpec(7, _python("pass"))
    with pytest.raises(WorkerValidationError, match="supplied together"):
        processes_module._spawn(
            spec,
            pass_fds=(),
            stderr_limit_bytes=32,
            spawn_observer=lambda rank, pid: None,
        )

    worker = processes_module._spawn(
        spec,
        pass_fds=(),
        stderr_limit_bytes=32,
    )
    worker.wait_until(time.monotonic() + 2.0)
    assert worker.status().returncode == 0

    primary = KeyboardInterrupt("injected pending attach interruption")

    class BrokenPending:
        __slots__ = ()

        @staticmethod
        def attach_process(process: object) -> NoReturn:
            del process
            raise primary

    class Process:
        pid = 27_007
        stderr = None
        returncode = 0

        @staticmethod
        def poll() -> int:
            return 0

        @staticmethod
        def wait(timeout: float | None = None) -> int:
            del timeout
            return 0

    monkeypatch.setattr(subprocess, "Popen", lambda *args, **kwargs: Process())
    with pytest.raises(KeyboardInterrupt) as caught:
        processes_module._spawn(
            spec,
            pass_fds=(),
            stderr_limit_bytes=32,
            pending_owner=cast(Any, BrokenPending()),
        )
    assert caught.value is primary
    assert (
        sum(
            "recovering interrupted pending-worker ownership" in note
            for note in getattr(primary, "__notes__", ())
        )
        == 2
    )


def test_abort_retries_each_transient_operation_without_wall_clock_waits() -> None:
    class RetryWorker(_FakeTransactionalWorker):
        def __init__(self) -> None:
            super().__init__(8)
            self.kill_attempts = 0
            self.wait_attempts = 0
            self.drain_attempts = 0

        def terminate_if_running(self) -> None:
            self.terminate_calls += 1

        def kill_if_running(self) -> None:
            self.kill_attempts += 1
            if self.kill_attempts == 1:
                raise OSError("transient kill failure")
            self.returncode = -signal.SIGKILL

        def wait_process_until(self, deadline: float) -> None:
            assert deadline > 0.0
            self.wait_attempts += 1
            if self.wait_attempts == 1:
                raise OSError("transient wait failure")

        def stop_drain_until(self, deadline: float) -> bool:
            assert deadline > 0.0
            self.drain_attempts += 1
            return self.drain_attempts == 2

    worker = RetryWorker()
    workers = WorkerProcessSet(terminate_grace_seconds=0.0)
    cast(Any, workers)._workers = {worker.spec.rank: worker}

    with pytest.raises(OSError, match="transient kill failure"):
        workers.abort()

    assert worker.kill_attempts == 2
    assert worker.wait_attempts == 2
    assert worker.drain_attempts == 2
    assert workers.closed


def test_abort_reports_cleanup_property_failure_incomplete_and_unreaped_workers() -> None:
    class CleanupPropertyFailure(_FakeTransactionalWorker):
        @property
        def cleanup_complete(self) -> bool:
            raise LookupError("cleanup property failed")

    property_worker = CleanupPropertyFailure(9)
    property_set = WorkerProcessSet(terminate_grace_seconds=0.0)
    cast(Any, property_set)._workers = {9: property_worker}
    with pytest.raises(LookupError, match="cleanup property failed"):
        property_set.abort()
    assert not cast(Any, property_set)._closed

    class IncompleteWorker(_FakeTransactionalWorker):
        @property
        def cleanup_complete(self) -> bool:
            return False

    incomplete_worker = IncompleteWorker(10)
    incomplete_set = WorkerProcessSet(terminate_grace_seconds=0.0)
    cast(Any, incomplete_set)._workers = {10: incomplete_worker}
    with pytest.raises(processes_module.WorkerProcessError, match="did not reap every"):
        incomplete_set.abort()

    class UnreapedWorker(_FakeTransactionalWorker):
        def terminate_if_running(self) -> None:
            self.terminate_calls += 1

        def kill_if_running(self) -> None:
            self.kill_calls += 1

        def wait_process_until(self, deadline: float) -> NoReturn:
            assert deadline > 0.0
            raise WorkerTimeoutError("worker remains unreaped")

    unreaped_worker = UnreapedWorker(11)
    unreaped_set = WorkerProcessSet(terminate_grace_seconds=0.0)
    cast(Any, unreaped_set)._workers = {11: unreaped_worker}
    with pytest.raises(WorkerTimeoutError, match="remains unreaped"):
        unreaped_set.abort()
    assert unreaped_worker.kill_calls == 1
    assert not unreaped_set.all_reaped


def test_abort_preserves_pending_stderr_cleanup_failure() -> None:
    primary = OSError("pending stderr cleanup failed")

    class Stderr:
        closed = False

        @staticmethod
        def close() -> NoReturn:
            raise primary

    class Process:
        pid = 28_012
        stderr = Stderr()
        returncode: int | None = None

        @classmethod
        def poll(cls) -> int | None:
            return cls.returncode

        @classmethod
        def terminate(cls) -> None:
            cls.returncode = -signal.SIGTERM

        @classmethod
        def kill(cls) -> None:
            cls.returncode = -signal.SIGKILL

        @classmethod
        def wait(cls, timeout: float | None = None) -> int:
            del timeout
            if cls.returncode is None:
                cls.returncode = 0
            return cls.returncode

    pending = processes_module._PendingDirectChild(
        WorkerSpec(12, (sys.executable,)),
        exact_mode=False,
    )
    pending.attach_process(cast(Any, Process()))
    workers = WorkerProcessSet(terminate_grace_seconds=0.0)
    cast(Any, workers)._pending = pending

    with pytest.raises(OSError) as caught:
        workers.abort()
    assert caught.value is primary
    assert pending.process_reaped


def test_context_exit_reraises_cleanup_failure_without_body_exception(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cleanup = RuntimeError("injected standalone context cleanup failure")

    def fail_close(workers: WorkerProcessSet) -> NoReturn:
        del workers
        raise cleanup

    monkeypatch.setattr(WorkerProcessSet, "close", fail_close)
    with pytest.raises(RuntimeError) as caught:
        with WorkerProcessSet():
            pass
    assert caught.value is cleanup
