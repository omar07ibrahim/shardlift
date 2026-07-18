"""Safe, bounded lifecycle primitives for local ShardLift worker children.

This module owns only direct ``subprocess.Popen`` children.  It never invokes a
shell, creates a process group, signals a group, assumes a worker command, or
discovers unrelated processes.  Cleanup targets only the exact ``Popen``
objects recorded immediately after spawn and reaps every owned child.
"""

from __future__ import annotations

import math
import os
import select
import signal
import subprocess
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass
from types import TracebackType
from typing import IO, Final, Protocol

DEFAULT_STDERR_LIMIT_BYTES: Final = 64 * 1024
DEFAULT_TERMINATE_GRACE_SECONDS: Final = 1.0
MAX_STDERR_LIMIT_BYTES: Final = 16 * 1024 * 1024
MAX_TERMINATE_GRACE_SECONDS: Final = 60.0
MAX_ARG_COUNT: Final = 1024
MAX_ARG_BYTES: Final = 1 * 1024 * 1024
MAX_RANK: Final = (1 << 31) - 1
_MAX_FILE_DESCRIPTOR: Final = (1 << 31) - 1
_STDERR_READ_BYTES: Final = 8 * 1024
_KILL_REAP_SECONDS: Final = 1.0
_DRAIN_STOP_SECONDS: Final = 1.0
_SPAWN_ROLLBACK_SECONDS: Final = 1.0


class WorkerProcessError(RuntimeError):
    """Base class for worker lifecycle failures."""


class WorkerValidationError(WorkerProcessError, ValueError):
    """Raised when a rank, argv, timeout, or lifecycle operation is invalid."""


class WorkerSpawnError(WorkerProcessError):
    """Raised after a child spawn fails and prior children have been cleaned."""


class WorkerTimeoutError(WorkerProcessError, TimeoutError):
    """Raised when an explicit wait deadline expires without altering the child."""


class WorkerSpawnObserver(Protocol):
    """Pin exact process authority immediately after a worker is spawned."""

    def __call__(self, rank: int, pid: int, /) -> None: ...


class WorkerSignalSender(Protocol):
    """Signal one previously observed worker through caller-owned authority."""

    def __call__(
        self,
        rank: int,
        pid: int,
        selected_signal: signal.Signals,
        /,
    ) -> None: ...


def _rank(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise WorkerValidationError("rank must be an integer")
    if value < 0 or value > MAX_RANK:
        raise WorkerValidationError(f"rank must be in [0, {MAX_RANK}]")
    return value


def _argv(value: object) -> tuple[str, ...]:
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, Sequence):
        raise WorkerValidationError("argv must be a sequence of strings")
    if not value:
        raise WorkerValidationError("argv must not be empty")
    if len(value) > MAX_ARG_COUNT:
        raise WorkerValidationError(f"argv cannot contain more than {MAX_ARG_COUNT} arguments")

    result: list[str] = []
    encoded_bytes = 0
    for index, argument in enumerate(value):
        if type(argument) is not str:
            raise WorkerValidationError(f"argv[{index}] must be a string")
        if "\0" in argument:
            raise WorkerValidationError(f"argv[{index}] must not contain NUL")
        if index == 0 and not argument:
            raise WorkerValidationError("argv[0] must name an executable")
        try:
            encoded_bytes += len(os.fsencode(argument)) + 1
        except UnicodeEncodeError as error:
            raise WorkerValidationError(f"argv[{index}] is not filesystem-encodable") from error
        if encoded_bytes > MAX_ARG_BYTES:
            raise WorkerValidationError(f"argv encoded size cannot exceed {MAX_ARG_BYTES} bytes")
        result.append(argument)
    return tuple(result)


def _pass_fds(value: object) -> tuple[int, ...]:
    """Snapshot and validate the exact descriptors a child may inherit."""

    if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, Sequence):
        raise WorkerValidationError("pass_fds must be a sequence of integers")

    result: list[int] = []
    seen: set[int] = set()
    for index, descriptor in enumerate(value):
        if type(descriptor) is not int:
            raise WorkerValidationError(f"pass_fds[{index}] must be an integer")
        if descriptor < 3 or descriptor > _MAX_FILE_DESCRIPTOR:
            raise WorkerValidationError(f"pass_fds[{index}] must be in [3, {_MAX_FILE_DESCRIPTOR}]")
        if descriptor in seen:
            raise WorkerValidationError("pass_fds must not contain duplicate descriptors")
        try:
            os.fstat(descriptor)
        except OSError as error:
            raise WorkerValidationError(f"pass_fds[{index}] must be open") from error
        seen.add(descriptor)
        result.append(descriptor)
    return tuple(result)


def _stderr_limit(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise WorkerValidationError("stderr_limit_bytes must be an integer")
    if value <= 0 or value > MAX_STDERR_LIMIT_BYTES:
        raise WorkerValidationError(f"stderr_limit_bytes must be in [1, {MAX_STDERR_LIMIT_BYTES}]")
    return value


def _seconds(value: object, *, name: str, allow_zero: bool) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise WorkerValidationError(f"{name} must be a finite number")
    converted = float(value)
    valid_minimum = converted >= 0.0 if allow_zero else converted > 0.0
    if not math.isfinite(converted) or not valid_minimum:
        qualifier = "non-negative" if allow_zero else "positive"
        raise WorkerValidationError(f"{name} must be finite and {qualifier}")
    if converted > MAX_TERMINATE_GRACE_SECONDS:
        raise WorkerValidationError(f"{name} cannot exceed {MAX_TERMINATE_GRACE_SECONDS} seconds")
    return converted


@dataclass(frozen=True, slots=True, init=False)
class WorkerSpec:
    """An immutable, validated rank and direct-exec argument vector."""

    rank: int
    argv: tuple[str, ...]

    def __init__(self, rank: int, argv: Sequence[str]) -> None:
        object.__setattr__(self, "rank", _rank(rank))
        object.__setattr__(self, "argv", _argv(argv))


@dataclass(frozen=True, slots=True)
class WorkerStatus:
    """A read-only point-in-time child and bounded-stderr evidence record."""

    rank: int
    argv: tuple[str, ...]
    pid: int
    running: bool
    returncode: int | None
    stderr: bytes
    stderr_bytes_seen: int
    stderr_truncated: bool
    stderr_complete: bool
    stderr_drain_error: str | None


class _BoundedStderrDrain:
    """Nonblocking stderr pump with an explicit wakeable stop lifecycle."""

    __slots__ = (
        "_buffer",
        "_bytes_seen",
        "_complete",
        "_cut_short",
        "_data_fd",
        "_error",
        "_limit",
        "_lock",
        "_pipe",
        "_stop_read_fd",
        "_stop_requested",
        "_stop_write_fd",
        "_thread",
    )

    def __init__(self, pipe: IO[bytes], *, limit: int, thread_name: str) -> None:
        self._pipe = pipe
        stop_read_fd = -1
        stop_write_fd = -1
        try:
            self._data_fd = pipe.fileno()
            os.set_blocking(self._data_fd, False)
            stop_read_fd, stop_write_fd = os.pipe()
            os.set_blocking(stop_read_fd, False)
            os.set_blocking(stop_write_fd, False)
            os.set_inheritable(stop_read_fd, False)
            os.set_inheritable(stop_write_fd, False)
        except BaseException:
            for descriptor in (stop_read_fd, stop_write_fd):
                if descriptor >= 0:
                    try:
                        os.close(descriptor)
                    except OSError:
                        pass
            pipe.close()
            raise
        self._stop_read_fd = stop_read_fd
        self._stop_write_fd = stop_write_fd
        self._limit = limit
        self._buffer = bytearray()
        self._bytes_seen = 0
        self._cut_short = False
        self._complete = False
        self._error: str | None = None
        self._stop_requested = False
        self._lock = threading.Lock()
        self._thread = threading.Thread(
            target=self._run,
            name=thread_name,
            daemon=True,
        )
        try:
            self._thread.start()
        except BaseException:
            os.close(self._stop_read_fd)
            os.close(self._stop_write_fd)
            self._stop_read_fd = -1
            self._stop_write_fd = -1
            pipe.close()
            raise

    def _record(self, chunk: bytes) -> None:
        with self._lock:
            self._bytes_seen += len(chunk)
            remaining = self._limit - len(self._buffer)
            if remaining > 0:
                self._buffer.extend(chunk[:remaining])

    def _drain_available(self) -> bool:
        """Drain through EAGAIN and return whether an actual stream EOF was read."""

        while True:
            try:
                chunk = os.read(self._data_fd, _STDERR_READ_BYTES)
            except InterruptedError:
                continue
            except BlockingIOError:
                return False
            if not chunk:
                return True
            self._record(chunk)

    def _run(self) -> None:
        try:
            while True:
                try:
                    readable, _, _ = select.select(
                        (self._data_fd, self._stop_read_fd),
                        (),
                        (),
                    )
                except InterruptedError:
                    continue
                if self._data_fd in readable and self._drain_available():
                    break
                if self._stop_read_fd in readable:
                    try:
                        os.read(self._stop_read_fd, 1)
                    except (BlockingIOError, InterruptedError):
                        pass
                    if not self._drain_available():
                        with self._lock:
                            self._cut_short = True
                    break
        except (OSError, ValueError) as error:
            with self._lock:
                self._error = type(error).__name__
        finally:
            try:
                try:
                    self._pipe.close()
                except OSError as error:
                    with self._lock:
                        if self._error is None:
                            self._error = type(error).__name__
                try:
                    os.close(self._stop_read_fd)
                except OSError:
                    pass
                self._stop_read_fd = -1
            finally:
                with self._lock:
                    self._complete = True

    def join(self, timeout: float | None = None) -> bool:
        self._thread.join(timeout)
        return not self._thread.is_alive()

    def stop(self) -> None:
        """Wake the pump without closing a descriptor used by its thread."""

        with self._lock:
            if self._stop_requested or self._stop_write_fd < 0:
                return
            while True:
                try:
                    os.write(self._stop_write_fd, b"\0")
                except BrokenPipeError:
                    self._stop_requested = True
                    return
                except BlockingIOError:
                    self._stop_requested = True
                    return
                except InterruptedError:
                    continue
                except OSError as error:
                    self._error = type(error).__name__
                    return
                else:
                    self._stop_requested = True
                    return

    def close(self) -> bool:
        """Close caller-owned control state, but only after the pump has stopped."""

        if self._thread.is_alive():
            return False
        with self._lock:
            if self._stop_write_fd >= 0:
                try:
                    os.close(self._stop_write_fd)
                except OSError as error:
                    if self._error is None:
                        self._error = type(error).__name__
                self._stop_write_fd = -1
        return True

    def stop_until(self, deadline: float) -> bool:
        """Stop, bounded-join, and close the pump by ``deadline``."""

        self.stop()
        remaining = max(0.0, deadline - time.monotonic())
        return self.join(remaining) and self.close()

    @property
    def complete(self) -> bool:
        with self._lock:
            return self._complete

    @property
    def lifecycle_complete(self) -> bool:
        with self._lock:
            return self._complete and self._stop_write_fd < 0

    def snapshot(self) -> tuple[bytes, int, bool, bool, str | None]:
        with self._lock:
            retained = bytes(self._buffer)
            seen = self._bytes_seen
            truncated = seen > len(retained) or self._cut_short or self._error is not None
            return retained, seen, truncated, self._complete, self._error


class _WorkerProcess:
    """One exact direct child and its independently draining stderr pipe."""

    __slots__ = ("_drain", "_process", "spec")

    def __init__(
        self,
        process: subprocess.Popen[bytes],
        spec: WorkerSpec,
        *,
        stderr_limit_bytes: int,
    ) -> None:
        stderr = process.stderr
        if stderr is None:
            raise WorkerProcessError("worker stderr pipe was not created")
        self._process = process
        self.spec = spec
        self._drain = _BoundedStderrDrain(
            stderr,
            limit=stderr_limit_bytes,
            thread_name=f"shardlift-stderr-rank-{spec.rank}-pid-{process.pid}",
        )

    @property
    def pid(self) -> int:
        return self._process.pid

    def status(self) -> WorkerStatus:
        returncode = self._process.poll()
        stderr, seen, truncated, complete, drain_error = self._drain.snapshot()
        return WorkerStatus(
            rank=self.spec.rank,
            argv=self.spec.argv,
            pid=self.pid,
            running=returncode is None,
            returncode=returncode,
            stderr=stderr,
            stderr_bytes_seen=seen,
            stderr_truncated=truncated,
            stderr_complete=complete,
            stderr_drain_error=drain_error,
        )

    def wait_until(self, deadline: float) -> None:
        self.wait_process_until(deadline)
        if not self.stop_drain_until(deadline):
            raise WorkerTimeoutError(f"worker rank {self.spec.rank} stderr drain timed out")

    def wait_process_until(self, deadline: float) -> None:
        """Wait only for the direct child under a shared monotonic deadline."""

        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise WorkerTimeoutError(f"worker rank {self.spec.rank} wait timed out")
        try:
            self._process.wait(timeout=remaining)
        except subprocess.TimeoutExpired as error:
            raise WorkerTimeoutError(f"worker rank {self.spec.rank} wait timed out") from error

    def stop_drain_until(self, deadline: float) -> bool:
        """Stop and join stderr without closing its fd from the caller thread."""

        return self._drain.stop_until(deadline)

    def terminate_if_running(self) -> None:
        if self._process.poll() is None:
            try:
                self._process.terminate()
            except ProcessLookupError:
                self._process.poll()

    def kill_if_running(self) -> None:
        if self._process.poll() is None:
            try:
                self._process.kill()
            except ProcessLookupError:
                self._process.poll()

    def send_if_running(
        self,
        selected_signal: signal.Signals,
        sender: WorkerSignalSender,
    ) -> None:
        """Use caller-owned authority to signal this exact observed child."""

        if self._process.poll() is None:
            try:
                sender(self.spec.rank, self.pid, selected_signal)
            except ProcessLookupError:
                self._process.poll()

    @property
    def cleanup_complete(self) -> bool:
        return self._process.returncode is not None and self._drain.lifecycle_complete

    @property
    def process_reaped(self) -> bool:
        return self._process.returncode is not None


class _PendingDirectChild:
    """Own a spawned child before its normal worker registration commits."""

    __slots__ = (
        "_authority_acquired",
        "_exact_mode",
        "_process",
        "_stderr_resource_closed",
        "_stderr_resource_error",
        "_worker",
        "spec",
    )

    def __init__(self, spec: WorkerSpec, *, exact_mode: bool) -> None:
        self.spec = spec
        self._exact_mode = exact_mode
        self._authority_acquired = False
        self._process: subprocess.Popen[bytes] | None = None
        self._worker: _WorkerProcess | None = None
        self._stderr_resource_closed = False
        self._stderr_resource_error: str | None = None

    def attach_process(self, process: subprocess.Popen[bytes]) -> None:
        """Take ownership; this is the first operation after ``Popen`` returns."""

        self._process = process

    def mark_authority_acquired(self) -> None:
        self._authority_acquired = True

    def attach_worker(self, worker: _WorkerProcess) -> None:
        self._worker = worker

    @property
    def attached(self) -> bool:
        return self._process is not None or self._worker is not None

    def wraps(self, worker: _WorkerProcess) -> bool:
        return self._worker is worker

    @property
    def authority_acquired(self) -> bool:
        return self._authority_acquired

    def _owned_process(self) -> subprocess.Popen[bytes]:
        process = self._process
        if process is None:
            raise WorkerProcessError("pending worker has no spawned process")
        return process

    @property
    def pid(self) -> int:
        worker = self._worker
        if worker is not None:
            return worker.pid
        return self._owned_process().pid

    def status(self) -> WorkerStatus:
        worker = self._worker
        if worker is not None:
            return worker.status()
        process = self._owned_process()
        returncode = process.poll()
        drain_error = self._stderr_resource_error
        if drain_error is None:
            drain_error = "stderr capture unavailable before worker registration"
        return WorkerStatus(
            rank=self.spec.rank,
            argv=self.spec.argv,
            pid=process.pid,
            running=returncode is None,
            returncode=returncode,
            stderr=b"",
            stderr_bytes_seen=0,
            stderr_truncated=True,
            stderr_complete=False,
            stderr_drain_error=drain_error,
        )

    def prepare_cleanup(self) -> None:
        """Close an unwrapped stderr pipe without claiming complete telemetry."""

        if self._worker is not None or self._stderr_resource_closed:
            return
        stderr = self._owned_process().stderr
        if stderr is None:
            self._stderr_resource_closed = True
            return
        try:
            stderr.close()
        except BaseException as error:
            self._stderr_resource_error = type(error).__name__
            self._stderr_resource_closed = bool(getattr(stderr, "closed", False))
            raise
        self._stderr_resource_closed = True

    def wait_until(self, deadline: float) -> None:
        worker = self._worker
        if worker is not None:
            worker.wait_until(deadline)
            return
        self.wait_process_until(deadline)
        if not self.stop_drain_until(deadline):
            raise WorkerTimeoutError(f"worker rank {self.spec.rank} stderr cleanup timed out")

    def wait_process_until(self, deadline: float) -> None:
        worker = self._worker
        if worker is not None:
            worker.wait_process_until(deadline)
            return
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise WorkerTimeoutError(f"worker rank {self.spec.rank} wait timed out")
        try:
            self._owned_process().wait(timeout=remaining)
        except subprocess.TimeoutExpired as error:
            raise WorkerTimeoutError(f"worker rank {self.spec.rank} wait timed out") from error

    def stop_drain_until(self, deadline: float) -> bool:
        worker = self._worker
        if worker is not None:
            return worker.stop_drain_until(deadline)
        del deadline
        return self._stderr_resource_closed

    def terminate_if_running(self) -> None:
        worker = self._worker
        if worker is not None:
            worker.terminate_if_running()
            return
        if self._exact_mode:
            raise WorkerProcessError("exact pending worker cannot use raw terminate")
        process = self._owned_process()
        if process.poll() is None:
            try:
                process.terminate()
            except ProcessLookupError:
                process.poll()

    def kill_if_running(self) -> None:
        worker = self._worker
        if worker is not None:
            worker.kill_if_running()
            return
        if self._exact_mode:
            raise WorkerProcessError("exact pending worker cannot use raw kill")
        process = self._owned_process()
        if process.poll() is None:
            try:
                process.kill()
            except ProcessLookupError:
                process.poll()

    def send_if_running(
        self,
        selected_signal: signal.Signals,
        sender: WorkerSignalSender,
    ) -> None:
        worker = self._worker
        if worker is not None:
            worker.send_if_running(selected_signal, sender)
            return
        if not self._authority_acquired:
            return
        process = self._owned_process()
        if process.poll() is None:
            try:
                sender(self.spec.rank, process.pid, selected_signal)
            except ProcessLookupError:
                process.poll()

    @property
    def cleanup_complete(self) -> bool:
        worker = self._worker
        if worker is not None:
            return worker.cleanup_complete
        return self._owned_process().poll() is not None and self._stderr_resource_closed

    @property
    def process_reaped(self) -> bool:
        worker = self._worker
        if worker is not None:
            return worker.process_reaped
        return self._owned_process().poll() is not None


def _add_cleanup_note(primary: BaseException, operation: str, error: BaseException) -> None:
    """Retain bounded rollback detail without replacing ``primary``."""

    try:
        primary.add_note(f"{operation} reported {type(error).__name__} during worker rollback")
    except BaseException:
        pass


def _deferred_natural_reap(process: subprocess.Popen[bytes]) -> None:
    try:
        process.wait()
    except BaseException:
        pass


def _start_deferred_reaper(
    process: subprocess.Popen[bytes],
    spec: WorkerSpec,
    primary: BaseException,
) -> None:
    try:
        threading.Thread(
            target=_deferred_natural_reap,
            args=(process,),
            name=f"shardlift-deferred-reaper-rank-{spec.rank}-pid-{process.pid}",
            daemon=True,
        ).start()
    except BaseException as error:
        _add_cleanup_note(primary, "starting deferred natural reaper", error)


def _rollback_partial_spawn(
    process: subprocess.Popen[bytes],
    spec: WorkerSpec,
    primary: BaseException,
    *,
    exact_mode: bool,
    authority_acquired: bool,
    signal_sender: WorkerSignalSender | None,
) -> None:
    """Bound partial-spawn rollback while preserving the exact primary error."""

    stderr = process.stderr
    if stderr is not None:
        try:
            stderr.close()
        except BaseException as error:
            _add_cleanup_note(primary, "closing partial worker stderr", error)

    running = True
    try:
        running = process.poll() is None
    except BaseException as error:
        _add_cleanup_note(primary, "polling partial worker", error)
    if running and (not exact_mode or authority_acquired):
        try:
            if exact_mode:
                if signal_sender is None:  # pragma: no cover - constructor invariant
                    raise WorkerProcessError("exact worker rollback lacks its signal sender")
                signal_sender(spec.rank, process.pid, signal.SIGKILL)
            else:
                process.kill()
        except ProcessLookupError:
            try:
                process.poll()
            except BaseException as error:
                _add_cleanup_note(primary, "polling vanished partial worker", error)
        except BaseException as error:
            _add_cleanup_note(primary, "signaling partial worker", error)

    try:
        process.wait(timeout=_SPAWN_ROLLBACK_SECONDS)
    except subprocess.TimeoutExpired as error:
        _add_cleanup_note(primary, "bounded partial-worker reap", error)
        _start_deferred_reaper(process, spec, primary)
    except BaseException as error:
        _add_cleanup_note(primary, "reaping partial worker", error)
        _start_deferred_reaper(process, spec, primary)


def _spawn(
    spec: WorkerSpec,
    *,
    pass_fds: tuple[int, ...],
    stderr_limit_bytes: int,
    spawn_observer: WorkerSpawnObserver | None = None,
    signal_sender: WorkerSignalSender | None = None,
    pending_owner: _PendingDirectChild | None = None,
) -> _WorkerProcess:
    if (spawn_observer is None) != (signal_sender is None):
        raise WorkerValidationError("spawn_observer and signal_sender must be supplied together")
    exact_mode = spawn_observer is not None
    authority_acquired = False
    process: subprocess.Popen[bytes] | None = None
    worker: _WorkerProcess | None = None
    try:
        # An asynchronous exception can only evade recovery in the interpreter's
        # irreducible CALL-to-local-store gap, before the return value is visible
        # to Python.  Every handoff after a successful store is recovered below.
        process = subprocess.Popen(
            spec.argv,
            shell=False,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            close_fds=True,
            pass_fds=pass_fds,
            bufsize=0,
        )
        if pending_owner is not None:
            pending_owner.attach_process(process)
        if spawn_observer is not None:
            # The callback-return-to-flag-store bytecode boundary is the same
            # irreducible asynchronous-exception gap documented above.
            spawn_observer(spec.rank, process.pid)
            authority_acquired = True
            if pending_owner is not None:
                pending_owner.mark_authority_acquired()
        worker = _WorkerProcess(
            process,
            spec,
            stderr_limit_bytes=stderr_limit_bytes,
        )
        if pending_owner is not None:
            pending_owner.attach_worker(worker)
        return worker
    except BaseException as primary:
        recovered = False
        if pending_owner is not None and process is not None:
            for _ in range(2):
                try:
                    object.__setattr__(pending_owner, "_process", process)
                    if authority_acquired:
                        object.__setattr__(pending_owner, "_authority_acquired", True)
                    if worker is not None:
                        object.__setattr__(pending_owner, "_worker", worker)
                except BaseException as recovery_error:
                    _add_cleanup_note(
                        primary,
                        "recovering interrupted pending-worker ownership",
                        recovery_error,
                    )
                    continue
                recovered = True
                break
        if process is not None and not recovered:
            _rollback_partial_spawn(
                process,
                spec,
                primary,
                exact_mode=exact_mode,
                authority_acquired=authority_acquired,
                signal_sender=signal_sender,
            )
        raise


class WorkerProcessSet:
    """Own uniquely ranked children and clean them as one bounded unit.

    Supplying both exact-supervision callbacks makes the observer the launch
    authority boundary and routes every later TERM/KILL through ``signal_sender``.
    """

    __slots__ = (
        "_closed",
        "_lock",
        "_pending",
        "_shutdown_started",
        "_signal_sender",
        "_spawn_observer",
        "_stderr_limit_bytes",
        "_terminate_grace_seconds",
        "_workers",
    )

    def __init__(
        self,
        *,
        stderr_limit_bytes: int = DEFAULT_STDERR_LIMIT_BYTES,
        terminate_grace_seconds: float = DEFAULT_TERMINATE_GRACE_SECONDS,
        spawn_observer: WorkerSpawnObserver | None = None,
        signal_sender: WorkerSignalSender | None = None,
    ) -> None:
        if (spawn_observer is None) != (signal_sender is None):
            raise WorkerValidationError(
                "spawn_observer and signal_sender must be supplied together"
            )
        if spawn_observer is not None and not callable(spawn_observer):
            raise WorkerValidationError("spawn_observer must be callable")
        if signal_sender is not None and not callable(signal_sender):
            raise WorkerValidationError("signal_sender must be callable")
        self._stderr_limit_bytes = _stderr_limit(stderr_limit_bytes)
        self._terminate_grace_seconds = _seconds(
            terminate_grace_seconds,
            name="terminate_grace_seconds",
            allow_zero=True,
        )
        self._spawn_observer = spawn_observer
        self._signal_sender = signal_sender
        self._workers: dict[int, _WorkerProcess] = {}
        self._pending: _PendingDirectChild | None = None
        self._closed = False
        self._shutdown_started = False
        self._lock = threading.RLock()

    @property
    def closed(self) -> bool:
        with self._lock:
            return self._closed and self._all_reaped_locked()

    @property
    def all_reaped(self) -> bool:
        """Whether every direct child ever owned by this set is reaped."""

        with self._lock:
            return self._all_reaped_locked()

    @property
    def owned_identities(self) -> tuple[tuple[int, int], ...]:
        """Exact ``(rank, pid)`` identities for registered and pending children."""

        with self._lock:
            return tuple((owned.spec.rank, owned.pid) for owned in self._owned_locked())

    @property
    def observed_identities(self) -> tuple[tuple[int, int], ...]:
        """Owned identities whose exact-supervision observer returned successfully."""

        with self._lock:
            if self._spawn_observer is None:
                return ()
            identities = {(worker.spec.rank, worker.pid) for worker in self._workers.values()}
            pending = self._pending
            if pending is not None and pending.attached and pending.authority_acquired:
                identities.add((pending.spec.rank, pending.pid))
            return tuple(sorted(identities))

    @property
    def pids(self) -> tuple[int, ...]:
        with self._lock:
            return tuple(owned.pid for owned in self._owned_locked())

    @property
    def statuses(self) -> tuple[WorkerStatus, ...]:
        with self._lock:
            return tuple(owned.status() for owned in self._owned_locked())

    def _owned_locked(self) -> tuple[_WorkerProcess | _PendingDirectChild, ...]:
        workers = [self._workers[rank] for rank in sorted(self._workers)]
        pending = self._pending
        if (
            pending is not None
            and pending.attached
            and not any(pending.wraps(worker) for worker in workers)
        ):
            workers_and_pending: list[_WorkerProcess | _PendingDirectChild] = [
                *workers,
                pending,
            ]
            workers_and_pending.sort(key=lambda owned: (owned.spec.rank, owned.pid))
            return tuple(workers_and_pending)
        return tuple(workers)

    def _all_reaped_locked(self) -> bool:
        return all(owned.process_reaped for owned in self._owned_locked())

    def _owned_rank_locked(self, rank: int) -> _WorkerProcess | _PendingDirectChild:
        worker = self._workers.get(rank)
        if worker is not None:
            return worker
        pending = self._pending
        if pending is not None and pending.attached and pending.spec.rank == rank:
            return pending
        raise WorkerValidationError(f"rank {rank} was not launched")

    def status(self, rank: int) -> WorkerStatus:
        validated_rank = _rank(rank)
        with self._lock:
            try:
                worker = self._owned_rank_locked(validated_rank)
            except WorkerValidationError:
                raise
            return worker.status()

    def launch(
        self,
        rank: int,
        argv: Sequence[str],
        *,
        pass_fds: Sequence[int] = (),
    ) -> WorkerStatus:
        """Launch one rank with only ``pass_fds`` inherited; roll back on failure."""

        spec = WorkerSpec(rank, argv)
        validated_pass_fds = _pass_fds(pass_fds)
        with self._lock:
            if self._shutdown_started:
                raise WorkerValidationError("worker process set is closed")
            if spec.rank in self._workers or self._pending is not None:
                raise WorkerValidationError(f"rank {spec.rank} was already launched")
            pending = _PendingDirectChild(
                spec,
                exact_mode=self._spawn_observer is not None,
            )
            self._pending = pending
            try:
                if self._spawn_observer is None:
                    worker = _spawn(
                        spec,
                        pass_fds=validated_pass_fds,
                        stderr_limit_bytes=self._stderr_limit_bytes,
                        pending_owner=pending,
                    )
                else:
                    worker = _spawn(
                        spec,
                        pass_fds=validated_pass_fds,
                        stderr_limit_bytes=self._stderr_limit_bytes,
                        spawn_observer=self._spawn_observer,
                        signal_sender=self._signal_sender,
                        pending_owner=pending,
                    )
                object.__setattr__(pending, "_worker", worker)
                initial_status = worker.status()
                self._workers[spec.rank] = worker
                self._pending = None
                return initial_status
            except BaseException as error:
                self._shutdown_started = True
                if self._pending is pending and not pending.attached:
                    self._pending = None
                try:
                    self._abort_locked()
                except BaseException as cleanup_error:
                    _add_cleanup_note(error, "cleaning worker process set", cleanup_error)
                if isinstance(error, Exception):
                    raise WorkerSpawnError(f"failed to spawn worker rank {spec.rank}") from error
                raise

    def wait(self, rank: int, *, timeout_seconds: float) -> WorkerStatus:
        """Wait under a caller deadline without terminating a timed-out child."""

        validated_rank = _rank(rank)
        timeout = _seconds(timeout_seconds, name="timeout_seconds", allow_zero=False)
        with self._lock:
            try:
                worker = self._owned_rank_locked(validated_rank)
            except WorkerValidationError:
                raise
            worker.wait_until(time.monotonic() + timeout)
            return worker.status()

    def abort(self) -> tuple[WorkerStatus, ...]:
        """Terminate, escalate exact survivors, and reap every recorded child."""

        with self._lock:
            return self._abort_locked()

    def _send_signal(
        self,
        worker: _WorkerProcess | _PendingDirectChild,
        selected_signal: signal.Signals,
    ) -> None:
        sender = self._signal_sender
        if sender is not None:
            worker.send_if_running(selected_signal, sender)
        elif selected_signal is signal.SIGTERM:
            worker.terminate_if_running()
        elif selected_signal is signal.SIGKILL:
            worker.kill_if_running()
        else:  # pragma: no cover - private callers use only TERM and KILL
            raise WorkerProcessError("unsupported worker cleanup signal")

    def _abort_locked(self) -> tuple[WorkerStatus, ...]:
        if self._closed:
            return tuple(owned.status() for owned in self._owned_locked())
        self._shutdown_started = True
        workers = self._owned_locked()
        deadline = time.monotonic() + self._terminate_grace_seconds
        first_failure: tuple[BaseException, TracebackType | None] | None = None

        def remember(error: BaseException) -> None:
            nonlocal first_failure
            if first_failure is None:
                first_failure = (error, error.__traceback__)

        for worker in workers:
            if isinstance(worker, _PendingDirectChild):
                try:
                    worker.prepare_cleanup()
                except BaseException as error:
                    remember(error)

        for worker in workers:
            try:
                self._send_signal(worker, signal.SIGTERM)
            except BaseException as error:
                remember(error)
        if deadline > time.monotonic():
            for worker in workers:
                try:
                    worker.wait_process_until(deadline)
                except WorkerTimeoutError:
                    pass
                except BaseException as error:
                    remember(error)

        for worker in workers:
            for _ in range(2):
                try:
                    self._send_signal(worker, signal.SIGKILL)
                except BaseException as error:
                    remember(error)
                    continue
                break

        kill_deadline = time.monotonic() + _KILL_REAP_SECONDS
        for worker in workers:
            for _ in range(2):
                try:
                    worker.wait_process_until(kill_deadline)
                except WorkerTimeoutError as error:
                    remember(error)
                    break
                except BaseException as error:
                    remember(error)
                    continue
                break

        drain_deadline = time.monotonic() + _DRAIN_STOP_SECONDS
        for worker in workers:
            if worker.process_reaped:
                for _ in range(2):
                    try:
                        if not worker.stop_drain_until(drain_deadline):
                            raise WorkerTimeoutError(
                                f"worker rank {worker.spec.rank} stderr drain timed out"
                            )
                    except BaseException as error:
                        remember(error)
                        continue
                    break

        try:
            self._closed = all(worker.cleanup_complete for worker in workers)
        except BaseException as error:
            remember(error)
            self._closed = False
        if not self._closed and first_failure is None:
            remember(WorkerProcessError("worker cleanup did not reap every direct child"))
        statuses: tuple[WorkerStatus, ...] | None = None
        try:
            statuses = tuple(worker.status() for worker in workers)
        except BaseException as error:
            remember(error)
        if first_failure is not None:
            remembered_error, traceback = first_failure
            raise remembered_error.with_traceback(traceback)
        if statuses is None:
            raise WorkerProcessError("worker cleanup status collection failed")
        return statuses

    def close(self) -> tuple[WorkerStatus, ...]:
        """Idempotent alias for ``abort`` suitable for ownership cleanup."""

        return self.abort()

    def __enter__(self) -> WorkerProcessSet:
        with self._lock:
            if self._shutdown_started:
                raise WorkerValidationError("worker process set is closed")
            return self

    def __exit__(
        self,
        exception_type: type[BaseException] | None,
        exception: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        del exception_type, traceback
        try:
            self.close()
        except BaseException as cleanup_error:
            if exception is None:
                raise
            _add_cleanup_note(exception, "closing worker process set", cleanup_error)


__all__ = [
    "DEFAULT_STDERR_LIMIT_BYTES",
    "DEFAULT_TERMINATE_GRACE_SECONDS",
    "MAX_ARG_BYTES",
    "MAX_ARG_COUNT",
    "MAX_RANK",
    "MAX_STDERR_LIMIT_BYTES",
    "MAX_TERMINATE_GRACE_SECONDS",
    "WorkerProcessError",
    "WorkerProcessSet",
    "WorkerSignalSender",
    "WorkerSpawnError",
    "WorkerSpawnObserver",
    "WorkerSpec",
    "WorkerStatus",
    "WorkerTimeoutError",
    "WorkerValidationError",
]
