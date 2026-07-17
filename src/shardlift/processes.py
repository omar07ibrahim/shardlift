"""Safe, bounded lifecycle primitives for local ShardLift worker children.

This module owns only direct ``subprocess.Popen`` children.  It never invokes a
shell, creates a process group, signals a group, assumes a worker command, or
discovers unrelated processes.  Cleanup targets only the exact ``Popen``
objects recorded after successful launches and reaps every recorded child.
"""

from __future__ import annotations

import math
import os
import select
import subprocess
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass
from types import TracebackType
from typing import IO, Final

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


class WorkerProcessError(RuntimeError):
    """Base class for worker lifecycle failures."""


class WorkerValidationError(WorkerProcessError, ValueError):
    """Raised when a rank, argv, timeout, or lifecycle operation is invalid."""


class WorkerSpawnError(WorkerProcessError):
    """Raised after a child spawn fails and prior children have been cleaned."""


class WorkerTimeoutError(WorkerProcessError, TimeoutError):
    """Raised when an explicit wait deadline expires without altering the child."""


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

    @property
    def cleanup_complete(self) -> bool:
        return self._process.returncode is not None and self._drain.lifecycle_complete

    @property
    def process_reaped(self) -> bool:
        return self._process.returncode is not None


def _spawn(
    spec: WorkerSpec,
    *,
    pass_fds: tuple[int, ...],
    stderr_limit_bytes: int,
) -> _WorkerProcess:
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
    try:
        return _WorkerProcess(
            process,
            spec,
            stderr_limit_bytes=stderr_limit_bytes,
        )
    except BaseException:
        if process.poll() is None:
            process.kill()
        process.wait()
        if process.stderr is not None:
            process.stderr.close()
        raise


class WorkerProcessSet:
    """Own a set of uniquely ranked children and clean them as one bounded unit."""

    __slots__ = (
        "_closed",
        "_lock",
        "_shutdown_started",
        "_stderr_limit_bytes",
        "_terminate_grace_seconds",
        "_workers",
    )

    def __init__(
        self,
        *,
        stderr_limit_bytes: int = DEFAULT_STDERR_LIMIT_BYTES,
        terminate_grace_seconds: float = DEFAULT_TERMINATE_GRACE_SECONDS,
    ) -> None:
        self._stderr_limit_bytes = _stderr_limit(stderr_limit_bytes)
        self._terminate_grace_seconds = _seconds(
            terminate_grace_seconds,
            name="terminate_grace_seconds",
            allow_zero=True,
        )
        self._workers: dict[int, _WorkerProcess] = {}
        self._closed = False
        self._shutdown_started = False
        self._lock = threading.RLock()

    @property
    def closed(self) -> bool:
        with self._lock:
            return self._closed

    @property
    def pids(self) -> tuple[int, ...]:
        with self._lock:
            return tuple(self._workers[rank].pid for rank in sorted(self._workers))

    @property
    def statuses(self) -> tuple[WorkerStatus, ...]:
        with self._lock:
            return tuple(self._workers[rank].status() for rank in sorted(self._workers))

    def status(self, rank: int) -> WorkerStatus:
        validated_rank = _rank(rank)
        with self._lock:
            try:
                worker = self._workers[validated_rank]
            except KeyError as error:
                raise WorkerValidationError(f"rank {validated_rank} was not launched") from error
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
            if spec.rank in self._workers:
                raise WorkerValidationError(f"rank {spec.rank} was already launched")
            try:
                worker = _spawn(
                    spec,
                    pass_fds=validated_pass_fds,
                    stderr_limit_bytes=self._stderr_limit_bytes,
                )
            except Exception as error:
                try:
                    self._abort_locked()
                except BaseException as cleanup_error:
                    error.add_note(
                        "worker rollback also reported "
                        f"{type(cleanup_error).__name__} after best-effort cleanup"
                    )
                raise WorkerSpawnError(f"failed to spawn worker rank {spec.rank}") from error
            except BaseException as error:
                try:
                    self._abort_locked()
                except BaseException as cleanup_error:
                    error.add_note(
                        "worker rollback also reported "
                        f"{type(cleanup_error).__name__} after best-effort cleanup"
                    )
                raise
            self._workers[spec.rank] = worker
            return worker.status()

    def wait(self, rank: int, *, timeout_seconds: float) -> WorkerStatus:
        """Wait under a caller deadline without terminating a timed-out child."""

        validated_rank = _rank(rank)
        timeout = _seconds(timeout_seconds, name="timeout_seconds", allow_zero=False)
        with self._lock:
            try:
                worker = self._workers[validated_rank]
            except KeyError as error:
                raise WorkerValidationError(f"rank {validated_rank} was not launched") from error
            worker.wait_until(time.monotonic() + timeout)
            return worker.status()

    def abort(self) -> tuple[WorkerStatus, ...]:
        """Terminate, escalate exact survivors, and reap every recorded child."""

        with self._lock:
            return self._abort_locked()

    def _abort_locked(self) -> tuple[WorkerStatus, ...]:
        if self._closed:
            return tuple(self._workers[rank].status() for rank in sorted(self._workers))
        self._shutdown_started = True
        workers = tuple(self._workers[rank] for rank in sorted(self._workers))
        deadline = time.monotonic() + self._terminate_grace_seconds
        first_failure: tuple[BaseException, TracebackType | None] | None = None

        def remember(error: BaseException) -> None:
            nonlocal first_failure
            if first_failure is None:
                first_failure = (error, error.__traceback__)

        for worker in workers:
            try:
                worker.terminate_if_running()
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
                    worker.kill_if_running()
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
        self.close()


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
    "WorkerSpawnError",
    "WorkerSpec",
    "WorkerStatus",
    "WorkerTimeoutError",
    "WorkerValidationError",
]
