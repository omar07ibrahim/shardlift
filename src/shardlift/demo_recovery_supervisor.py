"""Bounded parent-side runner for one fresh demo recovery child.

The parent launches only the exact direct-exec command produced by
``recovery_argv``.  It drains stdout and stderr concurrently under one deadline,
retains no more than each protocol's byte budget, and binds the resulting
canonical evidence to both the trusted config and the observed direct-child PID.
"""

from __future__ import annotations

import math
import os
import selectors
import subprocess
import sys
import time
from dataclasses import dataclass, field
from typing import IO, Final, cast

from shardlift.demo_recovery_process import (
    MAX_STDERR_BYTES,
    RECOVERY_EVIDENCE_MAX_BYTES,
    DemoRecoveryConfig,
    DemoRecoveryEvidence,
    decode_recovery_evidence,
    encode_recovery_evidence,
    recovery_argv,
    validate_recovery_evidence,
)
from shardlift.processes import MAX_TERMINATE_GRACE_SECONDS

_READ_BYTES: Final = 4 * 1_024
_KILL_REAP_SECONDS: Final = 1.0


class DemoRecoverySupervisorError(RuntimeError):
    """The parent could not prove one exact fresh-recovery outcome."""


class DemoRecoverySupervisorValidationError(DemoRecoverySupervisorError, ValueError):
    """A public runner input violates the bounded process contract."""


class DemoRecoverySupervisorProtocolError(DemoRecoverySupervisorError):
    """The direct child violated its bounded output or exit contract."""


class DemoRecoverySupervisorTimeoutError(DemoRecoverySupervisorProtocolError, TimeoutError):
    """The direct child did not complete under the shared deadline."""


@dataclass(frozen=True, slots=True, kw_only=True)
class FreshRecoveryObservation:
    """Complete parent-observed outcome for one successful recovery child.

    This record deliberately retains the exact bounded protocol bytes as well
    as the decoded evidence.  Construction succeeds only when those two views
    are identical and every parent-owned process and pipe lifecycle invariant
    is complete.
    """

    evidence: DemoRecoveryEvidence
    process_pid: int
    returncode: int
    stdout: bytes
    stderr: bytes
    reaped: bool
    stdout_truncated: bool
    stdout_complete: bool
    stderr_truncated: bool
    stderr_complete: bool
    output_closed: bool

    def __post_init__(self) -> None:
        if type(self) is not FreshRecoveryObservation:
            raise DemoRecoverySupervisorValidationError(
                "fresh recovery observation must use its exact type"
            )
        if type(self.evidence) is not DemoRecoveryEvidence:
            raise DemoRecoverySupervisorValidationError(
                "fresh recovery observation evidence must use its exact type"
            )
        try:
            self.evidence.__post_init__()
            canonical_stdout = encode_recovery_evidence(self.evidence)
        except (AttributeError, TypeError, ValueError):
            raise DemoRecoverySupervisorValidationError(
                "fresh recovery observation evidence is invalid"
            ) from None
        if (
            type(self.process_pid) is not int
            or self.process_pid <= 0
            or self.evidence.process_pid != self.process_pid
        ):
            raise DemoRecoverySupervisorValidationError(
                "fresh recovery observation PID binding is invalid"
            )
        if type(self.returncode) is not int or self.returncode != 0:
            raise DemoRecoverySupervisorValidationError(
                "fresh recovery observation return code must be exactly zero"
            )
        if type(self.stdout) is not bytes or self.stdout != canonical_stdout:
            raise DemoRecoverySupervisorValidationError(
                "fresh recovery observation stdout is not canonical evidence"
            )
        if type(self.stderr) is not bytes or self.stderr != b"":
            raise DemoRecoverySupervisorValidationError(
                "fresh recovery observation stderr must be exactly empty"
            )
        if self.reaped is not True:
            raise DemoRecoverySupervisorValidationError(
                "fresh recovery observation must prove the child was reaped"
            )
        if self.stdout_complete is not True or self.stderr_complete is not True:
            raise DemoRecoverySupervisorValidationError(
                "fresh recovery observation streams must be complete"
            )
        if self.stdout_truncated is not False or self.stderr_truncated is not False:
            raise DemoRecoverySupervisorValidationError(
                "fresh recovery observation streams must not be truncated"
            )
        if self.output_closed is not True:
            raise DemoRecoverySupervisorValidationError(
                "fresh recovery observation output pipes must be closed"
            )


def _timeout(value: object) -> float:
    if type(value) not in (int, float):
        raise DemoRecoverySupervisorValidationError(
            "timeout_seconds must be an exact finite positive number"
        )
    try:
        converted = float(cast(int | float, value))
    except (OverflowError, ValueError):
        raise DemoRecoverySupervisorValidationError(
            "timeout_seconds must be an exact finite positive number"
        ) from None
    if not math.isfinite(converted) or converted <= 0.0 or converted > MAX_TERMINATE_GRACE_SECONDS:
        raise DemoRecoverySupervisorValidationError(
            f"timeout_seconds must be in (0, {MAX_TERMINATE_GRACE_SECONDS}]"
        )
    return converted


@dataclass(slots=True)
class _BoundedStream:
    name: str
    pipe: IO[bytes]
    limit: int
    retained: bytearray = field(default_factory=bytearray)


def _protocol_error(message: str) -> DemoRecoverySupervisorProtocolError:
    return DemoRecoverySupervisorProtocolError(message)


def _read_outputs(
    process: subprocess.Popen[bytes],
    *,
    deadline: float,
) -> tuple[bytes, bytes]:
    stdout = process.stdout
    stderr = process.stderr
    if stdout is None or stderr is None:
        raise _protocol_error("recovery child output pipes were not created")

    streams = (
        _BoundedStream("stdout", stdout, RECOVERY_EVIDENCE_MAX_BYTES),
        _BoundedStream("stderr", stderr, MAX_STDERR_BYTES),
    )
    active: dict[int, _BoundedStream] = {}
    try:
        selector = selectors.DefaultSelector()
    except (OSError, ValueError):
        raise _protocol_error("recovery child output selector failed") from None
    body_failed = False
    try:
        for stream in streams:
            try:
                descriptor = stream.pipe.fileno()
                os.set_blocking(descriptor, False)
                selector.register(descriptor, selectors.EVENT_READ, stream)
            except (KeyError, OSError, ValueError):
                raise _protocol_error("recovery child output setup failed") from None
            active[descriptor] = stream

        while active:
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                raise DemoRecoverySupervisorTimeoutError("recovery child timed out")
            try:
                ready = selector.select(remaining)
            except (OSError, ValueError):
                raise _protocol_error("recovery child output wait failed") from None
            if not ready:
                raise DemoRecoverySupervisorTimeoutError("recovery child timed out")

            for key, _mask in ready:
                stream = key.data
                if type(stream) is not _BoundedStream:
                    raise _protocol_error("recovery child output registration changed")
                descriptor = key.fd
                remaining_bytes = stream.limit - len(stream.retained)
                read_size = min(_READ_BYTES, remaining_bytes + 1)
                try:
                    chunk = os.read(descriptor, read_size)
                except (BlockingIOError, InterruptedError):
                    continue
                except OSError:
                    raise _protocol_error("recovery child output read failed") from None
                if not chunk:
                    try:
                        selector.unregister(descriptor)
                    except (KeyError, OSError, ValueError):
                        raise _protocol_error("recovery child output close failed") from None
                    del active[descriptor]
                    continue
                if len(chunk) > remaining_bytes:
                    raise _protocol_error(f"recovery child {stream.name} exceeded its byte budget")
                stream.retained.extend(chunk)
    except BaseException:
        body_failed = True
        raise
    finally:
        try:
            selector.close()
        except (OSError, ValueError):
            if not body_failed:  # pragma: no branch - otherwise the pending body error resumes
                raise _protocol_error("recovery child output selector cleanup failed") from None

    return bytes(streams[0].retained), bytes(streams[1].retained)


def _finish_process(process: subprocess.Popen[bytes]) -> bool:
    """Kill if needed, reap once, and close both caller-owned output pipes."""

    complete = True
    running = True
    try:
        running = process.poll() is None
    except BaseException:
        complete = False
    if running:
        try:
            process.kill()
        except ProcessLookupError:
            pass
        except BaseException:
            complete = False
    try:
        process.wait(timeout=_KILL_REAP_SECONDS)
    except BaseException:
        complete = False
    for pipe in (process.stdout, process.stderr):
        if pipe is not None:
            try:
                pipe.close()
            except BaseException:
                complete = False
    try:
        complete = process.poll() is not None and complete
    except BaseException:
        complete = False
    return complete


def _outputs_closed(process: subprocess.Popen[bytes]) -> bool:
    """Return true only when both exact child output pipe objects report closed."""

    for pipe in (process.stdout, process.stderr):
        if pipe is None:
            return False
        try:
            if pipe.closed is not True:
                return False
        except BaseException:
            return False
    return True


def run_fresh_recovery_observed(
    config: DemoRecoveryConfig,
    *,
    timeout_seconds: float,
    executable: str | os.PathLike[str] = sys.executable,
) -> FreshRecoveryObservation:
    """Direct-exec, drain, reap, and observe one exact recovery child."""

    if type(config) is not DemoRecoveryConfig:
        raise DemoRecoverySupervisorValidationError("config must be an exact DemoRecoveryConfig")
    timeout = _timeout(timeout_seconds)
    try:
        config.__post_init__()
        argv = recovery_argv(config, executable=executable)
    except (AttributeError, OSError, TypeError, ValueError):
        raise DemoRecoverySupervisorValidationError(
            "recovery config or executable is invalid"
        ) from None

    process: subprocess.Popen[bytes] | None = None
    result: DemoRecoveryEvidence | None = None
    observed_pid: int | None = None
    returncode: int | None = None
    stdout: bytes | None = None
    stderr: bytes | None = None
    try:
        try:
            process = subprocess.Popen(
                argv,
                shell=False,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                close_fds=True,
                bufsize=0,
            )
        except (OSError, subprocess.SubprocessError, ValueError):
            raise DemoRecoverySupervisorError("recovery child could not be launched") from None
        observed_pid = process.pid
        if type(observed_pid) is not int or observed_pid <= 0:
            raise _protocol_error("recovery child PID is invalid")

        deadline = time.monotonic() + timeout
        stdout, stderr = _read_outputs(process, deadline=deadline)
        remaining = deadline - time.monotonic()
        if remaining <= 0.0:
            raise DemoRecoverySupervisorTimeoutError("recovery child timed out")
        try:
            returncode = process.wait(timeout=remaining)
        except subprocess.TimeoutExpired:
            raise DemoRecoverySupervisorTimeoutError("recovery child timed out") from None
        except (OSError, subprocess.SubprocessError):
            raise _protocol_error("recovery child reap failed") from None
        if type(returncode) is not int or returncode != 0:
            raise _protocol_error("recovery child did not exit successfully")
        if stderr:
            raise _protocol_error("recovery child emitted stderr")
        if not stdout:
            raise _protocol_error("recovery child emitted no evidence")
        try:
            evidence = decode_recovery_evidence(stdout)
            if encode_recovery_evidence(evidence) != stdout:
                raise ValueError("non-canonical recovery evidence")
            result = validate_recovery_evidence(evidence, config, observed_pid)
        except Exception:
            raise _protocol_error("recovery child evidence validation failed") from None
    except BaseException:
        if process is not None and not _finish_process(process):
            raise DemoRecoverySupervisorError("recovery child cleanup failed") from None
        raise

    if process is None or not _finish_process(process):  # pragma: no cover - guarded above
        raise DemoRecoverySupervisorError("recovery child cleanup failed")
    if not _outputs_closed(process):
        raise DemoRecoverySupervisorError("recovery child cleanup failed")
    if result is None:  # pragma: no cover - every successful protocol path assigns it
        raise DemoRecoverySupervisorError("recovery child produced no result")
    if (
        observed_pid is None or returncode is None or stdout is None or stderr is None
    ):  # pragma: no cover - every successful protocol path assigns them
        raise DemoRecoverySupervisorError("recovery child observation is incomplete")
    return FreshRecoveryObservation(
        evidence=result,
        process_pid=observed_pid,
        returncode=returncode,
        stdout=stdout,
        stderr=stderr,
        reaped=True,
        stdout_truncated=False,
        stdout_complete=True,
        stderr_truncated=False,
        stderr_complete=True,
        output_closed=True,
    )


def run_fresh_recovery(
    config: DemoRecoveryConfig,
    *,
    timeout_seconds: float,
    executable: str | os.PathLike[str] = sys.executable,
) -> DemoRecoveryEvidence:
    """Return only evidence from the complete parent-owned observation."""

    return run_fresh_recovery_observed(
        config,
        timeout_seconds=timeout_seconds,
        executable=executable,
    ).evidence


__all__ = [
    "DemoRecoverySupervisorError",
    "DemoRecoverySupervisorProtocolError",
    "DemoRecoverySupervisorTimeoutError",
    "DemoRecoverySupervisorValidationError",
    "FreshRecoveryObservation",
    "run_fresh_recovery",
    "run_fresh_recovery_observed",
]
