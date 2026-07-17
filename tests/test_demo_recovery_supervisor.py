from __future__ import annotations

import os
import selectors
import subprocess
import sys
import time
from collections.abc import Sequence
from dataclasses import FrozenInstanceError, replace
from pathlib import Path
from subprocess import Popen as SubprocessPopen
from types import SimpleNamespace
from typing import IO, Any, cast

import pytest

import shardlift.demo_recovery_supervisor as supervisor_module
from shardlift.demo_recovery_process import (
    MAX_STDERR_BYTES,
    RECOVERY_EVIDENCE_MAX_BYTES,
    DemoRecoveryConfig,
    DemoRecoveryEvidence,
    encode_recovery_evidence,
    recovery_config_sha256,
)
from shardlift.demo_recovery_supervisor import (
    DemoRecoverySupervisorError,
    DemoRecoverySupervisorProtocolError,
    DemoRecoverySupervisorTimeoutError,
    DemoRecoverySupervisorValidationError,
    FreshRecoveryObservation,
    run_fresh_recovery,
    run_fresh_recovery_observed,
)
from shardlift.killer_demo import DemoCrashBarrier
from shardlift.ledger import DataLedger, step_cursor_sha256
from shardlift.processes import MAX_TERMINATE_GRACE_SECONDS


def _config(tmp_path: Path) -> DemoRecoveryConfig:
    return DemoRecoveryConfig(
        barrier=DemoCrashBarrier.COMMIT_AFTER_FILE_FSYNC,
        checkpoint_root=tmp_path / "checkpoint",
        cache_directory=tmp_path / "cache",
        run_id="a" * 64,
        run_seed=211,
        model_seed=307,
        subset_count=9_600,
        dataset_sha256="b" * 64,
        config_sha256="c" * 64,
        workload_sha256="d" * 64,
        minimum_generation=0,
        required_ancestor_commit_sha256="e" * 64,
        genesis_commit_sha256="e" * 64,
        genesis_manifest_sha256="f" * 64,
        expected_generation=0,
        expected_global_step=1,
        expected_world_size=4,
        expected_pointer_status="current",
        expected_commit_sha256="e" * 64,
        expected_manifest_sha256="f" * 64,
        expected_logical_state_sha256="1" * 64,
        expected_latest_commit_sha256="e" * 64,
        expected_latest_manifest_sha256="f" * 64,
        expected_replayed_batches=1,
    )


def _bound_evidence(config: DemoRecoveryConfig, *, process_pid: int = 1) -> DemoRecoveryEvidence:
    ledger = DataLedger(
        tuple(range(config.subset_count)),
        run_seed=config.run_seed,
        dataset_sha256=config.dataset_sha256,
        config_sha256=config.config_sha256,
    )
    cursor = ledger.next_cursor(DataLedger.initial_cursor())
    return DemoRecoveryEvidence(
        process_pid=process_pid,
        barrier=config.barrier,
        recovery_config_sha256=recovery_config_sha256(config),
        run_id=config.run_id,
        dataset_sha256=config.dataset_sha256,
        config_sha256=config.config_sha256,
        workload_sha256=config.workload_sha256,
        minimum_generation=config.minimum_generation,
        required_ancestor_commit_sha256=config.required_ancestor_commit_sha256,
        genesis_commit_sha256=config.genesis_commit_sha256,
        genesis_manifest_sha256=config.genesis_manifest_sha256,
        generation=config.expected_generation,
        global_step=config.expected_global_step,
        world_size=config.expected_world_size,
        pointer_status=config.expected_pointer_status,
        commit_sha256=config.expected_commit_sha256,
        manifest_sha256=config.expected_manifest_sha256,
        logical_state_sha256=config.expected_logical_state_sha256,
        cursor_epoch=cursor.epoch,
        cursor_batch=cursor.batch,
        cursor_sha256=step_cursor_sha256(epoch=cursor.epoch, batch=cursor.batch),
        replayed_batches=config.expected_replayed_batches,
        chain_length=1,
        latest_generation=0,
        latest_commit_sha256=config.expected_latest_commit_sha256,
        latest_manifest_sha256=config.expected_latest_manifest_sha256,
    )


def _observation(evidence: DemoRecoveryEvidence) -> FreshRecoveryObservation:
    return FreshRecoveryObservation(
        evidence=evidence,
        process_pid=evidence.process_pid,
        returncode=0,
        stdout=encode_recovery_evidence(evidence),
        stderr=b"",
        reaped=True,
        stdout_truncated=False,
        stdout_complete=True,
        stderr_truncated=False,
        stderr_complete=True,
        output_closed=True,
    )


def _evidence_command(evidence: DemoRecoveryEvidence) -> tuple[str, ...]:
    script = """
import os
import sys
from dataclasses import replace
from shardlift.demo_recovery_process import decode_recovery_evidence, encode_recovery_evidence
evidence = decode_recovery_evidence(bytes.fromhex(sys.argv[1]))
encoded = encode_recovery_evidence(replace(evidence, process_pid=os.getpid()))
offset = 0
while offset < len(encoded):
    offset += os.write(1, encoded[offset:])
"""
    return (
        sys.executable,
        "-B",
        "-c",
        script,
        encode_recovery_evidence(evidence).hex(),
    )


def _raw_command(
    *,
    stdout: bytes = b"",
    stderr: bytes = b"",
    returncode: int = 0,
    sleep_seconds: float = 0.0,
) -> tuple[str, ...]:
    script = """
import os
import sys
import time
for descriptor, raw in ((1, sys.argv[1]), (2, sys.argv[2])):
    encoded = bytes.fromhex(raw)
    offset = 0
    while offset < len(encoded):
        offset += os.write(descriptor, encoded[offset:])
time.sleep(float(sys.argv[3]))
raise SystemExit(int(sys.argv[4]))
"""
    return (
        sys.executable,
        "-B",
        "-c",
        script,
        stdout.hex(),
        stderr.hex(),
        str(sleep_seconds),
        str(returncode),
    )


def _install_command(
    monkeypatch: pytest.MonkeyPatch,
    command: tuple[str, ...],
) -> None:
    def argv(
        config: DemoRecoveryConfig,
        *,
        executable: str | os.PathLike[str] = sys.executable,
    ) -> tuple[str, ...]:
        del config, executable
        return command

    monkeypatch.setattr(supervisor_module, "recovery_argv", argv)


def _record_processes(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[list[subprocess.Popen[bytes]], dict[str, object]]:
    real_popen = subprocess.Popen
    processes: list[subprocess.Popen[bytes]] = []
    options: dict[str, object] = {}

    def launch(argv: Sequence[str], **kwargs: object) -> subprocess.Popen[bytes]:
        options.update(kwargs)
        process = real_popen(
            tuple(argv),
            shell=cast(bool, kwargs["shell"]),
            stdin=cast(int, kwargs["stdin"]),
            stdout=cast(int, kwargs["stdout"]),
            stderr=cast(int, kwargs["stderr"]),
            close_fds=cast(bool, kwargs["close_fds"]),
            bufsize=cast(int, kwargs["bufsize"]),
        )
        processes.append(process)
        return process

    monkeypatch.setattr(subprocess, "Popen", launch)
    return processes, options


@pytest.mark.process
def test_observed_runner_binds_exact_protocol_bytes_pid_exit_and_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config(tmp_path)
    _install_command(monkeypatch, _evidence_command(_bound_evidence(config)))
    processes, options = _record_processes(monkeypatch)

    observation = run_fresh_recovery_observed(config, timeout_seconds=10.0)

    assert len(processes) == 1
    process = processes[0]
    assert observation.evidence.process_pid == process.pid
    assert observation.process_pid == process.pid
    assert observation.returncode == 0
    assert observation.stdout == encode_recovery_evidence(observation.evidence)
    assert observation.stderr == b""
    assert observation.reaped
    assert observation.stdout_complete and observation.stderr_complete
    assert not observation.stdout_truncated and not observation.stderr_truncated
    assert observation.output_closed
    assert process.returncode == 0
    assert process.stdout is not None and process.stdout.closed
    assert process.stderr is not None and process.stderr.closed
    assert options == {
        "shell": False,
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "close_fds": True,
        "bufsize": 0,
    }
    with pytest.raises(ChildProcessError):
        os.waitpid(process.pid, os.WNOHANG)


def test_evidence_only_wrapper_returns_the_observed_evidence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config(tmp_path)
    observation = _observation(_bound_evidence(config))
    calls: list[tuple[DemoRecoveryConfig, float, str | os.PathLike[str]]] = []

    def observed(
        selected: DemoRecoveryConfig,
        *,
        timeout_seconds: float,
        executable: str | os.PathLike[str] = sys.executable,
    ) -> FreshRecoveryObservation:
        calls.append((selected, timeout_seconds, executable))
        return observation

    monkeypatch.setattr(supervisor_module, "run_fresh_recovery_observed", observed)
    executable = Path("/absolute/python")

    assert (
        run_fresh_recovery(config, timeout_seconds=3.0, executable=executable)
        is observation.evidence
    )
    assert calls == [(config, 3.0, executable)]


@pytest.mark.parametrize(
    ("field_name", "invalid", "message"),
    [
        ("process_pid", True, "PID binding"),
        ("process_pid", 2, "PID binding"),
        ("returncode", True, "return code"),
        ("returncode", 1, "return code"),
        ("stdout", bytearray(b"not-bytes"), "stdout"),
        ("stdout", b"non-canonical", "stdout"),
        ("stderr", bytearray(), "stderr"),
        ("stderr", b"child detail", "stderr"),
        ("reaped", 1, "reaped"),
        ("reaped", False, "reaped"),
        ("stdout_complete", 1, "complete"),
        ("stdout_complete", False, "complete"),
        ("stderr_complete", 1, "complete"),
        ("stderr_complete", False, "complete"),
        ("stdout_truncated", 0, "truncated"),
        ("stdout_truncated", True, "truncated"),
        ("stderr_truncated", 0, "truncated"),
        ("stderr_truncated", True, "truncated"),
        ("output_closed", 1, "closed"),
        ("output_closed", False, "closed"),
    ],
)
def test_observation_rejects_inexact_or_incomplete_process_proof(
    tmp_path: Path,
    field_name: str,
    invalid: object,
    message: str,
) -> None:
    observation = _observation(_bound_evidence(_config(tmp_path)))

    with pytest.raises(DemoRecoverySupervisorValidationError, match=message):
        replace(observation, **cast(Any, {field_name: invalid}))


def test_observation_requires_exact_valid_evidence_and_exact_record_type(
    tmp_path: Path,
) -> None:
    evidence = _bound_evidence(_config(tmp_path))
    values: dict[str, object] = {
        "evidence": evidence,
        "process_pid": evidence.process_pid,
        "returncode": 0,
        "stdout": encode_recovery_evidence(evidence),
        "stderr": b"",
        "reaped": True,
        "stdout_complete": True,
        "stdout_truncated": False,
        "stderr_complete": True,
        "stderr_truncated": False,
        "output_closed": True,
    }

    with pytest.raises(DemoRecoverySupervisorValidationError, match=r"evidence.*exact"):
        FreshRecoveryObservation(**cast(dict[str, Any], {**values, "evidence": object()}))

    malformed = object.__new__(DemoRecoveryEvidence)
    with pytest.raises(DemoRecoverySupervisorValidationError, match="evidence is invalid"):
        FreshRecoveryObservation(**cast(dict[str, Any], {**values, "evidence": malformed}))

    class DerivedObservation(FreshRecoveryObservation):
        pass

    with pytest.raises(DemoRecoverySupervisorValidationError, match="exact type"):
        DerivedObservation(**cast(dict[str, Any], values))


def test_observation_is_frozen_and_slotted(tmp_path: Path) -> None:
    observation = _observation(_bound_evidence(_config(tmp_path)))

    assert not hasattr(observation, "__dict__")
    with pytest.raises(FrozenInstanceError):
        observation.returncode = 1  # type: ignore[misc]


@pytest.mark.parametrize(
    "value",
    [
        True,
        False,
        "1",
        object(),
        0,
        -0.0,
        -1,
        float("nan"),
        float("inf"),
        MAX_TERMINATE_GRACE_SECONDS + 0.1,
        10**1_000,
    ],
)
def test_timeout_requires_an_exact_positive_bounded_number(value: object) -> None:
    with pytest.raises(DemoRecoverySupervisorValidationError, match="timeout_seconds"):
        supervisor_module._timeout(value)


def test_timeout_accepts_exact_int_float_and_existing_upper_bound() -> None:
    assert supervisor_module._timeout(1) == 1.0
    assert supervisor_module._timeout(0.5) == 0.5
    assert supervisor_module._timeout(MAX_TERMINATE_GRACE_SECONDS) == MAX_TERMINATE_GRACE_SECONDS


def test_runner_rejects_inexact_config_and_invalid_executable_without_leak(
    tmp_path: Path,
) -> None:
    with pytest.raises(DemoRecoverySupervisorValidationError, match="exact") as wrong_type:
        run_fresh_recovery(
            cast(DemoRecoveryConfig, object()),
            timeout_seconds=1.0,
        )
    assert wrong_type.value.__cause__ is None

    secret = "relative-secret-executable"
    with pytest.raises(DemoRecoverySupervisorValidationError, match="invalid") as invalid:
        run_fresh_recovery(
            _config(tmp_path),
            timeout_seconds=1.0,
            executable=secret,
        )
    assert secret not in str(invalid.value)
    assert invalid.value.__cause__ is None


@pytest.mark.process
@pytest.mark.parametrize(
    ("command", "message"),
    [
        (_raw_command(returncode=7), "exit successfully"),
        (_raw_command(stderr=b"generic child failure"), "emitted stderr"),
        (_raw_command(), "no evidence"),
        (_raw_command(stdout=b"secret-invalid-evidence"), "validation failed"),
    ],
)
def test_runner_rejects_exit_and_output_protocol_failures_generically(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    command: tuple[str, ...],
    message: str,
) -> None:
    _install_command(monkeypatch, command)

    with pytest.raises(DemoRecoverySupervisorProtocolError, match=message) as raised:
        run_fresh_recovery(_config(tmp_path), timeout_seconds=5.0)

    assert "secret" not in str(raised.value)
    assert "generic child failure" not in str(raised.value)
    assert raised.value.__cause__ is None


@pytest.mark.process
def test_runner_rejects_structural_evidence_bound_to_a_different_pid(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config(tmp_path)
    encoded = encode_recovery_evidence(_bound_evidence(config, process_pid=1))
    _install_command(monkeypatch, _raw_command(stdout=encoded))

    with pytest.raises(DemoRecoverySupervisorProtocolError, match="validation failed") as raised:
        run_fresh_recovery(config, timeout_seconds=5.0)

    assert raised.value.__cause__ is None


@pytest.mark.process
@pytest.mark.parametrize(
    ("stdout", "stderr", "stream_name"),
    [
        (b"x" * (RECOVERY_EVIDENCE_MAX_BYTES + 1), b"", "stdout"),
        (b"", b"y" * (MAX_STDERR_BYTES + 1), "stderr"),
    ],
)
def test_output_caps_kill_reap_and_close_the_direct_child(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    stdout: bytes,
    stderr: bytes,
    stream_name: str,
) -> None:
    _install_command(
        monkeypatch,
        _raw_command(stdout=stdout, stderr=stderr, sleep_seconds=10.0),
    )
    processes, _options = _record_processes(monkeypatch)

    with pytest.raises(DemoRecoverySupervisorProtocolError, match=stream_name):
        run_fresh_recovery(_config(tmp_path), timeout_seconds=5.0)

    process = processes[0]
    assert process.returncode is not None
    assert process.stdout is not None and process.stdout.closed
    assert process.stderr is not None and process.stderr.closed
    with pytest.raises(ChildProcessError):
        os.waitpid(process.pid, os.WNOHANG)


@pytest.mark.process
def test_shared_deadline_kills_reaps_and_closes_a_silent_child(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_command(monkeypatch, _raw_command(sleep_seconds=10.0))
    processes, _options = _record_processes(monkeypatch)

    with pytest.raises(DemoRecoverySupervisorTimeoutError, match="timed out"):
        run_fresh_recovery(_config(tmp_path), timeout_seconds=0.05)

    process = processes[0]
    assert process.returncode is not None
    assert process.stdout is not None and process.stdout.closed
    assert process.stderr is not None and process.stderr.closed
    with pytest.raises(ChildProcessError):
        os.waitpid(process.pid, os.WNOHANG)


def test_spawn_failure_is_generic_and_does_not_expose_the_command(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret = "secret-command-marker"
    _install_command(monkeypatch, (secret,))

    def fail(*args: object, **kwargs: object) -> subprocess.Popen[bytes]:
        del args, kwargs
        raise OSError(f"could not exec {secret}")

    monkeypatch.setattr(subprocess, "Popen", fail)
    with pytest.raises(DemoRecoverySupervisorError, match="could not be launched") as raised:
        run_fresh_recovery(_config(tmp_path), timeout_seconds=1.0)

    assert secret not in str(raised.value)
    assert raised.value.__cause__ is None


def test_selector_construction_failure_is_generic(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config(tmp_path)
    _install_command(monkeypatch, _raw_command(sleep_seconds=1.0))

    def fail_selector() -> object:
        raise OSError("platform selector detail")

    monkeypatch.setattr(selectors, "DefaultSelector", fail_selector)
    with pytest.raises(DemoRecoverySupervisorProtocolError, match="selector failed") as raised:
        run_fresh_recovery(config, timeout_seconds=1.0)

    assert raised.value.__cause__ is None


def test_selector_close_failure_is_generic_without_masking_a_body_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_selector = selectors.DefaultSelector

    class CloseFailureSelector:
        def __init__(self) -> None:
            self._selector = real_selector()

        def register(self, *args: Any, **kwargs: Any) -> object:
            return self._selector.register(*args, **kwargs)

        def unregister(self, *args: Any, **kwargs: Any) -> object:
            return self._selector.unregister(*args, **kwargs)

        def select(self, *args: Any, **kwargs: Any) -> object:
            return self._selector.select(*args, **kwargs)

        def close(self) -> None:
            self._selector.close()
            raise OSError("selector close detail")

    monkeypatch.setattr(
        selectors,
        "DefaultSelector",
        CloseFailureSelector,
    )
    config = _config(tmp_path)
    _install_command(
        monkeypatch,
        _raw_command(stdout=b"x" * (RECOVERY_EVIDENCE_MAX_BYTES + 1)),
    )
    with pytest.raises(DemoRecoverySupervisorProtocolError, match="stdout exceeded"):
        run_fresh_recovery(config, timeout_seconds=1.0)

    _install_command(monkeypatch, _evidence_command(_bound_evidence(config)))
    with pytest.raises(DemoRecoverySupervisorProtocolError, match="selector cleanup failed"):
        run_fresh_recovery(config, timeout_seconds=5.0)


class _PipeProbe:
    def __init__(
        self,
        descriptor: int,
        *,
        fileno_error: BaseException | None = None,
        close_error: BaseException | None = None,
        closed_error: BaseException | None = None,
    ) -> None:
        self.descriptor = descriptor
        self.fileno_error = fileno_error
        self.close_error = close_error
        self.closed_error = closed_error
        self._closed = False

    @property
    def closed(self) -> bool:
        if self.closed_error is not None:
            raise self.closed_error
        return self._closed

    def fileno(self) -> int:
        if self.fileno_error is not None:
            raise self.fileno_error
        return self.descriptor

    def close(self) -> None:
        self._closed = True
        if self.close_error is not None:
            raise self.close_error


class _SelectorProbe:
    def __init__(self, mode: str = "ready") -> None:
        self.mode = mode
        self.registered: dict[int, object] = {}
        self.closed = False

    def register(self, descriptor: int, events: int, data: object) -> None:
        assert events == selectors.EVENT_READ
        self.registered[descriptor] = data

    def select(self, timeout: float) -> list[tuple[object, int]]:
        assert timeout > 0.0
        if self.mode == "wait_error":
            raise OSError("secret-selector-detail")
        if self.mode == "empty":
            return []
        if self.mode == "bad_data":
            descriptor = next(iter(self.registered))
            key = SimpleNamespace(fd=descriptor, data=object())
            return [(key, selectors.EVENT_READ)]
        return [
            (
                SimpleNamespace(fd=descriptor, data=data),
                selectors.EVENT_READ,
            )
            for descriptor, data in self.registered.items()
        ]

    def unregister(self, descriptor: int) -> None:
        if self.mode == "unregister_error":
            raise KeyError("secret-unregister-detail")
        del self.registered[descriptor]

    def close(self) -> None:
        self.closed = True


def _stream_process(
    stdout: _PipeProbe | None,
    stderr: _PipeProbe | None,
) -> subprocess.Popen[bytes]:
    return cast(
        subprocess.Popen[bytes],
        SimpleNamespace(
            stdout=cast(IO[bytes] | None, stdout),
            stderr=cast(IO[bytes] | None, stderr),
        ),
    )


def _install_selector(
    monkeypatch: pytest.MonkeyPatch,
    selector: _SelectorProbe,
) -> None:
    def factory() -> selectors.BaseSelector:
        return cast(selectors.BaseSelector, selector)

    monkeypatch.setattr(selectors, "DefaultSelector", factory)
    monkeypatch.setattr(os, "set_blocking", lambda descriptor, blocking: None)


def test_output_reader_rejects_missing_or_unusable_pipes_generically() -> None:
    with pytest.raises(DemoRecoverySupervisorProtocolError, match="not created"):
        supervisor_module._read_outputs(
            _stream_process(None, _PipeProbe(12)),
            deadline=time.monotonic() + 1.0,
        )

    bad = _PipeProbe(11, fileno_error=ValueError("secret-fd-detail"))
    with pytest.raises(DemoRecoverySupervisorProtocolError, match="setup failed") as raised:
        supervisor_module._read_outputs(
            _stream_process(bad, _PipeProbe(12)),
            deadline=time.monotonic() + 1.0,
        )
    assert raised.value.__cause__ is None


@pytest.mark.parametrize(
    ("mode", "message"),
    [
        ("wait_error", "wait failed"),
        ("empty", "timed out"),
        ("bad_data", "registration changed"),
        ("read_error", "read failed"),
        ("unregister_error", "close failed"),
    ],
)
def test_output_reader_defensive_selector_failures_are_generic(
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    message: str,
) -> None:
    selector = _SelectorProbe(mode)
    _install_selector(monkeypatch, selector)

    if mode == "read_error":
        monkeypatch.setattr(
            os,
            "read",
            lambda descriptor, size: (_ for _ in ()).throw(OSError("secret-read-detail")),
        )
    else:
        monkeypatch.setattr(os, "read", lambda descriptor, size: b"")

    with pytest.raises(DemoRecoverySupervisorProtocolError, match=message) as raised:
        supervisor_module._read_outputs(
            _stream_process(_PipeProbe(11), _PipeProbe(12)),
            deadline=time.monotonic() + 1.0,
        )

    assert selector.closed
    assert raised.value.__cause__ is None
    assert "secret" not in str(raised.value)


def test_output_reader_retries_nonblocking_interrupts_then_observes_both_eofs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    selector = _SelectorProbe()
    _install_selector(monkeypatch, selector)
    reads: dict[int, int] = {11: 0, 12: 0}

    def retry_then_eof(descriptor: int, size: int) -> bytes:
        assert size > 0
        reads[descriptor] += 1
        if reads[descriptor] == 1:
            if descriptor == 11:
                raise BlockingIOError
            raise InterruptedError
        return b""

    monkeypatch.setattr(os, "read", retry_then_eof)

    assert supervisor_module._read_outputs(
        _stream_process(_PipeProbe(11), _PipeProbe(12)),
        deadline=time.monotonic() + 1.0,
    ) == (b"", b"")
    assert reads == {11: 2, 12: 2}
    assert selector.closed


def test_output_reader_checks_an_expired_deadline_before_waiting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    selector = _SelectorProbe()
    _install_selector(monkeypatch, selector)

    with pytest.raises(DemoRecoverySupervisorTimeoutError, match="timed out"):
        supervisor_module._read_outputs(
            _stream_process(_PipeProbe(11), _PipeProbe(12)),
            deadline=0.0,
        )

    assert selector.closed


class _FinishProcessProbe:
    def __init__(
        self,
        *,
        polls: Sequence[int | None | BaseException],
        kill_error: BaseException | None = None,
        wait_error: BaseException | None = None,
        stdout: _PipeProbe | None = None,
        stderr: _PipeProbe | None = None,
    ) -> None:
        self._polls = list(polls)
        self.kill_error = kill_error
        self.wait_error = wait_error
        self.stdout = cast(IO[bytes] | None, stdout)
        self.stderr = cast(IO[bytes] | None, stderr)
        self.killed = False
        self.waited = False

    def poll(self) -> int | None:
        outcome = self._polls.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    def kill(self) -> None:
        self.killed = True
        if self.kill_error is not None:
            raise self.kill_error

    def wait(self, *, timeout: float) -> int:
        assert timeout == supervisor_module._KILL_REAP_SECONDS
        self.waited = True
        if self.wait_error is not None:
            raise self.wait_error
        return 0


def _finish_probe(probe: _FinishProcessProbe) -> subprocess.Popen[bytes]:
    return cast(subprocess.Popen[bytes], probe)


def test_finish_handles_process_lookup_and_optional_pipes() -> None:
    probe = _FinishProcessProbe(
        polls=(None, 0),
        kill_error=ProcessLookupError(),
    )

    assert supervisor_module._finish_process(_finish_probe(probe))
    assert probe.killed
    assert probe.waited


def test_finish_attempts_every_cleanup_step_and_reports_any_failure() -> None:
    stdout = _PipeProbe(11, close_error=OSError("close"))
    stderr = _PipeProbe(12)
    probe = _FinishProcessProbe(
        polls=(OSError("poll"), OSError("final-poll")),
        kill_error=OSError("kill"),
        wait_error=OSError("wait"),
        stdout=stdout,
        stderr=stderr,
    )

    assert not supervisor_module._finish_process(_finish_probe(probe))
    assert probe.killed and probe.waited
    assert stdout.closed and stderr.closed


def test_output_close_proof_requires_both_pipes_and_exact_closed_state() -> None:
    missing = _stream_process(None, _PipeProbe(12))
    assert not supervisor_module._outputs_closed(missing)

    open_pipe = _PipeProbe(11)
    assert not supervisor_module._outputs_closed(_stream_process(open_pipe, _PipeProbe(12)))

    broken = _PipeProbe(11, closed_error=OSError("closed-state"))
    assert not supervisor_module._outputs_closed(_stream_process(broken, _PipeProbe(12)))

    stdout = _PipeProbe(11)
    stderr = _PipeProbe(12)
    stdout.close()
    stderr.close()
    assert supervisor_module._outputs_closed(_stream_process(stdout, stderr))


class _RunnerProcessProbe:
    def __init__(
        self,
        *,
        pid: object = 123,
        wait_outcome: object = 0,
    ) -> None:
        self.pid = pid
        self.stdout = cast(IO[bytes], _PipeProbe(11))
        self.stderr = cast(IO[bytes], _PipeProbe(12))
        self.wait_outcome = wait_outcome

    def wait(self, *, timeout: float) -> object:
        assert timeout > 0.0
        if isinstance(self.wait_outcome, BaseException):
            raise self.wait_outcome
        return self.wait_outcome


def _install_runner_process(
    monkeypatch: pytest.MonkeyPatch,
    probe: _RunnerProcessProbe,
) -> None:
    def launch(*args: object, **kwargs: object) -> subprocess.Popen[bytes]:
        del args, kwargs
        return cast(SubprocessPopen[bytes], probe)

    monkeypatch.setattr(subprocess, "Popen", launch)


def test_runner_rejects_an_invalid_observed_pid_and_cleans(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_command(monkeypatch, (sys.executable,))
    _install_runner_process(monkeypatch, _RunnerProcessProbe(pid=True))
    finished: list[object] = []

    def finish(process: subprocess.Popen[bytes]) -> bool:
        finished.append(process)
        return True

    monkeypatch.setattr(supervisor_module, "_finish_process", finish)

    with pytest.raises(DemoRecoverySupervisorProtocolError, match="PID is invalid"):
        run_fresh_recovery(_config(tmp_path), timeout_seconds=1.0)
    assert len(finished) == 1


def test_runner_checks_the_shared_deadline_again_before_reap(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_command(monkeypatch, (sys.executable,))
    _install_runner_process(monkeypatch, _RunnerProcessProbe())
    monkeypatch.setattr(supervisor_module, "_read_outputs", lambda process, deadline: (b"x", b""))
    moments = iter((10.0, 12.0))
    monkeypatch.setattr(time, "monotonic", lambda: next(moments))
    monkeypatch.setattr(supervisor_module, "_finish_process", lambda process: True)

    with pytest.raises(DemoRecoverySupervisorTimeoutError, match="timed out"):
        run_fresh_recovery(_config(tmp_path), timeout_seconds=1.0)


@pytest.mark.parametrize(
    ("wait_outcome", "error_type", "message"),
    [
        (
            subprocess.TimeoutExpired(("recovery",), 1.0),
            DemoRecoverySupervisorTimeoutError,
            "timed out",
        ),
        (OSError("secret-reap-detail"), DemoRecoverySupervisorProtocolError, "reap failed"),
        (True, DemoRecoverySupervisorProtocolError, "exit successfully"),
    ],
)
def test_runner_rejects_wait_failures_and_inexact_return_codes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    wait_outcome: object,
    error_type: type[DemoRecoverySupervisorError],
    message: str,
) -> None:
    _install_command(monkeypatch, (sys.executable,))
    _install_runner_process(monkeypatch, _RunnerProcessProbe(wait_outcome=wait_outcome))
    monkeypatch.setattr(supervisor_module, "_read_outputs", lambda process, deadline: (b"x", b""))
    monkeypatch.setattr(supervisor_module, "_finish_process", lambda process: True)

    with pytest.raises(error_type, match=message) as raised:
        run_fresh_recovery(_config(tmp_path), timeout_seconds=1.0)
    assert raised.value.__cause__ is None
    assert "secret" not in str(raised.value)


def test_runner_defensively_rechecks_the_canonical_encoding(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config(tmp_path)
    evidence = _bound_evidence(config, process_pid=123)
    _install_command(monkeypatch, (sys.executable,))
    _install_runner_process(monkeypatch, _RunnerProcessProbe())
    monkeypatch.setattr(supervisor_module, "_read_outputs", lambda process, deadline: (b"x", b""))
    monkeypatch.setattr(supervisor_module, "decode_recovery_evidence", lambda encoded: evidence)
    monkeypatch.setattr(supervisor_module, "encode_recovery_evidence", lambda value: b"different")
    monkeypatch.setattr(supervisor_module, "_finish_process", lambda process: True)

    with pytest.raises(DemoRecoverySupervisorProtocolError, match="validation failed"):
        run_fresh_recovery(config, timeout_seconds=1.0)


def test_observed_runner_rejects_an_unproven_output_close_after_success(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config(tmp_path)
    evidence = _bound_evidence(config, process_pid=123)
    _install_command(monkeypatch, (sys.executable,))
    _install_runner_process(monkeypatch, _RunnerProcessProbe())
    monkeypatch.setattr(
        supervisor_module,
        "_read_outputs",
        lambda process, deadline: (encode_recovery_evidence(evidence), b""),
    )
    monkeypatch.setattr(supervisor_module, "_finish_process", lambda process: True)
    monkeypatch.setattr(supervisor_module, "_outputs_closed", lambda process: False)

    with pytest.raises(DemoRecoverySupervisorError, match="cleanup failed"):
        run_fresh_recovery_observed(config, timeout_seconds=1.0)


def test_runner_surfaces_cleanup_failure_instead_of_claiming_protocol_evidence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_command(monkeypatch, (sys.executable,))
    _install_runner_process(monkeypatch, _RunnerProcessProbe(pid=0))
    monkeypatch.setattr(supervisor_module, "_finish_process", lambda process: False)

    with pytest.raises(DemoRecoverySupervisorError, match="cleanup failed"):
        run_fresh_recovery(_config(tmp_path), timeout_seconds=1.0)
