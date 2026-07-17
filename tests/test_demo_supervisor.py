from __future__ import annotations

import hashlib
import os
import signal
import socket
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest

import shardlift.demo_supervisor as supervisor_module
from shardlift.checkpoint_faults import (
    FAULT_EVENT_MAX_BYTES,
    CheckpointBarrier,
    CheckpointFaultEvent,
)
from shardlift.checkpoint_plans import PreparedCheckpointPublication
from shardlift.checkpoint_schema import commit_sha256, manifest_sha256
from shardlift.checkpoint_writer import CheckpointWritePlan, ExpectedParent
from shardlift.demo_checkpoint_process import DemoPublisherConfig
from shardlift.demo_supervisor import (
    DemoSupervisorProtocolError,
    DemoSupervisorValidationError,
    PublisherCrashEvidence,
    publication_fault_events,
)
from shardlift.killer_demo import DemoCrashBarrier
from shardlift.processes import WorkerProcessSet, WorkerStatus
from tests.helpers.checkpoint_fixture import make_candidate, make_expectations


def _publication() -> PreparedCheckpointPublication:
    expectations = make_expectations()
    parent = make_candidate(
        expectations,
        generation=0,
        cursor=expectations.ledger.next_cursor(expectations.ledger.initial_cursor()),
    )
    candidate = make_candidate(
        expectations,
        generation=1,
        cursor=expectations.ledger.next_cursor(parent.manifest.data_cursor.cursor),
        parent=parent,
    )
    return PreparedCheckpointPublication(
        plan=CheckpointWritePlan(manifest=candidate.manifest, objects=candidate.objects),
        expected_parent=ExpectedParent(
            commit_sha256=commit_sha256(parent.commit),
            manifest_sha256=manifest_sha256(parent.manifest),
        ),
    )


def _publisher_config(
    tmp_path: Path, publication: PreparedCheckpointPublication
) -> DemoPublisherConfig:
    manifest = publication.plan.manifest
    parent = publication.expected_parent
    assert parent.commit_sha256 is not None
    assert parent.manifest_sha256 is not None
    from shardlift.checkpoint_schema import CheckpointCommit

    manifest_digest = manifest_sha256(manifest)
    commit = CheckpointCommit(
        run_id=manifest.run_id,
        generation=manifest.generation,
        parent_commit_sha256=parent.commit_sha256,
        parent_manifest_sha256=parent.manifest_sha256,
        manifest_sha256=manifest_digest,
        state_root_sha256=manifest.roots.logical_state_sha256,
    )
    return DemoPublisherConfig(
        checkpoint_root=(tmp_path / "checkpoint").resolve(),
        cache_directory=(tmp_path / "cache").resolve(),
        run_id=manifest.run_id,
        run_seed=1,
        model_seed=307,
        subset_count=192,
        dataset_sha256=manifest.dataset_sha256,
        config_sha256=manifest.config_sha256,
        workload_sha256="a" * 64,
        parent_commit_sha256=parent.commit_sha256,
        parent_manifest_sha256=parent.manifest_sha256,
        expected_candidate_commit_sha256=commit.sha256,
        expected_candidate_manifest_sha256=manifest_digest,
        expected_candidate_logical_state_sha256=manifest.roots.logical_state_sha256,
    )


def _event(barrier: CheckpointBarrier) -> CheckpointFaultEvent:
    return CheckpointFaultEvent(barrier=barrier, generation=1, occurrence=0)


def _worker_status() -> WorkerStatus:
    return WorkerStatus(
        rank=supervisor_module.PUBLISHER_PROCESS_RANK,
        argv=(sys.executable,),
        pid=123,
        running=False,
        returncode=-signal.SIGKILL,
        stderr=b"",
        stderr_bytes_seen=0,
        stderr_truncated=False,
        stderr_complete=True,
        stderr_drain_error=None,
    )


def _crash_evidence(
    target: CheckpointBarrier = CheckpointBarrier.COMMIT_AFTER_FILE_FSYNC,
) -> PublisherCrashEvidence:
    return PublisherCrashEvidence(
        status=_worker_status(),
        transcript=(_event(target),),
        acknowledged_events=0,
        target_barrier=target,
        reaped=True,
        control_closed=True,
    )


class _SocketProbe:
    def __init__(
        self,
        *,
        recv_result: tuple[bytes, list[tuple[int, int, bytes]], int, object] = (
            b"",
            [],
            0,
            None,
        ),
        recv_error: BaseException | None = None,
        send_result: int = 32,
        send_error: BaseException | None = None,
    ) -> None:
        self.recv_result = recv_result
        self.recv_error = recv_error
        self.send_result = send_result
        self.send_error = send_error
        self.timeouts: list[float] = []

    def settimeout(self, value: float) -> None:
        self.timeouts.append(value)

    def recvmsg(self, buffer_size: int) -> tuple[bytes, list[tuple[int, int, bytes]], int, object]:
        del buffer_size
        if self.recv_error is not None:
            raise self.recv_error
        return self.recv_result

    def send(self, packet: bytes) -> int:
        del packet
        if self.send_error is not None:
            raise self.send_error
        return self.send_result


def _socket_probe(probe: _SocketProbe) -> socket.socket:
    return cast(socket.socket, probe)


def _emitter_command(
    control_fd: int,
    events: Sequence[CheckpointFaultEvent],
) -> tuple[str, ...]:
    from shardlift.checkpoint_faults import encode_fault_event

    script = """
import sys
from shardlift.checkpoint_faults import CheckpointFaultControl, decode_fault_event
fd = int(sys.argv[1])
events = tuple(decode_fault_event(bytes.fromhex(raw)) for raw in sys.argv[2:])
with CheckpointFaultControl.adopt(fd, timeout_seconds=30.0) as control:
    for event in events:
        control.emit(event)
"""
    return (
        sys.executable,
        "-B",
        "-c",
        script,
        str(control_fd),
        *(encode_fault_event(event).hex() for event in events),
    )


def test_publication_fault_events_are_the_exact_full_348_event_stream() -> None:
    publication = _publication()

    events = publication_fault_events(publication)

    assert len(publication.plan.objects) == 84
    assert len(events) == 348
    assert events[0] == _event(CheckpointBarrier.STAGING_CREATED)
    assert events[-1] == _event(CheckpointBarrier.LATEST_AFTER_DIRECTORY_FSYNC)
    assert tuple(event.barrier for event in events[-11:]) == (
        CheckpointBarrier.MANIFEST_AFTER_FILE_FSYNC,
        CheckpointBarrier.MANIFEST_AFTER_RENAME,
        CheckpointBarrier.MANIFEST_AFTER_DIRECTORY_FSYNC,
        CheckpointBarrier.COMMIT_MID_WRITE,
        CheckpointBarrier.COMMIT_AFTER_FILE_FSYNC,
        CheckpointBarrier.COMMIT_AFTER_RENAME,
        CheckpointBarrier.COMMIT_AFTER_DIRECTORY_FSYNC,
        CheckpointBarrier.LATEST_MID_WRITE,
        CheckpointBarrier.LATEST_AFTER_FILE_FSYNC,
        CheckpointBarrier.LATEST_AFTER_RENAME,
        CheckpointBarrier.LATEST_AFTER_DIRECTORY_FSYNC,
    )
    first = events[1:5]
    assert tuple(event.barrier for event in first) == supervisor_module._OBJECT_BARRIERS
    assert all(event.ordinal == 0 and event.object_kind == "parameter" for event in first)


@pytest.mark.parametrize(
    ("target", "expected_count"),
    [
        (CheckpointBarrier.COMMIT_AFTER_FILE_FSYNC, 3),
        (CheckpointBarrier.COMMIT_AFTER_RENAME, 4),
    ],
)
def test_parent_withholds_target_ack_sigkills_and_reaps_exact_child(
    target: CheckpointBarrier,
    expected_count: int,
) -> None:
    events = (
        _event(CheckpointBarrier.STAGING_CREATED),
        _event(CheckpointBarrier.COMMIT_MID_WRITE),
        _event(CheckpointBarrier.COMMIT_AFTER_FILE_FSYNC),
        _event(CheckpointBarrier.COMMIT_AFTER_RENAME),
    )

    evidence = supervisor_module._run_fault_control(
        lambda fd: _emitter_command(fd, events),
        events,
        target,
        timeout_seconds=30.0,
    )

    assert len(evidence.transcript) == expected_count
    assert evidence.acknowledged_events == expected_count - 1
    assert evidence.transcript[-1].barrier is target
    assert evidence.status.returncode == -signal.SIGKILL
    assert evidence.status.stderr == b""
    assert evidence.reaped
    assert evidence.control_closed
    with pytest.raises(ChildProcessError):
        os.waitpid(evidence.pid, os.WNOHANG)


def test_parent_rejects_an_out_of_order_event_and_cleans_the_child() -> None:
    expected = (
        _event(CheckpointBarrier.STAGING_CREATED),
        _event(CheckpointBarrier.COMMIT_AFTER_FILE_FSYNC),
    )
    emitted = (
        _event(CheckpointBarrier.COMMIT_MID_WRITE),
        _event(CheckpointBarrier.COMMIT_AFTER_FILE_FSYNC),
    )

    with pytest.raises(DemoSupervisorProtocolError, match="differs"):
        supervisor_module._run_fault_control(
            lambda fd: _emitter_command(fd, emitted),
            expected,
            CheckpointBarrier.COMMIT_AFTER_FILE_FSYNC,
            timeout_seconds=30.0,
        )


def test_parent_never_signals_a_publisher_that_exited_after_its_target_event(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from shardlift.checkpoint_faults import encode_fault_event

    target = _event(CheckpointBarrier.COMMIT_AFTER_FILE_FSYNC)
    script = """
import socket
import sys
endpoint = socket.socket(fileno=int(sys.argv[1]))
endpoint.send(bytes.fromhex(sys.argv[2]))
endpoint.close()
"""

    def command(control_fd: int) -> tuple[str, ...]:
        return (
            sys.executable,
            "-B",
            "-c",
            script,
            str(control_fd),
            encode_fault_event(target).hex(),
        )

    receive_event = supervisor_module._receive_event

    def receive_after_child_exit(
        endpoint: socket.socket,
        *,
        deadline: float,
    ) -> tuple[bytes, CheckpointFaultEvent]:
        packet, event = receive_event(endpoint, deadline=deadline)
        time.sleep(0.1)
        return packet, event

    kill_attempted = False

    def forbidden_kill(pid: int, requested_signal: int) -> None:
        del pid, requested_signal
        nonlocal kill_attempted
        kill_attempted = True
        raise AssertionError("an exited child PID must never be signalled")

    monkeypatch.setattr(supervisor_module, "_receive_event", receive_after_child_exit)
    monkeypatch.setattr(os, "kill", forbidden_kill)

    with pytest.raises(DemoSupervisorProtocolError, match="not the live direct child"):
        supervisor_module._run_fault_control(
            command,
            (target,),
            CheckpointBarrier.COMMIT_AFTER_FILE_FSYNC,
            timeout_seconds=5.0,
        )

    assert not kill_attempted


def test_publication_config_binding_rejects_changed_candidate_identity(tmp_path: Path) -> None:
    publication = _publication()
    config = _publisher_config(tmp_path, publication)

    supervisor_module._validate_publication_config(publication, config)
    object.__setattr__(config, "expected_candidate_commit_sha256", "f" * 64)
    with pytest.raises(DemoSupervisorValidationError, match="does not bind"):
        supervisor_module._validate_publication_config(publication, config)


@pytest.mark.parametrize("value", [True, 0, float("inf"), 61])
def test_fault_control_timeout_is_bounded(value: object) -> None:
    events = (_event(CheckpointBarrier.COMMIT_AFTER_FILE_FSYNC),)
    with pytest.raises(DemoSupervisorValidationError, match="timeout_seconds"):
        supervisor_module._run_fault_control(
            lambda fd: _emitter_command(fd, events),
            events,
            CheckpointBarrier.COMMIT_AFTER_FILE_FSYNC,
            timeout_seconds=value,  # type: ignore[arg-type]
        )


def test_fault_control_rejects_duplicate_or_missing_target() -> None:
    target = _event(CheckpointBarrier.COMMIT_AFTER_FILE_FSYNC)
    for events in ((), (target, target), (_event(CheckpointBarrier.COMMIT_MID_WRITE),)):

        def command(
            descriptor: int,
            emitted: tuple[CheckpointFaultEvent, ...] = events,
        ) -> tuple[str, ...]:
            return _emitter_command(descriptor, emitted)

        with pytest.raises(DemoSupervisorValidationError):
            supervisor_module._run_fault_control(
                command,
                events,
                CheckpointBarrier.COMMIT_AFTER_FILE_FSYNC,
                timeout_seconds=1.0,
            )


def test_command_factory_must_be_callable() -> None:
    events = (_event(CheckpointBarrier.COMMIT_AFTER_FILE_FSYNC),)
    with pytest.raises(DemoSupervisorValidationError, match="callable"):
        supervisor_module._run_fault_control(
            None,  # type: ignore[arg-type]
            events,
            CheckpointBarrier.COMMIT_AFTER_FILE_FSYNC,
            timeout_seconds=1.0,
        )


def test_publication_fault_events_rejects_wrong_or_tampered_types() -> None:
    with pytest.raises(DemoSupervisorValidationError, match="exact Prepared"):
        publication_fault_events(object())  # type: ignore[arg-type]

    publication = _publication()
    object.__setattr__(publication.plan, "objects", (object(),))
    with pytest.raises(DemoSupervisorValidationError, match="cannot form"):
        publication_fault_events(publication)


def test_publication_candidate_requires_a_non_genesis_parent() -> None:
    publication = _publication()
    parentless = PreparedCheckpointPublication(
        plan=publication.plan,
        expected_parent=ExpectedParent(commit_sha256=None, manifest_sha256=None),
    )

    with pytest.raises(DemoSupervisorValidationError, match="one exact parent"):
        supervisor_module._publication_commit(parentless)


def test_publication_config_requires_its_exact_type() -> None:
    with pytest.raises(DemoSupervisorValidationError, match="exact type"):
        supervisor_module._validate_publication_config(
            _publication(),
            object(),  # type: ignore[arg-type]
        )


@pytest.mark.parametrize("field", ["dataset_sha256", "config_sha256"])
def test_publication_config_binds_dataset_and_training_config_identity(
    tmp_path: Path,
    field: str,
) -> None:
    publication = _publication()
    config = _publisher_config(tmp_path, publication)
    original = cast(str, getattr(config, field))
    replacement = "f" * 64 if original != "f" * 64 else "e" * 64
    object.__setattr__(config, field, replacement)

    with pytest.raises(DemoSupervisorValidationError, match="does not bind"):
        supervisor_module._validate_publication_config(publication, config)


@pytest.mark.parametrize(("field", "value"), [("generation", 2), ("global_step", 3)])
def test_publication_config_enforces_the_fixed_candidate_position(
    tmp_path: Path,
    field: str,
    value: int,
) -> None:
    publication = _publication()
    if field == "generation":
        object.__setattr__(publication.plan.manifest, field, value)
    else:
        expectations = make_expectations()
        parent = make_candidate(
            expectations,
            generation=0,
            cursor=expectations.ledger.next_cursor(expectations.ledger.initial_cursor()),
        )
        step_two = expectations.ledger.next_cursor(parent.manifest.data_cursor.cursor)
        candidate = make_candidate(
            expectations,
            generation=1,
            cursor=expectations.ledger.next_cursor(step_two),
            parent=parent,
        )
        publication = PreparedCheckpointPublication(
            plan=CheckpointWritePlan(manifest=candidate.manifest, objects=candidate.objects),
            expected_parent=ExpectedParent(
                commit_sha256=commit_sha256(parent.commit),
                manifest_sha256=manifest_sha256(parent.manifest),
            ),
        )
    config = _publisher_config(tmp_path, publication)

    with pytest.raises(DemoSupervisorValidationError, match="generation-one"):
        supervisor_module._validate_publication_config(publication, config)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("rank", True),
        ("rank", 1),
        ("pid", True),
        ("pid", 0),
        ("running", 0),
        ("running", True),
        ("returncode", True),
        ("returncode", 0),
        ("stderr", bytearray()),
        ("stderr", b"unexpected"),
        ("stderr_bytes_seen", True),
        ("stderr_bytes_seen", 1),
        ("stderr_truncated", 0),
        ("stderr_truncated", True),
        ("stderr_complete", 1),
        ("stderr_complete", False),
        ("stderr_drain_error", 1),
        ("stderr_drain_error", "read failed"),
    ],
)
def test_crash_evidence_rejects_incomplete_exit_status(field: str, value: object) -> None:
    status = replace(_worker_status(), **{field: value})  # type: ignore[arg-type]

    with pytest.raises(DemoSupervisorValidationError, match="exit evidence"):
        replace(_crash_evidence(), status=status)


def test_crash_evidence_requires_exact_evidence_and_status_types() -> None:
    class DerivedEvidence(PublisherCrashEvidence):
        pass

    valid = _crash_evidence()
    with pytest.raises(DemoSupervisorValidationError, match="evidence must use"):
        DerivedEvidence(
            status=valid.status,
            transcript=valid.transcript,
            acknowledged_events=valid.acknowledged_events,
            target_barrier=valid.target_barrier,
            reaped=valid.reaped,
            control_closed=valid.control_closed,
        )
    with pytest.raises(DemoSupervisorValidationError, match="status must use"):
        replace(valid, status=object())  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("transcript", [], "exact tuple"),
        ("transcript", (), "exact tuple"),
        ("transcript", (object(),), "exact tuple"),
        ("target_barrier", "COMMIT_AFTER_FILE_FSYNC", "unsupported"),
        ("target_barrier", CheckpointBarrier.COMMIT_MID_WRITE, "unsupported"),
        (
            "transcript",
            (_event(CheckpointBarrier.COMMIT_AFTER_RENAME),),
            "does not end",
        ),
        ("acknowledged_events", True, "ACK boundary"),
        ("acknowledged_events", 1, "ACK boundary"),
        ("reaped", False, "cleanup proof"),
        ("control_closed", False, "cleanup proof"),
    ],
)
def test_crash_evidence_rejects_inconsistent_structure(
    field: str,
    value: object,
    message: str,
) -> None:
    with pytest.raises(DemoSupervisorValidationError, match=message):
        replace(_crash_evidence(), **{field: value})  # type: ignore[arg-type]


def test_receive_event_rejects_an_expired_deadline() -> None:
    with pytest.raises(DemoSupervisorProtocolError, match="transcript timed out"):
        supervisor_module._receive_event(
            _socket_probe(_SocketProbe()), deadline=time.monotonic() - 1.0
        )


@pytest.mark.parametrize(
    ("error", "message"),
    [(TimeoutError(), "timed out"), (OSError(), "receive failed")],
)
def test_receive_event_normalizes_socket_errors(
    error: BaseException,
    message: str,
) -> None:
    probe = _SocketProbe(recv_error=error)
    with pytest.raises(DemoSupervisorProtocolError, match=message):
        supervisor_module._receive_event(_socket_probe(probe), deadline=time.monotonic() + 1.0)
    assert probe.timeouts


@pytest.mark.parametrize(
    ("result", "message"),
    [
        ((b"", [], 0, None), "closed before"),
        ((b"x", [(1, 1, b"x")], 0, None), "packet boundary"),
        ((b"x", [], getattr(socket, "MSG_TRUNC", 1), None), "packet boundary"),
        (
            (b"x" * (FAULT_EVENT_MAX_BYTES + 1), [], 0, None),
            "packet boundary",
        ),
        ((b"not-json", [], 0, None), "invalid fault event"),
    ],
)
def test_receive_event_rejects_noncanonical_packet_boundaries(
    result: tuple[bytes, list[tuple[int, int, bytes]], int, object],
    message: str,
) -> None:
    with pytest.raises(DemoSupervisorProtocolError, match=message):
        supervisor_module._receive_event(
            _socket_probe(_SocketProbe(recv_result=result)),
            deadline=time.monotonic() + 1.0,
        )


def test_acknowledgement_rejects_an_internal_digest_size_change(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class ShortDigest:
        def digest(self) -> bytes:
            return b"short"

    monkeypatch.setattr(hashlib, "sha256", lambda packet: ShortDigest())
    with pytest.raises(DemoSupervisorProtocolError, match="internal acknowledgement"):
        supervisor_module._acknowledge(_socket_probe(_SocketProbe()), b"event")


@pytest.mark.parametrize(
    ("probe", "message"),
    [
        (_SocketProbe(send_error=OSError()), "acknowledgement failed"),
        (_SocketProbe(send_result=1), "not one complete packet"),
    ],
)
def test_acknowledgement_normalizes_send_failures(
    probe: _SocketProbe,
    message: str,
) -> None:
    with pytest.raises(DemoSupervisorProtocolError, match=message):
        supervisor_module._acknowledge(_socket_probe(probe), b"event")


def test_control_eof_rejects_an_expired_deadline() -> None:
    with pytest.raises(DemoSupervisorProtocolError, match="EOF timed out"):
        supervisor_module._require_control_eof(
            _socket_probe(_SocketProbe()), deadline=time.monotonic() - 1.0
        )


@pytest.mark.parametrize(
    ("probe", "message"),
    [
        (_SocketProbe(recv_error=TimeoutError()), "EOF timed out"),
        (_SocketProbe(recv_error=OSError()), "EOF check failed"),
        (_SocketProbe(recv_result=(b"x", [], 0, None)), "exact EOF"),
        (
            _SocketProbe(recv_result=(b"", [(1, 1, b"x")], 0, None)),
            "exact EOF",
        ),
        (
            _SocketProbe(recv_result=(b"", [], getattr(socket, "MSG_CTRUNC", 1), None)),
            "exact EOF",
        ),
    ],
)
def test_control_eof_normalizes_socket_and_boundary_failures(
    probe: _SocketProbe,
    message: str,
) -> None:
    with pytest.raises(DemoSupervisorProtocolError, match=message):
        supervisor_module._require_control_eof(
            _socket_probe(probe), deadline=time.monotonic() + 1.0
        )


def test_reap_proof_rejects_a_still_waitable_pid(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(os, "waitpid", lambda pid, options: (pid, 0))
    assert not supervisor_module._prove_reaped(123)


@pytest.mark.parametrize("events", [[], (object(),)])
def test_fault_control_requires_an_exact_event_tuple(events: object) -> None:
    with pytest.raises(DemoSupervisorValidationError, match="expected_events"):
        supervisor_module._run_fault_control(
            lambda fd: _emitter_command(fd, ()),
            events,  # type: ignore[arg-type]
            CheckpointBarrier.COMMIT_AFTER_FILE_FSYNC,
            timeout_seconds=1.0,
        )


@pytest.mark.parametrize(
    "target",
    [CheckpointBarrier.COMMIT_MID_WRITE, "COMMIT_AFTER_FILE_FSYNC"],
)
def test_fault_control_rejects_an_unsupported_target(target: object) -> None:
    event = _event(CheckpointBarrier.COMMIT_AFTER_FILE_FSYNC)
    with pytest.raises(DemoSupervisorValidationError, match="unsupported"):
        supervisor_module._run_fault_control(
            lambda fd: _emitter_command(fd, (event,)),
            (event,),
            target,  # type: ignore[arg-type]
            timeout_seconds=1.0,
        )


def test_fault_control_cleans_descriptors_when_command_construction_fails() -> None:
    target = _event(CheckpointBarrier.COMMIT_AFTER_FILE_FSYNC)

    def command(control_fd: int) -> tuple[str, ...]:
        del control_fd
        raise RuntimeError("command construction failed")

    with pytest.raises(RuntimeError, match="construction failed"):
        supervisor_module._run_fault_control(
            command,
            (target,),
            target.barrier,
            timeout_seconds=1.0,
        )


def test_fault_control_rejects_child_eof_before_target() -> None:
    target = _event(CheckpointBarrier.COMMIT_AFTER_FILE_FSYNC)
    with pytest.raises(DemoSupervisorProtocolError, match="closed before"):
        supervisor_module._run_fault_control(
            lambda fd: _emitter_command(fd, ()),
            (target,),
            target.barrier,
            timeout_seconds=5.0,
        )


def test_fault_control_normalizes_sigkill_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = _event(CheckpointBarrier.COMMIT_AFTER_FILE_FSYNC)

    def fail_kill(pid: int, requested_signal: int) -> None:
        del pid, requested_signal
        raise OSError("signal failed")

    monkeypatch.setattr(os, "kill", fail_kill)
    with pytest.raises(DemoSupervisorProtocolError, match="could not SIGKILL"):
        supervisor_module._run_fault_control(
            lambda fd: _emitter_command(fd, (target,)),
            (target,),
            target.barrier,
            timeout_seconds=5.0,
        )


def test_fault_control_enforces_its_reap_deadline(monkeypatch: pytest.MonkeyPatch) -> None:
    target = _event(CheckpointBarrier.COMMIT_AFTER_FILE_FSYNC)
    ticks = iter((100.0, 100.0, 102.0))
    monkeypatch.setattr(
        supervisor_module,
        "time",
        SimpleNamespace(monotonic=lambda: next(ticks)),
    )

    with pytest.raises(DemoSupervisorProtocolError, match="reap timed out"):
        supervisor_module._run_fault_control(
            lambda fd: _emitter_command(fd, (target,)),
            (target,),
            target.barrier,
            timeout_seconds=1.0,
        )


def test_fault_control_rejects_status_changes_during_cleanup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = _event(CheckpointBarrier.COMMIT_AFTER_FILE_FSYNC)
    original_close = WorkerProcessSet.close

    def changed_close(self: WorkerProcessSet) -> tuple[WorkerStatus, ...]:
        original_close(self)
        return ()

    monkeypatch.setattr(WorkerProcessSet, "close", changed_close)
    with pytest.raises(DemoSupervisorProtocolError, match="status changed"):
        supervisor_module._run_fault_control(
            lambda fd: _emitter_command(fd, (target,)),
            (target,),
            target.barrier,
            timeout_seconds=5.0,
        )


def test_fault_control_rejects_a_missing_reap_proof(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = _event(CheckpointBarrier.COMMIT_AFTER_FILE_FSYNC)
    monkeypatch.setattr(supervisor_module, "_prove_reaped", lambda pid: False)

    with pytest.raises(DemoSupervisorValidationError, match="cleanup proof"):
        supervisor_module._run_fault_control(
            lambda fd: _emitter_command(fd, (target,)),
            (target,),
            target.barrier,
            timeout_seconds=5.0,
        )


def test_fault_control_preserves_primary_error_when_abort_also_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    expected = _event(CheckpointBarrier.COMMIT_AFTER_FILE_FSYNC)
    emitted = _event(CheckpointBarrier.COMMIT_MID_WRITE)
    original_abort = WorkerProcessSet.abort

    def failing_abort(self: WorkerProcessSet) -> tuple[WorkerStatus, ...]:
        original_abort(self)
        raise RuntimeError("secondary cleanup failure")

    monkeypatch.setattr(WorkerProcessSet, "abort", failing_abort)
    with pytest.raises(DemoSupervisorProtocolError, match="differs") as captured:
        supervisor_module._run_fault_control(
            lambda fd: _emitter_command(fd, (emitted,)),
            (expected,),
            expected.barrier,
            timeout_seconds=5.0,
        )
    assert captured.value.__notes__ == ["publisher cleanup also reported RuntimeError"]


def test_public_kill_wrapper_binds_argv_events_and_barrier(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    publication = _publication()
    config = _publisher_config(tmp_path, publication)
    executable = tmp_path / "python"
    expected_argv = (str(executable), "publisher")
    evidence = _crash_evidence(CheckpointBarrier.COMMIT_AFTER_RENAME)
    observed: dict[str, object] = {}

    def fake_publisher_argv(
        received_config: DemoPublisherConfig,
        control_fd: int,
        *,
        executable: str | os.PathLike[str],
    ) -> tuple[str, ...]:
        observed["publisher"] = (received_config, control_fd, executable)
        return expected_argv

    def fake_run(
        command_factory: Callable[[int], Sequence[str]],
        expected_events: tuple[CheckpointFaultEvent, ...],
        target_barrier: CheckpointBarrier,
        *,
        timeout_seconds: float,
    ) -> PublisherCrashEvidence:
        observed["run"] = (
            tuple(command_factory(37)),
            expected_events,
            target_barrier,
            timeout_seconds,
        )
        return evidence

    monkeypatch.setattr(supervisor_module, "publisher_argv", fake_publisher_argv)
    monkeypatch.setattr(supervisor_module, "_run_fault_control", fake_run)

    result = supervisor_module.kill_checkpoint_publisher(
        publication,
        config,
        DemoCrashBarrier.COMMIT_AFTER_RENAME,
        timeout_seconds=7.0,
        executable=executable,
    )

    assert result is evidence
    assert observed["publisher"] == (config, 37, executable)
    argv, events, target, timeout = cast(
        tuple[tuple[str, ...], tuple[CheckpointFaultEvent, ...], CheckpointBarrier, float],
        observed["run"],
    )
    assert argv == expected_argv
    assert len(events) == 348
    assert target is CheckpointBarrier.COMMIT_AFTER_RENAME
    assert timeout == 7.0


def test_public_kill_wrapper_requires_an_exact_demo_barrier(tmp_path: Path) -> None:
    publication = _publication()
    config = _publisher_config(tmp_path, publication)

    with pytest.raises(DemoSupervisorValidationError, match="exact DemoCrashBarrier"):
        supervisor_module.kill_checkpoint_publisher(
            publication,
            config,
            CheckpointBarrier.COMMIT_AFTER_RENAME,  # type: ignore[arg-type]
            timeout_seconds=1.0,
        )
