from __future__ import annotations

import copy
import errno
import hashlib
import os
import pickle
import socket
import subprocess
import sys
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import pytest

import shardlift.checkpoint_faults as checkpoint_faults
from shardlift.canonical import CanonicalJSONError, JSONValue, encode_canonical_json
from shardlift.checkpoint_faults import (
    FAULT_ACK_BYTES,
    FAULT_EVENT_MAX_BYTES,
    FAULT_EVENT_MAX_INTEGER,
    FAULT_EVENT_SCHEMA,
    MAX_FAULT_TIMEOUT_SECONDS,
    CheckpointBarrier,
    CheckpointFaultControl,
    CheckpointFaultEmitter,
    CheckpointFaultEvent,
    CheckpointFaultLifecycleError,
    CheckpointFaultOperationError,
    CheckpointFaultProtocolError,
    CheckpointFaultSchemaError,
    CheckpointFaultTimeoutError,
    decode_fault_event,
    encode_fault_event,
)

_BARRIER_NAMES = (
    "STAGING_CREATED",
    "OBJECT_MID_WRITE",
    "OBJECT_AFTER_FILE_FSYNC",
    "OBJECT_AFTER_INSTALL",
    "OBJECT_AFTER_DIRECTORY_FSYNC",
    "MANIFEST_AFTER_FILE_FSYNC",
    "MANIFEST_AFTER_RENAME",
    "MANIFEST_AFTER_DIRECTORY_FSYNC",
    "COMMIT_MID_WRITE",
    "COMMIT_AFTER_FILE_FSYNC",
    "COMMIT_AFTER_RENAME",
    "COMMIT_AFTER_DIRECTORY_FSYNC",
    "LATEST_MID_WRITE",
    "LATEST_AFTER_FILE_FSYNC",
    "LATEST_AFTER_RENAME",
    "LATEST_AFTER_DIRECTORY_FSYNC",
)


def _plain_event(*, generation: int = 7, occurrence: int = 2) -> CheckpointFaultEvent:
    return CheckpointFaultEvent(
        barrier=CheckpointBarrier.STAGING_CREATED,
        generation=generation,
        occurrence=occurrence,
    )


def _object_event(
    *,
    barrier: CheckpointBarrier = CheckpointBarrier.OBJECT_MID_WRITE,
    generation: int = 9,
    occurrence: int = 3,
    ordinal: int = 4,
    object_kind: str = "first_moment",
) -> CheckpointFaultEvent:
    return CheckpointFaultEvent(
        barrier=barrier,
        generation=generation,
        occurrence=occurrence,
        ordinal=ordinal,
        object_kind=cast(Any, object_kind),
    )


def _event_document(**updates: JSONValue) -> dict[str, JSONValue]:
    document: dict[str, JSONValue] = {
        "schema": FAULT_EVENT_SCHEMA,
        "barrier": "STAGING_CREATED",
        "generation": 7,
        "occurrence": 2,
        "ordinal": None,
        "object_kind": None,
    }
    document.update(updates)
    return document


def _encoded_document(**updates: JSONValue) -> bytes:
    return encode_canonical_json(_event_document(**updates))


def _control_pair(
    *, timeout_seconds: float = 0.5
) -> tuple[CheckpointFaultControl, socket.socket, int]:
    writer, peer = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
    writer_fd = writer.detach()
    return (
        CheckpointFaultControl(writer_fd, timeout_seconds=timeout_seconds),
        peer,
        writer_fd,
    )


def _assert_fd_closed(file_descriptor: int) -> None:
    with pytest.raises(OSError) as captured:
        os.fstat(file_descriptor)
    assert captured.value.errno == errno.EBADF


class _FakeSocket:
    def __init__(
        self,
        *,
        send_result: int | BaseException | None = None,
        receive_results: list[
            tuple[bytes, list[tuple[int, int, bytes]], int, object] | BaseException
        ]
        | None = None,
        settimeout_error: OSError | None = None,
        close_error: BaseException | None = None,
    ) -> None:
        self.send_result = send_result
        self.receive_results = [] if receive_results is None else receive_results
        self.settimeout_error = settimeout_error
        self.close_error = close_error
        self.timeout_values: list[float] = []
        self.sent_packets: list[bytes] = []
        self.closed = False

    def settimeout(self, value: float) -> None:
        self.timeout_values.append(value)
        if self.settimeout_error is not None:
            raise self.settimeout_error

    def send(self, packet: bytes, flags: int = 0) -> int:
        del flags
        self.sent_packets.append(packet)
        if isinstance(self.send_result, BaseException):
            raise self.send_result
        return len(packet) if self.send_result is None else self.send_result

    def recvmsg(
        self,
        buffer_size: int,
        ancillary_buffer_size: int = 0,
        flags: int = 0,
    ) -> tuple[bytes, list[tuple[int, int, bytes]], int, object]:
        del buffer_size, ancillary_buffer_size, flags
        if not self.receive_results:
            raise AssertionError("unexpected fake recvmsg call")
        result = self.receive_results.pop(0)
        if isinstance(result, BaseException):
            raise result
        return result

    def close(self) -> None:
        self.closed = True
        if self.close_error is not None:
            raise self.close_error

    def fileno(self) -> int:
        return 123


def _replace_control_socket(
    control: CheckpointFaultControl,
    fake: _FakeSocket,
) -> None:
    control._socket.close()
    control._socket = cast(socket.socket, fake)


def test_barrier_enum_is_the_exact_rfc_15_6_set() -> None:
    assert tuple(member.name for member in CheckpointBarrier) == _BARRIER_NAMES
    assert tuple(member.value for member in CheckpointBarrier) == _BARRIER_NAMES
    assert len(CheckpointBarrier) == 16


@pytest.mark.parametrize(
    "barrier",
    [
        CheckpointBarrier.OBJECT_MID_WRITE,
        CheckpointBarrier.OBJECT_AFTER_FILE_FSYNC,
        CheckpointBarrier.OBJECT_AFTER_INSTALL,
        CheckpointBarrier.OBJECT_AFTER_DIRECTORY_FSYNC,
    ],
)
@pytest.mark.parametrize("object_kind", ["parameter", "first_moment", "second_moment"])
def test_every_object_barrier_accepts_both_object_coordinates(
    barrier: CheckpointBarrier,
    object_kind: str,
) -> None:
    event = _object_event(barrier=barrier, object_kind=object_kind)
    assert event.ordinal == 4
    assert event.object_kind == object_kind


@pytest.mark.parametrize(
    "barrier",
    [barrier for barrier in CheckpointBarrier if not barrier.name.startswith("OBJECT_")],
)
def test_non_object_barriers_require_both_object_coordinates_to_be_null(
    barrier: CheckpointBarrier,
) -> None:
    event = CheckpointFaultEvent(barrier=barrier, generation=0, occurrence=0)
    assert event.ordinal is None
    assert event.object_kind is None


def test_event_is_frozen_and_rejects_subclasses() -> None:
    event = _plain_event()
    with pytest.raises((AttributeError, TypeError)):
        event.generation = 8  # type: ignore[misc]

    class DerivedEvent(CheckpointFaultEvent):
        pass

    with pytest.raises(CheckpointFaultSchemaError, match="exact CheckpointFaultEvent"):
        DerivedEvent(
            barrier=CheckpointBarrier.STAGING_CREATED,
            generation=0,
            occurrence=0,
        )


def test_event_rejects_non_exact_barrier_and_plain_integer_violations() -> None:
    with pytest.raises(CheckpointFaultSchemaError, match="exact CheckpointBarrier"):
        CheckpointFaultEvent(
            barrier=cast(CheckpointBarrier, "STAGING_CREATED"),
            generation=0,
            occurrence=0,
        )
    for generation in (True, -1, FAULT_EVENT_MAX_INTEGER + 1):
        with pytest.raises(CheckpointFaultSchemaError, match="generation"):
            CheckpointFaultEvent(
                barrier=CheckpointBarrier.STAGING_CREATED,
                generation=generation,
                occurrence=0,
            )
    for occurrence in (False, -1, FAULT_EVENT_MAX_INTEGER + 1):
        with pytest.raises(CheckpointFaultSchemaError, match="occurrence"):
            CheckpointFaultEvent(
                barrier=CheckpointBarrier.STAGING_CREATED,
                generation=0,
                occurrence=occurrence,
            )


def test_event_rejects_partial_or_misplaced_object_coordinates() -> None:
    invalid: list[tuple[CheckpointBarrier, int | None, object]] = [
        (CheckpointBarrier.OBJECT_AFTER_INSTALL, 1, None),
        (CheckpointBarrier.OBJECT_AFTER_INSTALL, None, "parameter"),
        (CheckpointBarrier.STAGING_CREATED, 1, "parameter"),
        (CheckpointBarrier.STAGING_CREATED, 1, None),
        (CheckpointBarrier.STAGING_CREATED, None, "parameter"),
    ]
    for barrier, ordinal, object_kind in invalid:
        with pytest.raises(CheckpointFaultSchemaError, match="both be non-null"):
            CheckpointFaultEvent(
                barrier=barrier,
                generation=0,
                occurrence=0,
                ordinal=ordinal,
                object_kind=cast(Any, object_kind),
            )


@pytest.mark.parametrize("ordinal", [True, -1, FAULT_EVENT_MAX_INTEGER + 1])
def test_object_event_rejects_invalid_ordinal(ordinal: int) -> None:
    with pytest.raises(CheckpointFaultSchemaError, match="ordinal"):
        CheckpointFaultEvent(
            barrier=CheckpointBarrier.OBJECT_MID_WRITE,
            generation=0,
            occurrence=0,
            ordinal=ordinal,
            object_kind="parameter",
        )


@pytest.mark.parametrize("object_kind", ["weights", "Parameter", b"parameter"])
def test_object_event_rejects_unknown_or_non_exact_kind(object_kind: object) -> None:
    with pytest.raises(CheckpointFaultSchemaError, match="object_kind"):
        CheckpointFaultEvent(
            barrier=CheckpointBarrier.OBJECT_MID_WRITE,
            generation=0,
            occurrence=0,
            ordinal=0,
            object_kind=cast(Any, object_kind),
        )


def test_fault_event_canonical_wire_bytes_and_boundary_round_trip() -> None:
    event = _plain_event(generation=7, occurrence=2)
    packet = encode_fault_event(event)
    assert packet == (
        b'{"barrier":"STAGING_CREATED","generation":7,"object_kind":null,'
        b'"occurrence":2,"ordinal":null,'
        b'"schema":"shardlift.checkpoint.fault-event.v1"}'
    )
    assert len(packet) <= FAULT_EVENT_MAX_BYTES
    assert decode_fault_event(packet) == event

    maximum = _object_event(
        generation=FAULT_EVENT_MAX_INTEGER,
        occurrence=FAULT_EVENT_MAX_INTEGER,
        ordinal=FAULT_EVENT_MAX_INTEGER,
        object_kind="second_moment",
    )
    assert decode_fault_event(encode_fault_event(maximum)) == maximum


def test_encoder_revalidates_tampered_frozen_event_and_exact_type() -> None:
    event = _plain_event()
    object.__setattr__(event, "generation", -1)
    with pytest.raises(CheckpointFaultSchemaError, match="generation"):
        encode_fault_event(event)
    with pytest.raises(CheckpointFaultSchemaError, match="exact"):
        encode_fault_event(cast(CheckpointFaultEvent, object()))


def test_encoder_normalizes_canonical_serializer_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_encoder(*_args: object, **_kwargs: object) -> bytes:
        raise CanonicalJSONError("injected encoder failure")

    monkeypatch.setattr(checkpoint_faults, "encode_canonical_json", fail_encoder)
    with pytest.raises(CheckpointFaultSchemaError, match="encoded canonically"):
        encode_fault_event(_plain_event())


@pytest.mark.parametrize("packet", [bytearray(b"{}"), b"", b"x" * 2_049])
def test_decoder_rejects_wrong_wire_type_empty_and_cap_plus_one(packet: object) -> None:
    with pytest.raises(CheckpointFaultSchemaError, match=r"bytes|budget"):
        decode_fault_event(cast(bytes, packet))


@pytest.mark.parametrize(
    "packet",
    [
        b"not-json",
        b" " + _encoded_document(),
        encode_canonical_json([]),
    ],
)
def test_decoder_rejects_invalid_noncanonical_and_non_object_json(packet: bytes) -> None:
    with pytest.raises(CheckpointFaultSchemaError, match=r"canonical JSON|object"):
        decode_fault_event(packet)


def test_decoder_requires_the_exact_closed_field_set() -> None:
    missing = _event_document()
    del missing["ordinal"]
    extra = _event_document(extra=None)
    for document in (missing, extra):
        with pytest.raises(CheckpointFaultSchemaError, match=r"exactly|canonical"):
            decode_fault_event(encode_canonical_json(document))


@pytest.mark.parametrize("schema", ["v2", 1])
def test_decoder_rejects_wrong_schema(schema: JSONValue) -> None:
    with pytest.raises(CheckpointFaultSchemaError, match="schema"):
        decode_fault_event(_encoded_document(schema=schema))


@pytest.mark.parametrize("barrier", ["UNKNOWN", 1])
def test_decoder_rejects_unknown_or_non_string_barrier(barrier: JSONValue) -> None:
    with pytest.raises(CheckpointFaultSchemaError, match="barrier"):
        decode_fault_event(_encoded_document(barrier=barrier))


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("generation", True),
        ("generation", -1),
        ("generation", FAULT_EVENT_MAX_INTEGER + 1),
        ("occurrence", 1.5),
        ("occurrence", -1),
        ("ordinal", True),
    ],
)
def test_decoder_rejects_non_plain_or_out_of_range_integers(
    field: str,
    value: JSONValue,
) -> None:
    document = _event_document()
    document[field] = value
    with pytest.raises(CheckpointFaultSchemaError, match=field):
        decode_fault_event(encode_canonical_json(document))


@pytest.mark.parametrize("kind", ["unknown", 7])
def test_decoder_rejects_invalid_object_kind(kind: JSONValue) -> None:
    with pytest.raises(CheckpointFaultSchemaError, match="object_kind"):
        decode_fault_event(_encoded_document(object_kind=kind))


def test_decoder_rejects_semantically_misplaced_coordinates() -> None:
    with pytest.raises(CheckpointFaultSchemaError, match="both be non-null"):
        decode_fault_event(_encoded_document(ordinal=0, object_kind="parameter"))
    with pytest.raises(CheckpointFaultSchemaError, match="both be non-null"):
        decode_fault_event(_encoded_document(ordinal=0, object_kind=None))
    with pytest.raises(CheckpointFaultSchemaError, match="both be non-null"):
        decode_fault_event(_encoded_document(ordinal=None, object_kind="parameter"))
    with pytest.raises(CheckpointFaultSchemaError, match="both be non-null"):
        decode_fault_event(
            _encoded_document(
                barrier="OBJECT_AFTER_INSTALL",
                ordinal=None,
                object_kind=None,
            )
        )


def test_decoder_normalizes_canonical_parser_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail_decoder(*_args: object, **_kwargs: object) -> JSONValue:
        raise CanonicalJSONError("injected decoder failure")

    monkeypatch.setattr(checkpoint_faults, "decode_canonical_json", fail_decoder)
    with pytest.raises(CheckpointFaultSchemaError, match="canonical JSON"):
        decode_fault_event(_encoded_document())


def test_emitter_assigns_independent_zero_based_monotonic_occurrences() -> None:
    observed: list[CheckpointFaultEvent] = []
    emitter = CheckpointFaultEmitter(observed.append)
    identities = [
        (CheckpointBarrier.STAGING_CREATED, 3, None, None),
        (CheckpointBarrier.STAGING_CREATED, 3, None, None),
        (CheckpointBarrier.STAGING_CREATED, 4, None, None),
        (CheckpointBarrier.COMMIT_AFTER_RENAME, 3, None, None),
        (CheckpointBarrier.OBJECT_MID_WRITE, 3, 0, "parameter"),
        (CheckpointBarrier.OBJECT_MID_WRITE, 3, 1, "parameter"),
        (CheckpointBarrier.OBJECT_MID_WRITE, 3, 0, "first_moment"),
        (CheckpointBarrier.OBJECT_MID_WRITE, 3, 0, "parameter"),
    ]
    emitted = [
        emitter.emit(
            barrier,
            generation,
            ordinal=ordinal,
            object_kind=cast(Any, object_kind),
        )
        for barrier, generation, ordinal, object_kind in identities
    ]
    assert [event.occurrence for event in emitted] == [0, 1, 0, 0, 0, 0, 0, 1]
    assert observed == emitted


def test_emitter_without_callback_returns_valid_event() -> None:
    event = CheckpointFaultEmitter().emit(CheckpointBarrier.LATEST_AFTER_RENAME, 11)
    assert event == CheckpointFaultEvent(
        barrier=CheckpointBarrier.LATEST_AFTER_RENAME,
        generation=11,
        occurrence=0,
    )


def test_emitter_rejects_non_callable_callback_and_invalid_key() -> None:
    with pytest.raises(TypeError, match="callable"):
        CheckpointFaultEmitter(cast(Any, 1))
    emitter = CheckpointFaultEmitter()
    with pytest.raises(CheckpointFaultSchemaError):
        emitter.emit(cast(CheckpointBarrier, "STAGING_CREATED"), 0)
    assert emitter._counters == {}


def test_emitter_consumes_occurrence_before_callback_failure() -> None:
    calls = 0

    def callback(event: CheckpointFaultEvent) -> None:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("injected callback failure")
        assert event.occurrence == 1

    emitter = CheckpointFaultEmitter(callback)
    with pytest.raises(RuntimeError, match="callback failure"):
        emitter.emit(CheckpointBarrier.MANIFEST_AFTER_RENAME, 2)
    second = emitter.emit(CheckpointBarrier.MANIFEST_AFTER_RENAME, 2)
    assert second.occurrence == 1


def test_emitter_rejects_callback_continuation_in_fork_child() -> None:
    parent_pid = os.getpid()
    read_fd, write_fd = os.pipe()
    child_pid = -1

    def fork_once(_event: CheckpointFaultEvent) -> None:
        nonlocal child_pid
        child_pid = os.fork()

    emitter = CheckpointFaultEmitter(fork_once)
    try:
        try:
            event = emitter.emit(CheckpointBarrier.STAGING_CREATED, 0)
        except CheckpointFaultLifecycleError:
            if os.getpid() == parent_pid:
                raise
            os.close(read_fd)
            os.write(write_fd, b"fork-rejected")
            os.close(write_fd)
            os._exit(0)
        assert os.getpid() == parent_pid
        assert event.occurrence == 0
        assert child_pid > 0
        os.close(write_fd)
        assert os.read(read_fd, 64) == b"fork-rejected"
        waited_pid, status = os.waitpid(child_pid, 0)
        assert waited_pid == child_pid
        assert os.waitstatus_to_exitcode(status) == 0
    finally:
        for descriptor in (read_fd, write_fd):
            try:
                os.close(descriptor)
            except OSError:
                pass


def test_emitter_pid_fence_fails_before_mutating_counters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    emitter = CheckpointFaultEmitter()
    parent_pid = os.getpid()
    monkeypatch.setattr(os, "getpid", lambda: parent_pid + 1)

    with pytest.raises(CheckpointFaultLifecycleError, match="after fork"):
        emitter.emit(CheckpointBarrier.STAGING_CREATED, 0)

    assert emitter._counters == {}


def test_emitter_fails_closed_when_one_counter_is_exhausted() -> None:
    emitter = CheckpointFaultEmitter()
    key = (CheckpointBarrier.STAGING_CREATED, 0, None, None)
    emitter._counters[key] = FAULT_EVENT_MAX_INTEGER + 1
    with pytest.raises(CheckpointFaultSchemaError, match="exhausted"):
        emitter.emit(CheckpointBarrier.STAGING_CREATED, 0)


def test_emitter_serializes_concurrent_callback_order() -> None:
    observed: list[int] = []
    emitter = CheckpointFaultEmitter(lambda event: observed.append(event.occurrence))
    threads = [
        threading.Thread(
            target=emitter.emit,
            args=(CheckpointBarrier.COMMIT_AFTER_RENAME, 5),
        )
        for _ in range(24)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=1.0)
        assert not thread.is_alive()
    assert observed == list(range(24))


def test_control_adopts_exact_seqpacket_fd_without_dup_and_closes_it() -> None:
    control, peer, adopted_fd = _control_pair(timeout_seconds=1)
    try:
        assert control.fileno() == adopted_fd
        assert control.timeout_seconds == 1.0
        control.close()
        assert control.closed is True
        _assert_fd_closed(adopted_fd)
        control.close()
    finally:
        peer.close()


def test_control_adoption_clears_inherited_exec_flag() -> None:
    writer, peer = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
    adopted_fd = writer.detach()
    os.set_inheritable(adopted_fd, True)
    control: CheckpointFaultControl | None = None
    try:
        control = CheckpointFaultControl.adopt(adopted_fd, timeout_seconds=1)
        assert control.fileno() == adopted_fd
        assert os.get_inheritable(adopted_fd) is False
    finally:
        if control is not None:
            control.close()
        else:
            try:
                os.close(adopted_fd)
            except OSError:
                pass
        peer.close()


def test_control_adoption_fails_closed_when_cloexec_cannot_be_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    read_fd, write_fd = os.pipe()

    class BrokenAdoptionSocket:
        family = socket.AF_UNIX

        def getsockopt(self, _level: int, _option: int) -> int:
            return socket.SOCK_SEQPACKET

        def getpeername(self) -> str:
            return "peer"

        def set_inheritable(self, _inheritable: bool) -> None:
            raise OSError(errno.EIO, "injected CLOEXEC failure")

        def close(self) -> None:
            os.close(read_fd)

    broken = BrokenAdoptionSocket()
    monkeypatch.setattr(socket, "socket", lambda *args, **kwargs: cast(Any, broken))
    try:
        with pytest.raises(CheckpointFaultOperationError, match="non-inheritable") as captured:
            CheckpointFaultControl(read_fd)
        assert captured.value.error_number == errno.EIO
        _assert_fd_closed(read_fd)
    finally:
        os.close(write_fd)


def test_control_at_fork_closes_child_endpoint_without_touching_parent() -> None:
    control, peer, adopted_fd = _control_pair(timeout_seconds=1)
    read_fd, write_fd = os.pipe()
    child_pid = os.fork()
    if child_pid == 0:
        os.close(read_fd)
        try:
            _assert_fd_closed(adopted_fd)
            assert control.closed is True
            os.write(write_fd, b"closed")
        except BaseException:
            os.write(write_fd, b"failed")
        finally:
            os.close(write_fd)
        os._exit(0)
    try:
        os.close(write_fd)
        assert os.read(read_fd, 64) == b"closed"
        waited_pid, status = os.waitpid(child_pid, 0)
        assert waited_pid == child_pid
        assert os.waitstatus_to_exitcode(status) == 0
        assert control.closed is False
        assert control.fileno() == adopted_fd
    finally:
        os.close(read_fd)
        control.close()
        peer.close()


def test_control_fork_guard_retries_async_acquisition_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    interruption = KeyboardInterrupt("injected guard interruption")

    class InterruptingGuard:
        def __init__(self) -> None:
            self.acquire_calls = 0
            self.release_calls = 0

        def acquire(self) -> bool:
            self.acquire_calls += 1
            if self.acquire_calls == 1:
                raise interruption
            return True

        def release(self) -> None:
            self.release_calls += 1

    guard = InterruptingGuard()
    monkeypatch.setattr(checkpoint_faults, "_CONTROL_FORK_GUARD", cast(Any, guard))

    assert checkpoint_faults._acquire_control_fork_guard() is interruption
    checkpoint_faults._release_control_fork_guard()
    assert guard.acquire_calls == 2
    assert guard.release_calls == 1


def test_control_constructor_closes_fd_after_delayed_guard_interruption(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    read_fd, write_fd = os.pipe()
    interruption = KeyboardInterrupt("injected delayed constructor interruption")
    monkeypatch.setattr(
        checkpoint_faults,
        "_acquire_control_fork_guard",
        lambda: interruption,
    )
    monkeypatch.setattr(checkpoint_faults, "_release_control_fork_guard", lambda: None)
    try:
        with pytest.raises(KeyboardInterrupt, match="delayed constructor"):
            CheckpointFaultControl(read_fd)
        _assert_fd_closed(read_fd)
    finally:
        os.close(write_fd)


def test_control_registration_failure_closes_adopted_endpoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    writer, peer = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
    adopted_fd = writer.detach()

    class RejectingRegistry:
        def add(self, _control: object) -> None:
            raise MemoryError("injected registry failure")

    monkeypatch.setattr(checkpoint_faults, "_LIVE_CONTROLS", cast(Any, RejectingRegistry()))
    try:
        with pytest.raises(MemoryError, match="registry failure"):
            CheckpointFaultControl(adopted_fd)
        _assert_fd_closed(adopted_fd)
    finally:
        peer.close()


def test_control_close_preserves_delayed_guard_interruption(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    control, peer, adopted_fd = _control_pair()
    interruption = KeyboardInterrupt("injected delayed close interruption")
    monkeypatch.setattr(
        checkpoint_faults,
        "_acquire_control_fork_guard",
        lambda: interruption,
    )
    monkeypatch.setattr(checkpoint_faults, "_release_control_fork_guard", lambda: None)
    try:
        with pytest.raises(KeyboardInterrupt, match="delayed close"):
            control.close()
        assert control.closed is True
        _assert_fd_closed(adopted_fd)
    finally:
        peer.close()


def test_control_explicit_inherited_close_uses_guarded_fallback() -> None:
    control, peer, adopted_fd = _control_pair()
    control._pid += 1
    try:
        control.close()
        assert control.closed is True
        _assert_fd_closed(adopted_fd)
    finally:
        peer.close()


def test_control_child_hook_closes_every_registered_endpoint() -> None:
    first, first_peer, first_fd = _control_pair()
    second, second_peer, second_fd = _control_pair()
    checkpoint_faults._prepare_control_fork()
    checkpoint_faults._finish_control_fork_in_child()
    try:
        assert first.closed is True
        assert second.closed is True
        _assert_fd_closed(first_fd)
        _assert_fd_closed(second_fd)
        assert not tuple(checkpoint_faults._LIVE_CONTROLS)
    finally:
        first_peer.close()
        second_peer.close()


def test_control_finalizer_closes_registered_endpoint() -> None:
    control, peer, adopted_fd = _control_pair()
    try:
        control.__del__()
        assert control.closed is True
        _assert_fd_closed(adopted_fd)
    finally:
        peer.close()


def test_control_adopt_factory_uses_exact_class() -> None:
    writer, peer = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
    fd = writer.detach()
    control = CheckpointFaultControl.adopt(fd, timeout_seconds=1)
    try:
        assert control.fileno() == fd
    finally:
        control.close()
        peer.close()

    class DerivedControl(CheckpointFaultControl):
        pass

    with pytest.raises(CheckpointFaultLifecycleError, match="exact"):
        DerivedControl.adopt(0)


@pytest.mark.parametrize(
    "timeout",
    [True, 0, -1, float("nan"), float("inf"), MAX_FAULT_TIMEOUT_SECONDS + 0.1, "1"],
)
def test_control_rejects_invalid_timeout_before_adopting_fd(timeout: object) -> None:
    writer, peer = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
    try:
        writer_fd = writer.fileno()
        with pytest.raises(ValueError, match="timeout_seconds"):
            CheckpointFaultControl(writer_fd, timeout_seconds=cast(float, timeout))
        assert os.fstat(writer_fd)
    finally:
        writer.close()
        peer.close()


@pytest.mark.parametrize("file_descriptor", [True, -1, 1 << 31, "4"])
def test_control_rejects_noncanonical_file_descriptor(file_descriptor: object) -> None:
    with pytest.raises(CheckpointFaultLifecycleError, match="fd"):
        CheckpointFaultControl(cast(int, file_descriptor))


def test_control_adoption_failure_is_typed_and_closes_raw_fd() -> None:
    read_fd, write_fd = os.pipe()
    try:
        with pytest.raises(CheckpointFaultOperationError) as captured:
            CheckpointFaultControl(read_fd)
        assert captured.value.error_number in (errno.ENOTSOCK, errno.EINVAL)
        _assert_fd_closed(read_fd)
    finally:
        os.close(write_fd)


def test_control_preserves_constructor_error_when_raw_close_also_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_adoption(*_args: object, **_kwargs: object) -> socket.socket:
        raise OSError(errno.ENOTSOCK, "injected adoption failure")

    def fail_close(_file_descriptor: int) -> None:
        raise OSError(errno.EBADF, "injected raw close failure")

    monkeypatch.setattr(socket, "socket", fail_adoption)
    monkeypatch.setattr(os, "close", fail_close)
    with pytest.raises(CheckpointFaultOperationError) as captured:
        CheckpointFaultControl(123)
    assert captured.value.error_number == errno.ENOTSOCK


def test_control_preserves_socket_inspection_error_when_cleanup_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    read_fd, write_fd = os.pipe()

    class BrokenAdoptionSocket:
        family = socket.AF_UNIX

        def getsockopt(self, _level: int, _option: int) -> int:
            raise OSError(errno.EIO, "injected socket inspection failure")

        def close(self) -> None:
            os.close(read_fd)
            raise KeyboardInterrupt("injected constructor cleanup failure")

    broken = BrokenAdoptionSocket()
    monkeypatch.setattr(socket, "socket", lambda *args, **kwargs: cast(Any, broken))
    try:
        with pytest.raises(CheckpointFaultOperationError, match="inspect") as captured:
            CheckpointFaultControl(read_fd)
        assert captured.value.error_number == errno.EIO
        _assert_fd_closed(read_fd)
    finally:
        os.close(write_fd)


def test_control_rejects_wrong_family_and_socket_type_and_closes_each_fd() -> None:
    inet = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    inet_fd = inet.detach()
    with pytest.raises(CheckpointFaultLifecycleError, match="AF_UNIX"):
        CheckpointFaultControl(inet_fd)
    _assert_fd_closed(inet_fd)

    stream, stream_peer = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    stream_fd = stream.detach()
    try:
        with pytest.raises(CheckpointFaultLifecycleError, match="SOCK_SEQPACKET"):
            CheckpointFaultControl(stream_fd)
        _assert_fd_closed(stream_fd)
    finally:
        stream_peer.close()


def test_control_rejects_unconnected_seqpacket_endpoint_and_closes_it() -> None:
    endpoint = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
    endpoint_fd = endpoint.detach()
    with pytest.raises(CheckpointFaultOperationError, match="connected") as captured:
        CheckpointFaultControl(endpoint_fd)
    assert captured.value.error_number == errno.ENOTCONN
    _assert_fd_closed(endpoint_fd)


@pytest.mark.parametrize(
    "copier",
    [copy.copy, copy.deepcopy, pickle.dumps],
    ids=["copy", "deepcopy", "pickle"],
)
def test_control_cannot_be_copied_or_pickled(copier: Callable[[object], object]) -> None:
    control, peer, _fd = _control_pair()
    try:
        with pytest.raises(TypeError):
            copier(control)
        assert control.closed is False
    finally:
        control.close()
        peer.close()


def test_control_rejects_direct_reduce_protocols() -> None:
    control, peer, _fd = _control_pair()
    try:
        with pytest.raises(TypeError):
            control.__reduce__()
        with pytest.raises(TypeError):
            control.__reduce_ex__(5)
    finally:
        control.close()
        peer.close()


def test_control_rejects_closed_and_simulated_postfork_use(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    control, peer, fd = _control_pair()
    parent_pid = os.getpid()
    monkeypatch.setattr(os, "getpid", lambda: parent_pid + 1)
    try:
        with pytest.raises(CheckpointFaultLifecycleError, match="after fork"):
            control.fileno()
        with pytest.raises(CheckpointFaultLifecycleError, match="after fork"):
            _ = control.timeout_seconds
        with pytest.raises(CheckpointFaultLifecycleError, match="after fork"):
            control.emit(_plain_event())
        control.close()
        assert control.closed is True
        _assert_fd_closed(fd)
        with pytest.raises(CheckpointFaultLifecycleError, match="closed"):
            control.fileno()
    finally:
        peer.close()


def test_control_context_enter_requires_live_capability() -> None:
    control, peer, _fd = _control_pair()
    control.close()
    try:
        with pytest.raises(CheckpointFaultLifecycleError, match="closed"):
            control.__enter__()
    finally:
        peer.close()


def test_real_seqpacket_exchange_sends_one_exact_packet_and_accepts_digest() -> None:
    control, peer, fd = _control_pair(timeout_seconds=1)
    event = _object_event()
    observed: list[bytes] = []
    failures: list[BaseException] = []

    def acknowledge() -> None:
        try:
            packet = peer.recv(FAULT_EVENT_MAX_BYTES + 1)
            observed.append(packet)
            peer.send(hashlib.sha256(packet).digest())
        except BaseException as error:
            failures.append(error)

    thread = threading.Thread(target=acknowledge)
    thread.start()
    try:
        with control as entered:
            assert entered is control
            control.emit(event)
        thread.join(timeout=1)
        assert not thread.is_alive()
        assert failures == []
        assert observed == [encode_fault_event(event)]
        assert decode_fault_event(observed[0]) == event
        assert control.closed is True
        _assert_fd_closed(fd)
    finally:
        if not control.closed:
            control.close()
        peer.close()


def test_emitter_and_control_support_multiple_ordered_handshakes() -> None:
    control, peer, _fd = _control_pair(timeout_seconds=1)
    observed: list[CheckpointFaultEvent] = []
    failures: list[BaseException] = []

    def acknowledge_all() -> None:
        try:
            for _ in range(3):
                packet = peer.recv(FAULT_EVENT_MAX_BYTES + 1)
                observed.append(decode_fault_event(packet))
                peer.send(hashlib.sha256(packet).digest())
        except BaseException as error:
            failures.append(error)

    thread = threading.Thread(target=acknowledge_all)
    thread.start()
    try:
        emitter = CheckpointFaultEmitter(control)
        assert [
            emitter.emit(CheckpointBarrier.MANIFEST_AFTER_RENAME, 4).occurrence for _ in range(3)
        ] == [0, 1, 2]
        thread.join(timeout=1)
        assert not thread.is_alive()
        assert failures == []
        assert [event.occurrence for event in observed] == [0, 1, 2]
    finally:
        control.close()
        peer.close()


def test_control_send_alias_and_call_protocol() -> None:
    control, peer, _fd = _control_pair()
    first = _plain_event(occurrence=0)
    second = _plain_event(occurrence=1)
    failures: list[BaseException] = []

    def acknowledge_all() -> None:
        try:
            for _ in range(2):
                packet = peer.recv(FAULT_EVENT_MAX_BYTES + 1)
                peer.send(hashlib.sha256(packet).digest())
        except BaseException as error:
            failures.append(error)

    thread = threading.Thread(target=acknowledge_all)
    thread.start()
    try:
        control.send(first)
        control(second)
        thread.join(timeout=1)
        assert not thread.is_alive()
        assert failures == []
    finally:
        control.close()
        peer.close()


@pytest.mark.parametrize(
    ("acknowledgement", "pattern"),
    [
        (b"x" * (FAULT_ACK_BYTES - 1), "exactly one raw 32-byte"),
        (b"x" * (FAULT_ACK_BYTES + 1), "exactly one raw 32-byte"),
        (b"x" * (FAULT_ACK_BYTES + 100), "truncated"),
        (b"x" * FAULT_ACK_BYTES, "digest is wrong"),
        (b"", "EOF"),
    ],
)
def test_real_control_rejects_malformed_ack_packets(
    acknowledgement: bytes,
    pattern: str,
) -> None:
    control, peer, fd = _control_pair()
    event = _plain_event()
    if acknowledgement:
        peer.send(acknowledgement)
    else:
        peer.shutdown(socket.SHUT_WR)
    try:
        with pytest.raises(CheckpointFaultProtocolError, match=pattern):
            control.emit(event)
        assert control.closed is True
        _assert_fd_closed(fd)
    finally:
        peer.close()


def test_real_control_rejects_extra_queued_packet_after_valid_ack() -> None:
    control, peer, fd = _control_pair()
    event = _plain_event()
    packet = encode_fault_event(event)
    peer.send(hashlib.sha256(packet).digest())
    peer.send(b"extra")
    try:
        with pytest.raises(CheckpointFaultProtocolError, match="extra packet"):
            control.emit(event)
        assert control.closed is True
        _assert_fd_closed(fd)
    finally:
        peer.close()


def test_real_control_rejects_eof_after_event_instead_of_release() -> None:
    control, peer, fd = _control_pair()

    def receive_then_close() -> None:
        peer.recv(FAULT_EVENT_MAX_BYTES + 1)
        peer.shutdown(socket.SHUT_WR)

    thread = threading.Thread(target=receive_then_close)
    thread.start()
    try:
        with pytest.raises(CheckpointFaultProtocolError, match="EOF"):
            control.emit(_plain_event())
        thread.join(timeout=1)
        assert not thread.is_alive()
        assert control.closed is True
        _assert_fd_closed(fd)
    finally:
        peer.close()


def test_real_control_timeout_is_typed_finite_and_terminal() -> None:
    control, peer, fd = _control_pair(timeout_seconds=0.02)
    try:
        with pytest.raises(CheckpointFaultTimeoutError, match="timed out"):
            control.emit(_plain_event())
        assert control.closed is True
        _assert_fd_closed(fd)
    finally:
        peer.close()


def test_real_control_peer_close_is_typed_os_error_and_terminal() -> None:
    control, peer, fd = _control_pair()
    peer.close()
    with pytest.raises(CheckpointFaultOperationError) as captured:
        control.emit(_plain_event())
    assert captured.value.error_number in (errno.EPIPE, errno.ECONNRESET)
    assert control.closed is True
    _assert_fd_closed(fd)


def test_control_deadline_can_expire_before_first_socket_operation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    control, peer, fd = _control_pair(timeout_seconds=0.5)
    instants = iter((10.0, 11.0))
    monkeypatch.setattr(checkpoint_faults, "_monotonic", lambda: next(instants))
    try:
        with pytest.raises(CheckpointFaultTimeoutError, match="deadline expired"):
            control.emit(_plain_event())
        assert control.closed is True
        _assert_fd_closed(fd)
    finally:
        peer.close()


@pytest.mark.parametrize(
    ("send_result", "error_type", "pattern"),
    [
        (1, CheckpointFaultProtocolError, "one complete packet"),
        (TimeoutError("injected timeout"), CheckpointFaultTimeoutError, "timed out sending"),
        (OSError(errno.EIO, "injected send failure"), CheckpointFaultOperationError, "cannot send"),
    ],
)
def test_control_normalizes_short_timeout_and_os_send_failures(
    send_result: int | BaseException,
    error_type: type[BaseException],
    pattern: str,
) -> None:
    control, peer, _fd = _control_pair()
    fake = _FakeSocket(send_result=send_result)
    _replace_control_socket(control, fake)
    try:
        with pytest.raises(error_type, match=pattern) as captured:
            control.emit(_plain_event())
        assert control.closed is True
        assert fake.closed is True
        if error_type is CheckpointFaultOperationError:
            assert cast(CheckpointFaultOperationError, captured.value).error_number == errno.EIO
    finally:
        peer.close()


def test_control_normalizes_settimeout_failure() -> None:
    control, peer, _fd = _control_pair()
    fake = _FakeSocket(settimeout_error=OSError(errno.EBADF, "injected timeout failure"))
    _replace_control_socket(control, fake)
    try:
        with pytest.raises(CheckpointFaultOperationError, match="set") as captured:
            control.emit(_plain_event())
        assert captured.value.error_number == errno.EBADF
        assert control.closed is True
    finally:
        peer.close()


@pytest.mark.parametrize(
    ("receive_result", "error_type", "pattern"),
    [
        (TimeoutError("injected timeout"), CheckpointFaultTimeoutError, "waiting"),
        (OSError(errno.EIO, "injected receive failure"), CheckpointFaultOperationError, "receive"),
        (
            (b"x" * FAULT_ACK_BYTES, [(1, 2, b"x")], 0, None),
            CheckpointFaultProtocolError,
            "truncated",
        ),
        (
            (b"x" * FAULT_ACK_BYTES, [], getattr(socket, "MSG_TRUNC", 0), None),
            CheckpointFaultProtocolError,
            "truncated",
        ),
    ],
)
def test_control_normalizes_receive_failures(
    receive_result: tuple[bytes, list[tuple[int, int, bytes]], int, object] | BaseException,
    error_type: type[BaseException],
    pattern: str,
) -> None:
    control, peer, _fd = _control_pair()
    fake = _FakeSocket(receive_results=[receive_result])
    _replace_control_socket(control, fake)
    try:
        with pytest.raises(error_type, match=pattern) as captured:
            control.emit(_plain_event())
        if isinstance(receive_result, OSError) and not isinstance(receive_result, TimeoutError):
            assert cast(CheckpointFaultOperationError, captured.value).error_number == errno.EIO
        assert control.closed is True
    finally:
        peer.close()


def test_control_accepts_nonblocking_eagain_as_no_extra_packet() -> None:
    event = _plain_event()
    packet = encode_fault_event(event)
    control, peer, _fd = _control_pair()
    fake = _FakeSocket(
        receive_results=[
            (hashlib.sha256(packet).digest(), [], 0, None),
            OSError(errno.EAGAIN, "no extra packet"),
        ]
    )
    _replace_control_socket(control, fake)
    try:
        control.emit(event)
        assert control.closed is False
        assert fake.sent_packets == [packet]
    finally:
        control.close()
        peer.close()


def test_control_accepts_plain_eagain_os_error_as_no_extra_packet() -> None:
    class PlainEagain(OSError):
        pass

    event = _plain_event()
    packet = encode_fault_event(event)
    control, peer, _fd = _control_pair()
    fake = _FakeSocket(
        receive_results=[
            (hashlib.sha256(packet).digest(), [], 0, None),
            PlainEagain(errno.EAGAIN, "no extra packet"),
        ]
    )
    _replace_control_socket(control, fake)
    try:
        control.emit(event)
        assert control.closed is False
    finally:
        control.close()
        peer.close()


def test_control_normalizes_unexpected_extra_peek_os_error() -> None:
    event = _plain_event()
    packet = encode_fault_event(event)
    control, peer, _fd = _control_pair()
    fake = _FakeSocket(
        receive_results=[
            (hashlib.sha256(packet).digest(), [], 0, None),
            OSError(errno.EIO, "injected peek failure"),
        ]
    )
    _replace_control_socket(control, fake)
    try:
        with pytest.raises(CheckpointFaultOperationError, match="boundary") as captured:
            control.emit(event)
        assert captured.value.error_number == errno.EIO
        assert control.closed is True
    finally:
        peer.close()


def test_control_direct_close_failure_is_typed_and_terminal() -> None:
    control, peer, _fd = _control_pair()
    fake = _FakeSocket(close_error=OSError(errno.EIO, "injected close failure"))
    _replace_control_socket(control, fake)
    try:
        with pytest.raises(CheckpointFaultOperationError, match="close") as captured:
            control.close()
        assert captured.value.error_number == errno.EIO
        assert control.closed is True
        control.close()
    finally:
        peer.close()


def test_control_clean_context_surfaces_close_failure() -> None:
    control, peer, _fd = _control_pair()
    fake = _FakeSocket(close_error=OSError(errno.EROFS, "injected close failure"))
    _replace_control_socket(control, fake)
    try:
        with pytest.raises(CheckpointFaultOperationError) as captured:
            with control:
                pass
        assert captured.value.error_number == errno.EROFS
        assert control.closed is True
    finally:
        peer.close()


def test_control_exception_context_preserves_primary_over_close_failure() -> None:
    control, peer, _fd = _control_pair()
    fake = _FakeSocket(close_error=OSError(errno.EIO, "injected close failure"))
    _replace_control_socket(control, fake)
    primary = RuntimeError("primary body failure")
    try:
        with pytest.raises(RuntimeError, match="primary body failure") as captured:
            with control:
                raise primary
        assert captured.value is primary
        assert control.closed is True
        assert fake.closed is True
    finally:
        peer.close()


def test_control_exception_context_is_noop_after_explicit_close() -> None:
    control, peer, _fd = _control_pair()
    primary = RuntimeError("primary after close")
    try:
        with pytest.raises(RuntimeError, match="primary after close") as captured:
            with control:
                control.close()
                raise primary
        assert captured.value is primary
    finally:
        peer.close()


def test_control_destructor_suppresses_close_failure_and_partial_instance() -> None:
    partial = object.__new__(CheckpointFaultControl)
    partial.__del__()

    control, peer, _fd = _control_pair()
    fake = _FakeSocket(close_error=OSError(errno.EIO, "injected finalizer failure"))
    _replace_control_socket(control, fake)
    try:
        control.__del__()
        assert control.closed is True
        assert fake.closed is True
    finally:
        peer.close()

    control, peer, _fd = _control_pair()
    interrupting = _FakeSocket(close_error=KeyboardInterrupt("injected finalizer interrupt"))
    _replace_control_socket(control, interrupting)
    try:
        control.__del__()
        assert control.closed is True
        assert interrupting.closed is True
    finally:
        peer.close()


def test_control_internal_terminal_close_is_idempotent() -> None:
    control, peer, _fd = _control_pair()
    try:
        control.close()
        control._close_locked(suppress_errors=False)
        assert control.closed is True
    finally:
        peer.close()


def test_checkpoint_fault_module_imports_without_site_packages_or_torch() -> None:
    repository = Path(__file__).resolve().parents[1]
    environment = os.environ.copy()
    environment["PYTHONPATH"] = os.fspath(repository / "src")
    completed = subprocess.run(
        [
            sys.executable,
            "-S",
            "-c",
            (
                "import sys; import shardlift.checkpoint_faults as f; "
                "assert len(f.CheckpointBarrier) == 16; assert 'torch' not in sys.modules"
            ),
        ],
        cwd=repository,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
        timeout=5,
    )
    assert completed.returncode == 0, completed.stderr
