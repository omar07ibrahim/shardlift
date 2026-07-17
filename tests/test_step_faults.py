from __future__ import annotations

import array
import copy
import errno
import hashlib
import os
import pickle
import socket
import threading
from collections.abc import Callable
from typing import Any, cast

import pytest

import shardlift.step_faults as step_faults
from shardlift.canonical import (
    CanonicalJSONError,
    JSONValue,
    decode_canonical_json,
    encode_canonical_json,
)
from shardlift.state_roots import MAX_STEP
from shardlift.step_faults import (
    MAX_STEP_FAULT_TIMEOUT_SECONDS,
    STEP_FAULT_ACK_BYTES,
    STEP_FAULT_EVENT_MAX_BYTES,
    STEP_FAULT_EVENT_MAX_INTEGER,
    STEP_FAULT_EVENT_SCHEMA,
    STEP_FAULT_MAX_WORLD_SIZE,
    StepFaultBarrier,
    StepFaultControl,
    StepFaultEmitter,
    StepFaultEvent,
    StepFaultLifecycleError,
    StepFaultOperationError,
    StepFaultProtocolError,
    StepFaultRole,
    StepFaultSchemaError,
    StepFaultTimeoutError,
    decode_step_fault_event,
    encode_step_fault_event,
)

RUN_ID = "a" * 64
SESSION_ID = "b" * 32
TARGET_ROOT = "c" * 64


def _event(
    barrier: StepFaultBarrier = StepFaultBarrier.WORKER_BEFORE_LOCAL_COMMIT,
    *,
    prior_step: int = 7,
    world_size: int = 4,
    rank: int | None = None,
    pid: int | None = None,
    occurrence: int = 0,
    acknowledged_ranks: tuple[int, ...] | None = None,
) -> StepFaultEvent:
    worker = barrier in (
        StepFaultBarrier.WORKER_BEFORE_LOCAL_COMMIT,
        StepFaultBarrier.WORKER_AFTER_LOCAL_COMMIT_BEFORE_ACK,
    )
    if rank is None and worker:
        rank = 1
    if acknowledged_ranks is None:
        acknowledged_ranks = (
            (0, 1) if barrier is StepFaultBarrier.COORDINATOR_AFTER_COMMIT_ACKS else ()
        )
    return StepFaultEvent(
        barrier=barrier,
        run_id=RUN_ID,
        session_id=SESSION_ID,
        membership_epoch=3,
        world_size=world_size,
        role=StepFaultRole.WORKER if worker else StepFaultRole.COORDINATOR,
        rank=rank,
        pid=os.getpid() if pid is None else pid,
        prior_step=prior_step,
        target_step=prior_step + 1,
        committed_step=(
            prior_step + 1
            if barrier is StepFaultBarrier.WORKER_AFTER_LOCAL_COMMIT_BEFORE_ACK
            else prior_step
        ),
        target_state_root=(
            None
            if barrier is StepFaultBarrier.COORDINATOR_AFTER_ALL_GRADIENT_READY
            else TARGET_ROOT
        ),
        acknowledged_ranks=acknowledged_ranks,
        occurrence=occurrence,
    )


def _document(**updates: JSONValue) -> dict[str, JSONValue]:
    event = _event()
    document: dict[str, JSONValue] = {
        "acknowledged_ranks": [],
        "barrier": event.barrier.value,
        "committed_step": event.committed_step,
        "membership_epoch": event.membership_epoch,
        "occurrence": event.occurrence,
        "pid": event.pid,
        "prior_step": event.prior_step,
        "rank": event.rank,
        "role": event.role.value,
        "run_id": event.run_id,
        "schema": STEP_FAULT_EVENT_SCHEMA,
        "session_id": event.session_id,
        "target_state_root": event.target_state_root,
        "target_step": event.target_step,
        "world_size": event.world_size,
    }
    document.update(updates)
    return document


def _encoded_document(**updates: JSONValue) -> bytes:
    return encode_canonical_json(_document(**updates))


def _control_pair(*, timeout_seconds: float = 0.5) -> tuple[StepFaultControl, socket.socket, int]:
    child, parent = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
    child_fd = child.detach()
    return StepFaultControl.adopt(child_fd, timeout_seconds=timeout_seconds), parent, child_fd


def _assert_fd_closed(file_descriptor: int) -> None:
    with pytest.raises(OSError) as captured:
        os.fstat(file_descriptor)
    assert captured.value.errno == errno.EBADF


class _FakeSocket:
    def __init__(
        self,
        *,
        send_result: int | BaseException | None = None,
        send_results: list[int | BaseException] | None = None,
        receive_results: list[
            tuple[bytes, list[tuple[int, int, bytes]], int, object] | BaseException
        ]
        | None = None,
        settimeout_error: OSError | None = None,
        close_error: BaseException | None = None,
    ) -> None:
        self.send_result = send_result
        self.send_results = [] if send_results is None else send_results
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
        result = self.send_results.pop(0) if self.send_results else self.send_result
        if isinstance(result, BaseException):
            raise result
        return len(packet) if result is None else result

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


def _replace_socket(control: StepFaultControl, fake: _FakeSocket) -> None:
    control._socket.close()
    control._socket = cast(socket.socket, fake)


def test_enums_are_closed_and_exact() -> None:
    assert tuple(StepFaultBarrier) == (
        StepFaultBarrier.WORKER_BEFORE_LOCAL_COMMIT,
        StepFaultBarrier.WORKER_AFTER_LOCAL_COMMIT_BEFORE_ACK,
        StepFaultBarrier.COORDINATOR_AFTER_ALL_GRADIENT_READY,
        StepFaultBarrier.COORDINATOR_AFTER_COMMIT_ACKS,
    )
    assert tuple(member.value for member in StepFaultRole) == ("worker", "coordinator")


@pytest.mark.parametrize("barrier", list(StepFaultBarrier))
def test_every_barrier_round_trips_with_exact_canonical_bindings(
    barrier: StepFaultBarrier,
) -> None:
    event = _event(barrier)
    packet = encode_step_fault_event(event)
    assert len(packet) <= STEP_FAULT_EVENT_MAX_BYTES
    assert decode_step_fault_event(packet) == event
    decoded = cast(dict[str, JSONValue], decode_canonical_json(packet))
    assert set(decoded) == step_faults._EVENT_FIELDS
    assert decoded["run_id"] == RUN_ID
    assert decoded["session_id"] == SESSION_ID
    assert decoded["membership_epoch"] == 3
    assert decoded["world_size"] == 4
    assert decoded["pid"] == os.getpid()


def test_canonical_worker_event_has_stable_wire_bytes() -> None:
    event = _event(prior_step=0, rank=0, pid=1234)
    assert encode_step_fault_event(event) == (
        b'{"acknowledged_ranks":[],"barrier":"WORKER_BEFORE_LOCAL_COMMIT",'
        b'"committed_step":0,"membership_epoch":3,"occurrence":0,"pid":1234,'
        b'"prior_step":0,"rank":0,"role":"worker","run_id":"'
        + RUN_ID.encode()
        + b'","schema":"shardlift.step.fault-event.v1","session_id":"'
        + SESSION_ID.encode()
        + b'","target_state_root":"'
        + TARGET_ROOT.encode()
        + b'","target_step":1,"world_size":4}'
    )


def test_event_is_frozen_and_rejects_subclasses() -> None:
    event = _event()
    with pytest.raises((AttributeError, TypeError)):
        event.prior_step = 8  # type: ignore[misc]

    class Derived(StepFaultEvent):
        pass

    with pytest.raises(StepFaultSchemaError, match="exact StepFaultEvent"):
        Derived(**{field: getattr(event, field) for field in event.__dataclass_fields__})


@pytest.mark.parametrize(
    ("field", "value", "pattern"),
    [
        ("barrier", "WORKER_BEFORE_LOCAL_COMMIT", "barrier"),
        ("role", "worker", "role"),
        ("run_id", "A" * 64, "run_id"),
        ("run_id", "a" * 63, "run_id"),
        ("session_id", "b" * 31, "session_id"),
        ("session_id", b"b" * 32, "session_id"),
        ("membership_epoch", True, "membership_epoch"),
        ("membership_epoch", -1, "membership_epoch"),
        ("membership_epoch", STEP_FAULT_EVENT_MAX_INTEGER + 1, "membership_epoch"),
        ("world_size", 0, "world_size"),
        ("world_size", STEP_FAULT_MAX_WORLD_SIZE + 1, "world_size"),
        ("pid", 0, "pid"),
        ("pid", True, "pid"),
        ("pid", 1 << 31, "pid"),
        ("prior_step", -1, "prior_step"),
        ("prior_step", MAX_STEP, "prior_step"),
        ("target_step", 0, "target_step"),
        ("target_step", MAX_STEP + 1, "target_step"),
        ("committed_step", MAX_STEP + 1, "committed_step"),
        ("committed_step", False, "committed_step"),
        ("occurrence", -1, "occurrence"),
    ],
)
def test_event_rejects_invalid_exact_fields(field: str, value: object, pattern: str) -> None:
    event = _event()
    fields = {name: getattr(event, name) for name in event.__dataclass_fields__}
    fields[field] = value
    with pytest.raises(StepFaultSchemaError, match=pattern):
        StepFaultEvent(**cast(Any, fields))


def test_event_accepts_exact_max_step_while_uint64_identity_counters_remain_valid() -> None:
    event = StepFaultEvent(
        barrier=StepFaultBarrier.COORDINATOR_AFTER_ALL_GRADIENT_READY,
        run_id=RUN_ID,
        session_id=SESSION_ID,
        membership_epoch=STEP_FAULT_EVENT_MAX_INTEGER,
        world_size=1,
        role=StepFaultRole.COORDINATOR,
        rank=None,
        pid=1,
        prior_step=MAX_STEP - 1,
        target_step=MAX_STEP,
        committed_step=MAX_STEP - 1,
        target_state_root=None,
        acknowledged_ranks=(),
        occurrence=STEP_FAULT_EVENT_MAX_INTEGER,
    )
    assert decode_step_fault_event(encode_step_fault_event(event)) == event


def test_event_requires_exact_one_step_transition_and_phase_commit_step() -> None:
    event = _event()
    fields = {name: getattr(event, name) for name in event.__dataclass_fields__}
    fields["target_step"] = event.target_step + 1
    with pytest.raises(StepFaultSchemaError, match=r"prior_step \+ 1"):
        StepFaultEvent(**fields)
    fields["target_step"] = event.target_step
    fields["committed_step"] = event.target_step
    with pytest.raises(StepFaultSchemaError, match="committed_step"):
        StepFaultEvent(**fields)

    after = _event(StepFaultBarrier.WORKER_AFTER_LOCAL_COMMIT_BEFORE_ACK)
    fields = {name: getattr(after, name) for name in after.__dataclass_fields__}
    fields["committed_step"] = after.prior_step
    with pytest.raises(StepFaultSchemaError, match="committed_step"):
        StepFaultEvent(**fields)


@pytest.mark.parametrize(
    ("barrier", "role", "rank"),
    [
        (StepFaultBarrier.WORKER_BEFORE_LOCAL_COMMIT, StepFaultRole.COORDINATOR, None),
        (
            StepFaultBarrier.COORDINATOR_AFTER_ALL_GRADIENT_READY,
            StepFaultRole.WORKER,
            0,
        ),
    ],
)
def test_event_cross_binds_barrier_and_role(
    barrier: StepFaultBarrier,
    role: StepFaultRole,
    rank: int | None,
) -> None:
    event = _event(barrier)
    fields = {name: getattr(event, name) for name in event.__dataclass_fields__}
    fields.update(role=role, rank=rank)
    with pytest.raises(StepFaultSchemaError, match="same process kind"):
        StepFaultEvent(**fields)


def test_worker_rank_is_required_and_bounded_while_coordinator_rank_is_null() -> None:
    worker = _event()
    for rank in (None, -1, worker.world_size, True):
        fields = {name: getattr(worker, name) for name in worker.__dataclass_fields__}
        fields["rank"] = rank
        with pytest.raises(StepFaultSchemaError, match="rank"):
            StepFaultEvent(**fields)
    coordinator = _event(StepFaultBarrier.COORDINATOR_AFTER_ALL_GRADIENT_READY)
    fields = {name: getattr(coordinator, name) for name in coordinator.__dataclass_fields__}
    fields["rank"] = 0
    with pytest.raises(StepFaultSchemaError, match="rank must be null"):
        StepFaultEvent(**fields)


def test_target_state_root_is_null_only_before_state_assembly() -> None:
    gradient_ready = _event(StepFaultBarrier.COORDINATOR_AFTER_ALL_GRADIENT_READY)
    fields = {name: getattr(gradient_ready, name) for name in gradient_ready.__dataclass_fields__}
    fields["target_state_root"] = TARGET_ROOT
    with pytest.raises(StepFaultSchemaError, match="must be null"):
        StepFaultEvent(**fields)
    for root in (None, "C" * 64, "c" * 63, 7):
        worker = _event()
        fields = {name: getattr(worker, name) for name in worker.__dataclass_fields__}
        fields["target_state_root"] = root
        with pytest.raises(StepFaultSchemaError, match="target_state_root"):
            StepFaultEvent(**fields)


def test_acknowledged_ranks_are_exact_sorted_commit_ack_evidence() -> None:
    event = _event(StepFaultBarrier.COORDINATOR_AFTER_COMMIT_ACKS)
    assert event.acknowledged_ranks == (0, 1)
    for ranks in cast(
        tuple[object, ...],
        ([], (1, 0), (0, 0), (0, 4), (True,), (0, 1, 2, 3)),
    ):
        fields = {name: getattr(event, name) for name in event.__dataclass_fields__}
        fields["acknowledged_ranks"] = ranks
        with pytest.raises(StepFaultSchemaError, match=r"acknowledged_ranks|rank"):
            StepFaultEvent(**cast(Any, fields))
    fields = {name: getattr(event, name) for name in event.__dataclass_fields__}
    fields["acknowledged_ranks"] = ()
    with pytest.raises(StepFaultSchemaError, match="strict subset"):
        StepFaultEvent(**fields)

    worker = _event()
    fields = {name: getattr(worker, name) for name in worker.__dataclass_fields__}
    fields["acknowledged_ranks"] = (0,)
    with pytest.raises(StepFaultSchemaError, match="must be empty"):
        StepFaultEvent(**fields)


def test_full_commit_ack_set_is_rejected_by_constructor_and_codec() -> None:
    event = _event(
        StepFaultBarrier.COORDINATOR_AFTER_COMMIT_ACKS,
        acknowledged_ranks=(0, 1),
        world_size=3,
    )
    fields = {name: getattr(event, name) for name in event.__dataclass_fields__}
    fields["acknowledged_ranks"] = (0, 1, 2)
    with pytest.raises(StepFaultSchemaError, match="strict subset"):
        StepFaultEvent(**fields)

    with pytest.raises(StepFaultSchemaError, match="strict subset"):
        decode_step_fault_event(
            _encoded_document(
                acknowledged_ranks=[0, 1, 2],
                barrier="COORDINATOR_AFTER_COMMIT_ACKS",
                rank=None,
                role="coordinator",
                world_size=3,
            )
        )


def test_step_fields_reject_max_step_plus_one_in_constructor_and_codec() -> None:
    exact = _event(prior_step=MAX_STEP - 1)
    assert exact.target_step == MAX_STEP
    assert decode_step_fault_event(encode_step_fault_event(exact)) == exact

    for field, value in (
        ("prior_step", MAX_STEP),
        ("target_step", MAX_STEP + 1),
        ("committed_step", MAX_STEP + 1),
    ):
        fields = {name: getattr(exact, name) for name in exact.__dataclass_fields__}
        fields[field] = value
        with pytest.raises(StepFaultSchemaError, match=field):
            StepFaultEvent(**fields)
        with pytest.raises(StepFaultSchemaError, match=field):
            decode_step_fault_event(_encoded_document(**{field: value}))


def test_encoder_revalidates_tampered_instance_and_exact_type() -> None:
    event = _event()
    object.__setattr__(event, "prior_step", -1)
    with pytest.raises(StepFaultSchemaError, match="prior_step"):
        encode_step_fault_event(event)
    with pytest.raises(StepFaultSchemaError, match="exact"):
        encode_step_fault_event(cast(StepFaultEvent, object()))


def test_encoder_normalizes_canonical_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*_args: object, **_kwargs: object) -> bytes:
        raise CanonicalJSONError("injected")

    monkeypatch.setattr(step_faults, "encode_canonical_json", fail)
    with pytest.raises(StepFaultSchemaError, match="encoded canonically"):
        encode_step_fault_event(_event())


@pytest.mark.parametrize("packet", [bytearray(b"{}"), b""])
def test_decoder_rejects_wrong_type_and_empty_packet(packet: object) -> None:
    with pytest.raises(StepFaultSchemaError, match=r"bytes|budget"):
        decode_step_fault_event(cast(bytes, packet))


def test_decoder_checks_exact_cap_before_canonical_parsing() -> None:
    with pytest.raises(StepFaultSchemaError, match="canonical JSON"):
        decode_step_fault_event(b"x" * STEP_FAULT_EVENT_MAX_BYTES)
    with pytest.raises(StepFaultSchemaError, match="budget"):
        decode_step_fault_event(b"x" * (STEP_FAULT_EVENT_MAX_BYTES + 1))


@pytest.mark.parametrize(
    "packet",
    [b"not-json", b" " + _encoded_document(), encode_canonical_json([])],
)
def test_decoder_rejects_invalid_noncanonical_and_non_object_json(packet: bytes) -> None:
    with pytest.raises(StepFaultSchemaError, match=r"canonical JSON|object"):
        decode_step_fault_event(packet)


def test_decoder_requires_exact_closed_field_set_and_schema() -> None:
    missing = _document()
    del missing["rank"]
    extra = _document(extra=None)
    for document in (missing, extra):
        with pytest.raises(StepFaultSchemaError, match="exactly"):
            decode_step_fault_event(encode_canonical_json(document))
    for schema in ("shardlift.step.fault-event.v2", 1):
        with pytest.raises(StepFaultSchemaError, match="schema"):
            decode_step_fault_event(_encoded_document(schema=cast(JSONValue, schema)))


@pytest.mark.parametrize(
    ("field", "value", "pattern"),
    [
        ("barrier", "UNKNOWN", "barrier"),
        ("barrier", 1, "barrier"),
        ("role", "leader", "role"),
        ("role", 1, "role"),
        ("rank", True, "rank"),
        ("target_state_root", 1, "target_state_root"),
        ("run_id", "f" * 63, "run_id"),
        ("session_id", "f" * 33, "session_id"),
        ("pid", False, "pid"),
        ("prior_step", -1, "prior_step"),
    ],
)
def test_decoder_rejects_tampered_fields(field: str, value: JSONValue, pattern: str) -> None:
    with pytest.raises(StepFaultSchemaError, match=pattern):
        decode_step_fault_event(_encoded_document(**{field: value}))


def test_decoder_requires_acknowledged_ranks_array_and_semantics() -> None:
    with pytest.raises(StepFaultSchemaError, match="array"):
        decode_step_fault_event(_encoded_document(acknowledged_ranks=cast(Any, "0")))
    with pytest.raises(StepFaultSchemaError, match="acknowledged_ranks"):
        decode_step_fault_event(_encoded_document(acknowledged_ranks=[True]))
    with pytest.raises(StepFaultSchemaError, match="must be empty"):
        decode_step_fault_event(_encoded_document(acknowledged_ranks=[0]))


def test_decoder_normalizes_canonical_parser_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*_args: object, **_kwargs: object) -> JSONValue:
        raise CanonicalJSONError("injected")

    monkeypatch.setattr(step_faults, "decode_canonical_json", fail)
    with pytest.raises(StepFaultSchemaError, match="canonical JSON"):
        decode_step_fault_event(_encoded_document())


def _emitter(
    role: StepFaultRole = StepFaultRole.WORKER,
    *,
    callback: Callable[[StepFaultEvent], None] | None = None,
) -> StepFaultEmitter:
    return StepFaultEmitter(
        run_id=RUN_ID,
        session_id=SESSION_ID,
        membership_epoch=3,
        world_size=4,
        role=role,
        rank=1 if role is StepFaultRole.WORKER else None,
        callback=callback,
    )


def test_emitter_binds_actual_process_and_assigns_per_step_occurrences() -> None:
    observed: list[StepFaultEvent] = []
    emitter = _emitter(callback=observed.append)
    emitted = [
        emitter.emit(
            StepFaultBarrier.WORKER_BEFORE_LOCAL_COMMIT,
            prior_step=step,
            committed_step=step,
            target_state_root=TARGET_ROOT,
        )
        for step in (2, 2, 3, 2)
    ]
    assert [event.occurrence for event in emitted] == [0, 1, 0, 2]
    assert observed == emitted
    assert all(event.pid == os.getpid() for event in emitted)


def test_emitter_supports_coordinator_ack_barrier_and_no_callback() -> None:
    event = _emitter(StepFaultRole.COORDINATOR).emit(
        StepFaultBarrier.COORDINATOR_AFTER_COMMIT_ACKS,
        prior_step=8,
        committed_step=8,
        target_state_root=TARGET_ROOT,
        acknowledged_ranks=(0, 1, 2),
    )
    assert event.role is StepFaultRole.COORDINATOR
    assert event.rank is None
    assert event.target_step == 9


def test_emitter_rejects_invalid_configuration_callback_and_barrier() -> None:
    with pytest.raises(TypeError, match="callable"):
        _emitter(callback=cast(Any, 1))
    with pytest.raises(StepFaultSchemaError, match="role"):
        StepFaultEmitter(
            run_id=RUN_ID,
            session_id=SESSION_ID,
            membership_epoch=0,
            world_size=1,
            role=cast(StepFaultRole, "worker"),
            rank=0,
        )
    emitter = _emitter()
    with pytest.raises(StepFaultSchemaError, match="same process kind"):
        emitter.emit(
            StepFaultBarrier.COORDINATOR_AFTER_ALL_GRADIENT_READY,
            prior_step=0,
            committed_step=0,
            target_state_root=None,
        )
    assert emitter._counters == {}


def test_emitter_consumes_occurrence_before_callback_failure() -> None:
    calls = 0

    def callback(event: StepFaultEvent) -> None:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("injected callback")
        assert event.occurrence == 1

    emitter = _emitter(callback=callback)
    with pytest.raises(RuntimeError, match="injected"):
        emitter.emit(
            StepFaultBarrier.WORKER_BEFORE_LOCAL_COMMIT,
            prior_step=2,
            committed_step=2,
            target_state_root=TARGET_ROOT,
        )
    assert (
        emitter.emit(
            StepFaultBarrier.WORKER_BEFORE_LOCAL_COMMIT,
            prior_step=2,
            committed_step=2,
            target_state_root=TARGET_ROOT,
        ).occurrence
        == 1
    )


def test_emitter_pid_fence_precedes_counter_mutation(monkeypatch: pytest.MonkeyPatch) -> None:
    emitter = _emitter()
    parent_pid = os.getpid()
    monkeypatch.setattr(os, "getpid", lambda: parent_pid + 1)
    with pytest.raises(StepFaultLifecycleError, match="after fork"):
        emitter.emit(
            StepFaultBarrier.WORKER_BEFORE_LOCAL_COMMIT,
            prior_step=0,
            committed_step=0,
            target_state_root=TARGET_ROOT,
        )
    assert emitter._counters == {}


def test_emitter_rejects_callback_continuation_in_fork_child() -> None:
    parent_pid = os.getpid()
    read_fd, write_fd = os.pipe()
    child_pid = -1

    def fork_once(_event: StepFaultEvent) -> None:
        nonlocal child_pid
        child_pid = os.fork()

    emitter = _emitter(callback=fork_once)
    try:
        try:
            event = emitter.emit(
                StepFaultBarrier.WORKER_BEFORE_LOCAL_COMMIT,
                prior_step=0,
                committed_step=0,
                target_state_root=TARGET_ROOT,
            )
        except StepFaultLifecycleError:
            if os.getpid() == parent_pid:
                raise
            os.close(read_fd)
            os.write(write_fd, b"rejected")
            os.close(write_fd)
            os._exit(0)
        assert os.getpid() == parent_pid
        assert event.occurrence == 0
        os.close(write_fd)
        assert os.read(read_fd, 64) == b"rejected"
        waited, status = os.waitpid(child_pid, 0)
        assert waited == child_pid
        assert os.waitstatus_to_exitcode(status) == 0
    finally:
        for descriptor in (read_fd, write_fd):
            try:
                os.close(descriptor)
            except OSError:
                pass


def test_emitter_rejects_exhausted_counter() -> None:
    emitter = _emitter()
    emitter._counters[(StepFaultBarrier.WORKER_BEFORE_LOCAL_COMMIT, 1)] = (
        STEP_FAULT_EVENT_MAX_INTEGER + 1
    )
    with pytest.raises(StepFaultSchemaError, match="exhausted"):
        emitter.emit(
            StepFaultBarrier.WORKER_BEFORE_LOCAL_COMMIT,
            prior_step=0,
            committed_step=0,
            target_state_root=TARGET_ROOT,
        )


def test_emitter_serializes_callback_order() -> None:
    observed: list[int] = []
    emitter = _emitter(callback=lambda event: observed.append(event.occurrence))

    def emit() -> None:
        emitter.emit(
            StepFaultBarrier.WORKER_BEFORE_LOCAL_COMMIT,
            prior_step=0,
            committed_step=0,
            target_state_root=TARGET_ROOT,
        )

    threads = [threading.Thread(target=emit) for _ in range(24)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=1)
        assert not thread.is_alive()
    assert observed == list(range(24))


def test_control_adopts_without_dup_clears_inheritable_and_closes_exact_fd() -> None:
    child, parent = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
    child_fd = child.detach()
    os.set_inheritable(child_fd, True)
    control: StepFaultControl | None = None
    try:
        control = StepFaultControl.adopt(child_fd, timeout_seconds=1)
        assert control.fileno() == child_fd
        assert control.timeout_seconds == 1.0
        assert os.get_inheritable(child_fd) is False
        control.close()
        control.close()
        assert control.closed is True
        _assert_fd_closed(child_fd)
    finally:
        if control is not None:
            control.close()
        parent.close()


@pytest.mark.parametrize(
    "timeout",
    [True, 0, -1, float("nan"), float("inf"), MAX_STEP_FAULT_TIMEOUT_SECONDS + 0.1, "1"],
)
def test_control_rejects_timeout_before_adopting(timeout: object) -> None:
    child, parent = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
    try:
        child_fd = child.fileno()
        with pytest.raises(ValueError, match="timeout_seconds"):
            StepFaultControl(child_fd, timeout_seconds=cast(float, timeout))
        assert os.fstat(child_fd)
    finally:
        child.close()
        parent.close()


@pytest.mark.parametrize("file_descriptor", [True, -1, 1 << 31, "4"])
def test_control_rejects_invalid_descriptor(file_descriptor: object) -> None:
    with pytest.raises(StepFaultLifecycleError, match="fd"):
        StepFaultControl(cast(int, file_descriptor))


def test_control_adoption_failure_closes_raw_descriptor() -> None:
    read_fd, write_fd = os.pipe()
    try:
        with pytest.raises(StepFaultOperationError) as captured:
            StepFaultControl(read_fd)
        assert captured.value.error_number in (errno.ENOTSOCK, errno.EINVAL)
        _assert_fd_closed(read_fd)
    finally:
        os.close(write_fd)


def test_control_rejects_wrong_family_type_and_unconnected_endpoint() -> None:
    inet = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    inet_fd = inet.detach()
    with pytest.raises(StepFaultLifecycleError, match="AF_UNIX"):
        StepFaultControl(inet_fd)
    _assert_fd_closed(inet_fd)

    stream, stream_peer = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    stream_fd = stream.detach()
    try:
        with pytest.raises(StepFaultLifecycleError, match="SOCK_SEQPACKET"):
            StepFaultControl(stream_fd)
        _assert_fd_closed(stream_fd)
    finally:
        stream_peer.close()

    endpoint = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
    endpoint_fd = endpoint.detach()
    with pytest.raises(StepFaultOperationError, match="connected") as captured:
        StepFaultControl(endpoint_fd)
    assert captured.value.error_number == errno.ENOTCONN
    _assert_fd_closed(endpoint_fd)


def test_control_adopt_factory_rejects_subclass() -> None:
    class Derived(StepFaultControl):
        pass

    with pytest.raises(StepFaultLifecycleError, match="exact"):
        Derived.adopt(0)


@pytest.mark.parametrize("copier", [copy.copy, copy.deepcopy, pickle.dumps])
def test_control_cannot_be_copied_or_pickled(copier: Callable[[object], object]) -> None:
    control, peer, _fd = _control_pair()
    try:
        with pytest.raises(TypeError):
            copier(control)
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


def test_control_at_fork_closes_child_copy_without_touching_parent() -> None:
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
        waited, status = os.waitpid(child_pid, 0)
        assert waited == child_pid
        assert os.waitstatus_to_exitcode(status) == 0
        assert control.fileno() == adopted_fd
        assert control.closed is False
    finally:
        os.close(read_fd)
        control.close()
        peer.close()


def test_control_child_hook_closes_all_registered_endpoints() -> None:
    first, first_peer, first_fd = _control_pair()
    second, second_peer, second_fd = _control_pair()
    step_faults._prepare_control_fork()
    step_faults._finish_control_fork_in_child()
    try:
        assert first.closed and second.closed
        _assert_fd_closed(first_fd)
        _assert_fd_closed(second_fd)
        assert not tuple(step_faults._LIVE_CONTROLS)
    finally:
        first_peer.close()
        second_peer.close()


def test_control_rejects_postfork_use_and_can_close_inherited_copy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    control, peer, adopted_fd = _control_pair()
    parent_pid = os.getpid()
    monkeypatch.setattr(os, "getpid", lambda: parent_pid + 1)
    try:
        with pytest.raises(StepFaultLifecycleError, match="after fork"):
            control.fileno()
        with pytest.raises(StepFaultLifecycleError, match="after fork"):
            _ = control.timeout_seconds
        control.close()
        assert control.closed
        _assert_fd_closed(adopted_fd)
        with pytest.raises(StepFaultLifecycleError, match="closed"):
            control.fileno()
    finally:
        peer.close()


def test_control_context_and_finalizer_lifecycle() -> None:
    control, peer, fd = _control_pair()
    control.close()
    try:
        with pytest.raises(StepFaultLifecycleError, match="closed"):
            control.__enter__()
        _assert_fd_closed(fd)
    finally:
        peer.close()

    partial = object.__new__(StepFaultControl)
    partial.__del__()
    control, peer, fd = _control_pair()
    try:
        control.__del__()
        assert control.closed
        _assert_fd_closed(fd)
    finally:
        peer.close()


def test_control_constructor_fails_closed_when_cloexec_cannot_be_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    read_fd, write_fd = os.pipe()

    class BrokenSocket:
        family = socket.AF_UNIX

        def getsockopt(self, _level: int, _option: int) -> int:
            return socket.SOCK_SEQPACKET

        def getpeername(self) -> str:
            return "peer"

        def set_inheritable(self, _value: bool) -> None:
            raise OSError(errno.EIO, "injected")

        def close(self) -> None:
            os.close(read_fd)

    monkeypatch.setattr(socket, "socket", lambda *args, **kwargs: cast(Any, BrokenSocket()))
    try:
        with pytest.raises(StepFaultOperationError, match="non-inheritable") as captured:
            StepFaultControl(read_fd)
        assert captured.value.error_number == errno.EIO
        _assert_fd_closed(read_fd)
    finally:
        os.close(write_fd)


def test_control_fork_guard_retries_and_preserves_first_async_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    interruption = KeyboardInterrupt("injected")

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
    monkeypatch.setattr(step_faults, "_CONTROL_FORK_GUARD", cast(Any, guard))
    assert step_faults._acquire_control_fork_guard() is interruption
    step_faults._release_control_fork_guard()
    assert (guard.acquire_calls, guard.release_calls) == (2, 1)


def test_successful_adopt_releases_constructor_guard_exactly_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    child, peer = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
    child_fd = child.detach()
    acquire_calls = 0
    release_calls = 0

    def acquire() -> None:
        nonlocal acquire_calls
        acquire_calls += 1

    def release() -> None:
        nonlocal release_calls
        release_calls += 1
        if release_calls > 1:
            raise RuntimeError("constructor guard released twice")

    control: StepFaultControl | None = None
    try:
        with monkeypatch.context() as scoped:
            scoped.setattr(step_faults, "_acquire_control_fork_guard", acquire)
            scoped.setattr(step_faults, "_release_control_fork_guard", release)
            control = StepFaultControl.adopt(child_fd)
            assert (acquire_calls, release_calls) == (1, 1)
        control.close()
        control = None
        _assert_fd_closed(child_fd)
    finally:
        if control is not None:
            control.close()
        peer.close()


def test_failing_adopt_releases_guard_once_without_masking_primary_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    read_fd, write_fd = os.pipe()
    acquire_calls = 0
    release_calls = 0

    def acquire() -> None:
        nonlocal acquire_calls
        acquire_calls += 1

    def release() -> None:
        nonlocal release_calls
        release_calls += 1
        if release_calls > 1:
            raise RuntimeError("constructor guard released twice")

    try:
        monkeypatch.setattr(step_faults, "_acquire_control_fork_guard", acquire)
        monkeypatch.setattr(step_faults, "_release_control_fork_guard", release)
        with pytest.raises(StepFaultOperationError, match="cannot adopt") as captured:
            StepFaultControl.adopt(read_fd)
        assert captured.value.error_number in (errno.ENOTSOCK, errno.EINVAL)
        assert (acquire_calls, release_calls) == (1, 1)
        _assert_fd_closed(read_fd)
    finally:
        os.close(write_fd)


def test_constructor_closes_fd_after_delayed_guard_interruption(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    read_fd, write_fd = os.pipe()
    interruption = KeyboardInterrupt("delayed constructor")
    monkeypatch.setattr(step_faults, "_acquire_control_fork_guard", lambda: interruption)
    monkeypatch.setattr(step_faults, "_release_control_fork_guard", lambda: None)
    try:
        with pytest.raises(KeyboardInterrupt, match="delayed constructor"):
            StepFaultControl(read_fd)
        _assert_fd_closed(read_fd)
    finally:
        os.close(write_fd)


def test_constructor_normalizes_socket_inspection_failure_and_cleanup_interrupt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    read_fd, write_fd = os.pipe()

    class BrokenSocket:
        family = socket.AF_UNIX

        def getsockopt(self, _level: int, _option: int) -> int:
            raise OSError(errno.EIO, "injected inspection failure")

        def close(self) -> None:
            os.close(read_fd)
            raise KeyboardInterrupt("injected cleanup interruption")

    monkeypatch.setattr(socket, "socket", lambda *args, **kwargs: cast(Any, BrokenSocket()))
    try:
        with pytest.raises(StepFaultOperationError, match="inspect") as captured:
            StepFaultControl(read_fd)
        assert captured.value.error_number == errno.EIO
        _assert_fd_closed(read_fd)
    finally:
        os.close(write_fd)


def test_constructor_registration_failure_closes_endpoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    child, peer = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
    child_fd = child.detach()

    class RejectingRegistry:
        def add(self, _control: object) -> None:
            raise MemoryError("injected registry failure")

    monkeypatch.setattr(step_faults, "_LIVE_CONTROLS", cast(Any, RejectingRegistry()))
    try:
        with pytest.raises(MemoryError, match="registry failure"):
            StepFaultControl(child_fd)
        _assert_fd_closed(child_fd)
    finally:
        peer.close()


def test_real_exchange_sends_one_event_and_accepts_exact_packet_digest() -> None:
    control, peer, fd = _control_pair(timeout_seconds=1)
    event = _event()
    observed: list[bytes] = []
    failures: list[BaseException] = []

    def acknowledge() -> None:
        try:
            packet = peer.recv(STEP_FAULT_EVENT_MAX_BYTES + 1)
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
        assert observed == [encode_step_fault_event(event)]
        assert decode_step_fault_event(observed[0]) == event
        assert control.closed
        _assert_fd_closed(fd)
    finally:
        if not control.closed:
            control.close()
        peer.close()


def test_emitter_control_and_send_call_alias_support_multiple_exchanges() -> None:
    control, peer, _fd = _control_pair(timeout_seconds=1)
    observed: list[StepFaultEvent] = []

    def acknowledge() -> None:
        for _ in range(3):
            packet = peer.recv(STEP_FAULT_EVENT_MAX_BYTES + 1)
            observed.append(decode_step_fault_event(packet))
            peer.send(hashlib.sha256(packet).digest())

    thread = threading.Thread(target=acknowledge)
    thread.start()
    emitter = _emitter(callback=control)
    try:
        first = emitter.emit(
            StepFaultBarrier.WORKER_BEFORE_LOCAL_COMMIT,
            prior_step=1,
            committed_step=1,
            target_state_root=TARGET_ROOT,
        )
        second = _event(prior_step=2)
        third = _event(prior_step=3)
        control.send(second)
        control(third)
        thread.join(timeout=1)
        assert not thread.is_alive()
        assert observed == [first, second, third]
    finally:
        control.close()
        peer.close()


def test_control_rejects_event_from_a_different_pid_without_sending() -> None:
    control, peer, _fd = _control_pair()
    try:
        with pytest.raises(StepFaultLifecycleError, match="event pid"):
            control.emit(_event(pid=os.getpid() + 1))
        assert control.closed is False
        peer.setblocking(False)
        with pytest.raises(BlockingIOError):
            peer.recv(1)
    finally:
        control.close()
        peer.close()


@pytest.mark.parametrize(
    ("acknowledgement", "pattern"),
    [
        (b"x" * (STEP_FAULT_ACK_BYTES - 1), "exactly one raw 32-byte"),
        (b"x" * (STEP_FAULT_ACK_BYTES + 1), "exactly one raw 32-byte"),
        (b"x" * (STEP_FAULT_ACK_BYTES + 100), "truncated"),
        (b"x" * STEP_FAULT_ACK_BYTES, "digest is wrong"),
        (b"", "EOF"),
    ],
)
def test_real_control_rejects_malformed_ack_packets(
    acknowledgement: bytes,
    pattern: str,
) -> None:
    control, peer, fd = _control_pair()
    if acknowledgement:
        peer.send(acknowledgement)
    else:
        peer.shutdown(socket.SHUT_WR)
    try:
        with pytest.raises(StepFaultProtocolError, match=pattern):
            control.emit(_event())
        assert control.closed
        _assert_fd_closed(fd)
    finally:
        peer.close()


def test_real_control_rejects_scm_rights_without_leaking_a_descriptor() -> None:
    if not hasattr(socket, "SCM_RIGHTS"):
        pytest.skip("SCM_RIGHTS is unavailable")
    control, peer, control_fd = _control_pair()
    read_fd, write_fd = os.pipe()
    event = _event()
    packet = encode_step_fault_event(event)
    descriptors_before = len(os.listdir("/proc/self/fd"))
    try:
        sent = peer.sendmsg(
            [hashlib.sha256(packet).digest()],
            [(socket.SOL_SOCKET, socket.SCM_RIGHTS, array.array("i", (read_fd,)))],
        )
        assert sent == STEP_FAULT_ACK_BYTES
        with pytest.raises(StepFaultProtocolError, match="truncated or ancillary"):
            control.emit(event)
        assert control.closed
        _assert_fd_closed(control_fd)
        assert len(os.listdir("/proc/self/fd")) == descriptors_before - 1
        os.fstat(read_fd)
    finally:
        if not control.closed:
            control.close()
        os.close(read_fd)
        os.close(write_fd)
        peer.close()


def test_real_control_rejects_extra_packet_after_valid_ack() -> None:
    control, peer, fd = _control_pair()
    event = _event()
    packet = encode_step_fault_event(event)
    peer.send(hashlib.sha256(packet).digest())
    peer.send(b"extra")
    try:
        with pytest.raises(StepFaultProtocolError, match="extra packet"):
            control.emit(event)
        assert control.closed
        _assert_fd_closed(fd)
    finally:
        peer.close()


def test_real_control_rejects_eof_after_receiving_event() -> None:
    control, peer, fd = _control_pair()

    def close_after_event() -> None:
        peer.recv(STEP_FAULT_EVENT_MAX_BYTES + 1)
        peer.shutdown(socket.SHUT_WR)

    thread = threading.Thread(target=close_after_event)
    thread.start()
    try:
        with pytest.raises(StepFaultProtocolError, match="EOF"):
            control.emit(_event())
        thread.join(timeout=1)
        assert not thread.is_alive()
        assert control.closed
        _assert_fd_closed(fd)
    finally:
        peer.close()


def test_real_control_timeout_is_typed_finite_and_terminal() -> None:
    control, peer, fd = _control_pair(timeout_seconds=0.02)
    try:
        with pytest.raises(StepFaultTimeoutError, match="timed out"):
            control.emit(_event())
        assert control.closed
        _assert_fd_closed(fd)
    finally:
        peer.close()


def test_real_control_peer_close_is_typed_and_terminal() -> None:
    control, peer, fd = _control_pair()
    peer.close()
    with pytest.raises(StepFaultOperationError) as captured:
        control.emit(_event())
    assert captured.value.error_number in (errno.EPIPE, errno.ECONNRESET)
    assert control.closed
    _assert_fd_closed(fd)


@pytest.mark.parametrize("clock", [float("nan"), float("inf")])
def test_control_rejects_nonfinite_monotonic_deadline(
    monkeypatch: pytest.MonkeyPatch,
    clock: float,
) -> None:
    control, peer, _fd = _control_pair()
    monkeypatch.setattr(step_faults, "_monotonic", lambda: clock)
    try:
        with pytest.raises(StepFaultTimeoutError, match="not finite"):
            control.emit(_event())
        assert control.closed
    finally:
        peer.close()


def test_control_rejects_nonfinite_monotonic_read_after_finite_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    instants = iter((10.0, float("nan")))
    monkeypatch.setattr(step_faults, "_monotonic", lambda: next(instants))
    control, peer, fd = _control_pair()
    try:
        with pytest.raises(StepFaultTimeoutError, match="clock is not finite"):
            control.emit(_event())
        assert control.closed
        _assert_fd_closed(fd)
    finally:
        peer.close()


def test_control_uses_one_deadline_for_send_and_ack(monkeypatch: pytest.MonkeyPatch) -> None:
    event = _event()
    packet = encode_step_fault_event(event)
    instants = iter((10.0, 10.1, 10.4, 10.5))
    monkeypatch.setattr(step_faults, "_monotonic", lambda: next(instants))
    control, peer, _fd = _control_pair(timeout_seconds=1)
    fake = _FakeSocket(
        receive_results=[
            (hashlib.sha256(packet).digest(), [], 0, None),
            BlockingIOError(errno.EAGAIN, "empty"),
        ]
    )
    _replace_socket(control, fake)
    try:
        control.emit(event)
        assert fake.timeout_values[:2] == pytest.approx([0.9, 0.6])
        assert fake.timeout_values[-1] == 0.0
    finally:
        control.close()
        peer.close()


def test_send_ack_and_extra_peek_retry_eintr_then_succeed() -> None:
    event = _event()
    packet = encode_step_fault_event(event)
    control, peer, _fd = _control_pair()
    fake = _FakeSocket(
        send_results=[InterruptedError(errno.EINTR, "send interrupted"), len(packet)],
        receive_results=[
            InterruptedError(errno.EINTR, "ack interrupted"),
            (hashlib.sha256(packet).digest(), [], 0, None),
            InterruptedError(errno.EINTR, "peek interrupted"),
            BlockingIOError(errno.EAGAIN, "empty"),
        ],
    )
    _replace_socket(control, fake)
    try:
        control.emit(event)
        assert fake.sent_packets == [packet, packet]
        assert control.closed is False
    finally:
        control.close()
        peer.close()


@pytest.mark.parametrize("phase", ["send", "ack", "peek"])
def test_repeated_eintr_is_bounded_by_original_deadline(
    monkeypatch: pytest.MonkeyPatch,
    phase: str,
) -> None:
    event = _event()
    packet = encode_step_fault_event(event)
    interruption = InterruptedError(errno.EINTR, f"{phase} interrupted")
    send_results: list[int | BaseException] | None = None
    receive_results: list[
        tuple[bytes, list[tuple[int, int, bytes]], int, object] | BaseException
    ] = []
    if phase == "send":
        send_results = [interruption, interruption]
        instants = iter((10.0, 10.1, 10.2, 11.1))
    elif phase == "ack":
        receive_results = [interruption, interruption]
        instants = iter((10.0, 10.1, 10.2, 10.3, 11.1))
    else:
        receive_results = [
            (hashlib.sha256(packet).digest(), [], 0, None),
            interruption,
            interruption,
        ]
        instants = iter((10.0, 10.1, 10.2, 10.3, 10.4, 11.1))
    monkeypatch.setattr(step_faults, "_monotonic", lambda: next(instants))
    control, peer, fd = _control_pair(timeout_seconds=1)
    fake = _FakeSocket(send_results=send_results, receive_results=receive_results)
    _replace_socket(control, fake)
    try:
        with pytest.raises(StepFaultTimeoutError, match="deadline expired"):
            control.emit(event)
        assert control.closed and fake.closed
        _assert_fd_closed(fd)
    finally:
        peer.close()


def test_control_deadline_can_expire_before_send(monkeypatch: pytest.MonkeyPatch) -> None:
    instants = iter((10.0, 11.0))
    monkeypatch.setattr(step_faults, "_monotonic", lambda: next(instants))
    control, peer, fd = _control_pair(timeout_seconds=0.5)
    try:
        with pytest.raises(StepFaultTimeoutError, match="expired"):
            control.emit(_event())
        assert control.closed
        _assert_fd_closed(fd)
    finally:
        peer.close()


@pytest.mark.parametrize(
    ("send_result", "error_type", "pattern"),
    [
        (1, StepFaultProtocolError, "one complete packet"),
        (TimeoutError("injected"), StepFaultTimeoutError, "timed out sending"),
        (OSError(errno.EIO, "injected"), StepFaultOperationError, "cannot send"),
    ],
)
def test_control_normalizes_send_failures(
    send_result: int | BaseException,
    error_type: type[BaseException],
    pattern: str,
) -> None:
    control, peer, _fd = _control_pair()
    fake = _FakeSocket(send_result=send_result)
    _replace_socket(control, fake)
    try:
        with pytest.raises(error_type, match=pattern) as captured:
            control.emit(_event())
        assert control.closed and fake.closed
        if error_type is StepFaultOperationError:
            assert cast(StepFaultOperationError, captured.value).error_number == errno.EIO
    finally:
        peer.close()


def test_control_normalizes_settimeout_failure() -> None:
    control, peer, _fd = _control_pair()
    fake = _FakeSocket(settimeout_error=OSError(errno.EBADF, "injected"))
    _replace_socket(control, fake)
    try:
        with pytest.raises(StepFaultOperationError, match="deadline") as captured:
            control.emit(_event())
        assert captured.value.error_number == errno.EBADF
        assert control.closed
    finally:
        peer.close()


@pytest.mark.parametrize(
    ("receive_result", "error_type", "pattern"),
    [
        (TimeoutError("injected"), StepFaultTimeoutError, "waiting"),
        (OSError(errno.EIO, "injected"), StepFaultOperationError, "receive"),
        (
            (b"x" * STEP_FAULT_ACK_BYTES, [(1, 2, b"x")], 0, None),
            StepFaultProtocolError,
            "ancillary",
        ),
        (
            (b"x" * STEP_FAULT_ACK_BYTES, [], getattr(socket, "MSG_TRUNC", 0), None),
            StepFaultProtocolError,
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
    _replace_socket(control, fake)
    try:
        with pytest.raises(error_type, match=pattern) as captured:
            control.emit(_event())
        if isinstance(receive_result, OSError) and not isinstance(receive_result, TimeoutError):
            assert cast(StepFaultOperationError, captured.value).error_number == errno.EIO
        assert control.closed
    finally:
        peer.close()


@pytest.mark.parametrize(
    "empty_result",
    [
        BlockingIOError(errno.EAGAIN, "empty"),
        OSError(errno.EWOULDBLOCK, "empty"),
    ],
)
def test_control_accepts_nonblocking_empty_peek(empty_result: OSError) -> None:
    event = _event()
    packet = encode_step_fault_event(event)
    control, peer, _fd = _control_pair()
    fake = _FakeSocket(
        receive_results=[(hashlib.sha256(packet).digest(), [], 0, None), empty_result]
    )
    _replace_socket(control, fake)
    try:
        control.emit(event)
        assert control.closed is False
        assert fake.sent_packets == [packet]
    finally:
        control.close()
        peer.close()


def test_control_accepts_plain_eagain_as_empty_peek() -> None:
    class PlainEagain(OSError):
        pass

    event = _event()
    packet = encode_step_fault_event(event)
    control, peer, _fd = _control_pair()
    fake = _FakeSocket(
        receive_results=[
            (hashlib.sha256(packet).digest(), [], 0, None),
            PlainEagain(errno.EAGAIN, "empty"),
        ]
    )
    _replace_socket(control, fake)
    try:
        control.emit(event)
        assert control.closed is False
    finally:
        control.close()
        peer.close()


def test_control_normalizes_extra_peek_failure() -> None:
    event = _event()
    packet = encode_step_fault_event(event)
    control, peer, _fd = _control_pair()
    fake = _FakeSocket(
        receive_results=[
            (hashlib.sha256(packet).digest(), [], 0, None),
            OSError(errno.EIO, "injected"),
        ]
    )
    _replace_socket(control, fake)
    try:
        with pytest.raises(StepFaultOperationError, match="boundary") as captured:
            control.emit(event)
        assert captured.value.error_number == errno.EIO
        assert control.closed
    finally:
        peer.close()


def test_control_close_failure_is_typed_terminal_and_idempotent() -> None:
    control, peer, _fd = _control_pair()
    fake = _FakeSocket(close_error=OSError(errno.EIO, "injected"))
    _replace_socket(control, fake)
    try:
        with pytest.raises(StepFaultOperationError, match="close") as captured:
            control.close()
        assert captured.value.error_number == errno.EIO
        assert control.closed
        control.close()
        control._close_locked(suppress_errors=False)
    finally:
        peer.close()


def test_terminal_protocol_close_suppresses_secondary_close_error() -> None:
    control, peer, _fd = _control_pair()
    fake = _FakeSocket(
        receive_results=[(b"wrong", [], 0, None)],
        close_error=OSError(errno.EIO, "secondary close failure"),
    )
    _replace_socket(control, fake)
    try:
        with pytest.raises(StepFaultProtocolError, match="32-byte"):
            control.emit(_event())
        assert control.closed and fake.closed
    finally:
        peer.close()


@pytest.mark.parametrize("phase", ["send", "receive"])
def test_async_exchange_exception_closes_terminally_and_preserves_primary(
    phase: str,
) -> None:
    primary: BaseException = (
        KeyboardInterrupt("injected send interrupt")
        if phase == "send"
        else SystemExit("injected receive exit")
    )
    control, peer, fd = _control_pair()
    fake = _FakeSocket(
        send_result=primary if phase == "send" else None,
        receive_results=[] if phase == "send" else [primary],
        close_error=KeyboardInterrupt("secondary close interrupt"),
    )
    _replace_socket(control, fake)
    try:
        with pytest.raises(type(primary)) as captured:
            control.emit(_event())
        assert captured.value is primary
        assert control.closed and fake.closed
        _assert_fd_closed(fd)
    finally:
        peer.close()


def test_close_preserves_delayed_guard_interruption(monkeypatch: pytest.MonkeyPatch) -> None:
    control, peer, fd = _control_pair()
    interruption = KeyboardInterrupt("delayed close")
    monkeypatch.setattr(step_faults, "_acquire_control_fork_guard", lambda: interruption)
    monkeypatch.setattr(step_faults, "_release_control_fork_guard", lambda: None)
    try:
        with pytest.raises(KeyboardInterrupt, match="delayed close"):
            control.close()
        assert control.closed
        _assert_fd_closed(fd)
    finally:
        peer.close()


def test_context_preserves_primary_exception_over_close_failure() -> None:
    control, peer, _fd = _control_pair()
    fake = _FakeSocket(close_error=OSError(errno.EIO, "injected"))
    _replace_socket(control, fake)
    primary = RuntimeError("primary")
    try:
        with pytest.raises(RuntimeError, match="primary") as captured:
            with control:
                raise primary
        assert captured.value is primary
        assert control.closed and fake.closed
    finally:
        peer.close()


def test_clean_context_surfaces_close_failure() -> None:
    control, peer, _fd = _control_pair()
    fake = _FakeSocket(close_error=OSError(errno.EROFS, "injected"))
    _replace_socket(control, fake)
    try:
        with pytest.raises(StepFaultOperationError) as captured:
            with control:
                pass
        assert captured.value.error_number == errno.EROFS
    finally:
        peer.close()


def test_finalizer_suppresses_close_failure() -> None:
    control, peer, _fd = _control_pair()
    fake = _FakeSocket(close_error=KeyboardInterrupt("injected"))
    _replace_socket(control, fake)
    try:
        control.__del__()
        assert control.closed and fake.closed
    finally:
        peer.close()
