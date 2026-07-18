from __future__ import annotations

import copy
import errno
import fcntl
import os
import pickle
import select
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, cast

import pytest

import shardlift.coordinator_io as coordinator_io
from shardlift.coordinator_io import (
    MAX_COORDINATOR_IO_BLOB_BYTES,
    CoordinatorIOClosedError,
    CoordinatorIOEOFError,
    CoordinatorIOLifecycleDecodeError,
    CoordinatorIOLifecycleEncodeError,
    CoordinatorIOLimitError,
    CoordinatorIOOperationError,
    CoordinatorIOOwnerError,
    CoordinatorIOTimeoutError,
    CoordinatorIOTruncatedError,
    CoordinatorIOValidationError,
    CoordinatorPipeReader,
    CoordinatorPipeWriter,
)
from shardlift.coordinator_wire import (
    COORDINATOR_LIFECYCLE_HEADER_BYTES,
    COORDINATOR_LIFECYCLE_MAGIC,
    COORDINATOR_LIFECYCLE_VERSION,
    MAX_COORDINATOR_LIFECYCLE_JSON_BYTES,
    CommitGoLifecyclePayload,
    CoordinatorLifecycleFrame,
    CoordinatorLifecycleKind,
    CoordinatorLifecycleLimitError,
    encode_coordinator_lifecycle_frame,
)

RUN_ID = "a" * 64
SESSION_ID = "b" * 32
CANDIDATE_SHA256 = "c" * 64


class _PlainOSError(OSError):
    """An OSError that does not auto-specialize from its errno value."""


def _frame() -> CoordinatorLifecycleFrame:
    return CoordinatorLifecycleFrame(
        kind=CoordinatorLifecycleKind.COMMIT_GO,
        sequence=1,
        payload=CommitGoLifecyclePayload(
            run_id=RUN_ID,
            session_id=SESSION_ID,
            membership_epoch=3,
            world_size=4,
            candidate_sha256=CANDIDATE_SHA256,
        ),
    )


def _close_raw(file_descriptor: int) -> None:
    try:
        os.close(file_descriptor)
    except OSError:
        pass


def _assert_fd_closed(file_descriptor: int) -> None:
    with pytest.raises(OSError) as failure:
        os.fstat(file_descriptor)
    assert failure.value.errno == errno.EBADF


def _fill_nonblocking_pipe(file_descriptor: int) -> int:
    total = 0
    block = b"p" * 65_536
    while True:
        try:
            written = os.write(file_descriptor, block)
        except BlockingIOError:
            return total
        assert written > 0
        total += written


def test_adoption_owns_exact_pipe_end_and_enforces_descriptor_flags() -> None:
    read_fd, write_fd = os.pipe()
    os.set_inheritable(read_fd, True)
    os.set_blocking(read_fd, True)
    reader = CoordinatorPipeReader.adopt(read_fd, timeout_seconds=1)
    try:
        assert reader.fileno() == read_fd
        assert reader.timeout_seconds == 1.0
        assert not reader.closed
        assert os.get_inheritable(read_fd) is False
        assert os.get_blocking(read_fd) is False
    finally:
        reader.close()
        _close_raw(write_fd)
    _assert_fd_closed(read_fd)
    assert reader.closed


@pytest.mark.parametrize(
    "invalid",
    [True, 1.5, "3", object(), -1, 1 << 31],
)
def test_adopt_rejects_nonexact_descriptor_values_without_touching_stdio(
    invalid: object,
) -> None:
    with pytest.raises(CoordinatorIOValidationError):
        CoordinatorPipeReader.adopt(cast(Any, invalid))

    for standard_fd in (0, 1, 2):
        try:
            before = os.fstat(standard_fd)
        except OSError:
            continue
        with pytest.raises(CoordinatorIOValidationError, match="stdio"):
            CoordinatorPipeReader.adopt(standard_fd)
        assert os.fstat(standard_fd) == before


@pytest.mark.parametrize(
    "timeout",
    [True, 0, -1, float("nan"), float("inf"), 61, 10**1_000, -(10**1_000)],
)
def test_invalid_timeout_does_not_consume_descriptor(timeout: object) -> None:
    read_fd, write_fd = os.pipe()
    try:
        with pytest.raises(CoordinatorIOValidationError):
            CoordinatorPipeReader.adopt(read_fd, timeout_seconds=cast(Any, timeout))
        os.fstat(read_fd)
    finally:
        _close_raw(read_fd)
        _close_raw(write_fd)


def test_adoption_failure_consumes_wrong_direction_and_nonpipe_fds(tmp_path: Path) -> None:
    read_fd, write_fd = os.pipe()
    with pytest.raises(CoordinatorIOValidationError, match="read-only"):
        CoordinatorPipeReader.adopt(write_fd)
    _assert_fd_closed(write_fd)
    _close_raw(read_fd)

    regular = tmp_path / "regular.bin"
    regular.touch()
    regular_fd = os.open(regular, os.O_RDONLY | os.O_CLOEXEC)
    with pytest.raises(CoordinatorIOValidationError, match="exact pipe"):
        CoordinatorPipeReader.adopt(regular_fd)
    _assert_fd_closed(regular_fd)


@pytest.mark.parametrize("endpoint_kind", ["reader", "writer"])
@pytest.mark.parametrize("fault_site", ["lock", "raw_fd_validation"])
def test_early_adoption_baseexception_closes_transferred_descriptor(
    monkeypatch: pytest.MonkeyPatch,
    endpoint_kind: str,
    fault_site: str,
) -> None:
    read_fd, write_fd = os.pipe()
    endpoint_type: type[CoordinatorPipeReader] | type[CoordinatorPipeWriter]
    if endpoint_kind == "reader":
        endpoint_type = CoordinatorPipeReader
        owned_fd = read_fd
        peer_fd = write_fd
    else:
        endpoint_type = CoordinatorPipeWriter
        owned_fd = write_fd
        peer_fd = read_fd
    primary = KeyboardInterrupt(f"adoption interrupted in {fault_site}")

    def interrupt_lock() -> Any:
        raise primary

    def interrupt_validation(value: object, *, allow_stdio: bool) -> int:
        assert value == owned_fd
        assert not allow_stdio
        raise primary

    if fault_site == "lock":
        monkeypatch.setattr(coordinator_io, "Lock", interrupt_lock)
    else:
        monkeypatch.setattr(coordinator_io, "_validate_raw_fd", interrupt_validation)
    try:
        with pytest.raises(KeyboardInterrupt) as failure:
            endpoint_type.adopt(owned_fd, timeout_seconds=1)
        assert failure.value is primary
        _assert_fd_closed(owned_fd)
    finally:
        _close_raw(owned_fd)
        _close_raw(peer_fd)


@pytest.mark.parametrize("primary_is_interrupt", [False, True])
def test_early_adoption_cleanup_interruption_obeys_primary_precedence(
    monkeypatch: pytest.MonkeyPatch,
    primary_is_interrupt: bool,
) -> None:
    read_fd, write_fd = os.pipe()
    primary: BaseException
    if primary_is_interrupt:
        primary = KeyboardInterrupt("primary interrupt")
    else:
        primary = RuntimeError("ordinary primary")
    cleanup_interrupt = SystemExit(23)
    expected = primary if primary_is_interrupt else cleanup_interrupt
    original_close = os.close
    target_close_attempted = False

    def fail_lock() -> Any:
        raise primary

    def close_then_interrupt(file_descriptor: int) -> None:
        nonlocal target_close_attempted
        original_close(file_descriptor)
        if file_descriptor == read_fd and not target_close_attempted:
            target_close_attempted = True
            raise cleanup_interrupt

    monkeypatch.setattr(coordinator_io, "Lock", fail_lock)
    monkeypatch.setattr(os, "close", close_then_interrupt)
    observed: BaseException | None = None
    try:
        try:
            CoordinatorPipeReader.adopt(read_fd, timeout_seconds=1)
        except BaseException as error:
            observed = error
        assert observed is expected
        _assert_fd_closed(read_fd)
    finally:
        _close_raw(read_fd)
        _close_raw(write_fd)


def test_setup_baseexception_closes_consumed_descriptor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    read_fd, write_fd = os.pipe()

    def interrupt_setup(file_descriptor: int, *, readable: bool) -> None:
        del file_descriptor, readable
        raise KeyboardInterrupt

    monkeypatch.setattr(coordinator_io, "_configure_pipe", interrupt_setup)
    with pytest.raises(KeyboardInterrupt):
        CoordinatorPipeReader.adopt(read_fd)
    _assert_fd_closed(read_fd)
    _close_raw(write_fd)


def test_adoption_getpid_baseexception_closes_consumed_descriptor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    read_fd, write_fd = os.pipe()

    def interrupt_owner_snapshot() -> int:
        raise KeyboardInterrupt("owner snapshot")

    monkeypatch.setattr(coordinator_io, "_getpid", interrupt_owner_snapshot)
    with pytest.raises(KeyboardInterrupt, match="owner snapshot"):
        CoordinatorPipeReader.adopt(read_fd)
    _assert_fd_closed(read_fd)
    _close_raw(write_fd)


@pytest.mark.filterwarnings(
    r"ignore:This process .* is multi-threaded, use of fork\(\) may lead to deadlocks.*"
)
def test_failed_adoption_closes_consumed_fd_before_fork_guard_release(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if not hasattr(os, "fork"):
        pytest.skip("requires os.fork")
    read_fd, write_fd = os.pipe()
    cleanup_entered = threading.Event()
    allow_cleanup = threading.Event()
    fork_waiting = threading.Event()
    adoption_failures: list[BaseException] = []
    fork_failures: list[BaseException] = []
    child_exit_codes: list[int] = []
    original_close = os.close

    class _TrackedForkGuard:
        def __init__(self) -> None:
            self._lock = threading.Lock()
            self._owner: int | None = None

        def acquire(self) -> bool:
            caller = threading.get_ident()
            if self._lock.locked() and self._owner != caller:
                fork_waiting.set()
            acquired = self._lock.acquire()
            if acquired:
                self._owner = caller
            return acquired

        def release(self) -> None:
            self._owner = None
            self._lock.release()

        def __enter__(self) -> _TrackedForkGuard:
            self.acquire()
            return self

        def __exit__(self, *args: object) -> None:
            del args
            self.release()

    def fail_setup(file_descriptor: int, *, readable: bool) -> None:
        del file_descriptor, readable
        raise RuntimeError("coordinated setup failure")

    def delayed_close(file_descriptor: int) -> None:
        if file_descriptor == read_fd:
            cleanup_entered.set()
            allow_cleanup.wait(timeout=3)
        original_close(file_descriptor)

    def adopt() -> None:
        try:
            CoordinatorPipeReader.adopt(read_fd)
        except BaseException as error:
            adoption_failures.append(error)

    def fork_and_inspect() -> None:
        try:
            child_pid = os.fork()
            if child_pid == 0:
                try:
                    os.fstat(read_fd)
                except OSError as error:
                    os._exit(0 if error.errno == errno.EBADF else 2)
                os._exit(3)
            _, status = os.waitpid(child_pid, 0)
            child_exit_codes.append(os.waitstatus_to_exitcode(status))
        except BaseException as error:
            fork_failures.append(error)

    monkeypatch.setattr(coordinator_io, "_FORK_GUARD", _TrackedForkGuard())
    monkeypatch.setattr(coordinator_io, "_configure_pipe", fail_setup)
    monkeypatch.setattr(os, "close", delayed_close)
    adoption_thread = threading.Thread(target=adopt)
    fork_thread = threading.Thread(target=fork_and_inspect)
    try:
        adoption_thread.start()
        assert cleanup_entered.wait(timeout=2)
        fork_thread.start()
        assert fork_waiting.wait(timeout=2)
    finally:
        allow_cleanup.set()
        adoption_thread.join(timeout=3)
        fork_thread.join(timeout=3)
        _close_raw(read_fd)
        _close_raw(write_fd)
    assert not adoption_thread.is_alive()
    assert not fork_thread.is_alive()
    assert len(adoption_failures) == 1
    assert isinstance(adoption_failures[0], RuntimeError)
    assert not fork_failures
    assert child_exit_codes == [0]


def test_explicit_stdio_adoption_is_the_only_owned_stdio_route() -> None:
    source_path = os.fspath(Path(__file__).parents[1] / "src")
    command = (
        sys.executable,
        "-I",
        "-B",
        "-c",
        (
            "import os, sys; "
            f"sys.path.insert(0, {source_path!r}); "
            "from shardlift.coordinator_io import CoordinatorPipeReader; "
            "r, w = os.pipe(); os.dup2(r, 0); "
            "os.close(r) if r != 0 else None; "
            "owned = CoordinatorPipeReader.adopt_owned_stdio(0); "
            "assert owned.fileno() == 0; owned.close(); "
            "\ntry: os.fstat(0)\nexcept OSError: pass\nelse: raise AssertionError('stdio open'); "
            "os.close(w)"
        ),
    )
    completed = subprocess.run(command, check=False, capture_output=True, text=True)
    assert completed.returncode == 0, completed.stderr


def test_real_pipe_preserves_lifecycle_blob_lifecycle_boundaries() -> None:
    read_fd, write_fd = os.pipe()
    reader = CoordinatorPipeReader.adopt(read_fd)
    writer = CoordinatorPipeWriter.adopt(write_fd)
    frame = _frame()
    first_blob = b"candidate-or-evidence"
    second_blob = b"next"
    try:
        writer.send_lifecycle(frame)
        writer.send_blob(first_blob + second_blob, max_bytes=64)
        writer.send_lifecycle(frame)

        assert reader.recv_lifecycle() == frame
        assert reader.recv_blob(len(first_blob), max_bytes=64) == first_blob
        assert reader.recv_blob(len(second_blob), max_bytes=64) == second_blob
        assert reader.recv_lifecycle() == frame
    finally:
        reader.close()
        writer.close()


def test_operation_timeout_overrides_use_one_deadline_and_restore_adopted_defaults(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    read_fd, write_fd = os.pipe()
    reader = CoordinatorPipeReader.adopt(read_fd, timeout_seconds=8)
    writer = CoordinatorPipeWriter.adopt(write_fd, timeout_seconds=9)
    actual_deadline = coordinator_io._deadline
    observed: list[tuple[float, float]] = []
    monkeypatch.setattr(coordinator_io, "_monotonic", lambda: 100.0)

    def record_deadline(timeout_seconds: float) -> object:
        deadline = actual_deadline(timeout_seconds)
        observed.append((timeout_seconds, deadline.expires_at))
        return deadline

    monkeypatch.setattr(coordinator_io, "_deadline", record_deadline)
    try:
        writer.send_lifecycle(_frame(), timeout_seconds=0.25)
        assert reader.recv_lifecycle(timeout_seconds=0.5) == _frame()
        writer.send_blob(b"override", max_bytes=16, timeout_seconds=0.75)
        assert reader.recv_blob(8, max_bytes=16, timeout_seconds=1) == b"override"

        writer.send_blob(b"default", max_bytes=16)
        assert reader.recv_blob(7, max_bytes=16) == b"default"

        assert reader.timeout_seconds == 8.0
        assert writer.timeout_seconds == 9.0
        assert observed == [
            (0.25, 100.25),
            (0.5, 100.5),
            (0.75, 100.75),
            (1.0, 101.0),
            (9.0, 109.0),
            (8.0, 108.0),
        ]
    finally:
        reader.close()
        writer.close()


def test_shorter_lifecycle_override_is_one_deadline_across_header_and_payload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    encoded = encode_coordinator_lifecycle_frame(_frame())
    read_fd, write_fd = os.pipe()
    assert os.write(write_fd, encoded) == len(encoded)
    reader = CoordinatorPipeReader.adopt(read_fd, timeout_seconds=5)
    clock = iter((0.0, 0.1, 0.4, 0.6))
    read_requests: list[int] = []
    actual_read = os.read
    monkeypatch.setattr(coordinator_io, "_monotonic", lambda: next(clock))

    def record_read(file_descriptor: int, size: int) -> bytes:
        read_requests.append(size)
        return actual_read(file_descriptor, size)

    monkeypatch.setattr(coordinator_io, "_read_fd", record_read)
    try:
        with pytest.raises(CoordinatorIOTimeoutError, match="lifecycle payload"):
            reader.recv_lifecycle(timeout_seconds=0.5)
        assert read_requests == [28]
        assert reader.closed
        _assert_fd_closed(read_fd)
    finally:
        reader.close()
        _close_raw(write_fd)


@pytest.mark.parametrize(
    "invalid_timeout",
    [True, 0, -1, float("nan"), float("inf"), 61, "1", object(), 10**1_000],
)
@pytest.mark.parametrize(
    "operation",
    ["recv_lifecycle", "recv_blob", "send_lifecycle", "send_blob"],
)
def test_invalid_operation_timeout_fails_before_io_without_poisoning_endpoint(
    operation: str,
    invalid_timeout: object,
) -> None:
    read_fd, write_fd = os.pipe()
    reader = CoordinatorPipeReader.adopt(read_fd, timeout_seconds=8)
    writer = CoordinatorPipeWriter.adopt(write_fd, timeout_seconds=9)
    try:
        if operation == "recv_lifecycle":
            writer.send_lifecycle(_frame())
            with pytest.raises(CoordinatorIOValidationError):
                reader.recv_lifecycle(timeout_seconds=cast(Any, invalid_timeout))
            assert not reader.closed
            assert reader.timeout_seconds == 8.0
            assert reader.recv_lifecycle() == _frame()
        elif operation == "recv_blob":
            writer.send_blob(b"x", max_bytes=1)
            with pytest.raises(CoordinatorIOValidationError):
                reader.recv_blob(
                    1,
                    max_bytes=1,
                    timeout_seconds=cast(Any, invalid_timeout),
                )
            assert not reader.closed
            assert reader.timeout_seconds == 8.0
            assert reader.recv_blob(1, max_bytes=1) == b"x"
        elif operation == "send_lifecycle":
            with pytest.raises(CoordinatorIOValidationError):
                writer.send_lifecycle(
                    _frame(),
                    timeout_seconds=cast(Any, invalid_timeout),
                )
            assert not writer.closed
            assert writer.timeout_seconds == 9.0
            writer.send_lifecycle(_frame())
            assert reader.recv_lifecycle() == _frame()
        else:
            with pytest.raises(CoordinatorIOValidationError):
                writer.send_blob(
                    b"x",
                    max_bytes=1,
                    timeout_seconds=cast(Any, invalid_timeout),
                )
            assert not writer.closed
            assert writer.timeout_seconds == 9.0
            writer.send_blob(b"x", max_bytes=1)
            assert reader.recv_blob(1, max_bytes=1) == b"x"
    finally:
        reader.close()
        writer.close()


def test_one_byte_read_and_write_progress_round_trips(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    read_fd, write_fd = os.pipe()
    reader = CoordinatorPipeReader.adopt(read_fd)
    writer = CoordinatorPipeWriter.adopt(write_fd)
    real_read = os.read
    real_write = os.write
    read_calls = 0
    write_calls = 0

    def one_byte_read(file_descriptor: int, size: int) -> bytes:
        nonlocal read_calls
        read_calls += 1
        return real_read(file_descriptor, min(size, 1))

    def one_byte_write(file_descriptor: int, value: memoryview) -> int:
        nonlocal write_calls
        write_calls += 1
        return real_write(file_descriptor, value[:1])

    monkeypatch.setattr(coordinator_io, "_read_fd", one_byte_read)
    monkeypatch.setattr(coordinator_io, "_write_fd", one_byte_write)
    try:
        writer.send_lifecycle(_frame())
        assert reader.recv_lifecycle() == _frame()
        assert read_calls > 28
        assert write_calls > 28
    finally:
        reader.close()
        writer.close()


def test_native_and_raw_eintr_and_eagain_are_retried(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    read_fd, write_fd = os.pipe()
    reader = CoordinatorPipeReader.adopt(read_fd)
    writer = CoordinatorPipeWriter.adopt(write_fd)
    real_read = os.read
    real_write = os.write
    read_faults: list[BaseException] = [
        InterruptedError(),
        _PlainOSError(errno.EINTR, "injected"),
        BlockingIOError(errno.EAGAIN, "injected"),
        _PlainOSError(errno.EAGAIN, "injected"),
    ]
    write_faults: list[BaseException] = [
        InterruptedError(),
        _PlainOSError(errno.EINTR, "injected"),
        BlockingIOError(errno.EWOULDBLOCK, "injected"),
        _PlainOSError(errno.EWOULDBLOCK, "injected"),
    ]

    def flaky_read(file_descriptor: int, size: int) -> bytes:
        if read_faults:
            raise read_faults.pop(0)
        return real_read(file_descriptor, size)

    def flaky_write(file_descriptor: int, value: memoryview) -> int:
        if write_faults:
            raise write_faults.pop(0)
        return real_write(file_descriptor, value)

    monkeypatch.setattr(coordinator_io, "_read_fd", flaky_read)
    monkeypatch.setattr(coordinator_io, "_write_fd", flaky_write)
    try:
        writer.send_lifecycle(_frame())
        assert reader.recv_lifecycle() == _frame()
        assert not read_faults
        assert not write_faults
    finally:
        reader.close()
        writer.close()


def test_reader_times_out_and_fail_closes_without_peer_eof() -> None:
    read_fd, write_fd = os.pipe()
    reader = CoordinatorPipeReader.adopt(read_fd, timeout_seconds=0.02)
    try:
        started = time.monotonic()
        with pytest.raises(CoordinatorIOTimeoutError):
            reader.recv_lifecycle()
        assert time.monotonic() - started < 1.0
        assert reader.closed
        _assert_fd_closed(read_fd)
    finally:
        reader.close()
        _close_raw(write_fd)


def test_writer_times_out_under_real_pipe_backpressure() -> None:
    read_fd, write_fd = os.pipe()
    writer = CoordinatorPipeWriter.adopt(write_fd, timeout_seconds=0.02)
    try:
        assert _fill_nonblocking_pipe(writer.fileno()) > 0
        with pytest.raises(CoordinatorIOTimeoutError):
            writer.send_blob(b"blocked", max_bytes=16)
        assert writer.closed
        _assert_fd_closed(write_fd)
    finally:
        writer.close()
        _close_raw(read_fd)


def test_writer_completes_after_real_partial_backpressure() -> None:
    read_fd, write_fd = os.pipe()
    writer = CoordinatorPipeWriter.adopt(write_fd, timeout_seconds=2)
    filled = _fill_nonblocking_pipe(writer.fileno())
    payload = b"z" * 200_000
    received = bytearray()
    failures: list[BaseException] = []

    def drain() -> None:
        try:
            time.sleep(0.02)
            while len(received) < filled + len(payload):
                chunk = os.read(read_fd, min(65_536, filled + len(payload) - len(received)))
                if not chunk:
                    break
                received.extend(chunk)
        except BaseException as error:
            failures.append(error)

    thread = threading.Thread(target=drain)
    thread.start()
    try:
        writer.send_blob(payload, max_bytes=len(payload))
    finally:
        writer.close()
    thread.join(timeout=3)
    _close_raw(read_fd)
    assert not thread.is_alive()
    assert not failures
    assert len(received) == filled + len(payload)
    assert received[-len(payload) :] == payload


@pytest.mark.parametrize(
    "clock_values",
    [
        (100.0, 99.0),
        (100.0, 101.0, 100.5),
    ],
    ids=["before-start", "after-progress"],
)
def test_backward_monotonic_clock_fail_closes_without_extending_deadline(
    monkeypatch: pytest.MonkeyPatch,
    clock_values: tuple[float, ...],
) -> None:
    read_fd, write_fd = os.pipe()
    reader = CoordinatorPipeReader.adopt(read_fd, timeout_seconds=5)
    values = iter(clock_values)
    monkeypatch.setattr(coordinator_io, "_monotonic", lambda: next(values))
    try:
        assert os.write(write_fd, b"x") == 1
        with pytest.raises(CoordinatorIOOperationError, match="moved backward"):
            reader.recv_blob(1, max_bytes=1)
        assert reader.closed
        _assert_fd_closed(read_fd)
    finally:
        reader.close()
        _close_raw(write_fd)


def test_lifecycle_eof_at_every_offset_is_typed_and_never_hangs() -> None:
    encoded = encode_coordinator_lifecycle_frame(_frame())
    for offset in range(len(encoded)):
        read_fd, write_fd = os.pipe()
        reader = CoordinatorPipeReader.adopt(read_fd, timeout_seconds=0.2)
        try:
            if offset:
                assert os.write(write_fd, encoded[:offset]) == offset
            os.close(write_fd)
            if offset == 0:
                with pytest.raises(CoordinatorIOEOFError) as failure:
                    reader.recv_lifecycle()
                assert type(failure.value) is CoordinatorIOEOFError
            else:
                with pytest.raises(CoordinatorIOTruncatedError):
                    reader.recv_lifecycle()
            assert reader.closed
        finally:
            reader.close()
            _close_raw(write_fd)


def test_blob_eof_at_every_offset_is_typed() -> None:
    blob = b"abcdef"
    for offset in range(len(blob)):
        read_fd, write_fd = os.pipe()
        reader = CoordinatorPipeReader.adopt(read_fd)
        try:
            if offset:
                assert os.write(write_fd, blob[:offset]) == offset
            os.close(write_fd)
            expected_error = CoordinatorIOEOFError if offset == 0 else CoordinatorIOTruncatedError
            with pytest.raises(expected_error):
                reader.recv_blob(len(blob), max_bytes=len(blob))
        finally:
            reader.close()
            _close_raw(write_fd)


def test_oversized_lifecycle_header_is_rejected_before_payload_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    header = struct.pack(
        ">8sBBHIQI",
        COORDINATOR_LIFECYCLE_MAGIC,
        COORDINATOR_LIFECYCLE_VERSION,
        CoordinatorLifecycleKind.COMMIT_GO.value,
        0,
        MAX_COORDINATOR_LIFECYCLE_JSON_BYTES + 1,
        2,
        0,
    )
    assert len(header) == 28
    read_fd, write_fd = os.pipe()
    assert os.write(write_fd, header) == len(header)
    reader = CoordinatorPipeReader.adopt(read_fd)
    real_read = os.read
    requests: list[int] = []

    def observed_read(file_descriptor: int, size: int) -> bytes:
        requests.append(size)
        return real_read(file_descriptor, size)

    monkeypatch.setattr(coordinator_io, "_read_fd", observed_read)
    try:
        with pytest.raises(CoordinatorIOLimitError):
            reader.recv_lifecycle()
        assert requests == [28]
        assert reader.closed
    finally:
        reader.close()
        _close_raw(write_fd)


def test_corrupt_complete_frame_has_typed_decode_error_and_fail_closes() -> None:
    encoded = bytearray(encode_coordinator_lifecycle_frame(_frame()))
    encoded[-1] ^= 1
    read_fd, write_fd = os.pipe()
    assert os.write(write_fd, encoded) == len(encoded)
    reader = CoordinatorPipeReader.adopt(read_fd)
    try:
        with pytest.raises(CoordinatorIOLifecycleDecodeError) as failure:
            reader.recv_lifecycle()
        assert failure.value.__cause__ is not None
        assert reader.closed
    finally:
        reader.close()
        _close_raw(write_fd)


def test_pre_io_encode_and_blob_validation_failures_leave_endpoint_usable() -> None:
    read_fd, write_fd = os.pipe()
    reader = CoordinatorPipeReader.adopt(read_fd)
    writer = CoordinatorPipeWriter.adopt(write_fd)
    try:
        with pytest.raises(CoordinatorIOLifecycleEncodeError):
            writer.send_lifecycle(cast(Any, object()))
        with pytest.raises(CoordinatorIOValidationError):
            writer.send_blob(cast(Any, bytearray(b"x")), max_bytes=1)
        with pytest.raises(CoordinatorIOLimitError):
            writer.send_blob(b"too long", max_bytes=1)
        assert not writer.closed

        writer.send_lifecycle(_frame())
        assert reader.recv_lifecycle() == _frame()
    finally:
        reader.close()
        writer.close()


def test_blob_caps_and_noncanonical_values_are_rejected_before_io() -> None:
    read_fd, write_fd = os.pipe()
    reader = CoordinatorPipeReader.adopt(read_fd)
    try:
        for length, maximum in (
            (True, 1),
            (0, 1),
            (-1, 1),
            (2, 1),
            (1, True),
            (1, 0),
            (1, MAX_COORDINATOR_IO_BLOB_BYTES + 1),
        ):
            with pytest.raises((CoordinatorIOValidationError, CoordinatorIOLimitError)):
                reader.recv_blob(cast(Any, length), max_bytes=cast(Any, maximum))
            assert not reader.closed
    finally:
        reader.close()
        _close_raw(write_fd)


def test_closed_and_externally_closed_descriptors_have_typed_errors() -> None:
    read_fd, write_fd = os.pipe()
    reader = CoordinatorPipeReader.adopt(read_fd)
    reader.close()
    with pytest.raises(CoordinatorIOClosedError):
        reader.recv_blob(1, max_bytes=1)
    _close_raw(write_fd)

    read_fd, write_fd = os.pipe()
    reader = CoordinatorPipeReader.adopt(read_fd)
    os.close(read_fd)
    try:
        with pytest.raises(CoordinatorIOClosedError):
            reader.recv_blob(1, max_bytes=1)
        assert reader.closed
    finally:
        reader.close()
        _close_raw(write_fd)


def test_pid_owner_drift_is_rejected_without_touching_descriptor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    read_fd, write_fd = os.pipe()
    reader = CoordinatorPipeReader.adopt(read_fd)
    owner_pid = os.getpid()
    monkeypatch.setattr(coordinator_io, "_getpid", lambda: owner_pid + 1)
    try:
        with pytest.raises(CoordinatorIOOwnerError):
            reader.recv_blob(1, max_bytes=1)
        os.fstat(read_fd)
        assert not reader.closed
    finally:
        reader.close()
        _close_raw(write_fd)


def test_live_endpoint_is_closed_only_in_fork_child() -> None:
    if not hasattr(os, "fork"):
        pytest.skip("requires os.fork")
    read_fd, write_fd = os.pipe()
    reader = CoordinatorPipeReader.adopt(read_fd)
    status_read, status_write = os.pipe()
    child_pid = os.fork()
    if child_pid == 0:
        try:
            os.close(status_read)
            result = b""
            try:
                reader.recv_blob(1, max_bytes=1)
            except CoordinatorIOClosedError:
                try:
                    os.fstat(read_fd)
                except OSError as error:
                    if error.errno == errno.EBADF:
                        result = b"ok"
            os.write(status_write, result)
        finally:
            os._exit(0)

    os.close(status_write)
    try:
        assert os.read(status_read, 2) == b"ok"
        waited_pid, status = os.waitpid(child_pid, 0)
        assert waited_pid == child_pid
        assert os.waitstatus_to_exitcode(status) == 0
        assert not reader.closed
        assert os.write(write_fd, b"x") == 1
        assert reader.recv_blob(1, max_bytes=1) == b"x"
    finally:
        reader.close()
        _close_raw(write_fd)
        _close_raw(status_read)


def test_operation_baseexceptions_fail_close_and_preserve_primary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    read_fd, write_fd = os.pipe()
    reader = CoordinatorPipeReader.adopt(read_fd)

    def interrupt_read(file_descriptor: int, size: int) -> bytes:
        del file_descriptor, size
        raise KeyboardInterrupt("primary")

    monkeypatch.setattr(coordinator_io, "_read_fd", interrupt_read)
    try:
        with pytest.raises(KeyboardInterrupt, match="primary"):
            reader.recv_blob(1, max_bytes=1)
        assert reader.closed
        _assert_fd_closed(read_fd)
    finally:
        reader.close()
        _close_raw(write_fd)


@pytest.mark.parametrize(
    "operation", ["recv_lifecycle", "recv_blob", "send_lifecycle", "send_blob"]
)
def test_deadline_baseexception_after_operation_entry_closes_owned_fd(
    monkeypatch: pytest.MonkeyPatch,
    operation: str,
) -> None:
    read_fd, write_fd = os.pipe()
    if operation.startswith("recv"):
        endpoint: CoordinatorPipeReader | CoordinatorPipeWriter = CoordinatorPipeReader.adopt(
            read_fd
        )
        owned_fd = read_fd
        peer_fd = write_fd
    else:
        endpoint = CoordinatorPipeWriter.adopt(write_fd)
        owned_fd = write_fd
        peer_fd = read_fd

    def interrupt_deadline(timeout_seconds: float) -> float:
        del timeout_seconds
        raise KeyboardInterrupt("deadline")

    monkeypatch.setattr(coordinator_io, "_deadline", interrupt_deadline)
    try:
        with pytest.raises(KeyboardInterrupt, match="deadline"):
            if operation == "recv_lifecycle":
                cast(CoordinatorPipeReader, endpoint).recv_lifecycle(timeout_seconds=1)
            elif operation == "recv_blob":
                cast(CoordinatorPipeReader, endpoint).recv_blob(
                    1,
                    max_bytes=1,
                    timeout_seconds=1,
                )
            elif operation == "send_lifecycle":
                cast(CoordinatorPipeWriter, endpoint).send_lifecycle(
                    _frame(),
                    timeout_seconds=1,
                )
            else:
                cast(CoordinatorPipeWriter, endpoint).send_blob(
                    b"x",
                    max_bytes=1,
                    timeout_seconds=1,
                )
        assert endpoint.closed
        _assert_fd_closed(owned_fd)
    finally:
        endpoint.close()
        _close_raw(peer_fd)


def test_live_registry_baseexception_during_close_cannot_leak_fd(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    read_fd, write_fd = os.pipe()
    reader = CoordinatorPipeReader.adopt(read_fd)

    class FailingRegistry:
        def discard(self, endpoint: object) -> None:
            del endpoint
            raise KeyboardInterrupt("registry discard")

    monkeypatch.setattr(coordinator_io, "_LIVE_ENDPOINTS", FailingRegistry())
    try:
        with pytest.raises(KeyboardInterrupt, match="registry discard"):
            reader.close()
        assert reader.closed
        _assert_fd_closed(read_fd)
    finally:
        reader.close()
        _close_raw(write_fd)


def test_concurrent_fail_close_cannot_close_a_reused_descriptor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    read_fd, write_fd = os.pipe()
    reader = CoordinatorPipeReader.adopt(read_fd)
    barrier = threading.Barrier(2)
    serial = threading.Lock()
    original_close = os.close
    target_close_count = 0
    replacement_write = -1

    class _BarrierGuard:
        def __enter__(self) -> _BarrierGuard:
            barrier.wait(timeout=2)
            serial.acquire()
            return self

        def __exit__(self, *args: object) -> None:
            del args
            serial.release()

    def close_and_reuse(file_descriptor: int) -> None:
        nonlocal replacement_write, target_close_count
        if file_descriptor == read_fd:
            target_close_count += 1
            if target_close_count == 1:
                original_close(file_descriptor)
                replacement_read, replacement_write = os.pipe()
                if replacement_read != read_fd:
                    os.dup2(replacement_read, read_fd)
                    original_close(replacement_read)
                return
        original_close(file_descriptor)

    monkeypatch.setattr(coordinator_io, "_FORK_GUARD", _BarrierGuard())
    monkeypatch.setattr(os, "close", close_and_reuse)
    threads = [threading.Thread(target=reader._poison_without_lock) for _ in range(2)]
    try:
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=3)
        assert all(not thread.is_alive() for thread in threads)
        assert target_close_count == 1
        os.fstat(read_fd)
    finally:
        for file_descriptor in (read_fd, write_fd, replacement_write):
            if file_descriptor >= 0:
                try:
                    original_close(file_descriptor)
                except OSError:
                    pass


def test_context_manager_closes_owned_fd_after_baseexception() -> None:
    read_fd, write_fd = os.pipe()
    reader = CoordinatorPipeReader.adopt(read_fd)
    with pytest.raises(SystemExit):
        with reader:
            raise SystemExit(7)
    assert reader.closed
    _assert_fd_closed(read_fd)
    _close_raw(write_fd)


def test_endpoints_reject_copy_deepcopy_and_pickle() -> None:
    read_fd, write_fd = os.pipe()
    reader = CoordinatorPipeReader.adopt(read_fd)
    try:
        with pytest.raises(TypeError):
            copy.copy(reader)
        with pytest.raises(TypeError):
            copy.deepcopy(reader)
        with pytest.raises(TypeError):
            reader.__reduce__()
        with pytest.raises(TypeError):
            pickle.dumps(reader)
    finally:
        reader.close()
        _close_raw(write_fd)


def test_poll_supports_descriptor_above_select_fd_setsize() -> None:
    read_fd, write_fd = os.pipe()
    try:
        try:
            high_fd = fcntl.fcntl(read_fd, fcntl.F_DUPFD_CLOEXEC, 1_100)
        except OSError as error:
            pytest.skip(f"cannot allocate high descriptor: errno {error.errno}")
        os.close(read_fd)
        reader = CoordinatorPipeReader.adopt(high_fd)
        try:
            assert high_fd >= 1_100
            assert os.write(write_fd, b"h") == 1
            assert reader.recv_blob(1, max_bytes=1) == b"h"
        finally:
            reader.close()
    finally:
        _close_raw(read_fd)
        _close_raw(write_fd)


@pytest.mark.parametrize(
    "clock_values",
    [
        (float("nan"),),
        (10.0, float("inf")),
    ],
    ids=["deadline-origin", "in-operation-progress"],
)
def test_nonfinite_monotonic_clock_fail_closes_the_active_operation(
    monkeypatch: pytest.MonkeyPatch,
    clock_values: tuple[float, ...],
) -> None:
    read_fd, write_fd = os.pipe()
    reader = CoordinatorPipeReader.adopt(read_fd)
    values = iter(clock_values)
    monkeypatch.setattr(coordinator_io, "_monotonic", lambda: next(values))
    try:
        with pytest.raises(CoordinatorIOOperationError, match="non-finite"):
            reader.recv_blob(1, max_bytes=1)
        assert reader.closed
        _assert_fd_closed(read_fd)
    finally:
        reader.close()
        _close_raw(write_fd)


@pytest.mark.parametrize(
    ("readable", "ready_mask"),
    [(True, select.POLLHUP), (False, select.POLLERR)],
)
def test_poll_registers_closed_stream_masks_and_retries_interrupts_and_empty_events(
    monkeypatch: pytest.MonkeyPatch,
    readable: bool,
    ready_mask: int,
) -> None:
    file_descriptor = 41
    outcomes: list[object] = [
        InterruptedError(),
        _PlainOSError(errno.EINTR, "injected"),
        [],
        [(file_descriptor, 0)],
        [(file_descriptor, ready_mask)],
    ]

    class ScriptedPoll:
        def __init__(self) -> None:
            self.registrations: list[tuple[int, int]] = []
            self.timeouts: list[int] = []

        def register(self, descriptor: int, mask: int) -> None:
            self.registrations.append((descriptor, mask))

        def poll(self, timeout_ms: int) -> list[tuple[int, int]]:
            self.timeouts.append(timeout_ms)
            outcome = outcomes.pop(0)
            if isinstance(outcome, BaseException):
                raise outcome
            return cast(list[tuple[int, int]], outcome)

    poller = ScriptedPoll()
    monkeypatch.setattr(select, "poll", lambda: poller)
    monkeypatch.setattr(coordinator_io, "_monotonic", lambda: 1.0)
    deadline = coordinator_io._OperationDeadline(expires_at=2.0, last_seen=1.0)

    coordinator_io._poll_ready(
        file_descriptor,
        readable=readable,
        deadline=deadline,
        operation="testing poll retries",
    )

    requested = select.POLLIN if readable else select.POLLOUT
    assert poller.registrations == [
        (
            file_descriptor,
            requested | select.POLLERR | select.POLLHUP | select.POLLNVAL,
        )
    ]
    assert poller.timeouts == [1_000] * 5
    assert not outcomes


@pytest.mark.parametrize(
    "registration_error", [ValueError("bad fd"), OSError(errno.EBADF, "bad fd")]
)
def test_poll_registration_failures_are_typed_as_closed(
    monkeypatch: pytest.MonkeyPatch,
    registration_error: BaseException,
) -> None:
    class RegistrationFailingPoll:
        def register(self, descriptor: int, mask: int) -> None:
            del descriptor, mask
            raise registration_error

    monkeypatch.setattr(select, "poll", RegistrationFailingPoll)
    with pytest.raises(CoordinatorIOClosedError, match="cannot poll") as failure:
        coordinator_io._poll_ready(
            41,
            readable=True,
            deadline=coordinator_io._OperationDeadline(expires_at=2.0, last_seen=1.0),
            operation="testing poll registration",
        )
    assert failure.value.__cause__ is registration_error


@pytest.mark.parametrize(
    ("outcome", "expected_error", "error_number"),
    [
        (OSError(errno.EBADF, "closed"), CoordinatorIOClosedError, None),
        (OSError(errno.EIO, "broken poll"), CoordinatorIOOperationError, errno.EIO),
        ([(41, select.POLLNVAL)], CoordinatorIOClosedError, None),
    ],
)
def test_poll_invalid_descriptor_and_operation_failures_are_closed_and_sanitized(
    monkeypatch: pytest.MonkeyPatch,
    outcome: object,
    expected_error: type[BaseException],
    error_number: int | None,
) -> None:
    class FailingPoll:
        def register(self, descriptor: int, mask: int) -> None:
            del descriptor, mask

        def poll(self, timeout_ms: int) -> list[tuple[int, int]]:
            del timeout_ms
            if isinstance(outcome, BaseException):
                raise outcome
            return cast(list[tuple[int, int]], outcome)

    monkeypatch.setattr(select, "poll", FailingPoll)
    monkeypatch.setattr(coordinator_io, "_monotonic", lambda: 1.0)
    with pytest.raises(expected_error) as failure:
        coordinator_io._poll_ready(
            41,
            readable=True,
            deadline=coordinator_io._OperationDeadline(expires_at=2.0, last_seen=1.0),
            operation="testing poll failure",
        )
    if error_number is not None:
        assert isinstance(failure.value, CoordinatorIOOperationError)
        assert failure.value.error_number == error_number


@pytest.mark.parametrize("invalid_result", [bytearray(b"x"), b"xx"])
def test_read_rejects_nonbytes_and_over_progress_without_exposing_partial_data(
    monkeypatch: pytest.MonkeyPatch,
    invalid_result: object,
) -> None:
    read_fd, write_fd = os.pipe()
    reader = CoordinatorPipeReader.adopt(read_fd)
    monkeypatch.setattr(coordinator_io, "_read_fd", lambda descriptor, size: invalid_result)
    try:
        with pytest.raises(CoordinatorIOOperationError, match="invalid byte result"):
            reader.recv_blob(1, max_bytes=1)
        assert reader.closed
        _assert_fd_closed(read_fd)
    finally:
        reader.close()
        _close_raw(write_fd)


@pytest.mark.parametrize("invalid_progress", [True, 0, -1, 2])
def test_write_rejects_zero_noninteger_negative_and_over_progress(
    monkeypatch: pytest.MonkeyPatch,
    invalid_progress: object,
) -> None:
    read_fd, write_fd = os.pipe()
    writer = CoordinatorPipeWriter.adopt(write_fd)
    monkeypatch.setattr(
        coordinator_io,
        "_write_fd",
        lambda descriptor, value: invalid_progress,
    )
    try:
        with pytest.raises(CoordinatorIOClosedError, match="invalid zero or oversized progress"):
            writer.send_blob(b"x", max_bytes=1)
        assert writer.closed
        _assert_fd_closed(write_fd)
        assert os.read(read_fd, 1) == b""
    finally:
        writer.close()
        _close_raw(read_fd)


@pytest.mark.parametrize(
    ("direction", "error_number", "expected_error"),
    [
        ("read", errno.EIO, CoordinatorIOOperationError),
        ("write", errno.EPIPE, CoordinatorIOClosedError),
        ("write", errno.EIO, CoordinatorIOOperationError),
    ],
)
def test_low_level_read_and_write_errors_are_typed_without_os_text(
    monkeypatch: pytest.MonkeyPatch,
    direction: str,
    error_number: int,
    expected_error: type[BaseException],
) -> None:
    read_fd, write_fd = os.pipe()
    if direction == "read":
        endpoint: CoordinatorPipeReader | CoordinatorPipeWriter = CoordinatorPipeReader.adopt(
            read_fd
        )
        owned_fd = read_fd
        peer_fd = write_fd

        def fail_read(descriptor: int, size: int) -> bytes:
            del descriptor, size
            raise OSError(error_number, "secret OS detail")

        monkeypatch.setattr(coordinator_io, "_read_fd", fail_read)
    else:
        endpoint = CoordinatorPipeWriter.adopt(write_fd)
        owned_fd = write_fd
        peer_fd = read_fd

        def fail_write(descriptor: int, value: memoryview) -> int:
            del descriptor, value
            raise OSError(error_number, "secret OS detail")

        monkeypatch.setattr(coordinator_io, "_write_fd", fail_write)
    try:
        with pytest.raises(expected_error) as failure:
            if direction == "read":
                cast(CoordinatorPipeReader, endpoint).recv_blob(1, max_bytes=1)
            else:
                cast(CoordinatorPipeWriter, endpoint).send_blob(b"x", max_bytes=1)
        assert "secret OS detail" not in str(failure.value)
        if isinstance(failure.value, CoordinatorIOOperationError):
            assert failure.value.error_number == error_number
        assert endpoint.closed
        _assert_fd_closed(owned_fd)
    finally:
        endpoint.close()
        _close_raw(peer_fd)


def test_delayed_fork_guard_interruption_rolls_back_adoption_after_acquiring_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    read_fd, write_fd = os.pipe()
    primary = KeyboardInterrupt("interrupted before fork guard acquisition")

    class InterruptingGuard:
        def __init__(self) -> None:
            self.acquire_calls = 0
            self.release_calls = 0

        def acquire(self) -> bool:
            self.acquire_calls += 1
            if self.acquire_calls == 1:
                raise primary
            return True

        def release(self) -> None:
            self.release_calls += 1

    guard = InterruptingGuard()
    monkeypatch.setattr(coordinator_io, "_FORK_GUARD", guard)
    try:
        with pytest.raises(KeyboardInterrupt) as failure:
            CoordinatorPipeReader.adopt(read_fd)
        assert failure.value is primary
        assert guard.acquire_calls == 2
        assert guard.release_calls == 1
        _assert_fd_closed(read_fd)
    finally:
        _close_raw(read_fd)
        _close_raw(write_fd)


def test_post_setup_guard_release_failure_rolls_back_and_cleanup_interrupt_wins(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    read_fd, write_fd = os.pipe()
    release_error = RuntimeError("guard release failed")
    cleanup_interrupt = SystemExit(29)
    original_close = os.close
    close_attempted = False

    class ReleaseFailingGuard:
        def acquire(self) -> bool:
            return True

        def release(self) -> None:
            raise release_error

    def close_then_interrupt(file_descriptor: int) -> None:
        nonlocal close_attempted
        original_close(file_descriptor)
        if file_descriptor == read_fd and not close_attempted:
            close_attempted = True
            raise cleanup_interrupt

    monkeypatch.setattr(coordinator_io, "_FORK_GUARD", ReleaseFailingGuard())
    monkeypatch.setattr(os, "close", close_then_interrupt)
    observed: BaseException | None = None
    try:
        try:
            CoordinatorPipeReader.adopt(read_fd)
        except BaseException as error:
            observed = error
        assert observed is cleanup_interrupt
        assert close_attempted
        _assert_fd_closed(read_fd)
    finally:
        _close_raw(read_fd)
        _close_raw(write_fd)


def test_close_oserror_is_sanitized_and_never_retries_an_ambiguous_descriptor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    read_fd, write_fd = os.pipe()
    reader = CoordinatorPipeReader.adopt(read_fd)
    original_close = os.close
    close_calls = 0

    def fail_close(file_descriptor: int) -> None:
        nonlocal close_calls
        if file_descriptor == read_fd:
            close_calls += 1
            raise OSError(errno.EIO, "secret close detail")
        original_close(file_descriptor)

    monkeypatch.setattr(os, "close", fail_close)
    try:
        with pytest.raises(CoordinatorIOOperationError) as failure:
            reader.close()
        assert failure.value.error_number == errno.EIO
        assert "secret close detail" not in str(failure.value)
        assert reader.closed
        assert close_calls == 1
        reader.close()
        assert close_calls == 1
        os.fstat(read_fd)
    finally:
        original_close(read_fd)
        _close_raw(write_fd)


def test_close_retries_after_guard_entry_interrupt_but_preserves_exact_primary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    read_fd, write_fd = os.pipe()
    reader = CoordinatorPipeReader.adopt(read_fd)
    primary = KeyboardInterrupt("guard entry interrupted")

    class InterruptingContextGuard:
        def __init__(self) -> None:
            self.enter_calls = 0

        def __enter__(self) -> InterruptingContextGuard:
            self.enter_calls += 1
            if self.enter_calls == 1:
                raise primary
            return self

        def __exit__(self, *args: object) -> None:
            del args

    guard = InterruptingContextGuard()
    monkeypatch.setattr(coordinator_io, "_FORK_GUARD", guard)
    try:
        with pytest.raises(KeyboardInterrupt) as failure:
            reader.close()
        assert failure.value is primary
        assert guard.enter_calls == 2
        assert reader.closed
        _assert_fd_closed(read_fd)
    finally:
        reader.close()
        _close_raw(write_fd)


def test_context_manager_preserves_body_primary_when_close_is_interrupted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    read_fd, write_fd = os.pipe()
    reader = CoordinatorPipeReader.adopt(read_fd)
    body_error = SystemExit(31)
    original_close = os.close

    def close_then_fail(file_descriptor: int) -> None:
        original_close(file_descriptor)
        if file_descriptor == read_fd:
            raise RuntimeError("close failed after consuming fd")

    monkeypatch.setattr(os, "close", close_then_fail)
    try:
        with pytest.raises(SystemExit) as failure:
            with reader:
                raise body_error
        assert failure.value is body_error
        assert reader.closed
        _assert_fd_closed(read_fd)
    finally:
        reader.close()
        _close_raw(write_fd)


def test_destructor_closes_live_endpoint_and_suppresses_cleanup_interruptions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    read_fd, write_fd = os.pipe()
    reader = CoordinatorPipeReader.adopt(read_fd)
    reader.__del__()
    assert reader.closed
    _assert_fd_closed(read_fd)
    reader.__del__()
    _close_raw(write_fd)

    forged = object.__new__(CoordinatorPipeReader)
    object.__setattr__(forged, "_closed", False)
    cleanup_interrupt = KeyboardInterrupt("destructor cleanup")

    def interrupt_cleanup(endpoint: object, *, suppress_errors: bool) -> None:
        del endpoint
        assert suppress_errors
        raise cleanup_interrupt

    monkeypatch.setattr(
        coordinator_io._CoordinatorPipeEndpoint,
        "_close_without_lock",
        interrupt_cleanup,
    )
    forged.__del__()
    object.__setattr__(forged, "_closed", True)


@pytest.mark.parametrize("clear_fails", [False, True])
def test_at_fork_child_cleanup_closes_only_live_snapshotted_endpoints_and_releases_guard(
    monkeypatch: pytest.MonkeyPatch,
    clear_fails: bool,
) -> None:
    class FakeEndpoint:
        def __init__(self, file_descriptor: int, *, closed: bool) -> None:
            self._fd = file_descriptor
            self._closed = closed

    class Registry:
        def __init__(self, endpoints: tuple[FakeEndpoint, ...]) -> None:
            self.endpoints = list(endpoints)
            self.clear_calls = 0

        def __iter__(self) -> Any:
            return iter(self.endpoints)

        def clear(self) -> None:
            self.clear_calls += 1
            if clear_fails:
                raise KeyboardInterrupt("registry clear")
            self.endpoints.clear()

    class Guard:
        def __init__(self) -> None:
            self.release_calls = 0

        def release(self) -> None:
            self.release_calls += 1

    closed = FakeEndpoint(70, closed=True)
    first = FakeEndpoint(71, closed=False)
    second = FakeEndpoint(72, closed=False)
    registry = Registry((closed, first, second))
    guard = Guard()
    raw_closes: list[int] = []
    monkeypatch.setattr(coordinator_io, "_LIVE_ENDPOINTS", registry)
    monkeypatch.setattr(coordinator_io, "_FORK_GUARD", guard)
    monkeypatch.setattr(coordinator_io, "_close_raw_fd", raw_closes.append)

    coordinator_io._finish_fork_in_child()

    assert (closed._closed, closed._fd) == (True, 70)
    assert (first._closed, first._fd) == (True, -1)
    assert (second._closed, second._fd) == (True, -1)
    assert raw_closes == [71, 72]
    assert registry.clear_calls == 1
    assert guard.release_calls == 1


def test_private_stdio_routes_and_raw_close_suppression_are_exact(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert coordinator_io._validate_raw_fd(0, allow_stdio=True) == 0
    with pytest.raises(CoordinatorIOValidationError, match="only descriptors"):
        coordinator_io._validate_raw_fd(3, allow_stdio=True)
    assert coordinator_io._is_consumed_fd_candidate(2, allow_stdio=True)
    assert not coordinator_io._is_consumed_fd_candidate(3, allow_stdio=True)

    failure = KeyboardInterrupt("raw close interrupted")
    close_calls: list[int] = []

    def interrupt_close(file_descriptor: int) -> None:
        close_calls.append(file_descriptor)
        raise failure

    monkeypatch.setattr(os, "close", interrupt_close)
    coordinator_io._close_raw_fd(41)
    assert close_calls == [41]


@pytest.mark.parametrize(
    ("fault_site", "error_number", "expected_error"),
    [
        ("inspect", errno.EBADF, CoordinatorIOClosedError),
        ("inspect", errno.EIO, CoordinatorIOOperationError),
        ("configure", errno.EBADF, CoordinatorIOClosedError),
        ("configure", errno.EIO, CoordinatorIOOperationError),
    ],
)
def test_pipe_configuration_oserrors_are_typed_and_sanitized(
    monkeypatch: pytest.MonkeyPatch,
    fault_site: str,
    error_number: int,
    expected_error: type[BaseException],
) -> None:
    read_fd, write_fd = os.pipe()
    failure = _PlainOSError(error_number, "secret descriptor detail")

    def fail_inspection(file_descriptor: int) -> os.stat_result:
        del file_descriptor
        raise failure

    def fail_configuration(file_descriptor: int, inheritable: bool) -> None:
        del file_descriptor, inheritable
        raise failure

    if fault_site == "inspect":
        monkeypatch.setattr(os, "fstat", fail_inspection)
    else:
        monkeypatch.setattr(os, "set_inheritable", fail_configuration)
    try:
        with pytest.raises(expected_error) as caught:
            coordinator_io._configure_pipe(read_fd, readable=True)
        assert caught.value.__cause__ is failure
        assert "secret descriptor detail" not in str(caught.value)
        if isinstance(caught.value, CoordinatorIOOperationError):
            assert caught.value.error_number == error_number
    finally:
        _close_raw(read_fd)
        _close_raw(write_fd)


@pytest.mark.parametrize(("inheritable", "blocking"), [(True, False), (False, True)])
def test_pipe_configuration_rejects_flags_that_do_not_stick(
    monkeypatch: pytest.MonkeyPatch,
    inheritable: bool,
    blocking: bool,
) -> None:
    read_fd, write_fd = os.pipe()
    monkeypatch.setattr(os, "get_inheritable", lambda file_descriptor: inheritable)
    monkeypatch.setattr(os, "get_blocking", lambda file_descriptor: blocking)
    try:
        with pytest.raises(CoordinatorIOOperationError, match="did not retain"):
            coordinator_io._configure_pipe(read_fd, readable=True)
    finally:
        _close_raw(read_fd)
        _close_raw(write_fd)


def test_deadline_rejects_finite_origin_whose_sum_overflows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(coordinator_io, "_monotonic", lambda: sys.float_info.max)
    with pytest.raises(CoordinatorIOOperationError, match="deadline is not finite"):
        coordinator_io._deadline(sys.float_info.max)


def test_endpoint_constructor_token_and_exact_class_guards_precede_fd_touch() -> None:
    with pytest.raises(coordinator_io.CoordinatorIOStateError, match="through adopt"):
        coordinator_io._CoordinatorPipeEndpoint(
            41,
            timeout_seconds=1,
            readable=True,
            allow_stdio=False,
            _token=object(),
        )

    class DerivedReader(CoordinatorPipeReader):
        pass

    class DerivedWriter(CoordinatorPipeWriter):
        pass

    for adoption in (
        lambda: DerivedReader.adopt(41),
        lambda: DerivedReader.adopt_owned_stdio(0),
        lambda: DerivedWriter.adopt(41),
        lambda: DerivedWriter.adopt_owned_stdio(1),
    ):
        with pytest.raises(coordinator_io.CoordinatorIOStateError, match=r"exact v0\.1 class"):
            adoption()

    with pytest.raises(CoordinatorIOValidationError, match="only descriptors"):
        CoordinatorPipeReader.adopt_owned_stdio(41)
    with pytest.raises(CoordinatorIOValidationError, match="only descriptors"):
        CoordinatorPipeWriter.adopt_owned_stdio(41)


def test_adoption_primary_failure_records_guard_release_interruption(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    read_fd, write_fd = os.pipe()
    primary = RuntimeError("setup failed")
    release_interrupt = SystemExit(37)

    class ReleaseInterruptingGuard:
        def acquire(self) -> bool:
            return True

        def release(self) -> None:
            raise release_interrupt

    def fail_setup(file_descriptor: int, *, readable: bool) -> None:
        del file_descriptor, readable
        raise primary

    monkeypatch.setattr(coordinator_io, "_FORK_GUARD", ReleaseInterruptingGuard())
    monkeypatch.setattr(coordinator_io, "_configure_pipe", fail_setup)
    try:
        with pytest.raises(SystemExit) as caught:
            CoordinatorPipeReader.adopt(read_fd)
        assert caught.value is release_interrupt
        _assert_fd_closed(read_fd)
    finally:
        _close_raw(read_fd)
        _close_raw(write_fd)


def test_fork_guard_acquisition_retains_first_of_multiple_interruptions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first = KeyboardInterrupt("first acquire interruption")
    second = SystemExit(39)

    class TwiceInterruptingGuard:
        def __init__(self) -> None:
            self.acquire_calls = 0

        def acquire(self) -> bool:
            self.acquire_calls += 1
            if self.acquire_calls == 1:
                raise first
            if self.acquire_calls == 2:
                raise second
            return True

    guard = TwiceInterruptingGuard()
    monkeypatch.setattr(coordinator_io, "_FORK_GUARD", guard)

    assert coordinator_io._acquire_fork_guard() is first
    assert guard.acquire_calls == 3


def test_adoption_post_setup_release_failure_rolls_back_and_reraises_primary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    read_fd, write_fd = os.pipe()
    release_error = RuntimeError("release failed after setup")

    class ReleaseFailingGuard:
        def acquire(self) -> bool:
            return True

        def release(self) -> None:
            raise release_error

    monkeypatch.setattr(coordinator_io, "_FORK_GUARD", ReleaseFailingGuard())
    try:
        with pytest.raises(RuntimeError) as caught:
            CoordinatorPipeReader.adopt(read_fd)
        assert caught.value is release_error
        _assert_fd_closed(read_fd)
    finally:
        _close_raw(read_fd)
        _close_raw(write_fd)


@pytest.mark.parametrize("failure_stage", ("closed", "fd", "registry", "all"))
def test_rollback_adoption_retains_the_first_mutation_failure(
    monkeypatch: pytest.MonkeyPatch,
    failure_stage: str,
) -> None:
    failures = {
        "close": SystemExit(40),
        "_closed": RuntimeError("closed mutation failed"),
        "_fd": KeyboardInterrupt("fd mutation failed"),
        "registry": SystemExit(41),
    }

    class RollbackProbe:
        failed_attributes: set[str]

        def __init__(self) -> None:
            object.__setattr__(self, "failed_attributes", set())

        def __setattr__(self, name: str, value: object) -> None:
            failed_attributes = self.failed_attributes
            should_fail = failure_stage == "all" or failure_stage == name.removeprefix("_")
            if should_fail and name in ("_closed", "_fd"):
                failed_attributes.add(name)
                raise failures[name]
            object.__setattr__(self, name, value)

    class Registry:
        def discard(self, endpoint: object) -> None:
            del endpoint
            if failure_stage in ("registry", "all"):
                raise failures["registry"]

    monkeypatch.setattr(coordinator_io, "_LIVE_ENDPOINTS", Registry())

    def close_fd(file_descriptor: int) -> None:
        del file_descriptor
        if failure_stage == "all":
            raise failures["close"]

    monkeypatch.setattr(os, "close", close_fd)
    probe = RollbackProbe()

    observed = coordinator_io._CoordinatorPipeEndpoint._rollback_adoption(
        cast(Any, probe),
        41,
        allow_stdio=False,
    )

    if failure_stage == "closed":
        assert observed is failures["_closed"]
    elif failure_stage == "fd":
        assert observed is failures["_fd"]
    elif failure_stage == "registry":
        assert observed is failures["registry"]
    else:
        assert observed is failures["close"]
        assert probe.failed_attributes == {"_closed", "_fd"}


@pytest.mark.parametrize("failure_stage", ("closed", "fd", "all"))
def test_close_without_lock_retains_first_error_and_does_not_skip_raw_close(
    monkeypatch: pytest.MonkeyPatch,
    failure_stage: str,
) -> None:
    failures = {
        "_closed": RuntimeError("closed mutation failed"),
        "_fd": KeyboardInterrupt("fd mutation failed"),
        "registry": SystemExit(43),
        "close": OSError(errno.EIO, "raw close failed"),
    }

    class CloseProbe:
        def __init__(self) -> None:
            object.__setattr__(self, "_closed", False)
            object.__setattr__(self, "_fd", 41)

        def __setattr__(self, name: str, value: object) -> None:
            should_fail = failure_stage == "all" or failure_stage == name.removeprefix("_")
            if should_fail and name in ("_closed", "_fd"):
                raise failures[name]
            object.__setattr__(self, name, value)

    class Guard:
        def __enter__(self) -> Guard:
            return self

        def __exit__(self, *args: object) -> None:
            del args

    class Registry:
        def discard(self, endpoint: object) -> None:
            del endpoint
            if failure_stage == "all":
                raise failures["registry"]

    close_calls: list[int] = []

    def close_fd(file_descriptor: int) -> None:
        close_calls.append(file_descriptor)
        if failure_stage == "all":
            raise failures["close"]

    monkeypatch.setattr(coordinator_io, "_FORK_GUARD", Guard())
    monkeypatch.setattr(coordinator_io, "_LIVE_ENDPOINTS", Registry())
    monkeypatch.setattr(os, "close", close_fd)
    probe = CloseProbe()

    with pytest.raises(BaseException) as caught:
        coordinator_io._CoordinatorPipeEndpoint._close_without_lock(
            cast(Any, probe),
            suppress_errors=False,
        )

    expected = failures["_closed"] if failure_stage in ("closed", "all") else failures["_fd"]
    assert caught.value is expected
    assert close_calls == [41]


def test_guard_exit_failure_runs_second_chance_close_and_suppresses_state_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    guard_error = SystemExit(47)
    mutation_errors = {
        "_closed": RuntimeError("second closed mutation failed"),
        "_fd": KeyboardInterrupt("second fd mutation failed"),
    }

    class SecondMutationFailingProbe:
        assignment_counts: dict[str, int]

        def __init__(self) -> None:
            object.__setattr__(self, "_closed", False)
            object.__setattr__(self, "_fd", 41)
            object.__setattr__(self, "assignment_counts", {"_closed": 0, "_fd": 0})

        def __setattr__(self, name: str, value: object) -> None:
            if name in ("_closed", "_fd"):
                counts = self.assignment_counts
                counts[name] += 1
                if counts[name] == 2:
                    raise mutation_errors[name]
            object.__setattr__(self, name, value)

    class ExitFailingGuard:
        def __enter__(self) -> ExitFailingGuard:
            return self

        def __exit__(self, *args: object) -> None:
            del args
            raise guard_error

    class Registry:
        def discard(self, endpoint: object) -> None:
            del endpoint

    first_closes: list[int] = []
    second_closes: list[int] = []
    monkeypatch.setattr(coordinator_io, "_FORK_GUARD", ExitFailingGuard())
    monkeypatch.setattr(coordinator_io, "_LIVE_ENDPOINTS", Registry())
    monkeypatch.setattr(os, "close", first_closes.append)
    monkeypatch.setattr(coordinator_io, "_close_raw_fd", second_closes.append)
    probe = SecondMutationFailingProbe()

    with pytest.raises(SystemExit) as caught:
        coordinator_io._CoordinatorPipeEndpoint._close_without_lock(
            cast(Any, probe),
            suppress_errors=False,
        )

    assert caught.value is guard_error
    assert first_closes == [41]
    assert second_closes == [41]
    assert probe.assignment_counts == {"_closed": 2, "_fd": 2}


def test_poison_suppresses_cleanup_baseexception() -> None:
    failure = KeyboardInterrupt("poison cleanup interrupted")

    class PoisonProbe:
        def _close_without_lock(self, *, suppress_errors: bool) -> None:
            assert suppress_errors
            raise failure

    coordinator_io._CoordinatorPipeEndpoint._poison_without_lock(cast(Any, PoisonProbe()))


def test_context_manager_normal_exit_closes_endpoint() -> None:
    read_fd, write_fd = os.pipe()
    reader = CoordinatorPipeReader.adopt(read_fd)
    try:
        with reader as entered:
            assert entered is reader
            assert entered.fileno() == read_fd
        assert reader.closed
        _assert_fd_closed(read_fd)
    finally:
        reader.close()
        _close_raw(write_fd)


def test_lifecycle_total_cap_and_codec_limit_fail_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    encoded = encode_coordinator_lifecycle_frame(_frame())
    read_fd, write_fd = os.pipe()
    reader = CoordinatorPipeReader.adopt(read_fd)
    monkeypatch.setattr(
        coordinator_io,
        "MAX_COORDINATOR_LIFECYCLE_FRAME_BYTES",
        COORDINATOR_LIFECYCLE_HEADER_BYTES,
    )
    try:
        assert os.write(write_fd, encoded) == len(encoded)
        with pytest.raises(CoordinatorIOLimitError, match="frame claim"):
            reader.recv_lifecycle()
        assert reader.closed
        _assert_fd_closed(read_fd)
    finally:
        reader.close()
        _close_raw(write_fd)

    read_fd, write_fd = os.pipe()
    reader = CoordinatorPipeReader.adopt(read_fd)
    codec_failure = CoordinatorLifecycleLimitError("codec limit")

    def fail_decode(value: bytes) -> CoordinatorLifecycleFrame:
        del value
        raise codec_failure

    monkeypatch.setattr(
        coordinator_io,
        "MAX_COORDINATOR_LIFECYCLE_FRAME_BYTES",
        len(encoded),
    )
    monkeypatch.setattr(coordinator_io, "decode_coordinator_lifecycle_frame", fail_decode)
    try:
        assert os.write(write_fd, encoded) == len(encoded)
        with pytest.raises(CoordinatorIOLimitError, match="closed wire byte budget") as caught:
            reader.recv_lifecycle()
        assert caught.value.__cause__ is codec_failure
        assert reader.closed
        _assert_fd_closed(read_fd)
    finally:
        reader.close()
        _close_raw(write_fd)


def test_at_fork_child_suppresses_endpoint_state_assignment_failures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    failures = {
        "_closed": RuntimeError("child closed mutation failed"),
        "_fd": KeyboardInterrupt("child fd mutation failed"),
    }

    class AssignmentFailingEndpoint:
        _closed: bool
        _fd: int

        def __init__(self) -> None:
            object.__setattr__(self, "_closed", False)
            object.__setattr__(self, "_fd", 71)

        def __setattr__(self, name: str, value: object) -> None:
            if name in failures:
                raise failures[name]
            object.__setattr__(self, name, value)

    class Registry:
        def __init__(self, endpoint: AssignmentFailingEndpoint) -> None:
            self.endpoint = endpoint
            self.clear_calls = 0

        def __iter__(self) -> Any:
            return iter((self.endpoint,))

        def clear(self) -> None:
            self.clear_calls += 1

    class Guard:
        def __init__(self) -> None:
            self.release_calls = 0

        def release(self) -> None:
            self.release_calls += 1

    endpoint = AssignmentFailingEndpoint()
    registry = Registry(endpoint)
    guard = Guard()
    raw_closes: list[int] = []
    monkeypatch.setattr(coordinator_io, "_LIVE_ENDPOINTS", registry)
    monkeypatch.setattr(coordinator_io, "_FORK_GUARD", guard)
    monkeypatch.setattr(coordinator_io, "_close_raw_fd", raw_closes.append)

    coordinator_io._finish_fork_in_child()

    assert endpoint._closed is False
    assert endpoint._fd == 71
    assert raw_closes == [71]
    assert registry.clear_calls == 1
    assert guard.release_calls == 1


def test_module_is_torch_free_in_a_fresh_isolated_interpreter() -> None:
    source_path = os.fspath(Path(__file__).parents[1] / "src")
    command = (
        sys.executable,
        "-I",
        "-B",
        "-c",
        (
            "import sys; "
            f"sys.path.insert(0, {source_path!r}); "
            "import shardlift.coordinator_io; "
            "assert 'torch' not in sys.modules"
        ),
    )
    completed = subprocess.run(command, check=False, capture_output=True, text=True)
    assert completed.returncode == 0, completed.stderr
