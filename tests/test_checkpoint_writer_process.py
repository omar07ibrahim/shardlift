from __future__ import annotations

import hashlib
import os
import signal
import socket
import stat
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal

import pytest
from helpers.checkpoint_fixture import (
    RUN_ID,
    initialize_store_root,
    install_candidate,
    install_latest,
    make_latest,
    make_writer_process_case,
)

from shardlift.checkpoint_authority import CheckpointCandidate, CheckpointExpectations
from shardlift.checkpoint_faults import (
    FAULT_ACK_BYTES,
    FAULT_EVENT_MAX_BYTES,
    CheckpointBarrier,
    CheckpointFaultEvent,
    decode_fault_event,
)
from shardlift.checkpoint_fs import DIRECTORY_MODE, REGULAR_FILE_MODE
from shardlift.checkpoint_schema import (
    CommitLocator,
    ManifestLocator,
    ObjectLocator,
    TensorObject,
    commit_sha256,
    encode_commit,
    encode_latest,
    encode_manifest,
    encode_object_frame,
    manifest_sha256,
    object_sha256,
)

pytestmark = [pytest.mark.process, pytest.mark.slow]

Scenario = Literal["genesis", "advance"]
ExpectedHead = Literal["missing", "old", "new"]
ExpectedPointer = Literal["missing", "stale", "current"]
CheckpointCase = tuple[CheckpointExpectations, CheckpointCandidate, CheckpointCandidate]

_REPOSITORY_ROOT: Final = Path(__file__).resolve().parents[1]
_HELPER_PATH: Final = (Path(__file__).parent / "helpers" / "checkpoint_writer_exec.py").resolve()
_PROCESS_DEADLINE_SECONDS: Final = 120.0
_REAP_TIMEOUT_SECONDS: Final = 10.0
_RECOVERY_TIMEOUT_SECONDS: Final = 30.0
_MAX_CHILD_STDERR_BYTES: Final = 64 * 1024
_LOWER_HEX: Final = frozenset("0123456789abcdef")

_OBJECT_BARRIERS: Final = frozenset(
    (
        CheckpointBarrier.OBJECT_MID_WRITE,
        CheckpointBarrier.OBJECT_AFTER_FILE_FSYNC,
        CheckpointBarrier.OBJECT_AFTER_INSTALL,
        CheckpointBarrier.OBJECT_AFTER_DIRECTORY_FSYNC,
    )
)
_PRE_POINTER_BARRIERS: Final = frozenset(
    barrier
    for barrier in CheckpointBarrier
    if barrier
    not in (
        CheckpointBarrier.LATEST_AFTER_RENAME,
        CheckpointBarrier.LATEST_AFTER_DIRECTORY_FSYNC,
    )
)


@dataclass(frozen=True, slots=True)
class _KillCase:
    barrier: CheckpointBarrier
    expected_head: ExpectedHead
    expected_pointer: ExpectedPointer


_ADVANCE_CASES: Final = tuple(
    _KillCase(
        barrier=barrier,
        expected_head=(
            "old"
            if barrier
            in (
                CheckpointBarrier.STAGING_CREATED,
                CheckpointBarrier.OBJECT_MID_WRITE,
                CheckpointBarrier.OBJECT_AFTER_FILE_FSYNC,
                CheckpointBarrier.OBJECT_AFTER_INSTALL,
                CheckpointBarrier.OBJECT_AFTER_DIRECTORY_FSYNC,
                CheckpointBarrier.MANIFEST_AFTER_FILE_FSYNC,
                CheckpointBarrier.MANIFEST_AFTER_RENAME,
                CheckpointBarrier.MANIFEST_AFTER_DIRECTORY_FSYNC,
                CheckpointBarrier.COMMIT_MID_WRITE,
                CheckpointBarrier.COMMIT_AFTER_FILE_FSYNC,
            )
            else "new"
        ),
        expected_pointer=(
            "current"
            if barrier
            in (
                CheckpointBarrier.STAGING_CREATED,
                CheckpointBarrier.OBJECT_MID_WRITE,
                CheckpointBarrier.OBJECT_AFTER_FILE_FSYNC,
                CheckpointBarrier.OBJECT_AFTER_INSTALL,
                CheckpointBarrier.OBJECT_AFTER_DIRECTORY_FSYNC,
                CheckpointBarrier.MANIFEST_AFTER_FILE_FSYNC,
                CheckpointBarrier.MANIFEST_AFTER_RENAME,
                CheckpointBarrier.MANIFEST_AFTER_DIRECTORY_FSYNC,
                CheckpointBarrier.COMMIT_MID_WRITE,
                CheckpointBarrier.COMMIT_AFTER_FILE_FSYNC,
            )
            else "current"
            if barrier
            in (
                CheckpointBarrier.LATEST_AFTER_RENAME,
                CheckpointBarrier.LATEST_AFTER_DIRECTORY_FSYNC,
            )
            else "stale"
        ),
    )
    for barrier in CheckpointBarrier
)

_GENESIS_CASES: Final = (
    _KillCase(CheckpointBarrier.STAGING_CREATED, "missing", "missing"),
    _KillCase(CheckpointBarrier.COMMIT_AFTER_RENAME, "new", "missing"),
    _KillCase(CheckpointBarrier.LATEST_MID_WRITE, "new", "missing"),
    _KillCase(CheckpointBarrier.LATEST_AFTER_RENAME, "new", "current"),
)


@pytest.fixture(scope="module")
def checkpoint_case() -> CheckpointCase:
    expectations, genesis, child = make_writer_process_case()
    sentinel_payloads = tuple(
        checkpoint_object.payload
        for candidate in (genesis, child)
        for checkpoint_object in candidate.objects
    )
    assert len(set(sentinel_payloads)) == len(sentinel_payloads)
    return expectations, genesis, child


def _initialized_root(
    tmp_path: Path,
    *,
    scenario: Scenario,
    genesis: CheckpointCandidate,
) -> Path:
    root = (tmp_path / "checkpoint").resolve()
    initialize_store_root(root)
    if scenario == "advance":
        install_candidate(root, genesis)
        install_latest(root, make_latest(genesis))
    return root


def _simple_event(barrier: CheckpointBarrier, generation: int) -> CheckpointFaultEvent:
    return CheckpointFaultEvent(
        barrier=barrier,
        generation=generation,
        occurrence=0,
    )


def _object_event(
    barrier: CheckpointBarrier,
    generation: int,
    checkpoint_object: TensorObject,
) -> CheckpointFaultEvent:
    return CheckpointFaultEvent(
        barrier=barrier,
        generation=generation,
        occurrence=0,
        ordinal=checkpoint_object.header.ordinal,
        object_kind=checkpoint_object.header.object_kind,
    )


def _expected_events(candidate: CheckpointCandidate) -> tuple[CheckpointFaultEvent, ...]:
    generation = candidate.commit.generation
    events = [_simple_event(CheckpointBarrier.STAGING_CREATED, generation)]
    for checkpoint_object in candidate.objects:
        for barrier in (
            CheckpointBarrier.OBJECT_MID_WRITE,
            CheckpointBarrier.OBJECT_AFTER_FILE_FSYNC,
            CheckpointBarrier.OBJECT_AFTER_INSTALL,
            CheckpointBarrier.OBJECT_AFTER_DIRECTORY_FSYNC,
        ):
            events.append(_object_event(barrier, generation, checkpoint_object))
    for barrier in (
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
    ):
        events.append(_simple_event(barrier, generation))
    return tuple(events)


def _object_for_barrier(
    candidate: CheckpointCandidate,
    barrier: CheckpointBarrier,
) -> TensorObject:
    if barrier is CheckpointBarrier.OBJECT_MID_WRITE:
        return next(item for item in candidate.objects if item.header.object_kind == "parameter")
    if barrier is CheckpointBarrier.OBJECT_AFTER_FILE_FSYNC:
        first_moments = tuple(
            item for item in candidate.objects if item.header.object_kind == "first_moment"
        )
        return first_moments[len(first_moments) // 2]
    second_moments = tuple(
        item for item in candidate.objects if item.header.object_kind == "second_moment"
    )
    return second_moments[-1]


def _target_event(
    candidate: CheckpointCandidate,
    barrier: CheckpointBarrier,
) -> CheckpointFaultEvent:
    if barrier in _OBJECT_BARRIERS:
        return _object_event(
            barrier,
            candidate.commit.generation,
            _object_for_barrier(candidate, barrier),
        )
    return _simple_event(barrier, candidate.commit.generation)


def _spawn_writer(
    root: Path,
    *,
    scenario: Scenario,
) -> tuple[subprocess.Popen[bytes], socket.socket]:
    parent_endpoint, child_endpoint = socket.socketpair(
        socket.AF_UNIX,
        socket.SOCK_SEQPACKET,
    )
    child_fd = child_endpoint.fileno()
    argv = (
        sys.executable,
        "-I",
        "-B",
        os.fspath(_HELPER_PATH),
        "--mode",
        "publish",
        "--scenario",
        scenario,
        "--root",
        os.fspath(root),
        "--control-fd",
        str(child_fd),
    )
    try:
        process = subprocess.Popen(
            argv,
            shell=False,
            cwd=_REPOSITORY_ROOT,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            close_fds=True,
            pass_fds=(child_fd,),
            bufsize=0,
        )
    except BaseException:
        parent_endpoint.close()
        child_endpoint.close()
        raise
    child_endpoint.close()
    return process, parent_endpoint


def _abort_and_reap(process: subprocess.Popen[bytes]) -> None:
    if process.poll() is None:
        process.kill()
    try:
        process.communicate(timeout=_REAP_TIMEOUT_SECONDS)
    except subprocess.TimeoutExpired:
        process.kill()
        process.communicate(timeout=_REAP_TIMEOUT_SECONDS)


def _kill_at_event(
    process: subprocess.Popen[bytes],
    endpoint: socket.socket,
    *,
    expected_events: tuple[CheckpointFaultEvent, ...],
    target: CheckpointFaultEvent,
) -> tuple[CheckpointFaultEvent, ...]:
    deadline = time.monotonic() + _PROCESS_DEADLINE_SECONDS
    observed: list[CheckpointFaultEvent] = []
    killed = False
    stderr = b""
    try:
        for expected in expected_events:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise AssertionError(f"writer did not reach {target.barrier.value} before deadline")
            endpoint.settimeout(remaining)
            packet, ancillary, message_flags, _address = endpoint.recvmsg(FAULT_EVENT_MAX_BYTES + 1)
            assert packet, f"writer closed control channel before {target.barrier.value}"
            assert not ancillary
            truncated = getattr(socket, "MSG_TRUNC", 0) | getattr(socket, "MSG_CTRUNC", 0)
            assert message_flags & truncated == 0
            assert len(packet) <= FAULT_EVENT_MAX_BYTES
            event = decode_fault_event(packet)
            observed.append(event)
            assert event == expected
            if event == target:
                assert process.poll() is None
                os.kill(process.pid, signal.SIGKILL)
                killed = True
                break
            acknowledgement = hashlib.sha256(packet).digest()
            assert len(acknowledgement) == FAULT_ACK_BYTES
            assert endpoint.send(acknowledgement) == FAULT_ACK_BYTES
        assert killed, f"target event {target} was absent from the expected writer sequence"
        _stdout, captured_stderr = process.communicate(timeout=_REAP_TIMEOUT_SECONDS)
        stderr = b"" if captured_stderr is None else captured_stderr
    except BaseException:
        _abort_and_reap(process)
        raise
    finally:
        endpoint.close()

    assert process.returncode == -signal.SIGKILL, stderr.decode("utf-8", errors="replace")
    assert len(stderr) <= _MAX_CHILD_STDERR_BYTES
    with pytest.raises(ChildProcessError):
        os.waitpid(process.pid, os.WNOHANG)
    return tuple(observed)


def _run_fresh_recovery(
    root: Path,
    *,
    scenario: Scenario,
    expected_head: ExpectedHead,
    expected_pointer: ExpectedPointer,
) -> None:
    completed = subprocess.run(
        (
            sys.executable,
            "-I",
            "-B",
            os.fspath(_HELPER_PATH),
            "--mode",
            "recover",
            "--scenario",
            scenario,
            "--root",
            os.fspath(root),
            "--expected-head",
            expected_head,
            "--expected-pointer",
            expected_pointer,
        ),
        shell=False,
        cwd=_REPOSITORY_ROOT,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        check=False,
        timeout=_RECOVERY_TIMEOUT_SECONDS,
    )
    assert len(completed.stderr) <= _MAX_CHILD_STDERR_BYTES
    assert completed.returncode == 0, completed.stderr.decode("utf-8", errors="replace")
    assert completed.stdout == b""


def _assert_directory(path: Path) -> None:
    metadata = path.lstat()
    assert stat.S_ISDIR(metadata.st_mode)
    assert stat.S_IMODE(metadata.st_mode) == DIRECTORY_MODE
    assert metadata.st_uid == os.geteuid()
    assert metadata.st_nlink >= 2


def _assert_regular_bytes(path: Path, expected: bytes) -> None:
    metadata = path.lstat()
    assert stat.S_ISREG(metadata.st_mode)
    assert stat.S_IMODE(metadata.st_mode) == REGULAR_FILE_MODE
    assert metadata.st_uid == os.geteuid()
    assert metadata.st_nlink == 1
    assert path.read_bytes() == expected


def _assert_strict_prefix(path: Path, expected: bytes) -> None:
    payload = path.read_bytes()
    split = max(1, len(expected) // 2)
    assert payload == expected[:split]
    assert 0 < len(payload) < len(expected)
    _assert_regular_bytes(path, payload)


def _staging_transaction(root: Path, candidate: CheckpointCandidate) -> Path:
    transactions = tuple((root / "staging").iterdir())
    assert len(transactions) == 1
    transaction = transactions[0]
    _assert_directory(transaction)
    prefix = f"{RUN_ID}-{candidate.commit.generation:020d}-"
    assert transaction.name.startswith(prefix)
    nonce = transaction.name[len(prefix) :]
    assert len(nonce) == 32
    assert set(nonce) <= _LOWER_HEX
    return transaction


def _assert_prior_latest(
    root: Path,
    previous: CheckpointCandidate | None,
) -> None:
    latest_path = root / "refs" / "LATEST"
    if previous is None:
        assert not latest_path.exists()
        return
    _assert_regular_bytes(latest_path, encode_latest(make_latest(previous)))


def _assert_physical_evidence(
    root: Path,
    *,
    candidate: CheckpointCandidate,
    previous: CheckpointCandidate | None,
    target: CheckpointFaultEvent,
) -> None:
    transaction = _staging_transaction(root, candidate)
    barrier = target.barrier

    if barrier in _PRE_POINTER_BARRIERS:
        _assert_prior_latest(root, previous)

    if barrier is CheckpointBarrier.STAGING_CREATED:
        assert tuple(transaction.iterdir()) == ()
        return

    if barrier in _OBJECT_BARRIERS:
        checkpoint_object = next(
            item
            for item in candidate.objects
            if item.header.ordinal == target.ordinal
            and item.header.object_kind == target.object_kind
        )
        encoded = encode_object_frame(checkpoint_object)
        locator = ObjectLocator(object_sha256=object_sha256(encoded))
        staged = transaction / f"object-{locator.object_sha256}.tmp"
        installed = root / "objects" / "sha256" / locator.fanout / locator.object_name
        if barrier is CheckpointBarrier.OBJECT_MID_WRITE:
            _assert_strict_prefix(staged, encoded)
        elif barrier is CheckpointBarrier.OBJECT_AFTER_FILE_FSYNC:
            _assert_regular_bytes(staged, encoded)
        else:
            assert not staged.exists()
            _assert_regular_bytes(installed, encoded)
            _assert_directory(installed.parent)
        return

    manifest_bytes = encode_manifest(candidate.manifest)
    manifest_locator = ManifestLocator(
        generation=candidate.manifest.generation,
        manifest_sha256=manifest_sha256(manifest_bytes),
    )
    staged_manifest = transaction / f"manifest-{manifest_locator.manifest_sha256}.json.tmp"
    installed_manifest = root / "manifests" / manifest_locator.filename
    if barrier is CheckpointBarrier.MANIFEST_AFTER_FILE_FSYNC:
        _assert_regular_bytes(staged_manifest, manifest_bytes)
        return
    if barrier in (
        CheckpointBarrier.MANIFEST_AFTER_RENAME,
        CheckpointBarrier.MANIFEST_AFTER_DIRECTORY_FSYNC,
    ):
        assert not staged_manifest.exists()
        _assert_regular_bytes(installed_manifest, manifest_bytes)
        return

    commit_bytes = encode_commit(candidate.commit)
    commit_locator = CommitLocator(
        generation=candidate.commit.generation,
        commit_sha256=commit_sha256(commit_bytes),
    )
    staged_commit = transaction / f"commit-{commit_locator.commit_sha256}.json.tmp"
    installed_commit = root / "commits" / commit_locator.filename
    if barrier is CheckpointBarrier.COMMIT_MID_WRITE:
        _assert_strict_prefix(staged_commit, commit_bytes)
        return
    if barrier is CheckpointBarrier.COMMIT_AFTER_FILE_FSYNC:
        _assert_regular_bytes(staged_commit, commit_bytes)
        return
    if barrier in (
        CheckpointBarrier.COMMIT_AFTER_RENAME,
        CheckpointBarrier.COMMIT_AFTER_DIRECTORY_FSYNC,
    ):
        assert not staged_commit.exists()
        _assert_regular_bytes(installed_commit, commit_bytes)
        return

    _assert_regular_bytes(installed_commit, commit_bytes)
    latest_bytes = encode_latest(make_latest(candidate))
    temporary_refs = tuple(
        path for path in (root / "refs").iterdir() if path.name.startswith(".LATEST-")
    )
    if barrier is CheckpointBarrier.LATEST_MID_WRITE:
        assert len(temporary_refs) == 1
        _assert_strict_prefix(temporary_refs[0], latest_bytes)
        return
    if barrier is CheckpointBarrier.LATEST_AFTER_FILE_FSYNC:
        assert len(temporary_refs) == 1
        _assert_regular_bytes(temporary_refs[0], latest_bytes)
        return
    assert barrier in (
        CheckpointBarrier.LATEST_AFTER_RENAME,
        CheckpointBarrier.LATEST_AFTER_DIRECTORY_FSYNC,
    )
    assert temporary_refs == ()
    _assert_regular_bytes(root / "refs" / "LATEST", latest_bytes)


@pytest.mark.parametrize(
    "kill_case",
    _ADVANCE_CASES,
    ids=lambda item: item.barrier.value.lower(),
)
def test_external_sigkill_at_every_publication_barrier_recovers_exact_old_or_new_head(
    tmp_path: Path,
    checkpoint_case: CheckpointCase,
    kill_case: _KillCase,
) -> None:
    _expectations, genesis, child = checkpoint_case
    root = _initialized_root(tmp_path, scenario="advance", genesis=genesis)
    events = _expected_events(child)
    target = _target_event(child, kill_case.barrier)
    process, endpoint = _spawn_writer(root, scenario="advance")

    observed = _kill_at_event(
        process,
        endpoint,
        expected_events=events,
        target=target,
    )

    assert observed == events[: events.index(target) + 1]
    _assert_physical_evidence(
        root,
        candidate=child,
        previous=genesis,
        target=target,
    )
    _run_fresh_recovery(
        root,
        scenario="advance",
        expected_head=kill_case.expected_head,
        expected_pointer=kill_case.expected_pointer,
    )


@pytest.mark.parametrize(
    "kill_case",
    _GENESIS_CASES,
    ids=lambda item: f"genesis-{item.barrier.value.lower()}",
)
def test_external_sigkill_genesis_sentinels_cover_empty_and_first_head_boundaries(
    tmp_path: Path,
    checkpoint_case: CheckpointCase,
    kill_case: _KillCase,
) -> None:
    _expectations, genesis, _child = checkpoint_case
    root = _initialized_root(tmp_path, scenario="genesis", genesis=genesis)
    events = _expected_events(genesis)
    target = _target_event(genesis, kill_case.barrier)
    process, endpoint = _spawn_writer(root, scenario="genesis")

    observed = _kill_at_event(
        process,
        endpoint,
        expected_events=events,
        target=target,
    )

    assert observed == events[: events.index(target) + 1]
    _assert_physical_evidence(
        root,
        candidate=genesis,
        previous=None,
        target=target,
    )
    _run_fresh_recovery(
        root,
        scenario="genesis",
        expected_head=kill_case.expected_head,
        expected_pointer=kill_case.expected_pointer,
    )
