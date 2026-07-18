from __future__ import annotations

import binascii
import hashlib
import os
import struct
import sys
from dataclasses import FrozenInstanceError, fields, replace
from pathlib import Path
from typing import Any, TypedDict, cast

import pytest

from shardlift.canonical import JSONValue, decode_canonical_json, encode_canonical_json
from shardlift.coordinator_wire import (
    COORDINATOR_CONFIG_SCHEMA,
    COORDINATOR_LIFECYCLE_HEADER_BYTES,
    COORDINATOR_LIFECYCLE_MAGIC,
    COORDINATOR_LIFECYCLE_VERSION,
    MAX_COORDINATOR_CANDIDATE_BYTES,
    MAX_COORDINATOR_CONFIG_BYTES,
    MAX_COORDINATOR_LIFECYCLE_FRAME_BYTES,
    MAX_COORDINATOR_LIFECYCLE_JSON_BYTES,
    ChannelEvidenceLifecyclePayload,
    CommitGoLifecyclePayload,
    CommittedLifecyclePayload,
    CoordinatorConfigError,
    CoordinatorLifecycleChecksumError,
    CoordinatorLifecycleDirection,
    CoordinatorLifecycleError,
    CoordinatorLifecycleFrame,
    CoordinatorLifecycleKind,
    CoordinatorLifecycleLimitError,
    CoordinatorLifecycleSequence,
    CoordinatorLifecycleTranscript,
    CoordinatorProcessConfig,
    CoordinatorRecoverySource,
    DoneLifecyclePayload,
    PreparedResultLifecyclePayload,
    ReadyLifecyclePayload,
    RosterLifecyclePayload,
    WorkerRosterEntry,
    WorkersAcceptedLifecyclePayload,
    coordinator_argv,
    coordinator_roster_sha256,
    decode_coordinator_config,
    decode_coordinator_lifecycle_frame,
    encode_coordinator_config,
    encode_coordinator_lifecycle_frame,
    lifecycle_kind_direction,
    lifecycle_kind_sequence,
)

RUN_ID = "a" * 64
SESSION_ID = "b" * 32
DATASET_SHA256 = "c" * 64
CONFIG_SHA256 = "d" * 64
WORKLOAD_SHA256 = "e" * 64
MODEL_SHA256 = "f" * 64
PRIOR_SHA256 = "1" * 64
ROSTER_EVIDENCE_SHA256 = "2" * 64
ACCEPTED_SHA256 = "3" * 64
CANDIDATE_SHA256 = "4" * 64
CHANNEL_SHA256 = "5" * 64

_PREFIX = struct.Struct(">8sBBHIQ")
_CRC = struct.Struct(">I")


def _recovery(**changes: object) -> CoordinatorRecoverySource:
    values: dict[str, object] = {
        "checkpoint_root": Path("/tmp/shardlift-checkpoint"),
        "minimum_generation": 3,
        "required_ancestor_commit_sha256": "6" * 64,
        "expected_generation": 4,
        "expected_global_step": 7,
        "expected_commit_sha256": "7" * 64,
        "expected_manifest_sha256": "8" * 64,
        "expected_logical_state_sha256": "9" * 64,
    }
    values.update(changes)
    return CoordinatorRecoverySource(**cast(Any, values))


def _config(**changes: object) -> CoordinatorProcessConfig:
    values: dict[str, object] = {
        "runtime_directory": Path("/tmp/shardlift-runtime"),
        "cache_directory": Path("/tmp/shardlift-cache"),
        "supervisor_pid": 4321,
        "supervisor_uid": 1000,
        "supervisor_gid": 1001,
        "run_id": RUN_ID,
        "session_id": SESSION_ID,
        "membership_epoch": 5,
        "world_size": 4,
        "subset_count": 9_600,
        "run_seed": 211,
        "model_seed": 307,
        "timeout_seconds": 2.5,
        "dataset_sha256": DATASET_SHA256,
        "config_sha256": CONFIG_SHA256,
        "workload_sha256": WORKLOAD_SHA256,
        "recovery": None,
    }
    values.update(changes)
    return CoordinatorProcessConfig(**cast(Any, values))


def _config_document(config: CoordinatorProcessConfig) -> dict[str, JSONValue]:
    value = decode_canonical_json(encode_coordinator_config(config))
    assert type(value) is dict
    return value


def _workers(world_size: int = 4) -> tuple[WorkerRosterEntry, ...]:
    return tuple(
        WorkerRosterEntry(rank=rank, pid=5000 + rank, uid=1000, gid=1001)
        for rank in range(world_size)
    )


def _roster_payload(world_size: int = 4) -> RosterLifecyclePayload:
    workers = _workers(world_size)
    digest = coordinator_roster_sha256(
        run_id=RUN_ID,
        session_id=SESSION_ID,
        membership_epoch=5,
        world_size=world_size,
        workers=workers,
    )
    return RosterLifecyclePayload(
        run_id=RUN_ID,
        session_id=SESSION_ID,
        membership_epoch=5,
        world_size=world_size,
        roster_sha256=digest,
        workers=workers,
    )


class _CommonPayload(TypedDict):
    run_id: str
    session_id: str
    membership_epoch: int
    world_size: int


def _payload(kind: CoordinatorLifecycleKind) -> object:
    common: _CommonPayload = {
        "run_id": RUN_ID,
        "session_id": SESSION_ID,
        "membership_epoch": 5,
        "world_size": 4,
    }
    if kind is CoordinatorLifecycleKind.READY:
        return ReadyLifecyclePayload(
            coordinator_pid=4322,
            coordinator_uid=1000,
            coordinator_gid=1001,
            socket_path="/tmp/shardlift-runtime/workers.sock",
            socket_device=33,
            socket_inode=44,
            model_schema_sha256=MODEL_SHA256,
            prior_global_step=7,
            prior_cursor_epoch=1,
            prior_cursor_batch=2,
            prior_logical_state_sha256=PRIOR_SHA256,
            restore_required=True,
            **common,
        )
    if kind is CoordinatorLifecycleKind.WORKERS_ACCEPTED:
        return WorkersAcceptedLifecyclePayload(
            coordinator_pid=4322,
            roster_sha256=_roster_payload().roster_sha256,
            accepted_evidence_sha256=ACCEPTED_SHA256,
            **common,
        )
    if kind is CoordinatorLifecycleKind.PREPARED_RESULT:
        return PreparedResultLifecyclePayload(
            coordinator_pid=4322,
            candidate_sha256=CANDIDATE_SHA256,
            candidate_bytes=MAX_COORDINATOR_CANDIDATE_BYTES,
            **common,
        )
    if kind is CoordinatorLifecycleKind.COMMITTED:
        return CommittedLifecyclePayload(
            coordinator_pid=4322,
            candidate_sha256=CANDIDATE_SHA256,
            **common,
        )
    if kind is CoordinatorLifecycleKind.CHANNEL_EVIDENCE:
        return ChannelEvidenceLifecyclePayload(
            coordinator_pid=4322,
            candidate_sha256=CANDIDATE_SHA256,
            roster_sha256=_roster_payload().roster_sha256,
            accepted_evidence_sha256=ACCEPTED_SHA256,
            channel_evidence_sha256=CHANNEL_SHA256,
            channel_evidence_bytes=1024,
            **common,
        )
    if kind is CoordinatorLifecycleKind.DONE:
        return DoneLifecyclePayload(
            coordinator_pid=4322,
            candidate_sha256=CANDIDATE_SHA256,
            **common,
        )
    if kind is CoordinatorLifecycleKind.ROSTER:
        return _roster_payload()
    return CommitGoLifecyclePayload(candidate_sha256=CANDIDATE_SHA256, **common)


def _frame(kind: CoordinatorLifecycleKind) -> CoordinatorLifecycleFrame:
    return CoordinatorLifecycleFrame(
        kind=kind,
        sequence=lifecycle_kind_sequence(kind),
        payload=cast(Any, _payload(kind)),
    )


@pytest.fixture(scope="module")
def transcript_material() -> tuple[ReadyLifecyclePayload, bytes, Any]:
    from shardlift.adamw import AdamWHyperparameters
    from shardlift.coordinator_candidate import (
        PreparedCandidateExpectations,
        encode_prepared_candidate,
    )
    from shardlift.distributed_step import PreparedStepCandidate
    from shardlift.ledger import DataLedger
    from shardlift.messages import step_cursor_sha256
    from shardlift.model_spec import ModelSpec
    from shardlift.state_roots import (
        ChunkPayload,
        StateRootRegistry,
        TensorAdamWChunkState,
        logical_run_state_root,
        model_state_root_from_chunks,
        optimizer_state_root,
        training_state_root_from_payloads,
    )

    ledger = DataLedger(
        tuple(range(96)),
        run_seed=17,
        dataset_sha256=DATASET_SHA256,
        config_sha256=CONFIG_SHA256,
    )
    registry = StateRootRegistry(model_spec=ModelSpec())
    hyperparameters = AdamWHyperparameters()
    prior_cursor = ledger.initial_cursor()
    plan = ledger.plan(prior_cursor, world_size=4)
    states = tuple(
        TensorAdamWChunkState(
            chunk_id=chunk.chunk_id,
            parameter=struct.pack("<f", 0.25) * (chunk.element_end - chunk.element_start),
            first_moment=struct.pack("<f", 0.125) * (chunk.element_end - chunk.element_start),
            second_moment=struct.pack("<f", 0.5) * (chunk.element_end - chunk.element_start),
            step=1,
        )
        for chunk in registry.chunks
    )
    model_chunks = tuple(ChunkPayload(state.chunk_id, state.parameter) for state in states)
    model_root = model_state_root_from_chunks(model_chunks, registry)
    optimizer_root = optimizer_state_root(states, registry, hyperparameters)
    training_root = training_state_root_from_payloads(
        model_chunks,
        states,
        registry,
        hyperparameters,
    )
    logical_root = logical_run_state_root(
        run_id=RUN_ID,
        config_sha256=CONFIG_SHA256,
        dataset_sha256=DATASET_SHA256,
        model_schema_sha256=registry.model_schema_sha256,
        global_step=1,
        next_cursor_sha256=step_cursor_sha256(
            epoch=plan.next_cursor.epoch,
            batch=plan.next_cursor.batch,
        ),
        model_root=model_root,
        optimizer_root=optimizer_root,
    )
    candidate = PreparedStepCandidate(
        global_step=1,
        next_cursor=plan.next_cursor,
        states=states,
        model_root=model_root,
        optimizer_root=optimizer_root,
        training_root=training_root,
        logical_root=logical_root,
    )
    expectations = PreparedCandidateExpectations(
        coordinator_pid=4322,
        run_id=RUN_ID,
        session_id=SESSION_ID,
        membership_epoch=5,
        world_size=4,
        config_sha256=CONFIG_SHA256,
        dataset_sha256=DATASET_SHA256,
        prior_global_step=0,
        prior_cursor=prior_cursor,
        prior_logical_root=PRIOR_SHA256,
        ledger=ledger,
        registry=registry,
        hyperparameters=hyperparameters,
    )
    ready = ReadyLifecyclePayload(
        coordinator_pid=4322,
        coordinator_uid=1000,
        coordinator_gid=1001,
        run_id=RUN_ID,
        session_id=SESSION_ID,
        membership_epoch=5,
        world_size=4,
        socket_path="/tmp/shardlift-runtime/workers.sock",
        socket_device=33,
        socket_inode=44,
        model_schema_sha256=registry.model_schema_sha256,
        prior_global_step=0,
        prior_cursor_epoch=prior_cursor.epoch,
        prior_cursor_batch=prior_cursor.batch,
        prior_logical_state_sha256=PRIOR_SHA256,
        restore_required=False,
    )
    return ready, encode_prepared_candidate(candidate, expectations), expectations


def _authority_frames(
    ready: ReadyLifecyclePayload,
    candidate: bytes,
    evidence: bytes,
) -> dict[CoordinatorLifecycleKind, CoordinatorLifecycleFrame]:
    workers = _workers(ready.world_size)
    roster_sha256 = coordinator_roster_sha256(
        run_id=ready.run_id,
        session_id=ready.session_id,
        membership_epoch=ready.membership_epoch,
        world_size=ready.world_size,
        workers=workers,
    )
    common: _CommonPayload = {
        "run_id": ready.run_id,
        "session_id": ready.session_id,
        "membership_epoch": ready.membership_epoch,
        "world_size": ready.world_size,
    }
    candidate_sha256 = hashlib.sha256(candidate).hexdigest()
    payloads: dict[CoordinatorLifecycleKind, object] = {
        CoordinatorLifecycleKind.READY: ready,
        CoordinatorLifecycleKind.ROSTER: RosterLifecyclePayload(
            roster_sha256=roster_sha256,
            workers=workers,
            **common,
        ),
        CoordinatorLifecycleKind.WORKERS_ACCEPTED: WorkersAcceptedLifecyclePayload(
            coordinator_pid=ready.coordinator_pid,
            roster_sha256=roster_sha256,
            accepted_evidence_sha256=ACCEPTED_SHA256,
            **common,
        ),
        CoordinatorLifecycleKind.PREPARED_RESULT: PreparedResultLifecyclePayload(
            coordinator_pid=ready.coordinator_pid,
            candidate_sha256=candidate_sha256,
            candidate_bytes=len(candidate),
            **common,
        ),
        CoordinatorLifecycleKind.COMMIT_GO: CommitGoLifecyclePayload(
            candidate_sha256=candidate_sha256,
            **common,
        ),
        CoordinatorLifecycleKind.COMMITTED: CommittedLifecyclePayload(
            coordinator_pid=ready.coordinator_pid,
            candidate_sha256=candidate_sha256,
            **common,
        ),
        CoordinatorLifecycleKind.CHANNEL_EVIDENCE: ChannelEvidenceLifecyclePayload(
            coordinator_pid=ready.coordinator_pid,
            candidate_sha256=candidate_sha256,
            roster_sha256=roster_sha256,
            accepted_evidence_sha256=ACCEPTED_SHA256,
            channel_evidence_sha256=hashlib.sha256(evidence).hexdigest(),
            channel_evidence_bytes=len(evidence),
            **common,
        ),
        CoordinatorLifecycleKind.DONE: DoneLifecyclePayload(
            coordinator_pid=ready.coordinator_pid,
            candidate_sha256=candidate_sha256,
            **common,
        ),
    }
    return {
        kind: CoordinatorLifecycleFrame(
            kind=kind,
            sequence=lifecycle_kind_sequence(kind),
            payload=cast(Any, payload),
        )
        for kind, payload in payloads.items()
    }


def _changed_frame(
    frame: CoordinatorLifecycleFrame,
    **changes: object,
) -> CoordinatorLifecycleFrame:
    payload = replace(cast(Any, frame.payload), **changes)
    return CoordinatorLifecycleFrame(
        kind=frame.kind,
        sequence=frame.sequence,
        payload=cast(Any, payload),
    )


def _raw_frame(
    *,
    kind: int,
    sequence: int,
    payload: bytes,
    magic: bytes = COORDINATOR_LIFECYCLE_MAGIC,
    version: int = COORDINATOR_LIFECYCLE_VERSION,
    flags: int = 0,
    claimed_length: int | None = None,
) -> bytes:
    prefix = _PREFIX.pack(
        magic,
        version,
        kind,
        flags,
        len(payload) if claimed_length is None else claimed_length,
        sequence,
    )
    checksum = binascii.crc32(payload, binascii.crc32(prefix)) & 0xFFFF_FFFF
    return prefix + _CRC.pack(checksum) + payload


def _payload_bytes(frame_bytes: bytes) -> bytes:
    return frame_bytes[COORDINATOR_LIFECYCLE_HEADER_BYTES:]


def _assert_expected(
    sequence: CoordinatorLifecycleSequence,
    kind: CoordinatorLifecycleKind | None,
) -> None:
    assert sequence.expected_kind is kind


def _assert_transcript_expected(
    transcript: CoordinatorLifecycleTranscript,
    kind: CoordinatorLifecycleKind | None,
) -> None:
    assert transcript.expected_kind is kind


def _assert_transcript_flags(
    transcript: CoordinatorLifecycleTranscript,
    *,
    candidate_retention: bool,
    evidence_retention: bool,
    finishable: bool,
    complete: bool,
) -> None:
    assert transcript.candidate_retention_required is candidate_retention
    assert transcript.channel_evidence_retention_required is evidence_retention
    assert transcript.finishable is finishable
    assert transcript.complete is complete


@pytest.mark.parametrize("recovery", [None, _recovery()])
def test_config_has_deterministic_closed_canonical_round_trip(
    recovery: CoordinatorRecoverySource | None,
) -> None:
    config = _config(timeout_seconds=1, recovery=recovery)
    encoded = encode_coordinator_config(config)

    assert encoded == encode_coordinator_config(config)
    assert len(encoded) < MAX_COORDINATOR_CONFIG_BYTES
    assert decode_coordinator_config(encoded) == config
    assert config.timeout_seconds == 1.0
    document = _config_document(config)
    assert document["schema"] == COORDINATOR_CONFIG_SCHEMA
    assert document["timeout_seconds_binary64"] == "0x1.0000000000000p+0"
    assert (document["recovery"] is None) is (recovery is None)
    with pytest.raises(FrozenInstanceError):
        config.world_size = 3  # type: ignore[misc]


@pytest.mark.parametrize(
    ("field", "invalid"),
    [
        ("runtime_directory", "relative"),
        ("runtime_directory", "/tmp/../bad"),
        ("runtime_directory", "/tmp//bad"),
        ("runtime_directory", "//tmp/bad"),
        ("runtime_directory", "/tmp/bad\0"),
        ("runtime_directory", object()),
        ("runtime_directory", "/tmp/\ud800"),
        ("runtime_directory", "/tmp/\udc80"),
        ("cache_directory", "/" + "x" * 4095),
        ("supervisor_pid", False),
        ("supervisor_pid", 0),
        ("supervisor_uid", -1),
        ("supervisor_gid", 1 << 31),
        ("run_id", "A" * 64),
        ("session_id", "b" * 31),
        ("membership_epoch", -1),
        ("world_size", 0),
        ("world_size", 13),
        ("subset_count", 95),
        ("subset_count", 97),
        ("subset_count", 60_096),
        ("run_seed", -1),
        ("model_seed", 1 << 63),
        ("timeout_seconds", False),
        ("timeout_seconds", 0),
        ("timeout_seconds", float("inf")),
        ("timeout_seconds", 61),
        ("timeout_seconds", 10**1000),
        ("dataset_sha256", "c" * 63),
        ("config_sha256", "G" * 64),
        ("workload_sha256", b"e" * 64),
        ("recovery", object()),
    ],
)
def test_config_rejects_invalid_fields(field: str, invalid: object) -> None:
    with pytest.raises(CoordinatorConfigError):
        _config(**{field: invalid})


def test_config_rejects_equal_runtime_and_cache_paths() -> None:
    with pytest.raises(CoordinatorConfigError, match="must differ"):
        _config(cache_directory=Path("/tmp/shardlift-runtime"))


def test_config_path_budget_leaves_one_byte_for_terminating_nul() -> None:
    accepted = "/" + "x" * (4096 - 2)
    assert len(os.fsencode(accepted)) == 4095
    assert _config(runtime_directory=accepted).runtime_directory == Path(accepted)


@pytest.mark.parametrize(
    ("field", "invalid"),
    [
        ("checkpoint_root", "relative"),
        ("checkpoint_root", "//tmp/checkpoint"),
        ("checkpoint_root", "/tmp/\udc80"),
        ("minimum_generation", -1),
        ("expected_generation", 1 << 63),
        ("expected_global_step", 1 << 63),
        ("required_ancestor_commit_sha256", "x" * 64),
        ("expected_commit_sha256", "7" * 63),
        ("expected_manifest_sha256", None),
        ("expected_logical_state_sha256", "A" * 64),
    ],
)
def test_recovery_source_rejects_invalid_fields(field: str, invalid: object) -> None:
    with pytest.raises(CoordinatorConfigError):
        _recovery(**{field: invalid})


def test_recovery_source_rejects_generation_before_minimum() -> None:
    with pytest.raises(CoordinatorConfigError, match="minimum_generation"):
        _recovery(minimum_generation=4, expected_generation=3)


@pytest.mark.parametrize(
    "encoded",
    [
        b"",
        b"[]",
        b"{}\n",
        b"not-json",
        b"x" * MAX_COORDINATOR_CONFIG_BYTES,
        b"x" * (MAX_COORDINATOR_CONFIG_BYTES + 1),
    ],
)
def test_config_decode_rejects_empty_wrong_shape_noncanonical_and_budget_bytes(
    encoded: bytes,
) -> None:
    with pytest.raises(CoordinatorConfigError):
        decode_coordinator_config(encoded)


def test_config_decode_rejects_non_bytes_missing_unknown_and_wrong_types() -> None:
    with pytest.raises(CoordinatorConfigError):
        decode_coordinator_config(bytearray())  # type: ignore[arg-type]

    document = _config_document(_config())
    del document["recovery"]
    with pytest.raises(CoordinatorConfigError, match="closed"):
        decode_coordinator_config(encode_canonical_json(document))

    document = _config_document(_config())
    document["unknown"] = 1
    with pytest.raises(CoordinatorConfigError, match="closed"):
        decode_coordinator_config(encode_canonical_json(document))

    document = _config_document(_config())
    document["supervisor_pid"] = True
    with pytest.raises(CoordinatorConfigError):
        decode_coordinator_config(encode_canonical_json(document))

    document = _config_document(_config())
    document["schema"] = 1
    with pytest.raises(CoordinatorConfigError):
        decode_coordinator_config(encode_canonical_json(document))

    document = _config_document(_config())
    document["schema"] = "shardlift.coordinator-process.v0"
    with pytest.raises(CoordinatorConfigError, match="unsupported"):
        decode_coordinator_config(encode_canonical_json(document))


@pytest.mark.parametrize(
    "timeout_hex",
    ["0x1p+0", "inf", "nan", "0x1p+999999999999999999"],
)
def test_config_decode_rejects_noncanonical_or_invalid_timeout_hex(timeout_hex: str) -> None:
    document = _config_document(_config())
    document["timeout_seconds_binary64"] = timeout_hex
    with pytest.raises(CoordinatorConfigError):
        decode_coordinator_config(encode_canonical_json(document))


def test_config_decode_rejects_closed_recovery_schema_changes() -> None:
    document = _config_document(_config(recovery=_recovery()))
    recovery = cast(dict[str, JSONValue], document["recovery"])
    recovery["unknown"] = 1
    with pytest.raises(CoordinatorConfigError, match="recovery source schema"):
        decode_coordinator_config(encode_canonical_json(document))


def test_coordinator_argv_is_exact_isolated_exec_and_round_trips_config() -> None:
    config = _config(recovery=_recovery())
    argv = coordinator_argv(config, executable=sys.executable)

    assert argv[:6] == (
        sys.executable,
        "-I",
        "-B",
        "-m",
        "shardlift.coordinator_process",
        "--coordinator-config-hex",
    )
    assert len(argv) == 7
    assert decode_coordinator_config(bytes.fromhex(argv[6])) == config
    assert coordinator_argv(config, executable=sys.executable, step_fault_fd=3) == (
        *argv,
        "--step-fault-control-fd",
        "3",
    )
    assert coordinator_argv(
        config,
        executable=sys.executable,
        step_fault_fd=(1 << 31) - 1,
    )[-1] == str((1 << 31) - 1)


@pytest.mark.parametrize("descriptor", [False, 0, 2, -1, 1 << 31, 3.0, "3"])
def test_coordinator_argv_rejects_noncanonical_control_descriptor(descriptor: object) -> None:
    with pytest.raises(CoordinatorConfigError):
        coordinator_argv(_config(), step_fault_fd=cast(Any, descriptor))


@pytest.mark.parametrize("executable", ["python", "/tmp/../python", "/tmp/python\0"])
def test_coordinator_argv_rejects_unsafe_executable(executable: str) -> None:
    with pytest.raises(CoordinatorConfigError):
        coordinator_argv(_config(), executable=executable)


def test_lifecycle_enums_are_closed_and_direction_sequences_are_exact() -> None:
    assert tuple(CoordinatorLifecycleKind) == (
        CoordinatorLifecycleKind.READY,
        CoordinatorLifecycleKind.WORKERS_ACCEPTED,
        CoordinatorLifecycleKind.PREPARED_RESULT,
        CoordinatorLifecycleKind.COMMITTED,
        CoordinatorLifecycleKind.CHANNEL_EVIDENCE,
        CoordinatorLifecycleKind.DONE,
        CoordinatorLifecycleKind.ROSTER,
        CoordinatorLifecycleKind.COMMIT_GO,
    )
    assert tuple(CoordinatorLifecycleDirection) == (
        CoordinatorLifecycleDirection.CHILD_TO_PARENT,
        CoordinatorLifecycleDirection.PARENT_TO_CHILD,
    )
    for sequence, kind in enumerate(tuple(CoordinatorLifecycleKind)[:6]):
        assert lifecycle_kind_direction(kind) is CoordinatorLifecycleDirection.CHILD_TO_PARENT
        assert lifecycle_kind_sequence(kind) == sequence
    for sequence, kind in enumerate(tuple(CoordinatorLifecycleKind)[6:]):
        assert lifecycle_kind_direction(kind) is CoordinatorLifecycleDirection.PARENT_TO_CHILD
        assert lifecycle_kind_sequence(kind) == sequence


@pytest.mark.parametrize("kind", list(CoordinatorLifecycleKind))
def test_every_lifecycle_payload_has_canonical_bounded_round_trip(
    kind: CoordinatorLifecycleKind,
) -> None:
    frame = _frame(kind)
    encoded = encode_coordinator_lifecycle_frame(frame)

    assert len(encoded) <= MAX_COORDINATOR_LIFECYCLE_FRAME_BYTES
    assert len(_payload_bytes(encoded)) <= MAX_COORDINATOR_LIFECYCLE_JSON_BYTES
    assert decode_coordinator_lifecycle_frame(encoded) == frame
    assert encoded == encode_coordinator_lifecycle_frame(frame)
    payload = decode_canonical_json(_payload_bytes(encoded))
    assert type(payload) is dict
    schema = payload["schema"]
    assert type(schema) is str
    assert schema.startswith("shardlift.coordinator-lifecycle.")


def test_ready_frame_has_stable_binary_prefix_and_crc32() -> None:
    frame = _frame(CoordinatorLifecycleKind.READY)
    encoded = encode_coordinator_lifecycle_frame(frame)
    payload = _payload_bytes(encoded)
    prefix = encoded[: _PREFIX.size]
    magic, version, kind, flags, length, sequence = _PREFIX.unpack(prefix)

    assert magic == COORDINATOR_LIFECYCLE_MAGIC == b"SHLCOORD"
    assert version == 1
    assert kind == CoordinatorLifecycleKind.READY.value
    assert flags == 0
    assert length == len(payload)
    assert sequence == 0
    assert _CRC.unpack(encoded[_PREFIX.size : COORDINATOR_LIFECYCLE_HEADER_BYTES])[0] == (
        binascii.crc32(payload, binascii.crc32(prefix)) & 0xFFFF_FFFF
    )


@pytest.mark.parametrize("cut", [0, 1, 8, 24, 27])
def test_lifecycle_decode_rejects_header_truncation(cut: int) -> None:
    encoded = encode_coordinator_lifecycle_frame(_frame(CoordinatorLifecycleKind.READY))
    with pytest.raises(CoordinatorLifecycleError, match="truncated"):
        decode_coordinator_lifecycle_frame(encoded[:cut])


def test_lifecycle_decode_rejects_payload_truncation_and_trailing_bytes() -> None:
    encoded = encode_coordinator_lifecycle_frame(_frame(CoordinatorLifecycleKind.READY))
    with pytest.raises(CoordinatorLifecycleError, match="payload is truncated"):
        decode_coordinator_lifecycle_frame(encoded[:-1])
    with pytest.raises(CoordinatorLifecycleError, match="trailing"):
        decode_coordinator_lifecycle_frame(encoded + b"x")


@pytest.mark.parametrize(
    "changed",
    [
        {"magic": b"BADMAGIC"},
        {"version": 2},
        {"kind": 0x7F},
        {"flags": 1},
    ],
)
def test_lifecycle_decode_rejects_unknown_header_fields(changed: dict[str, object]) -> None:
    frame = _frame(CoordinatorLifecycleKind.READY)
    payload = _payload_bytes(encode_coordinator_lifecycle_frame(frame))
    arguments: dict[str, object] = {
        "kind": frame.kind.value,
        "sequence": frame.sequence,
        "payload": payload,
    }
    arguments.update(changed)
    encoded = _raw_frame(**cast(Any, arguments))
    with pytest.raises(CoordinatorLifecycleError):
        decode_coordinator_lifecycle_frame(encoded)


def test_lifecycle_decode_rejects_corrupt_crc32_before_payload_decode() -> None:
    encoded = bytearray(encode_coordinator_lifecycle_frame(_frame(CoordinatorLifecycleKind.READY)))
    encoded[-1] ^= 1
    with pytest.raises(CoordinatorLifecycleChecksumError, match="CRC-32"):
        decode_coordinator_lifecycle_frame(bytes(encoded))


def test_lifecycle_json_limit_accepts_cap_as_a_length_then_rejects_cap_plus_one() -> None:
    at_cap = _raw_frame(
        kind=CoordinatorLifecycleKind.READY.value,
        sequence=0,
        payload=b" " * MAX_COORDINATOR_LIFECYCLE_JSON_BYTES,
    )
    with pytest.raises(CoordinatorLifecycleError) as captured:
        decode_coordinator_lifecycle_frame(at_cap)
    assert captured.type is CoordinatorLifecycleError

    above_cap = _raw_frame(
        kind=CoordinatorLifecycleKind.READY.value,
        sequence=0,
        payload=b"",
        claimed_length=MAX_COORDINATOR_LIFECYCLE_JSON_BYTES + 1,
    )
    with pytest.raises(CoordinatorLifecycleLimitError):
        decode_coordinator_lifecycle_frame(above_cap)


def test_lifecycle_decode_rejects_noncanonical_and_unknown_payload_fields() -> None:
    frame = _frame(CoordinatorLifecycleKind.COMMITTED)
    encoded = encode_coordinator_lifecycle_frame(frame)
    payload = cast(dict[str, JSONValue], decode_canonical_json(_payload_bytes(encoded)))
    payload["unknown"] = 1
    changed = encode_canonical_json(payload)
    with pytest.raises(CoordinatorLifecycleError, match="closed"):
        decode_coordinator_lifecycle_frame(
            _raw_frame(
                kind=frame.kind.value,
                sequence=frame.sequence,
                payload=changed,
            )
        )

    noncanonical = b'{"schema": "not-canonical"}'
    with pytest.raises(CoordinatorLifecycleError, match="canonical"):
        decode_coordinator_lifecycle_frame(
            _raw_frame(
                kind=frame.kind.value,
                sequence=frame.sequence,
                payload=noncanonical,
            )
        )


def test_lifecycle_decode_rejects_wrong_payload_schema_and_type() -> None:
    frame = _frame(CoordinatorLifecycleKind.COMMITTED)
    payload = cast(
        dict[str, JSONValue],
        decode_canonical_json(_payload_bytes(encode_coordinator_lifecycle_frame(frame))),
    )
    payload["schema"] = "shardlift.coordinator-lifecycle.done.v1"
    with pytest.raises(CoordinatorLifecycleError, match="unsupported"):
        decode_coordinator_lifecycle_frame(
            _raw_frame(
                kind=frame.kind.value,
                sequence=frame.sequence,
                payload=encode_canonical_json(payload),
            )
        )


def test_channel_evidence_decode_rejects_v1_missing_and_non_string_accepted_anchor() -> None:
    frame = _frame(CoordinatorLifecycleKind.CHANNEL_EVIDENCE)
    original = cast(
        dict[str, JSONValue],
        decode_canonical_json(_payload_bytes(encode_coordinator_lifecycle_frame(frame))),
    )

    for changed in (
        {**original, "schema": "shardlift.coordinator-lifecycle.channel-evidence.v1"},
        {key: value for key, value in original.items() if key != "accepted_evidence_sha256"},
        {**original, "accepted_evidence_sha256": True},
    ):
        with pytest.raises(CoordinatorLifecycleError):
            decode_coordinator_lifecycle_frame(
                _raw_frame(
                    kind=frame.kind.value,
                    sequence=frame.sequence,
                    payload=encode_canonical_json(changed),
                )
            )


def test_ready_decode_rejects_non_boolean_and_non_string_fields() -> None:
    frame = _frame(CoordinatorLifecycleKind.READY)
    payload = cast(
        dict[str, JSONValue],
        decode_canonical_json(_payload_bytes(encode_coordinator_lifecycle_frame(frame))),
    )
    payload["restore_required"] = 1
    with pytest.raises(CoordinatorLifecycleError):
        decode_coordinator_lifecycle_frame(
            _raw_frame(
                kind=frame.kind.value,
                sequence=frame.sequence,
                payload=encode_canonical_json(payload),
            )
        )
    payload["restore_required"] = True
    payload["socket_path"] = 7
    with pytest.raises(CoordinatorLifecycleError):
        decode_coordinator_lifecycle_frame(
            _raw_frame(
                kind=frame.kind.value,
                sequence=frame.sequence,
                payload=encode_canonical_json(payload),
            )
        )
    payload["schema"] = "shardlift.coordinator-lifecycle.committed.v1"
    payload["coordinator_pid"] = True
    with pytest.raises(CoordinatorLifecycleError):
        decode_coordinator_lifecycle_frame(
            _raw_frame(
                kind=frame.kind.value,
                sequence=frame.sequence,
                payload=encode_canonical_json(payload),
            )
        )


def test_lifecycle_decode_rejects_wrong_direction_local_sequence() -> None:
    frame = _frame(CoordinatorLifecycleKind.COMMITTED)
    payload = _payload_bytes(encode_coordinator_lifecycle_frame(frame))
    with pytest.raises(CoordinatorLifecycleError, match="sequence 3"):
        decode_coordinator_lifecycle_frame(
            _raw_frame(kind=frame.kind.value, sequence=2, payload=payload)
        )


def test_lifecycle_frame_rejects_kind_payload_mismatch_and_nonexact_types() -> None:
    with pytest.raises(CoordinatorLifecycleError, match="requires"):
        CoordinatorLifecycleFrame(
            kind=CoordinatorLifecycleKind.READY,
            sequence=0,
            payload=cast(Any, _payload(CoordinatorLifecycleKind.COMMITTED)),
        )
    with pytest.raises(CoordinatorLifecycleError, match="exact CoordinatorLifecycleKind"):
        CoordinatorLifecycleFrame(
            kind=cast(Any, 1),
            sequence=0,
            payload=cast(Any, _payload(CoordinatorLifecycleKind.READY)),
        )
    with pytest.raises(CoordinatorLifecycleError):
        encode_coordinator_lifecycle_frame(cast(Any, object()))
    with pytest.raises(CoordinatorLifecycleError):
        decode_coordinator_lifecycle_frame(cast(Any, bytearray()))


def test_roster_digest_binds_fence_order_and_exact_credentials() -> None:
    roster = _roster_payload()
    assert roster.roster_sha256 == coordinator_roster_sha256(
        run_id=RUN_ID,
        session_id=SESSION_ID,
        membership_epoch=5,
        world_size=4,
        workers=roster.workers,
    )
    with pytest.raises(CoordinatorLifecycleError, match="does not bind"):
        replace(roster, roster_sha256=ROSTER_EVIDENCE_SHA256)
    with pytest.raises(CoordinatorLifecycleError, match="canonical rank order"):
        replace(roster, workers=(roster.workers[1], roster.workers[0], *roster.workers[2:]))
    duplicate = replace(roster.workers[1], pid=roster.workers[0].pid)
    with pytest.raises(CoordinatorLifecycleError, match="unique"):
        coordinator_roster_sha256(
            run_id=RUN_ID,
            session_id=SESSION_ID,
            membership_epoch=5,
            world_size=4,
            workers=(roster.workers[0], duplicate, *roster.workers[2:]),
        )
    with pytest.raises(CoordinatorLifecycleError, match="one entry per rank"):
        coordinator_roster_sha256(
            run_id=RUN_ID,
            session_id=SESSION_ID,
            membership_epoch=5,
            world_size=4,
            workers=roster.workers[:-1],
        )
    with pytest.raises(CoordinatorLifecycleError, match="canonical rank order"):
        coordinator_roster_sha256(
            run_id=RUN_ID,
            session_id=SESSION_ID,
            membership_epoch=5,
            world_size=4,
            workers=(roster.workers[1], roster.workers[0], *roster.workers[2:]),
        )
    with pytest.raises(CoordinatorLifecycleError, match="exact WorkerRosterEntry"):
        coordinator_roster_sha256(
            run_id=RUN_ID,
            session_id=SESSION_ID,
            membership_epoch=5,
            world_size=4,
            workers=cast(Any, (object(), *roster.workers[1:])),
        )


def test_roster_decode_rejects_wrong_container_and_closed_entry_shape() -> None:
    frame = _frame(CoordinatorLifecycleKind.ROSTER)
    payload = cast(
        dict[str, JSONValue],
        decode_canonical_json(_payload_bytes(encode_coordinator_lifecycle_frame(frame))),
    )
    payload["workers"] = 7
    with pytest.raises(CoordinatorLifecycleError, match="canonical list"):
        decode_coordinator_lifecycle_frame(
            _raw_frame(
                kind=frame.kind.value,
                sequence=frame.sequence,
                payload=encode_canonical_json(payload),
            )
        )

    original_document = cast(
        dict[str, JSONValue],
        decode_canonical_json(_payload_bytes(encode_coordinator_lifecycle_frame(frame))),
    )
    original = cast(list[JSONValue], original_document["workers"])
    first = cast(dict[str, JSONValue], original[0])
    first["unknown"] = 1
    payload["workers"] = original
    with pytest.raises(CoordinatorLifecycleError, match="entry schema"):
        decode_coordinator_lifecycle_frame(
            _raw_frame(
                kind=frame.kind.value,
                sequence=frame.sequence,
                payload=encode_canonical_json(payload),
            )
        )


@pytest.mark.parametrize("world_size", [1, 3, 4, 12])
def test_roster_round_trips_at_supported_world_sizes(world_size: int) -> None:
    payload = _roster_payload(world_size)
    frame = CoordinatorLifecycleFrame(
        kind=CoordinatorLifecycleKind.ROSTER,
        sequence=0,
        payload=payload,
    )
    assert decode_coordinator_lifecycle_frame(encode_coordinator_lifecycle_frame(frame)) == frame


def test_child_sequence_enforces_order_and_optional_done() -> None:
    sequence = CoordinatorLifecycleSequence(CoordinatorLifecycleDirection.CHILD_TO_PARENT)
    _assert_expected(sequence, CoordinatorLifecycleKind.READY)
    assert not sequence.complete
    with pytest.raises(CoordinatorLifecycleError, match="expected READY"):
        sequence.accept(_frame(CoordinatorLifecycleKind.WORKERS_ACCEPTED))
    for kind in tuple(CoordinatorLifecycleKind)[:5]:
        sequence.accept(_frame(kind))
    sequence.finish()
    _assert_expected(sequence, CoordinatorLifecycleKind.DONE)
    sequence.accept(_frame(CoordinatorLifecycleKind.DONE))
    _assert_expected(sequence, None)
    sequence.finish()
    with pytest.raises(CoordinatorLifecycleError, match="already complete"):
        sequence.accept(_frame(CoordinatorLifecycleKind.DONE))


def test_parent_sequence_requires_roster_then_commit_go() -> None:
    sequence = CoordinatorLifecycleSequence(CoordinatorLifecycleDirection.PARENT_TO_CHILD)
    with pytest.raises(CoordinatorLifecycleError, match="incomplete"):
        sequence.finish()
    sequence.accept(_frame(CoordinatorLifecycleKind.ROSTER))
    assert not sequence.complete
    sequence.accept(_frame(CoordinatorLifecycleKind.COMMIT_GO))
    sequence.finish()


def test_duplex_transcript_requires_retained_candidate_and_evidence_before_finish(
    transcript_material: tuple[ReadyLifecyclePayload, bytes, Any],
) -> None:
    ready, candidate, expectations = transcript_material
    evidence = b"closed postcommit channel evidence"
    frames = _authority_frames(ready, candidate, evidence)
    transcript = CoordinatorLifecycleTranscript(ready)

    assert transcript.trusted_ready == ready
    assert transcript.trusted_ready is not ready
    _assert_transcript_expected(transcript, CoordinatorLifecycleKind.READY)
    _assert_transcript_flags(
        transcript,
        candidate_retention=False,
        evidence_retention=False,
        finishable=False,
        complete=False,
    )

    transcript.accept(frames[CoordinatorLifecycleKind.READY])
    transcript.accept(frames[CoordinatorLifecycleKind.ROSTER])
    roster = cast(RosterLifecyclePayload, frames[CoordinatorLifecycleKind.ROSTER].payload)
    assert transcript.roster_sha256 == roster.roster_sha256
    transcript.accept(frames[CoordinatorLifecycleKind.WORKERS_ACCEPTED])
    assert transcript.accepted_evidence_sha256 == ACCEPTED_SHA256
    transcript.accept(frames[CoordinatorLifecycleKind.PREPARED_RESULT])
    assert transcript.candidate_sha256 == hashlib.sha256(candidate).hexdigest()
    _assert_transcript_expected(transcript, None)
    _assert_transcript_flags(
        transcript,
        candidate_retention=True,
        evidence_retention=False,
        finishable=False,
        complete=False,
    )
    with pytest.raises(CoordinatorLifecycleError, match="candidate bytes"):
        transcript.finish()

    decoded = transcript.retain_candidate(candidate, expectations)
    assert decoded.global_step == 1
    _assert_transcript_expected(transcript, CoordinatorLifecycleKind.COMMIT_GO)
    transcript.accept(frames[CoordinatorLifecycleKind.COMMIT_GO])
    transcript.accept(frames[CoordinatorLifecycleKind.COMMITTED])
    transcript.accept(frames[CoordinatorLifecycleKind.CHANNEL_EVIDENCE])
    _assert_transcript_expected(transcript, None)
    _assert_transcript_flags(
        transcript,
        candidate_retention=False,
        evidence_retention=True,
        finishable=False,
        complete=False,
    )
    with pytest.raises(CoordinatorLifecycleError, match="channel evidence bytes"):
        transcript.finish()

    transcript.retain_channel_evidence(evidence)
    _assert_transcript_expected(transcript, CoordinatorLifecycleKind.DONE)
    _assert_transcript_flags(
        transcript,
        candidate_retention=False,
        evidence_retention=False,
        finishable=True,
        complete=False,
    )
    transcript.finish()
    _assert_transcript_flags(
        transcript,
        candidate_retention=False,
        evidence_retention=False,
        finishable=True,
        complete=True,
    )
    _assert_transcript_expected(transcript, None)
    transcript.finish()
    with pytest.raises(CoordinatorLifecycleError, match="complete"):
        transcript.accept(frames[CoordinatorLifecycleKind.DONE])


def test_duplex_transcript_accepts_optional_done_after_retained_evidence(
    transcript_material: tuple[ReadyLifecyclePayload, bytes, Any],
) -> None:
    ready, candidate, expectations = transcript_material
    evidence = b"evidence with an explicit DONE"
    frames = _authority_frames(ready, candidate, evidence)
    transcript = CoordinatorLifecycleTranscript(ready)

    for kind in (
        CoordinatorLifecycleKind.READY,
        CoordinatorLifecycleKind.ROSTER,
        CoordinatorLifecycleKind.WORKERS_ACCEPTED,
        CoordinatorLifecycleKind.PREPARED_RESULT,
    ):
        transcript.accept(frames[kind])
    transcript.retain_candidate(candidate, expectations)
    for kind in (
        CoordinatorLifecycleKind.COMMIT_GO,
        CoordinatorLifecycleKind.COMMITTED,
        CoordinatorLifecycleKind.CHANNEL_EVIDENCE,
    ):
        transcript.accept(frames[kind])
    transcript.retain_channel_evidence(evidence)
    transcript.accept(frames[CoordinatorLifecycleKind.DONE])
    _assert_transcript_flags(
        transcript,
        candidate_retention=False,
        evidence_retention=False,
        finishable=True,
        complete=True,
    )
    transcript.finish()


def test_duplex_transcript_candidate_authority_does_not_alias_decoded_result(
    transcript_material: tuple[ReadyLifecyclePayload, bytes, Any],
) -> None:
    ready, candidate, expectations = transcript_material
    frames = _authority_frames(ready, candidate, b"evidence")
    transcript = CoordinatorLifecycleTranscript(ready)

    for kind in (
        CoordinatorLifecycleKind.READY,
        CoordinatorLifecycleKind.ROSTER,
        CoordinatorLifecycleKind.WORKERS_ACCEPTED,
        CoordinatorLifecycleKind.PREPARED_RESULT,
    ):
        transcript.accept(frames[kind])
    decoded = transcript.retain_candidate(candidate, expectations)
    authoritative_digest = hashlib.sha256(candidate).hexdigest()

    object.__setattr__(decoded, "global_step", 99)
    object.__setattr__(decoded.next_cursor, "epoch", 99)
    object.__setattr__(decoded.states[0], "parameter", b"corrupt")

    assert transcript.candidate_sha256 == authoritative_digest
    with pytest.raises(CoordinatorLifecycleError, match="retained candidate digest"):
        transcript.accept(
            _changed_frame(
                frames[CoordinatorLifecycleKind.COMMIT_GO],
                candidate_sha256="f" * 64,
            )
        )
    _assert_transcript_expected(transcript, CoordinatorLifecycleKind.COMMIT_GO)
    transcript.accept(frames[CoordinatorLifecycleKind.COMMIT_GO])
    _assert_transcript_expected(transcript, CoordinatorLifecycleKind.COMMITTED)


def test_duplex_transcript_rejects_every_kind_before_ready_without_advancing(
    transcript_material: tuple[ReadyLifecyclePayload, bytes, Any],
) -> None:
    ready, candidate, _ = transcript_material
    frames = _authority_frames(ready, candidate, b"evidence")

    for kind, frame in frames.items():
        if kind is CoordinatorLifecycleKind.READY:
            continue
        transcript = CoordinatorLifecycleTranscript(ready)
        with pytest.raises(CoordinatorLifecycleError, match="expected globally"):
            transcript.accept(frame)
        _assert_transcript_expected(transcript, CoordinatorLifecycleKind.READY)
        _assert_transcript_flags(
            transcript,
            candidate_retention=False,
            evidence_retention=False,
            finishable=False,
            complete=False,
        )


def test_duplex_transcript_rejects_cross_frame_authority_changes_atomically(
    transcript_material: tuple[ReadyLifecyclePayload, bytes, Any],
) -> None:
    ready, candidate, expectations = transcript_material
    evidence = b"authority-bound evidence bytes"
    frames = _authority_frames(ready, candidate, evidence)
    transcript = CoordinatorLifecycleTranscript(ready)

    with pytest.raises(CoordinatorLifecycleError, match="trusted coordinator"):
        transcript.accept(
            _changed_frame(
                frames[CoordinatorLifecycleKind.READY],
                coordinator_pid=ready.coordinator_pid + 1,
            )
        )
    _assert_transcript_expected(transcript, CoordinatorLifecycleKind.READY)
    transcript.accept(frames[CoordinatorLifecycleKind.READY])

    with pytest.raises(CoordinatorLifecycleError, match="expected globally"):
        transcript.accept(frames[CoordinatorLifecycleKind.WORKERS_ACCEPTED])
    _assert_transcript_expected(transcript, CoordinatorLifecycleKind.ROSTER)
    transcript.accept(frames[CoordinatorLifecycleKind.ROSTER])

    accepted = frames[CoordinatorLifecycleKind.WORKERS_ACCEPTED]
    for changes in (
        {"run_id": "0" * 64},
        {"session_id": "0" * 32},
        {"membership_epoch": ready.membership_epoch + 1},
        {"world_size": ready.world_size - 1},
    ):
        with pytest.raises(CoordinatorLifecycleError, match="membership fence"):
            transcript.accept(_changed_frame(accepted, **changes))
        _assert_transcript_expected(
            transcript,
            CoordinatorLifecycleKind.WORKERS_ACCEPTED,
        )
    for changes, match in (
        ({"coordinator_pid": ready.coordinator_pid + 1}, "coordinator_pid"),
        ({"roster_sha256": "6" * 64}, "parent-authorized roster"),
    ):
        with pytest.raises(CoordinatorLifecycleError, match=match):
            transcript.accept(_changed_frame(accepted, **changes))
        _assert_transcript_expected(
            transcript,
            CoordinatorLifecycleKind.WORKERS_ACCEPTED,
        )
    transcript.accept(accepted)

    with pytest.raises(CoordinatorLifecycleError, match="expected globally"):
        transcript.accept(frames[CoordinatorLifecycleKind.ROSTER])
    _assert_transcript_expected(transcript, CoordinatorLifecycleKind.PREPARED_RESULT)
    prepared = frames[CoordinatorLifecycleKind.PREPARED_RESULT]
    with pytest.raises(CoordinatorLifecycleError, match="coordinator_pid"):
        transcript.accept(_changed_frame(prepared, coordinator_pid=ready.coordinator_pid + 1))
    _assert_transcript_expected(transcript, CoordinatorLifecycleKind.PREPARED_RESULT)
    transcript.accept(prepared)

    with pytest.raises(CoordinatorLifecycleError, match="retained before another frame"):
        transcript.accept(frames[CoordinatorLifecycleKind.COMMIT_GO])
    _assert_transcript_flags(
        transcript,
        candidate_retention=True,
        evidence_retention=False,
        finishable=False,
        complete=False,
    )
    with pytest.raises(CoordinatorLifecycleError, match="byte length"):
        transcript.retain_candidate(candidate[:-1], expectations)
    _assert_transcript_flags(
        transcript,
        candidate_retention=True,
        evidence_retention=False,
        finishable=False,
        complete=False,
    )
    corrupt = bytearray(candidate)
    corrupt[-1] ^= 1
    with pytest.raises(CoordinatorLifecycleError, match="digest"):
        transcript.retain_candidate(bytes(corrupt), expectations)
    _assert_transcript_flags(
        transcript,
        candidate_retention=True,
        evidence_retention=False,
        finishable=False,
        complete=False,
    )
    with pytest.raises(CoordinatorLifecycleError, match="exact PreparedCandidateExpectations"):
        transcript.retain_candidate(candidate, cast(Any, object()))
    _assert_transcript_flags(
        transcript,
        candidate_retention=True,
        evidence_retention=False,
        finishable=False,
        complete=False,
    )

    mismatched_expectations = (
        replace(expectations, coordinator_pid=ready.coordinator_pid + 1),
        replace(expectations, run_id="0" * 64),
        replace(expectations, session_id="0" * 32),
        replace(expectations, membership_epoch=ready.membership_epoch + 1),
        replace(expectations, world_size=ready.world_size - 1),
        replace(expectations, prior_logical_root="0" * 64),
    )
    for changed in mismatched_expectations:
        with pytest.raises(CoordinatorLifecycleError, match="trusted READY authority"):
            transcript.retain_candidate(candidate, changed)
        _assert_transcript_flags(
            transcript,
            candidate_retention=True,
            evidence_retention=False,
            finishable=False,
            complete=False,
        )

    transcript.retain_candidate(candidate, expectations)
    _assert_transcript_expected(transcript, CoordinatorLifecycleKind.COMMIT_GO)
    with pytest.raises(CoordinatorLifecycleError, match="expected globally"):
        transcript.accept(frames[CoordinatorLifecycleKind.COMMITTED])
    _assert_transcript_expected(transcript, CoordinatorLifecycleKind.COMMIT_GO)

    commit_go = frames[CoordinatorLifecycleKind.COMMIT_GO]
    with pytest.raises(CoordinatorLifecycleError, match="candidate digest"):
        transcript.accept(_changed_frame(commit_go, candidate_sha256="6" * 64))
    _assert_transcript_expected(transcript, CoordinatorLifecycleKind.COMMIT_GO)
    transcript.accept(commit_go)

    committed = frames[CoordinatorLifecycleKind.COMMITTED]
    for changes, match in (
        ({"coordinator_pid": ready.coordinator_pid + 1}, "coordinator_pid"),
        ({"candidate_sha256": "6" * 64}, "candidate digest"),
    ):
        with pytest.raises(CoordinatorLifecycleError, match=match):
            transcript.accept(_changed_frame(committed, **changes))
        _assert_transcript_expected(transcript, CoordinatorLifecycleKind.COMMITTED)
    transcript.accept(committed)

    channel = frames[CoordinatorLifecycleKind.CHANNEL_EVIDENCE]
    for changes, match in (
        ({"coordinator_pid": ready.coordinator_pid + 1}, "coordinator_pid"),
        ({"candidate_sha256": "6" * 64}, "candidate digest"),
        ({"roster_sha256": "6" * 64}, "parent-authorized roster"),
        ({"accepted_evidence_sha256": "6" * 64}, "WORKERS_ACCEPTED evidence"),
    ):
        with pytest.raises(CoordinatorLifecycleError, match=match):
            transcript.accept(_changed_frame(channel, **changes))
        _assert_transcript_expected(
            transcript,
            CoordinatorLifecycleKind.CHANNEL_EVIDENCE,
        )
    transcript.accept(channel)

    with pytest.raises(CoordinatorLifecycleError, match="retained before another frame"):
        transcript.accept(frames[CoordinatorLifecycleKind.DONE])
    _assert_transcript_flags(
        transcript,
        candidate_retention=False,
        evidence_retention=True,
        finishable=False,
        complete=False,
    )
    with pytest.raises(CoordinatorLifecycleError, match="exact bytes"):
        transcript.retain_channel_evidence(cast(Any, bytearray(evidence)))
    with pytest.raises(CoordinatorLifecycleError, match="byte length"):
        transcript.retain_channel_evidence(evidence[:-1])
    changed_evidence = bytearray(evidence)
    changed_evidence[-1] ^= 1
    with pytest.raises(CoordinatorLifecycleError, match="digest"):
        transcript.retain_channel_evidence(bytes(changed_evidence))
    _assert_transcript_flags(
        transcript,
        candidate_retention=False,
        evidence_retention=True,
        finishable=False,
        complete=False,
    )
    transcript.retain_channel_evidence(evidence)

    done = frames[CoordinatorLifecycleKind.DONE]
    for changes, match in (
        ({"coordinator_pid": ready.coordinator_pid + 1}, "coordinator_pid"),
        ({"candidate_sha256": "6" * 64}, "candidate digest"),
    ):
        with pytest.raises(CoordinatorLifecycleError, match=match):
            transcript.accept(_changed_frame(done, **changes))
        _assert_transcript_expected(transcript, CoordinatorLifecycleKind.DONE)
    transcript.accept(done)
    _assert_transcript_flags(
        transcript,
        candidate_retention=False,
        evidence_retention=False,
        finishable=True,
        complete=True,
    )


def test_direction_sequence_binds_local_continuity_but_is_not_duplex_authority(
    transcript_material: tuple[ReadyLifecyclePayload, bytes, Any],
) -> None:
    ready, candidate, _ = transcript_material
    frames = _authority_frames(ready, candidate, b"evidence")
    child = CoordinatorLifecycleSequence(CoordinatorLifecycleDirection.CHILD_TO_PARENT)

    child.accept(frames[CoordinatorLifecycleKind.READY])
    accepted = frames[CoordinatorLifecycleKind.WORKERS_ACCEPTED]
    with pytest.raises(CoordinatorLifecycleError, match="membership fence"):
        child.accept(_changed_frame(accepted, session_id="0" * 32))
    with pytest.raises(CoordinatorLifecycleError, match="coordinator_pid"):
        child.accept(_changed_frame(accepted, coordinator_pid=ready.coordinator_pid + 1))
    assert child.expected_kind is CoordinatorLifecycleKind.WORKERS_ACCEPTED
    child.accept(accepted)
    child.accept(frames[CoordinatorLifecycleKind.PREPARED_RESULT])

    committed = frames[CoordinatorLifecycleKind.COMMITTED]
    with pytest.raises(CoordinatorLifecycleError, match="candidate digest"):
        child.accept(_changed_frame(committed, candidate_sha256="6" * 64))
    child.accept(committed)
    channel = frames[CoordinatorLifecycleKind.CHANNEL_EVIDENCE]
    with pytest.raises(CoordinatorLifecycleError, match="roster digest"):
        child.accept(_changed_frame(channel, roster_sha256="6" * 64))
    with pytest.raises(CoordinatorLifecycleError, match="accepted-worker evidence digest"):
        child.accept(_changed_frame(channel, accepted_evidence_sha256="6" * 64))
    child.accept(channel)
    child.finish()

    parent = CoordinatorLifecycleSequence(CoordinatorLifecycleDirection.PARENT_TO_CHILD)
    parent.accept(frames[CoordinatorLifecycleKind.ROSTER])
    with pytest.raises(CoordinatorLifecycleError, match="membership fence"):
        parent.accept(
            _changed_frame(
                frames[CoordinatorLifecycleKind.COMMIT_GO],
                membership_epoch=ready.membership_epoch + 1,
            )
        )
    assert parent.expected_kind is CoordinatorLifecycleKind.COMMIT_GO
    parent.accept(frames[CoordinatorLifecycleKind.COMMIT_GO])
    parent.finish()


def test_duplex_transcript_snapshots_external_ready_authority(
    transcript_material: tuple[ReadyLifecyclePayload, bytes, Any],
) -> None:
    ready, candidate, _ = transcript_material
    supplied = replace(ready)
    transcript = CoordinatorLifecycleTranscript(supplied)
    object.__setattr__(supplied, "coordinator_pid", supplied.coordinator_pid + 1)
    exposed = transcript.trusted_ready
    object.__setattr__(exposed, "coordinator_pid", exposed.coordinator_pid + 2)

    transcript.accept(
        _authority_frames(ready, candidate, b"evidence")[CoordinatorLifecycleKind.READY]
    )
    assert transcript.trusted_ready == ready
    _assert_transcript_expected(transcript, CoordinatorLifecycleKind.ROSTER)
    with pytest.raises(CoordinatorLifecycleError, match="trusted_ready"):
        CoordinatorLifecycleTranscript(cast(Any, object()))


def test_duplex_transcript_rejects_wrong_api_phase_and_invalid_candidate_wire(
    transcript_material: tuple[ReadyLifecyclePayload, bytes, Any],
) -> None:
    ready, candidate, expectations = transcript_material
    transcript = CoordinatorLifecycleTranscript(ready)

    with pytest.raises(CoordinatorLifecycleError, match="exact CoordinatorLifecycleFrame"):
        transcript.accept(cast(Any, object()))
    with pytest.raises(CoordinatorLifecycleError, match="only after PREPARED_RESULT"):
        transcript.retain_candidate(candidate, expectations)
    with pytest.raises(CoordinatorLifecycleError, match="only after CHANNEL_EVIDENCE"):
        transcript.retain_channel_evidence(b"")
    with pytest.raises(CoordinatorLifecycleError, match="next required kind is READY"):
        transcript.finish()
    _assert_transcript_expected(transcript, CoordinatorLifecycleKind.READY)

    invalid_candidate = b"not-a-prepared-candidate"
    invalid_frames = _authority_frames(ready, invalid_candidate, b"evidence")
    for kind in (
        CoordinatorLifecycleKind.READY,
        CoordinatorLifecycleKind.ROSTER,
        CoordinatorLifecycleKind.WORKERS_ACCEPTED,
        CoordinatorLifecycleKind.PREPARED_RESULT,
    ):
        transcript.accept(invalid_frames[kind])
    with pytest.raises(CoordinatorLifecycleError, match="exact bytes"):
        transcript.retain_candidate(cast(Any, bytearray(invalid_candidate)), expectations)
    with pytest.raises(CoordinatorLifecycleError, match="failed independent validation"):
        transcript.retain_candidate(invalid_candidate, expectations)
    _assert_transcript_flags(
        transcript,
        candidate_retention=True,
        evidence_retention=False,
        finishable=False,
        complete=False,
    )


def test_sequence_and_kind_helpers_reject_nonexact_enums_and_frames() -> None:
    with pytest.raises(CoordinatorLifecycleError):
        CoordinatorLifecycleSequence(cast(Any, "child-to-parent"))
    with pytest.raises(CoordinatorLifecycleError):
        lifecycle_kind_direction(cast(Any, 1))
    sequence = CoordinatorLifecycleSequence(CoordinatorLifecycleDirection.CHILD_TO_PARENT)
    assert sequence.direction is CoordinatorLifecycleDirection.CHILD_TO_PARENT
    with pytest.raises(CoordinatorLifecycleError):
        sequence.accept(cast(Any, object()))


def test_payload_models_reject_boundary_violations() -> None:
    ready = cast(ReadyLifecyclePayload, _payload(CoordinatorLifecycleKind.READY))
    with pytest.raises(CoordinatorLifecycleError):
        replace(ready, socket_path="relative.sock")
    with pytest.raises(CoordinatorLifecycleError):
        replace(ready, socket_path=cast(Any, 7))
    with pytest.raises(CoordinatorLifecycleError):
        replace(ready, socket_path="/tmp//workers.sock")
    with pytest.raises(CoordinatorLifecycleError):
        replace(ready, socket_path="//tmp/workers.sock")
    with pytest.raises(CoordinatorLifecycleError, match="Unicode scalars"):
        replace(ready, socket_path="/tmp/\udc80")
    with pytest.raises(CoordinatorLifecycleError):
        replace(ready, socket_inode=0)
    with pytest.raises(CoordinatorLifecycleError):
        replace(ready, restore_required=cast(Any, 1))

    prepared = cast(
        PreparedResultLifecyclePayload,
        _payload(CoordinatorLifecycleKind.PREPARED_RESULT),
    )
    with pytest.raises(CoordinatorLifecycleError):
        replace(prepared, candidate_bytes=0)
    with pytest.raises(CoordinatorLifecycleError):
        replace(prepared, candidate_bytes=MAX_COORDINATOR_CANDIDATE_BYTES + 1)

    evidence = cast(
        ChannelEvidenceLifecyclePayload,
        _payload(CoordinatorLifecycleKind.CHANNEL_EVIDENCE),
    )
    with pytest.raises(CoordinatorLifecycleError):
        replace(evidence, channel_evidence_bytes=0)
    with pytest.raises(CoordinatorLifecycleError):
        replace(evidence, accepted_evidence_sha256="f" * 63)

    worker = _workers(1)[0]
    with pytest.raises(CoordinatorLifecycleError):
        replace(worker, pid=0)
    with pytest.raises(CoordinatorLifecycleError):
        replace(worker, uid=-1)

    roster = _roster_payload()
    with pytest.raises(CoordinatorLifecycleError, match="one entry per rank"):
        replace(roster, workers=roster.workers[:-1])
    with pytest.raises(CoordinatorLifecycleError, match="exact WorkerRosterEntry"):
        replace(roster, workers=cast(Any, (object(), *roster.workers[1:])))
    duplicate = replace(roster.workers[1], pid=roster.workers[0].pid)
    with pytest.raises(CoordinatorLifecycleError, match="unique"):
        replace(roster, workers=(roster.workers[0], duplicate, *roster.workers[2:]))


@pytest.mark.parametrize("kind", list(CoordinatorLifecycleKind))
def test_payload_subclasses_are_rejected(kind: CoordinatorLifecycleKind) -> None:
    payload = _payload(kind)
    payload_type = type(payload)
    derived_type = cast(Any, type(f"Derived{payload_type.__name__}", (payload_type,), {}))
    arguments = {field.name: getattr(payload, field.name) for field in fields(cast(Any, payload))}
    with pytest.raises(CoordinatorLifecycleError, match="exact"):
        derived_type(**arguments)


def test_config_frame_and_roster_entry_subclasses_are_rejected() -> None:
    class DerivedConfig(CoordinatorProcessConfig):
        pass

    class DerivedRecovery(CoordinatorRecoverySource):
        pass

    class DerivedFrame(CoordinatorLifecycleFrame):
        pass

    class DerivedWorker(WorkerRosterEntry):
        pass

    config = _config()
    recovery = _recovery()
    frame = _frame(CoordinatorLifecycleKind.READY)
    worker = _workers(1)[0]
    with pytest.raises(CoordinatorConfigError, match="exact CoordinatorProcessConfig"):
        DerivedConfig(**{field.name: getattr(config, field.name) for field in fields(config)})
    with pytest.raises(CoordinatorConfigError, match="exact CoordinatorRecoverySource"):
        DerivedRecovery(**{field.name: getattr(recovery, field.name) for field in fields(recovery)})
    with pytest.raises(CoordinatorLifecycleError, match="exact CoordinatorLifecycleFrame"):
        DerivedFrame(**{field.name: getattr(frame, field.name) for field in fields(frame)})
    with pytest.raises(CoordinatorLifecycleError, match="exact WorkerRosterEntry"):
        DerivedWorker(**{field.name: getattr(worker, field.name) for field in fields(worker)})


def test_module_is_torch_free_in_a_fresh_isolated_interpreter() -> None:
    import subprocess

    environment = os.environ.copy()
    source_path = os.fspath(Path(__file__).parents[1] / "src")
    command = (
        sys.executable,
        "-I",
        "-B",
        "-c",
        (
            "import sys;"
            f"sys.path.insert(0,{source_path!r});"
            "import shardlift.coordinator_wire;"
            "assert 'shardlift.coordinator_candidate' not in sys.modules;"
            "assert 'torch' not in sys.modules"
        ),
    )
    completed = subprocess.run(
        command,
        env=environment,
        check=False,
        capture_output=True,
        timeout=10,
    )
    assert completed.returncode == 0, completed.stderr.decode(errors="replace")
