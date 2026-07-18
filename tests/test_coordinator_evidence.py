from __future__ import annotations

import hashlib
import os
import subprocess
import sys
from dataclasses import fields, replace
from pathlib import Path
from typing import Any, cast

import pytest

import shardlift.coordinator_evidence as coordinator_evidence_module
from shardlift.canonical import JSONValue, decode_canonical_json, encode_canonical_json
from shardlift.coordinator_evidence import (
    ACCEPTED_WORKER_EVIDENCE_SCHEMA,
    CHANNEL_EVIDENCE_SCHEMA,
    MAX_CHANNEL_CLEANUP_ERROR_CHARACTERS,
    MAX_CHANNEL_CLEANUP_ERRORS,
    MAX_CHANNEL_EVIDENCE_BYTES,
    MAX_CHANNEL_EVIDENCE_DEPTH,
    MAX_CHANNEL_EVIDENCE_ITEMS,
    MAX_CHANNEL_FRAME_BYTES,
    ChannelEvidenceContext,
    ChannelEvidenceExpectations,
    ChannelEvidenceSnapshot,
    ChannelHelloEvidence,
    ChannelWorkerEvidence,
    CoordinatorChannelEvidence,
    CoordinatorEvidenceError,
    CoordinatorEvidenceLimitError,
    StepChannelByteEvidence,
    accepted_local_step_coordinator_evidence_sha256,
    accepted_worker_evidence_sha256,
    channel_evidence_sha256,
    decode_channel_evidence,
    encode_channel_evidence,
    encode_local_step_coordinator_evidence,
    expected_accepted_worker_evidence_sha256,
    snapshot_local_step_coordinator_evidence,
)
from shardlift.coordinator_wire import (
    ChannelEvidenceLifecyclePayload,
    ReadyLifecyclePayload,
    RosterLifecyclePayload,
    WorkerRosterEntry,
    coordinator_roster_sha256,
)
from shardlift.messages import ControlKind, ControlMessage, encode_control_message
from shardlift.processes import MAX_ARG_BYTES
from shardlift.protocol import Envelope

RUN_ID = "a" * 64
OTHER_RUN_ID = "1" * 64
SESSION_ID = "b" * 32
MODEL_SHA256 = "c" * 64
PRIOR_SHA256 = "d" * 64
CANDIDATE_SHA256 = "e" * 64
WORLD_SIZE = 3


def _ready(**changes: object) -> ReadyLifecyclePayload:
    values: dict[str, object] = {
        "coordinator_pid": 4321,
        "coordinator_uid": 1000,
        "coordinator_gid": 1001,
        "run_id": RUN_ID,
        "session_id": SESSION_ID,
        "membership_epoch": 7,
        "world_size": WORLD_SIZE,
        "socket_path": "/home/ubuntu/gitcode/shardlift/.t/coordinator.sock",
        "socket_device": 31,
        "socket_inode": 41,
        "model_schema_sha256": MODEL_SHA256,
        "prior_global_step": 9,
        "prior_cursor_epoch": 2,
        "prior_cursor_batch": 1,
        "prior_logical_state_sha256": PRIOR_SHA256,
        "restore_required": True,
    }
    values.update(changes)
    return ReadyLifecyclePayload(**cast(Any, values))


def _roster(
    world_size: int = WORLD_SIZE,
    *,
    uid: int = 1000,
    gid: int = 1001,
) -> tuple[WorkerRosterEntry, ...]:
    return tuple(
        WorkerRosterEntry(rank=rank, pid=5000 + rank, uid=uid, gid=gid)
        for rank in range(world_size)
    )


def _context(
    *,
    ready: ReadyLifecyclePayload | None = None,
    workers: tuple[WorkerRosterEntry, ...] | None = None,
) -> ChannelEvidenceContext:
    trusted_ready = ready or _ready()
    trusted_workers = workers or _roster(
        trusted_ready.world_size,
        uid=trusted_ready.coordinator_uid,
        gid=trusted_ready.coordinator_gid,
    )
    roster_sha256 = coordinator_roster_sha256(
        run_id=trusted_ready.run_id,
        session_id=trusted_ready.session_id,
        membership_epoch=trusted_ready.membership_epoch,
        world_size=trusted_ready.world_size,
        workers=trusted_workers,
    )
    roster = RosterLifecyclePayload(
        run_id=trusted_ready.run_id,
        session_id=trusted_ready.session_id,
        membership_epoch=trusted_ready.membership_epoch,
        world_size=trusted_ready.world_size,
        roster_sha256=roster_sha256,
        workers=trusted_workers,
    )
    return ChannelEvidenceContext(ready=trusted_ready, roster=roster)


def _hello_control_sha256(
    context: ChannelEvidenceContext,
    worker: WorkerRosterEntry,
) -> str:
    encoded = encode_control_message(
        ControlMessage(
            ControlKind.HELLO,
            {
                "model_schema_sha256": context.ready.model_schema_sha256,
                "pid": worker.pid,
                "uid": worker.uid,
            },
        )
    )
    return hashlib.sha256(encoded).hexdigest()


def _worker(
    context: ChannelEvidenceContext,
    worker_rank: int,
    **changes: object,
) -> ChannelWorkerEvidence:
    roster = context.workers[worker_rank]
    values: dict[str, object] = {
        "rank": worker_rank,
        "peer_pid": roster.pid,
        "peer_uid": roster.uid,
        "peer_gid": roster.gid,
        "sent_frame_bytes": 10_000 + worker_rank,
        "received_frame_bytes": 20_000 + worker_rank,
        "channel_closed": True,
        "hello": ChannelHelloEvidence(
            run_id=context.run_id,
            session_id=context.session_id,
            membership_epoch=context.membership_epoch,
            worker_id=f"worker-{worker_rank:03d}",
            rank=worker_rank,
            world_size=context.world_size,
            step=0,
        ),
        "hello_control_sha256": _hello_control_sha256(context, roster),
    }
    values.update(changes)
    return ChannelWorkerEvidence(**cast(Any, values))


def _snapshot(
    context: ChannelEvidenceContext | None = None,
    **changes: object,
) -> ChannelEvidenceSnapshot:
    trusted = context or _context()
    values: dict[str, object] = {
        "cleanup_attempted": True,
        "listener_created": True,
        "listener_closed": True,
        "listener_path_cleanup_complete": True,
        "inflight_transport_present": False,
        "inflight_transport_closed": None,
        "roster_authenticated": True,
        "acceptance_complete": True,
        "workers": tuple(_worker(trusted, rank) for rank in range(trusted.world_size)),
        "cleanup_errors": (),
        "cleanup_errors_truncated": False,
    }
    values.update(changes)
    return ChannelEvidenceSnapshot(**cast(Any, values))


def _step_channel_bytes(
    world_size: int = WORLD_SIZE,
    *,
    sent_frame_bytes: int | None = 1,
    received_frame_bytes: int | None = 2,
) -> tuple[StepChannelByteEvidence, ...]:
    return tuple(
        StepChannelByteEvidence(
            rank=rank,
            sent_frame_bytes=sent_frame_bytes,
            received_frame_bytes=received_frame_bytes,
        )
        for rank in range(world_size)
    )


def _material() -> tuple[
    ChannelEvidenceContext,
    ChannelEvidenceSnapshot,
    ChannelEvidenceExpectations,
    bytes,
]:
    context = _context()
    snapshot = _snapshot(context)
    accepted = accepted_worker_evidence_sha256(snapshot, context)
    expectations = ChannelEvidenceExpectations(
        context=context,
        candidate_sha256=CANDIDATE_SHA256,
        accepted_evidence_sha256=accepted,
    )
    encoded = encode_channel_evidence(
        snapshot,
        expectations,
        step_channel_bytes=_step_channel_bytes(context.world_size),
    )
    return context, snapshot, expectations, encoded


def _document(encoded: bytes) -> dict[str, JSONValue]:
    value = decode_canonical_json(
        encoded,
        max_bytes=MAX_CHANNEL_EVIDENCE_BYTES,
        max_depth=MAX_CHANNEL_EVIDENCE_DEPTH,
        max_items=MAX_CHANNEL_EVIDENCE_ITEMS,
    )
    assert type(value) is dict
    return value


def _encoded_document(document: dict[str, JSONValue]) -> bytes:
    return encode_canonical_json(
        document,
        max_bytes=MAX_CHANNEL_EVIDENCE_BYTES,
        max_depth=MAX_CHANNEL_EVIDENCE_DEPTH + 10,
        max_items=MAX_CHANNEL_EVIDENCE_ITEMS * 4,
    )


def test_round_trip_is_canonical_deterministic_detached_and_bounded() -> None:
    context, snapshot, expectations, encoded = _material()
    step_channel_bytes = _step_channel_bytes(context.world_size)

    decoded = decode_channel_evidence(encoded, expectations)

    assert type(decoded) is CoordinatorChannelEvidence
    assert decoded.snapshot == snapshot
    assert decoded.snapshot is not snapshot
    assert decoded.snapshot.workers is not snapshot.workers
    assert decoded.snapshot.workers[0] is not snapshot.workers[0]
    assert decoded.context is not context
    assert decoded.context.ready is not context.ready
    assert decoded.context.workers is not context.workers
    assert decoded.step_channel_bytes == step_channel_bytes
    assert decoded.step_channel_bytes is not step_channel_bytes
    assert decoded.step_channel_bytes[0] is not step_channel_bytes[0]
    assert (
        encode_channel_evidence(
            decoded.snapshot,
            expectations,
            step_channel_bytes=decoded.step_channel_bytes,
        )
        == encoded
    )
    assert channel_evidence_sha256(encoded) == hashlib.sha256(encoded).hexdigest()
    assert expectations.accepted_evidence_sha256 == (
        "ef0586d165b16fb30d0b8f47118f002c1bcdf91159bcee10816df3eeaf3b0569"
    )
    assert len(encoded) == 2_338
    assert channel_evidence_sha256(encoded) == (
        "8c8b8690c484d262730f371d14001229585364b1a167ca221a08de221e5f280b"
    )
    assert 0 < len(encoded) <= MAX_CHANNEL_EVIDENCE_BYTES < MAX_ARG_BYTES
    assert _document(encoded)["schema"] == CHANNEL_EVIDENCE_SCHEMA
    assert CHANNEL_EVIDENCE_SCHEMA == "shardlift.coordinator.channel-evidence-blob.v2"

    lifecycle = ChannelEvidenceLifecyclePayload(
        coordinator_pid=context.coordinator_pid,
        run_id=context.run_id,
        session_id=context.session_id,
        membership_epoch=context.membership_epoch,
        world_size=context.world_size,
        candidate_sha256=expectations.candidate_sha256,
        roster_sha256=context.roster_sha256,
        accepted_evidence_sha256=expectations.accepted_evidence_sha256,
        channel_evidence_sha256=channel_evidence_sha256(encoded),
        channel_evidence_bytes=len(encoded),
    )
    assert lifecycle.accepted_evidence_sha256 == expectations.accepted_evidence_sha256


def test_v2_keeps_the_v1_accepted_worker_document_and_digest_unchanged() -> None:
    context, snapshot, expectations, encoded = _material()
    decoded = decode_channel_evidence(encoded, expectations)

    assert ACCEPTED_WORKER_EVIDENCE_SCHEMA == ("shardlift.coordinator.accepted-worker-evidence.v1")
    assert expected_accepted_worker_evidence_sha256(context) == (
        "ef0586d165b16fb30d0b8f47118f002c1bcdf91159bcee10816df3eeaf3b0569"
    )
    assert accepted_worker_evidence_sha256(snapshot, context) == (
        expectations.accepted_evidence_sha256
    )
    assert accepted_worker_evidence_sha256(decoded.snapshot, decoded.context) == (
        expectations.accepted_evidence_sha256
    )
    accepted_document = coordinator_evidence_module._accepted_document(context)
    assert accepted_document["schema"] == ACCEPTED_WORKER_EVIDENCE_SCHEMA
    assert "step_channel_bytes" not in accepted_document


@pytest.mark.parametrize("world_size", [1, 12])
@pytest.mark.parametrize("restore_required", [False, True])
def test_round_trip_topology_and_recovery_boundaries(
    world_size: int,
    restore_required: bool,
) -> None:
    context = _context(
        ready=_ready(
            world_size=world_size,
            restore_required=restore_required,
        )
    )
    snapshot = _snapshot(context)
    accepted = expected_accepted_worker_evidence_sha256(context)
    assert accepted_worker_evidence_sha256(snapshot, context) == accepted
    expectations = ChannelEvidenceExpectations(
        context=context,
        candidate_sha256=CANDIDATE_SHA256,
        accepted_evidence_sha256=accepted,
    )
    encoded = encode_channel_evidence(
        snapshot,
        expectations,
        step_channel_bytes=_step_channel_bytes(context.world_size),
    )
    decoded = decode_channel_evidence(encoded, expectations)

    assert len(decoded.snapshot.workers) == world_size
    assert decoded.context.ready.restore_required is restore_required


def test_accepted_anchor_ignores_only_evolving_telemetry_and_cleanup() -> None:
    context = _context()
    before = _snapshot(
        context,
        cleanup_attempted=False,
        workers=tuple(
            _worker(
                context,
                rank,
                sent_frame_bytes=0,
                received_frame_bytes=None,
                channel_closed=False,
            )
            for rank in range(context.world_size)
        ),
        cleanup_errors=("rank 0 counter unavailable",),
    )
    after = _snapshot(
        context,
        cleanup_attempted=True,
        workers=tuple(
            _worker(
                context,
                rank,
                sent_frame_bytes=MAX_CHANNEL_FRAME_BYTES,
                received_frame_bytes=MAX_CHANNEL_FRAME_BYTES,
                channel_closed=None,
            )
            for rank in range(context.world_size)
        ),
        cleanup_errors=("rank 2 close failed",),
    )

    assert accepted_worker_evidence_sha256(before, context) == (
        accepted_worker_evidence_sha256(after, context)
    )
    assert accepted_worker_evidence_sha256(before, context) == (
        expected_accepted_worker_evidence_sha256(context)
    )


@pytest.mark.parametrize(
    "changes",
    [
        {"coordinator_pid": 4322},
        {"coordinator_uid": 1002},
        {"coordinator_gid": 1003},
        {"run_id": OTHER_RUN_ID},
        {"session_id": "1" * 32},
        {"membership_epoch": 8},
        {"world_size": 2},
        {"socket_path": "/home/ubuntu/gitcode/shardlift/.t/other.sock"},
        {"socket_device": 32},
        {"socket_inode": 42},
        {"model_schema_sha256": "2" * 64},
        {"prior_global_step": 10},
        {"prior_cursor_epoch": 3},
        {"prior_cursor_batch": 2},
        {"prior_logical_state_sha256": "3" * 64},
        {"restore_required": False},
    ],
)
def test_accepted_anchor_binds_every_ready_authority_class(
    changes: dict[str, object],
) -> None:
    original_context = _context()
    changed_context = _context(ready=_ready(**changes))

    assert accepted_worker_evidence_sha256(
        _snapshot(original_context),
        original_context,
    ) != accepted_worker_evidence_sha256(
        _snapshot(changed_context),
        changed_context,
    )


def test_context_deep_snapshots_ready_and_roster_aliases() -> None:
    ready = _ready()
    workers = _roster()
    context = _context(ready=ready, workers=workers)

    object.__setattr__(ready, "socket_inode", 999)
    object.__setattr__(workers[0], "pid", 9999)

    assert context.ready.socket_inode == 41
    assert context.workers[0].pid == 5000
    assert context.ready is not ready
    assert context.workers[0] is not workers[0]
    accepted_worker_evidence_sha256(_snapshot(context), context)


def test_context_rejects_authority_mutation_during_deep_snapshot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ready = _ready()
    roster = _context(ready=ready).roster
    original_copy_ready = coordinator_evidence_module._copy_ready
    copy_calls = 0

    def racing_copy_ready(value: ReadyLifecyclePayload) -> ReadyLifecyclePayload:
        nonlocal copy_calls
        copied = original_copy_ready(value)
        copy_calls += 1
        if copy_calls == 1:
            object.__setattr__(ready, "socket_inode", 999)
        return copied

    monkeypatch.setattr(coordinator_evidence_module, "_copy_ready", racing_copy_ready)

    with pytest.raises(CoordinatorEvidenceError, match="changed while being snapshotted"):
        ChannelEvidenceContext(ready=ready, roster=roster)


def test_expectations_reject_context_mutation_during_deep_snapshot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    context = _context()
    accepted = expected_accepted_worker_evidence_sha256(context)
    original_copy_context = coordinator_evidence_module._copy_context

    def racing_copy_context(value: ChannelEvidenceContext) -> ChannelEvidenceContext:
        copied = original_copy_context(value)
        object.__setattr__(value.ready, "socket_inode", 999)
        return copied

    monkeypatch.setattr(coordinator_evidence_module, "_copy_context", racing_copy_context)

    with pytest.raises(CoordinatorEvidenceError, match="changed"):
        ChannelEvidenceExpectations(
            context=context,
            candidate_sha256=CANDIDATE_SHA256,
            accepted_evidence_sha256=accepted,
        )


def test_encode_uses_an_operation_local_expectations_snapshot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, snapshot, expectations, _ = _material()
    original_validate = coordinator_evidence_module._validate_snapshot_against_context

    def mutate_source_after_snapshot(
        value: object,
        context: ChannelEvidenceContext,
    ) -> ChannelEvidenceSnapshot:
        object.__setattr__(expectations, "candidate_sha256", "f" * 64)
        return original_validate(value, context)

    monkeypatch.setattr(
        coordinator_evidence_module,
        "_validate_snapshot_against_context",
        mutate_source_after_snapshot,
    )

    encoded = encode_channel_evidence(
        snapshot,
        expectations,
        step_channel_bytes=_step_channel_bytes(len(snapshot.workers)),
    )

    assert _document(encoded)["candidate_sha256"] == CANDIDATE_SHA256


def test_snapshot_rejects_mutation_during_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    context = _context()
    snapshot = _snapshot(context, cleanup_attempted=False)
    accepted = accepted_worker_evidence_sha256(snapshot, context)
    expectations = ChannelEvidenceExpectations(
        context=context,
        candidate_sha256=CANDIDATE_SHA256,
        accepted_evidence_sha256=accepted,
    )
    original_post_init = ChannelEvidenceSnapshot.__post_init__

    def racing_post_init(value: ChannelEvidenceSnapshot) -> None:
        original_post_init(value)
        if value is snapshot:
            object.__setattr__(value, "cleanup_attempted", True)

    monkeypatch.setattr(ChannelEvidenceSnapshot, "__post_init__", racing_post_init)

    with pytest.raises(CoordinatorEvidenceError, match="changed while being snapshotted"):
        encode_channel_evidence(
            snapshot,
            expectations,
            step_channel_bytes=_step_channel_bytes(len(snapshot.workers)),
        )


def test_decode_rejects_blob_for_source_mutated_after_expectations_snapshot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    context, snapshot, expectations, _ = _material()
    changed_expectations = ChannelEvidenceExpectations(
        context=context,
        candidate_sha256="f" * 64,
        accepted_evidence_sha256=expectations.accepted_evidence_sha256,
    )
    changed_encoded = encode_channel_evidence(
        snapshot,
        changed_expectations,
        step_channel_bytes=_step_channel_bytes(len(snapshot.workers)),
    )
    original_decode = cast(Any, coordinator_evidence_module.__dict__["decode_canonical_json"])

    def mutate_source_during_decode(*args: object, **kwargs: object) -> JSONValue:
        object.__setattr__(expectations, "candidate_sha256", "f" * 64)
        return cast(JSONValue, original_decode(*args, **kwargs))

    monkeypatch.setattr(
        coordinator_evidence_module,
        "decode_canonical_json",
        mutate_source_during_decode,
    )

    with pytest.raises(CoordinatorEvidenceError, match="candidate_sha256"):
        decode_channel_evidence(changed_encoded, expectations)


def test_expected_anchor_uses_an_operation_local_context_snapshot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    context = _context()
    baseline = expected_accepted_worker_evidence_sha256(context)
    original_document = coordinator_evidence_module._accepted_document

    def mutate_source_after_snapshot(
        trusted: ChannelEvidenceContext,
    ) -> dict[str, JSONValue]:
        object.__setattr__(context.ready, "socket_inode", 999)
        return original_document(trusted)

    monkeypatch.setattr(
        coordinator_evidence_module,
        "_accepted_document",
        mutate_source_after_snapshot,
    )

    assert expected_accepted_worker_evidence_sha256(context) == baseline


@pytest.mark.parametrize(
    "worker",
    [
        WorkerRosterEntry(rank=0, pid=4321, uid=1000, gid=1001),
        WorkerRosterEntry(rank=0, pid=5000, uid=1002, gid=1001),
        WorkerRosterEntry(rank=0, pid=5000, uid=1000, gid=1003),
    ],
)
def test_context_rejects_roster_credentials_inconsistent_with_ready(
    worker: WorkerRosterEntry,
) -> None:
    workers = (worker, *_roster()[1:])
    with pytest.raises(CoordinatorEvidenceError, match="coordinator"):
        _context(workers=workers)


def test_context_rejects_ready_roster_fence_mismatch() -> None:
    original = _context()
    with pytest.raises(CoordinatorEvidenceError, match="fences differ"):
        ChannelEvidenceContext(
            ready=_ready(run_id=OTHER_RUN_ID),
            roster=original.roster,
        )


def test_context_and_expectation_internal_mutations_fail_closed() -> None:
    context, snapshot, expectations, _ = _material()
    object.__setattr__(context.ready, "socket_inode", 999)
    with pytest.raises(CoordinatorEvidenceError, match="context changed"):
        accepted_worker_evidence_sha256(snapshot, context)

    object.__setattr__(expectations, "candidate_sha256", "0" * 64)
    with pytest.raises(CoordinatorEvidenceError, match="expectations changed"):
        encode_channel_evidence(
            snapshot,
            expectations,
            step_channel_bytes=_step_channel_bytes(len(snapshot.workers)),
        )

    other = _context()
    object.__setattr__(other.roster, "roster_sha256", "0" * 64)
    with pytest.raises(CoordinatorEvidenceError):
        expected_accepted_worker_evidence_sha256(other)


def test_expectations_deep_snapshot_their_input_context() -> None:
    context = _context()
    snapshot = _snapshot(context)
    expectations = ChannelEvidenceExpectations(
        context=context,
        candidate_sha256=CANDIDATE_SHA256,
        accepted_evidence_sha256=accepted_worker_evidence_sha256(snapshot, context),
    )
    object.__setattr__(context.ready, "socket_inode", 999)

    encoded = encode_channel_evidence(
        snapshot,
        expectations,
        step_channel_bytes=_step_channel_bytes(len(snapshot.workers)),
    )
    assert decode_channel_evidence(encoded, expectations).context.ready.socket_inode == 41


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"roster_authenticated": False}, "authenticated worker roster"),
        ({"acceptance_complete": False}, "completed WELCOME"),
        ({"listener_created": False}, "listener cleanup"),
        ({"listener_closed": False}, "listener cleanup"),
        ({"listener_path_cleanup_complete": False}, "listener cleanup"),
        ({"inflight_transport_present": True}, "in-flight transport"),
        ({"inflight_transport_closed": False}, "in-flight transport"),
        ({"cleanup_attempted": 1}, "exact boolean"),
        ({"cleanup_errors": []}, "exact tuple"),
        ({"workers": []}, "non-empty exact tuple"),
    ],
)
def test_snapshot_rejects_invalid_authentication_and_resource_semantics(
    changes: dict[str, object],
    match: str,
) -> None:
    with pytest.raises(CoordinatorEvidenceError, match=match):
        _snapshot(**cast(Any, changes))


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"rank": True}, "plain integer"),
        ({"peer_pid": 0}, "plain integer"),
        ({"peer_uid": -1}, "plain integer"),
        ({"peer_gid": -1}, "plain integer"),
        ({"sent_frame_bytes": True}, "plain integer"),
        ({"sent_frame_bytes": -1}, "plain integer"),
        (
            {"sent_frame_bytes": MAX_CHANNEL_FRAME_BYTES + 1},
            "plain integer",
        ),
        ({"received_frame_bytes": -1}, "plain integer"),
        ({"channel_closed": 1}, "exact boolean"),
        ({"hello_control_sha256": "A" * 64}, "lowercase hexadecimal"),
    ],
)
def test_worker_evidence_rejects_type_and_transport_bound_violations(
    changes: dict[str, object],
    match: str,
) -> None:
    with pytest.raises(CoordinatorEvidenceError, match=match):
        _worker(_context(), 0, **cast(Any, changes))


@pytest.mark.parametrize(
    ("sent_frame_bytes", "received_frame_bytes", "match"),
    [
        (True, 1, "plain integer"),
        (1, False, "plain integer"),
        (-1, 1, "plain integer"),
        (1, -1, "plain integer"),
        (MAX_CHANNEL_FRAME_BYTES + 1, 1, "plain integer"),
        (1, MAX_CHANNEL_FRAME_BYTES + 1, "plain integer"),
        (None, 1, "must both be integers"),
        (1, None, "must both be integers"),
    ],
)
def test_step_channel_byte_values_are_paired_plain_bounded_integers_or_none(
    sent_frame_bytes: object,
    received_frame_bytes: object,
    match: str,
) -> None:
    with pytest.raises(CoordinatorEvidenceError, match=match):
        StepChannelByteEvidence(
            rank=0,
            sent_frame_bytes=cast(Any, sent_frame_bytes),
            received_frame_bytes=cast(Any, received_frame_bytes),
        )


def test_step_channel_byte_encoder_requires_exact_complete_rank_ordered_tuple() -> None:
    context, snapshot, expectations, _ = _material()
    canonical = _step_channel_bytes(context.world_size)
    invalid_values: tuple[object, ...] = (
        list(canonical),
        canonical[:-1],
        tuple(reversed(canonical)),
        (*canonical[:-1], object()),
    )

    for invalid in invalid_values:
        with pytest.raises(
            CoordinatorEvidenceError, match=r"exact tuple|world_size|rank order|exact"
        ):
            encode_channel_evidence(
                snapshot,
                expectations,
                step_channel_bytes=cast(Any, invalid),
            )


@pytest.mark.parametrize(
    ("sent_delta", "received_delta", "sent_total", "received_total", "match"),
    [
        (1, 2, None, 20_000, "exact final worker byte totals"),
        (1, 2, 10_000, None, "exact final worker byte totals"),
        (10_000, 2, 10_000, 20_000, "less than final worker totals"),
        (1, 20_000, 10_000, 20_000, "less than final worker totals"),
    ],
)
def test_step_channel_byte_deltas_must_be_strictly_below_exact_final_totals(
    sent_delta: int,
    received_delta: int,
    sent_total: int | None,
    received_total: int | None,
    match: str,
) -> None:
    context = _context()
    workers = (
        _worker(
            context,
            0,
            sent_frame_bytes=sent_total,
            received_frame_bytes=received_total,
        ),
        *(_worker(context, rank) for rank in range(1, context.world_size)),
    )
    snapshot = _snapshot(context, workers=workers)
    expectations = ChannelEvidenceExpectations(
        context=context,
        candidate_sha256=CANDIDATE_SHA256,
        accepted_evidence_sha256=accepted_worker_evidence_sha256(snapshot, context),
    )
    step_channel_bytes = (
        StepChannelByteEvidence(
            rank=0,
            sent_frame_bytes=sent_delta,
            received_frame_bytes=received_delta,
        ),
        *_step_channel_bytes(context.world_size)[1:],
    )

    with pytest.raises(CoordinatorEvidenceError, match=match):
        encode_channel_evidence(
            snapshot,
            expectations,
            step_channel_bytes=step_channel_bytes,
        )


def test_none_step_channel_bytes_are_preserved_as_diagnostic_wire_values() -> None:
    context = _context()
    snapshot = _snapshot(
        context,
        workers=tuple(
            _worker(
                context,
                rank,
                sent_frame_bytes=None,
                received_frame_bytes=None,
            )
            for rank in range(context.world_size)
        ),
    )
    expectations = ChannelEvidenceExpectations(
        context=context,
        candidate_sha256=CANDIDATE_SHA256,
        accepted_evidence_sha256=accepted_worker_evidence_sha256(snapshot, context),
    )
    diagnostic = _step_channel_bytes(
        context.world_size,
        sent_frame_bytes=None,
        received_frame_bytes=None,
    )

    encoded = encode_channel_evidence(
        snapshot,
        expectations,
        step_channel_bytes=diagnostic,
    )
    decoded = decode_channel_evidence(encoded, expectations)

    assert decoded.step_channel_bytes == diagnostic
    assert _document(encoded)["step_channel_bytes"] == [
        {
            "rank": rank,
            "received_frame_bytes": None,
            "sent_frame_bytes": None,
        }
        for rank in range(context.world_size)
    ]


def test_decoded_evidence_deep_snapshots_step_channel_byte_values() -> None:
    context = _context()
    snapshot = _snapshot(context)
    accepted = accepted_worker_evidence_sha256(snapshot, context)
    source = _step_channel_bytes(context.world_size)
    decoded = CoordinatorChannelEvidence(
        context=context,
        candidate_sha256=CANDIDATE_SHA256,
        accepted_evidence_sha256=accepted,
        snapshot=snapshot,
        step_channel_bytes=source,
    )

    object.__setattr__(source[0], "sent_frame_bytes", 999)

    assert decoded.step_channel_bytes is not source
    assert decoded.step_channel_bytes[0] is not source[0]
    assert decoded.step_channel_bytes[0].sent_frame_bytes == 1


@pytest.mark.parametrize(
    "field",
    ["peer_pid", "peer_uid", "peer_gid", "hello", "hello_control_sha256"],
)
def test_snapshot_validation_rejects_every_authenticated_identity_mismatch(
    field: str,
) -> None:
    context = _context()
    worker = _worker(context, 0)
    if field == "hello":
        changed: object = replace(worker.hello, step=1)
    elif field == "hello_control_sha256":
        changed = "0" * 64
    else:
        changed = getattr(worker, field) + 1
    workers = (
        replace(worker, **cast(Any, {field: changed})),
        *(_worker(context, rank) for rank in range(1, context.world_size)),
    )
    snapshot = _snapshot(context, workers=workers)

    with pytest.raises(CoordinatorEvidenceError, match=r"trusted|HELLO"):
        accepted_worker_evidence_sha256(snapshot, context)


def test_workers_must_be_rank_ordered_and_cover_trusted_world() -> None:
    context = _context()
    workers = tuple(reversed(_snapshot(context).workers))
    with pytest.raises(CoordinatorEvidenceError, match="canonical rank order"):
        _snapshot(context, workers=workers)

    short = _snapshot(context).workers[:-1]
    with pytest.raises(CoordinatorEvidenceError, match="world_size"):
        accepted_worker_evidence_sha256(_snapshot(context, workers=short), context)


def test_cleanup_errors_are_closed_bounded_unicode_scalars() -> None:
    with pytest.raises(CoordinatorEvidenceError, match="1 to"):
        _snapshot(cleanup_errors=("",))
    with pytest.raises(CoordinatorEvidenceError, match="1 to"):
        _snapshot(cleanup_errors=("x" * (MAX_CHANNEL_CLEANUP_ERROR_CHARACTERS + 1),))
    with pytest.raises(CoordinatorEvidenceError, match="Unicode scalars"):
        _snapshot(cleanup_errors=("bad\ud800",))
    with pytest.raises(CoordinatorEvidenceError, match="at most"):
        _snapshot(cleanup_errors=("x",) * (MAX_CHANNEL_CLEANUP_ERRORS + 1))
    with pytest.raises(CoordinatorEvidenceError, match="fill its error record budget"):
        _snapshot(cleanup_errors=("x",), cleanup_errors_truncated=True)

    full = _snapshot(
        cleanup_errors=("x",) * MAX_CHANNEL_CLEANUP_ERRORS,
        cleanup_errors_truncated=True,
    )
    assert len(full.cleanup_errors) == MAX_CHANNEL_CLEANUP_ERRORS


def test_maximum_v2_semantic_profile_fits_the_wire_budget() -> None:
    context = _context(ready=_ready(world_size=12))
    snapshot = _snapshot(
        context,
        cleanup_errors=(chr(0) * MAX_CHANNEL_CLEANUP_ERROR_CHARACTERS,)
        * MAX_CHANNEL_CLEANUP_ERRORS,
        cleanup_errors_truncated=True,
    )
    accepted = expected_accepted_worker_evidence_sha256(context)
    expectations = ChannelEvidenceExpectations(
        context=context,
        candidate_sha256=CANDIDATE_SHA256,
        accepted_evidence_sha256=accepted,
    )
    encoded = encode_channel_evidence(
        snapshot,
        expectations,
        step_channel_bytes=_step_channel_bytes(context.world_size),
    )

    assert len(encoded) < MAX_CHANNEL_EVIDENCE_BYTES
    assert decode_channel_evidence(encoded, expectations).snapshot == snapshot


def test_final_encoding_requires_cleanup_attempt_but_preserves_incomplete_cleanup() -> None:
    context = _context()
    not_attempted = _snapshot(context, cleanup_attempted=False)
    accepted = accepted_worker_evidence_sha256(not_attempted, context)
    expectations = ChannelEvidenceExpectations(
        context=context,
        candidate_sha256=CANDIDATE_SHA256,
        accepted_evidence_sha256=accepted,
    )
    with pytest.raises(CoordinatorEvidenceError, match="attempted coordinator cleanup"):
        encode_channel_evidence(
            not_attempted,
            expectations,
            step_channel_bytes=_step_channel_bytes(context.world_size),
        )

    incomplete = _snapshot(
        context,
        workers=(
            replace(_worker(context, 0), channel_closed=False),
            *(_worker(context, rank) for rank in range(1, context.world_size)),
        ),
        cleanup_errors=("rank 0 channel close: OSError",),
    )
    expectations = replace(
        expectations,
        accepted_evidence_sha256=accepted_worker_evidence_sha256(incomplete, context),
    )
    encoded = encode_channel_evidence(
        incomplete,
        expectations,
        step_channel_bytes=_step_channel_bytes(context.world_size),
    )
    decoded = decode_channel_evidence(encoded, expectations)
    assert decoded.snapshot.cleanup_complete is False
    assert "cleanup_complete" not in _document(encoded)

    complete_after_retry = _snapshot(
        context,
        cleanup_errors=("rank 0 close failed once, retry succeeded",),
    )
    retried_encoded = encode_channel_evidence(
        complete_after_retry,
        expectations,
        step_channel_bytes=_step_channel_bytes(context.world_size),
    )
    retried = decode_channel_evidence(retried_encoded, expectations)
    assert retried.snapshot.cleanup_complete is True
    assert retried.snapshot.cleanup_errors


def test_final_encoding_rejects_wrong_workers_accepted_anchor() -> None:
    context = _context()
    snapshot = _snapshot(context)
    with pytest.raises(CoordinatorEvidenceError, match="trusted READY and roster"):
        ChannelEvidenceExpectations(
            context=context,
            candidate_sha256=CANDIDATE_SHA256,
            accepted_evidence_sha256="0" * 64,
        )
    assert snapshot.acceptance_complete


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("coordinator_pid", 4322),
        ("run_id", OTHER_RUN_ID),
        ("session_id", "1" * 32),
        ("membership_epoch", 8),
        ("world_size", 2),
        ("roster_sha256", "1" * 64),
        ("candidate_sha256", "2" * 64),
        ("accepted_evidence_sha256", "3" * 64),
    ],
)
def test_decode_rejects_every_tampered_authority_binding(
    key: str,
    value: JSONValue,
) -> None:
    _, _, expectations, encoded = _material()
    document = _document(encoded)
    document[key] = value

    with pytest.raises(CoordinatorEvidenceError, match=key):
        decode_channel_evidence(_encoded_document(document), expectations)


def test_cleanup_complete_is_derived_and_never_encoded() -> None:
    _, snapshot, expectations, encoded = _material()
    assert snapshot.cleanup_complete is True
    assert "cleanup_complete" not in _document(encoded)
    assert decode_channel_evidence(encoded, expectations).snapshot.cleanup_complete is True


@pytest.mark.parametrize("location", ["root", "worker", "hello", "step_channel"])
def test_decode_rejects_unknown_fields_at_every_object_level(location: str) -> None:
    _, _, expectations, encoded = _material()
    document = _document(encoded)
    if location == "root":
        target = document
    elif location in {"worker", "hello"}:
        workers = cast(list[JSONValue], document["workers"])
        worker = cast(dict[str, JSONValue], workers[0])
        target = (
            worker if location == "worker" else cast(dict[str, JSONValue], worker["hello_envelope"])
        )
    else:
        values = cast(list[JSONValue], document["step_channel_bytes"])
        target = cast(dict[str, JSONValue], values[0])
    target["unknown"] = 1
    with pytest.raises(CoordinatorEvidenceError, match="schema is not closed"):
        decode_channel_evidence(_encoded_document(document), expectations)


def test_decode_rejects_missing_fields_wrong_schema_and_exact_type_aliases() -> None:
    _, _, expectations, encoded = _material()
    for key, replacement, remove, match in (
        ("cleanup_errors", None, True, "schema is not closed"),
        ("step_channel_bytes", None, True, "schema is not closed"),
        (
            "schema",
            "shardlift.coordinator.channel-evidence-blob.v1",
            False,
            "unsupported",
        ),
        ("cleanup_attempted", 1, False, "exact boolean"),
        ("cleanup_errors", {}, False, "exact array"),
        ("workers", {}, False, "exact array"),
        ("step_channel_bytes", {}, False, "exact array"),
    ):
        document = _document(encoded)
        if remove:
            document.pop(key)
        else:
            document[key] = cast(JSONValue, replacement)
        with pytest.raises(CoordinatorEvidenceError, match=match):
            decode_channel_evidence(_encoded_document(document), expectations)


@pytest.mark.parametrize("remove", [False, True])
def test_decode_rejects_extra_or_missing_step_channel_byte_keys(remove: bool) -> None:
    _, _, expectations, encoded = _material()
    document = _document(encoded)
    values = cast(list[JSONValue], document["step_channel_bytes"])
    item = cast(dict[str, JSONValue], values[0])
    if remove:
        item.pop("received_frame_bytes")
    else:
        item["unknown"] = 0

    with pytest.raises(CoordinatorEvidenceError, match="schema is not closed"):
        decode_channel_evidence(_encoded_document(document), expectations)


@pytest.mark.parametrize("change", ["short", "wrong_order"])
def test_decode_rejects_incomplete_or_noncanonical_step_channel_rank_coverage(
    change: str,
) -> None:
    _, _, expectations, encoded = _material()
    document = _document(encoded)
    values = cast(list[JSONValue], document["step_channel_bytes"])
    if change == "short":
        values.pop()
        match = "world_size"
    else:
        first = cast(dict[str, JSONValue], values[0])
        first["rank"] = 1
        match = "rank order"

    with pytest.raises(CoordinatorEvidenceError, match=match):
        decode_channel_evidence(_encoded_document(document), expectations)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("sent_frame_bytes", True),
        ("received_frame_bytes", False),
        ("sent_frame_bytes", -1),
        ("received_frame_bytes", -1),
        ("sent_frame_bytes", MAX_CHANNEL_FRAME_BYTES + 1),
        ("received_frame_bytes", MAX_CHANNEL_FRAME_BYTES + 1),
        ("sent_frame_bytes", None),
        ("sent_frame_bytes", 10_000),
        ("received_frame_bytes", 20_000),
    ],
)
def test_decode_rejects_invalid_step_channel_byte_wire_values(
    key: str,
    value: JSONValue,
) -> None:
    _, _, expectations, encoded = _material()
    document = _document(encoded)
    values = cast(list[JSONValue], document["step_channel_bytes"])
    item = cast(dict[str, JSONValue], values[0])
    item[key] = value

    with pytest.raises(CoordinatorEvidenceError):
        decode_channel_evidence(_encoded_document(document), expectations)


def test_decode_rejects_noncanonical_duplicate_empty_and_nonbytes_inputs() -> None:
    _, _, expectations, encoded = _material()
    for invalid in (encoded + b" ", b'{"x":1,"x":2}', b"\xff", b""):
        with pytest.raises(CoordinatorEvidenceError):
            decode_channel_evidence(invalid, expectations)
    with pytest.raises(CoordinatorEvidenceError, match="exact bytes"):
        decode_channel_evidence(cast(Any, bytearray(encoded)), expectations)


def test_decode_rejects_oversize_depth_and_item_bombs() -> None:
    _, _, expectations, _ = _material()
    with pytest.raises(CoordinatorEvidenceLimitError, match="byte budget"):
        decode_channel_evidence(b"x" * (MAX_CHANNEL_EVIDENCE_BYTES + 1), expectations)

    deep: JSONValue = 0
    for _ in range(MAX_CHANNEL_EVIDENCE_DEPTH + 1):
        deep = [deep]
    deep_encoded = encode_canonical_json(
        {"x": deep},
        max_depth=MAX_CHANNEL_EVIDENCE_DEPTH + 10,
    )
    with pytest.raises(CoordinatorEvidenceLimitError):
        decode_channel_evidence(deep_encoded, expectations)

    many = encode_canonical_json(
        {"x": [0] * (MAX_CHANNEL_EVIDENCE_ITEMS + 1)},
        max_items=MAX_CHANNEL_EVIDENCE_ITEMS * 2,
    )
    with pytest.raises(CoordinatorEvidenceLimitError):
        decode_channel_evidence(many, expectations)


def test_decode_rejects_noncanonical_worker_telemetry_types_and_bounds() -> None:
    _, _, expectations, encoded = _material()
    cases: tuple[tuple[str, JSONValue], ...] = (
        ("sent_frame_bytes", -1),
        ("sent_frame_bytes", True),
        ("received_frame_bytes", MAX_CHANNEL_FRAME_BYTES + 1),
        ("channel_closed", 1),
        ("peer_pid", 0),
        ("hello_envelope", None),
        ("hello_control_sha256", "A" * 64),
    )
    for key, value in cases:
        document = _document(encoded)
        workers = cast(list[JSONValue], document["workers"])
        worker = cast(dict[str, JSONValue], workers[0])
        worker[key] = value
        with pytest.raises(CoordinatorEvidenceError):
            decode_channel_evidence(_encoded_document(document), expectations)


def test_candidate_binding_does_not_change_pre_candidate_accepted_anchor() -> None:
    context = _context()
    snapshot = _snapshot(context)
    accepted = accepted_worker_evidence_sha256(snapshot, context)
    first = ChannelEvidenceExpectations(
        context=context,
        candidate_sha256="1" * 64,
        accepted_evidence_sha256=accepted,
    )
    second = replace(first, candidate_sha256="2" * 64)

    assert accepted_worker_evidence_sha256(snapshot, context) == accepted
    step_channel_bytes = _step_channel_bytes(context.world_size)
    assert encode_channel_evidence(
        snapshot,
        first,
        step_channel_bytes=step_channel_bytes,
    ) != encode_channel_evidence(
        snapshot,
        second,
        step_channel_bytes=step_channel_bytes,
    )


def test_accepted_anchor_rejects_hello_control_hash_not_rederived_from_ready() -> None:
    context = _context()
    workers = (
        replace(_worker(context, 0), hello_control_sha256="0" * 64),
        *(_worker(context, rank) for rank in range(1, context.world_size)),
    )
    snapshot = _snapshot(context, workers=workers)
    with pytest.raises(CoordinatorEvidenceError, match="HELLO control"):
        accepted_worker_evidence_sha256(snapshot, context)


def test_local_adapter_round_trips_exact_local_evidence_without_aliases() -> None:
    from shardlift.local_cluster import (
        CoordinatorWorkerEvidence,
        LocalStepCoordinatorEvidence,
    )

    context = _context()
    local = LocalStepCoordinatorEvidence(
        cleanup_attempted=True,
        listener_created=True,
        listener_closed=True,
        listener_path_cleanup_complete=True,
        inflight_transport_present=False,
        inflight_transport_closed=None,
        roster_authenticated=True,
        acceptance_complete=True,
        workers=tuple(
            CoordinatorWorkerEvidence(
                rank=rank,
                peer_pid=worker.pid,
                peer_uid=worker.uid,
                peer_gid=worker.gid,
                sent_frame_bytes=100 + rank,
                received_frame_bytes=200 + rank,
                channel_closed=True,
                hello_envelope=Envelope(
                    run_id=context.run_id,
                    session_id=context.session_id,
                    membership_epoch=context.membership_epoch,
                    worker_id=f"worker-{rank:03d}",
                    rank=rank,
                    world_size=context.world_size,
                    step=0,
                ),
                hello_control_sha256=_hello_control_sha256(context, worker),
            )
            for rank, worker in enumerate(context.workers)
        ),
        cleanup_errors=(),
        cleanup_errors_truncated=False,
    )
    snapshot = snapshot_local_step_coordinator_evidence(local, context)
    accepted = accepted_local_step_coordinator_evidence_sha256(local, context)
    expectations = ChannelEvidenceExpectations(
        context=context,
        candidate_sha256=CANDIDATE_SHA256,
        accepted_evidence_sha256=accepted,
    )
    encoded = encode_local_step_coordinator_evidence(
        local,
        expectations,
        step_channel_bytes=_step_channel_bytes(context.world_size),
    )

    object.__delattr__(local.workers[0], "hello_control_sha256")
    with pytest.raises(CoordinatorEvidenceError, match="incomplete or unavailable"):
        snapshot_local_step_coordinator_evidence(local, context)
    object.__setattr__(local.workers[0].hello_envelope, "step", 1)
    assert snapshot.workers[0].hello.step == 0
    assert decode_channel_evidence(encoded, expectations).snapshot == snapshot


def test_local_adapter_rejects_subclasses_and_incomplete_acceptance() -> None:
    from shardlift.local_cluster import LocalStepCoordinatorEvidence

    class DerivedLocalEvidence(LocalStepCoordinatorEvidence):
        pass

    context = _context()
    values = {
        field.name: getattr(
            LocalStepCoordinatorEvidence(
                cleanup_attempted=True,
                listener_created=True,
                listener_closed=True,
                listener_path_cleanup_complete=True,
                inflight_transport_present=False,
                inflight_transport_closed=None,
                roster_authenticated=True,
                acceptance_complete=False,
                workers=(),
                cleanup_errors=(),
                cleanup_errors_truncated=False,
            ),
            field.name,
        )
        for field in fields(LocalStepCoordinatorEvidence)
    }
    derived = DerivedLocalEvidence(**values)
    with pytest.raises(CoordinatorEvidenceError, match="exact LocalStepCoordinatorEvidence"):
        snapshot_local_step_coordinator_evidence(derived, context)
    with pytest.raises(CoordinatorEvidenceError, match="completed WELCOME"):
        snapshot_local_step_coordinator_evidence(
            LocalStepCoordinatorEvidence(**values),
            context,
        )


def test_exact_public_codec_types_reject_subclasses() -> None:
    class DerivedContext(ChannelEvidenceContext):
        pass

    class DerivedSnapshot(ChannelEvidenceSnapshot):
        pass

    class DerivedStepChannelByteEvidence(StepChannelByteEvidence):
        pass

    context = _context()
    snapshot = _snapshot(context)
    with pytest.raises(CoordinatorEvidenceError, match="exact ChannelEvidenceContext"):
        DerivedContext(
            ready=context.ready,
            roster=context.roster,
        )
    with pytest.raises(CoordinatorEvidenceError, match="exact ChannelEvidenceSnapshot"):
        DerivedSnapshot(**{field.name: getattr(snapshot, field.name) for field in fields(snapshot)})
    with pytest.raises(CoordinatorEvidenceError, match="exact StepChannelByteEvidence"):
        DerivedStepChannelByteEvidence(
            rank=0,
            sent_frame_bytes=1,
            received_frame_bytes=2,
        )


def test_channel_evidence_digest_rejects_empty_alias_and_oversize_values() -> None:
    with pytest.raises(CoordinatorEvidenceError, match="exact non-empty bytes"):
        channel_evidence_sha256(b"")
    with pytest.raises(CoordinatorEvidenceError, match="exact non-empty bytes"):
        channel_evidence_sha256(cast(Any, bytearray(b"x")))
    with pytest.raises(CoordinatorEvidenceLimitError, match="byte budget"):
        channel_evidence_sha256(b"x" * (MAX_CHANNEL_EVIDENCE_BYTES + 1))
    assert len(channel_evidence_sha256(b"x" * MAX_CHANNEL_EVIDENCE_BYTES)) == 64


def test_module_is_torch_and_local_cluster_free_in_fresh_isolated_interpreter() -> None:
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
            "import shardlift.coordinator_evidence;"
            "assert 'shardlift.local_cluster' not in sys.modules;"
            "assert 'shardlift.distributed_step' not in sys.modules;"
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
