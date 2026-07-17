from __future__ import annotations

import copy
import hashlib
import json
import os
import stat
import sys
from dataclasses import replace
from pathlib import Path
from types import ModuleType
from typing import Any, cast

import pytest

import shardlift.audit as audit_module
from shardlift.audit import (
    AUDIT_CONTRACT,
    AUDIT_CONTRACT_SHA256,
    AUDIT_MAX_BYTES,
    AUDIT_SCHEMA,
    REQUIRED_NONCLAIMS,
    AuditCheckpointEvidence,
    AuditCheckpointIdentity,
    AuditContractEvidence,
    AuditDatasetFile,
    AuditEnvironment,
    AuditEvaluation,
    AuditFaultEvidence,
    AuditFilesystemError,
    AuditInputs,
    AuditInvocation,
    AuditLedgerEvidence,
    AuditProcessEvidence,
    AuditPublicationUncertainError,
    AuditPublisherExit,
    AuditRecoveryExit,
    AuditResources,
    AuditResult,
    AuditSchemaError,
    AuditStateIdentity,
    AuditStates,
    AuditTimings,
    AuditWorkerExit,
    AuditWorkerGroup,
    KillerDemoAudit,
    KillerDemoAuditBody,
    audit_evaluation_from_evidence,
    decode_audit,
    encode_audit,
    encode_audit_body,
    fault_transcript_sha256,
    killer_demo_fault_transcript,
    killer_demo_session_id,
    publish_audit,
    verify_audit,
    verify_audit_bytes,
    verify_audit_evaluation_binding,
)
from shardlift.canonical import JSONValue, decode_canonical_json, encode_canonical_json
from shardlift.checkpoint_faults import CheckpointBarrier, CheckpointFaultEvent
from shardlift.checkpoint_fs import CheckpointOperationError
from shardlift.checkpoint_write_io import fsync_descriptor
from shardlift.fashion_mnist import FASHION_MNIST_COMMIT, FASHION_MNIST_RESOURCES
from shardlift.model_spec import ModelSpec
from shardlift.state_roots import (
    StateRootRegistry,
    logical_run_state_root,
    training_state_root_from_roots,
)

_FROZEN_STATE_ROOTS = StateRootRegistry(model_spec=ModelSpec())


def _hex(character: str) -> str:
    return character * 64


def _checkpoint(
    *,
    generation: int,
    commit: str,
    manifest: str,
    logical_sha256: str,
    world_size: int,
    global_step: int,
) -> AuditCheckpointIdentity:
    return AuditCheckpointIdentity(
        generation=generation,
        commit_sha256=_hex(commit),
        manifest_sha256=_hex(manifest),
        logical_state_sha256=logical_sha256,
        world_size=world_size,
        global_step=global_step,
    )


def _state(
    *,
    world_size: int,
    logical_sha256: str,
    final: bool = False,
) -> AuditStateIdentity:
    model_root = _hex("f" if final else "c")
    optimizer_root = _hex("0" if final else "d")
    return AuditStateIdentity(
        world_size=world_size,
        model_state_sha256=model_root,
        optimizer_state_sha256=optimizer_root,
        training_state_sha256=training_state_root_from_roots(
            model_root,
            optimizer_root,
            _FROZEN_STATE_ROOTS,
        ),
        logical_state_sha256=logical_sha256,
    )


def _audit(*, candidate_installed: bool = False) -> KillerDemoAudit:
    invocation_id = "1" * 32
    inputs = AuditInputs(
        run_id=_hex("c"),
        dataset_sha256=_hex("d"),
        configuration_sha256=_hex("e"),
        workload_sha256=_hex("f"),
        model_schema_sha256=_FROZEN_STATE_ROOTS.model_schema_sha256,
    )
    next_cursor_sha256 = _hex("6")
    genesis = _checkpoint(
        generation=0,
        commit="1",
        manifest="2",
        logical_sha256=_hex("3"),
        world_size=4,
        global_step=1,
    )
    final_model_root = _hex("f")
    final_optimizer_root = _hex("0")
    final_global_step = 3 if candidate_installed else 2
    final_logical = logical_run_state_root(
        run_id=inputs.run_id,
        config_sha256=inputs.configuration_sha256,
        dataset_sha256=inputs.dataset_sha256,
        model_schema_sha256=inputs.model_schema_sha256,
        global_step=final_global_step,
        next_cursor_sha256=next_cursor_sha256,
        model_root=final_model_root,
        optimizer_root=final_optimizer_root,
    )
    candidate_logical = _hex("6") if candidate_installed else final_logical
    candidate = _checkpoint(
        generation=1,
        commit="4",
        manifest="5",
        logical_sha256=candidate_logical,
        world_size=4,
        global_step=2,
    )
    selected = candidate if candidate_installed else genesis
    selected_logical = candidate_logical if candidate_installed else genesis.logical_state_sha256
    reshard_generation = selected.generation + 1
    reshard = _checkpoint(
        generation=reshard_generation,
        commit="7",
        manifest="8",
        logical_sha256=selected_logical,
        world_size=3,
        global_step=selected.global_step,
    )
    final = _checkpoint(
        generation=reshard_generation + 1,
        commit="9",
        manifest="a",
        logical_sha256=final_logical,
        world_size=3,
        global_step=final_global_step,
    )
    reference = (
        _checkpoint(
            generation=2,
            commit="b",
            manifest="c",
            logical_sha256=final_logical,
            world_size=4,
            global_step=3,
        )
        if candidate_installed
        else candidate
    )
    fault_transcript = killer_demo_fault_transcript(
        CheckpointBarrier.COMMIT_AFTER_RENAME
        if candidate_installed
        else CheckpointBarrier.COMMIT_AFTER_FILE_FSYNC
    )
    empty_sha256 = hashlib.sha256(b"").hexdigest()
    groups = (
        (AuditWorkerGroup.W4_COLD, 4),
        (AuditWorkerGroup.W4_STEP2, 4),
        (AuditWorkerGroup.W4_STEP3, 4),
        (AuditWorkerGroup.W4_RECOVERED, 4),
        (AuditWorkerGroup.W3_CONTINUATION, 3),
    )
    worker_pid = 1002
    workers: list[AuditWorkerExit] = []
    for membership_epoch, (group, world_size) in enumerate(groups):
        session_id = killer_demo_session_id(invocation_id, group)
        for rank in range(world_size):
            workers.append(
                AuditWorkerExit(
                    group=group,
                    rank=rank,
                    session_id=session_id,
                    membership_epoch=membership_epoch,
                    run_id=inputs.run_id,
                    pid=worker_pid,
                    peer_pid=worker_pid,
                    peer_uid=1000,
                    peer_gid=1000,
                    sent_frame_bytes=1_000 + rank,
                    received_frame_bytes=2_000 + rank,
                    stderr_sha256=empty_sha256,
                    stderr_bytes_seen=0,
                )
            )
            worker_pid += 1
    return KillerDemoAudit(
        body=KillerDemoAuditBody(
            contract=AuditContractEvidence(contract_sha256=AUDIT_CONTRACT_SHA256),
            invocation=AuditInvocation(
                invocation_id=invocation_id,
                argv_sha256=_hex("b"),
                started_at_utc="2026-07-17T12:00:00Z",
                finished_at_utc="2026-07-17T12:01:00Z",
                model_seed=17,
            ),
            inputs=inputs,
            fault=AuditFaultEvidence(
                transcript=fault_transcript,
                transcript_sha256=fault_transcript_sha256(fault_transcript),
                acknowledged_events=len(fault_transcript) - 1,
                target_index=len(fault_transcript) - 1,
            ),
            processes=AuditProcessEvidence(
                publisher=AuditPublisherExit(
                    pid=1001,
                    stderr_sha256=empty_sha256,
                    stderr_bytes_seen=0,
                ),
                recovery=AuditRecoveryExit(
                    pid=1002,
                    evidence_sha256=_hex("e"),
                    evidence_bytes_seen=4_096,
                ),
                workers=tuple(workers),
            ),
            checkpoints=AuditCheckpointEvidence(
                genesis=genesis,
                candidate=candidate,
                reference=reference,
                candidate_installed=candidate_installed,
                selected=selected,
                recovery_source="stale" if candidate_installed else "current",
                latest_before_crash_commit_sha256=genesis.commit_sha256,
                latest_at_recovery_commit_sha256=genesis.commit_sha256,
                replayed_steps=0 if candidate_installed else 1,
                reshard=reshard,
                final=final,
            ),
            ledger=AuditLedgerEvidence(
                baseline_trace_sha256=_hex("3"),
                recovered_trace_sha256=_hex("3"),
                continued_trace_sha256=_hex("3"),
                next_cursor_sha256=next_cursor_sha256,
                committed_batches=final.global_step,
                replayed_batches=0 if candidate_installed else 1,
            ),
            states=AuditStates(
                selected_w4=_state(
                    world_size=4,
                    logical_sha256=selected_logical,
                ),
                resharded_w3=_state(
                    world_size=3,
                    logical_sha256=selected_logical,
                ),
                recovered_w4=_state(
                    world_size=4,
                    logical_sha256=final_logical,
                    final=True,
                ),
                final_w3=_state(
                    world_size=3,
                    logical_sha256=final_logical,
                    final=True,
                ),
            ),
            evaluation=AuditEvaluation(
                probe_sha256=_hex("7"),
                reference_evidence_sha256=_hex("5"),
                recovered_evidence_sha256=_hex("6"),
                reference_logits_sha256=_hex("8"),
                recovered_logits_sha256=_hex("8"),
                sample_count=10_000,
                loss=0.5,
                accuracy=0.75,
                macro_f1=0.7,
            ),
            resources=AuditResources(
                dataset_files=tuple(
                    AuditDatasetFile(
                        filename=resource.filename,
                        sha256=resource.sha256,
                        compressed_bytes=100 + index,
                    )
                    for index, resource in enumerate(FASHION_MNIST_RESOURCES)
                ),
                checkpoint_object_count=84,
                checkpoint_bytes=123_456,
                application_ipc_bytes=sum(
                    worker.sent_frame_bytes + worker.received_frame_bytes for worker in workers
                ),
                timings=AuditTimings(
                    baseline_seconds=1.0,
                    fault_seconds=2.0,
                    recovery_seconds=3.0,
                    reshard_seconds=4.0,
                    continuation_seconds=5.0,
                ),
            ),
            environment=AuditEnvironment(
                git_revision="a" * 40,
                git_dirty=False,
                python_version="3.14.0",
                torch_version="2.13.0+cpu",
                platform="Linux-x86_64",
                kernel="6.8.0",
                cpu_count=8,
                intra_op_threads=1,
                inter_op_threads=1,
            ),
            result=AuditResult(),
        )
    )


def _wire_document(audit: KillerDemoAudit | None = None) -> dict[str, Any]:
    decoded = decode_canonical_json(encode_audit(_audit() if audit is None else audit))
    assert type(decoded) is dict
    return cast(dict[str, Any], copy.deepcopy(decoded))


def _rebind_and_encode(document: dict[str, Any]) -> bytes:
    body = cast(JSONValue, document["body"])
    body_bytes = encode_canonical_json(body)
    document["body_sha256"] = hashlib.sha256(body_bytes).hexdigest()
    return encode_canonical_json(cast(JSONValue, document))


def _private_directory(tmp_path: Path) -> Path:
    directory = tmp_path / "private"
    directory.mkdir(mode=0o700)
    directory.chmod(0o700)
    return directory


@pytest.mark.parametrize("candidate_installed", [False, True])
def test_canonical_round_trip_and_both_crash_visibility_outcomes(
    candidate_installed: bool,
) -> None:
    audit = _audit(candidate_installed=candidate_installed)
    encoded = encode_audit(audit)
    decoded = decode_audit(encoded)

    assert decoded == audit
    assert verify_audit_bytes(encoded) == audit
    assert encode_audit(decoded) == encoded
    assert len(encoded) < AUDIT_MAX_BYTES
    document = cast(dict[str, Any], decode_canonical_json(encoded))
    assert set(document) == {"schema", "body_sha256", "body"}
    assert document["schema"] == AUDIT_SCHEMA
    assert set(document["body"]) == {
        "contract",
        "invocation",
        "inputs",
        "fault",
        "processes",
        "checkpoints",
        "ledger",
        "states",
        "evaluation",
        "resources",
        "environment",
        "result",
    }
    assert document["body"]["contract"]["id"] == AUDIT_CONTRACT
    assert document["body"]["contract"]["nonclaims"] == [item.value for item in REQUIRED_NONCLAIMS]
    assert document["body"]["fault"]["target_ack"] is False
    assert document["body"]["processes"]["publisher"] == {
        "pid": 1001,
        "reaped": True,
        "returncode": -9,
        "signal": 9,
        "stderr_bytes_seen": 0,
        "stderr_complete": True,
        "stderr_sha256": hashlib.sha256(b"").hexdigest(),
        "stderr_truncated": False,
        "target_control_closed": True,
    }
    assert document["body"]["processes"]["recovery"] == {
        "pid": 1002,
        "returncode": 0,
        "reaped": True,
        "evidence_sha256": _hex("e"),
        "evidence_bytes_seen": 4_096,
        "evidence_truncated": False,
        "evidence_complete": True,
        "stderr_sha256": hashlib.sha256(b"").hexdigest(),
        "stderr_bytes_seen": 0,
        "stderr_truncated": False,
        "stderr_complete": True,
        "output_closed": True,
    }
    assert set(document["body"]["processes"]) == {"publisher", "recovery", "workers"}
    assert [worker["group"] for worker in document["body"]["processes"]["workers"]] == [
        *("w4-cold" for _ in range(4)),
        *("w4-step2" for _ in range(4)),
        *("w4-step3" for _ in range(4)),
        *("w4-recovered" for _ in range(4)),
        *("w3-continuation" for _ in range(3)),
    ]
    assert [worker["rank"] for worker in document["body"]["processes"]["workers"]] == [
        *range(4),
        *range(4),
        *range(4),
        *range(4),
        *range(3),
    ]
    expected_sessions = (
        "f0b76f3bbeac86e7ebba6e4aeaedcf31",
        "85d5942c9c736a58e620cf78e6d0d77f",
        "c9ae4e0fc2e9b741a9583b75ce8ded22",
        "bad69491328993a6f53fef64b4c66cd4",
        "0e6e44c2ce879e887e7cc77eb4b98490",
    )
    workers = document["body"]["processes"]["workers"]
    assert [worker["session_id"] for worker in workers] == [
        *(expected_sessions[0] for _ in range(4)),
        *(expected_sessions[1] for _ in range(4)),
        *(expected_sessions[2] for _ in range(4)),
        *(expected_sessions[3] for _ in range(4)),
        *(expected_sessions[4] for _ in range(3)),
    ]
    assert [worker["membership_epoch"] for worker in workers] == [
        *(0 for _ in range(4)),
        *(1 for _ in range(4)),
        *(2 for _ in range(4)),
        *(3 for _ in range(4)),
        *(4 for _ in range(3)),
    ]
    assert set(workers[0]) == {
        "group",
        "rank",
        "session_id",
        "membership_epoch",
        "run_id",
        "pid",
        "peer_pid",
        "peer_uid",
        "peer_gid",
        "returncode",
        "reaped",
        "sent_frame_bytes",
        "received_frame_bytes",
        "stderr_sha256",
        "stderr_bytes_seen",
        "stderr_truncated",
        "stderr_complete",
        "channel_closed",
    }
    assert {worker["run_id"] for worker in workers} == {audit.body.inputs.run_id}
    assert set(document["body"]["states"]) == {
        "selected_w4",
        "resharded_w3",
        "recovered_w4",
        "final_w3",
    }
    assert document["body"]["states"]["recovered_w4"]["world_size"] == 4
    for root_name in (
        "model_state_sha256",
        "optimizer_state_sha256",
        "training_state_sha256",
        "logical_state_sha256",
    ):
        assert (
            document["body"]["states"]["recovered_w4"][root_name]
            == document["body"]["states"]["final_w3"][root_name]
        )
    assert set(document["body"]["checkpoints"]) == {
        "genesis",
        "candidate",
        "reference",
        "candidate_installed",
        "selected",
        "recovery_source",
        "latest_before_crash_commit_sha256",
        "latest_at_recovery_commit_sha256",
        "replayed_steps",
        "reshard",
        "final",
    }
    if candidate_installed:
        assert audit.body.checkpoints.reference.generation == 2
        assert audit.body.checkpoints.reference.global_step == 3
        assert audit.body.checkpoints.reference != audit.body.checkpoints.candidate
    else:
        assert audit.body.checkpoints.reference == audit.body.checkpoints.candidate
    assert document["body"]["result"] == {"status": "passed"}
    assert document["body"]["resources"]["dataset_commit"] == FASHION_MNIST_COMMIT
    body_bytes = encode_audit_body(audit.body)
    assert document["body_sha256"] == hashlib.sha256(body_bytes).hexdigest()


def test_killer_demo_session_id_has_frozen_domain_separated_vectors() -> None:
    expected = {
        AuditWorkerGroup.W4_COLD: "f0b76f3bbeac86e7ebba6e4aeaedcf31",
        AuditWorkerGroup.W4_STEP2: "85d5942c9c736a58e620cf78e6d0d77f",
        AuditWorkerGroup.W4_STEP3: "c9ae4e0fc2e9b741a9583b75ce8ded22",
        AuditWorkerGroup.W4_RECOVERED: "bad69491328993a6f53fef64b4c66cd4",
        AuditWorkerGroup.W3_CONTINUATION: "0e6e44c2ce879e887e7cc77eb4b98490",
    }
    actual = {group: killer_demo_session_id("1" * 32, group) for group in AuditWorkerGroup}
    assert actual == expected
    assert len(set(actual.values())) == len(AuditWorkerGroup)
    assert all(len(value) == 32 and value == value.lower() for value in actual.values())

    for invalid_invocation in (cast(Any, 1), "A" * 32, "1" * 31, "1" * 33):
        with pytest.raises(AuditSchemaError, match="invocation ID"):
            killer_demo_session_id(invalid_invocation, AuditWorkerGroup.W4_COLD)
    with pytest.raises(AuditSchemaError, match="exact AuditWorkerGroup"):
        killer_demo_session_id("1" * 32, cast(Any, "w4-cold"))


def test_envelope_digest_is_derived_and_corruption_is_rejected() -> None:
    encoded = encode_audit(_audit())
    document = _wire_document()
    document["body"]["environment"]["cpu_count"] = 9
    corrupted = encode_canonical_json(cast(JSONValue, document))
    with pytest.raises(AuditSchemaError, match="body SHA-256"):
        decode_audit(corrupted)

    bad_digest = _wire_document()
    bad_digest["body_sha256"] = _hex("0")
    with pytest.raises(AuditSchemaError, match="body SHA-256"):
        decode_audit(encode_canonical_json(cast(JSONValue, bad_digest)))

    assert encoded == encode_audit(_audit())


def test_frozen_contract_digest_matches_the_tracked_rfc_bytes() -> None:
    rfc = Path("docs/rfcs/0001-v0.1-contract.md").read_bytes()
    assert hashlib.sha256(rfc).hexdigest() == AUDIT_CONTRACT_SHA256


@pytest.mark.parametrize(
    ("mutator", "match"),
    [
        (lambda value: value.update(extra=None), "schema is closed"),
        (lambda value: value["body"].update(extra=None), "schema is closed"),
        (lambda value: value["body"]["inputs"].pop("run_id"), "schema is closed"),
        (
            lambda value: value["body"]["evaluation"].update(extra=None),
            "schema is closed",
        ),
        (
            lambda value: value["body"]["resources"]["timings"].update(extra=None),
            "schema is closed",
        ),
        (lambda value: value["body"]["result"].update(status="failed"), "passed"),
        (lambda value: value["body"]["fault"].update(target_ack=True), "target_ack"),
        (
            lambda value: value["body"]["processes"]["publisher"].update(signal=15),
            "signal",
        ),
        (
            lambda value: value["body"]["processes"]["recovery"].update(extra=None),
            "schema is closed",
        ),
        (
            lambda value: value["body"]["processes"]["recovery"].pop("output_closed"),
            "schema is closed",
        ),
        (
            lambda value: value["body"]["processes"]["workers"][0].update(rank=True),
            "plain integer",
        ),
        (
            lambda value: value["body"]["processes"]["workers"][0].pop("session_id"),
            "schema is closed",
        ),
        (
            lambda value: value["body"]["processes"]["workers"][0].pop("membership_epoch"),
            "schema is closed",
        ),
        (
            lambda value: value["body"]["processes"]["workers"][0].pop("run_id"),
            "schema is closed",
        ),
        (
            lambda value: value["body"]["processes"]["workers"][0].update(session_id="A" * 32),
            "session_id",
        ),
        (
            lambda value: value["body"]["processes"]["workers"][0].update(membership_epoch=True),
            "plain integer",
        ),
        (
            lambda value: value["body"]["processes"]["workers"][0].update(run_id="A" * 64),
            "run_id",
        ),
        (
            lambda value: value["body"]["evaluation"].update(loss_binary64="0x1.0p-1"),
            "canonical binary64",
        ),
        (
            lambda value: value["body"]["evaluation"].update(loss_binary64="-0x0.0p+0"),
            "finite and at least",
        ),
        (
            lambda value: value["body"]["resources"]["timings"].update(
                baseline_seconds_binary64="-0x0.0p+0"
            ),
            "finite and at least",
        ),
        (
            lambda value: value["body"]["resources"]["dataset_files"][0].update(sha256=_hex("0")),
            "pinned ordered set",
        ),
        (
            lambda value: value["body"]["checkpoints"].update(replayed_steps=0),
            "recovery source/replay",
        ),
        (
            lambda value: value["body"]["checkpoints"].pop("reference"),
            "schema is closed",
        ),
        (
            lambda value: value["body"]["states"]["resharded_w3"].update(
                model_state_sha256=_hex("2")
            ),
            "preserve all semantic roots",
        ),
        (
            lambda value: value["body"]["states"].pop("recovered_w4"),
            "schema is closed",
        ),
    ],
)
def test_every_mapping_is_closed_and_semantic_types_fail_closed(
    mutator: Any,
    match: str,
) -> None:
    document = _wire_document()
    mutator(document)
    with pytest.raises(AuditSchemaError, match=match):
        decode_audit(_rebind_and_encode(document))


@pytest.mark.parametrize(
    "encoded",
    [
        b" {}",
        b'{"body":null, "body_sha256":"'
        + b"0" * 64
        + b'","schema":"'
        + AUDIT_SCHEMA.encode()
        + b'"}',
        b'{"schema":"x","schema":"y"}',
        b"\xff",
        b"[]",
        b"",
    ],
)
def test_noncanonical_invalid_duplicate_and_non_object_input_is_rejected(encoded: bytes) -> None:
    with pytest.raises(AuditSchemaError):
        decode_audit(encoded)


def test_byte_depth_and_item_budgets_are_enforced_before_domain_construction() -> None:
    with pytest.raises(AuditSchemaError, match="byte budget"):
        decode_audit(b"x" * (AUDIT_MAX_BYTES + 1))

    document = _wire_document()
    document["body"]["contract"]["nonclaims"] = [""] * 10_001
    oversized_shape = _rebind_and_encode(document)
    assert len(oversized_shape) < AUDIT_MAX_BYTES
    with pytest.raises(AuditSchemaError, match="bounded canonical JSON"):
        decode_audit(oversized_shape)

    deep = json.dumps(
        {"schema": AUDIT_SCHEMA, "body_sha256": _hex("0"), "body": [[[[[0]]]]]},
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    with pytest.raises(AuditSchemaError, match="bounded canonical JSON"):
        decode_audit(deep)


def test_exact_dto_types_frozen_values_and_cross_section_bindings_are_enforced() -> None:
    class DerivedAudit(KillerDemoAudit):
        pass

    with pytest.raises(AuditSchemaError, match="exact KillerDemoAudit"):
        DerivedAudit(body=_audit().body)

    audit = _audit()
    with pytest.raises((AttributeError, TypeError)):
        audit.body = audit.body  # type: ignore[misc]

    object.__setattr__(audit.body.ledger, "replayed_batches", 0)
    with pytest.raises(AuditSchemaError, match="replay count"):
        encode_audit(audit)


@pytest.mark.parametrize(
    "value",
    [
        True,
        1,
        float("nan"),
        float("inf"),
        -0.1,
        -0.0,
    ],
)
def test_evaluation_rejects_non_binary64_and_nonfinite_or_negative_values(value: object) -> None:
    kwargs: dict[str, Any] = {
        "probe_sha256": _hex("1"),
        "reference_evidence_sha256": _hex("3"),
        "recovered_evidence_sha256": _hex("4"),
        "reference_logits_sha256": _hex("2"),
        "recovered_logits_sha256": _hex("2"),
        "sample_count": 10_000,
        "loss": value,
        "accuracy": 0.5,
        "macro_f1": 0.5,
    }
    with pytest.raises(AuditSchemaError):
        AuditEvaluation(**kwargs)


def test_evaluation_adapter_and_adjacent_deep_verifier_are_torch_free_and_bound(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeEvaluationError(ValueError):
        pass

    class FakeEvaluationEvidence:
        canonical: bytes

        def __init__(self, **values: object) -> None:
            for name, value in values.items():
                setattr(self, name, value)

    base = _audit()
    final = base.body.checkpoints.final
    reference_checkpoint = base.body.checkpoints.reference
    final_state = base.body.states.final_w3
    common_values: dict[str, object] = {
        "run_id": base.body.inputs.run_id,
        "global_step": final.global_step,
        "config_sha256": base.body.inputs.configuration_sha256,
        "dataset_sha256": base.body.inputs.dataset_sha256,
        "model_schema_sha256": base.body.inputs.model_schema_sha256,
        "model_state_sha256": final_state.model_state_sha256,
        "optimizer_state_sha256": final_state.optimizer_state_sha256,
        "training_state_sha256": final_state.training_state_sha256,
        "logical_state_sha256": final_state.logical_state_sha256,
        "evaluation_pixels_sha256": _hex("1"),
        "evaluation_labels_sha256": _hex("2"),
        "sample_count": 10_000,
        "correct_count": 7_500,
        "loss_hex": (0.5).hex(),
        "accuracy_hex": (0.75).hex(),
        "per_class_f1_hex": ((0.7).hex(),) * 10,
        "macro_f1_hex": (0.7).hex(),
        "confusion_matrix": ((0,) * 10,) * 10,
        "probe_sample_ids": tuple(range(128)),
        "probe_targets": (0,) * 128,
        "probe_predictions": (0,) * 128,
        "probe_logits_sha256": _hex("3"),
        "probe_logits_hex": (((0.0).hex(),) * 10,) * 128,
    }
    reference_values = {
        **common_values,
        "source_generation": reference_checkpoint.generation,
        "source_commit_sha256": reference_checkpoint.commit_sha256,
        "source_manifest_sha256": reference_checkpoint.manifest_sha256,
    }
    recovered_values = {
        **common_values,
        "source_generation": final.generation,
        "source_commit_sha256": final.commit_sha256,
        "source_manifest_sha256": final.manifest_sha256,
    }
    reference = FakeEvaluationEvidence(
        **reference_values,
        valid=True,
        produced_by_evaluator=True,
        canonical=b"canonical-reference-evidence",
    )
    recovered = FakeEvaluationEvidence(
        **recovered_values,
        valid=True,
        produced_by_evaluator=True,
        canonical=b"canonical-recovered-evidence",
    )
    decoded_reference = FakeEvaluationEvidence(
        **reference_values,
        valid=True,
        produced_by_evaluator=False,
        canonical=b"canonical-reference-evidence",
    )
    decoded_recovered = FakeEvaluationEvidence(
        **recovered_values,
        valid=True,
        produced_by_evaluator=False,
        canonical=b"canonical-recovered-evidence",
    )
    invalid = FakeEvaluationEvidence(
        **reference_values,
        produced_by_evaluator=True,
        canonical=b"invalid",
        valid=False,
    )

    def fake_encode(value: FakeEvaluationEvidence) -> bytes:
        if getattr(value, "valid", False) is not True:
            raise FakeEvaluationError("invalid evidence")
        return value.canonical

    def fake_decode(value: bytes) -> FakeEvaluationEvidence:
        if value == b"reference":
            return decoded_reference
        if value == b"recovered":
            return decoded_recovered
        raise FakeEvaluationError("invalid evidence bytes")

    fake_module = ModuleType("shardlift.evaluation")
    fake_module.__dict__.update(
        {
            "EvaluationError": FakeEvaluationError,
            "EvaluationEvidence": FakeEvaluationEvidence,
            "encode_evaluation_evidence": fake_encode,
            "decode_evaluation_evidence": fake_decode,
        }
    )
    monkeypatch.setitem(sys.modules, "shardlift.evaluation", fake_module)

    with pytest.raises(AuditSchemaError, match="factory-created evidence"):
        audit_evaluation_from_evidence(object(), object())
    with pytest.raises(AuditSchemaError, match="deep verifier"):
        audit_evaluation_from_evidence(invalid, invalid)
    with pytest.raises(AuditSchemaError, match="evaluator-produced"):
        audit_evaluation_from_evidence(decoded_reference, decoded_recovered)

    summary = audit_evaluation_from_evidence(reference, recovered)
    assert (
        summary.reference_evidence_sha256
        == hashlib.sha256(b"canonical-reference-evidence").hexdigest()
    )
    assert (
        summary.recovered_evidence_sha256
        == hashlib.sha256(b"canonical-recovered-evidence").hexdigest()
    )
    audit = KillerDemoAudit(body=replace(base.body, evaluation=summary))
    assert verify_audit_evaluation_binding(audit, b"reference", b"recovered") == summary
    with pytest.raises(AuditSchemaError, match="exact evaluation evidence bytes"):
        verify_audit_evaluation_binding(audit, bytearray(b"reference"), b"recovered")
    with pytest.raises(AuditSchemaError, match="failed evaluation evidence"):
        verify_audit_evaluation_binding(audit, b"wrong", b"recovered")

    mismatched = KillerDemoAudit(
        body=replace(
            audit.body,
            evaluation=replace(summary, reference_evidence_sha256=_hex("f")),
        )
    )
    with pytest.raises(AuditSchemaError, match="does not match the audit summary"):
        verify_audit_evaluation_binding(mismatched, reference, recovered)

    reference_mutations: tuple[tuple[str, object], ...] = (
        ("run_id", _hex("1")),
        ("config_sha256", _hex("2")),
        ("dataset_sha256", _hex("3")),
        ("model_schema_sha256", _hex("4")),
        ("source_generation", reference_checkpoint.generation + 7),
        ("source_commit_sha256", _hex("7")),
        ("source_manifest_sha256", _hex("8")),
        ("global_step", final.global_step + 7),
        ("model_state_sha256", _hex("9")),
        ("optimizer_state_sha256", _hex("a")),
        ("training_state_sha256", _hex("b")),
        ("logical_state_sha256", _hex("d")),
    )
    source_only_fields = {
        "source_generation",
        "source_commit_sha256",
        "source_manifest_sha256",
    }
    for field, value in reference_mutations:
        changed_reference = FakeEvaluationEvidence(
            **{**reference_values, field: value},
            valid=True,
            produced_by_evaluator=True,
            canonical=b"canonical-reference-evidence",
        )
        changed_recovered = (
            recovered
            if field in source_only_fields
            else FakeEvaluationEvidence(
                **{**recovered_values, field: value},
                valid=True,
                produced_by_evaluator=True,
                canonical=b"canonical-recovered-evidence",
            )
        )
        changed_summary = audit_evaluation_from_evidence(
            changed_reference,
            changed_recovered,
        )
        changed_audit = KillerDemoAudit(body=replace(base.body, evaluation=changed_summary))
        with pytest.raises(AuditSchemaError, match="W4 reference checkpoint"):
            verify_audit_evaluation_binding(
                changed_audit,
                changed_reference,
                changed_recovered,
            )

    unbound = FakeEvaluationEvidence(
        **{**recovered_values, "source_commit_sha256": _hex("f")},
        valid=True,
        produced_by_evaluator=True,
        canonical=b"canonical-unbound-evidence",
    )
    unbound_summary = audit_evaluation_from_evidence(reference, unbound)
    unbound_audit = KillerDemoAudit(body=replace(base.body, evaluation=unbound_summary))
    with pytest.raises(AuditSchemaError, match="not bound to the final checkpoint"):
        verify_audit_evaluation_binding(unbound_audit, reference, unbound)


def test_atomic_private_publication_and_file_verification(tmp_path: Path) -> None:
    directory = _private_directory(tmp_path)
    path = directory / "killer-demo.audit.json"
    audit = _audit(candidate_installed=True)

    publish_audit(path, audit)

    metadata = path.stat()
    assert stat.S_ISREG(metadata.st_mode)
    assert stat.S_IMODE(metadata.st_mode) == 0o600
    assert metadata.st_uid == os.geteuid()
    assert metadata.st_nlink == 1
    assert verify_audit(path) == audit
    assert path.read_bytes() == encode_audit(audit)
    assert sorted(item.name for item in directory.iterdir()) == [path.name]

    replacement = _audit(candidate_installed=False)
    publish_audit(path, replacement)
    assert verify_audit(path) == replacement
    assert sorted(item.name for item in directory.iterdir()) == [path.name]


def test_publication_replaces_a_symlink_entry_without_touching_its_target(tmp_path: Path) -> None:
    directory = _private_directory(tmp_path)
    outside = tmp_path / "outside"
    outside.write_bytes(b"sentinel")
    path = directory / "audit.json"
    path.symlink_to(outside)

    publish_audit(path, _audit())

    assert outside.read_bytes() == b"sentinel"
    assert not path.is_symlink()
    assert verify_audit(path) == _audit()


@pytest.mark.parametrize("mode", [0o644, 0o400, 0o666])
def test_verifier_rejects_nonprivate_file_modes(tmp_path: Path, mode: int) -> None:
    directory = _private_directory(tmp_path)
    path = directory / "audit.json"
    path.write_bytes(encode_audit(_audit()))
    path.chmod(mode)
    with pytest.raises(AuditFilesystemError, match="mode-0600"):
        verify_audit(path)


def test_verifier_rejects_symlink_hardlink_fifo_and_oversized_file(tmp_path: Path) -> None:
    directory = _private_directory(tmp_path)
    encoded = encode_audit(_audit())

    regular = directory / "regular.json"
    regular.write_bytes(encoded)
    regular.chmod(0o600)

    symlink = directory / "symlink.json"
    symlink.symlink_to(regular)
    with pytest.raises(AuditFilesystemError, match="unsafe"):
        verify_audit(symlink)

    hardlink = directory / "hardlink.json"
    os.link(regular, hardlink)
    with pytest.raises(AuditFilesystemError, match="mode-0600"):
        verify_audit(regular)
    hardlink.unlink()

    fifo = directory / "fifo.json"
    os.mkfifo(fifo, 0o600)
    with pytest.raises(AuditFilesystemError, match="mode-0600"):
        verify_audit(fifo)

    oversized = directory / "oversized.json"
    with oversized.open("wb") as stream:
        stream.truncate(AUDIT_MAX_BYTES + 1)
    oversized.chmod(0o600)
    with pytest.raises(AuditFilesystemError, match="byte budget"):
        verify_audit(oversized)


def test_verifier_detects_same_inode_same_size_in_place_mutation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    directory = _private_directory(tmp_path)
    path = directory / "audit.json"
    publish_audit(path, _audit())
    real_read = os.read
    mutated = False

    def mutate_after_read(file_descriptor: int, size: int) -> bytes:
        nonlocal mutated
        data = real_read(file_descriptor, size)
        if data and not mutated:
            mutated = True
            with path.open("r+b") as stream:
                stream.write(b"[")
                stream.flush()
                os.fsync(stream.fileno())
        return data

    monkeypatch.setattr(os, "read", mutate_after_read)
    with pytest.raises(AuditFilesystemError, match="changed during verification"):
        verify_audit(path)


def test_parent_must_be_an_existing_owned_mode_0700_nonsymlink_directory(
    tmp_path: Path,
) -> None:
    public = tmp_path / "public"
    public.mkdir(mode=0o755)
    public.chmod(0o755)
    with pytest.raises(AuditFilesystemError, match="private audit"):
        publish_audit(public / "audit.json", _audit())

    private = _private_directory(tmp_path)
    path = private / "audit.json"
    publish_audit(path, _audit())
    private.chmod(0o755)
    with pytest.raises(AuditFilesystemError, match="private directory"):
        verify_audit(path)

    target = tmp_path / "target"
    target.mkdir(mode=0o700)
    target.chmod(0o700)
    symlink = tmp_path / "directory-link"
    symlink.symlink_to(target, target_is_directory=True)
    with pytest.raises(AuditFilesystemError, match="private audit"):
        publish_audit(symlink / "audit.json", _audit())


def test_failed_atomic_replace_preserves_old_target_and_cleans_staging(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    directory = _private_directory(tmp_path)
    path = directory / "audit.json"
    old = b"old-private-audit"
    path.write_bytes(old)
    path.chmod(0o600)
    real_root = cast(Any, audit_module.__dict__["PinnedCheckpointRoot"])
    root_opens = 0

    def count_root(parent: object) -> object:
        nonlocal root_opens
        root_opens += 1
        return real_root(cast(Any, parent))

    def fail_replace(*args: object, **kwargs: object) -> None:
        del args, kwargs
        raise OSError("injected replace failure")

    monkeypatch.setattr(audit_module, "replace_relative", fail_replace)
    monkeypatch.setattr("shardlift.audit.PinnedCheckpointRoot", count_root)
    with pytest.raises(AuditFilesystemError, match="atomically publish"):
        publish_audit(path, _audit())

    assert path.read_bytes() == old
    assert sorted(item.name for item in directory.iterdir()) == [path.name]
    assert root_opens == 1


def test_publication_never_removes_a_preexisting_temporary_collision(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    directory = _private_directory(tmp_path)
    token = "a" * 32
    collision = directory / f".audit-{os.getpid()}-{token}.tmp"
    collision.write_bytes(b"preexisting")
    collision.chmod(0o600)
    monkeypatch.setattr("shardlift.audit.secrets.token_hex", lambda _size: token)

    with pytest.raises(AuditFilesystemError, match="atomically publish"):
        publish_audit(directory / "audit.json", _audit())

    assert collision.read_bytes() == b"preexisting"


def test_publication_refuses_replaced_staging_inode_and_preserves_collision(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    directory = _private_directory(tmp_path)
    target = directory / "audit.json"
    saved = directory / "original-staged-inode"
    real_close = cast(Any, audit_module.__dict__["close_descriptor"])
    injected = False

    def close_then_swap(
        descriptor: int,
        *,
        operation: str,
        suppress_errors: bool = False,
    ) -> None:
        nonlocal injected
        real_close(
            descriptor,
            operation=operation,
            suppress_errors=suppress_errors,
        )
        if operation == "writing staged audit" and not injected:
            injected = True
            staged = next(directory.glob(".audit-*.tmp"))
            staged.rename(saved)
            staged.write_bytes(b"replacement-collision")
            staged.chmod(0o600)

    monkeypatch.setattr(audit_module, "close_descriptor", close_then_swap)
    with pytest.raises(AuditFilesystemError, match="pathname changed"):
        publish_audit(target, _audit())

    collision = next(directory.glob(".audit-*.tmp"))
    assert collision.read_bytes() == b"replacement-collision"
    assert saved.exists()
    assert not target.exists()


def test_directory_fsync_failure_reports_visible_but_uncertain_publication(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    directory = _private_directory(tmp_path)
    path = directory / "audit.json"
    audit = _audit()
    real_fsync = fsync_descriptor

    def fail_directory_fsync(file_fd: int, *, label: str) -> None:
        if label == "audit directory":
            raise CheckpointOperationError("injected directory fsync failure")
        real_fsync(file_fd, label=label)

    monkeypatch.setattr(audit_module, "fsync_descriptor", fail_directory_fsync)
    with pytest.raises(AuditPublicationUncertainError, match="durability is uncertain"):
        publish_audit(path, audit)

    assert path.read_bytes() == encode_audit(audit)
    assert sorted(item.name for item in directory.iterdir()) == [path.name]


def test_path_and_wire_apis_reject_nonexact_input_types(tmp_path: Path) -> None:
    with pytest.raises(AuditSchemaError, match="exact bytes"):
        decode_audit(cast(Any, bytearray(encode_audit(_audit()))))
    with pytest.raises(AuditSchemaError, match="exact KillerDemoAudit"):
        encode_audit(cast(Any, _audit().body))
    with pytest.raises(AuditFilesystemError, match="exact string"):
        verify_audit(cast(Any, os.fsencode(tmp_path / "audit.json")))
    with pytest.raises(AuditFilesystemError, match="safe ASCII"):
        publish_audit(tmp_path / "аудит.json", _audit())


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("invocation_id", 1),
        ("argv_sha256", "G" * 64),
        ("started_at_utc", ""),
        ("started_at_utc", "2026-07-17 12:00:00Z"),
        ("started_at_utc", "2026-02-30T12:00:00Z"),
        ("started_at_utc", "1969-07-17T12:00:00Z"),
        ("started_at_utc", "2026-07-17T12:00:\ud800Z"),
        ("finished_at_utc", "2026-07-17T11:00:00Z"),
        ("source_world_size", True),
        ("target_world_size", 4),
        ("model_seed", -1),
    ],
)
def test_invocation_rejects_every_identity_time_and_topology_violation(
    field: str,
    value: object,
) -> None:
    with pytest.raises(AuditSchemaError):
        replace(_audit().body.invocation, **cast(Any, {field: value}))


@pytest.mark.parametrize(
    "nonclaims",
    [
        cast(Any, list(REQUIRED_NONCLAIMS)),
        (),
        cast(Any, tuple(item.value for item in REQUIRED_NONCLAIMS)),
        tuple(reversed(REQUIRED_NONCLAIMS)),
    ],
)
def test_contract_nonclaims_require_exact_tuple_types_length_and_order(
    nonclaims: object,
) -> None:
    with pytest.raises(AuditSchemaError):
        AuditContractEvidence(
            contract_sha256=AUDIT_CONTRACT_SHA256,
            nonclaims=cast(Any, nonclaims),
        )

    with pytest.raises(AuditSchemaError, match="frozen RFC"):
        AuditContractEvidence(contract_sha256=_hex("1"))


def test_process_evidence_rejects_exit_and_membership_inconsistencies() -> None:
    publisher = _audit().body.processes.publisher
    recovery = _audit().body.processes.recovery
    worker = _audit().body.processes.workers[0]
    with pytest.raises(AuditSchemaError, match="returncode"):
        replace(publisher, returncode=0)
    with pytest.raises(AuditSchemaError, match="reaped"):
        replace(publisher, reaped=False)
    with pytest.raises(AuditSchemaError, match="returncode"):
        replace(worker, returncode=1)
    with pytest.raises(AuditSchemaError, match="reaped"):
        replace(worker, reaped=False)
    with pytest.raises(AuditSchemaError, match=r"worker\.rank"):
        replace(worker, group=AuditWorkerGroup.W3_CONTINUATION, rank=3)
    with pytest.raises(AuditSchemaError, match=r"worker\.rank"):
        replace(worker, group=AuditWorkerGroup.W4_RECOVERED, rank=4)
    with pytest.raises(AuditSchemaError, match=r"worker\.session_id"):
        replace(worker, session_id="A" * 32)
    with pytest.raises(AuditSchemaError, match=r"worker\.session_id"):
        replace(worker, session_id="0" * 31)
    with pytest.raises(AuditSchemaError, match=r"worker\.membership_epoch"):
        replace(worker, membership_epoch=1)
    with pytest.raises(AuditSchemaError, match="plain integer"):
        replace(worker, membership_epoch=cast(Any, True))
    with pytest.raises(AuditSchemaError, match=r"worker\.run_id"):
        replace(worker, run_id="A" * 64)
    with pytest.raises(AuditSchemaError, match=r"worker\.run_id"):
        replace(worker, run_id="0" * 63)
    with pytest.raises(AuditSchemaError, match="peer_pid"):
        replace(worker, peer_pid=worker.pid + 1)
    with pytest.raises(AuditSchemaError, match="stderr_truncated"):
        replace(worker, stderr_truncated=True)
    with pytest.raises(AuditSchemaError, match="stderr_complete"):
        replace(worker, stderr_complete=False)
    with pytest.raises(AuditSchemaError, match="channel_closed"):
        replace(worker, channel_closed=False)
    with pytest.raises(AuditSchemaError, match="stderr_truncated"):
        replace(publisher, stderr_truncated=True)
    with pytest.raises(AuditSchemaError, match="stderr_complete"):
        replace(publisher, stderr_complete=False)
    with pytest.raises(AuditSchemaError, match="target_control_closed"):
        replace(publisher, target_control_closed=False)
    with pytest.raises(AuditSchemaError, match="SHA-256 of empty"):
        replace(worker, stderr_sha256=_hex("1"))
    with pytest.raises(AuditSchemaError, match="SHA-256 of empty"):
        replace(publisher, stderr_sha256=_hex("1"))
    recovery_mutations: tuple[tuple[str, object, str], ...] = (
        ("pid", 0, "pid"),
        ("returncode", 1, "returncode"),
        ("reaped", False, "reaped"),
        ("evidence_sha256", "not-a-digest", "evidence_sha256"),
        ("evidence_bytes_seen", 0, "evidence_bytes_seen"),
        ("evidence_truncated", True, "evidence_truncated"),
        ("evidence_complete", False, "evidence_complete"),
        ("stderr_sha256", _hex("1"), "empty bytes"),
        ("stderr_bytes_seen", 1, "stderr_bytes_seen"),
        ("stderr_truncated", True, "stderr_truncated"),
        ("stderr_complete", False, "stderr_complete"),
        ("output_closed", False, "output_closed"),
    )
    for field, value, match in recovery_mutations:
        with pytest.raises(AuditSchemaError, match=match):
            replace(recovery, **cast(Any, {field: value}))

    complete = _audit().body.processes.workers
    inconsistent_group_session = replace(complete[1], session_id="e" * 32)
    with pytest.raises(AuditSchemaError, match="one shared session ID"):
        AuditProcessEvidence(
            publisher=publisher,
            recovery=recovery,
            workers=(complete[0], inconsistent_group_session, *complete[2:]),
        )

    reused_group_session = tuple(
        replace(worker, session_id=complete[0].session_id) if 4 <= index < 8 else worker
        for index, worker in enumerate(complete)
    )
    with pytest.raises(AuditSchemaError, match="distinct session ID"):
        AuditProcessEvidence(
            publisher=publisher,
            recovery=recovery,
            workers=reused_group_session,
        )

    inconsistent_run = replace(complete[-1], run_id="e" * 64)
    with pytest.raises(AuditSchemaError, match="one shared run ID"):
        AuditProcessEvidence(
            publisher=publisher,
            recovery=recovery,
            workers=(*complete[:-1], inconsistent_run),
        )

    with pytest.raises(AuditSchemaError, match="canonical group/rank order"):
        AuditProcessEvidence(
            publisher=publisher,
            recovery=recovery,
            workers=(*complete[:-1], complete[0]),
        )
    with pytest.raises(AuditSchemaError, match="canonical group/rank order"):
        AuditProcessEvidence(
            publisher=publisher,
            recovery=recovery,
            workers=(complete[1], complete[0], *complete[2:]),
        )
    reused_pid = replace(
        complete[-1],
        pid=complete[0].pid,
        peer_pid=complete[0].pid,
    )
    reused = AuditProcessEvidence(
        publisher=replace(publisher, pid=complete[0].pid),
        recovery=replace(recovery, pid=complete[0].pid),
        workers=(*complete[:-1], reused_pid),
    )
    assert (
        reused.publisher.pid
        == reused.recovery.pid
        == reused.workers[0].pid
        == reused.workers[-1].pid
    )

    # Worker groups are launched and fully reaped in temporal order.  PID
    # recycling is therefore valid even at both boundaries of W4_RECOVERED.
    temporal_reuse = list(complete)
    recycled_pid = complete[8].pid
    temporal_reuse[12] = replace(
        temporal_reuse[12],
        pid=recycled_pid,
        peer_pid=recycled_pid,
    )
    temporal_reuse[16] = replace(
        temporal_reuse[16],
        pid=recycled_pid,
        peer_pid=recycled_pid,
    )
    recycled = AuditProcessEvidence(
        publisher=publisher,
        recovery=recovery,
        workers=tuple(temporal_reuse),
    )
    assert recycled.workers[8].pid == recycled.workers[12].pid == recycled.workers[16].pid

    duplicate_pid = replace(
        complete[1],
        pid=complete[0].pid,
        peer_pid=complete[0].pid,
    )
    with pytest.raises(AuditSchemaError, match="duplicate"):
        AuditProcessEvidence(
            publisher=publisher,
            recovery=recovery,
            workers=(complete[0], duplicate_pid, *complete[2:]),
        )
    duplicate_recovered_pid = replace(
        complete[13],
        pid=complete[12].pid,
        peer_pid=complete[12].pid,
    )
    with pytest.raises(AuditSchemaError, match="duplicate"):
        AuditProcessEvidence(
            publisher=publisher,
            recovery=recovery,
            workers=(*complete[:13], duplicate_recovered_pid, *complete[14:]),
        )
    inconsistent_uid = replace(complete[-1], peer_uid=complete[-1].peer_uid + 1)
    with pytest.raises(AuditSchemaError, match="effective uid/gid"):
        AuditProcessEvidence(
            publisher=publisher,
            recovery=recovery,
            workers=(*complete[:-1], inconsistent_uid),
        )
    with pytest.raises(AuditSchemaError, match=r"19\.\.19"):
        AuditProcessEvidence(publisher=publisher, recovery=recovery, workers=complete[:2])


def test_body_crossbinds_every_worker_session_to_invocation_and_group() -> None:
    body = _audit().body
    workers = body.processes.workers
    alternate_session = "e" * 32
    changed_workers = tuple(
        replace(worker, session_id=alternate_session)
        if worker.group is AuditWorkerGroup.W4_COLD
        else worker
        for worker in workers
    )
    changed_processes = replace(body.processes, workers=changed_workers)
    with pytest.raises(AuditSchemaError, match="not bound to the invocation"):
        replace(body, processes=changed_processes)

    changed_invocation = replace(body.invocation, invocation_id="2" * 32)
    with pytest.raises(AuditSchemaError, match="not bound to the invocation"):
        replace(body, invocation=changed_invocation)

    alternate_run = "e" * 64
    changed_run_workers = tuple(replace(worker, run_id=alternate_run) for worker in workers)
    changed_run_processes = replace(body.processes, workers=changed_run_workers)
    with pytest.raises(AuditSchemaError, match=r"not bound to audit inputs\.run_id"):
        replace(body, processes=changed_run_processes)


@pytest.mark.parametrize(
    ("mutation", "match"),
    (
        ("one-session", "one shared session ID"),
        ("whole-group", "not bound to the invocation"),
        ("membership", "membership_epoch"),
        ("one-run", "one shared run ID"),
        ("all-run", r"not bound to audit inputs\.run_id"),
    ),
)
def test_wire_worker_provenance_tampering_is_rejected(
    mutation: str,
    match: str,
) -> None:
    document = _wire_document()
    workers = document["body"]["processes"]["workers"]
    if mutation == "one-session":
        workers[0]["session_id"] = "e" * 32
    elif mutation == "whole-group":
        for worker in workers[:4]:
            worker["session_id"] = "e" * 32
    elif mutation == "membership":
        workers[0]["membership_epoch"] = 1
    elif mutation == "one-run":
        workers[0]["run_id"] = "e" * 64
    else:
        for worker in workers:
            worker["run_id"] = "e" * 64
    with pytest.raises(AuditSchemaError, match=match):
        decode_audit(_rebind_and_encode(document))


@pytest.mark.parametrize(
    ("target_barrier", "event_count"),
    [
        (CheckpointBarrier.COMMIT_AFTER_FILE_FSYNC, 342),
        (CheckpointBarrier.COMMIT_AFTER_RENAME, 343),
    ],
)
def test_fault_transcript_is_the_exact_complete_production_prefix(
    target_barrier: CheckpointBarrier,
    event_count: int,
) -> None:
    events = killer_demo_fault_transcript(target_barrier)
    digest = fault_transcript_sha256(events)
    evidence = AuditFaultEvidence(
        transcript=events,
        transcript_sha256=digest,
        acknowledged_events=event_count - 1,
        target_index=event_count - 1,
    )
    assert len(events) == event_count
    assert evidence.event.barrier is target_barrier
    assert events[0].barrier is CheckpointBarrier.STAGING_CREATED
    assert events[1] == CheckpointFaultEvent(
        barrier=CheckpointBarrier.OBJECT_MID_WRITE,
        generation=1,
        occurrence=0,
        ordinal=0,
        object_kind="parameter",
    )
    assert events[336].barrier is CheckpointBarrier.OBJECT_AFTER_DIRECTORY_FSYNC
    assert events[336].ordinal == 27
    assert events[336].object_kind == "second_moment"
    assert tuple(event.barrier for event in events[337:342]) == (
        CheckpointBarrier.MANIFEST_AFTER_FILE_FSYNC,
        CheckpointBarrier.MANIFEST_AFTER_RENAME,
        CheckpointBarrier.MANIFEST_AFTER_DIRECTORY_FSYNC,
        CheckpointBarrier.COMMIT_MID_WRITE,
        CheckpointBarrier.COMMIT_AFTER_FILE_FSYNC,
    )
    assert digest != fault_transcript_sha256(tuple(reversed(events)))

    with pytest.raises(AuditSchemaError, match="final observed"):
        replace(evidence, target_index=event_count - 2, acknowledged_events=event_count - 2)
    with pytest.raises(AuditSchemaError, match="acknowledged_events"):
        replace(evidence, acknowledged_events=0)
    with pytest.raises(AuditSchemaError, match="transcript SHA-256"):
        replace(evidence, transcript_sha256=_hex("0"))
    with pytest.raises(AuditSchemaError, match=r"1\.\.512"):
        fault_transcript_sha256(())


@pytest.mark.parametrize(
    "mutator",
    [
        lambda events: events.__setitem__(0, replace(events[0], generation=0)),
        lambda events: events.__setitem__(1, replace(events[1], occurrence=1)),
        lambda events: events.__setitem__(1, replace(events[1], ordinal=1)),
        lambda events: events.__setitem__(1, replace(events[1], object_kind="first_moment")),
        lambda events: events.__setitem__(slice(1, 3), [events[2], events[1]]),
    ],
)
def test_fault_transcript_rejects_every_nonproduction_prefix_mutation(
    mutator: Any,
) -> None:
    changed = list(killer_demo_fault_transcript(CheckpointBarrier.COMMIT_AFTER_FILE_FSYNC))
    mutator(changed)
    transcript = tuple(changed)
    with pytest.raises(AuditSchemaError, match="complete ordered production"):
        AuditFaultEvidence(
            transcript=transcript,
            transcript_sha256=fault_transcript_sha256(transcript),
            acknowledged_events=len(transcript) - 1,
            target_index=len(transcript) - 1,
        )


def test_largest_real_fault_transcript_fits_the_frozen_wire_budgets() -> None:
    audit = _audit(candidate_installed=True)
    encoded = encode_audit(audit)
    assert len(encoded) <= AUDIT_MAX_BYTES
    assert decode_audit(encoded) == audit


def test_fault_target_barrier_must_match_commit_visibility() -> None:
    body = _audit().body
    transcript = killer_demo_fault_transcript(CheckpointBarrier.COMMIT_AFTER_RENAME)
    fault = AuditFaultEvidence(
        transcript=transcript,
        transcript_sha256=fault_transcript_sha256(transcript),
        acknowledged_events=len(transcript) - 1,
        target_index=len(transcript) - 1,
    )
    with pytest.raises(AuditSchemaError, match="target barrier"):
        replace(body, fault=fault)


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        ("recovery_source", "unknown", "recovery_source"),
        (
            "genesis",
            _checkpoint(
                generation=1,
                commit="1",
                manifest="2",
                logical_sha256=_hex("3"),
                world_size=4,
                global_step=1,
            ),
            "genesis",
        ),
        (
            "candidate",
            _checkpoint(
                generation=1,
                commit="4",
                manifest="5",
                logical_sha256=_hex("6"),
                world_size=4,
                global_step=9,
            ),
            "candidate",
        ),
        (
            "selected",
            _audit(candidate_installed=True).body.checkpoints.candidate,
            "crash visibility",
        ),
        ("latest_at_recovery_commit_sha256", _hex("f"), "LATEST"),
        (
            "reshard",
            _checkpoint(
                generation=1,
                commit="7",
                manifest="8",
                logical_sha256=_hex("3"),
                world_size=4,
                global_step=1,
            ),
            "reshard",
        ),
        (
            "final",
            _checkpoint(
                generation=2,
                commit="9",
                manifest="a",
                logical_sha256=_hex("b"),
                world_size=4,
                global_step=2,
            ),
            "final",
        ),
    ],
)
def test_checkpoint_lineage_rejects_each_inconsistent_stage(
    field: str,
    value: object,
    match: str,
) -> None:
    with pytest.raises(AuditSchemaError, match=match):
        replace(_audit().body.checkpoints, **cast(Any, {field: value}))

    checkpoints = _audit().body.checkpoints
    with pytest.raises(AuditSchemaError, match="distinct commit"):
        replace(
            checkpoints,
            final=replace(
                checkpoints.final,
                commit_sha256=checkpoints.genesis.commit_sha256,
            ),
        )
    with pytest.raises(AuditSchemaError, match="distinct manifest"):
        replace(
            checkpoints,
            final=replace(
                checkpoints.final,
                manifest_sha256=checkpoints.genesis.manifest_sha256,
            ),
        )


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        ("generation", 2, "exactly equal"),
        ("commit_sha256", _hex("b"), "exactly equal"),
        ("manifest_sha256", _hex("c"), "exactly equal"),
        ("logical_state_sha256", _hex("0"), "final semantic state"),
        ("world_size", 3, "final semantic state"),
        ("global_step", 3, "final semantic state"),
    ],
)
def test_file_fsync_reference_must_be_the_exact_semantic_candidate(
    field: str,
    value: object,
    match: str,
) -> None:
    checkpoints = _audit(candidate_installed=False).body.checkpoints
    changed = replace(checkpoints.reference, **cast(Any, {field: value}))
    with pytest.raises(AuditSchemaError, match=match):
        replace(checkpoints, reference=changed)


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        ("generation", 1, "next W4 generation"),
        ("commit_sha256", _hex("4"), "distinct commit"),
        ("manifest_sha256", _hex("5"), "distinct manifest"),
        ("logical_state_sha256", _hex("0"), "final semantic state"),
        ("world_size", 3, "final semantic state"),
        ("global_step", 2, "final semantic state"),
    ],
)
def test_rename_reference_must_be_the_distinct_next_w4_semantic_checkpoint(
    field: str,
    value: object,
    match: str,
) -> None:
    checkpoints = _audit(candidate_installed=True).body.checkpoints
    changed = replace(checkpoints.reference, **cast(Any, {field: value}))
    with pytest.raises(AuditSchemaError, match=match):
        replace(checkpoints, reference=changed)


def test_state_evaluation_resource_environment_and_body_cross_checks() -> None:
    states = _audit().body.states
    with pytest.raises(AuditSchemaError, match="selected_w4"):
        replace(states, selected_w4=replace(states.selected_w4, world_size=3))
    with pytest.raises(AuditSchemaError, match="recovered_w4"):
        replace(states, recovered_w4=replace(states.recovered_w4, world_size=3))
    with pytest.raises(AuditSchemaError, match="W3"):
        replace(states, final_w3=replace(states.final_w3, world_size=4))
    for field in (
        "model_state_sha256",
        "optimizer_state_sha256",
        "training_state_sha256",
        "logical_state_sha256",
    ):
        with pytest.raises(AuditSchemaError, match="identical semantic roots"):
            replace(
                states,
                recovered_w4=replace(
                    states.recovered_w4,
                    **cast(Any, {field: _hex("1")}),
                ),
            )

    evaluation = _audit().body.evaluation
    with pytest.raises(AuditSchemaError, match="all 10,000"):
        replace(evaluation, sample_count=9_999)
    with pytest.raises(AuditSchemaError, match=r"\[0.0, 1.0\]"):
        replace(evaluation, accuracy=1.1)
    with pytest.raises(AuditSchemaError, match="logits"):
        replace(evaluation, exact_logits_match=False)
    with pytest.raises(AuditSchemaError, match="logits"):
        replace(evaluation, recovered_logits_sha256=_hex("9"))

    resources = _audit().body.resources
    with pytest.raises(AuditSchemaError, match="dataset_commit"):
        replace(resources, dataset_commit="0" * 40)
    too_large = replace(
        resources.dataset_files[0],
        compressed_bytes=FASHION_MNIST_RESOURCES[0].max_compressed_bytes + 1,
    )
    with pytest.raises(AuditSchemaError, match="compressed-byte budget"):
        replace(resources, dataset_files=(too_large, *resources.dataset_files[1:]))
    with pytest.raises(AuditSchemaError, match="checkpoint_object_count"):
        replace(resources, checkpoint_object_count=0)
    with pytest.raises(AuditSchemaError, match="finite and at least"):
        replace(resources.timings, baseline_seconds=-0.0)

    environment = _audit().body.environment
    with pytest.raises(AuditSchemaError, match="exact boolean"):
        replace(environment, git_dirty=cast(Any, 1))
    with pytest.raises(AuditSchemaError, match="exact string"):
        replace(environment, python_version=cast(Any, 1))
    with pytest.raises(AuditSchemaError, match="safe UTF-8"):
        replace(environment, platform="line\nbreak")
    with pytest.raises(AuditSchemaError, match="intra_op_threads"):
        replace(environment, intra_op_threads=2)
    with pytest.raises(AuditSchemaError, match="inter_op_threads"):
        replace(environment, inter_op_threads=True)

    body = _audit().body
    with pytest.raises(AuditSchemaError, match="traces must match"):
        replace(body.ledger, recovered_trace_sha256=_hex("4"))
    with pytest.raises(AuditSchemaError, match="final checkpoint global step"):
        replace(body, ledger=replace(body.ledger, committed_batches=99))
    with pytest.raises(AuditSchemaError, match="all worker frame bytes"):
        replace(
            body,
            resources=replace(
                body.resources,
                application_ipc_bytes=body.resources.application_ipc_bytes + 1,
            ),
        )
    with pytest.raises(AuditSchemaError, match="derived from its roots"):
        invalid_final = replace(body.states.final_w3, training_state_sha256=_hex("f"))
        replace(
            body,
            states=replace(
                body.states,
                recovered_w4=replace(invalid_final, world_size=4),
                final_w3=invalid_final,
            ),
        )
    invalid_selected = replace(
        body.states.selected_w4,
        training_state_sha256=_hex("f"),
    )
    invalid_resharded = replace(
        body.states.resharded_w3,
        training_state_sha256=_hex("f"),
    )
    with pytest.raises(AuditSchemaError, match=r"states\.selected_w4.*derived from its roots"):
        replace(
            body,
            states=replace(
                body.states,
                selected_w4=invalid_selected,
                resharded_w3=invalid_resharded,
            ),
        )
    with pytest.raises(AuditSchemaError, match="step, cursor, and roots"):
        replace(
            body,
            ledger=replace(body.ledger, next_cursor_sha256=_hex("f")),
        )
    for changed_final in (
        replace(body.states.final_w3, model_state_sha256=_hex("2")),
        replace(body.states.final_w3, optimizer_state_sha256=_hex("2")),
    ):
        changed_final = replace(
            changed_final,
            training_state_sha256=training_state_root_from_roots(
                changed_final.model_state_sha256,
                changed_final.optimizer_state_sha256,
                _FROZEN_STATE_ROOTS,
            ),
        )
        with pytest.raises(AuditSchemaError, match="step, cursor, and roots"):
            replace(
                body,
                states=replace(
                    body.states,
                    recovered_w4=replace(changed_final, world_size=4),
                    final_w3=changed_final,
                ),
            )
    with pytest.raises(AuditSchemaError, match="frozen ModelSpec"):
        replace(body.inputs, model_schema_sha256=_hex("0"))
    with pytest.raises(AuditSchemaError, match="step, cursor, and roots"):
        object.__setattr__(body.states.final_w3, "logical_state_sha256", _hex("f"))
        object.__setattr__(body.states.recovered_w4, "logical_state_sha256", _hex("f"))
        body.__post_init__()


@pytest.mark.parametrize(
    ("mutator", "match"),
    [
        (lambda value: value.update(schema="wrong"), "schema is unsupported"),
        (lambda value: value["body"]["contract"].update(id="wrong"), "contract.id"),
        (lambda value: value["body"]["contract"].update(nonclaims={}), "must be an array"),
        (
            lambda value: value["body"]["contract"].update(nonclaims=["wrong"]),
            "unsupported value",
        ),
        (
            lambda value: value["body"]["invocation"].update(command="other"),
            "invocation.command",
        ),
        (
            lambda value: value["body"]["fault"]["transcript"][-1].update(barrier=1),
            "barrier must be",
        ),
        (
            lambda value: value["body"]["fault"]["transcript"][-1].update(barrier="WRONG"),
            "barrier is unsupported",
        ),
        (
            lambda value: value["body"]["fault"]["transcript"][-1].update(object_kind="wrong"),
            "object_kind",
        ),
        (
            lambda value: value["body"]["processes"].update(workers={}),
            "workers must be an array",
        ),
        (
            lambda value: value["body"]["processes"]["workers"][0].update(group=1),
            "group must be",
        ),
        (
            lambda value: value["body"]["processes"]["workers"][0].update(group="w2"),
            "group is unsupported",
        ),
        (
            lambda value: value["body"]["resources"].update(dataset_files={}),
            "dataset_files must be an array",
        ),
        (
            lambda value: value["body"]["evaluation"].update(loss_binary64=1),
            "canonical binary64",
        ),
        (
            lambda value: value["body"]["evaluation"].update(loss_binary64="garbage"),
            "canonical binary64",
        ),
        (
            lambda value: value["body"]["evaluation"].update(accuracy_binary64=(1.1).hex()),
            r"\[0.0, 1.0\]",
        ),
    ],
)
def test_decoder_rejects_parser_specific_closed_schema_violations(
    mutator: Any,
    match: str,
) -> None:
    document = _wire_document()
    mutator(document)
    with pytest.raises(AuditSchemaError, match=match):
        decode_audit(_rebind_and_encode(document))


def test_object_fault_event_is_parsed_then_rejected_as_an_impossible_demo_target() -> None:
    document = _wire_document()
    event = CheckpointFaultEvent(
        barrier=CheckpointBarrier.OBJECT_AFTER_INSTALL,
        generation=1,
        occurrence=0,
        ordinal=0,
        object_kind="parameter",
    )
    document["body"]["fault"]["transcript"][-1] = {
        "barrier": "OBJECT_AFTER_INSTALL",
        "generation": 1,
        "occurrence": 0,
        "ordinal": 0,
        "object_kind": "parameter",
    }
    events = list(killer_demo_fault_transcript(CheckpointBarrier.COMMIT_AFTER_FILE_FSYNC))
    events[-1] = event
    document["body"]["fault"]["transcript_sha256"] = fault_transcript_sha256(tuple(events))
    with pytest.raises(AuditSchemaError, match="commit target"):
        decode_audit(_rebind_and_encode(document))

    audit = _audit()
    assert audit.body_sha256 == hashlib.sha256(encode_audit_body(audit.body)).hexdigest()


def test_body_encoder_rejects_wrong_type_and_normalizes_serializer_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(AuditSchemaError, match="exact KillerDemoAuditBody"):
        encode_audit_body(cast(Any, _audit()))

    def fail_encoder(*args: object, **kwargs: object) -> bytes:
        del args, kwargs
        raise ValueError("injected encoder failure")

    monkeypatch.setattr(audit_module, "encode_canonical_json", fail_encoder)
    with pytest.raises(AuditSchemaError, match="encoded canonically"):
        encode_audit_body(_audit().body)
