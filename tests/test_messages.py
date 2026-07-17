from __future__ import annotations

import hashlib
import struct

import pytest

from shardlift.canonical import JSONValue, canonical_sha256, encode_canonical_json
from shardlift.ledger import step_cursor_sha256 as ledger_step_cursor_sha256
from shardlift.messages import (
    ControlKind,
    ControlMessage,
    MessagePayloadError,
    MessagePayloadLimits,
    TensorChunkMessage,
    TensorRole,
    decode_control_message,
    decode_tensor_message,
    encode_control_message,
    encode_tensor_message,
    step_cursor_sha256,
    step_sample_ids_sha256,
)

DIGEST = "a" * 64
MAX_SCHEMA_INTEGER = (1 << 63) - 1


def step_plan_body() -> dict[str, JSONValue]:
    sample_ids = tuple(range(96))
    sample_id_values: list[JSONValue] = [sample_id for sample_id in sample_ids]
    return {
        "cursor": {"batch": 2, "epoch": 1},
        "cursor_sha256": step_cursor_sha256(epoch=1, batch=2),
        "ledger_sha256": DIGEST,
        "model_root": "b" * 64,
        "next_cursor": {"batch": 3, "epoch": 1},
        "next_cursor_sha256": step_cursor_sha256(epoch=1, batch=3),
        "sample_ids": sample_id_values,
        "sample_ids_sha256": step_sample_ids_sha256(sample_ids),
        "slot_indices": [1, 5, 9],
    }


def restore_begin_body() -> dict[str, JSONValue]:
    return {
        "global_step": 19,
        "logical_root": "8" * 64,
        "model_root": "5" * 64,
        "next_cursor": {"batch": 3, "epoch": 1},
        "next_cursor_sha256": step_cursor_sha256(epoch=1, batch=3),
        "optimizer_root": "6" * 64,
        "owner_root": "9" * 64,
        "rank": 1,
        "source_commit_sha256": "2" * 64,
        "source_generation": 7,
        "source_manifest_sha256": "3" * 64,
        "training_root": "7" * 64,
        "world_size": 3,
    }


def control_message(kind: ControlKind = ControlKind.HELLO) -> ControlMessage:
    bodies = {
        ControlKind.HELLO: {"model_schema_sha256": DIGEST, "pid": 1234, "uid": 1000},
        ControlKind.WELCOME: {
            "model_schema_sha256": DIGEST,
            "rank": 1,
            "state_root": "b" * 64,
            "world_size": 4,
        },
        ControlKind.STEP_PLAN: step_plan_body(),
        ControlKind.GRADIENT_READY: {
            "model_root": DIGEST,
            "sample_ids_sha256": "b" * 64,
            "slot_indices": [1, 5, 9],
        },
        ControlKind.GRADIENT_PULL: {
            "chunk_id": DIGEST,
            "chunk_ordinal": 7,
            "slot_index": 5,
        },
        ControlKind.INSTALL_ACK: {"chunk_id": DIGEST, "parameter_sha256": "b" * 64},
        ControlKind.STEP_READY: {"model_root": DIGEST, "owner_state_root": "b" * 64},
        ControlKind.STEP_COMMIT: {
            "model_root": DIGEST,
            "next_cursor_sha256": DIGEST,
            "optimizer_root": "c" * 64,
            "state_root": "b" * 64,
        },
        ControlKind.STEP_COMMIT_ACK: {"state_root": "b" * 64},
        ControlKind.RESTORE_BEGIN: restore_begin_body(),
        ControlKind.RESTORE_ACK: {
            "global_step": 19,
            "logical_root": "8" * 64,
            "model_root": "5" * 64,
            "owner_root": "9" * 64,
            "source_commit_sha256": "2" * 64,
            "source_generation": 7,
            "source_manifest_sha256": "3" * 64,
        },
        ControlKind.ERROR: {"code": "invalid_gradient", "message": "gradient is not finite"},
        ControlKind.SHUTDOWN: {"reason": "step complete"},
    }
    return ControlMessage(kind=kind, body=bodies[kind])  # type: ignore[arg-type]


@pytest.mark.parametrize("kind", list(ControlKind))
def test_every_control_message_round_trips(kind: ControlKind) -> None:
    message = control_message(kind)

    assert decode_control_message(encode_control_message(message)) == message


def test_control_encoding_is_canonical_and_stable() -> None:
    message = control_message(ControlKind.STEP_PLAN)
    encoded = encode_control_message(message)

    assert encoded == encode_canonical_json(message.document())
    assert (
        hashlib.sha256(encoded).hexdigest()
        == hashlib.sha256(encode_control_message(message)).hexdigest()
    )


def test_control_body_is_detached_and_mutation_fails_closed() -> None:
    original = step_plan_body()
    message = ControlMessage(kind=ControlKind.STEP_PLAN, body=original)
    original["slot_indices"] = [0]

    assert message.body["slot_indices"] == [1, 5, 9]
    returned_body = message.document()["body"]
    assert isinstance(returned_body, dict)
    returned_body["slot_indices"] = [0]
    assert message.body["slot_indices"] == [1, 5, 9]

    message.body["slot_indices"] = [0]
    with pytest.raises(MessagePayloadError, match="mutated"):
        encode_control_message(message)


def test_control_message_rejects_unknown_missing_and_bad_fields() -> None:
    with pytest.raises(MessagePayloadError, match="schema mismatch"):
        ControlMessage(
            kind=ControlKind.HELLO,
            body={"model_schema_sha256": DIGEST, "pid": 1},
        )
    with pytest.raises(MessagePayloadError, match="schema mismatch"):
        ControlMessage(
            kind=ControlKind.HELLO,
            body={"model_schema_sha256": DIGEST, "pid": 1, "uid": 1, "extra": True},
        )
    with pytest.raises(MessagePayloadError, match="pid"):
        ControlMessage(
            kind=ControlKind.HELLO,
            body={"model_schema_sha256": DIGEST, "pid": True, "uid": 1},
        )
    with pytest.raises(MessagePayloadError, match="rank"):
        ControlMessage(
            kind=ControlKind.WELCOME,
            body={
                "model_schema_sha256": DIGEST,
                "rank": 4,
                "state_root": DIGEST,
                "world_size": 4,
            },
        )
    with pytest.raises(MessagePayloadError, match="unique and increasing"):
        ControlMessage(
            kind=ControlKind.GRADIENT_READY,
            body={
                "model_root": DIGEST,
                "sample_ids_sha256": DIGEST,
                "slot_indices": [1, 1],
            },
        )
    with pytest.raises(MessagePayloadError, match="must be an array"):
        ControlMessage(
            kind=ControlKind.GRADIENT_READY,
            body={
                "model_root": DIGEST,
                "sample_ids_sha256": DIGEST,
                "slot_indices": "1,5,9",
            },
        )


def test_step_commit_has_closed_model_optimizer_cursor_and_state_root_schema() -> None:
    body = control_message(ControlKind.STEP_COMMIT).body.copy()
    del body["model_root"]
    with pytest.raises(MessagePayloadError, match="schema mismatch"):
        ControlMessage(ControlKind.STEP_COMMIT, body)

    body = control_message(ControlKind.STEP_COMMIT).body.copy()
    body["extra"] = DIGEST
    with pytest.raises(MessagePayloadError, match="schema mismatch"):
        ControlMessage(ControlKind.STEP_COMMIT, body)

    for field in ("model_root", "optimizer_root", "next_cursor_sha256", "state_root"):
        body = control_message(ControlKind.STEP_COMMIT).body.copy()
        body[field] = "invalid"
        with pytest.raises(MessagePayloadError, match=field):
            ControlMessage(ControlKind.STEP_COMMIT, body)


def test_restore_begin_has_exact_closed_schema_and_digest_fields() -> None:
    body = restore_begin_body()
    del body["model_root"]
    with pytest.raises(MessagePayloadError, match="schema mismatch"):
        ControlMessage(ControlKind.RESTORE_BEGIN, body)

    body = restore_begin_body()
    body["extra"] = True
    with pytest.raises(MessagePayloadError, match="schema mismatch"):
        ControlMessage(ControlKind.RESTORE_BEGIN, body)

    for field in (
        "source_commit_sha256",
        "source_manifest_sha256",
        "next_cursor_sha256",
        "model_root",
        "optimizer_root",
        "training_root",
        "logical_root",
        "owner_root",
    ):
        body = restore_begin_body()
        body[field] = "invalid"
        with pytest.raises(MessagePayloadError, match=field):
            ControlMessage(ControlKind.RESTORE_BEGIN, body)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("source_generation", True, "source_generation"),
        ("source_generation", -1, "source_generation"),
        ("source_generation", 1 << 63, "source_generation"),
        ("global_step", True, "global_step"),
        ("global_step", -1, "global_step"),
        ("global_step", 1 << 63, "global_step"),
        ("world_size", 0, "world_size"),
        ("world_size", True, "world_size"),
        ("world_size", 13, "world_size"),
        ("rank", -1, "rank"),
        ("rank", True, "rank"),
        ("rank", 12, "rank"),
    ],
)
def test_restore_begin_rejects_integer_and_topology_bounds(
    field: str,
    value: JSONValue,
    message: str,
) -> None:
    body = restore_begin_body()
    body[field] = value

    with pytest.raises(MessagePayloadError, match=message):
        ControlMessage(ControlKind.RESTORE_BEGIN, body)


def test_restore_begin_rank_must_belong_to_world_size() -> None:
    body = restore_begin_body()
    body["rank"] = 3

    with pytest.raises(MessagePayloadError, match="rank must identify"):
        ControlMessage(ControlKind.RESTORE_BEGIN, body)


@pytest.mark.parametrize(
    ("cursor", "message"),
    [
        ([], "must be an object"),
        ({"epoch": 1}, "schema mismatch"),
        ({"batch": 3, "epoch": 1, "extra": 0}, "schema mismatch"),
        ({"batch": True, "epoch": 1}, "next_cursor.batch"),
        ({"batch": 0, "epoch": 1 << 63}, "next_cursor.epoch"),
    ],
)
def test_restore_begin_rejects_malformed_or_oversize_cursor(
    cursor: JSONValue,
    message: str,
) -> None:
    body = restore_begin_body()
    body["next_cursor"] = cursor

    with pytest.raises(MessagePayloadError, match=message):
        ControlMessage(ControlKind.RESTORE_BEGIN, body)


def test_restore_begin_cursor_digest_binds_exact_cursor() -> None:
    body = restore_begin_body()
    body["next_cursor"] = {"batch": 4, "epoch": 1}

    with pytest.raises(MessagePayloadError, match="does not bind next_cursor"):
        ControlMessage(ControlKind.RESTORE_BEGIN, body)


def test_restore_begin_accepts_signed_63_bit_and_topology_boundaries() -> None:
    body = restore_begin_body()
    body.update(
        {
            "global_step": MAX_SCHEMA_INTEGER,
            "next_cursor": {"batch": MAX_SCHEMA_INTEGER, "epoch": MAX_SCHEMA_INTEGER},
            "next_cursor_sha256": step_cursor_sha256(
                epoch=MAX_SCHEMA_INTEGER,
                batch=MAX_SCHEMA_INTEGER,
            ),
            "rank": 11,
            "source_generation": MAX_SCHEMA_INTEGER,
            "world_size": 12,
        }
    )

    assert ControlMessage(ControlKind.RESTORE_BEGIN, body).body == body


def test_restore_ack_has_exact_closed_bounded_schema() -> None:
    body = control_message(ControlKind.RESTORE_ACK).body.copy()
    del body["logical_root"]
    with pytest.raises(MessagePayloadError, match="schema mismatch"):
        ControlMessage(ControlKind.RESTORE_ACK, body)

    body = control_message(ControlKind.RESTORE_ACK).body.copy()
    body["extra"] = DIGEST
    with pytest.raises(MessagePayloadError, match="schema mismatch"):
        ControlMessage(ControlKind.RESTORE_ACK, body)

    for field in (
        "source_commit_sha256",
        "source_manifest_sha256",
        "model_root",
        "owner_root",
        "logical_root",
    ):
        body = control_message(ControlKind.RESTORE_ACK).body.copy()
        body[field] = "invalid"
        with pytest.raises(MessagePayloadError, match=field):
            ControlMessage(ControlKind.RESTORE_ACK, body)

    for field in ("source_generation", "global_step"):
        for invalid in (True, -1, 1 << 63):
            body = control_message(ControlKind.RESTORE_ACK).body.copy()
            body[field] = invalid
            with pytest.raises(MessagePayloadError, match=field):
                ControlMessage(ControlKind.RESTORE_ACK, body)

        body = control_message(ControlKind.RESTORE_ACK).body.copy()
        body[field] = MAX_SCHEMA_INTEGER
        assert ControlMessage(ControlKind.RESTORE_ACK, body).body == body


def test_restore_decoder_rejects_forged_extra_control_field() -> None:
    document = control_message(ControlKind.RESTORE_BEGIN).document()
    body = document["body"]
    assert isinstance(body, dict)
    body["extra"] = DIGEST

    with pytest.raises(MessagePayloadError, match="schema mismatch"):
        decode_control_message(encode_canonical_json(document))


def test_step_plan_digests_bind_exact_cursor_and_ordered_batch() -> None:
    sample_ids = tuple(range(96))
    sample_id_values: list[JSONValue] = [sample_id for sample_id in sample_ids]

    assert step_cursor_sha256(epoch=1, batch=2) == canonical_sha256(
        {"batch": 2, "epoch": 1, "schema": "shardlift.step-cursor.v1"}
    )
    assert step_cursor_sha256(epoch=1, batch=2) == ledger_step_cursor_sha256(
        epoch=1,
        batch=2,
    )
    assert step_sample_ids_sha256(sample_ids) == canonical_sha256(
        {
            "sample_ids": sample_id_values,
            "schema": "shardlift.step-sample-ids.v1",
        }
    )
    assert step_sample_ids_sha256(tuple(reversed(sample_ids))) != step_sample_ids_sha256(sample_ids)


@pytest.mark.parametrize(
    ("cursor", "message"),
    [
        ([], "must be an object"),
        ({"epoch": 1}, "schema mismatch"),
        ({"batch": 2, "epoch": 1, "extra": 0}, "schema mismatch"),
        ({"batch": True, "epoch": 1}, "cursor.batch"),
        ({"batch": 2, "epoch": -1}, "cursor.epoch"),
    ],
)
def test_step_plan_rejects_malformed_cursor(cursor: JSONValue, message: str) -> None:
    body = step_plan_body()
    body["cursor"] = cursor

    with pytest.raises(MessagePayloadError, match=message):
        ControlMessage(ControlKind.STEP_PLAN, body)


def test_step_plan_rejects_cursor_digest_mismatch() -> None:
    body = step_plan_body()
    body["cursor_sha256"] = "f" * 64
    with pytest.raises(MessagePayloadError, match="does not bind cursor"):
        ControlMessage(ControlKind.STEP_PLAN, body)

    body = step_plan_body()
    body["next_cursor_sha256"] = "f" * 64
    with pytest.raises(MessagePayloadError, match="does not bind next_cursor"):
        ControlMessage(ControlKind.STEP_PLAN, body)


@pytest.mark.parametrize(
    ("sample_ids", "message"),
    [
        ("0,1,2", "must be an array"),
        (list(range(95)), "exactly 96"),
        ([0] * 96, "must be unique"),
        ([*list(range(95)), -1], r"sample_ids\[95\]"),
        ([*list(range(95)), True], r"sample_ids\[95\]"),
    ],
)
def test_step_plan_rejects_malformed_sample_ids(sample_ids: JSONValue, message: str) -> None:
    body = step_plan_body()
    body["sample_ids"] = sample_ids

    with pytest.raises(MessagePayloadError, match=message):
        ControlMessage(ControlKind.STEP_PLAN, body)


def test_step_plan_rejects_sample_digest_and_slot_order_mismatches() -> None:
    body = step_plan_body()
    body["sample_ids_sha256"] = "f" * 64
    with pytest.raises(MessagePayloadError, match="does not bind sample_ids"):
        ControlMessage(ControlKind.STEP_PLAN, body)

    body = step_plan_body()
    body["slot_indices"] = [5, 1, 9]
    with pytest.raises(MessagePayloadError, match="unique and increasing"):
        ControlMessage(ControlKind.STEP_PLAN, body)


def test_step_digest_helpers_reject_ambiguous_inputs() -> None:
    class IntSubclass(int):
        pass

    with pytest.raises(MessagePayloadError, match=r"cursor\.epoch"):
        step_cursor_sha256(epoch=True, batch=0)
    with pytest.raises(MessagePayloadError, match=r"cursor\.epoch"):
        step_cursor_sha256(epoch=IntSubclass(1), batch=0)
    with pytest.raises(MessagePayloadError, match="must be a sequence"):
        step_sample_ids_sha256("0" * 96)  # type: ignore[arg-type]
    with pytest.raises(MessagePayloadError, match="must be unique"):
        step_sample_ids_sha256([0] * 96)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("chunk_id", "A" * 64, "chunk_id"),
        ("chunk_ordinal", -1, "chunk_ordinal"),
        ("chunk_ordinal", 1 << 31, "chunk_ordinal"),
        ("slot_index", 12, "slot_index"),
        ("slot_index", True, "slot_index"),
    ],
)
def test_gradient_pull_rejects_invalid_identity(field: str, value: JSONValue, message: str) -> None:
    body = control_message(ControlKind.GRADIENT_PULL).body.copy()
    body[field] = value

    with pytest.raises(MessagePayloadError, match=message):
        ControlMessage(ControlKind.GRADIENT_PULL, body)


def test_control_constructor_rejects_invalid_runtime_types_and_strings() -> None:
    with pytest.raises(TypeError, match="kind"):
        ControlMessage(kind="hello", body={})  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="body"):
        ControlMessage(kind=ControlKind.HELLO, body=[])  # type: ignore[arg-type]
    with pytest.raises(MessagePayloadError, match="non-empty string"):
        ControlMessage(kind=ControlKind.SHUTDOWN, body={"reason": ""})
    with pytest.raises(MessagePayloadError, match="canonical JSON"):
        ControlMessage(kind=ControlKind.ERROR, body={"code": "bad", "message": "\ud800"})


def test_control_decoder_rejects_noncanonical_and_unknown_documents() -> None:
    encoded = encode_control_message(control_message())
    with pytest.raises(ValueError, match="canonical"):
        decode_control_message(encoded.replace(b"{", b"{ ", 1))

    document = control_message().document()
    document["kind"] = "future"
    with pytest.raises(MessagePayloadError, match="unknown"):
        decode_control_message(encode_canonical_json(document))

    document = control_message().document()
    document["schema"] = "shardlift.control.v2"
    with pytest.raises(MessagePayloadError, match="unsupported"):
        decode_control_message(encode_canonical_json(document))

    document = control_message().document()
    document["kind"] = 7
    with pytest.raises(MessagePayloadError, match="kind must be a string"):
        decode_control_message(encode_canonical_json(document))

    with pytest.raises(MessagePayloadError, match="must be an object"):
        decode_control_message(encode_canonical_json([]))


def test_control_limits_are_enforced() -> None:
    message = control_message(ControlKind.ERROR)
    limits = MessagePayloadLimits(max_control_bytes=16, max_total_bytes=16)
    with pytest.raises(ValueError, match="maximum encoded size"):
        encode_control_message(message, limits)
    with pytest.raises(MessagePayloadError, match="byte budget"):
        decode_control_message(b"", limits)
    with pytest.raises(MessagePayloadError, match="max_total_bytes"):
        encode_control_message(message, MessagePayloadLimits(max_total_bytes=64))
    with pytest.raises(TypeError, match="ControlMessage"):
        encode_control_message("hello")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="exact bytes"):
        decode_control_message(bytearray())  # type: ignore[arg-type]


def tensor_message(
    *,
    role: TensorRole = TensorRole.GRADIENT,
    slot_index: int | None = 3,
    tensor: bytes = b"\0\0\x80?" * 4,
) -> TensorChunkMessage:
    return TensorChunkMessage(
        role=role,
        chunk_id=DIGEST,
        chunk_ordinal=7,
        global_step=19,
        element_count=len(tensor) // 4,
        tensor=tensor,
        slot_index=slot_index,
    )


@pytest.mark.parametrize(
    "role",
    [TensorRole.PARAMETER, TensorRole.FIRST_MOMENT, TensorRole.SECOND_MOMENT],
)
def test_state_tensor_roles_round_trip_without_slot(role: TensorRole) -> None:
    message = tensor_message(role=role, slot_index=None)
    assert decode_tensor_message(encode_tensor_message(message)) == message


def test_gradient_tensor_round_trip_binds_exact_bytes() -> None:
    message = tensor_message()
    encoded = encode_tensor_message(message)

    assert decode_tensor_message(encoded) == message
    assert message.header()["tensor_sha256"] == hashlib.sha256(message.tensor).hexdigest()


def test_tensor_constructor_rejects_role_slot_and_size_mismatches() -> None:
    with pytest.raises(TypeError, match="role"):
        TensorChunkMessage(
            role="gradient",  # type: ignore[arg-type]
            chunk_id=DIGEST,
            chunk_ordinal=0,
            global_step=0,
            element_count=1,
            tensor=b"\0" * 4,
            slot_index=0,
        )
    with pytest.raises(MessagePayloadError, match="byte length"):
        TensorChunkMessage(
            role=TensorRole.GRADIENT,
            chunk_id=DIGEST,
            chunk_ordinal=0,
            global_step=0,
            element_count=2,
            tensor=b"\0" * 4,
            slot_index=0,
        )
    with pytest.raises(MessagePayloadError, match="slot_index"):
        tensor_message(slot_index=None)
    with pytest.raises(MessagePayloadError, match="only for gradient"):
        tensor_message(role=TensorRole.PARAMETER, slot_index=0)
    with pytest.raises(MessagePayloadError, match="chunk_id"):
        TensorChunkMessage(
            role=TensorRole.PARAMETER,
            chunk_id="A" * 64,
            chunk_ordinal=0,
            global_step=0,
            element_count=1,
            tensor=b"\0" * 4,
        )
    with pytest.raises(TypeError, match="exact bytes"):
        TensorChunkMessage(
            role=TensorRole.PARAMETER,
            chunk_id=DIGEST,
            chunk_ordinal=0,
            global_step=0,
            element_count=1,
            tensor=bytearray(4),  # type: ignore[arg-type]
        )


def test_tensor_limits_reject_oversize_header_payload_and_total() -> None:
    message = tensor_message()
    with pytest.raises(MessagePayloadError, match="max_tensor_bytes"):
        encode_tensor_message(message, MessagePayloadLimits(max_tensor_bytes=4))
    with pytest.raises(ValueError, match="maximum encoded size"):
        encode_tensor_message(message, MessagePayloadLimits(max_tensor_header_bytes=16))
    with pytest.raises(MessagePayloadError, match="max_total_bytes"):
        encode_tensor_message(message, MessagePayloadLimits(max_total_bytes=32))
    with pytest.raises(TypeError, match="TensorChunkMessage"):
        encode_tensor_message("tensor")  # type: ignore[arg-type]


def rebuild_tensor_message(header: dict[str, JSONValue], tensor: bytes) -> bytes:
    canonical = encode_canonical_json(header)
    return struct.pack(">I", len(canonical)) + canonical + tensor


def test_tensor_decoder_rejects_truncated_and_declared_limits() -> None:
    with pytest.raises(MessagePayloadError, match="total byte budget"):
        decode_tensor_message(b"")
    with pytest.raises(MessagePayloadError, match=r"header.*budget"):
        decode_tensor_message(struct.pack(">I", 0))
    with pytest.raises(MessagePayloadError, match="truncated"):
        decode_tensor_message(struct.pack(">I", 10) + b"{}")
    with pytest.raises(TypeError, match="exact bytes"):
        decode_tensor_message(bytearray())  # type: ignore[arg-type]

    encoded = encode_tensor_message(tensor_message())
    with pytest.raises(MessagePayloadError, match="payload exceeds"):
        decode_tensor_message(encoded, MessagePayloadLimits(max_tensor_bytes=8))


def test_tensor_decoder_rejects_integrity_and_schema_mutations() -> None:
    message = tensor_message()
    header = message.header()
    header["tensor_sha256"] = "b" * 64
    with pytest.raises(MessagePayloadError, match="SHA-256"):
        decode_tensor_message(rebuild_tensor_message(header, message.tensor))

    header = message.header()
    header["tensor_nbytes"] = len(message.tensor) + 4
    with pytest.raises(MessagePayloadError, match="tensor_nbytes"):
        decode_tensor_message(rebuild_tensor_message(header, message.tensor))

    header = message.header()
    header["schema"] = "shardlift.tensor-chunk.v2"
    with pytest.raises(MessagePayloadError, match="unsupported"):
        decode_tensor_message(rebuild_tensor_message(header, message.tensor))

    header = message.header()
    header["dtype"] = "f64le"
    with pytest.raises(MessagePayloadError, match="dtype"):
        decode_tensor_message(rebuild_tensor_message(header, message.tensor))

    header = message.header()
    header["role"] = 7
    with pytest.raises(MessagePayloadError, match="role must be a string"):
        decode_tensor_message(rebuild_tensor_message(header, message.tensor))

    header = message.header()
    header["role"] = "future"
    with pytest.raises(MessagePayloadError, match="unknown tensor role"):
        decode_tensor_message(rebuild_tensor_message(header, message.tensor))

    header = message.header()
    header["slot_index"] = "3"
    with pytest.raises(MessagePayloadError, match="slot_index"):
        decode_tensor_message(rebuild_tensor_message(header, message.tensor))

    header = message.header()
    header["chunk_id"] = 7
    with pytest.raises(MessagePayloadError, match="chunk_id must be a string"):
        decode_tensor_message(rebuild_tensor_message(header, message.tensor))


def test_message_limit_constructor_rejects_invalid_values() -> None:
    with pytest.raises(ValueError, match="positive"):
        MessagePayloadLimits(max_tensor_bytes=0)
    with pytest.raises(ValueError, match="prefix"):
        MessagePayloadLimits(max_total_bytes=3)
