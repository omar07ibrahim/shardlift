from __future__ import annotations

import hashlib
import struct

import pytest

from shardlift.canonical import encode_canonical_json
from shardlift.protocol import (
    HEADER_BYTES,
    Envelope,
    EnvelopeError,
    Frame,
    FrameDecoder,
    FrameIntegrityError,
    FrameLimitError,
    FrameLimits,
    FrameSequenceError,
    MessageType,
    ProtocolError,
    SessionFence,
    crc32c,
    encode_frame,
)


def envelope(
    *,
    run_id: str = "a" * 64,
    session_id: str = "b" * 32,
    membership_epoch: int = 7,
    rank: int = 1,
    world_size: int = 4,
    step: int = 19,
) -> Envelope:
    return Envelope(
        run_id=run_id,
        session_id=session_id,
        membership_epoch=membership_epoch,
        worker_id=f"worker-{rank:03d}",
        rank=rank,
        world_size=world_size,
        step=step,
    )


def frame(*, sequence: int = 0, payload: bytes = b"gradient", step: int = 19) -> Frame:
    return Frame(
        message_type=MessageType.GRADIENT_CHUNK,
        sequence=sequence,
        envelope=envelope(step=step),
        payload=payload,
    )


def encoded_metadata(value: Frame) -> bytes:
    return encode_canonical_json(value.envelope.document_for(value.payload))


def test_new_runtime_message_ids_append_without_renumbering_v1() -> None:
    assert {message.name: message.value for message in MessageType} == {
        "HELLO": 1,
        "WELCOME": 2,
        "STEP_PLAN": 3,
        "GRADIENT_READY": 4,
        "GRADIENT_CHUNK": 5,
        "OWNER_UPDATE": 6,
        "INSTALL_CHUNK": 7,
        "STEP_COMMIT": 8,
        "CHECKPOINT_PREPARE": 9,
        "CHECKPOINT_COMMIT": 10,
        "SHUTDOWN": 11,
        "ERROR": 12,
        "GRADIENT_PULL": 13,
        "INSTALL_ACK": 14,
        "STEP_READY": 15,
        "STEP_COMMIT_ACK": 16,
        "RESTORE_BEGIN": 17,
        "RESTORE_CHUNK": 18,
        "RESTORE_ACK": 19,
    }


@pytest.mark.parametrize(
    "message_type",
    [
        MessageType.GRADIENT_PULL,
        MessageType.INSTALL_ACK,
        MessageType.STEP_READY,
        MessageType.STEP_COMMIT_ACK,
        MessageType.RESTORE_BEGIN,
        MessageType.RESTORE_CHUNK,
        MessageType.RESTORE_ACK,
    ],
)
def test_appended_runtime_message_types_round_trip(message_type: MessageType) -> None:
    value = Frame(message_type=message_type, sequence=0, envelope=envelope())

    assert FrameDecoder().feed(encode_frame(value)) == (value,)


def test_crc32c_matches_castagnoli_check_vector() -> None:
    assert crc32c(b"123456789") == 0xE3069283


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("max_frame_bytes", 0, "positive integers"),
        ("max_metadata_bytes", False, "positive integers"),
        ("max_payload_bytes", -1, "positive integers"),
        ("max_frames", 0, "positive integers"),
    ],
)
def test_frame_limits_require_positive_plain_integers(
    field: str, value: object, message: str
) -> None:
    arguments: dict[str, object] = {
        "max_frame_bytes": 128,
        "max_metadata_bytes": 32,
        "max_payload_bytes": 32,
        "max_buffer_bytes": 256,
        "max_session_bytes": 256,
        "max_frames": 4,
    }
    arguments[field] = value

    with pytest.raises(ValueError, match=message):
        FrameLimits(**arguments)  # type: ignore[arg-type]


def test_frame_limits_reject_inconsistent_caps() -> None:
    with pytest.raises(ValueError, match="header"):
        FrameLimits(max_frame_bytes=HEADER_BYTES - 1)
    with pytest.raises(ValueError, match="max_buffer_bytes"):
        FrameLimits(max_frame_bytes=128, max_buffer_bytes=127)
    with pytest.raises(ValueError, match="max_session_bytes"):
        FrameLimits(max_frame_bytes=128, max_session_bytes=127)


def test_frame_round_trip_one_byte_at_a_time() -> None:
    encoded = encode_frame(frame(payload=bytes(range(251))))
    decoder = FrameDecoder()
    decoded: list[Frame] = []
    for byte in encoded:
        decoded.extend(decoder.feed(bytes([byte])))

    decoder.finish()
    assert decoded == [frame(payload=bytes(range(251)))]
    assert decoder.session_bytes == len(encoded)
    assert decoder.frames_seen == 1
    assert decoder.expected_sequence == 1
    assert decoder.buffered_bytes == 0


def test_coalesced_frames_decode_in_sequence() -> None:
    first = frame(sequence=4, payload=b"first")
    second = Frame(
        message_type=MessageType.STEP_COMMIT,
        sequence=5,
        envelope=envelope(),
        payload=b"second",
    )
    decoder = FrameDecoder(expected_sequence=4)

    assert decoder.feed(encode_frame(first) + encode_frame(second)) == (first, second)
    decoder.finish()


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("run_id", "A" * 64),
        ("session_id", "0" * 31),
        ("membership_epoch", -1),
        ("rank", 4),
        ("world_size", 0),
        ("step", -1),
    ],
)
def test_envelope_rejects_invalid_identity(field: str, value: object) -> None:
    arguments: dict[str, object] = {
        "run_id": "a" * 64,
        "session_id": "b" * 32,
        "membership_epoch": 7,
        "worker_id": "worker-001",
        "rank": 1,
        "world_size": 4,
        "step": 19,
    }
    arguments[field] = value
    if field == "rank" and value != 1:
        arguments["worker_id"] = f"worker-{value:03d}" if isinstance(value, int) else "worker-001"

    with pytest.raises(EnvelopeError):
        Envelope(**arguments)  # type: ignore[arg-type]


def test_envelope_rejects_worker_id_rank_mismatch() -> None:
    with pytest.raises(EnvelopeError, match="worker_id"):
        Envelope(
            run_id="a" * 64,
            session_id="b" * 32,
            membership_epoch=0,
            worker_id="worker-002",
            rank=1,
            world_size=4,
            step=0,
        )


@pytest.mark.parametrize("field", ["membership_epoch", "rank", "world_size", "step"])
def test_envelope_rejects_boolean_integer_fields(field: str) -> None:
    arguments: dict[str, object] = {
        "run_id": "a" * 64,
        "session_id": "b" * 32,
        "membership_epoch": 7,
        "worker_id": "worker-001",
        "rank": 1,
        "world_size": 4,
        "step": 19,
    }
    arguments[field] = True

    with pytest.raises(EnvelopeError, match="integer"):
        Envelope(**arguments)  # type: ignore[arg-type]


def test_envelope_rejects_non_string_identifiers_and_non_bytes_payload() -> None:
    with pytest.raises(EnvelopeError, match="run_id"):
        envelope(run_id=1)  # type: ignore[arg-type]
    with pytest.raises(EnvelopeError, match="session_id"):
        envelope(session_id=1)  # type: ignore[arg-type]
    with pytest.raises(EnvelopeError, match="worker_id"):
        Envelope(
            run_id="a" * 64,
            session_id="b" * 32,
            membership_epoch=7,
            worker_id=1,  # type: ignore[arg-type]
            rank=1,
            world_size=4,
            step=19,
        )
    with pytest.raises(TypeError, match="exact bytes"):
        envelope().document_for(bytearray())  # type: ignore[arg-type]


def test_envelope_document_rejects_wrong_shape_and_field_types() -> None:
    payload = b"payload"
    with pytest.raises(EnvelopeError, match="JSON object"):
        Envelope.from_document([], payload)

    wrong_length = envelope().document_for(payload)
    wrong_length["payload_nbytes"] = len(payload) + 1
    with pytest.raises(EnvelopeError, match="payload_nbytes"):
        Envelope.from_document(wrong_length, payload)

    wrong_hash = envelope().document_for(payload)
    wrong_hash["payload_sha256"] = "G" * 64
    with pytest.raises(EnvelopeError, match="payload_sha256"):
        Envelope.from_document(wrong_hash, payload)

    wrong_string = envelope().document_for(payload)
    wrong_string["run_id"] = 7
    with pytest.raises(EnvelopeError, match="must be strings"):
        Envelope.from_document(wrong_string, payload)

    wrong_integer = envelope().document_for(payload)
    wrong_integer["rank"] = True
    with pytest.raises(EnvelopeError, match="rank must be an integer"):
        Envelope.from_document(wrong_integer, payload)


def test_session_fence_rejects_stale_membership_before_advancing_sequence() -> None:
    active = SessionFence(
        run_id="a" * 64,
        session_id="b" * 32,
        membership_epoch=8,
        world_size=4,
    )
    decoder = FrameDecoder(fence=active)

    with pytest.raises(EnvelopeError, match="session fence"):
        decoder.feed(encode_frame(frame()))

    assert decoder.expected_sequence == 0
    with pytest.raises(ProtocolError, match="poisoned"):
        decoder.feed(b"")


def test_session_fence_accepts_exact_active_identity() -> None:
    active = SessionFence(
        run_id="a" * 64,
        session_id="b" * 32,
        membership_epoch=7,
        world_size=4,
    )
    value = frame()

    assert FrameDecoder(fence=active).feed(encode_frame(value)) == (value,)


def test_duplicate_and_future_sequences_are_rejected() -> None:
    duplicate = FrameDecoder(expected_sequence=1)
    with pytest.raises(FrameSequenceError, match="expected sequence 1"):
        duplicate.feed(encode_frame(frame(sequence=0)))

    future = FrameDecoder(expected_sequence=1)
    with pytest.raises(FrameSequenceError, match="received 2"):
        future.feed(encode_frame(frame(sequence=2)))


def test_frame_constructor_rejects_invalid_runtime_types() -> None:
    with pytest.raises(TypeError, match="message_type"):
        Frame(message_type=1, sequence=0, envelope=envelope())  # type: ignore[arg-type]
    with pytest.raises(FrameSequenceError, match="uint64"):
        frame(sequence=-1)
    with pytest.raises(ProtocolError, match="flags=0"):
        Frame(
            message_type=MessageType.HELLO,
            sequence=0,
            envelope=envelope(),
            flags=1,
        )
    with pytest.raises(TypeError, match="exact bytes"):
        Frame(
            message_type=MessageType.HELLO,
            sequence=0,
            envelope=envelope(),
            payload=bytearray(),  # type: ignore[arg-type]
        )


def test_payload_and_metadata_limits_are_enforced_by_encoder() -> None:
    payload_limits = FrameLimits(max_payload_bytes=4)
    with pytest.raises(FrameLimitError, match="payload"):
        encode_frame(frame(payload=b"12345"), payload_limits)

    metadata_limits = FrameLimits(max_metadata_bytes=4)
    with pytest.raises(FrameLimitError, match="metadata"):
        encode_frame(frame(), metadata_limits)

    encoded_length = len(encode_frame(frame()))
    total_limits = FrameLimits(
        max_frame_bytes=encoded_length - 1,
        max_buffer_bytes=encoded_length,
        max_session_bytes=encoded_length,
    )
    with pytest.raises(FrameLimitError, match="frame exceeds"):
        encode_frame(frame(), total_limits)


def test_metadata_budget_accepts_exact_cap_and_rejects_cap_plus_one() -> None:
    exact = frame(payload=b"x" * 32, step=9)
    cap_plus_one = frame(payload=b"x" * 32, step=10)
    metadata_cap = len(encoded_metadata(exact))
    assert len(encoded_metadata(cap_plus_one)) == metadata_cap + 1
    limits = FrameLimits(max_metadata_bytes=metadata_cap)

    encoded = encode_frame(exact, limits)
    assert FrameDecoder(limits=limits).feed(encoded) == (exact,)

    with pytest.raises(FrameLimitError, match="metadata exceeds"):
        encode_frame(cap_plus_one, limits)
    with pytest.raises(FrameLimitError, match="declared metadata"):
        FrameDecoder(limits=limits).feed(encode_frame(cap_plus_one))


def test_payload_budget_accepts_exact_cap_and_rejects_cap_plus_one() -> None:
    payload_cap = 32
    exact = frame(payload=b"x" * payload_cap)
    cap_plus_one = frame(payload=b"x" * (payload_cap + 1))
    limits = FrameLimits(max_payload_bytes=payload_cap)

    encoded = encode_frame(exact, limits)
    assert FrameDecoder(limits=limits).feed(encoded) == (exact,)

    with pytest.raises(FrameLimitError, match="payload exceeds"):
        encode_frame(cap_plus_one, limits)
    with pytest.raises(FrameLimitError, match="declared payload"):
        FrameDecoder(limits=limits).feed(encode_frame(cap_plus_one))


def test_frame_budget_accepts_exact_cap_and_rejects_cap_plus_one() -> None:
    exact = frame(payload=b"x" * 32)
    cap_plus_one = frame(payload=b"x" * 33)
    exact_encoded = encode_frame(exact)
    cap_plus_one_encoded = encode_frame(cap_plus_one)
    frame_cap = len(exact_encoded)
    assert len(cap_plus_one_encoded) == frame_cap + 1
    limits = FrameLimits(max_frame_bytes=frame_cap)

    assert encode_frame(exact, limits) == exact_encoded
    assert FrameDecoder(limits=limits).feed(exact_encoded) == (exact,)

    with pytest.raises(FrameLimitError, match="frame exceeds"):
        encode_frame(cap_plus_one, limits)
    with pytest.raises(FrameLimitError, match="declared frame"):
        FrameDecoder(limits=limits).feed(cap_plus_one_encoded)


def test_declared_cap_plus_one_is_rejected_from_header() -> None:
    encoded = bytearray(encode_frame(frame()))
    # payload_length starts after magic/version/type/flags/metadata_length.
    struct.pack_into(">I", encoded, 12, 32_769)
    decoder = FrameDecoder()

    with pytest.raises(FrameLimitError, match="declared payload"):
        decoder.feed(bytes(encoded[:HEADER_BYTES]))


def test_buffer_budget_accepts_exact_cap_and_rejects_cap_plus_one() -> None:
    value = frame(payload=b"buffer-boundary")
    encoded = encode_frame(value)
    buffer_cap = len(encoded)
    limits = FrameLimits(
        max_frame_bytes=buffer_cap,
        max_buffer_bytes=buffer_cap,
        max_session_bytes=buffer_cap + 1,
    )

    accepted = FrameDecoder(limits=limits)
    assert accepted.feed(encoded) == (value,)
    assert accepted.buffered_bytes == 0

    rejected = FrameDecoder(limits=limits)
    with pytest.raises(FrameLimitError, match="buffer"):
        rejected.feed(encoded + b"x")
    assert rejected.session_bytes == 0


def test_session_budget_accepts_exact_cap_and_rejects_cap_plus_one() -> None:
    value = frame(payload=b"session-boundary")
    encoded = encode_frame(value)
    session_cap = len(encoded)
    limits = FrameLimits(
        max_frame_bytes=session_cap,
        max_buffer_bytes=session_cap,
        max_session_bytes=session_cap,
    )
    decoder = FrameDecoder(limits=limits)

    assert decoder.feed(encoded) == (value,)
    assert decoder.session_bytes == session_cap
    with pytest.raises(FrameLimitError, match="session"):
        decoder.feed(b"x")
    assert decoder.session_bytes == session_cap


def test_decoder_rejects_invalid_initial_sequence_and_fragment_type() -> None:
    with pytest.raises(FrameSequenceError, match="uint64"):
        FrameDecoder(expected_sequence=-1)
    with pytest.raises(TypeError, match="exact bytes"):
        FrameDecoder().feed(bytearray())  # type: ignore[arg-type]


def test_frame_count_budget_accepts_exact_cap_and_rejects_cap_plus_one() -> None:
    frame_cap = 3
    limits = FrameLimits(max_frames=frame_cap)
    decoder = FrameDecoder(limits=limits)
    accepted = tuple(frame(sequence=sequence) for sequence in range(frame_cap))

    for value in accepted:
        assert decoder.feed(encode_frame(value)) == (value,)
    assert decoder.frames_seen == frame_cap

    with pytest.raises(FrameLimitError, match="max_frames"):
        decoder.feed(encode_frame(frame(sequence=frame_cap)))
    assert decoder.frames_seen == frame_cap


@pytest.mark.parametrize(
    ("offset", "replacement", "message"),
    [
        (0, ord("X"), "magic"),
        (4, 99, "version"),
        (5, 255, "message type"),
        (6, 1, "flags"),
    ],
)
def test_header_tampering_is_rejected(offset: int, replacement: int, message: str) -> None:
    encoded = bytearray(encode_frame(frame()))
    encoded[offset] = replacement

    with pytest.raises(ProtocolError, match=message):
        FrameDecoder().feed(bytes(encoded))


def test_declared_metadata_and_total_frame_caps_are_checked_from_header() -> None:
    metadata_cap = FrameLimits(
        max_frame_bytes=128,
        max_metadata_bytes=16,
        max_payload_bytes=32,
        max_buffer_bytes=128,
        max_session_bytes=128,
    )
    header = struct.pack(">4sBBHIIQ", b"SLF1", 1, 1, 0, 17, 0, 0) + b"\0\0\0\0"
    with pytest.raises(FrameLimitError, match="declared metadata"):
        FrameDecoder(limits=metadata_cap).feed(header)

    total_cap = FrameLimits(
        max_frame_bytes=HEADER_BYTES + 20,
        max_metadata_bytes=16,
        max_payload_bytes=16,
        max_buffer_bytes=HEADER_BYTES + 20,
        max_session_bytes=HEADER_BYTES + 20,
    )
    header = struct.pack(">4sBBHIIQ", b"SLF1", 1, 1, 0, 16, 16, 0) + b"\0\0\0\0"
    with pytest.raises(FrameLimitError, match="declared frame"):
        FrameDecoder(limits=total_cap).feed(header)


def test_checksum_rejects_payload_bit_flip() -> None:
    encoded = bytearray(encode_frame(frame(payload=b"abcdef")))
    encoded[-1] ^= 1

    with pytest.raises(FrameIntegrityError, match="CRC-32C"):
        FrameDecoder().feed(bytes(encoded))


def test_payload_sha_rejects_rewritten_payload_even_with_valid_crc() -> None:
    original = frame(payload=b"abcdef")
    metadata = encode_canonical_json(original.envelope.document_for(original.payload))
    payload = b"abcdeg"
    prefix = struct.pack(
        ">4sBBHIIQ",
        b"SLF1",
        1,
        int(original.message_type),
        0,
        len(metadata),
        len(payload),
        0,
    )
    encoded = prefix + struct.pack(">I", crc32c(prefix + metadata + payload)) + metadata + payload

    with pytest.raises(FrameIntegrityError, match="SHA-256"):
        FrameDecoder().feed(encoded)


def test_closed_envelope_rejects_unknown_field() -> None:
    original = frame(payload=b"")
    document = original.envelope.document_for(b"")
    document["unexpected"] = True
    metadata = encode_canonical_json(document)
    prefix = struct.pack(
        ">4sBBHIIQ",
        b"SLF1",
        1,
        int(original.message_type),
        0,
        len(metadata),
        0,
        0,
    )
    encoded = prefix + struct.pack(">I", crc32c(prefix + metadata)) + metadata

    with pytest.raises(EnvelopeError, match="closed envelope"):
        FrameDecoder().feed(encoded)


def test_noncanonical_metadata_is_rejected() -> None:
    original = frame(payload=b"")
    canonical = encode_canonical_json(original.envelope.document_for(b""))
    # Canonical objects have no insignificant whitespace.
    metadata = canonical.replace(b"{", b"{ ", 1)
    prefix = struct.pack(
        ">4sBBHIIQ",
        b"SLF1",
        1,
        int(original.message_type),
        0,
        len(metadata),
        0,
        0,
    )
    encoded = prefix + struct.pack(">I", crc32c(prefix + metadata)) + metadata

    with pytest.raises(ValueError, match="canonical"):
        FrameDecoder().feed(encoded)


def test_finish_rejects_every_truncation_class() -> None:
    encoded = encode_frame(frame(payload=b"abcdef"))
    for length in (1, HEADER_BYTES - 1, HEADER_BYTES, len(encoded) - 1):
        decoder = FrameDecoder()
        assert decoder.feed(encoded[:length]) == ()
        with pytest.raises(FrameIntegrityError, match="truncated"):
            decoder.finish()


def test_finish_rejects_a_previously_poisoned_decoder() -> None:
    decoder = FrameDecoder()
    with pytest.raises(FrameIntegrityError, match="magic"):
        decoder.feed(b"x" * HEADER_BYTES)
    with pytest.raises(ProtocolError, match="poisoned"):
        decoder.finish()


def test_uint64_sequence_exhaustion_fails_closed() -> None:
    maximum = (1 << 64) - 1
    value = frame(sequence=maximum)
    decoder = FrameDecoder(expected_sequence=maximum)

    with pytest.raises(FrameSequenceError, match="exhausted"):
        decoder.feed(encode_frame(value))


def test_payload_binding_matches_sha256() -> None:
    payload = b"bounded-gradient-chunk"
    document = envelope().document_for(payload)

    assert document["payload_nbytes"] == len(payload)
    assert document["payload_sha256"] == hashlib.sha256(payload).hexdigest()
