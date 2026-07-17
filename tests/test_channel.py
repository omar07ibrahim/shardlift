from __future__ import annotations

import os
import socket
from collections.abc import Iterator
from dataclasses import dataclass
from typing import cast

import pytest

from shardlift.canonical import JSONValue
from shardlift.channel import (
    ChannelError,
    ChannelMappingError,
    ChannelReceiveError,
    PeerChannel,
)
from shardlift.messages import (
    ControlKind,
    ControlMessage,
    MessagePayloadError,
    TensorChunkMessage,
    TensorRole,
    encode_control_message,
    encode_tensor_message,
    step_cursor_sha256,
    step_sample_ids_sha256,
)
from shardlift.protocol import Envelope, Frame, MessageType
from shardlift.transport import (
    PeerCredentials,
    TransportTimeoutError,
    UnixFrameTransport,
)

RUN_ID = "a" * 64
SESSION_ID = "b" * 32
MEMBERSHIP_EPOCH = 7
WORLD_SIZE = 4
RANK = 1
STEP = 3
DIGEST = "c" * 64


@dataclass(frozen=True, slots=True)
class ChannelPair:
    left: PeerChannel
    right: PeerChannel
    left_transport: UnixFrameTransport
    right_transport: UnixFrameTransport


def make_channel(transport: UnixFrameTransport, **overrides: object) -> PeerChannel:
    arguments: dict[str, object] = {
        "run_id": RUN_ID,
        "session_id": SESSION_ID,
        "membership_epoch": MEMBERSHIP_EPOCH,
        "world_size": WORLD_SIZE,
        "rank": RANK,
    }
    arguments.update(overrides)
    return PeerChannel(transport, **arguments)  # type: ignore[arg-type]


@pytest.fixture
def channels() -> Iterator[ChannelPair]:
    left_socket, right_socket = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    expected_pid = os.getpid()
    expected_uid = os.geteuid()
    expected_gid = os.getegid()
    try:
        left_transport = UnixFrameTransport.from_connected_socket(
            left_socket,
            expected_peer_pid=expected_pid,
            expected_peer_uid=expected_uid,
            expected_peer_gid=expected_gid,
        )
        right_transport = UnixFrameTransport.from_connected_socket(
            right_socket,
            expected_peer_pid=expected_pid,
            expected_peer_uid=expected_uid,
            expected_peer_gid=expected_gid,
        )
    except Exception:
        left_socket.close()
        right_socket.close()
        raise

    pair = ChannelPair(
        make_channel(left_transport),
        make_channel(right_transport),
        left_transport,
        right_transport,
    )
    try:
        yield pair
    finally:
        pair.left.close()
        pair.right.close()


def control_message(kind: ControlKind) -> ControlMessage:
    sample_ids = tuple(range(96))
    sample_id_values: list[JSONValue] = [sample_id for sample_id in sample_ids]
    bodies: dict[ControlKind, dict[str, JSONValue]] = {
        ControlKind.HELLO: {
            "model_schema_sha256": DIGEST,
            "pid": os.getpid(),
            "uid": os.geteuid(),
        },
        ControlKind.WELCOME: {
            "model_schema_sha256": DIGEST,
            "rank": RANK,
            "state_root": DIGEST,
            "world_size": WORLD_SIZE,
        },
        ControlKind.STEP_PLAN: {
            "cursor": {"batch": 2, "epoch": 1},
            "cursor_sha256": step_cursor_sha256(epoch=1, batch=2),
            "ledger_sha256": DIGEST,
            "model_root": DIGEST,
            "next_cursor": {"batch": 3, "epoch": 1},
            "next_cursor_sha256": step_cursor_sha256(epoch=1, batch=3),
            "sample_ids": sample_id_values,
            "sample_ids_sha256": step_sample_ids_sha256(sample_ids),
            "slot_indices": [1, 5, 9],
        },
        ControlKind.GRADIENT_READY: {
            "model_root": DIGEST,
            "sample_ids_sha256": DIGEST,
            "slot_indices": [1, 5, 9],
        },
        ControlKind.GRADIENT_PULL: {
            "chunk_id": DIGEST,
            "chunk_ordinal": 7,
            "slot_index": 5,
        },
        ControlKind.INSTALL_ACK: {
            "chunk_id": DIGEST,
            "parameter_sha256": DIGEST,
        },
        ControlKind.STEP_READY: {
            "model_root": DIGEST,
            "owner_state_root": DIGEST,
        },
        ControlKind.STEP_COMMIT: {
            "model_root": DIGEST,
            "next_cursor_sha256": DIGEST,
            "optimizer_root": DIGEST,
            "state_root": DIGEST,
        },
        ControlKind.STEP_COMMIT_ACK: {"state_root": DIGEST},
        ControlKind.RESTORE_BEGIN: {
            "global_step": STEP,
            "logical_root": DIGEST,
            "model_root": DIGEST,
            "next_cursor": {"batch": 3, "epoch": 1},
            "next_cursor_sha256": step_cursor_sha256(epoch=1, batch=3),
            "optimizer_root": DIGEST,
            "owner_root": DIGEST,
            "rank": RANK,
            "source_commit_sha256": DIGEST,
            "source_generation": 2,
            "source_manifest_sha256": DIGEST,
            "training_root": DIGEST,
            "world_size": WORLD_SIZE,
        },
        ControlKind.RESTORE_ACK: {
            "global_step": STEP,
            "logical_root": DIGEST,
            "model_root": DIGEST,
            "owner_root": DIGEST,
            "source_commit_sha256": DIGEST,
            "source_generation": 2,
            "source_manifest_sha256": DIGEST,
        },
        ControlKind.ERROR: {"code": "invalid_step", "message": "step rejected"},
        ControlKind.SHUTDOWN: {"reason": "test complete"},
    }
    return ControlMessage(kind, bodies[kind])


def tensor_message(role: TensorRole, *, step: int = STEP) -> TensorChunkMessage:
    return TensorChunkMessage(
        role=role,
        chunk_id=DIGEST,
        chunk_ordinal=7,
        global_step=step,
        element_count=4,
        tensor=b"\0\0\x80?" * 4,
        slot_index=5 if role is TensorRole.GRADIENT else None,
    )


def exact_envelope(*, step: int = STEP, **overrides: object) -> Envelope:
    arguments: dict[str, object] = {
        "run_id": RUN_ID,
        "session_id": SESSION_ID,
        "membership_epoch": MEMBERSHIP_EPOCH,
        "worker_id": f"worker-{RANK:03d}",
        "rank": RANK,
        "world_size": WORLD_SIZE,
        "step": step,
    }
    arguments.update(overrides)
    return Envelope(**arguments)  # type: ignore[arg-type]


CONTROL_MAPPINGS = [
    (MessageType.HELLO, ControlKind.HELLO),
    (MessageType.WELCOME, ControlKind.WELCOME),
    (MessageType.STEP_PLAN, ControlKind.STEP_PLAN),
    (MessageType.GRADIENT_READY, ControlKind.GRADIENT_READY),
    (MessageType.GRADIENT_PULL, ControlKind.GRADIENT_PULL),
    (MessageType.INSTALL_ACK, ControlKind.INSTALL_ACK),
    (MessageType.STEP_READY, ControlKind.STEP_READY),
    (MessageType.STEP_COMMIT, ControlKind.STEP_COMMIT),
    (MessageType.STEP_COMMIT_ACK, ControlKind.STEP_COMMIT_ACK),
    (MessageType.RESTORE_BEGIN, ControlKind.RESTORE_BEGIN),
    (MessageType.RESTORE_ACK, ControlKind.RESTORE_ACK),
    (MessageType.SHUTDOWN, ControlKind.SHUTDOWN),
    (MessageType.ERROR, ControlKind.ERROR),
]


@pytest.mark.parametrize(("message_type", "kind"), CONTROL_MAPPINGS)
def test_every_control_mapping_round_trips_over_real_socketpair(
    channels: ChannelPair,
    message_type: MessageType,
    kind: ControlKind,
) -> None:
    message = control_message(kind)

    channels.left.send_control(message_type, message, step=STEP)

    assert channels.right.recv_control(message_type, step=STEP) == message


@pytest.mark.parametrize(
    ("message_type", "role"),
    [
        (MessageType.GRADIENT_CHUNK, TensorRole.GRADIENT),
        (MessageType.OWNER_UPDATE, TensorRole.PARAMETER),
        (MessageType.OWNER_UPDATE, TensorRole.FIRST_MOMENT),
        (MessageType.OWNER_UPDATE, TensorRole.SECOND_MOMENT),
        (MessageType.INSTALL_CHUNK, TensorRole.PARAMETER),
        (MessageType.RESTORE_CHUNK, TensorRole.PARAMETER),
        (MessageType.RESTORE_CHUNK, TensorRole.FIRST_MOMENT),
        (MessageType.RESTORE_CHUNK, TensorRole.SECOND_MOMENT),
    ],
)
def test_every_tensor_mapping_round_trips_over_real_socketpair(
    channels: ChannelPair,
    message_type: MessageType,
    role: TensorRole,
) -> None:
    message = tensor_message(role)

    channels.left.send_tensor(message_type, message, step=STEP)

    assert channels.right.recv_tensor(message_type, expected_role=role, step=STEP) == message


def test_channel_exposes_verified_peer_and_exact_byte_counters(channels: ChannelPair) -> None:
    message = control_message(ControlKind.HELLO)
    assert channels.left.peer.pid == os.getpid()
    assert channels.left.sent_frame_bytes == 0
    assert channels.right.received_frame_bytes == 0
    assert channels.right.first_received_envelope is None

    channels.left.send_control(MessageType.HELLO, message, step=STEP)
    assert channels.left.sent_frame_bytes > 0
    assert channels.right.recv_control(MessageType.HELLO, step=STEP) == message
    assert channels.right.received_frame_bytes == channels.left.sent_frame_bytes
    assert channels.right.first_received_envelope == exact_envelope()


@pytest.mark.parametrize(
    "overrides",
    [
        {"run_id": "d" * 64},
        {"session_id": "e" * 32},
        {"membership_epoch": MEMBERSHIP_EPOCH + 1},
        {"world_size": 3},
        {"rank": 2},
    ],
)
def test_received_frame_must_match_exact_connection_identity(
    channels: ChannelPair,
    overrides: dict[str, object],
) -> None:
    sender = make_channel(channels.left_transport, **overrides)
    sender.send_control(MessageType.HELLO, control_message(ControlKind.HELLO), step=STEP)

    with pytest.raises(ChannelReceiveError, match="exact peer connection"):
        channels.right.recv_control(MessageType.HELLO, step=STEP)

    assert channels.right.closed


def test_received_frame_must_match_expected_step(channels: ChannelPair) -> None:
    channels.left.send_control(
        MessageType.HELLO,
        control_message(ControlKind.HELLO),
        step=STEP + 1,
    )

    with pytest.raises(ChannelReceiveError, match="exact peer connection"):
        channels.right.recv_control(MessageType.HELLO, step=STEP)

    assert channels.right.closed


def test_received_outer_control_type_mismatch_closes_channel(channels: ChannelPair) -> None:
    channels.left.send_control(MessageType.HELLO, control_message(ControlKind.HELLO), step=STEP)

    with pytest.raises(ChannelReceiveError, match="expected outer message type WELCOME"):
        channels.right.recv_control(MessageType.WELCOME, step=STEP)

    assert channels.right.closed


def test_received_inner_control_kind_mismatch_closes_channel(channels: ChannelPair) -> None:
    channels.left_transport.send_frame(
        Frame(
            message_type=MessageType.HELLO,
            sequence=0,
            envelope=exact_envelope(),
            payload=encode_control_message(control_message(ControlKind.WELCOME)),
        )
    )

    with pytest.raises(ChannelReceiveError, match="HELLO carried welcome"):
        channels.right.recv_control(MessageType.HELLO, step=STEP)

    assert channels.right.closed


def test_malformed_received_control_payload_is_wrapped_and_closes(channels: ChannelPair) -> None:
    channels.left_transport.send_frame(
        Frame(
            message_type=MessageType.HELLO,
            sequence=0,
            envelope=exact_envelope(),
            payload=b"{}",
        )
    )

    with pytest.raises(ChannelReceiveError, match="semantic payload") as captured:
        channels.right.recv_control(MessageType.HELLO, step=STEP)

    assert isinstance(captured.value.__cause__, (MessagePayloadError, ValueError))
    assert channels.right.closed


def test_received_tensor_role_mismatch_closes_channel(channels: ChannelPair) -> None:
    channels.left.send_tensor(
        MessageType.OWNER_UPDATE,
        tensor_message(TensorRole.FIRST_MOMENT),
        step=STEP,
    )

    with pytest.raises(ChannelReceiveError, match="expected tensor role parameter"):
        channels.right.recv_tensor(
            MessageType.OWNER_UPDATE,
            expected_role=TensorRole.PARAMETER,
            step=STEP,
        )

    assert channels.right.closed


def test_received_tensor_global_step_mismatch_closes_channel(channels: ChannelPair) -> None:
    message = tensor_message(TensorRole.GRADIENT, step=STEP + 1)
    channels.left_transport.send_frame(
        Frame(
            message_type=MessageType.GRADIENT_CHUNK,
            sequence=0,
            envelope=exact_envelope(),
            payload=encode_tensor_message(message),
        )
    )

    with pytest.raises(ChannelReceiveError, match="global_step"):
        channels.right.recv_tensor(
            MessageType.GRADIENT_CHUNK,
            expected_role=TensorRole.GRADIENT,
            step=STEP,
        )

    assert channels.right.closed


def test_local_control_mapping_and_encoding_errors_do_not_poison_sequence(
    channels: ChannelPair,
) -> None:
    hello = control_message(ControlKind.HELLO)
    with pytest.raises(ChannelMappingError, match="does not carry a control"):
        channels.left.send_control(MessageType.GRADIENT_CHUNK, hello, step=STEP)
    with pytest.raises(ChannelMappingError, match="requires welcome"):
        channels.left.send_control(MessageType.WELCOME, hello, step=STEP)
    with pytest.raises(TypeError, match="ControlMessage"):
        channels.left.send_control(MessageType.HELLO, "hello", step=STEP)  # type: ignore[arg-type]

    mutated = control_message(ControlKind.HELLO)
    mutated.body["pid"] = os.getpid() + 1
    with pytest.raises(MessagePayloadError, match="mutated"):
        channels.left.send_control(MessageType.HELLO, mutated, step=STEP)

    assert not channels.left.closed
    channels.left.send_control(MessageType.HELLO, hello, step=STEP)
    assert channels.right.recv_control(MessageType.HELLO, step=STEP) == hello


def test_local_tensor_mapping_step_and_type_errors_do_not_poison_sequence(
    channels: ChannelPair,
) -> None:
    gradient = tensor_message(TensorRole.GRADIENT)
    with pytest.raises(ChannelMappingError, match="does not carry a tensor"):
        channels.left.send_tensor(MessageType.HELLO, gradient, step=STEP)
    with pytest.raises(ChannelMappingError, match="does not permit"):
        channels.left.send_tensor(MessageType.INSTALL_CHUNK, gradient, step=STEP)
    with pytest.raises(ChannelMappingError, match="does not permit"):
        channels.left.send_tensor(MessageType.RESTORE_CHUNK, gradient, step=STEP)
    with pytest.raises(ChannelMappingError, match="global_step"):
        channels.left.send_tensor(MessageType.GRADIENT_CHUNK, gradient, step=STEP + 1)
    with pytest.raises(TypeError, match="TensorChunkMessage"):
        channels.left.send_tensor(
            MessageType.GRADIENT_CHUNK,
            b"gradient",  # type: ignore[arg-type]
            step=STEP,
        )

    assert not channels.left.closed
    channels.left.send_tensor(MessageType.GRADIENT_CHUNK, gradient, step=STEP)
    assert (
        channels.right.recv_tensor(
            MessageType.GRADIENT_CHUNK,
            expected_role=TensorRole.GRADIENT,
            step=STEP,
        )
        == gradient
    )


def test_local_receive_expectation_errors_do_not_consume_or_close(channels: ChannelPair) -> None:
    with pytest.raises(ChannelMappingError, match="does not carry a control"):
        channels.right.recv_control(MessageType.OWNER_UPDATE, step=STEP)
    with pytest.raises(ChannelMappingError, match="does not permit expected role"):
        channels.right.recv_tensor(
            MessageType.INSTALL_CHUNK,
            expected_role=TensorRole.GRADIENT,
            step=STEP,
        )
    with pytest.raises(TypeError, match="expected_role"):
        channels.right.recv_tensor(
            MessageType.OWNER_UPDATE,
            expected_role="parameter",  # type: ignore[arg-type]
            step=STEP,
        )

    message = control_message(ControlKind.HELLO)
    channels.left.send_control(MessageType.HELLO, message, step=STEP)
    assert channels.right.recv_control(MessageType.HELLO, step=STEP) == message
    assert not channels.right.closed


class FakeTransport:
    def __init__(self) -> None:
        self.peer = PeerCredentials(pid=os.getpid(), uid=os.geteuid(), gid=os.getegid())
        self.sent_frame_bytes = 17
        self.received_frame_bytes = 23
        self.closed = False
        self.close_count = 0
        self.fail_next_send = False
        self.sent_frames: list[Frame] = []

    def send_frame(self, frame: Frame, *, timeout_seconds: float | None = None) -> None:
        del timeout_seconds
        if self.fail_next_send:
            self.fail_next_send = False
            raise TransportTimeoutError("injected send timeout")
        self.sent_frames.append(frame)

    def recv_frame(self, *, timeout_seconds: float | None = None) -> Frame:
        del timeout_seconds
        raise TransportTimeoutError("injected receive timeout")

    def close(self) -> None:
        if not self.closed:
            self.closed = True
            self.close_count += 1


def fake_channel(fake: FakeTransport) -> PeerChannel:
    return make_channel(cast(UnixFrameTransport, fake))


def test_outbound_sequence_advances_only_after_successful_complete_send() -> None:
    fake = FakeTransport()
    fake.fail_next_send = True
    channel = fake_channel(fake)
    message = control_message(ControlKind.HELLO)

    with pytest.raises(TransportTimeoutError, match="send timeout"):
        channel.send_control(MessageType.HELLO, message, step=STEP)
    channel.send_control(MessageType.HELLO, message, step=STEP)
    channel.send_control(MessageType.HELLO, message, step=STEP)

    assert [frame.sequence for frame in fake.sent_frames] == [0, 1]


def test_receive_transport_timeout_propagates_without_channel_poisoning() -> None:
    fake = FakeTransport()
    channel = fake_channel(fake)

    with pytest.raises(TransportTimeoutError, match="receive timeout"):
        channel.recv_control(MessageType.HELLO, step=STEP)

    assert not channel.closed
    assert fake.close_count == 0


def test_properties_close_and_context_manager_delegate_idempotently() -> None:
    fake = FakeTransport()
    channel = fake_channel(fake)
    assert channel.peer == fake.peer
    assert channel.sent_frame_bytes == 17
    assert channel.received_frame_bytes == 23

    with channel as entered:
        assert entered is channel
        assert not entered.closed

    channel.close()
    assert channel.closed
    assert fake.close_count == 1
    with pytest.raises(ChannelError, match="closed"):
        channel.__enter__()


def test_constructor_rejects_invalid_identity_without_closing_transport() -> None:
    fake = FakeTransport()

    with pytest.raises(ValueError, match="rank"):
        make_channel(cast(UnixFrameTransport, fake), rank=WORLD_SIZE)

    assert not fake.closed


def test_message_type_runtime_types_are_rejected_locally(channels: ChannelPair) -> None:
    with pytest.raises(TypeError, match="MessageType"):
        channels.left.send_control(1, control_message(ControlKind.HELLO), step=STEP)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="MessageType"):
        channels.left.send_tensor(
            5,  # type: ignore[arg-type]
            tensor_message(TensorRole.GRADIENT),
            step=STEP,
        )

    assert not channels.left.closed
