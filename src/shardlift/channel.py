"""Connection-bound semantic channels over ShardLift's framed Unix transport."""

from __future__ import annotations

from types import TracebackType

from shardlift.messages import (
    ControlKind,
    ControlMessage,
    TensorChunkMessage,
    TensorRole,
    decode_control_message,
    decode_tensor_message,
    encode_control_message,
    encode_tensor_message,
)
from shardlift.protocol import Envelope, Frame, MessageType
from shardlift.transport import PeerCredentials, UnixFrameTransport

_CONTROL_KIND_BY_TYPE: dict[MessageType, ControlKind] = {
    MessageType.HELLO: ControlKind.HELLO,
    MessageType.WELCOME: ControlKind.WELCOME,
    MessageType.STEP_PLAN: ControlKind.STEP_PLAN,
    MessageType.GRADIENT_READY: ControlKind.GRADIENT_READY,
    MessageType.GRADIENT_PULL: ControlKind.GRADIENT_PULL,
    MessageType.INSTALL_ACK: ControlKind.INSTALL_ACK,
    MessageType.STEP_READY: ControlKind.STEP_READY,
    MessageType.STEP_COMMIT: ControlKind.STEP_COMMIT,
    MessageType.STEP_COMMIT_ACK: ControlKind.STEP_COMMIT_ACK,
    MessageType.RESTORE_BEGIN: ControlKind.RESTORE_BEGIN,
    MessageType.RESTORE_ACK: ControlKind.RESTORE_ACK,
    MessageType.SHUTDOWN: ControlKind.SHUTDOWN,
    MessageType.ERROR: ControlKind.ERROR,
}

_TENSOR_ROLES_BY_TYPE: dict[MessageType, frozenset[TensorRole]] = {
    MessageType.GRADIENT_CHUNK: frozenset({TensorRole.GRADIENT}),
    MessageType.OWNER_UPDATE: frozenset(
        {
            TensorRole.PARAMETER,
            TensorRole.FIRST_MOMENT,
            TensorRole.SECOND_MOMENT,
        }
    ),
    MessageType.INSTALL_CHUNK: frozenset({TensorRole.PARAMETER}),
    MessageType.RESTORE_CHUNK: frozenset(
        {
            TensorRole.PARAMETER,
            TensorRole.FIRST_MOMENT,
            TensorRole.SECOND_MOMENT,
        }
    ),
}


class ChannelError(ValueError):
    """Base class for a local channel contract violation."""


class ChannelMappingError(ChannelError):
    """An outer message type is incompatible with its semantic payload."""


class ChannelReceiveError(ChannelError):
    """A received frame violates the connection or expected-message identity."""


def _control_kind(message_type: MessageType) -> ControlKind:
    if not isinstance(message_type, MessageType):
        raise TypeError("message_type must be MessageType")
    try:
        return _CONTROL_KIND_BY_TYPE[message_type]
    except KeyError as error:
        raise ChannelMappingError("message_type does not carry a control payload") from error


def _tensor_roles(message_type: MessageType) -> frozenset[TensorRole]:
    if not isinstance(message_type, MessageType):
        raise TypeError("message_type must be MessageType")
    try:
        return _TENSOR_ROLES_BY_TYPE[message_type]
    except KeyError as error:
        raise ChannelMappingError("message_type does not carry a tensor payload") from error


class PeerChannel:
    """One exact worker connection with semantic framing and outbound sequencing."""

    __slots__ = (
        "_first_received_envelope",
        "_membership_epoch",
        "_next_send_sequence",
        "_rank",
        "_run_id",
        "_session_id",
        "_transport",
        "_worker_id",
        "_world_size",
    )

    def __init__(
        self,
        transport: UnixFrameTransport,
        *,
        run_id: str,
        session_id: str,
        membership_epoch: int,
        world_size: int,
        rank: int,
    ) -> None:
        worker_id = f"worker-{rank:03d}" if isinstance(rank, int) else ""
        # Envelope is the single source of truth for all connection-identity bounds.
        Envelope(
            run_id=run_id,
            session_id=session_id,
            membership_epoch=membership_epoch,
            worker_id=worker_id,
            rank=rank,
            world_size=world_size,
            step=0,
        )
        self._transport = transport
        self._first_received_envelope: Envelope | None = None
        self._run_id = run_id
        self._session_id = session_id
        self._membership_epoch = membership_epoch
        self._world_size = world_size
        self._rank = rank
        self._worker_id = worker_id
        self._next_send_sequence = 0

    @property
    def peer(self) -> PeerCredentials:
        """Return the credentials verified by the underlying Unix transport."""
        return self._transport.peer

    @property
    def sent_frame_bytes(self) -> int:
        """Return exact encoded frame bytes written by this connection."""
        return self._transport.sent_frame_bytes

    @property
    def received_frame_bytes(self) -> int:
        """Return exact frame-stream bytes read by this connection."""
        return self._transport.received_frame_bytes

    @property
    def closed(self) -> bool:
        """Return whether the underlying connection is closed."""
        return self._transport.closed

    @property
    def first_received_envelope(self) -> Envelope | None:
        """Return the first identity-fenced inbound envelope, if one was accepted."""

        return self._first_received_envelope

    def _envelope(self, *, step: int) -> Envelope:
        return Envelope(
            run_id=self._run_id,
            session_id=self._session_id,
            membership_epoch=self._membership_epoch,
            worker_id=self._worker_id,
            rank=self._rank,
            world_size=self._world_size,
            step=step,
        )

    def _send(
        self,
        message_type: MessageType,
        payload: bytes,
        *,
        step: int,
        timeout_seconds: float | None,
    ) -> None:
        frame = Frame(
            message_type=message_type,
            sequence=self._next_send_sequence,
            envelope=self._envelope(step=step),
            payload=payload,
        )
        self._transport.send_frame(frame, timeout_seconds=timeout_seconds)
        self._next_send_sequence += 1

    def send_control(
        self,
        message_type: MessageType,
        message: ControlMessage,
        *,
        step: int,
        timeout_seconds: float | None = None,
    ) -> None:
        """Validate, encode, and send one exactly mapped control payload."""
        expected_kind = _control_kind(message_type)
        if not isinstance(message, ControlMessage):
            raise TypeError("message must be ControlMessage")
        if message.kind is not expected_kind:
            raise ChannelMappingError(
                f"{message_type.name} requires {expected_kind.value} control payload"
            )
        payload = encode_control_message(message)
        self._send(
            message_type,
            payload,
            step=step,
            timeout_seconds=timeout_seconds,
        )

    def send_tensor(
        self,
        message_type: MessageType,
        message: TensorChunkMessage,
        *,
        step: int,
        timeout_seconds: float | None = None,
    ) -> None:
        """Validate, encode, and send one exactly mapped tensor payload."""
        allowed_roles = _tensor_roles(message_type)
        if not isinstance(message, TensorChunkMessage):
            raise TypeError("message must be TensorChunkMessage")
        if message.role not in allowed_roles:
            raise ChannelMappingError(
                f"{message_type.name} does not permit tensor role {message.role.value}"
            )
        if message.global_step != step:
            raise ChannelMappingError("tensor global_step does not match envelope step")
        payload = encode_tensor_message(message)
        self._send(
            message_type,
            payload,
            step=step,
            timeout_seconds=timeout_seconds,
        )

    def _validate_received_frame(
        self,
        frame: Frame,
        *,
        message_type: MessageType,
        envelope: Envelope,
    ) -> None:
        if not isinstance(frame, Frame):
            raise ChannelReceiveError("transport returned a non-Frame value")
        if frame.envelope != envelope:
            raise ChannelReceiveError("frame envelope does not match the exact peer connection")
        if frame.message_type is not message_type:
            raise ChannelReceiveError(
                f"expected outer message type {message_type.name}, received {frame.message_type.name}"
            )
        if self._first_received_envelope is None:
            self._first_received_envelope = frame.envelope

    def _received_failure(self, error: Exception) -> ChannelReceiveError:
        self.close()
        if isinstance(error, ChannelReceiveError):
            return error
        return ChannelReceiveError("received semantic payload is invalid")

    def recv_control(
        self,
        message_type: MessageType,
        *,
        step: int,
        timeout_seconds: float | None = None,
    ) -> ControlMessage:
        """Receive one exact outer/inner control mapping for the declared step."""
        expected_kind = _control_kind(message_type)
        expected_envelope = self._envelope(step=step)
        frame = self._transport.recv_frame(timeout_seconds=timeout_seconds)
        try:
            self._validate_received_frame(
                frame,
                message_type=message_type,
                envelope=expected_envelope,
            )
            message = decode_control_message(frame.payload)
            if message.kind is not expected_kind:
                raise ChannelReceiveError(
                    f"{message_type.name} carried {message.kind.value} control payload"
                )
            return message
        except Exception as error:
            failure = self._received_failure(error)
            if failure is error:
                raise
            raise failure from error

    def recv_tensor(
        self,
        message_type: MessageType,
        *,
        expected_role: TensorRole,
        step: int,
        timeout_seconds: float | None = None,
    ) -> TensorChunkMessage:
        """Receive one exact outer/role tensor mapping for the declared step."""
        allowed_roles = _tensor_roles(message_type)
        if not isinstance(expected_role, TensorRole):
            raise TypeError("expected_role must be TensorRole")
        if expected_role not in allowed_roles:
            raise ChannelMappingError(
                f"{message_type.name} does not permit expected role {expected_role.value}"
            )
        expected_envelope = self._envelope(step=step)
        frame = self._transport.recv_frame(timeout_seconds=timeout_seconds)
        try:
            self._validate_received_frame(
                frame,
                message_type=message_type,
                envelope=expected_envelope,
            )
            message = decode_tensor_message(frame.payload)
            if message.role is not expected_role:
                raise ChannelReceiveError(
                    f"expected tensor role {expected_role.value}, received {message.role.value}"
                )
            if message.global_step != step:
                raise ChannelReceiveError("tensor global_step does not match envelope step")
            return message
        except Exception as error:
            failure = self._received_failure(error)
            if failure is error:
                raise
            raise failure from error

    def close(self) -> None:
        """Idempotently close the underlying owned transport."""
        self._transport.close()

    def __enter__(self) -> PeerChannel:
        if self.closed:
            raise ChannelError("channel is closed")
        return self

    def __exit__(
        self,
        exception_type: type[BaseException] | None,
        exception: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()


__all__ = [
    "ChannelError",
    "ChannelMappingError",
    "ChannelReceiveError",
    "PeerChannel",
]
