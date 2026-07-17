"""Bounded, fenced framing for ShardLift's local Unix-socket protocol."""

from __future__ import annotations

import hashlib
import hmac
import re
import struct
from dataclasses import dataclass
from enum import IntEnum

from shardlift.canonical import JSONValue, decode_canonical_json, encode_canonical_json

MAGIC = b"SLF1"
PROTOCOL_VERSION = 1
_HEADER_WITHOUT_CRC = struct.Struct(">4sBBHIIQ")
_CRC = struct.Struct(">I")
HEADER_BYTES = _HEADER_WITHOUT_CRC.size + _CRC.size
_HEX_32 = re.compile(r"[0-9a-f]{32}\Z")
_HEX_64 = re.compile(r"[0-9a-f]{64}\Z")
_WORKER_ID = re.compile(r"worker-([0-9]{3})\Z")
_MAX_U64 = (1 << 64) - 1


class ProtocolError(ValueError):
    """Base class for a rejected protocol stream."""


class FrameLimitError(ProtocolError):
    """A declared or observed framing budget was exceeded."""


class FrameIntegrityError(ProtocolError):
    """Frame bytes do not match their integrity metadata."""


class FrameSequenceError(ProtocolError):
    """A frame does not carry the next required sequence number."""


class EnvelopeError(ProtocolError):
    """Canonical frame metadata violates the closed envelope schema."""


class MessageType(IntEnum):
    """Protocol v1 message identifiers."""

    HELLO = 1
    WELCOME = 2
    STEP_PLAN = 3
    GRADIENT_READY = 4
    GRADIENT_CHUNK = 5
    OWNER_UPDATE = 6
    INSTALL_CHUNK = 7
    STEP_COMMIT = 8
    CHECKPOINT_PREPARE = 9
    CHECKPOINT_COMMIT = 10
    SHUTDOWN = 11
    ERROR = 12
    GRADIENT_PULL = 13
    INSTALL_ACK = 14
    STEP_READY = 15
    STEP_COMMIT_ACK = 16
    RESTORE_BEGIN = 17
    RESTORE_CHUNK = 18
    RESTORE_ACK = 19


@dataclass(frozen=True, slots=True)
class FrameLimits:
    """Allocation, stream, and session limits for one decoder."""

    max_frame_bytes: int = 65_536
    max_metadata_bytes: int = 16_384
    max_payload_bytes: int = 32_768
    max_buffer_bytes: int = 131_072
    max_session_bytes: int = 64 * 1024 * 1024
    max_frames: int = 1_000_000

    def __post_init__(self) -> None:
        fields = (
            self.max_frame_bytes,
            self.max_metadata_bytes,
            self.max_payload_bytes,
            self.max_buffer_bytes,
            self.max_session_bytes,
            self.max_frames,
        )
        if any(type(value) is not int or value <= 0 for value in fields):
            raise ValueError("all frame limits must be positive integers")
        if self.max_frame_bytes < HEADER_BYTES:
            raise ValueError("max_frame_bytes cannot be smaller than the header")
        if self.max_buffer_bytes < self.max_frame_bytes:
            raise ValueError("max_buffer_bytes cannot be smaller than max_frame_bytes")
        if self.max_session_bytes < self.max_frame_bytes:
            raise ValueError("max_session_bytes cannot be smaller than max_frame_bytes")


DEFAULT_FRAME_LIMITS = FrameLimits()


@dataclass(frozen=True, slots=True)
class Envelope:
    """Closed common metadata carried by every v1 frame."""

    run_id: str
    session_id: str
    membership_epoch: int
    worker_id: str
    rank: int
    world_size: int
    step: int

    def __post_init__(self) -> None:
        if type(self.run_id) is not str or _HEX_64.fullmatch(self.run_id) is None:
            raise EnvelopeError("run_id must be 64 lowercase hexadecimal characters")
        if type(self.session_id) is not str or _HEX_32.fullmatch(self.session_id) is None:
            raise EnvelopeError("session_id must be 32 lowercase hexadecimal characters")
        for name, value in (
            ("membership_epoch", self.membership_epoch),
            ("rank", self.rank),
            ("world_size", self.world_size),
            ("step", self.step),
        ):
            if type(value) is not int:
                raise EnvelopeError(f"{name} must be an integer")
        if not 0 <= self.membership_epoch <= _MAX_U64:
            raise EnvelopeError("membership_epoch is outside uint64")
        if not 1 <= self.world_size <= 32:
            raise EnvelopeError("world_size must be in [1, 32]")
        if not 0 <= self.rank < self.world_size:
            raise EnvelopeError("rank must identify a member of world_size")
        if not 0 <= self.step <= _MAX_U64:
            raise EnvelopeError("step is outside uint64")
        if type(self.worker_id) is not str:
            raise EnvelopeError("worker_id must be worker-NNN for the declared rank")
        match = _WORKER_ID.fullmatch(self.worker_id)
        if match is None or int(match.group(1)) != self.rank:
            raise EnvelopeError("worker_id must be worker-NNN for the declared rank")

    def document_for(self, payload: bytes) -> dict[str, JSONValue]:
        """Return the exact canonical document binding this payload."""
        if type(payload) is not bytes:
            raise TypeError("payload must be exact bytes")
        return {
            "membership_epoch": self.membership_epoch,
            "payload_nbytes": len(payload),
            "payload_sha256": hashlib.sha256(payload).hexdigest(),
            "rank": self.rank,
            "run_id": self.run_id,
            "session_id": self.session_id,
            "step": self.step,
            "worker_id": self.worker_id,
            "world_size": self.world_size,
        }

    @classmethod
    def from_document(cls, document: JSONValue, payload: bytes) -> Envelope:
        """Validate and decode the exact closed envelope schema."""
        if type(document) is not dict:
            raise EnvelopeError("frame metadata must be a JSON object")
        expected = {
            "membership_epoch",
            "payload_nbytes",
            "payload_sha256",
            "rank",
            "run_id",
            "session_id",
            "step",
            "worker_id",
            "world_size",
        }
        if set(document) != expected:
            missing = sorted(expected - set(document))
            extra = sorted(set(document) - expected)
            raise EnvelopeError(f"closed envelope mismatch: missing={missing}, extra={extra}")

        payload_nbytes = document["payload_nbytes"]
        payload_sha256 = document["payload_sha256"]
        if type(payload_nbytes) is not int or payload_nbytes != len(payload):
            raise EnvelopeError("payload_nbytes does not match the frame payload")
        if type(payload_sha256) is not str or _HEX_64.fullmatch(payload_sha256) is None:
            raise EnvelopeError("payload_sha256 must be lowercase SHA-256 hexadecimal")
        actual_sha256 = hashlib.sha256(payload).hexdigest()
        if not hmac.compare_digest(payload_sha256, actual_sha256):
            raise FrameIntegrityError("payload SHA-256 mismatch")

        run_id = document["run_id"]
        session_id = document["session_id"]
        worker_id = document["worker_id"]
        if type(run_id) is not str or type(session_id) is not str or type(worker_id) is not str:
            raise EnvelopeError("run_id, session_id, and worker_id must be strings")

        integer_fields: dict[str, int] = {}
        for key in ("membership_epoch", "rank", "world_size", "step"):
            value = document[key]
            if type(value) is not int:
                raise EnvelopeError(f"{key} must be an integer")
            integer_fields[key] = value
        return cls(
            run_id=run_id,
            session_id=session_id,
            membership_epoch=integer_fields["membership_epoch"],
            worker_id=worker_id,
            rank=integer_fields["rank"],
            world_size=integer_fields["world_size"],
            step=integer_fields["step"],
        )


@dataclass(frozen=True, slots=True)
class SessionFence:
    """Expected immutable identity for all frames in one connection."""

    run_id: str
    session_id: str
    membership_epoch: int
    world_size: int

    def __post_init__(self) -> None:
        # Reuse Envelope's closed validation without creating another validator.
        Envelope(
            run_id=self.run_id,
            session_id=self.session_id,
            membership_epoch=self.membership_epoch,
            worker_id="worker-000",
            rank=0,
            world_size=self.world_size,
            step=0,
        )

    def validate(self, envelope: Envelope) -> None:
        """Reject frames replayed from another run, epoch, or membership."""
        observed = (
            envelope.run_id,
            envelope.session_id,
            envelope.membership_epoch,
            envelope.world_size,
        )
        expected = (self.run_id, self.session_id, self.membership_epoch, self.world_size)
        if observed != expected:
            raise EnvelopeError("frame does not match the active session fence")


@dataclass(frozen=True, slots=True)
class Frame:
    """One validated protocol frame."""

    message_type: MessageType
    sequence: int
    envelope: Envelope
    payload: bytes = b""
    flags: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.message_type, MessageType):
            raise TypeError("message_type must be MessageType")
        if type(self.sequence) is not int or not 0 <= self.sequence <= _MAX_U64:
            raise FrameSequenceError("sequence is outside uint64")
        if type(self.flags) is not int or self.flags != 0:
            raise ProtocolError("protocol v1 requires flags=0")
        if type(self.payload) is not bytes:
            raise TypeError("payload must be exact bytes")


def crc32c(data: bytes) -> int:
    """Compute Castagnoli CRC-32C without an optional native dependency."""
    crc = 0xFFFFFFFF
    for byte in data:
        crc ^= byte
        for _ in range(8):
            mask = -(crc & 1)
            crc = (crc >> 1) ^ (0x82F63B78 & mask)
    return (~crc) & 0xFFFFFFFF


def encode_frame(frame: Frame, limits: FrameLimits = DEFAULT_FRAME_LIMITS) -> bytes:
    """Encode one frame after enforcing all declared limits."""
    metadata = encode_canonical_json(frame.envelope.document_for(frame.payload))
    metadata_length = len(metadata)
    payload_length = len(frame.payload)
    if metadata_length > limits.max_metadata_bytes:
        raise FrameLimitError("metadata exceeds max_metadata_bytes")
    if payload_length > limits.max_payload_bytes:
        raise FrameLimitError("payload exceeds max_payload_bytes")
    total_length = HEADER_BYTES + metadata_length + payload_length
    if total_length > limits.max_frame_bytes:
        raise FrameLimitError("frame exceeds max_frame_bytes")
    prefix = _HEADER_WITHOUT_CRC.pack(
        MAGIC,
        PROTOCOL_VERSION,
        int(frame.message_type),
        frame.flags,
        metadata_length,
        payload_length,
        frame.sequence,
    )
    checksum = crc32c(prefix + metadata + frame.payload)
    return prefix + _CRC.pack(checksum) + metadata + frame.payload


class FrameDecoder:
    """Incrementally decode a strictly sequenced, bounded byte stream."""

    __slots__ = (
        "_buffer",
        "_expected_sequence",
        "_fence",
        "_frames_seen",
        "_limits",
        "_poisoned",
        "_session_bytes",
    )

    def __init__(
        self,
        *,
        limits: FrameLimits = DEFAULT_FRAME_LIMITS,
        expected_sequence: int = 0,
        fence: SessionFence | None = None,
    ) -> None:
        if type(expected_sequence) is not int or not 0 <= expected_sequence <= _MAX_U64:
            raise FrameSequenceError("expected_sequence is outside uint64")
        self._limits = limits
        self._expected_sequence = expected_sequence
        self._fence = fence
        self._buffer = bytearray()
        self._session_bytes = 0
        self._frames_seen = 0
        self._poisoned = False

    @property
    def expected_sequence(self) -> int:
        """Return the sequence required by the next complete frame."""
        return self._expected_sequence

    @property
    def buffered_bytes(self) -> int:
        """Return unconsumed stream bytes."""
        return len(self._buffer)

    @property
    def session_bytes(self) -> int:
        """Return exact application bytes accepted from the stream."""
        return self._session_bytes

    @property
    def frames_seen(self) -> int:
        """Return the count of completely validated frames."""
        return self._frames_seen

    def feed(self, data: bytes) -> tuple[Frame, ...]:
        """Consume one stream fragment and return every complete frame."""
        if self._poisoned:
            raise ProtocolError("decoder is poisoned")
        if type(data) is not bytes:
            raise TypeError("stream fragment must be exact bytes")
        if self._session_bytes + len(data) > self._limits.max_session_bytes:
            self._poisoned = True
            raise FrameLimitError("session exceeds max_session_bytes")
        if len(self._buffer) + len(data) > self._limits.max_buffer_bytes:
            self._poisoned = True
            raise FrameLimitError("decoder buffer exceeds max_buffer_bytes")
        self._session_bytes += len(data)
        self._buffer.extend(data)
        frames: list[Frame] = []
        try:
            while len(self._buffer) >= HEADER_BYTES:
                frame = self._decode_one_if_complete()
                if frame is None:
                    break
                frames.append(frame)
        except ProtocolError:
            self._poisoned = True
            raise
        return tuple(frames)

    def finish(self) -> None:
        """Assert that EOF occurred exactly at a frame boundary."""
        if self._poisoned:
            raise ProtocolError("decoder is poisoned")
        if self._buffer:
            self._poisoned = True
            raise FrameIntegrityError("stream ended with a truncated frame")

    def _decode_one_if_complete(self) -> Frame | None:
        prefix = bytes(self._buffer[: _HEADER_WITHOUT_CRC.size])
        (
            magic,
            version,
            message_type_value,
            flags,
            metadata_length,
            payload_length,
            sequence,
        ) = _HEADER_WITHOUT_CRC.unpack(prefix)
        (declared_crc,) = _CRC.unpack(self._buffer[_HEADER_WITHOUT_CRC.size : HEADER_BYTES])
        if magic != MAGIC:
            raise FrameIntegrityError("frame magic mismatch")
        if version != PROTOCOL_VERSION:
            raise ProtocolError("unsupported protocol version")
        if flags != 0:
            raise ProtocolError("protocol v1 requires flags=0")
        try:
            message_type = MessageType(message_type_value)
        except ValueError as error:
            raise ProtocolError("unknown message type") from error
        if metadata_length > self._limits.max_metadata_bytes:
            raise FrameLimitError("declared metadata exceeds max_metadata_bytes")
        if payload_length > self._limits.max_payload_bytes:
            raise FrameLimitError("declared payload exceeds max_payload_bytes")
        total_length = HEADER_BYTES + metadata_length + payload_length
        if total_length > self._limits.max_frame_bytes:
            raise FrameLimitError("declared frame exceeds max_frame_bytes")
        if len(self._buffer) < total_length:
            return None
        if sequence != self._expected_sequence:
            raise FrameSequenceError(
                f"expected sequence {self._expected_sequence}, received {sequence}"
            )
        frame_bytes = bytes(self._buffer[:total_length])
        metadata_start = HEADER_BYTES
        payload_start = metadata_start + metadata_length
        metadata = frame_bytes[metadata_start:payload_start]
        payload = frame_bytes[payload_start:]
        actual_crc = crc32c(prefix + metadata + payload)
        if actual_crc != declared_crc:
            raise FrameIntegrityError("frame CRC-32C mismatch")
        document = decode_canonical_json(metadata)
        envelope = Envelope.from_document(document, payload)
        if self._fence is not None:
            self._fence.validate(envelope)
        frame = Frame(
            message_type=message_type,
            sequence=sequence,
            envelope=envelope,
            payload=payload,
            flags=flags,
        )
        if self._frames_seen >= self._limits.max_frames:
            raise FrameLimitError("session exceeds max_frames")
        del self._buffer[:total_length]
        self._frames_seen += 1
        if self._expected_sequence == _MAX_U64:
            raise FrameSequenceError("sequence space exhausted")
        self._expected_sequence += 1
        return frame


__all__ = [
    "DEFAULT_FRAME_LIMITS",
    "HEADER_BYTES",
    "MAGIC",
    "PROTOCOL_VERSION",
    "Envelope",
    "EnvelopeError",
    "Frame",
    "FrameDecoder",
    "FrameIntegrityError",
    "FrameLimitError",
    "FrameLimits",
    "FrameSequenceError",
    "MessageType",
    "ProtocolError",
    "SessionFence",
    "crc32c",
    "encode_frame",
]
