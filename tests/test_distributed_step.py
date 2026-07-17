from __future__ import annotations

import hashlib
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from typing import cast, overload

import pytest

import shardlift.distributed_step as distributed_step_module
from shardlift.adamw import AdamWHyperparameters
from shardlift.canonical import JSONValue
from shardlift.distributed_step import (
    CoordinatorChannel,
    DistributedCommitUncertainError,
    DistributedStepError,
    DistributedStepResult,
    PreparedStepCandidate,
    run_distributed_step,
)
from shardlift.ledger import DataLedger, LedgerCursor
from shardlift.messages import (
    ControlKind,
    ControlMessage,
    TensorChunkMessage,
    TensorRole,
    encode_control_message,
    encode_tensor_message,
    step_cursor_sha256,
    step_sample_ids_sha256,
)
from shardlift.placement import balanced_ownership, owner_for_ordinal
from shardlift.protocol import MessageType
from shardlift.step_faults import (
    StepFaultBarrier,
    StepFaultEmitter,
    StepFaultEvent,
    StepFaultRole,
)
from shardlift.tensor_runtime import (
    ChunkPayload,
    FashionMLP,
    TensorAdamWChunkState,
    TensorRegistry,
    adamw_owner_update,
    configure_deterministic_torch,
    logical_run_state_root,
    model_state_root_from_chunks,
    optimizer_state_root,
    owner_state_root,
    training_state_root_from_payloads,
)

RUN_ID = "a" * 64
SESSION_ID = "b" * 32
CONFIG_SHA256 = "d" * 64
DATASET_SHA256 = "e" * 64
WORLD_SIZE = 4
MODEL_SEED = 29

Event = tuple[str, int, MessageType, str, int | None, int | None]

_CONTROL_KIND_BY_TYPE = {
    MessageType.STEP_PLAN: ControlKind.STEP_PLAN,
    MessageType.GRADIENT_READY: ControlKind.GRADIENT_READY,
    MessageType.GRADIENT_PULL: ControlKind.GRADIENT_PULL,
    MessageType.INSTALL_ACK: ControlKind.INSTALL_ACK,
    MessageType.STEP_READY: ControlKind.STEP_READY,
    MessageType.STEP_COMMIT: ControlKind.STEP_COMMIT,
    MessageType.STEP_COMMIT_ACK: ControlKind.STEP_COMMIT_ACK,
}
_TENSOR_ROLES_BY_TYPE = {
    MessageType.GRADIENT_CHUNK: frozenset({TensorRole.GRADIENT}),
    MessageType.OWNER_UPDATE: frozenset(
        {TensorRole.PARAMETER, TensorRole.FIRST_MOMENT, TensorRole.SECOND_MOMENT}
    ),
    MessageType.INSTALL_CHUNK: frozenset({TensorRole.PARAMETER}),
}


class ScriptedChannel:
    def __init__(
        self,
        rank: int,
        controls: deque[ControlMessage],
        tensors: deque[object],
        events: list[Event],
        *,
        raise_on_close: bool = False,
        regress_counters: bool = False,
        raise_counter_error: bool = False,
        raise_on_commit_send: bool = False,
        commit_send_base_exception: BaseException | None = None,
        commit_ack_base_exception: BaseException | None = None,
        post_commit_base_exception: BaseException | None = None,
    ) -> None:
        self.rank = rank
        self._controls = controls
        self._tensors = tensors
        self._events = events
        self._sent_frame_bytes = 1000 + rank
        self._received_frame_bytes = 2000 + rank
        self._closed = False
        self._raise_on_close = raise_on_close
        self._regress_counters = regress_counters
        self._raise_counter_error = raise_counter_error
        self._raise_on_commit_send = raise_on_commit_send
        self._commit_send_base_exception = commit_send_base_exception
        self._commit_ack_base_exception = commit_ack_base_exception
        self._post_commit_base_exception = post_commit_base_exception
        self.post_commit_counter_reads = 0
        self.sent_controls: list[tuple[MessageType, ControlMessage, int]] = []

    @property
    def sent_frame_bytes(self) -> int:
        if not self._controls and not self._tensors:
            self.post_commit_counter_reads += 1
            if self._post_commit_base_exception is not None:
                raise self._post_commit_base_exception
            if self._raise_counter_error:
                raise RuntimeError("injected post-commit sent counter failure")
            if self._regress_counters:
                return 0
        return self._sent_frame_bytes

    @property
    def received_frame_bytes(self) -> int:
        if not self._controls and not self._tensors:
            self.post_commit_counter_reads += 1
            if self._post_commit_base_exception is not None:
                raise self._post_commit_base_exception
            if self._raise_counter_error:
                raise RuntimeError("injected post-commit received counter failure")
            if self._regress_counters:
                return 0
        return self._received_frame_bytes

    @property
    def closed(self) -> bool:
        return self._closed

    def send_control(
        self,
        message_type: MessageType,
        message: ControlMessage,
        *,
        step: int,
        timeout_seconds: float | None = None,
    ) -> None:
        del timeout_seconds
        if step != 1:
            raise AssertionError("scripted channel requires target step 1")
        if _CONTROL_KIND_BY_TYPE.get(message_type) is not message.kind:
            raise AssertionError("outer control type does not match inner control kind")
        message.document()
        chunk_ordinal: int | None = None
        slot_index: int | None = None
        if message.kind is ControlKind.GRADIENT_PULL:
            raw_ordinal = message.body["chunk_ordinal"]
            raw_slot = message.body["slot_index"]
            assert isinstance(raw_ordinal, int)
            assert isinstance(raw_slot, int)
            chunk_ordinal = raw_ordinal
            slot_index = raw_slot
        self._events.append(
            (
                "send_control",
                self.rank,
                message_type,
                message.kind.value,
                chunk_ordinal,
                slot_index,
            )
        )
        self.sent_controls.append((message_type, message, step))
        if message_type is MessageType.STEP_COMMIT:
            if self._commit_send_base_exception is not None:
                raise self._commit_send_base_exception
            if self._raise_on_commit_send:
                raise OSError("injected uncertain commit send")
        self._sent_frame_bytes += len(encode_control_message(message))

    def recv_control(
        self,
        message_type: MessageType,
        *,
        step: int,
        timeout_seconds: float | None = None,
    ) -> ControlMessage:
        del timeout_seconds
        if step != 1:
            raise AssertionError("scripted channel requires target step 1")
        if (
            message_type is MessageType.STEP_COMMIT_ACK
            and self._commit_ack_base_exception is not None
        ):
            raise self._commit_ack_base_exception
        if not self._controls:
            raise TimeoutError(f"rank {self.rank} has no scripted control response")
        message = self._controls.popleft()
        if _CONTROL_KIND_BY_TYPE.get(message_type) is not message.kind:
            raise AssertionError("scripted response kind does not match requested outer type")
        message.document()
        self._events.append(
            ("recv_control", self.rank, message_type, message.kind.value, None, None)
        )
        self._received_frame_bytes += len(encode_control_message(message))
        return message

    def send_tensor(
        self,
        message_type: MessageType,
        message: TensorChunkMessage,
        *,
        step: int,
        timeout_seconds: float | None = None,
    ) -> None:
        del timeout_seconds
        if step != 1 or message.global_step != step:
            raise AssertionError("scripted tensor step does not match target step")
        if message.role not in _TENSOR_ROLES_BY_TYPE.get(message_type, frozenset()):
            raise AssertionError("outer tensor type does not permit tensor role")
        self._events.append(
            (
                "send_tensor",
                self.rank,
                message_type,
                message.role.value,
                message.chunk_ordinal,
                message.slot_index,
            )
        )
        self._sent_frame_bytes += len(encode_tensor_message(message))

    def recv_tensor(
        self,
        message_type: MessageType,
        *,
        expected_role: TensorRole,
        step: int,
        timeout_seconds: float | None = None,
    ) -> TensorChunkMessage:
        del timeout_seconds
        if step != 1:
            raise AssertionError("scripted channel requires target step 1")
        if expected_role not in _TENSOR_ROLES_BY_TYPE.get(message_type, frozenset()):
            raise AssertionError("requested tensor role does not match outer type")
        if not self._tensors:
            raise TimeoutError(f"rank {self.rank} has no scripted tensor response")
        raw_message = self._tensors.popleft()
        if not isinstance(raw_message, TensorChunkMessage):
            self._received_frame_bytes += 1
            return cast(TensorChunkMessage, raw_message)
        message = raw_message
        if message.role is not expected_role or message.global_step != step:
            raise AssertionError("scripted tensor response violates role or step binding")
        self._events.append(
            (
                "recv_tensor",
                self.rank,
                message_type,
                message.role.value,
                message.chunk_ordinal,
                message.slot_index,
            )
        )
        self._received_frame_bytes += len(encode_tensor_message(message))
        return message

    def close(self) -> None:
        self._closed = True
        if self._raise_on_close:
            raise RuntimeError("injected close failure")


@dataclass(frozen=True, slots=True)
class Scenario:
    channels: tuple[ScriptedChannel, ...]
    ledger: DataLedger
    cursor: LedgerCursor
    registry: TensorRegistry
    hyperparameters: AdamWHyperparameters
    committed_states: tuple[TensorAdamWChunkState, ...]
    committed_model_chunks: tuple[ChunkPayload, ...]
    pending_states: tuple[TensorAdamWChunkState, ...]
    pending_model_chunks: tuple[ChunkPayload, ...]
    expected_model_root: str
    expected_optimizer_root: str
    expected_training_root: str
    expected_logical_root: str
    events: list[Event]


def replaced_control(message: ControlMessage, **changes: JSONValue) -> ControlMessage:
    body = message.body.copy()
    body.update(changes)
    return ControlMessage(message.kind, body)


def injected_base_exception(mutation: str | None, phase: str) -> BaseException | None:
    if mutation == f"{phase}_keyboard_interrupt":
        return KeyboardInterrupt(f"injected {phase} KeyboardInterrupt")
    if mutation == f"{phase}_system_exit":
        return SystemExit(f"injected {phase} SystemExit")
    return None


def build_scenario(mutation: str | None = None) -> Scenario:
    configure_deterministic_torch(MODEL_SEED)
    model = FashionMLP(seed=MODEL_SEED)
    registry = TensorRegistry.from_model(model)
    hyperparameters = AdamWHyperparameters()
    committed_states = registry.initialize_owned_state(model, world_size=1, rank=0)
    committed_model_chunks = tuple(
        ChunkPayload(state.chunk_id, state.parameter) for state in committed_states
    )
    zero_gradients = tuple(
        ChunkPayload(
            chunk.chunk_id,
            b"\x00" * ((chunk.element_end - chunk.element_start) * 4),
        )
        for chunk in registry.chunks
    )
    pending_states = adamw_owner_update(
        committed_states,
        zero_gradients,
        registry,
        hyperparameters,
        expected_step=1,
    )
    pending_model_chunks = tuple(
        ChunkPayload(state.chunk_id, state.parameter) for state in pending_states
    )
    ledger = DataLedger(
        tuple(range(96)),
        run_seed=17,
        dataset_sha256=DATASET_SHA256,
        config_sha256=CONFIG_SHA256,
    )
    cursor = ledger.initial_cursor()
    plan = ledger.plan(cursor, world_size=WORLD_SIZE)
    model_root = model_state_root_from_chunks(pending_model_chunks, registry)
    optimizer_root = optimizer_state_root(pending_states, registry, hyperparameters)
    training_root = training_state_root_from_payloads(
        pending_model_chunks,
        pending_states,
        registry,
        hyperparameters,
    )
    next_cursor_sha256 = step_cursor_sha256(
        epoch=plan.next_cursor.epoch,
        batch=plan.next_cursor.batch,
    )
    logical_root = logical_run_state_root(
        run_id=RUN_ID,
        config_sha256=CONFIG_SHA256,
        dataset_sha256=DATASET_SHA256,
        model_schema_sha256=registry.model_schema_sha256,
        global_step=1,
        next_cursor_sha256=next_cursor_sha256,
        model_root=model_root,
        optimizer_root=optimizer_root,
    )
    ownership = balanced_ownership(len(registry.chunks), WORLD_SIZE)
    sample_digest = step_sample_ids_sha256(plan.sample_ids)
    control_queues: list[deque[ControlMessage]] = []
    tensor_queues: list[deque[object]] = [deque() for _ in range(WORLD_SIZE)]
    for rank in range(WORLD_SIZE):
        controls = deque(
            [
                ControlMessage(
                    ControlKind.GRADIENT_READY,
                    {
                        "model_root": model_state_root_from_chunks(
                            committed_model_chunks, registry
                        ),
                        "sample_ids_sha256": sample_digest,
                        "slot_indices": [slot for slot in plan.placements[rank].slot_indices],
                    },
                )
            ]
        )
        for chunk, payload in zip(registry.chunks, pending_model_chunks, strict=True):
            controls.append(
                ControlMessage(
                    ControlKind.INSTALL_ACK,
                    {
                        "chunk_id": chunk.chunk_id,
                        "parameter_sha256": hashlib.sha256(payload.payload).hexdigest(),
                    },
                )
            )
        owner_range = ownership[rank]
        controls.append(
            ControlMessage(
                ControlKind.STEP_READY,
                {
                    "model_root": model_root,
                    "owner_state_root": owner_state_root(
                        pending_states[owner_range.start : owner_range.end],
                        registry,
                        hyperparameters,
                        world_size=WORLD_SIZE,
                        rank=rank,
                        expected_step=1,
                    ),
                },
            )
        )
        controls.append(ControlMessage(ControlKind.STEP_COMMIT_ACK, {"state_root": logical_root}))
        control_queues.append(controls)

    for chunk, state in zip(registry.chunks, pending_states, strict=True):
        element_count = chunk.element_end - chunk.element_start
        gradient_payload = b"\x00" * (element_count * 4)
        for slot_index in range(12):
            source = slot_index % WORLD_SIZE
            tensor_queues[source].append(
                TensorChunkMessage(
                    role=TensorRole.GRADIENT,
                    chunk_id=chunk.chunk_id,
                    chunk_ordinal=chunk.ordinal,
                    global_step=1,
                    element_count=element_count,
                    tensor=gradient_payload,
                    slot_index=slot_index,
                )
            )
        owner = owner_for_ordinal(chunk.ordinal, ownership)
        for role, state_payload in (
            (TensorRole.PARAMETER, state.parameter),
            (TensorRole.FIRST_MOMENT, state.first_moment),
            (TensorRole.SECOND_MOMENT, state.second_moment),
        ):
            tensor_queues[owner].append(
                TensorChunkMessage(
                    role=role,
                    chunk_id=chunk.chunk_id,
                    chunk_ordinal=chunk.ordinal,
                    global_step=1,
                    element_count=element_count,
                    tensor=state_payload,
                )
            )

    if mutation == "wrong_gradient":
        original = tensor_queues[0][0]
        assert isinstance(original, TensorChunkMessage)
        tensor_queues[0][0] = TensorChunkMessage(
            role=original.role,
            chunk_id="f" * 64,
            chunk_ordinal=original.chunk_ordinal,
            global_step=original.global_step,
            element_count=original.element_count,
            tensor=original.tensor,
            slot_index=original.slot_index,
        )
    elif mutation == "duplicate_owner_role":
        first_moment_index = next(
            index
            for index, message in enumerate(tensor_queues[0])
            if isinstance(message, TensorChunkMessage) and message.role is TensorRole.FIRST_MOMENT
        )
        original = tensor_queues[0][first_moment_index]
        assert isinstance(original, TensorChunkMessage)
        tensor_queues[0][first_moment_index] = TensorChunkMessage(
            role=TensorRole.PARAMETER,
            chunk_id=original.chunk_id,
            chunk_ordinal=original.chunk_ordinal,
            global_step=original.global_step,
            element_count=original.element_count,
            tensor=original.tensor,
        )
    elif mutation == "wrong_gradient_ready":
        control_queues[0][0] = replaced_control(control_queues[0][0], model_root="f" * 64)
    elif mutation == "wrong_install_ack":
        control_queues[0][1] = replaced_control(control_queues[0][1], parameter_sha256="f" * 64)
    elif mutation == "wrong_step_ready":
        control_queues[0][-2] = replaced_control(control_queues[0][-2], owner_state_root="f" * 64)
    elif mutation == "wrong_commit_ack":
        control_queues[0][-1] = replaced_control(control_queues[0][-1], state_root="f" * 64)
    elif mutation == "missing_commit_ack":
        control_queues[3].pop()
    elif mutation == "non_tensor":
        tensor_queues[0][0] = "not-a-tensor"
    elif mutation == "close_error":
        control_queues[0][0] = replaced_control(control_queues[0][0], model_root="f" * 64)

    events: list[Event] = []
    channels = tuple(
        ScriptedChannel(
            rank,
            control_queues[rank],
            tensor_queues[rank],
            events,
            raise_on_close=mutation == "close_error" and rank == 0,
            regress_counters=mutation == "regress_counters" and rank == 0,
            raise_counter_error=mutation == "counter_error" and rank == 0,
            raise_on_commit_send=mutation == "commit_send_error" and rank == 1,
            commit_send_base_exception=(
                injected_base_exception(mutation, "commit_send") if rank == 1 else None
            ),
            commit_ack_base_exception=(
                injected_base_exception(mutation, "commit_ack") if rank == 2 else None
            ),
            post_commit_base_exception=(
                injected_base_exception(mutation, "post_commit") if rank == 0 else None
            ),
        )
        for rank in range(WORLD_SIZE)
    )
    return Scenario(
        channels=channels,
        ledger=ledger,
        cursor=cursor,
        registry=registry,
        hyperparameters=hyperparameters,
        committed_states=committed_states,
        committed_model_chunks=committed_model_chunks,
        pending_states=pending_states,
        pending_model_chunks=pending_model_chunks,
        expected_model_root=model_root,
        expected_optimizer_root=optimizer_root,
        expected_training_root=training_root,
        expected_logical_root=logical_root,
        events=events,
    )


def run_scenario(scenario: Scenario, **overrides: object) -> DistributedStepResult:
    arguments: dict[str, object] = {
        "world_size": WORLD_SIZE,
        "ledger": scenario.ledger,
        "cursor": scenario.cursor,
        "run_id": RUN_ID,
        "config_sha256": CONFIG_SHA256,
        "dataset_sha256": DATASET_SHA256,
        "registry": scenario.registry,
        "hyperparameters": scenario.hyperparameters,
        "committed_states": scenario.committed_states,
        "committed_model_chunks": scenario.committed_model_chunks,
        "global_step": 0,
        "timeout_seconds": 2.0,
    }
    arguments.update(overrides)
    return run_distributed_step(
        scenario.channels,
        **arguments,  # type: ignore[arg-type]
    )


def test_coordinator_commits_complete_roots_state_and_evidence() -> None:
    scenario = build_scenario()
    committed_states_before = scenario.committed_states
    committed_chunks_before = scenario.committed_model_chunks

    result = run_scenario(scenario, timeout_seconds=None)

    assert result.global_step == 1
    assert result.next_cursor == LedgerCursor(epoch=1, batch=0)
    assert result.states == scenario.pending_states
    assert result.model_chunks == scenario.pending_model_chunks
    assert result.model_root == scenario.expected_model_root
    assert result.optimizer_root == scenario.expected_optimizer_root
    assert result.training_root == scenario.expected_training_root
    assert result.logical_root == scenario.expected_logical_root
    assert scenario.committed_states == committed_states_before
    assert scenario.committed_model_chunks == committed_chunks_before
    assert all(not channel.closed for channel in scenario.channels)
    assert tuple(delta.rank for delta in result.channel_bytes) == tuple(range(WORLD_SIZE))
    assert all(
        delta.sent_frame_bytes is not None
        and delta.sent_frame_bytes > 0
        and delta.received_frame_bytes is not None
        and delta.received_frame_bytes > 0
        for delta in result.channel_bytes
    )
    assert any(
        pending.parameter != committed.parameter
        for pending, committed in zip(
            scenario.pending_states,
            scenario.committed_states,
            strict=True,
        )
    )


def test_canonical_schedule_has_exact_pull_relay_owner_and_install_counts() -> None:
    scenario = build_scenario()

    result = run_scenario(scenario)

    chunk_count = len(scenario.registry.chunks)
    assert chunk_count == 28
    assert result.events.step_plans == WORLD_SIZE
    assert result.events.gradient_ready == WORLD_SIZE
    assert result.events.gradient_pulls == chunk_count * 12 == 336
    assert result.events.gradient_chunks_received == 336
    assert result.events.gradient_relays == 336
    assert result.events.owner_update_tensors == chunk_count * 3 == 84
    assert result.events.install_chunks == chunk_count * WORLD_SIZE == 112
    assert result.events.install_acks == 112
    assert result.events.step_ready == WORLD_SIZE
    assert result.events.step_commits == WORLD_SIZE
    assert result.events.step_commit_acks == WORLD_SIZE

    pulls = [event for event in scenario.events if event[2] is MessageType.GRADIENT_PULL]
    received = [
        event
        for event in scenario.events
        if event[0] == "recv_tensor" and event[2] is MessageType.GRADIENT_CHUNK
    ]
    relays = [
        event
        for event in scenario.events
        if event[0] == "send_tensor" and event[2] is MessageType.GRADIENT_CHUNK
    ]
    assert [(event[1], event[5]) for event in pulls[:12]] == [
        (slot % WORLD_SIZE, slot) for slot in range(12)
    ]
    assert [(event[1], event[4], event[5]) for event in received[:12]] == [
        (slot % WORLD_SIZE, 0, slot) for slot in range(12)
    ]
    assert [(event[1], event[4], event[5]) for event in relays[:12]] == [
        (0, 0, slot) for slot in range(12)
    ]

    owner_updates = [
        event
        for event in scenario.events
        if event[0] == "recv_tensor" and event[2] is MessageType.OWNER_UPDATE
    ]
    assert [sum(event[1] == rank for event in owner_updates) for rank in range(4)] == [
        21,
        21,
        21,
        21,
    ]


def test_commit_is_a_broadcast_then_all_ack_barrier() -> None:
    scenario = build_scenario()

    run_scenario(scenario)

    commit_events = [
        event
        for event in scenario.events
        if event[2] in (MessageType.STEP_COMMIT, MessageType.STEP_COMMIT_ACK)
    ]
    assert [(event[0], event[1], event[2]) for event in commit_events] == [
        ("send_control", rank, MessageType.STEP_COMMIT) for rank in range(4)
    ] + [("recv_control", rank, MessageType.STEP_COMMIT_ACK) for rank in range(4)]
    for channel in scenario.channels:
        commits = [
            message
            for message_type, message, step in channel.sent_controls
            if message_type is MessageType.STEP_COMMIT and step == 1
        ]
        assert len(commits) == 1
        assert commits[0].body == {
            "model_root": scenario.expected_model_root,
            "next_cursor_sha256": step_cursor_sha256(epoch=1, batch=0),
            "optimizer_root": scenario.expected_optimizer_root,
            "state_root": scenario.expected_logical_root,
        }


def test_prepared_candidate_is_complete_and_precedes_every_commit_frame() -> None:
    scenario = build_scenario()
    observed: list[PreparedStepCandidate] = []

    def record_prepared(candidate: PreparedStepCandidate) -> None:
        assert not any(
            event[2] in (MessageType.STEP_COMMIT, MessageType.STEP_COMMIT_ACK)
            for event in scenario.events
        )
        step_ready = [
            event
            for event in scenario.events
            if event[0] == "recv_control" and event[2] is MessageType.STEP_READY
        ]
        assert [event[1] for event in step_ready] == list(range(WORLD_SIZE))
        observed.append(candidate)

    result = run_scenario(scenario, on_prepared=record_prepared)

    assert len(observed) == 1
    candidate = observed[0]
    assert candidate.global_step == result.global_step == 1
    assert candidate.next_cursor == result.next_cursor
    assert candidate.states == result.states == scenario.pending_states
    assert candidate.model_root == result.model_root == scenario.expected_model_root
    assert candidate.optimizer_root == result.optimizer_root == scenario.expected_optimizer_root
    assert candidate.training_root == result.training_root == scenario.expected_training_root
    assert candidate.logical_root == result.logical_root == scenario.expected_logical_root


def test_prepared_callback_cannot_mutate_the_authoritative_commit_candidate() -> None:
    scenario = build_scenario()

    def corrupt_callback_view(candidate: PreparedStepCandidate) -> None:
        object.__setattr__(candidate, "logical_root", "f" * 64)
        object.__setattr__(candidate.next_cursor, "epoch", 99)
        object.__setattr__(candidate.states[0], "parameter", b"corrupt")

    result = run_scenario(scenario, on_prepared=corrupt_callback_view)

    assert result.logical_root == scenario.expected_logical_root
    assert result.next_cursor == LedgerCursor(epoch=1, batch=0)
    assert result.states == scenario.pending_states
    for channel in scenario.channels:
        commit = next(
            message
            for message_type, message, _ in channel.sent_controls
            if message_type is MessageType.STEP_COMMIT
        )
        assert commit.body["state_root"] == scenario.expected_logical_root


@pytest.mark.parametrize("error_type", [RuntimeError, KeyboardInterrupt, SystemExit])
def test_prepared_callback_failure_is_precommit_and_closes_every_channel(
    error_type: type[BaseException],
) -> None:
    scenario = build_scenario()
    observed: list[PreparedStepCandidate] = []

    def fail(candidate: PreparedStepCandidate) -> None:
        observed.append(candidate)
        raise error_type("injected prepared callback failure")

    with pytest.raises(DistributedStepError, match="before the first commit frame") as failure:
        run_scenario(scenario, on_prepared=fail)

    assert not isinstance(failure.value, DistributedCommitUncertainError)
    assert isinstance(failure.value.__cause__, error_type)
    assert len(observed) == 1
    assert observed[0].logical_root == scenario.expected_logical_root
    assert not any(event[2] is MessageType.STEP_COMMIT for event in scenario.events)
    assert all(channel.closed for channel in scenario.channels)


def test_coordinator_fault_events_have_exact_order_and_strict_ack_subsets() -> None:
    scenario = build_scenario()
    observed: list[tuple[StepFaultEvent, tuple[Event, ...]]] = []

    def observe(event: StepFaultEvent) -> None:
        observed.append((event, tuple(scenario.events)))

    emitter = StepFaultEmitter(
        run_id=RUN_ID,
        session_id=SESSION_ID,
        membership_epoch=7,
        world_size=WORLD_SIZE,
        role=StepFaultRole.COORDINATOR,
        rank=None,
        callback=observe,
    )

    result = run_scenario(scenario, step_fault_emitter=emitter)

    fault_events = [event for event, _ in observed]
    assert [event.barrier for event in fault_events] == [
        StepFaultBarrier.COORDINATOR_AFTER_ALL_GRADIENT_READY,
        StepFaultBarrier.COORDINATOR_AFTER_COMMIT_ACKS,
        StepFaultBarrier.COORDINATOR_AFTER_COMMIT_ACKS,
        StepFaultBarrier.COORDINATOR_AFTER_COMMIT_ACKS,
    ]
    assert all(
        event.prior_step == event.committed_step == 0 and event.target_step == 1
        for event in fault_events
    )
    assert fault_events[0].target_state_root is None
    assert fault_events[0].acknowledged_ranks == ()
    assert [event.target_state_root for event in fault_events[1:]] == [
        scenario.expected_logical_root
    ] * (WORLD_SIZE - 1)
    assert [event.acknowledged_ranks for event in fault_events[1:]] == [
        (0,),
        (0, 1),
        (0, 1, 2),
    ]
    assert [event.occurrence for event in fault_events] == [0, 0, 1, 2]

    gradient_snapshot = observed[0][1]
    gradient_ready = [
        event
        for event in gradient_snapshot
        if event[0] == "recv_control" and event[2] is MessageType.GRADIENT_READY
    ]
    assert [event[1] for event in gradient_ready] == list(range(WORLD_SIZE))
    assert not any(event[2] is MessageType.GRADIENT_PULL for event in gradient_snapshot)

    for subset_size, (_, snapshot) in enumerate(observed[1:], start=1):
        commit_acks = [
            event
            for event in snapshot
            if event[0] == "recv_control" and event[2] is MessageType.STEP_COMMIT_ACK
        ]
        assert [event[1] for event in commit_acks] == list(range(subset_size))

    assert result.events.step_commits == WORLD_SIZE
    assert result.events.step_commit_acks == WORLD_SIZE


class DerivedStepFaultEmitter(StepFaultEmitter):
    pass


def test_non_exact_step_fault_emitter_fails_closed_before_step_plan() -> None:
    scenario = build_scenario()
    emitter = DerivedStepFaultEmitter(
        run_id=RUN_ID,
        session_id=SESSION_ID,
        membership_epoch=0,
        world_size=WORLD_SIZE,
        role=StepFaultRole.COORDINATOR,
        rank=None,
    )

    with pytest.raises(DistributedStepError, match="exact StepFaultEmitter"):
        run_scenario(scenario, step_fault_emitter=emitter)

    assert scenario.events == []
    assert all(channel.closed for channel in scenario.channels)


@pytest.mark.parametrize("error_type", [RuntimeError, KeyboardInterrupt, SystemExit])
def test_precommit_fault_callback_failure_is_typed_and_precedes_first_pull(
    error_type: type[BaseException],
) -> None:
    scenario = build_scenario()
    observed: list[StepFaultEvent] = []

    def fail(event: StepFaultEvent) -> None:
        observed.append(event)
        raise error_type("injected precommit fault callback failure")

    emitter = StepFaultEmitter(
        run_id=RUN_ID,
        session_id=SESSION_ID,
        membership_epoch=0,
        world_size=WORLD_SIZE,
        role=StepFaultRole.COORDINATOR,
        rank=None,
        callback=fail,
    )

    with pytest.raises(DistributedStepError, match="before the commit barrier") as failure:
        run_scenario(scenario, step_fault_emitter=emitter)

    assert not isinstance(failure.value, DistributedCommitUncertainError)
    assert isinstance(failure.value.__cause__, error_type)
    assert [event.barrier for event in observed] == [
        StepFaultBarrier.COORDINATOR_AFTER_ALL_GRADIENT_READY
    ]
    assert not any(event[2] is MessageType.GRADIENT_PULL for event in scenario.events)
    assert all(channel.closed for channel in scenario.channels)


@pytest.mark.parametrize("error_type", [RuntimeError, KeyboardInterrupt, SystemExit])
def test_commit_subset_fault_callback_failure_is_commit_uncertain(
    monkeypatch: pytest.MonkeyPatch,
    error_type: type[BaseException],
) -> None:
    scenario = build_scenario()
    counts = distributed_step_module._MutableCounts()
    monkeypatch.setattr(distributed_step_module, "_MutableCounts", lambda: counts)
    observed: list[StepFaultEvent] = []

    def fail_on_commit_subset(event: StepFaultEvent) -> None:
        observed.append(event)
        if event.barrier is StepFaultBarrier.COORDINATOR_AFTER_COMMIT_ACKS:
            raise error_type("injected commit fault callback failure")

    emitter = StepFaultEmitter(
        run_id=RUN_ID,
        session_id=SESSION_ID,
        membership_epoch=0,
        world_size=WORLD_SIZE,
        role=StepFaultRole.COORDINATOR,
        rank=None,
        callback=fail_on_commit_subset,
    )

    with pytest.raises(DistributedCommitUncertainError, match="MUST terminate") as failure:
        run_scenario(scenario, step_fault_emitter=emitter)

    assert isinstance(failure.value.__cause__, error_type)
    assert [event.barrier for event in observed] == [
        StepFaultBarrier.COORDINATOR_AFTER_ALL_GRADIENT_READY,
        StepFaultBarrier.COORDINATOR_AFTER_COMMIT_ACKS,
    ]
    assert observed[-1].acknowledged_ranks == (0,)
    commit_acks = [
        event
        for event in scenario.events
        if event[0] == "recv_control" and event[2] is MessageType.STEP_COMMIT_ACK
    ]
    assert [event[1] for event in commit_acks] == [0]
    assert counts.step_commits == WORLD_SIZE
    assert counts.step_commit_acks == 1
    assert all(channel.closed for channel in scenario.channels)


@pytest.mark.parametrize(
    ("mutation", "expected_commits", "expected_acks"),
    [
        ("commit_send_error", 1, 0),
        ("wrong_commit_ack", WORLD_SIZE, 0),
        ("missing_commit_ack", WORLD_SIZE, WORLD_SIZE - 1),
    ],
)
def test_commit_counts_advance_only_after_successful_validated_events(
    monkeypatch: pytest.MonkeyPatch,
    mutation: str,
    expected_commits: int,
    expected_acks: int,
) -> None:
    scenario = build_scenario(mutation)
    counts = distributed_step_module._MutableCounts()
    monkeypatch.setattr(distributed_step_module, "_MutableCounts", lambda: counts)

    with pytest.raises(DistributedCommitUncertainError):
        run_scenario(scenario)

    assert counts.step_commits == expected_commits
    assert counts.step_commit_acks == expected_acks


@pytest.mark.parametrize(
    "mutation",
    [
        "wrong_gradient_ready",
        "wrong_gradient",
        "duplicate_owner_role",
        "wrong_install_ack",
        "wrong_step_ready",
        "non_tensor",
        "close_error",
    ],
)
def test_protocol_identity_or_missing_response_fails_closed(mutation: str) -> None:
    scenario = build_scenario(mutation)

    with pytest.raises(DistributedStepError) as failure:
        run_scenario(scenario)

    assert not isinstance(failure.value, DistributedCommitUncertainError)
    assert all(channel.closed for channel in scenario.channels)


@pytest.mark.parametrize("mutation", ["wrong_commit_ack", "commit_send_error"])
def test_failure_after_commit_attempt_has_explicit_uncertain_outcome(mutation: str) -> None:
    scenario = build_scenario(mutation)
    committed_states = scenario.committed_states
    committed_chunks = scenario.committed_model_chunks

    with pytest.raises(DistributedCommitUncertainError, match="MUST terminate"):
        run_scenario(scenario)

    assert scenario.committed_states == committed_states
    assert scenario.committed_model_chunks == committed_chunks
    assert all(channel.closed for channel in scenario.channels)


@pytest.mark.parametrize(
    ("mutation", "cause_type"),
    [
        ("commit_send_keyboard_interrupt", KeyboardInterrupt),
        ("commit_send_system_exit", SystemExit),
        ("commit_ack_keyboard_interrupt", KeyboardInterrupt),
        ("commit_ack_system_exit", SystemExit),
    ],
)
def test_base_exception_during_commit_is_uncertain_and_closes_every_channel(
    mutation: str,
    cause_type: type[BaseException],
) -> None:
    scenario = build_scenario(mutation)

    with pytest.raises(DistributedCommitUncertainError, match="MUST terminate") as failure:
        run_scenario(scenario)

    assert isinstance(failure.value.__cause__, cause_type)
    assert any(
        event[0] == "send_control" and event[2] is MessageType.STEP_COMMIT
        for event in scenario.events
    )
    assert all(channel.closed for channel in scenario.channels)


def test_missing_ack_after_strict_subset_is_commit_uncertain() -> None:
    scenario = build_scenario("missing_commit_ack")

    with pytest.raises(DistributedCommitUncertainError, match="authoritative prior state"):
        run_scenario(scenario)

    commit_events = [
        event
        for event in scenario.events
        if event[2] in (MessageType.STEP_COMMIT, MessageType.STEP_COMMIT_ACK)
    ]
    assert [(event[0], event[1], event[2]) for event in commit_events] == [
        ("send_control", rank, MessageType.STEP_COMMIT) for rank in range(4)
    ] + [("recv_control", rank, MessageType.STEP_COMMIT_ACK) for rank in range(3)]
    assert all(channel.closed for channel in scenario.channels)


@pytest.mark.parametrize("mutation", ["regress_counters", "counter_error"])
def test_post_commit_telemetry_failure_cannot_reverse_success(mutation: str) -> None:
    scenario = build_scenario(mutation)

    result = run_scenario(scenario)

    assert result.global_step == 1
    assert result.logical_root == scenario.expected_logical_root
    rank_zero = result.channel_bytes[0]
    assert rank_zero.sent_frame_bytes is None
    assert rank_zero.received_frame_bytes is None
    assert all(not channel.closed for channel in scenario.channels)


@pytest.mark.parametrize(
    "mutation",
    ["post_commit_keyboard_interrupt", "post_commit_system_exit"],
)
def test_base_exception_immediately_after_last_ack_cannot_reverse_success(
    mutation: str,
) -> None:
    scenario = build_scenario(mutation)

    result = run_scenario(scenario)

    commit_acks = [
        event
        for event in scenario.events
        if event[0] == "recv_control" and event[2] is MessageType.STEP_COMMIT_ACK
    ]
    assert [event[1] for event in commit_acks] == list(range(WORLD_SIZE))
    assert result.logical_root == scenario.expected_logical_root
    assert result.channel_bytes[0].sent_frame_bytes is None
    assert result.channel_bytes[0].received_frame_bytes is None
    assert scenario.channels[0].post_commit_counter_reads == 2
    assert all(not channel.closed for channel in scenario.channels)


@pytest.mark.parametrize(
    "error_type",
    [RuntimeError, KeyboardInterrupt, SystemExit],
)
def test_exception_during_result_enrichment_after_telemetry_returns_prebuilt_result(
    monkeypatch: pytest.MonkeyPatch,
    error_type: type[BaseException],
) -> None:
    scenario = build_scenario()

    def fail_result_enrichment(*args: object, **kwargs: object) -> DistributedStepResult:
        del args, kwargs
        raise error_type("injected result enrichment failure")

    monkeypatch.setattr(
        distributed_step_module,
        "_result_with_channel_bytes",
        fail_result_enrichment,
    )

    result = run_scenario(scenario)

    assert result.logical_root == scenario.expected_logical_root
    assert all(
        delta.sent_frame_bytes is None and delta.received_frame_bytes is None
        for delta in result.channel_bytes
    )
    assert all(channel.post_commit_counter_reads == 2 for channel in scenario.channels)
    assert all(not channel.closed for channel in scenario.channels)


def test_commit_callback_runs_once_only_after_every_exact_ack() -> None:
    scenario = build_scenario()
    observed: list[DistributedStepResult] = []

    def record_commit(result: DistributedStepResult) -> None:
        commit_acks = [
            event
            for event in scenario.events
            if event[0] == "recv_control" and event[2] is MessageType.STEP_COMMIT_ACK
        ]
        assert [event[1] for event in commit_acks] == list(range(WORLD_SIZE))
        observed.append(result)

    result = run_scenario(scenario, on_commit=record_commit)

    assert len(observed) == 1
    assert observed[0].logical_root == result.logical_root
    assert observed[0].states == result.states
    assert all(
        delta.sent_frame_bytes is None and delta.received_frame_bytes is None
        for delta in observed[0].channel_bytes
    )

    uncertain = build_scenario("wrong_commit_ack")
    uncertain_observed: list[DistributedStepResult] = []
    with pytest.raises(DistributedCommitUncertainError):
        run_scenario(uncertain, on_commit=uncertain_observed.append)
    assert uncertain_observed == []


def test_commit_callback_cannot_mutate_the_returned_committed_result() -> None:
    scenario = build_scenario()
    observed: list[DistributedStepResult] = []

    def corrupt_callback_view(result: DistributedStepResult) -> None:
        observed.append(result)
        object.__setattr__(result, "logical_root", "f" * 64)
        object.__setattr__(result.next_cursor, "epoch", 99)
        object.__setattr__(result.states[0], "parameter", b"corrupt")
        object.__setattr__(result.model_chunks[0], "payload", b"corrupt")

    result = run_scenario(scenario, on_commit=corrupt_callback_view)

    assert len(observed) == 1
    assert result is not observed[0]
    assert result.logical_root == scenario.expected_logical_root
    assert result.next_cursor == LedgerCursor(epoch=1, batch=0)
    assert result.states == scenario.pending_states
    assert result.model_chunks[0].payload == scenario.pending_states[0].parameter


@pytest.mark.parametrize(
    "error_type",
    [RuntimeError, KeyboardInterrupt, SystemExit],
)
def test_commit_callback_base_exception_cannot_reverse_committed_result(
    error_type: type[BaseException],
) -> None:
    scenario = build_scenario()
    callback_calls = 0
    observed: list[DistributedStepResult] = []

    def fail_after_observing_commit(result: DistributedStepResult) -> None:
        nonlocal callback_calls
        callback_calls += 1
        assert result.logical_root == scenario.expected_logical_root
        observed.append(result)
        raise error_type("injected commit callback failure")

    result = run_scenario(scenario, on_commit=fail_after_observing_commit)

    assert callback_calls == 1
    assert result is not observed[0]
    assert result == observed[0]
    assert result.logical_root == scenario.expected_logical_root
    assert all(
        delta.sent_frame_bytes is None and delta.received_frame_bytes is None
        for delta in result.channel_bytes
    )
    assert all(not channel.closed for channel in scenario.channels)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"global_step": 1}, "global_step does not match"),
        ({"config_sha256": "f" * 64}, "config_sha256"),
        ({"dataset_sha256": "f" * 64}, "dataset_sha256"),
        ({"run_id": "bad"}, "run_id"),
        ({"timeout_seconds": 0.0}, "timeout_seconds"),
        ({"timeout_seconds": True}, "timeout_seconds"),
        ({"on_commit": "not-callable"}, "on_commit"),
        ({"on_prepared": "not-callable"}, "on_prepared"),
        ({"global_step": -1}, "global_step"),
        ({"world_size": 0}, "world_size"),
        ({"world_size": 3}, "one entry per rank"),
    ],
)
def test_invalid_committed_identity_fails_closed(
    overrides: dict[str, object],
    message: str,
) -> None:
    scenario = build_scenario()

    with pytest.raises(DistributedStepError, match=message):
        run_scenario(scenario, **overrides)

    assert all(channel.closed for channel in scenario.channels)


def test_committed_state_order_and_step_are_validated_before_sending() -> None:
    scenario = build_scenario()
    reordered = (
        scenario.committed_states[1],
        scenario.committed_states[0],
        *scenario.committed_states[2:],
    )
    with pytest.raises(DistributedStepError):
        run_scenario(scenario, committed_states=reordered)
    assert scenario.events == []
    assert all(channel.closed for channel in scenario.channels)

    scenario = build_scenario()
    with pytest.raises(DistributedStepError, match="committed_states"):
        run_scenario(scenario, committed_states=scenario.committed_states[:-1])
    assert scenario.events == []
    assert all(channel.closed for channel in scenario.channels)

    scenario = build_scenario()
    with pytest.raises(DistributedStepError, match="committed_model_chunks"):
        run_scenario(
            scenario,
            committed_model_chunks=scenario.committed_model_chunks[:-1],
        )
    assert scenario.events == []
    assert all(channel.closed for channel in scenario.channels)

    scenario = build_scenario()
    first = scenario.committed_states[0]
    wrong_step = (
        TensorAdamWChunkState(
            first.chunk_id,
            first.parameter,
            first.first_moment,
            first.second_moment,
            1,
        ),
        *scenario.committed_states[1:],
    )
    with pytest.raises(DistributedStepError, match="optimizer steps"):
        run_scenario(scenario, committed_states=wrong_step)
    assert scenario.events == []
    assert all(channel.closed for channel in scenario.channels)


def test_channel_set_must_be_distinct_and_match_world_size() -> None:
    scenario = build_scenario()
    duplicate: tuple[CoordinatorChannel, ...] = (
        scenario.channels[0],
        scenario.channels[0],
        scenario.channels[2],
        scenario.channels[3],
    )

    with pytest.raises(DistributedStepError, match="distinct"):
        run_distributed_step(
            duplicate,
            world_size=4,
            ledger=scenario.ledger,
            cursor=scenario.cursor,
            run_id=RUN_ID,
            config_sha256=CONFIG_SHA256,
            dataset_sha256=DATASET_SHA256,
            registry=scenario.registry,
            hyperparameters=scenario.hyperparameters,
            committed_states=scenario.committed_states,
            committed_model_chunks=scenario.committed_model_chunks,
            global_step=0,
        )

    assert scenario.channels[0].closed


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"ledger": "ledger"}, "ledger"),
        ({"cursor": "cursor"}, "cursor"),
        ({"registry": "registry"}, "registry"),
        ({"hyperparameters": "adamw"}, "hyperparameters"),
    ],
)
def test_runtime_dependency_types_fail_closed(
    overrides: dict[str, object],
    message: str,
) -> None:
    scenario = build_scenario()

    with pytest.raises(DistributedStepError, match=message):
        run_scenario(scenario, **overrides)

    assert all(channel.closed for channel in scenario.channels)


class ExplodingChannelSequence(Sequence[CoordinatorChannel]):
    def __len__(self) -> int:
        return WORLD_SIZE

    @overload
    def __getitem__(self, index: int) -> CoordinatorChannel: ...

    @overload
    def __getitem__(self, index: slice) -> Sequence[CoordinatorChannel]: ...

    def __getitem__(
        self,
        index: int | slice,
    ) -> CoordinatorChannel | Sequence[CoordinatorChannel]:
        del index
        raise RuntimeError("injected channel iteration failure")


def test_unreadable_channel_sequence_is_normalized_to_typed_error() -> None:
    scenario = build_scenario()

    with pytest.raises(DistributedStepError, match="freeze coordinator"):
        run_distributed_step(
            ExplodingChannelSequence(),
            world_size=WORLD_SIZE,
            ledger=scenario.ledger,
            cursor=scenario.cursor,
            run_id=RUN_ID,
            config_sha256=CONFIG_SHA256,
            dataset_sha256=DATASET_SHA256,
            registry=scenario.registry,
            hyperparameters=scenario.hyperparameters,
            committed_states=scenario.committed_states,
            committed_model_chunks=scenario.committed_model_chunks,
            global_step=0,
        )
