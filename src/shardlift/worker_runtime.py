"""Transactional, transport-independent runtime for one ShardLift worker rank."""

from __future__ import annotations

import hashlib
import hmac
from collections.abc import Sequence
from enum import StrEnum
from typing import Protocol, cast

import torch

from shardlift.adamw import AdamWHyperparameters
from shardlift.canonical import JSONValue
from shardlift.checkpoint_authority import CheckpointExpectations
from shardlift.checkpoint_recovery import (
    WorkerRecoveryAnchor,
    WorkerRecoveryAssignment,
    validate_worker_recovery_assignment,
)
from shardlift.ledger import LOGICAL_SLOT_COUNT, BatchPlan, DataLedger, LedgerCursor
from shardlift.messages import (
    ControlKind,
    ControlMessage,
    TensorChunkMessage,
    TensorRole,
    step_cursor_sha256,
    step_sample_ids_sha256,
)
from shardlift.placement import balanced_ownership
from shardlift.runtime_policy import RuntimePolicy
from shardlift.tensor_runtime import (
    ChunkPayload,
    FashionMLP,
    SlotGradients,
    TensorAdamWChunkState,
    TensorRegistry,
    adamw_owner_update,
    extract_slot_gradients,
    load_model_chunks,
    logical_run_state_root,
    model_state_root,
    model_state_root_from_chunks,
    owner_state_root,
    reduce_chunk_slot_gradients,
    tensor_from_f32le,
    tensor_to_f32le,
)


class MaterializedSlot(Protocol):
    """Structural result required from a slot tensor provider."""

    @property
    def sample_ids(self) -> tuple[int, ...]: ...

    @property
    def inputs(self) -> torch.Tensor: ...

    @property
    def targets(self) -> torch.Tensor: ...


class SlotTensorProvider(Protocol):
    """Materialize one fresh, owning eight-sample slot at a time."""

    @property
    def dataset_sha256(self) -> str: ...

    @property
    def config_sha256(self) -> str: ...

    @property
    def model_seed(self) -> int: ...

    @property
    def adamw(self) -> AdamWHyperparameters: ...

    def materialize_slot(self, sample_ids: Sequence[int]) -> MaterializedSlot: ...


class WorkerRuntimeError(ValueError):
    """A message or state transition is invalid for this worker."""


class WorkerPhase(StrEnum):
    """Externally observable phase of the one-step transaction."""

    IDLE = "idle"
    ACTIVE = "active"
    GATHER = "gather"
    READY = "ready"


def _plain_integer(name: str, value: object, *, minimum: int, maximum: int) -> int:
    if type(value) is not int or not minimum <= value <= maximum:
        raise WorkerRuntimeError(f"{name} must be an integer in [{minimum}, {maximum}]")
    return value


def _digest(name: str, value: object) -> str:
    if (
        type(value) is not str
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise WorkerRuntimeError(f"{name} must be a lowercase SHA-256 digest")
    return value


def _chunk_payloads(model: FashionMLP, registry: TensorRegistry) -> tuple[ChunkPayload, ...]:
    payloads: list[ChunkPayload] = []
    for chunk in registry.chunks:
        parameter = registry.parameter_for_chunk(model, chunk.chunk_id)
        flat = parameter.detach().reshape(-1)
        value = flat[chunk.element_start : chunk.element_end].clone()
        payloads.append(ChunkPayload(chunk.chunk_id, tensor_to_f32le(value)))
    return tuple(payloads)


def _tensor_storage_identity(tensor: torch.Tensor) -> tuple[int, int]:
    storage = tensor.untyped_storage()
    return storage.data_ptr(), storage.nbytes()


class WorkerRuntime:
    """Run one rank's deterministic optimizer step as an atomic transaction."""

    def __init__(
        self,
        *,
        rank: int,
        world_size: int,
        run_id: str,
        ledger: DataLedger,
        model_seed: int = 0,
        committed_cursor: LedgerCursor | None = None,
        committed_step: int = 0,
        committed_state_root: str | None = None,
        hyperparameters: AdamWHyperparameters | None = None,
    ) -> None:
        validated_world_size = _plain_integer(
            "world_size", world_size, minimum=1, maximum=LOGICAL_SLOT_COUNT
        )
        validated_rank = _plain_integer("rank", rank, minimum=0, maximum=validated_world_size - 1)
        if not isinstance(ledger, DataLedger):
            raise WorkerRuntimeError("ledger must be a DataLedger")
        step = _plain_integer("committed_step", committed_step, minimum=0, maximum=(1 << 63) - 1)
        if step != 0:
            raise WorkerRuntimeError("a new WorkerRuntime requires canonical step-zero state")
        initial_cursor = ledger.initial_cursor()
        cursor = initial_cursor if committed_cursor is None else committed_cursor
        if not isinstance(cursor, LedgerCursor):
            raise WorkerRuntimeError("committed_cursor must be a LedgerCursor")
        if cursor != initial_cursor:
            raise WorkerRuntimeError("a new WorkerRuntime requires the canonical initial cursor")
        if committed_state_root is not None:
            raise WorkerRuntimeError("a new WorkerRuntime requires committed_state_root=None")
        ledger.plan(cursor, world_size=validated_world_size)
        optimizer = AdamWHyperparameters() if hyperparameters is None else hyperparameters
        if not isinstance(optimizer, AdamWHyperparameters):
            raise WorkerRuntimeError("hyperparameters must be AdamWHyperparameters")

        self._rank = validated_rank
        self._world_size = validated_world_size
        self._run_id = _digest("run_id", run_id)
        self._ledger = ledger
        self._ledger_sha256 = ledger.ledger_sha256
        self._config_sha256 = ledger.config_sha256
        self._dataset_sha256 = ledger.dataset_sha256
        self._model_seed = _plain_integer(
            "model_seed", model_seed, minimum=0, maximum=(1 << 63) - 1
        )
        self._hyperparameters = optimizer

        self._model = FashionMLP(seed=self._model_seed)
        self._registry = TensorRegistry.from_model(self._model)
        self._owned_states = self._registry.initialize_owned_state(
            self._model, world_size=self._world_size, rank=self._rank
        )
        self._committed_cursor = cursor
        self._committed_step = step
        self._committed_model_root = model_state_root(self._model, self._registry)
        self._committed_owner_state_root = owner_state_root(
            self._owned_states,
            self._registry,
            self._hyperparameters,
            world_size=self._world_size,
            rank=self._rank,
            expected_step=step,
        )
        self._committed_state_root: str | None = None

        self._phase = WorkerPhase.IDLE
        self._pending_plan: BatchPlan | None = None
        self._pending_step: int | None = None
        self._pending_model: FashionMLP | None = None
        self._pending_states: tuple[TensorAdamWChunkState, ...] | None = None
        self._slot_gradients: dict[int, SlotGradients] = {}
        self._served_pulls: set[tuple[int, int]] = set()
        self._owner_state_index = 0
        self._owner_contributions: list[tuple[int, ChunkPayload]] = []
        self._installed_chunks: list[ChunkPayload] = []
        self._pending_model_root: str | None = None
        self._pending_owner_state_root: str | None = None
        self._step_ready_produced = False
        self._recovery_installed = False

    @property
    def rank(self) -> int:
        return self._rank

    @property
    def world_size(self) -> int:
        return self._world_size

    @property
    def run_id(self) -> str:
        return self._run_id

    @property
    def ledger_sha256(self) -> str:
        return self._ledger_sha256

    @property
    def model_seed(self) -> int:
        return self._model_seed

    @property
    def hyperparameters(self) -> AdamWHyperparameters:
        return self._hyperparameters

    @property
    def registry(self) -> TensorRegistry:
        return self._registry

    @property
    def phase(self) -> WorkerPhase:
        return self._phase

    @property
    def committed_cursor(self) -> LedgerCursor:
        return self._committed_cursor

    @property
    def committed_step(self) -> int:
        return self._committed_step

    @property
    def committed_model_root(self) -> str:
        return self._committed_model_root

    @property
    def committed_owner_state_root(self) -> str:
        return self._committed_owner_state_root

    @property
    def committed_state_root(self) -> str | None:
        return self._committed_state_root

    @property
    def owned_states(self) -> tuple[TensorAdamWChunkState, ...]:
        return self._owned_states

    @property
    def pending_step(self) -> int | None:
        return self._pending_step

    def _require_pristine_recovery_target(self) -> None:
        if self._recovery_installed:
            raise WorkerRuntimeError("checkpoint recovery may be installed only once")
        self._require_phase(WorkerPhase.IDLE)
        pending = (
            self._pending_plan,
            self._pending_step,
            self._pending_model,
            self._pending_states,
            self._pending_model_root,
            self._pending_owner_state_root,
        )
        if any(value is not None for value in pending) or any(
            (
                self._slot_gradients,
                self._served_pulls,
                self._owner_contributions,
                self._installed_chunks,
            )
        ):
            raise WorkerRuntimeError("checkpoint recovery requires no pending worker state")
        if self._owner_state_index != 0 or self._step_ready_produced:
            raise WorkerRuntimeError("checkpoint recovery requires no pending worker state")
        initial_cursor = self._ledger.initial_cursor()
        if (
            self._committed_step != 0
            or self._committed_cursor != initial_cursor
            or self._committed_state_root is not None
        ):
            raise WorkerRuntimeError("checkpoint recovery requires canonical step-zero state")

        canonical_model = FashionMLP(seed=self._model_seed)
        canonical_registry = TensorRegistry.from_model(canonical_model)
        canonical_states = canonical_registry.initialize_owned_state(
            canonical_model,
            world_size=self._world_size,
            rank=self._rank,
        )
        canonical_model_chunks = _chunk_payloads(canonical_model, canonical_registry)
        canonical_model_root = model_state_root(canonical_model, canonical_registry)
        canonical_owner_root = owner_state_root(
            canonical_states,
            canonical_registry,
            self._hyperparameters,
            world_size=self._world_size,
            rank=self._rank,
            expected_step=0,
        )
        if (
            type(self._model) is not FashionMLP
            or type(self._registry) is not TensorRegistry
            or self._registry != canonical_registry
            or _chunk_payloads(self._model, self._registry) != canonical_model_chunks
            or self._owned_states != canonical_states
            or not hmac.compare_digest(self._committed_model_root, canonical_model_root)
            or not hmac.compare_digest(self._committed_owner_state_root, canonical_owner_root)
        ):
            raise WorkerRuntimeError("checkpoint recovery requires pristine step-zero state")

    def install_recovery(
        self,
        assignment: WorkerRecoveryAssignment,
        anchor: WorkerRecoveryAnchor,
    ) -> None:
        """Validate and atomically install one authenticated checkpoint assignment."""
        self._require_pristine_recovery_target()
        self._assert_frozen_ledger_identity()
        try:
            expectations = CheckpointExpectations(
                run_id=self._run_id,
                config_sha256=self._config_sha256,
                dataset_sha256=self._dataset_sha256,
                ledger=self._ledger,
                model_spec=self._registry.model_spec,
                optimizer=self._hyperparameters,
                runtime_policy=RuntimePolicy(),
            )
            recovered = validate_worker_recovery_assignment(
                assignment,
                expectations,
                anchor=anchor,
                expected_rank=self._rank,
                expected_world_size=self._world_size,
            )
            candidate_model = FashionMLP(seed=self._model_seed)
            candidate_registry = TensorRegistry.from_model(
                candidate_model,
                model_spec=expectations.model_spec,
            )
            if candidate_registry != self._registry:
                raise WorkerRuntimeError(
                    "checkpoint recovery model registry differs from the worker"
                )
            load_model_chunks(candidate_model, candidate_registry, recovered.model_chunks)
            candidate_model_root = model_state_root(candidate_model, candidate_registry)
            candidate_states = tuple(recovered.owned_states)
            candidate_owner_root = owner_state_root(
                candidate_states,
                candidate_registry,
                self._hyperparameters,
                world_size=self._world_size,
                rank=self._rank,
                expected_step=recovered.global_step,
            )
            candidate_state_root = logical_run_state_root(
                run_id=self._run_id,
                config_sha256=self._config_sha256,
                dataset_sha256=self._dataset_sha256,
                model_schema_sha256=candidate_registry.model_schema_sha256,
                global_step=recovered.global_step,
                next_cursor_sha256=step_cursor_sha256(
                    epoch=recovered.next_cursor.epoch,
                    batch=recovered.next_cursor.batch,
                ),
                model_root=candidate_model_root,
                optimizer_root=recovered.optimizer_root,
            )
            if not (
                hmac.compare_digest(candidate_model_root, recovered.model_root)
                and hmac.compare_digest(candidate_owner_root, recovered.owner_root)
                and hmac.compare_digest(candidate_state_root, recovered.logical_root)
            ):
                raise WorkerRuntimeError(
                    "checkpoint recovery tensor state differs from authenticated roots"
                )
        except WorkerRuntimeError:
            raise
        except (AttributeError, TypeError, ValueError) as error:
            raise WorkerRuntimeError("checkpoint recovery assignment is invalid") from error

        self._model = candidate_model
        self._registry = candidate_registry
        self._owned_states = candidate_states
        self._committed_cursor = recovered.next_cursor
        self._committed_step = recovered.global_step
        self._committed_model_root = candidate_model_root
        self._committed_owner_state_root = candidate_owner_root
        self._committed_state_root = candidate_state_root
        self._recovery_installed = True

    def _require_phase(self, expected: WorkerPhase) -> None:
        if self._phase is not expected:
            raise WorkerRuntimeError(
                f"operation requires phase {expected.value!r}, current phase is {self._phase.value!r}"
            )

    def _require_control(
        self, message: ControlMessage, expected_kind: ControlKind
    ) -> dict[str, JSONValue]:
        if not isinstance(message, ControlMessage):
            raise WorkerRuntimeError("message must be a ControlMessage")
        if message.kind is not expected_kind:
            raise WorkerRuntimeError(f"expected {expected_kind.value} control message")
        document = message.document()
        return cast(dict[str, JSONValue], document["body"])

    def _assert_frozen_ledger_identity(self) -> None:
        actual = (
            self._ledger.ledger_sha256,
            self._ledger.config_sha256,
            self._ledger.dataset_sha256,
        )
        expected = (self._ledger_sha256, self._config_sha256, self._dataset_sha256)
        if actual != expected:
            raise WorkerRuntimeError("ledger identity changed after WorkerRuntime construction")

    def _step_plan_body(self, plan: BatchPlan) -> dict[str, JSONValue]:
        placement = plan.placements[self._rank]
        return {
            "cursor": {"batch": plan.cursor.batch, "epoch": plan.cursor.epoch},
            "cursor_sha256": step_cursor_sha256(epoch=plan.cursor.epoch, batch=plan.cursor.batch),
            "ledger_sha256": self._ledger_sha256,
            "model_root": self._committed_model_root,
            "next_cursor": {
                "batch": plan.next_cursor.batch,
                "epoch": plan.next_cursor.epoch,
            },
            "next_cursor_sha256": step_cursor_sha256(
                epoch=plan.next_cursor.epoch, batch=plan.next_cursor.batch
            ),
            "sample_ids": list(plan.sample_ids),
            "sample_ids_sha256": step_sample_ids_sha256(plan.sample_ids),
            "slot_indices": list(placement.slot_indices),
        }

    def prepare_step(self, message: ControlMessage, provider: SlotTensorProvider) -> ControlMessage:
        """Validate and differentiate this rank's separately materialized slots."""
        self._require_phase(WorkerPhase.IDLE)
        body = self._require_control(message, ControlKind.STEP_PLAN)
        self._assert_frozen_ledger_identity()
        try:
            provider_dataset = provider.dataset_sha256
            provider_config = provider.config_sha256
            provider_model_seed = provider.model_seed
            provider_adamw = provider.adamw
            materialize = provider.materialize_slot
        except AttributeError as error:
            raise WorkerRuntimeError(
                "provider must expose data/config/model/optimizer identity and materialize_slot"
            ) from error
        if (
            type(provider_dataset) is not str
            or not hmac.compare_digest(provider_dataset, self._dataset_sha256)
            or type(provider_config) is not str
            or not hmac.compare_digest(provider_config, self._config_sha256)
        ):
            raise WorkerRuntimeError("provider data/config identity does not match the ledger")
        if (
            type(provider_model_seed) is not int
            or provider_model_seed != self._model_seed
            or not isinstance(provider_adamw, AdamWHyperparameters)
            or provider_adamw != self._hyperparameters
        ):
            raise WorkerRuntimeError("provider model/optimizer identity does not match the worker")

        plan = self._ledger.plan(self._committed_cursor, world_size=self._world_size)
        if body != self._step_plan_body(plan):
            raise WorkerRuntimeError("STEP_PLAN does not match committed worker state and ledger")

        gradients: dict[int, SlotGradients] = {}
        storages: set[tuple[int, int]] = set()
        materializations: list[MaterializedSlot] = []
        for slot_index in plan.placements[self._rank].slot_indices:
            expected_ids = plan.slots[slot_index].sample_ids
            try:
                materialized = materialize(expected_ids)
                sample_ids = materialized.sample_ids
                inputs = materialized.inputs
                targets = materialized.targets
            except (AttributeError, TypeError) as error:
                raise WorkerRuntimeError(
                    "provider returned an invalid materialized slot"
                ) from error
            if type(sample_ids) is not tuple or sample_ids != expected_ids:
                raise WorkerRuntimeError("materialized slot sample IDs do not match STEP_PLAN")
            if not isinstance(inputs, torch.Tensor) or not isinstance(targets, torch.Tensor):
                raise WorkerRuntimeError("materialized inputs and targets must be tensors")
            identities = (_tensor_storage_identity(inputs), _tensor_storage_identity(targets))
            if identities[0] == identities[1] or any(
                identity in storages for identity in identities
            ):
                raise WorkerRuntimeError("every materialized slot tensor must own fresh storage")
            storages.update(identities)
            materializations.append(materialized)
            gradients[slot_index] = extract_slot_gradients(
                self._model,
                self._registry,
                inputs,
                targets,
                slot_index=slot_index,
            )

        pending_model = FashionMLP(seed=self._model_seed)
        load_model_chunks(
            pending_model, self._registry, _chunk_payloads(self._model, self._registry)
        )

        self._pending_plan = plan
        self._pending_step = self._committed_step + 1
        self._pending_model = pending_model
        self._pending_states = tuple(self._owned_states)
        self._slot_gradients = gradients
        self._phase = WorkerPhase.ACTIVE
        return ControlMessage(
            ControlKind.GRADIENT_READY,
            {
                "model_root": self._committed_model_root,
                "sample_ids_sha256": step_sample_ids_sha256(plan.sample_ids),
                "slot_indices": list(plan.placements[self._rank].slot_indices),
            },
        )

    def _maybe_enter_gather(self) -> None:
        expected_pulls = len(self._slot_gradients) * len(self._registry.chunks)
        states = self._pending_states
        if (
            self._phase is WorkerPhase.ACTIVE
            and len(self._served_pulls) == expected_pulls
            and states is not None
            and self._owner_state_index == len(states)
        ):
            self._phase = WorkerPhase.GATHER

    def expose_gradient(self, message: ControlMessage) -> TensorChunkMessage:
        """Return one exact locally assigned gradient chunk, at most once."""
        self._require_phase(WorkerPhase.ACTIVE)
        body = self._require_control(message, ControlKind.GRADIENT_PULL)
        ordinal = cast(int, body["chunk_ordinal"])
        slot_index = cast(int, body["slot_index"])
        chunk_id = cast(str, body["chunk_id"])
        if ordinal >= len(self._registry.chunks):
            raise WorkerRuntimeError("gradient pull chunk ordinal is outside the registry")
        chunk = self._registry.chunks[ordinal]
        if chunk.chunk_id != chunk_id:
            raise WorkerRuntimeError("gradient pull chunk identity mismatch")
        slot = self._slot_gradients.get(slot_index)
        if slot is None:
            raise WorkerRuntimeError("gradient pull names a slot not assigned to this rank")
        pull_identity = (slot_index, ordinal)
        if pull_identity in self._served_pulls:
            raise WorkerRuntimeError("gradient chunk was already exposed")
        payload = slot.chunks[ordinal]
        if payload.chunk_id != chunk.chunk_id:
            raise WorkerRuntimeError("stored slot gradient has a mismatched chunk identity")
        pending_step = self._pending_step
        if pending_step is None:
            raise WorkerRuntimeError("active transaction has no pending step")
        result = TensorChunkMessage(
            role=TensorRole.GRADIENT,
            chunk_id=chunk.chunk_id,
            chunk_ordinal=chunk.ordinal,
            global_step=pending_step,
            element_count=chunk.element_end - chunk.element_start,
            tensor=payload.payload,
            slot_index=slot_index,
        )
        self._served_pulls.add(pull_identity)
        self._maybe_enter_gather()
        return result

    def _current_owned_chunk_ordinal(self) -> int:
        ownership = balanced_ownership(len(self._registry.chunks), self._world_size)[self._rank]
        ordinal = ownership.start + self._owner_state_index
        if ordinal >= ownership.end:
            raise WorkerRuntimeError("all chunks owned by this rank were already updated")
        return ordinal

    def accept_relayed_gradient(
        self, message: TensorChunkMessage
    ) -> tuple[TensorChunkMessage, TensorChunkMessage, TensorChunkMessage] | None:
        """Accept canonical slots 0..11 for the current owned chunk and update it."""
        self._require_phase(WorkerPhase.ACTIVE)
        if not isinstance(message, TensorChunkMessage):
            raise WorkerRuntimeError("message must be a TensorChunkMessage")
        ordinal = self._current_owned_chunk_ordinal()
        chunk = self._registry.chunks[ordinal]
        pending_step = self._pending_step
        if message.role is not TensorRole.GRADIENT:
            raise WorkerRuntimeError("relayed tensor must have gradient role")
        if pending_step is None or message.global_step != pending_step:
            raise WorkerRuntimeError("relayed gradient has a stale or future step")
        if message.chunk_ordinal != ordinal or message.chunk_id != chunk.chunk_id:
            raise WorkerRuntimeError("relayed gradient names a non-current or nonowned chunk")
        element_count = chunk.element_end - chunk.element_start
        if message.element_count != element_count:
            raise WorkerRuntimeError("relayed gradient has the wrong element count")
        expected_slot = len(self._owner_contributions)
        if message.slot_index != expected_slot:
            raise WorkerRuntimeError("relayed gradients must arrive exactly in slot order 0..11")
        tensor_from_f32le(message.tensor, (element_count,))
        payload = ChunkPayload(chunk.chunk_id, message.tensor)
        candidate = [*self._owner_contributions, (expected_slot, payload)]
        if len(candidate) < LOGICAL_SLOT_COUNT:
            self._owner_contributions = candidate
            return None

        states = self._pending_states
        if states is None or self._owner_state_index >= len(states):
            raise WorkerRuntimeError("active transaction has no matching pending owner state")
        reduced = reduce_chunk_slot_gradients(tuple(candidate), chunk.chunk_id, self._registry)
        updated = adamw_owner_update(
            (states[self._owner_state_index],),
            (reduced,),
            self._registry,
            self._hyperparameters,
            expected_step=pending_step,
        )[0]
        messages = (
            TensorChunkMessage(
                TensorRole.PARAMETER,
                chunk.chunk_id,
                chunk.ordinal,
                pending_step,
                element_count,
                updated.parameter,
            ),
            TensorChunkMessage(
                TensorRole.FIRST_MOMENT,
                chunk.chunk_id,
                chunk.ordinal,
                pending_step,
                element_count,
                updated.first_moment,
            ),
            TensorChunkMessage(
                TensorRole.SECOND_MOMENT,
                chunk.chunk_id,
                chunk.ordinal,
                pending_step,
                element_count,
                updated.second_moment,
            ),
        )
        mutable_states = list(states)
        mutable_states[self._owner_state_index] = updated
        self._pending_states = tuple(mutable_states)
        self._owner_state_index += 1
        self._owner_contributions = []
        self._maybe_enter_gather()
        return messages

    def install_parameter(self, message: TensorChunkMessage) -> ControlMessage:
        """Install the next all-gather parameter chunk into the pending replica."""
        self._require_phase(WorkerPhase.GATHER)
        if not isinstance(message, TensorChunkMessage):
            raise WorkerRuntimeError("message must be a TensorChunkMessage")
        ordinal = len(self._installed_chunks)
        if ordinal >= len(self._registry.chunks):
            raise WorkerRuntimeError("all parameter chunks were already installed")
        chunk = self._registry.chunks[ordinal]
        pending_step = self._pending_step
        if message.role is not TensorRole.PARAMETER:
            raise WorkerRuntimeError("all-gather tensor must have parameter role")
        if pending_step is None or message.global_step != pending_step:
            raise WorkerRuntimeError("all-gather parameter has a stale or future step")
        if message.chunk_ordinal != ordinal or message.chunk_id != chunk.chunk_id:
            raise WorkerRuntimeError("parameter chunks must follow exact registry order")
        element_count = chunk.element_end - chunk.element_start
        if message.element_count != element_count:
            raise WorkerRuntimeError("all-gather parameter has the wrong element count")
        value = tensor_from_f32le(message.tensor, (element_count,))

        ownership = balanced_ownership(len(self._registry.chunks), self._world_size)[self._rank]
        if ownership.start <= ordinal < ownership.end:
            states = self._pending_states
            state_index = ordinal - ownership.start
            if states is None or not hmac.compare_digest(
                states[state_index].parameter, message.tensor
            ):
                raise WorkerRuntimeError("gathered owned parameter differs from owner update")

        pending_model = self._pending_model
        if pending_model is None:
            raise WorkerRuntimeError("gather transaction has no pending model")
        parameter = self._registry.parameter_for_chunk(pending_model, chunk.chunk_id)
        with torch.no_grad():
            flat = parameter.reshape(-1)
            flat[chunk.element_start : chunk.element_end].copy_(value)
        payload = ChunkPayload(chunk.chunk_id, message.tensor)
        self._installed_chunks.append(payload)

        if len(self._installed_chunks) == len(self._registry.chunks):
            gathered_root = model_state_root_from_chunks(
                tuple(self._installed_chunks), self._registry
            )
            if not hmac.compare_digest(
                gathered_root, model_state_root(pending_model, self._registry)
            ):
                raise WorkerRuntimeError("pending model does not match gathered chunk payloads")
            self._phase = WorkerPhase.READY
        return ControlMessage(
            ControlKind.INSTALL_ACK,
            {
                "chunk_id": chunk.chunk_id,
                "parameter_sha256": hashlib.sha256(message.tensor).hexdigest(),
            },
        )

    def produce_step_ready(self) -> ControlMessage:
        """Produce replica and owner roots after a complete parameter gather."""
        self._require_phase(WorkerPhase.READY)
        pending_model = self._pending_model
        pending_states = self._pending_states
        pending_plan = self._pending_plan
        pending_step = self._pending_step
        if (
            pending_model is None
            or pending_states is None
            or pending_plan is None
            or pending_step is None
            or len(self._installed_chunks) != len(self._registry.chunks)
        ):
            raise WorkerRuntimeError("ready transaction is incomplete")
        model_root_value = model_state_root(pending_model, self._registry)
        optimizer_root = owner_state_root(
            pending_states,
            self._registry,
            self._hyperparameters,
            world_size=self._world_size,
            rank=self._rank,
            expected_step=pending_step,
        )
        self._pending_model_root = model_root_value
        self._pending_owner_state_root = optimizer_root
        self._step_ready_produced = True
        return ControlMessage(
            ControlKind.STEP_READY,
            {"model_root": model_root_value, "owner_state_root": optimizer_root},
        )

    def commit(self, message: ControlMessage) -> ControlMessage:
        """Atomically promote pending model/state/cursor after an exact commit control."""
        self._require_phase(WorkerPhase.READY)
        body = self._require_control(message, ControlKind.STEP_COMMIT)
        plan = self._pending_plan
        pending_model = self._pending_model
        pending_states = self._pending_states
        pending_step = self._pending_step
        if (
            plan is None
            or pending_model is None
            or pending_states is None
            or pending_step is None
            or self._pending_model_root is None
            or self._pending_owner_state_root is None
            or not self._step_ready_produced
        ):
            raise WorkerRuntimeError("produce_step_ready must precede commit")
        expected_cursor = step_cursor_sha256(
            epoch=plan.next_cursor.epoch, batch=plan.next_cursor.batch
        )
        if not hmac.compare_digest(cast(str, body["next_cursor_sha256"]), expected_cursor):
            raise WorkerRuntimeError("STEP_COMMIT next cursor does not match pending plan")

        model_root_value = cast(str, body["model_root"])
        if not hmac.compare_digest(model_root_value, self._pending_model_root):
            raise WorkerRuntimeError("STEP_COMMIT model root does not match pending model")
        optimizer_root = cast(str, body["optimizer_root"])
        state_root = cast(str, body["state_root"])
        expected_state_root = logical_run_state_root(
            run_id=self._run_id,
            config_sha256=self._config_sha256,
            dataset_sha256=self._dataset_sha256,
            model_schema_sha256=self._registry.model_schema_sha256,
            global_step=pending_step,
            next_cursor_sha256=expected_cursor,
            model_root=self._pending_model_root,
            optimizer_root=optimizer_root,
        )
        if not hmac.compare_digest(state_root, expected_state_root):
            raise WorkerRuntimeError("STEP_COMMIT state root does not bind pending worker state")
        self._model = pending_model
        self._owned_states = pending_states
        self._committed_cursor = plan.next_cursor
        self._committed_step = pending_step
        self._committed_model_root = self._pending_model_root
        self._committed_owner_state_root = self._pending_owner_state_root
        self._committed_state_root = state_root
        self._clear_pending()
        return ControlMessage(ControlKind.STEP_COMMIT_ACK, {"state_root": state_root})

    def abort(self) -> None:
        """Discard every uncommitted value without changing committed state."""
        self._clear_pending()

    def _clear_pending(self) -> None:
        self._phase = WorkerPhase.IDLE
        self._pending_plan = None
        self._pending_step = None
        self._pending_model = None
        self._pending_states = None
        self._slot_gradients = {}
        self._served_pulls = set()
        self._owner_state_index = 0
        self._owner_contributions = []
        self._installed_chunks = []
        self._pending_model_root = None
        self._pending_owner_state_root = None
        self._step_ready_produced = False


__all__ = [
    "MaterializedSlot",
    "SlotTensorProvider",
    "WorkerPhase",
    "WorkerRuntime",
    "WorkerRuntimeError",
]
