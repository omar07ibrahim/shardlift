from __future__ import annotations

import hashlib
import struct
from dataclasses import replace
from types import SimpleNamespace
from typing import Any, NoReturn, cast

import pytest

import shardlift.coordinator_candidate as candidate_module
from shardlift.adamw import AdamWHyperparameters
from shardlift.canonical import JSONValue, decode_canonical_json, encode_canonical_json
from shardlift.coordinator_candidate import (
    MAX_PREPARED_CANDIDATE_BYTES,
    PREPARED_CANDIDATE_HEADER_MAX_BYTES,
    PREPARED_CANDIDATE_PREFIX_BYTES,
    PREPARED_CANDIDATE_STATE_BYTES,
    CoordinatorCandidateError,
    PreparedCandidateExpectations,
    decode_prepared_candidate,
    encode_prepared_candidate,
    prepared_candidate_sha256,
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

RUN_ID = "a" * 64
SESSION_ID = "b" * 32
CONFIG_SHA256 = "c" * 64
DATASET_SHA256 = "d" * 64
PRIOR_ROOT = "e" * 64
_PREFIX = struct.Struct(">8sHHIQ")


def _fixture(
    world_size: int = 4,
) -> tuple[PreparedCandidateExpectations, PreparedStepCandidate]:
    ledger = DataLedger(
        tuple(range(96)),
        run_seed=17,
        dataset_sha256=DATASET_SHA256,
        config_sha256=CONFIG_SHA256,
    )
    registry = StateRootRegistry(model_spec=ModelSpec())
    hyperparameters = AdamWHyperparameters()
    prior_cursor = ledger.initial_cursor()
    plan = ledger.plan(prior_cursor, world_size=world_size)
    states: list[TensorAdamWChunkState] = []
    for chunk in registry.chunks:
        count = chunk.element_end - chunk.element_start
        states.append(
            TensorAdamWChunkState(
                chunk_id=chunk.chunk_id,
                parameter=struct.pack("<f", 0.25) * count,
                first_moment=struct.pack("<f", 0.125) * count,
                second_moment=struct.pack("<f", 0.5) * count,
                step=1,
            )
        )
    frozen_states = tuple(states)
    model_chunks = tuple(ChunkPayload(state.chunk_id, state.parameter) for state in frozen_states)
    model_root = model_state_root_from_chunks(model_chunks, registry)
    optimizer_root = optimizer_state_root(frozen_states, registry, hyperparameters)
    training_root = training_state_root_from_payloads(
        model_chunks,
        frozen_states,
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
    expectations = PreparedCandidateExpectations(
        coordinator_pid=1234,
        run_id=RUN_ID,
        session_id=SESSION_ID,
        membership_epoch=9,
        world_size=world_size,
        config_sha256=CONFIG_SHA256,
        dataset_sha256=DATASET_SHA256,
        prior_global_step=0,
        prior_cursor=prior_cursor,
        prior_logical_root=PRIOR_ROOT,
        ledger=ledger,
        registry=registry,
        hyperparameters=hyperparameters,
    )
    candidate = PreparedStepCandidate(
        global_step=1,
        next_cursor=plan.next_cursor,
        states=frozen_states,
        model_root=model_root,
        optimizer_root=optimizer_root,
        training_root=training_root,
        logical_root=logical_root,
    )
    return expectations, candidate


def _wire_parts(encoded: bytes) -> tuple[dict[str, JSONValue], bytes]:
    magic, version, flags, header_length, body_length = _PREFIX.unpack_from(encoded)
    assert magic == b"SLCAND01"
    assert version == 1
    assert flags == 0
    header_end = _PREFIX.size + header_length
    decoded = decode_canonical_json(encoded[_PREFIX.size : header_end])
    assert isinstance(decoded, dict)
    body = encoded[header_end:]
    assert len(body) == body_length
    return decoded, body


def _rewrite(
    encoded: bytes,
    *,
    header_changes: dict[str, JSONValue] | None = None,
    body: bytes | None = None,
) -> bytes:
    document, original_body = _wire_parts(encoded)
    if header_changes:
        document.update(header_changes)
    replacement_body = original_body if body is None else body
    header = encode_canonical_json(document)
    return (
        _PREFIX.pack(b"SLCAND01", 1, 0, len(header), len(replacement_body))
        + header
        + replacement_body
    )


def _rewrite_body_with_digest(encoded: bytes, body: bytes) -> bytes:
    return _rewrite(
        encoded,
        header_changes={"state_payload_sha256": hashlib.sha256(body).hexdigest()},
        body=body,
    )


@pytest.mark.parametrize("world_size", [1, 3, 4, 12])
def test_candidate_round_trip_uses_exactly_three_raw_state_planes(
    world_size: int,
) -> None:
    expectations, candidate = _fixture(world_size)

    encoded = encode_prepared_candidate(candidate, expectations)
    decoded = decode_prepared_candidate(encoded, expectations)
    document, body = _wire_parts(encoded)

    parameter_bytes = sum(len(state.parameter) for state in candidate.states)
    assert parameter_bytes == 407_080
    assert len(body) == PREPARED_CANDIDATE_STATE_BYTES == parameter_bytes * 3
    assert document["state_payload_bytes"] == len(body)
    assert document["world_size"] == world_size
    assert decoded == candidate
    assert encode_prepared_candidate(decoded, expectations) == encoded
    assert prepared_candidate_sha256(encoded) == hashlib.sha256(encoded).hexdigest()
    assert len(encoded) <= MAX_PREPARED_CANDIDATE_BYTES
    assert PREPARED_CANDIDATE_PREFIX_BYTES == _PREFIX.size == 24


@pytest.mark.parametrize(
    "mutation",
    [
        "magic",
        "version",
        "flags",
        "zero_header",
        "header_cap_plus_one",
        "wrong_body_length",
        "truncated",
        "trailing",
    ],
)
def test_candidate_prefix_lengths_and_exact_eof_fail_closed(mutation: str) -> None:
    expectations, candidate = _fixture()
    encoded = encode_prepared_candidate(candidate, expectations)
    magic, version, flags, header_length, body_length = _PREFIX.unpack_from(encoded)
    if mutation == "magic":
        changed = (
            _PREFIX.pack(b"BADMAGIC", version, flags, header_length, body_length) + encoded[24:]
        )
    elif mutation == "version":
        changed = _PREFIX.pack(magic, 2, flags, header_length, body_length) + encoded[24:]
    elif mutation == "flags":
        changed = _PREFIX.pack(magic, version, 1, header_length, body_length) + encoded[24:]
    elif mutation == "zero_header":
        changed = _PREFIX.pack(magic, version, flags, 0, body_length) + encoded[24:]
    elif mutation == "header_cap_plus_one":
        changed = (
            _PREFIX.pack(
                magic,
                version,
                flags,
                PREPARED_CANDIDATE_HEADER_MAX_BYTES + 1,
                body_length,
            )
            + encoded[24:]
        )
    elif mutation == "wrong_body_length":
        changed = _PREFIX.pack(magic, version, flags, header_length, body_length - 1) + encoded[24:]
    elif mutation == "truncated":
        changed = encoded[:-1]
    else:
        changed = encoded + b"\0"

    with pytest.raises(CoordinatorCandidateError):
        decode_prepared_candidate(changed, expectations)


@pytest.mark.parametrize(
    "header_changes",
    [
        {"schema": "shardlift.coordinator.prepared-candidate.v2"},
        {"coordinator_pid": 4321},
        {"session_id": "f" * 32},
        {"membership_epoch": 10},
        {"prior_logical_root": "f" * 64},
        {"target_global_step": 2},
        {"next_cursor": {"batch": 0, "epoch": 0}},
        {"model_root": "f" * 64},
        {"state_payload_bytes": PREPARED_CANDIDATE_STATE_BYTES - 1},
        {"state_payload_sha256": "f" * 64},
        {"unknown": 1},
    ],
)
def test_candidate_header_is_closed_and_bound_to_trusted_context(
    header_changes: dict[str, JSONValue],
) -> None:
    expectations, candidate = _fixture()
    encoded = encode_prepared_candidate(candidate, expectations)
    changed = _rewrite(encoded, header_changes=header_changes)

    with pytest.raises(CoordinatorCandidateError):
        decode_prepared_candidate(changed, expectations)


def test_noncanonical_header_spelling_is_rejected() -> None:
    expectations, candidate = _fixture()
    encoded = encode_prepared_candidate(candidate, expectations)
    document, body = _wire_parts(encoded)
    canonical = encode_canonical_json(document)
    noncanonical = canonical.replace(b":", b": ", 1)
    changed = (
        _PREFIX.pack(
            b"SLCAND01",
            1,
            0,
            len(noncanonical),
            len(body),
        )
        + noncanonical
        + body
    )

    with pytest.raises(CoordinatorCandidateError, match="canonical"):
        decode_prepared_candidate(changed, expectations)


@pytest.mark.parametrize("mutation", ["bit_flip", "swap_p_m", "nan_p", "nan_m", "negative_v"])
def test_candidate_raw_state_is_independently_validated_after_payload_hash(
    mutation: str,
) -> None:
    expectations, candidate = _fixture()
    encoded = encode_prepared_candidate(candidate, expectations)
    _, original = _wire_parts(encoded)
    body = bytearray(original)
    first_chunk_bytes = len(candidate.states[0].parameter)
    if mutation == "bit_flip":
        body[0] ^= 1
    elif mutation == "swap_p_m":
        parameter = bytes(body[:first_chunk_bytes])
        moment = bytes(body[first_chunk_bytes : 2 * first_chunk_bytes])
        body[:first_chunk_bytes] = moment
        body[first_chunk_bytes : 2 * first_chunk_bytes] = parameter
    elif mutation == "nan_p":
        body[:4] = struct.pack("<f", float("nan"))
    elif mutation == "nan_m":
        body[first_chunk_bytes : first_chunk_bytes + 4] = struct.pack("<f", float("nan"))
    else:
        body[2 * first_chunk_bytes : 2 * first_chunk_bytes + 4] = struct.pack("<f", -1.0)
    changed = _rewrite_body_with_digest(encoded, bytes(body))

    with pytest.raises(CoordinatorCandidateError):
        decode_prepared_candidate(changed, expectations)


def test_encoder_rejects_wrong_step_cursor_roots_and_state_shape() -> None:
    expectations, candidate = _fixture()
    bad_values = (
        replace(candidate, global_step=2),
        replace(candidate, next_cursor=expectations.prior_cursor),
        replace(candidate, logical_root="f" * 64),
        replace(candidate, states=candidate.states[:-1]),
        replace(
            candidate,
            states=(replace(candidate.states[0], step=2), *candidate.states[1:]),
        ),
    )

    for value in bad_values:
        with pytest.raises(CoordinatorCandidateError):
            encode_prepared_candidate(value, expectations)


def test_decoder_rejects_a_valid_candidate_under_different_process_identity() -> None:
    expectations, candidate = _fixture()
    encoded = encode_prepared_candidate(candidate, expectations)

    for changed in (
        replace(expectations, coordinator_pid=1235),
        replace(expectations, session_id="f" * 32),
        replace(expectations, membership_epoch=10),
    ):
        with pytest.raises(CoordinatorCandidateError):
            decode_prepared_candidate(encoded, changed)


def test_candidate_wire_and_digest_reject_non_bytes_and_cap_plus_one() -> None:
    expectations, _ = _fixture()
    oversized = b"x" * (MAX_PREPARED_CANDIDATE_BYTES + 1)

    with pytest.raises(CoordinatorCandidateError):
        decode_prepared_candidate(oversized, expectations)
    with pytest.raises(CoordinatorCandidateError):
        decode_prepared_candidate(bytearray(b"x"), expectations)  # type: ignore[arg-type]
    with pytest.raises(CoordinatorCandidateError):
        prepared_candidate_sha256(b"")
    with pytest.raises(CoordinatorCandidateError):
        prepared_candidate_sha256(oversized)


def test_context_requires_frozen_registry_and_cursor_step_binding() -> None:
    expectations, _ = _fixture()

    with pytest.raises(CoordinatorCandidateError, match="prior_global_step"):
        replace(expectations, prior_global_step=1)
    with pytest.raises(CoordinatorCandidateError, match="frozen"):
        replace(
            expectations,
            registry=StateRootRegistry(model_spec=ModelSpec(), chunk_elements=2048),
        )
    tampered = StateRootRegistry(model_spec=ModelSpec())
    object.__setattr__(tampered, "chunks", tampered.chunks[:-1])
    with pytest.raises(CoordinatorCandidateError, match="frozen"):
        replace(expectations, registry=tampered)


def test_context_requires_revalidated_frozen_adamw_configuration() -> None:
    expectations, candidate = _fixture()

    with pytest.raises(CoordinatorCandidateError, match=r"frozen v0\.1 AdamW"):
        replace(
            expectations,
            hyperparameters=AdamWHyperparameters(learning_rate=0.5),
        )

    mutated = AdamWHyperparameters()
    object.__setattr__(mutated, "learning_rate", float("nan"))
    object.__setattr__(expectations, "hyperparameters", mutated)
    with pytest.raises(CoordinatorCandidateError, match=r"valid frozen v0\.1 AdamW"):
        encode_prepared_candidate(candidate, expectations)


def test_context_rejects_mutated_ledger_semantics_and_registry_digest() -> None:
    expectations, candidate = _fixture()
    encoded = encode_prepared_candidate(candidate, expectations)

    object.__setattr__(expectations.ledger, "_sample_ids", tuple(range(96, 192)))
    object.__setattr__(expectations.ledger, "_cached_epoch", None)
    object.__setattr__(expectations.ledger, "_cached_sample_order", None)
    with pytest.raises(CoordinatorCandidateError, match="ledger cached identity"):
        decode_prepared_candidate(encoded, expectations)

    fresh_expectations, fresh_candidate = _fixture()
    object.__setattr__(fresh_expectations.registry, "_model_schema_sha256", "f" * 64)
    with pytest.raises(CoordinatorCandidateError, match=r"frozen v0\.1 model layout"):
        encode_prepared_candidate(fresh_candidate, fresh_expectations)

    missing_snapshot, missing_snapshot_candidate = _fixture()
    object.__delattr__(missing_snapshot, "_ledger_identity")
    with pytest.raises(CoordinatorCandidateError, match="ledger snapshot is missing"):
        encode_prepared_candidate(missing_snapshot_candidate, missing_snapshot)


@pytest.mark.parametrize(
    ("value", "helper", "message"),
    [
        (True, "integer", "plain integer"),
        (-1, "integer", "plain integer"),
        (object(), "digest", "lowercase hexadecimal"),
        ("a" * 63, "digest", "lowercase hexadecimal"),
        ("A" * 64, "digest", "lowercase hexadecimal"),
        (object(), "cursor", "exact cursor object"),
        ({"epoch": 0}, "cursor", "schema is not closed"),
    ],
)
def test_scalar_and_cursor_helpers_reject_nonexact_closed_values(
    value: object,
    helper: str,
    message: str,
) -> None:
    with pytest.raises(CoordinatorCandidateError, match=message):
        if helper == "integer":
            candidate_module._plain_integer(value, name="field", minimum=0, maximum=10)
        elif helper == "digest":
            candidate_module._digest(value, name="field")
        else:
            candidate_module._cursor(value, name="field")


def test_ledger_snapshot_requires_exact_immutable_and_usable_semantics() -> None:
    with pytest.raises(CoordinatorCandidateError, match="exact DataLedger"):
        candidate_module._ledger_snapshot(cast(DataLedger, object()))

    mutable_ids = DataLedger(
        tuple(range(96)),
        run_seed=17,
        dataset_sha256=DATASET_SHA256,
        config_sha256=CONFIG_SHA256,
    )
    object.__setattr__(mutable_ids, "_sample_ids", list(range(96)))
    with pytest.raises(CoordinatorCandidateError, match="immutable integer tuple"):
        candidate_module._ledger_snapshot(mutable_ids)

    unusable = DataLedger(
        tuple(range(96)),
        run_seed=17,
        dataset_sha256=DATASET_SHA256,
        config_sha256=CONFIG_SHA256,
    )
    object.__setattr__(unusable, "_sample_ids", (0,) * 96)
    with pytest.raises(CoordinatorCandidateError, match="identity is not usable") as caught:
        candidate_module._ledger_snapshot(unusable)
    assert isinstance(caught.value.__cause__, (TypeError, ValueError))


def test_expectations_exact_type_and_session_snapshot_fail_closed() -> None:
    expectations, _candidate = _fixture()

    class DerivedExpectations(PreparedCandidateExpectations):
        pass

    with pytest.raises(CoordinatorCandidateError, match="exact v1 type"):
        DerivedExpectations(
            coordinator_pid=expectations.coordinator_pid,
            run_id=expectations.run_id,
            session_id=expectations.session_id,
            membership_epoch=expectations.membership_epoch,
            world_size=expectations.world_size,
            config_sha256=expectations.config_sha256,
            dataset_sha256=expectations.dataset_sha256,
            prior_global_step=expectations.prior_global_step,
            prior_cursor=expectations.prior_cursor,
            prior_logical_root=expectations.prior_logical_root,
            ledger=expectations.ledger,
            registry=expectations.registry,
            hyperparameters=expectations.hyperparameters,
        )

    with pytest.raises(CoordinatorCandidateError, match="session fence is invalid") as caught:
        replace(expectations, world_size=0)
    assert isinstance(caught.value.__cause__, (TypeError, ValueError))

    different_ledger = DataLedger(
        tuple(range(96, 192)),
        run_seed=expectations.ledger.run_seed,
        dataset_sha256=expectations.dataset_sha256,
        config_sha256=expectations.config_sha256,
    )
    object.__setattr__(expectations, "ledger", different_ledger)
    with pytest.raises(CoordinatorCandidateError, match="identity changed after"):
        expectations.__post_init__()


def test_expectations_reject_exact_type_layout_optimizer_and_binding_mutations() -> None:
    expectations, _candidate = _fixture()
    object.__setattr__(expectations, "registry", object())
    with pytest.raises(CoordinatorCandidateError, match="exact StateRootRegistry"):
        expectations.__post_init__()

    expectations, _candidate = _fixture()
    broken_registry = StateRootRegistry(model_spec=ModelSpec())
    object.__delattr__(broken_registry, "chunks")
    object.__setattr__(expectations, "registry", broken_registry)
    with pytest.raises(CoordinatorCandidateError, match="valid frozen") as caught:
        expectations.__post_init__()
    assert isinstance(caught.value.__cause__, (AttributeError, TypeError, ValueError))

    expectations, _candidate = _fixture()
    object.__setattr__(expectations, "hyperparameters", object())
    with pytest.raises(CoordinatorCandidateError, match="exact AdamWHyperparameters"):
        expectations.__post_init__()

    expectations, _candidate = _fixture()
    with pytest.raises(CoordinatorCandidateError, match="do not bind the data ledger"):
        replace(expectations, config_sha256="f" * 64)

    expectations, _candidate = _fixture()
    object.__setattr__(expectations, "prior_cursor", object())
    with pytest.raises(CoordinatorCandidateError, match="exact LedgerCursor"):
        expectations.__post_init__()

    expectations, _candidate = _fixture()
    invalid_cursor = type(expectations.prior_cursor)(epoch=0, batch=1)
    object.__setattr__(expectations, "prior_cursor", invalid_cursor)
    with pytest.raises(CoordinatorCandidateError, match="invalid for the ledger") as caught:
        expectations.__post_init__()
    assert isinstance(caught.value.__cause__, (TypeError, ValueError))


def test_public_entrypoints_reject_nonexact_context_and_candidate_types() -> None:
    expectations, candidate = _fixture()
    with pytest.raises(CoordinatorCandidateError, match="exact PreparedCandidateExpectations"):
        encode_prepared_candidate(candidate, cast(Any, object()))
    with pytest.raises(CoordinatorCandidateError, match="exact PreparedStepCandidate"):
        candidate_module._candidate_body(cast(Any, object()), expectations)


def test_candidate_body_rejects_nonexact_cursor_state_and_root_claim_types() -> None:
    expectations, candidate = _fixture()
    with pytest.raises(CoordinatorCandidateError, match="next cursor"):
        encode_prepared_candidate(
            replace(candidate, next_cursor=cast(Any, object())),
            expectations,
        )
    with pytest.raises(CoordinatorCandidateError, match="states do not cover"):
        encode_prepared_candidate(
            replace(candidate, states=cast(Any, list(candidate.states))),
            expectations,
        )
    with pytest.raises(CoordinatorCandidateError, match="exact TensorAdamWChunkState"):
        encode_prepared_candidate(
            replace(candidate, states=(cast(Any, object()), *candidate.states[1:])),
            expectations,
        )
    with pytest.raises(CoordinatorCandidateError, match="roots do not match"):
        encode_prepared_candidate(
            replace(candidate, model_root=cast(Any, object())),
            expectations,
        )


def test_candidate_root_and_header_failures_are_normalized(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    expectations, candidate = _fixture()
    root_failure = ValueError("private root detail")

    def fail_model_root(*args: object, **kwargs: object) -> str:
        del args, kwargs
        raise root_failure

    real_model_root = model_state_root_from_chunks
    monkeypatch.setattr(candidate_module, "model_state_root_from_chunks", fail_model_root)
    with pytest.raises(CoordinatorCandidateError, match="roots cannot be recomputed") as caught:
        encode_prepared_candidate(candidate, expectations)
    assert caught.value.__cause__ is root_failure

    monkeypatch.setattr(candidate_module, "model_state_root_from_chunks", real_model_root)
    monkeypatch.setattr(
        candidate_module,
        "PREPARED_CANDIDATE_STATE_BYTES",
        PREPARED_CANDIDATE_STATE_BYTES + 1,
    )
    with pytest.raises(CoordinatorCandidateError, match="raw state length differs"):
        encode_prepared_candidate(candidate, expectations)

    monkeypatch.setattr(
        candidate_module,
        "PREPARED_CANDIDATE_STATE_BYTES",
        PREPARED_CANDIDATE_STATE_BYTES,
    )
    header_failure = ValueError("private header detail")

    def fail_header(*args: object, **kwargs: object) -> bytes:
        del args, kwargs
        raise header_failure

    monkeypatch.setattr(candidate_module, "encode_canonical_json", fail_header)
    with pytest.raises(CoordinatorCandidateError, match="header cannot be encoded") as caught:
        encode_prepared_candidate(candidate, expectations)
    assert caught.value.__cause__ is header_failure


def test_decoder_normalizes_prefix_and_rejects_nonobject_or_unconsumed_body(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    expectations, candidate = _fixture()
    encoded = encode_prepared_candidate(candidate, expectations)
    _document, body = _wire_parts(encoded)
    list_header = encode_canonical_json([])
    nonobject = (
        _PREFIX.pack(
            b"SLCAND01",
            1,
            0,
            len(list_header),
            len(body),
        )
        + list_header
        + body
    )
    with pytest.raises(CoordinatorCandidateError, match="header must be an object"):
        decode_prepared_candidate(nonobject, expectations)

    real_prefix = candidate_module._PREFIX

    class BrokenPrefix:
        size = PREPARED_CANDIDATE_PREFIX_BYTES

        @staticmethod
        def unpack_from(value: bytes) -> NoReturn:
            del value
            raise struct.error("injected prefix failure")

    monkeypatch.setattr(candidate_module, "_PREFIX", BrokenPrefix)
    with pytest.raises(CoordinatorCandidateError, match="prefix is truncated") as caught:
        decode_prepared_candidate(encoded, expectations)
    assert isinstance(caught.value.__cause__, struct.error)

    monkeypatch.setattr(candidate_module, "_PREFIX", real_prefix)
    incomplete_registry = SimpleNamespace(chunks=expectations.registry.chunks[:-1])
    incomplete_context = SimpleNamespace(registry=incomplete_registry)
    monkeypatch.setattr(
        candidate_module,
        "_validate_context",
        lambda value: incomplete_context,
    )
    with pytest.raises(CoordinatorCandidateError, match="body was not consumed exactly"):
        decode_prepared_candidate(encoded, expectations)
