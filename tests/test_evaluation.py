from __future__ import annotations

import hashlib
import math
import struct
from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch
from helpers.checkpoint_fixture import make_candidate, make_latest
from torch.nn import functional as torch_functional

import shardlift.evaluation as evaluation_module
import shardlift.tensor_runtime as tensor_runtime_module
from shardlift.canonical import JSONValue, decode_canonical_json, encode_canonical_json
from shardlift.checkpoint_authority import (
    CheckpointCandidate,
    CheckpointExpectations,
    VerifiedCheckpointHead,
    finalize_recovery,
    select_authority,
)
from shardlift.checkpoint_schema import (
    ManifestRoots,
    manifest_sha256,
    object_sha256,
)
from shardlift.evaluation import (
    EVALUATION_BATCH_SIZE,
    EVALUATION_SCHEMA,
    FIXED_PROBE_COUNT,
    FIXED_PROBE_SAMPLE_IDS,
    FIXED_PROBE_TARGETS,
    MAX_EVALUATION_EVIDENCE_BYTES,
    EvaluationError,
    EvaluationEvidence,
    decode_evaluation_evidence,
    encode_evaluation_evidence,
    evaluate_verified_checkpoint,
    verify_evaluation_evidence,
)
from shardlift.fashion_mnist import (
    FASHION_MNIST_COMMIT,
    IMAGE_COLUMNS,
    IMAGE_ROWS,
    TEST_IMAGES_RESOURCE,
    FashionMNISTDataset,
    FashionMNISTSplit,
)
from shardlift.ledger import DataLedger, LedgerCursor, step_cursor_sha256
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
from shardlift.workload import FashionMNISTWorkload

_RUN_ID = "a" * 64
_TRAIN_COUNT = 60_000
_TEST_COUNT = TEST_IMAGES_RESOURCE.expected_count
_FEATURE_COUNT = IMAGE_ROWS * IMAGE_COLUMNS
_CACHE_PATH = Path("/bounded/evaluation-cache")


def _train_split(*, first_pixel: int = 0, first_label: int = 0) -> FashionMNISTSplit:
    pixel_count = _TRAIN_COUNT * _FEATURE_COUNT
    pixels = (
        bytes(pixel_count) if first_pixel == 0 else bytes((first_pixel,)) + bytes(pixel_count - 1)
    )
    labels = bytearray(index % 10 for index in range(_TRAIN_COUNT))
    labels[0] = first_label
    return FashionMNISTSplit(
        name="train",
        count=_TRAIN_COUNT,
        rows=IMAGE_ROWS,
        columns=IMAGE_COLUMNS,
        pixels=pixels,
        labels=bytes(labels),
    )


def _test_labels() -> bytes:
    remaining = [1_000] * 10
    labels = list(FIXED_PROBE_TARGETS)
    for label in FIXED_PROBE_TARGETS:
        remaining[label] -= 1
    for label, count in enumerate(remaining):
        labels.extend((label,) * count)
    assert len(labels) == _TEST_COUNT
    assert tuple(labels.count(label) for label in range(10)) == (1_000,) * 10
    return bytes(labels)


def _class_bias_candidate(
    expectations: CheckpointExpectations,
    biases: tuple[float, ...],
) -> CheckpointCandidate:
    if len(biases) != 10:
        raise ValueError("oracle requires exactly ten class biases")
    base = make_candidate(
        expectations,
        generation=0,
        cursor=LedgerCursor(0, 0),
        parameter_value=0.0,
        first_moment_value=0.0,
        second_moment_value=0.0,
    )
    registry = StateRootRegistry(model_spec=expectations.model_spec, chunk_elements=4096)
    bias_chunk = next(chunk for chunk in registry.chunks if chunk.parameter_name == "fc2.bias")
    bias_payload = struct.pack("<10f", *biases)
    objects = list(base.objects)
    parameter_index = bias_chunk.ordinal * 3
    objects[parameter_index] = replace(objects[parameter_index], payload=bias_payload)
    manifest_chunks = list(base.manifest.chunks)
    manifest_chunks[bias_chunk.ordinal] = replace(
        manifest_chunks[bias_chunk.ordinal],
        parameter_object_sha256=object_sha256(objects[parameter_index]),
    )

    model_chunks: list[ChunkPayload] = []
    states: list[TensorAdamWChunkState] = []
    for chunk in registry.chunks:
        parameter, first_moment, second_moment = objects[chunk.ordinal * 3 : chunk.ordinal * 3 + 3]
        model_chunks.append(ChunkPayload(chunk.chunk_id, parameter.payload))
        states.append(
            TensorAdamWChunkState(
                chunk.chunk_id,
                parameter.payload,
                first_moment.payload,
                second_moment.payload,
                0,
            )
        )
    frozen_chunks = tuple(model_chunks)
    frozen_states = tuple(states)
    model_root = model_state_root_from_chunks(frozen_chunks, registry)
    optimizer_root = optimizer_state_root(frozen_states, registry, expectations.optimizer)
    training_root = training_state_root_from_payloads(
        frozen_chunks,
        frozen_states,
        registry,
        expectations.optimizer,
    )
    logical_root = logical_run_state_root(
        run_id=expectations.run_id,
        config_sha256=expectations.config_sha256,
        dataset_sha256=expectations.dataset_sha256,
        model_schema_sha256=registry.model_schema_sha256,
        global_step=0,
        next_cursor_sha256=step_cursor_sha256(epoch=0, batch=0),
        model_root=model_root,
        optimizer_root=optimizer_root,
    )
    manifest = replace(
        base.manifest,
        roots=ManifestRoots(
            model_state_sha256=model_root,
            optimizer_state_sha256=optimizer_root,
            training_state_sha256=training_root,
            logical_state_sha256=logical_root,
        ),
        chunks=tuple(manifest_chunks),
    )
    commit = replace(
        base.commit,
        manifest_sha256=manifest_sha256(manifest),
        state_root_sha256=logical_root,
    )
    return CheckpointCandidate(commit=commit, manifest=manifest, objects=tuple(objects))


@pytest.fixture(scope="module")
def evaluation_case() -> tuple[
    VerifiedCheckpointHead,
    CheckpointExpectations,
    FashionMNISTWorkload,
    FashionMNISTDataset,
]:
    train = _train_split()
    workload = FashionMNISTWorkload(
        train,
        tuple(range(_TRAIN_COUNT)),
        run_seed=17,
        model_seed=29,
    )
    ledger = DataLedger(
        workload.sample_ids,
        run_seed=workload.run_seed,
        dataset_sha256=workload.dataset_sha256,
        config_sha256=workload.config_sha256,
    )
    expectations = CheckpointExpectations(
        run_id=_RUN_ID,
        config_sha256=workload.config_sha256,
        dataset_sha256=workload.dataset_sha256,
        ledger=ledger,
    )
    candidate = make_candidate(
        expectations,
        generation=0,
        cursor=LedgerCursor(0, 0),
        parameter_value=0.0,
        first_moment_value=0.0,
        second_moment_value=0.0,
    )
    authority = select_authority((candidate,), expectations)
    head = finalize_recovery(authority, make_latest(candidate))
    assert type(head) is VerifiedCheckpointHead

    test = FashionMNISTSplit(
        name="test",
        count=_TEST_COUNT,
        rows=IMAGE_ROWS,
        columns=IMAGE_COLUMNS,
        pixels=bytes(_TEST_COUNT * _FEATURE_COUNT),
        labels=_test_labels(),
    )
    dataset = FashionMNISTDataset(
        source_commit=FASHION_MNIST_COMMIT,
        train=train,
        test=test,
    )
    return head, expectations, workload, dataset


@pytest.fixture(scope="module")
def evidence(
    evaluation_case: tuple[
        VerifiedCheckpointHead,
        CheckpointExpectations,
        FashionMNISTWorkload,
        FashionMNISTDataset,
    ],
) -> EvaluationEvidence:
    head, expectations, workload, dataset = evaluation_case
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(evaluation_module, "load_fashion_mnist", lambda path: dataset)
        return evaluate_verified_checkpoint(head, expectations, workload, _CACHE_PATH)


def _walk_json(value: JSONValue) -> Iterator[JSONValue]:
    yield value
    if type(value) is list:
        for item in value:
            yield from _walk_json(item)
    elif type(value) is dict:
        for item in value.values():
            yield from _walk_json(item)


def _evidence_record(evidence: EvaluationEvidence) -> dict[str, JSONValue]:
    decoded = decode_canonical_json(encode_evaluation_evidence(evidence))
    assert type(decoded) is dict
    return decoded


def _set_first_logit(record: dict[str, JSONValue], value: str) -> None:
    probes = cast(dict[str, JSONValue], record["fixed_probes"])
    logits = cast(dict[str, JSONValue], probes["logits"])
    rows = cast(list[JSONValue], logits["float_hex"])
    first_row = cast(list[JSONValue], rows[0])
    first_row[0] = value


def _set_all_probe_predictions(record: dict[str, JSONValue], prediction: int) -> None:
    probes = cast(dict[str, JSONValue], record["fixed_probes"])
    logits = cast(dict[str, JSONValue], probes["logits"])
    rows = cast(list[JSONValue], logits["float_hex"])
    payload = bytearray()
    for raw_row in rows:
        row = cast(list[JSONValue], raw_row)
        row[prediction] = "0x1.0000000000000p+0"
        for raw_value in row:
            payload.extend(struct.pack("<f", float.fromhex(cast(str, raw_value))))
    probes["predictions"] = [prediction] * FIXED_PROBE_COUNT
    logits["sha256"] = hashlib.sha256(payload).hexdigest()


def _recording_loader(
    calls: list[object],
    result: FashionMNISTDataset,
) -> Callable[[object], FashionMNISTDataset]:
    def loader(path: object) -> FashionMNISTDataset:
        calls.append(path)
        return result

    return loader


def _tiny_test_split(*, count: int = 2) -> FashionMNISTSplit:
    return FashionMNISTSplit(
        name="test",
        count=count,
        rows=IMAGE_ROWS,
        columns=IMAGE_COLUMNS,
        pixels=bytes(count * _FEATURE_COUNT),
        labels=bytes(index % 10 for index in range(count)),
    )


class _ZeroLogitModel:
    def __init__(self) -> None:
        self.eval_called = False

    def eval(self) -> None:
        self.eval_called = True

    def __call__(self, inputs: torch.Tensor) -> torch.Tensor:
        return torch.zeros(
            (inputs.shape[0], 10),
            dtype=torch.float32,
            device="cpu",
        )


def _install_tiny_evaluation_boundary(
    monkeypatch: pytest.MonkeyPatch,
    *,
    split: FashionMNISTSplit | None = None,
    model: object | None = None,
    registry_matches: bool = True,
    loaded_model_root: str | None = None,
) -> tuple[
    VerifiedCheckpointHead,
    CheckpointExpectations,
    FashionMNISTWorkload,
]:
    selected_split = _tiny_test_split() if split is None else split
    expected_model_root = "1" * 64
    trusted_expectations = SimpleNamespace(model_spec=ModelSpec())
    runtime_head = SimpleNamespace(
        manifest=SimpleNamespace(
            roots=SimpleNamespace(model_state_sha256=expected_model_root),
        ),
        object_state=SimpleNamespace(model_chunks=()),
    )
    rebuilt_workload = SimpleNamespace(model_seed=29)
    selected_model = _ZeroLogitModel() if model is None else model
    registry = SimpleNamespace(
        model_spec=(trusted_expectations.model_spec if registry_matches else object()),
    )
    raw_head = cast(VerifiedCheckpointHead, object())
    raw_expectations = cast(CheckpointExpectations, object())
    raw_workload = cast(FashionMNISTWorkload, object())
    loaded_dataset = object()

    monkeypatch.setattr(
        evaluation_module,
        "_snapshot_workload",
        lambda actual: (
            rebuilt_workload if actual is raw_workload else pytest.fail("unexpected workload")
        ),
    )
    monkeypatch.setattr(
        evaluation_module,
        "validate_recovery_inputs",
        lambda actual: (
            SimpleNamespace(expectations=trusted_expectations)
            if actual is raw_expectations
            else pytest.fail("unexpected expectations")
        ),
    )
    monkeypatch.setattr(
        evaluation_module,
        "validate_verified_checkpoint_head",
        lambda actual_head, actual_expectations: (
            runtime_head
            if actual_head is raw_head and actual_expectations is trusted_expectations
            else pytest.fail("unexpected checkpoint validation")
        ),
    )
    monkeypatch.setattr(
        evaluation_module,
        "_validate_workload_binding",
        lambda actual_workload, actual_expectations: (
            None
            if actual_workload is rebuilt_workload and actual_expectations is trusted_expectations
            else pytest.fail("unexpected workload binding")
        ),
    )
    monkeypatch.setattr(evaluation_module, "load_fashion_mnist", lambda path: loaded_dataset)
    monkeypatch.setattr(
        evaluation_module,
        "_snapshot_loaded_dataset",
        lambda actual_dataset, actual_workload: (
            selected_split
            if actual_dataset is loaded_dataset and actual_workload is rebuilt_workload
            else pytest.fail("unexpected dataset snapshot")
        ),
    )
    monkeypatch.setattr(
        tensor_runtime_module,
        "configure_deterministic_torch",
        lambda seed: None,
    )
    monkeypatch.setattr(tensor_runtime_module, "FashionMLP", lambda *, seed: selected_model)

    class RegistryFactory:
        @staticmethod
        def from_model(actual_model: object) -> object:
            assert actual_model is selected_model
            return registry

    monkeypatch.setattr(tensor_runtime_module, "TensorRegistry", RegistryFactory)
    monkeypatch.setattr(
        tensor_runtime_module,
        "load_model_chunks",
        lambda actual_model, actual_registry, chunks: None,
    )
    monkeypatch.setattr(
        tensor_runtime_module,
        "model_state_root",
        lambda actual_model, actual_registry: (
            expected_model_root if loaded_model_root is None else loaded_model_root
        ),
    )
    return raw_head, raw_expectations, raw_workload


def test_evaluation_calls_loader_once_with_exact_cache_path_after_trust_validation(
    evidence: EvaluationEvidence,
    evaluation_case: tuple[
        VerifiedCheckpointHead,
        CheckpointExpectations,
        FashionMNISTWorkload,
        FashionMNISTDataset,
    ],
) -> None:
    head, expectations, workload, dataset = evaluation_case
    selected_cache = Path("relative-cache-sentinel")
    calls: list[object] = []

    def loader(path: object) -> FashionMNISTDataset:
        calls.append(path)
        assert path is selected_cache
        return dataset

    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(evaluation_module, "load_fashion_mnist", loader)
        repeated = evaluate_verified_checkpoint(head, expectations, workload, selected_cache)
    assert calls == [selected_cache]
    assert repeated.sha256 == evidence.sha256


def test_zero_state_full_split_metrics_match_independent_oracle(
    evidence: EvaluationEvidence,
) -> None:
    assert evidence.sample_count == 10_000
    assert evidence.correct_count == 1_000
    assert evidence.confusion_matrix == tuple(
        tuple(1_000 if predicted == 0 else 0 for predicted in range(10)) for _actual in range(10)
    )
    assert float.fromhex(evidence.accuracy_hex) == 0.1

    rounded_log_ten = struct.unpack("<f", struct.pack("<f", math.log(10.0)))[0]
    assert float.fromhex(evidence.loss_hex) == rounded_log_ten
    expected_per_class = (2.0 / 11.0,) + (0.0,) * 9
    assert tuple(map(float.fromhex, evidence.per_class_f1_hex)) == expected_per_class
    assert float.fromhex(evidence.macro_f1_hex) == math.fsum(expected_per_class) / 10


def test_class_dependent_restored_state_matches_nonuniform_end_to_end_oracle(
    evaluation_case: tuple[
        VerifiedCheckpointHead,
        CheckpointExpectations,
        FashionMNISTWorkload,
        FashionMNISTDataset,
    ],
) -> None:
    _head, expectations, workload, dataset = evaluation_case
    biases = tuple(float(index - 4) for index in range(10))
    candidate = _class_bias_candidate(expectations, biases)
    authority = select_authority((candidate,), expectations)
    head = finalize_recovery(authority, make_latest(candidate))
    assert type(head) is VerifiedCheckpointHead
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(evaluation_module, "load_fashion_mnist", lambda path: dataset)
        actual = evaluate_verified_checkpoint(head, expectations, workload, _CACHE_PATH)

    expected_row = struct.pack("<10f", *biases)
    assert actual.probe_logits_f32le == expected_row * FIXED_PROBE_COUNT
    assert actual.probe_predictions == (9,) * FIXED_PROBE_COUNT
    assert actual.confusion_matrix == tuple(
        tuple(1_000 if predicted == 9 else 0 for predicted in range(10)) for _actual in range(10)
    )
    assert float.fromhex(actual.accuracy_hex) == 0.1
    expected_f1 = (0.0,) * 9 + (2.0 / 11.0,)
    assert tuple(map(float.fromhex, actual.per_class_f1_hex)) == expected_f1
    assert float.fromhex(actual.macro_f1_hex) == math.fsum(expected_f1) / 10
    maximum = max(biases)
    log_sum_exp = maximum + math.log(math.fsum(math.exp(value - maximum) for value in biases))
    expected_loss = log_sum_exp - math.fsum(biases) / 10
    assert float.fromhex(actual.loss_hex) == pytest.approx(expected_loss, abs=2e-6)


def test_fixed_probe_logits_are_exact_fp32le_and_first_index_argmax(
    evidence: EvaluationEvidence,
) -> None:
    expected_logits = b"\x00" * (FIXED_PROBE_COUNT * 10 * 4)
    assert evidence.probe_sample_ids == tuple(range(128)) == FIXED_PROBE_SAMPLE_IDS
    assert evidence.probe_targets == FIXED_PROBE_TARGETS
    assert evidence.probe_predictions == (0,) * 128
    assert evidence.probe_logits_f32le == expected_logits
    assert evidence.probe_logits_sha256 == hashlib.sha256(expected_logits).hexdigest()
    assert evidence.probe_logits_hex == (("0x0.0p+0",) * 10,) * 128
    assert hashlib.sha256(bytes(FIXED_PROBE_TARGETS)).hexdigest() == (
        "01a998061a61eb73b466acd4043bf485e9d943c7441d8e0455bda39a3fedab11"
    )


def test_canonical_evidence_contains_no_json_float_and_binds_every_identity(
    evidence: EvaluationEvidence,
    evaluation_case: tuple[
        VerifiedCheckpointHead,
        CheckpointExpectations,
        FashionMNISTWorkload,
        FashionMNISTDataset,
    ],
) -> None:
    head, expectations, _workload, dataset = evaluation_case
    encoded = encode_evaluation_evidence(evidence)
    assert encoded == encode_evaluation_evidence(evidence)
    assert evidence.sha256 == hashlib.sha256(encoded).hexdigest()
    decoded = decode_canonical_json(encoded)
    assert not any(type(item) is float for item in _walk_json(decoded))
    assert type(decoded) is dict
    record = decoded
    contract = cast(dict[str, JSONValue], record["contract"])
    dataset_record = cast(dict[str, JSONValue], record["dataset"])
    assert record["schema"] == EVALUATION_SCHEMA
    assert contract["batch_size"] == EVALUATION_BATCH_SIZE
    assert record["source_checkpoint"] == {
        "commit_sha256": head.head.commit_sha256,
        "config_sha256": expectations.config_sha256,
        "dataset_sha256": expectations.dataset_sha256,
        "generation": head.manifest.generation,
        "global_step": head.manifest.global_step,
        "logical_state_sha256": head.manifest.roots.logical_state_sha256,
        "manifest_sha256": head.head.verified_manifest.manifest_sha256,
        "model_schema_sha256": head.manifest.model_schema_sha256,
        "model_state_sha256": head.manifest.roots.model_state_sha256,
        "optimizer_state_sha256": head.manifest.roots.optimizer_state_sha256,
        "run_id": _RUN_ID,
        "training_state_sha256": head.manifest.roots.training_state_sha256,
    }
    assert dataset_record["content"] == {
        "labels_sha256": hashlib.sha256(dataset.test.labels).hexdigest(),
        "pixels_sha256": hashlib.sha256(dataset.test.pixels).hexdigest(),
    }


def test_strict_decoder_round_trips_to_new_sealed_evidence(evidence: EvaluationEvidence) -> None:
    encoded = encode_evaluation_evidence(evidence)
    decoded = decode_evaluation_evidence(encoded)
    assert decoded is not evidence
    assert type(decoded) is EvaluationEvidence
    assert encode_evaluation_evidence(decoded) == encoded
    assert decoded.sha256 == evidence.sha256
    assert decoded.probe_logits_f32le == evidence.probe_logits_f32le
    assert evidence.produced_by_evaluator
    assert not decoded.produced_by_evaluator


def test_deep_verifier_recomputes_decoded_evidence_against_trusted_inputs(
    evidence: EvaluationEvidence,
    evaluation_case: tuple[
        VerifiedCheckpointHead,
        CheckpointExpectations,
        FashionMNISTWorkload,
        FashionMNISTDataset,
    ],
) -> None:
    head, expectations, workload, dataset = evaluation_case
    decoded = decode_evaluation_evidence(encode_evaluation_evidence(evidence))
    calls: list[object] = []
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(
            evaluation_module,
            "load_fashion_mnist",
            _recording_loader(calls, dataset),
        )
        verified = verify_evaluation_evidence(
            decoded,
            head,
            expectations,
            workload,
            _CACHE_PATH,
        )
    assert calls == [_CACHE_PATH]
    assert verified.produced_by_evaluator
    assert encode_evaluation_evidence(verified) == encode_evaluation_evidence(evidence)


def test_structurally_decoded_metrics_are_not_trusted_without_recomputation(
    evidence: EvaluationEvidence,
    evaluation_case: tuple[
        VerifiedCheckpointHead,
        CheckpointExpectations,
        FashionMNISTWorkload,
        FashionMNISTDataset,
    ],
) -> None:
    head, expectations, workload, dataset = evaluation_case
    record = _evidence_record(evidence)
    metrics = cast(dict[str, JSONValue], record["metrics"])
    metrics["loss_hex"] = "0x1.0000000000000p+1"
    decoded = decode_evaluation_evidence(encode_canonical_json(record))
    assert not decoded.produced_by_evaluator
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(evaluation_module, "load_fashion_mnist", lambda path: dataset)
        with pytest.raises(EvaluationError, match="fresh deterministic evaluation"):
            verify_evaluation_evidence(
                decoded,
                head,
                expectations,
                workload,
                _CACHE_PATH,
            )


def test_decoder_reconstructs_exact_fp32le_from_float_hex(evidence: EvaluationEvidence) -> None:
    record = _evidence_record(evidence)
    probes = cast(dict[str, JSONValue], record["fixed_probes"])
    logits = cast(dict[str, JSONValue], probes["logits"])
    rows = cast(list[JSONValue], logits["float_hex"])
    first_row = cast(list[JSONValue], rows[0])
    first_row[0] = "0x1.0000000000000p+0"
    reconstructed = struct.pack("<f", 1.0) + evidence.probe_logits_f32le[4:]
    logits["sha256"] = hashlib.sha256(reconstructed).hexdigest()

    decoded = decode_evaluation_evidence(encode_canonical_json(record))
    assert decoded.probe_logits_f32le == reconstructed
    assert decoded.probe_logits_hex[0][0] == "0x1.0000000000000p+0"


@pytest.mark.parametrize(
    ("mutator", "message"),
    [
        (lambda record: record.__setitem__("unexpected", None), "closed schema"),
        (lambda record: record.__setitem__("contract", []), "must be an object"),
        (
            lambda record: record.__setitem__("schema", "different-evaluation-schema"),
            "frozen evaluation contract",
        ),
        (
            lambda record: cast(dict[str, JSONValue], record["contract"]).__setitem__(
                "batch_size", True
            ),
            "plain integer",
        ),
        (
            lambda record: cast(dict[str, JSONValue], record["contract"]).__setitem__(
                "batch_size", EVALUATION_BATCH_SIZE + 1
            ),
            "batch_size differs",
        ),
        (
            lambda record: cast(dict[str, JSONValue], record["dataset"]).__setitem__(
                "count", _TEST_COUNT - 1
            ),
            "pinned split",
        ),
        (
            lambda record: cast(
                dict[str, JSONValue],
                cast(
                    list[JSONValue],
                    cast(dict[str, JSONValue], record["dataset"])["resources"],
                )[0],
            ).__setitem__("expected_count", _TEST_COUNT - 1),
            "resource count",
        ),
        (
            lambda record: cast(
                list[JSONValue],
                cast(dict[str, JSONValue], record["fixed_probes"])["sample_ids"],
            ).__setitem__(0, False),
            "plain integer",
        ),
        (
            lambda record: cast(dict[str, JSONValue], record["fixed_probes"]).__setitem__(
                "predictions", 0
            ),
            "list of exactly",
        ),
        (
            lambda record: cast(
                dict[str, JSONValue],
                cast(dict[str, JSONValue], record["fixed_probes"])["logits"],
            ).__setitem__("shape", [FIXED_PROBE_COUNT, 9]),
            "frozen shape",
        ),
        (lambda record: _set_first_logit(record, "0x1.0000000000001p+0"), "exactly representable"),
        (lambda record: _set_first_logit(record, "0x1.0000000000000p+128"), "outside finite FP32"),
        (lambda record: _set_first_logit(record, "0x1.0000000000000p+0"), "digest"),
        (
            lambda record: cast(dict[str, JSONValue], record["metrics"]).__setitem__(
                "accuracy_hex", 0.1
            ),
            "float.hex text",
        ),
        (
            lambda record: cast(dict[str, JSONValue], record["metrics"]).__setitem__(
                "loss_hex", "0x1.0000000000000p+1024"
            ),
            "float.hex text",
        ),
        (
            lambda record: cast(dict[str, JSONValue], record["metrics"]).__setitem__(
                "loss_hex", "-0x0.0p+0"
            ),
            "non-negative",
        ),
    ],
)
def test_decoder_rejects_nonclosed_nonexact_or_cross_field_evidence(
    evidence: EvaluationEvidence,
    mutator: Callable[[dict[str, JSONValue]], object],
    message: str,
) -> None:
    record = _evidence_record(evidence)
    mutator(record)
    with pytest.raises(EvaluationError, match=message):
        decode_evaluation_evidence(encode_canonical_json(record))


def test_decoder_rejects_noncanonical_nonbytes_and_oversized_input(
    evidence: EvaluationEvidence,
) -> None:
    encoded = encode_evaluation_evidence(evidence)
    with pytest.raises(EvaluationError, match="exact bytes"):
        decode_evaluation_evidence(cast(bytes, bytearray(encoded)))
    with pytest.raises(EvaluationError, match="canonical JSON"):
        decode_evaluation_evidence(b" " + encoded)
    with pytest.raises(EvaluationError, match="canonical JSON"):
        decode_evaluation_evidence(b"0" * (MAX_EVALUATION_EVIDENCE_BYTES + 1))


def test_decoder_rejects_probe_pairs_that_contradict_full_confusion(
    evidence: EvaluationEvidence,
) -> None:
    record = _evidence_record(evidence)
    _set_all_probe_predictions(record, 9)
    with pytest.raises(EvaluationError, match="contradict confusion_matrix"):
        decode_evaluation_evidence(encode_canonical_json(record))


def test_evidence_is_factory_only_and_detects_post_return_changes(
    evidence: EvaluationEvidence,
) -> None:
    with pytest.raises(TypeError, match="evaluation or canonical decoding"):
        EvaluationEvidence()
    with pytest.raises(EvaluationError, match="origin is invalid"):
        evaluation_module._new_evidence(origin=object())
    with pytest.raises(EvaluationError, match="validated EvaluationEvidence"):
        encode_evaluation_evidence(cast(EvaluationEvidence, object()))
    assert evaluation_module._validate_evidence(evidence, check_snapshot=False) is evidence

    original = evidence.accuracy_hex
    try:
        object.__setattr__(evidence, "accuracy_hex", "0x0.0p+0")
        with pytest.raises(EvaluationError, match="accuracy_hex"):
            encode_evaluation_evidence(evidence)
    finally:
        object.__setattr__(evidence, "accuracy_hex", original)
    assert encode_evaluation_evidence(evidence)


def test_evidence_rejects_changed_raw_logits_even_with_immutable_public_type(
    evidence: EvaluationEvidence,
) -> None:
    original = evidence.probe_logits_f32le
    changed = b"\x01" + original[1:]
    try:
        object.__setattr__(evidence, "probe_logits_f32le", changed)
        with pytest.raises(EvaluationError, match="digest"):
            encode_evaluation_evidence(evidence)
    finally:
        object.__setattr__(evidence, "probe_logits_f32le", original)


@pytest.mark.parametrize(
    ("field", "changed", "message"),
    [
        ("run_id", lambda _value: "not-a-digest", "SHA-256"),
        ("source_generation", lambda _value: True, "plain integer"),
        ("global_step", lambda _value: -1, "plain integer"),
        ("sample_count", lambda _value: 9_999, "plain integer"),
        ("correct_count", lambda _value: 10_001, "plain integer"),
        ("confusion_matrix", lambda _value: (), "ten rows"),
        (
            "confusion_matrix",
            lambda value: ((), *value.confusion_matrix[1:]),
            "row must contain ten",
        ),
        (
            "confusion_matrix",
            lambda value: (
                (True, *value.confusion_matrix[0][1:]),
                *value.confusion_matrix[1:],
            ),
            "plain integer",
        ),
        (
            "confusion_matrix",
            lambda value: (
                (999, *value.confusion_matrix[0][1:]),
                *value.confusion_matrix[1:],
            ),
            "sum to sample_count",
        ),
        (
            "confusion_matrix",
            lambda value: (
                (999, 1, *value.confusion_matrix[0][2:]),
                *value.confusion_matrix[1:],
            ),
            "correct_count differs",
        ),
        (
            "confusion_matrix",
            lambda value: (
                (999, *value.confusion_matrix[0][1:]),
                (1_001, *value.confusion_matrix[1][1:]),
                *value.confusion_matrix[2:],
            ),
            "class histogram",
        ),
        ("loss_hex", lambda _value: 1, "float.hex text"),
        ("loss_hex", lambda _value: "not-hex", "float.hex text"),
        ("loss_hex", lambda _value: "0X1.0000000000000P+0", "canonical finite"),
        ("loss_hex", lambda _value: "-0x1.0000000000000p+0", "non-negative"),
        ("accuracy_hex", lambda _value: "0x0.0p+0", "exact confusion"),
        ("per_class_f1_hex", lambda _value: (), "exactly ten"),
        (
            "per_class_f1_hex",
            lambda value: ("0x0.0p+0", *value.per_class_f1_hex[1:]),
            "does not match",
        ),
        ("macro_f1_hex", lambda _value: "0x0.0p+0", "does not match"),
        (
            "probe_sample_ids",
            lambda value: (False, *value.probe_sample_ids[1:]),
            "plain integer",
        ),
        ("probe_sample_ids", lambda _value: (), "fixed-size tuple"),
        ("probe_sample_ids", lambda _value: tuple(range(1, 129)), "frozen probe"),
        ("probe_targets", lambda _value: (), "exactly 128"),
        (
            "probe_targets",
            lambda value: (10, *value.probe_targets[1:]),
            "plain integer",
        ),
        (
            "probe_targets",
            lambda value: ((value.probe_targets[0] + 1) % 10, *value.probe_targets[1:]),
            "frozen Fashion-MNIST",
        ),
        ("probe_logits_f32le", lambda value: value.probe_logits_f32le[:-1], "byte length"),
        ("probe_logits_hex", lambda _value: (), "row count"),
        (
            "probe_logits_hex",
            lambda value: ((), *value.probe_logits_hex[1:]),
            "column count",
        ),
        (
            "probe_logits_hex",
            lambda value: (
                ("0x1.0000000000000p+0", *value.probe_logits_hex[0][1:]),
                *value.probe_logits_hex[1:],
            ),
            "differ from exact",
        ),
        (
            "probe_predictions",
            lambda value: (1, *value.probe_predictions[1:]),
            "first-index argmax",
        ),
        ("_canonical_bytes", lambda _value: b"", "changed after construction"),
    ],
)
def test_evidence_validation_fails_closed_for_every_bounded_field(
    evidence: EvaluationEvidence,
    field: str,
    changed: Callable[[EvaluationEvidence], object],
    message: str,
) -> None:
    original = getattr(evidence, field)
    try:
        object.__setattr__(evidence, field, changed(evidence))
        with pytest.raises(EvaluationError, match=message):
            encode_evaluation_evidence(evidence)
    finally:
        object.__setattr__(evidence, field, original)


@pytest.mark.parametrize(
    ("logits", "message"),
    [
        (object(), "torch.Tensor"),
        (torch.empty((2, 10), dtype=torch.float32, device="meta"), "unindexed CPU"),
        (
            torch.sparse_coo_tensor(
                torch.empty((2, 0), dtype=torch.int64),
                torch.empty((0,), dtype=torch.float32),
                size=(2, 10),
                check_invariants=True,
            ),
            "strided FP32",
        ),
        (torch.empty((2, 10), dtype=torch.float64), "strided FP32"),
        (torch.empty((2, 9), dtype=torch.float32), "wrong shape"),
        (torch.empty((2, 10), dtype=torch.float32).transpose(0, 1), "wrong shape"),
        (torch.empty(20, dtype=torch.float32).reshape(2, 10), "own their storage"),
        (
            torch.tensor([[math.inf] * 10, [0.0] * 10], dtype=torch.float32),
            "finite values",
        ),
    ],
)
def test_logit_shape_dtype_device_alias_and_finiteness_are_closed(
    logits: object,
    message: str,
) -> None:
    with pytest.raises(EvaluationError, match=message):
        evaluation_module._require_logits(logits, batch_size=2)


def test_logit_storage_must_have_no_unrelated_capacity() -> None:
    logits = torch.empty(40, dtype=torch.float32)
    logits.resize_(2, 10)
    assert logits._base is None
    with pytest.raises(EvaluationError, match="unrelated bytes"):
        evaluation_module._require_logits(logits, batch_size=2)


def test_valid_logits_and_evaluation_batch_tensors_are_exact_owning_cpu_values() -> None:
    logits = torch.zeros((2, 10), dtype=torch.float32, device="cpu")
    assert evaluation_module._require_logits(logits, batch_size=2) is logits

    pixels = bytes((255,)) + bytes(2 * _FEATURE_COUNT - 1)
    split = FashionMNISTSplit(
        name="test",
        count=2,
        rows=IMAGE_ROWS,
        columns=IMAGE_COLUMNS,
        pixels=pixels,
        labels=b"\x03\x07",
    )
    inputs, targets = evaluation_module._batch_tensors(split, start=0, end=2)

    assert tuple(inputs.shape) == (2, _FEATURE_COUNT)
    assert tuple(targets.shape) == (2,)
    assert inputs.dtype is torch.float32 and inputs.device.type == "cpu"
    assert targets.dtype is torch.int64 and targets.tolist() == [3, 7]
    assert inputs[0, 0].item() == 1.0
    assert inputs._base is None and targets._base is None

    with pytest.raises(EvaluationError, match="batch slicing"):
        evaluation_module._batch_tensors(split, start=0, end=3)


def test_workload_snapshot_rejects_nonexact_malformed_and_changed_identity() -> None:
    split = FashionMNISTSplit(
        name="train",
        count=96,
        rows=IMAGE_ROWS,
        columns=IMAGE_COLUMNS,
        pixels=bytes(96 * _FEATURE_COUNT),
        labels=bytes(index % 10 for index in range(96)),
    )
    workload = FashionMNISTWorkload(
        split,
        tuple(range(96)),
        run_seed=17,
        model_seed=29,
    )

    with pytest.raises(EvaluationError, match="exact FashionMNISTWorkload"):
        evaluation_module._snapshot_workload(cast(FashionMNISTWorkload, object()))

    original_sample_ids = workload.sample_ids
    try:
        object.__setattr__(workload, "sample_ids", cast(Any, object()))
        with pytest.raises(EvaluationError, match="independently rebuilt") as caught:
            evaluation_module._snapshot_workload(workload)
        assert isinstance(caught.value.__cause__, (TypeError, ValueError))
    finally:
        object.__setattr__(workload, "sample_ids", original_sample_ids)

    original_identity = workload.workload_sha256
    try:
        object.__setattr__(workload, "_workload_sha256", "0" * 64)
        with pytest.raises(EvaluationError, match="identity changed"):
            evaluation_module._snapshot_workload(workload)
    finally:
        object.__setattr__(workload, "_workload_sha256", original_identity)

    with pytest.raises(EvaluationError, match="complete 60,000"):
        evaluation_module._snapshot_workload(workload)


def test_split_snapshot_rejects_nonexact_malformed_name_and_dimensions() -> None:
    split = _tiny_test_split()
    with pytest.raises(EvaluationError, match="exact FashionMNISTSplit"):
        evaluation_module._snapshot_split(
            object(),
            name="test split",
            expected_name="test",
        )

    original_pixels = split.pixels
    try:
        object.__setattr__(split, "pixels", cast(Any, object()))
        with pytest.raises(EvaluationError, match="malformed") as caught:
            evaluation_module._snapshot_split(
                split,
                name="test split",
                expected_name="test",
            )
        assert isinstance(caught.value.__cause__, (TypeError, ValueError))
    finally:
        object.__setattr__(split, "pixels", original_pixels)

    with pytest.raises(EvaluationError, match="must be the 'test' split"):
        evaluation_module._snapshot_split(
            replace(split, name="train"),
            name="test split",
            expected_name="test",
        )

    wrong_dimensions = FashionMNISTSplit(
        name="test",
        count=2,
        rows=14,
        columns=56,
        pixels=bytes(2 * _FEATURE_COUNT),
        labels=b"\x00\x01",
    )
    with pytest.raises(EvaluationError, match="exact 28x28"):
        evaluation_module._snapshot_split(
            wrong_dimensions,
            name="test split",
            expected_name="test",
        )


def test_loaded_dataset_snapshot_rejects_nonexact_malformed_and_wrong_histogram(
    evaluation_case: tuple[
        VerifiedCheckpointHead,
        CheckpointExpectations,
        FashionMNISTWorkload,
        FashionMNISTDataset,
    ],
) -> None:
    _head, _expectations, workload, dataset = evaluation_case
    with pytest.raises(EvaluationError, match="exact FashionMNISTDataset"):
        evaluation_module._snapshot_loaded_dataset(object(), workload)

    malformed = object.__new__(FashionMNISTDataset)
    with pytest.raises(EvaluationError, match="loaded dataset is malformed") as caught:
        evaluation_module._snapshot_loaded_dataset(malformed, workload)
    assert isinstance(caught.value.__cause__, AttributeError)

    labels = bytearray(dataset.test.labels)
    labels[FIXED_PROBE_COUNT] = (labels[FIXED_PROBE_COUNT] + 1) % 10
    changed = replace(
        dataset,
        test=replace(dataset.test, labels=bytes(labels)),
    )
    with pytest.raises(EvaluationError, match="pinned class histogram"):
        evaluation_module._snapshot_loaded_dataset(changed, workload)


def test_workload_binding_rejects_model_ledger_construction_and_ledger_drift() -> None:
    config_sha256 = "2" * 64
    dataset_sha256 = "3" * 64
    expected_ledger = DataLedger(
        tuple(range(96)),
        run_seed=17,
        config_sha256=config_sha256,
        dataset_sha256=dataset_sha256,
    )
    expectations = cast(
        CheckpointExpectations,
        SimpleNamespace(
            config_sha256=config_sha256,
            dataset_sha256=dataset_sha256,
            ledger=expected_ledger,
        ),
    )

    with pytest.raises(EvaluationError, match="different model specification"):
        evaluation_module._validate_workload_binding(
            cast(FashionMNISTWorkload, SimpleNamespace(model_spec=object())),
            expectations,
        )

    malformed = SimpleNamespace(
        model_spec=ModelSpec(),
        config_sha256=config_sha256,
        dataset_sha256=dataset_sha256,
        sample_ids=object(),
        run_seed=17,
    )
    with pytest.raises(EvaluationError, match="cannot form the trusted data ledger") as caught:
        evaluation_module._validate_workload_binding(cast(Any, malformed), expectations)
    assert isinstance(caught.value.__cause__, (TypeError, ValueError))

    changed = SimpleNamespace(
        model_spec=ModelSpec(),
        config_sha256=config_sha256,
        dataset_sha256=dataset_sha256,
        sample_ids=tuple(range(192)),
        run_seed=17,
    )
    with pytest.raises(EvaluationError, match="ledger does not match"):
        evaluation_module._validate_workload_binding(cast(Any, changed), expectations)


@pytest.mark.parametrize(
    "failure",
    [
        pytest.param(OSError("private loader detail"), id="os-error"),
        pytest.param(TypeError("private loader detail"), id="type-error"),
        pytest.param(ValueError("private loader detail"), id="value-error"),
    ],
)
def test_evaluation_normalizes_all_pinned_loader_failures(
    monkeypatch: pytest.MonkeyPatch,
    failure: Exception,
) -> None:
    head, expectations, workload = _install_tiny_evaluation_boundary(monkeypatch)

    def fail_load(path: object) -> object:
        assert path is _CACHE_PATH
        raise failure

    monkeypatch.setattr(evaluation_module, "load_fashion_mnist", fail_load)

    with pytest.raises(EvaluationError, match="cache loading failed") as caught:
        evaluate_verified_checkpoint(head, expectations, workload, _CACHE_PATH)
    assert caught.value.__cause__ is failure
    assert "private" not in str(caught.value)


def test_evaluation_rejects_runtime_registry_and_loaded_root_drift(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    head, expectations, workload = _install_tiny_evaluation_boundary(
        monkeypatch,
        registry_matches=False,
    )
    with pytest.raises(EvaluationError, match="registry differs"):
        evaluate_verified_checkpoint(head, expectations, workload, _CACHE_PATH)

    head, expectations, workload = _install_tiny_evaluation_boundary(
        monkeypatch,
        loaded_model_root="2" * 64,
    )
    with pytest.raises(EvaluationError, match="loaded model bytes differ"):
        evaluate_verified_checkpoint(head, expectations, workload, _CACHE_PATH)


def test_evaluation_normalizes_runtime_state_loading_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    head, expectations, workload = _install_tiny_evaluation_boundary(monkeypatch)
    failure = RuntimeError("private model-state detail")

    def fail_load_model(*args: object) -> None:
        del args
        raise failure

    monkeypatch.setattr(tensor_runtime_module, "load_model_chunks", fail_load_model)

    with pytest.raises(EvaluationError, match="could not be loaded") as caught:
        evaluate_verified_checkpoint(head, expectations, workload, _CACHE_PATH)
    assert caught.value.__cause__ is failure
    assert "private" not in str(caught.value)


@pytest.mark.parametrize("kind", ["dtype", "shape", "nonfinite"])
def test_evaluation_rejects_invalid_per_sample_loss_contract(
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
) -> None:
    split = _tiny_test_split(count=2)
    head, expectations, workload = _install_tiny_evaluation_boundary(
        monkeypatch,
        split=split,
    )
    invalid = {
        "dtype": torch.zeros(2, dtype=torch.float64),
        "shape": torch.zeros((2, 1), dtype=torch.float32),
        "nonfinite": torch.tensor((0.0, math.nan), dtype=torch.float32),
    }[kind]

    def cross_entropy(
        logits: torch.Tensor,
        targets: torch.Tensor,
        *,
        reduction: str,
    ) -> torch.Tensor:
        assert tuple(logits.shape) == (2, 10)
        assert targets.tolist() == [0, 1]
        assert reduction == "none"
        return invalid

    monkeypatch.setattr(torch_functional, "cross_entropy", cross_entropy)

    with pytest.raises(EvaluationError, match="invalid per-sample losses"):
        evaluate_verified_checkpoint(head, expectations, workload, _CACHE_PATH)


@pytest.mark.parametrize(
    "predictions",
    [
        pytest.param(torch.zeros(2, dtype=torch.float32), id="dtype"),
        pytest.param(torch.zeros((2, 1), dtype=torch.int64), id="shape"),
    ],
)
def test_evaluation_rejects_invalid_argmax_prediction_contract(
    monkeypatch: pytest.MonkeyPatch,
    predictions: torch.Tensor,
) -> None:
    head, expectations, workload = _install_tiny_evaluation_boundary(monkeypatch)

    class Logits:
        def argmax(self, *, dim: int) -> torch.Tensor:
            assert dim == 1
            return predictions

    monkeypatch.setattr(
        evaluation_module,
        "_require_logits",
        lambda value, *, batch_size: cast(torch.Tensor, Logits()),
    )
    monkeypatch.setattr(
        torch_functional,
        "cross_entropy",
        lambda logits, targets, *, reduction: torch.zeros(2, dtype=torch.float32),
    )

    with pytest.raises(EvaluationError, match="invalid prediction tensor"):
        evaluate_verified_checkpoint(head, expectations, workload, _CACHE_PATH)


def test_evaluation_preserves_protocol_errors_and_normalizes_runtime_failures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    head, expectations, workload = _install_tiny_evaluation_boundary(monkeypatch)
    protocol_failure = EvaluationError("model logits failed their exact contract")

    def reject_logits(value: object, *, batch_size: int) -> torch.Tensor:
        del value, batch_size
        raise protocol_failure

    monkeypatch.setattr(evaluation_module, "_require_logits", reject_logits)
    with pytest.raises(EvaluationError) as caught:
        evaluate_verified_checkpoint(head, expectations, workload, _CACHE_PATH)
    assert caught.value is protocol_failure

    runtime_failure = RuntimeError("private inference detail")

    def fail_batch(
        split: FashionMNISTSplit,
        *,
        start: int,
        end: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del split, start, end
        raise runtime_failure

    head, expectations, workload = _install_tiny_evaluation_boundary(monkeypatch)
    monkeypatch.setattr(evaluation_module, "_batch_tensors", fail_batch)
    with pytest.raises(EvaluationError, match="deterministic CPU evaluation failed") as caught:
        evaluate_verified_checkpoint(head, expectations, workload, _CACHE_PATH)
    assert caught.value.__cause__ is runtime_failure
    assert "private" not in str(caught.value)


def test_evaluation_requires_complete_predictions_losses_and_fixed_probes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _ZeroLogitModel()
    head, expectations, workload = _install_tiny_evaluation_boundary(
        monkeypatch,
        split=_tiny_test_split(count=2),
        model=model,
    )

    with pytest.raises(EvaluationError, match="exact declared sample set"):
        evaluate_verified_checkpoint(head, expectations, workload, _CACHE_PATH)
    assert model.eval_called


@pytest.mark.parametrize("value", [math.inf, math.nan, 1])
def test_canonical_metric_encoder_rejects_nonfinite_or_nonfloat(value: object) -> None:
    with pytest.raises(EvaluationError, match="finite float"):
        evaluation_module._canonical_float_hex(
            cast(float, value),
            name="metric",
            non_negative=False,
        )


def test_canonical_metric_encoder_rejects_negative_bounded_metric() -> None:
    for value in (-0.5, -0.0):
        with pytest.raises(EvaluationError, match="non-negative"):
            evaluation_module._canonical_float_hex(value, name="metric", non_negative=True)


def test_evaluation_rejects_non_verified_state_representation(
    evaluation_case: tuple[
        VerifiedCheckpointHead,
        CheckpointExpectations,
        FashionMNISTWorkload,
        FashionMNISTDataset,
    ],
) -> None:
    _head, expectations, workload, dataset = evaluation_case
    forged = object.__new__(VerifiedCheckpointHead)
    calls: list[object] = []
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(
            evaluation_module,
            "load_fashion_mnist",
            _recording_loader(calls, dataset),
        )
        with pytest.raises(EvaluationError, match="failed revalidation"):
            evaluate_verified_checkpoint(forged, expectations, workload, _CACHE_PATH)
    assert calls == []


def test_evaluation_rejects_workload_that_does_not_bind_checkpoint(
    evaluation_case: tuple[
        VerifiedCheckpointHead,
        CheckpointExpectations,
        FashionMNISTWorkload,
        FashionMNISTDataset,
    ],
) -> None:
    head, expectations, workload, dataset = evaluation_case
    changed = FashionMNISTWorkload(
        workload.split,
        workload.sample_ids,
        run_seed=workload.run_seed + 1,
        model_seed=workload.model_seed,
    )
    calls: list[object] = []
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(
            evaluation_module,
            "load_fashion_mnist",
            _recording_loader(calls, dataset),
        )
        with pytest.raises(EvaluationError, match="identity does not match"):
            evaluate_verified_checkpoint(head, expectations, changed, _CACHE_PATH)
    assert calls == []


@pytest.mark.parametrize(
    ("dataset_factory", "message"),
    [
        (
            lambda dataset: replace(dataset, source_commit="0" * 40),
            "source commit",
        ),
        (
            lambda dataset: replace(dataset, train=_train_split(first_pixel=1)),
            "dataset.train",
        ),
        (
            lambda dataset: replace(dataset, train=_train_split(first_label=1)),
            "dataset.train",
        ),
        (
            lambda dataset: replace(
                dataset,
                train=FashionMNISTSplit(
                    name="train",
                    count=1,
                    rows=IMAGE_ROWS,
                    columns=IMAGE_COLUMNS,
                    pixels=bytes(_FEATURE_COUNT),
                    labels=b"\x00",
                ),
            ),
            "complete 60,000",
        ),
        (
            lambda dataset: replace(
                dataset,
                test=FashionMNISTSplit(
                    name="test",
                    count=1,
                    rows=IMAGE_ROWS,
                    columns=IMAGE_COLUMNS,
                    pixels=bytes(_FEATURE_COUNT),
                    labels=b"\x00",
                ),
            ),
            "complete 10,000",
        ),
        (
            lambda dataset: replace(
                dataset,
                test=FashionMNISTSplit(
                    name="test",
                    count=_TEST_COUNT,
                    rows=IMAGE_ROWS,
                    columns=IMAGE_COLUMNS,
                    pixels=dataset.test.pixels,
                    labels=b"\x0a" + dataset.test.labels[1:],
                ),
            ),
            "outside",
        ),
        (
            lambda dataset: replace(
                dataset,
                test=replace(
                    dataset.test,
                    labels=bytes(((dataset.test.labels[0] + 1) % 10,)) + dataset.test.labels[1:],
                ),
            ),
            "fixed-probe targets",
        ),
    ],
)
def test_evaluation_rejects_noncanonical_or_mismatched_dataset(
    evaluation_case: tuple[
        VerifiedCheckpointHead,
        CheckpointExpectations,
        FashionMNISTWorkload,
        FashionMNISTDataset,
    ],
    dataset_factory: Callable[[FashionMNISTDataset], FashionMNISTDataset],
    message: str,
) -> None:
    head, expectations, workload, dataset = evaluation_case
    loaded = dataset_factory(dataset)
    calls: list[object] = []
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(
            evaluation_module,
            "load_fashion_mnist",
            _recording_loader(calls, loaded),
        )
        with pytest.raises(EvaluationError, match=message):
            evaluate_verified_checkpoint(head, expectations, workload, _CACHE_PATH)
    assert calls == [_CACHE_PATH]
