"""Deterministic Fashion-MNIST evaluation for one verified checkpoint head.

The evaluation boundary accepts only a factory-verified checkpoint head plus
the independently trusted checkpoint inputs.  Parameter bytes are loaded from
that revalidated logical state without pickle, NumPy, torchvision, or
scikit-learn.  Metrics cover the complete pinned 10,000-sample test split;
exact FP32 logits are retained only for a small, frozen probe prefix.

All real-valued audit fields use :meth:`float.hex`.  The canonical JSON record
therefore never relies on a JSON implementation's decimal float rendering.
The retained logits additionally bind their exact little-endian FP32 bytes.
"""

from __future__ import annotations

import hashlib
import math
import os
import struct
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Final, cast

if TYPE_CHECKING:
    import torch

    from shardlift.workload import FashionMNISTWorkload

from shardlift.canonical import (
    CanonicalJSONError,
    JSONValue,
    decode_canonical_json,
    encode_canonical_json,
    sha256_hex,
)
from shardlift.checkpoint_authority import (
    CheckpointExpectations,
    VerifiedCheckpointHead,
    validate_recovery_inputs,
    validate_verified_checkpoint_head,
)
from shardlift.fashion_mnist import (
    FASHION_MNIST_COMMIT,
    IMAGE_COLUMNS,
    IMAGE_ROWS,
    LABEL_CLASSES,
    TEST_IMAGES_RESOURCE,
    TEST_LABELS_RESOURCE,
    TRAIN_IMAGES_RESOURCE,
    TRAIN_LABELS_RESOURCE,
    FashionMNISTDataset,
    FashionMNISTSplit,
    load_fashion_mnist,
)
from shardlift.ledger import DataLedger
from shardlift.model_spec import INPUT_FEATURES, OUTPUT_FEATURES, ModelSpec
from shardlift.workload_contract import NORMALIZATION_RULE

EVALUATION_SCHEMA: Final = "shardlift.fashion-mnist.evaluation.v1"
EVALUATION_BATCH_SIZE: Final = 256
FIXED_PROBE_COUNT: Final = 128
FIXED_PROBE_SAMPLE_IDS: Final = tuple(range(FIXED_PROBE_COUNT))
FIXED_PROBE_TARGETS: Final = (
    9,
    2,
    1,
    1,
    6,
    1,
    4,
    6,
    5,
    7,
    4,
    5,
    7,
    3,
    4,
    1,
    2,
    4,
    8,
    0,
    2,
    5,
    7,
    9,
    1,
    4,
    6,
    0,
    9,
    3,
    8,
    8,
    3,
    3,
    8,
    0,
    7,
    5,
    7,
    9,
    6,
    1,
    3,
    7,
    6,
    7,
    2,
    1,
    2,
    2,
    4,
    4,
    5,
    8,
    2,
    2,
    8,
    4,
    8,
    0,
    7,
    7,
    8,
    5,
    1,
    1,
    2,
    3,
    9,
    8,
    7,
    0,
    2,
    6,
    2,
    3,
    1,
    2,
    8,
    4,
    1,
    8,
    5,
    9,
    5,
    0,
    3,
    2,
    0,
    6,
    5,
    3,
    6,
    7,
    1,
    8,
    0,
    1,
    4,
    2,
    3,
    6,
    7,
    2,
    7,
    8,
    5,
    9,
    9,
    4,
    2,
    5,
    7,
    0,
    5,
    2,
    8,
    6,
    7,
    8,
    0,
    0,
    9,
    9,
    3,
    0,
    8,
    4,
)
MAX_EVALUATION_EVIDENCE_BYTES: Final = 256 * 1_024
MAX_EVALUATION_EVIDENCE_ITEMS: Final = 5_000

_FIXED_PROBE_RULE: Final = "first-128-pinned-test-samples-in-source-order-v1"
_LOSS_RULE: Final = "per-sample-cross-entropy-f32-ordered-math-fsum-f64-mean-v1"
_CONFUSION_RULE: Final = "rows-true-columns-predicted-argmax-first-index-v1"
_MACRO_F1_RULE: Final = "unweighted-10-classes-zero-denominator-is-zero-v1"
_LOGITS_ENCODING: Final = "ieee754-f32le-row-major"
_EVALUATED_EVIDENCE_ORIGIN: Final = object()
_DECODED_EVIDENCE_ORIGIN: Final = object()
_F32LE: Final = struct.Struct("<f")
_LOWER_HEX: Final = frozenset("0123456789abcdef")
_TEST_CLASS_COUNTS: Final = (1_000,) * LABEL_CLASSES


class EvaluationError(ValueError):
    """Raised when trusted state, Fashion-MNIST data, or evidence is invalid."""


def _digest(value: object, *, name: str) -> str:
    if type(value) is not str or len(value) != 64 or not set(value) <= _LOWER_HEX:
        raise EvaluationError(f"{name} must be a lowercase SHA-256 digest")
    return value


def _plain_int(value: object, *, name: str, minimum: int, maximum: int) -> int:
    if type(value) is not int or not minimum <= value <= maximum:
        raise EvaluationError(f"{name} must be a plain integer in [{minimum}, {maximum}]")
    return value


def _canonical_float_hex(value: float, *, name: str, non_negative: bool) -> str:
    if type(value) is not float or not math.isfinite(value):
        raise EvaluationError(f"{name} must be a finite float")
    if non_negative and (value < 0.0 or (value == 0.0 and math.copysign(1.0, value) < 0.0)):
        raise EvaluationError(f"{name} must be non-negative")
    return value.hex()


def _decode_canonical_float_hex(value: object, *, name: str, non_negative: bool) -> float:
    if type(value) is not str:
        raise EvaluationError(f"{name} must be canonical float.hex text")
    try:
        decoded = float.fromhex(value)
    except (OverflowError, ValueError) as error:
        raise EvaluationError(f"{name} must be canonical float.hex text") from error
    if not math.isfinite(decoded) or decoded.hex() != value:
        raise EvaluationError(f"{name} must be a canonical finite float.hex value")
    if non_negative and (decoded < 0.0 or (decoded == 0.0 and math.copysign(1.0, decoded) < 0.0)):
        raise EvaluationError(f"{name} must be non-negative")
    return decoded


def _snapshot_split(value: object, *, name: str, expected_name: str) -> FashionMNISTSplit:
    if type(value) is not FashionMNISTSplit:
        raise EvaluationError(f"{name} must be an exact FashionMNISTSplit")
    split = value
    try:
        snapshot = FashionMNISTSplit(
            name=split.name,
            count=split.count,
            rows=split.rows,
            columns=split.columns,
            pixels=split.pixels,
            labels=split.labels,
        )
    except (AttributeError, TypeError, ValueError) as error:
        raise EvaluationError(f"{name} is malformed") from error
    if snapshot.name != expected_name:
        raise EvaluationError(f"{name} must be the {expected_name!r} split")
    if (snapshot.rows, snapshot.columns) != (IMAGE_ROWS, IMAGE_COLUMNS):
        raise EvaluationError(f"{name} must contain exact 28x28 images")
    if any(label >= LABEL_CLASSES for label in snapshot.labels):
        raise EvaluationError(f"{name} contains a label outside [0, 9]")
    return snapshot


def _snapshot_workload(workload: FashionMNISTWorkload) -> FashionMNISTWorkload:
    from shardlift.workload import FashionMNISTWorkload

    if type(workload) is not FashionMNISTWorkload:
        raise EvaluationError("workload must be an exact FashionMNISTWorkload")
    try:
        rebuilt = FashionMNISTWorkload(
            workload.split,
            workload.sample_ids,
            run_seed=workload.run_seed,
            model_seed=workload.model_seed,
            source_commit=workload.source_commit,
            model_spec=workload.model_spec,
            adamw=workload.adamw,
        )
        source_identity = (
            workload.dataset_sha256,
            workload.config_sha256,
            workload.workload_sha256,
            workload.sample_ids_sha256,
        )
        rebuilt_identity = (
            rebuilt.dataset_sha256,
            rebuilt.config_sha256,
            rebuilt.workload_sha256,
            rebuilt.sample_ids_sha256,
        )
    except (AttributeError, TypeError, ValueError) as error:
        raise EvaluationError("workload could not be independently rebuilt") from error
    if source_identity != rebuilt_identity:
        raise EvaluationError("workload identity changed after construction")
    train = _snapshot_split(rebuilt.split, name="workload.split", expected_name="train")
    if train.count != TRAIN_IMAGES_RESOURCE.expected_count:
        raise EvaluationError("workload requires the complete 60,000-sample training split")
    if TRAIN_IMAGES_RESOURCE.expected_count != TRAIN_LABELS_RESOURCE.expected_count:
        raise EvaluationError("pinned train resource count contract is inconsistent")
    return rebuilt


def _snapshot_loaded_dataset(
    value: object,
    workload: FashionMNISTWorkload,
) -> FashionMNISTSplit:
    if type(value) is not FashionMNISTDataset:
        raise EvaluationError("loader must return an exact FashionMNISTDataset")
    dataset = value
    try:
        source_commit = dataset.source_commit
        train = _snapshot_split(dataset.train, name="dataset.train", expected_name="train")
        test = _snapshot_split(dataset.test, name="dataset.test", expected_name="test")
    except AttributeError as error:
        raise EvaluationError("loaded dataset is malformed") from error
    if source_commit != FASHION_MNIST_COMMIT:
        raise EvaluationError("dataset source commit differs from the pinned Fashion-MNIST commit")
    if train.count != TRAIN_IMAGES_RESOURCE.expected_count:
        raise EvaluationError("loader must return the complete 60,000-sample training split")
    if test.count != TEST_IMAGES_RESOURCE.expected_count:
        raise EvaluationError("loader must return the complete 10,000-sample test split")
    if train != workload.split:
        raise EvaluationError("loaded dataset.train does not equal the trusted workload split")
    if tuple(test.labels[:FIXED_PROBE_COUNT]) != FIXED_PROBE_TARGETS:
        raise EvaluationError("loaded test labels differ from the frozen fixed-probe targets")
    if tuple(test.labels.count(label) for label in range(LABEL_CLASSES)) != _TEST_CLASS_COUNTS:
        raise EvaluationError("loaded test labels differ from the pinned class histogram")
    return test


def _validate_workload_binding(
    workload: FashionMNISTWorkload,
    expectations: CheckpointExpectations,
) -> None:
    if workload.model_spec != ModelSpec():
        raise EvaluationError("workload uses a different model specification")
    if (
        workload.config_sha256 != expectations.config_sha256
        or workload.dataset_sha256 != expectations.dataset_sha256
    ):
        raise EvaluationError("workload identity does not match checkpoint expectations")
    try:
        rebuilt_ledger = DataLedger(
            workload.sample_ids,
            run_seed=workload.run_seed,
            dataset_sha256=workload.dataset_sha256,
            config_sha256=workload.config_sha256,
        )
    except (TypeError, ValueError) as error:
        raise EvaluationError("workload cannot form the trusted data ledger") from error
    expected_ledger = expectations.ledger
    if (
        rebuilt_ledger.ledger_sha256 != expected_ledger.ledger_sha256
        or rebuilt_ledger.sample_count != expected_ledger.sample_count
        or rebuilt_ledger.run_seed != expected_ledger.run_seed
    ):
        raise EvaluationError("workload ledger does not match checkpoint expectations")


def _require_logits(value: object, *, batch_size: int) -> torch.Tensor:
    import torch

    if not isinstance(value, torch.Tensor):
        raise EvaluationError("model logits must be a torch.Tensor")
    device = getattr(value, "device", None)
    if getattr(device, "type", None) != "cpu" or getattr(device, "index", 0) is not None:
        raise EvaluationError("model logits must be on the unindexed CPU device")
    if value.layout != torch.strided or value.dtype is not torch.float32:
        raise EvaluationError("model logits must be contiguous strided FP32")
    if tuple(value.shape) != (batch_size, OUTPUT_FEATURES) or not value.is_contiguous():
        raise EvaluationError("model logits have the wrong shape or layout")
    if value._base is not None or value.storage_offset() != 0:
        raise EvaluationError("model logits must own their storage")
    if value.untyped_storage().nbytes() != value.numel() * value.element_size():
        raise EvaluationError("model logits storage contains unrelated bytes")
    if not bool(torch.isfinite(value).all().item()):
        raise EvaluationError("model logits must contain only finite values")
    return value


def _batch_tensors(
    split: FashionMNISTSplit,
    *,
    start: int,
    end: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    import torch

    batch_size = end - start
    pixel_start = start * INPUT_FEATURES
    pixel_end = end * INPUT_FEATURES
    pixels = split.pixels[pixel_start:pixel_end]
    labels = split.labels[start:end]
    if len(pixels) != batch_size * INPUT_FEATURES or len(labels) != batch_size:
        raise EvaluationError("evaluation batch slicing violated the split shape")
    inputs = torch.tensor(list(pixels), dtype=torch.float32, device="cpu")
    inputs = inputs.reshape(batch_size, INPUT_FEATURES).clone()
    inputs.div_(255.0)
    targets = torch.tensor(list(labels), dtype=torch.int64, device="cpu")
    if (
        inputs._base is not None
        or targets._base is not None
        or inputs.untyped_storage().nbytes() != inputs.numel() * inputs.element_size()
        or targets.untyped_storage().nbytes() != targets.numel() * targets.element_size()
    ):
        raise EvaluationError("evaluation tensors must own exact storage")
    return inputs, targets


def _per_class_f1(confusion: tuple[tuple[int, ...], ...]) -> tuple[float, ...]:
    scores: list[float] = []
    for label in range(LABEL_CLASSES):
        true_positive = confusion[label][label]
        false_positive = sum(confusion[actual][label] for actual in range(LABEL_CLASSES)) - (
            true_positive
        )
        false_negative = sum(confusion[label]) - true_positive
        denominator = 2 * true_positive + false_positive + false_negative
        scores.append(0.0 if denominator == 0 else (2.0 * true_positive) / denominator)
    return tuple(scores)


@dataclass(frozen=True, slots=True, init=False)
class EvaluationEvidence:
    """Codec-validated immutable metrics and fixed-probe prediction evidence.

    Canonical decoding validates structure and internal consistency but does not
    authenticate provenance.  ``produced_by_evaluator`` distinguishes a value
    computed in this process; :func:`verify_evaluation_evidence` is the trusted
    binding operation for persisted bytes.
    """

    run_id: str
    source_generation: int
    source_commit_sha256: str
    source_manifest_sha256: str
    global_step: int
    config_sha256: str
    dataset_sha256: str
    model_schema_sha256: str
    model_state_sha256: str
    optimizer_state_sha256: str
    training_state_sha256: str
    logical_state_sha256: str
    evaluation_pixels_sha256: str
    evaluation_labels_sha256: str
    sample_count: int
    correct_count: int
    loss_hex: str
    accuracy_hex: str
    per_class_f1_hex: tuple[str, ...]
    macro_f1_hex: str
    confusion_matrix: tuple[tuple[int, ...], ...]
    probe_sample_ids: tuple[int, ...]
    probe_targets: tuple[int, ...]
    probe_predictions: tuple[int, ...]
    probe_logits_f32le: bytes
    probe_logits_sha256: str
    probe_logits_hex: tuple[tuple[str, ...], ...]
    _canonical_bytes: bytes = field(repr=False, compare=False)
    _origin: object = field(repr=False, compare=False)

    def __init__(self, *args: object, **kwargs: object) -> None:
        raise TypeError("EvaluationEvidence values require evaluation or canonical decoding")

    @property
    def sha256(self) -> str:
        """Return the SHA-256 of the validated canonical evidence bytes."""
        return sha256_hex(encode_evaluation_evidence(self))

    @property
    def produced_by_evaluator(self) -> bool:
        """Diagnostic origin flag; never an authenticity or authorization gate.

        Only :func:`verify_evaluation_evidence` establishes a trusted binding by
        recomputing the complete record.
        """
        return self._origin is _EVALUATED_EVIDENCE_ORIGIN


def _new_evidence(*, origin: object, **values: object) -> EvaluationEvidence:
    if origin is not _EVALUATED_EVIDENCE_ORIGIN and origin is not _DECODED_EVIDENCE_ORIGIN:
        raise EvaluationError("evaluation evidence origin is invalid")
    result = object.__new__(EvaluationEvidence)
    for name, value in values.items():
        object.__setattr__(result, name, value)
    object.__setattr__(result, "_origin", origin)
    canonical = encode_canonical_json(_evidence_record(result))
    object.__setattr__(result, "_canonical_bytes", canonical)
    _validate_evidence(result, check_snapshot=True)
    return result


def _evidence_record(value: EvaluationEvidence) -> dict[str, JSONValue]:
    manifest_resources: list[JSONValue] = [
        {
            "expected_count": TEST_IMAGES_RESOURCE.expected_count,
            "filename": TEST_IMAGES_RESOURCE.filename,
            "kind": TEST_IMAGES_RESOURCE.kind,
            "sha256": TEST_IMAGES_RESOURCE.sha256,
        },
        {
            "expected_count": TEST_LABELS_RESOURCE.expected_count,
            "filename": TEST_LABELS_RESOURCE.filename,
            "kind": TEST_LABELS_RESOURCE.kind,
            "sha256": TEST_LABELS_RESOURCE.sha256,
        },
    ]
    return {
        "contract": {
            "batch_size": EVALUATION_BATCH_SIZE,
            "confusion_matrix": _CONFUSION_RULE,
            "fixed_probe_rule": _FIXED_PROBE_RULE,
            "loss": _LOSS_RULE,
            "macro_f1": _MACRO_F1_RULE,
            "normalization": NORMALIZATION_RULE,
        },
        "dataset": {
            "columns": IMAGE_COLUMNS,
            "content": {
                "labels_sha256": value.evaluation_labels_sha256,
                "pixels_sha256": value.evaluation_pixels_sha256,
            },
            "count": value.sample_count,
            "name": "test",
            "resources": manifest_resources,
            "rows": IMAGE_ROWS,
            "source_commit": FASHION_MNIST_COMMIT,
        },
        "fixed_probes": {
            "logits": {
                "encoding": _LOGITS_ENCODING,
                "float_hex": [list(row) for row in value.probe_logits_hex],
                "sha256": value.probe_logits_sha256,
                "shape": [FIXED_PROBE_COUNT, OUTPUT_FEATURES],
            },
            "predictions": list(value.probe_predictions),
            "sample_ids": list(value.probe_sample_ids),
            "targets": list(value.probe_targets),
        },
        "metrics": {
            "accuracy_hex": value.accuracy_hex,
            "confusion_matrix": [list(row) for row in value.confusion_matrix],
            "correct_count": value.correct_count,
            "loss_hex": value.loss_hex,
            "macro_f1_hex": value.macro_f1_hex,
            "per_class_f1_hex": list(value.per_class_f1_hex),
            "sample_count": value.sample_count,
        },
        "schema": EVALUATION_SCHEMA,
        "source_checkpoint": {
            "commit_sha256": value.source_commit_sha256,
            "config_sha256": value.config_sha256,
            "dataset_sha256": value.dataset_sha256,
            "generation": value.source_generation,
            "global_step": value.global_step,
            "logical_state_sha256": value.logical_state_sha256,
            "manifest_sha256": value.source_manifest_sha256,
            "model_schema_sha256": value.model_schema_sha256,
            "model_state_sha256": value.model_state_sha256,
            "optimizer_state_sha256": value.optimizer_state_sha256,
            "run_id": value.run_id,
            "training_state_sha256": value.training_state_sha256,
        },
    }


def _validate_confusion(value: object, *, sample_count: int) -> tuple[tuple[int, ...], ...]:
    if type(value) is not tuple or len(value) != LABEL_CLASSES:
        raise EvaluationError("confusion_matrix must contain exactly ten rows")
    matrix = cast(tuple[object, ...], value)
    rows: list[tuple[int, ...]] = []
    total = 0
    for row_index, raw_row in enumerate(matrix):
        if type(raw_row) is not tuple or len(raw_row) != LABEL_CLASSES:
            raise EvaluationError("every confusion_matrix row must contain ten counts")
        row = cast(tuple[object, ...], raw_row)
        validated: list[int] = []
        for column_index, count in enumerate(row):
            validated_count = _plain_int(
                count,
                name=f"confusion_matrix[{row_index}][{column_index}]",
                minimum=0,
                maximum=sample_count,
            )
            validated.append(validated_count)
            total += validated_count
        rows.append(tuple(validated))
    if total != sample_count:
        raise EvaluationError("confusion_matrix counts must sum to sample_count")
    if tuple(sum(row) for row in rows) != _TEST_CLASS_COUNTS:
        raise EvaluationError("confusion_matrix rows differ from the pinned class histogram")
    return tuple(rows)


def _validate_evidence(value: object, *, check_snapshot: bool) -> EvaluationEvidence:
    origin = getattr(value, "_origin", None)
    if type(value) is not EvaluationEvidence or (
        origin is not _EVALUATED_EVIDENCE_ORIGIN and origin is not _DECODED_EVIDENCE_ORIGIN
    ):
        raise EvaluationError("evidence is not validated EvaluationEvidence")
    evidence = value
    for name in (
        "run_id",
        "source_commit_sha256",
        "source_manifest_sha256",
        "config_sha256",
        "dataset_sha256",
        "model_schema_sha256",
        "model_state_sha256",
        "optimizer_state_sha256",
        "training_state_sha256",
        "logical_state_sha256",
        "evaluation_pixels_sha256",
        "evaluation_labels_sha256",
        "probe_logits_sha256",
    ):
        _digest(getattr(evidence, name, None), name=name)
    generation = _plain_int(
        evidence.source_generation,
        name="source_generation",
        minimum=0,
        maximum=(1 << 63) - 1,
    )
    del generation
    _plain_int(evidence.global_step, name="global_step", minimum=0, maximum=(1 << 63) - 1)
    sample_count = _plain_int(
        evidence.sample_count,
        name="sample_count",
        minimum=TEST_IMAGES_RESOURCE.expected_count,
        maximum=TEST_IMAGES_RESOURCE.expected_count,
    )
    correct_count = _plain_int(
        evidence.correct_count,
        name="correct_count",
        minimum=0,
        maximum=sample_count,
    )
    confusion = _validate_confusion(evidence.confusion_matrix, sample_count=sample_count)
    if sum(confusion[index][index] for index in range(LABEL_CLASSES)) != correct_count:
        raise EvaluationError("correct_count differs from the confusion_matrix diagonal")

    loss = _decode_canonical_float_hex(evidence.loss_hex, name="loss_hex", non_negative=True)
    del loss
    accuracy = _decode_canonical_float_hex(
        evidence.accuracy_hex,
        name="accuracy_hex",
        non_negative=True,
    )
    expected_accuracy = float(correct_count / sample_count)
    if accuracy != expected_accuracy or accuracy > 1.0:
        raise EvaluationError("accuracy_hex does not match the exact confusion counts")
    if type(evidence.per_class_f1_hex) is not tuple or len(evidence.per_class_f1_hex) != (
        LABEL_CLASSES
    ):
        raise EvaluationError("per_class_f1_hex must contain exactly ten values")
    expected_f1 = _per_class_f1(confusion)
    decoded_f1 = tuple(
        _decode_canonical_float_hex(item, name=f"per_class_f1_hex[{index}]", non_negative=True)
        for index, item in enumerate(evidence.per_class_f1_hex)
    )
    if decoded_f1 != expected_f1 or any(item > 1.0 for item in decoded_f1):
        raise EvaluationError("per_class_f1_hex does not match the confusion matrix")
    macro_f1 = _decode_canonical_float_hex(
        evidence.macro_f1_hex,
        name="macro_f1_hex",
        non_negative=True,
    )
    if macro_f1 != math.fsum(expected_f1) / LABEL_CLASSES or macro_f1 > 1.0:
        raise EvaluationError("macro_f1_hex does not match per-class F1")

    if type(evidence.probe_sample_ids) is not tuple or len(evidence.probe_sample_ids) != (
        FIXED_PROBE_COUNT
    ):
        raise EvaluationError("probe_sample_ids must be an exact fixed-size tuple")
    for index, sample_id in enumerate(evidence.probe_sample_ids):
        _plain_int(
            sample_id,
            name=f"probe_sample_ids[{index}]",
            minimum=0,
            maximum=TEST_IMAGES_RESOURCE.expected_count - 1,
        )
    if evidence.probe_sample_ids != FIXED_PROBE_SAMPLE_IDS:
        raise EvaluationError("probe_sample_ids differ from the frozen probe set")
    for name, sequence in (
        ("probe_targets", evidence.probe_targets),
        ("probe_predictions", evidence.probe_predictions),
    ):
        if type(sequence) is not tuple or len(sequence) != FIXED_PROBE_COUNT:
            raise EvaluationError(f"{name} must contain exactly {FIXED_PROBE_COUNT} classes")
        for index, item in enumerate(sequence):
            _plain_int(item, name=f"{name}[{index}]", minimum=0, maximum=LABEL_CLASSES - 1)
    if evidence.probe_targets != FIXED_PROBE_TARGETS:
        raise EvaluationError("probe_targets differ from the frozen Fashion-MNIST targets")

    raw_logits = evidence.probe_logits_f32le
    expected_bytes = FIXED_PROBE_COUNT * OUTPUT_FEATURES * _F32LE.size
    if type(raw_logits) is not bytes or len(raw_logits) != expected_bytes:
        raise EvaluationError("probe_logits_f32le has the wrong exact byte length")
    if hashlib.sha256(raw_logits).hexdigest() != evidence.probe_logits_sha256:
        raise EvaluationError("probe logits digest does not match their FP32LE bytes")
    if type(evidence.probe_logits_hex) is not tuple or len(evidence.probe_logits_hex) != (
        FIXED_PROBE_COUNT
    ):
        raise EvaluationError("probe_logits_hex has the wrong row count")
    decoded_logits: list[float] = []
    for row_index, row in enumerate(evidence.probe_logits_hex):
        if type(row) is not tuple or len(row) != OUTPUT_FEATURES:
            raise EvaluationError("probe_logits_hex has the wrong column count")
        for column_index, encoded_logit in enumerate(row):
            decoded_logits.append(
                _decode_canonical_float_hex(
                    encoded_logit,
                    name=f"probe_logits_hex[{row_index}][{column_index}]",
                    non_negative=False,
                )
            )
    unpacked = tuple(item[0] for item in struct.iter_unpack("<f", raw_logits))
    if tuple(item.hex() for item in unpacked) != tuple(item.hex() for item in decoded_logits):
        raise EvaluationError("probe float.hex values differ from exact FP32LE logits")
    for row_index in range(FIXED_PROBE_COUNT):
        row = unpacked[row_index * OUTPUT_FEATURES : (row_index + 1) * OUTPUT_FEATURES]
        prediction = max(range(OUTPUT_FEATURES), key=row.__getitem__)
        if prediction != evidence.probe_predictions[row_index]:
            raise EvaluationError("probe prediction differs from first-index argmax")
    probe_cells = [[0 for _ in range(LABEL_CLASSES)] for _ in range(LABEL_CLASSES)]
    for target, prediction in zip(
        evidence.probe_targets,
        evidence.probe_predictions,
        strict=True,
    ):
        probe_cells[target][prediction] += 1
    if any(
        probe_cells[target][prediction] > confusion[target][prediction]
        for target in range(LABEL_CLASSES)
        for prediction in range(LABEL_CLASSES)
    ):
        raise EvaluationError("fixed-probe target/prediction pairs contradict confusion_matrix")

    canonical = encode_canonical_json(_evidence_record(evidence))
    if check_snapshot:
        snapshot = getattr(evidence, "_canonical_bytes", None)
        if type(snapshot) is not bytes or snapshot != canonical:
            raise EvaluationError("evaluation evidence changed after construction")
    return evidence


def encode_evaluation_evidence(value: EvaluationEvidence) -> bytes:
    """Validate and return the bounded canonical JSON representation."""
    evidence = _validate_evidence(value, check_snapshot=True)
    return bytes(evidence._canonical_bytes)


def _closed_mapping(value: object, *, name: str, fields: frozenset[str]) -> dict[str, object]:
    if type(value) is not dict:
        raise EvaluationError(f"{name} must be an object")
    mapping = cast(dict[object, object], value)
    if set(mapping) != fields or not all(type(key) is str for key in mapping):
        raise EvaluationError(f"{name} must contain exactly the closed schema fields")
    return cast(dict[str, object], mapping)


def _exact_list(value: object, *, name: str, length: int) -> list[object]:
    if type(value) is not list or len(value) != length:
        raise EvaluationError(f"{name} must be a list of exactly {length} items")
    return cast(list[object], value)


def _exact_text(value: object, *, name: str, expected: str) -> str:
    if type(value) is not str or value != expected:
        raise EvaluationError(f"{name} differs from the frozen evaluation contract")
    return value


def _decode_class_list(value: object, *, name: str, length: int) -> tuple[int, ...]:
    raw = _exact_list(value, name=name, length=length)
    return tuple(
        _plain_int(item, name=f"{name}[{index}]", minimum=0, maximum=LABEL_CLASSES - 1)
        for index, item in enumerate(raw)
    )


def _decode_probe_ids(value: object) -> tuple[int, ...]:
    raw = _exact_list(value, name="fixed_probes.sample_ids", length=FIXED_PROBE_COUNT)
    return tuple(
        _plain_int(
            item,
            name=f"fixed_probes.sample_ids[{index}]",
            minimum=0,
            maximum=TEST_IMAGES_RESOURCE.expected_count - 1,
        )
        for index, item in enumerate(raw)
    )


def _decode_confusion(value: object) -> tuple[tuple[int, ...], ...]:
    raw_rows = _exact_list(value, name="metrics.confusion_matrix", length=LABEL_CLASSES)
    return tuple(
        tuple(
            _plain_int(
                item,
                name=f"metrics.confusion_matrix[{row_index}][{column_index}]",
                minimum=0,
                maximum=TEST_IMAGES_RESOURCE.expected_count,
            )
            for column_index, item in enumerate(
                _exact_list(
                    raw_row,
                    name=f"metrics.confusion_matrix[{row_index}]",
                    length=LABEL_CLASSES,
                )
            )
        )
        for row_index, raw_row in enumerate(raw_rows)
    )


def _decode_logits(
    value: object,
) -> tuple[bytes, str, tuple[tuple[str, ...], ...]]:
    logits = _closed_mapping(
        value,
        name="fixed_probes.logits",
        fields=frozenset({"encoding", "float_hex", "sha256", "shape"}),
    )
    _exact_text(logits["encoding"], name="fixed_probes.logits.encoding", expected=_LOGITS_ENCODING)
    raw_shape = _exact_list(logits["shape"], name="fixed_probes.logits.shape", length=2)
    shape = tuple(
        _plain_int(item, name=f"fixed_probes.logits.shape[{index}]", minimum=1, maximum=10_000)
        for index, item in enumerate(raw_shape)
    )
    if shape != (FIXED_PROBE_COUNT, OUTPUT_FEATURES):
        raise EvaluationError("fixed_probes.logits.shape differs from the frozen shape")
    raw_rows = _exact_list(
        logits["float_hex"],
        name="fixed_probes.logits.float_hex",
        length=FIXED_PROBE_COUNT,
    )
    encoded_rows: list[tuple[str, ...]] = []
    payload_parts: list[bytes] = []
    for row_index, raw_row in enumerate(raw_rows):
        row = _exact_list(
            raw_row,
            name=f"fixed_probes.logits.float_hex[{row_index}]",
            length=OUTPUT_FEATURES,
        )
        encoded: list[str] = []
        for column_index, item in enumerate(row):
            decoded = _decode_canonical_float_hex(
                item,
                name=f"fixed_probes.logits.float_hex[{row_index}][{column_index}]",
                non_negative=False,
            )
            try:
                packed = _F32LE.pack(decoded)
            except (OverflowError, struct.error) as error:
                raise EvaluationError("fixed probe logit is outside finite FP32") from error
            round_trip = _F32LE.unpack(packed)[0]
            if round_trip.hex() != decoded.hex():
                raise EvaluationError("fixed probe logit is not exactly representable as FP32")
            payload_parts.append(packed)
            encoded.append(cast(str, item))
        encoded_rows.append(tuple(encoded))
    return (
        b"".join(payload_parts),
        _digest(logits["sha256"], name="fixed_probes.logits.sha256"),
        tuple(encoded_rows),
    )


def decode_evaluation_evidence(data: bytes) -> EvaluationEvidence:
    """Decode bounded canonical evidence and rebuild its sealed FP32 proof."""
    if type(data) is not bytes:
        raise EvaluationError("evaluation evidence input must be exact bytes")
    try:
        document = decode_canonical_json(
            data,
            max_bytes=MAX_EVALUATION_EVIDENCE_BYTES,
            max_depth=8,
            max_items=MAX_EVALUATION_EVIDENCE_ITEMS,
        )
    except (CanonicalJSONError, TypeError, ValueError) as error:
        raise EvaluationError("evaluation evidence is not bounded canonical JSON") from error
    root = _closed_mapping(
        document,
        name="evaluation evidence",
        fields=frozenset(
            {"contract", "dataset", "fixed_probes", "metrics", "schema", "source_checkpoint"}
        ),
    )
    _exact_text(root["schema"], name="schema", expected=EVALUATION_SCHEMA)

    contract = _closed_mapping(
        root["contract"],
        name="contract",
        fields=frozenset(
            {
                "batch_size",
                "confusion_matrix",
                "fixed_probe_rule",
                "loss",
                "macro_f1",
                "normalization",
            }
        ),
    )
    if (
        _plain_int(contract["batch_size"], name="contract.batch_size", minimum=1, maximum=10_000)
        != EVALUATION_BATCH_SIZE
    ):
        raise EvaluationError("contract.batch_size differs from the frozen evaluation contract")
    for field_name, expected in (
        ("confusion_matrix", _CONFUSION_RULE),
        ("fixed_probe_rule", _FIXED_PROBE_RULE),
        ("loss", _LOSS_RULE),
        ("macro_f1", _MACRO_F1_RULE),
        ("normalization", NORMALIZATION_RULE),
    ):
        _exact_text(contract[field_name], name=f"contract.{field_name}", expected=expected)

    dataset = _closed_mapping(
        root["dataset"],
        name="dataset",
        fields=frozenset(
            {"columns", "content", "count", "name", "resources", "rows", "source_commit"}
        ),
    )
    for numeric_field, numeric_expected in (
        ("columns", IMAGE_COLUMNS),
        ("count", TEST_IMAGES_RESOURCE.expected_count),
        ("rows", IMAGE_ROWS),
    ):
        if (
            _plain_int(
                dataset[numeric_field],
                name=f"dataset.{numeric_field}",
                minimum=1,
                maximum=60_000,
            )
            != numeric_expected
        ):
            raise EvaluationError(f"dataset.{numeric_field} differs from the pinned split")
    _exact_text(dataset["name"], name="dataset.name", expected="test")
    _exact_text(
        dataset["source_commit"],
        name="dataset.source_commit",
        expected=FASHION_MNIST_COMMIT,
    )
    content = _closed_mapping(
        dataset["content"],
        name="dataset.content",
        fields=frozenset({"labels_sha256", "pixels_sha256"}),
    )
    evaluation_labels_sha256 = _digest(
        content["labels_sha256"], name="dataset.content.labels_sha256"
    )
    evaluation_pixels_sha256 = _digest(
        content["pixels_sha256"], name="dataset.content.pixels_sha256"
    )
    resources = _exact_list(dataset["resources"], name="dataset.resources", length=2)
    for index, (raw_resource, expected_resource) in enumerate(
        zip(resources, (TEST_IMAGES_RESOURCE, TEST_LABELS_RESOURCE), strict=True)
    ):
        resource = _closed_mapping(
            raw_resource,
            name=f"dataset.resources[{index}]",
            fields=frozenset({"expected_count", "filename", "kind", "sha256"}),
        )
        if (
            _plain_int(
                resource["expected_count"],
                name=f"dataset.resources[{index}].expected_count",
                minimum=1,
                maximum=60_000,
            )
            != expected_resource.expected_count
        ):
            raise EvaluationError("dataset resource count differs from the pinned contract")
        for field_name, expected in (
            ("filename", expected_resource.filename),
            ("kind", expected_resource.kind),
            ("sha256", expected_resource.sha256),
        ):
            _exact_text(
                resource[field_name],
                name=f"dataset.resources[{index}].{field_name}",
                expected=expected,
            )

    fixed_probes = _closed_mapping(
        root["fixed_probes"],
        name="fixed_probes",
        fields=frozenset({"logits", "predictions", "sample_ids", "targets"}),
    )
    probe_logits_f32le, probe_logits_sha256, probe_logits_hex = _decode_logits(
        fixed_probes["logits"]
    )
    probe_sample_ids = _decode_probe_ids(fixed_probes["sample_ids"])
    probe_targets = _decode_class_list(
        fixed_probes["targets"], name="fixed_probes.targets", length=FIXED_PROBE_COUNT
    )
    probe_predictions = _decode_class_list(
        fixed_probes["predictions"],
        name="fixed_probes.predictions",
        length=FIXED_PROBE_COUNT,
    )

    metrics = _closed_mapping(
        root["metrics"],
        name="metrics",
        fields=frozenset(
            {
                "accuracy_hex",
                "confusion_matrix",
                "correct_count",
                "loss_hex",
                "macro_f1_hex",
                "per_class_f1_hex",
                "sample_count",
            }
        ),
    )
    sample_count = _plain_int(
        metrics["sample_count"], name="metrics.sample_count", minimum=1, maximum=60_000
    )
    correct_count = _plain_int(
        metrics["correct_count"], name="metrics.correct_count", minimum=0, maximum=sample_count
    )
    per_class_f1_hex = tuple(
        cast(str, item)
        for item in _exact_list(
            metrics["per_class_f1_hex"],
            name="metrics.per_class_f1_hex",
            length=LABEL_CLASSES,
        )
    )
    confusion_matrix = _decode_confusion(metrics["confusion_matrix"])

    source = _closed_mapping(
        root["source_checkpoint"],
        name="source_checkpoint",
        fields=frozenset(
            {
                "commit_sha256",
                "config_sha256",
                "dataset_sha256",
                "generation",
                "global_step",
                "logical_state_sha256",
                "manifest_sha256",
                "model_schema_sha256",
                "model_state_sha256",
                "optimizer_state_sha256",
                "run_id",
                "training_state_sha256",
            }
        ),
    )
    result = _new_evidence(
        origin=_DECODED_EVIDENCE_ORIGIN,
        run_id=_digest(source["run_id"], name="source_checkpoint.run_id"),
        source_generation=_plain_int(
            source["generation"],
            name="source_checkpoint.generation",
            minimum=0,
            maximum=(1 << 63) - 1,
        ),
        source_commit_sha256=_digest(
            source["commit_sha256"], name="source_checkpoint.commit_sha256"
        ),
        source_manifest_sha256=_digest(
            source["manifest_sha256"], name="source_checkpoint.manifest_sha256"
        ),
        global_step=_plain_int(
            source["global_step"],
            name="source_checkpoint.global_step",
            minimum=0,
            maximum=(1 << 63) - 1,
        ),
        config_sha256=_digest(source["config_sha256"], name="source_checkpoint.config_sha256"),
        dataset_sha256=_digest(source["dataset_sha256"], name="source_checkpoint.dataset_sha256"),
        model_schema_sha256=_digest(
            source["model_schema_sha256"], name="source_checkpoint.model_schema_sha256"
        ),
        model_state_sha256=_digest(
            source["model_state_sha256"], name="source_checkpoint.model_state_sha256"
        ),
        optimizer_state_sha256=_digest(
            source["optimizer_state_sha256"], name="source_checkpoint.optimizer_state_sha256"
        ),
        training_state_sha256=_digest(
            source["training_state_sha256"], name="source_checkpoint.training_state_sha256"
        ),
        logical_state_sha256=_digest(
            source["logical_state_sha256"], name="source_checkpoint.logical_state_sha256"
        ),
        evaluation_pixels_sha256=evaluation_pixels_sha256,
        evaluation_labels_sha256=evaluation_labels_sha256,
        sample_count=sample_count,
        correct_count=correct_count,
        loss_hex=metrics["loss_hex"],
        accuracy_hex=metrics["accuracy_hex"],
        per_class_f1_hex=per_class_f1_hex,
        macro_f1_hex=metrics["macro_f1_hex"],
        confusion_matrix=confusion_matrix,
        probe_sample_ids=probe_sample_ids,
        probe_targets=probe_targets,
        probe_predictions=probe_predictions,
        probe_logits_f32le=probe_logits_f32le,
        probe_logits_sha256=probe_logits_sha256,
        probe_logits_hex=probe_logits_hex,
    )
    if encode_evaluation_evidence(result) != data:
        raise EvaluationError("evaluation evidence does not round-trip to the closed schema")
    return result


def evaluate_verified_checkpoint(
    head: VerifiedCheckpointHead,
    expectations: CheckpointExpectations,
    workload: FashionMNISTWorkload,
    cache_directory: str | os.PathLike[str],
) -> EvaluationEvidence:
    """Evaluate verified state using data loaded from the caller's pinned cache.

    External cache-location freshness and rollback anchors remain the
    supervisor's responsibility.  This function validates all trusted state
    before touching the cache, then invokes the fail-closed pinned loader.
    """
    import torch
    from torch.nn import functional

    from shardlift.tensor_runtime import (
        FashionMLP,
        TensorRegistry,
        configure_deterministic_torch,
        load_model_chunks,
        model_state_root,
        tensor_to_f32le,
    )

    rebuilt_workload = _snapshot_workload(workload)
    try:
        trusted_expectations = validate_recovery_inputs(expectations).expectations
        verified_head = validate_verified_checkpoint_head(head, trusted_expectations)
    except (AttributeError, TypeError, ValueError) as error:
        raise EvaluationError(
            "checkpoint head or trusted expectations failed revalidation"
        ) from error
    _validate_workload_binding(rebuilt_workload, trusted_expectations)
    try:
        loaded_dataset = load_fashion_mnist(cache_directory)
    except (OSError, TypeError, ValueError) as error:
        raise EvaluationError("pinned Fashion-MNIST cache loading failed") from error
    test_split = _snapshot_loaded_dataset(loaded_dataset, rebuilt_workload)

    manifest = verified_head.manifest
    try:
        configure_deterministic_torch(rebuilt_workload.model_seed)
        model = FashionMLP(seed=rebuilt_workload.model_seed)
        registry = TensorRegistry.from_model(model)
        if registry.model_spec != trusted_expectations.model_spec:
            raise EvaluationError("runtime model registry differs from trusted expectations")
        load_model_chunks(model, registry, verified_head.object_state.model_chunks)
        loaded_model_root = model_state_root(model, registry)
    except EvaluationError:
        raise
    except (AttributeError, TypeError, ValueError, RuntimeError) as error:
        raise EvaluationError(
            "verified model state could not be loaded into the CPU runtime"
        ) from error
    if loaded_model_root != manifest.roots.model_state_sha256:
        raise EvaluationError("loaded model bytes differ from the verified model state root")

    model.eval()
    losses: list[float] = []
    confusion_lists = [[0 for _ in range(LABEL_CLASSES)] for _ in range(LABEL_CLASSES)]
    predictions: list[int] = []
    probe_logits = torch.empty(
        (FIXED_PROBE_COUNT, OUTPUT_FEATURES),
        dtype=torch.float32,
        device="cpu",
    )
    probe_written = 0
    try:
        with torch.inference_mode():
            for start in range(0, test_split.count, EVALUATION_BATCH_SIZE):
                end = min(start + EVALUATION_BATCH_SIZE, test_split.count)
                inputs, targets = _batch_tensors(test_split, start=start, end=end)
                logits = _require_logits(model(inputs), batch_size=end - start)
                per_sample_loss = functional.cross_entropy(logits, targets, reduction="none")
                if (
                    per_sample_loss.dtype is not torch.float32
                    or tuple(per_sample_loss.shape) != (end - start,)
                    or not bool(torch.isfinite(per_sample_loss).all().item())
                ):
                    raise EvaluationError("cross-entropy produced invalid per-sample losses")
                losses.extend(float(item) for item in per_sample_loss.tolist())
                batch_predictions = logits.argmax(dim=1)
                if batch_predictions.dtype is not torch.int64 or tuple(batch_predictions.shape) != (
                    end - start,
                ):
                    raise EvaluationError("argmax produced an invalid prediction tensor")
                target_values = cast(list[int], targets.tolist())
                prediction_values = cast(list[int], batch_predictions.tolist())
                for target, prediction in zip(target_values, prediction_values, strict=True):
                    confusion_lists[target][prediction] += 1
                predictions.extend(prediction_values)

                if start < FIXED_PROBE_COUNT:
                    retained = min(end, FIXED_PROBE_COUNT) - start
                    probe_logits[probe_written : probe_written + retained].copy_(logits[:retained])
                    probe_written += retained
    except EvaluationError:
        raise
    except (TypeError, ValueError, RuntimeError) as error:
        raise EvaluationError("deterministic CPU evaluation failed") from error

    if (
        len(losses) != test_split.count
        or len(predictions) != test_split.count
        or probe_written != FIXED_PROBE_COUNT
    ):
        raise EvaluationError("evaluation did not cover the exact declared sample set")
    confusion = tuple(tuple(row) for row in confusion_lists)
    correct_count = sum(confusion[index][index] for index in range(LABEL_CLASSES))
    mean_loss = float(math.fsum(losses) / test_split.count)
    accuracy = float(correct_count / test_split.count)
    per_class_f1 = _per_class_f1(confusion)
    macro_f1 = float(math.fsum(per_class_f1) / LABEL_CLASSES)

    probe_logits_f32le = tensor_to_f32le(probe_logits)
    flat_probe_logits = cast(list[float], probe_logits.reshape(-1).tolist())
    probe_logits_hex = tuple(
        tuple(
            flat_probe_logits[row * OUTPUT_FEATURES + column].hex()
            for column in range(OUTPUT_FEATURES)
        )
        for row in range(FIXED_PROBE_COUNT)
    )
    return _new_evidence(
        origin=_EVALUATED_EVIDENCE_ORIGIN,
        run_id=manifest.run_id,
        source_generation=manifest.generation,
        source_commit_sha256=verified_head.head.commit_sha256,
        source_manifest_sha256=verified_head.head.verified_manifest.manifest_sha256,
        global_step=manifest.global_step,
        config_sha256=manifest.config_sha256,
        dataset_sha256=manifest.dataset_sha256,
        model_schema_sha256=manifest.model_schema_sha256,
        model_state_sha256=manifest.roots.model_state_sha256,
        optimizer_state_sha256=manifest.roots.optimizer_state_sha256,
        training_state_sha256=manifest.roots.training_state_sha256,
        logical_state_sha256=manifest.roots.logical_state_sha256,
        evaluation_pixels_sha256=hashlib.sha256(test_split.pixels).hexdigest(),
        evaluation_labels_sha256=hashlib.sha256(test_split.labels).hexdigest(),
        sample_count=test_split.count,
        correct_count=correct_count,
        loss_hex=_canonical_float_hex(mean_loss, name="loss", non_negative=True),
        accuracy_hex=_canonical_float_hex(accuracy, name="accuracy", non_negative=True),
        per_class_f1_hex=tuple(
            _canonical_float_hex(item, name="per-class F1", non_negative=True)
            for item in per_class_f1
        ),
        macro_f1_hex=_canonical_float_hex(macro_f1, name="macro F1", non_negative=True),
        confusion_matrix=confusion,
        probe_sample_ids=FIXED_PROBE_SAMPLE_IDS,
        probe_targets=tuple(test_split.labels[:FIXED_PROBE_COUNT]),
        probe_predictions=tuple(predictions[:FIXED_PROBE_COUNT]),
        probe_logits_f32le=probe_logits_f32le,
        probe_logits_sha256=hashlib.sha256(probe_logits_f32le).hexdigest(),
        probe_logits_hex=probe_logits_hex,
    )


def verify_evaluation_evidence(
    evidence: EvaluationEvidence,
    head: VerifiedCheckpointHead,
    expectations: CheckpointExpectations,
    workload: FashionMNISTWorkload,
    cache_directory: str | os.PathLike[str],
) -> EvaluationEvidence:
    """Recompute persisted evidence against trusted state and pinned data.

    The returned value was produced by the evaluator in this process.  External
    checkpoint freshness and rollback anchors remain the caller's responsibility.
    """

    supplied = encode_evaluation_evidence(evidence)
    recomputed = evaluate_verified_checkpoint(
        head,
        expectations,
        workload,
        cache_directory,
    )
    if supplied != encode_evaluation_evidence(recomputed):
        raise EvaluationError("evaluation evidence does not match a fresh deterministic evaluation")
    return recomputed


__all__ = [
    "EVALUATION_BATCH_SIZE",
    "EVALUATION_SCHEMA",
    "FIXED_PROBE_COUNT",
    "FIXED_PROBE_SAMPLE_IDS",
    "FIXED_PROBE_TARGETS",
    "MAX_EVALUATION_EVIDENCE_BYTES",
    "EvaluationError",
    "EvaluationEvidence",
    "decode_evaluation_evidence",
    "encode_evaluation_evidence",
    "evaluate_verified_checkpoint",
    "verify_evaluation_evidence",
]
