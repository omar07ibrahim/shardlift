from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import FrozenInstanceError
from typing import Final, cast

import pytest
import torch

import shardlift.workload as workload_module
from shardlift.adamw import AdamWHyperparameters
from shardlift.canonical import canonical_sha256
from shardlift.fashion_mnist import (
    FASHION_MNIST_COMMIT,
    IMAGE_COLUMNS,
    IMAGE_ROWS,
    LABEL_CLASSES,
    TRAIN_IMAGES_RESOURCE,
    TRAIN_LABELS_RESOURCE,
    FashionMNISTSplit,
)
from shardlift.ledger import GLOBAL_BATCH_SIZE, LOGICAL_SLOT_COUNT, SLOT_SIZE
from shardlift.tensor_runtime import INPUT_FEATURES, ModelSpec
from shardlift.workload import (
    MAX_MODEL_SEED,
    MAX_RUN_SEED,
    NORMALIZATION_RULE,
    SLOT_ASSIGNMENT_RULE,
    SUBSET_RULE,
    FashionMNISTWorkload,
    MaterializedSlot,
    WorkloadError,
)

FIXTURE_COUNT: Final = GLOBAL_BATCH_SIZE * 2
MODEL_SEED: Final = 2718


@pytest.fixture(scope="module")
def deterministic_split() -> FashionMNISTSplit:
    pixels = bytes(
        (sample_id * 37 + pixel_offset * 17) % 256
        for sample_id in range(FIXTURE_COUNT)
        for pixel_offset in range(INPUT_FEATURES)
    )
    labels = bytes(sample_id % LABEL_CLASSES for sample_id in range(FIXTURE_COUNT))
    return FashionMNISTSplit(
        name="train",
        count=FIXTURE_COUNT,
        rows=IMAGE_ROWS,
        columns=IMAGE_COLUMNS,
        pixels=pixels,
        labels=labels,
    )


@pytest.fixture
def workload(deterministic_split: FashionMNISTSplit) -> FashionMNISTWorkload:
    return FashionMNISTWorkload(
        deterministic_split,
        tuple(range(GLOBAL_BATCH_SIZE)),
        run_seed=1729,
        model_seed=MODEL_SEED,
    )


def test_identity_binds_pinned_dataset_subset_model_optimizer_and_batch_contract(
    workload: FashionMNISTWorkload,
) -> None:
    dataset = cast(dict[str, object], workload.dataset_identity())
    split_record = cast(dict[str, object], dataset["split"])
    content = cast(dict[str, object], dataset["content"])
    resources = cast(list[dict[str, object]], dataset["resources"])

    assert dataset["source_commit"] == FASHION_MNIST_COMMIT
    assert dataset["normalization"] == NORMALIZATION_RULE
    assert split_record == {
        "columns": 28,
        "image_count": FIXTURE_COUNT,
        "input_features": 784,
        "label_classes": 10,
        "label_count": FIXTURE_COUNT,
        "name": "train",
        "rows": 28,
    }
    assert content == {
        "labels_sha256": hashlib.sha256(workload.split.labels).hexdigest(),
        "pixels_sha256": hashlib.sha256(workload.split.pixels).hexdigest(),
    }
    assert resources == [
        {
            "expected_count": TRAIN_IMAGES_RESOURCE.expected_count,
            "filename": TRAIN_IMAGES_RESOURCE.filename,
            "kind": "images",
            "sha256": TRAIN_IMAGES_RESOURCE.sha256,
        },
        {
            "expected_count": TRAIN_LABELS_RESOURCE.expected_count,
            "filename": TRAIN_LABELS_RESOURCE.filename,
            "kind": "labels",
            "sha256": TRAIN_LABELS_RESOURCE.sha256,
        },
    ]
    assert workload.dataset_sha256 == canonical_sha256(workload.dataset_identity())

    config = cast(dict[str, object], workload.config_identity())
    batch = cast(dict[str, object], config["batch_contract"])
    subset = cast(dict[str, object], config["subset"])
    model = cast(dict[str, object], config["model"])
    optimizer = cast(dict[str, object], config["optimizer"])
    assert batch == {
        "drop_last": False,
        "global_batch_size": 96,
        "logical_slot_count": 12,
        "partial_batches": "forbidden",
        "slot_assignment": SLOT_ASSIGNMENT_RULE,
        "slot_size": 8,
    }
    assert subset["rule"] == SUBSET_RULE
    assert subset["sample_count"] == GLOBAL_BATCH_SIZE
    assert subset["sample_ids"] == list(range(GLOBAL_BATCH_SIZE))
    assert subset["sample_ids_sha256"] == workload.sample_ids_sha256
    assert config["run_seed"] == 1729
    assert config["run_seed_hex"] == "00000000000006c1"
    assert config["dataset_sha256"] == workload.dataset_sha256
    assert model == {
        "initialization_seed": MODEL_SEED,
        "initialization_seed_hex": "0000000000000a9e",
        "schema": workload.model_spec.canonical_digest_input(),
        "sha256": workload.model_spec.sha256,
    }
    assert optimizer["algorithm"] == "adamw"
    assert optimizer["hyperparameters"] == AdamWHyperparameters().canonical_digest_input()
    assert optimizer["flags"] == {
        "amsgrad": False,
        "capturable": False,
        "differentiable": False,
        "foreach": False,
        "fused": False,
        "maximize": False,
    }
    assert workload.config_sha256 == canonical_sha256(workload.config_identity())
    assert workload.workload_sha256 == canonical_sha256(workload.workload_identity())
    assert workload.batch_count == 1
    assert len(workload.dataset_sha256) == len(workload.config_sha256) == 64


def test_identities_are_deterministic_and_domain_separate_data_from_configuration(
    deterministic_split: FashionMNISTSplit,
) -> None:
    ids = tuple(range(GLOBAL_BATCH_SIZE))
    first = FashionMNISTWorkload(deterministic_split, ids, run_seed=7, model_seed=11)
    repeated = FashionMNISTWorkload(deterministic_split, ids, run_seed=7, model_seed=11)
    another_seed = FashionMNISTWorkload(deterministic_split, ids, run_seed=8, model_seed=11)
    another_model_seed = FashionMNISTWorkload(deterministic_split, ids, run_seed=7, model_seed=12)
    reversed_subset = FashionMNISTWorkload(
        deterministic_split,
        tuple(reversed(ids)),
        run_seed=7,
        model_seed=11,
    )

    assert first.dataset_sha256 == repeated.dataset_sha256 == another_seed.dataset_sha256
    assert first.config_sha256 == repeated.config_sha256
    assert first.workload_sha256 == repeated.workload_sha256
    assert first.config_sha256 != another_seed.config_sha256
    assert first.workload_sha256 != another_seed.workload_sha256
    assert first.dataset_sha256 == another_model_seed.dataset_sha256
    assert first.config_sha256 != another_model_seed.config_sha256
    assert first.workload_sha256 != another_model_seed.workload_sha256
    assert first.sample_ids_sha256 != reversed_subset.sample_ids_sha256
    assert first.config_sha256 != reversed_subset.config_sha256

    changed_pixels = bytearray(deterministic_split.pixels)
    changed_pixels[0] ^= 1
    changed_split = FashionMNISTSplit(
        name="train",
        count=deterministic_split.count,
        rows=deterministic_split.rows,
        columns=deterministic_split.columns,
        pixels=bytes(changed_pixels),
        labels=deterministic_split.labels,
    )
    changed_data = FashionMNISTWorkload(changed_split, ids, run_seed=7, model_seed=11)
    assert first.dataset_sha256 != changed_data.dataset_sha256
    assert first.config_sha256 != changed_data.config_sha256
    assert first.workload_sha256 != changed_data.workload_sha256


def test_workload_is_frozen_and_copies_the_ordered_subset(workload: FashionMNISTWorkload) -> None:
    mutable_ids = list(range(GLOBAL_BATCH_SIZE))
    copied = FashionMNISTWorkload(
        workload.split,
        mutable_ids,
        run_seed=workload.run_seed,
        model_seed=workload.model_seed,
    )
    mutable_ids.reverse()

    assert copied.sample_ids == tuple(range(GLOBAL_BATCH_SIZE))
    assert isinstance(copied.sample_ids, tuple)
    with pytest.raises(FrozenInstanceError):
        copied.run_seed = 9  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        copied.model_seed = 9  # type: ignore[misc]


def test_slot_materialization_is_exact_ordered_owning_and_repeatable(
    workload: FashionMNISTWorkload,
) -> None:
    ids = (0, 95, 7, 42, 3, 88, 11, 64)
    slot = workload.materialize_slot(ids)

    expected_pixels = [
        workload.split.pixels[sample_id * INPUT_FEATURES + pixel_offset]
        for sample_id in ids
        for pixel_offset in range(INPUT_FEATURES)
    ]
    expected_inputs = torch.tensor(expected_pixels, dtype=torch.float32).reshape(
        SLOT_SIZE, INPUT_FEATURES
    )
    expected_inputs.div_(255.0)
    expected_targets = torch.tensor(
        [workload.split.labels[sample_id] for sample_id in ids], dtype=torch.int64
    )

    assert slot.sample_ids == ids
    assert slot.inputs.shape == (8, 784)
    assert slot.targets.shape == (8,)
    assert slot.inputs.dtype is torch.float32
    assert slot.targets.dtype is torch.int64
    assert slot.inputs.device.type == slot.targets.device.type == "cpu"
    assert slot.inputs.is_contiguous() and slot.targets.is_contiguous()
    assert slot.inputs._base is slot.targets._base is None
    assert slot.inputs.storage_offset() == slot.targets.storage_offset() == 0
    assert slot.inputs.untyped_storage().nbytes() == slot.inputs.numel() * 4
    assert slot.targets.untyped_storage().nbytes() == slot.targets.numel() * 8
    assert not slot.inputs.requires_grad and not slot.targets.requires_grad
    assert torch.equal(slot.inputs, expected_inputs)
    assert torch.equal(slot.targets, expected_targets)
    assert slot.inputs[0, 0].item() == 0.0
    assert slot.inputs[0, 15].item() == 1.0

    split_pixel = workload.split.pixels[0]
    split_label = workload.split.labels[0]
    slot.inputs.fill_(-1.0)
    slot.targets.fill_(9)
    repeated = workload.materialize_slot(ids)
    assert torch.equal(repeated.inputs, expected_inputs)
    assert torch.equal(repeated.targets, expected_targets)
    assert workload.split.pixels[0] == split_pixel
    assert workload.split.labels[0] == split_label
    assert repeated.inputs.data_ptr() != slot.inputs.data_ptr()
    assert repeated.targets.data_ptr() != slot.targets.data_ptr()


@pytest.mark.parametrize(
    ("sample_ids", "message"),
    [
        ((), "positive multiple"),
        (tuple(range(GLOBAL_BATCH_SIZE - 1)), "positive multiple"),
        ((True, *range(1, GLOBAL_BATCH_SIZE)), "must be an integer"),
        ((-1, *range(1, GLOBAL_BATCH_SIZE)), r"must be in \[0,"),
        ((*range(GLOBAL_BATCH_SIZE - 1), FIXTURE_COUNT), r"must be in \[0,"),
        ((*range(GLOBAL_BATCH_SIZE - 1), 0), "must be unique"),
        ("not-ids", "must be a sequence"),
    ],
)
def test_workload_rejects_invalid_subset_definitions(
    deterministic_split: FashionMNISTSplit,
    sample_ids: object,
    message: str,
) -> None:
    with pytest.raises(WorkloadError, match=message):
        FashionMNISTWorkload(
            deterministic_split,
            cast(Sequence[int], sample_ids),
            run_seed=0,
            model_seed=0,
        )


@pytest.mark.parametrize("run_seed", [True, -1, MAX_RUN_SEED + 1])
def test_workload_rejects_invalid_seed(
    deterministic_split: FashionMNISTSplit, run_seed: object
) -> None:
    with pytest.raises(WorkloadError, match="run_seed"):
        FashionMNISTWorkload(
            deterministic_split,
            tuple(range(GLOBAL_BATCH_SIZE)),
            run_seed=cast(int, run_seed),
            model_seed=0,
        )


@pytest.mark.parametrize("model_seed", [True, -1, MAX_MODEL_SEED + 1])
def test_workload_rejects_invalid_model_seed(
    deterministic_split: FashionMNISTSplit, model_seed: object
) -> None:
    with pytest.raises(WorkloadError, match="model_seed"):
        FashionMNISTWorkload(
            deterministic_split,
            tuple(range(GLOBAL_BATCH_SIZE)),
            run_seed=0,
            model_seed=cast(int, model_seed),
        )


def test_workload_rejects_foreign_schema_optimizer_source_and_split(
    deterministic_split: FashionMNISTSplit,
) -> None:
    ids = tuple(range(GLOBAL_BATCH_SIZE))
    with pytest.raises(WorkloadError, match="FashionMNISTSplit"):
        FashionMNISTWorkload(cast(FashionMNISTSplit, object()), ids, run_seed=0, model_seed=0)
    for source_commit in ("0" * 40, cast(str, 7)):
        with pytest.raises(WorkloadError, match="pinned Fashion-MNIST commit"):
            FashionMNISTWorkload(
                deterministic_split,
                ids,
                run_seed=0,
                model_seed=0,
                source_commit=source_commit,
            )
    with pytest.raises(WorkloadError, match="model_spec"):
        FashionMNISTWorkload(
            deterministic_split,
            ids,
            run_seed=0,
            model_seed=0,
            model_spec=cast(ModelSpec, object()),
        )
    with pytest.raises(WorkloadError, match="adamw must be"):
        FashionMNISTWorkload(
            deterministic_split,
            ids,
            run_seed=0,
            model_seed=0,
            adamw=cast(AdamWHyperparameters, object()),
        )
    with pytest.raises(WorkloadError, match=r"frozen v0\.1"):
        FashionMNISTWorkload(
            deterministic_split,
            ids,
            run_seed=0,
            model_seed=0,
            adamw=AdamWHyperparameters(weight_decay=0.0),
        )

    wrong_shape = FashionMNISTSplit(
        name="train",
        count=GLOBAL_BATCH_SIZE,
        rows=14,
        columns=56,
        pixels=bytes(GLOBAL_BATCH_SIZE * INPUT_FEATURES),
        labels=bytes(GLOBAL_BATCH_SIZE),
    )
    with pytest.raises(WorkloadError, match="28x28"):
        FashionMNISTWorkload(wrong_shape, ids, run_seed=0, model_seed=0)

    bad_labels = bytearray(deterministic_split.labels)
    bad_labels[0] = LABEL_CLASSES
    invalid_labels = FashionMNISTSplit(
        name="train",
        count=deterministic_split.count,
        rows=IMAGE_ROWS,
        columns=IMAGE_COLUMNS,
        pixels=deterministic_split.pixels,
        labels=bytes(bad_labels),
    )
    with pytest.raises(WorkloadError, match="outside"):
        FashionMNISTWorkload(invalid_labels, ids, run_seed=0, model_seed=0)


def test_contract_drift_and_incomplete_resource_set_fail_closed(
    deterministic_split: FashionMNISTSplit, monkeypatch: pytest.MonkeyPatch
) -> None:
    ids = tuple(range(GLOBAL_BATCH_SIZE))
    monkeypatch.setattr(workload_module, "INPUT_FEATURES", 783)
    with pytest.raises(WorkloadError, match="model input"):
        FashionMNISTWorkload(deterministic_split, ids, run_seed=0, model_seed=0)
    monkeypatch.setattr(workload_module, "INPUT_FEATURES", 784)
    monkeypatch.setattr(workload_module, "OUTPUT_FEATURES", 9)
    with pytest.raises(WorkloadError, match="model output"):
        FashionMNISTWorkload(deterministic_split, ids, run_seed=0, model_seed=0)
    monkeypatch.setattr(workload_module, "OUTPUT_FEATURES", 10)
    monkeypatch.setattr(
        workload_module,
        "FASHION_MNIST_RESOURCES",
        (TRAIN_IMAGES_RESOURCE,),
    )
    with pytest.raises(WorkloadError, match="exactly one pinned"):
        FashionMNISTWorkload(deterministic_split, ids, run_seed=0, model_seed=0)


@pytest.mark.parametrize(
    ("sample_ids", "message"),
    [
        ("not-ids", "must be a sequence"),
        (tuple(range(SLOT_SIZE - 1)), "exactly 8"),
        ((True, 1, 2, 3, 4, 5, 6, 7), "must be an integer"),
        ((-1, 1, 2, 3, 4, 5, 6, 7), r"must be in \[0,"),
        ((FIXTURE_COUNT, 1, 2, 3, 4, 5, 6, 7), r"must be in \[0,"),
        ((0, 0, 2, 3, 4, 5, 6, 7), "must be unique"),
        ((100, 1, 2, 3, 4, 5, 6, 7), "configured subset"),
    ],
)
def test_materialize_slot_rejects_invalid_or_foreign_sample_ids(
    workload: FashionMNISTWorkload,
    sample_ids: object,
    message: str,
) -> None:
    with pytest.raises(WorkloadError, match=message):
        workload.materialize_slot(cast(Sequence[int], sample_ids))


def _valid_slot_tensors() -> tuple[torch.Tensor, torch.Tensor]:
    return (
        torch.zeros((SLOT_SIZE, INPUT_FEATURES), dtype=torch.float32),
        torch.zeros(SLOT_SIZE, dtype=torch.int64),
    )


def test_materialized_slot_rejects_bad_ids_foreign_tensors_dtype_and_shape() -> None:
    inputs, targets = _valid_slot_tensors()
    ids = tuple(range(SLOT_SIZE))
    with pytest.raises(WorkloadError, match="tuple of exactly"):
        MaterializedSlot(cast(tuple[int, ...], list(ids)), inputs.clone(), targets.clone())
    with pytest.raises(WorkloadError, match="must be an integer"):
        MaterializedSlot((True, *ids[1:]), inputs.clone(), targets.clone())
    with pytest.raises(WorkloadError, match="must be unique"):
        MaterializedSlot((0, 0, *ids[2:]), inputs.clone(), targets.clone())
    with pytest.raises(WorkloadError, match=r"torch\.Tensor"):
        MaterializedSlot(ids, cast(torch.Tensor, object()), targets.clone())
    with pytest.raises(WorkloadError, match="unindexed CPU"):
        MaterializedSlot(ids, torch.empty((8, 784), device="meta"), targets.clone())
    sparse = torch.sparse_coo_tensor(
        torch.empty((2, 0), dtype=torch.int64),
        torch.empty(0),
        size=(SLOT_SIZE, INPUT_FEATURES),
        check_invariants=False,
    )
    with pytest.raises(WorkloadError, match="strided"):
        MaterializedSlot(ids, sparse, targets.clone())
    with pytest.raises(WorkloadError, match="dtype"):
        MaterializedSlot(ids, inputs.to(torch.float64), targets.clone())
    with pytest.raises(WorkloadError, match="shape"):
        MaterializedSlot(ids, torch.zeros((7, 784)), targets.clone())
    with pytest.raises(WorkloadError, match="targets must have dtype"):
        MaterializedSlot(ids, inputs.clone(), targets.to(torch.int32))
    with pytest.raises(WorkloadError, match="targets must have shape"):
        MaterializedSlot(ids, inputs.clone(), torch.zeros((8, 1), dtype=torch.int64))


def test_materialized_slot_rejects_noncontiguous_views_storage_grad_and_values() -> None:
    inputs, targets = _valid_slot_tensors()
    ids = tuple(range(SLOT_SIZE))
    noncontiguous = torch.empty((INPUT_FEATURES, SLOT_SIZE)).transpose(0, 1)
    with pytest.raises(WorkloadError, match="contiguous"):
        MaterializedSlot(ids, noncontiguous, targets.clone())

    view = torch.empty(SLOT_SIZE * INPUT_FEATURES).reshape(SLOT_SIZE, INPUT_FEATURES)
    with pytest.raises(WorkloadError, match="owning tensor"):
        MaterializedSlot(ids, view, targets.clone())

    oversized_storage = torch.empty(SLOT_SIZE * INPUT_FEATURES + 1)
    oversized_storage.resize_(SLOT_SIZE, INPUT_FEATURES)
    with pytest.raises(WorkloadError, match="exactly its tensor bytes"):
        MaterializedSlot(ids, oversized_storage, targets.clone())

    requiring_grad = inputs.clone().requires_grad_(True)
    with pytest.raises(WorkloadError, match="must not require gradients"):
        MaterializedSlot(ids, requiring_grad, targets.clone())

    for value, message in (
        (float("nan"), "finite"),
        (-0.1, "closed interval"),
        (1.1, "closed interval"),
    ):
        bad_inputs = inputs.clone()
        bad_inputs[0, 0] = value
        with pytest.raises(WorkloadError, match=message):
            MaterializedSlot(ids, bad_inputs, targets.clone())

    for target in (-1, LABEL_CLASSES):
        bad_targets = targets.clone()
        bad_targets[0] = target
        with pytest.raises(WorkloadError, match="class indices"):
            MaterializedSlot(ids, inputs.clone(), bad_targets)

    target_view = torch.zeros(SLOT_SIZE + 1, dtype=torch.int64)[:SLOT_SIZE]
    with pytest.raises(WorkloadError, match="owning tensor"):
        MaterializedSlot(ids, inputs.clone(), target_view)


def test_public_contract_constants_remain_aligned() -> None:
    assert IMAGE_ROWS * IMAGE_COLUMNS == INPUT_FEATURES == 784
    assert GLOBAL_BATCH_SIZE == LOGICAL_SLOT_COUNT * SLOT_SIZE == 96
    assert NORMALIZATION_RULE == "uint8-to-owning-cpu-float32-div-255-no-mean-no-std-v1"
