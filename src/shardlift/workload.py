"""Frozen Fashion-MNIST tensorization and workload identity boundary.

Production callers are expected to obtain ``FashionMNISTSplit`` from
``load_fashion_mnist``: this layer does not acquire data, access the network, or
offer a synthetic fallback.  The compressed-resource hashes bind that loader's
provenance, while hashes of the supplied immutable IDX payload bind the exact
split object materialized by workers.  Explicit deterministic split objects are
therefore suitable as test fixtures without becoming a production fallback.

Pixel normalization is exactly ``uint8 -> CPU float32 / 255.0``.  There is no
mean subtraction, standard-deviation scaling, augmentation, or implicit dtype
policy.  Every materialization returns fresh owning tensors so worker mutation
cannot alter the immutable split or another slot.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Final

import torch

from shardlift.adamw import AdamWHyperparameters
from shardlift.canonical import JSONValue, canonical_sha256
from shardlift.fashion_mnist import (
    FASHION_MNIST_COMMIT,
    FASHION_MNIST_RESOURCES,
    IMAGE_COLUMNS,
    IMAGE_ROWS,
    LABEL_CLASSES,
    FashionMNISTResource,
    FashionMNISTSplit,
)
from shardlift.ledger import (
    GLOBAL_BATCH_SIZE,
    LOGICAL_SLOT_COUNT,
    PERMUTATION_ALGORITHM,
    SLOT_SIZE,
)
from shardlift.tensor_runtime import INPUT_FEATURES, OUTPUT_FEATURES, ModelSpec

NORMALIZATION_RULE: Final = "uint8-to-owning-cpu-float32-div-255-no-mean-no-std-v1"
SUBSET_RULE: Final = "explicit-ordered-unique-sample-ids-v1"
SLOT_ASSIGNMENT_RULE: Final = "slot-index-mod-world-size-v1"
WORKLOAD_SCHEMA_VERSION: Final = 1
MAX_RUN_SEED: Final = (1 << 63) - 1
MAX_MODEL_SEED: Final = (1 << 63) - 1

_DEFAULT_ADAMW: Final = AdamWHyperparameters()
_EXPECTED_FEATURES: Final = IMAGE_ROWS * IMAGE_COLUMNS


class WorkloadError(ValueError):
    """Raised when workload identity or tensor materialization is unsafe."""


def _plain_int(value: object, *, name: str, minimum: int, maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise WorkloadError(f"{name} must be an integer")
    if value < minimum or value > maximum:
        raise WorkloadError(f"{name} must be in [{minimum}, {maximum}]")
    return value


def _sequence(value: object, *, name: str) -> tuple[object, ...]:
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, Sequence):
        raise WorkloadError(f"{name} must be a sequence")
    return tuple(value)


def _selected_resources(split_name: str) -> tuple[FashionMNISTResource, ...]:
    resources = tuple(
        resource for resource in FASHION_MNIST_RESOURCES if resource.split == split_name
    )
    if tuple(resource.kind for resource in resources) != ("images", "labels"):
        raise WorkloadError("selected split must have exactly one pinned image and label resource")
    return resources


def _resource_record(resource: FashionMNISTResource) -> dict[str, JSONValue]:
    return {
        "expected_count": resource.expected_count,
        "filename": resource.filename,
        "kind": resource.kind,
        "sha256": resource.sha256,
    }


def _is_strided_tensor(value: object) -> bool:
    return bool(getattr(value, "layout", None) == torch.strided)


def _is_unindexed_cpu_tensor(value: object) -> bool:
    device = getattr(value, "device", None)
    return bool(getattr(device, "type", None) == "cpu" and getattr(device, "index", 0) is None)


def _require_owning_cpu_tensor(
    value: object,
    *,
    name: str,
    dtype: torch.dtype,
    shape: tuple[int, ...],
) -> torch.Tensor:
    if not isinstance(value, torch.Tensor):
        raise WorkloadError(f"{name} must be a torch.Tensor")
    if not _is_unindexed_cpu_tensor(value):
        raise WorkloadError(f"{name} must be on the unindexed CPU device")
    if not _is_strided_tensor(value):
        raise WorkloadError(f"{name} must have strided layout")
    if value.dtype is not dtype:
        raise WorkloadError(f"{name} must have dtype {dtype}")
    if tuple(value.shape) != shape:
        raise WorkloadError(f"{name} must have shape {shape}")
    if not value.is_contiguous():
        raise WorkloadError(f"{name} must be contiguous")
    if value._base is not None or value.storage_offset() != 0:
        raise WorkloadError(f"{name} must be an owning tensor, not a view")
    expected_bytes = value.numel() * value.element_size()
    if value.untyped_storage().nbytes() != expected_bytes:
        raise WorkloadError(f"{name} storage must contain exactly its tensor bytes")
    if value.requires_grad:
        raise WorkloadError(f"{name} must not require gradients")
    return value


@dataclass(frozen=True, slots=True, eq=False)
class MaterializedSlot:
    """Fresh owning tensors for one ordered eight-sample logical slot."""

    sample_ids: tuple[int, ...]
    inputs: torch.Tensor
    targets: torch.Tensor

    def __post_init__(self) -> None:
        if type(self.sample_ids) is not tuple or len(self.sample_ids) != SLOT_SIZE:
            raise WorkloadError(f"sample_ids must be a tuple of exactly {SLOT_SIZE} IDs")
        validated_ids = tuple(
            _plain_int(
                sample_id,
                name=f"sample_ids[{offset}]",
                minimum=0,
                maximum=MAX_RUN_SEED,
            )
            for offset, sample_id in enumerate(self.sample_ids)
        )
        if len(set(validated_ids)) != SLOT_SIZE:
            raise WorkloadError("slot sample IDs must be unique")

        inputs = _require_owning_cpu_tensor(
            self.inputs,
            name="inputs",
            dtype=torch.float32,
            shape=(SLOT_SIZE, INPUT_FEATURES),
        )
        targets = _require_owning_cpu_tensor(
            self.targets,
            name="targets",
            dtype=torch.int64,
            shape=(SLOT_SIZE,),
        )
        if not bool(torch.isfinite(inputs).all().item()):
            raise WorkloadError("inputs must contain only finite normalized values")
        if bool(((inputs < 0.0) | (inputs > 1.0)).any().item()):
            raise WorkloadError("inputs must be normalized to the closed interval [0, 1]")
        if bool(((targets < 0) | (targets >= LABEL_CLASSES)).any().item()):
            raise WorkloadError("targets must be Fashion-MNIST class indices in [0, 9]")


@dataclass(frozen=True, slots=True, init=False, eq=False)
class FashionMNISTWorkload:
    """Immutable identity and slot provider for the frozen v0.1 workload."""

    split: FashionMNISTSplit
    sample_ids: tuple[int, ...]
    run_seed: int
    model_seed: int
    source_commit: str
    model_spec: ModelSpec
    adamw: AdamWHyperparameters
    _sample_id_set: frozenset[int] = field(repr=False)
    _pixels_sha256: str = field(repr=False)
    _labels_sha256: str = field(repr=False)
    _sample_ids_sha256: str = field(repr=False)
    _dataset_sha256: str = field(repr=False)
    _config_sha256: str = field(repr=False)
    _workload_sha256: str = field(repr=False)

    def __init__(
        self,
        split: FashionMNISTSplit,
        sample_ids: Sequence[int],
        *,
        run_seed: int,
        model_seed: int,
        source_commit: str = FASHION_MNIST_COMMIT,
        model_spec: ModelSpec | None = None,
        adamw: AdamWHyperparameters | None = None,
    ) -> None:
        if not isinstance(split, FashionMNISTSplit):
            raise WorkloadError("split must be a validated FashionMNISTSplit")
        if not isinstance(source_commit, str) or source_commit != FASHION_MNIST_COMMIT:
            raise WorkloadError("source_commit must equal the pinned Fashion-MNIST commit")
        if (split.rows, split.columns) != (IMAGE_ROWS, IMAGE_COLUMNS):
            raise WorkloadError("split images must have the frozen 28x28 dimensions")
        if _EXPECTED_FEATURES != INPUT_FEATURES:
            raise WorkloadError("dataset dimensions do not match the frozen model input")
        if LABEL_CLASSES != OUTPUT_FEATURES:
            raise WorkloadError("dataset classes do not match the frozen model output")
        if any(label >= LABEL_CLASSES for label in split.labels):
            raise WorkloadError("split contains a label outside the Fashion-MNIST classes")

        raw_ids = _sequence(sample_ids, name="sample_ids")
        if not raw_ids or len(raw_ids) % GLOBAL_BATCH_SIZE != 0:
            raise WorkloadError(
                f"sample_ids must contain a positive multiple of {GLOBAL_BATCH_SIZE} IDs"
            )
        ids = tuple(
            _plain_int(
                sample_id,
                name=f"sample_ids[{offset}]",
                minimum=0,
                maximum=split.count - 1,
            )
            for offset, sample_id in enumerate(raw_ids)
        )
        if len(set(ids)) != len(ids):
            raise WorkloadError("sample_ids must be unique")

        validated_seed = _plain_int(
            run_seed,
            name="run_seed",
            minimum=0,
            maximum=MAX_RUN_SEED,
        )
        validated_model_seed = _plain_int(
            model_seed,
            name="model_seed",
            minimum=0,
            maximum=MAX_MODEL_SEED,
        )
        spec = ModelSpec() if model_spec is None else model_spec
        if not isinstance(spec, ModelSpec):
            raise WorkloadError("model_spec must be ModelSpec")
        optimizer = _DEFAULT_ADAMW if adamw is None else adamw
        if not isinstance(optimizer, AdamWHyperparameters):
            raise WorkloadError("adamw must be AdamWHyperparameters")
        if optimizer != _DEFAULT_ADAMW:
            raise WorkloadError("adamw must exactly match the frozen v0.1 configuration")

        object.__setattr__(self, "split", split)
        object.__setattr__(self, "sample_ids", ids)
        object.__setattr__(self, "run_seed", validated_seed)
        object.__setattr__(self, "model_seed", validated_model_seed)
        object.__setattr__(self, "source_commit", source_commit)
        object.__setattr__(self, "model_spec", spec)
        object.__setattr__(self, "adamw", optimizer)
        object.__setattr__(self, "_sample_id_set", frozenset(ids))
        object.__setattr__(self, "_pixels_sha256", hashlib.sha256(split.pixels).hexdigest())
        object.__setattr__(self, "_labels_sha256", hashlib.sha256(split.labels).hexdigest())
        sample_ids_record: dict[str, JSONValue] = {
            "domain": "shardlift.workload.sample-ids",
            "sample_ids": list(ids),
            "schema_version": WORKLOAD_SCHEMA_VERSION,
        }
        object.__setattr__(self, "_sample_ids_sha256", canonical_sha256(sample_ids_record))
        object.__setattr__(self, "_dataset_sha256", canonical_sha256(self.dataset_identity()))
        object.__setattr__(self, "_config_sha256", canonical_sha256(self.config_identity()))
        object.__setattr__(self, "_workload_sha256", canonical_sha256(self.workload_identity()))

    @property
    def dataset_sha256(self) -> str:
        """Return the exact pinned-source and supplied-split identity."""

        return self._dataset_sha256

    @property
    def config_sha256(self) -> str:
        """Return the full run, subset, model, and optimizer configuration identity."""

        return self._config_sha256

    @property
    def workload_sha256(self) -> str:
        """Return a domain-separated binding of dataset and configuration identities."""

        return self._workload_sha256

    @property
    def sample_ids_sha256(self) -> str:
        """Return the ordered explicit-subset identity."""

        return self._sample_ids_sha256

    @property
    def batch_count(self) -> int:
        """Return the exact number of complete global batches in the subset."""

        return len(self.sample_ids) // GLOBAL_BATCH_SIZE

    def dataset_identity(self) -> dict[str, JSONValue]:
        """Return the canonical dataset provenance and exact split-content record."""

        resources: list[JSONValue] = [
            _resource_record(resource) for resource in _selected_resources(self.split.name)
        ]
        return {
            "content": {
                "labels_sha256": self._labels_sha256,
                "pixels_sha256": self._pixels_sha256,
            },
            "domain": "shardlift.fashion-mnist.dataset",
            "normalization": NORMALIZATION_RULE,
            "resources": resources,
            "schema_version": WORKLOAD_SCHEMA_VERSION,
            "source_commit": self.source_commit,
            "split": {
                "columns": self.split.columns,
                "image_count": self.split.count,
                "input_features": INPUT_FEATURES,
                "label_classes": LABEL_CLASSES,
                "label_count": len(self.split.labels),
                "name": self.split.name,
                "rows": self.split.rows,
            },
        }

    def config_identity(self) -> dict[str, JSONValue]:
        """Return every field that can change deterministic training behavior."""

        return {
            "batch_contract": {
                "drop_last": False,
                "global_batch_size": GLOBAL_BATCH_SIZE,
                "logical_slot_count": LOGICAL_SLOT_COUNT,
                "partial_batches": "forbidden",
                "slot_assignment": SLOT_ASSIGNMENT_RULE,
                "slot_size": SLOT_SIZE,
            },
            "data_order": {"permutation_algorithm": PERMUTATION_ALGORITHM},
            "dataset_sha256": self.dataset_sha256,
            "domain": "shardlift.fashion-mnist.config",
            "model": {
                "initialization_seed": self.model_seed,
                "initialization_seed_hex": f"{self.model_seed:016x}",
                "schema": self.model_spec.canonical_digest_input(),
                "sha256": self.model_spec.sha256,
            },
            "normalization": NORMALIZATION_RULE,
            "optimizer": {
                "algorithm": "adamw",
                "flags": {
                    "amsgrad": False,
                    "capturable": False,
                    "differentiable": False,
                    "foreach": False,
                    "fused": False,
                    "maximize": False,
                },
                "hyperparameters": self.adamw.canonical_digest_input(),
            },
            "run_seed": self.run_seed,
            "run_seed_hex": f"{self.run_seed:016x}",
            "schema_version": WORKLOAD_SCHEMA_VERSION,
            "subset": {
                "rule": SUBSET_RULE,
                "sample_count": len(self.sample_ids),
                "sample_ids": list(self.sample_ids),
                "sample_ids_sha256": self.sample_ids_sha256,
            },
        }

    def workload_identity(self) -> dict[str, JSONValue]:
        """Return the compact top-level identity stored by process/checkpoint layers."""

        return {
            "config_sha256": self.config_sha256,
            "dataset_sha256": self.dataset_sha256,
            "domain": "shardlift.fashion-mnist.workload",
            "schema_version": WORKLOAD_SCHEMA_VERSION,
        }

    def materialize_slot(self, sample_ids: Sequence[int]) -> MaterializedSlot:
        """Normalize one exact ordered ledger slot into fresh owning CPU tensors."""

        raw_ids = _sequence(sample_ids, name="slot sample_ids")
        if len(raw_ids) != SLOT_SIZE:
            raise WorkloadError(f"slot sample_ids must contain exactly {SLOT_SIZE} IDs")
        ids = tuple(
            _plain_int(
                sample_id,
                name=f"slot sample_ids[{offset}]",
                minimum=0,
                maximum=self.split.count - 1,
            )
            for offset, sample_id in enumerate(raw_ids)
        )
        if len(set(ids)) != SLOT_SIZE:
            raise WorkloadError("slot sample_ids must be unique")
        if not set(ids) <= self._sample_id_set:
            raise WorkloadError("slot sample_ids must belong to the configured subset")

        selected_pixels = bytearray(SLOT_SIZE * INPUT_FEATURES)
        selected_labels: list[int] = []
        for slot_offset, sample_id in enumerate(ids):
            source_start = sample_id * INPUT_FEATURES
            source_end = source_start + INPUT_FEATURES
            destination_start = slot_offset * INPUT_FEATURES
            selected_pixels[destination_start : destination_start + INPUT_FEATURES] = (
                self.split.pixels[source_start:source_end]
            )
            selected_labels.append(self.split.labels[sample_id])

        inputs = torch.empty(
            (SLOT_SIZE, INPUT_FEATURES),
            dtype=torch.float32,
            device="cpu",
        )
        flat_pixels = torch.tensor(list(selected_pixels), dtype=torch.float32, device="cpu")
        inputs.copy_(flat_pixels.reshape(SLOT_SIZE, INPUT_FEATURES))
        inputs.div_(255.0)
        targets = torch.tensor(selected_labels, dtype=torch.int64, device="cpu")
        return MaterializedSlot(sample_ids=ids, inputs=inputs, targets=targets)


__all__ = [
    "MAX_MODEL_SEED",
    "MAX_RUN_SEED",
    "NORMALIZATION_RULE",
    "SLOT_ASSIGNMENT_RULE",
    "SUBSET_RULE",
    "WORKLOAD_SCHEMA_VERSION",
    "FashionMNISTWorkload",
    "MaterializedSlot",
    "WorkloadError",
]
