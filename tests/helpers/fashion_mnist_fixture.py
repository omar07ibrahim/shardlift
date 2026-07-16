"""Explicit deterministic Fashion-MNIST-shaped data for test subprocesses only.

This module performs no acquisition and has no fallback path.  Parent and child
processes independently construct the same immutable 96-sample split from an
explicit seed so the real-process gate can bind exact workload identities.
"""

from __future__ import annotations

from typing import Final

from shardlift.fashion_mnist import IMAGE_COLUMNS, IMAGE_ROWS, FashionMNISTSplit
from shardlift.ledger import GLOBAL_BATCH_SIZE, DataLedger
from shardlift.workload import MAX_RUN_SEED, FashionMNISTWorkload

FIXTURE_SAMPLE_COUNT: Final = GLOBAL_BATCH_SIZE
MAX_FIXTURE_SEED: Final = MAX_RUN_SEED
_FEATURE_COUNT: Final = IMAGE_ROWS * IMAGE_COLUMNS


def _bounded_seed(value: object, *, name: str) -> int:
    if type(value) is not int or not 0 <= value <= MAX_FIXTURE_SEED:
        raise ValueError(f"{name} must be an integer in [0, {MAX_FIXTURE_SEED}]")
    return value


def deterministic_fashion_mnist_split(*, fixture_seed: int) -> FashionMNISTSplit:
    """Construct the exact seeded 96x28x28 immutable train split used by the gate."""
    seed = _bounded_seed(fixture_seed, name="fixture_seed")
    seed_low = seed & 0xFF
    pixels = bytes(
        (seed_low + sample_id * 37 + pixel_offset * 17 + (sample_id * (pixel_offset % 29))) & 0xFF
        for sample_id in range(FIXTURE_SAMPLE_COUNT)
        for pixel_offset in range(_FEATURE_COUNT)
    )
    labels = bytes(
        (seed_low + sample_id * 3 + sample_id // 7) % 10
        for sample_id in range(FIXTURE_SAMPLE_COUNT)
    )
    return FashionMNISTSplit(
        name="train",
        count=FIXTURE_SAMPLE_COUNT,
        rows=IMAGE_ROWS,
        columns=IMAGE_COLUMNS,
        pixels=pixels,
        labels=labels,
    )


def deterministic_fashion_mnist_workload(
    *,
    fixture_seed: int,
    run_seed: int,
    model_seed: int,
) -> FashionMNISTWorkload:
    """Build the closed one-batch workload shared by parent and child processes."""
    return FashionMNISTWorkload(
        deterministic_fashion_mnist_split(fixture_seed=fixture_seed),
        tuple(range(FIXTURE_SAMPLE_COUNT)),
        run_seed=run_seed,
        model_seed=model_seed,
    )


def deterministic_fixture_ledger(workload: FashionMNISTWorkload) -> DataLedger:
    """Reconstruct the exact data-ledger identity carried by the fixture workload."""
    if not isinstance(workload, FashionMNISTWorkload):
        raise TypeError("workload must be FashionMNISTWorkload")
    return DataLedger(
        workload.sample_ids,
        run_seed=workload.run_seed,
        dataset_sha256=workload.dataset_sha256,
        config_sha256=workload.config_sha256,
    )


__all__ = [
    "FIXTURE_SAMPLE_COUNT",
    "MAX_FIXTURE_SEED",
    "deterministic_fashion_mnist_split",
    "deterministic_fashion_mnist_workload",
    "deterministic_fixture_ledger",
]
