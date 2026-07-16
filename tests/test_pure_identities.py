from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Callable
from dataclasses import FrozenInstanceError
from pathlib import Path
from typing import cast

import pytest

from shardlift.canonical import canonical_sha256
from shardlift.errors import TensorRuntimeError
from shardlift.model_spec import (
    HIDDEN_FEATURES,
    INPUT_FEATURES,
    MODEL_SCHEMA_VERSION,
    OUTPUT_FEATURES,
    PARAMETER_SCHEMA,
    ModelSpec,
    ModelSpecError,
)
from shardlift.runtime_policy import (
    DETERMINISTIC_ALGORITHMS,
    DETERMINISTIC_WARN_ONLY,
    FROZEN_RUNTIME_POLICY,
    INTER_OP_THREADS,
    INTRA_OP_THREADS,
    MKLDNN_DETERMINISTIC,
    RUNTIME_PROFILE,
    RuntimePolicy,
    RuntimePolicyError,
)

MODEL_SPEC_SHA256 = "7570d90329094cd8030186e76e11755a7dda9a3abecfc51f525b958565467815"
RUNTIME_POLICY_SHA256 = "fe9373cfb3296e88644864cfa28c19a2c064275f1b7fd5bc863e8ca86fdc1d08"


def test_model_spec_preserves_the_frozen_identity_and_digest() -> None:
    spec = ModelSpec()

    assert (
        MODEL_SCHEMA_VERSION,
        INPUT_FEATURES,
        HIDDEN_FEATURES,
        OUTPUT_FEATURES,
    ) == (1, 784, 128, 10)
    assert spec.parameter_schema is PARAMETER_SCHEMA
    assert PARAMETER_SCHEMA == (
        ("fc1.weight", (128, 784)),
        ("fc1.bias", (128,)),
        ("fc2.weight", (10, 128)),
        ("fc2.bias", (10,)),
    )
    assert spec.canonical_digest_input() == {
        "domain": "shardlift.model-spec",
        "schema_version": 1,
        "architecture": {
            "activation": "relu",
            "hidden_features": 128,
            "input_features": 784,
            "output_features": 10,
        },
        "dtype": "f32le",
        "parameters": [
            {"name": "fc1.weight", "shape": [128, 784]},
            {"name": "fc1.bias", "shape": [128]},
            {"name": "fc2.weight", "shape": [10, 128]},
            {"name": "fc2.bias", "shape": [10]},
        ],
    }
    assert spec.sha256 == MODEL_SPEC_SHA256


def test_model_spec_rejects_every_identity_change_with_the_shared_error_base() -> None:
    factories: tuple[Callable[[], ModelSpec], ...] = (
        lambda: ModelSpec(schema_version=True),
        lambda: ModelSpec(input_features=cast(int, 784.0)),
        lambda: ModelSpec(schema_version=2),
        lambda: ModelSpec(input_features=783),
        lambda: ModelSpec(hidden_features=127),
        lambda: ModelSpec(output_features=9),
        lambda: ModelSpec(activation="gelu"),
        lambda: ModelSpec(dtype="f64le"),
    )

    assert issubclass(ModelSpecError, TensorRuntimeError)
    for factory in factories:
        with pytest.raises(ModelSpecError, match=r"frozen v0\.1"):
            factory()


def test_runtime_policy_record_is_exact_closed_and_immutable() -> None:
    policy = FROZEN_RUNTIME_POLICY

    assert policy == RuntimePolicy()
    assert (
        RUNTIME_PROFILE,
        DETERMINISTIC_ALGORITHMS,
        DETERMINISTIC_WARN_ONLY,
        INTRA_OP_THREADS,
        INTER_OP_THREADS,
        MKLDNN_DETERMINISTIC,
    ) == ("cpu-single-thread-deterministic-v1", True, False, 1, 1, True)
    assert policy.canonical_record() == {
        "profile": "cpu-single-thread-deterministic-v1",
        "deterministic_algorithms": True,
        "deterministic_warn_only": False,
        "intra_op_threads": 1,
        "inter_op_threads": 1,
        "mkldnn_deterministic": True,
        "cpu_rng_state": None,
        "metric_accumulators": [],
    }
    assert canonical_sha256(policy.canonical_record()) == RUNTIME_POLICY_SHA256
    first = policy.canonical_record()
    cast(list[object], first["metric_accumulators"]).append("detached")
    assert policy.canonical_record()["metric_accumulators"] == []
    with pytest.raises(FrozenInstanceError):
        policy.intra_op_threads = 2  # type: ignore[misc]


def test_runtime_policy_rejects_value_and_runtime_type_drift() -> None:
    with pytest.raises(RuntimePolicyError, match="frozen deterministic CPU"):
        RuntimePolicy(intra_op_threads=2)
    with pytest.raises(RuntimePolicyError, match="frozen deterministic CPU"):
        RuntimePolicy(deterministic_algorithms=cast(bool, 1))


def test_pure_identity_modules_import_when_torch_is_blocked() -> None:
    repository = Path(__file__).resolve().parents[1]
    environment = os.environ.copy()
    source_path = os.fspath(repository / "src")
    inherited_path = environment.get("PYTHONPATH")
    environment["PYTHONPATH"] = (
        source_path if inherited_path is None else os.pathsep.join((source_path, inherited_path))
    )
    script = """
import builtins
import sys

real_import = builtins.__import__

def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
    if name == "torch" or name.startswith("torch."):
        raise AssertionError("pure identity module attempted to import torch")
    return real_import(name, globals, locals, fromlist, level)

builtins.__import__ = guarded_import
from shardlift.model_spec import ModelSpec
from shardlift.ledger import step_cursor_sha256
from shardlift.runtime_policy import FROZEN_RUNTIME_POLICY

assert ModelSpec().sha256 == "7570d90329094cd8030186e76e11755a7dda9a3abecfc51f525b958565467815"
assert step_cursor_sha256(epoch=0, batch=0) == "6398c7fc5806453dd6bc539e68bc26608da1db50f56017b7aee06033c5e1ba88"
assert FROZEN_RUNTIME_POLICY.intra_op_threads == 1
assert "torch" not in sys.modules
"""
    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=repository,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
        timeout=10.0,
    )

    assert completed.returncode == 0, completed.stdout + completed.stderr
