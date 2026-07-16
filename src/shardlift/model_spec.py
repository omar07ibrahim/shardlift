"""Torch-free identity for the frozen v0.1 Fashion-MNIST model."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Final

from shardlift.canonical import JSONValue, encode_canonical_json
from shardlift.errors import TensorRuntimeError

MODEL_SCHEMA_VERSION: Final = 1
INPUT_FEATURES: Final = 784
HIDDEN_FEATURES: Final = 128
OUTPUT_FEATURES: Final = 10

PARAMETER_SCHEMA: Final[tuple[tuple[str, tuple[int, ...]], ...]] = (
    ("fc1.weight", (HIDDEN_FEATURES, INPUT_FEATURES)),
    ("fc1.bias", (HIDDEN_FEATURES,)),
    ("fc2.weight", (OUTPUT_FEATURES, HIDDEN_FEATURES)),
    ("fc2.bias", (OUTPUT_FEATURES,)),
)


class ModelSpecError(TensorRuntimeError):
    """Raised when a model identity differs from the frozen v0.1 contract."""


@dataclass(frozen=True, slots=True)
class ModelSpec:
    """The complete framework-independent identity of the v0.1 MLP."""

    schema_version: int = MODEL_SCHEMA_VERSION
    input_features: int = INPUT_FEATURES
    hidden_features: int = HIDDEN_FEATURES
    output_features: int = OUTPUT_FEATURES
    activation: str = "relu"
    dtype: str = "f32le"

    def __post_init__(self) -> None:
        expected = (
            MODEL_SCHEMA_VERSION,
            INPUT_FEATURES,
            HIDDEN_FEATURES,
            OUTPUT_FEATURES,
            "relu",
            "f32le",
        )
        actual = (
            self.schema_version,
            self.input_features,
            self.hidden_features,
            self.output_features,
            self.activation,
            self.dtype,
        )
        if any(
            type(value) is not type(wanted) or value != wanted
            for value, wanted in zip(actual, expected, strict=True)
        ):
            raise ModelSpecError("ModelSpec must exactly match the frozen v0.1 architecture")

    @property
    def parameter_schema(self) -> tuple[tuple[str, tuple[int, ...]], ...]:
        """Return the explicit parameter order and shapes used for stable chunks."""
        return PARAMETER_SCHEMA

    def canonical_digest_input(self) -> dict[str, JSONValue]:
        """Return the exact canonical model-schema identity record."""
        parameters: list[JSONValue] = [
            {"name": name, "shape": list(shape)} for name, shape in self.parameter_schema
        ]
        return {
            "domain": "shardlift.model-spec",
            "schema_version": self.schema_version,
            "architecture": {
                "activation": self.activation,
                "hidden_features": self.hidden_features,
                "input_features": self.input_features,
                "output_features": self.output_features,
            },
            "dtype": self.dtype,
            "parameters": parameters,
        }

    @property
    def sha256(self) -> str:
        """Return the SHA-256 of the exact canonical identity bytes."""
        return hashlib.sha256(encode_canonical_json(self.canonical_digest_input())).hexdigest()


__all__ = [
    "HIDDEN_FEATURES",
    "INPUT_FEATURES",
    "MODEL_SCHEMA_VERSION",
    "OUTPUT_FEATURES",
    "PARAMETER_SCHEMA",
    "ModelSpec",
    "ModelSpecError",
]
