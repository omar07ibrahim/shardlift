"""Torch-free shared exception types for core and optional runtime adapters."""


class TensorRuntimeError(ValueError):
    """Raised when an ML state, identity, or tensor-runtime contract is unsafe."""


__all__ = ["TensorRuntimeError"]
