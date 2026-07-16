"""Torch-free record for the frozen deterministic CPU runtime policy."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

from shardlift.canonical import JSONValue

RUNTIME_PROFILE: Final = "cpu-single-thread-deterministic-v1"
DETERMINISTIC_ALGORITHMS: Final = True
DETERMINISTIC_WARN_ONLY: Final = False
INTRA_OP_THREADS: Final = 1
INTER_OP_THREADS: Final = 1
MKLDNN_DETERMINISTIC: Final = True


class RuntimePolicyError(ValueError):
    """Raised when a runtime policy differs from the frozen v0.1 profile."""


@dataclass(frozen=True, slots=True)
class RuntimePolicy:
    """The exact framework-independent runtime policy persisted in checkpoints."""

    profile: str = RUNTIME_PROFILE
    deterministic_algorithms: bool = DETERMINISTIC_ALGORITHMS
    deterministic_warn_only: bool = DETERMINISTIC_WARN_ONLY
    intra_op_threads: int = INTRA_OP_THREADS
    inter_op_threads: int = INTER_OP_THREADS
    mkldnn_deterministic: bool = MKLDNN_DETERMINISTIC
    cpu_rng_state: None = None
    metric_accumulators: tuple[()] = ()

    def __post_init__(self) -> None:
        expected: tuple[object, ...] = (
            RUNTIME_PROFILE,
            DETERMINISTIC_ALGORITHMS,
            DETERMINISTIC_WARN_ONLY,
            INTRA_OP_THREADS,
            INTER_OP_THREADS,
            MKLDNN_DETERMINISTIC,
            None,
            (),
        )
        actual: tuple[object, ...] = (
            self.profile,
            self.deterministic_algorithms,
            self.deterministic_warn_only,
            self.intra_op_threads,
            self.inter_op_threads,
            self.mkldnn_deterministic,
            self.cpu_rng_state,
            self.metric_accumulators,
        )
        if any(
            type(value) is not type(wanted) or value != wanted
            for value, wanted in zip(actual, expected, strict=True)
        ):
            raise RuntimePolicyError(
                "RuntimePolicy must exactly match the frozen deterministic CPU profile"
            )

    def canonical_record(self) -> dict[str, JSONValue]:
        """Return the exact closed record embedded in checkpoint manifests."""
        return {
            "profile": self.profile,
            "deterministic_algorithms": self.deterministic_algorithms,
            "deterministic_warn_only": self.deterministic_warn_only,
            "intra_op_threads": self.intra_op_threads,
            "inter_op_threads": self.inter_op_threads,
            "mkldnn_deterministic": self.mkldnn_deterministic,
            "cpu_rng_state": self.cpu_rng_state,
            "metric_accumulators": [],
        }


FROZEN_RUNTIME_POLICY: Final = RuntimePolicy()


__all__ = [
    "DETERMINISTIC_ALGORITHMS",
    "DETERMINISTIC_WARN_ONLY",
    "FROZEN_RUNTIME_POLICY",
    "INTER_OP_THREADS",
    "INTRA_OP_THREADS",
    "MKLDNN_DETERMINISTIC",
    "RUNTIME_PROFILE",
    "RuntimePolicy",
    "RuntimePolicyError",
]
