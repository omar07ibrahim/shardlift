"""Torch-free constants shared by workload and evidence codecs."""

from __future__ import annotations

from typing import Final

NORMALIZATION_RULE: Final = "uint8-to-owning-cpu-float32-div-255-no-mean-no-std-v1"

__all__ = ["NORMALIZATION_RULE"]
