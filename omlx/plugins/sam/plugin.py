# SPDX-License-Identifier: Apache-2.0
"""sam: Meta's Segment Anything 3 family through transformers, on PyTorch MPS."""

from __future__ import annotations

from pathlib import Path

from ..base import GIB, Detected, Plugin, read_json

MODEL_TYPES = {"sam3", "sam3_video"}


def estimate_bytes(weights: int) -> int:
    """Measured: SAM 3 (3.4 GB of weights) peaks at 4.7 GiB."""
    return int(1.25 * weights + 1.5 * GIB)


class SamPlugin(Plugin):
    name = "sam"
    description = (
        "Instance segmentation with SAM 3, by name or everything (transformers, PyTorch MPS)"
    )
    model_types = ("image_segment",)
    python = "3.12"
    torch = True

    def detect(self, folder: Path) -> Detected | None:
        config = read_json(folder / "config.json")
        if config is None or config.get("model_type") not in MODEL_TYPES:
            return None
        weights = folder / "model.safetensors"
        if not weights.is_file():
            return None
        return Detected("image_segment", estimate_bytes(weights.stat().st_size))
