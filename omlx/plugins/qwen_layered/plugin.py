# SPDX-License-Identifier: Apache-2.0
"""qwen_layered: Qwen-Image-Layered through diffusers (with SDNQ builds), on PyTorch MPS.

Model-specific: no other model splits an image into RGBA layers this way.
"""

from __future__ import annotations

from pathlib import Path

from ..base import GIB, Detected, Plugin, files_bytes, read_json


def estimate_bytes(weights: int) -> int:
    """Measured: the uint4 SDNQ build (16 GB of weights) peaks at 32.2 GiB."""
    return int(2 * weights + 2 * GIB)


class QwenLayeredPlugin(Plugin):
    name = "qwen_layered"
    description = "Image to transparent RGBA layers with Qwen-Image-Layered (diffusers, PyTorch MPS)"
    model_types = ("image_layers",)
    python = "3.12"
    torch = True

    def detect(self, folder: Path) -> Detected | None:
        index = read_json(folder / "model_index.json")
        if index is None or index.get("_class_name") != "QwenImageLayeredPipeline":
            return None
        return Detected(
            "image_layers", estimate_bytes(files_bytes(folder, "*.safetensors"))
        )
