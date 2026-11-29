# SPDX-License-Identifier: Apache-2.0
"""mflux: image models on MLX (https://github.com/mflux-community/mflux).

Recognises a diffusers-layout checkpoint by the pipeline class in its
``model_index.json`` and maps it to the mflux family that runs it. Only the
families in ``FAMILIES`` are wired up so far; each needs its mflux class in
``worker.py`` as well.
"""

from __future__ import annotations

from pathlib import Path

from ..base import GIB, Detected, Plugin, files_bytes, read_json

# Pipeline class -> (model type, mflux family key in worker.py)
FAMILIES = {
    # Qwen-Image 2.1: one checkpoint for generation and multi-reference edits;
    # the edit path is the one wired up (1-10 reference images)
    "QwenImage21Pipeline": ("image_edit", "qwen-image-2.1"),
}
REQUIRED = ("transformer", "vae", "text_encoder")


def estimate_bytes(weights: int) -> int:
    """Measured: 8-bit (17 GB of weights) peaks at 21.3 GiB, Turbo 4-bit (9.3 GB) at 16.1 GiB."""
    return int((0.7 * weights + 10 * GIB) * 1.1)


class MfluxPlugin(Plugin):
    name = "mflux"
    description = "Image models on MLX through mflux (Qwen-Image 2.1 edit)"
    model_types = ("image_edit",)
    python = "3.12"

    def detect(self, folder: Path) -> Detected | None:
        index = read_json(folder / "model_index.json")
        if index is None:
            return None
        family = FAMILIES.get(str(index.get("_class_name", "")))
        if family is None or not all((folder / part).is_dir() for part in REQUIRED):
            return None
        model_type, key = family
        weights = files_bytes(folder, "*.safetensors")
        return Detected(model_type, estimate_bytes(weights), {"family": key})
