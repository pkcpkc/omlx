# SPDX-License-Identifier: Apache-2.0
"""ltx: Lightricks' LTX-2.x video models on MLX through ltx-2-mlx (https://github.com/dgrauet/ltx-2-mlx).

Recognises an LTX-2.x MLX pack (``split_model.json`` with an ``ltx-2`` recipe)
that holds the distilled transformer, the one pipeline wired up so far.
"""

from __future__ import annotations

from pathlib import Path

from ..base import GIB, Detected, Plugin, read_json

TRANSFORMER = "transformer-distilled.safetensors"
TEXT_ENCODER = "text_encoder.safetensors"


def _size(path: Path) -> int:
    try:
        return path.stat().st_size
    except OSError:
        return 0


def estimate_bytes(transformer: int, text_encoder: int) -> int:
    """Measured: LTX-2.5 q8 (19 GB transformer, 15 GB text encoder, loaded in turn) peaks at 26.7 GiB."""
    return int(transformer + 0.5 * text_encoder + 3.5 * GIB)


class LtxPlugin(Plugin):
    name = "ltx"
    description = "Image-to-video with LTX-2.x distilled (ltx-2-mlx, MLX)"
    model_types = ("image_to_video",)
    python = "3.12"

    def detect(self, folder: Path) -> Detected | None:
        split = read_json(folder / "split_model.json")
        if split is None or not str(split.get("recipe", "")).startswith("ltx-2"):
            return None
        if not (folder / TRANSFORMER).is_file():
            return None
        return Detected(
            "image_to_video",
            estimate_bytes(_size(folder / TRANSFORMER), _size(folder / TEXT_ENCODER)),
        )
