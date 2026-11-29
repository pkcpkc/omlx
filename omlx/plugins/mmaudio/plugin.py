# SPDX-License-Identifier: Apache-2.0
"""mmaudio: MMAudio video-to-audio (https://github.com/hkchengrex/MMAudio), on PyTorch MPS.

Model-specific. A model folder is MMAudio's own weights layout:
``weights/mmaudio_<variant>.pth`` plus ``ext_weights/`` (VAE, Synchformer).
"""

from __future__ import annotations

from pathlib import Path

from ..base import GIB, Detected, Plugin, files_bytes

PREFERRED = ("large_44k_v2", "large_44k", "medium_44k", "small_44k", "small_16k")


def estimate_bytes(weights: int) -> int:
    """Measured: large_44k_v2 (5.9 GB of weights) peaks at 10.2 GiB."""
    return int(1.6 * weights + 2.5 * GIB)


class MMAudioPlugin(Plugin):
    name = "mmaudio"
    description = "Soundtrack for a video clip with MMAudio (PyTorch MPS)"
    model_types = ("video_to_audio",)
    python = "3.11"
    torch = True
    model_cwd = True  # MMAudio resolves ./weights and ./ext_weights

    def detect(self, folder: Path) -> Detected | None:
        if not (folder / "ext_weights").is_dir():
            return None
        variants = {
            path.stem.removeprefix("mmaudio_"): path
            for path in (folder / "weights").glob("mmaudio_*.pth")
        }
        variant = next((v for v in PREFERRED if v in variants), None)
        if variant is None:
            return None
        weights = variants[variant].stat().st_size + files_bytes(folder / "ext_weights")
        return Detected("video_to_audio", estimate_bytes(weights), {"variant": variant})
