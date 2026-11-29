# SPDX-License-Identifier: Apache-2.0
"""
mmaudio worker: MMAudio (time-aligned video-to-audio: CLIP and Synchformer conditioning, flow matching,
BigVGAN vocoder at 44.1 kHz) on PyTorch MPS, loaded at start. oMLX runs it in the model folder, where
MMAudio finds ./weights and ./ext_weights. For a clip and a sound prompt it returns a soundtrack timed
to the clip, and the clip with it muxed in:

    POST /v1/audio/foley  {"video": "<base64 MP4>", "prompt": "...", "negative_prompt": "..."?, "duration": 5.06,
                           "steps": 25, "cfg_strength": 4.5, "seed": 7?, "job_id": "..."?,
                           "model": "..."? (ignored: oMLX routes by it)}
                          -> {"audio": "<base64 FLAC>", "video": "<base64 MP4 with the audio>", "duration": s, "model": "..."}

A canceled job stops at its next step. Plus the shared GET /health and POST /v1/cancel (omlx_worker.py).
"""

from __future__ import annotations

import base64
import tempfile
import time
from pathlib import Path

from fastapi import FastAPI
from omlx_worker import (
    TorchModel,
    add_contract_routes,
    job_errors,
    pick_device,
    say,
    serve,
    worker_parser,
)
from pydantic import BaseModel, Field

NAME = "mmaudio"


class MMAudioModel(TorchModel):
    def __init__(
        self, model_dir: str, variant: str, device: str, full_precision: bool
    ) -> None:
        import torch

        super().__init__(NAME, model_dir, device)
        self.variant = variant
        self.dtype = torch.float32 if full_precision else torch.bfloat16

    def _load(self):
        import torch
        from mmaudio.eval_utils import all_model_cfg
        from mmaudio.model.networks import get_my_mmaudio
        from mmaudio.model.utils.features_utils import FeaturesUtils

        cfg = all_model_cfg[self.variant]
        cfg.download_if_needed()
        net = get_my_mmaudio(cfg.model_name).to(self.device, self.dtype).eval()
        net.load_weights(
            torch.load(cfg.model_path, map_location=self.device, weights_only=True)
        )
        features = (
            FeaturesUtils(
                tod_vae_ckpt=cfg.vae_path,
                synchformer_ckpt=cfg.synchformer_ckpt,
                enable_conditions=True,
                mode=cfg.mode,
                bigvgan_vocoder_ckpt=cfg.bigvgan_16k_path,
                need_vae_encoder=False,
            )
            .to(self.device, self.dtype)
            .eval()
        )
        return cfg, net, features

    def health(self) -> dict:
        return {**super().health(), "variant": self.variant}

    def _flow(self, steps: int):
        """MMAudio's Euler flow matching, counting its steps for progress and cancel."""
        from mmaudio.model.flow_matching import FlowMatching

        jobs = self.jobs

        class CountedFlow(FlowMatching):
            def to_data(self, fn, x0):  # noqa: D401 - FlowMatching API
                done = 0

                def counted(t, x):
                    nonlocal done
                    jobs.check()
                    out = fn(t, x)
                    done += 1
                    jobs.progress.set(
                        "decoding" if done >= steps else "denoising", done, steps
                    )
                    return out

                return super().to_data(counted, x0)

        return CountedFlow(min_sigma=0, inference_mode="euler", num_steps=steps)

    def generate(self, req: FoleyRequest) -> tuple[bytes, bytes, float]:
        import torch
        import torchaudio
        from mmaudio.eval_utils import generate, load_video, make_video

        with (
            self.job(req.job_id) as (cfg, net, features),
            tempfile.TemporaryDirectory(prefix="mmaudio-") as tmp,
        ):
            self.jobs.progress.set("preparing", 0, req.steps)
            clip_path = Path(tmp) / "clip.mp4"
            clip_path.write_bytes(base64.b64decode(req.video))
            video = load_video(clip_path, req.duration)
            duration = video.duration_sec
            seq = cfg.seq_cfg
            seq.duration = duration
            net.update_seq_lengths(
                seq.latent_seq_len, seq.clip_seq_len, seq.sync_seq_len
            )
            rng = torch.Generator(device=self.device)
            rng.manual_seed(req.seed if req.seed is not None else 42)
            audios = generate(
                video.clip_frames.unsqueeze(0),
                video.sync_frames.unsqueeze(0),
                [req.prompt],
                negative_text=[req.negative_prompt or ""],
                feature_utils=features,
                net=net,
                fm=self._flow(req.steps),
                rng=rng,
                cfg_strength=req.cfg_strength,
            )
            audio = audios.float().cpu()[0]
            flac_path = Path(tmp) / "sound.flac"
            muxed_path = Path(tmp) / "clip_sound.mp4"
            torchaudio.save(str(flac_path), audio, seq.sampling_rate)
            make_video(video, muxed_path, audio, sampling_rate=seq.sampling_rate)
            return flac_path.read_bytes(), muxed_path.read_bytes(), float(duration)


class FoleyRequest(BaseModel):
    video: str = Field(..., description="Base64-encoded MP4 clip")
    prompt: str = ""
    negative_prompt: str | None = None
    duration: float = Field(8.0, gt=0, le=30)
    steps: int = Field(25, ge=1, le=100)
    cfg_strength: float = Field(4.5, ge=0, le=20)
    seed: int | None = None
    job_id: str | None = None
    model: str | None = None


def create_app(model: MMAudioModel) -> FastAPI:
    app = FastAPI(title="mmaudio worker")
    add_contract_routes(app, jobs=model.jobs, health=model.health)

    @app.post("/v1/audio/foley")
    def foley(req: FoleyRequest):
        started = time.time()
        with job_errors(NAME, "Audio generation", req.job_id):
            flac, muxed, duration = model.generate(req)
        say(NAME, f"{duration:.1f}s soundtrack in {time.time() - started:.1f}s")
        return {
            "audio": base64.b64encode(flac).decode("ascii"),
            "video": base64.b64encode(muxed).decode("ascii"),
            "duration": duration,
            "model": model.model_dir,
        }

    return app


def main() -> None:
    parser = worker_parser(__doc__)
    parser.add_argument(
        "--variant", required=True, help="MMAudio variant, e.g. large_44k_v2"
    )
    parser.add_argument(
        "--full-precision",
        action="store_true",
        help="float32 instead of bfloat16 (slower, more memory)",
    )
    args = parser.parse_args()
    model = MMAudioModel(
        args.model_dir, args.variant, pick_device(), args.full_precision
    )
    model.load()
    serve(
        create_app(model),
        host=args.host,
        port=args.port,
        is_busy=lambda: model.busy,
        name=NAME,
    )


if __name__ == "__main__":
    main()
