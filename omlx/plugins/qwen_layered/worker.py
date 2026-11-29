# SPDX-License-Identifier: Apache-2.0
"""
qwen_layered worker: Qwen-Image-Layered (diffusers QwenImageLayeredPipeline; SDNQ builds need `sdnq`)
on PyTorch MPS, loaded at start. For an image and a layer count it returns that many transparent RGBA
layers, back to front:

    POST /v1/images/layers  {"image": "<base64>", "layers": 4, "resolution": 640, "steps": 30, "seed": 7?,
                             "prompt": "..."?, "job_id": "..."?, "model": "..."? (ignored: oMLX routes by it)}
                            -> {"layers": ["<base64 RGBA PNG>", ...], "model": "..."}

Without a prompt the pipeline captions the image itself first, which takes much longer. A canceled job
stops at its next step. Plus the shared GET /health and POST /v1/cancel (omlx_worker.py).
"""

from __future__ import annotations

import base64
import io
import time

from fastapi import FastAPI, HTTPException
from omlx_worker import (
    TorchModel,
    add_contract_routes,
    job_errors,
    pick_device,
    say,
    serve,
    worker_parser,
)
from PIL import Image
from pydantic import BaseModel, Field

NAME = "qwen_layered"


class LayeredDecomposer(TorchModel):
    def __init__(self, model_dir: str, device: str, cpu_offload: bool) -> None:
        super().__init__(NAME, model_dir, device)
        self.cpu_offload = cpu_offload

    def _load(self):
        import diffusers
        import torch

        try:
            import sdnq  # noqa: F401 - registers the SDNQ quantization with diffusers and transformers
        except ImportError:
            say(NAME, "sdnq not installed: only unquantized checkpoints will load")
        pipe = diffusers.QwenImageLayeredPipeline.from_pretrained(
            self.model_dir, torch_dtype=torch.bfloat16
        )
        if self.cpu_offload:
            pipe.enable_model_cpu_offload(device=self.device)
        else:
            pipe = pipe.to(self.device)
        pipe.set_progress_bar_config(disable=True)
        return pipe

    def decompose(
        self, image, layers, resolution, steps, seed, prompt, job_id=None
    ) -> list[Image.Image]:
        import torch

        progress = self.jobs.progress
        with self.job(job_id) as pipe:
            self.jobs.check()
            # Text and image encoding run before step 1; the step callback takes over from there
            progress.set("preparing", 0, steps)
            loop_started = time.monotonic()

            def on_step_end(_pipe, step: int, _timestep, callback_kwargs: dict) -> dict:
                self.jobs.check()
                done = step + 1
                progress.set("decoding" if done >= steps else "denoising", done, steps)
                per_step = (time.monotonic() - loop_started) / done
                say(
                    NAME,
                    f"step {done}/{steps} ({per_step:.1f}s/step, ~{per_step * (steps - done):.0f}s left)",
                )
                return callback_kwargs

            inputs = {
                "image": image,
                # CPU generator: reproducible on MPS too
                "generator": torch.Generator(device="cpu").manual_seed(
                    seed if seed is not None else 777
                ),
                "true_cfg_scale": 4.0,
                "negative_prompt": " ",
                "num_inference_steps": steps,
                "num_images_per_prompt": 1,
                "layers": layers,
                "resolution": resolution,
                "cfg_normalize": True,
                "use_en_prompt": True,
                "callback_on_step_end": on_step_end,
            }
            if prompt:
                inputs["prompt"] = prompt
            return list(pipe(**inputs).images[0])


class LayersRequest(BaseModel):
    image: str = Field(..., description="Base64-encoded PNG/JPEG image")
    layers: int = Field(4, ge=1, le=10)
    resolution: int = Field(640, description="Resolution bucket: 640 or 1024")
    steps: int = Field(30, ge=1, le=100)
    seed: int | None = None
    prompt: str | None = Field(
        None,
        description="Caption of the whole image (captioned by the model when omitted)",
    )
    job_id: str | None = None
    model: str | None = None


def to_base64(layer: Image.Image) -> str:
    buffer = io.BytesIO()
    layer.convert("RGBA").save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def create_app(model: LayeredDecomposer) -> FastAPI:
    app = FastAPI(title="qwen_layered worker")
    add_contract_routes(app, jobs=model.jobs, health=model.health)

    @app.post("/v1/images/layers")
    def layers(req: LayersRequest):
        if req.resolution not in (640, 1024):
            raise HTTPException(
                status_code=400, detail="resolution must be 640 or 1024"
            )
        try:
            image = Image.open(io.BytesIO(base64.b64decode(req.image))).convert("RGBA")
        except Exception as exc:  # noqa: BLE001 - surface any decode error to the client
            raise HTTPException(
                status_code=400, detail=f"Invalid image: {exc}"
            ) from exc
        started = time.time()
        with job_errors(NAME, "Layer decomposition", req.job_id):
            found = model.decompose(
                image,
                req.layers,
                req.resolution,
                req.steps,
                req.seed,
                req.prompt,
                req.job_id,
            )
        say(NAME, f"{len(found)} layer(s) in {time.time() - started:.1f}s")
        return {
            "layers": [to_base64(layer) for layer in found],
            "model": model.model_dir,
        }

    return app


def main() -> None:
    parser = worker_parser(__doc__)
    parser.add_argument(
        "--cpu-offload", action="store_true", help="Lower peak unified memory, slower"
    )
    args = parser.parse_args()
    model = LayeredDecomposer(args.model_dir, pick_device(), args.cpu_offload)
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
