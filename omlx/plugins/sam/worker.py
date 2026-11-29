# SPDX-License-Identifier: Apache-2.0
"""
sam worker: SAM 3 (transformers) on PyTorch MPS, loaded at start.

For an image and a few short noun-phrase prompts ("red-haired girl", "robot"; or generic ones like
"object" and "stuff", which find about everything) it encodes the image once, runs every prompt
against it, and returns each instance found with its mask and box, duplicates across prompts dropped:

    POST /v1/images/segmentations
         {"image": "<base64>", "prompts": ["object", "stuff"], "threshold": 0.5, "mask_threshold": 0.5,
          "max_instances": 48, "job_id": "..."?, "model": "..."? (ignored: oMLX routes by it)}
         -> {"instances": [{"prompt": "object", "score": 0.93, "box": [x, y, w, h],
                            "mask": "<base64 RGBA PNG, image size: black where found>"}], "model": "..."}

Nothing found is not an error: "instances" is then empty. A segmentation takes seconds and does not
stop midway. Plus the shared GET /health and POST /v1/cancel (omlx_worker.py).
"""

from __future__ import annotations

import base64
import io
import time

import numpy as np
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

NAME = "sam"


class Sam3Segmenter(TorchModel):
    def _load(self):
        from transformers import Sam3Model, Sam3Processor

        processor = Sam3Processor.from_pretrained(self.model_dir)
        return Sam3Model.from_pretrained(self.model_dir).to(
            self.device
        ).eval(), processor

    def instances(
        self,
        image: Image.Image,
        prompts: list[str],
        threshold: float,
        mask_threshold: float,
        job_id: str | None,
    ):
        """Every instance of every prompt as (prompt, bool HxW mask, score), the image encoded once."""
        found = []
        with self.job(job_id) as (model, processor):
            image_inputs = processor(images=image, return_tensors="pt").to(self.device)
            vision_embeds = model.get_vision_features(
                pixel_values=image_inputs.pixel_values
            )
            sizes = image_inputs.get("original_sizes").tolist()
            for index, prompt in enumerate(prompts):
                self.jobs.progress.set("denoising", index, len(prompts))
                text_inputs = processor(text=prompt, return_tensors="pt").to(
                    self.device
                )
                outputs = model(
                    vision_embeds=vision_embeds,
                    input_ids=text_inputs.input_ids,
                    attention_mask=text_inputs.attention_mask,
                )
                result = processor.post_process_instance_segmentation(
                    outputs,
                    threshold=threshold,
                    mask_threshold=mask_threshold,
                    target_sizes=sizes,
                )[0]
                for mask, score in zip(result["masks"], result["scores"]):
                    found.append(
                        (
                            prompt,
                            mask.detach().to("cpu").numpy().astype(bool),
                            float(score),
                        )
                    )
        return found


def distinct(
    found: list[tuple[str, np.ndarray, float]], limit: int, overlap: float = 0.7
):
    """The instances best first, each dropped that overlaps a better one by more than `overlap` (IoU) or is empty."""
    kept: list[tuple[str, np.ndarray, float]] = []
    for prompt, mask, score in sorted(found, key=lambda f: -f[2]):
        area = mask.sum()
        if not area:
            continue
        if any(
            (mask & other).sum() / (area + other.sum() - (mask & other).sum()) > overlap
            for _, other, _ in kept
        ):
            continue
        kept.append((prompt, mask, score))
        if len(kept) >= limit:
            break
    return kept


class SegmentationRequest(BaseModel):
    image: str = Field(..., description="Base64-encoded PNG/JPEG image")
    prompts: list[str] = Field(..., min_length=1, max_length=32)
    threshold: float = Field(0.5, ge=0, le=1)
    mask_threshold: float = Field(0.5, ge=0, le=1)
    max_instances: int = Field(48, ge=1, le=256)
    job_id: str | None = None
    model: str | None = None


def mask_png(mask: np.ndarray) -> str:
    alpha = Image.fromarray(mask.astype(np.uint8) * 255, mode="L")
    rgba = Image.new("RGBA", alpha.size, (0, 0, 0, 0))
    rgba.putalpha(alpha)
    buffer = io.BytesIO()
    rgba.save(buffer, format="PNG", optimize=True)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def box_of(mask: np.ndarray) -> list[int]:
    ys, xs = np.nonzero(mask)
    return [
        int(xs.min()),
        int(ys.min()),
        int(xs.max() - xs.min() + 1),
        int(ys.max() - ys.min() + 1),
    ]


def create_app(model: Sam3Segmenter) -> FastAPI:
    app = FastAPI(title="sam worker")
    add_contract_routes(app, jobs=model.jobs, health=model.health)

    @app.post("/v1/images/segmentations")
    def segmentations(req: SegmentationRequest):
        try:
            image = Image.open(io.BytesIO(base64.b64decode(req.image))).convert("RGB")
        except Exception as exc:  # noqa: BLE001 - surface any decode error to the client
            raise HTTPException(
                status_code=400, detail=f"Invalid image: {exc}"
            ) from exc
        prompts = [p.strip() for p in req.prompts if p.strip()]
        if not prompts:
            raise HTTPException(
                status_code=400, detail="prompts must name at least one thing"
            )
        started = time.time()
        with job_errors(NAME, "Segmentation", req.job_id):
            found = distinct(
                model.instances(
                    image, prompts, req.threshold, req.mask_threshold, req.job_id
                ),
                req.max_instances,
            )
        say(
            NAME, f"{prompts}: {len(found)} instance(s) in {time.time() - started:.1f}s"
        )
        return {
            "instances": [
                {
                    "prompt": p,
                    "score": score,
                    "box": box_of(mask),
                    "mask": mask_png(mask),
                }
                for p, mask, score in found
            ],
            "model": model.model_dir,
        }

    return app


def main() -> None:
    args = worker_parser(__doc__).parse_args()
    model = Sam3Segmenter(NAME, args.model_dir, pick_device())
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
