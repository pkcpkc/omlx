# SPDX-License-Identifier: Apache-2.0
"""
sam worker: SAM 3 (transformers) on PyTorch MPS, loaded at start.

With prompts, short noun phrases ("red-haired girl", "robot", "vehicle"), it encodes the image once,
runs every prompt against it (SAM 3's concept segmentation) and returns each instance found with
its mask and box, duplicates across prompts dropped. Vague words ("object", "stuff", "thing") find
nothing: SAM 3's presence head was trained to reject them.

Without prompts it segments everything it can, no names needed: SAM 3's point-prompted tracker
(`Sam3TrackerModel`, the same checkpoint, sharing the loaded vision backbone) is clicked on a grid of
`points_per_side` x `points_per_side` points, every one of its three masks per point is a candidate,
those under `iou_threshold` (its predicted IoU) or `stability_threshold`, or outside `min_area` ..
`max_area` (shares of the image), are dropped, and so is each that overlaps a better one; "prompt"
is then "". Wholes and their parts both come back (a person and their coat).

    POST /v1/images/segmentations
         {"image": "<base64>", "prompts": ["person", "car"] (or [] / omitted: everything),
          "threshold": 0.5, "mask_threshold": 0.5 (prompts only),
          "points_per_side": 24, "iou_threshold": 0.7, "stability_threshold": 0.85,
          "min_area": 0.01, "max_area": 0.85 (everything only),
          "max_instances": 48, "job_id": "..."?, "model": "..."? (ignored: oMLX routes by it)}
         -> {"instances": [{"prompt": "car", "score": 0.93, "box": [x, y, w, h],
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

# Points sent to the tracker in one call (each answers with three masks).
POINT_BATCH = 64
# Two found masks are the same thing when their IoU is above this.
SAME_INSTANCE_IOU = 0.7


class Sam3Segmenter(TorchModel):
    def _load(self):
        from transformers import (
            Sam3Model,
            Sam3Processor,
            Sam3TrackerModel,
            Sam3TrackerProcessor,
        )

        model = Sam3Model.from_pretrained(self.model_dir).to(self.device).eval()
        # The tracker's vision backbone is the same weights as the concept model's (only the necks
        # differ): it uses the loaded one rather than a second copy.
        tracker = Sam3TrackerModel.from_pretrained(self.model_dir)
        tracker.vision_encoder.backbone = model.vision_encoder.backbone
        tracker = tracker.to(self.device).eval()
        return (
            model,
            Sam3Processor.from_pretrained(self.model_dir),
            tracker,
            Sam3TrackerProcessor.from_pretrained(self.model_dir),
        )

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
        with self.job(job_id) as (model, processor, _, _):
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

    def everything(
        self,
        image: Image.Image,
        points_per_side: int,
        iou_threshold: float,
        stability_threshold: float,
        min_area: float,
        max_area: float,
        limit: int,
        job_id: str | None,
    ):
        """Every instance the tracker finds from a grid of points as ("", bool HxW mask, score), best first."""
        import torch

        with self.job(job_id) as (_, _, tracker, processor):
            inputs = processor(images=image, return_tensors="pt").to(self.device)
            sizes = inputs["original_sizes"]
            height, width = (int(v) for v in sizes[0].tolist())
            embeddings = tracker.get_image_embeddings(inputs["pixel_values"])
            points = grid_points(points_per_side, width, height)
            logits, scores = [], []
            for start in range(0, len(points), POINT_BATCH):
                self.jobs.progress.set("denoising", start, len(points))
                batch = points[start : start + POINT_BATCH]
                prompt = processor(
                    input_points=[[[point] for point in batch]],
                    input_labels=[[[1] for _ in batch]],
                    original_sizes=sizes,
                    return_tensors="pt",
                ).to(self.device)
                outputs = tracker(
                    image_embeddings=embeddings,
                    input_points=prompt["input_points"],
                    input_labels=prompt["input_labels"],
                    multimask_output=True,
                )
                masks = outputs.pred_masks[0].float()
                masks = masks.reshape(-1, *masks.shape[-2:])
                ious = outputs.iou_scores[0].float().reshape(-1)
                keep = candidates(
                    masks, ious, iou_threshold, stability_threshold, min_area, max_area
                )
                logits.append(masks[keep].cpu())
                scores.append(ious[keep].cpu())
            if not logits or not sum(len(s) for s in scores):
                return []
            logits, scores = torch.cat(logits), torch.cat(scores)
            chosen = distinct_low_res(logits > 0, scores, limit)
            if not chosen:
                return []
            full = processor.post_process_masks(
                [logits[chosen].unsqueeze(1)], sizes.cpu(), binarize=True
            )[0][:, 0]
            return [
                ("", full[i].numpy().astype(bool), float(scores[index]))
                for i, index in enumerate(chosen)
            ]


def grid_points(per_side: int, width: int, height: int) -> list[list[float]]:
    """The centres of a per_side x per_side grid over the image, in pixels, row by row."""
    return [
        [(i + 0.5) * width / per_side, (j + 0.5) * height / per_side]
        for j in range(per_side)
        for i in range(per_side)
    ]


def candidates(
    logits,
    ious,
    iou_threshold: float,
    stability_threshold: float,
    min_area: float,
    max_area: float,
):
    """Which low-res mask logits (N, h, w) are kept: predicted IoU, stability (the mask at logit +1
    over the mask at -1) and area share (of the whole image: the masks cover it unpadded) within bounds."""
    flat = logits.flatten(1)
    inner = (flat > 1).sum(1).float()
    outer = (flat > -1).sum(1).float().clamp(min=1)
    area = (flat > 0).float().mean(1)
    return (
        (ious >= iou_threshold)
        & (inner / outer >= stability_threshold)
        & (area >= min_area)
        & (area <= max_area)
    )


def distinct_low_res(masks, scores, limit: int, overlap: float = SAME_INSTANCE_IOU) -> list[int]:
    """Indexes of the masks (N, h, w bool) best score first, each dropped whose IoU with a kept one is above `overlap`."""
    import torch

    flat = masks.flatten(1)
    areas = flat.sum(1)
    kept: list[int] = []
    for index in torch.argsort(scores, descending=True).tolist():
        if not areas[index]:
            continue
        if kept:
            inter = (flat[kept] & flat[index]).sum(1)
            union = areas[kept] + areas[index] - inter
            if bool((inter / union > overlap).any()):
                continue
        kept.append(index)
        if len(kept) >= limit:
            break
    return kept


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
    prompts: list[str] = Field(default_factory=list, max_length=32)
    threshold: float = Field(0.5, ge=0, le=1)
    mask_threshold: float = Field(0.5, ge=0, le=1)
    points_per_side: int = Field(24, ge=2, le=64)
    iou_threshold: float = Field(0.7, ge=0, le=1)
    stability_threshold: float = Field(0.85, ge=0, le=1)
    min_area: float = Field(0.01, ge=0, le=1)
    max_area: float = Field(0.85, ge=0, le=1)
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
        if req.min_area > req.max_area:
            raise HTTPException(
                status_code=400, detail="min_area must not exceed max_area"
            )
        started = time.time()
        with job_errors(NAME, "Segmentation", req.job_id):
            if prompts:
                found = distinct(
                    model.instances(
                        image, prompts, req.threshold, req.mask_threshold, req.job_id
                    ),
                    req.max_instances,
                )
            else:
                found = model.everything(
                    image,
                    req.points_per_side,
                    req.iou_threshold,
                    req.stability_threshold,
                    req.min_area,
                    req.max_area,
                    req.max_instances,
                    req.job_id,
                )
        what = prompts or f"everything ({req.points_per_side}x{req.points_per_side} points)"
        say(NAME, f"{what}: {len(found)} instance(s) in {time.time() - started:.1f}s")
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
