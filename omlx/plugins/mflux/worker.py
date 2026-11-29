# SPDX-License-Identifier: Apache-2.0
"""
mflux worker: one image model on MLX, loaded at start.

    POST /v1/images/edits   multipart {prompt, negative_prompt?, size?, steps?, seed?, guidance?,
                                       reference_resolution?, job_id?, model? (ignored: oMLX routes by it)}
                            plus 1-10 image / image[] references; each is scaled to about reference_resolution²
                            pixels (default 1024, at least 256). An optional `mask` image (white: redraw,
                            black: keep) limits the edit to that area of the first image.
                            -> {"created": ts, "data": [{"b64_json": "<PNG>"}], "seed": n}

Plus the shared GET /health and POST /v1/cancel (omlx_worker.py). A canceled job stops at its next step.
The VAE decodes in tiles with a 1 GB MLX cache limit to keep the peak down; --low-ram builds the model
per job with mflux's memory saver instead (~10 GB peak, slower).
"""

from __future__ import annotations

import base64
import gc
import io
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from omlx_worker import (
    JobCanceled,
    Jobs,
    add_contract_routes,
    job_errors,
    say,
    serve,
    worker_parser,
)
from omlx_worker import Progress as _Progress
from PIL import Image

NAME = "mflux"

# Family key (plugin.py) -> mflux registry key, sibling keys, and the edit class
FAMILIES = {
    "qwen-image-2.1": ("qwen-image-2.1", ("qwen-image-2.1-turbo",)),
}
# mflux's QwenImage21Edit refuses more (MAX_REFERENCES in mflux.models.qwen21.variants.edit)
MAX_REFERENCES = 10


def parse_size(size: str | None) -> tuple[int | None, int | None]:
    if not size:
        return None, None
    try:
        width, height = (int(v) for v in size.lower().split("x"))
    except ValueError as exc:
        raise HTTPException(
            status_code=400, detail=f"Invalid size {size!r}; expected WIDTHxHEIGHT"
        ) from exc
    if width % 32 or height % 32:
        raise HTTPException(
            status_code=400,
            detail=f"Size {size} must be a multiple of 32 on both sides",
        )
    return width, height


class Progress(_Progress):
    """Fed by mflux's loop callbacks; also where a canceled job stops (between steps)."""

    def __init__(self) -> None:
        super().__init__()
        self.should_stop = lambda: False

    def call_before_loop(self, config, **_) -> None:
        if self.should_stop():
            raise JobCanceled()
        self.set("denoising", 0, config.num_inference_steps - config.init_time_step)

    def call_in_loop(self, t: int, config, **_) -> None:
        if self.should_stop():
            raise JobCanceled()
        total = config.num_inference_steps - config.init_time_step
        self.set("denoising", t + 1 - config.init_time_step, total)

    def call_after_loop(self, config, **_) -> None:
        total = config.num_inference_steps - config.init_time_step
        self.set("decoding", total, total)


class EditModel:
    """Owns the mflux model. All MLX work runs on one thread, which also serialises jobs."""

    def __init__(self, model_dir: str, family: str, low_ram: bool) -> None:
        if family not in FAMILIES:
            raise SystemExit(f"[{NAME}] unknown family {family!r}")
        self.model_dir = model_dir
        self.family = family
        self.low_ram = low_ram
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mlx")
        self._model = None
        self.progress = Progress()
        self.jobs = Jobs(NAME, self.progress)
        self.progress.should_stop = self.jobs.canceled

    @property
    def busy(self) -> bool:
        return self.jobs.busy

    def _build(self):
        from mflux.models.common.resolution.config_resolution import ConfigResolution
        from mflux.models.qwen21.variants.edit.qwen_image_21_edit import QwenImage21Edit

        registry_key, siblings = FAMILIES[self.family]
        started = time.time()
        # mflux picks the family member (e.g. Turbo) from the checkpoint's folder name
        config = ConfigResolution.resolve_restricted(
            None, registry_key, model_path=self.model_dir, extra_keys=siblings
        )
        model = QwenImage21Edit(model_path=self.model_dir, model_config=config)
        model.callbacks.register(self.progress)
        say(
            NAME,
            f"loaded {self.model_dir} ({config.model_name}) in {time.time() - started:.1f}s",
        )
        return model

    def _acquire(self):
        if self.low_ram:
            from mflux.callbacks.instances.memory_saver import MemorySaver

            model = self._build()
            model.callbacks.register(MemorySaver(model=model, keep_transformer=False))
            return model
        if self._model is None:
            import mlx.core as mx
            from mflux.models.common.vae.tiling_config import TilingConfig

            model = self._build()
            if getattr(
                model, "tiling_config", None
            ) is None and TilingConfig.may_tile_implicitly(model):
                model.tiling_config = (
                    TilingConfig()
                )  # tiled VAE decode: same image, much lower peak
            mx.set_cache_limit(1000**3)
            self._model = model
        return self._model

    def load(self) -> None:
        if not self.low_ram:
            self._executor.submit(self._acquire).result()

    def _generate(
        self,
        prompt,
        negative_prompt,
        size,
        steps,
        seed,
        guidance,
        images,
        job_id,
        reference_resolution,
        mask,
    ):
        import mlx.core as mx

        width, height = parse_size(size)
        with self.jobs.run(job_id):
            model = self._acquire()
            try:
                return model.generate_image(
                    seed=seed,
                    prompt=prompt,
                    negative_prompt=negative_prompt,
                    num_inference_steps=steps,
                    guidance=guidance,
                    width=width,
                    height=height,
                    image_paths=images,
                    output_resolution=reference_resolution,
                    mask_image=mask,
                ).image
            finally:
                model = None
                gc.collect()
                mx.clear_cache()

    async def generate(
        self,
        *,
        prompt,
        negative_prompt,
        size,
        steps,
        seed,
        guidance,
        images,
        job_id,
        reference_resolution,
        mask,
    ):
        seed = seed if seed is not None else random.randint(0, 2**31 - 1)
        future = self._executor.submit(
            self._generate,
            prompt,
            negative_prompt,
            size,
            steps,
            seed,
            guidance,
            images,
            job_id,
            reference_resolution,
            mask,
        )
        return await run_in_threadpool(future.result), seed


def encode_png(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def optional_int(value) -> int | None:
    return int(value) if value not in (None, "") else None


def create_app(model: EditModel) -> FastAPI:
    app = FastAPI(title="mflux worker")
    add_contract_routes(
        app,
        jobs=model.jobs,
        health=lambda: {
            "device": "mlx",
            "model": model.model_dir,
            "low_ram": model.low_ram,
        },
    )

    @app.post("/v1/images/edits")
    async def edits(request: Request):
        form = await request.form()
        uploads = [*form.getlist("image"), *form.getlist("image[]")]
        if not uploads:
            raise HTTPException(
                status_code=400, detail="At least one image is required"
            )
        if len(uploads) > MAX_REFERENCES:
            raise HTTPException(
                status_code=400,
                detail=f"At most {MAX_REFERENCES} reference images, got {len(uploads)}",
            )
        prompt = str(form.get("prompt") or "").strip()
        if not prompt:
            raise HTTPException(status_code=400, detail="prompt is required")
        try:
            images = [
                Image.open(io.BytesIO(await upload.read())).convert("RGB")
                for upload in uploads
            ]
            mask_upload = form.get("mask")
            mask = (
                Image.open(io.BytesIO(await mask_upload.read())).convert("L")
                if hasattr(mask_upload, "read")
                else None
            )
            steps = optional_int(form.get("steps"))
            seed = optional_int(form.get("seed"))
            guidance = float(form.get("guidance") or 1.0)
            reference_resolution = (
                optional_int(form.get("reference_resolution")) or 1024
            )
        except Exception as exc:  # noqa: BLE001 - surface bad input to the client
            raise HTTPException(
                status_code=400, detail=f"Invalid request: {exc}"
            ) from exc
        if steps is not None and not 1 <= steps <= 100:
            raise HTTPException(status_code=400, detail="steps must be 1-100")
        if guidance < 1.0:
            raise HTTPException(
                status_code=400,
                detail="guidance must be at least 1 (> 1 enables the negative prompt)",
            )
        if not 256 <= reference_resolution <= 1024 or reference_resolution % 32:
            raise HTTPException(
                status_code=400,
                detail="reference_resolution must be 256-1024, a multiple of 32",
            )

        started = time.time()
        job_id = form.get("job_id") or None
        with job_errors(NAME, "Image edit", job_id):
            image, seed = await model.generate(
                prompt=prompt,
                negative_prompt=form.get("negative_prompt") or None,
                size=form.get("size") or None,
                steps=steps,
                seed=seed,
                guidance=guidance,
                images=images,
                job_id=job_id,
                reference_resolution=reference_resolution,
                mask=mask,
            )
        say(
            NAME,
            f"edited {len(images)} reference(s){' in a masked area' if mask else ''} -> {image.size[0]}x{image.size[1]} in {time.time() - started:.1f}s",
        )
        return {
            "created": int(time.time()),
            "data": [{"b64_json": encode_png(image)}],
            "seed": seed,
        }

    return app


def main() -> None:
    parser = worker_parser(__doc__)
    parser.add_argument(
        "--family", required=True, help="mflux family key, from plugin.py"
    )
    parser.add_argument(
        "--low-ram",
        action="store_true",
        help="Build the model per job (~10 GB peak, slower)",
    )
    args = parser.parse_args()
    model = EditModel(str(Path(args.model_dir).resolve()), args.family, args.low_ram)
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
