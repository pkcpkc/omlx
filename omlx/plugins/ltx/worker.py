# SPDX-License-Identifier: Apache-2.0
"""
ltx worker: LTX-2.x distilled through ltx-2-mlx. For an image and a motion prompt it returns an MP4
clip, silent unless the request asks for LTX's own sound:

    POST /v1/videos  {"image": "<base64>", "prompt": "...", "negative_prompt": "..."?, "width": 768, "height": 512,
                      "frames": 97, "fps": 24, "seed": 7?, "audio": false?, "job_id": "..."?,
                      "model": "..."? (ignored: oMLX routes by it)}
                     -> {"video": "<base64 MP4>", "frames": n, "fps": n, "model": "..."}

frames must be 8n+1 (97 is 4 s at 24 fps), width and height multiples of 64. The distilled sampler has no
classifier-free guidance, so a negative prompt goes through NAG (Normalized Attention Guidance, experimental).
`steps` and `guide_scale` are accepted and ignored: distilled LTX runs 8 + 3 steps.

Each clip runs ltx-2-mlx in a child process, so the model is only in memory while a clip is made, and a
cancel stops it at once. Plus the shared GET /health and POST /v1/cancel (omlx_worker.py).
"""

from __future__ import annotations

import base64
import contextlib
import io
import os
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException
from omlx_worker import Jobs, add_contract_routes, job_errors, say, serve, worker_parser
from PIL import Image
from pydantic import BaseModel, Field

NAME = "ltx"
CLI = Path(sys.executable).with_name("ltx-2-mlx")

# tqdm's "Denoising:  3/8 [" as ltx-2-mlx prints it; the distilled pipeline runs two such stages (8 + 3)
STEP = re.compile(r"(\d+)/(\d+) \[")


class LtxVideo:
    """Runs one clip at a time in a child process and tracks its step progress."""

    def __init__(self, model_dir: str, low_ram: bool) -> None:
        self.model_dir = model_dir
        self.low_ram = low_ram
        self.jobs = Jobs(NAME)
        self.jobs.on_cancel = self._cancel_running
        self.progress = self.jobs.progress
        self._run_lock = threading.Lock()
        self._proc: subprocess.Popen | None = None

    @property
    def busy(self) -> bool:
        return self.jobs.busy

    def _cancel_running(self, job_id: str) -> None:
        proc = self._proc
        if proc is not None:
            say(NAME, f"canceling running job {job_id}")
            self._kill(proc)

    @staticmethod
    def _kill(proc: subprocess.Popen) -> None:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(timeout=10)
        except Exception:  # noqa: BLE001 - already gone or stuck: force it
            with contextlib.suppress(Exception):
                os.killpg(proc.pid, signal.SIGKILL)

    def _follow(self, proc: subprocess.Popen) -> list[str]:
        """Streams the child's output (tqdm redraws with \\r) to the log and the progress; keeps the tail."""
        tail: list[str] = []
        buffer = ""
        started = time.monotonic()
        assert proc.stdout is not None
        while True:
            chunk = proc.stdout.read(256)
            if not chunk:
                break
            buffer += chunk
            *lines, buffer = re.split(r"[\r\n]", buffer)
            for line in filter(None, (part.strip() for part in lines)):
                tail = (tail + [line])[-20:]
                match = STEP.search(line)
                if match:
                    done, total = int(match.group(1)), int(match.group(2))
                    self.progress.set(
                        "decoding" if done >= total else "denoising", done, total
                    )
                    say(
                        NAME,
                        f"step {done}/{total} ({(time.monotonic() - started) / max(done, 1):.1f}s/step)",
                    )
                else:
                    say(NAME, line)
        return tail

    def generate(self, req: VideoRequest) -> bytes:
        if not CLI.exists():
            raise RuntimeError(
                "ltx-2-mlx is missing from this venv: omlx plugins install ltx"
            )
        with (
            self._run_lock,
            self.jobs.run(req.job_id),
            tempfile.TemporaryDirectory(prefix=f"{NAME}-") as tmp,
        ):
            image_path = Path(tmp) / "image.png"
            output_path = Path(tmp) / "clip.mp4"
            image = Image.open(io.BytesIO(base64.b64decode(req.image))).convert("RGB")
            # Matching the clip size first keeps the framing exact
            image.resize((req.width, req.height), Image.LANCZOS).save(image_path)
            cmd = [
                str(CLI),
                "generate",
                "--distilled",
                "--model",
                self.model_dir,
                "--image",
                str(image_path),
                "0",
                "1.0",
                "--prompt",
                req.prompt,
                "--width",
                str(req.width),
                "--height",
                str(req.height),
                "--frames",
                str(req.frames),
                "--frame-rate",
                str(req.fps),
                "--seed",
                str(req.seed if req.seed is not None else 42),
                "--output",
                str(output_path),
            ]
            if not req.audio:
                cmd.append("--no-audio")
            if req.negative_prompt:
                cmd += ["--nag", "--negative-prompt", req.negative_prompt]
            if self.low_ram:
                cmd.append("--low-ram")
            self.progress.set("loading", 0, 8)
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                start_new_session=True,
            )
            self._proc = proc
            # A cancel that came in while the child was starting
            if self.jobs.canceled():
                self._kill(proc)
            try:
                tail = self._follow(proc)
                code = proc.wait()
                self.jobs.check()
                if code != 0 or not output_path.exists():
                    raise RuntimeError(
                        f"ltx-2-mlx exited with {code}: {' | '.join(tail[-5:])}"
                    )
                return output_path.read_bytes()
            finally:
                self._proc = None


class VideoRequest(BaseModel):
    image: str = Field(..., description="Base64-encoded PNG/JPEG first frame")
    prompt: str = Field(..., min_length=1)
    negative_prompt: str | None = None
    width: int = Field(768, ge=128, le=1920, multiple_of=64)
    height: int = Field(512, ge=128, le=1920, multiple_of=64)
    frames: int = Field(97, ge=9, le=481)
    fps: int = Field(24, ge=1, le=60)
    seed: int | None = None
    audio: bool = Field(False, description="Keep LTX's own soundtrack in the clip")
    steps: int | None = Field(
        None, description="Ignored: distilled LTX runs a fixed 8 + 3 steps"
    )
    guide_scale: str | None = Field(
        None, description="Ignored: the distilled sampler has no CFG"
    )
    job_id: str | None = None
    model: str | None = None


def create_app(model: LtxVideo) -> FastAPI:
    app = FastAPI(title="ltx worker")
    add_contract_routes(
        app, jobs=model.jobs, health=lambda: {"device": "mlx", "model": model.model_dir}
    )

    @app.post("/v1/videos")
    def videos(req: VideoRequest):
        if (req.frames - 1) % 8:
            raise HTTPException(
                status_code=400, detail="frames must be 8n+1, e.g. 97 or 121"
            )
        started = time.time()
        with job_errors(NAME, "Video generation", req.job_id):
            clip = model.generate(req)
        say(
            NAME,
            f"{req.frames} frames {req.width}x{req.height} in {time.time() - started:.1f}s",
        )
        return {
            "video": base64.b64encode(clip).decode("ascii"),
            "frames": req.frames,
            "fps": req.fps,
            "model": model.model_dir,
        }

    return app


def main() -> None:
    parser = worker_parser(__doc__)
    parser.add_argument(
        "--low-ram",
        action="store_true",
        help="Stream transformer blocks from disk (lower peak, slower)",
    )
    args = parser.parse_args()
    model = LtxVideo(str(Path(args.model_dir).resolve()), args.low_ram)
    serve(
        create_app(model),
        host=args.host,
        port=args.port,
        is_busy=lambda: model.busy,
        name=NAME,
    )


if __name__ == "__main__":
    main()
