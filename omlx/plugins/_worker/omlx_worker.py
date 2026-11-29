# SPDX-License-Identifier: Apache-2.0
"""Shared by the plugin workers. Runs in a plugin's venv, never inside oMLX.

oMLX starts a worker as ``python worker.py --port N --model-dir FOLDER``,
with this folder on PYTHONPATH and its output going to the model's log.
A worker loads its model before it serves (``GET /health`` answers once it
is loaded, which is when oMLX counts it as loaded) and keeps it until oMLX
ends the process. Every worker has:

    GET  /health     -> {"status": "ok", "loaded": true, "busy": bool, "model": "...", "device": "...",
                         "progress": {"phase": "idle" | "loading" | "preparing" | "denoising" | "decoding",
                                      "step": n, "total": n, "percent": 0-100}}
    POST /v1/cancel  {"job_id": "..."} -> {"canceled": bool}   stops that job at its next step, or skips it

and its job routes, which answer 499 for a canceled job.
"""

from __future__ import annotations

import argparse
import gc
import os
import sys
import threading
import time
import traceback
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

import uvicorn
from fastapi import HTTPException, Request

PHASES = ("idle", "loading", "preparing", "denoising", "decoding")


def say(name: str, message: str) -> None:
    print(f"[{name}] {message}", flush=True)


class Progress:
    """Phase and step of the running job, read by GET /health."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._state = {"phase": "idle", "step": 0, "total": 0}

    def set(self, phase: str, step: int = 0, total: int = 0) -> None:
        with self._lock:
            self._state = {"phase": phase, "step": step, "total": total}

    def snapshot(self) -> dict:
        with self._lock:
            state = dict(self._state)
        state["percent"] = (
            round(100 * state["step"] / state["total"]) if state["total"] else 0
        )
        return state


class JobCanceled(Exception):  # noqa: N818 - the workers' public name
    """The running job was canceled through POST /v1/cancel."""


class Jobs:
    """The job a worker runs now: busy flag, progress, and the canceled job ids (kept until
    their job runs or is skipped). Use ``run()`` around each job, inside whatever serialises jobs."""

    def __init__(self, name: str, progress: Progress | None = None) -> None:
        self.name = name
        self.progress = progress or Progress()
        self.on_cancel: Callable[[str], None] | None = None
        """Called with the running job's id when it is canceled, e.g. to kill its child process."""
        self._lock = threading.Lock()
        self._canceled: set[str] = set()
        self._job_id: str | None = None
        self._busy = threading.Event()

    @property
    def busy(self) -> bool:
        return self._busy.is_set()

    def cancel(self, job_id: str) -> bool:
        with self._lock:
            if len(self._canceled) > 100:
                self._canceled.clear()
            self._canceled.add(job_id)
            running = job_id == self._job_id
        say(
            self.name,
            f"cancel requested for job {job_id}{' (running)' if running else ''}",
        )
        if running and self.on_cancel is not None:
            self.on_cancel(job_id)
        return True

    def canceled(self) -> bool:
        with self._lock:
            return self._job_id is not None and self._job_id in self._canceled

    def check(self) -> None:
        """Raises JobCanceled when the running job was canceled (call it between steps)."""
        if self.canceled():
            raise JobCanceled()

    @contextmanager
    def run(self, job_id: str | None) -> Iterator[None]:
        with self._lock:
            if job_id is not None and job_id in self._canceled:
                self._canceled.discard(job_id)
                raise JobCanceled()
            self._job_id = job_id
        self._busy.set()
        self.progress.set("preparing")
        try:
            yield
        finally:
            with self._lock:
                if job_id is not None:
                    self._canceled.discard(job_id)
                self._job_id = None
            self.progress.set("idle")
            self._busy.clear()


def pick_device() -> str:
    import torch

    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def free_torch_memory(device: str) -> None:
    import torch

    gc.collect()
    if device == "mps":
        torch.mps.empty_cache()
    elif device == "cuda":
        torch.cuda.empty_cache()


class TorchModel:
    """A PyTorch model, loaded once by ``load()``; ``job()`` runs one job at a time with it."""

    def __init__(self, name: str, model_dir: str, device: str) -> None:
        self.name = name
        self.model_dir = model_dir
        self.device = device
        self.jobs = Jobs(name)
        self._model: Any = None
        self._run_lock = threading.Lock()

    def _load(self) -> Any:
        raise NotImplementedError

    def load(self) -> None:
        started = time.time()
        self._model = self._load()
        say(
            self.name,
            f"loaded {self.model_dir} on {self.device} in {time.time() - started:.1f}s",
        )

    @property
    def busy(self) -> bool:
        return self.jobs.busy

    @contextmanager
    def job(self, job_id: str | None = None) -> Iterator[Any]:
        import torch

        with self._run_lock, self.jobs.run(job_id), torch.inference_mode():
            yield self._model
        free_torch_memory(self.device)

    def health(self) -> dict:
        return {"device": self.device, "model": self.model_dir}


def add_contract_routes(app, *, jobs: Jobs, health: Callable[[], dict]) -> None:
    @app.get("/health")
    def _health():
        return {
            "status": "ok",
            "loaded": True,
            **health(),
            "busy": jobs.busy,
            "progress": jobs.progress.snapshot(),
        }

    @app.post("/v1/cancel")
    async def _cancel(request: Request):
        body = await request.json()
        job_id = body.get("job_id") if isinstance(body, dict) else None
        if not job_id:
            raise HTTPException(status_code=400, detail="job_id is required")
        return {"canceled": jobs.cancel(str(job_id))}


def log_error(name: str, message: str) -> None:
    print(f"[{name}] ERROR {message}", file=sys.stderr, flush=True)
    detail = traceback.format_exc()
    if detail.strip() != "NoneType: None":
        print(detail, file=sys.stderr, end="", flush=True)


@contextmanager
def job_errors(name: str, what: str, job_id: str | None = None) -> Iterator[None]:
    """A job's errors as HTTP: canceled 499, a failure 500 with its detail."""
    started = time.time()
    try:
        yield
    except JobCanceled:
        say(name, f"job {job_id} canceled after {time.time() - started:.1f}s")
        raise HTTPException(status_code=499, detail=f"{what} canceled") from None
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001
        log_error(name, f"{what.lower()} failed: {exc!r}")
        raise HTTPException(
            status_code=500,
            detail=f"{what} failed: {type(exc).__name__}: {str(exc).strip()[:500]}",
        ) from exc


def worker_parser(doc: str | None) -> argparse.ArgumentParser:
    """``--port`` and ``--model-dir``, which oMLX passes to every worker."""
    parser = argparse.ArgumentParser(
        description=doc, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--model-dir", required=True, help="The model folder")
    return parser


class _PromptExitServer(uvicorn.Server):
    """uvicorn waits for running requests on shutdown; a job can take minutes and is lost anyway."""

    def __init__(
        self, config: uvicorn.Config, is_busy: Callable[[], bool], name: str
    ) -> None:
        super().__init__(config)
        self._is_busy = is_busy
        self._name = name

    def handle_exit(self, sig, frame) -> None:
        if self._is_busy():
            say(self._name, "stopped during a job: exiting now")
            os._exit(0)
        super().handle_exit(sig, frame)


def serve(app, *, host: str, port: int, is_busy: Callable[[], bool], name: str) -> None:
    config = uvicorn.Config(
        app, host=host, port=port, access_log=False, log_level="warning"
    )
    say(name, f"serving on {host}:{port}")
    _PromptExitServer(config, is_busy, name).run()
