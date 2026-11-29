# SPDX-License-Identifier: Apache-2.0
"""The engine of a plugin model: its worker, a server process of its own.

``start()`` launches the worker on a loopback port in its own process group
and waits for ``GET /health``, which a worker answers once its model is
loaded; ``stop()`` ends the worker's whole process tree, which returns all of
its memory. The tree includes children that a worker starts in sessions of
their own, such as one process per job.

``forward()`` sends a request to the worker. A job (any POST except
``/v1/cancel``) counts as an active request, so the pool does not evict the
model while one runs, and the tree's footprint is sampled while jobs run:
the highest is reported through ``on_peak`` once they end.
"""

from __future__ import annotations

import asyncio
import logging
import os
import signal
import subprocess
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import psutil

from ..engine.base import BaseNonStreamingEngine
from ..engine.splash import (
    STOP_TIMEOUT_SECONDS,
    _failure_summary,
    _free_port,
    _group_alive,
    _signal_group,
    _wait_group_exit,
    _watchdog_command,
)
from ..utils.proc_memory import get_phys_footprint
from .base import WorkerSpec

logger = logging.getLogger(__name__)

HEALTH_POLL_SECONDS = 1.0
CONTROL_TIMEOUT_SECONDS = 10.0
PEAK_SAMPLE_SECONDS = 0.5
CONTROL_PATHS = frozenset({"/v1/cancel"})


class WorkerAbortedError(RuntimeError):
    """A job was aborted because its model is being unloaded."""


def is_job(method: str, path: str) -> bool:
    """Whether a request runs model work, as opposed to reading state."""
    return method == "POST" and path not in CONTROL_PATHS


class WorkerEngine(BaseNonStreamingEngine):
    """Serves one plugin model through its worker process."""

    def __init__(
        self,
        model_id: str,
        plugin_name: str,
        model_type: str,
        spec: WorkerSpec,
        log_dir: Path,
        on_peak: Callable[[int], Any] | None = None,
    ):
        super().__init__()
        self._model_id = model_id
        self.plugin_name = plugin_name
        self.model_type = model_type
        self._spec = spec
        self._log_path = log_dir / f"{model_id}.log"
        self._log_offset = 0
        self._on_peak = on_peak
        self._process: subprocess.Popen | None = None
        self._client: httpx.AsyncClient | None = None
        self._jobs: set[asyncio.Task] = set()
        self._job_ids: dict[str, str] = {}
        self._aborted_reason: str | None = None
        self._requests = 0
        self._peak = 0
        self._sampler: asyncio.Task | None = None

    @property
    def model_name(self) -> str:
        return self._model_id

    @property
    def log_path(self) -> Path:
        return self._log_path

    @property
    def running_job_ids(self) -> set[str]:
        return set(self._job_ids)

    @property
    def runtime_failed_reason(self) -> str | None:
        """Why the worker stopped serving; the pool reloads such an engine."""
        if self._aborted_reason is not None:
            return self._aborted_reason
        process = self._process
        if process is None or process.poll() is None:
            return None
        return (
            f"The {self.plugin_name} worker of {self._model_id} exited with code "
            f"{process.returncode}: "
            f"{_failure_summary(self._log_path, self._log_offset)} "
            f"(log: {self._log_path})"
        )

    async def start(self) -> None:
        if self._process is not None:
            if self._process.poll() is None:
                return
            raise RuntimeError(self.runtime_failed_reason)
        port = _free_port()
        self._client = httpx.AsyncClient(
            base_url=f"http://127.0.0.1:{port}",
            timeout=httpx.Timeout(None, connect=CONTROL_TIMEOUT_SECONDS),
        )
        command = self._spec.command_for_port(port)
        self._log_path.parent.mkdir(parents=True, exist_ok=True)
        logger.info(
            "Plugin %s: starting %s (log: %s)",
            self.plugin_name,
            self._model_id,
            self._log_path,
        )
        with open(self._log_path, "ab") as log:
            self._log_offset = log.tell()
            self._process = subprocess.Popen(
                _watchdog_command(command),
                cwd=self._spec.cwd,
                env=self._spec.env or None,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        try:
            await self._wait_until_ready()
        except BaseException:
            await self.stop()
            raise

    async def _healthy(self) -> bool:
        try:
            response = await self._client.get(
                "/health", timeout=CONTROL_TIMEOUT_SECONDS
            )
        except httpx.HTTPError:
            return False
        return response.status_code == 200

    async def _wait_until_ready(self) -> None:
        timeout = self._spec.startup_timeout_seconds
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self._process.poll() is not None:
                raise RuntimeError(
                    f"The {self.plugin_name} worker of {self._model_id} exited with "
                    f"code {self._process.returncode} while starting: "
                    f"{_failure_summary(self._log_path, self._log_offset)} "
                    f"(log: {self._log_path})"
                )
            if await self._healthy():
                logger.info("Plugin %s: serving %s", self.plugin_name, self._model_id)
                return
            await asyncio.sleep(HEALTH_POLL_SECONDS)
        raise RuntimeError(
            f"The {self.plugin_name} worker of {self._model_id} did not answer "
            f"/health within {timeout:.0f}s; see {self._log_path}"
        )

    async def stop(self) -> None:
        for task in list(self._jobs):
            task.cancel()
        if self._sampler is not None:
            self._sampler.cancel()
            self._sampler = None
        if self._client is not None:
            await self._client.aclose()
            self._client = None
        # Read the groups first: a child that left the worker's group is
        # reparented, and no longer found under it, once the worker exits.
        groups = self._tree_groups()
        process, self._process = self._process, None
        if process is None:
            return
        for group in groups:
            _signal_group(group, signal.SIGTERM)
        for group in groups:
            if await _wait_group_exit(
                group, STOP_TIMEOUT_SECONDS, resend=signal.SIGTERM
            ):
                continue
            logger.warning(
                "Plugin %s: %s ignored SIGTERM; killing it",
                self.plugin_name,
                self._model_id,
            )
            _signal_group(group, signal.SIGKILL)
            await _wait_group_exit(group, STOP_TIMEOUT_SECONDS)
        await asyncio.to_thread(process.wait)

    def _tree_pids(self) -> list[int]:
        process = self._process
        if process is None or process.poll() is not None:
            return []
        try:
            root = psutil.Process(process.pid)
            return [root.pid, *(child.pid for child in root.children(recursive=True))]
        except psutil.NoSuchProcess:
            return []

    def _tree_groups(self) -> list[int]:
        """The process groups of the worker's tree, the watchdog's first."""
        process = self._process
        if process is None:
            return []
        own = os.getpgrp()
        groups = [process.pid]
        for pid in self._tree_pids():
            try:
                group = os.getpgid(pid)
            except ProcessLookupError:
                continue
            if group != own and group not in groups and _group_alive(group):
                groups.append(group)
        return groups

    async def _sample_peak(self) -> None:
        while True:
            self._peak = max(self._peak, self.process_memory_bytes())
            await asyncio.sleep(PEAK_SAMPLE_SECONDS)

    def _jobs_started(self) -> None:
        if self._sampler is None or self._sampler.done():
            self._sampler = asyncio.create_task(self._sample_peak())

    def _jobs_ended(self) -> None:
        if self._jobs:
            return
        if self._sampler is not None:
            self._sampler.cancel()
            self._sampler = None
        peak, self._peak = self._peak, 0
        if peak and self._on_peak is not None and self._aborted_reason is None:
            try:
                self._on_peak(peak)
            except Exception as exc:  # noqa: BLE001 - a peak is never worth a job
                logger.warning(
                    "Plugin %s: storing a peak failed: %s", self.plugin_name, exc
                )

    async def forward(
        self,
        method: str,
        path: str,
        *,
        query: str = "",
        headers: dict[str, str] | None = None,
        body: bytes = b"",
        job_id: str | None = None,
    ) -> httpx.Response:
        """Send one request to the worker and return its complete answer."""
        if self._client is None:
            raise WorkerAbortedError(f"The worker of {self._model_id} is not running")
        request = self._client.build_request(
            method, path, params=httpx.QueryParams(query), headers=headers, content=body
        )
        if not is_job(method, path):
            return await self._client.send(request)
        activity = self._begin_activity(self.plugin_name, detail=f"{method} {path}")
        task = asyncio.create_task(self._client.send(request))
        self._jobs.add(task)
        if job_id:
            self._job_ids[job_id] = path
        self._requests += 1
        self._jobs_started()
        try:
            return await task
        except asyncio.CancelledError:
            # stop() cancelled the job, not the request's own handler.
            if not asyncio.current_task().cancelling():
                raise WorkerAbortedError(
                    self._aborted_reason
                    or f"The worker of {self._model_id} was stopped"
                ) from None
            raise
        finally:
            self._jobs.discard(task)
            if job_id:
                self._job_ids.pop(job_id, None)
            self._end_activity(activity)
            self._jobs_ended()

    async def progress(self) -> dict[str, Any] | None:
        """The running job's progress from the worker's ``/health``."""
        if self._client is None:
            return None
        try:
            answer = await self._client.get("/health", timeout=CONTROL_TIMEOUT_SECONDS)
            return answer.json().get("progress")
        except (httpx.HTTPError, ValueError, AttributeError):
            return None

    async def cancel(self, job_id: str) -> bool:
        if self._client is None or job_id not in self._job_ids:
            return False
        try:
            answer = await self._client.post(
                "/v1/cancel", json={"job_id": job_id}, timeout=CONTROL_TIMEOUT_SECONDS
            )
            return bool(answer.json().get("canceled"))
        except (httpx.HTTPError, ValueError, AttributeError):
            return False

    async def abort_all_requests(self, **kwargs: Any) -> int:
        """Stop every running job by ending the worker; returns how many ran.

        A worker cannot be trusted to stop a job it was only told to cancel,
        so the process goes. The pool reloads the engine on its next use.
        """
        count = len(self._jobs)
        if count == 0:
            return 0
        self._aborted_reason = kwargs.get("reason") or (
            f"The worker of {self._model_id} was stopped to abort its jobs"
        )
        logger.warning("Plugin %s: %s", self.plugin_name, self._aborted_reason)
        await self.stop()
        return count

    def process_memory_bytes(self) -> int:
        """Memory the worker's process tree holds now."""
        return sum(get_phys_footprint(pid) for pid in self._tree_pids())

    def get_stats(self) -> dict[str, Any]:
        process = self._process
        return {
            "model_name": self.model_name,
            "engine": self.plugin_name,
            "model_type": self.model_type,
            "running": process is not None and process.poll() is None,
            "requests": self._requests,
            "active_requests": self.active_request_count(),
            "memory_bytes": self.process_memory_bytes(),
            "log": str(self._log_path),
        }
