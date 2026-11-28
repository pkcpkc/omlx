# SPDX-License-Identifier: Apache-2.0
"""Sidecar engine: serve a model through a model server process of its own.

The server is described by a ``sidecar.toml`` (see omlx/sidecar_manifest.py).
``start()`` launches it on a loopback port in its own process group and waits
for ``GET /health``; ``stop()`` ends the server's whole process tree, which
returns all of its memory. The tree includes children that a server starts in
sessions of their own, such as one worker process per job.
Requests reach the server unchanged through ``forward()``. A job is any POST
except the server's own cancel and unload routes; jobs count as active
requests, so the pool does not evict the model while one runs.
"""

from __future__ import annotations

import asyncio
import logging
import os
import signal
import subprocess
import time
from pathlib import Path
from typing import Any

import httpx
import psutil

from ..sidecar_manifest import SidecarManifest
from ..utils.proc_memory import get_phys_footprint
from .base import BaseNonStreamingEngine
from .splash import (
    STOP_TIMEOUT_SECONDS,
    _failure_summary,
    _free_port,
    _group_alive,
    _signal_group,
    _wait_group_exit,
    _watchdog_command,
)

logger = logging.getLogger(__name__)

HEALTH_POLL_SECONDS = 1.0
CONTROL_TIMEOUT_SECONDS = 10.0
CONTROL_PATHS = frozenset({"/v1/cancel", "/v1/unload"})


class SidecarAbortedError(RuntimeError):
    """A job was aborted because its model is being unloaded."""


def is_sidecar_job(method: str, path: str) -> bool:
    """Whether a request runs model work, as opposed to reading state."""
    return method == "POST" and path not in CONTROL_PATHS


class SidecarEngine(BaseNonStreamingEngine):
    """Serves one model through the server its ``sidecar.toml`` starts."""

    def __init__(self, model_id: str, manifest: SidecarManifest, log_dir: Path):
        super().__init__()
        self._model_id = model_id
        self._manifest = manifest
        self._log_path = log_dir / f"{model_id}.log"
        self._log_offset = 0
        self._process: subprocess.Popen | None = None
        self._client: httpx.AsyncClient | None = None
        self._jobs: set[asyncio.Task] = set()
        self._aborted_reason: str | None = None
        self._requests = 0

    @property
    def model_name(self) -> str:
        return str(self._manifest.folder)

    @property
    def log_path(self) -> Path:
        return self._log_path

    @property
    def runtime_failed_reason(self) -> str | None:
        """Why the server stopped serving; the pool reloads such an engine."""
        if self._aborted_reason is not None:
            return self._aborted_reason
        process = self._process
        if process is None or process.poll() is None:
            return None
        return (
            f"Sidecar {self._model_id} exited with code {process.returncode}: "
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
        command = self._manifest.command_for_port(port)
        self._log_path.parent.mkdir(parents=True, exist_ok=True)
        logger.info("Sidecar: starting %s (log: %s)", " ".join(command), self._log_path)
        with open(self._log_path, "ab") as log:
            self._log_offset = log.tell()
            self._process = subprocess.Popen(
                _watchdog_command(command),
                cwd=self._manifest.folder,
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
        deadline = time.monotonic() + self._manifest.startup_timeout_seconds
        while time.monotonic() < deadline:
            if self._process.poll() is not None:
                raise RuntimeError(
                    f"Sidecar {self._model_id} exited with code "
                    f"{self._process.returncode} while starting: "
                    f"{_failure_summary(self._log_path, self._log_offset)} "
                    f"(log: {self._log_path})"
                )
            if await self._healthy():
                logger.info("Sidecar: serving %s", self._model_id)
                return
            await asyncio.sleep(HEALTH_POLL_SECONDS)
        raise RuntimeError(
            f"Sidecar {self._model_id} did not answer /health within "
            f"{self._manifest.startup_timeout_seconds:.0f}s; see {self._log_path}"
        )

    async def stop(self) -> None:
        for task in list(self._jobs):
            task.cancel()
        if self._client is not None:
            await self._client.aclose()
            self._client = None
        # Read the groups first: a child that left the server's group is
        # reparented, and no longer found under it, once the server exits.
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
            logger.warning("Sidecar %s ignored SIGTERM; killing it", self._model_id)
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
        """The process groups of the server's tree, the watchdog's first."""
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

    async def forward(
        self,
        method: str,
        path: str,
        *,
        query: str = "",
        headers: dict[str, str] | None = None,
        body: bytes = b"",
    ) -> httpx.Response:
        """Send one request to the server and return its complete answer."""
        request = self._client.build_request(
            method,
            path,
            params=httpx.QueryParams(query),
            headers=headers,
            content=body,
        )
        if not is_sidecar_job(method, path):
            return await self._client.send(request)
        activity = self._begin_activity("sidecar", detail=f"{method} {path}")
        task = asyncio.create_task(self._client.send(request))
        self._jobs.add(task)
        self._requests += 1
        try:
            return await task
        except asyncio.CancelledError:
            # stop() cancelled the job, not the request's own handler.
            if not asyncio.current_task().cancelling():
                raise SidecarAbortedError(
                    self._aborted_reason or f"Sidecar {self._model_id} was stopped"
                ) from None
            raise
        finally:
            self._jobs.discard(task)
            self._end_activity(activity)

    async def abort_all_requests(self, **kwargs: Any) -> int:
        """Stop every running job by ending the server; returns how many ran.

        A server cannot be trusted to stop a job it was only told to cancel,
        so the process goes. The pool reloads the engine on its next use.
        """
        count = len(self._jobs)
        if count == 0:
            return 0
        self._aborted_reason = kwargs.get("reason") or (
            f"Sidecar {self._model_id} was stopped to abort its jobs"
        )
        logger.warning("Sidecar %s: %s", self._model_id, self._aborted_reason)
        await self.stop()
        return count

    def process_memory_bytes(self) -> int:
        """Memory the server's process group holds now."""
        return sum(get_phys_footprint(pid) for pid in self._tree_pids())

    def get_stats(self) -> dict[str, Any]:
        process = self._process
        return {
            "model_name": self.model_name,
            "engine": "sidecar",
            "running": process is not None and process.poll() is None,
            "requests": self._requests,
            "active_requests": self.active_request_count(),
            "memory_bytes": self.process_memory_bytes(),
            "log": str(self._log_path),
        }
