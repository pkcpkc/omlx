# SPDX-License-Identifier: Apache-2.0
"""Tests for sidecars: models served by a server process of their own."""

import asyncio
import json
import os
import sys
import textwrap
import time
from types import SimpleNamespace

import psutil
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import omlx.server as server_module
from omlx.api.sidecar_routes import router as sidecar_router
from omlx.engine.sidecar import SidecarAbortedError, SidecarEngine
from omlx.engine.splash import _group_alive
from omlx.engine_pool import EnginePool
from omlx.model_discovery import discover_models
from omlx.model_settings import ModelSettings
from omlx.sidecar_manifest import read_sidecar_manifest

FAKE_SERVER = textwrap.dedent("""
    import json, subprocess, sys, time
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    class Handler(BaseHTTPRequestHandler):
        def _answer(self, status, payload):
            data = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/health":
                self._answer(200, {"status": "ok", "loaded": True, "busy": False})
            else:
                self._answer(404, {"detail": "not found"})

        def do_POST(self):
            body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            if self.path.startswith("/v1/echo"):
                self._answer(200, {
                    "path": self.path,
                    "body": body.decode(),
                    "type": self.headers.get("Content-Type"),
                })
            elif self.path == "/v1/slow":
                time.sleep(60)
                self._answer(200, {"done": True})
            elif self.path == "/v1/spawn":
                worker = subprocess.Popen(
                    [sys.executable, "-c", "import time; time.sleep(60)"],
                    start_new_session=True,
                )
                self._answer(200, {"pid": worker.pid})
            elif self.path == "/v1/cancel":
                self._answer(200, {"canceled": True})
            else:
                self._answer(404, {"detail": "not found"})

        def log_message(self, *args):
            pass

    ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1])), Handler).serve_forever()
    """)


def _write_sidecar(root, name, memory_gb=1, **extra):
    folder = root / name
    folder.mkdir(parents=True)
    script = folder / "fake_server.py"
    script.write_text(FAKE_SERVER)
    lines = [
        f"command = [{json.dumps(sys.executable)}, {json.dumps(str(script))}, "
        '"{port}"]',
        f"memory_gb = {memory_gb}",
    ]
    lines += [f"{key} = {json.dumps(value)}" for key, value in extra.items()]
    (folder / "sidecar.toml").write_text("\n".join(lines) + "\n")
    return folder


@pytest.fixture
def log_settings(tmp_path, monkeypatch):
    settings = SimpleNamespace(
        base_path=tmp_path,
        logging=SimpleNamespace(get_log_dir=lambda base: base / "logs"),
    )
    monkeypatch.setattr("omlx.engine_pool.get_global_settings", lambda: settings)
    return settings


def _pool(models_dir, ceiling=0):
    pool = EnginePool()
    pool._get_final_ceiling = lambda: ceiling
    pool.discover_models(str(models_dir))
    return pool


def _server_pid(pool, model_id):
    return pool.get_entry(model_id).engine._process.pid


class TestManifest:
    def test_reads_command_and_memory(self, tmp_path):
        folder = _write_sidecar(tmp_path, "seg", memory_gb=2.5)
        manifest = read_sidecar_manifest(folder)
        assert manifest.memory_bytes == int(2.5 * 1024**3)
        assert manifest.startup_timeout_seconds == 600.0
        assert manifest.command_for_port(4321)[-1] == "4321"

    @pytest.mark.parametrize(
        "text, problem",
        [
            ('command = ["run.sh"]\nmemory_gb = 1\n', "must pass {port}"),
            ('command = ["run.sh", "{port}"]\n', "memory_gb must be a number"),
            ('command = ["run.sh", "{port}"]\nmemory_gb = 0\n', "must be positive"),
            (
                'command = ["run.sh", "{port}"]\nmemory_gb = 1\nport = 3\n',
                "unknown keys port",
            ),
        ],
    )
    def test_rejects_invalid_manifest(self, tmp_path, text, problem):
        (tmp_path / "sidecar.toml").write_text(text)
        with pytest.raises(ValueError, match=problem):
            read_sidecar_manifest(tmp_path)


class TestDiscovery:
    def test_sidecar_folder_is_a_model(self, tmp_path):
        _write_sidecar(tmp_path, "sam3", memory_gb=4)
        _write_sidecar(tmp_path / "media", "wan", memory_gb=30)
        (tmp_path / "broken").mkdir()
        (tmp_path / "broken" / "sidecar.toml").write_text("memory_gb = 1\n")

        models = discover_models(tmp_path)

        assert sorted(models) == ["sam3", "wan"]
        assert models["sam3"].engine_type == "sidecar"
        assert models["sam3"].estimated_size == 4 * 1024**3
        assert models["wan"].model_type == "sidecar"


class TestEngine:
    async def test_start_forward_stop(self, tmp_path):
        folder = _write_sidecar(tmp_path, "echo")
        engine = SidecarEngine("echo", read_sidecar_manifest(folder), tmp_path)
        await engine.start()
        group = engine._process.pid
        try:
            answer = await engine.forward(
                "POST",
                "/v1/echo",
                query="a=1",
                headers={"Content-Type": "application/json"},
                body=b'{"prompt": "cat"}',
            )
            assert answer.json() == {
                "path": "/v1/echo?a=1",
                "body": '{"prompt": "cat"}',
                "type": "application/json",
            }
            assert engine.process_memory_bytes() > 0
        finally:
            await engine.stop()
        assert not _group_alive(group)
        assert engine.process_memory_bytes() == 0

    async def test_stop_ends_workers_in_their_own_session(self, tmp_path):
        folder = _write_sidecar(tmp_path, "video")
        engine = SidecarEngine("video", read_sidecar_manifest(folder), tmp_path)
        await engine.start()
        worker = psutil.Process(
            (await engine.forward("POST", "/v1/spawn")).json()["pid"]
        )
        assert worker.pid in engine._tree_pids()

        await engine.stop()

        # The group counts as gone while the worker is still exiting.
        _, alive = psutil.wait_procs([worker], timeout=5)
        assert alive == []

    async def test_server_that_exits_fails_to_start(self, tmp_path):
        folder = tmp_path / "bad"
        folder.mkdir()
        (folder / "sidecar.toml").write_text(
            f'command = [{json.dumps(sys.executable)}, "-c", '
            '"print(\'no model here\'); raise SystemExit(3)", "{port}"]\n'
            "memory_gb = 1\n"
        )
        engine = SidecarEngine("bad", read_sidecar_manifest(folder), tmp_path)
        with pytest.raises(RuntimeError, match="exited with code 3"):
            await engine.start()


class TestPool:
    async def test_loads_on_first_use_and_unloads(self, tmp_path, log_settings):
        _write_sidecar(tmp_path / "models", "seg", memory_gb=1)
        pool = _pool(tmp_path / "models")

        engine = await pool.get_engine("seg")
        group = _server_pid(pool, "seg")
        status = {m["id"]: m for m in pool.get_status()["models"]}["seg"]
        assert isinstance(engine, SidecarEngine)
        assert status["loaded"] is True
        assert status["external_engine"] == "sidecar"
        assert pool.current_model_memory == 1024**3
        assert pool.external_process_memory_bytes() > 0

        assert await pool.request_unload("seg") is True
        assert not _group_alive(group)
        assert pool.current_model_memory == 0
        assert (tmp_path / "logs" / "sidecars" / "seg.log").is_file()

    async def test_loading_a_sidecar_evicts_the_least_recent(
        self, tmp_path, log_settings
    ):
        _write_sidecar(tmp_path / "models", "render", memory_gb=2)
        _write_sidecar(tmp_path / "models", "video", memory_gb=2)
        pool = _pool(tmp_path / "models", ceiling=3 * 1024**3)

        await pool.get_engine("render")
        render_group = _server_pid(pool, "render")
        await pool.get_engine("video")

        assert pool.get_loaded_model_ids() == ["video"]
        assert not _group_alive(render_group)
        await pool.shutdown()

    async def test_idle_timeout_unloads(self, tmp_path, log_settings):
        _write_sidecar(tmp_path / "models", "seg")
        pool = _pool(tmp_path / "models")
        await pool.get_engine("seg")
        group = _server_pid(pool, "seg")
        pool.get_entry("seg").last_access = time.time() - 120
        settings = SimpleNamespace(get_settings=lambda _: ModelSettings(ttl_seconds=60))

        assert await pool.check_ttl_expirations(settings) == ["seg"]
        assert not _group_alive(group)

    async def test_unload_during_a_job_stops_the_server(self, tmp_path, log_settings):
        _write_sidecar(tmp_path / "models", "video")
        pool = _pool(tmp_path / "models")
        async with pool.acquire("video") as engine:
            group = engine._process.pid
            job = asyncio.create_task(engine.forward("POST", "/v1/slow"))
            while not engine.has_active_requests():
                await asyncio.sleep(0.05)

            unloading = asyncio.create_task(pool.request_unload("video"))
            with pytest.raises(SidecarAbortedError, match="being unloaded"):
                await job
        await unloading

        assert not _group_alive(group)
        assert pool.get_loaded_model_ids() == []


class TestRoutes:
    @pytest.fixture
    def client(self, tmp_path, log_settings, monkeypatch):
        _write_sidecar(tmp_path / "models", "seg")
        pool = _pool(tmp_path / "models")
        monkeypatch.setattr(server_module._server_state, "engine_pool", pool)
        app = FastAPI()
        app.include_router(sidecar_router)
        with TestClient(app) as client:
            yield client, pool
        if pool.get_entry("seg").engine is not None:
            group = _server_pid(pool, "seg")
            os.killpg(group, 9)

    def test_health_does_not_load(self, client):
        client, pool = client
        answer = client.get("/v1/sidecars/seg/health")
        assert answer.json() == {
            "status": "ok",
            "loaded": False,
            "busy": False,
            "loading": False,
        }
        assert pool.get_loaded_model_ids() == []

    def test_job_loads_and_unload_ends_the_server(self, client):
        client, pool = client
        answer = client.post("/v1/sidecars/seg/v1/echo", json={"prompt": "cat"})
        assert answer.json()["body"] == '{"prompt":"cat"}'
        assert pool.get_loaded_model_ids() == ["seg"]
        group = _server_pid(pool, "seg")

        assert client.post("/v1/sidecars/seg/v1/unload").json() == {"unloaded": True}
        assert pool.get_loaded_model_ids() == []
        assert not _group_alive(group)

    def test_unknown_sidecar_is_404(self, client):
        client, _ = client
        assert client.get("/v1/sidecars/nope/health").status_code == 404
