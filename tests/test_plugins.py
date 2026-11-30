# SPDX-License-Identifier: Apache-2.0
"""Tests for plugins: media models served by workers of their own."""

import asyncio
import json
import os
import sys
import textwrap
import time
from pathlib import Path
from types import SimpleNamespace

import psutil
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import omlx.plugins as plugins
import omlx.server as server_module
from omlx.engine.splash import _group_alive
from omlx.engine_pool import EnginePool
from omlx.model_discovery import discover_models
from omlx.model_settings import ModelSettings
from omlx.plugins import home, venv
from omlx.plugins.base import GIB, Detected, Plugin, WorkerSpec, option_flags
from omlx.plugins.routes import router as plugin_router
from omlx.plugins.worker_engine import WorkerAbortedError, WorkerEngine

FAKE_WORKER = textwrap.dedent("""
    import json, subprocess, sys, threading, time
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    state = {"job": None, "canceled": set()}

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
                phase = "denoising" if state["job"] else "idle"
                self._answer(200, {"status": "ok", "loaded": True, "busy": bool(state["job"]),
                                   "progress": {"phase": phase, "step": 2, "total": 8, "percent": 25}})
            else:
                self._answer(404, {"detail": "not found"})

        def do_POST(self):
            body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            if self.path == "/v1/cancel":
                job_id = json.loads(body)["job_id"]
                state["canceled"].add(job_id)
                self._answer(200, {"canceled": True})
                return
            payload = json.loads(body) if self.headers.get("Content-Type", "").startswith("application/json") else {}
            state["job"] = payload.get("job_id") or "anonymous"
            try:
                if payload.get("spawn"):
                    worker = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"],
                                              start_new_session=True)
                    self._answer(200, {"pid": worker.pid})
                    return
                for _ in range(int(payload.get("seconds", 0) * 20)):
                    if state["job"] in state["canceled"]:
                        self._answer(499, {"detail": "canceled"})
                        return
                    time.sleep(0.05)
                self._answer(200, {"path": self.path, "body": body.decode(errors="replace"),
                                   "type": self.headers.get("Content-Type")})
            finally:
                state["job"] = None

        def log_message(self, *args):
            pass

    ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1])), Handler).serve_forever()
    """)


class FakePlugin(Plugin):
    """Serves folders holding ``fake.json``; its worker is FAKE_WORKER."""

    name = "fake"
    model_types = ("image_segment",)

    def detect(self, folder):
        data = plugins.base.read_json(folder / "fake.json")
        if data is None:
            return None
        return Detected("image_segment", int(data.get("gb", 1) * GIB))

    def worker_spec(self, python, folder, options):
        script = folder / "fake_worker.py"
        script.write_text(FAKE_WORKER)
        return WorkerSpec(
            [sys.executable, str(script), "{port}"],
            cwd=folder,
            startup_timeout_seconds=30,
        )


def _fake_model(root, name, gb=1):
    folder = root / name
    folder.mkdir(parents=True)
    (folder / "fake.json").write_text(json.dumps({"gb": gb}))
    return folder


@pytest.fixture
def plugin_home(tmp_path, monkeypatch):
    monkeypatch.setattr(home, "plugins_home", lambda: tmp_path / "plugins")
    monkeypatch.setattr(venv, "plugins_home", lambda: tmp_path / "plugins")
    return tmp_path / "plugins"


@pytest.fixture
def fake_plugin(plugin_home, tmp_path, monkeypatch):
    fake = FakePlugin()
    monkeypatch.setitem(plugins.PLUGINS, fake.name, fake)
    monkeypatch.setattr(venv, "state", lambda plugin: "installed")
    settings = SimpleNamespace(
        base_path=tmp_path,
        logging=SimpleNamespace(get_log_dir=lambda base: base / "logs"),
    )
    monkeypatch.setattr("omlx.engine_pool.get_global_settings", lambda: settings)
    return fake


def _pool(models_dir, ceiling=0):
    pool = EnginePool()
    pool._get_final_ceiling = lambda: ceiling
    pool.discover_models(str(models_dir))
    return pool


def _worker_pid(pool, model_id):
    return pool.get_entry(model_id).engine._process.pid


def _write(path: Path, data) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data) if not isinstance(data, str) else data)
    return path


def _sized(path: Path, size: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.truncate(size)


class TestDetection:
    def test_mflux_qwen_image_edit(self, tmp_path, plugin_home):
        folder = tmp_path / "qwen-edit"
        _write(folder / "model_index.json", {"_class_name": "QwenImage21Pipeline"})
        for part in ("transformer", "vae", "text_encoder"):
            _sized(folder / part / "model.safetensors", GIB)
        found = plugins.detect(folder)
        assert (found.plugin.name, found.model_type) == ("mflux", "image_edit")
        assert found.options == {"family": "qwen-image-2.1"}
        assert found.estimated_bytes == int((0.7 * 3 * GIB + 10 * GIB) * 1.1)

    def test_mflux_needs_a_complete_checkpoint(self, tmp_path, plugin_home):
        _write(tmp_path / "model_index.json", {"_class_name": "QwenImage21Pipeline"})
        assert plugins.detect(tmp_path) is None

    def test_sam(self, tmp_path, plugin_home):
        _write(tmp_path / "config.json", {"model_type": "sam3_video"})
        _sized(tmp_path / "model.safetensors", 2 * GIB)
        found = plugins.detect(tmp_path)
        assert (found.plugin.name, found.model_type) == ("sam", "image_segment")

    def test_qwen_layered(self, tmp_path, plugin_home):
        _write(
            tmp_path / "model_index.json", {"_class_name": "QwenImageLayeredPipeline"}
        )
        _sized(tmp_path / "transformer" / "a.safetensors", GIB)
        found = plugins.detect(tmp_path)
        assert (found.plugin.name, found.model_type) == ("qwen_layered", "image_layers")
        assert found.estimated_bytes == 4 * GIB

    def test_ltx(self, tmp_path, plugin_home):
        _write(tmp_path / "split_model.json", {"recipe": "ltx-2.5"})
        _sized(tmp_path / "transformer-distilled.safetensors", 2 * GIB)
        _sized(tmp_path / "text_encoder.safetensors", 2 * GIB)
        found = plugins.detect(tmp_path)
        assert (found.plugin.name, found.model_type) == ("ltx", "image_to_video")
        assert found.estimated_bytes == int(6.5 * GIB)

    def test_mmaudio_prefers_the_large_v2_variant(self, tmp_path, plugin_home):
        _sized(tmp_path / "weights" / "mmaudio_small_16k.pth", 10)
        _sized(tmp_path / "weights" / "mmaudio_large_44k_v2.pth", 10)
        _sized(tmp_path / "ext_weights" / "v1-44.pth", 10)
        found = plugins.detect(tmp_path)
        assert (found.plugin.name, found.model_type) == ("mmaudio", "video_to_audio")
        assert found.options == {"variant": "large_44k_v2"}

    def test_llm_folder_is_no_plugin_model(self, tmp_path, plugin_home):
        _write(tmp_path / "config.json", {"model_type": "qwen3"})
        assert plugins.detect(tmp_path) is None

    def test_override_sets_memory_and_options(self, tmp_path, plugin_home):
        _write(tmp_path / "split_model.json", {"recipe": "ltx-2.5"})
        _sized(tmp_path / "transformer-distilled.safetensors", 10)
        _write(
            tmp_path / "omlx-engine.toml",
            'engine = "ltx"\nmemory_gb = 20\n[options]\nlow_ram = true\n',
        )
        found = plugins.detect(tmp_path)
        assert found.estimated_bytes == 20 * GIB
        assert found.options == {"low_ram": True}

    @pytest.mark.parametrize(
        "text, problem",
        [
            ('engine = "nope"\n', "unknown engine"),
            ("memory_gb = 3\n", "engine must name a plugin"),
            ('engine = "ltx"\nmemory_gb = 0\n', "positive number"),
            ('engine = "ltx"\ncommand = ["x"]\n', "unknown keys command"),
        ],
    )
    def test_invalid_override(self, tmp_path, plugin_home, text, problem):
        _write(tmp_path / "omlx-engine.toml", text)
        with pytest.raises(ValueError, match=problem):
            plugins.detect(tmp_path)

    def test_measured_peak_replaces_the_estimate(self, tmp_path, plugin_home):
        _write(tmp_path / "config.json", {"model_type": "sam3"})
        _sized(tmp_path / "model.safetensors", GIB)
        assert home.record_peak(tmp_path, 2 * GIB) is True
        assert home.record_peak(tmp_path, GIB) is False
        found = plugins.detect(tmp_path)
        assert found.size_source == "measured"
        assert found.estimated_bytes == int(2 * GIB * home.PEAK_HEADROOM)

    def test_option_flags(self):
        assert option_flags({"low_ram": True, "off": False, "variant": "large"}) == [
            "--low-ram",
            "--variant",
            "large",
        ]

    def test_discovery_registers_plugin_models(self, tmp_path, fake_plugin):
        _fake_model(tmp_path, "seg", gb=4)
        _fake_model(tmp_path / "media", "seg2", gb=2)
        _write(tmp_path / "broken" / "omlx-engine.toml", 'engine = "nope"\n')

        models = discover_models(tmp_path)

        assert sorted(models) == ["seg", "seg2"]
        assert models["seg"].engine_type == "plugin"
        assert models["seg"].model_type == "image_segment"
        assert models["seg"].estimated_size == 4 * GIB


class TestEngine:
    async def _engine(self, tmp_path, fake, name="echo"):
        folder = _fake_model(tmp_path, name)
        peaks = []
        engine = WorkerEngine(
            name,
            "fake",
            "image_segment",
            fake.worker_spec(None, folder, {}),
            tmp_path / "logs",
            on_peak=peaks.append,
        )
        await engine.start()
        return engine, peaks

    async def test_start_forward_stop(self, tmp_path, fake_plugin):
        engine, peaks = await self._engine(tmp_path, fake_plugin)
        group = engine._process.pid
        try:
            answer = await engine.forward(
                "POST",
                "/v1/images/segmentations",
                headers={"Content-Type": "application/json"},
                body=b'{"prompt": "cat"}',
            )
            assert answer.json()["body"] == '{"prompt": "cat"}'
            assert engine.process_memory_bytes() > 0
            assert len(peaks) == 1 and peaks[0] > 0
        finally:
            await engine.stop()
        assert not _group_alive(group)
        assert engine.process_memory_bytes() == 0

    async def test_progress_and_cancel_of_a_running_job(self, tmp_path, fake_plugin):
        engine, _ = await self._engine(tmp_path, fake_plugin)
        try:
            body = json.dumps({"job_id": "j1", "seconds": 30}).encode()
            job = asyncio.create_task(
                engine.forward(
                    "POST",
                    "/v1/videos",
                    headers={"Content-Type": "application/json"},
                    body=body,
                    job_id="j1",
                )
            )
            while "j1" not in engine.running_job_ids:
                await asyncio.sleep(0.05)
            await asyncio.sleep(0.2)
            assert (await engine.progress())["phase"] == "denoising"
            assert await engine.cancel("j1") is True
            assert (await job).status_code == 499
            assert engine.running_job_ids == set()
        finally:
            await engine.stop()

    async def test_stop_ends_children_in_their_own_session(self, tmp_path, fake_plugin):
        engine, _ = await self._engine(tmp_path, fake_plugin)
        answer = await engine.forward(
            "POST",
            "/v1/videos",
            headers={"Content-Type": "application/json"},
            body=b'{"spawn": true}',
        )
        child = psutil.Process(answer.json()["pid"])
        assert child.pid in engine._tree_pids()

        await engine.stop()

        # The group counts as gone while the child is still exiting.
        _, alive = psutil.wait_procs([child], timeout=5)
        assert alive == []

    async def test_worker_that_exits_fails_to_start(self, tmp_path):
        spec = WorkerSpec(
            [
                sys.executable,
                "-c",
                "print('no model here'); raise SystemExit(3)",
                "{port}",
            ],
            cwd=tmp_path,
        )
        engine = WorkerEngine("bad", "fake", "image_segment", spec, tmp_path)
        with pytest.raises(RuntimeError, match="exited with code 3"):
            await engine.start()

    def test_missing_venv_names_the_install_command(self, tmp_path, plugin_home):
        _write(tmp_path / "m" / "config.json", {"model_type": "sam3"})
        _sized(tmp_path / "m" / "model.safetensors", 10)
        with pytest.raises(RuntimeError, match="omlx plugins install sam"):
            plugins.create_engine("m", tmp_path / "m", tmp_path / "logs", print)


class TestPool:
    async def test_loads_on_first_use_and_unloads(self, tmp_path, fake_plugin):
        _fake_model(tmp_path / "models", "seg", gb=1)
        pool = _pool(tmp_path / "models")

        engine = await pool.get_engine("seg")
        group = _worker_pid(pool, "seg")
        status = {m["id"]: m for m in pool.get_status()["models"]}["seg"]
        assert isinstance(engine, WorkerEngine)
        assert status["loaded"] is True
        assert status["external_engine"] == "fake"
        assert status["model_type"] == "image_segment"
        assert pool.current_model_memory == GIB
        assert pool.external_process_memory_bytes() > 0

        assert await pool.request_unload("seg") is True
        assert not _group_alive(group)
        assert pool.current_model_memory == 0
        assert (tmp_path / "logs" / "seg.log").is_file()

    async def test_a_new_peak_resizes_the_loaded_model(self, tmp_path, fake_plugin):
        folder = _fake_model(tmp_path / "models", "seg", gb=1)
        pool = _pool(tmp_path / "models")
        engine = await pool.get_engine("seg")
        assert pool.get_status()["models"][0]["size_source"] == "estimate"

        await engine.forward(
            "POST",
            "/v1/images/segmentations",
            headers={"Content-Type": "application/json"},
            body=b'{"prompt": "cat"}',
        )

        size = int(home.measured_peak(folder) * home.PEAK_HEADROOM)
        status = pool.get_status()["models"][0]
        assert (status["size_source"], status["estimated_size"]) == ("measured", size)
        assert pool.current_model_memory == size
        assert await pool.request_unload("seg") is True
        assert pool.current_model_memory == 0

    async def test_loading_evicts_the_least_recent(self, tmp_path, fake_plugin):
        _fake_model(tmp_path / "models", "render", gb=2)
        _fake_model(tmp_path / "models", "video", gb=2)
        pool = _pool(tmp_path / "models", ceiling=3 * GIB)

        await pool.get_engine("render")
        render_group = _worker_pid(pool, "render")
        await pool.get_engine("video")

        assert pool.get_loaded_model_ids() == ["video"]
        assert not _group_alive(render_group)
        await pool.shutdown()

    async def test_idle_timeout_unloads(self, tmp_path, fake_plugin):
        _fake_model(tmp_path / "models", "seg")
        pool = _pool(tmp_path / "models")
        await pool.get_engine("seg")
        group = _worker_pid(pool, "seg")
        pool.get_entry("seg").last_access = time.time() - 120
        settings = SimpleNamespace(get_settings=lambda _: ModelSettings(ttl_seconds=60))

        assert await pool.check_ttl_expirations(settings) == ["seg"]
        assert not _group_alive(group)

    async def test_unload_during_a_job_stops_the_worker(self, tmp_path, fake_plugin):
        _fake_model(tmp_path / "models", "video")
        pool = _pool(tmp_path / "models")
        async with pool.acquire("video") as engine:
            group = engine._process.pid
            job = asyncio.create_task(
                engine.forward(
                    "POST",
                    "/v1/videos",
                    headers={"Content-Type": "application/json"},
                    body=b'{"seconds": 60}',
                )
            )
            while not engine.has_active_requests():
                await asyncio.sleep(0.05)

            unloading = asyncio.create_task(pool.request_unload("video"))
            with pytest.raises(WorkerAbortedError, match="being unloaded"):
                await job
        await unloading

        assert not _group_alive(group)
        assert pool.get_loaded_model_ids() == []


class TestRoutes:
    @pytest.fixture
    def client(self, tmp_path, fake_plugin, monkeypatch):
        _fake_model(tmp_path / "models", "seg")
        pool = _pool(tmp_path / "models")
        monkeypatch.setattr(server_module._server_state, "engine_pool", pool)
        app = FastAPI()
        app.include_router(plugin_router)
        with TestClient(app) as client:
            yield client, pool
        if pool.get_entry("seg").engine is not None:
            os.killpg(_worker_pid(pool, "seg"), 9)

    def test_job_loads_its_model_and_forwards(self, client):
        client, pool = client
        answer = client.post(
            "/v1/images/segmentations", json={"model": "seg", "prompts": ["cat"]}
        )
        assert answer.status_code == 200
        assert answer.json()["path"] == "/v1/images/segmentations"
        assert json.loads(answer.json()["body"])["prompts"] == ["cat"]
        assert pool.get_loaded_model_ids() == ["seg"]

    def test_model_is_required_and_must_have_the_route_type(self, client):
        client, pool = client
        missing = client.post("/v1/images/segmentations", json={"prompts": ["cat"]})
        assert missing.status_code == 400 and "seg" in missing.json()["detail"]
        wrong = client.post("/v1/videos", json={"model": "seg"})
        assert wrong.status_code == 404
        assert pool.get_loaded_model_ids() == []

    def test_multipart_names_its_model_in_the_form(
        self, client, fake_plugin, monkeypatch
    ):
        client, pool = client
        monkeypatch.setattr(FakePlugin, "model_types", ("image_edit",))
        pool.get_entry("seg").model_type = "image_edit"
        answer = client.post(
            "/v1/images/edits",
            data={"model": "seg", "prompt": "a cat"},
            files={"image": ("a.png", b"png-bytes", "image/png")},
        )
        assert answer.status_code == 200
        assert answer.json()["type"].startswith("multipart/form-data")
        assert "png-bytes" in answer.json()["body"]

    def test_job_progress_and_cancel(self, client):
        client, pool = client
        results = {}

        def run():
            results["answer"] = client.post(
                "/v1/images/segmentations",
                json={"model": "seg", "job_id": "j9", "seconds": 30},
            )

        import threading

        thread = threading.Thread(target=run)
        thread.start()
        deadline = time.time() + 30
        while time.time() < deadline:
            state = client.get("/v1/jobs/j9")
            if state.status_code == 200 and state.json()["state"] == "running":
                break
            time.sleep(0.1)
        assert state.json()["model"] == "seg"
        assert state.json()["progress"]["total"] == 8
        assert client.post("/v1/jobs/j9/cancel").json() == {"canceled": True}
        thread.join(timeout=10)
        assert results["answer"].status_code == 499
        assert client.get("/v1/jobs/j9").status_code == 404

    def test_plugins_lists_models(self, client):
        client, _ = client
        listed = {p["name"]: p for p in client.get("/v1/plugins").json()["plugins"]}
        assert listed["fake"]["models"] == ["seg"]
        assert listed["sam"]["model_types"] == ["image_segment"]
