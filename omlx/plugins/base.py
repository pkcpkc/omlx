# SPDX-License-Identifier: Apache-2.0
"""What a plugin is.

A plugin is an engine for one family of models that cannot run in oMLX's own
process: it needs other libraries (PyTorch, diffusers, its own MLX build) or
another Python. Its two halves:

- the plugin itself (a ``Plugin`` subclass, in oMLX): recognises its model
  folders, estimates their memory and builds the command of its worker;
- its worker (``worker.py``, in the plugin's own venv): loads one model folder
  and serves its jobs over HTTP on a loopback port, with the routes of
  ``_worker/omlx_worker.py`` (``GET /health``, ``POST /v1/cancel``).
"""

from __future__ import annotations

import json
import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

GIB = 1024**3
PACKAGE_DIR = Path(__file__).resolve().parent
WORKER_LIB_DIR = PACKAGE_DIR / "_worker"
OVERRIDE_FILE = "omlx-engine.toml"
_OVERRIDE_KEYS = {"engine", "memory_gb", "options"}

Options = dict[str, Any]


@dataclass(frozen=True)
class Detected:
    """A folder a plugin serves: its model type, memory estimate and worker options."""

    model_type: str
    estimated_bytes: int
    options: Options = field(default_factory=dict)


@dataclass(frozen=True)
class Override:
    """``omlx-engine.toml`` in a model folder: picks the engine, memory or options."""

    engine: str
    memory_bytes: int | None = None
    options: Options = field(default_factory=dict)


@dataclass(frozen=True)
class WorkerSpec:
    """How to start a worker: ``{port}`` in ``command`` becomes its port."""

    command: list[str]
    cwd: Path
    env: dict[str, str] = field(default_factory=dict)
    startup_timeout_seconds: float = 900.0

    def command_for_port(self, port: int) -> list[str]:
        return [part.replace("{port}", str(port)) for part in self.command]


def read_override(folder: Path) -> Override | None:
    """The folder's ``omlx-engine.toml``, or None; ValueError when it is invalid."""
    path = folder / OVERRIDE_FILE
    if not path.is_file():
        return None
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise ValueError(f"{path}: {exc}") from exc
    unknown = sorted(set(data) - _OVERRIDE_KEYS)
    if unknown:
        raise ValueError(f"{path}: unknown keys {', '.join(unknown)}")
    engine = data.get("engine")
    if not isinstance(engine, str) or not engine:
        raise ValueError(f"{path}: engine must name a plugin")
    memory_gb = data.get("memory_gb")
    if memory_gb is not None and (
        isinstance(memory_gb, bool)
        or not isinstance(memory_gb, (int, float))
        or memory_gb <= 0
    ):
        raise ValueError(f"{path}: memory_gb must be a positive number")
    options = data.get("options", {})
    if not isinstance(options, dict):
        raise ValueError(f"{path}: options must be a table")
    return Override(
        engine=engine,
        memory_bytes=int(memory_gb * GIB) if memory_gb is not None else None,
        options=options,
    )


def read_json(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def files_bytes(folder: Path, pattern: str = "*") -> int:
    """Size of the files under ``folder`` matching ``pattern``, links followed."""
    total = 0
    for path in folder.rglob(pattern):
        try:
            if path.is_file():
                total += path.stat().st_size
        except OSError:
            continue
    return total


def option_flags(options: Options) -> list[str]:
    """Worker options as flags: ``{"low_ram": True, "steps": 8}`` -> ``--low-ram --steps 8``."""
    flags: list[str] = []
    for key, value in options.items():
        flag = "--" + key.replace("_", "-")
        if value is True:
            flags.append(flag)
        elif value is not False and value is not None:
            flags += [flag, str(value)]
    return flags


class Plugin:
    """An engine family. Subclasses set the class attributes and ``detect()``."""

    name: str = ""
    """Engine name, also the folder of the plugin: ``mflux``, ``ltx``, …"""
    description: str = ""
    model_types: tuple[str, ...] = ()
    python: str = "3.12"
    torch: bool = False
    """PyTorch on MPS: lets unsupported operations fall back to the CPU."""
    model_cwd: bool = False
    """Run the worker in the model folder (for libraries that resolve paths from it)."""
    startup_timeout_seconds: float = 900.0

    @property
    def folder(self) -> Path:
        return PACKAGE_DIR / self.name

    @property
    def requirements(self) -> Path:
        return self.folder / "requirements.txt"

    @property
    def worker(self) -> Path:
        return self.folder / "worker.py"

    def detect(self, folder: Path) -> Detected | None:
        """The model in ``folder``, if this plugin serves it."""
        raise NotImplementedError

    def fallback(self, folder: Path) -> Detected:
        """A folder an override assigns to this plugin that ``detect()`` does not know."""
        return Detected(self.model_types[0], files_bytes(folder))

    def worker_spec(self, python: Path, folder: Path, options: Options) -> WorkerSpec:
        env = {"PYTHONPATH": str(WORKER_LIB_DIR), "PYTHONUNBUFFERED": "1"}
        if self.torch:
            env["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
        return WorkerSpec(
            command=[
                str(python),
                str(self.worker),
                "--port",
                "{port}",
                "--model-dir",
                str(folder.resolve()),
                *option_flags(options),
            ],
            cwd=folder if self.model_cwd else self.folder,
            env={**os.environ, **env},
            startup_timeout_seconds=self.startup_timeout_seconds,
        )
