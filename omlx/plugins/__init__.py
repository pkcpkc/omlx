# SPDX-License-Identifier: Apache-2.0
"""Plugins: engines for media models that run in workers of their own.

Each plugin is a folder in this package: ``plugin.py`` (recognises its model
folders, in oMLX), ``worker.py`` and ``requirements.txt`` (its worker, in the
plugin's own venv), ``README.md``. This module is the registry the rest of
oMLX talks to: discovery asks ``detect()``, the engine pool
``create_engine()``, the server includes ``router``.

A plugin model is discovered with ``engine_type="plugin"`` and its own model
type (``image_edit``, ``image_to_video``, …); which plugin serves it is read
from the folder again when it loads.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from .base import GIB, Detected, Options, Plugin, read_override
from .home import PEAK_HEADROOM, measured_peak, record_peak
from .ltx.plugin import LtxPlugin
from .mflux.plugin import MfluxPlugin
from .mmaudio.plugin import MMAudioPlugin
from .qwen_layered.plugin import QwenLayeredPlugin
from .sam.plugin import SamPlugin

logger = logging.getLogger(__name__)

ENGINE_TYPE = "plugin"
PLUGINS: dict[str, Plugin] = {
    plugin.name: plugin
    for plugin in (
        MfluxPlugin(),
        SamPlugin(),
        QwenLayeredPlugin(),
        LtxPlugin(),
        MMAudioPlugin(),
    )
}
MODEL_TYPES: tuple[str, ...] = tuple(
    sorted({t for plugin in PLUGINS.values() for t in plugin.model_types})
)


@dataclass(frozen=True)
class PluginModel:
    """A model folder and the plugin that serves it."""

    plugin: Plugin
    folder: Path
    model_type: str
    estimated_bytes: int
    """The measured peak plus headroom once the model has run, else the plugin's estimate."""
    options: Options
    measured: bool


def detect(folder: Path) -> PluginModel | None:
    """The plugin model in ``folder``, or None; ValueError for a bad override."""
    override = read_override(folder)
    found: Detected | None = None
    plugin: Plugin | None = None
    if override is not None:
        plugin = PLUGINS.get(override.engine)
        if plugin is None:
            raise ValueError(
                f"{folder}: unknown engine {override.engine!r} "
                f"(plugins: {', '.join(PLUGINS)})"
            )
        found = plugin.detect(folder) or plugin.fallback(folder)
    else:
        for candidate in PLUGINS.values():
            found = candidate.detect(folder)
            if found is not None:
                plugin = candidate
                break
    if found is None or plugin is None:
        return None
    options = {**found.options, **(override.options if override else {})}
    peak = measured_peak(folder)
    if override is not None and override.memory_bytes is not None:
        estimate, measured = override.memory_bytes, False
    elif peak:
        estimate, measured = int(peak * PEAK_HEADROOM), True
    else:
        estimate, measured = found.estimated_bytes, False
    return PluginModel(plugin, folder, found.model_type, estimate, options, measured)


def is_plugin_folder(folder: Path) -> bool:
    try:
        return detect(folder) is not None
    except ValueError:
        return False


def create_engine(model_id: str, folder: Path, log_dir: Path):
    """The engine of the plugin model in ``folder``, not started yet."""
    from . import venv
    from .worker_engine import WorkerEngine

    model = detect(folder)
    if model is None:
        raise RuntimeError(f"{folder} is no longer a plugin model")
    plugin = model.plugin
    if venv.state(plugin) == "missing":
        raise RuntimeError(
            f"{model_id} needs the {plugin.name} plugin: run `{venv.install_hint(plugin)}`"
        )
    spec = plugin.worker_spec(venv.venv_python(plugin), folder, model.options)
    return WorkerEngine(
        model_id=model_id,
        plugin_name=plugin.name,
        model_type=model.model_type,
        spec=spec,
        log_dir=log_dir,
        on_peak=lambda peak: record_peak(folder, peak),
    )


def describe() -> list[dict]:
    """Every plugin, whether its venv is installed, and what it serves."""
    from . import venv

    return [
        {
            "name": plugin.name,
            "description": plugin.description,
            "model_types": list(plugin.model_types),
            "python": plugin.python,
            "venv": str(venv.venv_dir(plugin)),
            "state": venv.state(plugin),
        }
        for plugin in PLUGINS.values()
    ]


__all__ = [
    "ENGINE_TYPE",
    "GIB",
    "MODEL_TYPES",
    "PLUGINS",
    "PluginModel",
    "create_engine",
    "describe",
    "detect",
    "is_plugin_folder",
]
