# SPDX-License-Identifier: Apache-2.0
"""A plugin's virtualenv: ``<oMLX base>/plugins/<engine>/venv``.

Built with uv on the plugin's Python from its ``requirements.txt``, and
rebuilt only when that file changes (its hash is kept in the venv).
"""

from __future__ import annotations

import hashlib
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path

from .base import Plugin
from .home import plugins_home

STAMP = ".omlx-requirements.sha256"


def venv_dir(plugin: Plugin) -> Path:
    return plugins_home() / plugin.name / "venv"


def venv_python(plugin: Plugin) -> Path:
    return venv_dir(plugin) / "bin" / "python"


def _wanted(plugin: Plugin) -> str:
    return hashlib.sha256(plugin.requirements.read_bytes()).hexdigest()


def state(plugin: Plugin) -> str:
    """``installed``, ``outdated`` (requirements changed) or ``missing``."""
    python = venv_python(plugin)
    if not python.exists():
        return "missing"
    try:
        stamp = (venv_dir(plugin) / STAMP).read_text().strip()
    except OSError:
        return "outdated"
    return "installed" if stamp == _wanted(plugin) else "outdated"


def install_hint(plugin: Plugin) -> str:
    return f"omlx plugins install {plugin.name}"


def install(plugin: Plugin, *, echo: Callable[[str], None] = print) -> Path:
    """Create or update the plugin's venv; returns its Python."""
    uv = shutil.which("uv")
    if uv is None:
        raise RuntimeError("Plugins are installed with uv: brew install uv")
    venv = venv_dir(plugin)
    python = venv_python(plugin)
    if state(plugin) == "installed":
        echo(f"{plugin.name}: up to date ({venv})")
        return python
    if not python.exists():
        echo(f"{plugin.name}: creating {venv} (Python {plugin.python})")
        subprocess.run(
            # uv's own Pythons: a Homebrew Python can be autoremoved under a venv
            [
                uv,
                "venv",
                "--quiet",
                "--managed-python",
                "--python",
                plugin.python,
                str(venv),
            ],
            check=True,
        )
    echo(f"{plugin.name}: installing {plugin.requirements.name} (can take minutes)")
    subprocess.run(
        [
            uv,
            "pip",
            "install",
            "--quiet",
            "--python",
            str(python),
            "-r",
            str(plugin.requirements),
        ],
        check=True,
        cwd=plugin.folder,
    )
    (venv / STAMP).write_text(_wanted(plugin) + "\n")
    echo(f"{plugin.name}: installed")
    return python
