# SPDX-License-Identifier: Apache-2.0
"""The ``sidecar.toml`` that makes a model folder a sidecar.

A sidecar is a model server that runs in a process of its own, such as an
image, video or segmentation model with dependencies oMLX does not ship. Its
folder in a model directory holds only this manifest:

    command = ["/path/to/run.sh", "--port", "{port}"]
    memory_gb = 24
    startup_timeout_seconds = 600  # optional

oMLX starts ``command`` in that folder, with ``{port}`` replaced by a free
loopback port, when the model is first used, and ends its process group when
the model unloads. ``memory_gb`` is the peak the server reaches during a job;
the engine pool admits and evicts by it. The server answers ``GET /health``
once it is ready.
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path

SIDECAR_MANIFEST = "sidecar.toml"
PORT_PLACEHOLDER = "{port}"
DEFAULT_STARTUP_TIMEOUT_SECONDS = 600.0

_KEYS = frozenset({"command", "memory_gb", "startup_timeout_seconds"})


@dataclass(frozen=True)
class SidecarManifest:
    """A validated ``sidecar.toml``."""

    folder: Path
    command: tuple[str, ...]
    memory_bytes: int
    startup_timeout_seconds: float

    def command_for_port(self, port: int) -> list[str]:
        """The command line with the placeholder replaced by ``port``."""
        return [part.replace(PORT_PLACEHOLDER, str(port)) for part in self.command]


def is_sidecar_folder(folder: Path) -> bool:
    """Whether ``folder`` holds a sidecar manifest."""
    return (folder / SIDECAR_MANIFEST).is_file()


def read_sidecar_manifest(folder: Path) -> SidecarManifest:
    """Read and validate the manifest in ``folder``; ValueError says what is wrong."""
    path = folder / SIDECAR_MANIFEST
    try:
        data = tomllib.loads(path.read_text())
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise ValueError(f"{path}: {exc}") from exc
    unknown = sorted(set(data) - _KEYS)
    if unknown:
        raise ValueError(f"{path}: unknown keys {', '.join(unknown)}")
    command = data.get("command")
    if (
        not isinstance(command, list)
        or not command
        or not all(isinstance(part, str) and part for part in command)
    ):
        raise ValueError(f"{path}: command must be a non-empty list of strings")
    if not any(PORT_PLACEHOLDER in part for part in command):
        raise ValueError(f"{path}: command must pass {PORT_PLACEHOLDER} to the server")
    memory_gb = data.get("memory_gb")
    if isinstance(memory_gb, bool) or not isinstance(memory_gb, int | float):
        raise ValueError(f"{path}: memory_gb must be a number")
    if memory_gb <= 0:
        raise ValueError(f"{path}: memory_gb must be positive")
    timeout = data.get("startup_timeout_seconds", DEFAULT_STARTUP_TIMEOUT_SECONDS)
    if isinstance(timeout, bool) or not isinstance(timeout, int | float):
        raise ValueError(f"{path}: startup_timeout_seconds must be a number")
    if timeout <= 0:
        raise ValueError(f"{path}: startup_timeout_seconds must be positive")
    return SidecarManifest(
        folder=folder,
        command=tuple(command),
        memory_bytes=int(memory_gb * 1024**3),
        startup_timeout_seconds=float(timeout),
    )
