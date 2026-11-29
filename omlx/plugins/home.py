# SPDX-License-Identifier: Apache-2.0
"""Where plugins keep their state: ``<oMLX base>/plugins``.

- ``<engine>/venv``: the plugin's virtualenv (see venv.py);
- ``peaks.json``: the highest memory footprint measured per model folder,
  which replaces a plugin's estimate once a model has run a job.
"""

from __future__ import annotations

import json
import logging
import os
import threading
from pathlib import Path

logger = logging.getLogger(__name__)

PEAK_HEADROOM = 1.1
"""Admitted memory per measured peak: jobs vary in size (frames, resolution)."""

_lock = threading.Lock()


def plugins_home() -> Path:
    try:
        from ..settings import get_settings

        base = Path(get_settings().base_path)
    except Exception:  # settings not initialised: the CLI, tests
        from ..settings import resolve_default_base_path

        base = resolve_default_base_path()
    return base / "plugins"


def _peaks_path() -> Path:
    return plugins_home() / "peaks.json"


def _read_peaks() -> dict[str, int]:
    try:
        data = json.loads(_peaks_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return {k: int(v) for k, v in data.items() if isinstance(v, (int, float))}


def measured_peak(folder: Path) -> int | None:
    return _read_peaks().get(str(folder.resolve()))


def record_peak(folder: Path, peak_bytes: int) -> bool:
    """Store ``peak_bytes`` for ``folder`` if it beats the stored one."""
    key = str(folder.resolve())
    with _lock:
        peaks = _read_peaks()
        if peak_bytes <= peaks.get(key, 0):
            return False
        peaks[key] = int(peak_bytes)
        path = _peaks_path()
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(
                json.dumps(peaks, indent=2, sort_keys=True), encoding="utf-8"
            )
            os.replace(tmp, path)
        except OSError as exc:
            logger.warning("Plugins: could not store the peak of %s: %s", folder, exc)
            return False
    logger.info("Plugins: new peak for %s: %.1f GiB", folder.name, peak_bytes / 1024**3)
    return True
