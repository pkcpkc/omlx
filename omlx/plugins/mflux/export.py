# SPDX-License-Identifier: Apache-2.0
"""
Exports a quantized, edit-capable Qwen-Image-2.1 checkpoint into an oMLX model folder.

The mflux plugin only serves complete checkpoints (vae, transformer and text_encoder), which are not
published as such, so they are built here from the original repo:

    omlx plugins run mflux export                 # Qwen/Qwen-Image-2.1, 8-bit (~33 GB download, ~17 GB export)
    omlx plugins run mflux export --turbo         # the distilled 8-step checkpoint
    omlx plugins run mflux export --bits 4        # smaller and faster, lower fidelity
    omlx plugins run mflux export --models-dir DIR

The folder is named after the source (qwen-image-2.1-edit-8bit, qwen-image-2.1-turbo-edit-4bit) in
<oMLX base>/models. The download is cached by Hugging Face and resumes; a complete export is skipped.
"""

import argparse
import os
import shutil
import sys
import time
from pathlib import Path

COMPONENTS = ("vae", "transformer", "text_encoder")


def is_complete(path: Path) -> bool:
    return all((path / name / "config.json").is_file() for name in COMPONENTS)


def default_models_dir() -> Path:
    base = os.environ.get("OMLX_BASE_PATH") or "~/.omlx"
    return Path(base).expanduser() / "models"


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--turbo",
        action="store_true",
        help="Export Qwen/Qwen-Image-2.1-Turbo (8 steps)",
    )
    parser.add_argument("--bits", type=int, choices=(4, 8), default=8)
    parser.add_argument("--models-dir", default=str(default_models_dir()))
    parser.add_argument(
        "--name", help="Folder name (default: from the source and bits)"
    )
    parser.add_argument(
        "--force", action="store_true", help="Re-export even if the folder exists"
    )
    args = parser.parse_args()

    from mflux.models.common.resolution.config_resolution import ConfigResolution

    registry_key = "qwen-image-2.1-turbo" if args.turbo else "qwen-image-2.1"
    config = ConfigResolution.resolve_restricted(
        registry_key, "qwen-image-2.1", extra_keys=("qwen-image-2.1-turbo",)
    )
    # mflux picks Turbo from the folder name, so the default keeps "turbo" in it
    name = (
        args.name or f"{config.model_name.split('/')[-1].lower()}-edit-{args.bits}bit"
    )
    destination = Path(args.models_dir).expanduser() / name

    if is_complete(destination) and not args.force:
        print(f"{destination} is already a complete edit checkpoint")
        return 0
    from mflux.models.qwen21.variants.edit.qwen_image_21_edit import QwenImage21Edit

    if destination.exists():
        shutil.rmtree(destination)
    started = time.time()
    print(
        f"Loading {config.model_name} (downloads ~33 GB on first run) and quantizing to {args.bits}-bit"
    )
    model = QwenImage21Edit(quantize=args.bits, model_config=config)
    print(f"Saving to {destination}")
    model.save_model(str(destination))
    if not is_complete(destination):
        print(
            f"The export at {destination} is missing component configs", file=sys.stderr
        )
        return 1
    print(
        f"Exported in {(time.time() - started) / 60:.1f} min. oMLX serves it as {name!r} after a restart or reload."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
