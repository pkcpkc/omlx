# SPDX-License-Identifier: Apache-2.0
"""
Fetches the MMAudio weights of one variant (flow network, VAE, Synchformer, BigVGAN) into an oMLX model folder.

The mmaudio plugin serves a folder in MMAudio's own layout (weights/mmaudio_<variant>.pth plus ext_weights/),
which MMAudio downloads relative to its working directory, so it is built here:

    omlx plugins run mmaudio download                        # large_44k_v2 into <oMLX base>/models/mmaudio-large-44k-v2
    omlx plugins run mmaudio download --variant small_44k
    omlx plugins run mmaudio download --models-dir DIR --name NAME

Complete files are skipped; several variants may share one folder (the plugin serves the largest).
"""

import argparse
import os
import sys
from pathlib import Path


def default_models_dir() -> Path:
    base = os.environ.get("OMLX_BASE_PATH") or "~/.omlx"
    return Path(base).expanduser() / "models"


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--variant", default="large_44k_v2")
    parser.add_argument("--models-dir", default=str(default_models_dir()))
    parser.add_argument(
        "--name", help="Folder name (default: mmaudio-<variant>, e.g. mmaudio-large-44k-v2)"
    )
    args = parser.parse_args()

    from mmaudio.eval_utils import all_model_cfg

    if args.variant not in all_model_cfg:
        print(
            f"Unknown variant {args.variant!r} (variants: {', '.join(all_model_cfg)})",
            file=sys.stderr,
        )
        return 2
    name = args.name or f"mmaudio-{args.variant.replace('_', '-')}"
    destination = Path(args.models_dir).expanduser() / name
    destination.mkdir(parents=True, exist_ok=True)
    # MMAudio resolves ./weights and ./ext_weights against the working directory, as the worker does
    os.chdir(destination)
    all_model_cfg[args.variant].download_if_needed()
    print(
        f"MMAudio {args.variant} in {destination}. oMLX serves it as {name!r} after a restart or reload."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
