# SPDX-License-Identifier: Apache-2.0
"""``omlx plugins``: list the plugins, install their venvs."""

from __future__ import annotations

import argparse
import subprocess


def add_parser(subparsers) -> None:
    parser = subparsers.add_parser(
        "plugins",
        help="List and install the plugins (image, video and audio engines)",
        description=(
            "Plugins serve media models in workers of their own, each with its own "
            "virtualenv under <oMLX base>/plugins/<engine>/venv."
        ),
    )
    commands = parser.add_subparsers(dest="plugins_command")
    commands.add_parser(
        "list", help="Each plugin, its model types and whether it is installed"
    )
    install = commands.add_parser(
        "install", help="Create or update plugin venvs (uses uv)"
    )
    install.add_argument(
        "names", nargs="+", metavar="NAME", help="Plugin names, or all"
    )
    run = commands.add_parser(
        "run", help="Run a plugin's tool in its venv, e.g. `mflux export`"
    )
    run.add_argument("name", metavar="NAME", help="Plugin name")
    run.add_argument(
        "tool", metavar="TOOL", help="A script in the plugin's folder, e.g. export"
    )
    run.add_argument("tool_args", nargs=argparse.REMAINDER, help="Passed to the tool")


def command(args: argparse.Namespace) -> int:
    from . import PLUGINS, describe, venv

    if args.plugins_command == "run":
        plugin = PLUGINS.get(args.name)
        script = plugin.folder / f"{args.tool}.py" if plugin else None
        if script is None or args.tool in {"plugin", "worker"} or not script.is_file():
            print(f"No tool {args.tool!r} in plugin {args.name!r}")
            return 2
        if venv.state(plugin) == "missing":
            print(f"Install the plugin first: {venv.install_hint(plugin)}")
            return 2
        return subprocess.call(
            [str(venv.venv_python(plugin)), str(script), *args.tool_args]
        )

    if args.plugins_command == "install":
        names = list(PLUGINS) if "all" in args.names else args.names
        unknown = [name for name in names if name not in PLUGINS]
        if unknown:
            print(
                f"Unknown plugins: {', '.join(unknown)} (plugins: {', '.join(PLUGINS)})"
            )
            return 2
        failed = []
        for name in names:
            try:
                venv.install(PLUGINS[name])
            except (RuntimeError, subprocess.CalledProcessError) as exc:
                print(f"{name}: failed: {exc}")
                failed.append(name)
        if not failed:
            print("Restart oMLX, or reload its models, to serve them.")
        return 1 if failed else 0

    for plugin in describe():
        types = ", ".join(plugin["model_types"])
        print(
            f"{plugin['name']:<14} {plugin['state']:<10} {types:<16} {plugin['description']}"
        )
    return 0
