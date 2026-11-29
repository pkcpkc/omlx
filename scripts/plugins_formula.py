#!/usr/bin/env python3
"""Derive the fork's Homebrew formula from upstream's Formula/omlx.rb.

    scripts/plugins_formula.py                     # HEAD-only (builds the plugins branch)
    scripts/plugins_formula.py v0.8.5-plugins.1    # stable, for a pushed fork tag

Writes Formula/omlx-plugins.rb. Upstream's release workflow rewrites only
omlx.rb, so this file never conflicts on a rebase; rerun the script after one.
Install with:

    brew tap pkcpkc/omlx https://github.com/pkcpkc/omlx
    brew install --HEAD pkcpkc/omlx/omlx-plugins    # or without --HEAD once tagged
"""

from __future__ import annotations

import hashlib
import re
import sys
import urllib.request
from pathlib import Path

FORK = "pkcpkc/omlx"
BRANCH = "plugins"
ROOT = Path(__file__).resolve().parent.parent
UPSTREAM = ROOT / "Formula" / "omlx.rb"
TARGET = ROOT / "Formula" / "omlx-plugins.rb"


def replace_once(text: str, pattern: str, new: str) -> str:
    text, count = re.subn(pattern, new, text, count=1, flags=re.MULTILINE)
    if count != 1:
        raise SystemExit(f"upstream formula changed: no match for {pattern!r}")
    return text


def tarball_sha256(url: str) -> str:
    with urllib.request.urlopen(url) as response:  # noqa: S310 - fixed GitHub URL
        return hashlib.sha256(response.read()).hexdigest()


def main() -> None:
    tag = sys.argv[1] if len(sys.argv) > 1 else None
    text = UPSTREAM.read_text()
    text = replace_once(text, r"^class Omlx < Formula$", "class OmlxPlugins < Formula")
    text = replace_once(
        text,
        r'^  desc ".*"$',
        '  desc "oMLX with plugins: image, video and audio engines in workers of their own"',
    )
    text = replace_once(
        text, r'^  homepage ".*"$', f'  homepage "https://github.com/{FORK}"'
    )
    if tag:
        url = f"https://github.com/{FORK}/archive/refs/tags/{tag}.tar.gz"
        text = replace_once(text, r'^  url ".*"$', f'  url "{url}"')
        text = replace_once(
            text, r'^  sha256 ".*"$', f'  sha256 "{tarball_sha256(url)}"'
        )
        text = replace_once(
            text, r"^(  license .*)$", rf'  version "{tag.lstrip("v")}"\n\1'
        )
    else:
        text = replace_once(text, r'^  url ".*"\n  sha256 ".*"\n', "")
    text = replace_once(
        text,
        r'^  head ".*"$',
        f'  head "https://github.com/{FORK}.git", branch: "{BRANCH}"\n\n'
        '  conflicts_with "omlx", because: "both install the `omlx` command"',
    )
    # `omlx plugins install` builds the plugin venvs with uv
    text = replace_once(
        text, r'^(  depends_on "python@3\.11")$', r'\1\n  depends_on "uv"'
    )
    TARGET.write_text(text)
    print(f"wrote {TARGET}")


if __name__ == "__main__":
    main()
