"""Turn a checkout of ``develop`` into the beta documentation, before building.

The docs workflow on ``main`` builds two sites: ``main`` at the site root
(stable) and ``develop`` under ``/beta/``. This script rewrites the
``develop`` checkout in place, so its build works under ``/beta/`` and says
what it is:

- every ``great-docs.yml``: the site URLs move under ``/beta/``, and the
  sites get a banner linking back to the stable documentation;
- every ``.qmd`` / ``.md``: install commands fetch ``install.sh`` from
  ``develop`` and install the beta channel.

Only run it on a throwaway CI checkout: it edits files and drops the YAML
comments.

Usage:
    python scripts/docs_beta.py <develop-checkout>
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import yaml

SITE = "https://hocheggerlab.github.io/omero-screen/"
BETA = SITE + "beta/"
INSTALLER = "raw.githubusercontent.com/HocheggerLab/omero-screen/"
BANNER = (
    "**Beta documentation**: features still being tested, for the beta "
    "channel (`omero-screen self update --channel beta`). "
    f"[Stable documentation]({SITE})"
)
SKIP = {"_site", "great-docs", ".git", ".venv", "node_modules"}


def beta_config(text: str) -> str:
    """A ``great-docs.yml`` moved under ``/beta/``, with the beta banner."""
    config = yaml.safe_load(text.replace(SITE, BETA)) or {}
    old = (config.get("announcement") or {}).get("content")
    config["announcement"] = {
        "content": BANNER + (f" · {old}" if old else ""),
        "type": "warning",
        "dismissable": False,
    }
    return yaml.safe_dump(config, sort_keys=False, allow_unicode=True)


def beta_install_commands(text: str) -> str:
    """Install commands that take the installer and release from develop."""
    text = text.replace(
        INSTALLER + "main/install.sh", INSTALLER + "develop/install.sh"
    )
    return re.sub(
        r"(develop/install\.sh\s*(?:\\\s*)?\|\s*)sh\b",
        r"\1OMERO_SCREEN_CHANNEL=beta sh",
        text,
    )


def _files(root: Path, pattern: str) -> list[Path]:
    return [
        p
        for p in root.rglob(pattern)
        if not SKIP.intersection(p.relative_to(root).parts)
    ]


def main(root: Path) -> None:
    """Rewrite the checkout at ``root`` for the beta build."""
    for path in _files(root, "great-docs.yml"):
        path.write_text(beta_config(path.read_text()))
        print(f"beta site: {path.relative_to(root)}")
    for pattern in ("*.qmd", "*.md"):
        for path in _files(root, pattern):
            text = path.read_text()
            new = beta_install_commands(text)
            if new != text:
                path.write_text(new)
                print(f"beta install: {path.relative_to(root)}")


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve())
