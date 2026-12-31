"""``--env`` and ``--config`` take effect through the real entry point.

Each case runs ``main()`` in a fresh interpreter: the settings are read when
``omero_screen`` is first imported, which has already happened in this one.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

# Run main() with the pipeline itself replaced by a report of the settings.
_SCRIPT = """
import json, os, sys
import bin.run_omero_screen as run

def report(**_kwargs):
    from omero_screen import default_config
    print("REPORT" + json.dumps(
        {"host": os.environ.get("HOST"), "models": default_config.MODEL_DICT}
    ))

run._run = report
sys.argv = ["omero-screen", *sys.argv[1:]]
run.main()
"""


def _run_main(root: Path, *args: str) -> dict[str, object]:
    """Settings a run would use, with the ``.env`` files in ``root``."""
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("ENV", "HOST", "USERNAME", "PASSWORD")
        and not k.startswith(("OMERO_SCREEN_", "_OMERO_SCREEN_"))
    }
    env["OMERO_SCREEN_PROJECT_ROOT"] = str(root)
    env["OMERO_SCREEN_CONFIG_DIR"] = str(root / "config")
    out = subprocess.run(
        [sys.executable, "-c", _SCRIPT, *args],
        capture_output=True,
        text=True,
        env=env,
        cwd=Path(__file__).parents[3],
        check=False,
    )
    assert out.returncode == 0, out.stderr
    line = next(x for x in out.stdout.splitlines() if x.startswith("REPORT"))
    return json.loads(line.removeprefix("REPORT"))


@pytest.fixture
def root(tmp_path: Path) -> Path:
    """A project root with a development and a production ``.env``."""
    for name in ("development", "production"):
        (tmp_path / f".env.{name}").write_text(
            f"HOST={name}.invalid\nUSERNAME=u\nPASSWORD=p\n"
        )
    return tmp_path


def test_env_option_selects_the_server(root: Path) -> None:
    """``--env production`` must not run against the development server."""
    assert _run_main(root, "1")["host"] == "development.invalid"
    assert (
        _run_main(root, "1", "--env", "production")["host"]
        == "production.invalid"
    )


def test_config_option_is_applied(root: Path) -> None:
    """``--config`` replaces the built-in models."""
    config = root / "models.json"
    config.write_text(json.dumps({"MODEL_DICT": {"nuclei": "cp4:mine"}}))
    assert _run_main(root, "1", "--config", str(config))["models"] == {
        "nuclei": "cp4:mine"
    }
