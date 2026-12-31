"""omero_screen_track stays free of the GUI, the plugin and the pipeline (#75)."""

import ast
import subprocess
import sys
from pathlib import Path

import omero_screen_track

BLOCKED = (
    "napari",
    "qtpy",
    "PyQt5",
    "PyQt6",
    "PySide2",
    "PySide6",
    "pyqtgraph",
    "omero_screen_napari",
    "omero_screen",
)

_IMPORT_ALL = """
import importlib, pkgutil, sys

blocked = set(sys.argv[1:])

class Block:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in blocked:
            raise ImportError(f"blocked import: {name}")
        return None

sys.meta_path.insert(0, Block())
import omero_screen_track

for info in pkgutil.walk_packages(
    omero_screen_track.__path__, "omero_screen_track."
):
    importlib.import_module(info.name)
    print(info.name)
"""


def test_every_module_imports_with_gui_and_pipeline_blocked() -> None:
    """A fresh process imports each module; cellview is not needed either."""
    proc = subprocess.run(
        [sys.executable, "-c", _IMPORT_ALL, *BLOCKED, "cellview"],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "omero_screen_track.track_view_model" in proc.stdout.split()


def test_no_blocked_import_inside_functions() -> None:
    """Imports inside functions and ``TYPE_CHECKING`` blocks count too."""
    found = []
    for path in Path(omero_screen_track.__file__).parent.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            else:
                continue
            found += [
                f"{path.name}:{node.lineno} {n}"
                for n in names
                if n.split(".")[0] in BLOCKED
            ]
    assert found == []
