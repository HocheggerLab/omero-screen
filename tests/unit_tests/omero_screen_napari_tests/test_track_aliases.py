"""Old napari import paths of the moved track logic keep working (#75)."""

import importlib
import sys

import pytest


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("omero_screen_napari.review_queue", "omero_screen_track.queue_file"),
        (
            "omero_screen_napari.review.track_view_model",
            "omero_screen_track.track_view_model",
        ),
    ],
)
def test_alias_returns_the_same_module(
    old: str, new: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Old and new paths give one module object, so patches reach both."""
    monkeypatch.delitem(sys.modules, old, raising=False)
    with pytest.warns(DeprecationWarning, match=new):
        module = importlib.import_module(old)
    assert module is importlib.import_module(new)
    parent, _, name = old.rpartition(".")
    assert getattr(importlib.import_module(parent), name) is module


def test_cells_reexports_the_cell_source() -> None:
    """``review.cells`` keeps the names that moved beside ``render_cell``."""
    from omero_screen_napari.review import cells
    from omero_screen_track import cell_source

    for name in ("CellSource", "default_db_path", "parse_anchor"):
        assert getattr(cells, name) is getattr(cell_source, name)
