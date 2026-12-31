"""Provenance record written on each processed plate (#29)."""

from types import SimpleNamespace

import pytest

from omero_screen import default_config
from omero_screen.backends.base import UnitInfo
from omero_screen.provenance import record_provenance, run_provenance
from tests.unit_tests.omero_screen_tests.memory_backend import MemoryBackend


@pytest.fixture
def metadata() -> SimpleNamespace:
    """Plate metadata with two cell lines at 10x."""
    return SimpleNamespace(
        well_data={"cell_line": ["RPE-1", "RPE-1", "HeLa"]}, pixel_size=1.2
    )


def test_record_names_versions_models_and_stitching(metadata, monkeypatch):
    """Versions, the models per cell line, stitching and settings are recorded."""
    monkeypatch.setattr(default_config, "MODEL_DICT", {})
    monkeypatch.setattr(default_config, "MODEL_OVERRIDE", "cp3:cyto3")
    monkeypatch.setenv("OMERO_SCREEN_INFERENCE_MODEL", "micronuclei")
    record = run_provenance(metadata, stitch_mode=True)
    assert record["version omero-screen"] not in ("", "not installed")
    assert record["nucleus model"] == "cp3:cyto3"
    assert (
        record["cell model RPE-1"] == record["cell model HeLa"] == "cp3:cyto3"
    )
    assert "overlap_x" in record["stitch parameters"]
    assert record["mode"] == "stitched"
    assert record["OMERO_SCREEN_INFERENCE_MODEL"] == "micronuclei"
    assert "PASSWORD" not in " ".join(record)


def test_record_replaces_the_previous_record(metadata):
    """A new record replaces the previous one on the plate.

    How the replacement is stored on OMERO (delete, then add the map
    annotation) is tested in test_omero_backend.py.
    """
    store = MemoryBackend([UnitInfo("A1", 1)])
    store.provenance[None] = {"version omero-screen": "0.9", "old": "x"}
    record_provenance(store, {"version omero-screen": "1.0"})
    assert store.read_provenance(None) == {"version omero-screen": "1.0"}
    assert store.read_provenance(UnitInfo("A1", 1)) == {}
