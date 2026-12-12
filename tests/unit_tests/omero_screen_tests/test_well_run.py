"""``omero-screen <plate> --well A1 …``: run some wells, merge into the plate.

OMERO is faked in memory (the memory backend for the metadata checks and
the pipeline's reads and writes, a fake plate for the download of the
plate's results). Covered: the well checks of the metadata parser,
the merge of the wells' rows into the plate's tables, the version warning,
provenance on the wells, galleries kept off the plate, and scoped mask
deletion.
"""

from unittest.mock import MagicMock, patch

import pandas as pd
import pytest
from omero.gateway import FileAnnotationWrapper
from omero_utils.attachments import get_file_attachment_by_name
from omero_utils.message import MetadataValidationError

from omero_screen.backends.base import UnitInfo
from omero_screen.loops import _download_plate_results, _save_results
from omero_screen.metadata_parser import (
    MetadataParser,
    check_selected_wells,
    normalise_well_position,
)
from omero_screen.provenance import (
    record_provenance,
    warn_if_results_from_other_version,
)
from tests.unit_tests.omero_screen_tests.memory_backend import (
    MemoryBackend,
    make_units,
)

# --------------------------------------------------------------------------
# Fakes
# --------------------------------------------------------------------------


def _file_ann(name: str, ann_id: int = 1) -> MagicMock:
    ann = MagicMock(spec=FileAnnotationWrapper)
    ann.getFile.return_value.getName.return_value = name
    ann.getId.return_value = ann_id
    ann._obj = ann
    ann.getParentLinks.return_value = []
    return ann


class _Well:
    OMERO_CLASS = "Well"

    def __init__(self, pos: str) -> None:
        self.pos = pos

    def getWellPos(self) -> str:  # noqa: N802 (OMERO API)
        return self.pos


class _Plate:
    OMERO_CLASS = "Plate"

    def __init__(self, wells: list[str], files: list[str] = ()) -> None:
        self.wells = [_Well(w) for w in wells]
        self.annotations = [_file_ann(n, i) for i, n in enumerate(files)]

    def listChildren(self) -> list[_Well]:  # noqa: N802 (OMERO API)
        return list(self.wells)

    def listAnnotations(self) -> list[MagicMock]:  # noqa: N802 (OMERO API)
        return list(self.annotations)

    def getId(self) -> int:  # noqa: N802 (OMERO API)
        return 1

    def names(self) -> set[str]:
        return {a.getFile().getName() for a in self.annotations}


# --------------------------------------------------------------------------
# Metadata checks
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("given", "expected"),
    [
        ("A1", "A1"),
        ("a1", "A1"),
        ("A01", "A1"),
        (" b12 ", "B12"),
        ("A10", "A10"),
    ],
)
def test_well_positions_are_normalised(given: str, expected: str) -> None:
    assert normalise_well_position(given) == expected


def _well_data(annotated: list[str]) -> dict[str, list[str]]:
    """Well metadata listing the ``annotated`` wells."""
    return {"Well": annotated, "cell_line": ["RPE1"] * len(annotated)}


def test_selected_wells_are_normalised_and_deduplicated() -> None:
    """The selection is normalised (a01 -> A1), order kept, duplicates dropped."""
    wells = ["A1", "A2", "B1"]
    assert check_selected_wells(
        ["b1", "A01", "A1"], wells, _well_data(wells), 1
    ) == ["B1", "A1"]


def test_well_not_on_plate_is_an_error() -> None:
    """A well that is not on the plate is named in the error."""
    wells = ["A1", "A2"]
    with pytest.raises(MetadataValidationError, match="not on plate 1: H12"):
        check_selected_wells(["A1", "H12"], wells, _well_data(wells), 1)


def test_well_without_metadata_is_an_error() -> None:
    """Unannotated and Empty wells are both absent from well_data."""
    with pytest.raises(MetadataValidationError, match="without metadata.*A2"):
        check_selected_wells(["A2"], ["A1", "A2"], _well_data(["A1"]), 1)


def test_excel_file_stops_a_well_run() -> None:
    """The sheet would rewrite the whole plate, so a --well run refuses it."""
    backend = MemoryBackend(make_units("A1"))
    sheet = {
        "Sheet1": pd.DataFrame({"Channels": ["DAPI"], "Index": [0]}),
        "Sheet2": pd.DataFrame({"Well": ["A1"], "cell_line": ["HeLa"]}),
    }
    backend.sheet = sheet
    backend.run_metadata = {"DAPI": "0"}
    backend.unit_metadata = {"A1": {"cell_line": "RPE1"}}
    parser = MetadataParser(backend, 1)
    with pytest.raises(MetadataValidationError, match="Excel metadata file"):
        parser.manage_metadata(wells=["A1"])
    # Nothing was parsed or written, and the sheet is still attached
    assert parser.channel_data == {}
    assert parser.well_data == {}
    assert backend.run_metadata == {"DAPI": "0"}
    assert backend.unit_metadata == {"A1": {"cell_line": "RPE1"}}
    assert backend.sheet is sheet


# --------------------------------------------------------------------------
# Downloading the plate's results (the merge itself: test_results.py)
# --------------------------------------------------------------------------


def test_download_reads_the_plates_tables_by_exact_name() -> None:
    store = MemoryBackend()
    plate = store.files.setdefault(None, {})
    for name in ("sample_final_data.csv", "final_data.csv", "quality_ctr.csv"):
        plate[name] = pd.DataFrame({"name": [name]})
    with patch(
        "omero_screen.provenance.warn_if_results_from_other_version"
    ) as warn:
        final, quality = _download_plate_results(store, 1, ["A1"])
    assert final is not None and quality is not None
    assert final["name"].tolist() == ["final_data.csv"]
    assert quality["name"].tolist() == ["quality_ctr.csv"]
    warn.assert_called_once_with(store, 1, "plate")


def test_download_without_plate_results_is_none() -> None:
    store = MemoryBackend()
    store.files.setdefault(None, {})["protocol.pdf"] = b"pdf"
    with patch(
        "omero_screen.provenance.warn_if_results_from_other_version"
    ) as warn:
        assert _download_plate_results(store, 1, ["A1"]) == (None, None)
    warn.assert_not_called()


def test_exact_name_lookup_prefers_the_newest() -> None:
    plate = _Plate(
        [], files=["final_data.csv", "x_final_data.csv", "final_data.csv"]
    )
    ann = get_file_attachment_by_name(plate, "final_data.csv")
    assert ann is not None and ann.getId() == 2
    assert get_file_attachment_by_name(plate, "data.csv") is None


# --------------------------------------------------------------------------
# Version warning and provenance
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("previous", "expected"),
    [
        ("0.10.7", "an older pipeline version (omero-screen 0.10.7)"),
        ("0.10.99", "a newer pipeline version (omero-screen 0.10.99)"),
        (None, "no provenance record"),
    ],
)
def test_results_from_another_version_warn(
    previous: str | None, expected: str, caplog
) -> None:
    store = MemoryBackend()
    if previous is not None:
        store.provenance[None] = {"version omero-screen": previous}
    # A well's record must not be mistaken for the plate's.
    store.provenance["A1"] = {"version omero-screen": "0.10.9"}
    with patch("omero_screen.provenance._version", return_value="0.10.9"):
        warn_if_results_from_other_version(store, 1)
    assert expected in caplog.text


def test_results_from_the_same_version_do_not_warn(caplog) -> None:
    store = MemoryBackend()
    store.provenance[None] = {"version omero-screen": "0.10.9"}
    with patch("omero_screen.provenance._version", return_value="0.10.9"):
        warn_if_results_from_other_version(store, 1)
    assert "pipeline version" not in caplog.text


def test_well_run_records_provenance_on_the_wells_only() -> None:
    units = [UnitInfo(pos, i) for i, pos in enumerate(["A1", "A2", "B1"])]
    store = MemoryBackend(units)
    store.provenance[None] = {"v": "0"}
    record_provenance(store, {"v": "1"}, units=store.units(["A1", "B1"]))
    assert store.provenance == {
        None: {"v": "0"},  # the plate keeps its last full run's record
        "A1": {"v": "1"},
        "B1": {"v": "1"},
    }


# --------------------------------------------------------------------------
# Saving: the plate's galleries are left alone
# --------------------------------------------------------------------------


def test_well_run_leaves_the_plate_galleries() -> None:
    store = MemoryBackend()
    plate = store.files.setdefault(None, {})
    plate["final_data.csv"] = pd.DataFrame()
    plate["inference_mitotic.png"] = "plate gallery"

    with patch(
        "omero_screen.loops.quality_control_fig", return_value=MagicMock()
    ):
        _save_results(
            store,
            pd.DataFrame({"a": [1]}),
            None,
            pd.DataFrame({"a": [1]}),
            {"other": MagicMock()},
            galleries_on_plate=False,
        )
    assert store.names() == {
        "final_data.csv",
        "quality_ctr.csv",
        "quality_ctr.png",
        "inference_mitotic.png",
    }
    assert plate["inference_mitotic.png"] == "plate gallery"


# --------------------------------------------------------------------------
# Scoped mask deletion
# --------------------------------------------------------------------------


def test_delete_masks_only_of_the_given_images() -> None:
    from omero_utils.images import delete_masks

    masks = []
    for name in (
        "11_segmentation",
        "12_stitched_segmentation",
        "13_segmentation",
        "flatfield",
    ):
        child = MagicMock()
        child.getName.return_value = name
        child._obj = name
        masks.append(child)
    conn = MagicMock()
    conn.getObject.return_value.listChildren.return_value = masks
    with patch("omero_utils.images.delete_map_annotation"):
        delete_masks(conn, 7, image_ids={11, 12})
    deleted = [c.args[0] for c in conn.deleteObject.call_args_list]
    assert deleted == ["11_segmentation", "12_stitched_segmentation"]


def test_well_galleries_are_replaced_and_removed_without_inference() -> None:
    from omero_screen.loops import _attach_well_galleries

    unit = UnitInfo("A1", 1)
    store = MemoryBackend([unit])
    well = store.files.setdefault("A1", {})
    for name in ("inference_old.png", "A1.png", "canvas.csv"):
        well[name] = name
    _attach_well_galleries(store, unit, {"m_normal": MagicMock()})
    assert store.names(unit) == {
        "inference_m_normal.png",
        "A1.png",
        "canvas.csv",
    }
    _attach_well_galleries(store, unit, None)
    assert store.names(unit) == {"A1.png", "canvas.csv"}
    # The plate is untouched
    assert store.names() == set()
