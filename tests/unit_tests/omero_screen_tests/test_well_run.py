"""``omero-screen <plate> --well A1 …``: run some wells, merge into the plate.

OMERO is faked in memory. Covered: the well checks of the metadata parser,
the merge of the wells' rows into the plate's tables, the version warning,
provenance on the wells, galleries kept off the plate, and scoped mask
deletion.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest
from omero.gateway import FileAnnotationWrapper
from omero_utils.attachments import get_file_attachment_by_name
from omero_utils.message import MetadataValidationError

from omero_screen.constants import OmeroScreenNS
from omero_screen.loops import _download_plate_results, _save_results
from omero_screen.metadata_parser import (
    MetadataParser,
    normalise_well_position,
)
from omero_screen.provenance import (
    record_provenance,
    warn_if_results_from_other_version,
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


class _Parser(MetadataParser):
    """A parser over a fake plate, skipping the OMERO lookups of __init__."""

    def __init__(self, plate_wells: list[str], annotated: list[str]) -> None:
        self.plate_id = 1
        self.plate = _Plate(plate_wells)
        self.well_data = {
            "Well": annotated,
            "cell_line": ["RPE1"] * len(annotated),
        }
        self._empty_well_positions = []
        self.selected_wells = None

    def _get_plate(self):  # type: ignore[override]
        return self.plate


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


def test_selected_wells_are_normalised_and_deduplicated() -> None:
    parser = _Parser(["A1", "A2", "B1"], annotated=["A1", "A2", "B1"])
    assert parser._check_selected_wells(["b1", "A01", "A1"]) == ["B1", "A1"]


def test_well_not_on_plate_is_an_error() -> None:
    parser = _Parser(["A1", "A2"], annotated=["A1", "A2"])
    with pytest.raises(MetadataValidationError, match="not on plate 1: H12"):
        parser._check_selected_wells(["A1", "H12"])


def test_well_without_metadata_is_an_error() -> None:
    """Unannotated and Empty wells are both absent from well_data."""
    parser = _Parser(["A1", "A2"], annotated=["A1"])
    with pytest.raises(MetadataValidationError, match="without metadata.*A2"):
        parser._check_selected_wells(["A2"])


def test_excel_file_stops_a_well_run() -> None:
    """The sheet would rewrite the whole plate, so a --well run refuses it."""
    parser = _Parser(["A1"], annotated=["A1"])
    with (
        patch.object(_Parser, "_check_excel_file", return_value=MagicMock()),
        patch.object(_Parser, "_parse_metadata") as parse,
        pytest.raises(MetadataValidationError, match="Excel metadata file"),
    ):
        parser.manage_metadata(wells=["A1"])
    parse.assert_not_called()


# --------------------------------------------------------------------------
# Downloading the plate's results (the merge itself: test_results.py)
# --------------------------------------------------------------------------


def test_download_reads_the_plates_tables_by_exact_name() -> None:
    plate = _Plate(
        ["A1", "A2"],
        files=["sample_final_data.csv", "final_data.csv", "quality_ctr.csv"],
    )
    conn = MagicMock()
    conn.getObject.return_value = plate
    with (
        patch(
            "omero_screen.loops.parse_csv_data",
            side_effect=lambda ann: ann.getFile().getName(),
        ),
        patch(
            "omero_screen.provenance.warn_if_results_from_other_version"
        ) as warn,
    ):
        got = _download_plate_results(conn, 1, ["A1"])
    assert got == ("final_data.csv", "quality_ctr.csv")
    warn.assert_called_once_with(conn, 1)


def test_download_without_plate_results_is_none() -> None:
    conn = MagicMock()
    conn.getObject.return_value = _Plate(["A1"], files=["protocol.pdf"])
    with patch(
        "omero_screen.provenance.warn_if_results_from_other_version"
    ) as warn:
        assert _download_plate_results(conn, 1, ["A1"]) == (None, None)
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
    annotations = (
        {} if previous is None else {"version omero-screen": previous}
    )
    with (
        patch("omero_screen.provenance._version", return_value="0.10.9"),
        patch(
            "omero_utils.map_anns.parse_annotations", return_value=annotations
        ),
    ):
        warn_if_results_from_other_version(MagicMock(), 1)
    assert expected in caplog.text


def test_results_from_the_same_version_do_not_warn(caplog) -> None:
    with (
        patch("omero_screen.provenance._version", return_value="0.10.9"),
        patch(
            "omero_utils.map_anns.parse_annotations",
            return_value={"version omero-screen": "0.10.9"},
        ),
    ):
        warn_if_results_from_other_version(MagicMock(), 1)
    assert "pipeline version" not in caplog.text


def test_well_run_records_provenance_on_the_wells_only() -> None:
    plate = _Plate(["A1", "A2", "B1"])
    conn = MagicMock()
    conn.getObject.return_value = plate
    with (
        patch("omero_utils.map_anns.delete_map_annotations"),
        patch("omero_utils.map_anns.add_map_annotations") as add,
    ):
        record_provenance(conn, 1, {"v": "1"}, well_positions=["A1", "B1"])
    targets = [c.args[1] for c in add.call_args_list]
    assert [t.getWellPos() for t in targets] == ["A1", "B1"]
    assert all(
        c.kwargs["ns"] == OmeroScreenNS.PROVENANCE for c in add.call_args_list
    )


# --------------------------------------------------------------------------
# Saving: the plate's galleries are left alone
# --------------------------------------------------------------------------


def test_well_run_leaves_the_plate_galleries() -> None:
    plate = _Plate([], files=["final_data.csv", "inference_mitotic.png"])
    conn = MagicMock()
    conn.getObject.return_value = plate
    conn.deleteObject.side_effect = plate.annotations.remove

    with (
        patch(
            "omero_screen.loops.attach_data",
            lambda c, d, o, t, **kw: o.annotations.append(
                _file_ann(f"{t}.csv")
            ),
        ),
        patch(
            "omero_screen.loops.attach_figure",
            lambda c, f, o, t: o.annotations.append(_file_ann(f"{t}.png")),
        ),
        patch("omero_screen.loops.quality_control_fig", return_value=None),
    ):
        _save_results(
            conn,
            pd.DataFrame({"a": [1]}),
            None,
            pd.DataFrame({"a": [1]}),
            {"other": MagicMock()},
            SimpleNamespace(plate_id=1),
            galleries_on_plate=False,
        )
    assert plate.names() == {
        "final_data.csv",
        "quality_ctr.csv",
        "quality_ctr.png",
        "inference_mitotic.png",
    }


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

    well = _Plate([], files=["inference_old.png", "A1.png", "canvas.csv"])
    conn = MagicMock()
    conn.deleteObject.side_effect = well.annotations.remove
    with patch(
        "omero_screen.loops.attach_figure",
        lambda c, f, o, t: o.annotations.append(_file_ann(f"{t}.png")),
    ):
        _attach_well_galleries(conn, well, {"m_normal": MagicMock()})
        assert well.names() == {
            "inference_m_normal.png",
            "A1.png",
            "canvas.csv",
        }
        _attach_well_galleries(conn, well, None)
    assert well.names() == {"A1.png", "canvas.csv"}
