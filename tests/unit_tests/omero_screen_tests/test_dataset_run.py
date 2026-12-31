"""A Dataset run: images as units, their metadata, columns and batches.

The rules are those of the vault note ``metadata_parser_updates`` (Dataset,
Project, Image): Sheet2 keyed by ``Image_ID`` (or one row for every image),
unlisted images skipped, results on the dataset with ``dataset_id`` /
``image_name`` columns, ``--image`` merging like ``--well``, and
``--project`` / ``--screen`` batches that skip runs without metadata.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest
from loguru import logger
from omero_utils.message import (
    ExcelParsingError,
    MetadataValidationError,
    PlateDataError,
    PlateNotFoundError,
)

from omero_screen.backends.base import (
    DATASET,
    PLATE,
    ImageMeta,
    RunInfo,
    UnitInfo,
)
from omero_screen.loops import (
    _add_welldata,
    _well_qc_title,
    expand_runs,
    has_metadata,
    run_loop,
)
from omero_screen.metadata_parser import (
    MetadataParser,
    check_selected_wells,
    parse_image_name,
    sheet_to_metadata,
    validate_well_data,
)
from omero_screen.quality_control import quality_control_fig
from omero_screen.results import build_result_tables
from tests.unit_tests.omero_screen_tests.memory_backend import (
    MemoryBackend,
    make_field,
)

CHANNELS = pd.DataFrame({"Channels": ["DAPI", "Tub"], "Index": [0, 1]})


@pytest.fixture
def warnings() -> Any:
    """Collect the WARNING messages logged during a test."""
    messages: list[str] = []
    handler = logger.add(
        lambda m: messages.append(m.record["message"]), level="WARNING"
    )
    yield messages
    logger.remove(handler)


def _images(*ids: int) -> list[UnitInfo]:
    """A dataset's images: each a unit keyed by its id, itself its field."""
    return [
        UnitInfo(str(i), i, (make_field(i, position=None),), name=f"img{i}")
        for i in ids
    ]


def _dataset(*ids: int, sheet2: pd.DataFrame | None = None) -> MemoryBackend:
    """A dataset (id 5) of images ``ids``, with a sheet if ``sheet2``."""
    store = MemoryBackend(
        units=_images(*ids), run=RunInfo(5, "acq", kind=DATASET)
    )
    if sheet2 is not None:
        store.sheet = {"Sheet1": CHANNELS, "Sheet2": sheet2}
    store.image_meta = ImageMeta(2, 0.6, 0.6)
    return store


# --------------------------------------------------------------------------
# The sheet: Image_ID keys, the one-row shortcut
# --------------------------------------------------------------------------


class TestDatasetSheet:
    def test_image_ids_become_unit_keys(self) -> None:
        """Ids are keys as strings, whether Excel gave ints or floats."""
        sheet2 = pd.DataFrame(
            {
                "Image_ID": [11, 12.0],
                "Image": ["a.tif", "b.tif"],
                "cell_line": ["RPE-1", "RPE-1"],
                "dose": [0, 10],
            }
        )
        _, well_data, empty = sheet_to_metadata(
            {"Sheet1": CHANNELS, "Sheet2": sheet2}, DATASET
        )
        assert well_data["Well"] == ["11", "12"]
        assert "Image" not in well_data, "the name column is for the reader"
        assert "Image_ID" not in well_data
        assert well_data["dose"] == [0, 10]
        assert well_data["group"] == ["11", "12"], "no Group: each image"
        assert empty == []

    def test_one_row_applies_to_every_image(self) -> None:
        sheet2 = pd.DataFrame({"cell_line": ["RPE-1"], "dose": [5]})
        _, well_data, _ = sheet_to_metadata(
            {"Sheet1": CHANNELS, "Sheet2": sheet2}, DATASET, ["1", "2", "3"]
        )
        assert well_data == {
            "Well": ["1", "2", "3"],
            "cell_line": ["RPE-1"] * 3,
            "dose": [5] * 3,
            "group": ["all"] * 3,
        }

    def test_several_rows_need_image_ids(self) -> None:
        sheet2 = pd.DataFrame({"cell_line": ["RPE-1", "U2OS"]})
        with pytest.raises(ExcelParsingError, match="no 'Image_ID' column"):
            sheet_to_metadata(
                {"Sheet1": CHANNELS, "Sheet2": sheet2}, DATASET, ["1", "2"]
            )

    def test_a_plate_sheet_has_no_shortcut(self) -> None:
        """A plate's single row without ``Well`` is an error, as before."""
        sheet2 = pd.DataFrame({"cell_line": ["RPE-1"]})
        with pytest.raises(ExcelParsingError, match="no 'Well' column$"):
            sheet_to_metadata(
                {"Sheet1": CHANNELS, "Sheet2": sheet2}, PLATE, ["A1"]
            )

    def test_empty_images_are_left_out(self) -> None:
        sheet2 = pd.DataFrame(
            {"Image_ID": [1, 2], "cell_line": ["RPE-1", "Empty"]}
        )
        _, well_data, empty = sheet_to_metadata(
            {"Sheet1": CHANNELS, "Sheet2": sheet2}, DATASET
        )
        assert well_data["Well"] == ["1"]
        assert empty == ["2"]


# --------------------------------------------------------------------------
# The sheet: Acquisition / Position rows, matched by image name
# --------------------------------------------------------------------------

#: Two Micro-Manager acquisitions ("coverslips") of three positions each, as
#: OMERO names a multi-position OME-TIFF; plus a 4-well slide of 8 positions.
MM = "261211_omeroscreen_sampledata_{}_1"
NAMES = {
    str(100 + 3 * a + p): f"{MM.format(c)}_MMStack_Pos0.ome.tif "
    f"[{MM.format(c)}_MMStack_Pos{p}]"
    for a, c in enumerate(("02", "03"))
    for p in range(3)
} | {str(200 + p): f"slide_A_Pos{p:02d}.tif" for p in range(8)}


def _acq_sheet(**columns: list[Any]) -> dict[str, pd.DataFrame]:
    n = len(next(iter(columns.values())))
    return {
        "Sheet1": CHANNELS,
        "Sheet2": pd.DataFrame({**columns, "cell_line": ["RPE-1"] * n}),
    }


class TestImageNames:
    @pytest.mark.parametrize(
        ("name", "expected"),
        [
            (
                "x_MMStack_Pos0.ome.tif [exp_02_1_MMStack_Pos1]",
                ("exp_02_1", 1),
            ),
            ("exp_MMStack_Pos12.ome.tif", ("exp", 12)),
            ("slide_A_Pos03.tif", ("slide_A", 3)),
            ("well-Position_4.ome.tiff", ("well", 4)),
            ("tracking_ctrl_1.ome.tif", ("tracking_ctrl_1", None)),
        ],
    )
    def test_acquisition_and_position(self, name, expected) -> None:
        assert parse_image_name(name) == expected


class TestAcquisitionSheet:
    def test_coverslips_are_groups(self) -> None:
        """One row per acquisition: all its positions, one group each."""
        _, wd, _ = sheet_to_metadata(
            _acq_sheet(
                Acquisition=["sampledata_02_1", "sampledata_03_1"],
                Group=["cs1", "cs2"],
                condition=["ctrl", "siCycA"],
            ),
            DATASET,
            list(NAMES),
            NAMES,
        )
        assert wd["Well"] == ["100", "101", "102", "103", "104", "105"]
        assert wd["group"] == ["cs1"] * 3 + ["cs2"] * 3
        assert wd["condition"] == ["ctrl"] * 3 + ["siCycA"] * 3
        assert "Acquisition" not in wd and "Group" not in wd

    def test_positions_split_a_slide_into_wells(self) -> None:
        """A 4-well slide: position ranges of one acquisition, label derived."""
        _, wd, _ = sheet_to_metadata(
            _acq_sheet(
                Acquisition=["slide_A", "slide_A"],
                Position=["0-3", "4,5,6,7"],
                condition=["ctrl", "siCycA"],
            ),
            DATASET,
            list(NAMES),
            NAMES,
        )
        assert wd["Well"] == [str(200 + p) for p in range(8)]
        assert wd["group"] == ["slide_A:0-3"] * 4 + ["slide_A:4,5,6,7"] * 4

    def test_single_position_number(self) -> None:
        _, wd, _ = sheet_to_metadata(
            _acq_sheet(Acquisition=["slide_A"], Position=[2.0]),
            DATASET,
            list(NAMES),
            NAMES,
        )
        assert wd["Well"] == ["202"]

    def test_unmatched_images_are_skipped_with_a_warning(
        self, warnings
    ) -> None:
        _, wd, _ = sheet_to_metadata(
            _acq_sheet(Acquisition=["sampledata_02_1"]),
            DATASET,
            list(NAMES),
            NAMES,
        )
        assert wd["Well"] == ["100", "101", "102"]
        assert "11 image(s) match no Sheet2 row" in warnings[0]

    @pytest.mark.parametrize(
        ("columns", "message"),
        [
            ({"Acquisition": ["nope"]}, "matches no image of the dataset"),
            ({"Acquisition": ["sampledata"]}, "matches several acquisitions"),
            (
                {"Acquisition": ["slide_A"], "Position": ["9"]},
                "matches no image",
            ),
            (
                {
                    "Acquisition": ["slide_A", "slide_A"],
                    "Position": ["0-3", "3"],
                },
                "is matched by Sheet2 rows 2 and 3",
            ),
            (
                {
                    "Acquisition": ["sampledata_02_1", "sampledata_03_1"],
                    "Group": ["x", "x"],
                },
                "have the same Group",
            ),
            (
                {"Acquisition": ["slide_A"], "Position": ["first"]},
                "Invalid Position",
            ),
        ],
    )
    def test_errors(self, columns, message) -> None:
        with pytest.raises(ExcelParsingError, match=message):
            sheet_to_metadata(
                _acq_sheet(**columns), DATASET, list(NAMES), NAMES
            )

    def test_parser_reads_names_from_the_store(self) -> None:
        """MetadataParser hands the image names to the sheet."""
        store = MemoryBackend(
            units=[
                UnitInfo(
                    k, int(k), (make_field(int(k), position=None),), name=n
                )
                for k, n in NAMES.items()
            ],
            run=RunInfo(5, "acq", kind=DATASET),
        )
        store.sheet = _acq_sheet(
            Acquisition=["sampledata_02_1", "sampledata_03_1"],
            condition=["ctrl", "siCycA"],
        )
        store.image_meta = ImageMeta(2, 0.6, 0.6)
        parser = MetadataParser(store, 5)
        parser.manage_metadata()
        assert store.unit_metadata["100"]["group"] == "sampledata_02_1"
        assert store.unit_metadata["105"]["condition"] == "siCycA"
        assert "200" not in store.unit_metadata


class TestDatasetValidation:
    def test_unlisted_images_are_skipped_with_a_warning(
        self, warnings
    ) -> None:
        well_data = {"Well": ["1"], "cell_line": ["RPE-1"]}
        assert validate_well_data(well_data, ["1", "2"], kind=DATASET) == []
        assert any(
            "Images not listed in the metadata are skipped: 2" in m
            for m in warnings
        )

    def test_listed_image_not_in_dataset_is_an_error(self) -> None:
        well_data = {"Well": ["1", "9"], "cell_line": ["RPE-1", "RPE-1"]}
        errors = validate_well_data(well_data, ["1"], kind=DATASET)
        assert errors == ["Extra images in metadata: 9"]

    def test_selected_images_are_checked(self) -> None:
        well_data = {"Well": ["1"], "cell_line": ["RPE-1"]}
        assert check_selected_wells(
            [" 1 ", "1"], ["1", "2"], well_data, 5, DATASET
        ) == ["1"]
        with pytest.raises(
            MetadataValidationError, match="Images not on dataset 5: 9"
        ):
            check_selected_wells(["9"], ["1", "2"], well_data, 5, DATASET)
        with pytest.raises(MetadataValidationError, match="without metadata"):
            check_selected_wells(["2"], ["1", "2"], well_data, 5, DATASET)


# --------------------------------------------------------------------------
# MetadataParser on a dataset
# --------------------------------------------------------------------------


class TestDatasetParser:
    def test_sheet_goes_to_the_images_and_is_removed(self) -> None:
        store = _dataset(
            1,
            2,
            3,
            sheet2=pd.DataFrame(
                {"Image_ID": [1, 3], "cell_line": ["RPE-1", "RPE-1"]}
            ),
        )
        parser = MetadataParser(store, 5)
        parser.manage_metadata()
        assert parser.kind is DATASET
        assert store.run_metadata == {"DAPI": "0", "Tub": "1"}
        assert store.unit_metadata == {
            "1": {"cell_line": "RPE-1", "group": "1"},
            "3": {"cell_line": "RPE-1", "group": "3"},
        }
        assert store.sheet is None
        assert parser.pixel_size == 0.6

    def test_one_row_sheet_annotates_every_image(self) -> None:
        store = _dataset(
            1, 2, sheet2=pd.DataFrame({"cell_line": ["RPE-1"], "dose": [1]})
        )
        MetadataParser(store, 5).manage_metadata()
        assert store.unit_metadata == {
            "1": {"cell_line": "RPE-1", "dose": 1, "group": "all"},
            "2": {"cell_line": "RPE-1", "dose": 1, "group": "all"},
        }

    def test_image_run_reads_annotations(self) -> None:
        store = _dataset(1, 2)
        store.run_metadata = {"DAPI": "0", "Tub": "1"}
        store.unit_metadata = {"1": {"cell_line": "RPE-1"}}
        parser = MetadataParser(store, 5)
        parser.manage_metadata(wells=["1"])
        assert parser.selected_wells == ["1"]
        assert parser.well_conditions("1") == {"cell_line": "RPE-1"}

    def test_image_run_refuses_an_attached_sheet(self) -> None:
        store = _dataset(
            1, sheet2=pd.DataFrame({"Image_ID": [1], "cell_line": ["RPE-1"]})
        )
        with pytest.raises(
            MetadataValidationError,
            match="attached to dataset 5. A --image run",
        ):
            MetadataParser(store, 5).manage_metadata(wells=["1"])

    def test_missing_dataset_is_named(self) -> None:
        class MissingDataset(MemoryBackend):
            kind = DATASET  # as OmeroDatasetBackend declares it

        store = MissingDataset(run=RunInfo(5, "x", kind=DATASET), missing=True)
        with pytest.raises(PlateNotFoundError, match="A dataset with id 5"):
            MetadataParser(store, 5)


def test_run_loop_refuses_stitching_a_dataset() -> None:
    store = _dataset(
        1, sheet2=pd.DataFrame({"Image_ID": [1], "cell_line": ["RPE-1"]})
    )
    with pytest.raises(PlateDataError, match="--stitch needs a plate"):
        run_loop(store, stitch_mode=True)
    assert store.sheet is not None, "refused before any metadata is written"


# --------------------------------------------------------------------------
# Tables: columns, the --image merge, QC
# --------------------------------------------------------------------------


def _rows(image_ids: list[int], value: float) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "experiment": "acq",
            "dataset_id": 5,
            "image_name": [f"img{i}" for i in image_ids],
            "cell_line": "RPE-1",
            "image_id": image_ids,
            "area": value,
        }
    )


def _quality(image_ids: list[int], value: float) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "experiment": "acq",
            "dataset_id": 5,
            "image_name": [f"img{i}" for i in image_ids],
            "image_id": image_ids,
            "channel": "DAPI",
            "intensity_median": value,
        }
    )


def test_image_rerun_replaces_its_rows_by_image_id() -> None:
    tables = build_result_tables(
        _rows([2], 9.0),
        _quality([2], 9.0),
        {"DAPI": "0"},
        {"nucleus": "DAPI"},
        units=["2"],
        old_final=_rows([1, 2, 3], 1.0),
        old_quality=_quality([1, 2, 3], 1.0),
        kind=DATASET,
    )
    assert tables.final.set_index("image_id")["area"].to_dict() == {
        1: 1.0,
        3: 1.0,
        2: 9.0,
    }
    assert tables.quality["image_id"].tolist() == [1, 3, 2]
    assert tables.final_cc is None, "no EdU channel"


def test_quality_figure_groups_by_the_given_column() -> None:
    df = _quality([1, 2], 3.0)
    fig = quality_control_fig(df, "image_name")
    labels = [t.get_text() for t in fig.axes[0].get_xticklabels()]
    assert labels == ["img1", "img2"]
    assert "image_name" in df, "the caller's table is left as it was"


def test_unit_qc_figures_go_on_the_images() -> None:
    store = _dataset(1, 2)
    df = pd.concat([_rows([1] * 150, 1.0), _rows([2] * 10, 1.0)])
    with patch(
        "omero_screen_plots.well_qc_plot", return_value=MagicMock()
    ) as plot:
        _add_welldata(store, store.units(), df, DATASET)
    plotted = plot.call_args.kwargs["df"]
    assert plotted["plate_id"].unique().tolist() == [5], (
        "the plot's repeat column is filled from dataset_id"
    )
    assert plot.call_args.kwargs["title"].startswith("img1 (")
    assert store.names(store.units(["1"])[0]) == {"1.png"}
    assert store.names(store.units(["2"])[0]) == set(), "too few cells"


def test_qc_title_skips_the_dataset_identity_columns() -> None:
    df = _rows([1, 1], 1.0).assign(area=[1.0, 2.0])
    assert _well_qc_title("img1", df, DATASET) == (
        "img1 (cell_line=RPE-1) — 2 cells"
    )


# --------------------------------------------------------------------------
# Batches: --screen and --project
# --------------------------------------------------------------------------


def test_has_metadata() -> None:
    store = _dataset(1)
    assert not has_metadata(store)
    store.run_metadata = {"DAPI": "0"}
    assert has_metadata(store)
    store.run_metadata = {}
    store.sheet = {"Sheet1": CHANNELS}
    assert has_metadata(store)


def _container(*children: tuple[int, str]) -> MagicMock:
    obj = MagicMock()
    kids = []
    for child_id, name in children:
        kid = MagicMock()
        kid.getId.return_value = child_id
        kid.getName.return_value = name
        kids.append(kid)
    obj.listChildren.return_value = kids
    return obj


@pytest.mark.parametrize("id_type", ["plate", "dataset"])
def test_plates_and_datasets_are_runs_themselves(id_type) -> None:
    assert expand_runs(MagicMock(), id_type, [3, 1]) == [
        (id_type.capitalize(), 3),
        (id_type.capitalize(), 1),
    ]


@pytest.mark.parametrize(
    ("id_type", "container", "child"),
    [("screen", "Screen", "Plate"), ("project", "Project", "Dataset")],
)
def test_batches_run_annotated_children_in_id_order(
    id_type, container, child, warnings
) -> None:
    conn = MagicMock()
    conn.getObject.return_value = _container((9, "c"), (4, "a"), (6, "b"))
    with patch(
        "omero_screen.loops.has_metadata",
        side_effect=lambda backend: backend.plate_id != 6,
    ):
        runs = expand_runs(conn, id_type, [2])
    conn.getObject.assert_called_once_with(container, 2)
    assert runs == [(child, 4), (child, 9)]
    assert any(
        f"{child} 6 (b) of {container.lower()} 2 has no metadata" in m
        for m in warnings
    )


def test_project_children_are_checked_as_datasets() -> None:
    from omero_screen.backends.omero import OmeroDatasetBackend

    conn = MagicMock()
    conn.getObject.return_value = _container((4, "a"))
    seen: list[type] = []
    with patch(
        "omero_screen.loops.has_metadata",
        side_effect=lambda backend: seen.append(type(backend)) or True,
    ):
        expand_runs(conn, "project", [2])
    assert seen == [OmeroDatasetBackend]


def test_missing_container_is_an_error() -> None:
    conn = MagicMock()
    conn.getObject.return_value = None
    with pytest.raises(PlateNotFoundError, match="Project 2 not found"):
        expand_runs(conn, "project", [2])


def test_few_images_warn_about_the_flatfield(warnings) -> None:
    from omero_screen.flatfield_corr import random_fields

    assert len(random_fields(_dataset(1, 2, 3))) == 3
    assert any(
        "Only 3 images to estimate the flatfield" in m for m in warnings
    )


def test_single_field_unit_is_its_own_canvas() -> None:
    """A Dataset image (one field, no stage position) needs no calibration."""
    from omero_screen.backends.base import UnitInfo
    from omero_screen.loops import _field_offsets

    from .memory_backend import make_field

    unit = UnitInfo("9531", 9531, (make_field(9531, position=None),))
    offsets = _field_offsets(unit, MagicMock(pixel_size=0.6))
    assert offsets.tolist() == [[0, 0]]
