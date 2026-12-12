"""Tests for omero_screen.metadata_parser.

Three groups:

- Live-OMERO tests (``omero_conn``/``base_plate`` fixtures): the OMERO
  backend's metadata reads, fed through the pure functions.
- The pure validation functions, on hand-written ``channel_data`` and
  ``well_data``.
- :class:`MetadataParser` end to end on the in-memory backend (no OMERO).
"""

from unittest.mock import MagicMock

import pandas as pd
import pytest

from omero_screen.backends.base import ImageMeta, RunInfo
from omero_screen.backends.omero import OmeroBackend
from omero_screen.metadata_parser import (
    ChannelAnnotationError,
    ExcelParsingError,
    MetadataParser,
    MetadataValidationError,
    PlateNotFoundError,
    annotations_to_well_data,
    pixel_size_from,
    sheet_to_metadata,
    validate_channel_data,
    validate_metadata_structure,
    validate_well_data,
    well_conditions,
)
from tests.unit_tests.omero_screen_tests.memory_backend import (
    MemoryBackend,
    make_units,
)

# --------------------Live OMERO: plate lookup and metadata reads--------------------


def test_plate_validation_failure(omero_conn):
    """Test that plate validation raises an exception when the plate doesn't exist."""
    with pytest.raises(PlateNotFoundError) as exc_info:
        MetadataParser(omero_conn, 5000)
    assert str(exc_info.value) == "A plate with id 5000 was not found!"


def test_plate_validation_success(base_plate):
    """Test that plate validation works correctly when the plate exists."""
    plate_id = base_plate.getId()
    conn = base_plate._conn

    # Act - creating the parser should validate the plate
    parser = MetadataParser(conn, plate_id)

    assert parser.plate_id == plate_id, "Plate ID should match the input ID"


def test_excel_file_check_no_excel(base_plate):
    """Test that None is returned when no Excel file is present."""
    backend = OmeroBackend(base_plate._conn, base_plate.getId())
    assert backend.load_metadata_sheet() is None


def test_excel_file_check_success(base_plate, attach_excel):
    """Test successful Excel file check with single file."""
    sheet = pd.DataFrame({"A": [1, 2], "B": [3, 4]})
    attach_excel(base_plate, {"Sheet1": sheet})
    backend = OmeroBackend(base_plate._conn, base_plate.getId())
    loaded = backend.load_metadata_sheet()
    assert loaded is not None
    assert list(loaded) == ["Sheet1"]
    pd.testing.assert_frame_equal(loaded["Sheet1"], sheet)


def test_load_data_from_excel(base_plate, attach_excel, standard_excel_data):
    """Test successful loading of data from Excel file."""
    attach_excel(base_plate, standard_excel_data)
    backend = OmeroBackend(base_plate._conn, base_plate.getId())
    sheet = backend.load_metadata_sheet()
    assert sheet is not None, "Excel file should be found"
    channel_data, well_data, empty_wells = sheet_to_metadata(sheet)
    assert list(channel_data.keys()) == ["DAPI", "Tub", "EdU"]
    assert list(channel_data.values()) == ["0", "1", "2"]
    assert well_data["Well"] == ["C2", "C5"]
    assert well_data["cell_line"] == ["RPE-1", "RPE-1"]
    assert well_data["condition"] == ["Ctr", "Cdk4"]
    assert empty_wells == []


def test_load_data_from_excel_failure(base_plate, attach_excel):
    """Test that an error is raised when Excel file has invalid format."""
    attach_excel(
        base_plate, {"Sheet1": pd.DataFrame({"A": [1, 2], "B": [3, 4]})}
    )
    backend = OmeroBackend(base_plate._conn, base_plate.getId())
    sheet = backend.load_metadata_sheet()
    assert sheet is not None, "Excel file should be found"
    with pytest.raises(ExcelParsingError) as exc_info:
        sheet_to_metadata(sheet)
    assert (
        str(exc_info.value)
        == "Invalid excel file format - expected Sheet1 and Sheet2"
    )


def test_excel_file_check_multiple_files(base_plate, attach_excel):
    """Test that error is raised when multiple Excel files are present."""
    attach_excel(base_plate, {"Sheet1": pd.DataFrame({"A": [1, 2]})})
    attach_excel(base_plate, {"Sheet1": pd.DataFrame({"B": [3, 4]})})
    backend = OmeroBackend(base_plate._conn, base_plate.getId())

    with pytest.raises(ExcelParsingError) as exc_info:
        backend.load_metadata_sheet()
    assert str(exc_info.value) == "Multiple Excel files found on plate"


def test_parse_channel_annotations_no_annotations(base_plate):
    """Test that appropriate error is raised when no channel annotations exist."""
    plate_id = base_plate.getId()
    conn = base_plate._conn
    assert OmeroBackend(conn, plate_id).read_run_metadata() == {}

    parser = MetadataParser(conn, plate_id)
    with pytest.raises(
        ChannelAnnotationError, match="No channel annotations found on plate"
    ):
        parser.manage_metadata()


def test_parse_channel_annotations_success(base_plate_with_annotations):
    """Test that channel annotations are correctly parsed."""
    plate = base_plate_with_annotations
    channel_data = OmeroBackend(plate._conn, plate.getId()).read_run_metadata()

    expected_channels = {"DAPI": "0", "Tub": "1", "EdU": "2"}
    assert channel_data == expected_channels, (
        f"Expected channel data {expected_channels}, got {channel_data}"
    )


def test_parse_well_annotations_success(base_plate_with_annotations):
    """Test that well annotations are correctly parsed."""
    plate = base_plate_with_annotations
    backend = OmeroBackend(plate._conn, plate.getId())
    well_data, _ = annotations_to_well_data(backend.read_unit_metadata())

    # Get indices that would sort the wells alphabetically
    sort_indices = sorted(
        range(len(well_data["Well"])), key=lambda k: well_data["Well"][k]
    )

    # Sort all lists in well_data based on Well order
    sorted_well_data = {
        key: [values[i] for i in sort_indices]
        for key, values in well_data.items()
    }

    assert sorted_well_data["Well"] == ["C2", "C5"]
    assert sorted_well_data["cell_line"] == ["RPE-1", "RPE-1"]
    assert sorted_well_data["condition"] == ["Ctr", "Cdk4"]


def test_parse_well_annotations_all_empty(base_plate):
    """Wells with no annotations are treated as Empty wells (skipped).

    This matches the parser's behaviour for ``cell_line == 'Empty'``.
    Empty wells deliberately have no annotations written when a sheet is
    applied, so an unannotated well is listed as empty, not an error.
    """
    for well in base_plate.listChildren():
        for ann in well.listAnnotations():
            base_plate._conn.deleteObject(ann._obj)

    for ann in base_plate.listAnnotations():
        base_plate._conn.deleteObject(ann._obj)
    backend = OmeroBackend(base_plate._conn, base_plate.getId())

    well_data, empty_wells = annotations_to_well_data(
        backend.read_unit_metadata()
    )
    # All wells classified Empty → no non-empty wells contributed
    assert well_data == {"Well": []}
    assert {"C2", "C5"}.issubset(set(empty_wells))


# --------------------TEST Validate Metadata Structure--------------------


def test_validate_metadata_structure_success():
    """Test that valid metadata structure passes validation."""
    errors = validate_metadata_structure(
        {"DAPI": "0", "GFP": "1"},
        {"Well": ["A1", "A2"], "condition": ["ctrl", "treat"]},
    )
    assert not errors, "No errors should be found for valid metadata"


def test_validate_metadata_structure_missing_channel_data():
    """Test that missing channel data raises an error."""
    errors = validate_metadata_structure({}, {"Well": ["A1", "A2"]})
    assert len(errors) == 1
    assert errors[0] == "No channel data found"


def test_validate_metadata_structure_missing_well_data():
    """Test that missing well data raises an error."""
    errors = validate_metadata_structure({"DAPI": "0", "GFP": "1"}, {})
    assert len(errors) == 1
    assert errors[0] == "No well data found"


def test_validate_metadata_structure_invalid_channel_keys():
    """Test that non-string channel keys raise an error."""
    errors = validate_metadata_structure(
        {1: "0", "GFP": "1"},  # ty: ignore[invalid-argument-type]
        {"Well": ["A1"]},
    )
    assert len(errors) == 1
    assert errors[0] == "Channel data must be a dictionary with string keys"


def test_validate_metadata_structure_invalid_channel_values():
    """Test that non-string channel values raise an error."""
    errors = validate_metadata_structure(
        {"DAPI": 0, "GFP": "1"},  # 0 is an int, not a string
        {"Well": ["A1"]},
    )
    assert len(errors) == 1
    assert errors[0] == "Channel data must be a dictionary with string values"


def test_validate_metadata_structure_multiple_errors():
    """Test that multiple validation errors are collected."""
    errors = validate_metadata_structure(
        {1: 0},  # ty: ignore[invalid-argument-type] # Invalid key and value
        {"Well": "A1"},  # Not a list
    )
    assert len(errors) == 2  # Invalid key and invalid value
    assert "Channel data must be a dictionary with string keys" in errors
    assert "Channel data must be a dictionary with string values" in errors


# --------------------TEST Validate Channel Data--------------------


def test_validate_channel_data_with_dapi():
    """Test that DAPI channel passes validation and remains unchanged."""
    channel_data = {"DAPI": "0", "GFP": "1"}
    _, errors = validate_channel_data(channel_data)
    assert not errors
    assert channel_data == {"DAPI": "0", "GFP": "1"}


def test_validate_channel_data_hoechst_preserved():
    """Hoechst is preserved verbatim; role resolver tags it as nucleus."""
    channel_data = {"Hoechst": 0, "GFP": 1}
    channel_roles, _ = validate_channel_data(channel_data)
    assert channel_data == {"Hoechst": 0, "GFP": 1}
    assert channel_roles == {"nucleus": "Hoechst"}


def test_validate_channel_data_dna_preserved():
    """DNA is preserved verbatim; role resolver tags it as nucleus."""
    channel_data = {"DNA": 0, "GFP": 1}
    channel_roles, _ = validate_channel_data(channel_data)
    assert channel_data == {"DNA": 0, "GFP": 1}
    assert channel_roles == {"nucleus": "DNA"}


def test_validate_channel_data_h2b_rfp_preserved():
    """H2B_RFP is recognised as a nucleus alias and preserved verbatim."""
    channel_data = {"H2B_RFP": 0, "GFP": 1}
    channel_roles, _ = validate_channel_data(channel_data)
    assert channel_data == {"H2B_RFP": 0, "GFP": 1}
    assert channel_roles == {"nucleus": "H2B_RFP"}


def test_validate_channel_data_case_insensitive():
    """Nucleus channel detection is case-insensitive — name preserved verbatim."""
    channel_data = {"dapi": 0, "GFP": 1}
    channel_roles, _ = validate_channel_data(channel_data)
    assert channel_data == {"dapi": 0, "GFP": 1}
    assert channel_roles == {"nucleus": "dapi"}


def test_validate_channel_data_no_nucleus_channel():
    """Test that validation fails when no nuclei channel is present.

    The resolver's message names the channels seen and the available routes
    (alias or ``_nucleus`` suffix).
    """
    channel_roles, errors = validate_channel_data({"GFP": "0", "YFP": "1"})
    assert len(errors) == 1
    assert "nucleus channel" in errors[0].lower()
    assert "GFP" in errors[0] and "YFP" in errors[0]
    assert "_nucleus" in errors[0]
    assert channel_roles == {}


# --------------------TEST Validate Well Data--------------------


def test_validate_well_data_success():
    """Test that valid well data passes validation."""
    errors = validate_well_data(
        {
            "Well": ["A1", "A2"],
            "cell_line": ["RPE1", "RPE1"],
            "condition": ["ctrl", "treat"],
        },
        ["A1", "A2"],
    )
    assert not errors


def test_validate_well_data_missing_required_key():
    """Test that missing required key raises an error."""
    errors = validate_well_data(
        {
            "Well": ["A1", "A2"],
            "condition": ["ctrl", "treat"],  # Missing cell_line
        },
        ["A1", "A2"],
    )
    assert len(errors) == 1
    assert "Missing required keys in well data: cell_line" in errors[0]


def test_validate_well_data_non_list_values():
    """Test that non-list values raise an error."""
    errors = validate_well_data(
        {
            "Well": ["A1", "A2"],
            "cell_line": "RPE1",  # Should be a list
            "condition": ["ctrl", "treat"],
        },
        ["A1", "A2"],
    )
    # Non-list value error and the length error (len("RPE1") == 4)
    assert len(errors) == 2
    assert any(
        "Values must be lists for all keys" in error for error in errors
    )
    assert any("cell_line" in error for error in errors)


def test_validate_well_data_inconsistent_lengths():
    """Test that lists of different lengths raise an error."""
    errors = validate_well_data(
        {
            "Well": ["A1", "A2"],
            "cell_line": ["RPE1", "RPE1", "RPE1"],  # One extra value
            "condition": ["ctrl", "treat"],
        },
        ["A1", "A2"],
    )
    assert len(errors) == 1
    assert "All well data lists must have the same length" in errors[0]
    assert "Well: 2" in errors[0]
    assert "cell_line: 3" in errors[0]


def test_validate_well_data_wrong_well_order():
    """Test that wrong well order is allowed."""
    well_data = {
        "Well": ["A2", "A1"],  # Wrong order
        "cell_line": ["RPE1", "RPE1"],
        "condition": ["ctrl", "treat"],
    }
    assert validate_well_data(well_data, ["A1", "A2"]) == []
    assert well_conditions(well_data, "A1")["condition"] == "treat"
    assert well_conditions(well_data, "A2")["condition"] == "ctrl"


def test_validate_well_data_duplicate_well():
    """Test that a well listed twice raises an error."""
    errors = validate_well_data(
        {
            "Well": ["A1", "A1"],  # Duplicate well
            "cell_line": ["RPE1", "RPE1"],
            "condition": ["ctrl", "treat"],
        },
        ["A1", "A2"],
    )
    assert errors == ["Duplicate wells in metadata: A1"]


def test_validate_well_data_unlisted_well_is_skipped(caplog):
    """A partial layout is valid; the unlisted wells are named in a warning."""
    errors = validate_well_data(
        {
            "Well": ["A1"],
            "cell_line": ["RPE1"],
            "condition": ["ctrl"],
        },
        ["A1", "A2", "B1"],
    )
    assert errors == []
    assert "Wells not listed in the metadata are skipped: A2, B1" in (
        caplog.text
    )


def test_validate_well_data_empty_wells_are_not_expected(caplog):
    """Wells marked Empty are neither required nor reported as unlisted."""
    errors = validate_well_data(
        {"Well": ["A1"], "cell_line": ["RPE1"]},
        ["A1", "A2"],
        empty_wells=["A2"],
    )
    assert errors == []
    assert "Wells not listed in the metadata are skipped" not in caplog.text


def test_validate_well_data_extra_well():
    """Test that an extra well raises an error."""
    errors = validate_well_data(
        {
            "Well": ["A1", "A2", "A3"],  # Extra well
            "cell_line": ["RPE1", "RPE1", "TS2"],
            "condition": ["ctrl", "treat", "other"],
        },
        ["A1", "A2"],
    )
    assert len(errors) == 1
    assert any("Extra wells in metadata" in error for error in errors)


def test_validate_well_data_multiple_errors():
    """Test that multiple well data errors are collected."""
    errors = validate_well_data(
        {
            "Well": ["A2", "A3"],  # Wrong wells
            "cell_line": "RPE1",  # Not a list
            "condition": ["ctrl", "treat"],
        },
        ["A1", "A2"],
    )
    # Non-list value, length and extra-well errors; the unlisted well A1
    # is only a warning.
    assert len(errors) == 3
    assert any(
        "Values must be lists for all keys" in error for error in errors
    )
    assert any("Extra wells in metadata" in error for error in errors)
    assert any("cell_line" in error for error in errors)


# --------------------MetadataParser end to end (memory backend)--------------------

CHANNELS = {"DAPI": "0", "Tub": "1", "EdU": "2"}


def _sheet() -> dict[str, pd.DataFrame]:
    """A metadata sheet for wells A1, A2 (Empty) and B1."""
    return {
        "Sheet1": pd.DataFrame(
            {"Channels": ["DAPI", "Tub", "EdU"], "Index": [0, 1, 2]}
        ),
        "Sheet2": pd.DataFrame(
            {
                "Well": ["A1", "A2", "B1"],
                "cell_line": ["RPE-1", "Empty", "RPE-1"],
                "condition": ["Ctr", "none", "Cdk4"],
            }
        ),
    }


def _annotated_backend() -> MemoryBackend:
    """A run whose metadata is already stored as annotations."""
    backend = MemoryBackend(make_units("A1", "A2", "B1"))
    backend.run_metadata = dict(CHANNELS)
    backend.unit_metadata = {
        "A1": {"cell_line": "RPE-1", "condition": "Ctr"},
        "B1": {"cell_line": "RPE-1", "condition": "Cdk4"},
    }
    return backend


def test_parser_applies_a_sheet() -> None:
    """A sheet is validated, written to the annotations and removed."""
    backend = MemoryBackend(make_units("A1", "A2", "B1"))
    backend.sheet = _sheet()

    parser = MetadataParser(backend, 1)
    parser.manage_metadata()

    assert parser.excel_file is True
    assert parser.channel_data == CHANNELS
    assert parser.channel_roles == {"nucleus": "DAPI", "cell": "Tub"}
    assert parser.well_data["Well"] == ["A1", "B1"]
    assert backend.run_metadata == CHANNELS
    # The Empty well A2 gets no conditions
    assert backend.unit_metadata == {
        "A1": {"cell_line": "RPE-1", "condition": "Ctr"},
        "B1": {"cell_line": "RPE-1", "condition": "Cdk4"},
    }
    assert backend.sheet is None
    assert parser.selected_wells is None


def test_parser_reads_the_annotations_without_a_sheet() -> None:
    """Without a sheet the stored annotations are read and nothing is written."""
    backend = _annotated_backend()
    backend.write_run_metadata = MagicMock()  # type: ignore[method-assign]
    backend.write_unit_metadata = MagicMock()  # type: ignore[method-assign]
    backend.delete_metadata_sheet = MagicMock()  # type: ignore[method-assign]

    parser = MetadataParser(backend, 1)
    parser.manage_metadata()

    assert parser.excel_file is False
    assert parser.channel_data == CHANNELS
    assert parser.well_data == {
        "Well": ["A1", "B1"],
        "cell_line": ["RPE-1", "RPE-1"],
        "condition": ["Ctr", "Cdk4"],
    }
    assert parser.well_conditions("B1") == {
        "cell_line": "RPE-1",
        "condition": "Cdk4",
    }
    backend.write_run_metadata.assert_not_called()
    backend.write_unit_metadata.assert_not_called()
    backend.delete_metadata_sheet.assert_not_called()


def test_parser_missing_run_is_plate_not_found() -> None:
    """A run the store does not know stops the parser at construction."""
    backend = MemoryBackend(run=RunInfo(run_id=5, name="plate"), missing=True)
    with pytest.raises(PlateNotFoundError) as exc_info:
        MetadataParser(backend, 5)
    assert str(exc_info.value) == "A plate with id 5 was not found!"


def test_parser_without_channel_map_or_sheet_is_an_error() -> None:
    """No sheet and no channel map: there is no metadata to run with."""
    backend = MemoryBackend(make_units("A1"))
    backend.unit_metadata = {"A1": {"cell_line": "RPE-1"}}
    parser = MetadataParser(backend, 1)
    with pytest.raises(
        ChannelAnnotationError, match="No channel annotations found on plate"
    ):
        parser.manage_metadata()


def test_parser_reports_channel_index_beyond_the_images() -> None:
    """The images' channel count bounds the channel indices."""
    backend = _annotated_backend()
    backend.image_meta = ImageMeta(
        size_c=2, pixel_size_x=1.2, pixel_size_y=1.2
    )
    parser = MetadataParser(backend, 1)
    with pytest.raises(
        MetadataValidationError, match="'EdU' has index 2.*only have 2"
    ):
        parser.manage_metadata()


def test_pixel_size_is_rounded_to_a_tenth() -> None:
    """The pixel size is rounded to 0.1 µm, here and through the parser."""
    assert pixel_size_from(ImageMeta(3, 1.24, 1.16)) == 1.2

    backend = _annotated_backend()
    backend.image_meta = ImageMeta(3, 0.6449, 0.6449)
    parser = MetadataParser(backend, 1)
    parser.manage_metadata()
    assert parser.pixel_size == 0.6


def test_pixel_size_x_and_y_must_match() -> None:
    """Anisotropic pixels (after rounding) are an error."""
    with pytest.raises(
        MetadataValidationError,
        match=r"Pixel size x \(1\.2\) and y \(0\.6\) are not the same",
    ):
        pixel_size_from(ImageMeta(3, 1.2, 0.6))


def test_pixel_size_needs_an_image_with_a_size() -> None:
    """No image, or an image without a physical size, is an error."""
    with pytest.raises(MetadataValidationError, match="No images found"):
        pixel_size_from(None)
    with pytest.raises(
        MetadataValidationError, match="Could not determine pixel size"
    ):
        pixel_size_from(ImageMeta(3, None, 1.2))


def test_parser_well_run_sets_selected_wells() -> None:
    """A --well run checks the wells and stores them normalised."""
    backend = _annotated_backend()
    parser = MetadataParser(backend, 1)
    parser.manage_metadata(wells=["b01", "A1", "a01"])
    assert parser.selected_wells == ["B1", "A1"]
