"""Tests for user-friendly error messages across the omero-screen pipeline.

Validates that common metadata mistakes (wrong channel indices, missing columns,
missing well annotations) produce clear, actionable error messages rather than
cryptic Python exceptions.
"""

from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from omero_screen.backends.base import UnitInfo
from omero_screen.cellcycle_analysis import cellcycle_analysis
from omero_screen.metadata_parser import (
    validate_channel_data,
    validate_channel_indices,
    well_conditions,
)
from tests.unit_tests.omero_screen_tests.memory_backend import (
    MemoryBackend,
    make_field,
)

# -------------------- Channel Index Validation --------------------


class TestChannelIndexValidation:
    """Tests for channel index validation in metadata_parser."""

    def test_non_consecutive_indices_detected(self):
        """Test that non-consecutive indices like 0, 2, 3, 4 are caught."""
        _, errors = validate_channel_data(
            {"DAPI": "0", "EdU": "2", "H3P": "3", "Tub": "4"}
        )
        assert any("must be 0 to 3" in e for e in errors)
        assert any("0, 2, 3, 4" in e for e in errors)

    def test_indices_starting_from_one_detected(self):
        """Test that 1-based indices (1, 2, 3) are caught for 3 channels."""
        _, errors = validate_channel_data(
            {"DAPI": "1", "Tub": "2", "EdU": "3"}
        )
        assert any("must be 0 to 2" in e for e in errors)
        assert any("1, 2, 3" in e for e in errors)

    def test_non_integer_index_detected(self):
        """Test that non-integer indices produce a clear error."""
        _, errors = validate_channel_data({"DAPI": "zero", "GFP": "1"})
        assert any("non-integer index" in e for e in errors)
        assert any("'zero'" in e for e in errors)

    def test_valid_consecutive_indices_pass(self):
        """Test that valid consecutive indices 0, 1, 2 pass validation."""
        _, errors = validate_channel_data(
            {"DAPI": "0", "Tub": "1", "EdU": "2"}
        )
        assert not errors

    def test_valid_two_channels_pass(self):
        """Test that valid two-channel setup passes."""
        _, errors = validate_channel_data({"DAPI": "0", "GFP": "1"})
        assert not errors

    def test_single_channel_valid(self):
        """Test that a single channel with index 0 passes."""
        _, errors = validate_channel_data({"DAPI": "0"})
        assert not errors

    def test_single_channel_wrong_index(self):
        """Test that a single channel with index 1 fails."""
        _, errors = validate_channel_data({"DAPI": "1"})
        assert any("must be 0 to 0" in e for e in errors)

    def test_duplicate_indices_detected(self):
        """Test that duplicate indices (e.g. 0, 0, 1) are caught."""
        _, errors = validate_channel_data(
            {"DAPI": "0", "Tub": "0", "EdU": "1"}
        )
        assert any("must be 0 to 2" in e for e in errors)

    def test_error_message_mentions_excel(self):
        """Test that error messages guide user to check Excel metadata."""
        _, errors = validate_channel_data(
            {"DAPI": "0", "EdU": "2", "H3P": "3", "Tub": "4"}
        )
        assert any("Excel" in e or "consecutive" in e for e in errors)


# -------------------- Channel Index vs Image Validation --------------------


class TestChannelIndexVsImage:
    """Tests for validating channel indices against actual image channel count."""

    def test_index_exceeds_image_channels(self):
        """Test that an index beyond actual image channels is caught."""
        # The images have only 3 channels
        errors = validate_channel_indices(
            {"DAPI": "0", "Tub": "1", "EdU": "2", "H3P": "3"}, 3
        )

        assert len(errors) == 1
        assert "H3P" in errors[0]
        assert "index 3" in errors[0]
        assert "3 channels" in errors[0]
        assert "0-2" in errors[0]

    def test_image_channel_count_is_checked_by_validate_channel_data(self):
        """The image check runs as part of the channel validation."""
        _, errors = validate_channel_data(
            {"DAPI": "0", "Tub": "1", "EdU": "2", "H3P": "3"},
            n_image_channels=3,
        )
        assert len(errors) == 1
        assert "H3P" in errors[0]
        assert "index 3" in errors[0]

    def test_all_indices_within_range(self):
        """Test that valid indices produce no errors."""
        # 4 channels, indices 0-3 valid
        errors = validate_channel_indices(
            {"DAPI": "0", "Tub": "1", "EdU": "2"}, 4
        )
        assert not errors

    def test_negative_index_detected(self):
        """Test that negative indices are caught."""
        errors = validate_channel_indices({"DAPI": "-1", "GFP": "0"}, 2)

        assert len(errors) == 1
        assert "DAPI" in errors[0]
        assert "index -1" in errors[0]

    def test_graceful_when_no_image_available(self):
        """Test that the image check is skipped when there is no image."""
        # A run without images has no image metadata ...
        assert MemoryBackend().first_image_meta() is None
        channel_data = {"DAPI": "0", "GFP": "1"}
        # ... so the channel count is unknown and the check is skipped
        _, errors = validate_channel_data(channel_data, n_image_channels=None)
        assert not errors
        # (with a known count of 1 the same map would fail)
        _, errors = validate_channel_data(channel_data, n_image_channels=1)
        assert errors


# -------------------- Well Conditions Lookup --------------------


class TestWellConditionsErrors:
    """Tests for well_conditions error messages."""

    def test_missing_well_raises_with_available_wells(self):
        """Test that looking up a non-existent well lists available wells."""
        well_data = {
            "Well": ["A1", "A2", "B1"],
            "cell_line": ["RPE", "RPE", "HeLa"],
            "condition": ["ctrl", "drug", "ctrl"],
        }
        with pytest.raises(ValueError, match="Well 'C3' not found"):
            well_conditions(well_data, "C3")

    def test_error_lists_available_wells(self):
        """Test that the error message includes available well positions."""
        well_data = {
            "Well": ["A1", "B2"],
            "cell_line": ["RPE", "RPE"],
            "condition": ["ctrl", "drug"],
        }
        with pytest.raises(ValueError, match="Available wells.*A1.*B2"):
            well_conditions(well_data, "Z9")

    def test_valid_well_returns_conditions(self):
        """Test that a valid well lookup works correctly."""
        well_data = {
            "Well": ["A1", "A2"],
            "cell_line": ["RPE", "HeLa"],
            "condition": ["ctrl", "drug"],
        }
        result = well_conditions(well_data, "A2")
        assert result["cell_line"] == "HeLa"
        assert result["condition"] == "drug"


# -------------------- Flatfield Channel Bounds Check --------------------


class TestFlatfieldChannelBounds:
    """Tests for channel index bounds checking in flatfield_corr."""

    def test_channel_out_of_range_error_message(self):
        """Test that out-of-range channel index produces a helpful error."""
        from omero_screen.flatfield_corr import aggregate_imgs

        # Only 3 channels (0, 1, 2)
        field = make_field(100, shape=(1, 1, 512, 512, 3))
        source = MemoryBackend(
            [UnitInfo("A1", 1, (field,))],
            {100: np.ones((1, 1, 512, 512, 3))},
        )

        with pytest.raises(
            IndexError, match="Channel index 4 is out of range"
        ):
            aggregate_imgs(source, [field], channel=4)

    def test_channel_error_mentions_metadata(self):
        """Test that the error message points user to check metadata."""
        from omero_screen.flatfield_corr import aggregate_imgs

        field = make_field(100, shape=(1, 1, 256, 256, 2))
        source = MemoryBackend(
            [UnitInfo("A1", 1, (field,))],
            {100: np.ones((1, 1, 256, 256, 2))},
        )

        with pytest.raises(IndexError, match="channel metadata"):
            aggregate_imgs(source, [field], channel=3)

    def test_valid_channel_index_proceeds(self):
        """Test that a valid channel index does not raise bounds error."""
        from omero_screen.flatfield_corr import aggregate_imgs

        field = make_field(100, shape=(1, 1, 64, 64, 3))
        source = MemoryBackend(
            [UnitInfo("A1", 1, (field,))],
            {
                100: np.random.default_rng(42).uniform(
                    100, 1000, (1, 1, 64, 64, 3)
                )
            },
        )

        # channel 2 is valid for 3 channels
        result = aggregate_imgs(source, [field], channel=2)
        assert result is not None
        assert result.shape == (64, 64)
        # Only the requested channel is read
        assert {c for _, _, c, _ in source.reads} == {2}


# -------------------- Image Analysis Channel Errors --------------------


class TestImageAnalysisChannelErrors:
    """Tests for channel access error messages in image_analysis."""

    @pytest.fixture
    def mock_image_setup(self):
        """A two-channel field in a memory backend, and mock metadata."""
        field = make_field(100, shape=(1, 1, 64, 64, 2))
        synthetic_data = np.random.default_rng(42).uniform(
            100, 1000, (1, 1, 64, 64, 2)
        )
        backend = MemoryBackend(
            [UnitInfo("A1", 1, (field,))], {100: synthetic_data}
        )

        mock_metadata = MagicMock()
        mock_metadata.plate_id = 1
        mock_metadata.well_conditions.return_value = {
            "cell_line": "RPE-1",
            "condition": "ctrl",
        }

        return backend, field, mock_metadata

    @patch("omero_screen.image_analysis._get_segmentation_model")
    def test_channel_index_out_of_range(
        self, mock_seg_model, mock_image_setup
    ):
        """Test that out-of-range channel index in _get_img_dict gives clear error."""
        backend, field, mock_metadata = mock_image_setup
        # Image has only 2 channels but metadata references index 3
        mock_metadata.channel_data = {"DAPI": "0", "EdU": "3"}

        from omero_screen.image_analysis import Image

        with pytest.raises(IndexError, match="only has 2 channels"):
            Image(
                backend,
                backend,
                field,
                "A1",
                mock_metadata,
                flatfield_dict={
                    "DAPI": np.ones((64, 64)),
                    "EdU": np.ones((64, 64)),
                },
            )
        assert backend.field_masks == {}

    @patch("omero_screen.image_analysis._get_segmentation_model")
    def test_flatfield_channel_mismatch(
        self, mock_seg_model, mock_image_setup
    ):
        """Test that mismatched flatfield keys give clear error."""
        backend, field, mock_metadata = mock_image_setup
        mock_metadata.channel_data = {"DAPI": "0", "EdU": "1"}

        from omero_screen.image_analysis import Image

        # Flatfield dict is missing 'EdU'
        with pytest.raises(KeyError, match="'EdU' not found in flatfield"):
            Image(
                backend,
                backend,
                field,
                "A1",
                mock_metadata,
                flatfield_dict={"DAPI": np.ones((64, 64))},
            )
        assert backend.field_masks == {}


# -------------------- Cell Cycle Analysis Column Validation --------------------


class TestCellCycleColumnValidation:
    """Tests for column validation in cellcycle_analysis."""

    @pytest.fixture
    def minimal_df(self):
        """Create a minimal DataFrame for cell cycle analysis."""
        rng = np.random.default_rng(42)
        n = 50
        return pd.DataFrame(
            {
                "integrated_int_DAPI": rng.uniform(1000, 5000, n),
                "intensity_mean_EdU_nucleus": rng.uniform(100, 2000, n),
                "intensity_min_EdU_nucleus": rng.uniform(10, 50, n),
                "cell_line": ["RPE-1"] * n,
                "image_id": [1] * n,
                "Cyto_ID": range(n),
                "label": range(n),
                "area_nucleus": rng.uniform(100, 500, n),
                "well": ["A1"] * n,
                "plate_id": [1] * n,
                "experiment": ["test"] * n,
            }
        )

    def test_missing_edu_column(self):
        """Test that missing EdU column produces a clear error."""
        df = pd.DataFrame(
            {
                "integrated_int_DAPI": [1000, 2000],
                "cell_line": ["RPE-1", "RPE-1"],
            }
        )
        with pytest.raises(KeyError, match="intensity_mean_EdU_nucleus"):
            cellcycle_analysis(df)

    def test_missing_dapi_column(self):
        """Test that missing DAPI column produces a clear error."""
        df = pd.DataFrame(
            {
                "intensity_mean_EdU_nucleus": [100, 200],
                "intensity_min_EdU_nucleus": [10, 20],
                "cell_line": ["RPE-1", "RPE-1"],
            }
        )
        with pytest.raises(KeyError, match="integrated_int_DAPI"):
            cellcycle_analysis(df)

    def test_missing_h3p_when_h3_true(self):
        """Test that missing H3P columns are caught when H3=True."""
        df = pd.DataFrame(
            {
                "integrated_int_DAPI": [1000, 2000],
                "intensity_mean_EdU_nucleus": [100, 200],
                "intensity_min_EdU_nucleus": [10, 20],
                "cell_line": ["RPE-1", "RPE-1"],
            }
        )
        with pytest.raises(KeyError, match="intensity_mean_H3P_nucleus"):
            cellcycle_analysis(df, H3=True)

    def test_missing_cyto_id_when_cyto_true(self):
        """Test that missing Cyto_ID column is caught when cyto=True."""
        df = pd.DataFrame(
            {
                "integrated_int_DAPI": [1000, 2000],
                "intensity_mean_EdU_nucleus": [100, 200],
                "intensity_min_EdU_nucleus": [10, 20],
                "cell_line": ["RPE-1", "RPE-1"],
            }
        )
        with pytest.raises(KeyError, match="Cyto_ID"):
            cellcycle_analysis(df, cyto=True)

    def test_error_message_mentions_channel(self):
        """Test that error messages guide user to check channels."""
        df = pd.DataFrame(
            {
                "cell_line": ["RPE-1"],
            }
        )
        with pytest.raises(KeyError, match="channel"):
            cellcycle_analysis(df)

    def test_valid_dataframe_no_error(self, minimal_df):
        """Test that a valid DataFrame passes validation."""
        # Should not raise
        result = cellcycle_analysis(minimal_df)
        assert "cell_cycle" in result.columns


# -------------------- Loops Well Annotation Errors --------------------


class TestLoopsWellAnnotationErrors:
    """Wells without usable metadata are skipped by process_wells.

    The loop no longer reads well annotations itself: the metadata parser
    leaves unannotated and ``Empty`` wells out of ``well_data`` (normalising
    the case of the ``cell_line`` key on the way), and ``process_wells``
    processes only the units listed there.
    """

    @staticmethod
    def _metadata(annotated: list[str]) -> MagicMock:
        mock_metadata = MagicMock()
        mock_metadata.plate_id = 1
        mock_metadata.well_data = {
            "Well": annotated,
            "cell_line": ["RPE-1"] * len(annotated),
        }
        return mock_metadata

    @staticmethod
    def _backend(*positions: str) -> MemoryBackend:
        units = [
            UnitInfo(pos, i, (make_field(10 + i),))
            for i, pos in enumerate(positions)
        ]
        return MemoryBackend(units)

    def test_missing_cell_line_annotation_treated_as_empty(self):
        """Wells missing the cell_line annotation are skipped as Empty.

        Previously this raised ``WellAnnotationError``; the loop now
        treats absent ``cell_line`` the same as ``cell_line == "Empty"``
        because the metadata parser deliberately writes no annotations
        to Empty wells.
        """
        from omero_screen.loops import process_wells

        backend = self._backend("A1")
        with patch("omero_screen.loops._well_loop") as well_loop:
            df, qc, gallery = process_wells(
                backend, backend, self._metadata([]), {}
            )
        assert df.empty
        well_loop.assert_not_called()
        assert backend.reads == []

    def test_case_insensitive_cell_line(self):
        """Test that Cell_Line (capital L) is accepted via case-insensitive lookup."""
        from omero_screen.loops import process_wells
        from omero_screen.metadata_parser import _normalize_cell_line_key

        # The parser normalises the key, so "Cell_Line: Empty" is an Empty
        # well, which it leaves out of well_data ...
        annotation = _normalize_cell_line_key(
            {"Cell_Line": "Empty", "condition": "ctrl"}
        )
        assert annotation["cell_line"] == "Empty"

        # ... and process_wells skips it without raising.
        backend = self._backend("A1")
        with patch("omero_screen.loops._well_loop") as well_loop:
            df, qc, gallery = process_wells(
                backend, backend, self._metadata([]), {}
            )
        assert df.empty
        well_loop.assert_not_called()

    def test_wells_with_other_annotations_but_no_cell_line_are_skipped(self):
        """Wells that have unrelated annotations but no cell_line are skipped.

        Mirrors the "Empty well" path: annotations exist but the
        ``cell_line`` key is missing, so the well contributes nothing,
        while an annotated well on the same plate is processed.
        """
        from omero_screen.loops import process_wells

        backend = self._backend("A1", "B3")
        with patch(
            "omero_screen.loops._well_loop",
            return_value=(pd.DataFrame({"a": [1]}), pd.DataFrame({"q": [1]})),
        ) as well_loop:
            df, qc, gallery = process_wells(
                backend, backend, self._metadata(["A1"]), {}
            )
        assert [c.args[2].key for c in well_loop.call_args_list] == ["A1"]
        assert len(df) == 1
