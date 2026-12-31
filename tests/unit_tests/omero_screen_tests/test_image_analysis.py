"""Unit tests for image_analysis module with mocked Cellpose and synthetic data."""

from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from omero_screen.backends.base import FieldInfo, UnitInfo
from omero_screen.image_analysis import (
    IDENTITY_FEATURES,
    MORPHOLOGY_FEATURES,
    Image,
    ImageProperties,
    get_cell_model,
    normalize_featureset,
)
from tests.unit_tests.omero_screen_tests.memory_backend import (
    MemoryBackend,
    make_field,
)


class TestNormalizeFeatureset:
    """The config-driven intensity/morphology split."""

    def test_structured_form_used_verbatim(self):
        """The explicit structured config is used as given."""
        cfg = {
            "intensity": ["intensity_mean", "intensity_std"],
            "morphology": ["area", "solidity"],
        }
        intensity, morphology = normalize_featureset(cfg)
        assert "intensity_mean" in intensity
        assert "intensity_std" in intensity
        assert morphology == ["area", "solidity"]

    def test_identity_features_are_added_to_intensity(self):
        """label/centroid are auto-included in the per-channel group."""
        intensity, morphology = normalize_featureset(
            {"intensity": ["intensity_mean"], "morphology": ["area"]}
        )
        for ident in IDENTITY_FEATURES:
            assert ident in intensity
            assert ident not in morphology

    def test_identity_not_duplicated_when_listed(self):
        """Explicitly listing identity features does not duplicate them."""
        intensity, _ = normalize_featureset(
            {"intensity": ["label", "centroid", "intensity_mean"]}
        )
        assert intensity.count("label") == 1
        assert intensity.count("centroid") == 1

    def test_legacy_flat_list_is_classified(self):
        """A flat list is split via the built-in morphology set."""
        intensity, morphology = normalize_featureset(
            ["label", "area", "intensity_mean", "solidity", "centroid"]
        )
        assert morphology == ["area", "solidity"]
        assert "intensity_mean" in intensity
        assert "label" in intensity and "centroid" in intensity

    def test_morphology_only_or_intensity_only(self):
        """Missing keys default to empty lists."""
        intensity, morphology = normalize_featureset({"morphology": ["area"]})
        assert morphology == ["area"]
        # only identity in the intensity group
        assert set(intensity) == set(IDENTITY_FEATURES)


class TestFeatureClassification:
    """Naming rules in ImageProperties._edit_properties.

    Intensity features are per-channel (carry a channel token); mask-only
    geometry is channel-independent (no token), so it dedups to one column per
    segment in ``_combine_channels``. The morphology membership is passed in
    (config-derived), not read from a hard-coded table.
    """

    FEATURES = [
        "label",
        "centroid",
        "intensity_mean",
        "intensity_std",
        "area",
        "solidity",
        "perimeter",
    ]
    MORPH = frozenset({"area", "solidity", "perimeter"})

    def test_intensity_features_carry_channel_token(self):
        """Intensity features are named {feature}_{channel}_{segment}."""
        rename = ImageProperties._edit_properties(
            "DAPI", "nucleus", self.FEATURES, self.MORPH
        )
        assert rename["intensity_mean"] == "intensity_mean_DAPI_nucleus"
        assert rename["intensity_std"] == "intensity_std_DAPI_nucleus"

    def test_morphology_features_are_channel_independent(self):
        """Geometry is named {feature}_{segment} with no channel token."""
        rename = ImageProperties._edit_properties(
            "DAPI", "nucleus", self.FEATURES, self.MORPH
        )
        # No channel token -> identical name across channels -> dedups to one.
        assert rename["area"] == "area_nucleus"
        assert rename["solidity"] == "solidity_nucleus"
        assert rename["perimeter"] == "perimeter_nucleus"

    def test_label_and_centroid_are_not_renamed(self):
        """Label (join key) and centroid are left untouched."""
        rename = ImageProperties._edit_properties(
            "Tub", "cell", self.FEATURES, self.MORPH
        )
        assert "label" not in rename
        assert "centroid" not in rename

    def test_classification_follows_passed_morphology_set(self):
        """Naming follows the supplied set, not a global table."""
        # Treat 'area' as intensity by omitting it from the morphology set.
        rename = ImageProperties._edit_properties(
            "DAPI", "nucleus", ["intensity_mean", "area"], frozenset()
        )
        assert rename["area"] == "area_DAPI_nucleus"
        assert rename["intensity_mean"] == "intensity_mean_DAPI_nucleus"

    def test_same_morphology_name_across_channels(self):
        """Every channel yields the same geometry column name, enabling dedup."""
        for token in ("DAPI", "Tub", "EdU"):
            rename = ImageProperties._edit_properties(
                token, "cell", self.FEATURES, self.MORPH
            )
            assert rename["area"] == "area_cell"
            assert rename["solidity"] == "solidity_cell"

    def test_registry_matches_proposed_features(self):
        """All proposed geometry features are in the legacy classifier set."""
        for feat in (
            "area",
            "area_convex",
            "solidity",
            "eccentricity",
            "extent",
            "perimeter",
            "axis_major_length",
            "axis_minor_length",
            "equivalent_diameter_area",
        ):
            assert feat in MORPHOLOGY_FEATURES


@pytest.fixture
def lab_model_set(monkeypatch):
    """MODEL_DICT as the Sussex site profile's ``hocheggerlab`` model set."""
    from omero_screen import default_config, settings

    sets = settings.load_site("sussex")["segmentation"]["model_sets"]
    monkeypatch.setattr(
        default_config, "MODEL_DICT", dict(sets["hocheggerlab"]["models"])
    )
    monkeypatch.setattr(default_config, "MODEL_OVERRIDE", None)


@pytest.mark.usefixtures("lab_model_set")
class TestGetCellModel:
    """Test the get_cell_model function for model selection."""

    def test_get_cell_model_40x(self):
        """Test model selection for 40X magnification."""
        result = get_cell_model("RPE-1 40X")
        assert result == "40x_Tub_H2B"

    def test_get_cell_model_40x_lowercase(self):
        """Test model selection with lowercase 40x."""
        result = get_cell_model("u2os 40x")
        assert result == "40x_Tub_H2B"

    def test_get_cell_model_20x(self):
        """Test model selection for 20X magnification."""
        result = get_cell_model("HeLa 20X")
        assert result == "cyto"

    def test_get_cell_model_20x_lowercase(self):
        """Test model selection with lowercase 20x."""
        result = get_cell_model("rpe-1 20x")
        assert result == "cyto"

    def test_get_cell_model_rpe(self):
        """Test model selection for RPE cell line."""
        result = get_cell_model("RPE-1")
        assert result == "RPE-1_Tub_Hoechst"

    def test_get_cell_model_rpe_substring(self):
        """Test model selection with RPE substring matching."""
        result = get_cell_model("RPE-1 treated")
        assert result == "RPE-1_Tub_Hoechst"

    def test_get_cell_model_hela(self):
        """Test model selection for HeLa cell line."""
        result = get_cell_model("HELA")
        assert result == "HeLa_Tub_Hoechst"

    def test_get_cell_model_u2os(self):
        """Test model selection for U2OS cell line."""
        result = get_cell_model("U2OS")
        assert result == "U2OS_Tub_Hoechst"

    def test_get_cell_model_unknown_uses_default(self):
        """Test that unknown cell line uses default model."""
        result = get_cell_model("UnknownCellLine")
        assert result == "U2OS_Tub_Hoechst"  # default

    def test_get_cell_model_custom_default(self):
        """Test custom default model."""
        result = get_cell_model(
            "UnknownCellLine", default_model="custom_model"
        )
        assert result == "custom_model"

    def test_get_cell_model_removes_spaces(self):
        """Test that spaces are removed from cell line name."""
        result = get_cell_model("R P E - 1")
        assert result == "RPE-1_Tub_Hoechst"

    def test_get_cell_model_case_insensitive(self):
        """Test that cell line matching is case insensitive."""
        result = get_cell_model("hela")
        assert result == "HeLa_Tub_Hoechst"


class TestImageInitialization:
    """Test the Image class initialization with mocked dependencies."""

    @pytest.fixture
    def field(self) -> FieldInfo:
        """A single-plane, two-channel 512x512 field."""
        return make_field(456, shape=(1, 1, 512, 512, 2))

    @pytest.fixture
    def mock_metadata(self):
        """Create a mock metadata parser."""
        metadata = MagicMock()
        metadata.channel_data = {"DAPI": "0", "Tub": "1"}
        metadata.channel_roles = {"nucleus": "DAPI", "cell": "Tub"}
        metadata.plate_id = 789
        metadata.well_conditions.return_value = {
            "cell_line": "RPE-1",
            "condition": "control",
        }
        return metadata

    @pytest.fixture
    def flatfield_dict(self):
        """Create a flatfield correction dictionary."""
        return {
            "DAPI": np.ones((512, 512), dtype=np.float64),
            "Tub": np.ones((512, 512), dtype=np.float64),
        }

    @pytest.fixture
    def synthetic_image_data(self):
        """Create synthetic image data (TZYXC format)."""
        rng = np.random.default_rng(seed=42)
        # Create TZYXC array: 1 timepoint, 1 z-plane, 512x512, 2 channels
        data = rng.uniform(100, 1000, (1, 1, 512, 512, 2)).astype(np.float32)
        return data

    @pytest.fixture
    def backend(self, field, synthetic_image_data) -> MemoryBackend:
        """A backend holding the field's pixels and no masks."""
        return MemoryBackend(
            [UnitInfo("A1", 123, (field,))], {456: synthetic_image_data}
        )

    @pytest.fixture
    def mock_segmentation(self):
        """Cellpose replaced by a model returning empty masks."""
        with patch(
            "omero_screen.image_analysis._get_segmentation_model"
        ) as mock_segmentation:
            mock_model_instance = MagicMock()
            mock_model_instance.eval.return_value = np.zeros(
                (512, 512), dtype=np.uint32
            )
            mock_segmentation.return_value = mock_model_instance
            yield mock_segmentation

    def test_image_initialization_basic(
        self,
        mock_segmentation,
        backend,
        field,
        mock_metadata,
        flatfield_dict,
    ):
        """Test basic Image initialization without segmentation."""
        img = Image(
            backend,
            backend,
            field,
            "A1",
            mock_metadata,
            flatfield_dict,
        )

        # Verify initialization
        assert img.channels == {"DAPI": "0", "Tub": "1"}
        assert img.well_pos == "A1"
        assert img.image_id == 456
        assert img.cell_line == "RPE-1"
        assert img.nuc_diameter == 10  # default for non-20x/40x
        assert "DAPI" in img.img_dict
        assert "Tub" in img.img_dict
        # Pixels are read once, z-projected
        assert backend.reads == [(456, None, None, True)]

    def test_image_initialization_with_40x(
        self,
        mock_segmentation,
        backend,
        field,
        mock_metadata,
        flatfield_dict,
    ):
        """Test Image initialization with 40X magnification."""
        # Modify metadata for 40X
        mock_metadata.well_conditions.return_value = {
            "cell_line": "RPE-1 40X",
            "condition": "control",
        }

        img = Image(
            backend,
            backend,
            field,
            "A1",
            mock_metadata,
            flatfield_dict,
        )

        # Verify 40X diameter
        assert img.nuc_diameter == 100

    def test_image_initialization_with_20x(
        self,
        mock_segmentation,
        backend,
        field,
        mock_metadata,
        flatfield_dict,
    ):
        """Test Image initialization with 20X magnification."""
        # Modify metadata for 20X
        mock_metadata.well_conditions.return_value = {
            "cell_line": "U2OS 20X",
            "condition": "control",
        }

        img = Image(
            backend,
            backend,
            field,
            "A1",
            mock_metadata,
            flatfield_dict,
        )

        # Verify 20X diameter
        assert img.nuc_diameter == 25

    def test_image_flatfield_correction(
        self,
        mock_segmentation,
        backend,
        field,
        mock_metadata,
        synthetic_image_data,
    ):
        """Test that flatfield correction is applied correctly."""
        # Create non-uniform flatfield
        flatfield_dict_gradient = {
            "DAPI": np.linspace(0.5, 1.5, 512 * 512).reshape(512, 512),
            "Tub": np.ones((512, 512), dtype=np.float64),
        }

        img = Image(
            backend,
            backend,
            field,
            "A1",
            mock_metadata,
            flatfield_dict_gradient,
        )

        # Verify flatfield correction was applied
        assert img.img_dict["DAPI"].shape == (1, 512, 512)  # TYX format
        # The corrected image is the raw image divided by the flatfield
        np.testing.assert_allclose(
            img.img_dict["DAPI"][0],
            synthetic_image_data[0, 0, :, :, 0]
            / flatfield_dict_gradient["DAPI"],
        )


class TestImageSegmentation:
    """Test Image segmentation methods with mocked Cellpose."""

    @pytest.fixture
    def mock_setup(self):
        """Create comprehensive mock setup for segmentation tests."""
        field = make_field(222, shape=(1, 1, 256, 256, 1))

        # Mock metadata
        metadata = MagicMock()
        metadata.channel_data = {"DAPI": "0"}
        metadata.channel_roles = {"nucleus": "DAPI"}
        metadata.well_conditions.return_value = {
            "cell_line": "HeLa",
            "condition": "test",
        }

        # Flatfield dict
        flatfield_dict = {"DAPI": np.ones((256, 256))}

        # Synthetic data
        synthetic_data = (
            np.random.default_rng(42)
            .uniform(100, 1000, (1, 1, 256, 256, 1))
            .astype(np.float32)
        )

        # A backend with the pixels and no existing masks
        backend = MemoryBackend(
            [UnitInfo("B2", 111, (field,))], {222: synthetic_data}
        )

        return {
            "backend": backend,
            "field": field,
            "metadata": metadata,
            "flatfield_dict": flatfield_dict,
            "synthetic_data": synthetic_data,
        }

    @staticmethod
    def _image(mock_setup) -> Image:
        return Image(
            mock_setup["backend"],
            mock_setup["backend"],
            mock_setup["field"],
            "B2",
            mock_setup["metadata"],
            mock_setup["flatfield_dict"],
        )

    @patch("omero_screen.image_analysis._get_segmentation_model")
    def test_nucleus_segmentation_called(self, mock_segmentation, mock_setup):
        """Test that Cellpose is called for nucleus segmentation."""
        # Create synthetic segmentation mask
        synthetic_mask = np.zeros((256, 256), dtype=np.uint32)
        # Add some "cells"
        rng = np.random.default_rng(42)
        for i in range(10):
            x, y = rng.integers(20, 236, 2)
            synthetic_mask[y : y + 20, x : x + 20] = i + 1

        mock_model_instance = MagicMock()
        mock_model_instance.eval.return_value = synthetic_mask
        mock_segmentation.return_value = mock_model_instance

        img = self._image(mock_setup)

        # Verify Cellpose was called
        assert mock_segmentation.called
        assert mock_model_instance.eval.called

        # Verify mask was created
        assert img.n_mask is not None
        assert img.n_mask.shape == (1, 256, 256)  # TYX format

    @patch("omero_screen.image_analysis._get_segmentation_model")
    def test_cell_segmentation_with_tubulin(
        self, mock_segmentation, mock_setup
    ):
        """Test that cell segmentation is called when Tub channel exists."""
        # Modify metadata to include Tub channel
        mock_setup["metadata"].channel_data = {"DAPI": "0", "Tub": "1"}
        mock_setup["metadata"].channel_roles = {
            "nucleus": "DAPI",
            "cell": "Tub",
        }
        mock_setup["flatfield_dict"]["Tub"] = np.ones((256, 256))

        # Modify synthetic data to have 2 channels
        synthetic_data_2ch = (
            np.random.default_rng(42)
            .uniform(100, 1000, (1, 1, 256, 256, 2))
            .astype(np.float32)
        )
        mock_setup["field"] = make_field(222, shape=(1, 1, 256, 256, 2))
        mock_setup["backend"].pixels[222] = synthetic_data_2ch

        # Create synthetic masks
        nuc_mask = np.zeros((256, 256), dtype=np.uint32)
        cell_mask = np.zeros((256, 256), dtype=np.uint32)
        rng = np.random.default_rng(42)
        for i in range(5):
            x, y = rng.integers(30, 226, 2)
            # Nucleus (smaller)
            nuc_mask[y : y + 10, x : x + 10] = i + 1
            # Cell (larger)
            cell_mask[y - 5 : y + 15, x - 5 : x + 15] = i + 1

        mock_model_instance = MagicMock()
        # First call returns nucleus mask, second call returns cell mask
        mock_model_instance.eval.side_effect = [
            nuc_mask,
            cell_mask,
        ]
        mock_segmentation.return_value = mock_model_instance

        img = self._image(mock_setup)

        # Verify both segmentations were performed
        assert mock_model_instance.eval.call_count == 2

        # Verify all masks exist
        assert img.n_mask is not None
        assert img.c_mask is not None
        assert img.cyto_mask is not None

        # Both masks were stored, as a (T, Z, Y, X, 2) array
        stored = mock_setup["backend"].field_masks[222]
        assert stored.shape == (1, 1, 256, 256, 2)

    @patch("omero_screen.image_analysis._get_segmentation_model")
    def test_segmentation_with_existing_masks(
        self, mock_segmentation, mock_setup
    ):
        """Test that existing masks are loaded instead of re-segmenting."""
        # Create existing mask data
        existing_mask_data = np.zeros((1, 1, 256, 256, 1), dtype=np.uint32)
        existing_mask_data[0, 0, 50:150, 50:150, 0] = 1  # One cell
        mock_setup["backend"].field_masks[222] = existing_mask_data

        img = self._image(mock_setup)

        # Verify Cellpose was NOT called (masks already existed)
        assert not mock_segmentation.called

        # Verify masks were loaded
        assert img.n_mask is not None
        assert np.max(img.n_mask) == 1  # The cell we created

        # Stored masks are left as they are (nothing saved again)
        assert mock_setup["backend"].field_masks[222] is existing_mask_data

    @patch("omero_screen.image_analysis._get_segmentation_model")
    def test_segmentation_uploads_masks(self, mock_segmentation, mock_setup):
        """Test that newly created masks are stored."""
        mask = np.zeros((256, 256), dtype=np.uint32)
        mask[10:20, 10:20] = 1
        mock_model_instance = MagicMock()
        mock_model_instance.eval.return_value = mask
        mock_segmentation.return_value = mock_model_instance

        img = self._image(mock_setup)

        # Verify the masks were saved for this field (nucleus only)
        stored = mock_setup["backend"].field_masks
        assert set(stored) == {222}
        assert stored[222].shape == (1, 1, 256, 256, 1)
        np.testing.assert_array_equal(stored[222][:, 0, :, :, 0], img.n_mask)
        assert mock_setup["backend"].stitched_masks == {}


class TestImageUtilityMethods:
    """Test utility methods of the Image class."""

    def test_get_cyto_basic(self):
        """Test cytoplasm mask generation."""
        # Create mock Image instance
        img = MagicMock()

        # Create synthetic masks
        n_mask = np.zeros((100, 100), dtype=np.uint32)
        c_mask = np.zeros((100, 100), dtype=np.uint32)

        # Add a cell: nucleus is 10x10, cell is 20x20
        n_mask[45:55, 45:55] = 1
        c_mask[40:60, 40:60] = 1

        # Call the actual _get_cyto method
        from omero_screen.image_analysis import Image

        cyto_mask = Image._get_cyto(img, n_mask, c_mask)

        # Verify cytoplasm is cell minus nucleus
        assert cyto_mask is not None
        # The nucleus region should be 0 in cytoplasm
        assert np.all(cyto_mask[45:55, 45:55] == 0)
        # The cell border should be non-zero
        assert np.any(cyto_mask[40:60, 40:60] != 0)

    def test_compact_mask_uint8(self):
        """Test mask compaction to uint8."""
        img = MagicMock()

        # Create mask with small values (fits in uint8)
        mask = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.uint32)

        from omero_screen.image_analysis import Image

        compacted = Image._compact_mask(img, mask)

        assert compacted.dtype == np.uint8
        np.testing.assert_array_equal(compacted, mask)

    def test_compact_mask_uint16(self):
        """Test mask compaction to uint16."""
        img = MagicMock()

        # Create mask with values that need uint16
        mask = np.zeros((100, 100), dtype=np.uint32)
        mask[0, 0] = 300  # Requires uint16

        from omero_screen.image_analysis import Image

        compacted = Image._compact_mask(img, mask)

        assert compacted.dtype == np.uint16

    def test_compact_mask_stays_uint32(self):
        """Test mask stays uint32 when needed."""
        img = MagicMock()

        # Create mask with values that need uint32
        mask = np.zeros((100, 100), dtype=np.uint32)
        mask[0, 0] = 70000  # Requires uint32

        from omero_screen.image_analysis import Image

        compacted = Image._compact_mask(img, mask)

        assert compacted.dtype == np.uint32


class TestMultiTimepoint:
    """Test Image class with multi-timepoint data."""

    @patch("omero_screen.image_analysis._get_segmentation_model")
    def test_multi_timepoint_segmentation(self, mock_segmentation):
        """Test segmentation with multiple timepoints."""
        field = make_field(555, shape=(3, 1, 128, 128, 1))

        metadata = MagicMock()
        metadata.channel_data = {"DAPI": "0"}
        metadata.channel_roles = {"nucleus": "DAPI"}
        metadata.well_conditions.return_value = {
            "cell_line": "U2OS",
            "condition": "timelapse",
        }

        flatfield_dict = {"DAPI": np.ones((128, 128))}

        # Create multi-timepoint data: 3 timepoints
        synthetic_data = (
            np.random.default_rng(42)
            .uniform(100, 1000, (3, 1, 128, 128, 1))
            .astype(np.float32)
        )
        backend = MemoryBackend(
            [UnitInfo("C3", 1, (field,))], {555: synthetic_data}
        )

        # Mock Cellpose to return different masks for each timepoint
        mock_model_instance = MagicMock()

        def segmentation_eval_side_effect(img, **kwargs):
            # Return different masks based on call count
            t = mock_model_instance.eval.call_count - 1
            mask = np.zeros((128, 128), dtype=np.uint32)
            # Add cells that change position over time
            mask[20 + t * 10 : 40 + t * 10, 20:40] = 1
            return mask

        mock_model_instance.eval.side_effect = segmentation_eval_side_effect
        mock_segmentation.return_value = mock_model_instance

        img = Image(backend, backend, field, "C3", metadata, flatfield_dict)

        # Verify segmentation was called for each timepoint
        assert mock_model_instance.eval.call_count == 3

        # Verify mask has correct shape (T, Y, X)
        assert img.n_mask.shape == (3, 128, 128)
        assert backend.field_masks[555].shape == (3, 1, 128, 128, 1)


class TestTimelapseNucleusCellLink:
    """Nucleus↔cell linking on timelapses, where cell labels change per frame.

    Two frames, two nuclei with constant (tracked) labels 5 and 7:

    - frame 0: nucleus 5 sits in cell 1, nucleus 7 sits in cell 2.
    - frame 1: the cell labels swap — nucleus 5 sits in cell 2 — and
      nucleus 7 has no cell at all.
    """

    @staticmethod
    def _props(keep_unmatched_nuclei: bool) -> ImageProperties:
        n_mask = np.zeros((2, 8, 8), dtype=np.uint32)
        c_mask = np.zeros((2, 8, 8), dtype=np.uint32)
        n_mask[:, 1:3, 1:3] = 5
        n_mask[:, 5:7, 5:7] = 7
        c_mask[0, 0:4, 0:4] = 1
        c_mask[0, 4:8, 4:8] = 2
        c_mask[1, 0:4, 0:4] = 2
        cyto_mask = c_mask * ((c_mask != 0) & (n_mask == 0))
        img = np.arange(2 * 8 * 8, dtype=np.float32).reshape(2, 8, 8)

        props = object.__new__(ImageProperties)
        props._image = MagicMock(
            n_mask=n_mask,
            c_mask=c_mask,
            cyto_mask=cyto_mask,
            img_dict={"DAPI": img},
            _nucleus_channel="DAPI",
            _cell_channel="DAPI",
        )
        props._keep_unmatched_nuclei = keep_unmatched_nuclei
        props._overlay = props._overlay_mask()
        return props

    def _data(self, keep_unmatched_nuclei: bool):
        props = self._props(keep_unmatched_nuclei)
        df = props._channel_data(
            "DAPI", ["label", "centroid", "intensity_mean"], ["area"]
        )
        return df.set_index(["label", "timepoint"]).sort_index()

    def test_overlay_is_keyed_per_timepoint(self):
        overlay = self._props(False)._overlay
        links = {
            (r.label, r.timepoint): r.Cyto_ID for r in overlay.itertuples()
        }
        assert links == {(5, 0): 1, (7, 0): 2, (5, 1): 2}

    def test_overlay_picks_majority_cell(self):
        props = self._props(False)
        # Nucleus 5 in frame 0: 1 px in cell 3, 3 px in cell 1.
        props._image.c_mask[0, 1, 1] = 3
        overlay = props._overlay_mask()
        row = overlay[(overlay.label == 5) & (overlay.timepoint == 0)]
        assert row.Cyto_ID.tolist() == [1]

    def test_cell_values_come_from_the_right_frame(self):
        df = self._data(False)
        assert df.loc[(5, 0), "Cyto_ID"] == 1
        assert df.loc[(5, 1), "Cyto_ID"] == 2
        # Cell 1 in frame 0 and cell 2 in frame 1 are both 4x4 = 16 px.
        assert df.loc[(5, 0), "area_cell"] == 16
        assert df.loc[(5, 1), "area_cell"] == 16

    def test_default_drops_nucleus_without_cell(self):
        df = self._data(False)
        assert (7, 1) not in df.index
        assert len(df) == 3

    def test_keep_unmatched_keeps_nucleus_with_nan_cell_columns(self):
        df = self._data(True)
        assert len(df) == 4
        row = df.loc[(7, 1)]
        assert row["Cyto_ID"] == 0
        assert np.isnan(row["area_cell"])
        assert np.isnan(row["area_cyto"])
        assert row["area_nucleus"] == 4
        # Matched rows are unchanged by keep mode.
        assert df.loc[(5, 1), "Cyto_ID"] == 2
        assert df["Cyto_ID"].dtype == np.int64


class TestDeviceDefaults:
    """No models configured: the default depends on the compute device."""

    @pytest.fixture(autouse=True)
    def _unconfigured(self, monkeypatch):
        from omero_screen import default_config

        monkeypatch.setattr(default_config, "MODEL_DICT", {})
        monkeypatch.setattr(default_config, "MODEL_OVERRIDE", None)

    @staticmethod
    def _device(monkeypatch, kind):
        import torch

        monkeypatch.setattr(
            "omero_screen.torch.get_device", lambda: torch.device(kind)
        )

    def test_cuda_uses_cellpose4(self, monkeypatch):
        from omero_screen.image_analysis import get_nucleus_model

        self._device(monkeypatch, "cuda")
        assert get_nucleus_model() == "cp4:cpsam"
        assert get_cell_model("RPE-1") == "cp4:cpsam"

    def test_mac_uses_stock_cellpose3_and_warns_once(self, monkeypatch):
        from loguru import logger

        from omero_screen import image_analysis

        self._device(monkeypatch, "mps")
        monkeypatch.setattr(image_analysis, "_warned_stock_models", False)
        messages = []
        handler = logger.add(messages.append, level="WARNING")
        try:
            assert image_analysis.get_nucleus_model() == "cp3:nuclei"
            assert get_cell_model("RPE-1") == "cp3:cyto3"
        finally:
            logger.remove(handler)
        assert len(messages) == 1
        assert "Make a model for your cells" in messages[0]

    def test_override_wins(self, monkeypatch):
        from omero_screen import default_config
        from omero_screen.image_analysis import get_nucleus_model

        monkeypatch.setattr(default_config, "MODEL_OVERRIDE", "cp3:cyto3")
        assert get_nucleus_model() == "cp3:cyto3"
        assert get_cell_model("RPE-1") == "cp3:cyto3"
