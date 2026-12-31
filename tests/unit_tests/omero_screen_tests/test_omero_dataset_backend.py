"""``OmeroDatasetBackend`` stores a Dataset run in the agreed OMERO layout.

A Dataset's images are its units: conditions on each Image (namespace
``omero-screen/metadata``, next to the annotations that point the image at
its masks and MIP, which must survive), channels and results on the Dataset,
masks in an analysis dataset ``<name>_masks`` in a parallel project. The connection is mocked.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from omero.gateway import MapAnnotationWrapper
from omero_utils.message import MetadataValidationError

from omero_screen.backends.base import DATASET, ImageMeta, UnitInfo
from omero_screen.backends.omero import (
    OmeroDatasetBackend,
    check_uniform_images,
)
from omero_screen.constants import OmeroScreenNS
from omero_screen.plate_dataset import PlateDataset

MODULE = "omero_screen.backends.omero"


def _unit(key: str) -> UnitInfo:
    return UnitInfo(key, int(key))


def _rval(value: object) -> SimpleNamespace:
    return SimpleNamespace(val=value)


def _map_ann(values: dict[str, str]) -> MagicMock:
    ann = MagicMock(spec=MapAnnotationWrapper)
    ann.getValue.return_value = list(values.items())
    ann._obj = f"ann:{sorted(values)}"
    return ann


def _image(image_id: int, anns: list[MagicMock] | None = None) -> MagicMock:
    image = MagicMock()
    image.getId.return_value = image_id
    image.getName.return_value = f"img{image_id}"
    image.listAnnotations.return_value = anns or []
    return image


def _backend(images: list[MagicMock]) -> tuple[OmeroDatasetBackend, MagicMock]:
    """A backend over dataset 5 holding ``images`` (analysis dataset 7)."""
    conn = MagicMock()
    dataset = MagicMock()
    dataset.getName.return_value = "acq"
    dataset.listChildren.return_value = images
    by_id = {int(i.getId()): i for i in images}

    def get_object(kind: str, obj_id: int) -> MagicMock:
        if kind == "Dataset":
            return dataset
        if kind == "Image":
            return by_id[obj_id]
        raise AssertionError(kind)

    conn.getObject.side_effect = get_object
    backend = OmeroDatasetBackend(conn, 5)
    backend.__dict__["dataset_id"] = 7
    return backend, conn


def test_run_is_the_dataset() -> None:
    backend, conn = _backend([_image(1)])
    info = backend.run_info()
    assert (info.run_id, info.name, info.kind) == (5, "acq", DATASET)
    assert backend._target(None) is conn.getObject("Dataset", 5)


def test_images_are_units_in_id_order() -> None:
    backend, conn = _backend([_image(12), _image(3)])
    conn.getQueryService.return_value.projection.return_value = [
        [_rval(i), _rval(1), _rval(1), _rval(3), _rval(20), _rval(30)]
        for i in (3, 12)
    ]
    units = backend.units()
    assert [u.key for u in units] == ["3", "12"]
    assert backend.unit_keys() == ["3", "12"]
    unit = units[0]
    assert (unit.unit_id, unit.label) == (3, "img3")
    (field,) = unit.fields
    assert (field.image_id, field.index, field.position) == (3, 0, None)
    assert (field.size_c, field.size_y, field.size_x) == (3, 20, 30)
    assert [u.key for u in backend.units(["12"])] == ["12"]


def test_unit_files_go_on_the_image() -> None:
    image = _image(3)
    backend, _ = _backend([image])
    assert backend._target(_unit("3")) is image
    with pytest.raises(KeyError, match="Image 4 is not in dataset 5"):
        backend._unit_object("4")


def test_conditions_leave_out_the_mask_pointers() -> None:
    image = _image(
        3,
        [
            _map_ann({"cell_line": "RPE-1"}),
            _map_ann({"Segmentation_Mask": "99"}),
            _map_ann({"MIP": "98"}),
        ],
    )
    backend, _ = _backend([image])
    assert backend.read_unit_metadata() == {"3": {"cell_line": "RPE-1"}}
    image.listAnnotations.assert_called_with(ns=OmeroScreenNS.METADATA)


def test_writing_conditions_keeps_the_mask_pointers() -> None:
    old = _map_ann({"cell_line": "U2OS"})
    pointer = _map_ann({"Segmentation_Mask": "99"})
    annotated, unlisted = _image(3, [old, pointer]), _image(4, [pointer])
    backend, conn = _backend([annotated, unlisted])
    with patch(f"{MODULE}.add_map_annotations") as add:
        backend.write_unit_metadata({"3": {"cell_line": "RPE-1"}})
    conn.deleteObject.assert_called_once_with(old._obj)
    add.assert_called_once_with(
        conn, annotated, {"cell_line": "RPE-1"}, ns=OmeroScreenNS.METADATA
    )


def test_condition_names_cannot_be_pointer_keys() -> None:
    backend, _ = _backend([_image(3)])
    with pytest.raises(MetadataValidationError, match="reserved.*MIP"):
        backend.write_unit_metadata({"3": {"cell_line": "x", "MIP": "1"}})


def _meta_rows(*rows: tuple[int, int, float | None]) -> list[list]:
    return [
        [_rval(i), _rval(c), None if p is None else _rval(p), _rval(p)]
        for i, c, p in rows
    ]


def test_image_meta_from_uniform_images() -> None:
    backend, conn = _backend([_image(4), _image(3)])
    query = conn.getQueryService.return_value
    query.projection.side_effect = [
        _meta_rows((3, 3, 0.598), (4, 3, 0.598)),
        [],
    ]
    assert backend.first_image_meta() == ImageMeta(3, 0.598, 0.598)


def test_images_that_differ_are_listed() -> None:
    backend, conn = _backend([_image(3), _image(4)])
    query = conn.getQueryService.return_value
    query.projection.side_effect = [_meta_rows((3, 3, 0.6), (4, 2, 0.6)), []]
    with pytest.raises(MetadataValidationError, match=r"differ: 4 \(C=2"):
        backend.first_image_meta()


def test_plate_images_are_refused() -> None:
    backend, conn = _backend([_image(3)])
    query = conn.getQueryService.return_value
    query.projection.side_effect = [_meta_rows((3, 3, 0.6)), [[_rval(3)]]]
    with pytest.raises(MetadataValidationError, match="belong to a plate: 3"):
        backend.first_image_meta()


def test_empty_dataset_has_no_image_meta() -> None:
    backend, _ = _backend([])
    assert backend.first_image_meta() is None


def test_uniform_check_compares_to_a_thousandth() -> None:
    check_uniform_images(
        {1: ImageMeta(3, 0.5981, 0.5981), 2: ImageMeta(3, 0.5984, 0.5984)}, 5
    )
    with pytest.raises(MetadataValidationError, match="pixel size 1.2"):
        check_uniform_images(
            {1: ImageMeta(3, 0.6, 0.6), 2: ImageMeta(3, 1.2, 1.2)}, 5
        )


# --------------------------------------------------------------------------
# The analysis dataset
# --------------------------------------------------------------------------


def test_analysis_dataset_is_created_for_the_dataset() -> None:
    backend = OmeroDatasetBackend(MagicMock(), 5)
    with patch("omero_screen.plate_dataset.PlateDataset") as plate_dataset:
        plate_dataset.return_value.dataset_id = 21
        assert backend.dataset_id == 21
    plate_dataset.assert_called_once_with(backend.conn, 5, "Dataset")


def _named(name: str, parents: list[str] | None = None) -> MagicMock:
    """An OMERO object named ``name`` with parents named ``parents``."""
    obj = MagicMock()
    obj.getName.return_value = name
    obj.listParents.return_value = [_named(p) for p in parents or []]
    return obj


def _plate_dataset(object_type: str, run: MagicMock) -> PlateDataset:
    conn = MagicMock()
    conn.getObject.return_value = run
    with patch.object(PlateDataset, "_create_dataset", return_value=1):
        return PlateDataset(conn, 5, object_type)


def test_plate_analysis_dataset_is_named_by_id_in_screens() -> None:
    """Plates keep their layout: analysis dataset <plate id> in Screens."""
    pd_ = _plate_dataset("Plate", _named("my plate"))
    assert (pd_.dataset_name, pd_.project_name) == ("5", "Screens")


def test_dataset_analysis_dataset_mirrors_its_project() -> None:
    """Dataset 'exp1' in project 'proj' -> 'exp1_masks' in 'proj_omero-screen'."""
    pd_ = _plate_dataset("Dataset", _named("exp1", ["proj"]))
    assert pd_.dataset_name == "exp1_masks"
    assert pd_.project_name == "proj_omero-screen"


@pytest.mark.parametrize("parents", [[], ["a", "b"]])
def test_dataset_outside_one_project_uses_the_fallback_project(
    parents: list[str],
) -> None:
    """A Dataset in no project or several uses omero-screen datasets."""
    pd_ = _plate_dataset("Dataset", _named("exp1", parents))
    assert pd_.project_name == "omero-screen datasets"


@pytest.mark.parametrize(
    ("source", "ours"), [("5", True), ("6", False), (None, False)]
)
def test_dataset_analysis_dataset_is_matched_by_its_source(
    source: str | None, ours: bool
) -> None:
    """Two source Datasets with one name do not share an analysis dataset."""
    pd_ = _plate_dataset("Dataset", _named("exp1", ["proj"]))
    anns = {} if source is None else {"Source Dataset": source}
    with patch(
        "omero_screen.plate_dataset.parse_annotations", return_value=anns
    ):
        assert pd_._is_ours(MagicMock()) is ours


def test_new_dataset_analysis_dataset_records_its_source() -> None:
    """A new analysis dataset is annotated with its source Dataset id."""
    conn = MagicMock()
    conn.getObject.return_value = _named("exp1", ["proj"])
    conn.getObjects.return_value = []
    conn.getUpdateService.return_value.saveAndReturnObject.return_value.getId.return_value.val = 77
    with (
        patch.object(PlateDataset, "_create_dataset", return_value=1),
        patch("omero_screen.plate_dataset.add_map_annotations") as add,
    ):
        pd_ = PlateDataset(conn, 5, "Dataset")
        assert pd_._find_or_create_dataset(3) == 77
    assert add.call_args.args[2] == {"Source Dataset": 5}


def test_analysis_dataset_annotation_is_read_from_the_dataset() -> None:
    conn = MagicMock()
    with patch(
        "omero_screen.plate_dataset.parse_annotations",
        return_value={"Dataset": "21"},
    ):
        assert PlateDataset(conn, 5, "Dataset").dataset_id == 21
    conn.getObject.assert_any_call("Dataset", 5)
