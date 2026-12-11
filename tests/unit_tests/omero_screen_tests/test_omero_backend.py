"""``OmeroBackend`` keeps the OMERO storage layout of earlier versions.

The pipeline reaches OMERO only through :class:`OmeroBackend`, so these
tests guard the rule that nothing changes on the server: the same mask
names and annotation keys, the same attachments, the same provenance
annotation. The connection is mocked, and so are the ``omero_utils``
helpers as imported into :mod:`omero_screen.backends.omero`. The analysis
Dataset is never created: ``dataset_id`` is set directly.
"""

from __future__ import annotations

from unittest.mock import MagicMock, call, patch

import numpy as np
import pytest
from omero.gateway import FileAnnotationWrapper

from omero_screen.backends.base import UnitInfo
from omero_screen.backends.omero import OmeroBackend
from omero_screen.constants import OmeroScreenNS
from tests.unit_tests.omero_screen_tests.memory_backend import make_field

MODULE = "omero_screen.backends.omero"


def _backend(conn: MagicMock | None = None) -> OmeroBackend:
    """A backend over plate 1 whose analysis Dataset is 7."""
    backend = OmeroBackend(conn or MagicMock(), 1)
    backend.__dict__["dataset_id"] = 7
    return backend


def _image(name: str, image_id: int) -> MagicMock:
    image = MagicMock()
    image.getName.return_value = name
    image.getId.return_value = image_id
    return image


def _conn_with_dataset(images: list[MagicMock]) -> MagicMock:
    """A connection whose analysis Dataset holds ``images``."""
    conn = MagicMock()
    dataset = MagicMock()
    dataset.listChildren.return_value = images

    def get_object(kind: str, obj_id: int) -> MagicMock:
        if kind == "Dataset":
            assert obj_id == 7
            return dataset
        return MagicMock(name=f"{kind}:{obj_id}")

    conn.getObject.side_effect = get_object
    conn.dataset = dataset
    return conn


# --------------------------------------------------------------------------
# Per-field and stitched masks
# --------------------------------------------------------------------------


def test_save_field_masks_uploads_with_the_default_names() -> None:
    """Per-field masks go up as ``<id>_segmentation`` (upload_masks defaults)."""
    conn = MagicMock()
    backend = _backend(conn)
    n, c = np.ones((1, 4, 4)), np.ones((1, 4, 4))
    with patch(f"{MODULE}.upload_masks") as upload:
        backend.save_field_masks(make_field(11), n, c)
    image = conn.getObject.return_value
    conn.getObject.assert_called_once_with("Image", 11)
    upload.assert_called_once_with(conn, 7, image, n, c)


def test_save_stitched_masks_use_the_stitched_names() -> None:
    """Stitched tiles keep their own suffix and annotation key."""
    conn = MagicMock()
    backend = _backend(conn)
    n = np.ones((1, 4, 4))
    with patch(f"{MODULE}.upload_masks") as upload:
        backend.save_field_masks(make_field(11), n, None, stitched=True)
    upload.assert_called_once_with(
        conn,
        7,
        conn.getObject.return_value,
        n,
        None,
        name_suffix="_stitched_segmentation",
        annotation_key="Stitched_Segmentation_Mask",
    )


def test_load_field_masks_finds_the_mask_by_name() -> None:
    """``<id>_segmentation`` is found; the stitched mask is not."""
    conn = _conn_with_dataset(
        [
            _image("11_stitched_segmentation", 100),
            _image("11_segmentation", 101),
            _image("12_segmentation", 102),
        ]
    )
    masks = np.ones((1, 1, 4, 4, 1))
    with patch(f"{MODULE}.get_image", return_value=(None, masks)) as get:
        assert _backend(conn).load_field_masks(make_field(11)) is masks
    get.assert_called_once_with(conn, 101)


def test_load_field_masks_takes_the_most_recent_duplicate() -> None:
    """Of several masks with the same name, the highest id is used."""
    conn = _conn_with_dataset(
        [
            _image("11_segmentation", 105),
            _image("11_segmentation", 109),
            _image("11_segmentation", 103),
        ]
    )
    with patch(f"{MODULE}.get_image", return_value=(None, None)) as get:
        _backend(conn).load_field_masks(make_field(11))
    get.assert_called_once_with(conn, 109)


def test_load_field_masks_without_a_mask_is_none() -> None:
    """A field without a stored mask gives None and no download."""
    conn = _conn_with_dataset([_image("12_segmentation", 102)])
    with patch(f"{MODULE}.get_image") as get:
        assert _backend(conn).load_field_masks(make_field(11)) is None
    get.assert_not_called()


def test_mask_lookups_list_the_dataset_once_until_it_changes() -> None:
    """The Dataset index is cached, and rebuilt after a save."""
    conn = _conn_with_dataset(
        [_image("11_segmentation", 101), _image("12_segmentation", 102)]
    )
    backend = _backend(conn)
    with (
        patch(f"{MODULE}.get_image", return_value=(None, None)),
        patch(f"{MODULE}.upload_masks"),
    ):
        for image_id in (11, 12, 13):
            backend.load_field_masks(make_field(image_id))
        assert backend.segmented_field_ids() == {11, 12}
        assert conn.dataset.listChildren.call_count == 1

        # A save changes the Dataset, so the next lookup lists it again.
        backend.save_field_masks(make_field(13), np.ones((1, 4, 4)), None)
        backend.load_field_masks(make_field(13))
        assert conn.dataset.listChildren.call_count == 2


def test_segmented_field_ids_counts_per_field_masks_only() -> None:
    """Stitched masks, MIPs and the flatfield image are not segmentations."""
    conn = _conn_with_dataset(
        [
            _image("11_segmentation", 101),
            _image("12_stitched_segmentation", 102),
            _image("MIP_5", 103),
            _image("1_flatfield_masks", 104),
            _image("14_segmentation", 105),
        ]
    )
    assert _backend(conn).segmented_field_ids() == {11, 14}


def test_load_stitched_masks_follows_the_annotations() -> None:
    """Tiles are fetched via each field's Stitched_Segmentation_Mask key."""
    conn = MagicMock()
    unit = UnitInfo("A1", 1, (make_field(11), make_field(12, index=1)))
    anns = {11: {"Stitched_Segmentation_Mask": "201"}}
    anns[12] = {"Stitched_Segmentation_Mask": "202"}
    conn.getObject.side_effect = lambda kind, i: MagicMock(image_id=i)
    tiles = ([np.ones((1, 4, 4))] * 2, [None, None])
    with (
        patch(
            f"{MODULE}.parse_annotations",
            side_effect=lambda image, ns: anns[image.image_id],
        ) as parse,
        patch(
            f"{MODULE}.fetch_stitched_field_masks_trange", return_value=tiles
        ) as fetch,
    ):
        assert _backend(conn).load_stitched_masks(unit, [0, 1]) is tiles
    assert all(
        c.kwargs["ns"] == OmeroScreenNS.METADATA for c in parse.call_args_list
    )
    fetch.assert_called_once_with(conn, [201, 202], source_ids=[11, 12])


def test_load_stitched_masks_without_the_annotation_raises_key_error() -> None:
    """A field never processed in stitched mode raises KeyError."""
    unit = UnitInfo("A1", 1, (make_field(11), make_field(12, index=1)))
    with (
        patch(
            f"{MODULE}.parse_annotations",
            side_effect=[{"Stitched_Segmentation_Mask": "201"}, {}],
        ),
        patch(f"{MODULE}.fetch_stitched_field_masks_trange") as fetch,
        pytest.raises(
            KeyError,
            match="Field image 12 has no 'Stitched_Segmentation_Mask'",
        ),
    ):
        _backend().load_stitched_masks(unit, [0, 1])
    fetch.assert_not_called()


def test_delete_masks_passes_the_image_ids() -> None:
    """All masks, or only those of the given images, are deleted."""
    conn = MagicMock()
    backend = _backend(conn)
    with patch(f"{MODULE}.delete_masks") as delete:
        backend.delete_masks()
        backend.delete_masks({11, 12})
    assert delete.call_args_list == [
        call(conn, 7, image_ids=None),
        call(conn, 7, image_ids={11, 12}),
    ]


# --------------------------------------------------------------------------
# Reading pixels
# --------------------------------------------------------------------------


def test_read_field_z_projects_a_stack_through_the_stored_mip() -> None:
    """A Z-stack is projected through parse_mip, then sliced."""
    conn = MagicMock()
    mip = np.arange(2 * 1 * 4 * 4 * 3).reshape(2, 1, 4, 4, 3)
    field = make_field(11, shape=(2, 5, 4, 4, 3))
    with (
        patch(f"{MODULE}.parse_mip", return_value=mip) as parse_mip,
        patch(f"{MODULE}.get_image") as get,
    ):
        backend = _backend(conn)
        assert backend.read_field(field, z_project=True) is mip
        part = backend.read_field(field, t=1, c=2, z_project=True)
    parse_mip.assert_called_with(conn, 11, 7)
    get.assert_not_called()
    np.testing.assert_array_equal(part, mip[1:2, ..., 2:3])


def test_read_field_of_a_single_plane_does_not_make_a_mip() -> None:
    """A single plane is read as it is; no MIP is created."""
    conn = MagicMock()
    pixels = np.ones((1, 1, 4, 4, 2))
    with (
        patch(f"{MODULE}.parse_mip") as parse_mip,
        patch(f"{MODULE}.get_image", return_value=(None, pixels)) as get,
    ):
        out = _backend(conn).read_field(make_field(11), z_project=True)
    assert out is pixels
    parse_mip.assert_not_called()
    get.assert_called_once_with(conn, 11)


def test_read_field_of_one_plane_uses_xyzct_coordinates() -> None:
    """Sub-volume reads pass XYZCT start coordinates and lengths."""
    conn = MagicMock()
    field = make_field(11, shape=(6, 3, 40, 50, 4))  # T, Z, Y, X, C
    with patch(f"{MODULE}.get_image", return_value=(None, None)) as get:
        backend = _backend(conn)
        backend.read_field(field, t=5, c=2)
        backend.read_field(field, t=3)
    assert get.call_args_list == [
        call(
            conn,
            11,
            start_coords=(0, 0, 0, 2, 5),
            axis_lengths=(50, 40, 3, 1, 1),
        ),
        call(
            conn,
            11,
            start_coords=(0, 0, 0, 0, 3),
            axis_lengths=(50, 40, 3, 4, 1),
        ),
    ]


# --------------------------------------------------------------------------
# Attachments and provenance
# --------------------------------------------------------------------------


class _FakePlate:
    """A plate whose file attachments live in a list."""

    OMERO_CLASS = "Plate"

    def __init__(self, names: list[str]) -> None:
        self.annotations: list[MagicMock] = []
        for i, name in enumerate(names):
            ann = MagicMock(spec=FileAnnotationWrapper)
            ann.getFile.return_value.getName.return_value = name
            ann.getId.return_value = i
            ann._obj = ann
            ann.getParentLinks.return_value = []
            self.annotations.append(ann)

    def listAnnotations(self) -> list[MagicMock]:  # noqa: N802 (OMERO API)
        return list(self.annotations)

    def getId(self) -> int:  # noqa: N802 (OMERO API)
        return 1

    def names(self) -> set[str]:
        return {a.getFile().getName() for a in self.annotations}


def test_delete_files_by_name_keeps_foreign_attachments() -> None:
    """The real ``delete_file_attachment`` runs against a fake plate."""
    plate = _FakePlate(
        [
            "final_data.csv",
            "sample_final_data.csv",
            "quality_ctr.png",
            "alignment.csv",
            "protocol.pdf",
        ]
    )
    conn = MagicMock()
    conn.getObject.return_value = plate
    conn.deleteObject.side_effect = plate.annotations.remove

    _backend(conn).delete_files(
        None, names={"final_data.csv", "quality_ctr.png"}
    )

    conn.getObject.assert_called_with("Plate", 1)
    assert plate.names() == {
        "sample_final_data.csv",
        "alignment.csv",
        "protocol.pdf",
    }


def test_delete_files_combines_prefix_and_suffix() -> None:
    """A file is deleted only if it passes every filter."""
    plate = _FakePlate(
        ["inference_a.png", "inference_b.csv", "A1.png", "protocol.pdf"]
    )
    conn = MagicMock()
    conn.getObject.return_value = plate
    conn.deleteObject.side_effect = plate.annotations.remove

    _backend(conn).delete_files(
        None, starts_with="inference_", ends_with=".png"
    )

    assert plate.names() == {"inference_b.csv", "A1.png", "protocol.pdf"}


def test_load_table_reads_the_attachment_by_exact_name() -> None:
    """Tables are found by their full name, not by suffix."""
    plate = _FakePlate(["sample_final_data.csv", "final_data.csv"])
    conn = MagicMock()
    conn.getObject.return_value = plate
    with patch(
        f"{MODULE}.parse_csv_data", side_effect=lambda a: a.getFile().getName()
    ):
        backend = _backend(conn)
        assert backend.load_table(None, "final_data.csv") == "final_data.csv"
        assert backend.load_table(None, "data.csv") is None


def test_tables_and_figures_go_to_the_well() -> None:
    """A unit target attaches to the Well at its position."""
    conn = MagicMock()
    well = MagicMock()
    well.getWellPos.return_value = "B2"
    conn.getObject.return_value.listChildren.return_value = [well]
    df, fig = MagicMock(), MagicMock()
    unit = UnitInfo("B2", 5)
    with (
        patch(f"{MODULE}.attach_data") as attach_data,
        patch(f"{MODULE}.attach_figure") as attach_figure,
    ):
        backend = _backend(conn)
        backend.save_table(unit, "data", df, cols=["a"])
        backend.save_figure(unit, "B2", fig)
    attach_data.assert_called_once_with(conn, df, well, "data", cols=["a"])
    attach_figure.assert_called_once_with(conn, fig, well, "B2")


def test_write_provenance_replaces_the_plate_annotation() -> None:
    """The previous annotation is deleted before the new one is added."""
    conn = MagicMock()
    plate = conn.getObject.return_value
    calls = MagicMock()
    with (
        patch(f"{MODULE}.delete_map_annotations", calls.delete),
        patch(f"{MODULE}.add_map_annotations", calls.add),
    ):
        _backend(conn).write_provenance(
            [None], {"version omero-screen": "1.0"}
        )
    assert calls.mock_calls == [
        call.delete(conn, plate, ns=OmeroScreenNS.PROVENANCE),
        call.add(
            conn,
            plate,
            {"version omero-screen": "1.0"},
            ns=OmeroScreenNS.PROVENANCE,
        ),
    ]


def test_write_provenance_on_wells_leaves_the_plate() -> None:
    """A --well run records provenance on the wells only."""
    conn = MagicMock()
    plate = conn.getObject.return_value
    wells = {}
    for pos in ("A1", "A2", "B1"):
        wells[pos] = MagicMock()
        wells[pos].getWellPos.return_value = pos
    plate.listChildren.return_value = list(wells.values())
    with (
        patch(f"{MODULE}.delete_map_annotations") as delete,
        patch(f"{MODULE}.add_map_annotations") as add,
    ):
        _backend(conn).write_provenance(
            [UnitInfo("A1", 1), UnitInfo("B1", 3)], {"v": "1"}
        )
    assert [c.args[1] for c in add.call_args_list] == [
        wells["A1"],
        wells["B1"],
    ]
    assert [c.args[1] for c in delete.call_args_list] == [
        wells["A1"],
        wells["B1"],
    ]
    assert all(
        c.kwargs["ns"] == OmeroScreenNS.PROVENANCE for c in add.call_args_list
    )


def test_read_provenance_reads_the_provenance_namespace() -> None:
    """Provenance is the map annotation in its own namespace."""
    conn = MagicMock()
    with patch(
        f"{MODULE}.parse_annotations", return_value={"v": "1"}
    ) as parse:
        assert _backend(conn).read_provenance(None) == {"v": "1"}
    parse.assert_called_once_with(
        conn.getObject.return_value, ns=OmeroScreenNS.PROVENANCE
    )
