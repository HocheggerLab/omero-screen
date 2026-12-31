"""MetadataParser clears pre-namespace map annotations when writing (#8)."""

from typing import Any
from unittest.mock import MagicMock, patch

from omero_screen.constants import OmeroScreenNS
from omero_screen.metadata_parser import MetadataParser


def make_parser(plate: MagicMock) -> MetadataParser:
    """Build a MetadataParser around a mock plate, skipping the OMERO lookup."""
    parser = MetadataParser.__new__(MetadataParser)
    parser.conn = MagicMock()
    parser.plate_id = 1
    parser._get_plate = lambda: plate  # ty: ignore[invalid-assignment]
    return parser


def make_well(pos: str) -> MagicMock:
    """Return a mock well at the given position."""
    well = MagicMock(name=f"well-{pos}")
    well.getWellPos.return_value = pos
    return well


def test_add_channel_annotations_clears_unnamespaced() -> None:
    """Plate: METADATA and un-namespaced annotations go before the write."""
    plate = MagicMock(name="plate")
    parser = make_parser(plate)
    calls: list[tuple[str, Any]] = []
    with (
        patch(
            "omero_screen.metadata_parser.delete_map_annotations",
            side_effect=lambda conn, obj, ns=None: calls.append(("ns", ns)),
        ),
        patch(
            "omero_screen.metadata_parser.delete_unnamespaced_map_annotations",
            side_effect=lambda conn, obj: calls.append(("none", obj)),
        ),
        patch(
            "omero_screen.metadata_parser.add_map_annotations",
            side_effect=lambda conn, obj, data, ns=None: calls.append(
                ("add", ns)
            ),
        ),
    ):
        parser._add_channel_annotations({"DAPI": "0"})

    # Both deletions run before the write; only METADATA is cleared by ns.
    assert calls == [
        ("ns", OmeroScreenNS.METADATA),
        ("none", plate),
        ("add", OmeroScreenNS.METADATA),
    ]


def test_add_well_annotations_clears_unnamespaced_on_every_well() -> None:
    """Every well is cleaned, including wells absent from the sheet."""
    wells = [make_well("A1"), make_well("B1")]
    plate = MagicMock(name="plate")
    plate.listChildren.return_value = wells
    parser = make_parser(plate)
    with (
        patch("omero_screen.metadata_parser.delete_map_annotations") as d_ns,
        patch(
            "omero_screen.metadata_parser.delete_unnamespaced_map_annotations"
        ) as d_none,
        patch("omero_screen.metadata_parser.add_map_annotations") as add,
    ):
        # B1 is absent from the sheet (an Empty well): cleaned, not written.
        parser._add_well_annotations({"Well": ["A1"], "cell_line": ["RPE-1"]})

    assert [c.args[1] for c in d_none.call_args_list] == wells
    assert all(
        c.kwargs["ns"] == OmeroScreenNS.METADATA for c in d_ns.call_args_list
    )
    add.assert_called_once()
    assert add.call_args.args[1] is wells[0]
    assert add.call_args.args[2] == {"cell_line": "RPE-1"}
