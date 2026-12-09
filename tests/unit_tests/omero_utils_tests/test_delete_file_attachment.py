"""Unit tests for the file-name filters of ``delete_file_attachment``.

OMERO objects are mocked: an attachment is deleted when ``conn.deleteObject``
receives its ``_obj``, so the tests read the deleted names back from the calls.
"""

from unittest.mock import MagicMock

import pytest
from omero.gateway import FileAnnotationWrapper
from omero_utils.attachments import delete_file_attachment

NAMES = [
    "final_data.csv",
    "alignment.csv",
    "sample_alignment.csv",
    "inference_mitotic.png",
    "quality_ctr.png",
    "protocol.pdf",
]


def _annotation(name: str) -> MagicMock:
    ann = MagicMock(spec=FileAnnotationWrapper)
    ann.getFile.return_value.getName.return_value = name
    ann._obj = f"ann:{name}"
    link = MagicMock()
    link._obj = f"link:{name}"
    ann.getParentLinks.return_value = [link]
    return ann


def _deleted(**filters: object) -> set[str]:
    """Run the delete over NAMES and return the names whose annotation went."""
    conn = MagicMock()
    obj = MagicMock()
    obj.OMERO_CLASS = "Plate"
    obj.listAnnotations.return_value = [_annotation(n) for n in NAMES]
    delete_file_attachment(conn, obj, **filters)  # type: ignore[arg-type]
    gone = [c.args[0] for c in conn.deleteObject.call_args_list]
    return {g.removeprefix("ann:") for g in gone if g.startswith("ann:")}


def test_no_filter_deletes_everything() -> None:
    """Unchanged default: without a filter every file attachment goes."""
    assert _deleted() == set(NAMES)


def test_suffix_also_matches_longer_names() -> None:
    """The documented pitfall that ``names`` exists to avoid."""
    assert _deleted(ends_with="alignment.csv") == {
        "alignment.csv",
        "sample_alignment.csv",
    }


def test_names_match_exactly() -> None:
    assert _deleted(names={"alignment.csv", "final_data.csv"}) == {
        "alignment.csv",
        "final_data.csv",
    }


def test_prefix_and_suffix_combine() -> None:
    assert _deleted(starts_with="inference_", ends_with=".png") == {
        "inference_mitotic.png"
    }


@pytest.mark.parametrize(
    "filters",
    [{"names": set()}, {"names": {"missing.csv"}}, {"starts_with": "zzz"}],
)
def test_filters_that_match_nothing_delete_nothing(
    filters: dict[str, object],
) -> None:
    assert _deleted(**filters) == set()
