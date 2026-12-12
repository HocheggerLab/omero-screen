"""Namespace handling in omero_utils.map_anns, with mocked OMERO objects (#8)."""

from collections.abc import Iterator
from unittest.mock import MagicMock

import pytest
from loguru import logger
from omero.gateway import BlitzGateway, MapAnnotationWrapper
from omero_utils.map_anns import (
    delete_unnamespaced_map_annotations,
    parse_annotations,
)

METADATA_NS = "omero-screen/metadata"


def make_map_ann(values: dict[str, str], ns: str | None) -> MagicMock:
    """Return a mock map annotation with the given key-value pairs and namespace."""
    ann = MagicMock(spec=MapAnnotationWrapper)
    ann.getNs.return_value = ns
    ann.getValue.return_value = list(values.items())
    ann._obj = MagicMock(name=f"obj-{ns}")
    return ann


class FakeObject:
    """Minimal stand-in for a BlitzObjectWrapper holding annotations."""

    OMERO_CLASS = "Well"

    def __init__(self, anns: list[MagicMock]) -> None:
        """Hold the given annotations."""
        self.anns = anns

    def getId(self) -> int:
        """Return a fixed object id."""
        return 7

    def listAnnotations(self, ns: str | None = None) -> list[MagicMock]:
        """Return all annotations, or those in ``ns`` (like OMERO)."""
        if ns is None:
            return list(self.anns)
        return [a for a in self.anns if a.getNs() == ns]


def fake_conn(obj: FakeObject) -> MagicMock:
    """Return a mock connection whose deleteObject removes from ``obj``."""
    conn = MagicMock(spec=BlitzGateway)

    def delete(model_obj: MagicMock) -> None:
        obj.anns = [a for a in obj.anns if a._obj is not model_obj]

    conn.deleteObject.side_effect = delete
    return conn


@pytest.fixture
def warnings() -> Iterator[list[str]]:
    """Collect loguru WARNING messages."""
    messages: list[str] = []
    handler = logger.add(messages.append, level="WARNING")
    yield messages
    logger.remove(handler)


@pytest.fixture
def infos() -> Iterator[list[str]]:
    """Collect loguru INFO messages."""
    messages: list[str] = []
    handler = logger.add(messages.append, level="INFO")
    yield messages
    logger.remove(handler)


# -------------------- delete_unnamespaced_map_annotations --------------------


@pytest.mark.parametrize("empty_ns", [None, ""])
def test_delete_unnamespaced_removes_only_unnamespaced(
    empty_ns: str | None, infos: list[str]
) -> None:
    """Only map annotations with no namespace are deleted, and logged."""
    stale = make_map_ann({"clone": "WT"}, empty_ns)
    current = make_map_ann({"clone": "control"}, METADATA_NS)
    other = make_map_ann({"dataset": "12"}, "omero-screen/dataset")
    client = make_map_ann(
        {"note": "x"}, "openmicroscopy.org/omero/client/mapAnnotation"
    )
    obj = FakeObject([stale, current, other, client])
    conn = fake_conn(obj)

    removed = delete_unnamespaced_map_annotations(conn, obj)

    assert removed == 1
    conn.deleteObject.assert_called_once_with(stale._obj)
    assert obj.anns == [current, other, client]
    assert any("Removed 1 un-namespaced" in m and "Well:7" in m for m in infos)


def test_delete_unnamespaced_ignores_non_map_annotations(
    infos: list[str],
) -> None:
    """Non-map annotations without a namespace are left alone."""
    file_ann = MagicMock()  # not a MapAnnotationWrapper
    file_ann.getNs.return_value = None
    obj = FakeObject([file_ann])
    conn = fake_conn(obj)

    assert delete_unnamespaced_map_annotations(conn, obj) == 0
    conn.deleteObject.assert_not_called()
    assert not any("un-namespaced" in m for m in infos)


# -------------------- parse_annotations --------------------


def test_parse_annotations_scoped_reads_one_namespace(
    warnings: list[str],
) -> None:
    """A scoped read returns only that namespace and never warns."""
    obj = FakeObject(
        [
            make_map_ann({"clone": "control"}, METADATA_NS),
            make_map_ann({"clone": "WT"}, None),
        ]
    )
    assert parse_annotations(obj, ns=METADATA_NS) == {"clone": "control"}
    assert warnings == []


def test_parse_annotations_unscoped_warns_on_conflict(
    warnings: list[str],
) -> None:
    """An unscoped read still merges but warns about conflicting keys."""
    obj = FakeObject(
        [
            make_map_ann(
                {"cell_line": "RPE-1", "clone": "control"}, METADATA_NS
            ),
            make_map_ann({"cell_line": "RPE-1", "clone": "WT"}, None),
        ]
    )
    # Backward compatible: still merges, the annotation read last wins.
    assert parse_annotations(obj) == {"cell_line": "RPE-1", "clone": "WT"}
    assert len(warnings) == 1
    assert "'clone'" in warnings[0]
    assert "cell_line" not in warnings[0]
    assert METADATA_NS in warnings[0] and "<none>" in warnings[0]


@pytest.mark.parametrize(
    "anns",
    [
        # one namespace only
        [({"DAPI": "0"}, None)],
        # disjoint keys across namespaces
        [({"DAPI": "0"}, None), ({"dataset": "12"}, "omero-screen/dataset")],
        # same key, same value across namespaces
        [({"DAPI": "0"}, None), ({"DAPI": "0"}, METADATA_NS)],
        # None and "" are the same (absent) namespace
        [({"DAPI": "0"}, None), ({"DAPI": "1"}, "")],
    ],
)
def test_parse_annotations_unscoped_silent_without_conflict(
    anns: list[tuple[dict[str, str], str | None]], warnings: list[str]
) -> None:
    """An unscoped read without cross-namespace conflicts is silent."""
    obj = FakeObject([make_map_ann(values, ns) for values, ns in anns])
    parse_annotations(obj)
    assert warnings == []
