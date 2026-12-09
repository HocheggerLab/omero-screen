"""``_save_results`` replaces only its own plate attachments (issue #120).

A re-run used to delete every file attachment on the plate, including the 4i
alignment tables and files attached by hand. The plate is an in-memory fake;
the real ``delete_file_attachment`` runs against it.
"""

from unittest.mock import MagicMock, patch

import pandas as pd
from omero.gateway import FileAnnotationWrapper

from omero_screen.loops import _save_results


class _FakePlate:
    """A plate whose file attachments live in a list."""

    OMERO_CLASS = "Plate"

    def __init__(self, names: list[str]) -> None:
        self.annotations: list[MagicMock] = []
        for name in names:
            self.add(name)

    def add(self, name: str) -> None:
        ann = MagicMock(spec=FileAnnotationWrapper)
        ann.getFile.return_value.getName.return_value = name
        ann._obj = ann
        ann.getParentLinks.return_value = []
        self.annotations.append(ann)

    def listAnnotations(self) -> list[MagicMock]:  # noqa: N802 (OMERO API)
        return list(self.annotations)

    def getId(self) -> int:  # noqa: N802 (OMERO API)
        return 1

    def names(self) -> set[str]:
        return {a.getFile().getName() for a in self.annotations}


def test_rerun_keeps_foreign_attachments() -> None:
    plate = _FakePlate(
        [
            # previous results of this pipeline
            "final_data.csv",
            "final_data_cc.csv",
            "quality_ctr.csv",
            "quality_ctr.png",
            "inference_mitotic.png",
            "inference_old_category.png",
            # written by 4i aggregation
            "alignment.csv",
            "sample_alignment.csv",
            "agg_data.csv",
            "mapping_gallery.png",
            # attached by hand
            "protocol.pdf",
        ]
    )
    conn = MagicMock()
    conn.getObject.return_value = plate
    conn.deleteObject.side_effect = plate.annotations.remove

    def attach(_conn, _data, obj, title, **_kw) -> None:
        obj.add(title)

    with (
        patch(
            "omero_screen.loops.attach_data",
            lambda c, d, o, t, **kw: attach(c, d, o, f"{t}.csv"),
        ),
        patch(
            "omero_screen.loops.attach_figure",
            lambda c, f, o, t: attach(c, f, o, f"{t}.png"),
        ),
        patch("omero_screen.loops.quality_control_fig", return_value=None),
    ):
        _save_results(
            conn,
            pd.DataFrame({"a": [1]}),
            pd.DataFrame({"a": [1]}),
            pd.DataFrame({"a": [1]}),
            {"mitotic": MagicMock()},
            MagicMock(plate_id=1),
        )

    # Foreign files survive; results are written once each; the stale
    # gallery from an old category is gone.
    assert plate.names() == {
        "alignment.csv",
        "sample_alignment.csv",
        "agg_data.csv",
        "mapping_gallery.png",
        "protocol.pdf",
        "final_data.csv",
        "final_data_cc.csv",
        "quality_ctr.csv",
        "quality_ctr.png",
        "inference_mitotic.png",
    }
    assert len(plate.annotations) == len(plate.names())
