"""``_save_results`` replaces only its own plate attachments (issue #120).

A re-run used to delete every file attachment on the plate, including the 4i
alignment tables and files attached by hand. The plate's files live in an
in-memory store; that ``OmeroBackend.delete_files`` keeps foreign files on a
real plate's attachments is tested in test_omero_backend.py.
"""

from unittest.mock import MagicMock, patch

import pandas as pd

from omero_screen.loops import _save_results
from tests.unit_tests.omero_screen_tests.memory_backend import MemoryBackend


def test_rerun_keeps_foreign_attachments() -> None:
    store = MemoryBackend()
    plate = store.files.setdefault(None, {})
    for name in (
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
    ):
        plate[name] = "old"

    with patch(
        "omero_screen.loops.quality_control_fig", return_value=MagicMock()
    ):
        _save_results(
            store,
            pd.DataFrame({"a": [1]}),
            pd.DataFrame({"a": [1]}),
            pd.DataFrame({"a": [1]}),
            {"mitotic": MagicMock()},
        )

    # Foreign files survive; results are written once each; the stale
    # gallery from an old category is gone.
    assert store.names() == {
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
    # The pipeline's own files were replaced, the foreign ones untouched.
    for name in ("final_data.csv", "quality_ctr.png", "inference_mitotic.png"):
        assert not isinstance(plate[name], str)
    assert plate["protocol.pdf"] == "old"
    assert plate["sample_alignment.csv"] == "old"
