"""Track Review: the automatic outcome follows the curated track (#117)."""

import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import MagicMock

import pandas as pd
import pytest
from omero_screen_napari.review.session import ReviewSession
from omero_screen_napari.review_queue import read_queue
from omero_screen_track import corrections
from omero_screen_track import review_queue as rq
from omero_screen_track.edit import EditLog
from omero_screen_track.fate import FucciWalker


def _det() -> pd.DataFrame:
    """Three moving G1 cells; cell 2 jumps 150 px at t10 and goes on as raw id 50."""
    rows = []
    for c in (1, 2, 3):
        for t in range(30):
            label = 50 if c == 2 and t >= 10 else c
            y = 100.0 + 300 * c + (150.0 if label == 50 else 0.0)
            rows.append((t, label, 0, 400.0, y, 100.0 + 10 * t))
    df = pd.DataFrame(
        rows,
        columns=[
            "timepoint",
            "track_id_raw",
            "parent_track_id_raw",
            "area",
            "y",
            "x",
        ],
    )
    df["measurement_id"] = range(1, len(df) + 1)
    df["label"] = df["track_id_raw"]
    df["pip"], df["geminin"], df["spydna"] = 1000.0, 100.0, 1000.0
    return df


def _queue(tmp_path: Path, spec: dict | None) -> Path:
    path = tmp_path / "queue.json"
    data = {
        "version": 1,
        "plate_id": 1,
        "items": [
            {"id": "C2-t5-L2", "well": "C2", "frame": 9, "outcome": "lost"}
        ],
    }
    if spec is not None:
        data["spec"] = spec
    path.write_text(json.dumps(data))
    return path


@pytest.fixture
def follows(monkeypatch) -> list[str]:
    """Count follow_well calls; no database, no stored correction."""
    calls: list[str] = []
    real = rq.follow_well

    def counted(raw, well, *args, **kwargs):
        calls.append(well)
        return real(raw, well, *args, **kwargs)

    monkeypatch.setattr(rq, "follow_well", counted)
    monkeypatch.setattr(corrections, "load_stored", lambda plate, well: None)
    monkeypatch.setattr(
        ReviewSession,
        "_walker_inputs",
        lambda self, well: (_det(), FucciWalker()),
    )
    return calls


def test_queue_keeps_its_spec(tmp_path: Path) -> None:
    """The window and thresholds the queue was built with are read back."""
    q = read_queue(_queue(tmp_path, {"start": 5, "stop": 25, "still_px": 0}))
    assert q.spec == {"start": 5, "stop": 25, "still_px": 0}
    assert read_queue(_queue(tmp_path, None)).spec == {}


def test_outcome_is_recomputed_after_an_edit(
    tmp_path: Path, follows: list[str]
) -> None:
    """'lost' in the queue becomes the linked track's outcome; cached until the next edit."""
    s = ReviewSession(_queue(tmp_path, {"start": 5, "stop": 25}))
    assert s.automatic_outcome("C2-t5-L2").outcome == "lost"
    s.automatic_outcome("C2-t5-L2")
    assert follows == ["C2"]  # cached: the lineage has not changed

    EditLog(s.edits_path).append(
        "link", "C2", {"cell": [5, 2], "frame": 10, "label": 50}
    )
    s.refresh("C2")
    assert s.automatic_outcome("C2-t5-L2").outcome == "no_mitosis"
    assert follows == ["C2", "C2"]


def test_no_recompute_without_a_spec(
    tmp_path: Path, follows: list[str]
) -> None:
    """A hand-written queue does not say what it followed: keep its outcome."""
    s = ReviewSession(_queue(tmp_path, None))
    assert s.automatic_outcome("C2-t5-L2") is None
    assert follows == []


def test_automatic_text_says_when_the_queue_is_stale() -> None:
    """The details line names both outcomes when they differ."""
    from omero_screen_napari._review_widget import automatic_text

    now = SimpleNamespace(outcome="no_mitosis")
    assert (
        automatic_text("lost", now)
        == "no_mitosis (queue: lost, updated after edits)"
    )
    assert automatic_text("lost", SimpleNamespace(outcome="lost")) == "lost"
    assert automatic_text("lost", None) == "lost"
    assert automatic_text("", None) == "–"


class _Combo:
    def __init__(self, text: str = "") -> None:
        self.text = text

    def currentText(self) -> str:  # noqa: N802 - Qt name
        return self.text

    def setCurrentText(self, text: str) -> None:  # noqa: N802 - Qt name
        self.text = text


def _ui(shown: str, prefilled: str) -> SimpleNamespace:
    from omero_screen_napari._review_widget import TrackReviewWidget

    ui = SimpleNamespace(
        outcome=_Combo(shown),
        _prefilled=prefilled,
        _outcome_gen=3,
        _auto=None,
        current=SimpleNamespace(id="C2-t5-L2"),
        _show_details=MagicMock(),
    )
    ui._prefill_outcome = MethodType(TrackReviewWidget._prefill_outcome, ui)
    return ui


def test_recomputed_outcome_is_prefilled() -> None:
    """The box shows the recomputed outcome while the reviewer has not changed it."""
    from omero_screen_napari._review_widget import TrackReviewWidget

    ui = _ui("lost", "lost")
    result = SimpleNamespace(outcome="no_mitosis")
    TrackReviewWidget._on_outcome(ui, 3, "C2-t5-L2", result)  # ty: ignore[invalid-argument-type]
    assert ui.outcome.text == "no_mitosis" and ui._prefilled == "no_mitosis"
    assert ui._auto is result
    ui._show_details.assert_called_once()


def test_reviewer_outcome_is_not_overwritten() -> None:
    """An outcome the reviewer picked stays; the details still show the new call."""
    from omero_screen_napari._review_widget import TrackReviewWidget

    ui = _ui("death", "lost")
    result = SimpleNamespace(outcome="no_mitosis")
    TrackReviewWidget._on_outcome(ui, 3, "C2-t5-L2", result)  # ty: ignore[invalid-argument-type]
    assert ui.outcome.text == "death" and ui._auto is result


def test_stale_result_is_ignored() -> None:
    """A result for another cell, or superseded by a newer request, is dropped."""
    from omero_screen_napari._review_widget import TrackReviewWidget

    result = SimpleNamespace(outcome="no_mitosis")
    ui = _ui("lost", "lost")
    TrackReviewWidget._on_outcome(ui, 2, "C2-t5-L2", result)  # ty: ignore[invalid-argument-type]
    TrackReviewWidget._on_outcome(ui, 3, "C3-t5-L1", result)  # ty: ignore[invalid-argument-type]
    assert ui.outcome.text == "lost" and ui._auto is None
    ui._show_details.assert_not_called()


def test_one_well_is_followed_once_for_concurrent_requests(
    tmp_path: Path, follows: list[str], monkeypatch
) -> None:
    """Quick selections in a well wait for one follow_well, not start their own."""
    counted = rq.follow_well

    def slow(*args, **kwargs):
        time.sleep(0.2)
        return counted(*args, **kwargs)

    monkeypatch.setattr(rq, "follow_well", slow)
    s = ReviewSession(_queue(tmp_path, {"start": 5, "stop": 25}))
    with ThreadPoolExecutor(4) as pool:
        got = list(pool.map(s.automatic_outcome, ["C2-t5-L2"] * 4))
    assert [g.outcome for g in got] == ["lost"] * 4
    assert follows == ["C2"]


def test_result_of_an_old_window_is_not_kept_after_a_reload(
    tmp_path: Path, follows: list[str], monkeypatch
) -> None:
    """A worker that finishes after the queue got another window stores nothing usable."""
    s = ReviewSession(_queue(tmp_path, {"start": 5, "stop": 8}))
    counted = rq.follow_well

    def reloaded_meanwhile(*args, **kwargs):
        fates = counted(*args, **kwargs)
        monkeypatch.setattr(rq, "follow_well", counted)
        _queue(tmp_path, {"start": 5, "stop": 25})
        s.reload_queue()
        return fates

    monkeypatch.setattr(rq, "follow_well", reloaded_meanwhile)
    assert s.automatic_outcome("C2-t5-L2").outcome == "no_mitosis"  # to t8
    assert s.automatic_outcome("C2-t5-L2").outcome == "lost"  # to t25
    assert follows == ["C2", "C2"]


@pytest.mark.parametrize("births", [None, [5, 9]])
def test_birth_queues_name_their_cells_to_the_walker(
    tmp_path: Path, monkeypatch, births: list[int] | None
) -> None:
    """The recompute keeps the well's queued cells as seeds, in birth queues only."""
    seen: list[list[tuple[int, int]]] = []

    def follow(raw, well, spec, edits, params, walker, stored, anchors=()):
        seen.append(list(anchors))
        raise RuntimeError("enough")

    monkeypatch.setattr(rq, "follow_well", follow)
    monkeypatch.setattr(corrections, "load_stored", lambda plate, well: None)
    monkeypatch.setattr(
        ReviewSession, "_walker_inputs", lambda self, well: (None, None)
    )
    spec = {"start": 5, "stop": 25, "births": births}
    s = ReviewSession(_queue(tmp_path, spec))
    with pytest.raises(RuntimeError, match="enough"):
        s.automatic_outcome("C2-t5-L2")
    assert seen == [[(5, 2)] if births else []]
