"""Track Review: the automatic outcome follows the curated track (#117)."""

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pandas as pd
import pytest
from omero_screen_napari.review.session import ReviewSession
from omero_screen_napari.review_queue import (
    decisions_path,
    read_decisions,
    read_queue,
)
from omero_screen_track import corrections
from omero_screen_track import review_queue as rq
from omero_screen_track.edit import EditLog
from omero_screen_track.fate import FucciWalker
from omero_screen_track.review_queue import CellOutcome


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


def _outcome(outcome: str, **kw: Any) -> CellOutcome:
    args = {"outcome_frame": None, "excluded": False, "curated": False}
    return CellOutcome(outcome, **{**args, **kw}, review_flags="", track=1)


def test_automatic_text_says_when_the_queue_is_stale() -> None:
    """The details line names both outcomes when they differ, and every state."""
    from omero_screen_napari._review_widget import automatic_text

    now = _outcome("no_mitosis")
    assert (
        automatic_text("lost", now)
        == "no_mitosis (queue: lost, updated after edits)"
    )
    assert automatic_text("lost", _outcome("lost")) == "lost"
    assert automatic_text("lost", None) == "not recomputed (queue: lost)"
    assert automatic_text("", None) == "not recomputed (queue: –)"
    assert "recomputing…" in automatic_text("lost", None, "pending")
    failed = automatic_text("lost", None, "failed")
    assert "failed" in failed and "queue's own" in failed
    gone = _outcome("two <cells>", excluded=True, curated=True)
    assert automatic_text("lost", gone).startswith(
        "excluded: two &lt;cells&gt; (queue: lost"
    )


# -- the real widget, with a worker the test completes by hand ---------------


class _Signal:
    def __init__(self) -> None:
        self.slots: list[Any] = []

    def connect(self, slot: Any) -> None:
        self.slots.append(slot)


class _Worker:
    """Stands in for napari's thread worker: runs when the test says so."""

    def __init__(self, fn: Any) -> None:
        self.fn, self.returned, self.errored = fn, _Signal(), _Signal()

    def start(self) -> None:
        pass

    def finish(self, value: Any) -> None:
        for slot in self.returned.slots:
            slot(value)

    def fail(self) -> None:
        for slot in self.errored.slots:
            slot(RuntimeError("no database"))


@pytest.fixture(scope="module")
def qapp() -> Any:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from qtpy.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


@pytest.fixture
def ui(qapp: Any, tmp_path: Path, monkeypatch) -> Any:
    """A real TrackReviewWidget on a two-cell queue; ``ui.workers`` are its recomputes."""
    from omero_screen_napari import _review_widget as mod

    settings = MagicMock()
    settings.value.return_value = ""  # never the reviewer's own last queue
    monkeypatch.setattr(mod, "QSettings", lambda *a: settings)
    monkeypatch.delenv(mod.QUEUE_ENV, raising=False)
    monkeypatch.delenv(mod.DB_ENV, raising=False)
    monkeypatch.setattr(mod, "notifications", MagicMock())
    monkeypatch.setattr(mod.TrackReviewWidget, "_ensure_well", MagicMock())
    monkeypatch.setattr(
        ReviewSession, "path", MagicMock(side_effect=RuntimeError("no db"))
    )
    monkeypatch.setattr(ReviewSession, "breaks", lambda self, item: [])
    workers: list[_Worker] = []

    def create(fn: Any) -> _Worker:
        workers.append(_Worker(fn))
        return workers[-1]

    monkeypatch.setattr(mod, "create_worker", create)
    viewer = MagicMock()
    viewer.dims.current_step = (9, 0, 0)
    viewer.layers.__contains__.return_value = False
    viewer.layers.__iter__.side_effect = lambda: iter([])
    path = tmp_path / "queue.json"
    _two_cells(path)
    widget = mod.TrackReviewWidget(napari_viewer=viewer)
    widget.workers = workers
    widget.queue_file = path
    widget.load_queue(path)
    return widget


def _two_cells(path: Path, outcome: str = "lost", **extra: Any) -> None:
    items = [
        {"id": f"C2-t5-L{n}", "well": "C2", "frame": 9, "outcome": outcome}
        for n in (2, 3)
    ]
    data = {"version": 1, "plate_id": 1, "spec": {"start": 5}, "items": items}
    path.write_text(json.dumps({**data, **extra}))


def _choose(widget: Any, outcome: str) -> None:
    """Pick an entry as a user does (``activated`` is not sent by code)."""
    index = widget.outcome.findText(outcome)
    widget.outcome.setCurrentIndex(index)
    widget.outcome.activated.emit(index)


def _saved(widget: Any) -> list[tuple[str, str, str]]:
    return [
        (d.id, d.verdict, d.outcome)
        for d in read_decisions(decisions_path(widget.queue_file))
    ]


def _enabled(widget: Any) -> list[bool]:
    return [b.isEnabled() for b in widget.verdict_btns]


def test_stale_outcome_is_not_saved_while_recomputing(ui: Any) -> None:
    """Buttons are off and the keys refuse until the outcome is known (#117)."""
    assert _enabled(ui) == [False] * 4
    assert "automatic: recomputing…" in ui.details.text()
    ui.decide("correct")  # what a button would call
    bound = {c.args[0]: c.args[1] for c in ui.viewer.bind_key.call_args_list}
    for key in ("Shift-A", "Shift-C", "Shift-R", "Shift-U"):
        bound[key](ui.viewer)
    assert _saved(ui) == [] and ui.current.id == "C2-t5-L2"

    ui.workers[-1].finish(_outcome("no_mitosis"))
    assert _enabled(ui) == [True] * 4
    bound["Shift-C"](ui.viewer)
    assert _saved(ui) == [("C2-t5-L2", "correct", "no_mitosis")]
    assert ui.current.id == "C2-t5-L3" and _enabled(ui) == [False] * 4


def test_waiting_does_not_move_the_focus_to_the_search_field(
    ui: Any, qapp: Any
) -> None:
    """A clicked verdict button gets the focus back; keys are not typed as text."""
    ui.workers[-1].finish(_outcome("lost"))
    ui.show()
    ui.activateWindow()
    button = ui.verdict_btns[1]
    button.setFocus()
    qapp.processEvents()
    assert button.hasFocus()
    button.click()  # moves to the next cell, which is recomputed
    assert not button.isEnabled() and not ui.search.hasFocus()
    ui.workers[-1].finish(_outcome("lost"))
    assert button.hasFocus()
    ui.close()


def test_an_edit_makes_the_outcome_pending_again(ui: Any) -> None:
    """After an edit the previous automatic outcome cannot be saved either."""
    ui.workers[-1].finish(_outcome("lost"))
    ui._redraw()  # what every edit and undo ends with
    ui.decide("correct")
    assert _saved(ui) == [] and _enabled(ui) == [False] * 4
    ui.workers[-1].finish(_outcome("no_mitosis"))
    ui.decide("correct")
    assert _saved(ui) == [("C2-t5-L2", "correct", "no_mitosis")]


@pytest.mark.parametrize("choice", ["death", "lost"])
def test_reviewers_choice_is_saved_at_once_and_kept(
    ui: Any, choice: str
) -> None:
    """A picked outcome, even the pre-filled one, needs no recompute and stays."""
    _choose(ui, choice)
    assert _enabled(ui) == [True] * 4
    ui.workers[-1].finish(_outcome("no_mitosis"))
    assert ui.outcome.currentText() == choice
    assert "automatic: no_mitosis" in ui.details.text()
    ui._redraw()  # pending again
    ui.decide("correct")
    assert _saved(ui) == [("C2-t5-L2", "correct", choice)]
    # The choice was for that cell only.
    assert _enabled(ui) == [False] * 4


def test_failed_recompute_shows_the_queues_own_outcome(ui: Any) -> None:
    """The verdicts come back with the queue's outcome, and the line says so."""
    ui.workers[-1].finish(_outcome("no_mitosis"))
    ui._redraw()
    ui.workers[-1].fail()
    assert _enabled(ui) == [True] * 4
    assert "recompute failed" in ui.details.text()
    ui.decide("accept")
    assert _saved(ui) == [("C2-t5-L2", "accept", "lost")]


def test_cell_that_is_not_followed_says_so(ui: Any) -> None:
    """No result falls back to the queue's outcome, visibly."""
    ui.workers[-1].finish(None)
    assert "not recomputed (queue: lost)" in ui.details.text()
    assert ui.outcome.currentText() == "lost" and _enabled(ui) == [True] * 4


def test_queue_without_a_spec_needs_no_worker(ui: Any) -> None:
    """A hand-written queue is reviewable at once with its own outcomes."""
    n = len(ui.workers)
    _two_cells(ui.queue_file, spec={})
    ui.load_queue(ui.queue_file)
    assert len(ui.workers) == n and _enabled(ui) == [True] * 4
    assert "not recomputed (queue: lost)" in ui.details.text()


def test_stale_result_is_ignored(ui: Any) -> None:
    """A result for another cell, or superseded by a newer request, is dropped."""
    first = ui.workers[-1]
    ui._redraw()
    first.finish(_outcome("divided"))
    assert ui.outcome.currentText() == "lost" and _enabled(ui) == [False] * 4
    second = ui.workers[-1]
    ui._select("C2-t5-L3")
    second.finish(_outcome("divided"))
    second.fail()
    assert ui.outcome.currentText() == "lost" and _enabled(ui) == [False] * 4


def test_exclude_does_not_use_a_stale_outcome_as_its_reason(ui: Any) -> None:
    """While recomputing, only a note or the reviewer's choice is the reason."""
    ui._stage_edit = MagicMock()
    ui.exclude()
    assert ui._stage_edit.call_args.args[1] == {"reason": "excluded"}
    _choose(ui, "debris")
    ui.exclude()
    assert ui._stage_edit.call_args.args[1] == {"reason": "debris"}


def test_reload_keeps_the_prefilled_outcome(ui: Any) -> None:
    """The file watcher's reload does not blank the box, nor stop the pre-fill."""
    ui.workers[-1].finish(_outcome("no_mitosis"))
    ui._on_file_changed(str(ui.queue_file))
    assert ui.outcome.currentText() == "no_mitosis"
    ui.workers[-1].finish(_outcome("divided"))
    ui.decide("accept")
    assert _saved(ui) == [("C2-t5-L2", "accept", "divided")]


@pytest.mark.parametrize("choice", ["death", "lost"])
def test_reload_keeps_the_reviewers_choice(ui: Any, choice: str) -> None:
    """Also when the new queue no longer lists that outcome."""
    _choose(ui, choice)
    _two_cells(ui.queue_file, outcomes=["divided", "no_mitosis"])
    ui._on_file_changed(str(ui.queue_file))
    ui.workers[-1].finish(_outcome("divided"))
    assert ui.outcome.currentText() == choice
    ui.decide("correct")
    assert _saved(ui) == [("C2-t5-L2", "correct", choice)]


def test_excluded_cell_saves_no_fate(ui: Any) -> None:
    """The free-text reason is no outcome; the box must not keep the old fate."""
    gone = _outcome("two nuclei", excluded=True, curated=True)
    ui.workers[-1].finish(gone)
    assert ui.outcome.currentText() == ""
    assert "automatic: excluded: two nuclei" in ui.details.text()
    ui.decide("correct")
    assert _saved(ui) == [("C2-t5-L2", "correct", "")]
    # The walker's own exclusions are outcomes a queue offers.
    ui.workers[-1].finish(_outcome("debris", excluded=True))
    assert ui.outcome.currentText() == "debris"


def test_outcome_the_queue_does_not_list_is_shown(ui: Any) -> None:
    """An unlisted outcome is added, not silently replaced by the last one."""
    ui.workers[-1].finish(_outcome("endocycle", curated=True))
    assert ui.outcome.currentText() == "endocycle"


def test_result_after_the_widget_is_closed_is_ignored(
    ui: Any, qapp: Any
) -> None:
    """Closing the dock mid-recompute raises nothing, on success or failure."""
    from qtpy.QtCore import QCoreApplication, QEvent

    worker = ui.workers[-1]
    ui.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    with pytest.raises(RuntimeError):
        ui.outcome.currentText()
    worker.finish(_outcome("no_mitosis"))
    worker.fail()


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
