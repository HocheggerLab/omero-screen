"""Tests for mask reuse and the ``--delete`` clean-slate flag.

A re-run reuses whatever masks the dataset already holds and only
recomputes the measurements; ``--delete`` removes them first so
segmentation runs from scratch. Both the stitched and per-field paths
follow that rule.

The stitched path is the interesting one: it used to re-segment the
canvas unconditionally, which is the expensive step. Reuse recomposes the
stored per-field tiles instead — lossless, because they came from a
single canvas-wide segmentation and so carry globally unique label ids.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

from omero_screen.backends.base import UnitInfo
from omero_screen.loops import _reuse_stitched_masks
from tests.unit_tests.omero_screen_tests.memory_backend import (
    MemoryBackend,
    make_field,
)

MODULE = "omero_screen.loops"


def _tiles(n: int, side: int = 8, fill: int = 1) -> list[np.ndarray]:
    """``n`` per-field tiles of shape (T=1, side, side)."""
    return [np.full((1, side, side), fill, dtype=np.uint16) for _ in range(n)]


def _offsets(n: int, side: int = 8) -> np.ndarray:
    return np.array([[i * side, 0] for i in range(n)], dtype=np.int_)


def _store(
    nuclei: list[np.ndarray] | None = None,
    cells: Sequence[np.ndarray | None] | None = None,
    n: int = 2,
) -> tuple[MemoryBackend, UnitInfo]:
    """A well of ``n`` fields; stitched tiles stored if ``nuclei`` given."""
    unit = UnitInfo(
        "A1", 1, tuple(make_field(9 + i, index=i) for i in range(n))
    )
    store = MemoryBackend([unit])
    for i, n_mask in enumerate(nuclei or []):
        c_mask = None if cells is None else cells[i]
        store.save_field_masks(unit.fields[i], n_mask, c_mask, stitched=True)
    return store, unit


def test_reuse_recomposes_stored_masks() -> None:
    """The happy path: stored tiles come back as one canvas mask."""
    store, unit = _store(_tiles(2))
    result = _reuse_stitched_masks(store, unit, [0, 1], _offsets(2))
    assert result is not None
    n_mask, c_mask = result
    assert n_mask.shape == (1, 8, 16)
    assert c_mask is None


def test_no_stored_masks_falls_back_to_segmentation() -> None:
    """A plate never segmented in stitched mode returns None, not an error."""
    store, unit = _store()
    assert _reuse_stitched_masks(store, unit, [0, 1], _offsets(2)) is None


def test_empty_stored_masks_are_rejected() -> None:
    """Present-but-empty masks must not be reused.

    This is the plate 4054 A2/D1 failure: 21 mask images with correct
    names and annotations, zero labels in any of them. Reusing them would
    carry the empty well into a fresh set of measurements, so the well is
    re-segmented instead.
    """
    store, unit = _store(_tiles(2, fill=0))
    assert _reuse_stitched_masks(store, unit, [0, 1], _offsets(2)) is None


def test_partial_cell_mask_coverage_is_rejected() -> None:
    """Mixed coverage is ambiguous, so fall back rather than guess."""
    store, unit = _store(_tiles(2), [_tiles(1)[0], None])
    assert _reuse_stitched_masks(store, unit, [0, 1], _offsets(2)) is None


def test_cell_masks_are_recomposed_when_present() -> None:
    """A two-channel run reuses nucleus and cell masks together."""
    store, unit = _store(_tiles(2), _tiles(2, fill=5))
    result = _reuse_stitched_masks(store, unit, [0, 1], _offsets(2))
    assert result is not None
    n_mask, c_mask = result
    assert c_mask is not None
    assert c_mask.shape == n_mask.shape


def test_download_failure_falls_back_rather_than_aborting() -> None:
    """Reuse is an optimisation; any problem reading it must not kill the run."""
    store, unit = _store(_tiles(2))
    with patch.object(
        store,
        "load_stitched_masks",
        side_effect=RuntimeError("OMERO went away"),
    ):
        assert _reuse_stitched_masks(store, unit, [0, 1], _offsets(2)) is None


def _plate_loop_backend() -> MemoryBackend:
    """A plate of wells A1 and A2, each field with stored masks."""
    units = [
        UnitInfo("A1", 1, (make_field(11), make_field(12, index=1))),
        UnitInfo("A2", 2, (make_field(21),)),
    ]
    backend = MemoryBackend(units)
    for unit in units:
        for field in unit.fields:
            backend.save_field_masks(
                field, np.ones((1, 4, 4), dtype=np.uint8), None
            )
            backend.save_field_masks(
                field, np.ones((1, 4, 4), dtype=np.uint8), None, stitched=True
            )
    return backend


def _run_plate_loop(
    backend: MemoryBackend,
    calls: list[str],
    wells: list[str] | None = None,
    **kwargs: Any,
) -> None:
    """Drive plate_loop on ``backend``; record mask deletion and processing."""
    delete = backend.delete_masks

    def record_delete(image_ids: Any = None) -> None:
        calls.append("delete")
        delete(image_ids)

    def record_process(*a: Any, **k: Any) -> tuple[pd.DataFrame, ...]:
        calls.append("process")
        return (pd.DataFrame(),) * 3

    with (
        patch(f"{MODULE}.MetadataParser") as meta,
        patch(f"{MODULE}.OmeroBackend", return_value=backend),
        patch(f"{MODULE}.get_cell_model", return_value="cyto3"),
        patch(f"{MODULE}.flatfieldcorr", return_value={}),
        patch(f"{MODULE}._print_device_info"),
        patch(f"{MODULE}._create_classifiers", return_value=None),
        patch.object(backend, "delete_masks", side_effect=record_delete),
        patch(f"{MODULE}.process_wells", side_effect=record_process),
    ):
        from omero_screen.loops import plate_loop

        meta.return_value.well_data = {"cell_line": ["RPE"]}
        meta.return_value.selected_wells = wells
        plate_loop(
            MagicMock(), 1, segmentation_mode=True, wells=wells, **kwargs
        )


def test_delete_existing_clears_masks_before_the_run() -> None:
    """``--delete`` must remove masks before any well is processed.

    Ordering is the whole point: if deletion happened after, the reuse
    lookup would still find the old masks and the flag would be a no-op.
    """
    calls: list[str] = []
    backend = _plate_loop_backend()
    _run_plate_loop(backend, calls, delete_existing=True)

    assert calls == ["delete", "process"]
    assert backend.field_masks == {}
    assert backend.stitched_masks == {}


def test_delete_existing_on_a_well_run_clears_only_those_wells() -> None:
    """``--delete --well A1`` removes the masks of A1's fields only."""
    calls: list[str] = []
    backend = _plate_loop_backend()
    _run_plate_loop(backend, calls, wells=["A1"], delete_existing=True)

    assert calls == ["delete", "process"]
    assert set(backend.field_masks) == {21}
    assert set(backend.stitched_masks) == {21}


def test_no_delete_flag_leaves_masks_alone() -> None:
    """The default must never destroy data."""
    calls: list[str] = []
    backend = _plate_loop_backend()
    _run_plate_loop(backend, calls)

    assert calls == ["process"]
    assert set(backend.field_masks) == {11, 12, 21}
    assert set(backend.stitched_masks) == {11, 12, 21}
