"""Unit tests for well-loading helpers in ``omero_screen.loops``.

Images come from an in-memory backend so these run fast and offline. The focus is the
memory-critical contract: flatfield-corrected field stacks come back as
float32 (not float64), which halves the resident size of the stitched canvas
and everything derived from it on long multi-channel timelapses.
"""

import os
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from omero_utils.message import PlateDataError

from omero_screen.backends.base import UnitInfo
from omero_screen.loops import (
    _load_and_stitch_streaming,
    _load_well_fields,
    _should_stream_stitch,
    _stitch_well,
    _stitched_well_loop,
    _store_track_correction,
)
from omero_screen.progress import ScreenProgress
from tests.unit_tests.omero_screen_tests.memory_backend import (
    MemoryBackend,
    make_field,
)


def _well_with_dims(n_fields: int, n_t: int, side: int) -> UnitInfo:
    """A well of ``n_fields`` fields with the given T and Y=X=side dims."""
    return UnitInfo(
        "A1",
        1,
        tuple(
            make_field(i, index=i, shape=(n_t, 1, side, side, 1))
            for i in range(n_fields)
        ),
    )


def test_should_stream_env_override() -> None:
    """An explicit env setting wins over the estimate, either way."""
    with patch.dict(os.environ, {"OMERO_SCREEN_STITCH_STREAMING": "1"}):
        assert _should_stream_stitch(MagicMock(), MagicMock()) is True
    with patch.dict(os.environ, {"OMERO_SCREEN_STITCH_STREAMING": "0"}):
        assert _should_stream_stitch(MagicMock(), MagicMock()) is False


def test_should_stream_auto_enables_over_budget() -> None:
    """A long multi-channel well over the RAM budget auto-streams."""
    metadata = MagicMock()
    metadata.pixel_size = 1.2  # 10x: selects the historic stitch defaults
    metadata.channel_data = {"a": 0, "b": 1, "c": 2, "d": 3}
    well = _well_with_dims(n_fields=25, n_t=200, side=1080)  # ~93 GB canvas
    with (
        patch.dict(os.environ, {}, clear=False),
        patch(
            "omero_screen.loops._available_ram_bytes", return_value=128 * 10**9
        ),
    ):
        os.environ.pop("OMERO_SCREEN_STITCH_STREAMING", None)
        assert _should_stream_stitch(well, metadata) is True


def test_should_stream_auto_off_when_small() -> None:
    """A single-timepoint well comfortably under budget does not stream."""
    metadata = MagicMock()
    metadata.pixel_size = 1.2  # 10x: selects the historic stitch defaults
    metadata.channel_data = {"a": 0, "b": 1}
    well = _well_with_dims(n_fields=25, n_t=1, side=1080)
    with (
        patch.dict(os.environ, {}, clear=False),
        patch(
            "omero_screen.loops._available_ram_bytes", return_value=128 * 10**9
        ),
    ):
        os.environ.pop("OMERO_SCREEN_STITCH_STREAMING", None)
        assert _should_stream_stitch(well, metadata) is False


def test_should_stream_off_when_budget_unknown() -> None:
    """Unreadable RAM budget → don't surprise the user; stay non-streaming."""
    metadata = MagicMock()
    metadata.pixel_size = 1.2  # 10x: selects the historic stitch defaults
    metadata.channel_data = {"a": 0}
    well = _well_with_dims(n_fields=25, n_t=200, side=1080)
    with (
        patch.dict(os.environ, {}, clear=False),
        patch("omero_screen.loops._available_ram_bytes", return_value=0),
    ):
        os.environ.pop("OMERO_SCREEN_STITCH_STREAMING", None)
        assert _should_stream_stitch(well, metadata) is False


def _well(
    field_data: dict[int, np.ndarray], offset_multiplier: float = 1
) -> tuple[UnitInfo, MemoryBackend]:
    """A well of the given fields and a backend holding their pixels.

    Fields are laid out left to right at ``i * width * offset_multiplier``;
    a multiplier of 0 gives every field the same position.
    """
    fields = []
    for i, (fid, arr) in enumerate(field_data.items()):
        x = arr.shape[3]
        fields.append(
            make_field(
                fid,
                index=i,
                position=(float(i * x * offset_multiplier), 0.0),
                shape=arr.shape,
            )
        )
    unit = UnitInfo("A1", 1, tuple(fields))
    return unit, MemoryBackend([unit], field_data)


def _metadata(channels: dict[str, int]) -> MagicMock:
    metadata = MagicMock()
    metadata.pixel_size = 1.2  # 10x: selects the historic stitch defaults
    metadata.channel_data = channels
    return metadata


def test_load_well_fields_returns_float32() -> None:
    """Flatfield-corrected stacks are float32, shaped (N_fields, T, Y, X)."""
    # Pixels are (T, Z, Y, X, C).
    array = (np.ones((3, 1, 4, 4, 2)) * 1000).astype(np.uint16)
    unit, source = _well({42: array, 43: array.copy()})

    metadata = _metadata({"DAPI": 0, "Tub": 1})
    flatfield = {
        "DAPI": np.ones((4, 4), dtype=np.float32),
        "Tub": np.ones((4, 4), dtype=np.float32),
    }

    stacked, positions, image_ids = _load_well_fields(
        source, unit, metadata, flatfield
    )

    assert set(stacked) == {"DAPI", "Tub"}
    for arr in stacked.values():
        assert arr.dtype == np.float32  # NOT float64 — the memory fix
        assert arr.shape == (2, 3, 4, 4)  # (N_fields, T, Y, X)
    assert len(positions) == 2
    assert image_ids == [42, 43]


def test_load_well_fields_throws_with_no_positions() -> None:
    """Well with no sample positions."""
    array = (np.ones((3, 1, 4, 4, 2)) * 1000).astype(np.uint16)
    unit, source = _well({42: array, 43: array.copy()}, offset_multiplier=0)

    metadata = _metadata({"DAPI": 0, "Tub": 1})
    flatfield = {
        "DAPI": np.ones((4, 4), dtype=np.float32),
        "Tub": np.ones((4, 4), dtype=np.float32),
    }

    with pytest.raises(PlateDataError):
        _load_well_fields(source, unit, metadata, flatfield)


def test_streaming_stitch_matches_nonstreaming() -> None:
    """The streaming canvas is byte-identical to load-all-then-stitch.

    The whole point of the streaming loader is to bound RAM without changing
    the result, so this is the load-bearing test: same fields + positions fed
    to _stitch_well frame-by-frame must equal stitching the full stack at once.
    """
    rng = np.random.default_rng(0)
    # Two fields, T=3, Z=1, Y=X=5, C=2.
    field_data = {
        10: (rng.uniform(50, 4000, (3, 1, 5, 5, 2))).astype(np.uint16),
        11: (rng.uniform(50, 4000, (3, 1, 5, 5, 2))).astype(np.uint16),
    }
    flatfield = {
        "DAPI": np.ones((5, 5), dtype=np.float32),
        "Tub": np.ones((5, 5), dtype=np.float32),
    }
    metadata = _metadata({"DAPI": 0, "Tub": 1})

    # Non-streaming reference: load all fields, stitch the full stack.
    unit, source = _well(field_data)
    stacked, positions, _ = _load_well_fields(
        source, unit, metadata, flatfield
    )
    reference = _stitch_well(stacked, positions)

    # Streaming path on the same data.
    unit, source = _well(field_data)
    canvas, _, _, tile_h, tile_w = _load_and_stitch_streaming(
        source, unit, metadata, flatfield
    )

    assert canvas.dtype == np.float32
    assert canvas.shape == reference.shape
    assert (tile_h, tile_w) == (5, 5)
    np.testing.assert_array_equal(canvas, reference)
    # Streaming reads one timepoint of each field at a time.
    assert sorted(source.reads) == [
        (fid, t, None, False) for fid in (10, 11) for t in range(3)
    ]


def test_streaming_stitch_throws_with_no_positions() -> None:
    """Well with no sample positions."""
    rng = np.random.default_rng(0)
    # Two fields, T=3, Z=1, Y=X=5, C=2.
    field_data = {
        10: (rng.uniform(50, 4000, (3, 1, 5, 5, 2))).astype(np.uint16),
        11: (rng.uniform(50, 4000, (3, 1, 5, 5, 2))).astype(np.uint16),
    }
    flatfield = {
        "DAPI": np.ones((5, 5), dtype=np.float32),
        "Tub": np.ones((5, 5), dtype=np.float32),
    }
    metadata = _metadata({"DAPI": 0, "Tub": 1})
    unit, source = _well(field_data, offset_multiplier=0)

    with pytest.raises(PlateDataError):
        _load_and_stitch_streaming(source, unit, metadata, flatfield)


class _StopHere(Exception):
    """Sentinel raised to abort the stitched loop once inside the body."""


def test_stitched_well_loop_opens_progress_well() -> None:
    """The stitched path must run inside ``prog.well()``.

    Without it the Wells bar never advances and the Images bar keeps the
    previous well's total, so a ``--stitch`` run shows a frozen display for
    its whole duration. Aborting from inside the body also checks the
    counter is advanced by the context manager's ``finally``, not by a
    tick on the success path only.
    """
    prog = ScreenProgress(plate_id=1, n_wells=1)
    unit = _well_with_dims(n_fields=4, n_t=1, side=8)
    backend = MemoryBackend([unit])

    with patch(
        "omero_screen.loops._should_stream_stitch", side_effect=_StopHere
    ):
        with pytest.raises(_StopHere):
            _stitched_well_loop(
                backend,
                backend,
                unit,
                backend.run_info(),
                MagicMock(),
                {},
                None,
                prog=prog,
            )

    assert prog._current_well == "A1"
    assert prog._img_total == 4
    assert prog._wells_done == 1


def test_store_track_correction_replaces_the_stored_tables() -> None:
    """Old tables always go (they map the replaced masks); new ones are attached."""
    import pandas as pd
    from omero_screen_track.correction import CorrectionResult

    unit = UnitInfo("C2", 1)
    store = MemoryBackend([unit])
    stale = pd.DataFrame({"old": [1]})
    for name in (
        "track_correction.csv",
        "track_lineage.csv",
        "track_events.csv",
    ):
        store.files.setdefault("C2", {})[name] = stale
    store.files["C2"]["canvas.csv"] = stale  # not a correction table
    result = CorrectionResult(
        table=pd.DataFrame({"timepoint": [0], "label": [1], "track_id": [1]}),
        parents={1: 0},
        events=pd.DataFrame(),
        debris=set(),
    )
    _store_track_correction(store, unit, result, {1: 0})
    assert store.names(unit) == {
        "canvas.csv",
        "track_correction.csv",
        "track_lineage.csv",
        "track_events.csv",
    }
    # Attached afresh, in the order of CORRECTION_ATTACHMENTS
    assert [n for n in store.files["C2"] if n.startswith("track_")] == [
        "track_correction.csv",
        "track_lineage.csv",
        "track_events.csv",
    ]
    assert all(
        store.files["C2"][n] is not stale
        for n in store.names(unit)
        if n.startswith("track_")
    )


def test_store_track_correction_without_a_correction_only_removes() -> None:
    """A rerun without --track-correct must not leave a stale table behind."""
    import pandas as pd

    unit = UnitInfo("C2", 1)
    store = MemoryBackend([unit])
    for name in (
        "track_correction.csv",
        "track_lineage.csv",
        "track_events.csv",
        "canvas.csv",
    ):
        store.files.setdefault("C2", {})[name] = pd.DataFrame()
    _store_track_correction(store, unit, None, {})
    assert store.names(unit) == {"canvas.csv"}
