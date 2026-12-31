"""A plate's curated lineages, read from CellView and cached per well.

Shared by the Track Review session, the track view, ``omero-screen-images
track`` and the agent's tools. Wells are loaded and repaired once per
:class:`CellSource` and reused for every cell of that well.
"""

from __future__ import annotations

import threading
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd


def default_db_path() -> Path:
    """The CellView database of the active environment (``ENV`` / ``.env.*``).

    Importing omero-screen selects ``development`` unless ``ENV`` is set, which
    points at the test database; CLIs pass ``--env production`` or ``--db``.
    """
    from cellview.db.db import CellViewDB

    return Path(CellViewDB().db_path)


@dataclass
class CellSource:
    """Read access to one plate's curated lineages, cached per well.

    Attributes:
        plate_id: OMERO plate id.
        db_path: CellView DuckDB file (opened read-only).
        log_path: Edit log to replay on the automatic repair, if any.
    """

    plate_id: int
    db_path: Path | None = None
    log_path: Path | None = None
    hide_debris: bool = True
    _wells: dict[str, tuple[pd.DataFrame, Any]] = field(
        default_factory=dict, repr=False
    )
    _bases: dict[str, Any] = field(default_factory=dict, repr=False)
    _raw: dict[str, pd.DataFrame] = field(default_factory=dict, repr=False)
    _debris: dict[str, set[int]] = field(default_factory=dict, repr=False)
    # Edits arrive on the MCP bridge thread while the viewer replays on the
    # Qt thread: a replay that started before an edit must not be cached
    # after it (the edit would seem lost). See invalidate().
    _generation: dict[str, int] = field(default_factory=dict, repr=False)
    _lock: threading.Lock = field(
        default_factory=threading.Lock, repr=False, compare=False
    )

    def raw(self, well: str) -> pd.DataFrame:
        """The well's detections as tracked, before any curation (loaded once)."""
        if well not in self._raw:
            import duckdb

            from omero_screen_track.cells import load_well

            conn = duckdb.connect(
                str(self.db_path or default_db_path()), read_only=True
            )
            try:
                det = load_well(conn, self.plate_id, well)
            finally:
                conn.close()
            if self.hide_debris:
                from omero_screen_track.debris import drop_debris

                det, self._debris[well] = drop_debris(det)
            else:
                self._debris[well] = set()
            self._raw[well] = det
        return self._raw[well]

    def debris(self, well: str) -> set[int]:
        """Raw track ids (= mask labels) hidden as debris in this well."""
        self.raw(well)
        return self._debris.get(well, set())

    def well(self, well: str) -> tuple[pd.DataFrame, Any]:
        """``(curated detections, curated lineage)`` for a well: repair + edit log.

        Thread-safe against :meth:`invalidate`: a replay overtaken by an
        invalidation is discarded and run again, never cached.
        """
        from omero_screen_track.cells import apply_extras
        from omero_screen_track.edit import EditLog, replay

        while True:
            with self._lock:
                if well in self._wells:
                    return self._wells[well]
                generation = self._generation.get(well, 0)
            log: Iterable[Any] = (
                EditLog(self.log_path) if self.log_path else []
            )
            curated = replay(self.base(well), log, well)
            result = (apply_extras(self.raw(well), curated), curated)
            with self._lock:
                if self._generation.get(well, 0) == generation:
                    self._wells[well] = result
                    return result

    def invalidate(self, well: str) -> None:
        """Forget the curated lineage of ``well``; the next read replays the log.

        Call after appending to the edit log. A replay already running on
        another thread is then not cached (see :meth:`well`).
        """
        with self._lock:
            self._wells.pop(well, None)
            self._generation[well] = self._generation.get(well, 0) + 1

    def generation(self, well: str) -> int:
        """How often ``well`` was invalidated: changes whenever the edit log does."""
        with self._lock:
            return self._generation.get(well, 0)

    @property
    def patch_dir(self) -> Path | None:
        """Where reviewer-made nucleus masks are stored (beside the edit log)."""
        return self.log_path.parent / "masks" if self.log_path else None

    def base(self, well: str) -> Any:
        """The well's lineage as CellView holds it, before any edit.

        CellView holds the stored correction's final tracks, so the base is
        that lineage as it is; the repair is not run again here.
        """
        from omero_screen_track.edit import imported_lineage

        if well not in self._bases:
            self._bases[well] = imported_lineage(self.raw(well))
        return self._bases[well]

    def path(
        self,
        well: str,
        anchor: tuple[int, int],
        start: int | None = None,
        stop: int | None = None,
    ) -> pd.DataFrame:
        """Per-frame path of the anchored cell, with phase calls."""
        from omero_screen_track.cells import add_phases, cell_frames

        det, curated = self.well(well)
        return add_phases(cell_frames(curated, det, anchor, start, stop), det)

    def events(
        self, well: str, anchor: tuple[int, int]
    ) -> list[dict[str, Any]]:
        """Curated events of the anchored cell."""
        _, curated = self.well(well)
        notes = curated.annotations.get(curated.resolve(anchor), {})
        return list(notes.get("events", []))


def parse_anchor(text: str) -> tuple[int, int]:
    """Parse ``FRAME:LABEL`` or a review id ``WELL-tFRAME-LLABEL`` into an anchor."""
    if "-t" in text and "-L" in text:
        _, t, lab = text.split("-")
        return int(t[1:]), int(lab[1:])
    frame, label = text.split(":")
    return int(frame), int(label)
