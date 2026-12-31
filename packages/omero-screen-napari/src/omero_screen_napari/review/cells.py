"""From a cell anchor to its followed crops and filmstrip, in one call.

Shared by ``omero-screen-images track``, batch rendering of review queues and
the agent's ``filmstrip`` tool. Wells are loaded and repaired once per
:class:`CellSource` and reused for every cell of that well.
"""

from __future__ import annotations

from typing import Any

# default_db_path, CellSource and parse_anchor moved to
# omero_screen_track.cell_source (#75); re-exported for one release.
from omero_screen_track.cell_source import (  # noqa: F401
    CellSource,
    default_db_path,
    parse_anchor,
)


def render_cell(
    source: CellSource,
    well: str,
    anchor: tuple[int, int],
    channels: list[str] | None = None,
    size: int = 160,
    max_tiles: int = 24,
    start: int | None = None,
    stop: int | None = None,
    title: str | None = None,
) -> Any:
    """Filmstrip figure for one cell."""
    from omero_screen_napari.review.filmstrip import render_filmstrip
    from omero_screen_napari.review.follow import follow_from_cache

    path = source.path(well, anchor, start, stop)
    if path.empty:
        raise ValueError(
            f"No frames for cell {anchor} in well {well} in that range."
        )
    from omero_screen_napari.review.masks import paint_patches

    _, curated = source.well(well)
    base_dir = source.patch_dir.parent if source.patch_dir else None
    followed = follow_from_cache(
        source.plate_id,
        well,
        path,
        channels=channels,
        size=size,
        patch_fn=lambda t, y0, x0, crop: paint_patches(
            crop, t, y0, x0, curated, base_dir
        ),
    )
    label = (
        title
        or f"plate {source.plate_id} {well}  cell t{anchor[0]}:L{anchor[1]}  (track {int(path['track_id'].iloc[0])})"
    )
    return render_filmstrip(
        followed,
        title=label,
        max_tiles=max_tiles,
        events=source.events(well, anchor),
    )
