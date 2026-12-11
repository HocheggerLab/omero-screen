"""Read access to cached plate.zarr stores.

Thin convenience layer over zarr — no ome-zarr reader machinery, since the
napari side only needs raw multiscale arrays to hand to viewer layers.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import zarr
from omero_screen.config import getenv_as_int

from omero_screen_napari.zarr_cache.paths import (
    group_exists,
    plate_zarr_exists,
    plate_zarr_location,
)
from omero_screen_napari.zarr_cache.registry import touch
from omero_screen_napari.zarr_cache.store_cache import (
    open_cached_group,
    open_group_at,
)

# Chunk-level cache size in bytes for the napari display path. A single
# live-cell well loads as ~4 layers (2 image channels + nuclei + cells)
# at ~125 MB/frame at level 0, so without a resident chunk cache every
# timepoint scrub re-reads + re-decompresses all of them from disk —
# the cause of the "freeze then fast-forward" playback stall. 1 GiB keeps
# several frames' worth of decoded chunks hot across slider ticks and
# re-zooms. Override with ``OMERO_SCREEN_ZARR_DISPLAY_CACHE_MB``.
_DISPLAY_CACHE_BYTES = (
    getenv_as_int("OMERO_SCREEN_ZARR_DISPLAY_CACHE_MB", 1024) * 2**20
)


@lru_cache(maxsize=8)
def _open_cached_root(plate_path: str) -> zarr.Group:
    """Open a plate root with an LRU chunk cache layered on the store.

    Wrapping the store in a :class:`~.store_cache.LRUCacheStore` keeps
    chunks resident across reads. napari layers hold the
    returned zarr arrays for the session, so the same cache backs every
    timepoint scrub and re-zoom — mirroring :func:`crop._open_cached_root`.
    Caching on ``plate_path`` ensures one shared cache per plate rather
    than a fresh (cold) one per ``read_well`` call.
    """
    return open_cached_group(plate_path, max_size=_DISPLAY_CACHE_BYTES)


def open_plate(plate_id: int) -> zarr.Group:
    """Open the plate's zarr root group (read-only).

    Updates ``last_accessed`` in the registry as a side effect so eviction
    respects usage. The returned group is backed by a process-wide
    :class:`~.store_cache.LRUCacheStore` so chunks survive between reads.
    """
    location = plate_zarr_location(plate_id)
    if not plate_zarr_exists(plate_id):
        raise FileNotFoundError(
            f"No zarr cache for plate {plate_id} at {location}. Run the napari "
            f"Cache button or build_plate_zarr() to create it."
        )
    touch(plate_id)
    return _open_cached_root(location)


def plate_info(plate_id: int) -> dict[str, Any]:
    """Return plate-level metadata for the load path.

    Returns a dict with::

        {
            "plate_name": str,
            "channel_names": list[str],
            "pixel_size_um": float | None,
            "n_timepoints": int,
            "rows": list[str],              # ["A", "B", ...]
            "columns": list[str],           # ["1", "2", ...]
            "wells": list[dict],            # NGFF well dicts (path/rowIndex/columnIndex)
            "well_metadata": dict[str, dict],  # {"A1": {"cell_line": ..., ...}}
        }
    """
    root = open_plate(plate_id)
    plate_attrs = root.attrs.get("plate", {})
    omero_attrs = root.attrs.get("omero_screen", {})
    return {
        "plate_name": plate_attrs.get("name", ""),
        "channel_names": list(omero_attrs.get("channel_names", [])),
        "pixel_size_um": omero_attrs.get("pixel_size_um"),
        "n_timepoints": int(omero_attrs.get("n_timepoints", 1)),
        "rows": [r["name"] for r in plate_attrs.get("rows", [])],
        "columns": [c["name"] for c in plate_attrs.get("columns", [])],
        "wells": list(plate_attrs.get("wells", [])),
        "well_metadata": dict(omero_attrs.get("well_metadata", {})),
        # Cyclic-IF descriptor, or None for an ordinary single-plate store
        # (including every store written before 4i support).
        "schema_version": int(omero_attrs.get("schema_version", 1)),
        "rounds": omero_attrs.get("rounds"),
    }


def cached_wells(plate_id: int) -> list[str]:
    """Return the list of wells that have data on disk for this plate.

    Format: OMERO well labels like ``A1``, ``B7`` etc., sorted.
    Returns an empty list if the plate has no zarr cache.
    """
    if not plate_zarr_exists(plate_id):
        return []
    location = plate_zarr_location(plate_id)
    root = open_group_at(location)
    wells_meta = root.attrs.get("plate", {}).get("wells", [])
    found: list[str] = []
    for w in wells_meta:
        well_path = w["path"]  # e.g. "A/1"
        row, col = well_path.split("/")
        if group_exists(location, f"{row}/{col}"):
            found.append(f"{row}{col}")
    return sorted(found)


def read_well(plate_id: int, well: str) -> dict[str, Any]:
    """Return the multiscale arrays for one well.

    Returns a dict with keys:

    * ``image``: list of zarr arrays, one per pyramid level, shape
      ``(T, C, Y, X)``.
    * ``nuclei``: list of zarr arrays per level, shape ``(T, Y, X)``.
    * ``cells``: list of zarr arrays per level, or ``None`` if the well
      has no cell segmentation.
    * ``channel_names``: list of channel name strings from the plate
      ``omero_screen`` attrs.
    * ``pixel_size_um``: float or ``None``.
    * ``missing_regions``: list of ``(y0, x0, y1, x1)`` canvas boxes that
      no acquired field covers — empty for a complete well, and for
      caches built before these were recorded.
    """
    root = open_plate(plate_id)
    row = well[0]
    col = str(int(well[1:]))
    field_grp = _as_group(root[f"{row}/{col}/0"])

    # Pyramid levels are stored as numeric subgroups "0", "1", "2", ...
    img_levels = sorted(
        [k for k in field_grp.array_keys() if k.isdigit()], key=int
    )
    images = [_as_array(field_grp[k]) for k in img_levels]

    labels_node = field_grp.get("labels", None)
    labels_grp = _as_group(labels_node) if labels_node is not None else None
    nuclei = _read_label_pyramid(labels_grp, "nuclei") if labels_grp else []
    cells = _read_label_pyramid(labels_grp, "cells") if labels_grp else None

    omero_meta = root.attrs.get("omero_screen", {})
    # Canvas boxes no acquired field covers. Absent on caches built before
    # this was recorded, hence the default.
    well_meta = root[f"{row}/{col}"].attrs.get("omero_screen", {})
    missing = [tuple(b) for b in well_meta.get("missing_regions", [])]
    return {
        "image": images,
        "nuclei": nuclei,
        "cells": cells,
        "channel_names": list(omero_meta.get("channel_names", [])),
        "pixel_size_um": omero_meta.get("pixel_size_um"),
        "missing_regions": missing,
    }


def _read_label_pyramid(
    labels_grp: zarr.Group, name: str
) -> list[zarr.Array] | None:
    """Return list of label arrays (one per pyramid level), or None if absent."""
    if name not in labels_grp:
        return None
    grp = _as_group(labels_grp[name])
    levels = sorted([k for k in grp.array_keys() if k.isdigit()], key=int)
    return [_as_array(grp[k]) for k in levels]


def _as_group(node: zarr.Array | zarr.Group) -> zarr.Group:
    """Narrow a zarr node to a group; the NGFF layout guarantees it."""
    assert isinstance(node, zarr.Group), f"expected group, got {node!r}"
    return node


def _as_array(node: zarr.Array | zarr.Group) -> zarr.Array:
    """Narrow a zarr node to an array; the NGFF layout guarantees it."""
    assert isinstance(node, zarr.Array), f"expected array, got {node!r}"
    return node
