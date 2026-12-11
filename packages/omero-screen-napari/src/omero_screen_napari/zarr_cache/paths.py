"""Disk layout for the zarr cache.

Sibling of the existing diskcache, sharing the ``OMERO_SCREEN_CACHE_PATH``
root. Layout::

    ~/.cache/omero_screen/
    ├── images/                 # existing diskcache (per-field pixels)
    ├── plates/                 # existing diskcache (plate metadata)
    └── zarr/                   # this sub-package
        ├── registry.json
        ├── plate_1234.zarr/
        └── plate_1235.zarr/

Remote reading: with ``OMERO_SCREEN_ZARR_REMOTE`` set to an http(s) URL, the
stores are *read* from that URL (the same layout, served read-only from the
machine that builds the cache, e.g. ``tailscale serve``), and nothing is
read from the local root. Writing, track corrections and eviction stay
local; :func:`plate_zarr_path` is always the local path.
"""

from __future__ import annotations

import os
import time
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

from omero_screen_napari.omero_image import get_cache_path

if TYPE_CHECKING:
    from fsspec import AbstractFileSystem


def _zarr_root() -> Path:
    """Filesystem root for all plate.zarr stores."""
    return Path(get_cache_path("zarr"))


# Module-level handle for convenience. ``get_cache_path`` reads
# ``OMERO_SCREEN_CACHE_PATH`` at call time, so we evaluate lazily where
# possible — but expose this constant for code that just wants the default.
ZARR_ROOT: Path = _zarr_root()


def plate_zarr_path(plate_id: int) -> Path:
    """Filesystem path to the ``plate_<id>.zarr`` directory store."""
    return _zarr_root() / f"plate_{plate_id}.zarr"


def plate_zarr_tmp_path(plate_id: int) -> Path:
    """Staging directory used during writes for crash safety."""
    return _zarr_root() / f"plate_{plate_id}.zarr.tmp"


def registry_path() -> Path:
    """Filesystem path to the JSON registry of cached plates."""
    return _zarr_root() / "registry.json"


# ----------------------------------------------------------------------
# Where stores are read from: the local root, or a remote URL
# ----------------------------------------------------------------------

#: Environment variable naming the remote cache root (an http(s) URL).
REMOTE_ENV = "OMERO_SCREEN_ZARR_REMOTE"
#: Seconds a remote existence answer is reused; stores appear as the remote
#: machine builds them, so the answer must not be cached for the session.
_EXISTS_TTL = 30.0


def remote_root() -> str | None:
    """The remote cache root URL without a trailing slash, or None (local)."""
    url = os.environ.get(REMOTE_ENV, "").strip().rstrip("/")
    return url or None


def is_remote(location: str) -> bool:
    """True if ``location`` is a URL rather than a filesystem path."""
    return "://" in location


def plate_zarr_location(plate_id: int) -> str:
    """Where ``plate_<id>.zarr`` is read from: the remote URL or local path."""
    root = remote_root()
    if root is None:
        return str(plate_zarr_path(plate_id))
    return f"{root}/plate_{plate_id}.zarr"


def registry_location() -> str:
    """Where the registry is read from: the remote URL or local path."""
    root = remote_root()
    return str(registry_path()) if root is None else f"{root}/registry.json"


@lru_cache(maxsize=1)
def _http_fs() -> AbstractFileSystem:
    """A shared fsspec HTTP filesystem (imported lazily: local use needs none)."""
    import fsspec

    return fsspec.filesystem("http")


_exists_cache: dict[str, tuple[float, bool]] = {}


def _remote_exists(url: str) -> bool:
    """HTTP existence check, remembered for ``_EXISTS_TTL`` seconds."""
    now = time.monotonic()
    hit = _exists_cache.get(url)
    if hit is not None and now - hit[0] < _EXISTS_TTL:
        return hit[1]
    try:
        found = bool(_http_fs().exists(url))
    except OSError:
        found = False
    _exists_cache[url] = (now, found)
    return found


def group_exists(location: str, subpath: str = "") -> bool:
    """True if the zarr group at ``location`` (/``subpath``) exists.

    A local group is a directory; a remote one is found by its ``.zgroup``
    document (the cache is written in zarr v2 / OME-NGFF 0.4 format), so no
    directory listing is needed from the server.
    """
    if not is_remote(location):
        return Path(location, subpath).exists()
    base = f"{location}/{subpath}".rstrip("/")
    return _remote_exists(f"{base}/.zgroup")


def plate_zarr_exists(plate_id: int) -> bool:
    """True if ``plate_<id>.zarr`` can be read (remotely when configured)."""
    return group_exists(plate_zarr_location(plate_id))


def read_remote_text(url: str) -> str | None:
    """The text document at ``url``, or None if it cannot be fetched."""
    try:
        data = _http_fs().cat_file(url)
    except (OSError, FileNotFoundError):
        return None
    return data.decode("utf-8")
