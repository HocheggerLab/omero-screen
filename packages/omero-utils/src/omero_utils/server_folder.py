"""Where downloaded images and zarr stores are cached, per OMERO server.

OMERO IDs are only unique within a server, and every cache is keyed by ID, so
two servers must not share a folder. The first server to use a cache folder
owns its top level (recorded in :data:`OWNER_FILE`); every other server gets
``servers/<server>/`` below it. A cache from before this rule has no owner
file. It is left in place for the first server that is not on this machine,
since that is where a large cache comes from; a local test server never takes
it over.
"""

from __future__ import annotations

import ipaddress
import os
import re
from pathlib import Path

#: File in the cache folder naming the server that owns its top level.
OWNER_FILE = "server.txt"

#: Folder below the cache folder for the other servers.
SERVERS_DIR = "servers"

#: OMERO's default port, left out of the server name.
DEFAULT_PORT = "4064"

_CACHE_DIRS = ("images", "plates", "zarr")


def _is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _server() -> tuple[str, bool] | None:
    """``(folder name, is on this machine)`` of the configured server."""
    host = os.environ.get("HOST", "").strip().lower()
    if not host:
        return None
    # Other 127.x addresses stay separate: a second local server can run there.
    if host in ("127.0.0.1", "::1"):
        host = "localhost"
    port = os.environ.get("OMERO_PORT", "").strip() or DEFAULT_PORT
    name = host if port == DEFAULT_PORT else f"{host}_{port}"
    return re.sub(r"[^a-z0-9._-]+", "_", name), _is_loopback(host)


def _owner(base: Path, name: str, local: bool) -> str | None:
    """The server owning ``base``; ``name`` claims it if it is free."""
    marker = base / OWNER_FILE
    if marker.exists():
        return marker.read_text().strip()
    if local and any((base / d).exists() for d in _CACHE_DIRS):
        return None
    try:
        base.mkdir(parents=True, exist_ok=True)
        with marker.open("x") as fh:
            fh.write(f"{name}\n")
    except FileExistsError:  # another process was first
        return marker.read_text().strip()
    except OSError:  # a read-only cache can be read, not claimed
        pass
    return name


def cache_root() -> Path:
    """The cache folder of the configured OMERO server.

    ``OMERO_SCREEN_CACHE_PATH`` (default ``~/omero-cache``) itself, or a
    folder below it if that belongs to another server. Without a ``HOST``
    there is no server to tell apart: the top level.
    """
    base = Path(
        os.environ.get("OMERO_SCREEN_CACHE_PATH")
        or Path.home() / "omero-cache"
    ).expanduser()
    server = _server()
    if server is None:
        return base
    name, local = server
    return (
        base
        if _owner(base, name, local) == name
        else base / SERVERS_DIR / name
    )
