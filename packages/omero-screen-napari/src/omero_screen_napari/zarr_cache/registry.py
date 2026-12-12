"""JSON registry of cached plate.zarr stores.

The registry tracks every plate that has at least one well written to its
zarr store. It is the source of truth for LRU eviction (see
``eviction.py``) — the filesystem itself only tells you what is present,
not when it was last touched or how big a partially-written plate was
expected to be.

Schema (one line per plate)::

    {
      "plates": {
        "1234": {
          "plate_id": 1234,
          "plate_name": "PlateA",
          "size_bytes": 123456789,
          "n_wells_written": 4,
          "created_at": "2026-05-15T09:00:00+00:00",
          "last_accessed": "2026-05-15T11:23:45+00:00"
        },
        ...
      }
    }

Concurrency: single-user, single-process. All writes go through a
temp-file + rename to survive crashes mid-write.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from typing import Any

from loguru import logger

from omero_screen_napari.zarr_cache.paths import (
    is_remote,
    read_remote_text,
    registry_location,
    registry_path,
    remote_root,
)


def _now_iso() -> str:
    return datetime.now(UTC).isoformat()


@dataclass
class ZarrPlateEntry:
    """One row in the registry."""

    plate_id: int
    plate_name: str = ""
    size_bytes: int = 0
    n_wells_written: int = 0
    created_at: str = field(default_factory=_now_iso)
    last_accessed: str = field(default_factory=_now_iso)
    # Persistent pin: a pinned plate is exempt from LRU eviction across
    # sessions. Set when a well is exported for Mastodon curation (which can
    # span days in a separate Fiji process) and cleared from the UI when done.
    pinned: bool = False
    # Cyclic-IF (4i) group. A 4i store is keyed by its master plate and holds
    # every round's channels pre-aligned into the master's frame, so one entry
    # covers several plate IDs. ``member_plate_ids`` lists the restain plates
    # (never the master). Empty for an ordinary single-plate store.
    #
    # Exactly one entry is written per store. A restain plate may separately
    # have its own standalone store and its own entry -- those are two real
    # directories, so no bytes are double counted; the only rule is that
    # neither may be deleted on behalf of the other (see eviction.evict_plate).
    member_plate_ids: list[int] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ZarrPlateEntry:
        return cls(
            plate_id=int(data["plate_id"]),
            plate_name=str(data.get("plate_name", "")),
            size_bytes=int(data.get("size_bytes", 0)),
            n_wells_written=int(data.get("n_wells_written", 0)),
            created_at=str(data.get("created_at", _now_iso())),
            last_accessed=str(data.get("last_accessed", _now_iso())),
            pinned=bool(data.get("pinned", False)),
            # Absent in registries written before 4i support; an empty list
            # reads back as an ordinary single-plate entry.
            member_plate_ids=[
                int(p) for p in data.get("member_plate_ids", [])
            ],
        )

    @property
    def is_group(self) -> bool:
        """True when this entry's store holds more than one plate's channels."""
        return bool(self.member_plate_ids)

    @property
    def covered_plate_ids(self) -> set[int]:
        """Every plate ID whose pixels live in this entry's store."""
        return {self.plate_id, *self.member_plate_ids}


def load_registry() -> dict[int, ZarrPlateEntry]:
    """Read the registry. Returns an empty dict if missing or corrupt.

    With a remote cache (``OMERO_SCREEN_ZARR_REMOTE``) the registry is the
    remote machine's, fetched over HTTP; it is never written from here.
    """
    location = registry_location()
    if is_remote(location):
        text = read_remote_text(location)
        if text is None:
            return {}
        try:
            raw = json.loads(text)
        except json.JSONDecodeError:
            logger.warning(
                f"Zarr registry {location} could not be read; treating as empty"
            )
            return {}
    else:
        path = registry_path()
        if not path.exists():
            return {}
        try:
            with path.open("r", encoding="utf-8") as fh:
                raw = json.load(fh)
        except (OSError, json.JSONDecodeError):
            logger.warning(
                f"Zarr registry {path} could not be read; treating as empty"
            )
            return {}
    plates = raw.get("plates", {})
    return {
        int(plate_id): ZarrPlateEntry.from_dict(entry)
        for plate_id, entry in plates.items()
    }


def _save_registry(entries: dict[int, ZarrPlateEntry]) -> None:
    """Atomic write of the registry via temp file + os.replace.

    A no-op with a remote cache: the remote machine owns its registry
    (recency and pins of a remote store are not tracked from here).
    """
    if remote_root() is not None:
        logger.debug("Remote zarr cache: registry not written locally")
        return
    path = registry_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "plates": {
            str(plate_id): asdict(entry) for plate_id, entry in entries.items()
        }
    }
    # One temp file per process: concurrent writers must not share it.
    tmp = path.with_suffix(f"{path.suffix}.{os.getpid()}.tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, sort_keys=True)
    os.replace(tmp, path)


def upsert(entry: ZarrPlateEntry) -> None:
    """Insert or update a single plate entry."""
    entries = load_registry()
    entries[entry.plate_id] = entry
    _save_registry(entries)


def remove(plate_id: int) -> None:
    """Drop a plate from the registry. No-op if absent."""
    entries = load_registry()
    if plate_id in entries:
        del entries[plate_id]
        _save_registry(entries)


def find_group(plate_id: int) -> ZarrPlateEntry | None:
    """Find the entry whose store holds ``plate_id``'s pixels.

    Prefers an entry keyed by ``plate_id`` itself (its own standalone store);
    otherwise returns the 4i group entry that lists it as a restain member. A
    plate can legitimately have both -- a standalone store built earlier and a
    later 4i store under a different master -- so the direct hit wins.

    Returns:
        The entry, or None if the plate has no cached pixels anywhere.
    """
    entries = load_registry()
    if plate_id in entries:
        return entries[plate_id]
    for entry in entries.values():
        if plate_id in entry.member_plate_ids:
            return entry
    return None


def list_plates() -> list[ZarrPlateEntry]:
    """Return all registry entries, sorted by ``last_accessed`` ascending (LRU first)."""
    entries = load_registry()
    return sorted(entries.values(), key=lambda e: e.last_accessed)


def touch(plate_id: int) -> None:
    """Update ``last_accessed`` for a plate. No-op if absent.

    Called on read (open_plate, read_well) so eviction respects usage.
    """
    entries = load_registry()
    if plate_id not in entries:
        return
    entries[plate_id].last_accessed = _now_iso()
    _save_registry(entries)


def set_pinned(plate_id: int, pinned: bool) -> None:
    """Persistently mark a plate pinned/unpinned. No-op if absent."""
    entries = load_registry()
    if plate_id not in entries:
        return
    entries[plate_id].pinned = pinned
    _save_registry(entries)


def list_pinned() -> list[ZarrPlateEntry]:
    """Return all persistently-pinned plate entries."""
    return [e for e in load_registry().values() if e.pinned]
