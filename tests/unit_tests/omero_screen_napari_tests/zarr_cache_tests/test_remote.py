"""Reading the zarr cache from a remote machine over HTTP (#124).

The cache is built in one directory, served by a local HTTP server (standing
in for ``tailscale serve`` on the analysis machine), and read back with
``OMERO_SCREEN_ZARR_REMOTE`` set while the local cache root is empty: every
read must then come over HTTP and give the same arrays as a local read.
"""

from __future__ import annotations

import functools
import threading
from collections.abc import Iterator
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest
from omero_screen_napari.zarr_cache import (
    PlateZarrWriter,
    ZarrPlateEntry,
    cached_wells,
    enforce_size_cap,
    evict_plate,
    fetch_crop,
    load_registry,
    plate_info,
    plate_zarr_exists,
    plate_zarr_location,
    plate_zarr_path,
    read_well,
    resolve_to_zarr,
    upsert,
)
from omero_screen_napari.zarr_cache import crop as crop_module
from omero_screen_napari.zarr_cache import paths as paths_module
from omero_screen_napari.zarr_cache import reader as reader_module
from omero_screen_napari.zarr_cache.builder import (
    RemoteCacheError,
    build_plate_zarr,
)

PLATE = 310


class _QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        """Keep the test output clean."""


@pytest.fixture
def built(synth_well_data, isolated_cache: Path) -> dict[str, np.ndarray]:
    """A two-well plate built in the (local) cache, as a remote machine would."""
    image, nuc, cell = synth_well_data(h=256, w=256, c=2)
    writer = PlateZarrWriter(
        plate_id=PLATE,
        plate_name="remote",
        channel_names=["DAPI", "Tub"],
        pixel_size_um=0.6,
        n_timepoints=1,
    )
    writer.ensure_plate(all_wells=["A1", "B2"])
    writer.write_well("A1", image, nuc, cell)
    upsert(
        ZarrPlateEntry(plate_id=PLATE, plate_name="remote", n_wells_written=1)
    )
    return {"image": image, "nuclei": nuc}


@pytest.fixture
def remote(
    built: dict[str, np.ndarray],
    isolated_cache: Path,
    tmp_path_factory: pytest.TempPathFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[str]:
    """Serve the built cache over HTTP and point napari at it.

    The local cache root is then switched to an empty directory, so a read
    that silently fell back to local files would fail.
    """
    served = Path(paths_module._zarr_root())
    handler = functools.partial(_QuietHandler, directory=str(served))
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    monkeypatch.setenv(
        "OMERO_SCREEN_CACHE_PATH", str(tmp_path_factory.mktemp("empty"))
    )
    monkeypatch.setenv(paths_module.REMOTE_ENV, url)
    paths_module._exists_cache.clear()
    reader_module._open_cached_root.cache_clear()
    crop_module._open_cached_root.cache_clear()
    yield url.rstrip("/")
    server.shutdown()
    paths_module._exists_cache.clear()
    reader_module._open_cached_root.cache_clear()
    crop_module._open_cached_root.cache_clear()


def test_location_is_the_remote_url(remote: str) -> None:
    """Reads go to the URL; the local path stays the local path."""
    assert plate_zarr_location(PLATE) == f"{remote}/plate_{PLATE}.zarr"
    assert not plate_zarr_path(PLATE).exists(), "nothing local"
    assert plate_zarr_exists(PLATE)
    assert not plate_zarr_exists(PLATE + 1)


def test_wells_and_pixels_come_over_http(
    remote: str, built: dict[str, np.ndarray]
) -> None:
    """The remote read gives exactly the arrays that were written."""
    assert cached_wells(PLATE) == ["A1"], "B2 is advertised but not built"
    data = read_well(PLATE, "A1")
    np.testing.assert_array_equal(np.asarray(data["image"][0]), built["image"])
    np.testing.assert_array_equal(
        np.asarray(data["nuclei"][0]), built["nuclei"]
    )
    assert plate_info(PLATE)["channel_names"] == ["DAPI", "Tub"]


def test_crops_come_over_http(
    remote: str, built: dict[str, np.ndarray]
) -> None:
    """The crop API (galleries, training) reads the remote store too."""
    handle = resolve_to_zarr(PLATE)
    assert handle is not None and str(handle.path).startswith("http")
    crop = fetch_crop(PLATE, "A1", 1, centroid=(128.0, 128.0), size=32)
    np.testing.assert_array_equal(crop, built["image"][0, :, 112:144, 112:144])


def test_registry_is_read_remotely_and_never_written(remote: str) -> None:
    """The remote registry lists the plate; local writes are skipped."""
    assert PLATE in load_registry()
    upsert(ZarrPlateEntry(plate_id=999, plate_name="x"))
    assert not Path(paths_module.registry_path()).exists()


def test_no_local_build_or_eviction_while_remote(remote: str) -> None:
    """Building or evicting from here would act on the wrong machine."""
    with pytest.raises(RemoteCacheError, match="build it on that machine"):
        next(build_plate_zarr(PLATE, conn=None))  # type: ignore[arg-type]
    assert evict_plate(PLATE) == 0
    assert enforce_size_cap(extra_bytes=10**15, cap_bytes=1) == []


def test_unset_remote_is_local_as_before(
    built: dict[str, np.ndarray], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without OMERO_SCREEN_ZARR_REMOTE the location is the local path."""
    monkeypatch.delenv(paths_module.REMOTE_ENV, raising=False)
    assert plate_zarr_location(PLATE) == str(plate_zarr_path(PLATE))
    assert plate_zarr_exists(PLATE)
    assert cached_wells(PLATE) == ["A1"]
