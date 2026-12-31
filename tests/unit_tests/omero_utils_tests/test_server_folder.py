"""One cache folder per OMERO server (omero_utils.server_folder)."""

from pathlib import Path

import pytest
from omero_utils.server_folder import cache_root


@pytest.fixture
def base(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    base = tmp_path / "cache"
    monkeypatch.setenv("OMERO_SCREEN_CACHE_PATH", str(base))
    monkeypatch.delenv("HOST", raising=False)
    monkeypatch.delenv("OMERO_PORT", raising=False)
    return base


def _root(monkeypatch: pytest.MonkeyPatch, host: str, port: str = "") -> Path:
    monkeypatch.setenv("HOST", host)
    monkeypatch.setenv("OMERO_PORT", port)
    return cache_root()


def test_existing_cache_stays_with_the_remote_server(base, monkeypatch) -> None:
    (base / "images").mkdir(parents=True)
    # A local test server, even if it runs first, does not take it over.
    assert _root(monkeypatch, "localhost") == base / "servers" / "localhost"
    assert _root(monkeypatch, "omero.example") == base
    assert _root(monkeypatch, "localhost") == base / "servers" / "localhost"
    assert _root(monkeypatch, "other.example") == base / "servers" / "other.example"
    assert _root(monkeypatch, "OMERO.example", "4064") == base


def test_first_server_owns_a_new_cache(base, monkeypatch) -> None:
    assert _root(monkeypatch, "localhost") == base
    assert _root(monkeypatch, "127.0.0.1") == base
    assert _root(monkeypatch, "omero.example") == base / "servers" / "omero.example"


def test_local_servers_are_told_apart(base, monkeypatch) -> None:
    roots = {
        _root(monkeypatch, "localhost"),
        _root(monkeypatch, "127.0.0.2"),
        _root(monkeypatch, "localhost", "14064"),
    }
    assert len(roots) == 3


def test_host_is_a_safe_folder_name(base, monkeypatch) -> None:
    _root(monkeypatch, "omero.example")
    odd = _root(monkeypatch, "wss://web.example/../ws")
    assert odd.parent == base / "servers"


def test_no_host_uses_the_top_level_without_claiming(base) -> None:
    assert cache_root() == base
    assert not base.exists()


def test_correction_and_zarr_share_the_server_folder(base, monkeypatch) -> None:
    from omero_screen_napari.zarr_cache.paths import plate_zarr_path
    from omero_screen_track.corrections import correction_dir

    _root(monkeypatch, "omero.example")
    _root(monkeypatch, "other.example")
    zarr = base / "servers" / "other.example" / "zarr"
    assert plate_zarr_path(1) == zarr / "plate_1.zarr"
    assert correction_dir(1) == zarr / "plate_1.corrections"
