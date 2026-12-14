"""``omero_screen.test_data``: Zenodo lookup, checked downloads, bundles."""

import hashlib
import io
import zipfile
from pathlib import Path
from typing import Any

import pytest
from click.testing import CliRunner

from omero_screen import setup_cli, test_data


def _record(*files: tuple[str, bytes]) -> dict[str, Any]:
    return {
        "files": [
            {
                "key": name,
                "size": len(data),
                "checksum": "md5:" + hashlib.md5(data).hexdigest(),
                "links": {"self": f"https://zenodo.test/{name}/content"},
            }
            for name, data in files
        ]
    }


class FakeUrls:
    """Serves bytes by URL and counts the requests."""

    def __init__(self, files: dict[str, bytes]) -> None:
        self.files = files
        self.opened: list[str] = []

    def __call__(self, url: str) -> io.BytesIO:
        self.opened.append(url)
        name = url.split("/")[-2]
        return io.BytesIO(self.files[name])


def _remote(name: str, data: bytes) -> test_data.RemoteFile:
    files = test_data.resolve_files(lambda url: _record((name, data)))
    return files[name]


def test_resolve_files_uses_the_latest_version_of_the_concept_record() -> None:
    asked: list[str] = []

    def get_json(url: str) -> dict[str, Any]:
        asked.append(url)
        return _record(("a.zip", b"abc"))

    files = test_data.resolve_files(get_json)
    assert asked == [test_data.LATEST_URL]
    assert "versions/latest" in test_data.LATEST_URL
    assert files["a.zip"].size == 3
    assert files["a.zip"].md5 == hashlib.md5(b"abc").hexdigest()


def test_resolve_files_offline_says_where_to_get_the_files() -> None:
    def offline(url: str) -> Any:
        raise OSError("no network")

    with pytest.raises(test_data.TestDataError, match="doi.org"):
        test_data.resolve_files(offline)


def test_download_checks_md5_and_reuses_a_good_copy(tmp_path: Path) -> None:
    remote = _remote("a.zip", b"payload")
    urls = FakeUrls({"a.zip": b"payload"})
    path, fetched = test_data.download(remote, tmp_path, open_url=urls)
    assert fetched and path.read_bytes() == b"payload"
    _, fetched = test_data.download(remote, tmp_path, open_url=urls)
    assert not fetched
    assert len(urls.opened) == 1


def test_download_rejects_a_damaged_file(tmp_path: Path) -> None:
    remote = _remote("a.zip", b"payload")
    urls = FakeUrls({"a.zip": b"payloaX"})
    with pytest.raises(test_data.TestDataError, match="checksum"):
        test_data.download(remote, tmp_path, open_url=urls)
    assert list(tmp_path.iterdir()) == []


def test_download_all_keeps_the_order(tmp_path: Path) -> None:
    data = {f"{i}.zip": bytes([i]) * 100 for i in range(4)}
    remotes = [_remote(n, d) for n, d in data.items()]
    seen: list[int] = []
    paths = test_data.download_all(
        remotes, tmp_path, open_url=FakeUrls(data), progress=seen.append
    )
    assert [p.name for p in paths] == list(data)
    assert sum(seen) == 400


def _bundle(path: Path, name: str, members: dict[str, bytes]) -> Path:
    with zipfile.ZipFile(path, "w") as archive:
        for member, data in members.items():
            archive.writestr(member, data)
    return path


def test_extract_returns_the_plate_directory(tmp_path: Path) -> None:
    bundle = _bundle(
        tmp_path / "plate1.zip",
        "plate1",
        {
            "plate1/Images/Index.idx.xml": b"<xml/>",
            "plate1/metadata.xlsx": b"x",
        },
    )
    out = tmp_path / "out"
    out.mkdir()
    plate_dir = test_data.extract(bundle, out)
    assert plate_dir.name == "plate1"
    assert (plate_dir / "metadata.xlsx").exists()


def test_extract_refuses_paths_outside_the_target(tmp_path: Path) -> None:
    bundle = _bundle(tmp_path / "evil.zip", "evil", {"../escape.txt": b"x"})
    out = tmp_path / "out"
    out.mkdir()
    with pytest.raises(test_data.TestDataError, match="unsafe"):
        test_data.extract(bundle, out)
    assert not (tmp_path / "escape.txt").exists()


def test_extract_requires_an_operetta_index(tmp_path: Path) -> None:
    bundle = _bundle(tmp_path / "p.zip", "p", {"p/readme.txt": b"x"})
    with pytest.raises(test_data.TestDataError, match="Index.idx.xml"):
        test_data.extract(bundle, tmp_path)


def test_every_dataset_bundle_names_its_plate() -> None:
    for ds in test_data.DATASETS.values():
        for bundle in ds.bundles:
            assert bundle.endswith(".zip")
            assert test_data.plate_name(bundle) + ".zip" == bundle


def test_cli_without_a_flag_lists_the_datasets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        test_data,
        "resolve_files",
        lambda: {
            b: test_data.RemoteFile(b, "u", 100_000_000, "m")
            for ds in test_data.DATASETS.values()
            for b in ds.bundles
        },
    )
    result = CliRunner().invoke(setup_cli.cli, ["test-data"])
    assert result.exit_code == 0, result.output
    assert "--if" in result.output and "300 MB" in result.output
    assert "coming soon" in result.output


def test_cli_track_only_says_not_published(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def must_not_run() -> None:
        raise AssertionError("should not need the server")

    monkeypatch.setattr(setup_cli, "_require_local_server", must_not_run)
    result = CliRunner().invoke(setup_cli.cli, ["test-data", "--track"])
    assert result.exit_code == 0, result.output
    assert "not published yet" in result.output


def test_cli_needs_the_local_server(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from omero_screen import local_server

    monkeypatch.setattr(local_server, "running_services", lambda: set())
    result = CliRunner().invoke(setup_cli.cli, ["test-data", "--if"])
    assert result.exit_code == 1
    assert "omero-screen server start" in result.output
    assert "Traceback" not in result.output


class _Obj:
    """Minimal stand-in for an OMERO wrapper."""

    def __init__(self, oid: int, name: str, children=(), parents=()) -> None:  # noqa: ANN001
        self.oid, self.name = oid, name
        self.children, self.parents = list(children), list(parents)

    def getId(self) -> int:  # noqa: N802
        return self.oid

    def getName(self) -> str:  # noqa: N802
        return self.name

    def listChildren(self) -> list["_Obj"]:  # noqa: N802
        return self.children

    def listParents(self) -> list["_Obj"]:  # noqa: N802
        return self.parents


class _Conn:
    def __init__(self, screens: list[_Obj], datasets: list[_Obj]) -> None:
        self.screens, self.datasets = screens, datasets
        self.deleted: list[tuple[str, list[int]]] = []

    def getObjects(  # noqa: N802
        self, kind: str, attributes: dict[str, str]
    ) -> list[_Obj]:
        pool = self.screens if kind == "Screen" else self.datasets
        return [o for o in pool if o.getName() == attributes["name"]]

    def deleteObjects(self, kind: str, ids: list[int], **kwargs: Any) -> None:  # noqa: N802
        self.deleted.append((kind, ids))


def _demo_server() -> _Conn:
    screens_project = _Obj(1, "Screens")
    other_project = _Obj(2, "Mine")
    screen = _Obj(
        10,
        test_data.DATASETS["if"].screen,
        [_Obj(101, "rep1"), _Obj(102, "rep2"), _Obj(103, "4i")],
    )
    datasets = [
        _Obj(201, "101", parents=[screens_project]),
        _Obj(202, "102", parents=[other_project]),
    ]
    return _Conn(
        [_Obj(11, "Another screen", [_Obj(104, "rep1")]), screen], datasets
    )


def test_find_demo_only_takes_plates_in_the_demo_screen() -> None:
    demo = test_data.find_demo(_demo_server())
    assert demo.plates == {101: "rep1", 102: "rep2", 103: "4i"}
    assert demo.datasets == [201]  # not the user's dataset in another project
    assert demo.screens == [10]


def test_find_demo_by_name_keeps_a_screen_that_is_not_emptied() -> None:
    demo = test_data.find_demo(_demo_server(), ["rep1", "rep2"])
    assert set(demo.plates) == {101, 102}
    assert demo.screens == []


def test_delete_demo_deletes_plates_then_datasets_then_screens() -> None:
    conn = _demo_server()
    test_data.delete_demo(conn, test_data.find_demo(conn))
    assert conn.deleted == [
        ("Plate", [101, 102, 103]),
        ("Dataset", [201]),
        ("Screen", [10]),
    ]


@pytest.mark.parametrize(
    ("host", "port", "local"),
    [
        ("localhost", None, True),
        ("127.0.0.1", "4064", True),
        ("ome2.example.org", None, False),
        ("127.0.0.2", "4064", False),
        ("localhost", "4065", False),
    ],
)
def test_caches_are_cleared_only_for_the_local_server(
    monkeypatch: pytest.MonkeyPatch, host: str, port: str | None, local: bool
) -> None:
    monkeypatch.setenv("HOST", host)
    if port is None:
        monkeypatch.delenv("OMERO_PORT", raising=False)
    else:
        monkeypatch.setenv("OMERO_PORT", port)
    assert test_data.settings_target_local_server() is local


def test_clear_cache_removes_only_the_given_plates(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("OMERO_SCREEN_CACHE_PATH", str(tmp_path))
    zarr = tmp_path / "zarr"
    for name in ("plate_7.zarr", "plate_7.corrections", "plate_8.zarr"):
        (zarr / name).mkdir(parents=True)
    test_data.clear_cache([7])
    assert sorted(p.name for p in zarr.iterdir()) == ["plate_8.zarr"]


def test_cli_remove_with_nothing_to_remove(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from contextlib import contextmanager

    @contextmanager
    def empty_server():  # noqa: ANN202
        yield _Conn([], [])

    monkeypatch.setattr(setup_cli, "_require_local_server", lambda: None)
    monkeypatch.setattr(test_data, "connect", empty_server)
    result = CliRunner().invoke(setup_cli.cli, ["test-data", "--remove"])
    assert result.exit_code == 0, result.output
    assert "No example plates" in result.output


def test_next_steps_per_dataset() -> None:
    assert test_data.next_steps("if", [1, 2, 3], " --profile local") == [
        "omero-screen 1 --profile local",
        "the other repeats: 2, 3",
    ]
    steps = test_data.next_steps("4i", [5, 6])
    assert steps[:2] == ["omero-screen 5 --stitch", "omero-screen 6 --stitch"]
    assert "cyclic_if" in steps[2]


def test_each_dataset_has_its_own_demo_screen() -> None:
    screens = [ds.screen for ds in test_data.DATASETS.values()]
    assert len(set(screens)) == len(screens)
    assert set(test_data.DEMO_SCREENS) == set(screens)
