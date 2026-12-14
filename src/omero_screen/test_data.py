"""Example data for trying omero-screen on the local OMERO server.

The plates are on Zenodo (concept record :data:`CONCEPT_RECORD`). Files are
resolved through the concept's *latest* version, so a new Zenodo version
(e.g. one adding the tracking plate) is picked up without a code change.

Each dataset is a set of zip bundles. A bundle holds one plate as exported
from the Operetta, ``<plate>/Images/Index.idx.xml`` plus the TIFFs, and the
plate's ``<plate>/metadata.xlsx``. Loading a dataset:

1. downloads the bundles in parallel into :func:`download_dir`, checking
   each against the md5 Zenodo publishes (files already there are reused);
2. unpacks each into a temporary directory;
3. copies it into the OMERO server container and runs ``omero import``
   there, so the host needs no Java or OMERO CLI;
4. attaches ``metadata.xlsx`` to the plate.

Each dataset has its own screen (:attr:`Dataset.screen`), tagged
:data:`PROJECT_TAG`. Plates already in a demo screen (matched by name) are not
imported again.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
import urllib.request
import zipfile
from collections.abc import Callable, Generator, Iterable
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from omero_screen import local_server

#: Zenodo concept record of the example data (all versions).
CONCEPT_RECORD = "25010469"
#: API URL of the latest version of the concept record.
LATEST_URL = f"https://zenodo.org/api/records/{CONCEPT_RECORD}/versions/latest"
#: DOI that always resolves to the latest version.
CONCEPT_DOI = f"10.5281/zenodo.{CONCEPT_RECORD}"
#: The omero-screen documentation.
DOCS_URL = "https://hocheggerlab.github.io/omero-screen/"
#: Tag on each demo screen: CellView reads it as the project, and the screen
#: name as the experiment, so ``cellview import plate`` needs no typing.
PROJECT_TAG = "OmeroScreen demo"
#: Where bundles are unpacked inside the server container.
CONTAINER_DIR = "/tmp/omero-screen-test-data"
#: The OMERO CLI inside the server container.
CONTAINER_OMERO = "/opt/omero/server/venv3/bin/omero"
_CHUNK = 1 << 20


class TestDataError(RuntimeError):
    """Raised when example data cannot be fetched or imported."""

    __test__ = False  # not a pytest test class, despite the name


@dataclass(frozen=True)
class Dataset:
    """A named set of example plates.

    Attributes:
        name: The CLI flag without dashes (``if``, ``4i``, ``track``).
        title: One-line description.
        bundles: Zip file names on Zenodo, one plate each.
        screen: The OMERO screen the plates go into (a CellView experiment).
    """

    name: str
    title: str
    bundles: tuple[str, ...]
    screen: str


DATASETS: dict[str, Dataset] = {
    d.name: d
    for d in (
        Dataset(
            "if",
            "Immunofluorescence: EdU cell-cycle screen, 3 repeats, "
            "3x3 fields per well",
            (
                "260508_RPEWT_Omero_siRNA_rep1.zip",
                "260508_RPEWT_Omero_siRNA_rep2.zip",
                "260508_RPEWT_Omero_siRNA_rep3.zip",
            ),
            "OmeroScreen demo IF",
        ),
        Dataset(
            "4i",
            "Iterative staining (4i): two staining rounds of one plate, "
            "Scrm and CyclinA2 wells",
            (
                "260515_RPEWT_siPPPase_4i_Y15Cdk1_Tub_rep1.zip",
                "260515_RPEWT_siPPPase_4i_CycA_H2AX_rep1.zip",
            ),
            "OmeroScreen demo 4i",
        ),
        Dataset(
            "track",
            "Live-cell tracking: a short timelapse",
            (),
            "OmeroScreen demo tracking",
        ),
    )
}

#: Every demo screen; only plates in these count as example data.
DEMO_SCREENS: tuple[str, ...] = tuple(d.screen for d in DATASETS.values())


@dataclass(frozen=True)
class RemoteFile:
    """A file of the Zenodo record."""

    name: str
    url: str
    size: int
    md5: str


def plate_name(bundle: str) -> str:
    """The plate name of a bundle: its file name without ``.zip``."""
    return bundle.removesuffix(".zip")


def next_steps(
    dataset: str, plate_ids: list[int], flag: str = ""
) -> list[str]:
    """Commands to run after loading ``dataset``, with its plate IDs.

    Args:
        dataset: The dataset name (``if``, ``4i``).
        plate_ids: The plate IDs, in the order of the dataset's bundles.
        flag: Appended to each command, e.g. ``" --profile local"``.
    """
    if dataset == "4i":
        return [
            *(f"omero-screen {i} --stitch{flag}" for i in plate_ids),
            "then align and merge the rounds: " + DOCS_URL + "cyclic_if/",
        ]
    first, *others = plate_ids
    lines = [f"omero-screen {first}{flag}"]
    if others:
        lines.append("the other repeats: " + ", ".join(str(i) for i in others))
    return lines


def download_dir() -> Path:
    """Where downloaded bundles are kept, so a re-run does not fetch again."""
    return Path.home() / ".cache" / "omero-screen" / "test-data"


def _get_json(url: str) -> Any:
    with urllib.request.urlopen(url, timeout=60) as response:
        return json.load(response)


def resolve_files(
    get_json: Callable[[str], Any] = _get_json,
) -> dict[str, RemoteFile]:
    """Files of the latest version of the record, by name.

    Raises:
        TestDataError: Zenodo cannot be reached or answers unexpectedly.
    """
    try:
        record = get_json(LATEST_URL)
    except OSError as err:
        raise TestDataError(
            f"Cannot reach Zenodo ({err}). Check your internet connection, "
            f"or download the files by hand from https://doi.org/{CONCEPT_DOI}"
        ) from err
    files = {}
    for entry in record.get("files", []):
        algorithm, _, digest = entry["checksum"].partition(":")
        if algorithm != "md5":
            raise TestDataError(f"Unexpected checksum {entry['checksum']!r}")
        files[entry["key"]] = RemoteFile(
            name=entry["key"],
            url=entry["links"]["self"],
            size=int(entry["size"]),
            md5=digest,
        )
    return files


def md5(path: Path) -> str:
    """Hex md5 of a file."""
    digest = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(_CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _open_url(url: str) -> Any:
    return urllib.request.urlopen(url, timeout=60)


def download(
    remote: RemoteFile,
    dest_dir: Path,
    *,
    progress: Callable[[int], None] = lambda n: None,
    open_url: Callable[[str], Any] = _open_url,
) -> tuple[Path, bool]:
    """Download one file unless a copy with the right md5 is there.

    Args:
        remote: The file to fetch.
        dest_dir: Directory to put it in.
        progress: Called with the number of bytes of each chunk received,
            or with the full size when the file is already there.
        open_url: Opens the URL (replaced in tests).

    Returns:
        The local path, and whether it was downloaded (False: reused).

    Raises:
        TestDataError: The download failed or its checksum is wrong.
    """
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / remote.name
    if (
        dest.exists()
        and dest.stat().st_size == remote.size
        and md5(dest) == remote.md5
    ):
        progress(remote.size)
        return dest, False
    partial = dest.with_name(dest.name + ".part")
    digest = hashlib.md5(usedforsecurity=False)
    try:
        with open_url(remote.url) as response, partial.open("wb") as out:
            for chunk in iter(lambda: response.read(_CHUNK), b""):
                out.write(chunk)
                digest.update(chunk)
                progress(len(chunk))
    except OSError as err:
        partial.unlink(missing_ok=True)
        raise TestDataError(
            f"Download of {remote.name} failed: {err}"
        ) from err
    if digest.hexdigest() != remote.md5:
        partial.unlink()
        raise TestDataError(
            f"{remote.name} arrived damaged (checksum mismatch); run the "
            "command again to retry."
        )
    partial.replace(dest)
    return dest, True


def download_all(
    remotes: Iterable[RemoteFile],
    dest_dir: Path,
    *,
    workers: int = 3,
    progress: Callable[[int], None] = lambda n: None,
    open_url: Callable[[str], Any] = _open_url,
) -> list[Path]:
    """Download several files in parallel; paths in the order given."""
    remotes = list(remotes)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [
            pool.submit(
                download, r, dest_dir, progress=progress, open_url=open_url
            )
            for r in remotes
        ]
        return [f.result()[0] for f in futures]


def extract(bundle: Path, dest_dir: Path) -> Path:
    """Unpack a bundle; return its plate directory.

    Raises:
        TestDataError: The zip is not a plate bundle, or has unsafe paths.
    """
    name = plate_name(bundle.name)
    root = dest_dir.resolve()
    with zipfile.ZipFile(bundle) as archive:
        for member in archive.namelist():
            target = (root / member).resolve()
            if not target.is_relative_to(root):
                raise TestDataError(f"{bundle.name}: unsafe path {member!r}")
        archive.extractall(root)
    plate_dir = root / name
    if not (plate_dir / "Images" / "Index.idx.xml").is_file():
        raise TestDataError(
            f"{bundle.name} is not a plate bundle (no {name}/Images/Index.idx.xml)"
        )
    return plate_dir


# --- import into the local server ---------------------------------------------


def _docker(*args: str) -> str:
    result = local_server._run(["docker", *args])
    if result.returncode != 0:
        raise TestDataError(
            f"docker {' '.join(args[:2])} failed:\n{result.stderr or result.stdout}"
        )
    return result.stdout


def import_plate(plate_dir: Path, screen: str) -> None:
    """Import a plate directory into the local server, inside the container.

    The plate goes into ``screen`` (created if needed) and is named after
    the directory.
    """
    name = plate_dir.name
    inside = f"{CONTAINER_DIR}/{name}"
    container = local_server.SERVER_CONTAINER
    _docker("exec", container, "mkdir", "-p", CONTAINER_DIR)
    _docker("cp", str(plate_dir), f"{container}:{CONTAINER_DIR}/")
    try:
        _docker(
            "exec",
            container,
            CONTAINER_OMERO,
            "import",
            "-s",
            "localhost",
            "-u",
            local_server.USERNAME,
            "-w",
            local_server.PASSWORD,
            "-T",
            f"Screen:name:{screen}",
            "-n",
            name,
            "--no-upgrade-check",
            f"{inside}/Images/Index.idx.xml",
        )
    finally:
        local_server._run(["docker", "exec", container, "rm", "-rf", inside])


@contextmanager
def connect() -> Generator[Any]:
    """A gateway to the local server as root, across all groups."""
    from omero.gateway import BlitzGateway

    conn = BlitzGateway(
        local_server.USERNAME,
        local_server.PASSWORD,
        host=local_server.HOST,
        port=local_server.PORT,
    )
    if not conn.connect():
        raise TestDataError(
            "Cannot log in to the local OMERO server; is it running? "
            "(omero-screen server start)"
        )
    conn.SERVICE_OPTS.setOmeroGroup("-1")
    try:
        yield conn
    finally:
        conn.close()


def demo_screens(conn: Any) -> list[Any]:
    """The demo screens on the server (see :data:`DEMO_SCREENS`)."""
    return [
        screen
        for name in DEMO_SCREENS
        for screen in conn.getObjects("Screen", attributes={"name": name})
    ]


def find_plate(conn: Any, name: str) -> Any | None:
    """The plate named ``name`` in a demo screen.

    Plates outside those screens do not count, so copies imported by hand
    are left alone. With several matches, the newest wins.
    """
    plates = [
        plate
        for screen in demo_screens(conn)
        for plate in screen.listChildren()
        if plate.getName() == name
    ]
    return max(plates, key=lambda p: p.getId()) if plates else None


def tag_screen(conn: Any, screen_name: str) -> None:
    """Give the screen the tag :data:`PROJECT_TAG`, unless it has it."""
    from omero.gateway import TagAnnotationWrapper

    for screen in conn.getObjects("Screen", attributes={"name": screen_name}):
        tags = [
            ann.getValue()
            for ann in screen.listAnnotations()
            if isinstance(ann, TagAnnotationWrapper)
        ]
        if PROJECT_TAG in tags:
            continue
        group = screen.getDetails().getGroup().getId()
        conn.SERVICE_OPTS.setOmeroGroup(str(group))
        tag = TagAnnotationWrapper(conn)
        tag.setValue(PROJECT_TAG)
        tag.save()
        screen.linkAnnotation(tag)
        conn.SERVICE_OPTS.setOmeroGroup("-1")


def has_metadata(plate: Any) -> bool:
    """Whether the plate has an ``.xlsx`` attachment."""
    from omero_utils.attachments import get_file_attachments

    return bool(get_file_attachments(plate, ".xlsx"))


def attach_metadata(conn: Any, plate: Any, path: Path) -> None:
    """Attach ``metadata.xlsx`` to the plate, in the plate's group.

    Saves need a concrete group; :func:`connect` reads across all (``-1``).
    """
    conn.SERVICE_OPTS.setOmeroGroup(str(plate.getDetails().getGroup().getId()))
    ann = conn.createFileAnnfromLocalFile(
        str(path),
        mimetype=(
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        ),
    )
    plate.linkAnnotation(ann)
    conn.SERVICE_OPTS.setOmeroGroup("-1")


def free_space_needed(remotes: Iterable[RemoteFile]) -> int:
    """Bytes of download still to fetch (files not yet complete locally)."""
    total = 0
    for remote in remotes:
        dest = download_dir() / remote.name
        if not (dest.exists() and dest.stat().st_size == remote.size):
            total += remote.size
    return total


def workdir() -> tempfile.TemporaryDirectory[str]:
    """Scratch directory for unpacking, beside the downloads."""
    download_dir().mkdir(parents=True, exist_ok=True)
    return tempfile.TemporaryDirectory(prefix="unpack-", dir=download_dir())


def disk_free(path: Path) -> int:
    """Free bytes on the file system holding ``path``."""
    path.mkdir(parents=True, exist_ok=True)
    return shutil.disk_usage(path).free


# --- removal ------------------------------------------------------------------


@dataclass
class DemoPlates:
    """What :func:`find_demo` found on the local server for removal.

    Attributes:
        plates: ``{plate ID: name}`` of the demo plates to remove.
        datasets: IDs of the pipeline's per-plate datasets (masks,
            flatfields) in the "Screens" project, named by plate ID.
        screens: IDs of demo screens left empty once the plates are gone.
    """

    plates: dict[int, str]
    datasets: list[int]
    screens: list[int]


def find_demo(conn: Any, names: Iterable[str] | None = None) -> DemoPlates:
    """The demo plates (all, or those named), their datasets and screens.

    Only plates inside the demo screens are considered.
    """
    wanted = set(names) if names is not None else None
    plates: dict[int, str] = {}
    screens = []
    for screen in demo_screens(conn):
        children = list(screen.listChildren())
        chosen = [
            p for p in children if wanted is None or p.getName() in wanted
        ]
        plates.update({p.getId(): p.getName() for p in chosen})
        if len(chosen) == len(children):
            screens.append(screen.getId())
    datasets = [
        dataset.getId()
        for plate_id in plates
        for dataset in conn.getObjects(
            "Dataset", attributes={"name": str(plate_id)}
        )
        if any(p.getName() == "Screens" for p in dataset.listParents())
    ]
    return DemoPlates(plates, datasets, screens)


def delete_demo(conn: Any, demo: DemoPlates) -> None:
    """Delete the plates (images, results, attachments), datasets, screens."""
    for kind, ids in (
        ("Plate", list(demo.plates)),
        ("Dataset", demo.datasets),
        ("Screen", demo.screens),
    ):
        if ids:
            conn.deleteObjects(
                kind, ids, deleteAnns=True, deleteChildren=True, wait=True
            )


def settings_target_local_server() -> bool:
    """Whether the OMERO host and port in effect are the local server's."""
    import os

    host = os.environ.get("HOST", "")
    port = os.environ.get("OMERO_PORT") or str(local_server.PORT)
    return host in {"localhost", "127.0.0.1"} and port == str(
        local_server.PORT
    )


def cache_root() -> Path:
    """The cache root of the active profile (``OMERO_SCREEN_CACHE_PATH``)."""
    import os

    return Path(
        os.environ.get("OMERO_SCREEN_CACHE_PATH")
        or Path.home() / "omero-cache"
    ).expanduser()


def clear_cache(plate_ids: Iterable[int]) -> list[Path]:
    """Delete the plates' zarr stores; return what was removed.

    With napari installed, eviction also drops the cache registry entries.
    """
    try:
        from omero_screen_napari.zarr_cache.eviction import evict_plate
    except ImportError:
        evict_plate = None
    removed = []
    zarr = cache_root() / "zarr"
    for plate_id in plate_ids:
        if evict_plate is not None:
            evict_plate(plate_id)
        for suffix in (".zarr", ".zarr.tmp", ".corrections"):
            path = zarr / f"plate_{plate_id}{suffix}"
            if path.exists():
                shutil.rmtree(path, ignore_errors=True)
                removed.append(path)
    return removed


def clear_cellview(plate_ids: Iterable[int]) -> Path | None:
    """Delete the plates from the active profile's CellView database.

    Returns:
        The database path, or None when there is no database yet.
    """
    import os

    path = os.environ.get("DATABASE_PATH")
    db_path = Path(path).expanduser() if path else None
    if db_path is None or not db_path.exists():
        return None
    from cellview.db.clean_up import clean_up_db, del_measurements_by_plate_id
    from cellview.db.db import CellViewDB

    db = CellViewDB(db_path)
    conn = db.connect()
    try:
        for plate_id in plate_ids:
            del_measurements_by_plate_id(db, conn, plate_id)
        clean_up_db(db, conn)
    finally:
        conn.close()
    return db_path
