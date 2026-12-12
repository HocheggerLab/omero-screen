"""Record how a plate was processed: versions, settings and models.

At the start of each ``omero-screen <plate_id>`` run the pipeline writes one
map annotation on the plate (namespace ``omero-screen/provenance``, replaced on
every run) and logs the same block. It answers, for any plate, which release
processed it, with which flags, on which device and with which segmentation
models and stitch calibration: the defaults now depend on the machine
(Cellpose 4 on an NVIDIA GPU, Cellpose 3 elsewhere), so this cannot be
inferred afterwards.
"""

from __future__ import annotations

import os
import platform
import re
import shlex
import socket
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from typing import Any

from loguru import logger

from omero_screen.backends.base import Store, Target, UnitInfo

#: Packages whose versions are recorded.
VERSIONED = ("omero-screen", "cellpose", "torch", "trackastra", "omero-py")

#: Environment variables (pipeline flags are passed through them) recorded.
SETTINGS_ENV = (
    "OMERO_SCREEN_INFERENCE_MODEL",
    "OMERO_SCREEN_TRACKING_MODEL",
    "OMERO_SCREEN_TRACKING_MODE",
    "OMERO_SCREEN_TRACKING_WINDOW",
    "OMERO_SCREEN_TRACK_CORRECTION",
    "OMERO_SCREEN_USE_GPU",
    "OMERO_SCREEN_CONFIG",
    "OMERO_SCREEN_STITCH_CONFIG",
)


def _version(package: str) -> str:
    try:
        return version(package)
    except PackageNotFoundError:
        return "not installed"


def run_provenance(
    metadata: Any,
    stitch_mode: bool = False,
    segmentation_mode: bool = False,
    delete_existing: bool = False,
) -> dict[str, str]:
    """The provenance record of the run about to process ``metadata``'s plate.

    Args:
        metadata: The plate's ``MetadataParser`` (after ``manage_metadata``).
        stitch_mode: Stitched-well segmentation.
        segmentation_mode: Segmentation only.
        delete_existing: Masks deleted before the run.
    """
    from omero_screen import default_config, settings
    from omero_screen.image_analysis import get_cell_model, get_nucleus_model
    from omero_screen.torch import get_device

    record: dict[str, str] = {
        f"version {pkg}": _version(pkg) for pkg in VERSIONED
    }
    record["python"] = platform.python_version()
    record["command"] = shlex.join(["omero-screen", *sys.argv[1:]])
    record["run started"] = datetime.now(UTC).isoformat(timespec="seconds")
    record["host"] = socket.gethostname()
    record["omero user"] = os.environ.get("USERNAME", "")
    record["site profile"] = settings.load().site or "none"
    record["device"] = str(get_device())
    record["mode"] = (
        ", ".join(
            name
            for name, on in (
                ("stitched", stitch_mode),
                ("segmentation only", segmentation_mode),
                ("masks deleted first", delete_existing),
            )
            if on
        )
        or "per field"
    )
    record["model override"] = default_config.MODEL_OVERRIDE or "none"
    record["nucleus model"] = get_nucleus_model()
    cell_lines = sorted(
        {str(c) for c in metadata.well_data.get("cell_line", [])}
    )
    for cell_line in cell_lines:
        record[f"cell model {cell_line}"] = str(get_cell_model(cell_line))
    pixel_size = getattr(metadata, "pixel_size", None)
    record["pixel size (um)"] = str(pixel_size)
    if stitch_mode:
        from omero_utils.stitching import resolve_stitch_params

        record["stitch parameters"] = str(resolve_stitch_params(pixel_size))
    for var in SETTINGS_ENV:
        if value := os.environ.get(var):
            record[var] = value
    return record


def record_provenance(
    store: Store,
    record: dict[str, str],
    units: Sequence[UnitInfo] | None = None,
) -> None:
    """Replace the provenance record with ``record`` and log it.

    Args:
        store: Where the run's results are stored.
        record: The run's provenance, from :func:`run_provenance`.
        units: A ``--well`` run: the record goes on these wells, and the
            run keeps the provenance of its last full run, which
            :func:`warn_if_results_from_other_version` compares against.
    """
    targets: list[Target] = [None] if units is None else list(units)
    store.write_provenance(targets, record)
    where = (
        "the plate"
        if units is None
        else f"wells {', '.join(u.key for u in units)}"
    )
    lines = "\n".join(f"  {key}: {value}" for key, value in record.items())
    logger.info(f"Provenance of {where}:\n{lines}")


def _release(version_string: str) -> tuple[int, ...]:
    """The numeric release of a version string: ``0.10.8`` -> ``(0, 10, 8)``.

    Empty when the string does not start with a number (e.g. ``not installed``).
    """
    match = re.match(r"\d+(?:\.\d+)*", version_string)
    return tuple(int(part) for part in match[0].split(".")) if match else ()


def warn_if_results_from_other_version(
    store: Store, plate_id: int, run: str = "plate"
) -> None:
    """Warn before merging new rows into results of another pipeline version.

    A ``--well`` (``--image``) run merges its rows into the plate's (dataset's)
    existing tables. If those tables were written by a different omero-screen
    version (read from the run's provenance annotation), the merged table
    mixes versions: log a WARNING naming both. A run with results but no
    provenance gets the same warning with the version unknown. ``run`` names
    the run in the messages.
    """
    previous = store.read_provenance(None).get("version omero-screen")
    current = _version("omero-screen")
    if previous == current:
        return
    if previous is None:
        logger.warning(
            f"The existing results of {run} {plate_id} have no provenance "
            f"record, so their pipeline version is unknown; merging rows "
            f"from omero-screen {current} into them."
        )
        return
    old, new = _release(str(previous)), _release(current)
    if old and new:
        relation = "an older" if old < new else "a newer"
    else:
        relation = "a different"
    logger.warning(
        f"The existing results of {run} {plate_id} come from {relation} "
        f"pipeline version (omero-screen {previous}); merging rows from "
        f"omero-screen {current} into them. Re-run the full {run} for "
        f"results from one version."
    )
