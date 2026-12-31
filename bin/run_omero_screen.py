#!/usr/bin/env python3
"""Command-line entry point for the OMERO-Screen analysis pipeline.

Running a plate is the whole point of the package: this module configures the
environment from the command line, then hands the plate IDs to
``omero_screen.loops.plate_loop`` (Dataset IDs to
``omero_screen.loops.dataset_loop``; ``--screen`` and ``--project`` expand to
their plates and datasets).

The exported :data:`cli` command is what Great Docs renders as CLI reference
and what ``CliRunner`` drives in tests. Every heavy import — OMERO, Torch,
Cellpose, the pipeline itself — happens inside the callback, after parsing and
after the environment variables have been set, because the package ``__init__``
reads several of them at import time.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Sequence
from typing import Any

import click

TRACK_DEFAULT_MODEL = "general_2d"


class ArgparseCompatCommand(click.Command):
    """Preserve two argparse spellings Click does not accept natively.

    ``--inference A B C``
        argparse's ``nargs="+"`` takes several values after one flag; Click's
        ``multiple=True`` wants the flag repeated. Values are expanded into
        the repeated form before parsing, so both spellings work.

    ``--track [MODEL]``
        argparse's ``nargs="?"`` with a ``const`` makes the value optional:
        a bare ``--track`` means ``general_2d``. Click 8.3 rejects a bare
        flag even when ``flag_value`` is set, so a bare occurrence is
        rewritten to its default value here.

    A cousin of this class lives in ``cellclass.cli`` and
    ``omero_screen_napari.trainingdata_db.cli``. The duplication is
    deliberate: ``omero_utils`` — the obvious shared home — calls
    ``set_env_vars()`` at import, which would drag OMERO configuration into
    every ``--help``.
    """

    def __init__(
        self,
        *args: Any,
        variadic_options: Sequence[str] = (),
        optional_value_options: dict[str, str] | None = None,
        **kwargs: Any,
    ) -> None:
        """Record which options need argparse-compatible rewriting."""
        self._variadic_options = frozenset(variadic_options)
        self._optional_value_options = dict(optional_value_options or {})
        super().__init__(*args, **kwargs)

    def parse_args(self, ctx: click.Context, args: list[str]) -> list[str]:
        """Rewrite argparse-style tokens into Click's representation."""
        expanded: list[str] = []
        index = 0
        while index < len(args):
            token = args[index]

            if token in self._variadic_options:
                index += 1
                if index == len(args) or args[index].startswith("-"):
                    expanded.append(token)
                    continue
                while index < len(args) and not args[index].startswith("-"):
                    expanded.extend((token, args[index]))
                    index += 1
                continue

            if token in self._optional_value_options:
                index += 1
                if index == len(args) or args[index].startswith("-"):
                    # Bare flag: supply the argparse `const`.
                    expanded.append(
                        f"{token}={self._optional_value_options[token]}"
                    )
                    continue
                expanded.append(f"{token}={args[index]}")
                index += 1
                continue

            expanded.append(token)
            index += 1
        return super().parse_args(ctx, expanded)


@click.command(
    cls=ArgparseCompatCommand,
    variadic_options=("--inference", "--well", "--image"),
    optional_value_options={"--track": TRACK_DEFAULT_MODEL},
    context_settings={"help_option_names": ["-h", "--help"]},
)
@click.version_option(package_name="omero-screen", prog_name="omero-screen")
@click.argument("ids", metavar="ID...", nargs=-1, required=True, type=int)
@click.option(
    "--profile",
    default=None,
    help=(
        "Profile (OMERO server) from your config to use instead of the "
        "default; see `omero-screen profiles`."
    ),
)
@click.option(
    "--env",
    default=None,
    help="Environment name (requires configuration file .env.{name}).",
)
@click.option(
    "--config",
    type=click.Path(exists=True, dir_okay=False),
    default=None,
    metavar="PATH",
    help=(
        "Path to an OMERO_SCREEN_CONFIG JSON (MODEL_DICT / FEATURELIST / "
        "CHANNEL_SEG_PROFILES). Overrides the OMERO_SCREEN_CONFIG env var. "
        "Errors if the path does not exist (no silent fallback to defaults)."
    ),
)
@click.option(
    "--inference",
    multiple=True,
    metavar="MODEL",
    help="Inference model filename(s). Accepts one or more values.",
)
@click.option(
    "--well",
    "wells",
    multiple=True,
    metavar="WELL",
    help=(
        "Run only these wells of the plate (e.g. --well A1 B12). Uses the "
        "plate's existing metadata and writes none, so the plate must have "
        "been annotated by an earlier run and have no Excel file attached. "
        "The wells' rows replace their old rows in the plate's results; "
        "inference galleries go on the wells. Takes exactly one plate ID."
    ),
)
@click.option(
    "--screen",
    "id_type",
    flag_value="screen",
    help=(
        "ID... are Screen IDs: run every plate of each screen, each as its "
        "own run. Plates without metadata (no Excel file, no channel "
        "annotation) are skipped with a warning."
    ),
)
@click.option(
    "--dataset",
    "id_type",
    flag_value="dataset",
    help=(
        "ID... are Dataset IDs: each image is a unit with its own "
        "conditions (Excel Sheet2 keyed by Image_ID, or a single row for all "
        "images); channels and results go on the dataset. --track tracks "
        "each image (no --stitch needed); --stitch is not available."
    ),
)
@click.option(
    "--project",
    "id_type",
    flag_value="project",
    help=(
        "ID... are Project IDs: run every dataset of each project, each as "
        "its own run. Datasets without metadata are skipped with a warning."
    ),
)
@click.option(
    "--image",
    "images",
    multiple=True,
    metavar="IMAGE_ID",
    help=(
        "Run only these images of the dataset (e.g. --dataset 5 --image 101 "
        "102): the --well of a dataset. Uses the dataset's existing metadata "
        "and writes none; the images' rows replace their old rows in the "
        "dataset's results. Takes --dataset and exactly one dataset ID."
    ),
)
@click.option(
    "--gallery",
    type=int,
    default=10,
    show_default=True,
    help="Width N for the inference NxN example gallery.",
)
@click.option(
    "--batch",
    type=int,
    default=16,
    show_default=True,
    help="Classification batch size.",
)
@click.option(
    "--segmentation/--no-segmentation",
    default=False,
    show_default=True,
    help="Only perform image segmentation.",
)
@click.option(
    "--delete",
    is_flag=True,
    default=False,
    help=(
        "Delete the plate's existing segmentation masks and segment from "
        "scratch. Without this, a re-run reuses the stored masks (both "
        "stitched and per-field) and only recomputes the measurements. "
        "Use it after changing segmentation settings, or to repair a "
        "plate whose stored masks are wrong or empty."
    ),
)
@click.option(
    "--cp4",
    is_flag=True,
    default=False,
    help=(
        "Use Cellpose 4 (cpsam) for segmentation instead of the default "
        "Cellpose 3 models."
    ),
)
@click.option(
    "--model",
    default=None,
    metavar="MODEL",
    help=(
        "Override all segmentation models with a single model name "
        "(e.g. 'cp4:cpsam', 'cp3:cyto3'). Overrides --cp4."
    ),
)
@click.option(
    "--benchmark/--no-benchmark",
    default=False,
    show_default=True,
    help="Record per-image timing data and write a JSON benchmark report.",
)
@click.option(
    "--stitch/--no-stitch",
    default=False,
    show_default=True,
    help=(
        "Run stitched-well segmentation: assemble all fields per well into "
        "one canvas, segment that canvas, and exclude border objects only at "
        "the outer edge."
    ),
)
@click.option(
    "--stream-stitch/--no-stream-stitch",
    default=None,
    help=(
        "Stitch one timepoint at a time to bound host RAM on long "
        "multi-channel timelapses (peak ~= canvas + one frame, not all "
        "fields + canvas; costs n_fields x T OMERO reads). Default: "
        "auto-enable when the estimated peak exceeds the host-RAM budget. "
        "Use --stream-stitch / --no-stream-stitch to force. Requires --stitch."
    ),
)
@click.option(
    "--stitch-config",
    type=click.Path(exists=True, dir_okay=False),
    default=None,
    metavar="PATH",
    help=(
        "Path to an OMERO_SCREEN_STITCH_CONFIG JSON configuration. "
        "Overrides the OMERO_SCREEN_STITCH_CONFIG env var. "
        "Errors if the path does not exist (no silent fallback to defaults)."
    ),
)
@click.option(
    "--track",
    is_flag=False,
    flag_value=TRACK_DEFAULT_MODEL,
    default=None,
    metavar="MODEL",
    help=(
        "Track nuclei across time with Trackastra. Optional MODEL is a "
        f"pretrained name or checkpoint path (default when flag given: "
        f"{TRACK_DEFAULT_MODEL}). Requires --stitch and a timelapse (T>1); "
        "a no-op on single-timepoint plates."
    ),
)
@click.option(
    "--track-mode",
    type=click.Choice(["greedy", "greedy_nodiv", "ilp"]),
    default="greedy",
    show_default=True,
    help="Trackastra linking mode.",
)
@click.option(
    "--track-batch-size",
    type=int,
    default=4,
    show_default=True,
    help=(
        "Attention windows Trackastra scores per forward pass. Caps GPU "
        "memory during tracking; lower this if tracking hits CUDA OOM, raise "
        "it for faster scoring when VRAM allows (Trackastra's own GPU "
        "default is 16)."
    ),
)
@click.option(
    "--track-device",
    type=click.Choice(["cpu", "cuda"]),
    default=None,
    help=(
        "Force the tracking device (default: auto-detect). Use 'cpu' when a "
        "dense well exceeds GPU VRAM — runs the identical computation in host "
        "RAM (slower, but no 44 GiB ceiling and no loss of accuracy)."
    ),
)
@click.option(
    "--track-window",
    type=int,
    default=None,
    help=(
        "Override Trackastra's temporal window (frames per attention "
        "window). Smaller cuts GPU memory ~quadratically at the cost of "
        "temporal context; default keeps the model's trained window."
    ),
)
@click.option(
    "--track-correct",
    is_flag=True,
    default=False,
    help=(
        "Correct the first tracking pass before measuring: merge the pieces "
        "of a split nucleus, hide debris and, on PIP-FUCCI plates, keep only "
        "geminin-confirmed divisions; then track the corrected nuclei again. "
        "The first-pass masks are uploaded unchanged, with the correction "
        "table attached to each well. Requires --track."
    ),
)
@click.option(
    "--log-level",
    default=None,
    help=(
        "Log level (DEBUG/INFO/WARNING/ERROR). Overrides "
        "$OMERO_SCREEN_LOG_LEVEL; default INFO."
    ),
)
@click.option(
    "--log-file",
    default=None,
    help=(
        "Log file path, or 'none' to disable file logging. Overrides "
        "$OMERO_SCREEN_LOG_FILE; default logs/app.log."
    ),
)
@click.option(
    "-v",
    "--verbose",
    is_flag=True,
    default=False,
    help=(
        "Verbose debugging: DEBUG level, console logging on, and rich "
        "tracebacks. Console is off by default so logs don't clutter the "
        "progress display."
    ),
)
def cli(
    ids: tuple[int, ...],
    profile: str | None,
    env: str | None,
    config: str | None,
    inference: tuple[str, ...],
    wells: tuple[str, ...],
    id_type: str | None,
    images: tuple[str, ...],
    gallery: int,
    batch: int,
    segmentation: bool,
    delete: bool,
    cp4: bool,
    model: str | None,
    benchmark: bool,
    stitch: bool,
    stream_stitch: bool | None,
    stitch_config: str | None,
    track: str | None,
    track_mode: str,
    track_batch_size: int,
    track_device: str | None,
    track_window: int | None,
    track_correct: bool,
    log_level: str | None,
    log_file: str | None,
    verbose: bool,
) -> None:
    """Run the OMERO-Screen analysis pipeline on one or more plates.

    ID... are OMERO plate IDs; with --screen, --dataset or --project they are
    Screen, Dataset or Project IDs. Each plate (or dataset) is segmented,
    measured and, where an EdU channel is present, assigned cell-cycle
    phases; results are attached back to the plate (dataset) in OMERO.

    \b
    Setting up and checking an install:
      omero-screen setup           configure the server, user and password
      omero-screen doctor          check the installation
      omero-screen config show     show the settings in effect
      omero-screen profiles / use NAME   list / switch OMERO servers
      omero-screen server start    run a local OMERO server in Docker
      omero-screen models pull SET / models publish MODEL.pt
      omero-screen self update     install the latest release
      omero-screen self uninstall  remove omero-screen
    """  # noqa: D301 - \b is Click's no-rewrap marker
    if track_correct and not track:
        raise click.UsageError("--track-correct requires --track.")
    id_type = id_type or "plate"
    _check_id_type(id_type, ids, wells, images, stitch, track)
    _apply_environment(
        profile=profile,
        env=env,
        config=config,
        stitch_config=stitch_config,
        inference=inference,
        gallery=gallery,
        batch=batch,
        track=track,
        track_mode=track_mode,
        track_batch_size=track_batch_size,
        track_device=track_device,
        track_window=track_window,
        track_correct=track_correct,
        stream_stitch=stream_stitch,
        verbose=verbose,
        log_level=log_level,
        log_file=log_file,
    )

    if model or cp4:
        from omero_screen import default_config

        default_config.MODEL_OVERRIDE = model if model else "cp4:cpsam"

    _run(
        ids=list(ids),
        segmentation=segmentation,
        stitch=stitch,
        delete=delete,
        benchmark=benchmark,
        wells=list(wells) or None,
        id_type=id_type,
        images=list(images) or None,
    )


def _check_id_type(
    id_type: str,
    ids: Sequence[int],
    wells: Sequence[str],
    images: Sequence[str],
    stitch: bool,
    track: str | None,
) -> None:
    """Reject option combinations that do not fit the kind of IDs given.

    Raises:
        click.UsageError: For ``--well`` without exactly one plate,
            ``--image`` without exactly one dataset, or ``--stitch`` on
            datasets.
    """
    if wells and (id_type != "plate" or len(ids) != 1):
        raise click.UsageError("--well takes exactly one plate ID.")
    if images and (id_type != "dataset" or len(ids) != 1):
        raise click.UsageError(
            "--image takes --dataset and exactly one dataset ID."
        )
    if id_type in ("dataset", "project") and stitch:
        raise click.UsageError(
            f"--{id_type} cannot be combined with --stitch: stitching needs "
            "the wells of a plate. --track works without it on datasets."
        )


def _apply_environment(
    *,
    profile: str | None,
    env: str | None,
    config: str | None,
    stitch_config: str | None,
    inference: tuple[str, ...],
    gallery: int,
    batch: int,
    track: str | None,
    track_mode: str,
    track_batch_size: int,
    track_device: str | None,
    track_window: int | None,
    track_correct: bool,
    stream_stitch: bool | None,
    verbose: bool,
    log_level: str | None,
    log_file: str | None,
) -> None:
    """Translate the parsed options into environment variables.

    Order matters. The config paths must be set before anything imports
    ``omero_screen``, whose package ``__init__`` reads OMERO_SCREEN_CONFIG at
    import time, and logging must be configured before the pipeline runs.
    """
    if env:
        os.environ["ENV"] = env
    if profile:
        # The default profile is applied when omero_screen is first imported
        # (main() already did); swap it for the requested one.
        from omero_screen.config import switch_profile
        from omero_screen.settings import ConfigError

        try:
            switch_profile(profile)
        except ConfigError as err:
            raise click.ClickException(str(err)) from err

    # An explicit flag fails loudly on a bad path rather than silently
    # falling back to the built-in defaults; Click's exists=True does the
    # check during parsing, before any import.
    if config:
        os.environ["OMERO_SCREEN_CONFIG"] = config
    if stitch_config:
        os.environ["OMERO_SCREEN_STITCH_CONFIG"] = stitch_config

    # Importing config triggers set_env_vars() (loads .env.{ENV}) so an
    # OMERO_SCREEN_LOG_* override placed there is honoured; an explicit flag
    # still wins over the env var.
    from omero_screen.config import configure_logging

    configure_logging(
        level="DEBUG" if verbose else log_level,
        console=verbose,
        diagnose=verbose,
        log_file=log_file,
    )
    _announce_server()

    if inference:
        os.environ["OMERO_SCREEN_INFERENCE_MODEL"] = ":".join(inference)
    if gallery:
        os.environ["OMERO_SCREEN_INFERENCE_GALLERY_WIDTH"] = str(gallery)
    if batch:
        os.environ["OMERO_SCREEN_INFERENCE_BATCH_SIZE"] = str(batch)
    if track:
        os.environ["OMERO_SCREEN_TRACKING_MODEL"] = track
        os.environ["OMERO_SCREEN_TRACKING_MODE"] = track_mode
        os.environ["OMERO_SCREEN_TRACKING_BATCH_SIZE"] = str(track_batch_size)
        if track_device:
            os.environ["OMERO_SCREEN_TRACKING_DEVICE"] = track_device
        if track_window:
            os.environ["OMERO_SCREEN_TRACKING_WINDOW"] = str(track_window)
        if track_correct:
            os.environ["OMERO_SCREEN_TRACK_CORRECTION"] = "1"
    if stream_stitch is not None:
        os.environ["OMERO_SCREEN_STITCH_STREAMING"] = (
            "1" if stream_stitch else "0"
        )


def _announce_server() -> None:
    """Say which OMERO server and profile this run uses, before it starts.

    With several profiles, running against the wrong server is the easy
    mistake; this line makes it visible.

    Raises:
        click.ClickException: If the chosen profile does not exist.
    """
    from loguru import logger

    from omero_screen import settings

    try:
        cfg = settings.load()
    except settings.ConfigError as err:
        raise click.ClickException(str(err)) from err
    host = os.environ.get("HOST", "?")
    port = os.environ.get("OMERO_PORT", "4064")
    where = f"OMERO server {host}:{port}"
    if cfg.profile:
        where += f" (profile {cfg.profile})"
    logger.info(where)
    click.echo(where, err=True)


def _run(
    *,
    ids: list[int],
    segmentation: bool,
    stitch: bool,
    delete: bool,
    benchmark: bool,
    wells: list[str] | None = None,
    id_type: str = "plate",
    images: list[str] | None = None,
) -> None:
    """Connect to OMERO and run the pipeline over every requested run.

    Plates and datasets are runs themselves; screens and projects expand to
    their plates and datasets (see :func:`omero_screen.loops.expand_runs`).
    """
    from omero.gateway import BlitzGateway
    from omero_utils.omero_connect import omero_connect

    from omero_screen.benchmarking import get_benchmark, init_benchmark
    from omero_screen.loops import dataset_loop, expand_runs, plate_loop

    @omero_connect
    def run_plate_loop(
        plate_ids: list[int], conn: BlitzGateway | None = None
    ) -> None:
        assert conn is not None
        for run_type, run_id in expand_runs(conn, id_type, plate_ids):
            init_benchmark(enabled=benchmark, plate_id=run_id)
            timer = get_benchmark()
            if run_type == "Dataset":
                dataset_loop(
                    conn,
                    run_id,
                    segmentation_mode=segmentation,
                    delete_existing=delete,
                    images=images,
                )
            else:
                plate_loop(
                    conn,
                    run_id,
                    segmentation_mode=segmentation,
                    stitch_mode=stitch,
                    delete_existing=delete,
                    wells=wells,
                )
            report_path = timer.save_report()
            if benchmark:
                click.echo(f"Benchmark report saved to {report_path}")

    run_plate_loop(ids)


#: Subcommands of ``omero-screen`` that are not a pipeline run.
SETUP_COMMANDS = (
    "setup",
    "doctor",
    "config",
    "models",
    "profiles",
    "use",
    "server",
    "test-data",
    "self",
)


def main() -> None:
    """Entry point for the ``omero-screen`` console script.

    ``omero-screen setup | doctor | config | models | profiles | use | server |
    self`` configure, check, update and uninstall the install, manage models,
    profiles and the local server;
    anything else is a pipeline run on plate or screen ids.
    """
    if len(sys.argv) > 1 and sys.argv[1] in SETUP_COMMANDS:
        from omero_screen.setup_cli import run

        run(sys.argv[1:])
        return
    from omero_utils.message import OmeroError

    from omero_screen.stock_models import ModelDownloadError

    try:
        cli.main(standalone_mode=False)
    except click.exceptions.Abort:
        sys.exit(130)
    except click.ClickException as e:
        e.show()
        sys.exit(e.exit_code)
    except click.exceptions.Exit as e:
        sys.exit(e.exit_code)
    except ModelDownloadError as e:
        click.echo(f"Error: {e}", err=True)
        sys.exit(1)
    except OmeroError:
        # Already logged and shown as an error panel (with its location) when
        # it was raised; a second, raw traceback would only bury it.
        sys.exit(1)


if __name__ == "__main__":
    main()
