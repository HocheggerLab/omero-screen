"""Process a run (a plate): metadata, flatfield, wells, results.

The pipeline reads and writes only through a
:class:`~omero_screen.backends.base.Backend` (images, metadata, masks,
tables, figures, provenance), so it does not know where the data lives:

- Metadata parsing and validation for the run and its wells.
- Flatfield correction mask generation and application.
- Processing of every well: segmentation (Cellpose), feature extraction,
  quality control; stitched wells and tracking with ``--stitch``.
- Cell-cycle analysis if the channels allow it.
- Result tables and figures saved back to the backend.

Entry points:
    run_loop(backend, ...): The pipeline on any backend.
    plate_loop(conn, plate_id, ...): ``run_loop`` on an OMERO plate, with
        inference models from the same server.
"""

import os

from skimage.morphology import erosion

os.environ.setdefault(
    "TQDM_DISABLE", "1"
)  # suppress Cellpose tile-level progress bars

from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
from loguru import logger
from matplotlib.figure import Figure
from omero.gateway import BlitzGateway
from omero_utils.message import (
    PlateDataError,
    PlateNotFoundError,
    WellAnnotationError,
)
from omero_utils.stitching import (
    get_overlap,
    positions_to_offsets,
    recompose_tiles,
    resolve_stitch_params,
    split_stitched_from_offsets,
    stitch_from_offsets,
)

from omero_screen.backends.base import (
    PLATE,
    Backend,
    MetadataStore,
    RunInfo,
    RunKind,
    Source,
    Store,
    UnitInfo,
)
from omero_screen.backends.omero import OmeroBackend, OmeroDatasetBackend
from omero_screen.gallery_figure import create_gallery
from omero_screen.general_functions import filter_segmentation, scale_img
from omero_screen.image_analysis import (
    Image,
    ImageProperties,
    StitchedWellImage,
    get_cell_model,
    get_nucleus_model,
)
from omero_screen.image_classifier import ImageClassifier
from omero_screen.quality_control import quality_control_fig
from omero_screen.results import build_result_tables
from omero_screen.segmentation import (
    SegmentationModel,
    apply_gamma,
    apply_seg_profile,
)

from .benchmarking import get_benchmark
from .flatfield_corr import flatfieldcorr
from .metadata_parser import MetadataParser
from .progress import ScreenProgress


@contextmanager
def _nullctx() -> Generator[None, None, None]:
    """No-op context manager used when no ScreenProgress is available."""
    yield


def plate_loop(
    conn: BlitzGateway,
    plate_id: int,
    segmentation_mode: bool = False,
    stitch_mode: bool = False,
    delete_existing: bool = False,
    wells: Sequence[str] | None = None,
) -> tuple[
    pd.DataFrame, pd.DataFrame | None, pd.DataFrame, dict[str, Figure] | None
]:
    """Process an OMERO plate: :func:`run_loop` on an :class:`OmeroBackend`.

    Inference models (``OMERO_SCREEN_INFERENCE_MODEL``) are downloaded from
    the same OMERO server. See :func:`run_loop` for the arguments.
    """
    return run_loop(
        OmeroBackend(conn, plate_id),
        segmentation_mode=segmentation_mode,
        stitch_mode=stitch_mode,
        delete_existing=delete_existing,
        wells=wells,
        make_classifiers=lambda: _create_classifiers(conn, segmentation_mode),
    )


def dataset_loop(
    conn: BlitzGateway,
    dataset_id: int,
    segmentation_mode: bool = False,
    delete_existing: bool = False,
    images: Sequence[str] | None = None,
) -> tuple[
    pd.DataFrame, pd.DataFrame | None, pd.DataFrame, dict[str, Figure] | None
]:
    """Process an OMERO Dataset: :func:`run_loop` on an :class:`OmeroDatasetBackend`.

    Each image is a unit with its conditions on the Image; channels and
    results are on the Dataset. ``images`` (image ids) is an ``--image`` run,
    the counterpart of ``--well``. See :func:`run_loop` for the arguments.
    """
    return run_loop(
        OmeroDatasetBackend(conn, dataset_id),
        segmentation_mode=segmentation_mode,
        delete_existing=delete_existing,
        wells=images,
        make_classifiers=lambda: _create_classifiers(conn, segmentation_mode),
    )


def has_metadata(store: MetadataStore) -> bool:
    """Whether a run has metadata: an attached sheet or a stored channel map.

    A ``--screen`` / ``--project`` batch skips runs without it.
    """
    return store.load_metadata_sheet() is not None or bool(
        store.read_run_metadata()
    )


#: Batch containers: their OMERO type, their children's type, and the backend
#: that checks a child for metadata.
_BATCHES: dict[str, tuple[str, str, type[OmeroBackend]]] = {
    "screen": ("Screen", "Plate", OmeroBackend),
    "project": ("Project", "Dataset", OmeroDatasetBackend),
}


def expand_runs(
    conn: BlitzGateway, id_type: str, ids: Sequence[int]
) -> list[tuple[str, int]]:
    """The runs for the command line's IDs, as ``(OMERO type, id)``.

    Plates and datasets are runs themselves. A screen expands to its plates
    and a project to its datasets, in id order; a child without metadata (no
    Excel file and no channel annotation) is skipped with a WARNING.

    Args:
        conn: An open OMERO connection.
        id_type: ``plate``, ``dataset``, ``screen`` or ``project``.
        ids: The IDs given.

    Raises:
        PlateNotFoundError: If a screen or project does not exist.
    """
    if id_type in ("plate", "dataset"):
        return [(id_type.capitalize(), int(i)) for i in ids]
    container, child, backend_type = _BATCHES[id_type]
    runs: list[tuple[str, int]] = []
    for container_id in ids:
        obj = conn.getObject(container, container_id)
        if obj is None:
            raise PlateNotFoundError(
                f"{container} {container_id} not found", logger
            )
        children = sorted(obj.listChildren(), key=lambda c: int(c.getId()))
        if not children:
            logger.warning(
                f"{container} {container_id} has no {child.lower()}s"
            )
        selected: list[int] = []
        for c in children:
            if has_metadata(backend_type(conn, int(c.getId()))):
                selected.append(int(c.getId()))
            else:
                logger.warning(
                    f"{child} {c.getId()} ({c.getName()}) of "
                    f"{container.lower()} {container_id} has no metadata "
                    "(no Excel file, no channel annotation): skipped."
                )
        logger.info(
            f"{container} {container_id}: running {child.lower()}s "
            f"{', '.join(map(str, selected)) or 'none'}"
        )
        runs.extend((child, i) for i in selected)
    return runs


def run_loop(
    backend: Backend,
    segmentation_mode: bool = False,
    stitch_mode: bool = False,
    delete_existing: bool = False,
    wells: Sequence[str] | None = None,
    make_classifiers: Callable[
        [], list[ImageClassifier] | None
    ] = lambda: None,
) -> tuple[
    pd.DataFrame, pd.DataFrame | None, pd.DataFrame, dict[str, Figure] | None
]:
    """Process a run (a plate or a dataset): metadata, flatfield, units, results.

    Everything is read from and written to ``backend``; nothing here knows
    where the data lives.

    Args:
        backend: The run's images, metadata and results store.
        segmentation_mode: Only perform image segmentation
        stitch_mode: Run stitched-well segmentation instead of per-field
            (plates only)
        delete_existing: Delete the plate's stored segmentation masks before
            running, forcing a fresh segmentation. Without this, both the
            stitched and per-field paths reuse whatever masks are already
            in the dataset and only recompute the measurements.
        wells: Run only these wells (``--well``). The existing well
            annotations are used and no metadata is written; the wells' rows
            replace their old rows in the plate's results, and the cell-cycle
            table is recomputed from the merged table. With
            ``delete_existing`` only these wells' masks are deleted.
        make_classifiers: Builds the inference classifiers, called once the
            metadata and flatfield are ready (None: no inference).

    Returns:
        Tuple[DataFrame, DataFrame, DataFrame, Dict]: Three DataFrames containing the final data and quality control data;
        dictionary of matplotlib figures of the inference gallery keyed by class (can be None)
    """
    plate_id = backend.run_id
    bench = get_benchmark()

    with bench.stage("metadata_parsing"):
        metadata = MetadataParser(backend, plate_id)
        kind = metadata.kind
        logger.info(f"Processing {kind.run} {plate_id}")
        if stitch_mode and kind != PLATE:
            raise PlateDataError(
                f"--stitch needs a plate: stitching assembles a well's "
                f"fields from their stage positions, and a {kind.run}'s "
                f"{kind.unit}s have none.",
                logger,
            )
        metadata.manage_metadata(wells=wells)
    selected_wells = metadata.selected_wells
    logger.debug("Channel Metadata: {}", metadata.channel_data)

    # Validate cell line required for segmentation model
    for cell_line in set(metadata.well_data["cell_line"]):
        if get_cell_model(str(cell_line)) is None:
            raise WellAnnotationError(
                f"Unrecognised cell line: {cell_line}", logger
            )

    selected_units = (
        None if selected_wells is None else backend.units(selected_wells)
    )

    from omero_screen.provenance import record_provenance, run_provenance

    record_provenance(
        backend,
        run_provenance(
            metadata,
            stitch_mode=stitch_mode,
            segmentation_mode=segmentation_mode,
            delete_existing=delete_existing,
        ),
        units=selected_units,
    )

    if delete_existing:
        # Clear the slate once per plate rather than per well, so both the
        # stitched and per-field paths simply find nothing to reuse. This
        # also removes duplicate masks accumulated by older runs.
        if selected_wells is None:
            logger.info(
                f"--delete: removing existing segmentation masks for {kind.run} {plate_id}"
            )
            with bench.stage("delete_masks"):
                backend.delete_masks()
        else:
            logger.info(
                f"--delete: removing existing segmentation masks for "
                f"{kind.unit}s {', '.join(selected_wells)}"
            )
            assert selected_units is not None
            image_ids = {f.image_id for u in selected_units for f in u.fields}
            with bench.stage("delete_masks"):
                backend.delete_masks(image_ids)

    with bench.stage("flatfield_correction"):
        flatfield_dict = flatfieldcorr(backend, backend, metadata.channel_data)

    _print_device_info()

    df_final, df_quality_control, dict_gallery = process_wells(
        backend,
        backend,
        metadata,
        flatfield_dict,
        segmentation_mode,
        # Tracking runs on the canvas route. A plate's canvas is its stitched
        # well (--stitch); a Dataset image is a canvas of one field.
        stitch_mode=stitch_mode
        or (kind != PLATE and bool(os.getenv("OMERO_SCREEN_TRACKING_MODEL"))),
        wells=selected_wells,
        image_classifier=make_classifiers(),
    )
    if segmentation_mode:
        logger.info("Segmentation complete")
        # Data frames should be empty
        assert df_final.empty and df_quality_control.empty, (
            "Segmentation mode should create empty results"
        )
        return df_final, None, df_quality_control, None

    logger.opt(lazy=True).debug(
        "Final data sample: {}", lambda: df_final.head()
    )
    logger.debug("Final data columns: {}", df_final.columns)

    old_final, old_quality = (
        _download_plate_results(backend, plate_id, selected_wells, kind)
        if selected_wells is not None
        else (None, None)
    )
    with bench.stage("cell_cycle_analysis"):
        tables = build_result_tables(
            df_final,
            df_quality_control,
            metadata.channel_data,
            metadata.channel_roles,
            units=selected_wells or (),
            old_final=old_final,
            old_quality=old_quality,
            kind=kind,
        )
    df_final, df_final_cc, df_quality_control = (
        tables.final,
        tables.final_cc,
        tables.quality,
    )
    if df_final_cc is not None:
        # QC figures for the processed wells only: unlisted and Empty wells
        # have no rows, and a --well run leaves the other wells' figures.
        _add_welldata(
            backend,
            backend.units(selected_wells or metadata.well_data["Well"]),
            df_final_cc,
            kind,
        )

    with bench.stage("save_results"):
        _save_results(
            backend,
            df_final,
            df_final_cc,
            df_quality_control,
            dict_gallery,
            galleries_on_plate=selected_wells is None,
            kind=kind,
        )
    _remove_intermediate_well_results(backend, backend.units(selected_wells))
    return df_final, df_final_cc, df_quality_control, dict_gallery


def _print_device_info() -> None:
    """Print whether the code is using Cellpose with GPU or CPU.

    This function checks if a GPU is available and prints a message to the logger.
    """
    import omero_screen.torch

    logger.info(f"Using Cellpose with {str(omero_screen.torch.get_device())}")


def _download_plate_results(
    store: Store,
    plate_id: int,
    positions: Sequence[str],
    kind: RunKind = PLATE,
) -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
    """Download the run's ``final_data.csv`` and ``quality_ctr.csv``.

    Used by a ``--well`` / ``--image`` run before merging its rows in. Files
    are found by exact name. If the run has results, a WARNING is logged
    when they come from another pipeline version.

    Returns:
        The two tables; None for a table the plate does not have.
    """
    from omero_screen.provenance import warn_if_results_from_other_version

    final = store.load_table(None, "final_data.csv")
    if final is None:
        logger.info(
            f"{kind.run.capitalize()} {plate_id} has no results yet; the "
            f"results of {kind.unit}s {', '.join(positions)} become the "
            f"{kind.run}'s results."
        )
        return None, None
    warn_if_results_from_other_version(store, plate_id, kind.run)
    return final, store.load_table(None, "quality_ctr.csv")


def _create_classifiers(
    conn: BlitzGateway, segmentation_mode: bool
) -> list[ImageClassifier] | None:
    """The inference models named in ``OMERO_SCREEN_INFERENCE_MODEL``.

    Models are downloaded from OMERO (by file name), whatever the backend of
    the plate data.
    """
    inference_model_names = os.getenv("OMERO_SCREEN_INFERENCE_MODEL")
    if not inference_model_names or segmentation_mode:
        return None
    gallery_width = int(
        os.getenv("OMERO_SCREEN_INFERENCE_GALLERY_WIDTH", "10")
    )
    batch_size = int(os.getenv("OMERO_SCREEN_INFERENCE_BATCH_SIZE", "100"))
    return [
        _create_classifier(conn, x, gallery_width, batch_size)
        for x in inference_model_names.split(":")
    ]


def process_wells(
    source: Source,
    store: Store,
    metadata: MetadataParser,
    flatfield_dict: dict[str, npt.NDArray[Any]],
    segmentation_mode: bool = False,
    stitch_mode: bool = False,
    wells: Sequence[str] | None = None,
    image_classifier: list[ImageClassifier] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Figure] | None]:
    """Process the wells of the plate.

    Args:
        source: Where the images are read from
        store: Where masks and results are stored
        metadata: Metadata associated with the plate
        flatfield_dict: Dictionary containing flatfield correction data
        segmentation_mode: Only perform image segmentation
        stitch_mode: Run stitched-well segmentation instead of per-field
        wells: Process only these well positions (a ``--well`` run). Their
            inference galleries are attached to each well, not returned.
        image_classifier: Inference models, or None.

    Returns:
        Two DataFrames containing the final data and quality control data; dictionary of
        matplotlib figures of the inference gallery keyed by class (can be None)
    """
    df_final = pd.DataFrame()
    df_quality_control = pd.DataFrame()
    gallery_width = int(
        os.getenv("OMERO_SCREEN_INFERENCE_GALLERY_WIDTH", "10")
    )

    # Trackastra model is loaded once per plate and threaded into the stitched
    # well loop. Tracking is opt-in via OMERO_SCREEN_TRACKING_MODEL and only
    # supported on the stitched route (track ids stay coherent across FOVs).
    tracking_model = None
    tracking_model_name = os.getenv("OMERO_SCREEN_TRACKING_MODEL")
    tracking_mode = os.getenv("OMERO_SCREEN_TRACKING_MODE", "greedy")
    # Attention windows scored per forward pass — caps GPU activation memory.
    # Default 4 (Trackastra's GPU default of 16 OOMs dense stitched wells).
    tracking_batch_size = int(
        os.getenv("OMERO_SCREEN_TRACKING_BATCH_SIZE", "4")
    )
    # cpu/cuda override: dense wells exceed GPU VRAM regardless of batch size
    # (the spatial-bias matrix is O(detections_per_window²)); "cpu" runs the
    # identical computation in host RAM. None → auto-detect.
    tracking_device = os.getenv("OMERO_SCREEN_TRACKING_DEVICE") or None
    # Temporal window override (frames per attention window). Smaller → less
    # GPU memory (~quadratic) at the cost of temporal context. Empty → keep the
    # model's trained window.
    _window_env = os.getenv("OMERO_SCREEN_TRACKING_WINDOW")
    tracking_window = int(_window_env) if _window_env else None
    # Correct the first pass (merge fragments, hide debris, geminin-gated
    # divisions) and track again before measuring; see track_correction.
    track_correction = os.getenv("OMERO_SCREEN_TRACK_CORRECTION", "0") == "1"
    if tracking_model_name:
        if not stitch_mode:
            logger.warning(
                "OMERO_SCREEN_TRACKING_MODEL is set but stitched mode is off; "
                "tracking is only supported on the stitched route — skipping. "
                "Re-run with --stitch to enable tracking."
            )
        else:
            from omero_screen.tracking import load_tracking_model

            tracking_model = load_tracking_model(
                tracking_model_name, device=tracking_device
            )

    border = int(os.getenv("OMERO_SCREEN_CLEAR_BORDER", "5"))
    units = source.units(wells)
    run = source.run_info()
    get_benchmark().set_well_count(len(units))

    # Pre-filter to wells with metadata so the progress bar total is
    # accurate. Unlisted, unannotated and Empty wells are not in well_data.
    annotated = set(metadata.well_data["Well"])
    non_empty_wells = [u for u in units if u.key in annotated]

    with ScreenProgress(
        metadata.plate_id,
        len(non_empty_wells),
        run=run.kind.run,
        unit=run.kind.unit,
    ) as prog:
        for count, unit in enumerate(non_empty_wells):
            n_images = len(unit.fields)
            well_pos = unit.key
            well_data, well_quality = (
                [None, None]
                if segmentation_mode
                else _download_well_results(store, unit)
            )
            if well_data is not None:
                logger.info(
                    f"Loaded well results {well_pos} ({count + 1:d}/{len(non_empty_wells):d})."
                )
                # Still tick through the well context so the bar advances
                with prog.well(well_pos, n_images):
                    prog.set_stage("loaded from cache")
                    for _ in range(n_images):
                        prog.image_done()
            else:
                logger.info(
                    f"Analysing well {well_pos} ({count + 1:d}/{len(non_empty_wells):d})."
                )
                well_data, well_quality = _well_loop(
                    source,
                    store,
                    unit,
                    run,
                    metadata,
                    flatfield_dict,
                    image_classifier=image_classifier,
                    segmentation_mode=segmentation_mode,
                    border=border,
                    prog=prog,
                    stitch_mode=stitch_mode,
                    tracking_model=tracking_model,
                    tracking_mode=tracking_mode,
                    tracking_batch_size=tracking_batch_size,
                    tracking_window=tracking_window,
                    track_correction=track_correction,
                )
                if not segmentation_mode:
                    _save_well_results(store, unit, well_data, well_quality)
                if wells is not None and not segmentation_mode:
                    # A --well run keeps each well's galleries on the well,
                    # replacing the old ones (removed also without inference,
                    # as a full run does on the plate: the class column they
                    # illustrate is gone).
                    _attach_well_galleries(
                        store,
                        unit,
                        _build_galleries(image_classifier, gallery_width)
                        if image_classifier is not None
                        else None,
                    )
                    if image_classifier is not None:
                        _reset_galleries(image_classifier)
            df_final = pd.concat([df_final, well_data])
            df_quality_control = pd.concat([df_quality_control, well_quality])

    # Create and save galleries after the loop
    dict_gallery = None
    if wells is None and image_classifier is not None:
        dict_gallery = _build_galleries(image_classifier, gallery_width)

    return df_final, df_quality_control, dict_gallery


def _build_galleries(
    image_classifier: list[ImageClassifier], gallery_width: int
) -> dict[str, Figure] | None:
    """Build the inference galleries, keyed ``<model>_<class>``.

    Returns None when galleries are switched off (``gallery_width`` 0).
    """
    if not gallery_width:
        return None
    logger.info("Generating gallery images")
    dict_gallery: dict[str, Figure] = {}
    for cls in image_classifier:
        prefix = cls.class_name + "_"
        for predicted_class, data in cls.gallery_dict.items():
            selected_images, total = data
            if selected_images:
                dict_gallery[prefix + predicted_class] = create_gallery(
                    selected_images, gallery_width
                )
                logger.info(
                    f"Gallery created for '{cls.class_name}/{predicted_class}': {len(selected_images):d}/{total:d}"
                )
    return dict_gallery


def _reset_galleries(image_classifier: list[ImageClassifier]) -> None:
    """Empty the classifiers' gallery samples, so the next well starts afresh."""
    for cls in image_classifier:
        cls.gallery_dict = {key: [[], 0] for key in cls.gallery_dict}


def _attach_well_galleries(
    store: Store,
    unit: UnitInfo,
    dict_gallery: dict[str, Figure] | None,
) -> None:
    """Replace a well's inference galleries (``inference_<class>.png``).

    The old galleries are always removed; ``dict_gallery`` None (no
    inference, or galleries switched off) attaches none.
    """
    store.delete_files(
        unit, starts_with=INFERENCE_GALLERY_PREFIX, ends_with=".png"
    )
    for cat, fig in (dict_gallery or {}).items():
        store.save_figure(unit, f"{INFERENCE_GALLERY_PREFIX}{cat}", fig)


def _create_classifier(
    conn: BlitzGateway, model_name: str, gallery_width: int, batch_size: int
) -> ImageClassifier:
    image_classifier = ImageClassifier(
        conn, model_name, class_name=f"classifier_{model_name}"
    )
    image_classifier.gallery_size = gallery_width**2
    image_classifier.batch_size = batch_size
    return image_classifier


def _download_well_results(
    store: Store,
    unit: UnitInfo,
) -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
    """The well's results from an interrupted earlier run, if both exist.

    Args:
        store: Where the run's results are stored.
        unit: The well.

    Returns:
        Tuple[pd.DataFrame, pd.DataFrame]: DataFrames containing the final data and quality control data
    """
    df = store.load_table(unit, "data.csv")
    df_quality = store.load_table(unit, "quality.csv")
    if df is not None and df_quality is not None:
        return df, df_quality
    return None, None


def _save_well_results(
    store: Store,
    unit: UnitInfo,
    df: pd.DataFrame,
    df_quality: pd.DataFrame,
) -> None:
    """Store a well's results, so an interrupted run can resume after it.

    Args:
        store: Where the run's results are stored.
        unit: The well.
        df: Analysis results
        df_quality: Quality control results
    """
    store.save_table(unit, "data", df, cols=_columns(df))
    store.save_table(unit, "quality", df_quality, cols=_columns(df_quality))


def _remove_intermediate_well_results(
    store: Store, units: list[UnitInfo]
) -> None:
    for unit in units:
        store.delete_files(unit, ends_with="data.csv")
        store.delete_files(unit, ends_with="quality.csv")


def _field_offsets(
    unit: UnitInfo, metadata: MetadataParser
) -> npt.NDArray[np.int_]:
    """Canvas offsets ``(N, (ox, oy))`` of a unit's fields; ``-1`` if missing.

    Several fields are placed from their stage positions with the objective's
    stitch calibration. A single field is its own canvas at ``(0, 0)``: it
    needs neither a stage position nor a calibration, which is how a Dataset
    image goes through the canvas route (tracking) unstitched.
    """
    if len(unit.fields) == 1:
        return np.zeros((1, 2), dtype=np.int_)
    first = unit.fields[0]
    return positions_to_offsets(
        # Stage positions (microscope reference frame); None where missing.
        [f.position for f in unit.fields],
        first.size_x,
        first.size_y,
        **resolve_stitch_params(metadata.pixel_size),
    )


def _load_well_fields(
    source: Source,
    unit: UnitInfo,
    metadata: MetadataParser,
    flatfield_dict: dict[str, npt.NDArray[Any]],
) -> tuple[
    dict[str, npt.NDArray[Any]],
    npt.NDArray[np.int_],
    list[int],
]:
    """Fetch all fields of a well, flatfield-correct, and return per-channel stacks.

    This will ignore downloading images that do not have a canvas offset.

    Returns:
        per_channel: dict mapping channel name to an array of shape (M, T, Y, X)
            where M is the number of fields with valid offsets in the well.
        offsets: array of (N, (offset_x, offset_y)),
            where N is the number of fields in the well.
        image_ids: Image IDs per field, in the same order as N.
    """
    channels = metadata.channel_data
    offsets = _field_offsets(unit, metadata)

    # Position validation result is logged in positions_to_offsets.
    # Validate stitching is possible.
    valid = offsets[:, 0] >= 0
    if not np.any(valid):
        raise PlateDataError(
            f"Unable to stitch well {unit.key} from stage positions",
            logger,
        )

    # Collect raw per-field arrays per channel and image ids
    per_channel: dict[str, list[npt.NDArray[Any]]] = {
        ch: [] for ch in channels
    }
    image_ids: list[int] = []

    for i, field in enumerate(unit.fields):
        image_ids.append(field.image_id)

        # Ignore missing images
        if not valid[i]:
            continue

        array = source.read_field(field)
        for ch, idx in channels.items():
            ch_idx = int(idx)
            if ch not in flatfield_dict:
                raise KeyError(
                    f"Channel '{ch}' not found in flatfield correction masks. "
                    f"Available channels: {list(flatfield_dict.keys())}."
                )
            # Flatfield division promotes uint16 → float64. Cast straight to
            # float32: a 24-bit mantissa is far more precision than 16-bit
            # camera data carries, and it halves the resident size of the
            # stitched canvas and every array derived from it — the dominant
            # host-RAM cost on long multi-channel timelapses.
            img = (array[..., ch_idx] / flatfield_dict[ch]).astype(
                np.float32, copy=False
            )
            # Reduce (tzyx) → (tyx)
            img = np.squeeze(img, axis=1)
            per_channel[ch].append(img)

    # Stack each channel's fields → (N, T, Y, X)
    stacked: dict[str, npt.NDArray[Any]] = {
        ch: np.stack(arrs) for ch, arrs in per_channel.items()
    }

    return stacked, offsets, image_ids


def _nuc_diameter_for_cell_line(cell_line: str) -> int:
    """Match the diameter heuristic used by Image._n_segmentation."""
    if "40X" in cell_line.upper():
        return 100
    if "20X" in cell_line.upper():
        return 25
    return 10


def _segment_stitched_nuclei(
    stitched_img: npt.NDArray[Any],
    nucleus_channel_index: int,
    cell_line: str,
    foreground: npt.NDArray[np.bool_] | None,
    channel_name: str = "",
) -> npt.NDArray[Any]:
    """Segment the nucleus channel of a stitched (T, Y, X, C) canvas.

    Cellpose's internal tiling handles the large canvas. ``border``
    applies only at the *outer* edge of the canvas; internal field
    seams have been stitched away and no longer exist as boundary
    pixels, so no objects are excluded at seams. This is the bias fix.

    Args:
        stitched_img: Stitched canvas of shape (T, Y, X, C).
        nucleus_channel_index: Channel-axis index of the nucleus channel.
        cell_line: Cell line name (used for diameter heuristic).
        foreground: Foregound pixels for object filtering.
        channel_name: Nucleus channel name; used to look up a
            ``CHANNEL_SEG_PROFILES`` entry (gamma / cellprob_threshold /
            flow_threshold). Empty string disables the lookup.

    Returns:
        Mask array of shape (T, Y, X) with uint16 labels (max 65535 cells/well —
        well above realistic crowding for a 1080×1080 × N grid).
    """
    model_name = get_nucleus_model()
    segmentation_model = SegmentationModel(model_name)

    if segmentation_model.get_type() == "cellpose3":
        diameter: int | None = _nuc_diameter_for_cell_line(cell_line)
        logger.info(f"Segmenting stitched nuclei with diameter {diameter}")
    else:
        diameter = None  # cellpose 4 is scale-independent

    profile = apply_seg_profile(channel_name)
    gamma = profile.get("gamma")
    eval_kwargs: dict[str, Any] = {
        k: v
        for k, v in profile.items()
        if k in ("cellprob_threshold", "flow_threshold")
    }
    if profile:
        logger.info(
            f"Channel '{channel_name}' segmentation profile: gamma={gamma}, eval kwargs={eval_kwargs}"
        )

    n_t = stitched_img.shape[0]
    masks = np.zeros(stitched_img.shape[:3], dtype=np.uint16)
    for t in range(n_t):
        # Per-timepoint progress: stitched Cellpose eval is silent and slow on
        # long timelapses (tens of seconds per frame), so without this the log
        # goes quiet for many minutes. Only emit for multi-frame canvases.
        if n_t > 1:
            logger.info(
                f"Stitched nucleus segmentation: timepoint {t + 1:d}/{n_t:d}"
            )
        # (Y, X) → cellpose-ready (1, Y, X) single-channel stack
        img_t = stitched_img[t, ..., nucleus_channel_index]
        scaled_t = scale_img(img_t)
        if gamma is not None:
            scaled_t = apply_gamma(scaled_t, gamma)
        scaled = np.stack([scaled_t])
        try:
            mask = segmentation_model.eval(
                scaled,
                diameter=diameter,
                normalize=False,
                **eval_kwargs,
            )
            masks[t] = filter_segmentation(
                mask, border=-1, foreground=foreground
            )
        except IndexError:
            logger.warning(
                f"Stitched nucleus segmentation failed (t={t:d}) — returning empty mask."
            )
            # Do nothing as masks[t] is already zero

    return masks


def _segment_stitched_cells(
    stitched_img: npt.NDArray[Any],
    cell_channel_index: int,
    nucleus_channel_index: int,
    cell_line: str,
    foreground: npt.NDArray[np.bool_] | None,
    channel_name: str = "",
) -> npt.NDArray[Any]:
    """Segment cells on the stitched canvas using the cell-line cellpose model.

    Mirrors ``Image._c_segmentation``: the cell channel and nucleus channel
    are scaled and stacked as a 2-channel cellpose input. Outer-border
    objects are removed; internal seams have been stitched away.

    Args:
        stitched_img: Stitched canvas of shape (T, Y, X, C).
        cell_channel_index: Channel-axis index of the cell channel.
        nucleus_channel_index: Channel-axis index of the nucleus channel.
        cell_line: Cell line name (used to select the cellpose model).
        foreground: Foregound pixels for object filtering.
        channel_name: Cell channel name; used to look up a
            ``CHANNEL_SEG_PROFILES`` entry (gamma / cellprob_threshold /
            flow_threshold). Empty string disables the lookup.

    Returns:
        Cell mask array of shape (T, Y, X) with uint16 labels.
    """
    model_name = get_cell_model(cell_line)
    if model_name is None:
        raise RuntimeError(
            f"Unknown cell-segmentation model for cell line: {cell_line}"
        )
    segmentation_model = SegmentationModel(model_name)
    logger.info(f"Segmenting stitched cells with model {model_name}")

    profile = apply_seg_profile(channel_name)
    gamma = profile.get("gamma")
    eval_kwargs: dict[str, Any] = {
        k: v
        for k, v in profile.items()
        if k in ("cellprob_threshold", "flow_threshold")
    }
    if profile:
        logger.info(
            f"Channel '{channel_name}' segmentation profile: gamma={gamma}, eval kwargs={eval_kwargs}"
        )

    n_t = stitched_img.shape[0]
    masks = np.zeros(stitched_img.shape[:3], dtype=np.uint16)
    for t in range(n_t):
        # Per-timepoint progress (see _segment_stitched_nuclei): cell eval is
        # the slowest silent stage — surface it so long runs aren't opaque.
        if n_t > 1:
            logger.info(
                f"Stitched cell segmentation: timepoint {t + 1:d}/{n_t:d}"
            )
        cell_t = stitched_img[t, ..., cell_channel_index]
        nuc_t = stitched_img[t, ..., nucleus_channel_index]
        cell_scaled = scale_img(cell_t)
        if gamma is not None:
            cell_scaled = apply_gamma(cell_scaled, gamma)
        comb = np.stack([cell_scaled, scale_img(nuc_t)])
        try:
            mask = segmentation_model.eval(
                comb,
                normalize=False,
                **eval_kwargs,
            )
            masks[t] = filter_segmentation(
                mask, border=-1, foreground=foreground
            )
        except IndexError:
            logger.warning(
                f"Stitched cell segmentation failed (t={t:d}) — returning empty mask."
            )
            # Do nothing as masks[t] is already zero
    return masks


def _create_foreground(
    offsets: npt.NDArray[np.int_], tile_h: int, tile_w: int, border: int
) -> npt.NDArray[np.bool_] | None:
    """Create a foreground mask to filter objects touching the edge of stitched tiles."""
    if border >= 0:
        max_pos = offsets.max(axis=0)
        foreground = np.zeros(
            (
                # Note: Offset max is (x, y) not (y, x)
                max_pos[1] + tile_h,
                max_pos[0] + tile_w,
            ),
            dtype=np.bool_,
        )
        for xp, yp in offsets:
            foreground[yp : yp + tile_h, xp : xp + tile_w] = True
        # to filter objects that touch the edge we
        # must erode the foreground by at least 1 pixel.
        # if border=0 the footprint is 3x3.
        width = 2 * border + 3
        foot = [
            (np.ones((width, 1), dtype=np.uint8), 1),
            (np.ones((1, width), dtype=np.uint8), 1),
        ]
        return erosion(foreground, footprint=foot, mode="constant")
    return None


def _stitched_cyto(
    n_mask: npt.NDArray[Any], c_mask: npt.NDArray[Any]
) -> npt.NDArray[Any]:
    """Derive the cytoplasm mask = cell - nucleus, mirroring Image._get_cyto."""
    overlap = (c_mask != 0) * (n_mask != 0)
    cyto_binary = (c_mask != 0) * (overlap == 0)
    result: npt.NDArray[Any] = (c_mask * cyto_binary).astype(c_mask.dtype)
    return result


def _stitch_well(
    per_channel: dict[str, npt.NDArray[Any]],
    offsets: npt.NDArray[np.int_],
) -> npt.NDArray[Any]:
    """Stitch per-channel field stacks into a single (T, Y, X, C) canvas.

    Channels are stitched independently and stacked along the channel
    axis so the result matches the layout downstream code expects.
    """
    ch_names = list(per_channel.keys())
    channel_canvases: list[npt.NDArray[Any]] = []
    # Auto edge
    tile_h, tile_w = per_channel[ch_names[0]].shape[-2:]
    edge = get_overlap(offsets, tile_h, tile_w)
    for ch in ch_names:
        # per_channel[ch] is (N, T, Y, X). stitch_from_offsets expects
        # (N, T, Y, X, C); we treat each channel as a 1-channel volume.
        stack = per_channel[ch][..., np.newaxis]
        stitched = stitch_from_offsets(
            stack,
            offsets,
            edge=edge,
        )
        # Result shape (T, Y, X, 1) → squeeze the channel axis
        channel_canvases.append(np.squeeze(stitched, axis=-1))

    # Stack channels along the last axis → (T, Y, X, C)
    return np.stack(channel_canvases, axis=-1)


# Fraction of the host-RAM budget the estimated non-streaming stitch peak must
# stay under before streaming is auto-enabled.
_STREAM_RAM_SAFETY = 0.7
# Non-streaming peak ≈ all raw fields + canvas + a stack transient; the fields
# and the canvas are each ~one canvas-worth, hence ~2.5×.
_STREAM_PEAK_FACTOR = 2.5


def _available_ram_bytes() -> int:
    """Best-effort host-RAM budget in bytes.

    Under SLURM the job's cgroup memory limit is the real ceiling, so prefer
    it; fall back to total physical RAM. Returns 0 if neither is readable, in
    which case the caller declines to auto-stream rather than guess.
    """
    for path in (
        "/sys/fs/cgroup/memory.max",  # cgroup v2
        "/sys/fs/cgroup/memory/memory.limit_in_bytes",  # cgroup v1
    ):
        try:
            with open(path) as fh:
                raw = fh.read().strip()
        except OSError:
            continue
        if raw and raw != "max":
            try:
                limit = int(raw)
            except ValueError:
                continue
            if 0 < limit < (1 << 62):  # v1 uses a huge sentinel when unlimited
                return limit
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (ValueError, OSError, AttributeError):
        return 0


def _should_stream_stitch(unit: UnitInfo, metadata: MetadataParser) -> bool:
    """Whether to stitch this well one timepoint at a time.

    Honours an explicit ``OMERO_SCREEN_STITCH_STREAMING`` (``1``/``0``);
    otherwise auto-enables when the estimated non-streaming peak (all fields +
    canvas, float32) would exceed a safety fraction of the host-RAM budget.
    """
    env = os.getenv("OMERO_SCREEN_STITCH_STREAMING")
    if env is not None and env != "":
        return env.lower() not in ("0", "false", "no")

    budget = _available_ram_bytes()
    if budget <= 0:
        return False  # unknown budget — don't surprise the user

    n_fields = len(unit.fields)
    first = unit.fields[0]
    n_t = first.size_t
    field_px = first.size_y * first.size_x
    n_ch = len(metadata.channel_data)
    # Overestimate by ignoring tile overlap — conservative, so we stream a
    # touch sooner rather than risk OOM.
    canvas_bytes = n_t * n_fields * field_px * n_ch * 4  # float32
    peak = canvas_bytes * _STREAM_PEAK_FACTOR
    stream = peak > budget * _STREAM_RAM_SAFETY
    logger.info(
        f"Stitch memory estimate: ~{peak / 1e9:.0f} GB peak vs ~{budget / 1e9:.0f} GB budget → streaming {'ON' if stream else 'off'} (override: --stream-stitch / --no-stream-stitch)."
    )
    return stream


def _load_and_stitch_streaming(
    source: Source,
    unit: UnitInfo,
    metadata: MetadataParser,
    flatfield_dict: dict[str, npt.NDArray[Any]],
) -> tuple[npt.NDArray[Any], npt.NDArray[np.int_], list[int], int, int]:
    """Stitch a well one timepoint at a time to bound host RAM.

    Produces the same ``(T, Y, X, C)`` float32 canvas as ``_load_well_fields``
    + ``_stitch_well``, but never holds more than a single timepoint's raw
    fields in memory at once. Each frame is fetched per field via an OMERO
    sub-volume read (one timepoint), flatfield-corrected, stitched with
    :func:`_stitch_well`, and written into a preallocated canvas. Peak RAM is
    therefore ``canvas + one timepoint of fields`` rather than ``all fields +
    canvas`` — the fix for long multi-channel timelapses that OOM during load.

    The cost is ``n_fields × T`` OMERO reads instead of ``n_fields`` (for a
    single-timepoint plate the two are identical). Opt-in via
    ``OMERO_SCREEN_STITCH_STREAMING``.

    Returns:
        canvas: Stitched ``(T, Y, X, C)`` float32 array.
        offsets: Per-field canvas offsets, field order.
        image_ids: Per-field OMERO image ids, field order.
        tile_h, tile_w: Per-field (Y, X) size — for splitting masks back to
            fields on upload.
    """
    channels = metadata.channel_data

    image_ids = [f.image_id for f in unit.fields]
    first = unit.fields[0]
    n_t = first.size_t
    size_x, size_y = first.size_x, first.size_y

    offsets = _field_offsets(unit, metadata)

    # Position validation result is logged in positions_to_offsets.
    # Validate stitching is possible.
    valid = offsets[:, 0] >= 0
    if not np.any(valid):
        raise PlateDataError(
            f"Unable to stitch well {unit.key} from stage positions",
            logger,
        )
    valid_offsets = offsets[valid]

    ch_names = list(channels.keys())
    canvas: npt.NDArray[Any] | None = None
    for t in range(n_t):
        if n_t > 1:
            logger.info(f"Streaming stitch: timepoint {t + 1}/{n_t}")
        # One timepoint of every field (all Z, C), flatfield-corrected.
        frame: dict[str, list[npt.NDArray[Any]]] = {ch: [] for ch in ch_names}
        for i, field in enumerate(unit.fields):
            # Ignore missing images
            if not valid[i]:
                continue
            arr = source.read_field(field, t=t)  # (1, Z, Y, X, C)
            for ch, idx in channels.items():
                if ch not in flatfield_dict:
                    raise KeyError(
                        f"Channel '{ch}' not found in flatfield correction "
                        f"masks. Available: {list(flatfield_dict.keys())}."
                    )
                # (1, Z, Y, X) → squeeze Z → (1, Y, X) → drop the size-1 T
                img = (arr[..., int(idx)] / flatfield_dict[ch]).astype(
                    np.float32, copy=False
                )
                frame[ch].append(np.squeeze(img, axis=1)[0])
        # (N, 1, Y, X) per channel → reuse _stitch_well for this one frame.
        frame_stack = {
            ch: np.stack(frame[ch])[:, np.newaxis] for ch in ch_names
        }
        stitched_t = _stitch_well(frame_stack, valid_offsets)  # (1, Ys, Xs, C)
        if canvas is None:
            ys, xs = stitched_t.shape[1], stitched_t.shape[2]
            canvas = np.zeros((n_t, ys, xs, len(ch_names)), dtype=np.float32)
        canvas[t] = stitched_t[0]

    assert canvas is not None  # n_t >= 1
    return canvas, offsets, image_ids, size_y, size_x


def _reuse_stitched_masks(
    store: Store,
    unit: UnitInfo,
    fields: list[int],
    valid_offsets: npt.NDArray[np.int_],
) -> tuple[npt.NDArray[Any], npt.NDArray[Any] | None] | None:
    """Rebuild the canvas masks from a previous run instead of segmenting.

    Segmenting a stitched canvas is the expensive step, and a re-run that
    only needs new measurements should not repeat it. The per-field tiles
    uploaded by the previous run came from one canvas-wide segmentation,
    so label ids are globally unique and :func:`recompose_tiles` puts them
    back losslessly — the result is identical to re-segmenting, provided
    the canvas geometry is unchanged.

    Returns ``None`` when the masks cannot be reused (no previous run, or
    incomplete coverage), leaving the caller to segment from scratch.
    Never raises for missing data: falling back to segmentation is always
    correct, just slower.

    Args:
        store: Where the masks are stored.
        unit: Well being processed.
        fields: Indices of the fields with a valid canvas offset.
        valid_offsets: Canvas offsets for those fields, ``(len(fields), 2)``.

    Returns:
        ``(nucleus_mask, cell_mask_or_None)`` shaped ``(T, Y, X)``, or None.
    """
    try:
        nuc_fields, cell_fields = store.load_stitched_masks(unit, fields)
    except KeyError as e:
        logger.info(
            f"No reusable stitched masks for {unit.key} ({e}); "
            "segmenting the canvas"
        )
        return None
    except Exception:
        logger.opt(exception=True).warning(
            f"Could not read stored stitched masks for {unit.key}; "
            "segmenting the canvas"
        )
        return None

    n_mask = recompose_tiles(nuc_fields, valid_offsets)
    # An all-zero recomposition means the stored masks are empty. That is
    # what a well whose segmentation silently failed looks like (see the
    # plate 4054 wells A2/D1): the mask images exist with the right names
    # and annotations but hold no labels. Reusing them would propagate the
    # empty well into a new set of measurements, so re-segment instead.
    if int(n_mask.max()) == 0:
        logger.warning(
            f"Stored stitched masks for {unit.key} contain no "
            "labels — ignoring them and segmenting the canvas"
        )
        return None

    c_mask: npt.NDArray[Any] | None = None
    if any(c is not None for c in cell_fields):
        if not all(c is not None for c in cell_fields):
            logger.warning(
                f"Well {unit.key} has cell masks for some fields "
                "but not all; segmenting the canvas"
            )
            return None
        c_mask = recompose_tiles(
            [c for c in cell_fields if c is not None], valid_offsets
        )
    logger.info(
        f"Reusing stored stitched masks for {unit.key}: "
        f"{int(n_mask.max()):d} nuclei from {len(fields):d} field(s)"
    )
    return n_mask, c_mask


def _store_track_correction(
    store: Store,
    unit: UnitInfo,
    correction: Any | None,
    pass1: dict[int, int],
) -> None:
    """Replace the well's stored track correction.

    Any correction attached to the well is removed first: it maps the labels
    of the masks just replaced. With ``correction`` its tables are attached
    as CSVs (:data:`~omero_screen_track.correction.CORRECTION_ATTACHMENTS`).

    Args:
        store: Where the run's results are stored.
        unit: The well.
        correction: A ``CorrectionResult``, or ``None`` to only remove.
        pass1: First-pass lineage the correction started from.
    """
    from omero_screen_track.correction import (
        CORRECTION_ATTACHMENTS,
        correction_tables,
    )

    for title in CORRECTION_ATTACHMENTS.values():
        store.delete_files(unit, ends_with=f"{title}.csv")
    if correction is None:
        return
    tables = correction_tables(correction, pass1)
    for key, title in CORRECTION_ATTACHMENTS.items():
        store.save_table(unit, title, tables[key])
    logger.info(
        f"Track correction for {unit.key} stored: "
        f"{len(tables['table']):,} first-pass nuclei, "
        f"{len(correction.parents):,} final tracks"
    )


def _stitched_well_loop(
    source: Source,
    store: Store,
    unit: UnitInfo,
    run: RunInfo,
    metadata: MetadataParser,
    flatfield_dict: dict[str, npt.NDArray[Any]],
    image_classifier: None | list[ImageClassifier],
    segmentation_mode: bool = False,
    border: int = 5,
    prog: ScreenProgress | None = None,
    tracking_model: Any | None = None,
    tracking_mode: str = "greedy",
    tracking_batch_size: int = 4,
    tracking_window: int | None = None,
    track_correction: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Process a well as a single stitched canvas.

    Loads all fields, applies flatfield correction, stitches them into one
    (T, Y, X, C) canvas using the Operetta calibration constants, then (in
    later stages) segments the canvas and runs ImageProperties on it.

    For Stage 1 skeleton: only the stitch is implemented; segmentation,
    measurement, and mask upload are stubs handled by subsequent tasks.

    Returns empty DataFrames for now so the surrounding pipeline runs end
    to end without crashing.
    """
    well_pos = unit.key
    n_fields = len(unit.fields)
    logger.info(f"Stitched analysis: well {well_pos} with {n_fields:d} fields")

    with prog.well(well_pos, n_fields) if prog else _nullctx():
        bench = get_benchmark()
        if prog:
            prog.set_stage("stitching")
        # Streaming stitches one timepoint at a time so peak RAM is
        # (canvas + one frame's fields) rather than (all fields + canvas), at the
        # cost of n_fields × T OMERO reads. Auto-enabled when the estimated peak
        # exceeds the host-RAM budget; overridable via --stream-stitch /
        # --no-stream-stitch.
        if _should_stream_stitch(unit, metadata):
            with bench.stage("stitched_download"):
                stitched_img, offsets, image_ids, tile_h, tile_w = (
                    _load_and_stitch_streaming(
                        source, unit, metadata, flatfield_dict
                    )
                )
            valid = offsets[:, 0] >= 0
            # _stitch_well (used per-frame internally) builds channels in this
            # order; metadata.channel_data is its source of truth.
            channel_order = list(metadata.channel_data.keys())
        else:
            with bench.stage("stitched_download"):
                per_channel, offsets, image_ids = _load_well_fields(
                    source, unit, metadata, flatfield_dict
                )
            valid = offsets[:, 0] >= 0
            # Preserve channel order — _stitch_well builds the canvas in this order
            channel_order = list(per_channel.keys())
            # Per-field (T, Y, X) shape — needed later to split the stitched
            # mask back into per-field tiles for OMERO upload.
            sample_channel = next(iter(per_channel.values()))
            tile_h = sample_channel.shape[2]
            tile_w = sample_channel.shape[3]
            with bench.stage("stitched_compose"):
                # Filter valid offsets
                stitched_img = _stitch_well(per_channel, offsets[valid])
            # Free per-field memory before segmentation — the stitched canvas
            # holds all the pixels we need from here on.
            del per_channel

        # Save field stitching canvas offsets to the well.
        # This includes any (-1, -1) entries for missing fields.
        store.delete_files(unit, ends_with="canvas.csv")
        store.save_table(
            unit,
            "canvas",
            pd.DataFrame(
                {
                    "field": list(range(len(offsets))),
                    "ox": offsets[:, 0],
                    "oy": offsets[:, 1],
                }
            ),
        )

        # Create foreground pixels for filtering
        foreground = _create_foreground(offsets, tile_h, tile_w, border)

        # Fallback id used only if tile geometry is unavailable; per-row
        # image_id resolution by centroid is performed in ImageProperties.
        synthetic_image_id = image_ids[0]
        logger.info(
            f"Stitched canvas for {well_pos}: shape {stitched_img.shape}, dtype {stitched_img.dtype}, {sum(valid):d} fields"
        )

        nucleus_channel = metadata.channel_roles["nucleus"]
        if nucleus_channel not in channel_order:
            raise KeyError(
                f"Nucleus channel '{nucleus_channel}' missing from channel data; "
                f"available: {channel_order}"
            )
        nucleus_idx = channel_order.index(nucleus_channel)
        cell_channel = metadata.channel_roles.get("cell")
        cell_idx = channel_order.index(cell_channel) if cell_channel else None
        cell_line = metadata.well_conditions(well_pos)["cell_line"]

        # Reuse a previous run's masks when they are available and usable.
        # Segmenting the canvas is by far the most expensive step, so a
        # re-run that only needs fresh measurements should skip it. Pass
        # --delete to force a clean segmentation (that path removes the
        # stored masks up front, so nothing is found here).
        stitched_c_mask: npt.NDArray[Any] | None = None
        stitched_cyto_mask: npt.NDArray[Any] | None = None
        valid_fields = [n for n in range(n_fields) if valid[n]]
        reused = _reuse_stitched_masks(
            store, unit, valid_fields, offsets[valid]
        )
        if reused is not None:
            stitched_n_mask, stitched_c_mask = reused
            if prog:
                prog.set_stage("reusing masks")

        if reused is None:
            if prog:
                prog.set_stage("segmentation")
            with bench.stage("stitched_nucleus_segmentation"):
                stitched_n_mask = _segment_stitched_nuclei(
                    stitched_img,
                    nucleus_channel_index=nucleus_idx,
                    cell_line=cell_line,
                    foreground=foreground,
                    channel_name=nucleus_channel,
                )
            logger.info(
                f"Stitched nucleus mask for {well_pos}: {int(stitched_n_mask.max()):d} nuclei (border={border:d})"
            )

        if (
            reused is None
            and cell_channel is not None
            and cell_idx is not None
        ):
            with bench.stage("stitched_cell_segmentation"):
                stitched_c_mask = _segment_stitched_cells(
                    stitched_img,
                    cell_channel_index=cell_idx,
                    nucleus_channel_index=nucleus_idx,
                    cell_line=cell_line,
                    foreground=foreground,
                    channel_name=cell_channel,
                )
            logger.info(
                f"Stitched cell mask for {well_pos}: {int(stitched_c_mask.max()):d} cells (channel={cell_channel})"
            )

        # Cytoplasm = cell ∖ nucleus (matches Image._get_cyto). Derived from
        # whichever masks we ended up with, freshly segmented or reused —
        # cyto is never stored, so the reuse path must rebuild it too.
        if stitched_c_mask is not None:
            stitched_cyto_mask = _stitched_cyto(
                stitched_n_mask, stitched_c_mask
            )

        # Track nuclei across the time axis while the well-wide masks are still
        # coherent (before splitting into per-field tiles). Relabelling the nucleus
        # mask here makes its labels track ids; the per-field upload below and
        # ImageProperties downstream then carry track ids with no extra plumbing —
        # ImageProperties keys on the nucleus ``label``, and the nucleus↔cell
        # association is spatial, so cell/cyto measurements inherit the track id.
        tracked = False
        track_parent_map: dict[int, int] = {}
        n_timepoints = stitched_img.shape[0]
        if tracking_model is not None and n_timepoints > 1:
            from omero_screen.tracking import track_nucleus_mask

            if prog:
                prog.set_stage("tracking")
            with bench.stage("stitched_tracking"):
                stitched_n_mask, track_parent_map = track_nucleus_mask(
                    stitched_img[..., nucleus_idx],
                    stitched_n_mask,
                    tracking_model,
                    mode=tracking_mode,
                    batch_size=tracking_batch_size,
                    window=tracking_window,
                )
            tracked = True
            logger.info(
                f"Tracked well {well_pos}: {len(track_parent_map):d} tracks across {n_timepoints:d} timepoints"
            )

        # Correct the first pass while its masks are in memory: fragments of
        # one nucleus become one, debris is hidden and the corrected nuclei
        # are tracked again. The result is a table over the first-pass labels;
        # the masks uploaded below stay the first pass, and the table is
        # stored beside them so readers can apply it.
        correction = None
        if tracked and track_correction and tracking_model is not None:
            from omero_screen_track.correction import CorrectionParams

            from omero_screen.track_correction import correct_stitched_well

            if prog:
                prog.set_stage("track correction")
            with bench.stage("stitched_track_correction"):
                correction = correct_stitched_well(
                    stitched_img,
                    stitched_n_mask,
                    stitched_c_mask,
                    track_parent_map,
                    channel_order,
                    nucleus_idx,
                    tracking_model,
                    CorrectionParams(
                        mode=tracking_mode,
                        batch_size=tracking_batch_size,
                        window=tracking_window,
                    ),
                )
        elif track_correction and not tracked:
            logger.warning(
                f"Track correction for {well_pos} skipped: it needs tracking "
                "(--track) and a timelapse."
            )

        # Split the stitched masks back into per-field tiles and upload each
        # as a sibling Image in the dataset, named
        # "<field_id>_stitched_segmentation". This avoids the OMERO pyramid
        # threshold (no individual upload exceeds tile_h × tile_w) and
        # round-trips the bytes through standard per-field segmentation
        # artefacts. Each label belongs to exactly one field by centroid,
        # so the cache layer can restitch with without
        # ID remapping (Stage 2 concern).
        valid_offsets = offsets[valid]

        # Reused masks are already stored per field, so writing them back
        # would be pure churn. Tracking is the exception: it relabels the
        # nucleus mask with track ids, making the stored tiles stale.
        if reused is not None and not tracked:
            logger.info(
                f"Stitched masks for {well_pos} are unchanged; skipping upload"
            )
        else:

            def _split(mask: npt.NDArray[Any]) -> list[npt.NDArray[Any]]:
                return split_stitched_from_offsets(
                    mask, valid_offsets, tile_h, tile_w
                )

            with bench.stage("stitched_mask_split"):
                per_field_n_masks = _split(stitched_n_mask)
                per_field_c_masks: list[npt.NDArray[Any]] | None = (
                    _split(stitched_c_mask)
                    if stitched_c_mask is not None
                    else None
                )
            with bench.stage("stitched_mask_upload"):
                # Upload masked for valid canvas positions
                c = -1
                for n in range(n_fields):
                    if not valid[n]:
                        continue
                    c += 1
                    field_n = per_field_n_masks[c]
                    field_c = (
                        per_field_c_masks[c]
                        if per_field_c_masks is not None
                        else None
                    )
                    store.save_field_masks(
                        unit.fields[n], field_n, field_c, stitched=True
                    )
            # New masks invalidate any correction stored with the old ones.
            _store_track_correction(store, unit, correction, track_parent_map)

        if segmentation_mode:
            if prog:
                for _ in range(n_fields):
                    prog.image_done()
            return pd.DataFrame(), pd.DataFrame()

        # Measure the corrected nuclei: one row per real nucleus, every
        # feature recomputed on the merged pieces, debris gone. The
        # cytoplasm is rebuilt from the corrected nuclei.
        if correction is not None:
            from omero_screen_track.correction import relabel_stack

            stitched_n_mask = relabel_stack(stitched_n_mask, correction)
            track_parent_map = correction.parents
            if stitched_c_mask is not None:
                stitched_cyto_mask = _stitched_cyto(
                    stitched_n_mask, stitched_c_mask
                )

        if prog:
            prog.set_stage("feature extraction")
        with bench.stage("stitched_feature_extraction"):
            stitched_image = StitchedWellImage(
                stitched_img=stitched_img,
                stitched_mask=stitched_n_mask,
                channels={ch: idx for idx, ch in enumerate(channel_order)},
                nucleus_channel=nucleus_channel,
                well_pos=well_pos,
                synthetic_image_id=synthetic_image_id,
                c_mask=stitched_c_mask,
                cyto_mask=stitched_cyto_mask,
                cell_channel=cell_channel,
                field_image_ids=image_ids,
                field_offsets=offsets,
                tile_h=tile_h,
                tile_w=tile_w,
            )
            image_props = ImageProperties(
                unit.key,
                unit.unit_id,
                run.name,
                stitched_image,  # StitchedWellImage duck-types Image
                metadata,
                image_classifier=image_classifier,
                # A tracked nucleus without a cell mask in some frame must
                # keep its row, or the track gains a gap (or vanishes).
                keep_unmatched_nuclei=tracked,
                unit_label=unit.label,
                kind=run.kind,
            )
        df_well = image_props.image_df
        df_well_quality = image_props.quality_df
        # When tracking ran, the nucleus ``label`` is the track id. Derive the
        # track id and immutable ``_raw`` columns plus the lineage columns.
        if tracked:
            from omero_screen.tracking import add_track_columns

            add_track_columns(df_well, track_parent_map)
        # Mark every measurement row so the cellview importer can populate
        # repeats.stitch_mode on the way in. Constant column — wasteful by
        # row but a single source-of-truth check at import time. A Dataset
        # image on this route (tracking) is one field, not stitched.
        df_well["stitch_mode"] = run.kind == PLATE
        logger.info(
            f"Stitched features for {well_pos}: {len(df_well):d} rows, {len(df_well.columns):d} columns"
        )

        if prog:
            # Tick once per field so the bar advances at the same rate
            # as the per-field path.
            for _ in range(n_fields):
                prog.image_done()

        return df_well, df_well_quality


def _well_loop(
    source: Source,
    store: Store,
    unit: UnitInfo,
    run: RunInfo,
    metadata: MetadataParser,
    flatfield_dict: dict[str, npt.NDArray[Any]],
    image_classifier: None | list[ImageClassifier],
    segmentation_mode: bool = False,
    border: int = 5,
    prog: ScreenProgress | None = None,
    stitch_mode: bool = False,
    tracking_model: Any | None = None,
    tracking_mode: str = "greedy",
    tracking_batch_size: int = 4,
    tracking_window: int | None = None,
    track_correction: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Process all images in a well.

    Args:
        source: Where the well's images are read from
        store: Where masks and results are stored
        unit: The well
        run: The plate (its name is the ``experiment`` column)
        metadata: MetadataParser object
        flatfield_dict: Flatfield dictionary
        image_classifier: Image classifier
        segmentation_mode: Only perform image segmentation
        border: Width of the border examined when filtering segmented objects (negative to disable)
        prog: Live progress display (optional)
        stitch_mode: Run stitched-well segmentation instead of per-field
        tracking_model: Loaded Trackastra model, or None to disable tracking
            (stitched route only)
        tracking_mode: Trackastra linking mode when tracking is enabled
        tracking_batch_size: Attention windows scored per forward pass —
            caps GPU memory during tracking (see ``track_nucleus_mask``)
        tracking_window: Override Trackastra's temporal window (frames per
            attention window); None keeps the model default (see
            ``track_nucleus_mask``)
        track_correction: Correct the first tracking pass and track again
            before measuring (stitched route, tracking on; see
            :mod:`omero_screen.track_correction`)

    Returns:
        Tuple[pd.DataFrame, pd.DataFrame]: DataFrames containing the final data and quality control data
    """
    if stitch_mode:
        return _stitched_well_loop(
            source,
            store,
            unit,
            run,
            metadata,
            flatfield_dict,
            image_classifier=image_classifier,
            segmentation_mode=segmentation_mode,
            border=border,
            prog=prog,
            tracking_model=tracking_model,
            tracking_mode=tracking_mode,
            tracking_batch_size=tracking_batch_size,
            tracking_window=tracking_window,
            track_correction=track_correction,
        )

    logger.info(
        "Segmenting images"
        if segmentation_mode
        else "Segmenting and analysing images"
    )
    df_well = pd.DataFrame()
    df_well_quality = pd.DataFrame()
    image_number = len(unit.fields)

    # In segmentation mode skip all previously segmentated images
    seg = store.segmented_field_ids() if segmentation_mode else set()

    bench = get_benchmark()
    with prog.well(unit.key, image_number) if prog else _nullctx():
        for field in unit.fields:
            if field.image_id in seg:
                if prog:
                    prog.image_done()
                continue
            with bench.image(field.image_id, well=unit.key):
                if prog:
                    prog.set_stage("segmentation")
                image = Image(
                    source,
                    store,
                    field,
                    unit.key,
                    metadata,
                    flatfield_dict,
                    border=border,
                )
                if segmentation_mode:
                    if prog:
                        prog.image_done()
                    continue
                if prog:
                    prog.set_stage("feature extraction")
                with bench.stage("feature_extraction"):
                    image_props = ImageProperties(
                        unit.key,
                        unit.unit_id,
                        run.name,
                        image,
                        metadata,
                        image_classifier=image_classifier,
                        unit_label=unit.label,
                        kind=run.kind,
                    )
                df_well = pd.concat([df_well, image_props.image_df])
                df_well_quality = pd.concat(
                    [df_well_quality, image_props.quality_df]
                )
                if prog:
                    prog.image_done()

    return df_well, df_well_quality


def _add_welldata(
    store: Store,
    units: list[UnitInfo],
    df_final: pd.DataFrame,
    kind: RunKind = PLATE,
) -> None:
    """Store a QC figure per unit (well or image), named by its key.

    Args:
        store: Where the run's results are stored.
        units: The wells (or images).
        df_final: DataFrame containing the final data
        kind: Which column holds the unit keys.
    """
    # Import here to avoid pulling matplotlib/seaborn at module import time
    # when only running segmentation-mode pipelines.
    import matplotlib.pyplot as plt
    from omero_screen_plots import well_qc_plot

    logger.debug(
        f"Attaching per-well QC figures: {len(units):d} wells, df has {len(df_final):d} rows"
    )
    attached = 0
    for unit in units:
        well_pos = unit.key
        well_df = df_final[
            df_final[kind.final_key_column].astype(str) == well_pos
        ]
        n_cells = len(well_df)
        if n_cells > 100:
            try:
                fig = well_qc_plot(
                    # The cell-cycle bars group by plate_id; a dataset's
                    # rows carry dataset_id instead.
                    df=well_df
                    if "plate_id" in well_df
                    else well_df.assign(plate_id=well_df[kind.run_id_column]),
                    title=_well_qc_title(unit.label, well_df, kind),
                    save=False,
                )
            except Exception as exc:  # noqa: BLE001
                logger.error(
                    f"Failed to render combplot for well {well_pos} ({n_cells:d} cells): {exc}"
                )
                logger.opt(exception=True).debug("combplot traceback:")
                continue
            store.delete_files(unit, ends_with=f"{well_pos}.png")
            store.save_figure(unit, well_pos, fig)
            # Release the figure: pyplot retains every figure created via
            # plt.figure() until explicitly closed, so on a large plate the
            # per-well QC figures otherwise accumulate ("More than 20 figures
            # have been opened" warning) and leak memory.
            plt.close(fig)
            attached += 1
        else:
            logger.warning(
                f"Insufficient data for {well_pos} ({n_cells:d} cells)"
            )
    logger.debug(f"Attached {attached}/{len(units)} well QC figures")


# Columns that are not biologically interesting for the per-well QC title —
# IDs, measurements, intensities, background corrections, etc.
_WELL_TITLE_EXCLUDE = {
    "label",
    "Cyto_ID",
    "centroid-0",
    "centroid-1",
    "centroid-0_x",
    "centroid-1_x",
    "centroid-0_y",
    "centroid-1_y",
    "timepoint",
    "experiment",
    "plate_id",
    "well",
    "well_id",
    "image_id",
    "cell_cycle",
    "cell_cycle_detailed",
}


def _well_qc_title(
    well_pos: str, well_df: pd.DataFrame, kind: RunKind = PLATE
) -> str:
    """Build a descriptive title for the per-well QC combplot.

    Pulls categorical metadata from ``well_df`` (cell_line, drug, siRNA, …)
    and appends the cell count. Numeric and measurement columns are skipped,
    as are columns that vary cell-to-cell within a well.
    """
    bits: list[str] = []
    exclude = _WELL_TITLE_EXCLUDE | kind.title_columns
    for col in well_df.columns:
        if col in exclude:
            continue
        if col.startswith(("intensity_", "area_", "integrated_int_")):
            continue
        if col.endswith(("_background", "_norm")):
            continue
        # Only include columns that are uniform across the well (true
        # per-well metadata, not per-cell measurements).
        values = well_df[col].dropna().unique()
        if len(values) != 1:
            continue
        bits.append(f"{col}={values[0]}")
    suffix = f" — {len(well_df)} cells"
    if bits:
        return f"{well_pos} ({' | '.join(bits)}){suffix}"
    return f"{well_pos}{suffix}"


#: Plate attachments written by ``_save_results``; a re-run replaces exactly these.
PLATE_RESULT_FILES = frozenset(
    {
        "final_data.csv",
        "final_data_cc.csv",
        "quality_ctr.csv",
        "quality_ctr.png",
    }
)
#: Inference galleries are ``inference_<category>.png``; the categories can
#: change between runs, so stale galleries are removed by prefix.
INFERENCE_GALLERY_PREFIX = "inference_"


def _save_results(
    store: Store,
    df_final: pd.DataFrame,
    df_final_cc: pd.DataFrame | None,
    df_quality_control: pd.DataFrame,
    dict_gallery: dict[str, Figure] | None,
    galleries_on_plate: bool = True,
    kind: RunKind = PLATE,
) -> None:
    """Store the plate's results.

    Args:
        store: Where the run's results are stored.
        df_final: DataFrame containing the final data
        df_final_cc: DataFrame containing the final cell cycle data
        df_quality_control: DataFrame containing quality control data
        dict_gallery: Dictionary of inference galleries as matplotlib.figure.Figure (or None)
        galleries_on_plate: Replace the plate's inference galleries. False
            for a ``--well`` run, whose galleries go on the wells and which
            must leave the plate's galleries alone.
        kind: Which column of the quality table names the units.
    """
    logger.info("Removing previous results from OMERO")
    # Delete only the files this run replaces. Other attachments on the plate
    # (4i alignment / aggregation tables, files attached by hand) must survive.
    store.delete_files(None, names=PLATE_RESULT_FILES)
    if galleries_on_plate:
        store.delete_files(
            None, starts_with=INFERENCE_GALLERY_PREFIX, ends_with=".png"
        )

    logger.info("Saving results to OMERO")
    store.save_table(None, "final_data", df_final, cols=_columns(df_final))
    if df_final_cc is not None:
        store.save_table(
            None, "final_data_cc", df_final_cc, cols=_columns(df_final_cc)
        )
    store.save_table(None, "quality_ctr", df_quality_control)

    # load quality control figure
    store.save_figure(
        None,
        "quality_ctr",
        quality_control_fig(df_quality_control, kind.quality_unit_column),
    )
    # load inference gallery
    if galleries_on_plate and dict_gallery is not None:
        for cat, fig in dict_gallery.items():
            store.save_figure(None, f"{INFERENCE_GALLERY_PREFIX}{cat}", fig)


def _columns(df: pd.DataFrame) -> list[str]:
    """Reorder columns to move 'experiment' to the end.

    This function reorders the columns of a DataFrame to move the 'experiment' column to the end.

    Args:
        df: DataFrame to reorder
    """
    cols: list[str] = df.columns.tolist()
    if "experiment" not in cols:
        logger.warning(
            "'experiment' column not found in DataFrame — returning columns as-is."
        )
        return cols
    i = cols.index("experiment")
    return cols[i:] + cols[:i]
