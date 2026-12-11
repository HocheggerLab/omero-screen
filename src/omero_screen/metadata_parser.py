"""Parse, validate and store a run's metadata.

A run's metadata is a channel map (channel name -> index) and the conditions
of each unit (well). It arrives as an Excel sheet attached to the run
(``Sheet1``: channels, ``Sheet2``: one row per well) and is then stored as
annotations, which later runs read instead.

The module has two layers:

- Pure functions turn a sheet or stored annotations into ``channel_data`` and
  ``well_data``, validate them, check a ``--well`` selection and look up a
  well's conditions. They know nothing about where the metadata is stored.
- :class:`MetadataParser` runs them against a
  :class:`~omero_screen.backends.base.MetadataStore` (OMERO by default), and
  applies a sheet by writing its annotations and removing the sheet.

If no valid metadata is found, the run stops with an error.
"""

import re
from collections import Counter
from collections.abc import Collection, Mapping, Sequence
from typing import TYPE_CHECKING, Any

import pandas as pd
from loguru import logger

# Re-exported: the channel-name rules moved to omero_utils.channels (#75).
from omero_utils.channels import (  # noqa: F401
    PIP_FUCCI_GEMININ,
    PIP_FUCCI_PIP,
    ROLE_SUFFIXES,
    PipFucci,
    resolve_pip_fucci,
    strip_role_suffix,
)
from omero_utils.message import (
    ChannelAnnotationError,
    ExcelParsingError,
    MetadataValidationError,
    PlateNotFoundError,
    log_success,
)
from rich.panel import Panel
from rich.table import Table

from omero_screen.backends.base import ImageMeta, MetadataStore
from omero_screen.config import get_console

if TYPE_CHECKING:
    from omero.gateway import BlitzGateway

SUCCESS_STYLE = "bold cyan"

NUCLEUS_ALIASES: frozenset[str] = frozenset(
    {"dapi", "hoechst", "dna", "h2b_rfp"}
)
# A channel name is classified as ``cell`` when any of its tokens
# (split on ``_`` / ``-``) equals one of these aliases, case-insensitive.
# Token-based matching avoids false positives like ``stub`` / ``tube`` /
# ``tubular`` that a naive substring match would catch.
CELL_ALIASES: frozenset[str] = frozenset({"tub", "gapdh"})


def resolve_channel_roles(channel_data: dict[str, int]) -> dict[str, str]:
    """Resolve channel role assignments (``nucleus`` / ``cell``) from channel names.

    Resolution rules, in priority order:

    1. Suffix ``_nucleus`` (case-insensitive) → role ``nucleus``.
    2. Suffix ``_cell`` (case-insensitive) → role ``cell``.
    3. Name (lower-cased) in :data:`NUCLEUS_ALIASES` → role ``nucleus``.
    4. Name contains ``"Tub"`` (legacy) → role ``cell``.
    5. Otherwise → no role (channel is a feature channel only).

    Args:
        channel_data: Mapping of channel name → channel index. Names are preserved
            verbatim; this function does not mutate the input.

    Returns:
        Mapping ``{role: channel_name}`` containing at most one entry per role.
        Keys are a subset of ``{"nucleus", "cell"}``.

    Raises:
        ChannelAnnotationError: If no nucleus role can be resolved, or if two
            channels resolve to the same role.
    """
    roles: dict[str, str] = {}
    conflicts: dict[str, list[str]] = {"nucleus": [], "cell": []}

    for name in channel_data:
        role = _classify_channel(name)
        if role is None:
            continue
        conflicts[role].append(name)

    for role, names in conflicts.items():
        if len(names) > 1:
            raise ChannelAnnotationError(
                f"Multiple channels resolve to role '{role}': {names}. "
                f"Only one channel per role is allowed. "
                f"Rename channels or remove the conflicting suffix.",
                logger,
            )
        if names:
            roles[role] = names[0]

    if "nucleus" not in roles:
        raise ChannelAnnotationError(
            f"No nucleus channel found in {list(channel_data)}. "
            f"Expected a channel named {sorted(NUCLEUS_ALIASES)} (case-insensitive), "
            f"or any name with the suffix '_nucleus'.",
            logger,
        )

    return roles


def _classify_channel(name: str) -> str | None:
    """Return the role of a single channel name, or None if it has no role."""
    lowered = name.lower()
    for suffix, role in ROLE_SUFFIXES.items():
        if lowered.endswith(suffix):
            return role
    if lowered in NUCLEUS_ALIASES:
        return "nucleus"
    # Token-based cell match: any of the underscore/hyphen-separated
    # tokens equal to a CELL_ALIASES entry. Catches ``Tub``, ``Tub_GFP``,
    # ``tub_gfp``, ``cell_tub`` — but not ``stub`` / ``tube`` / ``tubular``.
    tokens = {tok for tok in re.split(r"[_-]", lowered) if tok}
    if tokens & CELL_ALIASES:
        return "cell"
    return None


def _normalize_cell_line_column(df: Any) -> Any:
    """Rename any case variant of 'cell_line' to the canonical 'cell_line'.

    Args:
        df: A pandas DataFrame from the Excel metadata sheet.

    Returns:
        The DataFrame with the column renamed if a match was found.

    Raises:
        ExcelParsingError: If no cell_line column is found (any case).
    """
    col_map = {c: c.lower().replace(" ", "_") for c in df.columns}
    for original, normalized in col_map.items():
        if normalized == "cell_line" and original != "cell_line":
            logger.debug(
                f"Normalizing Excel column '{original}' → 'cell_line'"
            )
            return df.rename(columns={original: "cell_line"})
    if "cell_line" not in df.columns:
        raise ExcelParsingError(
            "No 'cell_line' column found in Excel Sheet2 (checked all case variants)",
            logger,
        )
    return df


def _normalize_cell_line_key(annotation: dict[str, Any]) -> dict[str, Any]:
    """Rename any case variant of 'cell_line' key to the canonical 'cell_line'.

    Args:
        annotation: A dictionary of well annotations.

    Returns:
        The dictionary with the key renamed if a match was found.
    """
    if "cell_line" in annotation:
        return annotation
    for key in list(annotation):
        if key.lower().replace(" ", "_") == "cell_line":
            logger.debug(f"Normalizing annotation key '{key}' → 'cell_line'")
            annotation["cell_line"] = annotation.pop(key)
            return annotation
    return annotation


# --------------------Metadata Parser--------------------
def normalise_well_position(well: str) -> str:
    """Normalise a well position to OMERO's ``getWellPos`` form.

    ``a1``, ``A01`` and `` A1 `` all become ``A1``. A string that is not a
    row letter followed by a column number is returned stripped and
    upper-cased, so the caller's "not on plate" check reports it as given.
    """
    well = well.strip().upper()
    if match := re.fullmatch(r"([A-Z]+)0*(\d+)", well):
        return f"{match[1]}{match[2]}"
    return well


# --------------------------------------------------------------------------
# Pure layer: sheet / annotations -> channel_data, well_data; validation
# --------------------------------------------------------------------------

#: ``channel_data`` maps channel name -> index (as a string).
ChannelData = dict[str, str]
#: ``well_data`` maps a key to one value per well; ``Well`` holds the wells.
WellData = dict[str, list[Any]]


def sheet_to_metadata(
    sheets: Mapping[str, pd.DataFrame] | None,
) -> tuple[ChannelData, WellData, list[str]]:
    """Read the channel map and the well conditions from a metadata sheet.

    Args:
        sheets: Sheet name -> table; ``Sheet1`` has ``Channels`` and
            ``Index`` columns, ``Sheet2`` one row per well (``Well``,
            ``cell_line``, conditions).

    Returns:
        ``(channel_data, well_data, empty_wells)``. Wells whose cell line is
        ``Empty`` are left out of ``well_data`` and listed in ``empty_wells``.

    Raises:
        ExcelParsingError: If the sheets are not exactly Sheet1 and Sheet2.
    """
    if not sheets or list(sheets.keys()) != ["Sheet1", "Sheet2"]:
        raise ExcelParsingError(
            "Invalid excel file format - expected Sheet1 and Sheet2",
            logger,
        )
    channels = sheets["Sheet1"]
    channel_data = {
        channels["Channels"][i]: str(channels["Index"][i])
        for i in range(len(channels["Channels"]))
    }
    df = _normalize_cell_line_column(sheets["Sheet2"])
    empty_mask = df["cell_line"].astype(str).str.strip() == "Empty"
    empty_wells = df.loc[empty_mask, "Well"].tolist()
    df = df[~empty_mask]
    well_data = {str(k): v for k, v in df.to_dict(orient="list").items()}
    return channel_data, well_data, empty_wells


def annotations_to_well_data(
    unit_metadata: Mapping[str, Mapping[str, Any]],
) -> tuple[WellData, list[str]]:
    """Collect stored per-well conditions into ``well_data``.

    Args:
        unit_metadata: Well -> its stored conditions, in plate order.

    Returns:
        ``(well_data, empty_wells)``. A well without conditions, or whose
        cell line is ``Empty``, is left out and listed in ``empty_wells``:
        applying a sheet writes nothing to Empty wells.
    """
    well_data: WellData = {"Well": []}
    empty_wells: list[str] = []
    for well, annotation in unit_metadata.items():
        if not annotation:
            empty_wells.append(well)
            continue
        annotation = _normalize_cell_line_key(dict(annotation))
        if annotation.get("cell_line") == "Empty":
            empty_wells.append(well)
            continue
        well_data["Well"].append(well)
        for key, value in annotation.items():
            well_data.setdefault(key, []).append(value)
    return well_data, empty_wells


def well_data_to_annotations(well_data: WellData) -> dict[str, dict[str, Any]]:
    """Split ``well_data`` into each well's conditions (without ``Well``)."""
    return {
        well: {k: v[i] for k, v in well_data.items() if k != "Well"}
        for i, well in enumerate(well_data["Well"])
    }


def validate_metadata_structure(
    channel_data: Mapping[str, Any], well_data: Mapping[str, Any]
) -> list[str]:
    """Check that both maps are present and the channel map is str -> str."""
    errors = []
    if not channel_data:
        errors.append("No channel data found")
    if not well_data:
        errors.append("No well data found")
    if not isinstance(channel_data, dict) or not all(
        isinstance(k, str) for k in channel_data
    ):
        errors.append("Channel data must be a dictionary with string keys")
    if not all(isinstance(v, str) for v in channel_data.values()):
        errors.append("Channel data must be a dictionary with string values")
    return errors


def validate_channel_data(
    channel_data: Mapping[str, Any], n_image_channels: int | None = None
) -> tuple[dict[str, str], list[str]]:
    """Resolve the channel roles and check the channel indices.

    Channel names are kept verbatim (``Hoechst``, ``H2B_RFP``): they become
    feature column names. Indices must be integers ``0..n-1``, and below the
    images' channel count when it is known.

    Args:
        channel_data: Channel name -> index.
        n_image_channels: The images' channel count; None skips that check.

    Returns:
        ``(channel_roles, errors)``; the roles are empty if no nucleus
        channel could be identified (reported as an error).
    """
    errors = []
    try:
        channel_roles = resolve_channel_roles(dict.fromkeys(channel_data, 0))
    except ChannelAnnotationError as exc:
        errors.append(str(exc))
        channel_roles = {}

    parsed_indices: list[int] = []
    for ch_name, ch_idx in channel_data.items():
        try:
            parsed_indices.append(int(ch_idx))
        except (ValueError, TypeError):
            errors.append(
                f"Channel '{ch_name}' has non-integer index '{ch_idx}'. "
                f"Channel indices must be integers (e.g. 0, 1, 2, ...)"
            )

    if parsed_indices:
        n_channels = len(parsed_indices)
        actual = set(parsed_indices)
        if actual != set(range(n_channels)):
            errors.append(
                f"Channel indices must be 0 to {n_channels - 1} for {n_channels} channels, "
                f"but got {sorted(actual)}. "
                f"Check your Excel metadata — indices should be consecutive starting from 0."
            )

    if not errors and n_image_channels is not None:
        errors.extend(validate_channel_indices(channel_data, n_image_channels))
    return channel_roles, errors


def validate_channel_indices(
    channel_data: Mapping[str, Any], n_image_channels: int
) -> list[str]:
    """Check that every channel index exists in the images."""
    errors = []
    for ch_name, ch_idx in channel_data.items():
        idx = int(ch_idx)
        if idx < 0 or idx >= n_image_channels:
            errors.append(
                f"Channel '{ch_name}' has index {idx}, but images only have "
                f"{n_image_channels} channels (valid indices: 0-{n_image_channels - 1}). "
                f"Check your Excel metadata."
            )
    return errors


def validate_well_data(
    well_data: Mapping[str, Any],
    unit_keys: Collection[str],
    empty_wells: Collection[str] = (),
) -> list[str]:
    """Check ``well_data``'s shape and its wells against the run's wells.

    A partial layout is allowed: run wells that ``well_data`` does not list
    are skipped like ``Empty`` wells, with a WARNING naming them so a
    forgotten row is visible. A listed well that is not in the run, or a
    well listed twice, is an error.

    Args:
        well_data: Key -> one value per well, including ``Well``.
        unit_keys: All of the run's wells.
        empty_wells: Wells marked ``Empty``; they are not expected in
            ``well_data``.
    """
    errors = []
    if missing_keys := {"Well", "cell_line"} - well_data.keys():
        errors.append(
            f"Missing required keys in well data: {', '.join(sorted(missing_keys))}"
        )
    if non_list_keys := [
        key for key, value in well_data.items() if not isinstance(value, list)
    ]:
        errors.append(
            f"Values must be lists for all keys. Non-list values found for: {', '.join(non_list_keys)}"
        )
    list_lengths = {key: len(value) for key, value in well_data.items()}
    if len(set(list_lengths.values())) > 1:
        length_info = [
            f"{key}: {length}" for key, length in list_lengths.items()
        ]
        errors.append(
            f"All well data lists must have the same length. Found: {', '.join(length_info)}"
        )
    if "Well" not in well_data:
        return errors

    empty = set(empty_wells)
    actual_wells = {w for w in unit_keys if w not in empty}
    metadata_wells = list(well_data["Well"])
    logger.debug(f"Actual wells: {actual_wells}")
    logger.debug(f"Metadata wells: {set(metadata_wells)}")
    if duplicates := {
        w for w in metadata_wells if metadata_wells.count(w) > 1
    }:
        errors.append(
            f"Duplicate wells in metadata: {', '.join(sorted(duplicates))}"
        )
    if extra_wells := set(metadata_wells) - actual_wells:
        errors.append(
            f"Extra wells in metadata: {', '.join(sorted(extra_wells))}"
        )
    if unlisted := actual_wells - set(metadata_wells):
        logger.warning(
            f"Wells not listed in the metadata are skipped: "
            f"{', '.join(sorted(unlisted))}"
        )
    return errors


def check_selected_wells(
    wells: Sequence[str],
    unit_keys: Collection[str],
    well_data: Mapping[str, Any],
    run_id: int,
) -> list[str]:
    """Normalise the wells of a ``--well`` run and check they can be run.

    Args:
        wells: Well positions as given on the command line.
        unit_keys: All of the run's wells.
        well_data: The run's validated well metadata.
        run_id: The run, for messages.

    Returns:
        The normalised positions (``a01`` -> ``A1``), duplicates removed,
        in the order given.

    Raises:
        MetadataValidationError: If a well is not in the run, or has no
            metadata (unannotated or ``Empty``).
    """
    selected = list(dict.fromkeys(normalise_well_position(w) for w in wells))
    if not selected:
        raise MetadataValidationError("No wells given for --well", logger)
    on_plate = set(unit_keys)
    errors = []
    if missing := [w for w in selected if w not in on_plate]:
        errors.append(f"Wells not on plate {run_id}: {', '.join(missing)}")
    if unannotated := [
        w for w in selected if w in on_plate and w not in well_data["Well"]
    ]:
        errors.append(
            f"Wells without metadata (unannotated or Empty): "
            f"{', '.join(unannotated)}"
        )
    if errors:
        raise MetadataValidationError("; ".join(errors), logger)
    logger.info(f"--well run on plate {run_id}: {', '.join(selected)}")
    return selected


def well_conditions(well_data: Mapping[str, Any], well: str) -> dict[str, Any]:
    """A well's conditions (every key of ``well_data`` but ``Well``).

    Raises:
        ValueError: If the well is not in ``well_data``.
    """
    try:
        idx = well_data["Well"].index(well)
    except ValueError:
        available = sorted(well_data["Well"])
        raise ValueError(
            f"Well '{well}' not found in metadata. "
            f"Available wells: {available}. "
            f"Check that the well positions in your Excel file match the plate layout."
        ) from None
    return {k: v[idx] for k, v in well_data.items() if k != "Well"}


def pixel_size_from(meta: ImageMeta | None) -> float:
    """The run's pixel size in micrometres, rounded to 0.1.

    Raises:
        MetadataValidationError: If there is no image, the size is unknown,
            or x and y differ.
    """
    if meta is None:
        raise MetadataValidationError("No images found in the run", logger)
    if meta.pixel_size_x is None or meta.pixel_size_y is None:
        raise MetadataValidationError(
            "Could not determine pixel size from image", logger
        )
    pixel_size_x = round(meta.pixel_size_x, 1)
    pixel_size_y = round(meta.pixel_size_y, 1)
    logger.debug(f"Pixel size x: {pixel_size_x}, Pixel size y: {pixel_size_y}")
    if pixel_size_x != pixel_size_y:
        raise MetadataValidationError(
            f"Pixel size x ({pixel_size_x}) and y ({pixel_size_y}) are not the same",
            logger,
        )
    return pixel_size_x


# --------------------------------------------------------------------------
# MetadataParser: the pure layer run against a MetadataStore
# --------------------------------------------------------------------------


class MetadataParser:
    """Load, validate and (from a sheet) store a run's metadata.

    Attributes:
        store: Where the metadata lives.
        plate_id (int): The run.
        excel_file (bool): Whether the metadata came from an attached sheet.
        channel_data (dict[str, str]): Channel name -> index.
        channel_roles (dict[str, str]): Role (``"nucleus"``, ``"cell"``) ->
            channel name in :attr:`channel_data`
            (see :func:`resolve_channel_roles`).
        well_data (dict[str, Any]): Key -> one value per well, with ``Well``.
        pixel_size (float): Pixel size in micrometres (first image).
        selected_wells: Normalised wells of a ``--well`` run; None for the
            whole run.
    """

    def __init__(
        self, source: "BlitzGateway | MetadataStore", plate_id: int
    ) -> None:
        """Bind to a run and check that it exists.

        Args:
            source: An OMERO connection (the plate's metadata on OMERO) or
                any :class:`MetadataStore`.
            plate_id: The run's id.

        Raises:
            PlateNotFoundError: If the run does not exist.
        """
        if not isinstance(source, MetadataStore):
            from omero_screen.backends.omero import OmeroBackend

            source = OmeroBackend(source, plate_id)
        self.store: MetadataStore = source
        self.plate_id: int = plate_id
        self._check_plate()
        self.excel_file: bool = False
        self.channel_data: ChannelData = {}
        self.channel_roles: dict[str, str] = {}
        self.well_data: dict[str, Any] = {}
        self.pixel_size: float = 0
        self.selected_wells: list[str] | None = None
        self._empty_well_positions: list[str] = []

    def _check_plate(self) -> None:
        try:
            self.store.run_info()
        except KeyError:
            raise PlateNotFoundError(
                f"A plate with id {self.plate_id} was not found!", logger
            ) from None
        log_success(
            SUCCESS_STYLE, f"Found plate with id {self.plate_id}", logger
        )

    def manage_metadata(self, wells: Sequence[str] | None = None) -> None:
        """Load, validate and, from a sheet, store the run's metadata.

        Reads the attached sheet if there is one, else the stored
        annotations; validates them; reads the pixel size. A sheet is then
        written to the annotations and removed.

        Args:
            wells: Well positions of a ``--well`` run (e.g. ``["A1", "B12"]``).
                Such a run reads the existing annotations and writes no
                metadata, so an attached sheet is an error: it would rewrite
                the whole plate's metadata. Every well must be on the plate
                and annotated (not ``Empty``). The normalised positions are
                stored in :attr:`selected_wells`.

        Raises:
            MetadataValidationError: For a ``--well`` run on a plate with an
                Excel file attached, or with a well that is missing or has no
                metadata, or for invalid metadata.
        """
        sheet = self.store.load_metadata_sheet()
        if wells is not None and sheet is not None:
            raise MetadataValidationError(
                f"An Excel metadata file is attached to plate {self.plate_id}. "
                "A --well run reads the existing well annotations and cannot "
                "apply it, because the sheet would rewrite the metadata of the "
                "whole plate. Run the full plate to apply the sheet, or remove "
                "the Excel file.",
                logger,
            )
        self._load(sheet)
        unit_keys = self.store.unit_keys()
        image_meta = self.store.first_image_meta()
        self._validate(unit_keys, image_meta)
        if wells is not None:
            self.selected_wells = check_selected_wells(
                wells, unit_keys, self.well_data, self.plate_id
            )
        self.pixel_size = pixel_size_from(image_meta)
        log_success(
            SUCCESS_STYLE,
            f"The images in plate {self.plate_id} have a pixel size of {self.pixel_size} micrometers",
            logger,
        )
        if self.excel_file:
            self.store.write_run_metadata(self.channel_data)
            self.store.write_unit_metadata(
                well_data_to_annotations(self.well_data)
            )
            self.store.delete_metadata_sheet()
            log_success(
                SUCCESS_STYLE,
                f"Metadata parsed from Excel file and transferred to plate {self.plate_id}",
                logger,
            )
        else:
            log_success(
                SUCCESS_STYLE,
                f"Metadata parsed from plate {self.plate_id}",
                logger,
            )

    def _load(self, sheet: Mapping[str, pd.DataFrame] | None) -> None:
        """Fill channel_data and well_data from the sheet or the annotations.

        Raises:
            ExcelParsingError: If the sheet cannot be read.
            ChannelAnnotationError: If there is no sheet and no channel map.
        """
        if sheet is not None:
            self.excel_file = True
            log_success(
                SUCCESS_STYLE,
                f"Found Excel file attachment on plate {self.plate_id}",
                logger,
            )
            try:
                (
                    self.channel_data,
                    self.well_data,
                    self._empty_well_positions,
                ) = sheet_to_metadata(sheet)
            except Exception as e:
                raise ExcelParsingError(
                    f"Failed to parse Excel file: {str(e)}", logger
                ) from e
            return
        channel_data = self.store.read_run_metadata()
        if not channel_data:
            raise ChannelAnnotationError(
                "Failed to parse channel annotations: "
                "No channel annotations found on plate",
                logger,
            )
        self.channel_data = channel_data
        self.well_data, self._empty_well_positions = annotations_to_well_data(
            self.store.read_unit_metadata()
        )

    def _validate(
        self, unit_keys: Collection[str], image_meta: ImageMeta | None
    ) -> None:
        """Run every check; raise them together, else show the metadata.

        Raises:
            MetadataValidationError: Listing every problem found.
        """
        errors = validate_metadata_structure(self.channel_data, self.well_data)
        self.channel_roles, channel_errors = validate_channel_data(
            self.channel_data, image_meta.size_c if image_meta else None
        )
        errors.extend(channel_errors)
        errors.extend(
            validate_well_data(
                self.well_data, unit_keys, self._empty_well_positions
            )
        )
        if len(errors) == 1:
            raise MetadataValidationError(errors[0], logger)
        if errors:
            raise MetadataValidationError(
                "Multiple validation errors found:\n"
                + "\n".join(f"- {error}" for error in errors),
                logger,
            )
        log_success(
            SUCCESS_STYLE,
            f"Metadata validation passed for plate {self.plate_id}",
            logger,
        )
        self._display_metadata()

    def _display_metadata(self) -> None:
        """Print the channel map and a summary of the well conditions."""
        channel_table = _two_column_table(
            "Channel Information", "Channel Name", "Index"
        )
        for channel, index in self.channel_data.items():
            channel_table.add_row(channel, str(index))
        well_table = _two_column_table(
            "Well Data Summary", "Key", "Unique Values"
        )
        well_table.add_column("Count", style="yellow")
        for key, values in self.well_data.items():
            if key != "Well":
                unique_values = Counter(values)
                well_table.add_row(
                    key,
                    ", ".join(str(k) for k in unique_values),
                    ", ".join(str(v) for v in unique_values.values()),
                )
        get_console().print(
            Panel(channel_table, title="Channel Data", border_style="cyan")
        )
        get_console().print(
            Panel(well_table, title="Well Data Summary", border_style="cyan")
        )

    def well_conditions(self, well_id: str) -> dict[str, Any]:
        """The conditions of well ``well_id`` (e.g. ``A1``).

        Raises:
            ValueError: If the well is not in the metadata.
        """
        return well_conditions(self.well_data, well_id)


def _two_column_table(title: str, col1_name: str, col2_name: str) -> Table:
    """A Rich table with two columns and a title."""
    table = Table(title=title)
    table.add_column(col1_name, style="cyan")
    table.add_column(col2_name, style="green")
    return table
