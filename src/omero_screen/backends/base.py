"""The contract between the analysis pipeline and where its data lives.

The pipeline reads its input from a :class:`Source` (units, fields, pixels)
and writes its output to a :class:`Store` (masks, flatfield, tables,
figures, provenance). It never talks to a server or a file format directly,
so the same analysis runs on OMERO today and on other backends (OME-Zarr)
later. :mod:`omero_screen.backends.omero` is the first implementation.

Vocabulary, shared by every backend (see the vault note
``metadata_parser_updates``):

- **run**: the container whose metadata defines a run and which holds its
  results (a Plate or a Dataset).
- **unit**: what conditions are attached to and what is processed as one
  piece (a Well, or an Image of a Dataset).
- **field**: one acquired image of a unit (a WellSample's image; an Image is
  its own single field).

Everything here is plain data: backends translate their own objects into
these types, and nothing downstream holds a connection or a wrapper object.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import numpy.typing as npt
import pandas as pd
from matplotlib.figure import Figure


@dataclass(frozen=True)
class FieldInfo:
    """One acquired image of a unit.

    Attributes:
        image_id: The image's id in its backend; used as ``image_id`` in the
            measurement tables and to name its masks.
        index: Position of the field within its unit (acquisition order).
        position: Stage position ``(x, y)``, or None if the source has none.
            Only the relative layout matters (stitching derives a grid from
            it), so the unit is irrelevant.
        size_t: Number of timepoints.
        size_z: Number of z-planes.
        size_c: Number of channels.
        size_y: Height in pixels.
        size_x: Width in pixels.
    """

    image_id: int
    index: int
    position: tuple[float, float] | None
    size_t: int
    size_z: int
    size_c: int
    size_y: int
    size_x: int


@dataclass(frozen=True)
class UnitInfo:
    """A processing unit (a well or an image) and its fields, in order.

    Attributes:
        key: The unit's key: the well position (``A1``) or the image id as
            a string. Metadata sheets, annotations and ``--well`` /
            ``--image`` name units by it.
        unit_id: The unit's id in its backend.
        fields: The unit's fields, in acquisition order.
        name: The unit's display name, if it differs from ``key`` (an
            image's name); see :attr:`label`.
    """

    key: str
    unit_id: int
    fields: tuple[FieldInfo, ...] = field(default_factory=tuple)
    name: str | None = None

    @property
    def label(self) -> str:
        """The unit's name in tables and figures (its ``name`` or ``key``)."""
        return self.key if self.name is None else self.name


@dataclass(frozen=True)
class RunKind:
    """What a run and its units are called in messages, sheets and tables.

    Attributes:
        run: The run's noun (``plate``, ``dataset``).
        unit: The unit's noun (``well``, ``image``).
        sheet_key: Sheet2's key column (``Well``, ``Image_ID``).
        run_id_column: The run id column of every table.
        unit_column: ``final_data``'s column with the unit's label.
        unit_id_column: ``final_data``'s column with the unit's id, or None
            when the per-row ``image_id`` already is the unit id.
        quality_unit_column: ``quality_ctr``'s column with the unit's label.
        final_key_column: ``final_data``'s column whose values (as strings)
            are unit keys; a ``--well`` / ``--image`` run replaces rows by it.
        quality_key_column: The same for ``quality_ctr``.
        one_row_sheet: A Sheet2 with one row and no ``sheet_key`` column
            applies to every unit.
    """

    run: str
    unit: str
    sheet_key: str
    run_id_column: str
    unit_column: str
    unit_id_column: str | None
    quality_unit_column: str
    final_key_column: str
    quality_key_column: str
    one_row_sheet: bool = False

    @property
    def title_columns(self) -> frozenset[str]:
        """The identity columns (not conditions) of this kind's tables."""
        cols = {
            "experiment",
            "image_id",
            self.run_id_column,
            self.unit_column,
            self.quality_unit_column,
        }
        if self.unit_id_column is not None:
            cols.add(self.unit_id_column)
        return frozenset(cols)


#: A Plate of Wells: the tables' columns as earlier versions wrote them.
PLATE = RunKind(
    run="plate",
    unit="well",
    sheet_key="Well",
    run_id_column="plate_id",
    unit_column="well",
    unit_id_column="well_id",
    quality_unit_column="position",
    final_key_column="well",
    quality_key_column="position",
)

#: A Dataset of Images: each image is a unit with one field (itself).
DATASET = RunKind(
    run="dataset",
    unit="image",
    sheet_key="Image_ID",
    run_id_column="dataset_id",
    unit_column="image_name",
    unit_id_column=None,
    quality_unit_column="image_name",
    final_key_column="image_id",
    quality_key_column="image_id",
    one_row_sheet=True,
)


@dataclass(frozen=True)
class RunInfo:
    """The run (a plate or a dataset).

    Attributes:
        run_id: The run's id (``plate_id`` / ``dataset_id`` in the tables).
        name: The run's name; ``experiment`` in the tables.
        kind: What the run and its units are.
    """

    run_id: int
    name: str
    kind: RunKind = PLATE


@dataclass(frozen=True)
class ImageMeta:
    """What the metadata checks need from a run's images (its first field).

    Attributes:
        size_c: Number of channels.
        pixel_size_x: Physical pixel width in micrometres, or None if unknown.
        pixel_size_y: Physical pixel height in micrometres, or None.
    """

    size_c: int
    pixel_size_x: float | None
    pixel_size_y: float | None


#: Where a table, figure or provenance record belongs: the run itself
#: (``None``) or one of its units.
Target = UnitInfo | None


@runtime_checkable
class Source(Protocol):
    """Read access to a run's images."""

    @property
    def run_id(self) -> int:
        """The run's id, known without a lookup (the run may not exist)."""
        ...

    def run_info(self) -> RunInfo:
        """The run being processed."""
        ...

    def units(self, keys: Collection[str] | None = None) -> list[UnitInfo]:
        """The run's units in backend order, optionally only ``keys``."""
        ...

    def read_field(
        self,
        field: FieldInfo,
        *,
        t: int | None = None,
        c: int | None = None,
        z_project: bool = False,
    ) -> npt.NDArray[Any]:
        """A field's pixels as a ``(T, Z, Y, X, C)`` array.

        Args:
            field: The field to read.
            t: Read only this timepoint (``T`` is then 1).
            c: Read only this channel (``C`` is then 1).
            z_project: Return the maximum-intensity projection over Z
                (``Z`` is then 1). A backend may cache the projection.
        """
        ...


@runtime_checkable
class Store(Protocol):
    """Write (and read back) everything a run produces."""

    # -- segmentation masks ------------------------------------------------

    def load_field_masks(self, field: FieldInfo) -> npt.NDArray[Any] | None:
        """A field's stored masks, or None if it has none.

        The array is ``(T, Z, Y, X, C)`` with C = 1 (nucleus) or 2 (nucleus,
        cell).
        """
        ...

    def save_field_masks(
        self,
        field: FieldInfo,
        n_mask: npt.NDArray[Any],
        c_mask: npt.NDArray[Any] | None,
        *,
        stitched: bool = False,
    ) -> None:
        """Store a field's masks (``(T, Y, X)``), replacing earlier ones.

        ``stitched`` marks tiles cut from a canvas-wide segmentation, kept
        apart from per-field masks.
        """
        ...

    def load_stitched_masks(
        self, unit: UnitInfo, fields: list[int]
    ) -> tuple[list[npt.NDArray[Any]], list[npt.NDArray[Any] | None]]:
        """The stored stitched tiles of ``unit``'s fields at ``fields``.

        ``fields`` are field indices; the tiles are ``(T, Y, X)`` nucleus and
        cell masks.

        Raises:
            KeyError: If any of the fields has no stored stitched mask.
        """
        ...

    def segmented_field_ids(self) -> set[int]:
        """Image ids of the fields that already have per-field masks."""
        ...

    def delete_masks(self, image_ids: Collection[int] | None = None) -> None:
        """Delete stored masks, only those of ``image_ids`` if given."""
        ...

    # -- flatfield ---------------------------------------------------------

    def load_flatfield(self) -> dict[str, npt.NDArray[Any]] | None:
        """The run's stored flatfield correction (channel → mask), or None."""
        ...

    def save_flatfield(
        self,
        masks: Mapping[str, npt.NDArray[Any]],
        check_figures: Mapping[str, Figure],
    ) -> None:
        """Store the flatfield correction and its per-channel check figures."""
        ...

    # -- tables and figures ------------------------------------------------

    def load_table(self, target: Target, name: str) -> pd.DataFrame | None:
        """The table stored as ``name`` (e.g. ``final_data.csv``), or None."""
        ...

    def save_table(
        self,
        target: Target,
        title: str,
        df: pd.DataFrame,
        cols: list[str] | None = None,
    ) -> None:
        """Store ``df`` as ``<title>.csv`` (columns ``cols`` if given)."""
        ...

    def save_figure(self, target: Target, title: str, fig: Figure) -> None:
        """Store ``fig`` as ``<title>.png``."""
        ...

    def delete_files(
        self,
        target: Target,
        *,
        names: Collection[str] | None = None,
        starts_with: str | None = None,
        ends_with: str | None = None,
    ) -> None:
        """Delete stored files whose name passes every given filter."""
        ...

    # -- provenance --------------------------------------------------------

    def read_provenance(self, target: Target) -> dict[str, str]:
        """The provenance record stored on ``target`` (empty if none)."""
        ...

    def write_provenance(
        self, targets: list[Target], record: Mapping[str, str]
    ) -> None:
        """Replace the provenance record on each of ``targets``."""
        ...


@runtime_checkable
class MetadataStore(Protocol):
    """Where a run's metadata lives: the sheet and the stored annotations.

    A run's metadata is a channel map (channel name -> index) on the run and
    a dict of conditions per unit. It arrives as a sheet (an Excel file with
    ``Sheet1``: channels, ``Sheet2``: one row per unit) that the first run
    turns into stored annotations; later runs read the annotations.
    """

    def run_info(self) -> RunInfo:
        """The run.

        Raises:
            KeyError: If the run does not exist.
        """
        ...

    def unit_keys(self) -> list[str]:
        """Keys of all of the run's units, in backend order."""
        ...

    def unit_names(self) -> dict[str, str]:
        """Each unit's display name by key, in backend order.

        A Dataset's image names locate its images for a sheet keyed by
        ``Acquisition`` / ``Position``; a plate's wells are named by their key.
        """
        ...

    def load_metadata_sheet(self) -> dict[str, pd.DataFrame] | None:
        """The attached metadata sheet (sheet name -> table), or None.

        Raises:
            ExcelParsingError: If more than one sheet is attached.
        """
        ...

    def delete_metadata_sheet(self) -> None:
        """Remove the attached metadata sheet."""
        ...

    def read_run_metadata(self) -> dict[str, str]:
        """The stored channel map (empty if none)."""
        ...

    def read_unit_metadata(self) -> dict[str, dict[str, Any]]:
        """Every unit's stored conditions, in backend order (empty if none)."""
        ...

    def write_run_metadata(self, channel_data: Mapping[str, str]) -> None:
        """Replace the stored channel map."""
        ...

    def write_unit_metadata(
        self, conditions: Mapping[str, Mapping[str, Any]]
    ) -> None:
        """Replace every unit's conditions; units not in ``conditions`` get none."""
        ...

    def first_image_meta(self) -> ImageMeta | None:
        """Channel count and pixel size of the first field (None: no images)."""
        ...


@runtime_checkable
class Backend(Source, Store, MetadataStore, Protocol):
    """Everything a run needs: its images, metadata and results store."""
