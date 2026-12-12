"""An in-memory :class:`Source` and :class:`Store` for unit tests.

Pixels, masks, tables, figures and provenance live in dicts, so tests can
run the pipeline's I/O-facing code without OMERO and inspect what it wrote.
It is also the proof that the pipeline needs nothing beyond the contract in
:mod:`omero_screen.backends.base`.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
from matplotlib.figure import Figure

from omero_screen.backends.base import (
    FieldInfo,
    ImageMeta,
    RunInfo,
    Target,
    UnitInfo,
)


def make_field(
    image_id: int,
    index: int = 0,
    position: tuple[float, float] | None = (0.0, 0.0),
    shape: tuple[int, int, int, int, int] = (1, 1, 64, 64, 2),
) -> FieldInfo:
    """A FieldInfo for an array of ``shape`` (T, Z, Y, X, C)."""
    t, z, y, x, c = shape
    return FieldInfo(
        image_id=image_id,
        index=index,
        position=position,
        size_t=t,
        size_z=z,
        size_c=c,
        size_y=y,
        size_x=x,
    )


class MemoryBackend:
    """Source, Store and MetadataStore backed by dicts.

    Args:
        units: The run's units, in order.
        pixels: Image id -> ``(T, Z, Y, X, C)`` array.
        run: The run (id and name).
        missing: The run does not exist (``run_info`` raises KeyError).
    """

    def __init__(
        self,
        units: list[UnitInfo] | None = None,
        pixels: Mapping[int, npt.NDArray[Any]] | None = None,
        run: RunInfo | None = None,
        missing: bool = False,
    ) -> None:
        """Create an empty store over the given units and pixels."""
        self._units = list(units or [])
        self.pixels: dict[int, npt.NDArray[Any]] = dict(pixels or {})
        self.run = run or RunInfo(run_id=1, name="plate")
        self.field_masks: dict[int, npt.NDArray[Any]] = {}
        self.stitched_masks: dict[
            int, tuple[npt.NDArray[Any], npt.NDArray[Any] | None]
        ] = {}
        self.flatfield: dict[str, npt.NDArray[Any]] | None = None
        self.flatfield_figures: dict[str, Figure] = {}
        self.files: dict[str | None, dict[str, Any]] = {}
        self.provenance: dict[str | None, dict[str, str]] = {}
        self.reads: list[tuple[int, int | None, int | None, bool]] = []
        self.missing = missing
        # metadata: the attached sheet, the stored annotations, image meta
        self.sheet: dict[str, pd.DataFrame] | None = None
        self.run_metadata: dict[str, str] = {}
        self.unit_metadata: dict[str, dict[str, Any]] = {}
        self.image_meta: ImageMeta | None = ImageMeta(3, 1.2, 1.2)

    # -- Source ------------------------------------------------------------

    @property
    def run_id(self) -> int:
        return self.run.run_id

    def run_info(self) -> RunInfo:
        if self.missing:
            raise KeyError(self.run.run_id)
        return self.run

    def units(self, keys: Collection[str] | None = None) -> list[UnitInfo]:
        if keys is None:
            return list(self._units)
        wanted = set(keys)
        return [u for u in self._units if u.key in wanted]

    def read_field(
        self,
        field: FieldInfo,
        *,
        t: int | None = None,
        c: int | None = None,
        z_project: bool = False,
    ) -> npt.NDArray[Any]:
        self.reads.append((field.image_id, t, c, z_project))
        array = self.pixels[field.image_id]
        if z_project and array.shape[1] > 1:
            array = array.max(axis=1, keepdims=True)
        if t is not None:
            array = array[t : t + 1]
        if c is not None:
            array = array[..., c : c + 1]
        return array

    # -- Store: masks --------------------------------------------------------

    def load_field_masks(self, field: FieldInfo) -> npt.NDArray[Any] | None:
        return self.field_masks.get(field.image_id)

    def save_field_masks(
        self,
        field: FieldInfo,
        n_mask: npt.NDArray[Any],
        c_mask: npt.NDArray[Any] | None,
        *,
        stitched: bool = False,
    ) -> None:
        if stitched:
            self.stitched_masks[field.image_id] = (n_mask, c_mask)
            return
        planes = [n_mask] if c_mask is None else [n_mask, c_mask]
        # (T, Y, X) per mask -> (T, 1, Y, X, C), as a backend returns it
        self.field_masks[field.image_id] = np.stack(planes, axis=-1)[
            :, np.newaxis
        ]

    def load_stitched_masks(
        self, unit: UnitInfo, fields: list[int]
    ) -> tuple[list[npt.NDArray[Any]], list[npt.NDArray[Any] | None]]:
        nuclei, cells = [], []
        for n in fields:
            image_id = unit.fields[n].image_id
            if image_id not in self.stitched_masks:
                raise KeyError(f"Field image {image_id} has no stitched mask")
            n_mask, c_mask = self.stitched_masks[image_id]
            nuclei.append(n_mask)
            cells.append(c_mask)
        return nuclei, cells

    def segmented_field_ids(self) -> set[int]:
        return set(self.field_masks)

    def delete_masks(self, image_ids: Collection[int] | None = None) -> None:
        for masks in (self.field_masks, self.stitched_masks):
            for image_id in list(masks):
                if image_ids is None or image_id in image_ids:
                    del masks[image_id]

    # -- Store: flatfield ----------------------------------------------------

    def load_flatfield(self) -> dict[str, npt.NDArray[Any]] | None:
        return self.flatfield

    def save_flatfield(
        self,
        masks: Mapping[str, npt.NDArray[Any]],
        check_figures: Mapping[str, Figure],
    ) -> None:
        self.flatfield = dict(masks)
        self.flatfield_figures = dict(check_figures)

    # -- Store: tables, figures, provenance ------------------------------------

    def _files(self, target: Target) -> dict[str, Any]:
        return self.files.setdefault(None if target is None else target.key, {})

    def names(self, target: Target = None) -> set[str]:
        """The file names stored on ``target`` (test helper)."""
        return set(self._files(target))

    def load_table(self, target: Target, name: str) -> pd.DataFrame | None:
        value = self._files(target).get(name)
        return value if isinstance(value, pd.DataFrame) else None

    def save_table(
        self,
        target: Target,
        title: str,
        df: pd.DataFrame,
        cols: list[str] | None = None,
    ) -> None:
        self._files(target)[f"{title}.csv"] = df if cols is None else df[cols]

    def save_figure(self, target: Target, title: str, fig: Figure) -> None:
        self._files(target)[f"{title}.png"] = fig

    def delete_files(
        self,
        target: Target,
        *,
        names: Collection[str] | None = None,
        starts_with: str | None = None,
        ends_with: str | None = None,
    ) -> None:
        files = self._files(target)
        for name in list(files):
            if names is not None and name not in names:
                continue
            if starts_with is not None and not name.startswith(starts_with):
                continue
            if ends_with is not None and not name.endswith(ends_with):
                continue
            del files[name]

    def read_provenance(self, target: Target) -> dict[str, str]:
        return dict(
            self.provenance.get(None if target is None else target.key, {})
        )

    def write_provenance(
        self, targets: list[Target], record: Mapping[str, str]
    ) -> None:
        for target in targets:
            key = None if target is None else target.key
            self.provenance[key] = dict(record)

    # -- MetadataStore -------------------------------------------------------

    def unit_keys(self) -> list[str]:
        return [u.key for u in self._units]

    def unit_names(self) -> dict[str, str]:
        return {u.key: u.name or u.key for u in self._units}

    def load_metadata_sheet(self) -> dict[str, pd.DataFrame] | None:
        return self.sheet

    def delete_metadata_sheet(self) -> None:
        self.sheet = None

    def read_run_metadata(self) -> dict[str, str]:
        return dict(self.run_metadata)

    def read_unit_metadata(self) -> dict[str, dict[str, Any]]:
        return {
            u.key: dict(self.unit_metadata.get(u.key, {}))
            for u in self._units
        }

    def write_run_metadata(self, channel_data: Mapping[str, str]) -> None:
        self.run_metadata = dict(channel_data)

    def write_unit_metadata(
        self, conditions: Mapping[str, Mapping[str, Any]]
    ) -> None:
        self.unit_metadata = {
            u.key: dict(conditions[u.key])
            for u in self._units
            if u.key in conditions
        }

    def first_image_meta(self) -> ImageMeta | None:
        if not self._units or not self._units[0].fields:
            return None
        return self.image_meta


def make_units(*keys: str) -> list[UnitInfo]:
    """Units ``keys`` with one field each (image ids 100, 101, ...)."""
    return [
        UnitInfo(key, i, (make_field(100 + i),)) for i, key in enumerate(keys)
    ]


__all__ = ["MemoryBackend", "make_field", "make_units"]
