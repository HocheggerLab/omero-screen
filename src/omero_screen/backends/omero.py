"""OMERO implementation of the pipeline's :class:`Source` and :class:`Store`.

Everything the pipeline reads from or writes to OMERO goes through
:class:`OmeroBackend`. The storage layout is exactly what earlier versions
wrote, so plates processed before this module existed keep working:

- the analysis Dataset of a plate (:class:`PlateDataset`) holds the masks
  (``<image_id>_segmentation``, ``<image_id>_stitched_segmentation``), the MIPs
  and the flatfield image ``<plate_id>_flatfield_masks`` with its
  ``<channel>_flatfield_check.pdf`` files;
- the source images carry map annotations pointing at their masks and MIPs;
- tables and figures are file attachments on the Plate or the Well;
- provenance is a map annotation (namespace ``omero-screen/provenance``);
- the metadata sheet is an ``.xlsx`` attachment on the Plate; once applied it
  becomes map annotations (namespace ``omero-screen/metadata``): the channel
  map on the Plate and each well's conditions on the Well.

:class:`OmeroDatasetBackend` runs a Dataset the same way: each Image is a unit
(and its own single field), the channel map and results go on the Dataset,
conditions and per-image files on the Image. Its analysis dataset
``<dataset name>_masks`` (with the flatfield image ``<dataset name>_flatfield``)
lives in a parallel project ``<project name>_omero-screen``, linked by the same
annotation on the Dataset.
"""

from __future__ import annotations

import os
import tempfile
from collections.abc import Collection, Iterator, Mapping
from functools import cached_property
from typing import Any

import numpy.typing as npt
import pandas as pd
from ezomero import get_image
from loguru import logger
from matplotlib.figure import Figure
from omero.gateway import (
    BlitzGateway,
    BlitzObjectWrapper,
    DatasetWrapper,
    ImageWrapper,
    MapAnnotationWrapper,
    PlateWrapper,
    WellWrapper,
)
from omero.rtypes import rlist, rlong
from omero.sys import ParametersI
from omero_utils.attachments import (
    attach_data,
    attach_figure,
    delete_excel_attachment,
    delete_file_attachment,
    get_file_attachment_by_name,
    get_file_attachments,
    parse_csv_data,
    parse_excel_data,
)
from omero_utils.images import (
    delete_masks,
    fetch_stitched_field_masks_trange,
    parse_mip,
    upload_masks,
)
from omero_utils.map_anns import (
    add_map_annotations,
    delete_map_annotations,
    parse_annotations,
)
from omero_utils.message import ExcelParsingError, MetadataValidationError

from omero_screen.backends.base import (
    DATASET,
    PLATE,
    FieldInfo,
    ImageMeta,
    RunInfo,
    RunKind,
    Target,
    UnitInfo,
)
from omero_screen.constants import OmeroScreenNS

#: Map-annotation key on a source image naming its stitched mask image.
STITCHED_MASK_ANNOTATION_KEY = "Stitched_Segmentation_Mask"
PER_FIELD_SUFFIX = "_segmentation"
STITCHED_SUFFIX = "_stitched_segmentation"


def flatfield_image_name(plate_id: int) -> str:
    """Name of the plate's flatfield image in its analysis Dataset."""
    return f"{plate_id}_flatfield_masks"


class OmeroBackend:
    """Source, Store and MetadataStore (a :class:`Backend`) for one plate.

    Args:
        conn: An open OMERO connection.
        plate_id: The plate to process.
    """

    #: What the run and its units are.
    kind: RunKind = PLATE
    #: The run's OMERO type.
    object_type = "Plate"

    def __init__(self, conn: BlitzGateway, plate_id: int) -> None:
        """Bind the backend to a plate; nothing is read until needed."""
        self.conn = conn
        self.plate_id = plate_id
        self._wells: dict[str, WellWrapper] | None = None
        self._dataset_index: dict[str, list[int]] | None = None

    # ------------------------------------------------------------------
    # OMERO objects
    # ------------------------------------------------------------------

    def plate(self) -> PlateWrapper:
        """The plate, fetched fresh (annotations may have changed)."""
        return self.conn.getObject("Plate", self.plate_id)

    def _run_object(self) -> BlitzObjectWrapper:
        """The run's OMERO object, fetched fresh."""
        return self.conn.getObject(self.object_type, self.plate_id)

    def _flatfield_name(self) -> str:
        """Name of the run's flatfield image in its analysis Dataset."""
        return flatfield_image_name(self.plate_id)

    @cached_property
    def dataset_id(self) -> int:
        """The run's analysis Dataset, created on first use."""
        from omero_screen.plate_dataset import PlateDataset

        return PlateDataset(
            self.conn, self.plate_id, self.object_type
        ).dataset_id

    def well(self, key: str) -> WellWrapper:
        """The well at position ``key`` (e.g. ``A1``)."""
        if self._wells is None:
            self._wells = {
                w.getWellPos(): w for w in self.plate().listChildren()
            }
        return self._wells[key]

    def _unit_object(self, key: str) -> BlitzObjectWrapper:
        """The unit's OMERO object (here the Well)."""
        return self.well(key)

    def _target(self, target: Target) -> BlitzObjectWrapper:
        if target is None:
            return self._run_object()
        return self._unit_object(target.key)

    # ------------------------------------------------------------------
    # Source
    # ------------------------------------------------------------------

    @property
    def run_id(self) -> int:
        """The plate id."""
        return self.plate_id

    def run_info(self) -> RunInfo:
        """The run's id and name (the ``experiment`` column) and kind.

        Raises:
            KeyError: If the run does not exist.
        """
        run = self._run_object()
        if run is None:
            raise KeyError(f"{self.object_type} {self.plate_id} not found")
        return RunInfo(
            run_id=self.plate_id, name=run.getName(), kind=self.kind
        )

    def units(self, keys: Collection[str] | None = None) -> list[UnitInfo]:
        """The plate's wells in OMERO's order, each with its fields."""
        wells = list(self.plate().listChildren())
        self._wells = {w.getWellPos(): w for w in wells}
        if keys is not None:
            wanted = set(keys)
            wells = [w for w in wells if w.getWellPos() in wanted]
        samples = {w.getWellPos(): list(w.listChildren()) for w in wells}
        sizes = self._image_sizes(
            [s.getImage().getId() for ss in samples.values() for s in ss]
        )
        units = []
        for w in wells:
            fields = []
            for i, sample in enumerate(samples[w.getWellPos()]):
                image_id = int(sample.getImage().getId())
                fields.append(
                    FieldInfo(
                        image_id=image_id,
                        index=i,
                        position=_stage_position(sample),
                        **sizes[image_id],
                    )
                )
            units.append(
                UnitInfo(
                    key=w.getWellPos(),
                    unit_id=int(w.getId()),
                    fields=tuple(fields),
                )
            )
        return units

    def _image_sizes(self, image_ids: list[int]) -> dict[int, dict[str, int]]:
        """Sizes of many images in one query (instead of one per image)."""
        if not image_ids:
            return {}
        params = ParametersI()
        params.add("ids", rlist([rlong(i) for i in image_ids]))
        rows = self.conn.getQueryService().projection(
            "select p.image.id, p.sizeT, p.sizeZ, p.sizeC, p.sizeY, p.sizeX "
            "from Pixels p where p.image.id in (:ids)",
            params,
            self.conn.SERVICE_OPTS,
        )
        keys = ("size_t", "size_z", "size_c", "size_y", "size_x")
        return {
            int(row[0].val): {
                k: int(v.val) for k, v in zip(keys, row[1:], strict=True)
            }
            for row in rows
        }

    def read_field(
        self,
        field: FieldInfo,
        *,
        t: int | None = None,
        c: int | None = None,
        z_project: bool = False,
    ) -> npt.NDArray[Any]:
        """A field's pixels, ``(T, Z, Y, X, C)``.

        ``z_project`` on a Z-stack returns the stored MIP, creating it in the
        analysis Dataset the first time (as earlier versions did).
        """
        if z_project and field.size_z > 1:
            mip = parse_mip(self.conn, field.image_id, self.dataset_id)
            if t is not None:
                mip = mip[t : t + 1]
            return mip if c is None else mip[..., c : c + 1]
        if t is None and c is None:
            _, array = get_image(self.conn, field.image_id)
            return array
        # start_coords / axis_lengths are XYZCT; the array is TZYXC.
        _, array = get_image(
            self.conn,
            field.image_id,
            start_coords=(0, 0, 0, c or 0, t or 0),
            axis_lengths=(
                field.size_x,
                field.size_y,
                field.size_z,
                field.size_c if c is None else 1,
                field.size_t if t is None else 1,
            ),
        )
        return array

    # ------------------------------------------------------------------
    # Store: masks
    # ------------------------------------------------------------------

    def _dataset_images(self) -> dict[str, list[int]]:
        """Image ids in the analysis Dataset by name, listed once.

        Every mask lookup used to list the whole Dataset again; the index is
        rebuilt only after the Dataset changes.
        """
        if self._dataset_index is None:
            index: dict[str, list[int]] = {}
            dataset = self.conn.getObject("Dataset", self.dataset_id)
            for image in dataset.listChildren():
                index.setdefault(image.getName(), []).append(
                    int(image.getId())
                )
            self._dataset_index = index
        return self._dataset_index

    def _dataset_changed(self) -> None:
        self._dataset_index = None

    def load_field_masks(self, field: FieldInfo) -> npt.NDArray[Any] | None:
        """The per-field masks ``<image_id>_segmentation``, if stored.

        Older runs could leave several masks with the same name; the most
        recent (highest id) is the one the source image points at.
        """
        name = f"{field.image_id}{PER_FIELD_SUFFIX}"
        matches = self._dataset_images().get(name, [])
        if not matches:
            return None
        mask_id = max(matches)
        if len(matches) > 1:
            logger.warning(
                f"{len(matches):d} masks named {name!r} ({sorted(matches)}); "
                f"reusing the most recent ({mask_id:d}). Re-run with --delete "
                "to clear the duplicates."
            )
        logger.info(f"Segmentation masks found for image {mask_id}")
        _, masks = get_image(self.conn, mask_id)
        return masks

    def save_field_masks(
        self,
        field: FieldInfo,
        n_mask: npt.NDArray[Any],
        c_mask: npt.NDArray[Any] | None,
        *,
        stitched: bool = False,
    ) -> None:
        """Upload masks to the analysis Dataset and link the source image."""
        image = self.conn.getObject("Image", field.image_id)
        if stitched:
            upload_masks(
                self.conn,
                self.dataset_id,
                image,
                n_mask,
                c_mask,
                name_suffix=STITCHED_SUFFIX,
                annotation_key=STITCHED_MASK_ANNOTATION_KEY,
            )
        else:
            upload_masks(self.conn, self.dataset_id, image, n_mask, c_mask)
        self._dataset_changed()

    def load_stitched_masks(
        self, unit: UnitInfo, fields: list[int]
    ) -> tuple[list[npt.NDArray[Any]], list[npt.NDArray[Any] | None]]:
        """Stitched tiles via the annotation on each source image."""
        source_ids, mask_ids = [], []
        for n in fields:
            field_id = unit.fields[n].image_id
            image = self.conn.getObject("Image", field_id)
            anns = parse_annotations(image, ns=OmeroScreenNS.METADATA)
            if STITCHED_MASK_ANNOTATION_KEY not in anns:
                raise KeyError(
                    f"Field image {field_id} has no "
                    f"{STITCHED_MASK_ANNOTATION_KEY!r} annotation. "
                    f"Was this well processed in stitched mode?"
                )
            source_ids.append(field_id)
            mask_ids.append(int(anns[STITCHED_MASK_ANNOTATION_KEY]))
        return fetch_stitched_field_masks_trange(
            self.conn, mask_ids, source_ids=source_ids
        )

    def segmented_field_ids(self) -> set[int]:
        """Ids of source images with a per-field mask in the Dataset."""
        ids = set()
        for name in self._dataset_images():
            stem = name.removesuffix(PER_FIELD_SUFFIX)
            if stem != name and stem.isdigit():
                ids.add(int(stem))
        return ids

    def delete_masks(self, image_ids: Collection[int] | None = None) -> None:
        """Delete per-field and stitched masks (of ``image_ids`` if given)."""
        delete_masks(self.conn, self.dataset_id, image_ids=image_ids)
        self._dataset_changed()

    # ------------------------------------------------------------------
    # Store: flatfield
    # ------------------------------------------------------------------

    def load_flatfield(self) -> dict[str, npt.NDArray[Any]] | None:
        """The flatfield image from the analysis Dataset, if there is one."""
        name = self._flatfield_name()
        ids = self._dataset_images().get(name)
        if not ids:
            return None
        logger.info(f"Image {name} already exists in the dataset.")
        image = self.conn.getObject("Image", ids[0])
        pixels = image.getPrimaryPixels()
        masks: dict[str, npt.NDArray[Any]] = {}
        for ann in image.listAnnotations(ns=OmeroScreenNS.METADATA):
            if not isinstance(ann, MapAnnotationWrapper):
                continue
            for key, value in ann.getValue():
                if key.startswith("channel"):
                    channel_num = int(key.split("_")[-1])
                    masks[value] = pixels.getPlane(0, channel_num, 0)
        return masks

    def save_flatfield(
        self,
        masks: Mapping[str, npt.NDArray[Any]],
        check_figures: Mapping[str, Figure],
    ) -> None:
        """Upload the flatfield image and its check PDFs to the Dataset."""
        dataset = self.conn.getObject("Dataset", self.dataset_id)
        for channel, fig in check_figures.items():
            with tempfile.TemporaryDirectory() as temp_dir:
                path = os.path.join(temp_dir, f"{channel}_flatfield_check.pdf")
                fig.savefig(path, format="pdf")
                file_ann = self.conn.createFileAnnfromLocalFile(
                    path, mimetype="image/pdf"
                )
                dataset.linkAnnotation(file_ann)

        name = self._flatfield_name()
        upload_images(self.conn, dataset, name, dict(masks))
        logger.info(f"Uploaded {name} to dataset {dataset.getName()}")
        self._dataset_changed()

    # ------------------------------------------------------------------
    # Store: tables, figures, provenance
    # ------------------------------------------------------------------

    def load_table(self, target: Target, name: str) -> pd.DataFrame | None:
        """The attachment named exactly ``name``, parsed as CSV."""
        ann = get_file_attachment_by_name(self._target(target), name)
        return None if ann is None else parse_csv_data(ann)

    def save_table(
        self,
        target: Target,
        title: str,
        df: pd.DataFrame,
        cols: list[str] | None = None,
    ) -> None:
        """Attach ``df`` as ``<title>.csv``."""
        attach_data(self.conn, df, self._target(target), title, cols=cols)

    def save_figure(self, target: Target, title: str, fig: Figure) -> None:
        """Attach ``fig`` as ``<title>.png``."""
        attach_figure(self.conn, fig, self._target(target), title)

    def delete_files(
        self,
        target: Target,
        *,
        names: Collection[str] | None = None,
        starts_with: str | None = None,
        ends_with: str | None = None,
    ) -> None:
        """Delete file attachments passing every given filter."""
        delete_file_attachment(
            self.conn,
            self._target(target),
            ends_with,
            starts_with=starts_with,
            names=names,
        )

    def read_provenance(self, target: Target) -> dict[str, str]:
        """The provenance map annotation on the plate or a well."""
        return parse_annotations(
            self._target(target), ns=OmeroScreenNS.PROVENANCE
        )

    def write_provenance(
        self, targets: list[Target], record: Mapping[str, str]
    ) -> None:
        """Replace the provenance map annotation on each target."""
        for target in targets:
            obj = self._target(target)
            delete_map_annotations(self.conn, obj, ns=OmeroScreenNS.PROVENANCE)
            add_map_annotations(
                self.conn, obj, dict(record), ns=OmeroScreenNS.PROVENANCE
            )

    # ------------------------------------------------------------------
    # MetadataStore
    # ------------------------------------------------------------------

    def unit_keys(self) -> list[str]:
        """The plate's well positions, in OMERO's order."""
        return [w.getWellPos() for w in self.plate().listChildren()]

    def unit_names(self) -> dict[str, str]:
        """The plate's wells, named by their position."""
        return {key: key for key in self.unit_keys()}

    def load_metadata_sheet(self) -> dict[str, pd.DataFrame] | None:
        """The Excel file attached to the run, parsed, or None."""
        files = get_file_attachments(self._run_object(), ".xlsx")
        if not files:
            return None
        if len(files) > 1:
            raise ExcelParsingError(
                f"Multiple Excel files found on {self.kind.run}", logger
            )
        return parse_excel_data(files[0])

    def delete_metadata_sheet(self) -> None:
        """Delete the run's Excel attachments."""
        delete_excel_attachment(self.conn, self._run_object())

    def read_run_metadata(self) -> dict[str, str]:
        """The channel map annotation on the run."""
        return parse_annotations(self._run_object(), ns=OmeroScreenNS.METADATA)

    def read_unit_metadata(self) -> dict[str, dict[str, Any]]:
        """Each well's condition annotations, by position."""
        return {
            w.getWellPos(): parse_annotations(w, ns=OmeroScreenNS.METADATA)
            for w in self.plate().listChildren()
        }

    def write_run_metadata(self, channel_data: Mapping[str, str]) -> None:
        """Replace the run's metadata annotation with ``channel_data``."""
        plate = self._run_object()
        delete_map_annotations(self.conn, plate, ns=OmeroScreenNS.METADATA)
        add_map_annotations(
            self.conn, plate, dict(channel_data), ns=OmeroScreenNS.METADATA
        )

    def write_unit_metadata(
        self, conditions: Mapping[str, Mapping[str, Any]]
    ) -> None:
        """Replace every well's metadata annotation; unlisted wells get none."""
        for well in self.plate().listChildren():
            delete_map_annotations(self.conn, well, ns=OmeroScreenNS.METADATA)
            if (well_conditions := conditions.get(well.getWellPos())) is None:
                logger.debug(
                    f"Well {well.getWellPos()} not in metadata (may be "
                    "marked as Empty), skipping annotation."
                )
                continue
            add_map_annotations(
                self.conn,
                well,
                dict(well_conditions),
                ns=OmeroScreenNS.METADATA,
            )

    def first_image_meta(self) -> ImageMeta | None:
        """Channels and pixel size of the first well's first image."""
        well = next(self.plate().listChildren(), None)
        sample = next(well.listChildren(), None) if well else None
        image = sample.getImage() if sample else None
        if image is None:
            return None
        pixels = image.getPrimaryPixels()
        return ImageMeta(
            size_c=int(image.getSizeC()),
            pixel_size_x=_length(pixels.getPhysicalSizeX()),
            pixel_size_y=_length(pixels.getPhysicalSizeY()),
        )


#: Keys of the single-key map annotations (namespace ``omero-screen/metadata``)
#: that point a source image at its masks and MIP. An Image's conditions live
#: in the same namespace, so they are read and replaced around these.
IMAGE_POINTER_KEYS = frozenset(
    {"Segmentation_Mask", STITCHED_MASK_ANNOTATION_KEY, "MIP"}
)


class OmeroDatasetBackend(OmeroBackend):
    """Source, Store and MetadataStore (a :class:`Backend`) for one Dataset.

    Each Image of the Dataset is a unit, keyed by its id (as a string), with
    itself as its only field; images are in id order. The channel map, the
    metadata sheet and the results are on the Dataset; an image's conditions,
    per-image tables and figures on the Image. Masks, MIPs and the flatfield
    go to the analysis dataset ``<dataset name>_masks`` in the parallel
    project ``<project name>_omero-screen`` (see :class:`PlateDataset`).

    Args:
        conn: An open OMERO connection.
        dataset_id: The Dataset to process.
    """

    kind: RunKind = DATASET
    object_type = "Dataset"

    def __init__(self, conn: BlitzGateway, dataset_id: int) -> None:
        """Bind the backend to a Dataset; nothing is read until needed."""
        super().__init__(conn, dataset_id)
        self._images: dict[str, ImageWrapper] | None = None

    def images(self) -> dict[str, ImageWrapper]:
        """The Dataset's images by key (image id as a string), in id order."""
        children = sorted(
            self._run_object().listChildren(), key=lambda i: int(i.getId())
        )
        self._images = {str(i.getId()): i for i in children}
        return self._images

    def _unit_object(self, key: str) -> BlitzObjectWrapper:
        """The image ``key`` (fetched fresh: its annotations change)."""
        if self._images is None or key not in self._images:
            self.images()
        assert self._images is not None
        if key not in self._images:
            raise KeyError(f"Image {key} is not in dataset {self.plate_id}")
        return self.conn.getObject("Image", int(key))

    def units(self, keys: Collection[str] | None = None) -> list[UnitInfo]:
        """The Dataset's images, each a unit with itself as its field."""
        images = self.images()
        if keys is not None:
            wanted = set(keys)
            images = {k: v for k, v in images.items() if k in wanted}
        sizes = self._image_sizes([int(k) for k in images])
        return [
            UnitInfo(
                key=key,
                unit_id=int(key),
                name=image.getName(),
                fields=(
                    FieldInfo(
                        image_id=int(key),
                        index=0,
                        position=None,
                        **sizes[int(key)],
                    ),
                ),
            )
            for key, image in images.items()
        ]

    def unit_keys(self) -> list[str]:
        """The Dataset's image ids (as strings), in id order."""
        return list(self.images())

    def unit_names(self) -> dict[str, str]:
        """The Dataset's image names by image id, in id order."""
        return {key: image.getName() for key, image in self.images().items()}

    def read_unit_metadata(self) -> dict[str, dict[str, Any]]:
        """Each image's conditions (its metadata annotations but the pointers)."""
        return {
            key: _conditions(image) for key, image in self.images().items()
        }

    def write_unit_metadata(
        self, conditions: Mapping[str, Mapping[str, Any]]
    ) -> None:
        """Replace every image's conditions; unlisted images get none.

        The annotations pointing at the image's masks and MIP are kept.
        """
        if (
            reserved := {k for c in conditions.values() for k in c}
            & IMAGE_POINTER_KEYS
        ):
            raise MetadataValidationError(
                f"Condition names reserved for mask links: "
                f"{', '.join(sorted(reserved))}",
                logger,
            )
        for key, image in self.images().items():
            for ann in _condition_annotations(image):
                self.conn.deleteObject(ann._obj)
            if (image_conditions := conditions.get(key)) is None:
                logger.debug(
                    f"Image {key} not in metadata (may be marked as "
                    "Empty), skipping annotation."
                )
                continue
            add_map_annotations(
                self.conn,
                image,
                dict(image_conditions),
                ns=OmeroScreenNS.METADATA,
            )

    def _flatfield_name(self) -> str:
        """``<dataset name>_flatfield``, named after the source Dataset."""
        return f"{self._run_object().getName()}_flatfield"

    def first_image_meta(self) -> ImageMeta | None:
        """Channels and pixel size of the images, which must all agree.

        Raises:
            MetadataValidationError: If the images differ in channel count or
                pixel size, or an image belongs to a plate (run the plate).
        """
        ids = [int(k) for k in self.images()]
        if not ids:
            return None
        params = ParametersI()
        params.add("ids", rlist([rlong(i) for i in ids]))
        query = self.conn.getQueryService()
        rows = query.projection(
            "select p.image.id, p.sizeC, p.physicalSizeX.value, "
            "p.physicalSizeY.value from Pixels p where p.image.id in (:ids)",
            params,
            self.conn.SERVICE_OPTS,
        )
        metas = {
            int(row[0].val): ImageMeta(
                size_c=int(row[1].val),
                pixel_size_x=None if row[2] is None else float(row[2].val),
                pixel_size_y=None if row[3] is None else float(row[3].val),
            )
            for row in rows
        }
        in_plates = query.projection(
            "select ws.image.id from WellSample ws where ws.image.id in (:ids)",
            params,
            self.conn.SERVICE_OPTS,
        )
        if in_plates:
            plate_images = sorted({int(r[0].val) for r in in_plates})
            raise MetadataValidationError(
                f"Images of dataset {self.plate_id} belong to a plate: "
                f"{', '.join(map(str, plate_images))}. Run the plate "
                "(with --well) instead.",
                logger,
            )
        check_uniform_images(metas, self.plate_id)
        return metas[ids[0]]


def check_uniform_images(metas: Mapping[int, ImageMeta], run_id: int) -> None:
    """Check that every image has the first image's channels and pixel size.

    Pixel sizes are compared to 0.001 µm.

    Raises:
        MetadataValidationError: Listing the images that differ.
    """
    if not metas:
        return

    def signature(meta: ImageMeta) -> tuple[int, float | None, float | None]:
        return (
            meta.size_c,
            None if meta.pixel_size_x is None else round(meta.pixel_size_x, 3),
            None if meta.pixel_size_y is None else round(meta.pixel_size_y, 3),
        )

    first_id = min(metas)
    expected = signature(metas[first_id])
    if odd := sorted(i for i, m in metas.items() if signature(m) != expected):
        details = ", ".join(
            f"{i} (C={metas[i].size_c}, pixel size "
            f"{signature(metas[i])[1]} x {signature(metas[i])[2]})"
            for i in odd
        )
        raise MetadataValidationError(
            f"The images of dataset {run_id} must have the same channels and "
            f"pixel size as image {first_id} (C={expected[0]}, pixel size "
            f"{expected[1]} x {expected[2]}); these differ: {details}",
            logger,
        )


def _condition_annotations(image: Any) -> list[MapAnnotationWrapper]:
    """The image's metadata map annotations that are not mask/MIP pointers."""
    return [
        ann
        for ann in image.listAnnotations(ns=OmeroScreenNS.METADATA)
        if isinstance(ann, MapAnnotationWrapper)
        and not {k for k, _ in ann.getValue()} & IMAGE_POINTER_KEYS
    ]


def _conditions(image: Any) -> dict[str, Any]:
    """An image's conditions, from its non-pointer metadata annotations."""
    conditions: dict[str, Any] = {}
    for ann in _condition_annotations(image):
        conditions.update(dict(ann.getValue()))
    return conditions


def upload_images(
    conn: BlitzGateway,
    dataset: DatasetWrapper,
    image_name: str,
    image_dict: dict[str, npt.NDArray[Any]],
) -> None:
    """Upload channel planes as one image, channel names in a map annotation.

    The flatfield image format: one plane per channel (Z = T = 1), and keys
    ``channel_<i>`` naming each channel in namespace ``omero-screen/metadata``.
    """
    planes = list(image_dict.values())

    def plane_gen() -> Iterator[npt.NDArray[Any]]:
        yield from planes

    image = conn.createImageFromNumpySeq(
        plane_gen(), image_name, 1, len(planes), 1, dataset=dataset
    )
    logger.info(f"Created image with ID: {image.getId()}")
    add_map_annotations(
        conn,
        image,
        {f"channel_{i}": name for i, name in enumerate(image_dict)},
        ns=OmeroScreenNS.METADATA,
    )


def _stage_position(sample: Any) -> tuple[float, float] | None:
    """A WellSample's stage position, or None if it has none."""
    px, py = sample.getPosX(), sample.getPosY()
    if px is None or py is None:
        return None
    return float(px.getValue()), float(py.getValue())


def _length(value: Any) -> float | None:
    """An OMERO length's value (micrometres for pixel sizes), or None."""
    return None if value is None else float(value.getValue())


__all__ = [
    "IMAGE_POINTER_KEYS",
    "OmeroBackend",
    "OmeroDatasetBackend",
    "check_uniform_images",
    "flatfield_image_name",
    "upload_images",
]
