"""Module for handling file attachments loaded to the Omeroserver.

This module provides functions for retrieving, parsing, and attaching file attachments to OMERO objects.

It includes functions for parsing Excel and CSV files, attaching figures and tables to OMERO objects, and deleting file attachments.

Available functions:

- get_file_attachments(obj, extension): Retrieve file attachments with a specific extension from an OMERO object.
- get_file_attachment_by_name(obj, name): Retrieve the file attachment with an exact file name from an OMERO object.
- parse_excel_data(file_ann): Parse Excel data from a file attachment and return a dict of DataFrames.
- parse_csv_data(file_ann): Parse CSV data from a file attachment and return a DataFrame.
- attach_excel(conn, obj, dataframes, filename="metadata.xlsx"): Attach an Excel file with given dataframes to an OMERO object.
- delete_excel_attachment(conn, obj): Delete Excel file attachments from an OMERO object.
- delete_file_attachment(conn, obj, ends_with=None, *, starts_with=None, names=None): Delete file attachments from an OMERO object, optionally filtered by filename suffix, prefix or exact names.
- attach_figure(conn, fig, obj, title): Attach a matplotlib figure as a PNG file to an OMERO object.
- _save_figure(fig, path, tight_layout=True, resolution=300, transparent=False): Save a matplotlib figure to disk with specified options.
- attach_data(conn, df, obj, title, cols=None): Attach a DataFrame as a CSV file to an OMERO object.

"""

import os
import tempfile
from collections.abc import Collection
from typing import Optional

import pandas as pd
from loguru import logger
from matplotlib.figure import Figure
from omero.gateway import (
    BlitzGateway,
    BlitzObjectWrapper,
    FileAnnotationWrapper,
    OriginalFileWrapper,
)
from pandas import DataFrame


def get_file_attachments(
    obj: BlitzObjectWrapper,
    extension: str,
) -> Optional[list[FileAnnotationWrapper]]:
    """Retrieve FileAnnotationWrappers for files with a specific extension from an OMERO object.

    Args:
        obj: The OMERO object to search for attachments
        extension: File extension to match (e.g., '.xlsx', '.pdf'). Case-insensitive.

    Returns:
        List of matching FileAnnotationWrappers or None if no matches found

    """
    extension = extension.lower()

    matching_files = []
    for ann in obj.listAnnotations():
        if isinstance(ann, FileAnnotationWrapper):
            original_file = ann.getFile()
            file_name = original_file.getName()
            if file_name and file_name.lower().endswith(extension):
                matching_files.append(ann)

    return matching_files if matching_files else None


def get_file_attachment_by_name(
    obj: BlitzObjectWrapper, name: str
) -> FileAnnotationWrapper | None:
    """Retrieve the file attachment whose file name is exactly ``name``.

    Unlike :func:`get_file_attachments`, which matches suffixes (so
    ``alignment.csv`` also finds ``sample_alignment.csv``), the name must match
    in full, case-sensitively. If several attachments share the name, the most
    recently created one (highest annotation id) is returned.

    Args:
        obj: The OMERO object to search for attachments
        name: Exact file name, e.g. ``final_data.csv``

    Returns:
        The matching FileAnnotationWrapper, or None if there is none
    """
    matches = [
        ann
        for ann in obj.listAnnotations()
        if isinstance(ann, FileAnnotationWrapper)
        and ann.getFile().getName() == name
    ]
    return max(matches, key=lambda ann: ann.getId()) if matches else None


def parse_excel_data(
    file_ann: FileAnnotationWrapper,
) -> dict[str, DataFrame] | None:
    """Parse Excel data from a file attachment.

    Args:
        file_ann: FileAnnotationWrapper containing an Excel file

    Returns:
        dict[str, DataFrame]: Dictionary mapping sheet names to pandas DataFrames
        or None if no Excel file is found

    """
    original_file: OriginalFileWrapper = file_ann.getFile()
    try:
        with tempfile.NamedTemporaryFile(suffix=".xlsx", delete=False) as tmp:
            tmp_path = tmp.name
            for chunk in original_file.asFileObj():
                tmp.write(chunk)
            tmp.flush()
        logger.info("Parsing Excel Metadata File")
        return pd.read_excel(tmp_path, sheet_name=None)
    finally:
        if tmp_path:
            os.unlink(tmp_path)  # Delete the temporary file


def parse_csv_data(
    file_ann: FileAnnotationWrapper,
) -> pd.DataFrame | None:
    """Parse CSV data from a file attachment.

    Args:
        file_ann: FileAnnotationWrapper containing a CSV file

    Returns:
        pd.DataFrame: DataFrame containing the CSV data
        or None if no CSV file is found

    """
    original_file: OriginalFileWrapper = file_ann.getFile()
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            suffix=".csv", delete=False
        ) as file_on_disk:
            tmp_path = file_on_disk.name
            for chunk in original_file.asFileObj():
                file_on_disk.write(chunk)

        logger.info("Parsing CSV Metadata File")
        return pd.read_csv(tmp_path)
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)  # Delete the temporary file


def attach_excel(
    conn: BlitzGateway,
    obj: BlitzObjectWrapper,
    dataframes: dict[str, pd.DataFrame],
    filename: str = "metadata.xlsx",
) -> None:
    """Attach an Excel file with given dataframes to a plate.

    Args:
        conn: OMERO gateway connection
        obj: The OMERO object to attach the file to
        dataframes: Dictionary of sheet_name -> dataframe to write to Excel
        filename: Name of the Excel file to create

    Returns:
        The created file annotation object

    """
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_path = os.path.join(temp_dir, filename)

        # Write all dataframes to Excel file
        with pd.ExcelWriter(temp_path, engine="openpyxl") as writer:
            for sheet_name, df in dataframes.items():
                df.to_excel(writer, sheet_name=sheet_name, index=False)

        # Create and attach file annotation
        file_ann = conn.createFileAnnfromLocalFile(
            temp_path,
            mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )
        obj.linkAnnotation(file_ann)


def delete_excel_attachment(
    conn: BlitzGateway, obj: BlitzObjectWrapper
) -> None:
    """Delete the excel file attachments from the object.

    The object should be refreshed before listing the updated annotations.

    Args:
        conn: OMERO gateway connection
        obj: The OMERO object

    """
    delete_file_attachment(conn, obj, ".xlsx")


def _attachment_matches(
    name: str | None,
    ends_with: str | None,
    starts_with: str | None,
    names: Collection[str] | None,
) -> bool:
    """Whether an attachment's file name passes every given filter.

    With no filter at all, every attachment matches.
    """
    if ends_with is None and starts_with is None and names is None:
        return True
    if name is None:
        return False
    if names is not None and name not in names:
        return False
    if starts_with is not None and not name.startswith(starts_with):
        return False
    return ends_with is None or name.endswith(ends_with)


def delete_file_attachment(
    conn: BlitzGateway,
    obj: BlitzObjectWrapper,
    ends_with: str | None = None,
    *,
    starts_with: str | None = None,
    names: Collection[str] | None = None,
) -> None:
    """Delete file attachments from the object.

    The filters combine: an attachment is deleted only if its file name passes
    every filter that is given. With no filter, **every** file attachment on the
    object is deleted, including files written by other tools or users; prefer
    ``names`` to remove only the files a caller is about to replace.

    The object should be refreshed before listing the updated annotations.

    Args:
        conn: OMERO gateway connection
        obj: The OMERO object
        ends_with: Optional file-name suffix. Note that a suffix such as
            ``alignment.csv`` also matches ``sample_alignment.csv``.
        starts_with: Optional file-name prefix.
        names: Optional exact file names (case-sensitive).

    """
    file_annotations = [
        ann
        for ann in obj.listAnnotations()
        if isinstance(ann, FileAnnotationWrapper)
    ]

    for ann in file_annotations:
        if _attachment_matches(
            ann.getFile().getName(), ends_with, starts_with, names
        ):
            # Get the link first. Deleting an annotation/link can fail if it is
            # owned by another user or left orphaned by an interrupted run (the
            # server raises a delete GraphException). Such a leftover
            # intermediate file must never abort the caller, so log and skip it.
            links = list(ann.getParentLinks(obj.OMERO_CLASS))
            for link in links:
                try:
                    conn.deleteObject(link._obj)  # Delete the link
                except Exception as exc:  # noqa: BLE001
                    logger.warning(
                        f"Could not delete annotation link {link.getId()} "
                        f"on {obj.OMERO_CLASS} {obj.getId()} "
                        f"(likely owned by another user or orphaned); "
                        f"skipping: {exc}"
                    )
                    continue
            try:
                conn.deleteObject(ann._obj)  # Then delete the annotation
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    f"Could not delete file annotation {ann.getId()} "
                    f"on {obj.OMERO_CLASS} {obj.getId()}; skipping: {exc}"
                )


def attach_figure(
    conn: BlitzGateway, fig: Figure, obj: BlitzObjectWrapper, title: str
) -> None:
    """Load a matplotlib figure to OMERO.

    Args:
        conn: OMERO gateway connection
        fig: matplotlib figure
        obj: The OMERO object to attach the figure to
        title: Name of the figure

    """
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_path = os.path.join(temp_dir, f"{title}.png")
        _save_figure(
            fig,
            temp_path,
        )

        # Create and attach file annotation
        file_ann = conn.createFileAnnfromLocalFile(
            temp_path,
            mimetype="image/png",
        )
        obj.linkAnnotation(file_ann)


def _save_figure(
    fig: Figure,
    path: str,
    tight_layout: bool = True,
    resolution: float = 300,
    transparent: bool = False,
) -> None:
    """Coherent saving of matplotlib figures.

    Args:
        fig: Figure
        path: Path for saving (file extension defines the file type)
        tight_layout: option, default True
        resolution: option, default 300dpi
        transparent: option, default False

    """
    if tight_layout:
        fig.tight_layout()
    fig.savefig(path, dpi=resolution, transparent=transparent)


def attach_data(
    conn: BlitzGateway,
    df: pd.DataFrame,
    obj: BlitzObjectWrapper,
    title: str,
    cols: list[str] | None = None,
) -> None:
    """Load a table to OMERO.

    Args:
        conn: OMERO gateway connection
        df: Data table
        obj: The OMERO object to attach the table to
        title: Name of the table
        cols: Columns to use

    """
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_path = os.path.join(temp_dir, f"{title}.csv")
        df.to_csv(temp_path, columns=cols, index=False)

        # Create and attach file annotation
        file_ann = conn.createFileAnnfromLocalFile(
            temp_path,
            mimetype="text/csv",
        )
        obj.linkAnnotation(file_ann)
