"""Build a run's result tables from DataFrames, without touching OMERO.

The pipeline writes three tables per run: ``final_data`` (one row per cell),
``final_data_cc`` (with cell-cycle phases, when there is an EdU channel) and
``quality_ctr`` (one row per image and channel). This module turns a run's new
rows, and optionally the previous tables, into those three tables:

- A full run: the new rows are the tables.
- A ``--well`` run: the re-run wells' old rows are dropped and the new rows
  appended, so re-running a well never duplicates it and the other wells are
  kept as they are.

``final_data_cc`` is always recomputed from the complete ``final_data``, never
merged: cell-cycle normalisation is per ``cell_line`` over the whole table,
so tables computed from different subsets are not comparable.

Everything here is pure: the caller downloads the previous tables and
attaches the results (OMERO today, a local store later).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import pandas as pd
from loguru import logger
from omero_utils.channels import strip_role_suffix

from omero_screen.backends.base import PLATE, RunKind
from omero_screen.cellcycle_analysis import cellcycle_analysis


@dataclass(frozen=True)
class ResultTables:
    """The tables a run writes."""

    final: pd.DataFrame
    final_cc: pd.DataFrame | None
    quality: pd.DataFrame


def replace_rows(
    old: pd.DataFrame | None,
    new: pd.DataFrame,
    column: str,
    units: Sequence[str],
) -> pd.DataFrame:
    """Drop the rows of ``units`` from ``old`` and append ``new``.

    Args:
        old: The previous table, or None if there is none.
        new: The re-run units' rows.
        column: The column holding the unit keys (``well``, ``position`` or
            ``image_id``; compared as strings).
        units: The re-run units.

    Returns:
        ``new`` if there is no previous table, else the previous rows of the
        other units followed by ``new``. Columns follow ``new`` (the order a
        full run produces), then any only the previous table has.
    """
    if old is None or old.empty:
        return new
    kept = old[~old[column].astype(str).isin(set(units))]
    if not kept.empty:
        only_new = [c for c in new.columns if c not in kept.columns]
        only_old = [c for c in kept.columns if c not in new.columns]
        if only_new:
            logger.warning(
                f"Columns only the re-run {', '.join(units)} have, empty for "
                f"the other rows: {', '.join(only_new)}"
            )
        if only_old:
            logger.warning(
                f"Columns the re-run {', '.join(units)} lack, empty for their "
                f"rows: {', '.join(only_old)}"
            )
    merged = pd.concat([kept, new], ignore_index=True)
    columns = list(new.columns) + [
        c for c in kept.columns if c not in new.columns
    ]
    return merged[columns]


def compute_cell_cycle(
    df_final: pd.DataFrame,
    channel_data: Mapping[str, str],
    channel_roles: Mapping[str, str],
) -> pd.DataFrame | None:
    """Assign cell-cycle phases, if the run has an EdU channel.

    An H3P channel adds mitosis; a ``cell`` channel role means cytoplasm
    measurements are present.

    Returns:
        The table with phases, or None without an EdU channel or if the
        analysis fails (logged as an error; the run continues without it).
    """
    if "EdU" not in channel_data:
        return None
    h3 = "H3P" in channel_data
    cyto = "cell" in channel_roles
    try:
        # Token used in the feature column names for the segmented nucleus
        # channel; matches the rule applied by image_analysis when building
        # ``integrated_int_{token}`` / ``intensity_mean_{token}_nucleus``.
        nucleus_channel = strip_role_suffix(channel_roles["nucleus"])
        # ``cyto or h3`` keeps the behaviour of the branches this replaced:
        # with H3P but no cell channel they called cellcycle_analysis with
        # its default cyto=True.
        return cellcycle_analysis(
            df_final,
            H3=h3,
            cyto=cyto or h3,
            nucleus_channel=nucleus_channel,
        )
    except KeyError as e:
        logger.error(
            f"Cell cycle analysis failed — missing column: {e}. This usually means a required channel (EdU, H3P, or DAPI) is missing or misspelled in the metadata."
        )
    except Exception as e:  # noqa: BLE001
        logger.error(
            f"Cell cycle analysis failed with unexpected error: {e}. Check the log file for details."
        )
        logger.opt(exception=True).debug("Cell cycle analysis traceback:")
    return None


def build_result_tables(
    new_final: pd.DataFrame,
    new_quality: pd.DataFrame,
    channel_data: Mapping[str, str],
    channel_roles: Mapping[str, str],
    units: Sequence[str] = (),
    old_final: pd.DataFrame | None = None,
    old_quality: pd.DataFrame | None = None,
    kind: RunKind = PLATE,
) -> ResultTables:
    """The result tables of a run, merged into previous ones if given.

    Args:
        new_final: The run's ``final_data`` rows.
        new_quality: The run's ``quality_ctr`` rows.
        channel_data: Channel name -> index (decides the cell-cycle analysis).
        channel_roles: Role -> channel name (``nucleus``, optional ``cell``).
        units: The re-run units of a ``--well`` / ``--image`` run; their old rows are
            replaced. Empty for a full run.
        old_final: The previous ``final_data``; None for a full run or when
            there is none.
        old_quality: The previous ``quality_ctr``, likewise.
        kind: Which columns hold the unit keys (plate: ``well`` and
            ``position``; dataset: ``image_id``).
    """
    final = replace_rows(old_final, new_final, kind.final_key_column, units)
    quality = replace_rows(
        old_quality, new_quality, kind.quality_key_column, units
    )
    if old_final is not None and not old_final.empty:
        logger.info(
            f"Merged {', '.join(units)} into the previous results: "
            f"{len(final):d} rows ({len(new_final):d} new, "
            f"{len(final) - len(new_final):d} kept)."
        )
    logger.info("Performing cell cycle analysis")
    final_cc = compute_cell_cycle(final, channel_data, channel_roles)
    return ResultTables(final=final, final_cc=final_cc, quality=quality)
