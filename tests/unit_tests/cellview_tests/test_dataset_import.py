"""CellView imports OMERO-Screen Dataset runs next to plates.

A Dataset run becomes a repeat with ``dataset_id`` set (``plate_id`` NULL);
its well-like groups of images become the conditions. Plate and Dataset ids
overlap, so every query by one never returns the other.
"""

from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd
import pytest
from cellview.db.clean_up import del_measurements_by_plate_id
from cellview.db.db import CellViewDB
from cellview.exporters.db_to_pandas import export_pandas_df
from cellview.importers.projects import ProjectManager
from cellview.importers.repeats import RepeatsManager
from cellview.utils.error_classes import DataError, DBError
from cellview.utils.state import (
    create_cellview_state,
    dataset_df_to_plate_shape,
)

SAME_ID = 7  # plate 7 and dataset 7 both exist


def _dataset_csv(group: bool = True) -> pd.DataFrame:
    df = pd.DataFrame(
        {
            "experiment": ["exp"] * 4,
            "dataset_id": [SAME_ID] * 4,
            "image_name": ["a_Pos0", "a_Pos1", "b_Pos0", "b_Pos1"],
            "cell_line": ["RPE-1"] * 4,
            "condition": ["ctrl", "ctrl", "siCycA", "siCycA"],
            "image_id": [101, 102, 103, 104],
            "label": [1, 1, 1, 1],
            "intensity_mean_DAPI_nucleus": [10.0, 11.0, 12.0, 13.0],
        }
    )
    if group:
        df.insert(5, "group", ["cs1", "cs1", "cs2", "cs2"])
    return df


def _seed(
    db: CellViewDB, *, plate_id=None, dataset_id=None, well="A1"
) -> None:
    """One repeat with one condition and one measurement."""
    conn = db.connect()
    nxt = lambda seq: conn.execute(f"SELECT nextval('{seq}')").fetchone()[0]  # noqa: E731
    project_id, experiment_id = nxt("project_id_seq"), nxt("experiment_id_seq")
    conn.execute(
        "INSERT INTO projects (project_id, project_name) VALUES (?, ?)",
        [project_id, f"p{project_id}"],
    )
    conn.execute(
        "INSERT INTO experiments (experiment_id, project_id, experiment_name) "
        "VALUES (?, ?, 'e')",
        [experiment_id, project_id],
    )
    repeat_id = nxt("repeat_id_seq")
    conn.execute(
        "INSERT INTO repeats (repeat_id, experiment_id, plate_id, dataset_id, "
        "date, channel_0) VALUES (?, ?, ?, ?, CURRENT_DATE, 'DAPI')",
        [repeat_id, experiment_id, plate_id, dataset_id],
    )
    condition_id = nxt("condition_id_seq")
    conn.execute(
        "INSERT INTO conditions (condition_id, repeat_id, well, well_id, "
        "cell_line) VALUES (?, ?, ?, ?, 'RPE-1')",
        [condition_id, repeat_id, well, well],
    )
    conn.execute(
        "INSERT INTO measurements (measurement_id, condition_id, image_id, "
        'timepoint, label, area_nucleus, "centroid-0-nuc", "centroid-1-nuc", '
        "intensity_min_DAPI_nucleus, intensity_mean_DAPI_nucleus, "
        "intensity_max_DAPI_nucleus, integrated_int_DAPI_norm) "
        "VALUES (?, ?, 101, 0, '1', 10.0, 1.0, 2.0, 1.0, 2.0, 3.0, 1.0)",
        [nxt("measurement_id_seq"), condition_id],
    )


# --------------------------------------------------------------------------
# The Dataset CSV in plate shape
# --------------------------------------------------------------------------


def test_groups_become_wells() -> None:
    """Groups become wells."""
    out = dataset_df_to_plate_shape(_dataset_csv())
    assert out["well"].tolist() == ["cs1", "cs1", "cs2", "cs2"]
    assert out["well_id"].tolist() == out["well"].tolist()
    assert "image_id" in out.columns, "rows keep their image"
    for gone in ("dataset_id", "image_name", "group"):
        assert gone not in out.columns


def test_results_without_groups_are_one_condition_per_image() -> None:
    """Results without groups are one condition per image."""
    out = dataset_df_to_plate_shape(_dataset_csv(group=False))
    assert out["well"].tolist() == ["101", "102", "103", "104"]


def test_a_plate_csv_is_not_a_dataset() -> None:
    """A plate csv is not a dataset."""
    with pytest.raises(DataError, match="no dataset_id"):
        dataset_df_to_plate_shape(pd.DataFrame({"plate_id": [1]}))


def test_csv_import_detects_a_dataset(tmp_path: Path) -> None:
    """Csv import detects a dataset."""
    path = tmp_path / "final_data.csv"
    _dataset_csv().to_csv(path, index=False)
    import argparse

    state = create_cellview_state(
        argparse.Namespace(
            csv=path,
            plate_id=None,
            nucleus_channel="DAPI",
            project_id=None,
            experiment_id=None,
        )
    )
    assert state.dataset_id == SAME_ID
    assert state.plate_id is None
    assert (state.run_column, state.run_label) == ("dataset_id", "dataset 7")
    assert set(state.df["well"]) == {"cs1", "cs2"}


# --------------------------------------------------------------------------
# Schema: the migration, and plate/dataset ids kept apart
# --------------------------------------------------------------------------


def test_migration_adds_dataset_id_to_a_legacy_db(uninitialized_db) -> None:
    """A repeats table without dataset_id gains it; rows stay plates."""
    db = uninitialized_db
    db.conn = duckdb.connect(":memory:")
    db.conn.execute(
        "CREATE TABLE repeats (repeat_id INTEGER, plate_id INTEGER)"
    )
    db.conn.execute("INSERT INTO repeats VALUES (1, 5)")
    db.ensure_dataset_id_column()
    db.ensure_dataset_id_column()  # idempotent
    assert db.conn.execute("SELECT * FROM repeats").fetchall() == [
        (1, 5, None)
    ]


def test_export_by_plate_never_returns_the_dataset(db) -> None:
    """Export by plate never returns the dataset."""
    _seed(db, plate_id=SAME_ID, well="A1")
    _seed(db, dataset_id=SAME_ID, well="cs1")
    plate, _ = export_pandas_df(SAME_ID, db.conn)
    dataset, _ = export_pandas_df(SAME_ID, db.conn, "dataset_id")
    assert plate["well"].tolist() == ["A1"]
    assert dataset["group"].tolist() == ["cs1"]
    assert "dataset_id" in dataset.columns and "well" not in dataset.columns
    assert "plate_id" in plate.columns


def test_delete_dataset_leaves_the_plate(db) -> None:
    """Delete dataset leaves the plate."""
    _seed(db, plate_id=SAME_ID)
    _seed(db, dataset_id=SAME_ID)
    assert (
        del_measurements_by_plate_id(db, db.conn, SAME_ID, "dataset_id") == 1
    )
    plate, _ = export_pandas_df(SAME_ID, db.conn)
    assert len(plate) == 1


def test_run_column_is_checked(db) -> None:
    """Run column is checked."""
    with pytest.raises(ValueError, match="Not a run column"):
        export_pandas_df(SAME_ID, db.conn, "repeat_id; DROP TABLE x")


# --------------------------------------------------------------------------
# Importers: duplicate checks and the repeat row
# --------------------------------------------------------------------------


def _state(**kwargs):
    """State."""
    state = create_cellview_state()
    state.experiment_id = 1
    state.date = "2026-12-11"
    state.channel_0 = "DAPI"
    for key, value in kwargs.items():
        setattr(state, key, value)
    return state


def test_a_dataset_does_not_collide_with_a_plate_of_the_same_id(db) -> None:
    """A dataset does not collide with a plate of the same id."""
    _seed(db, plate_id=SAME_ID)
    manager = ProjectManager(db.conn, _state(dataset_id=SAME_ID))
    manager._check_plate_exists(SAME_ID, "dataset_id")  # no error


def test_an_imported_dataset_is_refused_again(db) -> None:
    """An imported dataset is refused again."""
    _seed(db, dataset_id=SAME_ID)
    manager = ProjectManager(db.conn, _state(dataset_id=SAME_ID))
    with pytest.raises(DBError, match="Dataset already exists"):
        manager._check_plate_exists(SAME_ID, "dataset_id")


def test_repeat_row_records_the_dataset(db) -> None:
    """Repeat row records the dataset."""
    conn: duckdb.DuckDBPyConnection = db.connect()
    conn.execute(
        "INSERT INTO projects (project_id, project_name) VALUES (1, 'p')"
    )
    conn.execute(
        "INSERT INTO experiments (experiment_id, project_id, experiment_name) "
        "VALUES (1, 1, 'e')"
    )
    state = _state(dataset_id=SAME_ID)
    RepeatsManager(conn, state).create_new_repeat()
    row = conn.execute(
        "SELECT plate_id, dataset_id FROM repeats WHERE repeat_id = ?",
        [state.repeat_id],
    ).fetchone()
    assert row == (None, SAME_ID)
    with pytest.raises(DataError, match="Duplicate Dataset ID"):
        RepeatsManager(conn, _state(dataset_id=SAME_ID)).create_new_repeat()
