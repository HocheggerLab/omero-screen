"""The pure result-table builder: merge, cell-cycle recompute (#118).

No OMERO here: ``build_result_tables`` takes DataFrames and returns them.
"""

from unittest.mock import patch

import pandas as pd

from omero_screen.results import (
    build_result_tables,
    compute_cell_cycle,
    replace_rows,
)

EDU = {"DAPI": "0", "EdU": "1"}
ROLES = {"nucleus": "DAPI"}


def _final(wells: list[str], value: int) -> pd.DataFrame:
    return pd.DataFrame({"well": wells, "v": [value] * len(wells)})


def _quality(wells: list[str], value: int) -> pd.DataFrame:
    return pd.DataFrame({"position": wells, "q": [value] * len(wells)})


def test_replace_rows_swaps_only_the_rerun_wells() -> None:
    old = pd.DataFrame({"well": ["A1", "A1", "A2", "B1"], "v": [1, 2, 3, 4]})
    merged = replace_rows(old, _final(["A1"], 10), "well", ["A1"])
    assert sorted(merged["v"]) == [3, 4, 10]


def test_replace_rows_without_old_results_is_the_new_table() -> None:
    new = _final(["A1"], 10)
    assert replace_rows(None, new, "well", ["A1"]) is new
    assert replace_rows(pd.DataFrame(), new, "well", ["A1"]) is new


def test_full_run_tables_are_the_new_rows() -> None:
    new_final, new_quality = _final(["A1", "A2"], 1), _quality(["A1"], 1)
    tables = build_result_tables(new_final, new_quality, {"DAPI": "0"}, ROLES)
    assert tables.final is new_final
    assert tables.quality is new_quality
    assert tables.final_cc is None  # no EdU channel


def test_well_run_merges_both_tables() -> None:
    tables = build_result_tables(
        _final(["A1"], 10),
        _quality(["A1"], 10),
        {"DAPI": "0"},
        ROLES,
        units=["A1"],
        old_final=_final(["A1", "A2"], 1),
        old_quality=_quality(["A1", "A2"], 1),
    )
    assert tables.final.set_index("well")["v"].to_dict() == {"A2": 1, "A1": 10}
    assert tables.quality.set_index("position")["q"].to_dict() == {
        "A2": 1,
        "A1": 10,
    }


def test_cell_cycle_is_recomputed_from_the_merged_table() -> None:
    """Normalisation is per cell line over the whole plate, so the
    cell-cycle table must see every well, not only the re-run ones.
    """
    with patch(
        "omero_screen.results.cellcycle_analysis",
        side_effect=lambda df, **kw: df.assign(phase="G1"),
    ) as cc:
        tables = build_result_tables(
            _final(["A1"], 10),
            _quality(["A1"], 10),
            EDU,
            ROLES,
            units=["A1"],
            old_final=_final(["A1", "A2", "B1"], 1),
            old_quality=None,
        )
    seen = cc.call_args.args[0]
    assert sorted(seen["well"]) == ["A1", "A2", "B1"]
    assert tables.final_cc is not None and len(tables.final_cc) == 3


def test_cell_cycle_options_follow_the_channels() -> None:
    with patch("omero_screen.results.cellcycle_analysis") as cc:
        compute_cell_cycle(pd.DataFrame(), EDU, ROLES)
        compute_cell_cycle(
            pd.DataFrame(), {**EDU, "H3P": "2"}, {**ROLES, "cell": "Tub"}
        )
        compute_cell_cycle(pd.DataFrame(), EDU, {**ROLES, "cell": "Tub"})
    kwargs = [c.kwargs for c in cc.call_args_list]
    assert [(k["H3"], k["cyto"]) for k in kwargs] == [
        (False, False),
        (True, True),
        (False, True),
    ]
    assert all(k["nucleus_channel"] == "DAPI" for k in kwargs)


def test_failed_cell_cycle_analysis_gives_none(caplog) -> None:
    with patch(
        "omero_screen.results.cellcycle_analysis",
        side_effect=KeyError("Cyto_ID"),
    ):
        assert compute_cell_cycle(pd.DataFrame(), EDU, ROLES) is None
    assert "missing column" in caplog.text


def test_merged_columns_follow_the_new_rows() -> None:
    """A downloaded CSV has the saved column order; the merge must not
    impose it on the result (a full run's order is the new rows').
    """
    old = pd.DataFrame({"v": [1], "extra": ["x"], "well": ["A2"]})
    new = pd.DataFrame({"well": ["A1"], "v": [10]})
    merged = replace_rows(old, new, "well", ["A1"])
    assert list(merged.columns) == ["well", "v", "extra"]


def test_merging_different_columns_warns(caplog) -> None:
    old = pd.DataFrame({"well": ["A2"], "v": [1]})
    new = pd.DataFrame({"well": ["A1"], "v": [10], "classifier_x": ["normal"]})
    replace_rows(old, new, "well", ["A1"])
    assert "empty for the other rows: classifier_x" in caplog.text


def test_multinucleate_aggregation_keeps_cells_with_empty_text() -> None:
    """A class column empty for some cells (wells merged from a run without
    inference) must not drop those cells from the cell-cycle table.
    """
    from omero_screen.cellcycle_analysis import _agg_multinucleates

    df = pd.DataFrame(
        {
            "well": ["A1", "C1"],
            "classifier_x": ["normal", None],
            "image_id": [1, 2],
            "Cyto_ID": [1, 1],
            "label": [1, 1],
            "integrated_int_DAPI": [1.0, 2.0],
            "area_nucleus": [10.0, 20.0],
        }
    )
    agg = _agg_multinucleates(df, dna_col="integrated_int_DAPI")
    assert sorted(agg["well"]) == ["A1", "C1"]
