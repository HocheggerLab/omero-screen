"""Cell cycle analysis: DNA/EdU histograms, scatter, phase, feature and classifier plots."""

import marimo

__generated_with = "0.23.15"
app = marimo.App(width="medium")


@app.cell
def _():
    import os

    os.environ["ENV"] = "production"

    import marimo as mo
    import matplotlib.pyplot as plt
    from omero_screen_plots import (
        cellcycle_plot,
        cellcycle_stacked,
        classification_plot,
        combplot_cellcycle,
        combplot_feature,
        count_plot,
        feature_norm_plot,
        feature_plot,
        scatter_plot,
    )
    from omero_screen_plots.countplot_factory import PlotType

    from cellview import cellview_load_data

    return (
        PlotType,
        cellcycle_plot,
        cellcycle_stacked,
        cellview_load_data,
        classification_plot,
        combplot_cellcycle,
        combplot_feature,
        count_plot,
        feature_norm_plot,
        feature_plot,
        mo,
        plt,
        scatter_plot,
    )


@app.cell
def _(mo):
    mo.md("""
    # Cell Cycle Analysis

    Standard cell cycle analysis with DNA/EdU/H3P channels. This is a
    [marimo](https://marimo.io) notebook: cells re-run by themselves when
    a value they use changes, and each name is defined in one cell only.

    User templates go in `~/.cellview/templates/`. A marimo `.py` or a
    Jupyter `.ipynb` file placed there is found by `cellview explore` and
    overrides a built-in template with the same name, e.g.
    `cellview explore 12345 --template myscreen`.
    """)
    return


@app.cell
def _(cellview_load_data):
    # --- CellView Config ---
    PLATE_IDS: list[int] = []  # will be filled by cellview explore

    df, variable_names = cellview_load_data(*PLATE_IDS)

    print(f"Loaded {len(df)} cells")
    print(f"Cell lines: {df.cell_line.unique()}")
    print(f"Variables: {variable_names}")
    for _name in variable_names:
        print(f"{_name}: {df[_name].unique().tolist()}")
    return df, variable_names


@app.cell
def _(mo):
    mo.md("""
    ## Configure

    Your data has the experimental variables as separate columns (e.g.
    `cell_line`, `sirna`, `drug`, `concentration`). The plots need one
    condition column (`condition_col`) and the order of its categories (a
    list called `conditions`). The cell below starts with the first
    variable as the condition, in the order found in the data.

    1) **Simple case**: one variable is already your condition (e.g.
    `"siRNA"`): set `condition_col = "siRNA"`, then reorder `conditions` if
    needed, e.g. `conditions = ["ctrl", "drug_low", "drug_high"]`.

    2) **Two variables**: build a new column. In marimo, a name can only be
    defined in one cell, so make a new table rather than changing `df`:
    ```python
    data = df.assign(condition=df["drugA"] + " " + df["drugB"])
    condition_col = "condition"
    ```

    3) **More complex scenarios**: use `np.where()`, `np.select()` or other
    approaches to build the categories:
    ```python
    import numpy as np

    drug_label = np.where(df["drug_treated"] == "1.0", "Drug", "DMSO")
    conc_label = np.select(
        [df["high_dose"] == "1.0", df["low_dose"] == "1.0"],
        ["10µM", "1µM"],
        default="0µM",
    )
    data = df.assign(
        condition=df["cell_line"] + ", " + drug_label + " " + conc_label
    )
    ```
    """)
    return


@app.cell
def _(df, mo, variable_names):
    # Conditions: by default the first metadata variable of the plates (e.g.
    # siRNA), with a recognised control (Scrm, ctrl, DMSO, ...) first.
    # Edit these lines to choose other conditions or another order.
    data = df  # or e.g. df.assign(condition=df["drugA"] + " " + df["drugB"])
    condition_col = variable_names[0] if variable_names else "cell_line"
    _found = data[condition_col].dropna().unique().tolist()
    _control_names = {
        "scrm",
        "scr",
        "ctrl",
        "control",
        "nt",
        "sicon",
        "dmso",
        "untreated",
    }
    control = next(
        (c for c in _found if str(c).lower() in _control_names), _found[0]
    )
    conditions = [control, *[c for c in _found if c != control]]

    # Set cell_number for sampling in scatter/combo plots
    cell_number = 3000
    mo.md(f"**{condition_col}:** {conditions} (control: **{control}**)")
    return cell_number, condition_col, conditions, control, data


@app.cell
def _(mo):
    mo.md("""
    ## Cell Cycle Combined Plot

    To inspect the data and get a good overview of the cell cycle, use this
    function first. It provides DNA histograms, EdU vs DNA scatter, and a
    stacked bar chart.
    """)
    return


@app.cell
def _(cell_number, combplot_cellcycle, condition_col, conditions, data, mo):
    _figs = []
    for _cell_line in data["cell_line"].unique():
        _fig, _axes = combplot_cellcycle(
            df=data,
            conditions=conditions,
            condition_col=condition_col,
            selector_col="cell_line",
            selector_val=_cell_line,
            title=None,
            cell_number=cell_number,
            cc_phases=True,
            show_error_bars=True,
            fig_size=(14, 7),
            size_units="cm",
            save=False,
            path=None,
            file_format="png",
            dpi=300,
        )
        _figs.append(_fig)
    mo.vstack(_figs)
    return


@app.cell
def _(mo):
    mo.md("""
    ## Feature Scatter Plot

    Select features to plot as single-cell data. This gives you a good idea
    of distributions and data quality. Use `data.columns` to check the
    available feature columns.
    """)
    return


@app.cell
def _(cell_number, condition_col, conditions, data, mo, scatter_plot):
    _figs = []
    for _cell_line in data["cell_line"].unique():
        _fig, _axes = scatter_plot(
            df=data,
            conditions=conditions,
            condition_col=condition_col,
            selector_col="cell_line",
            selector_val=_cell_line,
            # Plot features
            # x_feature auto-resolves to the DNA-content column for this plate
            # (e.g. integrated_int_DAPI_norm or integrated_int_Hoechst_norm).
            # Pass an explicit column name to plot something else.
            x_feature=None,
            y_feature="intensity_mean_EdU_nucleus_norm",
            cell_number=cell_number,
            # Hue settings
            hue=None,  # Auto-detects cell_cycle
            hue_order=None,
            palette=None,
            # Scale settings
            x_scale=None,  # Auto: log for DNA
            x_scale_base=2,
            y_scale=None,  # Auto: log for EdU, linear otherwise
            y_scale_base=2,
            # Axis limits & ticks
            x_limits=None,  # Auto-set for DNA content
            y_limits=None,
            x_ticks=None,
            y_ticks=None,
            # Scatter settings
            size=2,
            alpha=1.0,
            # KDE overlay
            kde_overlay=None,  # Auto for DNA vs EdU
            kde_cmap="rocket_r",
            kde_alpha=0.1,
            # Reference lines
            vline=None,  # Auto for DNA
            hline=None,  # Auto for EdU
            line_style="--",
            line_color="black",
            # Display
            grid=False,
            show_title=False,
            title=None,
            x_label=None,
            y_label=None,
            show_legend=False,
            legend_loc="best",
            legend_title=None,
            # Threshold
            threshold=None,
            # Figure
            fig_size=None,  # Auto: 7x7cm per condition
            size_units="cm",
            dpi=300,
            # Save
            save=False,
            path=None,
            file_format="pdf",
            tight_layout=False,
            # Axes
            axes=None,
        )
        _figs.append(_fig)
    mo.vstack(_figs)
    return


@app.cell
def _(mo):
    mo.md("""
    ## Combplot with Feature

    Alternatively you might want to combine the single-cell cell cycle and
    feature analysis. Use the `combplot_feature` function which generates
    DAPI histograms, DAPI/EdU scatter plots, and feature scatter plots of
    your choice.
    """)
    return


@app.cell
def _(cell_number, combplot_feature, condition_col, conditions, data, mo):
    _feature = "intensity_mean_p21_nucleus"  # set to a column in your data
    mo.stop(
        _feature not in data.columns,
        mo.md(
            f"`{_feature}` is not in the data: set `_feature` to one of your columns."
        ),
    )
    _figs = []
    for _cell_line in data["cell_line"].unique():
        _fig, _axes = combplot_feature(
            df=data,
            conditions=conditions,
            feature=_feature,
            threshold=5000,
            condition_col=condition_col,
            selector_col="cell_line",
            selector_val=_cell_line,
            title=None,
            cell_number=cell_number,
            fig_size=(10, 7),
            size_units="cm",
            save=False,
            path=None,
            file_format="png",
            dpi=300,
        )
        _figs.append(_fig)
    mo.vstack(_figs)
    return


@app.cell
def _(mo):
    mo.md("""
    ## Cell Counts
    """)
    return


@app.cell
def _(PlotType, condition_col, conditions, control, count_plot, data, mo):
    _figs = []
    for _cell_line in data["cell_line"].unique():
        _fig, _ax = count_plot(
            df=data,
            norm_control=control,
            conditions=conditions,
            condition_col=condition_col,
            selector_col="cell_line",
            selector_val=_cell_line,
            # Display
            plot_type=PlotType.NORMALISED,  # or PlotType.ABSOLUTE
            title=None,
            # Grouping & layout
            group_size=1,
            within_group_spacing=0.2,
            between_group_gap=0.5,
            x_label=True,
            # Figure
            fig_size=(7, 7),
            size_units="cm",
            dpi=300,
            tight_layout=False,
            # Save
            save=False,
            path=None,
            file_format="pdf",
            # Axes
            axes=None,
        )
        _figs.append(_fig)
    mo.vstack(_figs)
    return


@app.cell
def _(mo):
    mo.md("""
    ## Cell Cycle Plots

    There are two options to display the cell cycle distributions. You can
    show each phase as a separate barplot with `cellcycle_plot`, or stacked
    barplots with `cellcycle_stacked`. With the stacked plots you have the
    option to show combined data with/without error bars, or you can show
    the individual triplicate experiments. Data can be grouped to add
    additional logic to the plot.
    """)
    return


@app.cell
def _(cellcycle_plot, condition_col, conditions, data, mo):
    _figs = []
    for _cell_line in data["cell_line"].unique():
        _fig, _axes = cellcycle_plot(
            df=data,
            conditions=conditions,
            condition_col=condition_col,
            selector_col="cell_line",
            selector_val=_cell_line,
            # Display
            title=None,
            cc_phases=True,  # False -> DNA content labels (2N, 4N, etc.)
            show_subG1=False,
            show_significance=True,  # Requires >= 3 plates
            show_repeat_points=True,
            show_plate_legend=False,
            rotation=45,
            colors=None,
            # Figure
            fig_size=(6, 6),
            size_units="cm",
            dpi=300,
            tight_layout=False,
            # Save
            save=False,
            path=None,
            file_format="pdf",
        )
        _figs.append(_fig)
    mo.vstack(_figs)
    return


@app.cell
def _(cellcycle_stacked, condition_col, conditions, data, mo):
    _figs = []
    for _cell_line in data["cell_line"].unique():
        _fig, _ax = cellcycle_stacked(
            df=data,
            conditions=conditions,
            condition_col=condition_col,
            selector_col="cell_line",
            selector_val=_cell_line,
            # Display
            title=None,
            cc_phases=True,  # False -> DNA content labels (2N, 4N, etc.)
            phase_order=None,  # Custom phase order
            show_triplicates=False,  # True -> individual bars per replicate
            show_error_bars=True,  # Only when show_triplicates=False
            show_boxes=True,  # Only when show_triplicates=True
            show_legend=True,
            colors=None,
            rotation=45,
            x_label=True,
            # Bar settings
            bar_width=0.5,
            repeat_offset=0.18,
            max_repeats=3,
            # Grouping & layout
            group_size=1,
            within_group_spacing=0.2,
            between_group_gap=0.5,
            # Figure
            fig_size=(6, 6),
            size_units="cm",
            dpi=300,
            tight_layout=False,
            # Save
            save=False,
            path=None,
            file_format="pdf",
            # Axes
            axes=None,
        )
        _figs.append(_fig)
    mo.vstack(_figs)
    return


@app.cell
def _(mo):
    mo.md("""
    ## Feature Plots

    There are two ways to show features: either as box or violin plots
    where individual datapoints for repeats can be overlaid using
    `feature_plot`, or with `feature_norm_plot` which uses mode-based
    normalisation and shows the proportion above a threshold (default =
    1.5x the peak of the distribution). Set `save_norm_qc=True` for
    diagnostic data on the normalisation.
    """)
    return


@app.cell
def _(condition_col, conditions, data, feature_plot, mo):
    _figs = []
    for _cell_line in data["cell_line"].unique():
        _fig, _ax = feature_plot(
            df=data,
            feature="intensity_mean_EdU_nucleus",
            conditions=conditions,
            condition_col=condition_col,
            selector_col="cell_line",
            selector_val=_cell_line,
            # Display
            violin=False,  # True -> violin plots instead of box plots
            show_scatter=True,
            scale=False,
            ymax=None,  # float or (min, max) tuple
            title="",
            legend=True,  # Plate legend
            x_label=True,
            colors=None,
            # Grouping & layout
            group_size=1,
            within_group_spacing=0.2,
            between_group_gap=0.5,
            # Figure
            fig_size=(5, 5),
            size_units="cm",
            dpi=300,
            tight_layout=False,
            # Save
            save=False,
            path=None,
            file_format="pdf",
            # Axes
            axes=None,
        )
        _figs.append(_fig)
    mo.vstack(_figs)
    return


@app.cell
def _(condition_col, conditions, data, feature_norm_plot, mo):
    _figs = []
    for _cell_line in data["cell_line"].unique():
        _fig, _ax = feature_norm_plot(
            df=data,
            feature="intensity_mean_EdU_nucleus",
            conditions=conditions,
            condition_col=condition_col,
            selector_col="cell_line",
            selector_val=_cell_line,
            # Normalization
            normalize_by_plate=True,
            threshold=1.5,
            save_norm_qc=False,
            # Display
            title="",
            color_scheme="green",  # "green", "blue", or "purple"
            show_triplicates=False,
            show_error_bars=True,
            show_boxes=True,
            legend=False,
            x_label=True,
            # Grouping & layout
            group_size=1,
            within_group_spacing=0.2,
            between_group_gap=0.5,
            # Figure
            fig_size=(8, 6),
            size_units="cm",
            dpi=300,
            tight_layout=False,
            # Save
            save=False,
            path=None,
            file_format="pdf",
            # Axes
            axes=None,
        )
        _figs.append(_fig)
    mo.vstack(_figs)
    return


@app.cell
def _(mo):
    mo.md("""
    ## Classification Plots (optional)

    If you ran a classifier during analysis, you can visualise the results
    here. Classifier columns are named `classifier_{model}`, e.g.
    `classifier_nuclei4` or `classifier_mitotic`. The cell below lists the
    ones in your data; set `class_col` and `classes` to the classifier and
    the class order you want to display.
    """)
    return


@app.cell
def _(data):
    # Discover classifier columns
    classifier_cols = data.filter(like="classifier_").columns.tolist()
    print(f"Classifier columns: {classifier_cols}")
    for _col in classifier_cols:
        print(f"{_col}: {data[_col].unique().tolist()}")

    # The classifier column to plot (e.g. "classifier_nuclei4")
    class_col = classifier_cols[0] if classifier_cols else "classifier_nuclei4"
    # The classes to show, in order; e.g. ["normal", "micronuclei", "collapsed"]
    classes = (
        sorted(data[class_col].dropna().unique().tolist())
        if classifier_cols
        else []
    )
    return class_col, classes, classifier_cols


@app.cell
def _(
    class_col,
    classes,
    classification_plot,
    classifier_cols,
    condition_col,
    conditions,
    data,
    mo,
):
    mo.stop(not classifier_cols, mo.md("No classifier columns in the data."))
    _figs = []
    for _cell_line in data["cell_line"].unique():
        _fig, _ax = classification_plot(
            df=data,
            classes=classes,
            conditions=conditions,
            condition_col=condition_col,
            class_col=class_col,
            selector_col="cell_line",
            selector_val=_cell_line,
            # Display
            show_triplicates=False,  # True -> individual replicates
            title=None,
            y_lim=(0, 100),
            show_legend=True,
            legend_bbox=(0.98, 1.0),
            # Bar settings (stacked mode)
            bar_width=0.75,
            # Triplicates mode settings
            repeat_offset=0.18,
            # Grouping & layout
            group_size=1,
            within_group_spacing=0.2,
            between_group_gap=0.4,
            # Figure
            fig_size=(7, 7),
            size_units="cm",
            dpi=300,
            tight_layout=True,
            # Save
            save=False,
            path=None,
            file_format="pdf",
            # Axes
            axes=None,
        )
        _figs.append(_fig)
    mo.vstack(_figs)
    return


@app.cell
def _(mo):
    mo.md("""
    ## Combining Plots

    You can combine individual plots into a multi-panel figure using
    `matplotlib.pyplot.subplots`. Pass the `axes` parameter to each plot
    function to place it in a specific subplot. This lets you compare
    different features side by side across conditions and cell lines.
    """)
    return


@app.cell
def _(
    cellcycle_stacked,
    class_col,
    classes,
    classification_plot,
    classifier_cols,
    condition_col,
    conditions,
    data,
    feature_norm_plot,
    feature_plot,
    mo,
    plt,
):
    # from omero_screen_plots import save_fig
    mo.stop(not classifier_cols, mo.md("No classifier columns in the data."))
    _figs = []
    for _cell_line in data["cell_line"].unique():
        _fig, _ax = plt.subplots(nrows=2, ncols=2, figsize=(10, 5))

        classification_plot(
            df=data,
            conditions=conditions,
            condition_col=condition_col,
            selector_col="cell_line",
            selector_val=_cell_line,
            class_col=class_col,
            classes=classes,
            show_triplicates=True,
            group_size=3,
            between_group_gap=0.15,
            within_group_spacing=0.08,
            axes=_ax[0, 0],
        )
        _ax[0, 0].set_xlabel("")
        _ax[0, 0].set_xticklabels([])
        _ax[0, 0].set_title(
            "Classification", fontsize=7, weight="bold", x=0.01
        )

        feature_plot(
            df=data,
            feature="area_cell",
            conditions=conditions,
            condition_col=condition_col,
            selector_col="cell_line",
            selector_val=_cell_line,
            violin=True,
            show_scatter=False,
            group_size=3,
            between_group_gap=0.15,
            within_group_spacing=0.08,
            ymax=(0, 15000),
            axes=_ax[0, 1],
        )
        _ax[0, 1].set_xlabel("")
        _ax[0, 1].set_xticklabels([])
        _ax[0, 1].set_title("Cell area", fontsize=7, weight="bold", x=0.01)

        cellcycle_stacked(
            df=data,
            conditions=conditions,
            condition_col=condition_col,
            selector_col="cell_line",
            selector_val=_cell_line,
            group_size=3,
            between_group_gap=0.15,
            within_group_spacing=0.08,
            show_triplicates=True,
            axes=_ax[1, 0],
        )
        _ax[1, 0].set_title("Cell cycle", fontsize=7, weight="bold", x=0.01)

        feature_norm_plot(
            df=data,
            feature="intensity_mean_EdU_nucleus",
            conditions=conditions,
            condition_col=condition_col,
            selector_col="cell_line",
            selector_val=_cell_line,
            show_triplicates=True,
            group_size=3,
            between_group_gap=0.15,
            within_group_spacing=0.08,
            threshold=1.5,
            axes=_ax[1, 1],
        )
        _ax[1, 1].set_title(
            "Feature (normalised)", fontsize=7, weight="bold", x=0.01
        )

        _fig.suptitle(
            f"{_cell_line} Analysis", fontsize=10, weight="bold", y=0.99, x=0.1
        )
        # save_fig(_fig, path_to_data, f"{_cell_line}_Analysis")
        _figs.append(_fig)
    mo.vstack(_figs)
    return


if __name__ == "__main__":
    app.run()
