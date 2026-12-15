import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.patches as mpatches
from utilities import bootstrap_environment, get_extracted_files, load_extracted_csv, get_default_climatology_range
from utilities import (
    assign_plot_x, SEASON_COLORS, MONTH_ABBRS,get_month_ticks,
    compute_temporal_climatology, resolve_subareas_and_years, resolve_plot_vars,
    get_default_ylim, get_product_plot_info,plot_climatology_shading,compute_monthly_trends
)

"""
Purpose:
    PLOT_EXTRACTED_TIMESERIES provides modular, product-agnostic plotting functions
    and a registry-driven batch pipeline for visualizing extracted satellite time-series
    NCCSV data across Northeast U.S. subareas (EPUs).

Main Functions:
    - run_plotting_pipeline: Top-level orchestrator that dispatches one or more registered batch plot handlers.
    - plot_chl_by_year: Plots single-year chlorophyll-a against its climatology, variability shading, and optional bloom windows.
    - plot_all_years: Overlays all available years for any product/period on a 1-365 day-of-year axis with highlighted years and climatology.
    - plot_monthly_trends: Creates a 12-panel (JAN-DEC) interannual monthly time-series plot with significant OLS or Theil-Sen trend lines.
    - plot_psc_fractions: Plots Phytoplankton Size Class (Micro, Nano, Pico) fractions for a target year over stacked climatology (individual or composite).

Helper Functions:
    - _resolve_psc_fraction_cols: Auto-detects FMICRO, FNANO, and FPICO stat columns in an extracted PSC DataFrame.
    - _draw_psc_panel: Draws a single Phytoplankton Size Class fraction panel onto a Matplotlib Axes.
    - _run_chl_by_year: Batch handler for the 'chl_by_year' plot type.
    - _run_all_years: Batch handler for the 'all_years' plot type (supports multi-variable products via resolve_plot_vars).
    - _run_monthly_trends: Batch handler for the 'monthly_trends' plot type with optional CSV trend summary export.
    - _run_psc_fractions: Batch handler for the 'psc_fractions' plot type supporting individual, composite, or both outputs.

Copyright:
    Copyright (C) 2026, Department of Commerce, National Oceanic and Atmospheric Administration, National Marine Fisheries Service,
    Northeast Fisheries Science Center, Narragansett Laboratory.
    This software may be used, copied, or redistributed as long as it is not sold and this copyright notice is reproduced on each copy made.
    This routine is provided AS IS without any express or implied warranties whatsoever.

Author:
    This program was written on December 10, 2026 by Kimberly J. W. Hyde, Northeast Fisheries Science Center | NOAA Fisheries | U.S. Department of Commerce, 28 Tarzwell Dr, Narragansett, RI 02882

Modification History:
    Dec 10, 2026 - KJWH: Initial creation with chl_by_year, all_years, monthly_trends, and PLOT_REGISTRY pipeline.
    Dec 14, 2026 - KJWH: Added psc_fractions (individual & composite) and multi-variable support via resolve_plot_vars().
                         Standardized module header and all function docstrings (Purpose, Input Parameters, Returns, Examples)
                         to match NOAA/NEFSC documentation style.
"""

PSC_COLORS = {
    "micro_fill": "#a8dfc4",   # soft green (climatology)
    "nano_fill":  "#fcd5be",   # soft peach (climatology)
    "pico_fill":  "#b5e3f8",   # soft sky blue (climatology)
    "micro_line": "#35a86b",   # bold green (target year Micro)
    "nano_line":  "#f47a42",   # bold orange (target year Micro + Nano)
}


def _resolve_psc_fraction_cols(df, stat="Median", micro_col=None, nano_col=None, pico_col=None):
    """
    Purpose:
        Auto-detects (or returns explicitly specified) FMICRO, FNANO, and FPICO
        statistical column names in an extracted PSC DataFrame.

    Input Parameters:
        df (pd.DataFrame): Extracted PSC time-series DataFrame.
        stat (str, optional): Statistical suffix to match (e.g., 'Median', 'Mean'). Default is 'Median'.
        micro_col (str, optional): Explicit microplankton fraction column name. Default is None.
        nano_col (str, optional): Explicit nanoplankton fraction column name. Default is None.
        pico_col (str, optional): Explicit picoplankton fraction column name. Default is None.

    Returns:
        tuple of str: `(micro_col, nano_col, pico_col)` resolved column names.
    """
    cols = list(df.columns)
    stat_l = stat.lower()

    def _find(explicit, token):
        if explicit:
            return explicit
        matches = [c for c in cols if token in c.upper() and c.lower().endswith(f"_{stat_l}")]
        if not matches:
            raise KeyError(f"Could not find '*{token}*_{stat}' column in DataFrame.")
        return matches[0]

    return (
        _find(micro_col, "FMICRO"),
        _find(nano_col,  "FNANO"),
        _find(pico_col,  "FPICO"),
    )

def _draw_psc_panel(
    ax,
    sa_df,
    subarea,
    year,
    period="W",
    micro_col=None,
    nano_col=None,
    pico_col=None,
    clim_range=None,
    clim_stat="median",
    as_percent=False,
    show_xlabel=True,
    label_inside=True,
):
    """
    Purpose:
        Draws a single Phytoplankton Size Class (Micro, Nano, Pico) stacked climatology
        background and target-year cumulative fraction lines onto `ax`.

    Input Parameters:
        ax (matplotlib.axes.Axes): Target Axes object to draw on.
        sa_df (pd.DataFrame): Multi-year extracted PSC DataFrame filtered to a single subarea.
        subarea (str): Subarea label (e.g., 'MAB', 'GB', 'GOM').
        year (int): Target year to overlay as solid lines.
        period (str, optional): Period code (e.g., 'W', 'M'). Default is 'W'.
        micro_col (str, optional): Column name for microplankton fraction. Default is None.
        nano_col (str, optional): Column name for nanoplankton fraction. Default is None.
        pico_col (str, optional): Column name for picoplankton fraction. Default is None.
        clim_range (tuple of int, optional): Inclusive `(start_year, end_year)` baseline range. Default is None.
        clim_stat (str, optional): Climatology center statistic ('median' or 'mean'). Default is 'median'.
        as_percent (bool, optional): If True, scales y-axis to 0-100%; otherwise 0.0-1.0. Default is False.
        show_xlabel (bool, optional): If True, displays x-axis month tick labels. Default is True.
        label_inside (bool, optional): If True, places the subarea name inside the upper-left corner. Default is True.

    Returns:
        tuple of int: Actual `(min_year, max_year)` used to compute the climatology.
    """
    scale = 100.0 if as_percent else 1.0

    # 1. Climatology for each size class
    c_micro, _, clim_yrs = compute_temporal_climatology(
        sa_df, period=period, var_name=micro_col, clim_range=clim_range, clim_stat=clim_stat
    )
    c_nano, _, _ = compute_temporal_climatology(
        sa_df, period=period, var_name=nano_col, clim_range=clim_range, clim_stat=clim_stat
    )
    c_pico, _, _ = compute_temporal_climatology(
        sa_df, period=period, var_name=pico_col, clim_range=clim_range, clim_stat=clim_stat
    )

    clim = c_micro[["plot_x", "clim"]].rename(columns={"clim": "micro"}).merge(
        c_nano[["plot_x", "clim"]].rename(columns={"clim": "nano"}), on="plot_x"
    ).merge(
        c_pico[["plot_x", "clim"]].rename(columns={"clim": "pico"}), on="plot_x"
    ).sort_values("plot_x")

    # Normalize climatology so Micro + Nano + Pico sums exactly to 1.0 (or 100)
    c_total = clim["micro"] + clim["nano"] + clim["pico"]
    c_micro_y = (clim["micro"] / c_total) * scale
    c_nano_top = ((clim["micro"] + clim["nano"]) / c_total) * scale
    c_top = np.full(len(clim), scale)

    # 2. Stacked climatology background
    ax.fill_between(clim["plot_x"], 0, c_micro_y, color=PSC_COLORS["micro_fill"], alpha=0.85, zorder=1)
    ax.fill_between(clim["plot_x"], c_micro_y, c_nano_top, color=PSC_COLORS["nano_fill"], alpha=0.85, zorder=1)
    ax.fill_between(clim["plot_x"], c_nano_top, c_top, color=PSC_COLORS["pico_fill"], alpha=0.85, zorder=1)

    # 3. Target year solid lines (Micro, and Micro + Nano)
    yr_df = sa_df[sa_df["Date_dt"].dt.year == year].sort_values("Date_dt").copy()
    if not yr_df.empty:
        yr_df["plot_x"] = assign_plot_x(yr_df, period)
        y_total = yr_df[micro_col] + yr_df[nano_col] + yr_df[pico_col]
        y_micro = (yr_df[micro_col] / y_total) * scale
        y_nano_top = ((yr_df[micro_col] + yr_df[nano_col]) / y_total) * scale

        ax.plot(yr_df["plot_x"], y_micro, color=PSC_COLORS["micro_line"], linewidth=2.4, zorder=3)
        ax.plot(yr_df["plot_x"], y_nano_top, color=PSC_COLORS["nano_line"], linewidth=2.4, zorder=3)

    # 4. Axes & ticks
    get_month_ticks(label_style="letter", n_major=12, position="mid", ax=ax)
    ax.set_ylim(0, scale)
    ax.set_ylabel("Percent" if as_percent else "Phytoplankton Size Fraction", fontsize=11)
    ax.tick_params(axis="both", which="major", direction="in", length=6, top=True, right=True, labelsize=10)
    if not show_xlabel:
        ax.tick_params(axis="x", labelbottom=False)

    if label_inside:
        ax.text(
            0.02, 0.93, subarea, transform=ax.transAxes,
            fontsize=13, fontweight="bold", va="top", ha="left", zorder=5
        )

    return clim_yrs


def plot_psc_fractions(
    data_df,
    year,
    subareas,
    period="W",
    stat="Median",
    micro_col=None,
    nano_col=None,
    pico_col=None,
    clim_range=None,
    clim_stat="median",
    as_percent=False,
    composite=False,           # False = single subarea, True = stacked multi-subarea panel
    title=None,
    save_path=None,
    dpi=300,
    show=True,
):
    """
    Purpose:
        Plots Phytoplankton Size Class fractions (Micro, Nano, Pico) for a target year
        overlaid on the stacked climatology, supporting either a single subarea or a
        vertical multi-subarea composite figure.

    Input Parameters:
        data_df (pd.DataFrame): Extracted PSC time-series DataFrame.
        year (int): Target year to overlay as solid lines.
        subareas (str or list of str): Single subarea name or ordered list of subareas to stack.
        period (str, optional): Period code (e.g., 'W', 'M'). Default is 'W'.
        stat (str, optional): Statistical suffix for auto-detecting fraction columns. Default is 'Median'.
        micro_col (str, optional): Explicit microplankton fraction column override. Default is None.
        nano_col (str, optional): Explicit nanoplankton fraction column override. Default is None.
        pico_col (str, optional): Explicit picoplankton fraction column override. Default is None.
        clim_range (tuple of int, optional): Inclusive `(start_year, end_year)` baseline range. Default is None.
        clim_stat (str, optional): Climatology center statistic ('median' or 'mean'). Default is 'median'.
        as_percent (bool, optional): If True, displays 0-100% on y-axis; otherwise 0.0-1.0. Default is False.
        composite (bool, optional): Indicates composite mode (panel count is driven by `subareas`). Default is False.
        title (str, optional): Custom figure suptitle. Default is None.
        save_path (str, optional): File path to save the output PNG. Default is None.
        dpi (int, optional): Output PNG resolution. Default is 300.
        show (bool, optional): If True, displays the figure interactively; otherwise closes it. Default is True.

    Returns:
        matplotlib.figure.Figure or None: Generated Figure object, or None if no data were plotted.

    Examples:
        # Plot a 3-panel composite of MAB, GB, and GOM weekly PSC fractions for 2024
        fig = plot_psc_fractions(data_df, year=2024, subareas=["MAB", "GB", "GOM"], period="W", composite=True)
    """
    period = period.upper().strip()
    subarea_list = [subareas] if isinstance(subareas, str) else list(subareas)
    micro_col, nano_col, pico_col = _resolve_psc_fraction_cols(
        data_df, stat=stat, micro_col=micro_col, nano_col=nano_col, pico_col=pico_col
    )

    work = data_df.copy()
    work["Date_dt"] = pd.to_datetime(work["Date"])

    n_panels = len(subarea_list)
    fig_height = 4.5 if n_panels == 1 else max(3.4 * n_panels, 6.0)
    fig, axes = plt.subplots(n_panels, 1, figsize=(10, fig_height), sharex=True)
    if n_panels == 1:
        axes = [axes]

    plotted_any = False
    for idx, (ax, sa) in enumerate(zip(axes, subarea_list)):
        sa_df = work[work["subarea"] == sa]
        if sa_df.empty or sa_df[sa_df["Date_dt"].dt.year == year].empty:
            print(f"⚠️ No {period} PSC data for {sa} in {year}.")
            continue
        _draw_psc_panel(
            ax=ax, sa_df=sa_df, subarea=sa, year=year, period=period,
            micro_col=micro_col, nano_col=nano_col, pico_col=pico_col,
            clim_range=clim_range, clim_stat=clim_stat, as_percent=as_percent,
            show_xlabel=(idx == n_panels - 1),
            label_inside=(n_panels > 1),
        )
        plotted_any = True

    if not plotted_any:
        plt.close(fig)
        return None

    # Shared legend at bottom (matching the 1998 composite style)
    handles = [
        mpatches.Patch(color=PSC_COLORS["micro_line"], label="Microplankton"),
        mpatches.Patch(color=PSC_COLORS["nano_line"],  label="Nanoplankton"),
        mpatches.Patch(color=PSC_COLORS["pico_fill"],  label="Picoplankton"),
    ]
    fig.legend(
        handles=handles, loc="lower center", ncol=3, frameon=False,
        fontsize=11, bbox_to_anchor=(0.5, 0.01)
    )

    default_title = f"{year}" if n_panels > 1 else f"{subarea_list[0]} — {year} {period} Phytoplankton Size Fraction"
    fig.suptitle(title or default_title, fontsize=14, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0.05, 1, 0.96])

    if save_path:
        if os.path.dirname(save_path):
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
        print(f"💾 Saved: {save_path}")

    if show:
        plt.show()
    else:
        plt.close(fig)

    return fig

def _run_psc_fractions(dataset, shapefile, output_dir, period="W",
                       clim_range=None, clim_stat="median", stat="Median",
                       subareas=None, years=None, as_percent=False,
                       composite=False,           # False, True, or "both"
                       micro_col=None, nano_col=None, pico_col=None,
                       dpi=300, overwrite=False, show=False, verbose=False, **kwargs):
    """
    Purpose:
        Batch handler for the 'psc_fractions' plot type. Supports saving individual
        subarea PNGs (`composite=False`), a stacked multi-subarea composite PNG per year
        (`composite=True`), or both (`composite="both"`).

    Input Parameters:
        dataset (str): Dataset name (e.g., 'OCCCI').
        shapefile (str): Shapefile/region tag used in extracted CSV filenames.
        output_dir (str or None): Base directory for saved PNGs (auto-resolved if None).
        period (str, optional): Period code (e.g., 'W', 'M'). Default is 'W'.
        clim_range (tuple of int, optional): Baseline `(start_year, end_year)` range. Default is None.
        clim_stat (str, optional): Climatology center statistic ('median' or 'mean'). Default is 'median'.
        stat (str, optional): Statistical suffix for fraction columns. Default is 'Median'.
        subareas (str or list of str, optional): Subarea filter. Default is None.
        years (int or list of int, optional): Year filter. Default is None.
        as_percent (bool, optional): If True, scales y-axis to 0-100%. Default is False.
        composite (bool or str, optional): False (individual), True (composite), or 'both'. Default is False.
        micro_col (str, optional): Explicit microplankton column override. Default is None.
        nano_col (str, optional): Explicit nanoplankton column override. Default is None.
        pico_col (str, optional): Explicit picoplankton column override. Default is None.
        dpi (int, optional): Output PNG resolution. Default is 300.
        overwrite (bool, optional): If True, overwrites existing PNGs. Default is False.
        show (bool, optional): If True, displays figures interactively. Default is False.
        verbose (bool, optional): If True, prints verbose loading/skip status. Default is False.
        **kwargs: Additional keyword arguments accepted for registry compatibility.

    Returns:
        dict: Summary dictionary with keys 'created', 'skipped', and 'output_dir'.
    """
    period = period.upper().strip()
    resolved_clim_range = clim_range or get_default_climatology_range(dataset=dataset)

    _, data_df, data_path = load_extracted_csv(
        prod="PSC", period=period, dataset=dataset, shapefile=shapefile,
        data_type="STATS", required=True, return_path=True, verbose=verbose
    )

    target_subareas, target_years = resolve_subareas_and_years(
        data_df, subareas=subareas, years=years, date_col="Date"
    )

    base_output_dir = output_dir or os.path.join(os.path.dirname(data_path), "PLOTS")
    plot_dir = os.path.join(base_output_dir, f"{period}_PSC_FRACTIONS")
    os.makedirs(plot_dir, exist_ok=True)

    run_individual = composite in (False, "both")
    run_composite  = composite in (True, "both")
    created, skipped = 0, 0

    for yr in target_years:
        # 1. Individual plots per subarea
        if run_individual:
            for sa in target_subareas:
                fname = f"{period}-{dataset}-PSC-{sa}-{yr}-FRACTIONS.png"
                save_path = os.path.join(plot_dir, fname)
                if os.path.exists(save_path) and not overwrite:
                    skipped += 1
                    continue
                fig = plot_psc_fractions(
                    data_df=data_df, year=yr, subareas=sa, period=period, stat=stat,
                    micro_col=micro_col, nano_col=nano_col, pico_col=pico_col,
                    clim_range=resolved_clim_range, clim_stat=clim_stat,
                    as_percent=as_percent, composite=False,
                    save_path=save_path, dpi=dpi, show=show,
                )
                if fig is not None:
                    created += 1

        # 2. Composite plot stacking all target_subareas
        if run_composite:
            fname = f"{period}-{dataset}-PSC-{shapefile}-{yr}-FRACTIONS_COMPOSITE.png"
            save_path = os.path.join(plot_dir, fname)
            if os.path.exists(save_path) and not overwrite:
                skipped += 1
                continue
            fig = plot_psc_fractions(
                data_df=data_df, year=yr, subareas=target_subareas, period=period, stat=stat,
                micro_col=micro_col, nano_col=nano_col, pico_col=pico_col,
                clim_range=resolved_clim_range, clim_stat=clim_stat,
                as_percent=as_percent, composite=True,
                save_path=save_path, dpi=dpi, show=show,
            )
            if fig is not None:
                created += 1

    return {"created": created, "skipped": skipped, "output_dir": plot_dir}


def plot_monthly_trends(
    data_df,
    subarea,
    prod="CHL",
    var_name=None,
    clim_range=None,           # (start_year, end_year) for horizontal grey reference line
    clim_stat="median",        # "median" or "mean"
    trend_method="ols",        # "ols" or "theil_sen"
    alpha=0.05,                # p-value cutoff for drawing bold trend line
    ylim=None,                 # (ymin, ymax), "auto", or None (uses DEFAULT_PERIOD_YLIMS[prod]["M"])
    title=None,
    save_path=None,
    dpi=300,
    show=True,
):
    """
    Purpose:
        Creates a 12-panel (JAN-DEC) interannual time-series plot for a single subarea,
        displaying each month's observations, climatology reference line, and statistically
        significant linear trend lines (p < `alpha`).

    Input Parameters:
        data_df (pd.DataFrame): Extracted monthly (or sub-monthly) time-series DataFrame.
        subarea (str): Target subarea name (e.g., 'GB', 'GOM', 'MAB').
        prod (str, optional): Logical product code (e.g., 'CHL', 'SST', 'PP'). Default is 'CHL'.
        var_name (str, optional): Target data column name. Defaults to `f"{prod}_Median"`. Default is None.
        clim_range (tuple of int, optional): Baseline `(start_year, end_year)` for the horizontal
            climatology reference line. Default is None.
        clim_stat (str, optional): Climatology center statistic ('median' or 'mean'). Default is 'median'.
        trend_method (str, optional): Trend regression method ('ols' or 'theil_sen'). Default is 'ols'.
        alpha (float, optional): Significance threshold for plotting bold trend lines. Default is 0.05.
        ylim (tuple, str, or None, optional): Explicit `(ymin, ymax)`, 'auto', or None for defaults. Default is None.
        title (str, optional): Custom figure suptitle. Default is None.
        save_path (str, optional): File path to save the output PNG. Default is None.
        dpi (int, optional): Output PNG resolution. Default is 300.
        show (bool, optional): If True, displays the figure interactively; otherwise closes it. Default is True.

    Returns:
        tuple: `(fig, trends_df)` where `fig` is the Matplotlib Figure (or None if no data)
            and `trends_df` is the 12-row monthly trend statistics DataFrame.

    Examples:
        # Plot monthly OLS chlorophyll trends for Georges Bank
        fig, trends_df = plot_monthly_trends(data_df, subarea="GB", prod="CHL", trend_method="ols")
    """
    prod = prod.upper().strip()
    var_name = var_name or f"{prod}_Median"

    sa_df = data_df[data_df["subarea"] == subarea].copy()
    if sa_df.empty:
        print(f"⚠️ No monthly {prod} data found for {subarea}. Skipping.")
        return None, pd.DataFrame()

    sa_df["Date_dt"] = pd.to_datetime(sa_df["Date"])
    sa_df["Year"] = sa_df["Date_dt"].dt.year
    sa_df["Month"] = sa_df["Date_dt"].dt.month

    # Collapse to one value per (Year, Month)
    monthly = (
        sa_df.groupby(["Year", "Month"], as_index=False)[var_name]
        .median()
        .dropna(subset=[var_name])
    )
    if monthly.empty:
        return None, pd.DataFrame()

    yr_min, yr_max = int(monthly["Year"].min()), int(monthly["Year"].max())

    # Climatology reference per month
    clim_src = monthly.copy()
    if clim_range is not None:
        clim_src = clim_src[(clim_src["Year"] >= clim_range[0]) & (clim_src["Year"] <= clim_range[1])]
    clim_by_month = (
        clim_src.groupby("Month")[var_name]
        .agg("median" if clim_stat == "median" else "mean")
        .to_dict()
    )

    # Compute monthly trends
    trends_df = compute_monthly_trends(
        sa_df, var_name=var_name, method=trend_method, alpha=alpha
    )
    trends_df.insert(0, "subarea", subarea)
    trends_df.insert(1, "prod", prod)

    pinfo = get_product_plot_info(prod)

    # Resolve y-axis limits (auto-expand if default is exceeded)
    resolved_ylim = get_default_ylim(prod, "M", ylim=ylim)
    if resolved_ylim is not None:
        ymin, ymax = resolved_ylim
        if ylim is None:
            data_max = float(monthly[var_name].max())
            if data_max > ymax:
                ymax = np.ceil((data_max * 1.10) * 2) / 2.0
    else:
        ymin, ymax = None, None

    # Build 12-panel figure matching reference layout
    fig, axes = plt.subplots(
        1, 12, figsize=(15, 9), sharey=True,
        gridspec_kw={"wspace": 0.10}
    )

    # Choose ~4–5 evenly spaced major year ticks per panel (e.g., every 6 years)
    span = yr_max - yr_min
    yr_step = 6 if span >= 18 else (4 if span >= 10 else 2)
    major_years = np.arange(yr_min, yr_max + 1, yr_step)

    for m_idx, ax in enumerate(axes):
        month_num = m_idx + 1
        sub = monthly[monthly["Month"] == month_num].sort_values("Year")
        t_row = trends_df[trends_df["month"] == month_num].iloc[0]

        # 1. Climatology horizontal line (light grey)
        if month_num in clim_by_month:
            ax.axhline(
                clim_by_month[month_num], color="lightgray",
                linewidth=2.0, zorder=1
            )

        # 2. Monthly time series (blue line + small dots)
        if not sub.empty:
            ax.plot(
                sub["Year"], sub[var_name],
                color="#1f77b4", linewidth=1.2, marker="o", markersize=2.2,
                zorder=2
            )

        # 3. Significant trend line (bold dark blue)
        if t_row["significant"]:
            x_line = np.array([yr_min, yr_max], dtype=float)
            y_line = t_row["intercept"] + t_row["slope"] * x_line
            ax.plot(x_line, y_line, color="#1b4965", linewidth=2.4, zorder=3)

        # Panel formatting
        ax.set_title(MONTH_ABBRS[m_idx], fontsize=10, fontweight="bold", color="#0b3954", pad=6)
        ax.set_xlim(yr_min - 0.5, yr_max + 0.5)
        ax.set_xticks(major_years)
        ax.set_xticklabels([str(y) for y in major_years], rotation=60, ha="right", fontsize=8.5, color="#0b3954")
        ax.xaxis.set_minor_locator(mticker.MultipleLocator(1))

        # Inward ticks on all 4 sides (matching reference style)
        ax.tick_params(axis="both", which="major", direction="in", length=5, top=True, right=True)
        ax.tick_params(axis="both", which="minor", direction="in", length=2.5, top=True, right=True)
        ax.yaxis.set_minor_locator(mticker.AutoMinorLocator(5))

        if m_idx == 0:
            ax.set_ylabel(pinfo["ylabel"], fontsize=12)
            ax.tick_params(axis="y", labelsize=10)
        else:
            ax.tick_params(axis="y", labelleft=False)

    if ymin is not None and ymax is not None:
        axes[0].set_ylim(ymin, ymax)
        axes[0].set_yticks(np.linspace(ymin, ymax, 5))

    if title:
        fig.suptitle(title, fontsize=14, fontweight="bold", y=0.96)
    else:
        fig.suptitle(
            f"{subarea} — Monthly {pinfo['title']} Trends ({yr_min}–{yr_max}, {trend_method.upper()}, p < {alpha})",
            fontsize=13, fontweight="bold", y=0.96
        )

    plt.subplots_adjust(left=0.07, right=0.99, top=0.90, bottom=0.10)

    if save_path:
        if os.path.dirname(save_path):
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
        print(f"💾 Saved: {save_path}")

    if show:
        plt.show()
    else:
        plt.close(fig)

    return fig, trends_df

def _run_monthly_trends(dataset, shapefile, output_dir, prod="CHL",
                        clim_range=None, clim_stat="median",
                        trend_method="ols", alpha=0.05,
                        subareas=None, years=None, var_name=None, ylim=None,
                        save_summary_csv=True,
                        dpi=300, overwrite=False, show=False, verbose=False, **kwargs):
    """
    Purpose:
        Batch handler for the 'monthly_trends' plot type. Generates one 12-panel PNG
        per resolved variable and subarea, plus an optional CSV summary of all monthly
        trend statistics.

    Input Parameters:
        dataset (str): Dataset name (e.g., 'OCCCI', 'ACSPO').
        shapefile (str): Shapefile/region tag used in extracted CSV filenames.
        output_dir (str or None): Base directory for saved PNGs (auto-resolved if None).
        prod (str, optional): Logical product code (e.g., 'CHL', 'SST', 'PP'). Default is 'CHL'.
        clim_range (tuple of int, optional): Baseline `(start_year, end_year)` range. Default is None.
        clim_stat (str, optional): Climatology center statistic ('median' or 'mean'). Default is 'median'.
        trend_method (str, optional): Trend method ('ols' or 'theil_sen'). Default is 'ols'.
        alpha (float, optional): Significance threshold for plotting trend lines. Default is 0.05.
        subareas (str or list of str, optional): Subarea filter. Default is None.
        years (int or list of int, optional): Optional year subset filter. Default is None.
        var_name (str or list of str, optional): Explicit variable(s) to plot; auto-discovers all if None. Default is None.
        ylim (tuple, str, or None, optional): Y-axis limit override. Default is None.
        save_summary_csv (bool, optional): If True, exports combined trend statistics to CSV. Default is True.
        dpi (int, optional): Output PNG resolution. Default is 300.
        overwrite (bool, optional): If True, overwrites existing PNGs. Default is False.
        show (bool, optional): If True, displays figures interactively. Default is False.
        verbose (bool, optional): If True, prints verbose loading/skip status. Default is False.
        **kwargs: Additional keyword arguments accepted for registry compatibility.

    Returns:
        dict: Summary dictionary with keys 'created', 'skipped', and 'output_dir'.
    """
    prod = prod.upper().strip()
    resolved_clim_range = clim_range or get_default_climatology_range(dataset=dataset)

    _, data_df, data_path = load_extracted_csv(
        prod=prod, period="M", dataset=dataset, shapefile=shapefile,
        data_type="STATS", required=True, return_path=True, verbose=verbose
    )

    if years is not None:
        req_yrs = [years] if isinstance(years, int) else [int(y) for y in years]
        data_df = data_df[pd.to_datetime(data_df["Date"]).dt.year.isin(req_yrs)].copy()

    target_subareas, _ = resolve_subareas_and_years(
        data_df, subareas=subareas, years=None, date_col="Date"
    )

    base_output_dir = output_dir or os.path.join(os.path.dirname(data_path), "PLOTS")
    plot_dir = os.path.join(base_output_dir, f"M_{prod}_MONTHLY_TRENDS")
    os.makedirs(plot_dir, exist_ok=True)

    target_vars = resolve_plot_vars(data_df, prod=prod, var_name=var_name)
    pinfo = get_product_plot_info(prod)

    created, skipped = 0, 0
    all_trends = []

    for var_label, col_name in target_vars:
        var_title_tag = f" ({var_label})" if len(target_vars) > 1 or var_label != prod else ""

        for sa in target_subareas:
            fname = f"M-{dataset}-{var_label}-{sa}-MONTHLY_TRENDS-{trend_method}.png"
            save_path = os.path.join(plot_dir, fname)

            if os.path.exists(save_path) and not overwrite:
                skipped += 1
                if verbose:
                    print(f"  ⏭️ Skipped (exists): {fname}")
                continue

            fig, t_df = plot_monthly_trends(
                data_df=data_df,
                subarea=sa,
                prod=prod,
                var_name=col_name,
                clim_range=resolved_clim_range,
                clim_stat=clim_stat,
                trend_method=trend_method,
                alpha=alpha,
                ylim=ylim,
                title=f"{sa} — Monthly {pinfo['title']}{var_title_tag} Trends ({trend_method.upper()}, p < {alpha})",
                save_path=save_path,
                dpi=dpi,
                show=show,
            )
            if fig is not None:
                created += 1
                t_df.insert(2, "var_name", var_label)
                all_trends.append(t_df)

    if save_summary_csv and all_trends:
        summary_df = pd.concat(all_trends, ignore_index=True)
        csv_path = os.path.join(plot_dir, f"M-{dataset}-{prod}-{shapefile}-MONTHLY_TRENDS-{trend_method}.csv")
        summary_df.to_csv(csv_path, index=False)
        print(f"📊 Saved trend summary: {csv_path}")

    return {"created": created, "skipped": skipped, "output_dir": plot_dir}


def plot_chl_by_year(
    data_df,
    subarea,
    year,
    period="D7",
    var_name="CHL_Median",
    clim_range=None,          # (start_year, end_year); None uses all years in data_df
    clim_stat="median",       # "median" or "mean"
    shading="p10_p90",         # "stdev", "minmax", or None
    events_df=None,
    show_blooms=False,
    ylim=None,                # (ymin, ymax), "auto", or None (uses CHL_PERIOD_YLIMS)
    title=None,
    save_path=None,
    dpi=300,
    show=True,
):
    """
    Purpose:
        Plots chlorophyll-a for a single subarea, year, and period ('D', 'D3', 'D7', 'W', 'M')
        against its temporal climatology, annual baseline, configurable variability shading,
        and optional seasonal phytoplankton bloom windows.

    Input Parameters:
        data_df (pd.DataFrame): Multi-year extracted CHL time-series DataFrame.
        subarea (str): Target subarea name (e.g., 'GB', 'GOM', 'MAB').
        year (int): Target calendar year to plot.
        period (str, optional): Period code ('D', 'D3', 'D7', 'W', 'M'). Default is 'D7'.
        var_name (str, optional): Target CHL column name. Default is 'CHL_Median'.
        clim_range (tuple of int, optional): Baseline `(start_year, end_year)` range. Default is None.
        clim_stat (str, optional): Climatology center statistic ('median' or 'mean'). Default is 'median'.
        shading (str or None, optional): Climatology shading mode ('p10_p90', 'p25_p75', 'stdev',
            'geom_stdev', 'minmax', or None). Default is 'p10_p90'.
        events_df (pd.DataFrame, optional): Phytoplankton bloom events DataFrame for optional shading. Default is None.
        show_blooms (bool, optional): If True and `events_df` is provided, shades detected bloom windows. Default is False.
        ylim (tuple, str, or None, optional): Explicit `(ymin, ymax)`, 'auto', or None for defaults. Default is None.
        title (str, optional): Custom figure title. Default is None.
        save_path (str, optional): File path to save the output PNG. Default is None.
        dpi (int, optional): Output PNG resolution. Default is 300.
        show (bool, optional): If True, displays the figure interactively; otherwise closes it. Default is True.

    Returns:
        matplotlib.figure.Figure or None: Generated Figure object, or None if no data exist for `year`.

    Examples:
        # Plot 2024 7-day running chlorophyll for GB with bloom windows
        fig = plot_chl_by_year(data_df, subarea="GB", year=2024, period="D7", events_df=events_df, show_blooms=True)
    """
    period = period.upper().strip()

    # 1. Filter to subarea
    sa_df = data_df[data_df["subarea"] == subarea].copy()
    sa_df["Date_dt"] = pd.to_datetime(sa_df["Date"])

    # 2. Extract target year
    sub_df = sa_df[sa_df["Date_dt"].dt.year == year].sort_values("Date_dt")
    if sub_df.empty:
        print(f"⚠️ No {period} data found for {subarea} in {year}. Skipping.")
        return None
    sub_df["plot_x"] = assign_plot_x(sub_df, period)

    # 3. Compute temporal climatology & annual baseline on the fly
    clim, ann_val, (c_y1, c_y2) = compute_temporal_climatology(
        sa_df,
        period=period,
        var_name=var_name,
        clim_range=clim_range,
        clim_stat=clim_stat,
    )
    clim_label = f"Climatology ({c_y1}–{c_y2})"

    fig, ax = plt.subplots(figsize=(10, 6))

    # 4. Climatology shading (Temporal SD or Min–Max)
    plot_climatology_shading(ax, clim, shading=shading, clim_label=clim_label,
                             prod="CHL", color="lightgray", alpha=0.55, zorder=1)

    # 5. Optional bloom period shading
    if show_blooms and events_df is not None:
        ev = events_df[events_df["subarea"] == subarea].copy()
        ev["Start_dt"] = pd.to_datetime(ev["Start_Date"])
        ev["End_dt"] = pd.to_datetime(ev["End_Date"])
        yr_start = pd.Timestamp(f"{year}-01-01")
        yr_end = pd.Timestamp(f"{year}-12-31")
        ev = ev[(ev["End_dt"] >= yr_start) & (ev["Start_dt"] <= yr_end)]

        plotted_seasons = set()
        for _, row in ev.iterrows():
            s_doy = max(1, (row["Start_dt"] - yr_start).days + 1)
            e_doy = min(365, (row["End_dt"] - yr_start).days + 1)
            season = str(row.get("Season", "Bloom")).capitalize()
            color = SEASON_COLORS.get(season, "#ffd92f")
            lbl = f"{season} Bloom" if season not in plotted_seasons else None
            ax.axvspan(s_doy, e_doy, color=color, alpha=0.25, label=lbl, zorder=0)
            plotted_seasons.add(season)

    # 6. Reference lines & target year series
    ax.axhline(
        ann_val, color="dimgray", linestyle="--", linewidth=1.2,
        label=f"Annual Climatology ({ann_val:.2f})", zorder=2
    )
    ax.plot(
        clim["plot_x"], clim["clim"],
        color="black", linewidth=1.3, label=clim_label, zorder=3
    )

    marker = "o" if period == "M" else None
    ax.plot(
        sub_df["plot_x"], sub_df[var_name],
        color="#2ca02c", linewidth=2.5, marker=marker, markersize=5,
        label=f"{year} {period} {var_name}", zorder=4
    )

    # 7. Axes formatting
    get_month_ticks(label_style="letter", n_major=12, position="mid", ax=ax)
    ax.tick_params(axis="x", which="major", labelsize=11)

    resolved_ylim = get_default_ylim("CHL", period, ylim=ylim)
    if resolved_ylim is not None:
        ax.set_ylim(resolved_ylim)

    ax.set_ylabel(get_product_plot_info("CHL")["ylabel"], fontsize=12)
    ax.set_title(title or f"{subarea} — {year} {period} Chlorophyll-a", fontsize=14, pad=10)
    ax.legend(frameon=True, facecolor="white", framealpha=0.85, fontsize=9, loc="upper center", ncol=2)
    ax.tick_params(axis="both", which="major", direction="out", length=5)

    plt.tight_layout()

    if save_path:
        if os.path.dirname(save_path):
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
        print(f"💾 Saved: {save_path}")

    if show:
        plt.show()
    else:
        plt.close(fig)

    return fig


def _run_chl_by_year(dataset, shapefile, output_dir, period="D7",
                     clim_range=None, clim_stat="median",
                     subareas=None, years=None, var_name="CHL_Median",
                     shading="p10_p90", show_blooms=False, ylim=None,
                     dpi=300, overwrite=False, show=False, verbose=False, **kwargs):
    """
    Purpose:
        Batch handler for the 'chl_by_year' plot type. Loads extracted CHL STATS data
        (and optional PHYTOBLOOMS EVENTS data) and saves one PNG per subarea and year.

    Input Parameters:
        dataset (str): Dataset name (e.g., 'OCCCI').
        shapefile (str): Shapefile/region tag used in extracted CSV filenames.
        output_dir (str or None): Base directory for saved PNGs (auto-resolved if None).
        period (str, optional): Period code (e.g., 'D7', 'W', 'M'). Default is 'D7'.
        clim_range (tuple of int, optional): Baseline `(start_year, end_year)` range. Default is None.
        clim_stat (str, optional): Climatology center statistic ('median' or 'mean'). Default is 'median'.
        subareas (str or list of str, optional): Subarea filter. Default is None.
        years (int or list of int, optional): Year filter. Default is None.
        var_name (str, optional): Target CHL column name. Default is 'CHL_Median'.
        shading (str or None, optional): Climatology shading mode. Default is 'p10_p90'.
        show_blooms (bool, optional): If True, overlays seasonal bloom windows when available. Default is False.
        ylim (tuple, str, or None, optional): Y-axis limit override. Default is None.
        dpi (int, optional): Output PNG resolution. Default is 300.
        overwrite (bool, optional): If True, overwrites existing PNGs. Default is False.
        show (bool, optional): If True, displays figures interactively. Default is False.
        verbose (bool, optional): If True, prints verbose loading/skip status. Default is False.
        **kwargs: Additional keyword arguments accepted for registry compatibility.

    Returns:
        dict: Summary dictionary with keys 'created', 'skipped', and 'output_dir'.
    """
    period = period.upper().strip()
    resolved_clim_range = clim_range or get_default_climatology_range(dataset=dataset)

    # 1. Load target period data
    _, data_df, data_path = load_extracted_csv(
        prod="CHL", period=period, dataset=dataset, shapefile=shapefile,
        data_type="STATS", required=True, return_path=True, verbose=verbose
    )

    # 2. Optional bloom events (try matching period first, then fall back to D7)
    events_df = None
    if show_blooms:
        _, events_df = load_extracted_csv(
            prod="PHYTOBLOOMS", period=period, dataset=dataset, shapefile=shapefile,
            data_type="EVENTS", required=False, verbose=verbose
        )
        if events_df is None and period != "D7":
            _, events_df = load_extracted_csv(
                prod="PHYTOBLOOMS", period="D7", dataset=dataset, shapefile=shapefile,
                data_type="EVENTS", required=False, verbose=verbose
            )

    # 3. Resolve target subareas and years
    target_subareas, target_years = resolve_subareas_and_years(
        data_df, subareas=subareas, years=years, date_col="Date"
    )

    # 4. Loop and save PNGs
    base_output_dir = output_dir or os.path.join(os.path.dirname(data_path), "PLOTS")
    plot_dir = os.path.join(base_output_dir, f"{period}_CHL_BY_YEAR")
    os.makedirs(plot_dir, exist_ok=True)

    created, skipped = 0, 0
    bloom_tag = "_blooms" if (show_blooms and events_df is not None) else ""

    for sa in target_subareas:
        for yr in target_years:
            fname = f"{period}-{dataset}-CHL-{sa}-{yr}-{shading or 'noshade'}{bloom_tag}.png"
            save_path = os.path.join(plot_dir, fname)

            if os.path.exists(save_path) and not overwrite:
                skipped += 1
                if verbose:
                    print(f"  ⏭️ Skipped (exists): {fname}")
                continue

            fig = plot_chl_by_year(
                data_df=data_df,
                subarea=sa,
                year=yr,
                period=period,
                var_name=var_name,
                clim_range=resolved_clim_range,
                clim_stat=clim_stat,
                shading=shading,
                events_df=events_df,
                show_blooms=show_blooms,
                ylim=ylim,
                save_path=save_path,
                dpi=dpi,
                show=show,
            )
            if fig is not None:
                created += 1

    return {"created": created, "skipped": skipped, "output_dir": plot_dir}

DEFAULT_HIGHLIGHT_COLORS = [
    "#ff7f0e",  # orange
    "#2ca02c",  # green
    "#9467bd",  # purple
    "#17becf",  # cyan
    "#8c564b",  # brown
    "#e377c2",  # pink
]

def plot_all_years(
    data_df,
    subarea,
    prod="CHL",
    period="W",
    var_name=None,
    clim_range=None,           # (start_year, end_year); None uses all years in data_df
    clim_stat="median",        # "median" or "mean"
    shading="p10_p90",         # "stdev", "minmax", or None
    current_year=None,         # Defaults to latest year in data_df
    prev_year=None,            # Defaults to current_year - 1
    highlight_years=None,      # int, list of int, or dict {2012: "#ff7f0e"}
    highlight_colors=None,     # Optional list of colors for highlight_years
    background_style="grey",   # "grey" or "pastel"
    prev_color="#1f77b4",      # Bold blue for previous year
    current_color="#d62728",   # Bold red for current year
    ylim=None,                 # (ymin, ymax), "auto", or None (default + auto-expand if exceeded)
    title=None,
    save_path=None,
    dpi=300,
    show=True,
):
    """
    Purpose:
        Plots all available years for a single subarea and product on a 1-365 day-of-year
        x-axis. Draws earlier years in light grey or pastel colors, the climatology in bold
        black (with optional variability shading), optional historical highlight years,
        the previous year in bold blue, and the current year in bold red.

    Input Parameters:
        data_df (pd.DataFrame): Multi-year extracted time-series DataFrame.
        subarea (str): Target subarea name (e.g., 'GB', 'GOM', 'MAB').
        prod (str, optional): Logical product code (e.g., 'CHL', 'SST', 'PP'). Default is 'CHL'.
        period (str, optional): Period code (e.g., 'D', 'D7', 'W', 'M'). Default is 'W'.
        var_name (str, optional): Target data column name. Defaults to `f"{prod}_Median"`. Default is None.
        clim_range (tuple of int, optional): Baseline `(start_year, end_year)` range. Default is None.
        clim_stat (str, optional): Climatology center statistic ('median' or 'mean'). Default is 'median'.
        shading (str or None, optional): Climatology shading mode. Default is 'p10_p90'.
        current_year (int, optional): Year to highlight in bold red. Defaults to latest year in data. Default is None.
        prev_year (int, optional): Year to highlight in bold blue. Defaults to `current_year - 1`. Default is None.
        highlight_years (int, list of int, or dict, optional): Additional year(s) or `{year: color}`
            mapping to highlight. Default is None.
        highlight_colors (list of str, optional): Custom color palette for `highlight_years`. Default is None.
        background_style (str, optional): Background line style, 'grey' or 'pastel'. Default is 'grey'.
        prev_color (str, optional): Line color for `prev_year`. Default is '#1f77b4'.
        current_color (str, optional): Line color for `current_year`. Default is '#d62728'.
        ylim (tuple, str, or None, optional): Explicit `(ymin, ymax)`, 'auto', or None for defaults. Default is None.
        title (str, optional): Custom figure title. Default is None.
        save_path (str, optional): File path to save the output PNG. Default is None.
        dpi (int, optional): Output PNG resolution. Default is 300.
        show (bool, optional): If True, displays the figure interactively; otherwise closes it. Default is True.

    Returns:
        matplotlib.figure.Figure or None: Generated Figure object, or None if no data exist.

    Examples:
        # Overlay all weekly SST years for GB highlighting 2012
        fig = plot_all_years(data_df, subarea="GB", prod="SST", period="W", highlight_years=[2012])
    """
    prod = prod.upper().strip()
    period = period.upper().strip()
    var_name = var_name or f"{prod}_Median"

    sa_df = data_df[data_df["subarea"] == subarea].copy()
    if sa_df.empty:
        print(f"⚠️ No {period} {prod} data found for {subarea}. Skipping.")
        return None

    sa_df["Date_dt"] = pd.to_datetime(sa_df["Date"])
    sa_df["Year"] = sa_df["Date_dt"].dt.year
    sa_df["plot_x"] = assign_plot_x(sa_df, period)

    all_years = sorted(sa_df["Year"].dropna().astype(int).unique())
    if not all_years:
        return None

    # Determine highlighted years
    curr_yr = int(current_year) if current_year is not None else all_years[-1]
    prev_yr = int(prev_year) if prev_year is not None else (curr_yr - 1)

    # Normalize highlight_years -> dict {year: color}
    hl_map = {}
    if highlight_years is not None:
        palette = highlight_colors or DEFAULT_HIGHLIGHT_COLORS
        if isinstance(highlight_years, dict):
            hl_map = {int(y): c for y, c in highlight_years.items()}
        else:
            yr_list = [highlight_years] if isinstance(highlight_years, (int, np.integer)) else list(highlight_years)
            for i, y in enumerate(yr_list):
                hl_map[int(y)] = palette[i % len(palette)]

    # Exclude curr_yr, prev_yr, and highlight_years from background lines
    special_years = {curr_yr, prev_yr} | set(hl_map.keys())
    bg_years = [y for y in all_years if y not in special_years]

    # Compute temporal climatology
    clim, _, (c_y1, c_y2) = compute_temporal_climatology(
        sa_df, period=period, var_name=var_name, clim_range=clim_range, clim_stat=clim_stat
    )

    # Pull product title & units from LUT_Products
    pinfo = get_product_plot_info(prod)

    fig, ax = plt.subplots(figsize=(10, 6))
    marker = "o" if period == "M" else None

    # 1. Background (earlier) years
    if background_style == "pastel" and bg_years:
        cmap = plt.cm.get_cmap("Pastel1", max(len(bg_years), 3))
        for idx, yr in enumerate(bg_years):
            yr_df = sa_df[sa_df["Year"] == yr].sort_values("plot_x")
            lbl = f"Other Years ({bg_years[0]}–{bg_years[-1]})" if idx == 0 else None
            ax.plot(yr_df["plot_x"], yr_df[var_name], color=cmap(idx % cmap.N),
                    linewidth=1.0, alpha=0.85, label=lbl, zorder=1)
    else:
        for idx, yr in enumerate(bg_years):
            yr_df = sa_df[sa_df["Year"] == yr].sort_values("plot_x")
            lbl = f"Other Years ({bg_years[0]}–{bg_years[-1]})" if idx == 0 else None
            ax.plot(yr_df["plot_x"], yr_df[var_name], color="lightgray",
                    linewidth=0.9, alpha=0.8, label=lbl, zorder=1)

    # 2a. Optional climatology shading (Temporal SD or Min–Max)
    plot_climatology_shading(ax, clim, shading=shading, clim_label=f"Climatology ({c_y1}–{c_y2})",
                             prod=prod, color="dimgray", alpha=0.22, zorder=2)

    # 2b. Climatology (bold black)
    ax.plot(
        clim["plot_x"], clim["clim"],
        color="black", linewidth=2.2,
        label=f"Climatology ({c_y1}–{c_y2})", zorder=3
    )

    # 2b. Additional highlighted years (e.g., 2012 heatwave)
    for hl_yr, hl_col in hl_map.items():
        if hl_yr in (curr_yr, prev_yr):
            continue
        if hl_yr in all_years:
            hl_df = sa_df[sa_df["Year"] == hl_yr].sort_values("plot_x")
            ax.plot(
                hl_df["plot_x"], hl_df[var_name],
                color=hl_col, linewidth=2.0, marker=marker, markersize=4,
                label=str(hl_yr), zorder=3.5
            )
        else:
            print(f"⚠️ Highlight year {hl_yr} not found in {subarea} {period} {prod} data.")

    # 3. Previous year (bold)
    if prev_yr in all_years:
        p_df = sa_df[sa_df["Year"] == prev_yr].sort_values("plot_x")
        ax.plot(
            p_df["plot_x"], p_df[var_name],
            color=prev_color, linewidth=2.2, marker=marker, markersize=4,
            label=str(prev_yr), zorder=4
        )

    # 4. Current year (bold)
    if curr_yr in all_years:
        c_df = sa_df[sa_df["Year"] == curr_yr].sort_values("plot_x")
        ax.plot(
            c_df["plot_x"], c_df[var_name],
            color=current_color, linewidth=2.6, marker=marker, markersize=5,
            label=str(curr_yr), zorder=5
        )

    # 5. Axes formatting
    get_month_ticks(label_style="letter", n_major=12, position="mid", ax=ax)
    ax.tick_params(axis="x", which="major", labelsize=11)

    resolved_ylim = get_default_ylim(prod, period, ylim=ylim)
    if resolved_ylim is not None:
        ymin, ymax = resolved_ylim
        # Auto-expand upper limit if using default (ylim=None) and data exceeds ymax
        if ylim is None:
            data_max = float(sa_df[var_name].max())
            if data_max > ymax:
                # Add ~10% headroom and round up to the nearest 0.5
                ymax = np.ceil((data_max * 1.10) * 2) / 2.0
        ax.set_ylim(ymin, ymax)

    ax.set_ylabel(pinfo["ylabel"], fontsize=12)
    ax.set_title(title or f"{subarea} — {period} {pinfo['title']} ({all_years[0]}–{all_years[-1]})", fontsize=14, pad=10)
    ax.legend(frameon=True, facecolor="white", framealpha=0.85, fontsize=9, loc="upper center", ncol=2)
    ax.tick_params(axis="both", which="major", direction="out", length=5)

    plt.tight_layout()

    if save_path:
        if os.path.dirname(save_path):
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
        print(f"💾 Saved: {save_path}")

    if show:
        plt.show()
    else:
        plt.close(fig)

    return fig


def _run_all_years(dataset, shapefile, output_dir, prod="CHL", period="W",
                   clim_range=None, clim_stat="median", shading="p10_p90",
                   subareas=None, years=None, var_name=None,
                   current_year=None, prev_year=None,
                   highlight_years=None, highlight_colors=None,
                   background_style="grey", ylim=None,
                   dpi=300, overwrite=False, show=False, verbose=False, **kwargs):    
    """
    Purpose:
        Batch handler for the 'all_years' plot type. Generates one PNG per resolved
        variable and subarea for any product and period.

    Input Parameters:
        dataset (str): Dataset name (e.g., 'OCCCI', 'ACSPO').
        shapefile (str): Shapefile/region tag used in extracted CSV filenames.
        output_dir (str or None): Base directory for saved PNGs (auto-resolved if None).
        prod (str, optional): Logical product code (e.g., 'CHL', 'SST', 'PP'). Default is 'CHL'.
        period (str, optional): Period code (e.g., 'D', 'D7', 'W', 'M'). Default is 'W'.
        clim_range (tuple of int, optional): Baseline `(start_year, end_year)` range. Default is None.
        clim_stat (str, optional): Climatology center statistic ('median' or 'mean'). Default is 'median'.
        shading (str or None, optional): Climatology shading mode. Default is 'p10_p90'.
        subareas (str or list of str, optional): Subarea filter. Default is None.
        years (int or list of int, optional): Optional year subset filter. Default is None.
        var_name (str or list of str, optional): Explicit variable(s) to plot; auto-discovers all if None. Default is None.
        current_year (int, optional): Year highlighted in bold red. Default is None.
        prev_year (int, optional): Year highlighted in bold blue. Default is None.
        highlight_years (int, list of int, or dict, optional): Additional highlighted year(s). Default is None.
        highlight_colors (list of str, optional): Custom colors for `highlight_years`. Default is None.
        background_style (str, optional): Background line style ('grey' or 'pastel'). Default is 'grey'.
        ylim (tuple, str, or None, optional): Y-axis limit override. Default is None.
        dpi (int, optional): Output PNG resolution. Default is 300.
        overwrite (bool, optional): If True, overwrites existing PNGs. Default is False.
        show (bool, optional): If True, displays figures interactively. Default is False.
        verbose (bool, optional): If True, prints verbose loading/skip status. Default is False.
        **kwargs: Additional keyword arguments accepted for registry compatibility.

    Returns:
        dict: Summary dictionary with keys 'created', 'skipped', and 'output_dir'.
    """
    prod = prod.upper().strip()
    period = period.upper().strip()
    resolved_clim_range = clim_range or get_default_climatology_range(dataset=dataset)

    _, data_df, data_path = load_extracted_csv(
        prod=prod, period=period, dataset=dataset, shapefile=shapefile,
        data_type="STATS", required=True, return_path=True, verbose=verbose
    )

    # Optional year subsetting if the user passed `years`
    if years is not None:
        req_yrs = [years] if isinstance(years, int) else [int(y) for y in years]
        data_df = data_df[pd.to_datetime(data_df["Date"]).dt.year.isin(req_yrs)].copy()

    target_subareas, _ = resolve_subareas_and_years(
        data_df, subareas=subareas, years=None, date_col="Date"
    )

    base_output_dir = output_dir or os.path.join(os.path.dirname(data_path), "PLOTS")
    plot_dir = os.path.join(base_output_dir, f"{period}_{prod}_ALL_YEARS")
    os.makedirs(plot_dir, exist_ok=True)

    # Optional filename tag for highlighted years
    if highlight_years is None:
        hl_tag = ""
    elif isinstance(highlight_years, dict):
        hl_tag = "_hl" + "_".join(str(y) for y in sorted(highlight_years.keys()))
    elif isinstance(highlight_years, (int, np.integer)):
        hl_tag = f"_hl{highlight_years}"
    else:
        hl_tag = "_hl" + "_".join(str(y) for y in sorted(highlight_years))

    target_vars = resolve_plot_vars(data_df, prod=prod, var_name=var_name)
    pinfo = get_product_plot_info(prod)

    created, skipped = 0, 0
    for var_label, col_name in target_vars:
        var_title_tag = f" ({var_label})" if len(target_vars) > 1 or var_label != prod else ""

        for sa in target_subareas:
            fname = f"{period}-{dataset}-{var_label}-{sa}-ALL_YEARS-{background_style}{hl_tag}.png"
            save_path = os.path.join(plot_dir, fname)

            if os.path.exists(save_path) and not overwrite:
                skipped += 1
                if verbose:
                    print(f"  ⏭️ Skipped (exists): {fname}")
                continue

            fig = plot_all_years(
                data_df=data_df,
                subarea=sa,
                prod=prod,
                period=period,
                var_name=col_name,
                clim_range=resolved_clim_range,
                clim_stat=clim_stat,
                shading=shading,
                current_year=current_year,
                prev_year=prev_year,
                highlight_years=highlight_years,
                highlight_colors=highlight_colors,
                background_style=background_style,
                ylim=ylim,
                title=f"{sa} — {period} {pinfo['title']}{var_title_tag}",
                save_path=save_path,
                dpi=dpi,
                show=show,
            )
            if fig is not None:
                created += 1

    return {"created": created, "skipped": skipped, "output_dir": plot_dir}


def run_plotting_pipeline(
    dataset,
    shapefile,
    plot_types="chl_by_year",
    years=None,
    subareas=None,
    output_dir=None,
    overwrite=False,
    dpi=300,
    show=False,
    verbose=False,
    **kwargs,
):
    """
    Purpose:
        Main wrapper to locate extracted CSVs, filter by subareas/years, and
        generate one or more batch plot types saved as PNGs.

    Input Parameters:
        dataset (str): Dataset name (e.g., 'OCCCI', 'ACSPO').
        shapefile (str): Shapefile/region tag used in extracted CSV filenames (e.g., 'NES_EPU_NOESTUARIES').
        plot_types (str or list of str, optional): One or more registered plot type names
            (or 'all' to run every registered plot). Default is 'chl_by_year'.
        years (int, list of int, or None, optional): Years to plot. If None, loops through all
            years present in the extracted file. Default is None.
        subareas (str, list of str, or None, optional): Subareas to plot. If None, loops through
            all subareas present in the extracted file. Default is None.
        output_dir (str, optional): Base directory for saved PNGs. Defaults to
            `<figures_path>/<dataset>/<shapefile>` (or `./figures/<dataset>/<shapefile>` if not set in `env`).
        overwrite (bool, optional): If False, skips PNGs that already exist on disk. Default is False.
        dpi (int, optional): Output PNG resolution. Default is 300.
        show (bool, optional): If True, displays each figure interactively. Default is False.
        verbose (bool, optional): If True, prints file loading and skip/create status. Default is False.
        **kwargs: Plot-specific options forwarded to the handler (e.g., `period='D7'`,
            `clim_period='DOY'`, `shading='stdev'`, `show_blooms=True`, `var_name='CHL_Median'`).

    Returns:
        dict: Summary dictionary keyed by plot type with counts of created/skipped files
            and the output directory path.

    Examples:
        # 1. All years & all subareas for 7-day running chlorophyll with bloom periods
        run_plotting_pipeline(dataset="OCCCI", shapefile="NES_EPU_NOESTUARIES", plot_types="chl_by_year",
            period="D7", shading="stdev", show_blooms=True, verbose=True)

        # 2. Specific years and subareas for monthly chlorophyll, overwriting existing PNGs
        run_plotting_pipeline(dataset="OCCCI", shapefile="NES_EPU_NOESTUARIES", plot_types="chl_by_year",
            period="M", years=[2024, 2025], subareas=["GB", "GOM"], shading="minmax", overwrite=True)
        
        # 3. Weekly CHL across all years (highlights 2025 & 2026 in bold, earlier years in grey)
        run_plotting_pipeline(dataset="OCCCI", shapefile="NES_EPU_NOESTUARIES", plot_types="all_years",
            prod="CHL", period="W", subareas=["GB", "GOM", "MAB"], background_style="grey",   # or "pastel", overwrite=True)

        # 4. Daily SST across all years (auto-pulls "Temperature (°C)" from LUT_Products)
        run_plotting_pipeline(dataset="ACSPO", shapefile="NES_EPU_NOESTUARIES", plot_types="all_years",
            prod="SST", period="D", background_style="pastel")
        
        # 5. Monthly CHL trends across all EPUs (OLS regression, p < 0.05)
        run_plotting_pipeline(dataset="OCCCI", shapefile="NES_EPU_NOESTUARIES", plot_types="monthly_trends",
            prod="CHL",trend_method="ols", alpha=0.05, overwrite=True)
            # or "theil_sen" for non-parametric Mann-Kendall/Theil-Sen

        # 6. Monthly SST trends with custom y-axis range
        run_plotting_pipeline(dataset="ACSPO", shapefile="NES_EPU_NOESTUARIES", plot_types="monthly_trends",
            prod="SST", trend_method="theil_sen", ylim=(0, 26),overwrite=True)

        # 7. # Composite PNG per year stacking MAB, GB, GOM (0.0–1.0 fraction)
        run_plotting_pipeline(dataset="OCCCI", shapefile="NES_EPU_NOESTUARIES", plot_types="psc_fractions", 
            period="W", years=[2024, 2025], subareas=["MAB", "GB", "GOM"], composite=True,        # False for individual, True for composite, "both" for both
            as_percent=False,      # True for 0–100% y-axis
            overwrite=True)
    """
    dataset = dataset.upper().strip()

    if plot_types == "all":
        requested_plots = list(PLOT_REGISTRY.keys())
    elif isinstance(plot_types, str):
        requested_plots = [plot_types]
    else:
        requested_plots = list(plot_types)

    print("=" * 70)
    print(f"📈 PLOTTING PIPELINE | Dataset: {dataset} | Shapefile: {shapefile}")
    print(f"📁 Output Dir: {output_dir or 'Auto (<extracted_data_dir>/PLOTS)'}")
    print(f"🎨 Plot Types: {', '.join(requested_plots)}")
    print("=" * 70)

    summary = {}
    for ptype in requested_plots:
        handler = PLOT_REGISTRY.get(ptype)
        if handler is None:
            print(f"⚠️ Unknown plot_type '{ptype}'. Available: {list(PLOT_REGISTRY.keys())}")
            continue

        print(f"\n▶️ Running plot type: {ptype}")
        res = handler(
            dataset=dataset,
            shapefile=shapefile,
            output_dir=output_dir,
            subareas=subareas,
            years=years,
            dpi=dpi,
            overwrite=overwrite,
            show=show,
            verbose=verbose,
            **kwargs,
        )
        summary[ptype] = res
        print(f"  ✅ {ptype}: {res['created']} created, {res['skipped']} skipped -> {res['output_dir']}")

    return summary

PLOT_REGISTRY = {
    "chl_by_year":    _run_chl_by_year,
    "all_years":      _run_all_years,
    "monthly_trends": _run_monthly_trends,
    "psc_fractions":  _run_psc_fractions,
}
