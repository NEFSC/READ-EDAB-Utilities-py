import os
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.colors as mcolors
import matplotlib.ticker as mticker
import seaborn as sns
from scipy.stats import linregress
from utilities import get_extracted_files, read_nccsv

"""
Purpose:
    PLOT_PHYTOBLOOMS computes interannual OLS linear trends and generates individual
    and composite diagnostic panel figures for seasonal phytoplankton bloom metrics
    (initiation, peak, termination, duration, integrated chlorophyll, and maximum
    chlorophyll).

Main Functions:
    - plot_bloom_metrics: Flexible plotting function supporting individual figures and four composite layouts ('season_region', 'metric', 'metric_season', 'metric_region').
    - plot_bloom_heatmap: Generates a biological-year (July-June) monthly integrated chlorophyll heatmap overlaid with bloom duration bars.
    - run_bloom_trend_analysis: Computes trend statistics across all subareas and seasons and saves 6-panel diagnostic figures and a summary CSV.
    - compute_bloom_trends: Computes OLS linear trend statistics (slope, R^2, p-value, significance) for all six bloom metrics.
    - plot_seasonal_bloom_trends: Generates a 2x3 panel plot of seasonal bloom metrics with OLS trend lines, 95% confidence bands, and p-value annotations.

Helper Functions:
    - _load_bloom_events: Locates and loads the extracted PHYTOBLOOMS EVENTS NCCSV on the fly via get_extracted_files() and read_nccsv().
    - _load_bloom_annual: Locates and loads the extracted PHYTOBLOOMS ANNUAL NCCSV on the fly via get_extracted_files() and read_nccsv().
    - _split_events_by_bio_year: Splits bloom events crossing June 30 / July 1 and normalizes dates onto a July-June dummy axis.
    - _prepare_seasonal_events: Filters bloom events to a single (subarea, season) and computes unwrapped continuous DOYs for cross-year blooms.
    - _resolve_metric_specs: Resolves user-supplied metric names or aliases into matching BLOOM_METRIC_SPECS tuples.
    - _compute_year_ticks: Computes full year tick positions and 3-year labeled tick positions for consistent x-axis formatting.
    - _draw_bloom_metric_panel: Draws a single scatter + OLS regression + 95% CI + p-value panel onto a Matplotlib Axes.
    - _finalize_figure: Applies layout adjustments, optional PNG saving, and show/close handling.

Constants:
    - SEASON_COLORS: Color palette mapping bloom seasons ('Spring', 'Summer', 'Fall', 'Winter') to hex colors.
    - BLOOM_METRIC_SPECS: Ordered specification list of `(column, title, ylabel, is_doy)` tuples for the 6 bloom metrics.
    - METRIC_ALIASES: Shorthand alias lookup mapping lowercase keywords (e.g., 'duration', 'initiation') to canonical column names.

Copyright:
    Copyright (C) 2026, Department of Commerce, National Oceanic and Atmospheric Administration, National Marine Fisheries Service,
    Northeast Fisheries Science Center, Narragansett Laboratory.
    This software may be used, copied, or redistributed as long as it is not sold and this copyright notice is reproduced on each copy made.
    This routine is provided AS IS without any express or implied warranties whatsoever.

Author:
    This program was written on December 10, 2026 by Kimberly J. W. Hyde, Northeast Fisheries Science Center | NOAA Fisheries | U.S. Department of Commerce, 28 Tarzwell Dr, Narragansett, RI 02882

Modification History:
    Dec 10, 2026 - KJWH: Initial creation with unwrapped DOY handling, OLS trend summaries, and 2x3 seasonal bloom trend figures.
    Dec 14, 2026 - KJWH: Standardized module header and all function docstrings (Purpose, Input Parameters, Returns, Examples)
                         to match NOAA/NEFSC documentation style.
    Dec 15, 2026 - KJWH: Added plot_bloom_metrics() and shared panel-drawing helpers to support individual figures and
                         four composite grouping modes ('season_region', 'metric', 'metric_season', 'metric_region').
                         Added on-the-fly extracted file discovery via get_extracted_files() using region_name in
                         plot_bloom_metrics() and run_bloom_trend_analysis().
                         Added plot_bloom_heatmap(), _load_bloom_annual(), and _split_events_by_bio_year() to recreate
                         the biological-year (July-June) bloom duration and magnitude heatmap using package utilities.
"""


# --- SHARED CONSTANTS ---

SEASON_COLORS = {
    'Spring': '#2ca02c',   # green
    'Summer': '#1f77b4',   # blue
    'Fall':   '#ff8c00',   # dark orange (matches original Fall plot)
    'Winter': '#6a5acd',   # slate blue
}

BLOOM_METRIC_SPECS = [
    ('Start_DOY_Unwrapped', 'Bloom Initiation',       'DOY',                                         True),
    ('Peak_DOY_Unwrapped',  'Bloom Peak',             'DOY',                                         True),
    ('End_DOY_Unwrapped',   'Bloom Termination',      'DOY',                                         True),
    ('Duration_Days',       'Duration',               'Duration (Days)',                             False),
    ('Integrated_CHL',      'Integrated Chlorophyll', r'Integrated Chlorophyll ($mg/m^3 \cdot days$)', False),
    ('Max_CHL',             'Maximum Chlorophyll',    r'Chlorophyll concentration ($mg/m^3$)',        False),
]

METRIC_ALIASES = {
    'initiation':       'Start_DOY_Unwrapped',
    'start':            'Start_DOY_Unwrapped',
    'start_doy':        'Start_DOY_Unwrapped',
    'bloom initiation': 'Start_DOY_Unwrapped',
    'peak':             'Peak_DOY_Unwrapped',
    'peak_doy':         'Peak_DOY_Unwrapped',
    'bloom peak':       'Peak_DOY_Unwrapped',
    'termination':      'End_DOY_Unwrapped',
    'end':              'End_DOY_Unwrapped',
    'end_doy':          'End_DOY_Unwrapped',
    'bloom termination': 'End_DOY_Unwrapped',
    'duration':         'Duration_Days',
    'duration_days':    'Duration_Days',
    'integrated_chl':   'Integrated_CHL',
    'integrated chlorophyll': 'Integrated_CHL',
    'magnitude':        'Integrated_CHL',
    'max_chl':          'Max_CHL',
    'maximum chlorophyll': 'Max_CHL',
    'amplitude':        'Max_CHL',
}


# --- DATA PREPARATION & PANEL HELPERS ---

def _load_bloom_events(events_df=None, region_name=None, dataset='OCCCI', period='D7', verbose=False):
    """
    Purpose:
        Resolves the phytoplankton bloom events DataFrame either from an already-loaded
        DataFrame (`events_df`) or by locating and reading the extracted PHYTOBLOOMS
        EVENTS NCCSV on the fly using `get_extracted_files()` and `read_nccsv()`.

    Input Parameters:
        events_df (pd.DataFrame or None, optional): Pre-loaded bloom events DataFrame. Default is None.
        region_name (str or None, optional): Extraction region/shapefile name (e.g.,
            'NES_EPU_NOESTUARIES') used to locate the extracted CSV when `events_df` is None. Default is None.
        dataset (str, optional): Dataset name passed to `get_extracted_files()`. Default is 'OCCCI'.
        period (str, optional): Period code passed to `get_extracted_files()`. Default is 'D7'.
        verbose (bool, optional): If True, prints file discovery and loading details. Default is False.

    Returns:
        tuple: `(df, filepath)` where `df` is the loaded bloom events DataFrame and
            `filepath` is the resolved CSV path (or None if `events_df` was passed directly).
    """
    if events_df is not None:
        return events_df, None

    if not region_name:
        raise ValueError("Provide either 'region_name' (e.g., 'NES_EPU_NOESTUARIES') or a pre-loaded 'events_df'.")

    dataset = dataset.upper().strip()
    period = period.upper().strip()

    files = get_extracted_files(
        dataset=dataset,
        region_name=region_name,
        prod="PHYTOBLOOMS",
        period=period,
        data_type="EVENTS",
        verbose=verbose,
    )
    if not files:
        raise FileNotFoundError(
            f"❌ No extracted PHYTOBLOOMS EVENTS CSV found for dataset='{dataset}', "
            f"region_name='{region_name}', period='{period}'."
        )

    filepath = files[0]
    if verbose:
        print(f"  📖 Loading bloom events: {os.path.basename(filepath)}")
    _, df = read_nccsv(filepath)
    return df, filepath


def _load_bloom_annual(annual_df=None, region_name=None, dataset='OCCCI', period='D7', verbose=False):
    """
    Purpose:
        Resolves the annual phytoplankton bloom summary DataFrame either from an
        already-loaded DataFrame (`annual_df`) or by locating and reading the extracted
        PHYTOBLOOMS ANNUAL NCCSV on the fly using `get_extracted_files()` and `read_nccsv()`.

    Input Parameters:
        annual_df (pd.DataFrame or None, optional): Pre-loaded annual bloom summary DataFrame. Default is None.
        region_name (str or None, optional): Extraction region/shapefile name (e.g.,
            'NES_EPU_NOESTUARIES') used to locate the extracted CSV when `annual_df` is None. Default is None.
        dataset (str, optional): Dataset name passed to `get_extracted_files()`. Default is 'OCCCI'.
        period (str, optional): Period code passed to `get_extracted_files()`. Default is 'D7'.
        verbose (bool, optional): If True, prints file discovery and loading details. Default is False.

    Returns:
        tuple: `(df, filepath)` where `df` is the loaded annual summary DataFrame and
            `filepath` is the resolved CSV path (or None if `annual_df` was passed directly).
    """
    if annual_df is not None:
        return annual_df, None

    if not region_name:
        raise ValueError("Provide either 'region_name' (e.g., 'NES_EPU_NOESTUARIES') or a pre-loaded 'annual_df'.")

    dataset = dataset.upper().strip()
    period = period.upper().strip()

    files = get_extracted_files(
        dataset=dataset,
        region_name=region_name,
        prod="PHYTOBLOOMS",
        period=period,
        data_type="ANNUAL",
        verbose=verbose,
    )
    if not files:
        raise FileNotFoundError(
            f"❌ No extracted PHYTOBLOOMS ANNUAL CSV found for dataset='{dataset}', "
            f"region_name='{region_name}', period='{period}'."
        )

    filepath = files[0]
    if verbose:
        print(f"  📖 Loading annual bloom summary: {os.path.basename(filepath)}")
    _, df = read_nccsv(filepath)
    return df, filepath


def _split_events_by_bio_year(events_df, min_year=None, max_year=None):
    """
    Purpose:
        Normalizes bloom event start/end dates onto a biological-year (July 1 - June 30)
        axis mapped to the canonical dummy year span `2023-07-01` through `2024-06-30`.
        Events that span across June 30 / July 1 are cleanly split into separate
        biological-year segments.

    Input Parameters:
        events_df (pd.DataFrame): Bloom events DataFrame for a single subarea, containing
            `Start_Date`/`End_Date`/`Duration_Days` (or legacy `Start_date`/`End_date`/`Total_duration`).
        min_year (int or None, optional): Minimum biological year to retain. Default is None.
        max_year (int or None, optional): Maximum biological year to retain. Default is None.

    Returns:
        pd.DataFrame: DataFrame with columns `['bio_year', 'norm_start', 'norm_end', 'duration']`
            ready for horizontal bar plotting.
    """
    if events_df is None or events_df.empty:
        return pd.DataFrame(columns=['bio_year', 'norm_start', 'norm_end', 'duration'])

    # Support both standardized and legacy column names
    cols_l = {c.lower(): c for c in events_df.columns}
    start_col = cols_l.get('start_date')
    end_col = cols_l.get('end_date')
    dur_col = cols_l.get('duration_days') or cols_l.get('total_duration')

    if not start_col or not end_col:
        raise KeyError("events_df must contain 'Start_Date' and 'End_Date' columns.")

    starts = pd.to_datetime(events_df[start_col])
    ends = pd.to_datetime(events_df[end_col])
    if dur_col:
        durations = pd.to_numeric(events_df[dur_col], errors='coerce').fillna(0.0).to_numpy()
    else:
        durations = (ends - starts).dt.days.fillna(0).to_numpy(dtype=float)

    rows = []
    for s_dt, e_dt, dur in zip(starts, ends, durations):
        if pd.isna(s_dt) or pd.isna(e_dt):
            continue

        s_bio = s_dt.year if s_dt.month >= 7 else s_dt.year - 1
        e_bio = e_dt.year if e_dt.month >= 7 else e_dt.year - 1

        for bio_yr in range(s_bio, e_bio + 1):
            if min_year is not None and bio_yr < min_year:
                continue
            if max_year is not None and bio_yr > max_year:
                continue

            seg_start = s_dt if bio_yr == s_bio else pd.Timestamp(year=bio_yr, month=7, day=1)
            seg_end = e_dt if bio_yr == e_bio else pd.Timestamp(year=bio_yr + 1, month=6, day=30)

            dummy_s_yr = 2023 if seg_start.month >= 7 else 2024
            dummy_e_yr = 2023 if seg_end.month >= 7 else 2024

            # Clamp Feb 29 to Feb 28 if mapping onto non-leap dummy year (2024 is leap, 2023 is not)
            norm_start = pd.Timestamp(year=dummy_s_yr, month=seg_start.month, day=seg_start.day)
            norm_end = pd.Timestamp(year=dummy_e_yr, month=seg_end.month, day=seg_end.day)

            rows.append({
                'bio_year': int(bio_yr),
                'norm_start': norm_start,
                'norm_end': norm_end,
                'duration': float(dur),
            })

    return pd.DataFrame(rows)


def _prepare_seasonal_events(events_df, subarea, season, year_col='Year',
                             year_range=None, dominant_only=False):
    """
    Purpose:
        Filters `events_df` to a single `(subarea, season)` and computes continuous
        (unwrapped) Day-of-Year values so Fall/Winter blooms crossing December 31
        plot cleanly above DOY 365.

    Input Parameters:
        events_df (pd.DataFrame): Bloom events DataFrame returned by `detect_threshold_blooms()`.
        subarea (str): Target subarea name (e.g., 'GB', 'GOM', 'MAB').
        season (str): Target bloom season ('Spring', 'Summer', 'Fall', or 'Winter').
        year_col (str, optional): Column name representing the event year. Default is 'Year'.
        year_range (tuple of int, optional): Inclusive `(start_year, end_year)` filter. Default is None.
        dominant_only (bool, optional): If True, retains only the single largest bloom
            (by `Integrated_CHL`) per year. Default is False.

    Returns:
        pd.DataFrame: Filtered and sorted DataFrame with added `Start_DOY_Unwrapped`,
            `Peak_DOY_Unwrapped`, and `End_DOY_Unwrapped` columns.
    """
    sub = events_df[
        (events_df['subarea'] == subarea) &
        (events_df['Season'].str.lower() == season.lower())
    ].copy()

    if sub.empty:
        return sub

    if year_range is not None:
        sub = sub[(sub[year_col] >= year_range[0]) & (sub[year_col] <= year_range[1])]

    if sub.empty:
        return sub

    # Optional: keep only the single largest bloom per year
    if dominant_only:
        sub = (
            sub.sort_values('Integrated_CHL', ascending=False)
               .drop_duplicates(subset=[year_col])
               .sort_values(year_col)
        )

    # Unwrap DOYs relative to Start_Date's calendar year so cross-year blooms stay continuous
    s_dt = pd.to_datetime(sub['Start_Date'])
    p_dt = pd.to_datetime(sub['Peak_Date'])
    e_dt = pd.to_datetime(sub['End_Date'])

    ref_year_start = pd.to_datetime(s_dt.dt.year.astype(str) + '-01-01')
    sub['Start_DOY_Unwrapped'] = (s_dt - ref_year_start).dt.days + 1
    sub['Peak_DOY_Unwrapped']  = (p_dt - ref_year_start).dt.days + 1
    sub['End_DOY_Unwrapped']   = (e_dt - ref_year_start).dt.days + 1

    # For Fall blooms that actually start in Jan of the following year, shift by +365
    if season.lower() == 'fall':
        jan_shift = sub['Start_DOY_Unwrapped'] < 180
        sub.loc[jan_shift, ['Start_DOY_Unwrapped', 'Peak_DOY_Unwrapped', 'End_DOY_Unwrapped']] += 365

    return sub.sort_values(year_col).reset_index(drop=True)


def _resolve_metric_specs(metrics=None):
    """
    Purpose:
        Resolves user-specified metric names, column names, or shorthand aliases into
        an ordered list of `(col, title, ylabel, is_doy)` tuples from `BLOOM_METRIC_SPECS`.

    Input Parameters:
        metrics (str, list of str, or None, optional): Metric name(s) or alias(es)
            (e.g., 'duration', 'Duration_Days', ['initiation', 'peak']). If None, returns
            all six metrics in `BLOOM_METRIC_SPECS`. Default is None.

    Returns:
        list of tuple: Ordered list of matched `(col, title, ylabel, is_doy)` specifications.
    """
    if metrics is None:
        return list(BLOOM_METRIC_SPECS)

    req = [metrics] if isinstance(metrics, str) else list(metrics)
    spec_by_col = {spec[0].lower(): spec for spec in BLOOM_METRIC_SPECS}
    spec_by_title = {spec[1].lower(): spec for spec in BLOOM_METRIC_SPECS}

    resolved = []
    for item in req:
        key = str(item).strip().lower()
        canonical_col = METRIC_ALIASES.get(key)
        if canonical_col and canonical_col.lower() in spec_by_col:
            spec = spec_by_col[canonical_col.lower()]
        elif key in spec_by_col:
            spec = spec_by_col[key]
        elif key in spec_by_title:
            spec = spec_by_title[key]
        else:
            valid = [s[0] for s in BLOOM_METRIC_SPECS]
            raise ValueError(f"Unknown bloom metric '{item}'. Valid metrics: {valid} or aliases {sorted(METRIC_ALIASES.keys())}.")
        if spec not in resolved:
            resolved.append(spec)

    return resolved


def _compute_year_ticks(df, year_col='Year', year_range=None):
    """
    Purpose:
        Computes the full annual x-axis tick array and the 3-year labeled subset
        matching the standard bloom trend plot layout.

    Input Parameters:
        df (pd.DataFrame): DataFrame containing `year_col`.
        year_col (str, optional): Column name representing the event year. Default is 'Year'.
        year_range (tuple of int, optional): Optional `(yr_min, yr_max)` override. Default is None.

    Returns:
        tuple: `(all_years, labeled_years)` where `all_years` is a 1D NumPy int array
            and `labeled_years` is a set of integer years to label on the x-axis.
    """
    yr_min = int(year_range[0]) if year_range else int(df[year_col].min())
    yr_max = int(year_range[1]) if year_range else int(df[year_col].max())
    all_years = np.arange(yr_min, yr_max + 1)
    label_start = 1998 if yr_min <= 1998 <= yr_max else yr_min
    labeled_years = set(range(label_start, yr_max + 1, 3))
    return all_years, labeled_years


def _draw_bloom_metric_panel(
    ax,
    sub,
    col,
    title,
    ylabel,
    is_doy,
    plot_color,
    year_col='Year',
    all_years=None,
    labeled_years=None,
    alpha=0.05,
    ylim=None,
    show_xlabel=True,
    show_ylabel=True,
):
    """
    Purpose:
        Draws a single phytoplankton bloom metric panel onto `ax` with scatter points,
        an OLS regression line, 95% confidence band, and p-value annotation (bold red
        when `p < alpha`).

    Input Parameters:
        ax (matplotlib.axes.Axes): Target Axes object to draw on.
        sub (pd.DataFrame): Prepared seasonal events DataFrame for a single `(subarea, season)`.
        col (str): Target metric column name in `sub`.
        title (str): Panel title text.
        ylabel (str): Y-axis label text.
        is_doy (bool): If True, draws a dashed reference line at DOY 365 when within y-limits.
        plot_color (str): Matplotlib color for scatter points and regression band.
        year_col (str, optional): Column name representing the event year. Default is 'Year'.
        all_years (np.ndarray, optional): Full array of integer years for x-axis ticks. Default is None.
        labeled_years (set of int, optional): Subset of years to display as x-tick labels. Default is None.
        alpha (float, optional): Significance threshold for bold red p-value text. Default is 0.05.
        ylim (tuple of float, optional): Explicit `(ymin, ymax)` y-axis limits. Default is None.
        show_xlabel (bool, optional): If True, displays 'Year' label and rotated year tick labels. Default is True.
        show_ylabel (bool, optional): If True, displays `ylabel`. Default is True.

    Returns:
        None: Modifies `ax` in place.
    """
    valid = sub[[year_col, col]].dropna() if (sub is not None and not sub.empty and col in sub.columns) else pd.DataFrame()

    if len(valid) >= 2 and valid[year_col].nunique() >= 2:
        sns.regplot(
            data=valid, x=year_col, y=col, ax=ax,
            ci=95, color=plot_color,
            scatter_kws={'s': 45, 'alpha': 0.9},
            line_kws={'linewidth': 2.2},
        )
        res = linregress(valid[year_col].astype(float), valid[col].astype(float))
        is_sig = res.pvalue < alpha
        ax.text(
            0.05, 0.95, f"p-value = {res.pvalue:.4f}",
            transform=ax.transAxes, va='top', ha='left',
            fontsize=13,
            fontweight='bold' if is_sig else 'normal',
            color='red' if is_sig else 'black',
        )
    else:
        ax.text(0.5, 0.5, "Insufficient data", transform=ax.transAxes, ha='center', va='center', fontsize=11)

    ax.set_title(title, fontsize=14, pad=8)
    ax.set_ylabel(ylabel if show_ylabel else '', fontsize=11)
    ax.set_xlabel('Year' if show_xlabel else '', fontsize=11)

    if ylim is not None:
        ax.set_ylim(ylim)
    elif is_doy and not valid.empty:
        doy_min = max(0, np.floor((valid[col].min() - 25) / 50) * 50)
        doy_max = np.ceil((valid[col].max() + 75) / 50) * 50
        ax.set_ylim(doy_min, doy_max)
    elif not valid.empty:
        ymin, ymax = ax.get_ylim()
        ax.set_ylim(ymin, ymax + 0.14 * (ymax - ymin))

    if is_doy:
        ymin, ymax = ax.get_ylim()
        if ymin < 365 < ymax:
            ax.axhline(365, color='gray', linestyle='--', linewidth=1.0, alpha=0.6)

    if all_years is not None:
        ax.set_xticks(all_years)
        ax.set_xlim(all_years[0] - 0.8, all_years[-1] + 0.8)
        if show_xlabel and labeled_years is not None:
            ax.set_xticklabels(
                [str(y) if y in labeled_years else '' for y in all_years],
                rotation=70, fontsize=10
            )
        else:
            ax.set_xticklabels([])

    ax.tick_params(axis='y', labelsize=10)


def _finalize_figure(fig, save_path=None, dpi=300, show=True, rect=(0, 0, 1, 0.94)):
    """
    Purpose:
        Applies tight layout, optionally saves the figure to disk as a PNG, and
        either displays or closes the figure.

    Input Parameters:
        fig (matplotlib.figure.Figure): Figure object to finalize.
        save_path (str or None, optional): Output PNG path. Default is None.
        dpi (int, optional): Output PNG resolution. Default is 300.
        show (bool, optional): If True, calls `plt.show()`; otherwise closes `fig`. Default is True.
        rect (tuple of float, optional): `tight_layout` bounding rectangle. Default is (0, 0, 1, 0.94).

    Returns:
        matplotlib.figure.Figure: The finalized Figure object.
    """
    plt.tight_layout(rect=list(rect))

    if save_path:
        parent = os.path.dirname(save_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        fig.savefig(save_path, dpi=dpi, bbox_inches='tight')
        print(f"  💾 Saved figure: {save_path}")

    if show:
        plt.show()
    else:
        plt.close(fig)

    return fig


# --- TREND COMPUTATION ---

def compute_bloom_trends(events_df, seasons=('Spring', 'Fall'), year_col='Year',
                         year_range=None, alpha=0.05, dominant_only=False):
    """
    Purpose:
        Computes OLS linear trends (annual/decadal slope, R^2, p-value, standard error,
        and significance flag) for all six bloom metrics across every subarea and
        requested season.

    Input Parameters:
        events_df (pd.DataFrame): Bloom events DataFrame containing 'subarea', 'Season',
            and bloom metric columns.
        seasons (tuple or list of str, optional): Seasons to evaluate. Default is ('Spring', 'Fall').
        year_col (str, optional): Column name representing the event year. Default is 'Year'.
        year_range (tuple of int, optional): Inclusive `(start_year, end_year)` filter. Default is None.
        alpha (float, optional): Two-sided p-value significance threshold. Default is 0.05.
        dominant_only (bool, optional): If True, uses only the largest bloom per year. Default is False.

    Returns:
        pd.DataFrame: Summary table of OLS trend statistics for each `(subarea, Season, Metric)`.

    Examples:
        # Compute Spring and Fall bloom trends across all EPUs
        trends_df = compute_bloom_trends(events_df, seasons=("Spring", "Fall"), alpha=0.05)
    """
    rows = []
    subareas = sorted(events_df['subarea'].dropna().unique())

    for subarea in subareas:
        for season in seasons:
            sub = _prepare_seasonal_events(
                events_df, subarea, season,
                year_col=year_col, year_range=year_range, dominant_only=dominant_only
            )
            for col, label, _, _ in BLOOM_METRIC_SPECS:
                valid = sub[[year_col, col]].dropna()
                n = len(valid)
                if n < 3 or valid[year_col].nunique() < 2:
                    rows.append({
                        'subarea': subarea, 'Season': season, 'Metric': label,
                        'N': n, 'Slope_Per_Year': np.nan, 'Slope_Per_Decade': np.nan,
                        'Intercept': np.nan, 'R_Value': np.nan, 'R_Squared': np.nan,
                        'P_Value': np.nan, 'Std_Err': np.nan, 'Significant': False,
                    })
                    continue

                res = linregress(valid[year_col].astype(float), valid[col].astype(float))
                rows.append({
                    'subarea': subarea,
                    'Season': season,
                    'Metric': label,
                    'N': n,
                    'Slope_Per_Year': res.slope,
                    'Slope_Per_Decade': res.slope * 10.0,
                    'Intercept': res.intercept,
                    'R_Value': res.rvalue,
                    'R_Squared': res.rvalue ** 2,
                    'P_Value': res.pvalue,
                    'Std_Err': res.stderr,
                    'Significant': bool(res.pvalue < alpha),
                })

    return pd.DataFrame(rows)


# --- FLEXIBLE MULTI-LAYOUT BLOOM METRIC PLOTTING ---

def plot_bloom_metrics(
    region_name=None,
    events_df=None,
    dataset='OCCCI',
    period='D7',
    group_by='season_region',
    subareas=None,
    seasons=('Spring', 'Fall'),
    metrics=None,
    year_col='Year',
    year_range=None,
    alpha=0.05,
    dominant_only=False,
    output_dir=None,
    overwrite=False,
    dpi=300,
    show=True,
    verbose=False,
):
    """
    Purpose:
        Plots Spring and Fall (or custom) phytoplankton bloom metrics with OLS linear
        trend lines, 95% confidence bands, and p-value annotations. Automatically locates
        the extracted PHYTOBLOOMS EVENTS CSV via `get_extracted_files()` when `region_name`
        is provided (or accepts a pre-loaded `events_df`). Supports standalone individual
        plots and four composite grouping layouts.

    Input Parameters:
        region_name (str or None, optional): Extraction region/shapefile name (e.g.,
            'NES_EPU_NOESTUARIES') used to locate the extracted CSV on the fly. Default is None.
        events_df (pd.DataFrame or None, optional): Pre-loaded bloom events DataFrame.
            If provided, bypasses file lookup. Default is None.
        dataset (str, optional): Dataset name for file discovery. Default is 'OCCCI'.
        period (str, optional): Period code for file discovery (e.g., 'D7', 'W'). Default is 'D7'.
        group_by (str, optional): Output layout mode:
            - 'individual'    : One single-panel figure per (subarea, season, metric).
            - 'season_region' : Composite of all selected metrics for each (season, region)
                                (e.g., 2x3 panel for GB Fall).
            - 'metric'        : Composite of a single metric across all regions (rows) and
                                all seasons (columns) in one figure.
            - 'metric_season' : Composite of a single metric across all regions for each
                                season separately (e.g., one Spring figure, one Fall figure).
            - 'metric_region' : Composite of a single metric across all seasons (e.g., Spring
                                and Fall side-by-side) for each region.
            Default is 'season_region'.
        subareas (str, list of str, or None, optional): Subarea(s) to include (e.g., 'GB',
            ['MAB', 'GB', 'GOM', 'SS']). Defaults to all sorted subareas in the data. Default is None.
        seasons (str or sequence of str, optional): Season(s) to include. Default is ('Spring', 'Fall').
        metrics (str, list of str, or None, optional): Metric column(s) or aliases
            (e.g., 'duration', 'Duration_Days', ['initiation', 'peak']). Defaults to all
            6 metrics in `BLOOM_METRIC_SPECS`. Default is None.
        year_col (str, optional): Column name representing the event year. Default is 'Year'.
        year_range (tuple of int, optional): Inclusive `(start_year, end_year)` filter. Default is None.
        alpha (float, optional): Two-sided p-value threshold for bold red p-value text. Default is 0.05.
        dominant_only (bool, optional): If True, retains only the largest bloom (by `Integrated_CHL`)
            per year. Default is False.
        output_dir (str or None, optional): Directory to save PNG figures, or 'auto' to save
            under `<extracted_data_dir>/PLOTS/BLOOM_METRICS_<GROUP_BY>`. If None, figures
            are not saved to disk. Default is None.
        overwrite (bool, optional): If False, skips saving figures that already exist on disk. Default is False.
        dpi (int, optional): Output PNG resolution. Default is 300.
        show (bool, optional): If True, displays each figure interactively; otherwise closes it. Default is True.
        verbose (bool, optional): If True, prints file lookup, skip, and status messages. Default is False.

    Returns:
        dict: Summary dictionary with keys 'created' (int), 'skipped' (int),
            'saved_files' (list of str), and 'output_dir' (str or None).

    Examples:
        # 1. All metrics for GB Fall (auto-discovers extracted CSV from region_name)
        plot_bloom_metrics(region_name="NES_EPU_NOESTUARIES", group_by="season_region", subareas="GB", seasons="Fall")

        # 2. Single metric (Duration) across all regions and both seasons in one composite
        plot_bloom_metrics(region_name="NES_EPU_NOESTUARIES", group_by="metric", metrics="duration", output_dir="auto", show=False)

        # 3. Single metric (Duration) across all regions, one composite per season
        plot_bloom_metrics(region_name="NES_EPU_NOESTUARIES", group_by="metric_season", metrics="duration")

        # 4. Single metric (Duration) for both seasons side-by-side for Georges Bank
        plot_bloom_metrics(region_name="NES_EPU_NOESTUARIES", group_by="metric_region", metrics="duration", subareas="GB")

        # 5. Individual standalone PNGs saved automatically next to extracted data
        plot_bloom_metrics(region_name="NES_EPU_NOESTUARIES", group_by="individual", output_dir="auto", show=False)
    """
    # 0. Load bloom events DataFrame on the fly if region_name is provided
    events_df, csv_path = _load_bloom_events(
        events_df=events_df, region_name=region_name, dataset=dataset, period=period, verbose=verbose
    )

    # 1. Normalize mode, output_dir, subareas, seasons, and metrics
    if output_dir == 'auto':
        if csv_path is None:
            raise ValueError("output_dir='auto' requires 'region_name' so the extracted data directory can be resolved.")
        output_dir = os.path.join(os.path.dirname(csv_path), "PLOTS", f"BLOOM_METRICS_{str(group_by).upper().strip()}")
    valid_modes = ('individual', 'season_region', 'metric', 'metric_season', 'metric_region')
    mode = str(group_by).lower().strip()
    if mode not in valid_modes:
        raise ValueError(f"Unknown group_by='{group_by}'. Choose from {valid_modes}.")

    available_subareas = sorted(events_df['subarea'].dropna().unique())
    if subareas is None:
        target_subareas = available_subareas
    else:
        req_sa = [subareas] if isinstance(subareas, str) else list(subareas)
        target_subareas = [sa for sa in req_sa if sa in available_subareas]
        missing_sa = set(req_sa) - set(target_subareas)
        if missing_sa:
            print(f"  ⚠️ Requested subarea(s) not found in events_df: {sorted(missing_sa)}")

    season_list = [seasons.capitalize()] if isinstance(seasons, str) else [s.capitalize() for s in seasons]
    metric_specs = _resolve_metric_specs(metrics)

    if not target_subareas:
        print("⚠️ No valid subareas found to plot.")
        return {"created": 0, "skipped": 0, "saved_files": [], "output_dir": output_dir}

    # 2. Pre-prepare seasonal event tables for every (subarea, season) pair
    prepared = {}
    for sa in target_subareas:
        for seas in season_list:
            prepared[(sa, seas)] = _prepare_seasonal_events(
                events_df, sa, seas,
                year_col=year_col, year_range=year_range, dominant_only=dominant_only
            )

    all_years, labeled_years = _compute_year_ticks(events_df, year_col=year_col, year_range=year_range)
    created, skipped = 0, 0
    saved_files = []

    def _check_skip(fname):
        if not output_dir:
            return None, False
        path = os.path.join(output_dir, fname)
        if os.path.exists(path) and not overwrite:
            if verbose:
                print(f"  ⏭️ Skipped (exists): {fname}")
            return path, True
        return path, False

    # --- MODE 0: INDIVIDUAL STANDALONE PLOTS ---
    if mode == 'individual':
        for sa in target_subareas:
            safe_sa = str(sa).replace(' ', '_')
            for seas in season_list:
                sub = prepared[(sa, seas)]
                if sub.empty:
                    if verbose:
                        print(f"  ⚠️ No {seas} bloom events for {sa}. Skipping.")
                    continue
                color = SEASON_COLORS.get(seas, '#ff8c00')
                for col, m_title, ylabel, is_doy in metric_specs:
                    fname = f"{safe_sa}_{seas}_{col}.png"
                    save_path, should_skip = _check_skip(fname)
                    if should_skip:
                        skipped += 1
                        continue

                    fig, ax = plt.subplots(figsize=(7, 5))
                    _draw_bloom_metric_panel(
                        ax, sub, col, title=f"{sa} {seas} — {m_title}", ylabel=ylabel,
                        is_doy=is_doy, plot_color=color, year_col=year_col,
                        all_years=all_years, labeled_years=labeled_years, alpha=alpha,
                        show_xlabel=True, show_ylabel=True,
                    )
                    _finalize_figure(fig, save_path=save_path, dpi=dpi, show=show, rect=(0, 0, 1, 0.98))
                    created += 1
                    if save_path:
                        saved_files.append(save_path)

    # --- MODE 1: ALL METRICS FOR A GIVEN SEASON AND REGION ---
    elif mode == 'season_region':
        n_m = len(metric_specs)
        ncols = min(3, n_m)
        nrows = math.ceil(n_m / ncols)

        for sa in target_subareas:
            safe_sa = str(sa).replace(' ', '_')
            for seas in season_list:
                sub = prepared[(sa, seas)]
                if sub.empty:
                    if verbose:
                        print(f"  ⚠️ No {seas} bloom events for {sa}. Skipping.")
                    continue

                fname = f"{safe_sa}_{seas}_Bloom_Metrics.png"
                save_path, should_skip = _check_skip(fname)
                if should_skip:
                    skipped += 1
                    continue

                color = SEASON_COLORS.get(seas, '#ff8c00')
                fig, axes = plt.subplots(nrows, ncols, figsize=(5.3 * ncols, 4.7 * nrows), sharex=True)
                axes_flat = np.atleast_1d(axes).ravel()
                fig.suptitle(f"{sa} {seas} Bloom Metrics", fontsize=18, fontweight='bold', y=0.98)

                # Shared DOY y-limits across all DOY panels in this figure
                doy_cols = [c for c, _, _, is_doy in metric_specs if is_doy and c in sub.columns]
                doy_ylim = None
                if doy_cols:
                    doy_vals = pd.concat([sub[c] for c in doy_cols]).dropna()
                    if not doy_vals.empty:
                        doy_ylim = (
                            max(0, np.floor((doy_vals.min() - 25) / 50) * 50),
                            np.ceil((doy_vals.max() + 75) / 50) * 50,
                        )

                for idx, (col, m_title, ylabel, is_doy) in enumerate(metric_specs):
                    ax = axes_flat[idx]
                    is_bottom = (idx // ncols == nrows - 1) or (idx + ncols >= n_m)
                    show_y = (not is_doy) or (idx % ncols == 0)
                    _draw_bloom_metric_panel(
                        ax, sub, col, title=m_title, ylabel=ylabel,
                        is_doy=is_doy, plot_color=color, year_col=year_col,
                        all_years=all_years, labeled_years=labeled_years, alpha=alpha,
                        ylim=doy_ylim if is_doy else None,
                        show_xlabel=is_bottom, show_ylabel=show_y,
                    )

                for extra_ax in axes_flat[n_m:]:
                    extra_ax.set_visible(False)

                _finalize_figure(fig, save_path=save_path, dpi=dpi, show=show, rect=(0, 0, 1, 0.94))
                created += 1
                if save_path:
                    saved_files.append(save_path)

    # --- MODE 2: SINGLE METRIC FOR ALL REGIONS AND ALL SEASONS IN ONE COMPOSITE ---
    elif mode == 'metric':
        nrows = len(target_subareas)
        ncols = len(season_list)

        for col, m_title, ylabel, is_doy in metric_specs:
            fname = f"ALL_REGIONS_ALL_SEASONS_{col}.png"
            save_path, should_skip = _check_skip(fname)
            if should_skip:
                skipped += 1
                continue

            fig, axes = plt.subplots(
                nrows, ncols,
                figsize=(6.0 * ncols, 3.8 * nrows),
                sharex=True, squeeze=False
            )
            fig.suptitle(f"Phytoplankton Bloom {m_title} — All Regions & Seasons", fontsize=17, fontweight='bold', y=0.99)

            for r_idx, sa in enumerate(target_subareas):
                for c_idx, seas in enumerate(season_list):
                    ax = axes[r_idx, c_idx]
                    sub = prepared[(sa, seas)]
                    color = SEASON_COLORS.get(seas, '#ff8c00')
                    _draw_bloom_metric_panel(
                        ax, sub, col, title=f"{sa} — {seas}", ylabel=ylabel,
                        is_doy=is_doy, plot_color=color, year_col=year_col,
                        all_years=all_years, labeled_years=labeled_years, alpha=alpha,
                        show_xlabel=(r_idx == nrows - 1),
                        show_ylabel=(c_idx == 0),
                    )

            _finalize_figure(fig, save_path=save_path, dpi=dpi, show=show, rect=(0, 0, 1, 0.96))
            created += 1
            if save_path:
                saved_files.append(save_path)

    # --- MODE 3: SINGLE METRIC FOR ALL REGIONS FOR EACH SEASON ---
    elif mode == 'metric_season':
        n_sa = len(target_subareas)
        ncols = min(2, n_sa) if n_sa <= 4 else min(3, n_sa)
        nrows = math.ceil(n_sa / ncols)

        for col, m_title, ylabel, is_doy in metric_specs:
            for seas in season_list:
                fname = f"ALL_REGIONS_{seas}_{col}.png"
                save_path, should_skip = _check_skip(fname)
                if should_skip:
                    skipped += 1
                    continue

                color = SEASON_COLORS.get(seas, '#ff8c00')
                fig, axes = plt.subplots(
                    nrows, ncols,
                    figsize=(6.2 * ncols, 4.3 * nrows),
                    sharex=True
                )
                axes_flat = np.atleast_1d(axes).ravel()
                fig.suptitle(f"{seas} Bloom {m_title} — All Regions", fontsize=17, fontweight='bold', y=0.98)

                for idx, sa in enumerate(target_subareas):
                    ax = axes_flat[idx]
                    sub = prepared[(sa, seas)]
                    is_bottom = (idx // ncols == nrows - 1) or (idx + ncols >= n_sa)
                    _draw_bloom_metric_panel(
                        ax, sub, col, title=sa, ylabel=ylabel,
                        is_doy=is_doy, plot_color=color, year_col=year_col,
                        all_years=all_years, labeled_years=labeled_years, alpha=alpha,
                        show_xlabel=is_bottom,
                        show_ylabel=(idx % ncols == 0),
                    )

                for extra_ax in axes_flat[n_sa:]:
                    extra_ax.set_visible(False)

                _finalize_figure(fig, save_path=save_path, dpi=dpi, show=show, rect=(0, 0, 1, 0.94))
                created += 1
                if save_path:
                    saved_files.append(save_path)

    # --- MODE 4: SINGLE METRIC FOR BOTH SEASONS FOR A SINGLE REGION ---
    elif mode == 'metric_region':
        ncols = len(season_list)

        for col, m_title, ylabel, is_doy in metric_specs:
            for sa in target_subareas:
                safe_sa = str(sa).replace(' ', '_')
                fname = f"{safe_sa}_ALL_SEASONS_{col}.png"
                save_path, should_skip = _check_skip(fname)
                if should_skip:
                    skipped += 1
                    continue

                fig, axes = plt.subplots(
                    1, ncols,
                    figsize=(6.2 * ncols, 4.8),
                    sharex=True
                )
                axes_flat = np.atleast_1d(axes).ravel()
                fig.suptitle(f"{sa} — {m_title} ({' & '.join(season_list)})", fontsize=16, fontweight='bold', y=0.98)

                for c_idx, seas in enumerate(season_list):
                    ax = axes_flat[c_idx]
                    sub = prepared[(sa, seas)]
                    color = SEASON_COLORS.get(seas, '#ff8c00')
                    _draw_bloom_metric_panel(
                        ax, sub, col, title=f"{seas} Bloom", ylabel=ylabel,
                        is_doy=is_doy, plot_color=color, year_col=year_col,
                        all_years=all_years, labeled_years=labeled_years, alpha=alpha,
                        show_xlabel=True,
                        show_ylabel=(c_idx == 0),
                    )

                _finalize_figure(fig, save_path=save_path, dpi=dpi, show=show, rect=(0, 0, 1, 0.93))
                created += 1
                if save_path:
                    saved_files.append(save_path)

    return {
        "created": created,
        "skipped": skipped,
        "saved_files": saved_files,
        "output_dir": output_dir,
    }


# --- BIOLOGICAL-YEAR BLOOM HEATMAP ---

def plot_bloom_heatmap(
    region_name=None,
    annual_df=None,
    events_df=None,
    dataset='OCCCI',
    period='D7',
    subareas=None,
    year_range=None,
    title=None,
    title_fontsize=20,
    axes=None,
    colorbars='on',
    output_dir=None,
    overwrite=False,
    dpi=300,
    show=True,
    verbose=False,
):
    """
    Purpose:
        Generates a biological-year (July-June) phytoplankton bloom heatmap showing
        monthly bloom-period integrated chlorophyll (green log-scale background) overlaid
        with horizontal bloom duration bars (Wistia color scale) and a January 1 divider.
        Automatically locates extracted PHYTOBLOOMS ANNUAL and EVENTS CSVs via
        `get_extracted_files()` when `region_name` is provided.

    Input Parameters:
        region_name (str or None, optional): Extraction region/shapefile name (e.g.,
            'NES_EPU_NOESTUARIES') used to locate extracted ANNUAL and EVENTS CSVs on the fly.
            Default is None.
        annual_df (pd.DataFrame or None, optional): Pre-loaded annual bloom summary DataFrame
            containing monthly integrated CHL columns (`January_Integrated_CHL`..`December_Integrated_CHL`
            or legacy lowercase equivalents). Default is None.
        events_df (pd.DataFrame or None, optional): Pre-loaded bloom events DataFrame. Default is None.
        dataset (str, optional): Dataset name for file discovery. Default is 'OCCCI'.
        period (str, optional): Period code for file discovery (e.g., 'D7'). Default is 'D7'.
        subareas (str, list of str, or None, optional): Subarea(s) to plot (e.g., 'GB',
            ['MAB', 'GB', 'GOM', 'SS']). Defaults to all subareas in `annual_df`. Default is None.
        year_range (tuple of int or None, optional): Inclusive `(start_year, end_year)` biological
            year bounds. Defaults to `(max(1998, min_yr), max_yr)`. Default is None.
        title (str or None, optional): Custom figure title (used when plotting a single subarea).
            Default is None.
        title_fontsize (int, optional): Font size for the plot title. Default is 20.
        axes (matplotlib.axes.Axes or None, optional): Existing Axes to draw into (single subarea only).
            Default is None.
        colorbars (str or bool, optional): 'on' or True to draw dual inset colorbars;
            'off' or False to omit them. Default is 'on'.
        output_dir (str or None, optional): Directory to save PNG figures, or 'auto' to save
            under `<extracted_data_dir>/PLOTS/BLOOM_HEATMAPS`. Default is None.
        overwrite (bool, optional): If False, skips saving PNGs that already exist on disk. Default is False.
        dpi (int, optional): Output PNG resolution. Default is 300.
        show (bool, optional): If True, displays each figure interactively; otherwise closes it. Default is True.
        verbose (bool, optional): If True, prints file lookup and skip messages. Default is False.

    Returns:
        matplotlib.figure.Figure or dict: Returns the Matplotlib Figure when `axes` is provided;
            otherwise returns a summary dict with keys 'created', 'skipped', 'saved_files',
            and 'output_dir'.

    Examples:
        # 1. Plot Georges Bank biological-year bloom heatmap directly from region_name
        plot_bloom_heatmap(region_name="NES_EPU_NOESTUARIES", subareas="GB")

        # 2. Batch-save heatmaps for all EPUs next to extracted data
        plot_bloom_heatmap(region_name="NES_EPU_NOESTUARIES", output_dir="auto", show=False)
    """
    # 1. Load ANNUAL summary and EVENTS DataFrames on the fly if not supplied
    annual_df, annual_path = _load_bloom_annual(
        annual_df=annual_df, region_name=region_name, dataset=dataset, period=period, verbose=verbose
    )
    events_df, events_path = _load_bloom_events(
        events_df=events_df, region_name=region_name, dataset=dataset, period=period, verbose=verbose
    )

    if output_dir == 'auto':
        ref_path = annual_path or events_path
        if ref_path is None:
            raise ValueError("output_dir='auto' requires 'region_name' so the extracted data directory can be resolved.")
        output_dir = os.path.join(os.path.dirname(ref_path), "PLOTS", "BLOOM_HEATMAPS")

    # 2. Resolve monthly integrated CHL columns (supports standardized & legacy casing)
    bio_months = [
        'July', 'August', 'September', 'October', 'November', 'December',
        'January', 'February', 'March', 'April', 'May', 'June',
    ]
    spring_months = ['January', 'February', 'March', 'April', 'May', 'June']
    cols_lower = {c.lower(): c for c in annual_df.columns}
    month_col_map = {}
    for m in bio_months:
        key = f"{m.lower()}_integrated_chl"
        if key not in cols_lower:
            raise KeyError(
                f"Missing monthly integrated chlorophyll column '{m}_Integrated_CHL' in annual_df. "
                f"Re-run run_phytobloom_pipeline(..., overwrite=True) to generate monthly columns."
            )
        month_col_map[m] = cols_lower[key]

    # 3. Resolve target subareas
    if 'subarea' in annual_df.columns:
        available_subareas = sorted(annual_df['subarea'].dropna().unique())
        if subareas is None:
            target_subareas = available_subareas
        else:
            req_sa = [subareas] if isinstance(subareas, str) else list(subareas)
            target_subareas = [sa for sa in req_sa if sa in available_subareas]
            missing_sa = set(req_sa) - set(target_subareas)
            if missing_sa:
                print(f"  ⚠️ Requested subarea(s) not found in annual_df: {sorted(missing_sa)}")
    else:
        target_subareas = [subareas if isinstance(subareas, str) else (region_name or "Region")]

    if axes is not None and len(target_subareas) > 1:
        raise ValueError("When passing an existing `axes`, specify a single subarea via `subareas`.")

    # Pre-compute shared x-axis grid edges (July 1, 2023 -> July 1, 2024)
    x_dates = pd.date_range(start='2023-07-01', end='2024-07-01', freq='MS')
    x_edges = mdates.date2num(x_dates)
    x_month_lines = x_edges[:-1]
    jan1_num = mdates.date2num(pd.Timestamp('2024-01-01'))
    xlim_left = mdates.date2num(pd.Timestamp('2023-07-01'))
    xlim_right = mdates.date2num(pd.Timestamp('2024-06-30'))

    cmap_hm = plt.get_cmap('Greens').copy()
    cmap_hm.set_bad(color='white')
    hm_norm = mcolors.LogNorm(vmin=0.1, vmax=100)
    bar_norm = mcolors.Normalize(vmin=0, vmax=350)
    cmap_bars = plt.get_cmap('Wistia')
    show_cbars = (colorbars is True) or (str(colorbars).lower() == 'on')

    created, skipped = 0, 0
    saved_files = []

    # 4. Loop over subareas and render each biological-year heatmap
    for sa in target_subareas:
        safe_sa = str(sa).replace(' ', '_')
        save_path = None
        if output_dir:
            fname = f"{period}-{dataset}-PHYTOBLOOMS-{safe_sa}-HEATMAP.png"
            save_path = os.path.join(output_dir, fname)
            if os.path.exists(save_path) and not overwrite:
                skipped += 1
                if verbose:
                    print(f"  ⏭️ Skipped (exists): {fname}")
                continue

        sa_annual = annual_df[annual_df['subarea'] == sa].copy() if 'subarea' in annual_df.columns else annual_df.copy()
        sa_events = events_df[events_df['subarea'] == sa].copy() if 'subarea' in events_df.columns else events_df.copy()

        if sa_annual.empty:
            if verbose:
                print(f"  ⚠️ No annual bloom data for '{sa}'. Skipping.")
            continue

        # Assemble Jul-Jun heatmap matrix (shift Jan-Jun up by 1 row so row Y holds Jul Y - Jun Y+1)
        hm_df = pd.DataFrame({'Year': sa_annual['Year'].astype(int)})
        for m in bio_months:
            hm_df[m] = pd.to_numeric(sa_annual[month_col_map[m]], errors='coerce')
        hm_df = hm_df.sort_values('Year').reset_index(drop=True)
        hm_df[spring_months] = hm_df[spring_months].shift(-1)
        hm_df = hm_df.set_index('Year')

        min_yr = int(year_range[0]) if year_range is not None else max(1998, int(hm_df.index.min()))
        max_yr = int(year_range[1]) if year_range is not None else int(hm_df.index.max())
        hm_df = hm_df[(hm_df.index >= min_yr) & (hm_df.index <= max_yr)]

        if hm_df.empty:
            continue

        bar_df = _split_events_by_bio_year(sa_events, min_year=min_yr, max_year=max_yr)

        if axes is None:
            fig, ax = plt.subplots(figsize=(14, 8), layout='tight')
        else:
            ax = axes
            fig = ax.get_figure()

        # Draw monthly integrated CHL heatmap
        y_center = hm_df.index.astype(int).to_numpy()
        y_edges = np.append(y_center - 0.5, y_center[-1] + 0.5)

        Z = hm_df.to_numpy(dtype=float)
        Z[Z <= 0] = np.nan

        hm = ax.pcolormesh(x_edges, y_edges, Z, cmap=cmap_hm, norm=hm_norm, shading='flat')

        # Gridlines
        for x_val in x_month_lines:
            ax.axvline(x_val, color='darkgray', alpha=0.5, linewidth=1.0, zorder=2)
        for y_val in y_edges:
            ax.axhline(y_val, color='darkgray', alpha=0.5, linewidth=1.0, zorder=2)

        # Overlay horizontal bloom duration bars
        if not bar_df.empty:
            lefts = mdates.date2num(bar_df['norm_start'])
            rights = mdates.date2num(bar_df['norm_end'])
            widths = np.maximum(rights - lefts, 1.0)  # Ensure single-day segments remain visible
            y_coords = bar_df['bio_year'].to_numpy(dtype=int)
            bar_colors = cmap_bars(bar_norm(bar_df['duration'].to_numpy(dtype=float)))

            ax.barh(
                y_coords, widths, left=lefts, height=0.4,
                color=bar_colors, edgecolor='black', linewidth=1.0, zorder=5
            )

        # Formatting & axes
        plot_title = title if (title and len(target_subareas) == 1) else f"Bloom Duration and Magnitude in {sa}"
        ax.set_title(plot_title, fontsize=title_fontsize)

        all_yticks = list(range(min_yr, max_yr + 1))
        ax.set_yticks(all_yticks)
        ax.set_yticklabels([str(y) if idx % 2 == 0 else "" for idx, y in enumerate(all_yticks)])
        ax.invert_yaxis()

        ax.xaxis.set_major_locator(mdates.MonthLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%b'))
        ax.set_xlim(xlim_left, xlim_right)
        ax.tick_params(axis='both', labelsize=14)

        # January 1 calendar-year boundary divider
        ax.axvline(jan1_num, color='aqua', linestyle='--', linewidth=2.0, alpha=0.7, zorder=4)

        # Dual inset colorbars
        if show_cbars:
            cax_hm = ax.inset_axes([1.02, 0.0, 0.03, 1.0])
            cax_bars = ax.inset_axes([1.16, 0.0, 0.03, 1.0])

            cbar_hm = fig.colorbar(hm, cax=cax_hm)
            cbar_hm.set_label(r"Integrated Chlorophyll ($mg/m^3 \cdot days$)", fontsize=12)
            cbar_hm.ax.yaxis.set_major_formatter(mticker.ScalarFormatter())

            sm = plt.cm.ScalarMappable(cmap=cmap_bars, norm=bar_norm)
            sm.set_array([])
            cbar_bars = fig.colorbar(sm, cax=cax_bars)
            cbar_bars.set_label("Duration of event (days)", fontsize=12)

        if axes is not None:
            return fig

        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            fig.savefig(save_path, dpi=dpi, bbox_inches='tight')
            print(f"  💾 Saved figure: {save_path}")
            saved_files.append(save_path)

        if show:
            plt.show()
        else:
            plt.close(fig)

        created += 1

    return {
        "created": created,
        "skipped": skipped,
        "saved_files": saved_files,
        "output_dir": output_dir,
    }


# --- LEGACY WRAPPERS (BACKWARD COMPATIBLE) ---

def plot_seasonal_bloom_trends(events_df, subarea, season='Fall', year_col='Year',
                               year_range=None, alpha=0.05, dominant_only=False,
                               color=None, save_path=None, show=True):
    """
    Purpose:
        Generates a 2x3 diagnostic panel plot of seasonal phytoplankton bloom metrics
        (initiation, peak, termination, duration, integrated CHL, max CHL) with OLS
        regression lines, 95% confidence bands, and p-value annotations (bold red if p < `alpha`).

    Input Parameters:
        events_df (pd.DataFrame): Bloom events DataFrame.
        subarea (str): Target subarea name (e.g., 'GB', 'GOM', 'MAB').
        season (str, optional): Target bloom season ('Spring', 'Summer', 'Fall', 'Winter'). Default is 'Fall'.
        year_col (str, optional): Column name representing the event year. Default is 'Year'.
        year_range (tuple of int, optional): Inclusive `(start_year, end_year)` filter. Default is None.
        alpha (float, optional): Significance threshold for highlighting p-values in bold red. Default is 0.05.
        dominant_only (bool, optional): If True, plots only the single largest bloom per year. Default is False.
        color (str, optional): Override hex/named color for points and regression band. Default is None.
        save_path (str, optional): File path to save the output PNG. Default is None.
        show (bool, optional): If True, displays the figure interactively; otherwise closes it. Default is True.

    Returns:
        matplotlib.figure.Figure or None: Generated Figure object, or None if no events exist.

    Examples:
        # Plot Fall bloom trends for Georges Bank
        fig = plot_seasonal_bloom_trends(events_df, subarea="GB", season="Fall", alpha=0.05)
    """
    sub = _prepare_seasonal_events(
        events_df, subarea, season,
        year_col=year_col, year_range=year_range, dominant_only=dominant_only
    )
    if sub.empty:
        print(f"⚠️ No {season} bloom events found for '{subarea}'. Skipping plot.")
        return None

    plot_color = color or SEASON_COLORS.get(season.capitalize(), '#ff8c00')

    fig, axes = plt.subplots(2, 3, figsize=(16, 9.5), sharex=True)
    fig.suptitle(f"{subarea} {season.capitalize()} Bloom Metrics", fontsize=20, y=0.98)

    doy_vals = pd.concat([
        sub['Start_DOY_Unwrapped'], sub['Peak_DOY_Unwrapped'], sub['End_DOY_Unwrapped']
    ]).dropna()
    doy_ylim = (
        max(0, np.floor((doy_vals.min() - 25) / 50) * 50),
        np.ceil((doy_vals.max() + 75) / 50) * 50,
    )

    all_years, labeled_years = _compute_year_ticks(sub, year_col=year_col, year_range=year_range)

    for idx, (col, title, ylabel, is_doy) in enumerate(BLOOM_METRIC_SPECS):
        ax = axes[idx // 3, idx % 3]
        _draw_bloom_metric_panel(
            ax, sub, col, title=title, ylabel=ylabel,
            is_doy=is_doy, plot_color=plot_color, year_col=year_col,
            all_years=all_years, labeled_years=labeled_years, alpha=alpha,
            ylim=doy_ylim if is_doy else None,
            show_xlabel=(idx >= 3),
            show_ylabel=(not is_doy or idx == 0),
        )

    return _finalize_figure(fig, save_path=save_path, dpi=300, show=show, rect=(0, 0, 1, 0.95))


def run_bloom_trend_analysis(region_name=None, events_df=None, dataset='OCCCI', period='D7',
                             seasons=('Spring', 'Fall'), year_col='Year',
                             year_range=None, alpha=0.05, dominant_only=False,
                             output_dir=None, show=True, verbose=False):
    """
    Purpose:
        Runs OLS bloom trend statistics across all subareas and requested seasons,
        optionally exports the combined trend summary CSV, and generates the 2x3
        diagnostic panel figure for each `(subarea, season)` pair. Automatically
        locates the extracted PHYTOBLOOMS EVENTS CSV when `region_name` is provided.

    Input Parameters:
        region_name (str or None, optional): Extraction region/shapefile name (e.g.,
            'NES_EPU_NOESTUARIES') used to locate the extracted CSV on the fly. Default is None.
        events_df (pd.DataFrame or None, optional): Pre-loaded bloom events DataFrame. Default is None.
        dataset (str, optional): Dataset name for file discovery. Default is 'OCCCI'.
        period (str, optional): Period code for file discovery. Default is 'D7'.
        seasons (tuple or list of str, optional): Seasons to analyze and plot. Default is ('Spring', 'Fall').
        year_col (str, optional): Column name representing the event year. Default is 'Year'.
        year_range (tuple of int, optional): Inclusive `(start_year, end_year)` filter. Default is None.
        alpha (float, optional): Significance threshold for trend flagging. Default is 0.05.
        dominant_only (bool, optional): If True, retains only the largest bloom per year. Default is False.
        output_dir (str or None, optional): Directory to save PNG figures and `phytobloom_trend_summary.csv`,
            or 'auto' to save under `<extracted_data_dir>/PLOTS/BLOOM_TRENDS`. Default is None.
        show (bool, optional): If True, displays each figure interactively. Default is True.
        verbose (bool, optional): If True, prints file discovery status. Default is False.

    Returns:
        pd.DataFrame: Combined OLS trend summary table returned by `compute_bloom_trends()`.

    Examples:
        # Run full Spring/Fall bloom trend analysis directly from region_name
        trends_df = run_bloom_trend_analysis(region_name="NES_EPU_NOESTUARIES", output_dir="auto", show=False)
    """
    events_df, csv_path = _load_bloom_events(
        events_df=events_df, region_name=region_name, dataset=dataset, period=period, verbose=verbose
    )
    if output_dir == 'auto':
        if csv_path is None:
            raise ValueError("output_dir='auto' requires 'region_name' so the extracted data directory can be resolved.")
        output_dir = os.path.join(os.path.dirname(csv_path), "PLOTS", "BLOOM_TRENDS")

    trends_df = compute_bloom_trends(
        events_df, seasons=seasons, year_col=year_col,
        year_range=year_range, alpha=alpha, dominant_only=dominant_only
    )

    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        trends_csv = os.path.join(output_dir, "phytobloom_trend_summary.csv")
        trends_df.to_csv(trends_csv, index=False)
        print(f"📊 Saved trend summary table: {trends_csv}")

    for subarea in sorted(events_df['subarea'].dropna().unique()):
        for season in seasons:
            save_path = None
            if output_dir:
                safe_sa = str(subarea).replace(' ', '_')
                save_path = os.path.join(output_dir, f"{safe_sa}_{season}_Bloom_Trends.png")

            plot_seasonal_bloom_trends(
                events_df, subarea=subarea, season=season,
                year_col=year_col, year_range=year_range,
                alpha=alpha, dominant_only=dominant_only,
                save_path=save_path, show=show
            )

    return trends_df
