import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import linregress

"""
Purpose:
    PLOT_PHYTOBLOOMS computes interannual OLS linear trends and generates 2x3
    diagnostic panel figures for seasonal phytoplankton bloom metrics (initiation,
    peak, termination, duration, integrated chlorophyll, and maximum chlorophyll).

Main Functions:
    - run_bloom_trend_analysis: Computes trend statistics across all subareas and seasons and saves 6-panel diagnostic figures and a summary CSV.
    - compute_bloom_trends: Computes OLS linear trend statistics (slope, R^2, p-value, significance) for all six bloom metrics.
    - plot_seasonal_bloom_trends: Generates a 2x3 panel plot of seasonal bloom metrics with OLS trend lines, 95% confidence bands, and p-value annotations.

Helper Functions:
    - _prepare_seasonal_events: Filters bloom events to a single (subarea, season) and computes unwrapped continuous DOYs for cross-year blooms.

Constants:
    - SEASON_COLORS: Color palette mapping bloom seasons ('Spring', 'Summer', 'Fall', 'Winter') to hex colors.
    - BLOOM_METRIC_SPECS: Ordered specification list of `(column, title, ylabel, is_doy)` tuples for the 2x3 panel layout.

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
"""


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

    # Determine shared DOY y-limits across the top row
    doy_vals = pd.concat([
        sub['Start_DOY_Unwrapped'], sub['Peak_DOY_Unwrapped'], sub['End_DOY_Unwrapped']
    ]).dropna()
    doy_ymin = max(0, np.floor((doy_vals.min() - 25) / 50) * 50)
    doy_ymax = np.ceil((doy_vals.max() + 75) / 50) * 50  # extra headroom for p-value text

    # Year ticks (every year minor/tick, label every 3 years like original notebook)
    yr_min = int(year_range[0]) if year_range else int(sub[year_col].min())
    yr_max = int(year_range[1]) if year_range else int(sub[year_col].max())
    all_years = np.arange(yr_min, yr_max + 1)
    # Start 3-year labels at 1998 if in range, else yr_min
    label_start = 1998 if yr_min <= 1998 <= yr_max else yr_min
    labeled_years = set(range(label_start, yr_max + 1, 3))

    for idx, (col, title, ylabel, is_doy) in enumerate(BLOOM_METRIC_SPECS):
        ax = axes[idx // 3, idx % 3]
        valid = sub[[year_col, col]].dropna()

        if len(valid) >= 2:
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
                fontsize=14,
                fontweight='bold' if is_sig else 'normal',
                color='red' if is_sig else 'black',
            )
        else:
            ax.text(0.5, 0.5, "Insufficient data", transform=ax.transAxes, ha='center', va='center')

        ax.set_title(title, fontsize=16, pad=8)
        ax.set_ylabel(ylabel if (not is_doy or idx == 0) else '', fontsize=12)
        ax.set_xlabel('Year' if idx >= 3 else '', fontsize=12)

        if is_doy:
            ax.set_ylim(doy_ymin, doy_ymax)
            if doy_ymin < 365 < doy_ymax:
                ax.axhline(365, color='gray', linestyle='--', linewidth=1.0, alpha=0.6)
        else:
            # Add a bit of top headroom so p-value text doesn't collide with points
            ymin, ymax = ax.get_ylim()
            ax.set_ylim(ymin, ymax + 0.12 * (ymax - ymin))

        ax.set_xticks(all_years)
        if idx >= 3:
            ax.set_xticklabels(
                [str(y) if y in labeled_years else '' for y in all_years],
                rotation=70, fontsize=11
            )
        ax.tick_params(axis='y', labelsize=11)

    plt.tight_layout(rect=[0, 0, 1, 0.95])

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"  💾 Saved figure: {save_path}")

    if show:
        plt.show()
    else:
        plt.close(fig)

    return fig


def run_bloom_trend_analysis(events_df, seasons=('Spring', 'Fall'), year_col='Year',
                             year_range=None, alpha=0.05, dominant_only=False,
                             output_dir=None, show=True):
    """
    Purpose:
        Runs OLS bloom trend statistics across all subareas and requested seasons,
        optionally exports the combined trend summary CSV, and generates the 2x3
        diagnostic panel figure for each `(subarea, season)` pair.

    Input Parameters:
        events_df (pd.DataFrame): Bloom events DataFrame.
        seasons (tuple or list of str, optional): Seasons to analyze and plot. Default is ('Spring', 'Fall').
        year_col (str, optional): Column name representing the event year. Default is 'Year'.
        year_range (tuple of int, optional): Inclusive `(start_year, end_year)` filter. Default is None.
        alpha (float, optional): Significance threshold for trend flagging. Default is 0.05.
        dominant_only (bool, optional): If True, retains only the largest bloom per year. Default is False.
        output_dir (str, optional): Directory to save PNG figures and `phytobloom_trend_summary.csv`. Default is None.
        show (bool, optional): If True, displays each figure interactively. Default is True.

    Returns:
        pd.DataFrame: Combined OLS trend summary table returned by `compute_bloom_trends()`.

    Examples:
        # Run full Spring/Fall bloom trend analysis and save outputs to a folder
        trends_df = run_bloom_trend_analysis(events_df, output_dir="./PLOTS/BLOOM_TRENDS", show=False)
    """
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