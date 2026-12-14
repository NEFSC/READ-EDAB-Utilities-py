import xarray as xr
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import calendar
import re
from scipy import stats
from utilities import bootstrap_environment, get_lut_products

"""
Purpose:
    PLOTTING_UTILITIES is a collection of shared utility functions and constants
    for formatting axes, dates, product metadata, climatologies, shading, trends,
    and variable resolution across satellite data plotting routines.

Main Functions:
    - get_default_ylim: Resolves default or user-overridden y-axis limits for a product and period.
    - get_product_plot_info: Retrieves display title, formatted units, ylabel, and plot limits from LUT_Products.
    - get_month_ticks: Returns (and optionally applies) major/minor tick locations and month labels for a 1-365 day-of-year x-axis.
    - assign_plot_x: Converts a DataFrame's date column into 1-365 day-of-year x-coordinates, centering monthly data at month midpoints.
    - compute_temporal_climatology: Computes an on-the-fly temporal climatology (center, SD, geometric SD, percentiles, min/max) and annual baseline.
    - plot_climatology_shading: Applies configurable climatology variability shading (percentiles, SD, geometric SD, or min-max) to a Matplotlib Axes.
    - compute_monthly_trends: Computes interannual linear trends (OLS or Theil-Sen/Kendall) for each calendar month.
    - resolve_plot_vars: Auto-discovers or validates one or more (var_label, col_name) pairs from an extracted DataFrame.

Helper Functions:
    - format_units_mathtext: Converts common CF/ASCII unit strings into Matplotlib mathtext.
    - _geom_bounds: Computes geometric +/- 1 SD bounds in log space for strictly positive series.

Constants:
    - SEASON_COLORS: Default color palette mapping bloom seasons ('Spring', 'Summer', 'Fall', 'Winter') to hex colors.
    - DEFAULT_PERIOD_YLIMS: Nested dictionary of default y-axis limits keyed by product and period code.
    - MONTH_STARTS / MONTH_MIDS / MONTH_ABBRS: Standard non-leap-year day-of-year starts, midpoints, and uppercase abbreviations for each month.

Copyright:
    Copyright (C) 2026, Department of Commerce, National Oceanic and Atmospheric Administration, National Marine Fisheries Service,
    Northeast Fisheries Science Center, Narragansett Laboratory.
    This software may be used, copied, or redistributed as long as it is not sold and this copyright notice is reproduced on each copy made.
    This routine is provided AS IS without any express or implied warranties whatsoever.

Author:
    This program was written on December 10, 2026 by Kimberly J. W. Hyde, Northeast Fisheries Science Center | NOAA Fisheries | U.S. Department of Commerce, 28 Tarzwell Dr, Narragansett, RI 02882

Modification History:
    Dec 10, 2026 - KJWH: Initial creation with get_month_ticks(), assign_plot_x(), and shared calendar/season constants.
    Dec 14, 2026 - KJWH: Standardized module header, function docstrings, and numbered within-function comments to match NOAA/NEFSC documentation style.
                         Documented get_default_ylim(), format_units_mathtext(), get_product_plot_info(), compute_temporal_climatology(),
                         plot_climatology_shading(), compute_monthly_trends(), and resolve_plot_vars().
"""

# --- SHARED CONSTANTS ---

SEASON_COLORS = {
    'Spring': '#66c2a5',
    'Summer': '#8da0cb',
    'Fall':   '#fc8d62',
    'Winter': '#e78ac3',
}

# Default y-axis limits by product and period (override anytime with `ylim=(min, max)` or `ylim="auto"`)
DEFAULT_PERIOD_YLIMS = {
    "CHL": {
        "D":   (0, 3.5),
        "D3":  (0, 3.5),
        "D7":  (0, 3.0),
        "DOY": (0, 3.0),
        "W":   (0, 3.0),
        "M":   (0, 2.0),
    },
    "SST": {
        "D":   (0, 30.0),
        "D7":  (0, 30.0),
        "W":   (0, 28.0),
        "M":   (0, 26.0),
    },
}

MONTH_STARTS = [1, 32, 60, 91, 121, 152, 182, 213, 244, 274, 305, 335, 366]
MONTH_MIDS   = [(MONTH_STARTS[i] + MONTH_STARTS[i + 1]) / 2.0 for i in range(12)]
MONTH_ABBRS  = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]


# --- PRODUCT METADATA & AXIS DEFAULTS ---

def get_default_ylim(prod, period, ylim=None):
    """
    Purpose:
        Resolves the y-axis limits for a given product and period, honoring explicit
        user overrides or falling back to `DEFAULT_PERIOD_YLIMS`.

    Input Parameters:
        prod (str): Logical product code (e.g., 'CHL', 'SST').
        period (str): Time period code (e.g., 'D', 'D7', 'W', 'M').
        ylim (tuple, str, or None, optional): Explicit (ymin, ymax) tuple, 'auto' to use
            Matplotlib autoscaling, or None to look up the default. Default is None.

    Returns:
        tuple or None: (ymin, ymax) tuple if resolved, or None for Matplotlib autoscaling.

    Examples:
        # Look up the default weekly CHL y-axis limits
        ylim = get_default_ylim("CHL", "W")

        # Bypass defaults and let Matplotlib autoscale
        ylim = get_default_ylim("CHL", "W", ylim="auto")
    """
    if ylim == "auto":
        return None
    if ylim is not None:
        return ylim
    return DEFAULT_PERIOD_YLIMS.get(prod.upper().strip(), {}).get(period.upper().strip())


def format_units_mathtext(units_str):
    """
    Purpose:
        Converts common CF/ASCII unit strings (e.g., 'mg m^-3', 'degrees_C', 'm^-1')
        into clean Matplotlib mathtext for axis labels.

    Input Parameters:
        units_str (str or float): Raw unit string from metadata, or NaN/empty value.

    Returns:
        str: Matplotlib mathtext string (or empty string if input is missing/NaN).
    """
    if not units_str or (isinstance(units_str, float) and np.isnan(units_str)):
        return ""

    u = str(units_str).strip()
    if u.lower() in ("degrees_c", "degree_c", "deg_c", "degc", "c"):
        return r"$^\circ\mathrm{C}$"

    if "^" in u:
        # Convert e.g. 'mg m^-3' -> r'$\mathrm{mg\ m^{-3}}$'
        u_tex = re.sub(r"\^(-?\d+)", r"^{\1}", u).replace(" ", r"\ ")
        return rf"$\mathrm{{{u_tex}}}$"

    return u


def get_product_plot_info(prod, metapath=None):
    """
    Purpose:
        Retrieves standardized plotting metadata (display title, formatted units,
        ylabel, plot bounds, and log flag) for a product from LUT_Products.

    Input Parameters:
        prod (str): Logical product code (e.g., 'CHL', 'SST', 'PP').
        metapath (str, optional): Optional override path to the metadata workbook.
            Default is None (uses environment default).

    Returns:
        dict: Dictionary with keys 'title', 'units', 'ylabel', 'plot_min',
            'plot_max', and 'plot_log'.

    Examples:
        # Retrieve formatted title and ylabel for chlorophyll-a
        pinfo = get_product_plot_info("CHL")
        ax.set_ylabel(pinfo["ylabel"])
    """
    # 1. Look up product row in LUT_Products (fallback cleanly to empty dict)
    prod_key = prod.upper().strip()
    try:
        lut = get_lut_products(metapath=metapath)
        row = lut.get(prod_key, {})
    except Exception:
        row = {}

    # 2. Clean display title and strip legacy IDL formatting codes (e.g., '!8', '!x', '!N')
    raw_title = row.get("plot_title") or row.get("long_name") or prod_key
    clean_title = re.sub(r"![A-Za-z0-9]", "", str(raw_title)).strip()

    # 3. Format units as mathtext and assemble ylabel
    raw_units = row.get("plot_units") or row.get("units") or ""
    fmt_units = format_units_mathtext(raw_units)
    ylabel = f"{clean_title} ({fmt_units})" if fmt_units else clean_title

    return {
        "title": clean_title,
        "units": fmt_units,
        "ylabel": ylabel,
        "plot_min": row.get("plot_min"),
        "plot_max": row.get("plot_max"),
        "plot_log": bool(row.get("plot_log")) if row.get("plot_log") is not None else False,
    }


# --- TIME & AXIS TICK UTILITIES ---

def get_month_ticks(
    label_style="letter",   # "letter" ('J'), "abbr" ('Jan'), "abbr_dot" ('Jan.'), or "full" ('January')
    n_major=12,             # 12 (every month), 6 (every 2nd), 4 (quarterly), 3, 2, 1
    n_minor=0,              # 0 (none), 12 (all months), or "boundaries" (1st of each month)
    position="mid",         # "mid" (middle of month) or "start" (1st of month)
    ax=None,                # Optional matplotlib Axes to format directly
):
    """
    Purpose:
        Returns major tick positions, major labels, and minor tick positions for a
        1-365 day-of-year x-axis. If `ax` is provided, applies them directly.

    Input Parameters:
        label_style (str, optional): Month label format: 'letter' ('J'), 'abbr' ('Jan'),
            'abbr_dot' ('Jan.'), or 'full' ('January'). Default is 'letter'.
        n_major (int, optional): Number of evenly spaced major ticks across the year;
            must evenly divide 12 (1, 2, 3, 4, 6, or 12). Default is 12.
        n_minor (int or str, optional): Minor tick configuration: 0 (none), a divisor of 12,
            'boundaries' (1st of each month), or an arbitrary integer count across 1-365.
            Default is 0.
        position (str, optional): Tick placement within each month: 'mid' (midpoint) or
            'start' (1st of month). Default is 'mid'.
        ax (matplotlib.axes.Axes, optional): Axes object to format directly. Default is None.

    Returns:
        dict: Dictionary with keys 'major_ticks', 'major_labels', and 'minor_ticks'.

    Examples:
        # 1. Single letters at every month midpoint (J, F, M ... D)
        get_month_ticks(label_style="letter", n_major=12, position="mid", ax=ax)

        # 2. Abbreviated every 2 months (Jan, Mar, May...) with minor ticks on the off-months
        get_month_ticks(label_style="abbr", n_major=6, n_minor=12, position="mid", ax=ax)

        # 3. Full month names quarterly (January, April, July, October) with month-boundary minor ticks
        get_month_ticks(label_style="full", n_major=4, n_minor="boundaries", position="mid", ax=ax)
    """
    # 1. Build full list of 12 month labels in the requested style
    full_names = list(calendar.month_name)[1:]      # ['January', ..., 'December']
    abbr_names = list(calendar.month_abbr)[1:]      # ['Jan', ..., 'Dec']

    style = label_style.lower()
    if style == "letter":
        all_labels = [m[0] for m in abbr_names]
    elif style == "abbr":
        all_labels = abbr_names
    elif style == "abbr_dot":
        all_labels = [f"{m}." if len(full_names[i]) > 4 else full_names[i] for i, m in enumerate(abbr_names)]
    elif style == "full":
        all_labels = full_names
    else:
        raise ValueError(f"Unknown label_style '{label_style}'. Use 'letter', 'abbr', 'abbr_dot', or 'full'.")

    # 2. Compute evenly spaced major ticks
    base_positions = MONTH_MIDS if position == "mid" else MONTH_STARTS[:12]

    if n_major not in (1, 2, 3, 4, 6, 12):
        raise ValueError("n_major must evenly divide 12 (choose from 1, 2, 3, 4, 6, 12).")
    major_step = 12 // n_major
    major_idx = list(range(0, 12, major_step))
    major_ticks = [base_positions[i] for i in major_idx]
    major_labels = [all_labels[i] for i in major_idx]

    # 3. Compute optional minor ticks
    if n_minor == "boundaries":
        minor_ticks = MONTH_STARTS[:12]
    elif not n_minor:
        minor_ticks = []
    elif n_minor in (1, 2, 3, 4, 6, 12):
        minor_step = 12 // n_minor
        minor_ticks = [base_positions[i] for i in range(0, 12, minor_step) if i not in major_idx]
    else:
        # Arbitrary number of evenly spaced minor ticks across 1-365
        minor_ticks = np.linspace(1, 365, int(n_minor)).tolist()

    # 4. Apply directly to Axes if supplied
    if ax is not None:
        ax.set_xlim(1, 365)
        ax.set_xticks(major_ticks)
        ax.set_xticklabels(major_labels)
        if minor_ticks:
            ax.set_xticks(minor_ticks, minor=True)
            ax.tick_params(axis="x", which="minor", length=3)

    return {
        "major_ticks": major_ticks,
        "major_labels": major_labels,
        "minor_ticks": minor_ticks,
    }


def assign_plot_x(df, period_code, date_col="Date"):
    """
    Purpose:
        Converts a DataFrame's date column into 1-365 day-of-year x-coordinates.
        Monthly ('M' / 'MONTH') records are centered at each month's midpoint.

    Input Parameters:
        df (pd.DataFrame): Input DataFrame containing a date column.
        period_code (str): Period code (e.g., 'D', 'D7', 'W', 'M', 'MONTH').
        date_col (str, optional): Name of the date column in `df`. Default is 'Date'.

    Returns:
        pd.Series: Numeric day-of-year x-coordinates aligned with `df`.
    """
    dt = pd.to_datetime(df[date_col])
    if str(period_code).upper() in ("M", "MONTH"):
        return dt.dt.month.map(lambda m: MONTH_MIDS[m - 1])
    return dt.dt.dayofyear


# --- CLIMATOLOGY & SHADING ---

def _geom_bounds(series):
    """
    Purpose:
        Computes geometric +/- 1 SD bounds, exp(mean(ln(x)) +/- std(ln(x))),
        for strictly positive values in a Series.

    Input Parameters:
        series (pd.Series): Numeric values for a single temporal bin.

    Returns:
        tuple: (geom_lower, geom_upper) as floats, or (np.nan, np.nan) if fewer than
            2 positive values are available.
    """
    pos = series[series > 0].dropna()
    if len(pos) < 2:
        return (np.nan, np.nan)
    log_vals = np.log(pos)
    mu, sd = log_vals.mean(), log_vals.std()
    return (float(np.exp(mu - sd)), float(np.exp(mu + sd)))


def compute_temporal_climatology(
    df,
    period,
    var_name="CHL_Median",
    clim_range=None,
    clim_stat="median",
    date_col="Date",
):
    """
    Purpose:
        Computes an on-the-fly temporal climatology (center, interannual SD,
        geometric SD bounds, 10th/25th/75th/90th percentiles, min, max) and
        overall annual climatology from a multi-year extracted time-series DataFrame.

    Input Parameters:
        df (pd.DataFrame): Multi-year extracted time-series DataFrame for a single subarea.
        period (str): Period code ('M', 'W', 'D', 'D3', 'D7', 'D8').
        var_name (str, optional): Target data column name. Default is 'CHL_Median'.
        clim_range (tuple of int, optional): Inclusive (start_year, end_year) baseline range.
            If None, uses all available years in `df`. Default is None.
        clim_stat (str, optional): Center statistic, 'median' or 'mean'. Default is 'median'.
        date_col (str, optional): Name of the date column in `df`. Default is 'Date'.

    Returns:
        tuple: (clim_df, annual_clim_val, actual_range) where `clim_df` is a DataFrame of
            per-bin climatology statistics sorted by `plot_x`, `annual_clim_val` is the
            scalar overall baseline value, and `actual_range` is (min_year, max_year).

    Examples:
        # Compute 1997-2020 weekly median climatology for chlorophyll-a
        clim_df, ann_val, (y1, y2) = compute_temporal_climatology(
            sa_df, period="W", var_name="CHL_Median", clim_range=(1997, 2020)
        )
    """
    # 1. Parse dates and filter to requested climatology baseline years
    period = period.upper().strip()
    work = df.copy()
    work["Date_dt"] = pd.to_datetime(work[date_col])
    work["Year"] = work["Date_dt"].dt.year

    if clim_range is not None:
        y1, y2 = clim_range
        work = work[(work["Year"] >= y1) & (work["Year"] <= y2)]

    if work.empty:
        raise ValueError(f"No data available within climatology range {clim_range}.")

    actual_range = (int(work["Year"].min()), int(work["Year"].max()))

    # 2. Assign canonical temporal bins and x-positions
    if period == "M":
        work["bin"] = work["Date_dt"].dt.month
        work["plot_x"] = work["bin"].map(lambda m: MONTH_MIDS[m - 1])
    elif period == "W":
        # Use canonical week midpoints to avoid ISO week 1 Dec/Jan DOY averaging artifacts
        work["bin"] = work["Date_dt"].dt.isocalendar().week.astype(int)
        work = work[work["bin"] <= 52]  # Drop sparse ISO week 53
        work["plot_x"] = (work["bin"] - 1) * 7 + 4
    else:  # D, D3, D7, D8
        work["bin"] = work["Date_dt"].dt.dayofyear
        work = work[work["bin"] <= 365]  # Drop leap-day DOY 366
        work["plot_x"] = work["bin"]

    # 3. Aggregate per-bin climatology statistics
    agg_func = "median" if clim_stat == "median" else "mean"

    clim_df = (
        work.groupby("bin", as_index=False)
        .agg(
            plot_x=("plot_x", "mean"),
            clim=(var_name, agg_func),
            std=(var_name, "std"),
            p10=(var_name, lambda s: s.quantile(0.10)),
            p25=(var_name, lambda s: s.quantile(0.25)),
            p75=(var_name, lambda s: s.quantile(0.75)),
            p90=(var_name, lambda s: s.quantile(0.90)),
            min=(var_name, "min"),
            max=(var_name, "max"),
            n=(var_name, "count"),
        )
        .sort_values("plot_x")
    )

    # 4. Add geometric +/- 1 SD bounds (safe for strictly positive variables like CHL)
    geom_b = work.groupby("bin")[var_name].apply(_geom_bounds)
    clim_df["geom_lower"] = clim_df["bin"].map(lambda b: geom_b[b][0])
    clim_df["geom_upper"] = clim_df["bin"].map(lambda b: geom_b[b][1])

    annual_clim_val = float(getattr(work[var_name], agg_func)())
    return clim_df, annual_clim_val, actual_range


def plot_climatology_shading(
    ax,
    clim,
    shading="p10_p90",
    clim_label="Climatology",
    prod="CHL",
    color="lightgray",
    alpha=0.55,
    zorder=1,
):
    """
    Purpose:
        Applies climatology variability shading to a Matplotlib Axes using output
        from `compute_temporal_climatology()`.

    Input Parameters:
        ax (matplotlib.axes.Axes): Target Axes object to shade.
        clim (pd.DataFrame): Climatology DataFrame returned by `compute_temporal_climatology()`.
        shading (str or None, optional): Shading envelope mode: 'p10_p90' (10th-90th pct),
            'p25_p75' or 'iqr' (25th-75th pct), 'stdev' (arithmetic +/- 1 SD),
            'geom_stdev' (geometric +/- 1 SD), 'minmax' (min-max), or None (no shading).
            Default is 'p10_p90'.
        clim_label (str, optional): Base legend label prefix. Default is 'Climatology'.
        prod (str, optional): Product code; used to clamp lower SD bound at 0 for CHL.
            Default is 'CHL'.
        color (str, optional): Matplotlib fill color. Default is 'lightgray'.
        alpha (float, optional): Fill opacity (0 to 1). Default is 0.55.
        zorder (int or float, optional): Drawing order on the Axes. Default is 1.

    Returns:
        None: Draws the shaded polygon directly onto `ax`.

    Examples:
        # Add default 10th-90th percentile climatology shading
        plot_climatology_shading(ax, clim, shading="p10_p90", clim_label="Climatology (1997-2020)")
    """
    if not shading:
        return

    # 1. Resolve lower/upper bounds and legend label for the requested shading mode
    mode = str(shading).lower().strip()
    if mode == "p10_p90":
        lower, upper = clim["p10"], clim["p90"]
        lbl = f"{clim_label} (10th–90th pct)"
    elif mode in ("p25_p75", "iqr"):
        lower, upper = clim["p25"], clim["p75"]
        lbl = f"{clim_label} (25th–75th pct)"
    elif mode == "stdev":
        lower = np.maximum(0, clim["clim"] - clim["std"]) if prod.upper() == "CHL" else (clim["clim"] - clim["std"])
        upper = clim["clim"] + clim["std"]
        lbl = f"{clim_label} ± 1 SD"
    elif mode == "geom_stdev":
        lower, upper = clim["geom_lower"], clim["geom_upper"]
        lbl = f"{clim_label} ± 1 Geom SD"
    elif mode == "minmax":
        lower, upper = clim["min"], clim["max"]
        lbl = f"{clim_label} (Min–Max)"
    else:
        raise ValueError(
            f"Unknown shading '{shading}'. Choose from 'p10_p90', 'p25_p75', 'stdev', 'geom_stdev', 'minmax', or None."
        )

    # 2. Draw shaded envelope
    ax.fill_between(
        clim["plot_x"], lower, upper,
        color=color, alpha=alpha, label=lbl, zorder=zorder
    )


# --- TREND & VARIABLE RESOLUTION ---

def compute_monthly_trends(
    df,
    var_name,
    date_col="Date",
    method="ols",          # "ols" or "theil_sen"
    alpha=0.05,            # Significance threshold
    min_years=5,
):
    """
    Purpose:
        Computes interannual linear trends for each calendar month (1-12) using
        either ordinary least squares (OLS) or non-parametric Theil-Sen / Kendall's tau.

    Input Parameters:
        df (pd.DataFrame): Extracted time-series DataFrame for a single subarea.
        var_name (str): Target data column name to evaluate.
        date_col (str, optional): Name of the date column in `df`. Default is 'Date'.
        method (str, optional): Regression method, 'ols' or 'theil_sen'. Default is 'ols'.
        alpha (float, optional): Two-sided p-value threshold for significance. Default is 0.05.
        min_years (int, optional): Minimum number of valid years required to fit a trend.
            Default is 5.

    Returns:
        pd.DataFrame: 12-row DataFrame with columns ['month', 'n', 'start_year', 'end_year',
            'slope', 'intercept', 'slope_per_decade', 'p_value', 'stat', 'significant'].
            Note: `stat` holds R^2 for 'ols' and Kendall's tau for 'theil_sen'.

    Examples:
        # Compute non-parametric monthly chlorophyll trends at p < 0.05
        trends_df = compute_monthly_trends(sa_df, var_name="CHL_Median", method="theil_sen")
    """
    # 1. Collapse to one median value per (Year, Month) in case sub-monthly data is passed
    work = df.copy()
    work["Date_dt"] = pd.to_datetime(work[date_col])
    work["Year"] = work["Date_dt"].dt.year
    work["Month"] = work["Date_dt"].dt.month

    monthly = (
        work.groupby(["Year", "Month"], as_index=False)[var_name]
        .median()
        .dropna(subset=[var_name])
    )

    # 2. Fit interannual trend separately for each calendar month
    rows = []
    for m in range(1, 13):
        sub = monthly[monthly["Month"] == m].sort_values("Year")
        x = sub["Year"].to_numpy(dtype=float)
        y = sub[var_name].to_numpy(dtype=float)
        n = len(x)

        if n < min_years or np.nanstd(y) == 0:
            rows.append({
                "month": m, "n": n,
                "start_year": int(x.min()) if n else np.nan,
                "end_year": int(x.max()) if n else np.nan,
                "slope": np.nan, "intercept": np.nan,
                "slope_per_decade": np.nan, "p_value": np.nan,
                "stat": np.nan, "significant": False,
            })
            continue

        if method == "theil_sen":
            slope, intercept, _, _ = stats.theilslopes(y, x)
            tau, p_val = stats.kendalltau(x, y)
            stat_val = tau
        else:  # "ols"
            res = stats.linregress(x, y)
            slope, intercept, p_val, stat_val = res.slope, res.intercept, res.pvalue, res.rvalue ** 2

        rows.append({
            "month": m,
            "n": n,
            "start_year": int(x.min()),
            "end_year": int(x.max()),
            "slope": float(slope),
            "intercept": float(intercept),
            "slope_per_decade": float(slope * 10.0),
            "p_value": float(p_val),
            "stat": float(stat_val),
            "significant": bool(p_val < alpha),
        })

    return pd.DataFrame(rows)


def resolve_plot_vars(df, prod, var_name=None, default_stat="Median"):
    """
    Purpose:
        Resolves one or more (var_label, col_name) pairs from an extracted DataFrame.
        Supports both single-variable CSVs (e.g., CHL) and multi-variable CSVs
        (e.g., PP_Eppley and PP_VGPM).

    Input Parameters:
        df (pd.DataFrame): Extracted time-series DataFrame.
        prod (str): Logical product code (used in error messages if no columns match).
        var_name (str, list of str, or None, optional): Explicit column name(s) or base
            prefix(es) (e.g., 'PP_VGPM' -> 'PP_VGPM_Median'). If None, auto-discovers
            all columns ending with `_{default_stat}`. Default is None.
        default_stat (str, optional): Statistical suffix to match when `var_name` is None
            or given as a base prefix. Default is 'Median'.

    Returns:
        list of tuple: List of (var_label, col_name) pairs, where `var_label` has the
            statistical suffix stripped (e.g., [('PP_Eppley', 'PP_Eppley_Median')]).

    Examples:
        # Auto-discover all median columns in a PP extracted CSV
        target_vars = resolve_plot_vars(data_df, prod="PP")

        # Resolve a single model prefix
        target_vars = resolve_plot_vars(data_df, prod="PP", var_name="PP_VGPM")
    """
    cols = list(df.columns)
    cols_lower = {c.lower(): c for c in cols}
    suffix = f"_{default_stat}"
    suffix_l = suffix.lower()

    def _strip_stat(col):
        for s in ("_Median", "_Mean", "_Min", "_Max", "_Stdev", "_Geom_Mean", "_Sum"):
            if col.lower().endswith(s.lower()):
                return col[:-len(s)]
        return col

    # 1. Resolve user-specified variable(s) by exact column name or base prefix
    if var_name is not None:
        req = [var_name] if isinstance(var_name, str) else list(var_name)
        resolved = []
        for item in req:
            key = item.strip().lower()
            if key in cols_lower:
                col = cols_lower[key]
            elif f"{key}{suffix_l}" in cols_lower:
                col = cols_lower[f"{key}{suffix_l}"]
            else:
                avail = [c for c in cols if c.lower().endswith(suffix_l)]
                raise KeyError(f"Column '{item}' not found. Available '{suffix}' columns: {avail}")
            resolved.append((_strip_stat(col), col))
        return resolved

    # 2. Auto-discover all columns matching the default statistical suffix
    stat_cols = [c for c in cols if c.lower().endswith(suffix_l)]
    if not stat_cols:
        raise KeyError(f"No '*{suffix}' columns found in DataFrame for product '{prod}'.")

    return [(_strip_stat(c), c) for c in stat_cols]
