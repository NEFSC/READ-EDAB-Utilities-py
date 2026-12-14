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
    for formatting axes, dates, and visual elements across satellite data plotting routines.

Main Functions:
    - get_month_ticks: Returns (and optionally applies) major/minor tick locations and month labels for a 1–365 day-of-year x-axis.
    - assign_plot_x: Converts a DataFrame's date column into 1–365 day-of-year x-coordinates, centering monthly data at month midpoints.
    - compute_temporal_climatology: Computes a temporal climatology (center, interannual SD, min, max) and overall annual climatology from a multi-year extracted time-series DataFrame.

Constants:
    - SEASON_COLORS: Default color palette mapping bloom seasons ('Spring', 'Summer', 'Fall', 'Winter') to hex colors.
    - MONTH_STARTS / MONTH_MIDS: Standard non-leap-year day-of-year start and midpoint positions for each month.

Copywrite: 
    Copyright (C) 2026, Department of Commerce, National Oceanic and Atmospheric Administration, National Marine Fisheries Service,
    Northeast Fisheries Science Center, Narragansett Laboratory.
    This software may be used, copied, or redistributed as long as it is not sold and this copyright notice is reproduced on each copy made.
    This routine is provided AS IS without any express or implied warranties whatsoever.

Author:
    This program was written on December 10, 2026 by Kimberly J. W. Hyde, Northeast Fisheries Science Center | NOAA Fisheries | U.S. Department of Commerce, 28 Tarzwell Dr, Narragansett, RI 02882
  
Modification History:
    Dec 10, 2026 - KJWH: Initial creation with get_month_ticks(), assign_plot_x(), and shared calendar/season constants.

"""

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

def get_default_ylim(prod, period, ylim=None):
    """
    Resolves the y-axis limits for a given product and period.
    - `ylim="auto"` -> returns None (Matplotlib autoscale)
    - `ylim=(ymin, ymax)` -> returns the user-specified tuple
    - `ylim=None` -> looks up DEFAULT_PERIOD_YLIMS[prod][period] (returns None if not defined)
    """
    if ylim == "auto":
        return None
    if ylim is not None:
        return ylim
    return DEFAULT_PERIOD_YLIMS.get(prod.upper().strip(), {}).get(period.upper().strip())


def format_units_mathtext(units_str):
    """
    Converts common CF/ASCII unit strings (e.g., 'mg m^-3', 'degrees_C', 'm^-1')
    into clean Matplotlib mathtext.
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
    Retrieves plotting metadata (title, units, formatted ylabel, min/max, log flag)
    for `prod` from LUT_Products via `get_lut_products()`.
    """
    prod_key = prod.upper().strip()
    try:
        lut = get_lut_products(metapath=metapath)
        row = lut.get(prod_key, {})
    except Exception:
        row = {}

    raw_title = row.get("plot_title") or row.get("long_name") or prod_key
    # Strip legacy IDL formatting codes (e.g., '!8', '!x', '!n', '!D', '!N') if present
    clean_title = re.sub(r"![A-Za-z0-9]", "", str(raw_title)).strip()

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

MONTH_STARTS = [1, 32, 60, 91, 121, 152, 182, 213, 244, 274, 305, 335, 366]
MONTH_MIDS   = [(MONTH_STARTS[i] + MONTH_STARTS[i + 1]) / 2.0 for i in range(12)]
MONTH_ABBRS = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN","JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]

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
            1–365 day-of-year x-axis. If `ax` is provided, applies them directly.

    Returns:
        dict with keys: 'major_ticks', 'major_labels', 'minor_ticks'

    Examples:
        # 1. Single letters at every month midpoint (J, F, M ... D)
            get_month_ticks(label_style="letter", n_major=12, position="mid", ax=ax)

        # 2. Abbreviated every 2 months (Jan, Mar, May...) with minor ticks on the off-months
            get_month_ticks(label_style="abbr", n_major=6, n_minor=12, position="mid", ax=ax)

        # 3. Full month names quarterly (January, April, July, October) with month-boundary minor ticks
            get_month_ticks(label_style="full", n_major=4, n_minor="boundaries", position="mid", ax=ax)

    """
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

    base_positions = MONTH_MIDS if position == "mid" else MONTH_STARTS[:12]

    # Major ticks: evenly spaced subset of the 12 months
    if n_major not in (1, 2, 3, 4, 6, 12):
        raise ValueError("n_major must evenly divide 12 (choose from 1, 2, 3, 4, 6, 12).")
    major_step = 12 // n_major
    major_idx = list(range(0, 12, major_step))
    major_ticks = [base_positions[i] for i in major_idx]
    major_labels = [all_labels[i] for i in major_idx]

    # Minor ticks
    if n_minor == "boundaries":
        minor_ticks = MONTH_STARTS[:12]
    elif not n_minor:
        minor_ticks = []
    elif n_minor in (1, 2, 3, 4, 6, 12):
        minor_step = 12 // n_minor
        minor_ticks = [base_positions[i] for i in range(0, 12, minor_step) if i not in major_idx]
    else:
        # Arbitrary number of evenly spaced minor ticks across 1–365
        minor_ticks = np.linspace(1, 365, int(n_minor)).tolist()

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
    Converts a DataFrame's date column into a 1–365 day-of-year x-coordinate.
    For monthly ('M' / 'MONTH') data, centers points at the middle of each month.
    """
    dt = pd.to_datetime(df[date_col])
    if str(period_code).upper() in ("M", "MONTH"):
        return dt.dt.month.map(lambda m: MONTH_MIDS[m - 1])
    return dt.dt.dayofyear

def _geom_bounds(series):
    """Returns (geom_lower, geom_upper) = exp(mean(ln(x)) ± std(ln(x))) for positive values."""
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
    Computes an on-the-fly temporal climatology (center, interannual SD,
    geometric SD bounds, percentiles, min, max) and overall annual climatology
    from a multi-year extracted time-series DataFrame.
    """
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

    if period == "M":
        work["bin"] = work["Date_dt"].dt.month
        work["plot_x"] = work["bin"].map(lambda m: MONTH_MIDS[m - 1])
    elif period == "W":
        work["bin"] = work["Date_dt"].dt.isocalendar().week.astype(int)
        work = work[work["bin"] <= 52]
        work["plot_x"] = (work["bin"] - 1) * 7 + 4
    else:  # D, D3, D7, D8
        work["bin"] = work["Date_dt"].dt.dayofyear
        work = work[work["bin"] <= 365]
        work["plot_x"] = work["bin"]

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

    # Geometric ±1 SD bounds (safe for strictly positive variables like CHL)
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
    Applies climatology variability shading to `ax`.
    Supported `shading` values:
      - 'p10_p90'    : 10th–90th percentile (default)
      - 'p25_p75'    : 25th–75th percentile (also accepts 'iqr')
      - 'stdev'      : Arithmetic ± 1 SD
      - 'geom_stdev' : Geometric ± 1 SD (exp(mean(ln x) ± std(ln x)))
      - 'minmax'     : Full min–max envelope
      - None         : No shading
    """
    if not shading:
        return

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

    ax.fill_between(
        clim["plot_x"], lower, upper,
        color=color, alpha=alpha, label=lbl, zorder=zorder
    )

def compute_monthly_trends(
    df,
    var_name,
    date_col="Date",
    method="ols",          # "ols" or "theil_sen"
    alpha=0.05,            # Significance threshold
    min_years=5,
):
    """
    Computes interannual linear trends for each calendar month (1–12).

    Returns
    -------
    pd.DataFrame with columns:
        ['month', 'n', 'start_year', 'end_year', 'slope', 'intercept',
         'slope_per_decade', 'p_value', 'stat', 'significant']
    """
    work = df.copy()
    work["Date_dt"] = pd.to_datetime(work[date_col])
    work["Year"] = work["Date_dt"].dt.year
    work["Month"] = work["Date_dt"].dt.month

    # Collapse to one value per (Year, Month) in case D7/W data is passed
    monthly = (
        work.groupby(["Year", "Month"], as_index=False)[var_name]
        .median()
        .dropna(subset=[var_name])
    )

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
    Resolves one or more (var_label, col_name) pairs from an extracted DataFrame.
    - If `var_name` is None: returns all `*{default_stat}` columns (e.g. PP_Eppley_Median, PP_VGPM_Median).
    - If `var_name` is a str or list: resolves exact column names or base prefixes (e.g. 'PP_VGPM' -> 'PP_VGPM_Median').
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

    # Auto-discover all matching stat columns
    stat_cols = [c for c in cols if c.lower().endswith(suffix_l)]
    if not stat_cols:
        raise KeyError(f"No '*{suffix}' columns found in DataFrame for product '{prod}'.")

    return [(_strip_stat(c), c) for c in stat_cols]