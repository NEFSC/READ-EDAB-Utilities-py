from datetime import datetime, date, timedelta
import numpy as np
from pathlib import Path
import re
import calendar

from utilities import bootstrap_environment
env = bootstrap_environment(verbose=False)

"""
Purpose:
    DATE_UTILITIES is a collection of utility functions for parsing, normalizing,
    formatting, and generating date sequences, date ranges, source-file timestamps,
    and ISO 8601 durations across satellite processing workflows.

Main Functions:
    - get_dates: Generates normalized sequences of days, DOYs, ISO weeks, months, seasons, or years from flexible date inputs.
    - get_source_file_dates: Extracts standardized date strings from raw source satellite filenames.
    - get_daterange: Standardizes flexible date/year/month inputs into a two-element ['YYYYMMDD', 'YYYYMMDD'] range.
    - get_current_utc_timestamp: Returns the current UTC timestamp in ISO 8601 format ('YYYY-MM-DDTHH:MM:SSZ').
    - format_iso_duration: Converts a floating-point number of days into an ISO 8601 duration string.

Helper Functions:
    - format_date: Formats a date or datetime object into a requested string, tuple, or date representation.

Copyright:
    Copyright (C) 2026, Department of Commerce, National Oceanic and Atmospheric Administration, National Marine Fisheries Service,
    Northeast Fisheries Science Center, Narragansett Laboratory.
    This software may be used, copied, or redistributed as long as it is not sold and this copyright notice is reproduced on each copy made.
    This routine is provided AS IS without any express or implied warranties whatsoever.

Author:
    This program was written on August 01, 2025 by Kimberly J. W. Hyde, Northeast Fisheries Science Center | NOAA Fisheries | U.S. Department of Commerce, 28 Tarzwell Dr, Narragansett, RI 02882

Modification History:
    Aug 01, 2025 - KJWH: Initial code written.
    Sep 18, 2025 - KJWH: Updated documentation.
    Dec 14, 2026 - KJWH: Standardized module header (corrected Purpose, Main/Helper Functions, Copyright, Modification History),
                         added missing format_date() docstring, standardized all function docstrings (Purpose, Input Parameters, Returns, Examples),
                         and added section banners to match NOAA/NEFSC documentation style.
"""


# --- DATE FORMATTING & SEQUENCE GENERATION ---

def format_date(dt, fmt):
    """
    Purpose:
        Formats a `datetime` or `date` object according to a shorthand format token
        (e.g., 'yyyymmdd', 'yyyy-mm-dd', 'tuple', 'datetime') or a standard `strftime` pattern.

    Input Parameters:
        dt (datetime.datetime or datetime.date): Date or datetime object to format.
        fmt (str): Output format token ('yyyymmdd', 'yyyy', 'yyyy-mm-dd', 'yyyymmddhhmmss',
            'tuple', 'datetime') or a valid Python `strftime` format string.

    Returns:
        str, tuple, or datetime.date: Formatted date representation matching `fmt`.
    """
    if fmt == "yyyymmdd":
        return dt.strftime("%Y%m%d")
    elif fmt == "yyyy":
        return dt.strftime("%Y")
    elif fmt == "yyyy-mm-dd":
        return dt.strftime("%Y-%m-%d")
    elif fmt == "yyyymmddhhmmss":
        return dt.strftime("%Y%m%d%H%M%S")
    elif fmt == "tuple":
        return (dt.year, dt.month, dt.day)
    elif fmt == "datetime":
        if isinstance(dt, datetime):
            return dt.date()
        elif isinstance(dt, date):
            return dt
        else:
            raise TypeError(f"Expected date or datetime, got {type(dt)}")
    try:
        return dt.strftime(fmt)
    except Exception:
        raise ValueError(f"Unknown format: {fmt}")


def get_dates(
        dates,
        output="days",   # "days", "doys", "weeks", "months", "seasons", "years"
        day_format='yyyymmdd',
        period_format="tuple", # "datetime", "bounds"
):
    """
    Purpose:
        Generates normalized date or period sequences from flexible date inputs
        (single dates, lists of dates, year ranges, or explicit start/end pairs).
        Supports daily, DOY, ISO week, calendar month, 3-month climatological season
        (JFM, AMJ, JAS, OND), and annual outputs.

    Input Parameters:
        dates (str, int, date, datetime, or list): Input date specification, such as a single
            date string ('YYYYMMDD' or 'YYYY-MM-DD'), date/datetime object, integer year (e.g., 2023),
            list of dates/years, or two-element start/end range. Returns None if None.
        output (str, optional): Target period granularity: 'days', 'doys', 'weeks', 'months',
            'seasons', or 'years'. Default is 'days'.
        day_format (str, optional): Output format for daily sequences when `output='days'`
            (e.g., 'yyyymmdd', 'yyyy-mm-dd', 'yyyymmddhhmmss', 'datetime'). Default is 'yyyymmdd'.
        period_format (str, optional): Representation for non-day periods: 'tuple' (canonical
            period tuple), 'datetime' (period start datetime), or 'bounds' ((start_str, end_str)
            in 'YYYYMMDD' format). Default is 'tuple'.

    Returns:
        list or None: List of formatted days or period representations matching `output`,
            `day_format`, and `period_format`, or None if `dates` is None.

    Examples:
        # Generate all monthly (year, month) tuples for 2024-2025
        get_dates([2024, 2025], output="months", period_format="tuple")

        # Generate daily YYYY-MM-DD strings across a date range
        get_dates(["20250101", "20250110"], output="days", day_format="yyyy-mm-dd")
    """
    # --- LOCAL PARSING & FORMATTING HELPERS ---
    def to_dt(d):
        if isinstance(d, int):
            return date(d, 1, 1)

        if isinstance(d, str):
            # Year-like string
            if d.isdigit() and len(d) == 4:
                return date(int(d), 1, 1)

            for fmt in ("%Y%m%d%H%M%S", "%Y%m%d", "%Y-%m-%d"):
                try:
                    return datetime.strptime(d, fmt)
                except ValueError:
                    pass
            raise ValueError(f"Could not parse string: {d}")

        if isinstance(d, (datetime, date)):
            return d

        raise TypeError(f"Unsupported date type: {type(d)}")

    def apply_period_format(start_dt, end_dt, tuple_value):
        if period_format == "tuple":
            return tuple_value
        if period_format == "datetime":
            return start_dt
        if period_format == "bounds":
            return (start_dt.strftime("%Y%m%d"), end_dt.strftime("%Y%m%d"))
        raise ValueError(f"Unknown period_format: {period_format}")

    # 1. Normalize input list
    if dates is None:
        return None

    if not isinstance(dates, list):
        dates = [dates]

    # Coerce 4-digit year strings to int
    dates = [int(d) if isinstance(d, str) and d.isdigit() and len(d) == 4 else d
             for d in dates]

    # 2. Determine start/end bounds
    if all(isinstance(d, int) for d in dates):
        # Year range
        start = date(dates[0], 1, 1)
        end   = date(dates[-1], 12, 31)

    elif len(dates) == 2:
        # Two endpoints
        start, end = sorted([to_dt(d) for d in dates])

    else:
        # List of individual dates
        parsed = [to_dt(d) for d in dates]
        if output == "days":
            return [format_date(d, day_format) for d in parsed]

        # For weeks/months/seasons/years, treat as range
        start = min(parsed)
        end   = max(parsed)

    # Ensure datetime instances
    if isinstance(start, date) and not isinstance(start, datetime):
        start = datetime(start.year, start.month, start.day)
    if isinstance(end, date) and not isinstance(end, datetime):
        end = datetime(end.year, end.month, end.day)

    # 3. Generate requested output sequence
    # --- OUTPUT: DAYS ---
    if output == "days":
        out = []
        cur = start
        while cur <= end:
            out.append(format_date(cur, day_format))
            cur += timedelta(days=1)
        return out

    # --- OUTPUT: DOYS ---
    if output == "doys":
        out = []
        cur = start
        while cur <= end:
            year = cur.year
            doy = cur.timetuple().tm_yday
            tup = (year, doy)
            out.append(apply_period_format(cur, cur, tup))
            cur += timedelta(days=1)

        return out

    # --- OUTPUT: WEEKS ---
    if output == "weeks":
        # Snap to ISO week Monday
        cur = start - timedelta(days=start.isocalendar().weekday)
        end_week = end - timedelta(days=end.isocalendar().weekday)

        out = []
        while cur <= end_week:
            iso = cur.isocalendar()
            tup = (iso.year, iso.week)
            out.append(apply_period_format(cur, cur + timedelta(days=6), tup))
            cur += timedelta(days=7)
        return out

    # --- OUTPUT: MONTHS ---
    if output == "months":
        cur = start.replace(day=1)
        end_m = end.replace(day=1)

        out = []
        while cur <= end_m:
            tup = (cur.year, cur.month)
            if cur.month == 12:
                next_month = cur.replace(year=cur.year + 1, month=1, day=1)
            else:
                next_month = cur.replace(month=cur.month + 1, day=1)
            end_dt = next_month - timedelta(days=1)
            out.append(apply_period_format(cur, end_dt, tup))
            cur = next_month
        return out

    # --- OUTPUT: SEASONS ---
    if output == "seasons":

        def season_start_month(m):
            if m in (1,2,3): return 1
            if m in (4,5,6): return 4
            if m in (7,8,9): return 7
            return 10

        cur = start.replace(month=season_start_month(start.month), day=1)
        end_s = end.replace(month=season_start_month(end.month), day=1)

        out = []
        while cur <= end_s:
            m = cur.month
            if m == 1:  code = "JFM"
            elif m == 4: code = "AMJ"
            elif m == 7: code = "JAS"
            else:        code = "OND"

            if m == 10:
                next_season = cur.replace(year=cur.year + 1, month=1, day=1)
            else:
                next_season = cur.replace(month=m + 3, day=1)
            end_dt = next_season - timedelta(days=1)

            tup = (cur.year, code)
            out.append(apply_period_format(cur, end_dt, tup))

            cur = next_season
        return out

    # --- OUTPUT: YEARS ---
    if output == "years":
        out = []
        for y in range(start.year, end.year + 1):
            s = datetime(y, 1, 1)
            e = datetime(y, 12, 31)
            tup = (y,)
            out.append(apply_period_format(s, e, tup))
        return out

    raise ValueError(f"Unknown output type: {output}")


# --- SOURCE FILENAME & RANGE PARSING ---

def get_source_file_dates(files, format="yyyymmdd", placeholder=None):
    """
    Purpose:
        Extracts standardized date strings from raw source satellite filenames across
        multiple dataset naming conventions (ACSPO, MUR, CORALSST, OCCCI, GlobColour, OISST).

    Input Parameters:
        files (list): List of file paths or filenames to extract dates from.
        format (str, optional): Output date format passed to `format_date()` (e.g.,
            'yyyymmdd', 'yyyy-mm-dd', 'datetime'). Default is 'yyyymmdd'.
        placeholder (any, optional): Value returned when a filename does not match any
            known date pattern (e.g., None, '', or 'NA'). Default is None.

    Returns:
        list: List of formatted dates (or `placeholder` values) aligned with `files`.

    Examples:
        # Extract YYYYMMDD dates from a list of raw GlobColour NetCDF paths
        dates = get_source_file_dates(raw_files, format="yyyymmdd")
    """
    def extract_raw_date(filename):
        # Match date tokens across supported satellite source naming formats
        patterns = [
            r"^(\d{14})",                                   # e.g. ACSPO, MUR
            r"[-_](\d{8})(?=[-_\.])",                       # e.g. CORALSST, OCCCI, GlobColour
            r"\.mean\.(\d{4})\.nc$",                        # e.g. OISST
        ]

        basename = Path(filename).name
        for p in patterns:
            m = re.search(p, basename)
            if m:
                return m.group(1)
        return None

    def parse_date_string(s):
        for fmt in ("%Y%m%d%H%M%S", "%Y%m%d", "%Y"):
            try:
                return datetime.strptime(s, fmt)
            except ValueError:
                continue
        return None

    # 1. Extract, parse, and format the date for each input file
    out = []
    for f in files:
        raw = extract_raw_date(f)
        if not raw:
            out.append(placeholder)
            continue
        dt = parse_date_string(raw)
        if not dt:
            out.append(placeholder)
            continue
        out.append(format_date(dt, format))
    return out


def get_daterange(*args):
    """
    Purpose:
        Standardizes flexible date, month, or year inputs into a two-element list
        `[start_date, end_date]` in 'YYYYMMDD' format.

    Input Parameters:
        *args: One or more date specifications passed as separate arguments or within
            lists/tuples (e.g., 2020, 202011, '2020-01-01', [2000, 2025], ['20200101', '20200315']).

    Returns:
        list or None: Two-element list `[start_date, end_date]` in 'YYYYMMDD' format,
            or None if no valid dates were provided.

    Examples:
        # Expand a single year or year pair into YYYYMMDD bounds
        get_daterange(2020)             # -> ['20200101', '20201231']
        get_daterange([201502, 201601]) # -> ['20150201', '20160131']
    """
    if not args:
        return None

    # 1. Flatten incoming arguments into a single list
    dates = []
    for arg in args:
        if isinstance(arg, (list, tuple)):
            dates.extend(arg)
        else:
            dates.append(arg)

    if not dates:
        return None

    # 2. Parse each entry into one or more bounding datetime objects
    parsed_dates = []

    for d in dates:
        if isinstance(d, datetime):
            parsed_dates.append(d)
            continue
        if isinstance(d, date):
            parsed_dates.append(datetime(d.year, d.month, d.day))
            continue

        # Strip common separators (e.g., "2020-11-01" -> "20201101")
        d_str = str(d).replace("-", "").replace("/", "")

        try:
            if len(d_str) == 4:
                # Single year -> Jan 1 through Dec 31
                year = int(d_str)
                parsed_dates.append(datetime(year, 1, 1))
                parsed_dates.append(datetime(year, 12, 31))

            elif len(d_str) == 6:
                # Year + Month -> 1st through last day of that month
                year = int(d_str[:4])
                month = int(d_str[4:6])
                _, last_day = calendar.monthrange(year, month)
                parsed_dates.append(datetime(year, month, 1))
                parsed_dates.append(datetime(year, month, last_day))

            elif len(d_str) >= 8:
                # Specific calendar date
                parsed_dates.append(datetime.strptime(d_str[:8], "%Y%m%d"))

            else:
                raise ValueError(f"Unrecognized date length/format: {d}")

        except ValueError as e:
            print(f"⚠️ Skipping invalid date '{d}': {e}")
            continue

    if not parsed_dates:
        return None

    # 3. Return absolute min/max bounds formatted as YYYYMMDD
    start_date = min(parsed_dates)
    end_date = max(parsed_dates)

    return [start_date.strftime("%Y%m%d"), end_date.strftime("%Y%m%d")]


# --- ISO 8601 TIMESTAMPS & DURATIONS ---

def get_current_utc_timestamp() -> str:
    """
    Purpose:
        Returns the current UTC timestamp formatted as an ISO 8601 string
        ('YYYY-MM-DDTHH:MM:SSZ') for NetCDF and NCCSV history attributes.

    Input Parameters:
        None

    Returns:
        str: Current UTC time in 'YYYY-MM-DDTHH:MM:SSZ' format.
    """
    return datetime.utcnow().strftime('%Y-%m-%dT%H:%M:%SZ')


def format_iso_duration(days: float) -> str:
    """
    Purpose:
        Converts a floating-point duration in days into an ISO 8601 duration string
        (e.g., 'P7D', 'P1DT43200S'), falling back to 'P1D' for zero duration.

    Input Parameters:
        days (float): Duration length in days.

    Returns:
        str: ISO 8601 duration string.

    Examples:
        # Format a 7.5-day duration for CF/ACDD temporal metadata
        format_iso_duration(7.5)  # -> 'P7DT43200S'
    """
    whole_days = int(np.floor(days))
    fractional_day = days - whole_days
    seconds = int(round(fractional_day * 86400))  # 86400 seconds in a day

    if whole_days == 0 and seconds == 0:
        return "P1D"  # fallback minimum duration

    duration = "P"
    if whole_days > 0:
        duration += f"{whole_days}D"
    if seconds > 0:
        duration += f"T{seconds}S"
    return duration
