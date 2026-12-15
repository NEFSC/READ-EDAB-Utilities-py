import re
import os
import calendar
import datetime
from datetime import datetime, timedelta, date
from pathlib import Path
import numpy as np
from dateutil.relativedelta import relativedelta
from utilities import bootstrap_environment
env = bootstrap_environment(verbose=False)
from utilities import get_dates, get_source_file_dates

"""
Purpose:
    PERIOD_UTILITIES is a collection of utility functions for defining, validating,
    parsing, generating, and mapping temporal period codes (daily, running windows,
    ISO weekly, monthly, seasonal, annual, and climatology) across satellite workflows.

Main Functions:
    - get_default_climatology_range: Returns the default baseline year range (1991-2020), clamped to a dataset's start year if provided.
    - get_token_lengths: Returns the canonical token-length mapping used for period regex parsing.
    - period_info: Returns the master dictionary mapping period codes to statistical processing metadata.
    - get_period_info: Returns a named metadata dictionary and compiled regex for one or all period codes.
    - check_period: Validates a single period token string and returns structured match segments.
    - extract_period_code: Extracts the period code, full period token, segments, years, and climatology range from filename(s).
    - get_period_dates: Extracts the encoded period from filename(s) and returns (start_date, end_date) strings.
    - get_clim_period: Returns the corresponding climatology baseline period code for a statistical period code.
    - date_to_daily_period: Converts a YYYYMMDD string or date/datetime into a daily period token (D_YYYYMMDD).
    - generate_periods: Generates all formatted output period tokens for a period code and date range.
    - map_inputs_to_period: Maps validated input spans to a single canonical output period.
    - get_period_sets: Orchestrates output period token generation and input-file mapping for a date range or file list.

Helper Functions:
    - build_regex (in get_period_info): Builds a strict anchored regex from file_format tokens.
    - build_info (in get_period_info): Builds the full named metadata dictionary for a period code.
    - _fail (in check_period): Returns a standardized validation failure dictionary.
    - seg_value_for / parse_yyyymmdd / parse_yyyymm / token_indices / fail (in get_period_dates): Segment parsing helpers.
    - split_range_by_year (in generate_periods): Splits a continuous date range into per-calendar-year (start, end) pairs.
    - season_bounds (in map_inputs_to_period): Returns (start_date, end_date) for standard 3-month seasons.
    - to_dt / canonical_output_period (in get_period_sets): Converts tokens into canonical mapping structures.

Copyright:
    Copyright (C) 2026, Department of Commerce, National Oceanic and Atmospheric Administration, National Marine Fisheries Service,
    Northeast Fisheries Science Center, Narragansett Laboratory.
    This software may be used, copied, or redistributed as long as it is not sold and this copyright notice is reproduced on each copy made.
    This routine is provided AS IS without any express or implied warranties whatsoever.

Author:
    This program was written on August 01, 2025 by Kimberly J. W. Hyde, Northeast Fisheries Science Center | NOAA Fisheries | U.S. Department of Commerce, 28 Tarzwell Dr, Narragansett, RI 02882

Modification History:
    Sep 25, 2025 - KJWH: Moved period specific functions from statanom_utilities to period_utilities.
    Sep 26, 2025 - KJWH: Created get_period_dates.
    Sep 29, 2025 - KJWH: Finalized get_period_dates function.
                         Created get_period_sets function and period_regex_debug.
    Feb 24, 2026 - KJWH: Fixed D3 and D8 parsing logic and regex error.
                         Added SEA and SEASON seasonal parsing logic and fixed regex error.
    Mar 11, 2026 - KJWH: Finalized get_period_sets().
    Mar 12, 2026 - KJWH: Removed period_regex_debug() and is_leap_year() because no longer used.
                         Updated documentation.
    Apr 15, 2026 - KJWH: Added folder_name field to period_info() metadata and updated documentation.
    Oct 08, 2026 - KJWH: Added climatology_period_code field (for anomaly calculations) to period_info() metadata and updated documentation.
    Oct 09, 2026 - KJWH: get_period_sets will default to the climatology_range if the input files are out of range of the default climatology_range.
    Oct 14, 2026 - KJWH: extract_period_code now returns a climatology range if applicable.
                         Added get_default_climatology_range() to return the default climatology range (1991-2020) and updated get_period_sets to use this default if not provided.
                         Using the new start years added to dataset_defaults() to clamp the start year of the climatology_range if the input files are out of range of the default climatology_range.
    Oct 22, 2026 - KJWH: Added D7 and DD7 for a running 7-day period.
    Dec 14, 2026 - KJWH: Standardized module header (Copyright, Modification History, Main/Helper Functions) and all 12
                         function docstrings (Purpose, Input Parameters, Returns, Examples) to match NOAA/NEFSC style.
"""

def get_default_climatology_range(dataset=None):
    """
    Purpose:
        Returns the default baseline year range `(1991, 2020)` used for climatologies
        and anomalies, clamping the start year to the dataset's first available year
        when `dataset` is provided.

    Input Parameters:
        dataset (str, optional): Dataset name (e.g., 'OCCCI', 'ACSPO') used to look up
            the dataset start year in `dataset_defaults()`. Default is None.

    Returns:
        tuple of int: Two-element `(start_year, end_year)` climatology baseline tuple.

    Examples:
        # Get the clamped climatology baseline for OC-CCI (starts 1997)
        y1, y2 = get_default_climatology_range(dataset="OCCCI")  # -> (1997, 2020)
    """
    from utilities import dataset_defaults
    base_start, base_end = (1991, 2020)
    
    if dataset:
        defaults = dataset_defaults()
        ds_info = defaults.get(dataset.upper())
        if ds_info and len(ds_info) >= 4:
            ds_start = ds_info[3]
            return (max(base_start, ds_start), base_end)
            
    return (base_start, base_end)

def get_token_lengths():
    """
    Purpose:
        Returns the canonical character-length mapping for date/period format tokens
        used by `get_period_info()` regex builders and `check_period()`.

    Input Parameters:
        None

    Returns:
        dict: Dictionary mapping format token strings (e.g., 'YYYY', 'YYYYMMDD', 'WW')
            to their expected digit lengths.
    """
    return {
        "YYYY": 4,
        "YYYYMM": 6,
        "YYYYMMDD": 8,
        "YYYYWW": 6,
        "WW": 2,
        "MM": 2,
        "DD": 2,
        "DDD": 3,
        "DOY": (3, 4, 4),
    }

def period_info(help=False):
    """
    Purpose:
        Returns the master registry mapping period codes (e.g., 'D', 'D7', 'W', 'M',
        'JFM', 'A', 'MONTH') to their 13-element metadata tuples for statistical and
        climatology processing.

    Input Parameters:
        help (bool, optional): If True, returns a human-readable field-index dictionary
            describing each position (0-12) in the tuple instead of the period registry.
            Default is False.

    Returns:
        dict: Mapping of period codes to 13-element metadata tuples (or field descriptions
            when `help=True`).
    """
    fields = {
        "0) groupby": "xarray groupby key used for statistical aggregation",
        "1) input_period_code": "base period used to compute this period",
        "2) is_range": "True if the token encodes a user-defined range period",
        "3) is_running_mean": "True if the period is a running window period",
        "4) is_climatology": "True if the period is a climatological period",
        "5) iso_duration": "ISO 8601 duration string",
        "6) groupby_hint": "xarray expression for grouping (or None)",
        "7) file_format": "filename pattern for this period (period code plus the date format)",
        "8) date_format": "description of date format in filename (e.g. YYYY, YYYYMM, YYYYMMDD_YYYYMMDD)",
        "9) n_date_segments": "number of date segments in the filename (e.g. 1 for YYYYMM, 2 for YYYYMMDD_YYYYMMDD)",
        "10) description": "human-readable description of the type of data associate with the period",
        "11) folder_name": "subfolder name to use for this period type (e.g. 'Daily', 'Monthly', 'Seasonal')",
        "12) climatology_period_code":"The base climatology period code used for anomaly baselines"
    }

    if help:
        return fields
        
    return {
        'D':      ('time','D',False,False,False,'P1D','time','D_YYYYMMDD','YYYYMMDD',1,'Daily','Daily', 'DOY'),
        'DD':     ('time','D',True, False,False,'PnD','time','DD_YYYYMMDD_YYYYMMDD','YYYYMMDD',2,'Range of daily data','Daily', 'DOY'),
        'DOY':    ('doy','D',False,False,True,'','time.dt.dayofyear','DOY_DDD_YYYY_YYYY','DOY',3,'Climatological day of year','Climatology', None),
        'DOYS':   ('doy','DOY',False,False,True,'','time.dt.dayofyear','DOYS_YYYY_YYYY','YYYY',2,'Combined climatological days of year','Climatology', None),

        'D3':     ('day3','D',False,True, False,'P3D',None,'D3_YYYYMMDD_YYYYMMDD','YYYYMMDD',2,'Running 3-day','Day3', 'DOY'),
        'DD3':    ('day3','D3',True, True, False,'P3D',None,'DD3_YYYYMMDD_YYYYMMDD','YYYYMMDD',2,'Range of running 3-day data','Day3', 'DOY'),

        'D7':     ('day7','D',False,True, False,'P7D',None,'D7_YYYYMMDD_YYYYMMDD','YYYYMMDD',2,'Running 7-day','Day7', 'DOY'),
        'DD7':    ('day7','D7',True, True, False,'P7D',None,'DD7_YYYYMMDD_YYYYMMDD','YYYYMMDD',2,'Range of running 7-day data','Day7', 'DOY'),

        'D8':     ('day8','D',False,True, False,'P8D',None,'D8_YYYYMMDD_YYYYMMDD','YYYYMMDD',2,'Running 8-day','Day8', 'DOY'),
        'DD8':    ('day8','D8',True, True, False,'P8D',None,'DD8_YYYYMMDD_YYYYMMDD','YYYYMMDD',2,'Range of running 8-day data','Day8', 'DOY'),

        'W':     ('week','D',False,False,False,'P1W','time.dt.isocalendar().week','W_YYYYWW','YYYYWW',1,'Weekly (ISO week format)','Weekly', 'WEEK'),
        'WW':    ('week','W',True, False,False,'P1W','time.dt.isocalendar().week','WW_YYYYWW_YYYYWW','YYYYWW',2,'Range of weekly data','Weekly', 'WEEK'),
        'WEEK':  ('week','W',False,False,True,'','time.dt.isocalendar().week','WEEK_WW_YYYY_YYYY','YYYY',3,'Climatological ISO week','Climatology', None),
        'WEEKS': ('week','WEEK',False,False,True,'','time.dt.isocalendar().week','WEEKS_YYYY_YYYY','YYYY',2,'Combined climatological ISO week','Climatology', None),

        'M':      ('month','D',False,False,False,'P1M','time.dt.month','M_YYYYMM','YYYYMM',1,'Monthly','Monthly', 'MONTH'),
        'MM':     ('month','M',True, False,False,'P1M','time.dt.month','MM_YYYYMM_YYYYMM','YYYYMM',2,'Range of monthly data','Monthly', 'MONTH'),
        'MONTH':  ('month','M',False,False,True,'P1M','time.dt.month','MONTH_MM_YYYY_YYYY','YYYY',3,'Climatological month','Climatology', None),
        'MONTHS': ('month','MONTH',False,False,True,'P1M','time.dt.month','MONTHS_YYYY_YYYY','YYYY',2,'Combined climatological month','Climatology', None),

        'M3':   ('month3','M',False,True, False,'P3M',None,'M3_YYYYMM_YYYYMM','YYYYMM',2,'Running 3-month','Month3', None),
        'MM3':  ('month3','M3',True, True, False,'P3M',None,'MM3_YYYYMM_YYYYMM','YYYYMM',2,'Range of running 3-month','Month3', None),

        'JFM': ('sea','M',False,False,False,'P3M','time.dt.season','JFM_YYYY','YYYY',1,'Seasonal block JFM','Seasonal', 'SJFM'),
        'AMJ': ('sea','M',False,False,False,'P3M','time.dt.season','AMJ_YYYY','YYYY',1,'Seasonal block AMJ','Seasonal', 'SAMJ'),
        'JAS': ('sea','M',False,False,False,'P3M','time.dt.season','JAS_YYYY','YYYY',1,'Seasonal block JAS','Seasonal', 'SJAS'),
        'OND': ('sea','M',False,False,False,'P3M','time.dt.season','OND_YYYY','YYYY',1,'Seasonal block OND','Seasonal', 'SOND'),
        'SEA': ('sea','M',False,False,False,'P3M','time.dt.season','SEA_YYYY','YYYY',1,'Seasonal blocks for a single year','Seasonal', 'SEASON'),

        'SJFM': ('sea','JFM',False,False,True,'P3M','time.dt.season','SJFM_YYYY_YYYY','YYYY',2,'Climatological seasonal JFM','Climatology', None),
        'SAMJ': ('sea','AMJ',False,False,True,'P3M','time.dt.season','SAMJ_YYYY_YYYY','YYYY',2,'Climatological seasonal AMJ','Climatology', None),
        'SJAS': ('sea','JAS',False,False,True,'P3M','time.dt.season','SJAS_YYYY_YYYY','YYYY',2,'Climatological seasonal JAS','Climatology', None),
        'SOND': ('sea','OND',False,False,True,'P3M','time.dt.season','SOND_YYYY_YYYY','YYYY',2,'Climatological seasonal OND','Climatology', None),
        'SEASON': ('season','SEA',False,False,True,'P3M','time.dt.season','SEASON_YYYY_YYYY','YYYY',2,'Combined climatological season','Climatology', None),

        'A':      ('annual','M',False,False,False,'P1Y','time.dt.year','A_YYYY','YYYY',1,'Annual (monthly inputs)','Annual', 'ANNUAL'),
        'AA':     ('annual','A',True, False,False,'P1Y','time.dt.year','AA_YYYY_YYYY','YYYY',2,'Range of annual','Annual', 'ANNUAL'),
        'ANNUAL': ('annual','A',False,False,True,'P1Y','time.dt.year','ANNUAL_YYYY_YYYY','YYYY',2,'Climatological annual','Climatology', None),

        'Y':      ('year','D',False,False,False,'P1Y','time.dt.year','Y_YYYY','YYYY',1,'Yearly (daily inputs)','Yearly', 'YEAR'),
        'YY':     ('year','Y',True, False,False,'P1Y','time.dt.year','YY_YYYY_YYYY','YYYY',2,'Range of yearly','Yearly', 'YEAR'),
        'YEAR':   ('year','Y',False,False,True,'PnY','time.dt.year','YEAR_YYYY_YYYY','YYYY',2,'Climatological year','Climatology', None),
    }

def get_period_info(period_code=None):
    """
    Purpose:
        Returns a dictionary of named metadata fields and a compiled validation regex
        for a specific period code, or for all registered period codes if none is given.

    Input Parameters:
        period_code (str, optional): Period code key from `period_info()` (e.g., 'W', 'M', 'M3', 'SEASON').
            If None, returns the full dictionary for all period codes. Default is None.

    Returns:
        dict: Named metadata dictionary (including 'regex' and 'file_format_parts') for
            `period_code`, or `{code: info_dict}` for all period codes when `period_code` is None.

    Examples:
        # Retrieve named metadata and regex for monthly files
        m_info = get_period_info("M")
    """
    
    def build_regex(code, file_format, date_format, n_segments):
        """
        Build a strict anchored regex based on file_format tokens.
        Returns (compiled_pattern, parts_list).
        Group naming rules:
        - 'doy' for a leading DDD/DOY token
        - 'week' only if exactly one week-like token appears in the pattern
        - otherwise positional names 'start','mid','end' (unique per pattern)
        """

        TOKEN_LENGTHS = get_token_lengths()   # once at module import

        # Extract tokens after the leading code
        parts = file_format.split("_")[1:]
        if len(parts) < n_segments:
            raise ValueError(f"file_format '{file_format}' for {code} has fewer segments ({len(parts)}) than n_segments={n_segments}")
        parts = parts[:n_segments]

        # validate tokens
        for seg in parts:
            if seg not in TOKEN_LENGTHS:
                raise ValueError(f"Unknown segment token '{seg}' in file_format for {code}")

        rx_parts = []
        for i, seg in enumerate(parts):
            length = TOKEN_LENGTHS[seg]
            if isinstance(length, tuple):
                # file_format tokens should be scalar lengths; mixed-length tuples are for date_format metadata (e.g., DOY)
                raise ValueError(f"Unexpected mixed-length token '{seg}' in file_format for {code}")
            # positional unique group names
            gname = f"seg{i}"
            rx_parts.append(rf"(?P<{gname}>\d{{{length}}})")

        pattern = rf"^{re.escape(code)}_" + "_".join(rx_parts) + r"$"
        return re.compile(pattern), parts
    
    def build_info(code, info):
        (
            groupby,
            input_period_code,
            is_range,
            is_running_mean,
            is_climatology,
            iso_duration,
            groupby_hint,
            file_format,
            date_format,
            n_date_segments,
            description,
            folder_name,
            climatology_period_code,
        ) = info

        pattern, parts = build_regex(code, file_format, date_format, n_date_segments)

        return {
            "groupby": groupby,
            "input_period_code": input_period_code,
            "is_range": is_range,
            "is_running_mean": is_running_mean,
            "is_climatology": is_climatology,
            "iso_duration": iso_duration,
            "groupby_hint": groupby_hint,
            "file_format": file_format,
            "date_format": date_format,
            "n_date_segments": n_date_segments,
            "description": description,
            "folder_name": folder_name,
            "climatology_period_code": climatology_period_code,
            "regex": pattern,
            "file_format_parts": parts,
        }
    
    raw_map = period_info()
    if period_code:
        if period_code not in raw_map:
            raise KeyError(f"Period code '{period_code}' not found in period_info()")
        return build_info(period_code, raw_map[period_code])

    return {code: build_info(code, info) for code, info in raw_map.items()}

def check_period(period_base, diagnostics=False, placeholder="NA"):
    """
    Purpose:
        Validates a single period token string against registered period regexes and
        segment-length rules, returning structured match details or a failure payload.

    Input Parameters:
        period_base (str): Period token or filename stem to validate (e.g., 'D_20200101', 'DOY_234_2015_2025').
        diagnostics (bool, optional): If True, includes an 'error' message string on failure. Default is False.
        placeholder (str, optional): Placeholder string retained for API compatibility. Default is 'NA'.

    Returns:
        dict: On success, `{'ok': True, 'matched_code', 'info', 'parts', 'segments', 'match_obj'}`.
            On failure, `{'ok': False}` (plus `'error'` when `diagnostics=True`).
    """
    # helper to return failure
    def _fail(msg):
        return {"ok": False, "error": msg} if diagnostics else {"ok": False}

    # load supporting metadata (must exist in your module)
    period_map = get_period_info()
    TOKEN_LENGTHS = get_token_lengths()

    # normalize input
    if not isinstance(period_base, str) or not period_base:
        return _fail("Invalid input period string")

    base = Path(period_base).stem  # strip extension if present
    codes_sorted = sorted(period_map.keys(), key=lambda x: -len(x))

    # 1. quick prefix check
    prefix = base.split("_")[0]
    if prefix not in period_map:
        return _fail("Unknown or invalid period code")

    # 2. quick raw-part count check (fast fail)
    raw_parts = base.split("_")[1:]
    expected_n = period_map[prefix]["n_date_segments"]
    if len(raw_parts) < expected_n:
        return _fail(f"{prefix} expects {expected_n} segment(s), got {len(raw_parts)}")

    # 3. find matched_code via regex fullmatch
    matched_code = None
    match_obj = None
    for code in codes_sorted:
        info2 = period_map[code]
        m = info2["regex"].fullmatch(base)
        if m:
            matched_code = code
            match_obj = m
            break

    if not matched_code:
        return _fail("Invalid format for this period code")

    # 4. ensure matched_code equals prefix
    if matched_code != prefix:
        return _fail(f"Filename prefix {prefix} does not match matched period code {matched_code}")

    # 5. prepare info, parts, segments
    info = period_map[matched_code]
    gd = match_obj.groupdict()

    parts = info.get("file_format_parts", info["file_format"].split("_")[1:])
    parts = parts[: info["n_date_segments"]]

    segments = []
    for i, token in enumerate(parts):
        gname = f"seg{i}"
        if gname not in gd:
            return _fail(f"{matched_code} regex did not produce expected group '{gname}'")
        segments.append(gd[gname])

    # defensive: ensure segment count matches expectation
    if len(segments) != info["n_date_segments"]:
        return _fail(f"{matched_code} expects {info['n_date_segments']} segment(s), got {len(segments)}")

    # 6. per-segment length validation (validate each segment against its token)
    for idx, token in enumerate(parts):
        seg_val = segments[idx]
        if token not in TOKEN_LENGTHS:
            return _fail(f"Unknown token '{token}' in file_format for {matched_code}")
        expected = TOKEN_LENGTHS[token]
        if isinstance(expected, tuple):
            # If you have DOY-style mixed-length tokens, handle them explicitly elsewhere.
            return _fail(f"Unexpected mixed-length token '{token}' in file_format for {matched_code}")
        else:
            if len(seg_val) != expected:
                return _fail(f"{matched_code} expects segment '{token}' length {expected}, got {len(seg_val)}")

    # 7. numeric check for all segments
    for seg_val in segments:
        if not seg_val.isdigit():
            return _fail(f"{matched_code} segments must be numeric")

    # success: return normalized pieces for semantic handling
    return {
        "ok": True,
        "matched_code": matched_code,
        "info": info,
        "parts": parts,
        "segments": segments,
        "match_obj": match_obj,
    }

def extract_period_code(filenames):
    """
    Purpose:
        Extracts the period code, full period token, date segments, year(s), and
        optional climatology range from one or more filenames assuming the period
        token precedes the first hyphen.

    Input Parameters:
        filenames (str, Path, or list): Single filename/path or list/tuple of filenames to parse.

    Returns:
        dict or list of dict: Single dictionary with keys 'code', 'full_period', 'segments',
            'years', and 'climatology_range' for a single input, or a list of dicts for a list input.

    Examples:
        # Extract period metadata from a monthly STATS filename
        info = extract_period_code("M_202405-NWA-OCCCI-CHL-STATS.nc")
    """
    
    # --- 1. Handle Lists Elegantly ---
    # If they pass a list of files, return a list of dictionaries using list comprehension!
    if isinstance(filenames, (list, tuple)):
        return [extract_period_code(fn) for fn in filenames]

    # --- 2. Single Filename Logic ---
    name = Path(filenames).name
    base = name.split("-", 1)[0]
    
    # Template for a failed/empty extraction
    empty_result = {
        "code": None, 
        "full_period": None, 
        "segments": None, 
        "years": None, 
        "climatology_range": None  # 🎯 Ensure this is present
    }

    for code, info in get_period_info().items():
        pattern = info["regex"]
        m = pattern.match(base)
        
        if m:
            segs = [m.group(g) for g in m.groupdict()]
            parts = info["file_format_parts"]
            years = []
            
            # --- Extract Years ---
            for part, seg in zip(parts, segs):
                if part == "YYYY":
                    years.append(int(seg))
                elif part.startswith("YYYY"):  # YYYYMM, YYYYWW, YYYYMMDD
                    years.append(int(seg[:4]))

            # --- Extract climatology range if applicable ---
            clim_range = None
            if info.get("is_climatology") and len(years) >= 2:
                clim_range = (years[0], years[-1])

            # --- 3. Return the fully populated dictionary ---
            return {
                "code": code,
                "full_period": base,
                "segments": segs,
                "years": years,
                "climatology_range": clim_range,
            }
    
    # If no regex match is found
    return empty_result

def get_period_dates(files,format="%Y%m%d",placeholder="NA", diagnostics=False):
    """
    Purpose:
        Extracts the period encoded in one or more filenames (e.g., 'M_202204',
        'DD3_20220401_20220403', 'W_202401') and computes the inclusive
        `(start_date, end_date)` strings using calendar and ISO-week logic.

    Input Parameters:
        files (str or list of str): Single filename/path or list of filenames containing period tokens.
        format (str, optional): Date format string. Default is '%Y%m%d'.
        placeholder (str, optional): Fallback value returned in `(placeholder, placeholder)`
            when parsing fails. Default is 'NA'.
        diagnostics (bool, optional): If True, also returns a list of parsing error messages. Default is False.

    Returns:
        tuple or list of tuple: `(start_str, end_str)` for a single string input, or a list
            of `(start_str, end_str)` tuples for a list input. When `diagnostics=True`,
            returns `(results, errors)`.

    Examples:
        # Extract start and end dates for a monthly file
        start_str, end_str = get_period_dates("M_202204-NWA-OCCCI-CHL-STATS.nc")
    """
    
    # Helper function: map token -> segment value (1-based occurrence)
    def seg_value_for(token, occurrence=1):
        count = 0
        for idx, t in enumerate(parts):
            if t == token:
                count += 1
                if count == occurrence:
                    return segments[idx]
        raise ValueError(f"Token {token} occurrence {occurrence} not found in parts")

    # Helper function: parse YYYYMMDD -> date
    def parse_yyyymmdd(s):
        try:
            y = int(s[0:4]); m = int(s[4:6]); d = int(s[6:8])
            return date(y, m, d)
        except Exception:
            raise ValueError("Invalid YYYYMMDD")

    # Helper function: parse YYYYMM -> (start_date, end_date)
    def parse_yyyymm(s):
        try:
            y = int(s[0:4]); m = int(s[4:6])
            start = date(y, m, 1)
            # compute last day of month
            if m == 12:
                end = date(y, 12, 31)
            else:
                end = date(y, m+1, 1) - timedelta(days=1)
            return start, end
        except Exception:
            raise ValueError("Invalid YYYYMM")

    # helper function (convenience): get token index list for a token
    def token_indices(token):
        return [i for i, t in enumerate(parts) if t == token]
 
    # 1. Cache token and period metadata and precompile regexes
    TOKEN_LENGTHS = get_token_lengths()   # once at module import
    period_map = get_period_info()

    original_input = files
    if isinstance(files, str):
        files = [files]

    results = []
    errors = []
    placeholder = placeholder if 'placeholder' in globals() else "NA"

    # 2. Process each file
    for fname in files:
        
        # Helper functgion: fail() bound to this fname so diagnostics record the correct file
        def fail(msg):
            results.append((placeholder, placeholder))
            if diagnostics:
                errors.append((fname, msg))
            return True
        
        base = Path(fname).stem
        perinfo = extract_period_code(base)
        percode, fullperiod, segments = perinfo['code'], perinfo['full_period'], perinfo['segments']
        if not percode:
            if diagnostics:
                errors.append(f"Invalid period token in '{fname}'")
            results.append((placeholder, placeholder))
            continue

        # 3. Check that the the input period is valid
        res = check_period(fullperiod, diagnostics=diagnostics, placeholder=placeholder)
        if not res.get("ok"):
            if diagnostics:
                errors.append((fname, res.get("error", "Invalid format")))
            results.append((placeholder, placeholder))
            continue

        # 4. Unpack normalized pieces for semantic handling
        matched_code = res["matched_code"]
        parts = res["parts"]
        segments = res["segments"]

        # 5. Period specific handlers
        # DAILY single date: D
        if matched_code == "D":
            try:
                s = seg_value_for("YYYYMMDD", 1)
            except ValueError:
                if fail("D file_format missing YYYYMMDD token"):
                    continue
            try:
                dt = parse_yyyymmdd(s)
            except ValueError:
                if fail("Invalid date in D"):
                    continue
            results.append((dt.strftime("%Y%m%d"), dt.strftime("%Y%m%d")))
            continue

        # DAILY range: DD
        if matched_code == "DD":
            try:
                s = seg_value_for("YYYYMMDD", 1)
                e = seg_value_for("YYYYMMDD", 2)
            except ValueError:
                if fail("DD file_format missing YYYYMMDD tokens"):
                    continue
            try:
                ds = parse_yyyymmdd(s)
                de = parse_yyyymmdd(e)
            except ValueError:
                if fail("Invalid date in DD"):
                    continue
            if ds > de:
                if fail("DD start must be <= end"):
                    continue
            results.append((ds.strftime("%Y%m%d"), de.strftime("%Y%m%d")))
            continue

        # Climatological day-of-year: DOY (DOY_DDD_YYYY_YYYY)
        if matched_code == "DOY":
            try:
                doy_str = None
                if token_indices("DDD"):
                    doy_str = seg_value_for("DDD", 1)
                elif token_indices("DOY"):
                    doy_str = seg_value_for("DOY", 1)
                else:
                    raise ValueError
            except ValueError:
                if fail("DOY file_format does not contain DDD/DOY token"):
                    continue
            try:
                sy_str = seg_value_for("YYYY", 1)
                ey_str = seg_value_for("YYYY", 2)
            except ValueError:
                if fail("DOY file_format missing start/end year tokens"):
                    continue
            if not (doy_str.isdigit() and sy_str.isdigit() and ey_str.isdigit()):
                if fail("DOY segments must be numeric"):
                    continue
            doy_i = int(doy_str); sy = int(sy_str); ey = int(ey_str)
            if doy_i < 1 or doy_i > 366:
                if fail("Invalid day of year"):
                    continue
            if sy > ey:
                if fail("DOY start year must be <= end year"):
                    continue
            try:
                start_date = date(sy, 1, 1) + timedelta(days=doy_i - 1)
                end_date = date(ey, 12, 31)
            except Exception:
                if fail("Invalid DOY date conversion"):
                    continue
            results.append((start_date.strftime("%Y%m%d"), end_date.strftime("%Y%m%d")))
            continue

        # Climatological DOYs combined: DOYS (DOYS_YYYY_YYYY)
        if matched_code == "DOYS":
            try:
                sy_str = seg_value_for("YYYY", 1)
                ey_str = seg_value_for("YYYY", 2)
            except ValueError:
                if fail("Invalid DOYS format"):
                    continue
            if not (sy_str.isdigit() and ey_str.isdigit()):
                if fail("DOYS segments must be numeric"):
                    continue
            sy = int(sy_str); ey = int(ey_str)
            if sy > ey:
                if fail("DOYS start year must be <= end year"):
                    continue
            results.append((date(sy,1,1).strftime("%Y%m%d"), date(ey,12,31).strftime("%Y%m%d")))
            continue

        # Daily running windows: D3, DD3, D8, DD8
        if matched_code in ("D3", "DD3","D7","DD7", "D8", "DD8"):
            expected_span = int(matched_code[-1])  # Dynamically grabs 3, 7, or 8
            try:
                s = seg_value_for("YYYYMMDD", 1)
                e = seg_value_for("YYYYMMDD", 2)
            except ValueError:
                if fail(f"{matched_code} file_format missing YYYYMMDD tokens"):
                    continue
            try:
                ds = parse_yyyymmdd(s)
                de = parse_yyyymmdd(e)
            except ValueError:
                if fail(f"Invalid date in {matched_code}"):
                    continue
            if ds > de:
                if fail(f"{matched_code} start must be <= end"):
                    continue
            # Enforce fixed-span only for D3 and D8 
            if matched_code in ("D3","D7", "D8"):
                span_days = (de - ds).days + 1
                if span_days != expected_span:
                    if fail(f"{matched_code} must span exactly {expected_span} days"):
                        continue
            results.append((ds.strftime("%Y%m%d"), de.strftime("%Y%m%d")))
            continue

        # Weekly (individual): W (YYYYWW)
        if matched_code == "W":
            token = segments[0]
            try:
                w_year = int(token[:4])
                w_week = int(token[4:])
            except Exception:
                if fail("W file_format missing or malformed YYYYWW token"):
                    continue

            # basic ISO week range check
            if w_week < 1 or w_week > 53:
                if fail("Invalid ISO week"):
                    continue

            # convert ISO week to start (Monday) and end (Sunday)
            try:
                start_date = date.fromisocalendar(w_year, w_week, 1)
                end_date = date.fromisocalendar(w_year, w_week, 7)
            except ValueError:
                if fail("Invalid ISO week for the specified year"):
                    continue

            results.append((start_date.strftime("%Y%m%d"), end_date.strftime("%Y%m%d")))
            continue

        # Weekly range: WW (YYYYWW_YYYYWW)
        if matched_code == "WW":
            try:
                s = seg_value_for("YYYYWW", 1)
                e = seg_value_for("YYYYWW", 2)
            except ValueError:
                if fail("WW file_format missing YYYYWW tokens"):
                    continue
            try:
                sy = int(s[:4]); sw = int(s[4:])
                ey = int(e[:4]); ew = int(e[4:])
            except Exception:
                if fail("WW segments must be numeric YYYYWW"):
                    continue
            # validate weeks
            if sw < 1 or sw > 53 or ew < 1 or ew > 53:
                if fail("Invalid ISO week in WW"):
                    continue
            # compute start = Monday of start YYYYWW, end = Sunday of end YYYYWW
            try:
                start_date = date.fromisocalendar(sy, sw, 1)
                end_date = date.fromisocalendar(ey, ew, 7)
            except ValueError:
                if fail("Invalid ISO week for the specified year in WW"):
                    continue
            if start_date > end_date:
                if fail("WW start must be <= end"):
                    continue
            results.append((start_date.strftime("%Y%m%d"), end_date.strftime("%Y%m%d")))
            continue

        # Climatological WEEK (ISO week): WEEK_WW_YYYY_YYYY 
        if matched_code == "WEEK":
            try:
                w_week = int(segments[0])
                sy = int(segments[1])
                ey = int(segments[2])
            except Exception:
                if fail("WEEK file_format missing or malformed WW/ YYYY tokens"):
                    continue

            # Basic checks
            if w_week < 1 or w_week > 53:
                if fail("Invalid ISO week"):
                    continue
            if sy > ey:
                if fail("WEEK start year must be <= end year"):
                    continue

            # Compute start (Monday of week in start year) and end (Sunday of week in end year)
            try:
                start_date = date.fromisocalendar(sy, w_week, 1)
                end_date = date.fromisocalendar(ey, w_week, 7)
            except ValueError:
                if fail("Invalid ISO week for the specified year"):
                    continue

            results.append((start_date.strftime("%Y%m%d"), end_date.strftime("%Y%m%d")))
            continue

        # WEEKS (climatological weeks combined) - two YYYY tokens
        if matched_code == "WEEKS":
            try:
                sy = int(seg_value_for("YYYY", 1))
                ey = int(seg_value_for("YYYY", 2))
            except ValueError:
                if fail("Invalid format for this period code"):
                    continue
            if sy > ey:
                if fail("WEEKS start year must be <= end year"):
                    continue
            results.append((date(sy,1,1).strftime("%Y%m%d"), date(ey,12,31).strftime("%Y%m%d")))
            continue

        # Monthly (individual): M (M_YYYYMM)
        if matched_code == "M":
            try:
                m_str = seg_value_for("YYYYMM", 1)
            except ValueError:
                if fail("M file_format missing YYYYMM token"):
                    continue
            try:
                s, e = parse_yyyymm(m_str)
            except ValueError:
                if fail("Invalid month in M"):
                    continue
            results.append((s.strftime("%Y%m%d"), e.strftime("%Y%m%d")))
            continue

        # Monthly range: MM (MM_YYYYMM_YYYYMM)
        if matched_code == "MM":
            try:
                s = seg_value_for("YYYYMM", 1)
                e = seg_value_for("YYYYMM", 2)
            except ValueError:
                if fail("MM file_format missing YYYYMM tokens"):
                    continue
            try:
                ds, _ = parse_yyyymm(s)
                _, de = parse_yyyymm(e)
            except ValueError:
                if fail("Invalid month in MM"):
                    continue
            if ds > de:
                if fail("MM end must be >= start"):
                    continue
            results.append((ds.strftime("%Y%m%d"), de.strftime("%Y%m%d")))
            continue
        
        # Climatological month: MONTH (MONTH_MM_YYYY_YYYY)
        if matched_code == "MONTH":
            try:
                mm = seg_value_for("MM", 1)
                sy = int(seg_value_for("YYYY", 1))
                ey = int(seg_value_for("YYYY", 2))
            except ValueError:
                if fail("MONTH file_format missing expected tokens"):
                    continue
            if not mm.isdigit():
                if fail("MONTH segments must be numeric"):
                    continue
            m_i = int(mm)
            if m_i < 1 or m_i > 12:
                if fail("Invalid month in MONTH"):
                    continue
            if sy > ey:
                if fail("MONTH start year must be <= end year"):
                    continue
            # start = first day of month in start year; end = last day of month in end year
            try:
                start_date = date(sy, m_i, 1)
                if m_i == 12:
                    end_date = date(ey, 12, 31)
                else:
                    end_date = date(ey, m_i+1, 1) - timedelta(days=1)
            except Exception:
                if fail("Invalid MONTH date conversion"):
                    continue
            results.append((start_date.strftime("%Y%m%d"), end_date.strftime("%Y%m%d")))
            continue

        # MONTHS (climatological months combined): MONTHS(MONTHS_YYYY_YYYY)
        if matched_code == "MONTHS":
            try:
                sy = int(seg_value_for("YYYY", 1))
                ey = int(seg_value_for("YYYY", 2))
            except ValueError:
                if fail("Invalid format for this period code"):
                    continue
            if sy > ey:
                if fail("MONTHS start year must be <= end year"):
                    continue
            results.append((date(sy,1,1).strftime("%Y%m%d"), date(ey,12,31).strftime("%Y%m%d")))
            continue

        # Monthly running windows: M3 (exact 3-month span), MM3 (any span, only start <= end enforced)
        if matched_code in ("M3", "MM3"):
            expected_months = 3

            # parse start and end months (segments are validated numeric strings)
            s = segments[0]
            e = segments[1]
            try:
                ds, _ = parse_yyyymm(s)
                _, de = parse_yyyymm(e)
            except ValueError:
                if fail(f"Invalid month in {matched_code}"):
                    continue

            if ds > de:
                if fail(f"{matched_code} start must be <= end"):
                    continue

            # compute end_date as last day of end month
            if de.month == 12:
                end_date = date(de.year, 12, 31)
            else:
                end_date = date(de.year, de.month + 1, 1) - timedelta(days=1)

            if matched_code == "M3":
                # enforce exact 3-month span
                months_span = (de.year - ds.year) * 12 + (de.month - ds.month) + 1
                if months_span != expected_months:
                    if fail("M3 must span exactly 3 months"):
                        continue

            # MM3 accepts any span (only start <= end enforced)
            results.append((ds.strftime("%Y%m%d"), end_date.strftime("%Y%m%d")))
            continue

        # Seasons (single year): JFM/AMJ/JAS/OND/SEA (SEA_YYYY))
        if matched_code in ("JFM","AMJ","JAS","OND","SEA"):
            try:
                sy = int(seg_value_for("YYYY", 1))
            except ValueError:
                if fail(f"{matched_code} Invalid format for this period code"):
                    continue
            # Map season to month ranges
            season_map = {
                "JFM": (1,3),
                "AMJ": (4,6),
                "JAS": (7,9),
                "OND": (10,12),
                "SEA": (1,12),  # SEA for all 4 seasons within a single file
            }
            if matched_code not in season_map:
                if fail(f"Unknown seasonal code: {matched_code}"):
                    continue
            mstart, mend = season_map[matched_code]
            try:
                start_date = date(sy, mstart, 1)
                if mend == 12:
                    end_date = date(sy, 12, 31)
                else:
                    end_date = date(sy, mend+1, 1) - timedelta(days=1)
            except Exception:
                if fail(f"Invalid date for {matched_code}"):
                    continue
            results.append((start_date.strftime("%Y%m%d"), end_date.strftime("%Y%m%d")))
            continue

        # Seasonal climatologies: SJFM, SAMJ, SJAS, SOND, SEASON (SEASON_YYYY_YYYY)
        if matched_code in ("SJFM","SAMJ","SJAS","SOND","SEASON"):
            try:
                sy = int(seg_value_for("YYYY", 1))
                ey = int(seg_value_for("YYYY", 2))
            except ValueError:
                if fail(f"{matched_code} Invalid format for this period code"):
                    continue
            if sy > ey:
                if fail(f"{matched_code} start year must be <= end year"):
                    continue
            # map to start of sy season to end of ey season (use same season_map)
            season_map = {
                "SJFM": (1,3),
                "SAMJ": (4,6),
                "SJAS": (7,9),
                "SOND": (10,12),
                "SEASON": (1,12),
            }
            mstart, mend = season_map[matched_code]
            try:
                start_date = date(sy, mstart, 1)
                if mend == 12:
                    end_date = date(ey, 12, 31)
                else:
                    end_date = date(ey, mend+1, 1) - timedelta(days=1)
            except Exception:
                if fail(f"Invalid date for {matched_code}"):
                    continue
            results.append((start_date.strftime("%Y%m%d"), end_date.strftime("%Y%m%d")))
            continue

        # Annual (single year): A (A_YYYY)
        if matched_code == "A":
            try:
                sy = int(seg_value_for("YYYY", 1))
            except ValueError:
                if fail("A Invalid format for this period code"):
                    continue
            results.append((date(sy,1,1).strftime("%Y%m%d"), date(sy,12,31).strftime("%Y%m%d")))
            continue
        
        # Annual range: AS (AS_YYYY_YYYY)
        if matched_code == "AA":
            try:
                sy = int(seg_value_for("YYYY", 1))
                ey = int(seg_value_for("YYYY", 2))
            except ValueError:
                if fail("AA Invalid format for this period code"):
                    continue
            if sy > ey:
                if fail("AA start year must be <= end year"):
                    continue
            results.append((date(sy,1,1).strftime("%Y%m%d"), date(ey,12,31).strftime("%Y%m%d")))
            continue

        # Annual climatology: (ANNUAL_YYYY_YYYY)
        if matched_code == "ANNUAL":
            try:
                sy = int(seg_value_for("YYYY", 1))
                ey = int(seg_value_for("YYYY", 2))
            except ValueError:
                if fail("ANNUAL Invalid format for this period code"):
                    continue
            if sy > ey:
                if fail("ANNUAL start year must be <= end year"):
                    continue
            results.append((date(sy,1,1).strftime("%Y%m%d"), date(ey,12,31).strftime("%Y%m%d")))
            continue

        # Yearly (single): Y (Y_YYYY) - note Y inputs are daily files
        if matched_code == "Y":
            try:
                sy = int(seg_value_for("YYYY", 1))
            except ValueError:
                if fail("Y Invalid format for this period code"):
                    continue
            results.append((date(sy,1,1).strftime("%Y%m%d"), date(sy,12,31).strftime("%Y%m%d")))
            continue

        # Yearly range: Y (Y_YYYY_YYYY)
        if matched_code == "YY":
            try:
                sy = int(seg_value_for("YYYY", 1))
                ey = int(seg_value_for("YYYY", 2))
            except ValueError:
                if fail("YY Invalid format for this period code"):
                    continue
            if sy > ey:
                if fail("YY start year must be <= end year"):
                    continue
            results.append((date(sy,1,1).strftime("%Y%m%d"), date(ey,12,31).strftime("%Y%m%d")))
            continue

        # Yearly climatology: YEAR (YEAR_YYYY_YYYY)
        if matched_code == "YEAR":
            try:
                sy = int(seg_value_for("YYYY", 1))
                ey = int(seg_value_for("YYYY", 2))
            except ValueError:
                if fail("YEAR Invalid format for this period code"):
                    continue
            if sy > ey:
                if fail("YEAR start year must be <= end year"):
                    continue
            results.append((date(sy,1,1).strftime("%Y%m%d"), date(ey,12,31).strftime("%Y%m%d")))
            continue

        # If we reach here, matched_code not handled explicitly
        if fail("Unknown or unhandled period code"):
            continue

    # --- Final return normalization ---
    if isinstance(original_input, str):
        # Single token → return a 2‑tuple
        if diagnostics:
            return results[0], errors
        return results[0]

    # Otherwise: list input → return list of tuples
    return (results, errors) if diagnostics else results

def get_clim_period(period_code):
    """
    Purpose:
        Returns the corresponding climatology baseline period code (e.g., 'M' -> 'MONTH',
        'W' -> 'WEEK', 'D7' -> 'DOY') for a given statistical period code.

    Input Parameters:
        period_code (str): Statistical period code (e.g., 'D', 'D7', 'W', 'M', 'A').

    Returns:
        str or None: Matching climatology period code from `period_info()`, or None if none is mapped.
    """
    try:
        info = get_period_info(period_code)
        return info.get("climatology_period_code")
    except KeyError:
        raise ValueError(f"Period code '{period_code}' not recognized in period_info mapping.")

def date_to_daily_period(date_str):
    """
    Purpose:
        Converts a 'YYYYMMDD' string or `date`/`datetime` object into a canonical
        daily period token (`D_YYYYMMDD`).

    Input Parameters:
        date_str (str, datetime.date, or datetime.datetime): Date to convert.

    Returns:
        str: Daily period token formatted as `'D_YYYYMMDD'`.
    """
    if isinstance(date_str, (datetime, date)):
        date_str = date_str.strftime("%Y%m%d")

    if not re.match(r"^\d{8}$", date_str):
        raise ValueError(f"Invalid date string for daily period: {date_str}")

    return f"D_{date_str}"

def generate_periods(period_code, start_dt, end_dt, climatology_range=None,range_by_year=True):
    """
    Purpose:
        Generates all formatted output period tokens (e.g., 'M_202401', 'W_202401',
        'D7_20240101_20240107', 'MONTH_01_1997_2020') for a given period code and
        inclusive date range.

    Input Parameters:
        period_code (str): Target period code (e.g., 'D', 'D3', 'D7', 'D8', 'W', 'M',
            'M3', 'JFM', 'SEA', 'A', 'Y', 'DOY', 'WEEK', 'MONTH', 'ANNUAL', or range codes).
        start_dt (str or datetime): Inclusive start date ('YYYYMMDD' or datetime).
        end_dt (str or datetime): Inclusive end date ('YYYYMMDD' or datetime).
        climatology_range (tuple of int, optional): `(start_year, end_year)` baseline
            used for climatology period codes. Default is None.
        range_by_year (bool, optional): If True, splits range-type periods (DD, DD3, DD7,
            DD8, WW, MM, MM3) into one token per calendar year. Default is True.

    Returns:
        list of str: Formatted period tokens matching `period_info()[period_code]['file_format']`.

    Examples:
        # Generate all monthly period tokens for 2024
        tokens = generate_periods("M", "20240101", "20241231")
    """

    def split_range_by_year(start_dt, end_dt):
        """
        Split a continuous date range into one (start, end) pair per calendar year.

        This helper is used by range-type period codes (DD, DD3, DD7, DD8, WW, MM, MM3)
        when range_by_year=True. It preserves the original start and end dates
        within each year boundary.

        Example:
        split_range_by_year("19980101", "20011231") returns:
            [
                ("19980101", "19981231"),
                ("19990101", "19991231"),
                ("20000101", "20001231"),
                ("20010101", "20011231"),
            ]

        Notes:
        • The first segment begins at start_dt, not January 1.
        • The last segment ends at end_dt, not December 31.
        • Intermediate years span full calendar years.
        • Returned values are always YYYYMMDD strings.
            start = datetime.strptime(start_dt, "%Y%m%d")
            end   = datetime.strptime(end_dt, "%Y%m%d")
        """
        out = []
        # Ensure datetime
        if isinstance(start_dt, str):
            start_dt = datetime.strptime(start_dt, "%Y%m%d")
        if isinstance(end_dt, str):
            end_dt = datetime.strptime(end_dt, "%Y%m%d")
        
        y = start_dt.year
        while y <= end_dt.year:
            year_start = datetime(y, 1, 1)
            year_end   = datetime(y, 12, 31)
            s = max(start_dt, year_start)
            e = min(end_dt, year_end)
            out.append((s, e)) #out.append((s.strftime("%Y%m%d"), e.strftime("%Y%m%d")))
            y += 1
        return out
    
    
    """ Main function """
    info = get_period_info(period_code)
    template = info['file_format']

    # Normalize start_dt and end_dt to datetime
    if isinstance(start_dt, str):
        start_dt = datetime.strptime(start_dt, "%Y%m%d")
    if isinstance(end_dt, str):
        end_dt = datetime.strptime(end_dt, "%Y%m%d")

    if period_code == "D":
        dates = get_dates([start_dt, end_dt],output="days",day_format="tuple")
        out = []
        for (year, month, day) in dates:
            token = (template
                        .replace("YYYY", f"{year:04d}")
                        .replace("MM", f"{month:02d}")
                        .replace("DD", f"{day:02d}"))
            out.append(token)
        return out
    
    if period_code == "W":
        dates = get_dates([start_dt, end_dt],output="weeks")
        out = []
        for (year, week) in dates:
            token = (template
                        .replace("YYYY", f"{year:04d}")
                        .replace("WW", f"{week:02d}"))
            out.append(token)
        return out
    
    if period_code == "M":
        dates = get_dates([start_dt, end_dt], output="months", period_format="tuple")
        out = []
        for (year, month) in dates:
            token = (template
                    .replace("YYYY", f"{year:04d}")
                    .replace("MM", f"{month:02d}"))
            out.append(token)
        return out

    if period_code in {"JFM","AMJ","JAS","OND"}:
        dates = get_dates([start_dt, end_dt], output="seasons", period_format="tuple")
        out = []
        for (year, season_code) in dates:
            if season_code != period_code:
                continue  # skip other seasons
            token = (template
                    .replace("YYYY", f"{year:04d}")
                    .replace("SEA", season_code)
                    .replace("SEASON", season_code))
            out.append(token)
        return out

    if period_code in {"A","Y"}:
        dates = get_dates([start_dt, end_dt], output="years", period_format="tuple")
        out = []
        for (year,) in dates:
            token = template.replace("YYYY", f"{year:04d}")
            out.append(token)
        return out

    # --- Running periods (D3, D8, M3) ---
    if period_code in {"D3","D7","D8"}:
        window = int(period_code[-1])  # Dynamically grabs 3, 7, or 8
        days = get_dates([start_dt, end_dt], output="days", day_format="datetime")
        out = []
        for s in days:
            e = s + relativedelta(days=+window-1)
            token = (template
                    .replace("YYYYMMDD", "{START}", 1)
                    .replace("YYYYMMDD", "{END}", 1)
                    .replace("{START}", s.strftime("%Y%m%d"))
                    .replace("{END}", e.strftime("%Y%m%d")))
            out.append(token)
        return out
    
    if period_code == "M3":
        months = get_dates([start_dt, end_dt],output="months",period_format="datetime")
        out = []
        for s in months:
            # Compute the end month using relativedelta
            e = s + relativedelta(months=+2)

            token = (template
                    .replace("YYYYMM", "{START}", 1)
                    .replace("YYYYMM", "{END}", 1)
                    .replace("{START}", f"{s.year:04d}{s.month:02d}")
                    .replace("{END}", f"{e.year:04d}{e.month:02d}"))
            out.append(token)
        return out

    # --- Range periods (DD, DD3, DD8, WW, MM, MM3) ---
    if period_code in {"DD", "DD3", "DD7", "DD8", "WW", "MM", "MM3"}:
        
        # Determine ranges (full or split by year)
        if range_by_year:
            ranges = split_range_by_year(start_dt, end_dt)
        else:
            ranges = [(start_dt, end_dt)]

        out = []
        for (s_dt, e_dt) in ranges:

            # --- Extend end date for DD3/DD7/DD8 ---
            if period_code == "DD3":
                e_dt = e_dt + relativedelta(days=+2)
            elif period_code == "DD7":
                e_dt = e_dt + relativedelta(days=+6)
            elif period_code == "DD8":
                e_dt = e_dt + relativedelta(days=+7)

            # --- Convert to YYYYMMDD strings ---
            s_str = s_dt.strftime("%Y%m%d")
            e_str = e_dt.strftime("%Y%m%d")

            # --- Weekly range (WW) ---
            if period_code == "WW":
                # Determine ISO start and end week
                s_iso_year, s_iso_week, _ = s_dt.isocalendar()
                e_iso_year, e_iso_week, _ = e_dt.isocalendar()

                # range_by_year = False
                if not range_by_year:
                    token = f"WW_{s_iso_year:04d}{s_iso_week:02d}_{e_iso_year:04d}{e_iso_week:02d}"
                    out.append(token)
                    return out

                # range_by_year = True
                for year in range(s_iso_year, e_iso_year + 1):
                    first_week = 1 # First ISO week of this ISO year
                    last_week = date(year, 12, 28).isocalendar()[1] # Last ISO week of this ISO year
                    # Clip to actual range
                    if year == s_iso_year:
                        first_week = s_iso_week
                    if year == e_iso_year:
                        last_week = e_iso_week
                    token = f"WW_{year:04d}{first_week:02d}_{year:04d}{last_week:02d}"
                    out.append(token)
                return out

            # --- Monthly range (MM/MM3) ---
            if period_code in {"MM", "MM3"}:
                s_month = f"{s_dt.year:04d}{s_dt.month:02d}"
                if period_code == "MM3":
                    e_dt = e_dt + relativedelta(months=+2)

                e_month = f"{e_dt.year:04d}{e_dt.month:02d}"
                token = (template
                        .replace("YYYYMM", "{START}", 1)
                        .replace("YYYYMM", "{END}", 1)
                        .replace("{START}", s_month)
                        .replace("{END}", e_month))
                out.append(token)
                continue

            # --- Daily range (DD, DD3, DD8) ---
            token = (template
                    .replace("YYYYMMDD", "{START}", 1)
                    .replace("YYYYMMDD", "{END}", 1)
                    .replace("{START}", s_str)
                    .replace("{END}", e_str))
            out.append(token)
        return out
    
    # --- Full Season (SEA) ---
    if period_code == "SEA":
        start_year = start_dt.year
        end_year   = end_dt.year
        out = []
        for y in range(start_year, end_year + 1):
            out.append(f"SEA_{y:04d}")
        return out
    
    # --- Climatology ---
    y1, y2 = climatology_range
    y_clim_start, y_clim_end = climatology_range
    clim_template = (template.replace("YYYY_YYYY","YYYY_YYYY2"))        

    # Actual data years
    data_start_year = start_dt.year
    data_end_year   = end_dt.year

    # Clamp data_start_year to climatology range
    y1 = max(data_start_year, y_clim_start)
    y2 = min(data_end_year,y_clim_end)

    # --- Day of Year Climatology (DOY) ---
    if period_code == "DOY":
        out = []
        for doy in range(1, 366):   # always 365 days
            token = (clim_template
                    .replace("YYYY2", f"{y2:04d}")
                    .replace("YYYY",  f"{y1:04d}")
                    .replace("DDD",   f"{doy:03d}"))
            out.append(token)
        return out
    
    # --- Weekly Climatology (WEEK) ---
    if period_code == "WEEK":
        out = []
        for w in range(1, 53):   # ISO weeks 1–52 (53 optional)
            token = (clim_template
                    .replace("WW", f"{w:02d}")
                    .replace("YYYY2", f"{y2:04d}")
                    .replace("YYYY",  f"{y1:04d}"))
            out.append(token)
        return out
    
    # --- Monthly Climatology (MONTH) ---
    if period_code == "MONTH":
        out = []
        for m in range(1, 13):
            token = (clim_template
                    .replace("MM", f"{m:02d}")
                    .replace("YYYY2", f"{y2:04d}")
                    .replace("YYYY",  f"{y1:04d}"))
            out.append(token)
        return out
    
    # --- Full Climatologies - Individual climatologys (e.g. 365 DOY files) combined into a single group (e.g. DOYS with 365 days in the file) ---
    if period_code in {"DOYS","WEEKS","MONTHS","SJFM","SAMJ","SJAS","SOND","SEASON","ANNUAL","YEAR"}:
        out = (clim_template
                .replace("YYYY2", f"{y2:04d}")
                .replace("YYYY",  f"{y1:04d}"))
        return [out] 

    raise NotImplementedError(f"Unknown period code '{period_code}'.")

def map_inputs_to_period(period_code, output_period, spans, vspans, range_by_year):
    """
    Purpose:
        Determines which validated input period tokens contribute to a single
        canonical output period using vectorized NumPy masks.

    Input Parameters:
        period_code (str): Output period code being generated (e.g., 'M', 'M3', 'D', 'D7', 'W', 'A', 'MONTH').
        output_period (tuple, int, or date): Canonical representation of the target output period
            (e.g., `(year, month)`, `(year, week)`, `(start_dt, end_dt)`, or `(year, season_code)`).
        spans (list of dict): Validated input span dicts with keys 'code', 'start', 'end', 'token'.
        vspans (dict): Pre-vectorized NumPy arrays ('starts', 'ends', 'tokens', 'years',
            'months', 'iso_years', 'iso_weeks', 'doys') built from `spans`.
        range_by_year (bool): Whether year clamping is enforced on running range periods
            ('DD3', 'DD7', 'DD8', 'MM3').

    Returns:
        list of str: Input period tokens that fall within `output_period`.
    """        

    def season_bounds(year, season_code):
        """
        Return (start_date, end_date) for standard meteorological 3‑month seasons.
            JFM = Jan–Mar
            AMJ = Apr–Jun
            JAS = Jul–Sep
            OND = Oct–Dec
        """
        if season_code == "JFM":
            return date(year, 1, 1), date(year, 3, 31)

        if season_code == "AMJ":
            return date(year, 4, 1), date(year, 6, 30)

        if season_code == "JAS":
            return date(year, 7, 1), date(year, 9, 30)

        if season_code == "OND":
            return date(year, 10, 1), date(year, 12, 31)

        raise ValueError(f"Unknown season code: {season_code}")
    
     # Normalize output_period → date or (date,date)
    op = output_period
    if isinstance(op, tuple):
        out = []
        for x in op:
            if hasattr(x, "date"):
                out.append(x.date())
            elif isinstance(x, str) and len(x) == 8 and x.isdigit():
                out.append(date(int(x[:4]), int(x[4:6]), int(x[6:8])))
            else:
                out.append(x)
        output_period = tuple(out)
    else:
        if hasattr(op, "date"):
            output_period = op.date()
        elif isinstance(op, str) and len(op) == 8 and op.isdigit():
            output_period = date(int(op[:4]), int(op[4:6]), int(op[6:8]))
        output_period = op

    # Shorthand
    starts = vspans["starts"]
    ends   = vspans["ends"]
    tokens = vspans["tokens"]

    # ------------------------------------------------------------
    # 1. DAILY (D)
    # ------------------------------------------------------------
    if period_code == "D":
        day = output_period.toordinal()
        mask = (starts <= day) & (ends >= day)
        return tokens[mask].tolist()

    # ------------------------------------------------------------
    # 2. RUNNING WINDOW AND RANGE PERIODS (DD, D3, DD3, D8, DD8)
    # ------------------------------------------------------------
    if period_code in {"DD", "D3", "DD3","D7","DD7", "D8", "DD8"}:
        start_day, end_day = output_period
        s = start_day.toordinal()
        e = end_day.toordinal()

        mask = (vspans["starts"] <= e) & (vspans["ends"] >= s)

        # Year clamp applies ONLY to DD3 and DD8
        if period_code in {"DD3","DD7", "DD8"} and range_by_year:
            target_year = start_day.year
            mask &= (vspans["years"] == target_year)

        return vspans["tokens"][mask].tolist()

    # ------------------------------------------------------------
    # 3. WEEKLY (W)
    # ------------------------------------------------------------
    if period_code == "W":
        iso_year, iso_week = output_period
        mask = (vspans["iso_years"] == iso_year) & (vspans["iso_weeks"] == iso_week)
        return vspans["tokens"][mask].tolist()
    
    # ------------------------------------------------------------
    # 5. WEEK RANGE (WW)
    # ------------------------------------------------------------
    if period_code == "WW":
        (sy, sw), (ey, ew) = output_period
        span_keys = vspans["iso_years"] * 100 + vspans["iso_weeks"]         # Convert ISO year/week to a comparable integer key
        start_key = sy * 100 + sw
        end_key   = ey * 100 + ew
        mask = (span_keys >= start_key) & (span_keys <= end_key)
        return vspans["tokens"][mask].tolist()    
    
    # ------------------------------------------------------------
    # 6. MONTHLY (M)
    # ------------------------------------------------------------
    if period_code == "M":
        year, month = output_period
        mask = (vspans["years"] == year) & (vspans["months"] == month)
        return vspans["tokens"][mask].tolist()

    # ------------------------------------------------------------
    # 7. MONTH RANGE (MM, MM3)
    # ------------------------------------------------------------
    if period_code in {"MM", "MM3"}:
        (sy, sm), (ey, em) = output_period
        span_keys = vspans["years"] * 100 + vspans["months"]
        start_key = sy * 100 + sm
        end_key   = ey * 100 + em

        mask = (span_keys >= start_key) & (span_keys <= end_key)

        # Year clamp applies ONLY to MM3
        if period_code == "MM3" and range_by_year:
            mask &= (vspans["years"] == sy)

        return vspans["tokens"][mask].tolist()
    
    # ------------------------------------------------------------
    # 8. SEASONS (JFM, AMJ, JAS, OND)
    # ------------------------------------------------------------
    if period_code in {"JFM", "AMJ", "JAS", "OND"}:
        year, season_code = output_period
        start_dt, end_dt = season_bounds(year, season_code)
        s = start_dt.toordinal()
        e = end_dt.toordinal()
        mask = (vspans["starts"] <= e) & (vspans["ends"] >= s)
        return vspans["tokens"][mask].tolist()

    # ------------------------------------------------------------
    # 9. SEASON CONTAINER (SEA)
    # ------------------------------------------------------------
    if period_code == "SEA":
        year = output_period
        s = date(year, 1, 1).toordinal()
        e = date(year, 12, 31).toordinal()
        mask = (vspans["starts"] <= e) & (vspans["ends"] >= s)
        return vspans["tokens"][mask].tolist()

    # ------------------------------------------------------------
    # 10. ANNUAL (A, Y)
    # ------------------------------------------------------------
    if period_code in {"A", "Y"}:
        year = output_period
        s = date(year, 1, 1).toordinal()
        e = date(year, 12, 31).toordinal()
        mask = (vspans["starts"] <= e) & (vspans["ends"] >= s)

        # Extract the tokens for this year
        tokens_for_year = vspans["tokens"][mask]


        if period_code == "A":
            # Grab all unique months found within this year's mask
            unique_months = set(vspans["months"][mask])

            # Annual periods require exactly 12 monthly inputs
            if len(unique_months) != 12:
                return []
            return tokens_for_year.tolist()
        
        # If there are *zero* daily inputs for 'Y', exclude the year
        if len(tokens_for_year) == 0:
            return []

        # Otherwise include it (even if some days are missing)
        return tokens_for_year.tolist()

    # ------------------------------------------------------------
    # CLIMATOLOGY (DOY, DOYS, WEEK, WEEKS, MONTH, MONTHS, SEASON)
    # ------------------------------------------------------------
    if period_code == "DOY":
        doy, y1, y2 = output_period   # e.g., (365, 1997, 2020)
        mask = (
            (vspans["doys"] == doy) &
            (vspans["years"] >= y1) &
            (vspans["years"] <= y2)
        )
        return vspans["tokens"][mask].tolist()

    if period_code == "DOYS":
        y1, y2 = output_period 
        mask = [
            tok.startswith("DOY_") and
            y1 <= int(tok.split("_")[2]) <= y2
            for tok in vspans["tokens"]
        ]
        return vspans["tokens"][mask].tolist()

    if period_code == "WEEK":
        week, y1, y2 = output_period
        mask = (
            (vspans["iso_weeks"] == week) &
            (vspans["iso_years"] >= y1) &
            (vspans["iso_years"] <= y2)
        )
        return vspans["tokens"][mask].tolist()
    
    if period_code == "WEEKS":
        y1, y2 = output_period
        mask = (vspans["iso_years"] >= y1) & (vspans["iso_years"] <= y2)
        return vspans["tokens"][mask].tolist()

    if period_code == "MONTH":
        month, y1, y2 = output_period
        mask = (
            (vspans["months"] == month) &
            (vspans["years"] >= y1) &
            (vspans["years"] <= y2)
        )
        return vspans["tokens"][mask].tolist()
    
    if period_code == "MONTHS":
        y1, y2 = output_period
        mask = (vspans["years"] >= y1) & (vspans["years"] <= y2)
        return vspans["tokens"][mask].tolist()

    if period_code == "SEASON":
        season_code = output_period[0]
        # Climatology seasons ignore year → use dummy year
        start_dt, end_dt = season_bounds(2001, season_code)
        s = start_dt.toordinal()
        e = end_dt.toordinal()
        mask = (vspans["starts"] <= e) & (vspans["ends"] >= s)
        return vspans["tokens"][mask].tolist()
    
    if period_code == "ANNUAL":
        start_year, end_year = output_period  
        #Grab all input files whose years fall within the baseline
        mask = (vspans["years"] >= start_year) & (vspans["years"] <= end_year)
        
        return vspans["tokens"][mask].tolist()
    
    if period_code == "YEAR":
        start_year, end_year = output_period  
        mask = [
            tok.startswith("Y_") and start_year <= int(tok[2:6]) <= end_year
            for tok in vspans["tokens"]
        ]
        return vspans["tokens"][mask].tolist()

def get_period_sets(
        period_code, 
        files=None,
        start=None, 
        end=None, 
        dates=None, 
        date_format="%Y%m%d",
        range_by_year=False,
        climatology_range=None,
        dataset=None,
        daterange=None,
        diagnostics=False
):
    """
    Purpose:
        Generates output period tokens (e.g., 'M_YYYYMM', 'W_YYYYWW', 'MONTH_MM_YYYY_YYYY')
        and maps each output period to its contributing input period tokens and file paths.

    Input Parameters:
        period_code (str): Target output period code (e.g., 'W', 'M', 'A', 'MONTH').
        files (list of str, optional): Input file paths (source or period-coded). Default is None.
        start (str or datetime, optional): Start date in `date_format` or datetime. Default is None.
        end (str or datetime, optional): End date in `date_format` or datetime. Default is None.
        dates (list, optional): List of date strings or datetimes to infer the date span from. Default is None.
        date_format (str, optional): Format string for parsing input dates. Default is '%Y%m%d'.
        range_by_year (bool, optional): If True, chunks range periods (DD, DD3, DD7, DD8, WW, MM, MM3) by calendar year. Default is False.
        climatology_range (tuple of int, optional): Baseline `(start_year, end_year)` for climatology periods. Default is None.
        dataset (str, optional): Dataset name used for clamping climatology start years. Default is None.
        daterange (tuple or list of str, optional): Optional `(start, end)` bounds to clamp non-climatology output periods. Default is None.
        diagnostics (bool, optional): Reserved flag for diagnostic output. Default is False.

    Returns:
        dict: Dictionary containing 'target_code', 'expected_input_code', 'start_dt',
            'end_dt', 'period_map' (`{out_token: {'input_periods': [...], 'input_files': [...]}}`),
            and 'diagnostics'.

    Examples:
        # Map daily NetCDF files into monthly aggregation groups
        psets = get_period_sets("M", files=daily_files, dataset="OCCCI")
    """
    # 0. Helper functions 
    def to_dt(x):
        if isinstance(x, datetime):
            return x
        return datetime.strptime(x, date_format)
    
    def canonical_output_period(period_code, token):
        """
        Convert a formatted output token into the canonical structure needed
        by map_inputs_to_period(), using existing helpers only.
        """
        
        perinfo = extract_period_code(token)
        fullperiod = perinfo['full_period']
        if fullperiod is None:
            print("ERROR: canonical_output_period rejecting token:", repr(token))
            raise ValueError(f"Invalid period token: {token}")
        # 1. Get the canonical date range for ALL period codes
        sdt, edt = get_period_dates(fullperiod)

        if sdt == "NA" or edt == "NA":
            return ("NA", "NA")
        # Always convert to datetime objects
        start_dt = sdt if isinstance(sdt, datetime) else to_dt(sdt)
        end_dt   = edt if isinstance(edt, datetime) else to_dt(edt)

        # 2. Convert to the structure expected by mapping helpers
        if period_code == "D":
            return start_dt.date()
        
        if period_code in { "DD", "DD3", "DD7", "DD8", "D3", "D7","D8","M3"}:
            return (start_dt, end_dt)
        
        if period_code == "DOY":
            _, doy_str, y1_str, y2_str = token.split("_")
            return (int(doy_str), int(y1_str), int(y2_str))

        if period_code == "DOYS":
            _, y1_str, y2_str = token.split("_")
            return (int(y1_str), int(y2_str))

        if period_code == "W":
            y, w, _ = start_dt.isocalendar()
            return (y, w)

        if period_code == "WW":
            sy, sw, _ = start_dt.isocalendar()
            ey, ew, _ = end_dt.isocalendar()
            return ((sy, sw), (ey, ew))
        
        if period_code == "WEEK":
            _, week_str, y1_str, y2_str = token.split("_")
            return (int(week_str), int(y1_str), int(y2_str))
        
        if period_code == "M":
            return (start_dt.year, start_dt.month)

        if period_code in {"MM", "MM3"}:
            return ((start_dt.year, start_dt.month),
                    (end_dt.year, end_dt.month))
        
        if period_code == "MONTH":
            _, month_str, y1_str, y2_str = token.split("_")
            return (int(month_str), int(y1_str), int(y2_str))

        if period_code in {"JFM", "AMJ", "JAS", "OND"}:
            return (start_dt.year, period_code)
        
        if period_code in {"SEA", "A", "Y"}:
            return start_dt.year
        
        if period_code in {"WEEKS","MONTHS","SJFM","SAMJ","SJAS","SOND","SEASON"}:
            _, y1_str, y2_str = token.split("_")
            return (int(y1_str), int(y2_str))
        
        if period_code == "ANNUAL":
            _, y1_str, y2_str = token.split("_")
            return (int(y1_str), int(y2_str))

        if period_code == "YEAR":
            _, y1_str, y2_str = token.split("_")
            return (int(y1_str), int(y2_str))

        return token

    
    """
    STEP 1: Normalize inputs and validate the requested output period code.
    """
    # --- Establish climatology range  if the input is None ---
    if climatology_range is None:
        climatology_range = get_default_climatology_range()
    
    # --- Normalize period_code to a single code (not iterable) ---
    if isinstance(period_code, str):
        target_code = period_code
    else:
        raise ValueError("period_code must be a single string (e.g. 'M', 'W', 'A').")

    # --- Load period metadata ---
    period_map = get_period_info()

    if target_code not in period_map:
        raise ValueError(f"Unsupported target period code: '{target_code}'")

    target_info = period_map[target_code]
    expected_input_code = target_info["input_period_code"]

    # --- Prepare canonical input list ---
    input_items = []      # canonical list of tokens or filenames
    input_prefix = None   # the prefix of the input items (D, M, W, etc.)
    start_dt = None
    end_dt = None
    diagnostics_list = [] # collects warnings, non-fatal errors

    """ STEP 2: Determine input type and extract input date span."""
    # --- Initialize spans for Step 3 ---
    spans = []
    input_items = []

    # --- Case 1: Input file strings -------------------------------------
    if files:
        prefixes = set()

        for tok in files:
            file = tok # preserve original filename

            # Try to parse as a period-coded file
            perinfo = extract_period_code(Path(tok).name)
            percode, fullperiod = perinfo['code'], perinfo['full_period']
            if percode is None:
                # Not a period-coded file → treat as raw source file
                raw_date = get_source_file_dates([tok])[0]
                if raw_date is None:
                    raise ValueError(f"Cannot extract date from source file: {tok}")

                # Convert to daily period token
                tok = date_to_daily_period(raw_date)
                fullperiod = tok
            
            results, errors = get_period_dates(tok, diagnostics=True)
            if errors:
                raise ValueError(errors[0])
            #print(f"token={tok}, results={results}")
            sdt, edt = results
            spans.append((sdt, edt, tok, file))
            input_items.append(tok)
            prefixes.add(fullperiod.split("_", 1)[0])
            

        if len(prefixes) > 1:
            raise ValueError(f"Mixed input period prefixes not supported: {sorted(prefixes)}")

        input_prefix = next(iter(prefixes))
        if input_prefix != expected_input_code:
            raise ValueError(
                f"Cannot generate '{target_code}' from '{input_prefix}' inputs; "
                f"expected input period code is '{expected_input_code}'.")
        
        start_dt = min(s[0] for s in spans)
        end_dt   = max(s[1] for s in spans)
        
    # --- Case 2: Raw dates list ---------------------------------------------
    elif dates:
        # Parse all dates into datetime objects
        parsed = [d if isinstance(d, datetime) else to_dt(d) for d in dates]
        start_dt_dt = min(parsed)
        end_dt_dt   = max(parsed)

        # Convert to canonical strings for Step 3
        start_dt = start_dt_dt.strftime("%Y%m%d")
        end_dt   = end_dt_dt.strftime("%Y%m%d")

        # Build spans and input_items
        cur = start_dt_dt
        while cur <= end_dt_dt:
            sdt = cur.strftime("%Y%m%d")
            edt = sdt
            token = f"D_{sdt}"
            spans.append((sdt, edt, token,sdt))
            input_items.append(token)
            cur += timedelta(days=1)

        input_prefix = "D"

    # --- Case 3: Start/end date range ---------------------------------------
    elif start and end:
        start_dt_dt = start if isinstance(start, datetime) else to_dt(start)
        end_dt_dt   = end   if isinstance(end,   datetime) else to_dt(end)

        if start_dt_dt > end_dt_dt:
            raise ValueError("Start date must be before or equal to end date.")

        start_dt = start_dt_dt.strftime("%Y%m%d")
        end_dt   = end_dt_dt.strftime("%Y%m%d")

        # Build spans and input_items
        cur = start_dt_dt
        while cur <= end_dt_dt:
            sdt = cur.strftime("%Y%m%d")
            edt = sdt
            token = f"D_{sdt}"
            spans.append((sdt, edt, token, sdt))
            input_items.append(token)
            cur += timedelta(days=1)

        input_prefix = "D"

    else:
        raise ValueError("Provide either period_tokens, files, or start/end/dates.")

    # --- Enforce raw-date restriction ---------------------------------------
    if input_prefix == "D" and expected_input_code != "D":
        raise ValueError(
            f"Cannot generate '{target_code}' from raw dates; "
            f"its input_period_code is '{expected_input_code}' (only 'D' allowed)."
        )

    """Step 3: Generate output periods for the full date span """

    # Normalize spans into dicts
    normalized_spans = []
    for (sdt, edt, tok, _) in spans:
        normalized_spans.append({
            "code": input_prefix,
            "start": to_dt(sdt),
            "end":   to_dt(edt),
            "token": tok
        })

    # Vectorize spans
    span_starts = np.array([s["start"].toordinal() for s in normalized_spans])
    span_ends   = np.array([s["end"].toordinal()   for s in normalized_spans])
    span_tokens = np.array([s["token"]             for s in normalized_spans])

    # Extract start dates for categorical keys
    span_start_dates = np.array([s["start"] for s in normalized_spans])

    # ISO week keys
    span_iso_years  = np.array([d.isocalendar()[0] for d in span_start_dates])
    span_iso_weeks  = np.array([d.isocalendar()[1] for d in span_start_dates])

    # Month keys
    span_years  = np.array([d.year  for d in span_start_dates])
    span_months = np.array([d.month for d in span_start_dates])

    # DOY keys
    span_doys = np.array([d.timetuple().tm_yday for d in span_start_dates],dtype=int)

    # Package into vectorized spans
    vectorized_spans = {
        "starts": span_starts,
        "ends": span_ends,
        "tokens": span_tokens,
        "iso_years": span_iso_years,
        "iso_weeks": span_iso_weeks,
        "years": span_years,
        "months": span_months,
        "doys": span_doys,
    }
    
    # Clamp data_start_year to climatology range
    if target_info['is_climatology']: 
        
        # Try to infer dataset if not explicitly provided
        if not dataset and files:
            try:
                base_name = os.path.basename(files[0])
                parts = base_name.split('-')
                if len(parts) > 1:
                    dataset = parts[1].upper()
            except Exception:
                pass
                
        # Use the centralized generator to handle defaults and clamping
        if climatology_range is None:
            climatology_range = get_default_climatology_range(dataset=dataset)
    
        y_clim_start, y_clim_end = climatology_range
        perinfo = extract_period_code([tok for _,_,tok,_ in spans])
        yearslists = [info['years'] for info in perinfo]    
        all_years = vectorized_spans["years"]

        if len(all_years) > 0:
            data_start_year = int(np.min(all_years))
            data_end_year   = int(np.max(all_years))

            # --- Check if data is completely outside the climatology range ---
            if data_start_year > y_clim_end or data_end_year < y_clim_start:
                print(f"⚠️ WARNING: Input data years ({data_start_year}-{data_end_year}) are entirely outside the expected climatology range ({y_clim_start}-{y_clim_end}). Reverting to default fallback range.")
                start_dt = f"{y_clim_start:04d}0101"
                end_dt   = f"{y_clim_end:04d}1231"
            else:    
                # --- Clamp the years to the Climatology Range ---
                y1 = max([data_start_year, y_clim_start]) # The later of (Data Start vs Baseline Start)
                y2 = min([data_end_year, y_clim_end]) # The earlier of (Data End vs Baseline End)
                
                # Re-assign the start/end strings for the output period generation
                start_dt = f"{y1:04d}0101"
                end_dt   = f"{y2:04d}1231"
        else:
            # Fallback if no years were found
            start_dt = f"{y_clim_start:04d}0101"
            end_dt   = f"{y_clim_end:04d}1231"
    
    elif daterange is not None: # Subset input dates based on the daterange
        
        if not isinstance(daterange, (list, tuple)) or len(daterange) != 2:
            raise ValueError("daterange must be a 2-element list or tuple: (start, end)")
        
        date_start, date_end = daterange
        # Ensure canonical YYYYMMDD strings
        date_start = date_start.replace("-", "")
        date_end   = date_end.replace("-", "")
        # Clamp the natural input span to the daterange
        natural_start = min(s[0] for s in spans)
        natural_end   = max(s[1] for s in spans)

        start_dt = max(natural_start, date_start)
        end_dt   = min(natural_end, date_end)

    
     # Generate output periods
    periods = generate_periods(target_code,start_dt,end_dt,climatology_range=climatology_range,range_by_year=range_by_year)
    period_map_out = {}

    if target_code in {"SEA","SEASON"}:
        
        # Determine the year from the input tokens
        perinfo = extract_period_code([tok for _,_,tok,_ in spans])
        yearslists = [info['years'] for info in perinfo]
        all_years = [y for years in yearslists for y in years]

        start_year = min(all_years)
        end_year   = max(all_years)
        
        if target_code == "SEA":
            seasonal_codes = ["JFM", "AMJ", "JAS", "OND"]
        
            # Map each seasonal token to its monthly inputs
            for year in range(start_year, end_year + 1):
                seasonal_tokens = [f"{s}_{year:04d}" for s in seasonal_codes]

                # Map each seasonal block to its monthly inputs
                seasonal_map = {}
                for s_tok in seasonal_tokens:
                    perinfo = extract_period_code([tok for _,_,tok,_ in spans])
                    percode = [info['period_code'] for info in perinfo]
                    output_period = canonical_output_period(percode, s_tok)
                    inputs = map_inputs_to_period(
                        percode,
                        output_period,
                        spans,
                        vectorized_spans,
                        range_by_year
                    )

                    seasonal_map[s_tok] = {"inputs": inputs}

                period_map_out[f"SEA_{year:04d}"] = seasonal_map

            return {
                "target_code": "SEA",
                "period_map": period_map_out
            }
        elif target_code == "SEASON":
            seasonal_clim_codes = ["SJFM", "SAMJ", "SJAS", "SOND"]
            # Build each seasonal climatology block
            for season in seasonal_clim_codes:
                s_tok = f"{season}_{y1:04d}_{y2:04d}"

                # Convert token → canonical output period
                perinfo = extract_period_code([tok for _,_,tok,_ in spans])
                percode = [info['period_code'] for info in perinfo]
                output_period = canonical_output_period(percode, s_tok)

                # Map inputs to this seasonal climatology block
                inputs = map_inputs_to_period(
                    percode,
                    output_period,
                    spans,
                    vectorized_spans,
                    range_by_year
                )

                period_map_out[s_tok] = {"inputs": inputs}

            # Wrap into the SEASON container
            return {
                "target_code": "SEASON",
                "period_map_out": {
                    f"SEASON_{y1:04d}_{y2:04d}": period_map
                }
            }


    for p in periods:        
        # Convert token → canonical representation
        output_period = canonical_output_period(target_code, p)
        input_periods = map_inputs_to_period(target_code, output_period, normalized_spans, vectorized_spans,range_by_year)
        input_files = [file for (sdt, edt, tok, file) in spans if tok in input_periods]
        period_map_out[p] = {"input_periods": input_periods, "input_files": input_files}

                
    return {
        "target_code": target_code,
        "expected_input_code": expected_input_code,
        "start_dt": start_dt,
        "end_dt": end_dt,
        "period_map": period_map_out,   
        "diagnostics": diagnostics_list,
    }

    
    
    