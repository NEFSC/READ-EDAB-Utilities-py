import os
import sys
import gc
from tabnanny import verbose
import numpy as np
import pandas as pd
import xarray as xr
import warnings
import traceback
import concurrent.futures
from datetime import datetime
import multiprocessing 
import time

from utilities import bootstrap_environment
env = bootstrap_environment(verbose=False)

from utilities import (
    pixel_area,
    get_prod_files, get_filepath, file_parser,
    get_default_metadata, get_current_utc_timestamp, get_lut_metadata, get_source_metadata, get_geospatial_metadata, get_temporal_metadata,
    get_default_product_dataset, generate_logfile_path, dataset_defaults
)


"""
Purpose:
    CALC_ANNUAL_PP calculates mapped total annual Primary Productivity (both per square
    meter and spatially integrated per pixel using geodesic pixel area) from periodic
    (e.g., monthly, weekly, 8-day, or daily) satellite PP rate statistics.

Main Functions:
    - run_annual_pp_pipeline: Orchestrates the Annual Primary Productivity workflow across input periods and years.
    - build_annual_pp_map: Discovers periodic STATS files, groups them by year, and evaluates output freshness.
    - process_single_year: Opens a year's period files, computes annual sums and spatial integration, and writes NetCDF4 output.

Helper Functions:
    - compute_annual_sum: Counts valid observations, optionally gap-fills, applies time weights, sums annually, and masks low-coverage pixels.
    - gap_fill_data: Interpolates missing data along a specified dimension (default 'time').
    - DualLogger: Intercepts standard print statements and writes them to both the terminal and a persistent log file.

Copyright:
    Copyright (C) 2026, Department of Commerce, National Oceanic and Atmospheric Administration, National Marine Fisheries Service,
    Northeast Fisheries Science Center, Narragansett Laboratory.
    This software may be used, copied, or redistributed as long as it is not sold and this copyright notice is reproduced on each copy made.
    This routine is provided AS IS without any express or implied warranties whatsoever.

Author:
    This program was written on October 27, 2026 by Kimberly J. W. Hyde, Northeast Fisheries Science Center | NOAA Fisheries | U.S. Department of Commerce, 28 Tarzwell Dr, Narragansett, RI 02882

Modification History:
    Oct 27, 2026 - KJWH: Initial code written and adapted from IDL code.
    Dec 14, 2026 - KJWH: Standardized module header (Purpose, Main/Helper Functions, Copyright, Modification History)
                         and all function docstrings (Purpose, Input Parameters, Returns, Examples) to match NOAA/NEFSC style.
"""

class DualLogger:
    def __init__(self, filepath):
        self.terminal = sys.stdout
        self.log = open(filepath, "a", encoding="utf-8")
        
    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
        self.log.flush() 
        
    def flush(self):
        self.terminal.flush()
        self.log.flush()
        
    def close(self):
        self.log.close()


def build_annual_pp_map(prod, input_period, dataset, map_subset, output_dir=None, overwrite=False, verbose=False, **kwargs):
    """
    Purpose:
        Discovers all available periodic STATS input files for the specified product and
        period, groups them chronologically by calendar year, and evaluates output file
        freshness (mtime) to determine which years require processing.

    Input Parameters:
        prod (str): Logical product name (e.g., 'PP').
        input_period (str): Input period code (e.g., 'M', 'W', 'D7', 'D8', 'D').
        dataset (str): Dataset identifier (e.g., 'OCCCI').
        map_subset (str): Regional subset code (e.g., 'NWA', 'NES').
        output_dir (str, optional): Target directory for annual NetCDF outputs.
            Auto-resolved via `get_filepath()` if None. Default is None.
        overwrite (bool, optional): If True, marks all years for reprocessing regardless
            of existing modification times. Default is False.
        verbose (bool, optional): If True, prints file search and summary counts. Default is False.
        **kwargs: Additional keyword arguments accepted for pipeline compatibility.

    Returns:
        dict: Dictionary keyed by integer year mapping each year to
            `{'inputs': list, 'output': str, 'is_up_to_date': bool, 'file_exists': bool}`.
    """
    if output_dir is None:
        if output_dir is None:
            # Dynamically construct the correct regional grid (e.g., 'NWA_4KM')
            default_grid = dataset_defaults().get(dataset, [None, 'GLOBAL_4KM'])[1]
            target_grid = default_grid.replace("GLOBAL", map_subset) if map_subset else default_grid
            
            # Force get_filepath to use this specific grid when creating the folder
            output_dir = get_filepath(prod, dataset=dataset, period='A', data_type='ANNUAL', 
                                    map_subset=map_subset, dataset_grid=target_grid, 
                                    getfilepath=True, make_dir=True)

    if verbose: print(f"🔍 Searching for {input_period} STATS files for {dataset}:{prod}...")
    
    input_files = get_prod_files(prod, dataset=dataset, period=input_period, 
                                 map_subset=map_subset, data_type="STATS", verbose=verbose)
    
    if not input_files:
        if verbose: print(f"⚠️ No files found for {prod} ({input_period}).")
        return {}

    # Parse metadata to group files by year
    parsed_files = file_parser(input_files)
    years_dict = {}
    
    for f_path, meta in zip(input_files, parsed_files):
        # Extract the year from the parsed timestamp
        timestamp = meta.get('timestamp') or meta.get('start_date')
        if not timestamp: continue
        
        year = pd.to_datetime(timestamp).year
        if year not in years_dict:
            years_dict[year] = []
        years_dict[year].append(f_path)

    stats_map = {}
    up_to_date = 0

    for year, files_for_year in years_dict.items():
        # Ensure chronological order
        files_for_year.sort()
        
        out_name = f"A_{year}-{map_subset}-{dataset}-{prod}-ANNUAL.nc"
        out_path = os.path.join(output_dir, out_name)
        
        is_up_to_date = False
        if os.path.exists(out_path) and not overwrite:
            out_mtime = os.path.getmtime(out_path)
            if all(out_mtime > os.path.getmtime(f) for f in files_for_year):
                is_up_to_date = True
                up_to_date += 1

        stats_map[year] = {
            "inputs": files_for_year,
            "output": out_path,
            "is_up_to_date": is_up_to_date,
            "file_exists": os.path.exists(out_path)
        }

    if verbose:
        print(f"📊 MAP SUMMARY: {len(years_dict)} total years found. {up_to_date} up-to-date, {len(years_dict) - up_to_date} to process.")
        
    return stats_map


def gap_fill_data(da, dim='time', method='linear', limit=None, verbose=False):
    """
    Purpose:
        Interpolates missing (NaN) values in an xarray DataArray along a specified dimension.

    Input Parameters:
        da (xr.DataArray): Input data array to gap-fill.
        dim (str, optional): Dimension along which to interpolate. Default is 'time'.
        method (str, optional): Interpolation method passed to `interpolate_na()`. Default is 'linear'.
        limit (int or None, optional): Maximum number of consecutive NaNs to fill. Default is None.
        verbose (bool, optional): If True, prints gap-filling status. Default is False.

    Returns:
        xr.DataArray: Gap-filled DataArray with the same shape and coordinates as `da`.
    """
    if verbose: print(f"    🩹 Applying {method} gap-filling along '{dim}'...")
    return da.interpolate_na(dim=dim, method=method, limit=limit)


def compute_annual_sum(da, input_period, gap_fill=True, min_valid_fraction=0.75, verbose=False):
    """
    Purpose:
        Computes the total annual primary productivity per square meter (gC m-2 yr-1)
        from periodic daily-rate data by counting valid observations before gap-filling,
        applying period-specific day weights, summing across the year, and masking pixels
        below `min_valid_fraction`.

    Input Parameters:
        da (xr.DataArray): Time-series DataArray of daily PP rates for a single calendar year.
        input_period (str): Period code of `da` ('M', 'W', 'D7', 'D8', or daily).
        gap_fill (bool, optional): If True, linearly interpolates missing values along 'time'
            before summing. Default is True.
        min_valid_fraction (float, optional): Minimum fraction (0 to 1) of expected periods
            with valid (pre-gap-fill) observations required to retain a pixel. Default is 0.75.
        verbose (bool, optional): If True, prints gap-filling details. Default is False.

    Returns:
        tuple: `(annual_sum_m2, valid_obs_count)` where `annual_sum_m2` is an `xr.DataArray`
            of masked annual totals (gC m-2 yr-1) and `valid_obs_count` is an `xr.DataArray`
            of valid pre-gap-fill period counts.
    """
    # 1. Count True Valid Observations (Before any interpolation)
    valid_obs_count = da.notnull().sum(dim='time', skipna=True)
    
    # 2. Gap Fill
    if gap_fill:
        da = gap_fill_data(da, dim='time', method='linear', verbose=verbose)

    # 3. Apply Time Weights (Scale daily rates to period totals)
    if input_period == 'M':
        weights = da.time.dt.days_in_month
        expected_obs = 12
    elif input_period in ['W', 'D7']:
        weights = xr.DataArray(np.full(da.sizes['time'], 7), dims=['time'], coords={'time': da.time})
        expected_obs = 52
    elif input_period == 'D8':
        weights = xr.DataArray(np.full(da.sizes['time'], 8), dims=['time'], coords={'time': da.time})
        expected_obs = 46
    else: # Daily
        weights = xr.DataArray(np.full(da.sizes['time'], 1), dims=['time'], coords={'time': da.time})
        days_in_year = 366 if da.time.dt.is_leap_year[0] else 365
        expected_obs = days_in_year

    # Multiply rates by days to get total carbon for that specific period
    period_totals = da * weights
    
    # 4. Sum across the year
    annual_sum_m2 = period_totals.sum(dim='time', skipna=True)

    # 5. Apply the Data Quality Mask
    min_obs_required = expected_obs * min_valid_fraction
    valid_mask = valid_obs_count >= min_obs_required
    
    annual_sum_m2 = annual_sum_m2.where(valid_mask)

    return annual_sum_m2, valid_obs_count


def process_single_year(year, input_files, output_file , input_period, stat_type, dataset, map_subset, verbose, prod, **kwargs):
    """
    Purpose:
        Processes a single calendar year of periodic PP files: opens the files, resolves
        all matching PP model variables (e.g., PP_Eppley, PP_VGPM), computes annual sums
        and geodesic pixel-area-integrated totals, attaches CF metadata, and writes the
        resulting NetCDF4 file.

    Input Parameters:
        year (int): Target calendar year to process.
        input_files (list of str): Chronologically sorted input NetCDF paths for `year`.
        output_file (str): Destination NetCDF4 file path.
        input_period (str): Input period code (e.g., 'M', 'W', 'D8').
        stat_type (str): Statistical variable suffix to target (e.g., 'median', 'mean').
        dataset (str): Dataset identifier (e.g., 'OCCCI').
        map_subset (str): Regional subset code (e.g., 'NWA').
        verbose (bool): If True, prints step-by-step progress.
        prod (str): Logical product name (defaults to 'PP' if falsy).
        **kwargs: Additional options including 'debug' (bool), 'gap_fill' (bool),
            and 'min_valid_fraction' (float).

    Returns:
        tuple: `(success, error_msg)` where `success` is a bool and `error_msg` is
            None on success or an error string on failure.
    """
    
    debug = kwargs.get('debug', False)
    ds = None
    prod = prod or "PP"
    
    try:
        if verbose: print(f"  📖 Opening {len(input_files)} files for {year}...")
        
        ds = xr.open_mfdataset(input_files, combine='by_coords', engine='h5netcdf', parallel=False)
        ds = ds.chunk({'time': -1}) # Consolidate the time dimension to prevent apply_ufunc core dimension errors
        
        # Resolve target variables dynamically
        if prod.upper() == 'PP':
            target_vars = [v for v in ds.data_vars if v.upper().startswith('PP_') and v.lower().endswith(stat_type.lower())]
        else:
            target_var = f"{prod}_{stat_type}"
            if target_var in ds.data_vars:
                target_vars = [target_var]
            else:
                target_vars = [v for v in ds.data_vars if prod.upper() in v.upper() and stat_type.upper() in v.upper()]
        
        if not target_vars:
            raise ValueError(f"Could not locate any variables matching '{prod}' and '{stat_type}'.")

        lat, lon = ds.lat.values, ds.lon.values
        out_ds = xr.Dataset(coords={"lat": lat, "lon": lon})

        if debug: print(f"    🗺️ Computing spatial integration (Pixel Area)...")
        area_km2 = pixel_area(lat, lon)
        area_m2 = area_km2 * 1e6 
        out_ds["pixel_area_km2"] = area_km2

        gap_fill = kwargs.get('gap_fill', True)
        min_valid_fraction = kwargs.get('min_valid_fraction', 0.75)

        for var_name in target_vars:
            if verbose: print(f"    📊 Processing {var_name}...")
            da = ds[var_name]
            
            annual_sum_m2, valid_obs_count = compute_annual_sum(
                da, input_period, gap_fill=gap_fill, min_valid_fraction=min_valid_fraction, verbose=debug
            )
            
            annual_total_absolute = annual_sum_m2 * area_m2
            base_var = var_name.replace(f"_{stat_type}", "")
            
            out_ds[f"{base_var}_Annual_Total"] = (["lat", "lon"], annual_total_absolute.values.astype("float32"))
            out_ds[f"{base_var}_Annual_Per_m2"] = (["lat", "lon"], annual_sum_m2.values.astype("float32"))
            out_ds[f"{base_var}_Valid_Periods"] = (["lat", "lon"], valid_obs_count.values.astype("int16"))
            
            out_ds[f"{base_var}_Annual_Total"].attrs = {
                "long_name": f"{base_var} Total Annual Primary Productivity (derived from {input_period} {stat_type}s)",
                "units": "gC yr-1",
                "description": "Absolute carbon production per pixel per year."
            }
            out_ds[f"{base_var}_Annual_Per_m2"].attrs = {
                "long_name": f"{base_var} Annual Primary Productivity per Square Meter (derived from {input_period} {stat_type}s)",
                "units": "gC m-2 yr-1",
                "description": "Normalized carbon production rate."
            }
            out_ds[f"{base_var}_Valid_Periods"].attrs = {
                "long_name": f"{base_var} Valid {input_period} Observations",
                "units": "count",
                "description": f"Number of valid input periods contributing to the annual sum (Threshold: >={min_valid_fraction*100}%)."
            }

        ref_time = pd.to_datetime(f"{year}-07-01") 
        out_ds = out_ds.expand_dims('time').assign_coords(time=[ref_time])

        attrs = get_default_metadata(sheet="General") | get_lut_metadata(add_program="Ecosystem Dynamics and Assessment Branch")

        # Geospatial Attributes
        attrs = attrs | get_geospatial_metadata(dataset=ds)
    
        # Temporal Attributes
        attrs = attrs | get_temporal_metadata(ds=out_ds)
    
        
        attrs['title'] = f"Annual Total Primary Productivity for {year}"
        attrs['product'] = prod
        attrs['history'] = f"{get_current_utc_timestamp()} Computed annual sums using {input_period} inputs. Gap filling={'Enabled' if gap_fill else 'Disabled'}."
        
        try:
            attrs = attrs | get_source_metadata(dataset, source_prefix="source")
        except: pass

        out_ds.attrs = attrs

        if verbose: print(f"    💾 Saving {os.path.basename(output_file)}...")
        out_ds.to_netcdf(output_file, format='NETCDF4', engine='h5netcdf')
        
        return True, None

    except Exception as e:
        if debug: traceback.print_exc()
        return False, str(e)
    finally:
        if ds is not None: ds.close()
        gc.collect()


def run_annual_pp_pipeline(dataset=None,
                           input_periods=None, 
                           stat_type='median',
                           map_subset=None,
                           overwrite=False,
                           parallel_runs=1,
                           verbose=False,
                           debug=False,
                           logfile=None,
                           **kwargs):
    """
    Purpose:
        Orchestrates the Annual Primary Productivity calculation pipeline across one or
        more input periods and all available years, supporting incremental freshness checks,
        parallel execution, and persistent DualLogger logging.

    Input Parameters:
        dataset (str, optional): Dataset identifier (e.g., 'OCCCI'). Defaults to the
            default dataset for 'PP' if None. Default is None.
        input_periods (list of str, optional): Input period code(s) to aggregate (e.g., ['M']).
            Defaults to ['M'] if None. Default is None.
        stat_type (str, optional): Statistical variable suffix to aggregate (e.g., 'median', 'mean').
            Default is 'median'.
        map_subset (str, optional): Regional subset code. Defaults to 'NWA' if None. Default is None.
        overwrite (bool, optional): If True, regenerates annual files even if up-to-date. Default is False.
        parallel_runs (int, optional): Number of parallel worker processes. Default is 1.
        verbose (bool, optional): If True, prints detailed progress updates. Default is False.
        debug (bool, optional): If True, prints full tracebacks on error. Default is False.
        logfile (str or bool, optional): Path to log file, or 'auto'/True to autogenerate. Default is None.
        **kwargs: Additional options forwarded to `build_annual_pp_map()` and `process_single_year()`
            (e.g., 'gap_fill', 'min_valid_fraction', 'output_dir').

    Returns:
        None: Annual NetCDF4 files are written directly to disk.

    Examples:
        # Compute annual PP totals from monthly medians using 4 parallel workers
        run_annual_pp_pipeline(dataset="OCCCI", input_periods=["M"], parallel_runs=4, logfile="auto", verbose=True)
    """
    
    prod = 'PP'
    map_subset = map_subset or "NWA" 
    input_periods = input_periods or ['M']

    original_stdout = sys.stdout 

    if not dataset:
        dataset = get_default_product_dataset('PP')
        if verbose: print(f"ℹ️ No dataset provided. Defaulting to: {dataset}")
        
    if logfile in ["auto", True]:
        logfile = generate_logfile_path("annual_pp", prods=['PP'], dataset=dataset, env_dict=env)    
            
    should_log = verbose or bool(logfile)

    if logfile:
        os.makedirs(os.path.dirname(logfile), exist_ok=True)
        sys.stdout = DualLogger(logfile)
        print("\n" + "="*80)
        print(f"🟢 ANNUAL PP PIPELINE STARTED: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"📄 Logging to: {logfile}")
        print("="*80)

    try:
        
        tasks_to_run,skipped, created, replaced, failed = [], [], [], [], []
        
        for input_period in input_periods:
            if should_log: print(f"\n🚀 Starting Annual Pipeline for {prod} (Dataset: {dataset}) | Input: {input_period}")
            
            annual_pp_map = build_annual_pp_map(prod, input_period, dataset, map_subset, verbose=verbose, **kwargs)
            #tasks_to_run = [(yr, task) for yr, task in annual_pp_map.items() if not task['is_up_to_date']]
            
            for yr, task in annual_pp_map.items():
                input_files = task['inputs']
                output_file = task['output']
                is_up_to_date = task['is_up_to_date']
                file_exists = task['file_exists']

                outfile = os.path.basename(output_file)
                if is_up_to_date and not overwrite: 
                    skipped.append(yr)
                    if should_log: print(f" ⏭  Skipped: {outfile} (Up-to-date)")
                else:
                    tasks_to_run.append((yr,task))
                    if should_log: print(f"  🆕 Queued for Creation: {outfile}")

            total_tasks = len(tasks_to_run)

            if not tasks_to_run:
                if should_log: print(f"✅ All outputs for {input_period} period are up-to-date. Nothing to run.")
                continue

            if should_log: print(f"\n🚀 Processing {total_tasks} dates...")

            if parallel_runs > 1:
                if should_log: print(f"  ⚡ Launching {total_tasks} years across {parallel_runs} workers...")
                with concurrent.futures.ProcessPoolExecutor(max_workers=parallel_runs, mp_context=multiprocessing.get_context('spawn')) as executor:
                    future_map = {
                        executor.submit(process_single_year, yr, task['inputs'], task['output'], input_period, stat_type, dataset, map_subset, verbose, prod, **kwargs): yr
                        for yr, task in tasks_to_run
                    }
                    
                    completed_count = 0
                    for future in concurrent.futures.as_completed(future_map):
                        completed_count += 1
                        yr = future_map[future]
                        success, err = future.result()
                        
                        # Find the matching task data to get the file status and name
                        task_info = next(t for y, t in tasks_to_run if y == yr)
                        outfile = os.path.basename(task_info['output'])
                        
                        if success:
                            if task_info['file_exists']: replaced.append(yr)
                            else: created.append(yr)
                            if should_log: print(f"  ✅ [Parallel] Created: {outfile}, file {completed_count} of {total_tasks} ({round((completed_count / total_tasks) * 100)}%)")
                        else:
                            failed.append(f"{yr} ({err})")
            else:
                for i, (yr, task) in enumerate(tasks_to_run, start=1):
                    input_files = task['inputs']
                    output_file = task['output']
                    start_time = time.perf_counter()
                    success, err = process_single_year(yr, input_files, output_file, input_period, stat_type, dataset, map_subset, verbose, prod, **kwargs)
                    elapsed = (time.perf_counter() - start_time) / 60
                    if success:
                        if task['file_exists']: replaced.append(yr)
                        else: created.append(yr)
                        if should_log: print(f"  ✅ Created: {os.path.basename(output_file)}, file {i} of {total_tasks} ({round((i / total_tasks) * 100)}%) after {elapsed:.2f} minutes.")
                    else:
                        failed.append(f"{yr} ({err})")

        print("\n" + "="*60)
        print("🏁 ANNUAL PP PIPELINE FINISHED")
        print("="*60)
        print(f"⏭  Skipped (Up-to-date): {len(skipped)}")
        print(f"🔄 Replaced:             {len(replaced)}")
        print(f"🆕 Created:              {len(created)}")
        print(f"❌ Failed:               {len(failed)}")
        if failed:
            for f in failed: print(f"  • {f}")
        print("="*60)

    finally:
        if logfile:
            print(f"\n🔴 PIPELINE RUN ENDED: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
            sys.stdout.close()
            sys.stdout = original_stdout
