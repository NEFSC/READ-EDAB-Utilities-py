import os
import sys
import re
import xarray as xr
import numpy as np
import h5netcdf
import warnings
import traceback
import concurrent.futures
from datetime import datetime
import time
import platform
import gc
import dask

# Local utilities (Adapted from stats_utilities)
from utilities import bootstrap_environment
from utilities import get_default_climatology_range, extract_period_code, get_clim_period 
from utilities import get_prod_files, get_filepath, file_parser, corrupt_file_detector
from utilities import get_default_product_dataset, get_default_dataset_product, is_log_product
from utilities import generate_logfile_path
from utilities import build_stat_attributes, build_product_attributes, get_default_metadata, get_lut_metadata, get_current_utc_timestamp
from utilities import get_geospatial_metadata, get_temporal_metadata, get_summary_metadata, get_reference_metadata, get_fill_value, get_source_metadata
env = bootstrap_environment(verbose=False)

xr.set_options(file_cache_maxsize=1) 

"""
Purpose:
    ANOMALY_UTILITIES creates gridded anomaly outputs by calculating the difference,
    ratio, or log10 difference between statistical data and corresponding
    climatological baselines.

Main Functions:
    - run_anomaly_pipeline: Runs a multi-product, multi-period anomaly calculation pipeline.
    - process_anomaly_group: Loads a climatology baseline once into RAM and computes anomalies for all paired statistical files.
    - build_anomaly_map: Resolves output directories, pairs statistical and climatology files, and builds a freshness-checked processing map.

Helper Functions:
    - batch_anomaly_match: Pairs statistical input files with their matching climatology baseline files.
    - boost_file_limits: Raises the system limit for open file handles (Linux/Mac only).
    - DualLogger: Intercepts standard print statements and writes them to both the terminal and a persistent log file.

Copyright:
    Copyright (C) 2026, Department of Commerce, National Oceanic and Atmospheric Administration, National Marine Fisheries Service,
    Northeast Fisheries Science Center, Narragansett Laboratory.
    This software may be used, copied, or redistributed as long as it is not sold and this copyright notice is reproduced on each copy made.
    This routine is provided AS IS without any express or implied warranties whatsoever.

Author:
    This program was written on October 13, 2026 by Kimberly J. W. Hyde, Northeast Fisheries Science Center | NOAA Fisheries | U.S. Department of Commerce, 28 Tarzwell Dr, Narragansett, RI 02882

Modification History:
    Oct 13, 2026 - KJWH: Initial code written using the stats_utilities structural framework.
    Oct 16, 2026 - KJWH: RAM-Optimized Group Processing: Replaced process_single_anomaly with process_anomaly_group. Instead of opening climatology files for every single statistical task, the pipeline groups tasks by their target baseline, loads the climatology file into memory exactly once, and loops through all corresponding statistical files efficiently.
                         Log-Normal Ratio Anomalies: Added is_log_anomaly() to detect log-normally distributed products (like Chlorophyll) and compute their anomalies as a ratio (stat / clim) instead of a standard difference (stat - clim). Injected metadata attributes (units, comment, anomaly_method) to explicitly document this.
                         Targeted Statistics: Added the ability to manually target specific statistical variables for the anomaly calculation via stat_var (e.g., median or max), dynamically defaulting to median for log-products and mean for everything else.
                         Dynamic Baseline Matching: Integrated batch_anomaly_match to dynamically pair statistical files with clamped baseline files. Handled running means (like D3 or D8) by calculating the exact center-date of the time series and targeting the corresponding DOY climatology file.
                         Fixed Coordinate Alignment Crash: Fixed a Time coordinate is empty crash by explicitly squeezing and dropping the time dimension from the climatology file upon loading, preventing xarray from failing to align mismatched historical dates.
                         Missing Baseline Graceful Fails: Ensured that missing climatology files safely return "NA" rather than crashing the pipeline, allowing them to be specifically logged in the final summary.
    Oct 20, 2026 - KJWH: Removed xr.open_dataset() in build_stats_map() and using the native h5netcdf to read the file attributes.
    Oct 21, 2026 - KJWH: Forced h5netcdf engine in all .to_netcdf() calls.
                         Added a try/except block to the map builders that automatically detects unreadable/corrupted NetCDF files and deletes them.
                         Also fixed the accidentally dropped var (variance) key.
                         Moved the default product, dataset, and period routing logic to the very top of run_stats_pipeline.
                         Implemented a new tracking system that distinguishes between files that are Created, Replaced (overwritten due to new inputs), and Skipped (up-to-date), along with tallies for deleted corrupt files and missing baselines.
                         Intercepted the logfile parameter to pass through generate_logfile_path(), allowing standardized log naming across all execution environments.
                         Updated documentation.
    Oct 27, 2026 - KJWH: Fixed a ValueError in run_anomaly_pipeline by updating the early exits in build_anomaly_map to return three empty objects ({}, [], []) to match the expected unpacking signature.
    Oct 28, 2026 - KJWH: Removed is_log_anomaly() and now using is_log_product (in product_utilities).
                         Removed compute_anomaly() and moved the anomaly calculations into process_anomaly_group().
                         Now also returning the log_difference anomaly for log based products. This will then be used in the dataextraction_utilities.
                         Removing the time coordinates from the climatology dataset.
    Oct 29, 2026 - KJWH: Added verify_existing option that if False will skip the steps that open existing output files and speed up the processing.
    Dec 14, 2026 - KJWH: Standardized module header (Copyright, Modification History, Helper Functions), completed boost_file_limits() docstring,
                         and added Examples section to run_anomaly_pipeline() to match NOAA/NEFSC documentation style.
"""


# --- LOGGING & SYSTEM HELPERS ---

class DualLogger:
    """
    Intercepts standard print statements and writes them to both the terminal
    and a persistent log file simultaneously.
    """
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


def boost_file_limits():
    """
    Purpose:
        Raises the soft limit for open file handles up to 4096 (or the system hard limit)
        on Linux and macOS systems to prevent 'Too many open files' errors during batch I/O.

    Input Parameters:
        None

    Returns:
        None
    """
    if platform.system() != 'Windows':
        import resource
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        new_limit = min(4096, hard)
        resource.setrlimit(resource.RLIMIT_NOFILE, (new_limit, hard))


# --- FILE PAIRING & TASK MAPPING ---

def batch_anomaly_match(input_files, clim_files, climatology_range=None):
    """
    Purpose:
        Takes a list of input statistical files and matches them to their corresponding
        climatology baseline files, applying baseline clamping logic to enforce specific year ranges.

    Input Parameters:
        input_files (list): List of absolute paths to the statistical input NetCDF files.
        clim_files (list): List of absolute paths to the climatology baseline NetCDF files.
        climatology_range (tuple, optional): Two-element tuple (start_year, end_year) specifying
            the climatology baseline. Defaults to the dataset's standard range if None. Default is None.

    Returns:
        dict: Dictionary mapping each input file path to its matched climatology file path,
            or 'NA' if no matching baseline file is found.
    """
    matched_pairs = {}

    for input_file in input_files:
        # 1. Parse filename metadata and resolve target climatology baseline suffix
        parsed_data = file_parser(input_file)[0]
        dataset_name = parsed_data.get('dataset', 'UNKNOWN').upper()

        current_clim_range = climatology_range if climatology_range else get_default_climatology_range(dataset=dataset_name)
        y_clim_start, y_clim_end = current_clim_range

        expected_suffix = f"_{y_clim_start:04d}_{y_clim_end:04d}"

        metadata = parsed_data['period_details']['metadata']
        groupby = metadata.get('groupby')
        period_code = parsed_data['period_details']['period_code']

        start_date_str = parsed_data['start_date']
        end_date_str = parsed_data.get('end_date') or start_date_str

        # 2. Construct expected climatology period token
        if groupby == 'month':
            month = start_date_str[4:6]
            target_period = f"MONTH_{month}{expected_suffix}"
        elif groupby == 'week':
            week = start_date_str[4:6]
            target_period = f"WEEK_{week}{expected_suffix}"
        elif groupby in ['annual']:
            target_period = f"ANNUAL{expected_suffix}"
        elif groupby in ['year']:
            target_period = f"YEAR{expected_suffix}"
        elif period_code in ['D', 'D3', 'D7', 'D8', 'DD']:
            # Calculate center date and extract DOY for daily/running mean files
            start_dt = datetime.strptime(start_date_str, "%Y%m%d")
            end_dt = datetime.strptime(end_date_str, "%Y%m%d")
            center_dt = start_dt + (end_dt - start_dt) / 2
            doy = center_dt.timetuple().tm_yday

            target_period = f"DOY_{doy:03d}{expected_suffix}"
        else:
            print(f"Skipping {input_file}: Unsupported groupby '{groupby}'")
            continue

        # 3. Match against available climatology files
        match_found = False
        for clim_file in clim_files:
            if target_period in clim_file:
                matched_pairs[input_file] = clim_file
                match_found = True
                break

        if not match_found:
            matched_pairs[input_file] = "NA"
            print(f"Warning: No climatology match (looking for '{target_period}') found for {os.path.basename(input_file)}")

    return matched_pairs


def build_anomaly_map(prod, period, output_dir=None,
                      dataset=None, daterange=None, climatology_range=None,
                      dataset_version=None, dataset_map=None,
                      map_subset=None, overwrite=False, 
                      data_type="ANOM", verbose=False, debug=False,
                      verify_existing=True, **kwargs):
    """
    Purpose:
        Orchestrates the preparation phase of the anomaly pipeline by resolving output
        directories, pairing statistical files with their corresponding climatology files,
        and evaluating freshness (mtimes and optional corruption checks) to determine which
        tasks require processing.

    Input Parameters:
        prod (str): Logical product name to process (e.g., 'SST', 'CHL').
        period (str): Time period code for the target anomalies (e.g., 'M', 'D8').
        output_dir (str, optional): Destination directory for output files. Auto-resolved if None. Default is None.
        dataset (str, optional): Override for the dataset name (e.g., 'OCCCI'). Default is None.
        daterange (list or tuple, optional): Date boundaries for filtering input files. Default is None.
        climatology_range (tuple, optional): Year boundaries (start_year, end_year) for the baseline. Default is None.
        dataset_version (str, optional): Override for the dataset version. Default is None.
        dataset_map (str, optional): Specific map folder structure to override default routing. Default is None.
        map_subset (str, optional): Spatial region abbreviation (e.g., 'NWA', 'NES'). Auto-resolved if None. Default is None.
        overwrite (bool, optional): If True, flags all tasks for reprocessing regardless of modification times. Default is False.
        data_type (str, optional): Data type suffix appended to output filenames. Default is 'ANOM'.
        verbose (bool, optional): If True, prints progress updates and routing information. Default is False.
        debug (bool, optional): If True, prints extensive troubleshooting information. Default is False.
        verify_existing (bool, optional): If True, inspects existing output files for source-file match and corruption;
            if False, skips opening existing outputs to speed up mapping. Default is True.
        **kwargs: Additional keyword arguments accepted for pipeline compatibility.

    Returns:
        tuple: (anomaly_map, deleted_corrupt_files, manual_delete_files) where `anomaly_map`
            is a dict keyed by output period, `deleted_corrupt_files` is a list of corrupted
            output filenames deleted during verification, and `manual_delete_files` is a list
            of locked corrupted filenames requiring manual removal.
    """
    # Auto-resolve product-specific default map_subset
    if not map_subset:
        map_subset = 'NES' if 'PSC' in prod.upper() else 'NWA'

    # 1. Resolve Output Directory
    if output_dir is None:
        if verbose: print(f"🔍 Resolving output directory for {prod} ({period} Anomalies)...")
        output_dir = get_filepath(
            prod,
            dataset=dataset,
            dataset_version=dataset_version,
            dataset_map=dataset_map,
            map_subset=map_subset,
            period=period,
            data_type=data_type,
            getfilepath=True,
            make_dir=True,
            verbose=debug
        )

    if not output_dir:
        raise ValueError("🛑 CRITICAL: output_dir resolved to None.")
    elif isinstance(output_dir, list):
        output_dir = output_dir[0]

    # 2. Find Input Files (Stats and Climatologies)
    if verbose: print(f"Searching for input {period} STATS files for {dataset}:{prod}")

    stat_files = get_prod_files(prod, dataset=dataset, dataset_version=dataset_version,
                                dataset_map=dataset_map, map_subset=map_subset,
                                period=period, data_type="STATS", verbose=debug)

    if verbose: print(f"Found {len(stat_files)} for input {period} STATS files for {dataset}:{prod}")

    # Determine the correct climatology period string (e.g. 'M' maps to 'MONTH')
    clim_period = get_clim_period(period)

    if not clim_period:
        raise ValueError(f"⚠️ Cannot run anomalies on '{period}' because it has no mapped climatology baseline.")

    if verbose: print(f"Searching for {clim_period} CLIM files for {dataset}:{prod}")

    clim_files = get_prod_files(prod, dataset=dataset, dataset_version=dataset_version,
                                dataset_map=dataset_map, map_subset=map_subset,
                                period=clim_period, data_type="CLIM", verbose=debug)

    if verbose: print(f"Found {len(clim_files)} for climatology {period} CLIM files for {dataset}:{prod}")

    if not stat_files or not clim_files:
        if verbose: print(f"⚠️ Missing requisite STATS or CLIM files for {prod} ({period}). Returning empty map.")
        return {}, [], []

    fp = file_parser(stat_files[0])
    ds_name = fp[0].get('dataset', dataset or 'UNKNOWN')

    # 3. Pair Stats with Climatologies based on time period mapping
    file_matching = batch_anomaly_match(stat_files, clim_files,climatology_range=climatology_range)

    anomaly_map = {}
    total_tasks = len(file_matching)
    up_to_date_count = 0

    deleted_corrupt_files = []
    manual_delete_files = []

    # 4. Evaluate freshness and optional integrity for each paired task
    for stat_file, target_clim_file in file_matching.items():
        out_period = extract_period_code(stat_file)['full_period']
        stat_input = [stat_file]  # Process single anomaly expects a list

        out_name = f"{out_period}-{map_subset}-{ds_name}-{prod}-{data_type}.nc"
        out_path = os.path.join(output_dir, out_name)

        is_up_to_date = False
        # Only check for up-to-date status if we actually have a climatology file
        is_up_to_date = False
        if target_clim_file != "NA":
            all_inputs = stat_input + [target_clim_file]
            if os.path.exists(out_path) and not overwrite:
                out_mtime = os.path.getmtime(out_path)
                if all(out_mtime > os.path.getmtime(f) for f in all_inputs):
                    if verify_existing:
                        try:
                            check_corruption = False

                            # Use native h5netcdf to read the input file attributes
                            with h5netcdf.File(out_path, 'r') as existing_ds:
                                stored_files_str = existing_ds.attrs.get('source_files', '')

                                if isinstance(stored_files_str, bytes):
                                    stored_files_str = stored_files_str.decode('utf-8')
                                elif isinstance(stored_files_str, np.ndarray):
                                    stored_files_str = str(stored_files_str[0]) if stored_files_str.size > 0 else ""

                            if stored_files_str:
                                stored_basenames = set(f.strip() for f in str(stored_files_str).split(','))
                                current_basenames = set(os.path.basename(f) for f in all_inputs)

                                if stored_basenames == current_basenames:
                                    check_corruption = True
                                else:
                                    is_up_to_date = False
                            else:
                                is_up_to_date = False

                            if check_corruption:
                                is_corrupt = corrupt_file_detector([out_path])
                                if is_corrupt:
                                    raise RuntimeError(f"Corrupt data chunk detected: {is_corrupt[0][1]}")
                                is_up_to_date = True

                        except Exception as e:
                            if verbose: print(f"  ⚠️ Could not read {out_name}: {e}")

                            try:
                                os.remove(out_path)
                                deleted_corrupt_files.append(out_name)
                                if verbose: print(f"  🗑️ Deleted corrupt file: {out_name}. Forcing recreation.")
                            except Exception as del_e:
                                manual_delete_files.append(out_name)
                                if verbose: print(f"  🚨 Failed to delete corrupt file {out_name}: {del_e}. Manual removal may be required.")

                            is_up_to_date = False
                    else:
                        is_up_to_date = True

        if is_up_to_date:
            up_to_date_count += 1

        if is_up_to_date:
            up_to_date_count += 1

        anomaly_map[out_period] = {
            "stat_input": stat_input,
            "clim_input": target_clim_file,
            "output": out_path,
            "is_up_to_date": is_up_to_date,
            "file_exists": os.path.exists(out_path)
        }

    needs_update_count = len(anomaly_map) - up_to_date_count
    print("-" * 60)
    print(f"📊 ANOMALY SUMMARY: {prod} | {period} | {map_subset or 'NWA'}")
    print(f"✅ Up-to-date:  {up_to_date_count}/{len(anomaly_map)}")
    print(f"⏳ To process:  {needs_update_count} files")
    print("-" * 60)

    return anomaly_map, deleted_corrupt_files, manual_delete_files


# --- CORE ANOMALY PROCESSING & PIPELINE ORCHESTRATION ---

def process_anomaly_group(clim_file, task_list, prod, per, verbose, **kwargs):
    """
    Purpose:
        Processes a group of anomaly tasks that share a common climatology baseline file.
        Loads the climatology baseline into memory once, then iterates through all paired
        statistical files to compute difference, ratio, or log10-difference anomalies and
        save CF-compliant NetCDF4 outputs.

    Input Parameters:
        clim_file (str): Absolute path to the climatology baseline NetCDF file.
        task_list (list): List of (out_period, task_dict) tuples to process against `clim_file`.
        prod (str): Logical product name being processed (e.g., 'SST', 'CHL').
        per (str): Period code (e.g., 'M', 'W').
        verbose (bool): If True, prints progress updates.
        **kwargs: Additional options including 'debug' (bool), 'stat_var' (str), and 'dataset' (str).

    Returns:
        tuple: (successful_periods, failed_periods, corrupt_files_found) containing lists
            of successfully processed periods, failed periods, and any corrupt source files.
    """
    boost_file_limits()

    def sanitize_for_netcdf(ds):
        for obj in [ds] + [ds[var] for var in ds.variables]:
            for k, val in list(obj.attrs.items()):
                if isinstance(val, dict):
                    obj.attrs[k] = val.get('default', str(val))
                elif val is None:
                    obj.attrs[k] = "None"
        return ds

    debug = kwargs.get('debug', False)
    successful_periods = []
    failed_periods = []
    corrupt_files_found = []

    ds_clim = None

    try:
        # 1. Load climatology baseline into RAM once for the entire group
        if verbose: print(f"  📖 Loading climatology baseline into RAM: {os.path.basename(clim_file)}")

        clim_parsed = file_parser(clim_file)[0]
        clim_range = clim_parsed.get('period_details', {}).get('climatology_range')
        clim_range_str = f"{clim_range[0]}-{clim_range[1]}" if clim_range else "Unknown"

        ds_clim = xr.open_dataset(clim_file, engine='h5netcdf')

        # Strip the time dimension so xarray doesn't fail coordinate alignment during math
        if 'time' in ds_clim.coords or 'time' in ds_clim.dims:
            ds_clim = ds_clim.squeeze('time', drop=True)

        with dask.config.set(scheduler='single-threaded'):
            ds_clim = ds_clim.load()

        # Determine anomaly method and target statistic
        use_ratio = is_log_product(prod)
        target_stat = kwargs.get('stat_var')

        if not target_stat:
            target_stat = 'median' if use_ratio else 'mean'

        # 2. Iterate through every statistical period assigned to this climatology
        for out_period, task in task_list:
            out_path = "Unknown"
            ds_stat, anom_ds = None, None

            try:
                out_path = task.get('output', f"Unknown_Path_{out_period}")
                stat_files = task.get('stat_input', task.get('inputs', []))

                if not stat_files:
                    raise KeyError(f"No statistical input files found in map for {out_period}.")

                if debug: print(f"      ⚙️ Processing {out_period}...")

                ds_stat = xr.open_mfdataset(stat_files, combine="by_coords", engine='h5netcdf', parallel=False)
                anom_results = {}

                # Dynamically extract base variable names (e.g. 'PSC_micro' from 'PSC_micro_mean')
                stat_suffixes = ['_mean', '_median', '_max', '_min', '_std', '_sum', '_var', '_count']
                base_vars = set()
                for v in ds_stat.data_vars:
                    for suff in stat_suffixes:
                        if str(v).endswith(suff):
                            base_vars.add(str(v).replace(suff, ''))
                            break

                # Compute anomalies for each base variable independently
                for base_var in base_vars:
                    use_ratio = is_log_product(base_var)

                    target_stat = kwargs.get('stat_var')
                    if not target_stat:
                        target_stat = 'median' if use_ratio else 'mean'

                    target_var = f"{base_var}_{target_stat}"

                    if target_var in ds_stat.data_vars and target_var in ds_clim.data_vars:
                        stat_da = ds_stat[target_var]
                        clim_da = ds_clim[target_var]

                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore", category=RuntimeWarning)
                            with dask.config.set(scheduler='single-threaded'):
                                if use_ratio:
                                    valid_stat = stat_da.where(stat_da > 0)
                                    valid_clim = clim_da.where(clim_da > 0)

                                    anom_ratio = valid_stat / valid_clim
                                    anom_ratio = anom_ratio.load()
                                    out_var_name = f"{base_var}_anom_ratio"
                                    anom_results[out_var_name] = anom_ratio
                                    log_dif = np.log10(valid_stat) - np.log10(valid_clim)
                                    log_dif = log_dif.load()
                                    out_var_name = f"{base_var}_anom_logdif"
                                    anom_results[out_var_name] = log_dif
                                else:
                                    anom_dif = stat_da - clim_da
                                    anom_dif = anom_dif.load()
                                    out_var_name = f"{base_var}_anom_dif"
                                    anom_results[out_var_name] = anom_dif
                    else:
                        if debug: print(f"      ⚠️ Climatology matching '{target_var}' not found. Skipping.")

                if not anom_results:
                    raise ValueError(f"❌ No valid variables computed for anomaly {out_path}.")

                anom_ds = xr.Dataset(anom_results, coords=ds_stat.coords)

                # Format encoding and variable attributes
                encoding = {}
                for out_var in anom_ds.data_vars:
                    var_data = anom_ds[out_var]
                    fill_value = get_fill_value(var_data)
                    var_masked = var_data.fillna(fill_value)

                    if np.issubdtype(var_masked.dtype, np.floating):
                        var_masked = var_masked.astype("float32")
                        encoding[out_var] = {"_FillValue": np.float32(fill_value), "dtype": "float32", "zlib": True, "complevel": 4}
                    else:
                        encoding[out_var] = {"_FillValue": fill_value, "zlib": True, "complevel": 4}

                    anom_ds[out_var] = var_masked

                    units = None
                    comment = ""
                    if out_var.endswith("_anom_ratio"):
                        base_var_name = out_var.replace("_anom_ratio", "")
                        units = "unitless"
                        comment = f"Anomaly calculated as a ratio (stat / clim) of the {base_var_name}, resulting in a unitless value."
                    elif out_var.endswith("_anom_logdif"):
                        base_var_name = out_var.replace("_anom_logdif", "")
                        units = "unitless"
                        comment = f"Anomaly calculated as a log10 difference (log10(stat) - log10(clim)) of the {base_var_name}."
                    elif out_var.endswith("_anom_dif"):
                        base_var_name = out_var.replace("_anom_dif", "")
                        comment = f"Anomaly calculated as a standard difference (stat - clim) of the {base_var_name}."
                    else:
                        base_var_name = out_var.replace("_anom", "")

                    var_attrs = build_stat_attributes(base_var_name, "anomaly", _FillValue=fill_value)
                    var_target_stat = kwargs.get('stat_var') or ('median' if is_log_product(base_var_name) else 'mean')

                    if units: var_attrs["units"] = units
                    var_attrs["comment"] = comment
                    var_attrs.pop("_FillValue", None)  # Prevent xarray conflict with encoding dict

                    anom_ds[out_var].attrs = var_attrs

                # Assemble global metadata
                attrs = get_default_metadata(sheet="General") | get_lut_metadata(add_program="Ecosystem Dynamics and Assessment Branch")
                attrs = attrs | get_geospatial_metadata(dataset=anom_ds) | get_temporal_metadata(ds=anom_ds)

                try:
                    base_prod_attrs = build_product_attributes(prod, is_anomaly=True)
                    attrs["product_name"] = base_prod_attrs.get('long_name', f"{prod} Anomaly")
                except:
                    attrs["product_name"] = f"{prod} Anomaly"

                anomaly_method = "ratio (stat / clim) and log difference (log10 stat - log10 clim)" if is_log_product(prod) else "difference (stat - clim)"
                attrs['anomaly_method'] = anomaly_method
                attrs['climatology_baseline'] = clim_range_str

                all_input_basenames = [os.path.basename(f) for f in stat_files] + [os.path.basename(clim_file)]
                attrs['source_files'] = ", ".join(all_input_basenames)
                attrs["history"] = f"{get_current_utc_timestamp()} Computed {prod} anomalies against climatological baselines ({clim_range_str}) using xarray via {anomaly_method} of the {target_stat}."

                try:
                    ds_name = kwargs.get('dataset', 'UNKNOWN')
                    attrs = attrs | get_source_metadata(ds_name, source_prefix="source")
                except:
                    pass

                anom_ds.attrs = attrs
                anom_ds = sanitize_for_netcdf(anom_ds)

                # Save NetCDF4 output
                anom_ds.to_netcdf(out_path, format='NETCDF4', encoding=encoding, engine='h5netcdf')
                if verbose: print(f"    ✅ Saved: {os.path.basename(out_path)}")

                successful_periods.append(out_period)

            except Exception as e:
                print(f"❌ Error processing {out_path}: {e}")
                bad_files_info = corrupt_file_detector(stat_files)
                if bad_files_info:
                    corrupt_files_found.extend([f"{p} ({err})" for p, err in bad_files_info])
                if debug: traceback.print_exc()
                failed_periods.append(out_period)

            finally:
                for ds in [ds_stat, anom_ds]:
                    try:
                        if ds is not None: ds.close()
                    except: pass

        return successful_periods, failed_periods, corrupt_files_found

    except Exception as e:
        print(f"❌ FATAL ERROR loading climatology {os.path.basename(clim_file)}: {e}")
        if debug: traceback.print_exc()
        bad_clim = corrupt_file_detector([clim_file])
        if bad_clim:
            corrupt_files_found.extend([f"{p} ({err})" for p, err in bad_clim])

        failed_periods.extend([out_period for out_period, _ in task_list])
        return successful_periods, failed_periods, corrupt_files_found

    finally:
        try:
            if ds_clim is not None: ds_clim.close()
        except: pass
        gc.collect()


def run_anomaly_pipeline(prods, periods=None, **kwargs):
    """
    Purpose:
        Executes a multi-product, multi-period anomaly calculation pipeline. Resolves
        default datasets, orchestrates file mapping, groups tasks by climatology baselines
        to optimize memory utilization, and runs processing sequentially or in parallel.

    Input Parameters:
        prods (str or list of str): Product name(s) to process (e.g., 'CHL', ['CHL', 'SST']).
            Infers dataset default if falsy and `dataset` is provided in kwargs.
        periods (str or list of str, optional): Period code(s) to compute (e.g., 'W', 'M', 'A').
            Defaults to ['W', 'M', 'A'].
        **kwargs: Additional configuration options including:
            - dataset (str): Dataset name to use (e.g., 'OCCCI', 'ACSPO').
            - map_subset (str): Spatial region abbreviation (e.g., 'NWA', 'NES').
            - parallel_runs (int): Number of parallel worker processes. Default is 1.
            - stat_var (str): Specific statistic to use for the anomaly (e.g., 'mean', 'median').
            - verify_existing (bool): Whether to inspect existing outputs during mapping.
            - check_corrupt (bool): Whether to verify generated outputs and retry on corruption. Default is True.
            - max_retries (int): Maximum retry attempts per period if corruption is detected. Default is 3.
            - logfile (str or bool): Path to write logs, or 'auto'/True to generate automatically.
            - verbose (bool): Enable standard logging outputs. Default is False.
            - debug (bool): Enable detailed tracebacks and warnings. Default is False.

    Returns:
        None: Anomaly NetCDF files are written directly to disk.

    Examples:
        # Run weekly and monthly CHL anomalies using 4 parallel workers
        run_anomaly_pipeline(
            prods="CHL", periods=["W", "M"], dataset="OCCCI",
            parallel_runs=4, logfile="auto", verbose=True
        )
    """
    # 1. Normalize products, periods, and logging configuration
    dataset = kwargs.pop('dataset', None)

    if not prods:
        if dataset:
            prods = [get_default_dataset_product(dataset.upper())]
        else:
            raise ValueError("Must provide either 'prods' or 'dataset' to infer defaults.")

    if isinstance(prods, str): prods = [prods.upper().strip()]

    if not periods:
        periods = ['W', 'M', 'A']
    elif isinstance(periods, str):
        periods = [periods]

    logfile = kwargs.pop('logfile', None)
    if logfile in ["auto", True]:
        logfile = generate_logfile_path("anomaly", prods=prods, dataset=dataset, env_dict=env)

    original_stdout = sys.stdout

    if logfile:
        sys.stdout = DualLogger(logfile)
        print("\n" + "="*80)
        print(f"🟢 ANOMALY PIPELINE RUN STARTED: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("="*80)

    verbose = kwargs.pop('verbose', False)
    debug   = kwargs.get('debug', False)
    should_log = verbose or bool(logfile)

    try:
        if isinstance(prods, str): prods = [prods.upper().strip()]
        if periods is None: periods = ['M', 'A']
        elif isinstance(periods, str): periods = [periods]

        verbose = kwargs.pop('verbose', False)
        debug   = kwargs.get('debug', False)
        parallel_runs = kwargs.pop('parallel_runs', 1)
        verify_existing = kwargs.pop('verify_existing', 1)

        if not debug:
            warnings.filterwarnings('ignore', category=RuntimeWarning)
            np.seterr(all='ignore')
        else:
            warnings.filterwarnings('default', category=RuntimeWarning)
            np.seterr(all='warn')

        # 2. Initialize run-wide trackers
        total_input_files = 0
        total_clim_files = set()
        skipped_tasks = []
        replaced_tasks = []
        created_tasks = []
        failed_tasks = []
        missing_climatologies = []
        all_corrupt_inputs = set()
        all_deleted_corrupt = []
        all_manual_delete = []

        # 3. Iterate across products and periods
        for prod in prods:
            current_dataset = dataset
            if not current_dataset:
                try:
                    current_dataset = get_default_product_dataset(prod)
                except KeyError:
                    if should_log: print(f"\n⚠️ No default dataset found for product '{prod}'. Skipping.")
                    continue

            check_corrupt = kwargs.get('check_corrupt', True)
            max_retries = kwargs.get('max_retries', 3)

            for period in periods:
                for attempt in range(1, max_retries + 1):
                    if should_log:
                        prefix = f"\n🚀 Starting anomaly pipeline" if attempt == 1 else f"\n🔄 Retry Attempt {attempt}/{max_retries}"
                        print(f"{prefix} for {prod} | Period: {period}")

                    anomaly_map, deleted_files, manual_delete_files = build_anomaly_map(prod, period, verbose=verbose, verify_existing=verify_existing, **kwargs)

                    all_deleted_corrupt.extend(deleted_files)
                    all_manual_delete.extend(manual_delete_files)

                    if not anomaly_map:
                        break

                    # Group pending tasks by their shared climatology file
                    tasks_by_clim = {}

                    for out_period, task in anomaly_map.items():
                        if task['is_up_to_date']:
                            skipped_tasks.append(out_period)
                        elif task['clim_input'] == "NA":
                            missing_climatologies.append(out_period)
                            failed_tasks.append(f"{out_period} (Missing Climatology Baseline)")
                            if should_log: print(f"  ⚠️ Skipping {out_period}: No matching climatology file found.")
                        else:
                            clim_file = task['clim_input']
                            if clim_file not in tasks_by_clim:
                                tasks_by_clim[clim_file] = []
                            tasks_by_clim[clim_file].append((out_period, task))

                    if not tasks_by_clim:
                        break

                    # --- SEQUENTIAL vs. PARALLEL EXECUTION ---
                    if parallel_runs == 1:
                        for clim_file, task_list in tasks_by_clim.items():
                            successes, fails, corrupt_files = process_anomaly_group(clim_file, task_list, prod, period, verbose, **kwargs)

                            if corrupt_files: all_corrupt_inputs.update(corrupt_files)

                            for p in successes:
                                if anomaly_map[p]['file_exists']:
                                    replaced_tasks.append(p)
                                else:
                                    created_tasks.append(p)
                            for f in fails:
                                failed_tasks.append(f"{f} (Processing failed)")
                    else:
                        if should_log: print(f"\n  ⚡ Launching {len(tasks_by_clim)} climatology groups across {parallel_runs} parallel workers...")
                        with concurrent.futures.ProcessPoolExecutor(max_workers=parallel_runs) as executor:
                            future_to_clim = {
                                executor.submit(process_anomaly_group, clim_file, task_list, prod, period, verbose, **kwargs): clim_file
                                for clim_file, task_list in tasks_by_clim.items()
                            }

                            for future in concurrent.futures.as_completed(future_to_clim):
                                try:
                                    successes, fails, corrupt_files = future.result()

                                    if corrupt_files: all_corrupt_inputs.update(corrupt_files)

                                    for p in successes:
                                        if anomaly_map[p]['file_exists']:
                                            replaced_tasks.append(p)
                                        else:
                                            created_tasks.append(p)
                                    for f in fails:
                                        failed_tasks.append(f"{f} (Processing failed)")
                                except Exception as e:
                                    print(f"\n❌ [Parallel] Error processing group:\n  ⚠️  {e}")

                    # --- CORRUPT FILE CHECK & RETRY LOGIC ---
                    corrupt_this_run = False
                    if check_corrupt:
                        if should_log: print(f"  🔍 Verifying generated ANOMALY files for corruption...")

                        out_files = [t['output'] for t in anomaly_map.values() if t['output'] != "Unknown" and os.path.exists(t['output'])]

                        if out_files:
                            bad_anoms = corrupt_file_detector(out_files)
                            if bad_anoms:
                                corrupt_this_run = True
                                if should_log: print(f"    🚨 Found {len(bad_anoms)} corrupt ANOMALY files.")
                                for bad_file, err in bad_anoms:
                                    if should_log: print(f"      🗑️ Deleting: {os.path.basename(bad_file)}")
                                    try:
                                        os.remove(bad_file)
                                        all_deleted_corrupt.append(os.path.basename(bad_file))
                                    except OSError:
                                        all_manual_delete.append(os.path.basename(bad_file))

                    if not corrupt_this_run:
                        break
                    elif attempt == max_retries:
                        if should_log: print(f"  ❌ Reached max retries ({max_retries})")

        # --- FINAL SUMMARY REPORT ---
        print("\n" + "="*60)
        print("🏁 ANOMALY PIPELINE FINISHED SUMMARY")
        print("="*60)
        print(f"📥 Input files found:       {total_input_files}")
        print(f"🗺️  Climatology files found: {len(total_clim_files)}")
        print(f"⏭  Existing files skipped:  {len(skipped_tasks)}")
        print(f"🔄 Existing files replaced: {len(replaced_tasks)}")
        print(f"🆕 New files created:       {len(created_tasks)}")
        print(f"🗑️ Corrupt outputs deleted: {len(all_deleted_corrupt)}")
        print(f"❌ Errors/Not created:      {len(failed_tasks)}")

        if failed_tasks:
            print(f"\n📂 FAILED TASKS:\n" + "\n".join([f"  • {task}" for task in failed_tasks]))

        if missing_climatologies:
            print(f"\n⚠️ MISSING CLIMATOLOGIES ({len(missing_climatologies)}):")
            print("  The following periods could not be calculated because their baseline files are missing:")
            print("\n".join([f"  • {task}" for task in missing_climatologies]))

        if all_corrupt_inputs:
            print(f"\n🚨 CORRUPT FILES ({len(all_corrupt_inputs)}):")
            for err_str in sorted(all_corrupt_inputs):
                if " (" in err_str:
                    file_path, error_msg = err_str.rsplit(" (", 1)
                    print(f"  • {os.path.basename(file_path)} ({error_msg}")
                else:
                    print(f"  • {os.path.basename(err_str)}")

        if all_manual_delete:
            print(f"\n🚨 REQUIRES MANUAL DELETION ({len(all_manual_delete)}):")
            print("  The following files are corrupted but locked by the OS. Delete them manually:")
            for f in all_manual_delete:
                print(f"  • {f}")

        print("="*60)

    finally:
        if logfile:
            print(f"\n🔴 ANOMALY PIPELINE ENDED: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
            sys.stdout.close()
            sys.stdout = original_stdout
