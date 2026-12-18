import os
import sys
import gc
import traceback
import warnings
import concurrent.futures
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
import geopandas as gpd
import rioxarray
from scipy.stats import skew, kurtosis

from utilities import bootstrap_environment
env = bootstrap_environment(verbose=False)

from utilities import (
    get_filepath, get_prod_files, file_parser, corrupt_file_detector,
    get_period_info, 
    generate_logfile_path, get_current_utc_timestamp, get_default_metadata,
    get_lut_metadata, get_source_metadata, get_reference_metadata,
    get_shapefile, get_subarea_geometries,
    get_default_product_dataset, is_log_product,read_nccsv
)

"""
Purpose:
    DATAEXTRACTION_UTILITIES is a collection of utility functions for extracting regional
    time-series statistics from gridded NetCDF files using shapefiles, bounding boxes,
    or full map domains, and writing ERDDAP-compatible NCCSV outputs.

Main Functions:
    - run_extraction_pipeline: Main orchestrator for extracting regional time-series statistics to ERDDAP NCCSV files.
    - build_data_extraction_map: Resolves output paths and builds a processing map evaluating file freshness and NRT replacement rules.
    - process_single_extraction: Clips a single gridded NetCDF file to target geometries and computes regional summary statistics.
    - resolve_subareas_and_years: Extracts available subareas and years from an extracted DataFrame, applying optional user filters.

Helper Functions:
    - DualLogger: Intercepts standard print statements and writes them to both the terminal and a persistent log file.

Copyright:
    Copyright (C) 2026, Department of Commerce, National Oceanic and Atmospheric Administration, National Marine Fisheries Service,
    Northeast Fisheries Science Center, Narragansett Laboratory.
    This software may be used, copied, or redistributed as long as it is not sold and this copyright notice is reproduced on each copy made.
    This routine is provided AS IS without any express or implied warranties whatsoever.

Author:
    This program was written on October 19, 2026 by Kimberly J. W. Hyde, Northeast Fisheries Science Center | NOAA Fisheries | U.S. Department of Commerce, 28 Tarzwell Dr, Narragansett, RI 02882

Modification History:
    Oct 19, 2026 - KJWH: Initial code written
                         Added clip_data
                         Added calculate_region_statistics
    Oct 21, 2026 - KJWH: Updates after testing
                         Added corrupt_file_detection
                         Now using shapefile functions
                         Added stat_type parameter
                         Updated output file name and directory
                         Changed timestamp to date
                         Added geometric stats
                         Added ability to work with subareas within a shapefile
                         Updated metadata
                         Now saving the file as a csv (nccsv) with metadata
    Oct 27, 2026 - KJWH: Added functionality to work with files that have multiple products (e.g. PSC and PP)
                         Completely overhauled variable resolution in process_single_extraction to dynamically loop through variable families, implementing case-insensitive exact matching and smart prefix-stripping for fallbacks.
                         Added logic to automatically strip input statistical suffixes (e.g., _mean, _median) from variable names before appending them to CSV column headers for cleaner formatting.
                         Fixed xarray and rioxarray object referencing errors by correctly applying CRS and spatial dimensions to the Dataset (ds) rather than a DataArray (da) prior to shapefile clipping.
                         Added a standard deviation check (> 1e-6) prior to calculating skewness and kurtosis to permanently suppress SciPy catastrophic cancellation precision warnings when clipping homogenous subareas.
                         Updated comprehensive docstrings outlining purpose, inputs, and returns for build_data_extraction_map, process_single_extraction, and run_extraction_pipeline.
    Nov 26, 2026 - KJWH: Now using read_nccsv when reading the existing files
                         Fixed input_mtime and added a 1e-3 second tolerance
                         Made existing-file read warnings unconditional
                         Added *END_METADATA* marker to the output file
                         Changed the output filenaming convention
    Dec 10, 2026 - KJWH: Added resolve_subareas_and_years to standardize subarea and year filtering for downstream plotting and analysis.
    Dec 14, 2026 - KJWH: Standardized module header (Copyright, Modification History, Main/Helper Functions),
                         completed resolve_subareas_and_years() docstring, added missing data_type parameters and Examples,
                         and organized section banners to match NOAA/NEFSC documentation style.
    Dec 15, 2026 - KJWH: Added an Annual Total Primary Productivity (PP) extraction example to run_extraction_pipeline().
"""


# --- LOGGING HELPER ---

class DualLogger:
    """Intercepts standard print statements and writes to both terminal and log file."""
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


# --- TASK MAPPING & SINGLE-FILE EXTRACTION ---

def build_data_extraction_map(prod, period, shapefile, map_subset=None, data_type="STATS",stat_type=None, dataset=None, dataset_version=None, 
                              output_dir=None, overwrite=False, verbose=False, **kwargs):
    """
    Purpose:
        Resolves the output directory, locates input files using `get_prod_files()`,
        and builds a processing map evaluating file freshness, normalized timestamps,
        and NRT-to-RAN replacement rules.

    Input Parameters:
        prod (str): Logical product name to process (e.g., 'SST', 'PSC', 'CHL', 'PP').
        period (str): Time period code for the target statistics (e.g., 'W', 'M').
        shapefile (str): Region name or shapefile stem used in the extracted CSV filename.
        map_subset (str, optional): Spatial region abbreviation (e.g., 'NES', 'NWA').
            Auto-resolved based on product if None. Default is None.
        data_type (str, optional): Input data type category (e.g., 'STATS', 'ANOMS', 'ANNUAL').
            Default is 'STATS'.
        stat_type (str, optional): Specific statistical suffix (e.g., 'mean', 'median').
            Auto-detected from filenames if None. Default is None.
        dataset (str, optional): Override for the dataset name (e.g., 'OCCCI', 'ACSPO'). Default is None.
        dataset_version (str, optional): Override for the dataset version. Default is None.
        output_dir (str, optional): Destination directory for output CSV files.
            Auto-resolved via `get_filepath()` if None. Default is None.
        overwrite (bool, optional): If True, flags all files for reprocessing regardless
            of existing modification times. Default is False.
        verbose (bool, optional): If True, prints detailed progress and routing updates. Default is False.
        **kwargs: Additional keyword arguments accepted for pipeline compatibility.

    Returns:
        tuple: (extraction_map, output_file, existing_df, target_var, stat_type) containing
            the processing dict, resolved output CSV path, existing DataFrame, target variable
            string, and resolved statistic type.
    """
    # Auto-resolve product-specific default map_subset
    if not map_subset:
        map_subset = 'NES' if 'PSC' in prod.upper() else 'NWA'

    # 1. Find Input Files
    if verbose: print(f"🔍 Searching for {period} {data_type} files for {dataset}:{prod} (Grid: {map_subset})")
    input_files = get_prod_files(prod, dataset=dataset, dataset_version=dataset_version, period=period, map_subset=map_subset, data_type=data_type, verbose=verbose)

    if not input_files:
        return {}, None, pd.DataFrame(), None, None

    # Auto-detect stat_type if not explicitly provided
    if not stat_type:
        first_file_upper = os.path.basename(input_files[0]).upper()
        if "STATS" in first_file_upper or "CLIM" in first_file_upper:
            stat_type = 'median'
        elif "ANOM" in first_file_upper or "ANOMS" in first_file_upper:
            # Route log-normal products to their specific log anomaly variable
            if is_log_product(prod):
                stat_type = 'anom_logdif'
                if verbose: print(f"  ℹ️ Log-normal product detected. Defaulting to '{stat_type}'.")
            else:
                stat_type = 'anom_dif'
        else:
            stat_type = ""  # Leave blank for raw daily grids
    target_var = f"{prod}_{stat_type}" if stat_type else prod
    if verbose: print(f"Using target_var: {target_var}")

    # 2. Parse inputs to extract the exact dataset and version from the physical files
    parsed_inputs = file_parser(input_files)
    first_meta = parsed_inputs[0]

    actual_dataset = first_meta.get('dataset', dataset or "UNKNOWN").upper()

    # 3. Resolve output directory
    if output_dir is None:
        output_dir = get_filepath(
            prod,
            data_type="EXTRACT",
            reference_file=input_files[0],
            region_name=shapefile,
            make_dir=True
        )

    # 4. Define Output File Name
    suffix = "EXTRACTED_DATA"
    out_name = f"{period}-{actual_dataset}-{prod}-{data_type}-{shapefile}-{suffix}.csv"
    output_file = os.path.join(output_dir, out_name)
    if verbose: print(f"Creating/updating {output_file}")

    # 5. Read Existing Data (Ignoring metadata header lines)
    existing_df = pd.DataFrame()
    if os.path.exists(output_file) and not overwrite:
        try:
            existing_df = read_nccsv(output_file, parse_dates=False, return_metadata=False)
        except Exception as e:
            print(f"  ⚠️ Could not read existing extraction file '{out_name}': {e}. Forcing full rebuild.")

    # 6. Build Extraction Map
    extraction_map = {}
    up_to_date_count = 0
    nrt_replace_count = 0

    for file_path, meta in zip(input_files, parsed_inputs):
        file_name = os.path.basename(file_path)
        current_mtime = os.path.getmtime(file_path)

        is_nrt = meta.get('processing_level') == 'NRT' or file_name.upper().endswith('-NRT.NC')
        raw_ts = meta.get('timestamp') or meta.get('start_date')
        timestamp = pd.to_datetime(raw_ts).strftime('%Y-%m-%d') if raw_ts else None

        needs_processing = True

        if not existing_df.empty and 'source_file' in existing_df.columns:
            match = existing_df[existing_df['source_file'] == file_name]

            if not match.empty:
                recorded_mtime = match.iloc[0].get('input_mtime', 0)

                # Compare modification times (1e-3s tolerance for filesystem rounding)
                if current_mtime <= recorded_mtime + 1e-3:
                    needs_processing = False
            else:
                # If it's a new RAN file, check if it replaces an old NRT file for the same timestamp
                if not is_nrt and 'Date' in existing_df.columns:
                    nrt_match = existing_df[(existing_df['Date'] == timestamp) & (existing_df['is_nrt'] == True)]
                    if not nrt_match.empty:
                        nrt_replace_count += 1

        if not needs_processing:
            up_to_date_count += 1

        extraction_map[file_path] = {
            "source_file": file_name,
            "full_path": os.path.abspath(file_path),
            "input_mtime": current_mtime,
            "is_nrt": is_nrt,
            "timestamp": timestamp,
            "needs_processing": needs_processing
        }

    needs_update_count = len(input_files) - up_to_date_count

    print("-" * 60)
    print(f"📊 EXTRACTION SUMMARY: {prod} | {target_var} | {period} | {shapefile}")
    print(f" Output directory: {output_dir}")
    print(f"📄 Target File: {os.path.basename(output_file)}")
    print(f"✅ Up-to-date:  {up_to_date_count}/{len(input_files)}")
    print(f"⏳ To process:  {needs_update_count} files")
    if nrt_replace_count > 0: print(f"🔄 NRT replaces: {nrt_replace_count}")
    print("-" * 60)

    return extraction_map, output_file, existing_df, target_var, stat_type


def process_single_extraction(file_path, target_var, shapefile=None, bbox=None, debug=False, **kwargs):
    """
    Purpose:
        Opens a single gridded NetCDF file, resolves target variables (including multi-variable
        families such as PSC and PP), clips the data to a specified shapefile or bounding box,
        calculates comprehensive regional statistics on valid pixels, and returns dictionary
        records for each subarea.

    Input Parameters:
        file_path (str): Full physical path to the NetCDF file to be processed.
        target_var (str or list): Specific variable name(s) or variable base name(s) to extract.
        shapefile (str, optional): Path to the shapefile used to clip the data. Default is None.
        bbox (tuple, optional): Bounding box (minx, miny, maxx, maxy) used to clip the data. Default is None.
        debug (bool, optional): If True, prints extensive troubleshooting information. Default is False.
        **kwargs: Additional keyword arguments including 'subareas' (list), 'subarea_column' (str),
            'merge_all' (bool), 'verbose' (bool), and 'data_type' (str).

    Returns:
        tuple: (records, corrupt_files) where `records` is a list of dicts containing
            calculated statistics per subarea/variable (or None on error), and `corrupt_files`
            is a list of strings identifying any files that failed due to HDF5 corruption.
    """
    ds = None

    subareas = kwargs.get('subareas', None)
    subarea_column = kwargs.get('subarea_column', None)
    merge_all = kwargs.get('merge_all', False)
    verbose = kwargs.get('verbose',False)
    data_type = kwargs.get('data_type', 'STATS')

    try:
        if debug: print(f"    📖 Extracting from {os.path.basename(file_path)}...")

        # 1. Open with xarray and resolve target variables
        ds = xr.open_dataset(file_path, engine='h5netcdf')

        target_vars = [target_var] if isinstance(target_var, str) else target_var

        actual_vars_to_extract = []
        for tv in target_vars:
            # Case-insensitive exact match check
            exact_match = [v for v in ds.data_vars if str(v).upper() == tv.upper()]
            if exact_match:
                actual_vars_to_extract.extend(exact_match)
            else:
                # Identify requested statistical suffix (e.g. '_mean')
                expected_suffix = ""
                stat_suffixes = ['_mean', '_median', '_max', '_min', '_std', '_sum', '_var', '_count', '_skew', '_kurt', '_anom_logdif', '_anom_ratio', '_anom_dif', '_anom']
                for suff in stat_suffixes:
                    if tv.endswith(suff):
                        expected_suffix = suff
                        break

                # Strip 'PSC_' prefix if present to match fraction variables cleanly
                base_search = tv.replace(expected_suffix, '').upper() if expected_suffix else tv.upper()
                if base_search.startswith('PSC_'):
                    base_search = base_search.replace('PSC_', '')

                # Match variables in the family that share the same statistical suffix
                for v in ds.data_vars:
                    v_str = str(v)

                    # Skip Per_m2 and Valid_Periods for ANNUAL data to avoid meaningless statistics
                    if 'ANNUAL' in data_type and ('Per_m2' in v_str or 'Valid_Periods' in v_str):
                        continue

                    is_match = base_search in v_str.upper()

                    if is_match:
                        if expected_suffix:
                            if v_str.endswith(expected_suffix):
                                actual_vars_to_extract.append(v_str)
                        else:
                            # For daily files (no stat suffix)
                            actual_vars_to_extract.append(v_str)

        if not actual_vars_to_extract:
            if verbose: print(f"  ⚠️ Warning: Target variables for {target_vars} not found. Skipping file.")
            return [], []

        # 2. Subset dataset while preserving pixel_area_km2 if present
        vars_to_keep = actual_vars_to_extract.copy()
        if 'pixel_area_km2' in ds.variables:
            vars_to_keep.append('pixel_area_km2')
        ds = ds[vars_to_keep]

        records = []

        # Helper to calculate regional stats and append a record
        def append_stats(clipped_ds, subarea_name, total_pixels):
            stats = {"subarea": subarea_name}

            if 'pixel_area_km2' in clipped_ds.variables:
                stats["Total_Area_km2"] = float(np.nansum(clipped_ds['pixel_area_km2'].values))

            for var_name in actual_vars_to_extract:
                flat_data = clipped_ds[var_name].values.flatten()
                valid_pixels = flat_data[~np.isnan(flat_data)]
                n_valid = valid_pixels.size

                # Clean variable name for CSV header
                clean_var = str(var_name)
                stat_suffixes = ['_mean', '_median', '_max', '_min', '_std', '_sum', '_var', '_count', '_skew', '_kurt', '_anom_logdif', '_anom_ratio', '_anom_dif', '_anom']
                for stat_suffix in stat_suffixes:
                    if clean_var.endswith(stat_suffix):
                        clean_var = clean_var.replace(stat_suffix, '')
                        break

                prefix = f"{clean_var}_"

                if n_valid == 0:
                    stats.update({
                        f"{prefix}N": 0,
                        f"{prefix}Percent_Valid": 0.0,
                    })

                    if data_type == 'ANNUAL':
                        stats.update({f"{prefix}Sum": np.nan})

                    stats.update({
                        f"{prefix}Min": np.nan, f"{prefix}Max": np.nan,
                        f"{prefix}Mean": np.nan, f"{prefix}Median": np.nan,
                        f"{prefix}Stdev": np.nan, f"{prefix}CV": np.nan,
                    })

                    if data_type != 'ANNUAL':
                        stats.update({
                            f"{prefix}Geom_Mean": np.nan, f"{prefix}Geom_Stdev": np.nan,
                            f"{prefix}Skewness": np.nan, f"{prefix}Kurtosis": np.nan
                        })
                        if str(var_name).endswith('_anom_logdif'):
                            stats.update({f"{prefix}True_Ratio": np.nan, f"{prefix}Percent_Normal": np.nan})

                else:
                    mean_val = np.mean(valid_pixels)
                    stdev_val = np.std(valid_pixels)

                    stats.update({
                        f"{prefix}N": n_valid,
                        f"{prefix}Percent_Valid": (n_valid / total_pixels) * 100 if total_pixels > 0 else 0.0,
                    })

                    if data_type == 'ANNUAL':
                        stats.update({f"{prefix}Sum": float(np.sum(valid_pixels))})

                    stats.update({
                        f"{prefix}Min": np.min(valid_pixels),
                        f"{prefix}Max": np.max(valid_pixels),
                        f"{prefix}Mean": mean_val,
                        f"{prefix}Median": np.median(valid_pixels),
                        f"{prefix}Stdev": stdev_val,
                        f"{prefix}CV": (stdev_val / mean_val) * 100 if mean_val != 0 else np.nan,
                    })

                    if data_type != 'ANNUAL':
                        pos_pixels = valid_pixels[valid_pixels > 0]
                        if pos_pixels.size > 0:
                            log_pos = np.log(pos_pixels)
                            geom_mean, geom_stdev = np.exp(np.mean(log_pos)), np.exp(np.std(log_pos))
                        else:
                            geom_mean, geom_stdev = np.nan, np.nan

                        stats.update({
                            f"{prefix}Geom_Mean": geom_mean,
                            f"{prefix}Geom_Stdev": geom_stdev,
                            f"{prefix}Skewness": float(skew(valid_pixels)) if stdev_val > 1e-6 else np.nan,
                            f"{prefix}Kurtosis": float(kurtosis(valid_pixels)) if stdev_val > 1e-6 else np.nan
                        })

                        if str(var_name).endswith('_anom_logdif'):
                            true_ratio = 10 ** mean_val
                            stats.update({f"{prefix}True_Ratio": true_ratio, f"{prefix}Percent_Normal": true_ratio * 100})

            records.append(stats)

        # 3. Configure CRS, spatial dimensions, and interior pixel-count mask
        if not ds.rio.crs:
            ds = ds.rio.write_crs("EPSG:4326")
        if 'lon' in ds.coords and 'lat' in ds.coords:
            ds = ds.rio.set_spatial_dims(x_dim="lon", y_dim="lat")

        template_var = list(ds.data_vars)[0]
        domain_mask = xr.DataArray(np.ones(ds[template_var].shape), coords=ds[template_var].coords, dims=ds[template_var].dims)
        domain_mask = domain_mask.rio.write_crs(ds.rio.crs)
        if 'lon' in domain_mask.coords and 'lat' in domain_mask.coords:
            domain_mask = domain_mask.rio.set_spatial_dims(x_dim="lon", y_dim="lat")

        # 4. Clip dataset and compute statistics per target zone
        if bbox is not None:
            minx, miny, maxx, maxy = bbox
            clipped = ds.rio.clip_box(minx=minx, miny=miny, maxx=maxx, maxy=maxy, crs="EPSG:4326")
            total_pixels = clipped[template_var].size
            append_stats(clipped, "BBOX", total_pixels)

        elif shapefile is not None:
            subarea_geoms = get_subarea_geometries(shapefile, subarea_column=subarea_column, subareas=subareas, target_crs=ds.rio.crs, merge_all=merge_all, verbose=verbose)

            for sa_name, geom in subarea_geoms.items():
                clipped = ds.rio.clip([geom], ds.rio.crs, drop=True, all_touched=False)
                clipped_mask = domain_mask.rio.clip([geom], ds.rio.crs, drop=True, all_touched=False)
                total_pixels = int(clipped_mask.notnull().sum().item())

                append_stats(clipped, sa_name, total_pixels)

        else:
            # Fallback: Use the entire map_subset domain
            total_pixels = ds[template_var].size
            append_stats(ds, "ALL", total_pixels)

        return records, []

    except Exception as e:
        if debug: print(f"❌ ERROR extracting {os.path.basename(file_path)}: {e}")
        corrupt_files = []
        error_str = str(e).lower()
        if "synchronously read data" in error_str or "filter returned failure" in error_str or "hdf" in error_str:
            corrupt_files.append(f"{file_path} (HDF5 Data Chunk/Filter Read Failure)")
        else:
            bad_files_info = corrupt_file_detector([file_path])
            if bad_files_info:
                for p, err in bad_files_info:
                    corrupt_files.append(f"{p} ({err})")

        return None, corrupt_files
    finally:
        if ds is not None: ds.close()
        gc.collect()


# --- PIPELINE ORCHESTRATION & FILTERING ---

def run_extraction_pipeline(prods=None, periods=None, shapefile=None, bbox=None, stat_type=None, data_type=None, **kwargs):
    """
    Purpose:
        Main orchestrator for extracting time-series regional statistics from gridded
        NetCDF files into ERDDAP-compatible NCCSV files. Supports dynamic defaults,
        incremental updates, NRT replacement, and sequential or parallel execution.

    Input Parameters:
        prods (str or list of str, optional): Single product name or list of product names
            (e.g., 'SST', ['CHL', 'PSC', 'PP']). Inferred from `dataset` if None. Default is None.
        periods (str or list of str, optional): Period code(s) to process (e.g., 'W', ['W', 'M']).
            Defaults to ['A'] for ANNUAL data or ['W', 'M'] otherwise. Default is None.
        shapefile (str, optional): Region name or path to a shapefile used for clipping. Default is None.
        bbox (tuple, optional): Bounding box (minx, miny, maxx, maxy) for rectangular extraction. Default is None.
        stat_type (str, optional): Specific statistical suffix to target (e.g., 'mean', 'median'). Default is None.
        data_type (str or list of str, optional): Data type(s) to extract (e.g., 'STATS', 'ANOMS', 'ANNUAL').
            Defaults to ['STATS']. Default is None.
        **kwargs: Additional configuration options including 'dataset', 'map_subset', 'logfile',
            'verbose', 'debug', 'delete_corrupt', 'overwrite', and 'parallel_runs'.

    Returns:
        None: Extracted time-series outputs are written directly to disk as NCCSV files.

    Examples:
        # 1. Extract weekly and monthly CHL statistics for Northeast US EPUs using 4 workers
        run_extraction_pipeline(
            prods="CHL", periods=["W", "M"], shapefile="NES_EPU_NOESTUARIES",
            dataset="OCCCI", parallel_runs=4, logfile="auto", verbose=True)
        # 2. Extract annual total sum Primary Productivity (PP) for Northeast US EPUs
        # (automatically targets *_Annual_Total variables and computes regional Sum & Total_Area_km2)
        run_extraction_pipeline(
            prods="PP", periods="A", data_type="ANNUAL", shapefile="NES_EPU_NOESTUARIES",
            dataset="OCCCI", map_subset="NWA", parallel_runs=4, logfile="auto", verbose=True)
    """
    # 1. Extract global dataset and normalize product, period, and data_type arguments
    dataset = kwargs.pop('dataset', None)
    map_subset = kwargs.pop('map_subset', 'NWA')

    if not data_type:
        data_type = ['STATS']
    elif isinstance(data_type, str):
        data_type = [data_type.upper().strip()]
    else:
        data_type = [d.upper().strip() for d in data_type]

    if not prods:
        if dataset:
            from dataset_utilities import get_default_dataset_product
            prods = [get_default_dataset_product(dataset.upper())]
        else:
            raise ValueError("Must provide either 'prods' or 'dataset' to infer defaults.")

    if isinstance(prods, str): prods = [prods.upper().strip()]

    if not periods:
        if 'ANNUAL' in data_type:
            periods = ['A']
        else:
            periods = ['W', 'M']
    elif isinstance(periods, str):
        periods = [periods]

    # 2. Resolve region name and dynamic shapefile path
    if shapefile:
        resolved_shapefile = get_shapefile(shapefile, verbose=kwargs.get('verbose', False))
        if not resolved_shapefile:
            raise FileNotFoundError(f"❌ Could not resolve shapefile: {shapefile}")
        shapefile = resolved_shapefile
        region_name = Path(shapefile).stem
        extraction_type = "shapefile"
    elif bbox:
        region_name = kwargs.get('region_name', "BBOX")
        extraction_type = "bounding box"
    else:
        if map_subset == "GLOBAL":
            raise ValueError("❌ Refusing to extract full GLOBAL domain statistics. Please provide a shapefile, bbox, or a specific map_subset.")
        region_name = map_subset
        extraction_type = f"full {map_subset} domain"

    # 3. Configure optional logfile
    logfile = kwargs.pop('logfile', None)
    if logfile in ["auto", True]:
        logfile = generate_logfile_path("extract", prods=prods, dataset=dataset, env_dict=env)

    original_stdout = sys.stdout

    if logfile:
        os.makedirs(os.path.dirname(logfile), exist_ok=True)
        sys.stdout = DualLogger(logfile)
        print("\n" + "="*80)
        print(f"🟢 DATA EXTRACTION PIPELINE RUN STARTED: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"📄 Logging to: {logfile}")
        print("="*80)

    try:
        verbose = kwargs.pop('verbose', False)
        debug   = kwargs.get('debug', False)
        delete_corrupt = kwargs.get('delete_corrupt', False)
        should_log = verbose or bool(logfile)

        if not debug:
            warnings.filterwarnings('ignore', category=RuntimeWarning)
            np.seterr(all='ignore')

        parallel_runs = kwargs.pop('parallel_runs', 1)

        global_successful = 0
        global_failed = 0
        all_corrupt_inputs = set()
        updated_output_files = set()

        for prod in prods:
            # 4. Dynamic dataset resolution per product
            target_var = f"{prod}_{stat_type}"
            current_dataset = dataset
            if not current_dataset:
                try:
                    current_dataset = get_default_product_dataset(prod)
                except KeyError:
                    if should_log: print(f"\n⚠️ No default dataset found for product '{prod}'. Skipping.")
                    continue

            for period in periods:
                for dt in data_type:
                    search_dt = "ANOMS" if dt in ["ANOM", "ANOMALY", "ANOMALIES"] else dt

                    if should_log: print(f"\n🚀 Starting {search_dt} extraction for {prod} (Dataset: {current_dataset}) | Period: {period}")

                    try:
                        p_info = get_period_info(period)
                        p_code = period
                        p_desc = p_info.get('description', f"{period} period")
                    except:
                        p_code = period
                        p_desc = f"{period} period"

                    extraction_map, output_file, existing_df, target_var, resolved_stat_type = build_data_extraction_map(
                        prod, period, region_name, dataset=current_dataset, map_subset=map_subset, verbose=verbose, stat_type=stat_type, data_type=search_dt, **kwargs
                    )

                    tasks_to_run = {k: v for k, v in extraction_map.items() if v['needs_processing']}
                    if not tasks_to_run:
                        continue

                    new_records = []
                    successful, failed = 0, 0
                    completed_tasks = 0

                    # --- PARALLEL EXTRACTION ---
                    if parallel_runs > 1:
                        if should_log: print(f"  ⚡ Launching {len(tasks_to_run)} extractions across {parallel_runs} workers...")
                        with concurrent.futures.ProcessPoolExecutor(max_workers=parallel_runs) as executor:
                            future_to_file = {
                                executor.submit(process_single_extraction, file_path, target_var, shapefile, bbox, data_type=search_dt, verbose=verbose, **kwargs): file_path
                                for file_path in tasks_to_run.keys()
                            }

                            for future in concurrent.futures.as_completed(future_to_file):
                                file_path = future_to_file[future]
                                info = tasks_to_run[file_path]
                                completed_tasks += 1
                                if should_log: print(f"    [{completed_tasks}/{len(tasks_to_run)}] Finished: {info['source_file']}")
                                try:
                                    stats, corrupt_files = future.result()
                                    if corrupt_files: all_corrupt_inputs.update(corrupt_files)

                                    if stats:
                                        for single_stats in stats:
                                            record = {
                                                "Date": info['timestamp'],
                                                "period_code": p_code,
                                                "period_descrption": p_desc,
                                                "source_file": info['source_file'],
                                                "input_mtime": info['input_mtime'],
                                                "is_nrt": info['is_nrt'],
                                                **single_stats
                                            }
                                            new_records.append(record)
                                        successful += 1
                                    else:
                                        failed += 1
                                except Exception as e:
                                    failed += 1
                                    if should_log: print(f"❌ [Parallel] Exception on {info['source_file']}: {e}")

                    # --- SEQUENTIAL EXTRACTION ---
                    else:
                        for file_path, info in tasks_to_run.items():
                            completed_tasks += 1
                            if should_log: print(f"    [{completed_tasks}/{len(tasks_to_run)}] Processing: {info['source_file']}")
                            stats, corrupt_files = process_single_extraction(file_path, target_var, shapefile, bbox, data_type=search_dt, verbose=verbose, **kwargs)
                            if corrupt_files: all_corrupt_inputs.update(corrupt_files)

                            if stats:
                                for single_stats in stats:
                                    record = {
                                        "Date": info['timestamp'],
                                        "period_code": p_code,
                                        "period_descrption": p_desc,
                                        "source_file": info['source_file'],
                                        "input_mtime": info['input_mtime'],
                                        "is_nrt": info['is_nrt'],
                                        **single_stats
                                    }
                                    new_records.append(record)
                                successful += 1
                            else:
                                failed += 1

                    global_successful += successful
                    global_failed += failed

                    # --- SEQUENTIAL WRITE / MERGE ---
                    if new_records:
                        if should_log: print(f"  💾 Merging {len(new_records)} new records into master dataset...")
                        new_df = pd.DataFrame(new_records)

                        if not existing_df.empty:
                            # Drop obsolete files (updated RANs replacing NRTs, or replaced source files)
                            updated_files = set(new_df['source_file'])
                            updated_timestamps = set(new_df['Date'].dropna())

                            existing_df = existing_df[
                                ~existing_df['source_file'].isin(updated_files) &
                                ~((existing_df['is_nrt'] == True) & (existing_df['Date'].isin(updated_timestamps)))
                            ]
                            combined_df = pd.concat([existing_df, new_df], ignore_index=True)
                        else:
                            combined_df = new_df

                        # Sort chronologically (and by subarea if present)
                        if 'Date' in combined_df.columns:
                            combined_df['Date'] = pd.to_datetime(combined_df['Date'], errors='coerce')
                            sort_cols = ['Date', 'subarea'] if 'subarea' in combined_df.columns else ['Date']
                            combined_df = combined_df.sort_values(by=sort_cols).reset_index(drop=True)

                            # Format Date explicitly for ERDDAP
                            combined_df['Date'] = combined_df['Date'].dt.strftime('%Y-%m-%d')

                        # Assemble global metadata
                        attrs = get_default_metadata(sheet="General") | get_lut_metadata(add_program="Ecosystem Dynamics and Assessment Branch")
                        stat_label = f" ({resolved_stat_type})" if resolved_stat_type else ""
                        attrs['title'] = f"Extracted data for {prod} {stat_label} - {region_name}"
                        attrs['product'] = prod
                        if resolved_stat_type:attrs['statistic_type'] = resolved_stat_type
                        attrs['region'] = region_name
                        attrs['Conventions'] = "COARDS, CF-1.6, ACDD-1.3, NCCSV-1.2"
                        attrs['history'] = f"{get_current_utc_timestamp()} Extracted regional time-series using {extraction_type}."

                        if 'Date' in combined_df.columns:
                            dates = pd.to_datetime(combined_df['Date'])
                            attrs['time_coverage_start'] = dates.min().strftime('%Y-%m-%dT%H:%M:%SZ')
                            attrs['time_coverage_end'] = dates.max().strftime('%Y-%m-%dT%H:%M:%SZ')

                        if shapefile:
                            attrs['shapefile_source'] = str(os.path.basename(shapefile))
                        if 'subarea' in combined_df.columns:
                            attrs['subareas_included'] = ", ".join(combined_df['subarea'].dropna().unique().astype(str))

                        try:
                            attrs = attrs | get_source_metadata(current_dataset, source_prefix="source")
                            attrs['references'] = get_reference_metadata(prod, refs_only=True)
                        except: pass

                        # Write ERDDAP NCCSV format
                        with open(output_file, 'w', encoding='utf-8') as f:
                            # 1. Write *GLOBAL* attributes
                            for k, v in attrs.items():
                                clean_v = str(v).replace('"', '""').replace('\n', ' | ')
                                f.write(f'*GLOBAL*,{k},"{clean_v}"\n')

                            # 2. Write Variable attributes
                            f.write('Date,*DATA_TYPE*,String\n')
                            f.write('Date,standard_name,time\n')
                            f.write('period_code,*DATA_TYPE*,String\n')
                            f.write('period_desc,*DATA_TYPE*,String\n')

                            if 'subarea' in combined_df.columns:
                                f.write('subarea,*DATA_TYPE*,String\n')

                            if 'ANNUAL' in data_type:
                                target_suffixes = ['_N', '_Percent_Valid', '_Sum', '_Min', '_Max', '_Mean', '_Median','Total_Area_km2']
                            else:
                                target_suffixes = ['_N', '_Percent_Valid', '_Sum', '_Min', '_Max', '_Mean', '_Median', '_Stdev', '_CV', '_Geom_Mean', '_Geom_Stdev', '_Skewness', '_Kurtosis', '_True_Ratio', '_Percent_Normal']

                            for col in combined_df.columns:
                                if any(col.endswith(suffix) for suffix in target_suffixes):
                                    f.write(f'{col},*DATA_TYPE*,Float\n')

                            f.write('*END_METADATA*\n')

                        combined_df.to_csv(output_file, mode='a', index=False)

                        if should_log: print(f"  ✅ Saved/Updated: {os.path.basename(output_file)}")
                        updated_output_files.add(os.path.basename(output_file))

        # --- FINAL SUMMARY REPORT ---
        print("\n" + "="*60)
        print("🏁 DATA EXTRACTION FINISHED SUMMARY")
        print("="*60)
        print(f"✅ Extracted Records: {global_successful}")
        print(f"❌ Failed Files:      {global_failed}")

        if updated_output_files:
            print(f"\n💾 FILES SAVED/UPDATED ({len(updated_output_files)}):")
            for f in sorted(updated_output_files):
                print(f"  • {f}")

        if all_corrupt_inputs:
            print(f"\n🚨 CORRUPT SOURCE FILES ({len(all_corrupt_inputs)}):")
            for err_str in sorted(all_corrupt_inputs):
                if " (" in err_str:
                    file_path, error_msg = err_str.rsplit(" (", 1)
                    print(f"  • {os.path.basename(file_path)} ({error_msg}")

                    if delete_corrupt:
                        try:
                            os.remove(file_path)
                            print(f"    🗑️ -> DELETED")
                        except Exception as e:
                            print(f"    ⚠️ -> Failed to delete: {e}")
                else:
                    print(f"  • {os.path.basename(err_str)}")
        print("="*60)

    except Exception as e:
        print("\n" + "="*80)
        print(f"❌ CRITICAL PIPELINE ERROR: {e}")
        if debug: traceback.print_exc()

    finally:
        if logfile and logfile not in ["auto", True]:
            print(f"\n🔴 PIPELINE RUN ENDED: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
            print("="*80 + "\n")
            sys.stdout.close()
            sys.stdout = original_stdout


def resolve_subareas_and_years(df, subareas=None, years=None, date_col="Date"):
    """
    Purpose:
        Extracts the sorted list of available subareas and years from an extracted
        time-series DataFrame, applying optional user-specified filters and warning
        if any requested items are missing.

    Input Parameters:
        df (pd.DataFrame): Extracted time-series DataFrame containing 'subarea' and `date_col`.
        subareas (str, list of str, or None, optional): Subarea name(s) to keep.
            If None, returns all available subareas. Default is None.
        years (int, list of int, or None, optional): Year(s) to keep.
            If None, returns all available years. Default is None.
        date_col (str, optional): Name of the date column in `df`. Default is 'Date'.

    Returns:
        tuple: (target_subareas, target_years) where `target_subareas` is a list of
            matched subarea strings and `target_years` is a list of matched integer years.

    Examples:
        # Filter to GB and GOM for 2024-2025
        subareas, years = resolve_subareas_and_years(df, subareas=["GB", "GOM"], years=[2024, 2025])
    """
    # 1. Resolve target subareas
    available_subareas = sorted(df["subarea"].dropna().unique())
    if subareas is None:
        target_subareas = available_subareas
    else:
        req = [subareas] if isinstance(subareas, str) else list(subareas)
        target_subareas = [sa for sa in req if sa in available_subareas]
        missing_sa = set(req) - set(target_subareas)
        if missing_sa:
            print(f"  ⚠️ Requested subarea(s) not found in data: {sorted(missing_sa)}")

    # 2. Resolve target years
    dates = pd.to_datetime(df[date_col])
    available_years = sorted(dates.dt.year.dropna().astype(int).unique())
    if years is None:
        target_years = available_years
    else:
        req_yrs = [years] if isinstance(years, int) else list(years)
        target_years = [int(y) for y in req_yrs if int(y) in available_years]
        missing_yrs = set(int(y) for y in req_yrs) - set(target_years)
        if missing_yrs:
            print(f"  ⚠️ Requested year(s) not found in data: {sorted(missing_yrs)}")

    return target_subareas, target_years

