import os
import glob
import xarray as xr
import pandas as pd
import traceback
import gc
import sys
from datetime import datetime
import concurrent.futures
import subprocess
import fnmatch
from datetime import datetime, date

from utilities import bootstrap_environment
env = bootstrap_environment(verbose=False)
from utilities import (
    subset_dataset, get_filepath,
    get_dataset_products, parse_dataset_info, get_prod_files, get_source_file_dates,
    get_default_metadata, get_lut_metadata, get_geospatial_metadata, get_temporal_metadata, build_product_attributes, 
    get_summary_metadata, get_reference_metadata, get_source_metadata, get_current_utc_timestamp,
    generate_logfile_path, corrupt_file_detector
)

"""
Purpose:
    GLOBCOLOUR_UTILITIES downloads and prepares raw GlobColour daily NetCDF files for
    downstream analysis. The primary objectives are to fetch daily mapped (L3m) or
    binned (L3b) files from the Hermes/ACRI-ST FTPS server, append a missing time
    dimension, subset the global spatial grid to a predefined regional map (e.g.,
    Northwest Atlantic - NWA), standardize file nomenclature, and inject comprehensive
    CF-compliant metadata.

Main Functions:
    - run_globcolour_dataset: Orchestrates the optional download and preprocessing pipeline across all products within the dataset.
    - download_globcolour: Downloads daily GlobColour L3m (mapped) or L3b (binned) NetCDF files via curl over Explicit FTPS.

Helper Functions:
    - DualLogger: Mirrors stdout to both the terminal and a persistent log file simultaneously.
    - build_globcolour_map: Scans input directories and determines which files require processing based on modification times.
    - preprocess_globcolour: Performs the core xarray operations (time dimension addition, subsetting, metadata injection) and saves the output.

References:
    GlobColour Product Documentation (http://www.globcolour.info)

Copyright:
    Copyright (C) 2026, Department of Commerce, National Oceanic and Atmospheric Administration, National Marine Fisheries Service,
    Northeast Fisheries Science Center, Narragansett Laboratory.
    This software may be used, copied, or redistributed as long as it is not sold and this copyright notice is reproduced on each copy made.
    This routine is provided AS IS without any express or implied warranties whatsoever.

Author:
    This program was written on August 19, 2026 by Kimberly J. W. Hyde, Northeast Fisheries Science Center | NOAA Fisheries | U.S. Department of Commerce, 28 Tarzwell Dr, Narragansett, RI 02882

Modification History:
    Aug 19, 2026 - KJWH: Initial code written for GlobColour preprocessing and subsetting workflow.
    Oct 20, 2026 - KJWH: Added parallel processing functionality by integrating concurrent.futures.ProcessPoolExecutor into run_globcolour_dataset.
                         Intercepted the logfile parameter in run_globcolour_dataset to automatically route through generate_logfile_path(), cleanly formatting the filename with timestamps.
                         Replaced the custom LoggerWriter with the universal DualLogger class to safely mirror outputs to the terminal and log files.
                         Implemented the should_log = verbose or bool(logfile) logic to ensure that top-level pipeline progress is tracked in the logfile.
    Oct 21, 2026 - KJWH: Renamed subset_map to map_subset across all functions to match the naming conventions used in other utility scripts.
                         Corrected a bug where map_subset and dataset_info were flipped in the executor.submit positional arguments, which was previously passing a dictionary to the subsetter and causing a crash.
                         Fixed the unhashable type: 'dict' crash triggered by xarray.to_netcdf(). Added a sanitize_for_netcdf() function that scrubs both .attrs and .encoding dictionaries, safely converting nested dictionaries or lists into strings.
                         Forced h5netcdf engine in all .to_netcdf() calls.
    Dec 07, 2026 - KJWH: Added download_globcolour() to download both mapped (L3m) and binned (L3b) files via curl over Explicit FTPS using get_filepath() for local directory resolution.
    Dec 08, 2026 - KJWH: Integrated download_globcolour() into run_globcolour_dataset() with combined download/preprocessing summary reporting.
                         Added logic to skip mapped preprocessing steps when binned (L3b) data is requested.
                         Standardized module and function docstrings (Purpose, Input Parameters, Returns).
    Dec 14, 2026 - KJWH: Standardized module header, fixed Returns: formatting and parameter order in preprocess_globcolour(),
                         and added Examples sections to match NOAA/NEFSC documentation style.
    Dec 16, 2026 - KJWH: Initialized skip_preprocessing = False before the optional download block in run_globcolour_dataset()
                         to prevent UnboundLocalError when --no_download or mapped (L3m) downloads are used, and re-raised
                         pipeline exceptions so parent orchestration scripts detect failures.
"""


# --- LOGGING HELPER ---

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


# --- DOWNLOAD & FILE MAPPING ---

def download_globcolour(years=None, daterange=None, prods=None, methods=None,
                        get_mapped=False, version="4.2.1", recent=False, reverse_years=False,
                        limit_rate=None, check_files=False, overwrite=False, 
                        ftp_user=None,   ftp_password=None, use_netrc=True, 
                        logfile=None, verbose=True, debug=False, dry_run=False,
):
    """
    Purpose:
        Downloads daily GlobColour NetCDF files from the Hermes/ACRI-ST FTPS server
        using curl (Explicit FTPS with EPSV / --ftp-skip-pasv-ip), resolving local
        target directories via `get_filepath()`.

    Input Parameters:
        years (int, str, or list, optional): Year(s) to download. Defaults to 1997 through the current year.
        daterange (tuple or list of str, optional): Two-element (start_date, end_date) in 'YYYYMMDD' or 'YYYY-MM-DD' format. Default is None.
        prods (str or list of str, optional): Product(s) to download (e.g., 'CHL1'/'CHL', 'PAR', 'POC', 'PIC'). Defaults to ['CHL1', 'PAR', 'POC', 'PIC'].
        methods (str, list, or dict, optional): Merging method(s) per product. Defaults to CHL1->GSM and PAR/PIC/POC->AV.
        get_mapped (bool, optional): If True, downloads L3m files into GLOBAL_4KM_DAILY_RAN; if False, downloads L3b files into BINNED_4KM_DAILY_RAN. Default is False.
        version (str, optional): GlobColour product version string. Default is '4.2.1'.
        recent (bool, optional): If True, restricts downloads to the previous year and current year. Default is False.
        reverse_years (bool, optional): If True, iterates through years in reverse chronological order. Default is False.
        limit_rate (bool or str, optional): If True, caps curl speed at '500k'; or pass a curl rate string (e.g., '1M'). Default is None.
        check_files (bool, optional): If True, counts existing local files without contacting the remote server. Default is False.
        overwrite (bool, optional): If True, re-downloads files even if they already exist locally. Default is False.
        ftp_user (str, optional): FTP username. Falls back to GLOBCOLOUR_FTP_USER env var or ~/.netrc. Default is None.
        ftp_password (str, optional): FTP password. Falls back to GLOBCOLOUR_FTP_PASS env var or ~/.netrc. Default is None.
        use_netrc (bool, optional): If True and no credentials are provided, passes --netrc to curl. Default is True.
        logfile (str or bool, optional): Path to log file, or True/'auto' to autogenerate via `generate_logfile_path()`. Default is None.
        verbose (bool, optional): If True, prints download progress and summaries. Default is True.
        debug (bool, optional): If True, prints curl commands, listing warnings, and tracebacks. Default is False.
        dry_run (bool, optional): If True, lists matching remote files without creating directories or downloading. Default is False.

    Returns:
        dict: Summary counts with keys 'downloaded' (int), 'skipped' (int), and 'failed' (int).

    Examples:
        # Download recent mapped CHL and PAR files with rate limiting
        download_globcolour(prods=["CHL", "PAR"], get_mapped=True, recent=True, limit_rate="500k")
    """
    # --- LOGGING SETUP ---
    original_stdout = sys.stdout
    if logfile in ["auto", True]:
        logfile = generate_logfile_path("globcolour_download", dataset="GLOBCOLOUR", env_dict=env)

    should_log = verbose or bool(logfile)
    if logfile:
        os.makedirs(os.path.dirname(logfile), exist_ok=True)
        sys.stdout = DualLogger(logfile)
        print("\n" + "=" * 80)
        print(f"🟢 GLOBCOLOUR DOWNLOAD STARTED: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"📄 Logging to: {logfile}")
        print("=" * 80)

    total_downloaded = 0
    total_skipped = 0
    total_failed = 0
    try:
        # --- VERSION & REMOTE BASE URL ---
        if not isinstance(version, str):
            raise TypeError("version input must be a string")
        clean_version = version.replace("VERSION_", "")
        ftp_bases = {
            "4.2.1": "ftp://ftp.hermes.acri.fr/globcolour_catalog/GLOB/merged/day/",
        }
        if clean_version not in ftp_bases:
            raise ValueError(f"Unsupported GlobColour version: {clean_version}")
        sftp_base = ftp_bases[clean_version]

        # --- AUTH SETUP ---
        ftp_user = ftp_user or os.environ.get("GLOBCOLOUR_FTP_USER")
        ftp_password = ftp_password or os.environ.get("GLOBCOLOUR_FTP_PASS")

        if ftp_user and ftp_password:
            curl_auth = ["-u", f"{ftp_user}:{ftp_password}"]
        elif use_netrc:
            curl_auth = ["--netrc"]
        else:
            raise ValueError("Provide ftp_user/ftp_password, set GLOBCOLOUR_FTP_USER/PASS, or enable use_netrc=True.")

        # --- RATE LIMIT ---
        curl_limit = []
        if limit_rate is True:
            curl_limit = ["--limit-rate", "500k"]
        elif isinstance(limit_rate, str) and limit_rate.strip():
            curl_limit = ["--limit-rate", limit_rate.strip()]

        # --- PRODUCTS, LOCAL NAME MAPPING, & DEFAULT METHODS ---
        default_methods = {
            "CHL1": ["GSM"],
            "PAR": ["AV"],
            "PIC": ["AV"],
            "POC": ["AV"],
        }
        # Map remote GlobColour product codes to local product_defaults() names
        remote_to_local_prod = {
            "CHL1": "CHL",
        }

        if prods is None:
            prods = ["CHL1", "PAR", "POC", "PIC"]
        elif isinstance(prods, str):
            prods = [prods.upper().strip()]
        else:
            prods = [p.upper().strip() for p in prods]

        # Allow users to pass either 'CHL' or 'CHL1'
        prods = ["CHL1" if p == "CHL" else p for p in prods]

        # --- DATE RANGE CALCULATION (CLAMPED TO 1997-09-04 -> TODAY) ---
        sensor_start = pd.Timestamp("1997-09-04")
        sensor_end = pd.Timestamp(date.today())

        if daterange is not None:
            start_dt = pd.to_datetime(daterange[0])
            end_dt = pd.to_datetime(daterange[1])
        else:
            current_yr = date.today().year
            if recent:
                yr_list = [current_yr - 1, current_yr]
            elif years is None:
                yr_list = list(range(1997, current_yr + 1))
            elif isinstance(years, (int, str)):
                yr_list = [int(years)]
            else:
                yr_list = [int(y) for y in years]

            start_dt = pd.Timestamp(f"{min(yr_list)}-01-01")
            end_dt = pd.Timestamp(f"{max(yr_list)}-12-31")

        start_dt = max(start_dt, sensor_start)
        end_dt = min(end_dt, sensor_end)

        all_dates = pd.date_range(start=start_dt, end=end_dt, freq="D")
        unique_years = sorted(all_dates.year.unique().tolist(), reverse=reverse_years)

        l3_prefix = "L3m" if get_mapped else "L3b"
        target_subset = "GLOBAL" if get_mapped else "BINNED"

        total_downloaded = 0
        total_skipped = 0
        total_failed = 0

        for idx, aprod in enumerate(prods):
            # Resolve method(s) for this product
            if methods is None:
                if aprod not in default_methods:
                    raise ValueError(f'Method for product "{aprod}" not found. Pass it via methods=.')
                amethods = default_methods[aprod]
            elif isinstance(methods, dict):
                m_val = methods.get(aprod, default_methods.get(aprod))
                amethods = [m_val] if isinstance(m_val, str) else list(m_val)
            elif isinstance(methods, str):
                amethods = [methods.upper().strip()]
            else:
                m_val = methods[idx] if idx < len(methods) else methods[0]
                amethods = [m_val] if isinstance(m_val, str) else list(m_val)

            local_prod = remote_to_local_prod.get(aprod, aprod)

            for meth in amethods:
                out_dir = get_filepath(
                    local_prod,
                    dataset="GLOBCOLOUR",
                    data_type="SOURCE",
                    map_subset=target_subset,
                    make_dir=not dry_run,
                    verbose=debug,
                    debug=debug,
                )

                for yr in unique_years:
                    yr_str = str(yr)
                    yr_dates = all_dates[all_dates.year == yr]

                    local_pattern = os.path.join(out_dir, f"{l3_prefix}*{yr_str}*{meth}*{aprod}*_DAY_00.nc")
                    before_count = len(glob.glob(local_pattern))
                    if should_log:
                        print(f"\n📂 [{aprod} | {meth} | {yr_str}] Found {before_count} local files in {out_dir}")

                    if check_files:
                        continue

                    file_glob = f"{l3_prefix}*GLOB_4_{meth}*_{aprod}_DAY_00.nc"
                    yr_downloaded = 0

                    for dt in yr_dates:
                        remote_dir_url = f"{sftp_base}{dt.strftime('%Y/%m/%d')}/"

                        # 1. List remote directory via curl
                        list_cmd = [
                            "curl", "-sS", "--ssl-reqd", "--ftp-skip-pasv-ip",
                            "--list-only", *curl_auth, remote_dir_url
                        ]
                        if debug:
                            safe_cmd = [c if not (ftp_user and c.startswith(f"{ftp_user}:")) else "***" for c in list_cmd]
                            print(f"  🔍 {' '.join(safe_cmd)}")

                        list_res = subprocess.run(list_cmd, capture_output=True, text=True)
                        if list_res.returncode != 0:
                            if debug:
                                print(f"  ⚠️ Listing failed for {dt.strftime('%Y-%m-%d')}: {list_res.stderr.strip()}")
                            continue

                        remote_files = [
                            line.strip() for line in list_res.stdout.splitlines()
                            if line.strip() and fnmatch.fnmatch(line.strip(), file_glob)
                        ]

                        # 2. Download each matching file
                        for fname in remote_files:
                            local_path = os.path.join(out_dir, fname)

                            if os.path.exists(local_path) and not overwrite:
                                total_skipped += 1
                                if debug:
                                    print(f"  ⏭️ Exists, skipping: {fname}")
                                continue

                            if dry_run:
                                if should_log:
                                    print(f"  🌵 [DRY RUN] Would download: {fname} -> {out_dir}")
                                continue

                            dl_cmd = [
                                "curl", "-sS", "--ssl-reqd", "--ftp-skip-pasv-ip",
                                *curl_auth, *curl_limit,
                                "-C", "-", "-o", local_path,
                                f"{remote_dir_url}{fname}"
                            ]
                            if should_log:
                                print(f"  ⬇️ Downloading {fname}...")

                            dl_res = subprocess.run(dl_cmd, capture_output=True, text=True)
                            if dl_res.returncode == 0:
                                yr_downloaded += 1
                                total_downloaded += 1
                            else:
                                total_failed += 1
                                if should_log:
                                    print(f"  ❌ Failed {fname}: {dl_res.stderr.strip()}")

                    after_count = len(glob.glob(local_pattern))
                    if should_log and not dry_run:
                        if yr_downloaded > 0:
                            print(f"  ✅ {yr_downloaded} files downloaded for {yr_str} (Local total: {after_count})")
                        else:
                            print(f"  ℹ️ No new files downloaded for {yr_str} (Local total: {after_count})")

        if should_log:
            print("\n" + "=" * 60)
            print("🏁 GLOBCOLOUR DOWNLOAD SUMMARY")
            print(f"  ✅ Downloaded: {total_downloaded}")
            print(f"  ⏭️ Skipped:    {total_skipped}")
            print(f"  ❌ Failed:     {total_failed}")
            print("=" * 60)

    except Exception as e:
        print(f"\n❌ CRITICAL DOWNLOAD ERROR: {e}")
        if debug:
            traceback.print_exc()

    finally:
        if logfile and logfile not in ["auto", True]:
            print(f"\n🔴 DOWNLOAD RUN ENDED: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
            print("=" * 80 + "\n")
            sys.stdout.close()
            sys.stdout = original_stdout
    return {
            "downloaded": total_downloaded,
            "skipped": total_skipped,
            "failed": total_failed,
        }


def build_globcolour_map(input_files, output_dir, overwrite=False, verbose=False):
    """
    Purpose:
        Compares a list of raw input files against the target output directory to
        determine which files are missing or out-of-date, building a processing task
        map and extracting dataset metadata for standardized file naming.

    Input Parameters:
        input_files (list): List of absolute file paths to the raw source NetCDF files.
        output_dir (str): Path to the directory where processed files should be saved.
        overwrite (bool, optional): If True, forces all files to be marked for processing
            regardless of modification time. Default is False.
        verbose (bool, optional): If True, prints progress and summary statistics. Default is False.

    Returns:
        tuple: (processing_map, dataset_info) where `processing_map` is a dict mapping
            original filenames to task parameters, and `dataset_info` is a dict of
            parsed metadata components (dataset, version, grid, product).
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # 1. Parse dataset info dynamically from the output directory
    parsed_info = parse_dataset_info(output_dir)
    dataset_info = parsed_info[0] if isinstance(parsed_info, list) else parsed_info

    # 2. Extract dates from source filenames
    dates = get_source_file_dates(input_files, format="yyyymmdd", placeholder=None)

    # 3. Evaluate freshness and build task map
    processing_map = {}
    up_to_date_count = 0

    for in_path, date_str in zip(input_files, dates):
        if not date_str:
            if verbose: print(f"  ⚠️ Skipping {os.path.basename(in_path)}: Could not parse date.")
            continue

        filename = os.path.basename(in_path)

        # Construct standard output filename using parsed info
        out_name = f"D_{date_str}-{dataset_info['dataset']}-{dataset_info['product']}.nc"
        out_path = os.path.join(output_dir, out_name)

        is_up_to_date = False

        # Freshness check
        if os.path.exists(out_path) and not overwrite:
            if os.path.getmtime(out_path) > os.path.getmtime(in_path):
                is_up_to_date = True

        if is_up_to_date:
            up_to_date_count += 1

        processing_map[filename] = {
            "input": in_path,
            "output": out_path,
            "date_str": date_str,
            "is_up_to_date": is_up_to_date
        }

    if verbose:
        print(f"  📁 Output Dir:  {output_dir}")
        print(f"  ✅ Up-to-date:  {up_to_date_count}/{len(input_files)}")
        print(f"  ⏳ To process:  {len(input_files) - up_to_date_count} files")

    return processing_map, dataset_info


# --- PREPROCESSING & PIPELINE ORCHESTRATION ---

def preprocess_globcolour(task, map_subset, dataset_info, verbose=False, debug=False, delete_corrupt=False):
    """
    Purpose:
        Processes a single GlobColour file by adding a time dimension from the file date,
        spatially subsetting to the target region, injecting CF-compliant global metadata,
        and saving the standardized NetCDF4 output.

    Input Parameters:
        task (dict): Dictionary containing 'input', 'output', and 'date_str' for the file to process.
        map_subset (str): Regional string identifier (e.g., 'NWA') to subset the data.
        dataset_info (dict): Dictionary containing parsed dataset attributes (dataset, version, product, etc.).
        verbose (bool, optional): If True, prints step-by-step progress. Default is False.
        debug (bool, optional): If True, prints detailed traceback information upon failure. Default is False.
        delete_corrupt (bool, optional): If True, deletes any corrupt source files detected. Default is False.

    Returns:
        tuple: (success, corrupt_files) where `success` is a bool indicating whether the
            file was processed and saved cleanly, and `corrupt_files` is a list of
            strings identifying any corrupt source files encountered.
    """
    # NetCDF sanitizer to strip out unhashable dictionaries
    def sanitize_for_netcdf(dataset):
        for obj in [dataset] + [dataset[var] for var in dataset.variables]:
            # 1. Clean Attributes
            for k, val in list(obj.attrs.items()):
                if isinstance(val, dict):
                    obj.attrs[k] = val.get('default', str(val))
                elif val is None:
                    obj.attrs[k] = "None"
                elif isinstance(val, (list, tuple)):
                    # Check if the list contains unhashable items (like dicts)
                    try:
                        set(val)
                    except TypeError:
                        obj.attrs[k] = str(val)

            # 2. Clean Encodings (xarray hides chunking dicts here that crash to_netcdf)
            for k, val in list(obj.encoding.items()):
                if isinstance(val, dict) or val is None:
                    del obj.encoding[k]

        return dataset

    in_path = task['input']
    out_path = task['output']
    date_str = task['date_str']
    ds = None
    corrupt_files = []

    try:
        # 1. Open dataset and preserve original variable attributes
        if debug: print(f"    📖 Opening {os.path.basename(in_path)}...")
        ds = xr.open_dataset(in_path, engine='h5netcdf')

        orig_var_attrs = {var: ds[var].attrs.copy() for var in ds.data_vars}

        # 2. Add missing time dimension and spatially subset to target region
        if 'time' not in ds.coords:
            parsed_date = pd.to_datetime(date_str, format='%Y%m%d')
            if debug: print(f"      🕒 Adding time dimension for {parsed_date.date()}...")
            ds = ds.expand_dims('time').assign_coords(time=[parsed_date])

        if map_subset and map_subset != "GLOB":
            if debug: print(f"      🗺️ Subsetting to region: {map_subset}...")
            ds = subset_dataset(ds, map_subset)

        # 3. Assemble and inject CF-compliant global metadata
        if debug: print(f"      🏷️ Updating metadata attributes...")

        attrs = get_default_metadata(sheet="General")
        attrs = attrs | get_lut_metadata(add_program="Ecosystem Dynamics and Assessment Branch")
        attrs = attrs | get_geospatial_metadata(dataset=ds)
        attrs = attrs | get_temporal_metadata(ds=ds)

        keys_to_copy = [
            "product_level", "product_version", "product_type",
            "parameter_code", "spatial_resolution", "parameter",
            "parameter_algo_list", "publication", "sensor_name_list", "grid_type"
        ]
        for k in keys_to_copy:
            if k in ds.attrs:
                attrs[k] = ds.attrs[k]

        try:
            attrs["product_name"] = build_product_attributes(dataset_info['product'])["long_name"]
            attrs = attrs | get_summary_metadata(dataset_info['product'])
            attrs["references"] = get_reference_metadata(dataset_info['product'], refs_only=True)
        except Exception as e:
            if debug: print(f"      ⚠️ Product metadata warning: {e}")

        new_history = f"{get_current_utc_timestamp()} Added time coordinate and subset to {map_subset} from global file {os.path.basename(in_path)}."
        attrs["history"] = f"{ds.attrs.get('history', '')}\n{new_history}".strip()

        try:
            source_meta = get_source_metadata(dataset_info["dataset"], dataset_version=dataset_info["version"], source_prefix=f"source",ds_attrs=ds.attrs)
            attrs = attrs | source_meta
        except Exception as e:
            if debug: print(f"      ⚠️ Source metadata warning: {e}")

        ds.attrs = attrs

        for var, v_attrs in orig_var_attrs.items():
            if var in ds.data_vars:
                ds[var].attrs = v_attrs

        ds = sanitize_for_netcdf(ds)

        # 4. Save output
        if verbose: print(f"      💾 Saving {os.path.basename(out_path)}...")
        ds.to_netcdf(out_path, format='NETCDF4', engine='h5netcdf')

        return True, corrupt_files

    except Exception as e:
        print(f"❌ Error processing {in_path}: {e}")
        if debug: traceback.print_exc()

        # Detect if the input file is physically corrupt
        bad_files_info = corrupt_file_detector([in_path])

        # Fallback: if the detector misses it but the error explicitly indicates chunk corruption
        error_str = str(e).lower()
        if not bad_files_info and ("synchronously read data" in error_str or "filter returned failure" in error_str or "hdf" in error_str):
            bad_files_info = [(in_path, "HDF5 Data Chunk/Filter Read Failure")]

        if bad_files_info:
            for p, err in bad_files_info:
                corrupt_files.append(f"{p} ({err})")
                if delete_corrupt:
                    try:
                        os.remove(p)
                        if verbose: print(f"  🗑️ Deleted corrupt SOURCE file: {os.path.basename(p)}")
                    except Exception as del_e:
                        if verbose: print(f"  🚨 Failed to delete corrupt file {os.path.basename(p)}: {del_e}")

        return False, corrupt_files

    finally:
        if ds is not None: ds.close()
        gc.collect()


def run_globcolour_dataset(prods=None, map_subset="NWA", 
                           overwrite=False, logfile=None, verbose=True, debug=False, 
                           parallel_runs=1, dry_run=False, delete_corrupt=False,
                           download=False,download_kwargs=None,):
    """
    Purpose:
        High-level orchestrator that optionally downloads daily GlobColour source files,
        discovers all GlobColour products, evaluates processing needs, and executes the
        preprocessing loop for each product (skipping preprocessing when binned L3b data is requested).

    Input Parameters:
        prods (str or list of str, optional): Specific product(s) to download/process. If None, runs all available. Default is None.
        map_subset (str, optional): Regional string identifier to subset the dataset. Default is 'NWA'.
        overwrite (bool, optional): If True, forces regeneration (and re-download if download=True) of all files. Default is False.
        logfile (str or bool, optional): Path to log file, or True/'auto' to autogenerate via `generate_logfile_path()`. Default is None.
        verbose (bool, optional): If True, prints detailed pipeline progress. Default is True.
        debug (bool, optional): If True, prints tracebacks for any failed processing tasks. Default is False.
        parallel_runs (int, optional): Number of files to process in parallel. Default is 1.
        dry_run (bool, optional): If True, simulates downloads and processing without writing to disk. Default is False.
        delete_corrupt (bool, optional): If True, deletes any corrupt source files detected. Default is False.
        download (bool, optional): If True, runs `download_globcolour()` before scanning local files. Default is False.
        download_kwargs (dict, optional): Extra keyword arguments forwarded to `download_globcolour()`
            (e.g., {'recent': True, 'get_mapped': True, 'limit_rate': '500k'}). Default is None.

    Returns:
        None: Processed NetCDF files are written directly to disk.

    Examples:
        # Download recent mapped CHL files and preprocess to NWA using 4 workers
        run_globcolour_dataset(
            prods="CHL", map_subset="NWA", download=True,
            download_kwargs={"recent": True, "get_mapped": True},
            parallel_runs=4, logfile="auto"
        )
    """
    # Normalize prods input
    if prods is not None:
        if isinstance(prods, str):
            prods = [prods.upper().strip()]
        else:
            prods = [p.upper().strip() for p in prods]

    original_stdout = sys.stdout

    if logfile in ["auto", True]:
        logfile = generate_logfile_path("globcolour", dataset="GLOBCOLOUR", env_dict=env)

    should_log = verbose or bool(logfile)

    if logfile:
        os.makedirs(os.path.dirname(logfile), exist_ok=True)
        sys.stdout = DualLogger(logfile)
        print("\n" + "="*80)
        print(f"🟢 GLOBCOLOUR PREPROCESSING PIPELINE RUN STARTED: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"📄 Logging to: {logfile}")
        print("="*80)

    try:
        if should_log:
            mode = "[DRY RUN] " if dry_run else ""
            print(f"🚀 {mode} Initializing GLOBCOLOUR preprocessing pipeline...")

        # --- OPTIONAL STEP 0: DOWNLOAD NEW SOURCE FILES ---
        dl_summary = None
        skip_preprocessing = False
        if download:
            if should_log:
                print("\n📡 Step 0: Downloading GlobColour source files...")
            dl_params = dict(download_kwargs or {})
            dl_params.setdefault("prods", prods)
            dl_params.setdefault("get_mapped", True)
            dl_params.setdefault("overwrite", overwrite)
            dl_params.setdefault("verbose", verbose)
            dl_params.setdefault("debug", debug)
            dl_params.setdefault("dry_run", dry_run)
            dl_params["logfile"] = None  # Inherit this pipeline's DualLogger

            dl_summary = download_globcolour(**dl_params)

            if not dl_params["get_mapped"]:
                skip_preprocessing = True
                if should_log:
                    print("\n⏭️ Binned (L3b) data requested — skipping mapped preprocessing steps.")

        if not skip_preprocessing:
            # Fetch the dictionary of products and paths
            prod_dict = get_dataset_products('GLOBCOLOUR')

            # Initialize global summary trackers
            global_successful = 0
            global_failed = 0
            all_corrupt_inputs = set()

            # Parse the nested dictionary structure
            # e.g., {'SOURCE': {'GLOBAL_4KM_DAILY': {'CHL': '/path/...', 'PAR': '/path/...'}}}
            for source_key, source_level in prod_dict.items():
                if source_key != 'SOURCE':
                    continue
                for res_key, res_level in source_level.items():
                    if 'GLOBAL' not in res_key or 'DAILY' not in res_key:
                        continue
                    for prod_name, input_dir in res_level.items():
                        if prods and prod_name.upper() not in prods:
                            continue

                        if should_log: print(f"🧪 Processing product: {prod_name} ({source_key} -> {res_key})")

                        # 1. Fetch input files using get_prod_files looking for GLOBAL files
                        input_files = get_prod_files(prod_name, dataset='GLOBCOLOUR', map_subset='GLOBAL', verbose=debug)

                        if not input_files:
                            if should_log: print(f"⚠️ No input files found for {prod_name}. Skipping.")
                            continue

                        # 2. Define dynamic output directory
                        output_dir = input_dir.replace("GLOBAL", map_subset)

                        # 3. Build the task map
                        proc_map, dataset_info = build_globcolour_map(input_files, output_dir, overwrite, verbose)

                        # 4. Filter out up-to-date tasks
                        tasks_to_run = {k: v for k, v in proc_map.items() if not v['is_up_to_date']}
                        successful, failed = 0, 0

                        # 5. Check if any files need to be processed
                        if not tasks_to_run:
                            if should_log: print(f"🏁 {prod_name} COMPLETE: All files are up-to-date.")
                            continue

                        # 6. Log "dry run" files
                        if dry_run:
                            if should_log: print(f"    🌵 [DRY RUN] Would process {len(tasks_to_run)} files.")
                            continue

                        # 7. Process files (sequential vs. parallel)
                        if parallel_runs == 1:
                            for filename, task in tasks_to_run.items():
                                success, corrupt_files = preprocess_globcolour(
                                    task=task,
                                    dataset_info=dataset_info,
                                    map_subset=map_subset,
                                    verbose=verbose,
                                    debug=debug,
                                    delete_corrupt=delete_corrupt
                                )
                                if corrupt_files: all_corrupt_inputs.update(corrupt_files)
                                if success:
                                    successful += 1
                                else:
                                    failed += 1
                        else:
                            if should_log: print(f"  ⚡ Launching {len(tasks_to_run)} parallel tasks across {parallel_runs} workers...")
                            with concurrent.futures.ProcessPoolExecutor(max_workers=parallel_runs) as executor:
                                future_to_file = {
                                    executor.submit(preprocess_globcolour, task=task, map_subset=map_subset, dataset_info=dataset_info, verbose=verbose, debug=debug, delete_corrupt=delete_corrupt): filename
                                    for filename, task in tasks_to_run.items()
                                }

                                for future in concurrent.futures.as_completed(future_to_file):
                                    filename = future_to_file[future]
                                    try:
                                        success, corrupt_files = future.result()
                                        if corrupt_files: all_corrupt_inputs.update(corrupt_files)

                                        if success:
                                            successful += 1
                                            if should_log: print(f"      ✅ [Parallel] Saved: {os.path.basename(proc_map[filename]['output'])}")
                                        else:
                                            failed += 1
                                            if should_log: print(f"      ❌ [Parallel] Error processing: {filename}")
                                    except Exception as e:
                                        failed += 1
                                        if should_log: print(f"      ❌ [Parallel] Exception on {filename}: {e}")

                        if should_log: print(f"🏁 {prod_name} COMPLETE: {successful} processed, {failed} failed.")
                        global_successful += successful
                        global_failed += failed

        # --- FINAL SUMMARY REPORT ---
        print("\n" + "=" * 60)
        print("🏁 GLOBCOLOUR PIPELINE FINISHED SUMMARY")
        print("=" * 60)
        if dl_summary is not None:
            print("📡 DOWNLOADS:")
            print(f"  ✅ Downloaded: {dl_summary['downloaded']}")
            print(f"  ⏭️ Skipped:    {dl_summary['skipped']}")
            print(f"  ❌ Failed:     {dl_summary['failed']}")
            print("-" * 60)
        if skip_preprocessing:
            print("🧪 PREPROCESSING: Skipped (binned L3b data)")
        else:
            print("🧪 PREPROCESSING:")
            print(f"  ✅ Successfully Processed: {global_successful}")
            print(f"  ❌ Failed:                 {global_failed}")

            if all_corrupt_inputs:
                action = "DELETED" if delete_corrupt else "IDENTIFIED (Run with delete_corrupt=True to remove)"
                print(f"\n🚨 CORRUPT SOURCE FILES {action} ({len(all_corrupt_inputs)}):")
                for err_str in sorted(all_corrupt_inputs):
                    if " (" in err_str:
                        file_path, error_msg = err_str.rsplit(" (", 1)
                        print(f"  • {os.path.basename(file_path)} ({error_msg}")
                    else:
                        print(f"  • {os.path.basename(err_str)}")
        print("="*60)

    except Exception as e:
        print("\n" + "="*80)
        print(f"❌ CRITICAL PIPELINE ERROR: {e}")
        if debug:
            traceback.print_exc()
        raise

    finally:
        if logfile and logfile not in ["auto", True]:
            print(f"\n🔴 PIPELINE RUN ENDED: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
            print("="*80 + "\n")
            sys.stdout.close()
            sys.stdout = original_stdout
