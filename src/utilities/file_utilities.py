import os
import glob
from pathlib import Path
import stat
import xarray as xr
import pandas as pd
from utilities import bootstrap_environment
from utilities import parse_dataset_info, extract_period_code, get_period_info, get_base_product, get_source_file_dates
from utilities import product_defaults, dataset_defaults, get_dataset_products, resolve_dataset_grid, get_daterange
env = bootstrap_environment(verbose=False)

"""
Purpose:
    FILE_UTILITIES is a collection of utility functions for resolving dataset file paths,
    discovering gridded NetCDF and extracted NCCSV files, parsing filename metadata,
    checking file freshness/corruption, and managing file permissions.

Main Functions:
    - file_parser: Parses a list of input file paths into structured dataset, date, and period metadata.
    - get_file_dates: Extracts (start_date, end_date) tuples from a list of source or period-coded filenames.
    - file_make: Checks whether an output file is missing or older than any of its input files.
    - set_file_permissions: Checks and updates POSIX file permissions to a desired octal mode.
    - corrupt_file_detector: Scans a list of NetCDF files for missing files, permission errors, or HDF5/NetCDF read corruption.
    - get_filepath: Resolves (and optionally creates) the target directory path for a product, dataset, period, and subset.
    - get_prod_files: Retrieves a sorted, deduplicated list of NetCDF files for a specified product, period, and optional date range.
    - get_extracted_files: Retrieves matching extracted CSV files from a dataset's EXTRACTED_DATA directory.
    - read_nccsv: Reads an ERDDAP NCCSV file, separating metadata header lines from the tabular DataFrame.
    - load_extracted_csv: Locates an extracted CSV via get_extracted_files() and loads its metadata and DataFrame via read_nccsv().

Helper Functions:
    - None

Copyright:
    Copyright (C) 2026, Department of Commerce, National Oceanic and Atmospheric Administration, National Marine Fisheries Service,
    Northeast Fisheries Science Center, Narragansett Laboratory.
    This software may be used, copied, or redistributed as long as it is not sold and this copyright notice is reproduced on each copy made.
    This routine is provided AS IS without any express or implied warranties whatsoever.

Author:
    This program was written on August 01, 2025 by Kimberly J. W. Hyde, Northeast Fisheries Science Center | NOAA Fisheries | U.S. Department of Commerce, 28 Tarzwell Dr, Narragansett, RI 02882

Modification History:
    Aug 01, 2025 - KJWH: Initial code written.
    Sep 10, 2025 - KJWH: Updated documentation.
    Sep 25, 2025 - KJWH: Added get_file_dates.
    Mar 20, 2026 - KJWH: Added corrupt_file_detector.
    Oct 09, 2026 - KJWH: Removed data_type from get_filepath.
                         Now using data_type (STATS, ANOM, CLIM) as part of the search string for get_prod_files.
    Oct 14, 2026 - KJWH: Updated documentation.
                         Added climatology_range to file_parser output if applicable.
                         Updated get_filepath to handle the fourth (start year) value returned by dataset_defaults().
    Oct 15, 2026 - KJWH: Changed verbose_trace to debug_trace and added debug flag to get_filepath and get_prod_files.
                         Implemented updates to work with the new processing_level to distinguish between near-real-time (NRT) and reanalysis (RAN) files.
                         get_filepath defaults to the RAN processing_level.
                         get_prod_files by default will look for both RAN and NRT files and retain the RAN files if there are duplicate dates.
    Oct 27, 2026 - KJWH: Added get_base_product() functionality to find the correct path for various "subproducts" (e.g. PSC_micro).
                         Added get_base_product() functionality to get_prod_files so that it just finds the "subproduct" files if available and not duplicate files.
                         Overhauled the file globbing loop in get_prod_files to use hierarchical, mutually exclusive fallback logic (exact subproduct match first, falling back to base product if empty) to eliminate duplicate file ingestion.
    Oct 28, 2026 - KJWH: Added data_type flexibility for get_prod_files and get_filepath (e.g. could input either ANOM or ANOMS).
                         Added the ability for get_filepath to find a reference_file for EXTRACT data_types if not provided.
    Nov 10, 2026 - KJWH: Optimized get_filepath() by pre-scanning directories with get_dataset_products() and passing the existing structure to resolve_dataset_grid(). This prevents the script from blindly templating paths and throwing false "Path not found" warnings for missing subset directories.
                         Removed a restriction in get_prod_files() that prevented /SOURCE/ datasets from falling back to base grids (e.g., GLOBAL). This allows the orchestrator to dynamically pull global files for in-memory subsetting when a pre-binned regional folder does not exist.
                         Resolved an IndexError in get_prod_files() by updating the date filtering logic to correctly reference the standardized two-element std_daterange array rather than the raw user input.
    Nov 25, 2026 - KJWH: Added read_nccsv to read nccsv files.
    Dec 10, 2026 - KJWH: Added load_extracted_csv() wrapper around get_extracted_files() and read_nccsv() with optional/required file handling.
    Dec 14, 2026 - KJWH: Standardized module header (Copyright, Modification History, Main/Helper Functions),
                         added missing docstrings for file_make() and load_extracted_csv(), and standardized all
                         function docstrings (Purpose, Input Parameters, Returns, Examples) to match NOAA/NEFSC style.
"""
import os
from pathlib import Path

def file_parser(files): 
    """
    Purpose:
        Parses one or more input file paths into structured metadata dictionaries by
        combining `parse_dataset_info()`, `get_file_dates()`, and `extract_period_code()`.

    Input Parameters:
        files (str or list of str): Single file path or list of full paths to NetCDF or similar files.

    Returns:
        list of dict: List of metadata dictionaries (or empty dict if `files` is empty),
            each containing 'full_file_path', 'directory', 'file_name', 'extension',
            dataset/version/grid/product fields, 'start_date', 'end_date', and 'period_details'.

    Examples:
        # Parse dataset, date, and period metadata from a list of NetCDF paths
        parsed = file_parser(nc_files)
    """
    if not files:
        return{}
    # If 'files' is a single string, wrap it in a list
    if isinstance(files, str):
        files = [files]

    # 1. Extract Dataset
    dataset_metadata = parse_dataset_info(files)
    
    # 2. Extract Date Ranges for each file
    file_dates = get_file_dates(files)

    # 3. Extract period specific information if available
    perinfo = extract_period_code(files)
    percode = [info.get('code') for info in perinfo]
    fullperiod = [info.get('full_period') for info in perinfo]
    years_list = [info.get('years') for info in perinfo]
    clim_ranges = [info.get('climatology_range') for info in perinfo]
        
    # 4. Loop through files to add information
    results = []
    
    # Using zip allows us to process the parallel lists efficiently
    for i, file_path in enumerate(files):        
        directory, full_name = os.path.split(file_path)
        file_name, extension = os.path.splitext(full_name)
        idataset = dataset_metadata[i]
        
        file_entry = {
            'full_file_path': file_path,
            'directory': directory,
            'file_name': file_name,
            'extension': extension,
            **idataset,
            'start_date': file_dates[i][0] if file_dates[i] else None,
            'end_date': file_dates[i][1] if file_dates[i] else None,
        }

        # Add period info if it was found in Step 3        
        if percode and percode[i] is not None:
            icode = percode[i]
            file_entry['period_details'] = {
                'period_code': icode,
                'period_full_code': fullperiod[i],
                'metadata': get_period_info(icode),
                'years': years_list[i],
                'climatology_range': clim_ranges[i]
            }
        else:
            file_entry['period_details'] = None
        
        results.append(file_entry)

    return results




def get_file_dates(files, source_format="yyyymmdd", period_format="%Y%m%d", placeholder=None):
    """
    Purpose:
        Extracts (start_date, end_date) tuples from a list of filenames in batch,
        dispatching period-coded files to `get_period_dates()` and raw source files
        to `get_source_file_dates()` while preserving input order.

    Input Parameters:
        files (list of str or Path): File paths or basenames to parse.
        source_format (str, optional): Format passed to `get_source_file_dates()`. Default is 'yyyymmdd'.
        period_format (str, optional): Format passed to `get_period_dates()`. Default is '%Y%m%d'.
        placeholder (any, optional): Fallback value used in `(placeholder, placeholder)` when
            date extraction fails. Default is None.

    Returns:
        list of tuple: List of `(start_str, end_str)` tuples aligned with `files`.
            Raw SOURCE files yield `(date, date)` and period files yield `(start_date, end_date)`.

    Examples:
        # Extract start and end dates from a mixed list of NetCDF files
        date_tuples = get_file_dates(nc_files)
    """
    
    from utilities import period_info, get_period_dates, get_source_file_dates
    
    period_codes = set(period_info().keys())

    # Track which files are period-coded vs source
    period_files = []
    source_files = []
    period_indices = []
    source_indices = []

    for i, f in enumerate(files):
        fname = str(f)
        token = Path(fname).name.split("_", 1)[0]
        if token in period_codes:
            period_files.append(fname)
            period_indices.append(i)
        else:
            source_files.append(fname)
            source_indices.append(i)

    # Initialize output
    results = [None] * len(files)

    # Batch process period-coded files
    if period_files:
        period_ranges = get_period_dates(period_files, format=period_format)
        for i, rng in zip(period_indices, period_ranges):
            results[i] = rng if rng else (placeholder, placeholder)

    # Batch process source files
    if source_files:
        source_dates = get_source_file_dates(source_files, format=source_format, placeholder=placeholder)
        for i, date in zip(source_indices, source_dates):
            if date and date != placeholder:
                results[i] = (date, date)
            else:
                results[i] = (placeholder, placeholder)

    return results

def file_make(input_files, output_file):
    """
    Purpose:
        Checks whether an output file needs to be created or regenerated by verifying
        its existence and comparing its modification time against all input files.

    Input Parameters:
        input_files (list of str or Path): Input file paths used to generate `output_file`.
        output_file (str or Path): Target output file path to check.

    Returns:
        bool: True if `output_file` is missing or older than any input file, False otherwise.
    """
    output_path = Path(output_file)
    if not output_path.exists():
        print(f"↪ Output file missing: {output_file}, recreate")
        return True

    output_mtime = output_path.stat().st_mtime
    for file in input_files:
        if os.path.getmtime(file) > output_mtime:
            print(f"↪ {file} newer than output file: {output_file}, recreate")
            return True

    return False

def set_file_permissions(filepath,desired_permissions=0o664):
    """
    Purpose:
        Inspects a file's POSIX permission bits and updates them via `os.chmod()`
        if they do not match `desired_permissions`.

    Input Parameters:
        filepath (str or Path): Path to the target file.
        desired_permissions (int, optional): Desired permissions in octal format. Default is 0o664.

    Returns:
        str or None: Formatted POSIX permission string (e.g., '-rw-rw-r--') on success,
            or None if an OS/permission error occurs.
    """
    try:
        # Get current file mode
        current_mode = os.stat(filepath).st_mode
        # Extract only the permission bits
        current_permissions = stat.S_IMODE(current_mode)

        print(f"Current permissions for {filepath}: {oct(current_permissions)}")

        if current_permissions != desired_permissions:
            print(f"Permissions do not match. Changing to {oct(desired_permissions)}...")
            os.chmod(filepath, desired_permissions)
            print("Permissions updated successfully.")
        else:
            print("Permissions already match the desired settings.")
        
        file_info = os.stat(filepath)
        permissions_mode = file_info.st_mode
        return stat.filemode(permissions_mode)
        
    except FileNotFoundError:
        print(f"Error: File not found at {filepath}")
    except PermissionError:
        print(f"Error: Permission denied when accessing or modifying {filepath}")
    except Exception as e:
        print(f"An unexpected error occurred: {e}")

def corrupt_file_detector(file_list):
    """
    Purpose:
        Scans a list of NetCDF files for missing paths, unreadable permissions, or
        truncated/corrupt HDF5 coordinate chunks by opening each file with xarray.

    Input Parameters:
        file_list (list of str or Path): File paths to inspect.

    Returns:
        list of tuple: List of `(filepath, error_reason)` tuples for each problematic file
            (empty list if all files are readable and valid).
    """
    issues = []
    for f in file_list:
        # Check 1: Does it exist?
        if not os.path.exists(f):
            # 🎯 CHANGED: Now appending a tuple (filepath, error_reason)
            issues.append((f, "File Missing"))
            continue
        
        # Check 2: Can we read it? (Permissions)
        if not os.access(f, os.R_OK):
            # 🎯 CHANGED: Tuple
            issues.append((f, "Permission Denied"))
            continue

        # Check 3: Is it a valid NetCDF?
        try:
            with xr.open_dataset(f, engine='netcdf4', decode_timedelta=False) as test:
                # Trigger a load of the coordinates to ensure it's not truncated
                _ = test.coords.to_dataset().load()
        except Exception as e:
            # 🎯 CHANGED: Tuple
            issues.append((f, f"Corrupt/Invalid: {str(e)}"))
            
    return issues

def get_filepath(prod, dataset=None, period='D', make_dir=False, verbose=False, debug=False, **kwargs):
    """
    Purpose:
        Resolves the exact directory path for a product, dataset, period, and spatial
        subset. Templates new product or derived-period directories from the dataset's
        default product when needed, and optionally creates the directory on disk.

    Input Parameters:
        prod (str): Logical product name (e.g., 'CHL', 'SST', 'PP', 'PSC_micro').
        dataset (str, optional): Dataset name override (e.g., 'OCCCI', 'ACSPO').
            Defaults to the product's default dataset if None. Default is None.
        period (str, optional): Time period code (e.g., 'D', 'W', 'M'). Default is 'D'.
        make_dir (bool, optional): If True, creates the resolved directory if it does not exist. Default is False.
        verbose (bool, optional): If True, prints directory creation status messages. Default is False.
        debug (bool, optional): If True, prints detailed path-resolution trace logs. Default is False.
        **kwargs: Additional routing options including 'dataset_grid', 'map_subset',
            'dataset_type', 'data_type' ('STATS', 'ANOM', 'EXTRACT'), 'processing_level'
            ('RAN'/'NRT'), 'region_name', 'resolution', and 'datasets_dir'.

    Returns:
        str: Resolved directory path for the requested product and configuration.

    Examples:
        # Resolve and create the monthly NWA chlorophyll products directory
        out_dir = get_filepath("CHL", dataset="OCCCI", period="M", map_subset="NWA", make_dir=True)
    """
    def debug_trace(msg):
        if debug: print(f"DEBUG [PATH - {prod}]: {msg}")
        
    debug_trace(f"--- START get_filepath ---")
    debug_trace(f"Inputs: dataset={dataset}, period={period}, make_dir={make_dir}, kwargs={kwargs}")

    # --- 1. Setup & Defaults ---
    prod = prod.upper().strip()
    # Identify the base product family (e.g., PSC_micro -> PSC)
    base_prod = get_base_product(prod)
    prod_info_map = product_defaults()
    if base_prod not in prod_info_map:
        raise ValueError(f"Product '{prod}' not found in product defaults.")
    
    actual_prod, default_dataset, default_type = prod_info_map[base_prod]
    dataset = dataset.upper().strip() if dataset else default_dataset
    
    debug_trace(f"Mapped Product: actual_prod={actual_prod}, default_dataset={default_dataset}, default_type={default_type}")

    dataset_grid = kwargs.get('dataset_grid')
    map_subset = kwargs.get('map_subset')   
    dataset_type = kwargs.get('dataset_type', default_type).upper()
    period = (period or 'D').upper()
    data_type = kwargs.get('data_type')
    if data_type: 
        data_type = data_type.upper()
        # Smart Sanitization: Standardize common aliases
        if data_type.startswith('STAT'): data_type = 'STATS'
        elif data_type.startswith('ANOM'): data_type = 'ANOM'
        elif data_type.startswith('EXTRACT'): data_type = 'EXTRACT'

    # Extract processing_level and default to RAN only for SOURCE datasets
    processing_level = kwargs.get('processing_level')
    if processing_level:
        processing_level = processing_level.upper()
    elif dataset_type == 'SOURCE':
        processing_level = 'RAN'

    debug_trace(f"Config: dataset_grid={dataset_grid}, map_subset={map_subset}, data_type={data_type}, dataset_type={dataset_type}, processing_level={processing_level}")
    
    dataset_info_map = dataset_defaults()
    _, default_grid, default_product, _ = dataset_info_map[dataset]
    
    debug_trace(f"Dataset Defaults: default_grid={default_grid}, default_product={default_product}")

    # Pre-scan the physical directories to avoid "guessing" later
    datasets_dir_override = kwargs.get('datasets_dir',None)
    dataset_products = get_dataset_products(dataset, datasets_dir=datasets_dir_override)
    
    # Safely handle missing dataset products (e.g., brand new datasets)
    if dataset_products:
        debug_trace(f"get_dataset_products keys: {list(dataset_products.keys())}")
        filtered_structure = {dataset_type: dataset_products[dataset_type]} if dataset_type in dataset_products else dataset_products
    else:
        filtered_structure = {}

    if data_type == "EXTRACT":
        # Accept either region_name (explicit) or map_subset (fallback)
        region_name = kwargs.get('region_name') or kwargs.get('map_subset')
        
        if not region_name:
            raise ValueError("'region_name' or 'map_subset' must be provided in kwargs for EXTRACT data_type.")
            
        # Reliably find the dataset root (e.g. /DATASETS/OCCCI/V6.0/) using the default product
        try:
            default_path = get_filepath(default_product, dataset=dataset, period='D')
            version_root = Path(default_path).parents[2]
        except Exception as e:
            raise ValueError(f"Could not resolve dataset root for EXTRACT: {e}")

        out_dir = version_root / "EXTRACTED_DATA" / region_name
        if make_dir:
            out_dir.mkdir(parents=True, exist_ok=True)
        return str(out_dir)
        
    
    # --- 2. Try to find the product in the dictionary ---
    debug_trace(f"Calling resolve_dataset_grid with actual_prod={actual_prod}, default_grid={dataset_grid or default_grid}, data_type={data_type}")
    
    path = None
    resolved_grid = None
    
    if filtered_structure:
        # Check if the exact map_subset folder already exists
        target_grid = f"{map_subset.upper()}_" if map_subset else ""
        if target_grid or dataset_grid:
            search_grid = dataset_grid if dataset_grid else target_grid
            resolved_grid, path = resolve_dataset_grid(
                filtered_structure, 
                prod=actual_prod, 
                default_grid=search_grid,
                period=period,
                processing_level=processing_level,
                data_type=data_type,
                verbose=debug
            )
            
        # If the subset doesn't exist, instantly fallback to the default grid
        if not path:
            resolved_grid, path = resolve_dataset_grid(
                filtered_structure, 
                prod=actual_prod, 
                default_grid=default_grid,
                period=period,
                processing_level=processing_level,
                data_type=data_type,
                verbose=debug
            )
    
    debug_trace(f"Result from resolve_dataset_grid: resolved_grid={resolved_grid}, path={path}")

    # --- 3. Fallback: Template a new path if it doesn't exist ---
    if not path:
        debug_trace(f"'{actual_prod}' not found. Templating from '{default_product}'...")
        
        # 🚨 ANTI-RECURSION GUARD
        if actual_prod == default_product and period in ['D', 'DD']:
            raise ValueError(f"CRITICAL: Infinite loop caught. '{actual_prod}' cannot template from itself. The base grid for '{dataset}' is missing or resolve_dataset_grid failed.")
            
        #  Get the filepath for the default daily product
        template_path = get_filepath(
            default_product, 
            dataset=dataset, 
            period='D', 
            verbose=verbose
        )

        if not template_path:
            raise ValueError(f"Critical error: Could not find base template for {default_product}")

        # Swap product name
        base_dir, _ = os.path.split(template_path)
        path = os.path.join(base_dir, actual_prod)
        
        # Reroute the folder based on the product defaults (e.g. SOURCE -> PRODUCTS)
        if "/SOURCE/" in path and dataset_type != "SOURCE":
            path = path.replace("/SOURCE/", f"/{dataset_type}/")
            
        resolved_grid = default_grid
        debug_trace(f"Templated path: {path}")

    # --- 4. Transform path for Subsets or Derived Periods ---
    is_derived = period and period.upper() not in ['D', 'DD']
    needs_subset = map_subset and resolved_grid and not resolved_grid.startswith(map_subset.upper())

    debug_trace(f"Transforming: is_derived={is_derived}, needs_subset={needs_subset}")

    if is_derived or data_type == 'ANOM' or needs_subset:
        debug_trace("Transforming path for derived product or subset...")
        p_info = get_period_info(period) if period else {}
        suffix = p_info.get('folder_name', data_type or 'DERIVED').upper()
        
        parts = resolved_grid.split('_') if resolved_grid else ['GLOBAL', '4KM']
        region = map_subset.upper() if map_subset else parts[0]
        resolution_str = kwargs.get('resolution', parts[1] if len(parts) > 1 else '4KM')
        if isinstance(resolution_str, (int, float)): 
            resolution_str = f"{resolution_str}KM"

        new_grid = f"{region}_{resolution_str}_{suffix}"
        debug_trace(f"New grid name: {new_grid}")
        
        # Replace the grid folder name in the physical string
        res_info = parse_dataset_info(path, base=datasets_dir_override)
        old_grid = res_info.get("dataset_grid", res_info.get("dataset_map")) if res_info else resolved_grid        
        if old_grid:
            path = path.replace(old_grid, new_grid)
            debug_trace(f"Path after grid replacement: {path}")
        
        # Ensure derived data goes to PRODUCTS (but leave daily subset SOURCE data alone)
        if "/SOURCE/" in path and (is_derived or data_type == 'ANOM' or dataset_type != 'SOURCE'):
            path = path.replace("/SOURCE/", "/PRODUCTS/")
            debug_trace(f"Path after PRODUCTS routing: {path}")

    # --- 5. Create Directory if requested ---
    if make_dir:
        if not os.path.exists(path):
            os.makedirs(path, exist_ok=True)
            if verbose: print(f"🛠 Created directory: {path}")
        else:
            if verbose: print(f"Directory already exists: {path}")

    # --- 6. Validate Existence (If not creating) ---
    elif not os.path.exists(path):
        # Find the deepest parent directory that actually exists
        parent_dir = path
        while parent_dir and not os.path.exists(parent_dir):
            parent_dir = os.path.dirname(parent_dir)

        # Auto-detect _RAN or _NRT suffixes if the base path doesn't exist
        if not os.path.exists(path):
            ran_path = path.replace('DAILY', 'DAILY_RAN').replace('MONTHLY', 'MONTHLY_RAN')
            nrt_path = path.replace('DAILY', 'DAILY_NRT').replace('MONTHLY', 'MONTHLY_NRT')
            
            if os.path.exists(ran_path):
                path = ran_path
            elif os.path.exists(nrt_path):
                path = nrt_path
            
        error_msg = f"⚠ WARNING: Path not found: {path}"
        
        # If we found an existing parent, list what is actually inside it
        if parent_dir and os.path.isdir(parent_dir):
            try:
                found_items = os.listdir(parent_dir)
                found_dirs = [d for d in found_items if os.path.isdir(os.path.join(parent_dir, d))]
                error_msg += f"\nClosest existing parent: {parent_dir}"
                error_msg += f"\nAvailable subdirectories in parent: {found_dirs}"
            except PermissionError:
                error_msg += f"\nClosest existing parent: {parent_dir} (Permission denied to list contents)"
                
        print(error_msg)

    debug_trace(f"--- END get_filepath. Returning: {path} ---")
    return path

def get_prod_files(prod, dataset=None, period='D', data_type=None, verbose=False, debug=False, **kwargs):
    """
    Purpose:
        Retrieves a chronologically sorted list of NetCDF files for a specified product,
        dataset, period, and data type. Automatically handles RAN/NRT deduplication
        (preferring RAN), subproduct-to-base fallbacks, and optional date-range filtering.

    Input Parameters:
        prod (str): Logical product or subproduct name (e.g., 'CHL', 'PSC', 'SST', 'PP').
        dataset (str, optional): Dataset name override (e.g., 'OCCCI', 'ACSPO').
            Defaults to the product's default dataset if None. Default is None.
        period (str, optional): Time period code (e.g., 'D', 'W', 'M'). Default is 'D'.
        data_type (str, optional): Data type modifier (e.g., 'STATS', 'CLIM', 'ANOM').
            Inferred automatically from `period` if None. Default is None.
        verbose (bool, optional): If True, prints search paths and match counts. Default is False.
        debug (bool, optional): If True, prints detailed file-discovery trace logs. Default is False.
        **kwargs: Additional options forwarded to `get_filepath()` or filtering, including
            'map_subset', 'dataset_type', 'processing_level', 'daterange', and 'datasets_dir'.

    Returns:
        list of str: Sorted list of matching NetCDF file paths (empty list if none found).

    Examples:
        # Retrieve all monthly OC-CCI CHL STATS files for 2020-2025
        files = get_prod_files("CHL", dataset="OCCCI", period="M", data_type="STATS", daterange=[2020, 2025])
    """
    def debug_trace(msg):
        if debug: print(f"DEBUG [FILE - {prod}]: {msg}")
    
    # Identify the base product family
    base_prod = get_base_product(prod)
    
    #  Dynamic map_subset default based on target directory
    map_subset = kwargs.get('map_subset')
    if map_subset is None:
        # If looking for derived products (STATS/CLIM/ANOM), default to NWA
        if 'PSC' in base_prod:
            map_subset = 'NES'
        elif data_type in ['STATS', 'CLIM', 'ANOM', 'EXTRACT','ANNUAL'] or (period and period.upper() not in ['D', 'DD']):
            map_subset = 'NWA'
        else:
            map_subset = 'GLOBAL'
            
    # Re-assign back to kwargs in case the rest of the function uses it
    kwargs['map_subset'] = map_subset
    
    # 1. Smart Sanitization of explicitly provided data_type
    if data_type:
        data_type = data_type.upper()
        if data_type.startswith('STAT'): 
            data_type = 'STATS'
        elif data_type.startswith('ANOM'): 
            data_type = 'ANOM'
        elif data_type.startswith('EXTRACT'):
            print("⚠ WARNING: get_prod_files() is for gridded NetCDF files. Please use get_extracted_files() to retrieve extracted CSV data.")
            return []
    else: 
        #  Infer data_type from the period if not explicitly provided
        if period in ['D', 'DD']:
            debug_trace(f"Period is '{period}'. Leaving data_type as None.")
        else:
            try:
                # Requires get_period_info to be imported from period_utilities
                p_info = get_period_info(period)
                
                # Default to CLIM for climatology periods, STATS for everything else
                data_type = "CLIM" if p_info.get("is_climatology") else "STATS"
                debug_trace(f"Inferred data_type='{data_type}' based on period '{period}'.")
            except Exception as e:
                debug_trace(f"Could not infer data_type for period '{period}': {e}")

    # Determine dataset_type to know if it's SOURCE
    prod_info_map = product_defaults()
    if prod in prod_info_map:
        default_type = prod_info_map[prod][2]
    else:
        default_type = 'UNKNOWN'
    dataset_type = kwargs.get('dataset_type', default_type).upper()

    # 2. Determine processing levels to search
    processing_level = kwargs.get('processing_level')
    if dataset_type == 'SOURCE' and not processing_level:
        levels_to_search = ['RAN', 'NRT']
        debug_trace(f"SOURCE dataset with no processing_level specified. Searching both RAN and NRT.")
    else:
        levels_to_search = [processing_level]

    search_paths = []

    # 3. Get directory paths for all requested processing levels
    for lvl in levels_to_search:
        current_kwargs = kwargs.copy()
        if lvl:
            current_kwargs['processing_level'] = lvl
            
        try:
            path = get_filepath(base_prod, dataset=dataset, period=period, verbose=verbose, debug=debug, **current_kwargs)
        except (FileNotFoundError, ValueError) as e:
            debug_trace(f"Path resolution failed for level {lvl}: {e}")
            path = None


   # Handle fallback logic safely
        if (not path or not os.path.isdir(path)) and current_kwargs.get('map_subset'):
            # Allow fallback to the base grid so SOURCE data can be loaded and subsetted in-memory!
            debug_trace(f"Subset directory not found. Falling back to base grid...")
            fallback_kwargs = current_kwargs.copy()
            fallback_kwargs.pop('map_subset')
            try:
                path = get_filepath(prod, dataset=dataset, period=period, verbose=verbose, debug=debug, **fallback_kwargs)
            except (FileNotFoundError, ValueError) as e:
                debug_trace(f"Fallback path resolution failed: {e}")
                path = None

        if path and isinstance(path, str) and os.path.isdir(path):
            if path not in search_paths:
                search_paths.append(path)

    # Catch empty paths before globbing
    if not search_paths:
        debug_trace(f"⚠ No valid directories found.")
        return []

    nc_files = []
    for path in search_paths:
        if verbose: print(f"Searching for files in {path}...")
        # 4. Build the search pattern
        if "/SOURCE/" in path:
            search_pattern = "*.nc"
            debug_trace("SOURCE folder detected. Dropping period prefix for file search.")
            found_files = glob.glob(os.path.join(path, search_pattern))
            nc_files.extend(found_files)
        else: #  Strict product matching with base product fallback
                        
            # Construct the search suffix based on data_type presence
            type_suffix = f"-{data_type}" if data_type else ""
            
            # Pattern 1: Search specifically for the requested (sub)product
            exact_pattern = f"{period}_*-{prod.upper()}{type_suffix}*.nc"
            found_files = glob.glob(os.path.join(path, exact_pattern))
            
            # Pattern 2: If nothing found, and we asked for a subproduct, check for the base product
            if not found_files and prod.upper() != base_prod.upper():
                debug_trace(f"No exact files for {prod}. Falling back to base product {base_prod} files...")
                fallback_pattern = f"{period}_*-{base_prod.upper()}{type_suffix}*.nc"
                found_files = glob.glob(os.path.join(path, fallback_pattern))
                
            # Pattern 3: Absolute fallback (to handle edge cases in custom file naming)
            if not found_files:
                generic_pattern = f"{period}_*.nc"
                all_period_files = glob.glob(os.path.join(path, generic_pattern))
                
                # Filter down to prevent returning BOTH subproduct and base product duplicates
                exact_matches = [f for f in all_period_files if f"-{prod.upper()}-" in f.upper() or f"-{prod.upper()}." in f.upper()]
                if exact_matches:
                    found_files = exact_matches
                elif prod.upper() != base_prod.upper():
                    base_matches = [f for f in all_period_files if f"-{base_prod.upper()}-" in f.upper() or f"-{base_prod.upper()}." in f.upper()]
                    found_files = base_matches
                else:
                    found_files = all_period_files # Last resort
            
            if verbose: print(f"Searching for '{exact_pattern}' (or base fallbacks) in: {path}")
            nc_files.extend(found_files)

    if not nc_files:
        if verbose: print("⚠ No files found.")
        return []

    # 5. Deduplicate SOURCE files if multiple paths were searched (i.e. RAN and NRT combo)
    if dataset_type == 'SOURCE' and len(search_paths) > 1:
        debug_trace("Deduplicating files across RAN and NRT, preferring RAN...")
        file_dates = get_source_file_dates(nc_files, format="yyyymmdd")
        unique_files = {}
        
        for f, f_date in zip(nc_files, file_dates):
            if f_date is None:
                # If date parsing fails, use full path as key to prevent discarding
                unique_files[f] = f
            else:
                if f_date in unique_files:
                    # Prefer RAN over NRT if duplicate date exists
                    if '_RAN' in f:
                        unique_files[f_date] = f
                else:
                    unique_files[f_date] = f
                    
        nc_files = list(unique_files.values())

    # 6. Subset by date range if provided
    daterange = kwargs.get('daterange')
    if daterange:
        std_daterange = get_daterange(daterange)
        if std_daterange:
            start_str = str(std_daterange[0]).replace("-", "")
            end_str = str(std_daterange[1]).replace("-", "")
            
            # Extract dates again because indexes may have changed after deduplication
            file_dates = get_source_file_dates(nc_files, format="yyyymmdd")
            
            filtered_files = []
            for i, f_date in enumerate(file_dates):
                if f_date is not None:
                    if start_str <= f_date <= end_str:
                        filtered_files.append(nc_files[i])
                else:
                    filtered_files.append(nc_files[i])
            nc_files = filtered_files
            
    if verbose: print(f"📦 Found {len(nc_files)} files.")
    # Sort by the filename (basename) rather than the full directory path 
    # to ensure NRT and RAN files are interleaved chronologically.
    nc_files.sort(key=lambda f: os.path.basename(f))
    return nc_files

def get_extracted_files(dataset, region_name, prod=None, period=None, data_type=None, verbose=False):
    """
    Purpose:
        Retrieves extracted NCCSV/CSV files from a dataset's EXTRACTED_DATA directory
        for a given region, optionally filtering by product, period, and data type.

    Input Parameters:
        dataset (str): Dataset name (e.g., 'OCCCI', 'ACSPO').
        region_name (str): Extraction region or shapefile stem (e.g., 'NES_EPU_NOESTUARIES').
        prod (str, optional): Product code to filter by (e.g., 'CHL', 'PP'). Default is None.
        period (str, optional): Period prefix to filter by (e.g., 'M', 'W', 'A'). Default is None.
        data_type (str, optional): Data type modifier (e.g., 'STATS', 'ANOM', 'ANNUAL'). Default is None.
        verbose (bool, optional): If True, prints search patterns and file counts. Default is False.

    Returns:
        list of str: Sorted list of matching `.csv` file paths (empty list if none found).

    Examples:
        # Find extracted monthly PP STATS CSVs for Northeast US EPUs
        csvs = get_extracted_files("OCCCI", "NES_EPU_NOESTUARIES", prod="PP", period="M", data_type="STATS")
    """
    # 1. Resolve the target directory using our fixed get_filepath
    try:
        extract_dir = Path(get_filepath('CHL', dataset=dataset, data_type='EXTRACT', region_name=region_name))
    except Exception as e:
        if verbose: print(f"⚠ Could not resolve directory: {e}")
        return []

    if not extract_dir.exists():
        if verbose: print(f"⚠ Directory does not exist: {extract_dir}")
        return []

    # 2. Build smart wildcards for the search
    p_str = f"{period.upper()}*" if period else "*"
    prod_str = f"*{prod.upper()}*" if prod else "*"
    
    if data_type:
        dt = data_type.upper()
        if dt in ['STAT', 'STATS']: dt_str = "*STATS*"
        elif dt in ['ANOM', 'ANOMS', 'ANOMALY']: dt_str = "*ANOM*"
        elif dt == 'ANNUAL': dt_str = "*ANNUAL*"
        else: dt_str = f"*{dt}*"
    else:
        dt_str = "*"

    # Pattern accounts for flexible naming (e.g., M-OCCCI-PSC-ANOMS... or A_1998-NWA-OCCCI-PP...)
    search_pattern = f"{p_str}*{dataset.upper()}*{prod_str}{dt_str}*.csv"
    
    if verbose: print(f"🔍 Searching for: {search_pattern}\n   in: {extract_dir}")
    
    found_files = glob.glob(str(extract_dir / search_pattern))
    found_files.sort(key=lambda f: os.path.basename(f))
    
    if verbose:
        print(f"📦 Found {len(found_files)} files.")
        
    return found_files

def read_nccsv(filepath, parse_dates=True, return_metadata=True):
    """
    Purpose:
        Reads an ERDDAP NCCSV file, cleanly separating metadata header lines
        ('*GLOBAL*', '*DATA_TYPE*', '*END_METADATA*') from the tabular CSV payload.

    Input Parameters:
        filepath (str or Path): Path to the NCCSV file.
        parse_dates (bool, optional): If True and a 'Date' column exists, parses it
            to pandas datetime. Default is True.
        return_metadata (bool, optional): If True, returns `(metadata_lines, df)`;
            if False, returns only `df`. Default is True.

    Returns:
        tuple or pd.DataFrame: `(metadata_lines, df)` when `return_metadata=True`,
            otherwise `df`.

    Examples:
        # Load metadata lines and DataFrame from an extracted NCCSV file
        meta, df = read_nccsv("M-OCCCI-PP-STATS-NES_EPU_NOESTUARIES-EXTRACTED_DATA.csv")
    """
    with open(filepath, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    header_idx = 0
    for i, line in enumerate(lines):
        stripped = line.strip()

        # Standard ERDDAP NCCSV end-of-metadata marker
        if stripped.startswith('*END_METADATA*'):
            header_idx = i + 1
            break

        # Skip blank lines, comments, global attributes, and variable attribute rows
        if (
            not stripped
            or stripped.startswith('#')
            or stripped.startswith('*GLOBAL*,')
            or ',*DATA_TYPE*,' in stripped
            or stripped.startswith('Date,standard_name,')
        ):
            continue

        # First non-metadata line is the CSV column header
        header_idx = i
        break

    metadata_lines = lines[:header_idx]
    df = pd.read_csv(filepath, skiprows=header_idx)

    if parse_dates and 'Date' in df.columns:
        df['Date'] = pd.to_datetime(df['Date'], errors='coerce')

    if return_metadata:
        return metadata_lines, df
    return df

def load_extracted_csv(prod, period, dataset, shapefile, data_type="STATS",
                       required=True, return_path=False, verbose=False):
    """
    Purpose:
        Convenience wrapper that locates an extracted CSV via `get_extracted_files()`
        and loads its metadata header and DataFrame via `read_nccsv()`, with configurable
        required/optional missing-file handling.

    Input Parameters:
        prod (str): Logical product code (e.g., 'CHL', 'SST', 'PP').
        period (str): Period code (e.g., 'W', 'M', 'A').
        dataset (str): Dataset name (e.g., 'OCCCI', 'ACSPO').
        shapefile (str): Extraction region or shapefile stem (e.g., 'NES_EPU_NOESTUARIES').
        data_type (str, optional): Data type modifier (e.g., 'STATS', 'ANOM', 'ANNUAL'). Default is 'STATS'.
        required (bool, optional): If True, raises FileNotFoundError when no file is found;
            if False, returns None placeholders. Default is True.
        return_path (bool, optional): If True, appends the matched file path to the returned tuple. Default is False.
        verbose (bool, optional): If True, prints file lookup and loading status messages. Default is False.

    Returns:
        tuple: `(meta, df)` if `return_path=False`, or `(meta, df, filepath)` if `return_path=True`.
            Elements are `None` if `required=False` and no matching file is found.

    Examples:
        # Load monthly CHL STATS CSV and capture its file path
        meta, df, csv_path = load_extracted_csv("CHL", "M", "OCCCI", "NES_EPU_NOESTUARIES", return_path=True)
    """
    files = get_extracted_files(dataset, shapefile, prod=prod, period=period,
        data_type=data_type, verbose=verbose)
    

    if not files:
        if required:
            raise FileNotFoundError(
                f"❌ Required extracted file not found: "
                f"dataset={dataset}, prod={prod}, period={period}, "
                f"data_type={data_type}, shapefile={shapefile}"
            )
        if verbose:
            print(f"  ℹ️ Optional file not found ({period}-{dataset}-{prod}-{data_type}). Skipping.")
        return (None, None, None) if return_path else (None, None)

    filepath = files[0] if isinstance(files, (list, tuple)) else files
    if verbose:
        print(f"  📖 Loading: {os.path.basename(filepath)}")
    meta, df = read_nccsv(filepath)
    return (meta, df, filepath) if return_path else (meta, df)