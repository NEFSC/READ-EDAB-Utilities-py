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
    FILE_UTILITIES is a collection of utility functions for handling file paths, directories, and permissions.

Main Functions:
    - file_parser: Parses a list of input file paths into structured metadata
    - get_file_dates: Extracts dates from a list of filenames
    - file_make: Checks to see if a file exists and if it needs to be remade based on the mtimes of the input files
    - set_file_permissions: Checks the permissions of a file and changes them if they don't match the desired permissions.
    - corrupt_file_detector: Searches for corrupt files in a list of files
    - get_filepath: Resolves the exact directory path for a product, optionally creating it if it doesn't exist.
    - get_prod_files: Retrieves a list of NetCDF files for a specified product, optionally filtering by date range.
    - read_nccsv: Reads nccsv files
    - load_extracted_csv: Locates an extracted CSV via get_extracted_files() and loads its metadata and DataFrame using read_nccsv().

Helper Functions:
    - verbose_trace: Internal function for conditional debug printing.
    
Copywrite: 
    Copyright (C) 2025, Department of Commerce, National Oceanic and Atmospheric Administration, National Marine Fisheries Service,
    Northeast Fisheries Science Center, Narragansett Laboratory.
    This software may be used, copied, or redistributed as long as it is not sold and this copyright notice is reproduced on each copy made.
    This routine is provided AS IS without any express or implied warranties whatsoever.

Author:
    This program was written on August 01, 2025 by Kimberly J. W. Hyde, Northeast Fisheries Science Center | NOAA Fisheries | U.S. Department of Commerce, 28 Tarzwell Dr, Narragansett, RI 02882
  
Modification History:
    Aug 01, 2025 - KJWH: Initial code written
    Sep 10, 2025 - KJWH: Updated documentation
    Sep 25, 2025 - KJWH: Added get_file_dates
    Mar 20, 2026 - KJWH: Added corrupt_file_detector
    Oct 09, 2026 - KJWH: Removed data_type from get_filepath 
                         Now using data_type (STATS, ANOM, CLIM) as part of the search string for get_prod_files
    Oct 14, 2026 - KJWH: Updated documentation
                         Added climatology_range to file_parser output if applicable
                         Updated get_filepath to handle the fourth (start year) value returned by dataset_defaults()
    Oct 15, 2026 - KJWH: Changed verbose_trace to debug_trace and added debug flag to get_filepath and get_prod_files
                         Implemented updates to work with the new processing_level to distinguish between near-real-time (NRT) and reanalysis (RAN) files
                         get_filepath defaults to the RAN processing_level
                         get_prod_files by default will look for both RAN and NRT files and retain the RAN files if there are duplicate dates
    Oct 27, 2026 - KJWH: Added get_base_product() functionality to find the correct path for various "subproducts" (e.g. PSC_micro)
                         Added get_base_product() functionality to get_prod_files so that it just finds the "subproduct" files if available and not duplicate files
                         Overhauled the file globbing loop in get_prod_files to use hierarchical, mutually exclusive fallback logic (exact subproduct match first, falling back to base product if empty) to eliminate duplicate file ingestion.
    Oct 28, 2026 - KJWH: Added data_type flexibility for get_file_prods and get_filepath (e.g. could input either ANOM or ANOMS)
                         Added the ability for get_filepath to find a reference_file for EXTRACT data_types if not provided
    Nov 10, 2026 - KJWH: Optimized get_filepath() by pre-scanning directories with get_dataset_products() and passing the existing structure to resolve_dataset_grid(). This prevents the script from blindly templating paths and throwing false "Path not found" warnings for missing subset directories.
                         Removed a restriction in get_prod_files() that prevented /SOURCE/ datasets from falling back to base grids (e.g., GLOBAL). This allows the orchestrator to dynamically pull global files for in-memory subsetting when a pre-binned regional folder does not exist.
                         Resolved an IndexError in get_prod_files() by updating the date filtering logic to correctly reference the standardized two-element std_daterange array rather than the raw user input.
    Nov 25, 2026 - KJWH: Added read_nccsv to read nccsv files
    Dec 10, 2026 - KJWH: Added load_extracted_csv() wrapper around get_extracted_files() and read_nccsv() with optional/required file handling.
                         

    

"""
import os
from pathlib import Path

def file_parser(files): 
    """
    Parses a list of input file paths into structured metadata. 
        • Uses parse_dataset_info() to extract dataset specific information
        • Uses get_file_dates() to extract dates from the file names
        • uses extract_period_code() to get period specific information

    Parameters:
        files (list): List of strings containing full paths to .nc or similar files.

    Returns:
        list[dict]: A list of dictionaries where each entry contains:
            - full_file_path: The original path.
            - directory/file_name/extension: Basic OS path info.
            - dataset/version/product: Validated info from the directory structure.
            - start_date/end_date: Temporal info from the file string.
            - period_details: Nested dict of period codes and associated static info.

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
    Extracts (start,end) dates from a list of filenames, dispatching to either:
        • Uses get_period_dates() in batch for files starting with a known period code.
        • Uses get_source_file_dates() in batch for all others.
        • Preserves input order.
        • Returns (placeholder, placeholder) for unmatched files.

    Parameters
        files (list of str or Path): Paths or basenames of your files.
        source_format (str): Format passed to get_source_file_dates(). default "yyyymmdd"
        period_format (str): Format passed to extract_period_dates(). default "%Y%m%d"
        placeholder (any): Value to use for start/end when extraction fails. Default is NA, but can be set to '' or None as needed.

    
    Returns a dict mapping each input filename to a (start, end) tuple:
        - Raw SOURCE files yield (date, date)
        - PERIOD files yield (start_date, end_date)
        - Files that fail both extractors map to (placeholder, placeholder)

    
    Returns
    -------
        list of tuple: [(start_str, end_str)] aligned with the input file order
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
    Checks the permissions of a file and changes them if they don't match
    the desired permissions.

    Args:
        filepath (str): The path to the file.
        desired_permissions (int): The desired permissions in octal format (e.g., 0o664).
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
    """Deep-dives into a list of files to find specific 'bad' ones."""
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
    Resolves the exact directory path for a product.
    If the product is new, uses the dataset's default product (e.g., CHL) as a template.
    Optionally creates the directory if make_dir=True.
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
        Retrieves a list of NetCDF files for a specified product.
        Relies on get_filepath() to resolve the correct directory.

    Required Parameters:
        prod (str): Product name (e.g. 'CHL', 'PSC', 'SST').

    Optional Parameters:
        dataset (str): Dataset name (e.g. 'OCCCI', 'ACSPO'). Defaults to a product's default dataset.
        period (str): Period code (e.g. 'D', 'M'). Defaults to 'D'.
        data_type (str): File type modifier to distinguish output files (e.g., 'STATS', 'CLIM', 'ANOM').
                         If None, inferred automatically from period_info.
        verbose (bool): If True, prints file search paths.

    Returns:
        list: Sorted list of file paths matching the product and criteria.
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
        Retrieves extracted CSV files from the dataset's EXTRACTED_DATA directory.
        Bypasses the complex gridded NetCDF logic used in get_prod_files().
        
    Parameters:
        dataset (str): The dataset name (e.g., 'OCCCI').
        region_name (str): The extraction region/shapefile name (e.g., 'NES_EPU_NOESTUARIES').
        prod (str, optional): The product to filter by (e.g., 'CHL', 'PPD').
        period (str, optional): The period prefix to filter by (e.g., 'M', 'W', 'A').
        data_type (str, optional): The data type modifier (e.g., 'STATS', 'ANOM', 'ANNUAL').
        
    Returns:
        list: Sorted list of matching .csv file paths.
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

    # Pattern accounts for flexible naming (e.g., M-OCCCI-PSC-ANOMS... or A_1998-NWA-OCCCI-PPD...)
    search_pattern = f"{p_str}*{dataset.upper()}*{prod_str}{dt_str}*.csv"
    
    if verbose: print(f"🔍 Searching for: {search_pattern}\n   in: {extract_dir}")
    
    found_files = glob.glob(str(extract_dir / search_pattern))
    found_files.sort(key=lambda f: os.path.basename(f))
    
    if verbose:
        print(f"📦 Found {len(found_files)} files.")
        
    return found_files

def read_nccsv(filepath, parse_dates=True, return_metadata=True):
    """
    Reads an ERDDAP NCCSV file, separating the metadata header lines from the
    tabular data.

    Handles standard '*END_METADATA*' markers as well as '*GLOBAL*' and
    '*DATA_TYPE*' attribute blocks without colliding with 'Date,*DATA_TYPE*,String'.

    Parameters:
        filepath (str or Path): Path to the NCCSV file.
        parse_dates (bool, optional): If True and a 'Date' column exists, parses it
                                      to pandas datetime. Default is True.
        return_metadata (bool, optional): If True, returns (metadata_lines, df).
                                          If False, returns only df. Default is True.

    Returns:
        tuple or pd.DataFrame: (metadata_lines, df) if return_metadata=True, else df.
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