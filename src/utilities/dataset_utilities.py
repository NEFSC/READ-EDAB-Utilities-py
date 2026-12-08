import os
from utilities import bootstrap_environment
from utilities import get_period_info
env = bootstrap_environment(verbose=False)

"""
Purpose:
    DATASET_UTILITIES is a collection of utility functions for handling dataset specific tasks.

Main Functions:
    - dataset_defaults: Returns the default/primary datatype location and product for each "source" dataset
    - get_default_dataset_product: Returns the default product (e.g., SST, CHL) for a given dataset.
    - get_datasets_path: Checks for the first valid input data directory from a given dictionary.
    - get_dataset_products: Searches for products within the given SOURCE and PRODUCTS paths for a dataset
    - parse_dataset_info: Extracts structured metadata from a full dataset path.
    - resolve_dataset_grid: Resolves the appropriate dataset_grid folder for a given product within a dataset structure.

Helper Functions:
    - validate_inputs: Validates that input data arrays are xarray.DataArray and have matching shapes
    
Copywrite: 
    Copyright (C) 2025, Department of Commerce, National Oceanic and Atmospheric Administration, National Marine Fisheries Service,
    Northeast Fisheries Science Center, Narragansett Laboratory.
    This software may be used, copied, or redistributed as long as it is not sold and this copyright notice is reproduced on each copy made.
    This routine is provided AS IS without any express or implied warranties whatsoever.

Author:
    This program was written on September 18, 2025 by Kimberly J. W. Hyde, Northeast Fisheries Science Center | NOAA Fisheries | U.S. Department of Commerce, 28 Tarzwell Dr, Narragansett, RI 02882
  
Modification History
    Sep 18, 2025 - KJWH: Moved dataset specific functions from file_utilities to dataset_utitlities
    Mar 16, 2026 - KJWH: Updated parse_dataset_info(). 
                            • It can now parse mixed file types 
                            • It now caches dataset information to reduce overhead when working with a large number of files
                            • It validates the dataset by matching it with the default datasets 
    Oct 09, 2026 - KJWH: Updated resolve_dataset_grid() to remove data_type filtering and strictly filter by period codes only.
    Oct 14, 2026 - KJWH: Add the dataset start year to the dataset_defaults() to allow for proper clamping of the climatology_range
    Oct 15, 2026 - KJWH: Added a processing_level to the dataset_grid to distinguish between near-real-time (NRT) and reanalysis (RAN) files
                         Updated resolve_dataset_grid and parse_dataset_info to handle the processing_level
    Oct 19, 2026 - KJWH: Change get_datasets_source to get_datasets_path to avoid confusion with the SOURCE directories
    Dec 08. 2026 - KJWH: Updated resolve_dataset_grid() to resolve grid ambiguity and isolate non-daily outputs:
                            • Excluded SOURCE directories for non-daily periods (unless data_type='SOURCE' is explicitly requested) so stats/climatology outputs only resolve in PRODUCTS.
                            • Added a GLOBAL_ grid preference tie-breaker (with _DAILY and _RAN/_NRT fallbacks) to resolve ambiguity when multiple source grids exist (e.g., BINNED_ vs. GLOBAL_).
                            • Updated data_type filtering to use suffix matching so 'PRODUCTS' matches both PRODUCTS and EDAB_PRODUCTS directories.                   

"""

def dataset_defaults():
    """
    Returns the default/primary version, datatype and main product gridded datasets used in EDAB workflows.

    Parameters:
        No inputs
    
    Returns:
        Dictionary of default dataset specific data types and products
    """

    # The default source data location and product for each dataset
    dataset_info_map = {
        'ACSPO': ('V2.8.1','GLOBAL_2KM', 'SST',2000),
        'ACSPONRT': ('V2.8.1','GLOBAL_2KM', 'SST',2025),
        'AVHRR': ('V5.3','GLOBAL_4KM', 'SST',1981),
        'CORALSST': ('V3.1','GLOBAL_5KM', 'SST',1985),
        'GLOBCOLOUR': ('V4.2.1','GLOBAL_4KM', 'CHL',1997),
        'GLORYS': ('V12','GLOBAL_9KM','BTEMP',1993),
        'MUR': ('V4.1','GLOBAL_1KM', 'SST',2002),
        'OCCCI': ('V6.0','GLOBAL_4KM', 'CHL',1997),
        'OISST': ('V2','GLOBAL_25KM', 'SST',1981),
        'PACE': ('V3.1','GLOBAL_4KM','CHL',2024),
        'MOM6': ('V0.0','NES_9KM','BTEMP',1993)
    }

    return dataset_info_map

def get_default_dataset_product(dataset_name):
    """
    Return the default product (e.g., SST, CHL) for a given dataset.

    Parameters:
        dataset_name (str): Name of the dataset (e.g., 'OCCCI', 'ACSPO').

    Returns:
        The default product name for the specified dataset (str).

    Raises
        KeyError - If the dataset is unknown.
        ValueError - If the dataset entry does not contain a product field.
    """
    info = dataset_defaults()
    if dataset_name not in info:
        raise KeyError(f"Unknown dataset '{dataset_name}'. "
                       f"Available datasets: {list(info.keys())}")
    entry = info[dataset_name]
    if len(entry) < 3:
        raise ValueError(
            f"Dataset '{dataset_name}' does not contain a product entry. "
            f"Expected tuple of length ≥ 3, got: {entry}"
        )
    return entry[2]

def get_datasets_path(preferred=None,verbose=False):
    """
    Checks for the first valid input data directory from a given dictionary.
    
    Parameters:
        preferred (str, optional): A label indicating the preferred data source 
                                   (e.g. 'network', 'laptop', 'server').
        
    Returns:
        str: Path to the first existing data directory.

    Raises:
        FileNotFoundError: If none of the provided directories exist.
    """
    
    dataset_path = env.get("dataset_path")

    # Safety check to ensure the path exists (though env generation already checks this)
    if dataset_path and dataset_path.exists():
        if verbose:
            print(f"✓ Using dataset directory from environment: {dataset_path}")
        # Returning as a string to maintain compatibility with your existing code
        return str(dataset_path)

    raise FileNotFoundError("No valid DATASETS directory found in the provided environment.")

#--------------------------------------------------------------------------------------
def get_dataset_dirs(dataset=None,verbose=True, datasets_dir=None):
    """
    Search for subfolders within a directory and return a dictionary mapping
    folder names to their full paths.

    Parameters:
        root_dir (str): The directory to search.
        verbose (bool): Whether to print status messages.
        datasets_dir (str): Optional datasets directory 

    Returns:
        dict: Dictionary with subfolder names as keys and full paths as values.
              If dataset is provided, returns only its matching subfolders.

    """
    root_dir = datasets_dir if datasets_dir else get_datasets_path(verbose=verbose)
    
    if verbose:
        print(f"🔍 SCANNING ROOT DIRECTORY: {root_dir}")

    dataset_info_map = dataset_defaults()
    results = {}
    for dirpath, dirnames, _ in os.walk(root_dir): 
        for dirname in dirnames:
            if dirname.startswith("SOURCE") or dirname.endswith("PRODUCTS") or dirname.__contains__("EXTRACT"):
                full_path = os.path.join(dirpath, dirname)
               
                # Get top-level dataset name
                relative_parts = os.path.relpath(full_path, root_dir).split(os.sep)
                dataset_name = relative_parts[0] if relative_parts else os.path.basename(root_dir)

                # Skip datasets not in dataset_info_map if no specific dataset is requested
                if not dataset and dataset_name not in dataset_info_map:
                    continue

                # Filter by dataset if specified
                if dataset and dataset_name != dataset:
                    continue
                
                # Initialize nested dict if needed
                if dataset_name not in results:
                    results[dataset_name] = {}

                results[dataset_name][dirname] = full_path
                        
    if dataset:
        if dataset not in results:
            raise ValueError(f"No matching folders found for dataset: {dataset}")
        return results[dataset]

    if verbose:
        print("No dataset specified. Returning available datasets from dataset_info_map.")

    return results

#--------------------------------------------------------------------------------------
def get_dataset_products(dataset, dataset_map=None, verbose=False, datasets_dir=None):
    """
    Searches within the given SOURCE and OUTPUT paths for a dataset,
    organizes the results into:
        {
            source_type: {
                map_type: {
                    product: path
                }
            }
        }

    Parameters:
        dataset (str): Top-level dataset folder name.
        dataset_map (str, optional): Specific map type folder to scan (e.g., 'GLOBAL_4KM_DAILY','NES_2KM_STATS').
        datasets_dir (str): Optional datasets directory

    Returns:
        dict: Nested dictionary grouped by source_type → map_type → product.

            {
                "SOURCE": {
                    "GLOBAL_4KM_DAILY": {
                        "CHL": "/.../GLOBAL_4KM_DAILY/CHL",
                        "RRS": "/.../GLOBAL_4KM_DAILY/RRS"
                    },
                }
                "EDAB_PRODUCTS": {
                    "GLOBAL_4KM_DAILY": {}
                        "PPD": "/.../GLOBAL_4KM_DAILY/PPD",
                    "NES_4KM_DAILY": {}
                        "PSC": "/.../NES_4KM_STATS/PSC",
                    }
                },
                ...
            }
    """
    # First, get all available SOURCE paths
    all_sources = get_dataset_dirs(verbose=False, datasets_dir=datasets_dir)
    
    if dataset not in all_sources:
        print(f"❌ {dataset} not found in available sources.")
        return None
    
    # Extract nested SOURCE and OUTPUT paths
    # Dynamically find the first key containing 'SOURCE' and 'OUTPUT'
    source_data_path = next(
        (path for key, path in all_sources[dataset].items() if "SOURCE" in key),
        None
        )    
    output_data_path = next(
        (path for key, path in all_sources[dataset].items() if "PRODUCTS" in key),
        None
        )    

    if not source_data_path and not output_data_path:
        print(f"❌ No valid SOURCE or OUTPUT path found for '{dataset}'.")
        return None
    
    if not source_data_path:
        if verbose:
            print(f"⚠ No 'SOURCE' path found for '{dataset}' – proceeding with PRODUCTS only.")

    if not output_data_path:
        if verbose:
            print(f"⚠ No 'PRODUCTS' path found for '{dataset}' – proceeding with SOURCE only.")

    results = {}
    
    def scan_data_path(base_path, tag):
        """
        Returns: {map_type: {product: path}}
        """
        tag_results = {}

        for map_type in os.listdir(base_path):
            if map_type.startswith('.'):
                continue

            maptype_path = os.path.join(base_path, map_type)
            if not os.path.isdir(maptype_path):
                continue

            # Filter if user specified a single map type
            if dataset_map and dataset_map not in map_type:
                continue

            products = {
                product: os.path.join(maptype_path, product)
                for product in os.listdir(maptype_path)
                if not product.startswith('.') and os.path.isdir(os.path.join(maptype_path, product))
            }

            if products:
                tag_results[map_type] = products

        return tag_results

    # Scan both folders if available
    # Scan each source key and preserve its label exactly
    has_valid_path = False

    for source_type, base_path in all_sources[dataset].items():
        if not os.path.isdir(base_path):
            continue

        source_results = scan_data_path(base_path, source_type)

        if source_results:
            results[source_type] = source_results
            has_valid_path = True

    if not has_valid_path:
        print(f"❌ No valid SOURCE or OUTPUT path found for '{dataset}'.")
        return None

    return results

def resolve_dataset_grid(dataset_products, prod,
                        data_type=None,
                        default_grid=None,
                        period=None,
                        processing_level=None,
                        verbose=False,
                        provenance_log=None):
    """
    Resolves the appropriate dataset_map folder for a given product within a dataset structure.

    This function searches across all dataset types (e.g., 'SOURCE', 'PRODUCTS') and identifies
    which map folder (e.g., 'NES_4KM_DAILY', 'GLOBAL_4KM_MONTHLY') contains the requested product.
    It supports filtering based on period codes (e.g., 'M', 'D3', 'YEAR').

    Parameters
    ----------
        dataset_products (dict): Nested dictionary of dataset structure returned by get_dataset_products().
                                 Format: {dataset_type: {map_folder: {product: path}}}
        prod (str): The product name to locate (e.g., 'CHL', 'PSC').
        default_grid (str, optional): Default map folder name (e.g., 'GLOBAL_4KM_DAILY'). Used for provenance logging.
        period (str, optional): Period code (e.g., 'D', 'M', 'D3'). 
        processing_level (str, optional): 'NRT' or 'RAN' to distinguish SOURCE data streams.
        verbose (bool, optional): If True, prints resolution steps and decisions.
        provenance_log (dict, optional): Dictionary to append resolution steps for debugging and audit trails.

    Returns
    -------
    tuple
        (dataset_grid, path) if resolved successfully.
        (None, None) if no matching folder is found or ambiguity cannot be resolved.

    Raises
    ------
    ValueError
        If multiple folders contain the product and no resolution strategy succeeds.
    """

    # 1. Gather all grids containing the product
    candidate_grids = []
    for dtype in dataset_products:
        if data_type and dtype != data_type:
            continue
        for grid_key, prod_dict in dataset_products[dtype].items():
            if prod in prod_dict:
                candidate_grids.append((grid_key, prod_dict[prod], dtype))

    if not candidate_grids:
        return None, None
    
    # 2. Prioritize the default_grid if provided
    if default_grid:
        preferred_grids = [g for g in candidate_grids if default_grid in g[0]]
        if preferred_grids:
            candidate_grids = preferred_grids
            if provenance_log is not None:
                provenance_log['resolution_steps'].append(f"Filtered candidates by default_grid='{default_grid}'")
                            
    # 3. STRICTLY filter by period (if provided)
    if period:
        p_info = get_period_info(period) if period else {}
        target_suffix = p_info.get('folder_name', period).upper()
        
        period_grids = []
        for g in candidate_grids:
            grid_name, path, dtype = g
            
            # Non-daily stats/clim outputs live only in PRODUCTS (ignore SOURCE monthly/etc. folders)
            if target_suffix != 'DAILY' and dtype == 'SOURCE' and data_type != 'SOURCE':
                continue
            
            # Match standard ending OR ending followed by _NRT / _RAN
            if grid_name.endswith(f"_{target_suffix}") or \
               grid_name.endswith(f"_{target_suffix}_NRT") or \
               grid_name.endswith(f"_{target_suffix}_RAN"):
                period_grids.append(g)
        
        if period_grids:
            candidate_grids = period_grids
        else:
            # The product exists, but NOT for this period. Return None to trigger creation.
            return None, None

    # 4. Filter by processing_level (NRT or RAN) ONLY for SOURCE files
    if processing_level:
        level_grids = []
        for g in candidate_grids:
            grid_name, path, dtype = g
            if dtype == 'SOURCE':
                if grid_name.endswith(f"_{processing_level.upper()}"):
                    level_grids.append(g)
            else:
                # Ignore processing_level filtering for PRODUCTS
                level_grids.append(g)
                
        if level_grids:
            candidate_grids = level_grids
            if provenance_log is not None:
                provenance_log['resolution_steps'].append(f"Filtered candidates by processing_level='{processing_level}'")

    # 5. Handle any remaining ambiguity
    if len(candidate_grids) > 1:
        # Tie-breaker 1: Default to RAN if both exist for SOURCE and neither was requested
        ran_grids = [g for g in candidate_grids if g[2] == 'SOURCE' and g[0].endswith('_RAN')]
        if ran_grids:
            candidate_grids = ran_grids

    if len(candidate_grids) > 1:
        # Tie-breaker 2: default to DAILY if no specific period was requested
        daily_grids = [g for g in candidate_grids if '_DAILY' in g[0]]
        if daily_grids:
            candidate_grids = [daily_grids[0]]

    if len(candidate_grids) > 1:
        # Raise an error if it still can't be resolved
        grids_found = [g[0] for g in candidate_grids]
        raise ValueError(f"❌ Ambiguous product location: '{prod}' found in multiple grids ({grids_found}). Please specify dataset_grid or processing_level.")
    
    # 6. Return the single exact match (dropping the dtype helper item)
    if verbose:
        print(f"📦 Auto-resolved dataset_grid → {candidate_grids[0][0]}")
    return candidate_grids[0][:2]

def parse_dataset_info(pathlist, base=None, verbose=False):
    """
    Extract structured metadata from a full dataset path.
    
    Parameters:
        path: str, full path to a dataset directory or file
        base: str, optional base path to strip (e.g. from get_datasets_path())
        verbose: bool, if True, prints debugging information about path splitting

    Returns:
        dict: metadata including source name, version, resolution, product

    """

    dataset_info = dataset_defaults()

    if base is None:
        base = get_datasets_path(verbose=False)
    
    base = os.path.abspath(base)
    
    dir_cache = {}
    results = []

    is_single_input = isinstance(pathlist, str)
    paths = [pathlist] if is_single_input else pathlist

    for path in paths:
        # Normalize the path (removes trailing slashes)
        path = os.path.normpath(path)
        
        # Determine if it's a file or directory based on extension
        if os.path.splitext(path)[1]:  
            dirname = os.path.dirname(path)
        else:                          
            dirname = path

        if verbose:
            print(f"\n--- DEBUG parse_dataset_info ---")
            print(f"1. Original path : {path}")
            print(f"2. Base path     : {base}")
            print(f"3. Evaluated dir : {dirname}")

        if dirname not in dir_cache:
            
            # This is the exact line where the magic trick was happening
            abs_dir = os.path.abspath(dirname)
            
            relative = abs_dir[len(base):].lstrip(os.sep) if abs_dir.startswith(base) else abs_dir
            parts = relative.split(os.sep)

            if verbose:
                print(f"4. Abs dir       : {abs_dir}")
                print(f"5. Relative path : {relative}")
                print(f"6. Parsed parts  : {parts}")
                print(f"--------------------------------\n")

            if parts and parts[0].upper() in dataset_info:
                dataset_type = parts[2] if len(parts) > 2 else "UNKNOWN"
                dataset_grid = parts[3] if len(parts) > 3 else "UNKNOWN"

                # Extract processing level for SOURCE datasets
                processing_level = "UNKNOWN"
                if dataset_type == "SOURCE" and dataset_grid != "UNKNOWN":
                    if dataset_grid.endswith("_NRT"):
                        processing_level = "NRT"
                    elif dataset_grid.endswith("_RAN"):
                        processing_level = "RAN"

                dir_cache[dirname] = {
                    "dataset": parts[0] if len(parts) > 0 else "UNKNOWN",
                    "version": parts[1] if len(parts) > 1 else "UNKNOWN",
                    "dataset_type": dataset_type,
                    "dataset_grid": dataset_grid,
                    "processing_level": processing_level,
                    "product": parts[4] if len(parts) > 4 else "UNKNOWN"
                }
            else:
                dir_cache[dirname] = {
                    "dataset": "UNKNOWN",
                    "version": "UNKNOWN",
                    "dataset_type": "UNKNOWN",
                    "dataset_grid": "UNKNOWN",
                    "processing_level": "UNKNOWN",
                    "product": "UNKNOWN"
                }
        results.append(dir_cache[dirname])
        
    return results[0] if is_single_input else results
