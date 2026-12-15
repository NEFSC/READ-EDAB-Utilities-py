import os
import hashlib
import glob
import xarray as xr
from pathlib import Path
import numpy as np
import pandas as pd

from utilities import bootstrap_environment
env = bootstrap_environment(verbose=False)

from utilities import parse_dataset_info
from utilities import get_dates

"""
Purpose:
    MAP_UTILITIES is a collection of utility functions for spatial data manipulation, including regional bounding box subsetting, dynamic xarray chunking, and grid interpolation (regridding) utilizing xESMF.

Main Functions:
    - map_subset_defaults: Returns the default longitude and latitude coordinate boundaries for predefined regions (e.g., NWA, NES, GLOBAL).
    - subset_dataset: Crops an xarray Dataset or DataArray spatially using the predefined regional bounding boxes.
    - get_regrid_weights: Uses xESMF to generate and cache interpolation weight matrices based on source and target grids.
    - regrid_dataset: Applies an xESMF weight matrix to regrid selected variables from a source dataset onto a target grid.
    - regrid_wrapper: Orchestrates the complete regridding pipeline (loading data, subsetting spatially/temporally, generating weights, and regridding).

Helper Functions:
    - compute_dynamic_chunks: Calculates optimal chunk sizes across spatial dimensions for xarray datasets to maintain Dask performance.
    - hash_grid: Generates a unique MD5 hash for coordinate arrays to create reproducible and collision-proof weight filenames.
    - load_dataset: Robustly loads single or multiple NetCDF files into an xarray dataset using strict coordinate concatenation rules.

Copyright:
    Copyright (C) 2026, Department of Commerce, National Oceanic and Atmospheric Administration, National Marine Fisheries Service,
    Northeast Fisheries Science Center, Narragansett Laboratory.
    This software may be used, copied, or redistributed as long as it is not sold and this copyright notice is reproduced on each copy made.
    This routine is provided AS IS without any express or implied warranties whatsoever.

Author:
    This program was written on August 01, 2025 by Kimberly J. W. Hyde, Northeast Fisheries Science Center | NOAA Fisheries | U.S. Department of Commerce, 28 Tarzwell Dr, Narragansett, RI 02882

Modification History:
    Aug 01, 2025 - KJWH: Initial code written.
                         Added gridding functions.
    Sep 03, 2025 - KJWH: Now regridding in batches.
    Sep 12, 2025 - KJWH: Changed gridding_utilities.py to mapping_utilities.py.
                         Added a subsetting function.
    Apr 17, 2026 - KJWH: Changed the max latitude of the NES map from 46.0 to 47.0.
    May 04, 2026 - KJWH: Added latitude/lat and longitude/lon dataset coordinate name checks.
                         Updated the regridding chunks.
    May 20, 2026 - KJWH: Changed name from mapping_utilities.py to map_utilities.py.
    Jul 28, 2026 - KJWH: Moved the import xesmf to be inside the regridding function.
    Aug 18, 2026 - KJWH: xr.open_mfdataset now using combine and concat_dim inputs.
    Aug 20, 2026 - KJWH: Updated how the lat/lon values are handled when subsetting.
    Oct 16, 2026 - KJWH: Changed the output regrid weights file name.
                         Now subsetting to the map_subset before regridding.
    Nov 09, 2026 - KJWH: Added additional print statements to track regridding.
                         Forcing coordinates into memory for xESMF.
                         Closing the input file.
                         Renamed the output regridded weight file.
    Nov 10, 2026 - KJWH: Updated load_dataset() to enforce coords='minimal' in the xarray.open_mfdataset arguments, resolving coordinate concatenation conflicts (and removed join/compat overrides that were fighting perfectly aligned grid data).
                         Forced eager evaluation of spatial coordinates (lat and lon.compute()) in regrid_dataset() to prevent xESMF crashes caused by lazy Dask arrays.
                         Fixed a 32-bit integer overflow memory crash by ensuring map_subset is correctly passed down from regrid_wrapper() to get_regrid_weights(), enforcing spatial cropping before matrix generation.
                         Appended the map_subset label to the output NetCDF filename in get_regrid_weights() to prevent global and regional weight matrices from overwriting each other in the cache.
                         Added target_ds.close() at the end of regrid_wrapper() to release file locks and free memory once the grid template is extracted.
                         Updated history and documentation.
    Dec 14, 2026 - KJWH: Standardized module header (Copyright, Modification History) and all function docstrings
                         (Purpose, Input Parameters, Returns, Examples) to match NOAA/NEFSC documentation style.
"""

def map_subset_defaults():
    """
    Purpose:
        Returns the default latitude and longitude bounding boxes for predefined
        spatial map subsets ('NES', 'NWA', 'GLOBAL').

    Input Parameters:
        None

    Returns:
        dict: Nested dictionary mapping region keys (str) to dicts with keys
            'lat_min', 'lat_max', 'lon_min', and 'lon_max'.

    Examples:
        # Retrieve NWA bounding box coordinates
        bounds = map_subset_defaults()["NWA"]
    """

    # The default source data location and product for each dataset
    subset_map_info = {
        'NES': {'lat_min':34.0,'lat_max':47.0,'lon_min':-79.0,'lon_max':-61.0},
        'NWA': {'lat_min':22.5,'lat_max':48.5,'lon_min':-82.5,'lon_max':-51.5},
        'GLOBAL': {'lat_min':-90.0,'lat_max':90.0,'lon_min':-180.0,'lon_max':-180.0}
    }

    return subset_map_info

def subset_dataset(ds, region, lat_name="lat", lon_name="lon"):
    """
    Purpose:
        Spatially subsets an xarray Dataset or DataArray to a predefined regional
        bounding box from `map_subset_defaults()`, handling descending latitudes
        and 0-360 longitude wraparound automatically.

    Input Parameters:
        ds (xr.Dataset or xr.DataArray): Input gridded dataset or data array to crop.
        region (str): Region key from `map_subset_defaults()` (e.g., 'NES', 'NWA').
        lat_name (str, optional): Name of the latitude coordinate/dimension in `ds`. Default is 'lat'.
        lon_name (str, optional): Name of the longitude coordinate/dimension in `ds`. Default is 'lon'.

    Returns:
        xr.Dataset or xr.DataArray: Spatially subsetted xarray object.

    Examples:
        # Crop a global dataset to the Northwest Atlantic (NWA) region
        ds_nwa = subset_dataset(ds, region="NWA")
    """
    bounds = map_subset_defaults().get(region)
    if bounds is None:
        raise ValueError(f"Region '{region}' not found in subset map.")

    lat_min, lat_max = bounds["lat_min"], bounds["lat_max"]
    lon_min, lon_max = bounds["lon_min"], bounds["lon_max"]

    sel_kwargs = {}

    # 1. Handle Latitude (if it exists in the dataset)
    if lat_name in ds.coords or lat_name in ds.dims:
        lat_vals = ds[lat_name].values
        if lat_vals[0] > lat_vals[-1]:  # descending
            sel_kwargs[lat_name] = slice(lat_max, lat_min)
        else:  # ascending
            sel_kwargs[lat_name] = slice(lat_min, lat_max)

    # 2. Handle Longitude (if it exists in the dataset)
    if lon_name in ds.coords or lon_name in ds.dims:
        # Handle longitude wraparound if needed
        if ds[lon_name].max() > 180:
            lon_min = (lon_min + 360) if lon_min < 0 else lon_min
            lon_max = (lon_max + 360) if lon_max < 0 else lon_max
        sel_kwargs[lon_name] = slice(lon_min, lon_max)

    # 3. Safely subset only the dimensions that exist
    return ds.sel(**sel_kwargs)

def compute_dynamic_chunks(ds: xr.Dataset, target_chunks: int = 32) -> dict:
    """
    Purpose:
        Computes balanced spatial Dask chunk sizes for an xarray Dataset, targeting
        approximately `target_chunks` total spatial chunks while preserving full
        chunking along non-spatial dimensions (e.g., 'time').

    Input Parameters:
        ds (xr.Dataset): Input xarray Dataset containing 2 spatial dimensions (lat/lon).
        target_chunks (int, optional): Approximate number of spatial chunks to create. Default is 32.

    Returns:
        dict: Dictionary mapping each dimension name in `ds` to its computed chunk size (int).
    """
    dims = list(ds.dims)
    shape = tuple(ds.sizes[dim] for dim in dims)

    # Default to full chunk along non-spatial dims
    chunks = {}

    # Identify spatial dims (assumes lat/lon naming)
    spatial_dims = [dim for dim in dims if dim.lower() in ("lat", "latitude", "lon", "longitude")]

    if len(spatial_dims) != 2:
        raise ValueError(f"Expected 2 spatial dimensions, got {spatial_dims}")

    lat_dim, lon_dim = spatial_dims
    lat_size, lon_size = ds.sizes[lat_dim], ds.sizes[lon_dim]

    spatial_total = lat_size * lon_size
    chunk_area = spatial_total // target_chunks
    aspect_ratio = lon_size / lat_size

    chunk_lat = int((chunk_area / aspect_ratio) ** 0.5)
    chunk_lon = int(chunk_area / chunk_lat)

    chunks[lat_dim] = min(chunk_lat, lat_size)
    chunks[lon_dim] = min(chunk_lon, lon_size)

    # Preserve full chunking for other dims (e.g. time)
    for dim in dims:
        if dim not in chunks:
            chunks[dim] = ds.sizes[dim]

    return chunks

def hash_grid(ds):
    """
    Purpose:
        Generates a deterministic MD5 hash from a dataset's 'lat' and 'lon' coordinate
        arrays to create collision-free regridding weight filenames.

    Input Parameters:
        ds (xr.Dataset): Dataset containing 'lat' and 'lon' coordinates.

    Returns:
        str: Hexadecimal MD5 hash string representing the dataset's spatial grid.
    """
    lat = ds["lat"].values
    lon = ds["lon"].values
    key = f"{lat.tobytes()}{lon.tobytes()}"
    return hashlib.md5(key.encode()).hexdigest()
    
def load_dataset(path_or_paths):
    """
    Purpose:
        Loads a single NetCDF file, a directory of NetCDF files, or a list of file
        paths into an `xarray.Dataset` using consistent coordinate concatenation settings.

    Input Parameters:
        path_or_paths (str, Path, list, or tuple): Path to a single `.nc` file, a directory
            containing `.nc` files, or a list/tuple of `.nc` file paths.

    Returns:
        xr.Dataset: Loaded xarray Dataset.

    Examples:
        # Load a list of daily NetCDF files along the time dimension
        ds = load_dataset(nc_files)
    """
    mf_kwargs = {
        'combine': 'nested',
        'concat_dim': 'time',
        'compat': 'override',
        'coords': 'minimal',
        'data_vars': 'minimal', # Silences the warning and speeds up dataset combination
        'parallel': True   # Use multithreading to read NetCDF headers instantly
    }

    if isinstance(path_or_paths, (list, tuple)):
        # List of files
        try:
            return xr.open_mfdataset(path_or_paths, **mf_kwargs)
        except ValueError:
            # Fallback just in case the files are structured completely differently
            return xr.open_mfdataset(path_or_paths, combine='by_coords', parallel=True, compat='override', coords='minimal', data_vars='minimal')

    if os.path.isfile(path_or_paths) and path_or_paths.endswith(".nc"):
        # Single file
        return xr.open_dataset(path_or_paths)

    if os.path.isdir(path_or_paths):
        # Directory of files
        nc_files = sorted(glob.glob(os.path.join(path_or_paths, "*.nc")))
        if not nc_files:
            raise FileNotFoundError(f"No NetCDF files found in directory: {path_or_paths}")
        return xr.open_mfdataset(nc_files, combine='by_coords')

    raise ValueError(f"Invalid input: {path_or_paths}")

def get_regrid_weights(target_path, source_path,
                       weights_dir=None,
                       method='bilinear',
                       overwrite=False, 
                       target_label=None,
                       source_label=None,
                       map_subset=None
):
    """
    Purpose:
        Generates (or retrieves from cache) an xESMF regridding weights NetCDF file
        mapping a source grid onto a target grid, optionally subsetting both grids
        to `map_subset` before building the weight matrix.

    Input Parameters:
        target_path (str, Path, or list): Path(s) to the target grid dataset.
        source_path (str, Path, or list): Path(s) to the source grid dataset.
        weights_dir (str or Path, optional): Directory to cache weight files.
            Defaults to `env["workflow_resources"] / "regrid_weights"`. Default is None.
        method (str, optional): xESMF interpolation method (e.g., 'bilinear', 'nearest_s2d').
            Default is 'bilinear'.
        overwrite (bool, optional): If True, regenerates the weights file even if it exists. Default is False.
        target_label (str, optional): Custom label for the target grid in the weights filename. Default is None.
        source_label (str, optional): Custom label for the source grid in the weights filename. Default is None.
        map_subset (str, optional): Regional subset key (e.g., 'NWA', 'NES') applied before
            generating weights. Default is None.

    Returns:
        str: Full file path to the cached or newly generated xESMF weights NetCDF file.

    Examples:
        # Generate or load bilinear weights from ACSPO SST to OC-CCI CHL on the NWA grid
        w_file = get_regrid_weights(chl_file, sst_file, map_subset="NWA")
    """
    import xesmf as xe

    # Get the output directory for the weight files
    if not weights_dir:
        pypath = env["workflow_resources"]
        weights_dir = Path(pypath) / "regrid_weights"
    os.makedirs(weights_dir, exist_ok=True)

    if target_label is None:
        try:
            t_path = target_path[0] if isinstance(target_path, (list, tuple)) else target_path
            target_parser = parse_dataset_info(t_path)
            target_label = f"{target_parser.get('dataset', 'UNKNOWN')}_{target_parser.get('dataset_grid', 'UNKNOWN')}_{target_parser.get('product', 'UNKNOWN')}"        
        except Exception:
            target_label = f"CUSTOM_TARGET"

    if source_label is None: 
        try:
            s_path = source_path[0] if isinstance(source_path, (list, tuple)) else source_path
            source_parser = parse_dataset_info(s_path)
            source_label = f"{source_parser.get('dataset', 'UNKNOWN')}_{source_parser.get('dataset_grid', 'UNKNOWN')}_{source_parser.get('product', 'UNKNOWN')}"      
        except Exception:
            source_label = "CUSTOM_SOURCE"  # <-- Typo here!
    
    # If a list of multiples of files is passed, just open the first one to extract the grid.
    if isinstance(target_path, (list, tuple)):
        target_eval_path = target_path[0]
    else:
        target_eval_path = target_path
        
    if isinstance(source_path, (list, tuple)):
        source_eval_path = source_path[0]
    else:
        source_eval_path = source_path
        
    target_ds = load_dataset(target_eval_path)
    source_ds = load_dataset(source_eval_path)

    if 'latitude' in target_ds.coords: target_ds = target_ds.rename({'latitude': 'lat', 'longitude': 'lon'})
    if 'latitude' in source_ds.coords: source_ds = source_ds.rename({'latitude': 'lat', 'longitude': 'lon'})

    # Spatially subset BEFORE creating the weights matrix!
    if map_subset:
        print(f"🛠️ Subsetting the datasets to the {map_subset} map")
        target_ds = subset_dataset(target_ds, map_subset)
        source_ds = subset_dataset(source_ds, map_subset)
  
    if "lat" not in target_ds or "lon" not in target_ds:
        raise ValueError("Target dataset must include 'lat' and 'lon' coordinates.")
    if "lat" not in source_ds or "lon" not in source_ds:
        raise ValueError(f"Source dataset {source_path} missing lat/lon coordinates.")

    source_hash = hash_grid(source_ds)
    target_hash = hash_grid(target_ds)
    region_label = map_subset if map_subset else "GLOBAL"
    weights_file = os.path.join(weights_dir, f"regrid_weights_{region_label}_for_{source_label}_{source_hash}_to_{target_label}_{target_hash}.nc")
    
    if overwrite or not os.path.exists(weights_file):
        target_grid = target_ds[["lat", "lon"]]
        
        print(f"🛠️ Creating weights file: {weights_file}")
        print("(⏳ This step may take several minutes, but will only need to be done once for a given dataset combination.⏳)")
        regridder = xe.Regridder(source_ds, target_grid, method, filename=weights_file, reuse_weights=False)
        regridder.to_netcdf(weights_file) # 💾 Save the weights file
    
    return weights_file

def regrid_dataset(
    weights_file,
    source_ds: xr.Dataset,
    target_ds: xr.Dataset,
    method: str = "bilinear",
    variables: list[str] = None
) -> xr.Dataset:
    """
    Purpose:
        Regrids selected variables from `source_ds` onto the spatial grid of `target_ds`
        using a precomputed xESMF weights file, preserving variable attributes and
        applying dynamic post-regrid Dask chunking.

    Input Parameters:
        weights_file (str or Path): Path to the precomputed xESMF weights NetCDF file.
        source_ds (xr.Dataset): Source dataset to regrid.
        target_ds (xr.Dataset): Target dataset whose spatial grid defines the output.
        method (str, optional): xESMF interpolation method (e.g., 'bilinear', 'nearest_s2d').
            Default is 'bilinear'.
        variables (str or list of str, optional): Specific data variable(s) to regrid.
            If None, regrids all `source_ds.data_vars`. Default is None.

    Returns:
        xr.Dataset: Regridded xarray Dataset aligned to `target_ds` coordinates.

    Examples:
        # Regrid SST onto the OC-CCI grid using cached weights
        sst_regridded = regrid_dataset(w_file, source_ds=sst_ds, target_ds=chl_ds, variables=["sea_surface_temperature"])
    """

    import xesmf as xe

    if weights_file is None:
        raise ValueError("Weights file is required to regrid the data.")
    
    # Get the source data variables
    if variables is None:
        variables = list(source_ds.data_vars)
    elif isinstance(variables, str):
        variables = [variables]
    elif not isinstance(variables, (list, tuple)):
        raise TypeError(f"`variables` must be a list of strings, not {type(variables).__name__}")

    target_grid = target_ds[["lat", "lon"]]
    if any(dim in target_ds.chunks and target_ds.chunks[dim] is not None for dim in target_ds.dims):
        target_chunks = {
            dim: target_ds.chunks[dim][0] if dim in target_ds.chunks else None
            for dim in target_ds.dims}
    else:
        target_chunks = compute_dynamic_chunks(target_ds)

    # Force coordinates into memory. xESMF crashes if lat/lon are lazy Dask arrays!
    source_ds['lat'] = source_ds['lat'].compute()
    source_ds['lon'] = source_ds['lon'].compute()
    target_grid['lat'] = target_grid['lat'].compute()
    target_grid['lon'] = target_grid['lon'].compute()

    # Consolidate spatial chunks before regridding to stop Dask graph explosion!
    spatial_dims = [dim for dim in source_ds.dims if dim in ['lat', 'lon', 'latitude', 'longitude']]
    if spatial_dims:
        source_ds = source_ds.chunk({dim: -1 for dim in spatial_dims})

    regridder = xe.Regridder(source_ds, target_grid, method, filename=weights_file, reuse_weights=True)

    # 2. Regrid variables
    regridded = xr.Dataset()
    for var in variables:
        regridded_var = regridder(source_ds[var])  # Don't pre-chunk source
        
        # Filter chunks so they are only applied them to dimensions this variable actually has
        valid_chunks = {dim: target_chunks[dim] for dim in regridded_var.dims if dim in target_chunks}
        regridded_var = regridded_var.chunk(valid_chunks)  # 
        
        #regridded_var = regridded_var.chunk(target_chunks)  # Apply target chunking here
        regridded_var.attrs.update(source_ds[var].attrs)
        regridded[var] = regridded_var

    # 3. Add missing coords
    for coord in target_ds.coords:
        if coord not in regridded.coords:
            regridded[coord] = target_ds[coord]

    # 4. Apply dynamic chunking AFTER regridding
    valid_global_chunks = {dim: target_chunks[dim] for dim in regridded.dims if dim in target_chunks}
    regridded = regridded.chunk(valid_global_chunks)

    # 5. Copy global attrs
    regridded.attrs.update(target_ds.attrs)
    return regridded

def regrid_wrapper(target_path, source_path, source_vars=None, daterange=None, map_subset=None):
    """
    Purpose:
        End-to-end wrapper that generates or loads xESMF regridding weights, opens
        source and target datasets, optionally subsets spatially (`map_subset`) and
        temporally (`daterange`), and returns the regridded xarray Dataset.

    Input Parameters:
        target_path (str, Path, or list): Path to target dataset (file, directory, or list of files).
        source_path (str, Path, or list): Path to source dataset (file, directory, or list of files).
        source_vars (str or list of str, optional): Variable name(s) to regrid.
            Regrids all variables if None. Default is None.
        daterange (tuple or list, optional): Date range specification passed to `get_dates()`
            to temporally subset `source_ds`. Default is None.
        map_subset (str, optional): Regional subset key (e.g., 'NWA', 'NES') applied prior
            to weight generation and regridding. Default is None.

    Returns:
        xr.Dataset: Regridded xarray Dataset aligned to the target grid.

    Examples:
        # Regrid ACSPO SST to OC-CCI CHL grid over NWA for 2024
        ds_out = regrid_wrapper(chl_file, sst_files, source_vars=["sea_surface_temperature"], map_subset="NWA")
    """

    # 1. Get the weights file
    weight_file = get_regrid_weights(target_path, source_path, map_subset=map_subset)

    # 2. Open the datasets
    if isinstance(target_path, (list, tuple)):
        # Only the first target_ds is needed as a grid template. 
        target_eval_path = target_path[0]
    else:
        target_eval_path = target_path
            
    target_ds = load_dataset(target_eval_path)
    
    # Load the full source path to perform the actual data extraction and regridding
    source_ds = load_dataset(source_path)

    if 'latitude' in target_ds.coords: target_ds = target_ds.rename({'latitude': 'lat', 'longitude': 'lon'})
    if 'latitude' in source_ds.coords: source_ds = source_ds.rename({'latitude': 'lat', 'longitude': 'lon'})

    # Spatially subset the actual arrays BEFORE they are regridded
    if map_subset:
        target_ds = subset_dataset(target_ds, map_subset)
        source_ds = subset_dataset(source_ds, map_subset)
    
    # 3 Subset dataset by time (daterange) and products if needed    
    if daterange:
        dates = get_dates(daterange,day_format='datetime')
        source_ds = source_ds.sel(time=dates,method='nearest',tolerance=np.timedelta64(1, 'D'))
        
    if source_vars:
        source_ds = source_ds[source_vars]

    # 4. Regrid datasets
    regridded_ds = regrid_dataset(weights_file=weight_file,target_ds=target_ds,source_ds=source_ds,variables=source_vars)
    # Safely close the target dataset as it was only needed for the grid template
    try:
        target_ds.close()
    except:
        pass

    return regridded_ds