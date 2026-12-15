import numpy as np
import xarray as xr
import os
from pathlib import Path

from utilities import bootstrap_environment
env = bootstrap_environment(verbose=False)
from utilities import parse_dataset_info, load_dataset

"""
Purpose:
    CALC_DAYLENGTH computes solar daylength (hours of daylight) from latitude and
    day-of-year, caches reusable (day, lat) lookup grids per dataset grid, and
    broadcasts daylength across 3D (time, lat, lon) xarray grids.

Main Functions:
    - daylength_calculation: Computes daylength in hours for given latitude(s) and day-of-year(s) using solar geometry.
    - get_daylength: Loads or computes and caches a 366-day x latitude daylength grid for a target dataset, optionally subsetting by day-of-year.
    - get_daylength_grid: Broadcasts daylength values to match the full (time, lat, lon) dimensions of an input dataset.

Helper Functions:
    - _validate_daylength_grid: Verifies that a cached or computed daylength Dataset contains all 366 days and the 'daylength' variable.

Copyright:
    Copyright (C) 2026, Department of Commerce, National Oceanic and Atmospheric Administration, National Marine Fisheries Service,
    Northeast Fisheries Science Center, Narragansett Laboratory.
    This software may be used, copied, or redistributed as long as it is not sold and this copyright notice is reproduced on each copy made.
    This routine is provided AS IS without any express or implied warranties whatsoever.

Author:
    This program was written on December 14, 2026 by Kimberly J. W. Hyde, Northeast Fisheries Science Center | NOAA Fisheries | U.S. Department of Commerce, 28 Tarzwell Dr, Narragansett, RI 02882

Modification History:
    Dec 14, 2026 - KJWH: Standardized module header, added missing _validate_daylength_grid() docstring,
                         updated all function docstrings (Purpose, Input Parameters, Returns, Examples),
                         and added numbered within-function comments to match NOAA/NEFSC documentation style.
"""


# --- VALIDATION & CORE SOLAR GEOMETRY ---

def _validate_daylength_grid(ds):
    """
    Purpose:
        Validates that a daylength xarray Dataset contains the 'daylength' variable
        and covers all 366 days of the year (leap year inclusive).

    Input Parameters:
        ds (xr.Dataset): Daylength Dataset to validate.

    Returns:
        None: Raises AssertionError if any structural check fails.
    """
    assert "daylength" in ds, "Missing 'daylength' variable in dataset."
    assert ds["day"].max() == 366, "Dataset must include all 366 days (leap year inclusive)."
    assert ds["daylength"].shape[0] == 366, "'daylength' must have 366 entries along the day axis."


def daylength_calculation(latitude,doy):
    """
    Purpose:
        Computes daylength (hours of daylight) for given latitude(s) and day-of-year(s)
        using solar declination geometry.

    Input Parameters:
        latitude (float or np.ndarray): Latitude(s) in decimal degrees (-90 to 90).
        doy (int or np.ndarray): Day-of-year(s), 1 to 366.

    Returns:
        np.ndarray: Daylength in hours.

    Examples:
        # Compute daylength at 41.5 N on day-of-year 172 (summer solstice)
        hours = daylength_calculation(41.5, 172)
    """
    # 1. Normalize inputs to NumPy arrays and validate shapes/bounds
    if not isinstance(doy,np.ndarray):
        doy = np.array(doy,dtype=float)

    if not isinstance(latitude,np.ndarray):
        latitude = np.array(latitude,dtype=float)

    if doy.size > 1 and latitude.size > 1 and doy.size != latitude.size:
        raise ValueError("Input latitude and DOY arrays must have the same length when both are arrays.")

    if np.any((doy < 1) | (doy > 366)):
        raise ValueError("DOY must be between 1 and 366.")

    if np.any((latitude < -90.0) | (latitude > 90.0)):
        raise ValueError("Latitude must be between -90 and 90 degrees.")

    # 2. Compute solar declination and hour-angle cosine
    dtor = np.pi/180.0 # Convert degrees to radians
    angle = dtor * 360.0 * (doy-1)/365.25 # Using 365.25 to account for leap years

    declination = (0.39637 - 22.9133*np.cos(angle)
                   + 4.02543*np.sin(angle)
                   -0.3872*np.cos(2*angle)
                   +0.052*np.sin(2*angle))

    radians = -1.0 * np.tan(latitude * dtor) * np.tan(declination * dtor)
    radians = radians.clip(min=-1.0, max=1.0)  # Clamp for polar day/night extremes

    # 3. Convert to daylight hours
    factor = 0.133333
    day_length = factor * np.arccos(radians) / dtor

    return day_length


# --- CACHED LOOKUP & 3D GRID BROADCASTING ---

def get_daylength(latitude_grid_path, daylength_dir=None,dayofyear=None):
    """
    Purpose:
        Loads (from cache) or computes and caches daylength (hours of daylight) for
        each day of the year (1-366) and each latitude in the target input grid.

    Input Parameters:
        latitude_grid_path (str or Path): Path to an input NetCDF file or directory
            containing the target latitude grid.
        daylength_dir (str or Path, optional): Directory used to cache computed daylength
            NetCDF files. Defaults to `env["workflow_resources"] / "daylength"`. Default is None.
        dayofyear (int, list of int, np.ndarray, or xr.DataArray, optional): Specific
            day-of-year(s) to extract. If None, returns the full (day, lat) DataArray. Default is None.

    Returns:
        xr.DataArray: Daylength values in hours with shape depending on `dayofyear`:
            (lat,) for a single day, (day, lat) for multiple days or None, or
            (time, lat) when `dayofyear` is a DataArray with a time dimension.

    Examples:
        # Retrieve daylength for DOY 150 matching an OC-CCI grid file
        dl = get_daylength("/path/to/D_20240530-NWA-OCCCI-CHL.nc", dayofyear=150)
    """
    # 1. Validate path and resolve cache directory and filename
    if not isinstance(latitude_grid_path, (str, Path)):
        raise TypeError("latitude_grid_path must be a string or Path object.")

    if not daylength_dir:
        pypath = env["workflow_resources"]
        daylength_dir = Path(pypath) / "daylength"
    os.makedirs(daylength_dir, exist_ok=True)

    try:
        str_path = str(latitude_grid_path)
        target_parser = parse_dataset_info(str_path)
        target_label = f"{target_parser.get('dataset', 'UNKNOWN')}_{target_parser.get('dataset_grid', 'UNKNOWN')}"
    except Exception as e:
        print(f"⚠️ DEBUG Target Label Error: {e}")
        target_label = "CUSTOM_GRID"

    cache_path = Path(daylength_dir) / f"daylength_{target_label}.nc"

    # 2. Load cached daylength grid or compute and save it
    if cache_path.exists():
        da = xr.open_dataset(cache_path)
    else:
        if os.path.isdir(latitude_grid_path):
            lat_ds = xr.open_mfdataset(os.path.join(latitude_grid_path,'*.nc'), combine='by_coords')
        else:
            lat_ds = xr.open_dataset(latitude_grid_path)

        latitudes = lat_ds["lat"].values
        days = np.arange(1, 367)

        daylength = np.empty((366, len(latitudes)))
        for i, doy_val in enumerate(days):
            daylength[i, :] = daylength_calculation(latitudes, doy_val)

        da = xr.Dataset(
            {"daylength": (["day", "lat"], daylength)},
            coords={"day": days, "lat": latitudes}
        )
        da.attrs["units"] = "hours"
        da.attrs["description"] = "Daylength computed from solar geometry"

        da.to_netcdf(cache_path)
        print(f"💾 Cached daylength grid: {cache_path}")

    # 3. Validate cached/computed dataset structure
    try:
        _validate_daylength_grid(da)
    except AssertionError as e:
        raise ValueError(f"Invalid daylength dataset: {e}")

    # 4. Return full grid or subset to requested day(s) of year
    if dayofyear is None:
        return da["daylength"]
    else:
        valid_days = da["day"].values
        if isinstance(dayofyear, (np.ndarray, xr.DataArray)):
            dayofyear = xr.where(dayofyear > valid_days.max(), valid_days.max(), dayofyear)
        elif isinstance(dayofyear, int):
            dayofyear = min(dayofyear, valid_days.max())

        return da.sel(day=dayofyear)["daylength"]


def get_daylength_grid(latitude_grid_path):
    """
    Purpose:
        Broadcasts cached/computed daylength values to match the full 3D
        (time, lat, lon) shape of an input NetCDF dataset or directory.

    Input Parameters:
        latitude_grid_path (str or Path): Path to an input NetCDF file or directory
            containing 'time', 'lat', and 'lon' coordinates.

    Returns:
        xr.DataArray: Daylength values in hours with dimensions ('time', 'lat', 'lon').

    Examples:
        # Build a 3D daylength grid aligned with a daily satellite file
        dl_3d = get_daylength_grid("/path/to/D_20240530-NWA-OCCCI-CHL.nc")
    """
    # 1. Load 2D (day, lat) daylength lookup and open reference dataset
    daylength_ds = get_daylength(latitude_grid_path)

    if os.path.isdir(latitude_grid_path):
        input_ds = xr.open_mfdataset(os.path.join(latitude_grid_path,'*.nc'), combine='by_coords')
    else:
        input_ds = xr.open_dataset(latitude_grid_path)

    # 2. Extract coordinates and map each timestamp to day-of-year
    time = input_ds["time"]
    lat = input_ds["lat"]
    lon = input_ds["lon"]

    doy = xr.DataArray(time.dt.dayofyear, dims="time")

    # 3. Select per-day daylength and broadcast across longitude
    daylength_per_day = daylength_ds.sel(day=doy)
    daylength_3d = daylength_per_day.expand_dims(lon=lon).transpose("time", "lat", "lon")

    return daylength_3d
