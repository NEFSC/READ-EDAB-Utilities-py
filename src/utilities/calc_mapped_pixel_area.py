import numpy as np
import xarray as xr
from pyproj import Geod
from joblib import Parallel, delayed
from utilities import bootstrap_environment

env = bootstrap_environment(verbose=False)

"""
Purpose:
    CALC_MAPPED_PIXEL_AREA computes geodesic pixel areas (in km^2) on the WGS84
    ellipsoid for 1D or 2D mapped latitude/longitude grids.

Main Functions:
    - pixel_area: Computes full-resolution geodesic pixel areas in km^2 as an xarray DataArray.

Helper Functions:
    - None

Copyright:
    Copyright (C) 2026, Department of Commerce, National Oceanic and Atmospheric Administration, National Marine Fisheries Service,
    Northeast Fisheries Science Center, Narragansett Laboratory.
    This software may be used, copied, or redistributed as long as it is not sold and this copyright notice is reproduced on each copy made.
    This routine is provided AS IS without any express or implied warranties whatsoever.

Author:
    This program was written on July 08, 2025 by Kimberly J. W. Hyde, Northeast Fisheries Science Center | NOAA Fisheries | U.S. Department of Commerce, 28 Tarzwell Dr, Narragansett, RI 02882

Modification History:
    Jul 08, 2025 - KJWH: Initial code written and adapted from IDL code maps_pixearea.pro.
    Jul 16, 2025 - KJWH: Updated to work with 1D and 2D input arrays.
    Dec 14, 2026 - KJWH: Standardized module header, function docstring (added land_mask and Examples),
                         and numbered within-function comments to match NOAA/NEFSC documentation style.
"""


def pixel_area(lat, lon, land_mask=None):
    """
    Purpose:
        Computes geodesic pixel area (in km^2) using the WGS84 ellipsoid from 1D or 2D
        latitude and longitude coordinate arrays, returning a full-resolution xarray DataArray.

    Input Parameters:
        lat (np.ndarray): Latitude coordinate array (1D or 2D).
        lon (np.ndarray): Longitude coordinate array (1D or 2D), matching the dimensionality of `lat`.
        land_mask (np.ndarray or xr.DataArray, optional): Optional boolean/numeric land mask
            matching the 2D (n_lat, n_lon) grid shape. Default is None.

    Returns:
        xr.DataArray: Geodesic pixel area in square kilometers (km^2) with dimensions
            ('lat', 'lon') and name 'pixel_area_km2'.

    Examples:
        # Compute pixel areas for a 1D lat/lon grid from an xarray Dataset
        area_da = pixel_area(ds["lat"].values, ds["lon"].values)
    """
    geod = Geod(ellps="WGS84")

    # 1. Expand lat/lon to 2D grid if 1D coordinate vectors are provided
    if lat.ndim == 1 and lon.ndim == 1:
        lat2d, lon2d = np.meshgrid(lat, lon, indexing="ij")

        # Estimate pixel edge coordinates
        lat_edges = (lat[:-1] + lat[1:]) / 2
        lon_edges = (lon[:-1] + lon[1:]) / 2

        lat_bounds = np.concatenate(([lat[0] - (lat_edges[0] - lat[0])], lat_edges, [lat[-1] + (lat[-1] - lat_edges[-1])]))
        lon_bounds = np.concatenate(([lon[0] - (lon_edges[0] - lon[0])], lon_edges, [lon[-1] + (lon[-1] - lon_edges[-1])]))

        lat_b, lon_b = np.meshgrid(lat_bounds, lon_bounds, indexing="ij")
    elif lat.ndim == 2 and lon.ndim == 2:
        lat2d = lat
        lon2d = lon
    else:
        raise ValueError("Latitude and longitude arrays must be either both 1D or both 2D.")

    # 2. Initialize interior pixel area array
    n_lat = lat2d.shape[0]
    n_lon = lat2d.shape[1]
    n_pixel_lat = lat2d.shape[0] - 1
    n_pixel_lon = lat2d.shape[1] - 1

    area_km2 = np.empty((n_pixel_lat, n_pixel_lon))

    # 3. Validate and align optional land mask
    if land_mask is not None:
        if hasattr(land_mask, "values"):
            land_mask = land_mask.values

        if land_mask.shape == (n_lat, n_lon):
            mask_pixel = land_mask[:n_pixel_lat, :n_pixel_lon]
        else:
            raise ValueError("land_mask shape must match lat/lon grid shape.")
    else:
        mask_pixel = np.zeros((n_pixel_lat, n_pixel_lon), dtype=bool)

    # Worker helper to compute geodesic area for a single grid cell
    def compute_pixel_area(i, j):
        lats_box = [lat2d[i, j], lat2d[i, j + 1], lat2d[i + 1, j + 1], lat2d[i + 1, j]]
        lons_box = [lon2d[i, j], lon2d[i, j + 1], lon2d[i + 1, j + 1], lon2d[i + 1, j]]
        area, _ = geod.polygon_area_perimeter(lons_box, lats_box)
        return i, j, abs(area) / 1e6  # km^2

    # 4. Run geodesic area calculations in parallel across all interior cells
    tasks = [(i, j) for i in range(lat2d.shape[0] - 1) for j in range(lon2d.shape[1] - 1)]
    results = Parallel(n_jobs=-1)(delayed(compute_pixel_area)(i, j) for i, j in tasks)
    for i, j, area in results:
        area_km2[i, j] = area

    # 5. Pad trailing edge row/column to match full input grid shape
    area_full = np.empty((n_lat, n_lon))
    area_full[:n_pixel_lat, :n_pixel_lon] = area_km2
    area_full[n_pixel_lat:, :] = area_full[n_pixel_lat-1:n_pixel_lat, :]  # last row
    area_full[:, n_pixel_lon:] = area_full[:, n_pixel_lon-1:n_pixel_lon]  # last column
    area_full[n_pixel_lat - 1, n_pixel_lon - 1] = (area_full[n_pixel_lat - 1, n_pixel_lon - 2] + area_full[n_pixel_lat - 2, n_pixel_lon - 1]) / 2

    # 6. Package result as an xarray DataArray
    return xr.DataArray(
        area_full,
        coords={"lat": lat2d[:, 0], "lon": lon2d[0, :]},
        dims=["lat", "lon"],
        name="pixel_area_km2",
        attrs={"units": "km²", "description": "Geodesic pixel area with full grid resolution"}
    )
