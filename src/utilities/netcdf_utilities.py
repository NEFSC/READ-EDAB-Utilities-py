import os
import xarray as xr
import pandas as pd
from date_utilities import get_source_file_dates
from utilities import bootstrap_environment
env = bootstrap_environment(verbose=False)

"""
Purpose:
    NETCDF_UTILITIES is a collection of utility functions for preprocessing and
    manipulating gridded NetCDF datasets with xarray.

Main Functions:
    - add_time_dim: Adds a 'time' dimension to an xarray Dataset by parsing the date from its source filename if missing.

Helper Functions:
    - None

Copyright:
    Copyright (C) 2026, Department of Commerce, National Oceanic and Atmospheric Administration, National Marine Fisheries Service,
    Northeast Fisheries Science Center, Narragansett Laboratory.
    This software may be used, copied, or redistributed as long as it is not sold and this copyright notice is reproduced on each copy made.
    This routine is provided AS IS without any express or implied warranties whatsoever.

Author:
    This program was written on July 28, 2025 by Kimberly J. W. Hyde, Northeast Fisheries Science Center | NOAA Fisheries | U.S. Department of Commerce, 28 Tarzwell Dr, Narragansett, RI 02882

Modification History:
    Jul 28, 2025 - KJWH: Initial functions created.
    Dec 14, 2026 - KJWH: Standardized module header (Copyright, Modification History) and add_time_dim() docstring
                         (moved usage example into docstring Examples and commented out top-level script code)
                         to match NOAA/NEFSC documentation style.
"""


def add_time_dim(ds):
    """
    Purpose:
        Checks whether the 'time' dimension exists in an xarray Dataset and, if missing,
        extracts the date from the dataset's source filename and expands the dataset
        along a new 'time' dimension. Designed for use as an `xr.open_mfdataset` preprocess hook.

    Input Parameters:
        ds (xr.Dataset): Input xarray Dataset opened from a NetCDF file (with `ds.encoding['source']` populated).

    Returns:
        xr.Dataset: Dataset guaranteed to include a 'time' dimension when a valid source
            filename is present in `ds.encoding`.

    Examples:
        # Open multiple files, inject 'time' on each, and concatenate along 'time'
        file_list = get_prod_files("POC")
        ds_combined = xr.open_mfdataset(
            file_list,
            preprocess=add_time_dim,
            combine="nested",
            concat_dim="time",
            engine="netcdf4",
        )
    """
    # 1. Check if 'time' is already a dimension
    if 'time' not in ds.dims:

        # 2. Extract the original filename from xarray's encoding dictionary
        filepath = ds.encoding.get('source', '')

        if filepath:
            # 3. Extract the date from the filename
            extracted_dates = get_source_file_dates([filepath])
            date_str = extracted_dates[0]

            # 4. Convert the string to a pandas datetime object
            timestamp = pd.to_datetime(date_str)

            # 5. Expand dimensions to include time
            ds = ds.expand_dims(time=[timestamp])

    return ds


# --- Example usage with multiple files ---
# file_list = get_prod_files('POC')
# ds_combined = xr.open_mfdataset(
#     file_list,
#     preprocess=add_time_dim,
#     combine='nested',      # Use 'nested' since we are enforcing the concatenation structure
#     concat_dim='time',     # Tell xarray to stack the files along the 'time' dimension
#     engine='netcdf4'       # Explicitly declaring the engine can prevent backend ambiguity
# )
# print(ds_combined)
