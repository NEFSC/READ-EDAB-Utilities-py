import pandas as pd
import xarray as xr
import os
import sys
import time
import numpy as np
import gc
from datetime import datetime
import concurrent.futures

from utilities import bootstrap_environment
env = bootstrap_environment(verbose=False)

from utilities import regrid_wrapper, subset_dataset
from utilities import get_daylength
from utilities import get_nc_prod
from utilities import build_product_attributes, get_default_metadata, get_lut_metadata, get_current_utc_timestamp
from utilities import get_geospatial_metadata, get_temporal_metadata, get_summary_metadata, get_reference_metadata, get_fill_value, get_source_metadata
from utilities import parse_dataset_info
from utilities import get_source_file_dates, get_prod_files, get_dates, get_filepath
from utilities import generate_logfile_path
from utilities import dataset_defaults, get_daterange, get_default_product_dataset


"""
Purpose:
    CALC_PRIMPROD creates daily net primary productivity (PP) NetCDF files from daily
    satellite chlorophyll (CHL), sea surface temperature (SST), and photosynthetically
    active radiation (PAR) inputs using the Behrenfeld-Falkowski VGPM (1997) and
    modified Eppley-based formulations.

Main Functions:
    - run_pp_pipeline: Orchestrates the full daily primary productivity pipeline across years.
    - build_pp_date_map: Constructs a date -> (CHL, SST, PAR, PP, is_up_to_date) file path mapping.
    - process_daily_pp: Computes VGPM and Eppley PP from daily CHL, SST, PAR, and daylength DataArrays, attaches CF metadata, and saves NetCDF4 output.
    - vgpm_models: Calculates primary productivity (VGPM and Eppley), Kd_PAR, euphotic chlorophyll, and euphotic depth.

Helper Functions:
    - process_single_day: Standalone single-day worker function supporting sequential and parallel execution.
    - validate_inputs: Validates that input CHL, SST, PAR, and daylength arrays are xarray.DataArray objects with matching shapes and latitudes.
    - DualLogger: Intercepts standard print statements and writes them to both the terminal and a persistent log file.

References:
    Antoine, D., Andre, J.-M., Morel, A., 1996. Oceanic primary production 2. Estimation at global scale from satellite (coastal zone color scanner) chlorophyll. Global Biogeochemical Cycles 10, 57–69.
    Behrenfeld, M.J., Falkowski, P.G., 1997. Photosynthetic rates derived from satellite-based chlorophyll concentration. Limnology and Oceanography 42, 1–20.
    Eppley, R.W., 1972. Temperature and phytoplankton growth in the sea. Fishery Bulletin 70, 1063–1085.
    Kirk, J.T.O., 1994. Light and Photosynthesis in Aquatic Ecosystems. Cambridge University Press, Cambridge, UK.
    Morel, A., 1991. Light and marine photosynthesis: a spectral model with geochemical and climatological implications. Progress in Oceanography 96, 263–306.
    Morel, A., Berthon, J.-F., 1989. Surface pigments, algal biomass profiles, and potential production of the euphotic layer: Relationships reinvestigated in view of remote-sensing applications. Limnology and Oceanography 34, 1545–1562. https://doi.org/10.4319/lo.1989.34.8.1545.

Copyright:
    Copyright (C) 2026, Department of Commerce, National Oceanic and Atmospheric Administration, National Marine Fisheries Service,
    Northeast Fisheries Science Center, Narragansett Laboratory.
    This software may be used, copied, or redistributed as long as it is not sold and this copyright notice is reproduced on each copy made.
    This routine is provided AS IS without any express or implied warranties whatsoever.

Author:
    This program was written on June 02, 2025 by Kimberly J. W. Hyde, Northeast Fisheries Science Center | NOAA Fisheries | U.S. Department of Commerce, 28 Tarzwell Dr, Narragansett, RI 02882

Modification History:
    Jun 02, 2025 - KJWH: Initial code written and adapted from John E. O'Reilly's PP_VGPM2.pro (IDL) code.
    Jun 23, 2025 - KJWH: Modified to return both VGPM and Eppley.
    Sep 02, 2025 - KJWH: Added run_pp_pipeline function to run the full pipeline.
                         Modified process_daily_pp to require xarray.DataArrays instead of filepaths.
    Sep 03, 2025 - KJWH: Added metadata functions to process_daily_pp.
                         Updated documentation.
                         Added validate_inputs function to check input data types and shapes.
    Oct 15, 2026 - KJWH: Added DualLogger and updated logfile output.
    Oct 21, 2026 - KJWH: Forced h5netcdf engine in all .to_netcdf() calls.
    Nov 10, 2026 - KJWH: Updated build_pp_date_map() to pass the daterange=dates parameter directly into get_prod_files(). This applies the temporal filter during the initial globbing step, drastically reducing the number of files xarray has to process.
                         Added a get_date_prod="CHL" parameter to build_pp_date_map() to serve as an anchor, ensuring the pipeline only wastes cycles searching for SST and PAR files on dates where the requisite primary chlorophyll data exists.
    Nov 12, 2026 - KJWH: Now looping through dataset years in run_pp_pipeline() to optimize the processing workflow.
    Dec 14, 2026 - KJWH: Standardized module header (Purpose, Copyright, Modification History), added missing docstring
                         for validate_inputs(), and standardized all function docstrings (Purpose, Input Parameters,
                         Returns, Examples) to match NOAA/NEFSC documentation style.
"""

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

def validate_inputs(chl, sst, par, daylength):
    """
    Purpose:
        Validates that input CHL, SST, PAR, and daylength arrays are `xr.DataArray`
        instances, that CHL/SST/PAR share identical shapes and dimensions, and that
        daylength is a 1D latitude array aligned with CHL.

    Input Parameters:
        chl (xr.DataArray): Daily chlorophyll-a concentration array.
        sst (xr.DataArray): Daily sea surface temperature array.
        par (xr.DataArray): Daily photosynthetically active radiation array.
        daylength (xr.DataArray): 1D daylength array along latitude.

    Returns:
        None: Raises TypeError or ValueError if any validation check fails.
    """
    expected_type = xr.DataArray
    inputs = {"CHL": chl, "SST": sst, "PAR": par}
    
    # 1️⃣ Type check
    for name, arr in {**inputs, "Daylength": daylength}.items():
        if not isinstance(arr, expected_type):
            raise TypeError(f"{name} must be an xarray.DataArray, got {type(arr)}")

    # 2️⃣ Shape and dims check for CHL/SST/PAR
    ref_shape = chl.shape
    ref_dims = chl.dims
    for name, arr in inputs.items():
        if arr.shape != ref_shape:
            raise ValueError(f"{name} shape mismatch: expected {ref_shape}, got {arr.shape}")
        if arr.dims != ref_dims:
            raise ValueError(f"{name} dims mismatch: expected {ref_dims}, got {arr.dims}")

    # 3️⃣ Daylength check: must be 1D over latitude
    if daylength.ndim != 1:
        raise ValueError(f"Daylength must be 1D over latitude, got shape {daylength.shape}")
    
    lat_dim = next((dim for dim in daylength.dims if 'lat' in dim.lower()), None)
    if lat_dim is None:
        raise ValueError("Daylength must have a latitude dimension.")

    chl_lat_dim = next((dim for dim in chl.dims if 'lat' in dim.lower()), None)
    if chl_lat_dim and not np.array_equal(daylength[lat_dim], chl[chl_lat_dim]):
        raise ValueError("Daylength latitude values do not match CHL latitude values.")
# --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
# --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
# --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

def build_pp_date_map(chl_dataset=None, sst_dataset=None, par_dataset=None, get_date_prod="CHL", map_subset=None, 
                      input_period='D', dates=None, overwrite=False, verbose=False, debug=False, **kwargs):
    """
    Purpose:
        Constructs a date -> (chl_path, sst_path, par_path, pp_output_path, is_up_to_date)
        processing map using `get_prod_files()` and compares output modification times
        against all three input files.

    Input Parameters:
        chl_dataset (str, optional): Chlorophyll dataset identifier (e.g., 'OCCCI'). Default is None.
        sst_dataset (str, optional): SST dataset identifier (e.g., 'ACSPO', 'CORALSST'). Default is None.
        par_dataset (str, optional): PAR dataset identifier (e.g., 'GLOBCOLOUR'). Default is None.
        get_date_prod (str, optional): Anchor product ('CHL', 'SST', or 'PAR') used to build
            the target date list when `dates` is None. Default is 'CHL'.
        map_subset (str, optional): Regional subset code (e.g., 'NWA', 'NES'). Default is None.
        input_period (str, optional): Period code of input/output files (e.g., 'D'). Default is 'D'.
        dates (list of str, optional): Date range or list of dates ('YYYYMMDD') to process. Default is None.
        overwrite (bool, optional): Reserved flag for pipeline compatibility. Default is False.
        verbose (bool, optional): If True, prints per-date status and missing-file warnings. Default is False.
        debug (bool, optional): If True, passes debug logging to `get_prod_files()`. Default is False.
        **kwargs: Additional keyword arguments accepted for pipeline compatibility.

    Returns:
        dict: Mapping of `'YYYYMMDD'` date strings to 5-element tuples
            `(chl_path, sst_path, par_path, pp_output_path, is_up_to_date)`.
    """
        
    # Get files
    chl_files = get_prod_files("CHL", dataset=chl_dataset, period=input_period, map_subset=map_subset, daterange=dates, verbose=verbose, debug=debug)
    sst_files = get_prod_files("SST", dataset=sst_dataset, period=input_period, map_subset=map_subset, daterange=dates, verbose=verbose, debug=debug)
    par_files = get_prod_files("PAR", dataset=par_dataset, period=input_period, map_subset=map_subset, daterange=dates, verbose=verbose, debug=debug)
    
    # Extract metadata from first CHL file
    if not chl_files:
        raise ValueError(f"No CHL files found for {chl_dataset} to derive metadata.")
    parse_info = parse_dataset_info(chl_files[0])
    info = parse_info[0] if isinstance(parse_info, list) else parse_info

    # Extract valid date strings
    chl_dates = get_source_file_dates(chl_files, format="yyyymmdd", placeholder=None)
    sst_dates = get_source_file_dates(sst_files, format="yyyymmdd", placeholder=None)
    par_dates = get_source_file_dates(par_files, format="yyyymmdd", placeholder=None)

    # Build reverse maps (date → file)
    chl_map = {d: f for d, f in zip(chl_dates, chl_files) if d}
    sst_map = {d: f for d, f in zip(sst_dates, sst_files) if d}
    par_map = {d: f for d, f in zip(par_dates, par_files) if d}
    #pp_map = {d: f for d, f in zip(pp_dates, pp_files) if d}
    # Build PP file map
    #output_dir = make_product_output_dir('CHL','PP',dataset=chl_dataset,subset=subset)
    output_dir = get_filepath('PP',dataset=chl_dataset,map_subset=map_subset,getfilepath=True,make_dir=True)
    pp_map = {}
    up_to_date_count = 0

    for date in chl_dates:
        filename = f"D_{date}-{info['dataset']}-{info['version']}-{info['dataset_grid']}-PP.nc"
        pp_map[date] = os.path.join(output_dir, filename)

    # Normalize get_date_prod
    prod_key = (get_date_prod or "CHL").upper()

    # Get date list
    target_dates = get_dates(dates)
    if target_dates is None:
        if prod_key == "CHL":
            target_dates = sorted(chl_map.keys())
        elif prod_key == "SST":
            target_dates = sorted(sst_map.keys())
        elif prod_key == "PAR":
            target_dates = sorted(par_map.keys())
        else:
            raise ValueError(f"Invalid get_date_prod value: '{get_date_prod}'")

     # Build mapping for dates present in CHL and all other inputs
    pp_data_map = {}
    for date in target_dates:
        if date in chl_map and date in sst_map and date in par_map:
            chl_path = chl_map[date]
            sst_path = sst_map[date]
            par_path = par_map[date]
            pp_path = os.path.join(output_dir, f"D_{date}-{map_subset or 'GLOBAL'}-{info['dataset']}-PP.nc")

            # Check if PP file exists and is newer than all inputs
            if os.path.exists(pp_path):
                pp_mtime = os.path.getmtime(pp_path)
                input_mtimes = [os.path.getmtime(p) for p in [chl_path, sst_path, par_path]]
                is_up_to_date = all(pp_mtime > m for m in input_mtimes)
            else:
                is_up_to_date = False

            if is_up_to_date:
                up_to_date_count += 1
                if verbose: print(f"✅ PP is current for {date}")
            else:
                if verbose: print(f"⏳ Need to process PP for {date}")

            pp_data_map[date] = (chl_path, sst_path, par_path, pp_path, is_up_to_date)
        else:
            if verbose: print(f"⚠ Missing data for {date}: CHL {'✅' if date in chl_map else '❌'}  SST {'✅' if date in sst_map else '❌'}  PAR {'✅' if date in par_map else '❌'}")

    # --- FINAL MAP SUMMARY ---
    needs_update_count = len(pp_data_map) - up_to_date_count
    print("-" * 60)
    print(f"📊 PRIMARY PRODUCTIVITY SUMMARY: PP | DAILY | {map_subset or 'GLOBAL'}")
    print(f"✅ Up-to-date:  {up_to_date_count}/{len(pp_data_map)}")
    print(f"⏳ To process:  {needs_update_count} files")
    print("-" * 60)
    return pp_data_map

# --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
# --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
# --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------


def vgpm_models(chl,sst,par,day_length):
    """
    Purpose:
        Calculates daily depth-integrated net primary productivity using both the
        Behrenfeld-Falkowski VGPM (1997) polynomial and the modified Eppley (1972)
        temperature-dependent Pb_opt formulations, along with euphotic zone optics.

    Input Parameters:
        chl (float, np.ndarray, or xr.DataArray): Satellite chlorophyll concentration (mg m-3).
        sst (float, np.ndarray, or xr.DataArray): Sea surface temperature (degrees C).
        par (float, np.ndarray, or xr.DataArray): Surface PAR (Einstein m-2 d-1).
        day_length (float, np.ndarray, or xr.DataArray): Daylength (hours).

    Returns:
        tuple: `(pp_eppley, pp_vgpm, kdpar, chl_euphotic, euphotic_depth)` where
            `pp_eppley` and `pp_vgpm` are daily PP (gC m-2 d-1), `kdpar` is the diffuse
            attenuation coefficient for PAR (m-1), `chl_euphotic` is areal euphotic
            chlorophyll (mg m-2), and `euphotic_depth` is euphotic depth (m).
    """

    def wrap_output(data, template):
        if isinstance(template, xr.DataArray):
            return xr.DataArray(data, dims=template.dims, coords=template.coords)
        elif isinstance(template, np.ndarray):
            return data
        elif np.isscalar(template):
            return np.asscalar(data) if np.ndim(data) == 0 else data
        else:
            return data  # fallback

    # Convert inputs to arrays if they're scalars
    if np.isscalar(chl):
        chl = np.asarray(chl)
    if np.isscalar(sst):
        sst = np.asarray(sst)
    if np.isscalar(par):
        par = np.asarray(par)
    if np.isscalar(day_length):
        day_length = np.asarray(day_length)

    # Ensure arrays and mask invalid inputs
    chl = np.where((chl > 0) & ~np.isnan(chl), chl, np.nan)
    
    # Calculate total chlorophyll within the euphotic zone (mg m⁻²)
    chl_euphotic = np.where(
        chl < 1.0,
        38.0 * chl**0.425,
        40.2 * chl**0.507
    )  
    
    # Calculate depth of euphotic layer (m)
    zeu = np.where(
        chl_euphotic <= 10.0,
        200.0 * chl_euphotic**-0.293,
        568.2 * chl_euphotic**-0.746
    )

    # Calculate Kd_PAR (m⁻¹)
    with np.errstate(divide="ignore", invalid="ignore"):
        kdpar = xr.where(zeu > 0, -np.log(0.01) / zeu, np.nan)
    
    # Eppley formulation for Pb_opt (gC gChl⁻¹ h⁻¹)
    Pb_opt_eppley = 1.54 * 10.0**(0.0275 * sst - 0.07)

    # Behrenfeld VGPM polynomial formulation for Pb_opt
    sst_valid = np.where(sst > 1.e-5, sst, np.nan)
    coeffs = [1.2956, 2.749e-1, 6.17e-2, -2.05e-2, 2.462e-3, -1.348e-4, 3.4132e-6, -3.27e-8]
    sst_poly = sum(c * sst_valid**i for i, c in enumerate(coeffs))

    Pb_opt_vgpm = np.where(
        sst > 28.5, 4.0,
        np.where(sst < -1.0, 1.13, sst_poly)
    )
    
    # Light limitation factor
    light_lim = par / (par + 4.1)
    scalar = 0.66125 * 0.001 # (gC m⁻² d⁻¹) and unit conversion

    # Final primary production cac;iatopm (gC m⁻² d⁻¹)
    pp_eppley = scalar * Pb_opt_eppley * light_lim * chl * zeu * day_length
    pp_vgpm   = scalar * Pb_opt_vgpm   * light_lim * chl * zeu * day_length
        
    return (
        wrap_output(pp_eppley, chl),
        wrap_output(pp_vgpm, chl),
        wrap_output(kdpar, chl),
        wrap_output(chl_euphotic, chl),
        wrap_output(zeu, chl)
    )

# --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
# --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
# --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def process_daily_pp(chl, sst, par, daylength, output_pp_file, verbose=False, history=None, sourceinfo=None):
    """
    Purpose:
        Processes aligned daily CHL, SST, PAR, and daylength DataArrays: validates inputs,
        masks invalid pixels, computes VGPM and Eppley primary productivity outputs,
        attaches CF-compliant variable and global metadata, and writes the NetCDF4 file.

    Input Parameters:
        chl (xr.DataArray): Daily chlorophyll-a DataArray.
        sst (xr.DataArray): Daily sea surface temperature DataArray aligned to `chl`.
        par (xr.DataArray): Daily PAR DataArray aligned to `chl`.
        daylength (xr.DataArray): 1D latitude daylength DataArray aligned to `chl`.
        output_pp_file (str or Path): Destination NetCDF4 output file path.
        verbose (bool, optional): If True, prints the output path being written. Default is False.
        history (str, optional): Provenance history string to store in global attributes. Default is None.
        sourceinfo (dict, optional): Nested metadata dict with 'CHL', 'SST', and 'PAR'
            dataset/version entries. Default is None.

    Returns:
        None: Writes the processed PP NetCDF4 file directly to `output_pp_file`.
    """
    # 1️⃣ Check the chl, sst, par and daylength inputs
    validate_inputs(chl, sst, par, daylength)

    # 2️⃣  Create a mask of missing data
    def generate_valid_mask(*arrays):
        mask = arrays[0].notnull()
        for arr in arrays[1:]:
            mask = mask & arr.notnull()  # ✅ safe: creates new object each time
        return mask
    valid_mask = generate_valid_mask(chl, sst, par)
    assert valid_mask.shape == chl.shape, f"valid_mask shape mismatch: expected {chl.shape}, got {valid_mask.shape}"
    
    if valid_mask.shape != chl.shape:
        raise ValueError("valid_mask shape mismatch: expected {}, got {}".format(chl.shape, valid_mask.shape))

    chl_valid = chl.where(valid_mask)
    sst_valid = sst.where(valid_mask)
    par_valid = par.where(valid_mask)
    day_length_valid = daylength.where(valid_mask)

    # 3️⃣ Calculate PP on non-missing data and create dataset    
    pp_eppley, pp_vgpm, kdpar, chl_euphotic, zeu = vgpm_models(
        chl_valid, sst_valid, par_valid, day_length_valid)
        
    # 4️⃣ Create output dataset
    def ensure_shape(var, template):
        if isinstance(var, xr.DataArray):
            var = var.data
        if var.shape != template.shape:
            return np.broadcast_to(var, template.shape)
        return var
    
    ds_out = xr.Dataset({
        "PP_Eppley": (chl.dims, ensure_shape(pp_eppley, chl)),
        "PP_VGPM": (chl.dims, ensure_shape(pp_vgpm, chl)),
        "Kd_PAR": (chl.dims, ensure_shape(kdpar, chl)),
        "Chl_Euphotic": (chl.dims, ensure_shape(chl_euphotic, chl)),
        "Z_eu": (chl.dims, ensure_shape(zeu, chl))
    }, coords=chl.coords)

    # 5️⃣ Add variable attributes
    encoding = {}
    for var_name in ds_out.data_vars:
        var = ds_out[var_name]
        fill_value = get_fill_value(var)

        # Mask invalid pixels
        var_masked = var.where(valid_mask, fill_value)

        # If dtype is float64 or float32, cast as float32
        if np.issubdtype(var_masked.dtype, np.floating):
            var_masked = var_masked.astype("float32")
            encoding[var_name] = {
                "_FillValue": np.float32(fill_value),
                "dtype": "float32",
                "zlib": True,
                "complevel": 4
            }
        else:
            encoding[var_name] = {
                "_FillValue": fill_value,
                "zlib": True,
                "complevel": 4
            }

        # Assign masked and casted data back
        ds_out[var_name] = var_masked
        ds_out[var_name].attrs = build_product_attributes(var_name)
        

    # 6️⃣ Add Global metadata
    # Global Attributes
    attrs = get_default_metadata(sheet="General")
    attrs = attrs | get_lut_metadata(add_program="Ecosystem Dynamics and Assessment Branch")
  
    # Geospatial Attributes
    attrs = attrs | get_geospatial_metadata(dataset=chl)

    # Temporal Attributes
    attrs = attrs | get_temporal_metadata(ds=ds_out)

    # Product Specific Attributes
    attrs["product_name"] = build_product_attributes("PP")["long_name"]
    attrs = attrs | get_summary_metadata("PP")
    attrs["references"] = get_reference_metadata(['VGPM_EPPLEY','KIRK','ZEU'],refs_only=True)

    # Source Metadata
    if history: attrs["history"] = history
    chl_source = get_source_metadata(sourceinfo["CHL"]["dataset"],dataset_version=sourceinfo["CHL"]["version"],source_prefix="source_chl")
    sst_source = get_source_metadata(sourceinfo["SST"]["dataset"],dataset_version=sourceinfo["SST"]["version"],source_prefix="source_sst")
    par_source = get_source_metadata(sourceinfo["PAR"]["dataset"],dataset_version=sourceinfo["PAR"]["version"],source_prefix="source_par")
    attrs = attrs | chl_source | sst_source | par_source
    
    # Add metadta to the output dataset
    ds_out.attrs = attrs

    # 7️⃣ Save results
    if verbose: print (f"    Writing {output_pp_file}")
    ds_out.to_netcdf(output_pp_file,encoding=encoding,format='NETCDF4', engine='h5netcdf')
# --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
# --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
# --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def process_single_day(date, chl_file, sst_file, par_file, output_file, sst_ds, par_ds, chl_nc_var, sst_nc_var, par_nc_var, map_subset, daylength_dir, merged_info, verbose, debug):
    """
    Purpose:
        Standalone worker function that opens a single day's CHL file, slices and aligns
        the matching regridded SST and PAR time steps, retrieves daylength, builds
        provenance history, and delegates to `process_daily_pp()` for NetCDF4 output.

    Input Parameters:
        date (str): Target date string ('YYYYMMDD').
        chl_file (str): Path to the daily CHL NetCDF file.
        sst_file (str): Path to the source daily SST NetCDF file (used for history metadata).
        par_file (str): Path to the source daily PAR NetCDF file (used for history metadata).
        output_file (str): Destination PP NetCDF4 output path.
        sst_ds (xr.Dataset): Batch-regridded SST dataset aligned to the CHL grid.
        par_ds (xr.Dataset): Batch-regridded PAR dataset aligned to the CHL grid.
        chl_nc_var (str): Internal NetCDF variable name for CHL.
        sst_nc_var (str): Internal NetCDF variable name for SST.
        par_nc_var (str): Internal NetCDF variable name for PAR.
        map_subset (str or None): Regional subset code (e.g., 'NWA').
        daylength_dir (str or Path or None): Cache directory for daylength lookup grids.
        merged_info (dict): Parsed dataset/version metadata dict for CHL, SST, and PAR.
        verbose (bool): If True, prints detailed progress updates.
        debug (bool): If True, prints full tracebacks on error.

    Returns:
        tuple: `(date, success, elapsed_minutes, error_msg)` summarizing the day's run.
    """
    start_time = time.perf_counter()
    try:
        chl_ds = xr.open_dataset(chl_file)
        chl = chl_ds[chl_nc_var]
        
        target_time = pd.to_datetime(date)

        # Force the slice into memory immediately
        sst = sst_ds.sel(time=target_time, method='nearest', tolerance=pd.Timedelta('1D'), drop=False)[sst_nc_var].load()        
        par = par_ds.sel(time=target_time, method='nearest', tolerance=pd.Timedelta('1D'), drop=False)[par_nc_var].load()        
        
        chl_date = pd.to_datetime(chl["time"].values[0]).date()
        sst_date = pd.to_datetime(sst["time"].values).date()
        par_date = pd.to_datetime(par["time"].values).date()

        if chl_date == sst_date:
            sst = sst.expand_dims(time=chl["time"])
            sst["time"] = chl["time"]
        else:
            raise ValueError(f"Date mismatch: chl={chl_date}, sst={sst_date}")

        if chl_date == par_date:
            par = par.expand_dims(time=chl["time"])
            par["time"] = chl["time"]
        else:
            raise ValueError(f"Date mismatch: chl={chl_date}, par={par_date}")

        # Subset CHL and SST if requested
        if map_subset:
            chl = subset_dataset(chl, map_subset)
            sst = subset_dataset(sst, map_subset)
            par = subset_dataset(par, map_subset)
        
        chl, sst, par = xr.align(chl, sst, par, join="exact")

        # Compute or load daylength
        doy = pd.Timestamp(date).dayofyear
        daylength_ds = get_daylength(chl_file, daylength_dir=daylength_dir, dayofyear=doy)
        daylength_ds = subset_dataset(daylength_ds, map_subset)

        chl_source = get_source_metadata(merged_info["CHL"]["dataset"], dataset_version=merged_info["CHL"]["version"], source_prefix="source_chl")
        sst_source = get_source_metadata(merged_info["SST"]["dataset"], dataset_version=merged_info["SST"]["version"], source_prefix="source_sst")
        par_source = get_source_metadata(merged_info["PAR"]["dataset"], dataset_version=merged_info["PAR"]["version"], source_prefix="source_par")

        history = " ".join([f"{build_product_attributes('PP')['long_name']} is calculated using the VGPM {get_reference_metadata('VGPM')[0]['citation']} and VGPM-EPPLEY {get_reference_metadata('VGPM_EPPLEY')[0]['citation']} models. ",
                f"The input chlorophyll file ({os.path.basename(chl_file)}) is from the {chl_source['source_chl_title']}. ",
                f"The input sea surface temperature file ({os.path.basename(sst_file)}) is from the {sst_source['source_sst_title']}. ",
                f"The input photosynthetic active radiation file ({os.path.basename(par_file)}) is from the {par_source['source_par_title']}. ",
                f"The SST and PAR data were regridded to the CHL grid using xESMF bilinear regridding {get_reference_metadata('xesmf')[0]['citation']}.",
                f"Day length was calculated according to Kirk (1994)"
        ])
        
        process_daily_pp(chl, sst, par, daylength_ds, output_file, history=history, verbose=verbose, sourceinfo=merged_info)
        elapsed = (time.perf_counter() - start_time) / 60
        
        return date, True, elapsed, None
        
    except Exception as e:
        if debug:
            import traceback
            traceback.print_exc()
        return date, False, 0, str(e)
        
    finally:
        try:
            chl_ds.close()
        except: pass
        import gc
        gc.collect()


def run_pp_pipeline(chl_dataset=None,
                    sst_dataset=None,
                    par_dataset=None,
                    daterange=None,
                    map_subset=None,
                    daylength_dir=None,
                    overwrite=False,
                    parallel_runs=1,
                    verbose=False,
                    debug=False,
                    logfile=None
                    ):
    """
    Purpose:
        Orchestrates the full daily Primary Productivity (PP) pipeline year by year:
        builds date-to-file maps, batch-regrids SST and PAR onto the CHL grid, and
        computes and writes daily VGPM and Eppley PP NetCDF4 outputs sequentially or
        in parallel.

    Input Parameters:
        chl_dataset (str, optional): Chlorophyll dataset identifier (e.g., 'OCCCI').
            Defaults to the default CHL dataset if None. Default is None.
        sst_dataset (str, optional): SST dataset identifier (e.g., 'ACSPO', 'CORALSST'). Default is None.
        par_dataset (str, optional): PAR dataset identifier (e.g., 'GLOBCOLOUR'). Default is None.
        daterange (list of str, optional): Date range (`['YYYYMMDD', 'YYYYMMDD']`) to process.
            Defaults to the full dataset record if None. Default is None.
        map_subset (str, optional): Regional subset code (e.g., 'NWA', 'NES').
            Defaults to 'NWA' if None. Default is None.
        daylength_dir (str or Path, optional): Cache directory for daylength lookup grids. Default is None.
        overwrite (bool, optional): If True, reprocesses dates even if outputs are up-to-date. Default is False.
        parallel_runs (int, optional): Number of parallel worker processes. Default is 1.
        verbose (bool, optional): If True, prints detailed progress updates. Default is False.
        debug (bool, optional): If True, prints full tracebacks on error. Default is False.
        logfile (str or bool, optional): Log file path, or 'auto'/True to autogenerate. Default is None.

    Returns:
        None: Daily PP NetCDF4 files are written directly to disk.

    Examples:
        # Process 2024 daily PP over NWA using 4 parallel workers
        run_pp_pipeline(daterange=["20240101", "20241231"], map_subset="NWA", parallel_runs=4, logfile="auto", verbose=True)
    """

    map_subset = map_subset or "NWA" 
    
    original_stdout = sys.stdout 

    # Determine Start and End Years ---
    if not chl_dataset:
        chl_dataset = get_default_product_dataset('CHL')
        if verbose: print(f"ℹ️ No CHL dataset provided. Defaulting to: {chl_dataset}")

    if logfile in ["auto", True]:
        logfile = generate_logfile_path("prim_prod", prods=['PP'], dataset=chl_dataset, env_dict=env)    
        
    should_log = verbose or bool(logfile)

    if logfile:
        os.makedirs(os.path.dirname(logfile), exist_ok=True)
        sys.stdout = DualLogger(logfile)
        print("\n" + "="*80)
        print(f"🟢 PRIMARY PRODUCTIVITY PIPELINE RUN STARTED: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"📄 Logging to: {logfile}")
        print("="*80)

    
    current_year = datetime.now().year
    
    if daterange:
        # If a specific daterange is provided, clamp the loop to those exact years
        std_daterange = get_daterange(daterange)
        min_year = int(std_daterange[0][:4])
        max_year = int(std_daterange[1][:4])
    else:
        # Fallback to the dataset's chronological beginning
        defaults = dataset_defaults()
        if chl_dataset in defaults:
            min_year = defaults[chl_dataset][3] # Index 3 is the start_year
        else:
            min_year = 1997 # Safe global fallback
        max_year = current_year

    if should_log: print(f"\n🚀 Starting Primary Productivity Pipeline...")
    try:
        for target_year in range(min_year, max_year + 1):
            if verbose: print(f"\n{'='*60}\n🗓️ PROCESSING YEAR: {target_year}\n{'='*60}")
            
            # Build the exact bounding dates for this specific year
            year_bounds = [f"{target_year}0101", f"{target_year}1231"]
            
            if should_log: print(f"\n🚀 Building PP data map for {target_year}...")
            
            # 1️⃣ Build date→file map
            pp_data_map = build_pp_date_map(
                chl_dataset=chl_dataset, 
                sst_dataset=sst_dataset, 
                par_dataset=par_dataset, 
                map_subset=map_subset, 
                dates=year_bounds, # Build the map ONLY for this year! 
                overwrite=overwrite, 
                verbose=verbose, 
                debug=debug
            )
        
            # 2️⃣ Filter dates to run and Track Progress
            dates_to_run = []
            skipped_tasks = []
            created_tasks = []
            failed_tasks = []
            
            for date, info in pp_data_map.items():
                chl_path, sst_path, par_path, pp_path, up_to_date = info
                file_name = os.path.basename(pp_path)
                
                if up_to_date and not overwrite:
                    skipped_tasks.append(date)
                    if should_log: print(f"  ⏭  Skipped: {file_name} (Up-to-date)")
                else:
                    dates_to_run.append(date)
                    if should_log: print(f"  🆕 Queued for Creation: {file_name}")
            
            total_dates = len(dates_to_run)

            if not dates_to_run:
                if should_log: print("✅ All outputs are up-to-date. Nothing to run.")
                
                print("\n" + "="*60)
                print("🏁 PRIMARY PRODUCTIVITY PIPELINE SUMMARY")
                print("="*60)
                print(f"📥 Input dates found:       {len(pp_data_map)}")
                print(f"⏭  Existing files skipped:  {len(skipped_tasks)}")
                print(f"🆕 New files created:       0")
                print("="*60)
                continue

            if should_log: print(f"\n🚀 Processing {total_dates} dates...")

            # 3️⃣ Collect input files
            chl_files = [pp_data_map[d][0] for d in dates_to_run]
            sst_files = [pp_data_map[d][1] for d in dates_to_run]
            par_files = [pp_data_map[d][2] for d in dates_to_run]
            output_files = [pp_data_map[d][3] for d in dates_to_run]

            # 4️⃣ Get input data information
            chl_info = parse_dataset_info(chl_files[0])
            sst_info = parse_dataset_info(sst_files[0])
            par_info = parse_dataset_info(par_files[0])

            chl_source = get_source_metadata(chl_info["dataset"],dataset_version=chl_info["version"],source_prefix="source_chl")
            sst_source = get_source_metadata(sst_info["dataset"],dataset_version=sst_info["version"],source_prefix="source_sst")
            par_source = get_source_metadata(par_info["dataset"],dataset_version=par_info["version"],source_prefix="source_par")
            
            merged_info = {
                chl_info["product"]: chl_info,
                sst_info["product"]: sst_info,
                par_info["product"]: par_info
            }

            chl_nc_var = get_nc_prod(chl_info['dataset'],'CHL')
            sst_nc_var = get_nc_prod(sst_info['dataset'],'SST')
            par_nc_var = get_nc_prod(par_info['dataset'],'PAR')

            # 5️⃣ Batch regrid SST and PAR
            if should_log: print(f"Regridding SST files to {map_subset} CHL grid...")
            sst_ds = regrid_wrapper(chl_files, sst_files, source_vars=[sst_nc_var], daterange=dates_to_run, map_subset=map_subset)
            if should_log: print(f"...Finished regridding SST files to CHL grid.")
            if should_log: print(f"Regridding PAR files to {map_subset} CHL grid...")
            par_ds = regrid_wrapper(chl_files, par_files, source_vars=[par_nc_var], daterange=dates_to_run, map_subset=map_subset)
            if should_log: print(f"...Finished regridding PAR files to CHL grid.")

            # 6️⃣ Daily loop (Sequential or Parallel)
            if parallel_runs == 1:
                # Sequential execution
                for i, (date, chl_file, sst_file, par_file, output_file) in enumerate(zip(dates_to_run, chl_files, sst_files, par_files, output_files), start=1):
                    date, success, elapsed, error = process_single_day(date, chl_file, sst_file, par_file, output_file, sst_ds, par_ds, chl_nc_var, sst_nc_var, par_nc_var, map_subset, daylength_dir, merged_info, verbose, debug)
                    if success:
                        created_tasks.append(date)
                        if should_log: print(f"  ✅ Created: {os.path.basename(output_file)}, file {i} of {total_dates} ({round((i / total_dates) * 100)}%) after {elapsed:.2f} minutes.")
                    else:
                        failed_tasks.append(f"{date}: {error}")
                        if should_log: print(f"  ❌ Error creating {os.path.basename(output_file)}: {error}")
            else:
                # Parallel execution
                if should_log: print(f"\n  ⚡ Launching {total_dates} daily tasks across {parallel_runs} parallel workers...")
                with concurrent.futures.ProcessPoolExecutor(max_workers=parallel_runs) as executor:
                    future_to_date = {
                        executor.submit(process_single_day, date, chl_file, sst_file, par_file, output_file, sst_ds, par_ds, chl_nc_var, sst_nc_var, par_nc_var, map_subset, daylength_dir, merged_info, verbose, debug): date
                        for date, chl_file, sst_file, par_file, output_file in zip(dates_to_run, chl_files, sst_files, par_files, output_files)
                    }
                    
                    completed_count = 0
                    for future in concurrent.futures.as_completed(future_to_date):
                        completed_count += 1
                        date, success, elapsed, error = future.result()
                        out_filename = os.path.basename(pp_data_map[date][3])
                        
                        if success:
                            created_tasks.append(date)
                            if should_log: print(f"  ✅ [Parallel] Created: {out_filename}, file {completed_count} of {total_dates} ({round((completed_count / total_dates) * 100)}%) after {elapsed:.2f} minutes.")
                        else:
                            failed_tasks.append(f"{date}: {error}")
                            if should_log: print(f"  ❌ [Parallel] Error creating {out_filename}: {error}")

            # --- FINAL SUMMARY REPORT ---
            print("\n" + "="*60)
            print("🏁 PRIMARY PRODUCTIVITY PIPELINE FINISHED SUMMARY")
            print("="*60)
            print(f"📥 Input dates found:       {len(pp_data_map)}")
            print(f"⏭  Existing files skipped:  {len(skipped_tasks)}")
            print(f"🆕 New files created:       {len(created_tasks)}")
            print(f"❌ Errors/Not created:      {len(failed_tasks)}")
            
            if failed_tasks:
                print(f"\n📂 FAILED TASKS DETAILS:")
                for task in failed_tasks:
                    print(f"  • {task}")
            print("="*60)

    finally:
        if logfile and logfile not in ["auto", True]:
            print(f"\n🔴 PIPELINE RUN ENDED: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
            print("="*80 + "\n")
            sys.stdout.close()
            sys.stdout = original_stdout
# --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
# --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
# --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
