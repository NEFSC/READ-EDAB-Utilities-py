import pandas as pd
import xarray as xr
import os
import sys
import time
import gc
import numpy as np
from datetime import datetime
import xarray as xr
import pandas
import numpy as np

from utilities import bootstrap_environment
env = bootstrap_environment(verbose=False)

from utilities import regrid_wrapper, subset_dataset
from utilities import get_nc_prod
from utilities import build_product_attributes, get_default_metadata, get_lut_metadata, get_current_utc_timestamp
from utilities import get_geospatial_metadata, get_temporal_metadata, get_summary_metadata, get_reference_metadata, get_fill_value, get_source_metadata
from utilities import parse_dataset_info
from utilities import get_source_file_dates, get_prod_files, get_dates, get_filepath
from utilities import generate_logfile_path
from utilities import dataset_defaults, get_daterange, get_default_product_dataset



"""
Purpose:
    CALC_PHYTOSIZECLASS creates daily phytoplankton size class (PSC) NetCDF files
    from daily satellite chlorophyll (CHL) and sea surface temperature (SST) inputs
    using the Northeast U.S. regionally tuned Turner et al. (2021) model to compute
    micro-, nano-, and picoplankton fractions of total chlorophyll.

Main Functions:
    - run_psc_pipeline: Orchestrates the full daily phytoplankton size class pipeline across years.
    - build_psc_date_map: Constructs a date -> (CHL, SST, PSC, is_up_to_date) file path mapping.
    - process_daily_psc: Computes PSC fractions from daily CHL and SST DataArrays, attaches CF metadata, and saves NetCDF4 output.
    - psc_turner: Computes micro-, nano-, and picoplankton fractions using the Turner et al. (2021) SST lookup model.

Helper Functions:
    - process_single_day: Standalone single-day worker function supporting sequential and parallel execution.
    - validate_inputs: Validates that input CHL and SST arrays are xarray.DataArray objects with matching shapes and dimensions.
    - DualLogger: Intercepts standard print statements and writes them to both the terminal and a persistent log file.

Notes:
    To calculate phytoplankton size class chlorophyll contribution, multiply total chlorophyll with each size class fraction.

References:
    Turner, K.J., Mouw, C.B., Hyde, K.J.W., Morse, R., Ciochetto, A.B., 2021. Optimization and assessment of phytoplankton size class algorithms for ocean color data on the Northeast U.S. continental shelf. Remote Sensing of Environment 267, 112729. https://doi.org/10.1016/j.rse.2021.112729

Copyright:
    Copyright (C) 2026, Department of Commerce, National Oceanic and Atmospheric Administration, National Marine Fisheries Service,
    Northeast Fisheries Science Center, Narragansett Laboratory.
    This software may be used, copied, or redistributed as long as it is not sold and this copyright notice is reproduced on each copy made.
    This routine is provided AS IS without any express or implied warranties whatsoever.

Author:
    This program was written on August 06, 2025 by Kimberly J. W. Hyde, Northeast Fisheries Science Center | NOAA Fisheries | U.S. Department of Commerce, 28 Tarzwell Dr, Narragansett, RI 02882

Modification History:
    Aug 06, 2024 - KJWH: Initial code written.
    Aug 08, 2024 - KJWH: Updated how the coefficients are extracted and the data are returned.
    Sep 11, 2025 - KJWH: Converted to a full pipeline modeled after calc_primprod.py.
                         Updated documentation.
    Oct 15, 2026 - KJWH: Added DualLogger and updated logfile output.
    Oct 21, 2026 - KJWH: Forced h5netcdf engine in all .to_netcdf() calls.
    Nov 10, 2026 - KJWH: Updated build_psc_date_map() to pass daterange=dates down to get_prod_files() for immediate pre-ingestion file filtering.
                         Added the get_date_prod="CHL" anchor variable to build_psc_date_map() to strictly align the processing queue with available chlorophyll dates.
    Nov 12, 2026 - KJWH: Now looping through dataset years in run_psc_pipeline() to optimize the processing workflow.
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

def validate_inputs(chl, sst):
    """
    Purpose:
        Validates that input CHL and SST arrays are `xr.DataArray` instances with
        matching shapes and dimensions before running the Turner PSC model.

    Input Parameters:
        chl (xr.DataArray): Daily chlorophyll-a concentration array.
        sst (xr.DataArray): Daily sea surface temperature array aligned to `chl`.

    Returns:
        None: Raises TypeError or ValueError if validation fails.
    """
    expected_type = xr.DataArray
    inputs = {"CHL": chl, "SST": sst}
    
    # 1️⃣ Type check
    for name, arr in {**inputs}.items():
        if not isinstance(arr, expected_type):
            raise TypeError(f"{name} must be an xarray.DataArray, got {type(arr)}")

    # 2️⃣ Shape and dims check for CHL/SST
    ref_shape = chl.shape
    ref_dims = chl.dims
    for name, arr in inputs.items():
        if arr.shape != ref_shape:
            raise ValueError(f"{name} shape mismatch: expected {ref_shape}, got {arr.shape}")
        if arr.dims != ref_dims:
            raise ValueError(f"{name} dims mismatch: expected {ref_dims}, got {arr.dims}")

# --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
# --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
# --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

def build_psc_date_map(chl_dataset=None, sst_dataset=None, get_date_prod="CHL", map_subset=None, input_period='D',
                       dates=None, overwrite=False, verbose=False, debug=False, **kwargs):
    """
    Purpose:
        Constructs a date -> (chl_path, sst_path, psc_output_path, is_up_to_date)
        processing map using `get_prod_files()` and compares output modification times
        against input files.

    Input Parameters:
        chl_dataset (str, optional): Chlorophyll dataset identifier (e.g., 'OCCCI'). Default is None.
        sst_dataset (str, optional): SST dataset identifier (e.g., 'ACSPO', 'CORALSST'). Default is None.
        get_date_prod (str, optional): Anchor product ('CHL' or 'SST') used to build the target date list
            when `dates` is None. Default is 'CHL'.
        map_subset (str, optional): Regional subset code (e.g., 'NES', 'NWA'). Default is None.
        input_period (str, optional): Period code of input/output files (e.g., 'D'). Default is 'D'.
        dates (list of str, optional): Date range or list of dates ('YYYYMMDD') to process. Default is None.
        overwrite (bool, optional): Reserved flag for pipeline compatibility. Default is False.
        verbose (bool, optional): If True, prints per-date status and missing-file warnings. Default is False.
        debug (bool, optional): If True, passes debug logging to `get_prod_files()`. Default is False.
        **kwargs: Additional keyword arguments accepted for pipeline compatibility.

    Returns:
        dict: Mapping of `'YYYYMMDD'` date strings to 4-element tuples
            `(chl_path, sst_path, psc_output_path, is_up_to_date)`.
    """

    # Get files
    chl_files = get_prod_files('CHL', dataset=chl_dataset, period=input_period, map_subset=map_subset, daterange=dates, verbose=verbose, debug=debug)
    sst_files = get_prod_files('SST', dataset=sst_dataset, period=input_period, map_subset=map_subset, daterange=dates, verbose=verbose, debug=debug)
    
    # Extract metadata from first CHL file
    if not chl_files:
        raise ValueError("No CHL files found to derive metadata.")
    
    # Extract valid date strings
    chl_dates = get_source_file_dates(chl_files, format="yyyymmdd", placeholder=None)
    sst_dates = get_source_file_dates(sst_files, format="yyyymmdd", placeholder=None)

    # Build reverse maps (date → file)
    chl_map = {d: f for d, f in zip(chl_dates, chl_files) if d}
    sst_map = {d: f for d, f in zip(sst_dates, sst_files) if d}

    # Build PSC file map
    #output_dir = make_product_output_dir('CHL','PSC',dataset=chl_dataset,subset=subset)
    output_dir = get_filepath('PSC',dataset=chl_dataset,map_subset=map_subset,getfilepath=True,make_dir=True)
    
    parsed_info = parse_dataset_info(output_dir)
    info = parsed_info[0] if isinstance(parsed_info, list) else parsed_info

    psc_map = {}
    for date in chl_dates:
        filename = f"D_{date}-{map_subset or 'GLOBAL'}-{info['dataset']}-PSC-Turner.nc"
        psc_map[date] = os.path.join(output_dir, filename)

    # Normalize get_date_prod
    prod_key = (get_date_prod or "CHL").upper()

    # Get date list
    target_dates = get_dates(dates)
    if target_dates is None:
        if prod_key == "CHL":
            target_dates = sorted(chl_map.keys())
        elif prod_key == "SST":
            target_dates = sorted(sst_map.keys())
        else:
            raise ValueError(f"Invalid get_date_prod value: '{get_date_prod}'")

     # Build mapping for dates present in CHL and all other inputs
    psc_data_map = {}
    up_to_date_count = 0  # Initialize the tracker
    for date in target_dates:
        if date in chl_map and date in sst_map:
            chl_path = chl_map[date]
            sst_path = sst_map[date]
            psc_path = psc_map[date] #os.path.join(output_dir, f"D_{date}-{info['dataset']}-{info['version']}-{info['dataset_map']}-PSC-Turner.nc")

            # Check if PSC file exists and is newer than all inputs
            if os.path.exists(psc_path):
                psc_mtime = os.path.getmtime(psc_path)
                input_mtimes = [os.path.getmtime(p) for p in [chl_path, sst_path]]
                is_up_to_date = all(psc_mtime > m for m in input_mtimes)
            else:
                is_up_to_date = False

            if is_up_to_date:
                up_to_date_count += 1  # Increment for existing files
                if verbose: print(f"✅ PSC is current for {date}")
            else:
                if verbose: print(f"⏳ Need to process PSC for {date}")

            psc_data_map[date] = (chl_path, sst_path, psc_path, is_up_to_date)
        else:
            if verbose: print(f"⚠ Missing data for {date}: CHL {'✅' if date in chl_map else '❌'}  SST {'✅' if date in sst_map else '❌'} ")

    # --- FINAL MAP SUMMARY ---
    needs_update_count = len(psc_data_map) - up_to_date_count
    print("-" * 60)
    print(f"📊 PHYTOPLANKTON SIZE CLASS SUMMARY: PSC | DAILY | {map_subset or 'GLOBAL'}")
    print(f"✅ Up-to-date:  {up_to_date_count}/{len(psc_data_map)}")
    print(f"⏳ To process:  {needs_update_count} files")
    print("-" * 60)
    return psc_data_map

# --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
# --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
# --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

def psc_turner(chl, sst):
    """
    Purpose:
        Calculates micro-, nano-, and picoplankton size class fractions of total
        chlorophyll-a using the Northeast U.S. regionally tuned Turner et al. (2021)
        SST-dependent lookup table model.

    Input Parameters:
        chl (float, np.ndarray, or xr.DataArray): Chlorophyll-a concentration (mg m-3).
        sst (float, np.ndarray, or xr.DataArray): Sea surface temperature (degrees C).

    Returns:
        tuple: `(fmicro, fnano, fpico, total_chl)` wrapped to match the input type and
            coordinates of `chl`.
    """
    chl_template = chl  # Preserve original type/coords before converting

    def wrap_output(data, template):
        if isinstance(template, xr.DataArray):
            if isinstance(data, xr.DataArray):
                return data
            return xr.DataArray(data, dims=template.dims, coords=template.coords)
        elif isinstance(template, np.ndarray):
            return np.asarray(data)
        elif np.isscalar(template):
            arr = np.asarray(data)
            return arr.item() if arr.ndim == 0 else arr
        else:
            return data

    # Convert inputs to arrays if they're scalars
    if np.isscalar(chl):
        chl = np.asarray(chl, dtype=float)
    if np.isscalar(sst):
        sst = np.asarray(sst, dtype=float)

    # Track valid pixels (both finite, chl > 0)
    valid_chl = np.isfinite(chl) & (chl > 0)
    valid_sst = np.isfinite(sst)
    valid = valid_chl & valid_sst

    chl_clean = np.where(valid, chl, np.nan)

    # ===> Get the SST look-up file
    lutdir = env["lookuptable_path"]
    lutpath = os.path.join(lutdir, 'TURNER_PSIZE_SST_LUT_VER1.csv')

    sstlut = pandas.read_csv(lutpath, index_col='SST')
    sstlut = sstlut.to_xarray().sortby("SST")

    # Replace NaNs temporarily with a valid LUT value so .sel(method="nearest") never fails
    fallback_sst = float(sstlut["SST"].values[0])
    if isinstance(sst, xr.DataArray):
        sst_lookup = sst.where(valid_sst, fallback_sst)
    else:
        sst_lookup = np.where(valid_sst, sst, fallback_sst)

    # ===> Find the coefficients from the LUT based on the input SST
    sst_coeffs = sstlut.sel({"SST": sst_lookup}, method="nearest")

    # ===> Calculate the phytoplankton size class fractions
    c1 = sst_coeffs.COEFF1.values
    c2 = sst_coeffs.COEFF2.values
    c3 = sst_coeffs.COEFF3.values
    c4 = sst_coeffs.COEFF4.values

    fpico = (c3 * (1 - np.exp(-1 * (c4 / c3) * chl_clean))) / chl_clean
    fnanopico = (c1 * (1 - np.exp(-1 * (c2 / c1) * chl_clean))) / chl_clean
    fnano = fnanopico - fpico
    fmicro = (chl_clean - (c1 * (1 - np.exp(-1 * (c2 / c1) * chl_clean)))) / chl_clean

    # Ensure invalid SST pixels stay NaN
    fpico = np.where(valid, fpico, np.nan)
    fnano = np.where(valid, fnano, np.nan)
    fmicro = np.where(valid, fmicro, np.nan)
    total_chl = chl_clean

    return (
        wrap_output(fmicro, chl_template),
        wrap_output(fnano, chl_template),
        wrap_output(fpico, chl_template),
        wrap_output(total_chl, chl_template),
    )

# --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
# --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
# --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def process_daily_psc(chl, sst, output_psc_file, history=None, sourceinfo=None):
    """
    Purpose:
        Processes aligned daily CHL and SST DataArrays: validates inputs, masks invalid
        pixels, computes Turner et al. (2021) PSC fractions, attaches CF-compliant
        variable and global metadata, and writes the NetCDF4 output file.

    Input Parameters:
        chl (xr.DataArray): Daily chlorophyll-a DataArray.
        sst (xr.DataArray): Daily sea surface temperature DataArray aligned to `chl`.
        output_psc_file (str or Path): Destination NetCDF4 output file path.
        history (str, optional): Provenance history string to store in global attributes. Default is None.
        sourceinfo (dict, optional): Nested metadata dict with 'CHL' and 'SST' dataset/version entries. Default is None.

    Returns:
        None: Writes the processed PSC NetCDF4 file directly to `output_psc_file`.
    """
    # 1️⃣ Check the chl and sst
    validate_inputs(chl, sst)

    # 2️⃣  Create a mask of missing data
    def generate_valid_mask(*arrays):
        mask = arrays[0].notnull()
        for arr in arrays[1:]:
            mask = mask & arr.notnull()  # ✅ safe: creates new object each time
        return mask
    valid_mask = generate_valid_mask(chl, sst)
    assert valid_mask.shape == chl.shape, f"valid_mask shape mismatch: expected {chl.shape}, got {valid_mask.shape}"
    
    if valid_mask.shape != chl.shape:
        raise ValueError("valid_mask shape mismatch: expected {}, got {}".format(chl.shape, valid_mask.shape))

    chl_valid = chl.where(valid_mask)
    sst_valid = sst.where(valid_mask)

    # 3️⃣ Calculate PSC on non-missing data and create dataset    
    fmicro, fnano, fpico, total_chl = psc_turner(chl_valid, sst_valid)
        
    # 4️⃣ Create output dataset
    def ensure_shape(var, template):
        if isinstance(var, xr.DataArray):
            var = var.data
        if var.shape != template.shape:
            return np.broadcast_to(var, template.shape)
        return var
    
    ds_out = xr.Dataset({
        "PSC_fmicro": (chl.dims, ensure_shape(fmicro, chl)),
        "PSC_fnano": (chl.dims, ensure_shape(fnano, chl)),
        "PSC_fpico": (chl.dims, ensure_shape(fpico, chl)),
        "CHL": (chl.dims, ensure_shape(total_chl, chl))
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
    attrs["product_name"] = build_product_attributes("PSC")["long_name"]
    attrs = attrs | get_summary_metadata("PSC")
    attrs["references"] = get_reference_metadata('PSC_TURNER',refs_only=True)

    # Source Metadata
    if history: attrs["history"] = history
    chl_source = get_source_metadata(sourceinfo["CHL"]["dataset"],dataset_version=sourceinfo["CHL"]["version"],source_prefix="source_chl")
    sst_source = get_source_metadata(sourceinfo["SST"]["dataset"],dataset_version=sourceinfo["SST"]["version"],source_prefix="source_sst")
    attrs = attrs | chl_source | sst_source
    
    # Add metadta to the output dataset
    ds_out.attrs = attrs

    # 7️⃣ Save results
    ds_out.to_netcdf(output_psc_file,encoding=encoding,format='NETCDF4', engine='h5netcdf')
# --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
# --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
# --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def process_single_day(date, chl_file, sst_file, output_file, sst_ds, chl_nc_var, sst_nc_var, map_subset, merged_info, verbose, debug):
    """
    Purpose:
        Standalone worker function that opens a single day's CHL file, slices and aligns
        the matching regridded SST time step, builds provenance history, and delegates
        to `process_daily_psc()` for NetCDF4 output generation.

    Input Parameters:
        date (str): Target date string ('YYYYMMDD').
        chl_file (str): Path to the daily CHL NetCDF file.
        sst_file (str): Path to the source daily SST NetCDF file (used for history metadata).
        output_file (str): Destination PSC NetCDF4 output path.
        sst_ds (xr.Dataset): Batch-regridded SST dataset aligned to the CHL grid.
        chl_nc_var (str): Internal NetCDF variable name for CHL.
        sst_nc_var (str): Internal NetCDF variable name for SST.
        map_subset (str or None): Regional subset code (e.g., 'NES').
        merged_info (dict): Parsed dataset/version metadata dict for CHL and SST.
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
        
        # Force the slice into memory immediately to detach from massive array
        sst = sst_ds.sel(time=target_time, method='nearest', tolerance=pd.Timedelta('1D'), drop=False)[sst_nc_var].load()         
              
        chl_date = pd.to_datetime(chl["time"].values[0]).date()
        sst_date = pd.to_datetime(sst["time"].values).date()

        if chl_date == sst_date:
            sst = sst.expand_dims(time=chl["time"])
            sst["time"] = chl["time"]
        else:
            raise ValueError(f"Date mismatch: chl={chl_date}, sst={sst_date}")

        # Subset CHL and SST if requested
        if map_subset:
            chl = subset_dataset(chl, map_subset)
            sst = subset_dataset(sst, map_subset)
        
        chl, sst = xr.align(chl, sst, join="exact")

        chl_source = get_source_metadata(merged_info["CHL"]["dataset"],dataset_version=merged_info["CHL"]["version"],source_prefix="source_chl")
        sst_source = get_source_metadata(merged_info["SST"]["dataset"],dataset_version=merged_info["SST"]["version"],source_prefix="source_sst")

        history = " ".join([f"{build_product_attributes('PSC')['long_name']} is calculated using the Northeast U.S. regionally tuned phytoplankton size class model based on Turner et al. {get_reference_metadata('PSC_TURNER')[0]['year']}. ",
                f"The input chlorophyll file ({os.path.basename(chl_file)}) is from the {chl_source['source_chl_title']}. ",
                f"The input sea surface temperature file ({os.path.basename(sst_file)}) is from the {sst_source['source_sst_title']}. ",
                f"The SST data were regridded to the CHL grid using xESMF bilinear regridding {get_reference_metadata('xesmf')[0]['citation']}."
        ])
        
        process_daily_psc(chl, sst, output_file, history=history, sourceinfo=merged_info)
        elapsed = (time.perf_counter() - start_time) / 60
        
        return date, True, elapsed, None
        
    except Exception as e:
        if debug:
            import traceback
            traceback.print_exc()
        return date, False, 0, str(e)
        
    finally:
        # Force RAM garbage collection
        try:
            chl_ds.close()
        except: pass
        gc.collect()


def run_psc_pipeline(chl_dataset=None,
                    sst_dataset=None,
                    daterange=None,
                    map_subset='NES',
                    parallel_runs=1,
                    overwrite=False,
                    verbose=False,
                    debug=False,
                    logfile=None
                    ):
    """
    Purpose:
        Orchestrates the full daily Phytoplankton Size Class (PSC) pipeline year by year:
        builds date-to-file maps, batch-regrids SST onto the CHL grid, and computes and
        writes daily Turner et al. (2021) PSC NetCDF4 outputs sequentially or in parallel.

    Input Parameters:
        chl_dataset (str, optional): Chlorophyll dataset identifier (e.g., 'OCCCI').
            Defaults to the default CHL dataset if None. Default is None.
        sst_dataset (str, optional): SST dataset identifier (e.g., 'ACSPO', 'CORALSST'). Default is None.
        daterange (list of str, optional): Date range (`['YYYYMMDD', 'YYYYMMDD']`) to process.
            Defaults to the full dataset record if None. Default is None.
        map_subset (str, optional): Regional subset code (e.g., 'NES', 'NWA'). Default is 'NES'.
        parallel_runs (int, optional): Number of parallel worker processes. Default is 1.
        overwrite (bool, optional): If True, reprocesses dates even if outputs are up-to-date. Default is False.
        verbose (bool, optional): If True, prints detailed progress updates. Default is False.
        debug (bool, optional): If True, prints full tracebacks on error. Default is False.
        logfile (str or bool, optional): Log file path, or 'auto'/True to autogenerate. Default is None.

    Returns:
        None: Daily PSC NetCDF4 files are written directly to disk.

    Examples:
        # Process the full default CHL/SST record for the NES region
        run_psc_pipeline(logfile="auto", verbose=True)

        # Process January 1998 using CORALSST
        run_psc_pipeline(sst_dataset="CORALSST", daterange=["19980101", "19980131"])
    """
    map_subset = map_subset or "NES"  # Default to NES if None provided

    original_stdout = sys.stdout 

    if logfile in ["auto", True]:
        logfile = generate_logfile_path("phytosize", prods=['PSC'], dataset=chl_dataset, env_dict=env)    
        
    should_log = verbose or bool(logfile)

    if logfile:
        os.makedirs(os.path.dirname(logfile), exist_ok=True)
        sys.stdout = DualLogger(logfile)
        print("\n" + "="*80)
        print(f"🟢 PHYTOPLANKTON SIZE CLASS PIPELINE RUN STARTED: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"📄 Logging to: {logfile}")
        print("="*80)

    # Determine Start and End Years of the chl_dataset
    if not chl_dataset:
        chl_dataset = get_default_product_dataset('CHL')
        if verbose: print(f"ℹ️ No CHL dataset provided. Defaulting to: {chl_dataset}")
    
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

    if should_log: print(f"\n🚀 Starting Phytoplankton Size Class Pipeline...")
    try:
        for target_year in range(min_year, max_year + 1):
            if verbose: print(f"\n{'='*60}\n🗓️ PROCESSING YEAR: {target_year}\n{'='*60}")
            
            # Build the exact bounding dates for this specific year
            year_bounds = [f"{target_year}0101", f"{target_year}1231"]
            
            if should_log: print(f"\n🚀 Building PSC data map for {target_year}...")
            # 1️⃣ Build date→file map
            psc_data_map = build_psc_date_map(dates=year_bounds,
                                            chl_dataset=chl_dataset,
                                            sst_dataset=sst_dataset,
                                            map_subset=map_subset,
                                            verbose=verbose)

            # 2️⃣ Filter dates to run and Track Progress
            dates_to_run = []
            skipped_tasks = []
            created_tasks = []
            failed_tasks = []
            
            for date, info in psc_data_map.items():
                chl_path, sst_path, psc_path, up_to_date = info
                file_name = os.path.basename(psc_path)
                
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
                print("🏁 PHYTOPLANKTON SIZE CLASS PIPELINE FINISHED SUMMARY")
                print("="*60)
                print(f"📥 Input dates found:       {len(psc_data_map)}")
                print(f"⏭  Existing files skipped:  {len(skipped_tasks)}")
                print(f"🆕 New files created:       0")
                print("="*60)
                continue

            if should_log: print(f"\n🚀 Processing {total_dates} dates...")

            # 3️⃣ Collect input files
            chl_files = [psc_data_map[d][0] for d in dates_to_run]
            sst_files = [psc_data_map[d][1] for d in dates_to_run]
            output_files = [psc_data_map[d][2] for d in dates_to_run]

            # 4️⃣ Get input data information
            chl_parse = parse_dataset_info(chl_files[0])
            sst_parse = parse_dataset_info(sst_files[0])

            chl_info = chl_parse[0] if isinstance(chl_parse, list) else chl_parse
            sst_info = sst_parse[0] if isinstance(sst_parse, list) else sst_parse

            merged_info = {
                chl_info["product"]: chl_info,
                sst_info["product"]: sst_info,
            }

            chl_source = get_source_metadata(chl_info["dataset"],dataset_version=chl_info["version"],source_prefix="source_chl")
            sst_source = get_source_metadata(sst_info["dataset"],dataset_version=sst_info["version"],source_prefix="source_sst")

            chl_nc_var = get_nc_prod(chl_info['dataset'],'CHL')
            sst_nc_var = get_nc_prod(sst_info['dataset'],'SST')

            # 5️⃣ Batch regrid SST
            if should_log: print(f"Regridding SST files to CHL grid...")
            sst_ds = regrid_wrapper(chl_files, sst_files, source_vars=[sst_nc_var], daterange=dates_to_run, map_subset=map_subset)
            
            # 6️⃣ Execute Daily Loop (Sequential or Parallel)
            import concurrent.futures
            if should_log: print(f"Writing PSC files to {os.path.dirname(output_files[0])}")

            if parallel_runs == 1:
                for i, (date, chl_file, sst_file, output_file) in enumerate(zip(dates_to_run, chl_files, sst_files, output_files), start=1):
                    date, success, elapsed, error = process_single_day(date, chl_file, sst_file, output_file, sst_ds, chl_nc_var, sst_nc_var, map_subset, merged_info, verbose, debug)
                    
                    if success:
                        created_tasks.append(date)
                        if should_log: print(f"  ✅ Created: {os.path.basename(output_file)}, file {i} of {total_dates} ({round((i / total_dates) * 100)}%) after {elapsed:.2f} minutes.")
                    else:
                        failed_tasks.append(f"{date}: {error}")
                        if should_log: print(f"  ❌ Error creating {os.path.basename(output_file)}: {error}")
            else:
                if should_log: print(f"\n  ⚡ Launching {total_dates} daily tasks across {parallel_runs} parallel workers...")
                with concurrent.futures.ProcessPoolExecutor(max_workers=parallel_runs) as executor:
                    future_to_date = {
                        executor.submit(process_single_day, date, chl_file, sst_file, output_file, sst_ds, chl_nc_var, sst_nc_var, map_subset, merged_info, verbose, debug): date
                        for date, chl_file, sst_file, output_file in zip(dates_to_run, chl_files, sst_files, output_files)
                    }
                    
                    completed_count = 0
                    for future in concurrent.futures.as_completed(future_to_date):
                        completed_count += 1
                        date, success, elapsed, error = future.result()
                        out_filename = os.path.basename(psc_data_map[date][2])
                        
                        if success:
                            created_tasks.append(date)
                            if should_log: print(f"  ✅ [Parallel] Created: {out_filename}, file {completed_count} of {total_dates} ({round((completed_count / total_dates) * 100)}%) after {elapsed:.2f} minutes.")
                        else:
                            failed_tasks.append(f"{date}: {error}")
                            if should_log: print(f"  ❌ [Parallel] Error creating {out_filename}: {error}")

            # --- FINAL SUMMARY REPORT ---
            print("\n" + "="*60)
            print("🏁 PHYTOPLANKTON SIZE CLASS PIPELINE FINISHED SUMMARY")
            print("="*60)
            print(f"📥 Input dates found:       {len(psc_data_map)}")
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
