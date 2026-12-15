import os
from pathlib import Path
from datetime import datetime
from utilities import bootstrap_environment
env = bootstrap_environment(verbose=False)

"""
Purpose:
    PROCESSING_UTILITIES provides shared operational helpers for satellite processing
    pipelines, including standardized timestamped logfile path generation.

Main Functions:
    - generate_logfile_path: Builds and creates a standardized timestamped logfile path for a given pipeline run.

Helper Functions:
    - None

Copyright:
    Copyright (C) 2026, Department of Commerce, National Oceanic and Atmospheric Administration, National Marine Fisheries Service,
    Northeast Fisheries Science Center, Narragansett Laboratory.
    This software may be used, copied, or redistributed as long as it is not sold and this copyright notice is reproduced on each copy made.
    This routine is provided AS IS without any express or implied warranties whatsoever.

Author:
    This program was written on December 14, 2026 by Kimberly J. W. Hyde, Northeast Fisheries Science Center | NOAA Fisheries | U.S. Department of Commerce, 28 Tarzwell Dr, Narragansett, RI 02882

Modification History:
    Dec 14, 2026 - KJWH: Standardized module header, function docstring, and numbered within-function comments to match NOAA/NEFSC documentation style.
"""


def generate_logfile_path(pipeline_type, prods=None, dataset=None, env_dict=None):
    """
    Purpose:
        Generates a standardized, timestamped logfile path under `satlogs_path/<pipeline_type>/`
        and ensures the target log directory exists.

    Input Parameters:
        pipeline_type (str): Name of the pipeline subdirectory and prefix (e.g., 'stats', 'anomaly', 'extract').
        prods (str or list of str, optional): Product name(s) to include in the logfile name. Default is None.
        dataset (str, optional): Dataset identifier to include in the logfile name (e.g., 'OCCCI'). Default is None.
        env_dict (dict, optional): Environment dictionary containing 'satlogs_path'.
            Defaults to the module-level `env` if None. Default is None.

    Returns:
        str: Full file path to the generated logfile
            (`satlogs_path/<pipeline_type>/YYYYMMDD_HHMMSS_<pipeline_type>[-<dataset>]_[_<prods>].log`).

    Examples:
        # Generate a logfile path for a chlorophyll and SST anomaly run
        log_path = generate_logfile_path("anomaly", prods=["CHL", "SST"], dataset="OCCCI")
    """
    # 1. Resolve base log directory from environment (with local fallback)
    if env_dict is None:
        env_dict = env

    base_log_dir = env_dict.get('satlogs_path')
    if not base_log_dir:
        base_log_dir = Path.cwd() / "logs" / "satprocessing"

    # 2. Create the pipeline-specific subdirectory (e.g., 'anomaly' or 'stats')
    log_dir = Path(base_log_dir) / pipeline_type.lower()
    log_dir.mkdir(parents=True, exist_ok=True)

    # 3. Format timestamp, optional product(s), and optional dataset filename components
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    if prods:
        prod_str = f"_{'-'.join(prods) if isinstance(prods, list) else str(prods)}"
    else:
        prod_str = ""

    ds_str = f"-{dataset}" if dataset else ""

    filename = f"{timestamp}_{pipeline_type}{ds_str}_{prod_str}.log"
    return str(log_dir / filename)
