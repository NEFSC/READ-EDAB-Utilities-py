# utilities/notebook_utilities.py
from pathlib import Path
from .environment import bootstrap_environment, find_env_directory

"""
Purpose:
    NOTEBOOK_UTILITIES provides helper functions for initializing the satellite
    processing environment from Jupyter notebooks based on the active working directory.

Main Functions:
    - init_notebook_environment: Dynamically resolves the Resources directory from the notebook's working directory and bootstraps the environment.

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


def init_notebook_environment(verbose=False):
    """
    Purpose:
        Dynamically resolves the Resources (or EDAB_Resources) base directory starting
        from the notebook's current working directory and returns the bootstrapped
        environment dictionary.

    Input Parameters:
        verbose (bool, optional): If True, prints the resolved Resources path and
            environment bootstrap details. Default is False.

    Returns:
        dict: Bootstrapped environment dictionary returned by `bootstrap_environment()`.

    Examples:
        # Initialize the environment at the top of a Jupyter notebook
        env = init_notebook_environment(verbose=True)
    """
    # 1. Strictly use the directory where the notebook is running
    anchor_path = Path.cwd().resolve()

    # 2. Locate the Resources or EDAB_Resources directory relative to the notebook anchor
    resources_path = find_env_directory(anchor_path, ["resources", "edab_resources"])

    if not resources_path:
        raise OSError(f"[INIT] 'Resources' or 'EDAB_Resources' not found starting from: {anchor_path}")

    if verbose:
        print(f"[INIT] Dynamically resolved RESOURCES base path: {resources_path}")

    # 3. Call the main bootstrap script using the notebook's anchor
    return bootstrap_environment(start_path=anchor_path, verbose=verbose)
