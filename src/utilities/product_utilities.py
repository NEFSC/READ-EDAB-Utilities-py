from importlib.resources import path

from utilities import bootstrap_environment
env = bootstrap_environment(verbose=False)

from utilities import dataset_defaults, get_dataset_products, parse_dataset_info, resolve_dataset_grid, get_period_info, get_source_file_dates, get_daterange

"""
Purpose:
    PRODUCT_UTILITIES is a collection of utility functions for managing product-level
    defaults, dataset routing, product family resolution, log-normal classification,
    and source NetCDF internal variable mapping.

Main Functions:
    - product_defaults: Returns the default/primary dataset and data-type location for each product.
    - get_default_product_dataset: Returns the default dataset name for a given product or subproduct.
    - get_base_product: Identifies the parent product family from a subproduct or statistical variable name.
    - is_log_product: Identifies whether a product is log-normally distributed and requires ratio/log-difference anomalies.
    - netcdf_product_defaults: Returns the mapping of logical product codes to internal source NetCDF variable names.
    - get_nc_prod: Resolves the internal source NetCDF variable name for a given dataset and product.

Helper Functions:
    - None

Copyright:
    Copyright (C) 2026, Department of Commerce, National Oceanic and Atmospheric Administration, National Marine Fisheries Service,
    Northeast Fisheries Science Center, Narragansett Laboratory.
    This software may be used, copied, or redistributed as long as it is not sold and this copyright notice is reproduced on each copy made.
    This routine is provided AS IS without any express or implied warranties whatsoever.

Author:
    This program was written on August 01, 2025 by Kimberly J. W. Hyde, Northeast Fisheries Science Center | NOAA Fisheries | U.S. Department of Commerce, 28 Tarzwell Dr, Narragansett, RI 02882

Modification History:
    Sep 18, 2025 - KJWH: Moved product specific functions from file_utilities to dataset_utilities.
                         Overhauled get_prod_files to be more dynamic and find STATS files based on the period code.
    Oct 21, 2026 - KJWH: Added get_default_product_dataset function to quickly get the default dataset for a given product.
    Oct 27, 2026 - KJWH: Added get_base_product function to identify the main product family from a subproduct name.
                         Updated get_default_product_dataset to route through get_base_product, allowing subproducts to successfully inherit their parent family's default dataset.
    Oct 28, 2026 - KJWH: Added is_log_product() to indicate which products are log-normally distributed.
    Dec 14, 2026 - KJWH: Standardized module header (Copyright, Modification History, Main/Helper Functions),
                         updated all function docstrings (Purpose, Input Parameters, Returns, Examples),
                         and added section banners to match NOAA/NEFSC documentation style.
"""


# --- PRODUCT & DATASET DEFAULTS ---

def product_defaults():
    """
    Purpose:
        Returns the default product-to-dataset routing table mapping each logical product
        code to its canonical product name, primary dataset, and base data location
        ('SOURCE' or 'PRODUCTS').

    Input Parameters:
        None

    Returns:
        dict: Dictionary mapping uppercase product codes (str) to 3-element tuples
            `(canonical_product, default_dataset, data_location)`.

    Examples:
        # Look up the default routing tuple for chlorophyll-a
        defaults = product_defaults()
        prod_name, dataset, location = defaults["CHL"]
    """
    # The default product name, dataset, and source data location
    prod_info_map = {
        'CHL': ('CHL','OCCCI', 'SOURCE'),
        'CHLOR_A': ('CHLOR_A','OCCCI','PRODUCTS'),
        'SST': ('SST','ACSPO', 'SOURCE'),
        'PP': ('PP','OCCCI', 'PRODUCTS'),
        'PSC': ('PSC','OCCCI', 'PRODUCTS'),
        'RRS': ('RRS','OCCCI', 'SOURCE'),
        'PAR': ('PAR','GLOBCOLOUR','SOURCE'),
        'IPAR': ('IPAR','PACE','SOURCE'),
        'AVW': ('AVW','OCCCI','PRODUCTS'),
        'KD': ('KD','OCCCI','SOURCE'),
        'IOP': ('IOP','OCCCI','SOURCE'),
        'MOANA': ('MOANA','PACE','SOURCE'),
        'CARBON': ('CARBON','PACE','SOURCE'),
        'FLH': ('FLH','PACE','SOURCE'),
        'PIC': ('PIC','GLOBCOLOUR','SOURCE'),
        'POC': ('POC','GLOBCOLOUR','SOURCE'),
        'SST_TEMP': ('SST','ACSPONRT', 'SOURCE'),
        'CHL_FRONTS': ('CHL_FRONTS','OCCCI', 'PRODUCTS'),
        'SST_FRONTS': ('SST_FRONTS','ACSPO', 'PRODUCTS'),
        'FRONTS': ('SST_FRONTS','ACSPO', 'PRODUCTS'),
        'BTEMP': ('BTEMP','GLORYS','SOURCE'),
        'TEMP': ('TEMP','GLORYS','SOURCE'),
        'BSAL':('BSAL','GLORYS','SOURCE'),
        'SSAL':('SSAL','GLORYS','SOURCE'),
        'MLD':('MLD','NA','SOURCE'),
        'MLT':('MLT','GLORYS','SOURCE'),
        'DO': ('DO','MOM6','SOURCE'),
        'ARAG': ('ARAG','MOM6','SOURCE')
    }

    return prod_info_map


def get_default_product_dataset(product_name):
    """
    Purpose:
        Resolves the default dataset name for a given product or subproduct by routing
        through `get_base_product()` and `product_defaults()`.

    Input Parameters:
        product_name (str): Logical product or subproduct name (e.g., 'CHL', 'SST', 'PP_VGPM').

    Returns:
        str: Default dataset name associated with the product family (e.g., 'OCCCI', 'ACSPO').

    Examples:
        # Retrieve the default dataset for Primary Productivity
        ds = get_default_product_dataset("PP_VGPM")
    """
    # 1. Resolve base product family and validate against product_defaults
    info = product_defaults()
    base_prod = get_base_product(product_name)

    if base_prod not in info:
        raise KeyError(f"Unknown product '{base_prod}'. "
                       f"Available products: {list(info.keys())}")

    # 2. Extract and return default dataset entry
    entry = info[base_prod]
    if len(entry) < 2:
        raise ValueError(
            f"Product '{prod_key}' does not contain a dataset entry. "
            f"Expected tuple of length ≥ 2, got: {entry}"
        )

    return entry[1]


# --- PRODUCT FAMILY & DISTRIBUTION CLASSIFICATION ---

def get_base_product(subproduct_name):
    """
    Purpose:
        Identifies the main parent product family from a subproduct or statistical
        variable name (e.g., 'PSC_micro' -> 'PSC', 'PP_VGPM' -> 'PP', 'RRS_412' -> 'RRS').

    Input Parameters:
        subproduct_name (str): Product, subproduct, or statistical variable name.

    Returns:
        str or None: Uppercase base product code, or None if `subproduct_name` is empty/None.

    Examples:
        # Resolve parent family from a subproduct or stat column name
        get_base_product("PP_VGPM")      # -> 'PP'
        get_base_product("CHL_MEDIAN")   # -> 'CHL'
    """
    if not subproduct_name: return None

    subproduct_name = subproduct_name.upper().strip()

    # 1. Primary Mapping Logic (catch known underscore prefixes)
    if subproduct_name.startswith('PSC_'):
        return 'PSC'
    elif subproduct_name.startswith('PP_'):
        return 'PP'
    elif subproduct_name.startswith('RRS_'):
        return 'RRS'
    elif subproduct_name.startswith('APH_'):
        return 'APH'
    elif subproduct_name.startswith('ADG_'):
        return 'ADG'
    elif subproduct_name.startswith('BBB_'):
        return 'BBB'

    # 2. Fallback: exact match against registered base products
    defaults = product_defaults()
    if subproduct_name in defaults:
        return subproduct_name

    # 3. Last Resort: strip standard statistical suffixes and re-check defaults
    stat_suffixes = ['_MEAN', '_MEDIAN', '_MAX', '_MIN', '_STD', '_SUM', '_VAR', '_COUNT', '_ANOM']
    for suffix in stat_suffixes:
        if subproduct_name.endswith(suffix):
            base_attempt = subproduct_name.replace(suffix, '')
            if base_attempt in defaults:
                return base_attempt

    # Default to returning itself if no rule matches
    return subproduct_name


def is_log_product(prod):
    """
    Purpose:
        Identifies whether a product is log-normally distributed and requires
        a ratio/log-difference anomaly calculation instead of a standard arithmetic difference.

    Input Parameters:
        prod (str): Logical product or variable name (e.g., 'CHL', 'SST', 'PSC_FMICRO').

    Returns:
        bool: True if the product requires log-normal (ratio/logdif) anomaly processing,
            False otherwise.

    Examples:
        # Check distribution type before computing anomalies
        is_log_product("CHL")         # -> True
        is_log_product("PSC_FMICRO")  # -> False
    """
    v_upper = str(prod).upper()

    # 1. Explicitly exclude size-class fractions (standard arithmetic difference)
    if 'FMICRO' in v_upper or 'FNANO' in v_upper or 'FPICO' in v_upper:
        return False

    # 2. Match known log-normal product indicators
    log_indicators = ['CHL', 'KD490', 'POC', 'PSC_MICRO', 'PSC_NANO', 'PSC_PICO', 'PP_']

    return any(ind in v_upper for ind in log_indicators)


# --- SOURCE NETCDF VARIABLE MAPPING ---

def netcdf_product_defaults():
    """
    Purpose:
        Returns the nested lookup dictionary mapping each dataset and logical product
        code to the corresponding internal variable name found in raw source NetCDF files.

    Input Parameters:
        None

    Returns:
        dict: Nested dictionary of `{dataset_code: {product_code: nc_var_name}}`.
    """
    return {
        'ACSPO': {
            'SST': 'sea_surface_temperature',
            'SST_GRADMAG': 'sst_gradient_magnitude',
            'SST_GRADDIR': 'sst_gradient_direction',
            'SST_BIAS': 'sses_bias'
        },
        'ACSPO_NRT': {
            'SST': 'sea_surface_temperature',
            'SST_GRADMAG': 'sst_gradient_magnitude',
            'SST_GRADDIR': 'sst_gradient_direction',
            'SST_BIAS': 'sses_bias'
        },
        'CORALSST': {
            'SST': 'analysed_sst',
        },
        'OISST': {
            'SST': 'SST',
        },
        'MUR': {
            'SST': 'analysed_sst',
        },
        'AVHRR': {
            'SST': 'sea_surface_temperature',
        },
        'GLOBCOLOUR': {
            'PAR': 'PAR_mean',
            'CHL': 'CHL1_mean',
            'PIC': 'PIC_mean',
            'POC': 'POC_mean',
        },
        'OCCCI': {
            'CHL': 'chlor_a',
            'RRS_412': 'Rrs_412',
            'RRS_443': 'Rrs_443',
            'RRS_490': 'Rrs_490',
            'RRS_510': 'Rrs_510',
            'RRS_560': 'Rrs_560',
            'RRS_665': 'Rrs_665',
        },
        'PACE': {
            'CHL': 'chlor_a',
            'PAR': 'par_day_planar_above',
            'IPAR': 'ipar_plana_above',
            'RRS': 'Rrs',
            'AVW': 'avw',
            'MOANA_PRO': 'prococcus_moana',
            'MOANA_SYN': 'synococcus_moana',
            'MOANA_PICO': 'picoeuk_moana',
            'PYTHO_CARBON': 'carbon_phyto',
            'FLH': 'nflh'
        },
        'GLORYS': {
            'BTEMP': 'bottomT',
            'BSAL': 'bottomS',
            'MLT': 'mlotst'
        },
        'TESTDATASET': {
            'SST_MEAN': 'sst_mean',
            'SST_MAX': 'sst_max',
        },
        'MOM6': {
            'DO': 'btm_o2',
            'ARAG': 'aragonite_saturation'
        }
    }


def get_nc_prod(dataset,product):
    """
    Purpose:
        Resolves the internal source NetCDF variable name for a given dataset and
        logical product code, supporting exact and unambiguous substring matching.

    Input Parameters:
        dataset (str): Dataset key (e.g., 'OCCCI', 'GLOBCOLOUR', 'ACSPO').
        product (str): Logical product key (e.g., 'CHL', 'SST', 'PAR').

    Returns:
        str or None: Internal NetCDF variable name (e.g., 'chlor_a', 'CHL1_mean'),
            or None if the dataset is unknown, no match is found, or the match is ambiguous.

    Examples:
        # Look up the internal chlorophyll variable name for OC-CCI
        var_name = get_nc_prod("OCCCI", "CHL")  # -> 'chlor_a'
    """
    # 1. Normalize keys and verify dataset exists
    dataset_name = dataset.upper()
    product_name = product.upper()

    dataset_map = netcdf_product_defaults()

    if dataset_name not in dataset_map:
        print(f"[ERROR] Dataset '{dataset_name}' not found.")
        return None

    product_map = dataset_map[dataset_name]

    # 2. Check for an exact product match
    if product_name in product_map:
        return product_map[product_name]

    # 3. Fall back to unambiguous substring (fuzzy) match
    fuzzy_matches = []

    for key in product_map:
        if product_name in key or key in product_name:
            fuzzy_matches.append((key, product_map[key]))

    if len(fuzzy_matches) == 1:
        return fuzzy_matches[0][1]
    elif len(fuzzy_matches) > 1:
        print(f"[ERROR] Ambiguous product name '{product_name}'. Multiple matches found:")
        for key, val in fuzzy_matches:
            print(f"  - Product key: {key}, internal name: {val}")
        return None
    else:
        print(f"[ERROR] No match found for product '{product_name}' in dataset '{dataset_name}'.")
        return None
