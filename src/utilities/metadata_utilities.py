from utilities import dataset_defaults
from utilities import get_current_utc_timestamp
from utilities import format_iso_duration
import pandas as pd
import numpy as np
import xarray as xr
import os
import math
import netCDF4
from typing import Optional, Dict, Any
from datetime import datetime
from typing import Dict
import re

from utilities import bootstrap_environment
env = bootstrap_environment(verbose=False)

"""
Purpose:
    METADATA_UTILITIES reads metadata from lookup tables (EDAB_metadata.xlsx) and
    dynamically generates CF-compliant global, geospatial, temporal, source, reference,
    summary, and variable-level metadata dictionaries for NetCDF and NCCSV files.

Main Functions:
    - get_metadata_table: Reads an Excel workbook with multiple metadata sheets into dictionaries.
    - load_all_metadata: Loads all metadata attributes and lookup tables from an Excel file into a nested dictionary.
    - get_default_metadata: Returns default values for all required attributes in a given metadata sheet.
    - get_lut_metadata: Dynamically injects program, project, and contributor metadata fields using lookup tables.
    - get_geospatial_metadata: Generates geospatial metadata from an existing NetCDF file or an xarray Dataset/DataArray.
    - get_temporal_metadata: Generates temporal metadata including date stamps and ISO 8601 time coverage.
    - get_reference_metadata: Retrieves reference metadata for one or more models from LUT_References.
    - get_source_metadata: Retrieves source dataset metadata for a given dataset and version from LUT_Datasets.
    - build_product_attributes: Builds variable-level metadata for a product short_name, handling wavelengths, aliases, and anomalies.
    - build_stat_attributes: Builds CF-compliant variable attributes for statistical products using LUT_Stats.
    - get_summary_metadata: Builds summary metadata for a product, including keyword expansion and overrides.

Helper Functions:
    - metadata_dict_to_df: Converts a metadata dictionary to a DataFrame with normalized uppercase column names.
    - extract_metadata_from_attrs: Extracts and rounds numeric metadata attributes from an existing attribute dictionary.
    - get_lut_products: Parses the LUT_Products sheet into a dictionary keyed by uppercase short_name.
    - get_fill_value: Retrieves the _FillValue for a given xarray or netCDF4 variable.

Copyright:
    Copyright (C) 2026, Department of Commerce, National Oceanic and Atmospheric Administration, National Marine Fisheries Service,
    Northeast Fisheries Science Center, Narragansett Laboratory.
    This software may be used, copied, or redistributed as long as it is not sold and this copyright notice is reproduced on each copy made.
    This routine is provided AS IS without any express or implied warranties whatsoever.

Author:
    This program was written on September 08, 2025 by Kimberly J. W. Hyde, Northeast Fisheries Science Center | NOAA Fisheries | U.S. Department of Commerce, 28 Tarzwell Dr, Narragansett, RI 02882

Modification History:
    Sep 08, 2025 - KJWH: Initial code written.
    Oct 14, 2026 - KJWH: Added `is_anomaly` flag to `build_product_attributes` to pull `long_name_anomaly` and `standard_name_anomaly` from LUT_Products.
    Dec 14, 2026 - KJWH: Standardized module header (Copyright, Modification History, removed stray citation tags),
                         added missing docstring for extract_metadata_from_attrs(), and standardized all 15 function
                         docstrings (Purpose, Input Parameters, Returns, Examples) to match NOAA/NEFSC documentation style.
"""

ISO_RESOLUTION_MAP = {
                "daily": "P1D",
                "weekly": "P1W",
                "monthly": "P1M",
                "seasonal": "P3M",
                "annual": "P1Y"
            }

def metadata_dict_to_df(sheet_dict: dict) -> pd.DataFrame:
    """
    Purpose:
        Converts a row-indexed metadata dictionary into a pandas DataFrame with
        stripped, uppercase column names.

    Input Parameters:
        sheet_dict (dict): Dictionary returned by `get_metadata_table()` for a lookup sheet.

    Returns:
        pd.DataFrame: DataFrame with normalized uppercase column headers.
    """
    df = pd.DataFrame.from_dict(sheet_dict, orient="index")

    # Normalize column names: strip whitespace and uppercase
    df.columns = [col.strip().upper() for col in df.columns]

    return df

def get_metadata_table(metapath=None,sheet=None) -> dict:
    """
    Purpose:
        Reads one or all sheets from the EDAB metadata Excel workbook into dictionaries,
        parsing schema sheets into `{attribute: {required, default}}` and lookup tables
        into row-indexed dictionaries.

    Input Parameters:
        metapath (str or Path, optional): Path to the Excel metadata workbook.
            Defaults to `env["metadata_path"] / "EDAB_metadata.xlsx"`. Default is None.
        sheet (str, optional): Specific sheet name to parse (e.g., 'General', 'LUT_Products').
            If None, parses and returns all sheets. Default is None.

    Returns:
        dict: Parsed dictionary for the requested sheet, or `{sheet_name: sheet_dict}` for all sheets.

    Examples:
        # Load the LUT_Products lookup sheet
        lut_prods = get_metadata_table(sheet="LUT_Products")
    """

    if metapath is None:
        dir = env["metadata_path"]
        metapath = os.path.join(dir,'EDAB_metadata.xlsx')

    xls = pd.ExcelFile(metapath)
    sheet_map = {s.lower(): s for s in xls.sheet_names}

    def parse_sheet(sheet_name):
        df = xls.parse(sheet_name)
        df.columns = [str(c).strip().lower() for c in df.columns]
        
        if df.empty or df.dropna(how="all").empty:
            return {}

        if {"attribute", "required", "default"}.issubset(df.columns):
            return {
                str(row["attribute"]).strip(): {
                    "required": bool(row.get("required", False)),
                    "default": str(row.get("default", "")).strip() if pd.notna(row.get("default")) else None
                }
                for _, row in df.iterrows()
                if pd.notna(row.get("attribute"))
            }
        else:
            first_col = df.columns[0]
            # Return all rows as index-keyed dict
            return {
                i: {col: row[col] for col in df.columns}
                for i, row in df.iterrows()
                if pd.notna(row.get(first_col))
            }

    if sheet:
        if sheet not in xls.sheet_names:
            available = ", ".join(xls.sheet_names)
            raise ValueError(f"Sheet '{sheet}' not found. Available sheets: {available}")
        return parse_sheet(sheet)

    return {sheet_name: parse_sheet(sheet_name) for sheet_name in xls.sheet_names}

def load_all_metadata(metadata_path=None) -> Dict[str, Dict[str, Dict[str, Any]]]:
    """
    Purpose:
        Loads all metadata schema sheets and lookup tables from the EDAB metadata
        Excel workbook into a standardized nested dictionary.

    Input Parameters:
        metadata_path (str or Path, optional): Path to the Excel metadata workbook.
            Defaults to the environment default if None. Default is None.

    Returns:
        dict: Nested dictionary `{sheet_name: {attribute_name: {'required': bool, 'default': value}}}`
            for schema sheets, and preserved row dictionaries for `LUT_*` sheets.

    Examples:
        # Load all metadata definitions and inspect General defaults
        all_meta = load_all_metadata()
        general_defs = all_meta.get("General", {})
    """
    all_sheets = get_metadata_table(metapath=metadata_path)  # {sheet_name: {attribute_name: value_dict}}
    metadata = {}

    for sheet_name, sheet_dict in all_sheets.items():
        rows = []
        for attr, attr_dict in sheet_dict.items():
            if isinstance(attr_dict, dict):
                rows.append({
                    "attribute": attr,
                    "required": bool(attr_dict.get("required", False)),
                    "default": attr_dict.get("default", None)
                })
            elif isinstance(attr_dict, (str, int, float)):
                rows.append({
                    "attribute": attr,
                    "required": False,
                    "default": attr_dict
                })
            else:
                # Unexpected type — preserve raw value
                rows.append({
                    "attribute": attr,
                    "required": False,
                    "default": None
                })

        df = pd.DataFrame(rows)
        df.columns = [str(col).lower().strip() for col in df.columns]

        # If it's a LUT sheet, preserve full row structure
        if sheet_name.lower().startswith("lut_"):
            metadata[sheet_name] = {
                row["attribute"]: {
                    k: v for k, v in row.items() if k != "attribute"
                }
                for _, row in df.iterrows()
                if pd.notna(row.get("attribute"))
            }
        else:
            metadata[sheet_name] = {
                str(row["attribute"]).strip(): {
                    "required": bool(row.get("required", False)),
                    "default": str(row.get("default", "")).strip() if pd.notna(row.get("default")) else None
                }
                for _, row in df.iterrows()
                if pd.notna(row.get("attribute"))
            }

    return metadata

def get_default_metadata(metadata_path: Optional[str] = None,sheet: str = "General") -> Dict[str, Any]:
    """
    Purpose:
        Returns a dictionary of default values for all attributes marked as required
        (with non-empty defaults) in the specified metadata sheet.

    Input Parameters:
        metadata_path (str or Path, optional): Path to the Excel metadata workbook. Default is None.
        sheet (str, optional): Target metadata sheet name (case-insensitive). Default is 'General'.

    Returns:
        dict: Dictionary mapping required attribute names to their default values.

    Examples:
        # Retrieve required default global attributes
        attrs = get_default_metadata(sheet="General")
    """
    metadata_definitions = load_all_metadata(metadata_path)

    # Normalize sheet names to lowercase for case-insensitive lookup
    sheet_map = {s.lower(): s for s in metadata_definitions.keys()}
    sheet_key = sheet.strip().lower()

    if sheet_key not in sheet_map:
        available = ", ".join(metadata_definitions.keys())
        raise KeyError(f"❌ Sheet '{sheet}' not found. Available sheets: {available}")

    sheet_meta = metadata_definitions[sheet_map[sheet_key]]
    required_defaults = {
        attr: meta.get("default")
        for attr, meta in sheet_meta.items()
        if meta.get("required") is True and meta.get("default") not in [None, "", False]
    }

    return required_defaults

def extract_metadata_from_attrs(attrs: dict, keys: list, round_digits: int = 5) -> dict:
    """
    Purpose:
        Extracts a subset of keys from an existing attribute dictionary, rounding
        numeric (or numeric-string) values to `round_digits` decimal places.

    Input Parameters:
        attrs (dict): Source attribute dictionary (e.g., `ds.attrs`).
        keys (list of str): Attribute keys to extract.
        round_digits (int, optional): Number of decimal places for rounding numeric values. Default is 5.

    Returns:
        dict: Extracted metadata dictionary containing only non-None keys from `keys`.
    """
    metadata = {}
    for key in keys:
        value = attrs.get(key)
        if value is None:
            continue
        try:
            if isinstance(value, (float, int, np.number)):
                metadata[key] = round(float(value), round_digits)
            elif isinstance(value, str):
                parsed = float(value)
                metadata[key] = round(parsed, round_digits)
            else:
                metadata[key] = value
        except (ValueError, TypeError):
            metadata[key] = value
    return metadata

def get_lut_metadata(metadata: dict=None,
                     metapath: str = None,
                     add_program: str = None,
                     add_project: str = None,
                     add_contributor: str = None) -> dict:
    """
    Purpose:
        Dynamically injects program, project, and contributor metadata fields from
        `LUT_Programs`, `LUT_Projects`, and `LUT_Contributors`, prefixing keys with
        'program_', 'project_', or 'contributor_' and only filling missing fields.

    Input Parameters:
        metadata (dict, optional): Existing metadata dictionary to enrich. Initializes an empty dict if None. Default is None.
        metapath (str or Path, optional): Path to the Excel metadata workbook. Default is None.
        add_program (str, optional): Program name/alias to look up in `LUT_Programs`. Default is None.
        add_project (str, optional): Project name/alias to look up in `LUT_Projects`. Default is None.
        add_contributor (str, optional): Contributor name/alias to look up in `LUT_Contributors`. Default is None.

    Returns:
        dict: Updated metadata dictionary with injected lookup table attributes.

    Examples:
        # Inject EDAB program metadata into global attributes
        attrs = get_lut_metadata(add_program="Ecosystem Dynamics and Assessment Branch")
    """
    if metadata is None:
        metadata = {}

    # Load lookup tables
    all_sheets = get_metadata_table(metapath=metapath)
    try:
        lut_programs = all_sheets["LUT_Programs"]
        lut_projects = all_sheets["LUT_Projects"]
        lut_contributors = all_sheets["LUT_Contributors"]
    except KeyError as e:
        raise ValueError(f"Missing required sheet: {e}")

    def normalize_lut(lut: dict, alias_field="name", canonical_field="fullname") -> dict:
        """
        Builds a lookup dict where each alias (from `alias_field`) maps to its canonical metadata.
        Ensures all aliases resolve to the same metadata block keyed by `canonical_field`.
        """
        normalized = {}
        for i, entry in lut.items():
            if not isinstance(entry, dict):
                continue
            alias = str(entry.get(alias_field, "")).strip()
            canonical = str(entry.get(canonical_field, "")).strip()
            if not alias or not canonical:
                continue
            metadata = {
                field.lower(): str(value).strip() if pd.notna(value) else None
                for field, value in entry.items()
                if field not in [alias_field, canonical_field]
            }
            metadata["name"] = canonical  # Ensure canonical name is always present
            normalized[alias] = metadata
        return normalized

    programs = normalize_lut(lut_programs)
    projects = normalize_lut(lut_projects)
    contributors = normalize_lut(lut_contributors)

    # Inject program metadata
    if add_program:
        if add_program not in programs:
            available = ", ".join(programs.keys())
            raise ValueError(f"Program '{add_program}' not found in LUT_Programs. Available: {available}")

        # Inject program_name first
        metadata.setdefault("program_name", programs[add_program]["name"])

        # Inject remaining program metadata
        for key, value in programs[add_program].items():
            meta_key = f"program_{key}"
            if value and meta_key not in metadata and meta_key != "program_name":
                metadata[meta_key] = value

    # Inject project metadata
    if add_project:
        if add_project not in projects:
            available = ", ".join(projects.keys())
            raise ValueError(f"Project '{add_project}' not found in LUT_Projects. Available: {available}")
        
        # Inject project_name first
        metadata.setdefault("project_name", projects[add_project]["name"])
        # Inject remaining project metadata
        for key, value in projects[add_project].items():
            meta_key = f"project_{key}"
            if value and meta_key not in metadata and meta_key != "project_name":
                metadata[meta_key] = value
        
    
    if add_contributor:
        if add_contributor not in contributors:
            available = ", ".join(contributors.keys())
            raise ValueError(f"Contributor '{add_contributor}' not found in LUT_Projects. Available: {available}")
        
        metadata.setdefault("contributor_name", add_project)
        for key, value in contributors[add_contributor].items():
            meta_key = f"contributor_{key}"
            if value and meta_key not in metadata and meta_key != "contributor_name":
                metadata[meta_key] = value

    return metadata

def get_geospatial_metadata(filepath: Optional[str] = None,
                            dataset: Optional[xr.Dataset] = None,
                            default_depth: float = 0.0,
                            round_digits: int = 5,
                            metadata_path: Optional[str] = None,
                            ) -> Dict[str, Any]:
    """
    Purpose:
        Generates CF/ACDD geospatial metadata attributes either by copying from an
        existing NetCDF file or by deriving lat/lon/vertical bounds and resolutions
        from an xarray Dataset or DataArray, filling defaults from the 'Geospatial' sheet.

    Input Parameters:
        filepath (str or Path, optional): Path to an existing NetCDF file to copy geospatial attributes from. Default is None.
        dataset (xr.Dataset or xr.DataArray, optional): In-memory xarray object to derive bounds from. Default is None.
        default_depth (float, optional): Surface vertical depth assumed if no vertical coordinate exists. Default is 0.0.
        round_digits (int, optional): Decimal places for rounding coordinate bounds and resolutions. Default is 5.
        metadata_path (str or Path, optional): Path to the Excel metadata workbook. Default is None.

    Returns:
        dict: Dictionary of CF/ACDD `geospatial_*` metadata attributes.

    Examples:
        # Derive geospatial bounds from an xarray Dataset
        geo_attrs = get_geospatial_metadata(dataset=ds)
    """
    def is_required(attr: str, schema: dict) -> bool:
        return schema.get(attr, {}).get("required", False) is True
    
    default_attrs = get_metadata_table(metapath=metadata_path, sheet="Geospatial")
    
    metadata = {}

    if filepath:
        with xr.open_dataset(filepath) as ds:
            geospatial_keys = [k for k in ds.attrs if k.startswith("geospatial_")]
            metadata = extract_metadata_from_attrs(ds.attrs, geospatial_keys, round_digits)

       # Fill in missing attributes from defaults
        for key, meta_def in default_attrs.items():
            default_value = meta_def.get("default")
            if key not in metadata and default_value not in [None, "", False]:
                metadata[key] = default_value
       
        return metadata

    elif isinstance(dataset, (xr.Dataset, xr.DataArray)):
        ds = dataset.to_dataset() if isinstance(dataset, xr.DataArray) else dataset

        lat_name = next((v for v in ds.coords if 'lat' in v.lower()), None)
        lon_name = next((v for v in ds.coords if 'lon' in v.lower()), None)
        vert_name = next((v for v in ds.coords if 'lev' in v.lower() or 'z' in v.lower()), None)

        if not lat_name or not lon_name:
            raise ValueError("Could not infer coordinate names for latitude and longitude.")

        lat = ds[lat_name].values
        lon = ds[lon_name].values

        metadata.update({
            'geospatial_lat_min': round(float(np.min(lat)), round_digits),
            'geospatial_lat_max': round(float(np.max(lat)), round_digits),
            'geospatial_lat_resolution': round(float(np.mean(np.diff(np.sort(lat)))), round_digits),
            'geospatial_lat_units': ds[lat_name].attrs.get('units', default_attrs.get('geospatial_lat_units')),

            'geospatial_lon_min': round(float(np.min(lon)), round_digits),
            'geospatial_lon_max': round(float(np.max(lon)), round_digits),
            'geospatial_lon_resolution': round(float(np.mean(np.diff(np.sort(lon)))), round_digits),
            'geospatial_lon_units': ds[lon_name].attrs.get('units', default_attrs.get('geospatial_lon_units')),
        })

        if vert_name:
            vert = ds[vert_name].values
            metadata.update({
                'geospatial_vertical_min': round(float(np.min(vert)), round_digits),
                'geospatial_vertical_max': round(float(np.max(vert)), round_digits),
                'geospatial_vertical_units': ds[vert_name].attrs.get('units', default_attrs.get('geospatial_vertical_units')),
                'geospatial_vertical_positive': ds[vert_name].attrs.get('positive', default_attrs.get('geospatial_vertical_positive')),
                'geospatial_vertical_resolution': round(float(np.mean(np.diff(np.sort(vert)))), round_digits)
            })
        else:
            if is_required("geospatial_vertical_min", default_attrs):
                metadata["geospatial_vertical_min"] = round(default_depth, round_digits)
            if is_required("geospatial_vertical_max", default_attrs):
                metadata["geospatial_vertical_max"] = round(default_depth, round_digits)
            if is_required("geospatial_vertical_units", default_attrs):
                metadata["geospatial_vertical_units"] = default_attrs["geospatial_vertical_units"]["default"]
            if is_required("geospatial_vertical_positive", default_attrs):
                metadata["geospatial_vertical_positive"] = default_attrs["geospatial_vertical_positive"]["default"]
            if is_required("geospatial_vertical_resolution", default_attrs):
                metadata["geospatial_vertical_resolution"] = default_attrs["geospatial_vertical_resolution"]["default"]
            
        # Fill in remaining defaults
        for key, meta_def in default_attrs.items():
            default_value = meta_def.get("default")
            if key not in metadata and default_value not in [None, "", False]:
                metadata[key] = default_value

        return metadata

    else:
        raise ValueError("Either use_inputdata_path or use_current_data must be provided.")

def get_temporal_metadata(ds: Optional[xr.Dataset] = None,
                          include_dates: bool = True,
                          include_time_coverage: bool = True,
                          resolution_mode: str = "auto",  # options: "auto", "daily", "weekly", "monthly", "seasonal", "annual"
                          metadata_path: Optional[str] = None
                          ) -> Dict[str, Any]:
    """
    Purpose:
        Generates CF/ACDD temporal metadata including UTC date stamps and ISO 8601
        time coverage bounds, duration, and resolution, filling defaults from the 'Temporal' sheet.

    Input Parameters:
        ds (xr.Dataset, optional): Dataset containing a 'time' coordinate for computing
            `time_coverage_*` attributes. Default is None.
        include_dates (bool, optional): If True, populates required `date_*` attributes with
            current UTC timestamps or sheet defaults. Default is True.
        include_time_coverage (bool, optional): If True and `ds` is provided, computes
            `time_coverage_start`, `time_coverage_end`, `time_coverage_duration`, and
            `time_coverage_resolution`. Default is True.
        resolution_mode (str, optional): Resolution mode: 'auto', 'daily', 'weekly',
            'monthly', 'seasonal', or 'annual'. Default is 'auto'.
        metadata_path (str or Path, optional): Path to the Excel metadata workbook. Default is None.

    Returns:
        dict: Dictionary of CF/ACDD temporal metadata attributes.

    Examples:
        # Generate temporal coverage and date metadata for a dataset
        temp_attrs = get_temporal_metadata(ds=ds, resolution_mode="auto")
    """
    
    metadata = {}

    # Load defaults from metadata sheet
    default_attrs = get_metadata_table(metapath=metadata_path, sheet="Temporal")

    if include_dates:
        for key, rule in default_attrs.items():
            if not key.startswith("date_"):
                continue  # Skip non-date attributes
            required = rule.get("required", False)
            default = rule.get("default", None)

            if not required:
                continue  # Skip non-required fields

            metadata[key] = (
                get_current_utc_timestamp() if default in [None, "", False] else default
            )

    if include_time_coverage and ds is not None:
        time_name = next((v for v in ds.coords if 'time' in v.lower()), None)
        if not time_name:
            raise ValueError("Time coordinate not found in dataset.")

        time_vals = ds[time_name].values
        if len(time_vals) == 0:
            raise ValueError("Time coordinate is empty.")

        start = np.datetime64(np.min(time_vals), 'D')
        end = np.datetime64(np.max(time_vals), 'D')
        duration_days = max((end - start).astype(int), 1)

        # Determine resolution
        if resolution_mode == "auto":
            diffs = np.diff(np.sort(time_vals))
            resolution_days = np.mean(diffs) / np.timedelta64(1, 'D') if len(diffs) > 0 else 1
            resolution_iso = format_iso_duration(resolution_days)
        else:
            resolution_days = {
                "daily": 1,
                "weekly": 7,
                "monthly": 30,
                "seasonal": 90,
                "annual": 365
            }.get(resolution_mode.lower())
            if resolution_days is None:
                raise ValueError(f"Unsupported resolution_mode: {resolution_mode}")
            resolution_iso = ISO_RESOLUTION_MAP.get(resolution_mode.lower(), format_iso_duration(resolution_days))

        metadata.update({
            "time_coverage_start": str(start),
            "time_coverage_end": str(end),
            "time_coverage_duration": format_iso_duration(duration_days),
            "time_coverage_resolution": resolution_iso
        })

    # Inject defaults for any missing fields
    for key, rule in default_attrs.items():
        required = rule.get("required", False)
        default = rule.get("default", None)

        if not required:
            continue  # Skip non-required fields

        if key not in metadata:
            if default in [None, "", False]:
                continue  # Skip if no default and not already set
            metadata[key] = default

    return metadata


def get_reference_metadata(models: list, metapath: str = None, refs_only: bool = False) -> dict:
    """
    Purpose:
        Retrieves citation and reference metadata for one or more models or products
        from `LUT_References`, optionally flattening all references into a single string.

    Input Parameters:
        models (str or list of str): Model or product key(s) to look up in `LUT_References`.
        metapath (str or Path, optional): Path to the Excel metadata workbook. Default is None.
        refs_only (bool, optional): If True, returns a single semicolon-delimited citation
            string; if False, returns a list of reference dictionaries. Default is False.

    Returns:
        list of dict or str: List of reference metadata dictionaries when `refs_only=False`,
            or a single flattened reference string when `refs_only=True`.

    Examples:
        # Retrieve a flattened reference string for chlorophyll-a
        ref_str = get_reference_metadata("CHL", refs_only=True)
    """
    def normalize_lut(lut_references):
        """
        Converts LUT_References into a dict keyed by model name.
        Handles both DataFrame and dict-of-dict formats.
        """
        normalized = {}

        if isinstance(lut_references, pd.DataFrame):
            for _, row in lut_references.iterrows():
                model = str(row.get("model", "")).strip()
                if model:
                    normalized[model] = row.to_dict()
        elif isinstance(lut_references, dict):
            for entry in lut_references.values():
                model = str(entry.get("model", "")).strip()
                if model:
                    normalized[model] = entry
        else:
            raise TypeError("LUT_References must be a DataFrame or dict of dicts")

        return normalized
    
    def flatten_references(ref_entries: list) -> str:
        lines = []
        for entry in ref_entries:
            ref_text = entry.get("references", "")
            if ref_text:
                for line in ref_text.splitlines():
                    cleaned = line.strip().rstrip(".")
                    if cleaned:
                        lines.append(f"{cleaned};")
        return " ".join(lines).rstrip(";") + "." if lines else ""

    # Load LUT_References    
    lut_refs = get_metadata_table(metapath=metapath, sheet="LUT_References")

    if not isinstance(models, list):
        models = [models]

    # Normalize keys for lookup
    normalized_refs = normalize_lut(lut_refs)

    results = []
    for model in models:
        model_key = str(model).strip()
        if model_key not in normalized_refs:
            available = ", ".join(sorted(normalized_refs.keys()))
            raise ValueError(f"Model '{model_key}' not found in LUT_References. Available: {available}")

        entry = normalized_refs[model_key]
        clean_entry = {
            k: str(int(v)) if k == "year" and isinstance(v, (float, int)) else str(v).strip() if isinstance(v, str) else v
            for k, v in entry.items()
            if pd.notna(v)
        }
        results.append(clean_entry)

    if refs_only:
        return flatten_references(results)

    return results

def get_source_metadata(dataset: str, dataset_version: str = None, source_prefix: str = "source", metapath: str = None, ds_attrs: dict = None) -> dict:
    """
    Purpose:
        Retrieves source dataset provenance metadata for a given dataset and version
        from `LUT_Datasets`, prefixing keys with `source_prefix` and optionally
        propagating selected original file attributes from `ds_attrs`.

    Input Parameters:
        dataset (str): Dataset name (e.g., 'OCCCI', 'ACSPO', 'GLOBCOLOUR').
        dataset_version (str, optional): Dataset version string (e.g., 'V6.0').
            Resolves automatically from `LUT_Datasets` or `dataset_defaults()` if None. Default is None.
        source_prefix (str, optional): Prefix prepended to returned attribute keys. Default is 'source'.
        metapath (str or Path, optional): Path to the Excel metadata workbook. Default is None.
        ds_attrs (dict, optional): Original global attributes from a source NetCDF file
            to copy/rename under `source_prefix`. Default is None.

    Returns:
        dict: Dictionary of prefixed source provenance attributes including 'source_version'.

    Examples:
        # Retrieve OC-CCI V6.0 source metadata
        src_attrs = get_source_metadata("OCCCI", dataset_version="V6.0")
    """
    def is_nan(val):
        return isinstance(val, float) and math.isnan(val)


    # Load and reshape
    lut_raw = get_metadata_table(metapath=metapath, sheet="LUT_Datasets")
    lut_nested = {}
    for row in lut_raw.values():
        ds = str(row.get("dataset", "")).strip().upper()
        if not ds:
            continue

        # Get the version and treat NaN or empty string as missing
        ver_raw = row.get("version", "")
        ver_clean = str(ver_raw).strip().upper() if ver_raw is not None else ""
        ver_key = ver_clean if ver_clean and not (isinstance(ver_raw, float) and math.isnan(ver_raw)) else "__NOVERSION__"

        if ver_key in lut_nested.get(ds, {}):
            raise ValueError(f"Duplicate entry for dataset '{ds}', version '{ver_key}' in LUT_Datasets")

        metadata = {k: v for k, v in row.items() if k not in ["dataset", "version"]}
        lut_nested.setdefault(ds, {})[ver_key] = metadata

    dataset_key = dataset.strip()
    dataset_upper = dataset_key.upper()

    if dataset_key not in lut_nested:
        raise ValueError(f"Dataset '{dataset}' not found. Available: {', '.join(sorted(lut_nested.keys()))}")

    version_dict = lut_nested[dataset_key]

    # Use default version if none provided
    if not dataset_version:
        version_keys = list(version_dict.keys())

        # If only one version exists, use it
        if len(version_keys) == 1:
            dataset_version = version_keys[0]

        # If multiple versions exist, try dataset_defaults
        else:
            default_entry = dataset_defaults().get(dataset_upper)
            if default_entry:
                dataset_version = default_entry[0]
            else:
                raise ValueError(
                    f"Multiple versions found for dataset '{dataset}' but no default specified. "
                    f"Available: {', '.join(sorted(version_keys))}"
                )
    # Return requested version if available
    if dataset_version in version_dict:
        metadata = version_dict[dataset_version]
        # Filter out NaN values and prefix keys
        filtered = {
            f"{source_prefix}_{k}": v
            for k, v in metadata.items()
            if v is not None and not (isinstance(v, float) and math.isnan(v))
        }

        # Include the version explicitly
        filtered["source_version"] = dataset_version

        # Dynamic renaming if specific attributes are provided
        if ds_attrs is not None:
            rename_map = {
                "product_name": f"{source_prefix}_product_name",
                "contact": f"{source_prefix}_contact",
                "institution": f"{source_prefix}_institution",
                "references": f"{source_prefix}_references",
                "copyright": f"{source_prefix}_copyright"
            }
            for old_key, new_key in rename_map.items():
                if old_key in ds_attrs:
                    filtered[new_key] = str(ds_attrs[old_key]).strip()

        return filtered

    # Raise error if version not found
    available_versions = sorted(version_dict.keys())
    raise ValueError(f"Version '{dataset_version}' not found for dataset '{dataset}'. Available: {', '.join(available_versions)}")

def get_lut_products(metapath: str = None) -> dict:
    """
    Purpose:
        Parses the `LUT_Products` sheet into a clean dictionary keyed by uppercase
        `short_name`, dropping NaN values.

    Input Parameters:
        metapath (str or Path, optional): Path to the Excel metadata workbook. Default is None.

    Returns:
        dict: Nested dictionary `{short_name: {attribute: value, ...}}`.
    """
    lut_raw = get_metadata_table(metapath=metapath, sheet="LUT_Products")
    lut_clean = {}

    for row in lut_raw.values():
        short_name = str(row.get("short_name", "")).strip().upper()
        if not short_name:
            continue

        # Drop NaNs and normalize keys
        metadata = {
            str(k).strip(): v
            for k, v in row.items()
            if v is not None and not (isinstance(v, float) and math.isnan(v))
        }

        lut_clean[short_name] = metadata

    return lut_clean

def build_product_attributes(product: str, metapath: str = None,  _FillValue=None, is_anomaly=False, verbose=False) -> dict:
    """
    Purpose:
        Builds a CF-compliant variable attribute dictionary for a product short_name
        using the 'Products', 'LUT_Products', and 'LUT_Prodnames' sheets. Dynamically
        handles spectral wavelengths (e.g., 'RRS_412'), product aliases, `_FillValue`
        overrides, and anomaly naming swaps.

    Input Parameters:
        product (str): Product short_name or alias (e.g., 'CHL', 'RRS_412', 'PP_VGPM').
        metapath (str or Path, optional): Path to the Excel metadata workbook. Default is None.
        _FillValue (float or int, optional): Optional `_FillValue` override. Default is None.
        is_anomaly (bool, optional): If True, swaps in `long_name_anomaly` and
            `standard_name_anomaly` when defined in `LUT_Products`. Default is False.
        verbose (bool, optional): If True, prints spectral detection, alias resolution,
            and missing-attribute warnings. Default is False.

    Returns:
        dict: Dictionary of variable-level CF metadata attributes.

    Examples:
        # Build attributes for chlorophyll-a anomalies
        attrs = build_product_attributes("CHL", is_anomaly=True)
    """
    product_meta = get_metadata_table(metapath=metapath, sheet="Products")
    lut_products = get_lut_products(metapath)
    lut_prodnames = get_metadata_table(metapath=metapath, sheet="LUT_Prodnames")

    product_key = product.strip().upper()

    # Detect Wavelength Products (e.g., RRS_412 -> Base: RRS, Wavelength: 412)
    # The regex looks for letters at the start, an underscore, and numbers at the end
    match = re.match(r"^([A-Z]+)_(\d+)$", product_key)
    if match:
        base_product = match.group(1)
        wavelength = int(match.group(2))
        if verbose: print(f"  🌈 Detected spectral product: Base='{base_product}', Wavelength='{wavelength}' nm")
    else:
        base_product = product_key
        wavelength = None

    product_row = None

    # Find matching product in LUT_Products
    for row in lut_products.values():
        short_name = str(row.get("short_name", "")).strip().upper()
        if short_name == base_product:
            product_row = row
            break

    # Fallback: resolve canonical name via LUT_Prodnames
    if not product_row:
        if verbose: print(f"⚠️ Product '{product}' not found in LUT_Products. Attempting alias resolution via LUT_Prodnames.")
        for alias_row in lut_prodnames.values():
            alias = str(alias_row.get("prodname", "")).strip().upper()
            canonical = str(alias_row.get("product", "")).strip().upper()
            comment = alias_row.get("comment", None)

            if alias == base_product:
                for row in lut_products.values():
                    short_name = str(row.get("short_name", "")).strip().upper()
                    if short_name == canonical:
                        product_row = row.copy()
                        break  # ✅ Only break once product_row is valid

                if product_row and comment and isinstance(comment, str) and comment.strip():
                    product_row["comment"] = comment.strip()
                break  # ✅ Stop after first alias match
    
    if not product_row:
        raise ValueError(f"Product '{base_product}' not found in LUT_Products")

    attributes = {}
    missing_required = []

    for attr, meta in product_meta.items():
        attr_name = str(attr).strip()
        is_required = str(meta.get("required", "")).strip().upper() == "TRUE"

        # Special handling for _FillValue override
        if attr_name == "_FillValue" and _FillValue is not None:
            attributes["_FillValue"] = _FillValue
        elif attr_name in product_row and pd.notna(product_row[attr_name]):
            attributes[attr_name] = product_row[attr_name]
        elif is_required:
            missing_required.append(attr_name)

    # 🎯 OVERRIDE WITH ANOMALY NAMES IF REQUESTED
    if is_anomaly:
        if "long_name_anomaly" in product_row and pd.notna(product_row["long_name_anomaly"]):
            attributes["long_name"] = str(product_row["long_name_anomaly"]).strip()
        if "standard_name_anomaly" in product_row and pd.notna(product_row["standard_name_anomaly"]):
            attributes["standard_name"] = str(product_row["standard_name_anomaly"]).strip()
    
    # Inject Wavelength Metadata
    if wavelength:
        # Append the wavelength to the long_name if it exists
        if "long_name" in attributes:
            attributes["long_name"] = f"{attributes['long_name']} at {wavelength} nm"
        
        # Add a specific wavelength attribute to the dictionary
        attributes["wavelength"] = f"{wavelength} nm"

    if missing_required:
        for attr in missing_required:
            if verbose: print(f"⚠️ Required attribute '{attr}' is missing for product '{product}' and should be added manually to LUT_Products.")

    return attributes

def build_stat_attributes(base_prod: str, stat_name: str, metapath: str = None, _FillValue=None, verbose=False) -> dict:
    """
    Purpose:
        Builds CF-compliant variable attributes for statistical or anomaly products by
        starting from `build_product_attributes()` and applying modifiers (long_name_modifier,
        cell_methods, units_modifier) from `LUT_Stats`.

    Input Parameters:
        base_prod (str): Base product short_name (e.g., 'CHL', 'SST', 'PSC_micro').
        stat_name (str): Statistic name to look up in `LUT_Stats` (e.g., 'mean', 'median', 'count', 'anomaly').
        metapath (str or Path, optional): Path to the Excel metadata workbook. Default is None.
        _FillValue (float or int, optional): Optional `_FillValue` override. Default is None.
        verbose (bool, optional): If True, prints verbose lookup details. Default is False.

    Returns:
        dict: Dictionary of CF-compliant variable attributes for the requested statistic.

    Examples:
        # Build attributes for monthly median chlorophyll-a
        stat_attrs = build_stat_attributes("CHL", "median")
    """

    stat_key = stat_name.strip().lower()
    # Let build_product_attributes know if we are building an anomaly variable
    is_anomaly = (stat_key == "anomaly")

    # 1. Get the base attributes (e.g., for CHL)
    attrs = build_product_attributes(base_prod, metapath=metapath, _FillValue=_FillValue, is_anomaly=is_anomaly, verbose=verbose)
    
    # 2. Load the new LUT_Stats table
    lut_stats = get_metadata_table(metapath=metapath, sheet="LUT_Stats")
    
    # Restructure lut_stats to be keyed by the 'stat' column
    stat_info = {}
    for row in lut_stats.values():
        s = str(row.get('stat', '')).strip().lower()
        if s:
            stat_info[s] = row
            
    stat_key = stat_name.strip().lower()
    
    # 3. Apply the statistical modifiers to make it CF-compliant
    if stat_key in stat_info:
        info = stat_info[stat_key]
        
        # Modify long_name (e.g., "Chlorophyll Concentration" -> "Chlorophyll Concentration Mean")
        if "long_name" in attrs and pd.notna(info.get("long_name_modifier")):
            attrs["long_name"] = f"{attrs['long_name']} {str(info['long_name_modifier']).strip()}"
            
        # Add cell_methods (Crucial for CF-compliance)
        if pd.notna(info.get("cell_methods")):
            attrs["cell_methods"] = str(info["cell_methods"]).strip()
            
        # Modify units if needed (e.g., for 'count')
        if pd.notna(info.get("units_modifier")):
            attrs["units"] = str(info["units_modifier"]).strip()
            
        # Standard names often don't apply to 'count' or 'variance', remove it to stay strictly compliant
        if stat_key in ['count', 'var'] and 'standard_name' in attrs:
            del attrs['standard_name']
            
    return attrs

def get_fill_value(var) -> Optional[float]:
    """
    Purpose:
        Retrieves the `_FillValue` for an xarray or netCDF4 variable, falling back to
        `netCDF4.default_fillvals` for the variable's dtype if not explicitly set.

    Input Parameters:
        var (xr.DataArray or netCDF4.Variable): Target variable to inspect.

    Returns:
        float, int, or None: Explicit or NetCDF-default `_FillValue` for `var`.
    """
    if '_FillValue' in var.attrs:
        return var.attrs['_FillValue']  # For xarray
    dtype = var.dtype
    try:
        # Map dtype to NetCDF fill key (e.g. 'f4', 'i4')
        kind = np.dtype(dtype).kind
        itemsize = np.dtype(dtype).itemsize
        key = f"{kind}{itemsize}"
        return netCDF4.default_fillvals[key]
    except KeyError:
        raise ValueError(f"Unknown default _FillValue for dtype {dtype}")

def get_summary_metadata(product: str, metapath: str = None, verbose=False) -> dict:
    """
    Purpose:
        Builds the global summary metadata dictionary (title, summary, expanded GCMD
        keywords, and defaults) for a product short_name using the 'Summary',
        'LUT_Summary', and 'LUT_Keywords' sheets.

    Input Parameters:
        product (str): Product short_name (e.g., 'CHL', 'SST', 'PP').
        metapath (str or Path, optional): Path to the Excel metadata workbook. Default is None.
        verbose (bool, optional): If True, prints warnings for unrecognized keyword groups. Default is False.

    Returns:
        dict: Merged and validated summary metadata dictionary.

    Examples:
        # Build summary and keyword metadata for Primary Productivity
        summary_attrs = get_summary_metadata("PP")
    """
    product_key = product.strip().upper()
    
    # Load metadata from the metadata file
    summary_meta = get_metadata_table(metapath=metapath, sheet="Summary")
    lut_summary = metadata_dict_to_df(get_metadata_table(metapath=metapath, sheet="LUT_Summary"))
    lut_keywords = metadata_dict_to_df(get_metadata_table(metapath=metapath, sheet="LUT_Keywords"))


    # Find matching product in LUT_Summary
    summary_row = lut_summary[lut_summary["PRODUCT"].str.upper() == product_key]
    if summary_row.empty:
        raise ValueError(f"❌ Product '{product_key}' not found in LUT_Summary.")
    summary_info = summary_row.iloc[0].to_dict()
    # Normalize keys to uppercase for consistent access
    summary_info = {k.upper(): v for k, v in summary_info.items()}

    

    # Build product-derived metadata first
    product_metadata = {}
    for attr in summary_meta:
        if attr.lower() == "keywords":
            continue  # handled separately
        value = summary_info.get(attr.upper())
        if value not in [None, "", False]:
            product_metadata[attr] = value

    # Expand keywords if needed
    if "keywords" in summary_meta:
        keyword_names = [kw.strip() for kw in summary_info.get("KEYWORDS", "").split(",") if kw.strip()]
        expanded_keywords = []
        for name in keyword_names:
            match = lut_keywords[lut_keywords["NAME"].str.upper() == name.upper()]
            if not match.empty:
                expanded_keywords.extend(match.iloc[0]["KEYWORDS"].split(","))
            elif verbose:
                print(f"⚠ Keyword group '{name}' not found in LUT_Keywords.")
        if expanded_keywords:
            product_metadata["keywords"] = ", ".join(sorted(set(expanded_keywords)))

    # Get required attribute defaults
    required_defaults = {
        attr: meta.get("default")
        for attr, meta in summary_meta.items()
        if meta.get("required") is True and meta.get("default") not in [None, "", False]
    }

    # Inject product-specific overrides
    product_overrides = {
        attr: meta.get("products", {}).get(product_key)
        for attr, meta in summary_meta.items()
        if "products" in meta and product_key in meta["products"]
    }

    # Final merged metadata
    metadata = {**product_metadata, **product_overrides, **required_defaults}   

    # Validate required attributes
    missing = [
        attr for attr, meta in summary_meta.items()
        if meta.get("required") is True and not metadata.get(attr)
    ]
    if missing:
        details = {attr: metadata.get(attr) for attr in missing}
        raise ValueError(f"❌ Missing required metadata for product '{product_key}': {details}")
    return metadata

