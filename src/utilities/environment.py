# src/utilities/environment.py
import socket
import sys
from pathlib import Path
from datetime import datetime
import os

"""
Purpose:
    ENVIRONMENT dynamically discovers and bootstraps local, network, and server
    directory paths (Resources, DATASETS, Projects, metadata, lookup tables,
    shapefiles, and satellite processing logs) for EDAB workflows.

Main Functions:
    - bootstrap_environment: Resolves and initializes all required environment paths relative to the active working directory or provided anchor path.

Helper Functions:
    - find_env_directory: Walks upwards and across sibling directories from an anchor path to locate a target directory.
    - derive_dataset_path: Derives a matching DATASETS directory path from a Resources path while preserving casing.
    - get_path: Returns the first existing Path from a dictionary of candidate directory paths.

Copyright:
    Copyright (C) 2026, Department of Commerce, National Oceanic and Atmospheric Administration, National Marine Fisheries Service,
    Northeast Fisheries Science Center, Narragansett Laboratory.
    This software may be used, copied, or redistributed as long as it is not sold and this copyright notice is reproduced on each copy made.
    This routine is provided AS IS without any express or implied warranties whatsoever.

Author:
    This program was written on December 14, 2026 by Kimberly J. W. Hyde, Northeast Fisheries Science Center | NOAA Fisheries | U.S. Department of Commerce, 28 Tarzwell Dr, Narragansett, RI 02882

Modification History:
    Dec 14, 2026 - KJWH: Standardized module header, added missing docstrings for get_path(), derive_dataset_path(),
                         and bootstrap_environment(), updated find_env_directory() docstring, and organized section
                         banners and numbered comments to match NOAA/NEFSC documentation style.
    Dec 16, 2026 - KJWH: Added GCP storage root fallback (/data/nefsc-storage/projects) for EDAB_Resources,
                         EDAB_Datasets, and EDAB_Indicators/khyde/Projects in bootstrap_environment().
"""


# --- PATH DISCOVERY HELPERS ---

def get_path(dirs):
    """
    Purpose:
        Iterates through a dictionary of labeled directory paths and returns the
        first path that exists on disk.

    Input Parameters:
        dirs (dict): Dictionary mapping labels (str) to candidate directory paths (str or Path).

    Returns:
        Path or None: `Path` object for the first existing directory, or None if none exist.
    """
    for label, path in dirs.items():
        if os.path.exists(path):
            return Path(path)
    return None


def derive_dataset_path(resources_path: Path) -> Path:
    """
    Purpose:
        Derives the sibling DATASETS directory path from a resolved Resources path
        by replacing the 'resources' path segment while preserving its original casing.

    Input Parameters:
        resources_path (Path): Resolved Path object pointing to the Resources directory.

    Returns:
        Path: Validated Path object pointing to the derived DATASETS directory.
    """
    parts = resources_path.parts
    new_parts = []

    for part in parts:
        if part.lower() == "resources":
            # Preserve original casing
            replacement = "DATASETS" if part.isupper() else "Datasets" if part[0].isupper() else "datasets"
            new_parts.append(replacement)
        else:
            new_parts.append(part)

    dataset_path = Path(*new_parts)
    if not dataset_path.exists():
        raise FileNotFoundError(f"[BOOTSTRAP] Derived DATASETS path does not exist: {dataset_path}")
    return dataset_path


def find_env_directory(anchor: Path, valid_names: list) -> Path:
    """
    Purpose:
        Searches upwards through parent directories and sideways across sibling
        directories starting from `anchor` to locate a directory matching any
        case-insensitive name in `valid_names`.

    Input Parameters:
        anchor (Path): Starting directory path for the upward/sibling search.
        valid_names (list of str): Candidate directory names to match (case-insensitive).

    Returns:
        Path or None: First matching directory `Path`, or None if no match is found.
    """
    targets = [name.lower() for name in valid_names]

    # Walk up the tree starting from the anchor
    for parent in [anchor] + list(anchor.parents):
        # 1. Is the current parent directory the target?
        if parent.name.lower() in targets:
            return parent

        # 2. Sibling search: Are any children of this parent the target?
        try:
            for child in parent.iterdir():
                if child.is_dir() and child.name.lower() in targets:
                    return child
        except PermissionError:
            # Safely ignore system directories we can't access during the search
            continue

    return None


# --- ENVIRONMENT BOOTSTRAP ---

def bootstrap_environment(start_path=None, verbose=False):
    """
    Purpose:
        Dynamically resolves and initializes all core EDAB environment directories
        (Resources, DATASETS, Projects, workflow_resources, metadata, lookuptables,
        shapefiles, and satellite processing logs) relative to `start_path` or the
        current working directory.

    Input Parameters:
        start_path (str or Path, optional): Anchor path from which to begin directory
            discovery. Defaults to `Path.cwd().resolve()` if None. Default is None.
        verbose (bool, optional): If True, prints the resolved hostname, directory paths,
            auto-creation warnings, and timestamp. Default is False.

    Returns:
        dict: Environment dictionary containing 'hostname', 'resources_path',
            'dataset_path', 'projects_path', 'workflow_resources', 'metadata_path',
            'lookuptable_path', 'shapefile_path', 'satlogs_path', and 'timestamp'.

    Examples:
        # Bootstrap the active environment and print resolved paths
        env = bootstrap_environment(verbose=True)
    """
    hostname = socket.gethostname()
    gcp_root = Path("/data/nefsc-storage/projects")

    # 1. Use the provided path, or default to where the pipeline/project script is being executed
    if start_path:
        anchor_path = Path(start_path).resolve()
    else:
        anchor_path = Path.cwd().resolve()

    # 2. Dynamically resolve RESOURCES root (with GCP fallback)
    resources_names = ["resources", "edab_resources"]
    resources_path = find_env_directory(anchor_path, resources_names)
    if not resources_path and gcp_root.exists():
        resources_path = find_env_directory(gcp_root, resources_names)
    if not resources_path:
        raise FileNotFoundError(f"[BOOTSTRAP] Resources directory not found relative to: {anchor_path}")

    # 3. Dynamically resolve DATASETS root (check anchor, then sibling of resolved Resources)
    dataset_names = ["datasets", "edab_dataset", "edab_datasets"]
    datasets_path = find_env_directory(anchor_path, dataset_names)
    if not datasets_path:
        datasets_path = find_env_directory(resources_path.parent, dataset_names)
    if not datasets_path:
        datasets_path = resources_path.parent / "DATASETS"
        datasets_path.mkdir(parents=True, exist_ok=True)
        if verbose:
            print(f"⚠️ DATASETS auto-created: {datasets_path}")

    # 4. Resolve PROJECTS root (check known GCP/server paths before dynamic search)
    known_projects = {
        "gcp": gcp_root / "EDAB_Indicators" / "khyde" / "Projects",
        "server": Path("/mnt/EDAB_Indicators/khyde/Projects"),
    }
    projects_path = get_path(known_projects)

    if not projects_path:
        candidate = find_env_directory(anchor_path, ["projects"])
        # Avoid mistaking the shared GCP storage root for the personal Projects directory
        if candidate and candidate.resolve() != gcp_root.resolve():
            projects_path = candidate

    if not projects_path:
        fallback_path = resources_path.parent / "PROJECTS"
        try:
            fallback_path.mkdir(parents=True, exist_ok=True)
            projects_path = fallback_path
            if verbose:
                print(f"⚠️ PROJECTS auto-created: {projects_path}")
        except PermissionError:
            projects_path = None
            if verbose:
                print("⚠️ PROJECTS path not found and cannot be created (Permission Denied). Proceeding without it.")

    # 5. Resolve operational subdirectories inside Resources
    operational_dirs = {
        "workflow_path": resources_path / "workflow_resources",
        "metadata_path": resources_path / "workflow_resources" / "metadata",
        "lookup_path": resources_path / "workflow_resources" / "lookuptables",
        "shapefile_path": resources_path / "workflow_resources" / "shapefiles",
        "satlog_path": resources_path / "logs" / "satprocessing"
    }

    for name, path in operational_dirs.items():
        if not path.exists():
            path.mkdir(parents=True, exist_ok=True)

    # 6. Print optional summary and return environment dictionary
    if verbose:
        print(f"[BOOTSTRAP] Hostname: {hostname}")
        print(f"[BOOTSTRAP] Resources path: {resources_path}")
        print(f"[BOOTSTRAP] Dataset path: {datasets_path}")
        print(f"[BOOTSTRAP] Projects path: {projects_path}")
        print(f"[BOOTSTRAP] Timestamp: {datetime.now().isoformat()}")

    return {
        "hostname": hostname,
        "resources_path": resources_path,
        "dataset_path": datasets_path,
        "projects_path": projects_path,
        "workflow_resources": operational_dirs["workflow_path"],
        "metadata_path": operational_dirs["metadata_path"],
        "lookuptable_path": operational_dirs["lookup_path"],
        "shapefile_path": operational_dirs["shapefile_path"],
        "satlogs_path": operational_dirs["satlog_path"],
        "timestamp": datetime.now()
    }
