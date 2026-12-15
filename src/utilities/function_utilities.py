import os
import ast
import re
import importlib.util
import importlib.metadata
import json
import sys
from pathlib import Path

"""
Purpose:
    FUNCTION_UTILITIES is a collection of introspection and search utilities for
    discovering installed custom Python packages, indexing their functions via AST,
    and searching function names or source code across packages.

Main Functions:
    - get_installed_packages: Returns a sorted dictionary of installed packages and their installation source.
    - get_pyfile_functions: Indexes top-level Python functions across specified or custom installed packages.
    - find_function: Searches function names across packages using wildcard matching.
    - find_text: Searches source lines inside functions across packages using wildcard matching.

Helper Functions:
    - wildcard_to_regex: Converts a wildcard search pattern (using '*') into a compiled regex.
    - get_package_path: Dynamically locates the physical directory of an installed Python package.

Copyright:
    Copyright (C) 2026, Department of Commerce, National Oceanic and Atmospheric Administration, National Marine Fisheries Service,
    Northeast Fisheries Science Center, Narragansett Laboratory.
    This software may be used, copied, or redistributed as long as it is not sold and this copyright notice is reproduced on each copy made.
    This routine is provided AS IS without any express or implied warranties whatsoever.

Author:
    This program was written on September 18, 2025 by Kimberly J. W. Hyde, Northeast Fisheries Science Center | NOAA Fisheries | U.S. Department of Commerce, 28 Tarzwell Dr, Narragansett, RI 02882

Modification History:
    Sep 18, 2025 - KJWH: Moved get_pyfile_functions from file_utilities to function_utilities.
                         Created new find_text to search functions for a text string.
    Nov 13, 2026 - KJWH: Updated functions to work with the new utilities and satdata_processing packages instead of specified directories.
                         Added get_package_path to find the physical directory of an installed Python package.
                         Added get_installed_packages to find all installed packages.
                         Now using get_installed_packages to find the local editable packages instead of hardcoding the package names in get_pyfile_functions, find_function, and find_text.
    Dec 14, 2026 - KJWH: Standardized module header (Copyright, Modification History), added missing wildcard_to_regex() docstring,
                         standardized all function docstrings (Purpose, Input Parameters, Returns, Examples),
                         and added section banners to match NOAA/NEFSC documentation style.
"""


# --- REGEX & PACKAGE DISCOVERY HELPERS ---

def wildcard_to_regex(pattern, case_insensitive=True):
    """
    Purpose:
        Converts a wildcard text pattern (supporting '*' wildcards) into a compiled
        regular expression object.

    Input Parameters:
        pattern (str): Search string optionally containing '*' wildcards.
        case_insensitive (bool, optional): If True, compiles with `re.IGNORECASE`. Default is True.

    Returns:
        re.Pattern: Compiled regular expression pattern.
    """
    escaped = re.escape(pattern).replace(r'\*', '.*')
    flags = re.IGNORECASE if case_insensitive else 0
    return re.compile(escaped, flags=flags)


def get_package_path(package_name: str) -> Path:
    """
    Purpose:
        Dynamically locates the physical root directory of an installed Python package
        in the active environment.

    Input Parameters:
        package_name (str): Importable name of the installed Python package (e.g., 'utilities').

    Returns:
        Path: Path object pointing to the package's primary source directory.
    """
    spec = importlib.util.find_spec(package_name)
    if spec is None or spec.submodule_search_locations is None:
        raise ImportError(f"Cannot find installed package: {package_name}. Is it installed in this environment?")
    return Path(spec.submodule_search_locations[0])


def get_installed_packages(search_string=None, custom_only=False):
    """
    Purpose:
        Inspects distributions in the active Python environment and classifies each
        package's installation source ('Standard', 'GitHub', or 'Local Editable').

    Input Parameters:
        search_string (str, optional): Optional wildcard filter matched against package names. Default is None.
        custom_only (bool, optional): If True, returns only 'GitHub' and 'Local Editable' packages. Default is False.

    Returns:
        dict: Alphabetically sorted dictionary mapping package names (str) to their
            installation source label (str).

    Examples:
        # List all local editable and GitHub-installed packages
        get_installed_packages(custom_only=True)
    """
    packages = {}

    # Get the absolute root path of the active Python/Conda environment
    env_prefix = Path(sys.prefix).resolve()

    for dist in importlib.metadata.distributions():
        if "Name" not in dist.metadata:
            continue

        name = dist.metadata["Name"]
        install_source = "Standard"

        # 1. Primary Check: inspect pip's direct_url.json metadata
        direct_url_content = dist.read_text("direct_url.json")
        if direct_url_content:
            try:
                url_data = json.loads(direct_url_content)
                if "vcs_info" in url_data and url_data["vcs_info"].get("vcs") == "git":
                    install_source = "GitHub"
                elif "dir_info" in url_data and url_data["dir_info"].get("editable") is True:
                    install_source = "Local Editable"
            except json.JSONDecodeError:
                pass

        # 2. Fallback Check: detect packages living outside the active Conda/Python prefix
        if install_source == "Standard":
            try:
                pkg_path = Path(dist.locate_file("")).resolve()
                if not str(pkg_path).startswith(str(env_prefix)):
                    install_source = "Local Editable"
            except Exception:
                pass

        if custom_only and install_source == "Standard":
            continue

        packages[name] = install_source

    # 3. Apply optional wildcard filter
    if search_string:
        regex = wildcard_to_regex(search_string, case_insensitive=True)
        packages = {k: v for k, v in packages.items() if regex.search(k)}

    return dict(sorted(packages.items()))


# --- AST FUNCTION INDEXING & CODE SEARCH ---

def get_pyfile_functions(package_names=None, search_string=None):
    """
    Purpose:
        Recursively scans Python source files in the specified (or all custom installed)
        packages and extracts top-level function definitions using Python's `ast` module.

    Input Parameters:
        package_names (str, list of str, or None, optional): Package name(s) to scan.
            Defaults to all custom installed packages if None. Default is None.
        search_string (str, optional): Optional substring filter matched against `.py` filenames.
            Default is None.

    Returns:
        dict: Dictionary keyed by `Path` mapping each `.py` file to a dict with keys
            'package', 'module_name', and 'functions' (list of function names).

    Examples:
        # Index all functions in the utilities package
        func_map = get_pyfile_functions(package_names="utilities")
    """
    function_map = {}

    # 1. Normalize target package list
    if package_names is None:
        package_names = list(get_installed_packages(custom_only=True).keys())
    elif isinstance(package_names, str):
        package_names = [package_names]

    # 2. Walk each package directory and parse top-level functions via AST
    for pkg in package_names:
        try:
            directory = get_package_path(pkg)
            print(f"Searching package: {pkg} at {directory}")
        except ImportError as e:
            print(f"Skipping {pkg}: {e}")
            continue

        for file_path in directory.rglob("*.py"):
            filename = file_path.name

            if filename == "__init__.py":
                continue
            if search_string and search_string not in filename:
                continue

            with open(file_path, "r", encoding="utf-8") as file:
                try:
                    source = file.read()
                    node = ast.parse(source, filename=filename)

                    functions = [
                        n.name for n in node.body
                        if isinstance(n, ast.FunctionDef)
                    ]

                    if functions:
                        module_name = file_path.relative_to(directory).with_suffix("").as_posix()
                        function_map[file_path] = {
                            "package": pkg,
                            "module_name": module_name,
                            "functions": functions
                        }
                except SyntaxError:
                    continue

    return function_map


def find_function(search_string, package_names=None):
    """
    Purpose:
        Searches top-level function names across specified or custom installed packages
        using case-insensitive wildcard matching.

    Input Parameters:
        search_string (str): Function name or wildcard pattern to search for (e.g., '*climatology*').
        package_names (str, list of str, or None, optional): Package name(s) to search.
            Defaults to all custom installed packages if None. Default is None.

    Returns:
        list of dict: List of match dictionaries with keys 'package', 'module', and 'function'.

    Examples:
        # Find all functions containing 'climatology' across custom packages
        matches = find_function("*climatology*")
    """
    function_map = get_pyfile_functions(package_names=package_names)
    regex = wildcard_to_regex(search_string, case_insensitive=True)

    results = []
    for file_path, data in function_map.items():
        pkg = data["package"]
        module_name = data["module_name"]

        for func_name in data["functions"]:
            if regex.search(func_name):
                results.append({
                    "package": pkg,
                    "module": module_name,
                    "function": func_name
                })

    return results


def find_text(search_string, package_names=None):
    """
    Purpose:
        Searches source lines inside top-level functions across specified or custom
        installed packages using case-insensitive wildcard matching.

    Input Parameters:
        search_string (str): Text or wildcard pattern to search for within function bodies.
        package_names (str, list of str, or None, optional): Package name(s) to search.
            Defaults to all custom installed packages if None. Default is None.

    Returns:
        list of dict: List of match dictionaries with keys 'package', 'module', 'function',
            'line_number', and 'line' (or 'error' if a file could not be parsed).

    Examples:
        # Find all references to 'PPD' inside custom package functions
        hits = find_text("PPD")
    """
    # 1. Index candidate functions and compile wildcard pattern
    function_map = get_pyfile_functions(package_names=package_names)
    regex = wildcard_to_regex(search_string, case_insensitive=True)
    print(f"Regex for string '{search_string}' is: {regex.pattern}")

    # 2. Scan each function's line range for matches
    results = []
    for file_path, data in function_map.items():
        pkg = data["package"]
        module_name = data["module_name"]
        functions = data["functions"]

        try:
            with open(file_path, "r", encoding="utf-8") as f:
                source = f.read()
                tree = ast.parse(source, filename=str(file_path))

                for node in ast.walk(tree):
                    if isinstance(node, ast.FunctionDef) and node.name in functions:
                        start_line = node.lineno
                        end_line = getattr(node, 'end_lineno', None)

                        if end_line is None:
                            end_line = max(
                                [n.lineno for n in ast.walk(node) if hasattr(n, 'lineno')],
                                default=start_line
                            )

                        func_lines = source.splitlines()[start_line - 1:end_line]

                        for i, line in enumerate(func_lines, start=start_line):
                            if regex.search(line.strip()):
                                results.append({
                                    "package": pkg,
                                    "module": module_name,
                                    "function": node.name,
                                    "line_number": i,
                                    "line": line.strip()
                                })

        except Exception as e:
            results.append({
                "package": pkg,
                "module": module_name,
                "error": str(e)
            })

    return results
