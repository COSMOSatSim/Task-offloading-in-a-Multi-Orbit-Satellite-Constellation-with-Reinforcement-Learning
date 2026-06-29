#!/usr/bin/env python3
"""
Script to compare CSV output files from two simulation runs.
This helps verify that refactoring didn't change the simulation results.

Usage:
    python compare_runs.py run1_dir run2_dir [--tolerance TOL]

Where:
    run1_dir: Path to the first run's result directory
    run2_dir: Path to the second run's result directory
    --tolerance: Allowed numeric difference for floating point comparison (default: 1e-6)

Example:
    python compare_runs.py
        "result/OrbitAware_sim_SystemAP5/deadline_10/Energy_budget_100000/.../seed_9973/r_algo_GREEDY/old"
        "result/OrbitAware_sim_SystemAP5/deadline_10/Energy_budget_100000/.../seed_9973/r_algo_GREEDY/new"
"""

import argparse
import csv
import sys
from pathlib import Path


def find_csv_files(directory: str) -> list[Path]:
    """Find all CSV files in a directory."""
    path = Path(directory)
    if not path.exists():
        raise FileNotFoundError(f"Directory not found: {directory}")

    csv_files = list(path.glob("*.csv"))
    if not csv_files:
        print(f"Warning: No CSV files found in {directory}")
    return csv_files


def categorize_file(csv_file: Path) -> str:
    """Categorize CSV file based on its name pattern."""
    filename = csv_file.name.lower()

    if "summary" in filename:
        return "summary"
    if "energy_stats" in filename:
        return "energy_stats"
    if "results_exponential" in filename:
        return "results"
    if "at_" in filename and "cpu_" in filename and "summary" not in filename:
        return "task_info"
    return "unknown"


def find_corresponding_files(
    run1_files: list[Path], run2_files: list[Path]
) -> dict[str, tuple[Path, Path]]:
    """Match files from two runs based on their category."""
    # Group files by category
    run1_by_category = {}
    run2_by_category = {}

    for f in run1_files:
        cat = categorize_file(f)
        if cat not in run1_by_category:
            run1_by_category[cat] = []
        run1_by_category[cat].append(f)

    for f in run2_files:
        cat = categorize_file(f)
        if cat not in run2_by_category:
            run2_by_category[cat] = []
        run2_by_category[cat].append(f)

    # Match files
    matched = {}

    for category, file_list in run1_by_category.items():
        if category in run2_by_category:
            files1 = sorted(file_list)
            files2 = sorted(run2_by_category[category])

            # Simple one-to-one matching (assuming same number of files per category)
            for i, (f1, f2) in enumerate(zip(files1, files2)):
                key = f"{category}_{i}" if len(files1) > 1 else category
                matched[key] = (f1, f2)

    return matched


def read_csv_as_dicts(filepath: Path) -> list[dict]:
    """Read CSV file and return list of dictionaries."""
    with open(filepath, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        return list(reader)


def compare_rows(row1: dict, row2: dict, tolerance: float) -> tuple[bool, list[str]]:
    """Compare two CSV rows."""
    differences = []

    # Get all keys from both rows
    all_keys = set(row1.keys()) | set(row2.keys())

    for key in sorted(all_keys):
        val1 = row1.get(key, "MISSING")
        val2 = row2.get(key, "MISSING")

        if val1 == val2:
            continue

        # Try to compare as numbers
        try:
            num1 = float(val1) if val1 != "MISSING" else None
            num2 = float(val2) if val2 != "MISSING" else None

            if num1 is not None and num2 is not None:
                diff = abs(num1 - num2)
                if diff <= tolerance:
                    continue
                differences.append(f"  {key}: {val1} vs {val2} (diff: {diff:.2e})")
                continue
        except ValueError, TypeError:
            pass

        # String comparison
        differences.append(f"  {key}: '{val1}' vs '{val2}'")

    return len(differences) == 0, differences


def compare_csv_files(
    file1: Path, file2: Path, tolerance: float = 1e-6
) -> tuple[bool, list[str]]:
    """Compare two CSV files."""
    differences = []

    try:
        rows1 = read_csv_as_dicts(file1)
        rows2 = read_csv_as_dicts(file2)
    except Exception as e:
        return False, [f"Error reading files: {e}"]

    # Check row count
    if len(rows1) != len(rows2):
        differences.append(f"Row count mismatch: {len(rows1)} vs {len(rows2)}")
        return False, differences

    # Compare each row
    row_differences = []
    for i, (r1, r2) in enumerate(zip(rows1, rows2)):
        is_same, row_diffs = compare_rows(r1, r2, tolerance)
        if not is_same:
            row_differences.extend(row_diffs)

    if row_differences:
        differences.append(f"Differences in {file1.name}:")
        differences.extend(row_differences)

    return len(differences) == 0, differences


def main():  # noqa: PLR0915
    parser = argparse.ArgumentParser(
        description="Compare CSV output files from two simulation runs."
    )
    parser.add_argument(
        "run1",
        nargs="?",
        help="Path to original run's directory",
        default="result/ORIGINAL/deadline_10/Energy_budget_100000/IMG_RES_bg_0.4_bcpui_0.35_bcpudi_0.25_am_0.3ah_0.5_avh_0.2_gh_0.7_gvh_0.3/Routing_bidirectional_True/seed_9973/r_algo_GREEDY/",
    )
    parser.add_argument(
        "run2",
        nargs="?",
        help="Path to second run's directory",
        default="result/OrbitAware_sim_SystemAP5/deadline_10/Energy_budget_100000/IMG_RES_bg_0.4_bcpui_0.35_bcpudi_0.25_am_0.3ah_0.5_avh_0.2_gh_0.7_gvh_0.3/Routing_bidirectional_True/seed_9973/r_algo_GREEDY/",
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=1e-6,
        help="Allowed numeric difference for floating point comparison",
    )
    parser.add_argument(
        "--verbose", action="store_true", help="Show detailed comparison information"
    )

    args = parser.parse_args()

    print("Comparing runs:")
    print(f"  Run 1: {args.run1}")
    print(f"  Run 2: {args.run2}")
    print(f"  Numeric tolerance: {args.tolerance:.2e}")
    print()

    # Find CSV files in both directories
    try:
        run1_files = find_csv_files(args.run1)
        run2_files = find_csv_files(args.run2)
    except FileNotFoundError as e:
        print(f"Error: {e}")
        sys.exit(1)

    print(f"Found {len(run1_files)} CSV files in run 1")
    print(f"Found {len(run2_files)} CSV files in run 2")
    print()

    if not run1_files and not run2_files:
        print("No CSV files to compare!")
        return

    # Match files by category
    matched_files = find_corresponding_files(run1_files, run2_files)

    if not matched_files:
        print("No matching files found between runs!")
        print("\nRun 1 files:")
        for f in run1_files:
            print(f"  {f.name} (category: {categorize_file(f)})")
        print("\nRun 2 files:")
        for f in run2_files:
            print(f"  {f.name} (category: {categorize_file(f)})")
        return

    print(f"Matched {len(matched_files)} file pairs for comparison:\n")

    # Compare each matched pair
    all_same = True
    total_comparisons = 0
    different_comparisons = 0

    for category, (file1, file2) in matched_files.items():
        total_comparisons += 1
        print(f"Comparing {category}:")
        print(f"  File 1: {file1.name}")
        print(f"  File 2: {file2.name}")

        is_same, diffs = compare_csv_files(file1, file2, args.tolerance)

        if is_same:
            print("  ✓ Files are identical (within tolerance)")
        else:
            all_same = False
            different_comparisons += 1
            print("  ✗ Files differ:")
            for diff in diffs:
                print(f"    {diff}")
        print()

    # Summary
    print("=" * 60)
    print("SUMMARY:")
    print(f"Total file pairs compared: {total_comparisons}")
    print(f"Different pairs: {different_comparisons}")

    if all_same:
        print(
            "✓ All files are identical (within tolerance) - Refactor appears successful!"
        )
        sys.exit(0)
    else:
        print("✗ Some files differ - Check the differences above")
        sys.exit(1)


if __name__ == "__main__":
    main()
