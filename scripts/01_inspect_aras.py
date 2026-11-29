#!/usr/bin/env python3
"""ARAS dataset inventory and schema inspection.

This script is intentionally read-only with respect to the dataset. It scans
extracted ARAS HouseA/HouseB folders, validates the documented 22-column
whitespace-separated daily files, and writes reports to a separate output
folder.

Expected layout:
    datasets/ARAS/
        HouseA/DAY_1.txt ... DAY_30.txt
        HouseB/DAY_1.txt ... DAY_30.txt

Expected row schema (to be checked, not silently assumed):
    columns 1-20: binary sensor readings
    column 21:    resident 1 activity code
    column 22:    resident 2 activity code

Uses only Python's standard library; no pip installation is required.
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

EXPECTED_COLUMNS = 22
EXPECTED_SENSOR_COLUMNS = 20
EXPECTED_ROWS_PER_DAY = 86_400
EXPECTED_DAYS_PER_HOUSE = 30
EXPECTED_ACTIVITY_CODES = set(range(1, 28))
DAY_FILE_RE = re.compile(r"^DAY_(\d+)\.txt$", re.IGNORECASE)


def house_name_for(path: Path, root: Path) -> str:
    """Return HouseA/HouseB when present in the path; otherwise UNASSIGNED."""
    try:
        parts = path.relative_to(root).parts
    except ValueError:
        parts = path.parts
    for part in parts:
        folded = part.casefold()
        if folded == "housea":
            return "HouseA"
        if folded == "houseb":
            return "HouseB"
    return "UNASSIGNED"


def json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, set):
        return sorted(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def inspect_file(path: Path, root: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Inspect one daily file in a streaming manner, without loading it all.

    Returns:
      - file-level summary
      - per-file detail used to update house-level aggregates
    """
    house = house_name_for(path, root)
    match = DAY_FILE_RE.match(path.name)
    day_number = int(match.group(1)) if match else None

    row_count = 0
    valid_rows = 0
    blank_lines = 0
    wrong_width_rows = 0
    non_integer_rows = 0
    width_histogram: Counter[str] = Counter()
    malformed_examples: list[dict[str, Any]] = []

    col_min: list[int | None] = [None] * EXPECTED_COLUMNS
    col_max: list[int | None] = [None] * EXPECTED_COLUMNS
    col_values: list[set[int]] = [set() for _ in range(EXPECTED_COLUMNS)]
    sensor_non_binary_counts = [0] * EXPECTED_SENSOR_COLUMNS
    activity_counts = {"Resident1": Counter(), "Resident2": Counter()}
    activity_out_of_range = {"Resident1": Counter(), "Resident2": Counter()}

    with path.open("r", encoding="utf-8-sig", errors="replace") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                blank_lines += 1
                continue

            row_count += 1
            tokens = line.split()
            width_histogram[str(len(tokens))] += 1

            if len(tokens) != EXPECTED_COLUMNS:
                wrong_width_rows += 1
                if len(malformed_examples) < 8:
                    malformed_examples.append({
                        "line": line_number,
                        "problem": "wrong_column_count",
                        "observed_columns": len(tokens),
                        "sample": line[:180],
                    })
                continue

            try:
                values = [int(token) for token in tokens]
            except ValueError:
                non_integer_rows += 1
                if len(malformed_examples) < 8:
                    malformed_examples.append({
                        "line": line_number,
                        "problem": "non_integer_value",
                        "observed_columns": len(tokens),
                        "sample": line[:180],
                    })
                continue

            valid_rows += 1
            for index, value in enumerate(values):
                if col_min[index] is None or value < col_min[index]:
                    col_min[index] = value
                if col_max[index] is None or value > col_max[index]:
                    col_max[index] = value
                # The ARAS columns are expected to have small categorical domains.
                # Keep the distinct values so unusual codes can be detected.
                if len(col_values[index]) < 10_000:
                    col_values[index].add(value)

            for index in range(EXPECTED_SENSOR_COLUMNS):
                if values[index] not in (0, 1):
                    sensor_non_binary_counts[index] += 1

            for resident, activity_col in (("Resident1", 20), ("Resident2", 21)):
                code = values[activity_col]
                activity_counts[resident][code] += 1
                if code not in EXPECTED_ACTIVITY_CODES:
                    activity_out_of_range[resident][code] += 1

    summary = {
        "relative_path": str(path.relative_to(root)),
        "house": house,
        "day_number": day_number,
        "is_recognized_day_file": day_number is not None,
        "nonblank_rows": row_count,
        "valid_22_integer_column_rows": valid_rows,
        "blank_lines": blank_lines,
        "wrong_column_count_rows": wrong_width_rows,
        "non_integer_rows": non_integer_rows,
        "row_width_histogram": dict(width_histogram),
        "expected_rows_per_day": EXPECTED_ROWS_PER_DAY,
        "row_count_matches_expected_day": row_count == EXPECTED_ROWS_PER_DAY,
        "malformed_examples": malformed_examples,
    }

    detail = {
        "house": house,
        "row_count": row_count,
        "valid_rows": valid_rows,
        "wrong_width_rows": wrong_width_rows,
        "non_integer_rows": non_integer_rows,
        "blank_lines": blank_lines,
        "column_min": col_min,
        "column_max": col_max,
        "column_values": col_values,
        "sensor_non_binary_counts": sensor_non_binary_counts,
        "activity_counts": activity_counts,
        "activity_out_of_range": activity_out_of_range,
    }
    return summary, detail


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Inventory and validate an extracted ARAS HouseA/HouseB dataset."
    )
    parser.add_argument(
        "--data-root", required=True,
        help="Folder containing HouseA and HouseB (or a parent folder containing them)."
    )
    parser.add_argument(
        "--output-dir", default="results/01_aras_inspection",
        help="Output folder for CSV and JSON reports (default: results/01_aras_inspection)."
    )
    args = parser.parse_args()

    root = Path(args.data_root).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()

    if not root.exists() or not root.is_dir():
        print(f"ERROR: data root does not exist or is not a folder: {root}", file=sys.stderr)
        return 2

    all_txt_files = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.casefold() == ".txt")
    day_files = [p for p in all_txt_files if DAY_FILE_RE.match(p.name)]

    if not day_files:
        print("ERROR: No DAY_1.txt / DAY_2.txt style files were found.", file=sys.stderr)
        print(f"Scanned folder: {root}", file=sys.stderr)
        print(f"Number of .txt files found: {len(all_txt_files)}", file=sys.stderr)
        if all_txt_files:
            print("Examples of .txt files found:", file=sys.stderr)
            for p in all_txt_files[:10]:
                print(f"  - {p.relative_to(root)}", file=sys.stderr)
        print("Extract the ARAS archive first and check that the HouseA/HouseB folders contain DAY_N.txt files.", file=sys.stderr)
        return 3

    file_summaries: list[dict[str, Any]] = []
    house_aggregates: dict[str, dict[str, Any]] = {}

    for house in ("HouseA", "HouseB", "UNASSIGNED"):
        house_aggregates[house] = {
            "files": 0,
            "rows": 0,
            "valid_rows": 0,
            "wrong_width_rows": 0,
            "non_integer_rows": 0,
            "blank_lines": 0,
            "column_min": [None] * EXPECTED_COLUMNS,
            "column_max": [None] * EXPECTED_COLUMNS,
            "column_values": [set() for _ in range(EXPECTED_COLUMNS)],
            "sensor_non_binary_counts": [0] * EXPECTED_SENSOR_COLUMNS,
            "activity_counts": {"Resident1": Counter(), "Resident2": Counter()},
            "activity_out_of_range": {"Resident1": Counter(), "Resident2": Counter()},
            "day_numbers": [],
            "files_with_wrong_day_length": [],
            "files_with_invalid_rows": [],
        }

    for index, file_path in enumerate(day_files, start=1):
        print(f"[{index}/{len(day_files)}] Inspecting {file_path.relative_to(root)}")
        file_summary, detail = inspect_file(file_path, root)
        file_summaries.append(file_summary)

        agg = house_aggregates[detail["house"]]
        agg["files"] += 1
        for key in ("row_count", "valid_rows", "wrong_width_rows", "non_integer_rows", "blank_lines"):
            target_key = {
                "row_count": "rows",
                "valid_rows": "valid_rows",
                "wrong_width_rows": "wrong_width_rows",
                "non_integer_rows": "non_integer_rows",
                "blank_lines": "blank_lines",
            }[key]
            agg[target_key] += detail[key]

        if file_summary["day_number"] is not None:
            agg["day_numbers"].append(file_summary["day_number"])
        if not file_summary["row_count_matches_expected_day"]:
            agg["files_with_wrong_day_length"].append(file_summary["relative_path"])
        if detail["wrong_width_rows"] or detail["non_integer_rows"]:
            agg["files_with_invalid_rows"].append(file_summary["relative_path"])

        for col in range(EXPECTED_COLUMNS):
            value_min = detail["column_min"][col]
            value_max = detail["column_max"][col]
            if value_min is not None and (agg["column_min"][col] is None or value_min < agg["column_min"][col]):
                agg["column_min"][col] = value_min
            if value_max is not None and (agg["column_max"][col] is None or value_max > agg["column_max"][col]):
                agg["column_max"][col] = value_max
            agg["column_values"][col].update(detail["column_values"][col])

        for col, count in enumerate(detail["sensor_non_binary_counts"]):
            agg["sensor_non_binary_counts"][col] += count
        for resident in ("Resident1", "Resident2"):
            agg["activity_counts"][resident].update(detail["activity_counts"][resident])
            agg["activity_out_of_range"][resident].update(detail["activity_out_of_range"][resident])

    # File inventory report.
    inventory_rows = []
    for item in file_summaries:
        row = dict(item)
        row["row_width_histogram"] = json.dumps(item["row_width_histogram"], sort_keys=True)
        row["malformed_examples"] = json.dumps(item["malformed_examples"], ensure_ascii=False)
        inventory_rows.append(row)
    write_csv(
        output_dir / "aras_file_inventory.csv",
        ["relative_path", "house", "day_number", "is_recognized_day_file", "nonblank_rows",
         "valid_22_integer_column_rows", "blank_lines", "wrong_column_count_rows", "non_integer_rows",
         "row_width_histogram", "expected_rows_per_day", "row_count_matches_expected_day", "malformed_examples"],
        inventory_rows,
    )

    # Per-column report.
    column_rows: list[dict[str, Any]] = []
    for house, agg in house_aggregates.items():
        if agg["files"] == 0:
            continue
        for col in range(EXPECTED_COLUMNS):
            if col < EXPECTED_SENSOR_COLUMNS:
                name = f"Sensor_{col + 1}"
                role = "sensor"
                unexpected_count = agg["sensor_non_binary_counts"][col]
                expected_domain = "0 or 1"
            else:
                name = f"Resident{col - 19}_Activity"
                role = "resident_activity_label"
                resident = "Resident1" if col == 20 else "Resident2"
                unexpected_count = sum(agg["activity_out_of_range"][resident].values())
                expected_domain = "1..27 (verify against supplied label documentation)"
            column_rows.append({
                "house": house,
                "column_index_1_based": col + 1,
                "column_name_provisional": name,
                "role_provisional": role,
                "minimum": agg["column_min"][col],
                "maximum": agg["column_max"][col],
                "distinct_value_count": len(agg["column_values"][col]),
                "distinct_values": json.dumps(sorted(agg["column_values"][col])),
                "expected_domain_for_initial_check": expected_domain,
                "values_outside_expected_domain_count": unexpected_count,
            })
    write_csv(
        output_dir / "aras_column_statistics.csv",
        ["house", "column_index_1_based", "column_name_provisional", "role_provisional", "minimum",
         "maximum", "distinct_value_count", "distinct_values", "expected_domain_for_initial_check",
         "values_outside_expected_domain_count"],
        column_rows,
    )

    # Resident activity-label frequencies.
    activity_rows: list[dict[str, Any]] = []
    for house, agg in house_aggregates.items():
        if agg["files"] == 0:
            continue
        for resident in ("Resident1", "Resident2"):
            total = sum(agg["activity_counts"][resident].values())
            for code, count in sorted(agg["activity_counts"][resident].items()):
                activity_rows.append({
                    "house": house,
                    "resident": resident,
                    "activity_code": code,
                    "seconds": count,
                    "share_of_valid_rows": (count / total) if total else 0.0,
                    "outside_expected_1_to_27": code not in EXPECTED_ACTIVITY_CODES,
                })
    write_csv(
        output_dir / "aras_activity_code_frequencies.csv",
        ["house", "resident", "activity_code", "seconds", "share_of_valid_rows", "outside_expected_1_to_27"],
        activity_rows,
    )

    # Human-readable summary with validation warnings.
    summary: dict[str, Any] = {
        "report_type": "ARAS initial file inventory and schema inspection",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "data_root": str(root),
        "output_dir": str(output_dir),
        "expected_schema_under_test": {
            "columns": EXPECTED_COLUMNS,
            "sensor_columns": EXPECTED_SENSOR_COLUMNS,
            "resident_activity_columns": 2,
            "expected_rows_per_day": EXPECTED_ROWS_PER_DAY,
            "expected_days_per_house": EXPECTED_DAYS_PER_HOUSE,
            "expected_activity_code_range_for_initial_check": [1, 27],
            "note": "These are validation expectations based on the documented ARAS layout; inspect reports before accepting them as true for every file/version.",
        },
        "all_txt_files_found": len(all_txt_files),
        "recognized_day_files_found": len(day_files),
        "houses": {},
        "overall_warnings": [],
        "reports_written": [
            "aras_file_inventory.csv",
            "aras_column_statistics.csv",
            "aras_activity_code_frequencies.csv",
            "aras_inspection_summary.json",
        ],
    }

    for house in ("HouseA", "HouseB", "UNASSIGNED"):
        agg = house_aggregates[house]
        if agg["files"] == 0:
            continue
        expected_days_ok = agg["files"] == EXPECTED_DAYS_PER_HOUSE if house != "UNASSIGNED" else None
        unique_days = sorted(set(agg["day_numbers"]))
        duplicate_days = sorted(day for day, count in Counter(agg["day_numbers"]).items() if count > 1)
        missing_days = sorted(set(range(1, EXPECTED_DAYS_PER_HOUSE + 1)) - set(agg["day_numbers"])) if house != "UNASSIGNED" else []
        sensor_issues = {
            f"Sensor_{i + 1}": count
            for i, count in enumerate(agg["sensor_non_binary_counts"]) if count > 0
        }
        house_warnings = []
        if house != "UNASSIGNED" and not expected_days_ok:
            house_warnings.append(f"Expected {EXPECTED_DAYS_PER_HOUSE} day files; found {agg['files']}.")
        if missing_days:
            house_warnings.append(f"Missing day numbers: {missing_days}")
        if duplicate_days:
            house_warnings.append(f"Duplicate day numbers: {duplicate_days}")
        if agg["files_with_wrong_day_length"]:
            house_warnings.append(f"{len(agg['files_with_wrong_day_length'])} file(s) do not contain exactly {EXPECTED_ROWS_PER_DAY:,} nonblank rows.")
        if agg["wrong_width_rows"] or agg["non_integer_rows"]:
            house_warnings.append("One or more rows do not match the expected 22-integer schema.")
        if sensor_issues:
            house_warnings.append("Non-binary values found in sensor columns.")
        for resident in ("Resident1", "Resident2"):
            unexpected = dict(agg["activity_out_of_range"][resident])
            if unexpected:
                house_warnings.append(f"{resident} has activity codes outside 1..27: {unexpected}")

        summary["houses"][house] = {
            "file_count": agg["files"],
            "total_nonblank_rows": agg["rows"],
            "valid_22_integer_column_rows": agg["valid_rows"],
            "wrong_column_count_rows": agg["wrong_width_rows"],
            "non_integer_rows": agg["non_integer_rows"],
            "blank_lines": agg["blank_lines"],
            "day_numbers_found": unique_days,
            "missing_day_numbers_1_to_30": missing_days,
            "duplicate_day_numbers": duplicate_days,
            "files_with_wrong_day_length": agg["files_with_wrong_day_length"],
            "files_with_invalid_rows": agg["files_with_invalid_rows"],
            "non_binary_sensor_value_counts": sensor_issues,
            "resident_activity_codes": {
                resident: dict(sorted(agg["activity_counts"][resident].items()))
                for resident in ("Resident1", "Resident2")
            },
            "resident_activity_codes_outside_1_to_27": {
                resident: dict(sorted(agg["activity_out_of_range"][resident].items()))
                for resident in ("Resident1", "Resident2")
            },
            "warnings": house_warnings,
        }

    if "HouseA" not in summary["houses"]:
        summary["overall_warnings"].append("HouseA folder/files were not identified from the folder path.")
    if "HouseB" not in summary["houses"]:
        summary["overall_warnings"].append("HouseB folder/files were not identified from the folder path.")
    if "UNASSIGNED" in summary["houses"]:
        summary["overall_warnings"].append("Some DAY files were not located under a HouseA or HouseB folder.")

    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "aras_inspection_summary.json"
    json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=json_default), encoding="utf-8")

    print("\nInspection completed.")
    print(f"Data root: {root}")
    print(f"Recognized daily files: {len(day_files)}")
    for house, info in summary["houses"].items():
        print(f"  {house}: {info['file_count']} file(s), {info['valid_22_integer_column_rows']:,} valid rows")
        for warning in info["warnings"]:
            print(f"    WARNING: {warning}")
    for warning in summary["overall_warnings"]:
        print(f"WARNING: {warning}")
    print(f"\nReports saved to: {output_dir}")
    print("  - aras_file_inventory.csv")
    print("  - aras_column_statistics.csv")
    print("  - aras_activity_code_frequencies.csv")
    print("  - aras_inspection_summary.json")
    print("\nNo source dataset files were modified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
