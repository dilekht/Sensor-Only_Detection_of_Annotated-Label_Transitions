#!/usr/bin/env python3
"""Independent raw-observation verification for ARAS Experiment 15.

This verifier does NOT rerun model training or event matching. It reads:
  1) the original ARAS daily files for HouseA and HouseB, DAY_24..DAY_30;
  2) the Experiment 15 JSON report containing the 568 selected event pairs
     and their stored sensor-context feature summaries.

It independently reconstructs the 30s/60s pre/post sensor windows directly
from the 20 raw binary sensor columns, then compares every reconstructed
feature with the value stored for that event in the JSON report.

Expected data layout:
  DATA_ROOT/HouseA/DAY_24.txt ... DAY_30.txt
  DATA_ROOT/HouseB/DAY_24.txt ... DAY_30.txt
Each row must contain 22 integers: 20 binary sensor states, then 2 activity
annotation codes. The annotation codes are parsed for row-width/integer checks
but are not used to calculate sensor features.

Requires Python 3.11+ and NumPy.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path
from typing import Any
import numpy as np

ROWS_PER_DAY_DEFAULT = 86_400
SENSOR_COUNT = 20
EXPECTED_COLUMNS = 22
DAYS = range(24, 31)
COHORT_KEYS = (
    "near_other_transition_false_positive",
    "comparison_false_positive_near_neither_transition",
)
WINDOWS = (30, 60)
SCALAR_FIELDS = (
    "seconds",
    "total_sensor_flips",
    "turn_on_flips",
    "turn_off_flips",
    "channels_with_at_least_one_flip",
    "seconds_with_any_sensor_flip",
    "peak_simultaneous_channel_flips",
    "mean_active_sensors",
    "mean_active_sensor_fraction",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_row(line: str, path: Path, line_no: int) -> list[int] | None:
    line = line.strip()
    if not line:
        return None
    fields = re.split(r"[,;|\s]+", line)
    if len(fields) != EXPECTED_COLUMNS:
        raise ValueError(f"{path.name}:{line_no}: expected {EXPECTED_COLUMNS} columns; found {len(fields)}")
    try:
        values = [int(x) for x in fields]
    except ValueError as exc:
        raise ValueError(f"{path.name}:{line_no}: non-integer value") from exc
    if any(v not in (0, 1) for v in values[:SENSOR_COUNT]):
        raise ValueError(f"{path.name}:{line_no}: sensor values must be binary")
    return values


def find_day_file(data_root: Path, house: str, day: int) -> Path:
    folder = data_root / house
    wanted = f"DAY_{day}.txt".lower()
    if not folder.is_dir():
        raise FileNotFoundError(f"Missing directory: {folder}")
    for candidate in folder.iterdir():
        if candidate.is_file() and candidate.name.lower() == wanted:
            return candidate
    raise FileNotFoundError(f"Missing {house}/DAY_{day}.txt under {data_root}")


def load_house(data_root: Path, house: str, rows_per_day: int) -> tuple[np.ndarray, list[dict[str, Any]]]:
    blocks: list[np.ndarray] = []
    inventory: list[dict[str, Any]] = []
    for day in DAYS:
        path = find_day_file(data_root, house, day)
        block = np.empty((rows_per_day, SENSOR_COUNT), dtype=np.uint8)
        row_count = 0
        with path.open("r", encoding="utf-8-sig") as handle:
            for line_no, line in enumerate(handle, 1):
                values = parse_row(line, path, line_no)
                if values is None:
                    continue
                if row_count >= rows_per_day:
                    raise ValueError(f"{path.name}: more than {rows_per_day} non-empty rows")
                block[row_count] = values[:SENSOR_COUNT]
                row_count += 1
        if row_count != rows_per_day:
            raise ValueError(f"{path.name}: expected {rows_per_day} rows; found {row_count}")
        blocks.append(block)
        inventory.append({
            "house": house,
            "day": day,
            "file": path.name,
            "rows": row_count,
            "columns_per_row": EXPECTED_COLUMNS,
            "sensor_columns": SENSOR_COUNT,
            "sha256": sha256_file(path),
        })
    sensors = np.concatenate(blocks, axis=0)
    flips = np.zeros_like(sensors, dtype=np.uint8)
    flips[1:] = (sensors[1:] != sensors[:-1]).astype(np.uint8)
    return sensors, flips, inventory


def reconstruct_window(sensors: np.ndarray, flips: np.ndarray, center: int, window: int, phase: str) -> dict[str, Any]:
    if phase == "pre":
        start, end = center - window, center
    elif phase == "post":
        start, end = center, center + window
    else:
        raise ValueError(phase)
    if start < 0 or end > len(sensors) or end <= start:
        raise ValueError(f"Invalid {phase}_{window}s window at sensor index {center}")
    f = flips[start:end]
    s = sensors[start:end]
    per_sensor = f.sum(axis=0, dtype=np.int64)
    per_second = f.sum(axis=1, dtype=np.int64)
    active_count = s.sum(axis=1, dtype=np.int64)
    mean_active = float(active_count.mean())
    return {
        "seconds": int(window),
        "total_sensor_flips": int(per_sensor.sum()),
        "turn_on_flips": int(np.logical_and(f == 1, s == 1).sum()),
        "turn_off_flips": int(np.logical_and(f == 1, s == 0).sum()),
        "channels_with_at_least_one_flip": int(np.count_nonzero(per_sensor)),
        "seconds_with_any_sensor_flip": int(np.count_nonzero(per_second)),
        "peak_simultaneous_channel_flips": int(per_second.max(initial=0)),
        "mean_active_sensors": mean_active,
        "mean_active_sensor_fraction": mean_active / SENSOR_COUNT,
        "per_sensor_flip_counts": [int(v) for v in per_sensor],
    }


def compare_features(expected: dict[str, Any], actual: dict[str, Any], tolerance: float) -> list[dict[str, Any]]:
    mismatches: list[dict[str, Any]] = []
    for field in SCALAR_FIELDS:
        if field not in expected:
            mismatches.append({"field": field, "reason": "missing_from_report"})
            continue
        a, b = expected[field], actual[field]
        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
            if not math.isclose(float(a), float(b), rel_tol=0.0, abs_tol=tolerance):
                mismatches.append({"field": field, "reported": a, "reconstructed": b, "absolute_difference": abs(float(a)-float(b))})
        elif a != b:
            mismatches.append({"field": field, "reported": a, "reconstructed": b})
    expected_vec = expected.get("per_sensor_flip_counts")
    actual_vec = actual["per_sensor_flip_counts"]
    if expected_vec is None:
        mismatches.append({"field": "per_sensor_flip_counts", "reason": "missing_from_report"})
    elif list(expected_vec) != actual_vec:
        mismatches.append({"field": "per_sensor_flip_counts", "reported": list(expected_vec), "reconstructed": actual_vec})
    return mismatches


def main() -> int:
    parser = argparse.ArgumentParser(description="Independently reconstruct Experiment 15 sensor features from raw ARAS day files.")
    parser.add_argument("--data-root", required=True, type=Path, help="Folder containing HouseA and HouseB directories")
    parser.add_argument("--exp15-json", required=True, type=Path, help="aras15_sensor_context_of_cross_resident_associated_false_positives.json")
    parser.add_argument("--output-json", default=Path("exp15_raw_reconstruction_check.json"), type=Path)
    parser.add_argument("--rows-per-day", default=ROWS_PER_DAY_DEFAULT, type=int)
    parser.add_argument("--float-tolerance", default=1e-9, type=float)
    args = parser.parse_args()

    source = json.loads(args.exp15_json.read_text(encoding="utf-8"))
    pairs = source.get("matched_event_pairs")
    if not isinstance(pairs, list):
        raise ValueError("Experiment 15 report has no matched_event_pairs list")
    houses = sorted({str(p["house"]) for p in pairs})
    if not houses or not set(houses).issubset({"HouseA", "HouseB"}):
        raise ValueError(f"Unexpected house identifiers: {houses}")

    raw: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    inventory: list[dict[str, Any]] = []
    for house in houses:
        sensors, flips, files = load_house(args.data_root, house, args.rows_per_day)
        raw[house] = (sensors, flips)
        inventory.extend(files)

    context_count = 0
    scalar_comparisons = 0
    vector_comparisons = 0
    mismatch_count = 0
    event_time_issues: list[dict[str, Any]] = []
    mismatch_examples: list[dict[str, Any]] = []
    contexts_exact = 0
    all_contexts = len(pairs) * len(COHORT_KEYS) * len(WINDOWS) * 2

    for pair in pairs:
        house = str(pair["house"])
        sensors, flips = raw[house]
        for cohort_key in COHORT_KEYS:
            event = pair[cohort_key]
            day = int(event["test_day"])
            second = int(event["second_of_day"])
            test_t = int(event["prediction_time_sec_from_test_start"])
            expected_t = (day - 25) * args.rows_per_day + second
            if day not in range(25, 31) or not (0 <= second < args.rows_per_day) or test_t != expected_t:
                event_time_issues.append({"pair_id": pair.get("pair_id"), "cohort": cohort_key, "day": day, "second": second, "reported_test_time": test_t, "expected_test_time": expected_t})
            center = args.rows_per_day + test_t  # day 24 is index 0; day 25 starts at 1*rows_per_day
            event_mismatches = []
            for window in WINDOWS:
                for phase in ("pre", "post"):
                    key = f"{phase}_{window}s"
                    actual = reconstruct_window(sensors, flips, center, window, phase)
                    expected = event.get("sensor_context", {}).get(key)
                    context_count += 1
                    if not isinstance(expected, dict):
                        event_mismatches.append({"context": key, "reason": "missing_context_in_report"})
                        mismatch_count += 1
                        continue
                    differences = compare_features(expected, actual, args.float_tolerance)
                    scalar_comparisons += len(SCALAR_FIELDS)
                    vector_comparisons += SENSOR_COUNT
                    if differences:
                        mismatch_count += len(differences)
                        event_mismatches.append({"context": key, "differences": differences})
                        if len(mismatch_examples) < 30:
                            mismatch_examples.append({"pair_id": pair.get("pair_id"), "house": house, "cohort": cohort_key, "context": key, "differences": differences})
            if not event_mismatches:
                contexts_exact += 4

    expected_files = len(houses) * len(list(DAYS))
    checks = [
        {"check": "expected_house_coverage", "passed": houses == ["HouseA", "HouseB"], "detail": f"Houses present: {houses}"},
        {"check": "expected_raw_file_count", "passed": len(inventory) == expected_files == 14, "detail": f"Loaded {len(inventory)} daily files; expected 14."},
        {"check": "daily_row_count", "passed": all(x["rows"] == args.rows_per_day for x in inventory), "detail": f"Each file has {args.rows_per_day} non-empty rows."},
        {"check": "daily_column_structure", "passed": all(x["columns_per_row"] == 22 and x["sensor_columns"] == 20 for x in inventory), "detail": "Each row has 20 binary sensor columns and two integer annotation columns."},
        {"check": "event_time_consistency", "passed": len(event_time_issues) == 0, "detail": f"Inconsistent event day/time records: {len(event_time_issues)}."},
        {"check": "all_568_pairs_present", "passed": len(pairs) == 568, "detail": f"Pairs in report: {len(pairs)}."},
        {"check": "all_raw_contexts_reconstructed", "passed": context_count == all_contexts, "detail": f"Reconstructed {context_count}/{all_contexts} event contexts."},
        {"check": "all_sensor_features_match_report", "passed": mismatch_count == 0, "detail": f"Feature mismatches: {mismatch_count}; scalar comparisons: {scalar_comparisons}; per-channel comparisons: {vector_comparisons}."},
    ]
    report = {
        "verification": "Experiment 15 raw-observation reconstruction",
        "source_exp15_json": str(args.exp15_json),
        "data_root": str(args.data_root),
        "houses": houses,
        "days_loaded_per_house": list(DAYS),
        "raw_file_inventory": inventory,
        "matched_pair_count": len(pairs),
        "event_contexts_reconstructed": context_count,
        "event_contexts_exactly_matching": contexts_exact,
        "scalar_feature_comparisons": scalar_comparisons,
        "per_sensor_flip_count_comparisons": vector_comparisons,
        "feature_mismatch_count": mismatch_count,
        "event_time_issues": event_time_issues[:30],
        "mismatch_examples": mismatch_examples,
        "checks": checks,
        "passed_checks": sum(bool(x["passed"]) for x in checks),
        "total_checks": len(checks),
        "all_checks_passed": all(x["passed"] for x in checks),
        "note": "This verifier reconstructs sensor features from original daily observations; it does not rerun model fitting or the Experiment 14 false-positive selection. It checks the raw-data-to-Experiment-15-feature layer only."
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output_json), "passed_checks": report["passed_checks"], "total_checks": report["total_checks"], "all_checks_passed": report["all_checks_passed"], "feature_mismatch_count": mismatch_count, "event_contexts_reconstructed": context_count, "event_contexts_exactly_matching": contexts_exact}, indent=2))
    return 0 if report["all_checks_passed"] else 1

if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2)
