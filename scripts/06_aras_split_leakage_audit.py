#!/usr/bin/env python3
"""Experiment 06: leakage-aware chronological split audit for ARAS.

This script does NOT train a model or generate sensor features. It reads the
original ARAS daily files, creates predefined chronological split manifests,
counts activity-label seconds and episode starts, and reports annotated-label
episodes that cross split boundaries.

Default protocols:
  1) Within-house chronological:
       train days 1-18, validation days 19-24, test days 25-30.
  2) Cross-house A -> B:
       train HouseA days 1-24, validate HouseA days 25-30,
       test on all 30 days of HouseB.
  3) Cross-house B -> A: the reverse of protocol 2.

Important: ARAS labels are resident-entered, forward-held annotations. The
"episodes" here are contiguous annotated-label runs, not independently
verified physical activity episodes. A boundary-crossing run is reported as
an episode split across partitions; it must not be counted as two independent
event observations.

Standard-library only. Tested with Python 3.11.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

HOUSES = ("HouseA", "HouseB")
RESIDENTS = ("R1", "R2")
SENSOR_COLUMNS = 20
EXPECTED_COLUMNS = 22


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, help="Folder containing HouseA and HouseB")
    parser.add_argument("--output-dir", required=True, help="Folder for Experiment 06 outputs")
    parser.add_argument("--expected-days", type=int, default=30)
    parser.add_argument("--rows-per-day", type=int, default=86400)
    parser.add_argument("--train-end-day", type=int, default=18,
                        help="Last day in within-house training split (inclusive)")
    parser.add_argument("--validation-end-day", type=int, default=24,
                        help="Last day in within-house validation split (inclusive)")
    parser.add_argument("--cross-home-validation-end-day", type=int, default=24,
                        help="Last source-house day in cross-home training split (inclusive)")
    return parser.parse_args()


def build_protocols(expected_days: int, rows_per_day: int,
                    train_end_day: int, validation_end_day: int,
                    cross_validation_end_day: int):
    if not (1 <= train_end_day < validation_end_day < expected_days):
        raise ValueError("Require 1 <= train-end-day < validation-end-day < expected-days.")
    if not (1 <= cross_validation_end_day < expected_days):
        raise ValueError("Cross-home validation end day must be between day 1 and expected-days-1.")

    # Day ranges below are inclusive. Global second ranges are [start, end).
    protocols = {}
    for house in HOUSES:
        protocols[f"within_{house}"] = {
            house: {
                "train": (1, train_end_day),
                "validation": (train_end_day + 1, validation_end_day),
                "test": (validation_end_day + 1, expected_days),
            }
        }

    protocols["cross_HouseA_to_HouseB"] = {
        "HouseA": {
            "train": (1, cross_validation_end_day),
            "validation": (cross_validation_end_day + 1, expected_days),
        },
        "HouseB": {"test": (1, expected_days)},
    }
    protocols["cross_HouseB_to_HouseA"] = {
        "HouseB": {
            "train": (1, cross_validation_end_day),
            "validation": (cross_validation_end_day + 1, expected_days),
        },
        "HouseA": {"test": (1, expected_days)},
    }
    return protocols


def make_manifest(protocols, rows_per_day: int):
    rows = []
    for protocol_id, house_specs in protocols.items():
        for house, split_specs in house_specs.items():
            for split_name, (first_day, last_day) in split_specs.items():
                start_second = (first_day - 1) * rows_per_day
                end_second = last_day * rows_per_day
                rows.append({
                    "protocol_id": protocol_id,
                    "house": house,
                    "split": split_name,
                    "start_day_inclusive": first_day,
                    "end_day_inclusive": last_day,
                    "start_second_inclusive": start_second,
                    "end_second_exclusive": end_second,
                    "duration_seconds": end_second - start_second,
                })
    return rows


def boundaries_for_protocols(protocols, rows_per_day: int):
    result = defaultdict(list)
    for protocol_id, house_specs in protocols.items():
        for house, split_specs in house_specs.items():
            intervals = sorted((a, b, name) for name, (a, b) in split_specs.items())
            for left, right in zip(intervals, intervals[1:]):
                # Adjacent split boundary is the first second of the later split.
                if left[1] + 1 == right[0]:
                    boundary_second = (right[0] - 1) * rows_per_day
                    result[(protocol_id, house)].append({
                        "boundary_name": f"{left[2]}_to_{right[2]}",
                        "boundary_second": boundary_second,
                    })
    return result


def get_split(protocols, protocol_id: str, house: str, day: int):
    for split_name, (first_day, last_day) in protocols[protocol_id].get(house, {}).items():
        if first_day <= day <= last_day:
            return split_name
    return None


def parse_line(line: str, file_path: Path, line_number: int):
    """Parse one ARAS record with comma, semicolon, pipe, tab, or whitespace separators.

    ARAS text releases may use whitespace rather than CSV commas. Treating a
    whole whitespace-separated record as one CSV field caused the original
    Experiment 06 parser to reject valid DAY_*.txt files.
    """
    cleaned = line.strip().lstrip("\ufeff")
    # Numeric ARAS records do not require CSV quoting. A single regular
    # expression supports comma/semicolon/pipe/tab and repeated whitespace.
    fields = [part for part in re.split(r"[,;|\s]+", cleaned) if part]
    if len(fields) != EXPECTED_COLUMNS:
        preview = repr(cleaned[:120])
        raise ValueError(
            f"{file_path.name}:{line_number}: expected {EXPECTED_COLUMNS} numeric "
            f"columns separated by commas, semicolons, pipes, tabs, or whitespace; "
            f"got {len(fields)}. First characters: {preview}"
        )
    try:
        values = [int(v) for v in fields]
    except ValueError as exc:
        raise ValueError(
            f"{file_path.name}:{line_number}: all {EXPECTED_COLUMNS} fields must be integers"
        ) from exc
    if any(v not in (0, 1) for v in values[:SENSOR_COLUMNS]):
        raise ValueError(f"{file_path.name}:{line_number}: sensor columns must be binary 0/1")
    return values


def find_day_files(house_dir: Path, expected_days: int):
    day_map = {}
    for path in house_dir.glob("DAY_*.txt"):
        stem = path.stem
        try:
            day = int(stem.split("_")[1])
        except (IndexError, ValueError):
            continue
        if day in day_map:
            raise ValueError(f"Duplicate file for day {day} in {house_dir}")
        day_map[day] = path
    expected = set(range(1, expected_days + 1))
    actual = set(day_map)
    missing = sorted(expected - actual)
    extra = sorted(actual - expected)
    if missing or extra:
        raise ValueError(f"{house_dir}: missing days={missing}; unexpected days={extra}")
    return day_map


def write_csv(path: Path, rows: List[dict], fieldnames: List[str]):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    args = parse_args()
    data_root = Path(args.data_root).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.expected_days <= 1 or args.rows_per_day <= 0:
        raise ValueError("expected-days must be >1 and rows-per-day must be positive")

    protocols = build_protocols(
        args.expected_days, args.rows_per_day,
        args.train_end_day, args.validation_end_day,
        args.cross_home_validation_end_day,
    )
    manifest_rows = make_manifest(protocols, args.rows_per_day)
    boundaries = boundaries_for_protocols(protocols, args.rows_per_day)

    # Dictionaries are keyed explicitly to keep every protocol/house/resident separate.
    label_seconds = defaultdict(int)
    episode_starts = defaultdict(int)
    crossing_rows = []
    file_inventory = []
    total_rows = {house: 0 for house in HOUSES}
    malformed_rows = 0
    invalid_sensor_values = 0  # parse_line rejects these; retained for the JSON schema.

    for house in HOUSES:
        house_dir = data_root / house
        if not house_dir.is_dir():
            raise FileNotFoundError(f"Expected directory not found: {house_dir}")
        day_files = find_day_files(house_dir, args.expected_days)

        # One active label run per resident stream, continuous across DAY_n.txt files.
        current_label = {resident: None for resident in RESIDENTS}
        run_start = {resident: None for resident in RESIDENTS}

        house_protocols = [pid for pid, specs in protocols.items() if house in specs]

        def close_episode(resident: str, label: int, start: int, end: int):
            if end <= start:
                return
            start_day = (start // args.rows_per_day) + 1
            for protocol_id in house_protocols:
                split_name = get_split(protocols, protocol_id, house, start_day)
                if split_name is not None:
                    episode_starts[(protocol_id, split_name, house, resident, label)] += 1
                for boundary in boundaries.get((protocol_id, house), []):
                    b = boundary["boundary_second"]
                    if start < b < end:
                        crossing_rows.append({
                            "protocol_id": protocol_id,
                            "house": house,
                            "resident": resident,
                            "boundary_name": boundary["boundary_name"],
                            "boundary_second": b,
                            "boundary_day": (b // args.rows_per_day) + 1,
                            "activity_code": label,
                            "episode_start_second": start,
                            "episode_end_second_exclusive": end,
                            "episode_duration_seconds": end - start,
                            "seconds_before_boundary": b - start,
                            "seconds_after_boundary": end - b,
                        })

        for day in range(1, args.expected_days + 1):
            path = day_files[day]
            row_count = 0
            with path.open("r", encoding="utf-8-sig", newline="") as f:
                for line_number, line in enumerate(f, start=1):
                    if not line.strip():
                        continue
                    try:
                        values = parse_line(line, path, line_number)
                    except ValueError:
                        malformed_rows += 1
                        raise
                    row_count += 1
                    global_second = (day - 1) * args.rows_per_day + (row_count - 1)

                    for resident_index, resident in enumerate(RESIDENTS):
                        label = values[SENSOR_COLUMNS + resident_index]
                        if current_label[resident] is None:
                            current_label[resident] = label
                            run_start[resident] = global_second
                        elif label != current_label[resident]:
                            close_episode(resident, int(current_label[resident]), int(run_start[resident]), global_second)
                            current_label[resident] = label
                            run_start[resident] = global_second

                        for protocol_id in house_protocols:
                            split_name = get_split(protocols, protocol_id, house, day)
                            if split_name is not None:
                                label_seconds[(protocol_id, split_name, house, resident, label)] += 1

            if row_count != args.rows_per_day:
                raise ValueError(f"{path}: expected {args.rows_per_day} rows; found {row_count}")
            total_rows[house] += row_count
            file_inventory.append({"house": house, "day": day, "file": path.name, "rows": row_count})

        # Close each final run at the end of the 30-day observation period.
        end_second = args.expected_days * args.rows_per_day
        for resident in RESIDENTS:
            if current_label[resident] is not None:
                close_episode(resident, int(current_label[resident]), int(run_start[resident]), end_second)

    # Build per-label coverage and identify labels absent from the corresponding training stream.
    training_codes = defaultdict(set)
    for (protocol_id, split_name, house, resident, label), seconds in label_seconds.items():
        if split_name == "train" and seconds > 0:
            training_codes[(protocol_id, resident)].add(label)

    manifest_duration = {
        (r["protocol_id"], r["house"], r["split"]): r["duration_seconds"]
        for r in manifest_rows
    }
    coverage_rows = []
    for key in sorted(label_seconds):
        protocol_id, split_name, house, resident, label = key
        seconds = label_seconds[key]
        duration = manifest_duration[(protocol_id, house, split_name)]
        coverage_rows.append({
            "protocol_id": protocol_id,
            "split": split_name,
            "house": house,
            "resident": resident,
            "activity_code": label,
            "annotated_seconds": seconds,
            "fraction_of_split": seconds / duration if duration else 0.0,
            "episode_starts_in_split": episode_starts.get(key, 0),
            "seen_in_training_for_same_resident_stream": label in training_codes[(protocol_id, resident)],
        })

    episode_count_rows = []
    for manifest_row in manifest_rows:
        protocol_id, split_name, house = manifest_row["protocol_id"], manifest_row["split"], manifest_row["house"]
        for resident in RESIDENTS:
            total_starts = sum(v for (pid, split, h, r, code), v in episode_starts.items()
                               if (pid, split, h, r) == (protocol_id, split_name, house, resident))
            episode_count_rows.append({
                "protocol_id": protocol_id,
                "split": split_name,
                "house": house,
                "resident": resident,
                "episode_starts_in_split": total_starts,
            })

    unseen_rows = [r for r in coverage_rows
                   if r["split"] != "train" and not r["seen_in_training_for_same_resident_stream"]]

    # Summarize file and protocol integrity.
    expected_rows_per_house = args.expected_days * args.rows_per_day
    validation = {
        "experiment": "06_aras_split_leakage_audit",
        "data_root": str(data_root),
        "expected_days": args.expected_days,
        "rows_per_day": args.rows_per_day,
        "expected_columns": EXPECTED_COLUMNS,
        "sensor_columns": SENSOR_COLUMNS,
        "protocols": list(protocols.keys()),
        "rows_processed_by_house": total_rows,
        "expected_rows_per_house": expected_rows_per_house,
        "all_house_row_counts_match": all(total_rows[h] == expected_rows_per_house for h in HOUSES),
        "files_processed": len(file_inventory),
        "expected_files": len(HOUSES) * args.expected_days,
        "malformed_rows": malformed_rows,
        "invalid_sensor_values": invalid_sensor_values,
        "split_manifest_rows": len(manifest_rows),
        "label_coverage_rows": len(coverage_rows),
        "episode_boundary_crossing_rows": len(crossing_rows),
        "unseen_validation_or_test_label_rows": len(unseen_rows),
        "interpretation": (
            "Activity episodes are contiguous resident-specific annotated-label runs, not verified physical episodes. "
            "A run crossing a split boundary is not an independent event in each partition. "
            "Cross-house protocols compare activity-code vocabulary by resident stream index (R1/R2), not person identity."
        ),
    }

    write_csv(output_dir / "aras06_split_manifest.csv", manifest_rows, list(manifest_rows[0].keys()))
    write_csv(output_dir / "aras06_label_coverage_by_split.csv", coverage_rows,
              ["protocol_id", "split", "house", "resident", "activity_code", "annotated_seconds",
               "fraction_of_split", "episode_starts_in_split", "seen_in_training_for_same_resident_stream"])
    write_csv(output_dir / "aras06_episode_boundary_crossings.csv", crossing_rows,
              ["protocol_id", "house", "resident", "boundary_name", "boundary_second", "boundary_day",
               "activity_code", "episode_start_second", "episode_end_second_exclusive",
               "episode_duration_seconds", "seconds_before_boundary", "seconds_after_boundary"])
    write_csv(output_dir / "aras06_episode_counts_by_split.csv", episode_count_rows,
              ["protocol_id", "split", "house", "resident", "episode_starts_in_split"])
    write_csv(output_dir / "aras06_unseen_validation_test_labels.csv", unseen_rows,
              ["protocol_id", "split", "house", "resident", "activity_code", "annotated_seconds",
               "fraction_of_split", "episode_starts_in_split", "seen_in_training_for_same_resident_stream"])
    write_csv(output_dir / "aras06_file_inventory.csv", file_inventory, ["house", "day", "file", "rows"])

    with (output_dir / "aras06_validation_summary.json").open("w", encoding="utf-8") as f:
        json.dump(validation, f, indent=2)

    readme = f"""EXPERIMENT 06 — ARAS CHRONOLOGICAL SPLIT / LEAKAGE AUDIT

Purpose
-------
Create chronological split manifests and quantify contiguous annotated-label
runs that cross a train/validation/test boundary. No models are trained and no
features are generated.

Default protocols
-----------------
1. Within-house: train days 1-{args.train_end_day}, validation days
   {args.train_end_day + 1}-{args.validation_end_day}, test days
   {args.validation_end_day + 1}-{args.expected_days}, separately for each house.
2. Cross-house A->B: train HouseA days 1-{args.cross_home_validation_end_day},
   validate HouseA days {args.cross_home_validation_end_day + 1}-{args.expected_days},
   test on all HouseB days 1-{args.expected_days}.
3. Cross-house B->A: reverse of protocol 2.

Important interpretation
------------------------
ARAS annotations are resident-entered, forward-held labels. A contiguous run is
an annotated-label episode, not an independently verified physical activity
episode. Runs crossing a split boundary are listed explicitly and should not
be counted as independent event instances in both partitions. The cross-house
"R1" and "R2" labels denote stream positions, not matched human identities.

Outputs
-------
- aras06_split_manifest.csv
- aras06_label_coverage_by_split.csv
- aras06_episode_boundary_crossings.csv
- aras06_episode_counts_by_split.csv
- aras06_unseen_validation_test_labels.csv
- aras06_file_inventory.csv
- aras06_validation_summary.json
- README_06.txt

Input parsing accepts numeric records separated by commas, semicolons, pipes,
tabs, or whitespace. All time intervals in the manifest use zero-based seconds
with an inclusive start and exclusive end. The split is chronological; no
random row-level split is used. Inspect the boundary-crossing report before deciding which event
metrics can be computed safely. Do not start model training until the split
protocol and feature-window policy are agreed.

Run configuration
-----------------
Expected days: {args.expected_days}
Rows per day: {args.rows_per_day}
"""
    (output_dir / "README_06.txt").write_text(readme, encoding="utf-8")

    print(json.dumps(validation, indent=2))
    print(f"\nOutputs written to: {output_dir}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise
