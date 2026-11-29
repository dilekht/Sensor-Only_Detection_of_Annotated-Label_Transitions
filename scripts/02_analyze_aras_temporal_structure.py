#!/usr/bin/env python3
"""
Experiment 02 — ARAS temporal structure analysis
Windows 11 / Python 3.11
Standard library only.

Reads the original ARAS daily text files without modifying them.
Expected row format:
  20 binary sensor values + Resident 1 activity code + Resident 2 activity code
Each row represents one second. Since the inspected files contain no separate
timestamp column, time is reconstructed from DAY_n.txt and the row position.

Outputs:
  aras_activity_episodes.csv
  aras_transition_counts.csv
  aras_daily_transition_counts.csv
  aras_episode_duration_summary.csv
  aras_temporal_analysis_summary.json
  README_temporal_analysis.txt

Important:
Episodes here are contiguous runs of the same annotated activity code.
They are not asserted to be perfect physical activity boundaries. ARAS labels
were entered by residents at activity start and carried forward until the next
label; the dataset also records the dominant activity when activities overlap.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple, Optional


DAY_RE = re.compile(r"^DAY_(\d+)\.txt$", re.IGNORECASE)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract ARAS resident activity episodes and transitions."
    )
    parser.add_argument(
        "--data-root",
        required=True,
        help=r'ARAS folder containing HouseA and HouseB, e.g. ".\datasets\ARAS"',
    )
    parser.add_argument(
        "--output-dir",
        default=r".\results\02_aras_temporal_analysis",
        help="Folder where CSV and JSON outputs will be written.",
    )
    parser.add_argument("--expected-days", type=int, default=30)
    parser.add_argument("--expected-rows-per-day", type=int, default=86400)
    parser.add_argument("--expected-columns", type=int, default=22)
    parser.add_argument("--min-code", type=int, default=1)
    parser.add_argument("--max-code", type=int, default=27)
    return parser.parse_args()


def discover_day_files(house_dir: Path) -> List[Tuple[int, Path]]:
    found: List[Tuple[int, Path]] = []
    for path in house_dir.iterdir():
        if not path.is_file():
            continue
        match = DAY_RE.match(path.name)
        if match:
            found.append((int(match.group(1)), path))
    return sorted(found, key=lambda item: item[0])


def percentile(sorted_values: List[int], p: float) -> float:
    """Linear-interpolated percentile; input must already be sorted."""
    if not sorted_values:
        return float("nan")
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    position = (len(sorted_values) - 1) * p
    lower = int(position)
    upper = min(lower + 1, len(sorted_values) - 1)
    weight = position - lower
    return sorted_values[lower] * (1.0 - weight) + sorted_values[upper] * weight


def write_csv(path: Path, fieldnames: List[str], rows: List[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    args = parse_args()
    data_root = Path(args.data_root).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()

    if not data_root.exists() or not data_root.is_dir():
        print(f"ERROR: Dataset folder does not exist: {data_root}", file=sys.stderr)
        return 2

    output_dir.mkdir(parents=True, exist_ok=True)

    house_dirs = [
        p for p in data_root.iterdir()
        if p.is_dir() and discover_day_files(p)
    ]
    house_dirs.sort(key=lambda p: p.name.lower())

    if not house_dirs:
        print(
            "ERROR: No house folders containing DAY_<number>.txt files were found.\n"
            "Expected structure: ARAS\\HouseA\\DAY_1.txt and ARAS\\HouseB\\DAY_1.txt",
            file=sys.stderr,
        )
        return 2

    episodes: List[dict] = []
    transition_counter: Counter = Counter()
    daily_transition_counter: Counter = Counter()
    stream_summary: Dict[str, dict] = {}
    validation_errors: List[str] = []

    total_rows_all_houses = 0
    total_files_all_houses = 0
    total_sensor_nonbinary = 0

    for house_dir in house_dirs:
        house = house_dir.name
        day_files = discover_day_files(house_dir)
        day_numbers = [d for d, _ in day_files]
        expected_day_numbers = list(range(1, args.expected_days + 1))

        if day_numbers != expected_day_numbers:
            validation_errors.append(
                f"{house}: expected day files {expected_day_numbers}, found {day_numbers}"
            )
            continue

        total_files_all_houses += len(day_files)

        # Current run state for each resident; maintained across consecutive days.
        state = {
            "Resident1": {"code": None, "start_global": None, "episode_no": 0},
            "Resident2": {"code": None, "start_global": None, "episode_no": 0},
        }
        previous_code = {"Resident1": None, "Resident2": None}
        stream_transitions = Counter()
        stream_episode_counts = Counter()
        rows_read = 0
        bad_rows = 0
        nonbinary_values = 0

        def close_episode(resident: str, end_global_exclusive: int) -> None:
            current = state[resident]
            code = current["code"]
            start_global = current["start_global"]
            if code is None or start_global is None:
                return

            duration = end_global_exclusive - start_global
            if duration <= 0:
                validation_errors.append(
                    f"{house}/{resident}: non-positive episode duration at {start_global}"
                )
                return

            start_day_zero, start_second = divmod(
                start_global, args.expected_rows_per_day
            )
            end_last_global = end_global_exclusive - 1
            end_day_zero, end_second_inclusive = divmod(
                end_last_global, args.expected_rows_per_day
            )

            current["episode_no"] += 1
            stream_episode_counts[code] += 1

            episodes.append({
                "house": house,
                "resident": resident,
                "episode_id": current["episode_no"],
                "activity_code": code,
                "start_day_number": start_day_zero + 1,
                "start_second_of_day_0based": start_second,
                "end_day_number": end_day_zero + 1,
                "end_second_of_day_0based_inclusive": end_second_inclusive,
                "start_global_second_0based": start_global,
                "end_global_second_0based_inclusive": end_last_global,
                "duration_seconds": duration,
            })

        for day_number, file_path in day_files:
            expected_global_start = (day_number - 1) * args.expected_rows_per_day
            day_rows = 0

            try:
                with file_path.open("r", encoding="utf-8-sig") as handle:
                    for line_number, line in enumerate(handle, start=1):
                        if not line.strip():
                            validation_errors.append(
                                f"{file_path.name}:{line_number}: blank row encountered"
                            )
                            bad_rows += 1
                            continue

                        parts = line.split()
                        if len(parts) != args.expected_columns:
                            validation_errors.append(
                                f"{file_path.name}:{line_number}: expected "
                                f"{args.expected_columns} columns, found {len(parts)}"
                            )
                            bad_rows += 1
                            continue

                        try:
                            values = [int(value) for value in parts]
                        except ValueError:
                            validation_errors.append(
                                f"{file_path.name}:{line_number}: non-integer value"
                            )
                            bad_rows += 1
                            continue

                        # First 20 fields are the sensor readings.
                        for sensor_value in values[:20]:
                            if sensor_value not in (0, 1):
                                nonbinary_values += 1

                        resident_codes = {
                            "Resident1": values[20],
                            "Resident2": values[21],
                        }

                        global_second = expected_global_start + day_rows

                        for resident, code in resident_codes.items():
                            if not (args.min_code <= code <= args.max_code):
                                validation_errors.append(
                                    f"{file_path.name}:{line_number}: "
                                    f"{resident} code {code} is outside "
                                    f"{args.min_code}..{args.max_code}"
                                )
                                bad_rows += 1
                                continue

                            old_code = previous_code[resident]
                            if old_code is None:
                                state[resident]["code"] = code
                                state[resident]["start_global"] = global_second
                            elif code != old_code:
                                # A transition is timestamped at the first second
                                # carrying the new label.
                                transition_counter[(house, resident, old_code, code)] += 1
                                stream_transitions[(old_code, code)] += 1
                                transition_day = global_second // args.expected_rows_per_day + 1
                                daily_transition_counter[
                                    (house, resident, transition_day)
                                ] += 1

                                close_episode(resident, global_second)
                                state[resident]["code"] = code
                                state[resident]["start_global"] = global_second

                            previous_code[resident] = code

                        day_rows += 1
                        rows_read += 1

            except OSError as exc:
                validation_errors.append(f"Could not read {file_path}: {exc}")
                continue

            if day_rows != args.expected_rows_per_day:
                validation_errors.append(
                    f"{file_path.name}: expected {args.expected_rows_per_day} rows, "
                    f"found {day_rows}"
                )

        # Close final episodes at the end of the final observed second.
        total_expected_seconds = args.expected_days * args.expected_rows_per_day
        for resident in ("Resident1", "Resident2"):
            close_episode(resident, total_expected_seconds)

        total_rows_all_houses += rows_read

        # Summarize contiguous annotated-label runs by resident and activity code.
        house_episode_subset = [
            row for row in episodes if row["house"] == house
        ]
        for resident in ("Resident1", "Resident2"):
            resident_eps = [
                row for row in house_episode_subset if row["resident"] == resident
            ]
            durations = [row["duration_seconds"] for row in resident_eps]
            stream_summary[f"{house}/{resident}"] = {
                "rows_read": rows_read,
                "episodes": len(resident_eps),
                "transitions": sum(stream_transitions.values()),
                "activity_codes_present": sorted(
                    {row["activity_code"] for row in resident_eps}
                ),
                "minimum_episode_seconds": min(durations) if durations else None,
                "median_episode_seconds": (
                    statistics.median(durations) if durations else None
                ),
                "maximum_episode_seconds": max(durations) if durations else None,
            }

    if validation_errors:
        error_path = output_dir / "aras_temporal_analysis_validation_errors.txt"
        error_path.write_text("\n".join(validation_errors), encoding="utf-8")
        print("ERROR: Validation problems were found. No analytical CSV files were written.")
        print(f"See: {error_path}")
        print(f"Number of validation messages: {len(validation_errors)}")
        return 1

    # Episode table
    episode_fields = [
        "house", "resident", "episode_id", "activity_code",
        "start_day_number", "start_second_of_day_0based",
        "end_day_number", "end_second_of_day_0based_inclusive",
        "start_global_second_0based", "end_global_second_0based_inclusive",
        "duration_seconds",
    ]
    write_csv(output_dir / "aras_activity_episodes.csv", episode_fields, episodes)

    # Transition frequency table
    transition_rows = []
    for (house, resident, from_code, to_code), count in sorted(transition_counter.items()):
        transition_rows.append({
            "house": house,
            "resident": resident,
            "from_activity_code": from_code,
            "to_activity_code": to_code,
            "transition_count": count,
        })
    write_csv(
        output_dir / "aras_transition_counts.csv",
        ["house", "resident", "from_activity_code", "to_activity_code", "transition_count"],
        transition_rows,
    )

    # Daily transition counts
    daily_rows = [
        {
            "house": house,
            "resident": resident,
            "day_number": day,
            "transition_count": count,
        }
        for (house, resident, day), count in sorted(daily_transition_counter.items())
    ]
    write_csv(
        output_dir / "aras_daily_transition_counts.csv",
        ["house", "resident", "day_number", "transition_count"],
        daily_rows,
    )

    # Episode-duration summaries
    grouped_durations = defaultdict(list)
    for row in episodes:
        grouped_durations[
            (row["house"], row["resident"], row["activity_code"])
        ].append(row["duration_seconds"])

    duration_rows = []
    for key, values in sorted(grouped_durations.items()):
        values_sorted = sorted(values)
        duration_rows.append({
            "house": key[0],
            "resident": key[1],
            "activity_code": key[2],
            "episode_count": len(values_sorted),
            "total_labeled_seconds": sum(values_sorted),
            "mean_duration_seconds": round(statistics.mean(values_sorted), 4),
            "median_duration_seconds": round(statistics.median(values_sorted), 4),
            "p25_duration_seconds": round(percentile(values_sorted, 0.25), 4),
            "p75_duration_seconds": round(percentile(values_sorted, 0.75), 4),
            "minimum_duration_seconds": min(values_sorted),
            "maximum_duration_seconds": max(values_sorted),
        })

    write_csv(
        output_dir / "aras_episode_duration_summary.csv",
        [
            "house", "resident", "activity_code", "episode_count",
            "total_labeled_seconds", "mean_duration_seconds",
            "median_duration_seconds", "p25_duration_seconds",
            "p75_duration_seconds", "minimum_duration_seconds",
            "maximum_duration_seconds",
        ],
        duration_rows,
    )

    summary = {
        "experiment": "02_aras_temporal_structure_analysis",
        "data_root": str(data_root),
        "output_dir": str(output_dir),
        "expected_days_per_house": args.expected_days,
        "expected_rows_per_day": args.expected_rows_per_day,
        "expected_columns": args.expected_columns,
        "time_reconstruction": (
            "global second = (day_number - 1) * rows_per_day + "
            "zero_based_row_index"
        ),
        "episode_definition": (
            "A maximal contiguous run of one activity code within one resident "
            "stream. Same-code runs continue across consecutive day files."
        ),
        "transition_definition": (
            "A transition occurs at the first row whose resident activity code "
            "differs from the previous row."
        ),
        "important_interpretation": (
            "Outputs describe contiguous annotated-label runs, not independently "
            "verified physical activity boundaries."
        ),
        "houses_processed": len(house_dirs),
        "files_processed": total_files_all_houses,
        "rows_processed_all_houses": total_rows_all_houses,
        "episodes_total": len(episodes),
        "transition_pairs_total": len(transition_rows),
        "transitions_total": sum(transition_counter.values()),
        "nonbinary_sensor_values_found": total_sensor_nonbinary,
        "validation_errors": [],
        "streams": stream_summary,
        "output_files": [
            "aras_activity_episodes.csv",
            "aras_transition_counts.csv",
            "aras_daily_transition_counts.csv",
            "aras_episode_duration_summary.csv",
            "aras_temporal_analysis_summary.json",
            "README_temporal_analysis.txt",
        ],
    }

    (output_dir / "aras_temporal_analysis_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    readme = """ARAS EXPERIMENT 02 — TEMPORAL STRUCTURE ANALYSIS

WHAT THIS SCRIPT DOES
- Reconstructs contiguous runs of activity labels for each resident.
- Counts transitions between consecutive activity labels.
- Computes episode-duration summaries by house, resident, and activity code.
- Preserves the original raw files and does not modify them.

TIME CONVENTION
- The inspected ARAS files have 22 columns: 20 sensor values and 2 resident labels.
- Each row represents one second.
- The timestamp is reconstructed from DAY_n.txt and the zero-based row index.
- Start/end global indices are zero-based.
- Episode end indices are inclusive in the episode CSV.
- Duration is end_index - start_index + 1.

INTERPRETATION WARNING
These are contiguous annotated-label runs. ARAS residents entered an activity
label at the beginning of an activity, and the label was carried forward until
the next annotation. The original paper also notes that residents reported the
dominant activity when activities overlapped. Therefore, these runs should not
be described as independently verified physical activity boundaries.

NO SMOOTHING
The script does not remove short runs, merge repeated labels, or smooth the
sequence. Short episodes must be inspected rather than silently discarded.

OUTPUTS
- aras_activity_episodes.csv
- aras_transition_counts.csv
- aras_daily_transition_counts.csv
- aras_episode_duration_summary.csv
- aras_temporal_analysis_summary.json

The activity codebook is not rewritten by this script. Keep numeric codes in
the analysis until the code mapping is verified against the dataset version
and its documentation.
"""
    (output_dir / "README_temporal_analysis.txt").write_text(
        readme, encoding="utf-8"
    )

    print("\nARAS TEMPORAL ANALYSIS COMPLETED")
    print("--------------------------------")
    print(f"Houses processed: {len(house_dirs)}")
    print(f"Files processed: {total_files_all_houses}")
    print(f"Rows processed: {total_rows_all_houses:,}")
    print(f"Contiguous label episodes: {len(episodes):,}")
    print(f"Distinct transition pairs: {len(transition_rows):,}")
    print(f"Total transitions: {sum(transition_counter.values()):,}")
    print(f"Non-binary sensor values: {total_sensor_nonbinary}")
    print(f"\nResults saved to: {output_dir}")
    print("\nUpload the CSV files and JSON summary for interpretation.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
