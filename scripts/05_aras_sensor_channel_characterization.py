#!/usr/bin/env python3
"""
Experiment 05 — ARAS sensor-channel characterization
Windows 11 | Python 3.11 | Standard library only

Purpose
-------
Characterize each of the 20 binary sensor columns separately for HouseA and
HouseB before attaching physical meanings such as "fridge photocell" or
"bed pressure sensor".

The original ARAS paper reports that the two homes have different sensor
configurations and different sensor-network topologies. Therefore this script
uses neutral channel IDs S01..S20 and NEVER assumes the same channel number
means the same physical sensor in both houses.

Inputs
------
ARAS root:
  datasets/ARAS/HouseA/DAY_1.txt ... DAY_30.txt
  datasets/ARAS/HouseB/DAY_1.txt ... DAY_30.txt

Each row is expected to contain:
  20 binary sensor columns + Resident 1 activity code + Resident 2 activity code

Outputs
-------
- aras05_sensor_summary.csv
    One row per household and sensor channel.
- aras05_sensor_daily_summary.csv
    One row per household, day, and sensor channel.
- aras05_sensor_coactivation_HouseA.csv
- aras05_sensor_coactivation_HouseB.csv
    Pairwise coactivation statistics for sensor channels.
- aras05_active_sensor_count_distribution.csv
    Distribution of number of active sensors at each second.
- aras05_sensor_mapping_template.csv
    Blank, explicit mapping template; physical descriptions remain unverified.
- aras05_validation_summary.json
- README_05.txt

Definitions
-----------
Active seconds: number of rows where sensor value is 1.
Rising edges: 0 -> 1 changes.
Falling edges: 1 -> 0 changes.
Flips: rising + falling edges.
Active run: contiguous time interval during which a sensor remains 1.
Run durations are calculated over the full 30-day stream and can cross midnight.

No denoising, smoothing, interpolation, or sensor-semantic inference is applied.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from array import array
from collections import Counter
from pathlib import Path


def arguments():
    p = argparse.ArgumentParser(
        description="Characterize the 20 ARAS sensor channels for each house."
    )
    p.add_argument("--data-root", required=True,
                   help="ARAS folder containing HouseA and HouseB.")
    p.add_argument("--output-dir",
                   default=r".\results\05_aras_sensor_characterization")
    p.add_argument("--expected-days", type=int, default=30)
    p.add_argument("--rows-per-day", type=int, default=86400)
    p.add_argument("--expected-columns", type=int, default=22)
    return p.parse_args()


def write_csv(path: Path, rows, fieldnames=None):
    if fieldnames is None:
        fieldnames = list(rows[0].keys()) if rows else []
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def percentile(sorted_values, p):
    if not sorted_values:
        return None
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    pos = (len(sorted_values) - 1) * p
    low = int(pos)
    high = min(low + 1, len(sorted_values) - 1)
    frac = pos - low
    return sorted_values[low] * (1 - frac) + sorted_values[high] * frac


def process_house(house_dir: Path, house: str, days: int,
                  rows_per_day: int, expected_columns: int):
    n_sensors = 20
    total_rows_expected = days * rows_per_day

    active_seconds = [0] * n_sensors
    rising_edges = [0] * n_sensors
    falling_edges = [0] * n_sensors
    active_runs = [[] for _ in range(n_sensors)]
    current_run_length = [0] * n_sensors
    previous = [None] * n_sensors

    daily_rows = []
    active_count_distribution = Counter()
    pair_both_on = [[0] * n_sensors for _ in range(n_sensors)]
    invalid_sensor_values = []
    file_row_counts = {}
    total_rows = 0

    for day in range(1, days + 1):
        candidates = [
            x for x in house_dir.iterdir()
            if x.is_file()
            and x.stem.lower() == f"day_{day}"
            and x.suffix.lower() == ".txt"
        ]
        if len(candidates) != 1:
            raise ValueError(
                f"{house}: expected exactly one DAY_{day}.txt; found {len(candidates)}"
            )
        path = candidates[0]

        day_active = [0] * n_sensors
        day_rising = [0] * n_sensors
        day_falling = [0] * n_sensors
        day_rows = 0

        with path.open("r", encoding="utf-8-sig") as f:
            for line_no, line in enumerate(f, start=1):
                values_text = line.split()
                if len(values_text) != expected_columns:
                    raise ValueError(
                        f"{path.name}:{line_no}: expected {expected_columns} columns, "
                        f"found {len(values_text)}"
                    )
                try:
                    values = [int(x) for x in values_text]
                except ValueError as exc:
                    raise ValueError(
                        f"{path.name}:{line_no}: non-integer value"
                    ) from exc

                sensors = values[:n_sensors]
                if any(v not in (0, 1) for v in sensors):
                    invalid_sensor_values.append({
                        "file": path.name,
                        "line": line_no,
                        "values": sensors,
                    })
                    raise ValueError(
                        f"{path.name}:{line_no}: non-binary sensor value"
                    )

                active_count_distribution[sum(sensors)] += 1

                for i, value in enumerate(sensors):
                    if value == 1:
                        active_seconds[i] += 1
                        day_active[i] += 1
                        current_run_length[i] += 1
                    elif current_run_length[i] > 0:
                        active_runs[i].append(current_run_length[i])
                        current_run_length[i] = 0

                    if previous[i] is not None and value != previous[i]:
                        if value == 1:
                            rising_edges[i] += 1
                            day_rising[i] += 1
                        else:
                            falling_edges[i] += 1
                            day_falling[i] += 1
                    previous[i] = value

                # Pairwise coactivation: count only pairs that are both ON.
                # The union count is derived later from individual ON-seconds,
                # avoiding 190 pair checks on every time step.
                on_indices = [i for i, v in enumerate(sensors) if v == 1]
                for pos, i in enumerate(on_indices):
                    for j in on_indices[pos + 1:]:
                        pair_both_on[i][j] += 1

                day_rows += 1
                total_rows += 1

        if day_rows != rows_per_day:
            raise ValueError(
                f"{path.name}: expected {rows_per_day} rows, found {day_rows}"
            )
        file_row_counts[path.name] = day_rows

        for i in range(n_sensors):
            daily_rows.append({
                "house": house,
                "day": day,
                "sensor_id": f"S{i+1:02d}",
                "active_seconds": day_active[i],
                "active_fraction": round(day_active[i] / day_rows, 8),
                "rising_edges": day_rising[i],
                "falling_edges": day_falling[i],
                "total_flips": day_rising[i] + day_falling[i],
            })

    if total_rows != total_rows_expected:
        raise ValueError(
            f"{house}: expected {total_rows_expected} rows, found {total_rows}"
        )

    # Close runs that remain active at the observation-window end.
    for i in range(n_sensors):
        if current_run_length[i] > 0:
            active_runs[i].append(current_run_length[i])

    total_flips = [rising_edges[i] + falling_edges[i] for i in range(n_sensors)]
    sensor_summary = []
    for i in range(n_sensors):
        runs = active_runs[i]
        runs_sorted = sorted(runs)
        sensor_summary.append({
            "house": house,
            "sensor_id": f"S{i+1:02d}",
            "raw_column_1based": i + 1,
            "active_seconds": active_seconds[i],
            "active_fraction": round(active_seconds[i] / total_rows, 8),
            "inactive_seconds": total_rows - active_seconds[i],
            "rising_edges_0_to_1": rising_edges[i],
            "falling_edges_1_to_0": falling_edges[i],
            "total_state_flips": total_flips[i],
            "mean_flips_per_day": round(total_flips[i] / days, 4),
            "active_run_count": len(runs),
            "mean_active_run_seconds": (
                round(statistics.mean(runs), 4) if runs else None
            ),
            "median_active_run_seconds": (
                round(statistics.median(runs), 4) if runs else None
            ),
            "p90_active_run_seconds": (
                round(percentile(runs_sorted, 0.90), 4) if runs else None
            ),
            "max_active_run_seconds": max(runs) if runs else None,
            "constant_zero": active_seconds[i] == 0,
            "constant_one": active_seconds[i] == total_rows,
        })

    pair_rows = []
    for i in range(n_sensors):
        for j in range(i + 1, n_sensors):
            both = pair_both_on[i][j]
            either = active_seconds[i] + active_seconds[j] - both
            pair_rows.append({
                "house": house,
                "sensor_1": f"S{i+1:02d}",
                "sensor_2": f"S{j+1:02d}",
                "both_on_seconds": both,
                "either_on_seconds": either,
                "jaccard_coactivation": round(both / either, 8) if either else None,
            })

    summary = {
        "house": house,
        "files_processed": days,
        "rows_processed": total_rows,
        "expected_rows": total_rows_expected,
        "sensor_channels": n_sensors,
        "rows_per_day": rows_per_day,
        "invalid_sensor_values": len(invalid_sensor_values),
        "constant_zero_channels": [
            f"S{i+1:02d}" for i in range(n_sensors)
            if active_seconds[i] == 0
        ],
        "constant_one_channels": [
            f"S{i+1:02d}" for i in range(n_sensors)
            if active_seconds[i] == total_rows
        ],
        "daily_file_row_counts": file_row_counts,
    }
    return sensor_summary, daily_rows, pair_rows, active_count_distribution, summary


def main():
    args = arguments()
    root = Path(args.data_root).expanduser().resolve()
    out = Path(args.output_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)

    if not root.is_dir():
        print(f"ERROR: ARAS root not found: {root}", file=sys.stderr)
        return 2

    house_dirs = [
        p for p in root.iterdir()
        if p.is_dir() and p.name.lower() in ("housea", "houseb")
    ]
    house_dirs.sort(key=lambda p: p.name.lower())
    if len(house_dirs) != 2:
        print(
            "ERROR: Expected HouseA and HouseB directories under the ARAS root.",
            file=sys.stderr,
        )
        return 2

    all_sensor = []
    all_daily = []
    all_pairs = []
    all_distribution = []
    house_reports = {}

    for house_dir in house_dirs:
        house = house_dir.name
        print(f"Processing {house}...")
        s_rows, d_rows, p_rows, distribution, report = process_house(
            house_dir, house, args.expected_days,
            args.rows_per_day, args.expected_columns
        )
        all_sensor.extend(s_rows)
        all_daily.extend(d_rows)
        all_pairs.extend(p_rows)
        for n_active in range(21):
            all_distribution.append({
                "house": house,
                "number_of_active_sensors": n_active,
                "seconds": distribution.get(n_active, 0),
                "fraction_of_observation_seconds": round(
                    distribution.get(n_active, 0)
                    / (args.expected_days * args.rows_per_day), 8
                ),
            })
        house_reports[house] = report

    write_csv(out / "aras05_sensor_summary.csv", all_sensor)
    write_csv(out / "aras05_sensor_daily_summary.csv", all_daily)
    write_csv(out / "aras05_active_sensor_count_distribution.csv", all_distribution)

    for house in ("HouseA", "HouseB"):
        rows = [r for r in all_pairs if r["house"] == house]
        write_csv(out / f"aras05_sensor_coactivation_{house}.csv", rows)

    # Explicitly blank map: this script does not infer physical sensor labels.
    mapping_rows = []
    for house in ("HouseA", "HouseB"):
        for i in range(1, 21):
            mapping_rows.append({
                "house": house,
                "sensor_id": f"S{i:02d}",
                "raw_column_1based": i,
                "sensor_type": "",
                "physical_location": "",
                "monitored_object_or_action": "",
                "mapping_source": "",
                "verification_status": "UNVERIFIED",
                "notes": "Do not infer from column number; verify for this house.",
            })
    write_csv(out / "aras05_sensor_mapping_template.csv", mapping_rows)

    summary = {
        "experiment": "05_aras_sensor_channel_characterization",
        "data_root": str(root),
        "output_dir": str(out),
        "expected_days": args.expected_days,
        "rows_per_day": args.rows_per_day,
        "expected_columns": args.expected_columns,
        "sensor_channels_per_house": 20,
        "interpretation": (
            "Channel IDs are neutral S01-S20. No physical sensor type or location "
            "is inferred. HouseA and HouseB mappings must be verified separately."
        ),
        "houses": house_reports,
        "output_files": [
            "aras05_sensor_summary.csv",
            "aras05_sensor_daily_summary.csv",
            "aras05_sensor_coactivation_HouseA.csv",
            "aras05_sensor_coactivation_HouseB.csv",
            "aras05_active_sensor_count_distribution.csv",
            "aras05_sensor_mapping_template.csv",
            "aras05_validation_summary.json",
            "README_05.txt",
        ],
    }
    with (out / "aras05_validation_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    readme = """EXPERIMENT 05 — ARAS SENSOR CHANNEL CHARACTERIZATION

This script describes the raw sensor columns without assigning physical names.
S01 means the first sensor column in that house's raw daily files; S20 means
the twentieth sensor column.

HouseA and HouseB are treated as separate sensor deployments. Do not assume
matching column positions indicate matching sensor types or physical locations.

The script computes:
- active seconds and active fraction;
- 0->1 rising edges and 1->0 falling edges;
- total state flips;
- active run-duration statistics;
- daily sensor statistics;
- pairwise sensor coactivation (Jaccard);
- distribution of number of simultaneously active sensors.

No smoothing, denoising, interpolation, or feature selection is performed.
The generated sensor mapping template is intentionally blank and marked
UNVERIFIED. Fill it only after verifying the actual numbered sensor layout
for the corresponding house and dataset version.
"""
    (out / "README_05.txt").write_text(readme, encoding="utf-8")

    print("\nEXPERIMENT 05 COMPLETED")
    print("=======================")
    for house, report in house_reports.items():
        print(
            f"{house}: {report['files_processed']} files, "
            f"{report['rows_processed']:,} rows, "
            f"{report['sensor_channels']} sensor columns"
        )
        print(
            f"  Constant-zero channels: {report['constant_zero_channels']}"
        )
        print(
            f"  Constant-one channels: {report['constant_one_channels']}"
        )
    print(f"\nResults saved to: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
