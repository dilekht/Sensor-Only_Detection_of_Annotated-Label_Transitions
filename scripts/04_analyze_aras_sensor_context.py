#!/usr/bin/env python3
"""
Experiment 04 — ARAS sensor activity around annotated-label transitions
Windows 11 / Python 3.11 / Python standard library only.

Purpose
-------
Compare ambient sensor-state changes around resident-specific annotated activity
transitions with matched non-transition control times from the same household,
same calendar day, and same hour of day.

Inputs
------
1. Original ARAS files:
   DATA_ROOT\\HouseA\\DAY_1.txt ... DAY_30.txt
   DATA_ROOT\\HouseB\\DAY_1.txt ... DAY_30.txt
2. Experiment 02 output:
   aras_activity_episodes.csv

Expected raw row:
   20 binary sensor values + Resident 1 activity code + Resident 2 activity code

Definitions
-----------
A transition is the first row at time t whose resident activity code differs
from the code at t-1. Its timestamp and from/to labels are checked against the
raw activity columns.

For a pseudo-boundary at time t:
- pre-W seconds: sensor changes at t-W ... t-1
- boundary: sensor changes at t
- post-W seconds: sensor changes at t+1 ... t+W

Controls are sampled from the same house/day/hour and are at least the specified
exclusion interval away from ANY annotated transition in either resident stream
in that household. Controls are descriptive reference points, not independent
observations and not a randomized experiment.

Interpretation warning
----------------------
ARAS contains shared ambient sensors, not sensor-event-to-resident attribution.
This experiment measures household-level sensor changes around resident label
transitions. It does not prove which resident caused a sensor change, and an
annotated-label transition is not guaranteed to be the exact physical activity
boundary.

Outputs
-------
- aras_transition_sensor_context.csv
- aras_control_sensor_context.csv
- aras_sensor_context_group_summary.csv
- aras_sensor_specific_flip_summary.csv
- aras_paired_event_control_differences.csv
- aras_sensor_transition_context_summary.json
- README_sensor_transition_context.txt
"""

from __future__ import annotations

import argparse
import bisect
import csv
import json
import random
import statistics
import sys
from array import array
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple


def parse_args():
    p = argparse.ArgumentParser(
        description="Analyze ARAS sensor changes around annotated activity transitions."
    )
    p.add_argument("--data-root", required=True,
                   help=r'ARAS folder containing HouseA and HouseB.')
    p.add_argument("--episodes-csv", required=True,
                   help="Experiment 02 aras_activity_episodes.csv")
    p.add_argument("--output-dir", default=r".\results\04_aras_sensor_transition_context")
    p.add_argument("--expected-days", type=int, default=30)
    p.add_argument("--rows-per-day", type=int, default=86400)
    p.add_argument("--expected-columns", type=int, default=22)
    p.add_argument("--window-seconds", default="1,5,30,60,300",
                   help="Comma-separated pre/post windows; maximum 300 recommended.")
    p.add_argument("--control-ratio", type=int, default=3,
                   help="Number of matched non-transition controls per transition.")
    p.add_argument("--control-exclusion-seconds", type=int, default=300,
                   help="Controls must be this far from all resident transitions.")
    p.add_argument("--seed", type=int, default=20261107)
    p.add_argument("--max-control-attempts", type=int, default=2000)
    return p.parse_args()


def read_episodes(path: Path):
    rows = []
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            rows.append({
                "house": row["house"],
                "resident": row["resident"],
                "episode_id": int(row["episode_id"]),
                "activity_code": int(row["activity_code"]),
                "start_global_second_0based": int(row["start_global_second_0based"]),
                "end_global_second_0based_inclusive": int(
                    row["end_global_second_0based_inclusive"]
                ),
                "duration_seconds": int(row["duration_seconds"]),
            })
    return rows


def load_house_data(house_dir: Path, expected_days: int, rows_per_day: int,
                    expected_columns: int):
    """
    Load compact arrays for sensor flips and resident activity labels.

    To limit memory use, raw sensor states are not retained. Instead the script
    stores one byte per sensor per second indicating whether that sensor changed
    state at that second. The initial row has no preceding observation, so its
    flip flag is zero.
    """
    sensor_flip_flags = [bytearray() for _ in range(20)]
    total_flip_counts = bytearray()
    active_sensor_counts = bytearray()
    resident_labels = [bytearray(), bytearray()]
    previous_sensor_values = None
    file_rows = []

    for day in range(1, expected_days + 1):
        file_path = house_dir / f"DAY_{day}.txt"
        if not file_path.is_file():
            # Permit lowercase file extension or case variation.
            matches = [
                p for p in house_dir.iterdir()
                if p.is_file() and p.stem.lower() == f"day_{day}"
                and p.suffix.lower() == ".txt"
            ]
            if len(matches) != 1:
                raise ValueError(f"Could not uniquely find DAY_{day}.txt in {house_dir}")
            file_path = matches[0]

        day_rows = 0
        with file_path.open("r", encoding="utf-8-sig") as f:
            for line_no, line in enumerate(f, start=1):
                if not line.strip():
                    raise ValueError(f"Blank row: {file_path.name}:{line_no}")
                parts = line.split()
                if len(parts) != expected_columns:
                    raise ValueError(
                        f"{file_path.name}:{line_no}: expected {expected_columns} "
                        f"columns, got {len(parts)}"
                    )
                try:
                    vals = [int(x) for x in parts]
                except ValueError as exc:
                    raise ValueError(
                        f"Non-integer value: {file_path.name}:{line_no}"
                    ) from exc

                sensors = vals[:20]
                if any(v not in (0, 1) for v in sensors):
                    raise ValueError(
                        f"Non-binary sensor value: {file_path.name}:{line_no}"
                    )

                active_sensor_counts.append(sum(sensors))
                if previous_sensor_values is None:
                    flips = [0] * 20
                else:
                    flips = [
                        1 if sensors[i] != previous_sensor_values[i] else 0
                        for i in range(20)
                    ]
                for i, flag in enumerate(flips):
                    sensor_flip_flags[i].append(flag)
                total_flip_counts.append(sum(flips))

                resident_labels[0].append(vals[20])
                resident_labels[1].append(vals[21])
                previous_sensor_values = sensors
                day_rows += 1

        if day_rows != rows_per_day:
            raise ValueError(
                f"{file_path.name}: expected {rows_per_day} rows, got {day_rows}"
            )
        file_rows.append({"day": day, "rows": day_rows})

    expected_total = expected_days * rows_per_day
    if len(total_flip_counts) != expected_total:
        raise ValueError(
            f"{house_dir.name}: expected {expected_total} total rows, "
            f"loaded {len(total_flip_counts)}"
        )

    # Prefix sum: prefix[k] equals total sensor flips at indices 0..k-1.
    prefix = array("Q", [0])
    running = 0
    for value in total_flip_counts:
        running += value
        prefix.append(running)

    return {
        "sensor_flip_flags": sensor_flip_flags,
        "total_flip_counts": total_flip_counts,
        "active_sensor_counts": active_sensor_counts,
        "resident_labels": resident_labels,
        "total_flip_prefix": prefix,
        "total_seconds": expected_total,
        "file_rows": file_rows,
    }


def total_flips(prefix, start_index: int, end_index_inclusive: int) -> int:
    if end_index_inclusive < start_index:
        return 0
    return int(prefix[end_index_inclusive + 1] - prefix[start_index])


def context_features(data, t: int, windows: List[int], sensor_prefix_width: int = 60):
    total = data["total_seconds"]
    max_w = max(windows)
    if t - max_w < 0 or t + max_w >= total:
        raise ValueError(f"Timestamp {t} lacks a complete +/-{max_w}s window.")

    prefix = data["total_flip_prefix"]
    flips = data["total_flip_counts"]
    active = data["active_sensor_counts"]
    per_sensor = data["sensor_flip_flags"]

    result = {
        "pseudo_boundary_global_second_0based": t,
        "active_sensors_before": int(active[t - 1]),
        "active_sensors_at_boundary": int(active[t]),
        "active_sensor_count_change_at_boundary": int(active[t]) - int(active[t - 1]),
        "boundary_sensor_flip_count": int(flips[t]),
    }

    # Pre/post totals for every requested window; the boundary second t is
    # deliberately reported separately rather than assigned to pre or post.
    for w in windows:
        pre_start, pre_end = t - w, t - 1
        post_start, post_end = t + 1, t + w
        result[f"sensor_flips_pre_{w}s"] = total_flips(
            prefix, pre_start, pre_end
        )
        result[f"sensor_flips_post_{w}s"] = total_flips(
            prefix, post_start, post_end
        )

    # Detailed sensor-specific changes over the 60 seconds strictly before
    # and after the pseudo-boundary.
    pre_start, pre_end = t - sensor_prefix_width, t - 1
    post_start, post_end = t + 1, t + sensor_prefix_width
    pre_unique = 0
    post_unique = 0
    for sensor_index, flags in enumerate(per_sensor, start=1):
        pre_count = sum(flags[pre_start:pre_end + 1])
        post_count = sum(flags[post_start:post_end + 1])
        result[f"S{sensor_index:02d}_pre60_flips"] = pre_count
        result[f"S{sensor_index:02d}_post60_flips"] = post_count
        if pre_count:
            pre_unique += 1
        if post_count:
            post_unique += 1
    result["unique_sensors_flipped_pre60"] = pre_unique
    result["unique_sensors_flipped_post60"] = post_unique
    return result


def nearest_event_distance(sorted_times: List[int], t: int) -> int:
    i = bisect.bisect_left(sorted_times, t)
    candidates = []
    if i < len(sorted_times):
        candidates.append(abs(sorted_times[i] - t))
    if i > 0:
        candidates.append(abs(sorted_times[i - 1] - t))
    return min(candidates) if candidates else 10**18


def choose_controls(event, sorted_event_times, rng, total_seconds,
                    rows_per_day, max_window, exclusion_seconds,
                    control_ratio, max_attempts, used_for_event):
    """Sample controls from the same day and clock-hour as the real transition."""
    t = event["transition_global_second_0based"]
    day_start = (t // rows_per_day) * rows_per_day
    second_of_day = t % rows_per_day
    hour_start = day_start + (second_of_day // 3600) * 3600
    hour_end = min(hour_start + 3599, day_start + rows_per_day - 1)

    low = max(hour_start, max_window)
    high = min(hour_end, total_seconds - max_window - 1)
    if high < low:
        return []

    accepted = []
    for _ in range(max_attempts):
        if len(accepted) >= control_ratio:
            break
        candidate = rng.randint(low, high)
        if candidate == t or candidate in used_for_event:
            continue
        if nearest_event_distance(sorted_event_times, candidate) <= exclusion_seconds:
            continue
        used_for_event.add(candidate)
        accepted.append(candidate)
    return accepted


def mean_or_none(values):
    return round(statistics.mean(values), 6) if values else None


def median_or_none(values):
    return round(statistics.median(values), 6) if values else None


def write_csv(path: Path, rows: List[dict], preferred_fields=None):
    if preferred_fields is None:
        preferred_fields = list(rows[0].keys()) if rows else []
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=preferred_fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    args = parse_args()
    data_root = Path(args.data_root).expanduser().resolve()
    episodes_path = Path(args.episodes_csv).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    windows = sorted(set(int(x.strip()) for x in args.window_seconds.split(",") if x.strip()))
    if not windows or any(w < 1 for w in windows):
        print("ERROR: --window-seconds must contain positive integers.", file=sys.stderr)
        return 2
    max_window = max(windows)
    if max_window < 60:
        print(
            "ERROR: The current sensor-specific summary requires a maximum window "
            "of at least 60 seconds. Include 60 or a larger value.",
            file=sys.stderr,
        )
        return 2
    if args.control_exclusion_seconds < max_window:
        print(
            "ERROR: --control-exclusion-seconds must be >= the maximum pre/post "
            "window so controls are outside transition windows.",
            file=sys.stderr,
        )
        return 2
    if args.control_ratio < 1:
        print("ERROR: --control-ratio must be at least 1.", file=sys.stderr)
        return 2
    if not data_root.is_dir():
        print(f"ERROR: Dataset folder not found: {data_root}", file=sys.stderr)
        return 2
    if not episodes_path.is_file():
        print(f"ERROR: Episode CSV not found: {episodes_path}", file=sys.stderr)
        return 2

    all_episodes = read_episodes(episodes_path)
    houses = sorted({e["house"] for e in all_episodes})
    residents = ("Resident1", "Resident2")
    rng = random.Random(args.seed)

    event_rows_all = []
    control_rows_all = []
    per_sensor_summary = []
    data_validation = {}
    summary_streams = {}
    skipped_edge_events = 0
    label_mismatches = []

    for house in houses:
        house_dir = data_root / house
        if not house_dir.is_dir():
            raise ValueError(f"Missing house folder: {house_dir}")

        print(f"Loading and validating {house} sensor streams...")
        data = load_house_data(
            house_dir, args.expected_days, args.rows_per_day, args.expected_columns
        )

        house_episodes = [e for e in all_episodes if e["house"] == house]
        grouped = defaultdict(list)
        for e in house_episodes:
            grouped[e["resident"]].append(e)
        for resident in grouped:
            grouped[resident].sort(key=lambda x: x["start_global_second_0based"])

        events = []
        for resident in residents:
            group = grouped.get(resident, [])
            for i in range(1, len(group)):
                prev_ep, curr_ep = group[i - 1], group[i]
                t = curr_ep["start_global_second_0based"]
                if t - max_window < 0 or t + max_window >= data["total_seconds"]:
                    skipped_edge_events += 1
                    continue
                event_id = f"{house}_{resident}_{len(events)+1:05d}"
                events.append({
                    "event_id": event_id,
                    "house": house,
                    "resident": resident,
                    "from_activity_code": prev_ep["activity_code"],
                    "to_activity_code": curr_ep["activity_code"],
                    "transition_global_second_0based": t,
                    "transition_day_number": t // args.rows_per_day + 1,
                    "transition_second_of_day_0based": t % args.rows_per_day,
                    "from_episode_duration_seconds": prev_ep["duration_seconds"],
                    "to_episode_duration_seconds": curr_ep["duration_seconds"],
                })

        events.sort(key=lambda x: x["transition_global_second_0based"])
        event_times = sorted(
            e["transition_global_second_0based"] for e in events
        )
        times_by_resident = {
            resident: sorted(
                e["transition_global_second_0based"]
                for e in events if e["resident"] == resident
            )
            for resident in residents
        }

        event_rows = []
        control_rows = []
        for event in events:
            t = event["transition_global_second_0based"]
            resident_idx = 0 if event["resident"] == "Resident1" else 1

            # Verify that the reconstructed transition agrees with raw labels.
            raw_from = int(data["resident_labels"][resident_idx][t - 1])
            raw_to = int(data["resident_labels"][resident_idx][t])
            if raw_from != event["from_activity_code"] or raw_to != event["to_activity_code"]:
                label_mismatches.append({
                    "event_id": event["event_id"],
                    "house": house,
                    "resident": event["resident"],
                    "timestamp": t,
                    "episode_from": event["from_activity_code"],
                    "raw_from": raw_from,
                    "episode_to": event["to_activity_code"],
                    "raw_to": raw_to,
                })
                continue

            other_resident = (
                "Resident2" if event["resident"] == "Resident1" else "Resident1"
            )
            other_dist = nearest_event_distance(times_by_resident[other_resident], t)
            features = context_features(data, t, windows)
            event_row = {
                **event,
                "sample_type": "transition",
                "raw_label_transition_verified": True,
                "other_resident_transition_within_60s": other_dist <= 60,
                "nearest_other_resident_transition_seconds": (
                    other_dist if other_dist < 10**18 else None
                ),
                **features,
            }
            event_rows.append(event_row)

            controls = choose_controls(
                event, event_times, rng, data["total_seconds"],
                args.rows_per_day, max_window, args.control_exclusion_seconds,
                args.control_ratio, args.max_control_attempts, set()
            )
            for c_index, control_t in enumerate(controls, start=1):
                control_features = context_features(data, control_t, windows)
                day = control_t // args.rows_per_day + 1
                second_day = control_t % args.rows_per_day
                control_row = {
                    "control_id": f"{event['event_id']}_C{c_index}",
                    "matched_event_id": event["event_id"],
                    "house": house,
                    "resident": event["resident"],
                    "sample_type": "matched_control",
                    "control_day_number": day,
                    "control_second_of_day_0based": second_day,
                    "control_hour": second_day // 3600,
                    "activity_code_at_control_time": int(
                        data["resident_labels"][resident_idx][control_t]
                    ),
                    "within_exclusion_distance_of_any_transition": False,
                    **control_features,
                }
                control_rows.append(control_row)

        if label_mismatches:
            print(f"WARNING: raw-label mismatches found so far: {len(label_mismatches)}")

        event_rows_all.extend(event_rows)
        control_rows_all.extend(control_rows)
        data_validation[house] = {
            "files_loaded": len(data["file_rows"]),
            "rows_loaded": data["total_seconds"],
            "transition_events_with_valid_raw_label_match": len(event_rows),
            "matched_controls_generated": len(control_rows),
            "transitions_in_household": len(events),
            "label_mismatches_in_household": sum(
                1 for x in label_mismatches if x["house"] == house
            ),
        }

        # Release this household's large arrays before loading the next house.
        del data

    if label_mismatches:
        mismatch_path = output_dir / "aras_raw_label_transition_mismatches.csv"
        write_csv(mismatch_path, label_mismatches)
        print(
            "ERROR: Episode transitions do not consistently match raw activity "
            "labels. Sensor-context outputs were not written."
        )
        print(f"See {mismatch_path}")
        return 1

    # Summaries by house, resident, and sample type.
    metric_names = [
        "boundary_sensor_flip_count",
        "sensor_flips_pre_5s", "sensor_flips_post_5s",
        "sensor_flips_pre_30s", "sensor_flips_post_30s",
        "sensor_flips_pre_60s", "sensor_flips_post_60s",
        "sensor_flips_pre_300s", "sensor_flips_post_300s",
        "active_sensors_before", "active_sensors_at_boundary",
        "unique_sensors_flipped_pre60", "unique_sensors_flipped_post60",
    ]
    # Respect custom window lists: summarize only columns actually generated.
    all_sample_rows = event_rows_all + control_rows_all
    metric_names = [
        name for name in metric_names
        if all_sample_rows and name in all_sample_rows[0]
    ]

    grouped_samples = defaultdict(list)
    for row in all_sample_rows:
        grouped_samples[(row["house"], row["resident"], row["sample_type"])].append(row)

    group_summary = []
    for key, rows in sorted(grouped_samples.items()):
        out = {
            "house": key[0],
            "resident": key[1],
            "sample_type": key[2],
            "sample_count": len(rows),
        }
        for metric in metric_names:
            vals = [float(r[metric]) for r in rows]
            out[f"{metric}_mean"] = mean_or_none(vals)
            out[f"{metric}_median"] = median_or_none(vals)
        group_summary.append(out)

    # Per-sensor, pre/post 60-second descriptive summaries.
    for (house, resident, sample_type), rows in sorted(grouped_samples.items()):
        for sensor_idx in range(1, 21):
            pre_key = f"S{sensor_idx:02d}_pre60_flips"
            post_key = f"S{sensor_idx:02d}_post60_flips"
            if pre_key not in rows[0]:
                continue
            pre_vals = [int(r[pre_key]) for r in rows]
            post_vals = [int(r[post_key]) for r in rows]
            per_sensor_summary.append({
                "house": house,
                "resident": resident,
                "sample_type": sample_type,
                "sensor_id": f"S{sensor_idx:02d}",
                "sample_count": len(rows),
                "mean_pre60_flips": mean_or_none(pre_vals),
                "median_pre60_flips": median_or_none(pre_vals),
                "mean_post60_flips": mean_or_none(post_vals),
                "median_post60_flips": median_or_none(post_vals),
                "proportion_with_any_pre60_flip": round(
                    sum(v > 0 for v in pre_vals) / len(pre_vals), 6
                ) if pre_vals else None,
                "proportion_with_any_post60_flip": round(
                    sum(v > 0 for v in post_vals) / len(post_vals), 6
                ) if post_vals else None,
            })

    # Paired descriptive differences: each transition versus the mean of its
    # matched controls. This is not yet an inferential statistical test.
    controls_by_event = defaultdict(list)
    for row in control_rows_all:
        controls_by_event[row["matched_event_id"]].append(row)

    paired_metrics = [
        "boundary_sensor_flip_count",
        "sensor_flips_pre_60s", "sensor_flips_post_60s",
        "sensor_flips_pre_300s", "sensor_flips_post_300s",
        "unique_sensors_flipped_pre60", "unique_sensors_flipped_post60",
    ]
    paired_rows = []
    for event in event_rows_all:
        matched = controls_by_event.get(event["event_id"], [])
        if not matched:
            continue
        out = {
            "event_id": event["event_id"],
            "house": event["house"],
            "resident": event["resident"],
            "from_activity_code": event["from_activity_code"],
            "to_activity_code": event["to_activity_code"],
            "matched_control_count": len(matched),
        }
        for metric in paired_metrics:
            if metric not in event:
                continue
            control_mean = statistics.mean(float(r[metric]) for r in matched)
            out[f"transition_{metric}"] = event[metric]
            out[f"control_mean_{metric}"] = round(control_mean, 6)
            out[f"transition_minus_control_{metric}"] = round(
                float(event[metric]) - control_mean, 6
            )
        paired_rows.append(out)

    event_fields = list(event_rows_all[0].keys()) if event_rows_all else []
    control_fields = list(control_rows_all[0].keys()) if control_rows_all else []

    write_csv(output_dir / "aras_transition_sensor_context.csv",
              event_rows_all, event_fields)
    write_csv(output_dir / "aras_control_sensor_context.csv",
              control_rows_all, control_fields)
    write_csv(output_dir / "aras_sensor_context_group_summary.csv",
              group_summary)
    write_csv(output_dir / "aras_sensor_specific_flip_summary.csv",
              per_sensor_summary)
    write_csv(output_dir / "aras_paired_event_control_differences.csv",
              paired_rows)

    summary = {
        "experiment": "04_aras_sensor_transition_context",
        "data_root": str(Path(args.data_root).expanduser().resolve()),
        "episodes_csv": str(episodes_path),
        "expected_days": args.expected_days,
        "rows_per_day": args.rows_per_day,
        "windows_seconds": windows,
        "control_ratio_requested": args.control_ratio,
        "control_exclusion_seconds": args.control_exclusion_seconds,
        "random_seed": args.seed,
        "transition_events_analyzed": len(event_rows_all),
        "matched_control_samples_generated": len(control_rows_all),
        "events_with_at_least_one_control": len(paired_rows),
        "events_without_controls": len(event_rows_all) - len(paired_rows),
        "events_skipped_near_recording_edges": skipped_edge_events,
        "raw_label_transition_mismatches": len(label_mismatches),
        "house_validation": data_validation,
        "interpretation_warning": (
            "ARAS sensors are shared ambient streams without individual sensor-event "
            "resident attribution. Control points are matched by household, day, "
            "and clock-hour and excluded from a neighborhood of any resident "
            "transition. Results are descriptive associations, not causal evidence. "
            "Annotated-label transition times are not independently verified "
            "physical activity boundaries."
        ),
        "outputs": [
            "aras_transition_sensor_context.csv",
            "aras_control_sensor_context.csv",
            "aras_sensor_context_group_summary.csv",
            "aras_sensor_specific_flip_summary.csv",
            "aras_paired_event_control_differences.csv",
            "aras_sensor_transition_context_summary.json",
            "README_sensor_transition_context.txt",
        ],
    }
    with (output_dir / "aras_sensor_transition_context_summary.json").open(
        "w", encoding="utf-8"
    ) as f:
        json.dump(summary, f, indent=2)

    readme = f"""EXPERIMENT 04 — ARAS SENSOR CONTEXT AROUND ANNOTATED TRANSITIONS

DATA
- Raw ARAS daily files are read-only.
- Episode boundaries come from Experiment 02 aras_activity_episodes.csv.
- Every transition timestamp is checked against the corresponding raw resident
  activity-label column at t-1 and t.

WINDOWS
- Requested pre/post windows in seconds: {windows}
- Pre-W: sensor changes at t-W through t-1.
- Boundary: sensor changes at t.
- Post-W: sensor changes at t+1 through t+W.
- The boundary second is reported separately from pre and post.

CONTROLS
- Requested matched controls per transition: {args.control_ratio}
- Matched within the same household, calendar day, and hour of day.
- Must be at least {args.control_exclusion_seconds} seconds from any resident
  activity transition in that household.
- Random seed: {args.seed}
- Controls are descriptive reference points, not independent experimental units.

IMPORTANT INTERPRETATION
ARAS provides shared ambient sensor streams. This analysis cannot attribute a
sensor change to an individual resident. It measures associations between
sensor-state changes and resident-specific annotated-label transitions.
It does not establish causality or perfect physical activity boundaries.

NO FILTERING
No activity episode is removed or smoothed. Short and long episodes remain.
"""
    (output_dir / "README_sensor_transition_context.txt").write_text(
        readme, encoding="utf-8"
    )

    print("\nEXPERIMENT 04 COMPLETED")
    print("=======================")
    print(f"Transition events analyzed: {len(event_rows_all):,}")
    print(f"Matched control samples: {len(control_rows_all):,}")
    print(f"Events with >=1 control: {len(paired_rows):,}")
    print(f"Events without controls: {len(event_rows_all) - len(paired_rows):,}")
    print(f"Events skipped near recording edges: {skipped_edge_events}")
    print(f"Raw-label transition mismatches: {len(label_mismatches)}")
    print(f"\nResults saved to: {output_dir}")
    print("Upload the CSV files and JSON summary for scientific interpretation.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
