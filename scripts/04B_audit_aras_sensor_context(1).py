#!/usr/bin/env python3
"""
Experiment 04B — Reproducible audit of ARAS sensor-transition context results
Windows 11 / Python 3.11 / Standard Library Only.

Reads the Experiment 04 CSV outputs and independently produces:
- transition vs control descriptive comparisons
- matched event-level differences with household-day cluster bootstrap CIs
- per-resident matched differences with day-cluster bootstrap CIs
- proximity to the other resident's transitions
- control-sampling and matching audit
- sensor-channel differences by household/resident
- machine-readable JSON report

This script does not read or modify the raw ARAS daily data.

Interpretation:
The data contain shared ambient sensor streams. The results describe temporal
associations around resident-specific annotated-label changes; they do not
identify which resident caused a sensor event or prove a physical activity
boundary.
"""

from __future__ import annotations

import argparse
import bisect
import csv
import json
import math
import random
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path


def args_parser():
    p = argparse.ArgumentParser(
        description="Audit and statistically summarize ARAS Experiment 04 outputs."
    )
    p.add_argument("--input-dir", required=True,
                   help="Experiment 04 output folder.")
    p.add_argument("--output-dir", default=r".\results\04B_aras_sensor_context_audit")
    p.add_argument("--expected-days", type=int, default=30)
    p.add_argument("--expected-controls-per-event", type=int, default=3)
    p.add_argument("--minimum-control-distance-seconds", type=int, default=300)
    p.add_argument("--bootstrap-repetitions", type=int, default=5000)
    p.add_argument("--seed", type=int, default=20261112)
    return p.parse_args()


def read_csv(path: Path):
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows, fields=None):
    if fields is None:
        fields = list(rows[0].keys()) if rows else []
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def to_int(row, key):
    try:
        return int(row[key])
    except (KeyError, TypeError, ValueError) as e:
        raise ValueError(f"Cannot parse integer field {key}: {row}") from e


def to_float(row, key):
    try:
        return float(row[key])
    except (KeyError, TypeError, ValueError) as e:
        raise ValueError(f"Cannot parse numeric field {key}: {row}") from e


def percentile(values, p):
    if not values:
        return None
    xs = sorted(values)
    if len(xs) == 1:
        return float(xs[0])
    pos = (len(xs) - 1) * p
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(xs[lo])
    frac = pos - lo
    return xs[lo] * (1 - frac) + xs[hi] * frac


def cluster_bootstrap_ci(rows, value_field, n_days, repetitions, seed):
    """
    Resample whole calendar-day clusters within each household.

    The implementation pre-aggregates cluster sums and counts. This avoids
    expanding every event value on every bootstrap repetition and keeps the
    standard-library implementation practical on Windows.
    """
    houses = sorted({r["house"] for r in rows})
    cluster_sums = {
        house: [0.0] * (n_days + 1) for house in houses
    }
    cluster_counts = {
        house: [0] * (n_days + 1) for house in houses
    }

    observed_sum = 0.0
    observed_count = 0
    for r in rows:
        house = r["house"]
        day = int(r["transition_day_number"])
        value = float(r[value_field])
        cluster_sums[house][day] += value
        cluster_counts[house][day] += 1
        observed_sum += value
        observed_count += 1

    if observed_count == 0:
        return None, None, None

    observed = observed_sum / observed_count
    rng = random.Random(seed)
    samples = []

    for _ in range(repetitions):
        total_sum = 0.0
        total_count = 0
        for house in houses:
            sums = cluster_sums[house]
            counts = cluster_counts[house]
            for _day_draw in range(n_days):
                day = rng.randint(1, n_days)
                total_sum += sums[day]
                total_count += counts[day]
        if total_count:
            samples.append(total_sum / total_count)

    return (
        observed,
        percentile(samples, 0.025),
        percentile(samples, 0.975),
    )

def main():
    args = args_parser()
    input_dir = Path(args.input_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    required = [
        "aras_transition_sensor_context.csv",
        "aras_control_sensor_context.csv",
        "aras_paired_event_control_differences.csv",
        "aras_sensor_specific_flip_summary.csv",
        "aras_sensor_transition_context_summary.json",
    ]
    missing = [f for f in required if not (input_dir / f).is_file()]
    if missing:
        print("ERROR: Missing Experiment 04 file(s):", file=sys.stderr)
        for f in missing:
            print("  -", f, file=sys.stderr)
        return 2

    events = read_csv(input_dir / "aras_transition_sensor_context.csv")
    controls = read_csv(input_dir / "aras_control_sensor_context.csv")
    paired = read_csv(input_dir / "aras_paired_event_control_differences.csv")
    sensors = read_csv(input_dir / "aras_sensor_specific_flip_summary.csv")
    with (input_dir / "aras_sensor_transition_context_summary.json").open(
        "r", encoding="utf-8"
    ) as f:
        source_summary = json.load(f)

    # Convert core fields to numeric types.
    for r in events:
        for k in [
            "transition_day_number", "transition_second_of_day_0based",
            "transition_global_second_0based", "from_activity_code",
            "to_activity_code", "boundary_sensor_flip_count",
            "nearest_other_resident_transition_seconds",
            "sensor_flips_pre_5s", "sensor_flips_post_5s",
            "sensor_flips_pre_30s", "sensor_flips_post_30s",
            "sensor_flips_pre_60s", "sensor_flips_post_60s",
            "sensor_flips_pre_300s", "sensor_flips_post_300s",
        ]:
            r[k] = int(float(r[k]))
        for k in ["other_resident_transition_within_60s", "raw_label_transition_verified"]:
            r[k] = str(r[k]).strip().lower() == "true"

    for r in controls:
        for k in [
            "control_day_number", "control_second_of_day_0based", "control_hour",
            "pseudo_boundary_global_second_0based", "boundary_sensor_flip_count",
            "sensor_flips_pre_5s", "sensor_flips_post_5s",
            "sensor_flips_pre_30s", "sensor_flips_post_30s",
            "sensor_flips_pre_60s", "sensor_flips_post_60s",
            "sensor_flips_pre_300s", "sensor_flips_post_300s",
        ]:
            r[k] = int(float(r[k]))

    for r in paired:
        for k in [
            "from_activity_code", "to_activity_code", "matched_control_count"
        ]:
            r[k] = int(float(r[k]))

    # Index transitions and validate control matching.
    event_by_id = {r["event_id"]: r for r in events}
    if len(event_by_id) != len(events):
        raise ValueError("Duplicate event_id in transition CSV.")

    controls_by_event = defaultdict(list)
    for c in controls:
        controls_by_event[c["matched_event_id"]].append(c)

    control_missing_event_ids = sorted(
        set(controls_by_event) - set(event_by_id)
    )
    unmatched_event_ids = sorted(
        set(event_by_id) - set(controls_by_event)
    )
    day_mismatches = []
    hour_mismatches = []
    control_count_mismatches = []
    for event_id, e in event_by_id.items():
        cs = controls_by_event.get(event_id, [])
        if len(cs) != args.expected_controls_per_event:
            control_count_mismatches.append({
                "event_id": event_id, "observed_controls": len(cs)
            })
        event_hour = e["transition_second_of_day_0based"] // 3600
        for c in cs:
            if c["house"] != e["house"] or c["resident"] != e["resident"]:
                day_mismatches.append({"event_id": event_id, "problem": "house/resident mismatch"})
            if c["control_day_number"] != e["transition_day_number"]:
                day_mismatches.append({"event_id": event_id, "problem": "calendar-day mismatch"})
            if c["control_hour"] != event_hour:
                hour_mismatches.append({
                    "event_id": event_id,
                    "event_hour": event_hour,
                    "control_hour": c["control_hour"],
                })

    # Reconstruct nearest distance of each control to any transition in its home.
    times_by_house = defaultdict(list)
    for e in events:
        times_by_house[e["house"]].append(e["transition_global_second_0based"])
    for h in times_by_house:
        times_by_house[h].sort()

    control_distances = []
    controls_by_time = Counter()
    for c in controls:
        h = c["house"]
        t = c["pseudo_boundary_global_second_0based"]
        times = times_by_house[h]
        i = bisect.bisect_left(times, t)
        candidates = []
        if i < len(times):
            candidates.append(abs(times[i] - t))
        if i > 0:
            candidates.append(abs(times[i - 1] - t))
        distance = min(candidates) if candidates else None
        control_distances.append(distance)
        controls_by_time[(h, t)] += 1

    duplicate_control_times = {
        "unique_household_time_points": len(controls_by_time),
        "rows_at_reused_times": sum(
            count for count in controls_by_time.values() if count > 1
        ),
        "unique_reused_time_points": sum(
            1 for count in controls_by_time.values() if count > 1
        ),
        "extra_rows_due_to_reuse": sum(
            count - 1 for count in controls_by_time.values() if count > 1
        ),
        "maximum_reuse_count": max(controls_by_time.values()) if controls_by_time else 0,
    }
    below_distance = [
        d for d in control_distances
        if d is not None and d <= args.minimum_control_distance_seconds
    ]

    # Basic transition vs control summary.
    metrics = [
        ("boundary_sensor_flip_count", "boundary_sensor_flip_count"),
        ("sensor_flips_pre_5s", "sensor_flips_pre_5s"),
        ("sensor_flips_post_5s", "sensor_flips_post_5s"),
        ("sensor_flips_pre_30s", "sensor_flips_pre_30s"),
        ("sensor_flips_post_30s", "sensor_flips_post_30s"),
        ("sensor_flips_pre_60s", "sensor_flips_pre_60s"),
        ("sensor_flips_post_60s", "sensor_flips_post_60s"),
        ("sensor_flips_pre_300s", "sensor_flips_pre_300s"),
        ("sensor_flips_post_300s", "sensor_flips_post_300s"),
    ]

    descriptive_rows = []
    for label, field in metrics:
        e_vals = [float(r[field]) for r in events]
        c_vals = [float(r[field]) for r in controls]
        descriptive_rows.append({
            "metric": label,
            "transition_n": len(e_vals),
            "transition_mean": round(statistics.mean(e_vals), 6),
            "transition_median": round(statistics.median(e_vals), 6),
            "control_n": len(c_vals),
            "control_mean": round(statistics.mean(c_vals), 6),
            "control_median": round(statistics.median(c_vals), 6),
            "mean_difference_transition_minus_control": round(
                statistics.mean(e_vals) - statistics.mean(c_vals), 6
            ),
            "mean_ratio_transition_over_control": round(
                statistics.mean(e_vals) / statistics.mean(c_vals), 6
            ) if statistics.mean(c_vals) else None,
        })

    # Construct event-level matched controls and paired binary boundary outcome.
    paired_map = {r["event_id"]: r for r in paired}
    pair_errors = []
    paired_for_bootstrap = []
    for e in events:
        p = paired_map.get(e["event_id"])
        cs = controls_by_event.get(e["event_id"], [])
        if p is None or not cs:
            pair_errors.append(e["event_id"])
            continue
        row = dict(p)
        row["house"] = e["house"]
        row["transition_day_number"] = e["transition_day_number"]
        row["resident"] = e["resident"]
        row["nearest_other_resident_transition_seconds"] = e[
            "nearest_other_resident_transition_seconds"
        ]
        row["other_resident_transition_within_60s"] = e[
            "other_resident_transition_within_60s"
        ]
        # Binary outcome difference: transition has any sensor flip vs average
        # proportion across its three matched control points.
        event_any = 1.0 if e["boundary_sensor_flip_count"] > 0 else 0.0
        control_any_rate = sum(
            1.0 if c["boundary_sensor_flip_count"] > 0 else 0.0 for c in cs
        ) / len(cs)
        row["paired_boundary_any_flip_difference"] = event_any - control_any_rate
        paired_for_bootstrap.append(row)

    difference_fields = [
        c for c in paired[0].keys() if c.startswith("transition_minus_control_")
    ]
    difference_fields.append("paired_boundary_any_flip_difference")

    bootstrap_rows = []
    for i, field in enumerate(difference_fields):
        if field not in paired_for_bootstrap[0]:
            continue
        # Pooled household-day clustered bootstrap.
        obs, lo, hi = cluster_bootstrap_ci(
            paired_for_bootstrap, field, args.expected_days,
            args.bootstrap_repetitions, args.seed + i
        )
        bootstrap_rows.append({
            "scope": "ALL_HOUSEHOLDS",
            "house": "ALL",
            "resident": "ALL",
            "metric": field,
            "n_events": len(paired_for_bootstrap),
            "mean_paired_difference": round(obs, 6),
            "cluster_bootstrap_95ci_lower": round(lo, 6),
            "cluster_bootstrap_95ci_upper": round(hi, 6),
            "bootstrap_repetitions": args.bootstrap_repetitions,
            "cluster_unit": "household-calendar-day; resampled within household",
        })

        # Per-house/resident clustered bootstrap.
        for (house, resident), subset in sorted(
            pd_group(paired_for_bootstrap, "house", "resident").items()
        ):
            obs_s, lo_s, hi_s = cluster_bootstrap_ci(
                subset, field, args.expected_days,
                args.bootstrap_repetitions,
                args.seed + i + sum(ord(x) for x in (house + resident))
            )
            bootstrap_rows.append({
                "scope": "HOUSEHOLD_RESIDENT",
                "house": house,
                "resident": resident,
                "metric": field,
                "n_events": len(subset),
                "mean_paired_difference": round(obs_s, 6),
                "cluster_bootstrap_95ci_lower": round(lo_s, 6),
                "cluster_bootstrap_95ci_upper": round(hi_s, 6),
                "bootstrap_repetitions": args.bootstrap_repetitions,
                "cluster_unit": "calendar-day within one household",
            })

    # Stratify annotated transitions by proximity to the other resident's change.
    proximity_groups = {
        "0_to_60_seconds": [],
        "61_to_300_seconds": [],
        "more_than_300_seconds": [],
    }
    for e in events:
        distance = e["nearest_other_resident_transition_seconds"]
        if distance <= 60:
            key = "0_to_60_seconds"
        elif distance <= 300:
            key = "61_to_300_seconds"
        else:
            key = "more_than_300_seconds"
        proximity_groups[key].append(e)

    proximity_rows = []
    for label, subset in proximity_groups.items():
        n = len(subset)
        proximity_rows.append({
            "other_resident_transition_proximity": label,
            "transition_count": n,
            "share_of_all_transitions": round(n / len(events), 6) if events else None,
            "mean_boundary_sensor_flip_count": round(
                statistics.mean(float(r["boundary_sensor_flip_count"]) for r in subset), 6
            ) if subset else None,
            "proportion_with_any_boundary_sensor_flip": round(
                sum(r["boundary_sensor_flip_count"] > 0 for r in subset) / n, 6
            ) if subset else None,
            "mean_sensor_flips_pre_60s": round(
                statistics.mean(float(r["sensor_flips_pre_60s"]) for r in subset), 6
            ) if subset else None,
            "mean_sensor_flips_post_60s": round(
                statistics.mean(float(r["sensor_flips_post_60s"]) for r in subset), 6
            ) if subset else None,
            "mean_sensor_flips_pre_300s": round(
                statistics.mean(float(r["sensor_flips_pre_300s"]) for r in subset), 6
            ) if subset else None,
            "mean_sensor_flips_post_300s": round(
                statistics.mean(float(r["sensor_flips_post_300s"]) for r in subset), 6
            ) if subset else None,
        })

    # Sensor-specific transition-minus-control changes by household/resident.
    sensor_lookup = defaultdict(dict)
    for r in sensors:
        sensor_lookup[(r["house"], r["resident"], r["sensor_id"])][
            r["sample_type"]
        ] = r
    sensor_delta_rows = []
    for key, types in sorted(sensor_lookup.items()):
        if "transition" not in types or "matched_control" not in types:
            continue
        t = types["transition"]
        c = types["matched_control"]
        sensor_delta_rows.append({
            "house": key[0],
            "resident": key[1],
            "sensor_id": key[2],
            "transition_sample_count": int(t["sample_count"]),
            "control_sample_count": int(c["sample_count"]),
            "pre60_transition_mean": float(t["mean_pre60_flips"]),
            "pre60_control_mean": float(c["mean_pre60_flips"]),
            "pre60_difference": float(t["mean_pre60_flips"]) - float(c["mean_pre60_flips"]),
            "post60_transition_mean": float(t["mean_post60_flips"]),
            "post60_control_mean": float(c["mean_post60_flips"]),
            "post60_difference": float(t["mean_post60_flips"]) - float(c["mean_post60_flips"]),
        })

    # Stream-level differences and bootstrap table.
    stream_rows = []
    for (house, resident), subset in sorted(
        pd_group(paired_for_bootstrap, "house", "resident").items()
    ):
        row = {
            "house": house,
            "resident": resident,
            "transition_count": len(subset),
        }
        for field in [
            "transition_minus_control_boundary_sensor_flip_count",
            "transition_minus_control_sensor_flips_pre_60s",
            "transition_minus_control_sensor_flips_post_60s",
            "transition_minus_control_sensor_flips_pre_300s",
            "transition_minus_control_sensor_flips_post_300s",
        ]:
            row[field + "_mean"] = round(
                statistics.mean(float(r[field]) for r in subset), 6
            )
        stream_rows.append(row)

    # Descriptive exact-boundary any-flip rates.
    event_any = sum(int(r["boundary_sensor_flip_count"] > 0) for r in events)
    control_any = sum(int(r["boundary_sensor_flip_count"] > 0) for r in controls)
    paired_binary = [float(r["paired_boundary_any_flip_difference"]) for r in paired_for_bootstrap]
    binary_boot = next(
        (r for r in bootstrap_rows
         if r["scope"] == "ALL_HOUSEHOLDS"
         and r["metric"] == "paired_boundary_any_flip_difference"),
        None
    )

    # Verify the paired event CSV covers all event identifiers.
    paired_ids = {r["event_id"] for r in paired}
    event_ids = set(event_by_id)

    report = {
        "experiment": "04B_aras_sensor_context_audit",
        "events": len(events),
        "controls": len(controls),
        "paired_event_rows": len(paired),
        "all_event_labels_verified": all(r["raw_label_transition_verified"] for r in events),
        "events_missing_controls": len(unmatched_event_ids),
        "controls_with_unknown_event_id": len(control_missing_event_ids),
        "paired_rows_missing": len(pair_errors),
        "control_day_or_resident_mismatches": len(day_mismatches),
        "control_hour_mismatches": len(hour_mismatches),
        "control_count_mismatches": len(control_count_mismatches),
        "control_samples_at_or_within_minimum_exclusion_distance": len(below_distance),
        "minimum_observed_control_distance_to_any_transition_seconds":
            min(control_distances) if control_distances else None,
        "control_timestamp_reuse": duplicate_control_times,
        "exact_boundary_sensor_flip": {
            "transition_events_with_any_flip": event_any,
            "transition_events_total": len(events),
            "transition_rate": event_any / len(events) if events else None,
            "control_rows_with_any_flip": control_any,
            "control_rows_total": len(controls),
            "control_rate": control_any / len(controls) if controls else None,
            "raw_rate_ratio": (
                (event_any / len(events)) / (control_any / len(controls))
                if control_any and events and controls else None
            ),
            "paired_event_minus_mean_control_rate_difference":
                statistics.mean(paired_binary) if paired_binary else None,
            "cluster_bootstrap_95ci": (
                [binary_boot["cluster_bootstrap_95ci_lower"],
                 binary_boot["cluster_bootstrap_95ci_upper"]]
                if binary_boot else None
            ),
        },
        "proximity_to_other_resident_transition": proximity_rows,
        "source_run_summary": source_summary,
        "interpretation_warning": (
            "These are descriptive temporal associations. ARAS sensor streams are "
            "shared and do not assign each sensor event to a resident. A nearby "
            "other-resident transition may explain some household-level sensor "
            "changes. Activity labels are annotation boundaries, not independently "
            "verified physical activity boundaries. The cluster bootstrap resamples "
            "days within only two observed households and cannot establish "
            "generalization to a population of homes."
        ),
        "outputs": [
            "aras04B_descriptive_transition_control.csv",
            "aras04B_cluster_bootstrap_effects.csv",
            "aras04B_stream_effects.csv",
            "aras04B_other_resident_proximity.csv",
            "aras04B_sensor_channel_differences.csv",
            "aras04B_audit_report.json",
            "README_04B_audit.txt",
        ],
    }

    write_csv(output_dir / "aras04B_descriptive_transition_control.csv",
              descriptive_rows)
    write_csv(output_dir / "aras04B_cluster_bootstrap_effects.csv",
              bootstrap_rows)
    write_csv(output_dir / "aras04B_stream_effects.csv", stream_rows)
    write_csv(output_dir / "aras04B_other_resident_proximity.csv",
              proximity_rows)
    write_csv(output_dir / "aras04B_sensor_channel_differences.csv",
              sensor_delta_rows)

    with (output_dir / "aras04B_audit_report.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    readme = f"""EXPERIMENT 04B — SENSOR CONTEXT AUDIT

Source: Experiment 04 outputs
Events: {len(events)}
Controls: {len(controls)}
Bootstrap repetitions: {args.bootstrap_repetitions}
Random seed: {args.seed}
Cluster bootstrap: household-calendar-day, resampled within each household.

The script checks:
- All transition event IDs and their matched controls.
- Same household, calendar day and hour matching.
- Control distance from any resident transition.
- Reused control timestamps.
- Exact-boundary sensor flip rate.
- Transition-minus-control differences.
- Day-cluster bootstrap intervals.
- Proximity to the other resident's transition.
- Sensor-channel differences by household and resident.

Interpretation:
These analyses are descriptive associations, not causal evidence.
ARAS sensor streams are shared, not resident-attributed. Only two houses are
available, so cluster bootstrap intervals describe uncertainty across observed
household-days and do not justify generalization to all homes.
"""
    (output_dir / "README_04B_audit.txt").write_text(readme, encoding="utf-8")

    audit_ok = (
        len(unmatched_event_ids) == 0
        and len(control_missing_event_ids) == 0
        and len(pair_errors) == 0
        and len(day_mismatches) == 0
        and len(hour_mismatches) == 0
        and len(control_count_mismatches) == 0
        and len(below_distance) == 0
        and paired_ids == event_ids
    )

    print("\nEXPERIMENT 04B COMPLETED")
    print("========================")
    print(f"Events: {len(events):,}")
    print(f"Controls: {len(controls):,}")
    print(f"Controls reused at duplicate timestamps: "
          f"{duplicate_control_times['extra_rows_due_to_reuse']}")
    print(f"Transition events with a sensor flip at exact second: {event_any}/{len(events)}")
    print(f"Controls with a sensor flip at exact second: {control_any}/{len(controls)}")
    print(f"Control day/hour mismatches: {len(day_mismatches) + len(hour_mismatches)}")
    print(f"Controls violating >{args.minimum_control_distance_seconds}s exclusion: {len(below_distance)}")
    print(f"Audit status: {'PASS' if audit_ok else 'CHECK WARNINGS'}")
    print(f"\nOutputs: {output_dir}")
    return 0 if audit_ok else 1


def pd_group(rows, *keys):
    """Small standard-library replacement for DataFrame groupby."""
    grouped = defaultdict(list)
    for row in rows:
        grouped[tuple(row[k] for k in keys)].append(row)
    return grouped


if __name__ == "__main__":
    raise SystemExit(main())
