#!/usr/bin/env python3
"""
Experiment 03 — Audit and summarize ARAS temporal outputs
Windows 11 / Python 3.11 / Python standard library only.

Input folder must contain:
  aras_activity_episodes.csv
  aras_daily_transition_counts.csv
  aras_episode_duration_summary.csv
  aras_temporal_analysis_summary.json

This script does NOT reread or modify the original ARAS data.
It independently reconstructs transitions from the episode sequence, fixes the
per-resident transition-count summary issue from Experiment 02, fills zero-
transition days, checks episode continuity, and exports duration/transition
diagnostics.

Important:
An episode is a contiguous run of an annotated activity label. First and last
episodes in each resident stream are censored by the observation window:
their true physical onset/offset may lie outside the 30-day recording period.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path


def parse_args():
    p = argparse.ArgumentParser(
        description="Audit existing ARAS Experiment 02 outputs."
    )
    p.add_argument(
        "--input-dir",
        required=True,
        help=r'Folder containing Experiment 02 CSV/JSON outputs, e.g. ".\results\02_aras_temporal_analysis"',
    )
    p.add_argument(
        "--output-dir",
        default=r".\results\03_aras_temporal_audit",
        help="Folder for corrected summaries and diagnostics.",
    )
    p.add_argument("--expected-days", type=int, default=30)
    p.add_argument("--seconds-per-day", type=int, default=86400)
    p.add_argument("--short-threshold-seconds", type=int, default=120)
    p.add_argument("--long-threshold-seconds", type=int, default=86400)
    return p.parse_args()


def read_csv(path: Path):
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, fieldnames, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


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
    return float(xs[lo] * (1 - frac) + xs[hi] * frac)


def as_int(row, key):
    try:
        return int(row[key])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid integer in column {key!r}: {row}") from exc


def main():
    args = parse_args()
    input_dir = Path(args.input_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    required = [
        "aras_activity_episodes.csv",
        "aras_daily_transition_counts.csv",
        "aras_episode_duration_summary.csv",
        "aras_temporal_analysis_summary.json",
    ]
    missing = [name for name in required if not (input_dir / name).is_file()]
    if missing:
        print("ERROR: Missing required Experiment 02 output(s):", file=sys.stderr)
        for name in missing:
            print(f"  - {name}", file=sys.stderr)
        return 2

    episodes_raw = read_csv(input_dir / "aras_activity_episodes.csv")
    daily_raw = read_csv(input_dir / "aras_daily_transition_counts.csv")
    duration_raw = read_csv(input_dir / "aras_episode_duration_summary.csv")
    with (input_dir / "aras_temporal_analysis_summary.json").open(
        "r", encoding="utf-8"
    ) as f:
        old_summary = json.load(f)

    episodes = []
    errors = []
    for row in episodes_raw:
        e = {
            "house": row["house"],
            "resident": row["resident"],
            "episode_id": as_int(row, "episode_id"),
            "activity_code": as_int(row, "activity_code"),
            "start_day_number": as_int(row, "start_day_number"),
            "start_second_of_day_0based": as_int(row, "start_second_of_day_0based"),
            "end_day_number": as_int(row, "end_day_number"),
            "end_second_of_day_0based_inclusive": as_int(
                row, "end_second_of_day_0based_inclusive"
            ),
            "start_global_second_0based": as_int(row, "start_global_second_0based"),
            "end_global_second_0based_inclusive": as_int(
                row, "end_global_second_0based_inclusive"
            ),
            "duration_seconds": as_int(row, "duration_seconds"),
        }
        episodes.append(e)

    expected_total_seconds = args.expected_days * args.seconds_per_day
    grouped = defaultdict(list)
    for e in episodes:
        grouped[(e["house"], e["resident"])].append(e)

    # Sort, test interval arithmetic, and verify coverage of the observed stream.
    stream_rows = []
    transitions = []
    transition_counts = Counter()
    transition_source_counts = Counter()
    daily_computed = Counter()
    long_rows = []
    short_rows = []
    censored_rows = []
    continuity_checks = {}

    for (house, resident), group in sorted(grouped.items()):
        group.sort(key=lambda x: x["start_global_second_0based"])
        n = len(group)
        durations = [e["duration_seconds"] for e in group]
        stream_key = (house, resident)

        for idx, e in enumerate(group):
            expected_duration = (
                e["end_global_second_0based_inclusive"]
                - e["start_global_second_0based"]
                + 1
            )
            if e["duration_seconds"] != expected_duration:
                errors.append(
                    f"{house}/{resident} episode {e['episode_id']}: duration does "
                    f"not equal inclusive end-start+1."
                )

            expected_start = (
                (e["start_day_number"] - 1) * args.seconds_per_day
                + e["start_second_of_day_0based"]
            )
            expected_end = (
                (e["end_day_number"] - 1) * args.seconds_per_day
                + e["end_second_of_day_0based_inclusive"]
            )
            if e["start_global_second_0based"] != expected_start:
                errors.append(
                    f"{house}/{resident} episode {e['episode_id']}: start global "
                    f"second is inconsistent with day/second fields."
                )
            if e["end_global_second_0based_inclusive"] != expected_end:
                errors.append(
                    f"{house}/{resident} episode {e['episode_id']}: end global "
                    f"second is inconsistent with day/second fields."
                )

            if idx > 0:
                prev = group[idx - 1]
                expected_next_start = prev["end_global_second_0based_inclusive"] + 1
                if e["start_global_second_0based"] != expected_next_start:
                    errors.append(
                        f"{house}/{resident}: gap/overlap between episode "
                        f"{prev['episode_id']} and {e['episode_id']}."
                    )
                from_code = prev["activity_code"]
                to_code = e["activity_code"]
                if from_code == to_code:
                    errors.append(
                        f"{house}/{resident}: adjacent episodes {prev['episode_id']} "
                        f"and {e['episode_id']} have the same activity code."
                    )

                transition_time = e["start_global_second_0based"]
                transition_day = transition_time // args.seconds_per_day + 1
                transitions.append({
                    "house": house,
                    "resident": resident,
                    "from_activity_code": from_code,
                    "to_activity_code": to_code,
                    "transition_global_second_0based": transition_time,
                    "transition_day_number": transition_day,
                })
                transition_counts[(house, resident, from_code, to_code)] += 1
                transition_source_counts[(house, resident, from_code)] += 1
                daily_computed[(house, resident, transition_day)] += 1

        # First and last episodes touch the 30-day observation window limits.
        first = group[0]
        last = group[-1]
        if first["start_global_second_0based"] == 0:
            censored_rows.append({
                "house": house, "resident": resident,
                "censoring": "left-censored",
                "activity_code": first["activity_code"],
                "start_global_second_0based": first["start_global_second_0based"],
                "end_global_second_0based_inclusive":
                    first["end_global_second_0based_inclusive"],
                "duration_seconds": first["duration_seconds"],
                "interpretation": "Episode may have started before observation began.",
            })
        if last["end_global_second_0based_inclusive"] == expected_total_seconds - 1:
            censored_rows.append({
                "house": house, "resident": resident,
                "censoring": "right-censored",
                "activity_code": last["activity_code"],
                "start_global_second_0based": last["start_global_second_0based"],
                "end_global_second_0based_inclusive":
                    last["end_global_second_0based_inclusive"],
                "duration_seconds": last["duration_seconds"],
                "interpretation": "Episode may have continued after observation ended.",
            })

        for e in group:
            if e["duration_seconds"] <= args.short_threshold_seconds:
                short_rows.append({
                    **e,
                    "duration_minutes": round(e["duration_seconds"] / 60, 4),
                    "flag": f"short_le_{args.short_threshold_seconds}s",
                })
            if e["duration_seconds"] >= args.long_threshold_seconds:
                long_rows.append({
                    **e,
                    "duration_hours": round(e["duration_seconds"] / 3600, 4),
                    "duration_days": round(e["duration_seconds"] / args.seconds_per_day, 4),
                    "flag": f"long_ge_{args.long_threshold_seconds}s",
                })

        first_start = first["start_global_second_0based"]
        last_end = last["end_global_second_0based_inclusive"]
        duration_sum = sum(durations)
        contiguous = (
            first_start == 0
            and last_end == expected_total_seconds - 1
            and duration_sum == expected_total_seconds
        )
        continuity_checks[f"{house}/{resident}"] = {
            "episode_count": n,
            "transition_count_recomputed": n - 1,
            "duration_sum_seconds": duration_sum,
            "expected_duration_seconds": expected_total_seconds,
            "starts_at_observation_boundary": first_start == 0,
            "ends_at_observation_boundary": last_end == expected_total_seconds - 1,
            "continuous_full_coverage": contiguous,
        }
        stream_rows.append({
            "house": house,
            "resident": resident,
            "episodes": n,
            "transitions_corrected": n - 1,
            "episodes_per_day": round(n / args.expected_days, 4),
            "transitions_per_day": round((n - 1) / args.expected_days, 4),
            "mean_duration_seconds": round(statistics.mean(durations), 4),
            "median_duration_seconds": round(statistics.median(durations), 4),
            "p25_duration_seconds": round(percentile(durations, 0.25), 4),
            "p75_duration_seconds": round(percentile(durations, 0.75), 4),
            "p90_duration_seconds": round(percentile(durations, 0.90), 4),
            "episodes_le_short_threshold": sum(
                d <= args.short_threshold_seconds for d in durations
            ),
            "episodes_ge_long_threshold": sum(
                d >= args.long_threshold_seconds for d in durations
            ),
            "duration_sum_seconds": duration_sum,
            "continuous_full_coverage": contiguous,
        })

    # Read daily rows and fill all omitted zero-transition days.
    daily_input = {}
    for row in daily_raw:
        key = (
            row["house"],
            row["resident"],
            as_int(row, "day_number"),
        )
        if key in daily_input:
            errors.append(f"Duplicate daily transition record: {key}")
        daily_input[key] = as_int(row, "transition_count")

    houses_residents = sorted(grouped.keys())
    daily_complete_rows = []
    daily_mismatch_count = 0
    for house, resident in houses_residents:
        for day in range(1, args.expected_days + 1):
            key = (house, resident, day)
            reported = daily_input.get(key, 0)
            recomputed = daily_computed.get(key, 0)
            if reported != recomputed:
                daily_mismatch_count += 1
                errors.append(
                    f"Daily transition mismatch for {house}/{resident}/day {day}: "
                    f"reported={reported}, recomputed={recomputed}."
                )
            daily_complete_rows.append({
                "house": house,
                "resident": resident,
                "day_number": day,
                "transition_count": recomputed,
                "was_omitted_as_zero_in_original_daily_file": key not in daily_input,
            })

    # Detailed transition table with unconditional and conditional probabilities.
    transition_rows = []
    stream_transition_totals = Counter()
    for (house, resident, from_code, to_code), count in transition_counts.items():
        stream_transition_totals[(house, resident)] += count

    for key, count in sorted(transition_counts.items()):
        house, resident, from_code, to_code = key
        total_stream = stream_transition_totals[(house, resident)]
        total_from = transition_source_counts[(house, resident, from_code)]
        transition_rows.append({
            "house": house,
            "resident": resident,
            "from_activity_code": from_code,
            "to_activity_code": to_code,
            "transition_count": count,
            "share_of_stream_transitions": round(count / total_stream, 8) if total_stream else 0,
            "conditional_probability_given_from_code":
                round(count / total_from, 8) if total_from else 0,
        })

    # Pooled (code-pair-only) summary, useful as a descriptive overview only.
    pooled = Counter()
    for (house, resident, from_code, to_code), count in transition_counts.items():
        pooled[(from_code, to_code)] += count
    pooled_rows = [
        {
            "from_activity_code": a,
            "to_activity_code": b,
            "transition_count_across_all_streams": count,
            "share_of_all_transitions": round(count / sum(pooled.values()), 8),
        }
        for (a, b), count in sorted(pooled.items(), key=lambda item: (-item[1], item[0]))
    ]

    # Compare duration-summary aggregation to episode-level aggregation.
    duration_lookup = {
        (r["house"], r["resident"], as_int(r, "activity_code")): r
        for r in duration_raw
    }
    grouped_episode_codes = defaultdict(list)
    for e in episodes:
        grouped_episode_codes[(e["house"], e["resident"], e["activity_code"])].append(
            e["duration_seconds"]
        )

    duration_validation = []
    for key, values in sorted(grouped_episode_codes.items()):
        old = duration_lookup.get(key)
        count_matches = old is not None and as_int(old, "episode_count") == len(values)
        seconds_match = (
            old is not None
            and as_int(old, "total_labeled_seconds") == sum(values)
        )
        duration_validation.append({
            "house": key[0],
            "resident": key[1],
            "activity_code": key[2],
            "episode_count_matches": count_matches,
            "total_seconds_matches": seconds_match,
        })
        if not count_matches or not seconds_match:
            errors.append(f"Duration summary mismatch for {key}.")

    # Check the old JSON's per-stream transition summary and report corrected values.
    old_streams = old_summary.get("streams", {})
    old_summary_comparison = []
    corrected_stream_lookup = {
        f"{r['house']}/{r['resident']}": r for r in stream_rows
    }
    for key, corrected in corrected_stream_lookup.items():
        previous = old_streams.get(key, {})
        old_value = previous.get("transitions")
        old_summary_comparison.append({
            "stream": key,
            "old_json_transition_value": old_value,
            "corrected_transition_value": corrected["transitions_corrected"],
            "old_value_matches_corrected": old_value == corrected["transitions_corrected"],
        })

    # Output reports.
    write_csv(
        output_dir / "aras_corrected_stream_summary.csv",
        list(stream_rows[0].keys()) if stream_rows else [],
        stream_rows,
    )
    write_csv(
        output_dir / "aras_transition_pairs_by_stream.csv",
        [
            "house", "resident", "from_activity_code", "to_activity_code",
            "transition_count", "share_of_stream_transitions",
            "conditional_probability_given_from_code",
        ],
        transition_rows,
    )
    write_csv(
        output_dir / "aras_transition_pairs_pooled.csv",
        [
            "from_activity_code", "to_activity_code",
            "transition_count_across_all_streams", "share_of_all_transitions",
        ],
        pooled_rows,
    )
    write_csv(
        output_dir / "aras_daily_transition_counts_complete.csv",
        [
            "house", "resident", "day_number", "transition_count",
            "was_omitted_as_zero_in_original_daily_file",
        ],
        daily_complete_rows,
    )
    write_csv(
        output_dir / "aras_short_episodes_review.csv",
        [
            "house", "resident", "episode_id", "activity_code",
            "start_day_number", "start_second_of_day_0based",
            "end_day_number", "end_second_of_day_0based_inclusive",
            "start_global_second_0based", "end_global_second_0based_inclusive",
            "duration_seconds", "duration_minutes", "flag",
        ],
        short_rows,
    )
    write_csv(
        output_dir / "aras_long_episodes_review.csv",
        [
            "house", "resident", "episode_id", "activity_code",
            "start_day_number", "start_second_of_day_0based",
            "end_day_number", "end_second_of_day_0based_inclusive",
            "start_global_second_0based", "end_global_second_0based_inclusive",
            "duration_seconds", "duration_hours", "duration_days", "flag",
        ],
        long_rows,
    )
    write_csv(
        output_dir / "aras_boundary_censored_episodes.csv",
        [
            "house", "resident", "censoring", "activity_code",
            "start_global_second_0based", "end_global_second_0based_inclusive",
            "duration_seconds", "interpretation",
        ],
        censored_rows,
    )

    total_transitions = sum(transition_counts.values())
    total_episodes = len(episodes)
    total_expected_streams = len(grouped)
    daily_reported_total = sum(as_int(r, "transition_count") for r in daily_raw)
    all_streams_contiguous = all(
        v["continuous_full_coverage"] for v in continuity_checks.values()
    )

    report = {
        "experiment": "03_aras_temporal_output_audit",
        "input_dir": str(input_dir),
        "output_dir": str(output_dir),
        "episodes_total": total_episodes,
        "resident_streams": total_expected_streams,
        "transitions_recomputed_from_episode_sequence": total_transitions,
        "transitions_expected_from_episode_counts": total_episodes - total_expected_streams,
        "daily_transition_file_reported_total": daily_reported_total,
        "daily_transition_mismatches": daily_mismatch_count,
        "episodes_le_short_threshold": len(short_rows),
        "short_threshold_seconds": args.short_threshold_seconds,
        "episodes_ge_long_threshold": len(long_rows),
        "long_threshold_seconds": args.long_threshold_seconds,
        "boundary_censored_episode_records": len(censored_rows),
        "distinct_transition_pairs_by_stream": len(transition_rows),
        "distinct_pooled_activity_code_pairs": len(pooled_rows),
        "duration_summary_groups_checked": len(duration_validation),
        "duration_summary_groups_all_match": all(
            r["episode_count_matches"] and r["total_seconds_matches"]
            for r in duration_validation
        ),
        "all_streams_have_contiguous_full_coverage": all_streams_contiguous,
        "old_summary_transition_field_comparison": old_summary_comparison,
        "stream_continuity_checks": continuity_checks,
        "validation_errors": errors,
        "interpretation_warning": (
            "Episodes are contiguous annotated-label runs. The first episode in "
            "each stream is left-censored and the last is right-censored by the "
            "recording window. Long or short labels are flagged, not automatically "
            "removed. These intervals are not independently verified physical "
            "activity boundaries."
        ),
        "outputs": [
            "aras_corrected_stream_summary.csv",
            "aras_transition_pairs_by_stream.csv",
            "aras_transition_pairs_pooled.csv",
            "aras_daily_transition_counts_complete.csv",
            "aras_short_episodes_review.csv",
            "aras_long_episodes_review.csv",
            "aras_boundary_censored_episodes.csv",
            "aras_temporal_audit_summary.json",
        ],
    }

    with (output_dir / "aras_temporal_audit_summary.json").open(
        "w", encoding="utf-8"
    ) as f:
        json.dump(report, f, indent=2)

    print("\nARAS TEMPORAL OUTPUT AUDIT")
    print("==========================")
    print(f"Episodes: {total_episodes:,}")
    print(f"Transitions reconstructed: {total_transitions:,}")
    print(f"Transitions in daily file: {daily_reported_total:,}")
    print(f"Daily mismatches: {daily_mismatch_count}")
    print(f"Short episodes (<= {args.short_threshold_seconds}s): {len(short_rows):,}")
    print(f"Long episodes (>= {args.long_threshold_seconds}s): {len(long_rows):,}")
    print(f"Boundary-censored episode records: {len(censored_rows)}")
    print(f"Continuous full coverage: {all_streams_contiguous}")
    print(f"Validation errors: {len(errors)}")
    print(f"\nResults written to: {output_dir}")

    if errors:
        print("\nInspect aras_temporal_audit_summary.json for validation errors.")
        return 1
    print("\nAll structural consistency checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
