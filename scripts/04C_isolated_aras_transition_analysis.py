#!/usr/bin/env python3
"""
Experiment 04C — Isolated ARAS transition robustness analysis
Windows 11 / Python 3.11 / standard library only.

Primary event subset:
- Focal transition has no OTHER transition (same resident or other resident)
  within +/- isolation-radius seconds. Default radius is 600 seconds because
  the sensor context covers +/-300 seconds; this also avoids overlapping
  transition-context windows.

Matched control:
- Same house, same target resident, same activity code as the state immediately
  before the focal transition.
- Target resident remains in that state over the complete +/-300s window.
- Neither resident has a transition within +/-300s of the control center.
- Control timestamps are unique within the house and their +/-300s windows
  cannot overlap other selected control windows.

Matching fallback order (all levels retain resident and activity-state matching):
1. Same day + same 3-hour time bin.
2. Same day, any time bin.
3. Any day + same 3-hour time bin.
4. Any day/time.

The script reports matching tier and unmatched events. It does not silently
substitute a different activity state.

Caution: ARAS provides shared ambient sensor streams; this does not attribute
sensor events to individual residents. Labels are annotated states, not
independently verified physical activity boundaries.

Outputs:
- aras04C_isolated_transition_events.csv
- aras04C_nonisolated_transition_events.csv
- aras04C_matched_stable_controls.csv
- aras04C_paired_transition_control.csv
- aras04C_matching_coverage.csv
- aras04C_summary.json
- README_04C.txt
"""

from __future__ import annotations
import argparse
import bisect
import csv
import json
import random
import statistics
import sys
from collections import defaultdict, Counter
from pathlib import Path

BIN_SECONDS = 10800  # three-hour bins


def arguments():
    p = argparse.ArgumentParser(
        description="Isolated and activity-state-matched ARAS transition analysis."
    )
    p.add_argument("--data-root", required=True)
    p.add_argument("--episodes-csv", required=True)
    p.add_argument("--output-dir", default=r".\results\04C_aras_isolated_transition_audit")
    p.add_argument("--expected-days", type=int, default=30)
    p.add_argument("--rows-per-day", type=int, default=86400)
    p.add_argument("--expected-columns", type=int, default=22)
    p.add_argument("--context-window-seconds", type=int, default=300)
    p.add_argument("--isolation-radius-seconds", type=int, default=600)
    p.add_argument("--controls-per-event", type=int, default=1)
    p.add_argument("--seed", type=int, default=20261113)
    return p.parse_args()


def load_episodes(path):
    required = {
        "house", "resident", "episode_id", "activity_code",
        "start_global_second_0based", "end_global_second_0based_inclusive",
        "duration_seconds",
    }
    result = []
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Episode CSV missing columns: {sorted(missing)}")
        for r in reader:
            result.append({
                "house": r["house"],
                "resident": r["resident"],
                "episode_id": int(r["episode_id"]),
                "activity_code": int(r["activity_code"]),
                "start": int(r["start_global_second_0based"]),
                "end": int(r["end_global_second_0based_inclusive"]),
                "duration": int(r["duration_seconds"]),
            })
    return result


def load_raw_house(folder, days, rows_per_day, expected_columns):
    flips = bytearray()
    active = bytearray()
    labels = {"Resident1": bytearray(), "Resident2": bytearray()}
    previous = None
    for day in range(1, days + 1):
        paths = [
            p for p in folder.iterdir()
            if p.is_file() and p.stem.lower() == f"day_{day}"
            and p.suffix.lower() == ".txt"
        ]
        if len(paths) != 1:
            raise ValueError(f"Expected exactly one DAY_{day}.txt in {folder}")
        path = paths[0]
        count = 0
        with path.open("r", encoding="utf-8-sig") as f:
            for line_no, line in enumerate(f, 1):
                values_text = line.split()
                if len(values_text) != expected_columns:
                    raise ValueError(
                        f"{path.name}:{line_no}: expected {expected_columns} columns"
                    )
                try:
                    values = [int(v) for v in values_text]
                except ValueError as exc:
                    raise ValueError(f"Non-integer: {path.name}:{line_no}") from exc
                sensors = values[:20]
                if any(v not in (0, 1) for v in sensors):
                    raise ValueError(f"Non-binary sensor: {path.name}:{line_no}")
                flip_count = 0 if previous is None else sum(
                    sensors[i] != previous[i] for i in range(20)
                )
                flips.append(flip_count)
                active.append(sum(sensors))
                labels["Resident1"].append(values[20])
                labels["Resident2"].append(values[21])
                previous = sensors
                count += 1
        if count != rows_per_day:
            raise ValueError(f"{path.name}: expected {rows_per_day} rows; found {count}")
    total = days * rows_per_day
    if not (len(flips) == len(active) == len(labels["Resident1"]) ==
            len(labels["Resident2"]) == total):
        raise ValueError(f"Incorrect total rows in {folder}")
    return {"flips": flips, "active": active, "labels": labels, "total": total}


def merge_intervals(intervals):
    if not intervals:
        return []
    merged = []
    for start, end in sorted(intervals):
        if not merged or start > merged[-1][1] + 1:
            merged.append([start, end])
        else:
            merged[-1][1] = max(merged[-1][1], end)
    return [(a, b) for a, b in merged]


def subtract_intervals(start, end, forbidden):
    if start > end:
        return []
    result = []
    cursor = start
    for f_start, f_end in forbidden:
        if f_end < cursor:
            continue
        if f_start > end:
            break
        if f_start > cursor:
            result.append((cursor, min(end, f_start - 1)))
        cursor = max(cursor, f_end + 1)
        if cursor > end:
            break
    if cursor <= end:
        result.append((cursor, end))
    return result


def build_stable_index(house_episodes, rows_per_day, total, window):
    """
    Stable control centers are at least W seconds inside the target resident's
    episode and outside +/-W of every other-resident transition.
    """
    by_resident = defaultdict(list)
    for e in house_episodes:
        by_resident[e["resident"]].append(e)

    index = defaultdict(list)
    for resident in ("Resident1", "Resident2"):
        other = "Resident2" if resident == "Resident1" else "Resident1"
        other_transition_times = sorted(
            e["start"] for e in by_resident[other] if e["start"] > 0
        )
        forbidden = merge_intervals([
            (max(0, t - window), min(total - 1, t + window))
            for t in other_transition_times
        ])

        for e in by_resident[resident]:
            start = e["start"] + window
            end = e["end"] - window
            if start > end:
                continue
            stable = subtract_intervals(start, end, forbidden)
            for a, b in stable:
                cursor = a
                while cursor <= b:
                    day_zero = cursor // rows_per_day
                    day = day_zero + 1
                    day_start = day_zero * rows_per_day
                    bin_id = (cursor - day_start) // BIN_SECONDS
                    bin_end = min(
                        b,
                        day_start + (bin_id + 1) * BIN_SECONDS - 1,
                        total - 1,
                    )
                    index[(resident, e["activity_code"], day, bin_id)].append(
                        (cursor, bin_end)
                    )
                    cursor = bin_end + 1

    for key in list(index):
        index[key] = merge_intervals(index[key])
    return index


def tier_ranges(index, resident, code, day, bin_id, days):
    t1 = index.get((resident, code, day, bin_id), [])
    t2 = []
    for b in range(8):
        t2.extend(index.get((resident, code, day, b), []))
    t3 = []
    for d in range(1, days + 1):
        t3.extend(index.get((resident, code, d, bin_id), []))
    t4 = []
    for d in range(1, days + 1):
        for b in range(8):
            t4.extend(index.get((resident, code, d, b), []))
    return [
        ("tier1_same_day_same_3h_bin", t1),
        ("tier2_same_day_any_time", merge_intervals(t2)),
        ("tier3_any_day_same_3h_bin", merge_intervals(t3)),
        ("tier4_any_day_any_time", merge_intervals(t4)),
    ]


def available_intervals(intervals, used_centers, window):
    """Exclude candidate centers within 2W of a previously used control."""
    result = []
    gap = 2 * window
    for start, end in intervals:
        i = max(0, bisect.bisect_left(used_centers, start - gap))
        cursor = start
        while i < len(used_centers):
            center = used_centers[i]
            blocked_start, blocked_end = center - gap, center + gap
            if blocked_start > end:
                break
            if blocked_start > cursor:
                result.append((cursor, min(end, blocked_start - 1)))
            cursor = max(cursor, blocked_end + 1)
            if cursor > end:
                break
            i += 1
        if cursor <= end:
            result.append((cursor, end))
    return result


def random_point(intervals, rng):
    n = sum(b - a + 1 for a, b in intervals)
    if n <= 0:
        return None
    x = rng.randrange(n)
    for a, b in intervals:
        length = b - a + 1
        if x < length:
            return a + x
        x -= length
    raise RuntimeError("Could not sample from candidate intervals")


def choose_controls(event, index, used_by_house, rng, days, rows_per_day,
                    window, number):
    t = event["transition_time"]
    day = t // rows_per_day + 1
    sec_day = t % rows_per_day
    bin_id = sec_day // BIN_SECONDS
    tiers = tier_ranges(index, event["resident"], event["from_code"], day, bin_id, days)
    used = used_by_house[event["house"]]
    selected = []
    for tier_name, intervals in tiers:
        if len(selected) >= number:
            break
        avail = available_intervals(intervals, used, window)
        while len(selected) < number:
            candidate = random_point(avail, rng)
            if candidate is None:
                break
            selected.append((candidate, tier_name))
            bisect.insort(used, candidate)
            avail = available_intervals(intervals, used, window)
    return selected


def features(raw, t, window):
    flips, active = raw["flips"], raw["active"]
    return {
        "boundary_sensor_flip_count": int(flips[t]),
        "sensor_flips_pre_window": int(sum(flips[t-window:t])),
        "sensor_flips_post_window": int(sum(flips[t+1:t+window+1])),
        "active_sensors_before": int(active[t-1]),
        "active_sensors_at_boundary": int(active[t]),
        "active_sensor_count_change": int(active[t]) - int(active[t-1]),
    }


def write_csv(path, rows):
    fields = list(rows[0].keys()) if rows else []
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def main():
    args = arguments()
    root = Path(args.data_root).expanduser().resolve()
    episode_path = Path(args.episodes_csv).expanduser().resolve()
    out = Path(args.output_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)

    if not root.is_dir() or not episode_path.is_file():
        print("ERROR: data root or episode CSV not found.", file=sys.stderr)
        return 2
    w = args.context_window_seconds
    radius = args.isolation_radius_seconds
    if w < 1 or radius < w or args.controls_per_event < 1:
        print("ERROR: invalid window, radius, or control count.", file=sys.stderr)
        return 2

    episodes = load_episodes(episode_path)
    houses = sorted({e["house"] for e in episodes})
    rng = random.Random(args.seed)

    isolated_rows = []
    nonisolated_rows = []
    control_rows = []
    paired_rows = []
    coverage_rows = []
    house_summaries = {}

    for house in houses:
        print(f"Loading {house}...")
        raw = load_raw_house(
            root / house, args.expected_days, args.rows_per_day,
            args.expected_columns
        )
        house_eps = [e for e in episodes if e["house"] == house]
        by_resident = defaultdict(list)
        for e in house_eps:
            by_resident[e["resident"]].append(e)
        for r in by_resident:
            by_resident[r].sort(key=lambda x: x["start"])

        events = []
        for resident in ("Resident1", "Resident2"):
            seq = by_resident[resident]
            labels = raw["labels"][resident]
            for i in range(1, len(seq)):
                prev_e, curr_e = seq[i-1], seq[i]
                t = curr_e["start"]
                if t <= 0 or t >= raw["total"]:
                    continue
                if (int(labels[t-1]) != prev_e["activity_code"] or
                        int(labels[t]) != curr_e["activity_code"]):
                    raise ValueError(
                        f"Raw label mismatch at {house}/{resident}/{t}"
                    )
                events.append({
                    "event_id": f"{house}_{resident}_{t}",
                    "house": house,
                    "resident": resident,
                    "transition_time": t,
                    "transition_day": t // args.rows_per_day + 1,
                    "transition_second_of_day": t % args.rows_per_day,
                    "from_code": prev_e["activity_code"],
                    "to_code": curr_e["activity_code"],
                    "raw_transition_verified": True,
                })

        times = sorted(e["transition_time"] for e in events)
        isolated = []
        not_isolated = []
        for e in events:
            t = e["transition_time"]
            if t - w < 0 or t + w >= raw["total"]:
                e["isolation_reason"] = "context_touches_recording_edge"
                not_isolated.append(e)
                continue
            left = bisect.bisect_left(times, t-radius)
            right = bisect.bisect_right(times, t+radius)
            other_count = right-left-1  # exclude only the focal event itself
            e["other_transitions_within_isolation_radius"] = other_count
            e["isolation_radius_seconds"] = radius
            if other_count == 0:
                e["isolation_status"] = "isolated"
                isolated.append(e)
            else:
                e["isolation_status"] = "not_isolated"
                e["isolation_reason"] = "another_transition_within_radius"
                not_isolated.append(e)

        stable_index = build_stable_index(
            house_eps, args.rows_per_day, raw["total"], w
        )
        shuffled = isolated[:]
        rng.shuffle(shuffled)
        used = {house: []}
        controls_by_event = defaultdict(list)

        for e in shuffled:
            selected = choose_controls(
                e, stable_index, used, rng, args.expected_days,
                args.rows_per_day, w, args.controls_per_event
            )
            for idx, (ct, tier) in enumerate(selected, 1):
                state = int(raw["labels"][e["resident"]][ct])
                if state != e["from_code"]:
                    raise ValueError("Matched control activity-state mismatch")
                sec_day = ct % args.rows_per_day
                control = {
                    "control_id": f"{e['event_id']}_C{idx}",
                    "matched_event_id": e["event_id"],
                    "house": house,
                    "resident": e["resident"],
                    "control_time": ct,
                    "control_day": ct // args.rows_per_day + 1,
                    "control_second_of_day": sec_day,
                    "control_hour": sec_day // 3600,
                    "matched_activity_code": e["from_code"],
                    "observed_activity_code_at_center": state,
                    "match_tier": tier,
                    "stable_same_activity_over_full_window": True,
                    "no_resident_transition_within_control_window": True,
                    **features(raw, ct, w),
                }
                controls_by_event[e["event_id"]].append(control)
                control_rows.append(control)

        for e in isolated:
            ef = features(raw, e["transition_time"], w)
            matched = controls_by_event.get(e["event_id"], [])
            erow = {
                **e,
                "context_window_seconds": w,
                "matched_control_count": len(matched),
                **ef,
            }
            isolated_rows.append(erow)
            for c in matched:
                paired_rows.append({
                    "event_id": e["event_id"],
                    "house": house,
                    "resident": e["resident"],
                    "transition_day": e["transition_day"],
                    "from_activity_code": e["from_code"],
                    "to_activity_code": e["to_code"],
                    "transition_time": e["transition_time"],
                    "matched_control_id": c["control_id"],
                    "control_time": c["control_time"],
                    "control_day": c["control_day"],
                    "match_tier": c["match_tier"],
                    "transition_boundary_flips": ef["boundary_sensor_flip_count"],
                    "control_boundary_flips": c["boundary_sensor_flip_count"],
                    "transition_pre_window_flips": ef["sensor_flips_pre_window"],
                    "control_pre_window_flips": c["sensor_flips_pre_window"],
                    "transition_post_window_flips": ef["sensor_flips_post_window"],
                    "control_post_window_flips": c["sensor_flips_post_window"],
                    "boundary_difference": (
                        ef["boundary_sensor_flip_count"] - c["boundary_sensor_flip_count"]
                    ),
                    "pre_window_difference": (
                        ef["sensor_flips_pre_window"] - c["sensor_flips_pre_window"]
                    ),
                    "post_window_difference": (
                        ef["sensor_flips_post_window"] - c["sensor_flips_post_window"]
                    ),
                })

        for r in not_isolated:
            nonisolated_rows.append(r)

        # Report coverage separately by resident and pre-transition activity.
        event_counts = Counter((e["resident"], e["from_code"]) for e in isolated)
        matched_counts = Counter(
            (c["resident"], c["matched_activity_code"])
            for c in control_rows if c["house"] == house
        )
        matched_event_ids = {
            e_id for e_id, cs in controls_by_event.items() if cs
        }
        for (resident, code), n in sorted(event_counts.items()):
            events_for_group = [
                e for e in isolated
                if e["resident"] == resident and e["from_code"] == code
            ]
            coverage_rows.append({
                "house": house,
                "resident": resident,
                "pre_transition_activity_code": code,
                "isolated_transitions": n,
                "matched_control_count": matched_counts[(resident, code)],
                "matched_events": sum(
                    e["event_id"] in matched_event_ids for e in events_for_group
                ),
                "unmatched_events": sum(
                    e["event_id"] not in matched_event_ids for e in events_for_group
                ),
            })

        house_controls = [c for c in control_rows if c["house"] == house]
        tier_counts = Counter(c["match_tier"] for c in house_controls)
        house_summaries[house] = {
            "all_annotated_transitions": len(events),
            "isolated_transitions": len(isolated),
            "nonisolated_or_edge_transitions": len(not_isolated),
            "matched_controls": len(house_controls),
            "unique_control_timestamps": len({c["control_time"] for c in house_controls}),
            "matching_tier_counts": dict(tier_counts),
        }
        del raw

    write_csv(out / "aras04C_isolated_transition_events.csv", isolated_rows)
    write_csv(out / "aras04C_nonisolated_transition_events.csv", nonisolated_rows)
    write_csv(out / "aras04C_matched_stable_controls.csv", control_rows)
    write_csv(out / "aras04C_paired_transition_control.csv", paired_rows)
    write_csv(out / "aras04C_matching_coverage.csv", coverage_rows)

    paired_summary = {}
    for field in ("boundary_difference", "pre_window_difference", "post_window_difference"):
        vals = [float(r[field]) for r in paired_rows]
        paired_summary[field] = {
            "n_pairs": len(vals),
            "mean_difference": round(statistics.mean(vals), 6) if vals else None,
            "median_difference": round(statistics.median(vals), 6) if vals else None,
            "transition_greater_fraction": (
                round(sum(v > 0 for v in vals)/len(vals), 6) if vals else None
            ),
            "equal_fraction": (
                round(sum(v == 0 for v in vals)/len(vals), 6) if vals else None
            ),
            "transition_lower_fraction": (
                round(sum(v < 0 for v in vals)/len(vals), 6) if vals else None
            ),
        }

    total_events = sum(v["all_annotated_transitions"] for v in house_summaries.values())
    total_isolated = len(isolated_rows)
    matched_event_ids = {r["event_id"] for r in paired_rows}
    summary = {
        "experiment": "04C_aras_isolated_transition_robustness",
        "expected_days": args.expected_days,
        "rows_per_day": args.rows_per_day,
        "context_window_seconds": w,
        "isolation_radius_seconds": radius,
        "controls_per_event_requested": args.controls_per_event,
        "random_seed": args.seed,
        "matching_hierarchy": [
            "same day and same 3-hour bin",
            "same day, any time bin",
            "any day and same 3-hour bin",
            "any day and any time",
        ],
        "matching_always_preserves": [
            "household", "target resident",
            "pre-transition activity code",
            "stable activity over the full control context window",
            "no resident transition within the control context window",
        ],
        "total_annotated_transitions": total_events,
        "isolated_transitions": total_isolated,
        "nonisolated_or_edge_transitions": total_events-total_isolated,
        "isolated_fraction": total_isolated/total_events if total_events else None,
        "matched_control_rows": len(control_rows),
        "events_with_at_least_one_control": len(matched_event_ids),
        "isolated_events_without_controls": total_isolated-len(matched_event_ids),
        "house_summaries": house_summaries,
        "paired_descriptive_summary": paired_summary,
        "interpretation_warning": (
            "Activity episodes are contiguous annotated-label runs, not "
            "independently verified physical activity boundaries. ARAS sensors "
            "are shared ambient signals and cannot be attributed to individual "
            "residents. Matching tier and coverage must be considered when "
            "interpreting results."
        ),
        "outputs": [
            "aras04C_isolated_transition_events.csv",
            "aras04C_nonisolated_transition_events.csv",
            "aras04C_matched_stable_controls.csv",
            "aras04C_paired_transition_control.csv",
            "aras04C_matching_coverage.csv",
            "aras04C_summary.json",
            "README_04C.txt",
        ],
    }
    with (out / "aras04C_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    readme = f"""EXPERIMENT 04C — ISOLATED ARAS TRANSITION ROBUSTNESS

Context window: +/-{w} seconds
Isolation radius: +/-{radius} seconds
Controls requested per isolated transition: {args.controls_per_event}
Random seed: {args.seed}

A focal event is isolated if no OTHER annotated transition in either resident
stream occurs within the isolation radius. The focal transition itself is
excluded from this test.

Controls preserve the household, target resident, and activity code immediately
before the focal transition. That state must remain constant throughout the
complete +/-{w}-second control context window. Neither resident may transition
within that control window. Control windows are unique and non-overlapping
within a household.

Matching tiers are reported. All tiers preserve resident and activity state.
No mismatched activity-state controls are accepted.

Sensor flips are counts across the 20 shared ambient sensor channels. They do
not identify the resident who caused any sensor change.
"""
    (out / "README_04C.txt").write_text(readme, encoding="utf-8")

    print("\nEXPERIMENT 04C COMPLETED")
    print("=======================")
    print(f"Annotated transitions: {total_events:,}")
    print(f"Isolated transitions: {total_isolated:,}")
    print(f"Isolated fraction: {summary['isolated_fraction']:.2%}")
    print(f"Matched stable controls: {len(control_rows):,}")
    print(f"Events with a control: {len(matched_event_ids):,}")
    print(f"Unmatched isolated events: {total_isolated-len(matched_event_ids):,}")
    print(f"Paired comparisons: {len(paired_rows):,}")
    print(f"Output folder: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
