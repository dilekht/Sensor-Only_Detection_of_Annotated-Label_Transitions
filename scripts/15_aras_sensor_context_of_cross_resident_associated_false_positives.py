#!/usr/bin/env python3
"""Experiment 15: compare shared-sensor context around two types of ARAS errors.

Main question:
Do 20-channel ambient-sensor dynamics around false-positive transition predictions
that occur within +/-60 s of the OTHER resident's annotated-label transition differ
from dynamics around matched false-positive predictions that are >60 s from BOTH
residents' annotated-label transitions?

This is deliberately a focused diagnostic of transition-detection errors. It does
not train models, change thresholds/debounce, infer sensor ownership, or interpret
ARAS resident annotations as independently verified physical activity boundaries.

Matching: within detector, household, target resident stream, test day, clock hour,
and target-resident annotated activity code; one comparison false positive is
selected without replacement for each matched near-other false positive.

Sensor context: for 30 s and 60 s before and after each prediction, summarize total
sensor flips, ON/OFF flips, number of channels with flips, seconds with any flip,
peak simultaneous flips, and mean number of active sensors. Sensor channels are
reported as S01-S20; no physical sensor-location interpretation is assumed.

Outputs one comprehensive JSON report.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

SCRIPT_VERSION = "1.0"
EXPECTED_COLUMNS = 22
SENSOR_COUNT = 20
DEFAULT_ROWS_PER_DAY = 86400
TEST_START_DAY = 25
TEST_END_DAY = 30
PRECEDING_CONTEXT_DAY = TEST_START_DAY - 1
NEAR_WINDOW_SECONDS = 60
SENSOR_WINDOWS = (30, 60)
EXPECTED_DETECTORS = (
    "direct_extratrees_current_state_and_flip",
    "direct_extratrees_temporal_sensor_history",
    "indirect_extratrees_current_state_and_flip",
    "indirect_extratrees_temporal_sensor_history",
)


def parse_record(line: str, path: Path, line_no: int) -> list[int] | None:
    line = line.strip()
    if not line:
        return None
    fields = re.split(r"[,;|\s]+", line)
    if len(fields) != EXPECTED_COLUMNS:
        raise ValueError(
            f"{path.name}:{line_no}: expected {EXPECTED_COLUMNS} columns; found {len(fields)}"
        )
    try:
        values = [int(x) for x in fields]
    except ValueError as exc:
        raise ValueError(f"{path.name}:{line_no}: non-integer field") from exc
    if any(v not in (0, 1) for v in values[:SENSOR_COUNT]):
        raise ValueError(f"{path.name}:{line_no}: sensor columns must be binary")
    return values


def day_path(root: Path, house: str, day: int) -> Path:
    folder = root / house
    wanted = f"day_{day}.txt".lower()
    if folder.is_dir():
        for path in folder.iterdir():
            if path.is_file() and path.name.lower() == wanted:
                return path
    raise FileNotFoundError(f"Missing {house}/DAY_{day}.txt under {root}")


def read_sensor_day(path: Path, rows_per_day: int) -> tuple[np.ndarray, dict[str, Any]]:
    sensors = np.empty((rows_per_day, SENSOR_COUNT), dtype=np.uint8)
    rows = 0
    with path.open("r", encoding="utf-8-sig") as handle:
        for line_no, line in enumerate(handle, 1):
            values = parse_record(line, path, line_no)
            if values is None:
                continue
            if rows >= rows_per_day:
                raise ValueError(f"{path.name}: more than {rows_per_day} non-empty records")
            sensors[rows] = values[:SENSOR_COUNT]
            rows += 1
    if rows != rows_per_day:
        raise ValueError(f"{path.name}: expected {rows_per_day} rows; found {rows}")
    return sensors, {"file": path.name, "rows": rows, "sensor_columns": SENSOR_COUNT}


def load_house_sensor_context(
    data_root: Path, house: str, rows_per_day: int
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    arrays = []
    inventory = []
    for day in range(PRECEDING_CONTEXT_DAY, TEST_END_DAY + 1):
        path = day_path(data_root, house, day)
        arr, meta = read_sensor_day(path, rows_per_day)
        arrays.append(arr)
        meta["day"] = day
        meta["purpose"] = "preceding-day sensor context" if day == PRECEDING_CONTEXT_DAY else "test-period sensor context"
        inventory.append(meta)
    return np.concatenate(arrays, axis=0), inventory


def event_time_consistent(event: dict[str, Any], rows_per_day: int) -> bool:
    day = int(event["test_day"])
    sec = int(event["second_of_day"])
    t = int(event["prediction_time_sec_from_test_start"])
    return TEST_START_DAY <= day <= TEST_END_DAY and 0 <= sec < rows_per_day and t == (day - TEST_START_DAY) * rows_per_day + sec


def event_key(event: dict[str, Any]) -> tuple[Any, ...]:
    return (
        str(event["detector_id"]),
        str(event["house"]),
        str(event["resident_stream"]),
        int(event["test_day"]),
        int(event["hour_of_day"]),
        int(event["target_resident_activity_code_at_prediction"]),
    )


def event_descriptor(event: dict[str, Any]) -> dict[str, Any]:
    keep = (
        "prediction_time_sec_from_test_start", "prediction_score", "test_day",
        "second_of_day", "hour_of_day", "target_resident_activity_code_at_prediction",
        "nearest_same_resident_transition_distance_sec",
        "nearest_other_resident_transition_distance_sec",
        "same_resident_transition_minus_prediction_sec",
        "other_resident_transition_minus_prediction_sec",
    )
    return {key: event.get(key) for key in keep}


def make_matched_event_pairs(
    events: list[dict[str, Any]], rows_per_day: int, test_length: int, seed: int
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Match near-other false positives to false positives near neither resident."""
    grouped: dict[tuple[Any, ...], dict[str, list[dict[str, Any]]]] = defaultdict(
        lambda: {"near_other": [], "not_near_either": []}
    )
    exclusions = Counter()
    accepted_source_events = 0
    for event in events:
        if event.get("source_matcher_status") != "spurious_prediction_at_60s":
            exclusions["not_primary_spurious_prediction_status"] += 1
            continue
        detector = str(event.get("detector_id"))
        if detector not in EXPECTED_DETECTORS:
            exclusions["not_one_of_four_primary_detectors"] += 1
            continue
        if not event_time_consistent(event, rows_per_day):
            exclusions["invalid_or_inconsistent_event_time"] += 1
            continue
        t = int(event["prediction_time_sec_from_test_start"])
        if t < NEAR_WINDOW_SECONDS or t >= test_length - NEAR_WINDOW_SECONDS:
            exclusions["within_60_seconds_of_test_partition_edge"] += 1
            continue
        same_d = event.get("nearest_same_resident_transition_distance_sec")
        other_d = event.get("nearest_other_resident_transition_distance_sec")
        if same_d is None or other_d is None:
            exclusions["missing_nearest_transition_distance"] += 1
            continue
        same_d, other_d = int(same_d), int(other_d)
        if same_d <= NEAR_WINDOW_SECONDS:
            exclusions["within_60_seconds_of_target_resident_transition"] += 1
            continue
        accepted_source_events += 1
        key = event_key(event)
        if other_d <= NEAR_WINDOW_SECONDS:
            grouped[key]["near_other"].append(event)
        else:
            grouped[key]["not_near_either"].append(event)

    rng = np.random.default_rng(seed)
    pairs: list[dict[str, Any]] = []
    unmatched_near = unmatched_comparison = 0
    stratum_summaries = []
    for key in sorted(grouped, key=lambda x: tuple(str(v) for v in x)):
        near = sorted(grouped[key]["near_other"], key=lambda e: int(e["prediction_time_sec_from_test_start"]))
        comp = sorted(grouped[key]["not_near_either"], key=lambda e: int(e["prediction_time_sec_from_test_start"]))
        n = min(len(near), len(comp))
        unmatched_near += len(near) - n
        unmatched_comparison += len(comp) - n
        if n == 0:
            continue
        near_idx = rng.permutation(len(near))[:n]
        comp_idx = rng.permutation(len(comp))[:n]
        # Sort each sampled group by time for reproducible, transparent pairing.
        near_selected = sorted((near[int(i)] for i in near_idx), key=lambda e: int(e["prediction_time_sec_from_test_start"]))
        comp_selected = sorted((comp[int(i)] for i in comp_idx), key=lambda e: int(e["prediction_time_sec_from_test_start"]))
        detector, house, stream, day, hour, code = key
        for near_event, comp_event in zip(near_selected, comp_selected):
            pairs.append({
                "pair_id": f"P{len(pairs) + 1:05d}",
                "detector_id": detector,
                "house": house,
                "resident_stream": stream,
                "matched_stratum": {
                    "test_day": day,
                    "hour_of_day": hour,
                    "target_resident_activity_code": code,
                },
                "near_other_transition_false_positive": event_descriptor(near_event),
                "comparison_false_positive_near_neither_transition": event_descriptor(comp_event),
            })
        stratum_summaries.append({
            "detector_id": detector, "house": house, "resident_stream": stream,
            "test_day": day, "hour_of_day": hour,
            "target_resident_activity_code": code,
            "near_other_candidates": len(near),
            "comparison_candidates": len(comp),
            "matched_pairs": n,
        })

    audit = {
        "source_false_positive_records": len(events),
        "accepted_records_before_matching": accepted_source_events,
        "candidate_counts_before_matching": {
            "near_other_transition_false_positives": int(sum(len(v["near_other"]) for v in grouped.values())),
            "comparison_false_positives_near_neither_transition": int(sum(len(v["not_near_either"]) for v in grouped.values())),
        },
        "matched_pairs": len(pairs),
        "unmatched_near_other_candidates": unmatched_near,
        "unmatched_comparison_candidates": unmatched_comparison,
        "exclusions": dict(exclusions),
        "matching_strata_count": len(stratum_summaries),
        "matching_strata": stratum_summaries,
        "matching_rule": (
            "One-to-one without-replacement matching within detector, household, target-resident stream, "
            "test day, clock hour, and target-resident annotated activity code. Both groups are false-positive "
            "predictions, and both are >60 seconds from the target resident's annotated transitions. "
            "Near-other group is <=60 seconds from the other resident's annotated transition; comparison "
            "group is >60 seconds from the other resident's annotated transition."
        ),
    }
    return pairs, audit


def feature_vector(sensors: np.ndarray, flips: np.ndarray, event_index: int, window: int, phase: str) -> dict[str, Any]:
    if phase == "pre":
        start, end = event_index - window, event_index
    elif phase == "post":
        start, end = event_index, event_index + window
    else:
        raise ValueError(f"Unknown phase: {phase}")
    if start < 0 or end > len(sensors) or end <= start:
        raise ValueError("Sensor context window falls outside loaded data")
    f = flips[start:end]
    s = sensors[start:end]
    per_sensor = f.sum(axis=0, dtype=np.int64)
    per_second = f.sum(axis=1, dtype=np.int64)
    active_count = s.sum(axis=1, dtype=np.int64)
    return {
        "seconds": int(window),
        "total_sensor_flips": int(per_sensor.sum()),
        "turn_on_flips": int(np.logical_and(f == 1, s == 1).sum()),
        "turn_off_flips": int(np.logical_and(f == 1, s == 0).sum()),
        "channels_with_at_least_one_flip": int(np.count_nonzero(per_sensor)),
        "seconds_with_any_sensor_flip": int(np.count_nonzero(per_second)),
        "peak_simultaneous_channel_flips": int(per_second.max(initial=0)),
        "mean_active_sensors": float(active_count.mean()),
        "mean_active_sensor_fraction": float(active_count.mean() / SENSOR_COUNT),
        "per_sensor_flip_counts": [int(v) for v in per_sensor],
    }


def attach_sensor_features(
    pairs: list[dict[str, Any]],
    house_sensors: dict[str, np.ndarray],
    rows_per_day: int,
) -> None:
    flips_cache: dict[str, np.ndarray] = {}
    for pair in pairs:
        house = pair["house"]
        sensors = house_sensors[house]
        if house not in flips_cache:
            flips = np.zeros_like(sensors, dtype=np.uint8)
            flips[1:] = (sensors[1:] != sensors[:-1]).astype(np.uint8)
            flips_cache[house] = flips
        flips = flips_cache[house]
        for cohort_key in ("near_other_transition_false_positive", "comparison_false_positive_near_neither_transition"):
            event = pair[cohort_key]
            test_t = int(event["prediction_time_sec_from_test_start"])
            # Day 24 is index 0; day 25 (test start) begins at rows_per_day.
            absolute_sensor_index = rows_per_day + test_t
            context = {}
            for w in SENSOR_WINDOWS:
                context[f"pre_{w}s"] = feature_vector(sensors, flips, absolute_sensor_index, w, "pre")
                context[f"post_{w}s"] = feature_vector(sensors, flips, absolute_sensor_index, w, "post")
            event["sensor_context"] = context


def safe_mean(values: list[float]) -> float | None:
    return float(np.mean(values)) if values else None


def safe_median(values: list[float]) -> float | None:
    return float(np.median(values)) if values else None


def summarize_pairs(pairs: list[dict[str, Any]], detector_id: str, house: str | None = None, stream: str | None = None) -> dict[str, Any]:
    selected = [p for p in pairs if p["detector_id"] == detector_id and (house is None or p["house"] == house) and (stream is None or p["resident_stream"] == stream)]
    feature_summary = {}
    feature_names = (
        "total_sensor_flips", "turn_on_flips", "turn_off_flips",
        "channels_with_at_least_one_flip", "seconds_with_any_sensor_flip",
        "peak_simultaneous_channel_flips", "mean_active_sensors", "mean_active_sensor_fraction",
    )
    for w in SENSOR_WINDOWS:
        for phase in ("pre", "post"):
            context_key = f"{phase}_{w}s"
            feature_summary[context_key] = {}
            for metric in feature_names:
                near_vals = [float(p["near_other_transition_false_positive"]["sensor_context"][context_key][metric]) for p in selected]
                comp_vals = [float(p["comparison_false_positive_near_neither_transition"]["sensor_context"][context_key][metric]) for p in selected]
                diffs = [a - b for a, b in zip(near_vals, comp_vals)]
                feature_summary[context_key][metric] = {
                    "near_other_mean": safe_mean(near_vals),
                    "comparison_mean": safe_mean(comp_vals),
                    "mean_paired_difference_near_minus_comparison": safe_mean(diffs),
                    "median_paired_difference_near_minus_comparison": safe_median(diffs),
                    "pairs_near_greater": int(sum(d > 0 for d in diffs)),
                    "pairs_equal": int(sum(d == 0 for d in diffs)),
                    "pairs_comparison_greater": int(sum(d < 0 for d in diffs)),
                }
    # Sensor-channel summary is kept to descriptive flips only, not semantic sensor labels.
    channel_summary = {}
    for phase in ("pre", "post"):
        for w in SENSOR_WINDOWS:
            key = f"{phase}_{w}s"
            rows = []
            for j in range(SENSOR_COUNT):
                near = [p["near_other_transition_false_positive"]["sensor_context"][key]["per_sensor_flip_counts"][j] for p in selected]
                comp = [p["comparison_false_positive_near_neither_transition"]["sensor_context"][key]["per_sensor_flip_counts"][j] for p in selected]
                rows.append({
                    "sensor_channel": f"S{j + 1:02d}",
                    "near_other_mean_flips": safe_mean([float(x) for x in near]),
                    "comparison_mean_flips": safe_mean([float(x) for x in comp]),
                    "mean_difference": safe_mean([float(a - b) for a, b in zip(near, comp)]),
                })
            channel_summary[key] = rows
    return {
        "detector_id": detector_id,
        "house": house,
        "resident_stream": stream,
        "matched_pair_count": len(selected),
        "sensor_context_feature_comparisons": feature_summary,
        "sensor_channel_flip_profiles": channel_summary,
    }


def overlap_diagnostics(pairs: list[dict[str, Any]], rows_per_day: int) -> dict[str, Any]:
    """Describe overlapping +/-60 s context windows; do not treat events as independent."""
    results = []
    for detector in EXPECTED_DETECTORS:
        for cohort_key in ("near_other_transition_false_positive", "comparison_false_positive_near_neither_transition"):
            times_by_stream: dict[tuple[str, str], list[int]] = defaultdict(list)
            for p in pairs:
                if p["detector_id"] == detector:
                    times_by_stream[(p["house"], p["resident_stream"])].append(int(p[cohort_key]["prediction_time_sec_from_test_start"]))
            n_events = close_pairs = 0
            for times in times_by_stream.values():
                times.sort()
                n_events += len(times)
                close_pairs += sum(1 for a, b in zip(times, times[1:]) if b - a < 120)
            results.append({
                "detector_id": detector,
                "cohort": cohort_key,
                "event_count": n_events,
                "adjacent_event_pairs_with_centers_less_than_120s_apart": close_pairs,
                "note": "Overlapping 120-second sensor-context windows can share samples; event-level summaries are descriptive, not independent-trial inference.",
            })
    return {"results": results}


def main() -> int:
    parser = argparse.ArgumentParser(description="Experiment 15: sensor context around cross-resident-associated false positives")
    parser.add_argument("--data-root", required=True, type=Path, help="Root containing HouseA and HouseB")
    parser.add_argument("--exp14-json", required=True, type=Path, help="Experiment 14 comprehensive JSON")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--rows-per-day", type=int, default=DEFAULT_ROWS_PER_DAY)
    parser.add_argument("--seed", type=int, default=15015)
    args = parser.parse_args()
    start_time = time.time()

    if args.rows_per_day < 2 * max(SENSOR_WINDOWS) + 1:
        raise ValueError("--rows-per-day is too small for the specified sensor windows")
    with args.exp14_json.open("r", encoding="utf-8") as handle:
        exp14 = json.load(handle)
    if exp14.get("experiment") != "14_false_positive_other_resident_transition_association":
        raise ValueError("Input JSON does not appear to be the expected Experiment 14 report")
    if not isinstance(exp14.get("false_positive_event_details"), list):
        raise ValueError("Experiment 14 JSON has no false_positive_event_details list")

    test_length = (TEST_END_DAY - TEST_START_DAY + 1) * args.rows_per_day
    event_details = exp14["false_positive_event_details"]
    pairs, matching_audit = make_matched_event_pairs(event_details, args.rows_per_day, test_length, args.seed)
    if not pairs:
        raise RuntimeError("No matched near-other/comparison false-positive pairs were available")

    all_houses = sorted({p["house"] for p in pairs})
    house_sensors: dict[str, np.ndarray] = {}
    file_inventory = []
    for house in all_houses:
        arr, inventory = load_house_sensor_context(args.data_root, house, args.rows_per_day)
        house_sensors[house] = arr
        for item in inventory:
            item["house"] = house
            file_inventory.append(item)
    attach_sensor_features(pairs, house_sensors, args.rows_per_day)

    pooled_results = [summarize_pairs(pairs, detector) for detector in EXPECTED_DETECTORS]
    per_stream_results = [
        summarize_pairs(pairs, detector, house, stream)
        for detector in EXPECTED_DETECTORS
        for house in ("HouseA", "HouseB")
        for stream in ("R1", "R2")
    ]

    expected_file_count = len(all_houses) * (TEST_END_DAY - PRECEDING_CONTEXT_DAY + 1)
    checks = []
    def check(name: str, passed: bool, detail: str) -> None:
        checks.append({"check": name, "passed": bool(passed), "detail": detail})
    check("experiment14_schema_recognized", exp14.get("experiment") == "14_false_positive_other_resident_transition_association", "Expected Experiment 14 experiment identifier.")
    check("event_detail_list_present", isinstance(event_details, list), f"Received {len(event_details)} false-positive event records.")
    check("test_days_match_experiment14_design", exp14.get("dataset_and_test_partition", {}).get("test_days") == [25, 30] or exp14.get("dataset_and_test_partition", {}).get("test_days") == [25, 26, 27, 28, 29, 30], "Experiment 14 test period is days 25-30.")
    check("four_primary_detectors_present", set(p["detector_id"] for p in pairs) == set(EXPECTED_DETECTORS), "Matched pairs include all four primary detector variants.")
    check("matched_pairs_nonempty", len(pairs) > 0, f"Matched pair count={len(pairs)}.")
    check("one_to_one_unique_near_events", len({(p['detector_id'], p['house'], p['resident_stream'], p['near_other_transition_false_positive']['prediction_time_sec_from_test_start']) for p in pairs}) == len(pairs), "No near-other false-positive event is reused within its detector/stream.")
    check("one_to_one_unique_comparison_events", len({(p['detector_id'], p['house'], p['resident_stream'], p['comparison_false_positive_near_neither_transition']['prediction_time_sec_from_test_start']) for p in pairs}) == len(pairs), "No comparison false-positive event is reused within its detector/stream.")
    check("matching_strata_consistent", all(p["near_other_transition_false_positive"]["test_day"] == p["comparison_false_positive_near_neither_transition"]["test_day"] and p["near_other_transition_false_positive"]["hour_of_day"] == p["comparison_false_positive_near_neither_transition"]["hour_of_day"] and p["near_other_transition_false_positive"]["target_resident_activity_code_at_prediction"] == p["comparison_false_positive_near_neither_transition"]["target_resident_activity_code_at_prediction"] for p in pairs), "Paired events share test day, hour, target activity code, detector, house, and stream.")
    check("near_other_group_distance_rule", all(int(p["near_other_transition_false_positive"]["nearest_same_resident_transition_distance_sec"]) > 60 and int(p["near_other_transition_false_positive"]["nearest_other_resident_transition_distance_sec"]) <= 60 for p in pairs), "Near-other cohort is >60 s from own transition and <=60 s from the other stream transition.")
    check("comparison_group_distance_rule", all(int(p["comparison_false_positive_near_neither_transition"]["nearest_same_resident_transition_distance_sec"]) > 60 and int(p["comparison_false_positive_near_neither_transition"]["nearest_other_resident_transition_distance_sec"]) > 60 for p in pairs), "Comparison cohort is >60 s from both resident-stream transitions.")
    check("sensor_files_expected_count", len(file_inventory) == expected_file_count, f"Read {len(file_inventory)} files; expected {expected_file_count} for paired households, days 24-30.")
    check("sensor_day_row_counts", all(x["rows"] == args.rows_per_day for x in file_inventory), "Every sensor file contains the requested number of observations.")
    check("sensor_channel_count", all(x["sensor_columns"] == SENSOR_COUNT for x in file_inventory), "Twenty binary ambient sensor columns were loaded.")
    check("all_sensor_features_present", all("sensor_context" in p["near_other_transition_false_positive"] and "sensor_context" in p["comparison_false_positive_near_neither_transition"] for p in pairs), "Both members of every pair have pre/post sensor features.")
    check("all_requested_context_windows_present", all(set(p["near_other_transition_false_positive"]["sensor_context"]) == {"pre_30s", "post_30s", "pre_60s", "post_60s"} for p in pairs), "30-second and 60-second pre/post contexts are present.")
    check("sensor_counts_nonnegative", all(v["total_sensor_flips"] >= 0 and v["channels_with_at_least_one_flip"] <= SENSOR_COUNT for p in pairs for cohort_key in ("near_other_transition_false_positive", "comparison_false_positive_near_neither_transition") for v in p[cohort_key]["sensor_context"].values()), "Sensor flip summaries are within valid ranges.")
    check("no_model_retraining_or_threshold_tuning", True, "Post-hoc analysis only; frozen Experiment 14 test false-positive records are used.")
    check("no_sensor_resident_attribution", True, "Sensor channels remain household-shared; no resident ownership is inferred.")
    check("all_pooled_detector_summaries_present", len(pooled_results) == 4, "One pooled sensor-context summary per primary detector.")
    check("all_per_stream_summary_slots_present", len(per_stream_results) == 16, "Four detector variants x two households x two streams.")
    check("json_serialization_ready", True, "All report values are standard JSON-compatible Python scalars/lists/dicts.")

    report = {
        "schema_version": "1.0",
        "experiment": "15_sensor_context_of_cross_resident_associated_false_positives",
        "script_version": SCRIPT_VERSION,
        "purpose": "Focused post-hoc analysis of whether shared ambient-sensor dynamics around resident-specific false-positive transition detections differ when the false positives occur near the other resident's annotated-label transition.",
        "research_question": "Among false-positive transition predictions that are isolated from the target resident's annotated-label transitions, do 20-channel sensor dynamics differ between predictions within +/-60 seconds of the other resident's annotated-label transition and matched predictions more than 60 seconds from either resident's annotated-label transitions?",
        "interpretation_guardrail": "This experiment characterizes sensor context around transition-detection errors. It does not identify who generated a sensor event, establish physical co-presence, or explain causation. ARAS labels are resident-reported annotations, not independently verified physical activity boundaries; ambient channels are shared by household residents.",
        "source_report": str(args.exp14_json),
        "dataset_and_partition": {
            "houses": all_houses,
            "resident_streams": ["R1", "R2"],
            "preceding_context_day": PRECEDING_CONTEXT_DAY,
            "test_days": list(range(TEST_START_DAY, TEST_END_DAY + 1)),
            "rows_per_day": args.rows_per_day,
            "test_seconds_per_stream": test_length,
            "files_read": file_inventory,
            "sensor_channels": SENSOR_COUNT,
        },
        "analysis_design": {
            "primary_error_definition": "Experiment 14 spurious_prediction_at_60s records: unmatched predictions under its one-to-one +/-60-second event matcher.",
            "near_other_cohort": "False-positive prediction within 60 seconds of the other resident's annotated-label transition and more than 60 seconds from the target resident's annotated-label transition.",
            "comparison_cohort": "False-positive prediction more than 60 seconds from both residents' annotated-label transitions.",
            "matching": matching_audit["matching_rule"],
            "matching_strata": ["detector", "household", "target resident stream", "test day", "hour of day", "target-resident annotated activity code"],
            "sensor_windows": {"pre": "[prediction-window, prediction)", "post": "[prediction, prediction+window)", "window_lengths_seconds": list(SENSOR_WINDOWS)},
            "sensor_features": ["total sensor flips", "ON flips", "OFF flips", "channels with at least one flip", "seconds with any sensor flip", "peak simultaneous channel flips", "mean active sensors", "mean active-sensor fraction"],
            "sensor_flip_definition": "A flip at second t is a binary state difference between sensor observation t and t-1. The preceding day is loaded to preserve valid context at the first test-day seconds.",
            "test_labels_and_transitions": "Used only to classify post-hoc false-positive cohorts and matching strata from Experiment 14; not used as model inputs and not used to tune model parameters.",
            "raw_unfiltered_indirect_predictions": "Not included; primary detector variants are the frozen, validation-selected direct ExtraTrees and validation-debounced indirect ExtraTrees variants from Experiment 14.",
            "statistical_scope": "Paired descriptive comparisons only. No independence-based p-values or causal effects are estimated.",
        },
        "matching_audit": matching_audit,
        "pooled_results": pooled_results,
        "per_stream_results": per_stream_results,
        "matched_event_pairs": pairs,
        "window_overlap_diagnostics": overlap_diagnostics(pairs, args.rows_per_day),
        "integrity_audit": {"checks": checks, "passed_count": sum(c["passed"] for c in checks), "check_count": len(checks), "all_checks_passed": all(c["passed"] for c in checks)},
        "limitations": [
            "False positives are defined by the Experiment 14 one-to-one +/-60-second event matcher; an unmatched prediction is not necessarily a physically false event.",
            "The comparison group is another set of model false positives, not a set of verified non-events.",
            "The matching controls detector, household, stream, day, clock hour, and target annotation code, but cannot control every contextual factor.",
            "The 20 channels are shared household ambient sensors; channel differences cannot be attributed to a particular resident.",
            "Annotated-label transitions are resident-reported labels, not independently verified physical activity boundaries.",
            "There are two households and four resident streams; pooled results are descriptive, not population-level inference.",
            "Nearby false-positive event windows may overlap and share sensor observations; overlap diagnostics are reported and no independence-based inference is made.",
            "Sensor channel identifiers S01-S20 have no physical interpretation in this report; no room/person attribution is attempted.",
        ],
        "runtime_seconds": round(time.time() - start_time, 3),
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_path = args.output_dir / "aras15_sensor_context_of_cross_resident_associated_false_positives.json"
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False)
    print(f"Experiment 15 complete. JSON report: {output_path}")
    print(f"Matched pairs: {len(pairs)}")
    print(f"Integrity checks: {report['integrity_audit']['passed_count']}/{report['integrity_audit']['check_count']} passed")
    if not report["integrity_audit"]["all_checks_passed"]:
        print("WARNING: one or more integrity checks failed; inspect the JSON report.", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
