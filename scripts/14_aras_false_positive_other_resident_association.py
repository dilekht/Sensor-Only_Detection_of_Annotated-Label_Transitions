#!/usr/bin/env python3
"""Experiment 14: diagnose whether false-positive detections co-occur in time
with the OTHER resident's ARAS annotated-label transitions.

This is a post-hoc diagnostic. It does not train models, alter thresholds, or
change Experiment 12/13 predictions. It uses:
  * Experiment 12 detailed 60-second ExtraTrees direct-detector event records;
  * Experiment 13 detailed 60-second indirect-classifier event records; and
  * ARAS resident annotation columns for the test days (+ the previous day's
    final label to preserve a transition at the test-partition boundary).

False positives are exactly the predictions marked `spurious_prediction` by
those reports' one-to-one chronological matcher at +/-60 seconds.

The analysis measures temporal proximity only. ARAS ambient sensors are shared,
and annotation transitions are not independently verified physical boundaries.
No resident is attributed as the cause of a sensor event or model error.

Outputs one comprehensive JSON file.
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
PROXIMITY_WINDOWS = (30, 60, 120, 300, 600)
EVALUATION_TOLERANCE = 60

DIRECT_VARIANTS = {
    "extra_trees_current_state_and_flip": "current_state_and_flip",
    "extra_trees_temporal_sensor_history": "temporal_sensor_history",
}
INDIRECT_VARIANTS = ("raw_unfiltered", "causal_debounce_selected")


def parse_label_record(line: str, path: Path, line_no: int) -> tuple[int, int] | None:
    """Parse the two resident annotation columns from a standard 22-column row."""
    line = line.strip()
    if not line:
        return None
    fields = re.split(r"[,;|\s]+", line)
    if len(fields) != EXPECTED_COLUMNS:
        raise ValueError(
            f"{path.name}:{line_no}: expected {EXPECTED_COLUMNS} columns, found {len(fields)}"
        )
    try:
        # Validate all fields as integers, not just labels. Sensor values remain
        # checked because this file is expected to be the standard ARAS format.
        values = [int(x) for x in fields]
    except ValueError as exc:
        raise ValueError(f"{path.name}:{line_no}: non-integer value") from exc
    if any(v not in (0, 1) for v in values[:SENSOR_COUNT]):
        raise ValueError(f"{path.name}:{line_no}: sensor values must be binary")
    return values[SENSOR_COUNT], values[SENSOR_COUNT + 1]


def get_day_path(root: Path, house: str, day: int) -> Path:
    folder = root / house
    candidates = (folder / f"DAY_{day}.txt", folder / f"day_{day}.txt")
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    if folder.is_dir():
        wanted = f"day_{day}.txt".lower()
        for candidate in folder.iterdir():
            if candidate.is_file() and candidate.name.lower() == wanted:
                return candidate
    raise FileNotFoundError(f"Missing {house}/DAY_{day}.txt under {root}")


def read_day_labels(path: Path, rows_per_day: int) -> tuple[np.ndarray, dict[str, Any]]:
    labels = np.empty((rows_per_day, 2), dtype=np.int16)
    n = 0
    with path.open("r", encoding="utf-8-sig") as handle:
        for line_no, line in enumerate(handle, 1):
            item = parse_label_record(line, path, line_no)
            if item is None:
                continue
            if n >= rows_per_day:
                raise ValueError(f"{path.name}: more than {rows_per_day} non-empty rows")
            labels[n, 0], labels[n, 1] = item
            n += 1
    if n != rows_per_day:
        raise ValueError(f"{path.name}: expected {rows_per_day} rows, read {n}")
    return labels, {"file": path.name, "rows": int(n)}


def nearest_transition_info(
    event_time: int, transition_times: np.ndarray
) -> tuple[int | None, int | None, int | None]:
    """Return nearest time, absolute distance, and (transition - event) offset."""
    if transition_times.size == 0:
        return None, None, None
    idx = int(np.searchsorted(transition_times, event_time, side="left"))
    candidates: list[int] = []
    if idx < transition_times.size:
        candidates.append(int(transition_times[idx]))
    if idx > 0:
        candidates.append(int(transition_times[idx - 1]))
    nearest = min(candidates, key=lambda t: (abs(t - event_time), t))
    return nearest, abs(nearest - event_time), nearest - event_time


def transition_distance_array(
    length: int, transition_times: np.ndarray
) -> np.ndarray:
    """Vectorized nearest-transition distance for all seconds in a test stream."""
    times = np.arange(length, dtype=np.int64)
    if transition_times.size == 0:
        return np.full(length, np.iinfo(np.int32).max, dtype=np.int32)
    right = np.searchsorted(transition_times, times, side="left")
    left_i = np.maximum(right - 1, 0)
    right_i = np.minimum(right, transition_times.size - 1)
    left_d = np.abs(times - transition_times[left_i])
    right_d = np.abs(times - transition_times[right_i])
    return np.minimum(left_d, right_d).astype(np.int32)


def transition_times_from_labels(
    test_labels: np.ndarray, previous_day_last_label: int | None
) -> np.ndarray:
    """Times (relative to test start) where the annotated code changes."""
    prior = np.empty(test_labels.size, dtype=np.int16)
    if test_labels.size == 0:
        return np.empty(0, dtype=np.int64)
    if previous_day_last_label is None:
        prior[0] = test_labels[0]
    else:
        prior[0] = int(previous_day_last_label)
    if test_labels.size > 1:
        prior[1:] = test_labels[:-1]
    changed = np.flatnonzero(test_labels != prior).astype(np.int64)
    # At the first second of the entire ARAS sequence no prior label exists.
    if previous_day_last_label is None:
        changed = changed[changed != 0]
    return changed


def get_detail_events(group: dict[str, Any]) -> list[dict[str, Any]]:
    details = group.get("matches_and_errors")
    if not isinstance(details, list):
        raise ValueError("A 60-second match group is missing matches_and_errors")
    return details


def extract_spurious(group: dict[str, Any]) -> list[dict[str, Any]]:
    out = []
    for item in get_detail_events(group):
        if item.get("status") == "spurious_prediction":
            t = item.get("predicted_time_sec")
            if t is None:
                raise ValueError("spurious_prediction record has no predicted_time_sec")
            out.append({
                "time_sec": int(t),
                "prediction_score": item.get("prediction_score"),
            })
    return sorted(out, key=lambda x: x["time_sec"])


def extract_all_predicted_times(group: dict[str, Any]) -> set[int]:
    """Every test prediction time in the detailed matcher output (matched or not)."""
    return {
        int(item["predicted_time_sec"])
        for item in get_detail_events(group)
        if item.get("predicted_time_sec") is not None
    }


def nearest_info_dict(t: int, same_times: np.ndarray, other_times: np.ndarray) -> dict[str, Any]:
    same_t, same_d, same_delta = nearest_transition_info(t, same_times)
    other_t, other_d, other_delta = nearest_transition_info(t, other_times)
    return {
        "nearest_same_resident_transition_sec": same_t,
        "nearest_same_resident_transition_distance_sec": same_d,
        "same_resident_transition_minus_prediction_sec": same_delta,
        "nearest_other_resident_transition_sec": other_t,
        "nearest_other_resident_transition_distance_sec": other_d,
        "other_resident_transition_minus_prediction_sec": other_delta,
    }


def proximity_class(same_near: bool, other_near: bool) -> str:
    if same_near and other_near:
        return "both_residents"
    if same_near:
        return "same_resident_only"
    if other_near:
        return "other_resident_only"
    return "neither_resident"


def summarize_proximity(
    event_times: list[int],
    same_times: np.ndarray,
    other_times: np.ndarray,
    test_length: int,
    windows: tuple[int, ...] = PROXIMITY_WINDOWS,
) -> list[dict[str, Any]]:
    rows = []
    for window in windows:
        eligible = [t for t in event_times if t >= window and t < test_length - window]
        same_count = other_count = both_count = same_only = other_only = neither = 0
        other_before = other_after = other_coincident = 0
        for t in eligible:
            _, same_d, _ = nearest_transition_info(t, same_times)
            _, other_d, _ = nearest_transition_info(t, other_times)
            same_near = same_d is not None and same_d <= window
            other_near = other_d is not None and other_d <= window
            same_count += int(same_near)
            other_count += int(other_near)
            if other_near:
                _, _, other_delta = nearest_transition_info(t, other_times)
                if other_delta is not None and other_delta < 0:
                    other_before += 1
                elif other_delta is not None and other_delta > 0:
                    other_after += 1
                else:
                    other_coincident += 1
            category = proximity_class(same_near, other_near)
            if category == "both_residents":
                both_count += 1
            elif category == "same_resident_only":
                same_only += 1
            elif category == "other_resident_only":
                other_only += 1
            else:
                neither += 1
        n = len(eligible)
        rows.append({
            "window_seconds": int(window),
            "edge_rule": "Only events at least window_seconds from both test-partition edges are eligible.",
            "eligible_event_count": n,
            "near_same_resident_transition_count": same_count,
            "near_same_resident_transition_rate": same_count / n if n else None,
            "near_other_resident_transition_count": other_count,
            "near_other_resident_transition_rate": other_count / n if n else None,
            "other_transition_before_prediction_count": other_before,
            "other_transition_after_prediction_count": other_after,
            "other_transition_coincident_count": other_coincident,
            "both_residents_count": both_count,
            "same_resident_only_count": same_only,
            "other_resident_only_count": other_only,
            "neither_resident_count": neither,
        })
    return rows


def activity_stratum(t: int, test_start_day: int, target_labels: np.ndarray, rows_per_day: int) -> tuple[int, int, int]:
    day = test_start_day + (t // rows_per_day)
    sec_of_day = t % rows_per_day
    hour = sec_of_day // 3600
    return day, hour, int(target_labels[t])


def make_control_pools(
    target_labels: np.ndarray,
    same_transition_times: np.ndarray,
    predicted_times: set[int],
    test_start_day: int,
    rows_per_day: int,
    max_window: int,
) -> dict[tuple[int, int, int], np.ndarray]:
    """Candidate seconds matched by day/hour/target label and away from own transitions."""
    n = int(target_labels.size)
    own_distance = transition_distance_array(n, same_transition_times)
    candidate = np.zeros(n, dtype=bool)
    lo, hi = max_window, n - max_window
    if hi <= lo:
        return {}
    candidate[lo:hi] = own_distance[lo:hi] > EVALUATION_TOLERANCE
    for t in predicted_times:
        if 0 <= t < n:
            candidate[t] = False
    pools: dict[tuple[int, int, int], np.ndarray] = {}
    n_days = (n + rows_per_day - 1) // rows_per_day
    for day_i in range(n_days):
        day_start = day_i * rows_per_day
        day_end = min(n, day_start + rows_per_day)
        for hour in range(24):
            lo_h = day_start + hour * 3600
            hi_h = min(day_end, lo_h + 3600)
            if lo_h >= hi_h:
                continue
            local = np.arange(lo_h, hi_h, dtype=np.int64)
            valid = candidate[lo_h:hi_h]
            if not np.any(valid):
                continue
            local = local[valid]
            codes = target_labels[local]
            for code in np.unique(codes):
                selected = local[codes == code]
                if selected.size:
                    pools[(test_start_day + day_i, hour, int(code))] = selected
    return pools


def build_matched_controls(
    fp_records: list[dict[str, Any]],
    target_labels: np.ndarray,
    same_transition_times: np.ndarray,
    other_transition_times: np.ndarray,
    predicted_times: set[int],
    test_start_day: int,
    rows_per_day: int,
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    n = int(target_labels.size)
    max_window = max(PROXIMITY_WINDOWS)
    pools = make_control_pools(
        target_labels, same_transition_times, predicted_times,
        test_start_day, rows_per_day, max_window,
    )
    same_dist = transition_distance_array(n, same_transition_times)
    eligible_by_key: dict[tuple[int, int, int], list[dict[str, Any]]] = defaultdict(list)
    excluded_not_isolated = 0
    excluded_edge = 0
    for event in fp_records:
        t = int(event["prediction_time_sec_from_test_start"])
        if t < max_window or t >= n - max_window:
            excluded_edge += 1
            continue
        if same_dist[t] <= EVALUATION_TOLERANCE:
            excluded_not_isolated += 1
            continue
        key = activity_stratum(t, test_start_day, target_labels, rows_per_day)
        eligible_by_key[key].append(event)

    rng = np.random.default_rng(seed)
    controls: list[dict[str, Any]] = []
    unmatched = 0
    for key, events in sorted(eligible_by_key.items()):
        pool = pools.get(key, np.empty(0, dtype=np.int64))
        count = min(len(events), int(pool.size))
        if count == 0:
            unmatched += len(events)
            continue
        # Each candidate second is used at most once within this detector/stream.
        chosen = rng.choice(pool, size=count, replace=False)
        # Deterministic event order, randomized control assignment.
        for event, control_time in zip(events[:count], chosen.tolist()):
            t = int(control_time)
            info = nearest_info_dict(t, same_transition_times, other_transition_times)
            controls.append({
                "paired_false_positive_time_sec": int(event["prediction_time_sec_from_test_start"]),
                "control_time_sec": t,
                "control_day": int(key[0]),
                "control_hour": int(key[1]),
                "matched_target_activity_code": int(key[2]),
                **info,
            })
        unmatched += len(events) - count
    controls.sort(key=lambda x: x["paired_false_positive_time_sec"])
    metadata = {
        "matching_method": (
            "One control second per eligible false positive, sampled without replacement within each run/stream "
            "from the same household, test day, clock hour, and target-resident annotated activity code. "
            "Controls are at least 600 seconds from test edges, more than 60 seconds from any target-resident "
            "annotated transition, and are not any predicted event time from that detector output."
        ),
        "eligible_false_positives_before_control_availability": int(sum(map(len, eligible_by_key.values()))),
        "matched_control_pairs": int(len(controls)),
        "unmatched_due_to_insufficient_control_seconds": int(unmatched),
        "excluded_false_positives_within_60_seconds_of_same_resident_transition": int(excluded_not_isolated),
        "excluded_false_positives_within_max_window_of_test_edge": int(excluded_edge),
        "unique_control_seconds": int(len({x["control_time_sec"] for x in controls})),
        "seed": int(seed),
    }
    return controls, metadata


def compare_fp_to_controls(
    fp_records: list[dict[str, Any]],
    controls: list[dict[str, Any]],
    same_times: np.ndarray,
    other_times: np.ndarray,
    test_length: int,
) -> list[dict[str, Any]]:
    """Paired descriptive rates; no independence-based significance test is claimed."""
    rows = []
    for window in PROXIMITY_WINDOWS:
        n = len(controls)
        fp_other = control_other = fp_same = control_same = 0
        fp_other_yes_control_no = fp_other_no_control_yes = 0
        fp_both = control_both = 0
        for pair in controls:
            ft = int(pair["paired_false_positive_time_sec"])
            ct = int(pair["control_time_sec"])
            _, f_same_d, _ = nearest_transition_info(ft, same_times)
            _, f_other_d, _ = nearest_transition_info(ft, other_times)
            _, c_same_d, _ = nearest_transition_info(ct, same_times)
            _, c_other_d, _ = nearest_transition_info(ct, other_times)
            f_s = f_same_d is not None and f_same_d <= window
            f_o = f_other_d is not None and f_other_d <= window
            c_s = c_same_d is not None and c_same_d <= window
            c_o = c_other_d is not None and c_other_d <= window
            fp_same += int(f_s)
            fp_other += int(f_o)
            control_same += int(c_s)
            control_other += int(c_o)
            fp_both += int(f_s and f_o)
            control_both += int(c_s and c_o)
            fp_other_yes_control_no += int(f_o and not c_o)
            fp_other_no_control_yes += int((not f_o) and c_o)
        rows.append({
            "window_seconds": int(window),
            "matched_pairs": n,
            "false_positive_near_other_transition_count": fp_other,
            "false_positive_near_other_transition_rate": fp_other / n if n else None,
            "control_near_other_transition_count": control_other,
            "control_near_other_transition_rate": control_other / n if n else None,
            "paired_other_transition_proximity_difference_percentage_points": (
                100.0 * (fp_other - control_other) / n if n else None
            ),
            "discordant_pairs_fp_near_other_control_not_near": fp_other_yes_control_no,
            "discordant_pairs_fp_not_near_other_control_near": fp_other_no_control_yes,
            "false_positive_near_same_resident_transition_rate": fp_same / n if n else None,
            "control_near_same_resident_transition_rate": control_same / n if n else None,
            "false_positive_near_both_residents_count": fp_both,
            "control_near_both_residents_count": control_both,
            "interpretation_note": "Descriptive matched-pair contrast only; event dependence is not modeled and no causal or inferential claim is made.",
        })
    return rows


def get_source_group_index(items: list[dict[str, Any]], keys: tuple[str, ...]) -> dict[tuple[Any, ...], dict[str, Any]]:
    out: dict[tuple[Any, ...], dict[str, Any]] = {}
    for item in items:
        key = tuple(item.get(k) for k in keys)
        if key in out:
            raise ValueError(f"Duplicate source report group: {key}")
        out[key] = item
    return out


def check_report_compatibility(exp12: dict[str, Any], exp13: dict[str, Any]) -> tuple[dict[str, bool], dict[str, Any]]:
    if exp12.get("experiment") != "12_aras_direct_sensor_only_transition_detection":
        raise ValueError("--direct-json is not a recognized Experiment 12 report")
    if exp13.get("experiment") != "13_aras_controlled_direct_vs_indirect_extratrees":
        raise ValueError("--exp13-json is not a recognized Experiment 13 report")
    d12 = exp12.get("data_and_split", {})
    d13 = exp13.get("dataset_and_split", {})
    checks = {
        "experiment12_identity_valid": exp12.get("experiment") == "12_aras_direct_sensor_only_transition_detection",
        "experiment13_identity_valid": exp13.get("experiment") == "13_aras_controlled_direct_vs_indirect_extratrees",
        "same_house_list": d12.get("houses") == d13.get("houses"),
        "same_resident_stream_list": d12.get("resident_streams") == d13.get("resident_streams"),
        "same_test_day_range": d12.get("test_days") == d13.get("test_days"),
        "same_rows_per_day": d12.get("rows_per_day") == d13.get("rows_per_day"),
        "exp12_integrity_passed": bool(exp12.get("integrity_audit", {}).get("all_checks_passed")),
        "exp13_integrity_passed": bool(exp13.get("integrity_audit", {}).get("all_checks_passed")),
        "exp13_processed_expected_daily_files": exp13.get("input_validation", {}).get("files_processed") == exp13.get("input_validation", {}).get("expected_files"),
        "exp13_has_no_input_errors": not exp13.get("input_validation", {}).get("errors"),
    }
    metadata = {
        "houses": d13.get("houses", []),
        "resident_streams": d13.get("resident_streams", []),
        "test_days": d13.get("test_days"),
        "rows_per_day": d13.get("rows_per_day"),
    }
    if not all(checks.values()):
        failed = [k for k, v in checks.items() if not v]
        raise ValueError("Experiment 12/13 report compatibility/integrity checks failed: " + ", ".join(failed))
    return checks, metadata


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Experiment 14: post-hoc false-positive proximity analysis using frozen Exp12/13 predictions."
    )
    parser.add_argument("--data-root", type=Path, required=True,
                        help="ARAS dataset root containing HouseA and HouseB directories")
    parser.add_argument("--direct-json", type=Path, required=True,
                        help="Experiment 12 aras12_complete_analysis.json")
    parser.add_argument("--exp13-json", type=Path, required=True,
                        help="Experiment 13 aras13_controlled_direct_vs_indirect_extratrees.json")
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="Directory for the single Experiment 14 JSON report")
    parser.add_argument("--seed", type=int, default=14014,
                        help="Random seed for matched-control selection (default: 14014)")
    args = parser.parse_args()

    t0 = time.time()
    for p in (args.direct_json, args.exp13_json):
        if not p.is_file():
            raise FileNotFoundError(p)
    if not args.data_root.is_dir():
        raise FileNotFoundError(f"ARAS data root not found: {args.data_root}")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    exp12 = json.loads(args.direct_json.read_text(encoding="utf-8"))
    exp13 = json.loads(args.exp13_json.read_text(encoding="utf-8"))
    report_checks, meta = check_report_compatibility(exp12, exp13)

    houses = list(meta["houses"])
    residents = list(meta["resident_streams"])
    if len(residents) != 2:
        raise ValueError("This experiment expects exactly two resident streams per household")
    rows_per_day = int(meta["rows_per_day"])
    test_start_day, test_end_day = map(int, meta["test_days"])
    if test_end_day < test_start_day:
        raise ValueError("Invalid test day range")
    test_days = list(range(test_start_day, test_end_day + 1))
    test_len = len(test_days) * rows_per_day
    max_window = max(PROXIMITY_WINDOWS)
    if test_len <= 2 * max_window:
        raise ValueError("Test partition is too short for the configured +/-600-second edge rule")

    direct_groups = get_source_group_index(
        exp12.get("test_event_matches_at_60_seconds", []),
        ("house", "resident_stream", "model_variant"),
    )
    indirect_groups = get_source_group_index(
        exp13.get("indirect_test_matches_at_60_seconds", []),
        ("house", "resident_stream", "feature_family", "prediction_variant"),
    )
    direct_metric_pooled = get_source_group_index(
        exp12.get("test_event_metrics_pooled_by_tolerance", []),
        ("model_variant", "tolerance_seconds"),
    )
    exp13_direct_metric_pooled = get_source_group_index(
        exp13.get("direct_test_event_metrics_pooled_by_tolerance", []),
        ("model_variant", "tolerance_seconds"),
    )
    indirect_metric_pooled = get_source_group_index(
        exp13.get("indirect_test_event_metrics_pooled_by_tolerance", []),
        ("feature_family", "prediction_variant", "tolerance_seconds"),
    )

    # Read only test labels plus the last annotation from the preceding day.
    labels_by_house: dict[str, dict[str, Any]] = {}
    file_inventory: list[dict[str, Any]] = []
    for house in houses:
        previous_last: tuple[int, int] | None = None
        if test_start_day > 1:
            previous_path = get_day_path(args.data_root, house, test_start_day - 1)
            previous, m = read_day_labels(previous_path, rows_per_day)
            previous_last = (int(previous[-1, 0]), int(previous[-1, 1]))
            file_inventory.append({"house": house, "day": test_start_day - 1, **m, "purpose": "preceding-day transition context"})
        day_arrays = []
        for day in test_days:
            path = get_day_path(args.data_root, house, day)
            day_labels, m = read_day_labels(path, rows_per_day)
            day_arrays.append(day_labels)
            file_inventory.append({"house": house, "day": day, **m, "purpose": "test-period resident annotations"})
        joined = np.concatenate(day_arrays, axis=0)
        if joined.shape != (test_len, 2):
            raise ValueError(f"Unexpected test label matrix for {house}: {joined.shape}")
        labels_by_house[house] = {
            "labels": joined,
            "previous_last": previous_last,
            "transition_times": {},
        }
        for i, resident in enumerate(residents):
            prev = None if previous_last is None else previous_last[i]
            labels_by_house[house]["transition_times"][resident] = transition_times_from_labels(joined[:, i], prev)

    # Confirm raw-label transition counts agree with the reference event counts
    # stored in both experiment reports, before interpreting detector false alarms.
    reference_count_checks: dict[str, bool] = {}
    reference_count_evidence: list[dict[str, Any]] = []
    for house in houses:
        for resident in residents:
            raw_count = int(labels_by_house[house]["transition_times"][resident].size)
            key12 = [k for k in direct_groups if k[0] == house and k[1] == resident and k[2] == "extra_trees_current_state_and_flip"]
            key13 = [k for k in indirect_groups if k[0] == house and k[1] == resident and k[2] == "current_state_and_flip" and k[3] == "causal_debounce_selected"]
            if len(key12) != 1 or len(key13) != 1:
                raise ValueError(f"Missing expected direct or indirect reference group for {house}/{resident}")
            c12 = int(direct_groups[key12[0]].get("reference_event_count", -1))
            c13 = int(indirect_groups[key13[0]].get("reference_event_count", -1))
            ok = raw_count == c12 == c13
            reference_count_checks[f"{house}_{resident}_raw_transition_count_matches_reports"] = ok
            reference_count_evidence.append({
                "house": house, "resident_stream": resident,
                "raw_annotation_transition_count": raw_count,
                "experiment12_reference_event_count": c12,
                "experiment13_reference_event_count": c13,
                "passed": ok,
            })
    if not all(reference_count_checks.values()):
        failures = [k for k, v in reference_count_checks.items() if not v]
        raise ValueError("Raw ARAS transition counts do not reconcile with source reports: " + ", ".join(failures))

    primary_runs: list[dict[str, Any]] = []
    raw_sensitivity_runs: list[dict[str, Any]] = []
    for house in houses:
        for resident in residents:
            for model_variant, feature_family in DIRECT_VARIANTS.items():
                key = (house, resident, model_variant)
                if key not in direct_groups:
                    raise ValueError(f"Missing direct ExtraTrees 60-second event group: {key}")
                source = direct_groups[key]
                primary_runs.append({
                    "detector_id": f"direct_extratrees_{feature_family}",
                    "method": "direct_binary_transition_detector",
                    "house": house, "resident_stream": resident,
                    "feature_family": feature_family,
                    "prediction_variant": "validation_threshold_selected",
                    "threshold_or_confirmation": {"selected_probability_threshold": source.get("selected_threshold")},
                    "source_group": source,
                })
            for feature_family in ("current_state_and_flip", "temporal_sensor_history"):
                for prediction_variant in INDIRECT_VARIANTS:
                    key = (house, resident, feature_family, prediction_variant)
                    if key not in indirect_groups:
                        raise ValueError(f"Missing indirect 60-second event group: {key}")
                    source = indirect_groups[key]
                    run = {
                        "detector_id": f"indirect_extratrees_{feature_family}",
                        "method": "indirect_multiclass_activity_classifier_then_label_change",
                        "house": house, "resident_stream": resident,
                        "feature_family": feature_family,
                        "prediction_variant": prediction_variant,
                        "threshold_or_confirmation": {
                            "confirmation_seconds": source.get("confirmation_seconds")
                        },
                        "source_group": source,
                    }
                    if prediction_variant == "causal_debounce_selected":
                        primary_runs.append(run)
                    else:
                        raw_sensitivity_runs.append(run)

    # Reconcile counts of false positives extracted from detailed match records
    # with their pooled metric rows at exactly +/-60 seconds.
    source_count_checks: dict[str, bool] = {}
    source_count_evidence: list[dict[str, Any]] = []
    for run in primary_runs:
        src = run["source_group"]
        n_fp = len(extract_spurious(src))
        if run["method"] == "direct_binary_transition_detector":
            mv = next(k for k, v in DIRECT_VARIANTS.items() if v == run["feature_family"])
            metric = direct_metric_pooled[(mv, EVALUATION_TOLERANCE)]
            metric_fp = int(metric["pooled_false_positive"])
            # Also reconcile Exp13's direct reference metrics for the same model.
            m13 = exp13_direct_metric_pooled[(mv, EVALUATION_TOLERANCE)]
            metric_fp_13 = int(m13["pooled_false_positive"])
            ok = metric_fp == metric_fp_13
            source_count_checks[f"direct_{run['feature_family']}_pooled_fp_metric_agreement"] = ok
            source_count_evidence.append({"detector": run["detector_id"], "source_detail_group_fp_count_this_stream": n_fp,
                                          "exp12_pooled_fp": metric_fp, "exp13_pooled_fp": metric_fp_13,
                                          "pooled_metrics_agree": ok})
        else:
            metric = indirect_metric_pooled[(run["feature_family"], "causal_debounce_selected", EVALUATION_TOLERANCE)]
            metric_fp = int(metric["false_positive"])
            # Per-run detailed group will be checked again after aggregation below.
            source_count_evidence.append({"detector": run["detector_id"], "house": run["house"], "resident_stream": run["resident_stream"],
                                          "source_detail_group_fp_count": n_fp, "pooled_metric_fp_for_all_streams": metric_fp,
                                          "pooled_metric_check_deferred_to_aggregate": True})

    # Run per-stream false-positive proximity diagnostics and matched controls.
    primary_stream_results: list[dict[str, Any]] = []
    all_primary_event_details: list[dict[str, Any]] = []
    control_match_summaries: list[dict[str, Any]] = []
    run_counter = 0
    for run in primary_runs:
        run_counter += 1
        house, resident = run["house"], run["resident_stream"]
        other = residents[1] if resident == residents[0] else residents[0]
        house_data = labels_by_house[house]
        target_labels = house_data["labels"][:, residents.index(resident)]
        same_times = house_data["transition_times"][resident]
        other_times = house_data["transition_times"][other]
        same_dist_all = transition_distance_array(test_len, same_times)
        source_group = run["source_group"]
        raw_fp_events = extract_spurious(source_group)
        predicted_times = extract_all_predicted_times(source_group)
        event_records: list[dict[str, Any]] = []
        for event in raw_fp_events:
            t = int(event["time_sec"])
            if t < 0 or t >= test_len:
                raise ValueError(f"Out-of-range false-positive time {t} in {run['detector_id']} {house}/{resident}")
            info = nearest_info_dict(t, same_times, other_times)
            event_record = {
                "house": house,
                "resident_stream": resident,
                "other_resident_stream": other,
                "detector_id": run["detector_id"],
                "method": run["method"],
                "feature_family": run["feature_family"],
                "prediction_variant": run["prediction_variant"],
                "source_matcher_status": "spurious_prediction_at_60s",
                "prediction_time_sec_from_test_start": t,
                "prediction_score": event.get("prediction_score"),
                "test_day": int(test_start_day + t // rows_per_day),
                "second_of_day": int(t % rows_per_day),
                "hour_of_day": int((t % rows_per_day) // 3600),
                "target_resident_activity_code_at_prediction": int(target_labels[t]),
                "nearest_same_resident_transition_sec": info["nearest_same_resident_transition_sec"],
                "nearest_same_resident_transition_distance_sec": info["nearest_same_resident_transition_distance_sec"],
                "same_resident_transition_minus_prediction_sec": info["same_resident_transition_minus_prediction_sec"],
                "nearest_other_resident_transition_sec": info["nearest_other_resident_transition_sec"],
                "nearest_other_resident_transition_distance_sec": info["nearest_other_resident_transition_distance_sec"],
                "other_resident_transition_minus_prediction_sec": info["other_resident_transition_minus_prediction_sec"],
                "within_proximity_windows": {},
                "matched_control": None,
            }
            for window in PROXIMITY_WINDOWS:
                same_d = info["nearest_same_resident_transition_distance_sec"]
                other_d = info["nearest_other_resident_transition_distance_sec"]
                same_near = same_d is not None and same_d <= window
                other_near = other_d is not None and other_d <= window
                event_record["within_proximity_windows"][str(window)] = {
                    "same_resident_transition": bool(same_near),
                    "other_resident_transition": bool(other_near),
                    "category": proximity_class(same_near, other_near),
                    "eligible_for_rate": bool(t >= window and t < test_len - window),
                }
            event_records.append(event_record)

        controls, control_meta = build_matched_controls(
            event_records, target_labels, same_times, other_times, predicted_times,
            test_start_day, rows_per_day, args.seed + run_counter * 1000,
        )
        controls_by_fp = {int(x["paired_false_positive_time_sec"]): x for x in controls}
        for event_record in event_records:
            paired = controls_by_fp.get(int(event_record["prediction_time_sec_from_test_start"]))
            if paired:
                cp = int(paired["control_time_sec"])
                cinfo = nearest_info_dict(cp, same_times, other_times)
                event_record["matched_control"] = {
                    "control_time_sec_from_test_start": cp,
                    "control_day": int(test_start_day + cp // rows_per_day),
                    "control_second_of_day": int(cp % rows_per_day),
                    "control_hour_of_day": int((cp % rows_per_day) // 3600),
                    "matched_target_activity_code": int(target_labels[cp]),
                    **cinfo,
                    "within_proximity_windows": {
                        str(w): {
                            "same_resident_transition": cinfo["nearest_same_resident_transition_distance_sec"] is not None and cinfo["nearest_same_resident_transition_distance_sec"] <= w,
                            "other_resident_transition": cinfo["nearest_other_resident_transition_distance_sec"] is not None and cinfo["nearest_other_resident_transition_distance_sec"] <= w,
                        } for w in PROXIMITY_WINDOWS
                    },
                }

        prox_summary = summarize_proximity(
            [int(x["prediction_time_sec_from_test_start"]) for x in event_records],
            same_times, other_times, test_len,
        )
        paired_summary = compare_fp_to_controls(event_records, controls, same_times, other_times, test_len)
        all_primary_event_details.extend(event_records)
        control_match_summaries.append({
            "detector_id": run["detector_id"], "house": house, "resident_stream": resident,
            **control_meta,
            "paired_proximity_comparison": paired_summary,
        })
        primary_stream_results.append({
            "detector_id": run["detector_id"],
            "method": run["method"], "house": house, "resident_stream": resident,
            "feature_family": run["feature_family"],
            "prediction_variant": run["prediction_variant"],
            "threshold_or_confirmation": run["threshold_or_confirmation"],
            "false_positive_count_at_60s": int(len(event_records)),
            "raw_reference_event_count": int(source_group.get("reference_event_count", -1)),
            "raw_predicted_event_count": int(source_group.get("predicted_event_count", -1)),
            "test_partition_seconds": int(test_len),
            "same_resident_annotation_transition_count": int(same_times.size),
            "other_resident_annotation_transition_count": int(other_times.size),
            "nearest_same_transition_distance_median_seconds": (
                float(np.median([x["nearest_same_resident_transition_distance_sec"] for x in event_records if x["nearest_same_resident_transition_distance_sec"] is not None]))
                if any(x["nearest_same_resident_transition_distance_sec"] is not None for x in event_records) else None
            ),
            "nearest_other_transition_distance_median_seconds": (
                float(np.median([x["nearest_other_resident_transition_distance_sec"] for x in event_records if x["nearest_other_resident_transition_distance_sec"] is not None]))
                if any(x["nearest_other_resident_transition_distance_sec"] is not None for x in event_records) else None
            ),
            "proximity_by_window": prox_summary,
            "matched_control_selection": control_meta,
            "matched_control_comparison_by_window": paired_summary,
        })

    # Raw, un-debounced indirect outputs are included as aggregate-only sensitivity
    # analyses because they contain tens of thousands of extra false-alarm events.
    raw_sensitivity_stream_results: list[dict[str, Any]] = []
    for run in raw_sensitivity_runs:
        house, resident = run["house"], run["resident_stream"]
        other = residents[1] if resident == residents[0] else residents[0]
        same_times = labels_by_house[house]["transition_times"][resident]
        other_times = labels_by_house[house]["transition_times"][other]
        raw_fp = extract_spurious(run["source_group"])
        prox = summarize_proximity([x["time_sec"] for x in raw_fp], same_times, other_times, test_len)
        raw_sensitivity_stream_results.append({
            "detector_id": run["detector_id"], "house": house, "resident_stream": resident,
            "feature_family": run["feature_family"],
            "prediction_variant": "raw_unfiltered",
            "confirmation_seconds": run["threshold_or_confirmation"].get("confirmation_seconds"),
            "false_positive_count_at_60s": int(len(raw_fp)),
            "raw_predicted_event_count": int(run["source_group"].get("predicted_event_count", -1)),
            "proximity_by_window": prox,
            "event_detail_note": "Aggregate-only sensitivity analysis; event-level records and matched controls are retained for validation-selected/debounced outputs only.",
        })

    # Aggregate selected-output stream summaries by detector across all 4 streams.
    pooled_selected: list[dict[str, Any]] = []
    detector_ids = sorted({x["detector_id"] for x in primary_stream_results})
    for detector_id in detector_ids:
        stream_rows = [x for x in primary_stream_results if x["detector_id"] == detector_id]
        pooled_fp = sum(x["false_positive_count_at_60s"] for x in stream_rows)
        pooled_proximity = []
        for window in PROXIMITY_WINDOWS:
            near_same = near_other = eligible = both = same_only = other_only = neither = 0
            other_before = other_after = other_coincident = 0
            for row in stream_rows:
                wrow = next(z for z in row["proximity_by_window"] if z["window_seconds"] == window)
                eligible += wrow["eligible_event_count"]
                near_same += wrow["near_same_resident_transition_count"]
                near_other += wrow["near_other_resident_transition_count"]
                other_before += wrow["other_transition_before_prediction_count"]
                other_after += wrow["other_transition_after_prediction_count"]
                other_coincident += wrow["other_transition_coincident_count"]
                both += wrow["both_residents_count"]
                same_only += wrow["same_resident_only_count"]
                other_only += wrow["other_resident_only_count"]
                neither += wrow["neither_resident_count"]
            pooled_proximity.append({
                "window_seconds": int(window),
                "eligible_false_positive_count": int(eligible),
                "near_same_resident_transition_count": int(near_same),
                "near_same_resident_transition_rate": near_same / eligible if eligible else None,
                "near_other_resident_transition_count": int(near_other),
                "near_other_resident_transition_rate": near_other / eligible if eligible else None,
                "other_transition_before_prediction_count": int(other_before),
                "other_transition_after_prediction_count": int(other_after),
                "other_transition_coincident_count": int(other_coincident),
                "both_residents_count": int(both), "same_resident_only_count": int(same_only),
                "other_resident_only_count": int(other_only), "neither_resident_count": int(neither),
            })
        pooled_selected.append({
            "detector_id": detector_id,
            "method": stream_rows[0]["method"],
            "feature_family": stream_rows[0]["feature_family"],
            "prediction_variant": stream_rows[0]["prediction_variant"],
            "stream_count": len(stream_rows),
            "pooled_false_positive_count_at_60s": int(pooled_fp),
            "proximity_by_window": pooled_proximity,
            "per_stream_false_positive_counts": [
                {"house": x["house"], "resident_stream": x["resident_stream"], "false_positive_count": x["false_positive_count_at_60s"]}
                for x in stream_rows
            ],
        })

    # Reconcile each indirect detector's detailed false-positive event counts to
    # the pooled Experiment 13 metrics at the selected (debounced) variant.
    for item in pooled_selected:
        if item["method"] == "indirect_multiclass_activity_classifier_then_label_change":
            key = (item["feature_family"], "causal_debounce_selected", EVALUATION_TOLERANCE)
            metric_fp = int(indirect_metric_pooled[key]["false_positive"])
            ok = metric_fp == item["pooled_false_positive_count_at_60s"]
            check_key = f"indirect_{item['feature_family']}_selected_fp_count_reconciles"
            source_count_checks[check_key] = ok
            source_count_evidence.append({
                "detector": item["detector_id"],
                "detailed_spurious_prediction_count_across_streams": item["pooled_false_positive_count_at_60s"],
                "exp13_pooled_metric_false_positive_count": metric_fp,
                "passed": ok,
            })

    # Direct detector detail counts also must reconcile to direct report metrics.
    for item in pooled_selected:
        if item["method"] == "direct_binary_transition_detector":
            model_variant = next(k for k, v in DIRECT_VARIANTS.items() if v == item["feature_family"])
            m12 = int(direct_metric_pooled[(model_variant, EVALUATION_TOLERANCE)]["pooled_false_positive"])
            m13 = int(exp13_direct_metric_pooled[(model_variant, EVALUATION_TOLERANCE)]["pooled_false_positive"])
            ok = item["pooled_false_positive_count_at_60s"] == m12 == m13
            source_count_checks[f"direct_{item['feature_family']}_detail_count_reconciles"] = ok

    raw_sensitivity_pooled: list[dict[str, Any]] = []
    for feature_family in ("current_state_and_flip", "temporal_sensor_history"):
        stream_rows = [x for x in raw_sensitivity_stream_results if x["feature_family"] == feature_family]
        window_rows = []
        for window in PROXIMITY_WINDOWS:
            eligible = near_same = near_other = both = same_only = other_only = neither = 0
            before = after = coincident = 0
            for stream_row in stream_rows:
                wrow = next(z for z in stream_row["proximity_by_window"] if z["window_seconds"] == window)
                eligible += wrow["eligible_event_count"]
                near_same += wrow["near_same_resident_transition_count"]
                near_other += wrow["near_other_resident_transition_count"]
                before += wrow["other_transition_before_prediction_count"]
                after += wrow["other_transition_after_prediction_count"]
                coincident += wrow["other_transition_coincident_count"]
                both += wrow["both_residents_count"]
                same_only += wrow["same_resident_only_count"]
                other_only += wrow["other_resident_only_count"]
                neither += wrow["neither_resident_count"]
            window_rows.append({
                "window_seconds": int(window), "eligible_false_positive_count": int(eligible),
                "near_same_resident_transition_count": int(near_same),
                "near_same_resident_transition_rate": near_same / eligible if eligible else None,
                "near_other_resident_transition_count": int(near_other),
                "near_other_resident_transition_rate": near_other / eligible if eligible else None,
                "other_transition_before_prediction_count": int(before),
                "other_transition_after_prediction_count": int(after),
                "other_transition_coincident_count": int(coincident),
                "both_residents_count": int(both), "same_resident_only_count": int(same_only),
                "other_resident_only_count": int(other_only), "neither_resident_count": int(neither),
            })
        raw_sensitivity_pooled.append({
            "feature_family": feature_family, "prediction_variant": "raw_unfiltered",
            "pooled_false_positive_count_at_60s": sum(x["false_positive_count_at_60s"] for x in stream_rows),
            "proximity_by_window": window_rows,
        })

    # Raw indirect event-detail totals must also reproduce Experiment 13's pooled raw metrics.
    for feature_family in ("current_state_and_flip", "temporal_sensor_history"):
        raw_total = sum(
            len(extract_spurious(run["source_group"]))
            for run in raw_sensitivity_runs if run["feature_family"] == feature_family
        )
        raw_metric = int(indirect_metric_pooled[(feature_family, "raw_unfiltered", EVALUATION_TOLERANCE)]["false_positive"])
        ok = raw_total == raw_metric
        source_count_checks[f"indirect_{feature_family}_raw_fp_count_reconciles"] = ok
        source_count_evidence.append({
            "detector": f"indirect_extratrees_{feature_family}_raw_unfiltered",
            "detailed_spurious_prediction_count_across_streams": int(raw_total),
            "exp13_pooled_metric_false_positive_count": raw_metric,
            "passed": ok,
        })

    all_checks = {**report_checks, **reference_count_checks, **source_count_checks}
    if not all(all_checks.values()):
        failures = [k for k, v in all_checks.items() if not v]
        raise ValueError("Experiment 14 integrity audit failed: " + ", ".join(failures))

    report = {
        "schema_version": "1.0",
        "experiment": "14_false_positive_other_resident_transition_association",
        "script_version": SCRIPT_VERSION,
        "purpose": "Post-hoc test-set diagnostic of whether resident-specific model false-positive detections are temporally associated with the other resident's ARAS annotated-label transitions.",
        "research_question": "Among a resident stream's false-positive transition detections, how often do detections occur near annotated-label transitions in the other resident's stream, and is this rate higher than in matched control seconds?",
        "interpretation_guardrail": "Temporal proximity is an association only. ARAS ambient sensors are shared household channels, and resident-reported annotated-label transitions are not independently verified physical activity boundaries. This analysis cannot identify who caused a sensor event or why a detector produced a false positive.",
        "source_reports": {
            "experiment12_direct_reference_json": str(args.direct_json),
            "experiment13_controlled_benchmark_json": str(args.exp13_json),
        },
        "dataset_and_test_partition": {
            "data_root": str(args.data_root),
            "houses": houses,
            "resident_streams": residents,
            "test_days": [test_start_day, test_end_day],
            "rows_per_day": rows_per_day,
            "test_seconds_per_stream": test_len,
            "files_read_by_experiment14": len(file_inventory),
            "file_inventory": file_inventory,
            "reference_event_count_reconciliation": reference_count_evidence,
        },
        "analysis_design": {
            "evaluation_false_positive_definition": "A predicted event with status='spurious_prediction' in the Experiment 12/13 one-to-one chronological event matcher at +/-60 seconds. Censored predictions are excluded.",
            "detectors_analyzed_in_primary_diagnostic": "Experiment 12 direct ExtraTrees current and temporal variants; Experiment 13 indirect ExtraTrees current and temporal variants after the validation-selected causal debounce.",
            "raw_indirect_sensitivity": "Experiment 13 raw/unfiltered indirect predictions are summarized by window only. Their event-level records and matched controls are omitted because raw false alarms are very numerous.",
            "reference_events": "Raw ARAS resident annotation-code changes in the test period. The preceding test day’s final annotation is used to detect a transition at the first test second.",
            "proximity_windows_seconds": list(PROXIMITY_WINDOWS),
            "edge_censoring": "For each +/-window result, an event is eligible only if it is at least that many seconds from both test-partition edges. The matched-control comparison uses the common +/-600-second interior.",
            "classification_categories": ["both_residents", "same_resident_only", "other_resident_only", "neither_resident"],
            "matched_control_design": "For target-isolated false positives (nearest same-resident transition >60 seconds), match one control second without replacement within each detector/stream, with the same household, test day, hour-of-day, and target-resident annotation code. Controls are at least 600 seconds from test edges, >60 seconds from the target resident's transitions, and are not predicted-event seconds from that detector output.",
            "matched_control_outcome": "Compare proximity to the other resident's annotated transitions in false-positive seconds versus matched control seconds. Report paired descriptive differences; no independence-based p-values or causal effects are claimed.",
            "offset_sign_convention": "other_resident_transition_minus_prediction_seconds: negative means the other resident's annotation changed before the prediction; positive means it changed after.",
            "prediction_thresholds_or_debounce": "All are frozen values carried from Experiment 12/13. Experiment 14 performs no threshold, model, or debounce selection.",
        },
        "source_false_positive_count_reconciliation": source_count_evidence,
        "primary_pooled_results": pooled_selected,
        "primary_per_stream_results": primary_stream_results,
        "matched_control_results": control_match_summaries,
        "false_positive_event_details": all_primary_event_details,
        "raw_indirect_sensitivity_pooled": raw_sensitivity_pooled,
        "raw_indirect_sensitivity_per_stream": raw_sensitivity_stream_results,
        "integrity_audit": {
            "checks": all_checks,
            "all_checks_passed": bool(all(all_checks.values())),
        },
        "limitations": [
            "A false positive is defined relative to the one-to-one +/-60-second matching rule; a prediction may be unmatched by that rule even when a same-resident annotated transition is nearby but already matched to another prediction.",
            "Annotated-label transitions are resident-reported annotations, not independently verified physical activity boundaries.",
            "The 20 ambient sensor channels are shared household sensors; event proximity does not establish which resident generated a sensor change.",
            "The matched-control procedure controls household, day, clock hour, and the target resident's current annotated activity code, but not every contextual factor or sensor state.",
            "The four resident streams come from only two households. Pooled event rates are descriptive and should not be treated as independent population-level observations.",
            "The analysis does not establish causality, responsibility, physical co-presence, or the actual reason for a false-positive prediction.",
            "Raw/unfiltered indirect outputs are reported only as aggregate sensitivity results; matched controls and detailed records are retained for the validation-selected/debounced primary outputs.",
        ],
        "runtime_seconds": round(time.time() - t0, 3),
    }
    out_path = args.output_dir / "aras14_false_positive_other_resident_association.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print("\nExperiment 14 completed.")
    print(f"Output: {out_path}")
    print(f"Integrity checks: {sum(all_checks.values())}/{len(all_checks)} passed")
    for item in pooled_selected:
        print(f"  {item['detector_id']}: {item['pooled_false_positive_count_at_60s']} false positives")
    print(f"Runtime: {report['runtime_seconds']:.1f} seconds")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise
