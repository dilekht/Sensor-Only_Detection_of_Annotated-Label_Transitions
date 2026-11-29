#!/usr/bin/env python3
"""Experiment 08: event-level evaluation of ARAS annotated-label transitions.

Reproduces the Experiment 07 training pipeline and evaluates transitions in the
held-out test period (days 25-30) for the two sensor-only decision trees.

IMPORTANT: The reference events are changes in ARAS resident annotations, not
independently verified physical activity boundaries. Predicted events are
changes in the classifier's predicted label sequence. No smoothing is applied.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

try:
    import numpy as np
except ImportError as exc:
    raise SystemExit(
        "Missing dependency: numpy. Install with: py -3.11 -m pip install numpy scikit-learn"
    ) from exc

try:
    from sklearn.tree import DecisionTreeClassifier
except ImportError as exc:
    raise SystemExit(
        "Missing dependency: scikit-learn. Install with: py -3.11 -m pip install numpy scikit-learn"
    ) from exc

SENSOR_COUNT = 20
EXPECTED_COLUMNS = 22
WINDOWS = (5, 30, 60)
MODELS = (
    "decision_tree_current_sensors",
    "decision_tree_temporal_sensor_windows",
)
TOLERANCES = (0, 1, 5, 30, 60, 300)


def parse_record(line: str, path: Path, line_no: int) -> List[int] | None:
    stripped = line.strip().lstrip("\ufeff")
    if not stripped:
        return None
    fields = [x for x in re.split(r"[\s,;|]+", stripped) if x]
    if len(fields) != EXPECTED_COLUMNS:
        raise ValueError(
            f"{path.name}:{line_no}: expected {EXPECTED_COLUMNS} values; got {len(fields)}"
        )
    try:
        values = [int(x) for x in fields]
    except ValueError as exc:
        raise ValueError(f"{path.name}:{line_no}: non-integer value") from exc
    if any(x not in (0, 1) for x in values[:SENSOR_COUNT]):
        raise ValueError(f"{path.name}:{line_no}: sensor values must be binary (0/1)")
    return values


def read_day(path: Path, rows_per_day: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    sensors: List[List[int]] = []
    r1: List[int] = []
    r2: List[int] = []
    with path.open("r", encoding="utf-8-sig", errors="strict") as handle:
        for line_no, line in enumerate(handle, 1):
            row = parse_record(line, path, line_no)
            if row is None:
                continue
            sensors.append(row[:SENSOR_COUNT])
            r1.append(row[20])
            r2.append(row[21])
    if len(sensors) != rows_per_day:
        raise ValueError(f"{path.name}: expected {rows_per_day} rows; found {len(sensors)}")
    return (
        np.asarray(sensors, dtype=np.uint8),
        np.asarray(r1, dtype=np.int16),
        np.asarray(r2, dtype=np.int16),
    )


def get_day_path(root: Path, house: str, day: int) -> Path:
    for name in (f"DAY_{day}.txt", f"day_{day}.txt"):
        candidate = root / house / name
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Missing {house}/DAY_{day}.txt under {root}")


def make_features(sensor: np.ndarray, history: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build same 20 current + 60 trailing ON-fraction features as Experiment 07."""
    current = sensor.astype(np.float32, copy=False)
    if history.size:
        combined = np.concatenate((history, sensor), axis=0).astype(np.int32, copy=False)
    else:
        combined = sensor.astype(np.int32, copy=False)
    prefix = np.zeros((combined.shape[0] + 1, SENSOR_COUNT), dtype=np.int32)
    np.cumsum(combined, axis=0, dtype=np.int32, out=prefix[1:])
    n = sensor.shape[0]
    end = history.shape[0] + np.arange(n, dtype=np.int32) + 1
    blocks = [current]
    for window in WINDOWS:
        start = np.maximum(0, end - window)
        sums = prefix[end] - prefix[start]
        denom = (end - start).astype(np.float32)[:, None]
        blocks.append(sums.astype(np.float32) / denom)
    temporal = np.concatenate(blocks, axis=1).astype(np.float32, copy=False)
    next_history = combined[-(max(WINDOWS) - 1):].astype(np.uint8, copy=True)
    return current, temporal, next_history


def collect_training_samples(
    data_root: Path, house: str, args: argparse.Namespace
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], Dict[str, set[int]], dict]:
    rngs = {"R1": np.random.default_rng(args.seed), "R2": np.random.default_rng(args.seed + 1)}
    xs_current = {r: [] for r in ("R1", "R2")}
    xs_temporal = {r: [] for r in ("R1", "R2")}
    ys = {r: [] for r in ("R1", "R2")}
    actual = {r: Counter() for r in ("R1", "R2")}
    sampled = {r: Counter() for r in ("R1", "R2")}
    history = np.empty((0, SENSOR_COUNT), dtype=np.uint8)

    for day in range(1, args.train_end_day + 1):
        path = get_day_path(data_root, house, day)
        x, y1, y2 = read_day(path, args.rows_per_day)
        xc, xt, history = make_features(x, history)
        for resident, y in (("R1", y1), ("R2", y2)):
            labels, counts = np.unique(y, return_counts=True)
            actual[resident].update({int(k): int(v) for k, v in zip(labels, counts)})
            for label in labels:
                indices = np.flatnonzero(y == label)
                take = min(args.max_samples_per_class_per_day, indices.size)
                if take < indices.size:
                    indices = rngs[resident].choice(indices, size=take, replace=False)
                indices = np.asarray(indices, dtype=np.int64)
                xs_current[resident].append(xc[indices])
                xs_temporal[resident].append(xt[indices])
                ys[resident].append(y[indices])
                sampled[resident][int(label)] += int(indices.size)

    xcur = {}
    xtmp = {}
    ytrain = {}
    train_labels = {}
    sample_summary = {}
    for resident in ("R1", "R2"):
        xcur[resident] = np.concatenate(xs_current[resident]).astype(np.float32, copy=False)
        xtmp[resident] = np.concatenate(xs_temporal[resident]).astype(np.float32, copy=False)
        ytrain[resident] = np.concatenate(ys[resident]).astype(np.int16, copy=False)
        train_labels[resident] = set(int(v) for v in np.unique(ytrain[resident]))
        sample_summary[resident] = {
            "available_training_seconds": int(sum(actual[resident].values())),
            "sampled_training_seconds": int(sum(sampled[resident].values())),
            "training_class_count": len(train_labels[resident]),
            "training_majority_activity_code": min(
                actual[resident], key=lambda k: (-actual[resident][k], k)
            ),
        }
    return xcur, xtmp, train_labels, (ytrain, sample_summary)


def fit_models(xcur: dict, xtmp: dict, train_data: tuple, args: argparse.Namespace) -> Dict[str, dict]:
    ytrain, sample_summary = train_data
    models: Dict[str, dict] = {}
    for resident in ("R1", "R2"):
        model_current = DecisionTreeClassifier(
            criterion="gini", max_depth=args.max_depth,
            min_samples_leaf=args.min_samples_leaf, random_state=args.seed
        )
        model_temporal = DecisionTreeClassifier(
            criterion="gini", max_depth=args.max_depth,
            min_samples_leaf=args.min_samples_leaf, random_state=args.seed
        )
        model_current.fit(xcur[resident], ytrain[resident])
        model_temporal.fit(xtmp[resident], ytrain[resident])
        models[resident] = {
            "decision_tree_current_sensors": model_current,
            "decision_tree_temporal_sensor_windows": model_temporal,
        }
    return models


def events_from_sequence(
    values: np.ndarray, previous_value: int, time_offset: int
) -> Tuple[List[dict], int]:
    """Emit every adjacent label change; time is seconds from test start."""
    out: List[dict] = []
    prev = int(previous_value)
    for i, value in enumerate(values):
        value = int(value)
        if value != prev:
            out.append({
                "time_sec": int(time_offset + i),
                "from_code": prev,
                "to_code": value,
            })
        prev = value
    return out, prev


def greedy_match(gt_events: List[dict], pred_events: List[dict], tolerance: int):
    """Chronological one-to-one matching within +/- tolerance seconds."""
    gt = sorted(gt_events, key=lambda e: e["time_sec"])
    pred = sorted(pred_events, key=lambda e: e["time_sec"])
    i = j = 0
    matches: List[Tuple[dict, dict]] = []
    unmatched_gt: List[dict] = []
    unmatched_pred: List[dict] = []
    while i < len(gt) and j < len(pred):
        delta = pred[j]["time_sec"] - gt[i]["time_sec"]
        if abs(delta) <= tolerance:
            matches.append((gt[i], pred[j]))
            i += 1
            j += 1
        elif delta < -tolerance:
            unmatched_pred.append(pred[j])
            j += 1
        else:
            unmatched_gt.append(gt[i])
            i += 1
    unmatched_gt.extend(gt[i:])
    unmatched_pred.extend(pred[j:])
    return matches, unmatched_gt, unmatched_pred


def is_core(event: dict, total_test_seconds: int, tolerance: int) -> bool:
    """Exclude a tolerance-sized guard band at both test-partition edges."""
    t = int(event["time_sec"])
    return t >= tolerance and t < total_test_seconds - tolerance


def evaluate_tolerance(
    gt_events: List[dict], pred_events: List[dict], tolerance: int,
    total_test_seconds: int,
) -> Tuple[dict, List[dict]]:
    matches, unmatched_gt, unmatched_pred = greedy_match(gt_events, pred_events, tolerance)
    scored_matches = []
    censored_pairs = []
    for gt, pred in matches:
        pair = (gt, pred)
        if is_core(gt, total_test_seconds, tolerance) and is_core(pred, total_test_seconds, tolerance):
            scored_matches.append(pair)
        else:
            censored_pairs.append(pair)

    # Unmatched events near the test edges are censored, not counted as misses/false alarms.
    missed = [e for e in unmatched_gt if is_core(e, total_test_seconds, tolerance)]
    spurious = [e for e in unmatched_pred if is_core(e, total_test_seconds, tolerance)]
    censored_gt = sum(not is_core(e, total_test_seconds, tolerance) for e in unmatched_gt)
    censored_pred = sum(not is_core(e, total_test_seconds, tolerance) for e in unmatched_pred)
    # A matched pair touching the edge guard is censored on both sides.
    censored_gt += len(censored_pairs)
    censored_pred += len(censored_pairs)

    tp = len(scored_matches)
    fn = len(missed)
    fp = len(spurious)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    signed_offsets = [p["time_sec"] - g["time_sec"] for g, p in scored_matches]
    pair_correct = sum(
        g["from_code"] == p["from_code"] and g["to_code"] == p["to_code"]
        for g, p in scored_matches
    )
    row = {
        "tolerance_seconds": tolerance,
        "raw_ground_truth_boundaries": len(gt_events),
        "raw_predicted_boundaries": len(pred_events),
        "matched_pairs_including_edge_censored": len(matches),
        "scored_true_positive_boundaries": tp,
        "missed_ground_truth_boundaries": fn,
        "spurious_predicted_boundaries": fp,
        "censored_ground_truth_events": int(censored_gt),
        "censored_predicted_events": int(censored_pred),
        "censored_matched_pairs": len(censored_pairs),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "mean_signed_offset_seconds": float(np.mean(signed_offsets)) if signed_offsets else None,
        "median_signed_offset_seconds": float(np.median(signed_offsets)) if signed_offsets else None,
        "mean_absolute_offset_seconds": float(np.mean(np.abs(signed_offsets))) if signed_offsets else None,
        "median_absolute_offset_seconds": float(np.median(np.abs(signed_offsets))) if signed_offsets else None,
        "exact_transition_pair_matches": int(pair_correct),
        "transition_pair_accuracy_among_scored_matches": pair_correct / tp if tp else None,
    }

    match_rows: List[dict] = []
    scored_key_set = {(g["time_sec"], p["time_sec"]) for g, p in scored_matches}
    for gt, pred in matches:
        scored = (gt["time_sec"], pred["time_sec"]) in scored_key_set
        offset = pred["time_sec"] - gt["time_sec"]
        match_rows.append({
            "event_status": "matched" if scored else "censored_match_at_test_edge",
            "ground_truth_time_sec": gt["time_sec"],
            "predicted_time_sec": pred["time_sec"],
            "signed_offset_seconds": offset,
            "absolute_offset_seconds": abs(offset),
            "ground_truth_from_code": gt["from_code"],
            "ground_truth_to_code": gt["to_code"],
            "predicted_from_code": pred["from_code"],
            "predicted_to_code": pred["to_code"],
            "transition_pair_exact_match": (
                gt["from_code"] == pred["from_code"] and gt["to_code"] == pred["to_code"]
            ),
        })
    for event in unmatched_gt:
        core = is_core(event, total_test_seconds, tolerance)
        match_rows.append({
            "event_status": "missed_ground_truth" if core else "censored_ground_truth_at_test_edge",
            "ground_truth_time_sec": event["time_sec"],
            "predicted_time_sec": None,
            "signed_offset_seconds": None,
            "absolute_offset_seconds": None,
            "ground_truth_from_code": event["from_code"],
            "ground_truth_to_code": event["to_code"],
            "predicted_from_code": None,
            "predicted_to_code": None,
            "transition_pair_exact_match": None,
        })
    for event in unmatched_pred:
        core = is_core(event, total_test_seconds, tolerance)
        match_rows.append({
            "event_status": "spurious_prediction" if core else "censored_prediction_at_test_edge",
            "ground_truth_time_sec": None,
            "predicted_time_sec": event["time_sec"],
            "signed_offset_seconds": None,
            "absolute_offset_seconds": None,
            "ground_truth_from_code": None,
            "ground_truth_to_code": None,
            "predicted_from_code": event["from_code"],
            "predicted_to_code": event["to_code"],
            "transition_pair_exact_match": None,
        })
    return row, match_rows


def write_csv(path: Path, rows: List[dict], fieldnames: List[str] | None = None) -> None:
    if fieldnames is None:
        fieldnames = list(rows[0].keys()) if rows else []
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        if not fieldnames:
            return
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate ARAS annotated-label transition events.")
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--expected-days", type=int, default=30)
    parser.add_argument("--rows-per-day", type=int, default=86400)
    parser.add_argument("--train-end-day", type=int, default=18)
    parser.add_argument("--validation-end-day", type=int, default=24)
    parser.add_argument("--max-samples-per-class-per-day", type=int, default=500)
    parser.add_argument("--max-depth", type=int, default=12)
    parser.add_argument("--min-samples-leaf", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tolerances", type=int, nargs="+", default=list(TOLERANCES))
    args = parser.parse_args()
    if not args.data_root.exists():
        parser.error(f"Data directory does not exist: {args.data_root}")
    if not (1 <= args.train_end_day < args.validation_end_day < args.expected_days):
        parser.error("Require 1 <= train-end-day < validation-end-day < expected-days")
    if min(args.rows_per_day, args.max_samples_per_class_per_day, args.max_depth, args.min_samples_leaf) < 1:
        parser.error("Rows, sample cap, max depth and min leaf size must be positive")
    if any(t < 0 for t in args.tolerances):
        parser.error("Tolerances must be non-negative")
    args.tolerances = sorted(set(args.tolerances))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    metric_rows: List[dict] = []
    count_rows: List[dict] = []
    match_rows_60: List[dict] = []
    house_summaries = []

    for house in ("HouseA", "HouseB"):
        print(f"[{house}] Collecting Experiment 07-compatible training samples...", flush=True)
        xcur, xtmp, train_labels, train_data = collect_training_samples(args.data_root, house, args)
        print(f"[{house}] Fitting current and temporal decision trees...", flush=True)
        models = fit_models(xcur, xtmp, train_data, args)
        sample_y, sample_summary = train_data
        print(f"[{house}] Replaying sensor stream and collecting test transitions...", flush=True)

        history = np.empty((0, SENSOR_COUNT), dtype=np.uint8)
        previous_true = {"R1": None, "R2": None}
        previous_pred = {r: {m: None for m in MODELS} for r in ("R1", "R2")}
        gt_events = {r: [] for r in ("R1", "R2")}
        pred_events = {r: {m: [] for m in MODELS} for r in ("R1", "R2")}
        test_time_offset = 0
        test_start_day = args.validation_end_day + 1
        test_seconds = (args.expected_days - args.validation_end_day) * args.rows_per_day

        # First 24 days establish causal rolling-sensor context and the previous
        # true/predicted label state. Only the final second of day 24 is predicted.
        for day in range(1, test_start_day):
            path = get_day_path(args.data_root, house, day)
            x, y1, y2 = read_day(path, args.rows_per_day)
            xc, xt, history = make_features(x, history)
            if day == args.validation_end_day:
                for resident, y in (("R1", y1), ("R2", y2)):
                    previous_true[resident] = int(y[-1])
                    for model_name in MODELS:
                        features = xc[-1:, :] if model_name == MODELS[0] else xt[-1:, :]
                        previous_pred[resident][model_name] = int(models[resident][model_name].predict(features)[0])

        # Held-out test days. Label predictions use sensor features only.
        for day in range(test_start_day, args.expected_days + 1):
            path = get_day_path(args.data_root, house, day)
            x, y1, y2 = read_day(path, args.rows_per_day)
            xc, xt, history = make_features(x, history)
            y_by_resident = {"R1": y1, "R2": y2}
            pred_by_resident = {
                "R1": {
                    MODELS[0]: models["R1"][MODELS[0]].predict(xc).astype(np.int16, copy=False),
                    MODELS[1]: models["R1"][MODELS[1]].predict(xt).astype(np.int16, copy=False),
                },
                "R2": {
                    MODELS[0]: models["R2"][MODELS[0]].predict(xc).astype(np.int16, copy=False),
                    MODELS[1]: models["R2"][MODELS[1]].predict(xt).astype(np.int16, copy=False),
                },
            }
            for resident in ("R1", "R2"):
                y = y_by_resident[resident]
                if previous_true[resident] is None:
                    raise RuntimeError("Previous ground-truth state was not initialized")
                new_gt, previous_true[resident] = events_from_sequence(
                    y, previous_true[resident], test_time_offset
                )
                gt_events[resident].extend(new_gt)
                for model_name in MODELS:
                    if previous_pred[resident][model_name] is None:
                        raise RuntimeError("Previous predicted state was not initialized")
                    new_pred, previous_pred[resident][model_name] = events_from_sequence(
                        pred_by_resident[resident][model_name],
                        previous_pred[resident][model_name],
                        test_time_offset,
                    )
                    pred_events[resident][model_name].extend(new_pred)
            test_time_offset += len(x)

        if test_time_offset != test_seconds:
            raise RuntimeError(f"{house}: processed {test_time_offset} test seconds; expected {test_seconds}")

        for resident in ("R1", "R2"):
            stream_summary = {
                "house": house,
                "resident_stream": resident,
                "test_days": f"{test_start_day}-{args.expected_days}",
                "test_seconds": test_seconds,
                "ground_truth_annotated_label_boundaries": len(gt_events[resident]),
            }
            for model_name in MODELS:
                preds = pred_events[resident][model_name]
                count_rows.append({
                    **stream_summary,
                    "model": model_name,
                    "predicted_label_boundaries": len(preds),
                    "predicted_to_reference_event_count_ratio": (
                        len(preds) / len(gt_events[resident]) if gt_events[resident] else None
                    ),
                    "training_class_count": len(train_labels[resident]),
                    "training_majority_activity_code": sample_summary[resident]["training_majority_activity_code"],
                    "training_seconds_sampled": sample_summary[resident]["sampled_training_seconds"],
                })
                for tolerance in args.tolerances:
                    metric, events = evaluate_tolerance(
                        gt_events[resident], preds, tolerance, test_seconds
                    )
                    metric_rows.append({
                        "house": house,
                        "resident_stream": resident,
                        "model": model_name,
                        **metric,
                    })
                    if tolerance == 60:
                        for event in events:
                            match_rows_60.append({
                                "house": house,
                                "resident_stream": resident,
                                "model": model_name,
                                "tolerance_seconds": tolerance,
                                **event,
                            })
            house_summaries.append({
                **stream_summary,
                "ground_truth_events": len(gt_events[resident]),
                "predicted_events_current_sensor_tree": len(pred_events[resident][MODELS[0]]),
                "predicted_events_temporal_tree": len(pred_events[resident][MODELS[1]]),
            })

    write_csv(args.output_dir / "aras08_boundary_metrics.csv", metric_rows)
    write_csv(args.output_dir / "aras08_boundary_event_counts.csv", count_rows)
    write_csv(args.output_dir / "aras08_boundary_matches_60s.csv", match_rows_60)

    summary = {
        "experiment": "08_aras_transition_event_evaluation",
        "reference_event_definition": "A boundary occurs at second t when the resident's ARAS annotated activity code differs from its code at t-1.",
        "prediction_event_definition": "A predicted boundary occurs at second t when a sensor-only classifier's predicted activity code differs from its prediction at t-1.",
        "physical_boundary_warning": "ARAS annotations are resident-reported labels held forward between reports. They are not independently verified physical activity boundaries. This experiment evaluates detection of annotated-label transitions only.",
        "houses": ["HouseA", "HouseB"],
        "separate_resident_models": True,
        "training_days": [1, args.train_end_day],
        "validation_days_not_scored": [args.train_end_day + 1, args.validation_end_day],
        "test_days": [args.validation_end_day + 1, args.expected_days],
        "sensor_channels": SENSOR_COUNT,
        "temporal_windows_seconds": list(WINDOWS),
        "temporal_features_are_causal": True,
        "training_sampling": {
            "method": "Same deterministic per-class/per-day sampling as Experiment 07",
            "maximum_samples_per_class_per_day": args.max_samples_per_class_per_day,
            "random_seed": args.seed,
        },
        "decision_tree": {
            "criterion": "gini",
            "max_depth": args.max_depth,
            "min_samples_leaf": args.min_samples_leaf,
            "class_weight": None,
            "random_state": args.seed,
        },
        "evaluated_models": list(MODELS),
        "matching": {
            "method": "Chronological one-to-one greedy matching",
            "tolerances_seconds": args.tolerances,
            "edge_censoring": "For each tolerance, events within that many seconds of either test-partition edge are censored. A matched pair is scored only when both events lie outside the edge guard band.",
            "transition_pair_exact_match": "Among scored timing matches, checks whether predicted from/to activity codes exactly equal the annotated from/to code pair.",
        },
        "postprocessing": "No smoothing or debounce filtering is applied to predicted label sequences.",
        "house_stream_summaries": house_summaries,
        "elapsed_seconds": round(time.time() - started, 2),
        "output_files": [
            "aras08_boundary_metrics.csv",
            "aras08_boundary_event_counts.csv",
            "aras08_boundary_matches_60s.csv",
            "aras08_validation_summary.json",
            "README_08.txt",
        ],
    }
    with (args.output_dir / "aras08_validation_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    readme = """EXPERIMENT 08 — ARAS TRANSITION EVENT EVALUATION

Purpose
-------
Evaluate whether sensor-only activity classifiers produce predicted label changes near the resident-reported ARAS label changes. The evaluated classifiers are the current-sensor and temporal-sensor decision trees from Experiment 07.

Critical interpretation
----------------------
The reference events are contiguous annotated-label transitions, not independently verified physical activity boundaries. Results therefore measure detection of ARAS annotation changes, not verified real-world activity transitions.

Model reproduction
------------------
The script reproduces Experiment 07's training split, deterministic daily/class sampling, random seeds, decision-tree settings, and causal rolling features. It trains separate R1 and R2 models for each household. The validation period is not scored. The test period is days 25-30 by default.

Transition definition
---------------------
A reference transition occurs at second t when the ARAS resident label differs from its value at t-1. A predicted transition occurs when the classifier's predicted label differs from its prediction at t-1. Predictions are not smoothed or filtered.

Event matching
--------------
Transitions are matched chronologically, one-to-one, within each supplied tolerance (default: 0, 1, 5, 30, 60, 300 seconds). A predicted event cannot match multiple reference events. The signed offset is predicted time minus annotated transition time; positive values indicate a late prediction.

To avoid scoring transitions whose matching window is truncated by the test partition edges, each tolerance censors events within that tolerance of either edge. A matched pair is counted only when both events fall outside the edge guard band. Censored events are reported separately.

Transition-pair correctness
---------------------------
For matched and scored events, the script also checks whether the predicted from-code/to-code pair exactly equals the annotated from-code/to-code pair. Timing detection and transition-type correctness are distinct outcomes.

Limitations
-----------
1. ARAS resident labels are self-reported and held forward; they do not establish the exact physical start/end of every activity.
2. Sensor channels are shared ambient channels; no individual sensor event attribution is inferred.
3. The two houses and contiguous six-day test windows do not support broad population-level generalization.
4. Seconds and events are temporally dependent. Do not treat every second or every event as an independent statistical replicate.
5. No post-processing is applied. Later experiments may test smoothing, but it must be evaluated as a separate method and must not use future labels.

Outputs
-------
aras08_boundary_metrics.csv
  Per-house, per-resident, per-model event metrics at each tolerance.
aras08_boundary_event_counts.csv
  Number of reference and predicted events and their ratio.
aras08_boundary_matches_60s.csv
  Matched, missed, spurious, and edge-censored events at 60-second tolerance, including transition code pairs.
aras08_validation_summary.json
  Full configuration, definitions, and validation summary.
README_08.txt
  This documentation.

Run from the project root
-------------------------
py -3.11 .\\scripts\\08_aras_transition_event_evaluation.py --data-root ".\\datasets\\ARAS" --output-dir ".\\results\\08_aras_transition_event_evaluation"

Dependencies
------------
py -3.11 -m pip install numpy scikit-learn
"""
    (args.output_dir / "README_08.txt").write_text(readme, encoding="utf-8")

    print("Experiment 08 completed.")
    print(f"Outputs: {args.output_dir}")
    print(f"Elapsed: {summary['elapsed_seconds']} seconds")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2)
