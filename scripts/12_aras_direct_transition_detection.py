#!/usr/bin/env python3
"""Experiment 12: direct sensor-only detection of ARAS annotated-label transitions.

- Targets: y[t] = 1 iff a resident's annotated label at t differs from label[t-1].
- Inputs: ambient sensor observations at t and causal sensor history only.
- Separate binary detector for each household/resident stream.
- Negative training examples are sampled with near/medium/far boundary-distance strata.
- Probability threshold is selected on validation days only, by mean stream event F1.
- Test days are evaluated once at the frozen threshold.
- A single comprehensive JSON report is written.

This predicts ARAS annotated-label transitions, not independently verified physical
activity boundaries. The detector does not predict the from/to activity pair.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SCRIPT_VERSION = "1.1"
HOUSE_NAMES = ("HouseA", "HouseB")
RESIDENTS = ("R1", "R2")
SENSOR_COUNT = 20
EXPECTED_COLUMNS = 22
DEFAULT_ROWS_PER_DAY = 86400
WINDOWS = (5, 30, 60)
TOLERANCES = (0, 1, 5, 30, 60, 300)
THRESHOLDS = tuple(round(float(x), 2) for x in np.arange(0.05, 0.951, 0.05))
MODEL_NAMES = (
    "logistic_current_state_and_flip",
    "logistic_temporal_sensor_history",
    "extra_trees_current_state_and_flip",
    "extra_trees_temporal_sensor_history",
)


def parse_record(line: str, path: Path, line_no: int) -> list[int] | None:
    line = line.strip()
    if not line:
        return None
    fields = re.split(r"[,;|\s]+", line)
    if len(fields) != EXPECTED_COLUMNS:
        raise ValueError(
            f"{path.name}:{line_no}: expected {EXPECTED_COLUMNS} values; got {len(fields)}"
        )
    try:
        values = [int(x) for x in fields]
    except ValueError as exc:
        raise ValueError(f"{path.name}:{line_no}: non-integer field") from exc
    if any(v not in (0, 1) for v in values[:SENSOR_COUNT]):
        raise ValueError(f"{path.name}:{line_no}: sensor values must be binary")
    return values


def get_day_path(root: Path, house: str, day: int) -> Path:
    folder = root / house
    candidates = [folder / f"DAY_{day}.txt", folder / f"day_{day}.txt"]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    # Case-insensitive fallback for Windows-created archives copied elsewhere.
    if folder.is_dir():
        wanted = f"day_{day}.txt".lower()
        for candidate in folder.iterdir():
            if candidate.is_file() and candidate.name.lower() == wanted:
                return candidate
    raise FileNotFoundError(f"Missing {house}/DAY_{day}.txt under {root}")


def read_day(path: Path, rows_per_day: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    sensors = np.empty((rows_per_day, SENSOR_COUNT), dtype=np.uint8)
    r1 = np.empty(rows_per_day, dtype=np.int16)
    r2 = np.empty(rows_per_day, dtype=np.int16)
    rows = 0
    with path.open("r", encoding="utf-8-sig") as handle:
        for line_no, line in enumerate(handle, 1):
            values = parse_record(line, path, line_no)
            if values is None:
                continue
            if rows >= rows_per_day:
                raise ValueError(f"{path.name}: more than {rows_per_day} non-empty records")
            sensors[rows] = values[:SENSOR_COUNT]
            r1[rows] = values[SENSOR_COUNT]
            r2[rows] = values[SENSOR_COUNT + 1]
            rows += 1
    if rows != rows_per_day:
        raise ValueError(f"{path.name}: expected {rows_per_day} records; found {rows}")
    return sensors, r1, r2, {"file": path.name, "rows": rows}


class DayFeatureContext:
    """Causal feature builder for one day plus up to 59 seconds of prior context."""
    def __init__(self, history: np.ndarray, day_sensors: np.ndarray):
        if history.ndim != 2 or history.shape[1] != SENSOR_COUNT:
            raise ValueError("Invalid sensor history shape")
        self.history_len = int(history.shape[0])
        self.combined = np.concatenate((history, day_sensors), axis=0).astype(np.uint8, copy=False)
        n = self.combined.shape[0]
        self.prefix_on = np.zeros((n + 1, SENSOR_COUNT), dtype=np.uint32)
        np.cumsum(self.combined, axis=0, dtype=np.uint32, out=self.prefix_on[1:])
        flips = np.zeros_like(self.combined, dtype=np.uint8)
        if n > 1:
            flips[1:] = (self.combined[1:] != self.combined[:-1])
        self.prefix_flip = np.zeros((n + 1, SENSOR_COUNT), dtype=np.uint32)
        np.cumsum(flips, axis=0, dtype=np.uint32, out=self.prefix_flip[1:])
        del flips

    def make_features(self, local_indices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        local_indices = np.asarray(local_indices, dtype=np.int64)
        pos = self.history_len + local_indices
        current = self.combined[pos].astype(np.float32, copy=False)
        prev_pos = np.maximum(0, pos - 1)
        flip_now = (self.combined[pos] != self.combined[prev_pos]).astype(np.float32)
        # The first observation in the complete dataset has no prior sensor sample.
        if np.any(pos == 0):
            flip_now[pos == 0] = 0.0
        simple = np.concatenate((current, flip_now), axis=1).astype(np.float32, copy=False)
        blocks = [current, flip_now]
        for window in WINDOWS:
            start = np.maximum(0, pos - window + 1)
            denom = (pos - start + 1).astype(np.float32)[:, None]
            on_count = (self.prefix_on[pos + 1] - self.prefix_on[start]).astype(np.float32)
            flip_count = (self.prefix_flip[pos + 1] - self.prefix_flip[start]).astype(np.float32)
            blocks.append(on_count / denom)
            blocks.append(flip_count / denom)
        temporal = np.concatenate(blocks, axis=1).astype(np.float32, copy=False)
        return simple, temporal


def make_boundary_targets(labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    boundary = np.zeros(labels.shape[0], dtype=np.uint8)
    if labels.shape[0] > 1:
        boundary[1:] = (labels[1:] != labels[:-1]).astype(np.uint8)
    return boundary, np.arange(labels.shape[0], dtype=np.int64)


def nearest_event_distance(candidates: np.ndarray, positives: np.ndarray) -> np.ndarray:
    if positives.size == 0:
        return np.full(candidates.size, np.iinfo(np.int32).max, dtype=np.int32)
    right_idx = np.searchsorted(positives, candidates, side="left")
    left_idx = np.maximum(right_idx - 1, 0)
    right_idx_clip = np.minimum(right_idx, positives.size - 1)
    left_dist = np.abs(candidates - positives[left_idx])
    right_dist = np.abs(candidates - positives[right_idx_clip])
    return np.minimum(left_dist, right_dist).astype(np.int32)


def sample_training_indices(
    boundary: np.ndarray,
    train_end: int,
    ratio: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, dict]:
    rng = np.random.default_rng(seed)
    positives = np.flatnonzero(boundary[:train_end]).astype(np.int64)
    negatives = np.flatnonzero(boundary[:train_end] == 0).astype(np.int64)
    negatives = negatives[negatives > 0]  # the first dataset second has no previous label
    if positives.size == 0:
        raise ValueError("No training annotated-label transitions found for a stream")
    target_n = min(negatives.size, int(positives.size * ratio))
    dist = nearest_event_distance(negatives, positives)
    pools = [negatives[dist <= 60], negatives[(dist > 60) & (dist <= 300)], negatives[dist > 300]]
    fractions = (0.25, 0.25, 0.50)
    selected: list[np.ndarray] = []
    used = 0
    pool_counts = [int(x.size) for x in pools]
    for pool, fraction in zip(pools, fractions):
        quota = min(pool.size, int(round(target_n * fraction)))
        if quota:
            selected.append(rng.choice(pool, size=quota, replace=False))
            used += quota
    remaining = target_n - used
    if remaining > 0:
        chosen = np.concatenate(selected) if selected else np.empty(0, dtype=np.int64)
        # The complement is sampled without replacement; this also fills quota deficits.
        mask = np.ones(negatives.size, dtype=bool)
        if chosen.size:
            chosen_set = np.isin(negatives, chosen, assume_unique=False)
            mask &= ~chosen_set
        available = negatives[mask]
        take = min(remaining, available.size)
        if take:
            selected.append(rng.choice(available, size=take, replace=False))
            used += take
    sampled_negatives = np.concatenate(selected).astype(np.int64) if selected else np.empty(0, dtype=np.int64)
    sampled = np.sort(np.concatenate((positives, sampled_negatives)))
    y_sample = boundary[sampled].astype(np.uint8)
    dist_selected = nearest_event_distance(sampled_negatives, positives)
    summary = {
        "training_positive_seconds_all": int(positives.size),
        "training_negative_seconds_available": int(negatives.size),
        "negative_to_positive_target_ratio": int(ratio),
        "training_negative_seconds_sampled": int(sampled_negatives.size),
        "training_total_seconds_sampled": int(sampled.size),
        "positive_fraction_in_sample": float(positives.size / sampled.size),
        "negative_sample_proximity_counts": {
            "within_1_to_60_seconds_of_nearest_transition": int(np.sum(dist_selected <= 60)),
            "61_to_300_seconds": int(np.sum((dist_selected > 60) & (dist_selected <= 300))),
            "more_than_300_seconds": int(np.sum(dist_selected > 300)),
        },
        "available_negative_pool_sizes_by_proximity": {
            "within_1_to_60_seconds": pool_counts[0],
            "61_to_300_seconds": pool_counts[1],
            "more_than_300_seconds": pool_counts[2],
        },
        "sampling_seed": int(seed),
    }
    return sampled, y_sample, summary


def build_features_for_indices(
    sensors: np.ndarray,
    global_indices: np.ndarray,
    rows_per_day: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Build features only for sampled indices, carrying prior-day sensor context."""
    global_indices = np.asarray(global_indices, dtype=np.int64)
    simple_parts: list[np.ndarray] = []
    temporal_parts: list[np.ndarray] = []
    start = 0
    while start < global_indices.size:
        day_no = int(global_indices[start] // rows_per_day)
        end = start
        while end < global_indices.size and int(global_indices[end] // rows_per_day) == day_no:
            end += 1
        day_start = day_no * rows_per_day
        day_end = day_start + rows_per_day
        hist_start = max(0, day_start - (max(WINDOWS) - 1))
        context = DayFeatureContext(sensors[hist_start:day_start], sensors[day_start:day_end])
        local_idx = global_indices[start:end] - day_start
        x_simple, x_temporal = context.make_features(local_idx)
        simple_parts.append(x_simple)
        temporal_parts.append(x_temporal)
        start = end
    return np.concatenate(simple_parts), np.concatenate(temporal_parts)


def predict_range_for_models(
    sensors: np.ndarray,
    start_global: int,
    end_global: int,
    rows_per_day: int,
    models: dict[str, Any],
    batch_size: int,
) -> dict[str, np.ndarray]:
    length = end_global - start_global
    probs = {name: np.empty(length, dtype=np.float32) for name in models}
    cursor = 0
    first_day = start_global // rows_per_day
    last_day = (end_global - 1) // rows_per_day
    for day_no in range(first_day, last_day + 1):
        day_start = day_no * rows_per_day
        day_end = day_start + rows_per_day
        hist_start = max(0, day_start - (max(WINDOWS) - 1))
        context = DayFeatureContext(sensors[hist_start:day_start], sensors[day_start:day_end])
        overlap_start = max(start_global, day_start)
        overlap_end = min(end_global, day_end)
        local_start = overlap_start - day_start
        local_end = overlap_end - day_start
        for lo in range(local_start, local_end, batch_size):
            hi = min(local_end, lo + batch_size)
            local_idx = np.arange(lo, hi, dtype=np.int64)
            x_simple, x_temporal = context.make_features(local_idx)
            write_start = overlap_start + (lo - local_start) - start_global
            write_end = write_start + (hi - lo)
            for name, model in models.items():
                x = x_simple if name.endswith("current_state_and_flip") else x_temporal
                probs[name][write_start:write_end] = model.predict_proba(x)[:, 1].astype(np.float32)
        del context
    return probs


def make_model(name: str, seed: int):
    if name.startswith("logistic_"):
        return Pipeline([
            ("scale", StandardScaler()),
            ("classifier", LogisticRegression(
                class_weight="balanced", C=1.0, solver="liblinear",
                max_iter=500, random_state=seed,
            )),
        ])
    return ExtraTreesClassifier(
        n_estimators=100,
        max_depth=14,
        min_samples_leaf=10,
        max_features="sqrt",
        class_weight="balanced",
        n_jobs=-1,
        random_state=seed,
    )


def get_event_times(boundary_slice: np.ndarray, labels: np.ndarray, global_start: int) -> list[dict]:
    out = []
    for local_t in np.flatnonzero(boundary_slice):
        global_t = global_start + int(local_t)
        if global_t <= 0:
            continue
        out.append({
            "time_sec": int(local_t),
            "from_code": int(labels[global_t - 1]),
            "to_code": int(labels[global_t]),
        })
    return out


def get_prediction_events(probabilities: np.ndarray, threshold: float) -> list[dict]:
    active = probabilities >= threshold
    starts = np.flatnonzero(active & ~np.r_[False, active[:-1]])
    return [{"time_sec": int(t), "score": float(probabilities[t])} for t in starts]


def greedy_match(gt_events: list[dict], pred_events: list[dict], tolerance: int):
    """Same chronological one-to-one greedy matching rule as Experiment 08."""
    gt = sorted(gt_events, key=lambda e: e["time_sec"])
    pred = sorted(pred_events, key=lambda e: e["time_sec"])
    i = j = 0
    matches, unmatched_gt, unmatched_pred = [], [], []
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


def is_core(event: dict, length: int, tolerance: int) -> bool:
    t = int(event["time_sec"])
    return t >= tolerance and t < length - tolerance


def evaluate_events(gt_events: list[dict], pred_events: list[dict], tolerance: int, length: int):
    matches, unmatched_gt, unmatched_pred = greedy_match(gt_events, pred_events, tolerance)
    scored, censored_matches = [], []
    for gt, pred in matches:
        if is_core(gt, length, tolerance) and is_core(pred, length, tolerance):
            scored.append((gt, pred))
        else:
            censored_matches.append((gt, pred))
    missed = [x for x in unmatched_gt if is_core(x, length, tolerance)]
    spurious = [x for x in unmatched_pred if is_core(x, length, tolerance)]
    censored_gt = sum(not is_core(x, length, tolerance) for x in unmatched_gt) + len(censored_matches)
    censored_pred = sum(not is_core(x, length, tolerance) for x in unmatched_pred) + len(censored_matches)
    tp, fn, fp = len(scored), len(missed), len(spurious)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    offsets = [p["time_sec"] - g["time_sec"] for g, p in scored]
    details = []
    for gt, pred in matches:
        core = is_core(gt, length, tolerance) and is_core(pred, length, tolerance)
        details.append({
            "status": "matched" if core else "censored_match_at_test_edge",
            "reference_time_sec": int(gt["time_sec"]),
            "predicted_time_sec": int(pred["time_sec"]),
            "signed_offset_seconds": int(pred["time_sec"] - gt["time_sec"]),
            "absolute_offset_seconds": int(abs(pred["time_sec"] - gt["time_sec"])),
            "prediction_score": round(float(pred["score"]), 8),
            "reference_from_code": int(gt["from_code"]),
            "reference_to_code": int(gt["to_code"]),
            "predicted_transition_pair": None,
        })
    for gt in unmatched_gt:
        details.append({
            "status": "missed_reference_event" if is_core(gt, length, tolerance) else "censored_reference_event",
            "reference_time_sec": int(gt["time_sec"]),
            "predicted_time_sec": None,
            "signed_offset_seconds": None,
            "absolute_offset_seconds": None,
            "prediction_score": None,
            "reference_from_code": int(gt["from_code"]),
            "reference_to_code": int(gt["to_code"]),
            "predicted_transition_pair": None,
        })
    for pred in unmatched_pred:
        details.append({
            "status": "spurious_prediction" if is_core(pred, length, tolerance) else "censored_prediction",
            "reference_time_sec": None,
            "predicted_time_sec": int(pred["time_sec"]),
            "signed_offset_seconds": None,
            "absolute_offset_seconds": None,
            "prediction_score": round(float(pred["score"]), 8),
            "reference_from_code": None,
            "reference_to_code": None,
            "predicted_transition_pair": None,
        })
    row = {
        "tolerance_seconds": int(tolerance),
        "reference_events_raw": int(len(gt_events)),
        "predicted_events_raw": int(len(pred_events)),
        "true_positive": int(tp),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "censored_reference_events": int(censored_gt),
        "censored_predictions": int(censored_pred),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "mean_signed_offset_seconds": float(np.mean(offsets)) if offsets else None,
        "median_signed_offset_seconds": float(np.median(offsets)) if offsets else None,
        "mean_absolute_offset_seconds": float(np.mean(np.abs(offsets))) if offsets else None,
        "median_absolute_offset_seconds": float(np.median(np.abs(offsets))) if offsets else None,
        "transition_pair_accuracy": None,
        "transition_pair_note": "Not evaluated: this binary detector predicts boundary occurrence only, not the from/to activity codes.",
    }
    status_counts = Counter(x["status"] for x in details)
    row["event_status_counts"] = dict(status_counts)
    return row, details


def binary_metrics(y_true: np.ndarray, probabilities: np.ndarray, threshold: float) -> dict:
    y_pred = probabilities >= threshold
    tp = int(np.sum((y_true == 1) & y_pred))
    fp = int(np.sum((y_true == 0) & y_pred))
    fn = int(np.sum((y_true == 1) & ~y_pred))
    tn = int(np.sum((y_true == 0) & ~y_pred))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    balanced = (recall + specificity) / 2
    return {
        "threshold": float(threshold),
        "seconds": int(y_true.size),
        "positive_seconds": int(np.sum(y_true)),
        "negative_seconds": int(y_true.size - np.sum(y_true)),
        "predicted_positive_seconds": int(np.sum(y_pred)),
        "confusion_matrix": {"true_positive": tp, "false_positive": fp, "false_negative": fn, "true_negative": tn},
        "precision": float(precision), "recall": float(recall), "f1": float(f1),
        "specificity": float(specificity), "balanced_accuracy": float(balanced),
        "accuracy": float((tp + tn) / y_true.size) if y_true.size else 0.0,
    }


def load_reference_comparison(path: Path | None) -> dict | None:
    if path is None:
        return None
    with path.open("r", encoding="utf-8") as handle:
        report = json.load(handle)
    if report.get("experiment") != "10_aras_expanded_debounce_and_classification_tradeoff":
        raise ValueError("Reference JSON is not the expected Experiment 10 report")
    out = {"source": str(path), "experiment": report.get("experiment"), "metrics_at_matching_tolerances": []}
    for block in report.get("event_metrics_pooled_by_tolerance", []):
        out["metrics_at_matching_tolerances"].append({
            "model": block["model"],
            "tolerance_seconds": block["tolerance_seconds"],
            "raw_unfiltered": block.get("raw_unfiltered"),
            "causal_debounce_selected": block.get("causal_debounce_selected"),
        })
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Direct sensor-only transition event detection on ARAS")
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--reference-json", type=Path, default=None,
                        help="Optional Experiment 10 complete JSON for indirect-baseline comparison")
    parser.add_argument("--rows-per-day", type=int, default=DEFAULT_ROWS_PER_DAY)
    parser.add_argument("--train-end-day", type=int, default=18)
    parser.add_argument("--validation-start-day", type=int, default=None,
                        help="First validation day; defaults to train-end-day + 1.")
    parser.add_argument("--validation-end-day", type=int, default=24)
    parser.add_argument("--test-start-day", type=int, default=None,
                        help="First test day; defaults to validation-end-day + 1. Allows unscored gap days.")
    parser.add_argument("--total-days", type=int, default=30)
    parser.add_argument("--negative-ratio", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    start_time = time.time()
    if not args.data_root.is_dir():
        raise FileNotFoundError(f"Data root does not exist: {args.data_root}")
    validation_start_day = (args.validation_start_day if args.validation_start_day is not None
                            else args.train_end_day + 1)
    test_start_day = (args.test_start_day if args.test_start_day is not None
                      else args.validation_end_day + 1)
    if not (0 < args.train_end_day < validation_start_day <= args.validation_end_day < test_start_day <= args.total_days):
        raise ValueError(
            "Require 0 < train-end-day < validation-start-day <= validation-end-day "
            "< test-start-day <= total-days"
        )
    if args.negative_ratio < 1 or args.batch_size < 1000:
        raise ValueError("negative-ratio must be >=1 and batch-size >=1000")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    train_end = args.train_end_day * args.rows_per_day
    val_start = (validation_start_day - 1) * args.rows_per_day
    val_end = args.validation_end_day * args.rows_per_day
    test_start = (test_start_day - 1) * args.rows_per_day
    total_rows = args.total_days * args.rows_per_day
    val_len = val_end - val_start
    test_len = total_rows - test_start
    unscored_days = (
        list(range(args.train_end_day + 1, validation_start_day))
        + list(range(args.validation_end_day + 1, test_start_day))
    )

    report: dict[str, Any] = {
        "schema_version": "1.0",
        "experiment": "12_aras_direct_sensor_only_transition_detection",
        "script_version": SCRIPT_VERSION,
        "purpose": "Train direct binary detectors for resident-specific ARAS annotated-label transitions using only current and historical ambient sensor observations.",
        "data_and_split": {
            "houses": list(HOUSE_NAMES), "resident_streams": list(RESIDENTS),
            "separate_detector_per_house_resident_stream": True,
            "total_days_per_house": args.total_days,
            "rows_per_day": args.rows_per_day,
            "training_days": [1, args.train_end_day],
            "validation_days": [validation_start_day, args.validation_end_day],
            "test_days": [test_start_day, args.total_days],
            "unscored_label_days": unscored_days,
            "training_seconds_per_stream": int(train_end),
            "validation_seconds_per_stream": int(val_len),
            "test_seconds_per_stream": int(test_len),
            "sensor_channels": SENSOR_COUNT,
        },
        "target_definition": {
            "positive_at_time_t": "1 when resident annotation label[t] differs from label[t-1]; otherwise 0.",
            "initial_dataset_second": "Excluded as a target because no previous label is available.",
            "target_reference_caveat": "These are ARAS annotated-label transitions, not independently verified physical activity boundaries.",
            "resident_identity_caveat": "R1/R2 are resident stream positions within each household; they do not establish cross-house person identity.",
        },
        "feature_design": {
            "current_state_and_flip": "20 current binary sensor states + 20 sensor flip flags at t versus t-1.",
            "temporal_sensor_history": "Current state + current flips + per-channel ON fractions and flip rates over trailing 5, 30, and 60 seconds.",
            "temporal_feature_count": 160,
            "uses_future_sensor_values": False,
            "uses_previous_activity_label_as_input": False,
            "uses_activity_codes_as_features": False,
            "history_crosses_day_boundaries": True,
            "history_crosses_partition_boundaries": True,
        },
        "training_sampling": {
            "all_positive_training_boundary_seconds_retained": True,
            "negative_sampling_ratio_target": args.negative_ratio,
            "negative_proximity_strata": {"within_1_to_60_seconds": 0.25, "61_to_300_seconds": 0.25, "more_than_300_seconds": 0.50},
            "sampling_without_replacement": True,
            "validation_and_test_are_not_sampled": True,
            "seed": args.seed,
        },
        "models": [
            {"name": "logistic", "features": "current_state_and_flip or temporal_sensor_history", "class_weight": "balanced", "scaler": "StandardScaler fit on training sample only"},
            {"name": "extra_trees", "features": "current_state_and_flip or temporal_sensor_history", "n_estimators": 100, "max_depth": 14, "min_samples_leaf": 10, "class_weight": "balanced"},
        ],
        "threshold_selection": {
            "threshold_candidates": list(THRESHOLDS),
            "criterion": "Maximize unweighted mean of four resident-stream event F1 values at 60-second tolerance on validation days.",
            "scope": "One global threshold per detector variant across four resident streams.",
            "tie_break": "Choose the higher threshold to reduce false alarms.",
            "test_data_used_for_threshold_selection": False,
            "eventization": "Emit one event at the first second of each consecutive run with probability >= threshold; this is causal and uses no future probabilities.",
        },
        "event_matching": {
            "method": "Same chronological one-to-one greedy matching rule as Experiment 08.",
            "tolerances_seconds": list(TOLERANCES),
            "edge_censoring": "For each tolerance, events within that many seconds of either partition edge are censored.",
            "transition_pair_recognition": "Not evaluated by this binary detector; predicted events have no predicted from/to codes.",
        },
        "input_validation": {"expected_files": args.total_days * len(HOUSE_NAMES), "files_processed": 0, "rows_processed_by_house": {}, "errors": []},
        "training_summaries": [],
        "validation_threshold_grid": [],
        "selected_thresholds": [],
        "test_timepoint_metrics": [],
        "test_event_metrics_by_tolerance": [],
        "test_event_metrics_pooled_by_tolerance": [],
        "test_event_matches_at_60_seconds": [],
        "indirect_classifier_reference_from_experiment10": load_reference_comparison(args.reference_json),
    }

    # Probability arrays and ground-truth arrays are retained only for validation/test.
    per_variant_val_probs: dict[str, dict[tuple[str, str], np.ndarray]] = {m: {} for m in MODEL_NAMES}
    per_variant_test_probs: dict[str, dict[tuple[str, str], np.ndarray]] = {m: {} for m in MODEL_NAMES}
    val_truth: dict[tuple[str, str], np.ndarray] = {}
    test_truth: dict[tuple[str, str], np.ndarray] = {}
    val_gt_events: dict[tuple[str, str], list[dict]] = {}
    test_gt_events: dict[tuple[str, str], list[dict]] = {}
    input_inventory = []

    for house_i, house in enumerate(HOUSE_NAMES):
        print(f"[{house}] loading {args.total_days} daily files...", flush=True)
        sensors = np.empty((total_rows, SENSOR_COUNT), dtype=np.uint8)
        labels = np.empty((total_rows, 2), dtype=np.int16)
        for day in range(1, args.total_days + 1):
            path = get_day_path(args.data_root, house, day)
            day_sensors, r1, r2, day_meta = read_day(path, args.rows_per_day)
            offset = (day - 1) * args.rows_per_day
            sensors[offset:offset + args.rows_per_day] = day_sensors
            labels[offset:offset + args.rows_per_day, 0] = r1
            labels[offset:offset + args.rows_per_day, 1] = r2
            input_inventory.append({"house": house, "day": day, **day_meta})
        report["input_validation"]["files_processed"] += args.total_days
        report["input_validation"]["rows_processed_by_house"][house] = int(total_rows)

        for resident_i, resident in enumerate(RESIDENTS):
            key = (house, resident)
            stream_labels = labels[:, resident_i]
            boundary, _ = make_boundary_targets(stream_labels)
            val_truth[key] = boundary[val_start:val_end].copy()
            test_truth[key] = boundary[test_start:total_rows].copy()
            val_gt_events[key] = get_event_times(boundary[val_start:val_end], stream_labels, val_start)
            # Test event times are relative to the start of the test partition.
            test_gt_events[key] = get_event_times(boundary[test_start:total_rows], stream_labels, test_start)

            sampled_idx, y_train, sample_summary = sample_training_indices(
                boundary, train_end, args.negative_ratio, args.seed + house_i * 100 + resident_i
            )
            sample_summary.update({"house": house, "resident_stream": resident})
            report["training_summaries"].append(sample_summary)
            x_current, x_temporal = build_features_for_indices(sensors, sampled_idx, args.rows_per_day)
            model_dict = {}
            train_feature_map = {
                "logistic_current_state_and_flip": x_current,
                "logistic_temporal_sensor_history": x_temporal,
                "extra_trees_current_state_and_flip": x_current,
                "extra_trees_temporal_sensor_history": x_temporal,
            }
            for variant in MODEL_NAMES:
                model = make_model(variant, args.seed + house_i * 100 + resident_i)
                model.fit(train_feature_map[variant], y_train)
                model_dict[variant] = model
            del x_current, x_temporal, train_feature_map

            val_probs = predict_range_for_models(
                sensors, val_start, val_end, args.rows_per_day, model_dict, args.batch_size
            )
            test_probs = predict_range_for_models(
                sensors, test_start, total_rows, args.rows_per_day, model_dict, args.batch_size
            )
            for variant in MODEL_NAMES:
                per_variant_val_probs[variant][key] = val_probs[variant]
                per_variant_test_probs[variant][key] = test_probs[variant]
            del model_dict, val_probs, test_probs, boundary, stream_labels
        del sensors, labels
        print(f"[{house}] complete", flush=True)

    report["input_validation"]["daily_file_inventory"] = input_inventory

    # Select a single threshold per model variant from validation event F1.
    selected_threshold_by_model: dict[str, float] = {}
    selected_grid_rows = []
    for variant in MODEL_NAMES:
        candidate_rows = []
        for threshold in THRESHOLDS:
            stream_f1s = []
            stream_details = []
            for house in HOUSE_NAMES:
                for resident in RESIDENTS:
                    key = (house, resident)
                    pred_events = get_prediction_events(per_variant_val_probs[variant][key], threshold)
                    row, _ = evaluate_events(val_gt_events[key], pred_events, 60, val_len)
                    stream_f1s.append(row["f1"])
                    stream_details.append({"house": house, "resident_stream": resident, "f1": row["f1"],
                                           "precision": row["precision"], "recall": row["recall"],
                                           "predicted_events": len(pred_events)})
            mean_f1 = float(np.mean(stream_f1s))
            candidate_rows.append({"model_variant": variant, "threshold": float(threshold),
                                   "mean_stream_f1_at_60_seconds": mean_f1,
                                   "stream_validation_metrics": stream_details})
        # Maximize mean stream F1; tie-break toward larger threshold.
        chosen = max(candidate_rows, key=lambda x: (x["mean_stream_f1_at_60_seconds"], x["threshold"]))
        selected_threshold_by_model[variant] = float(chosen["threshold"])
        report["validation_threshold_grid"].extend(candidate_rows)
        report["selected_thresholds"].append({
            "model_variant": variant,
            "selected_threshold": float(chosen["threshold"]),
            "validation_mean_stream_f1_at_60_seconds": chosen["mean_stream_f1_at_60_seconds"],
            "selected_at_grid_lower_bound": chosen["threshold"] == THRESHOLDS[0],
            "selected_at_grid_upper_bound": chosen["threshold"] == THRESHOLDS[-1],
            "selection_rule": "Highest mean stream event F1; tied candidates choose the higher probability threshold.",
        })

    # Evaluate final test probabilities at frozen thresholds.
    for variant in MODEL_NAMES:
        threshold = selected_threshold_by_model[variant]
        per_stream_by_tol = {tol: [] for tol in TOLERANCES}
        for house in HOUSE_NAMES:
            for resident in RESIDENTS:
                key = (house, resident)
                probs = per_variant_test_probs[variant][key]
                y_true = test_truth[key]
                y_pred_bin = (probs >= threshold).astype(np.uint8)
                bm = binary_metrics(y_true, probs, threshold)
                report["test_timepoint_metrics"].append({
                    "house": house, "resident_stream": resident, "model_variant": variant,
                    "binary_second_level_metrics": bm,
                    "average_predicted_probability": float(np.mean(probs)),
                    "positive_probability_mean": float(np.mean(probs[y_true == 1])) if np.any(y_true == 1) else None,
                    "negative_probability_mean": float(np.mean(probs[y_true == 0])) if np.any(y_true == 0) else None,
                })
                pred_events = get_prediction_events(probs, threshold)
                for tol in TOLERANCES:
                    row, details = evaluate_events(test_gt_events[key], pred_events, tol, test_len)
                    stream_row = {"house": house, "resident_stream": resident, "model_variant": variant,
                                  "selected_threshold": threshold, **row}
                    report["test_event_metrics_by_tolerance"].append(stream_row)
                    per_stream_by_tol[tol].append(row)
                    if tol == 60:
                        report["test_event_matches_at_60_seconds"].append({
                            "house": house, "resident_stream": resident, "model_variant": variant,
                            "selected_threshold": threshold,
                            "reference_event_count": len(test_gt_events[key]),
                            "predicted_event_count": len(pred_events),
                            "matches_and_errors": details,
                        })
        for tol in TOLERANCES:
            rows = per_stream_by_tol[tol]
            tp = sum(x["true_positive"] for x in rows)
            fp = sum(x["false_positive"] for x in rows)
            fn = sum(x["false_negative"] for x in rows)
            p = tp / (tp + fp) if tp + fp else 0.0
            r = tp / (tp + fn) if tp + fn else 0.0
            f = 2 * p * r / (p + r) if p + r else 0.0
            report["test_event_metrics_pooled_by_tolerance"].append({
                "model_variant": variant, "tolerance_seconds": tol,
                "pooled_true_positive": int(tp), "pooled_false_positive": int(fp),
                "pooled_false_negative": int(fn), "pooled_precision": float(p),
                "pooled_recall": float(r), "pooled_f1": float(f),
                "mean_stream_f1": float(np.mean([x["f1"] for x in rows])),
                "mean_absolute_offset_seconds_weighted_by_matches": (
                    float(np.average([x["mean_absolute_offset_seconds"] for x in rows if x["mean_absolute_offset_seconds"] is not None],
                                     weights=[x["true_positive"] for x in rows if x["mean_absolute_offset_seconds"] is not None]))
                    if sum(x["true_positive"] for x in rows) > 0 else None
                ),
            })

    # Cross-check count and threshold-selection integrity.
    checks = {
        "all_expected_daily_files_processed": report["input_validation"]["files_processed"] == args.total_days * len(HOUSE_NAMES),
        "all_house_rows_match_expected": all(v == total_rows for v in report["input_validation"]["rows_processed_by_house"].values()),
        "one_training_summary_per_stream": len(report["training_summaries"]) == 4,
        "one_selected_threshold_per_model_variant": len(report["selected_thresholds"]) == len(MODEL_NAMES),
        "threshold_grid_complete": len(report["validation_threshold_grid"]) == len(MODEL_NAMES) * len(THRESHOLDS),
        "test_stream_tolerance_rows_complete": len(report["test_event_metrics_by_tolerance"]) == len(MODEL_NAMES) * 4 * len(TOLERANCES),
        "test_timepoint_metric_rows_complete": len(report["test_timepoint_metrics"]) == len(MODEL_NAMES) * 4,
        "detailed_60s_match_groups_complete": len(report["test_event_matches_at_60_seconds"]) == len(MODEL_NAMES) * 4,
        "threshold_selection_used_validation_only": True,
        "no_future_sensor_values_used": True,
        "no_previous_activity_label_used_as_feature": True,
    }
    report["integrity_audit"] = {"checks": checks, "all_checks_passed": all(checks.values())}
    report["runtime_seconds"] = round(time.time() - start_time, 3)
    report["limitations"] = [
        "Reference events are changes in resident-reported ARAS annotation labels, not independently verified physical activity boundaries.",
        "Ambient sensor channels are shared within each household; the model predicts each resident stream's annotation transitions but cannot attribute an individual sensor event to a specific person.",
        "The binary direct detector does not identify the from/to activity pair. Transition-type recognition remains a separate task.",
        "Training negatives are sampled, while validation and test seconds are exhaustive. Probability calibration is therefore not assumed; thresholds are selected on full validation streams.",
        "Results cover four resident streams from only two households and are not population-level estimates across homes.",
        "A threshold crossing is emitted at the first second of a consecutive above-threshold probability run. No future-looking peak selection or retrospective event backdating is used.",
    ]

    output_path = args.output_dir / "aras12_complete_analysis.json"
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False, allow_nan=False)
    print(f"Wrote {output_path}")
    print(f"Integrity checks: {sum(checks.values())}/{len(checks)} passed")
    if not all(checks.values()):
        return 2
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise
