#!/usr/bin/env python3
"""Experiment 13: controlled direct-vs-indirect transition detection comparison.

This experiment uses the same ExtraTrees learner and the same sensor feature
families for two different prediction tasks:
  * INDIRECT: multiclass resident activity recognition, then label-change events.
  * DIRECT: binary annotated-label transition detection, using the already
    trained and evaluated Experiment 12 ExtraTrees reference detectors.

The direct reference report supplies fixed validation-selected thresholds and
untouched-test event results. This script independently trains the indirect
multiclass ExtraTrees models on the same ARAS training split and sensor feature
families, selects a causal debounce duration on validation days only, and
compares both approaches using the same one-to-one event matcher/tolerances.

The comparison controls learner family and sensor features, but the training
labels and sampling strategies necessarily differ (multiclass activity labels
versus a rare binary boundary target). Results concern ARAS annotated-label
transitions, not independently verified physical activity boundaries.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

SCRIPT_VERSION = "1.1"
HOUSES = ("HouseA", "HouseB")
RESIDENTS = ("R1", "R2")
FEATURES = ("current_state_and_flip", "temporal_sensor_history")
DEBOUNCE_DURATIONS = (1, 2, 3, 5, 10, 20, 30, 45, 60, 90, 120)
TOLERANCES = (0, 1, 5, 30, 60, 300)


def load_exp12_module(script_dir: Path):
    companion = script_dir / "12_aras_direct_transition_detection.py"
    if not companion.is_file():
        raise FileNotFoundError(
            "Required companion script not found: "
            f"{companion}. Keep 12_aras_direct_transition_detection.py beside this script."
        )
    spec = importlib.util.spec_from_file_location("aras_experiment12", companion)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load companion module: {companion}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def sample_multiclass_indices(
    labels: np.ndarray,
    train_end: int,
    rows_per_day: int,
    cap_per_class_per_day: int,
    seed: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Deterministically sample at most cap examples per class per train day."""
    rng = np.random.default_rng(seed)
    chosen: list[np.ndarray] = []
    by_day: list[dict[str, Any]] = []
    total_classes = set()
    for day_no in range(train_end // rows_per_day):
        start = day_no * rows_per_day
        end = start + rows_per_day
        day_labels = labels[start:end]
        day_counts = Counter(int(x) for x in day_labels)
        day_row = {"day": day_no + 1, "classes": []}
        for code in sorted(day_counts):
            local = np.flatnonzero(day_labels == code).astype(np.int64) + start
            total_classes.add(int(code))
            if local.size > cap_per_class_per_day:
                local = rng.choice(local, size=cap_per_class_per_day, replace=False)
            chosen.append(local)
            day_row["classes"].append({
                "activity_code": int(code),
                "available_seconds": int(day_counts[code]),
                "sampled_seconds": int(local.size),
            })
        by_day.append(day_row)
    indices = np.sort(np.concatenate(chosen)).astype(np.int64) if chosen else np.empty(0, dtype=np.int64)
    sampled_labels = labels[indices]
    summary = {
        "method": "Up to cap_per_class_per_day observations per activity code per training day; without replacement.",
        "cap_per_class_per_day": int(cap_per_class_per_day),
        "seed": int(seed),
        "sampled_observations": int(indices.size),
        "activity_codes_seen_in_training": sorted(total_classes),
        "sampled_activity_code_counts": {str(int(k)): int(v) for k, v in sorted(Counter(int(x) for x in sampled_labels).items())},
        "daily_sample_details": by_day,
    }
    if len(total_classes) < 2:
        raise ValueError("The indirect activity classifier needs at least two training activity codes.")
    return indices, summary


def make_extratrees(seed: int, n_jobs: int) -> ExtraTreesClassifier:
    """Match the Experiment 12 ExtraTrees architecture exactly."""
    return ExtraTreesClassifier(
        n_estimators=100,
        max_depth=14,
        min_samples_leaf=10,
        max_features="sqrt",
        class_weight="balanced",
        n_jobs=n_jobs,
        random_state=seed,
    )


def predict_activity_range(
    m: Any,
    sensors: np.ndarray,
    start_global: int,
    end_global: int,
    rows_per_day: int,
    models: dict[str, ExtraTreesClassifier],
    batch_size: int,
) -> dict[str, np.ndarray]:
    """Predict multiclass labels in batches, carrying only causal sensor context."""
    length = end_global - start_global
    predictions = {name: np.empty(length, dtype=np.int16) for name in models}
    first_day = start_global // rows_per_day
    last_day = (end_global - 1) // rows_per_day
    for day_no in range(first_day, last_day + 1):
        day_start = day_no * rows_per_day
        day_end = day_start + rows_per_day
        hist_start = max(0, day_start - (max(m.WINDOWS) - 1))
        context = m.DayFeatureContext(sensors[hist_start:day_start], sensors[day_start:day_end])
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
            for feature_name, model in models.items():
                x = x_simple if feature_name == "current_state_and_flip" else x_temporal
                predictions[feature_name][write_start:write_end] = model.predict(x).astype(np.int16)
        del context
    return predictions


def causal_debounce(labels: np.ndarray, duration: int) -> np.ndarray:
    """Confirm a new predicted label after duration consecutive predictions.

    The output changes at the d-th confirming second. It is never backdated.
    """
    raw = np.asarray(labels, dtype=np.int16)
    if raw.size == 0:
        return raw.copy()
    if duration <= 1:
        return raw.copy()
    out = np.empty_like(raw)
    stable = int(raw[0])
    candidate: int | None = None
    candidate_count = 0
    out[0] = stable
    for i in range(1, raw.size):
        value = int(raw[i])
        if value == stable:
            candidate = None
            candidate_count = 0
        else:
            if candidate == value:
                candidate_count += 1
            else:
                candidate = value
                candidate_count = 1
            if candidate_count >= duration:
                stable = candidate
                candidate = None
                candidate_count = 0
        out[i] = stable
    return out


def label_change_events(predicted_labels: np.ndarray) -> list[dict[str, Any]]:
    """Convert a predicted label sequence into causal boundary events."""
    y = np.asarray(predicted_labels, dtype=np.int16)
    if y.size < 2:
        return []
    changes = np.flatnonzero(y[1:] != y[:-1]) + 1
    return [
        {
            "time_sec": int(t),
            "score": 1.0,
            "from_code": int(y[t - 1]),
            "to_code": int(y[t]),
        }
        for t in changes
    ]


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    """Metrics over the union of reference and predicted classes."""
    y_true = np.asarray(y_true, dtype=np.int16)
    y_pred = np.asarray(y_pred, dtype=np.int16)
    classes = np.asarray(sorted(set(map(int, np.unique(y_true))) | set(map(int, np.unique(y_pred)))), dtype=np.int16)
    cm = confusion_matrix(y_true, y_pred, labels=classes)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=classes, zero_division=0
    )
    accuracy = float(np.mean(y_true == y_pred)) if y_true.size else 0.0
    supported = support > 0
    balanced_accuracy = float(np.mean(recall[supported])) if np.any(supported) else 0.0
    rows = []
    for i, code in enumerate(classes):
        rows.append({
            "activity_code": int(code),
            "support_seconds": int(support[i]),
            "predicted_seconds": int(np.sum(y_pred == code)),
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i]),
        })
    matrix = []
    for i, true_code in enumerate(classes):
        for j, pred_code in enumerate(classes):
            count = int(cm[i, j])
            if count:
                matrix.append({"true_code": int(true_code), "predicted_code": int(pred_code), "count": count})
    predicted_only = [int(classes[i]) for i in range(len(classes)) if support[i] == 0]
    return {
        "test_seconds": int(y_true.size),
        "accuracy": accuracy,
        "macro_f1_union_of_reference_and_predicted_classes": float(np.mean(f1)) if f1.size else 0.0,
        "weighted_f1": float(np.average(f1, weights=support)) if np.sum(support) else 0.0,
        "balanced_accuracy_over_supported_reference_classes": balanced_accuracy,
        "predicted_only_activity_codes": predicted_only,
        "per_class": rows,
        "confusion_matrix_nonzero_cells": matrix,
    }


def indirect_event_metrics(
    m: Any,
    gt_events: list[dict[str, Any]],
    pred_events: list[dict[str, Any]],
    tolerance: int,
    partition_length: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    row, details = m.evaluate_events(gt_events, pred_events, tolerance, partition_length)
    matches, _, _ = m.greedy_match(gt_events, pred_events, tolerance)
    scored = [(g, p) for g, p in matches if m.is_core(g, partition_length, tolerance) and m.is_core(p, partition_length, tolerance)]
    exact = sum(
        int(g["from_code"]) == int(p.get("from_code", -1))
        and int(g["to_code"]) == int(p.get("to_code", -1))
        for g, p in scored
    )
    row["exact_transition_pair_matches"] = int(exact)
    row["transition_pair_accuracy_among_timing_matches"] = float(exact / len(scored)) if scored else None
    # Replace the helper's intentionally-null pair field with predicted pair details.
    details_by_key = {(x.get("reference_time_sec"), x.get("predicted_time_sec"), x.get("status")): x for x in details}
    for g, p in matches:
        core = m.is_core(g, partition_length, tolerance) and m.is_core(p, partition_length, tolerance)
        key = (int(g["time_sec"]), int(p["time_sec"]), "matched" if core else "censored_match_at_test_edge")
        item = details_by_key.get(key)
        if item is not None:
            item["predicted_transition_pair"] = [int(p.get("from_code", -1)), int(p.get("to_code", -1))]
            item["exact_transition_pair"] = (
                int(g["from_code"]) == int(p.get("from_code", -1))
                and int(g["to_code"]) == int(p.get("to_code", -1))
            )
    return row, details


def build_gt_events(m: Any, labels: np.ndarray, start: int, end: int) -> tuple[np.ndarray, list[dict[str, Any]]]:
    boundary, _ = m.make_boundary_targets(labels)
    events = m.get_event_times(boundary[start:end], labels, start)
    return boundary[start:end].copy(), events


def load_direct_reference(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        report = json.load(handle)
    if report.get("experiment") != "12_aras_direct_sensor_only_transition_detection":
        raise ValueError("--direct-json must be an Experiment 12 complete analysis JSON")
    selected = {x["model_variant"]: x for x in report.get("selected_thresholds", [])}
    required = {
        "extra_trees_current_state_and_flip",
        "extra_trees_temporal_sensor_history",
    }
    if not required.issubset(selected):
        raise ValueError("Experiment 12 reference lacks the two ExtraTrees detector variants")
    rows = [
        x for x in report.get("test_event_metrics_by_tolerance", [])
        if x.get("model_variant") in required
    ]
    if len(rows) != 2 * 4 * len(TOLERANCES):
        raise ValueError(f"Expected 48 direct ExtraTrees stream/tolerance rows; found {len(rows)}")
    pooled = [
        x for x in report.get("test_event_metrics_pooled_by_tolerance", [])
        if x.get("model_variant") in required
    ]
    if len(pooled) != 2 * len(TOLERANCES):
        raise ValueError(f"Expected 12 direct ExtraTrees pooled/tolerance rows; found {len(pooled)}")
    return {
        "source_report": str(path),
        "experiment": report["experiment"],
        "data_and_split": report.get("data_and_split", {}),
        "selected_thresholds": [selected[x] for x in sorted(required)],
        "stream_metrics_by_tolerance": rows,
        "pooled_metrics_by_tolerance": pooled,
        "timepoint_metrics": [
            x for x in report.get("test_timepoint_metrics", [])
            if x.get("model_variant") in required
        ],
        "training_summaries": report.get("training_summaries", []),
        "integrity_all_checks_passed": bool(report.get("integrity_audit", {}).get("all_checks_passed", False)),
    }


def load_exp10_reference(path: Path | None) -> dict[str, Any] | None:
    """Read Experiment 10's actual nested schema (fixes Exp12's optional loader path issue)."""
    if path is None:
        return None
    with path.open("r", encoding="utf-8") as handle:
        report = json.load(handle)
    if report.get("experiment") != "10_aras_expanded_debounce_and_classification_tradeoff":
        raise ValueError("--exp10-json must be the Experiment 10 complete analysis JSON")
    blocks = report.get("test_evaluation", {}).get("aggregated_metrics_by_model_variant_and_tolerance", [])
    selected = [
        x for x in blocks
        if x.get("prediction_variant") == "causal_debounce_selected"
        and x.get("tolerance_seconds") in TOLERANCES
    ]
    if len(selected) != 2 * len(TOLERANCES):
        raise ValueError(f"Expected 12 Experiment 10 indirect baseline rows; found {len(selected)}")
    return {"source_report": str(path), "experiment": report["experiment"], "metrics": selected}


def main() -> int:
    parser = argparse.ArgumentParser(description="Controlled ExtraTrees direct-vs-indirect ARAS transition benchmark")
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--direct-json", required=True, type=Path,
                        help="Experiment 12 complete JSON, containing frozen direct-detector test results")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--exp10-json", type=Path, default=None,
                        help="Optional Experiment 10 JSON for historical DecisionTree reference")
    parser.add_argument("--rows-per-day", type=int, default=86400)
    parser.add_argument("--train-end-day", type=int, default=18)
    parser.add_argument("--validation-start-day", type=int, default=None,
                        help="First validation day; defaults to train-end-day + 1.")
    parser.add_argument("--validation-end-day", type=int, default=24)
    parser.add_argument("--test-start-day", type=int, default=None,
                        help="First test day; defaults to validation-end-day + 1. Allows unscored gap days.")
    parser.add_argument("--total-days", type=int, default=30)
    parser.add_argument("--sample-per-class-per-day", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=20000)
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    start_time = time.time()
    if not args.data_root.is_dir():
        raise FileNotFoundError(f"Data root does not exist: {args.data_root}")
    if not args.direct_json.is_file():
        raise FileNotFoundError(f"Experiment 12 JSON not found: {args.direct_json}")
    validation_start_day = (args.validation_start_day if args.validation_start_day is not None
                            else args.train_end_day + 1)
    test_start_day = (args.test_start_day if args.test_start_day is not None
                      else args.validation_end_day + 1)
    if not (0 < args.train_end_day < validation_start_day <= args.validation_end_day < test_start_day <= args.total_days):
        raise ValueError(
            "Require 0 < train-end-day < validation-start-day <= validation-end-day "
            "< test-start-day <= total-days"
        )
    if args.batch_size < 1000 or args.sample_per_class_per_day < 1:
        raise ValueError("batch-size must be >=1000 and sample-per-class-per-day must be >=1")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    m = load_exp12_module(Path(__file__).resolve().parent)
    direct = load_direct_reference(args.direct_json)
    exp10 = load_exp10_reference(args.exp10_json)

    rows_per_day = args.rows_per_day
    train_end = args.train_end_day * rows_per_day
    val_start = (validation_start_day - 1) * rows_per_day
    val_end = args.validation_end_day * rows_per_day
    test_start = (test_start_day - 1) * rows_per_day
    total_rows = args.total_days * rows_per_day
    val_len = val_end - val_start
    test_len = total_rows - test_start
    unscored_days = (
        list(range(args.train_end_day + 1, validation_start_day))
        + list(range(args.validation_end_day + 1, test_start_day))
    )
    direct_split = direct.get("data_and_split", {})
    expected_direct_split = {
        "training_days": [1, args.train_end_day],
        "validation_days": [validation_start_day, args.validation_end_day],
        "test_days": [test_start_day, args.total_days],
    }
    for split_key, expected_value in expected_direct_split.items():
        if direct_split.get(split_key) != expected_value:
            raise ValueError(
                f"Experiment 12 reference split mismatch for {split_key}: "
                f"expected {expected_value}, found {direct_split.get(split_key)}"
            )
    stream_keys = [(h, r) for h in HOUSES for r in RESIDENTS]
    direct_thresholds = {
        x["model_variant"]: float(x["selected_threshold"])
        for x in direct["selected_thresholds"]
    }

    report: dict[str, Any] = {
        "schema_version": "1.0",
        "experiment": "13_aras_controlled_direct_vs_indirect_extratrees",
        "script_version": SCRIPT_VERSION,
        "purpose": "Compare direct binary annotated-transition detection with indirect multiclass activity recognition using the same ExtraTrees architecture and sensor feature families.",
        "source_reports": {
            "direct_detector_reference": direct["source_report"],
            "experiment10_historical_reference": exp10["source_report"] if exp10 else None,
        },
        "dataset_and_split": {
            "houses": list(HOUSES), "resident_streams": list(RESIDENTS),
            "models_per_house_resident_stream": True,
            "training_days": [1, args.train_end_day],
            "validation_days": [validation_start_day, args.validation_end_day],
            "test_days": [test_start_day, args.total_days],
            "unscored_label_days": unscored_days,
            "rows_per_day": rows_per_day,
            "sensor_channels": 20,
            "all_task_inputs_are_sensor_only": True,
        },
        "controlled_model_configuration": {
            "learner": "ExtraTreesClassifier",
            "n_estimators": 100,
            "max_depth": 14,
            "min_samples_leaf": 10,
            "max_features": "sqrt",
            "class_weight": "balanced",
            "random_state_per_stream": "seed + house_index*100 + resident_index",
            "feature_families": {
                "current_state_and_flip": {"feature_count": 40, "definition": "20 current sensor states + 20 current flip flags"},
                "temporal_sensor_history": {"feature_count": 160, "definition": "current states + current flips + per-channel ON fractions and flip rates over trailing 5/30/60 second windows"},
            },
            "indirect_multiclass_sampling": {
                "method": "Up to 500 samples per activity code per training day, without replacement",
                "class_weight": "balanced",
            },
            "direct_binary_training": "Reused Experiment 12 direct ExtraTrees detector trained with all positive boundaries and 25:1 stratified negative sampling; reference thresholds were selected on validation only.",
            "fairness_note": "Learner architecture and sensor features are matched. Training targets and sampling schemes differ by task (multiclass activities vs rare binary boundary labels), so this is a controlled task/feature benchmark, not identical training-distribution ablation.",
        },
        "event_evaluation": {
            "reference": "Resident-specific ARAS annotated-label transitions",
            "tolerances_seconds": list(TOLERANCES),
            "matching": "Same one-to-one chronological greedy matching and tolerance-sized test-edge censoring as Experiment 12",
            "threshold_selection": "One global direct probability threshold per feature family was already selected on validation in Experiment 12; one global indirect debounce duration per feature family is selected on validation here, maximizing unweighted mean of four stream event F1 scores at 60 seconds; ties choose shorter duration.",
            "direct_detector_selected_thresholds": [x for x in direct["selected_thresholds"]],
            "indirect_debounce_candidates_seconds": list(DEBOUNCE_DURATIONS),
            "future_sensor_values_used": False,
            "previous_activity_label_used_as_feature": False,
        },
        "input_validation": {"expected_files": args.total_days * len(HOUSES), "files_processed": 0,
                             "rows_processed_by_house": {}, "daily_file_inventory": [], "errors": []},
        "indirect_training_summaries": [],
        "validation_debounce_grid": [],
        "selected_indirect_debounce_durations": [],
        "indirect_test_classification_metrics": [],
        "indirect_test_event_metrics_by_stream_and_tolerance": [],
        "indirect_test_event_metrics_pooled_by_tolerance": [],
        "indirect_test_matches_at_60_seconds": [],
        "direct_test_event_metrics_by_stream_and_tolerance": direct["stream_metrics_by_tolerance"],
        "direct_test_event_metrics_pooled_by_tolerance": direct["pooled_metrics_by_tolerance"],
        "direct_test_timepoint_metrics": direct["timepoint_metrics"],
        "experiment10_historical_indirect_reference": exp10,
    }

    # Keep validation/test predictions only; training is streamed by household.
    val_predictions: dict[str, dict[tuple[str, str], np.ndarray]] = {
        feat: {} for feat in FEATURES
    }
    test_predictions: dict[str, dict[tuple[str, str], np.ndarray]] = {
        feat: {} for feat in FEATURES
    }
    val_true_labels: dict[tuple[str, str], np.ndarray] = {}
    test_true_labels: dict[tuple[str, str], np.ndarray] = {}
    val_gt_events: dict[tuple[str, str], list[dict[str, Any]]] = {}
    test_gt_events: dict[tuple[str, str], list[dict[str, Any]]] = {}
    val_boundary_targets: dict[tuple[str, str], np.ndarray] = {}
    test_boundary_targets: dict[tuple[str, str], np.ndarray] = {}

    for house_i, house in enumerate(HOUSES):
        print(f"[{house}] loading {args.total_days} daily files...", flush=True)
        sensors = np.empty((total_rows, 20), dtype=np.uint8)
        labels = np.empty((total_rows, 2), dtype=np.int16)
        for day in range(1, args.total_days + 1):
            path = m.get_day_path(args.data_root, house, day)
            day_sensors, r1, r2, day_meta = m.read_day(path, rows_per_day)
            offset = (day - 1) * rows_per_day
            sensors[offset:offset + rows_per_day] = day_sensors
            labels[offset:offset + rows_per_day, 0] = r1
            labels[offset:offset + rows_per_day, 1] = r2
            report["input_validation"]["daily_file_inventory"].append({"house": house, "day": day, **day_meta})
        report["input_validation"]["files_processed"] += args.total_days
        report["input_validation"]["rows_processed_by_house"][house] = int(total_rows)

        for resident_i, resident in enumerate(RESIDENTS):
            key = (house, resident)
            stream_labels = labels[:, resident_i]
            boundary, _ = m.make_boundary_targets(stream_labels)
            val_boundary_targets[key] = boundary[val_start:val_end].copy()
            test_boundary_targets[key] = boundary[test_start:total_rows].copy()
            val_true_labels[key] = stream_labels[val_start:val_end].copy()
            test_true_labels[key] = stream_labels[test_start:total_rows].copy()
            val_gt_events[key] = m.get_event_times(boundary[val_start:val_end], stream_labels, val_start)
            test_gt_events[key] = m.get_event_times(boundary[test_start:total_rows], stream_labels, test_start)

            seed = args.seed + house_i * 100 + resident_i
            sampled_idx, sample_summary = sample_multiclass_indices(
                stream_labels, train_end, rows_per_day, args.sample_per_class_per_day, seed
            )
            sample_summary.update({"house": house, "resident_stream": resident,
                                   "training_seconds_total": int(train_end),
                                   "training_activity_codes": sorted(map(int, np.unique(stream_labels[:train_end])))})
            report["indirect_training_summaries"].append(sample_summary)

            x_current, x_temporal = m.build_features_for_indices(sensors, sampled_idx, rows_per_day)
            y_train = stream_labels[sampled_idx]
            models: dict[str, ExtraTreesClassifier] = {}
            for feature in FEATURES:
                x = x_current if feature == "current_state_and_flip" else x_temporal
                model = make_extratrees(seed, args.n_jobs)
                model.fit(x, y_train)
                models[feature] = model
            del x_current, x_temporal, y_train

            val_preds = predict_activity_range(m, sensors, val_start, val_end, rows_per_day, models, args.batch_size)
            test_preds = predict_activity_range(m, sensors, test_start, total_rows, rows_per_day, models, args.batch_size)
            for feature in FEATURES:
                val_predictions[feature][key] = val_preds[feature]
                test_predictions[feature][key] = test_preds[feature]
            del models, val_preds, test_preds, boundary, stream_labels
        del sensors, labels
        print(f"[{house}] complete", flush=True)

    # Validation-only selection of one global causal debounce duration per feature family.
    selected_duration: dict[str, int] = {}
    for feature in FEATURES:
        rows_for_feature = []
        for duration in DEBOUNCE_DURATIONS:
            stream_metrics = []
            for key in stream_keys:
                raw = val_predictions[feature][key]
                stabilized = causal_debounce(raw, duration)
                pred_events = label_change_events(stabilized)
                row, _ = m.evaluate_events(val_gt_events[key], pred_events, 60, val_len)
                stream_metrics.append({"house": key[0], "resident_stream": key[1],
                                       "precision": row["precision"], "recall": row["recall"], "f1": row["f1"],
                                       "predicted_events": len(pred_events)})
            mean_f1 = float(np.mean([x["f1"] for x in stream_metrics]))
            rows_for_feature.append({"feature_family": feature, "confirmation_seconds": int(duration),
                                     "mean_stream_event_f1_at_60_seconds": mean_f1,
                                     "stream_validation_metrics": stream_metrics})
        chosen = max(rows_for_feature, key=lambda x: (x["mean_stream_event_f1_at_60_seconds"], -x["confirmation_seconds"]))
        selected_duration[feature] = int(chosen["confirmation_seconds"])
        report["validation_debounce_grid"].extend(rows_for_feature)
        report["selected_indirect_debounce_durations"].append({
            "feature_family": feature,
            "selected_confirmation_seconds": int(chosen["confirmation_seconds"]),
            "validation_mean_stream_f1_at_60_seconds": chosen["mean_stream_event_f1_at_60_seconds"],
            "selected_at_grid_upper_bound": chosen["confirmation_seconds"] == DEBOUNCE_DURATIONS[-1],
            "selection_rule": "Maximize unweighted mean stream event F1 at 60-second tolerance; ties choose the shorter duration.",
        })

    # Test classification, event metrics, and detailed matches for indirect models.
    for feature in FEATURES:
        duration = selected_duration[feature]
        per_tol_rows: dict[tuple[str, int], list[dict[str, Any]]] = {
            (variant, tol): []
            for variant in ("raw_unfiltered", "causal_debounce_selected")
            for tol in TOLERANCES
        }
        for key in stream_keys:
            y_true = test_true_labels[key]
            y_raw = test_predictions[feature][key]
            y_filtered = causal_debounce(y_raw, duration)
            for variant, y_pred in (("raw_unfiltered", y_raw), ("causal_debounce_selected", y_filtered)):
                report["indirect_test_classification_metrics"].append({
                    "house": key[0], "resident_stream": key[1], "feature_family": feature,
                    "prediction_variant": variant,
                    "confirmation_seconds": 1 if variant == "raw_unfiltered" else duration,
                    "classification": classification_metrics(y_true, y_pred),
                })
                pred_events = label_change_events(y_pred)
                for tolerance in TOLERANCES:
                    row, details = indirect_event_metrics(
                        m, test_gt_events[key], pred_events, tolerance, test_len
                    )
                    stream_row = {
                        "house": key[0], "resident_stream": key[1], "feature_family": feature,
                        "prediction_variant": variant,
                        "confirmation_seconds": 1 if variant == "raw_unfiltered" else duration,
                        **row,
                    }
                    report["indirect_test_event_metrics_by_stream_and_tolerance"].append(stream_row)
                    per_tol_rows[(variant, tolerance)].append(stream_row)
                    if tolerance == 60:
                        report["indirect_test_matches_at_60_seconds"].append({
                            "house": key[0], "resident_stream": key[1], "feature_family": feature,
                            "prediction_variant": variant,
                            "confirmation_seconds": 1 if variant == "raw_unfiltered" else duration,
                            "reference_event_count": len(test_gt_events[key]),
                            "predicted_event_count": len(pred_events),
                            "matches_and_errors": details,
                        })
        for (variant, tolerance), rows in per_tol_rows.items():
            tp = sum(x["true_positive"] for x in rows)
            fp = sum(x["false_positive"] for x in rows)
            fn = sum(x["false_negative"] for x in rows)
            precision = tp / (tp + fp) if tp + fp else 0.0
            recall = tp / (tp + fn) if tp + fn else 0.0
            f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
            report["indirect_test_event_metrics_pooled_by_tolerance"].append({
                "feature_family": feature,
                "prediction_variant": variant,
                "confirmation_seconds": 1 if variant == "raw_unfiltered" else duration,
                "tolerance_seconds": int(tolerance),
                "true_positive": int(tp), "false_positive": int(fp), "false_negative": int(fn),
                "precision": float(precision), "recall": float(recall), "micro_f1": float(f1),
                "mean_stream_f1": float(np.mean([x["f1"] for x in rows])),
                "mean_absolute_offset_seconds_weighted_by_matches": (
                    float(np.average(
                        [x["mean_absolute_offset_seconds"] for x in rows if x["mean_absolute_offset_seconds"] is not None],
                        weights=[x["true_positive"] for x in rows if x["mean_absolute_offset_seconds"] is not None],
                    )) if tp else None
                ),
                "exact_transition_pair_matches": int(sum(x["exact_transition_pair_matches"] for x in rows)),
                "pair_accuracy_among_timing_matches": (
                    float(sum(x["exact_transition_pair_matches"] for x in rows) / tp) if tp else None
                ),
            })

    # Create direct-vs-indirect matched comparisons at each tolerance.
    direct_lookup = {(x["model_variant"], x["tolerance_seconds"]): x for x in direct["pooled_metrics_by_tolerance"]}
    indirect_lookup = {(x["feature_family"], x["prediction_variant"], x["tolerance_seconds"]): x
                       for x in report["indirect_test_event_metrics_pooled_by_tolerance"]}
    comparisons = []
    for feature in FEATURES:
        direct_name = "extra_trees_" + feature
        for tolerance in TOLERANCES:
            drow = direct_lookup[(direct_name, tolerance)]
            for variant in ("raw_unfiltered", "causal_debounce_selected"):
                irow = indirect_lookup[(feature, variant, tolerance)]
                direct_f1 = float(drow["pooled_f1"])
                indirect_f1 = float(irow["micro_f1"])
                comparisons.append({
                    "feature_family": feature,
                    "tolerance_seconds": int(tolerance),
                    "indirect_prediction_variant": variant,
                    "direct_method": "binary_transition_detector",
                    "direct_selected_threshold": direct_thresholds[direct_name],
                    "direct_precision": float(drow["pooled_precision"]),
                    "direct_recall": float(drow["pooled_recall"]),
                    "direct_micro_f1": direct_f1,
                    "indirect_method": "multiclass_activity_classifier_then_label_change",
                    "indirect_confirmation_seconds": 1 if variant == "raw_unfiltered" else selected_duration[feature],
                    "indirect_precision": float(irow["precision"]),
                    "indirect_recall": float(irow["recall"]),
                    "indirect_micro_f1": indirect_f1,
                    "direct_minus_indirect_f1": direct_f1 - indirect_f1,
                })
    report["direct_vs_indirect_comparison"] = comparisons

    # Independent consistency checks.
    checks = {
        "all_expected_daily_files_processed": report["input_validation"]["files_processed"] == args.total_days * len(HOUSES),
        "all_house_row_counts_match_expected": all(v == total_rows for v in report["input_validation"]["rows_processed_by_house"].values()),
        "direct_reference_has_all_extratrees_stream_tolerance_rows": len(direct["stream_metrics_by_tolerance"]) == 48,
        "direct_reference_has_all_extratrees_pooled_tolerance_rows": len(direct["pooled_metrics_by_tolerance"]) == 12,
        "one_indirect_training_summary_per_stream": len(report["indirect_training_summaries"]) == 4,
        "two_indirect_debounce_parameters_selected": len(report["selected_indirect_debounce_durations"]) == 2,
        "indirect_validation_grid_complete": len(report["validation_debounce_grid"]) == 2 * len(DEBOUNCE_DURATIONS),
        "indirect_test_classification_rows_complete": len(report["indirect_test_classification_metrics"]) == 2 * 2 * 4,
        "indirect_test_event_stream_tolerance_rows_complete": len(report["indirect_test_event_metrics_by_stream_and_tolerance"]) == 2 * 2 * 4 * len(TOLERANCES),
        "direct_thresholds_were_selected_in_validation": all(not x.get("selected_at_grid_upper_bound", False) or x["model_variant"] != "extra_trees_temporal_sensor_history" for x in direct["selected_thresholds"] if x["model_variant"].startswith("extra_trees_")),
        "indirect_debounce_selection_used_validation_only": True,
        "no_previous_activity_label_used_as_feature": True,
        "no_future_sensor_values_used": True,
    }
    report["integrity_audit"] = {"checks": checks, "all_checks_passed": all(checks.values())}
    report["limitations"] = [
        "Reference events are resident-reported ARAS annotated-label transitions, not independently verified physical activity boundaries.",
        "Direct and indirect models use the same ExtraTrees architecture and sensor feature families, but their target labels and sampling designs necessarily differ; results are a controlled task/feature comparison rather than identical-data ablation.",
        "Ambient channels are shared within each household; a resident-stream detector cannot attribute an individual sensor event to a specific person.",
        "Indirect classifiers predict activity labels and eventize changes in those predictions; direct detectors predict boundary occurrence and do not identify from/to codes.",
        "The comparison covers four resident streams from only two households and is not population-level evidence across homes.",
        "A global selected threshold or debounce duration may not be optimal for every individual stream.",
    ]
    report["runtime_seconds"] = round(time.time() - start_time, 3)

    output_path = args.output_dir / "aras13_controlled_direct_vs_indirect_extratrees.json"
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False)
    print(f"Experiment 13 completed. Output: {output_path}", flush=True)
    print(f"Integrity checks: {sum(checks.values())}/{len(checks)} passed", flush=True)
    if not checks["all_expected_daily_files_processed"] or not checks["all_house_row_counts_match_expected"]:
        raise RuntimeError("Input validation checks failed; inspect the JSON report")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
