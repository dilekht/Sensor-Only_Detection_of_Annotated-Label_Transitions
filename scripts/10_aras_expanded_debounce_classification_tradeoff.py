#!/usr/bin/env python3
"""Experiment 10: expanded causal-debounce tuning and classification trade-off.

Reuses Experiment 08's exact data parser, feature construction, training sampler,
and decision-tree fitting functions. It expands candidate confirmation durations
beyond 30 seconds because Experiment 09 selected the largest candidate for both
models. It also reports time-point classification metrics before and after the
selected filter, so event-detection gains can be weighed against classification
quality changes.

One confirmation duration per model is selected using validation event F1 only.
The selected duration is frozen before test evaluation. A single comprehensive
JSON report is generated.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import importlib.util
import json
import math
import sys
import time
from pathlib import Path
from statistics import mean
from typing import Dict, List, Tuple


def load_exp08_module():
    source = Path(__file__).with_name("08_aras_transition_event_evaluation.py")
    if not source.exists():
        raise FileNotFoundError(
            "Required companion script is missing: 08_aras_transition_event_evaluation.py. "
            "Keep it in the same scripts folder as this Experiment 09 script."
        )
    spec = importlib.util.spec_from_file_location("aras_experiment_08", source)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load companion script: {source}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


EXP08 = load_exp08_module()
np = EXP08.np


def rle_segments(values: np.ndarray) -> List[Tuple[int, int, int]]:
    """Return (start, end-exclusive, value) segments for a 1-D label series."""
    values = np.asarray(values)
    if values.ndim != 1 or values.size == 0:
        return []
    change_points = np.flatnonzero(values[1:] != values[:-1]) + 1
    starts = np.concatenate((np.array([0], dtype=np.int64), change_points))
    ends = np.concatenate((change_points, np.array([values.size], dtype=np.int64)))
    return [(int(s), int(e), int(values[s])) for s, e in zip(starts, ends)]


def causal_debounce(raw: np.ndarray, initial_label: int, confirmation_seconds: int) -> np.ndarray:
    """Causal stable-label filter; switch only when a candidate run is confirmed.

    For d=1 this is exactly the raw sequence. For d>1, runs shorter than d are
    ignored, and a persistent new label takes effect at the d-th observation
    of that run (not at its first observation).
    """
    if confirmation_seconds < 1:
        raise ValueError("confirmation_seconds must be at least 1")
    raw = np.asarray(raw, dtype=np.int16)
    if raw.ndim != 1:
        raise ValueError("raw predictions must be one-dimensional")
    if raw.size == 0:
        return raw.copy()
    out = np.empty(raw.size, dtype=np.int16)
    stable = int(initial_label)
    for start, end, label in rle_segments(raw):
        length = end - start
        if label == stable or length < confirmation_seconds:
            out[start:end] = stable
        else:
            confirm_at = start + confirmation_seconds - 1
            out[start:confirm_at] = stable
            stable = label
            out[confirm_at:end] = stable
    if confirmation_seconds == 1 and not np.array_equal(out, raw):
        raise RuntimeError("Internal error: d=1 causal debounce must equal raw labels")
    return out


def write_csv(path: Path, rows: List[dict]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8-sig")
        return
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def events_in_interval(events: List[dict], start: int, end: int, rebase: int = 0) -> List[dict]:
    """Select [start,end) events and optionally rebase their timestamps."""
    result = []
    for event in events:
        t = int(event["time_sec"])
        if start <= t < end:
            item = dict(event)
            item["time_sec"] = t - rebase
            result.append(item)
    return result


def evaluate_stream_events(
    gt_events: List[dict], pred_events: List[dict], total_seconds: int,
    tolerances: Tuple[int, ...], exp08,
) -> List[dict]:
    rows = []
    for tolerance in tolerances:
        metrics, _ = exp08.evaluate_tolerance(gt_events, pred_events, tolerance, total_seconds)
        rows.append(metrics)
    return rows



def json_safe(value):
    """Recursively convert numpy/scalar values to strict JSON-compatible types."""
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        v = float(value)
        return v if math.isfinite(v) else None
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, np.bool_):
        return bool(value)
    if value is None or isinstance(value, (str, int, bool)):
        return value
    return str(value)


def timepoint_classification_summary(y_true: np.ndarray, y_pred: np.ndarray, training_labels: List[int]) -> dict:
    """Summarize second-level classification with unseen classes kept visible.

    Macro-F1 and weighted-F1 are calculated over activity codes present in the
    test reference labels. Thus, a test code unseen in training contributes a
    zero F1 rather than silently disappearing from the macro average.
    """
    from sklearn.metrics import (
        accuracy_score,
        balanced_accuracy_score,
        confusion_matrix,
        precision_recall_fscore_support,
    )

    y_true = np.asarray(y_true, dtype=np.int16)
    y_pred = np.asarray(y_pred, dtype=np.int16)
    if y_true.ndim != 1 or y_pred.ndim != 1 or y_true.size != y_pred.size:
        raise ValueError("Time-point classification arrays must be 1-D and equally sized")
    if y_true.size == 0:
        raise ValueError("Cannot summarize empty test sequences")

    reference_labels = sorted(int(x) for x in np.unique(y_true))
    predicted_labels = sorted(int(x) for x in np.unique(y_pred))
    matrix_labels = sorted(set(reference_labels) | set(predicted_labels))
    p, r, f, support = precision_recall_fscore_support(
        y_true, y_pred, labels=reference_labels, zero_division=0
    )
    weighted_f1 = float(np.average(f, weights=support)) if int(np.sum(support)) else 0.0
    per_class = []
    for label, precision, recall, f1, n_support in zip(reference_labels, p, r, f, support):
        per_class.append({
            "activity_code": int(label),
            "support_seconds": int(n_support),
            "predicted_seconds": int(np.sum(y_pred == label)),
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "unseen_in_training": int(label) not in set(int(x) for x in training_labels),
        })
    cm = confusion_matrix(y_true, y_pred, labels=matrix_labels)
    return {
        "test_seconds": int(y_true.size),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1_over_test_reference_classes": float(np.mean(f)),
        "weighted_f1_over_test_reference_classes": weighted_f1,
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "training_activity_codes": sorted(int(x) for x in training_labels),
        "test_reference_activity_codes": reference_labels,
        "predicted_activity_codes": predicted_labels,
        "test_activity_codes_unseen_in_training": [x for x in reference_labels if x not in set(training_labels)],
        "per_class_metrics": per_class,
        "confusion_matrix": {
            "label_order": matrix_labels,
            "counts": cm.astype(int).tolist(),
        },
    }


def aggregate_test_metrics(metric_rows: List[dict]) -> List[dict]:
    """Create both pooled micro metrics and mean stream-level metrics."""
    grouped: Dict[Tuple[str, str, int, int], List[dict]] = {}
    for row in metric_rows:
        key = (
            row["model"], row["prediction_variant"],
            int(row["confirmation_seconds"]), int(row["tolerance_seconds"]),
        )
        grouped.setdefault(key, []).append(row)

    output = []
    for (model, variant, duration, tolerance), rows in sorted(grouped.items()):
        tp = sum(int(r["scored_true_positive_boundaries"]) for r in rows)
        fp = sum(int(r["spurious_predicted_boundaries"]) for r in rows)
        fn = sum(int(r["missed_ground_truth_boundaries"]) for r in rows)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        n_offsets = [r for r in rows if r.get("mean_absolute_offset_seconds") is not None]
        offset_weight = sum(int(r["scored_true_positive_boundaries"]) for r in n_offsets)
        weighted_abs_offset = (
            sum(float(r["mean_absolute_offset_seconds"]) * int(r["scored_true_positive_boundaries"]) for r in n_offsets) / offset_weight
            if offset_weight else None
        )
        exact_pairs = sum(int(r.get("exact_transition_pair_matches") or 0) for r in rows)
        output.append({
            "model": model,
            "prediction_variant": variant,
            "confirmation_seconds": duration,
            "tolerance_seconds": tolerance,
            "resident_streams_included": len(rows),
            "pooled_true_positive": tp,
            "pooled_false_positive": fp,
            "pooled_false_negative": fn,
            "pooled_micro_precision": precision,
            "pooled_micro_recall": recall,
            "pooled_micro_f1": f1,
            "mean_stream_precision": mean(float(r["precision"]) for r in rows),
            "mean_stream_recall": mean(float(r["recall"]) for r in rows),
            "mean_stream_f1": mean(float(r["f1"]) for r in rows),
            "mean_absolute_offset_seconds_weighted_by_matched_events": weighted_abs_offset,
            "pooled_exact_transition_pair_matches": exact_pairs,
            "pooled_transition_pair_accuracy": exact_pairs / tp if tp else None,
            "sum_raw_ground_truth_boundaries": sum(int(r["raw_ground_truth_boundaries"]) for r in rows),
            "sum_raw_predicted_boundaries": sum(int(r["raw_predicted_boundaries"]) for r in rows),
        })
    return output


def build_integrity_checks(
    validation_rows: List[dict], selected_rows: List[dict], metric_rows: List[dict],
    count_rows: List[dict], match_rows: List[dict], training_rows: List[dict],
    classification_rows: List[dict], confirmation_durations: List[int], test_tolerances: List[int],
    expected_test_seconds: int,
) -> dict:
    expected_validation = 4 * 2 * len(confirmation_durations)
    expected_metrics = 4 * 2 * 2 * len(test_tolerances)
    expected_counts = 4 * 2 * 2
    expected_training = 4
    expected_classification = 4 * 2 * 2
    checks = {
        "validation_grid_row_count_is_complete": len(validation_rows) == expected_validation,
        "one_selected_parameter_per_model": len(selected_rows) == 2 and len({r["model"] for r in selected_rows}) == 2,
        "test_metric_row_count_is_complete": len(metric_rows) == expected_metrics,
        "test_event_count_row_count_is_complete": len(count_rows) == expected_counts,
        "training_summary_has_all_four_streams": len(training_rows) == expected_training,
        "test_timepoint_classification_row_count_is_complete": len(classification_rows) == expected_classification,
        "test_timepoint_classification_lengths_are_complete": all(int(r["classification"]["test_seconds"]) == expected_test_seconds for r in classification_rows),
        "timepoint_confusion_matrices_reconcile_with_test_seconds": all(
            sum(sum(int(v) for v in matrix_row) for matrix_row in r["classification"]["confusion_matrix"]["counts"]) == expected_test_seconds
            and sum(int(c["support_seconds"]) for c in r["classification"]["per_class_metrics"]) == expected_test_seconds
            for r in classification_rows
        ),
        "all_test_event_match_records_use_60_second_tolerance": all(int(r["tolerance_seconds"]) == 60 for r in match_rows),
    }

    # Reconcile the detailed event-status records against the 60-second metrics.
    metric_60 = {
        (r["house"], r["resident_stream"], r["model"], r["prediction_variant"]): r
        for r in metric_rows if int(r["tolerance_seconds"]) == 60
    }
    match_groups: Dict[Tuple[str, str, str, str], List[dict]] = {}
    for r in match_rows:
        key = (r["house"], r["resident_stream"], r["model"], r["prediction_variant"])
        match_groups.setdefault(key, []).append(r)

    reconciliation_ok = set(metric_60) == set(match_groups)
    reconciliation_errors = []
    for key, metric in metric_60.items():
        records = match_groups.get(key, [])
        status_counts: Dict[str, int] = {}
        for rec in records:
            status = str(rec["event_status"])
            status_counts[status] = status_counts.get(status, 0) + 1
        expected_statuses = {
            "matched": int(metric["scored_true_positive_boundaries"]),
            "missed_ground_truth": int(metric["missed_ground_truth_boundaries"]),
            "spurious_prediction": int(metric["spurious_predicted_boundaries"]),
            "censored_match_at_test_edge": int(metric["censored_matched_pairs"]),
            "censored_ground_truth_at_test_edge": int(metric["censored_ground_truth_events"]) - int(metric["censored_matched_pairs"]),
            "censored_prediction_at_test_edge": int(metric["censored_predicted_events"]) - int(metric["censored_matched_pairs"]),
        }
        for status, expected in expected_statuses.items():
            if status_counts.get(status, 0) != expected:
                reconciliation_ok = False
                reconciliation_errors.append({
                    "group": list(key), "status": status,
                    "expected": expected, "observed": status_counts.get(status, 0),
                })
    checks["60_second_event_match_records_reconcile_with_metrics"] = reconciliation_ok

    # Verify event counts against the raw event totals in the 60-second metrics.
    count_map = {
        (r["house"], r["resident_stream"], r["model"], r["prediction_variant"]): r
        for r in count_rows
    }
    counts_reconcile = set(metric_60) == set(count_map)
    for key, metric in metric_60.items():
        count = count_map.get(key)
        if count is None:
            counts_reconcile = False
            continue
        if int(count["ground_truth_annotated_label_boundaries"]) != int(metric["raw_ground_truth_boundaries"]):
            counts_reconcile = False
        if int(count["predicted_label_boundaries"]) != int(metric["raw_predicted_boundaries"]):
            counts_reconcile = False
    checks["test_event_counts_reconcile_with_boundary_metrics"] = counts_reconcile

    return {
        "checks": checks,
        "all_checks_passed": all(checks.values()),
        "row_counts": {
            "validation_grid": len(validation_rows),
            "selected_parameters": len(selected_rows),
            "test_boundary_metrics": len(metric_rows),
            "test_event_counts": len(count_rows),
            "test_matches_at_60_seconds": len(match_rows),
            "training_sample_summary": len(training_rows),
            "test_timepoint_classification": len(classification_rows),
        },
        "expected_row_counts": {
            "validation_grid": expected_validation,
            "selected_parameters": 2,
            "test_boundary_metrics": expected_metrics,
            "test_event_counts": expected_counts,
            "training_sample_summary": expected_training,
            "test_timepoint_classification": expected_classification,
        },
        "event_match_reconciliation_errors": reconciliation_errors,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Tune a causal prediction stability filter on ARAS validation days and evaluate it on test days."
    )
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
    parser.add_argument("--confirmation-seconds", type=int, nargs="+", default=[1, 2, 3, 5, 10, 20, 30, 45, 60, 90, 120])
    parser.add_argument("--validation-tolerance", type=int, default=60)
    parser.add_argument("--test-tolerances", type=int, nargs="+", default=[0, 1, 5, 30, 60, 300])
    args = parser.parse_args()

    if not args.data_root.exists():
        parser.error(f"Data directory does not exist: {args.data_root}")
    if not (1 <= args.train_end_day < args.validation_end_day < args.expected_days):
        parser.error("Require 1 <= train-end-day < validation-end-day < expected-days")
    if min(args.rows_per_day, args.max_samples_per_class_per_day, args.max_depth, args.min_samples_leaf) < 1:
        parser.error("Rows, sample cap, max depth and min leaf size must be positive")
    if not args.confirmation_seconds or any(x < 1 for x in args.confirmation_seconds):
        parser.error("Confirmation durations must be positive integers")
    args.confirmation_seconds = sorted(set(args.confirmation_seconds))
    if 1 not in args.confirmation_seconds:
        args.confirmation_seconds.insert(0, 1)
    if args.validation_tolerance < 0 or any(x < 0 for x in args.test_tolerances):
        parser.error("Event tolerances must be non-negative")
    args.test_tolerances = sorted(set(args.test_tolerances))
    # The consolidated report always carries a detailed event audit at 60 s.
    if 60 not in args.test_tolerances:
        args.test_tolerances.append(60)
        args.test_tolerances.sort()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    models_order = EXP08.MODELS
    residents = ("R1", "R2")
    houses = ("HouseA", "HouseB")
    val_seconds = (args.validation_end_day - args.train_end_day) * args.rows_per_day
    test_seconds = (args.expected_days - args.validation_end_day) * args.rows_per_day
    val_test_seconds = val_seconds + test_seconds

    # Hold labels and raw model predictions for validation+test, with a single
    # predicted/true state from the final training second to initialize events.
    streams: Dict[Tuple[str, str], dict] = {}
    training_summaries = []

    for house in houses:
        print(f"[{house}] Recreating Experiment 07/08 training pipeline...", flush=True)
        train_args = argparse.Namespace(
            rows_per_day=args.rows_per_day,
            train_end_day=args.train_end_day,
            max_samples_per_class_per_day=args.max_samples_per_class_per_day,
            seed=args.seed,
            max_depth=args.max_depth,
            min_samples_leaf=args.min_samples_leaf,
        )
        xcur, xtmp, train_labels, train_data = EXP08.collect_training_samples(
            args.data_root, house, train_args
        )
        fitted = EXP08.fit_models(xcur, xtmp, train_data, train_args)
        _, sample_summary = train_data
        for resident in residents:
            training_summaries.append({"house": house, "resident_stream": resident, **sample_summary[resident]})

        prev_true = {r: None for r in residents}
        prev_pred = {r: {m: None for m in models_order} for r in residents}
        label_parts = {r: [] for r in residents}
        pred_parts = {r: {m: [] for m in models_order} for r in residents}
        history = np.empty((0, EXP08.SENSOR_COUNT), dtype=np.uint8)

        # Replay all days to preserve exactly the same causal rolling-window
        # history as Experiment 08. Predictions are collected only on val/test.
        for day in range(1, args.expected_days + 1):
            path = EXP08.get_day_path(args.data_root, house, day)
            sensor, y1, y2 = EXP08.read_day(path, args.rows_per_day)
            x_current, x_temporal, history = EXP08.make_features(sensor, history)
            y_by_resident = {"R1": y1, "R2": y2}

            if day == args.train_end_day:
                for resident in residents:
                    prev_true[resident] = int(y_by_resident[resident][-1])
                    for model_name in models_order:
                        features = x_current[-1:, :] if model_name == models_order[0] else x_temporal[-1:, :]
                        prev_pred[resident][model_name] = int(
                            fitted[resident][model_name].predict(features)[0]
                        )

            elif day > args.train_end_day:
                pred_by_resident = {
                    "R1": {
                        models_order[0]: fitted["R1"][models_order[0]].predict(x_current).astype(np.int16, copy=False),
                        models_order[1]: fitted["R1"][models_order[1]].predict(x_temporal).astype(np.int16, copy=False),
                    },
                    "R2": {
                        models_order[0]: fitted["R2"][models_order[0]].predict(x_current).astype(np.int16, copy=False),
                        models_order[1]: fitted["R2"][models_order[1]].predict(x_temporal).astype(np.int16, copy=False),
                    },
                }
                for resident in residents:
                    label_parts[resident].append(y_by_resident[resident].astype(np.int16, copy=False))
                    for model_name in models_order:
                        pred_parts[resident][model_name].append(pred_by_resident[resident][model_name])

        for resident in residents:
            if prev_true[resident] is None or any(prev_pred[resident][m] is None for m in models_order):
                raise RuntimeError(f"{house}/{resident}: failed to initialize previous state")
            labels = np.concatenate(label_parts[resident]).astype(np.int16, copy=False)
            if labels.size != val_test_seconds:
                raise RuntimeError(f"{house}/{resident}: expected {val_test_seconds} val/test labels, got {labels.size}")
            raw_predictions = {
                m: np.concatenate(pred_parts[resident][m]).astype(np.int16, copy=False)
                for m in models_order
            }
            for model_name, pred in raw_predictions.items():
                if pred.size != val_test_seconds:
                    raise RuntimeError(f"{house}/{resident}/{model_name}: wrong prediction length")
            streams[(house, resident)] = {
                "previous_true": int(prev_true[resident]),
                "previous_pred": {m: int(prev_pred[resident][m]) for m in models_order},
                "labels": labels,
                "raw_predictions": raw_predictions,
                "training_labels": sorted(int(x) for x in train_labels[resident]),
            }
        del xcur, xtmp, train_labels, train_data, fitted
        print(f"[{house}] Validation and test predictions ready.", flush=True)

    # Validation grid: score all candidate filters on days 19-24 only.
    validation_rows: List[dict] = []
    validation_scores: Dict[Tuple[str, int], List[float]] = {}
    for house in houses:
        for resident in residents:
            stream = streams[(house, resident)]
            gt_all, _ = EXP08.events_from_sequence(stream["labels"], stream["previous_true"], 0)
            gt_val = events_in_interval(gt_all, 0, val_seconds)
            for model_name in models_order:
                raw = stream["raw_predictions"][model_name]
                initial = stream["previous_pred"][model_name]
                for duration in args.confirmation_seconds:
                    filtered = causal_debounce(raw, initial, duration)
                    pred_all, _ = EXP08.events_from_sequence(filtered, initial, 0)
                    pred_val = events_in_interval(pred_all, 0, val_seconds)
                    metric, _ = EXP08.evaluate_tolerance(
                        gt_val, pred_val, args.validation_tolerance, val_seconds
                    )
                    validation_rows.append({
                        "house": house,
                        "resident_stream": resident,
                        "model": model_name,
                        "confirmation_seconds": duration,
                        "validation_tolerance_seconds": args.validation_tolerance,
                        "validation_reference_events": len(gt_val),
                        "validation_predicted_events": len(pred_val),
                        "true_positive": metric["scored_true_positive_boundaries"],
                        "false_positive": metric["spurious_predicted_boundaries"],
                        "false_negative": metric["missed_ground_truth_boundaries"],
                        "precision": metric["precision"],
                        "recall": metric["recall"],
                        "event_f1": metric["f1"],
                        "mean_absolute_offset_seconds": metric["mean_absolute_offset_seconds"],
                        "transition_pair_accuracy": metric["transition_pair_accuracy_among_scored_matches"],
                    })
                    validation_scores.setdefault((model_name, duration), []).append(float(metric["f1"]))

    selected: Dict[str, int] = {}
    selected_rows = []
    for model_name in models_order:
        candidates = []
        for duration in args.confirmation_seconds:
            scores = validation_scores[(model_name, duration)]
            macro_f1 = float(mean(scores)) if scores else 0.0
            candidates.append((macro_f1, duration, scores))
        # Highest mean F1 across the four resident streams; ties prefer less delay.
        best_f1, best_duration, scores = sorted(candidates, key=lambda z: (-z[0], z[1]))[0]
        selected[model_name] = int(best_duration)
        selected_rows.append({
            "model": model_name,
            "selected_confirmation_seconds": int(best_duration),
            "validation_mean_stream_f1": best_f1,
            "validation_f1_HouseA_R1": validation_scores[(model_name, best_duration)][0],
            "validation_f1_HouseA_R2": validation_scores[(model_name, best_duration)][1],
            "validation_f1_HouseB_R1": validation_scores[(model_name, best_duration)][2],
            "validation_f1_HouseB_R2": validation_scores[(model_name, best_duration)][3],
            "selected_at_grid_upper_bound": int(best_duration) == max(args.confirmation_seconds),
            "selection_rule": "Maximize mean of the four resident-stream event F1 scores at the validation tolerance; ties choose the shorter duration.",
        })

    # Untouched test evaluation: compare raw outputs with the validation-selected
    # causal filter. A single selected duration per model is fixed for all streams.
    test_metric_rows: List[dict] = []
    test_count_rows: List[dict] = []
    match_rows_60: List[dict] = []
    test_timepoint_classification_rows: List[dict] = []
    for house in houses:
        for resident in residents:
            stream = streams[(house, resident)]
            gt_all, _ = EXP08.events_from_sequence(stream["labels"], stream["previous_true"], 0)
            gt_test = events_in_interval(gt_all, val_seconds, val_test_seconds, rebase=val_seconds)
            for model_name in models_order:
                raw = stream["raw_predictions"][model_name]
                initial = stream["previous_pred"][model_name]
                chosen_duration = selected[model_name]
                filtered = causal_debounce(raw, initial, chosen_duration)
                if chosen_duration == 1 and not np.array_equal(filtered, raw):
                    raise RuntimeError("Selected d=1 filter does not reproduce raw predictions")

                variants = [("raw_unfiltered", raw, 1), ("causal_debounce_selected", filtered, chosen_duration)]
                y_test = stream["labels"][val_seconds:val_test_seconds]
                for variant_name, prediction_sequence, duration in variants:
                    yhat_test = prediction_sequence[val_seconds:val_test_seconds]
                    class_summary = timepoint_classification_summary(
                        y_test, yhat_test, stream["training_labels"]
                    )
                    test_timepoint_classification_rows.append({
                        "house": house,
                        "resident_stream": resident,
                        "model": model_name,
                        "prediction_variant": variant_name,
                        "confirmation_seconds": duration,
                        "classification": class_summary,
                    })

                for variant_name, prediction_sequence, duration in variants:
                    pred_all, _ = EXP08.events_from_sequence(prediction_sequence, initial, 0)
                    pred_test = events_in_interval(pred_all, val_seconds, val_test_seconds, rebase=val_seconds)
                    ratio = len(pred_test) / len(gt_test) if gt_test else None
                    test_count_rows.append({
                        "house": house,
                        "resident_stream": resident,
                        "model": model_name,
                        "prediction_variant": variant_name,
                        "confirmation_seconds": duration,
                        "test_days": f"{args.validation_end_day + 1}-{args.expected_days}",
                        "test_seconds": test_seconds,
                        "ground_truth_annotated_label_boundaries": len(gt_test),
                        "predicted_label_boundaries": len(pred_test),
                        "predicted_to_reference_event_count_ratio": ratio,
                    })
                    for tolerance in args.test_tolerances:
                        metric, event_rows = EXP08.evaluate_tolerance(
                            gt_test, pred_test, tolerance, test_seconds
                        )
                        test_metric_rows.append({
                            "house": house,
                            "resident_stream": resident,
                            "model": model_name,
                            "prediction_variant": variant_name,
                            "confirmation_seconds": duration,
                            **metric,
                        })
                        if tolerance == 60:
                            for event in event_rows:
                                match_rows_60.append({
                                    "house": house,
                                    "resident_stream": resident,
                                    "model": model_name,
                                    "prediction_variant": variant_name,
                                    "confirmation_seconds": duration,
                                    "tolerance_seconds": tolerance,
                                    **event,
                                })

    # Build a single, self-contained JSON report. All analysis tables are
    # embedded as arrays of records so the user needs to upload only one file.
    integrity = build_integrity_checks(
        validation_rows, selected_rows, test_metric_rows, test_count_rows,
        match_rows_60, training_summaries, test_timepoint_classification_rows,
        args.confirmation_seconds, args.test_tolerances, test_seconds,
    )

    report = {
        "schema_version": "1.0",
        "experiment": "10_aras_expanded_debounce_and_classification_tradeoff",
        "report_file": "aras10_complete_analysis.json",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "Expand validation tuning beyond the previous 30-second grid limit and quantify the time-point classification trade-off of the selected causal debounce filter on the untouched test partition.",
        "dataset_and_split": {
            "houses": list(houses),
            "resident_streams": list(residents),
            "residents_modelled_separately": True,
            "rows_per_day": args.rows_per_day,
            "expected_days_per_house": args.expected_days,
            "training_days": [1, args.train_end_day],
            "validation_days_for_parameter_selection": [args.train_end_day + 1, args.validation_end_day],
            "test_days": [args.validation_end_day + 1, args.expected_days],
            "test_seconds_per_stream": test_seconds,
            "sensor_channels": EXP08.SENSOR_COUNT,
        },
        "input_data_validation": {
            "expected_daily_files": len(houses) * args.expected_days,
            "daily_files_successfully_read_in_full_prediction_replay": len(houses) * args.expected_days,
            "rows_per_day_required": args.rows_per_day,
            "sensor_channels_per_record": EXP08.SENSOR_COUNT,
            "expected_columns_per_record": EXP08.EXPECTED_COLUMNS,
            "parse_or_validation_error": False,
            "note": "The script terminates with an error if a required file is missing, a row has the wrong number of columns, or a sensor value is non-binary.",
        },
        "model_and_training_configuration": {
            "models": list(models_order),
            "training_sampler": {
                "method": "Same deterministic per-class/per-day sample selection used by Experiment 07/08.",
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
            "temporal_sensor_features": {
                "definition": "20 current sensor states plus per-channel ON fractions over trailing 5, 30, and 60 second windows.",
                "uses_future_sensor_values": False,
            },
        },
        "filter_configuration": {
            "definition": "A predicted label change is accepted only after the candidate label persists for d consecutive predictions. Output changes at the d-th confirming second; no retrospective backdating is applied.",
            "confirmation_durations_tested_seconds": args.confirmation_seconds,
            "duration_1_reproduces_raw_predictions": True,
            "causal": True,
            "selection_at_upper_bound_warning": "If a model selects the largest tested duration, the optimum remains unbracketed and the validation grid should be extended before treating the duration as optimal.",
        },
        "parameter_selection": {
            "validation_matching_tolerance_seconds": args.validation_tolerance,
            "scope": "One global confirmation duration per model, selected across all four validation resident streams.",
            "objective": "Maximize the unweighted mean of the four resident-stream event F1 values.",
            "tie_break": "Choose the shorter duration.",
            "test_data_used_for_selection": False,
            "selected_parameters": selected_rows,
            "validation_grid_by_stream_and_duration": validation_rows,
        },
        "test_evaluation": {
            "prediction_variants": ["raw_unfiltered", "causal_debounce_selected"],
            "matching_tolerances_seconds": args.test_tolerances,
            "matching_method": "One-to-one chronological greedy matching with a tolerance-sized guard band at each test-partition edge.",
            "boundary_metrics_by_stream": test_metric_rows,
            "aggregated_metrics_by_model_variant_and_tolerance": aggregate_test_metrics(test_metric_rows),
            "event_counts_by_stream": test_count_rows,
            "detailed_event_matches_at_60_seconds": match_rows_60,
            "timepoint_classification_by_stream_before_and_after_filter": test_timepoint_classification_rows,
        },
        "training_sample_summary": training_summaries,
        "integrity_audit": integrity,
        "interpretation_and_limitations": [
            "Reference events are changes in ARAS resident-reported annotated activity labels, not independently verified physical activity boundaries.",
            "A timing match does not necessarily identify the correct activity transition; exact from/to code-pair agreement is reported separately.",
            "The validation partitions alone determine the filter duration. Test partitions are used only for final evaluation.",
            "Time-point macro-F1 is averaged over activity codes present in the test reference for that resident stream; unseen test codes are included with zero F1.",
            "The selected stable-label confirmation filter may improve event metrics while delaying or changing per-second activity classification; both outcomes are reported.",
            "R1 and R2 denote resident-stream positions within each household; no cross-house identity matching is implied.",
            "The four resident streams come from only two households. Stream-level and pooled results should not be interpreted as population-level estimates across homes.",
        ],
        "runtime_seconds": round(time.time() - started, 2),
    }

    report = json_safe(report)
    report_path = args.output_dir / "aras10_complete_analysis.json"
    with report_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")

    print("Experiment 10 completed.")
    print(f"Selected confirmation durations: {selected}")
    for row in selected_rows:
        if row["selected_at_grid_upper_bound"]:
            print(f"WARNING: {row['model']} selected the maximum tested duration; validation optimum is not bracketed.")
    print(f"All report integrity checks passed: {integrity['all_checks_passed']}")
    print(f"Single analysis report: {report_path}")
    print(f"Elapsed seconds: {report['runtime_seconds']}")

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2)
