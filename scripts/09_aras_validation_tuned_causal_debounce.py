#!/usr/bin/env python3
"""Experiment 09: validation-tuned causal stability filter for ARAS predictions.

Reuses Experiment 08's exact data parser, feature construction, training sampler,
and decision-tree fitting functions. A causal debounce filter changes the
reported predicted activity only after a new predicted label has persisted for
at least d consecutive seconds. The switch is emitted at confirmation time;
there is no retrospective backdating and no future observation is used.

A single confirmation duration is selected per model by maximizing mean
resident-stream event F1 on the validation partitions (days 19-24), using a
60-second one-to-one matching tolerance. Ties prefer the shorter duration.
The selected duration is then fixed and evaluated on test days 25-30.
"""
from __future__ import annotations

import argparse
import csv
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
    parser.add_argument("--confirmation-seconds", type=int, nargs="+", default=[1, 2, 3, 5, 10, 20, 30])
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
            "selection_rule": "Maximize mean of the four resident-stream event F1 scores at the validation tolerance; ties choose the shorter duration.",
        })

    # Untouched test evaluation: compare raw outputs with the validation-selected
    # causal filter. A single selected duration per model is fixed for all streams.
    test_metric_rows: List[dict] = []
    test_count_rows: List[dict] = []
    match_rows_60: List[dict] = []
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

    write_csv(args.output_dir / "aras09_validation_debounce_grid.csv", validation_rows)
    write_csv(args.output_dir / "aras09_selected_debounce_parameters.csv", selected_rows)
    write_csv(args.output_dir / "aras09_test_boundary_metrics.csv", test_metric_rows)
    write_csv(args.output_dir / "aras09_test_event_counts.csv", test_count_rows)
    write_csv(args.output_dir / "aras09_test_matches_60s.csv", match_rows_60)
    write_csv(args.output_dir / "aras09_training_sample_summary.csv", training_summaries)

    summary = {
        "experiment": "09_aras_validation_tuned_causal_debounce",
        "companion_script": "08_aras_transition_event_evaluation.py",
        "purpose": "Test whether a causal stable-label confirmation filter reduces false predicted boundaries without using future sensor values or test labels for parameter selection.",
        "houses": list(houses),
        "residents_modelled_separately": True,
        "training_days": [1, args.train_end_day],
        "validation_days_for_filter_selection": [args.train_end_day + 1, args.validation_end_day],
        "test_days": [args.validation_end_day + 1, args.expected_days],
        "training_pipeline": {
            "same_as_experiment_08": True,
            "max_samples_per_class_per_day": args.max_samples_per_class_per_day,
            "seed": args.seed,
            "max_depth": args.max_depth,
            "min_samples_leaf": args.min_samples_leaf,
        },
        "causal_filter": {
            "definition": "A predicted label change is accepted only after that new label persists for d consecutive predictions. The output changes at the d-th confirming second; it is not backdated to the start of the candidate run.",
            "confirmation_durations_tested_seconds": args.confirmation_seconds,
            "d_equals_1": "Exactly reproduces the unfiltered predicted label sequence.",
            "future_information_used": False,
        },
        "selection": {
            "validation_matching_tolerance_seconds": args.validation_tolerance,
            "scope": "One global duration per model, selected across the four validation resident streams from both houses.",
            "objective": "Maximize the unweighted mean of the four stream-level event F1 scores.",
            "tie_break": "Choose the shorter duration.",
            "selected_parameters": selected,
            "test_data_used_for_selection": False,
        },
        "test_matching_tolerances_seconds": args.test_tolerances,
        "event_definition_warning": "Reference events are changes in ARAS resident-reported annotated labels, not independently verified physical activity boundaries.",
        "matching_method": "Same one-to-one chronological greedy event matching and edge-censoring implementation as Experiment 08.",
        "test_variants": ["raw_unfiltered", "causal_debounce_selected"],
        "training_sample_summary": training_summaries,
        "elapsed_seconds": round(time.time() - started, 2),
        "output_files": [
            "aras09_validation_debounce_grid.csv",
            "aras09_selected_debounce_parameters.csv",
            "aras09_test_boundary_metrics.csv",
            "aras09_test_event_counts.csv",
            "aras09_test_matches_60s.csv",
            "aras09_training_sample_summary.csv",
            "aras09_validation_summary.json",
            "README_09.txt",
        ],
    }
    with (args.output_dir / "aras09_validation_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    readme = f"""EXPERIMENT 09 — VALIDATION-TUNED CAUSAL DEBOUNCE FILTER

Purpose
-------
Experiment 08 showed that the raw sensor classifiers produce many more predicted label boundaries than ARAS annotated-label boundaries. Experiment 09 tests a causal stable-label confirmation filter to reduce short-lived prediction changes.

Critical reference-label limitation
-----------------------------------
ARAS activity codes are resident-reported annotations held forward between reports. Their changes are not independently verified physical activity boundaries. The experiment therefore evaluates detection of annotated-label transitions only.

Models and split
----------------
This script imports 08_aras_transition_event_evaluation.py from the same scripts folder and reuses its parser, causal features, deterministic training sampler, and decision-tree fitting implementation.
Training: days 1-{args.train_end_day}.
Validation for filter selection: days {args.train_end_day + 1}-{args.validation_end_day}.
Test: days {args.validation_end_day + 1}-{args.expected_days}.
R1 and R2 are trained separately within each house.

Causal stable-label confirmation filter
---------------------------------------
When the raw classifier changes from the current stable label to a new label, the filter waits until that candidate label has appeared for d consecutive seconds. If confirmed, the output changes at the d-th observation. Shorter candidate runs are ignored. The output is NOT backdated to the beginning of the candidate run. The filter uses only current and prior predictions; it does not use future values.
A duration of 1 second reproduces the unfiltered sequence exactly.

Parameter selection
-------------------
Candidate durations: {args.confirmation_seconds}
The script selects ONE duration per model using validation days only. It maximizes the unweighted mean of the four resident-stream event F1 scores at {args.validation_tolerance}-second matching tolerance. Ties are resolved in favor of the shorter duration. The selected duration is then fixed for all streams of that model and evaluated on test days. Test results are not used to select the filter.

Event evaluation
----------------
The same chronological one-to-one event matching and edge-censoring implementation from Experiment 08 is reused. Test metrics are reported at tolerances {args.test_tolerances}. The 60-second match file reports matched, missed, spurious, and edge-censored events, with the from/to activity-code comparison.

Outputs
-------
aras09_validation_debounce_grid.csv       All candidate filter validation results by stream.
aras09_selected_debounce_parameters.csv   One validation-selected duration per model.
aras09_test_boundary_metrics.csv          Raw and selected-filter test event metrics.
aras09_test_event_counts.csv              Raw and selected-filter transition counts.
aras09_test_matches_60s.csv                Event-level 60-second matches for audit.
aras09_training_sample_summary.csv        Actual/sampled training observations.
aras09_validation_summary.json             Configuration and selected parameters.
README_09.txt                               This documentation.

Run from the project root (Windows PowerShell)
-----------------------------------------------
py -3.11 .\\scripts\\09_aras_validation_tuned_causal_debounce.py --data-root ".\\datasets\\ARAS" --output-dir ".\\results\\09_aras_validation_tuned_causal_debounce"

Dependencies
------------
py -3.11 -m pip install numpy scikit-learn

Keep 08_aras_transition_event_evaluation.py in the same scripts folder. The ZIP package includes both scripts.
"""
    (args.output_dir / "README_09.txt").write_text(readme, encoding="utf-8")

    print("Experiment 09 completed.")
    print(f"Selected confirmation durations: {selected}")
    print(f"Outputs: {args.output_dir}")
    print(f"Elapsed seconds: {summary['elapsed_seconds']}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2)
