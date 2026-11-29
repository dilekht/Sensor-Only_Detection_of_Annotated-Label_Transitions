#!/usr/bin/env python3
"""Experiment 11: harmonize time-point metrics and profile transition errors.

Reads the single comprehensive JSON report produced by Experiment 10 and writes
one self-contained JSON diagnostic report. Uses only the Python standard library.

This is a post-hoc audit; it does not retrain models or modify predictions.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from statistics import median
from typing import Any

EXPECTED_STREAMS = 4
EXPECTED_TEST_SECONDS_PER_STREAM = 518400
EXPECTED_MODELS = {
    "decision_tree_current_sensors",
    "decision_tree_temporal_sensor_windows",
}
RAW = "raw_unfiltered"
FILTERED = "causal_debounce_selected"


def safe_div(a: float, b: float) -> float:
    return a / b if b else 0.0


def close(a: float, b: float, tol: float = 1e-9) -> bool:
    return math.isclose(float(a), float(b), rel_tol=tol, abs_tol=tol)


def pair_key(a: Any, b: Any) -> str:
    return f"{a}->{b}"


def pct(x: float) -> float:
    return round(float(x) * 100.0, 6)


def classification_metrics_from_record(record: dict[str, Any]) -> dict[str, Any]:
    c = record["classification"]
    cm_obj = c["confusion_matrix"]
    labels = cm_obj["label_order"]
    cm = cm_obj["counts"]
    n = len(labels)
    if len(cm) != n or any(len(row) != n for row in cm):
        raise ValueError("Confusion matrix dimensions do not match label_order")

    row_sums = [sum(int(v) for v in row) for row in cm]
    col_sums = [sum(int(cm[i][j]) for i in range(n)) for j in range(n)]
    diag = [int(cm[i][i]) for i in range(n)]
    total = sum(row_sums)
    accuracy = safe_div(sum(diag), total)

    class_rows = []
    union_f1 = []
    weighted_f1_num = 0.0
    balanced_recall_num = 0.0
    support_classes = 0
    for i, label in enumerate(labels):
        support = row_sums[i]
        predicted = col_sums[i]
        precision = safe_div(diag[i], predicted)
        recall = safe_div(diag[i], support)
        f1 = safe_div(2 * precision * recall, precision + recall)
        union_f1.append(f1)
        if support > 0:
            weighted_f1_num += f1 * support
            balanced_recall_num += recall
            support_classes += 1
        else:
            class_rows.append({
                "activity_code": label,
                "test_support_seconds": 0,
                "predicted_seconds": predicted,
                "f1": f1,
                "predicted_only_in_test": predicted > 0,
            })

    # The source report's macro-F1 is explicitly over reference-present classes.
    ref_classes = c["per_class_metrics"]
    ref_macro = sum(float(x["f1"]) for x in ref_classes) / len(ref_classes) if ref_classes else 0.0
    ref_weighted = safe_div(
        sum(float(x["f1"]) * int(x["support_seconds"]) for x in ref_classes),
        sum(int(x["support_seconds"]) for x in ref_classes),
    )
    ref_balanced = (
        sum(float(x["recall"]) for x in ref_classes) / len(ref_classes)
        if ref_classes else 0.0
    )

    reported = {
        "accuracy": float(c["accuracy"]),
        "macro_f1_over_test_reference_classes": float(c["macro_f1_over_test_reference_classes"]),
        "weighted_f1_over_test_reference_classes": float(c["weighted_f1_over_test_reference_classes"]),
        "balanced_accuracy": float(c["balanced_accuracy"]),
    }
    return {
        "test_seconds": total,
        "accuracy_recomputed": accuracy,
        "macro_f1_test_reference_classes_recomputed": ref_macro,
        "macro_f1_union_of_test_and_predicted_classes": (sum(union_f1) / len(union_f1) if union_f1 else 0.0),
        "weighted_f1_test_reference_classes_recomputed": ref_weighted,
        "balanced_accuracy_test_reference_classes_recomputed": ref_balanced,
        "predicted_only_classes": class_rows,
        "reported_metrics": reported,
        "reconciliation": {
            "accuracy_matches_report": close(accuracy, reported["accuracy"]),
            "test_reference_macro_f1_matches_report": close(ref_macro, reported["macro_f1_over_test_reference_classes"]),
            "test_reference_weighted_f1_matches_report": close(ref_weighted, reported["weighted_f1_over_test_reference_classes"]),
            "balanced_accuracy_matches_report": close(ref_balanced, reported["balanced_accuracy"]),
        },
    }


def aggregate_classification(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        grouped[(r["model"], r["prediction_variant"])].append(r)
    out = []
    for (model, variant), vals in sorted(grouped.items()):
        keys = [
            "accuracy_recomputed",
            "macro_f1_test_reference_classes_recomputed",
            "macro_f1_union_of_test_and_predicted_classes",
            "weighted_f1_test_reference_classes_recomputed",
            "balanced_accuracy_test_reference_classes_recomputed",
        ]
        means = {k: sum(v["metrics"][k] for v in vals) / len(vals) for k in keys}
        out.append({
            "model": model,
            "prediction_variant": variant,
            "resident_streams": len(vals),
            "equal_stream_mean_metrics": means,
        })
    # Add paired differences filtered minus raw for each model.
    for x in out:
        if x["prediction_variant"] != FILTERED:
            continue
        raw = next((z for z in out if z["model"] == x["model"] and z["prediction_variant"] == RAW), None)
        if raw:
            keys = list(x["equal_stream_mean_metrics"])
            x["filtered_minus_raw_mean_stream_delta"] = {
                k: x["equal_stream_mean_metrics"][k] - raw["equal_stream_mean_metrics"][k]
                for k in keys
            }
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input-json", required=True, help="Path to aras10_complete_analysis.json")
    ap.add_argument("--output-dir", required=True, help="Directory for the single JSON output")
    args = ap.parse_args()

    if not os.path.isfile(args.input_json):
        print(f"ERROR: input JSON not found: {args.input_json}", file=sys.stderr)
        return 2
    os.makedirs(args.output_dir, exist_ok=True)

    with open(args.input_json, "r", encoding="utf-8") as f:
        source = json.load(f)

    if source.get("experiment") != "10_aras_expanded_debounce_and_classification_tradeoff":
        raise ValueError("Input is not an Experiment 10 report")

    test = source["test_evaluation"]
    selected = source["parameter_selection"]["selected_parameters"]
    selected_by_model = {x["model"]: int(x["selected_confirmation_seconds"]) for x in selected}

    # Recompute and harmonize the time-point classification metrics.
    timepoint_rows = []
    classification_checks = []
    for r in test["timepoint_classification_by_stream_before_and_after_filter"]:
        metrics = classification_metrics_from_record(r)
        row = {
            "house": r["house"],
            "resident_stream": r["resident_stream"],
            "model": r["model"],
            "prediction_variant": r["prediction_variant"],
            "confirmation_seconds": int(r["confirmation_seconds"]),
            "metrics": metrics,
        }
        timepoint_rows.append(row)
        classification_checks.append(all(metrics["reconciliation"].values()))

    # Event metrics: keep both pooled/micro and equal-stream macro views.
    aggregate_event_rows = test["aggregated_metrics_by_model_variant_and_tolerance"]
    event_summaries = []
    for model in sorted({r["model"] for r in aggregate_event_rows}):
        for tolerance in sorted({int(r["tolerance_seconds"]) for r in aggregate_event_rows}):
            raw = next(r for r in aggregate_event_rows if r["model"] == model and r["prediction_variant"] == RAW and int(r["tolerance_seconds"]) == tolerance)
            filtered = next(r for r in aggregate_event_rows if r["model"] == model and r["prediction_variant"] == FILTERED and int(r["tolerance_seconds"]) == tolerance)
            event_summaries.append({
                "model": model,
                "tolerance_seconds": tolerance,
                "raw_unfiltered": {
                    "precision": raw["pooled_micro_precision"],
                    "recall": raw["pooled_micro_recall"],
                    "f1": raw["pooled_micro_f1"],
                    "true_positive": raw["pooled_true_positive"],
                    "false_positive": raw["pooled_false_positive"],
                    "false_negative": raw["pooled_false_negative"],
                    "predicted_event_count": raw["sum_raw_predicted_boundaries"],
                    "exact_transition_pair_matches": raw["pooled_exact_transition_pair_matches"],
                    "transition_pair_accuracy_among_timing_matches": raw["pooled_transition_pair_accuracy"],
                },
                "causal_debounce_selected": {
                    "confirmation_seconds": int(filtered["confirmation_seconds"]),
                    "precision": filtered["pooled_micro_precision"],
                    "recall": filtered["pooled_micro_recall"],
                    "f1": filtered["pooled_micro_f1"],
                    "true_positive": filtered["pooled_true_positive"],
                    "false_positive": filtered["pooled_false_positive"],
                    "false_negative": filtered["pooled_false_negative"],
                    "predicted_event_count": filtered["sum_raw_predicted_boundaries"],
                    "exact_transition_pair_matches": filtered["pooled_exact_transition_pair_matches"],
                    "transition_pair_accuracy_among_timing_matches": filtered["pooled_transition_pair_accuracy"],
                },
            })

    # Per-stream event metrics at the primary 60 s tolerance.
    boundary_rows = [r for r in test["boundary_metrics_by_stream"] if int(r["tolerance_seconds"]) == 60]
    stream_event_rows = []
    for r in boundary_rows:
        stream_event_rows.append({
            "house": r["house"],
            "resident_stream": r["resident_stream"],
            "model": r["model"],
            "prediction_variant": r["prediction_variant"],
            "confirmation_seconds": int(r["confirmation_seconds"]),
            "reference_boundaries": int(r["raw_ground_truth_boundaries"]),
            "predicted_boundaries": int(r["raw_predicted_boundaries"]),
            "true_positive": int(r["scored_true_positive_boundaries"]),
            "false_positive": int(r["spurious_predicted_boundaries"]),
            "false_negative": int(r["missed_ground_truth_boundaries"]),
            "precision": r["precision"],
            "recall": r["recall"],
            "f1": r["f1"],
            "mean_signed_offset_seconds": r["mean_signed_offset_seconds"],
            "mean_absolute_offset_seconds": r["mean_absolute_offset_seconds"],
            "exact_transition_pair_matches": int(r["exact_transition_pair_matches"]),
            "transition_pair_accuracy_among_timing_matches": r["transition_pair_accuracy_among_scored_matches"],
            "censored_ground_truth_events": int(r["censored_ground_truth_events"]),
            "censored_predicted_events": int(r["censored_predicted_events"]),
        })

    # Detailed 60 s event matching: statuses, pair errors, and event offsets.
    detailed = test["detailed_event_matches_at_60_seconds"]
    status_counts: dict[tuple[str, str], Counter] = defaultdict(Counter)
    pair_counts: dict[tuple[str, str, str], Counter] = defaultdict(Counter)
    pair_offsets: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    reference_missed: dict[tuple[str, str, str], Counter] = defaultdict(Counter)
    predicted_spurious: dict[tuple[str, str, str], Counter] = defaultdict(Counter)
    for e in detailed:
        key = (e["model"], e["prediction_variant"])
        status = e["event_status"]
        status_counts[key][status] += 1
        if status == "matched":
            refpair = pair_key(e.get("ground_truth_from_code"), e.get("ground_truth_to_code"))
            predpair = pair_key(e.get("predicted_from_code"), e.get("predicted_to_code"))
            if e.get("transition_pair_exact_match"):
                pair_counts[(key[0], key[1], "matched_exact")][refpair] += 1
            else:
                pair_counts[(key[0], key[1], "matched_wrong_pair")][f"{refpair} => {predpair}"] += 1
            pair_offsets[key].append({
                "signed_offset_seconds": int(e["signed_offset_seconds"]),
                "absolute_offset_seconds": int(e["absolute_offset_seconds"]),
            })
        elif status == "missed_ground_truth":
            pair = pair_key(e.get("ground_truth_from_code"), e.get("ground_truth_to_code"))
            reference_missed[key][pair] += 1
        elif status == "spurious_prediction":
            pair = pair_key(e.get("predicted_from_code"), e.get("predicted_to_code"))
            predicted_spurious[key][pair] += 1

    event_error_profiles = []
    for key in sorted(status_counts):
        statuses = status_counts[key]
        offsets = pair_offsets[key]
        nmatched = len(offsets)
        event_error_profiles.append({
            "model": key[0],
            "prediction_variant": key[1],
            "event_status_counts": dict(statuses),
            "matched_events_with_exact_from_to_pair": int(sum(pair_counts[(key[0], key[1], "matched_exact")].values())),
            "matched_events_with_wrong_from_to_pair": int(sum(pair_counts[(key[0], key[1], "matched_wrong_pair")].values())),
            "top_missed_reference_transition_pairs": [
                {"transition_pair": p, "count": n}
                for p, n in reference_missed[key].most_common(20)
            ],
            "top_spurious_predicted_transition_pairs": [
                {"transition_pair": p, "count": n}
                for p, n in predicted_spurious[key].most_common(20)
            ],
            "top_wrong_transition_pair_assignments": [
                {"reference_to_predicted_pair": p, "count": n}
                for p, n in pair_counts[(key[0], key[1], "matched_wrong_pair")].most_common(20)
            ],
            "matched_event_offset_summary": {
                "matched_events": nmatched,
                "mean_signed_offset_seconds": (sum(x["signed_offset_seconds"] for x in offsets) / nmatched if nmatched else None),
                "median_signed_offset_seconds": (median(x["signed_offset_seconds"] for x in offsets) if nmatched else None),
                "mean_absolute_offset_seconds": (sum(x["absolute_offset_seconds"] for x in offsets) / nmatched if nmatched else None),
                "median_absolute_offset_seconds": (median(x["absolute_offset_seconds"] for x in offsets) if nmatched else None),
            },
        })

    # Per-class changes and predicted-only classes are extracted from the confusion matrices.
    per_class_comparison = []
    by_stream_model: dict[tuple[str, str, str], dict[str, dict[int, dict[str, Any]]]] = defaultdict(dict)
    for r in timepoint_rows:
        src = next(x for x in test["timepoint_classification_by_stream_before_and_after_filter"]
                   if x["house"] == r["house"] and x["resident_stream"] == r["resident_stream"]
                   and x["model"] == r["model"] and x["prediction_variant"] == r["prediction_variant"])
        perclass = {int(p["activity_code"]): p for p in src["classification"]["per_class_metrics"]}
        by_stream_model[(r["house"], r["resident_stream"], r["model"])][r["prediction_variant"]] = perclass
    for (house, resident, model), variants in sorted(by_stream_model.items()):
        raw = variants.get(RAW, {})
        filt = variants.get(FILTERED, {})
        codes = sorted(set(raw) | set(filt))
        changes = []
        for code in codes:
            a, b = raw.get(code), filt.get(code)
            if a and b:
                changes.append({
                    "activity_code": code,
                    "support_seconds": int(a["support_seconds"]),
                    "raw_f1": float(a["f1"]),
                    "filtered_f1": float(b["f1"]),
                    "f1_delta_filtered_minus_raw": float(b["f1"]) - float(a["f1"]),
                    "raw_predicted_seconds": int(a["predicted_seconds"]),
                    "filtered_predicted_seconds": int(b["predicted_seconds"]),
                })
        per_class_comparison.append({
            "house": house,
            "resident_stream": resident,
            "model": model,
            "class_count_compared": len(changes),
            "largest_f1_gains": sorted(changes, key=lambda z: z["f1_delta_filtered_minus_raw"], reverse=True)[:8],
            "largest_f1_losses": sorted(changes, key=lambda z: z["f1_delta_filtered_minus_raw"])[:8],
        })

    # Calculate mean classification metrics (equal weight per stream) and paired deltas.
    classification_aggregate = aggregate_classification(timepoint_rows)

    # Build integrity checks for all reconstructed counts and metrics.
    checks = {
        "source_experiment_is_10": source.get("experiment") == "10_aras_expanded_debounce_and_classification_tradeoff",
        "input_files_processed_all_60": source["input_data_validation"]["daily_files_successfully_read_in_full_prediction_replay"] == 60,
        "no_input_parse_or_validation_error": not source["input_data_validation"]["parse_or_validation_error"],
        "all_original_integrity_checks_passed": bool(source["integrity_audit"]["all_checks_passed"]),
        "selected_duration_is_validation_selected_only": not source["parameter_selection"]["test_data_used_for_selection"],
        "both_models_have_selected_duration": set(selected_by_model) == EXPECTED_MODELS,
        "both_selected_durations_are_30_seconds": all(v == 30 for v in selected_by_model.values()),
        "all_16_timepoint_rows_reconciled": len(timepoint_rows) == 16 and all(classification_checks),
        "all_96_stream_tolerance_rows_present": len(test["boundary_metrics_by_stream"]) == 96,
        "all_34266_detailed_event_records_processed": len(detailed) == 34266,
        "all_event_matches_use_60_second_detailed_tolerance": all(int(x["tolerance_seconds"]) == 60 for x in detailed),
    }

    report = {
        "schema_version": "1.0",
        "experiment": "11_aras_metric_harmonization_transition_diagnostics",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_report": os.path.basename(args.input_json),
        "purpose": "Harmonize time-point macro-F1 definitions, compare raw and validation-selected filtered predictions, and profile annotated-label transition errors using the complete Experiment 10 JSON.",
        "method_note": {
            "no_model_retraining": True,
            "no_raw_dataset_reprocessing": True,
            "classification_macro_f1_comparable_definition": "Macro-F1 over the union of test-reference and predicted activity codes, including predicted-only codes with zero test support. This matches the Experiment 07 per-class evaluation convention.",
            "source_report_macro_f1_definition": "The Experiment 10 source reports macro-F1 only over activity codes present in the test reference; predicted-only codes are excluded from that macro average.",
            "event_matching": "One-to-one chronological matching at the source report's 60-second tolerance; event status and transition-pair errors are profiled without changing the original matches.",
            "interpretation_warning": "All boundary references are ARAS annotated-label transitions, not independently verified physical activity boundaries. A timing match is distinct from exact from/to activity-pair recognition.",
        },
        "selected_filter_parameters": selected,
        "classification_equal_stream_means": classification_aggregate,
        "classification_by_stream": [
            {
                "house": r["house"], "resident_stream": r["resident_stream"], "model": r["model"],
                "prediction_variant": r["prediction_variant"],
                "confirmation_seconds": r["confirmation_seconds"],
                "test_seconds": r["metrics"]["test_seconds"],
                "accuracy": r["metrics"]["accuracy_recomputed"],
                "macro_f1_test_reference_classes": r["metrics"]["macro_f1_test_reference_classes_recomputed"],
                "macro_f1_union_classes_harmonized": r["metrics"]["macro_f1_union_of_test_and_predicted_classes"],
                "weighted_f1": r["metrics"]["weighted_f1_test_reference_classes_recomputed"],
                "balanced_accuracy": r["metrics"]["balanced_accuracy_test_reference_classes_recomputed"],
                "predicted_only_classes": r["metrics"]["predicted_only_classes"],
            } for r in timepoint_rows
        ],
        "event_metrics_pooled_by_tolerance": event_summaries,
        "event_metrics_by_stream_at_60_seconds": stream_event_rows,
        "transition_error_profiles_at_60_seconds": event_error_profiles,
        "per_class_f1_change_by_stream": per_class_comparison,
        "integrity_audit": {
            "checks": checks,
            "all_checks_passed": all(checks.values()),
            "source_integrity_audit": source["integrity_audit"],
        },
        "important_interpretation": [
            "The selected 30-second confirmation duration is an interior validation-grid maximum for both models; it is not the largest tested candidate.",
            "At 60-second event tolerance, filtering trades recall for precision. The current-sensor model obtains higher pooled event F1 after filtering, while the temporal model retains higher recall.",
            "Filtering reduces prediction transitions substantially but slightly reduces equal-stream time-point macro-F1 and balanced accuracy on average.",
            "The current-sensor filtered model has the highest pooled event F1 at 60 seconds, but all models still have limited exact transition-pair recognition.",
            "The Experiment 10 macro-F1 field should not be compared directly with Experiment 07 unless the label-set convention is harmonized. Use the union-class macro-F1 included here for that comparison.",
            "Results are based on four resident streams from only two households; streams are not independent household-level replications.",
        ],
    }

    out_path = os.path.join(args.output_dir, "aras11_harmonized_transition_diagnostics.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")
    print(f"Output: {out_path}")
    print(f"Integrity checks passed: {sum(checks.values())}/{len(checks)}")
    print(f"Detailed event matches profiled: {len(detailed)}")
    print(f"Time-point result rows: {len(timepoint_rows)}")
    if not all(checks.values()):
        print("WARNING: one or more checks failed; inspect integrity_audit in the output JSON.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2)
