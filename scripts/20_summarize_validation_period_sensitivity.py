#!/usr/bin/env python3
"""Summarize validation-window sensitivity for ARAS Experiments 12–13.

The primary six-day validation report is compared with two non-overlapping
three-day validation windows. The intended design keeps training days 1–18,
test days 25–30, and random seed fixed in all runs. The script is descriptive:
it reports selected parameters and test metrics, but does not compute inferential
confidence intervals from only three validation-window choices.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

SPLITS = {
    "primary_full_validation": {
        "validation_days": [19, 24], "test_days": [25, 30], "training_days": [1, 18]
    },
    "validation_early_days_19_21": {
        "validation_days": [19, 21], "test_days": [25, 30], "training_days": [1, 18]
    },
    "validation_late_days_22_24": {
        "validation_days": [22, 24], "test_days": [25, 30], "training_days": [1, 18]
    },
}
ET_VARIANTS = {
    "current_state_and_flip": "extra_trees_current_state_and_flip",
    "temporal_sensor_history": "extra_trees_temporal_sensor_history",
}
FEATURES = ("current_state_and_flip", "temporal_sensor_history")


def read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def check_split(exp12: dict[str, Any], exp13: dict[str, Any], split: dict[str, list[int]], label: str) -> None:
    s12 = exp12.get("data_and_split", {})
    s13 = exp13.get("dataset_and_split", {})
    for name, report, split_obj in (("Exp12", s12, s12), ("Exp13", s13, s13)):
        require(bool(report), f"{label}: {name} split metadata missing")
        for key in ("training_days", "validation_days", "test_days"):
            require(split_obj.get(key) == split[key],
                    f"{label}: {name} {key} expected {split[key]}, got {split_obj.get(key)}")
    require(exp12.get("integrity_audit", {}).get("all_checks_passed") is True,
            f"{label}: Experiment 12 integrity audit did not pass")
    require(exp13.get("integrity_audit", {}).get("all_checks_passed") is True,
            f"{label}: Experiment 13 integrity audit did not pass")
    direct_source = exp13.get("source_reports", {}).get("direct_detector_reference")
    require(direct_source is not None, f"{label}: Exp13 does not identify its Exp12 direct reference")


def direct_selected_thresholds(exp12: dict[str, Any]) -> dict[str, float]:
    out: dict[str, float] = {}
    rows = exp12.get("selected_thresholds", [])
    for feature, variant in ET_VARIANTS.items():
        matches = [x for x in rows if x.get("model_variant") == variant]
        require(len(matches) == 1, f"Exp12 expected one selected threshold for {variant}")
        out[feature] = float(matches[0]["selected_threshold"])
    return out


def indirect_selected_debounce(exp13: dict[str, Any]) -> dict[str, int]:
    out: dict[str, int] = {}
    rows = exp13.get("selected_indirect_debounce_durations", [])
    for feature in FEATURES:
        matches = [x for x in rows if x.get("feature_family") == feature]
        require(len(matches) == 1, f"Exp13 expected one selected debounce duration for {feature}")
        out[feature] = int(matches[0]["selected_confirmation_seconds"])
    return out


def direct_test_metrics(exp13: dict[str, Any]) -> dict[str, dict[str, Any]]:
    out = {}
    rows = exp13.get("direct_test_event_metrics_pooled_by_tolerance", [])
    for feature, variant in ET_VARIANTS.items():
        matches = [x for x in rows if x.get("model_variant") == variant and x.get("tolerance_seconds") == 60]
        require(len(matches) == 1, f"Exp13 expected one direct ±60s metric row for {variant}")
        out[feature] = matches[0]
    return out


def indirect_test_metrics(exp13: dict[str, Any]) -> dict[str, dict[str, Any]]:
    out = {}
    rows = exp13.get("indirect_test_event_metrics_pooled_by_tolerance", [])
    for feature in FEATURES:
        matches = [x for x in rows if x.get("feature_family") == feature
                   and x.get("prediction_variant") == "causal_debounce_selected"
                   and x.get("tolerance_seconds") == 60]
        require(len(matches) == 1, f"Exp13 expected one selected indirect ±60s row for {feature}")
        out[feature] = matches[0]
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline-exp12", required=True, type=Path)
    p.add_argument("--baseline-exp13", required=True, type=Path)
    p.add_argument("--runs-root", required=True, type=Path,
                   help="Root containing validation_early_days_19_21 and validation_late_days_22_24 folders")
    p.add_argument("--output-dir", required=True, type=Path)
    args = p.parse_args()

    reports: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}
    reports["primary_full_validation"] = (read_json(args.baseline_exp12), read_json(args.baseline_exp13))
    for run_name in ("validation_early_days_19_21", "validation_late_days_22_24"):
        run_root = args.runs_root / run_name
        reports[run_name] = (
            read_json(run_root / "exp12" / "aras12_complete_analysis.json"),
            read_json(run_root / "exp13" / "aras13_controlled_direct_vs_indirect_extratrees.json"),
        )

    parameter_rows: list[dict[str, Any]] = []
    metric_rows: list[dict[str, Any]] = []
    baseline_train_summaries = None
    baseline_indirect_summaries = None
    integrity_rows = []

    for name, (exp12, exp13) in reports.items():
        split = SPLITS[name]
        check_split(exp12, exp13, split, name)
        thresholds = direct_selected_thresholds(exp12)
        durations = indirect_selected_debounce(exp13)
        dmetrics = direct_test_metrics(exp13)
        imetrics = indirect_test_metrics(exp13)

        # The training partitions and seed are meant to be identical. Confirm
        # saved summaries reflect the same sampled training examples per stream.
        train_summaries = exp12.get("training_summaries", [])
        indirect_summaries = exp13.get("indirect_training_summaries", [])
        if baseline_train_summaries is None:
            baseline_train_summaries = train_summaries
            baseline_indirect_summaries = indirect_summaries
        same_direct_training = train_summaries == baseline_train_summaries
        same_indirect_training = indirect_summaries == baseline_indirect_summaries
        integrity_rows.append({
            "run": name,
            "exp12_integrity_passed": exp12["integrity_audit"]["all_checks_passed"],
            "exp13_integrity_passed": exp13["integrity_audit"]["all_checks_passed"],
            "direct_training_summaries_identical_to_primary": same_direct_training,
            "indirect_training_summaries_identical_to_primary": same_indirect_training,
        })

        for feature in FEATURES:
            parameter_rows.append({
                "run": name,
                "validation_start_day": split["validation_days"][0],
                "validation_end_day": split["validation_days"][1],
                "test_start_day": split["test_days"][0],
                "test_end_day": split["test_days"][1],
                "feature_family": feature,
                "direct_selected_probability_threshold": thresholds[feature],
                "indirect_selected_debounce_seconds": durations[feature],
            })
            for method, row in (("direct", dmetrics[feature]), ("indirect_selected_debounce", imetrics[feature])):
                f1 = row.get("pooled_f1", row.get("micro_f1"))
                metric_rows.append({
                    "run": name,
                    "feature_family": feature,
                    "method": method,
                    "test_days": f"{split['test_days'][0]}-{split['test_days'][1]}",
                    "tolerance_seconds": 60,
                    "true_positive": row.get("pooled_true_positive", row.get("true_positive")),
                    "false_positive": row.get("pooled_false_positive", row.get("false_positive")),
                    "false_negative": row.get("pooled_false_negative", row.get("false_negative")),
                    "precision": row.get("pooled_precision", row.get("precision")),
                    "recall": row.get("pooled_recall", row.get("recall")),
                    "pooled_f1": f1,
                    "mean_stream_f1": row.get("mean_stream_f1"),
                    "selected_parameter": (
                        thresholds[feature] if method == "direct" else durations[feature]
                    ),
                    "mean_absolute_offset_seconds": row.get("mean_absolute_offset_seconds_weighted_by_matches"),
                    "exact_transition_pair_matches": row.get("exact_transition_pair_matches"),
                    "pair_accuracy_among_timing_matches": row.get("pair_accuracy_among_timing_matches"),
                })

    # Require every fit to have used the same training examples. Differences in
    # selected operating points then reflect the validation window, not resampling.
    require(all(x["direct_training_summaries_identical_to_primary"] for x in integrity_rows),
            "Direct training samples differ across validation-window runs")
    require(all(x["indirect_training_summaries_identical_to_primary"] for x in integrity_rows),
            "Indirect training samples differ across validation-window runs")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for filename, rows in (("validation_window_selected_parameters.csv", parameter_rows),
                           ("validation_window_test_metrics.csv", metric_rows),
                           ("validation_window_integrity.csv", integrity_rows)):
        if rows:
            with (args.output_dir / filename).open("w", newline="", encoding="utf-8-sig") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)

    # Descriptive selection stability, with no inferential interpretation.
    selection_summary = {}
    for feature in FEATURES:
        rows = [x for x in parameter_rows if x["feature_family"] == feature]
        direct_values = [float(x["direct_selected_probability_threshold"]) for x in rows]
        indirect_values = [int(x["indirect_selected_debounce_seconds"]) for x in rows]
        selection_summary[feature] = {
            "direct_threshold_values_by_run": direct_values,
            "direct_threshold_unique_values": sorted(set(direct_values)),
            "direct_threshold_range": [min(direct_values), max(direct_values)],
            "indirect_debounce_values_by_run_seconds": indirect_values,
            "indirect_debounce_unique_values_seconds": sorted(set(indirect_values)),
            "indirect_debounce_range_seconds": [min(indirect_values), max(indirect_values)],
        }
    summary = {
        "experiment": "ARAS_validation_period_sensitivity",
        "purpose": "Assess how selected direct probability thresholds and indirect debounce durations vary with the chronological portion of the validation period, holding training days, model seed, and test days fixed.",
        "primary_split": SPLITS["primary_full_validation"],
        "alternative_validation_windows": [SPLITS["validation_early_days_19_21"], SPLITS["validation_late_days_22_24"]],
        "same_training_examples_across_runs": True,
        "same_test_days_across_runs": True,
        "selection_stability": selection_summary,
        "integrity": integrity_rows,
        "interpretation_limits": [
            "Three validation windows (the original six-day window and two three-day subwindows) provide a small descriptive sensitivity analysis, not a distributional estimate.",
            "Training examples, fitted models, and test days are held fixed; the validation observations used to select operating parameters differ.",
            "Alternative selected thresholds and debounce durations are evaluated on the same held-out test days, but no additional model tuning is permitted on test data.",
            "All labels remain ARAS resident-specific annotated-label transitions, not independently verified physical activity boundaries.",
            "Results cover two households and four resident streams only.",
        ],
        "files": [
            "validation_window_selected_parameters.csv",
            "validation_window_test_metrics.csv",
            "validation_window_integrity.csv",
        ],
    }
    with (args.output_dir / "validation_period_sensitivity_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False, allow_nan=False)
    print(f"Wrote validation-period sensitivity summary to {args.output_dir}")
    print("This report is descriptive and does not create confidence intervals.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
