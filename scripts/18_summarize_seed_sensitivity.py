#!/usr/bin/env python3
"""Summarize multi-seed Experiment 12/13 ARAS ExtraTrees reruns.

This script aggregates completed run folders created by 17_run_seed_sensitivity.ps1.
It does not train models. It intentionally reports seed-to-seed descriptive spread,
not confidence intervals or population-level uncertainty.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any

import numpy as np

FEATURES = {
    "current_state_and_flip": "extra_trees_current_state_and_flip",
    "temporal_sensor_history": "extra_trees_temporal_sensor_history",
}
TOLERANCE = 60
SELECTED_VARIANT = "causal_debounce_selected"
DEFAULT_SEEDS = [42, 123, 2026, 3407, 2718, 57721, 65535, 104729, 314159, 8675309]


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return data


def require_rows(rows: list[dict[str, Any]], *, name: str, expected: int) -> None:
    if len(rows) != expected:
        raise ValueError(f"{name}: expected {expected} rows, found {len(rows)}")


def find_one(rows: list[dict[str, Any]], predicate, *, description: str) -> dict[str, Any]:
    hits = [row for row in rows if predicate(row)]
    if len(hits) != 1:
        raise ValueError(f"Expected one {description}, found {len(hits)}")
    return hits[0]


def integrity_passed(report: dict[str, Any], label: str) -> None:
    audit = report.get("integrity_audit", {})
    if audit.get("all_checks_passed") is not True:
        failed = [k for k, v in audit.get("checks", {}).items() if not v]
        raise ValueError(f"{label}: integrity audit did not pass; failed checks: {failed}")


def read_seed(seed_dir: Path, seed: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    p12 = seed_dir / "exp12" / "aras12_complete_analysis.json"
    p13 = seed_dir / "exp13" / "aras13_controlled_direct_vs_indirect_extratrees.json"
    if not p12.is_file() or not p13.is_file():
        raise FileNotFoundError(f"Seed {seed}: expected both {p12} and {p13}")

    r12, r13 = load_json(p12), load_json(p13)
    if r12.get("experiment") != "12_aras_direct_sensor_only_transition_detection":
        raise ValueError(f"Unexpected Experiment 12 report in {p12}")
    if r13.get("experiment") != "13_aras_controlled_direct_vs_indirect_extratrees":
        raise ValueError(f"Unexpected Experiment 13 report in {p13}")
    integrity_passed(r12, f"seed {seed} Experiment 12")
    integrity_passed(r13, f"seed {seed} Experiment 13")

    if r12.get("training_sampling", {}).get("seed") != seed:
        raise ValueError(f"Seed mismatch in Experiment 12 report for folder seed_{seed}")
    # Every stream uses the base seed plus the script's deterministic house/resident offsets.
    if len(r12.get("training_summaries", [])) != 4:
        raise ValueError(f"Seed {seed}: Experiment 12 must contain 4 stream training summaries")
    if len(r13.get("indirect_training_summaries", [])) != 4:
        raise ValueError(f"Seed {seed}: Experiment 13 must contain 4 stream training summaries")
    expected_split = ([1, 18], [19, 24], [25, 30])
    split = r13.get("dataset_and_split", {})
    if (split.get("training_days"), split.get("validation_days"), split.get("test_days")) != expected_split:
        raise ValueError(f"Seed {seed}: split differs from the primary 1–18/19–24/25–30 design")

    direct_rows = [x for x in r12.get("test_event_metrics_by_tolerance", []) if x.get("tolerance_seconds") == TOLERANCE and x.get("model_variant", "").startswith("extra_trees_")]
    direct_pooled = [x for x in r12.get("test_event_metrics_pooled_by_tolerance", []) if x.get("tolerance_seconds") == TOLERANCE and x.get("model_variant", "").startswith("extra_trees_")]
    require_rows(direct_rows, name=f"seed {seed} direct per-stream rows at ±{TOLERANCE}s", expected=8)
    require_rows(direct_pooled, name=f"seed {seed} direct pooled rows at ±{TOLERANCE}s", expected=2)

    indirect_rows = [x for x in r13.get("indirect_test_event_metrics_by_stream_and_tolerance", []) if x.get("tolerance_seconds") == TOLERANCE and x.get("prediction_variant") == SELECTED_VARIANT]
    indirect_pooled = [x for x in r13.get("indirect_test_event_metrics_pooled_by_tolerance", []) if x.get("tolerance_seconds") == TOLERANCE and x.get("prediction_variant") == SELECTED_VARIANT]
    require_rows(indirect_rows, name=f"seed {seed} selected-debounce indirect per-stream rows at ±{TOLERANCE}s", expected=8)
    require_rows(indirect_pooled, name=f"seed {seed} selected-debounce indirect pooled rows at ±{TOLERANCE}s", expected=2)

    threshold_rows = [x for x in r12.get("selected_thresholds", []) if x.get("model_variant", "").startswith("extra_trees_")]
    duration_rows = r13.get("selected_indirect_debounce_durations", [])
    require_rows(threshold_rows, name=f"seed {seed} ExtraTrees threshold selections", expected=2)
    require_rows(duration_rows, name=f"seed {seed} indirect debounce selections", expected=2)

    output: list[dict[str, Any]] = []
    stream_output: list[dict[str, Any]] = []
    operating_output: list[dict[str, Any]] = []

    for feature, direct_model in FEATURES.items():
        dpool = find_one(direct_pooled, lambda x: x.get("model_variant") == direct_model, description=f"direct pooled metric for {feature}")
        dstream = [x for x in direct_rows if x.get("model_variant") == direct_model]
        require_rows(dstream, name=f"seed {seed} direct {feature} stream rows", expected=4)
        dmacro = statistics.mean(float(x["f1"]) for x in dstream)
        dthreshold = find_one(threshold_rows, lambda x: x.get("model_variant") == direct_model, description=f"direct threshold for {feature}")
        output.append({
            "seed": seed, "method": "direct", "feature_family": feature,
            "pooled_precision": float(dpool["pooled_precision"]),
            "pooled_recall": float(dpool["pooled_recall"]),
            "pooled_micro_f1": float(dpool["pooled_f1"]),
            "mean_stream_f1": dmacro,
            "reported_mean_stream_f1": float(dpool["mean_stream_f1"]),
            "mean_abs_offset_seconds": float(dpool["mean_absolute_offset_seconds_weighted_by_matches"]),
            "selected_probability_threshold": float(dthreshold["selected_threshold"]),
            "validation_selection_score": float(dthreshold["validation_mean_stream_f1_at_60_seconds"]),
            "selected_debounce_seconds": "",
        })
        operating_output.append({
            "seed": seed, "method": "direct", "feature_family": feature,
            "selected_threshold_or_duration": float(dthreshold["selected_threshold"]),
            "validation_mean_stream_f1": float(dthreshold["validation_mean_stream_f1_at_60_seconds"]),
            "selected_at_grid_boundary": bool(dthreshold.get("selected_at_grid_lower_bound", False) or dthreshold.get("selected_at_grid_upper_bound", False)),
        })
        for row in sorted(dstream, key=lambda x: (x.get("house", ""), x.get("resident_stream", ""))):
            stream_output.append({"seed": seed, "method": "direct", "feature_family": feature,
                                  "house": row["house"], "resident_stream": row["resident_stream"],
                                  "precision": float(row["precision"]), "recall": float(row["recall"]),
                                  "f1": float(row["f1"]), "tp": int(row["true_positive"]),
                                  "fp": int(row["false_positive"]), "fn": int(row["false_negative"])})

        ipool = find_one(indirect_pooled, lambda x: x.get("feature_family") == feature, description=f"indirect pooled metric for {feature}")
        istream = [x for x in indirect_rows if x.get("feature_family") == feature]
        require_rows(istream, name=f"seed {seed} indirect {feature} stream rows", expected=4)
        imacro = statistics.mean(float(x["f1"]) for x in istream)
        iduration = find_one(duration_rows, lambda x: x.get("feature_family") == feature, description=f"indirect debounce duration for {feature}")
        output.append({
            "seed": seed, "method": "indirect_selected_debounce", "feature_family": feature,
            "pooled_precision": float(ipool["precision"]),
            "pooled_recall": float(ipool["recall"]),
            "pooled_micro_f1": float(ipool["micro_f1"]),
            "mean_stream_f1": imacro,
            "reported_mean_stream_f1": float(ipool["mean_stream_f1"]),
            "mean_abs_offset_seconds": float(ipool["mean_absolute_offset_seconds_weighted_by_matches"]),
            "selected_probability_threshold": "",
            "validation_selection_score": float(iduration["validation_mean_stream_f1_at_60_seconds"]),
            "selected_debounce_seconds": int(iduration["selected_confirmation_seconds"]),
        })
        operating_output.append({
            "seed": seed, "method": "indirect_selected_debounce", "feature_family": feature,
            "selected_threshold_or_duration": int(iduration["selected_confirmation_seconds"]),
            "validation_mean_stream_f1": float(iduration["validation_mean_stream_f1_at_60_seconds"]),
            "selected_at_grid_boundary": bool(iduration.get("selected_at_grid_upper_bound", False)),
        })
        for row in sorted(istream, key=lambda x: (x.get("house", ""), x.get("resident_stream", ""))):
            stream_output.append({"seed": seed, "method": "indirect_selected_debounce", "feature_family": feature,
                                  "house": row["house"], "resident_stream": row["resident_stream"],
                                  "precision": float(row["precision"]), "recall": float(row["recall"]),
                                  "f1": float(row["f1"]), "tp": int(row["true_positive"]),
                                  "fp": int(row["false_positive"]), "fn": int(row["false_negative"])})

    return output, stream_output, operating_output


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write an empty CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def describe(values: list[float]) -> dict[str, Any]:
    arr = np.asarray(values, dtype=float)
    return {
        "n_seeds": int(arr.size),
        "mean": float(np.mean(arr)),
        "sample_sd": float(np.std(arr, ddof=1)) if arr.size > 1 else None,
        "median": float(np.median(arr)),
        "q1": float(np.quantile(arr, 0.25)),
        "q3": float(np.quantile(arr, 0.75)),
        "iqr": float(np.quantile(arr, 0.75) - np.quantile(arr, 0.25)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", required=True, type=Path,
                        help="Folder containing seed_<n>/exp12 and seed_<n>/exp13 subfolders")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--expected-seeds", type=int, default=10)
    parser.add_argument("--seeds", default=",".join(map(str, DEFAULT_SEEDS)),
                        help="Comma-separated expected seed values")
    args = parser.parse_args()

    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    if len(seeds) != len(set(seeds)):
        raise ValueError("Seed list contains duplicates")
    if args.expected_seeds != len(seeds):
        raise ValueError("--expected-seeds must equal the number of values in --seeds")

    all_metrics: list[dict[str, Any]] = []
    all_streams: list[dict[str, Any]] = []
    all_operating: list[dict[str, Any]] = []
    missing: list[int] = []
    run_errors: dict[str, str] = {}
    for seed in seeds:
        seed_dir = args.runs_root / f"seed_{seed}"
        try:
            m, s, o = read_seed(seed_dir, seed)
            all_metrics.extend(m)
            all_streams.extend(s)
            all_operating.extend(o)
        except Exception as exc:  # collect all missing/invalid runs; do not silently skip them
            missing.append(seed)
            run_errors[str(seed)] = f"{type(exc).__name__}: {exc}"

    args.output_dir.mkdir(parents=True, exist_ok=True)
    if all_metrics:
        write_csv(args.output_dir / "seed_sensitivity_per_seed.csv", all_metrics)
        write_csv(args.output_dir / "seed_sensitivity_per_stream.csv", all_streams)
        write_csv(args.output_dir / "seed_sensitivity_selected_operating_points.csv", all_operating)

    summary_rows: list[dict[str, Any]] = []
    if all_metrics:
        metrics = ["pooled_precision", "pooled_recall", "pooled_micro_f1", "mean_stream_f1", "mean_abs_offset_seconds"]
        grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for row in all_metrics:
            grouped.setdefault((row["method"], row["feature_family"]), []).append(row)
        for (method, feature), records in sorted(grouped.items()):
            for metric in metrics:
                desc = describe([float(r[metric]) for r in records])
                summary_rows.append({"method": method, "feature_family": feature, "metric": metric, **desc})
        write_csv(args.output_dir / "seed_sensitivity_summary.csv", summary_rows)

    # Paired contrasts are calculated only for seeds for which both methods exist.
    contrasts: list[dict[str, Any]] = []
    metric_by_key = {(r["seed"], r["method"], r["feature_family"]): r for r in all_metrics}
    for seed in seeds:
        for feature in FEATURES:
            d = metric_by_key.get((seed, "direct", feature))
            i = metric_by_key.get((seed, "indirect_selected_debounce", feature))
            if d is None or i is None:
                continue
            contrasts.append({
                "seed": seed, "feature_family": feature,
                "direct_minus_indirect_pooled_micro_f1": float(d["pooled_micro_f1"]) - float(i["pooled_micro_f1"]),
                "direct_minus_indirect_mean_stream_f1": float(d["mean_stream_f1"]) - float(i["mean_stream_f1"]),
                "direct_minus_indirect_precision": float(d["pooled_precision"]) - float(i["pooled_precision"]),
                "direct_minus_indirect_recall": float(d["pooled_recall"]) - float(i["pooled_recall"]),
            })
    if contrasts:
        write_csv(args.output_dir / "seed_sensitivity_paired_contrasts.csv", contrasts)

    completed = len(seeds) - len(missing)
    status = {
        "analysis": "ARAS Experiment 12/13 ExtraTrees multi-seed sensitivity",
        "status": "completed" if completed == len(seeds) else ("not_run" if completed == 0 else "partial"),
        "expected_seeds": seeds,
        "completed_seeds": sorted({int(r["seed"]) for r in all_metrics}),
        "completed_seed_count": completed,
        "expected_seed_count": len(seeds),
        "missing_or_invalid_seeds": missing,
        "run_errors": run_errors,
        "primary_event_tolerance_seconds": TOLERANCE,
        "primary_test_split_days": [25, 30],
        "primary_training_split_days": [1, 18],
        "primary_validation_split_days": [19, 24],
        "model_scope": "ExtraTrees direct binary detector and indirect multiclass-to-transition pipeline; all operating points reselected on validation separately for each seed",
        "uncertainty_interpretation": "Across-seed descriptive variability on the fixed ARAS split only; not a confidence interval for population generalization.",
        "claims_permitted": "Seed stability may be discussed only after all expected runs complete and integrity checks pass.",
        "integrity_note": "Existing single-seed JSON snapshots must not be relabelled as multi-seed results.",
    }
    with (args.output_dir / "seed_sensitivity_status.json").open("w", encoding="utf-8") as handle:
        json.dump(status, handle, indent=2)

    print(json.dumps(status, indent=2))
    return 0 if completed == len(seeds) else 2


if __name__ == "__main__":
    raise SystemExit(main())
