#!/usr/bin/env python3
"""Experiment 07: within-house ARAS activity classification benchmark.

- Separate models for resident streams R1 and R2.
- Chronological split: train days 1..18, validation 19..24, test 25..30.
- House A is the primary benchmark; House B is a secondary replication.
- Baselines: majority class and previous-ground-truth-label persistence.
- Sensor models: current-state decision tree and causal temporal-feature decision tree.

The previous-label persistence reference uses the true label at t-1. It is NOT
sensor-only and must not be interpreted as a deployable sensor-based model.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

try:
    import numpy as np
except ImportError as exc:  # pragma: no cover - user environment diagnostic
    raise SystemExit(
        "Missing dependency: numpy. Install with: py -3.11 -m pip install numpy scikit-learn"
    ) from exc

try:
    from sklearn.tree import DecisionTreeClassifier
except ImportError as exc:  # pragma: no cover - user environment diagnostic
    raise SystemExit(
        "Missing dependency: scikit-learn. Install with: py -3.11 -m pip install numpy scikit-learn"
    ) from exc

SENSOR_COUNT = 20
EXPECTED_COLUMNS = 22
WINDOWS = (5, 30, 60)
MODEL_NAMES = (
    "majority_class",
    "previous_ground_truth_label_persistence",
    "decision_tree_current_sensors",
    "decision_tree_temporal_sensor_windows",
)


def parse_record(line: str, path: Path, line_no: int) -> List[int] | None:
    """Parse a 22-integer ARAS row, accepting common text delimiters."""
    stripped = line.strip().lstrip("\ufeff")
    if not stripped:
        return None
    fields = [part for part in re.split(r"[\s,;|]+", stripped) if part]
    if len(fields) != EXPECTED_COLUMNS:
        raise ValueError(
            f"{path.name}:{line_no}: expected {EXPECTED_COLUMNS} values; got {len(fields)}. "
            "Accepted separators: comma, semicolon, pipe, tab, or whitespace."
        )
    try:
        values = [int(part) for part in fields]
    except ValueError as exc:
        raise ValueError(f"{path.name}:{line_no}: non-integer value encountered") from exc
    if any(value not in (0, 1) for value in values[:SENSOR_COUNT]):
        raise ValueError(f"{path.name}:{line_no}: sensor values must be binary (0/1)")
    return values


def read_day(path: Path, expected_rows: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    sensors: List[List[int]] = []
    r1: List[int] = []
    r2: List[int] = []
    with path.open("r", encoding="utf-8-sig", errors="strict") as handle:
        for line_no, line in enumerate(handle, start=1):
            parsed = parse_record(line, path, line_no)
            if parsed is None:
                continue
            sensors.append(parsed[:SENSOR_COUNT])
            r1.append(parsed[20])
            r2.append(parsed[21])
    if len(sensors) != expected_rows:
        raise ValueError(f"{path.name}: expected {expected_rows} data rows; found {len(sensors)}")
    x = np.asarray(sensors, dtype=np.uint8)
    y1 = np.asarray(r1, dtype=np.int16)
    y2 = np.asarray(r2, dtype=np.int16)
    return x, y1, y2


def make_features(sensor: np.ndarray, history: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return current states and causal rolling ON-fractions for 5/30/60 s.

    Each rolling window ends at the current second t and therefore contains no
    future readings. At the beginning of a day, history from the preceding day
    is retained (up to 59 seconds).
    """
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


def append_daily_stratified_samples(
    x_current: np.ndarray,
    x_temporal: np.ndarray,
    y: np.ndarray,
    cap_per_class: int,
    rng: np.random.Generator,
    store_current: List[np.ndarray],
    store_temporal: List[np.ndarray],
    store_y: List[np.ndarray],
    actual_counts: Counter,
    sampled_counts: Counter,
) -> None:
    """Sample up to cap rows/class/day, preserving daily representation."""
    labels, counts = np.unique(y, return_counts=True)
    actual_counts.update({int(k): int(v) for k, v in zip(labels, counts)})
    for label in labels:
        indices = np.flatnonzero(y == label)
        take = min(cap_per_class, indices.size)
        if take < indices.size:
            indices = rng.choice(indices, size=take, replace=False)
        idx = np.asarray(indices, dtype=np.int64)
        store_current.append(x_current[idx])
        store_temporal.append(x_temporal[idx])
        store_y.append(y[idx])
        sampled_counts[int(label)] += int(idx.size)


def confusion_update(counter: Counter, y_true: np.ndarray, y_pred: np.ndarray) -> None:
    pairs, counts = np.unique(np.column_stack((y_true, y_pred)), axis=0, return_counts=True)
    for (actual, predicted), count in zip(pairs, counts):
        counter[(int(actual), int(predicted))] += int(count)


def metrics_from_confusion(confusion: Counter, train_labels: set[int]) -> Tuple[dict, List[dict], List[dict]]:
    labels = sorted({a for a, _ in confusion} | {p for _, p in confusion})
    total = sum(confusion.values())
    correct = sum(confusion.get((label, label), 0) for label in labels)
    class_rows: List[dict] = []
    f1_values: List[float] = []
    weighted_f1_sum = 0.0
    recalls: List[float] = []
    supports: Dict[int, int] = {}
    predicted_counts: Dict[int, int] = {}
    for label in labels:
        tp = confusion.get((label, label), 0)
        support = sum(count for (actual, _), count in confusion.items() if actual == label)
        predicted = sum(count for (_, pred), count in confusion.items() if pred == label)
        fp = predicted - tp
        fn = support - tp
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / support if support else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
        supports[label] = support
        predicted_counts[label] = predicted
        if support > 0:
            recalls.append(recall)
        f1_values.append(f1)
        weighted_f1_sum += f1 * support
        class_rows.append({
            "activity_code": label,
            "support": support,
            "predicted_count": predicted,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "present_in_training": label in train_labels,
        })
    summary = {
        "n_samples": total,
        "accuracy": correct / total if total else 0.0,
        "macro_f1": float(np.mean(f1_values)) if f1_values else 0.0,
        "weighted_f1": weighted_f1_sum / total if total else 0.0,
        "balanced_accuracy": float(np.mean(recalls)) if recalls else 0.0,
        "n_eval_classes": len({a for a, _ in confusion if sum(c for (x, _), c in confusion.items() if x == a) > 0}),
        "n_unseen_true_classes": len({a for a, _ in confusion if a not in train_labels}),
        "unseen_true_activity_codes": ";".join(str(x) for x in sorted({a for a, _ in confusion if a not in train_labels})),
    }
    cm_rows = [
        {"true_activity_code": actual, "predicted_activity_code": pred, "count": count}
        for (actual, pred), count in sorted(confusion.items())
    ]
    return summary, class_rows, cm_rows


def write_csv(path: Path, rows: List[dict], fieldnames: List[str] | None = None) -> None:
    if fieldnames is None:
        if rows:
            fieldnames = list(rows[0].keys())
        else:
            fieldnames = []
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if fieldnames:
            writer.writeheader()
            writer.writerows(rows)


def get_day_path(data_root: Path, house: str, day: int) -> Path:
    candidates = [data_root / house / f"DAY_{day}.txt", data_root / house / f"day_{day}.txt"]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Missing {house}/DAY_{day}.txt under {data_root}")


def process_house(
    data_root: Path,
    house: str,
    args: argparse.Namespace,
    metrics_rows: List[dict],
    per_class_rows: List[dict],
    confusion_rows: List[dict],
    sample_rows: List[dict],
    label_rows: List[dict],
    file_rows: List[dict],
) -> dict:
    print(f"[{house}] Pass 1/2: collecting training samples...", flush=True)
    rngs = {"R1": np.random.default_rng(args.seed), "R2": np.random.default_rng(args.seed + 1)}
    sample_current = {r: [] for r in ("R1", "R2")}
    sample_temporal = {r: [] for r in ("R1", "R2")}
    sample_y = {r: [] for r in ("R1", "R2")}
    actual_counts = {r: Counter() for r in ("R1", "R2")}
    sampled_counts = {r: Counter() for r in ("R1", "R2")}
    last_train_label = {"R1": None, "R2": None}
    history = np.empty((0, SENSOR_COUNT), dtype=np.uint8)
    rows_seen = 0

    for day in range(1, args.train_end_day + 1):
        path = get_day_path(data_root, house, day)
        x, y1, y2 = read_day(path, args.rows_per_day)
        xc, xt, history = make_features(x, history)
        rows_seen += len(x)
        file_rows.append({"house": house, "day": day, "file": path.name, "rows": len(x), "partition": "train"})
        last_train_label["R1"] = int(y1[-1])
        last_train_label["R2"] = int(y2[-1])
        for resident, y in (("R1", y1), ("R2", y2)):
            append_daily_stratified_samples(
                xc, xt, y, args.max_samples_per_class_per_day, rngs[resident],
                sample_current[resident], sample_temporal[resident], sample_y[resident],
                actual_counts[resident], sampled_counts[resident]
            )

    models: Dict[str, dict] = {}
    for resident in ("R1", "R2"):
        y_train = np.concatenate(sample_y[resident]).astype(np.int16)
        x_current = np.concatenate(sample_current[resident]).astype(np.float32)
        x_temporal = np.concatenate(sample_temporal[resident]).astype(np.float32)
        train_labels = set(int(v) for v in np.unique(y_train))
        majority_label = min(
            actual_counts[resident],
            key=lambda label: (-actual_counts[resident][label], label)
        )
        current_tree = DecisionTreeClassifier(
            criterion="gini", max_depth=args.max_depth,
            min_samples_leaf=args.min_samples_leaf, random_state=args.seed
        )
        temporal_tree = DecisionTreeClassifier(
            criterion="gini", max_depth=args.max_depth,
            min_samples_leaf=args.min_samples_leaf, random_state=args.seed
        )
        print(f"[{house} {resident}] fitting trees on {len(y_train):,} sampled seconds...", flush=True)
        current_tree.fit(x_current, y_train)
        temporal_tree.fit(x_temporal, y_train)
        models[resident] = {
            "majority": int(majority_label),
            "train_labels": train_labels,
            "current_tree": current_tree,
            "temporal_tree": temporal_tree,
            "last_train_label": last_train_label[resident],
        }
        for label in sorted(actual_counts[resident]):
            sample_rows.append({
                "house": house,
                "resident_stream": resident,
                "activity_code": label,
                "training_seconds_available": actual_counts[resident][label],
                "training_seconds_sampled": sampled_counts[resident][label],
                "sampling_fraction": sampled_counts[resident][label] / actual_counts[resident][label],
                "sampling_cap_per_class_per_day": args.max_samples_per_class_per_day,
            })

    print(f"[{house}] Pass 2/2: evaluating validation and test...", flush=True)
    history = np.empty((0, SENSOR_COUNT), dtype=np.uint8)
    previous_label = {r: models[r]["last_train_label"] for r in ("R1", "R2")}
    confusion_by_key: Dict[Tuple[str, str, str], Counter] = defaultdict(Counter)
    true_counts_by_split: Dict[Tuple[str, str], Counter] = defaultdict(Counter)
    split_rows = {"validation": 0, "test": 0}

    for day in range(1, args.expected_days + 1):
        path = get_day_path(data_root, house, day)
        x, y1, y2 = read_day(path, args.rows_per_day)
        xc, xt, history = make_features(x, history)
        partition = "train" if day <= args.train_end_day else (
            "validation" if day <= args.validation_end_day else "test"
        )
        if partition != "train":
            file_rows.append({"house": house, "day": day, "file": path.name, "rows": len(x), "partition": partition})
        if partition == "train":
            # Carry the actual preceding label forward for the persistence reference.
            previous_label["R1"] = int(y1[-1])
            previous_label["R2"] = int(y2[-1])
            continue

        split_rows[partition] += len(x)
        for resident, y in (("R1", y1), ("R2", y2)):
            labels, counts = np.unique(y, return_counts=True)
            true_counts_by_split[(resident, partition)].update({int(k): int(v) for k, v in zip(labels, counts)})
            # The previous-label reference starts from the true label immediately
            # before the partition, then uses the preceding true label at each step.
            persistence = np.empty_like(y)
            persistence[0] = int(previous_label[resident])
            persistence[1:] = y[:-1]
            preds = {
                "majority_class": np.full(y.shape, models[resident]["majority"], dtype=np.int16),
                "previous_ground_truth_label_persistence": persistence,
                "decision_tree_current_sensors": models[resident]["current_tree"].predict(xc).astype(np.int16),
                "decision_tree_temporal_sensor_windows": models[resident]["temporal_tree"].predict(xt).astype(np.int16),
            }
            for model_name, yhat in preds.items():
                confusion_update(confusion_by_key[(resident, partition, model_name)], y, yhat)
            previous_label[resident] = int(y[-1])

    for resident in ("R1", "R2"):
        train_labels = models[resident]["train_labels"]
        for split in ("validation", "test"):
            for model_name in MODEL_NAMES:
                conf = confusion_by_key[(resident, split, model_name)]
                summary, class_metrics, cm = metrics_from_confusion(conf, train_labels)
                base = {
                    "house": house,
                    "resident_stream": resident,
                    "split": split,
                    "model": model_name,
                    "training_majority_activity_code": models[resident]["majority"],
                    "training_class_count": len(train_labels),
                    "training_seconds_sampled": int(sum(sampled_counts[resident].values())),
                }
                metrics_rows.append({**base, **summary})
                for row in class_metrics:
                    per_class_rows.append({**base, **row})
                for row in cm:
                    confusion_rows.append({**base, **row})
            for label, count in sorted(true_counts_by_split[(resident, split)].items()):
                label_rows.append({
                    "house": house,
                    "resident_stream": resident,
                    "split": split,
                    "activity_code": label,
                    "seconds": count,
                    "fraction_of_split": count / split_rows[split] if split_rows[split] else 0.0,
                    "present_in_training": label in train_labels,
                })

    return {
        "house": house,
        "training_rows_processed_in_pass_1": rows_seen,
        "training_days": args.train_end_day,
        "validation_days": args.validation_end_day - args.train_end_day,
        "test_days": args.expected_days - args.validation_end_day,
        "validation_rows_per_resident": split_rows["validation"],
        "test_rows_per_resident": split_rows["test"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run ARAS within-house activity classification benchmark.")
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
    args = parser.parse_args()

    if not args.data_root.exists():
        parser.error(f"Data directory does not exist: {args.data_root}")
    if not (1 <= args.train_end_day < args.validation_end_day < args.expected_days):
        parser.error("Require 1 <= train-end-day < validation-end-day < expected-days")
    if min(args.rows_per_day, args.max_samples_per_class_per_day, args.max_depth, args.min_samples_leaf) < 1:
        parser.error("Rows, sampling cap, max depth and minimum leaf size must be positive")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    metrics_rows: List[dict] = []
    per_class_rows: List[dict] = []
    confusion_rows: List[dict] = []
    sample_rows: List[dict] = []
    label_rows: List[dict] = []
    file_rows: List[dict] = []
    house_summaries = []
    for house in ("HouseA", "HouseB"):
        house_summaries.append(process_house(
            args.data_root, house, args, metrics_rows, per_class_rows,
            confusion_rows, sample_rows, label_rows, file_rows
        ))

    write_csv(args.output_dir / "aras07_model_metrics.csv", metrics_rows)
    write_csv(args.output_dir / "aras07_per_class_metrics.csv", per_class_rows)
    write_csv(args.output_dir / "aras07_confusion_matrices.csv", confusion_rows)
    write_csv(args.output_dir / "aras07_training_sample_summary.csv", sample_rows)
    write_csv(args.output_dir / "aras07_label_distributions.csv", label_rows)
    write_csv(args.output_dir / "aras07_file_inventory.csv", file_rows)

    validation = {
        "experiment": "07_aras_within_house_activity_classification",
        "houses": ["HouseA", "HouseB"],
        "residents_trained_separately": True,
        "split": {
            "training_days": [1, args.train_end_day],
            "validation_days": [args.train_end_day + 1, args.validation_end_day],
            "test_days": [args.validation_end_day + 1, args.expected_days],
        },
        "expected_days_per_house": args.expected_days,
        "rows_per_day": args.rows_per_day,
        "expected_columns": EXPECTED_COLUMNS,
        "sensor_channels": SENSOR_COUNT,
        "temporal_windows_seconds": list(WINDOWS),
        "temporal_feature_definition": "Per-channel ON fraction over trailing windows ending at the current second; no future sensor values are used.",
        "training_sampling": {
            "method": "Deterministic seeded sampling, up to the configured number of observations per activity code per training day and resident stream.",
            "maximum_per_class_per_day": args.max_samples_per_class_per_day,
        },
        "decision_tree": {
            "criterion": "gini",
            "max_depth": args.max_depth,
            "min_samples_leaf": args.min_samples_leaf,
            "class_weight": None,
            "random_state": args.seed,
        },
        "models": list(MODEL_NAMES),
        "persistence_warning": "previous_ground_truth_label_persistence uses the true label at t-1, including within validation/test. It is a label-informed continuity reference, NOT a sensor-only model and must not be ranked as a deployable activity recognizer.",
        "house_summaries": house_summaries,
        "output_files": [
            "aras07_model_metrics.csv",
            "aras07_per_class_metrics.csv",
            "aras07_confusion_matrices.csv",
            "aras07_training_sample_summary.csv",
            "aras07_label_distributions.csv",
            "aras07_file_inventory.csv",
            "aras07_validation_summary.json",
            "README_07.txt",
        ],
        "elapsed_seconds": round(time.time() - started, 2),
    }
    with (args.output_dir / "aras07_validation_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(validation, handle, indent=2)

    readme = f"""EXPERIMENT 07 — ARAS WITHIN-HOUSE ACTIVITY CLASSIFICATION\n\n"""
    readme += "Purpose\n-------\n"
    readme += "Establish an initial resident-stream-specific classification benchmark. House A is primary; House B is secondary.\n\n"
    readme += "Chronological partition\n-----------------------\n"
    readme += f"Training: days 1-{args.train_end_day}; validation: days {args.train_end_day + 1}-{args.validation_end_day}; test: days {args.validation_end_day + 1}-{args.expected_days}.\n"
    readme += "R1 and R2 are trained as separate models. No model is trained on validation or test rows.\n\n"
    readme += "Models\n------\n"
    readme += "1. majority_class: most frequent training activity code.\n"
    readme += "2. previous_ground_truth_label_persistence: predicts the previous second's true activity label. This is label-informed, not sensor-only; use as a continuity reference only.\n"
    readme += "3. decision_tree_current_sensors: decision tree using the 20 current binary sensor states.\n"
    readme += "4. decision_tree_temporal_sensor_windows: same tree family using current states plus per-channel ON fractions over trailing 5, 30 and 60 second windows.\n\n"
    readme += "Causality and boundaries\n-------------------------\n"
    readme += "Temporal windows include the current second and prior seconds only. Sensor history is carried across day and split boundaries, which is valid for a streaming sensor input. No activity labels are used as model features. The persistence reference alone uses the previous true label and is explicitly not sensor-only.\n\n"
    readme += "Training sample strategy\n------------------------\n"
    readme += f"For computational practicality, the training data use seeded sampling of up to {args.max_samples_per_class_per_day} observations per activity code per day and resident stream. Validation and test are evaluated on every second.\n\n"
    readme += "Metrics\n-------\n"
    readme += "Accuracy, macro-F1, weighted-F1 and balanced accuracy are computed on every validation/test second. Per-class metrics and sparse confusion matrices are also exported. Unseen true activity codes are flagged. Activity codes remain numeric; no semantic labels are inferred.\n\n"
    readme += "Interpretation cautions\n-----------------------\n"
    readme += "ARAS labels are resident annotations held forward between reports, not independently verified physical activity boundaries. These results evaluate annotated-label classification, not verified physical episode recognition or end-to-end boundary detection. Seconds are temporally correlated; do not treat them as independent statistical replicates.\n\n"
    readme += "Output files\n------------\n"
    readme += "aras07_model_metrics.csv\naras07_per_class_metrics.csv\naras07_confusion_matrices.csv\naras07_training_sample_summary.csv\naras07_label_distributions.csv\naras07_file_inventory.csv\naras07_validation_summary.json\n"
    (args.output_dir / "README_07.txt").write_text(readme, encoding="utf-8")

    print("Experiment 07 completed.")
    print(f"Outputs: {args.output_dir}")
    print(f"Elapsed: {validation['elapsed_seconds']} seconds")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, FileNotFoundError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2)
