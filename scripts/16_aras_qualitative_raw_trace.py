#!/usr/bin/env python3
"""Rebuild the one-second qualitative trace for the preselected ARAS case.

The input daily recording is supplied locally by the data user/provider and is
not redistributed by this script or included in the project bundle.

Example:
  python 16_aras_qualitative_raw_trace.py \
    --input "datasets/ARAS/HouseA/DAY_28.txt" \
    --figure "figures/ARAS_Figure_7_Raw_One_Second_Trace.png" \
    --summary "results/ARAS_Qualitative_Case_Study_Summary.json"
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Patch


SECONDS_PER_DAY = 86_400
EVENT_SECOND_OF_DAY = 3 * 3600 + 54 * 60 + 45  # 03:54:45, zero-based
TEST_START_DAY_INDEX = 24  # day 25 is the first test day; zero-based day index
WINDOW_SECONDS = 60


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_and_validate(path: Path) -> np.ndarray:
    """Require exactly 86,400 non-empty 22-integer records and binary sensors."""
    row_count = 0
    bad_field_counts: list[tuple[int, int]] = []
    with path.open("r", encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            row_count += 1
            fields = line.split()
            if len(fields) != 22:
                bad_field_counts.append((line_no, len(fields)))
                if len(bad_field_counts) >= 10:
                    break
            try:
                [int(value) for value in fields]
            except ValueError:
                raise ValueError(f"Non-integer field on line {line_no}")
    if bad_field_counts:
        raise ValueError(f"Rows with field count other than 22: {bad_field_counts}")
    if row_count != SECONDS_PER_DAY:
        raise ValueError(f"Expected {SECONDS_PER_DAY} non-empty rows; found {row_count}")

    data = np.loadtxt(path, dtype=np.int64, ndmin=2)
    if data.shape != (SECONDS_PER_DAY, 22):
        raise ValueError(f"Expected shape {(SECONDS_PER_DAY, 22)}; found {data.shape}")
    if not np.isin(data[:, :20], [0, 1]).all():
        raise ValueError("The first 20 sensor columns must be binary")
    return data


def create_figure(data: np.ndarray, output: Path) -> list[dict[str, int | str]]:
    t = EVENT_SECOND_OF_DAY
    if t - WINDOW_SECONDS - 1 < 0 or t + WINDOW_SECONDS >= len(data):
        raise ValueError("The requested ±60-second window is outside the daily file")

    offsets_state = np.arange(-WINDOW_SECONDS, WINDOW_SECONDS + 1)
    states = data[t - WINDOW_SECONDS:t + WINDOW_SECONDS + 1, :20].T
    r1 = data[t - WINDOW_SECONDS:t + WINDOW_SECONDS + 1, 20]
    r2 = data[t - WINDOW_SECONDS:t + WINDOW_SECONDS + 1, 21]

    # The selected case is defined by an R1 transition 11 -> 1 at t=0,
    # while the target R2 annotation remains at 11 throughout this window.
    if int(data[t - 1, 20]) != 11 or int(data[t, 20]) != 1:
        raise ValueError("Input does not reproduce the selected R1 11 -> 1 transition at 03:54:45")
    if not np.all(r2 == 11):
        raise ValueError("R2 is not code 11 throughout the selected ±60-second window")

    flip_offsets = np.arange(-60, 60)  # half-open interval [-60, 60)
    flip_matrix = data[t + flip_offsets, :20] != data[t + flip_offsets - 1, :20]
    flip_records: list[dict[str, int | str]] = []
    for offset_index, offset in enumerate(flip_offsets):
        for sensor_idx in np.flatnonzero(flip_matrix[offset_index]):
            flip_records.append({
                "offset_sec": int(offset),
                "sensor": f"S{sensor_idx + 1:02d}",
                "from_state": int(data[t + offset - 1, sensor_idx]),
                "to_state": int(data[t + offset, sensor_idx]),
            })

    bins = [(-60, -30), (-30, 0), (0, 30), (30, 60)]
    binned_counts = np.zeros((20, 4), dtype=int)
    for bin_idx, (lo, hi) in enumerate(bins):
        selected = (flip_offsets >= lo) & (flip_offsets < hi)
        binned_counts[:, bin_idx] = flip_matrix[selected].sum(axis=0)
    aggregate = binned_counts.sum(axis=0).astype(int).tolist()

    fig = plt.figure(figsize=(14.5, 9.0), constrained_layout=False)
    gs = GridSpec(3, 1, figure=fig, height_ratios=[1.1, 1.1, 5.2], hspace=0.16,
                  top=0.90, bottom=0.13, left=0.105, right=0.97)
    axes = [fig.add_subplot(gs[i, 0]) for i in range(3)]
    fig.suptitle("One-second trace around a selected other-resident-associated false positive",
                 fontsize=16, fontweight="bold", y=0.965)

    for ax, values, label in [(axes[0], r1, "R1 annotation"), (axes[1], r2, "R2 annotation")]:
        ax.step(offsets_state, values, where="post", linewidth=2.5, color="#1f5a7a")
        ax.set_ylabel(label, fontsize=10, rotation=0, ha="right", va="center", labelpad=22)
        ax.set_xlim(-60.5, 60.5)
        ax.set_xticks(np.arange(-60, 61, 10))
        ax.grid(axis="x", alpha=0.22)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        unique_codes = sorted(np.unique(values).tolist())
        ax.set_yticks(unique_codes)
        pad = max(0.6, (max(unique_codes) - min(unique_codes)) * 0.12)
        ax.set_ylim(min(unique_codes) - pad, max(unique_codes) + pad)
        ax.tick_params(axis="y", labelsize=9)
        ax.axvline(0, color="#b23a48", linestyle="--", linewidth=1.7)

    axes[0].annotate("11 → 1 at t = 0", xy=(0, 1), xytext=(8, 5), textcoords="offset points",
                     fontsize=9, color="#8d2733",
                     bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.9))
    axes[1].text(0.02, 0.80, "code 11 throughout ±60 s", transform=axes[1].transAxes,
                 fontsize=9, color="#334155", va="top",
                 bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#cbd5e1", alpha=0.95))

    ax = axes[2]
    cmap = ListedColormap(["#f1f4f7", "#126782"])
    ax.imshow(states, aspect="auto", interpolation="nearest", origin="upper",
              extent=(-60.5, 60.5, 20.5, 0.5), cmap=cmap, vmin=0, vmax=1)
    ax.set_yticks(np.arange(1, 21))
    ax.set_yticklabels([f"S{i:02d}" for i in range(1, 21)], fontsize=8)
    ax.set_xticks(np.arange(-60, 61, 10))
    ax.set_xlim(-60.5, 60.5)
    ax.set_ylabel("Shared sensor channel", fontsize=10)
    ax.set_xlabel("Seconds relative to model-prediction / R1 annotation-transition second", fontsize=10)
    ax.grid(axis="x", color="#94a3b8", alpha=0.35, linewidth=0.5)
    ax.axvline(0, color="#b23a48", linestyle="--", linewidth=1.7)
    for record in flip_records:
        sensor_idx = int(str(record["sensor"])[1:])
        ax.scatter(int(record["offset_sec"]), sensor_idx, s=34, marker="o",
                   facecolors="#f59e0b", edgecolors="#1f2937", linewidths=0.55, zorder=4)
    legend_handles = [
        Patch(facecolor="#f1f4f7", edgecolor="#94a3b8", label="0 (inactive)"),
        Patch(facecolor="#126782", edgecolor="#94a3b8", label="1 (active)"),
        Patch(facecolor="#f59e0b", edgecolor="#1f2937", label="State flip"),
    ]
    ax.legend(handles=legend_handles, loc="lower right", ncol=3, fontsize=8, frameon=True)

    flip_text = ", ".join(
        f"{sensor}: " + ",".join(f"{int(rec['offset_sec']):+d}" for rec in flip_records if rec["sensor"] == sensor) + " s"
        for sensor in sorted({str(r["sensor"]) for r in flip_records})
    )
    fig.text(0.105, 0.072,
             f"121 one-second observations (03:53:45–03:55:45). {len(flip_records)} sensor flips: {flip_text}.",
             fontsize=9.2, ha="left")
    fig.text(0.105, 0.035,
             "Sensor channels are household-shared; this trace does not establish resident ownership, causation, or physical-activity ground truth.",
             fontsize=8.6, ha="left", color="#475569")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=280, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return flip_records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="Local HouseA DAY_28.txt path")
    parser.add_argument("--figure", required=True, type=Path, help="Output PNG path")
    parser.add_argument("--summary", required=True, type=Path, help="Output JSON summary path")
    args = parser.parse_args()

    if not args.input.is_file():
        raise FileNotFoundError(args.input)
    data = load_and_validate(args.input)
    flips = create_figure(data, args.figure)

    t = EVENT_SECOND_OF_DAY
    bin_names = ["[-60,-30)", "[-30,0)", "[0,30)", "[30,60)"]
    offsets = np.arange(-60, 60)
    flip_matrix = data[t + offsets, :20] != data[t + offsets - 1, :20]
    by_sensor = {}
    totals = [0, 0, 0, 0]
    for s in range(20):
        values = []
        for b, (lo, hi) in enumerate([(-60, -30), (-30, 0), (0, 30), (30, 60)]):
            sel = (offsets >= lo) & (offsets < hi)
            count = int(flip_matrix[sel, s].sum())
            values.append(count)
            totals[b] += count
        if sum(values):
            by_sensor[f"S{s+1:02d}"] = values

    summary = {
        "purpose": "One-second raw-trace verification for the preselected descriptive false-positive case.",
        "selection_rule": "Among primary selected indirect-temporal ExtraTrees false positives, require other_resident_only within ±60 seconds and exact coincidence with the other-resident annotation transition (distance 0 seconds); select the event with the largest distance to the target resident's nearest annotation transition, with deterministic tie-break by house, stream, test day, and second of day.",
        "detector_id": "indirect_extratrees_temporal_sensor_history",
        "prediction_variant": "causal_debounce_selected",
        "input": {
            "user_supplied_local_file": args.input.name,
            "house_day_designation": "HouseA DAY_28.txt (as supplied by the user)",
            "sha256": sha256_file(args.input),
            "nonempty_rows": int(data.shape[0]),
            "columns": int(data.shape[1]),
            "sensor_columns": "20 binary fields",
            "annotation_columns": "two integer fields, R1 then R2",
        },
        "case": {
            "house": "HouseA",
            "target_resident_stream": "R2",
            "other_resident_stream": "R1",
            "day": 28,
            "second_of_day_zero_based": t,
            "time_of_day": "03:54:45",
            "daily_row_one_based": t + 1,
            "test_relative_second_zero_based": 3 * SECONDS_PER_DAY + t,
            "prediction_score": 1.0,
            "nearest_target_transition_distance_sec": 5788,
            "nearest_other_transition_distance_sec": 0,
            "other_transition_minus_prediction_sec": 0,
            "exp15_pair_id": "P00449",
            "r1_annotation_before_event": int(data[t - 1, 20]),
            "r1_annotation_at_event": int(data[t, 20]),
            "r2_annotation_values_inclusive_pm60": sorted(np.unique(data[t-60:t+61, 21]).tolist()),
            "r2_annotation_stable_for_pm60": bool(np.all(data[t-60:t+61, 21] == 11)),
        },
        "one_second_window": {
            "start_time": "03:53:45",
            "end_time": "03:55:45",
            "observations_inclusive": 121,
            "sensor_flip_count": len(flips),
            "sensor_flip_events": flips,
            "bin_order": bin_names,
            "bin_aggregate_counts": totals,
            "active_sensor_bin_counts": by_sensor,
        },
        "limits": [
            "The supplied file is used locally for this case study and is not included in the reproducibility bundle.",
            "The row-ordered file has no per-row timestamp field; the 1-Hz timing follows the dataset's one-row-per-second convention.",
            "Sensor channels are shared household observations and cannot be attributed to either resident.",
            "This single descriptive example does not establish causation, co-presence, or independently verified physical-activity transitions.",
            "Prior Exp14/15 detector and event-selection results are not retrained by this trace script.",
        ],
    }
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(f"Validated {data.shape[0]} rows × {data.shape[1]} fields")
    print(f"R1 annotation: {data[t-1,20]} -> {data[t,20]} at 03:54:45; R2 remains 11 across ±60 s")
    print(f"Sensor flips: {len(flips)}; 30-second bins: {totals}")
    print(f"Figure: {args.figure}")
    print(f"Summary: {args.summary}")


if __name__ == "__main__":
    main()
