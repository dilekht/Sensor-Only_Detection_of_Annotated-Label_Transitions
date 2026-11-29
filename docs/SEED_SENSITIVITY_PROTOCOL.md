# Multi-seed sensitivity protocol for Experiments 12–13

## Current execution status

**Not executed.** The available project workspace currently contains only the user-supplied `HouseA/DAY_28.txt` raw daily recording. That file supports the Figure 7 case study, but it is not sufficient to reconstruct the four resident streams, their training data (days 1–18), validation data (days 19–24), and test data (days 25–30). A valid refit requires all 60 original daily files: 30 days for each of HouseA and HouseB.

The saved Experiment 12 and 13 JSON files describe the original single-seed runs. They do not contain the complete training feature matrices or all raw probability/activity predictions needed to retrain under new random seeds. They must not be relabelled as repeated runs. No new model fit or seed-stability estimate has been produced in this workspace.

## Planned analysis

The supplied runner and aggregator provide a reproducible execution path once all 60 files are available through the authorized dataset access route.

The fixed, predeclared seed set is:

`42, 123, 2026, 3407, 2718, 57721, 65535, 104729, 314159, 8675309`

Seed 42 reproduces the seed value used in the existing primary experiment. The other nine values provide independent algorithmic/sampling reruns while keeping the dataset partition and all non-random hyperparameters fixed.

For each seed, the driver performs these steps in order:

1. Run Experiment 12 with the same chronological split (training days 1–18, validation days 19–24, test days 25–30), feature families, ExtraTrees settings, and 25:1 stratified negative-sampling rule. The script resamples training negatives and refits the direct detector; it selects the direct probability thresholds from validation data for that seed.
2. Run Experiment 13 with the corresponding Experiment 12 JSON for the same seed. It resamples the indirect training observations and refits the activity classifiers; it selects each feature-family debounce duration from validation data for that seed.
3. Evaluate the resulting frozen, per-seed operating points on the unchanged test period. No test-period parameter selection is performed.

This design estimates sensitivity to the random sampling/model state **conditional on the fixed ARAS split and fixed model configuration**. It does not estimate between-household generalization and does not replace the household-day bootstrap analysis.

## Reported quantities

At the primary ±60-second tolerance, the aggregation script reports for each seed, method, and feature family:

- pooled event precision, recall, and micro-F1;
- the unweighted arithmetic mean of the four resident-stream event F1 values;
- match-weighted mean absolute event offset;
- selected direct probability threshold or indirect debounce duration; and
- validation mean-stream F1 used to select the operating point.

It also reports paired, within-seed direct-minus-indirect differences for each matched feature family and per-stream metrics. Across-seed summaries contain the mean, sample standard deviation, median, interquartile range, minimum, and maximum. These are **descriptive seed-spread summaries**, not confidence intervals.

The aggregator checks that both experiment reports pass their internal integrity audits, use the intended split, and contain all four streams. It refuses to silently treat missing or invalid runs as completed.

## Implementation smoke test

The aggregator was smoke-tested against the existing saved seed-42 Experiment 12 and Experiment 13 JSON reports with the expected seed count deliberately set to one. It correctly parsed the reports, checked their integrity/split/stream structure, and wrote the summary tables. This tests only the aggregation code path; it did not refit either model, add a new seed, or test the PowerShell runner on Windows. The smoke-test result is recorded in `results/seed_sensitivity_execution_status.json` and must not be cited as seed-stability evidence.

## Execution

From the project root on Windows, after placing the authorized 60 daily recordings in `datasets/ARAS/HouseA` and `datasets/ARAS/HouseB`:

```powershell
.\scripts\17_run_seed_sensitivity.ps1 -DataRoot ".\datasets\ARAS" -OutputRoot ".\results\seed_sensitivity" -Experiment10Json ".\results\aras10_complete_analysis.json"

py -3.11 .\scripts\18_summarize_seed_sensitivity.py --runs-root ".\results\seed_sensitivity" --output-dir ".\results\seed_sensitivity\summary"
```

The driver checks for all 60 expected file paths before starting. It runs each seed sequentially and stops on a failed experiment. The aggregator exits with a non-zero code if any expected seed is missing or invalid. Do not add the raw daily recordings to the public archive unless the provider's terms explicitly permit redistribution.

## Interpretation and manuscript handling

Until all ten seeds finish successfully and the integrity audit passes for every run, retain the current manuscript statement that multi-seed stability was not evaluated. Do not claim that the single-seed results are stable. If completed, report seed-level spread alongside (not in place of) the fixed-split main result, and keep the household/day bootstrap intervals conceptually separate from across-seed variability.
