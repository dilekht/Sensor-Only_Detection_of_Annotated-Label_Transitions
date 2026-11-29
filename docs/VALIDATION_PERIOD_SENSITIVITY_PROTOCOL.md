# ARAS validation-period sensitivity protocol

## Research question

Do the validation-selected direct probability thresholds and indirect causal debounce durations remain similar when selected from different chronological portions of the same validation block?

## Why this design

The primary split is training days 1–18, validation days 19–24, and test days 25–30. A conventional alternative split such as training 1–12 / validation 13–18 / test 19–30 would change the amount of training data and the test period at the same time. A difference in test metrics could then not be attributed specifically to the validation period.

Instead, this sensitivity analysis keeps the training partition, test partition, fitted-model seed, and model configurations fixed, and changes only the validation window used for operating-point selection:

| Run | Training | Validation for parameter selection | Test |
|---|---|---|---|
| Primary | Days 1–18 | Days 19–24 | Days 25–30 |
| Early-window sensitivity | Days 1–18 | Days 19–21 | Days 25–30 |
| Late-window sensitivity | Days 1–18 | Days 22–24 | Days 25–30 |

Days outside a run's validation window but before the fixed test start are not used for supervised fitting or operating-point selection in that run. Their sensor observations remain part of chronological history available to causal features at later seconds. Their annotation labels are not used as model inputs.

## What is held fixed

- Four resident streams (HouseA/R1, HouseA/R2, HouseB/R1, HouseB/R2).
- Training days 1–18 and the same deterministic training sampling.
- Random seed 42 for both Experiment 12 and Experiment 13.
- ExtraTrees architecture, feature families, negative-sampling ratio, multiclass sampling cap, and event-matching code.
- Test days 25–30, the ±60-second primary event tolerance, and all reported metric definitions.

## What changes

- Experiment 12 selects each direct model's probability threshold on the selected validation window using the global unweighted mean of the four stream-level event F1 values at ±60 seconds (ties choose the higher threshold).
- Experiment 13 selects each indirect feature family's causal debounce duration on that same validation window using the corresponding four-stream mean event F1 criterion (ties choose the shorter duration).
- The selected parameters are then frozen and applied to the unchanged test days 25–30.

The models are refitted with the same training records and same seed for each sensitivity run. The resulting training-sample summaries should be identical across runs; the aggregator checks this. The model fit and predictions should therefore be deterministic under the recorded environment, with the principal experimental difference being the validation data used for selection.

## Outputs and checks

For each validation window, the scripts write complete Experiment 12 and Experiment 13 JSON reports. The aggregator checks:

1. Training, validation, and test day metadata match the intended windows.
2. Both experiment integrity audits pass.
3. The same direct and indirect training-sample summaries recur in all three runs.
4. Experiment 13 references the matching Experiment 12 report.
5. The selected threshold/debounce values and test metrics at ±60 seconds reconcile with the source JSONs.

The aggregator writes `validation_window_selected_parameters.csv`, `validation_window_test_metrics.csv`, `validation_window_integrity.csv`, and `validation_period_sensitivity_summary.json`.

## Interpretation

This is a small, descriptive validation-window sensitivity analysis, not a statistical estimate of all possible validation periods. The two alternative windows each contain three days, while the primary window contains six days; shorter windows may yield noisier parameter selection. The same held-out test period is used throughout, and test labels are not used to select parameters. No population-level generalization claim is made beyond the two ARAS households and four resident streams.

All predictions concern resident-specific ARAS annotated-label transitions. They do not establish independently verified physical activity boundaries.

## Execution

Run from the project root after all 60 authorized daily files are present:

```powershell
.\scripts\19_run_validation_period_sensitivity.ps1 `
  -DataRoot .\datasets\ARAS `
  -BaselineExp12Json .\results\aras12_complete_analysis.json `
  -BaselineExp13Json .\results\aras13_controlled_direct_vs_indirect_extratrees.json `
  -OutputRoot .\results\validation_period_sensitivity
```

The runner fails before model fitting if any of the 60 required daily files is missing. After both alternative windows complete, it invokes the aggregator. If using a shell other than Windows PowerShell, run Experiment 12 and Experiment 13 with the same split arguments directly, then run `20_summarize_validation_period_sensitivity.py`.
