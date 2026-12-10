# Sensor-Only Detection of Annotated-Label Transitions in Multi-Resident Smart Homes: An ARAS Study

## Overview

This repository contains the analysis code, experiment protocols, and selected aggregate results associated with the study:

**Evaluating Sensor-Only Detection of Annotated-Label Transitions in Multi-Resident Smart Homes: An ARAS Study**

The study investigates whether ambient binary sensor observations can detect transitions in resident-specific activity annotations in the ARAS smart-home dataset.

The central objective is to evaluate the detection of **annotated-label transitions**, not to claim independent verification of actual physical activity boundaries.

## Research scope

The study distinguishes four concepts:

1. **Sensor events:** changes in ambient sensor states.
2. **Annotated-label transitions:** changes between consecutive activity labels in a resident's annotation stream.
3. **Physical activity transitions:** actual changes in residents' physical activities, which are not independently verified by the ARAS annotations.
4. **Model-detected transitions:** transitions predicted by sensor-based detection models.

This distinction is essential when interpreting event-detection performance.

## Dataset

The study uses the ARAS multi-resident smart-home dataset, comprising two instrumented houses, two resident annotation streams per house, and 30 daily recordings per house.

The recordings contain 20 binary ambient sensor channels and two resident-specific annotation columns.

The experimental organization uses chronological partitions:

- Training: Days 1–18
- Validation: Days 19–24
- Testing: Days 25–30

The original ARAS recordings are not included in this repository. Researchers must obtain the dataset through its official access process and comply with the provider's applicable terms.

## ARAS dataset attribution and redistribution notice

This research uses the **ARAS Human Activity Dataset**. We acknowledge the original dataset authors for making the dataset available for research.

**Original dataset publication:**

H. Alemdar et al., "ARAS Human Activity Datasets in Multiple Homes with Multiple Residents," *7th International Conference on Pervasive Computing Technologies for Healthcare*, 2013, pp. 232–235.

DOI: https://doi.org/10.4108/ICST.PERVASIVEHEALTH.2013.252120

Written confirmation received from Hande Alemdar on **1 December 2026** states that there is no objection to publicly distributing aggregate statistical results derived from ARAS and independently developed analysis scripts under the MIT License, subject to the following restrictions:

- The original ARAS dataset and raw recordings must not be redistributed.
- Individual sensor traces and event-level records must not be redistributed, directly or indirectly.
- The MIT License applies exclusively to independently developed source code in this repository.
- The MIT License does not apply to the original ARAS dataset and does not grant a separate reuse license for the aggregate results.

No original ARAS recordings, individual sensor traces, or event-level records are included in this repository.

Users seeking access to the original dataset must obtain it through the official ARAS access channels and comply with the applicable dataset terms and conditions.

Official ARAS project page: https://www.cmpe.boun.edu.tr/aras/

## Experimental analysis

The research includes a sequence of analyses covering:

- Dataset and annotation auditing.
- Activity episodes and annotated-label transition statistics.
- Sensor-event associations around annotated-label transitions.
- Isolated and non-isolated transition analyses.
- Resident-specific activity classification.
- Temporal sensor-feature construction.
- Direct transition detection.
- Comparison of direct and indirect detection strategies.
- False-positive categorization and cross-resident association.
- Sensor-context analysis of selected false positives.
- Qualitative examination of a selected event.

The experiments investigate both event-level detection and the limitations of interpreting sensor-only predictions.

## Evaluation principles

Point-level accuracy is not considered sufficient for evaluating rare transition events.

The analysis therefore emphasizes event-level precision, recall, F1-score, timing offsets, and comparisons across resident streams.

Event matching uses chronological one-to-one matching under a specified temporal tolerance. A successful timing match does not establish that the predicted activity transition has the correct from/to activity codes.

The direct binary transition detector does not itself predict activity-pair labels. Activity-pair accuracy is therefore not treated as a measured outcome of that detector.

## Repository contents

The repository contains:

- `scripts/` — analysis and experiment scripts.
- `results/` — selected aggregate result summaries.
- `docs/` — experiment protocols and methodological documentation.
- `metadata/` — manifests and release metadata.
- `CITATION.cff` — citation information.
- `LICENSE.md` — software license.

The contents of each directory should be checked against the published release before relying on a particular experiment or result.

## Reproducibility

The original analysis environment used Python 3.11, NumPy, and scikit-learn on Windows 11.

Exact historical package versions and complete hardware specifications were not recorded. Consequently, exact environment reproduction cannot currently be guaranteed.

The analysis scripts use chronological data partitions and causal sensor features. Researchers should consult the experiment-specific protocols before running individual analyses.

The original daily recordings must be obtained separately. Their absence from this repository is intentional.

Multi-seed and alternative-validation-period sensitivity analyses are separate robustness requirements and must not be interpreted as completed unless their corresponding results are explicitly included in a release.

## Interpretation and limitations

The results concern the detection of transitions in ARAS resident-specific annotated-label streams.

They do not establish independently verified physical activity boundaries.

Ambient sensor channels are shared household observations and cannot automatically be attributed to a particular resident.

Cross-resident associations are descriptive and do not establish causality, sensor ownership, or physical co-presence.

The dataset contains only two homes; results should not be interpreted as evidence of generalization to all multi-resident smart homes.

## Authors

**Tahar Dilekh**  
LAMIE Laboratory, Computer Science Department, University of Batna 2, Batna, Algeria  
ORCID: [0000-0003-3770-8603](https://orcid.org/0000-0003-3770-8603)

**Ayoub Mokeddem**  
Computer Science Department, University of Batna 2, Batna, Algeria  
ORCID: [0000-0003-1702-4036](https://orcid.org/0000-0003-1702-4036)

## Software license

The independently developed source code in this repository is distributed under the MIT License, as stated in `LICENSE.md`.

**The MIT License applies exclusively to our independently developed code.** It does not apply to the original ARAS dataset, third-party materials, or the aggregate results derived from ARAS. No separate reuse license for the aggregate results is granted by the permission described above.

## Citation

Please cite the original ARAS dataset publication when using the dataset:

H. Alemdar et al., "ARAS Human Activity Datasets in Multiple Homes with Multiple Residents," *7th International Conference on Pervasive Computing Technologies for Healthcare*, 2013, pp. 232–235.  
https://doi.org/10.4108/ICST.PERVASIVEHEALTH.2013.252120

Please also cite the associated research publication when available.

Repository citation metadata is provided in `CITATION.cff`. A version-specific DOI will be added after the first approved Zenodo archive has been published.

## Repository

https://github.com/dilekht/Sensor-Only_Detection_of_Annotated-Label_Transitions
