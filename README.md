# Calibrated Probabilistic Sea-Fog Nowcasting

Reference implementation and reproducibility package for the paper:

> C. Liu, Q. Zhang, Y. Wei, C. Zhang, H. Chen, and D. Wang.
> *Calibrated Probabilistic Nowcasting of Coastal Sea Fog from Co-Located
> Microwave Radiometer and Millimeter-Wave Cloud Radar Observations.*
> Atmosphere, 2026.

This repository provides the code, the derived data, and the per-sample model
predictions needed to (i) reproduce every performance number reported in the paper
and (ii) retrain the compact nowcasting model on the released feature set. It does
not require the raw observations, which are restricted (see
[Data availability](#data-availability)).

## Overview

Given ground-based microwave-radiometer and, optionally, millimeter-wave
cloud-radar observations at a coastal station, the model outputs a calibrated
probability that fog (horizontal visibility below 1 km) occurs at lead times of
0–3 h, together with a single-stage operational alarm. Evaluation follows a
leakage-free, day-grouped cross-validation protocol with out-of-group isotonic
probability calibration. Model inputs, outputs, and limitations are described in
[`MODEL_CARD.md`](MODEL_CARD.md).

## Installation

```bash
pip install -r requirements.txt
```

Python ≥ 3.9 with NumPy, SciPy, scikit-learn, pandas, and openpyxl; matplotlib is
used only to regenerate the figures. No GPU is required.

## Reproducing the reported results

```bash
python verify_performance.py
```

This recomputes the discrimination, calibration, severity, and hard-regime metrics
from the released per-sample out-of-fold predictions and compares each with the
value reported in the paper.

| Metric | Source | Reported value |
|---|---|---|
| Fog-state ROC-AUC, 0–3 h | `artifacts/oof.npz`, `fogcast_result.json` | 0.95–0.97 |
| Onset-AUC at 3 h | `artifacts/fogcast_result.json` | ≈ 0.94 |
| Probability calibration (ECE, raw → isotonic) | `artifacts/oof.npz` | 0.065 → 0.007 |
| Single-stage alarm hit rate (hold-out) | `artifacts/replay_report_raw.json` | 0.84 |
| Severity macro-F1 (compact model / best fusion) | `artifacts/fogvis_oof.npz` | 0.486 / 0.503 |
| Hard-regime (RH₀ ≥ 95%) fog-CSI (fusion / MWR-only / scalar) | `artifacts/fogvis_oof.npz` | 0.302 / 0.271 / 0.250 |

## Retraining the compact model

```bash
python train_example.py
```

This trains the compact 18-feature model under the same day-grouped protocol on
`artifacts/model_dataset_scalars.npz` and reports day-grouped cross-validated skill.
To apply the method at another station, replace the feature, label, and group
arrays as described in [`DATA_FORMAT.md`](DATA_FORMAT.md).

## Regenerating the figures

```bash
python make_figures.py
```

This writes the five artifact-derived figures to `figures/`. The site map and the
case-study panel are omitted because they require the raw station observations.

## Repository layout

```
seafog_nowcast/
├── README.md                 # this file
├── MODEL_CARD.md             # inputs, outputs, metrics, intended use, limitations
├── DATA_FORMAT.md            # input schema for applying the method to new data
├── LICENSE                   # MIT (code); data-use note
├── CITATION.cff              # citation metadata
├── requirements.txt
├── verify_performance.py     # recompute the reported metrics from the predictions
├── train_example.py          # retrain the compact model under day-grouped CV
├── make_figures.py           # regenerate the artifact-derived figures
├── seafog/                   # reference implementation: models, calibration, metrics, splits
├── artifacts/                # per-sample predictions and derived data
│   ├── oof.npz               #   out-of-fold fog probabilities (raw + calibrated) and labels
│   ├── fogvis_oof.npz        #   per-sample visibility-severity predictions (six models)
│   ├── model_dataset_scalars.npz  # 18 near-surface scalar features, visibility, day groups
│   ├── fogcast_result.json   #   multi-lead ROC-AUC, onset-AUC, Brier score
│   ├── fogvis_result.json    #   severity macro-F1, hard-regime CSI, bootstrap intervals
│   ├── replay_report_raw.json #  single-stage alarm scorecard (hit rate, first-alert lead)
│   ├── label_swap_controlled.json  # label-set comparison for the alarm evaluation
│   ├── vis_analysis.json     #   visibility ground-truth analysis and event reconstruction
│   └── vis_events.xlsx       #   71 reconstructed fog events
└── figures/                  # the five artifact-derived figures (300 dpi)
```

The `seafog/` package is the reference implementation of the method — the models
(`FogVisNet`, `FogCast`), the leakage-free evaluation pipeline (day-grouped
splitting, out-of-group isotonic calibration, metrics), and the alarm state
machine. The runnable scripts above reproduce the paper's results using only NumPy
and scikit-learn and do not depend on this package.

## Data availability

The raw observations (microwave-radiometer profiles, cloud-radar profiles, and
per-minute visibility records) were provided by the Xiaoyangshan National Basic
Meteorological Station (Shanghai Meteorological Service) under operational data-use
restrictions and are not redistributed here; they are available from the
corresponding author on reasonable request and with the data provider's permission.

The vertical profiles are not included, as they constitute near-raw restricted
observations. The released reuse dataset (`model_dataset_scalars.npz`) therefore
contains only the 18 aggregated near-surface scalar features, which are sufficient
to retrain the compact model and reproduce the study's central finding. Reproducing
the reported metrics requires no feature data at all — only the per-sample
predictions in `oof.npz` and `fogvis_oof.npz`.

## License

The code is released under the MIT License (see [`LICENSE`](LICENSE)). The derived
data in `artifacts/` are provided for research reproducibility and reuse; the
underlying raw observations remain subject to the data provider's policy.

## Citation

If you use this software or the derived data, please cite the accompanying article;
see [`CITATION.cff`](CITATION.cff).
