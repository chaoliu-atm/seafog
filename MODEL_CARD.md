# Model Card — Sea-Fog Calibrated Probabilistic Nowcaster

## Summary
A leakage-free, probability-calibrated nowcasting model that predicts coastal
sea fog (visibility < 1 km) from co-located ground-based remote sensing, at lead
times of 0–3 h, and packages the output into a single-stage operational alarm.

## Intended use
- Short-range (0–3 h) point-station fog probability and onset warning at a coastal site.
- Decision support where an operating point is chosen by miss/false-alarm cost.
- **Not** intended for areal fog mapping (use scanning radar/satellite) or for sites
  whose climatology differs markedly from the training site without re-training.

## Models (increasing complexity)
| Model | Input | Role |
|---|---|---|
| **Compact MLP** (main) | 18 near-surface scalar features | operational nowcaster; best simplicity/skill trade-off |
| **FogVisNet** | MWR profiles (T/RH/LWC/VD×83) + radar (Z/LDR×50) + validity mask | mask-aware mid-fusion; tests value of vertical structure & radar |
| **FogCast** | look-back window of 2-min scalar features | causal temporal net; tests value of temporal trajectory |
| Persistence | current fog state | meteorological baseline |

## Inputs
- 18-D near-surface thermodynamic/humidity scalars from a microwave radiometer
  (see `DATA_FORMAT.md` for the exact list), and/or full vertical profiles.
- Sample unit: one 2-minute radiometer record. Realistic fog base rate ≈ 1.8%
  (no near-balancing).

## Outputs
- Calibrated P(10-min mean visibility < 1 km) at h ∈ {0,30,60,90,120,180} min.
- Onset probability (currently clear → fog later).
- Single-stage alarm: event hit / miss, first-alert lead time.

## Performance (leakage-free, out-of-fold; recomputable via `verify_performance.py`)
- Fog-state **ROC-AUC 0.95–0.97** across 0–3 h; **onset-AUC ~0.94 at 3 h**.
- Probabilities **well calibrated**: ECE 0.065 → **0.007** after isotonic calibration.
- Single-stage alarm: event hit rate **0.88** (calibration) / **0.84** (out-of-time hold-out);
  median first alert **~3.1 h** ahead; ~6 false-alarm segments/month, mostly genuine mist/near-fog.
- Severity macro-F1 (joint subset): compact MLP **0.486 ± 0.034**; best deep (hybrid) 0.503 ± 0.027
  (difference not significant, sign-test p = 1.0).
- Near-saturated hard regime (RH0 ≥ 95%): fusion fog-CSI **0.302** vs MWR-only 0.271 / MLP 0.250
  (positive point estimate; event-level bootstrap CI includes 0).

## Evaluation protocol
Day-grouped 5-fold cross-validation (no day in both train/val), fold-internal
standardization, out-of-group isotonic calibration, alarm parameters frozen on
the 2025 calibration period and replayed on the 2026 out-of-time hold-out.

## Limitations
- Single station, single fog-season scale of independent events; the hard-regime
  radar gain is positive but **not yet statistically significant**.
- Most false alarms fall on the fog vs light-fog/haze boundary near the 1 km
  threshold; graded-visibility labels would refine them.
- Calibration/operating point are site-specific; re-train and re-calibrate for a
  new station as local observations accumulate.

## Ethical / operational note
This is decision-support, not an autonomous warning system; an operating point
should be chosen jointly with forecasters according to local cost of misses vs
false alarms.
