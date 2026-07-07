# Data Format — plugging in your own observations

To reuse the method on a new site, you only need to produce three aligned arrays
(one row per 2-minute sample) and feed them to the same day-grouped pipeline (see
`train_example.py`). No specific file format is required — NumPy arrays suffice.

## Required arrays

| Array | Shape | Meaning |
|---|---|---|
| `X` | (N, 18) | the 18 near-surface scalar features below (float; NaN allowed, imputed to 0 after fold-internal scaling) |
| `vis` | (N,) | visibility ground truth in **metres** (fog label = `vis < 1000`) |
| `groups` | (N,) | **calendar-day id** for each sample (the leakage-free grouping key; cross-midnight events kept in one group) |

Optional — **described for reuse, not shipped in this package.** The vertical
profiles are institution-restricted near-raw observations and are not
redistributed here; the schema is documented so you can build the deep-model
inputs from your own site's data.

| Array | Shape | Meaning |
|---|---|---|
| `mwr_prof` | (N, 83, 4) | radiometer profiles, channels = (T, RH, LWC, VD), 83 height layers |
| `radar_prof` | (N, 50, 2) | radar profiles, channels = (Z, LDR), 50 range gates (30 m to 1500 m) |
| `mwr_ok`, `radar_ok` | (N,) | boolean validity flags; missing segments are masked, never imputed |
| `heights` | (83,) | profile heights in metres |

## The 18 scalar features (`feature_names`, exact order)

From the microwave radiometer CP product:

```
SurTem            surface temperature
SurHum            surface humidity
SurPre            surface pressure
Tir               infrared (cloud-base) brightness temperature
Rain              rain flag/indicator
CloudBase         cloud-base height
Vint              integrated water vapour
Lqint             integrated cloud liquid water (= liquid water path, LWP)
RH0               near-surface relative humidity
RH_mean_0_250m    mean RH, 0–250 m
RH_mean_250_500m  mean RH, 250–500 m
T0                near-surface temperature
dT_250            temperature difference to 250 m (inversion indicator)
dT_500            temperature difference to 500 m (inversion indicator)
LWC_mean_0_250m   mean liquid-water content, 0–250 m
LWC_mean_0_500m   mean liquid-water content, 0–500 m
LWC_max_0_1000m   max liquid-water content, 0–1000 m
VD0               near-surface water-vapour density
```

These encode the near-surface saturation, low-level inversion, and low-level
liquid water that drive fog onset — an inherently low-dimensional signal, which
is why a compact model suffices.

## Labels / events
- Fog is defined per the WMO standard: horizontal visibility < 1 km.
- Fog **events** (for event-level scoring) are reconstructed from continuous
  per-minute visibility: 10-min visibility < 1 km, persisting ≥ 10 min,
  de-spiked by requiring segment-mean visibility < 1 km, merging gaps ≤ 60 min.
- A worked set of 71 reconstructed events is in `artifacts/vis_events.xlsx`
  (columns: start_time, end_time, duration_min, …; Beijing time).

## A ready-made example
`artifacts/model_dataset_scalars.npz` contains the shipped reuse subset:
keys `X18` (N, 18), `vis` (N,), `groups` (N, day id), `vis_ok`, `mwr_ok`,
`feature_names`. `train_example.py` consumes it directly to retrain the compact
main model under the leakage-free day-grouped protocol. (The vertical-profile
arrays in the table above are intentionally omitted — see the note there.)
