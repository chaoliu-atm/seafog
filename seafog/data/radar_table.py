"""Radar feature-table builder: map a list of sample timestamps to a (profile, feature) table.

The input is a sorted list of sample timestamps ts (unix seconds, UTC).
Timestamps are bucketed by Beijing-time date and processed day by day via
`seafog.io.radar_bin.read_day`, which reads the millimeter-wave cloud radar
data. For each sample timestamp, all radials within a +/-half_window_s window
are taken, a per-gate nanmedian of Z/LDR yields a profile, which is then
compressed into a 15-dimensional statistical feature vector.

Channel selection: in some 2026 files the V/W channels are all zero (suspected
channel degradation), so the features use only Z and LDR.

Geometry features (geom_ prefix, placed at the end of the feature vector)
capture missing-data geometry such as "valid-layer fraction / echo top-base".
They are provided so callers can run ablations with and without geometry
features. A known lesson is that such features can form a leakage shortcut
strongly correlated with fog days, so they must be separable and removable
on their own.

Per-day results are cached to {out_dir}/cache/{date}.npz to support resuming
after interruption; once all dates are done, a combined
{out_dir}/radar_table.npz is written.
"""

from __future__ import annotations

import os
import time
import warnings
from datetime import datetime, timezone

import numpy as np

from ..io.radar_bin import read_day
from ..io.timez import bjt_date_key

# Gate spacing (m), consistent with the height returned by read_day
# (starting at 30 m, in 30 m steps)
BIN_M = 30.0
# Profile channels (column order); only Z and LDR are used
# (V/W are all zero in some 2026 files and unreliable)
PROFILE_CHANNELS: tuple[str, ...] = ("Z", "LDR")
# Upper height limit (m) for low300_mean: 30~300 m, 10 layers total
LOW_M = 300.0

_STAT_SUFFIXES = ("valid_mean", "valid_std", "valid_min", "valid_max", "p50", "low300_mean")

#: Feature-name table, aligned position-by-position with the radar_features output.
#: The last 3 have a geom_ prefix and are missing-data geometry features
#: (fraction / echo top-base), so an entire group can be stripped for ablation.
RADAR_FEATURE_NAMES: list[str] = [
    f"{ch}_{suf}" for ch in PROFILE_CHANNELS for suf in _STAT_SUFFIXES
] + ["geom_cov_Z", "geom_echo_top", "geom_echo_base"]

# Default data roots: an in-project directory and the raw archive (same content,
# first match wins). The raw archive path is resolved by seafog.datapaths via the
# SEAFOG_DATA_ROOT environment variable.
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
from ..datapaths import RADAR_ROOT as _RADAR_ROOT  # noqa: E402
DEFAULT_ROOTS: list[str] = [
    os.path.join(_REPO_ROOT, "dataset_v2"),
    _RADAR_ROOT,
]


def _n_bins(h_max_m: float) -> int:
    """Number of gates from 30 to h_max_m (30 m spacing): h_max_m=1500 -> 50."""
    return int(round(h_max_m / BIN_M))


def extract_profile(day: dict, ts_utc: int, half_window_s: int = 30,
                    h_max_m: float = 1500.0) -> np.ndarray | None:
    """Extract the (n_bins, 2) Z/LDR median profile at a sample timestamp from one day's data.

    Take all radials with |ts_radial - ts_utc| <= half_window_s and compute a
    per-gate nanmedian of Z/LDR over the layers from 30 to h_max_m. All-NaN
    layers keep NaN (including the lowest 3~4 blind-zone layers). If there is
    no radial in the window (radar down / gap), return None.
    """
    ts = day["ts"]
    i0 = int(np.searchsorted(ts, ts_utc - half_window_s, side="left"))
    i1 = int(np.searchsorted(ts, ts_utc + half_window_s, side="right"))
    if i1 <= i0:
        return None

    nb = _n_bins(h_max_m)
    prof = np.full((nb, len(PROFILE_CHANNELS)), np.nan, dtype=np.float32)
    with warnings.catch_warnings():
        # nanmedian of an all-NaN layer emits a RuntimeWarning; expected (blind zone / no echo)
        warnings.simplefilter("ignore", category=RuntimeWarning)
        for j, ch in enumerate(PROFILE_CHANNELS):
            block = day[ch][i0:i1, :nb]  # (n_radials, <=nb)
            med = np.nanmedian(block, axis=0).astype(np.float32)
            prof[: med.shape[0], j] = med  # if fewer than nb layers, keep NaN on the right
    return prof


def radar_features(prof: np.ndarray) -> np.ndarray:
    """Compress a (n_bins, 2) profile into a (15,) float32 feature vector; order given by RADAR_FEATURE_NAMES.

    Per channel, 6 dims: valid-value mean/std/min/max/p50 + valid mean over
    30~300 m (low300_mean). A fully-missing channel fills these 6 dims with 0
    and relies on geom_cov_Z to flag "there was no echo to begin with".
    The last 3 dims are geometry features (geom_ prefix, based on the Z channel):
      geom_cov_Z     valid-layer fraction in [0, 1]
      geom_echo_top  highest valid-layer height / 1500, no echo = 0
      geom_echo_base lowest valid-layer height / 1500, no echo = 1
    """
    nb = prof.shape[0]
    n_low = int(round(LOW_M / BIN_M))  # 30~300 m -> first 10 layers
    feats: list[float] = []
    for j in range(prof.shape[1]):
        col = prof[:, j].astype(np.float64)
        valid = col[np.isfinite(col)]
        if valid.size:
            feats += [valid.mean(), valid.std(), valid.min(), valid.max(),
                      float(np.median(valid))]
        else:
            feats += [0.0] * 5
        low = col[:n_low]
        low_valid = low[np.isfinite(low)]
        feats.append(low_valid.mean() if low_valid.size else 0.0)

    z_mask = np.isfinite(prof[:, 0])
    cov = float(z_mask.mean())
    if z_mask.any():
        idx = np.flatnonzero(z_mask)
        top = (idx[-1] + 1) * BIN_M / (nb * BIN_M)
        base = (idx[0] + 1) * BIN_M / (nb * BIN_M)
    else:
        top, base = 0.0, 1.0
    feats += [cov, top, base]
    return np.asarray(feats, dtype=np.float32)


def _find_date_dir(date: str, roots: list[str]) -> str | None:
    """Resolve the date directory under each root (supports flat and year-layered layouts); return None if not found."""
    for root in roots:
        for cand in (os.path.join(root, date), os.path.join(root, date[:4], date)):
            if os.path.isdir(os.path.join(cand, "RAW_HH")):
                return cand
    return None


def _bucket_by_bjt_date(ts: np.ndarray) -> dict[str, np.ndarray]:
    """Bucket sample timestamps by Beijing-time date -> {YYYYMMDD: indices of that day's ts in the original array}."""
    day_idx = (ts + 8 * 3600) // 86400  # Beijing-time calendar-day ordinal
    buckets: dict[str, np.ndarray] = {}
    for d in np.unique(day_idx):
        sel = np.flatnonzero(day_idx == d)
        key = bjt_date_key(datetime.fromtimestamp(int(ts[sel[0]]), tz=timezone.utc))
        buckets[key] = sel
    return buckets


def _process_day(date: str, ts_day: np.ndarray, roots: list[str],
                 nb: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract profiles + features for all sample timestamps of one day. Returns (prof (n,nb,2), X (n,F), ok (n,))."""
    n, nf = len(ts_day), len(RADAR_FEATURE_NAMES)
    prof = np.full((n, nb, len(PROFILE_CHANNELS)), np.nan, dtype=np.float32)
    X = np.full((n, nf), np.nan, dtype=np.float32)
    ok = np.zeros(n, dtype=bool)

    date_dir = _find_date_dir(date, roots)
    if date_dir is None:
        warnings.warn(f"{date}: no radar data directory under any root; marking the whole day as down")
        return prof, X, ok
    day = read_day(date_dir)
    for i, t in enumerate(ts_day):
        p = extract_profile(day, int(t))
        if p is None:  # no radial in window: radar down
            continue
        prof[i] = p
        X[i] = radar_features(p)
        ok[i] = True
    return prof, X, ok


def build_radar_table(ts_list_npz: str, out_dir: str,
                      roots: list[str] | None = None) -> dict:
    """Build a radar feature table for a list of sample timestamps, with per-day caching + resume, writing a combined radar_table.npz.

    The input npz must contain ts (int64, sorted, unix seconds UTC). The output
    radar_table.npz contains:
    ts / prof (N,50,2) / X (N,15) / feature_names / ok (radar down = False and
    the corresponding row is NaN).
    A failing day is caught with try/except, logged as a warning and skipped
    (that day's ok=False). Returns a statistics dict.
    """
    t_start = time.time()
    roots = list(roots) if roots else DEFAULT_ROOTS
    ts = np.load(ts_list_npz)["ts"].astype(np.int64)
    nb = _n_bins(1500.0)
    cache_dir = os.path.join(out_dir, "cache")
    os.makedirs(cache_dir, exist_ok=True)

    n, nf = len(ts), len(RADAR_FEATURE_NAMES)
    prof = np.full((n, nb, len(PROFILE_CHANNELS)), np.nan, dtype=np.float32)
    X = np.full((n, nf), np.nan, dtype=np.float32)
    ok = np.zeros(n, dtype=bool)

    buckets = _bucket_by_bjt_date(ts)
    n_cached = n_bad = 0
    for k, (date, sel) in enumerate(sorted(buckets.items()), 1):
        ts_day = ts[sel]
        cache_path = os.path.join(cache_dir, f"{date}.npz")
        cached = None
        if os.path.exists(cache_path):
            c = np.load(cache_path)
            if np.array_equal(c["ts"], ts_day):  # if the sample list changed, invalidate and recompute
                cached = (c["prof"], c["X"], c["ok"])
                n_cached += 1
            else:
                warnings.warn(f"{date}: cache inconsistent with sample timestamps, recomputing")
        if cached is None:
            try:
                cached = _process_day(date, ts_day, roots, nb)
            except Exception as e:  # failing day: log a warning and skip, keeping ok=False/NaN
                warnings.warn(f"{date}: processing failed, skipping ({type(e).__name__}: {e})")
                n_bad += 1
                cached = (prof[sel], X[sel], ok[sel])
            np.savez_compressed(cache_path, ts=ts_day,
                                prof=cached[0], X=cached[1], ok=cached[2])
        prof[sel], X[sel], ok[sel] = cached
        print(f"[{k}/{len(buckets)}] {date}: {int(cached[2].sum())}/{len(sel)} ok",
              flush=True)

    out_path = os.path.join(out_dir, "radar_table.npz")
    np.savez_compressed(out_path, ts=ts, prof=prof, X=X, ok=ok,
                        feature_names=np.asarray(RADAR_FEATURE_NAMES))
    stats = {
        "n_ts": n,
        "n_dates": len(buckets),
        "n_dates_cached": n_cached,
        "n_dates_bad": n_bad,
        "n_ok": int(ok.sum()),
        "n_down": int(n - ok.sum()),
        "out": out_path,
        "elapsed_s": round(time.time() - t_start, 2),
    }
    print(f"done: {stats}", flush=True)
    return stats


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Radar feature-table builder (per-day caching, resumable)")
    ap.add_argument("--ts-npz", required=True, help="sample-timestamp npz (contains ts: int64 unix UTC)")
    ap.add_argument("--out-dir", required=True, help="output directory (cache and radar_table.npz)")
    ap.add_argument("--roots", nargs="*", default=None,
                    help="list of radar data root directories; defaults to dataset_v2 and the F-drive archive")
    args = ap.parse_args()
    build_radar_table(args.ts_npz, args.out_dir, args.roots)
