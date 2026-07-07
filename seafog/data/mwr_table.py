"""MWR feature-table builder: condenses a CP daily file into an (N, F) scalar feature table.

Design principles:
- Keep features minimal and physically interpretable (surface/integrated
  quantities passed through directly, plus low-level profile statistics);
- Height indices are always computed dynamically from ``day['heights']``,
  never hard-coded;
- Time axis follows the pipeline convention: unix seconds (UTC), missing values as NaN;
- Depends only on the seafog.io modules.

CLI usage (uses relative imports, so it must be run as a module)::

    python -m seafog.data.mwr_table --start 20240719 --end 20260131 --out mwr_table.npz
"""

import os
import warnings
from datetime import datetime, timedelta

import numpy as np

from ..io.mwr_cp import iter_cp_days, read_cp_day

# Feature names (one-to-one with the columns produced by mwr_features). 18 dims total.
FEATURE_NAMES: list[str] = [
    # -- Surface (5): the radiometer's built-in surface station gives the most
    #    direct near-surface thermal/humidity evidence for fog detection --
    "SurTem",            # surface air temperature, C
    "SurHum",            # surface relative humidity, % (core near-saturation criterion)
    "SurPre",            # surface pressure, hPa (synoptic background)
    "Tir",               # infrared zenith brightness temperature, C (low-cloud/fog-top radiation signal)
    "Rain",              # rain flag 0/1 (precipitation contaminates radiometer channels; kept visible to the model)
    # -- Integrated (3): column water vapor/liquid and cloud base, cheap
    #    indicators to separate "fog vs. low cloud" --
    "CloudBase",         # cloud base height, km
    "Vint",              # integrated water vapor, mm
    "Lqint",             # integrated cloud liquid water, mm
    # -- Low-level profile (10): fog occurs at the bottom of the boundary layer,
    #    so only physical statistics over 0-1000 m are taken --
    "RH0",               # lowest-level relative humidity, % (humidity of the fog layer itself)
    "RH_mean_0_250m",    # mean RH over 0-250 m, % (proxy for near-ground saturated-layer depth)
    "RH_mean_250_500m",  # mean RH over (250, 500] m, % (whether the moist layer is elevated = low cloud, not fog)
    "T0",                # lowest-level temperature, C
    "dT_250",            # T(~250 m) - T0, C; >0 means inversion (stable-layer proxy for radiation/advection fog)
    "dT_500",            # T(~500 m) - T0, C; deeper-layer stability
    "LWC_mean_0_250m",   # mean liquid water over 0-250 m, g/m3 (direct evidence of fog-droplet liquid water)
    "LWC_mean_0_500m",   # mean liquid water over 0-500 m, g/m3
    "LWC_max_0_1000m",   # max liquid water over 0-1000 m, g/m3 (low-cloud/fog-layer peak)
    "VD0",               # lowest-level water vapor density, g/m3 (absolute humidity, complements RH's temperature dependence)
]

_SURFACE_KEYS = ("SurTem", "SurHum", "SurPre", "Tir", "Rain")
_INTEGRATED_KEYS = ("CloudBase", "Vint", "Lqint")


def _nanmean_rows(a: np.ndarray) -> np.ndarray:
    """Row-wise nanmean; returns NaN for all-NaN rows without emitting a RuntimeWarning. a: (N, k)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return np.nanmean(a, axis=1)


def _nanmax_rows(a: np.ndarray) -> np.ndarray:
    """Row-wise nanmax; returns NaN for all-NaN rows without emitting a RuntimeWarning. a: (N, k)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return np.nanmax(a, axis=1)


def mwr_features(day: dict) -> np.ndarray:
    """Convert one day's read_cp_day result into an (N, F) float32 feature table; column order == FEATURE_NAMES.

    Level-selection rules (all computed dynamically from day['heights']):
    - "lowest level" = the level at the minimum height (0 m at this site);
    - "~250/500 m single level" = the level nearest the target height
      (0-500 m every 25 m, so it can be hit exactly);
    - "0-X m band" = all levels with heights <= X; "(250,500] m" = 250 < heights <= 500.
    Missing NaNs propagate as-is (band statistics use nanmean/nanmax; a fully
    missing band -> NaN).
    """
    h = np.asarray(day["heights"], dtype=np.float32)
    t, rh = day["T"], day["RH"]
    lwc, vd = day["LWC"], day["VD"]
    n = t.shape[0]

    i0 = int(np.argmin(h))                          # lowest level
    i250 = int(np.argmin(np.abs(h - 250.0)))        # ~250 m single level
    i500 = int(np.argmin(np.abs(h - 500.0)))        # ~500 m single level
    m_0_250 = h <= 250.0                            # 0-250 m band
    m_250_500 = (h > 250.0) & (h <= 500.0)          # (250, 500] m band
    m_0_500 = h <= 500.0                            # 0-500 m band
    m_0_1000 = h <= 1000.0                          # 0-1000 m band

    cols = [day["surface"][k] for k in _SURFACE_KEYS]
    cols += [day["integrated"][k] for k in _INTEGRATED_KEYS]
    cols += [
        rh[:, i0],                                  # RH0
        _nanmean_rows(rh[:, m_0_250]),              # RH_mean_0_250m
        _nanmean_rows(rh[:, m_250_500]),            # RH_mean_250_500m
        t[:, i0],                                   # T0
        t[:, i250] - t[:, i0],                      # dT_250
        t[:, i500] - t[:, i0],                      # dT_500
        _nanmean_rows(lwc[:, m_0_250]),             # LWC_mean_0_250m
        _nanmean_rows(lwc[:, m_0_500]),             # LWC_mean_0_500m
        _nanmax_rows(lwc[:, m_0_1000]),             # LWC_max_0_1000m
        vd[:, i0],                                  # VD0
    ]
    x = np.stack([np.asarray(c, dtype=np.float32) for c in cols], axis=1)
    assert x.shape == (n, len(FEATURE_NAMES))
    return np.ascontiguousarray(x, dtype=np.float32)


def _norm_date(s: str) -> str:
    """'YYYYMMDD' / 'YYYY-MM-DD' -> 'YYYYMMDD' (Beijing-time date key)."""
    s = s.strip().replace("-", "")
    datetime.strptime(s, "%Y%m%d")  # validation
    return s


def build_mwr_table(roots: list[str], start_date: str, end_date: str, out_npz: str) -> dict:
    """Iterate the CP daily files under roots within [start_date, end_date]
    (Beijing-time dates, both endpoints inclusive), extract features per day and
    concatenate them, and save an npz: ts(int64 N,), X(float32 N x F), feature_names.

    - A bad day (parsing/feature error) is reported via warnings.warn and skipped, not fatal;
    - Multiple files per day / duplicate timestamps across files: sort by ts and
      deduplicate (keeping the last one read);
    - Progress is printed every 50 days.
    Returns {'n_records', 'n_days', 'n_bad_days'}.
    """
    d0, d1 = _norm_date(start_date), _norm_date(end_date)
    if d0 > d1:
        raise ValueError(f"start_date {d0} > end_date {d1}")
    ts_parts: list[np.ndarray] = []
    x_parts: list[np.ndarray] = []
    n_days = n_bad = n_seen = 0
    for date_str, path in iter_cp_days(roots):
        if not (d0 <= date_str <= d1):
            continue
        n_seen += 1
        try:
            day = read_cp_day(path)
            x = mwr_features(day)
        except Exception as e:  # noqa: BLE001 -- isolate a bad day; do not abort the whole build
            n_bad += 1
            warnings.warn(f"skipping bad day {date_str} ({path}): {e!r}", stacklevel=2)
            continue
        ts_parts.append(day["ts"])
        x_parts.append(x)
        n_days += 1
        if n_seen % 50 == 0:
            print(f"[mwr_table] processed {n_seen} days (ok {n_days}, bad {n_bad})...")

    if ts_parts:
        ts = np.concatenate(ts_parts)
        x = np.concatenate(x_parts, axis=0)
        order = np.argsort(ts, kind="stable")  # keep global time order when a day has multiple files
        ts, x = ts[order], x[order]
        keep = np.ones(ts.size, dtype=bool)    # for duplicate timestamps keep the last read (later in stable order)
        keep[:-1] = ts[1:] != ts[:-1]
        ts, x = ts[keep], x[keep]
    else:
        ts = np.empty(0, dtype=np.int64)
        x = np.empty((0, len(FEATURE_NAMES)), dtype=np.float32)

    out_dir = os.path.dirname(os.path.abspath(out_npz))
    os.makedirs(out_dir, exist_ok=True)
    np.savez_compressed(out_npz, ts=ts, X=x, feature_names=np.asarray(FEATURE_NAMES))
    stats = {"n_records": int(ts.size), "n_days": n_days, "n_bad_days": n_bad}
    print(f"[mwr_table] done: {stats} -> {out_npz}")
    return stats


if __name__ == "__main__":  # python -m seafog.data.mwr_table --start ... --end ... --out ...
    import argparse

    from ..datapaths import MWR_ROOTS as _DEFAULT_ROOTS
    ap = argparse.ArgumentParser(description="Build the MWR scalar feature table (npz)")
    ap.add_argument("--start", required=True, help="start Beijing-time date YYYYMMDD (inclusive)")
    ap.add_argument("--end", required=True, help="end Beijing-time date YYYYMMDD (inclusive)")
    ap.add_argument("--out", required=True, help="output npz path")
    args = ap.parse_args()
    build_mwr_table(_DEFAULT_ROOTS, args.start, args.end, args.out)
