"""Label layer: fog-event table -> per-timestamp labels / day grouping.

Convention: the start_time/end_time in the fog-event table are Beijing-time naive
datetimes; internally the pipeline always uses unix seconds (UTC). All timezone
conversion goes through seafog.io.timez.
"""
from __future__ import annotations

import warnings
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from .io.timez import bjt_date_key, bjt_to_utc, to_unix

_DAY_S = 86400
_BJT_OFFSET_S = 8 * 3600
_DURATION_TOL_MIN = 2.0


def _event_dates_bjt(start_bjt: datetime, end_bjt: datetime) -> list[str]:
    """List of all Beijing-time date keys (YYYYMMDD) spanned by an event
    (given as Beijing-time naive datetimes)."""
    out, cur = [], start_bjt.date()
    while cur <= end_bjt.date():
        out.append(bjt_date_key(bjt_to_utc(datetime(cur.year, cur.month, cur.day))))
        cur += timedelta(days=1)
    return out


def load_events(xlsx_path: str) -> pd.DataFrame:
    """Read the fog-event Excel. Returns a DataFrame with added columns:
    start_utc / end_utc (unix seconds, int64) and dates_bjt (list[str] of
    Beijing-time dates spanned by the event); all other original columns are
    kept. Sorted ascending by start_utc; validates end > start (raises
    ValueError if violated); validates that duration_min matches (end - start)
    (tolerance +/-2 min; mismatches only warn, rows are not dropped)."""
    df = pd.read_excel(xlsx_path)
    df["start_time"] = pd.to_datetime(df["start_time"])
    df["end_time"] = pd.to_datetime(df["end_time"])
    bad = df["end_time"] <= df["start_time"]
    if bad.any():
        raise ValueError(f"rows with end_time <= start_time: {df.index[bad].tolist()}")
    df["start_utc"] = np.array(
        [to_unix(bjt_to_utc(t.to_pydatetime())) for t in df["start_time"]], dtype=np.int64)
    df["end_utc"] = np.array(
        [to_unix(bjt_to_utc(t.to_pydatetime())) for t in df["end_time"]], dtype=np.int64)
    df["dates_bjt"] = [
        _event_dates_bjt(s.to_pydatetime(), e.to_pydatetime())
        for s, e in zip(df["start_time"], df["end_time"])]
    if "duration_min" in df.columns:
        span_min = (df["end_utc"] - df["start_utc"]) / 60.0
        off = (df["duration_min"].astype(float) - span_min).abs() > _DURATION_TOL_MIN
        if off.any():
            detail = [f"row {int(i)}: duration_min={df.loc[i, 'duration_min']} actual={span_min[i]:.1f}min"
                      for i in df.index[off]]
            warnings.warn("duration_min inconsistent with time span (>+/-2min): " + "; ".join(detail))
    return df.sort_values("start_utc").reset_index(drop=True)


def merge_intervals(events: pd.DataFrame) -> list[tuple[int, int]]:
    """Merge overlapping/adjacent event intervals. Input must contain
    start_utc/end_utc columns; returns [(start_unix, end_unix), ...] sorted
    ascending and pairwise disjoint."""
    iv = sorted(zip(events["start_utc"].astype(np.int64), events["end_utc"].astype(np.int64)))
    merged: list[list[int]] = []
    for s, e in iv:
        if merged and s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([int(s), int(e)])
    return [(s, e) for s, e in merged]


def label_timestamps(ts: np.ndarray, events: pd.DataFrame,
                     boundary_gap_min: float = 0.0) -> np.ndarray:
    """Label a unix-seconds array (vectorized): 1 = fog (inside any event
    interval, closed interval); 0 = non-fog; -1 = boundary buffer (non-fog
    timestamps within boundary_gap_min minutes of any event boundary; no -1
    produced when gap=0). Returns an int8 array with the same shape as ts."""
    t = np.asarray(ts, dtype=np.int64)
    out = np.zeros(t.shape, dtype=np.int8)
    merged = merge_intervals(events)
    if not merged:
        return out
    starts = np.array([s for s, _ in merged], dtype=np.int64)
    ends = np.array([e for _, e in merged], dtype=np.int64)
    idx = np.searchsorted(starts, t, side="right") - 1
    fog = (idx >= 0) & (t <= ends[np.clip(idx, 0, None)])
    out[fog] = 1
    gap_s = float(boundary_gap_min) * 60.0
    if gap_s > 0:
        bounds = np.sort(np.concatenate(
            [events["start_utc"].to_numpy(np.int64), events["end_utc"].to_numpy(np.int64)]))
        j = np.searchsorted(bounds, t)
        big = np.iinfo(np.int64).max
        d_left = np.where(j > 0, t - bounds[np.clip(j - 1, 0, None)], big)
        d_right = np.where(j < len(bounds), bounds[np.clip(j, 0, len(bounds) - 1)] - t, big)
        near = np.minimum(d_left, d_right) < gap_s
        out[near & ~fog] = -1
    return out


def day_groups(ts: np.ndarray, events: pd.DataFrame) -> np.ndarray:
    """Group id for each timestamp (int64 array, same shape as ts).
    Default = Beijing-time date (Beijing-time day index counted from epoch);
    multiple dates covered by a cross-midnight event are merged into one group
    (group id is the day index of the earliest date in the group; events
    sharing a date are chained/merged), preventing a single event from being
    split across folds. The group id -> 'YYYYMMDD' group_key mapping is in the
    companion function day_group_key()."""
    t = np.asarray(ts, dtype=np.int64)
    days = (t + _BJT_OFFSET_S) // _DAY_S
    spans = sorted(((int(s) + _BJT_OFFSET_S) // _DAY_S, (int(e) + _BJT_OFFSET_S) // _DAY_S)
                   for s, e in zip(events["start_utc"], events["end_utc"]))
    merged: list[list[int]] = []
    for d0, d1 in spans:
        if merged and d0 <= merged[-1][1]:  # merge only on a shared date; distinct events on adjacent days are not merged
            merged[-1][1] = max(merged[-1][1], d1)
        else:
            merged.append([d0, d1])
    mapping = {d: d0 for d0, d1 in merged for d in range(d0, d1 + 1)}
    s = pd.Series(days)
    return s.map(mapping).fillna(s).astype(np.int64).to_numpy()


def day_group_key(gid: int) -> str:
    """Group id (Beijing-time day index) -> representative date key 'YYYYMMDD'
    for that group (earliest Beijing-time date in the group)."""
    return (datetime(1970, 1, 1) + timedelta(days=int(gid))).strftime("%Y%m%d")
