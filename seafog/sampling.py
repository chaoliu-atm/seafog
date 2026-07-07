"""Sampling layer: positive-sample grid inside fog events + negative-sample
grid far from events.

Time conventions match labels.py: the event table has start_utc/end_utc (unix
seconds), date strings are Beijing-time YYYYMMDD, converted via io.timez.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .io.timez import parse_bjt_compact, to_unix
from .labels import merge_intervals

_DAY_S = 86400


def sample_fog_ts(events: pd.DataFrame, step_min: float = 5.0) -> np.ndarray:
    """Within each event [start_utc, end_utc] (closed interval), build a
    unix-seconds grid at step_min spacing starting from the event start. Merge
    and deduplicate across events; return an ascending int64 array."""
    step = int(round(step_min * 60))
    if step <= 0:
        raise ValueError(f"step_min must be positive, got {step_min}")
    parts = [np.arange(int(s), int(e) + 1, step, dtype=np.int64)
             for s, e in zip(events["start_utc"], events["end_utc"])]
    if not parts:
        return np.empty(0, dtype=np.int64)
    return np.unique(np.concatenate(parts))


def dist_to_events_h(ts: np.ndarray, events: pd.DataFrame) -> np.ndarray:
    """Distance (hours) from each timestamp to the nearest event interval;
    0 inside an interval; +inf when there are no events."""
    t = np.asarray(ts, dtype=np.int64)
    merged = merge_intervals(events)
    if not merged:
        return np.full(t.shape, np.inf, dtype=float)
    starts = np.array([s for s, _ in merged], dtype=np.int64)
    ends = np.array([e for _, e in merged], dtype=np.int64)
    idx = np.searchsorted(starts, t, side="right") - 1
    tf = t.astype(float)
    prev_end = np.where(idx >= 0, ends[np.clip(idx, 0, None)].astype(float), -np.inf)
    nxt = np.clip(idx + 1, 0, len(starts) - 1)
    next_start = np.where(idx + 1 < len(starts), starts[nxt].astype(float), np.inf)
    d = np.minimum(tf - prev_end, next_start - tf)
    inside = (idx >= 0) & (t <= ends[np.clip(idx, 0, None)])
    d[inside] = 0.0
    return d / 3600.0


def sample_negative_ts(start_date_bjt: str, end_date_bjt: str, events: pd.DataFrame,
                       step_min: float = 30.0, gap_h: float = 2.0) -> np.ndarray:
    """Build a grid at step_min spacing over [start_date_bjt 00:00,
    end_date_bjt 24:00) (Beijing time), dropping timestamps that are < gap_h
    hours from any event interval (distance inside an event is 0, so always
    dropped; distance exactly == gap_h is kept). Returns an ascending
    unix-seconds int64 array."""
    t0 = to_unix(parse_bjt_compact(start_date_bjt))
    t1 = to_unix(parse_bjt_compact(end_date_bjt)) + _DAY_S  # right-open
    if t1 <= t0:
        raise ValueError(f"empty date range: {start_date_bjt}..{end_date_bjt}")
    step = int(round(step_min * 60))
    if step <= 0:
        raise ValueError(f"step_min must be positive, got {step_min}")
    grid = np.arange(t0, t1, step, dtype=np.int64)
    return grid[dist_to_events_h(grid, events) >= gap_h]
