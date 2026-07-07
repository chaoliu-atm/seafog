"""Single-stage alarm state machine + per-event scorecard (pure numpy/standard library).

Conventions: all times are unix seconds (UTC); month keys use Beijing time
(operational convention).
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np

_GAP_BREAK_S = 15 * 60          # instrument dropout: a gap > 15min between adjacent samples forces the alarm segment to break
_BJT = timezone(timedelta(hours=8))


def alert_episodes(ts: np.ndarray, p: np.ndarray, thr: float, enter_n: int = 3,
                   exit_min: float = 30.0, merge_gap_min: float = 60.0
                   ) -> list[tuple[int, int]]:
    """Single-stage alarm state machine. Returns [(start_unix, end_unix), ...] ascending.

    - Enter: enter_n consecutive samples with p >= thr (start = timestamp of the
      first sample of that run); the run is reset by any sample with p < thr or a
      data gap > 15min.
    - Exit: starting from the last sample with p >= thr, exit once a cold sample
      appears with (t_cold_sample - t_last_hot_sample) >= exit_min minutes
      (end = timestamp of the last sample with p >= thr); if a sample with p >= thr
      reappears while alarming (no need to re-accumulate enter_n), the alarm extends.
    - Gap: ts is monotonically increasing but may have gaps; when the interval
      between adjacent samples is > 15min the current alarm segment is forced to
      break (end as above); after a gap, enter_n must be re-accumulated to re-enter.
    - Merge: after the raw segments above are produced, adjacent segments are merged
      if the interval (next segment start - previous segment end) < merge_gap_min
      minutes (note: merging does not distinguish whether a segment broke on a gap).
    - A NaN p is treated as < thr (missing values do not trigger alarms). If still
      alarming at the end of the data/segment, close it at the last hot sample.
    """
    t = np.asarray(ts, dtype=np.int64).ravel()
    pv = np.asarray(p, dtype=float).ravel()
    if t.shape != pv.shape:
        raise ValueError(f"ts {t.shape} and p {pv.shape} have mismatched shapes")
    if t.size == 0:
        return []
    if np.any(np.diff(t) <= 0):
        raise ValueError("ts must be strictly monotonically increasing")

    hot = np.zeros(t.shape, dtype=bool)
    fin = np.isfinite(pv)
    hot[fin] = pv[fin] >= thr
    exit_s = float(exit_min) * 60.0

    episodes: list[list[int]] = []
    seg_starts = np.r_[0, np.flatnonzero(np.diff(t) > _GAP_BREAK_S) + 1]
    seg_ends = np.r_[seg_starts[1:], t.size]          # half-open interval [s, e)
    for s0, s1 in zip(seg_starts, seg_ends):
        h = hot[s0:s1]
        if not h.any():
            continue
        dh = np.diff(h.astype(np.int8))
        r0 = np.flatnonzero(dh == 1) + 1              # hot-run start (local index within segment)
        r1 = np.flatnonzero(dh == -1)                 # hot-run end (inclusive)
        if h[0]:
            r0 = np.r_[0, r0]
        if h[-1]:
            r1 = np.r_[r1, h.size - 1]
        in_ep, ep_start, last_hot = False, 0, 0
        for i0, i1 in zip(r0, r1):
            t0, t1 = int(t[s0 + i0]), int(t[s0 + i1])
            if in_ep:
                # whether the last cold sample before this hot run already met the exit duration
                t_last_cold = int(t[s0 + i0 - 1])
                if t_last_cold - last_hot >= exit_s:
                    episodes.append([ep_start, last_hot])
                    in_ep = False
                else:
                    last_hot = t1
            if not in_ep and (i1 - i0 + 1) >= int(enter_n):
                in_ep, ep_start, last_hot = True, t0, t1
        if in_ep:
            episodes.append([ep_start, last_hot])

    merged: list[list[int]] = []
    for s, e in episodes:                              # already in ascending time order
        if merged and s - merged[-1][1] < float(merge_gap_min) * 60.0:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return [(int(s), int(e)) for s, e in merged]


def _bjt_month_key(unix_s: int) -> str:
    """unix seconds -> Beijing-time month key 'YYYY-MM' (operational statistics convention)."""
    return datetime.fromtimestamp(int(unix_s), tz=_BJT).strftime("%Y-%m")


def event_scorecard(episodes: list[tuple[int, int]], events,
                    pre_onset_h: float = 2.0) -> dict:
    """Per-event scorecard. events must contain start_utc/end_utc columns (unix seconds).

    - Hit: any alarm segment overlaps the event window [start - pre_onset_h, end]
      (closed interval).
    - first_alarm_delta_min: start of the first overlapping alarm segment (earliest
      by start) - event start, in minutes, negative = ahead of onset.
    - False segment: an alarm segment overlapping none of the event windows.
    Returns {'n_events','n_hit','hit_rate','deltas_min','misses'(start_utc of missed
    events), 'false_episodes','false_per_month'(Beijing-time month 'YYYY-MM' ->
    segment count), 'false_dur_mean_min'(mean duration of false segments, 0.0 if none)}.
    """
    eps = sorted((int(s), int(e)) for s, e in episodes)
    starts = events["start_utc"].to_numpy(np.int64)
    ends = events["end_utc"].to_numpy(np.int64)
    win_s = starts - np.int64(round(float(pre_onset_h) * 3600))

    used = np.zeros(len(eps), dtype=bool)
    deltas, misses, n_hit = [], [], 0
    for k in range(len(starts)):
        ov = [i for i, (s, e) in enumerate(eps)
              if s <= int(ends[k]) and e >= int(win_s[k])]
        if ov:
            n_hit += 1
            used[ov] = True
            first = min(eps[i][0] for i in ov)
            deltas.append((first - int(starts[k])) / 60.0)
        else:
            misses.append(int(starts[k]))

    false_eps = [eps[i] for i in range(len(eps)) if not used[i]]
    per_month: dict[str, int] = {}
    for s, _ in false_eps:
        key = _bjt_month_key(s)
        per_month[key] = per_month.get(key, 0) + 1
    durs = [(e - s) / 60.0 for s, e in false_eps]
    return {
        "n_events": int(len(starts)),
        "n_hit": int(n_hit),
        "hit_rate": n_hit / len(starts) if len(starts) else 0.0,
        "deltas_min": deltas,
        "misses": misses,
        "false_episodes": false_eps,
        "false_per_month": per_month,
        "false_dur_mean_min": float(np.mean(durs)) if durs else 0.0,
    }
