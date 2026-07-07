"""Unified timezone conversion -- the single implementation point for the whole
project.

Conventions:
- Times in the fog-label Excel, MWR TXT content, and radar filenames are all
  Beijing time (UTC+8, no DST).
- Internally the pipeline always uses UTC numpy.datetime64[s] or unix seconds.
- "Day group" keys use the Beijing-time date string YYYYMMDD.
"""

from datetime import datetime, timedelta, timezone

import numpy as np

BJT = timezone(timedelta(hours=8))
UTC = timezone.utc
_BJT_OFFSET_S = 8 * 3600


def bjt_to_utc(dt: datetime) -> datetime:
    """Beijing-time naive datetime -> UTC aware datetime. An aware input is
    converted directly."""
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=BJT)
    return dt.astimezone(UTC)


def utc_to_bjt(dt: datetime) -> datetime:
    """UTC datetime (naive treated as UTC) -> Beijing-time aware datetime."""
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.astimezone(BJT)


def parse_bjt_compact(s: str) -> datetime:
    """Parse a compact Beijing-time string from a filename (14-digit
    YYYYMMDDHHMMSS / 8-digit YYYYMMDD), returning UTC aware."""
    s = s.strip()
    fmt = {14: "%Y%m%d%H%M%S", 12: "%Y%m%d%H%M", 10: "%Y%m%d%H", 8: "%Y%m%d"}.get(len(s))
    if fmt is None:
        raise ValueError(f"unrecognized time string: {s!r}")
    return bjt_to_utc(datetime.strptime(s, fmt))


def to_unix(dt: datetime) -> int:
    """aware/naive (treated as UTC) datetime -> unix seconds."""
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return int(dt.timestamp())


def unix_to_dt64(ts) -> np.ndarray:
    """unix seconds (scalar or array) -> numpy datetime64[s] (UTC)."""
    return np.asarray(ts, dtype="int64").astype("datetime64[s]")


def bjt_date_key(dt: datetime) -> str:
    """Any instant -> its Beijing-time date YYYYMMDD (day-group key). Naive
    treated as UTC."""
    return utc_to_bjt(dt).strftime("%Y%m%d")
