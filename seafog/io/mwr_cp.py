"""Parser for microwave-radiometer CP (meteorological-product) daily files.

File format (per docs/references/mwr_format.pdf, verified against actual files):
- UTF-8 plain text, comma-separated. Line 1 is ``MWR,01.00``; line 2 holds
  station parameters (station id, longitude, latitude, altitude, device model,
  number of channels, number of height levels; 83 levels at this site).
- Line 3 is the header: ``Record,DateTime,10,SurTem(℃),SurHum(%),SurPre(hPa),Tir(℃),
  Rain,CloudBase(km),Vint(mm),Lqint(mm),0.000(km),...,10.000(km),QCflag``.
- Column 3 of a data row is the product-type code: 11 = temperature profile (C),
  12 = water-vapor-density profile (g/m3), 13 = relative-humidity profile (%RH),
  14 = liquid-water profile (g/m3); the 4 rows sharing one DateTime form a group.
- DateTime is Beijing time; missing values are the ``-`` character (not seen in
  the observed data, but still handled).

Observed differences from the PDF (actual files take precedence):
- On some days there are timestamps where a full 4-row group is duplicated and
  appended again; this parser deduplicates with "later write overrides earlier"
  (keeping the last group for that timestamp in the file).
- A daily file may not cover a full day (device on/off cycles), so the record
  count can be < 720.
"""

import glob
import os
from datetime import datetime
from typing import Iterator

import numpy as np

from .timez import bjt_to_utc, to_unix

# Data-row layout: Record,DateTime,DataType, 5 surface scalars, 3 non-profile products, H profile levels, QCflag
_N_META = 11  # first profile column index
_SURFACE_COLS = {"SurTem": 3, "SurHum": 4, "SurPre": 5, "Tir": 6, "Rain": 7}
_INTEGRATED_COLS = {"CloudBase": 8, "Vint": 9, "Lqint": 10}
_PRODUCT_CODES = {"11": "T", "12": "VD", "13": "RH", "14": "LWC"}

_FN_PATTERN = "Z_UPAR_I_*_P_YMWR_*_CP_D.TXT"


def _to_f32(rows: list[list[str]]) -> np.ndarray:
    """2D string table -> float32 array; ``-``/empty string/conversion failure -> NaN (vectorized)."""
    arr = np.asarray(rows, dtype="U16")
    arr = np.where((arr == "-") | (arr == ""), "nan", arr)
    try:
        return arr.astype(np.float32)
    except ValueError:  # a few dirty fields: fall back to element-wise conversion
        flat = arr.ravel()
        out = np.full(flat.shape, np.nan, dtype=np.float32)
        for i, s in enumerate(flat):
            try:
                out[i] = float(s)
            except ValueError:
                pass
        return out.reshape(arr.shape)


def _parse_heights(header_line: str) -> np.ndarray:
    """Parse level heights from the header line (``0.025(km)`` -> 25.0 m); returns float32 (H,)."""
    cols = header_line.split(",")
    km = [c[: c.index("(km)")] for c in cols[_N_META:] if c.endswith("(km)")]
    return (np.asarray(km, dtype=np.float32) * 1000.0).astype(np.float32)


def read_cp_day(path: str) -> dict:
    """Parse a single CP daily file. Returns:
    {
      'ts':       np.int64 (N,) unix seconds (UTC),
      'heights':  np.float32 (H,) height in m (profile level heights, parsed from the header),
      'T':        np.float32 (N,H) temperature profile, C,
      'VD':       np.float32 (N,H) water-vapor-density profile, g/m3,
      'RH':       np.float32 (N,H) relative-humidity profile, %,
      'LWC':      np.float32 (N,H) liquid-water-content profile, g/m3,
      'surface':  dict[str, np.float32 (N,)] surface elements
                  SurTem(C)/SurHum(%)/SurPre(hPa)/Tir(C)/Rain(0|1),
      'integrated': dict[str, np.float32 (N,)] non-profile products
                  CloudBase(km)/Vint(mm, integrated water vapor)/Lqint(mm, integrated cloud liquid water),
      'qc':       dict[str, np.float32 (N,)] QCflag per product row (0 correct / 1 suspect / 2 wrong / 9 unchecked),
    }
    Missing values are converted to np.nan; for a timestamp with duplicated
    groups the last group is kept; time is strictly increasing."""
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        lines = f.read().splitlines()
    if len(lines) < 4:
        raise ValueError(f"CP file has too few lines ({len(lines)} lines): {path}")
    heights = _parse_heights(lines[2])
    n_h = len(heights)
    n_cols = _N_META + n_h + 1  # + QCflag

    # Aggregate by timestamp: dict assignment naturally deduplicates as "later write overrides earlier"
    by_time: dict[str, dict[str, list[str]]] = {}
    for ln in lines[3:]:
        parts = ln.split(",")
        if len(parts) != n_cols or parts[2] not in _PRODUCT_CODES:
            continue  # not a data row (duplicated header / stray line)
        by_time.setdefault(parts[1], {})[parts[2]] = parts

    ts_keys = sorted(by_time)  # for 'yyyy-mm-dd hh:mm:ss', lexical order == chronological order
    n = len(ts_keys)
    ts = np.empty(n, dtype=np.int64)
    for i, k in enumerate(ts_keys):
        ts[i] = to_unix(bjt_to_utc(datetime.strptime(k, "%Y-%m-%d %H:%M:%S")))

    nan_row = ["nan"] * n_cols
    out: dict = {"ts": ts, "heights": heights}
    first_rows: list[list[str]] = []  # any one row per timestamp (scalars repeat across the 4 rows)
    for k in ts_keys:
        group = by_time[k]
        first_rows.append(next(iter(group.values())))
    qc: dict[str, np.ndarray] = {}
    for code, name in _PRODUCT_CODES.items():
        rows = [by_time[k].get(code, nan_row) for k in ts_keys]
        block = _to_f32([r[_N_META:] for r in rows])  # (N, H+1) profile + QCflag
        out[name] = np.ascontiguousarray(block[:, :n_h])
        qc[name] = np.ascontiguousarray(block[:, n_h])
    scalars = _to_f32([[r[c] for c in range(3, _N_META)] for r in first_rows])
    out["surface"] = {k: scalars[:, c - 3] for k, c in _SURFACE_COLS.items()}
    out["integrated"] = {k: scalars[:, c - 3] for k, c in _INTEGRATED_COLS.items()}
    out["qc"] = qc
    return out


def iter_cp_days(root_dirs: list[str]) -> Iterator[tuple[str, str]]:
    """Recursively walk the CP daily files under multiple directories, yielding (date_str_bjt 'YYYYMMDD', file_path).

    Ascending by Beijing-time date (first 8 chars of the file name's 5th segment);
    when a day has multiple files, all are yielded, ordered by path."""
    found: list[tuple[str, str]] = []
    for root in root_dirs:
        for p in glob.glob(os.path.join(root, "**", _FN_PATTERN), recursive=True):
            date_str = os.path.basename(p).split("_")[4][:8]
            found.append((date_str, os.path.abspath(p)))
    yield from sorted(set(found))
