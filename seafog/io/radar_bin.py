"""Reader for Ka-band millimeter-wave cloud radar RAW_HH BIN(.zip) files.

Binary layout (per the "All-solid-state Ka-band millimeter-wave cloud radar
base-data format" specification, verified byte-by-byte against raw files,
little-endian)::

    [0,   32)   generic header (skipped)
    [32, 104)   site config 72B: station id 8s, station name 24s, latitude f,
                longitude f, antenna height f, altitude f, reserved 24B
    [104,256)   radar config 152B: frequency f, wavelength f, ... range
                resolution H @156 (30 m at this site) ...
    [256,512)   task config 256B: ... number of scan layers i @396
                (1 at this site) ...
    [512,  *)   per-layer scan config 256B x number of layers
    Followed by the radial data stream, each radial = 64B radial header +
    MomentNumber data blocks:
      radial header: radial status h, blanking h, sequence H, number of
              radials H, number of data categories H @8, elevation index H,
              azimuth f, elevation f, collection time I @20 (unix seconds, UTC),
              microseconds I, data length I, duration H, max FFT points H,
              reserved 28B
      data block: 32B block header (type H, scale H, offset H, gate bytes H,
              gate count H, flag h, data length i, reserved 16B)
              + data-length bytes of encoded values (gate bytes = 1 at this
              site, i.e. 1 byte per gate)
    Decoding: physical value = (stored value - offset) / scale; a stored value
    of 0 means missing -> NaN.

Data-type ids (measured at this site): 1/2/3/4 = channel 1 Z/V/W/SNR,
17~20 = channel 2, 34 = LDR, 43/47 = reserved flags.
Note: the device is single-transmit dual-receive, producing LDR but not ZDR;
id 4 was historically mislabeled as ZDR, but is taken here as SNR per the
format spec.
Time is always taken from the collection time in the radial header (unix
seconds, UTC), not from any file-name timezone convention (observed 2025 file
names are in Beijing time, but from 2026 on they switched to UTC, so file
names are unreliable).
"""

import os
import re
import struct
import zipfile

import numpy as np

# data-type id -> output field name (only channel 1 and LDR; 17~20/43/47 skipped)
_MOMENT_NAMES: dict[int, str] = {1: "Z", 2: "V", 3: "W", 4: "SNR", 34: "LDR"}
_FIELDS: tuple[str, ...] = ("Z", "V", "W", "LDR", "SNR")
_DATE_RE = re.compile(r"^\d{8}$")
_YEAR_RE = re.compile(r"^\d{4}$")


def _load_bytes(path: str) -> bytes:
    """Read the raw BIN byte stream: for a .zip, take the first .BIN member inside; for a bare .BIN, read it directly."""
    if path.lower().endswith(".zip"):
        with zipfile.ZipFile(path) as zf:
            names = [n for n in zf.namelist() if n.upper().endswith(".BIN")]
            if not names:
                raise ValueError(f"no .BIN member inside zip: {path}")
            return zf.read(names[0])
    with open(path, "rb") as f:
        return f.read()


def _parse_bin(buf: bytes) -> dict:
    """Parse a single BIN byte stream and return a dict matching the read_hour contract. Layout: see module docstring."""
    if len(buf) < 512:
        raise ValueError(f"file too short ({len(buf)}B), not a valid BIN")
    dist_res = struct.unpack_from("<H", buf, 156)[0]  # range resolution (m)
    cut_n = struct.unpack_from("<i", buf, 396)[0]  # number of scan layers
    if dist_res == 0 or not 0 < cut_n < 256:
        raise ValueError(f"anomalous header fields: dist_res={dist_res}, cut_n={cut_n}")
    off = 512 + 256 * cut_n  # start of the radial data stream

    ts: list[int] = []
    rows: dict[str, list[np.ndarray | None]] = {k: [] for k in _FIELDS}
    h_max = 0
    while off + 64 <= len(buf):
        m_num = struct.unpack_from("<H", buf, off + 8)[0]  # number of data categories
        collect = struct.unpack_from("<I", buf, off + 20)[0]  # unix seconds (UTC)
        off += 64
        radial: dict[str, np.ndarray] = {}
        for _ in range(m_num):
            dt_id, scale, offset, bin_bytes, bin_cnt = struct.unpack_from("<5H", buf, off)
            dlen = struct.unpack_from("<i", buf, off + 12)[0]
            payload = off + 32
            off = payload + dlen
            if off > len(buf):
                raise ValueError("data block out of bounds, file truncated or layout mismatch")
            name = _MOMENT_NAMES.get(dt_id)
            if name is None:
                continue
            if bin_bytes != 1 or scale == 0:
                raise ValueError(f"unsupported encoding: id={dt_id}, gate_bytes={bin_bytes}, scale={scale}")
            raw = np.frombuffer(buf, np.uint8, count=min(bin_cnt, dlen), offset=payload)
            vals = (raw.astype(np.float32) - np.float32(offset)) / np.float32(scale)
            vals[raw == 0] = np.nan  # 0 is the missing-value convention
            radial[name] = vals
            h_max = max(h_max, len(vals))
        ts.append(collect)
        for k in _FIELDS:
            rows[k].append(radial.get(k))

    n = len(ts)
    if n == 0 or h_max == 0:
        raise ValueError("no radial data in file")
    out: dict = {
        "ts": np.asarray(ts, dtype=np.int64),
        # center height of gate i = (i+1)*resolution, i.e. 30, 60, ... m
        "height": np.arange(1, h_max + 1, dtype=np.float32) * np.float32(dist_res),
    }
    for k in _FIELDS:
        mat = np.full((n, h_max), np.nan, dtype=np.float32)
        for i, v in enumerate(rows[k]):
            if v is not None:
                mat[i, : len(v)] = v
        out[k] = mat
    return out


def read_hour(zip_path: str) -> dict:
    """Read a single hourly BIN.zip (or bare .BIN).

    Returns {'ts': int64 (N,) unix seconds (UTC), 'height': float32 (H,) m,
    'Z'/'V'/'W'/'LDR'/'SNR': float32 (N,H), missing = NaN}.
    """
    return _parse_bin(_load_bytes(zip_path))


def read_day(date_dir: str) -> dict:
    """Read all hourly files (.BIN/.BIN.zip) under one day's RAW_HH and concatenate them by time; same structure as read_hour.

    Missing hours are naturally skipped; when hours have different gate counts,
    the shorter ones are right-padded with NaN to the maximum gate count;
    finally rows are stably sorted by ts.
    """
    raw_dir = os.path.join(date_dir, "RAW_HH")
    if not os.path.isdir(raw_dir):
        raise FileNotFoundError(f"directory does not exist: {raw_dir}")
    files = sorted(
        f for f in os.listdir(raw_dir) if f.upper().endswith((".BIN", ".BIN.ZIP"))
    )
    if not files:
        raise FileNotFoundError(f"no BIN data files in directory: {raw_dir}")

    hours = [read_hour(os.path.join(raw_dir, f)) for f in files]
    h_max = max(len(h["height"]) for h in hours)
    ref = max(hours, key=lambda h: len(h["height"]))
    out: dict = {
        "ts": np.concatenate([h["ts"] for h in hours]),
        "height": ref["height"],
    }
    for k in _FIELDS:
        parts = []
        for h in hours:
            mat = h[k]
            if mat.shape[1] < h_max:  # right-pad shorter hours with missing values
                pad = np.full((mat.shape[0], h_max - mat.shape[1]), np.nan, np.float32)
                mat = np.hstack([mat, pad])
            parts.append(mat)
        out[k] = np.vstack(parts)
    order = np.argsort(out["ts"], kind="stable")
    out["ts"] = out["ts"][order]
    for k in _FIELDS:
        out[k] = out[k][order]
    return out


def _has_data(date_path: str) -> bool:
    """A date directory counts as having data only if it contains a non-empty RAW_HH."""
    raw_dir = os.path.join(date_path, "RAW_HH")
    try:
        return any(os.scandir(raw_dir))
    except OSError:
        return False


def list_dates(*roots: str) -> list[str]:
    """List the names of date directories (YYYYMMDD) that have data under roots, deduplicated and sorted.

    Supports both flat ({root}/{YYYYMMDD}) and year-layered
    ({root}/{YYYY}/{YYYYMMDD}) layouts.
    """
    dates: set[str] = set()
    for root in roots:
        if not os.path.isdir(root):
            continue
        for entry in os.listdir(root):
            p = os.path.join(root, entry)
            if not os.path.isdir(p):
                continue
            if _DATE_RE.match(entry):
                if _has_data(p):
                    dates.add(entry)
            elif _YEAR_RE.match(entry):
                for sub in os.listdir(p):
                    sp = os.path.join(p, sub)
                    if _DATE_RE.match(sub) and os.path.isdir(sp) and _has_data(sp):
                        dates.add(sub)
    return sorted(dates)
