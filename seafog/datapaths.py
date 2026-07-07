"""Centralized data-root resolution for the raw-observation readers.

The published reproducibility package works entirely from the derived files in
``artifacts/`` and never touches raw observations, so this module is only
exercised if you point it at your own raw archive. Set the environment variable
``SEAFOG_DATA_ROOT`` to that archive's root; if it is unset, a placeholder path
is returned and the raw readers simply stay dormant (the npz/json artifacts still
load and every reported metric still recomputes).

Expected layout under ``SEAFOG_DATA_ROOT`` (adapt the reader modules to your own
naming if it differs):
  - ``aws-vis.csv``            per-minute visibility ground truth
  - ``mwr/<year>/``            microwave-radiometer CP profiles by year
  - ``radar/``                 millimeter-wave cloud-radar archive
"""
from __future__ import annotations

import os
from pathlib import Path

#: Placeholder used when SEAFOG_DATA_ROOT is not set (raw readers stay dormant).
_PLACEHOLDER = "SEAFOG_DATA_ROOT_NOT_SET"


def data_root() -> Path:
    """Return the raw-data root from ``SEAFOG_DATA_ROOT`` (else a placeholder)."""
    env = os.environ.get("SEAFOG_DATA_ROOT")
    return Path(env) if env else Path(_PLACEHOLDER)


DATA_ROOT = data_root()

#: Per-minute visibility ground-truth CSV.
VIS_CSV = str(DATA_ROOT / "aws-vis.csv")

#: Microwave-radiometer CP profile roots, one per year.
MWR_ROOTS = [str(DATA_ROOT / "mwr" / y) for y in ("2024", "2025", "2026")]

#: Millimeter-wave cloud-radar raw archive root.
RADAR_ROOT = str(DATA_ROOT / "radar")
