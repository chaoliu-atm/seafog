"""Baseline layer: univariate threshold baseline (tuned within each fold) +
logistic-regression baseline.

Note: unrelated to the old baselines.py at the repository root (archived,
read-only); this module is implemented from scratch.
"""
from __future__ import annotations

import warnings

import numpy as np

from .metrics import clf_metrics

_N_GRID = 200


def fit_threshold(x_train: np.ndarray, y_train: np.ndarray) -> float:
    """Univariate threshold baseline: using training-fold data only, sweep
    candidate thresholds over a training-fold quantile grid (~200 points) and
    take the one maximizing macro_f1. Prediction rule = (x > thr); predicts 0
    when x is NaN."""
    x = np.asarray(x_train, dtype=float).ravel()
    y = np.asarray(y_train).astype(np.int64).ravel()
    finite = np.isfinite(x)
    if not finite.any():
        raise ValueError("x_train is all NaN/inf, cannot fit a threshold")
    cand = np.unique(np.quantile(x[finite], np.linspace(0.0, 1.0, _N_GRID)))
    best_thr, best_f1 = float(cand[0]), -1.0
    for thr in cand:
        pred = (x > thr).astype(np.int64)  # NaN > thr is False -> predicts 0
        f1 = clf_metrics(pred, y)["macro_f1"]
        if f1 > best_f1:
            best_f1, best_thr = f1, float(thr)
    return best_thr


def _fit_scaler(Xtr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Training-fold nanmean/nanstd (all-NaN column -> mean=0; std non-finite
    or 0 -> 1)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN column
        mu = np.nanmean(Xtr, axis=0)
        sd = np.nanstd(Xtr, axis=0)
    mu = np.where(np.isfinite(mu), mu, 0.0)
    sd = np.where(np.isfinite(sd) & (sd > 0), sd, 1.0)
    return mu, sd


def _transform(X: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    z = (X - mu) / sd
    z[~np.isfinite(z)] = 0.0  # NaN -> imputed with the standardized-space mean (=0)
    return z


def lr_fit_predict(Xtr: np.ndarray, ytr: np.ndarray, Xva: np.ndarray,
                   seed: int = 0) -> np.ndarray:
    """Within-fold standardization (training-fold nanmean/nanstd, NaN -> 0) +
    LogisticRegression(class_weight='balanced', max_iter=1000).
    Scaling parameters come only from the training fold (leakage prevention).
    Returns validation-fold 0/1 predictions (int8)."""
    from sklearn.linear_model import LogisticRegression

    Xtr = np.asarray(Xtr, dtype=float)
    Xva = np.asarray(Xva, dtype=float)
    if Xtr.ndim == 1:
        Xtr, Xva = Xtr[:, None], Xva[:, None]
    mu, sd = _fit_scaler(Xtr)
    clf = LogisticRegression(class_weight="balanced", max_iter=1000,
                             random_state=seed)
    clf.fit(_transform(Xtr, mu, sd), np.asarray(ytr).astype(np.int64).ravel())
    return clf.predict(_transform(Xva, mu, sd)).astype(np.int8)
