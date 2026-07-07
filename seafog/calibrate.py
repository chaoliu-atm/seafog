"""Calibration layer: out-of-group OOF raw probabilities + out-of-group isotonic calibration.

Leakage-prevention chain (both stages are out-of-group):
1. p_raw: with grouped K-fold (splits.group_kfold, positive groups stratified),
   the probability of a sample in fold k is produced by an LR trained on the
   remaining folds -- the model never saw the date group of that sample;
   within-fold standardization (nanmean/nanstd come only from the training
   folds, NaN -> imputed with the training-fold mean, same preprocessing as
   baselines.lr_fit_predict).
2. p_cal: when calibrating fold k, isotonic regression is fit only on the
   (p_raw, y) of the remaining folds -- the calibration mapping is likewise
   out-of-group, preventing the calibrator from memorizing this fold's labels.

Depends only on this package's splits/baselines.
"""
from __future__ import annotations

import numpy as np

from .baselines import _fit_scaler, _transform
from .splits import group_kfold


def fold_assignment(y: np.ndarray, groups: np.ndarray, n_folds: int = 5,
                    seed: int = 42) -> tuple[np.ndarray, dict]:
    """Grouped K-fold assignment (positive-sample groups stratified, to avoid a
    validation fold with no fog group).

    Returns (fold_id, fold_of_group):
    fold_id is int64 with the same shape as the samples (the fold each sample
    belongs to as a validation sample);
    fold_of_group = {group id: fold number}.
    """
    g = np.asarray(groups).ravel()
    y_ = np.asarray(y).astype(np.int64).ravel()
    if g.shape != y_.shape:
        raise ValueError(f"groups {g.shape} and y {y_.shape} have mismatched shapes")
    pos_groups = np.unique(g[y_ == 1])
    folds = group_kfold(g, n_folds=n_folds, seed=seed,
                        stratify_pos_groups=pos_groups if len(pos_groups) else None)
    fold_id = np.full(g.shape, -1, dtype=np.int64)
    for k, (_, va) in enumerate(folds):
        fold_id[va] = k
    uniq, first = np.unique(g, return_index=True)
    fold_of_group = {u: int(fold_id[i]) for u, i in zip(uniq, first)}
    return fold_id, fold_of_group


def _lr_proba(Xtr: np.ndarray, ytr: np.ndarray, Xva: np.ndarray,
              seed: int) -> np.ndarray:
    """P(fog) probability from within-fold standardization (training-fold
    nanmean/nanstd, NaN->0) + LR(balanced)."""
    from sklearn.linear_model import LogisticRegression

    Xtr = np.asarray(Xtr, dtype=float)
    Xva = np.asarray(Xva, dtype=float)
    if Xtr.ndim == 1:
        Xtr, Xva = Xtr[:, None], Xva[:, None]
    mu, sd = _fit_scaler(Xtr)
    clf = LogisticRegression(class_weight="balanced", max_iter=1000,
                             random_state=seed)
    clf.fit(_transform(Xtr, mu, sd), np.asarray(ytr).astype(np.int64).ravel())
    return clf.predict_proba(_transform(Xva, mu, sd))[:, 1]


def oof_probs(X: np.ndarray, y: np.ndarray, groups: np.ndarray,
              n_folds: int = 5, seed: int = 42, lr_seed: int = 0) -> np.ndarray:
    """Train LogisticRegression(class_weight='balanced', max_iter=1000) with
    grouped K-fold and output the full OOF raw probabilities (N,). Within-fold
    standardization (nan -> imputed with the training-fold mean).

    Convenience wrapper: equivalent to run_oof_pipeline(...)['p_raw']. When fold
    numbers/calibration are needed, use run_oof_pipeline to get everything at once.
    """
    return run_oof_pipeline(X, y, groups, n_folds=n_folds, seed=seed,
                            lr_seed=lr_seed)["p_raw"]


def oof_calibrate(p_raw: np.ndarray, y: np.ndarray, groups: np.ndarray,
                  fold_of_group: dict) -> np.ndarray:
    """Out-of-group isotonic calibration: when calibrating fold k, fit
    sklearn IsotonicRegression(out_of_bounds='clip') on the (p_raw, y) of the
    remaining folds. Returns the calibrated probabilities (N,).

    Samples with NaN p_raw (e.g. folds not trained in smoke mode) neither
    participate in the fit nor receive a calibrated value (kept NaN).
    fold_of_group is produced by fold_assignment / run_oof_pipeline.
    """
    from sklearn.isotonic import IsotonicRegression

    p = np.asarray(p_raw, dtype=float).ravel()
    y_ = np.asarray(y).astype(np.int64).ravel()
    g = np.asarray(groups).ravel()
    if not (p.shape == y_.shape == g.shape):
        raise ValueError("p_raw / y / groups have mismatched shapes")
    uniq, inv = np.unique(g, return_inverse=True)
    try:
        fold = np.array([int(fold_of_group[u]) for u in uniq], dtype=np.int64)[inv]
    except KeyError as e:
        raise KeyError(f"fold_of_group is missing group {e.args[0]!r}") from None

    ok = np.isfinite(p)
    p_cal = np.full(p.shape, np.nan, dtype=float)
    for k in np.unique(fold[ok]):
        tr = ok & (fold != k)          # the calibrator sees only out-of-group folds
        va = ok & (fold == k)
        if tr.sum() == 0:
            continue
        ir = IsotonicRegression(out_of_bounds="clip")
        ir.fit(p[tr], y_[tr])
        p_cal[va] = ir.predict(p[va])
    return p_cal


def run_oof_pipeline(X: np.ndarray, y: np.ndarray, groups: np.ndarray,
                     n_folds: int = 5, seed: int = 42, lr_seed: int = 0,
                     max_folds: int | None = None) -> dict:
    """oof_probs + oof_calibrate combined (fold assignment computed only once).

    Returns {'p_raw': (N,) OOF raw probabilities, 'p_cal': (N,) out-of-group
    isotonic-calibrated probabilities, 'fold_id': (N,) int64 fold numbers,
    'fold_of_group': {group id: fold number}}.

    max_folds: for smoke/debug use -- only train the models for the first
    max_folds folds, leaving the p_raw/p_cal of the remaining folds as NaN
    (the fold partition itself is still done with n_folds, ensuring the fold
    membership matches a full run).
    """
    Xa = np.asarray(X, dtype=float)
    if Xa.ndim == 1:
        Xa = Xa[:, None]
    y_ = np.asarray(y).astype(np.int64).ravel()
    if Xa.shape[0] != y_.shape[0]:
        raise ValueError(f"X {Xa.shape} and y {y_.shape} have mismatched row counts")
    fold_id, fold_of_group = fold_assignment(y_, groups, n_folds=n_folds, seed=seed)

    p_raw = np.full(y_.shape, np.nan, dtype=float)
    todo = range(n_folds) if max_folds is None else range(min(max_folds, n_folds))
    for k in todo:
        va = fold_id == k
        tr = ~va
        p_raw[va] = _lr_proba(Xa[tr], y_[tr], Xa[va], seed=lr_seed)
    p_cal = oof_calibrate(p_raw, y_, groups, fold_of_group)
    return {"p_raw": p_raw, "p_cal": p_cal, "fold_id": fold_id,
            "fold_of_group": fold_of_group}
