"""Metrics layer: binary-classification metrics (pure numpy) + fold summary +
same-fold paired comparison.

Conventions: positive class = fog = 1. POD = fog recall; FAR = 1 - fog precision
(false alarm ratio, on the predicted-positive basis).
"""
from __future__ import annotations

import numpy as np

_EPS_KEYS_SKIP = ("confusion",)


def clf_metrics(pred: np.ndarray, y: np.ndarray) -> dict:
    """Metrics dict for 0/1 predictions vs 0/1 ground truth (pure numpy, no sklearn).

    Returns {'macro_f1','accuracy','pod','far','n','n_pos','confusion'};
    confusion = [[tn, fp], [fn, tp]] (rows = truth 0/1, columns = prediction 0/1).
    Division by zero always yields 0.0 (e.g. FAR=0 when there is no positive prediction).
    """
    p = np.asarray(pred).astype(np.int64).ravel()
    t = np.asarray(y).astype(np.int64).ravel()
    if p.shape != t.shape:
        raise ValueError(f"pred {p.shape} and y {t.shape} have mismatched shapes")
    tp = int(((p == 1) & (t == 1)).sum())
    fp = int(((p == 1) & (t == 0)).sum())
    fn = int(((p == 0) & (t == 1)).sum())
    tn = int(((p == 0) & (t == 0)).sum())

    def _f1(tp_, fp_, fn_):
        prec = tp_ / (tp_ + fp_) if (tp_ + fp_) > 0 else 0.0
        rec = tp_ / (tp_ + fn_) if (tp_ + fn_) > 0 else 0.0
        return 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0

    f1_pos = _f1(tp, fp, fn)
    f1_neg = _f1(tn, fn, fp)  # negative-class view: "tp"=tn, "fp"=fn, "fn"=fp
    n = tp + fp + fn + tn
    return {
        "macro_f1": (f1_pos + f1_neg) / 2.0,
        "accuracy": (tp + tn) / n if n > 0 else 0.0,
        "pod": tp / (tp + fn) if (tp + fn) > 0 else 0.0,
        "far": fp / (tp + fp) if (tp + fp) > 0 else 0.0,
        "n": n,
        "n_pos": tp + fn,
        "confusion": [[tn, fp], [fn, tp]],
    }


def summarize_folds(ms: list[dict]) -> dict:
    """List of per-fold metric dicts -> {'mean','std'} for each scalar key (std is
    the sample standard deviation ddof=1, std=0 for a single fold). Skips
    non-scalar keys (e.g. confusion)."""
    if not ms:
        raise ValueError("empty list of fold metrics")
    out: dict = {}
    for k in ms[0]:
        if k in _EPS_KEYS_SKIP or not np.isscalar(ms[0][k]):
            continue
        v = np.array([float(m[k]) for m in ms], dtype=float)
        out[k] = {"mean": float(v.mean()),
                  "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0}
    return out


def paired_delta(a: list[float], b: list[float]) -> dict:
    """Same-fold paired comparison a-b (model comparisons must be paired by fold).

    Returns {'delta': list of per-fold differences, 'mean', 'std', 'p'}, where p is
    the scipy paired t-test (two-sided). When the per-fold differences have zero
    variance the paired t is undefined: p=1.0 if the difference is always 0, p=0.0
    if it is always nonzero.
    """
    av, bv = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if av.shape != bv.shape or av.ndim != 1:
        raise ValueError("a/b must be equal-length 1-D sequences")
    if len(av) < 2:
        raise ValueError("paired comparison requires at least 2 folds")
    d = av - bv
    if np.allclose(d.std(ddof=1), 0.0):
        p = 1.0 if np.allclose(d.mean(), 0.0) else 0.0
    else:
        from scipy import stats
        p = float(stats.ttest_rel(av, bv).pvalue)
    return {"delta": d.tolist(), "mean": float(d.mean()),
            "std": float(d.std(ddof=1)), "p": p}
