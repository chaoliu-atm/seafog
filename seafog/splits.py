"""Splitting layer: group (calendar-day) K-fold, groups never cross folds.

Group ids come from seafog.labels.day_groups (a cross-midnight event puts
its multiple days in the same group); this module only assigns "groups" to
folds without leakage.
"""
from __future__ import annotations

import warnings

import numpy as np


def group_kfold(group_id: np.ndarray, n_folds: int = 5, seed: int = 42,
                stratify_pos_groups: np.ndarray | None = None
                ) -> list[tuple[np.ndarray, np.ndarray]]:
    """Group K-fold (samples in the same group never cross folds).

    If stratify_pos_groups is given (the set of group ids containing positive
    samples), positive-sample groups and the remaining groups are each shuffled
    and assigned to folds round-robin, preventing a fold's validation set from
    having no fog group.
    Returns [(train_idx, val_idx), ...] of length n_folds, indices as int64
    arrays.
    """
    g = np.asarray(group_id)
    uniq = np.unique(g)
    if n_folds < 2:
        raise ValueError(f"n_folds must be >= 2, got {n_folds}")
    if len(uniq) < n_folds:
        raise ValueError(f"number of groups {len(uniq)} < n_folds {n_folds}, cannot do group K-fold")

    rng = np.random.default_rng(seed)
    if stratify_pos_groups is not None:
        pos_set = np.unique(np.asarray(stratify_pos_groups))
        is_pos = np.isin(uniq, pos_set)
        pos, neg = uniq[is_pos].copy(), uniq[~is_pos].copy()
        if len(pos) < n_folds:
            warnings.warn(f"only {len(pos)} positive-sample groups < n_folds {n_folds}, "
                          "some folds' validation sets will have no fog group")
        rng.shuffle(pos)
        rng.shuffle(neg)
        ordered = np.concatenate([pos, neg])  # positives first then negatives, continuous round-robin -> most balanced positive-group count per fold
    else:
        ordered = uniq.copy()
        rng.shuffle(ordered)

    fold_of = {grp: i % n_folds for i, grp in enumerate(ordered)}
    fold_arr = np.array([fold_of[x] for x in g])

    folds: list[tuple[np.ndarray, np.ndarray]] = []
    for f in range(n_folds):
        va = np.flatnonzero(fold_arr == f).astype(np.int64)
        tr = np.flatnonzero(fold_arr != f).astype(np.int64)
        folds.append((tr, va))
    return folds
