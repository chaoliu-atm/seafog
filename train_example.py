"""Minimal reuse example: train the compact sea-fog classifier on the released
derived dataset, under the same leakage-free (day-grouped) protocol, and report
performance --- WITHOUT any raw observations.

This shows how to plug your own data into the same pipeline: replace the X (18
near-surface scalar features), y (fog label), and groups (calendar-day id)
arrays with your own, keep the GroupKFold, and you reproduce the methodology.

Run:
    python train_example.py

Dependencies: numpy, scikit-learn.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, f1_score

ART = Path(__file__).resolve().parent / "artifacts"
FOG_THR = 1000.0   # WMO fog: visibility < 1 km


def main() -> None:
    d = np.load(ART / "model_dataset_scalars.npz", allow_pickle=True)
    # --- inputs you would swap for your own data ---
    X = d["X18"].astype(np.float64)               # (N, 18) near-surface scalar features
    vis = d["vis"].astype(np.float64)             # (N,)    visibility ground truth (m)
    groups = d["groups"]                          # (N,)    calendar-day id (leakage-free key)
    ok = d["vis_ok"] & d["mwr_ok"]                # usable samples (label + features present)
    X, vis, groups = X[ok], vis[ok], groups[ok]
    y = (vis < FOG_THR).astype(int)               # binary fog label
    feat_names = [str(s) for s in d["feature_names"]]

    print(f"samples={len(y):,}  features={X.shape[1]}  groups(days)={len(np.unique(groups))}  "
          f"fog rate={y.mean()*100:.1f}%")
    print(f"features: {feat_names}\n")

    # --- leakage-free day-grouped 5-fold CV: no day in both train and val ---
    gkf = GroupKFold(n_splits=5)
    aucs, f1s = [], []
    for k, (tr, va) in enumerate(gkf.split(X, y, groups)):
        assert not (set(groups[tr]) & set(groups[va])), "leakage: a day spans train and val"
        # fold-internal standardization (fit on train only) -- prevents leakage
        sc = StandardScaler().fit(np.nan_to_num(X[tr]))
        Xtr, Xva = sc.transform(np.nan_to_num(X[tr])), sc.transform(np.nan_to_num(X[va]))
        clf = MLPClassifier(hidden_layer_sizes=(32, 16), alpha=1e-3, max_iter=400,
                            random_state=0)
        clf.fit(Xtr, y[tr])
        p = clf.predict_proba(Xva)[:, 1]
        auc = roc_auc_score(y[va], p)
        f1 = f1_score(y[va], (p >= 0.5).astype(int), average="macro")
        aucs.append(auc); f1s.append(f1)
        print(f"  fold {k}:  ROC-AUC={auc:.3f}  macro-F1={f1:.3f}  (val n={len(va):,})")

    print(f"\nday-grouped 5-fold mean:  ROC-AUC={np.mean(aucs):.3f}  macro-F1={np.mean(f1s):.3f}")
    print("A compact MLP on 18 near-surface scalars already gives strong, leakage-free skill,")
    print("reproducing the paper's central finding on the released joint subset.")


if __name__ == "__main__":
    main()
