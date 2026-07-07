"""Recompute the reported performance metrics from the released per-sample
predictions and compare them with the values in the paper.

The script recomputes the discrimination, calibration, severity, and hard-regime
metrics directly from the out-of-fold predictions in ./artifacts, and reports the
multi-lead and alarm metrics that require the full model to reproduce. It needs no
raw observations and no GPU.

Run:
    python verify_performance.py

Dependencies: numpy, scikit-learn (see requirements.txt). Each check is reported as
PASS or FAIL against the paper value, within a small tolerance for floating-point
and library differences.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score, brier_score_loss

ART = Path(__file__).resolve().parent / "artifacts"
SEV_EDGES = (500.0, 1000.0, 10000.0)   # visibility (m) -> 4 severity classes (0 = densest)
FOG_THR = 1000.0                        # WMO fog: vis < 1 km
TOL = 0.01                              # absolute tolerance for a PASS

_n_pass = 0
_n_fail = 0


def check(name: str, got: float, expected: float, tol: float = TOL, fmt: str = "{:.3f}") -> None:
    global _n_pass, _n_fail
    ok = abs(got - expected) <= tol
    _n_pass += ok
    _n_fail += not ok
    flag = "PASS" if ok else "FAIL"
    print(f"  [{flag}] {name:<46} recomputed={fmt.format(got)}  paper={fmt.format(expected)}")


def severity_class(vis_m: np.ndarray) -> np.ndarray:
    c = np.zeros_like(vis_m, dtype=int)
    for e in SEV_EDGES:
        c = c + (vis_m >= e).astype(int)
    return c


def ece(p: np.ndarray, y: np.ndarray, n_bins: int = 10) -> float:
    """Expected calibration error with equal-width probability bins."""
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, bins) - 1, 0, n_bins - 1)
    e = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            e += m.mean() * abs(p[m].mean() - y[m].mean())
    return e


# ---------------------------------------------------------------- 1. nowcaster
def verify_nowcaster() -> None:
    print("\n[1] Single-level LR alarm nowcaster (h=0) -- recomputed from artifacts/oof.npz")
    print("    (this is the out-of-fold LR model used for the operational alarm; the multi-lead")
    print("     StaticMLP/FogCast ROC-AUC 0.95-0.97 is in section [4]. Key claim here: calibration.)")
    d = np.load(ART / "oof.npz")
    y = d["y"].astype(int)
    ok = np.isfinite(d["p_cal"])
    y, p_raw, p_cal = y[ok], d["p_raw"][ok], d["p_cal"][ok]
    print(f"      samples={len(y):,}  base rate={y.mean()*100:.2f}%")
    check("ROC-AUC (calibrated OOF)", roc_auc_score(y, p_cal), 0.960, tol=0.01)
    check("Brier (calibrated)", brier_score_loss(y, p_cal), 0.014, tol=0.005)
    check("ECE before calibration (raw)", ece(p_raw, y), 0.065, tol=0.02)
    check("ECE after calibration  (paper: 0.065 -> 0.007)", ece(p_cal, y), 0.007, tol=0.01)


# ----------------------------------------------------------- 2. severity models
def verify_severity() -> None:
    print("\n[2] Visibility-severity macro-F1 -- recomputed per-fold from artifacts/fogvis_oof.npz")
    d = np.load(ART / "fogvis_oof.npz")
    vis, fold = d["vis"], d["fold"]
    yt = severity_class(vis)
    print(f"      samples={len(vis):,}  fog rate={(vis<FOG_THR).mean()*100:.1f}%  "
          f"folds={len(np.unique(fold))}  (paper: 22,289 / 5.2% / 438 groups, 5 folds)")
    expected = {
        "sev_LRsev_RH0": 0.239, "sev_LRsev_MWR18": 0.325, "sev_MLPsev_MWR18": 0.486,
        "sev_FogVisNet": 0.463, "sev_FogVisNet_MWRonly": 0.421, "sev_FogVisNet_hybrid": 0.503,
    }
    label = {"sev_LRsev_RH0": "LR (RH0)", "sev_LRsev_MWR18": "LR (18-D)",
             "sev_MLPsev_MWR18": "MLP (18-D, main)", "sev_FogVisNet": "FogVisNet (radar)",
             "sev_FogVisNet_MWRonly": "FogVisNet (MWR-only)", "sev_FogVisNet_hybrid": "FogVisNet (hybrid)"}
    for key, exp in expected.items():
        pred = d[key]
        f1s = [f1_score(yt[fold == k], pred[fold == k], average="macro") for k in np.unique(fold)]
        check(f"macro-F1 {label[key]}", float(np.mean(f1s)), exp)


# --------------------------------------------------- 3. hard-regime radar gain
def verify_hard_regime() -> None:
    print("\n[3] Near-saturated hard regime (RH0>=95%) fog-CSI -- recomputed from artifacts/fogvis_oof.npz")
    d = np.load(ART / "fogvis_oof.npz")
    vis, rh0 = d["vis"], d["rh0"]
    sel = rh0 >= 95.0
    yfog = (vis[sel] < FOG_THR)

    def csi(predclass):
        pf = np.isin(predclass[sel], (0, 1))   # severity {0,1} == vis < 1 km == fog
        tp = (pf & yfog).sum(); fp = (pf & ~yfog).sum(); fn = (~pf & yfog).sum()
        return tp / (tp + fp + fn) if (tp + fp + fn) else 0.0
    print(f"      hard-regime samples={sel.sum():,}  fog rate={yfog.mean()*100:.0f}%  (paper: 3305 / ~21%)")
    check("fog-CSI  FogVisNet (fusion)", csi(d["sev_FogVisNet"]), 0.302)
    check("fog-CSI  FogVisNet (MWR-only)", csi(d["sev_FogVisNet_MWRonly"]), 0.271)
    check("fog-CSI  MLP (scalar)", csi(d["sev_MLPsev_MWR18"]), 0.250)


# ---------------------------------------------- 4. logged multi-lead / replay
def report_logged() -> None:
    print("\n[4] Multi-lead skill & operational alarm -- from experiment logs (require full re-training to recompute)")
    fc = json.load(open(ART / "fogcast_result.json", encoding="utf-8"))
    H = fc["horizons"]
    auc = {m: [round(r["AUC"], 3) for r in fc["models"][m]] for m in ("persistence", "StaticMLP", "FogCast")}
    print(f"      lead (min)      {H}")
    print(f"      ROC-AUC MLP     {auc['StaticMLP']}")
    print(f"      ROC-AUC FogCast {auc['FogCast']}")
    print(f"      ROC-AUC persist {auc['persistence']}")
    onset = [round(r["onset_AUC"], 3) for r in fc["models"]["StaticMLP"] if r["onset_AUC"] == r["onset_AUC"]]
    print(f"      onset-AUC MLP   {onset}   (paper: ~0.94 at 3 h)")

    rp = json.load(open(ART / "replay_report_raw.json", encoding="utf-8"))
    for p in rp["periods"]:
        d = p["first_alarm_delta_min"]
        print(f"      [{p['period']}] hit {p['n_hit']}/{p['n_events']} = {p['hit_rate']:.2f}  "
              f"| first-alert median {d['median']/60:.1f} h  | false episodes {p['n_false_episodes']}")

    ls = json.load(open(ART / "label_swap_controlled.json", encoding="utf-8"))["periods"]["2026"]
    print(f"      controlled label swap (2026 hold-out): vs 41-manual "
          f"{ls['gold_41_manual']['hit_rate']:.2f} -> vs 71-reconstructed {ls['gold_71_reconstructed']['hit_rate']:.2f}")


if __name__ == "__main__":
    print("=" * 78)
    print("SEA-FOG NOWCASTING -- INDEPENDENT PERFORMANCE VERIFICATION")
    print("=" * 78)
    verify_nowcaster()
    verify_severity()
    verify_hard_regime()
    report_logged()
    print("\n" + "=" * 78)
    print(f"RECOMPUTED CHECKS: {_n_pass} passed, {_n_fail} failed (tolerance {TOL}).")
    print("Section [4] values are read from experiment logs (re-train with the code to reproduce).")
    print("=" * 78)
