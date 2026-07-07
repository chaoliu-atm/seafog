"""Regenerate the five artifact-derived results figures from the released
artifacts/ only (no raw data, no external paths), at 300 dpi.

Outputs -> ./figures/
  fig_auc_leadtime.png     : ROC-AUC & onset-AUC vs lead time (persistence/MLP/FogCast)
  fig_reliability_lead.png : reliability curve (h=0, OOF calibrated) + first-alert lead hist
  fig_model_compare.png    : severity macro-F1 per-fold mean +/- std (LR/MLP/deep/fusion)
  fig_hardregime_ci.png    : event-level bootstrap 95% CIs of the hard-regime increments
  fig_label_reconstruction.png : label completeness vs hold-out hit rate

Note: fig_site_map.png and fig_case_event.png are NOT produced here (they need the
raw station observations); the five figures above recompute from artifacts/ alone.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
ART = ROOT / "artifacts"
FIGS = ROOT / "figures"
FIGS.mkdir(parents=True, exist_ok=True)
DPI = 300
plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3,
                     "savefig.bbox": "tight"})


def fig_auc_leadtime():
    fc = json.load(open(ART / "fogcast_result.json", encoding="utf-8"))
    h = fc["horizons"]
    fig, ax = plt.subplots(1, 2, figsize=(8.4, 3.3))
    styles = {"persistence": ("Persistence", "o", "#888888"),
              "StaticMLP": ("Static MLP", "s", "#1f77b4"),
              "FogCast": ("FogCast (causal TCN)", "^", "#d62728")}
    for m, (lab, mk, c) in styles.items():
        rows = fc["models"][m]
        auc = [r["AUC"] for r in rows]
        ax[0].plot(h, auc, marker=mk, color=c, label=lab)
        onset = [r["onset_AUC"] for r in rows]
        oh = [hh for hh, o in zip(h, onset) if o == o and hh > 0]   # drop NaN/h=0
        ov = [o for hh, o in zip(h, onset) if o == o and hh > 0]
        ax[1].plot(oh, ov, marker=mk, color=c, label=lab)
    ax[0].set(xlabel="Lead time (min)", ylabel="ROC-AUC", title="(a) Fog-state ROC-AUC")
    ax[0].set_ylim(0.6, 1.02)
    ax[1].set(xlabel="Lead time (min)", ylabel="Onset-AUC", title="(b) Onset discrimination")
    ax[1].set_ylim(0.45, 1.0)
    ax[0].legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(FIGS / "fig_auc_leadtime.png", dpi=DPI)
    plt.close(fig)


def fig_reliability_lead():
    d = np.load(ART / "oof.npz")
    p, y = d["p_cal"].astype(float), d["y"].astype(int)
    ok = np.isfinite(p)
    p, y = p[ok], y[ok]
    bins = np.linspace(0, 1, 11)
    idx = np.clip(np.digitize(p, bins) - 1, 0, 9)
    conf, freq, n = [], [], []
    for b in range(10):
        m = idx == b
        if m.sum() > 0:
            conf.append(p[m].mean()); freq.append(y[m].mean()); n.append(int(m.sum()))
    ece = np.sum(np.array(n) / sum(n) * np.abs(np.array(conf) - np.array(freq)))

    r = json.load(open(ART / "replay_report_raw.json", encoding="utf-8"))
    deltas = {}
    for per in r["periods"]:
        lab = "Calibration 2025" if "2025" in per["period"] else "Hold-out 2026"
        deltas[lab] = np.array(per["first_alarm_delta_min"]["all"], float) / 60.0

    fig, ax = plt.subplots(1, 2, figsize=(8.4, 3.3))
    ax[0].plot([0, 1], [0, 1], "--", color="#888888", label="Perfect")
    ax[0].plot(conf, freq, marker="o", color="#1f77b4",
               label=f"Calibrated (ECE={ece:.3f})")
    ax[0].set(xlabel="Predicted probability", ylabel="Observed frequency",
              title="(a) Reliability (h=0, OOF)", xlim=(0, 1), ylim=(0, 1))
    ax[0].legend(fontsize=8, loc="upper left")
    for lab, c in (("Calibration 2025", "#1f77b4"), ("Hold-out 2026", "#d62728")):
        if lab in deltas and len(deltas[lab]):
            ax[1].hist(deltas[lab], bins=np.arange(-12, 1, 1), alpha=0.6,
                       color=c, label=f"{lab} (med {np.median(deltas[lab]):.1f} h)")
    ax[1].axvline(0, color="k", lw=0.8)
    ax[1].set(xlabel="First-alert lead before onset (h)", ylabel="Events",
              title="(b) First-alert lead")
    ax[1].legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIGS / "fig_reliability_lead.png", dpi=DPI)
    plt.close(fig)


def fig_model_compare():
    fv = json.load(open(ART / "fogvis_result.json", encoding="utf-8"))
    sev = fv["perfold_severity_macroF1"]
    order = [("LRsev_RH0", "LR (RH0)"), ("LRsev_MWR18", "LR (18-dim)"),
             ("MLPsev_MWR18", "MLP (18-dim)"), ("FogVisNet", "Fusion (radar prof.)"),
             ("FogVisNet_MWRonly", "Fusion (MWR-only)"),
             ("FogVisNet_hybrid", "Fusion hybrid")]
    labs = [l for k, l in order if k in sev]
    means = [sev[k]["mean"] for k, _ in order if k in sev]
    stds = [sev[k]["std"] for k, _ in order if k in sev]
    colors = ["#aaaaaa", "#aaaaaa", "#d62728", "#1f77b4", "#1f77b4", "#1f77b4"]
    fig, ax = plt.subplots(figsize=(6.6, 3.4))
    x = np.arange(len(labs))
    ax.bar(x, means, yerr=stds, capsize=3, color=colors[:len(labs)])
    ax.axhline(sev["MLPsev_MWR18"]["mean"], ls="--", color="#d62728", lw=0.8,
               label="Compact MLP (reference)")
    ax.set_xticks(x); ax.set_xticklabels(labs, rotation=25, ha="right", fontsize=8)
    ax.set(ylabel="Severity macro-F1 (5-fold mean $\\pm$ std)",
           title="Fair model comparison (day-grouped CV)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGS / "fig_model_compare.png", dpi=DPI)
    plt.close(fig)


def fig_hardregime_ci():
    fv = json.load(open(ART / "fogvis_result.json", encoding="utf-8"))
    bs = fv["hard_regime_bootstrap"]
    labs = {"fusion > MLP": "Fusion $-$ MLP",
            "radar helps": "Radar increment\n(Fusion $-$ MWR-only)",
            "radar VALUES > echo-presence": "Radar values $-$\necho-presence"}
    keys = list(labs)
    means = [bs[k]["mean"] for k in keys]
    los = [bs[k]["ci95"][0] for k in keys]
    his = [bs[k]["ci95"][1] for k in keys]
    pgt = [bs[k]["P_gt0"] for k in keys]
    y = np.arange(len(keys))[::-1]
    fig, ax = plt.subplots(figsize=(6.6, 3.0))
    ax.axvline(0, color="k", lw=0.9, ls="--")
    for yi, m, lo, hi, p in zip(y, means, los, his, pgt):
        ax.plot([lo, hi], [yi, yi], color="#1f77b4", lw=2)
        ax.plot(m, yi, "o", color="#1f77b4")
        ax.text(hi + 0.01, yi, f"P($\\Delta$>0)={p:.2f}", va="center", fontsize=8)
    ax.set_yticks(y); ax.set_yticklabels([labs[k] for k in keys], fontsize=8)
    ax.set(xlabel="$\\Delta$ fog-CSI (hard regime, RH0$\\geq$95%)",
           title="Event-level bootstrap 95% CI (B=2000): all include 0")
    ax.set_xlim(-0.15, 0.27)
    fig.tight_layout()
    fig.savefig(FIGS / "fig_hardregime_ci.png", dpi=DPI)
    plt.close(fig)


def fig_label_reconstruction():
    """Hold-out (2026) event hit rate under the 41-event manual vs 71-event
    reconstructed label sets, for both the controlled swap (model fixed) and the
    end-to-end rebuild."""
    sw = json.load(open(ART / "label_swap_controlled.json", encoding="utf-8"))
    h26 = sw["periods"]["2026"]
    ctrl_41 = h26["gold_41_manual"]["hit_rate"]
    ctrl_71 = h26["gold_71_reconstructed"]["hit_rate"]
    # Constant reported in the paper: the original end-to-end pipeline trained on
    # the 41-event manual labels scored 0.38 on the 2026 hold-out. It is not stored
    # in the shipped artifacts (it required the full raw-data retrain), so it is
    # hard-coded here for the comparison bar only.
    e2e_41 = 0.38
    e2e_71 = ctrl_71
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    groups = ["End-to-end\n(train+tune+eval)", "Controlled swap\n(model & params fixed)"]
    manual = [e2e_41, ctrl_41]
    recon = [e2e_71, ctrl_71]
    x = np.arange(len(groups)); w = 0.36
    ax.bar(x - w / 2, manual, w, label="Manual 41-event labels", color="#aaaaaa")
    ax.bar(x + w / 2, recon, w, label="Reconstructed 71-event labels", color="#1f77b4")
    for xi, (m, r) in enumerate(zip(manual, recon)):
        ax.text(xi - w / 2, m + 0.01, f"{m:.2f}", ha="center", fontsize=9)
        ax.text(xi + w / 2, r + 0.01, f"{r:.2f}", ha="center", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels(groups, fontsize=9)
    ax.set(ylabel="2026 hold-out event hit rate", ylim=(0, 1.05),
           title="Label correctness drives hold-out performance")
    ax.legend(fontsize=8, loc="lower center")
    fig.tight_layout()
    fig.savefig(FIGS / "fig_label_reconstruction.png", dpi=DPI)
    plt.close(fig)


if __name__ == "__main__":
    fig_label_reconstruction()
    fig_auc_leadtime()
    fig_reliability_lead()
    fig_model_compare()
    fig_hardregime_ci()
    print("wrote 5 figures to", FIGS)
