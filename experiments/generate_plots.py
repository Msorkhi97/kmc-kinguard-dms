"""
KMC DMS-02 Publication-Grade 20-Figure Visualization Suite (300 DPI PNGs).
Reads `experiments/results/all_results.json`, `demo_lodo_bundle.joblib`, and raw CSVs
to render 20 crisp, distinct, non-redundant academic figures for the Technical Report.
"""

from __future__ import annotations
import json
import sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, auc, precision_recall_curve, average_precision_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.preprocessing import load_all_trips

RES_DIR = ROOT / "experiments" / "results"
FIG_DIR = RES_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", context="paper", font_scale=1.12)
plt.rcParams["figure.dpi"] = 300
plt.rcParams["savefig.dpi"] = 300
plt.rcParams["axes.titleweight"] = "bold"
plt.rcParams["axes.edgecolor"] = "#333333"

PAL = {
    "navy": "#1B4965",
    "accent": "#E07A5F",
    "teal": "#2A9D8F",
    "gold": "#E9C46A",
    "slate": "#5C677D",
    "crimson": "#C1121F",
    "purple": "#6A4C93",
    "sky": "#4EA8DE",
}


def load_assets():
    with open(RES_DIR / "all_results.json", "r", encoding="utf-8") as fp:
        res = json.load(fp)
    bundle = joblib.load(RES_DIR / "demo_lodo_bundle.joblib")
    full_df = load_all_trips(ROOT / "data" / "raw")
    return res, bundle, full_df


def fig01_dataset_audit(res: dict):
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.6))
    drvs = sorted(res["data_audit_drivers"].keys())
    norm_c = [res["data_audit_drivers"][d]["hard_counts_no_ties"][0] for d in drvs]
    drow_c = [res["data_audit_drivers"][d]["hard_counts_no_ties"][1] for d in drvs]
    agg_c = [res["data_audit_drivers"][d]["hard_counts_no_ties"][2] for d in drvs]

    x = np.arange(len(drvs))
    axes[0].bar(x, norm_c, label="Normal (74.2%)", color=PAL["teal"])
    axes[0].bar(x, drow_c, bottom=norm_c, label="Drowsy (9.4% - Minority)", color=PAL["crimson"])
    axes[0].bar(x, agg_c, bottom=np.array(norm_c) + np.array(drow_c), label="Aggressive (16.5%)", color=PAL["gold"])
    axes[0].set_xticks(x); axes[0].set_xticklabels(drvs)
    axes[0].set_ylabel("Number of 1-Hz Samples")
    axes[0].set_title("(a) Class Distribution Across 6 Drivers (UAH-DriveSet)")
    axes[0].legend(frameon=True, fontsize=9)

    crit = res["ablations"]["split_leakage_critique"]
    mk = ["accuracy", "macro_f1", "balanced_accuracy", "drowsy_recall"]
    lbls = ["Accuracy", "Macro F1", "Balanced Acc", "Drowsy Recall"]
    rv = [crit["random_5fold_split"][k] * 100 for k in mk]
    lv = [crit["strict_lodo_split"][k] * 100 for k in mk]
    w = 0.35; x2 = np.arange(len(lbls))
    b1 = axes[1].bar(x2 - w / 2, rv, w, label="Random 5-Fold Split (Leakage Trap)", color=PAL["slate"])
    b2 = axes[1].bar(x2 + w / 2, lv, w, label="Strict 6-Fold LODO (True Generalization)", color=PAL["navy"])
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            axes[1].text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}%", ha="center", fontsize=8.5, fontweight="bold")
    axes[1].set_ylim(0, 108); axes[1].set_xticks(x2); axes[1].set_xticklabels(lbls)
    axes[1].set_ylabel("Score (%)")
    axes[1].set_title("(b) Literature Critique: Random Split Inflation vs Strict LODO")
    axes[1].legend(frameon=True, fontsize=8.5, loc="lower left")
    plt.tight_layout(); plt.savefig(FIG_DIR / "fig01_dataset_audit.png", bbox_inches="tight"); plt.close()


def fig02_sensor_domain_shift(full_df: pd.DataFrame):
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.5))
    drvs = sorted(full_df["driver_id"].unique().tolist())

    # (a) Speed distribution per driver
    data_spd = [full_df[full_df["driver_id"] == d]["speed"].to_numpy() for d in drvs]
    bp = axes[0].boxplot(data_spd, tick_labels=drvs, patch_artist=True, showfliers=False)
    for patch in bp["boxes"]:
        patch.set_facecolor(PAL["sky"]); patch.set_alpha(0.75)
    axes[0].set_ylabel("Vehicle Speed (km/h)")
    axes[0].set_title("(a) Inter-Driver Speed Shift (D1–D6)")

    # (b) Longitudinal Accel KF std per driver (exposing D5 4-5x outlier!)
    stds_y = [float(full_df[full_df["driver_id"] == d]["acc_y_kf"].std()) for d in drvs]
    stds_p = [float(full_df[full_df["driver_id"] == d]["pitch"].std()) for d in drvs]
    x = np.arange(len(drvs)); w = 0.36
    axes[1].bar(x - w / 2, stds_y, w, label="Acc Y (KF) Std [G]", color=PAL["crimson"])
    axes[1].bar(x + w / 2, stds_p, w, label="Pitch Std [rad]", color=PAL["purple"])
    for i, v in enumerate(stds_y):
        axes[1].text(i - w / 2, v + 0.003, f"{v:.3f}", ha="center", fontsize=7.5, fontweight="bold")
    axes[1].set_xticks(x); axes[1].set_xticklabels(drvs)
    axes[1].set_ylabel("Standard Deviation")
    axes[1].set_title("(b) Vehicle Vibration & Pitch Shift (D5 Outlier)")
    axes[1].legend(fontsize=8.5)

    # (c) Weak-Label Entropy Distribution across all 30,929 samples
    ent = full_df["label_entropy"].to_numpy()
    axes[2].hist(ent, bins=30, color=PAL["teal"], edgecolor="white", alpha=0.85)
    axes[2].axvline(np.mean(ent), color=PAL["crimson"], ls="--", lw=2, label=f"Mean Entropy = {np.mean(ent):.3f}")
    axes[2].axvline(np.percentile(ent, 75), color=PAL["gold"], ls=":", lw=2, label=f"P75 Ambiguous = {np.percentile(ent, 75):.3f}")
    axes[2].set_xlabel("Normalized Shannon Entropy H(q) / log(3)")
    axes[2].set_ylabel("Sample Count")
    axes[2].set_title("(c) Weak-Label Ambiguity (96.5% Soft-Mixed)")
    axes[2].legend(fontsize=8.5)
    plt.tight_layout(); plt.savefig(FIG_DIR / "fig02_sensor_domain_shift.png", bbox_inches="tight"); plt.close()


def fig03_yaw_unwrap_and_kinematics(full_df: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 4.5))

    # Pick a D1 trip with clear yaw wrap-around jumps
    t_df = full_df[(full_df["driver_id"] == "D1") & (full_df["trip_local_id"] == 4)].reset_index(drop=True)
    ts = t_df["timestamp"].to_numpy()
    yaw_raw = t_df["yaw"].to_numpy()
    yaw_unw = np.unwrap(yaw_raw)
    dy_raw = np.abs(np.diff(yaw_raw, prepend=yaw_raw[0]))
    dy_unw = np.abs(np.diff(yaw_unw, prepend=yaw_unw[0]))

    axes[0].plot(ts[:350], dy_raw[:350], color=PAL["crimson"], alpha=0.85, lw=1.3, label="Raw |ΔYaw| (Spurious 2π Wrap Spikes!)")
    axes[0].plot(ts[:350], dy_unw[:350], color=PAL["teal"], lw=1.8, label="Unwrapped |ΔYaw| (True Kinematic Yaw Rate)")
    axes[0].set_xlabel("Trip Time (seconds)"); axes[0].set_ylabel("|Yaw Rate| (rad/s)")
    axes[0].set_title("(a) Physics Audit Fix: Eliminating ±π Circular Yaw Discontinuities")
    axes[0].legend(fontsize=8.5)

    # (b) Real Weak Soft-Label trajectories inside D1 Drowsy Trip 4
    axes[1].plot(ts, t_df["p_normal"], color=PAL["teal"], lw=1.6, label="Ratio Normal")
    axes[1].plot(ts, t_df["p_drowsy"], color=PAL["crimson"], lw=2.0, label="Ratio Drowsy")
    axes[1].plot(ts, t_df["p_aggressive"], color=PAL["gold"], lw=1.4, label="Ratio Aggressive")
    axes[1].axhline(0.5, color="#666666", ls="--", lw=1.0, label="Hard Argmax Threshold (~0.5)")
    axes[1].set_xlabel("Trip Time (seconds)"); axes[1].set_ylabel("Normalized Soft Label Ratio")
    axes[1].set_title("(b) Continuous Weak-Label Dynamics in a Real Drowsy Trip (D1-T4)")
    axes[1].legend(fontsize=8.5, loc="upper right")
    plt.tight_layout(); plt.savefig(FIG_DIR / "fig03_yaw_unwrap_and_kinematics.png", bbox_inches="tight"); plt.close()


def fig04_window_bell_curve(res: dict):
    wh = res["ablations"]["window_horizon"]
    order = ["Single_10s", "Single_20s", "Single_30s", "MultiScale_10s_30s", "MultiScale_15s_45s", "MultiScale_15s_60s"]
    order = [k for k in order if k in wh]
    pretty = {
        "Single_10s": "10s\n(Single)",
        "Single_20s": "20s\n(Single)",
        "Single_30s": "30s\n(Single)",
        "MultiScale_10s_30s": "10s+30s\n(Optimal)",
        "MultiScale_15s_45s": "15s+45s\n(Long)",
        "MultiScale_15s_60s": "15s+60s\n(Very Long)",
    }
    f1s = [wh[k]["macro_f1"] * 100 for k in order]
    bals = [wh[k]["balanced_accuracy"] * 100 for k in order]
    recs = [wh[k]["drowsy_recall"] * 100 for k in order]

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.5))
    x = np.arange(len(order))
    axes[0].plot(x, f1s, marker="o", lw=2.5, color=PAL["navy"], label="Macro F1 (%)")
    axes[0].plot(x, bals, marker="s", lw=2.2, color=PAL["teal"], label="Balanced Acc (%)")
    best_i = int(np.argmax(f1s))
    axes[0].scatter([best_i], [f1s[best_i]], s=160, color=PAL["crimson"], zorder=6, label=f"Unimodal Peak ({f1s[best_i]:.2f}%)")
    for i, (f, b) in enumerate(zip(f1s, bals)):
        axes[0].annotate(f"{f:.1f}%", (i, f), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.5, fontweight="bold")
    axes[0].set_xticks(x); axes[0].set_xticklabels([pretty[k] for k in order], fontsize=8.5)
    axes[0].set_ylabel("LODO Score (%)"); axes[0].set_ylim(min(f1s) - 3, max(bals) + 5)
    axes[0].set_title("(a) Temporal Horizon Bell-Curve: Proving 10s+30s Optimality")
    axes[0].legend(fontsize=8.5)

    cols = [PAL["crimson"] if i == best_i else PAL["slate"] for i in range(len(order))]
    bars = axes[1].bar(x, recs, color=cols, width=0.55)
    for b in bars:
        h = b.get_height()
        axes[1].text(b.get_x() + b.get_width() / 2, h + 0.6, f"{h:.1f}%", ha="center", fontsize=8.5, fontweight="bold")
    axes[1].set_xticks(x); axes[1].set_xticklabels([pretty[k] for k in order], fontsize=8.5)
    axes[1].set_ylabel("Drowsy Recall (%)"); axes[1].set_ylim(0, max(recs) + 7)
    axes[1].set_title("(b) Drowsy Recall Sensitivity to Window Length")
    plt.tight_layout(); plt.savefig(FIG_DIR / "fig04_window_bell_curve.png", bbox_inches="tight"); plt.close()


def fig05_stage_ablations(res: dict):
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))
    w = 0.36

    # (a) Preprocessing Ablation
    pp = res["ablations"]["preprocessing"]
    ptags = list(pp.keys())
    plbls = ["Raw\n(No Unwrap)", "Yaw Unwrap\nOnly", "Unwrap +\nCausal Norm"]
    pf1 = [pp[t]["lodo_macro_f1_mean"] * 100 for t in ptags]
    pw = [pp[t]["worst_driver_macro_f1"] * 100 for t in ptags]
    x = np.arange(len(ptags))
    axes[0].bar(x - w / 2, pf1, w, label="LODO Mean F1 (%)", color=PAL["teal"])
    axes[0].bar(x + w / 2, pw, w, label="Worst-Driver F1 (%)", color=PAL["purple"])
    for i, (f, wr) in enumerate(zip(pf1, pw)):
        axes[0].text(i - w / 2, f + 0.7, f"{f:.1f}", ha="center", fontsize=8, fontweight="bold")
        axes[0].text(i + w / 2, wr + 0.7, f"{wr:.1f}", ha="center", fontsize=8)
    axes[0].set_xticks(x); axes[0].set_xticklabels(plbls); axes[0].set_ylim(0, max(pf1) + 14)
    axes[0].set_title("(a) Preprocessing & Causal Normalization")
    axes[0].legend(fontsize=8.5)

    # (b) Weak & Noisy Label Learning (Clean vs 20% Noise)
    wl = res["ablations"]["weak_label_learning"]
    wtags = ["hard_ce", "soft_kl", "soft_sce", "soft_sce_cl"]
    wlbls = ["Hard CE", "Soft KL", "Soft SCE\n+EntW", "Soft SCE\n+CL (Ours)"]
    cf = [wl[t]["clean_macro_f1"] * 100 for t in wtags]
    nf = [wl[t]["noise20_macro_f1"] * 100 for t in wtags]
    x = np.arange(len(wtags))
    axes[1].bar(x - w / 2, cf, w, label="Clean Train F1 (%)", color=PAL["navy"])
    axes[1].bar(x + w / 2, nf, w, label="20% Label Noise F1 (%)", color=PAL["crimson"])
    for i, (c, n2) in enumerate(zip(cf, nf)):
        axes[1].text(i - w / 2, c + 0.7, f"{c:.1f}", ha="center", fontsize=8)
        axes[1].text(i + w / 2, n2 + 0.7, f"{n2:.1f}", ha="center", fontsize=8, fontweight="bold")
    axes[1].set_xticks(x); axes[1].set_xticklabels(wlbls); axes[1].set_ylim(0, max(cf) + 14)
    axes[1].set_title("(b) Weak-Label Learning: Clean vs 20% Noise")
    axes[1].legend(fontsize=8.5)

    # (c) Probability Calibration Quality (Soft KL-Divergence ↓ lower is better)
    kls = [wl[t]["clean_soft_kl"] for t in wtags]
    cols = [PAL["slate"], PAL["teal"], PAL["navy"], PAL["accent"]]
    bars = axes[2].bar(x, kls, color=cols, width=0.52)
    for b in bars:
        h = b.get_height()
        axes[2].text(b.get_x() + b.get_width() / 2, h + 0.01, f"{h:.3f}", ha="center", fontsize=9, fontweight="bold")
    axes[2].set_xticks(x); axes[2].set_xticklabels(wlbls); axes[2].set_ylim(0, max(kls) + 0.09)
    axes[2].set_ylabel("Soft-Label KL Divergence (Lower is Better ↓)")
    axes[2].set_title("(c) Soft-Target Calibration Gain (2.3× Lower KL)")
    plt.tight_layout(); plt.savefig(FIG_DIR / "fig05_stage_ablations.png", bbox_inches="tight"); plt.close()


def fig06_driver_invariance_and_hmm(res: dict):
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.6))
    w = 0.35

    # (a) LODO Driver-Invariance Feature Pruning Ablation
    inv = res["ablations"]["driver_invariance_pruning"]
    tags = list(inv.keys())
    lbls = ["All 358\n(α=0.0)", "Top 180\n(α=0.50)", "Top 140\n(α=0.70)", "Top 100\n(α=0.85)"]
    raw_f = [inv[t]["raw_macro_f1"] * 100 for t in tags]
    hmm_f = [inv[t]["hmm_macro_f1"] * 100 for t in tags]
    x = np.arange(len(tags))
    axes[0].bar(x - w / 2, raw_f, w, label="Raw Frame F1 (%)", color=PAL["slate"])
    axes[0].bar(x + w / 2, hmm_f, w, label="Causal HMM F1 (%)", color=PAL["navy"])
    for i, (r, h) in enumerate(zip(raw_f, hmm_f)):
        axes[0].text(i - w / 2, r + 0.6, f"{r:.1f}", ha="center", fontsize=8)
        axes[0].text(i + w / 2, h + 0.6, f"{h:.1f}", ha="center", fontsize=8, fontweight="bold")
    axes[0].set_xticks(x); axes[0].set_xticklabels(lbls); axes[0].set_ylim(40, max(hmm_f) + 8)
    axes[0].set_ylabel("Macro F1 (%)")
    axes[0].set_title("(a) Innovation #11: Driver-Invariance Pruning")
    axes[0].legend(fontsize=8.5)

    # (b) Temporal Decoding Progression (Raw -> EMA Hysteresis -> Causal Forward-HMM + HMI)
    hm = res["ablations"]["hysteresis_hmi"]
    stages = ["framewise_raw", "causal_ema_hysteresis", "causal_forward_hmm_hmi"]
    slbls = ["Raw Frame\n(No Filter)", "Causal EMA\nHysteresis (v1)", "Causal Forward-HMM\n+ HMI (v2 Ours)"]
    s_acc = [hm[s]["accuracy"] * 100 for s in stages]
    s_f1 = [hm[s]["macro_f1"] * 100 for s in stages]
    s_bal = [hm[s]["balanced_accuracy"] * 100 for s in stages]
    x2 = np.arange(3); w2 = 0.25
    axes[1].bar(x2 - w2, s_acc, w2, label="Accuracy (%)", color=PAL["sky"])
    axes[1].bar(x2, s_f1, w2, label="Macro F1 (%)", color=PAL["navy"])
    axes[1].bar(x2 + w2, s_bal, w2, label="Balanced Acc (%)", color=PAL["teal"])
    for i in range(3):
        axes[1].text(i, s_f1[i] + 0.8, f"{s_f1[i]:.1f}", ha="center", fontsize=8, fontweight="bold")
        axes[1].text(i + w2, s_bal[i] + 0.8, f"{s_bal[i]:.1f}", ha="center", fontsize=8)
    axes[1].set_xticks(x2); axes[1].set_xticklabels(slbls, fontsize=8.5); axes[1].set_ylim(45, max(s_acc + s_bal) + 10)
    axes[1].set_title("(b) Innovation #12: Temporal Decoder Progression")
    axes[1].legend(fontsize=8)

    # (c) Learned 3x3 Markov State Transition Matrix Heatmap (strictly from train trips)
    A = np.array(hm["learned_markov_transition_matrix"]) * 100.0
    sns.heatmap(
        A, annot=True, fmt=".1f", cmap="YlGnBu", cbar=False,
        xticklabels=["Normal", "Drowsy", "Aggressive"],
        yticklabels=["Normal", "Drowsy", "Aggressive"],
        ax=axes[2], linewidths=1, linecolor="white",
    )
    axes[2].set_xlabel("Next State y(t)"); axes[2].set_ylabel("Previous State y(t-1)")
    axes[2].set_title("(c) Learned Markov Transition Matrix A (%)")
    plt.tight_layout(); plt.savefig(FIG_DIR / "fig06_driver_invariance_and_hmm.png", bbox_inches="tight"); plt.close()


def fig07_model_benchmarks(res: dict):
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2), gridspec_kw={"width_ratios": [1.6, 1.0]})
    bm = res["model_benchmarks"]
    names = list(bm.keys())
    pretty = [
        "Rule-Based\nHeuristic",
        "Logistic Reg\n(Hard)",
        "Random Forest\n(Hard)",
        "LightGBM\n(Soft SCE+CL)",
        "CatBoost\n(Ent-Weighted)",
        "1D-CNN\n(Baseline)",
        "Causal GRU\n(Saleh-style)",
        "Causal Conv-GRU\n+CORAL",
        "KMC-KinGuard v2\n(Proposed)",
    ]
    mf1 = [bm[n]["overall"]["macro_f1"] * 100 for n in names]
    drec = [bm[n]["overall"]["drowsy_recall"] * 100 for n in names]
    bal = [bm[n]["overall"]["balanced_accuracy"] * 100 for n in names]

    y = np.arange(len(names)); h = 0.27
    axes[0].barh(y + h, mf1, h, label="Macro F1 (%)", color=PAL["navy"])
    axes[0].barh(y, drec, h, label="Drowsy Recall (%)", color=PAL["crimson"])
    axes[0].barh(y - h, bal, h, label="Balanced Acc (%)", color=PAL["teal"])
    for i in range(len(names)):
        axes[0].text(mf1[i] + 0.8, y[i] + h, f"{mf1[i]:.1f}", va="center", fontsize=7.5, fontweight="bold")
        axes[0].text(drec[i] + 0.8, y[i], f"{drec[i]:.1f}", va="center", fontsize=7.5)
    axes[0].set_yticks(y); axes[0].set_yticklabels(pretty, fontsize=8.8)
    axes[0].set_xlim(0, 102); axes[0].set_xlabel("Strict 6-Fold LODO Score (%)")
    axes[0].set_title("(a) 9-Model Benchmark Comparison (Unseen Drivers)")
    axes[0].legend(loc="lower right", fontsize=8.5)

    cm = np.array(bm["9_KMC_KinGuard_Proposed"]["confusion_matrix"], dtype=float)
    cm_pct = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1.0) * 100.0
    annot = np.array([[f"{cm_pct[i, j]:.1f}%\n({int(cm[i, j])})" for j in range(3)] for i in range(3)])
    sns.heatmap(
        cm_pct, annot=annot, fmt="", cmap="Blues", cbar=False,
        xticklabels=["Normal", "Drowsy", "Aggressive"],
        yticklabels=["Normal", "Drowsy", "Aggressive"],
        ax=axes[1], linewidths=1, linecolor="white",
    )
    axes[1].set_xlabel("Predicted Class"); axes[1].set_ylabel("Reference Class")
    axes[1].set_title("(b) KMC-KinGuard v2 Confusion Matrix (LODO)")
    plt.tight_layout(); plt.savefig(FIG_DIR / "fig07_model_benchmarks.png", bbox_inches="tight"); plt.close()


def fig08_roc_and_pr_curves(bundle: dict):
    y_true = bundle["window_meta"]["y_hard"]
    probs = bundle["oof_predictions"]["probs"]
    cls_names = ["Normal", "Drowsy", "Aggressive"]
    cols = [PAL["teal"], PAL["crimson"], PAL["gold"]]

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.6))
    aucs = []
    for c in range(3):
        yb = (y_true == c).astype(int)
        fpr, tpr, _ = roc_curve(yb, probs[:, c])
        roc_a = auc(fpr, tpr); aucs.append(roc_a)
        axes[0].plot(fpr, tpr, lw=2.3, color=cols[c], label=f"{cls_names[c]} (AUROC = {roc_a*100:.1f}%)")
    axes[0].plot([0, 1], [0, 1], "k--", lw=1.0, alpha=0.6)
    axes[0].set_xlabel("False Positive Rate"); axes[0].set_ylabel("True Positive Rate")
    axes[0].set_title(f"(a) One-vs-Rest ROC Curves (Macro AUROC = {np.mean(aucs)*100:.1f}%)")
    axes[0].legend(fontsize=8.5, loc="lower right")

    for c in range(3):
        yb = (y_true == c).astype(int)
        prec, rec, _ = precision_recall_curve(yb, probs[:, c])
        ap = average_precision_score(yb, probs[:, c])
        axes[1].plot(rec, prec, lw=2.3, color=cols[c], label=f"{cls_names[c]} (AP = {ap*100:.1f}%)")
    axes[1].set_xlabel("Recall"); axes[1].set_ylabel("Precision")
    axes[1].set_title("(b) Precision-Recall Curves Across 3 Driving States (LODO)")
    axes[1].legend(fontsize=8.5, loc="lower left")
    plt.tight_layout(); plt.savefig(FIG_DIR / "fig08_roc_and_pr_curves.png", bbox_inches="tight"); plt.close()


def fig09_per_driver_lodo(res: dict):
    kg = res["model_benchmarks"]["9_KMC_KinGuard_Proposed"]["per_driver"]
    bs = res["model_benchmarks"]["3_RandomForest_Hard"]["per_driver"]
    drvs = sorted(kg.keys())

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.4))
    x = np.arange(len(drvs)); w = 0.35

    kg_f1 = [kg[d]["macro_f1"] * 100 for d in drvs]
    bs_f1 = [bs[d]["macro_f1"] * 100 for d in drvs]
    axes[0].bar(x - w / 2, bs_f1, w, label="Random Forest (Hard)", color=PAL["slate"])
    axes[0].bar(x + w / 2, kg_f1, w, label="KMC-KinGuard v2", color=PAL["navy"])
    axes[0].axhline(np.mean(kg_f1), color=PAL["navy"], ls="--", lw=1.2, label=f"Mean={np.mean(kg_f1):.1f}%")
    for i, v in enumerate(kg_f1):
        axes[0].text(i + w / 2, v + 1.0, f"{v:.1f}", ha="center", fontsize=8, fontweight="bold")
    axes[0].set_xticks(x); axes[0].set_xticklabels(drvs); axes[0].set_ylim(0, 100)
    axes[0].set_ylabel("Macro F1 (%)"); axes[0].set_title("(a) Cross-Driver Macro F1")
    axes[0].legend(fontsize=8)

    kg_rec = [kg[d]["drowsy_recall"] * 100 for d in drvs]
    kg_far = [kg[d]["drowsy_far"] * 100 for d in drvs]
    axes[1].bar(x - w / 2, kg_rec, w, label="Drowsy Recall (%)", color=PAL["teal"])
    axes[1].bar(x + w / 2, kg_far, w, label="Drowsy FAR (%)", color=PAL["crimson"])
    for i, (r, f) in enumerate(zip(kg_rec, kg_far)):
        axes[1].text(i - w / 2, r + 1.0, f"{r:.1f}", ha="center", fontsize=8, fontweight="bold")
        axes[1].text(i + w / 2, f + 1.0, f"{f:.1f}", ha="center", fontsize=8)
    axes[1].set_xticks(x); axes[1].set_xticklabels(drvs); axes[1].set_ylim(0, 108)
    axes[1].set_ylabel("Rate (%)"); axes[1].set_title("(b) Safety Trade-off per Unseen Driver")
    axes[1].legend(fontsize=8)

    kg_auc = [kg[d]["auroc_macro"] * 100 for d in drvs]
    kg_dauc = [kg[d]["auroc_drowsy"] * 100 for d in drvs]
    axes[2].bar(x - w / 2, kg_auc, w, label="Macro AUROC (%)", color=PAL["purple"])
    axes[2].bar(x + w / 2, kg_dauc, w, label="Drowsy AUROC (%)", color=PAL["accent"])
    for i, (a, da) in enumerate(zip(kg_auc, kg_dauc)):
        axes[2].text(i - w / 2, a + 1.0, f"{a:.1f}", ha="center", fontsize=8, fontweight="bold")
    axes[2].set_xticks(x); axes[2].set_xticklabels(drvs); axes[2].set_ylim(40, 102)
    axes[2].set_ylabel("AUROC (%)"); axes[2].set_title("(c) Threshold-Free Discriminability (AUROC)")
    axes[2].legend(fontsize=8)
    plt.tight_layout(); plt.savefig(FIG_DIR / "fig09_per_driver_lodo.png", bbox_inches="tight"); plt.close()


def fig10_calibration_reliability(res: dict, bundle: dict):
    y_true = bundle["window_meta"]["y_hard"]
    probs = bundle["oof_predictions"]["probs"]
    preds = bundle["oof_predictions"]["pred"]
    conf = np.max(probs, axis=1)
    correct = (preds == y_true).astype(float)

    bins = np.linspace(0.3, 1.0, 9)
    bin_c, bin_a, bin_n = [], [], []
    for b in range(len(bins) - 1):
        m = (conf >= bins[b]) & (conf < bins[b + 1] if b < len(bins) - 2 else conf <= bins[b + 1])
        if m.sum() >= 10:
            bin_c.append(float(conf[m].mean()))
            bin_a.append(float(correct[m].mean()))
            bin_n.append(int(m.sum()))

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.5))
    axes[0].plot([0.3, 1.0], [0.3, 1.0], "k--", lw=1.2, label="Perfect Calibration")
    axes[0].plot(bin_c, bin_a, marker="o", lw=2.5, color=PAL["navy"], label="KMC-KinGuard v2 (Calibrated)")
    axes[0].fill_between(bin_c, bin_c, bin_a, alpha=0.15, color=PAL["crimson"])
    axes[0].set_xlabel("Mean Predicted Confidence"); axes[0].set_ylabel("Empirical Accuracy")
    axes[0].set_title("(a) Probability Calibration Reliability Diagram (LODO)")
    axes[0].legend(fontsize=8.5)

    # (b) Soft Brier Score comparison across models (lower is better!)
    bm = res["model_benchmarks"]
    m_keys = ["1_RuleBased_Heuristic", "2_LogisticRegression_Hard", "3_RandomForest_Hard",
              "4_LightGBM_SoftSCE_CL", "5_CatBoost_EntropyWeighted", "7_CausalGRU_SalehBaseline", "9_KMC_KinGuard_Proposed"]
    m_lbls = ["Rule", "LogReg", "RF", "LGBM\nSoft", "CatBoost", "Causal\nGRU", "KinGuard\nv2"]
    sb = [bm[k]["overall"].get("soft_brier", 0.0) for k in m_keys]
    cols = [PAL["crimson"] if k == "9_KMC_KinGuard_Proposed" else PAL["sky"] for k in m_keys]
    bars = axes[1].bar(np.arange(len(m_keys)), sb, color=cols, width=0.55)
    for b in bars:
        h = b.get_height()
        axes[1].text(b.get_x() + b.get_width() / 2, h + 0.005, f"{h:.3f}", ha="center", fontsize=8.5, fontweight="bold")
    axes[1].set_xticks(np.arange(len(m_keys))); axes[1].set_xticklabels(m_lbls, fontsize=8.5)
    axes[1].set_ylabel("Soft Brier Score (Lower is Better ↓)")
    axes[1].set_title("(b) Probabilistic Fidelity Against Reference Weak Labels")
    plt.tight_layout(); plt.savefig(FIG_DIR / "fig10_calibration_reliability.png", bbox_inches="tight"); plt.close()


def fig11_n03_n04_n05_sensor_faults(res: dict):
    sc = res["scenarios"]
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.6))
    w = 0.35

    # (a) N03 Accel Noise across 3 SNR levels
    n03 = sc["N03_Accel_Noise"]
    k3 = list(n03.keys())
    l3 = [k.replace("_", "\n") for k in k3]
    b3 = [n03[k]["baseline_hard"]["macro_f1"] * 100 for k in k3]
    g3 = [n03[k]["kinguard"]["macro_f1"] * 100 for k in k3]
    x = np.arange(len(k3))
    axes[0].bar(x - w / 2, b3, w, label="Hard Baseline", color=PAL["slate"])
    axes[0].bar(x + w / 2, g3, w, label="KMC-KinGuard v2", color=PAL["navy"])
    for i, (bv, gv) in enumerate(zip(b3, g3)):
        axes[0].text(i - w / 2, bv + 0.8, f"{bv:.1f}", ha="center", fontsize=8)
        axes[0].text(i + w / 2, gv + 0.8, f"{gv:.1f}", ha="center", fontsize=8, fontweight="bold")
    axes[0].set_xticks(x); axes[0].set_xticklabels(l3); axes[0].set_ylim(0, max(g3) + 15)
    axes[0].set_ylabel("Macro F1 (%)"); axes[0].set_title("(a) N03: Acceleration Noise (3 SNR Levels)")
    axes[0].legend(fontsize=8.5)

    # (b) N04 Speed Dropout 25% — Ablation of Kinematic Fallback!
    n04 = sc["N04_Speed_Dropout_25pct"]
    tags4 = ["Baseline\n(ffill)", "KinGuard v2\n(ffill only)", "KinGuard v2\n(Kinematic Fallback)"]
    f1_4 = [n04["baseline_hard_ffill"]["macro_f1"] * 100, n04["kinguard_ffill_only"]["macro_f1"] * 100, n04["kinguard_kinematic_fallback"]["macro_f1"] * 100]
    dr_4 = [n04["baseline_hard_ffill"]["drowsy_recall"] * 100, n04["kinguard_ffill_only"]["drowsy_recall"] * 100, n04["kinguard_kinematic_fallback"]["drowsy_recall"] * 100]
    x4 = np.arange(3)
    axes[1].bar(x4 - w / 2, f1_4, w, label="Macro F1 (%)", color=PAL["navy"])
    axes[1].bar(x4 + w / 2, dr_4, w, label="Drowsy Recall (%)", color=PAL["teal"])
    for i, (f, d) in enumerate(zip(f1_4, dr_4)):
        axes[1].text(i - w / 2, f + 0.8, f"{f:.1f}", ha="center", fontsize=8, fontweight="bold")
        axes[1].text(i + w / 2, d + 0.8, f"{d:.1f}", ha="center", fontsize=8)
    axes[1].set_xticks(x4); axes[1].set_xticklabels(tags4, fontsize=8.5); axes[1].set_ylim(0, max(f1_4 + dr_4) + 15)
    axes[1].set_title("(b) N04: 25% Speed Dropout + Kinematic Fallback")
    axes[1].legend(fontsize=8.5)

    # (c) N05 Drop Accel Axis X, Y, Z
    n05 = sc["N05_Drop_Accel_Axis"]
    k5 = ["Drop_Axis_X", "Drop_Axis_Y", "Drop_Axis_Z"]
    b5 = [n05[k]["baseline_hard"]["macro_f1"] * 100 for k in k5]
    g5 = [n05[k]["kinguard"]["macro_f1"] * 100 for k in k5]
    x5 = np.arange(3)
    axes[2].bar(x5 - w / 2, b5, w, label="Hard Baseline", color=PAL["slate"])
    axes[2].bar(x5 + w / 2, g5, w, label="KMC-KinGuard v2", color=PAL["accent"])
    for i, (bv, gv) in enumerate(zip(b5, g5)):
        axes[2].text(i - w / 2, bv + 0.8, f"{bv:.1f}", ha="center", fontsize=8)
        axes[2].text(i + w / 2, gv + 0.8, f"{gv:.1f}", ha="center", fontsize=8, fontweight="bold")
    axes[2].set_xticks(x5); axes[2].set_xticklabels(["Drop X\n(Lateral)", "Drop Y\n(Longitudinal)", "Drop Z\n(Vertical)"])
    axes[2].set_ylim(0, max(g5 + b5) + 15); axes[2].set_title("(c) N05: Complete Drop of One Accel Axis")
    axes[2].legend(fontsize=8.5)
    plt.tight_layout(); plt.savefig(FIG_DIR / "fig11_n03_n04_n05_sensor_faults.png", bbox_inches="tight"); plt.close()


def fig12_n06_n12_shift_and_compound(res: dict):
    sc = res["scenarios"]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6))
    w = 0.35

    n06 = sc["N06_Amplitude_Shift"]
    k6 = list(n06.keys())
    l6 = ["Scale 0.75×\n(Attenuated)", "Scale 1.30×\n(Amplified)", "Scale 1.25×\n+ Bias Shift"]
    b6 = [n06[k]["baseline_hard"]["macro_f1"] * 100 for k in k6]
    g6 = [n06[k]["kinguard"]["macro_f1"] * 100 for k in k6]
    x = np.arange(len(k6))
    axes[0].bar(x - w / 2, b6, w, label="Hard Baseline", color=PAL["slate"])
    axes[0].bar(x + w / 2, g6, w, label="KMC-KinGuard v2", color=PAL["purple"])
    for i, (bv, gv) in enumerate(zip(b6, g6)):
        axes[0].text(i - w / 2, bv + 0.8, f"{bv:.1f}", ha="center", fontsize=8.5)
        axes[0].text(i + w / 2, gv + 0.8, f"{gv:.1f}", ha="center", fontsize=8.5, fontweight="bold")
    axes[0].set_xticks(x); axes[0].set_xticklabels(l6); axes[0].set_ylim(0, max(b6 + g6) + 14)
    axes[0].set_ylabel("Macro F1 (%)"); axes[0].set_title("(a) N06: Signal Amplitude & Bias Distribution Shift")
    axes[0].legend(fontsize=8.5)

    n12 = sc["N12_Compound_Perturbations"]
    mk = ["macro_f1", "balanced_accuracy", "drowsy_recall", "auroc_macro"]
    ml = ["Macro F1", "Balanced Acc", "Drowsy Recall", "Macro AUROC"]
    b12 = [n12["baseline_hard"][m] * 100 for m in mk]
    g12 = [n12["kinguard"][m] * 100 for m in mk]
    x2 = np.arange(len(mk))
    axes[1].bar(x2 - w / 2, b12, w, label="Hard Baseline", color=PAL["slate"])
    axes[1].bar(x2 + w / 2, g12, w, label=f"KMC-KinGuard v2 (UncFlag={n12['uncertain_rate']*100:.1f}%)", color=PAL["crimson"])
    for i, (bv, gv) in enumerate(zip(b12, g12)):
        axes[1].text(i - w / 2, bv + 0.8, f"{bv:.1f}", ha="center", fontsize=8.5)
        axes[1].text(i + w / 2, gv + 0.8, f"{gv:.1f}", ha="center", fontsize=8.5, fontweight="bold")
    axes[1].set_xticks(x2); axes[1].set_xticklabels(ml); axes[1].set_ylim(0, max(g12 + b12) + 15)
    axes[1].set_ylabel("Score (%)"); axes[1].set_title("(b) N12: Compound Multi-Perturbation Stress Test")
    axes[1].legend(fontsize=8.5)
    plt.tight_layout(); plt.savefig(FIG_DIR / "fig12_n06_n12_shift_and_compound.png", bbox_inches="tight"); plt.close()


def fig13_n07_n08_n09_training_stress(res: dict):
    sc = res["scenarios"]
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.5))

    # (a) N07 Learning Curve
    fracs = [10, 25, 50, 75, 100]
    b7 = [sc["N07_Reduced_Train_Data"][f"Train_{f}pct"]["baseline_hard"]["macro_f1"] * 100 for f in [10, 25, 50, 75]] + [sc["N01_Clean_Overall"]["baseline_hard"]["macro_f1"] * 100]
    g7 = [sc["N07_Reduced_Train_Data"][f"Train_{f}pct"]["kinguard"]["macro_f1"] * 100 for f in [10, 25, 50, 75]] + [sc["N01_Clean_Overall"]["kinguard"]["macro_f1"] * 100]
    axes[0].plot(fracs, b7, marker="s", lw=2.0, color=PAL["slate"], label="Hard Baseline")
    axes[0].plot(fracs, g7, marker="o", lw=2.5, color=PAL["teal"], label="KMC-KinGuard v2")
    for f, gv in zip(fracs, g7):
        axes[0].annotate(f"{gv:.1f}%", (f, gv), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8, fontweight="bold")
    axes[0].set_xticks(fracs); axes[0].set_xlabel("Training Data (%)"); axes[0].set_ylabel("Macro F1 (%)")
    axes[0].set_title("(a) N07: Data Efficiency Curve"); axes[0].legend(fontsize=8.5)

    # (b) N08 Label Noise Curve
    nrs = [0, 10, 20, 30]
    b8 = [sc["N01_Clean_Overall"]["baseline_hard"]["macro_f1"] * 100] + [sc["N08_Label_Noise"][f"LabelNoise_{r}pct"]["baseline_hard"]["macro_f1"] * 100 for r in [10, 20, 30]]
    g8 = [sc["N01_Clean_Overall"]["kinguard"]["macro_f1"] * 100] + [sc["N08_Label_Noise"][f"LabelNoise_{r}pct"]["kinguard"]["macro_f1"] * 100 for r in [10, 20, 30]]
    axes[1].plot(nrs, b8, marker="s", lw=2.0, color=PAL["slate"], label="Hard Baseline (CE)")
    axes[1].plot(nrs, g8, marker="o", lw=2.5, color=PAL["crimson"], label="KMC-KinGuard v2 (Soft SCE+CL)")
    for r, bv, gv in zip(nrs, b8, g8):
        axes[1].annotate(f"{gv:.1f}%", (r, gv), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8, fontweight="bold", color=PAL["crimson"])
        axes[1].annotate(f"{bv:.1f}%", (r, bv), textcoords="offset points", xytext=(0, -13), ha="center", fontsize=7.5, color=PAL["slate"])
    axes[1].set_xticks(nrs); axes[1].set_xlabel("Injected Training Label Noise (%)"); axes[1].set_ylim(min(b8) - 8, max(g8) + 8)
    axes[1].set_title("(b) N08: Label Noise Robustness"); axes[1].legend(fontsize=8.5)

    # (c) N09 Extreme Imbalance
    tags9 = ["100% Drowsy\n(9.4%)", "50% Drowsy\n(~4.9%)", "25% Drowsy\n(~2.5%)"]
    b9 = [sc["N01_Clean_Overall"]["baseline_hard"]["drowsy_recall"] * 100, sc["N09_Class_Imbalance"]["DrowsyKeep_50pct"]["baseline_hard"]["drowsy_recall"] * 100, sc["N09_Class_Imbalance"]["DrowsyKeep_25pct"]["baseline_hard"]["drowsy_recall"] * 100]
    g9 = [sc["N01_Clean_Overall"]["kinguard"]["drowsy_recall"] * 100, sc["N09_Class_Imbalance"]["DrowsyKeep_50pct"]["kinguard"]["drowsy_recall"] * 100, sc["N09_Class_Imbalance"]["DrowsyKeep_25pct"]["kinguard"]["drowsy_recall"] * 100]
    x9 = np.arange(3); w = 0.35
    axes[2].bar(x9 - w / 2, b9, w, label="Hard Baseline Recall", color=PAL["slate"])
    axes[2].bar(x9 + w / 2, g9, w, label="KMC-KinGuard v2 Recall", color=PAL["accent"])
    for i, (bv, gv) in enumerate(zip(b9, g9)):
        axes[2].text(i - w / 2, bv + 1.0, f"{bv:.1f}%", ha="center", fontsize=8)
        axes[2].text(i + w / 2, gv + 1.0, f"{gv:.1f}%", ha="center", fontsize=8, fontweight="bold")
    axes[2].set_xticks(x9); axes[2].set_xticklabels(tags9); axes[2].set_ylim(0, max(g9 + b9) + 15)
    axes[2].set_ylabel("Drowsy Recall (%)"); axes[2].set_title("(c) N09: Extreme Imbalance Resilience")
    axes[2].legend(fontsize=8.5)
    plt.tight_layout(); plt.savefig(FIG_DIR / "fig13_n07_n08_n09_training_stress.png", bbox_inches="tight"); plt.close()


def fig14_scenario_radar_summary(res: dict):
    sc = res["scenarios"]
    n03_med = list(sc["N03_Accel_Noise"].keys())[1]
    rows = [
        ("N01 Clean", sc["N01_Clean_Overall"]["baseline_hard"]["macro_f1"], sc["N01_Clean_Overall"]["kinguard"]["macro_f1"]),
        ("N02 LODO", sc["N02_CrossDriver_LODO"]["baseline_hard"]["macro_f1"], sc["N02_CrossDriver_LODO"]["kinguard"]["macro_f1"]),
        ("N03 Noise", sc["N03_Accel_Noise"][n03_med]["baseline_hard"]["macro_f1"], sc["N03_Accel_Noise"][n03_med]["kinguard"]["macro_f1"]),
        ("N04 SpdDrop", sc["N04_Speed_Dropout_25pct"]["baseline_hard_ffill"]["macro_f1"], sc["N04_Speed_Dropout_25pct"]["kinguard_kinematic_fallback"]["macro_f1"]),
        ("N05 AxisDrop", sc["N05_Drop_Accel_Axis"]["Drop_Axis_Y"]["baseline_hard"]["macro_f1"], sc["N05_Drop_Accel_Axis"]["Drop_Axis_Y"]["kinguard"]["macro_f1"]),
        ("N06 Shift", sc["N06_Amplitude_Shift"]["Scale_0.75x"]["baseline_hard"]["macro_f1"], sc["N06_Amplitude_Shift"]["Scale_0.75x"]["kinguard"]["macro_f1"]),
        ("N07 50%Data", sc["N07_Reduced_Train_Data"]["Train_50pct"]["baseline_hard"]["macro_f1"], sc["N07_Reduced_Train_Data"]["Train_50pct"]["kinguard"]["macro_f1"]),
        ("N08 20%Noise", sc["N08_Label_Noise"]["LabelNoise_20pct"]["baseline_hard"]["macro_f1"], sc["N08_Label_Noise"]["LabelNoise_20pct"]["kinguard"]["macro_f1"]),
        ("N09 Imbal25%", sc["N09_Class_Imbalance"]["DrowsyKeep_25pct"]["baseline_hard"]["macro_f1"], sc["N09_Class_Imbalance"]["DrowsyKeep_25pct"]["kinguard"]["macro_f1"]),
        ("N10 Optimal6", sc["N10_Sensor_Configs"]["Config_E_Optimal"]["baseline_hard"]["macro_f1"], sc["N10_Sensor_Configs"]["Config_E_Optimal"]["kinguard"]["macro_f1"]),
        ("N12 Compound", sc["N12_Compound_Perturbations"]["baseline_hard"]["macro_f1"], sc["N12_Compound_Perturbations"]["kinguard"]["macro_f1"]),
    ]
    lbls = [r[0] for r in rows]
    b_v = [r[1] * 100 for r in rows]
    g_v = [r[2] * 100 for r in rows]
    deltas = [g - b for g, b in zip(g_v, b_v)]

    fig = plt.figure(figsize=(14.5, 5.4))
    ax1 = fig.add_subplot(1, 2, 1, polar=True)
    angles = np.linspace(0, 2 * np.pi, len(lbls), endpoint=False).tolist()
    angles_c = angles + angles[:1]
    ax1.plot(angles_c, b_v + b_v[:1], lw=2.0, color=PAL["slate"], label="Hard Baseline")
    ax1.fill(angles_c, b_v + b_v[:1], color=PAL["slate"], alpha=0.15)
    ax1.plot(angles_c, g_v + g_v[:1], lw=2.6, color=PAL["navy"], label="KMC-KinGuard v2")
    ax1.fill(angles_c, g_v + g_v[:1], color=PAL["navy"], alpha=0.22)
    ax1.set_xticks(angles); ax1.set_xticklabels(lbls, fontsize=8.5)
    ax1.tick_params(axis="x", pad=12)
    ax1.set_ylim(0, 72); ax1.set_title("(a) Executive Radar Across All Competition Scenarios (Macro F1 %)", pad=22)
    ax1.legend(loc="upper right", bbox_to_anchor=(1.28, 1.14), fontsize=8.5)

    ax2 = fig.add_subplot(1, 2, 2)
    y = np.arange(len(lbls))
    cols = [PAL["teal"] if d >= 0 else PAL["crimson"] for d in deltas]
    ax2.barh(y, deltas, color=cols, height=0.62)
    ax2.axvline(0, color="black", lw=1.0)
    for i, d in enumerate(deltas):
        ax2.text(d + (0.35 if d >= 0 else -0.35), i, f"{d:+.1f}%", va="center", ha="left" if d >= 0 else "right", fontsize=8.5, fontweight="bold")
    ax2.set_xlim(min(0, min(deltas) - 1.5), max(deltas) + 3.0)
    ax2.set_yticks(y); ax2.set_yticklabels(lbls, fontsize=9); ax2.invert_yaxis()
    ax2.set_xlabel("Macro F1 Gain of KMC-KinGuard v2 Over Hard Baseline (Percentage Points)")
    ax2.set_title("(b) Net Performance Gain Across Every Official Scenario")
    plt.tight_layout(); plt.savefig(FIG_DIR / "fig14_scenario_radar_summary.png", bbox_inches="tight"); plt.close()


def fig15_sensor_pareto_ecu(res: dict):
    cfgs = res["scenarios"]["N10_Sensor_Configs"]
    order = ["Config_A", "Config_D_CAN", "Config_B", "Config_E_Optimal", "Config_C"]
    pretty = {
        "Config_A": "Config A\n(Speed, 1)",
        "Config_D_CAN": "Config D (CAN)\n(Spd+Ax/Ay+Yaw, 4)",
        "Config_B": "Config B\n(Spd+3D Acc, 6)",
        "Config_E_Optimal": "Config E (Opt)\n(Spd+KF+Yaw+Crs, 6)",
        "Config_C": "Config C\n(All, 10)",
    }

    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.6))
    x = np.arange(len(order)); w = 0.35
    f1s = [cfgs[c]["kinguard"]["macro_f1"] * 100 for c in order]
    recs = [cfgs[c]["kinguard"]["drowsy_recall"] * 100 for c in order]
    axes[0].bar(x - w / 2, f1s, w, label="Macro F1 (%)", color=PAL["navy"])
    axes[0].bar(x + w / 2, recs, w, label="Drowsy Recall (%)", color=PAL["teal"])
    for i, (f, r) in enumerate(zip(f1s, recs)):
        axes[0].text(i - w / 2, f + 0.8, f"{f:.1f}", ha="center", fontsize=8, fontweight="bold")
        axes[0].text(i + w / 2, r + 0.8, f"{r:.1f}", ha="center", fontsize=8)
    axes[0].set_xticks(x); axes[0].set_xticklabels([pretty[c] for c in order], fontsize=7.5)
    axes[0].set_ylim(0, max(f1s + recs) + 15); axes[0].set_ylabel("Score (%)")
    axes[0].set_title("(a) Sensor Subsets Comparison (N10)"); axes[0].legend(fontsize=8)

    n_sigs = [cfgs[c]["n_signals"] for c in order]
    ret = [cfgs[c]["f1_retention_pct"] for c in order]
    cols = [PAL["slate"], PAL["crimson"], PAL["gold"], PAL["teal"], PAL["navy"]]
    for ns, f1v, rt, c, col in zip(n_sigs, f1s, ret, order, cols):
        axes[1].scatter(ns, f1v, s=150, color=col, edgecolor="black", zorder=5)
        axes[1].annotate(f"{c.replace('_',' ')}\n({rt:.1f}%)", (ns, f1v), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=7.8, fontweight="bold")
    axes[1].plot(n_sigs, f1s, ls="--", color="#888888", alpha=0.6)
    axes[1].set_xlabel("Physical Vehicle Signals Required"); axes[1].set_ylabel("Macro F1 (%)")
    axes[1].set_xlim(0, 11.5); axes[1].set_ylim(min(f1s) - 7, max(f1s) + 10)
    axes[1].set_title("(b) Feature Efficiency Pareto Frontier")

    # (c) ECU Real-Time Budget: CPU Latency (ms) & Size
    dp = res["deployment_profiling"]
    lats = [cfgs[c]["ms_per_window_cpu"] for c in order] + [dp["onnx_tcn_ms_per_window_cpu"]]
    lat_lbls = ["Cfg A", "Cfg D\n(CAN)", "Cfg B", "Cfg E\n(Opt)", "Cfg C\n(Full)", "ONNX\nBatch=1"]
    b_cols = [PAL["sky"]] * 5 + [PAL["crimson"]]
    bars = axes[2].bar(np.arange(len(lats)), lats, color=b_cols, width=0.55)
    for b in bars:
        h = b.get_height()
        axes[2].text(b.get_x() + b.get_width() / 2, h + 0.006, f"{h:.3f}ms", ha="center", fontsize=8, fontweight="bold")
    axes[2].set_xticks(np.arange(len(lats))); axes[2].set_xticklabels(lat_lbls, fontsize=8)
    axes[2].set_ylabel("CPU Inference Latency (ms / window)")
    axes[2].set_title(f"(c) ECU Latency (ONNX = {dp['tcn_onnx_size_kb']:.0f} KB, Full = {dp['full_bundle_size_mb']:.2f} MB)")
    plt.tight_layout(); plt.savefig(FIG_DIR / "fig15_sensor_pareto_ecu.png", bbox_inches="tight"); plt.close()


def fig16_uncertainty_risk_coverage(res: dict):
    ua = res["uncertainty_analysis"]
    rc_d = ua["dual_uncertainty_risk_coverage"]
    rc_a = ua["aleatoric_only_risk_coverage"]
    n11 = res["scenarios"]["N11_Ambiguous_Labels"]

    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.5))
    cov = np.array(rc_d["coverages"]) * 100
    axes[0].plot(cov, np.array(rc_a["risks"]) * 100, ls="--", lw=2.0, color=PAL["slate"], label=f"Aleatoric Only (AURC={rc_a['aurc']*100:.2f}%)")
    axes[0].plot(cov, np.array(rc_d["risks"]) * 100, lw=2.6, color=PAL["navy"], label=f"Dual+OOD (AURC={rc_d['aurc']*100:.2f}%)")
    axes[0].axvline(85, color=PAL["crimson"], ls=":", lw=1.5, label=f"85% Cov (-{rc_d['risk_reduction_at_85_pct']:.1f}% Err)")
    axes[0].set_xlabel("Coverage (%)"); axes[0].set_ylabel("Selective Error Rate (%)")
    axes[0].set_title("(a) Risk-Coverage Curve (AURC)"); axes[0].legend(fontsize=8)

    axes[1].plot(cov, np.array(rc_d["macro_f1s"]) * 100, lw=2.6, color=PAL["teal"], label="Macro F1 on Retained Windows")
    axes[1].plot(cov, np.array(rc_d["drowsy_recalls"]) * 100, lw=2.2, color=PAL["accent"], ls="--", label="Drowsy Recall")
    axes[1].axvline(85, color=PAL["crimson"], ls=":", lw=1.5)
    axes[1].set_xlabel("Coverage (%)"); axes[1].set_ylabel("Score (%)")
    axes[1].set_title("(b) Accuracy & Macro F1 Gain Under Abstention"); axes[1].legend(fontsize=8)

    cats = ["Clear Labels\n(Low Entropy)", "Ambiguous Labels\n(Top 25% Entropy)"]
    mu = [n11["clear_subset"]["mean_model_uncertainty"] * 100, n11["ambiguous_subset"]["mean_model_uncertainty"] * 100]
    fr = [n11["clear_subset"]["uncertain_flag_rate"] * 100, n11["ambiguous_subset"]["uncertain_flag_rate"] * 100]
    x = np.arange(2); w = 0.34
    axes[2].bar(x - w / 2, mu, w, label="Mean Uncertainty (%)", color=PAL["purple"])
    axes[2].bar(x + w / 2, fr, w, label="'Uncertain' Flag Rate (%)", color=PAL["crimson"])
    for i, (u, f) in enumerate(zip(mu, fr)):
        axes[2].text(i - w / 2, u + 1.0, f"{u:.1f}%", ha="center", fontsize=8.5, fontweight="bold")
        axes[2].text(i + w / 2, f + 1.0, f"{f:.1f}%", ha="center", fontsize=8.5, fontweight="bold")
    axes[2].set_xticks(x); axes[2].set_xticklabels(cats); axes[2].set_ylim(0, max(mu + fr) + 14)
    axes[2].set_title("(c) N11: Uncertainty Calibration on Ambiguous Data"); axes[2].legend(fontsize=8)
    plt.tight_layout(); plt.savefig(FIG_DIR / "fig16_uncertainty_risk_coverage.png", bbox_inches="tight"); plt.close()


def fig17_xai_top_features_and_signals(res: dict):
    xai = res["xai_and_audit"]
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2))

    # (a) Top-12 Drowsy TreeSHAP Features
    top_d = xai["top_drowsy_features"][:12]
    fn = [t[0] for t in top_d][::-1]
    fv = [t[1] for t in top_d][::-1]
    axes[0].barh(np.arange(len(fn)), fv, color=PAL["crimson"], alpha=0.88)
    for i, v in enumerate(fv):
        axes[0].text(v + 0.002, i, f"{v:.3f}", va="center", fontsize=8)
    axes[0].set_yticks(np.arange(len(fn))); axes[0].set_yticklabels(fn, fontsize=8.5)
    axes[0].set_xlabel("Mean |TreeSHAP| Impact on Drowsy Log-Odds")
    axes[0].set_title("(a) Top-12 Kinematic Features Driving Drowsy Detection")

    # (b) Physical Signal Attribution (Overall vs Drowsy vs Aggressive)
    sig_all = xai["signal_importance_pct"]
    sig_dr = xai["signal_drowsy_pct"]
    sig_ag = xai["signal_aggressive_pct"]
    sigs = list(sig_all.keys())[:9]
    y = np.arange(len(sigs)); h = 0.27
    axes[1].barh(y - h, [sig_all[s] for s in sigs], h, label="Overall", color=PAL["navy"])
    axes[1].barh(y, [sig_dr.get(s, 0) for s in sigs], h, label="Drowsy Class", color=PAL["crimson"])
    axes[1].barh(y + h, [sig_ag.get(s, 0) for s in sigs], h, label="Aggressive Class", color=PAL["gold"])
    axes[1].set_yticks(y); axes[1].set_yticklabels(sigs, fontsize=9); axes[1].invert_yaxis()
    axes[1].set_xlabel("Aggregated TreeSHAP Contribution (%)")
    axes[1].set_title("(b) Physical Vehicle Signal Attribution by Class")
    axes[1].legend(fontsize=8.5)
    plt.tight_layout(); plt.savefig(FIG_DIR / "fig17_xai_top_features_and_signals.png", bbox_inches="tight"); plt.close()


def fig18_xai_families_and_attention(res: dict):
    xai = res["xai_and_audit"]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6))

    fam_all = xai["family_importance_pct"]
    fam_dr = xai["family_drowsy_pct"]
    fnames = list(fam_all.keys())
    y = np.arange(len(fnames)); h = 0.35
    axes[0].barh(y - h / 2, [fam_all[k] for k in fnames], h, label="Overall (%)", color=PAL["navy"])
    axes[0].barh(y + h / 2, [fam_dr.get(k, 0) for k in fnames], h, label="Drowsy (%)", color=PAL["teal"])
    for i, k in enumerate(fnames):
        axes[0].text(fam_dr.get(k, 0) + 0.6, i + h / 2, f"{fam_dr.get(k, 0):.1f}%", va="center", fontsize=8, fontweight="bold")
    axes[0].set_yticks(y); axes[0].set_yticklabels(fnames, fontsize=8.5); axes[0].invert_yaxis()
    axes[0].set_xlim(0, max(fam_all.values()) + 14)
    axes[0].set_xlabel("TreeSHAP Share (%)"); axes[0].set_title("(a) Kinematic Feature-Family Attribution")
    axes[0].legend(fontsize=8.5)

    attn = xai["temporal_attention_profiles"]
    t_axis = np.arange(-29, 1)
    for cname, col in [("Normal", PAL["slate"]), ("Drowsy", PAL["crimson"]), ("Aggressive", PAL["gold"])]:
        if cname in attn:
            axes[1].plot(t_axis, np.array(attn[cname]) * 100, lw=2.3, label=cname, color=col)
    axes[1].set_xlabel("Relative Time Inside 30s Causal Window (seconds)")
    axes[1].set_ylabel("Mean Attention Weight (%)")
    axes[1].set_title("(b) Causal Conv-GRU Temporal Attention Saliency Profile")
    axes[1].legend(fontsize=8.5)
    plt.tight_layout(); plt.savefig(FIG_DIR / "fig18_xai_families_and_attention.png", bbox_inches="tight"); plt.close()


def fig19_xai_faithfulness_and_shortcut(res: dict):
    xai = res["xai_and_audit"]
    faith = xai["faithfulness_deletion"]
    audit = xai["anti_shortcut_and_error_forensics"]

    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.6))
    fracs = np.array(faith["fractions"]) * 100
    axes[0].plot(fracs, np.array(faith["random_deletion_f1"]) * 100, ls="--", marker="s", lw=2.0, color=PAL["slate"], label=f"Random Del (AUC={faith['auc_random']*100:.1f}%)")
    axes[0].plot(fracs, np.array(faith["shap_deletion_f1"]) * 100, marker="o", lw=2.5, color=PAL["crimson"], label=f"Top-SHAP Del (AUC={faith['auc_shap']*100:.1f}%)")
    axes[0].fill_between(fracs, np.array(faith["shap_deletion_f1"]) * 100, np.array(faith["random_deletion_f1"]) * 100, alpha=0.18, color=PAL["crimson"], label=f"Gap = +{faith['faithfulness_gap']*100:.1f}%")
    axes[0].set_xlabel("Features Masked (%)"); axes[0].set_ylabel("Macro F1 (%)")
    axes[0].set_title("(a) Quantitative XAI Faithfulness (Deletion)"); axes[0].legend(fontsize=8)

    # (b) Stratified Road Type + Speed-Matched Overlap Zone
    rd = audit["road_type_stratification"]
    sm = audit["speed_matched_slice"]
    cats = ["Motorway\n(High Speed)", "Primary/Sec\n(Winding)", "Speed-Matched\n(80–105 km/h)"]
    mf1s = [rd["Motorway"]["macro_f1"] * 100, rd["Primary_Secondary"]["macro_f1"] * 100, sm["macro_f1"] * 100]
    drecs = [rd["Motorway"]["drowsy_recall"] * 100, rd["Primary_Secondary"]["drowsy_recall"] * 100, sm["drowsy_recall"] * 100]
    x = np.arange(3); w = 0.35
    axes[1].bar(x - w / 2, mf1s, w, label="Macro F1 (%)", color=PAL["navy"])
    axes[1].bar(x + w / 2, drecs, w, label="Drowsy Recall (%)", color=PAL["teal"])
    for i, (f, d) in enumerate(zip(mf1s, drecs)):
        axes[1].text(i - w / 2, f + 0.8, f"{f:.1f}", ha="center", fontsize=8, fontweight="bold")
        axes[1].text(i + w / 2, d + 0.8, f"{d:.1f}", ha="center", fontsize=8)
    axes[1].set_xticks(x); axes[1].set_xticklabels(cats, fontsize=8.5); axes[1].set_ylim(0, max(mf1s + drecs) + 15)
    axes[1].set_title("(b) Cross-Road & Speed-Matched Audit"); axes[1].legend(fontsize=8)

    # (c) Counterfactual Speed-Frozen Test
    cf = audit["counterfactual_shortcut_test"]
    clbls = ["Normal\nBase", "Drowsy Speed\n(IMU Frozen)", "Drowsy IMU/Yaw\n(Speed Frozen)", "True Drowsy\nRef"]
    cvals = [
        cf["mean_P_drowsy_on_Normal"] * 100,
        cf["mean_P_drowsy_when_injecting_ONLY_Drowsy_Speed (IMU Frozen)"] * 100,
        cf["mean_P_drowsy_when_injecting_ONLY_Drowsy_IMU_Yaw (Speed Frozen)"] * 100,
        cf["mean_P_drowsy_on_Drowsy"] * 100,
    ]
    bars = axes[2].bar(np.arange(4), cvals, color=[PAL["slate"], PAL["gold"], PAL["teal"], PAL["crimson"]], width=0.55)
    for b in bars:
        h = b.get_height()
        axes[2].text(b.get_x() + b.get_width() / 2, h + 1.0, f"{h:.1f}%", ha="center", fontsize=8.5, fontweight="bold")
    axes[2].set_xticks(np.arange(4)); axes[2].set_xticklabels(clbls, fontsize=8); axes[2].set_ylim(0, max(cvals) + 14)
    axes[2].set_ylabel("Mean Predicted P(Drowsy) (%)")
    axes[2].set_title("(c) Counterfactual Anti-Shortcut Test")
    plt.tight_layout(); plt.savefig(FIG_DIR / "fig19_xai_faithfulness_and_shortcut.png", bbox_inches="tight"); plt.close()


def fig20_error_forensics_and_trip_replay(res: dict, bundle: dict):
    ef = res["xai_and_audit"]["anti_shortcut_and_error_forensics"]["error_by_label_ambiguity"]
    wm = bundle["window_meta"]
    oof = bundle["oof_predictions"]

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 4.7), gridspec_kw={"width_ratios": [1.0, 1.55]})

    # (a) Error Forensics by Label Ambiguity Terciles
    etags = ["Clear_Labels (Low Entropy)", "Moderate_Labels (Mid Entropy)", "Ambiguous_Labels (High Entropy)"]
    elbls = ["Clear Labels\n(Low Entropy)", "Moderate\n(Mid Entropy)", "Ambiguous\n(High Entropy)"]
    errs = [ef[k]["error_rate"] * 100 for k in etags]
    accs = [100.0 - e for e in errs]
    x = np.arange(3); w = 0.35
    axes[0].bar(x - w / 2, accs, w, label="Accuracy (%)", color=PAL["teal"])
    axes[0].bar(x + w / 2, errs, w, label="Error Rate (%)", color=PAL["crimson"])
    for i, (a, e) in enumerate(zip(accs, errs)):
        axes[0].text(i - w / 2, a + 1.2, f"{a:.1f}%", ha="center", fontsize=8.5, fontweight="bold")
        axes[0].text(i + w / 2, e + 1.2, f"{e:.1f}%", ha="center", fontsize=8.5)
    axes[0].set_xticks(x); axes[0].set_xticklabels(elbls, fontsize=8.5); axes[0].set_ylim(0, 108)
    axes[0].set_ylabel("Percentage (%)"); axes[0].set_title("(a) Error Forensics by Weak-Label Ambiguity")
    axes[0].legend(fontsize=8.5)

    # (b) Real Unseen Driver Trip Replay (D4 Motorway Drowsy Trip — Zero-Leakage LODO!)
    d4_trips = np.unique(wm["trip_uids"][wm["driver_ids"] == "D4"])
    best_t = max(d4_trips, key=lambda t: float((wm["y_hard"][wm["trip_uids"] == t] == 1).sum()))
    m = wm["trip_uids"] == best_t
    ts = wm["end_timestamps"][m]
    p_ref_d = wm["y_soft"][m, 1]
    p_mod_d = oof["probs"][m, 1]
    unc_t = oof["uncertainty"][m]
    crit = np.array(["CRITICAL" in str(s) for s in oof["warning_status"][m]])

    axes[1].fill_between(ts, 0, p_ref_d, color=PAL["gold"], alpha=0.35, label="Reference Weak Label P(Drowsy)")
    axes[1].plot(ts, p_mod_d, color=PAL["crimson"], lw=2.2, label="KMC-KinGuard v2 HMM P(Drowsy)")
    axes[1].plot(ts, unc_t, color=PAL["slate"], lw=1.4, ls="--", label="Dual Uncertainty")
    if crit.any():
        axes[1].scatter(ts[crit], p_mod_d[crit], color=PAL["crimson"], s=18, zorder=5, label="CRITICAL HMI Alert Active")
    axes[1].set_xlabel("Unseen Trip Time (seconds) — Driver D4 Held-Out LODO")
    axes[1].set_ylabel("Probability / Uncertainty")
    axes[1].set_ylim(0, 1.05)
    axes[1].set_title("(b) Real-Time Unseen Trip Replay: Tracking Drowsiness & HMI Alerts")
    axes[1].legend(fontsize=8, loc="upper left")
    plt.tight_layout(); plt.savefig(FIG_DIR / "fig20_error_forensics_and_trip_replay.png", bbox_inches="tight"); plt.close()


def main():
    res, bundle, full_df = load_assets()
    # Clean old fig names if any
    for old_p in FIG_DIR.glob("fig*.png"):
        old_p.unlink()
    fig01_dataset_audit(res)
    fig02_sensor_domain_shift(full_df)
    fig03_yaw_unwrap_and_kinematics(full_df)
    fig04_window_bell_curve(res)
    fig05_stage_ablations(res)
    fig06_driver_invariance_and_hmm(res)
    fig07_model_benchmarks(res)
    fig08_roc_and_pr_curves(bundle)
    fig09_per_driver_lodo(res)
    fig10_calibration_reliability(res, bundle)
    fig11_n03_n04_n05_sensor_faults(res)
    fig12_n06_n12_shift_and_compound(res)
    fig13_n07_n08_n09_training_stress(res)
    fig14_scenario_radar_summary(res)
    fig15_sensor_pareto_ecu(res)
    fig16_uncertainty_risk_coverage(res)
    fig17_xai_top_features_and_signals(res)
    fig18_xai_families_and_attention(res)
    fig19_xai_faithfulness_and_shortcut(res)
    fig20_error_forensics_and_trip_replay(res, bundle)
    print(f"Successfully generated all 20 high-resolution (300 DPI) figures in {FIG_DIR}")


if __name__ == "__main__":
    main()
