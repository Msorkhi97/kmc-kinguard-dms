"""
KMC DMS-02 Master Reproducible Benchmark & Ablation Runner.

Executes EVERY required experiment, ablation, benchmark, 12 scenarios (N01-N12),
sensor configuration study (Config A/B/C/D_CAN/E_Optimal), Uncertainty/Risk-Coverage,
XAI + Anti-Shortcut Audit, ONNX export, and saves the ready-to-run Software Demo bundle!
"""

from __future__ import annotations
import json
import sys
import time
from pathlib import Path
import joblib
import numpy as np
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data_audit import audit_dataset
from src.preprocessing import load_all_trips, SENSOR_CONFIGS
from src.features import build_window_dataset
from src.metrics import (
    compute_classification_metrics,
    compute_lodo_summary,
    compute_risk_coverage_curve,
)
from src.models.baselines import (
    RuleBasedHeuristicBaseline,
    LogisticBaseline,
    RandomForestBaseline,
)
from src.models.gbdt_models import SoftRobustLGBM, RobustCatBoost
from src.models.deep_models import SequenceModelTrainer
from src.models.fusion_system import KMCKinGuard, select_driver_invariant_features
from src.uncertainty import estimate_markov_transition_matrix, causal_forward_hmm_filter
from src.scenarios import (
    run_lodo_eval_kinguard,
    eval_pretrained_lodo_models_on_dataset,
    run_fast_baseline_lodo,
)
from src.xai import (
    compute_treeshap_explanations,
    compute_xai_faithfulness_deletion,
    run_anti_shortcut_and_error_audit,
)

RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
RES_DIR = ROOT / "experiments" / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)
PROC_DIR.mkdir(parents=True, exist_ok=True)


def _quick_lodo_tabular(ds, model_fn, use_soft: bool = False):
    drivers = sorted(np.unique(ds.driver_ids).tolist())
    n = len(ds.y_hard)
    oof_p = np.zeros((n, 3), dtype=np.float64)
    oof_y = np.zeros(n, dtype=np.int64)
    lats = []
    for i, d in enumerate(drivers):
        tr = ds.driver_ids != d
        te = ds.driver_ids == d
        m = model_fn(i)
        if use_soft:
            m.fit(ds.X_tab[tr], ds.y_hard[tr], ds.y_soft[tr], groups=ds.driver_ids[tr])
        else:
            m.fit(ds.X_tab[tr], ds.y_hard[tr])
        t0 = time.perf_counter()
        p = m.predict_proba(ds.X_tab[te])
        lats.append((time.perf_counter() - t0) * 1000.0 / max(1, te.sum()))
        oof_p[te] = p
        oof_y[te] = m.predict(ds.X_tab[te])
    summ = compute_lodo_summary(ds.y_hard, oof_y, oof_p, ds.driver_ids, y_soft_true=ds.y_soft)
    summ["ms_per_window_cpu"] = float(np.mean(lats))
    return summ


def _quick_lodo_deep(ds, arch: str, epochs: int = 16, use_soft: bool = True, coral_w: float = 0.0):
    drivers = sorted(np.unique(ds.driver_ids).tolist())
    n = len(ds.y_hard)
    oof_p = np.zeros((n, 3), dtype=np.float64)
    oof_y = np.zeros(n, dtype=np.int64)
    lats = []
    for i, d in enumerate(drivers):
        tr = ds.driver_ids != d
        te = ds.driver_ids == d
        trainer = SequenceModelTrainer(
            arch=arch,
            in_channels=ds.X_seq.shape[1],
            epochs=epochs,
            coral_weight=coral_w,
            use_soft_labels=use_soft,
            use_augmentation=True,
            seed=42 + i * 7,
        )
        trainer.fit(ds.X_seq[tr], ds.y_hard[tr], ds.y_soft[tr], driver_ids=ds.driver_ids[tr])
        t0 = time.perf_counter()
        p = trainer.predict_proba(ds.X_seq[te])
        lats.append((time.perf_counter() - t0) * 1000.0 / max(1, te.sum()))
        oof_p[te] = p
        oof_y[te] = np.argmax(p, axis=1)
    summ = compute_lodo_summary(ds.y_hard, oof_y, oof_p, ds.driver_ids, y_soft_true=ds.y_soft)
    summ["ms_per_window_cpu"] = float(np.mean(lats))
    return summ


def main():
    t_start = time.time()
    all_results = {}

    print("[1/7] Running Data Audit & Loading 6 Driver CSVs...")
    audit_res = audit_dataset(RAW_DIR, PROC_DIR / "audit_summary.json")
    all_results["data_audit"] = {
        k: v for k, v in audit_res.items() if k != "drivers"
    }
    all_results["data_audit_drivers"] = {
        d: {k: v for k, v in info.items() if k != "trips"}
        for d, info in audit_res["drivers"].items()
    }
    full_df = load_all_trips(RAW_DIR)

    print("[2/7] Loading / Building Primary Multi-Scale Dataset (Config_C, 30s + 10s, stride=5s)...")
    t0 = time.time()
    cache_path = PROC_DIR / "ds_main_cache.joblib"
    if cache_path.exists():
        ds_main = joblib.load(cache_path)
    else:
        ds_main = build_window_dataset(
            full_df,
            sensor_config="Config_C",
            window_sec=30,
            short_window_sec=10,
            stride_sec=5,
            use_causal_rel=True,
            use_kinematic_speed_fallback=True,
            unwrap_yaw=True,
        )
        joblib.dump(ds_main, cache_path, compress=2)
    print(f"   Ready ds_main in {time.time()-t0:.1f}s: X_tab={ds_main.X_tab.shape}, X_seq={ds_main.X_seq.shape}")

    # =========================================================================
    # PART 1: STAGE-BY-STAGE SCIENTIFIC ABLATIONS
    # =========================================================================
    print("[3/7] Running Stage-by-Stage Scientific Ablations...")
    ablations = {}

    # Ablation 1: Complete Bell-Curve Window Horizon (10s, 20s, 30s, MultiScale 10s+30s, 45s+15s, 60s+15s)
    print("  - Ablation 1: Window Horizon Bell-Curve...")
    win_ablation = {}
    for tag, w_main, w_short in [
        ("Single_10s", 10, None),
        ("Single_20s", 20, None),
        ("Single_30s", 30, None),
        ("MultiScale_10s_30s", 30, 10),
        ("MultiScale_15s_45s", 45, 15),
        ("MultiScale_15s_60s", 60, 15),
    ]:
        ds_w = ds_main if tag == "MultiScale_10s_30s" else build_window_dataset(
            full_df, sensor_config="Config_C", window_sec=w_main, short_window_sec=w_short, stride_sec=5
        )
        res_w = run_fast_baseline_lodo(ds_w, mode="soft_sce", augment_noise_frac=0.2)
        win_ablation[tag] = {
            "n_windows": int(len(ds_w.y_hard)),
            "n_features": int(ds_w.X_tab.shape[1]),
            "macro_f1": res_w["overall"]["macro_f1"],
            "drowsy_recall": res_w["overall"]["drowsy_recall"],
            "drowsy_far": res_w["overall"]["drowsy_far"],
            "balanced_accuracy": res_w["overall"]["balanced_accuracy"],
            "lodo_macro_f1_mean": res_w["lodo_mean"]["macro_f1"],
            "lodo_macro_f1_std": res_w["lodo_std"]["macro_f1"],
        }
    ablations["window_horizon"] = win_ablation

    # Ablation 2: Preprocessing (Raw vs Yaw Unwrap vs Yaw Unwrap + Causal Rolling Self-Baseline)
    print("  - Ablation 2: Preprocessing & Causal Normalization...")
    prep_ablation = {}
    for tag, unwrap, causal_rel in [
        ("Raw_NoUnwrap_NoCausalNorm", False, False),
        ("YawUnwrap_Only", True, False),
        ("YawUnwrap_Plus_CausalRollingNorm", True, True),
    ]:
        ds_p = ds_main if (unwrap and causal_rel) else build_window_dataset(
            full_df, sensor_config="Config_C", window_sec=30, short_window_sec=10, stride_sec=5,
            use_causal_rel=causal_rel, unwrap_yaw=unwrap,
        )
        res_p = run_fast_baseline_lodo(ds_p, mode="soft_sce", augment_noise_frac=0.2)
        prep_ablation[tag] = {
            "macro_f1": res_p["overall"]["macro_f1"],
            "drowsy_recall": res_p["overall"]["drowsy_recall"],
            "drowsy_far": res_p["overall"]["drowsy_far"],
            "lodo_macro_f1_mean": res_p["lodo_mean"]["macro_f1"],
            "lodo_macro_f1_std": res_p["lodo_std"]["macro_f1"],
            "worst_driver_macro_f1": res_p["worst_driver_macro_f1"],
        }
    ablations["preprocessing"] = prep_ablation

    # Ablation 3: Weak & Noisy Label Learning (Clean LODO AND 20% Label Noise N08)
    print("  - Ablation 3: Weak & Noisy Label Strategies (Clean & 20% Noise)...")
    label_ablation = {}
    for mode in ["hard_ce", "soft_kl", "soft_sce", "soft_sce_cl"]:
        res_clean = run_fast_baseline_lodo(ds_main, mode=mode, augment_noise_frac=0.2, train_label_noise_rate=0.0)
        res_noisy20 = run_fast_baseline_lodo(ds_main, mode=mode, augment_noise_frac=0.2, train_label_noise_rate=0.20)
        label_ablation[mode] = {
            "clean_macro_f1": res_clean["overall"]["macro_f1"],
            "clean_drowsy_recall": res_clean["overall"]["drowsy_recall"],
            "clean_soft_kl": res_clean["overall"].get("soft_kl_div", 0.0),
            "clean_brier": res_clean["overall"].get("brier_hard", 0.0),
            "noise20_macro_f1": res_noisy20["overall"]["macro_f1"],
            "noise20_drowsy_recall": res_noisy20["overall"]["drowsy_recall"],
            "f1_drop_under_20pct_noise": res_clean["overall"]["macro_f1"] - res_noisy20["overall"]["macro_f1"],
        }
    ablations["weak_label_learning"] = label_ablation

    # Ablation 4: Literature Critique — Random 5-Fold Split vs Strict 6-Fold LODO
    print("  - Ablation 4: Random Split (Leakage Trap) vs Strict LODO...")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    rand_p = np.zeros((len(ds_main.y_hard), 3))
    rand_y = np.zeros(len(ds_main.y_hard), dtype=np.int64)
    for tr_i, va_i in skf.split(ds_main.X_tab, ds_main.y_hard):
        m = SoftRobustLGBM(mode="hard_ce", augment_noise_frac=0.0, seed=42)
        m.fit(ds_main.X_tab[tr_i], ds_main.y_hard[tr_i], ds_main.y_soft[tr_i])
        p = m.predict_proba(ds_main.X_tab[va_i])
        rand_p[va_i] = p
        rand_y[va_i] = np.argmax(p, axis=1)
    rand_metrics = compute_classification_metrics(ds_main.y_hard, rand_y, rand_p, ds_main.y_soft)
    lodo_hard_ref = run_fast_baseline_lodo(ds_main, mode="hard_ce", augment_noise_frac=0.0)
    ablations["split_leakage_critique"] = {
        "random_5fold_split": rand_metrics,
        "strict_lodo_split": lodo_hard_ref["overall"],
        "accuracy_inflation_pct": 100.0 * (rand_metrics["accuracy"] - lodo_hard_ref["overall"]["accuracy"]),
        "macro_f1_inflation_pct": 100.0 * (rand_metrics["macro_f1"] - lodo_hard_ref["overall"]["macro_f1"]),
    }

    # Ablation 5: LODO Driver-Invariance Feature Pruning (k=358, 180, 140, 100)
    print("  - Ablation 5: LODO Driver-Invariance Feature Pruning...")
    inv_ablation = {}
    drivers_list = sorted(np.unique(ds_main.driver_ids).tolist())
    for tag, top_k, alpha in [
        ("All_358_NoPrune", 358, 0.0),
        ("InvFeat_k180_a0.50", 180, 0.50),
        ("InvFeat_k140_a0.70", 140, 0.70),
        ("InvFeat_k100_a0.85", 100, 0.85),
    ]:
        oof_p = np.zeros((len(ds_main.y_hard), 3))
        oof_hf = np.zeros((len(ds_main.y_hard), 3))
        for i, d in enumerate(drivers_list):
            tr, te = ds_main.driver_ids != d, ds_main.driver_ids == d
            if alpha > 0:
                cols, _ = select_driver_invariant_features(ds_main.X_tab[tr], ds_main.y_hard[tr], ds_main.driver_ids[tr], top_k=top_k, drv_penalty_alpha=alpha)
            else:
                cols = np.arange(ds_main.X_tab.shape[1])
            m = SoftRobustLGBM(mode="soft_sce", augment_noise_frac=0.2, seed=42 + i)
            m.fit(ds_main.X_tab[tr][:, cols], ds_main.y_hard[tr], ds_main.y_soft[tr])
            p_te = m.predict_proba(ds_main.X_tab[te][:, cols], apply_logit_adj=True)
            oof_p[te] = p_te
            A = estimate_markov_transition_matrix(ds_main.y_hard[tr], ds_main.trip_uids[tr], stickiness_boost=0.28)
            pr = np.bincount(ds_main.y_hard[tr], minlength=3).astype(np.float64); pr /= pr.sum()
            oof_hf[te] = causal_forward_hmm_filter(p_te, ds_main.trip_uids[te], A, pr, prior_tau=0.22)
        sr = compute_lodo_summary(ds_main.y_hard, np.argmax(oof_p, axis=1), oof_p, ds_main.driver_ids, ds_main.y_soft)
        sh = compute_lodo_summary(ds_main.y_hard, np.argmax(oof_hf, axis=1), oof_hf, ds_main.driver_ids, ds_main.y_soft)
        inv_ablation[tag] = {
            "top_k": top_k,
            "alpha": alpha,
            "raw_macro_f1": sr["overall"]["macro_f1"],
            "raw_accuracy": sr["overall"]["accuracy"],
            "hmm_macro_f1": sh["overall"]["macro_f1"],
            "hmm_accuracy": sh["overall"]["accuracy"],
            "hmm_balanced_acc": sh["overall"]["balanced_accuracy"],
            "hmm_drowsy_recall": sh["overall"]["drowsy_recall"],
            "hmm_drowsy_far": sh["overall"]["drowsy_far"],
            "hmm_lodo_mean_f1": sh["lodo_mean"]["macro_f1"],
            "worst_driver_f1": sh["worst_driver_macro_f1"],
        }
    ablations["driver_invariance_pruning"] = inv_ablation

    all_results["ablations"] = ablations

    # =========================================================================
    # PART 2: FULL MODEL BENCHMARK SUITE (STRICT 6-FOLD LODO)
    # =========================================================================
    print("[4/7] Running Full 9-Model Benchmark Suite (Strict 6-Fold LODO)...")
    model_benchmarks = {}

    model_benchmarks["1_RuleBased_Heuristic"] = _quick_lodo_tabular(
        ds_main, lambda i: RuleBasedHeuristicBaseline(ds_main.feature_names), use_soft=False
    )
    model_benchmarks["2_LogisticRegression_Hard"] = _quick_lodo_tabular(
        ds_main, lambda i: LogisticBaseline(seed=42 + i), use_soft=False
    )
    model_benchmarks["3_RandomForest_Hard"] = _quick_lodo_tabular(
        ds_main, lambda i: RandomForestBaseline(seed=42 + i, n_estimators=180), use_soft=False
    )
    model_benchmarks["4_LightGBM_SoftSCE_CL"] = _quick_lodo_tabular(
        ds_main, lambda i: SoftRobustLGBM(mode="soft_sce_cl", seed=42 + i), use_soft=True
    )
    # CatBoost LODO
    drivers = sorted(np.unique(ds_main.driver_ids).tolist())
    cb_p = np.zeros((len(ds_main.y_hard), 3))
    cb_y = np.zeros(len(ds_main.y_hard), dtype=np.int64)
    cb_lats = []
    for i, d in enumerate(drivers):
        tr, te = ds_main.driver_ids != d, ds_main.driver_ids == d
        cb = RobustCatBoost(seed=42 + i)
        cb.fit(ds_main.X_tab[tr], ds_main.y_hard[tr], ds_main.y_soft[tr])
        t0 = time.perf_counter()
        p = cb.predict_proba(ds_main.X_tab[te])
        cb_lats.append((time.perf_counter() - t0) * 1000.0 / max(1, te.sum()))
        cb_p[te], cb_y[te] = p, np.argmax(p, axis=1)
    cb_summ = compute_lodo_summary(ds_main.y_hard, cb_y, cb_p, ds_main.driver_ids, ds_main.y_soft)
    cb_summ["ms_per_window_cpu"] = float(np.mean(cb_lats))
    model_benchmarks["5_CatBoost_EntropyWeighted"] = cb_summ

    print("  - Training Deep Sequence Literature Benchmarks (1D-CNN, Causal GRU, CausalConvGRU+CORAL)...")
    model_benchmarks["6_CNN1D_Baseline"] = _quick_lodo_deep(ds_main, arch="cnn1d", epochs=14, use_soft=True, coral_w=0.0)
    model_benchmarks["7_CausalGRU_SalehBaseline"] = _quick_lodo_deep(ds_main, arch="gru", epochs=14, use_soft=True, coral_w=0.0)
    model_benchmarks["8_CausalDilatedTCN_CORAL"] = _quick_lodo_deep(ds_main, arch="tcn", epochs=16, use_soft=True, coral_w=0.20)

    print("  - Training Flagship Proposed System: KMC-KinGuard (Dual-Stream Fusion + Uncertainty + Hysteresis)...")
    kinguard_lodo_summ, kinguard_oof_preds, kinguard_lodo_models = run_lodo_eval_kinguard(
        ds_main,
        use_tcn=True,
        use_catboost=True,
        lgbm_mode="soft_sce_cl",
        tcn_epochs=16,
        use_hysteresis=True,
        seed=42,
    )
    model_benchmarks["9_KMC_KinGuard_Proposed"] = kinguard_lodo_summ

    # Save compact summary of benchmarks
    all_results["model_benchmarks"] = {
        name: {
            "overall": b["overall"],
            "lodo_mean": b["lodo_mean"],
            "lodo_std": b["lodo_std"],
            "worst_driver": b["worst_driver"],
            "worst_driver_macro_f1": b["worst_driver_macro_f1"],
            "per_driver": b["per_driver"],
            "confusion_matrix": b["confusion_matrix"],
            "ms_per_window_cpu": b.get("ms_per_window_cpu", 0.0),
            "raw_frame_metrics": b.get("raw_frame_metrics", None),
            "uncertain_rate": b.get("uncertain_rate", 0.0),
        }
        for name, b in model_benchmarks.items()
    }

    # Ablation 6: Temporal Decoding Progression (Raw Frame -> EMA Hysteresis -> Causal Forward-HMM + HMI)
    all_results["ablations"]["hysteresis_hmi"] = {
        "framewise_raw": kinguard_lodo_summ["raw_frame_metrics"],
        "causal_ema_hysteresis": kinguard_lodo_summ["ema_hysteresis_metrics"],
        "causal_forward_hmm_hmi": kinguard_lodo_summ["overall"],
        "learned_markov_transition_matrix": kinguard_lodo_summ["transition_matrix_mean"],
    }

    # Checkpoint after Part 2 & print headline results immediately!
    with open(RES_DIR / "all_results.json", "w", encoding="utf-8") as fp:
        json.dump(all_results, fp, indent=2, ensure_ascii=False)
    print("\n=== CHECKPOINT: HEADLINE 9-MODEL BENCHMARK (Strict 6-Fold LODO) ===")
    for name, b in all_results["model_benchmarks"].items():
        ov = b["overall"]
        print(
            f"  {name:32s} | Acc={ov['accuracy']:.3f} | MacroF1={ov['macro_f1']:.3f} | "
            f"BalAcc={ov['balanced_accuracy']:.3f} | DrowsyRec={ov['drowsy_recall']:.3f} | "
            f"FAR={ov['drowsy_far']:.3f} | {b['ms_per_window_cpu']:.2f} ms/win"
        )

    # =========================================================================
    # PART 3: ALL 12 OFFICIAL TEST SCENARIOS (N01 - N12)
    # =========================================================================
    print("[5/7] Executing All 12 Official Competition Scenarios (N01 - N12)...")
    scenarios_out = {}

    # N01 (Overall Clean) & N02 (Cross-Driver Unseen LODO)
    base_clean = run_fast_baseline_lodo(ds_main, mode="hard_ce", augment_noise_frac=0.0)
    scenarios_out["N01_Clean_Overall"] = {
        "baseline_hard": base_clean["overall"],
        "kinguard": kinguard_lodo_summ["overall"],
    }
    scenarios_out["N02_CrossDriver_LODO"] = {
        "baseline_hard": {**base_clean["lodo_mean"], "std_macro_f1": base_clean["lodo_std"]["macro_f1"], "worst_f1": base_clean["worst_driver_macro_f1"]},
        "kinguard": {**kinguard_lodo_summ["lodo_mean"], "std_macro_f1": kinguard_lodo_summ["lodo_std"]["macro_f1"], "worst_f1": kinguard_lodo_summ["worst_driver_macro_f1"]},
    }

    # N03: Gaussian Noise on Acceleration Signals (3 physically calibrated SNR levels vs ~0.03G signal std)
    print("  - Scenario N03: Accel Noise (SNR 15dB / 8dB / 2dB)...")
    n03_levels = {}
    for sig_lvl, tag in [(0.005, "Low_0.005G"), (0.012, "Med_0.012G"), (0.025, "High_0.025G")]:
        ds_n03 = build_window_dataset(full_df, sensor_config="Config_C", perturbation={"acc_noise_std": sig_lvl}, seed=103)
        kg_n03, _ = eval_pretrained_lodo_models_on_dataset(kinguard_lodo_models, ds_n03)
        bs_n03 = run_fast_baseline_lodo(ds_main, ds_test=ds_n03, mode="hard_ce", augment_noise_frac=0.0)
        n03_levels[tag] = {"baseline_hard": bs_n03["overall"], "kinguard": kg_n03["overall"], "mean_unc": kg_n03["mean_uncertainty"]}
    scenarios_out["N03_Accel_Noise"] = n03_levels

    # N04: Temporary Speed Dropout + Ablation (Forward-fill vs Kinematic Fallback!)
    print("  - Scenario N04: Temporary Speed Dropout (+ Kinematic Fallback Ablation)...")
    ds_n04_kin = build_window_dataset(
        full_df, sensor_config="Config_C", perturbation={"speed_dropout_frac": 0.25},
        use_kinematic_speed_fallback=True, seed=104,
    )
    ds_n04_ff = build_window_dataset(
        full_df, sensor_config="Config_C", perturbation={"speed_dropout_frac": 0.25},
        use_kinematic_speed_fallback=False, seed=104,
    )
    kg_n04_kin, _ = eval_pretrained_lodo_models_on_dataset(kinguard_lodo_models, ds_n04_kin)
    kg_n04_ff, _ = eval_pretrained_lodo_models_on_dataset(kinguard_lodo_models, ds_n04_ff)
    bs_n04 = run_fast_baseline_lodo(ds_main, ds_test=ds_n04_ff, mode="hard_ce", augment_noise_frac=0.0)
    scenarios_out["N04_Speed_Dropout_25pct"] = {
        "baseline_hard_ffill": bs_n04["overall"],
        "kinguard_ffill_only": kg_n04_ff["overall"],
        "kinguard_kinematic_fallback": kg_n04_kin["overall"],
        "mean_unc": kg_n04_kin["mean_uncertainty"],
    }

    # N05: Drop One Acceleration Axis (X, Y, Z separately)
    print("  - Scenario N05: Drop Acceleration Axis (X, Y, Z)...")
    n05_axes = {}
    for ax in ["x", "y", "z"]:
        ds_n05 = build_window_dataset(full_df, sensor_config="Config_C", perturbation={"drop_accel_axis": ax}, seed=105)
        kg_n05, _ = eval_pretrained_lodo_models_on_dataset(kinguard_lodo_models, ds_n05)
        bs_n05 = run_fast_baseline_lodo(ds_main, ds_test=ds_n05, mode="hard_ce", augment_noise_frac=0.0)
        n05_axes[f"Drop_Axis_{ax.upper()}"] = {"baseline_hard": bs_n05["overall"], "kinguard": kg_n05["overall"], "mean_unc": kg_n05["mean_uncertainty"]}
    scenarios_out["N05_Drop_Accel_Axis"] = n05_axes

    # N06: Distribution Shift (Amplitude Scaling 0.75x and 1.30x + Bias Shift)
    print("  - Scenario N06: Signal Amplitude Shift...")
    n06_shifts = {}
    for tag, pert in [("Scale_0.75x", {"scale_factor": 0.75}), ("Scale_1.30x", {"scale_factor": 1.30}), ("Scale_1.25x_Bias", {"scale_factor": 1.25, "bias_shift": 0.8})]:
        ds_n06 = build_window_dataset(full_df, sensor_config="Config_C", perturbation=pert, seed=106)
        kg_n06, _ = eval_pretrained_lodo_models_on_dataset(kinguard_lodo_models, ds_n06)
        bs_n06 = run_fast_baseline_lodo(ds_main, ds_test=ds_n06, mode="hard_ce", augment_noise_frac=0.0)
        n06_shifts[tag] = {"baseline_hard": bs_n06["overall"], "kinguard": kg_n06["overall"], "mean_unc": kg_n06["mean_uncertainty"]}
    scenarios_out["N06_Amplitude_Shift"] = n06_shifts

    # N07: Reduced Training Data Size (75%, 50%, 25%, 10%)
    print("  - Scenario N07: Reduced Training Samples...")
    n07_sizes = {}
    for frac in [0.75, 0.50, 0.25, 0.10]:
        kg_n07, _, _ = run_lodo_eval_kinguard(ds_main, use_tcn=True, use_catboost=True, tcn_epochs=10, train_subsample_frac=frac, seed=107)
        bs_n07 = run_fast_baseline_lodo(ds_main, mode="hard_ce", train_subsample_frac=frac, seed=107)
        n07_sizes[f"Train_{int(frac*100)}pct"] = {"baseline_hard": bs_n07["overall"], "kinguard": kg_n07["overall"]}
    scenarios_out["N07_Reduced_Train_Data"] = n07_sizes

    # N08: Injected Training Label Noise (10%, 20%, 30%)
    print("  - Scenario N08: Training Label Noise (10%, 20%, 30%)...")
    n08_noise = {}
    for nr in [0.10, 0.20, 0.30]:
        kg_n08, _, _ = run_lodo_eval_kinguard(ds_main, use_tcn=True, use_catboost=True, lgbm_mode="soft_sce_cl", tcn_epochs=10, train_label_noise_rate=nr, seed=108)
        bs_n08 = run_fast_baseline_lodo(ds_main, mode="hard_ce", train_label_noise_rate=nr, seed=108)
        n08_noise[f"LabelNoise_{int(nr*100)}pct"] = {"baseline_hard": bs_n08["overall"], "kinguard": kg_n08["overall"]}
    scenarios_out["N08_Label_Noise"] = n08_noise

    # N09: Increased Class Imbalance (Keep 50% and 25% of Drowsy training samples)
    print("  - Scenario N09: Increased Class Imbalance...")
    n09_imb = {}
    for kf in [0.50, 0.25]:
        kg_n09, _, _ = run_lodo_eval_kinguard(ds_main, use_tcn=True, use_catboost=True, tcn_epochs=10, drowsy_keep_frac=kf, seed=109)
        bs_n09 = run_fast_baseline_lodo(ds_main, mode="hard_ce", drowsy_keep_frac=kf, seed=109)
        n09_imb[f"DrowsyKeep_{int(kf*100)}pct"] = {"baseline_hard": bs_n09["overall"], "kinguard": kg_n09["overall"]}
    scenarios_out["N09_Class_Imbalance"] = n09_imb

    # N10: Sensor Configuration Study (Config A, B, C, D_CAN, E_Optimal)
    print("  - Scenario N10: Feature Efficiency (Config A, B, C, D_CAN, E_Optimal)...")
    n10_configs = {}
    for cfg_name, sig_list in SENSOR_CONFIGS.items():
        if cfg_name == "Config_C":
            ds_c = ds_main
            kg_c = kinguard_lodo_summ
            bs_c = base_clean
        else:
            ds_c = build_window_dataset(full_df, sensor_config=cfg_name, window_sec=30, short_window_sec=10, stride_sec=5)
            kg_c, _, _ = run_lodo_eval_kinguard(ds_c, use_tcn=True, use_catboost=True, tcn_epochs=12, seed=110)
            bs_c = run_fast_baseline_lodo(ds_c, mode="hard_ce", augment_noise_frac=0.0)
        n10_configs[cfg_name] = {
            "signals": sig_list,
            "n_signals": len(sig_list),
            "n_features": int(ds_c.X_tab.shape[1]),
            "baseline_hard": bs_c["overall"],
            "kinguard": kg_c["overall"],
            "lodo_mean": kg_c["lodo_mean"],
            "ms_per_window_cpu": kg_c.get("ms_per_window_cpu", 0.0),
        }
    # Compute official Feature Efficiency relative to Config_C
    f1_full = n10_configs["Config_C"]["kinguard"]["macro_f1"]
    for cfg_name, info in n10_configs.items():
        info["f1_retention_pct"] = round(100.0 * info["kinguard"]["macro_f1"] / max(f1_full, 1e-6), 2)
        info["signal_reduction_pct"] = round(100.0 * (1.0 - info["n_signals"] / len(SENSOR_CONFIGS["Config_C"])), 1)
    scenarios_out["N10_Sensor_Configs"] = n10_configs

    # N11: Ambiguous Weak-Label Samples Evaluation (Calibrated at 85% coverage operating point)
    print("  - Scenario N11: Ambiguous Label Samples & Uncertainty...")
    q75_ent = float(np.percentile(ds_main.y_entropy, 75))
    q50_ent = float(np.percentile(ds_main.y_entropy, 50))
    m_amb = ds_main.y_entropy >= q75_ent
    m_clr = ds_main.y_entropy <= q50_ent
    u_thresh_85 = float(np.percentile(kinguard_oof_preds["uncertainty"], 85))
    for _m in kinguard_lodo_models:
        _m.uncertain_thresh = u_thresh_85
    is_unc_85 = kinguard_oof_preds["uncertainty"] >= u_thresh_85
    scenarios_out["N11_Ambiguous_Labels"] = {
        "entropy_p75_threshold": q75_ent,
        "uncertainty_threshold_85cov": u_thresh_85,
        "ambiguous_subset": {
            "n_samples": int(m_amb.sum()),
            "mean_model_uncertainty": float(kinguard_oof_preds["uncertainty"][m_amb].mean()),
            "uncertain_flag_rate": float(is_unc_85[m_amb].mean()),
            **compute_classification_metrics(ds_main.y_hard[m_amb], kinguard_oof_preds["pred"][m_amb], kinguard_oof_preds["probs"][m_amb]),
        },
        "clear_subset": {
            "n_samples": int(m_clr.sum()),
            "mean_model_uncertainty": float(kinguard_oof_preds["uncertainty"][m_clr].mean()),
            "uncertain_flag_rate": float(is_unc_85[m_clr].mean()),
            **compute_classification_metrics(ds_main.y_hard[m_clr], kinguard_oof_preds["pred"][m_clr], kinguard_oof_preds["probs"][m_clr]),
        },
    }

    # N12: Simultaneous Compound Perturbations (Noise 0.015G + Speed Dropout 20% + Scale 1.15x + Unseen Driver!)
    print("  - Scenario N12: Simultaneous Multi-Perturbation Stress Test...")
    ds_n12 = build_window_dataset(
        full_df,
        sensor_config="Config_C",
        perturbation={"acc_noise_std": 0.015, "speed_dropout_frac": 0.20, "scale_factor": 1.15},
        use_kinematic_speed_fallback=True,
        seed=112,
    )
    kg_n12, _ = eval_pretrained_lodo_models_on_dataset(kinguard_lodo_models, ds_n12)
    bs_n12 = run_fast_baseline_lodo(ds_main, ds_test=ds_n12, mode="hard_ce", augment_noise_frac=0.0)
    scenarios_out["N12_Compound_Perturbations"] = {
        "baseline_hard": bs_n12["overall"],
        "kinguard": kg_n12["overall"],
        "mean_unc": kg_n12["mean_uncertainty"],
        "uncertain_rate": kg_n12["uncertain_rate"],
    }

    all_results["scenarios"] = scenarios_out

    # =========================================================================
    # PART 4: UNCERTAINTY & RISK-COVERAGE CURVE (SELECTIVE PREDICTION)
    # =========================================================================
    print("[6/7] Computing Uncertainty Risk-Coverage, XAI, Faithfulness & Anti-Shortcut Audit...")
    rc_dual = compute_risk_coverage_curve(ds_main.y_hard, kinguard_oof_preds["pred"], kinguard_oof_preds["uncertainty"])
    rc_ale_only = compute_risk_coverage_curve(ds_main.y_hard, kinguard_oof_preds["pred"], kinguard_oof_preds["aleatoric"])
    all_results["uncertainty_analysis"] = {
        "dual_uncertainty_risk_coverage": rc_dual,
        "aleatoric_only_risk_coverage": rc_ale_only,
        "mean_aleatoric": float(kinguard_oof_preds["aleatoric"].mean()),
        "mean_epistemic_js": float(kinguard_oof_preds["epistemic_js"].mean()),
        "mean_ood_score": float(kinguard_oof_preds["ood_score"].mean()),
    }

    # =========================================================================
    # PART 5: FULL XAI + FAITHFULNESS + ANTI-SHORTCUT AUDIT + PRODUCTION BUNDLE
    # =========================================================================
    # Fit full production model (on all 6 drivers) for deployable demo + global SHAP + ONNX sizing
    prod_model = KMCKinGuard(
        in_seq_channels=ds_main.X_seq.shape[1],
        use_tcn=True,
        use_catboost=True,
        lgbm_mode="soft_sce_cl",
        tcn_epochs=20,
        seed=42,
    )
    prod_model.fit(
        ds_main.X_tab, ds_main.X_seq, ds_main.y_hard, ds_main.y_soft,
        driver_ids=ds_main.driver_ids, trip_uids=ds_main.trip_uids, calibrate_safety=True,
    )

    # Save model bundle & export ONNX neural branch for size/ECU profiling
    bundle_size_mb = prod_model.save(RES_DIR / "kinguard_production.joblib")
    onnx_kb = prod_model.tcn.export_onnx(RES_DIR / "kinguard_tcn_branch.onnx", seq_len=ds_main.X_seq.shape[2])

    # Verify ONNX Runtime real-time single-window (batch=1) ECU inference speed on CPU!
    import onnxruntime as ort
    sess = ort.InferenceSession(str(RES_DIR / "kinguard_tcn_branch.onnx"), providers=["CPUExecutionProvider"])
    sample_x = ds_main.X_seq[:1].astype(np.float32)
    # Warmup
    for _ in range(5):
        sess.run(None, {"kinematic_sequence": sample_x})
    t0 = time.perf_counter()
    for _ in range(200):
        sess.run(None, {"kinematic_sequence": sample_x})
    onnx_ms_per_win = ((time.perf_counter() - t0) * 1000.0) / 200.0

    # Global TreeSHAP on Fold-0 held-out driver (unseen!) + Faithfulness Deletion Curve
    fold0_model = kinguard_lodo_models[0]
    m_d1 = ds_main.driver_ids == "D1"
    shap_res = compute_treeshap_explanations(
        fold0_model.lgbm,
        ds_main.X_tab[m_d1],
        ds_main.feature_names,
        ds_main.feature_signal_map,
        max_samples=800,
    )
    faith_res = compute_xai_faithfulness_deletion(
        fold0_model.lgbm,
        ds_main.X_tab[m_d1],
        ds_main.y_hard[m_d1],
        shap_res["feature_ranking_indices"],
    )

    # Temporal Attention average profile for Drowsy vs Aggressive vs Normal windows
    attn_profiles = {}
    for cid, cname in enumerate(["Normal", "Drowsy", "Aggressive"]):
        mc = ds_main.y_hard == cid
        if mc.any():
            attn_profiles[cname] = kinguard_oof_preds["temporal_attention"][mc].mean(axis=0).tolist()

    # Anti-Shortcut & Error Forensics Audit (strictly on LODO OOF predictions!)
    audit_xai = run_anti_shortcut_and_error_audit(
        y_true=ds_main.y_hard,
        y_pred=kinguard_oof_preds["pred"],
        y_prob=kinguard_oof_preds["probs"],
        road_types_audit=ds_main.road_types_audit,
        mean_speed_audit=ds_main.mean_speed_audit,
        label_entropy=ds_main.y_entropy,
        driver_ids=ds_main.driver_ids,
        lgbm_model_full=fold0_model.lgbm,
        X_tab_sample=ds_main.X_tab,
        feature_names=ds_main.feature_names,
    )

    all_results["xai_and_audit"] = {
        "top_global_features": shap_res["top_global_features"],
        "top_drowsy_features": shap_res["top_drowsy_features"],
        "top_aggressive_features": shap_res["top_aggressive_features"],
        "signal_importance_pct": shap_res["signal_importance_pct"],
        "signal_drowsy_pct": shap_res["signal_drowsy_pct"],
        "signal_aggressive_pct": shap_res["signal_aggressive_pct"],
        "family_importance_pct": shap_res["family_importance_pct"],
        "family_drowsy_pct": shap_res["family_drowsy_pct"],
        "faithfulness_deletion": faith_res,
        "temporal_attention_profiles": attn_profiles,
        "anti_shortcut_and_error_forensics": audit_xai,
    }

    all_results["deployment_profiling"] = {
        "full_bundle_size_mb": round(bundle_size_mb, 3),
        "tcn_onnx_size_kb": round(onnx_kb, 2),
        "onnx_tcn_ms_per_window_cpu": round(onnx_ms_per_win, 4),
        "kinguard_full_ms_per_window_cpu": round(kinguard_lodo_summ["ms_per_window_cpu"], 4),
        "tcn_param_count": int(sum(p.numel() for p in prod_model.tcn.model.parameters())),
    }

    # Save JSON results
    with open(RES_DIR / "all_results.json", "w", encoding="utf-8") as fp:
        json.dump(all_results, fp, indent=2, ensure_ascii=False)

    # Save LODO fold models + metadata for the Interactive Software Demo (zero-leakage replay!)
    joblib.dump(
        {
            "lodo_models": {drv: m for drv, m in zip(drivers, kinguard_lodo_models)},
            "feature_names": ds_main.feature_names,
            "feature_signal_map": ds_main.feature_signal_map,
            "seq_channel_names": ds_main.seq_channel_names,
            "oof_predictions": kinguard_oof_preds,
            "window_meta": {
                "driver_ids": ds_main.driver_ids,
                "trip_uids": ds_main.trip_uids,
                "end_timestamps": ds_main.end_timestamps,
                "y_hard": ds_main.y_hard,
                "y_soft": ds_main.y_soft,
                "y_entropy": ds_main.y_entropy,
                "road_types_audit": ds_main.road_types_audit,
            },
        },
        RES_DIR / "demo_lodo_bundle.joblib",
        compress=3,
    )

    print(f"[7/7] ALL EXPERIMENTS COMPLETED in {(time.time()-t_start)/60.0:.2f} minutes!")
    print("\n=== KEY HEADLINE RESULTS (Strict 6-Fold LODO) ===")
    for name, b in all_results["model_benchmarks"].items():
        ov = b["overall"]
        print(
            f"{name:32s} | Acc={ov['accuracy']:.3f} | MacroF1={ov['macro_f1']:.3f} | "
            f"BalAcc={ov['balanced_accuracy']:.3f} | DrowsyRec={ov['drowsy_recall']:.3f} | "
            f"FAR={ov['drowsy_far']:.3f} | {b['ms_per_window_cpu']:.2f} ms/win"
        )


if __name__ == "__main__":
    main()
