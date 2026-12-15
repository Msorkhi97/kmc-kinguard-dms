"""
KMC DMS-02 Official 12-Scenario Evaluation Engine (N01 through N12).

Strictly enforces zero data leakage:
- All perturbations on sensor inputs (N03, N04, N05, N06, N12) are applied ONLY to the held-out test driver
- All training corruptions (N07 reduced train size, N08 injected label noise, N09 class imbalance)
  are applied ONLY to the 5 training drivers while evaluating on the CLEAN held-out test driver!
"""

from __future__ import annotations
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd

from .features import WindowDataset, build_window_dataset
from .labels import inject_label_noise
from .metrics import compute_lodo_summary, compute_classification_metrics
from .models.gbdt_models import SoftRobustLGBM
from .models.fusion_system import KMCKinGuard


def run_lodo_eval_kinguard(
    ds_train_source: WindowDataset,
    ds_test_source: WindowDataset | None = None,
    use_tcn: bool = True,
    use_catboost: bool = True,
    lgbm_mode: str = "soft_sce_cl",
    tcn_epochs: int = 18,
    train_subsample_frac: float = 1.0,
    train_label_noise_rate: float = 0.0,
    drowsy_keep_frac: float = 1.0,
    use_hysteresis: bool = True,
    seed: int = 42,
) -> Tuple[Dict, Dict[str, np.ndarray], List[KMCKinGuard]]:
    """
    Execute strict 6-Fold Leave-One-Driver-Out (LODO) evaluation for KMCKinGuard.
    If `ds_test_source` is given (e.g. perturbed sensor dataset), training uses `ds_train_source`
    and testing evaluates on `ds_test_source` for each held-out driver!
    """
    if ds_test_source is None:
        ds_test_source = ds_train_source

    n_test = len(ds_test_source.y_hard)
    oof_probs = np.zeros((n_test, 3), dtype=np.float64)
    oof_probs_frame = np.zeros((n_test, 3), dtype=np.float64)
    oof_pred = np.zeros(n_test, dtype=np.int64)
    oof_pred_raw = np.zeros(n_test, dtype=np.int64)
    oof_pred_ema = np.zeros(n_test, dtype=np.int64)
    oof_unc = np.zeros(n_test, dtype=np.float32)
    oof_ale = np.zeros(n_test, dtype=np.float32)
    oof_epi = np.zeros(n_test, dtype=np.float32)
    oof_ood = np.zeros(n_test, dtype=np.float32)
    oof_is_unc = np.zeros(n_test, dtype=bool)
    oof_warn = np.empty(n_test, dtype=object)
    oof_attn = np.zeros((n_test, ds_test_source.X_seq.shape[2]), dtype=np.float32)
    latencies: List[float] = []
    models: List[KMCKinGuard] = []

    drivers = sorted(np.unique(ds_train_source.driver_ids).tolist())
    rng = np.random.default_rng(seed)

    for fold_idx, test_drv in enumerate(drivers):
        tr_mask = ds_train_source.driver_ids != test_drv
        te_mask = ds_test_source.driver_ids == test_drv

        X_tab_tr = ds_train_source.X_tab[tr_mask].copy()
        X_seq_tr = ds_train_source.X_seq[tr_mask].copy()
        yh_tr = ds_train_source.y_hard[tr_mask].copy()
        ys_tr = ds_train_source.y_soft[tr_mask].copy()
        drv_tr = ds_train_source.driver_ids[tr_mask].copy()
        trip_tr = ds_train_source.trip_uids[tr_mask].copy()

        # N09: Artificial increase in class imbalance (reduce Drowsy training samples)
        if drowsy_keep_frac < 0.999:
            d_idx = np.where(yh_tr == 1)[0]
            nd_idx = np.where(yh_tr != 1)[0]
            keep_k = max(20, int(round(len(d_idx) * drowsy_keep_frac)))
            d_keep = rng.choice(d_idx, size=keep_k, replace=False)
            sel = np.sort(np.concatenate([nd_idx, d_keep]))
            X_tab_tr, X_seq_tr, yh_tr, ys_tr, drv_tr, trip_tr = (
                X_tab_tr[sel], X_seq_tr[sel], yh_tr[sel], ys_tr[sel], drv_tr[sel], trip_tr[sel]
            )

        # N07: Reduced training set size (stratified by class)
        if train_subsample_frac < 0.999:
            keep_parts = []
            for c in range(3):
                c_idx = np.where(yh_tr == c)[0]
                if len(c_idx) > 0:
                    k = max(10, int(round(len(c_idx) * train_subsample_frac)))
                    keep_parts.append(rng.choice(c_idx, size=min(k, len(c_idx)), replace=False))
            sel = np.sort(np.concatenate(keep_parts))
            X_tab_tr, X_seq_tr, yh_tr, ys_tr, drv_tr, trip_tr = (
                X_tab_tr[sel], X_seq_tr[sel], yh_tr[sel], ys_tr[sel], drv_tr[sel], trip_tr[sel]
            )

        # N08: Inject training label noise ONLY into train fold
        if train_label_noise_rate > 0.0:
            yh_tr, ys_tr, _ = inject_label_noise(yh_tr, ys_tr, train_label_noise_rate, rng)

        model = KMCKinGuard(
            in_seq_channels=X_seq_tr.shape[1],
            use_tcn=use_tcn,
            use_catboost=use_catboost,
            lgbm_mode=lgbm_mode,
            tcn_epochs=tcn_epochs,
            seed=seed + fold_idx * 10,
        )
        model.fit(
            X_tab_tr,
            X_seq_tr,
            yh_tr,
            ys_tr,
            driver_ids=drv_tr,
            trip_uids=trip_tr,
            calibrate_safety=True,
        )
        models.append(model)

        out = model.predict_full(
            ds_test_source.X_tab[te_mask],
            ds_test_source.X_seq[te_mask],
            trip_uids=ds_test_source.trip_uids[te_mask],
            signal_health=ds_test_source.signal_health[te_mask],
            use_hysteresis=use_hysteresis,
            use_hmm=True,
        )
        out_ema = model.predict_full(
            ds_test_source.X_tab[te_mask],
            ds_test_source.X_seq[te_mask],
            trip_uids=ds_test_source.trip_uids[te_mask],
            signal_health=ds_test_source.signal_health[te_mask],
            use_hysteresis=True,
            use_hmm=False,
        )

        oof_probs[te_mask] = out["probs"]
        oof_probs_frame[te_mask] = out["probs_frame"]
        oof_pred[te_mask] = out["pred"]
        oof_pred_raw[te_mask] = out["pred_raw"]
        oof_pred_ema[te_mask] = out_ema["pred"]
        oof_unc[te_mask] = out["uncertainty"]
        oof_ale[te_mask] = out["aleatoric"]
        oof_epi[te_mask] = out["epistemic_js"]
        oof_ood[te_mask] = out["ood_score"]
        oof_is_unc[te_mask] = out["is_uncertain"]
        oof_warn[te_mask] = out["warning_status"]
        if "temporal_attention" in out:
            oof_attn[te_mask] = out["temporal_attention"]
        latencies.append(float(out["ms_per_window"][0]))

    summary = compute_lodo_summary(
        ds_test_source.y_hard,
        oof_pred,
        oof_probs,
        ds_test_source.driver_ids,
        y_soft_true=ds_test_source.y_soft,
    )
    summary["ms_per_window_cpu"] = float(np.mean(latencies))
    summary["uncertain_rate"] = float(np.mean(oof_is_unc))
    summary["raw_frame_metrics"] = compute_classification_metrics(
        ds_test_source.y_hard, oof_pred_raw, oof_probs_frame, ds_test_source.y_soft
    )
    summary["ema_hysteresis_metrics"] = compute_classification_metrics(
        ds_test_source.y_hard, oof_pred_ema, oof_probs_frame, ds_test_source.y_soft
    )
    summary["transition_matrix_mean"] = np.mean([m.transition_matrix_ for m in models], axis=0).tolist()

    preds_dict = {
        "probs": oof_probs,
        "pred": oof_pred,
        "pred_raw": oof_pred_raw,
        "uncertainty": oof_unc,
        "aleatoric": oof_ale,
        "epistemic_js": oof_epi,
        "ood_score": oof_ood,
        "is_uncertain": oof_is_unc,
        "warning_status": oof_warn,
        "temporal_attention": oof_attn,
    }
    return summary, preds_dict, models


def eval_pretrained_lodo_models_on_dataset(
    models: List[KMCKinGuard],
    ds_test: WindowDataset,
    use_hysteresis: bool = True,
) -> Tuple[Dict, Dict[str, np.ndarray]]:
    """
    Evaluate ALREADY-TRAINED LODO models on a perturbed test dataset (N03, N04, N05, N06, N12).
    Guarantees models never saw the perturbation type at test time AND saves massive compute!
    """
    drivers = sorted(np.unique(ds_test.driver_ids).tolist())
    n = len(ds_test.y_hard)
    oof_probs = np.zeros((n, 3), dtype=np.float64)
    oof_pred = np.zeros(n, dtype=np.int64)
    oof_unc = np.zeros(n, dtype=np.float32)
    oof_is_unc = np.zeros(n, dtype=bool)
    latencies = []

    for model, test_drv in zip(models, drivers):
        te_mask = ds_test.driver_ids == test_drv
        out = model.predict_full(
            ds_test.X_tab[te_mask],
            ds_test.X_seq[te_mask],
            trip_uids=ds_test.trip_uids[te_mask],
            signal_health=ds_test.signal_health[te_mask],
            use_hysteresis=use_hysteresis,
        )
        oof_probs[te_mask] = out["probs"]
        oof_pred[te_mask] = out["pred"]
        oof_unc[te_mask] = out["uncertainty"]
        oof_is_unc[te_mask] = out["is_uncertain"]
        latencies.append(float(out["ms_per_window"][0]))

    summary = compute_lodo_summary(
        ds_test.y_hard, oof_pred, oof_probs, ds_test.driver_ids, y_soft_true=ds_test.y_soft
    )
    summary["ms_per_window_cpu"] = float(np.mean(latencies))
    summary["uncertain_rate"] = float(np.mean(oof_is_unc))
    summary["mean_uncertainty"] = float(np.mean(oof_unc))
    return summary, {
        "probs": oof_probs,
        "pred": oof_pred,
        "uncertainty": oof_unc,
        "is_uncertain": oof_is_unc,
    }


def run_fast_baseline_lodo(
    ds_train: WindowDataset,
    ds_test: WindowDataset | None = None,
    mode: str = "hard_ce",
    train_subsample_frac: float = 1.0,
    train_label_noise_rate: float = 0.0,
    drowsy_keep_frac: float = 1.0,
    augment_noise_frac: float = 0.0,
    seed: int = 42,
) -> Dict:
    """Fast standard LGBM baseline under identical LODO scenario conditions for apples-to-apples comparison."""
    if ds_test is None:
        ds_test = ds_train
    drivers = sorted(np.unique(ds_train.driver_ids).tolist())
    n = len(ds_test.y_hard)
    oof_probs = np.zeros((n, 3), dtype=np.float64)
    oof_pred = np.zeros(n, dtype=np.int64)
    rng = np.random.default_rng(seed)

    for fold_idx, test_drv in enumerate(drivers):
        tr_mask = ds_train.driver_ids != test_drv
        te_mask = ds_test.driver_ids == test_drv
        X_tr, yh_tr, ys_tr, drv_tr = (
            ds_train.X_tab[tr_mask].copy(),
            ds_train.y_hard[tr_mask].copy(),
            ds_train.y_soft[tr_mask].copy(),
            ds_train.driver_ids[tr_mask].copy(),
        )
        if drowsy_keep_frac < 0.999:
            d_idx = np.where(yh_tr == 1)[0]
            nd_idx = np.where(yh_tr != 1)[0]
            d_keep = rng.choice(d_idx, size=max(20, int(round(len(d_idx) * drowsy_keep_frac))), replace=False)
            sel = np.sort(np.concatenate([nd_idx, d_keep]))
            X_tr, yh_tr, ys_tr, drv_tr = X_tr[sel], yh_tr[sel], ys_tr[sel], drv_tr[sel]
        if train_subsample_frac < 0.999:
            parts = []
            for c in range(3):
                ci = np.where(yh_tr == c)[0]
                if len(ci) > 0:
                    parts.append(rng.choice(ci, size=min(len(ci), max(10, int(round(len(ci) * train_subsample_frac)))), replace=False))
            sel = np.sort(np.concatenate(parts))
            X_tr, yh_tr, ys_tr, drv_tr = X_tr[sel], yh_tr[sel], ys_tr[sel], drv_tr[sel]
        if train_label_noise_rate > 0.0:
            yh_tr, ys_tr, _ = inject_label_noise(yh_tr, ys_tr, train_label_noise_rate, rng)

        m = SoftRobustLGBM(
            mode=mode,
            augment_noise_frac=augment_noise_frac,
            seed=seed + fold_idx * 10,
        )
        m.fit(X_tr, yh_tr, ys_tr, groups=drv_tr)
        p = m.predict_proba(ds_test.X_tab[te_mask])
        oof_probs[te_mask] = p
        oof_pred[te_mask] = m.predict(ds_test.X_tab[te_mask])

    return compute_lodo_summary(
        ds_test.y_hard, oof_pred, oof_probs, ds_test.driver_ids, y_soft_true=ds_test.y_soft
    )
