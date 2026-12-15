"""
KMC-KinGuard v2: Unified 4-Branch Dual-View Hybrid Fusion System for DMS-02.

Combines 4 complementary branches + 4 architectural innovations:
- Branch 1 (40%): SoftRobustLGBM(soft_sce) on Top-K LODO Driver-Invariant Features
                  (prunes vehicle-spurious features via S_inv = F_beh / (1 + F_drv)^0.85!)
- Branch 2 (15%): SoftRobustLGBM(soft_sce_cl) on ALL features (Out-of-Fold Confident Learning
                  for N08 label-noise immunity + complete TreeSHAP signal attribution!)
- Branch 3 (20%): RobustCatBoost on Driver-Invariant Features (Oblivious trees for shift resilience)
- Branch 4 (25%): Causal Conv-GRU + Squeeze-Excitation + Temporal Attention + Deep CORAL (ONNX 104 KB)
- Adaptive Sensor-Health-Aware Fusion (shifts blend gracefully when sensor faults occur)
- Temperature Scaling + 4-Branch Dual Uncertainty (Aleatoric + Epistemic JSD + Mahalanobis OOD + Health)
- Strictly Causal Forward-Algorithm HMM Temporal Filter + Schmitt Hysteresis HMI State Machine
"""

from __future__ import annotations
import time
from pathlib import Path
from typing import Dict, Optional, Tuple
import joblib
import numpy as np
from sklearn.feature_selection import f_classif

from .gbdt_models import SoftRobustLGBM, RobustCatBoost
from .deep_models import SequenceModelTrainer
from ..uncertainty import (
    TemperatureScaler,
    MahalanobisOODScorer,
    decompose_uncertainty,
    estimate_markov_transition_matrix,
    apply_temporal_hysteresis_hmi,
)


def select_driver_invariant_features(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    drv_tr: np.ndarray,
    top_k: int = 100,
    drv_penalty_alpha: float = 0.85,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    LODO Domain-Invariance Feature Selection (Innovation #11).
    Strictly computed on training drivers ONLY (zero test leakage!):
      S_inv(f) = F_behavior(f) / (1 + F_driver(f))^alpha
    Penalizes features that strongly identify which vehicle/driver generated the signal,
    retaining universal kinematic signatures of Normal / Drowsy / Aggressive driving.
    """
    n_feat = X_tr.shape[1]
    if n_feat <= top_k or len(np.unique(drv_tr)) < 2:
        return np.arange(n_feat, dtype=np.int64), np.ones(n_feat, dtype=np.float64)

    with np.errstate(divide="ignore", invalid="ignore"):
        f_beh, _ = f_classif(X_tr, y_tr)
        f_beh = np.nan_to_num(f_beh, nan=0.0, posinf=0.0, neginf=0.0)
        uniq = sorted(np.unique(drv_tr).tolist())
        d_int = np.array([uniq.index(d) for d in drv_tr])
        f_drv, _ = f_classif(X_tr, d_int)
        f_drv = np.nan_to_num(f_drv, nan=0.0, posinf=0.0, neginf=0.0)

    score = f_beh / ((1.0 + f_drv) ** drv_penalty_alpha)
    k = min(top_k, n_feat)
    cols = np.sort(np.argsort(score)[::-1][:k]).astype(np.int64)
    return cols, score


class KMCKinGuard:
    def __init__(
        self,
        in_seq_channels: int,
        fusion_weights: Tuple[float, float, float, float] = (0.40, 0.15, 0.20, 0.25),
        use_tcn: bool = True,
        use_catboost: bool = True,
        lgbm_mode: str = "soft_sce_cl",
        tcn_epochs: int = 16,
        inv_top_k: int = 100,
        inv_alpha: float = 0.85,
        hmm_prior_tau: float = 0.22,
        seed: int = 42,
    ):
        self.in_seq_channels = in_seq_channels
        self.fusion_weights = fusion_weights
        self.use_tcn = use_tcn
        self.use_catboost = use_catboost
        self.lgbm_mode = lgbm_mode
        self.tcn_epochs = tcn_epochs
        self.inv_top_k = inv_top_k
        self.inv_alpha = inv_alpha
        self.hmm_prior_tau = hmm_prior_tau
        self.seed = seed

        # Branch 1: Driver-Invariant Soft-SCE LGBM (top-K domain-invariant features)
        self.lgbm_inv = SoftRobustLGBM(mode="soft_sce", augment_noise_frac=0.25, seed=seed)
        # Branch 2: Full-Feature Soft-SCE + Confident Learning LGBM (N08 noise hero + full TreeSHAP)
        self.lgbm = SoftRobustLGBM(mode=lgbm_mode, augment_noise_frac=0.25, seed=seed + 100)
        # Branch 3: Driver-Invariant CatBoost
        self.catboost = RobustCatBoost(iterations=200, seed=seed + 1) if use_catboost else None
        # Branch 4: Causal Conv-GRU + SE + Temporal Attention + Deep CORAL
        self.tcn = (
            SequenceModelTrainer(
                arch="tcn",
                in_channels=in_seq_channels,
                epochs=tcn_epochs,
                sce_beta=0.25,
                coral_weight=0.22,
                use_soft_labels=True,
                use_augmentation=True,
                seed=seed + 2,
            )
            if use_tcn
            else None
        )

        self.inv_cols_lgb_: Optional[np.ndarray] = None
        self.inv_cols_cb_: Optional[np.ndarray] = None
        self.inv_scores_: Optional[np.ndarray] = None
        self.calibrator = TemperatureScaler()
        self.ood_scorer = MahalanobisOODScorer(n_components=16)
        self.transition_matrix_: Optional[np.ndarray] = None
        self.class_priors_: Optional[np.ndarray] = None
        self.class_multipliers = np.array([1.0, 1.0, 1.0], dtype=np.float64)
        self.uncertain_thresh: float = 0.45

    def _fuse_probabilities(
        self,
        p_lgb_inv: np.ndarray,
        p_lgb_full: np.ndarray,
        p_cb: Optional[np.ndarray],
        p_tcn: Optional[np.ndarray],
        signal_health: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Adaptive Sensor-Health-Aware 4-Branch Fusion (Innovation #8).
        Shifts blend gently toward dropout-trained TCN & InvFeat branches during sensor outages.
        """
        w1, w2, w3, w4 = self.fusion_weights
        if p_cb is None:
            w3 = 0.0
        if p_tcn is None:
            w4 = 0.0
        tot = w1 + w2 + w3 + w4
        w1, w2, w3, w4 = w1 / tot, w2 / tot, w3 / tot, w4 / tot

        if signal_health is not None and p_tcn is not None:
            degraded = np.clip(1.0 - signal_health, 0.0, 1.0)[:, None]
            dw = 0.14 * degraded
            eff_w1 = np.maximum(0.20, w1 - 0.35 * dw)
            eff_w2 = np.maximum(0.05, w2 - 0.45 * dw)
            eff_w3 = np.maximum(0.0, w3 - 0.20 * dw) if p_cb is not None else 0.0
            eff_w4 = 1.0 - eff_w1 - eff_w2 - eff_w3
            fused = eff_w1 * p_lgb_inv + eff_w2 * p_lgb_full + eff_w4 * p_tcn
            if p_cb is not None:
                fused = fused + eff_w3 * p_cb
        else:
            fused = w1 * p_lgb_inv + w2 * p_lgb_full
            if p_cb is not None:
                fused = fused + w3 * p_cb
            if p_tcn is not None:
                fused = fused + w4 * p_tcn

        return fused / np.maximum(fused.sum(axis=1, keepdims=True), 1e-9)

    def fit(
        self,
        X_tab: np.ndarray,
        X_seq: np.ndarray,
        y_hard: np.ndarray,
        y_soft: np.ndarray,
        driver_ids: np.ndarray,
        trip_uids: Optional[np.ndarray] = None,
        signal_health: Optional[np.ndarray] = None,
        calibrate_safety: bool = True,
    ) -> "KMCKinGuard":
        # 0. Learn strictly causal Markov transition matrix & priors on TRAINING drivers only
        self.class_priors_ = np.bincount(y_hard, minlength=3).astype(np.float64)
        self.class_priors_ = np.clip(self.class_priors_ / np.maximum(self.class_priors_.sum(), 1.0), 1e-3, 1.0)
        if trip_uids is not None:
            self.transition_matrix_ = estimate_markov_transition_matrix(y_hard, trip_uids, stickiness_boost=0.28)
        else:
            # Default persistent driving Markov matrix if trip_uids unavailable
            self.transition_matrix_ = np.array(
                [[0.94, 0.03, 0.03], [0.06, 0.92, 0.02], [0.06, 0.01, 0.93]], dtype=np.float64
            )

        # 1. LODO Domain-Invariance Feature Selection strictly on training drivers
        self.inv_cols_lgb_, self.inv_scores_ = select_driver_invariant_features(
            X_tab, y_hard, driver_ids, top_k=self.inv_top_k, drv_penalty_alpha=self.inv_alpha
        )
        cb_k = min(X_tab.shape[1], max(self.inv_top_k + 50, int(0.45 * X_tab.shape[1])))
        self.inv_cols_cb_, _ = select_driver_invariant_features(
            X_tab, y_hard, driver_ids, top_k=cb_k, drv_penalty_alpha=max(0.55, self.inv_alpha - 0.15)
        )

        # 2. Fit Mahalanobis OOD Scorer on training invariant features
        self.ood_scorer.fit(X_tab[:, self.inv_cols_lgb_])

        # 3. Fit Branch 1: Driver-Invariant Soft-SCE LightGBM
        self.lgbm_inv.fit(X_tab[:, self.inv_cols_lgb_], y_hard, y_soft, groups=driver_ids)

        # 4. Fit Branch 2: Full-Feature Confident-Learning Soft-SCE LightGBM
        self.lgbm.fit(X_tab, y_hard, y_soft, groups=driver_ids)

        # 5. Fit Branch 3: Driver-Invariant CatBoost
        if self.catboost is not None:
            self.catboost.fit(X_tab[:, self.inv_cols_cb_], y_hard, y_soft)

        # 6. Fit Branch 4: Causal Conv-GRU + SE + Attention + Deep CORAL
        if self.tcn is not None:
            self.tcn.fit(X_seq, y_hard, y_soft, driver_ids=driver_ids)

        # 7. Calibrate Temperature & Uncertainty Threshold strictly on training OOF predictions
        if calibrate_safety and self.lgbm.oof_probs_train_ is not None:
            p_oof = self.lgbm.oof_probs_train_.copy()
            if self.lgbm.train_priors_ is not None:
                logits_oof = np.log(np.clip(p_oof, 1e-7, 1.0)) - self.lgbm.logit_adj_tau * np.log(self.lgbm.train_priors_)[None, :]
                z = logits_oof - logits_oof.max(axis=1, keepdims=True)
                p_oof = np.exp(z) / np.exp(z).sum(axis=1, keepdims=True)
            self.calibrator.fit(p_oof, y_hard)
            p_oof_cal = self.calibrator.transform(p_oof)
            ent_oof = -np.sum(p_oof_cal * np.log(np.clip(p_oof_cal, 1e-12, 1.0)), axis=1) / np.log(3.0)
            self.uncertain_thresh = float(np.clip(0.55 * np.percentile(ent_oof, 85) + 0.08, 0.36, 0.54))
        return self

    def predict_full(
        self,
        X_tab: np.ndarray,
        X_seq: np.ndarray,
        trip_uids: Optional[np.ndarray] = None,
        signal_health: Optional[np.ndarray] = None,
        use_hysteresis: bool = True,
        use_hmm: bool = True,
    ) -> Dict[str, np.ndarray]:
        """Full inference returning probabilities, 4-branch outputs, dual uncertainty, HMM+HMI states, and timing."""
        t0 = time.perf_counter()

        X_inv_lgb = X_tab[:, self.inv_cols_lgb_] if self.inv_cols_lgb_ is not None else X_tab
        X_inv_cb = X_tab[:, self.inv_cols_cb_] if self.inv_cols_cb_ is not None else X_tab

        p_lgb_inv = self.lgbm_inv.predict_proba(X_inv_lgb, apply_logit_adj=True)
        p_lgb_full = self.lgbm.predict_proba(X_tab, apply_logit_adj=(self.lgbm.mode != "hard_ce"))
        branches = [p_lgb_inv, p_lgb_full]

        p_cb = self.catboost.predict_proba(X_inv_cb) if self.catboost is not None else None
        if p_cb is not None:
            branches.append(p_cb)

        attn_weights = None
        if self.tcn is not None:
            p_tcn, attn_weights = self.tcn.predict_with_temporal_attention(X_seq)
            branches.append(p_tcn)
        else:
            p_tcn = None

        fused_raw = self._fuse_probabilities(p_lgb_inv, p_lgb_full, p_cb, p_tcn, signal_health=signal_health)
        fused_cal = self.calibrator.transform(fused_raw)

        ood = self.ood_scorer.score(X_inv_lgb)
        unc = decompose_uncertainty(branches, fused_cal, ood_score=ood, signal_health=signal_health)

        pred_raw = np.argmax(fused_cal, axis=1)

        t_total_ms = (time.perf_counter() - t0) * 1000.0
        ms_per_window = t_total_ms / max(1, len(X_tab))

        res = {
            "probs_frame": fused_cal,
            "probs_lgbm_inv": p_lgb_inv,
            "probs_lgbm": p_lgb_full,
            "probs_cb": p_cb if p_cb is not None else p_lgb_inv,
            "probs_tcn": p_tcn if p_tcn is not None else p_lgb_inv,
            "pred_raw": pred_raw,
            "aleatoric": unc["aleatoric"],
            "epistemic_js": unc["epistemic_js"],
            "ood_score": unc["ood_score"],
            "uncertainty": unc["total_uncertainty"],
            "ms_per_window": np.array([ms_per_window], dtype=np.float64),
        }
        if attn_weights is not None:
            res["temporal_attention"] = attn_weights

        if use_hysteresis and trip_uids is not None:
            hmi = apply_temporal_hysteresis_hmi(
                fused_cal,
                unc["total_uncertainty"],
                trip_uids=trip_uids,
                class_multipliers=self.class_multipliers,
                transition_matrix=self.transition_matrix_ if use_hmm else None,
                class_priors=self.class_priors_ if use_hmm else None,
                hmm_prior_tau=self.hmm_prior_tau,
                uncertain_thresh=self.uncertain_thresh,
            )
            res["probs"] = hmi["smooth_probs"]
            res["pred"] = hmi["hmi_pred"]
            res["smooth_probs"] = hmi["smooth_probs"]
            res["is_uncertain"] = hmi["is_uncertain"]
            res["warning_status"] = hmi["warning_status"]
        else:
            res["probs"] = fused_cal
            res["pred"] = pred_raw
            res["smooth_probs"] = fused_cal
            res["is_uncertain"] = unc["total_uncertainty"] >= self.uncertain_thresh
            names = np.array(["Normal", "CRITICAL WARNING (Drowsy)", "Warning (Aggressive)"], dtype=object)
            res["warning_status"] = np.where(res["is_uncertain"], "Uncertain (Low Confidence)", names[pred_raw])

        return res

    def save(self, path: Path) -> float:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path, compress=3)
        return float(path.stat().st_size / (1024.0 * 1024.0))

    @staticmethod
    def load(path: Path) -> "KMCKinGuard":
        return joblib.load(path)
