"""
Gradient-Boosted Decision Tree Models for KMC DMS-02:
1. SoftRobustLGBM: LightGBM with 4 ablation-ready learning modes:
   - 'hard_ce'     : Standard multi-class log-loss on Hard Labels
   - 'soft_kl'     : Custom Soft-Label KL-Divergence objective
   - 'soft_sce'    : Custom Soft-Label Symmetric Cross-Entropy (SCE) + Entropy Weighting
   - 'soft_sce_cl' : Soft SCE + Out-of-Fold Confident Learning noise filtering (Scenario N08 hero!)
2. RobustCatBoost: CatBoostClassifier with entropy + class-balanced weighting for heterogeneous fusion
"""

from __future__ import annotations
from typing import Optional
import numpy as np
import lightgbm as lgb
from catboost import CatBoostClassifier
from sklearn.model_selection import GroupKFold

from ..labels import (
    softmax_np,
    compute_entropy_weights,
    compute_class_balanced_weights,
    compute_confident_learning_weights,
    make_lgbm_soft_sce_objective,
)


class SoftRobustLGBM:
    def __init__(
        self,
        mode: str = "soft_sce_cl",
        n_estimators: int = 240,
        learning_rate: float = 0.045,
        num_leaves: int = 23,
        max_depth: int = 6,
        min_child_samples: int = 20,
        subsample: float = 0.8,
        colsample_bytree: float = 0.75,
        reg_alpha: float = 0.5,
        reg_lambda: float = 2.0,
        sce_beta: float = 0.25,
        class_balance_power: float = 0.85,
        augment_noise_frac: float = 0.25,
        seed: int = 42,
    ):
        assert mode in ("hard_ce", "soft_kl", "soft_sce", "soft_sce_cl")
        self.mode = mode
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.num_leaves = num_leaves
        self.max_depth = max_depth
        self.min_child_samples = min_child_samples
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.reg_alpha = reg_alpha
        self.reg_lambda = reg_lambda
        self.sce_beta = sce_beta
        self.class_balance_power = class_balance_power
        self.augment_noise_frac = augment_noise_frac
        self.seed = seed
        self.booster: Optional[lgb.Booster] = None
        self.suspected_noise_rate_: float = 0.0
        self.train_priors_: Optional[np.ndarray] = None
        self.oof_probs_train_: Optional[np.ndarray] = None
        self.logit_adj_tau: float = 0.48

    def _compute_class_multipliers(self, y_hard: np.ndarray) -> np.ndarray:
        counts = np.bincount(y_hard, minlength=3).astype(np.float64)
        total = float(len(y_hard))
        inv = total / (3.0 * np.maximum(counts, 1.0))
        m = inv ** self.class_balance_power
        return m / np.mean(m)

    def _augment_robust_features(
        self,
        X: np.ndarray,
        y_hard: np.ndarray,
        y_soft: np.ndarray,
        weights: np.ndarray,
    ):
        """
        Feature-level perturbation & channel-dropout augmentation during training
        so GBDT builds redundant trees resilient to sensor noise/dropout (N03-N06, N12).
        """
        if self.augment_noise_frac <= 0.0:
            return X, y_hard, y_soft, weights
        rng = np.random.default_rng(self.seed + 77)
        n = len(X)
        k = int(round(n * self.augment_noise_frac))
        if k < 10:
            return X, y_hard, y_soft, weights
        idx = rng.choice(n, size=k, replace=False)
        X_aug = X[idx].copy()
        col_std = np.std(X, axis=0) + 1e-6
        # Add mild Gaussian jitter + 10% random feature dropout (zeroing)
        X_aug += rng.normal(0.0, 0.15, size=X_aug.shape) * col_std[None, :]
        drop_mask = rng.random(X_aug.shape) < 0.10
        X_aug[drop_mask] = 0.0
        X_out = np.vstack([X, X_aug])
        yh_out = np.concatenate([y_hard, y_hard[idx]])
        ys_out = np.vstack([y_soft, y_soft[idx]])
        w_out = np.concatenate([weights, weights[idx] * 0.65])
        return X_out, yh_out, ys_out, w_out

    def _train_booster(
        self,
        X: np.ndarray,
        y_hard: np.ndarray,
        y_soft: np.ndarray,
        sample_weights: np.ndarray,
        use_custom_soft: bool,
        sce_beta: float,
        n_rounds: int,
    ) -> lgb.Booster:
        params = {
            "num_class": 3,
            "learning_rate": self.learning_rate,
            "num_leaves": self.num_leaves,
            "max_depth": self.max_depth,
            "min_child_samples": self.min_child_samples,
            "subsample": self.subsample,
            "subsample_freq": 1,
            "colsample_bytree": self.colsample_bytree,
            "reg_alpha": self.reg_alpha,
            "reg_lambda": self.reg_lambda,
            "verbose": -1,
            "n_jobs": -1,
            "seed": self.seed,
            "deterministic": True,
        }

        if use_custom_soft:
            cls_mult = self._compute_class_multipliers(y_hard)
            dtrain = lgb.Dataset(X, label=y_hard, free_raw_data=False)
            fobj = make_lgbm_soft_sce_objective(
                y_soft=y_soft,
                sample_weights=sample_weights,
                class_multipliers=cls_mult,
                sce_beta=sce_beta,
            )
            params["objective"] = fobj
            booster = lgb.train(params, dtrain, num_boost_round=n_rounds)
        else:
            cls_w = compute_class_balanced_weights(y_hard, power=self.class_balance_power)
            dtrain = lgb.Dataset(X, label=y_hard, weight=sample_weights * cls_w, free_raw_data=False)
            params["objective"] = "multiclass"
            booster = lgb.train(params, dtrain, num_boost_round=n_rounds)
        return booster

    def fit(
        self,
        X: np.ndarray,
        y_hard: np.ndarray,
        y_soft: np.ndarray,
        groups: Optional[np.ndarray] = None,
    ) -> "SoftRobustLGBM":
        n = len(X)
        base_w = np.ones(n, dtype=np.float64)
        # Store training class soft-priors for principled Logit Adjustment (Menon et al., ICLR 2021)
        self.train_priors_ = np.clip(y_soft.mean(axis=0), 1e-3, 1.0)
        self.train_priors_ /= self.train_priors_.sum()

        if self.mode == "hard_ce":
            X_tr, yh_tr, ys_tr, w_tr = self._augment_robust_features(X, y_hard, y_soft, base_w)
            self.booster = self._train_booster(
                X_tr, yh_tr, ys_tr, w_tr, use_custom_soft=False, sce_beta=0.0, n_rounds=self.n_estimators
            )
            return self

        if self.mode == "soft_kl":
            X_tr, yh_tr, ys_tr, w_tr = self._augment_robust_features(X, y_hard, y_soft, base_w)
            self.booster = self._train_booster(
                X_tr, yh_tr, ys_tr, w_tr, use_custom_soft=True, sce_beta=0.0, n_rounds=self.n_estimators
            )
            return self

        ent_w = compute_entropy_weights(y_soft, gamma=0.65, floor=0.30)
        if self.mode == "soft_sce":
            X_tr, yh_tr, ys_tr, w_tr = self._augment_robust_features(X, y_hard, y_soft, ent_w)
            self.booster = self._train_booster(
                X_tr, yh_tr, ys_tr, w_tr, use_custom_soft=True, sce_beta=self.sce_beta, n_rounds=self.n_estimators
            )
            return self

        # Mode == 'soft_sce_cl': Stage 1 OOF Confident Learning to identify & down-weight corrupted labels!
        oof_probs = np.zeros((n, 3), dtype=np.float64)
        if groups is not None and len(np.unique(groups)) >= 3:
            n_splits = min(3, len(np.unique(groups)))
            splitter = GroupKFold(n_splits=n_splits).split(X, y_hard, groups)
        else:
            idx_all = np.arange(n)
            folds = np.array_split(idx_all, 3)
            splitter = [
                (np.concatenate([folds[j] for j in range(3) if j != i]), folds[i])
                for i in range(3)
            ]

        for tr_idx, va_idx in splitter:
            b_tmp = self._train_booster(
                X[tr_idx],
                y_hard[tr_idx],
                y_soft[tr_idx],
                ent_w[tr_idx],
                use_custom_soft=True,
                sce_beta=self.sce_beta,
                n_rounds=max(70, self.n_estimators // 3),
            )
            raw_va = b_tmp.predict(X[va_idx], raw_score=True)
            oof_probs[va_idx] = softmax_np(raw_va)

        self.oof_probs_train_ = oof_probs.copy()
        cl_w, suspected = compute_confident_learning_weights(y_hard, oof_probs, y_soft=y_soft, min_weight=0.12)
        self.suspected_noise_rate_ = float(np.mean(suspected))

        # Soft-target refinement for suspected corrupted samples (gently pull toward OOF consensus)
        y_soft_refined = y_soft.copy()
        if suspected.any():
            y_soft_refined[suspected] = 0.55 * y_soft[suspected] + 0.45 * oof_probs[suspected]
            y_soft_refined /= y_soft_refined.sum(axis=1, keepdims=True)

        X_tr, yh_tr, ys_tr, w_tr = self._augment_robust_features(X, y_hard, y_soft_refined, cl_w)
        self.booster = self._train_booster(
            X_tr, yh_tr, ys_tr, w_tr, use_custom_soft=True, sce_beta=self.sce_beta, n_rounds=self.n_estimators
        )
        return self

    def predict_logits(self, X: np.ndarray) -> np.ndarray:
        assert self.booster is not None
        return self.booster.predict(X, raw_score=True)

    def predict_proba(self, X: np.ndarray, apply_logit_adj: bool = False) -> np.ndarray:
        assert self.booster is not None
        if self.mode == "hard_ce":
            return self.booster.predict(X)
        logits = self.booster.predict(X, raw_score=True)
        if apply_logit_adj and self.train_priors_ is not None:
            logits = logits - self.logit_adj_tau * np.log(self.train_priors_)[None, :]
        return softmax_np(logits)

    def predict(self, X: np.ndarray) -> np.ndarray:
        # Use principled prior-adjusted decoding for Soft-Label modes (long-tail 9.4% Drowsy class)
        use_adj = self.mode != "hard_ce"
        return np.argmax(self.predict_proba(X, apply_logit_adj=use_adj), axis=1)


class RobustCatBoost:
    """Heterogeneous GBDT companion (Oblivious Trees) for ensemble diversity & epistemic uncertainty."""

    def __init__(
        self,
        iterations: int = 180,
        depth: int = 5,
        learning_rate: float = 0.065,
        class_balance_power: float = 0.85,
        seed: int = 42,
    ):
        self.iterations = iterations
        self.depth = depth
        self.learning_rate = learning_rate
        self.class_balance_power = class_balance_power
        self.seed = seed
        self.model: Optional[CatBoostClassifier] = None

    def fit(
        self,
        X: np.ndarray,
        y_hard: np.ndarray,
        y_soft: np.ndarray,
        sample_weights: Optional[np.ndarray] = None,
    ) -> "RobustCatBoost":
        ent_w = compute_entropy_weights(y_soft, gamma=0.65, floor=0.30)
        cls_w = compute_class_balanced_weights(y_hard, power=self.class_balance_power)
        w = ent_w * cls_w if sample_weights is None else sample_weights * cls_w

        # Add 20% mild noisy/dropout copy for sensor robustness
        rng = np.random.default_rng(self.seed + 31)
        k = max(10, int(0.20 * len(X)))
        idx = rng.choice(len(X), size=k, replace=False)
        X_aug = X[idx].copy()
        col_std = np.std(X, axis=0) + 1e-6
        X_aug += rng.normal(0.0, 0.15, size=X_aug.shape) * col_std[None, :]
        X_aug[rng.random(X_aug.shape) < 0.10] = 0.0

        X_tr = np.vstack([X, X_aug])
        y_tr = np.concatenate([y_hard, y_hard[idx]])
        w_tr = np.concatenate([w, w[idx] * 0.65])

        self.model = CatBoostClassifier(
            iterations=self.iterations,
            depth=self.depth,
            learning_rate=self.learning_rate,
            l2_leaf_reg=5.0,
            loss_function="MultiClass",
            random_seed=self.seed,
            verbose=0,
            thread_count=-1,
        )
        self.model.fit(X_tr, y_tr, sample_weight=w_tr)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        assert self.model is not None
        return self.model.predict_proba(X)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.argmax(self.predict_proba(X), axis=1)
