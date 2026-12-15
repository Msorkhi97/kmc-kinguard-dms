"""
Baseline Models for KMC DMS-02 Benchmarking:
1. RuleBasedHeuristicBaseline (non-AI lower bound proving fixed thresholds fail across drivers)
2. LogisticBaseline (linear ML baseline on scaled tabular features)
3. RandomForestBaseline (classical ensemble baseline on Hard Labels)
"""

from __future__ import annotations
from typing import List
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import RobustScaler
from sklearn.pipeline import Pipeline

from ..labels import softmax_np


class RuleBasedHeuristicBaseline:
    """
    Fixed kinematic threshold heuristic (strictly as Lower-Bound Baseline per Section 2-3-8).
    Uses quantile thresholds learned on train speed/acceleration variability to produce class scores.
    """

    def __init__(self, feature_names: List[str]):
        self.feature_names = feature_names
        self.idx_spd_std = self._find_idx(["spd_std", "spd_cv"])
        self.idx_acc_rms = self._find_idx(["planar_acc_p95", "acc_y_kf_rms", "acc_x_kf_rms", "spd_acc_rms"])
        self.idx_yaw_ent = self._find_idx(["yaw_rate_perm_ent", "course_std", "spd_perm_ent"])
        self.th_agg = 0.0
        self.th_drowsy_low = 0.0
        self.th_drowsy_ent = 0.0

    def _find_idx(self, suffixes: List[str]) -> int:
        for suf in suffixes:
            for i, name in enumerate(self.feature_names):
                if name.endswith(suf):
                    return i
        return 0

    def fit(self, X: np.ndarray, y_hard: np.ndarray) -> "RuleBasedHeuristicBaseline":
        acc = X[:, self.idx_acc_rms]
        spd_s = X[:, self.idx_spd_std]
        ent = X[:, self.idx_yaw_ent]
        self.th_agg = float(np.percentile(acc, 82))
        self.th_drowsy_low = float(np.percentile(spd_s, 35))
        self.th_drowsy_ent = float(np.percentile(ent, 60))
        self.acc_scale = float(np.std(acc) + 1e-6)
        self.ent_scale = float(np.std(ent) + 1e-6)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        acc = X[:, self.idx_acc_rms]
        spd_s = X[:, self.idx_spd_std]
        ent = X[:, self.idx_yaw_ent]
        score_agg = (acc - self.th_agg) / self.acc_scale
        score_drowsy = ((self.th_drowsy_low - spd_s) / (np.std(spd_s) + 1e-6)) * 0.5 + (
            (ent - self.th_drowsy_ent) / self.ent_scale
        ) * 0.5 - 0.8 * np.maximum(score_agg, 0.0)
        score_norm = 0.8 - 0.5 * np.abs(score_agg) - 0.5 * np.maximum(score_drowsy, 0.0)
        logits = np.stack([score_norm, score_drowsy, score_agg], axis=1)
        return softmax_np(logits)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.argmax(self.predict_proba(X), axis=1)


class LogisticBaseline:
    def __init__(self, seed: int = 42, class_weight: str | None = "balanced"):
        self.pipe = Pipeline([
            ("scaler", RobustScaler()),
            ("clf", LogisticRegression(
                max_iter=1500,
                C=0.5,
                class_weight=class_weight,
                random_state=seed,
            )),
        ])

    def fit(self, X: np.ndarray, y_hard: np.ndarray) -> "LogisticBaseline":
        self.pipe.fit(X, y_hard)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.pipe.predict_proba(X)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.argmax(self.predict_proba(X), axis=1)


class RandomForestBaseline:
    def __init__(self, seed: int = 42, n_estimators: int = 200):
        self.clf = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=12,
            min_samples_leaf=5,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=seed,
        )

    def fit(self, X: np.ndarray, y_hard: np.ndarray) -> "RandomForestBaseline":
        self.clf.fit(X, y_hard)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.clf.predict_proba(X)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.argmax(self.predict_proba(X), axis=1)
