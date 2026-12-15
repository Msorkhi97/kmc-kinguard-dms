"""
KMC DMS-02 Uncertainty Quantification, Calibration, Selective Prediction & Automotive Hysteresis HMI.

Implements:
1. Temperature Scaling (post-hoc probability calibration on OOF predictions)
2. Dual Uncertainty Decomposition:
   - Aleatoric Uncertainty (predictive Shannon entropy)
   - Epistemic Uncertainty (Jensen-Shannon divergence across heterogeneous branches + Mahalanobis OOD score)
   - Sensor-Health Penalty (boosts uncertainty automatically when speed/accel sensors drop out)
3. Cost-Sensitive Safety Decision Rule (maximizes Drowsy Recall while bounding FAR)
4. Safety-Aware Temporal Hysteresis HMI State Machine (prevents flickering alerts in real vehicles)
"""

from __future__ import annotations
from typing import Dict, List, Optional, Tuple
import numpy as np
from scipy.optimize import minimize
from sklearn.decomposition import PCA
from sklearn.preprocessing import RobustScaler

from .labels import softmax_np


class TemperatureScaler:
    """Fits scalar temperature T > 0 on OOF probabilities to minimize negative log-likelihood."""

    def __init__(self):
        self.temperature: float = 1.0

    def fit(self, probs: np.ndarray, y_true: np.ndarray) -> "TemperatureScaler":
        logits = np.log(np.clip(probs, 1e-7, 1.0))

        def nll(log_t: np.ndarray) -> float:
            t = float(np.exp(log_t[0]))
            p = softmax_np(logits / t)
            return float(-np.mean(np.log(np.clip(p[np.arange(len(y_true)), y_true], 1e-9, 1.0))))

        res = minimize(nll, x0=np.array([0.0]), bounds=[(-1.2, 1.8)], method="L-BFGS-B")
        self.temperature = float(np.exp(res.x[0]))
        return self

    def transform(self, probs: np.ndarray) -> np.ndarray:
        logits = np.log(np.clip(probs, 1e-7, 1.0))
        return softmax_np(logits / self.temperature)


class MahalanobisOODScorer:
    """Lightweight PCA-regularized Mahalanobis distance in tabular feature space for Epistemic OOD detection."""

    def __init__(self, n_components: int = 16):
        self.n_components = n_components
        self.scaler = RobustScaler()
        self.pca: Optional[PCA] = None
        self.mean_: Optional[np.ndarray] = None
        self.inv_cov_: Optional[np.ndarray] = None
        self.p95_train_: float = 1.0

    def fit(self, X: np.ndarray) -> "MahalanobisOODScorer":
        Xs = np.clip(self.scaler.fit_transform(X), -10.0, 10.0)
        k = min(self.n_components, Xs.shape[1], max(2, Xs.shape[0] // 20))
        self.pca = PCA(n_components=k, random_state=42)
        Z = self.pca.fit_transform(Xs)
        self.mean_ = np.mean(Z, axis=0)
        cov = np.cov(Z, rowvar=False) + 0.1 * np.eye(k)
        self.inv_cov_ = np.linalg.pinv(cov)
        d_tr = self._raw_dist(Z)
        self.p95_train_ = float(np.percentile(d_tr, 95)) + 1e-6
        return self

    def _raw_dist(self, Z: np.ndarray) -> np.ndarray:
        diff = Z - self.mean_
        return np.sqrt(np.maximum(np.sum((diff @ self.inv_cov_) * diff, axis=1), 0.0))

    def score(self, X: np.ndarray) -> np.ndarray:
        """Returns normalized OOD score in [0, 1]. Values > 0.5 indicate out-of-distribution."""
        assert self.pca is not None
        Xs = np.clip(self.scaler.transform(X), -10.0, 10.0)
        Z = self.pca.transform(Xs)
        d = self._raw_dist(Z)
        # Smooth sigmoid around 95th percentile of training distribution
        ratio = d / self.p95_train_
        return (1.0 / (1.0 + np.exp(-2.5 * (ratio - 1.25)))).astype(np.float32)


def decompose_uncertainty(
    branch_probs: List[np.ndarray],
    fused_prob: np.ndarray,
    ood_score: Optional[np.ndarray] = None,
    signal_health: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    """
    Decomposes prediction uncertainty into:
    - aleatoric: normalized Shannon entropy of fused_prob in [0, 1]
    - epistemic_js: Jensen-Shannon divergence across heterogeneous branches in [0, 1]
    - ood_score: Mahalanobis OOD score in [0, 1]
    - total_uncertainty: calibrated composite uncertainty in [0, 1]
    """
    eps = 1e-12
    aleatoric = -np.sum(fused_prob * np.log(np.clip(fused_prob, eps, 1.0)), axis=1) / np.log(3.0)
    aleatoric = np.clip(aleatoric, 0.0, 1.0)

    if len(branch_probs) >= 2:
        stack = np.stack(branch_probs, axis=0)  # (M, N, 3)
        mean_p = np.mean(stack, axis=0)
        h_mean = -np.sum(mean_p * np.log(np.clip(mean_p, eps, 1.0)), axis=1)
        h_ind = np.mean(-np.sum(stack * np.log(np.clip(stack, eps, 1.0)), axis=2), axis=0)
        epistemic_js = np.clip((h_mean - h_ind) / np.log(3.0), 0.0, 1.0)
    else:
        epistemic_js = np.zeros_like(aleatoric)

    ood = ood_score if ood_score is not None else np.zeros_like(aleatoric)
    health_pen = (1.0 - signal_health) if signal_health is not None else np.zeros_like(aleatoric)

    # Composite uncertainty: emphasizes predictive entropy + model disagreement + OOD + sensor fault
    total = np.clip(
        0.55 * aleatoric + 0.25 * np.sqrt(np.clip(epistemic_js, 0.0, 1.0)) + 0.12 * ood + 0.08 * health_pen,
        0.0,
        1.0,
    )
    return {
        "aleatoric": aleatoric.astype(np.float32),
        "epistemic_js": epistemic_js.astype(np.float32),
        "ood_score": ood.astype(np.float32),
        "total_uncertainty": total.astype(np.float32),
    }


def optimize_safety_class_multipliers(
    oof_probs: np.ndarray,
    y_true: np.ndarray,
    max_drowsy_far: float = 0.09,
) -> np.ndarray:
    """
    Finds mild safety-oriented probability multipliers [1.0, m_drowsy, m_agg] strictly on multi-driver
    training OOF predictions to maximize (0.78 * Macro_F1 + 0.22 * Drowsy_Recall - 0.40 * FAR)
    while strictly capping Drowsy FAR <= max_drowsy_far (preventing over-triggering!).
    """
    from sklearn.metrics import f1_score, recall_score

    best_score = -1.0
    best_mult = np.array([1.0, 1.15, 1.0], dtype=np.float64)
    non_drowsy = y_true != 1

    for md in np.linspace(0.95, 1.55, 25):
        for ma in np.linspace(0.90, 1.25, 15):
            mult = np.array([1.0, md, ma], dtype=np.float64)
            pred = np.argmax(oof_probs * mult[None, :], axis=1)
            far = float(np.mean(pred[non_drowsy] == 1)) if non_drowsy.any() else 0.0
            if far > max_drowsy_far:
                continue
            mf1 = float(f1_score(y_true, pred, average="macro", zero_division=0))
            rec_d = float(recall_score(y_true, pred, labels=[0, 1, 2], average=None, zero_division=0)[1])
            score = 0.78 * mf1 + 0.22 * rec_d - 0.40 * far
            if score > best_score:
                best_score = score
                best_mult = mult
    return best_mult


def estimate_markov_transition_matrix(
    y_hard: np.ndarray,
    trip_uids: np.ndarray,
    stickiness_boost: float = 0.28,
) -> np.ndarray:
    """
    Strictly estimate the 3x3 driving-state Markov transition matrix A_ij = P(y_t=j | y_{t-1}=i)
    ONLY on training trips (zero test leakage). Applies Laplace smoothing + mild persistence boost.
    """
    C = np.ones((3, 3), dtype=np.float64)
    for i in range(1, len(y_hard)):
        if trip_uids[i] == trip_uids[i - 1]:
            C[int(y_hard[i - 1]), int(y_hard[i])] += 1.0
    A = C / C.sum(axis=1, keepdims=True)
    if stickiness_boost > 0.0:
        A = (1.0 - stickiness_boost) * A + stickiness_boost * np.eye(3)
        A /= A.sum(axis=1, keepdims=True)
    return A


def causal_forward_hmm_filter(
    probs: np.ndarray,
    trip_uids: np.ndarray,
    transition_matrix: np.ndarray,
    class_priors: np.ndarray,
    prior_tau: float = 0.22,
) -> np.ndarray:
    """
    Strictly Causal Forward-Algorithm HMM Posterior Filter (Innovation #12).
    Operates strictly forward in time (t = 0..T-1) resetting at every trip boundary:
      pred_t(j) = sum_i alpha_{t-1}(i) * A[i, j]
      lik_t(j)  propto probs[t, j] / (class_priors[j] ** prior_tau)
      alpha_t(j) propto pred_t(j) * lik_t(j)
    Eliminates impossible rapid transitions (e.g. Drowsy <-> Aggressive flicker) without any future leakage!
    """
    n = len(probs)
    filtered = np.zeros_like(probs, dtype=np.float64)
    lik = np.clip(probs, 1e-6, 1.0) / (np.clip(class_priors, 1e-4, 1.0)[None, :] ** prior_tau)
    lik /= np.maximum(lik.sum(axis=1, keepdims=True), 1e-12)

    prev_trip = -999
    alpha = class_priors.copy()
    for t in range(n):
        if trip_uids[t] != prev_trip:
            prev_trip = int(trip_uids[t])
            alpha = lik[t].copy()
        else:
            pred = alpha @ transition_matrix
            alpha = pred * lik[t]
            s = alpha.sum()
            alpha = alpha / s if s > 1e-12 else lik[t].copy()
        filtered[t] = alpha
    return filtered


def apply_temporal_hysteresis_hmi(
    probs: np.ndarray,
    uncertainty: np.ndarray,
    trip_uids: np.ndarray,
    class_multipliers: Optional[np.ndarray] = None,
    transition_matrix: Optional[np.ndarray] = None,
    class_priors: Optional[np.ndarray] = None,
    hmm_prior_tau: float = 0.22,
    ema_alpha: float = 0.35,
    uncertain_thresh: float = 0.48,
    drowsy_enter: float = 0.48,
    drowsy_exit: float = 0.36,
    min_persist_steps: int = 2,
) -> Dict[str, np.ndarray]:
    """
    Automotive Safety-Aware Temporal Decoder & Hysteresis HMI State Machine (v2).
    - If `transition_matrix` and `class_priors` are provided, uses Strictly Causal Forward-HMM Filtering!
    - Otherwise falls back to Causal EMA smoothing (for v1 vs v2 ablation comparison).
    - Applies Schmitt-trigger hysteresis (enter > exit) for clean, flicker-free cockpit alerts.
    """
    n = len(probs)
    if transition_matrix is not None and class_priors is not None:
        smooth_probs = causal_forward_hmm_filter(
            probs, trip_uids, transition_matrix, class_priors, prior_tau=hmm_prior_tau
        )
    else:
        mult = np.ones(3) if class_multipliers is None else class_multipliers
        adj_probs = probs * mult[None, :]
        adj_probs = adj_probs / np.maximum(adj_probs.sum(axis=1, keepdims=True), 1e-9)
        smooth_probs = np.zeros_like(adj_probs)
        prev_trip = -999
        ema_p = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        for i in range(n):
            if trip_uids[i] != prev_trip:
                prev_trip = int(trip_uids[i])
                ema_p = adj_probs[i].copy()
            else:
                ema_p = ema_alpha * adj_probs[i] + (1.0 - ema_alpha) * ema_p
            smooth_probs[i] = ema_p

    hmi_pred = np.zeros(n, dtype=np.int64)
    is_uncertain = np.zeros(n, dtype=bool)
    warning_status: List[str] = [""] * n

    prev_trip = -999
    drowsy_active = False
    drowsy_streak = 0

    for i in range(n):
        if trip_uids[i] != prev_trip:
            prev_trip = int(trip_uids[i])
            drowsy_active = False
            drowsy_streak = 0

        p_norm, p_drowsy, p_agg = float(smooth_probs[i, 0]), float(smooth_probs[i, 1]), float(smooth_probs[i, 2])
        unc = float(uncertainty[i])
        top_c = int(np.argmax(smooth_probs[i]))

        if top_c == 1 and p_drowsy >= drowsy_enter:
            drowsy_streak += 1
            if drowsy_streak >= min_persist_steps:
                drowsy_active = True
        elif p_drowsy < drowsy_exit or top_c == 2:
            drowsy_streak = 0
            drowsy_active = False

        if unc >= uncertain_thresh and not drowsy_active:
            is_uncertain[i] = True
            hmi_pred[i] = top_c
            warning_status[i] = "Uncertain (Low Confidence)"
        elif drowsy_active:
            hmi_pred[i] = 1
            warning_status[i] = "CRITICAL WARNING (Drowsy)"
        elif top_c == 1:
            hmi_pred[i] = 1
            warning_status[i] = "Pre-Warning (Drowsy)"
        elif top_c == 2:
            hmi_pred[i] = 2
            warning_status[i] = "Warning (Aggressive)"
        else:
            hmi_pred[i] = 0
            warning_status[i] = "Normal"

    return {
        "smooth_probs": smooth_probs,
        "hmi_pred": hmi_pred,
        "is_uncertain": is_uncertain,
        "warning_status": np.array(warning_status, dtype=object),
    }
