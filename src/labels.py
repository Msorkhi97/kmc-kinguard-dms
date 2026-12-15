"""
KMC DMS-02 Weak & Noisy Label Learning Module.
Implements:
- Entropy-based sample confidence weighting
- Class-balanced safety weighting (boosts minority Drowsy class)
- Out-of-Fold Confident Learning (Cleanlab-style noise identification & down-weighting)
- Controlled label noise injection for Scenario N08
- Controlled class imbalance subsampling for Scenario N09
- Custom Soft-KL and Symmetric Cross-Entropy (SCE) objectives for LightGBM & PyTorch
"""

from __future__ import annotations
from typing import Tuple
import numpy as np
import torch
import torch.nn.functional as F


def softmax_np(logits: np.ndarray) -> np.ndarray:
    z = logits - np.max(logits, axis=1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=1, keepdims=True)


def compute_entropy_weights(y_soft: np.ndarray, gamma: float = 0.75, floor: float = 0.25) -> np.ndarray:
    """
    Down-weight highly ambiguous (high-entropy) weak labels while keeping a non-zero floor.
    w_i = floor + (1 - floor) * (1 - H(q_i) / log(3))^gamma
    """
    eps = 1e-12
    ent = -np.sum(y_soft * np.log(np.clip(y_soft, eps, 1.0)), axis=1) / np.log(3.0)
    clarity = np.clip(1.0 - ent, 0.0, 1.0)
    w = floor + (1.0 - floor) * (clarity ** gamma)
    return w.astype(np.float64)


def compute_class_balanced_weights(y_hard: np.ndarray, power: float = 0.55) -> np.ndarray:
    """
    Smooth inverse-frequency class weights: (N / (3 * N_c))^power.
    Avoids excessive false alarms compared to full power=1.0 balancing while lifting Drowsy Recall.
    """
    counts = np.bincount(y_hard, minlength=3).astype(np.float64)
    total = float(len(y_hard))
    inv = total / (3.0 * np.maximum(counts, 1.0))
    cls_w = inv ** power
    cls_w /= np.mean(cls_w)
    return cls_w[y_hard]


def compute_confident_learning_weights(
    y_hard: np.ndarray,
    oof_probs: np.ndarray,
    y_soft: np.ndarray | None = None,
    min_weight: float = 0.15,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Confident Learning (Northcutt et al., JAIR 2021) sample noise scoring:
    1. Computes per-class expected self-confidence threshold t_j = E[p(y=j|x) | y_tilde=j].
    2. Flags samples where p(y_tilde|x) is far below t_{y_tilde} AND another class exceeds its threshold.
    3. Returns smooth reliability weights in [min_weight, 1.0] + boolean suspected-noise mask.
    """
    n = len(y_hard)
    thresholds = np.zeros(3, dtype=np.float64)
    for c in range(3):
        m = y_hard == c
        thresholds[c] = float(np.mean(oof_probs[m, c])) if m.any() else 0.5

    self_conf = oof_probs[np.arange(n), y_hard]
    # Suspected noise: low self-confidence AND alternative class confidently exceeds its threshold
    other_exceeds = np.zeros(n, dtype=bool)
    for c in range(3):
        m_other = (y_hard != c) & (oof_probs[:, c] > max(thresholds[c], 0.55))
        other_exceeds |= m_other

    suspected_noise = (self_conf < 0.65 * thresholds[y_hard]) & other_exceeds

    # Smooth reliability weight proportional to self-confidence normalized by class threshold
    rel = np.clip(self_conf / np.maximum(thresholds[y_hard], 0.2), 0.0, 1.0)
    weights = np.where(suspected_noise, min_weight + 0.25 * rel, 0.4 + 0.6 * rel)

    if y_soft is not None:
        # Blend gently with weak-label clarity
        ent_w = compute_entropy_weights(y_soft, gamma=0.5, floor=0.35)
        weights = 0.7 * weights + 0.3 * ent_w

    return weights.astype(np.float64), suspected_noise


def inject_label_noise(
    y_hard: np.ndarray,
    y_soft: np.ndarray,
    noise_rate: float,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Inject controlled label noise into training labels for Scenario N08.
    Flips `noise_rate` fraction of samples to a different class (and permutes their soft vector).
    """
    n = len(y_hard)
    y_h_noisy = y_hard.copy()
    y_s_noisy = y_soft.copy()
    flip_mask = rng.random(n) < noise_rate
    for i in np.where(flip_mask)[0]:
        old_c = int(y_h_noisy[i])
        choices = [c for c in range(3) if c != old_c]
        new_c = int(rng.choice(choices))
        y_h_noisy[i] = new_c
        # Swap probability mass between old_c and new_c in soft label
        v_old, v_new = y_s_noisy[i, old_c], y_s_noisy[i, new_c]
        y_s_noisy[i, old_c] = v_new
        y_s_noisy[i, new_c] = max(v_old, 0.75)
        y_s_noisy[i] /= y_s_noisy[i].sum()
    return y_h_noisy, y_s_noisy, flip_mask


def make_lgbm_soft_sce_objective(
    y_soft: np.ndarray,
    sample_weights: np.ndarray,
    class_multipliers: np.ndarray | None = None,
    sce_beta: float = 0.25,
    rce_floor: float = 0.05,
):
    """
    Custom LightGBM objective supporting Soft-Label KL + Symmetric Cross-Entropy (SCE).
    - sce_beta = 0.0 -> pure Soft-Label Cross-Entropy / KL Divergence
    - sce_beta > 0.0 -> SCE = CE(q, p) + beta * RCE(p, q), robust to corrupted labels (Wang et al., ICCV 2019)
    """
    n_samples, n_classes = y_soft.shape
    q = np.clip(y_soft, 1e-6, 1.0)
    q = q / q.sum(axis=1, keepdims=True)
    log_q_clamped = np.log(np.clip(q, rce_floor, 1.0))

    if class_multipliers is not None:
        # Per-sample multiplier based on expected class weight under soft target
        cls_w_sample = q @ class_multipliers
        w = (sample_weights * cls_w_sample).reshape(-1, 1)
    else:
        w = sample_weights.reshape(-1, 1)

    def objective(preds: np.ndarray, train_data) -> Tuple[np.ndarray, np.ndarray]:
        # LightGBM 4.x passes 2D preds with shape (n_samples, n_classes); older versions pass flat col-major
        is_2d = (preds.ndim == 2)
        if is_2d:
            logits = preds
        else:
            logits = preds.reshape(n_classes, n_samples).T

        p = softmax_np(logits)

        # CE gradient & diagonal Hessian
        grad_ce = p - q
        hess_ce = np.maximum(2.0 * p * (1.0 - p), 1e-4)

        if sce_beta > 0.0:
            # RCE = -sum_c p_c * log(q_clamped_c)
            # d(RCE)/dz_k = -p_k * (log(q_k) - sum_j p_j * log(q_j))
            expected_log_q = np.sum(p * log_q_clamped, axis=1, keepdims=True)
            grad_rce = -p * (log_q_clamped - expected_log_q)
            grad = w * (grad_ce + sce_beta * grad_rce)
            hess = w * np.maximum(hess_ce * (1.0 + 0.5 * sce_beta), 1e-4)
        else:
            grad = w * grad_ce
            hess = w * hess_ce

        if is_2d:
            return grad, hess
        return grad.T.ravel(), hess.T.ravel()

    return objective


def torch_soft_sce_loss(
    logits: torch.Tensor,
    y_soft: torch.Tensor,
    sample_weights: torch.Tensor | None = None,
    class_weights: torch.Tensor | None = None,
    sce_beta: float = 0.25,
    rce_floor: float = 0.05,
) -> torch.Tensor:
    """PyTorch Soft-Label Cross-Entropy + Symmetric Cross-Entropy (SCE) loss."""
    log_p = F.log_softmax(logits, dim=-1)
    p = torch.exp(log_p)
    q = torch.clamp(y_soft, min=1e-6)
    q = q / q.sum(dim=-1, keepdim=True)

    if class_weights is not None:
        ce = -torch.sum(q * log_p * class_weights.unsqueeze(0), dim=-1)
    else:
        ce = -torch.sum(q * log_p, dim=-1)

    if sce_beta > 0.0:
        log_q = torch.log(torch.clamp(q, min=rce_floor))
        rce = -torch.sum(p * log_q, dim=-1)
        loss = ce + sce_beta * rce
    else:
        loss = ce

    if sample_weights is not None:
        return torch.sum(loss * sample_weights) / torch.clamp(sample_weights.sum(), min=1e-6)
    return torch.mean(loss)
