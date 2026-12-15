"""
Lightweight CPU-Friendly Deep Sequence Models for KMC DMS-02:
1. CNN1DNet         : 1D-CNN literature baseline
2. BiGRUNet         : Recurrent baseline (cf. Saleh et al., IEEE ITSC 2017)
3. CausalDilatedTCN : Proposed neural branch of KMC-KinGuard featuring:
   - Strictly causal dilated residual convolutions (receptive field = 30s)
   - Squeeze-and-Excitation (SE) channel attention
   - Temporal Attention Pooling (returns per-second saliency weights for XAI!)
   - Deep CORAL Domain Generalization loss across training drivers
   - Soft-Label KL + Symmetric Cross-Entropy (SCE) loss
   - Sensor Channel Dropout & Amplitude/Noise Augmentation during training
   - Native ONNX export support for automotive ECU deployment analysis
"""

from __future__ import annotations
from pathlib import Path
from typing import Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader

from ..labels import compute_entropy_weights, torch_soft_sce_loss


def deep_coral_loss(features: torch.Tensor, domain_ids: torch.Tensor) -> torch.Tensor:
    """
    Deep CORAL (Sun & Saenko, ECCV 2016): aligns second-order feature covariance across
    training drivers so the latent representation becomes driver- and vehicle-invariant.
    """
    unique_doms = torch.unique(domain_ids)
    if len(unique_doms) < 2:
        return torch.tensor(0.0, device=features.device)

    covs = []
    d = features.shape[1]
    for dom in unique_doms:
        f_d = features[domain_ids == dom]
        if f_d.shape[0] < 4:
            continue
        f_c = f_d - f_d.mean(dim=0, keepdim=True)
        cov = (f_c.T @ f_c) / max(1, f_d.shape[0] - 1)
        covs.append(cov)

    if len(covs) < 2:
        return torch.tensor(0.0, device=features.device)

    loss = torch.tensor(0.0, device=features.device)
    pairs = 0
    for i in range(len(covs)):
        for j in range(i + 1, len(covs)):
            diff = covs[i] - covs[j]
            loss = loss + torch.sum(diff * diff) / (4.0 * d * d)
            pairs += 1
    return loss / max(1, pairs)


class CausalConv1dBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, dilation: int = 1, dropout: float = 0.2):
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size, dilation=dilation)
        self.bn1 = nn.BatchNorm1d(out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size, dilation=dilation)
        self.bn2 = nn.BatchNorm1d(out_ch)
        self.drop = nn.Dropout(dropout)
        self.shortcut = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

        # Squeeze-and-Excitation channel gating
        se_hid = max(8, out_ch // 4)
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(out_ch, se_hid),
            nn.ReLU(inplace=True),
            nn.Linear(se_hid, out_ch),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.pad(x, (self.pad, 0))
        h = F.gelu(self.bn1(self.conv1(h)))
        h = self.drop(h)
        h = F.pad(h, (self.pad, 0))
        h = F.gelu(self.bn2(self.conv2(h)))
        h = self.drop(h)
        w = self.se(h).unsqueeze(-1)
        h = h * w
        return h + self.shortcut(x)


class CausalDilatedTCN(nn.Module):
    """
    Hybrid Causal Conv-TCN + Causal GRU + Temporal Self-Attention (KMC-KinGuard Neural Branch).
    Combines multi-scale local causal dilated convolutions (capturing sudden jerks & micro-corrections)
    with a strictly causal GRU (capturing slow 30-second drowsy drift) + Attention Pooling for XAI.
    """
    def __init__(self, in_channels: int, hidden: int = 44, n_classes: int = 3, dropout: float = 0.25):
        super().__init__()
        self.block1 = CausalConv1dBlock(in_channels, hidden, kernel_size=3, dilation=1, dropout=dropout)
        self.block2 = CausalConv1dBlock(hidden, hidden, kernel_size=3, dilation=2, dropout=dropout)
        self.gru = nn.GRU(
            input_size=hidden,
            hidden_size=hidden,
            num_layers=1,
            batch_first=True,
            bidirectional=False,
        )
        # Temporal Attention Pooling (for XAI saliency over seconds inside the window!)
        self.attn_proj = nn.Sequential(
            nn.Linear(hidden, hidden // 2),
            nn.Tanh(),
            nn.Linear(hidden // 2, 1),
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden * 2),
            nn.Linear(hidden * 2, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, n_classes),
        )

    def forward_features(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # x: (B, C, T)
        h = self.block1(x)
        h = self.block2(h)  # (B, H, T)
        h_seq, _ = self.gru(h.transpose(1, 2))  # (B, T, H) strictly causal!
        attn_logits = self.attn_proj(h_seq).squeeze(-1)  # (B, T)
        attn_w = F.softmax(attn_logits, dim=-1)  # (B, T)
        ctx = torch.sum(h_seq * attn_w.unsqueeze(-1), dim=1)  # (B, H)
        last_step = h_seq[:, -1, :]  # (B, H) latest causal state
        feat = torch.cat([ctx, last_step], dim=-1)  # (B, 2H)
        return feat, attn_w

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat, _ = self.forward_features(x)
        return self.head(feat)


class CNN1DNet(nn.Module):
    """Standard 1D-CNN benchmark architecture."""

    def __init__(self, in_channels: int, hidden: int = 48, n_classes: int = 3, dropout: float = 0.25):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_channels, hidden, kernel_size=5, padding=2),
            nn.BatchNorm1d(hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Conv1d(hidden, hidden, kernel_size=3, padding=1),
            nn.BatchNorm1d(hidden),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(hidden, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class BiGRUNet(nn.Module):
    """Recurrent sequence benchmark architecture (cf. Saleh et al. 2017)."""

    def __init__(self, in_channels: int, hidden: int = 40, n_classes: int = 3, dropout: float = 0.25):
        super().__init__()
        self.gru = nn.GRU(
            input_size=in_channels,
            hidden_size=hidden,
            num_layers=2,
            batch_first=True,
            dropout=dropout,
            bidirectional=False,  # strictly causal!
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Dropout(dropout),
            nn.Linear(hidden, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, T) -> (B, T, C)
        out, _ = self.gru(x.transpose(1, 2))
        return self.head(out[:, -1, :])


class SequenceModelTrainer:
    """
    Unified fast CPU trainer for CausalDilatedTCN, CNN1DNet, and BiGRUNet.
    Includes:
    - Train-only channel standardization (zero leakage)
    - Perturbation-aware augmentation (channel dropout + Gaussian noise + random scaling)
    - Soft-KL + SCE loss + Deep CORAL driver-invariance regularization (for TCN)
    - MC-Dropout / ONNX export helpers
    """

    def __init__(
        self,
        arch: str = "tcn",
        in_channels: int = 10,
        epochs: int = 16,
        batch_size: int = 256,
        lr: float = 3.0e-3,
        sce_beta: float = 0.25,
        coral_weight: float = 0.20,
        use_soft_labels: bool = True,
        use_augmentation: bool = True,
        class_balance_power: float = 0.80,
        seed: int = 42,
    ):
        assert arch in ("tcn", "cnn1d", "gru")
        self.arch = arch
        self.in_channels = in_channels
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.sce_beta = sce_beta
        self.coral_weight = coral_weight
        self.use_soft_labels = use_soft_labels
        self.use_augmentation = use_augmentation
        self.class_balance_power = class_balance_power
        self.seed = seed

        torch.manual_seed(seed)
        np.random.seed(seed)
        if arch == "tcn":
            self.model: nn.Module = CausalDilatedTCN(in_channels, hidden=44)
        elif arch == "cnn1d":
            self.model = CNN1DNet(in_channels, hidden=48)
        else:
            self.model = BiGRUNet(in_channels, hidden=40)

        self.ch_mean_: Optional[np.ndarray] = None
        self.ch_std_: Optional[np.ndarray] = None

    def _fit_scaler(self, X_seq: np.ndarray) -> np.ndarray:
        # X_seq: (N, C, T)
        self.ch_mean_ = np.mean(X_seq, axis=(0, 2), keepdims=True).astype(np.float32)
        self.ch_std_ = (np.std(X_seq, axis=(0, 2), keepdims=True) + 1e-5).astype(np.float32)
        return np.clip((X_seq - self.ch_mean_) / self.ch_std_, -8.0, 8.0)

    def _transform_scaler(self, X_seq: np.ndarray) -> np.ndarray:
        assert self.ch_mean_ is not None and self.ch_std_ is not None
        return np.clip((X_seq - self.ch_mean_) / self.ch_std_, -8.0, 8.0)

    def _augment_batch(self, xb: torch.Tensor) -> torch.Tensor:
        if not self.use_augmentation:
            return xb
        # 1. Mild additive sensor noise
        xb = xb + 0.12 * torch.randn_like(xb)
        # 2. Random amplitude scaling (distribution shift resilience N06)
        scale = 1.0 + 0.15 * (2.0 * torch.rand((xb.shape[0], xb.shape[1], 1)) - 1.0)
        xb = xb * scale
        # 3. Random sensor channel dropout (resilience to N04/N05)
        if xb.shape[1] >= 3:
            drop = (torch.rand((xb.shape[0], xb.shape[1], 1)) > 0.12).float()
            xb = xb * drop
        return xb

    def fit(
        self,
        X_seq: np.ndarray,
        y_hard: np.ndarray,
        y_soft: np.ndarray,
        driver_ids: Optional[np.ndarray] = None,
        sample_weights: Optional[np.ndarray] = None,
    ) -> "SequenceModelTrainer":
        torch.manual_seed(self.seed)
        Xs = self._fit_scaler(X_seq)

        counts = np.bincount(y_hard, minlength=3).astype(np.float64)
        inv = len(y_hard) / (3.0 * np.maximum(counts, 1.0))
        cw = (inv ** self.class_balance_power)
        cw = (cw / np.mean(cw)).astype(np.float32)
        cw_t = torch.tensor(cw, dtype=torch.float32)

        if sample_weights is None:
            sw = compute_entropy_weights(y_soft, gamma=0.65, floor=0.30).astype(np.float32) if self.use_soft_labels else np.ones(len(y_hard), dtype=np.float32)
        else:
            sw = sample_weights.astype(np.float32)

        if driver_ids is not None:
            uniq = sorted(np.unique(driver_ids).tolist())
            d_map = {d: i for i, d in enumerate(uniq)}
            dom_arr = np.array([d_map[d] for d in driver_ids], dtype=np.int64)
        else:
            dom_arr = np.zeros(len(y_hard), dtype=np.int64)

        y_target = y_soft.astype(np.float32) if self.use_soft_labels else np.eye(3, dtype=np.float32)[y_hard]

        ds = TensorDataset(
            torch.tensor(Xs, dtype=torch.float32),
            torch.tensor(y_target, dtype=torch.float32),
            torch.tensor(sw, dtype=torch.float32),
            torch.tensor(dom_arr, dtype=torch.long),
        )
        loader = DataLoader(ds, batch_size=self.batch_size, shuffle=True, drop_last=False)

        opt = torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.epochs)

        self.model.train()
        for _ in range(self.epochs):
            for xb, yb, wb, db in loader:
                xb = self._augment_batch(xb)
                opt.zero_grad()
                if self.arch == "tcn" and isinstance(self.model, CausalDilatedTCN):
                    feat, _ = self.model.forward_features(xb)
                    logits = self.model.head(feat)
                    loss_cls = torch_soft_sce_loss(
                        logits, yb, sample_weights=wb, class_weights=cw_t,
                        sce_beta=self.sce_beta if self.use_soft_labels else 0.0,
                    )
                    loss_coral = deep_coral_loss(feat, db) if self.coral_weight > 0 else 0.0
                    loss = loss_cls + self.coral_weight * loss_coral
                else:
                    logits = self.model(xb)
                    loss = torch_soft_sce_loss(
                        logits, yb, sample_weights=wb, class_weights=cw_t,
                        sce_beta=self.sce_beta if self.use_soft_labels else 0.0,
                    )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 2.0)
                opt.step()
            sched.step()
        self.model.eval()
        return self

    @torch.no_grad()
    def predict_proba(self, X_seq: np.ndarray) -> np.ndarray:
        self.model.eval()
        Xs = self._transform_scaler(X_seq)
        probs = []
        for i in range(0, len(Xs), 512):
            xb = torch.tensor(Xs[i : i + 512], dtype=torch.float32)
            p = F.softmax(self.model(xb), dim=-1).numpy()
            probs.append(p)
        return np.vstack(probs)

    @torch.no_grad()
    def predict_with_temporal_attention(self, X_seq: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Returns (probabilities (N, 3), temporal attention saliency (N, T)) for CausalDilatedTCN."""
        assert isinstance(self.model, CausalDilatedTCN)
        self.model.eval()
        Xs = self._transform_scaler(X_seq)
        probs, attns = [], []
        for i in range(0, len(Xs), 512):
            xb = torch.tensor(Xs[i : i + 512], dtype=torch.float32)
            feat, aw = self.model.forward_features(xb)
            p = F.softmax(self.model.head(feat), dim=-1).numpy()
            probs.append(p)
            attns.append(aw.numpy())
        return np.vstack(probs), np.vstack(attns)

    @torch.no_grad()
    def predict_mc_dropout(self, X_seq: np.ndarray, n_passes: int = 8) -> Tuple[np.ndarray, np.ndarray]:
        """MC Dropout inference returning (mean_probs, epistemic_js_divergence)."""
        Xs = self._transform_scaler(X_seq)
        self.model.train()  # enable dropout
        # Keep BatchNorm in eval mode!
        for m in self.model.modules():
            if isinstance(m, (nn.BatchNorm1d, nn.LayerNorm)):
                m.eval()
        all_p = []
        for _ in range(n_passes):
            ps = []
            for i in range(0, len(Xs), 512):
                xb = torch.tensor(Xs[i : i + 512], dtype=torch.float32)
                ps.append(F.softmax(self.model(xb), dim=-1).numpy())
            all_p.append(np.vstack(ps))
        self.model.eval()
        stack = np.stack(all_p, axis=0)  # (M, N, 3)
        mean_p = np.mean(stack, axis=0)
        eps = 1e-12
        h_mean = -np.sum(mean_p * np.log(np.clip(mean_p, eps, 1.0)), axis=-1)
        h_each = -np.sum(stack * np.log(np.clip(stack, eps, 1.0)), axis=-1).mean(axis=0)
        epistemic = np.clip((h_mean - h_each) / np.log(3.0), 0.0, 1.0)
        return mean_p, epistemic

    def export_onnx(self, path: Path, seq_len: int = 30) -> float:
        """Export lightweight neural branch to ONNX and return file size in KB."""
        self.model.eval()
        path.parent.mkdir(parents=True, exist_ok=True)
        dummy = torch.randn(1, self.in_channels, seq_len, dtype=torch.float32)
        torch.onnx.export(
            self.model,
            dummy,
            str(path),
            input_names=["kinematic_sequence"],
            output_names=["class_logits"],
            dynamic_axes={"kinematic_sequence": {0: "batch"}, "class_logits": {0: "batch"}},
            opset_version=18,
        )
        return float(path.stat().st_size / 1024.0)
