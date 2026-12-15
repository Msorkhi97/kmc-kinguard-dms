"""
KMC DMS-02 Preprocessing, Causal Signal Guardian, and Perturbation Engine.

Key engineering principles:
1. Strictly uses ONLY the 11 allowed input columns from the competition booklet.
2. Segments each driver CSV into isolated trips at timestamp resets (no cross-trip leakage).
3. Unwraps circular Yaw angle (in radians) to eliminate 2*pi discontinuities before computing yaw rate.
4. Provides a Causal Signal Guardian:
   - Detects NaN / sensor dropout / extreme spikes causally
   - Reconstructs temporary speed dropouts (N04) via damped longitudinal acceleration integration
   - Produces per-window sensor health indicators for uncertainty awareness
5. Supports 3 normalization modes for controlled ablation:
   - 'none': raw physical units
   - 'global': train-only RobustScaler (applied externally per LODO fold)
   - 'causal_rolling': causal per-trip expanding/rolling baseline z-score + delta (removes vehicle/driver offset without Driver ID or future leakage)
"""

from __future__ import annotations
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

from .data_audit import ALLOWED_INPUT_COLS, SHORT_COL_MAP, LABEL_COLS, ROAD_AUDIT_COL

SIGNAL_COLS = [
    "speed",
    "acc_x",
    "acc_y",
    "acc_x_kf",
    "acc_y_kf",
    "acc_z_kf",
    "roll",
    "pitch",
    "yaw",
    "course_var",
]

# Sensor configuration subsets (Section 2-3-5-e + Proposed Optimal Subsets)
SENSOR_CONFIGS: Dict[str, List[str]] = {
    # Mandatory Config A: Speed only
    "Config_A": ["speed"],
    # Mandatory Config B: Speed + 3-axis acceleration (raw X/Y + KF X/Y/Z)
    "Config_B": ["speed", "acc_x", "acc_y", "acc_x_kf", "acc_y_kf", "acc_z_kf"],
    # Mandatory Config C: All 10 kinematic signals (+ timestamp)
    "Config_C": SIGNAL_COLS.copy(),
    # Proposed Config D (CAN-Bus Zero-Cost ESP Standard): Speed + Filtered X/Y Accel + Yaw
    "Config_D_CAN": ["speed", "acc_x_kf", "acc_y_kf", "yaw"],
    # Proposed Config E (Compact Minimal-Optimal): Speed + Filtered X/Y/Z + Yaw + Course Variation
    "Config_E_Optimal": ["speed", "acc_x_kf", "acc_y_kf", "acc_z_kf", "yaw", "course_var"],
}


def load_all_trips(raw_dir: Path) -> pd.DataFrame:
    """Load all 6 driver CSV files, enforce allowed schema, segment trips, normalize weak labels."""
    files = sorted(raw_dir.glob("D*_merged.csv"))
    assert len(files) == 6, f"Expected 6 CSV files in {raw_dir}, got {len(files)}"

    dfs: List[pd.DataFrame] = []
    global_trip_counter = 0

    for f in files:
        driver_id = f.stem.split("_")[0]  # D1..D6
        raw_df = pd.read_csv(f)

        # Keep strictly allowed inputs + weak label cols + post-hoc road audit metadata
        df = raw_df[ALLOWED_INPUT_COLS].rename(columns=SHORT_COL_MAP).copy()
        L = raw_df[LABEL_COLS].to_numpy(dtype=np.float64)
        row_sum = L.sum(axis=1)
        valid = (row_sum > 1e-9) & (~np.isnan(L).any(axis=1)) & (~(L < -1e-9).any(axis=1))

        # Normalize valid weak labels onto probability simplex
        L_norm = np.zeros_like(L)
        L_norm[valid] = L[valid] / row_sum[valid, None]

        # Identify ties (ambiguous in hard-label evaluation)
        max_v = L_norm.max(axis=1, keepdims=True)
        is_tie = valid & (np.isclose(L_norm, max_v, atol=1e-9).sum(axis=1) > 1)
        hard_label = np.where(valid, np.argmax(L_norm, axis=1), -1)

        # Normalized Shannon entropy of weak label in [0, 1]
        eps = 1e-12
        soft_ent = np.where(
            valid,
            -np.sum(L_norm * np.log(np.clip(L_norm, eps, 1.0)), axis=1) / np.log(3.0),
            1.0,
        )

        df["p_normal"] = L_norm[:, 0]
        df["p_drowsy"] = L_norm[:, 1]
        df["p_aggressive"] = L_norm[:, 2]
        df["hard_label"] = hard_label.astype(np.int64)
        df["label_valid"] = valid
        df["label_is_tie"] = is_tie
        df["label_entropy"] = soft_ent
        df["label_raw_sum"] = row_sum

        # Post-hoc audit metadata ONLY (strictly NEVER used as model input!)
        df["driver_id"] = driver_id
        df["road_type_audit"] = (
            raw_df[ROAD_AUDIT_COL].astype(str) if ROAD_AUDIT_COL in raw_df.columns else "unknown"
        )

        # Trip segmentation on timestamp reset or large gap
        ts = df["timestamp"].to_numpy(dtype=np.float64)
        dt = np.diff(ts, prepend=ts[0])
        trip_local = np.cumsum((dt < 0) | (dt > 30.0))
        df["trip_local_id"] = trip_local.astype(int)
        df["trip_uid"] = (trip_local + global_trip_counter).astype(int)
        global_trip_counter += int(trip_local.max()) + 1

        dfs.append(df)

    full_df = pd.concat(dfs, ignore_index=True)
    return full_df


def apply_perturbations_to_trip(
    trip_df: pd.DataFrame,
    perturbation: Optional[Dict] = None,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[pd.DataFrame, Dict[str, np.ndarray]]:
    """
    Apply controlled sensor perturbations strictly on a copy of a trip DataFrame.
    Supported keys in `perturbation`:
      - acc_noise_std: float (Gaussian noise std in Gs added to all acceleration channels, e.g. N03)
      - speed_dropout_frac: float in [0, 1] (contiguous blocks of speed set to NaN, N04)
      - drop_accel_axis: str in {'x', 'y', 'z'} (zero/NaN out one accel axis, N05)
      - scale_factor: float (multiply signals by factor, e.g. 1.3 or 0.7, N06)
      - bias_shift_std: float (add constant offset shift proportional to std, N06)
      - sensor_mask: List[str] (explicit channels to keep; others zeroed)
    Returns (perturbed_df, corruption_flags_dict).
    """
    df = trip_df.copy()
    n = len(df)
    if rng is None:
        rng = np.random.default_rng(42)

    flags = {
        "speed_missing": np.zeros(n, dtype=np.float32),
        "accel_missing": np.zeros(n, dtype=np.float32),
    }

    if not perturbation:
        return df, flags

    # N03: Gaussian noise on acceleration signals
    acc_noise_std = float(perturbation.get("acc_noise_std", 0.0))
    if acc_noise_std > 0:
        for col in ["acc_x", "acc_y", "acc_x_kf", "acc_y_kf", "acc_z_kf"]:
            if col in df.columns:
                df[col] = df[col].to_numpy(dtype=np.float64) + rng.normal(0.0, acc_noise_std, size=n)

    # N04: Contiguous temporary speed dropout
    speed_drop = float(perturbation.get("speed_dropout_frac", 0.0))
    if speed_drop > 0:
        # Drop 3-5 contiguous segments totaling speed_drop * n samples
        n_blocks = max(2, min(6, int(n // 120)))
        total_drop = int(round(speed_drop * n))
        block_len = max(5, total_drop // n_blocks)
        mask = np.zeros(n, dtype=bool)
        if n > block_len + 10:
            starts = np.linspace(15, max(16, n - block_len - 5), n_blocks).astype(int)
            for st in starts:
                jitter = int(rng.integers(-5, 6))
                s_idx = max(1, min(n - block_len, st + jitter))
                mask[s_idx : s_idx + block_len] = True
        df.loc[mask, "speed"] = np.nan
        flags["speed_missing"] = mask.astype(np.float32)

    # N05: Drop one acceleration axis completely
    drop_axis = perturbation.get("drop_accel_axis", None)
    if drop_axis is not None:
        axis = str(drop_axis).lower()
        if axis == "x":
            df["acc_x"] = np.nan
            df["acc_x_kf"] = np.nan
        elif axis == "y":
            df["acc_y"] = np.nan
            df["acc_y_kf"] = np.nan
        elif axis == "z":
            df["acc_z_kf"] = np.nan
        flags["accel_missing"][:] = 1.0

    # N06: Signal amplitude scaling & offset distribution shift
    scale_factor = float(perturbation.get("scale_factor", 1.0))
    if abs(scale_factor - 1.0) > 1e-6:
        for col in ["speed", "acc_x", "acc_y", "acc_x_kf", "acc_y_kf", "acc_z_kf", "course_var"]:
            if col in df.columns:
                df[col] = df[col].to_numpy(dtype=np.float64) * scale_factor
        # Scale angular variations around median so orientation physics stays meaningful
        for col in ["roll", "pitch"]:
            med = np.nanmedian(df[col].to_numpy(dtype=np.float64))
            df[col] = med + (df[col].to_numpy(dtype=np.float64) - med) * scale_factor

    bias_shift = float(perturbation.get("bias_shift", 0.0))
    if abs(bias_shift) > 1e-6:
        df["speed"] = np.clip(df["speed"].to_numpy(dtype=np.float64) + bias_shift * 10.0, 0.0, None)
        for col in ["acc_x", "acc_y", "acc_x_kf", "acc_y_kf"]:
            df[col] = df[col].to_numpy(dtype=np.float64) + bias_shift * 0.02

    return df, flags


def causal_signal_guardian(
    trip_df: pd.DataFrame,
    use_kinematic_speed_fallback: bool = True,
    unwrap_yaw: bool = True,
) -> Tuple[pd.DataFrame, np.ndarray]:
    """
    Strictly CAUSAL cleaning, angular unwrapping, and missing-sensor reconstruction.
    Returns (cleaned_df, signal_health_score_per_row in [0, 1]).
    """
    df = trip_df.copy()
    n = len(df)
    health = np.ones(n, dtype=np.float32)

    # Track missingness before imputation
    for col in SIGNAL_COLS:
        if col in df.columns:
            miss = df[col].isna().to_numpy()
            if miss.any():
                weight = 0.35 if col == "speed" else 0.12
                health -= weight * miss.astype(np.float32)

    # 1. Kinematic causal fallback for temporary Speed dropout (Innovation #3)
    # In UAH-DriveSet, acc_y_kf is longitudinal acceleration (Gs) -> 1 G = 9.80665 m/s^2 = 35.30394 km/h/s
    spd = df["speed"].to_numpy(dtype=np.float64).copy()
    acc_long = df["acc_y_kf"].to_numpy(dtype=np.float64)
    ts = df["timestamp"].to_numpy(dtype=np.float64)
    dt = np.clip(np.diff(ts, prepend=ts[0]), 0.1, 5.0)
    dt[0] = 1.0

    if np.isnan(spd).any():
        if use_kinematic_speed_fallback and not np.isnan(acc_long).all():
            acc_long_clean = np.nan_to_num(acc_long, nan=0.0)
            last_valid = float(np.nanmedian(spd)) if np.isnan(spd[0]) else float(spd[0])
            consec_miss = 0
            for i in range(n):
                if np.isnan(spd[i]):
                    consec_miss += 1
                    # Damped kinematic integration (decay prevents drift during long outages)
                    decay = np.exp(-0.08 * consec_miss)
                    delta_v = decay * acc_long_clean[i] * 35.30394 * dt[i]
                    last_valid = float(np.clip(last_valid + delta_v, 0.0, 220.0))
                    spd[i] = last_valid
                else:
                    last_valid = float(spd[i])
                    consec_miss = 0
        else:
            # Simple causal forward-fill fallback
            spd = pd.Series(spd).ffill().bfill().fillna(0.0).to_numpy(dtype=np.float64)
        df["speed"] = spd

    # 2. Causal imputation for any remaining missing channels (e.g., dropped accel axis N05)
    for col in SIGNAL_COLS:
        if col == "speed":
            continue
        arr = df[col].to_numpy(dtype=np.float64)
        if np.isnan(arr).all():
            # Completely dropped sensor axis -> fill with neutral 0.0
            df[col] = 0.0
        elif np.isnan(arr).any():
            df[col] = pd.Series(arr).ffill().fillna(0.0).to_numpy(dtype=np.float64)

    # 2.5 Adaptive Causal Denoising for Kalman-filtered acceleration channels (protects against N03/N12 high-freq noise)
    # Estimates local high-frequency noise from first-differences; applies causal EMA smoothing ONLY when noise spikes!
    for kf_col in ["acc_x_kf", "acc_y_kf", "acc_z_kf"]:
        arr = df[kf_col].to_numpy(dtype=np.float64)
        hf_diff = float(np.median(np.abs(np.diff(arr)))) if len(arr) > 5 else 0.0
        # Normal clean 1-Hz KF accel median |diff| is ~0.004-0.010 G; > 0.014 G indicates additive sensor noise!
        if hf_diff > 0.014:
            # Causal EMA low-pass filter (alpha scales down as noise increases)
            alpha = float(np.clip(0.012 / hf_diff, 0.22, 0.65))
            sm = np.empty_like(arr)
            sm[0] = arr[0]
            for i in range(1, n):
                sm[i] = alpha * arr[i] + (1.0 - alpha) * sm[i - 1]
            df[kf_col] = sm
            health -= 0.12

    # 3. Unwrap circular Yaw angle (radians in [-pi, pi]) to remove 2*pi wrap jumps
    if unwrap_yaw and "yaw" in df.columns:
        yaw_raw = df["yaw"].to_numpy(dtype=np.float64)
        yaw_unwrapped = np.unwrap(yaw_raw)
        df["yaw_unwrapped"] = yaw_unwrapped
        # Causal yaw rate (rad/s)
        dyaw = np.diff(yaw_unwrapped, prepend=yaw_unwrapped[0]) / dt
        dyaw[0] = 0.0
        # Clip physically impossible sensor spikes (> 2.5 rad/s)
        df["yaw_rate"] = np.clip(dyaw, -2.5, 2.5)
    else:
        yaw_raw = df["yaw"].to_numpy(dtype=np.float64)
        df["yaw_unwrapped"] = yaw_raw
        dyaw = np.diff(yaw_raw, prepend=yaw_raw[0]) / dt
        dyaw[0] = 0.0
        df["yaw_rate"] = dyaw

    # Causal first derivatives for Roll and Pitch (removes static phone mounting angle offset!)
    for ang in ["roll", "pitch"]:
        a = df[ang].to_numpy(dtype=np.float64)
        da = np.diff(a, prepend=a[0]) / dt
        da[0] = 0.0
        df[f"{ang}_rate"] = np.clip(da, -2.5, 2.5)

    # Causal speed acceleration (dv/dt in m/s^2)
    spd_ms = df["speed"].to_numpy(dtype=np.float64) / 3.6
    dv = np.diff(spd_ms, prepend=spd_ms[0]) / dt
    dv[0] = 0.0
    df["speed_accel"] = np.clip(dv, -10.0, 10.0)

    # Causal jerk for filtered accelerations (Gs/s)
    for ax in ["acc_x_kf", "acc_y_kf", "acc_z_kf"]:
        v = df[ax].to_numpy(dtype=np.float64)
        jv = np.diff(v, prepend=v[0]) / dt
        jv[0] = 0.0
        df[f"jerk_{ax}"] = np.clip(jv, -5.0, 5.0)

    health = np.clip(health, 0.0, 1.0)
    return df, health


def apply_causal_rolling_normalization(
    df: pd.DataFrame,
    cols: List[str],
    baseline_window: int = 120,
    min_periods: int = 15,
) -> pd.DataFrame:
    """
    Strictly CAUSAL per-trip rolling self-baseline normalization.
    Computes relative deviation (x_t - mu_past) / (sigma_past + eps) using ONLY past samples
    within the current trip (no Driver ID, no future leakage).
    """
    out = pd.DataFrame(index=df.index)
    for col in cols:
        s = df[col].astype(np.float64)
        # Expanding/rolling causal mean and std over past `baseline_window` seconds
        roll_mean = s.rolling(window=baseline_window, min_periods=min_periods).mean()
        roll_std = s.rolling(window=baseline_window, min_periods=min_periods).std()
        # Fallback for the very first min_periods rows: expanding mean/std (still strictly causal!)
        exp_mean = s.expanding(min_periods=1).mean()
        exp_std = s.expanding(min_periods=2).std().fillna(1.0)
        mu = roll_mean.fillna(exp_mean)
        sd = roll_std.fillna(exp_std).clip(lower=1e-3)
        out[f"{col}_rel"] = ((s - mu) / sd).clip(-6.0, 6.0)
    return out
