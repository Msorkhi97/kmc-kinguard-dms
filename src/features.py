"""
KMC DMS-02 Multi-Scale Causal Feature Engineering & Sequence Tensor Builder.

Supports:
- Any sensor configuration (Config_A, Config_B, Config_C, Config_D_CAN, Config_E_Optimal)
- Single-scale windows (10s, 20s, 30s, 45s) AND Multi-Scale Dual-Horizon windows (10s + 30s)
- Physics-informed kinematics: Jerk, Planar Friction-Circle, Curvature Proxy, Speed Drift Slope
- Motion Entropy: Spectral Entropy + Permutation Entropy
- 1-Hz Calibrated Frequency Domain (Welch/FFT bands: Ultra-Low 0.02-0.10 Hz, Low 0.10-0.25 Hz, High 0.25-0.50 Hz)
- Temporal Cross-Correlations & Autocorrelations
- Aligned sequence tensor extraction (N, C, T) for Causal 1D-TCN / 1D-CNN / BiGRU
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

from .preprocessing import (
    SIGNAL_COLS,
    SENSOR_CONFIGS,
    apply_perturbations_to_trip,
    causal_signal_guardian,
    apply_causal_rolling_normalization,
)


@dataclass
class WindowDataset:
    X_tab: np.ndarray               # (N, F) tabular physics+freq+stat features
    feature_names: List[str]        # length F
    feature_signal_map: Dict[str, str]  # feature_name -> source physical signal group
    X_seq: np.ndarray               # (N, C, T) causal sequence tensor for deep models
    seq_channel_names: List[str]    # length C
    y_soft: np.ndarray              # (N, 3) normalized soft label distribution
    y_hard: np.ndarray              # (N,) hard class index in {0, 1, 2}
    y_entropy: np.ndarray           # (N,) weak-label Shannon entropy in [0, 1]
    y_is_tie: np.ndarray            # (N,) bool whether window label had a tie
    driver_ids: np.ndarray          # (N,) driver ID string ('D1'..'D6') for LODO CV ONLY
    trip_uids: np.ndarray           # (N,) trip ID int
    end_timestamps: np.ndarray      # (N,) window end timestamp (seconds)
    road_types_audit: np.ndarray    # (N,) road type string for post-hoc XAI audit ONLY
    signal_health: np.ndarray       # (N,) causal sensor health in [0, 1]
    mean_speed_audit: np.ndarray    # (N,) mean speed for post-hoc speed-matched shortcut audit


def _permutation_entropy_order3(x: np.ndarray) -> float:
    """Fast vectorized order-3 permutation entropy normalized to [0, 1]."""
    n = len(x)
    if n < 5:
        return 0.0
    a, b, c = x[:-2], x[1:-1], x[2:]
    # 6 ordinal patterns of length 3
    p0 = (a <= b) & (b <= c)
    p1 = (a <= c) & (c < b)
    p2 = (b < a) & (a <= c)
    p3 = (b <= c) & (c < a)
    p4 = (c < a) & (a <= b)
    p5 = (c < b) & (b < a)
    counts = np.array([p0.sum(), p1.sum(), p2.sum(), p3.sum(), p4.sum(), p5.sum()], dtype=np.float64)
    total = counts.sum()
    if total <= 0:
        return 0.0
    probs = counts / total
    probs = probs[probs > 0]
    return float(-np.sum(probs * np.log(probs)) / np.log(6.0))


def _spectral_features_1hz(x: np.ndarray, fs: float = 1.0) -> Tuple[float, float, float, float, float]:
    """
    1-Hz calibrated FFT power spectrum features (Nyquist = 0.5 Hz):
    Returns (ultra_low_ratio [0.02-0.10], low_ratio [0.10-0.25], high_ratio [0.25-0.50],
             spectral_entropy [0-1], dominant_freq [Hz]).
    """
    n = len(x)
    if n < 8:
        return 0.0, 0.0, 0.0, 0.0, 0.0
    xc = x - np.mean(x)
    if np.std(xc) < 1e-8:
        return 0.0, 0.0, 0.0, 0.0, 0.0
    win = np.hanning(n)
    fft_vals = np.fft.rfft(xc * win)
    psd = np.abs(fft_vals) ** 2
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    # Exclude DC component (index 0)
    psd = psd[1:]
    freqs = freqs[1:]
    total_power = float(np.sum(psd))
    if total_power <= 1e-12:
        return 0.0, 0.0, 0.0, 0.0, 0.0

    p_norm = psd / total_power
    ul = float(np.sum(p_norm[(freqs >= 0.02) & (freqs < 0.10)]))
    lo = float(np.sum(p_norm[(freqs >= 0.10) & (freqs < 0.25)]))
    hi = float(np.sum(p_norm[freqs >= 0.25]))

    p_pos = p_norm[p_norm > 0]
    spec_ent = float(-np.sum(p_pos * np.log(p_pos)) / np.log(max(2, len(psd))))
    dom_freq = float(freqs[int(np.argmax(psd))])
    return ul, lo, hi, spec_ent, dom_freq


def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    am = a - a.mean()
    bm = b - b.mean()
    denom = float(np.sqrt(np.dot(am, am) * np.dot(bm, bm)))
    if denom < 1e-10:
        return 0.0
    return float(np.clip(np.dot(am, bm) / denom, -1.0, 1.0))


def _lag1_autocorr(x: np.ndarray) -> float:
    if len(x) < 4:
        return 0.0
    return _safe_corr(x[:-1], x[1:])


def _linear_slope(x: np.ndarray) -> float:
    n = len(x)
    if n < 3:
        return 0.0
    t_c = np.arange(n, dtype=np.float64) - 0.5 * (n - 1)
    denom = float(np.dot(t_c, t_c))
    if denom < 1e-12:
        return 0.0
    return float(np.dot(t_c, x - x.mean()) / denom)


def _extract_channel_stats(
    arr: np.ndarray,
    prefix: str,
    signal_group: str,
    feats: Dict[str, float],
    fmap: Dict[str, str],
    include_freq: bool = True,
    include_entropy: bool = True,
    include_abs_level: bool = True,
) -> None:
    """Extract rich scale-robust statistical, temporal, entropy, and frequency features (fast NumPy)."""
    n = len(arr)
    mean_v = float(arr.mean())
    centered = arr - mean_v
    var_v = float(np.dot(centered, centered) / n)
    std_v = float(np.sqrt(var_v))
    s_arr = np.sort(arr)
    q05 = float(s_arr[int(0.05 * (n - 1))])
    q25 = float(s_arr[int(0.25 * (n - 1))])
    q50 = float(s_arr[int(0.50 * (n - 1))])
    q75 = float(s_arr[int(0.75 * (n - 1))])
    q95 = float(s_arr[int(0.95 * (n - 1))])
    iqr_v = q75 - q25
    p95_p05 = q95 - q05
    rms_v = float(np.sqrt(np.dot(arr, arr) / n))

    if std_v > 1e-7:
        z_arr = centered / std_v
        skew_v = float(np.mean(z_arr * z_arr * z_arr))
        kurt_v = float(np.mean((z_arr * z_arr) ** 2) - 3.0)
    else:
        skew_v = 0.0
        kurt_v = 0.0

    def add(k: str, v: float):
        feats[k] = float(np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0))
        fmap[k] = signal_group

    if include_abs_level:
        add(f"{prefix}_mean", mean_v)
        add(f"{prefix}_median", float(q50))
        add(f"{prefix}_q95", float(q95))
        add(f"{prefix}_q05", float(q05))
    add(f"{prefix}_std", std_v)
    add(f"{prefix}_iqr", iqr_v)
    add(f"{prefix}_range90", p95_p05)
    add(f"{prefix}_rms", rms_v)
    add(f"{prefix}_slope", _linear_slope(arr))
    add(f"{prefix}_lag1_ac", _lag1_autocorr(arr))
    add(f"{prefix}_skew", skew_v)
    add(f"{prefix}_kurt", kurt_v)

    # Zero-crossing rate around window mean (captures micro-steering oscillation rate!)
    zcr = float(np.mean(np.diff(np.signbit(centered)) != 0)) if len(arr) > 2 else 0.0
    add(f"{prefix}_zcr", zcr)

    # Energy concentration / peak-to-RMS (crest factor — high in sudden aggressive/drowsy jerks)
    peak_abs = float(np.max(np.abs(centered)))
    add(f"{prefix}_crest", peak_abs / (std_v + 1e-4))

    if include_entropy:
        add(f"{prefix}_perm_ent", _permutation_entropy_order3(arr))
    if include_freq:
        ul, lo, hi, sent, dfreq = _spectral_features_1hz(arr, fs=1.0)
        add(f"{prefix}_psd_ul", ul)
        add(f"{prefix}_psd_lo", lo)
        add(f"{prefix}_psd_hi", hi)
        add(f"{prefix}_spec_ent", sent)
        add(f"{prefix}_dom_freq", dfreq)


def _extract_window_features(
    arr_map: Dict[str, np.ndarray],
    s: int,
    e: int,
    active_signals: List[str],
    scale_tag: str,
    include_freq: bool = True,
    use_causal_rel: bool = True,
) -> Tuple[Dict[str, float], Dict[str, str]]:
    """Extract all physics-informed + statistical + spectral features for one window slice [s:e]."""
    feats: Dict[str, float] = {}
    fmap: Dict[str, str] = {}
    active = set(active_signals)

    def add(k: str, v: float, grp: str):
        feats[k] = float(np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0))
        fmap[k] = grp

    # 1. Speed channel & derived longitudinal dynamics
    if "speed" in active:
        spd = arr_map["speed"][s:e]
        spd_acc = arr_map["speed_accel"][s:e]
        _extract_channel_stats(spd, f"{scale_tag}_spd", "speed", feats, fmap, include_freq=include_freq)
        # Scale-invariant coefficient of variation & deceleration/acceleration asymmetry
        add(f"{scale_tag}_spd_cv", float(np.std(spd) / (np.mean(spd) + 1.0)), "speed")
        add(f"{scale_tag}_spd_acc_std", float(np.std(spd_acc)), "speed")
        add(f"{scale_tag}_spd_acc_rms", float(np.sqrt(np.mean(spd_acc * spd_acc))), "speed")
        add(f"{scale_tag}_spd_brake_frac", float(np.mean(spd_acc < -0.5)), "speed")
        add(f"{scale_tag}_spd_surge_frac", float(np.mean(spd_acc > 0.5)), "speed")
        spd_jerk = np.diff(spd_acc, prepend=spd_acc[0])
        add(f"{scale_tag}_spd_jerk_rms", float(np.sqrt(np.mean(spd_jerk * spd_jerk))), "speed")
        if use_causal_rel and "speed_rel" in arr_map:
            sr = arr_map["speed_rel"][s:e]
            add(f"{scale_tag}_spd_rel_mean", float(np.mean(sr)), "speed")
            add(f"{scale_tag}_spd_rel_std", float(np.std(sr)), "speed")
            add(f"{scale_tag}_spd_rel_slope", _linear_slope(sr), "speed")

    # 2. Acceleration channels (raw & KF) + Jerk
    for ax in ["acc_x", "acc_y", "acc_x_kf", "acc_y_kf", "acc_z_kf"]:
        if ax in active:
            arr = arr_map[ax][s:e]
            is_kf = ax.endswith("_kf")
            _extract_channel_stats(
                arr,
                f"{scale_tag}_{ax}",
                ax,
                feats,
                fmap,
                include_freq=include_freq and is_kf,
                include_entropy=is_kf,
                include_abs_level=False,  # immune to static calibration offset!
            )
            add(f"{scale_tag}_{ax}_abs_mean", float(np.mean(np.abs(arr))), ax)
            if is_kf:
                jk = arr_map[f"jerk_{ax}"][s:e]
                add(f"{scale_tag}_jerk_{ax}_rms", float(np.sqrt(np.mean(jk * jk))), ax)
                add(f"{scale_tag}_jerk_{ax}_max", float(np.max(np.abs(jk))), ax)
                add(f"{scale_tag}_jerk_{ax}_p90", float(np.percentile(np.abs(jk), 90)), ax)
                if use_causal_rel and f"{ax}_rel" in arr_map:
                    ar = arr_map[f"{ax}_rel"][s:e]
                    add(f"{scale_tag}_{ax}_rel_std", float(np.std(ar)), ax)
                    add(f"{scale_tag}_{ax}_rel_rms", float(np.sqrt(np.mean(ar * ar))), ax)

    # 3. Planar Acceleration Physics (Friction Circle + Lateral/Longitudinal Energy Ratio)
    if "acc_x_kf" in active and "acc_y_kf" in active:
        ax = arr_map["acc_x_kf"][s:e]
        ay = arr_map["acc_y_kf"][s:e]
        planar = np.sqrt(ax * ax + ay * ay)
        add(f"{scale_tag}_planar_acc_mean", float(np.mean(planar)), "acc_xy_fusion")
        add(f"{scale_tag}_planar_acc_p95", float(np.percentile(planar, 95)), "acc_xy_fusion")
        add(f"{scale_tag}_planar_acc_std", float(np.std(planar)), "acc_xy_fusion")
        ex = float(np.mean(ax * ax))
        ey = float(np.mean(ay * ay))
        add(f"{scale_tag}_lat_lon_ratio", ex / (ex + ey + 1e-6), "acc_xy_fusion")
        add(f"{scale_tag}_corr_ax_ay", _safe_corr(ax, ay), "acc_xy_fusion")
        jx = arr_map["jerk_acc_x_kf"][s:e]
        jy = arr_map["jerk_acc_y_kf"][s:e]
        jmag = np.sqrt(jx * jx + jy * jy)
        add(f"{scale_tag}_planar_jerk_rms", float(np.sqrt(np.mean(jmag * jmag))), "acc_xy_fusion")
        add(f"{scale_tag}_planar_jerk_p95", float(np.percentile(jmag, 95)), "acc_xy_fusion")

    # 4. Orientation Rates (Roll rate, Pitch rate, Unwrapped Yaw rate)
    if "roll" in active:
        rr = arr_map["roll_rate"][s:e]
        _extract_channel_stats(rr, f"{scale_tag}_roll_rate", "roll", feats, fmap, include_freq=False, include_entropy=True, include_abs_level=False)
    if "pitch" in active:
        pr = arr_map["pitch_rate"][s:e]
        _extract_channel_stats(pr, f"{scale_tag}_pitch_rate", "pitch", feats, fmap, include_freq=False, include_entropy=True, include_abs_level=False)
    if "yaw" in active:
        yr = arr_map["yaw_rate"][s:e]
        _extract_channel_stats(yr, f"{scale_tag}_yaw_rate", "yaw", feats, fmap, include_freq=include_freq, include_entropy=True, include_abs_level=False)
        ya = np.diff(yr, prepend=yr[0])
        add(f"{scale_tag}_yaw_acc_rms", float(np.sqrt(np.mean(ya * ya))), "yaw")
        add(f"{scale_tag}_yaw_micro_corr", float(np.mean((np.abs(yr) > 0.01) & (np.abs(yr) < 0.08))), "yaw")
        if use_causal_rel and "yaw_rate_rel" in arr_map:
            yrr = arr_map["yaw_rate_rel"][s:e]
            add(f"{scale_tag}_yaw_rate_rel_std", float(np.std(yrr)), "yaw")

    # 5. Course Variation
    if "course_var" in active:
        cv = arr_map["course_var"][s:e]
        _extract_channel_stats(cv, f"{scale_tag}_course", "course_var", feats, fmap, include_freq=include_freq, include_entropy=True, include_abs_level=True)
        add(f"{scale_tag}_course_spike_frac", float(np.mean(cv > 5.0)), "course_var")

    # 6. Cross-Signal Kinematic Couplings
    if "speed" in active and "acc_y_kf" in active:
        add(f"{scale_tag}_corr_spd_ay", _safe_corr(arr_map["speed"][s:e], arr_map["acc_y_kf"][s:e]), "acc_y_kf")
    if "speed" in active and "acc_x_kf" in active:
        add(f"{scale_tag}_corr_spd_ax", _safe_corr(arr_map["speed"][s:e], arr_map["acc_x_kf"][s:e]), "acc_x_kf")
    if "acc_x_kf" in active and "yaw" in active:
        add(f"{scale_tag}_corr_ax_yawr", _safe_corr(arr_map["acc_x_kf"][s:e], arr_map["yaw_rate"][s:e]), "yaw")
    if "speed" in active and "yaw" in active:
        spd_ms = np.clip(arr_map["speed"][s:e] / 3.6, 0.0, None)
        curv = np.abs(arr_map["yaw_rate"][s:e]) / (spd_ms + 1.0)
        add(f"{scale_tag}_curv_mean", float(np.mean(curv)), "yaw")
        add(f"{scale_tag}_curv_std", float(np.std(curv)), "yaw")
        add(f"{scale_tag}_curv_p95", float(np.percentile(curv, 95)), "yaw")

    return feats, fmap


def _get_sequence_channels(active_signals: List[str], use_causal_rel: bool) -> List[str]:
    """Select clean, physics-normalized sequence channels for the 1D-TCN / CNN / BiGRU."""
    ch: List[str] = []
    active = set(active_signals)
    if "speed" in active:
        ch.extend(["speed", "speed_accel"])
        if use_causal_rel:
            ch.append("speed_rel")
    for ax in ["acc_x", "acc_y", "acc_x_kf", "acc_y_kf", "acc_z_kf"]:
        if ax in active:
            ch.append(ax)
            if ax.endswith("_kf"):
                ch.append(f"jerk_{ax}")
                if use_causal_rel:
                    ch.append(f"{ax}_rel")
    if "roll" in active:
        ch.append("roll_rate")
    if "pitch" in active:
        ch.append("pitch_rate")
    if "yaw" in active:
        ch.append("yaw_rate")
        if use_causal_rel:
            ch.append("yaw_rate_rel")
    if "course_var" in active:
        ch.append("course_var")
    return ch


def build_window_dataset(
    full_df: pd.DataFrame,
    sensor_config: str = "Config_C",
    window_sec: int = 30,
    short_window_sec: Optional[int] = 10,
    stride_sec: int = 5,
    use_causal_rel: bool = True,
    use_kinematic_speed_fallback: bool = True,
    unwrap_yaw: bool = True,
    perturbation: Optional[Dict] = None,
    perturbation_drivers: Optional[List[str]] = None,
    seed: int = 42,
) -> WindowDataset:
    """
    Build strictly causal windowed tabular + sequence datasets across all 40 trips.
    - If `short_window_sec` is provided (e.g. 10s alongside 30s), computes Multi-Scale Dual-Horizon features!
    - Perturbation can be restricted to `perturbation_drivers` (so train stays clean while test driver is perturbed!).
    """
    active_signals = SENSOR_CONFIGS[sensor_config]
    rng = np.random.default_rng(seed)

    tab_rows: List[Dict[str, float]] = []
    seq_list: List[np.ndarray] = []
    y_soft_list: List[np.ndarray] = []
    y_hard_list: List[int] = []
    y_ent_list: List[float] = []
    y_tie_list: List[bool] = []
    drv_list: List[str] = []
    trip_list: List[int] = []
    ts_list: List[float] = []
    road_list: List[str] = []
    health_list: List[float] = []
    spd_audit_list: List[float] = []

    feature_signal_map: Dict[str, str] = {}
    seq_channels = _get_sequence_channels(active_signals, use_causal_rel=use_causal_rel)

    rel_source_cols = [c for c in ["speed", "acc_x_kf", "acc_y_kf", "acc_z_kf", "yaw_rate"] if (c in active_signals or (c == "yaw_rate" and "yaw" in active_signals))]

    for trip_uid, trip_raw in full_df.groupby("trip_uid", sort=True):
        trip_raw = trip_raw.reset_index(drop=True)
        drv = str(trip_raw["driver_id"].iloc[0])

        apply_pert = perturbation is not None and (
            perturbation_drivers is None or drv in perturbation_drivers
        )
        trip_pert, _ = apply_perturbations_to_trip(
            trip_raw, perturbation=perturbation if apply_pert else None, rng=rng
        )
        trip_clean, health_arr = causal_signal_guardian(
            trip_pert,
            use_kinematic_speed_fallback=use_kinematic_speed_fallback,
            unwrap_yaw=unwrap_yaw,
        )

        rel_df = (
            apply_causal_rolling_normalization(trip_clean, rel_source_cols, baseline_window=120, min_periods=15)
            if use_causal_rel
            else None
        )
        if rel_df is not None:
            for rc in rel_df.columns:
                trip_clean[rc] = rel_df[rc].to_numpy(dtype=np.float64)

        n = len(trip_clean)
        if n < window_sec:
            continue

        # Pre-extract numpy arrays once per trip (20x faster than DataFrame iloc slicing!)
        seq_mat = trip_clean[seq_channels].to_numpy(dtype=np.float32)
        arr_map: Dict[str, np.ndarray] = {
            col: trip_clean[col].to_numpy(dtype=np.float64)
            for col in trip_clean.columns
            if col not in ("driver_id", "road_type_audit")
        }
        L_all = trip_clean[["p_normal", "p_drowsy", "p_aggressive"]].to_numpy(dtype=np.float64)
        val_all = trip_clean["label_valid"].to_numpy(dtype=bool)
        tie_all = trip_clean["label_is_tie"].to_numpy(dtype=bool)
        ts_all = arr_map["timestamp"]
        road_all = trip_clean["road_type_audit"].to_numpy(dtype=object)
        raw_spd_all = trip_raw["speed"].to_numpy(dtype=np.float64)

        w_time_base = np.exp(np.linspace(-1.5, 0.0, window_sec))

        # Slide causally from end_idx = window_sec - 1 to n - 1
        for end_idx in range(window_sec - 1, n, stride_sec):
            start_idx = end_idx - window_sec + 1
            e = end_idx + 1

            L_win = L_all[start_idx:e]
            val_win = val_all[start_idx:e]
            if not val_win.any():
                continue

            w_time = w_time_base * val_win
            w_time /= w_time.sum()
            soft_vec = (L_win * w_time[:, None]).sum(axis=0)
            soft_sum = soft_vec.sum()
            if soft_sum <= 1e-9:
                continue
            soft_vec /= soft_sum

            end_is_tie = bool(tie_all[end_idx])
            end_soft = L_win[-1]
            if end_is_tie or end_soft.sum() <= 1e-9:
                hard_c = int(np.argmax(soft_vec))
            else:
                hard_c = int(np.argmax(end_soft))

            eps = 1e-12
            w_ent = float(-np.sum(soft_vec * np.log(np.clip(soft_vec, eps, 1.0))) / np.log(3.0))

            # Medium/Main-horizon features
            feats, fmap = _extract_window_features(
                arr_map,
                start_idx,
                e,
                active_signals=active_signals,
                scale_tag=f"w{window_sec}",
                include_freq=True,
                use_causal_rel=use_causal_rel,
            )

            # Optional Short-horizon features (Multi-Scale Dual-Horizon Innovation #7!)
            if short_window_sec is not None and short_window_sec < window_sec:
                s_start = end_idx - short_window_sec + 1
                s_feats, s_fmap = _extract_window_features(
                    arr_map,
                    s_start,
                    e,
                    active_signals=active_signals,
                    scale_tag=f"w{short_window_sec}",
                    include_freq=False,
                    use_causal_rel=use_causal_rel,
                )
                feats.update(s_feats)
                fmap.update(s_fmap)

                for base_k, grp in [
                    ("spd_std", "speed"),
                    ("acc_x_kf_std", "acc_x_kf"),
                    ("acc_y_kf_std", "acc_y_kf"),
                    ("yaw_rate_std", "yaw"),
                ]:
                    k_long = f"w{window_sec}_{base_k}"
                    k_short = f"w{short_window_sec}_{base_k}"
                    if k_long in feats and k_short in feats:
                        ratio_k = f"ms_ratio_{base_k}"
                        feats[ratio_k] = float(feats[k_short] / (feats[k_long] + 1e-4))
                        fmap[ratio_k] = grp

            if not feature_signal_map:
                feature_signal_map = fmap

            tab_rows.append(feats)
            seq_list.append(seq_mat[start_idx:e].T)  # (C, T)
            y_soft_list.append(soft_vec.astype(np.float32))
            y_hard_list.append(hard_c)
            y_ent_list.append(w_ent)
            y_tie_list.append(end_is_tie)
            drv_list.append(drv)
            trip_list.append(int(trip_uid))
            ts_list.append(float(ts_all[end_idx]))
            road_list.append(str(road_all[end_idx]))
            health_list.append(float(np.mean(health_arr[start_idx:e])))
            spd_audit_list.append(float(np.mean(raw_spd_all[start_idx:e])))

    feat_df = pd.DataFrame(tab_rows).fillna(0.0)
    feature_names = list(feat_df.columns)
    X_tab = feat_df.to_numpy(dtype=np.float32)
    X_seq = np.stack(seq_list, axis=0).astype(np.float32)

    return WindowDataset(
        X_tab=X_tab,
        feature_names=feature_names,
        feature_signal_map=feature_signal_map,
        X_seq=X_seq,
        seq_channel_names=seq_channels,
        y_soft=np.stack(y_soft_list, axis=0),
        y_hard=np.array(y_hard_list, dtype=np.int64),
        y_entropy=np.array(y_ent_list, dtype=np.float32),
        y_is_tie=np.array(y_tie_list, dtype=bool),
        driver_ids=np.array(drv_list),
        trip_uids=np.array(trip_list, dtype=np.int64),
        end_timestamps=np.array(ts_list, dtype=np.float64),
        road_types_audit=np.array(road_list),
        signal_health=np.array(health_list, dtype=np.float32),
        mean_speed_audit=np.array(spd_audit_list, dtype=np.float32),
    )
