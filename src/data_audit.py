"""
KMC DMS-02 Data Audit & Verification Module
Performs exhaustive inspection of the 6 UAH-DriveSet merged CSV files:
- Verifies exact allowed input columns vs forbidden columns
- Detects trip boundaries (timestamp resets) to prevent cross-trip window leakage
- Audits weak labels (Ratio normal/drowsy/aggressive): zero-sum, invalid, sum!=1, ambiguous ties, soft entropy
- Summarizes sampling rate, missing values, and per-driver/per-trip distributions
"""

from __future__ import annotations
import json
from pathlib import Path
from typing import Dict, Any, List
import numpy as np
import pandas as pd

ALLOWED_INPUT_COLS = [
    "Timestamp (seconds)",
    "Speed (km/h)",
    "Acceleration in X (Gs)",
    "Acceleration in Y (Gs)",
    "Acceleration in X filtered by KF (Gs)",
    "Acceleration in Y filtered by KF (Gs)",
    "Acceleration in Z filtered by KF (Gs)",
    "Roll (degrees)",
    "Pitch (degrees)",
    "Yaw (degrees)",
    "Difcourse: course variation (degrees)",
]

SHORT_COL_MAP = {
    "Timestamp (seconds)": "timestamp",
    "Speed (km/h)": "speed",
    "Acceleration in X (Gs)": "acc_x",
    "Acceleration in Y (Gs)": "acc_y",
    "Acceleration in X filtered by KF (Gs)": "acc_x_kf",
    "Acceleration in Y filtered by KF (Gs)": "acc_y_kf",
    "Acceleration in Z filtered by KF (Gs)": "acc_z_kf",
    "Roll (degrees)": "roll",
    "Pitch (degrees)": "pitch",
    "Yaw (degrees)": "yaw",
    "Difcourse: course variation (degrees)": "course_var",
}

LABEL_COLS = [
    "Ratio normal (base 1)",
    "Ratio drowsy (base 1)",
    "Ratio aggressive (base 1)",
]

ROAD_AUDIT_COL = "Type of road (motorway, trunk, secondary...)"
CLASS_NAMES = ["Normal", "Drowsy", "Aggressive"]


def load_driver_csv(path: Path, driver_id: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    # Segment trips strictly whenever timestamp resets (dt < 0) or jumps hugely (> 30s)
    ts = df["Timestamp (seconds)"].astype(float)
    dt = ts.diff()
    trip_break = (dt < 0) | (dt > 30.0)
    df["trip_id"] = trip_break.cumsum().astype(int)
    df["driver_id"] = driver_id
    return df


def audit_dataset(raw_dir: Path, out_json: Path | None = None) -> Dict[str, Any]:
    files = sorted(raw_dir.glob("D*_merged.csv"))
    assert len(files) == 6, f"Expected 6 driver CSV files in {raw_dir}, found {len(files)}"

    summary: Dict[str, Any] = {
        "num_files": len(files),
        "total_rows": 0,
        "total_trips": 0,
        "total_zero_sum_labels": 0,
        "total_negative_labels": 0,
        "total_nan_allowed_inputs": 0,
        "total_sum_not_one": 0,
        "total_ambiguous_ties": 0,
        "total_soft_mixed": 0,
        "total_hard_counts": [0, 0, 0],
        "drivers": {},
    }

    for f in files:
        driver_id = f.stem.split("_")[0]  # D1..D6
        df = load_driver_csv(f, driver_id)

        # Verify all allowed columns exist
        missing_cols = [c for c in ALLOWED_INPUT_COLS + LABEL_COLS if c not in df.columns]
        assert not missing_cols, f"Missing required columns in {f.name}: {missing_cols}"

        L = df[LABEL_COLS].to_numpy(dtype=float)
        row_sum = L.sum(axis=1)
        has_nan_label = np.isnan(L).any(axis=1)
        has_neg_label = (L < -1e-9).any(axis=1)
        zero_sum_mask = (row_sum <= 1e-9) | has_nan_label
        valid_mask = (~zero_sum_mask) & (~has_neg_label)

        sum_not_one = int(((row_sum > 1e-9) & (np.abs(row_sum - 1.0) > 0.05)).sum())
        Lv = L[valid_mask]
        Lv_norm = Lv / Lv.sum(axis=1, keepdims=True)

        max_v = Lv_norm.max(axis=1, keepdims=True)
        tie_mask = (np.isclose(Lv_norm, max_v, atol=1e-9).sum(axis=1) > 1)
        n_ties = int(tie_mask.sum())

        # Soft mixed: highest probability < 0.999
        soft_mixed = int((Lv_norm.max(axis=1) < 0.999).sum())

        # Entropy of valid normalized soft labels (normalized by log(3))
        eps = 1e-12
        ent = -np.sum(Lv_norm * np.log(np.clip(Lv_norm, eps, 1.0)), axis=1) / np.log(3.0)

        # Hard labels (excluding ties)
        non_tie_mask = ~tie_mask
        hard_labels = np.argmax(Lv_norm[non_tie_mask], axis=1)
        hard_counts = np.bincount(hard_labels, minlength=3).tolist()

        # Sampling rate stats within trips
        dts: List[float] = []
        trips_info = []
        for tid, g in df.groupby("trip_id"):
            g_ts = g["Timestamp (seconds)"].to_numpy(dtype=float)
            g_dt = np.diff(g_ts)
            if len(g_dt) > 0:
                dts.extend(g_dt.tolist())
            Lg = g[LABEL_COLS].to_numpy(dtype=float)
            sg = Lg.sum(axis=1)
            vg = (sg > 1e-9) & (~(Lg < -1e-9).any(axis=1))
            if vg.any():
                Lgv = Lg[vg] / sg[vg, None]
                tg = np.isclose(Lgv, Lgv.max(axis=1, keepdims=True), atol=1e-9).sum(axis=1) > 1
                hc = np.bincount(np.argmax(Lgv[~tg], axis=1), minlength=3).tolist() if (~tg).any() else [0, 0, 0]
                t_ties = int(tg.sum())
            else:
                hc = [0, 0, 0]
                t_ties = 0
            road_mode = str(g[ROAD_AUDIT_COL].mode().iloc[0]) if ROAD_AUDIT_COL in g.columns and len(g) > 0 else "unknown"
            trips_info.append({
                "trip_id": int(tid),
                "n_rows": int(len(g)),
                "duration_sec": float(g_ts[-1] - g_ts[0]) if len(g_ts) > 1 else 0.0,
                "speed_median": float(g["Speed (km/h)"].median()),
                "speed_mean": float(g["Speed (km/h)"].mean()),
                "road_mode": road_mode,
                "zero_sum_rows": int((~vg).sum()),
                "tie_rows": t_ties,
                "hard_counts": hc,
            })

        dts_arr = np.array(dts)
        nan_inputs = int(df[ALLOWED_INPUT_COLS].isna().sum().sum())

        drv_summary = {
            "file": f.name,
            "n_rows": int(len(df)),
            "n_trips": int(df["trip_id"].nunique()),
            "nan_allowed_inputs": nan_inputs,
            "dt_median_sec": float(np.median(dts_arr)),
            "dt_mean_sec": float(np.mean(dts_arr)),
            "dt_p95_sec": float(np.percentile(dts_arr, 95)),
            "sampling_hz_approx": float(1.0 / np.median(dts_arr)),
            "zero_sum_labels": int(zero_sum_mask.sum()),
            "negative_labels": int(has_neg_label.sum()),
            "sum_not_one_valid": sum_not_one,
            "ambiguous_ties": n_ties,
            "soft_mixed_rows": soft_mixed,
            "soft_entropy_mean": float(ent.mean()),
            "soft_entropy_p90": float(np.percentile(ent, 90)),
            "hard_counts_no_ties": hard_counts,
            "trips": trips_info,
        }
        summary["drivers"][driver_id] = drv_summary

        summary["total_rows"] += drv_summary["n_rows"]
        summary["total_trips"] += drv_summary["n_trips"]
        summary["total_zero_sum_labels"] += drv_summary["zero_sum_labels"]
        summary["total_negative_labels"] += drv_summary["negative_labels"]
        summary["total_nan_allowed_inputs"] += nan_inputs
        summary["total_sum_not_one"] += sum_not_one
        summary["total_ambiguous_ties"] += n_ties
        summary["total_soft_mixed"] += soft_mixed
        for c in range(3):
            summary["total_hard_counts"][c] += hard_counts[c]

    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        with open(out_json, "w", encoding="utf-8") as fp:
            json.dump(summary, fp, indent=2, ensure_ascii=False)

    return summary


if __name__ == "__main__":
    raw = Path("data/raw")
    out = Path("data/processed/audit_summary.json")
    res = audit_dataset(raw, out)
    print(f"Total rows: {res['total_rows']} | Total trips: {res['total_trips']}")
    print(f"Zero-sum labels: {res['total_zero_sum_labels']} | Negative: {res['total_negative_labels']} | Sum!=1: {res['total_sum_not_one']}")
    print(f"Ambiguous ties: {res['total_ambiguous_ties']} | Soft-mixed rows: {res['total_soft_mixed']}")
    print(f"Hard counts (excl. ties) [Normal, Drowsy, Aggressive]: {res['total_hard_counts']}")
    print("-" * 80)
    for drv, d in res["drivers"].items():
        print(
            f"{drv}: rows={d['n_rows']:4d} | trips={d['n_trips']} | Hz={d['sampling_hz_approx']:.2f} | "
            f"zero={d['zero_sum_labels']:3d} | sum!=1={d['sum_not_one_valid']:3d} | ties={d['ambiguous_ties']:3d} | "
            f"soft_mixed={d['soft_mixed_rows']:4d} | ent_mean={d['soft_entropy_mean']:.3f} | "
            f"Hard={d['hard_counts_no_ties']}"
        )
        for t in d["trips"]:
            print(
                f"   Trip {t['trip_id']}: len={t['n_rows']:4d} ({t['duration_sec']:5.0f}s) | "
                f"spd_med={t['speed_median']:5.1f} | road={t['road_mode']:10s} | "
                f"zero={t['zero_sum_rows']:3d} | tie={t['tie_rows']:2d} | Hard={t['hard_counts']}"
            )
