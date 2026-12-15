"""
KMC-KinGuard (DMS-02) Interactive Software Prototype (PoC Demo)
Run with:
    streamlit run app/demo.py

Features:
- Strictly zero-leakage replay: loads the LODO model trained WITHOUT the selected driver!
- Simultaneous live display of all 7 required visual streams & all 8 required system outputs
- Real-time TreeSHAP feature & physical signal attribution for the current window
- Live Fault-Injection Panel (Noise N03, Speed Dropout N04 + Kinematic Fallback toggle,
  Accel Axis Drop N05, Amplitude Scaling N06) for interactive judge torture-testing!
- Decision history table with CSV export
"""

from __future__ import annotations
import sys
import time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import shap
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.preprocessing import load_all_trips
from src.features import build_window_dataset
from src.xai import explain_single_window_shap

RAW_DIR = ROOT / "data" / "raw"
BUNDLE_PATH = ROOT / "experiments" / "results" / "demo_lodo_bundle.joblib"
CLASS_NAMES = ["Normal", "Drowsy", "Aggressive"]
CLASS_COLORS = {"Normal": "#2A9D8F", "Drowsy": "#C1121F", "Aggressive": "#E9C46A"}


st.set_page_config(
    page_title="KMC-KinGuard | DMS-02 Non-Visual Driver Monitoring Demo",
    page_icon="🚗",
    layout="wide",
)


@st.cache_resource
def load_demo_assets():
    full_df = load_all_trips(RAW_DIR)
    bundle = joblib.load(BUNDLE_PATH)
    explainers = {
        drv: shap.TreeExplainer(m.lgbm.booster)
        for drv, m in bundle["lodo_models"].items()
    }
    return full_df, bundle, explainers


def run_trip_inference(
    full_df: pd.DataFrame,
    driver_id: str,
    trip_uid: int,
    model,
    perturbation: dict | None,
    use_kin_fallback: bool,
    use_hysteresis: bool,
    use_hmm: bool = True,
):
    trip_df = full_df[(full_df["driver_id"] == driver_id) & (full_df["trip_uid"] == trip_uid)].copy()
    ds = build_window_dataset(
        trip_df,
        sensor_config="Config_C",
        window_sec=30,
        short_window_sec=10,
        stride_sec=3,
        use_causal_rel=True,
        use_kinematic_speed_fallback=use_kin_fallback,
        unwrap_yaw=True,
        perturbation=perturbation,
        perturbation_drivers=[driver_id] if perturbation else None,
        seed=42,
    )
    out = model.predict_full(
        ds.X_tab,
        ds.X_seq,
        trip_uids=ds.trip_uids,
        signal_health=ds.signal_health,
        use_hysteresis=use_hysteresis,
        use_hmm=use_hmm,
    )
    return trip_df, ds, out


def main():
    st.title("🚗 KMC-KinGuard — سامانه هوشمند پایش غیردیداری وضعیت راننده (DMS-02)")
    st.caption(
        "نمونه اولیه نرم‌افزاری (PoC) رقابت هوش مصنوعی کرمان‌موتور | ارزیابی کاملاً بدون نشت (Unseen Driver LODO Model) روی CPU"
    )

    if not BUNDLE_PATH.exists():
        st.error(
            f"فایل مدل `{BUNDLE_PATH}` یافت نشد. لطفاً ابتدا اسکریپت `python experiments/run_all_benchmarks.py` را اجرا کنید."
        )
        return

    full_df, bundle, explainers = load_demo_assets()

    # ---------------- SIDEBAR CONTROLS ----------------
    st.sidebar.header("⚙️ تنظیمات بازپخش و آزمون زنده")
    drivers = sorted(bundle["lodo_models"].keys())
    selected_drv = st.sidebar.selectbox("۱. انتخاب راننده دیده‌نشده (Unseen Test Driver)", drivers, index=0)

    drv_trips = sorted(full_df[full_df["driver_id"] == selected_drv]["trip_uid"].unique().tolist())
    trip_labels = {}
    for tid in drv_trips:
        sub = full_df[full_df["trip_uid"] == tid]
        dom_cls = CLASS_NAMES[int(sub["hard_label"].mode().iloc[0])]
        road = str(sub["road_type_audit"].mode().iloc[0])
        drow_pct = 100.0 * float((sub["hard_label"] == 1).mean())
        trip_labels[tid] = f"Trip #{tid} | {road} | Drowsy={drow_pct:.0f}% ({len(sub)}s)"

    # Default to a trip with significant drowsy behavior for compelling demo
    default_idx = int(
        np.argmax([float((full_df[full_df["trip_uid"] == tid]["hard_label"] == 1).mean()) for tid in drv_trips])
    )
    selected_trip = st.sidebar.selectbox(
        "۲. انتخاب سفر (Trip)",
        drv_trips,
        index=default_idx,
        format_func=lambda x: trip_labels[x],
    )

    st.sidebar.markdown("---")
    st.sidebar.subheader("🧪 پنل تزریق اختلال زنده (Live Stress-Test)")
    acc_noise = st.sidebar.slider("نویز شتاب (N03 — Gs)", 0.0, 0.050, 0.0, 0.005, format="%.3f")
    spd_drop = st.sidebar.slider("قطع موقت حسگر سرعت (N04 — %)", 0, 50, 0, 5) / 100.0
    drop_axis = st.sidebar.selectbox("حذف محور شتاب (N05)", ["None", "X", "Y", "Z"], index=0)
    scale_fac = st.sidebar.slider("تغییر دامنه سیگنال (N06 — Scale)", 0.70, 1.40, 1.00, 0.05)

    st.sidebar.markdown("---")
    st.sidebar.subheader("🛡️ تنظیمات سامانه ایمنی (KMC-KinGuard v2)")
    use_kin_fb = st.sidebar.checkbox("بازسازی فیزیکی سرعت (Kinematic Fallback)", value=True)
    use_hyst = st.sidebar.checkbox("ماشین حالت هشدار با هیسترزیس (HMI)", value=True)
    use_hmm = st.sidebar.checkbox("فیلتر علی Forward-HMM (مدل مارکوف)", value=True)

    pert = {}
    if acc_noise > 0:
        pert["acc_noise_std"] = acc_noise
    if spd_drop > 0:
        pert["speed_dropout_frac"] = spd_drop
    if drop_axis != "None":
        pert["drop_accel_axis"] = drop_axis.lower()
    if abs(scale_fac - 1.0) > 1e-3:
        pert["scale_factor"] = scale_fac
    pert_arg = pert if pert else None

    model = bundle["lodo_models"][selected_drv]
    t0 = time.perf_counter()
    trip_df, ds, out = run_trip_inference(
        full_df, selected_drv, selected_trip, model, pert_arg, use_kin_fb, use_hyst, use_hmm
    )
    total_ms = (time.perf_counter() - t0) * 1000.0
    n_win = len(ds.y_hard)

    # Timeline scrubber
    st.sidebar.markdown("---")
    cur_idx = st.sidebar.slider("⏱️ موقعیت زمانی بازپخش (پنجره)", 0, n_win - 1, min(n_win // 2, n_win - 1))

    # ---------------- CURRENT WINDOW OUTPUTS (ALL 8 MANDATORY OUTPUTS) ----------------
    probs_now = out["smooth_probs"][cur_idx]
    pred_cls = int(out["pred"][cur_idx])
    true_cls = int(ds.y_hard[cur_idx])
    unc_now = float(out["uncertainty"][cur_idx])
    ale_now = float(out["aleatoric"][cur_idx])
    epi_now = float(out["epistemic_js"][cur_idx])
    ood_now = float(out["ood_score"][cur_idx])
    warn_now = str(out["warning_status"][cur_idx])
    ms_win = float(out["ms_per_window"][0])
    health_now = float(ds.signal_health[cur_idx])
    cur_ts = float(ds.end_timestamps[cur_idx])

    # Status Banner
    if "CRITICAL" in warn_now:
        st.error(f"🚨 **{warn_now}** | زمان سفر: `{cur_ts:.0f}s` | وضعیت مرجع: `{CLASS_NAMES[true_cls]}` | سلامت حسگر: `{health_now*100:.0f}%`")
    elif "Pre-Warning" in warn_now or "Aggressive" in warn_now:
        st.warning(f"⚠️ **{warn_now}** | زمان سفر: `{cur_ts:.0f}s` | وضعیت مرجع: `{CLASS_NAMES[true_cls]}` | سلامت حسگر: `{health_now*100:.0f}%`")
    elif "Uncertain" in warn_now:
        st.info(f"❓ **{warn_now}** | زمان سفر: `{cur_ts:.0f}s` | عدم قطعیت بالا — تصمیم محتاطانه | سلامت حسگر: `{health_now*100:.0f}%`")
    else:
        st.success(f"✅ **{warn_now}** | زمان سفر: `{cur_ts:.0f}s` | وضعیت مرجع: `{CLASS_NAMES[true_cls]}` | سلامت حسگر: `{health_now*100:.0f}%`")

    # 8 KPI Metric Cards
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Normal Prob", f"{probs_now[0]*100:.1f}%")
    c2.metric("Drowsy Prob", f"{probs_now[1]*100:.1f}%")
    c3.metric("Aggressive Prob", f"{probs_now[2]*100:.1f}%")
    c4.metric("Driver Behavior", CLASS_NAMES[pred_cls])
    c5.metric("Prediction Uncertainty", f"{unc_now*100:.1f}%", delta=f"Ale:{ale_now:.2f} | Epi:{epi_now:.2f}")
    c6.metric("Inference Time (CPU)", f"{ms_win:.2f} ms/win")

    # ---------------- MAIN TELEMETRY + PROBABILITY + UNCERTAINTY CHARTS ----------------
    col_left, col_right = st.columns([1.65, 1.0])

    with col_left:
        # 1. Vehicle Speed & 3-Axis Acceleration up to current timestamp
        t_raw = trip_df["timestamp"].to_numpy()
        fig_tel = make_subplots(
            rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.06,
            subplot_titles=(
                "تغییرات سرعت خودرو (km/h) و پنجره فعلی",
                "شتاب سه‌محوره فیلترشده (Acc X/Y/Z — Gs)",
                "احتمال ۳ کلاس رفتاری و عدم قطعیت مدل در طول سفر",
            ),
        )
        fig_tel.add_trace(
            go.Scatter(x=t_raw, y=trip_df["speed"], name="Speed (km/h)", line=dict(color="#1B4965", width=2)),
            row=1, col=1,
        )
        fig_tel.add_trace(
            go.Scatter(x=t_raw, y=trip_df["acc_x_kf"], name="Acc X (KF)", line=dict(color="#2A9D8F", width=1.4)),
            row=2, col=1,
        )
        fig_tel.add_trace(
            go.Scatter(x=t_raw, y=trip_df["acc_y_kf"], name="Acc Y (KF)", line=dict(color="#E07A5F", width=1.4)),
            row=2, col=1,
        )
        fig_tel.add_trace(
            go.Scatter(x=t_raw, y=trip_df["acc_z_kf"], name="Acc Z (KF)", line=dict(color="#6A4C93", width=1.2)),
            row=2, col=1,
        )

        ts_w = ds.end_timestamps
        fig_tel.add_trace(
            go.Scatter(x=ts_w, y=out["smooth_probs"][:, 0], name="P(Normal)", line=dict(color="#2A9D8F", width=1.8)),
            row=3, col=1,
        )
        fig_tel.add_trace(
            go.Scatter(x=ts_w, y=out["smooth_probs"][:, 1], name="P(Drowsy)", line=dict(color="#C1121F", width=2.4)),
            row=3, col=1,
        )
        fig_tel.add_trace(
            go.Scatter(x=ts_w, y=out["smooth_probs"][:, 2], name="P(Aggressive)", line=dict(color="#E9C46A", width=1.8)),
            row=3, col=1,
        )
        fig_tel.add_trace(
            go.Scatter(x=ts_w, y=out["uncertainty"], name="Uncertainty", line=dict(color="#5C677D", width=1.5, dash="dot")),
            row=3, col=1,
        )

        # Highlight current 30-second causal window
        for r in [1, 2, 3]:
            fig_tel.add_vrect(
                x0=max(t_raw[0], cur_ts - 30.0), x1=cur_ts,
                fillcolor="rgba(193, 18, 31, 0.14)", line_width=0, row=r, col=1,
            )
            fig_tel.add_vline(x=cur_ts, line_color="#C1121F", line_width=2, row=r, col=1)

        fig_tel.update_layout(height=640, margin=dict(l=30, r=20, t=40, b=20), legend=dict(orientation="h", y=-0.08))
        st.plotly_chart(fig_tel, width="stretch")

    with col_right:
        # Live Local TreeSHAP Explanation for the Current Window
        st.subheader("🔍 توضیح‌پذیری لحظه‌ای (Live XAI — TreeSHAP)")
        top_feats, sig_pct = explain_single_window_shap(
            explainers[selected_drv],
            ds.X_tab[cur_idx],
            ds.feature_names,
            ds.feature_signal_map,
            pred_class=pred_cls,
            top_k=7,
        )
        f_names = [f[0] for f in top_feats][::-1]
        f_vals = [f[1] for f in top_feats][::-1]
        f_cols = ["#C1121F" if v > 0 else "#2A9D8F" for v in f_vals]

        fig_shap = go.Figure(
            go.Bar(x=f_vals, y=f_names, orientation="h", marker_color=f_cols)
        )
        fig_shap.update_layout(
            title=f"ویژگی‌های مؤثر بر کلاس '{CLASS_NAMES[pred_cls]}' (تأثیر محلی SHAP)",
            xaxis_title="SHAP Contribution (+ افزایش احتمال / - کاهش)",
            height=290,
            margin=dict(l=10, r=10, t=38, b=25),
        )
        st.plotly_chart(fig_shap, width="stretch")

        # Physical Signal Share Bar
        top_sigs = list(sig_pct.items())[:6]
        fig_sig = go.Figure(
            go.Bar(
                x=[v for _, v in top_sigs],
                y=[k for k, _ in top_sigs],
                orientation="h",
                marker_color="#1B4965",
            )
        )
        fig_sig.update_layout(
            title="سهم هر سیگنال فیزیکی خودرو در تصمیم فعلی (%)",
            xaxis_title="سهم نسبی (%)",
            height=240,
            margin=dict(l=10, r=10, t=35, b=20),
            yaxis=dict(autorange="reversed"),
        )
        st.plotly_chart(fig_sig, width="stretch")

        # Uncertainty Breakdown
        st.markdown(
            f"**تفکیک عدم قطعیت لحظه‌ای:** Aleatoric=`{ale_now:.2f}` | Epistemic (Branch Disagreement)=`{epi_now:.2f}` | OOD=`{ood_now:.2f}`"
        )

    # ---------------- DECISION HISTORY TABLE ----------------
    st.markdown("---")
    st.subheader("📋 تاریخچه تصمیمات و هشدارهای مدل در طول سفر")
    hist_df = pd.DataFrame({
        "Time (s)": np.round(ds.end_timestamps, 1),
        "Normal Prob": np.round(out["smooth_probs"][:, 0], 3),
        "Drowsy Prob": np.round(out["smooth_probs"][:, 1], 3),
        "Aggressive Prob": np.round(out["smooth_probs"][:, 2], 3),
        "Predicted": [CLASS_NAMES[c] for c in out["pred"]],
        "Reference (Weak)": [CLASS_NAMES[c] for c in ds.y_hard],
        "Uncertainty": np.round(out["uncertainty"], 3),
        "Warning Status": out["warning_status"],
        "Sensor Health": np.round(ds.signal_health, 2),
    })
    st.dataframe(hist_df.iloc[max(0, cur_idx - 15) : cur_idx + 1].iloc[::-1], width="stretch", height=230)

    csv_bytes = hist_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="⬇️ دانلود گزارش کامل تصمیمات این سفر (CSV)",
        data=csv_bytes,
        file_name=f"kmc_kinguard_{selected_drv}_trip{selected_trip}.csv",
        mime="text/csv",
    )


if __name__ == "__main__":
    main()
