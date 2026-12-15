# KMC-KinGuard — Non-Visual Driver State Monitoring System (DMS-02)

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Causal%201D--TCN-ee4c2c.svg)](https://pytorch.org/)
[![ONNX Runtime](https://img.shields.io/badge/ONNX-104%20KB%20Edge%20Model-005CED.svg)](https://onnxruntime.ai/)
[![Streamlit](https://img.shields.io/badge/Demo-Streamlit%20%2B%20Plotly-FF4B4B.svg)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

An end-to-end, **camera-free (non-visual) Driver Monitoring System (DMS)** that detects **Normal**, **Drowsy**, and **Aggressive** driving states strictly from vehicle kinematic and inertial sensor signals (`UAH-DriveSet`, 1 Hz). Designed and built for the **Kerman Motor AI Competition (Challenge DMS-02)** with a focus on strict zero-leakage cross-driver generalization, physics-informed fallback under sensor faults, calibrated uncertainty quantification, faithful explainability (`TreeSHAP`), and ultra-low-latency CPU/ECU deployment.

---

## Key Highlights

- **Strict Leave-One-Driver-Out (LODO) Generalization:** Eliminates temporal and driver-identity data leakage (`40` trips across `6` unseen drivers, `30,929` 1-Hz samples), achieving **0.6091 Macro-F1**, **0.6409 Balanced Accuracy**, and **0.8220 Macro AUROC** — outperforming all 8 classical, GBDT, and deep sequence baselines.
- **Physics-Informed Signal Processing & Fault Resilience:** Implements causal yaw-angle unwrapping, multi-scale (`10s + 30s`) kinematic/jerk/entropy/1-Hz FFT spectral features, and a **kinematic speed reconstruction fallback** that maintains system stability during 25% speed-sensor dropouts.
- **Weak & Noisy Soft-Label Learning:** Handles ambiguous human/fuzzy annotations (`96.5%` soft-mixed frames) via **Symmetric Cross-Entropy (SCE)**, **entropy-weighted training**, and **Confident Learning** pruning.
- **Calibrated Uncertainty & Safety-Aware HMI:** Combines temperature scaling (**ECE = 0.0347** on raw probabilities), dual aleatoric/epistemic uncertainty (`AURC = 0.2165`), a **Causal Forward-HMM** filter, and an **HMI Hysteresis State Machine** that lifts Drowsy Recall from `31.8%` to `40.5%` while capping False Alarm Rate at `8.5%`.
- **12-Scenario Stress-Testing (`N01`–`N12`):** Automated zero-leakage robustness suite covering additive IMU noise, speed dropout, accelerometer axis loss, amplitude/bias drift, reduced training data, label noise, severe class imbalance, 5 ECU sensor configurations, ambiguous labels, and compound perturbations.
- **Faithful Explainability (XAI):** Real-time **TreeSHAP** feature and physical-signal attribution verified via **Faithfulness Deletion AUC** (`+0.1402` gap over random deletion) plus anti-shortcut auditing.
- **Edge-Ready CPU Deployment:** Full dual-branch inference runs in **0.112 ms/window on CPU** (`2.07 MB` production bundle; Causal Dilated 1D-TCN exported to **104.1 KB ONNX**, `40,506` parameters).

---

## System Architecture

```mermaid
flowchart LR
    A["Vehicle IMU & Speed<br/>(1 Hz Kinematics)"] --> B["Causal Preprocessing<br/>Yaw Unwrap · Kinematic Fallback · Causal Z-Score"]
    B --> C1["Tabular Branch<br/>Multi-Scale (10s+30s) Kinematic, Jerk, Entropy & FFT"]
    B --> C2["Sequence Branch<br/>Causal 30s Multi-Channel Tensor"]
    C1 --> D1["Soft-SCE LightGBM<br/>+ Entropy-Weighted CatBoost"]
    C2 --> D2["Causal Dilated 1D-TCN<br/>+ Attention + Deep CORAL (ONNX)"]
    D1 --> E["KMC-KinGuard<br/>Dual-Branch Robust Fusion"]
    D2 --> E
    E --> F["Temperature Calibration<br/>& Dual Uncertainty (Aleatoric + Epistemic)"]
    F --> G["Causal Forward-HMM<br/>+ HMI Hysteresis State Machine"]
    G --> H["Safety Alerts, Risk-Coverage<br/>& Real-Time TreeSHAP XAI"]
```

---

## Benchmark Results (Strict 6-Fold LODO)

All 9 models are evaluated on strictly unseen drivers (zero driver or window overlap between train and test splits) on CPU:

| Model | Macro-F1 | Balanced Acc | Macro AUROC | Worst-Driver F1 | CPU Latency (ms/win) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 1. Rule-Based Heuristic | 0.3495 | 0.3536 | 0.5365 | 0.2596 | 0.001 |
| 2. Logistic Regression (Hard) | 0.5243 | 0.5943 | 0.7444 | 0.4743 | 0.003 |
| 3. Random Forest (Hard) | 0.5184 | 0.5153 | 0.7833 | 0.4818 | 0.038 |
| 4. LightGBM (Soft-SCE + CL) | 0.5640 | 0.5765 | 0.7861 | 0.5080 | 0.015 |
| 5. CatBoost (Entropy-Weighted) | 0.5622 | 0.5790 | 0.7836 | 0.5062 | 0.005 |
| 6. 1D-CNN Baseline | 0.5303 | 0.6134 | 0.7757 | 0.4705 | 0.013 |
| 7. Causal GRU (Saleh Baseline) | 0.5444 | 0.6249 | 0.7800 | 0.4861 | 0.062 |
| 8. Causal Dilated 1D-TCN + CORAL | 0.5273 | 0.6195 | 0.7749 | 0.4522 | 0.079 |
| **9. KMC-KinGuard (Proposed Fusion)** | **0.6091** | **0.6409** | **0.8220** | **0.5098** | **0.112** |

> **Calibration & Safety Layer:** Prior to HMI hysteresis, KMC-KinGuard achieves **ECE = 0.0347** and **Soft-Brier = 0.1540**. Applying the Causal Forward-HMM + HMI hysteresis decision layer increases Macro-F1 from `0.5853` to `0.6091`, Balanced Accuracy from `0.6079` to `0.6409`, and Drowsy Recall from `31.8%` to `40.5%` (at `8.5%` Drowsy FAR).

---

## 12-Scenario Robustness & Stress-Test Suite (`N01`–`N12`)

| Scenario | Stress Condition Evaluated |
| :--- | :--- |
| **N01** | Clean overall performance benchmark |
| **N02** | Cross-driver generalization (6-fold LODO) |
| **N03** | Additive accelerometer Gaussian noise (`0.005G` / `0.012G` / `0.025G`) |
| **N04** | `25%` speed-sensor dropout (forward-fill vs. kinematic speed reconstruction fallback) |
| **N05** | Complete loss of individual accelerometer axes (`X`, `Y`, or `Z`) |
| **N06** | Sensor amplitude scaling (`0.75x`, `1.30x`) & multiplicative + bias drift |
| **N07** | Reduced training data (`75%`, `50%`, `25%`, `10%`) |
| **N08** | Corrupted training labels (`10%`, `20%`, `30%` label noise) |
| **N09** | Severe minority class imbalance (`50%` and `25%` Drowsy retention) |
| **N10** | 5 ECU sensor-configuration trade-offs (`Config_A`..`Config_E_Optimal` Pareto frontier) |
| **N11** | High-entropy ambiguous frames & uncertainty-gated Risk-Coverage (`85%` coverage) |
| **N12** | Compound simultaneous sensor faults & domain shifts |

---

## Visual Highlights

### Model Benchmarks & 12-Scenario Robustness
<p align="center">
  <img src="experiments/results/figures/fig07_model_benchmarks.png" alt="Model Benchmarks" width="49%" />
  <img src="experiments/results/figures/fig14_scenario_radar_summary.png" alt="12-Scenario Robustness Radar" width="49%" />
</p>

### Explainability (TreeSHAP) & Interactive PoC Dashboard
<p align="center">
  <img src="experiments/results/figures/fig17_xai_top_features_and_signals.png" alt="TreeSHAP Feature Attribution" width="49%" />
  <img src="docs/demo_screenshots/demo_03_fault_injection.png" alt="Streamlit Live Fault Injection Demo" width="49%" />
</p>

> All 20 publication-grade (300 DPI) diagnostic, ablation, calibration, stress-test, XAI, and error-forensics figures are available in [`experiments/results/figures/`](experiments/results/figures/).

---

## Repository Structure

```text
kmc-competition/
├── README.md                          # Project overview, benchmarks, architecture & quickstart
├── LICENSE                            # MIT License
├── requirements.txt                   # CPU-only Python dependencies
├── app/
│   └── demo.py                        # Interactive Streamlit PoC (unseen LODO replay, live fault injection, TreeSHAP)
├── src/
│   ├── data_audit.py                  # Schema audit, trip segmentation, soft-label entropy & tie checks
│   ├── preprocessing.py               # Causal cleaning, yaw unwrapping, kinematic speed fallback, causal normalization
│   ├── features.py                    # Multi-scale (10s+30s) kinematic, jerk, entropy, 1-Hz FFT/PSD & sequence builder
│   ├── labels.py                      # Soft-KL, Symmetric Cross-Entropy, entropy weighting & Confident Learning
│   ├── metrics.py                     # 12 evaluation metrics + Risk-Coverage (AURC)
│   ├── uncertainty.py                 # Temperature scaling, dual uncertainty, Forward-HMM & HMI hysteresis
│   ├── xai.py                         # TreeSHAP, temporal attention, faithfulness deletion & anti-shortcut audit
│   ├── scenarios.py                   # Automated zero-leakage 12-scenario stress-test engine (N01–N12)
│   └── models/
│       ├── baselines.py               # Rule-based heuristic, Logistic Regression, Random Forest
│       ├── gbdt_models.py             # Soft-SCE / CL LightGBM & Entropy-Weighted CatBoost
│       ├── deep_models.py             # 1D-CNN, Causal GRU, Causal Dilated 1D-TCN + Attention + Deep CORAL + ONNX
│       └── fusion_system.py           # KMC-KinGuard dual-branch robust fusion architecture
├── experiments/
│   ├── run_all_benchmarks.py          # Full reproducible pipeline (audit, ablations, 9 models, N01–N12, XAI, ONNX)
│   ├── generate_plots.py              # Automated 20-figure 300-DPI visualization generator
│   └── results/
│       ├── all_results.json           # Complete numerical results for all benchmarks, ablations & scenarios
│       ├── demo_lodo_bundle.joblib    # Pre-trained 6-fold LODO bundle for instant Streamlit demo execution
│       ├── kinguard_production.joblib # Lightweight production KMC-KinGuard bundle (2.07 MB)
│       ├── kinguard_tcn_branch.onnx   # Edge-ready ONNX Causal Dilated 1D-TCN branch (104.1 KB)
│       └── figures/                   # 20 publication-quality figures (fig01–fig20)
├── data/
│   ├── raw/                           # Processed UAH-DriveSet driver CSVs (D1_merged.csv – D6_merged.csv)
│   └── processed/
│       └── audit_summary.json         # Complete dataset & weak-label audit summary
└── docs/
    ├── KMC_DMS02_Technical_Report.pdf # Full technical report (Persian)
    └── demo_screenshots/              # High-resolution screenshots of the Streamlit PoC
```

---

## Quickstart (CPU-Only)

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Launch the Interactive PoC Dashboard (Instant Run)
Pre-trained LODO models are included so you can immediately replay unseen-driver trips, inspect real-time **TreeSHAP** attributions, and inject live sensor faults (`N03`–`N06`):
```bash
streamlit run app/demo.py
```

### 3. Reproduce All Benchmarks, 12 Scenarios, ONNX Export & 20 Figures
```bash
python experiments/run_all_benchmarks.py
python experiments/generate_plots.py
```

---

## Technical Documentation

- Full Technical Report (Persian): [`docs/KMC_DMS02_Technical_Report.pdf`](docs/KMC_DMS02_Technical_Report.pdf)
- Dataset Reference: [UAH-DriveSet](http://www.robesafe.uah.es/personal/eduardo.romera/uah-driveset/) (Romera et al., IEEE ITSC 2016)

---

## Author

**Mostafa Sorkhi** — AI / ML Engineer (Automotive Data Analytics & Intelligent Vehicle Systems)  
- GitHub: [github.com/Msorkhi97](https://github.com/Msorkhi97)  
- LinkedIn: [linkedin.com/in/mostafa-sorkhi](https://www.linkedin.com/in/mostafa-sorkhi)  
- Email: Msorkhi97@gmail.com
