# Independent Technical Audit Report

**Project:** `HMM_Anomaly_Detector`  
**Workspace:** `d:\project\chat\HMM_Anomaly_Detector_Complete\HMM_Anomaly_Detector`  
**Audit Date:** 2026-11-30  
**Environment Verified:** Python `3.11.18` (`.venv`), `numpy==2.4.6`, `pandas==3.1.1`, `matplotlib==3.11.2`, `scikit-learn==1.9.1`, `hmmlearn==0.3.3`

---

## 1. Executive Summary

An independent end-to-end technical audit was performed on the `HMM_Anomaly_Detector` project covering source code, datasets, dependencies, model theory, numerical stability, reproducibility, output artifacts, and documentation.

All pipeline stages—deterministic normal-only training, `StandardScaler` preprocessing, `GaussianHMM` EM fitting, BIC state-count selection, normal-window lower-tail threshold calibration, sliding-window detection with logical-OR sample aggregation, visualization, and confusion-matrix evaluation—were independently verified and reproduced without runtime errors or convergence warnings.

---

## 2. Phase 1 – Project & Dataset Inspection

### 2.1 File Inventory Audited
- `requirements.txt` (`numpy>=1.24`, `pandas>=2.0`, `matplotlib>=3.7`, `scikit-learn>=1.3`, `hmmlearn>=0.3.2`)
- `generate_data.py` (66 lines)
- `hmm_model.py` (67 lines)
- `anomaly_detector.py` (70 lines)
- `visualization.py` (57 lines)
- `main.py` (71 lines)
- `README.md` (64 lines), `REPORT.md` (99 lines), `PROJECT_CONTENTS.txt` (12 lines)
- `data/train_normal.csv`, `data/test_stream.csv`
- `results/summary.json`, `results/model_selection.csv`, `results/window_scores.csv`, `results/detection_results.csv`, `results/anomaly_detection.png`, `results/model_selection.png`

### 2.2 Dataset Integrity & Determinism
Independent script inspection confirmed:
- `data/train_normal.csv`: `(6000, 3)` (`timestamp`, `vibration`, `temperature_delta`), `0` nulls, strictly monotonic timestamps `0..5999`.
- `data/test_stream.csv`: `(4200, 4)` (`timestamp`, `vibration`, `temperature_delta`, `is_anomaly`), `0` nulls, strictly monotonic timestamps `0..4199`, `625` positive anomaly labels (`14.88%`).
- Both CSV files match `generate_data.py` (`np.random.default_rng(42)`) within `1e-12` floating-point tolerance.
- Training data statistics: `vibration` mean `0.1546` (std `1.0159`, range `[-1.9475, 2.2914]`), `temperature_delta` mean `-0.0051` (std `0.1188`, range `[-0.2911, 0.3045]`).
- Test data statistics: `vibration` mean `0.0293` (std `1.0916`, range `[-3.0418, 3.3852]`), `temperature_delta` mean `0.0442` (std `0.1653`, range `[-0.2728, 0.8472]`).

---

## 3. Phase 2 – Technical Correctness Verification

1. **Gaussian Emissions (`hmmlearn.hmm.GaussianHMM`)**
   - Verified in `hmm_model.py` (`select_and_train`): instantiates `GaussianHMM(n_components=k, covariance_type="full", n_iter=250, tol=1e-3, min_covar=1e-4, random_state=42, implementation="log")`.
   - Uses full $2 \times 2$ covariance matrices per hidden state and log-space forward-backward/EM computations (`implementation="log"`).

2. **Normal-Only Training & Zero Data Leakage**
   - Verified in `main.py`: `StandardScaler.fit_transform` and `GaussianHMM.fit` receive only `train_normal.csv` (`6,000` normal rows).
   - `calibrate_threshold` receives only `train_normal.csv` (`6,000` normal rows).
   - `test_stream.csv` features are transformed using `scaler.transform` (never `fit_transform`), and `is_anomaly` labels are used strictly in `binary_metrics`, `detection_results.csv`, and `plot_detection`.

3. **BIC & Parameter-Count Formula**
   - Formula in `hmm_model.py` (`_parameter_count`):
     $$p = (K - 1) + K(K - 1) + KD + K\frac{D(D + 1)}{2}$$
     for `covariance_type="full"`.
   - For $D = 2$ and $K \in \{2, 3, 4, 5\}$, parameter counts are exact: `13, 23, 35, 49`.
   - `_parameter_count` also properly supports `"tied"`, `"diag"`, and `"spherical"`, raising `ValueError` for unknown types.
   - BIC is computed as $\text{BIC} = -2\log L + p\log N$ with $N = 6000$, selecting minimum BIC (`k = 4`, `BIC = 6961.235139`).

4. **Hidden-State Selection Justification & EM Local-Optimum Observation**
   - Independent multi-seed testing (`seeds = 0, 1, 7, 21, 42, 99`) revealed that the synthetic normal stream (`simulate_normal` uses 3 underlying regimes plus slow sinusoidal drift) has a global-like 3-state optimum around `BIC = 6936.40` (`seeds 7, 21`), whereas under the project's fixed `random_state=42` single-start initialization, `k=3` converged in 51 iterations to a local optimum (`log_likelihood = -8054.0025`, `BIC = 16308.0939`).
   - With `random_state=42`, `k=4` (`222` iterations) avoided that local optimum (`log_likelihood = -3328.3761`, `BIC = 6961.2351`), beating `k=2`, `k=3`, and `k=5`.
   - Both `README.md` and `REPORT.md` explicitly note that state selection is data-driven via BIC rather than hard-coding 3 states, and `REPORT.md` documents the `k=3` local-optimum behavior transparently.

5. **Likelihood Normalization & Threshold Calibration**
   - `sequence_score` computes `float(model.score(x) / len(x))`, yielding average log-likelihood per time step.
   - `make_normal_windows(train, window_size=80, stride=20)` yields `(6000 - 80) // 20 + 1 = 297` windows.
   - `np.percentile(scores, 1.0)` yields `-1.3295749485307948`, independently verified to match `results/summary.json` to `< 1e-9`.

6. **Sliding-Window Detection & Sample Alignment**
   - `detect_stream` evaluates `window_size=80`, `stride=10` over `4,200` samples: `(4200 - 80) // 10 + 1 = 413` windows (`start` from `0` to `4120`, `end` from `80` to `4200`). Because `(4200 - 80)` is divisible by `10`, no extra trailing window is appended.
   - Independent reconstruction of `sample_flags` from `results/window_scores.csv` via `if is_anomaly: recon_flags[start:end] = 1` matched `results/detection_results.csv` (`detected_anomaly`) across all `4,200` samples.

7. **Visualization Verification**
   - Visual inspection of `results/anomaly_detection.png` confirms both subplots (`Vibration` and `Temperature delta`) shade `Detected anomaly` (red) and `Injected anomaly (ground truth)` (gold) across the exact full panel height using `ax.axvspan` without y-limit distortion.
   - `results/model_selection.png` cleanly displays BIC across `n_states = 2, 3, 4, 5` with minimum at `4`.

8. **Evaluation Metrics Verification**
   - Independently computed via both manual confusion-matrix reconstruction and `sklearn.metrics`:
     `TP = 625`, `FP = 705`, `FN = 0`, `TN = 2870`, `Precision = 0.469924812030`, `Recall = 1.000000000000`, `F1 = 0.639386189258`, `Accuracy = 0.832142857143`.

---

## 4. Phase 3 – Execution, Numerical Stability & Reproducibility

### Commands Executed
```powershell
.venv\Scripts\pip.exe install -r requirements.txt
.venv\Scripts\python.exe -W default main.py
.venv\Scripts\python.exe -W default C:\Users\ACER\.gemini\antigravity\brain\81c3ac00-8286-4daf-b7c1-202a8a09720f\scratch\independent_verify.py
```

### Runtime, Convergence & Numerical Checks
- **Runtime errors:** None (exit code `0`).
- **Python / library warnings (`-W default`):** Zero Python, NumPy, pandas, scikit-learn, Matplotlib, or `hmmlearn` warnings. (Only standard Matplotlib cache-dir notice when `C:\Users\ACER\.matplotlib` is outside the sandbox write path.)
- **EM convergence & covariance conditioning:** All 4 candidates (`k=2, 3, 4, 5`) reported `converged=True` (`iters`: `14, 51, 222, 250`). Minimum covariance eigenvalue across all fitted states was `0.036808` (well above `min_covar=1e-4`), confirming positive-definite covariance matrices and numerical stability.
- **Reproducibility:** Running `select_and_train`, `calibrate_threshold`, and `detect_stream` twice in sequence produced identical state counts (`4`), identical thresholds (`< 1e-12`), and identical sample-level predictions across all `4,200` samples.

---

## 5. Limitations Identified

1. **Single-start EM sensitivity:** Fitting a single initialization (`random_state=42`) per candidate `k` caused `k=3` to settle in a local optimum (`BIC=16308.09`), leading BIC to select `k=4` (`BIC=6961.24`). Multi-start initialization would likely recover the 3-state solution (`BIC=6936.40`), though single-start deterministic behavior is preserved to maintain existing architecture and reproducibility.
2. **Boundary dilation in sample-level precision:** Although episode recall is `1.0000` on all 4 injected faults, `535` of the `705` false positives (`75.9%`) come from OR-combining overlapping 80-sample windows at episode boundaries; the remaining `170` false positives (`24.1%`) come from two brief normal-stream intervals (`[1920, 2010)` and `[3970, 4050)`), consistent with the 1st-percentile normal-window calibration rate.
3. **Synthetic data scope:** The benchmark evaluates two synthetic channels (`vibration`, `temperature_delta`); real industrial deployments require validation on domain-specific telemetry and separate holdout normal calibration sets.
