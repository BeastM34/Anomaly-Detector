# Verified Experimental Results

All values below were independently verified from fresh execution of `main.py` and independent Python/scikit-learn checks against `data/train_normal.csv`, `data/test_stream.csv`, and `results/*`.

---

## 1. Model Selection Results (`N = 6000`, `D = 2`)

| Hidden States ($K$) | Log-Likelihood ($\log L$) | Free Parameters ($p$) | BIC ($-2\log L + p\log N$) | EM Iterations | Converged | Min Covariance Eigenvalue |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 2 | -8055.377339 | 13 | 16223.848369 | 14 | True | 0.053287 |
| 3 | -8054.002526 | 23 | 16308.093891 | 51 | True | 0.053307 |
| **4 (Selected)** | **-3328.376062** | **35** | **6961.235139** | **222** | **True** | **0.036808** |
| 5 | -3321.639260 | 49 | 7069.554742 | 250 | True | 0.036808 |

*Note on `k=3` vs `k=4` EM seed sensitivity (diagnostic check):* Under `random_state=42`, `k=3` converged to a local optimum (`BIC=16308.09`), so `k=4` (`BIC=6961.24`) was selected. Across alternative seeds (`0, 1, 7, 21, 99`), `k=3` reached `BIC=6936.40` on seeds `7` and `21`.

---

## 2. Threshold Calibration & Sliding-Window Counts

- **Normal training windows (`window_size=80`, `stride=20`):** `297`
- **Training-window mean log-likelihood range:** min `-1.414582`, median `-0.822540`, max `-0.065387`
- **Calibrated threshold (1st percentile):** `-1.3295749485307948` (`-1.3296`)
- **Test stream windows (`window_size=80`, `stride=10`):** `413`
- **Flagged anomalous test windows:** `91` (`22.03%`)

---

## 3. Independently Verified Sample-Level Metrics (`4,200` Samples)

| Metric | Verified Value | Formula / Exact Ratio |
| :--- | :---: | :--- |
| True Positives (TP) | `625` | All 625 injected fault samples detected |
| False Positives (FP) | `705` | `535` boundary-dilation + `170` normal-tail alarms |
| False Negatives (FN) | `0` | Zero missed anomalous samples |
| True Negatives (TN) | `2870` | `3575 - 705` |
| Precision | `0.469924812030` (`0.4699`) | `625 / (625 + 705) = 625 / 1330` |
| Recall | `1.000000000000` (`1.0000`) | `625 / (625 + 0) = 625 / 625` |
| F1-score | `0.639386189258` (`0.6394`) | `2 * (625/1330) * 1 / (625/1330 + 1)` |
| Accuracy | `0.832142857143` (`0.8321`) | `(625 + 2870) / 4200 = 3495 / 4200` |

---

## 4. Per-Episode Recall & Contiguous Detection Breakdown

### Injected Fault Episodes
| Fault Episode | Interval | Length | Detected Samples | Episode Recall |
| :--- | :---: | :---: | :---: | :---: |
| `vibration_spike` | `[650, 790)` | 140 | 140 | `1.0000` |
| `temperature_drift` | `[1450, 1630)` | 180 | 180 | `1.0000` |
| `unstable_oscillation` | `[2500, 2635)` | 135 | 135 | `1.0000` |
| `sensor_bias` | `[3400, 3570)` | 170 | 170 | `1.0000` |

### Contiguous Detected Intervals (`detected_anomaly == 1`)
| Detected Interval | Total Samples | True Anomaly Samples | False Positive Samples | Cause |
| :---: | :---: | :---: | :---: | :--- |
| `[590, 860)` | 270 | 140 | 130 | Fault 1 + overlapping-window dilation |
| `[1390, 1700)` | 310 | 180 | 130 | Fault 2 + overlapping-window dilation |
| `[1920, 2010)` | 90 | 0 | 90 | Normal-stream 1st-percentile tail alarm |
| `[2430, 2700)` | 270 | 135 | 135 | Fault 3 + overlapping-window dilation |
| `[3330, 3640)` | 310 | 170 | 140 | Fault 4 + overlapping-window dilation |
| `[3970, 4050)` | 80 | 0 | 80 | Normal-stream 1st-percentile tail alarm |

---

## 5. Generated Output Artifacts Verified

- `results/summary.json` (1,226 bytes)
- `results/model_selection.csv` (246 bytes, 4 candidate rows)
- `results/window_scores.csv` (14,935 bytes, 413 window rows)
- `results/detection_results.csv` (209,286 bytes, 4,200 sample rows)
- `results/anomaly_detection.png` (362,494 bytes)
- `results/model_selection.png` (36,884 bytes)
