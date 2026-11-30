# Issues Found and Fixes Verified

This document records all issues identified across the project lifecycle and verifies their resolution in the current workspace.

---

## Issue 1: Vertical Shading & Y-Limit Distortion in `visualization.py`
- **Severity:** Genuine visual defect.
- **Root Cause:** `plot_detection` previously called `ax.fill_between(timestamps, *ax.get_ylim(), ...)` twice in data coordinates. The first `fill_between` triggered Matplotlib's default y-margin autoscaling, expanding `ylim` so the second `fill_between` (`Injected anomaly (ground truth)`) spanned a taller vertical region than `Detected anomaly`, while leaving blank vertical margins inside the plot axes.
- **Resolution Verified (`visualization.py` lines 6–38):** Replaced the two `fill_between` calls with a helper `_shade_regions` using `ax.axvspan(x0, x1, ...)` over contiguous `True` intervals. Visual inspection of the regenerated `results/anomaly_detection.png` confirms both red and gold bands align cleanly to the full vertical panel height with zero y-limit distortion.

## Issue 2: Unused `covariance_type` Parameter in `hmm_model.py`
- **Severity:** Minor correctness/maintainability bug.
- **Root Cause:** `_parameter_count(n_states, n_features, covariance_type="full")` accepted `covariance_type` in its signature but ignored it, always returning the `"full"` covariance parameter count.
- **Resolution Verified (`hmm_model.py` lines 14–28):** Implemented explicit parameter formulas for `"full"`, `"tied"`, `"diag"`, and `"spherical"` covariance types and raised `ValueError` for unsupported values. Verified `"full"` counts remain exact (`13, 23, 35, 49` for $K=2..5, D=2$).

## Issue 3: Missing Experimental Results in `REPORT.md`
- **Severity:** Documentation gap.
- **Root Cause:** Before execution, `REPORT.md` contained placeholder text referencing `results/summary.json` instead of reporting actual experimental findings.
- **Resolution Verified (`REPORT.md` lines 40–86):** Updated `REPORT.md` with the verified BIC model-selection table, selected hidden state count (`4`), calibrated threshold (`-1.3296`), sample-level confusion matrix and metrics (`TP=625, FP=705, FN=0, TN=2870`, `Precision=0.4699`, `Recall=1.0000`, `F1=0.6394`, `Accuracy=0.8321`), and technical explanation of the `k=3` local optimum and window-dilation false positives.

## Non-Bug Observations (Preserved Intentionally)
1. **EM local optimum for `k=3` at `random_state=42`:** Multi-start EM was *not* introduced so the project's existing deterministic single-seed design and reported results remain intact; the behavior is documented transparently in `REPORT.md` and `FINAL_AUDIT/AUDIT_REPORT.md`.
2. **Sample-level precision (`0.4699`) under OR-aggregated overlapping windows:** Expected consequence of flagging entire 80-sample windows (`stride=10`) with logical-OR expansion and 1st-percentile normal calibration (`1.0000` recall across all 4 fault episodes).
