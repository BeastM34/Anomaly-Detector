"""Threshold calibration and sliding-window anomaly detection."""
import numpy as np
from hmm_model import sequence_score

def make_normal_windows(values: np.ndarray, window_size: int, stride: int):
    """Extract overlapping windows from normal-only training data."""
    windows = []
    for start in range(0, len(values) - window_size + 1, stride):
        windows.append(values[start:start + window_size])
    if not windows:
        raise ValueError("Training sequence is shorter than window_size.")
    return windows

def calibrate_threshold(model, scaler, normal_train: np.ndarray,
                        window_size=80, stride=20, lower_percentile=1.0):
    """Set low-likelihood cutoff from the lower tail of normal training windows."""
    scores = np.array([
        sequence_score(model, scaler, w)
        for w in make_normal_windows(normal_train, window_size, stride)
    ])
    threshold = float(np.percentile(scores, lower_percentile))
    return threshold, scores

def detect_stream(model, scaler, stream: np.ndarray, threshold: float,
                  window_size=80, stride=10):
    """Score successive windows; flag each window whose mean log-likelihood is low.

    Window-level decisions are expanded to sample-level flags. Overlapping
    windows are combined with logical OR, so a sample is flagged if any
    window containing it is anomalous.
    """
    n = len(stream)
    sample_flags = np.zeros(n, dtype=bool)
    window_results = []
    for start in range(0, n - window_size + 1, stride):
        end = start + window_size
        score = sequence_score(model, scaler, stream[start:end])
        is_anomaly = score < threshold
        window_results.append({
            "start": start, "end": end, "score": score,
            "is_anomaly": bool(is_anomaly),
        })
        if is_anomaly:
            sample_flags[start:end] = True
    # Include a final window aligned to the end if stride did not land there.
    final_start = max(0, n - window_size)
    if not window_results or window_results[-1]["start"] != final_start:
        end = final_start + window_size
        score = sequence_score(model, scaler, stream[final_start:end])
        is_anomaly = score < threshold
        window_results.append({"start": final_start, "end": end,
                               "score": score, "is_anomaly": bool(is_anomaly)})
        if is_anomaly:
            sample_flags[final_start:end] = True
    return sample_flags, window_results

def binary_metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=bool)
    y_pred = np.asarray(y_pred, dtype=bool)
    tp = int(np.sum(y_true & y_pred))
    fp = int(np.sum(~y_true & y_pred))
    fn = int(np.sum(y_true & ~y_pred))
    tn = int(np.sum(~y_true & ~y_pred))
    precision = tp/(tp+fp) if tp+fp else 0.0
    recall = tp/(tp+fn) if tp+fn else 0.0
    f1 = 2*precision*recall/(precision+recall) if precision+recall else 0.0
    accuracy = (tp+tn)/(tp+tn+fp+fn) if tp+tn+fp+fn else 0.0
    return {"true_positive": tp, "false_positive": fp, "false_negative": fn,
            "true_negative": tn, "precision": precision, "recall": recall,
            "f1_score": f1, "accuracy": accuracy}
