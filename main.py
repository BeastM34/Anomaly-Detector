"""End-to-end HMM anomaly detection experiment."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

from hmm_model import select_and_train
from anomaly_detector import calibrate_threshold, detect_stream, binary_metrics
from visualization import plot_detection, plot_model_selection

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"

def main():
    RESULTS.mkdir(exist_ok=True)
    train_df = pd.read_csv(DATA / "train_normal.csv")
    test_df = pd.read_csv(DATA / "test_stream.csv")
    features = ["vibration", "temperature_delta"]
    train = train_df[features].to_numpy(dtype=float)
    test = test_df[features].to_numpy(dtype=float)
    truth = test_df["is_anomaly"].to_numpy(dtype=int)

    trained = select_and_train(train, state_candidates=(2, 3, 4, 5))
    threshold, train_window_scores = calibrate_threshold(
        trained.model, trained.scaler, train,
        window_size=80, stride=20, lower_percentile=1.0
    )
    predicted, window_results = detect_stream(
        trained.model, trained.scaler, test,
        threshold=threshold, window_size=80, stride=10
    )
    metrics = binary_metrics(truth, predicted)

    selection_df = pd.DataFrame(trained.selection_table)
    selection_df.to_csv(RESULTS / "model_selection.csv", index=False)
    pd.DataFrame(window_results).to_csv(RESULTS / "window_scores.csv", index=False)
    pd.DataFrame({
        "timestamp": test_df["timestamp"],
        "vibration": test[:, 0],
        "temperature_delta": test[:, 1],
        "ground_truth": truth,
        "detected_anomaly": predicted.astype(int),
    }).to_csv(RESULTS / "detection_results.csv", index=False)

    summary = {
        "selected_hidden_states": trained.n_states,
        "threshold_mean_log_likelihood": threshold,
        "threshold_calibration_percentile": 1.0,
        "window_size": 80,
        "detection_stride": 10,
        "metrics": metrics,
        "model_selection": trained.selection_table,
        "note": "Metrics are sample-level; overlapping anomalous windows are OR-combined."
    }
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2))
    plot_detection(test_df["timestamp"].to_numpy(), test, truth, predicted,
                   RESULTS / "anomaly_detection.png")
    plot_model_selection(trained.selection_table, RESULTS / "model_selection.png")

    print("\nMODEL SELECTION")
    print(selection_df.to_string(index=False))
    print(f"\nSelected hidden states: {trained.n_states}")
    print(f"Normal-window threshold (mean log-likelihood): {threshold:.4f}")
    print("\nSAMPLE-LEVEL TEST METRICS")
    for key, value in metrics.items():
        print(f"{key:>16}: {value:.4f}" if isinstance(value, float) else f"{key:>16}: {value}")
    print(f"\nResults saved in: {RESULTS}")

if __name__ == "__main__":
    main()
