"""Generate reproducible normal training data and labeled synthetic test stream."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"

def simulate_normal(n: int, rng: np.random.Generator):
    means = np.array([[-1.2, 0.15], [0.0, 0.0], [1.25, -0.12]])
    stds = np.array([[0.22, 0.045], [0.18, 0.04], [0.24, 0.05]])
    transition = np.array([
        [0.965, 0.030, 0.005],
        [0.025, 0.950, 0.025],
        [0.005, 0.030, 0.965],
    ])
    states = np.zeros(n, dtype=int)
    states[0] = 1
    for i in range(1, n):
        states[i] = rng.choice(3, p=transition[states[i - 1]])
    observations = np.vstack([rng.normal(means[s], stds[s]) for s in states])
    t = np.arange(n)
    observations[:, 0] += 0.08 * np.sin(2 * np.pi * t / 180)
    observations[:, 1] += 0.015 * np.sin(2 * np.pi * t / 90)
    return observations

def main():
    DATA.mkdir(exist_ok=True)
    rng = np.random.default_rng(42)
    train = simulate_normal(6000, rng)
    test = simulate_normal(4200, rng)
    labels = np.zeros(len(test), dtype=int)
    episodes = [
        (650, 790, "vibration_spike"),
        (1450, 1630, "temperature_drift"),
        (2500, 2635, "unstable_oscillation"),
        (3400, 3570, "sensor_bias"),
    ]
    for start, end, fault in episodes:
        idx = np.arange(end - start)
        labels[start:end] = 1
        if fault == "vibration_spike":
            test[start:end, 0] += rng.normal(1.7, 0.25, end-start)
        elif fault == "temperature_drift":
            test[start:end, 1] += np.linspace(0.10, 0.85, end-start)
        elif fault == "unstable_oscillation":
            test[start:end, 0] += 1.15*np.sin(2*np.pi*idx/9) + rng.normal(0, 0.18, end-start)
        elif fault == "sensor_bias":
            test[start:end, 0] -= 1.45
            test[start:end, 1] += 0.35

    pd.DataFrame({
        "timestamp": np.arange(len(train)),
        "vibration": train[:, 0],
        "temperature_delta": train[:, 1],
    }).to_csv(DATA / "train_normal.csv", index=False)
    pd.DataFrame({
        "timestamp": np.arange(len(test)),
        "vibration": test[:, 0],
        "temperature_delta": test[:, 1],
        "is_anomaly": labels,
    }).to_csv(DATA / "test_stream.csv", index=False)
    print(f"Wrote {len(train)} normal training rows and {len(test)} test rows to {DATA}")

if __name__ == "__main__":
    main()
