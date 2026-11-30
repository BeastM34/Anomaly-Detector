"""Plots sensor streams, detected regions, and HMM model selection."""
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

def _shade_regions(ax, timestamps, mask, color, alpha, label):
    """Shade contiguous True intervals across the full vertical axis height."""
    mask = np.asarray(mask, dtype=bool)
    if not np.any(mask):
        return
    padded = np.concatenate(([False], mask, [False]))
    starts = np.where(~padded[:-1] & padded[1:])[0]
    ends = np.where(padded[:-1] & ~padded[1:])[0]
    step = float(np.median(np.diff(timestamps))) if len(timestamps) > 1 else 1.0
    for idx, (start, end) in enumerate(zip(starts, ends)):
        x0 = timestamps[start]
        x1 = timestamps[end] if end < len(timestamps) else timestamps[-1] + step
        ax.axvspan(x0, x1, color=color, alpha=alpha, label=label if idx == 0 else None)

def plot_detection(timestamps, values, true_labels, predicted, output_path):
    fig, axes = plt.subplots(2, 1, figsize=(15, 8), sharex=True)
    axes[0].plot(timestamps, values[:, 0], linewidth=0.8, label="Vibration")
    axes[0].set_ylabel("Vibration (a.u.)")
    axes[0].set_title("Machine sensor stream with detected anomaly regions")
    axes[0].grid(alpha=0.25)
    axes[1].plot(timestamps, values[:, 1], linewidth=0.8, color="tab:orange",
                 label="Temperature delta")
    axes[1].set_ylabel("Temperature delta (a.u.)")
    axes[1].set_xlabel("Time step")
    axes[1].grid(alpha=0.25)

    # Draw sample-level predicted and ground-truth regions across the full panel height.
    for ax in axes:
        _shade_regions(ax, timestamps, predicted, color="red", alpha=0.18,
                       label="Detected anomaly")
        _shade_regions(ax, timestamps, true_labels, color="gold", alpha=0.18,
                       label="Injected anomaly (ground truth)")
        ax.legend(loc="upper right")
    fig.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)

def plot_model_selection(selection_table, output_path):
    states = [r["n_states"] for r in selection_table]
    bics = [r["bic"] for r in selection_table]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(states, bics, marker="o")
    ax.set_xlabel("Number of hidden states")
    ax.set_ylabel("BIC (lower is better)")
    ax.set_title("Gaussian HMM model selection")
    ax.set_xticks(states)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
