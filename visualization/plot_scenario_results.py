import os
import numpy as np
import matplotlib.pyplot as plt


MODEL_COLORS = {
    "Centralized FP32": "#d9534f",
    "FP32-Matched":     "#f0ad4e",
    "INT8-Matched":     "#337ab7",
    "Proposed BNN":     "#2ca02c",
}


def plot_scenario_results(results, num_users, save_dir, resolution_labels):
    """Plots the bitrate resolution distribution across evaluated agents."""
    labels = list(results.keys())
    num_agents = len(labels)

    plt.figure(figsize=(10, 5.5))
    x = np.arange(len(resolution_labels))
    width = 0.82 / max(num_agents, 1)

    for i, (name, data) in enumerate(results.items()):
        counts = np.bincount(data["bitrates"], minlength=len(resolution_labels))
        freqs = (counts / np.sum(counts) * 100.0) if np.sum(counts) > 0 else np.zeros_like(counts)
        offset = (i - num_agents / 2.0 + 0.5) * width
        bars = plt.bar(x + offset, freqs, width, label=name, alpha=0.88,
                       color=MODEL_COLORS.get(name, "#1f77b4"), edgecolor="black")
        for bar in bars:
            height = bar.get_height()
            if height > 1.0:
                plt.text(bar.get_x() + bar.get_width() / 2.0, height + 0.5, f"{height:.0f}%",
                         ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    plt.xticks(x, resolution_labels, fontsize=11, fontweight="bold")
    plt.ylabel("Selection Frequency (%)", fontsize=11, fontweight="bold")
    plt.title(f"Resolution Distribution ({num_users} Users, Unseen Traces)", fontsize=12.5, fontweight="bold")
    plt.legend(fontsize=10)
    plt.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"bitrate_dist_users_{num_users}.png"), dpi=300)
    plt.close()
