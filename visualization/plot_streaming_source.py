import os
import numpy as np
import matplotlib.pyplot as plt


MODEL_COLORS = {
    "Centralized FP32": "#d9534f",
    "FP32-Matched":     "#f0ad4e",
    "INT8-Matched":     "#337ab7",
    "Proposed BNN":     "#2ca02c",
    "BBA":              "#6c757d",
}


def plot_streaming_source(agents, num_users, save_dir):
    """
    Plots the 4 actual content delivery modes (Edge, MEC Cache, MEC Transcode, Cloud)
    with mean ± sample SD error bars (lower bars clipped at 0) across seeds.
    """
    source_keys = ["Edge", "MEC_Cache", "MEC_Transcode", "Cloud"]
    source_labels = ["Edge\n(Tier 2 SBS)", "MEC Cache\n(Tier 3 Hit)", "MEC Transcode\n(Tier 3 CPU)", "Cloud Origin\n(Tier 4 BH)"]
    x = np.arange(len(source_keys))
    names = list(agents.keys())
    width = 0.82 / max(len(names), 1)

    plt.figure(figsize=(10, 5.4))
    for i, name in enumerate(names):
        agent = agents[name]
        offset = (i - len(names) / 2.0 + 0.5) * width
        c = MODEL_COLORS.get(name, "#777777")
        if hasattr(agent, "source_pct_mean"):
            pcts = np.array([agent.source_pct_mean.get(s, 0.0) for s in source_keys], dtype=float)
            stds = np.array([agent.source_pct_std.get(s, 0.0) for s in source_keys], dtype=float)
            yerr_arg = [np.minimum(pcts, stds), stds] if np.any(stds > 0) else None
            plt.bar(x + offset, pcts, width, label=name, color=c, edgecolor="black", alpha=0.88, yerr=yerr_arg, capsize=3)

    plt.xticks(x, source_labels, fontsize=10.5, fontweight="bold")
    plt.ylabel("Percentage of Chunks Served (%)", fontsize=11, fontweight="bold")
    plt.title(f"Content Delivery Tier Breakdown ({num_users} Users, Unseen Traces, 10 Seeds)", fontsize=12.5, fontweight="bold")
    plt.legend(fontsize=9.5, ncol=3, loc="best")
    plt.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "fig_streaming_source.png"), dpi=300)
    plt.close()
