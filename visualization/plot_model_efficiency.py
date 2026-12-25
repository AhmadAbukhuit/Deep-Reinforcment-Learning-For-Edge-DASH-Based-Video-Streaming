import os
import matplotlib.pyplot as plt
import numpy as np


def plot_model_efficiency(efficiency_data, save_dir):
    """
    Plots deployable Actor memory footprint (KB, log scale) and compute-only
    45 nm CMOS inference energy per step (uJ) across the 4-way precision ladder.
    """
    models = list(efficiency_data.keys())
    mem_values = [efficiency_data[m]["memory_kb"] for m in models]
    energy_values = [efficiency_data[m]["energy_uj"] for m in models]
    num_users = efficiency_data[models[0]].get("num_users")

    color_map = {
        "Centralized FP32": "#d9534f",
        "FP32-Matched": "#f0ad4e",
        "INT8-Matched": "#337ab7",
        "Proposed BNN": "#2ca02c",
    }
    colors = [color_map.get(m, "#777777") for m in models]
    labels = [m.replace(" ", "\n") if len(m) > 13 else m for m in models]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))

    # 1. Memory Footprint (log scale)
    bars1 = ax1.bar(labels, mem_values, color=colors, width=0.55, edgecolor="black", linewidth=1.1)
    ax1.set_yscale("log")
    ax1.set_ylim(1, max(mem_values) * 3.5)
    ax1.set_ylabel("Deployable Actor Size (KB, log scale)", fontsize=11, fontweight="bold")
    mem_title = f"Edge Memory Footprint (N={num_users} Users)" if num_users else "Edge Memory Footprint"
    ax1.set_title(mem_title, fontsize=12, fontweight="bold")
    ax1.grid(axis="y", which="both", linestyle="--", alpha=0.5)

    for bar in bars1:
        yval = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2.0, yval * 1.18, f"{yval:.1f} KB",
                 ha="center", va="bottom", fontsize=9.5, fontweight="bold")

    # 2. Compute-Only Inference Energy per Step
    bars2 = ax2.bar(labels, energy_values, color=colors, width=0.55, edgecolor="black", linewidth=1.1)
    ax2.set_ylim(0, max(energy_values) * 1.2)
    energy_ylabel = (
        f"Compute-Only Energy / Step ($\\mu$J, N={num_users})"
        if num_users else "Compute-Only Energy / Step ($\\mu$J)"
    )
    ax2.set_ylabel(energy_ylabel, fontsize=11, fontweight="bold")
    ax2.set_title("Arithmetic Energy (45nm CMOS, Compute-Only)", fontsize=12, fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.5)

    for bar in bars2:
        yval = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2.0, yval + (max(energy_values) * 0.025),
                 f"{yval:.3f} $\\mu$J", ha="center", va="bottom", fontsize=9.5, fontweight="bold")

    plt.tight_layout()
    out_path = os.path.join(save_dir, "fig_model_efficiency.png")
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"Saved model efficiency figure to {out_path}")
