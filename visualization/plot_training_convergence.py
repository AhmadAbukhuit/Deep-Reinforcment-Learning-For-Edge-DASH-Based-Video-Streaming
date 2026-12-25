import os
import numpy as np
import matplotlib.pyplot as plt


MODEL_STYLE = {
    "Centralized FP32": ("#d9534f", "--"),
    "FP32-Matched":     ("#f0ad4e", ":"),
    "INT8-Matched":     ("#337ab7", "-."),
    "Proposed BNN":     ("#2ca02c", "-"),
}


def plot_training_convergence(agents, num_users, save_dir):
    """Plots mean per-step Net QoE per user across training episodes (20-ep rolling mean ± sample SD)."""
    plt.figure(figsize=(9, 5))
    window = 20

    for name, agent in agents.items():
        c, ls = MODEL_STYLE.get(name, ("blue", "-"))
        if hasattr(agent, "training_history_seeds") and len(agent.training_history_seeds) > 0:
            curves = []
            for data in agent.training_history_seeds:
                arr_d = np.asarray(data, dtype=float)
                if len(arr_d) >= window:
                    curves.append(np.convolve(arr_d, np.ones(window) / window, mode="valid"))
                else:
                    curves.append(arr_d)
            min_len = min(len(cv) for cv in curves)
            arr = np.vstack([cv[:min_len] for cv in curves])
            mean = arr.mean(axis=0)
            std = arr.std(axis=0, ddof=1) if arr.shape[0] > 1 else np.zeros_like(mean)
            start_ep = (window - 1) if len(agent.training_history_seeds[0]) >= window else 0
            episodes = np.arange(start_ep, start_ep + min_len)
            plt.plot(episodes, mean, label=name, color=c, linestyle=ls, linewidth=2.1)
            if arr.shape[0] > 1:
                plt.fill_between(episodes, mean - std, mean + std, color=c, alpha=0.15)

    plt.xlabel("Training Episode", fontsize=11, fontweight="bold")
    plt.ylabel("Mean Per-Step Net QoE per User", fontsize=11, fontweight="bold")
    plt.title(f"PPO Training Convergence ({num_users} Users, 10 Seeds)", fontsize=12.5, fontweight="bold")
    plt.legend(fontsize=10, loc="lower right")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "fig_convergence.png"), dpi=300)
    plt.close()
