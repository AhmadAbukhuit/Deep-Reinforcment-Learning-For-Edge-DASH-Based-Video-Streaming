import os
import numpy as np
import matplotlib.pyplot as plt


MODEL_STYLE = {
    "Centralized FP32": ("#d9534f", "--"),
    "FP32-Matched":     ("#f0ad4e", ":"),
    "INT8-Matched":     ("#337ab7", "-."),
    "Proposed BNN":     ("#2ca02c", "-"),
}


def plot_rms_error(agents, num_users, save_dir):
    """
    Plots true per-user, per-step Bitrate Tracking RMSE over training episodes
    (30-episode rolling mean ± sample SD across seeds) and Over/Underestimation bias.
    """
    plt.figure(figsize=(9, 5))
    window = 30

    for name, agent in agents.items():
        c, ls = MODEL_STYLE.get(name, ("blue", "-"))
        if hasattr(agent, "rms_error_history_seeds") and len(agent.rms_error_history_seeds) > 0:
            curves = []
            for data in agent.rms_error_history_seeds:
                arr_d = np.asarray(data, dtype=float)
                if len(arr_d) >= window:
                    curves.append(np.convolve(arr_d, np.ones(window) / window, mode="valid"))
                else:
                    curves.append(arr_d)
            min_len = min(len(cv) for cv in curves)
            arr = np.vstack([cv[:min_len] for cv in curves])
            mean = arr.mean(axis=0)
            std = arr.std(axis=0, ddof=1) if arr.shape[0] > 1 else np.zeros_like(mean)
            start_ep = (window - 1) if len(agent.rms_error_history_seeds[0]) >= window else 0
            episodes = np.arange(start_ep, start_ep + min_len)
            plt.plot(episodes, mean, label=name, color=c, linestyle=ls, linewidth=2.1)
            if arr.shape[0] > 1:
                plt.fill_between(episodes, np.maximum(0.0, mean - std), mean + std, color=c, alpha=0.15)

    plt.xlabel("Training Episode", fontsize=11, fontweight="bold")
    plt.ylabel("Bitrate Tracking RMSE (kbps)", fontsize=11, fontweight="bold")
    plt.title(f"Per-User Bitrate Tracking RMSE ({num_users} Users, 10 Seeds)", fontsize=12.5, fontweight="bold")
    plt.legend(fontsize=10)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "fig_rms_error.png"), dpi=300)
    plt.close()

    # 2. Overestimation vs Underestimation bias on unseen test traces
    names = list(agents.keys())
    over_arr = np.array([getattr(agents[n], "eval_overestimation", 0.0) for n in names], dtype=float)
    over_std = np.array([getattr(agents[n], "eval_overestimation_std", 0.0) for n in names], dtype=float)
    under_arr = np.array([getattr(agents[n], "eval_underestimation", 0.0) for n in names], dtype=float)
    under_std = np.array([getattr(agents[n], "eval_underestimation_std", 0.0) for n in names], dtype=float)

    x = np.arange(len(names))
    width = 0.36
    over_err = [np.minimum(over_arr, over_std), over_std] if np.any(over_std > 0) else None
    under_err = [np.minimum(under_arr, under_std), under_std] if np.any(under_std > 0) else None

    plt.figure(figsize=(9.2, 5))
    plt.bar(x - width / 2, over_arr, width, label="Overestimation (Stall Risk)",
            color="#d9534f", edgecolor="black", yerr=over_err, capsize=4)
    plt.bar(x + width / 2, under_arr, width, label="Underestimation (Headroom)",
            color="#337ab7", edgecolor="black", yerr=under_err, capsize=4)

    plt.ylabel("Mean Error vs. Allocated Link Rate (kbps)", fontsize=11, fontweight="bold")
    plt.title(f"Bitrate Adaptation Bias on Unseen Traces ({num_users} Users, 10 Seeds)", fontsize=12.5, fontweight="bold")
    plt.xticks(x, names, fontsize=10, fontweight="bold")
    plt.legend(fontsize=10)
    plt.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "fig_over_under_estimation.png"), dpi=300)
    plt.close()
