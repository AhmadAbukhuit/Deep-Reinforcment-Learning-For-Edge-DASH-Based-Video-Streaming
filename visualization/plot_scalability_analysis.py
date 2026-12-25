import os
import numpy as np
import matplotlib.pyplot as plt


MODEL_STYLE = {
    "Centralized FP32": ("#d9534f", "s--", 2.0),
    "FP32-Matched":     ("#f0ad4e", "^:",  2.2),
    "INT8-Matched":     ("#337ab7", "D-.", 2.1),
    "Proposed BNN":     ("#2ca02c", "o-",  2.4),
    "BBA":              ("#6c757d", "v--", 1.7),
    "FESTIVE":          ("#9467bd", "P:",  1.7),
    "Always-240p":      ("#17becf", "x-.", 1.5),
    "Oracle":           ("#111111", "*--", 1.8),
}


def plot_scalability_analysis(experiment_data, results_dir):
    """
    Plots scalability suite across N=5..50 with 10-seed mean ± sample SD bands
    for the 4 DRL models alongside classical baselines (BBA, FESTIVE, Always-240p).
    """
    user_counts = sorted(experiment_data.keys())
    available = list(experiment_data[user_counts[0]].keys())
    drl_order = [m for m in ("Centralized FP32", "FP32-Matched", "INT8-Matched", "Proposed BNN") if m in available]
    ref_order = [m for m in ("BBA", "FESTIVE", "Always-240p") if m in available]
    plot_order = drl_order + ref_order

    def plot_metric(metric_key, ylabel, title, filename, clip_zero=False, include_refs=True):
        plt.figure(figsize=(8.6, 5.2))
        methods = plot_order if include_refs else drl_order
        for m in methods:
            means = np.array([experiment_data[u][m][metric_key] for u in user_counts], dtype=float)
            stds = np.array([experiment_data[u][m].get(f"{metric_key}_std", 0.0) for u in user_counts], dtype=float)
            c, fmt, lw = MODEL_STYLE.get(m, ("blue", "o-", 2.0))
            plt.plot(user_counts, means, fmt, label=m, color=c, linewidth=lw, markersize=7)
            if m in drl_order and np.any(stds > 0):
                low = np.maximum(0.0, means - stds) if clip_zero else (means - stds)
                plt.fill_between(user_counts, low, means + stds, color=c, alpha=0.13)

        plt.xlabel("Number of Concurrent Users (N)", fontsize=11, fontweight="bold")
        plt.ylabel(ylabel, fontsize=11, fontweight="bold")
        plt.title(title, fontsize=12.5, fontweight="bold")
        plt.xticks(user_counts)
        plt.legend(fontsize=9.2, ncol=2, loc="best")
        plt.grid(True, linestyle="--", alpha=0.5)
        plt.tight_layout()
        plt.savefig(os.path.join(results_dir, filename), dpi=300)
        plt.close()

    plot_metric(
        "rebuf",
        "Total Rebuffering (s / 100s episode)",
        "Impact of Network Load on Rebuffering Duration",
        "final_scalability_rebuf.png",
        clip_zero=True,
    )
    plot_metric(
        "switch_rate",
        "Bitrate Switch Rate (fraction / step)",
        "Visual Stability across Network Densities",
        "final_scalability_stability.png",
        clip_zero=True,
    )
    plot_metric(
        "avg_bitrate_kbps",
        "Average Played Bitrate (kbps)",
        "Average Bitrate Allocation under Scaled Load",
        "final_scalability_bitrate.png",
        clip_zero=True,
    )
    plot_metric(
        "net_qoe",
        "Mean Per-Step Net QoE per User",
        "Overall Net QoE across Unseen Topologies (10 Seeds)",
        "final_scalability_qoe.png",
        clip_zero=False,
    )

    # 5. QoE Component Breakdown at Max Load (N=50)
    max_u = max(user_counts)
    high_load = experiment_data[max_u]
    breakdown_models = [m for m in ("Centralized FP32", "FP32-Matched", "INT8-Matched", "Proposed BNN", "BBA", "FESTIVE") if m in high_load]
    categories = ["Quality Utility (+)", "Rebuffer Penalty (-)", "Switch Penalty (-)", "Net QoE"]
    keys = ["quality_utility", "rebuf_penalty", "switch_penalty", "net_qoe"]

    x = np.arange(len(categories))
    width = 0.82 / max(len(breakdown_models), 1)

    plt.figure(figsize=(10.2, 5.4))
    for idx, m in enumerate(breakdown_models):
        vals = np.array([high_load[m][k] for k in keys], dtype=float)
        errs = np.array([high_load[m].get(f"{k}_std", 0.0) for k in keys], dtype=float)
        offset = (idx - len(breakdown_models) / 2.0 + 0.5) * width
        c = MODEL_STYLE.get(m, ("blue", "o-", 2.0))[0]
        if np.any(errs > 0):
            low_errs = np.array([min(vals[i], errs[i]) if i < 3 else errs[i] for i in range(len(keys))], dtype=float)
            yerr_arg = [low_errs, errs]
        else:
            yerr_arg = None
        plt.bar(x + offset, vals, width, label=m, color=c, edgecolor="black", alpha=0.9, yerr=yerr_arg, capsize=2.5)

    plt.axhline(0.0, color="black", linewidth=0.8)
    plt.xticks(x, categories, fontsize=10.5, fontweight="bold")
    plt.ylabel("Component Value (QoE units / step)", fontsize=11, fontweight="bold")
    plt.title(f"QoE Component Decomposition at Peak Load (N={max_u} Users, 10 Seeds)", fontsize=12.5, fontweight="bold")
    plt.legend(fontsize=9.2, ncol=3, loc="best")
    plt.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "final_qoe_breakdown.png"), dpi=300)
    plt.close()
