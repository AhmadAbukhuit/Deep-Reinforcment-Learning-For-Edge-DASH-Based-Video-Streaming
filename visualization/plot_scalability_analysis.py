import os
import numpy as np
import matplotlib.pyplot as plt


def plot_scalability_analysis(experiment_data, results_dir):
    """
    Plots the full scalability suite across user loads (with mean ± std shaded bands / error bars):
    1. Rebuffering Time (s)
    2. Bitrate Switching Rate (switches/step)
    3. Average Bitrate (Kbps)
    4. Net QoE Score
    5. QoE Component Breakdown at High Load (50 Users)
    """
    user_counts = sorted(experiment_data.keys())
    models = list(experiment_data[user_counts[0]].keys())

    colors = {'DNN': '#d9534f', 'FP32-Matched': '#f0ad4e', 'Proposed BNN': '#5cb85c'}
    markers = {'DNN': 's--', 'FP32-Matched': '^:', 'Proposed BNN': 'o-'}

    def plot_metric(metric_key, ylabel, title, filename, clip_zero=False):
        plt.figure(figsize=(8, 5))
        for m in models:
            means = np.array([experiment_data[u][m][metric_key] for u in user_counts], dtype=float)
            stds = np.array([experiment_data[u][m].get(f'{metric_key}_std', 0.0) for u in user_counts], dtype=float)
            c = colors.get(m, 'blue')
            plt.plot(user_counts, means, markers.get(m, 'o-'), label=m, color=c, linewidth=2.2, markersize=8)
            if np.any(stds > 0):
                low = means - stds
                if clip_zero:
                    low = np.maximum(0.0, low)
                high = means + stds
                plt.fill_between(user_counts, low, high, color=c, alpha=0.16)
        plt.xlabel('Number of Users', fontsize=12, fontweight='bold')
        plt.ylabel(ylabel, fontsize=12, fontweight='bold')
        plt.title(title, fontsize=13, fontweight='bold')
        plt.legend(fontsize=11)
        plt.grid(True, linestyle='--', alpha=0.5)
        plt.tight_layout()
        plt.savefig(os.path.join(results_dir, filename), dpi=300)
        plt.close()

    # 1. Rebuffering Scalability
    plot_metric('rebuf', 'Total Rebuffering (s)',
                'Impact of Network Load on Rebuffering Duration',
                'final_scalability_rebuf.png', clip_zero=True)

    # 2. Visual Stability (Switches)
    plot_metric('switches', 'Avg Bitrate Switches per Step',
                'Visual Stability across Network Densities',
                'final_scalability_stability.png', clip_zero=True)

    # 3. Average Bitrate
    plot_metric('avg_bitrate_kbps', 'Average Bitrate (kbps)',
                'Average Bitrate Allocation under Scaled Load',
                'final_scalability_bitrate.png', clip_zero=True)

    # 4. Total Net QoE
    plot_metric('net_qoe', 'Average Net QoE Score',
                'Overall QoE Satisfaction vs Network Congestion',
                'final_scalability_qoe.png', clip_zero=False)

    # 5. QoE Breakdown at Max Load (50 Users)
    max_u = max(user_counts)
    if max_u in experiment_data:
        high_load_data = experiment_data[max_u]
        categories = ['Quality Utility (+)', 'Rebuffer Penalty (-)', 'Switch Penalty (-)', 'Net QoE']
        keys = ['quality_utility', 'rebuf_penalty', 'switch_penalty', 'net_qoe']

        x = np.arange(len(categories))
        width = 0.25

        plt.figure(figsize=(10, 5.5))
        for idx, m in enumerate(models):
            vals = np.array([high_load_data[m][k] for k in keys], dtype=float)
            errs = np.array([high_load_data[m].get(f'{k}_std', 0.0) for k in keys], dtype=float)
            offset = (idx - len(models) / 2.0 + 0.5) * width
            if np.any(errs > 0):
                # Clip lower error bar at 0 for non-negative component bars (indices 0,1,2)
                low_errs = np.array([min(vals[i], errs[i]) if i < 3 else errs[i] for i in range(len(keys))], dtype=float)
                yerr_arg = [low_errs, errs]
            else:
                yerr_arg = None
            plt.bar(x + offset, vals, width, label=m, color=colors.get(m, 'blue'),
                    edgecolor='black', alpha=0.9, yerr=yerr_arg, capsize=3)

        plt.xticks(x, categories, fontsize=11, fontweight='bold')
        plt.ylabel('Component Value (QoE units)', fontsize=12, fontweight='bold')
        plt.title(f'Comprehensive QoE Decomposition at Peak Congestion ({max_u} Users)', fontsize=13, fontweight='bold')
        plt.legend(fontsize=11)
        plt.grid(axis='y', linestyle='--', alpha=0.5)
        plt.tight_layout()
        plt.savefig(os.path.join(results_dir, 'final_qoe_breakdown.png'), dpi=300)
        plt.close()
