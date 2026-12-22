import os
import numpy as np
import matplotlib.pyplot as plt


def plot_rms_error(agents, num_users, save_dir):
    """
    Plots the real RMS bitrate error over episodes for each agent (mean ± std across seeds),
    and plots the Overestimation vs Underestimation breakdown with error bars.
    """
    # 1. Plot RMS Error Evolution
    plt.figure(figsize=(9, 5))
    window = 30

    colors = {'DNN': '#d9534f', 'FP32-Matched': '#f0ad4e', 'Proposed BNN': '#5cb85c'}
    linestyles = {'DNN': '--', 'FP32-Matched': ':', 'Proposed BNN': '-'}

    for name, agent in agents.items():
        c = colors.get(name, 'blue')
        ls = linestyles.get(name, '-')

        if hasattr(agent, 'rms_error_history_seeds') and len(agent.rms_error_history_seeds) > 0:
            curves = []
            for data in agent.rms_error_history_seeds:
                if len(data) >= window:
                    curves.append(np.convolve(data, np.ones(window) / window, mode='valid'))
                else:
                    curves.append(np.asarray(data, dtype=float))
            min_len = min(len(cv) for cv in curves)
            arr = np.vstack([cv[:min_len] for cv in curves])
            mean = arr.mean(axis=0)
            std = arr.std(axis=0)
            start_ep = (window - 1) if len(agent.rms_error_history_seeds[0]) >= window else 0
            episodes = np.arange(start_ep, start_ep + min_len)
            plt.plot(episodes, mean, label=name, color=c, linestyle=ls, linewidth=2.2)
            if len(curves) > 1:
                plt.fill_between(episodes, np.maximum(0.0, mean - std), mean + std, color=c, alpha=0.18)
        elif hasattr(agent, 'rms_error_history') and len(agent.rms_error_history) > 0:
            data = agent.rms_error_history
            if len(data) >= window:
                smoothed = np.convolve(data, np.ones(window) / window, mode='valid')
                episodes = np.arange(window - 1, len(data))
                plt.plot(episodes, smoothed, label=name, color=c, linestyle=ls, linewidth=2)
            else:
                plt.plot(np.arange(len(data)), data, label=name, color=c, linestyle=ls, linewidth=2)

    plt.xlabel('Episode', fontsize=12, fontweight='bold')
    plt.ylabel('Bitrate Error RMSE (kbps)', fontsize=12, fontweight='bold')
    plt.title(f'Bitrate Tracking RMSE ({num_users} Users)', fontsize=13, fontweight='bold')
    plt.legend(fontsize=11)
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'fig_rms_error.png'), dpi=300)
    plt.close()

    # 2. Plot Overestimation vs Underestimation
    names = list(agents.keys())
    over_vals = [getattr(agents[name], 'eval_overestimation', 0.0) for name in names]
    over_stds = [getattr(agents[name], 'eval_overestimation_std', 0.0) for name in names]
    under_vals = [getattr(agents[name], 'eval_underestimation', 0.0) for name in names]
    under_stds = [getattr(agents[name], 'eval_underestimation_std', 0.0) for name in names]

    x = np.arange(len(names))
    width = 0.35

    plt.figure(figsize=(9, 5))
    over_arr = np.array(over_vals, dtype=float)
    over_std_arr = np.array(over_stds, dtype=float)
    under_arr = np.array(under_vals, dtype=float)
    under_std_arr = np.array(under_stds, dtype=float)
    over_err = [np.minimum(over_arr, over_std_arr), over_std_arr] if np.any(over_std_arr > 0) else None
    under_err = [np.minimum(under_arr, under_std_arr), under_std_arr] if np.any(under_std_arr > 0) else None
    plt.bar(x - width / 2, over_vals, width, label='Overestimation (Risk of Stalling)',
            color='#d9534f', edgecolor='black', yerr=over_err, capsize=4)
    plt.bar(x + width / 2, under_vals, width, label='Underestimation (Headroom)',
            color='#337ab7', edgecolor='black', yerr=under_err, capsize=4)

    plt.ylabel('Mean Error (kbps)', fontsize=12, fontweight='bold')
    plt.title(f'Bitrate Adaptation Bias: Over vs Underestimation ({num_users} Users)', fontsize=13, fontweight='bold')
    plt.xticks(x, names, fontsize=11, fontweight='bold')
    plt.legend(fontsize=10)
    plt.grid(axis='y', linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'fig_over_under_estimation.png'), dpi=300)
    plt.close()
