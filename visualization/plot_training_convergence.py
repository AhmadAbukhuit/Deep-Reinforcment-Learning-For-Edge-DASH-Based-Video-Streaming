import os
import numpy as np
import matplotlib.pyplot as plt


def plot_training_convergence(agents, num_users, save_dir):
    """ Plots the training convergence (average episode reward, mean ± std across seeds). """
    plt.figure(figsize=(9, 5))
    window = 20

    colors = {'DNN': '#d9534f', 'FP32-Matched': '#f0ad4e', 'Proposed BNN': '#5cb85c'}
    linestyles = {'DNN': '--', 'FP32-Matched': ':', 'Proposed BNN': '-'}

    for name, agent in agents.items():
        c = colors.get(name, 'blue')
        ls = linestyles.get(name, '-')

        if hasattr(agent, 'training_history_seeds') and len(agent.training_history_seeds) > 0:
            curves = []
            for data in agent.training_history_seeds:
                if len(data) >= window:
                    curves.append(np.convolve(data, np.ones(window) / window, mode='valid'))
                else:
                    curves.append(np.asarray(data, dtype=float))
            min_len = min(len(cv) for cv in curves)
            arr = np.vstack([cv[:min_len] for cv in curves])
            mean = arr.mean(axis=0)
            std = arr.std(axis=0)
            start_ep = (window - 1) if len(agent.training_history_seeds[0]) >= window else 0
            episodes = np.arange(start_ep, start_ep + min_len)
            plt.plot(episodes, mean, label=name, color=c, linestyle=ls, linewidth=2.2)
            if len(curves) > 1:
                plt.fill_between(episodes, mean - std, mean + std, color=c, alpha=0.18)
        elif hasattr(agent, 'training_history') and len(agent.training_history) > 0:
            data = agent.training_history
            if len(data) >= window:
                smoothed = np.convolve(data, np.ones(window) / window, mode='valid')
                episodes = np.arange(window - 1, len(data))
                plt.plot(episodes, smoothed, label=name, color=c, linestyle=ls, linewidth=2)
            else:
                plt.plot(np.arange(len(data)), data, label=name, color=c, linestyle=ls, linewidth=2)

    plt.xlabel('Episode', fontsize=12, fontweight='bold')
    plt.ylabel('Episodic Net QoE per User', fontsize=12, fontweight='bold')
    plt.title(f'Training Convergence ({num_users} Users)', fontsize=13, fontweight='bold')
    plt.legend(fontsize=11)
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'fig_convergence.png'), dpi=300)
    plt.close()
