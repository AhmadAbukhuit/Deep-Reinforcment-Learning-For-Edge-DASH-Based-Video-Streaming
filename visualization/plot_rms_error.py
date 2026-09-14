import os
import numpy as np
import matplotlib.pyplot as plt

def plot_rms_error(agents, num_users, save_dir):
    """
    Plots the real RMS bitrate error over episodes for each agent,
    and plots the Overestimation vs Underestimation breakdown.
    Directly addresses Reviewer #2 (Comment 4).
    """
    # 1. Plot RMS Error Evolution
    plt.figure(figsize=(9, 5))
    window = 30
    
    colors = {'DNN': '#d9534f', 'FP32-Matched': '#f0ad4e', 'Proposed BNN': '#5cb85c'}
    linestyles = {'DNN': '--', 'FP32-Matched': ':', 'Proposed BNN': '-'}
    
    for name, agent in agents.items():
        if hasattr(agent, 'rms_error_history') and len(agent.rms_error_history) > 0:
            data = agent.rms_error_history
            if len(data) >= window:
                smoothed = np.convolve(data, np.ones(window)/window, mode='valid')
                plt.plot(smoothed, label=name, color=colors.get(name, 'blue'), 
                         linestyle=linestyles.get(name, '-'), linewidth=2)
            else:
                plt.plot(data, label=name, color=colors.get(name, 'blue'), linewidth=2)

    plt.xlabel('Episode', fontsize=12, fontweight='bold')
    plt.ylabel('Bitrate Error RMSE (Kbps)', fontsize=12, fontweight='bold')
    plt.title(f'Bitrate Tracking RMSE ({num_users} Users)', fontsize=13, fontweight='bold')
    plt.legend(fontsize=11)
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'fig_rms_error.png'), dpi=300)
    plt.close()

    # 2. Plot Overestimation vs Underestimation
    names = list(agents.keys())
    over_vals = [getattr(agents[name], 'eval_overestimation', 0.0) for name in names]
    under_vals = [getattr(agents[name], 'eval_underestimation', 0.0) for name in names]

    x = np.arange(len(names))
    width = 0.35

    plt.figure(figsize=(9, 5))
    plt.bar(x - width/2, over_vals, width, label='Overestimation (Risk of Stalling)', color='#d9534f', edgecolor='black')
    plt.bar(x + width/2, under_vals, width, label='Underestimation (Headroom)', color='#337ab7', edgecolor='black')

    plt.ylabel('Mean Error (Kbps)', fontsize=12, fontweight='bold')
    plt.title(f'Bitrate Adaptation Bias: Over vs Underestimation ({num_users} Users)', fontsize=13, fontweight='bold')
    plt.xticks(x, names, fontsize=11, fontweight='bold')
    plt.legend(fontsize=10)
    plt.grid(axis='y', linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'fig_over_under_estimation.png'), dpi=300)
    plt.close()