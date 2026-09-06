import os
import numpy as np
import matplotlib.pyplot as plt

def plot_rms_error(agents, num_users, save_dir):
    """ Plots the RMS of bitrate error over episodes for each agent."""
    plt.figure(figsize=(10, 6))
    window = 100
    
    for name, agent in agents.items():
        if hasattr(agent, 'rms_error_history'):
            data = agent.rms_error_history
            if len(data) >= window:
                smoothed = np.convolve(data, np.ones(window)/window, mode='valid')
                plt.plot(smoothed, label=name, linewidth=2)
            else:
                plt.plot(data, label=name, linewidth=2)

    # plt.title(f'Root Mean Square (RMS) of Bitrate Error ({num_users} Users)', fontsize=14)
    plt.xlabel('Episode')
    plt.ylabel('RMS Error (Kbps)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(save_dir, 'fig_rms_error.png'))
    plt.close()