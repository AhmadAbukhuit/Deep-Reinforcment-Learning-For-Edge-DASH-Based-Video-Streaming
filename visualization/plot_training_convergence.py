import os
import numpy as np
import matplotlib.pyplot as plt

def plot_training_convergence(agents, num_users, save_dir):
    """ Plots the training convergence (total reward per episode) for each agent."""
    plt.figure(figsize=(10, 6))
    window = 100
    
    for name, agent in agents.items():
        if hasattr(agent, 'training_history'):
            data = agent.training_history
            if len(data) >= window:
                smoothed = np.convolve(data, np.ones(window)/window, mode='valid')
                plt.plot(smoothed, label=name, linewidth=2)
            else:
                plt.plot(data, label=name, linewidth=2)

    # plt.title(f'Training Convergence ({num_users} Users)', fontsize=14)
    plt.xlabel('Episode')
    plt.ylabel('Total Reward')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(save_dir, 'fig_convergence.png'))
    plt.close()