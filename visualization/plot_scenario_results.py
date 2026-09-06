import os
import numpy as np
import matplotlib.pyplot as plt

def plot_scenario_results(results, num_users, save_dir, resolution_labels):
    labels = list(results.keys())
    colors = ['#1f77b4', '#ff7f0e'] 
    
    plt.figure(figsize=(10, 6))
    x_labels = resolution_labels 
    x = np.arange(len(x_labels))
    width = 0.35
    for i, (name, data) in enumerate(results.items()):
        counts = np.bincount(data['bitrates'], minlength=len(x_labels))
        freqs = counts / np.sum(counts) * 100
        offset = -width/2 if i == 0 else width/2 
        bars = plt.bar(x + offset, freqs, width, label=name, alpha=0.85, color=colors[i])
        for bar in bars:
            height = bar.get_height()
            if height > 0: plt.text(bar.get_x() + bar.get_width()/2., height, f'{height:.0f}%', ha='center', va='bottom', fontsize=8)

    plt.xticks(x, x_labels)
    plt.ylabel('Frequency (%)')
    # plt.title(f'Quality Distribution ({num_users} Users)')
    plt.legend()
    plt.grid(axis='y', alpha=0.3)
    plt.savefig(os.path.join(save_dir, f'bitrate_dist_users_{num_users}.png'))
    plt.close()