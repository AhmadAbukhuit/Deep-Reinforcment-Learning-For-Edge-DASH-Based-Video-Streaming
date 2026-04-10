import os
import numpy as np
import matplotlib.pyplot as plt

def plot_scalability_analysis(experiment_data , results_dir):
    user_counts = sorted(experiment_data.keys())
    
    dnn_rebuf, bnn_rebuf = [], []
    dnn_bitrate, bnn_bitrate = [], []
    dnn_switch, bnn_switch = [], []
    
    for u in user_counts:
        res = experiment_data[u]
        dnn_rebuf.append(res['Paper DNN (Baseline)']['rebuf'])
        bnn_rebuf.append(res['Proposed BNN']['rebuf'])
        dnn_bitrate.append(res['Paper DNN (Baseline)']['avg_bitrate_kbps'])
        bnn_bitrate.append(res['Proposed BNN']['avg_bitrate_kbps'])
        dnn_switch.append(res['Paper DNN (Baseline)']['switches'])
        bnn_switch.append(res['Proposed BNN']['switches'])

    plt.figure(figsize=(8, 5))
    plt.plot(user_counts, dnn_rebuf, 'o--', label='Paper DNN', linewidth=2, markersize=8)
    plt.plot(user_counts, bnn_rebuf, 'o-', label='Proposed BNN', linewidth=2, markersize=8)
    plt.xlabel('Number of Users')
    plt.ylabel('Total Rebuffering (s)')
    plt.title('Impact of Congestion on Rebuffering')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(results_dir, 'final_scalability_rebuf.png'))

    plt.figure(figsize=(8, 5))
    plt.plot(user_counts, dnn_bitrate, 'o--', label='Paper DNN', linewidth=2, markersize=8)
    plt.plot(user_counts, bnn_bitrate, 'o-', label='Proposed BNN', linewidth=2, markersize=8)
    plt.xlabel('Number of Users')
    plt.ylabel('Average Bitrate (Kbps)')
    plt.title('Video Quality Maintenance')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(results_dir, 'final_scalability_bitrate.png'))
    
    plt.figure(figsize=(8, 5))
    plt.plot(user_counts, dnn_switch, 'o--', label='Paper DNN', linewidth=2, markersize=8)
    plt.plot(user_counts, bnn_switch, 'o-', label='Proposed BNN', linewidth=2, markersize=8)
    plt.xlabel('Number of Users')
    plt.ylabel('Avg Switches per Step')
    plt.title('Visual Stability')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(results_dir, 'final_scalability_stability.png'))