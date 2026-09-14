import os
import numpy as np
import matplotlib.pyplot as plt

def plot_scalability_analysis(experiment_data, results_dir):
    """
    Plots the full scalability suite across user loads:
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
    
    # 1. Rebuffering Scalability
    plt.figure(figsize=(8, 5))
    for m in models:
        vals = [experiment_data[u][m]['rebuf'] for u in user_counts]
        plt.plot(user_counts, vals, markers.get(m, 'o-'), label=m, color=colors.get(m, 'blue'), linewidth=2.2, markersize=8)
    plt.xlabel('Number of Users', fontsize=12, fontweight='bold')
    plt.ylabel('Total Rebuffering (s)', fontsize=12, fontweight='bold')
    plt.title('Impact of Network Load on Rebuffering Duration', fontsize=13, fontweight='bold')
    plt.legend(fontsize=11)
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, 'final_scalability_rebuf.png'), dpi=300)
    plt.close()

    # 2. Visual Stability (Switches)
    plt.figure(figsize=(8, 5))
    for m in models:
        vals = [experiment_data[u][m]['switches'] for u in user_counts]
        plt.plot(user_counts, vals, markers.get(m, 'o-'), label=m, color=colors.get(m, 'blue'), linewidth=2.2, markersize=8)
    plt.xlabel('Number of Users', fontsize=12, fontweight='bold')
    plt.ylabel('Avg Bitrate Switches per Step', fontsize=12, fontweight='bold')
    plt.title('Visual Stability across Network Densities', fontsize=13, fontweight='bold')
    plt.legend(fontsize=11)
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, 'final_scalability_stability.png'), dpi=300)
    plt.close()

    # 3. Average Bitrate
    plt.figure(figsize=(8, 5))
    for m in models:
        vals = [experiment_data[u][m]['avg_bitrate_kbps'] for u in user_counts]
        plt.plot(user_counts, vals, markers.get(m, 'o-'), label=m, color=colors.get(m, 'blue'), linewidth=2.2, markersize=8)
    plt.xlabel('Number of Users', fontsize=12, fontweight='bold')
    plt.ylabel('Average Bitrate (Kbps)', fontsize=12, fontweight='bold')
    plt.title('Average Bitrate Allocation under Scaled Load', fontsize=13, fontweight='bold')
    plt.legend(fontsize=11)
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, 'final_scalability_bitrate.png'), dpi=300)
    plt.close()

    # 4. Total Net QoE
    plt.figure(figsize=(8, 5))
    for m in models:
        vals = [experiment_data[u][m]['net_qoe'] for u in user_counts]
        plt.plot(user_counts, vals, markers.get(m, 'o-'), label=m, color=colors.get(m, 'blue'), linewidth=2.2, markersize=8)
    plt.xlabel('Number of Users', fontsize=12, fontweight='bold')
    plt.ylabel('Average Net QoE Score', fontsize=12, fontweight='bold')
    plt.title('Overall QoE Satisfaction vs Network Congestion', fontsize=13, fontweight='bold')
    plt.legend(fontsize=11)
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, 'final_scalability_qoe.png'), dpi=300)
    plt.close()

    # 5. QoE Breakdown at Max Load (50 Users)
    max_u = max(user_counts)
    if max_u in experiment_data:
        high_load_data = experiment_data[max_u]
        categories = ['Quality Utility (+)', 'Rebuffer Penalty (-)', 'Switch Penalty (-)', 'Net QoE']
        
        x = np.arange(len(categories))
        width = 0.25
        
        plt.figure(figsize=(10, 5.5))
        for idx, m in enumerate(models):
            q_val = high_load_data[m]['quality_utility']
            reb_val = high_load_data[m]['rebuf_penalty']
            sw_val = high_load_data[m]['switch_penalty']
            net_val = high_load_data[m]['net_qoe']
            
            vals = [q_val, reb_val, sw_val, net_val]
            offset = (idx - len(models)/2.0 + 0.5) * width
            plt.bar(x + offset, vals, width, label=m, color=colors.get(m, 'blue'), edgecolor='black', alpha=0.9)

        plt.xticks(x, categories, fontsize=11, fontweight='bold')
        plt.ylabel('Component Value (QoE units)', fontsize=12, fontweight='bold')
        plt.title(f'Comprehensive QoE Decomposition at Peak Congestion ({max_u} Users)', fontsize=13, fontweight='bold')
        plt.legend(fontsize=11)
        plt.grid(axis='y', linestyle='--', alpha=0.5)
        plt.tight_layout()
        plt.savefig(os.path.join(results_dir, 'final_qoe_breakdown.png'), dpi=300)
        plt.close()