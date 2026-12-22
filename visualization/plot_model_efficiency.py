import os
import matplotlib.pyplot as plt
import numpy as np

def plot_model_efficiency(efficiency_data, save_dir):
    """
    Plots the Model Memory Footprint (KB, log scale) and Energy per Step (uJ)
    comparing Baseline DNN, FP32-Matched (Iso-Architecture), and Proposed Hybrid BNN.
    """
    models = list(efficiency_data.keys())
    mem_values = [efficiency_data[m]['memory_kb'] for m in models]
    energy_values = [efficiency_data[m]['energy_uj'] for m in models]
    num_users = efficiency_data[models[0]].get('num_users')

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    colors = ['#d9534f', '#f0ad4e', '#5cb85c']

    # 1. Memory Footprint (Log scale so 3324.2 KB, 44.3 KB, and 5.6 KB are all readable)
    bars1 = ax1.bar(models, mem_values, color=colors, width=0.5, edgecolor='black', linewidth=1.2)
    ax1.set_yscale('log')
    ax1.set_ylim(1, max(mem_values) * 3.0)
    ax1.set_ylabel('Deployable Model Size (KB, log scale)', fontsize=12, fontweight='bold')
    mem_title = f'Edge Memory Footprint (N={num_users} Users)' if num_users else 'Edge Memory Footprint'
    ax1.set_title(mem_title, fontsize=13, fontweight='bold')
    ax1.grid(axis='y', which='both', linestyle='--', alpha=0.5)

    for bar in bars1:
        yval = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2.0, yval * 1.18, f'{yval:.1f} KB',
                 ha='center', va='bottom', fontsize=10, fontweight='bold')

    # 2. Energy per Inference Step
    bars2 = ax2.bar(models, energy_values, color=colors, width=0.5, edgecolor='black', linewidth=1.2)
    ax2.set_ylim(0, max(energy_values) * 1.18)
    energy_ylabel = f'Estimated Energy / Step ($\\mu$J, N={num_users})' if num_users else 'Estimated Energy per Inference ($\\mu$J)'
    ax2.set_ylabel(energy_ylabel, fontsize=12, fontweight='bold')
    ax2.set_title('Inference Energy Consumption (45nm CMOS)', fontsize=13, fontweight='bold')
    ax2.grid(axis='y', linestyle='--', alpha=0.5)

    for bar in bars2:
        yval = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2.0, yval + (max(energy_values) * 0.02), f'{yval:.3f} $\\mu$J',
                 ha='center', va='bottom', fontsize=10, fontweight='bold')

    plt.tight_layout()
    out_path = os.path.join(save_dir, 'fig_model_efficiency.png')
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"Saved model efficiency figure to {out_path}")
