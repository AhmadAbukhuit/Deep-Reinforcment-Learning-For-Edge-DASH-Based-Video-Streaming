import os
import matplotlib.pyplot as plt
import numpy as np

def plot_model_efficiency(efficiency_data, save_dir):
    """
    Plots the Model Memory Footprint (KB) and Energy per Inference (uJ)
    comparing Baseline DNN, FP32-Matched (Iso-Architecture), and Proposed Hybrid BNN.
    Directly addresses Reviewer #2 (Comment 2) and Reviewer #3.
    """
    models = list(efficiency_data.keys())
    mem_values = [efficiency_data[m]['memory_kb'] for m in models]
    energy_values = [efficiency_data[m]['energy_uj'] for m in models]
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    colors = ['#d9534f', '#f0ad4e', '#5cb85c']
    
    # 1. Memory Footprint
    bars1 = ax1.bar(models, mem_values, color=colors, width=0.5, edgecolor='black', linewidth=1.2)
    ax1.set_ylabel('Deployable Model Size (KB)', fontsize=12, fontweight='bold')
    ax1.set_title('Edge Memory Footprint', fontsize=13, fontweight='bold')
    ax1.grid(axis='y', linestyle='--', alpha=0.5)
    
    for bar in bars1:
        yval = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2.0, yval + (max(mem_values)*0.02), f'{yval:.1f} KB', 
                 ha='center', va='bottom', fontsize=10, fontweight='bold')
                 
    # 2. Energy per Inference
    bars2 = ax2.bar(models, energy_values, color=colors, width=0.5, edgecolor='black', linewidth=1.2)
    ax2.set_ylabel('Estimated Energy per Inference (uJ)', fontsize=12, fontweight='bold')
    ax2.set_title('Inference Energy Consumption (45nm CMOS)', fontsize=13, fontweight='bold')
    ax2.grid(axis='y', linestyle='--', alpha=0.5)
    
    for bar in bars2:
        yval = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2.0, yval + (max(energy_values)*0.02), f'{yval:.3f} uJ', 
                 ha='center', va='bottom', fontsize=10, fontweight='bold')
                 
    plt.tight_layout()
    out_path = os.path.join(save_dir, 'fig_model_efficiency.png')
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"Saved model efficiency figure to {out_path}")
