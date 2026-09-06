import matplotlib.pyplot as plt
import numpy as np

from src.logger import setup_logger
logger = setup_logger("PlotResults")

# --- DATA ENTRY (Derived from your Logs) ---

# Scenario 1: Low Load (5 Users)
# Metrics: [DNN_Optimized, BNN_Small_32]
# Note: DNN is the "God Mode" (LR 5e-4), BNN is your best run.
reward_5u = [-9000, -326000] 
rebuf_5u = [165, 3337]        # Seconds
bitrate_err_5u = [0.53, 0.76] # Mbps
model_size_kb = [200, 1]      # Approx sizes (DNN vs BNN)

# Scenario 2: High Load (50 Users)
# Metrics: [DNN_Baseline, BNN_Small_32, BNN_Large_128]
# Note: BNN_Small won this scenario.
reward_50u = [-5.46e7, -5.23e7, -6.10e7] 
rebuf_50u = [546000, 523000, 610000]       # Seconds
bitrate_err_50u = [1.71, 1.66, 1.95]       # Mbps

# ====================================
# PLOTTING FUNCTIONS
# ====================================

def plot_5_users_comparison():
    """
    Shows the trade-off: DNN has better performance, but BNN is smaller.
    """
    labels = ['DNN (FP32)', 'BNN (1-bit)']
    x = np.arange(len(labels))
    width = 0.35

    fig, ax1 = plt.subplots(figsize=(10, 6))

    # Bar 1: Rebuffering (Left Axis)
    bars1 = ax1.bar(x - width/2, rebuf_5u, width, label='Total Rebuffering (s)', color='#d62728', alpha=0.8)
    ax1.set_ylabel('Total Rebuffering Time (s) (Lower is Better)', color='#d62728', fontweight='bold')
    ax1.set_title('5 Users (Low Load): Performance vs. Efficiency Trade-off', fontsize=14)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=12, fontweight='bold')
    ax1.tick_params(axis='y', labelcolor='#d62728')
    ax1.grid(axis='y', linestyle='--', alpha=0.5)

    # Bar 2: Model Size (Right Axis) - To show the efficiency win
    ax2 = ax1.twinx()
    bars2 = ax2.bar(x + width/2, model_size_kb, width, label='Model Size (KB)', color='#2ca02c', alpha=0.8)
    ax2.set_ylabel('Model Memory Footprint (KB) (Lower is Better)', color='#2ca02c', fontweight='bold')
    ax2.tick_params(axis='y', labelcolor='#2ca02c')
    ax2.set_yscale('log') # Log scale to show the massive difference

    # Add data labels
    for bar in bars1:
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                f'{int(height)}s', ha='center', va='bottom', fontsize=10)
    
    for bar in bars2:
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height,
                f'{int(height)} KB', ha='center', va='bottom', fontsize=10)

    # Legend
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper center')

    plt.tight_layout()
    plt.savefig('comparison_5_users.png', dpi=300)
    logger.info("Saved 'comparison_5_users.png'")


def plot_50_users_comparison():
    """
    Shows the "Robustness" win: Small BNN beats everyone in chaos.
    """
    labels = ['DNN (128)', 'BNN (32 - Proposed)', 'BNN (128 - Large)']
    x = np.arange(len(labels))
    width = 0.25

    fig, ax = plt.subplots(figsize=(12, 6))

    # Plot Rebuffering (The most critical metric for congestion)
    bars = ax.bar(x, rebuf_50u, width, color=['#1f77b4', '#ff7f0e', '#aec7e8'])

    # Highlight the winner
    bars[1].set_color('#2ca02c') # Green for the winner
    bars[1].set_edgecolor('black')
    bars[1].set_linewidth(2)

    ax.set_ylabel('Total Rebuffering Time (s)', fontsize=12)
    ax.set_title('50 Users (High Load): Robustness Under Congestion', fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_ylim(500000, 620000) # Zoom in to see the difference clearly
    ax.grid(axis='y', linestyle='--', alpha=0.5)

    # Add Percentage Improvement Annotation
    diff = rebuf_50u[0] - rebuf_50u[1]
    percent = (diff / rebuf_50u[0]) * 100
    
    # Arrow annotation
    ax.annotate(f'BNN (32) Reduces Stalling\nby {percent:.1f}% vs DNN',
                xy=(1, rebuf_50u[1]), xycoords='data',
                xytext=(0.2, 580000), textcoords='data',
                arrowprops=dict(facecolor='black', shrink=0.05),
                fontsize=11, fontweight='bold', color='#2ca02c')

    # Add values on top
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{int(height):,}', ha='center', va='bottom', fontsize=10)

    plt.tight_layout()
    plt.savefig('comparison_50_users.png', dpi=300)
    logger.info("Saved 'comparison_50_users.png'")


def plot_bitrate_accuracy():
    """
    Comparing Bitrate Error across all scenarios.
    """
    labels = ['Low Load (5 Users)', 'High Load (50 Users)']
    dnn_err = [0.53, 1.71]
    bnn_err = [0.76, 1.66] # BNN Small

    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))
    rects1 = ax.bar(x - width/2, dnn_err, width, label='DNN Agent', color='#1f77b4')
    rects2 = ax.bar(x + width/2, bnn_err, width, label='BNN Agent (Proposed)', color='#ff7f0e')

    ax.set_ylabel('Bitrate Prediction Error (Mbps) (Lower is Better)')
    # ax.set_title('Bandwidth Prediction Accuracy: DNN vs BNN', fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=12)
    ax.legend()
    ax.grid(axis='y', linestyle='--', alpha=0.3)

    # Add label values
    def autolabel(rects):
        for rect in rects:
            height = rect.get_height()
            ax.annotate(f'{height:.2f}',
                        xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 3),  # 3 points vertical offset
                        textcoords="offset points",
                        ha='center', va='bottom')

    autolabel(rects1)
    autolabel(rects2)

    plt.tight_layout()
    plt.savefig('comparison_bitrate_error.png', dpi=300)
    logger.info("Saved 'comparison_bitrate_error.png'")

if __name__ == "__main__":
    # Set style
    plt.style.use('default') 
    
    logger.info("Generating plots...")
    plot_5_users_comparison()
    plot_50_users_comparison()
    plot_bitrate_accuracy()
    logger.info("All plots generated successfully.")