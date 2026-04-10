import matplotlib.pyplot as plt
import matplotlib.patches as patches

from src.logger import setup_logger
logger = setup_logger("SystemDesign")

def draw_system_architecture():
    """
    Draws the Edge-DASH System Architecture highlighting the BNN Agent.
    """
    logger.info("Generating System Architecture Diagram...")
    fig, ax = plt.subplots(figsize=(12, 7))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 8)
    ax.axis('off') # Turn off axis for a diagram

    # --- THE NODES (Boxes) ---
    
    # User (Client)
    ax.add_patch(patches.Rectangle((1, 2), 2, 2, linewidth=2, edgecolor='black', facecolor='#aec7e8'))
    ax.text(2, 3, "Edge Client\n(User)", ha='center', va='center', fontsize=12, fontweight='bold')
    
    # MEC Server (The Edge) - The big box
    ax.add_patch(patches.Rectangle((5, 1), 4, 6, linewidth=2, edgecolor='black', facecolor='#ffbb78', linestyle='--'))
    ax.text(7, 6.5, "MEC Server / Base Station", ha='center', va='center', fontsize=14, fontweight='bold')

    # The Agent (Inside MEC) - The "Brain"
    ax.add_patch(patches.Rectangle((5.5, 3), 3, 2, linewidth=3, edgecolor='#d62728', facecolor='white'))
    ax.text(7, 4.5, "Proposed\nBNN Agent", ha='center', va='center', fontsize=12, fontweight='bold', color='#d62728')
    
    # Cloud (Internet)
    ax.add_patch(patches.Cloud((9.5, 3), 2, 1, linewidth=2, edgecolor='gray', facecolor='#f7f7f7', style='simple'))
    ax.text(10.5, 3.5, "Cloud / Internet\n(Backhaul)", ha='center', va='center', fontsize=10)

    # --- THE FLOW (Arrows) ---

    # State Flow: User -> Agent
    ax.annotate("", xy=(5.5, 3.5), xytext=(3, 3.5), arrowprops=dict(arrowstyle="->", lw=2, color='blue'))
    ax.text(4.25, 3.6, "State $S_t$\n(Buffer, Throughput)", ha='center', va='bottom', fontsize=10, color='blue')

    # Action Flow: Agent -> User
    ax.annotate("", xy=(3, 2.5), xytext=(5.5, 2.5), arrowprops=dict(arrowstyle="->", lw=2, color='green'))
    ax.text(4.25, 2.6, "Action $A_t$\n(Selected Bitrate)", ha='center', va='top', fontsize=10, color='green')

    # Video Flow: Agent -> User
    ax.annotate("", xy=(3, 2.2), xytext=(5, 2.2), arrowprops=dict(arrowstyle="->", lw=2, color='black', linestyle='dashed'))
    ax.text(4, 1.8, "Video Chunks", ha='center', va='top', fontsize=10, style='italic')

    # Internal MEC Flow: Agent -> Cache/Transcoder
    ax.text(7, 3.5, "Inference\n(Binary Ops)", ha='center', va='center', fontsize=9, style='italic')

    plt.title("Fig 1. Proposed Edge-DASH Architecture with BNN Agent", fontsize=16)
    plt.tight_layout()
    plt.savefig('system_architecture.png', dpi=300)
    logger.info("Saved 'system_architecture.png'")

if __name__ == "__main__":
    draw_system_architecture()