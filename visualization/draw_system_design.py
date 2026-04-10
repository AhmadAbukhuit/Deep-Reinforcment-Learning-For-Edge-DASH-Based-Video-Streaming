import matplotlib.pyplot as plt
import matplotlib.patches as patches

from src.logger import setup_logger

logger = setup_logger("SystemDesign")

def draw_proposed_system_design():
    """
    Generates a publication-ready System Architecture diagram for 
    the Robust and Lightweight Edge-DASH framework (BNN-DDPG).
    """
    logger.info("Generating Proposed System Architecture Diagram...")
    
    # 1. Setup Canvas
    fig, ax = plt.subplots(figsize=(18, 9))
    ax.set_xlim(0, 18)
    ax.set_ylim(0, 9)
    ax.axis('off')
    
    # --- Color Palette ---
    c_agent_frame = '#E0E0E0'   # Light Grey
    c_env_frame   = '#FFF8E1'   # Light Yellow
    c_actor       = '#E1BEE7'   # Purple (BNN)
    c_critic      = '#B3E5FC'   # Blue (Q)
    c_memory      = '#FFE0B2'   # Orange
    c_mec         = '#C8E6C9'   # Green
    c_cloud       = '#E3F2FD'   # Blue Cloud
    c_users       = '#FFCDD2'   # Red
    
    # ==========================================
    # 1. THE AGENT BLOCK (Left)
    # ==========================================
    # Main Frame
    agent_rect = patches.FancyBboxPatch((0.5, 0.5), 7.5, 8.0, boxstyle="round,pad=0.2", 
                                        ec='gray', fc='white', linestyle='--', lw=2)
    ax.add_patch(agent_rect)
    ax.text(4.25, 8.8, "Proposed BNN-DDPG Agent", ha='center', fontsize=14, fontweight='bold', color='#424242')

    # --- Actor Network (BNN) ---
    actor_box = patches.FancyBboxPatch((1.5, 5.5), 2.5, 2.5, boxstyle="round,pad=0.1", fc=c_actor, ec='gray')
    ax.add_patch(actor_box)
    ax.text(2.75, 7.6, "Actor (Policy)", ha='center', fontweight='bold')
    ax.text(2.75, 6.8, "BNN\n(1-bit Weights)", ha='center', va='center', fontsize=9, fontweight='bold', color='#4A148C')
    # Binary Icon
    ax.text(2.75, 6.0, r"$\{-1, +1\}$", ha='center', fontsize=12, fontweight='bold')

    # --- Critic Network (Q) ---
    critic_box = patches.FancyBboxPatch((4.5, 5.5), 2.5, 2.5, boxstyle="round,pad=0.1", fc=c_critic, ec='gray')
    ax.add_patch(critic_box)
    ax.text(5.75, 7.6, "Critic (Value)", ha='center', fontweight='bold')
    ax.text(5.75, 6.8, "Q-Network", ha='center', va='center', fontsize=9)
    ax.text(5.75, 6.0, r"$Q(s, a)$", ha='center', fontsize=11, style='italic')

    # --- Experience Replay ---
    mem_box = patches.FancyBboxPatch((2.5, 1.5), 3.5, 2.0, boxstyle="round,pad=0.1", fc=c_memory, ec='gray')
    ax.add_patch(mem_box)
    ax.text(4.25, 3.1, "Experience Replay", ha='center', fontweight='bold')
    # Buffer items
    ax.text(4.25, 2.4, r"$(S_t, A_t, R_t, S_{t+1})$", ha='center', fontsize=10, bbox=dict(facecolor='white', edgecolor='none', alpha=0.7))

    # --- Internal Agent Arrows ---
    # Memory -> Critic (Batch)
    ax.annotate("", xy=(5.75, 5.4), xytext=(5.0, 3.6), arrowprops=dict(arrowstyle="->", lw=1.5, color='gray'))
    # Critic -> Actor (Gradient)
    ax.annotate("", xy=(4.1, 6.75), xytext=(4.5, 6.75), arrowprops=dict(arrowstyle="->", lw=1.5, color='gray'))
    
    # ==========================================
    # 2. THE ENVIRONMENT BLOCK (Right)
    # ==========================================
    # Main Frame
    env_rect = patches.FancyBboxPatch((10.0, 0.5), 7.5, 8.0, boxstyle="round,pad=0.2", 
                                      ec='#FBC02D', fc=c_env_frame, lw=2)
    ax.add_patch(env_rect)
    ax.text(13.75, 8.8, "Edge-DASH Environment", ha='center', fontsize=14, fontweight='bold', color='#E65100')

    # --- Cloud (Top) ---
    cloud = patches.Ellipse((13.75, 7.2), 3.0, 1.2, fc=c_cloud, ec='#90CAF9')
    ax.add_patch(cloud)
    ax.text(13.75, 7.2, "Cloud Repository", ha='center', fontweight='bold')

    # --- MEC / Macro (Middle) ---
    mec = patches.Ellipse((13.75, 5.0), 5.0, 2.0, fc=c_mec, ec='#81C784')
    ax.add_patch(mec)
    ax.text(13.75, 5.5, "Macro BS (MEC)", ha='center', fontweight='bold', color='#1B5E20')
    # Agent deployed here icon
    ax.add_patch(patches.Rectangle((12.5, 4.5), 0.6, 0.6, fc='#424242'))
    ax.text(12.8, 4.8, "AI", color='white', ha='center', va='center', fontsize=7, fontweight='bold')
    ax.text(13.75, 4.5, "Transcoding / Cache", ha='center', fontsize=8)

    # --- Small Cells (Lower Middle) ---
    for i in range(3):
        x_sc = 11.5 + i*2.25
        ax.plot([x_sc, x_sc], [3.2, 3.8], color='gray', lw=3)
        ax.plot([x_sc-0.3, x_sc+0.3], [3.5, 3.5], color='gray', lw=2)
    ax.text(13.75, 2.9, "Small Cells", ha='center', fontsize=9)

    # --- Users (Bottom) ---
    users_bg = patches.FancyBboxPatch((11.0, 1.0), 5.5, 1.0, boxstyle="round,pad=0.1", fc=c_users, ec='#EF9A9A')
    ax.add_patch(users_bg)
    ax.text(13.75, 1.5, "Edge Clients (Users)", ha='center', fontweight='bold', color='#C62828')

    # ==========================================
    # 3. GLOBAL CONNECTIONS (The Loop)
    # ==========================================
    style_arrow = "Simple, tail_width=0.8, head_width=6, head_length=8"
    kw = dict(arrowstyle=style_arrow, color='black', zorder=10)

    # A. ACTION PATH (Actor -> MEC)
    # Path: Top Left -> Top Right
    ax.add_patch(patches.FancyArrowPatch((4.0, 8.0), (10.0, 8.0), **kw))
    ax.text(7.0, 8.2, r"Action $A_t$", ha='center', fontsize=12, fontweight='bold', color='#2E7D32')
    ax.text(7.0, 7.8, "(Bitrate Selection)", ha='center', fontsize=9)

    # B. REWARD PATH (Env -> Memory)
    # Path: Middle Right -> Middle Left
    ax.add_patch(patches.FancyArrowPatch((10.0, 2.5), (6.1, 2.5), **kw))
    ax.text(8.0, 2.7, r"Reward $R_t$", ha='center', fontsize=11, fontweight='bold', color='#C62828')
    ax.text(8.0, 2.2, "(QoE Metric)", ha='center', fontsize=9)

    # C. STATE PATH (Users -> Memory)
    # Path: Bottom Right -> Bottom Left -> Up
    # Use lines for the square shape, arrow at end
    ax.plot([13.75, 13.75], [1.0, 0.5], color='black', lw=2) # Down from users
    ax.plot([13.75, 4.25], [0.5, 0.5], color='black', lw=2)  # Left
    ax.plot([4.25, 4.25], [0.5, 1.4], color='black', lw=2)   # Up to memory
    # Arrowhead at memory
    ax.arrow(4.25, 1.2, 0, 0.1, head_width=0.2, head_length=0.2, fc='black', ec='black')
    ax.text(9.0, 0.7, r"State $S_t$ (Buffer, Throughput)", ha='center', fontsize=11, fontweight='bold', color='#1565C0')

    plt.tight_layout()
    plt.savefig('proposed_system_design.png', dpi=300)
    logger.info("Saved 'proposed_system_design.png'")

if __name__ == "__main__":
    draw_proposed_system_design()