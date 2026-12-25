import os
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon, Circle


def draw_radio_tower(ax, x, y_base, height=0.85, color='#616161'):
    """Draws a clean miniature cellular base station tower icon."""
    half_w = 0.24
    # A-frame legs
    ax.plot([x - half_w, x], [y_base, y_base + height], color=color, lw=2.0, zorder=4)
    ax.plot([x + half_w, x], [y_base, y_base + height], color=color, lw=2.0, zorder=4)
    # Cross braces
    for frac in (0.30, 0.58):
        yy = y_base + height * frac
        hw = half_w * (1.0 - frac)
        ax.plot([x - hw, x + hw], [yy, yy], color=color, lw=1.4, zorder=4)
    # Antenna mast and tip
    ax.plot([x, x], [y_base + height, y_base + height + 0.16], color=color, lw=2.2, zorder=4)
    ax.add_patch(Circle((x, y_base + height + 0.20), 0.055, fc=color, ec=color, zorder=5))
    # Signal arcs
    for r in (0.16, 0.29):
        for ang1, ang2 in ((-35, 35), (145, 215)):
            arc = patches.Arc((x, y_base + height + 0.20), 2 * r, 2 * r,
                              theta1=ang1, theta2=ang2, color='#757575', lw=1.3, zorder=3)
            ax.add_patch(arc)


def draw_cloud(ax, cx, cy, w=3.8, h=1.25, fc='#90CAF9', ec='#1E88E5'):
    """Draws a clean multi-lobe cloud icon."""
    lobes = [
        (cx - 1.15, cy - 0.10, 0.85, 0.55),
        (cx - 0.55, cy + 0.24, 1.00, 0.62),
        (cx + 0.25, cy + 0.28, 1.05, 0.66),
        (cx + 1.05, cy + 0.02, 0.85, 0.56),
        (cx + 0.00, cy - 0.22, 2.30, 0.45),
    ]
    for lx, ly, lw_e, lh_e in lobes:
        ax.add_patch(patches.Ellipse((lx, ly), lw_e * 2 * 0.52, lh_e * 2 * 0.58,
                                     fc=fc, ec=ec, lw=1.6, zorder=2))
    # Smooth interior fill over overlapping edges
    for lx, ly, lw_e, lh_e in lobes:
        ax.add_patch(patches.Ellipse((lx, ly), lw_e * 2 * 0.49, lh_e * 2 * 0.55,
                                     fc=fc, ec='none', zorder=3))


def draw_proposed_system_design():
    """
    Generates a publication-ready System Architecture diagram for
    the Robust and Lightweight Edge-DASH framework (Hybrid BNN-PPO).
    """
    fig, ax = plt.subplots(figsize=(16, 8.2))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 8.2)
    ax.axis('off')

    # --- Color Palette ---
    c_agent_bg    = '#EEEEEE'
    c_agent_ec    = '#757575'
    c_env_bg      = '#FFF3CD'
    c_env_ec      = '#C79100'
    c_actor_bg    = '#E1BEE7'
    c_actor_ec    = '#7B1FA2'
    c_critic_bg   = '#BBDEFB'
    c_critic_ec   = '#1976D2'
    c_adv_bg      = '#FFE0B2'
    c_adv_ec      = '#EF6C00'
    c_mec_bg      = '#C8E6C9'
    c_mec_ec      = '#388E3C'
    c_users_bg    = '#FFCDD2'
    c_users_ec    = '#C62828'
    c_action      = '#4CAF50'
    c_reward      = '#E53935'
    c_state       = '#1E88E5'

    # ==========================================================
    # 1. LEFT PANEL: PROPOSED HYBRID BNN-A2C AGENT (ON-POLICY)
    # ==========================================================
    agent_panel = FancyBboxPatch(
        (0.45, 1.35), 6.55, 5.75,
        boxstyle="round,pad=0.15,rounding_size=0.30",
        fc=c_agent_bg, ec=c_agent_ec, linestyle='--', lw=2.0, zorder=1
    )
    ax.add_patch(agent_panel)
    ax.text(3.725, 6.80, "Proposed Hybrid BNN-PPO Agent",
            ha='center', va='center', fontsize=14.0, fontweight='bold', color='#212121', zorder=5)
    ax.text(3.725, 6.45, "(On-Policy Clipped PPO + GAE, No Replay)",
            ha='center', va='center', fontsize=9.8, style='italic', color='#555555', zorder=5)

    # Actor Box
    actor_box = FancyBboxPatch(
        (0.85, 4.02), 2.65, 2.08,
        boxstyle="round,pad=0.08,rounding_size=0.18",
        fc=c_actor_bg, ec=c_actor_ec, lw=1.8, zorder=3
    )
    ax.add_patch(actor_box)
    ax.text(2.175, 5.76, "Shared Actor (Policy)", ha='center', va='center',
            fontsize=11.3, fontweight='bold', color='#4A148C', zorder=5)
    ax.text(2.175, 5.18, "Hybrid BNN (1-bit Core)\nWeights $\\{-1, +1\\}$",
            ha='center', va='center', fontsize=9.6, color='#212121', zorder=5)
    ax.text(2.175, 4.46, "FP32 I/O + Softmax\n$\\pi_\\theta(a_{u,t} \\mid S_t)$",
            ha='center', va='center', fontsize=9.6, color='#4A148C', fontweight='bold', zorder=5)

    # Critic Box
    critic_box = FancyBboxPatch(
        (3.95, 4.02), 2.65, 2.08,
        boxstyle="round,pad=0.08,rounding_size=0.18",
        fc=c_critic_bg, ec=c_critic_ec, lw=1.8, zorder=3
    )
    ax.add_patch(critic_box)
    ax.text(5.275, 5.76, "Per-User Context Critic", ha='center', va='center',
            fontsize=11.0, fontweight='bold', color='#0D47A1', zorder=5)
    ax.text(5.275, 5.18, "Local + Mean-Pooled\nCell Context (Training Only)",
            ha='center', va='center', fontsize=9.2, color='#212121', zorder=5)
    ax.text(5.275, 4.46, "$V_\\phi(s_{u,t}, \\bar{h}_t)$\n(1-bit Hidden Core)",
            ha='center', va='center', fontsize=9.8, color='#0D47A1', fontweight='bold', zorder=5)

    # On-Policy Rollout & Advantage Box
    adv_box = FancyBboxPatch(
        (1.05, 1.75), 5.35, 1.48,
        boxstyle="round,pad=0.08,rounding_size=0.18",
        fc=c_adv_bg, ec=c_adv_ec, lw=1.8, zorder=3
    )
    ax.add_patch(adv_box)
    ax.text(3.725, 2.90, "On-Policy PPO Rollout & GAE Update", ha='center', va='center',
            fontsize=11.5, fontweight='bold', color='#BF360C', zorder=5)
    ax.text(3.725, 2.40, "$(S_t, A_t, r_{u,t}) \\;\\longrightarrow\\; \\hat{A}_{u,t}^{\\mathrm{GAE}} \\;|\\; \\mathrm{Clip}(\\epsilon) + \\lambda H(\\pi)$",
            ha='center', va='center', fontsize=9.9, color='#212121',
            bbox=dict(facecolor='white', edgecolor='#FFCC80', boxstyle='round,pad=0.22', alpha=0.9), zorder=5)
    ax.text(3.725, 1.94, "STE Gradients  +  Latent Weight Clamping $[-1, 1]$",
            ha='center', va='center', fontsize=9.4, style='italic', color='#4E342E', zorder=5)

    # Internal Arrows inside Agent
    # Advantage -> Actor (Policy Grad + Entropy)
    ax.annotate("", xy=(1.85, 3.95), xytext=(1.85, 3.30),
                arrowprops=dict(arrowstyle="-|>", lw=2.0, color='#6A1B9A', mutation_scale=14), zorder=6)
    ax.text(1.75, 3.63, "Policy Grad\n+ Entropy", ha='right', va='center',
            fontsize=8.6, color='#4A148C', fontweight='bold')

    # Critic -> Advantage (Value Baseline)
    ax.annotate("", xy=(4.75, 3.30), xytext=(4.75, 3.95),
                arrowprops=dict(arrowstyle="-|>", lw=2.0, color='#1565C0', mutation_scale=14), zorder=6)
    ax.text(4.65, 3.63, "Value\n$V_\\phi(s_{u,t},\\bar{h}_t)$", ha='right', va='center',
            fontsize=8.2, color='#0D47A1', fontweight='bold')

    # Advantage -> Critic (Value Loss)
    ax.annotate("", xy=(5.65, 3.95), xytext=(5.65, 3.30),
                arrowprops=dict(arrowstyle="-|>", lw=2.0, color='#EF6C00', mutation_scale=14), zorder=6)
    ax.text(5.75, 3.63, "Value\nLoss", ha='left', va='center',
            fontsize=8.6, color='#BF360C', fontweight='bold')

    # ==========================================================
    # 2. RIGHT PANEL: EDGE-DASH ENVIRONMENT (4 TIERS)
    # ==========================================================
    env_panel = FancyBboxPatch(
        (9.65, 1.35), 5.90, 5.75,
        boxstyle="round,pad=0.15,rounding_size=0.30",
        fc=c_env_bg, ec=c_env_ec, lw=2.0, zorder=1
    )
    ax.add_patch(env_panel)
    ax.text(12.60, 6.80, "Edge-DASH Environment",
            ha='center', va='center', fontsize=14.0, fontweight='bold', color='#E65100', zorder=5)

    # Tier 4: Cloud Repository
    draw_cloud(ax, 12.60, 5.88)
    ax.text(12.60, 6.02, "Cloud Repository", ha='center', va='center',
            fontsize=11.0, fontweight='bold', color='#0D47A1', zorder=6)
    ax.text(12.60, 5.72, "Tier 4: 1080p / 1440p Origin", ha='center', va='center',
            fontsize=8.6, color='#1565C0', zorder=6)

    # Tier 3: Macro BS (MEC)
    mec_oval = patches.Ellipse((12.60, 4.54), 5.15, 1.18, fc=c_mec_bg, ec=c_mec_ec, lw=1.8, zorder=2)
    ax.add_patch(mec_oval)
    ax.text(12.60, 4.80, "Macro BS (MEC) — Tier 3", ha='center', va='center',
            fontsize=10.8, fontweight='bold', color='#1B5E20', zorder=5)
    # AI chip icon + text
    ax.add_patch(FancyBboxPatch((10.95, 4.24), 0.54, 0.40,
                                boxstyle="round,pad=0.03,rounding_size=0.08",
                                fc='#37474F', ec='#212121', lw=1.2, zorder=5))
    ax.text(11.22, 4.44, "AI", ha='center', va='center', color='white',
            fontsize=9.2, fontweight='bold', zorder=6)
    ax.text(13.00, 4.44, "BNN-PPO  |  Zipf Cache & Transcode", ha='center', va='center',
            fontsize=9.1, color='#1B5E20', fontweight='bold', zorder=5)
    ax.text(12.82, 4.14, "(25 GHz CPU, 480p–1080p Cache)", ha='center', va='center',
            fontsize=8.1, color='#2E7D32', zorder=5)

    # Tier 2: Small Cells
    for tx in (11.05, 12.60, 14.15):
        draw_radio_tower(ax, tx, 2.75, height=0.60)
    ax.text(12.60, 2.48, "Small Cells (SBSs) — Tier 2  (Base Cache $\\leq$750 kbps)",
            ha='center', va='center', fontsize=9.4, fontweight='bold', color='#424242', zorder=5)

    # Tier 1: Edge Clients (Users)
    users_box = FancyBboxPatch(
        (10.25, 1.56), 4.70, 0.68,
        boxstyle="round,pad=0.06,rounding_size=0.14",
        fc=c_users_bg, ec=c_users_ec, lw=1.6, zorder=3
    )
    ax.add_patch(users_box)
    ax.text(12.60, 1.90, "Tier 1: Edge Clients ($N$ DASH Users)",
            ha='center', va='center', fontsize=10.6, fontweight='bold', color='#B71C1C', zorder=5)

    # ==========================================================
    # 3. GLOBAL RL INTERACTION ARROWS
    # ==========================================================
    # A. ACTION ARROW (Green, Cleanly Above Panels: Agent -> Environment)
    action_x = [3.725, 3.725, 12.60]
    action_y = [7.26, 7.60, 7.60]
    ax.plot(action_x, action_y, color='#1B5E20', lw=10.5, solid_capstyle='round', solid_joinstyle='round', zorder=4)
    ax.plot(action_x, action_y, color=c_action, lw=7.5, solid_capstyle='round', solid_joinstyle='round', zorder=5)
    action_head = FancyArrowPatch(
        (12.60, 7.64), (12.60, 7.18),
        arrowstyle="Simple,tail_width=7.5,head_width=16,head_length=14",
        fc=c_action, ec='#1B5E20', lw=1.5, zorder=7
    )
    ax.add_patch(action_head)
    ax.text(8.16, 7.93, "Action $A_t$  (Discrete Bitrate Selection)", ha='center', va='center',
            fontsize=12.0, fontweight='bold', color='#2E7D32', zorder=8)

    # B. REWARD ARROW (Red, Middle: Environment -> On-Policy Rollout)
    reward_arrow = FancyArrowPatch(
        (9.50, 2.52), (6.50, 2.52),
        arrowstyle="Simple,tail_width=7.5,head_width=16,head_length=16",
        fc=c_reward, ec='#8E0000', lw=1.5, zorder=7
    )
    ax.add_patch(reward_arrow)
    ax.text(8.05, 3.05, "Reward $r_{u,t}$", ha='center', va='center',
            fontsize=12.0, fontweight='bold', color='#C62828', zorder=8)
    ax.text(8.05, 2.75, "(Per-User QoE)", ha='center', va='center',
            fontsize=9.4, color='#8E0000', zorder=8)

    # C. STATE PATH (Blue, Bottom orthogonal path: Edge Clients -> Rollout & Policy)
    state_x = [12.60, 12.60, 3.725]
    state_y = [1.50, 0.78, 0.78]
    ax.plot(state_x, state_y, color='#0D47A1', lw=11.0, solid_capstyle='round', solid_joinstyle='round', zorder=4)
    ax.plot(state_x, state_y, color=c_state, lw=8.0, solid_capstyle='round', solid_joinstyle='round', zorder=5)
    state_head = FancyArrowPatch(
        (3.725, 0.73), (3.725, 1.66),
        arrowstyle="Simple,tail_width=7.5,head_width=16,head_length=16",
        fc=c_state, ec='#0D47A1', lw=1.5, zorder=7
    )
    ax.add_patch(state_head)
    # Also draw thin dashed state feed arrow from Rollout up between Actor & Critic
    ax.plot([3.725, 3.725], [3.31, 4.82], color=c_state, lw=2.0, linestyle=':', zorder=4)
    ax.annotate("", xy=(3.56, 4.82), xytext=(3.725, 4.82),
                arrowprops=dict(arrowstyle="-|>", lw=2.0, color=c_state, mutation_scale=12), zorder=5)
    ax.annotate("", xy=(3.89, 4.82), xytext=(3.725, 4.82),
                arrowprops=dict(arrowstyle="-|>", lw=2.0, color=c_state, mutation_scale=12), zorder=5)
    ax.text(3.725, 5.02, "$S_t$", ha='center', va='bottom', fontsize=9.2, fontweight='bold', color='#0D47A1')

    ax.text(8.16, 0.42, "State $S_t$  (Buffer $B_t$, Throughput/Bitrate History, Cache Tiers)",
            ha='center', va='center', fontsize=11.0, fontweight='bold', color='#0D47A1', zorder=8)

    plt.tight_layout(pad=0.35)

    for out_dir in ('docs/figures', 'outputs/figures'):
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, 'fig_system_architecture.png')
        plt.savefig(out_path, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"Saved updated architecture diagram to {out_path}")
    plt.close()


if __name__ == "__main__":
    draw_proposed_system_design()
