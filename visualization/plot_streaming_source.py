import os
import numpy as np
import matplotlib.pyplot as plt


def plot_streaming_source(agents, num_users, save_dir):
    """
    Plots the distribution of streaming sources (Edge, MEC, Cloud) used by each agent
    with optional mean ± std error bars across multiple seeds.
    """
    sources = ['Edge', 'MEC', 'Cloud']
    x = np.arange(len(sources))
    num_agents = len(agents)
    width = 0.8 / max(num_agents, 1)

    colors = {'DNN': '#d9534f', 'FP32-Matched': '#f0ad4e', 'Proposed BNN': '#5cb85c'}

    plt.figure(figsize=(9, 6))

    for i, (name, agent) in enumerate(agents.items()):
        offset = (i - num_agents / 2.0 + 0.5) * width
        if hasattr(agent, 'source_pct_mean'):
            percents = np.array([agent.source_pct_mean.get(s, 0.0) for s in sources], dtype=float)
            stds = np.array([agent.source_pct_std.get(s, 0.0) for s in sources], dtype=float) if hasattr(agent, 'source_pct_std') else None
            yerr_arg = [np.minimum(percents, stds), stds] if (stds is not None and np.any(stds > 0)) else None
            plt.bar(x + offset, percents, width, label=name,
                    color=colors.get(name, 'blue'), edgecolor='black', alpha=0.85,
                    yerr=yerr_arg, capsize=4)
        elif hasattr(agent, 'source_counts'):
            total = sum(agent.source_counts.values())
            counts = [agent.source_counts.get(s, 0) for s in sources]
            percents = [(c / total * 100.0) if total > 0 else 0.0 for c in counts]
            plt.bar(x + offset, percents, width, label=name,
                    color=colors.get(name, 'blue'), edgecolor='black', alpha=0.85)

    plt.xticks(x, sources, fontsize=12, fontweight='bold')
    plt.ylabel('Percentage of Chunks Served (%)', fontsize=12, fontweight='bold')
    plt.title(f'Content Retrieval Hierarchy Distribution ({num_users} Users)', fontsize=13, fontweight='bold')
    plt.legend(fontsize=11)
    plt.grid(axis='y', linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'fig_streaming_source.png'), dpi=300)
    plt.close()
