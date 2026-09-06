import os
import numpy as np
import matplotlib.pyplot as plt

def plot_streaming_source(agents, num_users, save_dir):
    """ Plots the distribution of streaming sources (Edge, MEC, Cloud) used by each agent."""
    # Prepare data
    sources = ['Edge', 'MEC', 'Cloud']
    x = np.arange(len(sources))
    width = 0.35
    
    plt.figure(figsize=(8, 6))
    
    for i, (name, agent) in enumerate(agents.items()):
        if hasattr(agent, 'source_counts'):
            total = sum(agent.source_counts.values())
            counts = [agent.source_counts[s] for s in sources]
            # Convert to percentage
            if total > 0:
                percents = [c/total*100 for c in counts]
            else:
                percents = [0, 0, 0]
                
            offset = -width/2 if i == 0 else width/2
            plt.bar(x + offset, percents, width, label=name, alpha=0.8)
            
    plt.xticks(x, sources)
    plt.ylabel('Percentage of Chunks Served (%)')
    # plt.title(f'Streaming Source Distribution ({num_users} Users)')
    plt.legend()
    plt.grid(axis='y', alpha=0.3)
    plt.savefig(os.path.join(save_dir, 'fig_streaming_source.png'))
    plt.close()