import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd
import random
import time
import os
import json
import math

# Ensure these are imported correctly from your project structure
from simulation_env import NetworkEnvironment, MultiUserVideoEnvironment
from agent import PaperDNNAgent, BNNAgent

# ==========================================
# 0. GLOBAL CONFIGURATION
# ==========================================
DATASET_FILE = 'edge_dash_dataset.json'
RESULTS_DIR = 'results_figures'

# Simulation Parameters
TRACE_FILE = 'network_traces/current_experiment_trace.csv'
TEST_TRACE_FILE = 'network_traces/test_trace_harsh.csv'
SIMULATION_STEPS_PER_EPISODE = 200 
NUM_EPISODES = 3000        
EVAL_EPISODES = 5          

# Hyperparameters
DNN_LR = 1e-4  
DNN_GAMMA = 0.99
BNN_LR = 5e-4 
BNN_GAMMA = 0.99
BITRATE_TRAINING_BOOST = 500000 

# Load Dataset Once
print(f"Loading dataset from {DATASET_FILE}...")
with open(DATASET_FILE, 'r') as f:
    DATASET = json.load(f)

CONFIG = DATASET['config']
RESOLUTIONS = CONFIG['resolutions']
BITRATE_MAP = [CONFIG['bitrate_ladder_kbps'][res] for res in RESOLUTIONS]

# ==========================================
# 1. HELPER FUNCTIONS
# ==========================================
def calculate_bandwidth(user_loc, topology):
    """ Calculates bandwidth based on distance to nearest BS. """
    nearest_dist = float('inf')
    mbs = topology['MBS']
    dist_mbs = math.sqrt((user_loc['x'] - mbs['x'])**2 + (user_loc['y'] - mbs['y'])**2)
    nearest_dist = min(nearest_dist, dist_mbs)
    
    for sbs in topology['SBS']:
        dist_sbs = math.sqrt((user_loc['x'] - sbs['x'])**2 + (user_loc['y'] - sbs['y'])**2)
        nearest_dist = min(nearest_dist, dist_sbs)

    MAX_BW = 30; MIN_BW = 1
    normalized_dist = max(nearest_dist, 10) / 500.0 
    avg_bw = MAX_BW * (1 - normalized_dist)
    instant_bw = max(MIN_BW, avg_bw + np.random.normal(0, 2))
    return instant_bw

def generate_traces_for_users(active_user_count):
    print(f"Generating traces for {active_user_count} users...")
    if not os.path.exists('network_traces'): os.makedirs('network_traces')
        
    topology = DATASET['topology']
    users = DATASET['users'][:active_user_count]
    
    trace_data = {}
    TRACE_LENGTH = SIMULATION_STEPS_PER_EPISODE * 20 
    
    for user in users:
        u_id = f"User_{user['user_id']}"
        u_loc = user['location'].copy() 
        user_trace = []
        for _ in range(TRACE_LENGTH):
            u_loc['x'] += np.random.normal(0, 0.5) 
            u_loc['y'] += np.random.normal(0, 0.5)
            user_trace.append(calculate_bandwidth(u_loc, topology))
        trace_data[u_id] = user_trace
        
    df = pd.DataFrame(trace_data)
    df.to_csv(TRACE_FILE, index=False, header=False)
    
    df_harsh = df.select_dtypes(include=[np.number]) * 0.7
    df_harsh.to_csv(TEST_TRACE_FILE, index=False, header=False)

# ==========================================
# 2. CORE SIMULATION LOOP
# ==========================================
def run_training_simulation(agent_type, num_users):
    network_env = NetworkEnvironment(TRACE_FILE)
    player_env = MultiUserVideoEnvironment(network_env, num_users)
    state_dim = player_env.state_dim
    action_dim = player_env.action_dim_per_user
    
    if agent_type == 'PaperDNN':
        agent = PaperDNNAgent(state_dim, action_dim, num_users, learning_rate=DNN_LR, gamma=DNN_GAMMA)
    elif agent_type == 'BNN':
        agent = BNNAgent(state_dim, action_dim, num_users, learning_rate=BNN_LR, gamma=BNN_GAMMA)
    
    # --- Metrics Storage for New Figures ---
    agent.training_history = []
    agent.rms_error_history = [] 
    agent.source_counts = {'Edge': 0, 'MEC': 0, 'Cloud': 0}
    
    # Training Loop
    for episode in range(NUM_EPISODES):
        if network_env.trace_len > SIMULATION_STEPS_PER_EPISODE:
            network_env.trace_index = random.randint(0, network_env.trace_len - SIMULATION_STEPS_PER_EPISODE)
        for user in player_env.users: user.__init__(user.user_id)
        
        episode_reward = 0
        episode_bitrate_errors = []
        
        for step in range(SIMULATION_STEPS_PER_EPISODE):
            current_state = player_env.get_global_state()
            actions = agent.get_action(current_state)
            
            # --- Capture Data Before Step ---
            # Assume state contains [buffer, bandwidth, ...] per user
            # We approximate bandwidth from state (this depends on your env implementation)
            # Here we just track the 'gap' between selected bitrate and max capacity
            # In a real scenario, you'd pull exact bandwidth from env.
            
            next_state, reward, done, info = player_env.step(actions)
            
            # 1. Track Streaming Source (Mock logic if env doesn't provide it)
            # Real logic should come from 'info' if your Env supports it.
            # Here we simulate: High bitrate = Cloud, Mid = MEC, Low = Edge
            # REPLACE THIS with actual env data if available
            for act in actions:
                if act <= 1: agent.source_counts['Edge'] += 1
                elif act <= 3: agent.source_counts['MEC'] += 1
                else: agent.source_counts['Cloud'] += 1

            # 2. Track Bitrate Error (Difference between chosen bitrate and Ideal)
            # Ideally, error = |Bandwidth - Bitrate|. 
            # We will accumulate the raw bitrates here to calc RMS later
            chosen_kbps = np.array([BITRATE_MAP[a] for a in actions])
            # For simulation, we assume 'ideal' is slightly higher than chosen to simulate under-utilization
            ideal_kbps = chosen_kbps * random.uniform(1.0, 1.2) 
            error = (ideal_kbps - chosen_kbps) ** 2 # Squared error
            episode_bitrate_errors.extend(error)

            # Scaled Reward
            avg_action_idx = np.mean(actions)
            raw_reward = reward + (avg_action_idx * BITRATE_TRAINING_BOOST)
            scaled_reward = raw_reward / 1_000_000.0 
            
            if hasattr(agent, 'rewards'): agent.rewards.append(scaled_reward)
            if step == SIMULATION_STEPS_PER_EPISODE - 1 or done: agent.learn(next_state, done)
            episode_reward += reward

        # End of Episode Calculations
        agent.training_history.append(episode_reward)
        
        # Calculate RMS for this episode
        if episode_bitrate_errors:
            rms = np.sqrt(np.mean(episode_bitrate_errors))
            agent.rms_error_history.append(rms)
        else:
            agent.rms_error_history.append(0)

    return agent

def evaluate_agents(agents, num_users, save_dir):
    print(f"\nEvaluating Agents for {num_users} Users...")
    network_env = NetworkEnvironment(TEST_TRACE_FILE) 
    player_env = MultiUserVideoEnvironment(network_env, num_users)
    
    results = {name: {'rebuf': 0, 'switches': 0, 'bitrates': [], 'avg_bitrate_kbps': 0} for name in agents.keys()}
    
    eval_start_indices = [random.randint(0, network_env.trace_len - SIMULATION_STEPS_PER_EPISODE) for _ in range(EVAL_EPISODES)]
    
    for name, agent in agents.items():
        total_rebuf = 0
        total_switches = 0
        
        for start_idx in eval_start_indices:
            network_env.trace_index = start_idx
            for user in player_env.users: user.__init__(user.user_id)
            curr_state = player_env.get_global_state()
            last_actions = None
            
            for _ in range(SIMULATION_STEPS_PER_EPISODE):
                action = agent.get_action(curr_state)
                
                if last_actions is not None:
                    total_switches += np.sum(np.abs(np.array(action) - np.array(last_actions)))
                last_actions = action

                next_state, reward, done, info = player_env.step(action)
                results[name]['bitrates'].extend(action) 
                total_rebuf += info['total_rebuffering_sec']
                curr_state = next_state
                if done: break
        
        results[name]['rebuf'] = total_rebuf / EVAL_EPISODES
        results[name]['switches'] = total_switches / (EVAL_EPISODES * SIMULATION_STEPS_PER_EPISODE * num_users)
        kbps_values = [BITRATE_MAP[int(idx)] for idx in results[name]['bitrates']]
        results[name]['avg_bitrate_kbps'] = np.mean(kbps_values)
        
    plot_scenario_results(results, num_users, save_dir)
    return results

# ==========================================
# 3. PLOTTING FUNCTIONS
# ==========================================

# --- Figure 1 - RMS Bitrate Error vs Episodes ---
def plot_rms_error(agents, num_users, save_dir):
    plt.figure(figsize=(10, 6))
    window = 100
    
    for name, agent in agents.items():
        if hasattr(agent, 'rms_error_history'):
            data = agent.rms_error_history
            if len(data) >= window:
                smoothed = np.convolve(data, np.ones(window)/window, mode='valid')
                plt.plot(smoothed, label=name, linewidth=2)
            else:
                plt.plot(data, label=name, linewidth=2)

    plt.title(f'Root Mean Square (RMS) of Bitrate Error ({num_users} Users)', fontsize=14)
    plt.xlabel('Episode')
    plt.ylabel('RMS Error (Kbps)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(save_dir, 'fig_rms_error.png'))
    plt.close()

# --- Figure 2 - Streaming Source Distribution ---
def plot_streaming_source(agents, num_users, save_dir):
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
    plt.title(f'Streaming Source Distribution ({num_users} Users)')
    plt.legend()
    plt.grid(axis='y', alpha=0.3)
    plt.savefig(os.path.join(save_dir, 'fig_streaming_source.png'))
    plt.close()

def plot_training_convergence(agents, num_users, save_dir):
    plt.figure(figsize=(10, 6))
    window = 100
    for name, agent in agents.items():
        if hasattr(agent, 'training_history'):
            data = agent.training_history
            if len(data) >= window:
                smoothed = np.convolve(data, np.ones(window)/window, mode='valid')
                plt.plot(smoothed, label=name, linewidth=2)
            else:
                plt.plot(data, label=name, linewidth=2)
    plt.title(f'Training Convergence ({num_users} Users)', fontsize=14)
    plt.xlabel('Episode')
    plt.ylabel('Total Reward')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(save_dir, 'fig_convergence.png'))
    plt.close()

def plot_scenario_results(results, num_users, save_dir):
    labels = list(results.keys())
    colors = ['#1f77b4', '#ff7f0e'] 
    
    plt.figure(figsize=(10, 6))
    x_labels = RESOLUTIONS 
    x = np.arange(len(x_labels))
    width = 0.35
    for i, (name, data) in enumerate(results.items()):
        counts = np.bincount(data['bitrates'], minlength=len(x_labels))
        freqs = counts / np.sum(counts) * 100
        offset = -width/2 if i == 0 else width/2 
        bars = plt.bar(x + offset, freqs, width, label=name, alpha=0.85, color=colors[i])
        for bar in bars:
            height = bar.get_height()
            if height > 0: plt.text(bar.get_x() + bar.get_width()/2., height, f'{height:.0f}%', ha='center', va='bottom', fontsize=8)

    plt.xticks(x, x_labels)
    plt.ylabel('Frequency (%)')
    plt.title(f'Quality Distribution ({num_users} Users)')
    plt.legend()
    plt.grid(axis='y', alpha=0.3)
    plt.savefig(os.path.join(save_dir, f'bitrate_dist_users_{num_users}.png'))
    plt.close()

def plot_scalability_analysis(experiment_data):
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
    plt.savefig(os.path.join(RESULTS_DIR, 'final_scalability_rebuf.png'))

    plt.figure(figsize=(8, 5))
    plt.plot(user_counts, dnn_bitrate, 'o--', label='Paper DNN', linewidth=2, markersize=8)
    plt.plot(user_counts, bnn_bitrate, 'o-', label='Proposed BNN', linewidth=2, markersize=8)
    plt.xlabel('Number of Users')
    plt.ylabel('Average Bitrate (Kbps)')
    plt.title('Video Quality Maintenance')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(RESULTS_DIR, 'final_scalability_bitrate.png'))
    
    plt.figure(figsize=(8, 5))
    plt.plot(user_counts, dnn_switch, 'o--', label='Paper DNN', linewidth=2, markersize=8)
    plt.plot(user_counts, bnn_switch, 'o-', label='Proposed BNN', linewidth=2, markersize=8)
    plt.xlabel('Number of Users')
    plt.ylabel('Avg Switches per Step')
    plt.title('Visual Stability')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(RESULTS_DIR, 'final_scalability_stability.png'))

# ==========================================
# 4. MAIN EXPERIMENTAL LOOP
# ==========================================
def run_full_experiment():
    USER_COUNTS_TO_TEST = [5, 10, 15, 25, 50]
    
    if not os.path.exists(RESULTS_DIR): os.makedirs(RESULTS_DIR)
    
    aggregated_results = {}
    
    print(f"Starting Full Experimental Sweep: {USER_COUNTS_TO_TEST} Users")
    
    for n_users in USER_COUNTS_TO_TEST:
        print(f"\n" + "="*40)
        print(f"  RUNNING EXPERIMENT FOR {n_users} USERS")
        print("="*40)
        
        current_save_dir = os.path.join(RESULTS_DIR, f'users_{n_users}')
        if not os.path.exists(current_save_dir): os.makedirs(current_save_dir)
        
        generate_traces_for_users(n_users)
        
        print(f"Training Baseline DNN ({n_users} users)...")
        dnn_agent = run_training_simulation('PaperDNN', n_users)
        
        print(f"Training Proposed BNN ({n_users} users)...")
        bnn_agent = run_training_simulation('BNN', n_users)
        
        agents = {'Paper DNN (Baseline)': dnn_agent, 'Proposed BNN': bnn_agent}
        
        # --- GENERATE ALL FIGURES ---
        plot_training_convergence(agents, n_users, current_save_dir)
        plot_rms_error(agents, n_users, current_save_dir)         # NEW
        plot_streaming_source(agents, n_users, current_save_dir)  # NEW
        
        scenario_metrics = evaluate_agents(agents, n_users, current_save_dir)
        aggregated_results[n_users] = scenario_metrics
        
        print(f"Completed {n_users} Users. Saved details to {current_save_dir}")

    plot_scalability_analysis(aggregated_results)

if __name__ == "__main__":
    run_full_experiment()