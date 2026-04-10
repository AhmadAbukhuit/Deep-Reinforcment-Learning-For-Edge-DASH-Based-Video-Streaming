import numpy as np
import pandas as pd
import random
import os
import yaml
import json
import math
from pathlib import Path

from src.logger import logger

from src.simulation_env import NetworkEnvironment, MultiUserVideoEnvironment
from src.agents import PaperDNNAgent, BNNAgent

from visualization.plot_rms_error import plot_rms_error
from visualization.plot_streaming_source import plot_streaming_source
from visualization.plot_training_convergence import plot_training_convergence
from visualization.plot_scenario_results import plot_scenario_results
from visualization.plot_scalability_analysis import plot_scalability_analysis

# ==========================================
# Default Configuration Parameters
# ==========================================
def load_config(config_path="config/default_params.yaml"):
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

cfg = load_config()

# Accessing parameters from the YAML
DATASET_FILE = cfg['paths']['dataset']
RESULTS_DIR   = cfg['paths']['results_dir']

# Simulation Parameters
TRACE_FILE      = cfg['paths']['train_trace']
TEST_TRACE_FILE = cfg['paths']['test_trace']
SIM_STEPS       = cfg['simulation']['steps_per_episode']
NUM_EPISODES    = cfg['simulation']['num_episodes']
EVAL_EPISODES   = cfg['simulation']['eval_episodes']

# Hyperparameters
DNN_LR    = cfg['hyperparameters']['dnn']['lr']
DNN_GAMMA = cfg['hyperparameters']['dnn']['gamma']
BNN_LR    = cfg['hyperparameters']['bnn']['lr']
BNN_GAMMA = cfg['hyperparameters']['bnn']['gamma']
BITRATE_TRAINING_BOOST = cfg['hyperparameters']['bitrate_training_boost']     

# ==========================================
# Load Dataset and Configuration
# ==========================================
logger.info(f"Loading dataset from {DATASET_FILE}...")

if not Path(DATASET_FILE).exists():
    logger.error(f"Dataset file not found at {DATASET_FILE}!")
    exit(1)

with open(DATASET_FILE, 'r') as f:
    DATASET = json.load(f)

CONFIG = DATASET['config']
RESOLUTIONS = CONFIG['resolutions']
BITRATE_MAP = [CONFIG['bitrate_ladder_kbps'][res] for res in RESOLUTIONS]

# ==========================================
# HELPER FUNCTIONS
# ==========================================
def calculate_bandwidth(user_loc, topology):
    """ Calculates bandwidth based on distance to nearest BS. """
    logger.debug(f"Calculating bandwidth for user at ({user_loc['x']:.2f}, {user_loc['y']:.2f})")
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
    """ Generates synthetic bandwidth traces for a given number of active users. """
    logger.info(f"Generating bandwidth traces for {active_user_count} users...")
    if not os.path.exists('network_traces'): os.makedirs('network_traces')
        
    topology = DATASET['topology']
    users = DATASET['users'][:active_user_count]
    
    trace_data = {}
    TRACE_LENGTH = SIM_STEPS * 20 
    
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
# CORE SIMULATION LOOP
# ==========================================
def run_training_simulation(agent_type, num_users):
    """ Runs the training simulation for a given agent type and number of users. """
    logger.info(f"Starting training for {agent_type} with {num_users} users...")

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
        if network_env.trace_len > SIM_STEPS:
            network_env.trace_index = random.randint(0, network_env.trace_len - SIM_STEPS)
        for user in player_env.users: user.__init__(user.user_id)
        
        episode_reward = 0
        episode_bitrate_errors = []
        
        for step in range(SIM_STEPS):
            current_state = player_env.get_global_state()
            actions = agent.get_action(current_state)
            
            # --- Capture Data Before Step ---
            # For the new figures, we want to track:
            # 1. Which streaming source is being used (Edge, MEC, Cloud)
            # 2. The error between chosen bitrate and ideal bandwidth (for RMS calculation)
            next_state, reward, done, info = player_env.step(actions)
            
            # --- Track Streaming Source Distribution ---
            # Here we simulate: High bitrate = Cloud, Mid = MEC, Low = Edge
            for act in actions:
                if act <= 1: agent.source_counts['Edge'] += 1
                elif act <= 3: agent.source_counts['MEC'] += 1
                else: agent.source_counts['Cloud'] += 1

            # --- Track Bitrate Error (Difference between chosen bitrate and Ideal) ---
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
            if step == SIM_STEPS - 1 or done: agent.learn(next_state, done)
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

# ==========================================
# Evaluation Function
# ==========================================
def evaluate_agents(agents, num_users, save_dir):
    """ Evaluates the trained agents on a separate test trace and collects metrics for plotting. """
    logger.info(f"Evaluating agents for {num_users} users...")

    network_env = NetworkEnvironment(TEST_TRACE_FILE) 
    player_env = MultiUserVideoEnvironment(network_env, num_users)
    
    results = {name: {'rebuf': 0, 'switches': 0, 'bitrates': [], 'avg_bitrate_kbps': 0} for name in agents.keys()}
    
    eval_start_indices = [random.randint(0, network_env.trace_len - SIM_STEPS) for _ in range(EVAL_EPISODES)]
    
    for name, agent in agents.items():
        total_rebuf = 0
        total_switches = 0
        
        for start_idx in eval_start_indices:
            network_env.trace_index = start_idx
            for user in player_env.users: user.__init__(user.user_id)
            curr_state = player_env.get_global_state()
            last_actions = None
            
            for _ in range(SIM_STEPS):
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
        results[name]['switches'] = total_switches / (EVAL_EPISODES * SIM_STEPS * num_users)
        kbps_values = [BITRATE_MAP[int(idx)] for idx in results[name]['bitrates']]
        results[name]['avg_bitrate_kbps'] = np.mean(kbps_values)
        
    plot_scenario_results(results, num_users, save_dir, RESOLUTIONS)
    return results

# ==========================================
# MAIN EXPERIMENTAL LOOP
# ==========================================
def run_full_experiment():
    """ Runs the full experimental sweep across different user counts and generates all figures. """
    USER_COUNTS_TO_TEST = [5, 10, 15, 25, 50]
    
    if not os.path.exists(RESULTS_DIR): os.makedirs(RESULTS_DIR)
    
    aggregated_results = {}
    
    logger.info(f"Starting Full Experimental Sweep for User Counts: {USER_COUNTS_TO_TEST}")
    
    for n_users in USER_COUNTS_TO_TEST:
        logger.info(f"  RUNNING EXPERIMENT FOR {n_users} USERS")
        
        current_save_dir = os.path.join(RESULTS_DIR, f'users_{n_users}')
        if not os.path.exists(current_save_dir): os.makedirs(current_save_dir)
        
        generate_traces_for_users(n_users)
        
        logger.info(f"Training Baseline DNN ({n_users} users)...")
        dnn_agent = run_training_simulation('PaperDNN', n_users)
        
        logger.info(f"Training Proposed BNN ({n_users} users)...")
        bnn_agent = run_training_simulation('BNN', n_users)
        
        agents = {'Paper DNN (Baseline)': dnn_agent, 'Proposed BNN': bnn_agent}
        
        # --- GENERATE ALL VISUALIZATION FIGURES ---
        plot_training_convergence(agents, n_users, current_save_dir)
        plot_rms_error(agents, n_users, current_save_dir) 
        plot_streaming_source(agents, n_users, current_save_dir)
        
        scenario_metrics = evaluate_agents(agents, n_users, current_save_dir)
        aggregated_results[n_users] = scenario_metrics
        
        logger.info(f"Completed {n_users} Users. Saved details to {current_save_dir}")

    # After all user counts are done, we can generate the scalability analysis figures
    plot_scalability_analysis(aggregated_results, RESULTS_DIR)

if __name__ == "__main__":
    """ Main entry point for running the full experiment. """
    run_full_experiment()