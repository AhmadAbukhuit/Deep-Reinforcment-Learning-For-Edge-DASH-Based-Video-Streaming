import numpy as np
import pandas as pd
import random
import os
import yaml
import json
import math
import shutil
from pathlib import Path

from src.logger import logger
from src.simulation_env import NetworkEnvironment, MultiUserVideoEnvironment
from src.agents import DNNAgent, FP32MatchedAgent, BNNAgent
from src.models import calculate_model_efficiency

from visualization.plot_rms_error import plot_rms_error
from visualization.plot_streaming_source import plot_streaming_source
from visualization.plot_training_convergence import plot_training_convergence
from visualization.plot_scenario_results import plot_scenario_results
from visualization.plot_scalability_analysis import plot_scalability_analysis
from visualization.plot_model_efficiency import plot_model_efficiency

# ==========================================
# Default Configuration Parameters
# ==========================================
def load_config(config_path="config/default_params.yaml"):
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

cfg = load_config()

DATASET_FILE      = cfg['paths']['dataset']
RESULTS_DIR       = cfg['paths']['results_dir']
PAPER_FIGURES_DIR = cfg['paths'].get('paper_figures_dir', 'docs/figures')
TRACE_FILE        = cfg['paths']['train_trace']
TEST_TRACE_FILE   = cfg['paths']['test_trace']

SIM_STEPS       = cfg['simulation']['steps_per_episode']
NUM_EPISODES    = cfg['simulation']['num_episodes']
EVAL_EPISODES   = cfg['simulation']['eval_episodes']

DNN_LR          = cfg['hyperparameters']['dnn']['lr']
DNN_GAMMA       = cfg['hyperparameters']['dnn']['gamma']
DNN_ENTROPY     = cfg['hyperparameters']['dnn'].get('entropy_coef', 0.01)

FP32_LR         = cfg['hyperparameters']['fp32_matched']['lr']
FP32_GAMMA      = cfg['hyperparameters']['fp32_matched']['gamma']
FP32_ENTROPY    = cfg['hyperparameters']['fp32_matched'].get('entropy_coef', 0.01)

BNN_LR          = cfg['hyperparameters']['bnn']['lr']
BNN_GAMMA       = cfg['hyperparameters']['bnn']['gamma']
BNN_ENTROPY     = cfg['hyperparameters']['bnn'].get('entropy_coef', 0.01)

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
    """ Generates synthetic bandwidth traces for a given number of active users. """
    logger.info(f"Generating bandwidth traces for {active_user_count} users...")
    os.makedirs('data/traces', exist_ok=True)
        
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
    """ Runs training simulation for the specified agent type. """
    logger.info(f"Starting training for {agent_type} with {num_users} users...")

    network_env = NetworkEnvironment(TRACE_FILE)
    player_env = MultiUserVideoEnvironment(network_env, num_users)
    state_dim = player_env.state_dim
    action_dim = player_env.action_dim_per_user
    
    if agent_type == 'DNN':
        agent = DNNAgent(state_dim, action_dim, num_users, learning_rate=DNN_LR, gamma=DNN_GAMMA, entropy_coef=DNN_ENTROPY)
    elif agent_type == 'FP32-Matched':
        agent = FP32MatchedAgent(state_dim, action_dim, num_users, learning_rate=FP32_LR, gamma=FP32_GAMMA, entropy_coef=FP32_ENTROPY)
    elif agent_type == 'Proposed BNN':
        agent = BNNAgent(state_dim, action_dim, num_users, learning_rate=BNN_LR, gamma=BNN_GAMMA, entropy_coef=BNN_ENTROPY)
    else:
        raise ValueError(f"Unknown agent type: {agent_type}")
    
    agent.training_history = []
    agent.rms_error_history = [] 
    agent.source_counts = {'Edge': 0, 'MEC': 0, 'Cloud': 0}
    
    for episode in range(NUM_EPISODES):
        if network_env.trace_len > SIM_STEPS:
            network_env.trace_index = random.randint(0, network_env.trace_len - SIM_STEPS)
        for user in player_env.users: 
            user.__init__(user.user_id)
        
        episode_reward = 0.0
        episode_bitrate_errors = []
        
        for step in range(SIM_STEPS):
            current_state = player_env.get_global_state()
            actions = agent.get_action(current_state, deterministic=False)
            
            next_state, reward, done, info = player_env.step(actions)
            
            # Streaming source counts
            for s, cnt in info['source_counts'].items():
                agent.source_counts[s] += cnt

            # Physical Bitrate Error (Difference between chosen bitrate and actual allocated bandwidth)
            over_err = info['avg_overestimation_kbps']
            under_err = info['avg_underestimation_kbps']
            total_err = np.sqrt(over_err**2 + under_err**2)
            episode_bitrate_errors.append(total_err)

            # Per-user scaled reward for multi-user credit assignment
            user_rewards = [r / 100.0 for r in info['user_rewards']]
            agent.rewards.append(user_rewards)
            
            if step == SIM_STEPS - 1 or done:
                agent.learn(next_state, done)
                
            episode_reward += reward

        agent.training_history.append(episode_reward / num_users)
        agent.rms_error_history.append(np.mean(episode_bitrate_errors))
        if (episode + 1) % 30 == 0 or episode == NUM_EPISODES - 1:
            logger.info(f"[{agent_type} - {num_users} users] Ep {episode+1}/{NUM_EPISODES} | Reward: {episode_reward / num_users:.2f}")

    return agent

# ==========================================
# Evaluation Function
# ==========================================
def evaluate_agents(agents, num_users, save_dir):
    """ Evaluates agents across multiple episodes on unseen test trace. """
    logger.info(f"Evaluating agents for {num_users} users...")

    network_env = NetworkEnvironment(TEST_TRACE_FILE) 
    player_env = MultiUserVideoEnvironment(network_env, num_users)
    
    results = {name: {
        'rebuf': 0.0,
        'switches': 0.0,
        'bitrates': [],
        'avg_bitrate_kbps': 0.0,
        'net_qoe': 0.0,
        'quality_utility': 0.0,
        'rebuf_penalty': 0.0,
        'switch_penalty': 0.0,
        'avg_overestimation_kbps': 0.0,
        'avg_underestimation_kbps': 0.0
    } for name in agents.keys()}
    
    eval_start_indices = [random.randint(0, max(1, network_env.trace_len - SIM_STEPS)) for _ in range(EVAL_EPISODES)]
    
    for name, agent in agents.items():
        total_rebuf = 0.0
        total_switches = 0.0
        total_net_qoe = 0.0
        total_quality_utility = 0.0
        total_rebuf_penalty = 0.0
        total_switch_penalty = 0.0
        total_overestimation = 0.0
        total_underestimation = 0.0
        
        for start_idx in eval_start_indices:
            network_env.trace_index = start_idx
            for user in player_env.users: 
                user.__init__(user.user_id)
            curr_state = player_env.get_global_state()
            last_actions = None
            
            for _ in range(SIM_STEPS):
                action = agent.get_action(curr_state, deterministic=True)
                
                if last_actions is not None:
                    total_switches += np.sum(np.abs(np.array(action) - np.array(last_actions)))
                last_actions = action

                next_state, reward, done, info = player_env.step(action)
                results[name]['bitrates'].extend(action)
                
                total_rebuf += info['total_rebuffering_sec']
                total_net_qoe += info['total_net_qoe']
                total_quality_utility += info['quality_utility']
                total_rebuf_penalty += info['rebuf_penalty']
                total_switch_penalty += info['switch_penalty']
                total_overestimation += info['avg_overestimation_kbps']
                total_underestimation += info['avg_underestimation_kbps']
                
                curr_state = next_state
                if done: break
        
        num_eval_steps = EVAL_EPISODES * SIM_STEPS
        results[name]['rebuf'] = total_rebuf / EVAL_EPISODES
        results[name]['switches'] = total_switches / (num_eval_steps * num_users)
        kbps_values = [BITRATE_MAP[int(idx)] for idx in results[name]['bitrates']]
        results[name]['avg_bitrate_kbps'] = np.mean(kbps_values)
        results[name]['net_qoe'] = total_net_qoe / num_eval_steps
        results[name]['quality_utility'] = total_quality_utility / num_eval_steps
        results[name]['rebuf_penalty'] = total_rebuf_penalty / num_eval_steps
        results[name]['switch_penalty'] = total_switch_penalty / num_eval_steps
        results[name]['avg_overestimation_kbps'] = total_overestimation / num_eval_steps
        results[name]['avg_underestimation_kbps'] = total_underestimation / num_eval_steps
        
        # Attach to agent for plotting
        agent.eval_overestimation = results[name]['avg_overestimation_kbps']
        agent.eval_underestimation = results[name]['avg_underestimation_kbps']
        
    plot_scenario_results(results, num_users, save_dir, RESOLUTIONS)
    return results

# ==========================================
# MAIN EXPERIMENTAL LOOP
# ==========================================
def run_full_experiment():
    """ Runs the full experimental sweep and ablation study. """
    USER_COUNTS_TO_TEST = [5, 10, 15, 25, 50]
    
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(PAPER_FIGURES_DIR, exist_ok=True)
    
    aggregated_results = {}
    
    logger.info(f"Starting Full Experimental Sweep for User Counts: {USER_COUNTS_TO_TEST}")
    
    # 1. Model Efficiency Analysis (Ablation: Baseline DNN vs FP32-Matched vs Proposed BNN)
    env_sample = MultiUserVideoEnvironment(NetworkEnvironment(TRACE_FILE), 10)
    efficiency_data = calculate_model_efficiency(env_sample.state_dim, env_sample.action_dim_per_user, 10)
    plot_model_efficiency(efficiency_data, RESULTS_DIR)
    shutil.copy(os.path.join(RESULTS_DIR, 'fig_model_efficiency.png'), os.path.join(PAPER_FIGURES_DIR, 'fig_model_efficiency.png'))
    
    for n_users in USER_COUNTS_TO_TEST:
        logger.info(f"==================================================")
        logger.info(f"  RUNNING EXPERIMENT FOR {n_users} USERS")
        logger.info(f"==================================================")
        
        current_save_dir = os.path.join(RESULTS_DIR, f'users_{n_users}')
        os.makedirs(current_save_dir, exist_ok=True)
        
        generate_traces_for_users(n_users)
        
        # Train all 3 agents for fair ablation comparison
        logger.info(f"Training Baseline DNN ({n_users} users)...")
        dnn_agent = run_training_simulation('DNN', n_users)
        
        logger.info(f"Training FP32-Matched Iso-Architecture Baseline ({n_users} users)...")
        fp32_agent = run_training_simulation('FP32-Matched', n_users)
        
        logger.info(f"Training Proposed Hybrid BNN ({n_users} users)...")
        bnn_agent = run_training_simulation('Proposed BNN', n_users)
        
        agents = {
            'DNN': dnn_agent,
            'FP32-Matched': fp32_agent,
            'Proposed BNN': bnn_agent
        }
        
        # Evaluate agents
        scenario_metrics = evaluate_agents(agents, n_users, current_save_dir)
        aggregated_results[n_users] = scenario_metrics
        
        # Generate figures for this user count
        plot_training_convergence(agents, n_users, current_save_dir)
        plot_rms_error(agents, n_users, current_save_dir)
        plot_streaming_source(agents, n_users, current_save_dir)
        
        # For N=50 (the paper's focal scenario), copy figures directly to docs/figures/
        if n_users == 50:
            shutil.copy(os.path.join(current_save_dir, 'fig_convergence.png'), os.path.join(PAPER_FIGURES_DIR, 'fig_convergence.png'))
            shutil.copy(os.path.join(current_save_dir, 'fig_rms_error.png'), os.path.join(PAPER_FIGURES_DIR, 'fig_rms_error.png'))
            shutil.copy(os.path.join(current_save_dir, 'fig_over_under_estimation.png'), os.path.join(PAPER_FIGURES_DIR, 'fig_over_under_estimation.png'))
            shutil.copy(os.path.join(current_save_dir, 'fig_streaming_source.png'), os.path.join(PAPER_FIGURES_DIR, 'fig_streaming_source.png'))
            shutil.copy(os.path.join(current_save_dir, f'bitrate_dist_users_{n_users}.png'), os.path.join(PAPER_FIGURES_DIR, 'fig_bitrate_distribution.png'))

        logger.info(f"Completed {n_users} Users evaluation.")

    # 2. Scalability Analysis Plots across all user loads
    plot_scalability_analysis(aggregated_results, RESULTS_DIR)
    
    # Copy scalability plots to paper figures directory
    for fig_name in ['final_scalability_rebuf.png', 'final_scalability_stability.png', 
                     'final_scalability_bitrate.png', 'final_scalability_qoe.png', 'final_qoe_breakdown.png']:
        src_fig = os.path.join(RESULTS_DIR, fig_name)
        if os.path.exists(src_fig):
            shutil.copy(src_fig, os.path.join(PAPER_FIGURES_DIR, fig_name))

    # Save summary results to JSON for reference
    summary_path = os.path.join(RESULTS_DIR, 'experiment_summary.json')
    # Filter out non-serializable bitrates array for summary
    cleaned_summary = {}
    for u, models_data in aggregated_results.items():
        cleaned_summary[u] = {}
        for m, m_data in models_data.items():
            cleaned_summary[u][m] = {k: v for k, v in m_data.items() if k != 'bitrates'}
            
    with open(summary_path, 'w') as f:
        json.dump(cleaned_summary, f, indent=2)
        
    logger.info("=" * 60)
    logger.info("EXPERIMENT COMPLETE! Summary results saved to " + summary_path)
    logger.info("=" * 60)

if __name__ == "__main__":
    run_full_experiment()