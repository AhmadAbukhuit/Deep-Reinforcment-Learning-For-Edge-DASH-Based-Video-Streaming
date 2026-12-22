import numpy as np
import pandas as pd
import random
import os
import yaml
import json
import math
import shutil
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace
import matplotlib
matplotlib.use('Agg')
import torch
from pathlib import Path

from src.logger import logger
from src.simulation_env import NetworkEnvironment, MultiUserVideoEnvironment, SingleUserPlayer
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
BITRATE_MAP = [SingleUserPlayer.VIDEO_BITRATES[i] / 1000.0 for i in range(SingleUserPlayer.NUM_BITRATES)]

def set_seed(seed=42):
    """ Sets deterministic seeds across Python, NumPy, and PyTorch. """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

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

def generate_traces_for_users(active_user_count, train_trace_path=TRACE_FILE, test_trace_path=TEST_TRACE_FILE):
    """ Generates synthetic bandwidth traces for a given number of active users. """
    logger.info(f"Generating bandwidth traces for {active_user_count} users...")
    os.makedirs(os.path.dirname(train_trace_path) or 'data/traces', exist_ok=True)
    os.makedirs(os.path.dirname(test_trace_path) or 'data/traces', exist_ok=True)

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
    df.to_csv(train_trace_path, index=False, header=False)

    df_harsh = df.select_dtypes(include=[np.number]) * 0.7
    df_harsh.to_csv(test_trace_path, index=False, header=False)

# ==========================================
# CORE SIMULATION LOOP
# ==========================================
def run_training_simulation(agent_type, num_users, trace_file=TRACE_FILE):
    """ Runs training simulation for the specified agent type. """
    logger.info(f"Starting training for {agent_type} with {num_users} users...")

    network_env = NetworkEnvironment(trace_file)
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

            # Per-user scaled reward (preserves exact Eq. (1) QoE ratios 1.0 : 4.3 : 1.0)
            user_rewards = [r / 10.0 for r in info['user_rewards']]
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
def evaluate_agents(agents, num_users, save_dir, test_trace_file=TEST_TRACE_FILE, save_plot=True):
    """ Evaluates agents across multiple episodes on unseen test trace. """
    logger.info(f"Evaluating agents for {num_users} users...")

    network_env = NetworkEnvironment(test_trace_file) 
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
        eval_source_counts = {'Edge': 0, 'MEC': 0, 'Cloud': 0}
        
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
                for s, cnt in info['source_counts'].items():
                    eval_source_counts[s] += cnt
                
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
        
        total_chunks = sum(eval_source_counts.values())
        results[name]['edge_pct'] = (eval_source_counts['Edge'] / total_chunks * 100.0) if total_chunks > 0 else 0.0
        results[name]['mec_pct'] = (eval_source_counts['MEC'] / total_chunks * 100.0) if total_chunks > 0 else 0.0
        results[name]['cloud_pct'] = (eval_source_counts['Cloud'] / total_chunks * 100.0) if total_chunks > 0 else 0.0
        if hasattr(agent, 'training_history') and len(agent.training_history) > 0:
            tail = agent.training_history[-20:]
            results[name]['final_train_reward'] = float(np.mean(tail))
        
        # Attach eval metrics to agent for plotting (reflects trained policy, not random exploration)
        agent.source_counts = eval_source_counts
        agent.eval_overestimation = results[name]['avg_overestimation_kbps']
        agent.eval_underestimation = results[name]['avg_underestimation_kbps']

    if save_plot:
        plot_scenario_results(results, num_users, save_dir, RESOLUTIONS)
    return results

# ==========================================
# MULTI-SEED EXECUTION
# ==========================================
SEEDS = [42, 142, 242, 342, 442]
USER_COUNTS_TO_TEST = [5, 10, 15, 25, 50]
FOCAL_USERS = 50
MODEL_NAMES = ['DNN', 'FP32-Matched', 'Proposed BNN']
SCALAR_METRICS = [
    'rebuf', 'switches', 'avg_bitrate_kbps', 'net_qoe',
    'quality_utility', 'rebuf_penalty', 'switch_penalty',
    'avg_overestimation_kbps', 'avg_underestimation_kbps',
    'edge_pct', 'mec_pct', 'cloud_pct', 'final_train_reward'
]


def run_single_seed(seed):
    """Picklable worker executing one full sweep across all user counts for a given seed."""
    torch.set_num_threads(4)
    seed_results = {}
    focal_histories = {}

    logger.info(f"[Seed {seed}] Starting full sweep across user counts: {USER_COUNTS_TO_TEST}")

    for n_users in USER_COUNTS_TO_TEST:
        set_seed(seed + n_users)
        train_path = os.path.join('data/traces', f'train_s{seed}_u{n_users}.csv')
        test_path = os.path.join('data/traces', f'test_s{seed}_u{n_users}.csv')

        try:
            generate_traces_for_users(n_users, train_trace_path=train_path, test_trace_path=test_path)

            agents = {}
            for m_name in MODEL_NAMES:
                agents[m_name] = run_training_simulation(m_name, n_users, trace_file=train_path)

            scenario_metrics = evaluate_agents(
                agents, n_users, RESULTS_DIR, test_trace_file=test_path, save_plot=False
            )

            seed_results[n_users] = {}
            for m_name in MODEL_NAMES:
                seed_results[n_users][m_name] = {
                    k: float(scenario_metrics[m_name][k]) for k in SCALAR_METRICS if k in scenario_metrics[m_name]
                }

            if n_users == FOCAL_USERS:
                for m_name in MODEL_NAMES:
                    focal_histories[m_name] = {
                        'training_history': [float(v) for v in agents[m_name].training_history],
                        'rms_error_history': [float(v) for v in agents[m_name].rms_error_history],
                        'eval_source_counts': dict(agents[m_name].source_counts),
                        'bitrates': [int(b) for b in scenario_metrics[m_name]['bitrates']],
                    }

            logger.info(
                f"[Seed {seed} | N={n_users}] "
                f"BNN QoE={scenario_metrics['Proposed BNN']['net_qoe']:.2f}, "
                f"Rebuf={scenario_metrics['Proposed BNN']['rebuf']:.1f}s | "
                f"DNN QoE={scenario_metrics['DNN']['net_qoe']:.2f}, "
                f"Rebuf={scenario_metrics['DNN']['rebuf']:.1f}s"
            )
        finally:
            for p in (train_path, test_path):
                if os.path.exists(p):
                    os.remove(p)

    logger.info(f"[Seed {seed}] Completed all user counts.")
    return {'seed': seed, 'results': seed_results, 'focal_histories': focal_histories}


def run_full_experiment():
    """ Runs the full 5-seed parallel experimental sweep and ablation study. """
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(PAPER_FIGURES_DIR, exist_ok=True)

    logger.info(f"Starting 5-Seed Experimental Sweep | Seeds: {SEEDS} | User Counts: {USER_COUNTS_TO_TEST}")

    # 1. Model Efficiency Analysis (Ablation at focal scenario N=50)
    env_sample = MultiUserVideoEnvironment(NetworkEnvironment(TRACE_FILE), FOCAL_USERS)
    efficiency_data = calculate_model_efficiency(env_sample.state_dim, env_sample.action_dim_per_user, FOCAL_USERS)
    for m_name, m_stats in efficiency_data.items():
        logger.info(
            f"[Efficiency @ N={FOCAL_USERS}] {m_name}: {m_stats['memory_kb']:.1f} KB, "
            f"{m_stats['energy_uj']:.3f} uJ/step ({m_stats['precision']})"
        )
    with open(os.path.join(RESULTS_DIR, 'model_efficiency.json'), 'w') as f:
        json.dump(efficiency_data, f, indent=2)
    plot_model_efficiency(efficiency_data, RESULTS_DIR)
    shutil.copy(
        os.path.join(RESULTS_DIR, 'fig_model_efficiency.png'),
        os.path.join(PAPER_FIGURES_DIR, 'fig_model_efficiency.png')
    )

    # 2. Execute all seeds in parallel using CUDA-safe 'spawn' context
    ctx = multiprocessing.get_context("spawn")
    all_seed_outputs = []
    with ProcessPoolExecutor(max_workers=len(SEEDS), mp_context=ctx) as executor:
        futures = [executor.submit(run_single_seed, s) for s in SEEDS]
        for fut in futures:
            all_seed_outputs.append(fut.result())

    # 3. Aggregate mean ± std and median [IQR] across seeds
    aggregated_results = {}
    for n_users in USER_COUNTS_TO_TEST:
        aggregated_results[n_users] = {}
        for m_name in MODEL_NAMES:
            stats = {'num_seeds': len(SEEDS)}
            for k in SCALAR_METRICS:
                vals = [out['results'][n_users][m_name][k] for out in all_seed_outputs if k in out['results'][n_users][m_name]]
                if vals:
                    arr = np.asarray(vals, dtype=float)
                    stats[k] = float(np.mean(arr))
                    stats[f'{k}_std'] = float(np.std(arr))
                    stats[f'{k}_median'] = float(np.median(arr))
                    stats[f'{k}_q25'] = float(np.percentile(arr, 25))
                    stats[f'{k}_q75'] = float(np.percentile(arr, 75))
            aggregated_results[n_users][m_name] = stats

    # 3b. Compute paired statistics at focal scenario N=50 (BNN vs DNN / FP32-Matched)
    paired_stats = {}
    for ref_name in ('DNN', 'FP32-Matched'):
        paired_stats[f'BNN_vs_{ref_name}'] = {}
        for k, higher_is_better in [
            ('net_qoe', True),
            ('rebuf', False),
            ('switches', False),
            ('avg_overestimation_kbps', False),
            ('cloud_pct', False),
            ('final_train_reward', True),
        ]:
            bnn_v = np.array([out['results'][FOCAL_USERS]['Proposed BNN'][k] for out in all_seed_outputs], dtype=float)
            ref_v = np.array([out['results'][FOCAL_USERS][ref_name][k] for out in all_seed_outputs], dtype=float)
            diffs = (bnn_v - ref_v) if higher_is_better else (ref_v - bnn_v)
            wins = int(np.sum(diffs > 0))
            mean_d = float(np.mean(diffs))
            std_d = float(np.std(diffs, ddof=1)) if len(diffs) > 1 else 0.0
            t_stat = float(mean_d / (std_d / math.sqrt(len(diffs)))) if std_d > 1e-12 else 0.0
            entry = {
                'bnn_wins': wins,
                'num_seeds': len(diffs),
                'mean_advantage': mean_d,
                'std_diff': std_d,
                'paired_t': t_stat,
                'bnn_per_seed': [float(x) for x in bnn_v],
                'ref_per_seed': [float(x) for x in ref_v],
            }
            try:
                from scipy import stats as sp_stats
                _, p_val = sp_stats.ttest_rel(bnn_v, ref_v)
                entry['paired_p'] = float(p_val)
            except Exception:
                pass
            paired_stats[f'BNN_vs_{ref_name}'][k] = entry

    paired_path = os.path.join(RESULTS_DIR, 'paired_stats_n50.json')
    with open(paired_path, 'w') as f:
        json.dump(paired_stats, f, indent=2)
    logger.info(f"Saved paired statistics at N={FOCAL_USERS} to {paired_path}")

    # 4. Generate N=50 focal figures with mean ± std bands and error bars
    focal_dir = os.path.join(RESULTS_DIR, f'users_{FOCAL_USERS}')
    os.makedirs(focal_dir, exist_ok=True)
    focal_agents = {}
    focal_eval_bitrates = {}

    for m_name in MODEL_NAMES:
        st = aggregated_results[FOCAL_USERS][m_name]
        focal_agents[m_name] = SimpleNamespace(
            training_history_seeds=[out['focal_histories'][m_name]['training_history'] for out in all_seed_outputs],
            rms_error_history_seeds=[out['focal_histories'][m_name]['rms_error_history'] for out in all_seed_outputs],
            eval_overestimation=st['avg_overestimation_kbps'],
            eval_overestimation_std=st['avg_overestimation_kbps_std'],
            eval_underestimation=st['avg_underestimation_kbps'],
            eval_underestimation_std=st['avg_underestimation_kbps_std'],
            source_pct_mean={
                'Edge': st['edge_pct'],
                'MEC': st['mec_pct'],
                'Cloud': st['cloud_pct'],
            },
            source_pct_std={
                'Edge': st['edge_pct_std'],
                'MEC': st['mec_pct_std'],
                'Cloud': st['cloud_pct_std'],
            },
        )
        combined_br = []
        for out in all_seed_outputs:
            combined_br.extend(out['focal_histories'][m_name]['bitrates'])
        focal_eval_bitrates[m_name] = {'bitrates': combined_br}

    plot_training_convergence(focal_agents, FOCAL_USERS, focal_dir)
    plot_rms_error(focal_agents, FOCAL_USERS, focal_dir)
    plot_streaming_source(focal_agents, FOCAL_USERS, focal_dir)
    plot_scenario_results(focal_eval_bitrates, FOCAL_USERS, focal_dir, RESOLUTIONS)

    shutil.copy(os.path.join(focal_dir, 'fig_convergence.png'), os.path.join(PAPER_FIGURES_DIR, 'fig_convergence.png'))
    shutil.copy(os.path.join(focal_dir, 'fig_rms_error.png'), os.path.join(PAPER_FIGURES_DIR, 'fig_rms_error.png'))
    shutil.copy(os.path.join(focal_dir, 'fig_over_under_estimation.png'), os.path.join(PAPER_FIGURES_DIR, 'fig_over_under_estimation.png'))
    shutil.copy(os.path.join(focal_dir, 'fig_streaming_source.png'), os.path.join(PAPER_FIGURES_DIR, 'fig_streaming_source.png'))
    shutil.copy(os.path.join(focal_dir, f'bitrate_dist_users_{FOCAL_USERS}.png'), os.path.join(PAPER_FIGURES_DIR, 'fig_bitrate_distribution.png'))

    # 5. Scalability Analysis Plots across all user loads
    plot_scalability_analysis(aggregated_results, RESULTS_DIR)
    for fig_name in ['final_scalability_rebuf.png', 'final_scalability_stability.png',
                     'final_scalability_bitrate.png', 'final_scalability_qoe.png', 'final_qoe_breakdown.png']:
        src_fig = os.path.join(RESULTS_DIR, fig_name)
        if os.path.exists(src_fig):
            shutil.copy(src_fig, os.path.join(PAPER_FIGURES_DIR, fig_name))

    # 6. Save summary JSON (and seed metadata)
    summary_path = os.path.join(RESULTS_DIR, 'experiment_summary.json')
    with open(summary_path, 'w') as f:
        json.dump(aggregated_results, f, indent=2)
    with open(os.path.join(RESULTS_DIR, 'experiment_meta.json'), 'w') as f:
        json.dump({'seeds': SEEDS, 'num_seeds': len(SEEDS), 'user_counts': USER_COUNTS_TO_TEST}, f, indent=2)

    logger.info("=" * 60)
    logger.info("5-SEED EXPERIMENT COMPLETE! Summary saved to " + summary_path)
    logger.info("=" * 60)

if __name__ == "__main__":
    run_full_experiment()