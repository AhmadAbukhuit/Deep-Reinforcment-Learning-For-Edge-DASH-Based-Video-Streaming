"""
Classical non-DRL ABR baselines (BBA and FESTIVE) for peak-congestion comparison
at N=50 users across the exact same 5 seeds used by the DRL sweep.
"""
import json
import os
import random
import sys
from pathlib import Path

import numpy as np

# Ensure repo root is importable when executed as a script
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import main as exp_main
from src.simulation_env import MultiUserVideoEnvironment, NetworkEnvironment, SingleUserPlayer

BITRATES_BPS = [SingleUserPlayer.VIDEO_BITRATES[i] for i in range(SingleUserPlayer.NUM_BITRATES)]
BITRATES_KBPS = [b / 1000.0 for b in BITRATES_BPS]


def bba_action(users, r_min=2.0, r_max=12.0):
    """Buffer-Based Algorithm (BBA): linear mapping across [r_min, r_max]."""
    actions = []
    num_levels = len(BITRATES_BPS)
    for user in users:
        buf = user.buffer_sec
        if buf <= r_min:
            actions.append(0)
        elif buf >= r_max:
            actions.append(num_levels - 1)
        else:
            frac = (buf - r_min) / (r_max - r_min)
            idx = int(np.floor(frac * (num_levels - 1)))
            actions.append(max(0, min(num_levels - 1, idx)))
    return actions


def festive_action(users, history_window=5, safety_factor=0.85):
    """FESTIVE-style harmonic-mean throughput-based ABR selection."""
    actions = []
    for user in users:
        hist = [v for v in list(user.throughput_history)[-history_window:] if v > 0]
        if not hist:
            actions.append(0)
            continue
        harm_mean = len(hist) / sum(1.0 / v for v in hist)
        target_bps = safety_factor * harm_mean
        chosen = 0
        for idx, br in enumerate(BITRATES_BPS):
            if br <= target_bps:
                chosen = idx
        actions.append(chosen)
    return actions


def evaluate_policy(policy_fn, test_trace_path, num_users=50, sim_steps=100, eval_episodes=5):
    """Evaluates a classical heuristic policy over evenly spaced test windows."""
    network_env = NetworkEnvironment(test_trace_path)
    player_env = MultiUserVideoEnvironment(network_env, num_users)

    max_start = max(1, network_env.trace_len - sim_steps)
    start_indices = [int(i * max_start / eval_episodes) for i in range(eval_episodes)]

    total_rebuf = 0.0
    total_switches = 0.0
    total_net_qoe = 0.0
    total_quality_utility = 0.0
    total_rebuf_penalty = 0.0
    total_switch_penalty = 0.0
    total_over = 0.0
    total_under = 0.0
    all_bitrates = []
    source_counts = {'Edge': 0, 'MEC': 0, 'Cloud': 0}

    for start_idx in start_indices:
        network_env.trace_index = start_idx
        for user in player_env.users:
            user.__init__(user.user_id)
        last_actions = None

        for _ in range(sim_steps):
            action = policy_fn(player_env.users)
            if last_actions is not None:
                total_switches += float(np.sum(np.abs(np.array(action) - np.array(last_actions))))
            last_actions = action

            _, _, done, info = player_env.step(action)
            all_bitrates.extend(action)
            total_rebuf += info['total_rebuffering_sec']
            total_net_qoe += info['total_net_qoe']
            total_quality_utility += info['quality_utility']
            total_rebuf_penalty += info['rebuf_penalty']
            total_switch_penalty += info['switch_penalty']
            total_over += info['avg_overestimation_kbps']
            total_under += info['avg_underestimation_kbps']
            for s, cnt in info['source_counts'].items():
                source_counts[s] += cnt
            if done:
                break

    num_eval_steps = eval_episodes * sim_steps
    total_chunks = sum(source_counts.values())
    return {
        'rebuf': total_rebuf / eval_episodes,
        'switches': total_switches / (num_eval_steps * num_users),
        'avg_bitrate_kbps': float(np.mean([BITRATES_KBPS[int(i)] for i in all_bitrates])),
        'net_qoe': total_net_qoe / num_eval_steps,
        'quality_utility': total_quality_utility / num_eval_steps,
        'rebuf_penalty': total_rebuf_penalty / num_eval_steps,
        'switch_penalty': total_switch_penalty / num_eval_steps,
        'avg_overestimation_kbps': total_over / num_eval_steps,
        'avg_underestimation_kbps': total_under / num_eval_steps,
        'edge_pct': (source_counts['Edge'] / total_chunks * 100.0) if total_chunks > 0 else 0.0,
        'mec_pct': (source_counts['MEC'] / total_chunks * 100.0) if total_chunks > 0 else 0.0,
        'cloud_pct': (source_counts['Cloud'] / total_chunks * 100.0) if total_chunks > 0 else 0.0,
    }


def run_classical_baselines_n50():
    num_users = 50
    seeds = exp_main.SEEDS
    policies = {
        'BBA': bba_action,
        'FESTIVE': festive_action,
    }
    per_seed = {p: [] for p in policies}

    for seed in seeds:
        exp_main.set_seed(seed + num_users)
        train_path = os.path.join('data/traces', f'tmp_cls_train_s{seed}.csv')
        test_path = os.path.join('data/traces', f'tmp_cls_test_s{seed}.csv')
        try:
            exp_main.generate_traces_for_users(num_users, train_trace_path=train_path, test_trace_path=test_path)
            for name, fn in policies.items():
                metrics = evaluate_policy(
                    fn, test_path, num_users=num_users,
                    sim_steps=exp_main.SIM_STEPS, eval_episodes=exp_main.EVAL_EPISODES
                )
                per_seed[name].append(metrics)
        finally:
            for p in (train_path, test_path):
                if os.path.exists(p):
                    os.remove(p)

    metric_keys = list(per_seed['BBA'][0].keys())
    summary = {}
    for name in policies:
        stats = {'num_seeds': len(seeds)}
        for k in metric_keys:
            vals = np.array([row[k] for row in per_seed[name]], dtype=float)
            stats[k] = float(np.mean(vals))
            stats[f'{k}_std'] = float(np.std(vals))
            stats[f'{k}_median'] = float(np.median(vals))
            stats[f'{k}_q25'] = float(np.percentile(vals, 25))
            stats[f'{k}_q75'] = float(np.percentile(vals, 75))
        summary[name] = stats

    out_path = os.path.join(exp_main.RESULTS_DIR, 'classical_baselines_n50.json')
    os.makedirs(exp_main.RESULTS_DIR, exist_ok=True)
    with open(out_path, 'w') as f:
        json.dump(summary, f, indent=2)

    for name, s in summary.items():
        print(
            f"[Classical N=50] {name}: "
            f"rebuf={s['rebuf']:.1f}±{s['rebuf_std']:.1f}s (med {s['rebuf_median']:.1f}), "
            f"qoe={s['net_qoe']:.2f}±{s['net_qoe_std']:.2f} (med {s['net_qoe_median']:.2f}), "
            f"sw={s['switches']:.4f}±{s['switches_std']:.4f}, "
            f"br={s['avg_bitrate_kbps']:.1f}kbps, "
            f"over={s['avg_overestimation_kbps']:.1f}kbps, "
            f"src=({s['edge_pct']:.1f}/{s['mec_pct']:.1f}/{s['cloud_pct']:.1f}%)"
        )
    print(f"Saved classical baseline summary to {out_path}")


if __name__ == "__main__":
    run_classical_baselines_n50()
