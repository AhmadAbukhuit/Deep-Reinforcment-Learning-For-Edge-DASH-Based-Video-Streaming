"""
Classical and reference ABR baselines for sanity checks and evaluation:
  - Always-240p
  - Random
  - BBA (Buffer-Based Algorithm)
  - FESTIVE (harmonic-mean throughput with safety margin)
  - Myopic Oracle (1-step upper bound using exact link rates + tier delays)
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

# Ensure repo root is importable when executed as a script
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.simulation_env import (
    MultiUserVideoEnvironment,
    NetworkEnvironment,
    SingleUserPlayer,
    generate_hetnet_scenario,
)

BITRATES_BPS = [SingleUserPlayer.VIDEO_BITRATES[i] for i in range(SingleUserPlayer.NUM_BITRATES)]
BITRATES_KBPS = [b / 1000.0 for b in BITRATES_BPS]


def always_240p_action(env):
    """Lowest-rung constant bitrate policy (240p / 300 kbps)."""
    return [0] * env.num_users


def make_random_policy(seed=0):
    rng = np.random.Generator(np.random.PCG64(seed))

    def _random_action(env):
        return rng.integers(0, SingleUserPlayer.NUM_BITRATES, size=env.num_users).tolist()

    return _random_action


def bba_action(env, r_min=2.0, r_max=12.0):
    """Buffer-Based Algorithm (BBA): linear mapping across [r_min, r_max]."""
    actions = []
    num_levels = len(BITRATES_BPS)
    for user in env.users:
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


def festive_action(env, history_window=5, safety_factor=0.85):
    """FESTIVE-style harmonic-mean throughput-based ABR selection."""
    actions = []
    for user in env.users:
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


def oracle_action(env):
    """One-step myopic oracle maximizing immediate Eq. (1) QoE."""
    return env.compute_myopic_oracle_actions()


def evaluate_policy(policy_fn, scenario, num_users, sim_steps=100, eval_episodes=5, start_indices=None):
    """
    Evaluates a policy on a HetNet scenario dict (or trace path) over identical
    episode start windows.
    """
    network_env = NetworkEnvironment(scenario)
    player_env = MultiUserVideoEnvironment(network_env, num_users)

    if start_indices is None:
        max_start = max(1, network_env.trace_len - sim_steps)
        start_indices = [int(i * max_start / eval_episodes) for i in range(eval_episodes)]

    total_rebuf = 0.0
    total_switch_rate = 0.0
    total_switch_mag_mbps = 0.0
    total_net_qoe = 0.0
    total_quality_utility = 0.0
    total_rebuf_penalty = 0.0
    total_switch_penalty = 0.0
    total_over = 0.0
    total_under = 0.0
    total_sq_err = 0.0
    total_link_kbps = 0.0
    trans_delay_sum = 0.0
    cloud_delay_sum = 0.0
    trans_delay_steps = 0
    cloud_delay_steps = 0
    all_bitrates = []
    source_counts = {"Edge": 0, "MEC_Cache": 0, "MEC_Transcode": 0, "Cloud": 0}

    for start_idx in start_indices:
        player_env.reset(start_index=start_idx)
        for _ in range(sim_steps):
            action = policy_fn(player_env)
            _, _, done, info = player_env.step(action)
            all_bitrates.extend(action)

            total_rebuf += info["total_rebuffering_sec"]
            total_switch_rate += info["switch_rate"]
            total_switch_mag_mbps += info["switch_magnitude_mbps"]
            total_net_qoe += info["total_net_qoe"]
            total_quality_utility += info["quality_utility"]
            total_rebuf_penalty += info["rebuf_penalty"]
            total_switch_penalty += info["switch_penalty"]
            total_over += info["avg_overestimation_kbps"]
            total_under += info["avg_underestimation_kbps"]
            total_sq_err += info["squared_bitrate_error_kbps2"]
            total_link_kbps += info["avg_link_rate_kbps"]

            sd = info["source_counts_detailed"]
            for k, cnt in sd.items():
                source_counts[k] += cnt
            if sd["MEC_Transcode"] > 0:
                trans_delay_sum += info["avg_transcode_delay_sec"]
                trans_delay_steps += 1
            if sd["Cloud"] > 0:
                cloud_delay_sum += info["avg_cloud_delay_sec"]
                cloud_delay_steps += 1
            if done:
                break

    num_eval_steps = eval_episodes * sim_steps
    # Switch rate averages over steps 1..sim_steps-1 where a previous action exists
    num_switch_steps = max(1, eval_episodes * (sim_steps - 1))
    total_chunks = max(1, sum(source_counts.values()))
    mec_total = source_counts["MEC_Cache"] + source_counts["MEC_Transcode"]

    return {
        "rebuf": total_rebuf / eval_episodes,
        "switch_rate": total_switch_rate / num_switch_steps,
        "switch_magnitude_mbps": total_switch_mag_mbps / num_switch_steps,
        "avg_bitrate_kbps": float(np.mean([BITRATES_KBPS[int(i)] for i in all_bitrates])),
        "net_qoe": total_net_qoe / num_eval_steps,
        "quality_utility": total_quality_utility / num_eval_steps,
        "rebuf_penalty": total_rebuf_penalty / num_eval_steps,
        "switch_penalty": total_switch_penalty / num_eval_steps,
        "bitrate_rmse_kbps": float(np.sqrt(total_sq_err / num_eval_steps)),
        "avg_overestimation_kbps": total_over / num_eval_steps,
        "avg_underestimation_kbps": total_under / num_eval_steps,
        "avg_link_rate_kbps": total_link_kbps / num_eval_steps,
        "edge_pct": source_counts["Edge"] / total_chunks * 100.0,
        "mec_pct": mec_total / total_chunks * 100.0,
        "mec_cache_pct": source_counts["MEC_Cache"] / total_chunks * 100.0,
        "mec_transcode_pct": source_counts["MEC_Transcode"] / total_chunks * 100.0,
        "cloud_pct": source_counts["Cloud"] / total_chunks * 100.0,
        "avg_transcode_delay_ms": (trans_delay_sum / trans_delay_steps * 1000.0) if trans_delay_steps > 0 else 0.0,
        "avg_cloud_delay_ms": (cloud_delay_sum / cloud_delay_steps * 1000.0) if cloud_delay_steps > 0 else 0.0,
    }


def run_classical_baselines_n50(seeds=(42, 142, 242, 342, 442), num_users=50):
    policies = {
        "Always-240p": always_240p_action,
        "BBA": bba_action,
        "FESTIVE": festive_action,
        "Oracle": oracle_action,
    }
    per_seed = {p: [] for p in policies}

    for seed in seeds:
        test_scenario = generate_hetnet_scenario(num_users=num_users, seed=seed + 10_000 + num_users)
        for name, fn in policies.items():
            per_seed[name].append(evaluate_policy(fn, test_scenario, num_users=num_users))

    metric_keys = list(per_seed["BBA"][0].keys())
    summary = {}
    for name in policies:
        stats = {"num_seeds": len(seeds)}
        for k in metric_keys:
            vals = np.array([row[k] for row in per_seed[name]], dtype=float)
            stats[k] = float(np.mean(vals))
            stats[f"{k}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            stats[f"{k}_median"] = float(np.median(vals))
            stats[f"{k}_q25"] = float(np.percentile(vals, 25))
            stats[f"{k}_q75"] = float(np.percentile(vals, 75))
        summary[name] = stats

    out_path = os.path.join("outputs", "figures", "classical_baselines_n50.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    return summary


if __name__ == "__main__":
    summary = run_classical_baselines_n50()
    for name, s in summary.items():
        print(
            f"[N=50] {name:11s} | QoE={s['net_qoe']:+.3f}±{s['net_qoe_std']:.3f} | "
            f"Rebuf={s['rebuf']:.1f}s | BR={s['avg_bitrate_kbps']:.0f}kbps | "
            f"Sw={s['switch_rate']:.3f} | RMSE={s['bitrate_rmse_kbps']:.0f}kbps | "
            f"Tiers(E/MC/MT/C)={s['edge_pct']:.1f}/{s['mec_cache_pct']:.1f}/"
            f"{s['mec_transcode_pct']:.1f}/{s['cloud_pct']:.1f}%"
        )
