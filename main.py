"""
RL-Edge-DASH Phase 3 Full Experiment Runner:
  - 10 independent seeds ([1..10]), disjoint from Phase 1/2 tuning seeds
  - Fresh, independent HetNet topologies, user PPP positions, Zipf video
    assignments, and fading traces for TRAIN vs. UNSEEN TEST per (seed, N)
  - 4-way DRL precision ladder (Centralized FP32, FP32-Matched, INT8-Matched,
    Proposed BNN) trained with unified PPO+GAE and equally tuned LRs
  - 4 classical/reference baselines (Always-240p, BBA, FESTIVE, Oracle)
    evaluated on the exact same test windows across all N in {5, 10, 15, 25, 50}
  - Exact paired t-tests, p-values, 95% CIs, and pre-specified non-inferiority
    testing (margin = 0.25 QoE units)
"""
import json
import os
import platform
import random
import shutil
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import numpy as np
import torch
import yaml

from src.agents import (
    BNNAgent,
    CentralizedFP32Agent,
    FP32MatchedAgent,
    INT8MatchedAgent,
)
from src.classical_baselines import (
    always_240p_action,
    bba_action,
    evaluate_policy,
    festive_action,
    oracle_action,
)
from src.logger import logger
from src.models import calculate_model_efficiency
from src.simulation_env import (
    MultiUserVideoEnvironment,
    NetworkEnvironment,
    SingleUserPlayer,
    generate_hetnet_scenario,
)
from src.stats_utils import HAS_SCIPY, paired_comparison, summarize_samples
from visualization.plot_model_efficiency import plot_model_efficiency
from visualization.plot_rms_error import plot_rms_error
from visualization.plot_scalability_analysis import plot_scalability_analysis
from visualization.plot_scenario_results import plot_scenario_results
from visualization.plot_streaming_source import plot_streaming_source
from visualization.plot_training_convergence import plot_training_convergence

# ==========================================
# Configuration
# ==========================================
def load_config(config_path="config/default_params.yaml"):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


CFG = load_config()
RESULTS_DIR = CFG["paths"]["results_dir"]
PAPER_FIGURES_DIR = CFG["paths"].get("paper_figures_dir", "docs/figures")
SIM_STEPS = int(CFG["simulation"]["steps_per_episode"])
NUM_EPISODES = int(CFG["simulation"]["num_episodes"])
EVAL_EPISODES = int(CFG["simulation"]["eval_episodes"])
PPO_CFG = CFG["hyperparameters"]["ppo"]

SEEDS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
USER_COUNTS_TO_TEST = [5, 10, 15, 25, 50]
FOCAL_USERS = 50
MODEL_NAMES = ["Centralized FP32", "FP32-Matched", "INT8-Matched", "Proposed BNN"]
CLASSICAL_NAMES = ["Always-240p", "BBA", "FESTIVE", "Oracle"]
ALL_METHODS = MODEL_NAMES + CLASSICAL_NAMES
RESOLUTIONS = ["240p", "360p", "480p", "720p", "1080p", "1440p"]

# Pre-specified non-inferiority margin (QoE units) locked BEFORE running Phase 3
PRE_SPECIFIED_NI_MARGIN_QOE = 0.25

MODEL_LRS = {
    "Centralized FP32": float(CFG["hyperparameters"]["centralized_fp32"]["lr"]),
    "FP32-Matched":     float(CFG["hyperparameters"]["fp32_matched"]["lr"]),
    "INT8-Matched":     float(CFG["hyperparameters"]["int8_matched"]["lr"]),
    "Proposed BNN":     float(CFG["hyperparameters"]["bnn"]["lr"]),
}

SCALAR_METRICS = [
    "rebuf",
    "switch_rate",
    "switch_magnitude_mbps",
    "avg_bitrate_kbps",
    "net_qoe",
    "quality_utility",
    "rebuf_penalty",
    "switch_penalty",
    "bitrate_rmse_kbps",
    "avg_overestimation_kbps",
    "avg_underestimation_kbps",
    "avg_link_rate_kbps",
    "edge_pct",
    "mec_pct",
    "mec_cache_pct",
    "mec_transcode_pct",
    "cloud_pct",
    "avg_transcode_delay_ms",
    "avg_cloud_delay_ms",
    "final_train_qoe",
]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_agent(model_name, state_dim, action_dim, num_users):
    kwargs = dict(
        learning_rate=MODEL_LRS[model_name],
        gamma=float(PPO_CFG["gamma"]),
        gae_lambda=float(PPO_CFG["gae_lambda"]),
        clip_eps=float(PPO_CFG["clip_eps"]),
        ppo_epochs=int(PPO_CFG["ppo_epochs"]),
        minibatches=int(PPO_CFG["minibatches"]),
        entropy_coef_start=float(PPO_CFG["entropy_coef_start"]),
        entropy_coef_end=float(PPO_CFG["entropy_coef_end"]),
        value_coef=float(PPO_CFG["value_coef"]),
        max_grad_norm=float(PPO_CFG["max_grad_norm"]),
        reward_scale=float(PPO_CFG["reward_scale"]),
        device="cpu",
    )
    if model_name == "Centralized FP32":
        return CentralizedFP32Agent(state_dim, action_dim, num_users, **kwargs)
    if model_name == "FP32-Matched":
        return FP32MatchedAgent(state_dim, action_dim, num_users, **kwargs)
    if model_name == "INT8-Matched":
        return INT8MatchedAgent(state_dim, action_dim, num_users, **kwargs)
    if model_name == "Proposed BNN":
        return BNNAgent(state_dim, action_dim, num_users, **kwargs)
    raise ValueError(f"Unknown model name: {model_name}")


def _get_git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def run_unit_job(job):
    """
    Trains all 4 DRL models and evaluates all 8 methods on a single (seed, n_users)
    pair with completely independent TRAIN and UNSEEN TEST HetNet topologies/traces.
    """
    seed, n_users = job
    torch.set_num_threads(1)

    train_seed = seed * 1000 + n_users
    test_seed = (seed + 500) * 1000 + n_users
    train_sc = generate_hetnet_scenario(num_users=n_users, trace_len=2000, seed=train_seed)
    test_sc = generate_hetnet_scenario(num_users=n_users, trace_len=2000, seed=test_seed)

    # Identical deterministic evaluation windows for ALL 8 methods
    max_start_test = max(1, test_sc["rates_bps"].shape[0] - SIM_STEPS)
    eval_start_indices = [int(i * max_start_test / EVAL_EPISODES) for i in range(EVAL_EPISODES)]

    unit_metrics = {}
    focal_histories = {}
    focal_bitrates = {}

    # 1. Train & evaluate all 4 DRL models
    for m_idx, m_name in enumerate(MODEL_NAMES):
        set_seed(seed * 100 + n_users * 10 + m_idx)
        train_net = NetworkEnvironment(train_sc)
        train_env = MultiUserVideoEnvironment(train_net, n_users)
        agent = make_agent(m_name, train_env.state_dim, train_env.action_dim_per_user, n_users)

        max_start_train = max(1, train_net.trace_len - SIM_STEPS)
        train_qoe_history = []
        train_rmse_history = []

        for ep in range(NUM_EPISODES):
            start_idx = random.randint(0, max_start_train)
            state = train_env.reset(start_index=start_idx)
            ep_qoe = 0.0
            ep_sq_err = 0.0
            for step in range(SIM_STEPS):
                actions = agent.get_action(state, deterministic=False)
                next_state, _, done, info = train_env.step(actions)
                agent.store_reward(info["user_rewards"])
                ep_qoe += info["total_net_qoe"]
                ep_sq_err += info["squared_bitrate_error_kbps2"]
                state = next_state
                if step == SIM_STEPS - 1 or done:
                    progress = ep / max(1, NUM_EPISODES - 1)
                    agent.learn(next_state, done=True, progress=progress)

            train_qoe_history.append(ep_qoe / SIM_STEPS)
            train_rmse_history.append(float(np.sqrt(ep_sq_err / SIM_STEPS)))

        # Unseen test evaluation (deterministic)
        def _drl_policy(env, _ag=agent):
            return _ag.get_action(env.get_global_state(), deterministic=True)

        eval_res = evaluate_policy(
            _drl_policy,
            test_sc,
            num_users=n_users,
            sim_steps=SIM_STEPS,
            eval_episodes=EVAL_EPISODES,
            start_indices=eval_start_indices,
        )
        tail = min(100, max(1, NUM_EPISODES // 6))
        eval_res["final_train_qoe"] = float(np.mean(train_qoe_history[-tail:]))
        eval_res["updates"] = int(agent.total_updates)
        unit_metrics[m_name] = eval_res

        if n_users == FOCAL_USERS:
            focal_histories[m_name] = {
                "training_history": [float(v) for v in train_qoe_history],
                "rms_error_history": [float(v) for v in train_rmse_history],
            }
            # Collect resolution histogram from unseen test evaluation
            br_env = MultiUserVideoEnvironment(NetworkEnvironment(test_sc), n_users)
            bitrates = []
            for st_idx in eval_start_indices:
                br_env.reset(start_index=st_idx)
                for _ in range(SIM_STEPS):
                    acts = agent.get_action(br_env.get_global_state(), deterministic=True)
                    bitrates.extend(acts)
                    br_env.step(acts)
            focal_bitrates[m_name] = {"bitrates": [int(b) for b in bitrates]}

    # 2. Evaluate all 4 classical/reference baselines on the exact same test windows
    for c_name, c_fn in (
        ("Always-240p", always_240p_action),
        ("BBA", bba_action),
        ("FESTIVE", festive_action),
        ("Oracle", oracle_action),
    ):
        eval_res = evaluate_policy(
            c_fn,
            test_sc,
            num_users=n_users,
            sim_steps=SIM_STEPS,
            eval_episodes=EVAL_EPISODES,
            start_indices=eval_start_indices,
        )
        eval_res["final_train_qoe"] = eval_res["net_qoe"]
        unit_metrics[c_name] = eval_res

    return {
        "seed": seed,
        "num_users": n_users,
        "metrics": unit_metrics,
        "focal_histories": focal_histories,
        "focal_bitrates": focal_bitrates,
    }


def build_paired_suite(metrics_by_seed, n_users):
    """Computes exact paired t-tests, p-values, 95% CIs, and non-inferiority checks."""
    pairs = [
        ("Proposed BNN", "FP32-Matched"),
        ("Proposed BNN", "INT8-Matched"),
        ("Proposed BNN", "Centralized FP32"),
        ("Proposed BNN", "BBA"),
        ("Proposed BNN", "FESTIVE"),
        ("INT8-Matched", "FP32-Matched"),
        ("FP32-Matched", "Centralized FP32"),
        ("FP32-Matched", "BBA"),
        ("FP32-Matched", "FESTIVE"),
    ]
    metric_specs = [
        ("net_qoe", True, PRE_SPECIFIED_NI_MARGIN_QOE),
        ("rebuf", False, None),
        ("switch_rate", False, None),
        ("avg_bitrate_kbps", True, None),
        ("cloud_pct", False, None),
        ("avg_overestimation_kbps", False, None),
        ("bitrate_rmse_kbps", False, None),
        ("final_train_qoe", True, None),
    ]
    suite = {}
    for a_name, b_name in pairs:
        key = f"{a_name}__vs__{b_name}"
        suite[key] = {}
        for m_key, higher_better, ni_margin in metric_specs:
            vals_a = [metrics_by_seed[s][a_name][m_key] for s in SEEDS]
            vals_b = [metrics_by_seed[s][b_name][m_key] for s in SEEDS]
            suite[key][m_key] = paired_comparison(
                vals_a, vals_b, higher_is_better=higher_better, ni_margin=ni_margin
            )
    return suite


def run_full_experiment():
    t0 = time.time()
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(PAPER_FIGURES_DIR, exist_ok=True)
    os.makedirs("outputs/logs", exist_ok=True)

    # Dedicated auditable run log
    run_log_path = Path("outputs/logs/phase3_final_10seed.log")
    logger.info(
        f"Starting Phase 3 10-Seed Sweep | Seeds={SEEDS} | N={USER_COUNTS_TO_TEST} | "
        f"Episodes={NUM_EPISODES} | LRs={MODEL_LRS} | scipy={HAS_SCIPY}"
    )

    # 1. 4-Way Actor Efficiency Ablation at N=50
    eff = calculate_model_efficiency(FOCAL_USERS * 32, SingleUserPlayer.NUM_BITRATES, FOCAL_USERS)
    with open(os.path.join(RESULTS_DIR, "model_efficiency.json"), "w") as f:
        json.dump(eff, f, indent=2)
    plot_model_efficiency(eff, RESULTS_DIR)
    shutil.copy(
        os.path.join(RESULTS_DIR, "fig_model_efficiency.png"),
        os.path.join(PAPER_FIGURES_DIR, "fig_model_efficiency.png"),
    )

    # 2. Schedule heaviest jobs first (N=50 -> N=5) for optimal CPU balancing
    jobs = [(s, n) for n in sorted(USER_COUNTS_TO_TEST, reverse=True) for s in SEEDS]
    max_workers = min(24, max(4, (os.cpu_count() or 8) - 4))
    logger.info(f"Dispatching {len(jobs)} independent (seed, N) jobs across {max_workers} CPU workers...")

    all_outputs = []
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        for idx, res in enumerate(executor.map(run_unit_job, jobs), start=1):
            all_outputs.append(res)
            n = res["num_users"]
            s = res["seed"]
            m = res["metrics"]
            msg = (
                f"[{idx:02d}/{len(jobs)}] seed={s:2d} N={n:2d} | "
                f"BNN={m['Proposed BNN']['net_qoe']:+.3f} "
                f"INT8={m['INT8-Matched']['net_qoe']:+.3f} "
                f"FP32M={m['FP32-Matched']['net_qoe']:+.3f} "
                f"Cent={m['Centralized FP32']['net_qoe']:+.3f} | "
                f"BBA={m['BBA']['net_qoe']:+.3f} "
                f"FEST={m['FESTIVE']['net_qoe']:+.3f} "
                f"Orac={m['Oracle']['net_qoe']:+.3f}"
            )
            logger.info(msg)

    # 3. Organize results by (N, seed)
    by_n_seed = {n: {} for n in USER_COUNTS_TO_TEST}
    focal_histories_by_model = {m: {"training": [], "rmse": []} for m in MODEL_NAMES}
    focal_bitrates_agg = {m: {"bitrates": []} for m in MODEL_NAMES}

    for out in sorted(all_outputs, key=lambda r: (r["num_users"], r["seed"])):
        n = out["num_users"]
        s = out["seed"]
        by_n_seed[n][s] = out["metrics"]
        if n == FOCAL_USERS:
            for m in MODEL_NAMES:
                focal_histories_by_model[m]["training"].append(out["focal_histories"][m]["training_history"])
                focal_histories_by_model[m]["rmse"].append(out["focal_histories"][m]["rms_error_history"])
                focal_bitrates_agg[m]["bitrates"].extend(out["focal_bitrates"][m]["bitrates"])

    # 4. Aggregate summary statistics (mean, sample SD, 95% CI, median, IQR, min, max)
    summary_json = {}
    plot_data = {}
    paired_all_n = {}

    for n in USER_COUNTS_TO_TEST:
        summary_json[str(n)] = {}
        plot_data[n] = {}
        for method in ALL_METHODS:
            m_summary = {"num_seeds": len(SEEDS)}
            m_flat = {}
            for k in SCALAR_METRICS:
                vals = [by_n_seed[n][s][method][k] for s in SEEDS]
                ss = summarize_samples(vals)
                m_summary[k] = ss
                m_flat[k] = ss["mean"]
                m_flat[f"{k}_std"] = ss["std"]
                m_flat[f"{k}_median"] = ss["median"]
                m_flat[f"{k}_q25"] = ss["q25"]
                m_flat[f"{k}_q75"] = ss["q75"]
            summary_json[str(n)][method] = m_summary
            plot_data[n][method] = m_flat
        paired_all_n[str(n)] = build_paired_suite(by_n_seed[n], n)

    # Save JSON artifacts
    with open(os.path.join(RESULTS_DIR, "experiment_summary.json"), "w") as f:
        json.dump(summary_json, f, indent=2)
    with open(os.path.join(RESULTS_DIR, "paired_stats_all_n.json"), "w") as f:
        json.dump(paired_all_n, f, indent=2)
    with open(os.path.join(RESULTS_DIR, "paired_stats_n50.json"), "w") as f:
        json.dump(paired_all_n[str(FOCAL_USERS)], f, indent=2)

    elapsed = time.time() - t0
    meta = {
        "timestamp": datetime.now().isoformat(),
        "git_commit": _get_git_commit(),
        "runtime_sec": round(elapsed, 2),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "scipy_available": HAS_SCIPY,
        "cpu_count": os.cpu_count(),
        "max_workers": max_workers,
        "platform": platform.platform(),
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "seeds": SEEDS,
        "user_counts": USER_COUNTS_TO_TEST,
        "focal_users": FOCAL_USERS,
        "num_episodes": NUM_EPISODES,
        "sim_steps": SIM_STEPS,
        "eval_episodes": EVAL_EPISODES,
        "ppo_updates_per_model": NUM_EPISODES * int(PPO_CFG["ppo_epochs"]) * int(PPO_CFG["minibatches"]),
        "model_lrs": MODEL_LRS,
        "ppo_config": PPO_CFG,
        "pre_specified_ni_margin_qoe": PRE_SPECIFIED_NI_MARGIN_QOE,
        "network_config": CFG.get("network", {}),
        "caching_config": CFG.get("caching", {}),
    }
    with open(os.path.join(RESULTS_DIR, "experiment_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    # 5. Generate & copy all publication figures
    plot_scalability_analysis(plot_data, RESULTS_DIR)

    # Build lightweight namespace objects for focal-load figures
    agents_ns = {}
    for m in MODEL_NAMES:
        ms = summary_json[str(FOCAL_USERS)][m]
        agents_ns[m] = SimpleNamespace(
            training_history_seeds=focal_histories_by_model[m]["training"],
            rms_error_history_seeds=focal_histories_by_model[m]["rmse"],
            eval_overestimation=ms["avg_overestimation_kbps"]["mean"],
            eval_overestimation_std=ms["avg_overestimation_kbps"]["std"],
            eval_underestimation=ms["avg_underestimation_kbps"]["mean"],
            eval_underestimation_std=ms["avg_underestimation_kbps"]["std"],
            source_pct_mean={
                "Edge": ms["edge_pct"]["mean"],
                "MEC_Cache": ms["mec_cache_pct"]["mean"],
                "MEC_Transcode": ms["mec_transcode_pct"]["mean"],
                "Cloud": ms["cloud_pct"]["mean"],
            },
            source_pct_std={
                "Edge": ms["edge_pct"]["std"],
                "MEC_Cache": ms["mec_cache_pct"]["std"],
                "MEC_Transcode": ms["mec_transcode_pct"]["std"],
                "Cloud": ms["cloud_pct"]["std"],
            },
        )
    # Also include BBA in delivery-tier comparison
    bba_ms = summary_json[str(FOCAL_USERS)]["BBA"]
    source_ns = dict(agents_ns)
    source_ns["BBA"] = SimpleNamespace(
        source_pct_mean={
            "Edge": bba_ms["edge_pct"]["mean"],
            "MEC_Cache": bba_ms["mec_cache_pct"]["mean"],
            "MEC_Transcode": bba_ms["mec_transcode_pct"]["mean"],
            "Cloud": bba_ms["cloud_pct"]["mean"],
        },
        source_pct_std={
            "Edge": bba_ms["edge_pct"]["std"],
            "MEC_Cache": bba_ms["mec_cache_pct"]["std"],
            "MEC_Transcode": bba_ms["mec_transcode_pct"]["std"],
            "Cloud": bba_ms["cloud_pct"]["std"],
        },
    )

    plot_training_convergence(agents_ns, FOCAL_USERS, RESULTS_DIR)
    plot_rms_error(agents_ns, FOCAL_USERS, RESULTS_DIR)
    plot_streaming_source(source_ns, FOCAL_USERS, RESULTS_DIR)
    plot_scenario_results(focal_bitrates_agg, FOCAL_USERS, RESULTS_DIR, RESOLUTIONS)

    figure_files = [
        "fig_model_efficiency.png",
        "final_scalability_rebuf.png",
        "final_scalability_stability.png",
        "final_scalability_bitrate.png",
        "final_scalability_qoe.png",
        "final_qoe_breakdown.png",
        "fig_over_under_estimation.png",
        "fig_rms_error.png",
        "fig_streaming_source.png",
        "fig_convergence.png",
    ]
    for fn in figure_files:
        src = os.path.join(RESULTS_DIR, fn)
        if os.path.exists(src):
            shutil.copy(src, os.path.join(PAPER_FIGURES_DIR, fn))
    shutil.copy(
        os.path.join(RESULTS_DIR, f"bitrate_dist_users_{FOCAL_USERS}.png"),
        os.path.join(PAPER_FIGURES_DIR, "fig_bitrate_distribution.png"),
    )

    # Save concise final summary report to outputs/logs/phase3_final_10seed.log
    lines = [
        f"Phase 3 10-Seed Sweep Completed in {elapsed:.1f}s (git {meta['git_commit']})",
        f"Seeds: {SEEDS} | Episodes: {NUM_EPISODES} | LRs: {MODEL_LRS} | NI margin: {PRE_SPECIFIED_NI_MARGIN_QOE}",
        "",
        "=== NET QoE SUMMARY (mean +/- sample SD) ===",
    ]
    header = f"{'N':>3s} | " + " | ".join(f"{m[:9]:>13s}" for m in ALL_METHODS)
    lines.append(header)
    lines.append("-" * len(header))
    for n in USER_COUNTS_TO_TEST:
        cells = [f"{summary_json[str(n)][m]['net_qoe']['mean']:+.3f}±{summary_json[str(n)][m]['net_qoe']['std']:.3f}" for m in ALL_METHODS]
        lines.append(f"{n:3d} | " + " | ".join(f"{c:>13s}" for c in cells))

    lines.append("")
    lines.append("=== PAIRED STATS AT N=50 (Net QoE, df=9, NI margin=0.25) ===")
    for pair_key, metrics in paired_all_n[str(FOCAL_USERS)].items():
        nq = metrics["net_qoe"]
        ni_str = f"NI_p={nq['ni_p_value']:.4f} pass95={nq['ni_passed_95ci']}" if "ni_p_value" in nq else ""
        lines.append(
            f"  {pair_key:38s}: diff={nq['mean_diff']:+.3f} "
            f"95%CI=[{nq['ci95_low']:+.3f}, {nq['ci95_high']:+.3f}] "
            f"t={nq['paired_t']:+.2f} p={nq['p_value']:.4g} wins={nq['wins_a_beats_b']}/{len(SEEDS)} {ni_str}"
        )

    report_text = "\n".join(lines)
    run_log_path.write_text(report_text + "\n")
    print("\n" + report_text)
    logger.info(f"Saved summary report to {run_log_path}")


if __name__ == "__main__":
    run_full_experiment()
