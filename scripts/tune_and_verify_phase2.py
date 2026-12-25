"""
Phase 2: Fair Equal Learning-Rate Tuning & Gate 2 Verification
  Part A: Identical LR grid [1e-4, 3e-4, 5e-4, 1e-3] across all 4 models
          (Centralized FP32, FP32-Matched, INT8-Matched, Proposed BNN)
          at N=25 and N=50 (400 episodes, 3,200 PPO gradient updates each).
  Part B: Gate 2 validation across ALL N in {5, 10, 15, 25, 50} (2 fresh seeds,
          600 episodes = 4,800 PPO gradient updates) vs. Always-240p, BBA, FESTIVE, Oracle.
"""
import json
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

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
from src.models import calculate_model_efficiency
from src.simulation_env import (
    MultiUserVideoEnvironment,
    NetworkEnvironment,
    generate_hetnet_scenario,
)

MODEL_NAMES = ["Centralized FP32", "FP32-Matched", "INT8-Matched", "Proposed BNN"]
LR_GRID = [1e-4, 3e-4, 5e-4, 1e-3]
SIM_STEPS = 100
EVAL_EPISODES = 5
PPO_EPOCHS = 4
MINIBATCHES = 2


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_agent(model_name, state_dim, action_dim, num_users, lr):
    kwargs = dict(
        learning_rate=lr,
        gamma=0.99,
        gae_lambda=0.95,
        clip_eps=0.2,
        ppo_epochs=PPO_EPOCHS,
        minibatches=MINIBATCHES,
        entropy_coef_start=0.03,
        entropy_coef_end=0.002,
        value_coef=0.5,
        max_grad_norm=0.5,
        reward_scale=0.2,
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
    raise ValueError(f"Unknown model: {model_name}")


def train_and_eval_job(args):
    model_name, lr, num_users, num_episodes, train_seed, test_seed, model_seed = args
    torch.set_num_threads(1)
    set_seed(model_seed)

    train_sc = generate_hetnet_scenario(num_users=num_users, trace_len=2000, seed=train_seed)
    test_sc = generate_hetnet_scenario(num_users=num_users, trace_len=2000, seed=test_seed)

    train_net = NetworkEnvironment(train_sc)
    train_env = MultiUserVideoEnvironment(train_net, num_users)
    agent = make_agent(model_name, train_env.state_dim, train_env.action_dim_per_user, num_users, lr)

    max_start_train = max(1, train_net.trace_len - SIM_STEPS)
    train_history = []
    for ep in range(num_episodes):
        start_idx = random.randint(0, max_start_train)
        state = train_env.reset(start_index=start_idx)
        ep_qoe = 0.0
        for step in range(SIM_STEPS):
            actions = agent.get_action(state, deterministic=False)
            next_state, _, done, info = train_env.step(actions)
            agent.store_reward(info["user_rewards"])
            ep_qoe += info["total_net_qoe"]
            state = next_state
            if step == SIM_STEPS - 1 or done:
                progress = ep / max(1, num_episodes - 1)
                agent.learn(next_state, done=True, progress=progress)
        train_history.append(ep_qoe / SIM_STEPS)

    # Evaluate deterministically on completely unseen test topology & trace
    max_start_test = max(1, test_sc["rates_bps"].shape[0] - SIM_STEPS)
    start_indices = [int(i * max_start_test / EVAL_EPISODES) for i in range(EVAL_EPISODES)]

    def _policy(env):
        return agent.get_action(env.get_global_state(), deterministic=True)

    eval_metrics = evaluate_policy(
        _policy, test_sc, num_users=num_users, sim_steps=SIM_STEPS,
        eval_episodes=EVAL_EPISODES, start_indices=start_indices,
    )

    tail = min(100, num_episodes // 4)
    final_train = float(np.mean(train_history[-tail:]))
    penult_train = float(np.mean(train_history[-2 * tail:-tail])) if len(train_history) >= 2 * tail else final_train

    return {
        "model": model_name,
        "lr": lr,
        "num_users": num_users,
        "train_seed": train_seed,
        "test_seed": test_seed,
        "model_seed": model_seed,
        "updates": agent.total_updates,
        "final_train_qoe": final_train,
        "penult_train_qoe": penult_train,
        "flatness_delta": final_train - penult_train,
        "eval": eval_metrics,
    }


def eval_classical_job(args):
    num_users, test_seed = args
    test_sc = generate_hetnet_scenario(num_users=num_users, trace_len=2000, seed=test_seed)
    max_start_test = max(1, test_sc["rates_bps"].shape[0] - SIM_STEPS)
    start_indices = [int(i * max_start_test / EVAL_EPISODES) for i in range(EVAL_EPISODES)]
    out = {}
    for pname, fn in (
        ("Always-240p", always_240p_action),
        ("BBA", bba_action),
        ("FESTIVE", festive_action),
        ("Oracle", oracle_action),
    ):
        out[pname] = evaluate_policy(
            fn, test_sc, num_users=num_users, sim_steps=SIM_STEPS,
            eval_episodes=EVAL_EPISODES, start_indices=start_indices,
        )
    return num_users, test_seed, out


def main():
    t0 = time.time()
    max_workers = min(20, max(4, (os.cpu_count() or 8) - 4))
    print(f"Running Phase 2 on {max_workers} parallel CPU workers...")

    # 0. Print 4-way Actor Efficiency Ablation at N=50
    eff = calculate_model_efficiency(50 * 32, 6, 50)
    print("\n=== 4-WAY ACTOR EFFICIENCY ABLATION (N=50, Horowitz 45nm CMOS Compute-Only) ===")
    ref_mem = eff["Centralized FP32"]["memory_kb"]
    ref_eng = eff["Centralized FP32"]["energy_uj"]
    for name in MODEL_NAMES:
        e = eff[name]
        print(
            f"  {name:17s} | params={e['params']:7d} | size={e['memory_kb']:7.2f} KB ({ref_mem/e['memory_kb']:5.1f}x) | "
            f"energy={e['energy_uj']:.3f} uJ/step ({ref_eng/e['energy_uj']:5.2f}x) | {e['precision']}"
        )

    # ==========================================
    # PART A: Equal LR Grid Search (N=25, N=50)
    # ==========================================
    tune_episodes = 400
    tune_jobs = []
    for m_idx, m_name in enumerate(MODEL_NAMES):
        for lr in LR_GRID:
            tune_jobs.append((m_name, lr, 25, tune_episodes, 2001, 2101, 3000 + m_idx))
            tune_jobs.append((m_name, lr, 50, tune_episodes, 2002, 2102, 3000 + m_idx))

    print(f"\n=== PART A: Equal LR Tuning ({len(tune_jobs)} jobs, {tune_episodes} eps = {tune_episodes*PPO_EPOCHS*MINIBATCHES} updates each) ===")
    t_a = time.time()
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        tune_results = list(ex.map(train_and_eval_job, tune_jobs))
    print(f"Part A completed in {time.time() - t_a:.1f}s.")

    best_lrs = {}
    lr_table = {}
    for m_name in MODEL_NAMES:
        lr_table[m_name] = {}
        best_score = -1e9
        best_lr = LR_GRID[1]
        for lr in LR_GRID:
            rows = [r for r in tune_results if r["model"] == m_name and r["lr"] == lr]
            q25 = [r["eval"]["net_qoe"] for r in rows if r["num_users"] == 25][0]
            q50 = [r["eval"]["net_qoe"] for r in rows if r["num_users"] == 50][0]
            avg = 0.5 * (q25 + q50)
            lr_table[m_name][str(lr)] = {"n25_qoe": q25, "n50_qoe": q50, "avg_qoe": avg}
            if avg > best_score:
                best_score = avg
                best_lr = lr
        best_lrs[m_name] = best_lr

    print(f"\n{'Model':17s} | {'1e-4':>14s} | {'3e-4':>14s} | {'5e-4':>14s} | {'1e-3':>14s} | {'Selected':>8s}")
    print("-" * 96)
    for m_name in MODEL_NAMES:
        cells = []
        for lr in LR_GRID:
            d = lr_table[m_name][str(lr)]
            cells.append(f"{d['avg_qoe']:+.3f}({d['n50_qoe']:+.2f})")
        print(f"{m_name:17s} | {cells[0]:>14s} | {cells[1]:>14s} | {cells[2]:>14s} | {cells[3]:>14s} | {best_lrs[m_name]:.0e}")

    Path("outputs/figures").mkdir(parents=True, exist_ok=True)
    with open("outputs/figures/phase2_lr_tuning.json", "w") as f:
        json.dump({"lr_grid": LR_GRID, "episodes": tune_episodes, "table": lr_table, "best_lrs": best_lrs}, f, indent=2)

    # ==========================================
    # PART B: Gate 2 Validation Across All N
    # ==========================================
    val_episodes = 600
    val_seeds = [2010, 2011]
    user_counts = [5, 10, 15, 25, 50]

    val_jobs = []
    cls_jobs = []
    for n_users in user_counts:
        for s in val_seeds:
            train_seed = s * 100 + n_users
            test_seed = (s + 500) * 100 + n_users
            cls_jobs.append((n_users, test_seed))
            for m_idx, m_name in enumerate(MODEL_NAMES):
                val_jobs.append((m_name, best_lrs[m_name], n_users, val_episodes, train_seed, test_seed, s * 10 + m_idx))

    print(f"\n=== PART B: Gate 2 Verification ({len(val_jobs)} jobs, {val_episodes} eps = {val_episodes*PPO_EPOCHS*MINIBATCHES} updates each) ===")
    t_b = time.time()
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        cls_out = list(ex.map(eval_classical_job, cls_jobs))
        val_results = list(ex.map(train_and_eval_job, val_jobs))
    print(f"Part B completed in {time.time() - t_b:.1f}s.")

    summary = {}
    print(
        f"\n{'N':>3s} | {'Always240':>9s} | {'BBA':>7s} | {'FESTIVE':>7s} | "
        f"{'CentFP32':>8s} | {'FP32-M':>8s} | {'INT8-M':>8s} | {'PropBNN':>8s} | "
        f"{'Oracle':>7s} | {'BNN-FP32':>8s} | {'BNN-INT8':>8s}"
    )
    print("-" * 116)

    for n_users in user_counts:
        summary[str(n_users)] = {"classical": {}, "drl": {}}
        cls_rows = [d for (u, _, d) in cls_out if u == n_users]
        for pname in ("Always-240p", "BBA", "FESTIVE", "Oracle"):
            qvals = [r[pname]["net_qoe"] for r in cls_rows]
            summary[str(n_users)]["classical"][pname] = {
                "net_qoe": float(np.mean(qvals)),
                "rebuf": float(np.mean([r[pname]["rebuf"] for r in cls_rows])),
                "cloud_pct": float(np.mean([r[pname]["cloud_pct"] for r in cls_rows])),
            }

        for m_name in MODEL_NAMES:
            mrows = [r for r in val_results if r["num_users"] == n_users and r["model"] == m_name]
            summary[str(n_users)]["drl"][m_name] = {
                "lr": best_lrs[m_name],
                "net_qoe": float(np.mean([r["eval"]["net_qoe"] for r in mrows])),
                "net_qoe_std": float(np.std([r["eval"]["net_qoe"] for r in mrows], ddof=1)),
                "rebuf": float(np.mean([r["eval"]["rebuf"] for r in mrows])),
                "avg_bitrate_kbps": float(np.mean([r["eval"]["avg_bitrate_kbps"] for r in mrows])),
                "switch_rate": float(np.mean([r["eval"]["switch_rate"] for r in mrows])),
                "cloud_pct": float(np.mean([r["eval"]["cloud_pct"] for r in mrows])),
                "final_train_qoe": float(np.mean([r["final_train_qoe"] for r in mrows])),
                "flatness_delta": float(np.mean([r["flatness_delta"] for r in mrows])),
                "updates": mrows[0]["updates"],
            }

        c = summary[str(n_users)]["classical"]
        d = summary[str(n_users)]["drl"]
        bnn_fp = d["Proposed BNN"]["net_qoe"] - d["FP32-Matched"]["net_qoe"]
        bnn_i8 = d["Proposed BNN"]["net_qoe"] - d["INT8-Matched"]["net_qoe"]
        print(
            f"{n_users:3d} | {c['Always-240p']['net_qoe']:+9.3f} | {c['BBA']['net_qoe']:+7.3f} | {c['FESTIVE']['net_qoe']:+7.3f} | "
            f"{d['Centralized FP32']['net_qoe']:+8.3f} | {d['FP32-Matched']['net_qoe']:+8.3f} | "
            f"{d['INT8-Matched']['net_qoe']:+8.3f} | {d['Proposed BNN']['net_qoe']:+8.3f} | "
            f"{c['Oracle']['net_qoe']:+7.3f} | {bnn_fp:+8.3f} | {bnn_i8:+8.3f}"
        )

    print("\n=== CONVERGENCE FLATNESS (mean ep[500..599] - ep[400..499]) ===")
    for n_users in user_counts:
        d = summary[str(n_users)]["drl"]
        line = f"  N={n_users:2d}: " + " | ".join(
            f"{m}={d[m]['flatness_delta']:+.3f} (final {d[m]['final_train_qoe']:+.3f})"
            for m in MODEL_NAMES
        )
        print(line)

    with open("outputs/figures/phase2_gate2_verify.json", "w") as f:
        json.dump(
            {
                "best_lrs": best_lrs,
                "val_episodes": val_episodes,
                "val_seeds": val_seeds,
                "ppo_epochs": PPO_EPOCHS,
                "minibatches": MINIBATCHES,
                "efficiency_n50": eff,
                "summary": summary,
            },
            f,
            indent=2,
        )

    print(f"\nTotal Phase 2 runtime: {time.time() - t0:.1f}s")
    print("Saved outputs/figures/phase2_lr_tuning.json and outputs/figures/phase2_gate2_verify.json")


if __name__ == "__main__":
    main()
