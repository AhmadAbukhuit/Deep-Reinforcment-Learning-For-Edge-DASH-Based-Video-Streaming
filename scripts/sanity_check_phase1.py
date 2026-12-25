"""
Phase 1 Gate 1 Sanity Check:
Verifies that the rebuilt HetNet OFDMA + Zipf caching + MEC transcoding +
Cloud backhaul simulator is physically realistic, non-trivial, and passes all
sanity assertions BEFORE any DRL training is launched.
"""
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.classical_baselines import (
    always_240p_action,
    bba_action,
    evaluate_policy,
    festive_action,
    make_random_policy,
    oracle_action,
)
from src.simulation_env import (
    NetworkEnvironment,
    generate_hetnet_scenario,
    load_default_net_cfg,
    save_trace_csv,
)

USER_COUNTS = [5, 10, 15, 25, 50]
SEEDS = [1001, 1002, 1003, 1004, 1005]
SIM_STEPS = 100
EVAL_EPISODES = 5


def verify_csv_multi_column_loader():
    """Ensures NetworkEnvironment loads ALL user columns from CSV (no row[0] bug)."""
    sc = generate_hetnet_scenario(num_users=10, trace_len=50, seed=777)
    tmp_csv = Path("data/traces/_tmp_phase1_verify.csv")
    try:
        save_trace_csv(sc["rates_bps"], tmp_csv)
        ne = NetworkEnvironment(str(tmp_csv))
        assert ne.trace_matrix.shape == (50, 10), f"Unexpected shape {ne.trace_matrix.shape}"
        row_rates = ne.get_throughput(num_users=10)
        assert row_rates.shape == (10,) and np.std(row_rates) > 0.0, "User rates must differ across users!"
        print(
            f"[CSV Check] PASS: shape={ne.trace_matrix.shape}, "
            f"per-user step-0 mean={row_rates.mean()/1e6:.2f} Mbps, std={row_rates.std()/1e6:.2f} Mbps"
        )
    finally:
        if tmp_csv.exists():
            tmp_csv.unlink()


def main():
    net_cfg = load_default_net_cfg()
    print(
        f"Config: MBS={net_cfg['mbs_bw_mhz']} MHz ({net_cfg['mbs_tx_dbm']} dBm), "
        f"SBS={net_cfg['num_sbs']}x{net_cfg['sbs_bw_mhz']} MHz ({net_cfg['sbs_tx_dbm']} dBm), "
        f"MEC={net_cfg['mec_cpu_ghz']} GHz, Cloud={net_cfg['cloud_backhaul_mbps']} Mbps "
        f"(RTT {net_cfg['cloud_rtt_sec']*1000:.0f} ms)"
    )
    verify_csv_multi_column_loader()

    results = {}
    all_checks = []

    for n_users in USER_COUNTS:
        policy_rows = {k: [] for k in ("Always-240p", "Random", "BBA", "FESTIVE", "Oracle")}
        link_stds = []
        sbs_fracs = []

        for seed in SEEDS:
            sc = generate_hetnet_scenario(num_users=n_users, trace_len=2000, seed=seed * 100 + n_users)
            # Check per-user heterogeneity & SBS attachment
            link_stds.append(float(np.mean(np.std(sc["rates_bps"], axis=1)) / 1000.0))
            sbs_fracs.append(float(np.mean(sc["attached_to_sbs"]) * 100.0))

            max_start = max(1, sc["rates_bps"].shape[0] - SIM_STEPS)
            start_indices = [int(i * max_start / EVAL_EPISODES) for i in range(EVAL_EPISODES)]

            policies = {
                "Always-240p": always_240p_action,
                "Random": make_random_policy(seed=seed + n_users),
                "BBA": bba_action,
                "FESTIVE": festive_action,
                "Oracle": oracle_action,
            }
            for pname, pfn in policies.items():
                row = evaluate_policy(
                    pfn, sc, num_users=n_users, sim_steps=SIM_STEPS,
                    eval_episodes=EVAL_EPISODES, start_indices=start_indices
                )
                policy_rows[pname].append(row)

        summary_n = {
            "avg_per_user_link_std_kbps": float(np.mean(link_stds)),
            "sbs_attach_pct": float(np.mean(sbs_fracs)),
            "policies": {},
        }
        metric_keys = list(policy_rows["BBA"][0].keys())
        for pname, rows in policy_rows.items():
            stats = {}
            for k in metric_keys:
                arr = np.asarray([r[k] for r in rows], dtype=np.float64)
                stats[k] = float(np.mean(arr))
                stats[f"{k}_std"] = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
            summary_n["policies"][pname] = stats
        results[str(n_users)] = summary_n

        # Print clean summary table for this N
        p = summary_n["policies"]
        avg_link = p["BBA"]["avg_link_rate_kbps"]
        print(
            f"\n=== N={n_users:2d} | Mean Link={avg_link:6.0f} kbps "
            f"(per-user std={summary_n['avg_per_user_link_std_kbps']:.0f} kbps) | "
            f"SBS Attach={summary_n['sbs_attach_pct']:.1f}% ==="
        )
        print(
            f"{'Policy':12s} | {'Net QoE':>14s} | {'Rebuf(s)':>8s} | {'BR(kbps)':>8s} | "
            f"{'SwRate':>6s} | {'RMSE':>6s} | {'E / MC / MT / C (%)':>22s} | {'Tr/Cl(ms)':>11s}"
        )
        print("-" * 112)
        for pname in ("Always-240p", "Random", "BBA", "FESTIVE", "Oracle"):
            s = p[pname]
            print(
                f"{pname:12s} | {s['net_qoe']:+7.3f}±{s['net_qoe_std']:5.3f} | "
                f"{s['rebuf']:8.1f} | {s['avg_bitrate_kbps']:8.0f} | "
                f"{s['switch_rate']:6.3f} | {s['bitrate_rmse_kbps']:6.0f} | "
                f"{s['edge_pct']:4.1f}/{s['mec_cache_pct']:4.1f}/{s['mec_transcode_pct']:4.1f}/{s['cloud_pct']:4.1f} | "
                f"{s['avg_transcode_delay_ms']:4.1f}/{s['avg_cloud_delay_ms']:5.1f}"
            )

        # Gate 1 assertions
        checks = {
            f"N={n_users}: link_std > 0": summary_n["avg_per_user_link_std_kbps"] > 0.0,
            f"N={n_users}: Oracle > BBA": p["Oracle"]["net_qoe"] > p["BBA"]["net_qoe"],
            f"N={n_users}: Oracle > FESTIVE": p["Oracle"]["net_qoe"] > p["FESTIVE"]["net_qoe"],
            f"N={n_users}: BBA > Random": p["BBA"]["net_qoe"] > p["Random"]["net_qoe"],
            f"N={n_users}: FESTIVE > Random": p["FESTIVE"]["net_qoe"] > p["Random"]["net_qoe"],
        }
        if n_users <= 25:
            checks[f"N={n_users}: BBA > Always-240p"] = p["BBA"]["net_qoe"] > p["Always-240p"]["net_qoe"]
            checks[f"N={n_users}: FESTIVE > Always-240p"] = p["FESTIVE"]["net_qoe"] > p["Always-240p"]["net_qoe"]
        else:
            checks[f"N={n_users}: BBA > Always-240p (info)"] = p["BBA"]["net_qoe"] > p["Always-240p"]["net_qoe"]
            checks[f"N={n_users}: FESTIVE > Always-240p (info)"] = p["FESTIVE"]["net_qoe"] > p["Always-240p"]["net_qoe"]

        for label, ok in checks.items():
            all_checks.append((label, ok))

    # Check all 4 tiers activate across N=50 BBA/Random
    p50 = results["50"]["policies"]
    all_tiers_active = (
        p50["BBA"]["edge_pct"] > 0
        and p50["BBA"]["mec_cache_pct"] > 0
        and p50["BBA"]["mec_transcode_pct"] > 0
        and p50["BBA"]["cloud_pct"] > 0
    )
    nonzero_delays = (
        p50["BBA"]["avg_transcode_delay_ms"] > 0
        and p50["BBA"]["avg_cloud_delay_ms"] > 0
    )
    all_checks.append(("N=50 BBA: all 4 delivery tiers active", all_tiers_active))
    all_checks.append(("N=50 BBA: non-zero transcode & cloud delays", nonzero_delays))

    print("\n=== GATE 1 CHECKS ===")
    hard_fail = False
    for label, ok in all_checks:
        status = "PASS" if ok else ("WARN" if "(info)" in label else "FAIL")
        print(f"  [{status}] {label}")
        if status == "FAIL":
            hard_fail = True

    out_path = Path("outputs/figures/phase1_gate1_sanity.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(
            {
                "config": net_cfg,
                "user_counts": USER_COUNTS,
                "seeds": SEEDS,
                "results": results,
                "checks": {k: bool(v) for k, v in all_checks},
            },
            f,
            indent=2,
        )
    print(f"\nSaved Gate 1 results to {out_path}")
    if hard_fail:
        sys.exit(1)


if __name__ == "__main__":
    main()
