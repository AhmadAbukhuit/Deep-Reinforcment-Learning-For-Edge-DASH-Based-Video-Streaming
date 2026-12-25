# Robust and Lightweight Edge-DASH (RL-Edge-DASH)

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-red.svg)](https://pytorch.org/)

Official implementation and reproducibility suite for the paper:  
**"Robust and Lightweight Edge-DASH: A Hybrid Binarized Neural Network PPO Approach for Adaptive Video Streaming"**.

This repository implements a physically grounded 4-tier Heterogeneous Network (HetNet) Edge-DASH simulator and a **4-way iso-architecture precision ablation** comparing:
1. **Centralized FP32** (`400 × 300` hidden widths from Naseh *et al.*, WCNC 2025)
2. **FP32-Matched** (shared per-user `32 → 16 → 128 → 64 → 6`, full FP32)
3. **INT8-Matched** (shared per-user, symmetric 8-bit QAT hidden core)
4. **Proposed Hybrid BNN** (shared per-user, FP32 I/O + 1-bit `{-1, +1}` hidden core via XNOR-Popcount)

All four architectures are trained with unified **on-policy PPO + GAE** (`600` episodes, `4,800` gradient updates), **equally tuned learning rates**, **10 independent seeds** (`1..10`) across **completely separate unseen test topologies**, and evaluated alongside classical/reference baselines (**Always-240p**, **BBA**, **FESTIVE**, and a 1-step **Myopic Oracle**).

---

## Key Results ($N = 50$ Concurrent Users)

### 1. Deployable Actor Efficiency & Measured Native C Latency
*(Horowitz 45 nm CMOS compute-only arithmetic energy; single-threaded C99 `gcc -O3 -march=native` on Intel Core i9-14900HX, bit-exact against PyTorch to `max_abs_diff = 3.73e-9`.)*

| Model | Actor Params | Size (KB) | Energy / Step ($\mu$J) | C Latency ($\mu$s/step) |
| :--- | :---: | :---: | :---: | :---: |
| **Centralized FP32** | `851,000` | `3,324.2` (`1.0×`) | `3.910` (`1.0×`) | `303.0 ± 10.4` (`1.0×`) |
| **FP32-Matched** | `11,350` | `44.3` (`75.0×`) | `2.561` (`1.5×`) | `113.5 ± 1.7` (`2.7×`) |
| **INT8-Matched** | `11,350` (`10,240` 8-bit) | `14.3` (`15.1` C struct) | `0.360` (`10.9×`) | `44.8 ± 3.1` (`6.8×`) |
| **Proposed BNN** | `11,350` (`10,240` 1-bit) | **`5.6`** (**`595.1×`**, `7.9×` vs. FP32-M) | **`0.257`** (**`15.2×`**, `10.0×` vs. FP32-M) | **`19.2 ± 0.4`** (**`15.8×`**, `5.9×` vs. FP32-M, `2.3×` vs. INT8) |

### 2. Unseen-Topology Net QoE (10 Seeds, Mean ± Sample SD `ddof=1`)

| $N$ | Cent. FP32 | FP32-Matched | INT8-Matched | **Proposed BNN** | Always-240p | BBA | FESTIVE | Oracle |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **5** | `+2.14 ± 0.93` | `+2.44 ± 0.38` | `+2.46 ± 0.64` | `+2.36 ± 0.36` | `+0.30 ± 0.00` | `+2.58 ± 0.26` | `+2.39 ± 0.24` | `+2.93 ± 0.36` |
| **10** | `+1.35 ± 0.59` | `+2.23 ± 0.18` | `+2.24 ± 0.15` | **`+2.21 ± 0.16`** | `+0.29 ± 0.01` | `+1.92 ± 0.08` | `+1.99 ± 0.10` | `+2.50 ± 0.08` |
| **15** | `+1.22 ± 0.82` | `+2.21 ± 0.29` | `+2.22 ± 0.25` | **`+2.15 ± 0.32`** | `+0.30 ± 0.00` | `+1.81 ± 0.13` | `+1.91 ± 0.21` | `+2.33 ± 0.15` |
| **25** | `+0.99 ± 0.75` | `+2.05 ± 0.37` | `+2.14 ± 0.32` | **`+1.97 ± 0.34`** | `+0.30 ± 0.00` | `+1.72 ± 0.13` | `+1.77 ± 0.28` | `+2.24 ± 0.14` |
| **50** | `+0.48 ± 0.53` | `+1.43 ± 0.33` | **`+1.79 ± 0.24`** | **`+1.54 ± 0.09`** | `+0.30 ± 0.00` | `+1.52 ± 0.13` | `+1.23 ± 0.25` | `+1.83 ± 0.10` |

### 3. Pre-Specified Paired Tests at $N = 50$ (`df=9`, $\Delta_{\mathrm{NI}} = 0.25$)
* **BNN vs. FP32-Matched:** `+0.108`, 95% CI `[-0.093, +0.310]`, $p = 0.255$, **`p_NI = 0.0015` (PASS)**, `3.8×` tighter cross-seed SD.
* **BNN vs. Centralized FP32:** `+1.057`, 95% CI `[+0.714, +1.400]`, **$p = 6.5 \times 10^{-5}$** (`10/10` wins).
* **BNN vs. FESTIVE:** `+0.305`, 95% CI `[+0.086, +0.524]`, **$p = 0.0118$** (`8/10` wins).
* **BNN vs. BBA:** `+0.013`, 95% CI `[-0.105, +0.132]`, $p = 0.802$, **`p_NI = 0.0004` (PASS)**; cuts Cloud offloading by **37.8%** (`10.2%` vs. `16.4%`, $p=1.9\times10^{-8}$) and switch rate by **8.0×** (`0.040` vs. `0.318`).
* **BNN vs. INT8-Matched:** `−0.248`, 95% CI `[-0.390, -0.107]`, **$p = 0.0032$** (`0/10` wins; `p_NI = 0.490`, **FAIL**), exposing a clear **INT8 vs. 1-bit Pareto frontier**.

---

## Reproducing Everything

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. (Optional) Regenerate aligned synthetic dataset
python scripts/generate_dataset.py

# 3. Phase 1 Gate 1 sanity check (verifies Oracle > BBA/FESTIVE > Always-240p > Random)
python scripts/sanity_check_phase1.py

# 4. Phase 2 equal LR tuning & Gate 2 verification
python scripts/tune_and_verify_phase2.py

# 5. Phase 3 full 10-seed unseen-map sweep + paired stats + publication figures
python main.py

# 6. Phase 4 native C99 bit-packed latency microbenchmark (x86-64 or ARM/Raspberry Pi)
python benchmarks/run_benchmark.py

# 7. Compile paper PDF
cd docs && pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```

---

## Repository Structure

```text
├── benchmarks/
│   ├── bench_edge_latency.c   # Portable C99 FP32 / INT8 / bit-packed 1-bit BNN kernels
│   └── run_benchmark.py       # Compiles, verifies PyTorch equivalence, records latency JSON
├── config/
│   └── default_params.yaml    # Physical HetNet, OFDMA, caching, transcoding & PPO params
├── docs/
│   ├── main.tex / main.pdf    # 6-page IEEE conference manuscript
│   ├── references.bib         # Verified BibTeX bibliography (incl. ISO/IEC 23009-1:2026)
│   └── figures/               # Publication-ready figures synced from outputs/figures/
├── outputs/
│   ├── figures/               # JSON summaries, paired stats, metadata, and generated PNGs
│   └── logs/                  # Run logs including phase3_final_10seed.log
├── scripts/
│   ├── generate_dataset.py    # Fixed dataset generator aligned with simulator
│   ├── sanity_check_phase1.py # Gate 1 simulator sanity check
│   └── tune_and_verify_phase2.py # Equal LR grid search & Gate 2 validation
├── src/
│   ├── agents.py              # Unified on-policy PPO + GAE trainer
│   ├── classical_baselines.py # Always-240p, Random, BBA, FESTIVE, Myopic Oracle
│   ├── models.py              # 4-way iso-architecture models + efficiency calculator
│   ├── simulation_env.py      # Per-user OFDMA Shannon, Zipf cache, transcode, Cloud BH
│   ├── stats_utils.py         # Exact Student-t paired tests, 95% CI, non-inferiority
│   └── utils.py               # BinarizedLinear (1-bit STE) & QuantizedLinearINT8 (8-bit STE)
├── visualization/             # Architecture diagram and matplotlib plotters
└── main.py                    # End-to-end 10-seed unseen-map sweep
```
