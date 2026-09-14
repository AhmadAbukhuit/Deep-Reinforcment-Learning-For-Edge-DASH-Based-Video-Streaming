# Robust and Lightweight Edge-DASH: A Hybrid Binarized Neural Network Approach

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-red.svg)](https://pytorch.org/)

This repository contains the official implementation of the research paper:  
**"Robust and Lightweight Edge-DASH: A Hybrid Binarized Neural Network Approach for Adaptive Video Streaming"**.

This project introduces an edge intelligence framework for Multi-access Edge Computing (MEC) that replaces heavy, power-consuming full-precision Deep Neural Networks (DNNs) with highly efficient **Hybrid Binarized Neural Networks (BNNs)**. By constraining hidden weights and activations to 1-bit precision ($\{-1, +1\}$), floating-point matrix multiplications are replaced with hardware-efficient bitwise XNOR and Popcount primitives. Under severe network congestion ($N = 50$ users), the BNN acts as a physical regularizer against bandwidth overestimation, drastically reducing rebuffering stalls and achieving the highest overall Net Quality of Experience (QoE).

---

## 📌 Key Features & Contributions

* **Hybrid Precision BNN-A2C Architecture:** Pairs full-precision (FP32) continuous input/output interfaces with a 1-bit binarized hidden processing core, maintaining sensitivity to network telemetry while maximizing arithmetic efficiency.
* **Rigorous 3-Way Iso-Architecture Ablation:** Evaluates the **Baseline DNN** ($400 \times 300$), an **FP32-Matched Baseline** ($256 \times 256$), and the **Proposed Hybrid BNN** ($256 \times 256$) to isolate architectural downsizing from 1-bit binarization gains.
* **$98.6\%$ Deployable Memory Reduction:** Compresses edge actor model size from $1,067.0$\,KB down to **$15.3$\,KB** ($69.7\times$ total compression; $21\times$ from binarization alone).
* **$32.2\times$ Hardware Energy Efficiency:** Reduces estimated inference energy from $2.45\,\mu$J to **$0.076\,\mu$J** per inference (based on the standard Horowitz 45nm CMOS energy benchmark).
* **$26.1\%$ Less Playback Freezes under Peak Congestion ($N=50$):** Cuts total rebuffering stalls from $30,417$\,s down to **$22,484$\,s** ($7,933$ seconds of stalls eliminated).
* **Highest Overall Net QoE:** Achieves a Net QoE score of **$-19.08$** at 50 users (outperforming Baseline DNN's **$-25.93$** and FP32-Matched's **$-21.37$**).
* **Elimination of Capacity Overestimation:** Prevents aggressive bandwidth overshoot ($1,280.5$\,kbps vs. $1,732.2$\,kbps), avoiding packet queue buildup and buffer collapse.
* **Algorithmic Stability:** Implements multi-user **Shannon Entropy Regularization** ($\lambda = 0.01$), per-user advantage normalization, and the **Straight-Through Estimator (STE)**.

---

## 🏗 System Architecture

The simulation environment models a 4-Tier Heterogeneous Network (HetNet) for video delivery:

1. **Tier 1 (User Equipment / DASH Clients):** Active Mobile Users (MUs) with buffer-based client state tracking.
2. **Tier 2 (Radio Access Network / Small Cells):** Small Base Stations (SBS) providing localized coverage and caching baseline representations ($\le 750$\,kbps).
3. **Tier 3 (Macro Base Station / MEC Server):** Hosts the centralized **BNN-A2C Agent**, Zipf popularity caching, and transcoding engine.
4. **Tier 4 (Cloud Origin & Backhaul):** Origin repository storing full resolution profiles (including 1080p and 1440p).

---

## 📊 Performance Highlights ($N = 50$ Concurrent Users)

The table below presents the 3-way ablation benchmark under peak network congestion ($N = 50$ users):

| Category | Metric | Baseline DNN \cite{1} (FP32) | FP32-Matched (FP32) | **Proposed Hybrid BNN (1-bit)** | **Net Improvement** |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Edge Efficiency** | **Deployable Model Size** | $1,067.0$\,KB | $320.9$\,KB | **$15.3$\,KB** | **$98.6\%$ Smaller** ($69.7\times$ total compression) |
| | **Est. Energy / Inf (45nm)** | $2.45\,\mu$J | $0.74\,\mu$J | **$0.076\,\mu$J** | **$32.2\times$ More Energy Efficient** |
| **QoE Satisfaction** | **Overall Net QoE Score** | $-25.93$ | $-21.37$ | **$-19.08$** | **Highest Net Satisfaction (+6.85 QoE units)** |
| | **Total Rebuffering Stalls** | $30,417.4$\,s | $25,156.7$\,s | **$22,484.3$\,s** | **$26.1\%$ Less Freezing (7,933s saved)** |
| | **Visual Switching Rate** | $0.0581$\,sw/step | $0.0060$\,sw/step | **$0.0226$\,sw/step** | **$61\%$ Smoother than Baseline DNN** |
| **Bandwidth Bias** | **Capacity Overestimation** | $1,732.2$\,kbps | $1,432.6$\,kbps | **$1,280.5$\,kbps** | **Safest Adaptation (Avoids queue overflow)** |

---

## 📂 Project Structure

```bash
.
├── config/                  # Configuration files
│   └── default_params.yaml  # Simulation hyperparameters, paths, and training steps
├── data/                    # Traces and generated synthetic datasets
│   ├── dataset/             # Network topology & video bitrate ladder
│   └── traces/              # Dynamic fading channel throughput traces
├── src/                     # Core system modules
│   ├── agents.py            # BaseActorCriticAgent, DNNAgent, FP32MatchedAgent, BNNAgent
│   ├── models.py            # DNNActorCritic, FP32MatchedActorCritic, BNNActorCritic, profiling
│   ├── simulation_env.py    # HetNet multi-user environment, QoE decomposition, cache tiers
│   └── utils.py             # Straight-Through Estimator (STE) and BinarizedLinear layer
├── scripts/                 # Utility scripts
│   └── generate_dataset.py  # Generates synthetic topology and video dataset
├── visualization/           # Scientific plotting modules
│   ├── plot_model_efficiency.py      # Memory and 45nm energy ablation figures
│   ├── plot_rms_error.py             # Overestimation vs Underestimation analysis
│   ├── plot_scalability_analysis.py  # Rebuffering, stability, and QoE decomposition
│   ├── plot_scenario_results.py      # Bitrate resolution distribution plots
│   ├── plot_streaming_source.py      # Edge/MEC/Cloud hierarchy retrieval breakdown
│   └── plot_training_convergence.py  # Episodic reward training convergence
├── outputs/                 # Experimental outputs
│   └── figures/             # High-resolution generated figures and experiment_summary.json
├── docs/                    # Research paper source files
│   ├── figures/             # 300 DPI publication figures
│   ├── references.bib       # Complete BibTeX bibliography
│   └── main.tex             # IEEEtran paper manuscript (with revision tracking)
└── main.py                  # Full experiment runner and ablation sweep
```

---

## 🚀 Getting Started

### 1. Installation

Clone the repository and set up a virtual environment:

```bash
git clone https://github.com/AhmadAbukhuit/Deep-Reinforcment-Learning-For-Edge-DASH-Based-Video-Streaming.git
cd Deep-Reinforcment-Learning-For-Edge-DASH-Based-Video-Streaming

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Generate Dataset

Generate the HetNet topology, video representations, and user distribution:

```bash
python scripts/generate_dataset.py
```

### 3. Run the Full Experimental Sweep

Execute the complete multi-user ablation study ($N \in \{5, 10, 15, 25, 50\}$ users across all three models):

```bash
python main.py
```

This will automatically:

1. Benchmark model memory and 45nm CMOS energy efficiency.
2. Train the Baseline DNN, FP32-Matched, and Proposed Hybrid BNN agents.
3. Evaluate models on unseen fading test traces.
4. Export publication-quality figures to both `outputs/figures/` and `docs/figures/`.
5. Save aggregated quantitative metrics to `outputs/figures/experiment_summary.json`.

---

## 👥 Authors

* **Eng. Ahmad Abukhuit** - *Department of Network Engineering and Security, Jordan University of Science and Technology* - [azabukhuit24@cit.just.edu.jo](mailto:azabukhuit24@cit.just.edu.jo)
* **Dr. Moad Mowafi** - *Department of Network Engineering and Security, Jordan University of Science and Technology* - [mowafi@just.edu.jo](mailto:mowafi@just.edu.jo)
* **Dr. Omar Al Jarrah** - *Department of Network Engineering and Security, Jordan University of Science and Technology* - [oyaljarrah1@just.edu.jo](mailto:oyaljarrah1@just.edu.jo)

---

## 📜 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.