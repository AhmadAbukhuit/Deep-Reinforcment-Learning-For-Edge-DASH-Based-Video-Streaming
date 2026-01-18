# Robust and Lightweight Edge-DASH: A Binarized Neural Network Approach

This repository contains the official implementation of the paper **"Robust and Lightweight Edge-DASH: A Binarized Neural Network Approach for Adaptive Video Streaming"**.

This project proposes a **Green AI** framework for Multi-access Edge Computing (MEC) that replaces heavy, energy-consuming Deep Neural Networks (DNNs) with highly efficient **Binarized Neural Networks (BNNs)**. By constraining weights and activations to 1-bit precision ($\{-1, +1\}$), this approach achieves massive reductions in memory and energy usage while maintaining robust video streaming performance under high network congestion.

## 📌 Key Features

* **1-bit Binarization:** Replaces 32-bit floating-point arithmetic with bitwise XNOR and Popcount operations, reducing model size by **99.7%**.
* **Green AI Efficiency:** Improves estimated energy efficiency by over **30x** (0.23 $\mu$J vs 7.0 $\mu$J per inference).
* **Robustness Under Load:** Reduces video rebuffering by **~13%** and quality switching by **>90%** compared to state-of-the-art DDPG baselines under high congestion (50 users).
* **Hybrid Architecture:** Uses a specialized hybrid precision topology (Float32 I/O + Binary Hidden Layers) to balance control accuracy with computational efficiency.
* **Stability Enhancements:** Implements **Entropy Regularization** and **Reward Scaling** to stabilize binary training.

## 🏗 System Architecture

The simulation models a 4-Tier Heterogeneous Network (HetNet) environment:
1.  **Tier 1 (User Equipment):** DASH clients utilizing an "aggressive" buffer-based downloading strategy.
2.  **Tier 2 (Radio Access):** Small Base Stations (SBS) overlaid on a Macro cell.
3.  **Tier 3 (MEC Server):** The **BNN Agent** resides here, managing transcoding and caching decisions.
4.  **Tier 4 (Cloud):** Fallback repository for non-cached content.

## 🚀 Getting Started

### Prerequisites
The simulation is built using Python 3. Ensure you have the dependencies installed:

```bash
pip install -r requirements.txt
```

### File Structure

* **`main.py`**: The entry point for the simulation. Handles the training loop, evaluation, and plotting of results.
* **`agent.py`**: Contains the implementations of the **PaperDNNAgent** (Baseline) and **BNNAgent** (Proposed).
* **`simulation_env.py`**: Defines the `NetworkEnvironment` and `MultiUserVideoEnvironment`.
* **`edge_dash_dataset.json`**: Configuration file containing network topology, user distributions, and video metadata.
* **`results_figures/`**: Directory where generated plots (Convergence, Bitrate, Rebuffering) are saved.

### Running the Simulation

To run the full experimental sweep (training and evaluating agents from 5 to 50 users), simply execute:

```bash
python main.py
```
This script will:

1.  Load the dataset and topology.
2.  Train both the Baseline DNN and Proposed BNN agents.
3.  Evaluate them under varying network loads.
4.  Generate performance graphs in the `results_figures/` directory.

## 📊 Performance Highlights

The following results demonstrate the trade-off between raw bitrate and system stability/efficiency. Data is derived from the high-load simulation scenario (**N = 50 concurrent users**).

| Category | Metric | Baseline DNN (Float32) | Proposed BNN (1-bit) | Improvement |
| :--- | :--- | :--- | :--- | :--- |
| **Efficiency** | **Model Size** | ~1500 KB | **~4 KB** | **99.7% Smaller** |
| | **Energy/Inference** | $7.0 \mu J$ | **$0.23 \mu J$** | **30x More Efficient** |
| **Experience** | **Visual Stability** | 0.019 switches/step | **~0.000 switches/step** | **>90% Smoother** |
| | **Rebuffering** | ~134k sec | **~117k sec** | **13% Less Stalling** |
| **Quality** | **Bitrate Error (RMS)** | ~980 Kbps | **~880 Kbps** | **10% More Accurate** |

## 👥 Authors

* **Eng. Ahmad Abukhuit** - *Network Engineering and Security, Jordan University of Science and Technology* - [azabukhuit24@cit.just.edu.jo](mailto:azabukhuit24@cit.just.edu.jo)