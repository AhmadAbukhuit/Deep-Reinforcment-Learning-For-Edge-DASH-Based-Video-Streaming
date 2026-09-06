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

## 📂 Project Structure
```bash
.
├── config/             # Experiment configurations (YAML)
├── data/               # Network traces and generated synthetic datasets
├── src/                # Core logic (Agents, Models, Simulation Environment)
├── scripts/            # Executable scripts for data generation
├── visualization/      # Specialized plotting modules
├── outputs/            # Generated results (Logs and Figures)
│   ├── figures/        # Organized by user count and scalability
│   └── logs/           # Runtime execution logs
└── main.py             # Main entry point for training and evaluation
```

## 🚀 Getting Started

### 1. Installation
The simulation is built using Python 3. Install the required dependencies:

```bash
pip install -r requirements.txt
```

### 2. Generate Dataset
Before running the simulation, generate the synthetic video and user topology dataset:
```bash
python scripts/generate_dataset.py
```

### 3. Running the Simulation
Execute the full experimental sweep (training and evaluating agents from 5 to 50 users):

```bash
python main.py
```
This script will:

1.  Load the dataset and topology.
2.  Train both the Baseline DNN and Proposed BNN agents.
3.  Evaluate them under varying network loads.
4.  Generate performance graphs in the `outputs/` directory.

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

* **Eng. Ahmad Abukhuit** - *Network Engineering and Security Department, Jordan University of Science and Technology* - [azabukhuit24@cit.just.edu.jo](mailto:azabukhuit24@cit.just.edu.jo)

## 🤝 Contributing

Contributions, corrections, and additions are welcome! If you have a command or tool explanation that saves time, please open a pull request.

Check out our [Contributing Guidelines](./CONTRIBUTING.md) to get started.

  
## 📜 License

* **This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.**