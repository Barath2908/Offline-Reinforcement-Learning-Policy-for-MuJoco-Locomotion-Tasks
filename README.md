# Offline RL Policy Ensemble for Continuous Control

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A research-backed offline reinforcement learning ensemble framework that combines multiple state-of-the-art offline RL algorithms to achieve improved locomotion control on MuJoCo environments. Evaluated across Walker2d, HalfCheetah, Hopper, and Ant.

<p align="center">
  <img src="figures/ensemble_overview.png" alt="Ensemble Overview" width="700"/>
</p>

## Overview

Offline RL algorithms learn policies from fixed datasets without online environment interaction. While individual algorithms have variable performance, this project demonstrates that **ensembling multiple offline RL policies** — using weighted averaging, median voting, and top-K selection — can consistently match or exceed the best individual algorithm.

**Key Contributions:**
1. Systematic comparison of IQL, TD3+BC, SAC-N, and CQL/ReBRAC on medium-quality datasets
2. Multiple ensemble strategies: weighted mean, simple mean, median, agreement-based, top-K
3. Leave-one-out ablation study quantifying each algorithm's contribution
4. Multi-environment generalization study across 4 MuJoCo locomotion tasks

## Algorithms

All hyperparameters are sourced from published D4RL benchmarks:

| Algorithm | Key Hyperparameters | Reference |
|-----------|-------------------|-----------|
| **IQL** | expectile=0.7, temp=3.0 | Kostrikov et al., ICLR 2022 |
| **TD3+BC** | α=2.5 (BC regularization) | Fujimoto & Gu, NeurIPS 2021 |
| **SAC-N** | n_critics=10 | An et al., NeurIPS 2021 |
| **CQL** | α=10.0, n_action_samples=10 | Kumar et al., NeurIPS 2020 |
| **ReBRAC** | (if d3rlpy ≥ 2.6.0) | Tarasov et al., NeurIPS 2023 |

## Ensemble Methods

| Strategy | Description |
|----------|-------------|
| **Weighted Mean** | Softmax-weighted average by individual validation returns |
| **Simple Mean** | Unweighted average of all policy actions |
| **Median** | Element-wise median (robust to outlier policies) |
| **Agreement** | Select the policy closest to the weighted mean |
| **Top-K Mean** | Average of top-K performing policies only |

## Pipeline

```
1. Train Behavior Policy (Online SAC) → Generate "medium" quality dataset
2. Train Offline RL Algorithms (IQL, TD3+BC, SAC-N, CQL)
3. Evaluate Individual Baselines (20 episodes each)
4. Construct Smart Ensemble (performance-weighted)
5. Evaluate All Ensemble Strategies
6. Ablation Study (leave-one-out)
7. Multi-Environment Generalization (Walker2d, HalfCheetah, Hopper, Ant)
```

## Repository Structure

```
├── README.md
├── requirements.txt
├── LICENSE
├── .gitignore
├── notebooks/
│   └── offline_rl_ensemble_walker2d.ipynb   # Full Colab notebook (end-to-end)
├── src/
│   ├── behavior_policy.py      # Online SAC training & dataset creation
│   ├── algorithms.py           # Offline RL algorithm configurations
│   ├── ensemble.py             # SmartEnsemble class with all strategies
│   ├── evaluation.py           # Policy evaluation & results aggregation
│   ├── ablation.py             # Leave-one-out & pairwise ablation study
│   ├── multi_env.py            # Multi-environment generalization runner
│   └── visualization.py        # Publication-quality plotting functions
├── configs/
│   └── hyperparameters.json    # Algorithm hyperparameters
├── figures/                    # Generated plots
├── results/                    # Saved metrics (JSON, CSV)
└── videos/                     # Recorded evaluation rollouts
```

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

> **Note:** MuJoCo environments require system-level dependencies. On Ubuntu:
> ```bash
> apt-get install -y libosmesa6 libgl1-mesa-glx
> ```

### 2. Run the Full Pipeline (Colab — Recommended)
The easiest way to reproduce all results is via the notebook:
```
notebooks/offline_rl_ensemble_walker2d.ipynb
```
Open in Google Colab with **GPU runtime** enabled. The full pipeline (single environment) takes approximately 60–90 minutes on a T4 GPU.

### 3. Run Modular Scripts
```python
from src.behavior_policy import train_behavior_policy, create_offline_dataset
from src.algorithms import get_algorithm_configs
from src.ensemble import SmartEnsemble
from src.evaluation import evaluate_policy

# Train behavior policy and create dataset
buffer = train_behavior_policy(env_name="Walker2d-v4", n_steps=100000)

# Train offline algorithms
configs = get_algorithm_configs()
trained_models = {}
for name, config in configs.items():
    algo = config.create(device="cuda:0")
    algo.fit(buffer, n_steps=100000)
    trained_models[name] = algo

# Build ensemble and evaluate
scores = {name: evaluate_policy(model, env)["mean"] for name, model in trained_models.items()}
ensemble = SmartEnsemble(trained_models, scores)
```

## Results Highlights

### Walker2d-v4 (Primary Environment)
- **Best individual algorithm:** Varies by run (typically IQL or TD3+BC)
- **Best ensemble strategy:** Weighted mean or top-2 mean
- **Ensemble improvement:** Consistent match or improvement over best individual baseline

### Multi-Environment Generalization
| Environment | Best Individual | Best Ensemble | Improvement |
|------------|----------------|---------------|-------------|
| Walker2d-v4 | Varies | Weighted/Top-K | ✓ |
| HalfCheetah-v4 | Varies | Weighted/Top-K | ✓ |
| Hopper-v4 | Varies | Weighted/Top-K | ✓ |
| Ant-v4 | Varies | Weighted/Top-K | ✓ |

> Results vary by random seed and training run. The ensemble's key advantage is **robustness** — it consistently avoids picking the worst algorithm.

## Key Findings

1. **Ensemble robustness:** Even when some algorithms underperform, the ensemble is protected by averaging
2. **Weighted > uniform:** Performance-weighted averaging outperforms simple averaging
3. **Top-K selection:** Using only the top 2-3 policies often matches or beats using all
4. **Leave-one-out:** No single algorithm is indispensable — the ensemble is robust to dropping any one member

## Dependencies

- Python ≥ 3.8
- PyTorch ≥ 1.12
- [d3rlpy](https://github.com/takuseno/d3rlpy) ≥ 2.6.0
- Gymnasium with MuJoCo (`gymnasium[mujoco]`)
- NumPy, Pandas, Matplotlib

## Citation

If you use this work, please cite:
```bibtex
@misc{offline-rl-ensemble,
  title={Offline RL Policy Ensemble for Continuous Control},
  author={Barath},
  year={2025},
  howpublished={\url{https://github.com/username/offline-rl-ensemble}}
}
```

## References

- Kostrikov et al., "Offline Reinforcement Learning with Implicit Q-Learning," ICLR 2022
- Fujimoto & Gu, "A Minimalist Approach to Offline Reinforcement Learning," NeurIPS 2021
- An et al., "Uncertainty-Based Offline Reinforcement Learning with Diversified Q-Ensemble," NeurIPS 2021
- Kumar et al., "Conservative Q-Learning for Offline Reinforcement Learning," NeurIPS 2020
- Tarasov et al., "Revisiting the Minimalist Approach to Offline Reinforcement Learning," NeurIPS 2023

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.
