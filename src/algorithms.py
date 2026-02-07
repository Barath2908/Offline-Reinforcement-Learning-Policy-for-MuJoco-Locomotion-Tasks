"""
Offline RL Algorithm Configurations

Research-backed hyperparameter settings from D4RL benchmarks
for IQL, TD3+BC, SAC-N, CQL, and ReBRAC.
"""

import d3rlpy


def get_algorithm_configs(n_steps: int = 100_000,
                          n_steps_per_epoch: int = 10_000):
    """Return a dict of algorithm name → d3rlpy Config objects.

    Hyperparameters are sourced from published D4RL benchmark results:
      - IQL: Kostrikov et al., ICLR 2022
      - TD3+BC: Fujimoto & Gu, NeurIPS 2021
      - SAC-N: An et al., NeurIPS 2021
      - CQL: Kumar et al., NeurIPS 2020
      - ReBRAC: Tarasov et al., NeurIPS 2023

    Args:
        n_steps: Total training steps (for reference).
        n_steps_per_epoch: Steps per epoch (for reference).

    Returns:
        Dict of {algorithm_name: config_object}.
    """
    configs = {}

    # IQL — Implicit Q-Learning (ICLR 2022)
    # Walker2d-optimized: expectile=0.7 (lower than AntMaze's 0.9), temp=3.0
    configs["iql"] = d3rlpy.algos.IQLConfig(
        actor_learning_rate=3e-4,
        critic_learning_rate=3e-4,
        batch_size=256,
        expectile=0.7,
        weight_temp=3.0,
    )

    # TD3+BC — Simple but effective (NeurIPS 2021)
    # Key: alpha=2.5 for BC regularization
    configs["td3_bc"] = d3rlpy.algos.TD3PlusBCConfig(
        actor_learning_rate=3e-4,
        critic_learning_rate=3e-4,
        batch_size=256,
        alpha=2.5,
    )

    # SAC-N — Ensemble SAC (NeurIPS 2021)
    # Key: n_critics=10 for uncertainty estimation
    configs["sac_n"] = d3rlpy.algos.SACConfig(
        actor_learning_rate=3e-4,
        critic_learning_rate=3e-4,
        batch_size=256,
        n_critics=10,
    )

    # ReBRAC (NeurIPS 2023) or CQL fallback
    has_rebrac = hasattr(d3rlpy.algos, "ReBRACConfig")
    if has_rebrac:
        configs["rebrac"] = d3rlpy.algos.ReBRACConfig(
            actor_learning_rate=3e-4,
            critic_learning_rate=3e-4,
            batch_size=256,
        )
    else:
        configs["cql"] = d3rlpy.algos.CQLConfig(
            actor_learning_rate=1e-4,
            critic_learning_rate=3e-4,
            batch_size=256,
            alpha=10.0,
            n_action_samples=10,
        )

    print(f"Configured algorithms: {list(configs.keys())}")
    return configs


def train_all_algorithms(configs: dict, dataset, device: str = "cuda:0",
                         n_steps: int = 100_000,
                         n_steps_per_epoch: int = 10_000,
                         save_dir: str = "models"):
    """Train all configured offline RL algorithms.

    Args:
        configs: Dict of {name: config} from get_algorithm_configs().
        dataset: d3rlpy ReplayBuffer / dataset.
        device: PyTorch device string.
        n_steps: Training steps per algorithm.
        n_steps_per_epoch: Steps per epoch.
        save_dir: Directory to save trained models.

    Returns:
        Dict of {name: trained_algorithm}.
    """
    import os
    os.makedirs(save_dir, exist_ok=True)

    trained_models = {}
    for name, config in configs.items():
        print(f"\n{'=' * 60}")
        print(f"Training {name.upper()}")
        print(f"{'=' * 60}")

        try:
            algo = config.create(device=device)
            algo.fit(
                dataset,
                n_steps=n_steps,
                n_steps_per_epoch=n_steps_per_epoch,
                experiment_name=f"{name}_walker2d",
                with_timestamp=False,
                show_progress=True,
            )

            model_path = os.path.join(save_dir, f"{name}_model.d3")
            algo.save(model_path)
            trained_models[name] = algo
            print(f"✅ Saved: {model_path}")

        except Exception as e:
            print(f"❌ Error training {name}: {e}")

    print(f"\nTraining complete! Trained: {list(trained_models.keys())}")
    return trained_models
