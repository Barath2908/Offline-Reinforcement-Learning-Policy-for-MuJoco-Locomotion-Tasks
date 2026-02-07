"""
Multi-Environment Generalization Study

Runs the full offline RL ensemble pipeline across multiple MuJoCo
locomotion environments to test generalization.
"""

import numpy as np
import gymnasium as gym

from src.behavior_policy import train_behavior_policy, evaluate_policy
from src.algorithms import get_algorithm_configs, train_all_algorithms
from src.ensemble import SmartEnsemble
from src.evaluation import evaluate_all_ensembles, aggregate_results, compute_improvements


ENVIRONMENTS = [
    "Walker2d-v4",
    "HalfCheetah-v4",
    "Hopper-v4",
    "Ant-v4",
]


def run_environment_experiment(env_name: str,
                               n_behavior_steps: int = 100_000,
                               n_offline_steps: int = 100_000,
                               device: str = "cuda:0",
                               n_eval_episodes: int = 20):
    """Run the full offline RL ensemble pipeline for a single environment.

    Steps:
      1. Train behavior policy (online SAC)
      2. Train offline RL algorithms
      3. Evaluate baselines
      4. Build and evaluate ensemble
      5. Compute improvement metrics

    Args:
        env_name: Gymnasium environment ID.
        n_behavior_steps: Online training steps for behavior policy.
        n_offline_steps: Offline training steps per algorithm.
        device: PyTorch device.
        n_eval_episodes: Evaluation episodes.

    Returns:
        Dict with all results for this environment.
    """
    print(f"\n{'=' * 60}")
    print(f"EXPERIMENT: {env_name}")
    print(f"{'=' * 60}")

    # Step 1: Train behavior policy
    buffer, behavior_sac = train_behavior_policy(
        env_name=env_name,
        n_steps=n_behavior_steps,
        device=device,
    )

    # Evaluate behavior policy
    eval_env = gym.make(env_name)
    behavior_result = evaluate_policy(
        lambda o: behavior_sac.predict(o.reshape(1, -1))[0],
        eval_env,
        n_episodes=n_eval_episodes,
    )
    eval_env.close()
    print(f"Behavior policy: {behavior_result['mean']:.2f} ± {behavior_result['std']:.2f}")

    # Step 2: Train offline algorithms
    configs = get_algorithm_configs()
    trained_models = train_all_algorithms(
        configs, buffer, device=device,
        n_steps=n_offline_steps,
        save_dir=f"models/{env_name}",
    )

    # Step 3: Evaluate baselines
    eval_env = gym.make(env_name)
    baseline_results = {"behavior": behavior_result}
    for name, model in trained_models.items():
        result = evaluate_policy(
            lambda o, m=model: m.predict(o.reshape(1, -1))[0],
            eval_env, n_episodes=n_eval_episodes,
        )
        baseline_results[name] = result
    eval_env.close()

    # Step 4: Build ensemble
    offline_scores = {k: v["mean"] for k, v in baseline_results.items() if k != "behavior"}
    ensemble = SmartEnsemble(trained_models, offline_scores, threshold_percentile=0)

    # Step 5: Evaluate ensembles
    ensemble_results = evaluate_all_ensembles(ensemble, env_name, n_eval_episodes)

    # Step 6: Aggregate
    df = aggregate_results(baseline_results, ensemble_results, list(trained_models.keys()))
    improvements = compute_improvements(df)

    return {
        "env_name": env_name,
        "behavior_result": behavior_result,
        "baseline_results": baseline_results,
        "ensemble_results": ensemble_results,
        "trained_models": trained_models,
        "ensemble": ensemble,
        "results_df": df,
        "improvements": improvements,
    }


def run_all_environments(env_names: list = None, **kwargs):
    """Run experiments across multiple environments.

    Args:
        env_names: List of environment IDs (default: all 4 MuJoCo envs).
        **kwargs: Passed to run_environment_experiment().

    Returns:
        Dict of {env_name: experiment_results}.
    """
    if env_names is None:
        env_names = ENVIRONMENTS

    all_results = {}
    for env_name in env_names:
        try:
            all_results[env_name] = run_environment_experiment(env_name, **kwargs)
        except Exception as e:
            print(f"❌ Failed for {env_name}: {e}")

    return all_results
