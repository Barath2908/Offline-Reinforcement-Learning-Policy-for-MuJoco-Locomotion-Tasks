"""
Ablation Study — Leave-One-Out & Pairwise Analysis

Quantifies each algorithm's contribution to the ensemble by measuring
performance when individual algorithms are removed.
"""

import numpy as np
import gymnasium as gym
from src.ensemble import SmartEnsemble
from src.evaluation import evaluate_policy


def leave_one_out_ablation(trained_models: dict, scores: dict,
                           best_ensemble_fn, best_ensemble_score: float,
                           env_name: str = "Walker2d-v4",
                           n_episodes: int = 20):
    """Perform leave-one-out ablation study.

    For each algorithm, remove it from the ensemble, recompute weights,
    and evaluate. The drop in performance quantifies that algorithm's
    contribution.

    Args:
        trained_models: Dict of {name: model}.
        scores: Dict of {name: mean_return} for all algorithms.
        best_ensemble_fn: Name of the best ensemble strategy (e.g., 'predict_weighted').
        best_ensemble_score: Performance of the full ensemble.
        env_name: Gymnasium environment ID.
        n_episodes: Evaluation episodes.

    Returns:
        Dict of {removed_algo: ensemble_score_without_it}.
    """
    eval_env = gym.make(env_name)
    loo_results = {}

    print(f"\nFull ensemble: {best_ensemble_score:.2f}")
    print("\n--- Leave-One-Out ---")

    for remove_name in trained_models.keys():
        # Create ensemble without this algorithm
        sub_models = {k: v for k, v in trained_models.items() if k != remove_name}
        sub_scores = {k: v for k, v in scores.items() if k != remove_name}

        if len(sub_models) < 2:
            print(f"  Skipping {remove_name} (only 1 model left)")
            continue

        sub_ensemble = SmartEnsemble(sub_models, sub_scores, threshold_percentile=0)
        result = evaluate_policy(sub_ensemble.predict_weighted, eval_env, n_episodes)

        loo_results[remove_name] = result["mean"]
        delta = result["mean"] - best_ensemble_score
        print(f"  Without {remove_name}: {result['mean']:.2f} "
              f"(Δ = {delta:+.2f})")

    eval_env.close()
    return loo_results


def pairwise_ablation(trained_models: dict, scores: dict,
                      env_name: str = "Walker2d-v4",
                      n_episodes: int = 20):
    """Evaluate all pairwise combinations of algorithms.

    Args:
        trained_models: Dict of {name: model}.
        scores: Dict of {name: mean_return}.
        env_name: Gymnasium environment ID.
        n_episodes: Evaluation episodes.

    Returns:
        Dict of {(algo1, algo2): ensemble_score}.
    """
    from itertools import combinations

    eval_env = gym.make(env_name)
    pair_results = {}

    names = list(trained_models.keys())
    print("\n--- Pairwise Ensembles ---")

    for a, b in combinations(names, 2):
        sub_models = {a: trained_models[a], b: trained_models[b]}
        sub_scores = {a: scores[a], b: scores[b]}
        sub_ensemble = SmartEnsemble(sub_models, sub_scores, threshold_percentile=0)

        result = evaluate_policy(sub_ensemble.predict_weighted, eval_env, n_episodes)
        pair_results[(a, b)] = result["mean"]
        print(f"  {a} + {b}: {result['mean']:.2f}")

    eval_env.close()
    return pair_results
