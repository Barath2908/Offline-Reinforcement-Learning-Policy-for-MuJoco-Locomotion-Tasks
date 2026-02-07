"""
Evaluation & Results Aggregation

Utility functions for evaluating policies, aggregating results into
DataFrames, and computing improvement metrics.
"""

import numpy as np
import pandas as pd
import gymnasium as gym


def evaluate_policy(policy_fn, env, n_episodes: int = 20, max_steps: int = 1000):
    """Evaluate a policy over multiple episodes.

    Args:
        policy_fn: Callable obs → action.
        env: Gymnasium environment (already created).
        n_episodes: Number of evaluation rollouts.
        max_steps: Max steps per episode.

    Returns:
        Dict with 'mean', 'std', and 'returns'.
    """
    returns = []
    for _ in range(n_episodes):
        obs, _ = env.reset()
        total = 0
        for _ in range(max_steps):
            action = policy_fn(obs)
            action = np.atleast_1d(action)
            obs, r, term, trunc, _ = env.step(action)
            total += r
            if term or trunc:
                break
        returns.append(total)
    return {"mean": np.mean(returns), "std": np.std(returns), "returns": returns}


def evaluate_all_baselines(trained_models: dict, behavior_result: dict,
                           env_name: str = "Walker2d-v4",
                           n_episodes: int = 20):
    """Evaluate all individual offline RL algorithms.

    Args:
        trained_models: Dict of {name: trained_model}.
        behavior_result: Evaluation result dict for the behavior policy.
        env_name: Gymnasium environment ID.
        n_episodes: Episodes per evaluation.

    Returns:
        Dict of {name: result_dict} including 'behavior'.
    """
    eval_env = gym.make(env_name)
    results = {"behavior": behavior_result}

    print("Evaluating offline algorithms...")
    for name, model in trained_models.items():
        print(f"  Evaluating {name}...")
        result = evaluate_policy(
            lambda o, m=model: m.predict(o.reshape(1, -1))[0],
            eval_env,
            n_episodes=n_episodes,
        )
        results[name] = result
        print(f"    {name}: {result['mean']:.2f} ± {result['std']:.2f}")

    eval_env.close()
    return results


def evaluate_all_ensembles(ensemble, env_name: str = "Walker2d-v4",
                           n_episodes: int = 20):
    """Evaluate all ensemble strategies.

    Args:
        ensemble: SmartEnsemble instance.
        env_name: Gymnasium environment ID.
        n_episodes: Episodes per evaluation.

    Returns:
        Dict of {strategy_name: result_dict}.
    """
    eval_env = gym.make(env_name)
    results = {}

    for name, fn in ensemble.get_all_methods():
        print(f"Evaluating {name}...")
        result = evaluate_policy(fn, eval_env, n_episodes=n_episodes)
        results[name] = result
        print(f"  {name}: {result['mean']:.2f} ± {result['std']:.2f}")

    eval_env.close()
    return results


def aggregate_results(baseline_results: dict, ensemble_results: dict,
                      trained_model_names: list) -> pd.DataFrame:
    """Combine all results into a single DataFrame.

    Args:
        baseline_results: Dict including 'behavior' and individual algorithms.
        ensemble_results: Dict of ensemble strategy results.
        trained_model_names: List of algorithm names (excluding 'behavior').

    Returns:
        DataFrame with columns [Method, Type, Mean Return, Std Return].
    """
    rows = []

    # Reference
    rows.append({
        "Method": "behavior (ref)",
        "Type": "Reference",
        "Mean Return": baseline_results["behavior"]["mean"],
        "Std Return": baseline_results["behavior"]["std"],
    })

    # Individual baselines
    for name in trained_model_names:
        if name in baseline_results:
            rows.append({
                "Method": name,
                "Type": "Baseline",
                "Mean Return": baseline_results[name]["mean"],
                "Std Return": baseline_results[name]["std"],
            })

    # Ensembles
    for name, result in ensemble_results.items():
        rows.append({
            "Method": name,
            "Type": "Ensemble",
            "Mean Return": result["mean"],
            "Std Return": result["std"],
        })

    return pd.DataFrame(rows)


def compute_improvements(df: pd.DataFrame):
    """Compute improvement metrics between best baseline and best ensemble.

    Args:
        df: Results DataFrame from aggregate_results().

    Returns:
        Dict with improvement statistics.
    """
    baseline_df = df[df["Type"] == "Baseline"]
    ensemble_df = df[df["Type"] == "Ensemble"]

    best_baseline = baseline_df["Mean Return"].max()
    best_baseline_name = baseline_df.loc[baseline_df["Mean Return"].idxmax(), "Method"]
    best_ensemble = ensemble_df["Mean Return"].max()
    best_ensemble_name = ensemble_df.loc[ensemble_df["Mean Return"].idxmax(), "Method"]

    improvement = ((best_ensemble - best_baseline) / abs(best_baseline) * 100
                   if best_baseline != 0 else 0)

    n_beating = sum(
        1 for _, row in ensemble_df.iterrows()
        if row["Mean Return"] > best_baseline
    )

    return {
        "best_baseline": best_baseline,
        "best_baseline_name": best_baseline_name,
        "best_ensemble": best_ensemble,
        "best_ensemble_name": best_ensemble_name,
        "improvement_pct": improvement,
        "n_ensembles_beating_best_baseline": n_beating,
        "total_ensembles": len(ensemble_df),
    }
