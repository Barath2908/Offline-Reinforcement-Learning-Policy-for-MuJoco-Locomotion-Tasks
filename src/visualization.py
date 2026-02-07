"""
Visualization — Publication-Quality Plots

Functions for creating comparison bar charts, ablation plots,
and multi-environment summary figures.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def plot_all_methods_comparison(df: pd.DataFrame, save_path: str = None):
    """Bar chart comparing all methods (baselines + ensembles).

    Args:
        df: Results DataFrame with columns [Method, Type, Mean Return, Std Return].
        save_path: Optional path to save the figure.

    Returns:
        matplotlib Figure.
    """
    fig, ax = plt.subplots(figsize=(10, 5))

    colors_map = {"Reference": "#95a5a6", "Baseline": "#3498db", "Ensemble": "#2ecc71"}
    bar_colors = [colors_map.get(t, "#333") for t in df["Type"]]

    x = range(len(df))
    bars = ax.bar(x, df["Mean Return"], yerr=df["Std Return"],
                  color=bar_colors, capsize=3, edgecolor="white", linewidth=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(df["Method"], rotation=45, ha="right")
    ax.set_ylabel("Mean Return")
    ax.set_title("All Methods Comparison")
    ax.grid(axis="y", alpha=0.3)

    # Legend
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor=c, label=t) for t, c in colors_map.items()]
    ax.legend(handles=legend_elements, loc="upper left")

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_ensemble_vs_baselines(df: pd.DataFrame, save_path: str = None):
    """Side-by-side comparison of baselines vs ensembles.

    Args:
        df: Results DataFrame.
        save_path: Optional save path.

    Returns:
        matplotlib Figure.
    """
    baseline_df = df[df["Type"] == "Baseline"].copy()
    ensemble_df = df[df["Type"] == "Ensemble"].copy()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Baselines
    ax1.barh(baseline_df["Method"], baseline_df["Mean Return"],
             xerr=baseline_df["Std Return"], color="#3498db", capsize=3)
    ax1.set_xlabel("Mean Return")
    ax1.set_title("Individual Baselines")
    ax1.grid(axis="x", alpha=0.3)

    # Ensembles
    ax2.barh(ensemble_df["Method"], ensemble_df["Mean Return"],
             xerr=ensemble_df["Std Return"], color="#2ecc71", capsize=3)
    ax2.set_xlabel("Mean Return")
    ax2.set_title("Ensemble Strategies")
    ax2.grid(axis="x", alpha=0.3)

    # Add best baseline reference line
    best_baseline = baseline_df["Mean Return"].max()
    ax2.axvline(best_baseline, color="red", linestyle="--", alpha=0.7,
                label=f"Best baseline: {best_baseline:.0f}")
    ax2.legend()

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_ablation_results(loo_results: dict, full_score: float,
                          save_path: str = None):
    """Bar chart of leave-one-out ablation results.

    Args:
        loo_results: Dict of {removed_algo: score_without_it}.
        full_score: Full ensemble score for reference.
        save_path: Optional save path.

    Returns:
        matplotlib Figure.
    """
    fig, ax = plt.subplots(figsize=(8, 5))

    names = ["full"] + list(loo_results.keys())
    values = [full_score] + list(loo_results.values())
    colors = ["#2ecc71"] + ["#e74c3c" if v < full_score else "#3498db"
                             for v in loo_results.values()]

    ax.bar(range(len(names)), values, color=colors, edgecolor="white")
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=45, ha="right")
    ax.set_ylabel("Mean Return")
    ax.set_title("Leave-One-Out Ablation")
    ax.axhline(full_score, color="green", linestyle="--", alpha=0.5, label="Full ensemble")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_multi_environment_summary(all_results: dict, save_path: str = None):
    """Summary figure comparing ensemble improvement across environments.

    Args:
        all_results: Dict of {env_name: experiment_results} from multi_env.
        save_path: Optional save path.

    Returns:
        matplotlib Figure.
    """
    env_names = list(all_results.keys())
    best_baselines = []
    best_ensembles = []
    improvements = []

    for env_name in env_names:
        imp = all_results[env_name]["improvements"]
        best_baselines.append(imp["best_baseline"])
        best_ensembles.append(imp["best_ensemble"])
        improvements.append(imp["improvement_pct"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Grouped bar chart
    x = np.arange(len(env_names))
    width = 0.35
    ax1.bar(x - width / 2, best_baselines, width, label="Best Baseline", color="#3498db")
    ax1.bar(x + width / 2, best_ensembles, width, label="Best Ensemble", color="#2ecc71")
    ax1.set_xticks(x)
    ax1.set_xticklabels([e.replace("-v4", "") for e in env_names], rotation=30)
    ax1.set_ylabel("Mean Return")
    ax1.set_title("Best Baseline vs Best Ensemble")
    ax1.legend()
    ax1.grid(axis="y", alpha=0.3)

    # Improvement percentages
    colors = ["#2ecc71" if imp >= 0 else "#e74c3c" for imp in improvements]
    ax2.bar(x, improvements, color=colors, edgecolor="white")
    ax2.set_xticks(x)
    ax2.set_xticklabels([e.replace("-v4", "") for e in env_names], rotation=30)
    ax2.set_ylabel("Improvement (%)")
    ax2.set_title("Ensemble Improvement Over Best Baseline")
    ax2.axhline(0, color="black", linewidth=0.5)
    ax2.grid(axis="y", alpha=0.3)

    plt.suptitle("Multi-Environment Offline RL Ensemble Study", fontsize=14, fontweight="bold")
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig
