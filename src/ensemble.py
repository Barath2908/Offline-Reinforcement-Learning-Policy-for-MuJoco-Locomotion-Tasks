"""
Smart Ensemble — Performance-Weighted Policy Aggregation

Implements multiple ensemble strategies for combining offline RL policies:
weighted mean, simple mean, median, agreement-based, and top-K selection.
"""

import numpy as np


class SmartEnsemble:
    """Research-backed ensemble with weighting and selection strategies.

    Given a set of trained policies and their individual evaluation scores,
    this class provides multiple aggregation methods for generating ensemble
    actions at test time.

    Attributes:
        policies: Dict of {name: policy_model} (filtered by threshold).
        scores: Dict of {name: mean_return} for selected policies.
        weights: Softmax-normalized performance weights.
    """

    def __init__(self, policies: dict, scores: dict, threshold_percentile: int = 0):
        """Initialize the ensemble.

        Args:
            policies: Dict of {name: trained_d3rlpy_model}.
            scores: Dict of {name: mean_evaluation_return}.
            threshold_percentile: Exclude policies below this percentile (0 = use all).
        """
        self.all_policies = policies
        self.all_scores = scores

        # Filter out poor performers
        if threshold_percentile > 0:
            threshold = np.percentile(list(scores.values()), threshold_percentile)
            self.policies = {k: v for k, v in policies.items()
                            if scores[k] >= threshold}
        else:
            self.policies = policies.copy()

        self.scores = {k: scores[k] for k in self.policies.keys()}

        # Compute softmax weights from shifted scores
        score_values = np.array(list(self.scores.values()))
        shifted = score_values - score_values.min() + 1
        self.weights = shifted / shifted.sum()

        print(f"\n🔧 Smart Ensemble created:")
        print(f"   All algorithms: {list(policies.keys())}")
        print(f"   Selected: {list(self.policies.keys())}")
        print(f"   Weights: {dict(zip(self.scores.keys(), self.weights.round(3)))}")

    def _get_actions(self, obs):
        """Get actions from all selected policies for a given observation."""
        if obs.ndim == 1:
            obs = obs.reshape(1, -1)
        return {name: p.predict(obs)[0] for name, p in self.policies.items()}

    def predict_weighted(self, obs):
        """Weighted average action by individual validation performance."""
        actions = self._get_actions(obs)
        action_array = np.array(list(actions.values()))
        return np.average(action_array, axis=0, weights=self.weights)

    def predict_mean(self, obs):
        """Simple unweighted mean of all policy actions."""
        actions = self._get_actions(obs)
        return np.mean(list(actions.values()), axis=0)

    def predict_median(self, obs):
        """Element-wise median of all policy actions (robust to outliers)."""
        actions = self._get_actions(obs)
        return np.median(list(actions.values()), axis=0)

    def predict_best_agreement(self, obs):
        """Select the policy whose action is closest to the weighted mean."""
        actions = self._get_actions(obs)
        weighted_mean = self.predict_weighted(obs)
        best_name = min(actions.keys(),
                        key=lambda n: np.linalg.norm(actions[n] - weighted_mean))
        return actions[best_name]

    def predict_top_k_mean(self, obs, k: int = 2):
        """Mean of the top-K performing policies only.

        Args:
            obs: Observation.
            k: Number of top policies to average.

        Returns:
            Averaged action from top-K policies.
        """
        if obs.ndim == 1:
            obs = obs.reshape(1, -1)

        sorted_names = sorted(self.scores.keys(),
                              key=lambda x: self.scores[x], reverse=True)[:k]
        actions = [self.policies[name].predict(obs)[0] for name in sorted_names]
        return np.mean(actions, axis=0)

    def get_all_methods(self):
        """Return a list of (name, predict_fn) tuples for all ensemble strategies."""
        return [
            ("ens_weighted", self.predict_weighted),
            ("ens_mean", self.predict_mean),
            ("ens_median", self.predict_median),
            ("ens_agreement", self.predict_best_agreement),
            ("ens_top2", lambda o: self.predict_top_k_mean(o, k=2)),
            ("ens_top3", lambda o: self.predict_top_k_mean(o, k=3)),
        ]
