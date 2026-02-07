"""
Behavior Policy Training & Dataset Creation

Trains an online SAC agent to generate "medium" quality offline data,
analogous to D4RL medium datasets.
"""

import numpy as np
import gymnasium as gym
from d3rlpy.algos import SACConfig
from d3rlpy.dataset import ReplayBuffer, InfiniteBuffer


def train_behavior_policy(env_name: str = "Walker2d-v4",
                          n_steps: int = 100_000,
                          n_steps_per_epoch: int = 10_000,
                          device: str = "cuda:0",
                          actor_lr: float = 3e-4,
                          critic_lr: float = 3e-4,
                          batch_size: int = 256):
    """Train an online SAC behavior policy and return the replay buffer.

    This creates a "medium" quality dataset: the policy improves during
    data collection, so the buffer contains a mix of early (bad) and
    late (better) transitions.

    Args:
        env_name: Gymnasium environment ID.
        n_steps: Total online training steps.
        n_steps_per_epoch: Steps per evaluation epoch.
        device: PyTorch device string.
        actor_lr: Actor learning rate.
        critic_lr: Critic learning rate.
        batch_size: Training batch size.

    Returns:
        Tuple of (buffer, behavior_sac) — the replay buffer (offline dataset)
        and the trained SAC model.
    """
    print("=" * 60)
    print(f"Training Behavior Policy (Online SAC) on {env_name}")
    print("=" * 60)

    env = gym.make(env_name)
    eval_env = gym.make(env_name)

    buffer = ReplayBuffer(
        buffer=InfiniteBuffer(),
        env=env,
    )

    behavior_sac = SACConfig(
        actor_learning_rate=actor_lr,
        critic_learning_rate=critic_lr,
        batch_size=batch_size,
    ).create(device=device)

    print(f"Training for {n_steps:,} steps...")
    behavior_sac.fit_online(
        env=env,
        buffer=buffer,
        n_steps=n_steps,
        n_steps_per_epoch=n_steps_per_epoch,
        update_start_step=1000,
        random_steps=1000,
        eval_env=eval_env,
        experiment_name=f"behavior_sac_{env_name}",
        with_timestamp=False,
        show_progress=True,
    )

    print(f"\n✅ Behavior policy trained! Buffer: {buffer.transition_count} transitions")
    env.close()
    eval_env.close()

    return buffer, behavior_sac


def evaluate_policy(policy_fn, env, n_episodes: int = 20, max_steps: int = 1000):
    """Evaluate a policy function over multiple episodes.

    Args:
        policy_fn: Callable that maps observation → action.
        env: Gymnasium environment.
        n_episodes: Number of evaluation episodes.
        max_steps: Maximum steps per episode.

    Returns:
        Dict with 'mean', 'std', and 'returns' (list of episode returns).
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

    return {
        "mean": np.mean(returns),
        "std": np.std(returns),
        "returns": returns,
    }
