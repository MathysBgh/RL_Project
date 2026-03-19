"""
Baseline 1 — Similarity Heuristic.

Policy: at each week, for each store, replenish the top-K products by
analog score to a fixed depth target.

This baseline uses Module A scores but no RL. It always applies the
same action: medium width, medium depth, aggressive replenishment,
no markdown.
"""

from __future__ import annotations

import numpy as np

from ..environment.retail_env import RetailEnv
from ..scoring.analog_scorer import AnalogScorer


class SimilarityHeuristicBaseline:
    """
    Rule-based baseline using Module A scores.

    Parameters
    ----------
    env : RetailEnv
    scorer : AnalogScorer
    width_target : int  — 0/1/2 → low/medium/high
    depth : int         — 0/1/2 → shallow/medium/deep
    replenishment : int — 0/1/2 → none/moderate/aggressive
    """

    def __init__(
        self,
        env: RetailEnv,
        scorer: AnalogScorer,
        width_target: int = 1,
        depth: int = 1,
        replenishment: int = 2,
    ) -> None:
        self.env = env
        self.scorer = scorer
        self.fixed_action = env._encode_action(
            width_target=width_target,
            depth=depth,
            replenishment=replenishment,
            markdown=False,
        )

    def act(self, obs: np.ndarray) -> list[int]:
        """Return same fixed action for all stores."""
        return [self.fixed_action] * self.env.n_stores

    def evaluate(self, n_episodes: int = 10, seed: int = 0) -> dict:
        """Run n_episodes and return average episode reward."""
        rewards = []
        for ep in range(n_episodes):
            obs, _ = self.env.reset(seed=seed + ep)
            done = False
            ep_reward = 0.0
            while not done:
                actions = self.act(obs)
                obs, reward, terminated, truncated, info = self.env.step(actions)
                ep_reward += reward
                done = terminated or truncated
            rewards.append(ep_reward)
        return {
            "mean_reward": float(np.mean(rewards)),
            "std_reward": float(np.std(rewards)),
            "rewards": rewards,
        }
