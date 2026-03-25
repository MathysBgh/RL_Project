"""
Monte Carlo Step-Bandit agent.

Learns Q[step, action] using first-visit Monte Carlo with epsilon-greedy.

Key insight: the retail environment has 24 fixed decision steps per episode.
Instead of learning Q(obs, a) with a neural network (113K+ params, needs
thousands of episodes), we learn Q(step, a) with a small lookup table
(24 steps × n_actions entries). Each entry converges quickly because:
  - 10,000 episodes × 24 steps = 240,000 samples
  - 24 × 45 = 1,080 Q-values → ~222 samples per Q-value

The agent ignores per-product details in the observation and focuses on
learning the optimal ACTION SCHEDULE over the 12-week season. This captures
the temporal adaptation that distinguishes a good RL policy from a static
baseline (e.g., ordering aggressively early and tapering late to avoid
leftover penalties).

This agent uses per-store observations to extract the current step number
but does not use the full observation vector.
"""

from __future__ import annotations

import numpy as np


class MCStepBanditAgent:
    """
    Tabular Monte Carlo agent indexed by (step, action).

    Parameters
    ----------
    n_steps : int
        Number of decision steps per episode (24 for main env).
    n_actions : int
        Size of discrete action space.
    gamma : float
        Discount factor.
    epsilon_start : float
    epsilon_end : float
    epsilon_decay_episodes : int
        Linearly decay epsilon from start to end over this many episodes.
    seed : int | None
    """

    def __init__(
        self,
        n_steps: int = 24,
        n_actions: int = 45,
        gamma: float = 0.99,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.05,
        epsilon_decay_episodes: int = 5000,
        seed: int | None = None,
    ) -> None:
        self.n_steps = n_steps
        self.n_actions = n_actions
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay_episodes = epsilon_decay_episodes
        self.rng = np.random.default_rng(seed)

        # Q-table: shape (n_steps, n_actions)
        self.q_table = np.zeros((n_steps, n_actions), dtype=np.float64)
        # Visit counts for incremental mean
        self.visit_count = np.zeros((n_steps, n_actions), dtype=np.int64)

        # Episode buffer: list of (step, action, reward)
        self._episode_buffer: list[tuple[int, int, float]] = []

    def select_action(self, step: int, training: bool = True) -> int:
        """Epsilon-greedy action selection based on step number."""
        if training and self.rng.random() < self.epsilon:
            return int(self.rng.integers(0, self.n_actions))
        return int(np.argmax(self.q_table[step]))

    def store_transition(self, step: int, action: int, reward: float) -> None:
        """Store a (step, action, reward) for end-of-episode MC update."""
        self._episode_buffer.append((step, action, reward))

    def end_episode(self) -> None:
        """
        Perform Monte Carlo update at end of episode.

        Uses every-visit MC: for each (step, action) in the episode,
        compute the discounted return from that step onward and update
        Q[step, action] with incremental mean.
        """
        T = len(self._episode_buffer)
        if T == 0:
            return

        # Compute returns (backward pass)
        returns = np.zeros(T, dtype=np.float64)
        G = 0.0
        for t in reversed(range(T)):
            _, _, r = self._episode_buffer[t]
            G = r + self.gamma * G
            returns[t] = G

        # Update Q-table with incremental mean
        for t in range(T):
            step, action, _ = self._episode_buffer[t]
            self.visit_count[step, action] += 1
            n = self.visit_count[step, action]
            # Incremental mean: Q += (G - Q) / n
            self.q_table[step, action] += (returns[t] - self.q_table[step, action]) / n

        self._episode_buffer.clear()

    def update_epsilon(self, episode: int) -> None:
        """Linear epsilon decay."""
        frac = min(1.0, episode / max(1, self.epsilon_decay_episodes))
        self.epsilon = self.epsilon_start + frac * (self.epsilon_end - self.epsilon_start)

    def save(self, path: str) -> None:
        np.savez(path, q_table=self.q_table, visit_count=self.visit_count)

    def load(self, path: str) -> None:
        data = np.load(path)
        self.q_table = data["q_table"]
        self.visit_count = data["visit_count"]
