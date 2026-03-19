"""
Tabular Q-Learning agent for the toy environment.

State space: integers (discretized by ToyEnv)
Action space: {0, 1, 2}

Q-table: shape (n_states, n_actions)

Uses ε-greedy exploration with multiplicative decay.
"""

from __future__ import annotations

import numpy as np


class TabularQAgent:
    """
    Tabular Q-Learning agent.

    Parameters
    ----------
    n_states : int
    n_actions : int
    alpha : float  — learning rate
    gamma : float  — discount factor
    epsilon_start : float
    epsilon_end : float
    epsilon_decay : float  — multiplicative decay per episode
    seed : int | None
    """

    def __init__(
        self,
        n_states: int,
        n_actions: int,
        alpha: float = 0.1,
        gamma: float = 0.99,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.05,
        epsilon_decay: float = 0.995,
        seed: int | None = None,
    ) -> None:
        self.n_states = n_states
        self.n_actions = n_actions
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.rng = np.random.default_rng(seed)

        # Q-table initialised optimistically to encourage exploration
        self.Q = np.zeros((n_states, n_actions), dtype=float)

        self._step_count = 0
        self._episode_count = 0

    # ── RL interface ──────────────────────────────────────────────────────────

    def select_action(self, state: int, training: bool = True) -> int:
        """ε-greedy action selection."""
        if training and self.rng.random() < self.epsilon:
            return int(self.rng.integers(0, self.n_actions))
        return int(np.argmax(self.Q[state]))

    def update(
        self,
        state: int,
        action: int,
        reward: float,
        next_state: int,
        done: bool,
    ) -> float:
        """
        Single Q-learning update (Bellman target).

        Returns the TD error.
        """
        target = reward
        if not done:
            target += self.gamma * self.Q[next_state].max()

        td_error = target - self.Q[state, action]
        self.Q[state, action] += self.alpha * td_error
        self._step_count += 1
        return float(td_error)

    def end_episode(self) -> None:
        """Call at the end of each training episode to decay ε."""
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)
        self._episode_count += 1

    # ── persistence ───────────────────────────────────────────────────────────

    def save(self, path: str) -> None:
        np.save(path, self.Q)

    def load(self, path: str) -> None:
        self.Q = np.load(path)
