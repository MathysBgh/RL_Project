"""
Replay buffer for DQN.

Stores (state, action, reward, next_state, done) transitions.
Uses a circular buffer for memory efficiency.
"""

from __future__ import annotations

import numpy as np


class ReplayBuffer:
    """
    Fixed-size circular replay buffer.

    Parameters
    ----------
    capacity : int
        Maximum number of transitions to store.
    obs_dim : int
        Dimension of observation vectors.
    seed : int | None
    """

    def __init__(self, capacity: int, obs_dim: int, seed: int | None = None) -> None:
        self.capacity = capacity
        self.obs_dim = obs_dim
        self.rng = np.random.default_rng(seed)

        self._states = np.zeros((capacity, obs_dim), dtype=np.float32)
        self._next_states = np.zeros((capacity, obs_dim), dtype=np.float32)
        self._actions = np.zeros(capacity, dtype=np.int64)
        self._rewards = np.zeros(capacity, dtype=np.float32)
        self._dones = np.zeros(capacity, dtype=bool)

        self._ptr = 0
        self._size = 0

    def add(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        """Add a single transition."""
        idx = self._ptr % self.capacity
        self._states[idx] = state
        self._actions[idx] = action
        self._rewards[idx] = reward
        self._next_states[idx] = next_state
        self._dones[idx] = done
        self._ptr += 1
        self._size = min(self._size + 1, self.capacity)

    def sample(self, batch_size: int) -> dict[str, np.ndarray]:
        """Sample a random batch of transitions."""
        assert self._size >= batch_size, (
            f"Not enough transitions: have {self._size}, need {batch_size}."
        )
        indices = self.rng.integers(0, self._size, size=batch_size)
        return {
            "states": self._states[indices],
            "actions": self._actions[indices],
            "rewards": self._rewards[indices],
            "next_states": self._next_states[indices],
            "dones": self._dones[indices],
        }

    def __len__(self) -> int:
        return self._size

    @property
    def is_ready(self) -> bool:
        return self._size > 0
