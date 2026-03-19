"""
Expected SARSA agent.

Difference from DQN: Bellman target uses E_π[Q(s',a')] instead of max_a' Q(s',a').

  target = r + γ * [ε/n * Σ_a Q(s',a)  +  (1-ε) * max_a Q(s',a)]
                    ^^^^^^^^^^^^^^^^^^^     ^^^^^^^^^^^^^^^^^^^^^^
                    uniform random part     greedy part

Expected SARSA is stable with experience replay (unlike vanilla SARSA
which requires strictly on-policy transitions). It converges to the
same optimal policy as Q-learning but with lower variance updates.

Shares QNetwork and ReplayBuffer with the DQN agent.
Supports the same epsilon_schedule and optimistic_init config keys.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from .dqn import QNetwork
from .replay_buffer import ReplayBuffer


class SARSAAgent:
    """
    Expected SARSA agent with experience replay.

    Parameters
    ----------
    obs_dim : int
    n_actions : int
    cfg : dict
    seed : int | None
    device : str
    """

    def __init__(
        self,
        obs_dim: int,
        n_actions: int,
        cfg: dict,
        seed: int | None = None,
        device: str = "cpu",
    ) -> None:
        self.obs_dim = obs_dim
        self.n_actions = n_actions
        self.cfg = cfg
        self.device = torch.device(device)
        self.rng = np.random.default_rng(seed)

        rl = cfg["rl"]
        self.gamma = float(rl["gamma"])
        self.lr = float(rl["lr"])
        self.batch_size = int(rl["batch_size"])
        self.target_update_freq = rl["target_update_freq"]
        self.epsilon_end = float(rl["epsilon_end"])
        self.epsilon_decay_steps = rl.get("epsilon_decay_steps", 10000)
        hidden_dims = rl["hidden_dims"]
        optimistic_init = float(rl.get("optimistic_init", 0.0))

        self._epsilon_schedule = rl.get("epsilon_schedule", None)
        if self._epsilon_schedule is not None:
            self.epsilon = float(self._epsilon_schedule[0][1])
        else:
            self.epsilon = float(rl.get("epsilon_start", 1.0))

        self.online_net = QNetwork(obs_dim, n_actions, hidden_dims, optimistic_init).to(self.device)
        self.target_net = QNetwork(obs_dim, n_actions, hidden_dims, optimistic_init).to(self.device)
        self.target_net.load_state_dict(self.online_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.online_net.parameters(), lr=self.lr)
        self.loss_fn = nn.SmoothL1Loss()

        self.buffer = ReplayBuffer(
            capacity=rl["replay_buffer_size"],
            obs_dim=obs_dim,
            seed=seed,
        )

        self._step_count = 0

    # ── RL interface ──────────────────────────────────────────────────────────

    def select_action(self, obs: np.ndarray, training: bool = True) -> int:
        """ε-greedy action selection."""
        if training and self.rng.random() < self.epsilon:
            return int(self.rng.integers(0, self.n_actions))
        with torch.no_grad():
            x = torch.tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
            return int(self.online_net(x).argmax(dim=1).item())

    def store_transition(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        self.buffer.add(state, action, reward, next_state, done)

    def update(self) -> float | None:
        """Sample batch and do one Expected SARSA gradient step."""
        if len(self.buffer) < self.batch_size:
            return None

        batch = self.buffer.sample(self.batch_size)
        states = torch.tensor(batch["states"], device=self.device)
        actions = torch.tensor(batch["actions"], device=self.device, dtype=torch.long)
        rewards = torch.tensor(batch["rewards"], device=self.device)
        next_states = torch.tensor(batch["next_states"], device=self.device)
        dones = torch.tensor(batch["dones"], device=self.device, dtype=torch.float32)

        q_values = self.online_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)

        # Expected SARSA target:
        # E_π[Q(s',a')] = ε * mean_Q(s') + (1-ε) * max_Q(s')
        with torch.no_grad():
            next_q = self.target_net(next_states)          # (B, n_actions)
            max_q = next_q.max(dim=1).values               # greedy part
            mean_q = next_q.mean(dim=1)                    # uniform random part
            expected_q = self.epsilon * mean_q + (1.0 - self.epsilon) * max_q
            targets = rewards + self.gamma * expected_q * (1.0 - dones)

        loss = self.loss_fn(q_values, targets)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online_net.parameters(), max_norm=10.0)
        self.optimizer.step()

        self._step_count += 1

        # Step-based epsilon decay (fallback when no episode schedule)
        if self._epsilon_schedule is None:
            decay_frac = min(1.0, self._step_count / self.epsilon_decay_steps)
            eps_start = self.cfg["rl"].get("epsilon_start", 1.0)
            self.epsilon = eps_start + decay_frac * (self.epsilon_end - eps_start)

        if self._step_count % self.target_update_freq == 0:
            self.target_net.load_state_dict(self.online_net.state_dict())

        return float(loss.item())

    def update_epsilon(self, episode: int) -> None:
        """Piecewise linear episode schedule (same interface as DQNAgent)."""
        if self._epsilon_schedule is None:
            return
        schedule = self._epsilon_schedule
        if episode >= schedule[-1][0]:
            self.epsilon = float(schedule[-1][1])
            return
        for i in range(len(schedule) - 1):
            ep0, eps0 = schedule[i]
            ep1, eps1 = schedule[i + 1]
            if ep0 <= episode < ep1:
                t = (episode - ep0) / (ep1 - ep0)
                self.epsilon = eps0 + t * (eps1 - eps0)
                return

    # ── persistence ───────────────────────────────────────────────────────────

    def save(self, path: str) -> None:
        torch.save({
            "online_net": self.online_net.state_dict(),
            "target_net": self.target_net.state_dict(),
            "optimizer":  self.optimizer.state_dict(),
            "step_count": self._step_count,
            "epsilon":    self.epsilon,
        }, path)

    def load(self, path: str) -> None:
        ckpt = torch.load(path, map_location=self.device)
        self.online_net.load_state_dict(ckpt["online_net"])
        self.target_net.load_state_dict(ckpt["target_net"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
        self._step_count = ckpt["step_count"]
        self.epsilon = ckpt["epsilon"]