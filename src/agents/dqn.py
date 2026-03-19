"""
DQN agent.

Architecture:
  - Online Q-network: MLP(obs_dim → hidden → n_actions)
  - Target Q-network: periodically synced copy
  - ε-greedy exploration with piecewise linear episode schedule
  - Optimistic initialization: output bias set to a positive value so
    Q-values start inflated, guiding the greedy fraction toward
    under-explored actions before Bellman updates correct them down.
  - Huber loss (smooth L1)

The agent acts per-store: it receives one store's observation and
outputs one action index for that store. The shared policy across
stores is achieved by using the same network for all stores.

Assumption: obs vector already includes all store-level features
            needed to distinguish stores. The network sees one store
            at a time, not all stores concatenated.

Epsilon schedule (cfg['rl']['epsilon_schedule']):
  List of [episode, epsilon] breakpoints for piecewise linear decay.
  Example: [[0, 0.70], [1000, 0.50], [2000, 0.20], [3000, 0.05]]
  Call agent.update_epsilon(ep) once per episode in the training loop.
  Falls back to step-based linear decay if epsilon_schedule is absent.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from .replay_buffer import ReplayBuffer


class QNetwork(nn.Module):
    """Simple MLP Q-network."""

    def __init__(
        self,
        obs_dim: int,
        n_actions: int,
        hidden_dims: list[int],
        optimistic_init: float = 0.0,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        in_dim = obs_dim
        for h in hidden_dims:
            layers += [nn.Linear(in_dim, h), nn.ReLU()]
            in_dim = h
        output_layer = nn.Linear(in_dim, n_actions)
        if optimistic_init != 0.0:
            nn.init.constant_(output_layer.bias, optimistic_init)
        layers.append(output_layer)
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DQNAgent:
    """
    Deep Q-Network agent.

    Parameters
    ----------
    obs_dim : int
        Dimension of per-store observation.
    n_actions : int
    cfg : dict
        Full config dict (uses cfg['rl'] section).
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
        self.epsilon_end = rl["epsilon_end"]
        self.epsilon_decay_steps = rl.get("epsilon_decay_steps", 10000)
        hidden_dims = rl["hidden_dims"]
        optimistic_init = float(rl.get("optimistic_init", 0.0))

        # Epsilon: piecewise schedule takes precedence over step-based decay
        self._epsilon_schedule = rl.get("epsilon_schedule", None)
        if self._epsilon_schedule is not None:
            self.epsilon = float(self._epsilon_schedule[0][1])
        else:
            self.epsilon = float(rl["epsilon_start"])

        self.online_net = QNetwork(
            obs_dim, n_actions, hidden_dims, optimistic_init
        ).to(self.device)
        self.target_net = QNetwork(
            obs_dim, n_actions, hidden_dims, optimistic_init
        ).to(self.device)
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
            q_vals = self.online_net(x)
            return int(q_vals.argmax(dim=1).item())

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
        """
        Sample a batch and do one gradient step.

        Returns loss value (float) or None if buffer not ready.
        """
        if len(self.buffer) < self.batch_size:
            return None

        batch = self.buffer.sample(self.batch_size)
        states = torch.tensor(batch["states"], device=self.device)
        actions = torch.tensor(batch["actions"], device=self.device, dtype=torch.long)
        rewards = torch.tensor(batch["rewards"], device=self.device)
        next_states = torch.tensor(batch["next_states"], device=self.device)
        dones = torch.tensor(batch["dones"], device=self.device, dtype=torch.float32)

        # Current Q-values
        q_values = self.online_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)

        # Target Q-values (Double DQN: action selected by online, value from target)
        with torch.no_grad():
            best_actions = self.online_net(next_states).argmax(dim=1, keepdim=True)
            next_q = self.target_net(next_states).gather(1, best_actions).squeeze(1)
            targets = rewards + self.gamma * next_q * (1.0 - dones)

        loss = self.loss_fn(q_values, targets)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online_net.parameters(), max_norm=10.0)
        self.optimizer.step()

        self._step_count += 1

        # Step-based epsilon decay only when no episode schedule is defined
        if self._epsilon_schedule is None:
            decay_frac = min(1.0, self._step_count / self.epsilon_decay_steps)
            self.epsilon = self.cfg["rl"]["epsilon_start"] + decay_frac * (
                self.epsilon_end - self.cfg["rl"]["epsilon_start"]
            )

        # Sync target network
        if self._step_count % self.target_update_freq == 0:
            self.target_net.load_state_dict(self.online_net.state_dict())

        return float(loss.item())

    def update_epsilon(self, episode: int) -> None:
        """
        Set epsilon from piecewise linear episode schedule.

        Call once at the START of each training episode.
        No-op if epsilon_schedule is not defined in config.
        """
        if self._epsilon_schedule is None:
            return
        schedule = self._epsilon_schedule
        # Clamp to final value beyond last breakpoint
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
            "optimizer": self.optimizer.state_dict(),
            "step_count": self._step_count,
            "epsilon": self.epsilon,
        }, path)

    def load(self, path: str) -> None:
        ckpt = torch.load(path, map_location=self.device)
        self.online_net.load_state_dict(ckpt["online_net"])
        self.target_net.load_state_dict(ckpt["target_net"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
        self._step_count = ckpt["step_count"]
        self.epsilon = ckpt["epsilon"]
