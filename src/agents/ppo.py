"""
PPO (Proximal Policy Optimization) agent — discrete action space.

Architecture:
  - Shared MLP backbone (Tanh activations, better for policy gradients than ReLU)
  - Actor head: logits → Categorical distribution over actions
  - Critic head: scalar state-value V(s)

Key differences from DQN/SARSA:
  - No replay buffer: uses on-policy rollouts
  - Collects n_episodes_per_update full episodes before each gradient update
  - Multiple gradient epochs per rollout (n_epochs)
  - Clipped surrogate objective prevents destructively large policy updates
  - GAE (Generalized Advantage Estimation) for lower-variance advantage estimates
  - Entropy bonus encourages exploration without ε-greedy

Per-store design (consistent with DQN):
  - Same network used for all stores (shared policy)
  - Each store contributes its own transitions to the rollout buffer
  - Per-store local rewards (not global average)

Config keys (under cfg['ppo']):
  clip_epsilon          : PPO clip parameter (default 0.2)
  n_epochs              : gradient epochs per rollout (default 4)
  gae_lambda            : GAE λ (default 0.95)
  value_coef            : weight of value loss (default 0.5)
  entropy_coef          : weight of entropy bonus (default 0.01)
  n_episodes_per_update : rollout length in episodes (default 4)
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical


class ActorCritic(nn.Module):
    """Shared-backbone Actor-Critic network."""

    def __init__(self, obs_dim: int, n_actions: int, hidden_dims: list[int]) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        in_dim = obs_dim
        for h in hidden_dims:
            layers += [nn.Linear(in_dim, h), nn.Tanh()]
            in_dim = h
        self.shared = nn.Sequential(*layers)
        self.actor_head  = nn.Linear(in_dim, n_actions)
        self.critic_head = nn.Linear(in_dim, 1)

        # Orthogonal init — standard for PPO
        for layer in self.shared:
            if isinstance(layer, nn.Linear):
                nn.init.orthogonal_(layer.weight, gain=np.sqrt(2))
                nn.init.constant_(layer.bias, 0.0)
        nn.init.orthogonal_(self.actor_head.weight, gain=0.01)
        nn.init.constant_(self.actor_head.bias, 0.0)
        nn.init.orthogonal_(self.critic_head.weight, gain=1.0)
        nn.init.constant_(self.critic_head.bias, 0.0)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.shared(x)
        return self.actor_head(h), self.critic_head(h).squeeze(-1)

    def get_action(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        logits, value = self.forward(x)
        dist = Categorical(logits=logits)
        action = dist.sample()
        return action, dist.log_prob(action), dist.entropy(), value

    def evaluate(
        self, x: torch.Tensor, actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits, value = self.forward(x)
        dist = Categorical(logits=logits)
        return dist.log_prob(actions), dist.entropy(), value


class RolloutBuffer:
    """Stores one rollout (multiple episodes) for PPO update."""

    def __init__(self) -> None:
        self.states:    list[np.ndarray] = []
        self.actions:   list[int]        = []
        self.log_probs: list[float]      = []
        self.rewards:   list[float]      = []
        self.values:    list[float]      = []
        self.dones:     list[bool]       = []

    def add(
        self,
        state: np.ndarray,
        action: int,
        log_prob: float,
        reward: float,
        value: float,
        done: bool,
    ) -> None:
        self.states.append(state)
        self.actions.append(action)
        self.log_probs.append(log_prob)
        self.rewards.append(reward)
        self.values.append(value)
        self.dones.append(done)

    def clear(self) -> None:
        self.states.clear()
        self.actions.clear()
        self.log_probs.clear()
        self.rewards.clear()
        self.values.clear()
        self.dones.clear()

    def __len__(self) -> int:
        return len(self.states)


class PPOAgent:
    """
    PPO agent for discrete action spaces.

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
        self.obs_dim   = obs_dim
        self.n_actions = n_actions
        self.device    = torch.device(device)
        self.rng       = np.random.default_rng(seed)

        rl  = cfg["rl"]
        ppo = cfg.get("ppo", {})

        self.gamma       = float(rl["gamma"])
        self.lr          = float(ppo.get("lr", rl["lr"]))
        hidden_dims      = rl["hidden_dims"]

        self.clip_epsilon          = float(ppo.get("clip_epsilon",          0.2))
        self.n_epochs              = int(  ppo.get("n_epochs",              4))
        self.gae_lambda            = float(ppo.get("gae_lambda",            0.95))
        self.value_coef            = float(ppo.get("value_coef",            0.5))
        self.entropy_coef          = float(ppo.get("entropy_coef",          0.01))
        self.n_episodes_per_update = int(  ppo.get("n_episodes_per_update", 4))
        self.mini_batch_size       = int(  ppo.get("mini_batch_size",       0))  # 0 = full batch

        self.net       = ActorCritic(obs_dim, n_actions, hidden_dims).to(self.device)
        self.optimizer = optim.Adam(self.net.parameters(), lr=self.lr, eps=1e-5)

        self.buffer      = RolloutBuffer()
        self._step_count = 0

    # ── RL interface ──────────────────────────────────────────────────────────

    def select_action(
        self, obs: np.ndarray, training: bool = True
    ) -> int | tuple[int, float, float]:
        """
        Select action.

        training=True  → returns (action, log_prob, value) for rollout storage
        training=False → returns greedy action index (int)
        """
        x = torch.tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            if training:
                action, log_prob, _, value = self.net.get_action(x)
                return (
                    int(action.item()),
                    float(log_prob.item()),
                    float(value.item()),
                )
            else:
                logits, _ = self.net(x)
                return int(logits.argmax(dim=1).item())

    def store_transition(
        self,
        state: np.ndarray,
        action: int,
        log_prob: float,
        reward: float,
        value: float,
        done: bool,
    ) -> None:
        self.buffer.add(state, action, log_prob, reward, value, done)

    def update(self) -> float | None:
        """
        Run PPO update on current rollout buffer.

        Returns mean loss or None if buffer is empty.
        """
        if len(self.buffer) == 0:
            return None

        # ── Compute GAE advantages ────────────────────────────────────────────
        rewards  = self.buffer.rewards
        values   = self.buffer.values
        dones    = [float(d) for d in self.buffer.dones]

        advantages, returns = self._compute_gae(rewards, values, dones)

        # ── Convert to tensors ────────────────────────────────────────────────
        states_t    = torch.tensor(np.array(self.buffer.states),    dtype=torch.float32, device=self.device)
        actions_t   = torch.tensor(self.buffer.actions,             dtype=torch.long,    device=self.device)
        old_lp_t    = torch.tensor(self.buffer.log_probs,           dtype=torch.float32, device=self.device)
        adv_t       = torch.tensor(advantages,                      dtype=torch.float32, device=self.device)
        ret_t       = torch.tensor(returns,                         dtype=torch.float32, device=self.device)

        # Normalize advantages
        adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)

        # ── Multiple gradient epochs with mini-batching ─────────────────────
        total_loss = 0.0
        n = len(states_t)
        mb = self.mini_batch_size if self.mini_batch_size > 0 else n
        n_updates = 0

        for _ in range(self.n_epochs):
            idx = torch.randperm(n, device=self.device)
            for start in range(0, n, mb):
                batch_idx = idx[start:start + mb]

                log_probs, entropy, values_pred = self.net.evaluate(
                    states_t[batch_idx], actions_t[batch_idx]
                )
                ratio = torch.exp(log_probs - old_lp_t[batch_idx])

                # Clipped surrogate actor loss
                adv_batch = adv_t[batch_idx]
                surr1 = ratio * adv_batch
                surr2 = torch.clamp(ratio, 1 - self.clip_epsilon, 1 + self.clip_epsilon) * adv_batch
                actor_loss = -torch.min(surr1, surr2).mean()

                # Value function loss
                value_loss = nn.functional.mse_loss(values_pred, ret_t[batch_idx])

                # Entropy bonus (encourages exploration)
                entropy_loss = -entropy.mean()

                loss = actor_loss + self.value_coef * value_loss + self.entropy_coef * entropy_loss

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), max_norm=0.5)
                self.optimizer.step()

                total_loss += float(loss.item())
                n_updates += 1

        self.buffer.clear()
        self._step_count += 1
        return total_loss / max(n_updates, 1)

    def _compute_gae(
        self,
        rewards: list[float],
        values: list[float],
        dones: list[float],
        last_value: float = 0.0,
    ) -> tuple[list[float], list[float]]:
        """Generalized Advantage Estimation (GAE-λ)."""
        advantages: list[float] = []
        gae = 0.0
        T = len(rewards)
        for t in reversed(range(T)):
            next_val = last_value if t == T - 1 else values[t + 1]
            delta = rewards[t] + self.gamma * next_val * (1.0 - dones[t]) - values[t]
            gae = delta + self.gamma * self.gae_lambda * (1.0 - dones[t]) * gae
            advantages.insert(0, gae)
        returns = [adv + val for adv, val in zip(advantages, values)]
        return advantages, returns

    # ── persistence ───────────────────────────────────────────────────────────

    def save(self, path: str) -> None:
        torch.save({
            "net":        self.net.state_dict(),
            "optimizer":  self.optimizer.state_dict(),
            "step_count": self._step_count,
        }, path)

    def load(self, path: str) -> None:
        ckpt = torch.load(path, map_location=self.device)
        self.net.load_state_dict(ckpt["net"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
        self._step_count = ckpt["step_count"]