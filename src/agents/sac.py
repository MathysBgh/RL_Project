"""
Soft Actor-Critic (SAC) agent for continuous inventory replenishment.

Architecture:
  - GaussianActor: obs → (μ, log_σ) → sigmoid-squashed action ∈ [0, max_order]^n_products
  - ContinuousQNetwork: (obs, action) → scalar Q  (double Q with target nets)
  - SACReplayBuffer: off-policy buffer with float32 actions
  - Automatic entropy tuning: learns α so H[π] ≈ target_entropy = -n_products

SAC update (per gradient step):
  Critic:  y = r + γ * (min(Q1_tgt, Q2_tgt)(s', ã') - α * log_π(ã'|s'))
           L_Q = MSE(Q1, y) + MSE(Q2, y)
  Actor:   L_π = (α * log_π(ã|s) - min(Q1, Q2)(s, ã)).mean()
  Alpha:   L_α = -log_α * (log_π + target_entropy).detach().mean()

Action squashing:
  raw ~ N(μ, σ)
  a = max_order * sigmoid(raw)   ← non-negative, bounded
  log_prob corrected for sigmoid Jacobian:
    log_prob = Σ_i [N(raw_i|μ_i,σ_i) - log(max_order)
                    - log_sigmoid(raw_i) - log(1 - sigmoid(raw_i))]
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim


# ── Networks ─────────────────────────────────────────────────────────────────


def _make_mlp(in_dim: int, hidden_dims: list[int]) -> tuple[nn.Sequential, int]:
    """Shared MLP factory with LayerNorm after each hidden layer."""
    layers: list[nn.Module] = []
    d = in_dim
    for h in hidden_dims:
        layers += [nn.Linear(d, h), nn.LayerNorm(h), nn.ReLU()]
        d = h
    return nn.Sequential(*layers), d


class GaussianActor(nn.Module):
    """
    Stochastic actor for continuous bounded actions.

    Output: a = max_order * sigmoid(z),  z ~ N(μ(obs), σ(obs))
    """

    LOG_SIG_MIN = -20
    LOG_SIG_MAX = 2

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_dims: list[int],
        max_order: float = 30.0,
    ) -> None:
        super().__init__()
        self.action_dim = action_dim
        self.max_order = max_order

        self.net, out_dim = _make_mlp(obs_dim, hidden_dims)
        self.mu_head = nn.Linear(out_dim, action_dim)
        self.log_sig_head = nn.Linear(out_dim, action_dim)

        # Bias actor to output moderate initial quantities (≈ 35% of max_order).
        # sigmoid(x) ≈ 0.35  →  x ≈ -0.62
        # Avoids the collapse into "never order" that occurs with zero bias init.
        nn.init.constant_(self.mu_head.bias, -0.62)

    def forward(
        self, obs: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Returns
        -------
        action : (batch, action_dim)  in [0, max_order]
        log_prob : (batch,)
        """
        features = self.net(obs)
        mu = self.mu_head(features)
        log_sig = self.log_sig_head(features).clamp(self.LOG_SIG_MIN, self.LOG_SIG_MAX)
        sig = log_sig.exp()

        # Reparameterization
        eps = torch.randn_like(mu)
        raw = mu + sig * eps                              # (batch, action_dim)

        action = self.max_order * torch.sigmoid(raw)     # ∈ [0, max_order]

        # Log-prob with sigmoid Jacobian correction
        # d(sigmoid)/d(raw) = sigmoid * (1 - sigmoid)
        # log |J| = Σ log(max_order * sigmoid(raw) * (1 - sigmoid(raw)))
        log_prob = self._gaussian_log_prob(raw, mu, log_sig)
        sig_raw = torch.sigmoid(raw)
        # clamp for numerical safety
        log_jacob = (
            torch.log(torch.tensor(self.max_order))
            + torch.log(sig_raw.clamp(1e-6))
            + torch.log((1.0 - sig_raw).clamp(1e-6))
        )
        log_prob = log_prob - log_jacob.sum(dim=-1)      # (batch,)

        return action, log_prob

    def _gaussian_log_prob(
        self,
        x: torch.Tensor,
        mu: torch.Tensor,
        log_sig: torch.Tensor,
    ) -> torch.Tensor:
        """Sum of independent Gaussian log-probs across action dimensions."""
        var = (2 * log_sig).exp()
        log_prob = -0.5 * (((x - mu) ** 2) / var + 2 * log_sig + np.log(2 * np.pi))
        return log_prob.sum(dim=-1)

    def deterministic_action(self, obs: torch.Tensor) -> torch.Tensor:
        """Greedy action: a = max_order * sigmoid(μ(obs))."""
        with torch.no_grad():
            features = self.net(obs)
            mu = self.mu_head(features)
        return self.max_order * torch.sigmoid(mu)


class ContinuousQNetwork(nn.Module):
    """Q(s, a) network — inputs are concatenated obs and action."""

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_dims: list[int],
    ) -> None:
        super().__init__()
        self.net, out_dim = _make_mlp(obs_dim + action_dim, hidden_dims)
        self.out = nn.Linear(out_dim, 1)

    def forward(self, obs: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        x = torch.cat([obs, action], dim=-1)
        return self.out(self.net(x)).squeeze(-1)   # (batch,)


# ── Replay buffer ─────────────────────────────────────────────────────────────


class SACReplayBuffer:
    """
    Fixed-size circular replay buffer for continuous actions.

    Actions stored as float32 arrays of shape (action_dim,).
    """

    def __init__(
        self,
        capacity: int,
        obs_dim: int,
        action_dim: int,
        seed: int | None = None,
    ) -> None:
        self.capacity = capacity
        self.rng = np.random.default_rng(seed)

        self._states = np.zeros((capacity, obs_dim), dtype=np.float32)
        self._actions = np.zeros((capacity, action_dim), dtype=np.float32)
        self._rewards = np.zeros(capacity, dtype=np.float32)
        self._next_states = np.zeros((capacity, obs_dim), dtype=np.float32)
        self._dones = np.zeros(capacity, dtype=bool)

        self._ptr = 0
        self._size = 0

    def add(
        self,
        state: np.ndarray,
        action: np.ndarray,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        idx = self._ptr % self.capacity
        self._states[idx] = state
        self._actions[idx] = action
        self._rewards[idx] = reward
        self._next_states[idx] = next_state
        self._dones[idx] = done
        self._ptr += 1
        self._size = min(self._size + 1, self.capacity)

    def sample(self, batch_size: int) -> dict[str, np.ndarray]:
        indices = self.rng.integers(0, self._size, size=batch_size)
        return {
            "states": self._states[indices],
            "actions": self._actions[indices],
            "rewards": self._rewards[indices],
            "next_states": self._next_states[indices],
            "dones": self._dones[indices].astype(np.float32),
        }

    def __len__(self) -> int:
        return self._size


# ── SAC Agent ─────────────────────────────────────────────────────────────────


class SACAgent:
    """
    Soft Actor-Critic agent for continuous inventory replenishment.

    Acts per-store: receives one store's observation and outputs
    a continuous action vector of shape (n_products,).

    Parameters
    ----------
    obs_dim : int
    action_dim : int
        Number of products (= n_products).
    cfg : dict
        Full config dict; reads from cfg['sac'].
    seed : int | None
    device : str
    """

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        cfg: dict,
        seed: int | None = None,
        device: str = "cpu",
    ) -> None:
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.cfg = cfg
        self.device = torch.device(device)
        self.rng = np.random.default_rng(seed)

        scfg = cfg.get("sac", {})
        self.gamma = float(scfg.get("gamma", 0.99))
        self.tau = float(scfg.get("tau", 0.005))
        self.lr = float(scfg.get("lr", 3e-4))
        self.batch_size = int(scfg.get("batch_size", 256))
        self.max_order = float(scfg.get("max_order", 30.0))
        hidden_dims = list(scfg.get("hidden_dims", [512, 256, 256]))
        target_entropy_scale = float(scfg.get("target_entropy_scale", 1.0))
        self.warmup_steps = int(scfg.get("warmup_steps", 1000))

        self.target_entropy = -action_dim * target_entropy_scale

        # Networks
        self.actor = GaussianActor(obs_dim, action_dim, hidden_dims, self.max_order).to(self.device)
        self.q1 = ContinuousQNetwork(obs_dim, action_dim, hidden_dims).to(self.device)
        self.q2 = ContinuousQNetwork(obs_dim, action_dim, hidden_dims).to(self.device)
        self.q1_target = ContinuousQNetwork(obs_dim, action_dim, hidden_dims).to(self.device)
        self.q2_target = ContinuousQNetwork(obs_dim, action_dim, hidden_dims).to(self.device)
        self.q1_target.load_state_dict(self.q1.state_dict())
        self.q2_target.load_state_dict(self.q2.state_dict())
        self.q1_target.eval()
        self.q2_target.eval()

        # Temperature: fixed or learnable
        # If fixed_alpha is set in config, skip auto-tuning and keep alpha constant.
        self._fixed_alpha = scfg.get("fixed_alpha", None)
        if self._fixed_alpha is not None:
            self.alpha = float(self._fixed_alpha)
            self.log_alpha = nn.Parameter(
                torch.tensor([float(np.log(self.alpha))], device=self.device),
                requires_grad=False,
            )
        else:
            self.log_alpha = nn.Parameter(torch.zeros(1, device=self.device))
            self.alpha = self.log_alpha.exp().item()

        # Optimisers
        self.actor_opt = optim.Adam(self.actor.parameters(), lr=self.lr)
        self.q1_opt = optim.Adam(self.q1.parameters(), lr=self.lr)
        self.q2_opt = optim.Adam(self.q2.parameters(), lr=self.lr)
        self.alpha_opt = optim.Adam([self.log_alpha], lr=self.lr)

        # Replay buffer
        buf_cap = int(scfg.get("replay_buffer_size", 200_000))
        self.buffer = SACReplayBuffer(buf_cap, obs_dim, action_dim, seed=seed)

        self._step_count = 0

    # ── action selection ──────────────────────────────────────────────────────

    def select_action(
        self,
        obs: np.ndarray,
        training: bool = True,
    ) -> np.ndarray:
        """
        Returns action as np.ndarray of shape (action_dim,) in [0, max_order].

        During warmup (training=True, step_count < warmup_steps): uniform random.
        training=False: deterministic (greedy) action.
        """
        if training and self._step_count < self.warmup_steps:
            # Warmup: half-normal centered around 35% of max_order to avoid
            # over-ordering (which fills the buffer with terrible trajectories
            # that teach the critic "ordering is always bad").
            warmup_mean = self.max_order * 0.35
            actions = np.abs(self.rng.normal(warmup_mean, warmup_mean * 0.6, size=self.action_dim))
            return np.clip(actions, 0.0, self.max_order).astype(np.float32)

        obs_t = torch.tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)

        if training:
            with torch.no_grad():
                action, _ = self.actor(obs_t)
        else:
            action = self.actor.deterministic_action(obs_t)

        return action.squeeze(0).cpu().numpy()

    # ── replay buffer interface ───────────────────────────────────────────────

    def store_transition(
        self,
        state: np.ndarray,
        action: np.ndarray,
        reward: float,
        next_state: np.ndarray,
        done: bool,
        store_idx: int = 0,
    ) -> None:
        """Store one (s, a, r, s', done) transition."""
        self.buffer.add(state, action, reward, next_state, done)

    # ── gradient updates ──────────────────────────────────────────────────────

    def update(self) -> dict | None:
        """
        One SAC gradient step.

        Returns dict with losses, or None if buffer not ready.
        """
        if len(self.buffer) < self.batch_size:
            return None

        batch = self.buffer.sample(self.batch_size)
        states = torch.tensor(batch["states"], device=self.device)
        actions = torch.tensor(batch["actions"], device=self.device)
        rewards = torch.tensor(batch["rewards"], device=self.device)
        next_states = torch.tensor(batch["next_states"], device=self.device)
        dones = torch.tensor(batch["dones"], device=self.device)

        alpha = self.log_alpha.exp().detach()

        # ── Critic update ─────────────────────────────────────────────────────
        with torch.no_grad():
            next_actions, next_log_pi = self.actor(next_states)
            q1_tgt = self.q1_target(next_states, next_actions)
            q2_tgt = self.q2_target(next_states, next_actions)
            min_q_tgt = torch.min(q1_tgt, q2_tgt) - alpha * next_log_pi
            y = rewards + self.gamma * (1.0 - dones) * min_q_tgt
            # Clip targets to a plausible range (after reward_scale division).
            # With reward_scale=100, scaled Q-values should stay in [-50, +50] per step
            # and cumulative discounted Q in [-1000, +1000].
            y = y.clamp(-1000.0, 1000.0)

        q1_pred = self.q1(states, actions)
        q2_pred = self.q2(states, actions)
        critic_loss = F.mse_loss(q1_pred, y) + F.mse_loss(q2_pred, y)

        self.q1_opt.zero_grad()
        self.q2_opt.zero_grad()
        critic_loss.backward()
        nn.utils.clip_grad_norm_(self.q1.parameters(), 5.0)
        nn.utils.clip_grad_norm_(self.q2.parameters(), 5.0)
        self.q1_opt.step()
        self.q2_opt.step()

        # ── Actor update ──────────────────────────────────────────────────────
        new_actions, log_pi = self.actor(states)
        q1_new = self.q1(states, new_actions)
        q2_new = self.q2(states, new_actions)
        min_q_new = torch.min(q1_new, q2_new)

        actor_loss = (alpha * log_pi - min_q_new).mean()

        self.actor_opt.zero_grad()
        actor_loss.backward()
        nn.utils.clip_grad_norm_(self.actor.parameters(), 5.0)
        self.actor_opt.step()

        # ── Temperature update (skip if fixed_alpha is set) ───────────────────
        if self._fixed_alpha is None:
            alpha_loss = -(self.log_alpha * (log_pi + self.target_entropy).detach()).mean()
            self.alpha_opt.zero_grad()
            alpha_loss.backward()
            self.alpha_opt.step()
            self.alpha = self.log_alpha.exp().item()

        # ── Soft target update ────────────────────────────────────────────────
        self._soft_update(self.q1_target, self.q1)
        self._soft_update(self.q2_target, self.q2)

        self._step_count += 1

        return {
            "critic_loss": float(critic_loss.item()),
            "actor_loss": float(actor_loss.item()),
            "alpha": self.alpha,
        }

    def _soft_update(self, target: nn.Module, source: nn.Module) -> None:
        for tp, sp in zip(target.parameters(), source.parameters()):
            tp.data.copy_(self.tau * sp.data + (1.0 - self.tau) * tp.data)

    # ── persistence ───────────────────────────────────────────────────────────

    def save(self, path: str) -> None:
        torch.save({
            "actor": self.actor.state_dict(),
            "q1": self.q1.state_dict(),
            "q2": self.q2.state_dict(),
            "q1_target": self.q1_target.state_dict(),
            "q2_target": self.q2_target.state_dict(),
            "log_alpha": self.log_alpha.data,
            "actor_opt": self.actor_opt.state_dict(),
            "q1_opt": self.q1_opt.state_dict(),
            "q2_opt": self.q2_opt.state_dict(),
            "alpha_opt": self.alpha_opt.state_dict(),
            "step_count": self._step_count,
        }, path)

    def load(self, path: str) -> None:
        ckpt = torch.load(path, map_location=self.device)
        self.actor.load_state_dict(ckpt["actor"])
        self.q1.load_state_dict(ckpt["q1"])
        self.q2.load_state_dict(ckpt["q2"])
        self.q1_target.load_state_dict(ckpt["q1_target"])
        self.q2_target.load_state_dict(ckpt["q2_target"])
        self.log_alpha.data = ckpt["log_alpha"]
        self.alpha = self.log_alpha.exp().item()
        self.actor_opt.load_state_dict(ckpt["actor_opt"])
        self.q1_opt.load_state_dict(ckpt["q1_opt"])
        self.q2_opt.load_state_dict(ckpt["q2_opt"])
        self.alpha_opt.load_state_dict(ckpt["alpha_opt"])
        self._step_count = ckpt["step_count"]
