"""
DQN agent — improved architecture for beating the Forecast+SS baseline.

Improvements over vanilla DQN:
  1. Dueling architecture: separate Value and Advantage streams so the
     agent can learn state values independently of action advantages.
  2. LayerNorm after each hidden layer for stable training with varied
     feature scales (raw inventory counts vs normalized scores).
  3. N-step returns (default 3): better credit assignment across the
     24-step episode horizon — the agent sees reward consequences sooner.
  4. Cosine annealing LR scheduler: prevents overshooting late in training.
  5. Action masking: eliminates clearly suboptimal actions (e.g., no-replen
     when stock is low, deep stocking in last weeks of the season).
  6. Multiple gradient updates per environment step: extracts more learning
     from each transition.
  7. Soft target updates (Polyak averaging): smoother than hard copy.

The agent acts per-store: it receives one store's observation and
outputs one action index for that store. The shared policy across
stores is achieved by using the same network for all stores.

Epsilon schedule (cfg['rl']['epsilon_schedule']):
  List of [episode, epsilon] breakpoints for piecewise linear decay.
  Call agent.update_epsilon(ep) once per episode in the training loop.
  Falls back to step-based linear decay if epsilon_schedule is absent.
"""

from __future__ import annotations

from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from .replay_buffer import ReplayBuffer


class DuelingQNetwork(nn.Module):
    """
    Dueling DQN: shared feature layers split into Value and Advantage streams.

    Q(s, a) = V(s) + A(s, a) - mean(A(s, .))

    This lets the network learn which states are valuable independently of
    which action to take — critical when many actions have similar effects
    (e.g., depth=2 vs depth=3 when stock is already adequate).
    """

    def __init__(
        self,
        obs_dim: int,
        n_actions: int,
        hidden_dims: list[int],
        optimistic_init: float = 0.0,
    ) -> None:
        super().__init__()

        # Shared feature extractor with LayerNorm for stable training
        layers: list[nn.Module] = []
        in_dim = obs_dim
        for h in hidden_dims:
            layers += [nn.Linear(in_dim, h), nn.LayerNorm(h), nn.ReLU()]
            in_dim = h
        self.feature_net = nn.Sequential(*layers)

        # Value stream: state -> scalar V(s)
        self.value_head = nn.Sequential(
            nn.Linear(in_dim, in_dim // 2),
            nn.ReLU(),
            nn.Linear(in_dim // 2, 1),
        )

        # Advantage stream: state -> A(s, a) for each action
        adv_out = nn.Linear(in_dim // 2, n_actions)
        if optimistic_init != 0.0:
            nn.init.constant_(adv_out.bias, optimistic_init)
        self.advantage_head = nn.Sequential(
            nn.Linear(in_dim, in_dim // 2),
            nn.ReLU(),
            adv_out,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.feature_net(x)
        value = self.value_head(features)            # (batch, 1)
        advantage = self.advantage_head(features)    # (batch, n_actions)
        # Q = V + (A - mean(A)) — mean-centering ensures identifiability
        q = value + advantage - advantage.mean(dim=1, keepdim=True)
        return q


# Keep backward compatibility: alias for code that imports QNetwork
QNetwork = DuelingQNetwork


class NStepBuffer:
    """
    Collects transitions and emits n-step returns.

    Instead of storing (s, a, r, s', done) with 1-step reward,
    we accumulate n steps: R = r_0 + γ*r_1 + γ²*r_2 + ...
    and store (s_0, a_0, R, s_n, done_n).

    This gives the DQN a 3-step lookahead, dramatically improving
    credit assignment in a 24-step episode.
    """

    def __init__(self, n_steps: int, gamma: float) -> None:
        self.n_steps = n_steps
        self.gamma = gamma
        self._buffer: deque = deque(maxlen=n_steps)

    def add(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> tuple | None:
        """
        Add a transition. Returns an n-step transition if ready, else None.
        """
        self._buffer.append((state, action, reward, next_state, done))

        # If episode ends, flush all remaining transitions
        if done:
            return self._flush_one()

        # Otherwise, emit only when buffer is full
        if len(self._buffer) == self.n_steps:
            return self._flush_one()

        return None

    def flush_all(self) -> list[tuple]:
        """Flush all remaining transitions at episode end."""
        results = []
        while self._buffer:
            result = self._flush_one()
            if result is not None:
                results.append(result)
        return results

    def _flush_one(self) -> tuple | None:
        if not self._buffer:
            return None

        # Compute n-step discounted return
        n_step_return = 0.0
        for i in range(len(self._buffer) - 1, -1, -1):
            _, _, r, _, d = self._buffer[i]
            n_step_return = r + self.gamma * n_step_return * (1.0 - float(d))

        s0, a0, _, _, _ = self._buffer[0]
        _, _, _, s_n, d_n = self._buffer[-1]
        gamma_n = self.gamma ** len(self._buffer)

        self._buffer.popleft()
        return (s0, a0, n_step_return, s_n, d_n, gamma_n)

    def reset(self) -> None:
        self._buffer.clear()


class DQNAgent:
    """
    Improved Deep Q-Network agent.

    Key improvements:
      - Dueling architecture (V + A streams)
      - LayerNorm for training stability
      - N-step returns (default 3) for better credit assignment
      - Cosine LR scheduling
      - Soft target updates (Polyak averaging)
      - Action masking support
      - Multiple gradient updates per env step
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

        # N-step returns
        self.n_steps = int(rl.get("n_steps", 3))

        # Multiple gradient updates per environment step
        self.updates_per_step = int(rl.get("updates_per_step", 2))

        # Soft target update rate (Polyak averaging, τ)
        self.tau = float(rl.get("tau", 0.005))

        # Epsilon: piecewise schedule takes precedence over step-based decay
        self._epsilon_schedule = rl.get("epsilon_schedule", None)
        if self._epsilon_schedule is not None:
            self.epsilon = float(self._epsilon_schedule[0][1])
        else:
            self.epsilon = float(rl["epsilon_start"])

        self.online_net = DuelingQNetwork(
            obs_dim, n_actions, hidden_dims, optimistic_init
        ).to(self.device)
        self.target_net = DuelingQNetwork(
            obs_dim, n_actions, hidden_dims, optimistic_init
        ).to(self.device)
        self.target_net.load_state_dict(self.online_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(
            self.online_net.parameters(), lr=self.lr, eps=1e-8
        )

        # Cosine annealing LR scheduler
        n_episodes = int(rl.get("n_episodes_train", 1000))
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=n_episodes * 24,  # ~steps per episode × episodes
            eta_min=self.lr * 0.1,
        )

        self.loss_fn = nn.SmoothL1Loss()

        self.buffer = ReplayBuffer(
            capacity=rl["replay_buffer_size"],
            obs_dim=obs_dim,
            seed=seed,
        )

        # Per-store n-step buffers (created on demand)
        self._nstep_buffers: dict[int, NStepBuffer] = {}

        self._step_count = 0

    def _get_nstep_buffer(self, store_idx: int) -> NStepBuffer:
        if store_idx not in self._nstep_buffers:
            self._nstep_buffers[store_idx] = NStepBuffer(self.n_steps, self.gamma)
        return self._nstep_buffers[store_idx]

    # ── Action masking ────────────────────────────────────────────────────────

    def compute_action_mask(
        self, obs: np.ndarray, n_products: int, step: int
    ) -> np.ndarray | None:
        """
        Compute a boolean mask over actions. True = allowed, False = masked.

        Masking rules:
          - In the last 4 steps (weeks 11-12): block deep/very-deep depth (indices 3,4)
            to avoid leftover penalties.
          - If average gap > 5 units: block no-replenishment actions.
          - If average coverage_ratio > 1.5: block aggressive replenishment
            with deep depth to avoid overstocking.

        Parameters
        ----------
        obs : per-store observation vector
        n_products : number of products
        step : current decision step (0..23)
        """
        cfg = self.cfg["action"]
        width_bins = cfg["width_bins"]
        depth_bins = cfg["depth_bins"]
        rep_bins = cfg["replenishment_bins"]
        use_markdown = cfg.get("use_markdown", False)
        mk_bins = 2 if use_markdown else 1

        mask = np.ones(self.n_actions, dtype=bool)

        # Extract enriched features from obs
        # Per-product features start at index 7, with 15 features per product
        prod_start = 7
        features_per_prod = 15

        # Collect gap and coverage_ratio across products
        gaps = []
        coverage_ratios = []
        for p in range(n_products):
            base = prod_start + p * features_per_prod
            if base + 14 >= len(obs):
                break
            active = obs[base + 2]  # active_flag
            if active < 0.5:
                continue
            gap_norm = obs[base + 13]       # gap / 15.0, clipped to [0,1]
            cov_ratio = obs[base + 14]      # coverage_ratio / 2.0, clipped to [0,1]
            gaps.append(gap_norm * 15.0)
            coverage_ratios.append(cov_ratio * 2.0)

        avg_gap = float(np.mean(gaps)) if gaps else 0.0
        avg_cov = float(np.mean(coverage_ratios)) if coverage_ratios else 0.0

        for a in range(self.n_actions):
            # Decode action
            idx = a
            mk = idx % mk_bins
            idx //= mk_bins
            rep = idx % rep_bins
            idx //= rep_bins
            depth = idx % depth_bins
            width = idx // depth_bins

            # Rule 1: Last 4 steps → block deep depth (3, 4) to avoid leftovers
            if step >= 20 and depth >= 3:
                mask[a] = False

            # Rule 2: Large gap → block no-replenishment (rep=0)
            if avg_gap > 3.0 and rep == 0:
                mask[a] = False

            # Rule 3: Already well-stocked → block aggressive + deep
            if avg_cov > 1.3 and rep == 2 and depth >= 3:
                mask[a] = False

        # Ensure at least one action is allowed
        if not mask.any():
            mask[:] = True

        return mask

    # ── RL interface ──────────────────────────────────────────────────────────

    def select_action(
        self,
        obs: np.ndarray,
        training: bool = True,
        action_mask: np.ndarray | None = None,
    ) -> int:
        """ε-greedy action selection with optional action masking."""
        if training and self.rng.random() < self.epsilon:
            if action_mask is not None:
                valid = np.where(action_mask)[0]
                return int(self.rng.choice(valid))
            return int(self.rng.integers(0, self.n_actions))

        with torch.no_grad():
            x = torch.tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
            q_vals = self.online_net(x).squeeze(0)

            if action_mask is not None:
                # Set masked actions to very low Q-value
                mask_tensor = torch.tensor(
                    action_mask, dtype=torch.bool, device=self.device
                )
                q_vals[~mask_tensor] = -1e9

            return int(q_vals.argmax().item())

    def store_transition(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
        store_idx: int = 0,
    ) -> None:
        """Store transition through n-step buffer, then into replay buffer."""
        nstep_buf = self._get_nstep_buffer(store_idx)
        result = nstep_buf.add(state, action, reward, next_state, done)
        if result is not None:
            s0, a0, n_step_return, s_n, d_n, gamma_n = result
            self.buffer.add(s0, a0, n_step_return, s_n, d_n)

        # If episode done, flush remaining n-step transitions
        if done:
            remaining = nstep_buf.flush_all()
            for s0, a0, n_step_return, s_n, d_n, gamma_n in remaining:
                self.buffer.add(s0, a0, n_step_return, s_n, d_n)
            nstep_buf.reset()

    def update(self) -> float | None:
        """
        Sample batches and do multiple gradient steps.

        Returns average loss value (float) or None if buffer not ready.
        """
        if len(self.buffer) < self.batch_size:
            return None

        total_loss = 0.0
        for _ in range(self.updates_per_step):
            loss = self._single_update()
            total_loss += loss

        return total_loss / self.updates_per_step

    def _single_update(self) -> float:
        """One gradient step on a sampled batch."""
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
            # For n-step returns, gamma^n is already folded into the stored return,
            # but we still discount the bootstrap term by gamma^n.
            # Since n varies per transition, we use gamma^n_steps as approximation
            # (exact for non-terminal, slightly off for truncated n-step at episode end).
            gamma_n = self.gamma ** self.n_steps
            targets = rewards + gamma_n * next_q * (1.0 - dones)

        loss = self.loss_fn(q_values, targets)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online_net.parameters(), max_norm=10.0)
        self.optimizer.step()
        self.scheduler.step()

        self._step_count += 1

        # Step-based epsilon decay only when no episode schedule is defined
        if self._epsilon_schedule is None:
            decay_frac = min(1.0, self._step_count / self.epsilon_decay_steps)
            self.epsilon = self.cfg["rl"]["epsilon_start"] + decay_frac * (
                self.epsilon_end - self.cfg["rl"]["epsilon_start"]
            )

        # Soft target update (Polyak averaging) — smoother than hard copy
        self._soft_update_target()

        return float(loss.item())

    def _soft_update_target(self) -> None:
        """Polyak averaging: target = τ*online + (1-τ)*target."""
        for tp, op in zip(
            self.target_net.parameters(), self.online_net.parameters()
        ):
            tp.data.copy_(self.tau * op.data + (1.0 - self.tau) * tp.data)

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
            "scheduler": self.scheduler.state_dict(),
            "step_count": self._step_count,
            "epsilon": self.epsilon,
        }, path)

    def load(self, path: str) -> None:
        ckpt = torch.load(path, map_location=self.device)
        self.online_net.load_state_dict(ckpt["online_net"])
        self.target_net.load_state_dict(ckpt["target_net"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
        if "scheduler" in ckpt:
            self.scheduler.load_state_dict(ckpt["scheduler"])
        self._step_count = ckpt["step_count"]
        self.epsilon = ckpt["epsilon"]
