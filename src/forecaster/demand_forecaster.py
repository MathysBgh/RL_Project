"""
Online demand forecaster -- GRU that refines static demand priors using
observed sales within an episode.

Architecture:
  1. Prior encoder: MLP that converts static (hist_mean, hist_std) into the
     GRU's initial hidden state.  This gives the forecaster a Bayesian-style
     prior: at step 0 the prediction ≈ hist_mean, then observed sales
     gradually shift the hidden state toward the episode-specific rate.

  2. GRU core: processes one observation per decision step.
     Input per step: sales_norm (n_products) + on_hand_norm (n_products)
                     + step_frac (1).
     The GRU naturally accumulates evidence over time.

  3. Prediction head: maps hidden state to (pred_mean, pred_std) in raw
     weekly-demand units (same scale as hist_mean / hist_std).
     Both outputs use softplus to guarantee positivity.

Training (supervised, Phase 1):
  Run N episodes with random actions, record (sales_sequence, on_hand_sequence)
  per store. Ground-truth target = env._demand_model._base_rates (the
  episode-specific weekly demand rate).  Loss = time-weighted MSE so later
  predictions (with more data) are weighted more.

Usage (Phase 2, frozen):
  Wrap RetailEnv with ForecastEnvWrapper.  At each step the wrapper feeds
  the latest (sales, on_hand, step_frac) to the GRU, gets (pred_mean,
  pred_std), and replaces observation features 10-14 in-place.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim


class DemandForecaster(nn.Module):
    """
    GRU-based online demand estimator.

    Parameters
    ----------
    n_products : int
    hidden_size : int
        GRU hidden dimension.
    """

    def __init__(self, n_products: int, hidden_size: int = 64) -> None:
        super().__init__()
        self.n_products = n_products
        self.hidden_size = hidden_size

        # Input per GRU step: sales (n) + on_hand (n) + step_frac (1)
        self.input_size = 2 * n_products + 1

        # Prior encoder: (hist_mean_norm, hist_std_norm) -> h0
        self.prior_encoder = nn.Sequential(
            nn.Linear(2 * n_products, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),  # tanh matches GRU hidden range
        )

        # Recurrent core
        self.gru = nn.GRU(self.input_size, hidden_size, batch_first=True)

        # Prediction head -> (mean, std) in raw weekly units
        self.pred_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 2 * n_products),
        )

    # ------------------------------------------------------------------
    # Full-sequence forward (for training)
    # ------------------------------------------------------------------

    def forward(
        self,
        sales_seq: torch.Tensor,
        hist_mean: torch.Tensor,
        hist_std: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Process a full sequence and return predictions at every step.

        Parameters
        ----------
        sales_seq : (batch, seq_len, input_size)
            Per-step features: [sales/20, on_hand/50, step/23].
        hist_mean : (batch, n_products)
            Normalised prior mean (hist_mean / 10).
        hist_std : (batch, n_products)
            Normalised prior std (hist_std / 5).

        Returns
        -------
        pred_mean : (batch, seq_len, n_products)  -- raw weekly units
        pred_std  : (batch, seq_len, n_products)  -- raw weekly units
        """
        h0 = self.init_hidden(hist_mean, hist_std)
        output, _ = self.gru(sales_seq, h0)          # (B, T, H)
        raw = self.pred_head(output)                  # (B, T, 2*N)
        pred_mean = F.softplus(raw[:, :, : self.n_products])
        pred_std = F.softplus(raw[:, :, self.n_products :])
        return pred_mean, pred_std

    # ------------------------------------------------------------------
    # Step-by-step forward (for online inference in wrapper)
    # ------------------------------------------------------------------

    def init_hidden(
        self, hist_mean: torch.Tensor, hist_std: torch.Tensor
    ) -> torch.Tensor:
        """
        Build GRU initial hidden from the static prior.

        Parameters
        ----------
        hist_mean : (batch, n_products)  -- normalised (/10)
        hist_std  : (batch, n_products)  -- normalised (/5)

        Returns
        -------
        h0 : (1, batch, hidden_size)
        """
        prior = torch.cat([hist_mean, hist_std], dim=-1)
        return self.prior_encoder(prior).unsqueeze(0)

    def step(
        self,
        x: torch.Tensor,
        hidden: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        One-step GRU update (online inference).

        Parameters
        ----------
        x : (1, 1, input_size)
        hidden : (1, 1, hidden_size)

        Returns
        -------
        pred_mean : (1, n_products)
        pred_std  : (1, n_products)
        hidden    : (1, 1, hidden_size)
        """
        output, hidden = self.gru(x, hidden)
        raw = self.pred_head(output[:, -1, :])        # (1, 2*N)
        pred_mean = F.softplus(raw[:, : self.n_products])
        pred_std = F.softplus(raw[:, self.n_products :])
        return pred_mean, pred_std, hidden

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: str) -> None:
        torch.save(
            {
                "state_dict": self.state_dict(),
                "n_products": self.n_products,
                "hidden_size": self.hidden_size,
            },
            path,
        )

    @classmethod
    def load(cls, path: str, device: str = "cpu") -> "DemandForecaster":
        ckpt = torch.load(path, map_location=device)
        model = cls(ckpt["n_products"], ckpt["hidden_size"])
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        return model


# ======================================================================
# Data collection & supervised training helpers
# ======================================================================


def collect_forecaster_data(
    cfg: dict,
    stores,
    products,
    historical_sales,
    analog_sim,
    n_episodes: int = 3000,
    seed: int = 0,
) -> list[dict]:
    """
    Run episodes with random actions and record sales trajectories +
    ground-truth demand rates for supervised forecaster training.

    Returns list of dicts, one per episode:
        step_sales  : (24, n_stores, n_products)  int
        step_onhand : (24, n_stores, n_products)  int
        true_rates  : (n_stores, n_products)       float  -- weekly
        hist_mean   : (n_stores, n_products)       float
        hist_std    : (n_stores, n_products)       float
    """
    from ..scoring.analog_scorer import AnalogScorer
    from ..environment.retail_env import RetailEnv

    scorer = AnalogScorer(products, historical_sales, analog_sim)
    scorer.fit([s.store_id for s in stores])
    hist_stats = scorer.all_hist_stats([s.store_id for s in stores])

    rng = np.random.default_rng(seed)
    episodes = []

    for ep in range(n_episodes):
        env = RetailEnv(
            cfg,
            stores=stores,
            products=products,
            scorer=scorer,
            hist_stats=hist_stats,
            seed=seed + ep,
        )
        obs, _ = env.reset(seed=seed + ep)

        true_rates = env._demand_model._base_rates.copy()  # (S, P) weekly
        hm = env._hist_mean.copy()
        hs = env._hist_std.copy()

        step_sales = []
        step_onhand = []

        for _ in range(24):
            actions = [int(rng.integers(0, env.n_actions)) for _ in range(env.n_stores)]
            obs, _, done, _, info = env.step(actions)

            sales = np.array(info["sales"])  # (S, P)
            onhand = np.array(
                [inv._stock.copy() for inv in env._inventories]
            )  # (S, P)
            step_sales.append(sales)
            step_onhand.append(onhand)
            if done:
                break

        episodes.append(
            {
                "step_sales": np.array(step_sales),    # (24, S, P)
                "step_onhand": np.array(step_onhand),  # (24, S, P)
                "true_rates": true_rates,              # (S, P)
                "hist_mean": hm,                       # (S, P)
                "hist_std": hs,                        # (S, P)
            }
        )

        if (ep + 1) % 500 == 0 or ep == 0:
            print(f"  [collect] {ep + 1}/{n_episodes} episodes", flush=True)

    return episodes


def train_forecaster(
    episodes: list[dict],
    n_products: int,
    hidden_size: int = 64,
    n_epochs: int = 80,
    lr: float = 1e-3,
    batch_size: int = 128,
    device: str = "cpu",
    verbose: bool = True,
) -> DemandForecaster:
    """
    Supervised training of the DemandForecaster.

    Target: true episode-specific weekly demand rate per product.
    Loss: time-weighted MSE (later steps weighted more → more data = better).
    """
    dev = torch.device(device)

    # ---- Build tensors ------------------------------------------------
    all_seqs = []       # (N, 24, input_size)
    all_hist_mean = []  # (N, n_products)
    all_hist_std = []   # (N, n_products)
    all_targets = []    # (N, n_products)

    for ep in episodes:
        T = ep["step_sales"].shape[0]
        n_stores = ep["step_sales"].shape[1]
        for s in range(n_stores):
            seq = np.zeros((T, 2 * n_products + 1), dtype=np.float32)
            for t in range(T):
                sales_norm = ep["step_sales"][t, s].astype(np.float32) / 20.0
                onhand_norm = ep["step_onhand"][t, s].astype(np.float32) / 50.0
                step_frac = np.float32(t / 23.0)
                seq[t] = np.concatenate([sales_norm, onhand_norm, [step_frac]])
            all_seqs.append(seq)
            all_hist_mean.append(ep["hist_mean"][s].astype(np.float32) / 10.0)
            all_hist_std.append(ep["hist_std"][s].astype(np.float32) / 5.0)
            all_targets.append(ep["true_rates"][s].astype(np.float32))

    seqs_t = torch.tensor(np.array(all_seqs), device=dev)           # (N, 24, D)
    hm_t = torch.tensor(np.array(all_hist_mean), device=dev)        # (N, P)
    hs_t = torch.tensor(np.array(all_hist_std), device=dev)         # (N, P)
    tgt_t = torch.tensor(np.array(all_targets), device=dev)         # (N, P)

    N = seqs_t.shape[0]
    T = seqs_t.shape[1]

    # Time weights: linearly increasing 0.2 → 1.0
    time_w = torch.linspace(0.2, 1.0, T, device=dev).unsqueeze(0).unsqueeze(-1)

    # ---- Model + optimiser --------------------------------------------
    model = DemandForecaster(n_products, hidden_size).to(dev)
    opt = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_epochs, eta_min=lr * 0.1)

    best_loss = float("inf")
    best_state = None

    for epoch in range(n_epochs):
        perm = torch.randperm(N, device=dev)
        epoch_loss = 0.0
        n_batches = 0

        for i in range(0, N, batch_size):
            idx = perm[i : i + batch_size]
            b_seq = seqs_t[idx]
            b_hm = hm_t[idx]
            b_hs = hs_t[idx]
            b_tgt = tgt_t[idx]            # (B, P)

            pred_mean, pred_std = model(b_seq, b_hm, b_hs)  # (B, T, P)

            # Mean prediction loss (time-weighted)
            tgt_exp = b_tgt.unsqueeze(1).expand_as(pred_mean)
            loss_mean = (time_w * (pred_mean - tgt_exp) ** 2).mean()

            # Std regularisation: encourage pred_std ≈ 0.3 * true_rate
            # (rough log-normal approximation)
            target_std = 0.3 * tgt_exp
            loss_std = 0.1 * (time_w * (pred_std - target_std) ** 2).mean()

            loss = loss_mean + loss_std

            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()

            epoch_loss += loss.item()
            n_batches += 1

        scheduler.step()
        avg = epoch_loss / max(n_batches, 1)

        if avg < best_loss:
            best_loss = avg
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

        if verbose and (epoch % 5 == 0 or epoch == n_epochs - 1):
            print(f"[Forecaster] epoch {epoch:3d}/{n_epochs} | loss {avg:.6f} | best {best_loss:.6f}", flush=True)

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    if verbose:
        print(f"[Forecaster] training done — best loss {best_loss:.6f}")

    return model
