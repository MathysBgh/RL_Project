"""
Environment wrapper that augments RetailEnv observations with online
demand forecasts from a pre-trained GRU forecaster.

At each decision step the wrapper:
  1. Extracts per-store sales and on-hand from the step's info / env internals.
  2. Feeds (sales_norm, onhand_norm, step_frac) to the GRU (one step update).
  3. Receives (pred_mean, pred_std) — episode-specific demand estimates.
  4. Replaces observation features 10-14 per product IN-PLACE:
       10: hist_mean_norm  → forecast_mean_norm
       11: hist_std_norm   → forecast_std_norm
       12: target_stock_norm  (recomputed from forecast)
       13: gap_norm           (recomputed from forecast)
       14: coverage_ratio_norm (recomputed from forecast)

This keeps obs_size unchanged → the DQN architecture is fully reusable.
The DQN now receives *adaptive* demand info instead of the static prior,
closing the information gap with the Forecast+SS baseline.
"""

from __future__ import annotations

import numpy as np
import torch

from ..forecaster.demand_forecaster import DemandForecaster


class ForecastEnvWrapper:
    """
    Wraps a RetailEnv with an online demand forecaster.

    Parameters
    ----------
    env : RetailEnv
    forecaster : DemandForecaster
        Pre-trained, used in eval mode (frozen weights).
    device : str
    """

    def __init__(self, env, forecaster: DemandForecaster, device: str = "cpu"):
        self.env = env
        self.forecaster = forecaster
        self.device = torch.device(device)
        self.forecaster.to(self.device)
        self.forecaster.eval()

        # Per-store GRU hidden states — initialised in reset()
        self._hidden: dict[int, torch.Tensor] = {}

    # ── Delegate all attribute access to the wrapped env ────────────────

    def __getattr__(self, name):
        # Called only when 'name' is NOT found on self directly.
        return getattr(self.env, name)

    # ── Gymnasium-style API ─────────────────────────────────────────────

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)

        # Build initial hidden states from the static prior
        with torch.no_grad():
            for s in range(self.env.n_stores):
                hm = torch.tensor(
                    self.env._hist_mean[s].astype(np.float32) / 10.0,
                    device=self.device,
                ).unsqueeze(0)
                hs = torch.tensor(
                    self.env._hist_std[s].astype(np.float32) / 5.0,
                    device=self.device,
                ).unsqueeze(0)
                self._hidden[s] = self.forecaster.init_hidden(hm, hs)

        # First observation keeps static features (no sales observed yet)
        return obs, info

    def step(self, actions):
        obs, reward, terminated, truncated, info = self.env.step(actions)

        # Extract sales and on-hand AFTER the step
        sales = np.array(info["sales"])  # (n_stores, n_products)
        onhand = np.array(
            [inv._stock.copy() for inv in self.env._inventories]
        )  # (n_stores, n_products)

        step_frac = np.float32((self.env._step - 1) / 23.0)  # _step already incremented

        with torch.no_grad():
            for s in range(self.env.n_stores):
                # Build GRU input: (1, 1, 2*P+1)
                sales_norm = sales[s].astype(np.float32) / 20.0
                onhand_norm = onhand[s].astype(np.float32) / 50.0
                x = np.concatenate([sales_norm, onhand_norm, [step_frac]])
                x_t = (
                    torch.tensor(x, dtype=torch.float32, device=self.device)
                    .unsqueeze(0)
                    .unsqueeze(0)
                )

                pred_mean, pred_std, self._hidden[s] = self.forecaster.step(
                    x_t, self._hidden[s]
                )

                # Replace features 10-14 in the observation
                obs = self._replace_features(
                    obs,
                    store_idx=s,
                    pred_mean=pred_mean[0].cpu().numpy(),
                    pred_std=pred_std[0].cpu().numpy(),
                )

        return obs, reward, terminated, truncated, info

    # ── Feature replacement ────────────────────────────────────────────

    def _replace_features(
        self,
        obs: np.ndarray,
        store_idx: int,
        pred_mean: np.ndarray,
        pred_std: np.ndarray,
    ) -> np.ndarray:
        """
        Replace per-product features 10-14 with forecast-based values.

        obs layout per store (obs_size = 7 + 15*n_products):
          [0:7]   global / store features
          for each product p (0..n_products-1):
            base = 7 + p*15
            [base+0]  on_hand_norm
            [base+1]  recent_sales_norm
            [base+2]  active_flag
            ...
            [base+10] hist_mean_norm   → forecast_mean_norm
            [base+11] hist_std_norm    → forecast_std_norm
            [base+12] target_stock_norm → recomputed
            [base+13] gap_norm          → recomputed
            [base+14] coverage_ratio_norm → recomputed
        """
        obs = obs.copy()
        per_store = self.env.obs_size
        base_store = store_idx * per_store
        n_products = self.env.n_products

        safety_factor = self.env.cfg.get("allocator", {}).get("safety_factor", 1.5)
        forecast_weeks = 2.0

        for p in range(n_products):
            p_base = base_store + 7 + p * 15

            fm = float(pred_mean[p])
            fs = float(pred_std[p])

            # Feature 10: forecast mean (normalised same as hist_mean)
            obs[p_base + 10] = np.clip(fm / 10.0, 0.0, 1.0)
            # Feature 11: forecast std
            obs[p_base + 11] = np.clip(fs / 5.0, 0.0, 1.0)

            # Recompute target_stock from forecast
            active = float(obs[p_base + 2])
            target = forecast_weeks * fm + safety_factor * fs
            target = max(target, 1.0) * active

            # De-normalise on_hand and pipeline from obs
            on_hand = float(obs[p_base + 0]) * 50.0
            pipe_0_2 = float(obs[p_base + 6]) * 30.0
            pipe_3_5 = float(obs[p_base + 7]) * 30.0
            coverage = on_hand + pipe_0_2 + pipe_3_5

            gap = max(0.0, target - coverage)
            safe_target = max(target, 1e-8)
            cov_ratio = coverage / safe_target if target > 0 else 0.0

            # Feature 12-14: recomputed from forecast
            obs[p_base + 12] = np.clip(target / 20.0, 0.0, 1.0)
            obs[p_base + 13] = np.clip(gap / 15.0, 0.0, 1.0)
            obs[p_base + 14] = np.clip(cov_ratio, 0.0, 2.0) / 2.0

        return obs

    # ── Convenience (mirror RetailEnv interface) ────────────────────────

    def observation_space_size(self) -> int:
        return self.env.observation_space_size()

    def action_space_size(self) -> int:
        return self.env.action_space_size()
