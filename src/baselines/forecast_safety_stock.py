"""
Baseline 2 — Forecast + Safety Stock.

Policy: estimate weekly demand per product from historical data,
maintain a safety stock buffer, replenish to reach target level.

Target stock = forecast_weeks * mean_demand + safety_factor * std_demand

This is a simple (s, S) inventory policy applied per product.

IMPORTANT — information advantage over the RL agent:
  This baseline has access to per-(store, product) demand statistics derived
  from historical_sales (pre-season ground-truth mean and std demand). The RL
  agent observes none of this; it only sees recent_sales accumulated within the
  current episode. As a result, this is a **strong benchmark that is not
  information-matched** with the RL policy. A higher reward for this baseline
  over DQN should not be interpreted as evidence that RL cannot learn a good
  policy — it partly reflects privileged demand knowledge.

Assumption: no RL action decoding needed — this baseline bypasses
the allocator and computes quantities directly.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..environment.retail_env import RetailEnv
from ..entities.product import Product


class ForecastSafetyStockBaseline:
    """
    (s, S) inventory policy baseline.

    Parameters
    ----------
    env : RetailEnv
    historical_sales : pd.DataFrame
        Columns: store_id, product_id, week, units_sold
    forecast_weeks : int
        How many weeks of demand to target in stock.
    safety_factor : float
        Multiplier on demand std for safety stock (z-score).
    replenishment_intensity : float
        Fraction of the gap to fill each week (1.0 = fill fully).
    """

    def __init__(
        self,
        env: RetailEnv,
        historical_sales: pd.DataFrame,
        forecast_weeks: int = 2,
        safety_factor: float = 1.5,
        replenishment_intensity: float = 1.0,
    ) -> None:
        self.env = env
        self.forecast_weeks = forecast_weeks
        self.safety_factor = safety_factor
        self.intensity = replenishment_intensity

        # Compute per-(store, product) demand statistics
        self._compute_demand_stats(historical_sales)

    def _compute_demand_stats(self, historical_sales: pd.DataFrame) -> None:
        """Compute mean and std weekly demand per store and product."""
        stats = (
            historical_sales
            .groupby(["store_id", "product_id"])["units_sold"]
            .agg(["mean", "std"])
            .reset_index()
            .fillna(0)
        )
        self._stats = stats.set_index(["store_id", "product_id"])

    def _target_stock(self, store_id: int, product_id: int) -> int:
        """Target stock level for a given (store, product)."""
        try:
            row = self._stats.loc[(store_id, product_id)]
            mean_d = float(row["mean"])
            std_d = float(row["std"])
        except KeyError:
            mean_d, std_d = 2.0, 1.0  # fallback for new products

        target = self.forecast_weeks * mean_d + self.safety_factor * std_d
        return max(1, int(np.ceil(target)))

    def act_for_store(
        self,
        store_idx: int,
        on_hand: np.ndarray,
        in_transit: np.ndarray,
        active_mask: np.ndarray,
    ) -> np.ndarray:
        """Compute replenishment quantities for one store."""
        n = len(self.env.products)
        quantities = np.zeros(n, dtype=int)
        store = self.env.stores[store_idx]

        for p_idx, product in enumerate(self.env.products):
            if not active_mask[p_idx]:
                continue
            target = self._target_stock(store.store_id, product.product_id)
            coverage = int(on_hand[p_idx]) + int(in_transit[p_idx])
            gap = max(0, target - coverage)
            quantities[p_idx] = int(np.ceil(gap * self.intensity))

        # Clip to capacity
        weights = np.array([p.weight_kg for p in self.env.products])
        current_weight = float(on_hand @ weights)
        budget_kg = max(0.0, store.capacity_kg - current_weight)
        order_weight = float(quantities @ weights)
        if order_weight > budget_kg and order_weight > 0:
            quantities = np.floor(quantities * (budget_kg / order_weight)).astype(int)

        return quantities

    def evaluate(self, n_episodes: int = 10, seed: int = 0) -> dict:
        """Run n_episodes and return average episode reward."""
        unit_order_cost = self.env._rcfg.get("unit_order_cost", 0.5)
        rewards = []
        for ep in range(n_episodes):
            obs, _ = self.env.reset(seed=seed + ep)
            done = False
            ep_reward = 0.0
            while not done:
                # Build per-store quantities directly and inject via env internals
                all_quantities = []
                for s_idx in range(self.env.n_stores):
                    on_hand = self.env._inventories[s_idx].stock
                    in_transit = self.env._pipelines[s_idx].total_in_transit()
                    qtys = self.act_for_store(
                        s_idx, on_hand, in_transit, self.env._active_mask
                    )
                    all_quantities.append(qtys)

                # Place orders directly into pipeline (bypass RL action encoding)
                for s_idx, qtys in enumerate(all_quantities):
                    self.env._pipelines[s_idx].place_order(qtys, self.env._current_day)

                # Step with no-op actions (replenishment already placed)
                # We use a patched step that skips order placement
                obs, reward, terminated, truncated, info = self.env._step_no_order()

                # Charge unit_order_cost (env.step charges it, _step_no_order does not)
                order_cost = sum(float(q.sum()) for q in all_quantities) * unit_order_cost
                ep_reward += reward - order_cost
                done = terminated or truncated
            rewards.append(ep_reward)
        return {
            "mean_reward": float(np.mean(rewards)),
            "std_reward": float(np.std(rewards)),
            "rewards": rewards,
        }
