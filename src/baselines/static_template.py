"""
Baseline 3 — Static Template.

Policy: use a fixed, pre-defined assortment template for all stores.
Select the top-K products by global historical sales volume,
set fixed order quantities at season start, no replenishment.

This represents the naive "corporate template" approach common in retail.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..environment.retail_env import RetailEnv


class StaticTemplateBaseline:
    """
    Fixed assortment baseline: orders a predetermined template at week 0,
    never replenishes.

    Parameters
    ----------
    env : RetailEnv
    historical_sales : pd.DataFrame
        Columns: store_id, product_id, week, units_sold
    initial_fill_fraction : float
        Fill store capacity to this fraction at episode start.
    """

    def __init__(
        self,
        env: RetailEnv,
        historical_sales: pd.DataFrame,
        initial_fill_fraction: float = 0.7,
    ) -> None:
        self.env = env
        self.initial_fill_fraction = initial_fill_fraction

        # Compute global ranking: sum sales across all stores/weeks
        global_sales = (
            historical_sales
            .groupby("product_id")["units_sold"]
            .sum()
            .sort_values(ascending=False)
        )
        self._ranked_product_ids = list(global_sales.index)

    def _initial_order(self, store_idx: int) -> np.ndarray:
        """Compute initial order quantities for a store."""
        store = self.env.stores[store_idx]
        n = len(self.env.products)
        quantities = np.zeros(n, dtype=int)

        n_models = store.max_models
        weights = np.array([p.weight_kg for p in self.env.products])
        capacity_budget = store.capacity_kg * self.initial_fill_fraction

        product_id_to_idx = {p.product_id: i for i, p in enumerate(self.env.products)}

        # Select top-N_models old products (new products not yet available)
        old_ranked = [
            pid for pid in self._ranked_product_ids
            if pid in product_id_to_idx
            and not self.env.products[product_id_to_idx[pid]].is_new_product
        ][:n_models]

        if not old_ranked:
            return quantities

        # Distribute budget equally across selected models
        per_model_budget_kg = capacity_budget / len(old_ranked)
        for pid in old_ranked:
            idx = product_id_to_idx[pid]
            w = weights[idx]
            qty = max(1, int(per_model_budget_kg / w)) if w > 0 else 0
            quantities[idx] = qty

        return quantities

    def evaluate(self, n_episodes: int = 10, seed: int = 0) -> dict:
        """Run n_episodes. Orders only at week 0, no replenishment after."""
        rewards = []
        for ep in range(n_episodes):
            obs, _ = self.env.reset(seed=seed + ep)
            done = False
            ep_reward = 0.0
            week = 0

            while not done:
                if week == 0:
                    # Place initial orders, bypass RL action
                    for s_idx in range(self.env.n_stores):
                        qtys = self._initial_order(s_idx)
                        self.env._pipelines[s_idx].place_order(qtys, self.env._current_day)
                    obs, reward, terminated, truncated, info = self.env._step_no_order()
                else:
                    obs, reward, terminated, truncated, info = self.env._step_no_order()

                ep_reward += reward
                done = terminated or truncated
                week += 1

            rewards.append(ep_reward)
        return {
            "mean_reward": float(np.mean(rewards)),
            "std_reward": float(np.std(rewards)),
            "rewards": rewards,
        }
