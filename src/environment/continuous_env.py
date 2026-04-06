"""
ContinuousRetailEnv — wrapper that accepts per-product quantity actions directly,
bypassing the discrete DeterministicAllocator.

This allows SAC (and any continuous-action agent) to specify exact replenishment
quantities for each product, matching the granularity of the Forecast+SS baseline
which also injects quantities directly into the pipeline.

Action interface:
  actions_per_store : list of np.ndarray, length n_stores
      Each element has shape (n_products,), dtype float, values in [0, max_order].
      Values are clipped, rounded to int, and capacity-clipped before placing.

The env reuses RetailEnv._step_no_order() (already present) which simulates days
without placing new orders, then charges order cost manually — same pattern as
ForecastSafetyStockBaseline.

ForecastEnvWrapper composes on top of this wrapper without any changes:
  env = ForecastEnvWrapper(ContinuousRetailEnv(base_env, max_order), forecaster)
"""

from __future__ import annotations

import numpy as np


class ContinuousRetailEnv:
    """
    Wraps RetailEnv to accept continuous per-product quantity actions.

    Parameters
    ----------
    env : RetailEnv
        Base environment.
    max_order : float
        Hard ceiling on units ordered per product per decision step.
        Used only as a safety clip; the agent learns the right scale.
    """

    def __init__(self, env, max_order: float = 30.0) -> None:
        self.env = env
        self.max_order = max_order

    # ── Delegate attribute access to base env ─────────────────────────────────

    def __getattr__(self, name):
        return getattr(self.env, name)

    # ── Gymnasium-style API ───────────────────────────────────────────────────

    def reset(self, **kwargs):
        return self.env.reset(**kwargs)

    def step(self, actions_per_store):
        """
        Execute one decision step with continuous per-product quantity actions.

        Parameters
        ----------
        actions_per_store : list[np.ndarray], length n_stores
            Each array has shape (n_products,), values in [0, max_order].

        Returns
        -------
        obs, reward, terminated, truncated, info
            Same format as RetailEnv.step().
            info["store_rewards"] adjusted for order costs.
        """
        unit_order_cost = self.env._rcfg.get("unit_order_cost", 0.5)
        weights = np.array([p.weight_kg for p in self.env.products])

        order_quantities = []
        for s_idx, qtys_float in enumerate(actions_per_store):
            # 1. Clip to [0, max_order] and round to int
            qtys = np.clip(np.asarray(qtys_float, dtype=np.float32), 0.0, self.max_order)
            qtys = np.round(qtys).astype(int)

            # 2. Capacity clip: don't exceed free kg space
            qtys = self._clip_to_capacity(qtys, s_idx, weights)

            # 3. Inject directly into pipeline (same as FSS baseline)
            self.env._pipelines[s_idx].place_order(qtys, self.env._current_day)
            order_quantities.append(qtys)

        # 4. Simulate days without re-placing orders
        obs, reward, terminated, truncated, info = self.env._step_no_order()

        # 5. Charge order cost per store (not done by _step_no_order)
        total_order_cost = 0.0
        store_rewards = list(info.get("store_rewards", [0.0] * self.env.n_stores))
        for s_idx, qtys in enumerate(order_quantities):
            cost = float(qtys.sum()) * unit_order_cost
            store_rewards[s_idx] -= cost
            total_order_cost += cost

        reward -= total_order_cost
        info["store_rewards"] = store_rewards

        return obs, reward, terminated, truncated, info

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _clip_to_capacity(
        self,
        quantities: np.ndarray,
        store_idx: int,
        weights: np.ndarray,
    ) -> np.ndarray:
        """
        Proportionally scale down orders so arriving stock fits in the store.

        Budget = capacity_kg - current_on_hand_kg.
        """
        store = self.env.stores[store_idx]
        on_hand = self.env._inventories[store_idx]._stock
        current_weight = float(on_hand @ weights)
        budget_kg = max(0.0, store.capacity_kg - current_weight)

        order_weight = float(quantities @ weights)
        if order_weight <= budget_kg or order_weight == 0:
            return quantities

        scale = budget_kg / order_weight
        return np.floor(quantities * scale).astype(int)
