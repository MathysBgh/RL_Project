"""
Toy environment — 1 store, 5 products, 12 weeks, tabular Q-learning compatible.

Observation: discretized inventory levels per product + week
Action: (depth_regime per product) × replenishment_intensity
        Simplified: one action that sets the target stock level bin for all products.

This is intentionally minimal — just enough to verify tabular Q-learning works
end-to-end before scaling to the full environment.

Observation discretization:
  - week: 0..n_weeks-1
  - total_stock_bin: {empty, low, medium, high} = {0,1,2,3}
    (sum of stock / capacity_kg, binned into 4 levels)

State: (week, total_stock_bin) — 12 × 4 = 48 states
Action: {reorder_none, reorder_light, reorder_heavy} — 3 actions
"""

from __future__ import annotations

import numpy as np
from typing import Any


class ToyEnv:
    """
    Minimal retail toy environment.

    Observation: (week, stock_bin) — integers, suitable for tabular Q-table.
    Action: 0=no_replenishment, 1=light_replenishment, 2=heavy_replenishment

    Parameters
    ----------
    cfg : dict
    seed : int | None
    """

    N_STOCK_BINS = 4                         # empty / low / medium / high
    N_ACTIONS = 3                            # none / light / heavy

    def __init__(self, cfg: dict, seed: int | None = None) -> None:
        self.cfg = cfg
        self.seed = seed if seed is not None else cfg.get("seed", 0)
        self.rng = np.random.default_rng(self.seed)

        self.n_weeks: int = cfg["episode"]["n_weeks"]
        self.n_products: int = cfg["products"]["n_initial"]
        capacity_kg: float = cfg["stores"]["capacity_kg"]
        weight: float = cfg["products"].get("weight_min_kg", 0.5)

        self.capacity_units: int = int(capacity_kg / weight)
        self._dcfg = cfg["demand"]
        self._rcfg = cfg["reward"]

        # Replenishment levels: fraction of capacity to order
        self._reorder_fractions = [0.0, 0.3, 0.7]

        # State
        self._week: int = 0
        self._stock: np.ndarray = np.zeros(self.n_products, dtype=int)
        self._done: bool = True

        # Observation shape
        self.n_states = self.n_weeks * self.N_STOCK_BINS
        self.n_actions = self.N_ACTIONS

    # ── API ───────────────────────────────────────────────────────────────────

    def reset(self, seed: int | None = None) -> tuple[int, dict]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self._week = 0
        self._done = False
        # Start with half capacity
        units_per_product = self.capacity_units // (2 * self.n_products)
        self._stock[:] = max(units_per_product, 1)
        return self._obs(), {}

    def step(self, action: int) -> tuple[int, float, bool, bool, dict]:
        """
        Execute one week.

        Returns
        -------
        obs : int  — flat state index
        reward : float
        terminated : bool
        truncated : bool
        info : dict
        """
        assert not self._done, "Call reset() before step()."
        assert 0 <= action < self.N_ACTIONS

        # ── Replenishment ─────────────────────────────────────────────────────
        # Simplified: order arrives immediately (no lead time in toy env)
        reorder_frac = self._reorder_fractions[action]
        total_capacity = self.capacity_units
        current_total = int(self._stock.sum())
        gap = max(0, total_capacity - current_total)
        reorder_qty = int(gap * reorder_frac)
        per_product_order = reorder_qty // self.n_products

        self._stock += per_product_order
        # Clip to capacity
        if self._stock.sum() > total_capacity:
            excess = self._stock.sum() - total_capacity
            self._stock -= excess // self.n_products

        # ── Demand ───────────────────────────────────────────────────────────
        demand = self._sample_demand()
        sales = np.minimum(self._stock, demand)
        stockouts = demand - sales
        self._stock -= sales

        # ── Reward ───────────────────────────────────────────────────────────
        margin = self._rcfg["price_mean"] - self._rcfg["cost_mean"]
        revenue = float(sales.sum()) * margin
        stockout_pen = float(stockouts.sum()) * self._rcfg["stockout_penalty"]
        holding = float(self._stock.sum()) * self._rcfg["holding_cost"]
        reward = revenue + stockout_pen + holding

        self._week += 1
        terminated = self._week >= self.n_weeks
        self._done = terminated

        info = {
            "week": self._week - 1,
            "sales": int(sales.sum()),
            "stockouts": int(stockouts.sum()),
            "stock": int(self._stock.sum()),
        }
        return self._obs(), reward, terminated, False, info

    # ── helpers ───────────────────────────────────────────────────────────────

    def _obs(self) -> int:
        """Return flat state index: week * N_STOCK_BINS + stock_bin."""
        stock_frac = self._stock.sum() / max(self.capacity_units, 1)
        stock_bin = min(int(stock_frac * self.N_STOCK_BINS), self.N_STOCK_BINS - 1)
        week = min(self._week, self.n_weeks - 1)
        return week * self.N_STOCK_BINS + stock_bin

    def _sample_demand(self) -> np.ndarray:
        mu = self._dcfg["base_mean"]
        sigma = self._dcfg["noise_std"]
        raw = self.rng.lognormal(np.log(max(mu, 0.01)), sigma, size=self.n_products)
        return np.maximum(np.round(raw).astype(int), 0)
