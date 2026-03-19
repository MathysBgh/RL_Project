"""
Stochastic demand model.

Demand per (store, product, day) is log-normal with:
  - a base rate set at episode init (product x store affinity)
  - a daily trend multiplier (fashion decay)
  - optional novelty boost for new products (decays over first few weeks)

Assumption: demand is independent across stores and products given the
            daily trend. No substitution / cannibalization in Phase 1.
"""

from __future__ import annotations

import numpy as np

from ..entities.store import Store
from ..entities.product import Product


class DemandModel:
    """
    Generates stochastic demand samples for a full episode.

    Parameters
    ----------
    stores : list[Store]
    products : list[Product]
        Both old and new. Demand for new products is scaled down until
        they are introduced (mid_season_step).
    cfg : dict
        Full config dict.
    rng : np.random.Generator
    """

    def __init__(
        self,
        stores: list[Store],
        products: list[Product],
        cfg: dict,
        rng: np.random.Generator,
    ) -> None:
        self.stores = stores
        self.products = products
        self.cfg = cfg
        self.rng = rng
        self._dcfg = cfg["demand"]
        self._n_weeks = cfg["episode"]["n_weeks"]

        # Pre-compute base demand rates: shape (n_stores, n_products)
        # These are weekly rates; sample_daily_demand divides by 7 internally.
        self._base_rates = self._compute_base_rates()

    def _compute_base_rates(self) -> np.ndarray:
        """Compute store-product base demand rates (mean units/week)."""
        n_s = len(self.stores)
        n_p = len(self.products)
        rates = np.zeros((n_s, n_p))

        for s_idx, store in enumerate(self.stores):
            store_scale = store.area_m2 / 50.0
            for p_idx, product in enumerate(self.products):
                trend_score = product.metadata.get("trend_score", 0.5)
                affinity = self.rng.uniform(0.5, 1.5)
                base = self._dcfg["base_mean"] * store_scale * affinity * (0.5 + trend_score)
                if product.is_new_product:
                    base *= self._dcfg["new_product_scale"]
                rates[s_idx, p_idx] = max(base, 0.01)

        return rates

    def sample_daily_demand(
        self,
        absolute_day: int,
        active_mask: np.ndarray,
    ) -> np.ndarray:
        """
        Sample demand for one day.

        Parameters
        ----------
        absolute_day : int
            Absolute day in the episode (0-indexed, 0..83).
        active_mask : np.ndarray of bool, shape (n_products,)
            True if product is currently in the catalogue.

        Returns
        -------
        demand : np.ndarray, shape (n_stores, n_products), int, non-negative
            Units demanded today. Zero for inactive products.
        """
        # Convert weekly base rate to daily rate
        daily_rates = self._base_rates / 7.0

        # Trend factor decays over season using absolute day as fractional week
        trend = self._dcfg["trend_factor"] ** (absolute_day / 7.0)
        sigma = self._dcfg["noise_std"]

        log_rates = np.log(daily_rates * trend + 1e-8)
        log_demand = log_rates + self.rng.normal(0, sigma, size=log_rates.shape)
        demand = np.round(np.exp(log_demand)).astype(int)
        demand = np.maximum(demand, 0)

        # Zero out inactive products
        demand[:, ~active_mask] = 0
        return demand

    # Keep backward-compatible alias for any code that still calls sample_week_demand
    def sample_week_demand(
        self,
        week: int,
        active_product_mask: np.ndarray,
    ) -> np.ndarray:
        """
        Backward-compatible weekly demand sampler.

        Calls sample_daily_demand using day = week * 7, then scales result by 7
        to approximate a weekly total from the daily model.
        """
        absolute_day = week * 7
        daily = self.sample_daily_demand(absolute_day, active_product_mask)
        return daily
