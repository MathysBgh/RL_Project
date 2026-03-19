"""
Inventory state management for a single store.

Tracks:
- on-hand stock per product
- weight usage
- sales, stockouts, and holding metrics per episode
- recent_sales since last reset_recent_sales() call

Assumption: inventory is tracked in integer units.
            Weight capacity is a hard constraint on order placement,
            not on arrivals (orders that exceed capacity on arrival
            are clipped -- this should not happen if allocator is correct).
"""

from __future__ import annotations

from collections import deque

import numpy as np

from ..entities.store import Store
from ..entities.product import Product


class StoreInventory:
    """
    On-hand inventory + metrics for one store.

    Parameters
    ----------
    store : Store
    products : list[Product]
    """

    def __init__(self, store: Store, products: list[Product]) -> None:
        self.store = store
        self.products = products
        self.n_products = len(products)
        self._weights = np.array([p.weight_kg for p in products])

        # On-hand stock, shape (n_products,)
        self._stock = np.zeros(self.n_products, dtype=int)

        # Recent sales since last reset_recent_sales() call
        self._recent_sales = np.zeros(self.n_products, dtype=int)

        # Rolling sales history: last 8 steps = 4 weeks (2 decisions/week)
        self._sales_history: deque = deque(maxlen=8)

        # Episode-level accumulators
        self.total_sales = np.zeros(self.n_products, dtype=int)
        self.total_stockouts = np.zeros(self.n_products, dtype=int)
        self.total_holding = np.zeros(self.n_products, dtype=int)

    # ── state queries ─────────────────────────────────────────────────────────

    @property
    def stock(self) -> np.ndarray:
        """Current on-hand stock, shape (n_products,)."""
        return self._stock.copy()

    @property
    def recent_sales(self) -> np.ndarray:
        """Sales since last reset_recent_sales() call, shape (n_products,)."""
        return self._recent_sales.copy()

    @property
    def weight_used_kg(self) -> float:
        """Current stock weight in kg."""
        return float(self._stock @ self._weights)

    @property
    def weight_free_kg(self) -> float:
        return max(0.0, self.store.capacity_kg - self.weight_used_kg)

    def max_units_receivable(self, product_idx: int) -> int:
        """Maximum additional units of product_idx that fit in store."""
        weight_per_unit = self._weights[product_idx]
        if weight_per_unit <= 0:
            return 0
        return int(self.weight_free_kg / weight_per_unit)

    # ── mutations ─────────────────────────────────────────────────────────────

    def archive_recent_sales(self) -> None:
        """Push current window sales to rolling history. Call after daily simulation."""
        self._sales_history.append(self._recent_sales.copy())

    @property
    def rolling_mean_sales(self) -> np.ndarray:
        """Mean sales per product over last 8 steps (4 weeks). Shape (n_products,)."""
        if not self._sales_history:
            return np.zeros(self.n_products, dtype=float)
        return np.mean(list(self._sales_history), axis=0)

    def reset_recent_sales(self) -> None:
        """Zero out the recent_sales accumulator."""
        self._recent_sales[:] = 0

    def receive_stock(self, quantities: np.ndarray) -> np.ndarray:
        """
        Add arriving stock, clipped by remaining capacity.

        Returns
        -------
        actually_received : np.ndarray, shape (n_products,)
        """
        assert quantities.shape == (self.n_products,)
        quantities = quantities.astype(int)

        # Clip to capacity (safety valve -- allocator should prevent overflow)
        actually_received = np.zeros(self.n_products, dtype=int)
        for i in range(self.n_products):
            if quantities[i] <= 0:
                continue
            space = self.max_units_receivable(i)
            recv = min(int(quantities[i]), space)
            self._stock[i] += recv
            actually_received[i] = recv

        return actually_received

    def fulfill_demand(self, demand: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Sell as much as available.

        Parameters
        ----------
        demand : np.ndarray, shape (n_products,)

        Returns
        -------
        sales : np.ndarray, shape (n_products,)
        stockouts : np.ndarray, shape (n_products,) -- unmet demand
        """
        assert demand.shape == (self.n_products,)
        demand = demand.astype(int)
        sales = np.minimum(self._stock, demand)
        stockouts = demand - sales
        self._stock -= sales

        # Update accumulators
        self.total_sales += sales
        self.total_stockouts += stockouts
        self.total_holding += self._stock  # holding measured after sales
        self._recent_sales += sales        # track recent-window sales

        return sales, stockouts

    def reset(self) -> None:
        self._stock[:] = 0
        self._recent_sales[:] = 0
        self._sales_history.clear()
        self.total_sales[:] = 0
        self.total_stockouts[:] = 0
        self.total_holding[:] = 0
