"""
Replenishment pipeline with 5-day lead time.

The pipeline tracks in-transit shipments and releases them to store
inventory when they arrive.

Assumptions:
- Lead time is deterministic: exactly lead_time_days days.
- Monday decision (day 0 of week) -> arrives day 5 (Saturday).
- Thursday decision (day 3 of week) -> arrives day 8 (Tuesday of next week).
- A delivery placed at day D arrives at day D + lead_time_days.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np


class ReplenishmentPipeline:
    """
    Tracks in-transit stock for a single store.

    The pipeline is indexed by (arrival_day, product_id).

    Parameters
    ----------
    n_products : int
    lead_time_days : int
    """

    def __init__(self, n_products: int, lead_time_days: int = 5) -> None:
        self.n_products = n_products
        self.lead_time_days = lead_time_days
        # in_transit[arrival_day] -> np.ndarray of shape (n_products,)
        self._in_transit: dict[int, np.ndarray] = defaultdict(
            lambda: np.zeros(n_products, dtype=int)
        )

    def place_order(self, quantities: np.ndarray, current_day: int) -> None:
        """
        Place a replenishment order that will arrive after lead_time_days.

        Parameters
        ----------
        quantities : np.ndarray, shape (n_products,)
        current_day : int
        """
        assert quantities.shape == (self.n_products,)
        arrival_day = current_day + self.lead_time_days
        self._in_transit[arrival_day] += quantities.astype(int)

    def receive_arrivals(self, current_day: int) -> np.ndarray:
        """
        Release stock that arrives on current_day.

        Returns
        -------
        arrived : np.ndarray, shape (n_products,)
            Units arriving today.
        """
        arrived = self._in_transit.pop(current_day, np.zeros(self.n_products, dtype=int))
        return arrived.copy()

    def total_in_transit(self) -> np.ndarray:
        """Sum of all in-transit stock across all future arrival days."""
        if not self._in_transit:
            return np.zeros(self.n_products, dtype=int)
        return sum(self._in_transit.values()).copy()

    def pipeline_buckets(
        self,
        current_day: int,
        buckets=((0, 2), (3, 5), (6, 999)),
    ) -> np.ndarray:
        """
        Returns shape (3, n_products): qty arriving in each time bucket from current_day.

        bucket (a, b) means arriving at day in [current_day+a, current_day+b].

        Parameters
        ----------
        current_day : int
            The current absolute day.
        buckets : tuple of (int, int) pairs
            Each pair (a, b) defines a bucket as arriving days in
            [current_day+a, current_day+b] inclusive.

        Returns
        -------
        result : np.ndarray, shape (len(buckets), n_products)
        """
        result = np.zeros((len(buckets), self.n_products), dtype=int)
        for arrival_day, qty in self._in_transit.items():
            offset = arrival_day - current_day
            for b_idx, (lo, hi) in enumerate(buckets):
                if lo <= offset <= hi:
                    result[b_idx] += qty
                    break
        return result

    def pipeline_snapshot(self) -> dict[int, np.ndarray]:
        """Return a copy of the in-transit dict (for state observation)."""
        return {day: qty.copy() for day, qty in self._in_transit.items()}

    def reset(self) -> None:
        """Clear all in-transit stock."""
        self._in_transit.clear()
