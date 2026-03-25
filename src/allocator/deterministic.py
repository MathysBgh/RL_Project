"""
Deterministic allocator -- converts high-level RL action into per-product quantities.

Input:
  - product scores (from Module A)
  - high-level action: {width_target, depth, replenishment, markdown}
  - store constraints: capacity_kg, max_models
  - warehouse stock (simplified: infinite in Phase 1)
  - current on-hand inventory
  - in-transit pipeline (uses pipeline_buckets for reliable coverage)

Output:
  - quantities: np.ndarray, shape (n_products,)
    Units to order for each product this decision step.

Algorithm:
  1. Determine number of active models = f(width_target, store.max_models)
  2. Select top-K products by score (among active products)
  3. For each selected product, compute target stock = f(depth)
  4. soon_arriving = pipeline_0_2 + pipeline_3_5 (reliable coverage within 5 days)
     gap = max(0, target - on_hand - soon_arriving)
     Replenishment qty = gap * replenishment_intensity
  5. Clip orders to respect kg capacity

Assumptions:
  - Warehouse has infinite stock in Phase 1 (no warehouse constraint).
  - Replenishment intensity scales the gap-fill fraction: 0.0, 0.5, 1.0.
  - Depth targets are expressed as multiples of expected weekly demand.
  - Expected weekly demand is approximated from scores (higher score -> higher target).
  - Only pipeline buckets 0-2 and 3-5 (arriving within 5 days) count as reliable coverage.
    Bucket 6+ is future coverage but not subtracted from the gap.
"""

from __future__ import annotations

import numpy as np

from ..entities.store import Store
from ..entities.product import Product
from ..environment.inventory import StoreInventory
from ..environment.pipeline import ReplenishmentPipeline


# Depth regime -> target weeks of supply
DEPTH_WEEKS_OF_SUPPLY = [1.0, 2.0, 3.0, 4.0, 5.0]   # very shallow, shallow, medium, deep, very deep

# Replenishment intensity -> fraction of gap to fill
REPLENISHMENT_INTENSITY = [0.0, 0.5, 1.0]  # none, moderate, aggressive

# Width target -> fraction of store max_models
WIDTH_FRACTIONS = [0.5, 0.75, 1.0]         # low, medium, high


class DeterministicAllocator:
    """
    Rule-based deterministic allocator.

    Parameters
    ----------
    cfg : dict
        Full config dict (used for demand proxy computation).
    avg_weekly_demand_per_product : float
        Fallback demand estimate if no score-based proxy is available.
    """

    def __init__(
        self,
        cfg: dict,
        avg_weekly_demand_per_product: float = 3.0,
    ) -> None:
        self.cfg = cfg
        self.avg_demand = avg_weekly_demand_per_product

    def allocate(
        self,
        store: Store,
        inventory: StoreInventory,
        pipeline: ReplenishmentPipeline,
        scores: np.ndarray,
        active_mask: np.ndarray,
        action: dict,
        products: list[Product],
        current_day: int = 0,
        hist_mean: np.ndarray | None = None,
        hist_std: np.ndarray | None = None,
    ) -> np.ndarray:
        """
        Compute replenishment quantities for one store, one decision step.

        Parameters
        ----------
        store : Store
        inventory : StoreInventory
        pipeline : ReplenishmentPipeline
        scores : np.ndarray, shape (n_products,)  -- Module A scores
        active_mask : np.ndarray of bool, shape (n_products,)
        action : dict with keys: width_target, depth, replenishment, markdown
        products : list[Product]
        current_day : int
            Current absolute day (used for pipeline_buckets).
        hist_mean : np.ndarray | None, shape (n_products,)
            Pre-season per-product mean weekly demand. If provided, used as
            demand proxy instead of the score-based heuristic.
        hist_std : np.ndarray | None, shape (n_products,)
            Pre-season per-product std weekly demand. If provided, adds a
            safety stock term to the target.

        Returns
        -------
        quantities : np.ndarray, shape (n_products,), int
        """
        n = len(products)
        quantities = np.zeros(n, dtype=int)

        if action["replenishment"] == 0:
            return quantities  # no replenishment this decision step

        # ── Step 1: Determine number of models to carry ───────────────────────
        width_frac = WIDTH_FRACTIONS[min(action["width_target"], len(WIDTH_FRACTIONS) - 1)]
        n_models = max(1, int(store.max_models * width_frac))

        # ── Step 2: Select top-K active products by score ─────────────────────
        active_scores = scores.copy()
        active_scores[~active_mask] = -1.0   # exclude inactive products
        ranked = np.argsort(active_scores)[::-1]
        selected = ranked[:n_models]         # top-K product indices

        # ── Step 3: Compute target stock per selected product ─────────────────
        depth_wos = DEPTH_WEEKS_OF_SUPPLY[min(action["depth"], len(DEPTH_WEEKS_OF_SUPPLY) - 1)]
        intensity = REPLENISHMENT_INTENSITY[
            min(action["replenishment"], len(REPLENISHMENT_INTENSITY) - 1)
        ]

        on_hand = inventory.stock
        weights = np.array([p.weight_kg for p in products])

        # Get pipeline buckets: shape (3, n_products)
        # bucket 0: arriving in 0-2 days (very soon)
        # bucket 1: arriving in 3-5 days (soon, within lead time)
        # bucket 2: arriving in 6+ days (future, not reliable coverage)
        buckets = pipeline.pipeline_buckets(
            current_day,
            buckets=((0, 2), (3, 5), (6, 999)),
        )
        pipeline_0_2 = buckets[0]
        pipeline_3_5 = buckets[1]
        # pipeline_6p = buckets[2]  # not used in gap formula

        safety_factor = self.cfg.get("allocator", {}).get("safety_factor", 1.0)

        for idx in selected:
            # Skip inactive products (score was set to -1.0)
            if not active_mask[idx]:
                continue

            # Demand proxy: use per-product historical stats if available,
            # otherwise fall back to score-based heuristic
            if hist_mean is not None and hist_mean[idx] > 0:
                expected_demand = float(hist_mean[idx])
                safety = float(hist_std[idx]) * safety_factor if hist_std is not None else 0.0
            else:
                score_val = max(active_scores[idx], 0.01)
                expected_demand = self.avg_demand * (0.5 + score_val)
                safety = 0.0
            target_stock = int(np.ceil(expected_demand * depth_wos + safety))

            # Only count reliable near-term arrivals (0-5 days) as coverage
            soon_arriving = int(pipeline_0_2[idx]) + int(pipeline_3_5[idx])
            gap = max(0, target_stock - int(on_hand[idx]) - soon_arriving)
            order_qty = int(np.ceil(gap * intensity))
            quantities[idx] = order_qty

        # ── Step 4: Clip to kg capacity ───────────────────────────────────────
        quantities = self._clip_to_capacity(quantities, on_hand, weights, store)

        return quantities

    def _clip_to_capacity(
        self,
        quantities: np.ndarray,
        on_hand: np.ndarray,
        weights: np.ndarray,
        store: Store,
    ) -> np.ndarray:
        """
        Reduce orders so arriving stock does not exceed store capacity.

        Budget = capacity - current on_hand weight.
        Scale down all quantities proportionally if needed.
        """
        current_weight = float(on_hand @ weights)
        budget_kg = max(0.0, store.capacity_kg - current_weight)

        order_weight = float(quantities @ weights)
        if order_weight <= budget_kg or order_weight == 0:
            return quantities

        scale = budget_kg / order_weight
        clipped = np.floor(quantities * scale).astype(int)
        return clipped
