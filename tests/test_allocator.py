"""
Tests for the deterministic allocator.

Updated to use pipeline_buckets (buckets 0-2 and 3-5) instead of total_in_transit
for computing reliable coverage in the gap formula.
"""

import pytest
import numpy as np
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.entities.store import Store
from src.entities.product import Product
from src.entities.types import StoreID, ProductID
from src.environment.inventory import StoreInventory
from src.environment.pipeline import ReplenishmentPipeline
from src.allocator.deterministic import DeterministicAllocator


def make_cfg() -> dict:
    return {
        "episode": {"n_weeks": 12, "lead_time_days": 5, "mid_season_step": 12},
        "action": {
            "width_bins": 3, "depth_bins": 3,
            "replenishment_bins": 3, "use_markdown": False,
        },
        "demand": {"base_mean": 3.0},
        "reward": {
            "stockout_penalty": -5.0,
            "holding_cost_per_unit_per_day": -0.02,
            "unit_order_cost": 0.5,
            "leftover_fraction": 0.3,
        },
    }


def make_store(capacity_kg: float = 100.0, max_models: int = 5) -> Store:
    return Store(StoreID(0), 50.0, capacity_kg, max_models)


def make_products(n: int = 5, weight_kg: float = 1.0) -> list[Product]:
    return [
        Product(ProductID(i), f"P{i}", weight_kg, 50.0, 20.0)
        for i in range(n)
    ]


class TestDeterministicAllocator:

    def test_no_replenishment_action_returns_zeros(self):
        """Action with replenishment=0 should return all zeros."""
        cfg = make_cfg()
        alloc = DeterministicAllocator(cfg)
        store = make_store()
        products = make_products()
        inv = StoreInventory(store, products)
        pipe = ReplenishmentPipeline(5)
        scores = np.array([0.9, 0.8, 0.7, 0.5, 0.3])
        active_mask = np.ones(5, dtype=bool)

        action = {"width_target": 2, "depth": 2, "replenishment": 0, "markdown": False}
        result = alloc.allocate(store, inv, pipe, scores, active_mask, action, products)
        np.testing.assert_array_equal(result, np.zeros(5, dtype=int))

    def test_quantities_are_non_negative(self):
        """All returned quantities must be >= 0."""
        cfg = make_cfg()
        alloc = DeterministicAllocator(cfg)
        store = make_store()
        products = make_products()
        inv = StoreInventory(store, products)
        pipe = ReplenishmentPipeline(5)
        scores = np.random.default_rng(0).uniform(0, 1, 5)
        active_mask = np.ones(5, dtype=bool)

        for rep in [1, 2]:
            for depth in [0, 1, 2]:
                action = {"width_target": 1, "depth": depth, "replenishment": rep, "markdown": False}
                result = alloc.allocate(store, inv, pipe, scores, active_mask, action, products)
                assert (result >= 0).all(), f"Negative quantities for action {action}"

    def test_capacity_constraint_respected(self):
        """Orders must not cause on-hand weight to exceed store capacity."""
        cfg = make_cfg()
        alloc = DeterministicAllocator(cfg)
        store = make_store(capacity_kg=20.0)
        products = make_products(5, weight_kg=2.0)
        inv = StoreInventory(store, products)
        pipe = ReplenishmentPipeline(5)
        scores = np.ones(5)
        active_mask = np.ones(5, dtype=bool)

        action = {"width_target": 2, "depth": 2, "replenishment": 2, "markdown": False}
        result = alloc.allocate(store, inv, pipe, scores, active_mask, action, products)

        order_weight = float(result @ np.array([p.weight_kg for p in products]))
        on_hand_weight = inv.weight_used_kg
        assert on_hand_weight + order_weight <= store.capacity_kg + 1e-6

    def test_inactive_products_get_zero_quantity(self):
        """Products not in the active catalogue should not be ordered."""
        cfg = make_cfg()
        alloc = DeterministicAllocator(cfg)
        store = make_store()
        products = make_products(5)
        inv = StoreInventory(store, products)
        pipe = ReplenishmentPipeline(5)
        scores = np.ones(5)
        active_mask = np.array([True, True, False, False, False])

        action = {"width_target": 2, "depth": 1, "replenishment": 2, "markdown": False}
        result = alloc.allocate(store, inv, pipe, scores, active_mask, action, products)

        # Inactive products (idx 2, 3, 4) must have 0 quantity
        assert result[2] == 0
        assert result[3] == 0
        assert result[4] == 0

    def test_width_target_limits_number_of_models(self):
        """width_target=0 (low) should order fewer distinct models than width_target=2 (high)."""
        cfg = make_cfg()
        alloc = DeterministicAllocator(cfg)
        store = make_store(max_models=10)
        products = make_products(10)
        inv = StoreInventory(store, products)
        pipe = ReplenishmentPipeline(10)
        scores = np.linspace(0.1, 1.0, 10)
        active_mask = np.ones(10, dtype=bool)

        action_low = {"width_target": 0, "depth": 1, "replenishment": 2, "markdown": False}
        action_high = {"width_target": 2, "depth": 1, "replenishment": 2, "markdown": False}

        result_low = alloc.allocate(store, inv, pipe, scores, active_mask, action_low, products)
        result_high = alloc.allocate(store, inv, pipe, scores, active_mask, action_high, products)

        n_models_low = int((result_low > 0).sum())
        n_models_high = int((result_high > 0).sum())
        assert n_models_low <= n_models_high

    def test_pipeline_buckets_reduces_order_quantity(self):
        """
        If there is reliable in-transit stock (buckets 0-2 or 3-5),
        the allocator should order less than with an empty pipeline.
        """
        cfg = make_cfg()
        alloc = DeterministicAllocator(cfg)
        store = make_store(capacity_kg=500.0, max_models=5)
        products = make_products(5, weight_kg=1.0)
        active_mask = np.ones(5, dtype=bool)
        scores = np.ones(5)
        action = {"width_target": 2, "depth": 2, "replenishment": 2, "markdown": False}

        # Empty pipeline
        inv_empty = StoreInventory(store, products)
        pipe_empty = ReplenishmentPipeline(5)
        result_empty = alloc.allocate(
            store, inv_empty, pipe_empty, scores, active_mask, action, products, current_day=0
        )

        # Pipeline with soon-arriving stock (bucket 3-5: arrives in 5 days)
        inv_with_transit = StoreInventory(store, products)
        pipe_with_transit = ReplenishmentPipeline(5, lead_time_days=5)
        # Place order at day 0, arrives day 5 -> at current_day=0, offset=5 -> bucket 3-5
        pipe_with_transit.place_order(np.array([10, 10, 10, 10, 10]), current_day=0)
        result_with_transit = alloc.allocate(
            store, inv_with_transit, pipe_with_transit, scores, active_mask, action, products, current_day=0
        )

        # Total quantities should be less (or equal) with in-transit stock
        assert result_with_transit.sum() <= result_empty.sum(), (
            f"Expected fewer orders with in-transit stock: "
            f"{result_with_transit.sum()} vs {result_empty.sum()}"
        )

    def test_far_future_pipeline_does_not_reduce_gap(self):
        """
        Stock arriving in 6+ days (bucket 6+) should NOT reduce the gap
        and should result in the same order as an empty pipeline.
        """
        cfg = make_cfg()
        alloc = DeterministicAllocator(cfg)
        store = make_store(capacity_kg=500.0, max_models=5)
        products = make_products(5, weight_kg=1.0)
        active_mask = np.ones(5, dtype=bool)
        scores = np.ones(5)
        action = {"width_target": 2, "depth": 2, "replenishment": 2, "markdown": False}

        # Empty pipeline
        inv_empty = StoreInventory(store, products)
        pipe_empty = ReplenishmentPipeline(5)
        result_empty = alloc.allocate(
            store, inv_empty, pipe_empty, scores, active_mask, action, products, current_day=0
        )

        # Pipeline with far-future stock (bucket 6+: arrives in 10 days)
        inv_far = StoreInventory(store, products)
        pipe_far = ReplenishmentPipeline(5, lead_time_days=10)
        pipe_far.place_order(np.array([10, 10, 10, 10, 10]), current_day=0)
        # At current_day=0, offset=10, so it's in bucket 6+ -> should NOT reduce gap
        result_far = alloc.allocate(
            store, inv_far, pipe_far, scores, active_mask, action, products, current_day=0
        )

        # Should order the same amount as empty pipeline (bucket 6+ ignored)
        np.testing.assert_array_equal(
            result_far, result_empty,
            err_msg="Far-future pipeline (6+ days) should not reduce order quantities"
        )

    def test_on_hand_reduces_order(self):
        """Having on-hand stock should reduce (or eliminate) replenishment orders."""
        cfg = make_cfg()
        alloc = DeterministicAllocator(cfg)
        store = make_store(capacity_kg=500.0, max_models=5)
        products = make_products(5, weight_kg=1.0)
        active_mask = np.ones(5, dtype=bool)
        scores = np.ones(5)
        action = {"width_target": 2, "depth": 1, "replenishment": 2, "markdown": False}

        # No stock
        inv_empty = StoreInventory(store, products)
        pipe = ReplenishmentPipeline(5)
        result_empty = alloc.allocate(store, inv_empty, pipe, scores, active_mask, action, products)

        # Fully stocked
        inv_full = StoreInventory(store, products)
        inv_full.receive_stock(np.array([100, 100, 100, 100, 100]))
        pipe2 = ReplenishmentPipeline(5)
        result_full = alloc.allocate(store, inv_full, pipe2, scores, active_mask, action, products)

        assert result_full.sum() <= result_empty.sum()
