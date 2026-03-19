"""
Tests for capacity constraint enforcement.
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


def make_store(capacity_kg: float = 100.0, max_models: int = 5) -> Store:
    return Store(
        store_id=StoreID(0),
        area_m2=50.0,
        capacity_kg=capacity_kg,
        max_models=max_models,
    )


def make_products(n: int = 5, weight_kg: float = 1.0) -> list[Product]:
    return [
        Product(
            product_id=ProductID(i),
            name=f"P{i:03d}",
            weight_kg=weight_kg,
            price=50.0,
            cost=20.0,
        )
        for i in range(n)
    ]


class TestStoreInventory:

    def test_receive_stock_within_capacity(self):
        """Receiving stock within capacity should be fully accepted."""
        store = make_store(capacity_kg=100.0)
        products = make_products(5, weight_kg=1.0)
        inv = StoreInventory(store, products)

        quantities = np.array([10, 10, 10, 10, 10])  # 50 kg total
        received = inv.receive_stock(quantities)
        np.testing.assert_array_equal(received, quantities)
        assert inv.weight_used_kg == pytest.approx(50.0)

    def test_receive_stock_clips_to_capacity(self):
        """Receiving stock that exceeds capacity should be clipped."""
        store = make_store(capacity_kg=30.0)
        products = make_products(3, weight_kg=1.0)
        inv = StoreInventory(store, products)

        quantities = np.array([20, 20, 20])  # 60 kg — exceeds capacity
        received = inv.receive_stock(quantities)
        total_received_weight = float(received @ np.array([1.0, 1.0, 1.0]))
        assert total_received_weight <= 30.0 + 1e-6

    def test_weight_free_decreases_after_receive(self):
        """Weight-free capacity should decrease after receiving stock."""
        store = make_store(capacity_kg=50.0)
        products = make_products(2, weight_kg=5.0)
        inv = StoreInventory(store, products)

        inv.receive_stock(np.array([4, 4]))  # 40 kg
        assert inv.weight_free_kg == pytest.approx(10.0)

    def test_fulfill_demand_partial_stockout(self):
        """Demand exceeding stock should produce stockouts for the excess."""
        store = make_store(capacity_kg=100.0)
        products = make_products(3, weight_kg=1.0)
        inv = StoreInventory(store, products)

        inv.receive_stock(np.array([5, 5, 5]))
        sales, stockouts = inv.fulfill_demand(np.array([3, 7, 5]))

        np.testing.assert_array_equal(sales, [3, 5, 5])     # capped at stock
        np.testing.assert_array_equal(stockouts, [0, 2, 0]) # excess demand

    def test_fulfill_demand_no_stockout(self):
        """If demand is below stock, no stockouts."""
        store = make_store()
        products = make_products(3, weight_kg=1.0)
        inv = StoreInventory(store, products)
        inv.receive_stock(np.array([10, 10, 10]))
        sales, stockouts = inv.fulfill_demand(np.array([2, 3, 4]))
        np.testing.assert_array_equal(sales, [2, 3, 4])
        np.testing.assert_array_equal(stockouts, [0, 0, 0])

    def test_stock_decreases_after_sales(self):
        """On-hand stock should decrease by exactly the units sold."""
        store = make_store()
        products = make_products(2, weight_kg=1.0)
        inv = StoreInventory(store, products)
        inv.receive_stock(np.array([8, 6]))
        inv.fulfill_demand(np.array([5, 3]))
        np.testing.assert_array_equal(inv.stock, [3, 3])

    def test_reset_clears_state(self):
        """reset() should zero stock and all accumulators."""
        store = make_store()
        products = make_products(3, weight_kg=1.0)
        inv = StoreInventory(store, products)
        inv.receive_stock(np.array([10, 10, 10]))
        inv.fulfill_demand(np.array([5, 5, 5]))
        inv.reset()

        np.testing.assert_array_equal(inv.stock, [0, 0, 0])
        assert inv.weight_used_kg == 0.0
        np.testing.assert_array_equal(inv.total_sales, [0, 0, 0])

    def test_max_units_receivable(self):
        """max_units_receivable should correctly compute remaining space."""
        store = make_store(capacity_kg=10.0)
        products = make_products(1, weight_kg=2.0)
        inv = StoreInventory(store, products)
        inv.receive_stock(np.array([3]))  # 6 kg used
        assert inv.max_units_receivable(0) == 2  # 4 kg free / 2 kg per unit = 2

    def test_capacity_with_heavy_products(self):
        """Very heavy products should only admit a few units."""
        store = make_store(capacity_kg=10.0)
        products = make_products(1, weight_kg=3.0)
        inv = StoreInventory(store, products)
        quantities = np.array([100])  # ask for 100 units, 300 kg
        received = inv.receive_stock(quantities)
        assert received[0] <= 3  # at most 3 units at 3 kg each fit in 10 kg
