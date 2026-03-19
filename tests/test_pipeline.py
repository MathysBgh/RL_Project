"""
Tests for the replenishment pipeline (arrival timing and pipeline_buckets).

Time model:
  - Monday order (placed day 0) arrives day 5 (Saturday).
  - Thursday order (placed day 3) arrives day 8 (Tuesday of next week).
  - Lead time = 5 days (deterministic).
"""

import pytest
import numpy as np

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.environment.pipeline import ReplenishmentPipeline


def make_pipeline(n_products: int = 5, lead_time: int = 5) -> ReplenishmentPipeline:
    return ReplenishmentPipeline(n_products=n_products, lead_time_days=lead_time)


class TestReplenishmentPipeline:

    # ── Original arrival timing tests (kept) ─────────────────────────────────

    def test_order_arrives_after_lead_time(self):
        """Stock placed on day 0 should arrive on day 5 (lead_time=5)."""
        pipe = make_pipeline()
        order = np.array([10, 5, 0, 3, 7])
        pipe.place_order(order, current_day=0)

        # Days 0..4: nothing arrives
        for day in range(5):
            arrived = pipe.receive_arrivals(day)
            np.testing.assert_array_equal(arrived, np.zeros(5, dtype=int))

        # Day 5: full order arrives
        arrived = pipe.receive_arrivals(5)
        np.testing.assert_array_equal(arrived, order)

    def test_multiple_orders_arrive_correctly(self):
        """Two orders placed at different days arrive at correct times."""
        pipe = make_pipeline()
        order1 = np.array([10, 0, 0, 0, 0])
        order2 = np.array([0, 20, 0, 0, 0])

        pipe.place_order(order1, current_day=0)   # arrives day 5
        pipe.place_order(order2, current_day=2)   # arrives day 7

        arrived_5 = pipe.receive_arrivals(5)
        np.testing.assert_array_equal(arrived_5, order1)

        arrived_7 = pipe.receive_arrivals(7)
        np.testing.assert_array_equal(arrived_7, order2)

    def test_total_in_transit(self):
        """in_transit total correctly sums all pending orders."""
        pipe = make_pipeline()
        order1 = np.array([3, 2, 1, 0, 0])
        order2 = np.array([0, 0, 4, 5, 6])
        pipe.place_order(order1, current_day=0)
        pipe.place_order(order2, current_day=1)

        total = pipe.total_in_transit()
        np.testing.assert_array_equal(total, order1 + order2)

    def test_total_in_transit_decreases_after_arrival(self):
        """After arrival, in_transit decreases correctly."""
        pipe = make_pipeline()
        order = np.array([5, 5, 5, 5, 5])
        pipe.place_order(order, current_day=0)

        assert pipe.total_in_transit().sum() == 25
        pipe.receive_arrivals(5)
        assert pipe.total_in_transit().sum() == 0

    def test_no_arrivals_on_wrong_day(self):
        """Arrivals should be 0 on days before the lead time expires."""
        pipe = make_pipeline(lead_time=5)
        order = np.array([1, 1, 1, 1, 1])
        pipe.place_order(order, current_day=3)  # arrives day 8

        for day in [3, 4, 5, 6, 7]:
            arrived = pipe.receive_arrivals(day)
            assert arrived.sum() == 0, f"Unexpected arrival on day {day}"

        arrived = pipe.receive_arrivals(8)
        assert arrived.sum() == 5

    def test_reset_clears_pipeline(self):
        """reset() should empty all in-transit stock."""
        pipe = make_pipeline()
        pipe.place_order(np.ones(5, dtype=int), current_day=0)
        assert len(pipe._in_transit) > 0
        pipe.reset()
        assert len(pipe._in_transit) == 0
        assert pipe.total_in_transit().sum() == 0

    def test_order_with_zero_quantities(self):
        """Placing a zero-quantity order should have no effect."""
        pipe = make_pipeline()
        pipe.place_order(np.zeros(5, dtype=int), current_day=0)
        arrived = pipe.receive_arrivals(5)
        assert arrived.sum() == 0

    # ── New timing tests ──────────────────────────────────────────────────────

    def test_monday_order_arrives_day5(self):
        """Monday order placed on day 0 arrives on day 5 (Saturday of same week)."""
        pipe = make_pipeline(n_products=3)
        order = np.array([10, 5, 3])
        pipe.place_order(order, current_day=0)  # Monday = day 0

        # Days 0-4: nothing
        for day in range(5):
            arrived = pipe.receive_arrivals(day)
            assert arrived.sum() == 0, f"Unexpected arrival on day {day}"

        # Day 5: full order arrives
        arrived = pipe.receive_arrivals(5)
        np.testing.assert_array_equal(arrived, order)

    def test_thursday_order_arrives_day8(self):
        """Thursday order placed on day 3 arrives on day 8 (Tuesday of next week)."""
        pipe = make_pipeline(n_products=3)
        order = np.array([7, 2, 4])
        pipe.place_order(order, current_day=3)  # Thursday = day 3

        # Days 3-7: nothing
        for day in range(3, 8):
            arrived = pipe.receive_arrivals(day)
            assert arrived.sum() == 0, f"Unexpected arrival on day {day}"

        # Day 8: full order arrives
        arrived = pipe.receive_arrivals(8)
        np.testing.assert_array_equal(arrived, order)

    def test_pipeline_buckets_monday_order_at_day0(self):
        """
        Monday order placed at day 0 (arrives day 5).
        At current_day=0: offset=5, so it falls in bucket 3-5.
        """
        pipe = make_pipeline(n_products=3)
        order = np.array([10, 5, 3])
        pipe.place_order(order, current_day=0)

        # At day 0: arrival_day=5, offset = 5-0 = 5
        # bucket (0,2): offset 0-2 -> no
        # bucket (3,5): offset 3-5 -> YES (offset=5)
        # bucket (6,999): offset 6+ -> no
        buckets = pipe.pipeline_buckets(current_day=0)
        np.testing.assert_array_equal(buckets[0], np.zeros(3, dtype=int))  # 0-2: empty
        np.testing.assert_array_equal(buckets[1], order)                    # 3-5: has order
        np.testing.assert_array_equal(buckets[2], np.zeros(3, dtype=int))  # 6+: empty

    def test_pipeline_buckets_thursday_sees_monday_order_in_bucket_0_2(self):
        """
        Monday order placed at day 0 (arrives day 5).
        At current_day=3 (Thursday): offset = 5-3 = 2, falls in bucket 0-2.
        """
        pipe = make_pipeline(n_products=3)
        order = np.array([10, 5, 3])
        pipe.place_order(order, current_day=0)  # arrives day 5

        # At day 3 (Thursday): offset = 5-3 = 2 -> bucket 0-2
        buckets = pipe.pipeline_buckets(current_day=3)
        np.testing.assert_array_equal(buckets[0], order)                    # 0-2: has order
        np.testing.assert_array_equal(buckets[1], np.zeros(3, dtype=int))  # 3-5: empty
        np.testing.assert_array_equal(buckets[2], np.zeros(3, dtype=int))  # 6+: empty

    def test_pipeline_buckets_empty_pipeline(self):
        """pipeline_buckets on empty pipeline returns all zeros."""
        pipe = make_pipeline(n_products=4)
        buckets = pipe.pipeline_buckets(current_day=0)
        assert buckets.shape == (3, 4)
        assert buckets.sum() == 0

    def test_pipeline_buckets_far_future_order(self):
        """Order arriving in 10 days falls in bucket 6+."""
        pipe = make_pipeline(n_products=2, lead_time=10)
        order = np.array([5, 3])
        pipe.place_order(order, current_day=0)  # arrives day 10

        buckets = pipe.pipeline_buckets(current_day=0)
        np.testing.assert_array_equal(buckets[0], np.zeros(2, dtype=int))  # 0-2: empty
        np.testing.assert_array_equal(buckets[1], np.zeros(2, dtype=int))  # 3-5: empty
        np.testing.assert_array_equal(buckets[2], order)                    # 6+: has order

    def test_pipeline_buckets_after_reset(self):
        """After reset, all buckets should be zero."""
        pipe = make_pipeline(n_products=3)
        pipe.place_order(np.array([5, 3, 1]), current_day=0)
        pipe.reset()
        buckets = pipe.pipeline_buckets(current_day=0)
        assert buckets.sum() == 0

    def test_pipeline_buckets_shape(self):
        """pipeline_buckets returns shape (3, n_products)."""
        n_products = 7
        pipe = make_pipeline(n_products=n_products)
        pipe.place_order(np.ones(n_products, dtype=int), current_day=0)
        buckets = pipe.pipeline_buckets(current_day=0)
        assert buckets.shape == (3, n_products)

    def test_pipeline_buckets_total_matches_total_in_transit(self):
        """Sum across all buckets should equal total_in_transit."""
        pipe = make_pipeline(n_products=5)
        pipe.place_order(np.array([2, 3, 1, 0, 4]), current_day=0)   # arrives day 5
        pipe.place_order(np.array([1, 1, 1, 1, 1]), current_day=3)   # arrives day 8
        pipe.place_order(np.array([0, 2, 0, 3, 0]), current_day=0)   # also arrives day 5 (cumulative)

        current_day = 0
        buckets = pipe.pipeline_buckets(current_day)
        bucket_total = buckets.sum(axis=0)
        total_transit = pipe.total_in_transit()
        np.testing.assert_array_equal(bucket_total, total_transit)

    def test_reset_clears_all_buckets(self):
        """reset() clears the pipeline so all buckets are empty."""
        pipe = make_pipeline(n_products=3)
        pipe.place_order(np.array([5, 5, 5]), current_day=0)
        pipe.place_order(np.array([3, 3, 3]), current_day=3)
        pipe.reset()

        assert pipe.total_in_transit().sum() == 0
        buckets = pipe.pipeline_buckets(current_day=0)
        assert buckets.sum() == 0
