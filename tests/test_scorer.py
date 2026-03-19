"""
Tests for the analog scorer (Module A).
"""

import pytest
import numpy as np
import pandas as pd
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.entities.store import Store
from src.entities.product import Product
from src.entities.types import StoreID, ProductID
from src.scoring.analog_scorer import AnalogScorer
from src.data.synthetic import SyntheticDataGenerator


def make_minimal_cfg() -> dict:
    return {
        "seed": 0,
        "stores": {"n_stores": 2, "area_min_m2": 40, "area_max_m2": 60, "capacity_kg": 200},
        "products": {"n_initial": 6, "n_mid_season": 2, "weight_min_kg": 0.5, "weight_max_kg": 1.5},
        "width": {"min_models": 3, "max_models": 6},
        "demand": {"base_mean": 3.0, "noise_std": 0.3, "trend_factor": 0.95, "new_product_scale": 0.8},
        "reward": {"price_mean": 50.0, "cost_mean": 20.0, "stockout_penalty": -5.0,
                   "holding_cost": -0.1, "markdown_discount": 0.3},
        "episode": {"n_weeks": 12, "lead_time_days": 5, "mid_season_week": 6},
        "action": {"width_bins": 3, "depth_bins": 3, "replenishment_bins": 3, "use_markdown": False},
    }


class TestAnalogScorer:

    @pytest.fixture
    def data(self):
        cfg = make_minimal_cfg()
        gen = SyntheticDataGenerator(cfg, seed=0)
        stores = gen.generate_stores()
        products = gen.generate_products()
        hist_sales = gen.generate_historical_sales(stores, products, n_historical_weeks=12)
        analog_sim = gen.generate_analog_similarity(products)
        return stores, products, hist_sales, analog_sim

    def test_score_shape(self, data):
        """Scorer should return a vector of length n_products."""
        stores, products, hist_sales, analog_sim = data
        scorer = AnalogScorer(products, hist_sales, analog_sim)
        scorer.fit([s.store_id for s in stores])

        for store in stores:
            scores = scorer.score(store.store_id)
            assert scores.shape == (len(products),)

    def test_scores_in_range(self, data):
        """All scores should be in [0, 1]."""
        stores, products, hist_sales, analog_sim = data
        scorer = AnalogScorer(products, hist_sales, analog_sim)
        scorer.fit([s.store_id for s in stores])

        for store in stores:
            scores = scorer.score(store.store_id)
            assert np.all(scores >= 0.0), "Negative scores found"
            assert np.all(scores <= 1.0 + 1e-6), "Scores exceed 1.0"

    def test_inactive_products_zeroed(self, data):
        """Inactive products should have score 0 when mask is applied."""
        stores, products, hist_sales, analog_sim = data
        scorer = AnalogScorer(products, hist_sales, analog_sim)
        scorer.fit([s.store_id for s in stores])

        active_mask = np.array([not p.is_new_product for p in products])
        for store in stores:
            scores = scorer.score(store.store_id, active_mask=active_mask)
            new_indices = [i for i, p in enumerate(products) if p.is_new_product]
            for idx in new_indices:
                assert scores[idx] == 0.0

    def test_rank_length(self, data):
        """Rank should return a list of length n_products."""
        stores, products, hist_sales, analog_sim = data
        scorer = AnalogScorer(products, hist_sales, analog_sim)
        scorer.fit([s.store_id for s in stores])

        for store in stores:
            rank = scorer.rank(store.store_id)
            assert len(rank) == len(products)
            assert len(set(rank)) == len(products)  # no duplicates

    def test_rank_descending_order(self, data):
        """Rank should be in descending score order."""
        stores, products, hist_sales, analog_sim = data
        scorer = AnalogScorer(products, hist_sales, analog_sim)
        scorer.fit([s.store_id for s in stores])

        store = stores[0]
        scores = scorer.score(store.store_id)
        rank = scorer.rank(store.store_id)
        score_values = [scores[i] for i in rank]
        assert score_values == sorted(score_values, reverse=True)

    def test_fit_required_before_score(self, data):
        """Calling score() before fit() should raise RuntimeError."""
        stores, products, hist_sales, analog_sim = data
        scorer = AnalogScorer(products, hist_sales, analog_sim)
        with pytest.raises(RuntimeError, match="fit"):
            scorer.score(0)

    def test_no_new_products_case(self):
        """Scorer should work when there are no new products."""
        cfg = make_minimal_cfg()
        cfg["products"]["n_mid_season"] = 0
        gen = SyntheticDataGenerator(cfg, seed=0)
        stores = gen.generate_stores()
        products = gen.generate_products()
        hist_sales = gen.generate_historical_sales(stores, products)
        analog_sim = gen.generate_analog_similarity(products)

        scorer = AnalogScorer(products, hist_sales, analog_sim)
        scorer.fit([s.store_id for s in stores])
        scores = scorer.score(0)
        assert scores.shape == (len(products),)
