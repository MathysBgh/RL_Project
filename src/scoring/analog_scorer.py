"""
Module A — Analog Scorer.

Estimates how well each product is likely to perform in each store,
by analogy to historically observed old products.

Algorithm (Phase 1 — simple weighted analog):
  1. For each new product, find its K nearest old-product analogs
     (by cosine similarity on feature vectors).
  2. For each store, compute a weighted average of those analogs'
     historical sales (weight = similarity × recency_weight).
  3. Normalize scores to [0, 1] per store.
  4. Old products get their score directly from recent historical sales
     (normalized per store).

Output: score[store_id, product_id] ∈ [0, 1]
        Higher = more likely to sell well in this store.

Score timing (important):
  - Scores depend ONLY on pre-season historical data and cosine similarity.
  - They do NOT depend on any intra-episode state (current stock, recent
    sales, elapsed time).
  - Therefore scores are effectively STATIC within an episode.
  - In RetailEnv, _refresh_scores() is called exactly twice:
      (a) at reset() for the 20 initial products
      (b) at step mid_season_step for the 5 new products
  - Between those events, scores remain unchanged.

Assumptions:
  - Similarity is pre-computed (cosine on feature vectors).
  - Historical sales are aggregated over the last `lookback_weeks` weeks.
  - No store-specific feature correction in Phase 1 (TODO for Phase 2).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..entities.store import Store
from ..entities.product import Product


class AnalogScorer:
    """
    Analog-based product scorer (Module A).

    Parameters
    ----------
    products : list[Product]
    historical_sales : pd.DataFrame
        Columns: store_id, product_id, week, units_sold
    analog_similarity : pd.DataFrame
        Columns: new_product_id, old_product_id, similarity
    k_analogs : int
        Number of closest analogs to use per new product.
    lookback_weeks : int
        Number of historical weeks to use for sales aggregation.
    """

    def __init__(
        self,
        products: list[Product],
        historical_sales: pd.DataFrame,
        analog_similarity: pd.DataFrame,
        k_analogs: int = 5,
        lookback_weeks: int = 8,
    ) -> None:
        self.products = products
        self.k_analogs = k_analogs
        self.lookback_weeks = lookback_weeks

        self._product_index = {p.product_id: i for i, p in enumerate(products)}
        self._old_ids = [p.product_id for p in products if not p.is_new_product]
        self._new_ids = [p.product_id for p in products if p.is_new_product]

        # Aggregate historical sales: sum over last lookback_weeks (for analog scores)
        recent = historical_sales[historical_sales["week"] >= -lookback_weeks]
        self._store_product_sales = (
            recent.groupby(["store_id", "product_id"])["units_sold"]
            .sum()
            .reset_index()
        )
        # Keep per-week rows for mean/std computation
        self._store_product_weekly = recent

        # Build similarity lookup: new_product_id -> [(old_product_id, sim), ...]
        self._analogs: dict[int, list[tuple[int, float]]] = {}
        if not analog_similarity.empty:
            for new_pid in self._new_ids:
                rows = analog_similarity[analog_similarity["new_product_id"] == new_pid]
                rows = rows.nlargest(k_analogs, "similarity")
                self._analogs[new_pid] = list(
                    zip(rows["old_product_id"], rows["similarity"])
                )

        # Precompute scores and historical stats for all stores × products
        self._scores: dict[int, np.ndarray] | None = None
        self._hist_mean: dict[int, np.ndarray] | None = None
        self._hist_std: dict[int, np.ndarray] | None = None

    def fit(self, store_ids: list[int]) -> None:
        """
        Precompute score matrices and historical demand stats for all store_ids.

        Call this once after construction before using __call__ or hist_stats().
        """
        n_products = len(self.products)
        self._scores = {}
        self._hist_mean = {}
        self._hist_std = {}

        for store_id in store_ids:
            scores = np.zeros(n_products, dtype=float)
            mean_arr = np.zeros(n_products, dtype=float)
            std_arr = np.zeros(n_products, dtype=float)

            # ── Scores for old products: historical sales ─────────────────────
            store_sales = self._store_product_sales[
                self._store_product_sales["store_id"] == store_id
            ].set_index("product_id")["units_sold"]

            # Per-week rows for mean/std
            store_weekly = self._store_product_weekly[
                self._store_product_weekly["store_id"] == store_id
            ]

            for pid in self._old_ids:
                idx = self._product_index[pid]
                scores[idx] = float(store_sales.get(pid, 0))

                prod_weeks = store_weekly[
                    store_weekly["product_id"] == pid
                ]["units_sold"]
                if len(prod_weeks) > 0:
                    mean_arr[idx] = float(prod_weeks.mean())
                    std_arr[idx] = float(prod_weeks.std(ddof=1)) if len(prod_weeks) > 1 else 0.0

            # ── Scores for new products: weighted analog average ──────────────
            for pid in self._new_ids:
                idx = self._product_index[pid]
                analogs = self._analogs.get(pid, [])
                if not analogs:
                    scores[idx] = 0.0
                    continue
                weighted_sum = 0.0
                weight_total = 0.0
                w_mean = 0.0
                w_std = 0.0
                for old_pid, sim in analogs:
                    old_idx = self._product_index[old_pid]
                    old_sales = float(store_sales.get(old_pid, 0))
                    weighted_sum += sim * old_sales
                    weight_total += sim
                    w_mean += sim * mean_arr[old_idx]
                    w_std += sim * std_arr[old_idx]
                denom = weight_total + 1e-8
                scores[idx] = weighted_sum / denom
                mean_arr[idx] = w_mean / denom
                std_arr[idx] = w_std / denom

            # Normalize scores to [0, 1] per store
            max_score = scores.max()
            if max_score > 0:
                scores /= max_score

            self._scores[store_id] = scores
            self._hist_mean[store_id] = mean_arr
            self._hist_std[store_id] = std_arr

    def score(self, store_id: int, active_mask: np.ndarray | None = None) -> np.ndarray:
        """
        Return normalized scores for all products in a store.

        Parameters
        ----------
        store_id : int
        active_mask : np.ndarray of bool, shape (n_products,) | None
            If given, scores for inactive products are set to 0.

        Returns
        -------
        scores : np.ndarray, shape (n_products,)
        """
        if self._scores is None:
            raise RuntimeError("Call fit() before score().")
        s = self._scores[store_id].copy()
        if active_mask is not None:
            s[~active_mask] = 0.0
        return s

    def rank(self, store_id: int, active_mask: np.ndarray | None = None) -> list[int]:
        """
        Return product indices sorted by descending score (for a store).

        Parameters
        ----------
        store_id : int
        active_mask : np.ndarray of bool | None

        Returns
        -------
        ranked_indices : list[int]  (product indices, best first)
        """
        scores = self.score(store_id, active_mask)
        return list(np.argsort(scores)[::-1])

    def hist_stats(self, store_id: int) -> tuple[np.ndarray, np.ndarray]:
        """
        Return pre-season demand statistics for a store.

        Returns
        -------
        mean_arr : np.ndarray, shape (n_products,)
            Mean weekly units_sold over lookback window.
            Old products: direct historical mean.
            New products: weighted analog mean (same top-K as analog score).
        std_arr : np.ndarray, shape (n_products,)
            Std of weekly units_sold over lookback window.
        """
        if self._hist_mean is None:
            raise RuntimeError("Call fit() before hist_stats().")
        return self._hist_mean[store_id].copy(), self._hist_std[store_id].copy()

    def all_hist_stats(
        self, store_ids: list[int]
    ) -> dict[int, tuple[np.ndarray, np.ndarray]]:
        """Return {store_id: (mean_arr, std_arr)} for all given store_ids."""
        return {sid: self.hist_stats(sid) for sid in store_ids}

    def __call__(
        self,
        store: Store,
        products: list[Product],
        week: int,
        active_mask: np.ndarray,
    ) -> np.ndarray:
        """
        Callable interface for use as scorer= argument to RetailEnv.

        Returns normalized scores, shape (n_products,).
        """
        return self.score(store.store_id, active_mask)
