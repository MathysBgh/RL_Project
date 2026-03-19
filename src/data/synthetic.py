"""
Synthetic data generator.

Produces:
- Store instances with realistic area / capacity / metadata
- Product instances (old + new) with feature vectors and metadata
- Historical sales table (old products × stores × weeks)
- Analog similarity matrix (new products → old products)

Assumptions:
- Product features are 8-dimensional vectors in [0, 1]:
  [price_tier, category_enc, style_enc, fabric_enc,
   silhouette_enc, color_enc, target_age, trend_score]
- Similarity is cosine similarity on these feature vectors.
- Historical sales follow a log-normal model with store-product random effects.
- New products share feature patterns with some subset of old products
  (they are "new versions" of existing categories).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..entities.store import Store
from ..entities.product import Product
from ..entities.types import StoreID, ProductID


# ── feature dimensions ────────────────────────────────────────────────────────
N_FEATURES = 8
FEATURE_NAMES = [
    "price_tier", "category_enc", "style_enc", "fabric_enc",
    "silhouette_enc", "color_enc", "target_age", "trend_score",
]


class SyntheticDataGenerator:
    """
    Generates all synthetic data needed to initialise an experiment.

    Parameters
    ----------
    cfg : dict
        Full config dict (loaded by load_config).
    seed : int
        Random seed (overrides cfg['seed'] if provided).
    """

    def __init__(self, cfg: dict, seed: int | None = None) -> None:
        self.cfg = cfg
        self.seed = seed if seed is not None else cfg.get("seed", 42)
        self.rng = np.random.default_rng(self.seed)

    # ── public API ────────────────────────────────────────────────────────────

    def generate_stores(self) -> list[Store]:
        """Generate Store objects with areas sampled uniformly."""
        scfg = self.cfg["stores"]
        wcfg = self.cfg["width"]
        n = scfg["n_stores"]
        areas = self.rng.uniform(scfg["area_min_m2"], scfg["area_max_m2"], size=n)

        stores = []
        for i, area in enumerate(areas):
            max_models = self._area_to_max_models(area, scfg, wcfg)
            metadata = self._store_metadata(area)
            stores.append(Store(
                store_id=StoreID(i),
                area_m2=float(area),
                capacity_kg=float(scfg["capacity_kg"]),
                max_models=max_models,
                metadata=metadata,
            ))
        return stores

    def generate_products(self) -> list[Product]:
        """
        Generate old + new Product objects.

        Old products: IDs 0 .. n_initial-1
        New products: IDs n_initial .. n_initial+n_mid_season-1
        """
        pcfg = self.cfg["products"]
        rcfg = self.cfg["reward"]
        n_old = pcfg["n_initial"]
        n_new = pcfg["n_mid_season"]

        # Sample feature matrix for all products
        old_features = self.rng.uniform(0, 1, size=(n_old, N_FEATURES))
        # New products are noisy variations of random old products
        base_indices = self.rng.integers(0, n_old, size=n_new)
        noise = self.rng.uniform(-0.15, 0.15, size=(n_new, N_FEATURES))
        new_features = np.clip(old_features[base_indices] + noise, 0, 1)

        products: list[Product] = []

        for i in range(n_old):
            products.append(self._make_product(
                pid=ProductID(i),
                features=old_features[i],
                is_new=False,
                pcfg=pcfg,
                rcfg=rcfg,
            ))

        for j in range(n_new):
            products.append(self._make_product(
                pid=ProductID(n_old + j),
                features=new_features[j],
                is_new=True,
                pcfg=pcfg,
                rcfg=rcfg,
            ))

        return products

    def generate_historical_sales(
        self,
        stores: list[Store],
        products: list[Product],
        n_historical_weeks: int = 24,
    ) -> pd.DataFrame:
        """
        Generate historical sales for OLD products (used by Module A scorer).

        Returns a DataFrame with columns:
            store_id, product_id, week, units_sold

        Assumption: log-normal demand with store-product random effect.
        Weeks are negative (e.g. -24 .. -1), representing history before season.
        """
        dcfg = self.cfg["demand"]
        old_products = [p for p in products if not p.is_new_product]
        rows = []

        for store in stores:
            # Store-level demand multiplier (larger stores sell more)
            store_scale = store.area_m2 / 50.0  # normalise around 50m²

            for product in old_products:
                # Product-store affinity (random effect)
                affinity = self.rng.uniform(0.5, 1.5)
                base = dcfg["base_mean"] * store_scale * affinity

                for w in range(-n_historical_weeks, 0):
                    # Slight trend: sales decay toward end of historical period
                    trend = dcfg["trend_factor"] ** (w + n_historical_weeks)
                    mu = np.log(max(base * trend, 0.01))
                    sigma = dcfg["noise_std"]
                    units = int(self.rng.lognormal(mu, sigma))
                    rows.append({
                        "store_id": store.store_id,
                        "product_id": product.product_id,
                        "week": w,
                        "units_sold": units,
                    })

        return pd.DataFrame(rows)

    def generate_analog_similarity(
        self, products: list[Product]
    ) -> pd.DataFrame:
        """
        Compute cosine similarity between new and old products.

        Returns a DataFrame with columns:
            new_product_id, old_product_id, similarity
        """
        old_products = [p for p in products if not p.is_new_product]
        new_products = [p for p in products if p.is_new_product]

        if not new_products:
            return pd.DataFrame(columns=["new_product_id", "old_product_id", "similarity"])

        old_mat = np.array([p.features for p in old_products])  # (n_old, F)
        new_mat = np.array([p.features for p in new_products])  # (n_new, F)

        # Cosine similarity
        old_norm = old_mat / (np.linalg.norm(old_mat, axis=1, keepdims=True) + 1e-8)
        new_norm = new_mat / (np.linalg.norm(new_mat, axis=1, keepdims=True) + 1e-8)
        sim_matrix = new_norm @ old_norm.T  # (n_new, n_old)

        rows = []
        for i, np_ in enumerate(new_products):
            for j, op in enumerate(old_products):
                rows.append({
                    "new_product_id": np_.product_id,
                    "old_product_id": op.product_id,
                    "similarity": float(sim_matrix[i, j]),
                })
        return pd.DataFrame(rows)

    # ── helpers ───────────────────────────────────────────────────────────────

    def _area_to_max_models(self, area: float, scfg: dict, wcfg: dict) -> int:
        """Linear mapping from store area to max number of product models."""
        a_min = scfg["area_min_m2"]
        a_max = scfg["area_max_m2"]
        w_min = wcfg["min_models"]
        w_max = wcfg["max_models"]
        if a_max == a_min:
            return w_min
        fraction = (area - a_min) / (a_max - a_min)
        return w_min + int(fraction * (w_max - w_min))

    def _store_metadata(self, area: float) -> dict:
        """Generate store metadata features for Module A."""
        return {
            "area_m2": float(area),
            # Encode store type: small (<35), medium (35-55), large (>55)
            "store_type": (
                "small" if area < 35 else ("medium" if area < 55 else "large")
            ),
            # Synthetic demographic score [0, 1]
            "affluence_score": float(self.rng.uniform(0.2, 0.9)),
            "tourist_fraction": float(self.rng.uniform(0.0, 0.5)),
            "avg_basket_size": float(self.rng.uniform(40, 120)),
        }

    def _make_product(
        self,
        pid: ProductID,
        features: np.ndarray,
        is_new: bool,
        pcfg: dict,
        rcfg: dict,
    ) -> Product:
        """Create a Product from a feature vector."""
        weight = float(self.rng.uniform(pcfg["weight_min_kg"], pcfg["weight_max_kg"]))
        # Price/cost vary by price tier (features[0])
        price_tier = features[0]
        price = rcfg["price_mean"] * (0.5 + price_tier)
        cost = rcfg["cost_mean"] * (0.5 + price_tier * 0.7)

        category_names = ["tops", "bottoms", "outerwear", "accessories", "footwear"]
        category = category_names[int(features[1] * (len(category_names) - 1))]

        return Product(
            product_id=pid,
            name=f"{'NEW-' if is_new else ''}P{pid:03d}-{category}",
            weight_kg=weight,
            price=float(price),
            cost=float(cost),
            is_new_product=is_new,
            features=list(features),
            metadata={
                "category": category,
                "price_tier": float(price_tier),
                "trend_score": float(features[7]),
            },
        )
