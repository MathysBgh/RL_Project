"""
Main retail environment -- 5 stores, up to 25 products, 12-week episode.

Architecture:
  - The RL agent acts store-by-store at each bi-weekly decision step.
  - 2 decisions per week: Monday (day 0 of week) and Thursday (day 3 of week).
  - Total RL steps per episode = 24 (12 weeks x 2 decisions).
  - For each store the agent outputs a high-level action:
      (width_target_idx, depth_regime_idx, replenishment_idx, markdown_flag)
  - A deterministic allocator translates this to per-product quantities.
  - Mid-season new products are introduced at decision step mid_season_step (=12).

Time model:
  - Episode = 12 weeks = 84 days
  - DECISION_DAYS = [w*7+d for w in range(12) for d in (0,3)] + [84]
  - Steps 0..23; step s is on day DECISION_DAYS[s]
  - Between steps s and s+1, simulate DECISION_DAYS[s+1] - DECISION_DAYS[s] days
    (3 days for Monday step, 4 days for Thursday step)
  - Lead time = 5 days (deterministic)

Observation space per store (obs_size = 7 + 15*n_products):
  Global timing (3 values):
    week_idx / 11.0
    decision_within_week (0.0=Monday, 1.0=Thursday)
    steps_remaining / 23.0
  Store features (4 values):
    area_m2 / 75.0
    max_models / 12.0
    used_capacity_kg / capacity_kg
    remaining_capacity_kg / capacity_kg
  Per product (15 values each):
    on_hand / 50.0
    recent_sales / 20.0
    active_flag
    analog_score
    weight_kg / 2.0
    margin / 60.0
    pipeline_0_2 / 30.0
    pipeline_3_5 / 30.0
    pipeline_6p / 30.0
    rolling_mean_sales / 20.0      (mean over last 8 steps = 4 weeks)
    historical_mean_sales / 10.0   (pre-season weekly mean, fixed during episode)
    historical_std_sales / 5.0     (pre-season weekly std,  fixed during episode)
    target_stock / 20.0            (baseline's (s,S) target: 2*mean + 1.5*std)
    gap / 15.0                     (max(0, target - on_hand - pipeline))
    coverage_ratio / 2.0           (coverage / target, clipped to [0,1])

Action space (per store):
  Discrete: width_bins x depth_bins x replenishment_bins x (2 if markdown else 1)
  Default config (use_markdown=True):  3 x 3 x 3 x 2 = 54 actions
  Without markdown (use_markdown=False): 3 x 3 x 3 x 1 = 27 actions

Analog scores (Module A):
  Scores are STATIC within an episode.
  They are computed exactly twice:
    1. At reset(): scores for the initial 20 active products.
    2. At step mid_season_step: scores for the 5 newly activated products.
  Between those two events, _refresh_scores() is NOT called, because the
  AnalogScorer depends only on pre-season historical data and cosine
  similarity — not on any intra-episode state. Re-calling it would be
  wasteful and misleading about what the scorer actually uses.

Per-store rewards:
  Stores are fully independent in Phase 1 (no shared warehouse stock,
  no cross-store coupling). Each store transition is therefore trained
  with its OWN local reward, not the global average.
  env.step() returns:
    - total_reward (scalar): sum of per-store rewards, for episode logging
    - info["store_rewards"] (list[float]): per-store rewards for replay buffer
  The training loop stores info["store_rewards"][i] for store i's transition.
"""

from __future__ import annotations

import numpy as np
from typing import Any

from ..entities.store import Store
from ..entities.product import Product
from ..data.synthetic import SyntheticDataGenerator
from ..utils.seeding import set_global_seed
from .demand import DemandModel
from .pipeline import ReplenishmentPipeline
from .inventory import StoreInventory


# Decision schedule: [w*7+d for w in range(12) for d in (0,3)] + [84]
DECISION_DAYS = [w * 7 + d for w in range(12) for d in (0, 3)] + [84]
# Sanity check: 24 decision steps + sentinel
assert len(DECISION_DAYS) == 25


class RetailEnv:
    """
    Custom retail assortment & replenishment environment.

    Parameters
    ----------
    cfg : dict
        Full config dict.
    stores : list[Store] | None
        If None, generated synthetically.
    products : list[Product] | None
        If None, generated synthetically.
    scorer : callable | None
        Module A scorer. Signature: scorer(store, products, week, active_mask)
        -> np.ndarray of shape (n_products,). If None, uses uniform scores.
    allocator : callable | None
        Deterministic allocator. If None, uses a simple proportional allocator.
    seed : int | None
    """

    def __init__(
        self,
        cfg: dict,
        stores: list[Store] | None = None,
        products: list[Product] | None = None,
        scorer=None,
        allocator=None,
        hist_stats: dict | None = None,
        seed: int | None = None,
    ) -> None:
        self.cfg = cfg
        self._ecfg = cfg["episode"]
        self._acfg = cfg["action"]
        self._rcfg = cfg["reward"]

        self.seed = seed if seed is not None else cfg.get("seed", 42)
        set_global_seed(self.seed)
        self.rng = np.random.default_rng(self.seed)

        # Generate stores and products if not provided
        if stores is None or products is None:
            gen = SyntheticDataGenerator(cfg, seed=self.seed)
            stores = stores or gen.generate_stores()
            products = products or gen.generate_products()

        self.stores = stores
        self.products = products
        self.n_stores = len(stores)
        self.n_products = len(products)
        self.n_weeks = self._ecfg["n_weeks"]
        self.lead_time_days = self._ecfg["lead_time_days"]

        # mid_season_step: decision step at which new products are activated
        # Default to 12 if not present (backward compat with old configs that had mid_season_week=6)
        self.mid_season_step = self._ecfg.get("mid_season_step", 12)

        # Decision schedule
        self._decision_days = DECISION_DAYS

        self.scorer = scorer
        self.allocator = allocator

        # Pre-season historical demand stats: shape (n_stores, n_products), fixed per episode
        # New products use weighted analog mean/std (consistent with AnalogScorer).
        # Falls back to zeros if not provided (agent learns without prior).
        if hist_stats is not None:
            self._hist_mean = np.array(
                [hist_stats[s.store_id][0] for s in self.stores], dtype=float
            )
            self._hist_std = np.array(
                [hist_stats[s.store_id][1] for s in self.stores], dtype=float
            )
        else:
            self._hist_mean = np.zeros((self.n_stores, self.n_products), dtype=float)
            self._hist_std = np.zeros((self.n_stores, self.n_products), dtype=float)

        # Build action space dimensions
        self.width_bins = self._acfg["width_bins"]
        self.depth_bins = self._acfg["depth_bins"]
        self.replenishment_bins = self._acfg["replenishment_bins"]
        self.use_markdown = self._acfg["use_markdown"]
        self.n_actions = (
            self.width_bins
            * self.depth_bins
            * self.replenishment_bins
            * (2 if self.use_markdown else 1)
        )

        # Observation size per store: 7 global+store features + 15 per product
        # 12 original + 3 enriched (target_stock, gap, coverage_ratio)
        self.obs_size = 7 + 15 * self.n_products

        # These are reset each episode
        self._step: int = 0           # current RL step (0..23)
        self._current_day: int = 0    # absolute day (0..83)
        self._inventories: list[StoreInventory] = []
        self._pipelines: list[ReplenishmentPipeline] = []
        self._demand_model: DemandModel | None = None
        self._active_mask: np.ndarray = np.zeros(self.n_products, dtype=bool)
        self._product_scores: np.ndarray = np.zeros(
            (self.n_stores, self.n_products), dtype=float
        )
        self._episode_reward: float = 0.0
        self._done: bool = True

    # ── gymnasium-style API ───────────────────────────────────────────────────

    def reset(self, seed: int | None = None) -> tuple[np.ndarray, dict]:
        """Reset environment to start of episode."""
        if seed is not None:
            self.seed = seed
            set_global_seed(seed)
            self.rng = np.random.default_rng(seed)

        self._step = 0
        self._current_day = self._decision_days[0]  # = 0
        self._done = False
        self._episode_reward = 0.0

        # Initially only old products are active
        self._active_mask = np.array(
            [not p.is_new_product for p in self.products], dtype=bool
        )

        # Initialise per-store structures
        self._inventories = [
            StoreInventory(s, self.products) for s in self.stores
        ]
        self._pipelines = [
            ReplenishmentPipeline(self.n_products, self.lead_time_days)
            for _ in self.stores
        ]

        # Fresh demand model
        self._demand_model = DemandModel(
            self.stores, self.products, self.cfg, rng=np.random.default_rng(self.seed)
        )

        # Initial product scores
        self._refresh_scores()

        obs = self._build_observation()
        return obs, {}

    def step(
        self, actions: list[int]
    ) -> tuple[np.ndarray, float, bool, bool, dict]:
        """
        Execute one decision step.

        Parameters
        ----------
        actions : list[int], length n_stores
            One discrete action per store.

        Returns
        -------
        obs, reward, terminated, truncated, info
        """
        assert not self._done, "Call reset() before step()."
        assert len(actions) == self.n_stores

        current_day = self._current_day
        next_decision_day = self._decision_days[self._step + 1]

        info: dict[str, Any] = {
            "step": self._step,
            "current_day": current_day,
            "sales": [],
            "stockouts": [],
        }

        # ── 1. Decode actions and place orders ───────────────────────────────
        order_quantities = []
        for s_idx, (store, action_idx) in enumerate(zip(self.stores, actions)):
            action = self._decode_action(action_idx)
            quantities = self._allocate(s_idx, action)
            self._pipelines[s_idx].place_order(quantities, current_day=current_day)
            order_quantities.append(quantities)

        # ── 2. Per-store reward tracking (stores are independent; each store
        #       transition uses its own local reward, not the global average)
        unit_order_cost = self._rcfg.get("unit_order_cost", 0.5)
        stockout_penalty = self._rcfg.get("stockout_penalty", -5.0)
        holding_cost_per_unit_per_day = self._rcfg.get("holding_cost_per_unit_per_day", -0.02)
        margins = np.array([p.margin for p in self.products])

        store_rewards = np.zeros(self.n_stores)

        # Order cost charged once per decision, per store
        for s_idx in range(self.n_stores):
            store_rewards[s_idx] -= float(order_quantities[s_idx].sum()) * unit_order_cost

        # ── 3. Reset recent_sales (start of new window) ───────────────────────
        for inv in self._inventories:
            inv.reset_recent_sales()

        # ── 4. Simulate days from current_day to next_decision_day (exclusive)
        window_sales = np.zeros((self.n_stores, self.n_products), dtype=int)
        window_stockouts = np.zeros((self.n_stores, self.n_products), dtype=int)

        for day in range(current_day, next_decision_day):
            # a. Receive arrivals for this day
            for s_idx in range(self.n_stores):
                arrived = self._pipelines[s_idx].receive_arrivals(day)
                self._inventories[s_idx].receive_stock(arrived)

            # b. Sample daily demand
            demand = self._demand_model.sample_daily_demand(day, self._active_mask)

            # c. Fulfill demand and accumulate per-store reward
            for s_idx in range(self.n_stores):
                sales, stockouts = self._inventories[s_idx].fulfill_demand(demand[s_idx])
                window_sales[s_idx] += sales
                window_stockouts[s_idx] += stockouts

                store_rewards[s_idx] += float((sales * margins).sum())
                store_rewards[s_idx] += float(stockouts.sum()) * stockout_penalty
                on_hand_after = self._inventories[s_idx]._stock
                store_rewards[s_idx] += float(on_hand_after.sum()) * holding_cost_per_unit_per_day

        # Archive the completed window's sales into rolling history (for obs feature)
        for inv in self._inventories:
            inv.archive_recent_sales()

        # ── 5. Optional coverage shaping (applied once per decision step) ────
        # Gives a small bonus for maintaining adequate stock position.
        # time_weight decays linearly from 1.0 (step 0) to 0.0 (step 23),
        # so the shaping never incentivizes overstocking near end of season.
        coverage_shape_weight = self._rcfg.get("coverage_shape_weight", 0.0)
        if coverage_shape_weight > 0.0:
            time_weight = max(0.0, 1.0 - self._step / 23.0)
            ref_units = 5.0  # reference adequate coverage per active product
            n_active = float(self._active_mask.sum())
            if n_active > 0 and time_weight > 0.0:
                for s_idx in range(self.n_stores):
                    position = (
                        self._inventories[s_idx]._stock.astype(float)
                        + self._pipelines[s_idx].total_in_transit().astype(float)
                    ) * self._active_mask.astype(float)
                    coverage = float(np.minimum(position, ref_units).sum()) / (n_active * ref_units)
                    store_rewards[s_idx] += coverage_shape_weight * coverage * time_weight

        # ── 6. Advance counters ──────────────────────────────────────────────
        self._step += 1
        self._current_day = next_decision_day

        # ── 8. Mid-season check: activate new products at step mid_season_step
        #       Analog scores are ONLY refreshed here (scores are static within
        #       an episode; they only change when the active product set changes).
        if self._step == self.mid_season_step:
            new_mask = np.array([p.is_new_product for p in self.products])
            self._active_mask |= new_mask
            self._refresh_scores()
            info["new_products_introduced"] = int(new_mask.sum())

        # ── 9. Check termination ────────────────────────────────────────────
        terminated = self._step >= 24

        # ── 10. At episode end: apply leftover (markdown) penalty per store ───
        if terminated:
            leftover_fraction = self._rcfg.get("leftover_fraction", 0.3)
            for s_idx in range(self.n_stores):
                final_stock = self._inventories[s_idx]._stock
                store_rewards[s_idx] -= float((final_stock * margins * leftover_fraction).sum())

        self._done = terminated

        step_reward = float(store_rewards.sum())
        self._episode_reward += step_reward

        # ── 9. Build observation ─────────────────────────────────────────────
        info["sales"] = window_sales.tolist()
        info["stockouts"] = window_stockouts.tolist()
        info["store_rewards"] = store_rewards.tolist()  # per-store rewards for replay buffer

        obs = self._build_observation()
        return obs, step_reward, terminated, False, info

    # ── internal helpers ──────────────────────────────────────────────────────

    def _decode_action(self, action_idx: int) -> dict:
        """Decode flat action index into (width_target, depth, replenishment, markdown)."""
        mk_bins = 2 if self.use_markdown else 1
        rep_bins = self.replenishment_bins
        dep_bins = self.depth_bins

        markdown = action_idx % mk_bins
        action_idx //= mk_bins
        replenishment = action_idx % rep_bins
        action_idx //= rep_bins
        depth = action_idx % dep_bins
        width_target = action_idx // dep_bins

        return {
            "width_target": width_target,      # 0=low, 1=medium, 2=high fraction
            "depth": depth,                    # 0=shallow, 1=medium, 2=deep
            "replenishment": replenishment,    # 0=none, 1=moderate, 2=aggressive
            "markdown": bool(markdown),
        }

    def _allocate(self, store_idx: int, action: dict) -> np.ndarray:
        """Translate high-level action into per-product order quantities."""
        if self.allocator is not None:
            return self.allocator(
                store=self.stores[store_idx],
                inventory=self._inventories[store_idx],
                pipeline=self._pipelines[store_idx],
                scores=self._product_scores[store_idx],
                active_mask=self._active_mask,
                action=action,
                products=self.products,
                current_day=self._current_day,
                hist_mean=self._hist_mean[store_idx],
                hist_std=self._hist_std[store_idx],
            )
        # Default: simple proportional replenishment
        return self._default_allocate(store_idx, action)

    def _default_allocate(self, store_idx: int, action: dict) -> np.ndarray:
        """
        Simple rule-based default allocator.

        Selects top-K products by score, fills to a depth target.
        """
        from ..allocator.deterministic import DeterministicAllocator
        if not hasattr(self, "_default_alloc"):
            self._default_alloc = DeterministicAllocator(self.cfg)
        return self._default_alloc.allocate(
            store=self.stores[store_idx],
            inventory=self._inventories[store_idx],
            pipeline=self._pipelines[store_idx],
            scores=self._product_scores[store_idx],
            active_mask=self._active_mask,
            action=action,
            products=self.products,
            current_day=self._current_day,
            hist_mean=self._hist_mean[store_idx],
            hist_std=self._hist_std[store_idx],
        )

    def _refresh_scores(self) -> None:
        """
        Compute product scores using Module A scorer (or uniform fallback).

        Called exactly twice per episode:
          1. reset()              — scores for the initial active products
          2. step mid_season_step — scores for the newly activated products

        Between those two events scores do not change because the AnalogScorer
        depends only on pre-season historical data and cosine similarity, not on
        any intra-episode state. Calling this function at every step would be
        wasteful and would misrepresent what the scorer uses.
        """
        if self.scorer is not None:
            for s_idx, store in enumerate(self.stores):
                self._product_scores[s_idx] = self.scorer(
                    store=store,
                    products=self.products,
                    week=self._step // 2,  # approximate week for scorer
                    active_mask=self._active_mask,
                )
        else:
            # Uniform scores for inactive products = 0
            self._product_scores[:] = self._active_mask.astype(float)[np.newaxis, :]

    def _build_observation(self) -> np.ndarray:
        """
        Build flat observation vector.

        Shape: (n_stores * obs_size,) where obs_size = 7 + 15*n_products
        (12 original per-product features + 3 enriched: target_stock, gap, coverage_ratio)
        """
        obs_parts = []

        # Global timing features (same for all stores)
        week_idx = self._step // 2         # 0..11
        decision_within_week = float(self._step % 2)  # 0.0=Monday, 1.0=Thursday
        steps_remaining = 23 - self._step   # at step 0: 23, at step 23: 0
        # Clamp to valid range
        steps_remaining = max(0, steps_remaining)

        global_timing = np.array([
            week_idx / 11.0,
            decision_within_week,
            steps_remaining / 23.0,
        ], dtype=np.float32)

        for s_idx, store in enumerate(self.stores):
            inv = self._inventories[s_idx]
            pipe = self._pipelines[s_idx]

            # Store features (4 values)
            cap_kg = max(store.capacity_kg, 1e-8)
            used_cap = inv.weight_used_kg
            remaining_cap = max(0.0, cap_kg - used_cap)
            store_features = np.array([
                store.area_m2 / 75.0,
                store.max_models / 12.0,
                used_cap / cap_kg,
                remaining_cap / cap_kg,
            ], dtype=np.float32)

            # Per-product features (12 per product)
            on_hand = inv._stock.astype(float)
            recent_sales = inv._recent_sales.astype(float)
            rolling_mean = inv.rolling_mean_sales
            weights = np.array([p.weight_kg for p in self.products])
            margins = np.array([p.margin for p in self.products])
            scores = self._product_scores[s_idx]
            hist_mean = self._hist_mean[s_idx]
            hist_std = self._hist_std[s_idx]

            # Pipeline buckets: shape (3, n_products)
            buckets = pipe.pipeline_buckets(
                self._current_day,
                buckets=((0, 2), (3, 5), (6, 999)),
            )
            pipeline_0_2 = buckets[0].astype(float)
            pipeline_3_5 = buckets[1].astype(float)
            pipeline_6p = buckets[2].astype(float)

            # Normalize and clip
            on_hand_norm = np.clip(on_hand / 50.0, 0.0, 1.0)
            recent_sales_norm = np.clip(recent_sales / 20.0, 0.0, 1.0)
            rolling_mean_norm = np.clip(rolling_mean / 20.0, 0.0, 1.0)
            active_flag = self._active_mask.astype(float)
            analog_score = np.clip(scores, 0.0, 1.0)
            weight_norm = np.clip(weights / 2.0, 0.0, 1.0)
            margin_norm = np.clip(margins / 60.0, 0.0, 1.0)
            pipe_0_2_norm = np.clip(pipeline_0_2 / 30.0, 0.0, 1.0)
            pipe_3_5_norm = np.clip(pipeline_3_5 / 30.0, 0.0, 1.0)
            pipe_6p_norm = np.clip(pipeline_6p / 30.0, 0.0, 1.0)
            # Pre-season demand prior: fixed for episode, derived from historical data
            # mean: base ~3 units/week → /10.0 gives 0.3; clips at 10 units/week
            # std:  base ~1.5 units/week → /5.0 gives 0.3; clips at 5 units/week
            hist_mean_norm = np.clip(hist_mean / 10.0, 0.0, 1.0)
            hist_std_norm = np.clip(hist_std / 5.0, 0.0, 1.0)

            # ── Enriched features: encode the baseline's (s,S) logic ──────────
            # target_stock = forecast_weeks * hist_mean + safety_factor * hist_std
            # This is exactly what the Forecast+SS baseline computes.
            safety_factor = self.cfg.get("allocator", {}).get("safety_factor", 1.5)
            forecast_weeks = 2.0
            target_stock = forecast_weeks * hist_mean + safety_factor * hist_std
            target_stock = np.maximum(target_stock, 1.0) * active_flag

            # coverage = on_hand + reliable pipeline (arriving within lead time)
            coverage = on_hand + pipeline_0_2 + pipeline_3_5

            # gap = how many units short of target (positive = need to order)
            gap = np.maximum(0.0, target_stock - coverage)

            # coverage_ratio = what fraction of target we already have (0=empty, 1+=fully covered)
            safe_target = np.maximum(target_stock, 1e-8)
            coverage_ratio = np.where(target_stock > 0, coverage / safe_target, 0.0)

            # Normalize enriched features
            target_stock_norm = np.clip(target_stock / 20.0, 0.0, 1.0)
            gap_norm = np.clip(gap / 15.0, 0.0, 1.0)
            coverage_ratio_norm = np.clip(coverage_ratio, 0.0, 2.0) / 2.0

            # Stack per-product features: shape (n_products, 15) -> flatten
            per_product = np.stack([
                on_hand_norm,
                recent_sales_norm,
                active_flag,
                analog_score,
                weight_norm,
                margin_norm,
                pipe_0_2_norm,
                pipe_3_5_norm,
                pipe_6p_norm,
                rolling_mean_norm,
                hist_mean_norm,
                hist_std_norm,
                target_stock_norm,
                gap_norm,
                coverage_ratio_norm,
            ], axis=1).flatten()  # shape (n_products * 15,) with features grouped by product

            store_obs = np.concatenate([
                global_timing,
                store_features,
                per_product,
            ]).astype(np.float32)

            obs_parts.append(store_obs)

        return np.concatenate(obs_parts, axis=0).astype(np.float32)

    def _encode_action(
        self,
        width_target: int = 1,
        depth: int = 1,
        replenishment: int = 1,
        markdown: bool = False,
    ) -> int:
        """Encode high-level action components into a flat action index."""
        mk_bins = 2 if self.use_markdown else 1
        mk = int(markdown) if self.use_markdown else 0
        idx = (
            ((width_target * self.depth_bins + depth) * self.replenishment_bins + replenishment)
            * mk_bins + mk
        )
        return idx

    def _step_no_order(self) -> tuple[np.ndarray, float, bool, bool, dict]:
        """
        Advance the simulation by one decision step WITHOUT placing new orders.

        Used by baselines that manage orders directly.
        """
        assert not self._done, "Call reset() before step()."

        current_day = self._current_day
        next_decision_day = self._decision_days[self._step + 1]

        stockout_penalty = self._rcfg.get("stockout_penalty", -5.0)
        holding_cost_per_unit_per_day = self._rcfg.get("holding_cost_per_unit_per_day", -0.02)
        margins = np.array([p.margin for p in self.products])

        store_rewards = np.zeros(self.n_stores)
        window_sales = np.zeros((self.n_stores, self.n_products), dtype=int)
        window_stockouts = np.zeros((self.n_stores, self.n_products), dtype=int)

        # Reset recent sales at start of window
        for inv in self._inventories:
            inv.reset_recent_sales()

        for day in range(current_day, next_decision_day):
            # Receive arrivals
            for s_idx in range(self.n_stores):
                arrived = self._pipelines[s_idx].receive_arrivals(day)
                self._inventories[s_idx].receive_stock(arrived)

            # Sample daily demand
            demand = self._demand_model.sample_daily_demand(day, self._active_mask)

            # Fulfill demand and accumulate per-store reward
            for s_idx in range(self.n_stores):
                sales, stockouts = self._inventories[s_idx].fulfill_demand(demand[s_idx])
                window_sales[s_idx] += sales
                window_stockouts[s_idx] += stockouts

                store_rewards[s_idx] += float((sales * margins).sum())
                store_rewards[s_idx] += float(stockouts.sum()) * stockout_penalty
                on_hand_after = self._inventories[s_idx]._stock
                store_rewards[s_idx] += float(on_hand_after.sum()) * holding_cost_per_unit_per_day

        # Archive the completed window's sales into rolling history (for obs feature)
        for inv in self._inventories:
            inv.archive_recent_sales()

        self._step += 1
        self._current_day = next_decision_day

        if self._step == self.mid_season_step:
            new_mask = np.array([p.is_new_product for p in self.products])
            self._active_mask |= new_mask
            self._refresh_scores()

        terminated = self._step >= 24

        # Apply leftover penalty at episode end
        if terminated:
            leftover_fraction = self._rcfg.get("leftover_fraction", 0.3)
            for s_idx in range(self.n_stores):
                final_stock = self._inventories[s_idx]._stock
                store_rewards[s_idx] -= float((final_stock * margins * leftover_fraction).sum())

        self._done = terminated
        step_reward = float(store_rewards.sum())
        self._episode_reward += step_reward
        obs = self._build_observation()
        info = {
            "step": self._step - 1,
            "sales": window_sales.tolist(),
            "stockouts": window_stockouts.tolist(),
            "store_rewards": store_rewards.tolist(),
        }
        return obs, step_reward, terminated, False, info

    # ── convenience ───────────────────────────────────────────────────────────

    def observation_space_size(self) -> int:
        return self.n_stores * self.obs_size

    def action_space_size(self) -> int:
        return self.n_actions
