"""
Tests for core entities, synthetic data generator, and mid-season introduction.

Updated for the new time model:
  - Episode = 12 weeks = 84 days
  - 2 decisions per week: Monday (day 0) and Thursday (day 3)
  - Total RL steps per episode = 24
  - obs_size = 7 + 12*n_products (per store)
  - mid_season_step = 12 (decision step 12 = start of week 6)
"""

import pytest
import numpy as np
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.entities.store import Store
from src.entities.product import Product
from src.entities.types import StoreID, ProductID
from src.data.synthetic import SyntheticDataGenerator
from src.environment.retail_env import RetailEnv
from src.utils.config import load_config


def make_cfg() -> dict:
    """Minimal config for unit tests (new time model)."""
    return {
        "seed": 42,
        "stores": {"n_stores": 3, "area_min_m2": 30, "area_max_m2": 60, "capacity_kg": 200},
        "products": {"n_initial": 8, "n_mid_season": 3, "weight_min_kg": 0.3, "weight_max_kg": 1.5},
        "width": {"min_models": 4, "max_models": 8},
        "demand": {"base_mean": 3.0, "noise_std": 0.4, "trend_factor": 0.95, "new_product_scale": 0.8},
        "reward": {
            "price_mean": 50.0,
            "cost_mean": 20.0,
            "stockout_penalty": -5.0,
            "holding_cost_per_unit_per_day": -0.02,
            "unit_order_cost": 0.5,
            "leftover_fraction": 0.3,
            "markdown_discount": 0.3,
        },
        "episode": {
            "n_weeks": 12,
            "decisions_per_week": 2,
            "decision_day_offsets": [0, 3],
            "lead_time_days": 5,
            "mid_season_step": 12,
        },
        "action": {"width_bins": 3, "depth_bins": 3, "replenishment_bins": 3, "use_markdown": False},
        "rl": {
            "gamma": 0.99, "lr": 1e-4, "batch_size": 32, "replay_buffer_size": 1000,
            "epsilon_start": 1.0, "epsilon_end": 0.05, "epsilon_decay_steps": 500,
            "target_update_freq": 50, "n_episodes_train": 10, "n_episodes_eval": 5,
            "eval_freq": 5, "hidden_dims": [64, 64],
        },
        "paths": {
            "data_dir": "data/", "checkpoint_dir": "checkpoints/test/",
            "log_dir": "logs/test/", "results_dir": "results/test/",
        },
    }


class TestSyntheticDataGenerator:

    def test_store_count(self):
        cfg = make_cfg()
        gen = SyntheticDataGenerator(cfg, seed=0)
        stores = gen.generate_stores()
        assert len(stores) == cfg["stores"]["n_stores"]

    def test_store_areas_in_range(self):
        cfg = make_cfg()
        gen = SyntheticDataGenerator(cfg, seed=0)
        stores = gen.generate_stores()
        for s in stores:
            assert cfg["stores"]["area_min_m2"] <= s.area_m2 <= cfg["stores"]["area_max_m2"]

    def test_store_max_models_in_range(self):
        cfg = make_cfg()
        gen = SyntheticDataGenerator(cfg, seed=0)
        stores = gen.generate_stores()
        for s in stores:
            assert cfg["width"]["min_models"] <= s.max_models <= cfg["width"]["max_models"]

    def test_product_count(self):
        cfg = make_cfg()
        gen = SyntheticDataGenerator(cfg, seed=0)
        products = gen.generate_products()
        expected = cfg["products"]["n_initial"] + cfg["products"]["n_mid_season"]
        assert len(products) == expected

    def test_new_product_flag(self):
        cfg = make_cfg()
        gen = SyntheticDataGenerator(cfg, seed=0)
        products = gen.generate_products()
        n_new = sum(1 for p in products if p.is_new_product)
        assert n_new == cfg["products"]["n_mid_season"]

    def test_product_ids_unique(self):
        cfg = make_cfg()
        gen = SyntheticDataGenerator(cfg, seed=0)
        products = gen.generate_products()
        ids = [p.product_id for p in products]
        assert len(set(ids)) == len(products)

    def test_historical_sales_columns(self):
        cfg = make_cfg()
        gen = SyntheticDataGenerator(cfg, seed=0)
        stores = gen.generate_stores()
        products = gen.generate_products()
        hist = gen.generate_historical_sales(stores, products, n_historical_weeks=4)
        assert set(hist.columns) == {"store_id", "product_id", "week", "units_sold"}

    def test_historical_sales_only_old_products(self):
        """Historical sales should only contain old (non-new) products."""
        cfg = make_cfg()
        gen = SyntheticDataGenerator(cfg, seed=0)
        stores = gen.generate_stores()
        products = gen.generate_products()
        hist = gen.generate_historical_sales(stores, products, n_historical_weeks=4)
        new_ids = {p.product_id for p in products if p.is_new_product}
        assert len(new_ids.intersection(set(hist["product_id"]))) == 0

    def test_historical_sales_weeks_negative(self):
        """Historical weeks should all be negative (history before season)."""
        cfg = make_cfg()
        gen = SyntheticDataGenerator(cfg, seed=0)
        stores = gen.generate_stores()
        products = gen.generate_products()
        hist = gen.generate_historical_sales(stores, products, n_historical_weeks=4)
        assert (hist["week"] < 0).all()

    def test_analog_similarity_columns(self):
        cfg = make_cfg()
        gen = SyntheticDataGenerator(cfg, seed=0)
        products = gen.generate_products()
        sim = gen.generate_analog_similarity(products)
        assert set(sim.columns) == {"new_product_id", "old_product_id", "similarity"}

    def test_analog_similarity_range(self):
        """Cosine similarity must be in [-1, 1]."""
        cfg = make_cfg()
        gen = SyntheticDataGenerator(cfg, seed=0)
        products = gen.generate_products()
        sim = gen.generate_analog_similarity(products)
        assert (sim["similarity"] >= -1.0 - 1e-6).all()
        assert (sim["similarity"] <= 1.0 + 1e-6).all()

    def test_reproducibility(self):
        """Same seed should produce identical stores and products."""
        cfg = make_cfg()
        gen1 = SyntheticDataGenerator(cfg, seed=7)
        gen2 = SyntheticDataGenerator(cfg, seed=7)
        stores1 = gen1.generate_stores()
        stores2 = gen2.generate_stores()
        for s1, s2 in zip(stores1, stores2):
            assert s1.area_m2 == s2.area_m2


class TestMidSeasonIntroduction:

    def test_new_products_inactive_at_start(self):
        """New products should not be active at episode start."""
        cfg = make_cfg()
        gen = SyntheticDataGenerator(cfg, seed=0)
        stores = gen.generate_stores()
        products = gen.generate_products()
        env = RetailEnv(cfg, stores=stores, products=products)
        env.reset()

        new_indices = [i for i, p in enumerate(products) if p.is_new_product]
        for idx in new_indices:
            assert not env._active_mask[idx], f"New product {idx} should be inactive at start"

    def test_new_products_activated_at_step_12(self):
        """New products should be active after mid_season_step (=12) steps."""
        cfg = make_cfg()
        mid_step = cfg["episode"]["mid_season_step"]  # 12
        gen = SyntheticDataGenerator(cfg, seed=0)
        stores = gen.generate_stores()
        products = gen.generate_products()
        env = RetailEnv(cfg, stores=stores, products=products)
        env.reset()

        # Step exactly mid_season_step times
        for s in range(mid_step):
            actions = [env._encode_action(1, 1, 1) for _ in range(env.n_stores)]
            obs, _, done, _, _ = env.step(actions)
            if done:
                break

        new_indices = [i for i, p in enumerate(products) if p.is_new_product]
        for idx in new_indices:
            assert env._active_mask[idx], f"New product {idx} should be active after mid_season_step"

    def test_old_products_always_active(self):
        """Old products should remain active throughout the episode."""
        cfg = make_cfg()
        gen = SyntheticDataGenerator(cfg, seed=0)
        stores = gen.generate_stores()
        products = gen.generate_products()
        env = RetailEnv(cfg, stores=stores, products=products)
        env.reset()

        old_indices = [i for i, p in enumerate(products) if not p.is_new_product]
        done = False
        while not done:
            for idx in old_indices:
                assert env._active_mask[idx], f"Old product {idx} became inactive"
            actions = [env._encode_action(1, 1, 1) for _ in range(env.n_stores)]
            _, _, done, _, _ = env.step(actions)


class TestRetailEnvBasic:

    def test_reset_returns_obs_of_correct_shape(self):
        """obs.shape == (n_stores * obs_size,) where obs_size = 7 + 12*n_products."""
        cfg = make_cfg()
        env = RetailEnv(cfg)
        obs, info = env.reset()

        n_products = cfg["products"]["n_initial"] + cfg["products"]["n_mid_season"]
        expected_obs_size = 7 + 12 * n_products
        assert env.obs_size == expected_obs_size, (
            f"obs_size={env.obs_size}, expected {expected_obs_size}"
        )
        assert obs.shape == (env.n_stores * env.obs_size,), (
            f"obs.shape={obs.shape}, expected ({env.n_stores * env.obs_size},)"
        )
        assert obs.shape == (env.observation_space_size(),)

    def test_episode_has_24_steps(self):
        """Episode should terminate after exactly 24 decision steps (12 weeks x 2)."""
        cfg = make_cfg()
        env = RetailEnv(cfg)
        env.reset()
        done = False
        steps = 0
        while not done:
            actions = [0] * env.n_stores
            _, _, terminated, truncated, _ = env.step(actions)
            done = terminated or truncated
            steps += 1
        assert steps == 24, f"Expected 24 steps, got {steps}"

    def test_new_products_inactive_at_start(self):
        """New products should not be active immediately after reset."""
        cfg = make_cfg()
        env = RetailEnv(cfg)
        env.reset()
        new_indices = [i for i, p in enumerate(env.products) if p.is_new_product]
        for idx in new_indices:
            assert not env._active_mask[idx], f"New product {idx} is active at start"

    def test_new_products_activated_at_step_12(self):
        """New products should be activated at decision step 12."""
        cfg = make_cfg()
        env = RetailEnv(cfg)
        env.reset()
        mid_step = cfg["episode"]["mid_season_step"]  # 12

        for s in range(mid_step):
            actions = [env._encode_action(1, 1, 1) for _ in range(env.n_stores)]
            _, _, done, _, _ = env.step(actions)
            if done:
                break

        new_indices = [i for i, p in enumerate(env.products) if p.is_new_product]
        for idx in new_indices:
            assert env._active_mask[idx], f"New product {idx} should be active after step {mid_step}"

    def test_old_products_always_active(self):
        """Old (non-new) products should remain active for the entire episode."""
        cfg = make_cfg()
        env = RetailEnv(cfg)
        env.reset()
        old_indices = [i for i, p in enumerate(env.products) if not p.is_new_product]
        done = False
        while not done:
            for idx in old_indices:
                assert env._active_mask[idx], f"Old product {idx} became inactive"
            actions = [0] * env.n_stores
            _, _, done, _, _ = env.step(actions)

    def test_step_returns_correct_types(self):
        """step() should return (obs, float, bool, bool, dict)."""
        cfg = make_cfg()
        env = RetailEnv(cfg)
        env.reset()
        actions = [0] * env.n_stores
        obs, reward, terminated, truncated, info = env.step(actions)
        assert isinstance(reward, float)
        assert isinstance(terminated, bool)
        assert isinstance(truncated, bool)
        assert isinstance(info, dict)
        assert obs.shape == (env.observation_space_size(),)
        assert obs.dtype == np.float32

    def test_deterministic_with_same_seed(self):
        """Two runs with the same seed should produce the same total reward."""
        cfg = make_cfg()

        def run_episode(seed):
            env = RetailEnv(cfg, seed=seed)
            env.reset(seed=seed)
            total = 0.0
            done = False
            while not done:
                actions = [1] * env.n_stores
                _, r, terminated, truncated, _ = env.step(actions)
                total += r
                done = terminated or truncated
            return total

        r1 = run_episode(42)
        r2 = run_episode(42)
        assert abs(r1 - r2) < 1e-3, f"Non-deterministic: r1={r1}, r2={r2}"

    def test_step_count_matches_internal(self):
        """Internal _step counter should equal number of steps taken."""
        cfg = make_cfg()
        env = RetailEnv(cfg)
        env.reset()
        assert env._step == 0
        for i in range(5):
            actions = [0] * env.n_stores
            env.step(actions)
        assert env._step == 5

    def test_obs_values_in_reasonable_range(self):
        """Most observation values should be in [0, 1] (normalized features)."""
        cfg = make_cfg()
        env = RetailEnv(cfg)
        obs, _ = env.reset()
        # Global timing and normalized features should be in [0, 1]
        assert obs.dtype == np.float32
        # At least the majority should be in range
        in_range = ((obs >= 0.0) & (obs <= 1.0)).mean()
        assert in_range >= 0.9, f"Only {in_range:.1%} of obs values in [0,1]"

    def test_step_returns_store_rewards_in_info(self):
        """step() must return info['store_rewards'] with length == n_stores."""
        cfg = make_cfg()
        env = RetailEnv(cfg)
        env.reset()
        actions = [env._encode_action(1, 1, 1)] * env.n_stores
        _, total_reward, _, _, info = env.step(actions)

        assert "store_rewards" in info, "info must contain 'store_rewards'"
        sr = info["store_rewards"]
        assert len(sr) == env.n_stores, (
            f"Expected {env.n_stores} store rewards, got {len(sr)}"
        )
        assert abs(sum(sr) - total_reward) < 1e-6, (
            f"Sum of store_rewards ({sum(sr):.4f}) must equal total reward ({total_reward:.4f})"
        )

    def test_store_rewards_sum_equals_total_reward_every_step(self):
        """Sum of store_rewards must equal the returned total reward at every step."""
        cfg = make_cfg()
        env = RetailEnv(cfg)
        env.reset()
        done = False
        while not done:
            actions = [env._encode_action(1, 1, 1)] * env.n_stores
            _, total_reward, done, _, info = env.step(actions)
            sr = info["store_rewards"]
            assert abs(sum(sr) - total_reward) < 1e-6, (
                f"At step {env._step}: sum(store_rewards)={sum(sr):.4f} "
                f"!= total_reward={total_reward:.4f}"
            )

    def test_store_rewards_independent_of_other_stores(self):
        """
        A store that places no orders and has no demand should receive
        a reward close to zero (only small holding cost on zero stock),
        regardless of what other stores do.

        We set store 0 to aggressive replenishment and verify that
        store 1's reward is the same whether store 0 is aggressive or not.
        We achieve this by comparing against a run where ALL stores are no-ops.
        """
        cfg = make_cfg()

        def collect_store_rewards(aggressive_s0: bool, seed: int = 0):
            env = RetailEnv(cfg, seed=seed)
            env.reset(seed=seed)
            all_store_rewards = [[] for _ in range(env.n_stores)]
            done = False
            while not done:
                if aggressive_s0:
                    actions = [env._encode_action(2, 2, 2)] + [
                        env._encode_action(0, 0, 0) for _ in range(1, env.n_stores)
                    ]
                else:
                    actions = [env._encode_action(0, 0, 0)] * env.n_stores
                _, _, done, _, info = env.step(actions)
                for s, r in enumerate(info["store_rewards"]):
                    all_store_rewards[s].append(r)
            return all_store_rewards

        rewards_agg = collect_store_rewards(aggressive_s0=True)
        rewards_noop = collect_store_rewards(aggressive_s0=False)

        # Stores 1+ see identical actions in both runs → identical rewards
        for s_idx in range(1, cfg["stores"]["n_stores"]):
            for step_i, (r_agg, r_noop) in enumerate(
                zip(rewards_agg[s_idx], rewards_noop[s_idx])
            ):
                assert abs(r_agg - r_noop) < 1e-6, (
                    f"Store {s_idx} reward differs at step {step_i}: "
                    f"agg={r_agg:.4f} vs noop={r_noop:.4f} — cross-store reward leakage detected"
                )

    def test_no_cross_store_stock_interference(self):
        """
        Actions on one store must not affect inventory or pipeline of other stores.

        We run two identical episodes. In episode A, store 0 places aggressive orders
        every step. In episode B, store 0 places no orders every step. In both cases
        stores 1+ receive the same actions. At the end, stores 1+ must have identical
        on-hand stock and pipeline state in both episodes.
        """
        cfg = make_cfg()

        def run(aggressive_store0: bool, seed: int = 42):
            env = RetailEnv(cfg, seed=seed)
            env.reset(seed=seed)
            done = False
            while not done:
                if aggressive_store0:
                    # store 0: aggressive full replenishment; stores 1+: no-op
                    actions = [env._encode_action(2, 2, 2)] + [
                        env._encode_action(0, 0, 0) for _ in range(1, env.n_stores)
                    ]
                else:
                    # store 0: no replenishment; stores 1+: no-op
                    actions = [env._encode_action(0, 0, 0)] * env.n_stores
                _, _, done, _, _ = env.step(actions)
            return env

        env_aggressive = run(aggressive_store0=True)
        env_noop = run(aggressive_store0=False)

        # Stores 1+ must have identical inventory regardless of what store 0 did
        for s_idx in range(1, env_aggressive.n_stores):
            np.testing.assert_array_equal(
                env_aggressive._inventories[s_idx]._stock,
                env_noop._inventories[s_idx]._stock,
                err_msg=f"Store {s_idx} stock differs — cross-store interference detected",
            )
            aggressive_transit = env_aggressive._pipelines[s_idx].total_in_transit()
            noop_transit = env_noop._pipelines[s_idx].total_in_transit()
            np.testing.assert_array_equal(
                aggressive_transit,
                noop_transit,
                err_msg=f"Store {s_idx} pipeline differs — cross-store interference detected",
            )

    def test_reward_includes_end_of_season_leftover_penalty(self):
        """
        The reward on the final step must be lower when there is leftover inventory
        than when there is none.

        We use a no-replenishment policy so inventory stays at 0 throughout, and
        compare its final-step reward against a policy that aggressively fills stock
        (creating leftover). The no-replenishment final-step reward should be higher
        (or equal) because it has zero leftover.
        """
        cfg = make_cfg()

        def run_episode(replenish: bool, seed: int = 0) -> float:
            env = RetailEnv(cfg, seed=seed)
            env.reset(seed=seed)
            done = False
            last_reward = 0.0
            step = 0
            while not done:
                if replenish:
                    actions = [env._encode_action(2, 2, 2)] * env.n_stores
                else:
                    actions = [env._encode_action(0, 0, 0)] * env.n_stores
                _, reward, done, _, _ = env.step(actions)
                step += 1
                if done:
                    last_reward = reward
            return last_reward

        reward_no_stock = run_episode(replenish=False)
        reward_with_stock = run_episode(replenish=True)

        # With leftover inventory, the final-step penalty reduces reward vs. no stock
        assert reward_no_stock >= reward_with_stock, (
            f"Expected no-stock final reward ({reward_no_stock:.2f}) >= "
            f"with-stock final reward ({reward_with_stock:.2f}); "
            "leftover penalty may not be applied."
        )
