"""
Training script for SAC + demand forecaster pipeline.

Two-phase approach:
  Phase 1 — Forecaster (reused):
    Load pre-trained GRU from checkpoints/main/forecaster.pt if it exists,
    otherwise run supervised pre-training (same as train_dqn_forecast.py).

  Phase 2 — SAC with continuous actions + forecaster:
    env = ForecastEnvWrapper(ContinuousRetailEnv(base_env, max_order), forecaster)
    SAC acts per-store, outputting (n_products,) continuous quantities ∈ [0, max_order].
    The ContinuousRetailEnv bypasses the DeterministicAllocator entirely,
    matching the granularity of the Forecast+SS baseline.

Key differences vs DQN+Forecast:
  - Action space: continuous (n_products,) vs discrete 45 actions
  - No DeterministicAllocator — orders placed directly in pipeline
  - SAC entropy maximisation → automatic exploration without epsilon schedule
  - Off-policy with replay buffer — same efficiency as DQN

Usage:
    python -m src.training.train_sac_forecast --config configs/main.yaml
    python -m src.training.train_sac_forecast --config configs/main.yaml --skip-phase1
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from ..environment.retail_env import RetailEnv
from ..environment.continuous_env import ContinuousRetailEnv
from ..environment.forecast_wrapper import ForecastEnvWrapper
from ..agents.sac import SACAgent
from ..data.synthetic import SyntheticDataGenerator
from ..scoring.analog_scorer import AnalogScorer
from ..forecaster.demand_forecaster import (
    DemandForecaster,
    collect_forecaster_data,
    train_forecaster,
)
from ..utils.config import load_config
from ..utils.seeding import set_global_seed
from ..utils.logging import EpisodeLogger


# ── Phase 1: forecaster ───────────────────────────────────────────────────────


def phase1_forecaster(
    cfg, stores, products, historical_sales, analog_sim, ckpt_dir, verbose=True
):
    """Load or train the demand forecaster."""
    forecaster_path = ckpt_dir / "forecaster.pt"
    if forecaster_path.exists():
        if verbose:
            print(f"[Phase 1] Loading pre-trained forecaster from {forecaster_path}")
        return DemandForecaster.load(str(forecaster_path))

    fcfg = cfg.get("forecaster", {})
    n_collect = int(fcfg.get("n_collection_episodes", 3000))
    n_epochs = int(fcfg.get("n_epochs", 80))
    hidden = int(fcfg.get("hidden_size", 64))
    lr = float(fcfg.get("lr", 1e-3))
    batch_size = int(fcfg.get("batch_size", 128))
    seed = cfg.get("seed", 42)

    if verbose:
        print(f"[Phase 1] Collecting {n_collect} episodes for forecaster ...", flush=True)

    episodes = collect_forecaster_data(
        cfg, stores, products, historical_sales, analog_sim,
        n_episodes=n_collect, seed=seed + 90000,
    )
    model = train_forecaster(
        episodes, n_products=len(products), hidden_size=hidden,
        n_epochs=n_epochs, lr=lr, batch_size=batch_size, verbose=verbose,
    )
    model.save(str(forecaster_path))
    if verbose:
        print(f"[Phase 1] Forecaster saved to {forecaster_path}")
    return model


# ── Phase 2: SAC ──────────────────────────────────────────────────────────────


def _make_env(cfg, stores, products, historical_sales, analog_sim, forecaster, seed):
    """Build a fresh ForecastEnvWrapper(ContinuousRetailEnv(RetailEnv))."""
    scorer = AnalogScorer(products, historical_sales, analog_sim)
    scorer.fit([s.store_id for s in stores])
    hist_stats = scorer.all_hist_stats([s.store_id for s in stores])

    base_env = RetailEnv(cfg, stores=stores, products=products, scorer=scorer,
                         hist_stats=hist_stats, seed=seed)
    max_order = float(cfg.get("sac", {}).get("max_order", 30.0))
    cont_env = ContinuousRetailEnv(base_env, max_order=max_order)
    return ForecastEnvWrapper(cont_env, forecaster)


def _split_obs(obs_full, n_stores, per_store_size):
    return [
        obs_full[s * per_store_size:(s + 1) * per_store_size]
        for s in range(n_stores)
    ]


def _evaluate(cfg, stores, products, historical_sales, analog_sim,
              agent, forecaster, n_eval, seed):
    """Evaluate SAC agent greedily."""
    env = _make_env(cfg, stores, products, historical_sales, analog_sim, forecaster, seed)
    per_store = env.obs_size
    rewards = []

    for ep in range(n_eval):
        obs_full, _ = env.reset(seed=seed + ep)
        done = False
        ep_reward = 0.0
        prev_store_obs = _split_obs(obs_full, env.n_stores, per_store)

        while not done:
            actions = [
                agent.select_action(prev_store_obs[s], training=False)
                for s in range(env.n_stores)
            ]
            obs_full, reward, terminated, truncated, _ = env.step(actions)
            done = terminated or truncated
            ep_reward += reward
            prev_store_obs = _split_obs(obs_full, env.n_stores, per_store)

        rewards.append(ep_reward)

    return float(np.mean(rewards))


def phase2_sac(cfg, stores, products, historical_sales, analog_sim,
               forecaster, ckpt_dir, log_dir, verbose=True):
    """Train SAC on the forecaster-augmented continuous environment."""
    seed = cfg.get("seed", 42)
    set_global_seed(seed)

    scfg = cfg.get("sac", {})
    n_episodes = int(scfg.get("n_episodes_train", 3000))
    eval_freq = int(scfg.get("eval_freq", 100))
    n_eval = int(scfg.get("n_episodes_eval", 50))
    reward_scale = float(cfg["reward"].get("reward_scale", 1.0))

    env = _make_env(cfg, stores, products, historical_sales, analog_sim, forecaster, seed)
    per_store = env.obs_size
    n_products = len(products)

    agent = SACAgent(
        obs_dim=per_store,
        action_dim=n_products,
        cfg=cfg,
        seed=seed,
    )

    logger = EpisodeLogger(log_dir / "train_sac_forecast.csv")
    best_eval_reward = -float("inf")

    for ep in range(n_episodes):
        obs_full, _ = env.reset(seed=seed + ep)
        done = False
        ep_reward = 0.0
        ep_critic_losses = []
        ep_actor_losses = []
        prev_store_obs = _split_obs(obs_full, env.n_stores, per_store)

        while not done:
            actions = [
                agent.select_action(prev_store_obs[s], training=True)
                for s in range(env.n_stores)
            ]

            obs_full, reward, terminated, truncated, info = env.step(actions)
            done = terminated or truncated
            curr_store_obs = _split_obs(obs_full, env.n_stores, per_store)

            store_rewards = info.get("store_rewards", [reward / env.n_stores] * env.n_stores)
            sac_reward_scale = float(cfg.get("sac", {}).get("reward_scale", 100.0))
            for s in range(env.n_stores):
                agent.store_transition(
                    state=prev_store_obs[s],
                    action=actions[s],
                    reward=store_rewards[s] / sac_reward_scale,
                    next_state=curr_store_obs[s],
                    done=done,
                    store_idx=s,
                )

            losses = agent.update()
            if losses is not None:
                ep_critic_losses.append(losses["critic_loss"])
                ep_actor_losses.append(losses["actor_loss"])

            ep_reward += reward
            prev_store_obs = curr_store_obs

        mean_critic = float(np.mean(ep_critic_losses)) if ep_critic_losses else 0.0
        mean_actor = float(np.mean(ep_actor_losses)) if ep_actor_losses else 0.0

        eval_reward = float("nan")
        if ep % eval_freq == 0:
            eval_reward = _evaluate(
                cfg, stores, products, historical_sales, analog_sim,
                agent, forecaster, n_eval, seed=seed + 50000 + ep,
            )
            if eval_reward > best_eval_reward:
                best_eval_reward = eval_reward
                agent.save(str(ckpt_dir / "best_sac_forecast.pt"))
            if verbose:
                print(
                    f"[SAC+F] eval ep={ep:4d} | "
                    f"mean_reward={eval_reward:.1f} | best={best_eval_reward:.1f} | "
                    f"alpha={agent.alpha:.4f}",
                    flush=True,
                )

        logger.log(
            episode=ep,
            reward=ep_reward,
            epsilon=agent.alpha,        # log alpha as "exploration metric"
            mean_loss=mean_critic,
            step_count=agent._step_count,
            eval_reward=eval_reward,
        )

        if verbose and ep % 50 == 0:
            print(
                f"[SAC+F] ep={ep:4d} | reward={ep_reward:9.1f} | "
                f"alpha={agent.alpha:.4f} | "
                f"critic={mean_critic:.4f} | actor={mean_actor:.4f}",
                flush=True,
            )

    logger.close()
    return agent


# ── CLI ───────────────────────────────────────────────────────────────────────


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train SAC with demand forecaster on main retail env"
    )
    parser.add_argument("--config", default="configs/main.yaml")
    parser.add_argument(
        "--skip-phase1", action="store_true",
        help="Skip forecaster training even if forecaster.pt is absent (will fail if missing)",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed = cfg.get("seed", 42)
    set_global_seed(seed)

    gen = SyntheticDataGenerator(cfg, seed=seed)
    stores = gen.generate_stores()
    products = gen.generate_products()
    historical_sales = gen.generate_historical_sales(stores, products)
    analog_sim = gen.generate_analog_similarity(products)

    ckpt_dir = Path(cfg["paths"]["checkpoint_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir = Path(cfg["paths"]["log_dir"])
    log_dir.mkdir(parents=True, exist_ok=True)

    # Phase 1
    if args.skip_phase1:
        forecaster_path = str(ckpt_dir / "forecaster.pt")
        print(f"[Phase 1] Loading forecaster from {forecaster_path}")
        forecaster = DemandForecaster.load(forecaster_path)
    else:
        forecaster = phase1_forecaster(
            cfg, stores, products, historical_sales, analog_sim, ckpt_dir,
        )

    # Phase 2
    print("\n" + "=" * 60)
    print("[Phase 2] Training SAC with forecaster-augmented continuous env")
    print("=" * 60 + "\n")

    agent = phase2_sac(
        cfg, stores, products, historical_sales, analog_sim,
        forecaster, ckpt_dir, log_dir,
    )

    print("\nTraining complete.")
    print(f"  Forecaster checkpoint : {ckpt_dir / 'forecaster.pt'}")
    print(f"  SAC checkpoint        : {ckpt_dir / 'best_sac_forecast.pt'}")
    print(f"  Training log          : {log_dir / 'train_sac_forecast.csv'}")


if __name__ == "__main__":
    main()
