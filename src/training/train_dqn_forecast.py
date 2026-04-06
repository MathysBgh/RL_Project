"""
Training script for DQN + demand forecaster pipeline.

Two-phase approach to beat the Forecast+SS baseline:

  Phase 1 — Forecaster pre-training (supervised):
    Run N episodes with random actions, collect (sales, on_hand) trajectories
    and ground-truth demand rates.  Train a GRU forecaster to predict
    episode-specific demand from observed sales.

  Phase 2 — DQN training with forecaster-augmented observations:
    Wrap RetailEnv with ForecastEnvWrapper (frozen forecaster).
    The wrapper replaces static hist_mean/std with online GRU predictions,
    giving the RL agent *adaptive* demand information that improves during
    each episode as more sales are observed.

Usage:
    python -m src.training.train_dqn_forecast --config configs/main.yaml
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from ..environment.retail_env import RetailEnv
from ..environment.forecast_wrapper import ForecastEnvWrapper
from ..agents.dqn import DQNAgent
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


# ======================================================================
# Phase 1: forecaster
# ======================================================================


def phase1_forecaster(
    cfg: dict,
    stores,
    products,
    historical_sales,
    analog_sim,
    ckpt_dir: Path,
    verbose: bool = True,
) -> DemandForecaster:
    """Collect data and train the demand forecaster (supervised)."""
    fcfg = cfg.get("forecaster", {})
    n_collect = int(fcfg.get("n_collection_episodes", 3000))
    n_epochs = int(fcfg.get("n_epochs", 80))
    hidden = int(fcfg.get("hidden_size", 64))
    lr = float(fcfg.get("lr", 1e-3))
    batch_size = int(fcfg.get("batch_size", 128))
    seed = cfg.get("seed", 42)

    if verbose:
        print(f"[Phase 1] Collecting {n_collect} episodes for forecaster training ...", flush=True)

    episodes = collect_forecaster_data(
        cfg, stores, products, historical_sales, analog_sim,
        n_episodes=n_collect, seed=seed + 90000,
    )

    n_products = len(products)
    if verbose:
        print(f"[Phase 1] Training forecaster (hidden={hidden}, epochs={n_epochs}) ...", flush=True)

    model = train_forecaster(
        episodes,
        n_products=n_products,
        hidden_size=hidden,
        n_epochs=n_epochs,
        lr=lr,
        batch_size=batch_size,
        verbose=verbose,
    )

    save_path = str(ckpt_dir / "forecaster.pt")
    model.save(save_path)
    if verbose:
        print(f"[Phase 1] Forecaster saved to {save_path}")

    return model


# ======================================================================
# Phase 2: DQN with wrapped environment
# ======================================================================


def phase2_dqn(
    cfg: dict,
    stores,
    products,
    historical_sales,
    analog_sim,
    forecaster: DemandForecaster,
    ckpt_dir: Path,
    log_dir: Path,
    verbose: bool = True,
) -> DQNAgent:
    """Train DQN on the forecaster-augmented environment."""
    seed = cfg.get("seed", 42)
    set_global_seed(seed)

    scorer = AnalogScorer(products, historical_sales, analog_sim)
    scorer.fit([s.store_id for s in stores])
    hist_stats = scorer.all_hist_stats([s.store_id for s in stores])

    base_env = RetailEnv(
        cfg, stores=stores, products=products, scorer=scorer,
        hist_stats=hist_stats, seed=seed,
    )
    env = ForecastEnvWrapper(base_env, forecaster)

    rl = cfg["rl"]
    per_store_obs = env.obs_size
    n_actions = env.n_actions
    n_products = len(products)
    reward_scale = float(cfg["reward"].get("reward_scale", 1.0))

    agent = DQNAgent(
        obs_dim=per_store_obs,
        n_actions=n_actions,
        cfg=cfg,
        seed=seed,
    )

    n_episodes = rl["n_episodes_train"]
    eval_freq = rl["eval_freq"]
    n_eval = rl["n_episodes_eval"]

    logger = EpisodeLogger(log_dir / "train_dqn_forecast.csv")
    best_eval_reward = -float("inf")

    for ep in range(n_episodes):
        agent.update_epsilon(ep)
        obs_full, _ = env.reset(seed=seed + ep)
        done = False
        ep_reward = 0.0
        ep_losses = []
        prev_store_obs = _split_obs(obs_full, env.n_stores, per_store_obs)

        while not done:
            actions = []
            for s in range(env.n_stores):
                mask = agent.compute_action_mask(
                    prev_store_obs[s], n_products, env._step
                )
                action = agent.select_action(
                    prev_store_obs[s], training=True, action_mask=mask
                )
                actions.append(action)

            obs_full, reward, terminated, truncated, info = env.step(actions)
            done = terminated or truncated
            curr_store_obs = _split_obs(obs_full, env.n_stores, per_store_obs)

            store_rewards = info["store_rewards"]
            for s in range(env.n_stores):
                agent.store_transition(
                    state=prev_store_obs[s],
                    action=actions[s],
                    reward=store_rewards[s] / reward_scale,
                    next_state=curr_store_obs[s],
                    done=done,
                    store_idx=s,
                )

            loss = agent.update()
            if loss is not None:
                ep_losses.append(loss)

            ep_reward += reward
            prev_store_obs = curr_store_obs

        mean_loss = float(np.mean(ep_losses)) if ep_losses else 0.0

        # Periodic evaluation
        eval_reward = float("nan")
        if ep % eval_freq == 0:
            eval_reward = _evaluate(
                cfg, stores, products, historical_sales, analog_sim,
                agent, forecaster, n_eval, seed=seed + 50000 + ep,
            )
            if eval_reward > best_eval_reward:
                best_eval_reward = eval_reward
                agent.save(str(ckpt_dir / "best_dqn_forecast.pt"))
            if verbose:
                lr = agent.optimizer.param_groups[0]["lr"]
                print(
                    f"[DQN+F] eval ep={ep:4d} | "
                    f"mean_reward={eval_reward:.1f} | best={best_eval_reward:.1f} | "
                    f"lr={lr:.2e}",
                    flush=True,
                )

        logger.log(
            episode=ep,
            reward=ep_reward,
            epsilon=agent.epsilon,
            mean_loss=mean_loss,
            step_count=agent._step_count,
            eval_reward=eval_reward,
        )

        if verbose and ep % 50 == 0:
            print(
                f"[DQN+F] ep={ep:4d} | reward={ep_reward:9.1f} | "
                f"eps={agent.epsilon:.3f} | loss={mean_loss:.4f}",
                flush=True,
            )

    logger.close()
    return agent


# ======================================================================
# Evaluation
# ======================================================================


def _evaluate(
    cfg, stores, products, historical_sales, analog_sim,
    agent, forecaster, n_eval, seed,
):
    """Evaluate DQN agent with forecaster-wrapped env."""
    scorer = AnalogScorer(products, historical_sales, analog_sim)
    scorer.fit([s.store_id for s in stores])
    hist_stats = scorer.all_hist_stats([s.store_id for s in stores])

    base_env = RetailEnv(
        cfg, stores=stores, products=products, scorer=scorer,
        hist_stats=hist_stats, seed=seed,
    )
    env = ForecastEnvWrapper(base_env, forecaster)
    per_store_obs = env.obs_size
    n_products = len(products)
    rewards = []

    for ep in range(n_eval):
        obs_full, _ = env.reset(seed=seed + ep)
        done = False
        ep_reward = 0.0
        prev_store_obs = _split_obs(obs_full, env.n_stores, per_store_obs)

        while not done:
            actions = []
            for s in range(env.n_stores):
                mask = agent.compute_action_mask(
                    prev_store_obs[s], n_products, env._step
                )
                action = agent.select_action(
                    prev_store_obs[s], training=False, action_mask=mask
                )
                actions.append(action)
            obs_full, reward, terminated, truncated, _ = env.step(actions)
            done = terminated or truncated
            ep_reward += reward
            prev_store_obs = _split_obs(obs_full, env.n_stores, per_store_obs)

        rewards.append(ep_reward)

    return float(np.mean(rewards))


# ======================================================================
# Helpers
# ======================================================================


def _split_obs(obs_full, n_stores, per_store_size):
    return [
        obs_full[s * per_store_size : (s + 1) * per_store_size]
        for s in range(n_stores)
    ]


# ======================================================================
# CLI
# ======================================================================


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train DQN with demand forecaster on main retail env"
    )
    parser.add_argument("--config", default="configs/main.yaml")
    parser.add_argument(
        "--skip-phase1", action="store_true",
        help="Skip forecaster training, load from checkpoint",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed = cfg.get("seed", 42)
    set_global_seed(seed)

    # ── Build shared data ──────────────────────────────────────────────
    gen = SyntheticDataGenerator(cfg, seed=seed)
    stores = gen.generate_stores()
    products = gen.generate_products()
    historical_sales = gen.generate_historical_sales(stores, products)
    analog_sim = gen.generate_analog_similarity(products)

    ckpt_dir = Path(cfg["paths"]["checkpoint_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir = Path(cfg["paths"]["log_dir"])
    log_dir.mkdir(parents=True, exist_ok=True)

    # ── Phase 1: Forecaster ────────────────────────────────────────────
    if args.skip_phase1:
        forecaster_path = str(ckpt_dir / "forecaster.pt")
        print(f"[Phase 1] Loading pre-trained forecaster from {forecaster_path}")
        forecaster = DemandForecaster.load(forecaster_path)
    else:
        forecaster = phase1_forecaster(
            cfg, stores, products, historical_sales, analog_sim, ckpt_dir,
        )

    # ── Phase 2: DQN + Forecaster ──────────────────────────────────────
    print("\n" + "=" * 60)
    print("[Phase 2] Training DQN with forecaster-augmented environment")
    print("=" * 60 + "\n")

    agent = phase2_dqn(
        cfg, stores, products, historical_sales, analog_sim,
        forecaster, ckpt_dir, log_dir,
    )

    print("\nTraining complete.")
    print(f"  Forecaster checkpoint: {ckpt_dir / 'forecaster.pt'}")
    print(f"  DQN checkpoint:        {ckpt_dir / 'best_dqn_forecast.pt'}")
    print(f"  Training log:          {log_dir / 'train_dqn_forecast.csv'}")


if __name__ == "__main__":
    main()
