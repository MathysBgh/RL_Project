"""
Training script for the main DQN agent.

Architecture:
  - One shared DQN acts per-store (same network, different store obs).
  - At each step, the agent acts once per store (n_stores actions per episode-step).
  - Transitions are stored per-store (each store contributes independently to the buffer).

Usage:
    python -m src.training.train_dqn --config configs/main.yaml
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from ..environment.retail_env import RetailEnv
from ..agents.dqn import DQNAgent
from ..data.synthetic import SyntheticDataGenerator
from ..scoring.analog_scorer import AnalogScorer
from ..utils.config import load_config
from ..utils.seeding import set_global_seed
from ..utils.logging import EpisodeLogger


def train_dqn(cfg: dict, verbose: bool = True) -> DQNAgent:
    """
    Train a DQN agent on the main retail environment.

    Returns trained DQNAgent.
    """
    seed = cfg.get("seed", 42)
    set_global_seed(seed)

    # ── Build data and environment ────────────────────────────────────────────
    gen = SyntheticDataGenerator(cfg, seed=seed)
    stores = gen.generate_stores()
    products = gen.generate_products()
    historical_sales = gen.generate_historical_sales(stores, products)
    analog_sim = gen.generate_analog_similarity(products)

    scorer = AnalogScorer(products, historical_sales, analog_sim)
    scorer.fit([s.store_id for s in stores])
    hist_stats = scorer.all_hist_stats([s.store_id for s in stores])

    env = RetailEnv(cfg, stores=stores, products=products, scorer=scorer,
                    hist_stats=hist_stats, seed=seed)

    rl = cfg["rl"]
    # Per-store obs size
    per_store_obs = env.obs_size
    n_actions = env.n_actions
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

    log_dir = Path(cfg["paths"]["log_dir"])
    log_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = Path(cfg["paths"]["checkpoint_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    logger = EpisodeLogger(log_dir / "train_dqn.csv")
    best_eval_reward = -float("inf")

    for ep in range(n_episodes):
        agent.update_epsilon(ep)
        obs_full, _ = env.reset(seed=seed + ep)
        done = False
        ep_reward = 0.0
        ep_losses = []
        prev_store_obs = _split_obs(obs_full, env.n_stores, per_store_obs)

        while not done:
            # One action per store (shared policy)
            actions = [
                agent.select_action(prev_store_obs[s], training=True)
                for s in range(env.n_stores)
            ]

            obs_full, reward, terminated, truncated, info = env.step(actions)
            done = terminated or truncated
            curr_store_obs = _split_obs(obs_full, env.n_stores, per_store_obs)

            # Store one transition per store using that store's LOCAL reward,
            # scaled by reward_scale so Q-values stay in a stable range.
            # Stores are independent in Phase 1 (no shared warehouse, no
            # cross-store coupling), so store i's action only affects store i's
            # inventory and reward. Using global_reward/n_stores would add
            # noise from other stores' demand outcomes, harming credit assignment.
            store_rewards = info["store_rewards"]  # list[float], length n_stores
            for s in range(env.n_stores):
                agent.store_transition(
                    state=prev_store_obs[s],
                    action=actions[s],
                    reward=store_rewards[s] / reward_scale,
                    next_state=curr_store_obs[s],
                    done=done,
                )

            loss = agent.update()
            if loss is not None:
                ep_losses.append(loss)

            ep_reward += reward
            prev_store_obs = curr_store_obs

        mean_loss = float(np.mean(ep_losses)) if ep_losses else 0.0

        # Periodic evaluation — ep-dependent seed for varied trajectories
        eval_reward = float("nan")
        if ep % eval_freq == 0:
            eval_reward = _evaluate_dqn(
                cfg, stores, products, historical_sales, analog_sim, agent, n_eval,
                seed=seed + 10000 + ep,
            )
            if eval_reward > best_eval_reward:
                best_eval_reward = eval_reward
                agent.save(str(ckpt_dir / "best_dqn.pt"))
            if verbose:
                print(
                    f"[DQN] eval ep={ep:4d} | "
                    f"mean_reward={eval_reward:.1f} | best={best_eval_reward:.1f}"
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
                f"[DQN] ep={ep:4d} | reward={ep_reward:9.1f} | "
                f"eps={agent.epsilon:.3f} | loss={mean_loss:.4f}"
            )

    logger.close()
    return agent


def _split_obs(
    obs_full: np.ndarray, n_stores: int, per_store_size: int
) -> list[np.ndarray]:
    """Split the full concatenated observation into per-store chunks."""
    return [
        obs_full[s * per_store_size: (s + 1) * per_store_size]
        for s in range(n_stores)
    ]


def _evaluate_dqn(cfg, stores, products, historical_sales, analog_sim, agent, n_eval, seed):
    scorer = AnalogScorer(products, historical_sales, analog_sim)
    scorer.fit([s.store_id for s in stores])
    hist_stats = scorer.all_hist_stats([s.store_id for s in stores])

    env = RetailEnv(cfg, stores=stores, products=products, scorer=scorer,
                    hist_stats=hist_stats, seed=seed)
    per_store_obs = env.obs_size
    rewards = []

    for ep in range(n_eval):
        obs_full, _ = env.reset(seed=seed + ep)
        done = False
        ep_reward = 0.0
        prev_store_obs = _split_obs(obs_full, env.n_stores, per_store_obs)

        while not done:
            actions = [
                agent.select_action(prev_store_obs[s], training=False)
                for s in range(env.n_stores)
            ]
            obs_full, reward, terminated, truncated, _ = env.step(actions)
            done = terminated or truncated
            ep_reward += reward
            prev_store_obs = _split_obs(obs_full, env.n_stores, per_store_obs)

        rewards.append(ep_reward)

    return float(np.mean(rewards))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train DQN on main retail env")
    parser.add_argument("--config", default="configs/main.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    agent = train_dqn(cfg, verbose=True)
    print("Training complete.")


if __name__ == "__main__":
    main()
