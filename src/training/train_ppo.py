"""
Training script for the PPO agent.

Key differences from DQN/SARSA training:
  - select_action returns (action, log_prob, value) during training
  - Transitions stored with log_prob and value (needed for GAE)
  - agent.update() is called every n_episodes_per_update episodes
    (not every step) — PPO requires on-policy rollouts

Usage:
    python -m src.training.train_ppo --config configs/main.yaml
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from ..environment.retail_env import RetailEnv
from ..agents.ppo import PPOAgent
from ..data.synthetic import SyntheticDataGenerator
from ..scoring.analog_scorer import AnalogScorer
from ..utils.config import load_config
from ..utils.seeding import set_global_seed
from ..utils.logging import EpisodeLogger


def train_ppo(cfg: dict, verbose: bool = True) -> PPOAgent:
    """Train a PPO agent. Returns trained agent."""
    seed = cfg.get("seed", 42)
    set_global_seed(seed)

    gen = SyntheticDataGenerator(cfg, seed=seed)
    stores           = gen.generate_stores()
    products         = gen.generate_products()
    historical_sales = gen.generate_historical_sales(stores, products)
    analog_sim       = gen.generate_analog_similarity(products)

    scorer = AnalogScorer(products, historical_sales, analog_sim)
    scorer.fit([s.store_id for s in stores])
    hist_stats = scorer.all_hist_stats([s.store_id for s in stores])

    env = RetailEnv(cfg, stores=stores, products=products, scorer=scorer,
                    hist_stats=hist_stats, seed=seed)

    rl            = cfg["rl"]
    ppo_cfg       = cfg.get("ppo", {})
    per_store_obs = env.obs_size
    n_actions     = env.n_actions
    reward_scale  = float(cfg["reward"].get("reward_scale", 1.0))
    n_ep_update   = int(ppo_cfg.get("n_episodes_per_update", 4))

    agent = PPOAgent(
        obs_dim=per_store_obs,
        n_actions=n_actions,
        cfg=cfg,
        seed=seed,
    )

    n_episodes = rl["n_episodes_train"]
    eval_freq  = rl["eval_freq"]
    n_eval     = rl["n_episodes_eval"]

    log_dir  = Path(cfg["paths"]["log_dir"])
    ckpt_dir = Path(cfg["paths"]["checkpoint_dir"])
    log_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    logger = EpisodeLogger(log_dir / "train_ppo.csv")
    best_eval_reward = -float("inf")

    for ep in range(n_episodes):
        obs_full, _ = env.reset(seed=seed + ep)
        done        = False
        ep_reward   = 0.0
        prev_obs    = _split_obs(obs_full, env.n_stores, per_store_obs)

        while not done:
            # PPO select_action returns (action, log_prob, value) during training
            results    = [agent.select_action(prev_obs[s], training=True) for s in range(env.n_stores)]
            actions    = [r[0] for r in results]
            log_probs  = [r[1] for r in results]
            values     = [r[2] for r in results]

            obs_full, reward, terminated, truncated, info = env.step(actions)
            done     = terminated or truncated
            curr_obs = _split_obs(obs_full, env.n_stores, per_store_obs)

            store_rewards = info["store_rewards"]
            for s in range(env.n_stores):
                agent.store_transition(
                    state=prev_obs[s],
                    action=actions[s],
                    log_prob=log_probs[s],
                    reward=store_rewards[s] / reward_scale,
                    value=values[s],
                    done=done,
                )

            ep_reward += reward
            prev_obs   = curr_obs

        # Update every n_ep_update episodes
        mean_loss = 0.0
        if (ep + 1) % n_ep_update == 0:
            loss = agent.update()
            mean_loss = loss if loss is not None else 0.0

        eval_reward = float("nan")
        if ep % eval_freq == 0:
            eval_reward = _evaluate_ppo(
                cfg, stores, products, historical_sales, analog_sim, agent, n_eval,
                seed=seed + 10000 + ep,
            )
            if eval_reward > best_eval_reward:
                best_eval_reward = eval_reward
                agent.save(str(ckpt_dir / "best_ppo.pt"))
            if verbose:
                print(
                    f"[PPO] eval ep={ep:4d} | "
                    f"mean_reward={eval_reward:.1f} | best={best_eval_reward:.1f}"
                )

        logger.log(
            episode=ep,
            reward=ep_reward,
            epsilon=0.0,
            mean_loss=mean_loss,
            step_count=agent._step_count,
            eval_reward=eval_reward,
        )

        if verbose and ep % 50 == 0:
            print(
                f"[PPO]  ep={ep:4d} | reward={ep_reward:9.1f} | loss={mean_loss:.4f}"
            )

    logger.close()
    return agent


def _split_obs(obs_full, n_stores, per_store_size):
    return [obs_full[s * per_store_size:(s + 1) * per_store_size] for s in range(n_stores)]


def _evaluate_ppo(cfg, stores, products, historical_sales, analog_sim, agent, n_eval, seed):
    scorer = AnalogScorer(products, historical_sales, analog_sim)
    scorer.fit([s.store_id for s in stores])
    hist_stats = scorer.all_hist_stats([s.store_id for s in stores])

    env = RetailEnv(cfg, stores=stores, products=products, scorer=scorer,
                    hist_stats=hist_stats, seed=seed)
    per_store_obs = env.obs_size
    rewards = []

    for ep in range(n_eval):
        obs_full, _ = env.reset(seed=seed + ep)
        done      = False
        ep_reward = 0.0
        prev_obs  = _split_obs(obs_full, env.n_stores, per_store_obs)

        while not done:
            actions = [
                agent.select_action(prev_obs[s], training=False)
                for s in range(env.n_stores)
            ]
            obs_full, reward, terminated, truncated, _ = env.step(actions)
            done      = terminated or truncated
            ep_reward += reward
            prev_obs  = _split_obs(obs_full, env.n_stores, per_store_obs)

        rewards.append(ep_reward)

    return float(np.mean(rewards))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train PPO on retail env")
    parser.add_argument("--config", default="configs/main.yaml")
    args = parser.parse_args()

    cfg   = load_config(args.config)
    agent = train_ppo(cfg, verbose=True)
    print("Training complete.")


if __name__ == "__main__":
    main()