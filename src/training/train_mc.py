"""
Training script for the Monte Carlo Step-Bandit agent.

Uses a REDUCED action space: only 6 actions (no-replen + 5 depth levels with
full width and aggressive replenishment). This gives 24×6=144 Q-values instead
of 24×45=1080, so each Q-value gets ~7× more samples and converges much faster.

The Q-table is warm-started with the taper_v2 schedule (proven to beat SS at 6155):
  Steps 0-7:   depth=5wk (deep stock early)
  Steps 8-13:  depth=4wk
  Steps 14-18: depth=3wk
  Steps 19-21: depth=2wk
  Steps 22-23: no replenishment (avoid leftover penalties)

Usage:
    python -m src.training.train_mc --config configs/main.yaml
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from ..environment.retail_env import RetailEnv
from ..agents.mc_step_bandit import MCStepBanditAgent
from ..data.synthetic import SyntheticDataGenerator
from ..scoring.analog_scorer import AnalogScorer
from ..utils.config import load_config
from ..utils.seeding import set_global_seed
from ..utils.logging import EpisodeLogger


# Reduced action space: 6 actions mapped to full env actions
# Full action encoding (no markdown): action = width*15 + depth*3 + replenishment
# We fix width=2 (all products) and replenishment=2 (aggressive), vary depth only.
# Action 0 = no replenishment (any depth, replen=0)
REDUCED_TO_ENV = [
    30,  # 0: no-replen  (w=2, d=0, r=0) — used near end of season
    32,  # 1: depth=1wk  (w=2, d=0, r=2)
    35,  # 2: depth=2wk  (w=2, d=1, r=2)
    38,  # 3: depth=3wk  (w=2, d=2, r=2)
    41,  # 4: depth=4wk  (w=2, d=3, r=2)
    44,  # 5: depth=5wk  (w=2, d=4, r=2)
]

# Taper_v2 warm-start: per-step preferred reduced action
TAPER_V2_SCHEDULE = (
    [5] * 8 +   # steps 0-7:   depth=5wk
    [4] * 6 +   # steps 8-13:  depth=4wk
    [3] * 5 +   # steps 14-18: depth=3wk
    [2] * 3 +   # steps 19-21: depth=2wk
    [0] * 2     # steps 22-23: no replen
)


def _warmstart_q_table(agent: MCStepBanditAgent, init_value: float = 2.0) -> None:
    """Bias Q-table toward taper_v2 schedule to accelerate convergence."""
    for step, preferred_action in enumerate(TAPER_V2_SCHEDULE):
        agent.q_table[step, preferred_action] = init_value


def train_mc(cfg: dict, verbose: bool = True) -> MCStepBanditAgent:
    """Train a Monte Carlo Step-Bandit agent with reduced action space."""
    seed = cfg.get("seed", 42)
    set_global_seed(seed)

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
    n_reduced_actions = len(REDUCED_TO_ENV)
    reward_scale = float(cfg["reward"].get("reward_scale", 1.0))

    agent = MCStepBanditAgent(
        n_steps=24,
        n_actions=n_reduced_actions,
        gamma=float(rl["gamma"]),
        epsilon_start=0.3,
        epsilon_end=0.02,
        epsilon_decay_episodes=int(rl["n_episodes_train"] * 0.6),
        seed=seed,
    )

    # Warm-start with taper_v2 knowledge
    _warmstart_q_table(agent, init_value=2.0)

    n_episodes = rl["n_episodes_train"]
    eval_freq = rl["eval_freq"]
    n_eval = rl["n_episodes_eval"]

    log_dir = Path(cfg["paths"]["log_dir"])
    log_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = Path(cfg["paths"]["checkpoint_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    logger = EpisodeLogger(log_dir / "train_mc.csv")
    best_eval_reward = -float("inf")

    for ep in range(n_episodes):
        agent.update_epsilon(ep)
        obs_full, _ = env.reset(seed=seed + ep)
        done = False
        ep_reward = 0.0
        step = 0

        while not done:
            # Select from reduced action space, map to env action
            reduced_action = agent.select_action(step, training=True)
            env_action = REDUCED_TO_ENV[reduced_action]
            actions = [env_action] * env.n_stores

            obs_full, reward, terminated, truncated, info = env.step(actions)
            done = terminated or truncated

            store_rewards = info["store_rewards"]
            avg_store_reward = sum(store_rewards) / len(store_rewards)
            agent.store_transition(step, reduced_action, avg_store_reward / reward_scale)

            ep_reward += reward
            step += 1

        agent.end_episode()

        eval_reward = float("nan")
        if ep % eval_freq == 0:
            eval_reward = _evaluate_mc(
                cfg, stores, products, historical_sales, analog_sim, agent, n_eval,
                seed=seed + 10000 + ep,
            )
            if eval_reward > best_eval_reward:
                best_eval_reward = eval_reward
                agent.save(str(ckpt_dir / "best_mc.npz"))
            if verbose:
                print(
                    f"[MC] eval ep={ep:4d} | "
                    f"mean_reward={eval_reward:.1f} | best={best_eval_reward:.1f}"
                )

        logger.log(
            episode=ep,
            reward=ep_reward,
            epsilon=agent.epsilon,
            mean_loss=0.0,
            step_count=ep,
            eval_reward=eval_reward,
        )

        if verbose and ep % 200 == 0:
            print(
                f"[MC]  ep={ep:4d} | reward={ep_reward:9.1f} | "
                f"eps={agent.epsilon:.3f}"
            )

    logger.close()
    return agent


def _evaluate_mc(cfg, stores, products, historical_sales, analog_sim, agent, n_eval, seed):
    scorer = AnalogScorer(products, historical_sales, analog_sim)
    scorer.fit([s.store_id for s in stores])
    hist_stats = scorer.all_hist_stats([s.store_id for s in stores])

    env = RetailEnv(cfg, stores=stores, products=products, scorer=scorer,
                    hist_stats=hist_stats, seed=seed)
    rewards = []

    for ep in range(n_eval):
        obs_full, _ = env.reset(seed=seed + ep)
        done = False
        ep_reward = 0.0
        step = 0

        while not done:
            reduced_action = agent.select_action(step, training=False)
            env_action = REDUCED_TO_ENV[reduced_action]
            actions = [env_action] * env.n_stores
            obs_full, reward, terminated, truncated, _ = env.step(actions)
            done = terminated or truncated
            ep_reward += reward
            step += 1

        rewards.append(ep_reward)

    return float(np.mean(rewards))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train MC Step-Bandit on retail env")
    parser.add_argument("--config", default="configs/main.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    agent = train_mc(cfg, verbose=True)
    print("Training complete.")


if __name__ == "__main__":
    main()
