"""
Training script for the toy environment (tabular Q-learning).

Usage:
    python -m src.training.train_toy --config configs/toy.yaml
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from ..environment.toy_env import ToyEnv
from ..agents.tabular_q import TabularQAgent
from ..utils.config import load_config
from ..utils.seeding import set_global_seed
from ..utils.logging import EpisodeLogger


def train_toy(cfg: dict, verbose: bool = True) -> TabularQAgent:
    """
    Train a tabular Q-learning agent on the toy environment.

    Parameters
    ----------
    cfg : dict
        Config dict (should have 'tabular_q' and 'toy' keys or use defaults).
    verbose : bool

    Returns
    -------
    agent : TabularQAgent
    """
    seed = cfg.get("seed", 0)
    set_global_seed(seed)

    env = ToyEnv(cfg, seed=seed)
    qcfg = cfg.get("tabular_q", {})

    agent = TabularQAgent(
        n_states=env.n_states,
        n_actions=env.n_actions,
        alpha=qcfg.get("alpha", 0.1),
        gamma=qcfg.get("gamma", 0.99),
        epsilon_start=qcfg.get("epsilon_start", 1.0),
        epsilon_end=qcfg.get("epsilon_end", 0.05),
        epsilon_decay=qcfg.get("epsilon_decay", 0.995),
        seed=seed,
    )

    n_episodes = qcfg.get("n_episodes", 2000)
    eval_freq = qcfg.get("eval_freq", 100)
    n_eval = qcfg.get("n_eval_episodes", 20)

    log_dir = Path(cfg["paths"]["log_dir"])
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = EpisodeLogger(log_dir / "train_toy.csv")

    ckpt_dir = Path(cfg["paths"]["checkpoint_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    best_eval_reward = -float("inf")

    for ep in range(n_episodes):
        state, _ = env.reset()
        done = False
        ep_reward = 0.0
        ep_steps = 0
        ep_td_errors = []

        while not done:
            action = agent.select_action(state, training=True)
            next_state, reward, terminated, truncated, info = env.step(action)
            td_err = agent.update(state, action, reward, next_state, terminated)
            ep_td_errors.append(td_err)
            ep_reward += reward
            ep_steps += 1
            done = terminated or truncated
            state = next_state

        agent.end_episode()
        mean_td = float(np.mean(ep_td_errors)) if ep_td_errors else 0.0

        # Periodic evaluation — use ep-dependent seed so trajectories vary
        eval_reward = float("nan")
        if ep % eval_freq == 0:
            eval_reward = _evaluate_toy(env, agent, n_eval, seed=seed + 10000 + ep)
            if eval_reward > best_eval_reward:
                best_eval_reward = eval_reward
                agent.save(str(ckpt_dir / "best_q_table.npy"))
            if verbose:
                print(
                    f"[Toy] eval ep={ep:4d} | "
                    f"mean_reward={eval_reward:.1f} | best={best_eval_reward:.1f}"
                )

        logger.log(
            episode=ep,
            reward=ep_reward,
            epsilon=agent.epsilon,
            mean_td_error=mean_td,
            steps=ep_steps,
            eval_reward=eval_reward,
        )

        if verbose and ep % 200 == 0:
            print(f"[Toy] ep={ep:4d} | reward={ep_reward:8.1f} | eps={agent.epsilon:.3f}")

    logger.close()
    return agent


def _evaluate_toy(env: ToyEnv, agent: TabularQAgent, n_eval: int, seed: int) -> float:
    rewards = []
    for ep in range(n_eval):
        state, _ = env.reset(seed=seed + ep)
        done = False
        ep_reward = 0.0
        while not done:
            action = agent.select_action(state, training=False)
            next_state, reward, terminated, truncated, _ = env.step(action)
            ep_reward += reward
            done = terminated or truncated
            state = next_state
        rewards.append(ep_reward)
    return float(np.mean(rewards))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train tabular Q on toy env")
    parser.add_argument("--config", default="configs/toy.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    agent = train_toy(cfg, verbose=True)
    print("Training complete.")


if __name__ == "__main__":
    main()
