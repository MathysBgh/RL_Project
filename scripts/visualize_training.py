"""
Training visualization script.

Reads CSV logs produced by train_toy.py and train_dqn.py and generates
a set of diagnostic plots saved to results/.

Usage:
    python scripts/visualize_training.py                      # both toy + DQN
    python scripts/visualize_training.py --mode toy
    python scripts/visualize_training.py --mode dqn
    python scripts/visualize_training.py --show               # show interactively
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# ── repo root on path ─────────────────────────────────────────────────────────
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from src.utils.config import load_config
from src.data.synthetic import SyntheticDataGenerator
from src.scoring.analog_scorer import AnalogScorer
from src.environment.retail_env import RetailEnv

matplotlib.rcParams.update({
    "figure.dpi": 120,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "font.size": 10,
})

COLORS = {
    "train": "#4C72B0",
    "eval":  "#DD8452",
    "smooth": "#C44E52",
    "epsilon": "#55A868",
    "loss": "#8172B2",
    "td":   "#937860",
}


# ── helpers ───────────────────────────────────────────────────────────────────

def smooth(values: np.ndarray, window: int = 20) -> np.ndarray:
    """Exponential moving average smoothing."""
    alpha = 2.0 / (window + 1)
    result = np.empty_like(values, dtype=float)
    result[0] = values[0]
    for i in range(1, len(values)):
        result[i] = alpha * values[i] + (1 - alpha) * result[i - 1]
    return result


def load_csv(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        print(f"[warn] log not found: {path}")
        return None
    df = pd.read_csv(path)
    # Replace "nan" strings with actual NaN
    df = df.replace("nan", float("nan"))
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def save_fig(fig: plt.Figure, path: Path, show: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    print(f"Saved: {path}")
    if show:
        plt.show()
    plt.close(fig)


# ── Toy plots ─────────────────────────────────────────────────────────────────

def plot_toy(df: pd.DataFrame, out_dir: Path, show: bool) -> None:
    fig = plt.figure(figsize=(14, 10))
    fig.suptitle("Toy Environment — Tabular Q-Learning Training", fontsize=13, fontweight="bold")
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.4, wspace=0.35)

    episodes = df["episode"].values
    rewards  = df["reward"].values
    epsilon  = df["epsilon"].values
    td_err   = df["mean_td_error"].values

    eval_mask = df["eval_reward"].notna()
    eval_ep   = df.loc[eval_mask, "episode"].values
    eval_rew  = df.loc[eval_mask, "eval_reward"].values

    # ── 1. Training reward ────────────────────────────────────────────────────
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(episodes, rewards, color=COLORS["train"], alpha=0.3, lw=0.8, label="Train reward")
    ax1.plot(episodes, smooth(rewards, 50), color=COLORS["smooth"], lw=1.8, label="EMA-50")
    if len(eval_ep):
        ax1.plot(eval_ep, eval_rew, "o-", color=COLORS["eval"], ms=4, lw=1.5, label="Eval reward")
    ax1.set_title("Episode Reward")
    ax1.set_xlabel("Episode")
    ax1.set_ylabel("Total reward")
    ax1.legend(fontsize=8)

    # ── 2. Epsilon decay ──────────────────────────────────────────────────────
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(episodes, epsilon, color=COLORS["epsilon"], lw=1.5)
    ax2.set_title("Exploration Rate (epsilon)")
    ax2.set_xlabel("Episode")
    ax2.set_ylabel("epsilon")
    ax2.set_ylim(0, 1.05)

    # ── 3. TD error ───────────────────────────────────────────────────────────
    ax3 = fig.add_subplot(gs[1, 0])
    ax3.plot(episodes, td_err, color=COLORS["td"], alpha=0.4, lw=0.8, label="Mean TD error")
    ax3.plot(episodes, smooth(td_err, 50), color=COLORS["smooth"], lw=1.8, label="EMA-50")
    ax3.set_title("Mean TD Error per Episode")
    ax3.set_xlabel("Episode")
    ax3.set_ylabel("TD error")
    ax3.legend(fontsize=8)

    # ── 4. Reward distribution (last 20% of training) ────────────────────────
    ax4 = fig.add_subplot(gs[1, 1])
    cutoff = int(0.8 * len(episodes))
    late_rewards = rewards[cutoff:]
    ax4.hist(late_rewards, bins=30, color=COLORS["train"], edgecolor="white", alpha=0.8)
    ax4.axvline(np.mean(late_rewards), color=COLORS["smooth"], lw=2,
                label=f"Mean = {np.mean(late_rewards):.0f}")
    ax4.set_title("Reward Distribution (last 20% of training)")
    ax4.set_xlabel("Total reward")
    ax4.set_ylabel("Count")
    ax4.legend(fontsize=8)

    save_fig(fig, out_dir / "toy_training.png", show)


# ── DQN plots ─────────────────────────────────────────────────────────────────

def plot_dqn(df: pd.DataFrame, out_dir: Path, show: bool) -> None:
    fig = plt.figure(figsize=(14, 12))
    fig.suptitle("Main Environment — DQN Training", fontsize=13, fontweight="bold")
    gs = gridspec.GridSpec(3, 2, figure=fig, hspace=0.45, wspace=0.35)

    episodes   = df["episode"].values
    rewards    = df["reward"].values
    epsilon    = df["epsilon"].values
    loss       = df["mean_loss"].values
    step_count = df["step_count"].values

    eval_mask = df["eval_reward"].notna()
    eval_ep   = df.loc[eval_mask, "episode"].values
    eval_rew  = df.loc[eval_mask, "eval_reward"].values

    w = min(20, max(5, len(episodes) // 10))  # adaptive smoothing window

    # ── 1. Training reward ────────────────────────────────────────────────────
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(episodes, rewards, color=COLORS["train"], alpha=0.3, lw=0.8, label="Train reward")
    ax1.plot(episodes, smooth(rewards, w), color=COLORS["smooth"], lw=2, label=f"EMA-{w}")
    ax1.set_title("Training Episode Reward (all stores)")
    ax1.set_xlabel("Episode")
    ax1.set_ylabel("Total reward")
    ax1.legend(fontsize=8)

    # ── 2. Eval reward ────────────────────────────────────────────────────────
    ax2 = fig.add_subplot(gs[0, 1])
    if len(eval_ep):
        ax2.plot(eval_ep, eval_rew, "o-", color=COLORS["eval"], ms=5, lw=1.5)
        ax2.axhline(np.nanmax(eval_rew), color=COLORS["smooth"], lw=1, ls="--",
                    label=f"Best = {np.nanmax(eval_rew):.0f}")
        ax2.legend(fontsize=8)
    ax2.set_title("Eval Reward (greedy policy)")
    ax2.set_xlabel("Episode")
    ax2.set_ylabel("Mean eval reward")

    # ── 3. Loss curve ─────────────────────────────────────────────────────────
    ax3 = fig.add_subplot(gs[1, 0])
    valid_loss = loss[loss > 0]
    valid_ep   = episodes[loss > 0]
    if len(valid_loss):
        ax3.plot(valid_ep, valid_loss, color=COLORS["loss"], alpha=0.4, lw=0.8, label="Loss")
        ax3.plot(valid_ep, smooth(valid_loss, w), color=COLORS["smooth"], lw=2, label=f"EMA-{w}")
    ax3.set_title("DQN Loss (Huber)")
    ax3.set_xlabel("Episode")
    ax3.set_ylabel("Loss")
    ax3.legend(fontsize=8)

    # ── 4. Epsilon decay ──────────────────────────────────────────────────────
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.plot(episodes, epsilon, color=COLORS["epsilon"], lw=1.5)
    ax4.set_title("Exploration Rate (epsilon)")
    ax4.set_xlabel("Episode")
    ax4.set_ylabel("epsilon")
    ax4.set_ylim(0, 1.05)

    # ── 5. Gradient steps ─────────────────────────────────────────────────────
    ax5 = fig.add_subplot(gs[2, 0])
    ax5.plot(episodes, step_count, color=COLORS["train"], lw=1.5)
    ax5.set_title("Cumulative Gradient Steps")
    ax5.set_xlabel("Episode")
    ax5.set_ylabel("Steps")

    # ── 6. Train vs eval overlay ──────────────────────────────────────────────
    ax6 = fig.add_subplot(gs[2, 1])
    ax6.plot(episodes, smooth(rewards, w), color=COLORS["train"], lw=1.5, label="Train (EMA)")
    if len(eval_ep):
        ax6.plot(eval_ep, eval_rew, "o-", color=COLORS["eval"], ms=4, lw=1.5, label="Eval")
    ax6.set_title("Train vs Eval Reward")
    ax6.set_xlabel("Episode")
    ax6.set_ylabel("Reward")
    ax6.legend(fontsize=8)

    save_fig(fig, out_dir / "dqn_training.png", show)


# ── Scorer heatmap ────────────────────────────────────────────────────────────

def plot_scorer(cfg: dict, out_dir: Path, show: bool) -> None:
    """Visualize Module A analog scorer output: score[store, product]."""
    seed = cfg.get("seed", 42)
    gen = SyntheticDataGenerator(cfg, seed=seed)
    stores   = gen.generate_stores()
    products = gen.generate_products()
    hist     = gen.generate_historical_sales(stores, products)
    sim      = gen.generate_analog_similarity(products)

    scorer = AnalogScorer(products, hist, sim)
    scorer.fit([s.store_id for s in stores])

    n_s = len(stores)
    n_p = len(products)
    matrix = np.zeros((n_s, n_p))
    for s in stores:
        matrix[s.store_id] = scorer.score(s.store_id)

    fig, axes = plt.subplots(1, 2, figsize=(16, 4))
    fig.suptitle("Module A — Analog Scorer Output", fontsize=13, fontweight="bold")

    # Heat map
    im = axes[0].imshow(matrix, aspect="auto", cmap="YlOrRd", vmin=0, vmax=1)
    axes[0].set_xlabel("Product index")
    axes[0].set_ylabel("Store index")
    axes[0].set_title("Score[store, product]")
    # Mark new products with a different x-tick colour
    n_old = sum(1 for p in products if not p.is_new_product)
    for idx in range(n_old, n_p):
        axes[0].axvline(idx - 0.5, color="blue", lw=0.5, alpha=0.4)
    axes[0].axvline(n_old - 0.5, color="blue", lw=1.5, alpha=0.8, label=f"New products (>={n_old})")
    axes[0].legend(fontsize=7, loc="upper right")
    plt.colorbar(im, ax=axes[0], label="Score")

    # Per-store rank of top-5 products
    ax2 = axes[1]
    bar_width = 0.15
    x = np.arange(5)  # top-5 products
    for s_idx, store in enumerate(stores):
        rank = scorer.rank(store.store_id)[:5]
        scores = [matrix[s_idx, r] for r in rank]
        ax2.bar(x + s_idx * bar_width, scores, bar_width,
                label=store.display_name, alpha=0.85)
    ax2.set_title("Top-5 Product Scores per Store")
    ax2.set_xlabel("Rank position")
    ax2.set_ylabel("Score")
    ax2.set_xticks(x + bar_width * (n_s / 2))
    ax2.set_xticklabels([f"Rank {i+1}" for i in range(5)])
    ax2.legend(fontsize=7)

    save_fig(fig, out_dir / "scorer_heatmap.png", show)


# ── Episode rollout ───────────────────────────────────────────────────────────

def plot_episode_rollout(cfg: dict, out_dir: Path, show: bool) -> None:
    """Run one greedy episode and plot week-by-week metrics."""
    seed = cfg.get("seed", 42)
    gen = SyntheticDataGenerator(cfg, seed=seed)
    stores   = gen.generate_stores()
    products = gen.generate_products()
    hist     = gen.generate_historical_sales(stores, products)
    sim      = gen.generate_analog_similarity(products)

    scorer = AnalogScorer(products, hist, sim)
    scorer.fit([s.store_id for s in stores])

    env = RetailEnv(cfg, stores=stores, products=products, scorer=scorer, seed=seed)

    # Try loading a saved checkpoint if available
    ckpt_path = ROOT / cfg["paths"]["checkpoint_dir"] / "best_dqn.pt"
    agent_loaded = False
    if ckpt_path.exists():
        try:
            import torch
            from src.agents.dqn import DQNAgent
            agent = DQNAgent(obs_dim=env.obs_size, n_actions=env.n_actions, cfg=cfg, seed=seed)
            agent.load(str(ckpt_path))
            agent_loaded = True
            print(f"Loaded checkpoint: {ckpt_path}")
        except Exception as e:
            print(f"Could not load checkpoint ({e}), using medium-replenishment heuristic.")

    obs_full, _ = env.reset(seed=seed)
    per_store = env.obs_size
    n_stores  = env.n_stores

    weekly_rewards, weekly_sales, weekly_stockouts, weekly_weight = [], [], [], []
    done = False

    while not done:
        if agent_loaded:
            store_obs = [obs_full[s * per_store:(s + 1) * per_store] for s in range(n_stores)]
            actions = [agent.select_action(store_obs[s], training=False) for s in range(n_stores)]
        else:
            actions = [env._encode_action(1, 1, 2)] * n_stores  # medium width/depth, aggressive replen

        obs_full, reward, terminated, truncated, info = env.step(actions)
        done = terminated or truncated

        weekly_rewards.append(reward)
        weekly_sales.append(np.array(info["sales"]).sum())
        weekly_stockouts.append(np.array(info["stockouts"]).sum())
        weekly_weight.append(
            sum(inv.weight_used_kg for inv in env._inventories)
        )

    steps = list(range(1, len(weekly_rewards) + 1))

    fig, axes = plt.subplots(2, 2, figsize=(14, 8))
    label = "Best checkpoint" if agent_loaded else "Heuristic (medium replen)"
    fig.suptitle(f"Episode Rollout — {label}", fontsize=13, fontweight="bold")

    # 1. Per-step reward
    axes[0, 0].bar(steps, weekly_rewards, color=COLORS["train"], alpha=0.85)
    axes[0, 0].axhline(np.mean(weekly_rewards), color=COLORS["smooth"], lw=1.5,
                       ls="--", label=f"Mean = {np.mean(weekly_rewards):.0f}")
    axes[0, 0].set_title("Per-Decision-Step Reward")
    axes[0, 0].set_xlabel("Decision step")
    axes[0, 0].set_ylabel("Reward")
    axes[0, 0].legend(fontsize=8)

    # 2. Sales vs stockouts
    axes[0, 1].bar(steps, weekly_sales, color=COLORS["train"], alpha=0.8, label="Sales (units)")
    axes[0, 1].bar(steps, weekly_stockouts, color=COLORS["smooth"], alpha=0.8, label="Stockouts (units)")
    axes[0, 1].set_title("Sales vs Stockouts (all stores)")
    axes[0, 1].set_xlabel("Decision step")
    axes[0, 1].set_ylabel("Units")
    axes[0, 1].legend(fontsize=8)

    # 3. Cumulative reward
    cum_reward = np.cumsum(weekly_rewards)
    axes[1, 0].plot(steps, cum_reward, color=COLORS["eval"], lw=2, marker="o", ms=4)
    axes[1, 0].set_title("Cumulative Episode Reward")
    axes[1, 0].set_xlabel("Decision step")
    axes[1, 0].set_ylabel("Cumulative reward")

    # 4. Total stock weight across all stores
    total_capacity = sum(s.capacity_kg for s in stores)
    axes[1, 1].plot(steps, weekly_weight, color=COLORS["td"], lw=2, marker="o", ms=4, label="Used (kg)")
    axes[1, 1].axhline(total_capacity, color="red", lw=1, ls="--",
                       label=f"Max capacity ({total_capacity:.0f} kg)")
    axes[1, 1].set_title("Total Stock Weight (all stores)")
    axes[1, 1].set_xlabel("Decision step")
    axes[1, 1].set_ylabel("kg")
    axes[1, 1].legend(fontsize=8)

    # Mark mid-season
    mid = cfg["episode"].get("mid_season_step", cfg["episode"].get("mid_season_week", 12))
    for ax in axes.flat:
        ax.axvline(mid, color="purple", lw=1, ls=":", alpha=0.7)
        ax.text(mid + 0.1, ax.get_ylim()[1] * 0.95, "mid-season",
                color="purple", fontsize=7, va="top")

    plt.tight_layout()
    save_fig(fig, out_dir / "episode_rollout.png", show)


# ── Q-table heatmap (toy) ─────────────────────────────────────────────────────

def plot_qtable(cfg: dict, out_dir: Path, show: bool) -> None:
    """Visualize the learned Q-table for the toy environment."""
    ckpt = ROOT / cfg["paths"]["checkpoint_dir"] / "best_q_table.npy"
    if not ckpt.exists():
        print(f"[warn] Q-table not found at {ckpt}")
        return

    Q = np.load(str(ckpt))  # shape (n_states, n_actions)

    from src.environment.toy_env import ToyEnv
    env = ToyEnv(cfg)
    n_weeks = env.n_weeks
    n_bins  = ToyEnv.N_STOCK_BINS
    action_names = ["No replen.", "Light replen.", "Heavy replen."]

    # Reshape to (n_weeks, n_stock_bins, n_actions)
    Q_3d = Q.reshape(n_weeks, n_bins, len(action_names))
    best_action = np.argmax(Q_3d, axis=-1)  # (n_weeks, n_bins)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Toy Env — Learned Q-Table", fontsize=13, fontweight="bold")

    # Q-value heatmap (max Q per state)
    max_Q = Q_3d.max(axis=-1)
    im = axes[0].imshow(max_Q.T, aspect="auto", cmap="viridis", origin="lower")
    axes[0].set_xlabel("Week")
    axes[0].set_ylabel("Stock bin (0=empty, 3=full)")
    axes[0].set_title("Max Q-value per state")
    axes[0].set_yticks(range(n_bins))
    axes[0].set_yticklabels(["empty", "low", "medium", "high"])
    plt.colorbar(im, ax=axes[0], label="Max Q-value")

    # Best action heatmap
    cmap_actions = matplotlib.colors.ListedColormap(["#DD8452", "#4C72B0", "#55A868"])
    im2 = axes[1].imshow(best_action.T, aspect="auto", cmap=cmap_actions,
                         vmin=0, vmax=2, origin="lower")
    axes[1].set_xlabel("Week")
    axes[1].set_ylabel("Stock bin")
    axes[1].set_title("Greedy Policy (best action per state)")
    axes[1].set_yticks(range(n_bins))
    axes[1].set_yticklabels(["empty", "low", "medium", "high"])
    cbar = plt.colorbar(im2, ax=axes[1], ticks=[0, 1, 2])
    cbar.ax.set_yticklabels(action_names, fontsize=8)

    save_fig(fig, out_dir / "qtable.png", show)


# ── main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize training results")
    parser.add_argument("--mode", choices=["toy", "dqn", "both"], default="both")
    parser.add_argument("--show", action="store_true", help="Display plots interactively")
    parser.add_argument("--toy-config",  default="configs/toy.yaml")
    parser.add_argument("--main-config", default="configs/main.yaml")
    args = parser.parse_args()

    toy_cfg  = load_config(args.toy_config)
    main_cfg = load_config(args.main_config)

    toy_log  = ROOT / toy_cfg["paths"]["log_dir"]  / "train_toy.csv"
    dqn_log  = ROOT / main_cfg["paths"]["log_dir"] / "train_dqn.csv"
    out_dir  = ROOT / "results"

    if args.mode in ("toy", "both"):
        print("\n--- Toy environment plots ---")
        df_toy = load_csv(toy_log)
        if df_toy is not None:
            plot_toy(df_toy, out_dir, args.show)
        plot_qtable(toy_cfg, out_dir, args.show)

    if args.mode in ("dqn", "both"):
        print("\n--- DQN plots ---")
        df_dqn = load_csv(dqn_log)
        if df_dqn is not None:
            plot_dqn(df_dqn, out_dir, args.show)
        plot_scorer(main_cfg, out_dir, args.show)
        plot_episode_rollout(main_cfg, out_dir, args.show)

    print(f"\nAll figures saved to: {out_dir}/")


if __name__ == "__main__":
    main()
