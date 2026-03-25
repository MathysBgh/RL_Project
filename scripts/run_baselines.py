"""
Baseline comparison script.

Evaluates all policies on the same environment and prints a comparison table.

Policies evaluated:
  0. Random           — uniform random action each step
  1. Static template  — order top-K products once at week 0, never replenish
  2. Forecast + SS    — (s,S) policy using historical demand stats
                        *** STRONG BENCHMARK: has privileged access to pre-season
                        per-(store,product) demand mean and std. The RL agent
                        does NOT see this information. Direct reward comparison
                        is not information-matched. ***
  3. Similarity       — Module A scores + fixed medium action, aggressive replen
  4. DQN  (best ckpt) — loaded from checkpoints/main/best_dqn.pt   (if exists)
  5. SARSA(best ckpt) — loaded from checkpoints/main/best_sarsa.pt  (if exists)
  6. PPO  (best ckpt) — loaded from checkpoints/main/best_ppo.pt    (if exists)

Usage:
    python scripts/run_baselines.py
    python scripts/run_baselines.py --n-episodes 30
    python scripts/run_baselines.py --show
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from src.utils.config import load_config
from src.utils.seeding import set_global_seed
from src.data.synthetic import SyntheticDataGenerator
from src.scoring.analog_scorer import AnalogScorer
from src.environment.retail_env import RetailEnv
from src.baselines.static_template import StaticTemplateBaseline
from src.baselines.forecast_safety_stock import ForecastSafetyStockBaseline
from src.baselines.similarity_heuristic import SimilarityHeuristicBaseline


# ── helpers ───────────────────────────────────────────────────────────────────

def make_env(cfg, stores, products, scorer, seed, hist_stats=None):
    """Create a fresh RetailEnv instance (avoids state bleed between baselines)."""
    return RetailEnv(cfg, stores=stores, products=products, scorer=scorer,
                     hist_stats=hist_stats, seed=seed)


def run_random(env: RetailEnv, n_episodes: int, seed: int) -> dict:
    """Uniform-random action baseline."""
    rng = np.random.default_rng(seed)
    rewards = []
    for ep in range(n_episodes):
        env.reset(seed=seed + ep)
        done = False
        ep_reward = 0.0
        while not done:
            actions = [int(rng.integers(0, env.n_actions)) for _ in range(env.n_stores)]
            _, reward, terminated, truncated, _ = env.step(actions)
            ep_reward += reward
            done = terminated or truncated
        rewards.append(ep_reward)
    return {"mean_reward": float(np.mean(rewards)),
            "std_reward":  float(np.std(rewards)),
            "rewards": rewards}


def _eval_checkpoint(env, agent, n_episodes: int, seed: int) -> dict:
    """Evaluate a trained agent greedily for n_episodes."""
    rewards   = []
    per_store = env.obs_size
    for ep in range(n_episodes):
        obs_full, _ = env.reset(seed=seed + ep)
        done      = False
        ep_reward = 0.0
        while not done:
            store_obs = [obs_full[s * per_store:(s + 1) * per_store]
                         for s in range(env.n_stores)]
            actions   = [agent.select_action(store_obs[s], training=False)
                         for s in range(env.n_stores)]
            obs_full, reward, terminated, truncated, _ = env.step(actions)
            ep_reward += reward
            done = terminated or truncated
        rewards.append(ep_reward)
    return {"mean_reward": float(np.mean(rewards)),
            "std_reward":  float(np.std(rewards)),
            "rewards":     rewards}


def run_dqn(cfg, stores, products, scorer, n_episodes: int, seed: int,
            hist_stats=None) -> dict | None:
    """Load best DQN checkpoint and evaluate greedily."""
    ckpt = ROOT / cfg["paths"]["checkpoint_dir"] / "best_dqn.pt"
    if not ckpt.exists():
        print(f"  [skip] DQN checkpoint not found: {ckpt}")
        return None
    try:
        from src.agents.dqn import DQNAgent
    except ImportError:
        print("  [skip] PyTorch not available.")
        return None
    env   = make_env(cfg, stores, products, scorer, seed, hist_stats=hist_stats)
    agent = DQNAgent(obs_dim=env.obs_size, n_actions=env.n_actions, cfg=cfg, seed=seed)
    agent.load(str(ckpt))
    return _eval_checkpoint(env, agent, n_episodes, seed)


def run_sarsa(cfg, stores, products, scorer, n_episodes: int, seed: int,
              hist_stats=None) -> dict | None:
    """Load best SARSA checkpoint and evaluate greedily."""
    ckpt = ROOT / cfg["paths"]["checkpoint_dir"] / "best_sarsa.pt"
    if not ckpt.exists():
        print(f"  [skip] SARSA checkpoint not found: {ckpt}")
        return None
    try:
        from src.agents.sarsa import SARSAAgent
    except ImportError:
        print("  [skip] PyTorch not available.")
        return None
    env   = make_env(cfg, stores, products, scorer, seed, hist_stats=hist_stats)
    agent = SARSAAgent(obs_dim=env.obs_size, n_actions=env.n_actions, cfg=cfg, seed=seed)
    agent.load(str(ckpt))
    return _eval_checkpoint(env, agent, n_episodes, seed)


def run_ppo(cfg, stores, products, scorer, n_episodes: int, seed: int,
            hist_stats=None) -> dict | None:
    """Load best PPO checkpoint and evaluate greedily."""
    ckpt = ROOT / cfg["paths"]["checkpoint_dir"] / "best_ppo.pt"
    if not ckpt.exists():
        print(f"  [skip] PPO checkpoint not found: {ckpt}")
        return None
    try:
        from src.agents.ppo import PPOAgent
    except ImportError:
        print("  [skip] PyTorch not available.")
        return None
    env   = make_env(cfg, stores, products, scorer, seed, hist_stats=hist_stats)
    agent = PPOAgent(obs_dim=env.obs_size, n_actions=env.n_actions, cfg=cfg, seed=seed)
    agent.load(str(ckpt))
    return _eval_checkpoint(env, agent, n_episodes, seed)


def run_mc(cfg, stores, products, scorer, n_episodes: int, seed: int,
           hist_stats=None) -> dict | None:
    """Load best MC Step-Bandit checkpoint and evaluate greedily."""
    ckpt = ROOT / cfg["paths"]["checkpoint_dir"] / "best_mc.npz"
    if not ckpt.exists():
        print(f"  [skip] MC checkpoint not found: {ckpt}")
        return None
    from src.agents.mc_step_bandit import MCStepBanditAgent
    from src.training.train_mc import REDUCED_TO_ENV
    env   = make_env(cfg, stores, products, scorer, seed, hist_stats=hist_stats)
    # Detect reduced vs full action space from checkpoint
    data = np.load(str(ckpt))
    n_actions_ckpt = data["q_table"].shape[1]
    use_reduced = (n_actions_ckpt == len(REDUCED_TO_ENV))
    agent = MCStepBanditAgent(n_steps=24, n_actions=n_actions_ckpt, seed=seed)
    agent.load(str(ckpt))
    rewards = []
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed + ep)
        done = False
        ep_reward = 0.0
        step = 0
        while not done:
            action = agent.select_action(step, training=False)
            env_action = REDUCED_TO_ENV[action] if use_reduced else action
            actions = [env_action] * env.n_stores
            obs, reward, terminated, truncated, _ = env.step(actions)
            done = terminated or truncated
            ep_reward += reward
            step += 1
        rewards.append(ep_reward)
    return {"mean_reward": float(np.mean(rewards)),
            "std_reward":  float(np.std(rewards)),
            "rewards": rewards}


# ── main comparison ───────────────────────────────────────────────────────────

def run_comparison(cfg: dict, n_episodes: int = 20, seed: int = 9999) -> pd.DataFrame:
    set_global_seed(seed)

    # ── Shared data (same across all baselines) ───────────────────────────────
    print("Generating synthetic data...")
    gen = SyntheticDataGenerator(cfg, seed=seed)
    stores          = gen.generate_stores()
    products        = gen.generate_products()
    historical_sales = gen.generate_historical_sales(stores, products)
    analog_sim      = gen.generate_analog_similarity(products)

    scorer = AnalogScorer(products, historical_sales, analog_sim)
    scorer.fit([s.store_id for s in stores])
    hist_stats = scorer.all_hist_stats([s.store_id for s in stores])

    results = {}

    # ── 0. Random ─────────────────────────────────────────────────────────────
    print(f"\n[1/7] Random policy  ({n_episodes} episodes)...")
    t0 = time.time()
    env = make_env(cfg, stores, products, scorer, seed)
    results["Random"] = run_random(env, n_episodes, seed)
    print(f"      mean={results['Random']['mean_reward']:,.0f}  "
          f"std={results['Random']['std_reward']:,.0f}  "
          f"({time.time()-t0:.1f}s)")

    # ── 1. Static template ────────────────────────────────────────────────────
    print(f"\n[2/7] Static template  ({n_episodes} episodes)...")
    t0 = time.time()
    env = make_env(cfg, stores, products, scorer, seed)
    bl_static = StaticTemplateBaseline(env, historical_sales, initial_fill_fraction=0.7)
    results["Static template"] = bl_static.evaluate(n_episodes, seed)
    print(f"      mean={results['Static template']['mean_reward']:,.0f}  "
          f"std={results['Static template']['std_reward']:,.0f}  "
          f"({time.time()-t0:.1f}s)")

    # ── 2. Forecast + Safety Stock ────────────────────────────────────────────
    print(f"\n[3/7] Forecast + Safety Stock  ({n_episodes} episodes)...")
    t0 = time.time()
    env = make_env(cfg, stores, products, scorer, seed)
    bl_fss = ForecastSafetyStockBaseline(
        env, historical_sales, forecast_weeks=2, safety_factor=1.5
    )
    results["Forecast + SS"] = bl_fss.evaluate(n_episodes, seed)
    print(f"      mean={results['Forecast + SS']['mean_reward']:,.0f}  "
          f"std={results['Forecast + SS']['std_reward']:,.0f}  "
          f"({time.time()-t0:.1f}s)")

    # ── 3. Similarity heuristic ───────────────────────────────────────────────
    print(f"\n[4/7] Similarity heuristic  ({n_episodes} episodes)...")
    t0 = time.time()
    env = make_env(cfg, stores, products, scorer, seed)
    bl_sim = SimilarityHeuristicBaseline(
        env, scorer, width_target=1, depth=1, replenishment=2
    )
    results["Similarity heuristic"] = bl_sim.evaluate(n_episodes, seed)
    print(f"      mean={results['Similarity heuristic']['mean_reward']:,.0f}  "
          f"std={results['Similarity heuristic']['std_reward']:,.0f}  "
          f"({time.time()-t0:.1f}s)")

    # ── 4. DQN best checkpoint ────────────────────────────────────────────────
    print(f"\n[5/7] DQN (best checkpoint)  ({n_episodes} episodes)...")
    t0 = time.time()
    dqn_result = run_dqn(cfg, stores, products, scorer, n_episodes, seed,
                         hist_stats=hist_stats)
    if dqn_result is not None:
        results["DQN (best ckpt)"] = dqn_result
        print(f"      mean={dqn_result['mean_reward']:,.0f}  "
              f"std={dqn_result['std_reward']:,.0f}  "
              f"({time.time()-t0:.1f}s)")

    # ── 5. SARSA best checkpoint ──────────────────────────────────────────────
    print(f"\n[6/7] SARSA (best checkpoint)  ({n_episodes} episodes)...")
    t0 = time.time()
    sarsa_result = run_sarsa(cfg, stores, products, scorer, n_episodes, seed,
                             hist_stats=hist_stats)
    if sarsa_result is not None:
        results["SARSA (best ckpt)"] = sarsa_result
        print(f"      mean={sarsa_result['mean_reward']:,.0f}  "
              f"std={sarsa_result['std_reward']:,.0f}  "
              f"({time.time()-t0:.1f}s)")

    # ── 6. PPO best checkpoint ────────────────────────────────────────────────
    print(f"\n[7/7] PPO (best checkpoint)  ({n_episodes} episodes)...")
    t0 = time.time()
    ppo_result = run_ppo(cfg, stores, products, scorer, n_episodes, seed,
                         hist_stats=hist_stats)
    if ppo_result is not None:
        results["PPO (best ckpt)"] = ppo_result
        print(f"      mean={ppo_result['mean_reward']:,.0f}  "
              f"std={ppo_result['std_reward']:,.0f}  "
              f"({time.time()-t0:.1f}s)")

    # ── 7. MC Step-Bandit best checkpoint ────────────────────────────────────
    print(f"\n[8/8] MC Step-Bandit (best checkpoint)  ({n_episodes} episodes)...")
    t0 = time.time()
    mc_result = run_mc(cfg, stores, products, scorer, n_episodes, seed,
                       hist_stats=hist_stats)
    if mc_result is not None:
        results["MC Bandit (best ckpt)"] = mc_result
        print(f"      mean={mc_result['mean_reward']:,.0f}  "
              f"std={mc_result['std_reward']:,.0f}  "
              f"({time.time()-t0:.1f}s)")

    # ── Build comparison DataFrame ────────────────────────────────────────────
    random_mean = results["Random"]["mean_reward"]
    rows = []
    for name, res in results.items():
        m = res["mean_reward"]
        s = res["std_reward"]
        vs_random = ((m - random_mean) / abs(random_mean) * 100) if random_mean != 0 else 0.0
        rows.append({
            "Policy": name,
            "Mean reward": round(m, 1),
            "Std reward":  round(s, 1),
            "vs Random (%)": round(vs_random, 1),
            "Min": round(float(np.min(res["rewards"])), 1),
            "Max": round(float(np.max(res["rewards"])), 1),
        })

    df = pd.DataFrame(rows).sort_values("Mean reward", ascending=False).reset_index(drop=True)
    df.insert(0, "Rank", range(1, len(df) + 1))
    return df, results


# ── plotting ──────────────────────────────────────────────────────────────────

def plot_comparison(df: pd.DataFrame, results: dict, out_dir: Path, show: bool) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    policies = df["Policy"].tolist()
    means    = df["Mean reward"].tolist()
    stds     = df["Std reward"].tolist()

    palette = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B2",
               "#937860", "#DA8BC3", "#8C8C8C"]
    colors = palette[:len(policies)]

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    fig.suptitle("Baseline Comparison — Retail RL Environment", fontsize=13, fontweight="bold")

    # ── Left: bar chart with error bars ──────────────────────────────────────
    ax = axes[0]
    x = np.arange(len(policies))
    bars = ax.bar(x, means, color=colors, alpha=0.85, edgecolor="white",
                  yerr=stds, capsize=5, error_kw={"elinewidth": 1.2})
    ax.set_xticks(x)
    ax.set_xticklabels(policies, rotation=20, ha="right", fontsize=9)
    ax.set_ylabel("Mean episode reward")
    ax.set_title(f"Mean Reward ± Std  (n={len(results[policies[0]]['rewards'])} episodes)")
    ax.axhline(means[0], color="gray", lw=0.8, ls="--", alpha=0.5)  # best line
    ax.grid(axis="y", alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Annotate bars
    for bar, m in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max(stds) * 0.05,
                f"{m:,.0f}", ha="center", va="bottom", fontsize=8)

    # ── Right: reward distribution per policy ─────────────────────────────────
    ax2 = axes[1]
    # Sort by original df order
    for i, policy in enumerate(policies):
        rew = results[policy]["rewards"]
        ax2.scatter([i] * len(rew), rew, color=colors[i], alpha=0.5, s=30, zorder=3)
        ax2.plot([i - 0.3, i + 0.3], [np.mean(rew), np.mean(rew)],
                 color=colors[i], lw=2.5, zorder=4)

    ax2.set_xticks(range(len(policies)))
    ax2.set_xticklabels(policies, rotation=20, ha="right", fontsize=9)
    ax2.set_ylabel("Episode reward")
    ax2.set_title("Reward Distribution per Policy")
    ax2.grid(axis="y", alpha=0.3)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout()
    out_path = out_dir / "baseline_comparison.png"
    fig.savefig(out_path, bbox_inches="tight", dpi=120)
    print(f"\nSaved plot: {out_path}")
    if show:
        plt.show()
    plt.close(fig)


# ── entry point ───────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Run baseline comparison")
    parser.add_argument("--config",      default="configs/main.yaml")
    parser.add_argument("--n-episodes",  type=int, default=20)
    parser.add_argument("--seed",        type=int, default=9999)
    parser.add_argument("--show",        action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)

    df, results = run_comparison(cfg, n_episodes=args.n_episodes, seed=args.seed)

    # ── Print table ───────────────────────────────────────────────────────────
    print("\n" + "=" * 65)
    print("  BASELINE COMPARISON RESULTS")
    print("=" * 65)
    print(df.to_string(index=False))
    print("=" * 65)

    # ── Save CSV ──────────────────────────────────────────────────────────────
    out_dir = ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "baseline_comparison.csv"
    df.to_csv(csv_path, index=False)
    print(f"Saved table: {csv_path}")

    # ── Plot ──────────────────────────────────────────────────────────────────
    plot_comparison(df, results, out_dir, args.show)


if __name__ == "__main__":
    main()
