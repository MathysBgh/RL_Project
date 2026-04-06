"""Plot training reward curves for all models on one figure."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pathlib import Path

LOGS = Path(__file__).parent.parent / "logs/main"
OUT  = Path(__file__).parent.parent / "results"

matplotlib.rcParams.update({
    "font.size": 10, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25,
})

def ema(v, w=40):
    a = 2 / (w + 1)
    s = np.empty_like(v, dtype=float); s[0] = v[0]
    for i in range(1, len(v)):
        s[i] = a * v[i] + (1 - a) * s[i - 1]
    return s

agents = {
    "DQN+Forecast": ("train_dqn_forecast.csv", "#2C5CA0", 2.5),
    "MC Bandit":    ("train_mc.csv",            "#DD8452", 1.8),
    "DQN":          ("train_dqn.csv",           "#C44E52", 1.8),
    "SARSA":        ("train_sarsa.csv",          "#937860", 1.8),
    "PPO":          ("train_ppo.csv",            "#DA8BC3", 1.8),
    "SAC+Forecast": ("train_sac_forecast.csv",   "#55A868", 1.6),
}

# final test means (known results)
final_means = {
    "DQN+Forecast": 6023,
    "MC Bandit":    5871,
    "DQN":          5235,
    "SARSA":        3385,
    "PPO":          3299,
    "SAC+Forecast": None,   # not fully trained
}

fig, axes = plt.subplots(2, 3, figsize=(16, 9))
fig.suptitle("Training Reward Curves — All Models", fontsize=15, fontweight="bold")
axes_flat = axes.flatten()

for ax, (name, (fname, color, lw)) in zip(axes_flat, agents.items()):
    df = pd.read_csv(LOGS / fname)
    df["reward"]  = pd.to_numeric(df["reward"],  errors="coerce")
    df["episode"] = pd.to_numeric(df["episode"], errors="coerce")
    df = df.dropna(subset=["reward", "episode"])

    ep  = df["episode"].values.astype(int)
    rew = df["reward"].values

    w = min(50, max(10, len(ep) // 20))
    smoothed = ema(rew, w)

    # raw
    ax.plot(ep, rew, color=color, alpha=0.18, lw=0.7)
    # smoothed
    ax.plot(ep, smoothed, color=color, lw=lw, label=f"EMA-{w}")

    # eval points if available
    if "eval_reward" in df.columns:
        df["eval_reward"] = pd.to_numeric(df["eval_reward"], errors="coerce")
        emask = df["eval_reward"].notna()
        if emask.sum() > 0:
            ax.scatter(df.loc[emask, "episode"], df.loc[emask, "eval_reward"],
                       color=color, s=35, zorder=5, label="Eval (greedy)")

    # baseline reference lines
    ax.axhline(5390, color="#8C8C8C", lw=1, ls="--", alpha=0.5)
    ax.text(ep[0], 5500, "Forecast+SS", fontsize=7.5, color="#8C8C8C", alpha=0.8)
    ax.axhline(3832, color="#8C8C8C", lw=0.8, ls=":", alpha=0.4)
    ax.text(ep[0], 3950, "Random", fontsize=7.5, color="#8C8C8C", alpha=0.7)

    # final mean line
    fm = final_means.get(name)
    if fm:
        ax.axhline(fm, color=color, lw=1.2, ls=":", alpha=0.6)
        ax.text(ep[-1] * 0.6, fm + 100, f"Final: {fm:,}", fontsize=8,
                color=color, fontweight="bold")

    ax.set_title(name, fontsize=12, fontweight="bold", color=color)
    ax.set_xlabel("Episode", fontsize=9)
    ax.set_ylabel("Episode reward", fontsize=9)
    ax.legend(fontsize=8, loc="lower right")
    ax.set_ylim(bottom=min(-500, rew.min() * 1.1))

plt.tight_layout()
fig.savefig(OUT / "plot_all_training_curves.png", bbox_inches="tight", dpi=130)
plt.close()
print("Saved: plot_all_training_curves.png")
