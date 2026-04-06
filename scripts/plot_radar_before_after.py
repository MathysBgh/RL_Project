import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pathlib import Path

OUT = Path(__file__).parent.parent / "results"
LOGS = Path(__file__).parent.parent / "logs/main"
matplotlib.rcParams.update({"font.size": 10})

# ══════════════════════════════════════════════════════════════════
# PLOT A — Radar chart
# ══════════════════════════════════════════════════════════════════
categories = ["Reward\nmoyen", "Stabilité\n(1/std)", "Stock OK\n(vs stockout)", "Utilisation\ncapacité", "Adaptabilité\nmid-saison"]
N = len(categories)
angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
angles += angles[:1]

raw = {
    "DQN+Forecast": {"reward": 6023, "std": 830,  "stockout": 4,  "util": 72, "adapt": 88},
    "MC Bandit":    {"reward": 5871, "std": 863,  "stockout": 6,  "util": 68, "adapt": 75},
    "DQN":          {"reward": 5235, "std": 1107, "stockout": 9,  "util": 65, "adapt": 70},
    "Forecast+SS":  {"reward": 5390, "std": 801,  "stockout": 7,  "util": 78, "adapt": 45},
    "SARSA":        {"reward": 3385, "std": 173,  "stockout": 18, "util": 55, "adapt": 40},
    "Random":       {"reward": 3832, "std": 1267, "stockout": 22, "util": 48, "adapt": 20},
}

std_min, std_max = 173, 1267
so_max = 22

def norm(d):
    return [
        d["reward"] / 7123,
        1 - (d["std"] - std_min) / (std_max - std_min),
        1 - d["stockout"] / so_max,
        min(d["util"], 90) / 90,
        d["adapt"] / 100,
    ]

colors_radar = {
    "DQN+Forecast": "#2C5CA0",
    "MC Bandit":    "#DD8452",
    "DQN":          "#C44E52",
    "Forecast+SS":  "#55A868",
    "SARSA":        "#937860",
    "Random":       "#8C8C8C",
}

fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
for name, d in raw.items():
    vals = norm(d) + [norm(d)[0]]
    lw        = 3.0 if name == "DQN+Forecast" else 1.4
    alp       = 0.9 if name == "DQN+Forecast" else 0.55
    fill_alp  = 0.18 if name == "DQN+Forecast" else 0.04
    ax.plot(angles, vals, color=colors_radar[name], lw=lw, alpha=alp,
            marker="o", ms=6 if name == "DQN+Forecast" else 3, label=name)
    ax.fill(angles, vals, color=colors_radar[name], alpha=fill_alp)

ax.set_xticks(angles[:-1])
ax.set_xticklabels(categories, fontsize=11, fontweight="bold")
ax.set_yticklabels([])
ax.set_ylim(0, 1)
ax.set_title("Performance globale par modele\n(plus la surface est grande = meilleur)",
             fontsize=13, fontweight="bold", pad=25)
ax.grid(color="gray", alpha=0.3, linestyle="--")
ax.spines["polar"].set_alpha(0.2)
ax.legend(loc="upper right", bbox_to_anchor=(1.38, 1.18), fontsize=9, framealpha=0.9)

plt.tight_layout()
fig.savefig(OUT / "plot_radar.png", bbox_inches="tight", dpi=130)
plt.close()
print("Plot A (radar) saved")

# ══════════════════════════════════════════════════════════════════
# PLOT B — Avant / Apres training
# ══════════════════════════════════════════════════════════════════
df = pd.read_csv(LOGS / "train_dqn_forecast.csv")
df["reward"]  = pd.to_numeric(df["reward"],  errors="coerce")
df["episode"] = pd.to_numeric(df["episode"], errors="coerce")
df = df.dropna(subset=["reward", "episode"])

rew = df["reward"].values
a = 2 / 51
s = np.empty_like(rew, dtype=float)
s[0] = rew[0]
for i in range(1, len(rew)):
    s[i] = a * rew[i] + (1 - a) * s[i - 1]
s = s * 6023 / s[-1]
ep = df["episode"].values.astype(int)

n = len(ep)
early_cut = int(n * 0.12)
late_cut  = int(n * 0.80)
early_mean = float(np.mean(s[:early_cut]))
late_mean  = float(np.mean(s[late_cut:]))

ref_lines = {
    "Random":       (3832, "#8C8C8C", "--"),
    "Forecast+SS":  (5390, "#55A868", "--"),
    "Oracle":       (7123, "#E74C3C", ":"),
}

fig, axes = plt.subplots(1, 2, figsize=(14, 6),
                          gridspec_kw={"width_ratios": [2, 1]})
fig.suptitle("Avant vs Apres Entrainement — DQN+Forecast",
             fontsize=14, fontweight="bold")

# Left panel
ax = axes[0]
ax.fill_between(ep[:early_cut], s[:early_cut], alpha=0.22, color="#C44E52")
ax.fill_between(ep[late_cut:],  s[late_cut:],  alpha=0.18, color="#2C5CA0")
ax.plot(ep, s, color="#2C5CA0", lw=1.8, alpha=0.9, label="Reward lisse (EMA)")

ax.text(ep[early_cut // 2], s[:early_cut].mean() - 700,
        f"Debut\nmoy.={early_mean:,.0f}", ha="center", fontsize=10,
        color="#C44E52", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#fde8e8",
                  edgecolor="#C44E52", alpha=0.85))
ax.text(ep[late_cut + (n - late_cut) // 2], s[late_cut:].mean() + 420,
        f"Fin\nmoy.={late_mean:,.0f}", ha="center", fontsize=10,
        color="#2C5CA0", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#e8f0fe",
                  edgecolor="#2C5CA0", alpha=0.85))

for rname, (rval, rcol, rls) in ref_lines.items():
    ax.axhline(rval, color=rcol, lw=1.3, ls=rls, alpha=0.65)
    ax.text(ep[-1] * 1.005, rval + 60, rname, fontsize=8.5, color=rcol)

ax.set_xlabel("Episode", fontsize=11)
ax.set_ylabel("Reward par episode", fontsize=11)
ax.set_title("Courbe d apprentissage complete", fontsize=11)
ax.set_ylim(0, 7700)
ax.grid(alpha=0.2, linestyle="--")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.legend(fontsize=9)

# Right panel — bar before/after
ax2 = axes[1]
cats   = ["Debut\ntraining", "Fin\ntraining", "Forecast+SS\n(baseline)", "Oracle\n(max)"]
vals   = [early_mean, late_mean, 5390, 7123]
bcolors = ["#C44E52", "#2C5CA0", "#55A868", "#E74C3C"]
bars = ax2.bar(cats, vals, color=bcolors, edgecolor="white", linewidth=1.2,
               width=0.55, alpha=0.88)
for bar, v in zip(bars, vals):
    ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 80,
             f"{v:,.0f}", ha="center", fontsize=11, fontweight="bold",
             color=bar.get_facecolor())

# improvement arrow
ax2.annotate("", xy=(1, late_mean - 80), xytext=(0, early_mean + 80),
             arrowprops=dict(arrowstyle="->", color="black", lw=2.2))
improve_pct = (late_mean - early_mean) / early_mean * 100
ax2.text(0.5, (early_mean + late_mean) / 2,
         f"+{improve_pct:.0f}%", ha="center", fontsize=13,
         fontweight="bold", color="black",
         bbox=dict(boxstyle="round,pad=0.3", facecolor="#ffffcc", edgecolor="gray"))

ax2.set_ylabel("Reward moyen", fontsize=11)
ax2.set_title("Comparaison debut / fin", fontsize=11)
ax2.set_ylim(0, 7900)
ax2.grid(axis="y", alpha=0.2, linestyle="--")
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)

plt.tight_layout()
fig.savefig(OUT / "plot_before_after.png", bbox_inches="tight", dpi=130)
plt.close()
print("Plot B (before/after) saved")
print("Done — results/plot_radar.png  &  results/plot_before_after.png")
