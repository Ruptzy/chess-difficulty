"""Exploratory charts for the dataset. Writes PNGs and a stats JSON to OUT/fig."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import dataset as D
from common import DATA, OUT, load_shards

FIG = OUT / "fig"
FIG.mkdir(exist_ok=True)
INK, BLUE, RED, GREY = "#1f2933", "#2f6fb0", "#c8553d", "#9aa5b1"
plt.rcParams.update({"font.size": 13, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": GREY, "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "figure.dpi": 160, "savefig.bbox": "tight"})

import sys
DATASET = sys.argv[1] if len(sys.argv) > 1 else "lichess"
d = D.load(DATASET)
raw_n = sum(len(np.load(f)["ply"]) for p in (["lichess", "lichessB"] if DATASET == "lichess_all" else [DATASET])
            for f in (DATA / p).glob(f"{p}_*.npz"))
y = d["y"]
stats = {"raw_positions": int(raw_n), "positions": int(len(y)),
         "games": int(len(np.unique(d["game"]))), "mistake_rate": float(y.mean())}

# 1. rating distribution
fig, ax = plt.subplots(figsize=(7, 4))
ax.hist(d["elo_self"], bins=60, color=BLUE)
ax.set_xlabel("Rating of the player to move"); ax.set_ylabel("Positions")
ax.set_title("Positions are balanced across rating bands", loc="left")
fig.savefig(FIG / "eda_rating_hist.png"); plt.close(fig)

# 2. mistake rate by rating band
b = D.band(d["elo_self"])
rates = [float(y[b == i].mean()) for i in range(6)]
counts = [int((b == i).sum()) for i in range(6)]
stats["band_rate"] = dict(zip(D.BAND_NAMES, rates)); stats["band_n"] = dict(zip(D.BAND_NAMES, counts))
fig, ax = plt.subplots(figsize=(7, 4))
bars = ax.bar(D.BAND_NAMES, [r * 100 for r in rates], color=BLUE)
ax.bar_label(bars, fmt="%.1f%%")
ax.set_ylabel("Mistake rate (%)"); ax.set_xlabel("Rating band"); ax.tick_params(axis="x", labelsize=10)
ax.set_title("Stronger players go wrong less often", loc="left")
fig.savefig(FIG / "eda_rate_by_band.png"); plt.close(fig)

# 3. mistake rate by move number
mv = d["ply"] // 2 + 1
xs = np.arange(6, 61)
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(xs, [y[mv == m].mean() * 100 for m in xs], color=BLUE, lw=2)
ax.set_xlabel("Move number"); ax.set_ylabel("Mistake rate (%)")
ax.set_title("Mistakes peak in the middlegame", loc="left")
fig.savefig(FIG / "eda_rate_by_move.png"); plt.close(fig)

# 4. mistake rate by clock
clock = d["clock"]
ok = ~np.isnan(clock)
edges = [30, 60, 120, 300, 600, 1200, 1e9]
labels = ["30-60s", "1-2m", "2-5m", "5-10m", "10-20m", "20m+"]
cb = np.digitize(clock[ok], edges[1:-1])
cr = [float(y[ok][cb == i].mean()) for i in range(6)]
stats["clock_rate"] = dict(zip(labels, cr))
fig, ax = plt.subplots(figsize=(7, 4))
bars = ax.bar(labels, [r * 100 for r in cr], color=BLUE)
ax.bar_label(bars, fmt="%.1f%%")
ax.set_xlabel("Time left on the clock"); ax.set_ylabel("Mistake rate (%)")
ax.set_title("Clock time barely changes the mistake rate", loc="left")
fig.savefig(FIG / "eda_rate_by_clock.png"); plt.close(fig)

# 5. distribution of win-probability change
fig, ax = plt.subplots(figsize=(7, 4))
ax.hist(np.clip(d["wp_drop"], -20, 60), bins=80, color=GREY)
ax.axvline(10, color=RED, lw=2); ax.text(11, ax.get_ylim()[1] * 0.8, "mistake threshold\n(10 points)", color=RED)
ax.set_yscale("log"); ax.set_xlabel("Win-probability points lost by the move"); ax.set_ylabel("Positions (log scale)")
ax.set_title("Most moves lose little; mistakes are the long tail", loc="left")
fig.savefig(FIG / "eda_drop_hist.png"); plt.close(fig)

# 6. mistake rate by number of legal moves and by evaluation
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
nl = np.clip(d["n_legal"], 1, 50)
xs = np.arange(2, 51)
axes[0].plot(xs, [y[nl == k].mean() * 100 if (nl == k).sum() > 200 else np.nan for k in xs], color=BLUE, lw=2)
axes[0].set_xlabel("Legal moves available"); axes[0].set_ylabel("Mistake rate (%)")
wb = np.digitize(d["wp_before"], np.arange(10, 100, 10))
axes[1].bar(np.arange(10) * 10 + 5, [y[wb == i].mean() * 100 if (wb == i).any() else 0 for i in range(10)], width=8, color=BLUE)
axes[1].set_xlabel("Mover's win probability before the move (%)"); axes[1].set_ylabel("Mistake rate (%)")
fig.suptitle("Mistake rate by position complexity and by who is ahead", x=0.07, ha="left")
fig.savefig(FIG / "eda_legal_eval.png"); plt.close(fig)

ph = D.phase(d)
stats["phase_rate"] = {n: float(y[ph == i].mean()) for i, n in enumerate(["Opening (to move 12)", "Middlegame", "Endgame"])}
stats["move_rate"] = {f"{a}-{b - 1}": float(y[(mv >= a) & (mv < b)].mean()) for a, b in [(6, 10), (10, 15), (15, 20), (20, 30), (30, 40), (40, 60)]}
wb_ = d["wp_before"]
stats["winprob_rate"] = {f"{a}-{b}%": float(y[(wb_ >= a) & (wb_ < b)].mean()) for a, b in [(10, 30), (30, 45), (45, 55), (55, 70), (70, 90), (90, 101)]}
part = D.split_by_game(d)
stats["split"] = {n: {"positions": int((part == i).sum()), "games": int(len(np.unique(d["game"][part == i]))),
                      "mistake_rate": float(y[part == i].mean())} for i, n in enumerate(["train", "val", "test"])}
stats["clock_missing"] = float(np.isnan(clock).mean())
json.dump(stats, open(OUT / "eda.json", "w"), indent=1)
print(json.dumps(stats, indent=1))
