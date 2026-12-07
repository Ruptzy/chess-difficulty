"""Model-dependent analysis: rating sweep, example boards, saliency and the
professional (master tournament) test.  Usage: python demo.py <dataset> <model_name>"""
import csv
import json
import sys

import chess
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import roc_auc_score

import dataset as D
import infer
import viz
from common import DATA, OUT
from model import metrics

DATASET = sys.argv[1] if len(sys.argv) > 1 else "lichess"
NAME = sys.argv[2] if len(sys.argv) > 2 else "cnn"
FIG = OUT / "fig"
INK, GREY, BLUE, RED = "#1f2933", "#9aa5b1", "#2f6fb0", "#c8553d"
plt.rcParams.update({"font.size": 13, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": GREY, "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "figure.dpi": 160, "savefig.bbox": "tight"})
out = {}
model, ck = infer.load_model(NAME)

d = D.load(DATASET)
part = D.split_by_game(d)
te = np.where(part == 2)[0]
rng = np.random.default_rng(1)
dt = {k: v[te] for k, v in d.items()}
p = infer.score(model, ck, dt)
y = dt["y"]

# ---- 1. rating sweep: the same positions scored for different player strengths
samp = rng.choice(len(y), size=min(30000, len(y)), replace=False)
ds = {k: v[samp] for k, v in dt.items()}
ratings = list(range(800, 2801, 200))
sweep = [float(infer.score(model, ck, infer.with_rating(ds, r)).mean()) for r in ratings]
b = D.band(d["elo_self"])
actual = [float(d["y"][b == i].mean()) for i in range(6)]
mid = [float(d["elo_self"][b == i].mean()) for i in range(6)]
out["rating_sweep"] = dict(zip(ratings, sweep)); out["actual_by_band"] = dict(zip(mid, actual))
fig, ax = plt.subplots(figsize=(7, 4.2))
ax.plot(ratings, [s * 100 for s in sweep], "o-", color=RED, lw=2, label="Model: same positions, rating changed")
ax.plot(mid, [a * 100 for a in actual], "s--", color=INK, lw=1.5, label="Actual mistake rate by rating band")
ax.set_xlabel("Player rating"); ax.set_ylabel("Chance of a mistake (%)"); ax.legend(frameon=False, fontsize=10)
ax.set_title("The model has learned how difficulty falls with skill", loc="left")
fig.savefig(FIG / "demo_rating_sweep.png"); plt.close(fig)


def show(ax, dd, i, title, heat=None):
    board = viz.board_from_record(dd["bb"][i], dd["castle"][i], dd["ep"][i], dd["ply"][i])
    mv = chess.Move(int(dd["mv_from"][i]), int(dd["mv_to"][i]))
    viz.draw_board(ax, board, mv, title, heat=heat)
    return board


# ---- 2. example boards: right, false alarm, missed
def pick(mask, score_, k=3, largest=True):
    idx = np.where(mask)[0]
    order = idx[np.argsort(score_[idx])]
    order = order[::-1] if largest else order
    seen, res = set(), []
    for i in order:                      # one example per game
        if dt["game"][i] not in seen:
            seen.add(dt["game"][i]); res.append(i)
        if len(res) == k:
            break
    return res

sane = (dt["ply"] >= 20) & (dt["wp_before"] > 25) & (dt["wp_before"] < 75)
groups = [("Flagged hard, went wrong", pick(sane & (y == 1), p, k=2)),
          ("Flagged hard, played well", pick(sane & (y == 0), p, k=2)),
          ("Rated easy, went wrong", pick(sane & (y == 1), p, k=2, largest=False))]
fig, axes = plt.subplots(2, 3, figsize=(11, 8.3))
ex = []
for r, (gname, idxs) in enumerate(groups):
    for c, i in enumerate(idxs):
        t = (f"{gname}\n" if c == 0 else "\n") + \
            f"rated {dt['elo_self'][i]}, predicted {p[i]*100:.0f}%, lost {max(dt['wp_drop'][i],0):.0f} pts"
        board = show(axes[c, r], dt, i, t)
        ex.append({"group": gname, "fen": board.fen(), "rating": int(dt["elo_self"][i]), "pred": float(p[i]),
                   "drop": float(dt["wp_drop"][i]),
                   "move": chess.Move(int(dt["mv_from"][i]), int(dt["mv_to"][i])).uci()})
fig.tight_layout()
fig.savefig(FIG / "demo_examples.png"); plt.close(fig)
out["examples"] = ex

# ---- 3. saliency on the top flagged-and-wrong example
i = groups[0][1][0]
one = {k: v[i:i + 1] for k, v in dt.items()}
F, _ = D.features(one, ck["with_eval"]); S, _, _ = D.standardize(F, ck["f_mean"], ck["f_std"])
heat = viz.saliency(model, D.planes(one), S)          # [rank, file] in mover-POV
if dt["ply"][i] % 2 == 1:
    heat = heat[::-1]                                  # back to real board ranks for black
fig, ax = plt.subplots(figsize=(4.6, 5))
show(ax, dt, i, f"Where the model is looking (mover rated {dt['elo_self'][i]}: {p[i]*100:.0f}%)", heat=heat)
fig.savefig(FIG / "demo_saliency.png"); plt.close(fig)

# ---- 4. a 'demo' position scored across ratings
fen = ex[0]["fen"]
out["demo_fen"] = fen
out["demo_scores"] = infer.difficulty(model, ck, fen)

# ---- 5. professional test set (master tournament broadcasts, labelled with our own Stockfish run)
def adapt(dp):
    """Map master games onto input ranges the model was trained on."""
    raw_clock, raw_base = dp["clock"].copy(), dp["tc_base"].astype(np.float32)
    frac = np.where(np.isnan(raw_clock) | (raw_base <= 0), 0.6, np.clip(raw_clock / np.maximum(raw_base, 1), 0.05, 1.0))
    dp["tc_base"] = np.full_like(dp["tc_base"], 900)
    dp["tc_inc"] = np.full_like(dp["tc_inc"], 10)
    dp["clock"] = (frac * 900).astype(np.float32)
    dp["elo_self"] = np.minimum(dp["elo_self"], 2800)
    dp["elo_opp"] = np.minimum(dp["elo_opp"], 2800)
    return dp, raw_clock


# second check: master-tournament broadcast games from Lichess (includes faster time controls)
if (DATA / "pro").exists():
    db, _ = adapt(D.load("pro"))
    pbc = infer.score(model, ck, db)
    out["broadcast"] = {"positions": int(len(pbc)), "games": int(len(np.unique(db["game"]))),
                        "mistake_rate": float(db["y"].mean()), "zero_shot": metrics(db["y"], pbc)}

# third check: a different month of Lichess games (September 2026) that was never used for training or tuning
if (DATA / "lichessC").exists() and list((DATA / "lichessC").glob("*.npz")):
    dc = D.load("lichessC")
    pc_ = infer.score(model, ck, dc)
    bc = D.band(dc["elo_self"])
    out["other_month"] = {"positions": int(len(pc_)), "games": int(len(np.unique(dc["game"]))),
                          "mistake_rate": float(dc["y"].mean()), "metrics": metrics(dc["y"], pc_),
                          "by_band": {D.BAND_NAMES[i]: float(roc_auc_score(dc["y"][bc == i], pc_[bc == i]))
                                      for i in range(6) if (bc == i).sum() > 2000}}
    del dc

PRO_SET = "cb"      # games exported from ChessBase Mega Database 2027
if (DATA / PRO_SET).exists():
    dp = D.load(PRO_SET)
    dp, raw_clock = adapt(dp)
    pp = infer.score(model, ck, dp)
    yp = dp["y"]
    pro = {"positions": int(len(yp)), "games": int(len(np.unique(dp["game"]))), "mistake_rate": float(yp.mean()),
           "zero_shot": metrics(yp, pp), "mean_pred": float(pp.mean()),
           "clock_missing_pct": float(np.isnan(raw_clock).mean() * 100)}
    edges = [2500, 2600, 2700]
    labs = ["2400-2499", "2500-2599", "2600-2699", "2700+"]
    pb = np.digitize(dp["elo_self"], edges)
    pro["by_fide_band"] = {labs[k]: {"n": int((pb == k).sum()), "rate": float(yp[pb == k].mean()),
                                     "auc": float(roc_auc_score(yp[pb == k], pp[pb == k]))}
                           for k in range(4) if (pb == k).sum() > 2000 and 0 < yp[pb == k].mean() < 1}
    order = np.argsort(pp); dec = np.array_split(order, 10)
    pro["decile_rates"] = [float(yp[k].mean()) for k in dec]
    # amateur vs master gap on the same master-game positions
    sub = rng.choice(len(yp), size=min(40000, len(yp)), replace=False)
    dsub = {k: v[sub] for k, v in dp.items()}
    p1500 = infer.score(model, ck, infer.with_rating(dsub, 1500))
    p2500 = infer.score(model, ck, infer.with_rating(dsub, 2500))
    pro["mean_pred_as_1500"] = float(p1500.mean()); pro["mean_pred_as_2500"] = float(p2500.mean())

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    bars = axes[0].bar(["Lichess players\n(all bands)"] + list(pro["by_fide_band"]),
                       [d["y"].mean() * 100] + [v["rate"] * 100 for v in pro["by_fide_band"].values()],
                       color=[GREY] + [BLUE] * len(pro["by_fide_band"]))
    axes[0].bar_label(bars, fmt="%.1f%%"); axes[0].set_ylabel("Mistake rate (%)")
    axes[0].set_title("Masters go wrong far less often", loc="left")
    bars = axes[1].bar(range(1, 11), [r * 100 for r in pro["decile_rates"]], color=RED)
    axes[1].bar_label(bars, fmt="%.1f"); axes[1].axhline(yp.mean() * 100, color=INK, ls="--", lw=1)
    axes[1].set_xticks(range(1, 11)); axes[1].set_xlabel("Master positions ranked by predicted difficulty (decile)")
    axes[1].set_ylabel("Actual mistake rate (%)")
    axes[1].set_title(f"...but the model still ranks their hard positions (AUC {pro['zero_shot']['roc_auc']:.2f})", loc="left")
    fig.savefig(FIG / "pro_results.png"); plt.close(fig)

    # showcase: hardest-rated master positions where the master did go wrong
    games = {}
    with open(DATA / PRO_SET / "games.csv", encoding="utf-8") as f:
        for row in csv.reader(f):
            games[int(row[0])] = row
    cand = np.where((yp == 1) & (dp["wp_before"] > 30) & (dp["wp_before"] < 70) & (dp["elo_self"] >= 2600))[0]
    cand = cand[np.argsort(pp[cand])[::-1]]
    seen, picks = set(), []
    for k in cand:
        if dp["game"][k] not in seen:
            seen.add(dp["game"][k]); picks.append(k)
        if len(picks) == 3:
            break
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.8))
    show_list = []
    for ax, k in zip(axes, picks):
        g = games.get(int(dp["game"][k]), [""] * 9)
        white_to_move = dp["ply"][k] % 2 == 0
        mover = g[3] if white_to_move else g[4]
        title = f"{mover} ({dp['elo_self'][k]})\n{g[5][:38]}\npredicted {pp[k]*100:.0f}%, lost {dp['wp_drop'][k]:.0f} pts"
        board = show(ax, dp, k, title)
        show_list.append({"mover": mover, "rating": int(dp["elo_self"][k]), "event": g[5], "date": g[6],
                          "white": g[3], "black": g[4], "fen": board.fen(), "pred": float(pp[k]),
                          "drop": float(dp["wp_drop"][k]), "move_no": int(dp["ply"][k] // 2 + 1),
                          "move": chess.Move(int(dp["mv_from"][k]), int(dp["mv_to"][k])).uci()})
    fig.savefig(FIG / "pro_examples.png"); plt.close(fig)
    # a named example: strongest players, clear mistakes, highest predicted difficulty first
    top = np.where((yp == 1) & (dp["wp_before"] > 30) & (dp["wp_before"] < 70) & (dp["elo_self"] >= 2700) & (dp["wp_drop"] >= 20))[0]
    top = top[np.argsort(pp[top])[::-1]]
    stars, seen = [], set()
    for k in top:
        if dp["game"][k] in seen:
            continue
        seen.add(dp["game"][k])
        g = games.get(int(dp["game"][k]), [""] * 9)
        wtm = dp["ply"][k] % 2 == 0
        b0 = viz.board_from_record(dp["bb"][k], dp["castle"][k], dp["ep"][k], dp["ply"][k])
        stars.append({"k": int(k), "mover": g[3] if wtm else g[4], "opponent": g[4] if wtm else g[3],
                      "rating": int(dp["elo_self"][k]), "event": g[5], "date": g[6], "pred": float(pp[k]),
                      "drop": float(dp["wp_drop"][k]), "move_no": int(dp["ply"][k] // 2 + 1),
                      "side": "White" if wtm else "Black", "fen": b0.fen(),
                      "move": chess.Move(int(dp["mv_from"][k]), int(dp["mv_to"][k])).uci()})
        if len(stars) == 12:
            break
    pro["stars"] = stars
    STAR = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    if stars:
        pro["star"] = stars[min(STAR, len(stars) - 1)]
        fig, ax = plt.subplots(figsize=(4.6, 4.9))
        show(ax, dp, pro["star"]["k"], "")
        fig.savefig(FIG / "pro_star.png"); plt.close(fig)
    pro["showcase"] = show_list
    out["pro"] = pro

json.dump(out, open(OUT / "demo.json", "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k not in ("examples", "rating_sweep")}, indent=1)[:6000])
