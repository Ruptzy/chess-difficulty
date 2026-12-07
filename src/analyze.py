"""Compare all models on the shared test set and draw result figures.
Usage: python analyze.py <dataset> <best_model_name>"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_curve, roc_auc_score, roc_curve

import dataset as D
from common import OUT
from model import metrics

DATASET = sys.argv[1] if len(sys.argv) > 1 else "lichess"
BEST = sys.argv[2] if len(sys.argv) > 2 else "cnn"
FIG = OUT / "fig"
FIG.mkdir(exist_ok=True)
INK, GREY = "#1f2933", "#9aa5b1"
COL = {"Logistic regression": "#9aa5b1", "Gradient-boosted trees": "#e0a23a", "CNN (from scratch)": "#2f6fb0",
       "Maia-2 fine-tuned": "#c8553d"}
plt.rcParams.update({"font.size": 13, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": GREY, "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "figure.dpi": 160, "savefig.bbox": "tight"})

d = D.load(DATASET)
part = D.split_by_game(d)
te = part == 2
dt = {k: v[te] for k, v in d.items()}
y = dt["y"]

base = np.load(OUT / "baseline_preds.npz")
assert len(base["y"]) == len(y) and (base["y"] == y).all(), "baseline predictions are from a different data snapshot"
preds = {"Logistic regression": base["p_lr"], "Gradient-boosted trees": base["p_gb"]}
for label, name in [("CNN (from scratch)", "cnn"), ("Maia-2 fine-tuned", "maia")]:
    f = OUT / f"{name}_preds.npz"
    if f.exists():
        z = np.load(f)
        if len(z["y"]) == len(y) and (z["y"] == y).all():
            preds[label] = z["p"]
        else:
            print("SKIP (stale snapshot):", name)
best_label = {"cnn": "CNN (from scratch)", "maia": "Maia-2 fine-tuned"}[BEST]
pb = preds[best_label]

res = {"n_test": int(len(y)), "base_rate": float(y.mean()), "best": best_label, "models": {}}
res["models"]["Always predict the average"] = metrics(y, np.full(len(y), y.mean()))
for k, p in preds.items():
    m = metrics(y, p)
    # balanced accuracy at the best threshold, comparable in spirit to Maia's balanced-set accuracy
    fpr, tpr, _ = roc_curve(y, p)
    m["balanced_acc"] = float(((tpr + 1 - fpr) / 2).max())
    res["models"][k] = m

# 1. headline comparison
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
names = list(preds)
for ax, key, title, floor in [(axes[0], "roc_auc", "ROC AUC (0.5 = chance)", 0.5),
                              (axes[1], "pr_auc", "Average precision (PR AUC)", res["base_rate"])]:
    vals = [res["models"][n][key] for n in names]
    bars = ax.barh(names[::-1], vals[::-1], color=[COL[n] for n in names[::-1]])
    ax.bar_label(bars, fmt="%.3f", padding=3)
    ax.axvline(floor, color=INK, lw=1, ls="--")
    ax.set_xlim(min(floor, min(vals)) - 0.03, max(vals) + 0.05)
    ax.set_title(title, loc="left")
axes[1].set_yticklabels([])
fig.savefig(FIG / "res_compare.png"); plt.close(fig)

# 2. ROC and PR curves
fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
for n, p in preds.items():
    fpr, tpr, _ = roc_curve(y, p)
    axes[0].plot(fpr, tpr, color=COL[n], lw=2, label=f"{n} ({res['models'][n]['roc_auc']:.3f})")
    pr, rc, _ = precision_recall_curve(y, p)
    axes[1].plot(rc, pr, color=COL[n], lw=2)
axes[0].plot([0, 1], [0, 1], color=GREY, ls="--", lw=1)
axes[0].set_xlabel("False positive rate"); axes[0].set_ylabel("True positive rate"); axes[0].legend(frameon=False, fontsize=10)
axes[1].axhline(res["base_rate"], color=GREY, ls="--", lw=1)
axes[1].set_xlabel("Recall"); axes[1].set_ylabel("Precision"); axes[1].set_ylim(0, 1)
axes[0].set_title("ROC curve", loc="left"); axes[1].set_title("Precision-recall curve", loc="left")
fig.savefig(FIG / "res_curves.png"); plt.close(fig)

# 3. calibration
fig, ax = plt.subplots(figsize=(5.5, 5))
for n, p in preds.items():
    frac, mean = calibration_curve(y, p, n_bins=12, strategy="quantile")
    ax.plot(mean * 100, frac * 100, "o-", color=COL[n], lw=2, ms=4, label=n)
lim = max(ax.get_xlim()[1], ax.get_ylim()[1])
ax.plot([0, lim], [0, lim], color=GREY, ls="--", lw=1)
ax.set_xlabel("Predicted mistake probability (%)"); ax.set_ylabel("Actual mistake rate (%)")
ax.set_title("Predicted probabilities match reality", loc="left"); ax.legend(frameon=False, fontsize=10)
fig.savefig(FIG / "res_calibration.png"); plt.close(fig)

# 4. lift by decile for the best model
order = np.argsort(pb)
dec = np.array_split(order, 10)
rates = [float(y[i].mean()) for i in dec]
res["decile_rates"] = rates
res["top_decile_capture"] = float(y[dec[-1]].sum() / y.sum())
fig, ax = plt.subplots(figsize=(7, 4))
bars = ax.bar(range(1, 11), [r * 100 for r in rates], color=COL[best_label])
ax.bar_label(bars, fmt="%.0f%%")
ax.axhline(res["base_rate"] * 100, color=INK, ls="--", lw=1)
ax.set_xticks(range(1, 11)); ax.set_xlabel("Positions ranked by predicted difficulty (decile, 10 = hardest)")
ax.set_ylabel("Actual mistake rate (%)")
ax.set_title(f"Hardest tenth: {rates[-1]/rates[0]:.0f}x the mistake rate of the easiest tenth", loc="left")
fig.savefig(FIG / "res_deciles.png"); plt.close(fig)

# 5. sliced performance
def sliced(groups, labels):
    out = {}
    for i, lab in enumerate(labels):
        mk = groups == i
        if mk.sum() > 500 and 0 < y[mk].mean() < 1:
            out[lab] = {"n": int(mk.sum()), "rate": float(y[mk].mean())} | {n: float(roc_auc_score(y[mk], p[mk])) for n, p in preds.items()}
    return out

clock = dt["clock"]
cb = np.where(np.isnan(clock), -1, np.digitize(clock, [60, 120, 300, 600, 1200]))
res["by_band"] = sliced(D.band(dt["elo_self"]), D.BAND_NAMES)
res["by_phase"] = sliced(D.phase(dt), ["Opening", "Middlegame", "Endgame"])
res["by_clock"] = sliced(cb, ["30-60s", "1-2m", "2-5m", "5-10m", "10-20m", "20m+"])
fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
for ax, key, title in [(axes[0], "by_band", "By rating band"), (axes[1], "by_phase", "By game phase"), (axes[2], "by_clock", "By time left")]:
    labs = list(res[key]); x = np.arange(len(labs)); w = 0.8 / len(preds)
    for j, n in enumerate(preds):
        ax.bar(x + j * w - 0.4 + w / 2, [res[key][l][n] for l in labs], w, color=COL[n], label=n)
    ax.set_xticks(x); ax.set_xticklabels(labs, fontsize=10); ax.set_ylim(0.5, None); ax.set_title(title, loc="left")
axes[0].set_ylabel("ROC AUC"); axes[0].legend(frameon=False, fontsize=9)
fig.savefig(FIG / "res_slices.png"); plt.close(fig)

# 6. training curves
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for name, lab in [("cnn", "CNN (from scratch)"), ("maia", "Maia-2 fine-tuned")]:
    f = OUT / f"{name}.json"
    if f.exists() and lab in preds:
        h = json.load(open(f))["history"]
        ep = [r["epoch"] for r in h]
        axes[0].plot(ep, [r["train_loss"] for r in h], color=COL[lab], ls="--", lw=2)
        axes[0].plot(ep, [r["val_loss"] for r in h], color=COL[lab], lw=2, label=lab)
        axes[1].plot(ep, [r["val_roc_auc"] for r in h], "o-", color=COL[lab], lw=2, label=lab)
axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Log loss (dashed = train, solid = validation)"); axes[0].legend(frameon=False, fontsize=10)
axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Validation ROC AUC")
fig.savefig(FIG / "res_training.png"); plt.close(fig)

# 7. error analysis numbers for the best model
thr = np.quantile(pb, 0.9)
lo = np.quantile(pb, 0.1)
grp = {"confident_and_right (top 10%, mistake)": (pb >= thr) & (y == 1),
       "false_alarm (top 10%, no mistake)": (pb >= thr) & (y == 0),
       "missed (bottom 10%, mistake)": (pb <= lo) & (y == 1),
       "all": np.ones(len(y), bool)}
ph = D.phase(dt)
res["error_groups"] = {k: {"n": int(m.sum()), "legal_moves": float(dt["n_legal"][m].mean()),
                           "in_check_pct": float(dt["in_check"][m].mean() * 100),
                           "endgame_pct": float((ph[m] == 2).mean() * 100),
                           "avg_rating": float(dt["elo_self"][m].mean()),
                           "median_clock_s": float(np.nanmedian(dt["clock"][m])),
                           "win_prob_before": float(dt["wp_before"][m].mean()),
                           "avg_drop": float(dt["wp_drop"][m].mean())} for k, m in grp.items()}
# how costly are the mistakes the model catches vs misses
res["missed_drop_median"] = float(np.median(dt["wp_drop"][(pb <= lo) & (y == 1)])) if ((pb <= lo) & (y == 1)).any() else None
json.dump(res, open(OUT / "results.json", "w"), indent=1)
print(json.dumps({k: v for k, v in res.items() if k in ("models", "decile_rates", "top_decile_capture", "by_band")}, indent=1))
