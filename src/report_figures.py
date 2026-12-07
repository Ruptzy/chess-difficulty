"""Draw the figures used in docs/Project_report.md from the saved results.

Usage: python report_figures.py [quick]
Writes SVG files to docs/figures/ and copies the sheet of example board pictures.
"""
import json
import shutil
from pathlib import Path

import matplotlib
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import roc_curve

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import dataset as D
from common import OUT

FIG = Path(__file__).resolve().parent.parent / "docs" / "figures"
EBONY, IVORY, CARD = "#1F1D1A", "#F4EEDF", "#FBF7EC"
GREEN, RED, GOLD, PINK, GREY, SOFT = "#4C7A52", "#B8402A", "#C79A3A", "#D98B76", "#A79F8F", "#55504A"
plt.rcParams.update({"axes.facecolor": "#FBF7EC", "figure.facecolor": "#FBF7EC", "font.family": "Segoe UI", "font.size": 26, "svg.fonttype": "path", "figure.dpi": 72, "savefig.dpi": 72,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": GREY, "axes.linewidth": 1.5,
                     "text.color": EBONY, "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": SOFT,
                     "xtick.major.size": 0, "ytick.major.size": 0, "xtick.major.pad": 10, "ytick.major.pad": 10})


def new(w, h, box):
    f = plt.figure(figsize=(w / 72, h / 72))
    return f, f.add_axes(box)


def save(f, name):
    f.savefig(FIG / name, facecolor="#FBF7EC")
    plt.close(f)
    print("wrote", name)


def history(name):
    return [h["val_roc_auc"] for h in json.load(open(OUT / f"{name}.json"))["history"]]


def heatmap():
    """Mistake rate by rating band and move number."""
    d = D.load("lichess_all")
    y, b, mv = d["y"], D.band(d["elo_self"]), d["ply"] // 2 + 1
    mb = np.digitize(mv, [10, 15, 20, 30, 40])
    ok = (mv >= 6) & (mv < 60)
    M = np.array([[y[ok & (b == i) & (mb == j)].mean() * 100 for j in range(6)] for i in range(6)])
    f, ax = new(964, 500, [0.17, 0.22, 0.82, 0.76])
    ax.imshow(M, cmap=LinearSegmentedColormap.from_list("r", ["#F6EBD9", "#E3A089", RED]), aspect="auto")
    for i in range(6):
        for j in range(6):
            dark = (M[i, j] - M.min()) / (M.max() - M.min()) > 0.62
            ax.text(j, i, f"{M[i, j]:.0f}%", ha="center", va="center", fontsize=31, fontweight="semibold", color=IVORY if dark else EBONY)
    ax.set_xticks(range(6), ["6–9", "10–14", "15–19", "20–29", "30–39", "40–59"])
    ax.set_yticks(range(6), ["<1200", "1200+", "1500+", "1800+", "2100+", "2400+"])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xlabel("Move number", labelpad=12); ax.set_ylabel("Player rating", labelpad=12)
    save(f, "mistake_rate_heatmap.svg")


def learning_curves():
    """Validation ROC AUC after each epoch for the three deep models."""
    f, ax = new(900, 480, [0.14, 0.2, 0.83, 0.76])
    for name, label, colour, lw in [("cnn", "CNN on the position", GREEN, 4), ("pixels", "CNN on board pictures", GOLD, 4),
                                    ("maia", "Maia-2 fine-tuned", RED, 5)]:
        h = history(name)
        ax.plot(range(1, len(h) + 1), h, "-o", color=colour, lw=lw, ms=11, mec=CARD, mew=2, label=label)
    ax.set_xticks([1, 4, 7, 10]); ax.set_yticks([0.72, 0.75, 0.78]); ax.set_ylim(0.705, 0.785); ax.set_xlim(0.5, 10.5)
    ax.yaxis.grid(True, color="#E6DDC6", lw=1.5); ax.set_axisbelow(True)
    ax.legend(loc="center right", frameon=False, fontsize=22, bbox_to_anchor=(1.0, 0.62))
    ax.set_xlabel("Epoch"); ax.set_ylabel("Validation ROC AUC")
    save(f, "learning_curves.svg")


def roc_curves():
    """ROC curves of five models on the shared test set."""
    base = np.load(OUT / "baseline_preds.npz")
    y = base["y"]
    models = [("Logistic regression  0.645", base["p_lr"], GREY, 3.5), ("Boosted trees  0.704", base["p_gb"], GREEN, 3.5),
              ("CNN on the position  0.742", np.load(OUT / "cnn_preds.npz")["p"], PINK, 4),
              ("CNN on board pictures  0.745", np.load(OUT / "pixels_preds.npz")["p"], GOLD, 3.5),
              ("Maia-2 fine-tuned  0.774", np.load(OUT / "maia_preds.npz")["p"], RED, 6)]
    f, ax = new(900, 560, [0.13, 0.18, 0.5, 0.78])
    ax.plot([0, 1], [0, 1], color=GREY, lw=2, ls=(0, (4, 4)))
    for i, (label, p, colour, lw) in enumerate(models):
        fpr, tpr, _ = roc_curve(y, p)
        idx = np.linspace(0, len(fpr) - 1, 400).astype(int)
        ax.plot(fpr[idx], tpr[idx], color=colour, lw=lw, solid_capstyle="round")
        ax.text(1.06, 0.2 + 0.13 * i, label, color=colour, fontsize=22, fontweight="semibold", va="center")
    ax.text(1.06, 0.07, "Coin flip  0.500", color=SOFT, fontsize=22, va="center")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_xticks([0, .5, 1], ["0", "50%", "100%"]); ax.set_yticks([.5, 1], ["50%", "100%"])
    ax.set_xlabel("False alarms (false positive rate)"); ax.set_ylabel("Mistakes caught")
    save(f, "roc_curves.svg")


def data_scaling():
    """Test ROC AUC of fine-tuned Maia-2 by number of training positions."""
    pts = json.load(open(OUT / "scaling.json"))
    x, y = [p["n_train"] for p in pts], [p["test_auc"] for p in pts]
    f, ax = new(900, 480, [0.15, 0.22, 0.82, 0.74])
    ax.axhline(0.742, color=GREEN, lw=3, ls=(0, (6, 5)))
    ax.text(x[-1] * 1.2, 0.7395, "CNN from scratch, all the data: 0.742", color="#3A6642", va="top", ha="right", fontsize=24)
    ax.plot(x, y, "-o", color=RED, lw=6, ms=18, mec=CARD, mew=2.5)
    for i, (a, b) in enumerate(zip(x, y)):
        ax.text(a, b + (-0.005 if i == 0 else 0.005), f"{b:.3f}", ha="center", va="top" if i == 0 else "bottom",
                fontweight="semibold", fontsize=28, color=RED)
    ax.set_xscale("log"); ax.set_xlim(x[0] * 0.8, x[-1] * 1.25); ax.set_xticks(x, ["100K", "300K", "1M", "3.5M"]); ax.minorticks_off()
    ax.set_ylim(0.718, 0.79); ax.set_yticks([0.72, 0.74, 0.76, 0.78]); ax.grid(axis="y", color="#E6DECB", lw=1.5); ax.set_axisbelow(True)
    ax.set_xlabel("Training positions", labelpad=10); ax.set_ylabel("Test ROC AUC", labelpad=10)
    save(f, "data_scaling.svg")


def box(ax, x, y, w, h, title, sub, colour, text=EBONY):
    from matplotlib.patches import FancyBboxPatch
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12", fc=colour, ec="#DDD4BF", lw=1.5))
    ax.text(x + w / 2, y + h * 0.62, title, ha="center", va="center", fontsize=21, fontweight="semibold", color=text)
    ax.text(x + w / 2, y + h * 0.28, sub, ha="center", va="center", fontsize=16, color=text)


def pipeline():
    """Overview of the method: data, preprocessing, models, evaluation."""
    f, ax = new(1200, 470, [0.01, 0.02, 0.98, 0.96])
    ax.set_xlim(0, 12); ax.set_ylim(0, 4.7); ax.axis("off")
    arrow = dict(arrowstyle="-|>", color=GREY, lw=2.5, mutation_scale=22)
    box(ax, 0.1, 1.85, 2.1, 1.0, "Raw game files", "4.8M Lichess games", "#EDE6D3")
    box(ax, 2.7, 1.85, 2.1, 1.0, "Select and label", "93,999 games, 4.4M positions", "#EDE6D3")
    box(ax, 5.3, 1.85, 2.1, 1.0, "Split by game", "80 / 10 / 10", "#EDE6D3")
    for x in (2.2, 4.8):
        ax.annotate("", (x + 0.5, 2.35), (x, 2.35), arrowprops=arrow)
    rows = [(3.55, "Hand-built features", "Benchmark models", "#EDE6D3", EBONY), (2.6, "Board picture", "Image CNN", "#EAD9A8", EBONY),
            (1.65, "Encoded position", "Residual CNN", "#A9C7A2", EBONY), (0.7, "Encoded position", "Maia-2, fine-tuned", RED, IVORY)]
    for y, a, b, colour, text in rows:
        box(ax, 7.9, y - 0.37, 2.1, 0.74, a, b, colour, text)
        ax.annotate("", (7.9, y), (7.4, 2.35), arrowprops=arrow)
        ax.annotate("", (10.4, 2.35), (10.0, y), arrowprops=arrow)
    box(ax, 10.4, 1.85, 1.5, 1.0, "Evaluate", "same test set", "#EDE6D3")
    save(f, "pipeline.svg")


def eda_overview():
    """Mistake rate by rating band and by move number."""
    e = json.load(open(OUT / "eda.json"))
    f = plt.figure(figsize=(1200 / 72, 440 / 72))
    for k, (title, d, colours) in enumerate([("By player rating", e["band_rate"], [RED] + [GREEN] * 5),
                                             ("By move number", e["move_rate"], [GREEN] * 6)]):
        ax = f.add_axes([0.07 + 0.5 * k, 0.2, 0.41, 0.66])
        v = [x * 100 for x in d.values()]
        ax.bar(range(len(v)), v, color=colours, width=0.66)
        for i, x in enumerate(v):
            ax.text(i, x + 0.4, f"{x:.0f}%", ha="center", fontsize=20, fontweight="semibold")
        ax.axhline(e["mistake_rate"] * 100, color=GREY, lw=2, ls=(0, (4, 4)))
        ax.set_xticks(range(len(v)), [n.replace("-1499", "+").replace("-1799", "+").replace("-2099", "+").replace("-2399", "+") for n in d], fontsize=19)
        ax.set_yticks([0, 10, 20], ["0", "10%", "20%"]); ax.set_ylim(0, 25); ax.set_title(title, fontsize=22, loc="left", pad=12)
    f.text(0.5, 0.02, "Dashed line: overall mistake rate, 13.8%", ha="center", fontsize=18, color=SOFT)
    save(f, "eda_overview.svg")


def model_comparison():
    """Test ROC AUC of every model."""
    rows = [("Logistic regression", 0.645, GREY), ("Random forest", 0.695, GREY), ("Gradient-boosted trees", 0.704, GREY),
            ("CNN on the position", 0.742, GREEN), ("CNN on board pictures", 0.745, GOLD), ("Maia-2 fine-tuned", 0.774, RED)]
    f, ax = new(1000, 430, [0.3, 0.18, 0.64, 0.78])
    ax.barh([r[0] for r in rows], [r[1] - 0.5 for r in rows], left=0.5, color=[r[2] for r in rows], height=0.64)
    for i, r in enumerate(rows):
        ax.text(r[1] + 0.004, i, f"{r[1]:.3f}", va="center", fontsize=22, fontweight="semibold")
    ax.set_xlim(0.5, 0.81); ax.set_xticks([0.5, 0.6, 0.7, 0.8]); ax.set_xlabel("Test ROC AUC (0.5 = coin flip)")
    ax.tick_params(axis="y", labelcolor=EBONY)
    save(f, "model_comparison.svg")


def deciles():
    """Observed mistake rate and mean predicted risk in each tenth of predicted risk (calibration)."""
    z = np.load(OUT / "maia_preds.npz")
    p, y = z["p"], z["y"]
    order = np.argsort(p)
    groups = np.array_split(order, 10)
    obs = [y[g].mean() * 100 for g in groups]
    pred = [p[g].mean() * 100 for g in groups]
    f, ax = new(1000, 460, [0.11, 0.2, 0.86, 0.74])
    ax.bar(range(1, 11), obs, color=[GREEN] * 9 + [RED], width=0.66, label="Observed mistake rate")
    ax.plot(range(1, 11), pred, "o", color=EBONY, ms=13, mec=CARD, mew=2.5, label="Mean predicted risk")
    for i, x in enumerate(obs):
        ax.text(i + 1, x + 1.6, f"{x:.1f}%" if x < 2 else f"{x:.0f}%", ha="center", fontsize=20, fontweight="semibold")
    ax.set_xticks(range(1, 11)); ax.set_yticks([0, 20, 40], ["0", "20%", "40%"]); ax.set_ylim(0, 47)
    ax.set_xlabel("Tenth of test positions, sorted by predicted risk (1 = safest, 10 = riskiest)")
    ax.legend(loc="upper left", frameon=False, fontsize=20)
    save(f, "deciles_calibration.svg")
    print("deciles observed", np.round(obs, 1), "predicted", np.round(pred, 1))


def slices():
    """Test ROC AUC of each model within each rating band."""
    r = json.load(open(OUT / "results.json"))["by_band"]
    f, ax = new(1000, 460, [0.12, 0.2, 0.6, 0.74])
    for name, label, colour, lw in [("Logistic regression", "Logistic regression", GREY, 3), ("Gradient-boosted trees", "Boosted trees", SOFT, 3),
                                    ("CNN (from scratch)", "CNN on the position", GREEN, 4), ("Maia-2 fine-tuned", "Maia-2 fine-tuned", RED, 5)]:
        ax.plot(range(len(r)), [v[name] for v in r.values()], "-o", color=colour, lw=lw, ms=10, mec=CARD, mew=2, label=label)
    ax.set_xticks(range(len(r)), ["<1200", "1200+", "1500+", "1800+", "2100+", "2400+"]); ax.set_ylim(0.58, 0.82)
    ax.yaxis.grid(True, color="#E6DDC6", lw=1.5); ax.set_axisbelow(True)
    ax.set_xlabel("Player rating"); ax.set_ylabel("Test ROC AUC")
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False, fontsize=20)
    save(f, "auc_by_rating.svg")


def ablation():
    """What the best model needs: player information, the board, or both."""
    rows = [("Board and player", 0.774, RED), ("Board only", 0.757, GREEN), ("Player information only", 0.627, GREY)][::-1]
    f, ax = new(1000, 300, [0.3, 0.26, 0.64, 0.68])
    ax.barh([r[0] for r in rows], [r[1] - 0.5 for r in rows], left=0.5, color=[r[2] for r in rows], height=0.6)
    for i, r in enumerate(rows):
        ax.text(r[1] + 0.004, i, f"{r[1]:.3f}", va="center", fontsize=22, fontweight="semibold")
    ax.set_xlim(0.5, 0.81); ax.set_xticks([0.5, 0.6, 0.7, 0.8]); ax.set_xlabel("Test ROC AUC"); ax.tick_params(axis="y", labelcolor=EBONY)
    save(f, "ablation.svg")


if __name__ == "__main__":
    import sys
    FIG.mkdir(parents=True, exist_ok=True)
    for draw in (pipeline, eda_overview, model_comparison, deciles, slices, ablation, learning_curves):
        draw()
    if "quick" in sys.argv:          # skip the figures that need the full dataset
        sys.exit()
    roc_curves()
    data_scaling()
    heatmap()
    shutil.copy(OUT / "board_images_sheet.png", FIG / "board_images.png")
