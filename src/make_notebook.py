"""Build project_notebook.ipynb and run it, so every output in it comes from a real execution.

Usage: python make_notebook.py            (about 15 minutes on one graphics card)

The notebook loads the dataset built by build_lichess.py, trains the traditional
benchmark and a short CNN demonstration live, then loads the fully trained deep
models and evaluates them live on the test set.
"""
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parent.parent
nb = nbformat.v4.new_notebook()
nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}


def md(text):
    nb.cells.append(nbformat.v4.new_markdown_cell(text.strip()))


def code(src):
    nb.cells.append(nbformat.v4.new_code_cell(src.strip()))


md("""
# How hard is this chess position for a human?

**Deep Learning final project · Harold Gonzalez**

Supervised task: predict whether the move a player is about to make loses 10 or more win-probability points,
from the position, the player's rating and their clock.

**How to read this notebook.** Every output below was produced by running the notebook from top to bottom.

| Step | In this notebook |
|---|---|
| Building the dataset (55 minutes of streaming, 2 hours of engine time) | Not repeated. The saved dataset is loaded and checked. Code: `src/build_lichess.py`, `src/label_pro.py` |
| Preprocessing, split, exploratory analysis | Run live |
| Traditional benchmark (three models) | Trained and evaluated live |
| CNN training | A short live demonstration on a subset. The full 14-minute run is `src/train_cnn.py` |
| The three fully trained deep models | Loaded from their saved weights and evaluated live on the test set |
| Results, error analysis, generalisation tests | Computed live from those predictions |

The written report is `docs/Project_report.pdf`.
""")

code("""
import json, sys, time, warnings
from pathlib import Path
sys.path.insert(0, "src")
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from sklearn.metrics import roc_auc_score, roc_curve

import dataset as D
import infer
from common import DATA, OUT
from model import DEV, DifficultyNet, metrics, predict, train

plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 110})
GREEN, RED, GOLD, GREY = "#4C7C54", "#B93E28", "#C99A3B", "#A79F8F"
pd.options.display.float_format = "{:.3f}".format
print("PyTorch", torch.__version__, "|", torch.cuda.get_device_name(0))
""")

md("""
## 1. Dataset

The data was built from raw sources, not downloaded ready-made. `src/build_lichess.py` streamed the monthly game
files from database.lichess.org, kept games that carry engine evaluations, and capped six rating bands.
The cell below reads the logs those runs left behind.
""")

code("""
rows = []
for folder, month in [("lichess", "November 2026"), ("lichessB", "October 2026"), ("lichessC", "September 2026 (hold-out)")]:
    p = json.load(open(DATA / folder / "progress.json"))
    rows.append({"Month": month, "Games read": f"{p['scanned']:,}", "Games kept": f"{sum(p['counts']):,}",
                 "Kept per rating band": p["counts"], "Minutes": round(p["minutes"], 1)})
pd.DataFrame(rows)
""")

code("""
d = D.load("lichess_all")           # October + November, after the filters in dataset.load
part = D.split_by_game(d)           # 0 = training, 1 = validation, 2 = test; whole games stay together
y = d["y"]
tr, va, te = part == 0, part == 1, part == 2

split = pd.DataFrame([{"Split": n, "Games": f"{len(np.unique(d['game'][m])):,}", "Positions": f"{m.sum():,}",
                       "Mistake rate": f"{y[m].mean() * 100:.1f}%"}
                      for n, m in [("Training", tr), ("Validation", va), ("Test", te), ("All", np.ones(len(y), bool))]])
shared = set(np.unique(d["game"][tr])) & set(np.unique(d["game"][te]))
print("Games that appear in both training and test:", len(shared))
split
""")

md("""
## 2. Preprocessing

- **Missing values:** games without engine evaluations were dropped when the data was built; a missing clock is filled and flagged.
- **Filtering:** the first five moves per player, positions with under 30 seconds, already-lost positions and forced mates are removed (`dataset.load`).
- **Label:** 1 if the move loses 10 or more win-probability points.
- **Encoding:** each board becomes 17 planes of 8 × 8, always from the side of the player to move.
- **Normalisation:** 29 side features, standardised with training-set statistics only.
""")

code("""
X, names = D.features(d)                                   # 29 hand-built side features
S, f_mean, f_std = D.standardize(X, fit_mask=tr)           # mean and std from the training set only
one = {k: v[:1] for k, v in d.items()}
P1 = D.planes(one)

print("Clock values missing:", int(np.isnan(d["clock"]).sum()))
print("One encoded board:", P1.shape, P1.dtype, "| pieces on it:", int(P1[0, :12].sum()))
print("Side features:", len(names))
print(", ".join(names))
print("After standardising, training mean and std of the first three features:",
      np.round(S[tr][:, :3].mean(0), 3), np.round(S[tr][:, :3].std(0), 3))
""")

md("## 3. Exploratory analysis")

code("""
band = D.band(d["elo_self"])
move = d["ply"] // 2 + 1
fig, ax = plt.subplots(1, 3, figsize=(15, 3.6))

ax[0].bar(["No mistake", "Mistake"], [(1 - y.mean()) * 100, y.mean() * 100], color=[GREEN, RED])
for i, v in enumerate([(1 - y.mean()) * 100, y.mean() * 100]):
    ax[0].text(i, v + 1, f"{v:.1f}%", ha="center")
ax[0].set_title("Class balance", loc="left"); ax[0].set_ylabel("% of positions")

rate = [y[band == i].mean() * 100 for i in range(6)]
ax[1].bar(D.BAND_NAMES, rate, color=GREEN)
for i, v in enumerate(rate):
    ax[1].text(i, v + 0.4, f"{v:.0f}%", ha="center")
ax[1].set_title("Mistake rate by player rating", loc="left"); ax[1].tick_params(axis="x", labelsize=8)

edges = [6, 10, 15, 20, 30, 40, 60]
rm = [y[(move >= a) & (move < b)].mean() * 100 for a, b in zip(edges[:-1], edges[1:])]
ax[2].bar([f"{a}-{b - 1}" for a, b in zip(edges[:-1], edges[1:])], rm, color=GREEN)
for i, v in enumerate(rm):
    ax[2].text(i, v + 0.3, f"{v:.0f}%", ha="center")
ax[2].set_title("Mistake rate by move number", loc="left")
plt.tight_layout(); plt.show()

pd.DataFrame({"Rating band": D.BAND_NAMES, "Positions": [f"{(band == i).sum():,}" for i in range(6)],
              "Mistake rate": [f"{r:.1f}%" for r in rate]})
""")

code("""
heat = np.array([[y[(band == i) & (move >= a) & (move < b)].mean() * 100 for a, b in zip(edges[:-1], edges[1:])] for i in range(6)])
fig, ax = plt.subplots(figsize=(7, 3.4))
im = ax.imshow(heat, cmap="OrRd", aspect="auto")
ax.set_xticks(range(6)); ax.set_xticklabels([f"{a}-{b - 1}" for a, b in zip(edges[:-1], edges[1:])]); ax.set_xlabel("Move number")
ax.set_yticks(range(6)); ax.set_yticklabels(D.BAND_NAMES)
for i in range(6):
    for j in range(6):
        ax.text(j, i, f"{heat[i, j]:.0f}%", ha="center", va="center", color="white" if heat[i, j] > 16 else "black")
ax.set_title("Mistake rate by rating band and move number", loc="left")
plt.tight_layout(); plt.show()
""")

md("""
## 4. Traditional benchmark

Three traditional models on the 29 hand-built features, trained here. They see summary counts, not where the pieces stand.
""")

code("""
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

yte = y[te]
preds, fit_sec = {"Always predict the average": np.full(te.sum(), y[tr].mean())}, {}

t0 = time.time()
lr = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=300)).fit(X[tr], y[tr])
preds["Logistic regression"] = lr.predict_proba(X[te])[:, 1]; fit_sec["Logistic regression"] = time.time() - t0

t0 = time.time()
sub = np.random.default_rng(0).choice(np.where(tr)[0], size=1_000_000, replace=False)
rf = RandomForestClassifier(n_estimators=200, min_samples_leaf=50, max_features="sqrt", n_jobs=-1, random_state=0).fit(X[sub], y[sub])
preds["Random forest"] = rf.predict_proba(X[te])[:, 1]; fit_sec["Random forest"] = time.time() - t0

t0 = time.time()
gb = HistGradientBoostingClassifier(max_iter=600, learning_rate=0.06, max_leaf_nodes=63, n_iter_no_change=20,
                                    early_stopping=True, validation_fraction=0.1, random_state=0).fit(X[tr], y[tr])
preds["Gradient-boosted trees"] = gb.predict_proba(X[te])[:, 1]; fit_sec["Gradient-boosted trees"] = time.time() - t0


def table(pred_dict):
    rows = []
    for k, p in pred_dict.items():
        m = metrics(yte, p)
        rows.append({"Model": k, "Test ROC AUC": m["roc_auc"], "Average precision": m["pr_auc"], "Log loss": m["log_loss"]})
    return pd.DataFrame(rows).set_index("Model")


bench = table(preds)
bench["Fit time (s)"] = [fit_sec.get(k, 0) for k in bench.index]
bench.round(3)
""")

md("### Feature importance\n\nShuffle one group of features in the test set and measure how far the boosted trees' ROC AUC falls.")

code("""
groups = {"Material": [n for n in names if n.startswith(("own_", "opp_", "material_"))],
          "Player rating": ["elo_self"], "Move number": ["ply"], "Number of legal moves": ["n_legal_moves"],
          "Clock and time control": ["log_clock", "clock_missing", "log_tc_base", "tc_inc", "clock_fraction"],
          "Opponent rating": ["elo_opp", "elo_diff"],
          "Castling rights": [n for n in names if n.startswith("castle_")], "In check": ["in_check"]}
rng = np.random.default_rng(0)
idx = rng.choice(np.where(te)[0], 200_000, replace=False)
Xs, ys = X[idx], y[idx]
base_auc = roc_auc_score(ys, gb.predict_proba(Xs)[:, 1])
drop = {}
for g, cols in groups.items():
    Xp = Xs.copy()
    perm = rng.permutation(len(Xp))
    for c in cols:
        Xp[:, names.index(c)] = Xs[perm, names.index(c)]
    drop[g] = base_auc - roc_auc_score(ys, gb.predict_proba(Xp)[:, 1])
drop = dict(sorted(drop.items(), key=lambda kv: kv[1]))
fig, ax = plt.subplots(figsize=(7, 3.2))
ax.barh(list(drop), list(drop.values()), color=[RED if v == max(drop.values()) else GREEN for v in drop.values()])
for i, v in enumerate(drop.values()):
    ax.text(v + 0.002, i, f"{v:.3f}", va="center")
ax.set_xlabel("Drop in test ROC AUC when shuffled"); plt.tight_layout(); plt.show()
""")

md("""
## 5. Deep learning models

| | Model A | Model B | Model C |
|---|---|---|---|
| Name | CNN on the position | CNN on board pictures | Maia-2, fine-tuned |
| Input | 17 planes of 8 × 8 | 128 × 128 RGB picture | 17 planes of 8 × 8 |
| Starting point | Random weights | Random weights | Pretrained weights |

The architectures are defined in `src/model.py`, `src/train_pixels.py` and `src/maia_transfer.py`. The cell below builds each one and counts its parameters.
""")

code("""
from train_pixels import PixelNet, Renderer
from maia_transfer import MaiaDifficulty

nets = {"CNN on the position": DifficultyNet(128, 8, 29, 0.3, 17),
        "CNN on board pictures": PixelNet(n_scalars=29),
        "Maia-2 fine-tuned": MaiaDifficulty(29, f_mean, f_std)}
arch = pd.DataFrame([{"Model": k, "Parameters (millions)": round(sum(p.numel() for p in m.parameters()) / 1e6, 1)} for k, m in nets.items()])
del nets
arch
""")

md("""
### What the image model sees

Every position is drawn as a 128 × 128 picture on the graphics card. Top row: the player then made a mistake. Bottom row: they did not.
""")

code("""
r = Renderer().to(DEV)
ti = np.where(te)[0]
pick = np.concatenate([ti[y[ti] == 1][:6], ti[y[ti] == 0][:6]])
imgs = r(torch.from_numpy(D.planes({k: v[pick] for k, v in d.items()})).to(DEV)).permute(0, 2, 3, 1).cpu().numpy()
print("Picture tensor for one position:", imgs[0].shape)
fig, axes = plt.subplots(2, 6, figsize=(13, 4.6))
for a, im, i in zip(axes.flat, imgs, pick):
    a.imshow(im); a.axis("off"); a.set_title(f"rating {int(d['elo_self'][i])} · {'mistake' if y[i] else 'no mistake'}", fontsize=9)
plt.tight_layout(); plt.show()
""")

md("""
### Live training demonstration

To show the training loop running, the cell below trains the CNN for three epochs on 400,000 training positions,
with binary cross-entropy, AdamW, a one-cycle learning-rate schedule, mirror augmentation and early stopping on validation log loss.
This is a demonstration only. The reported CNN was trained on all 3.5 million positions for up to 10 epochs (`python src/train_cnn.py final data=lichess_all filters=128 blocks=8 lr=0.003 epochs=10`).
""")

code("""
def to_gpu(rows):
    return (torch.from_numpy(D.planes({k: v[rows] for k, v in d.items()})).to(DEV),
            torch.from_numpy(S[rows]).to(DEV), torch.from_numpy(y[rows]).to(DEV))


rng = np.random.default_rng(1)
Xtr, Str, ytr = to_gpu(rng.choice(np.where(tr)[0], 400_000, replace=False))
Xva, Sva, yva = to_gpu(rng.choice(np.where(va)[0], 100_000, replace=False))
torch.manual_seed(0)
demo_model, hist = train(Xtr, Str, ytr, Xva, Sva, yva, filters=128, blocks=8, dropout=0.3, lr=3e-3, wd=1e-4,
                         batch=2048, epochs=3, patience=3, tag="demo")
del Xtr, Str, ytr, Xva, Sva, yva, demo_model
torch.cuda.empty_cache()
pd.DataFrame(hist)[["epoch", "train_loss", "val_loss", "val_roc_auc", "sec"]]
""")

md("""
### Training histories of the full runs

Read from the logs the full training runs saved. Maia-2 is above both CNNs' final scores after one epoch.
""")

code("""
fig, ax = plt.subplots(figsize=(7, 3.4))
runs = {}
for label, name, c in [("CNN on the position", "cnn", GREEN), ("CNN on board pictures", "pixels", GOLD), ("Maia-2 fine-tuned", "maia", RED)]:
    j = json.load(open(OUT / f"{name}.json"))
    h = j["history"]
    ax.plot([e["epoch"] for e in h], [e["val_roc_auc"] for e in h], marker="o", ms=4, color=c, label=label)
    runs[label] = {"Epochs run": len(h), "Best validation ROC AUC": max(e["val_roc_auc"] for e in h), "Training minutes": j["minutes"]}
ax.set_xlabel("Epoch"); ax.set_ylabel("Validation ROC AUC"); ax.legend(frameon=False); plt.tight_layout(); plt.show()
pd.DataFrame(runs).T.astype({"Epochs run": int}).round(3)
""")

md("### Hyperparameter tuning\n\nThe grid search for the CNN (`python src/train_cnn.py tune`): eight settings on a 400,000-position subset, scored on the validation set.")

code("""
grid = pd.DataFrame(json.load(open(OUT / "tuning.json")))
grid = grid[["filters", "blocks", "params_m", "lr", "dropout", "wd", "val_roc_auc", "val_log_loss", "epochs_run"]]
grid["lr"], grid["wd"] = grid["lr"].map("{:g}".format), grid["wd"].map("{:g}".format)
print("Spread across all eight settings:", round(grid.val_roc_auc.max() - grid.val_roc_auc.min(), 3))
grid.round(4)
""")

md("""
## 6. Results on the test set

The three fully trained networks are loaded from their saved weights and run on the 447,337 test positions here.
""")

code("""
dt = {k: v[te] for k, v in d.items()}
t0 = time.time()
cnn, ck_cnn = infer.load_model("cnn")
preds["CNN on the position"] = infer.score(cnn, ck_cnn, dt)
del cnn

pix = PixelNet(n_scalars=29)
pix.load_state_dict(torch.load(OUT / "pixels.pt", map_location="cpu", weights_only=False)["state"])
pix = pix.to(DEV).to(memory_format=torch.channels_last).eval()
Pte, Ste = torch.from_numpy(D.planes(dt)).to(DEV), torch.from_numpy(S[te]).to(DEV)
preds["CNN on board pictures"] = predict(pix, Pte, Ste, bs=2048)
del pix, Pte, Ste

maia, ck_maia = infer.load_model("maia")
preds["Maia-2 fine-tuned"] = infer.score(maia, ck_maia, dt)
torch.cuda.empty_cache()
print(f"Scored {te.sum():,} test positions with three networks in {time.time() - t0:.0f} seconds")

res = table(preds)
gb_auc = res.loc["Gradient-boosted trees", "Test ROC AUC"]
res["Signal above chance vs benchmark"] = [f"{((a - 0.5) / (gb_auc - 0.5) - 1) * 100:+.0f}%" if a > gb_auc else "" for a in res["Test ROC AUC"]]
res.round(3)
""")

code("""
fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
cols = {"Logistic regression": GREY, "Gradient-boosted trees": "#5E574C", "CNN on the position": GREEN,
        "CNN on board pictures": GOLD, "Maia-2 fine-tuned": RED}
for k, c in cols.items():
    fpr, tpr, _ = roc_curve(yte, preds[k])
    ax[0].plot(fpr, tpr, color=c, label=f"{k}  {roc_auc_score(yte, preds[k]):.3f}")
ax[0].plot([0, 1], [0, 1], ls="--", color=GREY, lw=1)
ax[0].set_xlabel("False positive rate"); ax[0].set_ylabel("True positive rate"); ax[0].legend(frameon=False, fontsize=9)
ax[0].set_title("ROC curves on the test set", loc="left")

order = res["Test ROC AUC"].drop("Always predict the average").sort_values()
ax[1].barh(order.index, order.values - 0.5, left=0.5, color=[cols.get(k, GREY) for k in order.index])
for i, v in enumerate(order.values):
    ax[1].text(v + 0.003, i, f"{v:.3f}", va="center")
ax[1].set_xlim(0.5, 0.82); ax[1].set_xlabel("Test ROC AUC (0.5 = coin flip)"); ax[1].set_title("All models", loc="left")
plt.tight_layout(); plt.show()
""")

md("### Is the lead real?\n\nBootstrap of the test set, resampling whole games, for the gap between Maia-2 and the benchmark.")

code("""
games = d["game"][te]
ug, inv = np.unique(games, return_inverse=True)
order_idx = np.argsort(inv, kind="stable")
starts = np.r_[0, np.cumsum(np.bincount(inv))]
rng = np.random.default_rng(0)
pm, pg = preds["Maia-2 fine-tuned"], preds["Gradient-boosted trees"]
aucs, gaps = [], []
for _ in range(200):
    pick_g = rng.integers(0, len(ug), len(ug))
    rows = np.concatenate([order_idx[starts[g]:starts[g + 1]] for g in pick_g])
    a = roc_auc_score(yte[rows], pm[rows]); aucs.append(a); gaps.append(a - roc_auc_score(yte[rows], pg[rows]))
print(f"Maia-2 test ROC AUC, 95% interval: {np.percentile(aucs, 2.5):.3f} to {np.percentile(aucs, 97.5):.3f}")
print(f"Lead over boosted trees, 95% interval: {np.percentile(gaps, 2.5):.3f} to {np.percentile(gaps, 97.5):.3f}")
""")

md("### What the score means in practice\n\nTest positions sorted by predicted risk and cut into ten equal groups.")

code("""
o = np.argsort(pm)
obs = [yte[c].mean() * 100 for c in np.array_split(o, 10)]
prd = [pm[c].mean() * 100 for c in np.array_split(o, 10)]
fig, ax = plt.subplots(figsize=(7.5, 3.4))
ax.bar(range(1, 11), obs, color=[GREEN] * 9 + [RED], label="Observed mistake rate")
ax.plot(range(1, 11), prd, "o", color="black", ms=5, label="Mean predicted risk")
for i, v in enumerate(obs):
    ax.text(i + 1, v + 1, f"{v:.1f}%" if v < 2 else f"{v:.0f}%", ha="center", fontsize=9)
ax.set_xticks(range(1, 11)); ax.set_xlabel("Tenth of test positions (1 = safest, 10 = riskiest)"); ax.legend(frameon=False)
plt.tight_layout(); plt.show()
top = np.array_split(o, 10)[-1]
print(f"Riskiest tenth vs safest tenth: {obs[-1] / obs[0]:.0f} times the mistake rate")
print(f"Share of all mistakes that fall in the riskiest tenth: {yte[top].sum() / yte.sum() * 100:.0f}%")
""")

md("""
## 7. Error analysis

The networks were re-run for this notebook, and mixed-precision inference is not bit-identical between runs, so counts here can differ by a few dozen positions from the report, which uses the predictions saved by the original training runs. The scores agree to three decimals.
""")

code("""
bt, ph = D.band(dt["elo_self"]), D.phase(dt)
by_band = pd.DataFrame({k: [roc_auc_score(yte[bt == i], preds[k][bt == i]) for i in range(6)]
                        for k in ["Logistic regression", "Gradient-boosted trees", "CNN on the position", "Maia-2 fine-tuned"]},
                       index=D.BAND_NAMES)
by_phase = pd.Series({n: roc_auc_score(yte[ph == i], pm[ph == i]) for i, n in enumerate(["Opening", "Middlegame", "Endgame"])})
print("Maia-2 test ROC AUC by phase of the game:", by_phase.round(3).to_dict())
print("Test ROC AUC by rating band:")
by_band.round(3)
""")

code("""
safest, riskiest = np.array_split(o, 10)[0], np.array_split(o, 10)[-1]
groups_ = {"Flagged risky, player did go wrong": riskiest[yte[riskiest] == 1],
           "Flagged risky, player found a good move": riskiest[yte[riskiest] == 0],
           "Flagged safe, player went wrong (misses)": safest[yte[safest] == 1],
           "All test positions": np.arange(len(yte))}
pd.DataFrame([{"Group": g, "Positions": f"{len(ix):,}", "Average rating": round(float(dt["elo_self"][ix].mean())),
               "Average legal moves": round(float(dt["n_legal"][ix].mean()), 1),
               "Win probability lost by the move": round(float(dt["wp_drop"][ix].mean()), 1)} for g, ix in groups_.items()])
""")

md("""
## 8. Generalisation

Two datasets the model never trained on, scored here: a different month of Lichess games, and over-the-board grandmaster games
that were labelled with Stockfish for this project (`src/label_pro.py`). The grandmaster games are licensed and not in the repository.
""")

code("""
rows = []
dc = D.load("lichessC")
pc = infer.score(maia, ck_maia, dc)
rows.append({"Dataset": "Lichess, September 2026 (hold-out month)", "Games": f"{len(np.unique(dc['game'])):,}", "Positions": f"{len(pc):,}",
             "Observed mistake rate": f"{dc['y'].mean() * 100:.1f}%", "Mean predicted": f"{pc.mean() * 100:.1f}%",
             "ROC AUC": round(roc_auc_score(dc["y"], pc), 3)})
del dc
if (DATA / "cb").exists():
    dg = D.adapt_otb(D.load("cb"))
    pgm = infer.score(maia, ck_maia, dg)
    rows.append({"Dataset": "Grandmaster over-the-board games", "Games": f"{len(np.unique(dg['game'])):,}", "Positions": f"{len(pgm):,}",
                 "Observed mistake rate": f"{dg['y'].mean() * 100:.1f}%", "Mean predicted": f"{pgm.mean() * 100:.1f}%",
                 "ROC AUC": round(roc_auc_score(dg["y"], pgm), 3)})
    topg = np.argsort(pgm)[-len(pgm) // 10:]
    print(f"Grandmasters, riskiest tenth by the model: {dg['y'][topg].mean() * 100:.1f}% mistakes, "
          f"{dg['y'][topg].mean() / dg['y'].mean():.1f} times their average")
    del dg
pd.DataFrame(rows)
""")

code("""
sample = np.random.default_rng(0).choice(len(yte), 30_000, replace=False)
ds = {k: v[sample] for k, v in dt.items()}
ratings = [800, 1200, 1600, 2000, 2400, 2800]
sweep = [infer.score(maia, ck_maia, infer.with_rating(ds, r)).mean() * 100 for r in ratings]
fig, ax = plt.subplots(figsize=(6, 3))
ax.plot(ratings, sweep, marker="o", color=RED)
for r, v in zip(ratings, sweep):
    ax.text(r, v + 1, f"{v:.0f}%", ha="center")
ax.set_ylim(0, max(sweep) + 5); ax.set_xlabel("Rating given to the model"); ax.set_ylabel("Average predicted risk (%)")
ax.set_title("Same 30,000 positions, only the rating changed", loc="left"); plt.tight_layout(); plt.show()
""")

md("## 9. Scoring one position\n\nThe finished model as a function: a position goes in, and the mistake risk for each rating comes out.")

code("""
fen = "r1bq2k1/pp1p4/1b1P2p1/np3P1p/8/3P4/PP3P1P/R1BQR1K1 b - - 0 1"
risk = infer.difficulty(maia, ck_maia, fen)
pd.DataFrame({"Rating": list(risk), "Chance of a mistake": [f"{v * 100:.1f}%" for v in risk.values()]})
""")

md("""
## Summary

- The traditional benchmark, trained above, reaches a test ROC AUC of about 0.70.
- Both CNNs trained from scratch reach about 0.74, and the image model matches the one that reads the position.
- Fine-tuned Maia-2 reaches about 0.77, with a lead over the benchmark well outside the bootstrap interval.
- The model holds on a different month and on grandmaster games it never trained on.

Full discussion, literature review and limitations: `docs/Project_report.pdf`.
""")

if __name__ == "__main__":
    out = ROOT / "project_notebook.ipynb"
    import sys
    from jupyter_client.kernelspec import KernelSpec
    from jupyter_client.manager import KernelManager
    km = KernelManager()                 # run the cells with this interpreter, not whichever kernel is registered
    km._kernel_spec = KernelSpec(argv=[sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
                                 language="python", display_name="Python 3")
    NotebookClient(nb, km=km, timeout=3600, resources={"metadata": {"path": str(ROOT)}}).execute()
    nbformat.write(nb, out)
    print("wrote", out)
