"""Which hand-built features matter? Permutation importance of the boosted-tree
benchmark on the test set: shuffle one feature group, measure the drop in ROC AUC.

Usage: python feature_importance.py [dataset=lichess_all] [sample=200000]
Writes out/feature_importance.json and docs/figures/feature_importance.svg.
"""
import json
import sys
from pathlib import Path

import joblib
import matplotlib
import numpy as np
from sklearn.metrics import roc_auc_score

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import dataset as D
from common import OUT

GROUPS = {
    "Player rating": ["elo_self"],
    "Opponent rating": ["elo_opp", "elo_diff"],
    "Clock and time control": ["log_clock", "clock_missing", "log_tc_base", "tc_inc", "clock_fraction"],
    "Move number": ["ply"],
    "Material": [f"own_{p}" for p in "PNBRQ"] + [f"opp_{p}" for p in "PNBRQ"]
                + ["material_own", "material_opp", "material_diff", "material_total"],
    "Number of legal moves": ["n_legal_moves"],
    "In check": ["in_check"],
    "Castling rights": ["castle_own_k", "castle_own_q", "castle_opp_k", "castle_opp_q"],
}

if __name__ == "__main__":
    opts = dict(a.split("=") for a in sys.argv[1:] if "=" in a)
    d = D.load(opts.get("dataset", "lichess_all"))
    X, names = D.features(d)
    te = np.where(D.split_by_game(d) == 2)[0]
    rng = np.random.default_rng(0)
    te = rng.choice(te, min(int(opts.get("sample", 200000)), len(te)), replace=False)
    X, y = X[te], d["y"][te]
    gb = joblib.load(OUT / "baseline_models.joblib")["gb"]
    base = roc_auc_score(y, gb.predict_proba(X)[:, 1])
    res = {}
    for g, cols in GROUPS.items():
        idx = [names.index(c) for c in cols]
        drops = []
        for _ in range(3):
            Xp = X.copy()
            Xp[:, idx] = X[rng.permutation(len(X))][:, idx]      # shuffle the whole group together
            drops.append(base - roc_auc_score(y, gb.predict_proba(Xp)[:, 1]))
        res[g] = float(np.mean(drops))
        print(f"{g:26s} {res[g]:.4f}", flush=True)
    res = dict(sorted(res.items(), key=lambda kv: -kv[1]))
    json.dump({"base_auc": base, "n": len(y), "auc_drop": res}, open(OUT / "feature_importance.json", "w"), indent=1)

    GREEN, RED, GREY, EBONY, SOFT = "#4C7A52", "#B8402A", "#A79F8F", "#1F1D1A", "#55504A"
    plt.rcParams.update({"axes.facecolor": "#FBF7EC", "font.family": "Segoe UI", "font.size": 22, "svg.fonttype": "path", "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": GREY, "text.color": EBONY, "axes.labelcolor": SOFT,
                         "xtick.color": SOFT, "ytick.color": EBONY, "xtick.major.size": 0, "ytick.major.size": 0})
    f = plt.figure(figsize=(900 / 72, 460 / 72))
    ax = f.add_axes([0.34, 0.18, 0.6, 0.78])
    k, v = list(res)[::-1], list(res.values())[::-1]
    ax.barh(k, v, color=[GREEN] * (len(k) - 1) + [RED], height=0.62)
    for i, x in enumerate(v):
        ax.text(x + max(v) * 0.015, i, f"{x:.3f}", va="center", fontsize=20)
    ax.set_xlim(0, max(v) * 1.15); ax.set_xlabel("Drop in test ROC AUC when shuffled", labelpad=10)
    fig = Path(__file__).resolve().parent.parent / "docs" / "figures"
    fig.mkdir(parents=True, exist_ok=True)
    f.savefig(fig / "feature_importance.svg", facecolor="#FBF7EC")
    print("base", base)
