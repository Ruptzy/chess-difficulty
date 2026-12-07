"""Bootstrap confidence intervals for test ROC AUC, resampling whole games.
Usage: python ci.py <dataset>"""
import json
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

import dataset as D
from common import OUT

DATASET = sys.argv[1] if len(sys.argv) > 1 else "lichess_all"
d = D.load(DATASET)
te = D.split_by_game(d) == 2
y, game = d["y"][te], d["game"][te]
del d
b = np.load(OUT / "baseline_preds.npz")
assert np.array_equal(b["y"], y)
preds = {"Logistic regression": b["p_lr"], "Gradient-boosted trees": b["p_gb"],
         "CNN (from scratch)": np.load(OUT / "cnn_preds.npz")["p"], "Maia-2 fine-tuned": np.load(OUT / "maia_preds.npz")["p"]}
order = np.argsort(game, kind="stable")
y, game = y[order], game[order]
preds = {k: v[order] for k, v in preds.items()}
ug, start = np.unique(game, return_index=True)
end = np.append(start[1:], len(game))
rng = np.random.default_rng(0)
B = 200
aucs = {k: [] for k in preds}
for _ in range(B):
    pick = rng.integers(0, len(ug), len(ug))
    idx = np.concatenate([np.arange(start[g], end[g]) for g in pick])
    for k, p in preds.items():
        aucs[k].append(roc_auc_score(y[idx], p[idx]))
aucs = {k: np.array(v) for k, v in aucs.items()}
out = {"n_boot": B, "n_games": int(len(ug)),
       "ci": {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in aucs.items()}}
for a, bb in [("Maia-2 fine-tuned", "CNN (from scratch)"), ("CNN (from scratch)", "Gradient-boosted trees"), ("Maia-2 fine-tuned", "Gradient-boosted trees")]:
    diff = aucs[a] - aucs[bb]
    out[f"diff {a} minus {bb}"] = [float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))]
json.dump(out, open(OUT / "ci.json", "w"), indent=1)
print(json.dumps(out, indent=1))
