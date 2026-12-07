"""Repeat the boosted-trees benchmark with different random seeds to measure run-to-run variation."""
import json
import sys

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

import dataset as D
from common import OUT

d = D.load(sys.argv[1] if len(sys.argv) > 1 else "lichess_all")
part = D.split_by_game(d)
y = d["y"]
X, _ = D.features(d)
tr, te = part == 0, part == 2
aucs = []
for seed in (1, 2):
    gb = HistGradientBoostingClassifier(max_iter=600, learning_rate=0.06, max_leaf_nodes=63, n_iter_no_change=20,
                                        early_stopping=True, validation_fraction=0.1, random_state=seed)
    gb.fit(X[tr], y[tr])
    aucs.append(float(roc_auc_score(y[te], gb.predict_proba(X[te])[:, 1])))
    print(seed, aucs[-1], flush=True)
json.dump({"roc_auc": aucs}, open(OUT / "gb_seeds.json", "w"))
