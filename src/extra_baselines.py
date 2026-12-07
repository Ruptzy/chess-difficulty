"""Two extra traditional models for context:
  - a random forest on the 29 hand-built features (the benchmark family used in the Maia paper)
  - boosted trees on player information only (ratings, clock, time control, move number): no board at all
Usage: python extra_baselines.py [dataset]"""
import json
import sys
import time

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier

import dataset as D
from common import OUT
from model import metrics

DATASET = sys.argv[1] if len(sys.argv) > 1 else "lichess_all"
d = D.load(DATASET)
part = D.split_by_game(d)
y = d["y"]
X, names = D.features(d)
tr, te = part == 0, part == 2
res = {}

t0 = time.time()
sub = np.random.default_rng(0).choice(np.where(tr)[0], size=min(1_000_000, int(tr.sum())), replace=False)
rf = RandomForestClassifier(n_estimators=200, min_samples_leaf=50, max_features="sqrt", n_jobs=-1, random_state=0)
rf.fit(X[sub], y[sub])
res["random_forest"] = metrics(y[te], rf.predict_proba(X[te])[:, 1]) | {"fit_sec": time.time() - t0, "n_train": int(len(sub))}
print("random forest", res["random_forest"], flush=True)

t0 = time.time()
cols = [names.index(n) for n in D.SCALAR_NAMES] + ([names.index("elo_diff")] if "elo_diff" in names else [])
gb = HistGradientBoostingClassifier(max_iter=600, learning_rate=0.06, max_leaf_nodes=63, n_iter_no_change=20,
                                    early_stopping=True, validation_fraction=0.1, random_state=0)
gb.fit(X[tr][:, cols], y[tr])
res["player_info_only"] = metrics(y[te], gb.predict_proba(X[te][:, cols])[:, 1]) | {"fit_sec": time.time() - t0, "features": [names[c] for c in cols]}
print("player info only", res["player_info_only"], flush=True)
json.dump(res, open(OUT / "extra_baselines.json", "w"), indent=1)
