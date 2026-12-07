"""Traditional benchmarks: logistic regression and gradient-boosted trees on
handcrafted features, plus a 'constant' floor. Saves test predictions."""
import json
import time

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import dataset as D
from common import OUT
from model import metrics

import sys
DATASET = sys.argv[1] if len(sys.argv) > 1 else "lichess"
WITH_EVAL = len(sys.argv) > 2 and sys.argv[2] == "eval"
SUF = "_eval" if WITH_EVAL else ""
d = D.load(DATASET)
part = D.split_by_game(d)
X, names = D.features(d, WITH_EVAL)
y = d["y"]
tr, va, te = part == 0, part == 1, part == 2
print("positions", len(y), "train/val/test", tr.sum(), va.sum(), te.sum(), "mistake rate", y.mean())

res = {}
const = np.full(te.sum(), y[tr].mean())
res["constant"] = metrics(y[te], const)

t0 = time.time()
lr = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=300))
lr.fit(X[tr], y[tr])
p_lr = lr.predict_proba(X[te])[:, 1]
res["logistic_regression"] = metrics(y[te], p_lr) | {"fit_sec": time.time() - t0}
coef = dict(sorted(zip(names, lr[-1].coef_[0].tolist()), key=lambda kv: -abs(kv[1])))
print("logreg", res["logistic_regression"])

t0 = time.time()
gb = HistGradientBoostingClassifier(max_iter=600, learning_rate=0.06, max_leaf_nodes=63, n_iter_no_change=20,
                                    early_stopping=True, validation_fraction=0.1, random_state=0)
gb.fit(X[tr], y[tr])
p_gb = gb.predict_proba(X[te])[:, 1]
res["gradient_boosting"] = metrics(y[te], p_gb) | {"fit_sec": time.time() - t0}
print("gboost", res["gradient_boosting"])

np.savez(OUT / f"baseline{SUF}_preds.npz", p_lr=p_lr, p_gb=p_gb, y=y[te])
json.dump({"metrics": res, "logreg_coef": coef, "n": {"train": int(tr.sum()), "val": int(va.sum()), "test": int(te.sum())}},
          open(OUT / f"baseline{SUF}.json", "w"), indent=1)
import joblib
joblib.dump({"lr": lr, "gb": gb}, OUT / f"baseline{SUF}_models.joblib")
