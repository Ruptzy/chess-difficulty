"""Health check for the deployed model on a new batch of labelled games.

Compares the batch with the reference test set on three things and exits with
status 1 if any limit is broken, so it can gate a scheduled job:

  ranking      ROC AUC must not fall more than 0.02 below the reference
  calibration  mean predicted risk must be within 2 points of the observed rate
  score drift  population stability index (PSI) of the scores must be under 0.2

Usage: python monitor.py <dataset> [sample=300000] [model=maia] [otb=1]
"""
import json
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

import dataset as D
import service
from common import OUT

LIMITS = {"auc_drop": 0.02, "calibration_gap": 0.02, "psi": 0.2}


def psi(ref, new, bins=10):
    edges = np.quantile(ref, np.linspace(0, 1, bins + 1))[1:-1]
    a = np.bincount(np.digitize(ref, edges), minlength=bins) / len(ref)
    b = np.bincount(np.digitize(new, edges), minlength=bins) / len(new)
    a, b = np.clip(a, 1e-4, None), np.clip(b, 1e-4, None)
    return float(np.sum((b - a) * np.log(b / a)))


def check(ref_y, ref_p, y, p):
    r = {"n": int(len(y)), "auc": float(roc_auc_score(y, p)), "reference_auc": float(roc_auc_score(ref_y, ref_p)),
         "observed_rate": float(y.mean()), "mean_predicted": float(p.mean()), "psi": psi(ref_p, p)}
    r["alerts"] = [k for k, bad in (("auc_drop", r["reference_auc"] - r["auc"] > LIMITS["auc_drop"]),
                                    ("calibration_gap", abs(r["mean_predicted"] - r["observed_rate"]) > LIMITS["calibration_gap"]),
                                    ("psi", r["psi"] > LIMITS["psi"])) if bad]
    r["status"] = "ALERT" if r["alerts"] else "OK"
    return r


if __name__ == "__main__":
    opts = dict(a.split("=") for a in sys.argv[2:] if "=" in a)
    name, model = sys.argv[1], opts.get("model", "maia")
    d = D.load(name)
    if opts.get("otb") == "1":            # over-the-board games: no clock, long time controls
        d = D.adapt_otb(d)
    n = int(opts.get("sample", 300_000))
    if len(d["y"]) > n:
        idx = np.sort(np.random.default_rng(0).choice(len(d["y"]), n, replace=False))
        d = {k: v[idx] for k, v in d.items()}
    s = service.Scorer(model)
    p = np.concatenate([s.predict({k: v[i:i + 4096] for k, v in d.items()}) for i in range(0, len(d["y"]), 4096)])
    ref = np.load(OUT / f"{model}_preds.npz")
    r = {"dataset": name, "model": model, "otb_adapted": opts.get("otb") == "1", "limits": LIMITS, **check(ref["y"], ref["p"], d["y"], p)}
    json.dump(r, open(OUT / f"monitor_{name}.json", "w"), indent=1)
    print(json.dumps(r, indent=1))
    sys.exit(1 if r["alerts"] else 0)
