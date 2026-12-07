"""Does a little grandmaster data fix the model's calibration on grandmaster games?
Split the ChessBase set by game (60% adapt / 10% validation / 30% test), fine-tune the
Lichess-trained Maia-2 model on the adapt part, compare before and after on the test part.
Usage: python pro_finetune.py [model=maia] [epochs=2] [lr=2e-4]"""
import json
import sys

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

import dataset as D
import infer
from common import OUT
from model import DEV, metrics, predict, train

opts = dict(a.split("=") for a in sys.argv[1:] if "=" in a)
NAME, EPOCHS, LR = opts.get("model", "maia"), int(opts.get("epochs", 2)), float(opts.get("lr", 2e-4))


def adapt(dp):
    """Same input mapping as demo.py: put master games on ranges the model was trained on."""
    raw_clock, raw_base = dp["clock"].copy(), dp["tc_base"].astype(np.float32)
    frac = np.where(np.isnan(raw_clock) | (raw_base <= 0), 0.6, np.clip(raw_clock / np.maximum(raw_base, 1), 0.05, 1.0))
    dp["tc_base"] = np.full_like(dp["tc_base"], 900)
    dp["tc_inc"] = np.full_like(dp["tc_inc"], 10)
    dp["clock"] = (frac * 900).astype(np.float32)
    dp["elo_self"] = np.minimum(dp["elo_self"], 2800)
    dp["elo_opp"] = np.minimum(dp["elo_opp"], 2800)
    return dp


d = adapt(D.load("cb"))
y = d["y"]
r = np.random.default_rng(11).random(int(d["game"].max()) + 1)[d["game"]]
part = np.digitize(r, [0.6, 0.7])          # 0 adapt, 1 validation, 2 test
model, ck = infer.load_model(NAME)
F, _ = D.features(d, ck["with_eval"])
S, _, _ = D.standardize(F, ck["f_mean"], ck["f_std"])
P = D.planes(d)


def gpu(mask):
    return torch.from_numpy(P[mask]).to(DEV), torch.from_numpy(S[mask]).to(DEV), torch.from_numpy(y[mask]).to(DEV)


def calib(yy, pp):
    order = np.argsort(pp)
    return [[float(pp[k].mean()), float(yy[k].mean())] for k in np.array_split(order, 10)]


Xte, Ste, yte = gpu(part == 2)
yt = yte.cpu().numpy()
p0 = predict(model, Xte, Ste, bs=4096)
base = float(y[part == 0].mean())
const = metrics(yt, np.full(len(yt), base, dtype=np.float32))
out = {"games": int(len(np.unique(d["game"]))), "n_adapt": int((part == 0).sum()), "n_test": int((part == 2).sum()),
       "test_games": int(len(np.unique(d["game"][part == 2]))), "base_rate_test": float(yt.mean()),
       "constant": const, "before": metrics(yt, p0), "before_mean_pred": float(p0.mean()), "before_calibration": calib(yt, p0)}
print("before", out["before"], "mean pred", p0.mean(), flush=True)

Xtr, Str, ytr = gpu(part == 0)
Xva, Sva, yva = gpu(part == 1)
model2, hist = train(Xtr, Str, ytr, Xva, Sva, yva, lr=LR, wd=1e-4, batch=1024, epochs=EPOCHS, patience=2,
                     tag="gm_finetune", model_fn=lambda: model)
p1 = predict(model2, Xte, Ste, bs=4096)
out.update({"after": metrics(yt, p1), "after_mean_pred": float(p1.mean()), "after_calibration": calib(yt, p1),
            "history": hist, "cfg": {"epochs": EPOCHS, "lr": LR}})
print("after", out["after"], "mean pred", p1.mean(), flush=True)
json.dump(out, open(OUT / "pro_finetune.json", "w"), indent=1)
