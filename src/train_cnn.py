"""Train the CNN.  `python train_cnn.py tune` runs a small search on a subset;
`python train_cnn.py final [key=value ...]` trains the chosen configuration on
all training data and saves the model, history and test predictions."""
import itertools
import json
import sys
import time

import numpy as np
import torch

import dataset as D
from common import OUT
from model import DEV, metrics, predict, train

torch.backends.cudnn.benchmark = True
mode = sys.argv[1]
overrides = dict(a.split("=") for a in sys.argv[2:])

DATASET = overrides.pop("data", "lichess")
WITH_EVAL = overrides.pop("eval", "0") == "1"
d = D.load(DATASET)
part = D.split_by_game(d)
P, y = D.planes(d), d["y"]
F_raw, feat_names = D.features(d, WITH_EVAL)
S, f_mean, f_std = D.standardize(F_raw, fit_mask=(part == 0))
print("positions", len(y), "mistake rate", y.mean(), flush=True)


def gpu(mask):
    return (torch.from_numpy(P[mask]).to(DEV), torch.from_numpy(S[mask]).to(DEV), torch.from_numpy(y[mask]).to(DEV))


Xva, Sva, yva = gpu(part == 1)

if mode == "tune":
    rng = np.random.default_rng(0)
    tr_idx = np.where(part == 0)[0]
    sub = np.zeros(len(y), bool)
    sub[rng.choice(tr_idx, size=min(400_000, len(tr_idx)), replace=False)] = True
    Xtr, Str, ytr = gpu(sub)
    grid = [
        dict(filters=64, blocks=4, lr=2e-3, dropout=0.3, wd=1e-4),
        dict(filters=96, blocks=6, lr=2e-3, dropout=0.3, wd=1e-4),
        dict(filters=96, blocks=6, lr=5e-4, dropout=0.3, wd=1e-4),
        dict(filters=96, blocks=6, lr=5e-3, dropout=0.3, wd=1e-4),
        dict(filters=96, blocks=6, lr=2e-3, dropout=0.0, wd=0.0),
        dict(filters=96, blocks=6, lr=2e-3, dropout=0.5, wd=1e-3),
        dict(filters=128, blocks=8, lr=2e-3, dropout=0.3, wd=1e-4),
        dict(filters=160, blocks=10, lr=1e-3, dropout=0.3, wd=1e-4),
    ]
    rows = []
    for i, cfg in enumerate(grid):
        t0 = time.time()
        model, hist = train(Xtr, Str, ytr, Xva, Sva, yva, epochs=8, patience=2, tag=f"cfg{i}", **cfg)
        m = metrics(yva.cpu().numpy(), predict(model, Xva, Sva))
        rows.append(cfg | {"val_roc_auc": m["roc_auc"], "val_pr_auc": m["pr_auc"], "val_log_loss": m["log_loss"],
                           "epochs_run": len(hist), "minutes": (time.time() - t0) / 60,
                           "params_m": sum(p.numel() for p in model.parameters()) / 1e6})
        print(rows[-1], flush=True)
        json.dump(rows, open(OUT / "tuning.json", "w"), indent=1)
        del model
        torch.cuda.empty_cache()
else:
    cfg = dict(filters=96, blocks=6, lr=2e-3, dropout=0.3, wd=1e-4, epochs=14, batch=2048)
    for k, v in overrides.items():
        cfg[k] = type(cfg[k])(v) if k in cfg else v
    aug = cfg.pop("aug", "1") != "0"
    name = cfg.pop("name", "cnn")
    Xtr, Str, ytr = gpu(part == 0)
    t0 = time.time()
    model, hist = train(Xtr, Str, ytr, Xva, Sva, yva, patience=3, aug=aug, tag=name, **cfg)
    del Xtr, Str, ytr
    Xte, Ste, yte = gpu(part == 2)
    p = predict(model, Xte, Ste)
    m = metrics(yte.cpu().numpy(), p)
    print("TEST", m, flush=True)
    torch.save({"state": model.state_dict(), "cfg": cfg, "f_mean": f_mean, "f_std": f_std, "with_eval": WITH_EVAL, "feat_names": feat_names}, OUT / f"{name}.pt")
    np.savez(OUT / f"{name}_preds.npz", p=p, y=yte.cpu().numpy())
    json.dump({"cfg": cfg, "aug": aug, "data": DATASET, "with_eval": WITH_EVAL, "n_train": int((part == 0).sum()), "history": hist, "test": m, "minutes": (time.time() - t0) / 60,
               "params_m": sum(q.numel() for q in model.parameters()) / 1e6}, open(OUT / f"{name}.json", "w"), indent=1)
