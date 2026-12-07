"""Transfer learning: fine-tune the pretrained Maia-2 network (Tang et al.,
NeurIPS 2024, MIT licence) to predict mistakes.  Maia-2 was trained to predict
human moves on Lichess games up to Nov 2023; our data is from Oct-Nov 2026, so
there is no overlap with its training period.

Usage: python maia_transfer.py [data=lichess] [epochs=3] [lr=1e-3] [freeze=0] [name=maia]
"""
import json
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from maia2 import model as maia_model

import dataset as D
from common import MAIA_DIR, OUT
from model import DEV, metrics, predict, train

opts = dict(a.split("=") for a in sys.argv[1:] if "=" in a) if __name__ == "__main__" else {}
DATASET = opts.get("data", "lichess")
EPOCHS = int(opts.get("epochs", 3))
LR = float(opts.get("lr", 1e-3))
FREEZE = opts.get("freeze", "0") == "1"
NAME = opts.get("name", "maia")
WITH_EVAL = opts.get("eval", "0") == "1"
SUBSET = int(opts.get("subset", 0))
ABLATE = opts.get("ablate", "")          # "board": hide rating, clock and every other side feature from the network


class MaiaDifficulty(nn.Module):
    def __init__(self, n_scalars, f_mean, f_std, freeze=False):
        super().__init__()
        self.maia = maia_model.from_pretrained(type="rapid", device="cpu", save_root=str(MAIA_DIR))
        self.freeze = freeze
        if freeze:
            for p in self.maia.parameters():
                p.requires_grad_(False)
        self.register_buffer("elo_mean", torch.tensor(f_mean[:2], dtype=torch.float32))
        self.register_buffer("elo_std", torch.tensor(f_std[:2], dtype=torch.float32))
        self.sc = nn.Sequential(nn.Linear(n_scalars, 64), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(1024 + 64, 256), nn.ReLU(), nn.Dropout(0.3), nn.Linear(256, 1))

    def param_groups(self, lr):
        g = [{"params": list(self.sc.parameters()) + list(self.head.parameters()), "lr": lr}]
        if not self.freeze:
            g.append({"params": self.maia.parameters(), "lr": lr / 10})
        return g

    def embed(self, x, s):
        b = x.shape[0]
        ep_file = x[:, 16, 0, :]                                   # [B,8] one-hot en-passant file
        ep_plane = torch.zeros(b, 8, 8, device=x.device, dtype=x.dtype)
        ep_plane[:, 5, :] = ep_file                               # mover is always 'white': target square on rank 6
        boards = torch.cat([x[:, :12], torch.ones(b, 1, 8, 8, device=x.device, dtype=x.dtype),
                            x[:, 12:16], ep_plane[:, None]], dim=1)
        elo = (s[:, :2].float() * self.elo_std + self.elo_mean) * 400 + 1800
        idx = ((elo - 1100) // 100 + 1).clamp(0, 10).long()
        m = self.maia
        embs = m.chess_cnn(boards)
        embs = embs.view(b, embs.size(1), 64)
        h = m.to_patch_embedding(embs) + m.pos_embedding
        h = m.dropout(h)
        e = torch.cat((m.elo_embedding(idx[:, 0]), m.elo_embedding(idx[:, 1])), dim=1)
        return m.last_ln(m.transformer(h, e).mean(dim=1))

    def forward(self, x, s):
        if self.freeze:
            self.maia.eval()
            with torch.no_grad():
                z = self.embed(x, s)
        else:
            z = self.embed(x, s)
        return self.head(torch.cat([z, self.sc(s)], dim=1)).squeeze(1)


if __name__ == "__main__":
    d = D.load(DATASET)
    part = D.split_by_game(d)
    P, y = D.planes(d), d["y"]
    F_raw, feat_names = D.features(d, WITH_EVAL)
    S, f_mean, f_std = D.standardize(F_raw, fit_mask=(part == 0))
    if ABLATE == "board":
        S[:] = 0                       # every position looks like the average player with the average clock
    print("positions", len(y), flush=True)

    def gpu(mask):
        return torch.from_numpy(P[mask]).to(DEV), torch.from_numpy(S[mask]).to(DEV), torch.from_numpy(y[mask]).to(DEV)

    tr = part == 0
    if SUBSET:
        idx = np.where(tr)[0]
        tr = np.zeros(len(y), bool)
        tr[np.random.default_rng(0).choice(idx, SUBSET, replace=False)] = True
    Xva, Sva, yva = gpu(part == 1)
    Xtr, Str, ytr = gpu(tr)
    t0 = time.time()
    model, hist = train(Xtr, Str, ytr, Xva, Sva, yva, lr=LR, wd=1e-4, batch=1024, epochs=EPOCHS, patience=2,
                        tag=NAME, model_fn=lambda: MaiaDifficulty(S.shape[1], f_mean, f_std, FREEZE))
    del Xtr, Str, ytr
    Xte, Ste, yte = gpu(part == 2)
    p = predict(model, Xte, Ste, bs=4096)
    m = metrics(yte.cpu().numpy(), p)
    print("TEST", m, flush=True)
    torch.save({"state": model.state_dict(), "f_mean": f_mean, "f_std": f_std, "freeze": FREEZE,
                "with_eval": WITH_EVAL, "feat_names": feat_names}, OUT / f"{NAME}.pt")
    np.savez(OUT / f"{NAME}_preds.npz", p=p, y=yte.cpu().numpy())
    json.dump({"cfg": {"epochs": EPOCHS, "lr": LR, "freeze": FREEZE, "batch": 1024}, "data": DATASET,
               "ablate": ABLATE, "with_eval": WITH_EVAL, "n_train": int(tr.sum()), "history": hist, "test": m,
               "minutes": (time.time() - t0) / 60,
               "params_m": sum(q.numel() for q in model.parameters()) / 1e6}, open(OUT / f"{NAME}.json", "w"), indent=1)
