"""Residual CNN for 'will the player go wrong here?' plus training utilities."""
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

DEV = "cuda"


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c1 = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.b1 = nn.BatchNorm2d(c)
        self.c2 = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.b2 = nn.BatchNorm2d(c)

    def forward(self, x):
        y = F.relu(self.b1(self.c1(x)))
        y = self.b2(self.c2(y))
        return F.relu(x + y)


class DifficultyNet(nn.Module):
    def __init__(self, filters=96, blocks=6, n_scalars=29, dropout=0.3, in_planes=17):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(in_planes, filters, 3, padding=1, bias=False),
                                  nn.BatchNorm2d(filters), nn.ReLU())
        self.film = nn.Linear(n_scalars, filters)        # let rating/clock modulate the board features
        self.tower = nn.Sequential(*[Block(filters) for _ in range(blocks)])
        self.reduce = nn.Sequential(nn.Conv2d(filters, 16, 1, bias=False), nn.BatchNorm2d(16), nn.ReLU())
        self.sc = nn.Sequential(nn.Linear(n_scalars, 32), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(16 * 64 + 32, 256), nn.ReLU(), nn.Dropout(dropout), nn.Linear(256, 1))

    def forward(self, x, s):
        h = self.stem(x) + self.film(s)[:, :, None, None]
        h = self.reduce(self.tower(h)).flatten(1)
        return self.head(torch.cat([h, self.sc(s)], dim=1)).squeeze(1)


def metrics(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return {"roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p),
            "log_loss": log_loss(y, p), "brier": brier_score_loss(y, p), "base_rate": float(np.mean(y))}


@torch.no_grad()
def predict(model, X, S, bs=8192):
    model.eval()
    out = []
    for i in range(0, len(X), bs):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out.append(torch.sigmoid(model(X[i:i + bs].float(), S[i:i + bs]).float()))
    return torch.cat(out).cpu().numpy()


def augment(x, s_castle_free):
    """Mirror the board left-right for positions with no castling rights
    (the mirrored position is then an equally legal chess position)."""
    flip = s_castle_free & (torch.rand(len(x), device=x.device) < 0.5)
    x = x.clone()
    x[flip] = x[flip].flip(-1)
    return x


def train(Xtr, Str, ytr, Xva, Sva, yva, *, filters=96, blocks=6, dropout=0.3, lr=2e-3,
          wd=1e-4, batch=2048, epochs=12, patience=3, aug=True, log=print, tag="", model_fn=None):
    """All tensors already on the GPU. Returns best model and history."""
    if model_fn is not None:
        model = model_fn().to(DEV)
        groups = model.param_groups(lr)
        opt = torch.optim.AdamW(groups, weight_decay=wd)
        max_lr = [g["lr"] for g in groups]
    else:
        model = DifficultyNet(filters, blocks, Str.shape[1], dropout, Xtr.shape[1]).to(DEV).to(memory_format=torch.channels_last)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
        max_lr = lr
    steps = epochs * (len(Xtr) // batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=max_lr, total_steps=steps, pct_start=0.15)
    castle_free = Xtr[:, 12:16].flatten(1).sum(1) == 0
    best, best_state, bad, hist = 1e9, None, 0, []
    yva_np = yva.cpu().numpy()
    step = 0
    for ep in range(epochs):
        model.train()
        t0 = time.time()
        perm = torch.randperm(len(Xtr), device=DEV)
        tot, nb = 0.0, 0
        for i in range(0, len(perm) - batch + 1, batch):
            idx = perm[i:i + batch]
            x = Xtr[idx]
            if aug:
                x = augment(x, castle_free[idx])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logit = model(x.float(), Str[idx])
            loss = F.binary_cross_entropy_with_logits(logit.float(), ytr[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if step < steps - 1:
                sched.step()
            step += 1
            tot += loss.item()
            nb += 1
        p = predict(model, Xva, Sva)
        m = metrics(yva_np, p)
        hist.append({"epoch": ep + 1, "train_loss": tot / nb, "val_loss": m["log_loss"],
                     "val_roc_auc": m["roc_auc"], "val_pr_auc": m["pr_auc"], "sec": time.time() - t0})
        log(f"{tag} ep{ep+1} train {tot/nb:.4f} val {m['log_loss']:.4f} auc {m['roc_auc']:.4f} ap {m['pr_auc']:.4f} {time.time()-t0:.0f}s")
        if m["log_loss"] < best - 1e-4:
            best, bad = m["log_loss"], 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                log(f"{tag} early stop at epoch {ep+1}")
                break
    model.load_state_dict(best_state)
    return model, hist
