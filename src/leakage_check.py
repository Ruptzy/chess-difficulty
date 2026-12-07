"""Leakage check: how many test positions also occur in the training set, and
how each model scores on the test positions it has never seen.

Usage: python leakage_check.py
"""
import numpy as np

import dataset as D
from common import OUT
from sklearn.metrics import roc_auc_score
d = D.load('lichess_all'); part = D.split_by_game(d)
# position identity: the 12 piece bitboards + castling + en passant (mover's point of view)
key = np.ascontiguousarray(np.column_stack([d['bb'].view(np.uint64).reshape(len(d['y']), 12),
        d['castle'].astype(np.uint64), (d['ep'].astype(np.int64) + 1).astype(np.uint64)]))
h = np.zeros(len(key), np.uint64)
for j in range(key.shape[1]):
    h = (h * np.uint64(1099511628211)) ^ (key[:, j] + np.uint64(0x9E3779B97F4A7C15) + np.uint64(j))
tr, te = part == 0, part == 2
seen = np.isin(h[te], np.unique(h[tr]))
y = d['y'][te]; move = d['ply'][te] // 2 + 1
print('test positions', te.sum(), 'also in training', int(seen.sum()), f'{seen.mean()*100:.2f}%')
print('median move number of repeated positions', np.median(move[seen]), '| share of repeats at move <= 10:', round(float((move[seen] <= 10).mean()), 3))
for n, f, k in [('gb', 'baseline_preds', 'p_gb'), ('cnn', 'cnn_preds', 'p'), ('pixels', 'pixels_preds', 'p'), ('maia', 'maia_preds', 'p')]:
    z = np.load(OUT / f'{f}.npz'); p = z[k]; assert (z['y'] == y).all()
    print(n, 'all', round(roc_auc_score(y, p), 4), 'unseen only', round(roc_auc_score(y[~seen], p[~seen]), 4), 'seen only', round(roc_auc_score(y[seen], p[seen]), 4))
print('games shared train/test', len(set(np.unique(d['game'][tr])) & set(np.unique(d['game'][te]))))
