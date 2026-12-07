"""Turn raw position records into model-ready arrays, with a split by game."""
import numpy as np

from common import BLUNDER_DROP, DATA, load_shards, win_pct

PIECE_VALUES = np.array([1, 3, 3, 5, 9, 0], dtype=np.float32)
BANDS = [0, 1200, 1500, 1800, 2100, 2400, 9999]
BAND_NAMES = ["<1200", "1200-1499", "1500-1799", "1800-2099", "2100-2399", "2400+"]
SCALAR_NAMES = ["elo_self", "elo_opp", "log_clock", "clock_missing", "log_tc_base", "tc_inc", "ply", "clock_fraction"]


def popcount(x):
    x = x.copy()
    c = np.zeros(x.shape, dtype=np.uint8)
    while True:
        nz = x != 0
        if not nz.any():
            return c
        c += nz
        x &= x - np.uint64(1)


def load(prefix, min_clock=30.0):
    if prefix == "lichess_all":       # November 2026 plus the extra October 2026 pull
        parts = []
        for i, p in enumerate(["lichess", "lichessB"]):
            if (DATA / p).exists():
                q = load_shards(DATA / p, p)
                q["game"] = q["game"] + i * 1_000_000
                parts.append(q)
        d = {k: np.concatenate([q[k] for q in parts]) for k in parts[0]}
    else:
        d = load_shards(DATA / prefix, prefix)
    cp = d["cp_before"].astype(np.float32)
    wp_before = 50 + 50 * (2 / (1 + np.exp(-0.00368208 * cp)) - 1)
    keep = (wp_before >= 10) & (np.abs(cp) < 9000)
    clock = d["clock"]
    keep &= np.isnan(clock) | (clock >= min_clock)
    d = {k: v[keep] for k, v in d.items()}
    d["wp_before"] = wp_before[keep]
    d["y"] = (d["wp_drop"] >= BLUNDER_DROP).astype(np.float32)
    return d


def planes(d):
    """[N,17,8,8] uint8: 12 piece planes, 4 castling planes, 1 en-passant plane."""
    n = len(d["ply"])
    pieces = np.unpackbits(np.ascontiguousarray(d["bb"]).view(np.uint8).reshape(n, 12, 8, 1),
                           axis=-1, bitorder="little")   # [N,12,rank,file]
    extra = np.zeros((n, 5, 8, 8), dtype=np.uint8)
    for i in range(4):
        extra[:, i] = ((d["castle"] >> i) & 1)[:, None, None]
    has_ep = d["ep"] >= 0
    extra[np.where(has_ep)[0], 4, :, d["ep"][has_ep]] = 1
    return np.concatenate([pieces, extra], axis=1)


def scalars(d):
    clock = d["clock"].astype(np.float32)
    missing = np.isnan(clock)
    clock = np.where(missing, 600.0, clock)
    return np.stack([
        (d["elo_self"] - 1800) / 400.0,
        (d["elo_opp"] - 1800) / 400.0,
        (np.log1p(clock) - 5.5) / 1.5,
        missing.astype(np.float32),
        (np.log1p(d["tc_base"].astype(np.float32)) - 6.0) / 1.5,
        np.minimum(d["tc_inc"], 60) / 10.0,
        d["ply"] / 60.0 - 1.0,
        np.where(missing, 0.7, np.clip(clock / np.maximum(d["tc_base"].astype(np.float32), 1.0), 0, 1.5)),
    ], axis=1).astype(np.float32)


def handcrafted(d):
    """Simple features for the traditional baselines."""
    counts = popcount(d["bb"]).astype(np.float32)          # [N,12]
    mat_self = counts[:, :6] @ PIECE_VALUES
    mat_opp = counts[:, 6:] @ PIECE_VALUES
    castle = np.stack([(d["castle"] >> i) & 1 for i in range(4)], axis=1).astype(np.float32)
    feats = np.column_stack([
        scalars(d), counts[:, :5], counts[:, 6:11],
        mat_self, mat_opp, mat_self - mat_opp, mat_self + mat_opp,
        d["n_legal"].astype(np.float32), d["in_check"].astype(np.float32), castle,
        (d["elo_self"].astype(np.float32) - d["elo_opp"]) / 400.0,
    ])
    names = SCALAR_NAMES + [f"own_{p}" for p in "PNBRQ"] + [f"opp_{p}" for p in "PNBRQ"] + [
        "material_own", "material_opp", "material_diff", "material_total",
        "n_legal_moves", "in_check", "castle_own_k", "castle_own_q", "castle_opp_k", "castle_opp_q",
        "elo_diff"]
    return feats, names


def split_by_game(d, seed=7):
    """80/10/10 split where every position of a game lands in the same part."""
    games = np.unique(d["game"])
    rng = np.random.default_rng(seed)
    r = rng.random(games.max() + 1)
    part = np.digitize(r[d["game"]], [0.8, 0.9])   # 0 train, 1 val, 2 test
    return part


def band(elo):
    return np.digitize(elo, BANDS[1:-1])


def phase(d):
    """0 opening, 1 middlegame, 2 endgame (by move number and material left)."""
    counts = popcount(d["bb"]).astype(np.float32)
    total = counts[:, :6] @ PIECE_VALUES + counts[:, 6:] @ PIECE_VALUES
    ph = np.ones(len(total), dtype=np.int8)
    ph[d["ply"] < 24] = 0
    ph[total <= 26] = 2
    return ph


def features(d, with_eval=False):
    """Side-information vector shared by the tree baseline and the CNN.
    with_eval adds the engine's win probability before the move."""
    X, names = handcrafted(d)
    if with_eval:
        X = np.column_stack([X, (d["wp_before"] - 50.0) / 25.0, np.abs(d["wp_before"] - 50.0) / 25.0])
        names = names + ["engine_winprob", "engine_winprob_abs"]
    return X.astype(np.float32), names


def standardize(X, mean=None, std=None, fit_mask=None):
    if mean is None:
        mean = X[fit_mask].mean(0)
        std = X[fit_mask].std(0) + 1e-6
    return ((X - mean) / std).astype(np.float32), mean, std

def adapt_otb(d):
    """Map over-the-board master games onto input ranges the model was trained on:
    no clock is recorded, time controls are far longer than online play, and
    ratings above 2800 were never seen.  Same mapping as the grandmaster test in demo.py."""
    d = dict(d)
    clock, base = d["clock"], d["tc_base"].astype(np.float32)
    frac = np.where(np.isnan(clock) | (base <= 0), 0.6, np.clip(clock / np.maximum(base, 1), 0.05, 1.0))
    d["tc_base"] = np.full_like(d["tc_base"], 900)
    d["tc_inc"] = np.full_like(d["tc_inc"], 10)
    d["clock"] = (frac * 900).astype(np.float32)
    d["elo_self"] = np.minimum(d["elo_self"], 2800)
    d["elo_opp"] = np.minimum(d["elo_opp"], 2800)
    return d
