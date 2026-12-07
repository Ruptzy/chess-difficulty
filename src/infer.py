"""Load a trained model and score positions."""
import chess
import numpy as np
import torch

import dataset as D
from common import OUT, encode_board
from model import DEV, DifficultyNet, predict


def load_model(name):
    ck = torch.load(OUT / f"{name}.pt", map_location="cpu", weights_only=False)
    n = len(ck["f_mean"])
    if "freeze" in ck:                       # Maia-2 transfer model
        from maia_transfer import MaiaDifficulty
        model = MaiaDifficulty(n, ck["f_mean"], ck["f_std"], ck["freeze"])
    else:
        c = ck["cfg"]
        model = DifficultyNet(c["filters"], c["blocks"], n, c["dropout"], 17)
    model.load_state_dict(ck["state"])
    return model.to(DEV).eval(), ck


def score(model, ck, d, bs=4096):
    """Predicted mistake probability for every record in d."""
    F, _ = D.features(d, ck["with_eval"])
    S, _, _ = D.standardize(F, ck["f_mean"], ck["f_std"])
    out = []
    for i in range(0, len(S), 200_000):
        sl = slice(i, i + 200_000)
        P = D.planes({k: v[sl] for k, v in d.items()})
        out.append(predict(model, torch.from_numpy(P).to(DEV), torch.from_numpy(S[sl]).to(DEV), bs=bs))
    return np.concatenate(out)


def with_rating(d, rating):
    """Copy of d where both players have the given rating."""
    q = dict(d)
    q["elo_self"] = np.full_like(d["elo_self"], rating)
    q["elo_opp"] = np.full_like(d["elo_opp"], rating)
    return q


def record_from_fen(fen, elo=1500, clock=300.0, tc_base=600, tc_inc=0):
    board = chess.Board(fen)
    bbs, castle, ep = encode_board(board)
    ply = (board.fullmove_number - 1) * 2 + (0 if board.turn else 1)
    return {"bb": np.array([bbs], dtype=np.uint64), "castle": np.array([castle], dtype=np.uint8),
            "ep": np.array([ep], dtype=np.int8), "elo_self": np.array([elo], dtype=np.int16),
            "elo_opp": np.array([elo], dtype=np.int16), "clock": np.array([clock], dtype=np.float32),
            "tc_base": np.array([tc_base], dtype=np.int32), "tc_inc": np.array([tc_inc], dtype=np.int16),
            "ply": np.array([ply], dtype=np.int16), "n_legal": np.array([min(255, board.legal_moves.count())], dtype=np.uint8),
            "in_check": np.array([int(board.is_check())], dtype=np.uint8),
            "wp_before": np.array([50.0], dtype=np.float32)}


def difficulty(model, ck, fen, ratings=(1000, 1400, 1800, 2200, 2600), clock=300.0):
    """The product demo: paste a position, get the chance a player of each rating goes wrong."""
    return {r: float(score(model, ck, record_from_fen(fen, r, clock))[0]) for r in ratings}
