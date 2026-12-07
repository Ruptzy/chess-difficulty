"""Shared helpers: paths, win-probability conversion, compact board encoding."""
import math
import os
from pathlib import Path

import chess
import numpy as np

# Data, model weights and results live outside the repository.  Set
# CHESS_DIFFICULTY_HOME to move them (the tests and CI run without it).
HOME = Path(os.environ.get("CHESS_DIFFICULTY_HOME", r"E:\chess-difficulty"))
DATA = HOME / "data"
OUT = HOME / "out"
ENGINE_DIR = HOME / "engine"
MAIA_DIR = HOME / "maia2_models"
MIN_PLY = 10          # skip the first 5 moves each (opening theory)
MATE_CP = 10000
BLUNDER_DROP = 10.0   # win-probability points lost by the mover


def win_pct(cp):
    """Lichess conversion from centipawns to win probability (0-100)."""
    return 50.0 + 50.0 * (2.0 / (1.0 + math.exp(-0.00368208 * cp)) - 1.0)


def encode_board(board: chess.Board):
    """12 bitboards from the mover's point of view (mover's pieces first,
    board flipped so the mover always plays 'up'), plus castling bits and
    en-passant file."""
    us, them = board.turn, not board.turn
    bbs = []
    for color in (us, them):
        for pt in range(1, 7):
            bb = board.pieces_mask(pt, color)
            if us == chess.BLACK:
                bb = chess.flip_vertical(bb)
            bbs.append(bb)
    castle = (
        (1 if board.has_kingside_castling_rights(us) else 0)
        | (2 if board.has_queenside_castling_rights(us) else 0)
        | (4 if board.has_kingside_castling_rights(them) else 0)
        | (8 if board.has_queenside_castling_rights(them) else 0)
    )
    ep = chess.square_file(board.ep_square) if board.ep_square is not None else -1
    return bbs, castle, ep


FIELDS = {
    "bb": np.uint64, "castle": np.uint8, "ep": np.int8,
    "elo_self": np.int16, "elo_opp": np.int16,
    "clock": np.float32, "tc_base": np.int32, "tc_inc": np.int16,
    "ply": np.int16, "cp_before": np.int16, "cp_after": np.int16,
    "wp_drop": np.float32, "game": np.int32,
    "n_legal": np.uint8, "in_check": np.uint8,
    "mv_from": np.uint8, "mv_to": np.uint8,
}


class ShardWriter:
    def __init__(self, folder: Path, prefix: str):
        self.folder, self.prefix = folder, prefix
        folder.mkdir(parents=True, exist_ok=True)
        self.rows = {k: [] for k in FIELDS}
        self.n_shards = len(list(folder.glob(f"{prefix}_*.npz")))

    def add(self, **kw):
        for k in FIELDS:
            self.rows[k].append(kw[k])

    def __len__(self):
        return len(self.rows["ply"])

    def flush(self):
        if not len(self):
            return
        arrs = {k: np.array(v, dtype=FIELDS[k]) for k, v in self.rows.items()}
        tmp = self.folder / f"{self.prefix}_{self.n_shards:05d}.tmp.npz"
        np.savez(tmp, **arrs)
        tmp.rename(self.folder / f"{self.prefix}_{self.n_shards:05d}.npz")
        self.n_shards += 1
        self.rows = {k: [] for k in FIELDS}


def load_shards(folder: Path, prefix: str):
    files = sorted(f for f in folder.glob(f"{prefix}_*.npz") if ".tmp" not in f.name)
    parts = [np.load(f) for f in files]
    return {k: np.concatenate([p[k] for p in parts]) for k in FIELDS}
