"""Board drawing and position scoring helpers."""
import chess
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import FancyArrowPatch, Rectangle

from common import encode_board

GLYPH = {"P": "♟", "N": "♞", "B": "♝", "R": "♜", "Q": "♛", "K": "♚"}
LIGHT, DARK = "#eeeed2", "#8ca2ad"


def board_from_record(bb, castle, ep, ply):
    """Rebuild a python-chess board from a stored mover-POV record."""
    white_to_move = (int(ply) % 2 == 0)
    board = chess.Board(None)
    board.turn = chess.WHITE if white_to_move else chess.BLACK
    for i in range(12):
        mask = int(bb[i])
        if not white_to_move:
            mask = chess.flip_vertical(mask)
        own = i < 6
        color = board.turn if own else (not board.turn)
        for sq in chess.scan_forward(mask):
            board.set_piece_at(sq, chess.Piece(i % 6 + 1, color))
    return board


def real_square(sq, ply):
    return sq  # moves are stored in real board coordinates


def draw_board(ax, board, move=None, title="", heat=None, flip=None):
    """Draw from the mover's side. `heat` is an optional [8,8] array (rank, file)."""
    flip = (board.turn == chess.BLACK) if flip is None else flip
    def xy(sq):
        f, r = chess.square_file(sq), chess.square_rank(sq)
        return (7 - f, 7 - r) if flip else (f, r)
    for sq in chess.SQUARES:
        x, y = xy(sq)
        base = LIGHT if (chess.square_file(sq) + chess.square_rank(sq)) % 2 else DARK
        ax.add_patch(Rectangle((x, y), 1, 1, color=base, lw=0))
        if heat is not None:
            v = float(heat[chess.square_rank(sq), chess.square_file(sq)])
            if v > 0:
                ax.add_patch(Rectangle((x, y), 1, 1, color="#d1342f", alpha=min(0.85, v), lw=0))
    for sq, piece in board.piece_map().items():
        x, y = xy(sq)
        ax.text(x + 0.5, y + 0.47, GLYPH[piece.symbol().upper()], ha="center", va="center", fontsize=22,
                color="white" if piece.color else "black", fontname="DejaVu Sans",
                path_effects=None if not piece.color else _outline())
    if move is not None:
        (x0, y0), (x1, y1) = xy(move.from_square), xy(move.to_square)
        ax.add_patch(FancyArrowPatch((x0 + .5, y0 + .5), (x1 + .5, y1 + .5), arrowstyle="-|>", mutation_scale=18,
                                     color="#c8553d", lw=3, alpha=0.9, zorder=5))
    ax.set_xlim(0, 8); ax.set_ylim(0, 8); ax.set_aspect("equal"); ax.axis("off")
    ax.set_title(title, fontsize=10, loc="left")


def _outline():
    import matplotlib.patheffects as pe
    return [pe.withStroke(linewidth=1.6, foreground="black")]


def encode_for_model(board, elo_self, elo_opp, clock=None, tc_base=600, tc_inc=0, ply=None):
    """One position -> (planes [1,17,8,8] uint8, scalars [1,7] float32) as numpy."""
    import dataset as D
    bbs, castle, ep = encode_board(board)
    ply = ply if ply is not None else (board.fullmove_number - 1) * 2 + (0 if board.turn else 1)
    d = {"bb": np.array([bbs], dtype=np.uint64), "castle": np.array([castle], dtype=np.uint8),
         "ep": np.array([ep], dtype=np.int8), "elo_self": np.array([elo_self], dtype=np.int16),
         "elo_opp": np.array([elo_opp], dtype=np.int16),
         "clock": np.array([np.nan if clock is None else clock], dtype=np.float32),
         "tc_base": np.array([tc_base], dtype=np.int32), "tc_inc": np.array([tc_inc], dtype=np.int16),
         "ply": np.array([ply], dtype=np.int16)}
    return D.planes(d), D.scalars(d)


@torch.no_grad()
def score_position(model, fen, ratings=(1000, 1400, 1800, 2200, 2600), clock=300, tc_base=600):
    """Difficulty score (probability of a 10+ point mistake) at each rating."""
    board = chess.Board(fen)
    out = {}
    for r in ratings:
        P, S = encode_for_model(board, r, r, clock, tc_base)
        x = torch.from_numpy(P).cuda().float(); s = torch.from_numpy(S).cuda()
        model.eval()
        out[r] = float(torch.sigmoid(model(x, s)).item())
    return out


def saliency(model, P, S):
    """Gradient x input per square for one position -> [8,8] in 0..1."""
    model.eval()
    x = torch.from_numpy(P).cuda().float().requires_grad_(True)
    s = torch.from_numpy(S).cuda()
    model(x, s).sum().backward()
    g = (x.grad * x).detach()[0, :12].abs().sum(0).float().cpu().numpy()
    return g / (g.max() + 1e-9)
