"""Tests for the label, the board encoding, the features and the split.
None of these need data or a GPU."""
import chess
import numpy as np
import pytest

import dataset as D
from common import BLUNDER_DROP, encode_board, win_pct
from service import records

START = chess.STARTING_FEN


def rec(fen, ratings=(1500,), clock=300.0):
    return records(chess.Board(fen), list(ratings), clock, 600, 0)


# ---- label
def test_win_pct_is_50_when_level_and_symmetric():
    assert win_pct(0) == pytest.approx(50.0)
    for cp in (50, 300, 1200):
        assert win_pct(cp) + win_pct(-cp) == pytest.approx(100.0)


def test_win_pct_is_monotonic_and_bounded():
    v = [win_pct(c) for c in range(-3000, 3001, 100)]
    assert all(a < b for a, b in zip(v, v[1:]))
    assert 0 < v[0] and v[-1] < 100


def test_mistake_threshold_is_ten_points():
    assert BLUNDER_DROP == 10.0
    # +1.0 pawns to level is about 9 points: not a mistake.  +3.0 to level is about 25: a mistake.
    assert win_pct(100) - win_pct(0) < BLUNDER_DROP < win_pct(300) - win_pct(0)


# ---- board encoding
def test_start_position_has_32_pieces_in_planes():
    P = D.planes(rec(START))
    assert P.shape == (1, 17, 8, 8) and P.dtype == np.uint8
    assert P[0, :12].sum() == 32
    assert P[0, 12:16].min() == 1          # all four castling rights
    assert P[0, 16].sum() == 0             # no en passant


def test_no_square_holds_two_pieces():
    for fen in (START, "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3"):
        assert D.planes(rec(fen))[0, :12].sum(0).max() == 1


def test_board_is_seen_from_the_movers_side():
    """A position and its colour-swapped mirror must encode identically."""
    b = chess.Board("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3")
    m = b.mirror()
    assert m.turn == chess.BLACK
    assert encode_board(b) == encode_board(m)


def test_en_passant_file_is_encoded():
    P = D.planes(rec("rnbqkbnr/ppp1pppp/8/8/3pP3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 2"))
    assert P[0, 16, :, 4].all() and P[0, 16].sum() == 8


def test_castling_bits_follow_rights():
    P = D.planes(rec("r3k2r/8/8/8/8/8/8/R3K2R w Kq - 0 1"))
    assert [int(P[0, 12 + i, 0, 0]) for i in range(4)] == [1, 0, 0, 1]


# ---- features
def test_feature_vector_has_29_named_columns():
    X, names = D.features(rec(START, ratings=(800, 2800)))
    assert X.shape == (2, 29) and len(names) == 29 and len(set(names)) == 29
    assert np.isfinite(X).all()


def test_rating_changes_only_rating_features():
    X, names = D.features(rec(START, ratings=(800, 2800)))
    changed = {n for n, a, b in zip(names, X[0], X[1]) if a != b}
    assert changed == {"elo_self", "elo_opp"}


def test_engine_evaluation_is_not_a_default_input():
    _, names = D.features(rec(START))
    assert not any("engine" in n for n in names)
    _, with_eval = D.features(rec(START), with_eval=True)
    assert len(with_eval) == 31


# ---- split
def synthetic(n_games=2000, per_game=40, seed=0):
    rng = np.random.default_rng(seed)
    return {"game": np.repeat(rng.permutation(n_games), per_game)}


def test_split_never_puts_one_game_in_two_parts():
    d = synthetic()
    part = D.split_by_game(d)
    for g in np.unique(d["game"]):
        assert len(np.unique(part[d["game"] == g])) == 1


def test_split_is_about_80_10_10_and_repeatable():
    d = synthetic()
    part = D.split_by_game(d)
    share = np.bincount(part, minlength=3) / len(part)
    assert share == pytest.approx([0.8, 0.1, 0.1], abs=0.03)
    assert (part == D.split_by_game(d)).all()


def test_rating_bands_and_popcount():
    assert list(D.band(np.array([800, 1200, 1799, 2400, 2900]))) == [0, 1, 2, 5, 5]
    assert list(D.popcount(np.array([0, 1, 0xFF, 2**63], dtype=np.uint64))) == [0, 1, 8, 1]


def test_over_the_board_games_are_mapped_into_trained_ranges():
    d = rec(START, ratings=(2500, 2865))
    d["clock"][:] = np.nan
    d["tc_base"][:] = 0
    a = D.adapt_otb(d)
    assert np.isnan(d["clock"]).all()                  # the input is not modified
    assert a["elo_self"].max() == 2800 and (a["tc_base"] == 900).all() and np.isfinite(a["clock"]).all()
    Xa, _ = D.features(a)
    Xt, _ = D.features(rec(START, ratings=(2500, 2800), clock=540.0))
    assert np.abs(Xa).max() <= np.abs(Xt).max() + 1e-6
