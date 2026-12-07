"""Tests for request validation, the scoring service and the headline result."""
import asyncio
import json

import numpy as np
import pytest

import service
from common import OUT

MIDDLEGAME = "r1bq1rk1/pp2bppp/2n1pn2/3p4/2PP4/2N1PN2/PP2BPPP/R1BQ1RK1 w - - 0 9"


# ---- validation (no model needed)
@pytest.mark.parametrize("fen", ["", "not a fen", None, 42, "8/8/8/8/8/8/8/8 w - - 0 1",
                                 "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1 extra junk here"])
def test_bad_positions_are_rejected(fen):
    with pytest.raises(service.BadRequest):
        service.validate(fen)


def test_finished_games_are_rejected():
    with pytest.raises(service.BadRequest):
        service.validate("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1")       # stalemate


@pytest.mark.parametrize("ratings", [[], [100], [5000], ["1500"], [True], list(range(1000, 1040))])
def test_bad_ratings_are_rejected(ratings):
    with pytest.raises(service.BadRequest):
        service.validate(MIDDLEGAME, ratings)


@pytest.mark.parametrize("clock", [-1, "300", float("inf")])
def test_bad_clock_is_rejected(clock):
    with pytest.raises(service.BadRequest):
        service.validate(MIDDLEGAME, clock=clock)


def test_time_controls_outside_the_trained_range_are_rejected():
    for base in (0, 30, 100000):
        with pytest.raises(service.BadRequest):
            service.validate(MIDDLEGAME, tc_base=base)


def test_defaults_are_filled_in():
    _, ratings, clock, base, inc = service.validate(MIDDLEGAME)
    assert ratings == list(service.DEFAULT_RATINGS) and (clock, base, inc) == (300.0, 600, 0)


# ---- model
@pytest.mark.model
def test_scores_are_probabilities_and_repeatable(scorer):
    a = scorer.score(MIDDLEGAME, [800, 1600, 2400])
    b = scorer.score(MIDDLEGAME, [800, 1600, 2400])
    assert list(a["risk"]) == ["800", "1600", "2400"]
    assert all(0.0 < v < 1.0 for v in a["risk"].values())
    assert a["risk"] == b["risk"]


@pytest.mark.model
def test_batched_scores_match_one_at_a_time(scorer):
    batch = scorer.score(MIDDLEGAME, [1000, 2000])["risk"]
    for r in (1000, 2000):
        assert scorer.score(MIDDLEGAME, [r])["risk"][str(r)] == pytest.approx(batch[str(r)], abs=0.01)


@pytest.mark.model
def test_weaker_players_are_at_more_risk_on_average(scorer):
    fens = [MIDDLEGAME,
            "r2q1rk1/ppp2ppp/2npbn2/2b1p3/2B1P3/2NPBN2/PPP2PPP/R2Q1RK1 w - - 6 8",
            "2r3k1/pp3ppp/4pn2/3p4/3P4/2P1PN2/P4PPP/2R3K1 b - - 0 20",
            "r1b2rk1/2q1bppp/p2ppn2/1p6/3NPP2/2N1B3/PPP1B1PP/R2Q1RK1 w - - 0 12"]
    lo = np.mean([scorer.score(f, [1000])["risk"]["1000"] for f in fens])
    hi = np.mean([scorer.score(f, [2600])["risk"]["2600"] for f in fens])
    assert lo > hi


def call(method, path, body=None):
    """Drive the ASGI app directly, without a web server."""
    sent, payload = [], json.dumps(body).encode() if body is not None else b""

    async def receive():
        return {"type": "http.request", "body": payload, "more_body": False}

    async def send(msg):
        sent.append(msg)

    asyncio.run(service.app({"type": "http", "path": path, "method": method}, receive, send))
    return sent[0]["status"], json.loads(sent[1]["body"])


@pytest.mark.model
def test_http_endpoints(scorer, monkeypatch, tmp_path):
    monkeypatch.setattr(service, "_scorer", scorer)
    monkeypatch.setattr(service, "LOG_PATH", tmp_path / "requests.jsonl")
    assert call("GET", "/health")[0] == 200
    status, body = call("POST", "/score", {"fen": MIDDLEGAME, "ratings": [1500]})
    assert status == 200 and 0 < body["risk"]["1500"] < 1
    assert (tmp_path / "requests.jsonl").read_text().count("\n") == 1
    assert call("POST", "/score", {"fen": "nonsense"})[0] == 422
    assert call("POST", "/score", {"fen": MIDDLEGAME, "rating": 1500})[0] == 422   # unknown field
    assert call("GET", "/nowhere")[0] == 404


# ---- headline result
@pytest.mark.data
def test_saved_test_predictions_reproduce_the_reported_auc():
    from sklearn.metrics import roc_auc_score
    f, g = OUT / "maia_preds.npz", OUT / "baseline_preds.npz"
    if not (f.exists() and g.exists()):
        pytest.skip("saved predictions not found")
    m, b = np.load(f), np.load(g)
    assert (m["y"] == b["y"]).all()                      # every model was scored on the same test positions
    assert len(m["y"]) == 447_337
    assert roc_auc_score(m["y"], m["p"]) == pytest.approx(0.774, abs=0.001)
    assert roc_auc_score(b["y"], b["p_gb"]) == pytest.approx(0.704, abs=0.001)


@pytest.mark.model
def test_simultaneous_requests_get_their_own_answers(scorer, monkeypatch, tmp_path):
    """Requests batched into one forward pass must each get the answer they would get alone."""
    monkeypatch.setattr(service, "_scorer", scorer)
    fens = ["r2q1rk1/ppp2ppp/2npbn2/2b1p3/2B1P3/2NPBN2/PPP2PPP/R2Q1RK1 w - - 6 8", MIDDLEGAME,
            "2r3k1/pp3ppp/4pn2/3p4/3P4/2P1PN2/P4PPP/2R3K1 b - - 0 20"] * 8

    async def burst():
        return await asyncio.gather(*[service.score_batched(f, [1000 + 100 * (i % 5), 2400]) for i, f in enumerate(fens)])

    got = asyncio.run(burst())
    for i, (f, g) in enumerate(zip(fens, got)):
        alone = scorer.score(f, [1000 + 100 * (i % 5), 2400])["risk"]
        assert list(g["risk"]) == list(alone)
        for k in alone:
            assert g["risk"][k] == pytest.approx(alone[k], abs=0.01)
