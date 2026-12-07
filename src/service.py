"""Scoring service: position in, mistake risk by rating out.

Run as a web service:   python -m uvicorn service:app --port 8000      (from src/)
Run once from a shell:  python service.py "<FEN>" [rating ...]

POST /score  {"fen": "...", "ratings": [1000, 1800], "clock": 300}
GET  /health

The app is plain ASGI (no web framework needed beyond uvicorn).  Every scored
request is appended to a JSON-lines log so monitor.py can check for drift.
"""
import asyncio
import json
import os
import sys
import time
from pathlib import Path

import chess
import numpy as np
import torch

import dataset as D
from common import OUT, encode_board

MODEL_NAME = os.environ.get("DIFFICULTY_MODEL", "maia")
LOG_PATH = Path(os.environ.get("DIFFICULTY_LOG", OUT / "service_requests.jsonl"))
DEFAULT_RATINGS = (1000, 1400, 1800, 2200, 2600)
RATING_RANGE = (400, 3200)
MAX_RATINGS = 32


class BadRequest(ValueError):
    pass


def validate(fen, ratings=None, clock=300.0, tc_base=600, tc_inc=0):
    """Check a request and return (board, ratings, clock, tc_base, tc_inc)."""
    if not isinstance(fen, str) or not fen.strip():
        raise BadRequest("fen must be a non-empty string")
    try:
        board = chess.Board(fen)
    except ValueError as e:
        raise BadRequest(f"fen could not be parsed: {e}")
    if not board.is_valid():
        raise BadRequest("fen is not a legal chess position")
    if board.is_game_over():
        raise BadRequest("the game is already over in this position")
    ratings = list(DEFAULT_RATINGS if ratings is None else ratings)
    if not 1 <= len(ratings) <= MAX_RATINGS:
        raise BadRequest(f"ratings must hold 1 to {MAX_RATINGS} values")
    for r in ratings:
        if isinstance(r, bool) or not isinstance(r, (int, float)) or not RATING_RANGE[0] <= r <= RATING_RANGE[1]:
            raise BadRequest(f"each rating must be a number from {RATING_RANGE[0]} to {RATING_RANGE[1]}")
    for name, v, lo in (("clock", clock, 0), ("tc_base", tc_base, 0), ("tc_inc", tc_inc, 0)):
        if isinstance(v, bool) or not isinstance(v, (int, float)) or v < lo or v > 1e6:
            raise BadRequest(f"{name} must be a non-negative number of seconds")
    if not 60 <= tc_base <= 10800:
        raise BadRequest("tc_base must be 60 to 10800 seconds; the model was not trained outside that range")
    return board, [int(r) for r in ratings], float(clock), int(tc_base), int(tc_inc)


def records(board, ratings, clock, tc_base, tc_inc):
    """One record per rating for the same position, in the training format."""
    n = len(ratings)
    bbs, castle, ep = encode_board(board)
    ply = (board.fullmove_number - 1) * 2 + (0 if board.turn else 1)
    elo = np.array(ratings, dtype=np.int16)
    return {"bb": np.tile(np.array([bbs], dtype=np.uint64), (n, 1)), "castle": np.full(n, castle, np.uint8),
            "ep": np.full(n, ep, np.int8), "elo_self": elo, "elo_opp": elo.copy(),
            "clock": np.full(n, clock, np.float32), "tc_base": np.full(n, tc_base, np.int32),
            "tc_inc": np.full(n, tc_inc, np.int16), "ply": np.full(n, ply, np.int16),
            "n_legal": np.full(n, min(255, board.legal_moves.count()), np.uint8),
            "in_check": np.full(n, int(board.is_check()), np.uint8), "wp_before": np.full(n, 50.0, np.float32)}


class Scorer:
    """Loads the model once and scores positions on GPU or CPU."""

    def __init__(self, name=MODEL_NAME, device=None):
        self.name = name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        ck = torch.load(OUT / f"{name}.pt", map_location="cpu", weights_only=False)
        n = len(ck["f_mean"])
        if "freeze" in ck:
            from maia_transfer import MaiaDifficulty
            model = MaiaDifficulty(n, ck["f_mean"], ck["f_std"], ck["freeze"])
        else:
            from model import DifficultyNet
            c = ck["cfg"]
            model = DifficultyNet(c["filters"], c["blocks"], n, c["dropout"], 17)
        model.load_state_dict(ck["state"])
        self.model = model.to(self.device).eval()
        self.ck = ck

    @torch.no_grad()
    def predict(self, d):
        F, _ = D.features(d, self.ck["with_eval"])
        S, _, _ = D.standardize(F, self.ck["f_mean"], self.ck["f_std"])
        x = torch.from_numpy(D.planes(d)).to(self.device).float()
        s = torch.from_numpy(S).to(self.device)
        if self.device == "cuda":
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logit = self.model(x, s)
        else:
            logit = self.model(x, s)
        return torch.sigmoid(logit.float()).cpu().numpy()

    def score(self, fen, ratings=None, clock=300.0, tc_base=600, tc_inc=0):
        board, ratings, clock, tc_base, tc_inc = validate(fen, ratings, clock, tc_base, tc_inc)
        t0 = time.perf_counter()
        p = self.predict(records(board, ratings, clock, tc_base, tc_inc))
        return {"fen": board.fen(), "risk": {str(r): round(float(v), 4) for r, v in zip(ratings, p)},
                "model": self.name, "device": self.device, "latency_ms": round((time.perf_counter() - t0) * 1000, 2)}


class Batcher:
    """Scores requests that arrive while the model is busy together, in one forward pass."""

    def __init__(self, scorer, max_rows=1024):
        self.scorer, self.max_rows, self.loop = scorer, max_rows, None

    async def submit(self, d):
        loop = asyncio.get_running_loop()
        if self.loop is not loop:
            self.loop, self.queue = loop, asyncio.Queue()
            self.task = loop.create_task(self._run())
        fut = loop.create_future()
        self.queue.put_nowait((d, fut))
        return await fut

    async def _run(self):
        while True:
            items = [await self.queue.get()]
            rows = len(items[0][0]["ply"])
            while rows < self.max_rows and not self.queue.empty():
                items.append(self.queue.get_nowait())
                rows += len(items[-1][0]["ply"])
            try:
                d = {k: np.concatenate([it[0][k] for it in items]) for k in items[0][0]}
                p = await self.loop.run_in_executor(None, self.scorer.predict, d)
            except Exception as e:
                for _, fut in items:
                    if not fut.done():
                        fut.set_exception(e)
                continue
            i = 0
            for q, fut in items:
                n = len(q["ply"])
                if not fut.done():
                    fut.set_result(p[i:i + n])
                i += n


_scorer = None
_batcher = None


def get_scorer():
    global _scorer
    if _scorer is None:
        _scorer = Scorer()
    return _scorer


async def score_batched(fen, ratings=None, clock=300.0, tc_base=600, tc_inc=0):
    """Same answer as Scorer.score, but shares a forward pass with other waiting requests."""
    global _batcher
    s = get_scorer()
    if _batcher is None or _batcher.scorer is not s:
        _batcher = Batcher(s)
    board, ratings, clock, tc_base, tc_inc = validate(fen, ratings, clock, tc_base, tc_inc)
    t0 = time.perf_counter()
    p = await _batcher.submit(records(board, ratings, clock, tc_base, tc_inc))
    return {"fen": board.fen(), "risk": {str(r): round(float(v), 4) for r, v in zip(ratings, p)},
            "model": s.name, "device": s.device, "latency_ms": round((time.perf_counter() - t0) * 1000, 2)}


def log_request(result):
    try:
        with open(LOG_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps({"t": time.time(), **result}) + "\n")
    except OSError:
        pass


async def _send(send, status, body):
    data = json.dumps(body).encode()
    await send({"type": "http.response.start", "status": status,
                "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(data)).encode())]})
    await send({"type": "http.response.body", "body": data})


async def app(scope, receive, send):
    if scope["type"] == "lifespan":
        while True:
            msg = await receive()
            if msg["type"] == "lifespan.startup":
                get_scorer()
                await send({"type": "lifespan.startup.complete"})
            elif msg["type"] == "lifespan.shutdown":
                await send({"type": "lifespan.shutdown.complete"})
                return
    if scope["type"] != "http":
        return
    path, method = scope["path"], scope["method"]
    if path == "/health" and method == "GET":
        s = get_scorer()
        return await _send(send, 200, {"status": "ok", "model": s.name, "device": s.device})
    if path == "/score" and method == "POST":
        body = b""
        while True:
            msg = await receive()
            body += msg.get("body", b"")
            if len(body) > 16384:
                return await _send(send, 413, {"error": "request too large"})
            if not msg.get("more_body"):
                break
        try:
            req = json.loads(body or b"{}")
            if not isinstance(req, dict):
                raise BadRequest("body must be a JSON object")
            unknown = set(req) - {"fen", "ratings", "clock", "tc_base", "tc_inc"}
            if unknown:
                raise BadRequest(f"unknown fields: {sorted(unknown)}")
            result = await score_batched(req.get("fen"), req.get("ratings"), req.get("clock", 300.0),
                                         req.get("tc_base", 600), req.get("tc_inc", 0))
        except json.JSONDecodeError:
            return await _send(send, 400, {"error": "body is not valid JSON"})
        except BadRequest as e:
            return await _send(send, 422, {"error": str(e)})
        log_request(result)
        return await _send(send, 200, result)
    await _send(send, 404, {"error": "not found"})


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    print(json.dumps(Scorer().score(sys.argv[1], [int(a) for a in sys.argv[2:]] or None), indent=1))
