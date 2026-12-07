"""Stream a Lichess monthly dump, keep games that carry engine evaluations,
balance them across rating bands, and write per-position records.

Usage: python build_lichess.py <url> [minutes] [cap_per_band]
"""
import io
import json
import re
import sys
import time

import chess
import chess.pgn
import requests
import zstandard

from common import DATA, MATE_CP, MIN_PLY, ShardWriter, encode_board, win_pct

URL = sys.argv[1]
MINUTES = float(sys.argv[2]) if len(sys.argv) > 2 else 50
CAP = int(sys.argv[3]) if len(sys.argv) > 3 else 5000
PREFIX = sys.argv[4] if len(sys.argv) > 4 else "lichess"
EDGES = [0, 1200, 1500, 1800, 2100, 2400, 9999]
NB = len(EDGES) - 1

RE_W = re.compile(rb'\[WhiteElo "(\d+)"\]')
RE_B = re.compile(rb'\[BlackElo "(\d+)"\]')
RE_TC = re.compile(rb'\[TimeControl "(\d+)\+(\d+)"\]')

folder = DATA / PREFIX
folder.mkdir(parents=True, exist_ok=True)
writer = ShardWriter(folder, PREFIX)
games_csv = open(folder / "games.csv", "a", encoding="utf-8")
counts = [0] * NB
scanned = 0
game_idx = 0
t0 = time.time()


def band_of(elo):
    for i in range(NB):
        if EDGES[i] <= elo < EDGES[i + 1]:
            return i
    return NB - 1


def process(raw: bytes, welo, belo, base, inc):
    global game_idx
    game = chess.pgn.read_game(io.StringIO(raw.decode("utf-8", "replace")))
    if game is None:
        return False
    board = game.board()
    cps, clks = [], []
    nodes = list(game.mainline())
    if len(nodes) < 30:
        return False
    n_rows = 0
    for ply, node in enumerate(nodes):
        ev = node.eval()
        cp_white_after = ev.white().score(mate_score=MATE_CP) if ev is not None else None
        clk = node.clock()
        if ply >= MIN_PLY and cp_white_after is not None and cps and cps[-1] is not None:
            sign = 1 if board.turn == chess.WHITE else -1
            cp_b = max(-MATE_CP, min(MATE_CP, sign * cps[-1]))
            cp_a = max(-MATE_CP, min(MATE_CP, sign * cp_white_after))
            bbs, castle, ep = encode_board(board)
            prev_clk = clks[-2] if len(clks) >= 2 and clks[-2] is not None else float("nan")
            writer.add(
                bb=bbs, castle=castle, ep=ep,
                elo_self=welo if board.turn == chess.WHITE else belo,
                elo_opp=belo if board.turn == chess.WHITE else welo,
                clock=prev_clk, tc_base=base, tc_inc=inc, ply=ply,
                cp_before=cp_b, cp_after=cp_a,
                wp_drop=win_pct(cp_b) - win_pct(cp_a), game=game_idx,
                n_legal=min(255, board.legal_moves.count()),
                in_check=int(board.is_check()),
                mv_from=node.move.from_square, mv_to=node.move.to_square,
            )
            n_rows += 1
        cps.append(cp_white_after)
        clks.append(clk)
        board.push(node.move)
    if n_rows == 0:
        return False
    h = game.headers
    games_csv.write(f'{game_idx},{h.get("Site","")},{welo},{belo},{base},{inc},{h.get("Result","")},{len(nodes)}\n')
    game_idx += 1
    return True


def handle(g: bytes):
    global scanned
    scanned += 1
    if b"%eval" not in g or b'"BOT"' in g:
        return
    mw, mb, mt = RE_W.search(g), RE_B.search(g), RE_TC.search(g)
    if not (mw and mb and mt):
        return
    welo, belo = int(mw.group(1)), int(mb.group(1))
    base, inc = int(mt.group(1)), int(mt.group(2))
    if base + 40 * inc < 180:      # drop bullet and faster
        return
    b = band_of((welo + belo) // 2)
    if counts[b] >= CAP:
        return
    if process(g, welo, belo, base, inc):
        counts[b] += 1
        if sum(counts) % 1000 == 0:
            writer.flush()
            games_csv.flush()


def progress(done=False):
    json.dump({"scanned": scanned, "counts": counts, "minutes": (time.time() - t0) / 60,
               "done": done}, open(folder / "progress.json", "w"))


try:
    resp = requests.get(URL, stream=True, timeout=60)
    resp.raise_for_status()
    reader = zstandard.ZstdDecompressor(max_window_size=2 ** 31).stream_reader(resp.raw)
    buf = b""
    last = time.time()
    SEP = b"\n\n[Event "
    while True:
        chunk = reader.read(1 << 24)
        if not chunk:
            break
        buf += chunk
        parts = buf.split(SEP)
        buf = parts.pop()
        for i, p in enumerate(parts):
            handle(p if p.startswith(b"[Event ") else b"[Event " + p)
        buf = b"[Event " + buf if not buf.startswith(b"[Event ") else buf
        if time.time() - last > 20:
            last = time.time()
            progress()
            print(scanned, counts, f"{(time.time()-t0)/60:.1f}m", flush=True)
        if min(counts) >= CAP or time.time() - t0 > MINUTES * 60:
            break
except Exception as e:  # keep whatever was collected
    print("stream ended with error:", repr(e), flush=True)

writer.flush()
games_csv.close()
progress(done=True)
print("DONE", scanned, counts, flush=True)
