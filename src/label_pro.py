"""Label professional games with Stockfish.

Reads PGN (.pgn or .pgn.zst) files, keeps games where both players are rated
>= MIN_ELO, evaluates every position with a fixed node budget, and writes the
same per-position records as the Lichess builder. Resumable.

Usage: python label_pro.py <prefix> <nodes> <workers> <file1> [file2 ...]
"""
import io
import json
import re
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import chess
import chess.engine
import chess.pgn
import zstandard

from common import DATA, ENGINE_DIR, MATE_CP, MIN_PLY, ShardWriter, encode_board, win_pct

MIN_ELO = 2500
MAX_PLY = 160
ENGINE = str(next(ENGINE_DIR.rglob("stockfish*.exe")))
RE_W = re.compile(r'\[WhiteElo "(\d+)"\]')
RE_B = re.compile(r'\[BlackElo "(\d+)"\]')
RE_TC = re.compile(r'\[TimeControl "(\d+)(?:\+(\d+))?')

_engine = None
_nodes = 100000


def init(nodes):
    global _engine, _nodes
    _nodes = nodes
    _engine = chess.engine.SimpleEngine.popen_uci(ENGINE)
    _engine.configure({"Threads": 1, "Hash": 32})


def label_game(args):
    text, welo, belo, base, inc = args
    try:
        game = chess.pgn.read_game(io.StringIO(text))
        nodes = list(game.mainline())[:MAX_PLY]
        if len(nodes) < 30 or game.headers.get("Variant", "Standard") not in ("Standard", "standard"):
            return None
        board = game.board()
        if board.fen() != chess.STARTING_FEN:
            return None
        rows = []
        clks = []
        prev_cp = None
        for ply, node in enumerate(nodes):
            if ply >= MIN_PLY - 1:
                if prev_cp is None:
                    info = _engine.analyse(board, chess.engine.Limit(nodes=_nodes), game=game)
                    prev_cp = info["score"].white().score(mate_score=MATE_CP)
                before = board.copy(stack=False)
                board.push(node.move)
                if board.is_game_over():
                    out = board.outcome()
                    cp_after = 0 if out.winner is None else (MATE_CP if out.winner else -MATE_CP)
                else:
                    info = _engine.analyse(board, chess.engine.Limit(nodes=_nodes), game=game)
                    cp_after = info["score"].white().score(mate_score=MATE_CP)
                if ply >= MIN_PLY:
                    sign = 1 if before.turn == chess.WHITE else -1
                    cp_b = max(-MATE_CP, min(MATE_CP, sign * prev_cp))
                    cp_a = max(-MATE_CP, min(MATE_CP, sign * cp_after))
                    bbs, castle, ep = encode_board(before)
                    prev_clk = clks[-2] if len(clks) >= 2 and clks[-2] is not None else float("nan")
                    rows.append(dict(
                        bb=bbs, castle=castle, ep=ep,
                        elo_self=welo if before.turn == chess.WHITE else belo,
                        elo_opp=belo if before.turn == chess.WHITE else welo,
                        clock=prev_clk, tc_base=base, tc_inc=inc, ply=ply,
                        cp_before=cp_b, cp_after=cp_a,
                        wp_drop=win_pct(cp_b) - win_pct(cp_a),
                        n_legal=min(255, before.legal_moves.count()),
                        in_check=int(before.is_check()),
                        mv_from=node.move.from_square, mv_to=node.move.to_square,
                    ))
                prev_cp = cp_after
            else:
                board.push(node.move)
            clks.append(node.clock())
        h = game.headers
        meta = (h.get("White", "").replace(",", " "), h.get("Black", "").replace(",", " "),
                h.get("Event", "").replace(",", " "), h.get("Date", ""), h.get("Result", ""), len(nodes))
        return rows, meta, welo, belo
    except Exception as e:  # one bad game must not stop the run
        return None


def games_from(files, skip):
    seen = 0
    for f in files:
        f = Path(f)
        if f.suffix == ".zst":
            raw = zstandard.ZstdDecompressor(max_window_size=2 ** 31).stream_reader(open(f, "rb"))
            stream = io.TextIOWrapper(raw, encoding="utf-8", errors="replace")
        else:
            stream = open(f, encoding="utf-8", errors="replace")
        lines = []
        in_moves = False
        for line in stream:
            if line.startswith("[Event ") and lines and in_moves:
                text = "".join(lines)
                lines, in_moves = [], False
                item = check(text)
                if item:
                    seen += 1
                    if seen > skip:
                        yield item
            if line.strip() and not line.startswith("["):
                in_moves = True
            lines.append(line)
        item = check("".join(lines))
        if item:
            seen += 1
            if seen > skip:
                yield item


def check(text):
    mw, mb = RE_W.search(text), RE_B.search(text)
    if not (mw and mb):
        return None
    welo, belo = int(mw.group(1)), int(mb.group(1))
    if min(welo, belo) < MIN_ELO or max(welo, belo) > 2900:
        return None
    mt = RE_TC.search(text)
    base = int(mt.group(1)) if mt else 0
    inc = int(mt.group(2)) if mt and mt.group(2) else 0
    return text, welo, belo, base, inc


if __name__ == "__main__":
    prefix, nodes, workers = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    files = sys.argv[4:]
    folder = DATA / prefix
    folder.mkdir(parents=True, exist_ok=True)
    prog_file = folder / "progress.json"
    prog = json.load(open(prog_file)) if prog_file.exists() else {"submitted": 0, "kept": 0, "positions": 0}
    writer = ShardWriter(folder, prefix)
    games_csv = open(folder / "games.csv", "a", encoding="utf-8")
    t0 = time.time()
    session_pos = 0
    with Pool(workers, initializer=init, initargs=(nodes,)) as pool:
        for res in pool.imap(label_game, games_from(files, prog["submitted"]), chunksize=1):
            prog["submitted"] += 1
            if res:
                rows, meta, welo, belo = res
                for r in rows:
                    writer.add(game=prog["kept"], **r)
                games_csv.write(f'{prog["kept"]},{welo},{belo},' + ",".join(map(str, meta)) + "\n")
                prog["kept"] += 1
                prog["positions"] += len(rows)
                session_pos += len(rows)
            if prog["submitted"] % 100 == 0:
                writer.flush()
                games_csv.flush()
                prog["pos_per_sec"] = session_pos / (time.time() - t0)
                json.dump(prog, open(prog_file, "w"))
                print(prog, flush=True)
    writer.flush()
    json.dump(prog, open(prog_file, "w"))
    print("DONE", prog, flush=True)
