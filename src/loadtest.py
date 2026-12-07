"""Load test: start the web service and hit it with simultaneous clients.

Usage: python loadtest.py          (writes loadtest.json next to the model)
"""
import json
import os
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

import numpy as np

from common import OUT

PORT = 8765
URL = f"http://127.0.0.1:{PORT}"
FENS = ["r1bq1rk1/pp2bppp/2n1pn2/3p4/2PP4/2N1PN2/PP2BPPP/R1BQ1RK1 w - - 0 9",
        "r2q1rk1/ppp2ppp/2npbn2/2b1p3/2B1P3/2NPBN2/PPP2PPP/R2Q1RK1 w - - 6 8",
        "2r3k1/pp3ppp/4pn2/3p4/3P4/2P1PN2/P4PPP/2R3K1 b - - 0 20",
        "r1b2rk1/2q1bppp/p2ppn2/1p6/3NPP2/2N1B3/PPP1B1PP/R2Q1RK1 w - - 0 12"]


def post(i):
    body = json.dumps({"fen": FENS[i % len(FENS)]}).encode()
    req = urllib.request.Request(URL + "/score", data=body, headers={"content-type": "application/json"})
    t = time.perf_counter()
    with urllib.request.urlopen(req, timeout=30) as r:
        ok = r.status == 200 and "risk" in json.loads(r.read())
    return (time.perf_counter() - t) * 1000, ok


def run(clients, total):
    lat, errors, lock, counter = [], [0], threading.Lock(), iter(range(total))

    def worker():
        while True:
            with lock:
                i = next(counter, None)
            if i is None:
                return
            try:
                ms, ok = post(i)
            except Exception:
                ms, ok = None, False
            with lock:
                if ok:
                    lat.append(ms)
                else:
                    errors[0] += 1

    t0 = time.perf_counter()
    threads = [threading.Thread(target=worker) for _ in range(clients)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    secs = time.perf_counter() - t0
    return {"clients": clients, "requests": total, "errors": errors[0], "requests_per_s": round(len(lat) / secs, 1),
            "p50_ms": round(float(np.percentile(lat, 50)), 1), "p95_ms": round(float(np.percentile(lat, 95)), 1),
            "p99_ms": round(float(np.percentile(lat, 99)), 1)}


if __name__ == "__main__":
    env = dict(os.environ, DIFFICULTY_LOG=str(OUT / "loadtest_requests.jsonl"))
    server = subprocess.Popen([sys.executable, "-m", "uvicorn", "service:app", "--port", str(PORT), "--log-level", "warning"],
                              cwd=Path(__file__).parent, env=env)
    try:
        for _ in range(120):
            try:
                urllib.request.urlopen(URL + "/health", timeout=2)
                break
            except Exception:
                time.sleep(0.5)
        else:
            sys.exit("service did not start")
        run(4, 100)                                   # warm up
        out = {"service": "uvicorn, one worker process", "request": "one position scored for 5 ratings",
               "results": [run(c, 1000) for c in (1, 8, 32, 64)]}
    finally:
        server.terminate()
    json.dump(out, open(OUT / "loadtest.json", "w"), indent=1)
    print(json.dumps(out, indent=1))
