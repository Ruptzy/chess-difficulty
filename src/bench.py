"""Measure how fast the scoring service answers.

Usage: python bench.py            (writes bench.json next to the model)
"""
import json
import time

import chess
import numpy as np
import torch

import service
from common import OUT

FEN = "r1bq1rk1/pp2bppp/2n1pn2/3p4/2PP4/2N1PN2/PP2BPPP/R1BQ1RK1 w - - 0 9"


def bench(device, n=300, batch=2048):
    t0 = time.perf_counter()
    s = service.Scorer(device=device)
    load_s = time.perf_counter() - t0
    for _ in range(20):
        s.score(FEN)
    lat = []
    for _ in range(n):
        t = time.perf_counter()
        s.score(FEN)                      # validation + encoding + model, 5 ratings
        lat.append((time.perf_counter() - t) * 1000)
    d = service.records(chess.Board(FEN), [1500] * batch, 300.0, 600, 0)
    s.predict(d)
    reps = 5 if device == "cuda" else 1
    t = time.perf_counter()
    for _ in range(reps):
        s.predict(d)
    if device == "cuda":
        torch.cuda.synchronize()
    per_s = batch * reps / (time.perf_counter() - t)
    return {"device": device, "model_load_s": round(load_s, 2), "requests": n,
            "p50_ms": round(float(np.percentile(lat, 50)), 2), "p95_ms": round(float(np.percentile(lat, 95)), 2),
            "p99_ms": round(float(np.percentile(lat, 99)), 2), "batch_positions_per_s": int(per_s)}


if __name__ == "__main__":
    out = {"model": service.MODEL_NAME, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
           "cpu_threads": torch.get_num_threads(), "request": "one position scored for 5 ratings",
           "results": [bench(d) for d in (["cuda"] if torch.cuda.is_available() else []) + ["cpu"]]}
    json.dump(out, open(OUT / "bench.json", "w"), indent=1)
    print(json.dumps(out, indent=1))
