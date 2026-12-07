# Model card: chess mistake-risk model

Version 1.0 · December 3, 2026 · Harold Gonzalez

## What it does
Given a chess position, the rating of the player to move and their clock, it returns the probability that the next move is a serious mistake (a move that loses 10 or more points of win probability).

## Intended use
- Picking practice positions matched to a player's level.
- Coaching reports that separate careless errors from hard positions.
- A human-difficulty meter beside an engine evaluation.

## Possible later use (untested)
- Fair-play screening: flagging games for human review when a player avoids mistakes in positions where their rating says they should struggle. This would need labelled cheating games, per-player baselines, a measured false-positive rate and a human making the final call.

## Not intended for
- Cheat detection on its own, or any automatic decision about an individual player. The model predicts average behaviour at a rating, not what one person will do, and it has never been tested on cheating games.
- Bullet games, positions with under 30 seconds on the clock, or the first five moves. These were excluded from training.
- Time controls under 1 minute or over 3 hours. The service rejects them.

## Model
The pretrained Maia-2 "rapid" network (Tang et al., NeurIPS 2024, MIT licence) with a new two-layer mistake head, fine-tuned end to end for 3 epochs. 23.6 million parameters. Inputs: 17 board planes of 8 × 8 and 29 side features (ratings, clock, time control, move number, material, legal moves, check, castling).

## Training data
3,530,522 positions from Lichess rated games, October and November 2026, with rating bands balanced. Validation and test are separate games (80 / 10 / 10 split by game). 13.8% of positions are mistakes.

## Performance

| Test set | Positions | ROC AUC | Notes |
|---|---|---|---|
| Held-out games, same months | 447,337 | 0.774 | 95% interval 0.772 to 0.777 |
| Different month (September 2026) | 2,274,568 | 0.771 | Never used for training or tuning |
| Grandmaster over-the-board games | 908,906 | 0.787 | Ranks well; probabilities too high (see limits) |

Benchmarks on the same test set: boosted trees 0.704, CNN on the position 0.742, CNN on board pictures 0.745. Predicted probabilities match observed rates on Lichess data.

## How the score grows with data

| Training positions | Test ROC AUC | Training time |
|---|---|---|
| 100,000 | 0.733 | 2 minutes |
| 300,000 | 0.754 | 3 minutes |
| 1,000,000 | 0.765 | 8 minutes |
| 3,530,522 | 0.774 | 15 minutes |

Each tripling of the data adds about 0.01 to 0.02, and the curve has not flattened. With 100,000 positions the fine-tuned model already beats boosted trees trained on all the data.

## Speed
Measured with `src/bench.py`: one position scored for five ratings, 300 requests, including validation and encoding.

| Hardware | Median | 95th percentile | Batch throughput |
|---|---|---|---|
| NVIDIA RTX 5070 | 8.3 ms | 10.5 ms | 30,700 positions per second |
| CPU, 8 threads | 18.8 ms | 23.6 ms | 650 positions per second |

The model loads in about 5 seconds on the graphics card.

**Load test** (`src/loadtest.py`): the web service on one worker process, 1,000 requests per row over HTTP on the same machine.

| Simultaneous clients | Requests per second | Median | 95th percentile | Errors |
|---|---|---|---|---|
| 1 | 58 | 12 ms | 33 ms | 0 |
| 8 | 281 | 27 ms | 42 ms | 0 |
| 32 | 624 | 50 ms | 61 ms | 0 |
| 64 | 619 | 102 ms | 114 ms | 0 |

Requests that arrive while the model is busy are scored together in one pass. Before that was added the service topped out at 98 requests per second, and the 95th percentile at 32 clients was 344 ms. The ceiling is about 620 requests per second on this desktop; client and server shared the machine, so a real deployment will differ.

## Monitoring
`src/monitor.py` checks a new batch of labelled games against three limits and exits with an error if any is broken: ROC AUC no more than 0.02 below the reference, mean predicted risk within 2 points of the observed rate, and score drift (population stability index) under 0.2.

| Batch | ROC AUC | Predicted / observed | Drift | Result |
|---|---|---|---|---|
| September 2026 Lichess (300,000 sampled) | 0.771 | 13.3% / 13.7% | 0.004 | OK |
| Grandmaster games (300,000 sampled) | 0.791 | 4.9% / 1.9% | 1.12 | ALERT: calibration, drift |

The grandmaster alert is the known limitation below, caught automatically.

## Limits
- Human error is partly random. Expect a ceiling well below perfect.
- On grandmaster games the model predicts mistakes about 2.5 times too often. Fine-tuning on grandmaster games fixes this (tested: AUC 0.785 to 0.807, mean prediction 1.7% against a true 1.9%).
- Over-the-board games need `dataset.adapt_otb` first, because they carry no clock. Without it the inputs are outside the trained range.
- Weakest for strong players after the opening (AUC about 0.72).
- Labels come from engine evaluations already attached to Lichess games, which are noisy near the 10-point threshold.
- Not yet tested with real users. Whether practising on flagged positions improves players is unknown.

## Reproduce and run
```
pip install -r requirements.txt
python -m pytest                                   # 39 tests
cd src
python service.py "<FEN>" 1000 1800 2600           # score once
python -m uvicorn service:app --port 8000          # web service: POST /score, GET /health
python bench.py                                    # speed
python loadtest.py                                 # simultaneous clients
python monitor.py lichessC                         # health check on a new month
```
