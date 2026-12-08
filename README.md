# How hard is this chess position for a human?

[![tests](https://github.com/Ruptzy/chess-difficulty/actions/workflows/tests.yml/badge.svg)](https://github.com/Ruptzy/chess-difficulty/actions/workflows/tests.yml)

**Deep Learning final project · Harold Gonzalez · New College · December 2026**

<p align="center"><a href="docs/Project_report.pdf"><img src="docs/figures/cover.jpg" alt="Report cover: A machine learning study of human error" width="420"></a><br><em>Cover of the <a href="docs/Project_report.pdf">project report</a>. The cover illustration is AI-generated artwork; every figure inside the report is produced by the code in this repository.</em></p>

A chess engine tells you the best move. It does not tell you how likely a person is to miss it. This project trains a supervised deep learning model that takes a chess position, the player's rating and their clock, and returns the probability that their next move is a serious mistake (a move that loses 10 or more points of win probability).

## The dataset was built from scratch

**No prepared dataset was used: nothing from Kaggle or any other ready-made collection.** Every position, label and picture was produced by the code in this repository, starting from raw game files.

| Step | What was done | Scale |
|---|---|---|
| 1. Stream the raw game files | `src/build_lichess.py` reads the monthly files of the [Lichess open database](https://database.lichess.org) (CC0) over the network and decompresses them on the fly | 4.8 million games read (October and November 2026) |
| 2. Select games | Keep games with Stockfish evaluations, no bullet, no bots, and balance six rating bands | 93,999 games kept |
| 3. Build positions and labels | Replay every game; store board, ratings and clock; compute the mistake label | 4,428,572 positions, 13.8% mistakes |
| 4. Label grandmaster games | `src/label_pro.py` runs Stockfish on every position of 12,061 over-the-board grandmaster games, which come with no evaluations | 924,815 positions, about 2 hours of engine time |
| 5. Draw the image dataset | `src/train_pixels.py` draws every position as a 128 × 128 picture | 4.4 million pictures |

A third month (September 2026) was collected the same way as a hold-out that was never used for training or tuning.

The data itself is not in this repository; the commands below rebuild it. The grandmaster games come from the ChessBase Mega Database 2027, which is licensed, so they are not included and must not be redistributed.

## Results

| Model | Input | Test ROC AUC |
|---|---|---|
| Logistic regression | 29 hand-built features | 0.645 |
| Random forest | 29 hand-built features | 0.695 |
| Gradient-boosted trees (benchmark) | 29 hand-built features | 0.704 |
| CNN, trained from scratch | Position as 17 planes of 8 × 8 | 0.742 |
| CNN, trained from scratch | 128 × 128 picture of the board | 0.745 |
| **Maia-2, fine-tuned (transfer learning)** | Position as planes | **0.774** |

All models are scored on the same 447,337 test positions, from games none of them saw.

- In the tenth of positions the best model rates riskiest, players go wrong 40% of the time. In the safest tenth, 0.4%.
- Trained only on online games, it scores 0.787 on 12,061 grandmaster games it never saw.
- The gain comes from transfer learning. A CNN eight times larger scored the same as a small one.

![ROC curves on the test set](docs/figures/roc_curves.svg)

## Where to look

| Read this | For |
|---|---|
| [`docs/Project_report.pdf`](docs/Project_report.pdf) | The full written report |
| [`presentation/Chess_Difficulty_Presentation.pdf`](presentation/Chess_Difficulty_Presentation.pdf) | The 15-slide presentation (also as `.pptx`, with speaker notes) |
| [`project_notebook.ipynb`](project_notebook.ipynb) | The code with its saved results and figures in one file |
| [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md) | Intended use, performance, speed, monitoring and limits |
| [`docs/Prior_work_and_novelty.md`](docs/Prior_work_and_novelty.md) | The literature search and what this project adds |

## How the project meets each requirement

| Requirement | Where it is covered | Code |
|---|---|---|
| **1a. Dataset, domain, real-world problem** | Report sections 1 and 2; slides 2 and 3 | `src/build_lichess.py`, `src/label_pro.py` |
| **1b. Preprocessing** (missing values, normalisation, encoding, image sizing, augmentation) | Report section 3 | `src/dataset.py`, `src/train_pixels.py` |
| **1c. Exploratory analysis** (distributions, imbalance, feature importance, sample images) | Report section 4; slide 4 | `src/eda.py`, `src/feature_importance.py` |
| **2. Literature review** (approaches used, most successful architectures, 7 sources, what is different) | Report section 5 and references; slide 5 | |
| **3. Traditional benchmark**, evaluated and compared with the deep models | Report sections 6 and 9; slides 6 and 9 | `src/baseline.py`, `src/extra_baselines.py` |
| **4a. Architecture choice and justification** | Report section 7; slide 7 | `src/model.py`, `src/train_pixels.py`, `src/maia_transfer.py` |
| **4b. Training, validation and test split** | Report sections 2 and 8 | `src/dataset.py` (`split_by_game`) |
| **4c. Loss, metrics, optimizer, learning rate, batch size, epochs, regularisation, tuning** | Report section 8; slide 8 | `src/model.py`, `src/train_cnn.py` |
| **4d. Benchmark vs deep learning; is the complexity justified?** | Report section 9; slide 9 | `src/analyze.py`, `src/ci.py` |
| **5. Presentation**, 15 slides in the suggested order | `presentation/` | |
| **Bonus: effort in obtaining the data** (built from raw game files, self-labelled grandmaster games, generated image dataset) | Report section 2; "The dataset was built from scratch" above | `src/build_lichess.py`, `src/label_pro.py`, `src/train_pixels.py` |

Beyond the requirements: error analysis and an input ablation (report section 10), a test on grandmaster games (section 11), and a tested scoring service with load tests and monitoring (section 12).

## Repository layout

```
docs/            Written report, model card, literature notes, figures
presentation/    Slides (PDF and PowerPoint) and the spoken script
src/             All code (see below)
tests/           39 automated tests
project_notebook.ipynb
requirements.txt
```

| File in `src/` | What it does |
|---|---|
| `build_lichess.py` | Streams a Lichess monthly game file, keeps evaluated games, balances rating bands |
| `label_pro.py` | Labels grandmaster games with Stockfish |
| `dataset.py`, `common.py` | Filters, label, board encoding, features, normalisation, split by game |
| `eda.py`, `feature_importance.py` | Exploratory charts; permutation importance of the hand-built features |
| `baseline.py`, `extra_baselines.py`, `seeds_gb.py` | Logistic regression, boosted trees, random forest, player-information-only ablation |
| `model.py`, `train_cnn.py` | Residual CNN, training loop, tuning grid |
| `train_pixels.py` | Image model: draws every position as a picture and trains a CNN on the pixels |
| `maia_transfer.py`, `pro_finetune.py` | Fine-tuning the pretrained Maia-2 network; adapting it to grandmaster games |
| `analyze.py`, `demo.py`, `ci.py`, `leakage_check.py` | Test-set comparison, error analysis, rating sweep, grandmaster test, bootstrap confidence intervals, repeated-position check |
| `infer.py`, `viz.py` | Score any position for several ratings; draw boards |
| `service.py`, `bench.py`, `loadtest.py`, `monitor.py` | Scoring service, speed and load tests, health check on new data |
| `collect.py`, `report_figures.py`, `make_notebook.py`, `make_script.py`, `make_pdfs.py` | Gather results; build the figures, notebook, script and PDFs |

## Data location

Data, model weights and results are written to `E:\chess-difficulty`. Set the environment variable `CHESS_DIFFICULTY_HOME` to use another folder.

## Reproduce

```
pip install -r requirements.txt

# 1. data
python src/build_lichess.py <2026-11 file url> 55 5000 lichess
python src/build_lichess.py <2026-10 file url> 75 12000 lichessB
python src/build_lichess.py <2026-09 file url> 45 12000 lichessC     # hold-out month
python src/label_pro.py cb 100000 14 <PGN exported from ChessBase>   # grandmaster test set

# 2. exploratory analysis and benchmark
python src/eda.py lichess_all
python src/baseline.py lichess_all
python src/extra_baselines.py lichess_all
python src/feature_importance.py

# 3. deep learning models
python src/train_cnn.py tune
python src/train_cnn.py final data=lichess_all filters=128 blocks=8 lr=0.003 epochs=10
python src/train_pixels.py epochs=8
python src/maia_transfer.py data=lichess_all epochs=3

# 4. evaluation
python src/analyze.py lichess_all maia
python src/demo.py lichess_all maia
python src/ci.py lichess_all
python src/leakage_check.py                                                    # test positions also seen in training
python src/maia_transfer.py data=lichess_all subset=100000 name=maia_s100000   # data scaling (also 300000, 1000000)
python src/maia_transfer.py data=lichess_all ablate=board name=maia_boardonly  # input ablation
python src/maia_transfer.py data=lichess_all eval=1 name=maia_eval             # engine evaluation as an input
python src/seeds_gb.py                                                         # player-information-only benchmark
python src/pro_finetune.py                                                     # adapt to grandmaster games

# 5. service, tests, documents
python -m pytest
python src/bench.py
python src/loadtest.py
python src/monitor.py lichessC
python src/monitor.py cb otb=1
python src/collect.py
python src/report_figures.py
python src/make_notebook.py
python src/make_pdfs.py
```

Tested with Python 3.14 on Windows 11 with one NVIDIA RTX 5070.

## Sources and licences

- Lichess open database, CC0
- ChessBase Mega Database 2027, licensed (not included)
- Stockfish, GPLv3, used as a labelling tool
- Maia-2 pretrained weights, CSSLab, MIT licence (Tang et al., NeurIPS 2024)

Full references are at the end of the report.
