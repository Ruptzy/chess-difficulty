# How hard is this chess position for a human?

**Predicting human mistakes in chess with deep learning**

Harold Gonzalez · New College · Deep Learning final project · December 2026

## Abstract

Chess engines report the best move in a position, but not how likely a person is to miss it. This project builds a supervised model that takes a chess position, the rating of the player to move and their clock, and returns the probability that the next move is a serious mistake. The dataset was built from scratch: 4.8 million raw Lichess games were read, 93,999 selected, and 4.4 million positions labelled. Three traditional models on hand-built features set the benchmark at a test ROC AUC of 0.704. Three deep models were then compared on the same test set: a residual CNN on the encoded position (0.742), a CNN on pictures of the board (0.745), and the pretrained Maia-2 network fine-tuned for this task (0.774). Transfer learning gives 35% more signal above chance than the benchmark, and its lead is well outside the confidence interval. The model's riskiest tenth of positions carries 90 times the mistake rate of its safest, its probabilities track the observed rates closely, and it reaches 0.787 on grandmaster games it never trained on. The main finding is that prior knowledge and data matter far more than network size.

## Contents

1. Introduction
2. Dataset: built from raw sources
3. Preprocessing
4. Exploratory analysis
5. Related work and what is new
6. Traditional benchmark
7. Deep learning models
8. Training and tuning
9. Results
10. Error analysis
11. Generalisation
12. From model to service
13. Limitations and future work
14. Conclusion

## 1. Introduction

**The problem.** Every chess site shows an engine evaluation, and it is the same number for a beginner and a grandmaster. Difficulty, however, is personal: a position a grandmaster handles easily can be very hard for a club player. No widely used tool reports how hard a position is for a given person.

**The task.** This is supervised binary classification. The input is a position, the rating of the player to move, and their remaining clock time. The label is 1 if the move actually played was a mistake, defined as a move after which the player's win probability is at least 10 percentage points lower than before. This is the definition used by McIlroy-Young et al. [1].

**Why it matters.** A reliable difficulty score has three direct uses: a training product that picks practice positions matched to the player's level, a coaching report that separates careless errors from truly hard positions, and a broadcast meter that shows viewers how hard a position is for a human, not for an engine.

**Approach.** Figure 1 shows the whole method. One dataset and one split feed four kinds of model, and all of them are scored on the same test positions with the same metrics, so that differences come from the model alone.

![Overview of the method](figures/pipeline.svg)

*Figure 1. Overview of the method. The traditional benchmark and the three deep models share one dataset, one split and one test set.*

**Contributions.**

1. A dataset of 4.4 million labelled positions built from raw game files, with a hold-out month and a self-labelled grandmaster test set.
2. A like-for-like comparison of hand-built features, two CNNs trained from scratch (one on the encoded position, one on pictures) and transfer learning.
3. Evidence that transfer learning, not network size, is what improves the result, with confidence intervals, repeat runs and a data-scaling curve.
4. A tested scoring service built around the best model.

## 2. Dataset: built from raw sources

**No prepared dataset was used: nothing from Kaggle or any other ready-made collection.** Every position, label and picture in this project was produced by code in this repository, starting from raw game files, in five steps.

*Table 1. How the data was obtained.*

| Step | What was done | Scale |
|---|---|---|
| **1. Stream the raw game files** | The monthly files on database.lichess.org are compressed text files holding every rated game played that month. `src/build_lichess.py` reads one over the network and decompresses it on the fly, without ever storing it in full. | 4.8 million games read for October and November 2026, in about 55 minutes |
| **2. Select games** | Keep a game only if it already carries Stockfish evaluations, has a standard time control, is not a bullet game, has no bot and lasts at least 15 moves per side. Cap each of six rating bands at 17,000 games so that no band dominates. | 93,999 games kept, about 1 in 50 |
| **3. Build positions and labels** | Replay each game move by move. For every position, store the board, both ratings, the clock and the time control, and compute the label from the evaluations before and after the move. | 5.7 million raw positions, 4.4 million after filtering |
| **4. Label grandmaster games myself** | Over-the-board grandmaster games come with no evaluations. `src/label_pro.py` ran Stockfish on every position, 100,000 nodes each, on 14 processor threads. | 12,061 games, 924,815 positions labelled (908,906 after filtering), about 2 hours of engine time |
| **5. Draw the image dataset** | `src/train_pixels.py` draws every position as a 128 × 128 colour picture of the board. | 4.4 million pictures, drawn on the graphics card |

Collecting the data this way is what made the project possible: I did not find a public dataset that combines positions, both players' ratings, clocks and a mistake label, let alone board pictures or labelled grandmaster games.

**Balance across skill.** Left alone, the data would be dominated by average players. Five of the six rating bands reached the cap of 17,000 games. Players rated 2400 and above are rare, and that band reached 9,450 games, so it is smaller than the others but far larger than its natural share.

**The resulting datasets.**

*Table 2. Datasets used in the project.*

| Dataset | Games | Positions | Mistake rate | Used for |
|---|---|---|---|---|
| Lichess, October and November 2026: training | 74,910 | 3,530,522 | 13.8% | Fitting the models |
| Lichess, same months: validation | 9,522 | 450,713 | 13.7% | Early stopping and tuning |
| Lichess, same months: test | 9,567 | 447,337 | 14.0% | All reported results |
| Lichess, September 2026 | 48,000 | 2,274,568 | 13.6% | Hold-out month, never used for training or tuning |
| Grandmaster over-the-board games, 2022 to 2026 | 12,061 | 908,906 | 1.9% | Test on a different population |

**Split by game.** The 80 / 10 / 10 split is made by whole game, not by position. Consecutive positions from one game are nearly identical, so splitting by position would leak the test set into training and inflate the score.

## 3. Preprocessing

The filters, label, encoding, normalisation and split are in `src/build_lichess.py` and `src/dataset.py`. Mirroring is in `src/model.py`, and image drawing and image augmentation are in `src/train_pixels.py`.

*Table 3. Preprocessing steps and the reason for each.*

| Step | What was done | Why |
|---|---|---|
| **Missing values** | Games without engine evaluations are dropped at the source, and a position is skipped if the evaluation before or after the move is missing. A missing clock is replaced by a neutral value and marked with a `clock_missing` flag. In the Lichess data no clock is missing; the flag exists for over-the-board games, which record none. | The label cannot be computed without both evaluations. The flag lets the model know a value was filled in. |
| **Filtering** | Removed: the first five moves by each player, positions with under 30 seconds on the clock, positions that are already lost (win probability under 10%), and positions where a forced mate is already on the board. This takes 5,698,144 raw positions down to 4,428,572. | Opening moves are memorised theory, time scrambles are noise, and a "mistake" in a decided position means nothing. The first two follow the Maia paper [1]. |
| **Label** | Engine evaluations are converted to win probability with the formula Lichess publishes. The label is 1 if the move lowers the mover's win probability by 10 points or more. | Same definition as [1], so results are comparable. |
| **Encoding** | Each board becomes 17 binary planes of 8 × 8: twelve for the piece types of each side, four for castling rights, one for en passant. The board is flipped so the player to move is always at the bottom. | A grid input lets a convolutional network find a pattern wherever it occurs. Flipping halves what the network has to learn. |
| **Normalisation** | Ratings are centred at 1800 and divided by 400. Clock and time control are log-transformed. All 29 side features are then standardised to zero mean and unit variance, using the mean and standard deviation of the **training set only**. Pixel values are centred and scaled to a similar range. | Networks train poorly on inputs of very different sizes. Fitting on the training set alone keeps test information out. |
| **Image sizing** | For the image model every position is drawn as a 128 × 128 RGB picture, 16 pixels per square. | Large enough that the pieces are distinct, small enough to train on 4.4 million pictures, and it reduces cleanly to an 8 × 8 grid. |
| **Augmentation** | Images: one of four board colour schemes, brightness ±10% and pixel noise, on training pictures only. Encoded boards: left-right mirroring, applied only when nobody can castle. | Stops the image model relying on exact pixel values. Mirroring a position with castling rights would create an illegal position. |
| **Class imbalance** | No resampling and no class weights. Rating bands are balanced when the games are collected. | Resampling would distort the predicted probabilities, which need to stay meaningful. The imbalance is handled by the choice of metric. |
| **Split** | 80 / 10 / 10 into training, validation and test, by whole game. | Prevents leakage between near-identical positions (section 2). |

## 4. Exploratory analysis

**Class imbalance.** 13.8% of positions are mistakes and 86.2% are not. A model that always answered "no mistake" would be 86% accurate and useless, so accuracy is the wrong metric. ROC AUC is used as the main metric, with average precision and log loss alongside.

**Distribution across skill.** Table 4 shows how the positions and the label are spread over the six rating bands.

*Table 4. Positions and mistake rate by rating band of the player to move.*

| Rating band | Under 1200 | 1200–1499 | 1500–1799 | 1800–2099 | 2100–2399 | 2400 and up |
|---|---|---|---|---|---|---|
| Positions | 634,841 | 709,970 | 807,900 | 879,056 | 895,396 | 501,409 |
| Share of all positions | 14% | 16% | 18% | 20% | 20% | 11% |
| Mistake rate | 20.5% | 17.0% | 14.7% | 12.5% | 10.1% | 8.2% |

Every band is well represented, and the top band is the smallest. The mistake rate falls steadily with skill, from 21% to 8%.

**Distribution across the game.** Figure 2 shows the mistake rate against the two strongest plain predictors.

![Mistake rate by player rating and by move number](figures/eda_overview.svg)

*Figure 2. Share of moves that are mistakes, by player rating (left) and by move number (right).*

Mistakes peak in the middle of the game, at moves 15 to 19, and are lowest in the opening and the late endgame. Figure 3 combines the two views.

![Mistake rate by rating and move number](figures/mistake_rate_heatmap.svg)

*Figure 3. Share of moves that are mistakes, by rating band (rows) and move number (columns).*

The worst cell is players under 1200 at moves 10 to 14, at 23%. The best is players rated 2400 and up at moves 6 to 9, at 2%. One expectation did not hold: once positions with under 30 seconds are removed, the remaining clock time barely changes the mistake rate.

**Feature importance.** To see which hand-built features carry signal, one group of features at a time was shuffled in the test set, and the fall in the boosted-tree benchmark's ROC AUC was measured (`src/feature_importance.py`).

![Permutation importance of the hand-built features](figures/feature_importance.svg)

*Figure 4. Drop in test ROC AUC when a feature group is shuffled. Larger means the model relies on it more.*

Material on the board matters most (a drop of 0.123), then the player's rating (0.063) and the move number (0.062). The clock (0.010) and whether the player is in check (0.001) matter least.

**Sample inputs.** Figure 5 shows examples of the pictures the image model is trained on, for both classes. Nothing visible to the eye separates the two rows, which is what makes the task hard.

![Example board pictures](figures/board_images.png)

*Figure 5. Sample inputs to the image model. Top row: positions where the player then made a mistake. Bottom row: positions where they did not.*

**What the analysis decided.**

- Rating must be a model input, because the same position is not equally hard for everyone.
- ROC AUC is the main metric, and the data is not resampled, so that predicted probabilities stay meaningful.
- The most important feature group is the one that describes the position. That is the first hint that a model able to see the whole board should do better than one given summary counts.

## 5. Related work and what is new

*Table 5. Sources and what this project takes from each.*

| Source | What this project takes from it |
|---|---|
| [1] McIlroy-Young et al., Maia, KDD 2020 | The task and the 10-point mistake label. Their blunder test: residual CNN 71.7% accuracy, random forest 63.0%, on a balanced test set. |
| [2] Tang et al., Maia-2, NeurIPS 2024 | Pretrained weights for transfer learning. |
| [3] Silver et al., AlphaZero, Science 2018 | Board as a stack of 8 × 8 planes, residual convolutional tower. |
| [4] David et al., DeepChess, ICANN 2016 | Learned rather than hand-built features. |
| [5] Oshri and Khandwala, 2015 | Convolutional networks on piece planes. |
| [6] Rokach and Shapira, 2026 | The closest recent result on the same label (AUC 0.801 with a per-player profile). |
| [7] Björkqvist, FedCSIS 2025 | Evidence that Maia-2 can be fine-tuned for a different target (puzzle difficulty). |
| [8] Anderson et al., KDD 2016 | Early study of human error in chess against perfect play, using skill, time and position difficulty. |
| [9] Ruoss et al., 2024 | A large transformer that plays strong chess without search: the main alternative to convolutional towers. |

**Which approaches have been used.** Before deep learning, human error in chess was studied with hand-built features of skill, time and position [8]. Early deep learning work fed convolutional networks the board as a stack of piece planes, to predict moves [5] or to compare positions [4]. AlphaZero [3] made the deep residual convolutional tower over 8 × 8 planes the standard design. Maia [1] reused that design and trained it on human games, one network per rating band, and Maia-2 [2] replaced the separate networks with one model that takes the player's rating as an input through attention blocks on top of the residual tower. More recently, large transformers trained on engine-labelled positions have reached strong play with no search at all [9]. For mistake prediction specifically, published work uses either a residual CNN trained from scratch [1] or a frozen pretrained CNN with a learned embedding for each player [6].

**Which architectures are most successful.** For board data, the residual convolutional tower over piece planes has been the most widely used strong design since AlphaZero, and it remains a sound choice at the scale of this project. In Maia's own blunder test it beat a random forest on hand-built features by almost nine points of accuracy [1]. The largest recent gains come from two directions: attention-based models trained on far more data [2, 9], and pretraining on very large sets of human games with the player's skill as an input [2]. Both point the same way, towards models that bring knowledge from much more data than a single project can collect. That is the reason this project tests a residual CNN from scratch against transfer learning from Maia-2, which combines a residual tower with attention.

**How this project differs.** The task itself is not new. Maia ran it on about 454 million positions [1], and Rokach and Shapira report AUC 0.801 with a model that also learns a profile for each individual player [6]. A search of papers and public projects (recorded in `Prior_work_and_novelty.md`) did not find three things this project does:

1. Fine-tuning Maia-2 with a mistake output for positions from real games.
2. Comparing hand-built features, CNNs trained from scratch and transfer learning on one dataset and one test set.
3. Testing a model trained on online games against grandmaster over-the-board games it never saw.

Prior work also reports accuracy or AUC only. This project adds a tenth-by-tenth analysis of the predicted probability against what actually happened. "Did not find" is the right strength of claim: the search covered abstracts and project pages, not every full paper.

## 6. Traditional benchmark

Before any deep learning, three traditional models were trained on 29 hand-built features: both ratings, clock and time control, move number, material for each side, number of legal moves, whether the player is in check, and castling rights. Code: `src/baseline.py`, `src/extra_baselines.py`.

*Table 6. Settings of the traditional models (scikit-learn).*

| Model | Settings | Training data |
|---|---|---|
| Logistic regression | Standardised inputs, L2 penalty with C = 1 | All 3.5 million training positions |
| Random forest | 200 trees, at least 50 positions per leaf, square-root feature sampling | Random sample of 1 million training positions |
| Gradient-boosted trees | Histogram-based, up to 600 rounds, learning rate 0.06, 63 leaves per tree, early stopping | All 3.5 million training positions |

*Table 7. Traditional models on the test set.*

| Model | Test ROC AUC | Average precision | Log loss |
|---|---|---|---|
| Always predict the average | 0.500 | 0.140 | 0.405 |
| Logistic regression | 0.645 | 0.216 | 0.389 |
| Random forest | 0.695 | 0.250 | 0.375 |
| Gradient-boosted trees | **0.704** | **0.258** | **0.372** |

Gradient-boosted trees are the benchmark to beat. The settings above are standard values and were not tuned further, and the random forest was fitted on a sample to keep its training time practical. Every deep model below is scored on the same 447,337 test positions with the same metrics. None of the traditional models sees where the pieces stand, only summary counts.

## 7. Deep learning models

Three architectures were chosen, each answering a different question.

*Table 8. The three deep models.*

| | Model A | Model B | Model C |
|---|---|---|---|
| Name | CNN on the position | CNN on board pictures | Maia-2, fine-tuned |
| Input | 17 planes of 8 × 8 | 128 × 128 RGB picture | 17 planes of 8 × 8 |
| Starting point | Random weights | Random weights | Pretrained weights |
| Parameters | 2.7 million | 2.9 million | 23.6 million |
| Question it answers | Does seeing the board beat hand-built features? | Can the same be learned from raw pixels? | Does prior knowledge of human chess help? |

**Model A: residual CNN on the encoded position.** The 17-plane board passes through 8 residual blocks of 128 filters, the AlphaZero design [3]. The 29 side features are injected after the first convolution and again before the dense head. *Why a CNN:* mistakes come from local patterns, such as a pin or an undefended piece, that can appear anywhere on the board, and convolution detects a pattern regardless of where it occurs. *Why residual blocks:* shortcut connections let a deep tower train reliably.

**Model B: image CNN on board pictures.** To test a true image input, every position was drawn as a 128 × 128 colour picture, from the side of the player to move (Figure 5), and a CNN was trained on the pixels alone. Three strided convolutions reduce the picture to an 8 × 8 grid, one cell per square, followed by the same 8 residual blocks and the same 29 side features. The model is never told what a piece looks like. The pictures are generated on the graphics card during training, and 1,000 examples are saved as image files.

**Model C: Maia-2, fine-tuned (transfer learning).** Maia-2 was trained by its authors to predict the moves humans play at each rating [2]. The public weights were loaded, the move output was replaced with a new two-layer mistake head, and the whole network was fine-tuned. *Why transfer learning:* the pretrained network already encodes how humans of each rating read a position, which is exactly what this task needs and what 4.4 million positions are too few to learn from zero. Its training data ends in 2023 and this project's data is from 2026, so the test data cannot have leaked.

## 8. Training and tuning

All three models use the same split by game: 3,530,522 training, 450,713 validation and 447,337 test positions. The validation set is used for early stopping and tuning. The test set is used only to report results. Everything trains on one desktop graphics card, an NVIDIA RTX 5070.

*Table 9. Training configuration.*

| | CNN on the position | CNN on board pictures | Maia-2 fine-tuned |
|---|---|---|---|
| Loss | Binary cross-entropy | Binary cross-entropy | Binary cross-entropy |
| Optimizer | AdamW, one-cycle schedule | AdamW, one-cycle schedule | AdamW, one-cycle schedule |
| Peak learning rate | 0.003 | 0.003 | 0.001 on the new head, 0.0001 on pretrained layers |
| Batch size | 2,048 | 2,048 | 1,024 |
| Epochs | Up to 10 | Up to 8 | 3 |
| Dropout | 0.3 | 0.3 | 0.3 in the new head |
| Weight decay | 0.0001 | 0.0001 | 0.0001 |
| Early stopping | Validation log loss, patience 3 | Validation log loss, patience 3 | Validation log loss, patience 2 |
| Augmentation | Mirror | Mirror, colour scheme, brightness, noise | Mirror |
| Training time | 14 minutes | 23 minutes | 15 minutes |

**Why these choices.** Binary cross-entropy rewards probabilities that match the observed rates, which the product needs. AdamW with a one-cycle schedule is a standard, robust choice for convolutional and attention networks. The pretrained layers get a learning rate ten times lower than the new head, so that fine-tuning adjusts what Maia-2 already knows without erasing it.

**Evaluation metrics.** ROC AUC is the main metric because of the class imbalance. Average precision and log loss are reported alongside, and the predicted probabilities are checked against observed rates in ten groups (Figure 9).

![Validation ROC AUC by epoch](figures/learning_curves.svg)

*Figure 6. Validation ROC AUC by epoch. Maia-2 is above both CNNs' final scores after one epoch.*

**Hyperparameter tuning.** The CNN was tuned with a manual grid search of eight settings on a 400,000-position subset, scored on the validation set.

*Table 10. Tuning grid for the CNN.*

| Filters | Blocks | Parameters | Learning rate | Dropout | Weight decay | Validation ROC AUC |
|---|---|---|---|---|---|---|
| 64 | 4 | 0.6M | 0.002 | 0.3 | 0.0001 | 0.723 |
| 96 | 6 | 1.3M | 0.002 | 0.3 | 0.0001 | 0.723 |
| 96 | 6 | 1.3M | 0.0005 | 0.3 | 0.0001 | 0.718 |
| 96 | 6 | 1.3M | 0.005 | 0.3 | 0.0001 | **0.725** |
| 96 | 6 | 1.3M | 0.002 | 0 | 0 | 0.724 |
| 96 | 6 | 1.3M | 0.002 | 0.5 | 0.001 | 0.709 |
| 128 | 8 | 2.7M | 0.002 | 0.3 | 0.0001 | 0.724 |
| 160 | 10 | 4.9M | 0.001 | 0.3 | 0.0001 | 0.722 |

The grid gave three findings. The four network sizes, from 0.6 to 4.9 million parameters, landed within 0.003 of each other. A higher learning rate helped slightly and a very low one hurt. Heavy regularisation (dropout 0.5) clearly hurt.

**How the final configuration was chosen.** Because size made no measurable difference on validation, the final CNN uses the 128-filter, 8-block size, which matches the residual tower in the literature, with dropout 0.3 and a learning rate of 0.003, between the two best grid values. As a check after the fact, the exact grid winner was also trained on the full data: it scores 0.741 on the test set against 0.742 for the final network, so the choice did not matter. The image CNN reuses the CNN's settings, and Maia-2 uses fixed fine-tuning settings (Table 9). Neither was tuned, which means the comparison is, if anything, tilted in favour of the tuned CNN.

## 9. Results

![Test ROC AUC of every model](figures/model_comparison.svg)

*Figure 7. Test ROC AUC of every model. Grey: traditional models. Green and gold: CNNs trained from scratch. Red: transfer learning.*

*Table 11. All models on the same 447,337 test positions.*

| Model | Test ROC AUC | Average precision | Log loss | Signal above chance, vs benchmark |
|---|---|---|---|---|
| Logistic regression | 0.645 | 0.216 | 0.389 | |
| Random forest | 0.695 | 0.250 | 0.375 | |
| Gradient-boosted trees (benchmark) | 0.704 | 0.258 | 0.372 | baseline |
| CNN on the position | 0.742 | 0.295 | 0.358 | +19% |
| CNN on board pictures | 0.745 | 0.299 | 0.357 | +20% |
| Maia-2 fine-tuned | **0.774** | **0.344** | **0.344** | **+35%** |

Every deep model beats every traditional model on all three metrics. "Signal above chance" is the ROC AUC minus 0.5, compared with the same quantity for the benchmark.

![ROC curves](figures/roc_curves.svg)

*Figure 8. ROC curves on the test set. From the top: Maia-2 fine-tuned, the two CNNs (nearly overlapping), boosted trees, logistic regression. The dashed line is a coin flip.*

**Is the result reliable?**

- Bootstrapping the test set 200 times, resampling whole games, gives a 95% interval of 0.772 to 0.777 for Maia-2 and 0.068 to 0.073 for its lead over the benchmark.
- Repeat training runs differ by about 0.001 (Maia-2: 0.774 and 0.775; CNN: 0.742 and 0.741).
- On the hold-out month, which was never used for training or tuning, Maia-2 scores 0.771.
- Repeated positions do not explain the result. The split is by game, so no game is in both training and test, but the same opening position can occur in different games. 5.0% of test positions (22,422) also occur in the training set, 95% of them at move 10 or earlier. On the test positions never seen in training, every model drops by about 0.01 and the lead is unchanged (Table 12; `src/leakage_check.py`).
- The image CNN scores 0.745 against 0.742 for the CNN that reads the position. The image model was trained once, so a gap of 0.002 is too small to call a win. The finding is that learning from raw pixels costs nothing. The pictures are clean computer drawings; photos of physical boards were not tested.

*Table 12. Test ROC AUC on all test positions and on those that never occur in the training set.*

| Model | All test positions | Positions never seen in training |
|---|---|---|
| Gradient-boosted trees (benchmark) | 0.704 | 0.694 |
| CNN on the position | 0.742 | 0.733 |
| CNN on board pictures | 0.745 | 0.735 |
| Maia-2 fine-tuned | 0.774 | 0.767 |

**Is the additional complexity justified?**

- **For transfer learning, yes.** It adds 0.070 of ROC AUC over the benchmark, a third more signal, for 15 minutes of training, and the lead is far outside the confidence interval.
- **For the CNNs trained from scratch, only marginally.** They beat the benchmark by about 0.04 and need a graphics card, while the boosted trees train in under two minutes on a CPU.
- **For a larger CNN, no.** Eight times the parameters changed the score by 0.003.

**What the score means in practice.** The test positions were sorted by predicted risk and cut into ten equal groups.

![Observed mistake rate and predicted risk by tenth](figures/deciles_calibration.svg)

*Figure 9. Observed mistake rate (bars) and mean predicted risk (dots) in each tenth of the test set, sorted by predicted risk.*

The observed mistake rate rises from 0.4% in the safest group to 40% in the riskiest, a 90-fold difference, and the riskiest tenth alone contains 29% of all mistakes. The predicted probabilities follow the observed rates closely across the whole range. They run one to two points low in most groups, a small and consistent offset, so the output can be shown to a user as a probability.

**Does more data help?** The Maia-2 model was retrained on smaller samples of the training set and scored on the same test set.

![Test ROC AUC by training-set size](figures/data_scaling.svg)

*Figure 10. Test ROC AUC of fine-tuned Maia-2 by number of training positions. Dashed line: the CNN on the position, trained on all the data.*

*Table 13. Test ROC AUC of fine-tuned Maia-2 by training-set size.*

| Training positions | 100,000 | 300,000 | 1,000,000 | 3,530,522 |
|---|---|---|---|---|
| Test ROC AUC | 0.733 | 0.754 | 0.765 | 0.774 |

Two things follow. With only 100,000 positions the fine-tuned model already beats boosted trees trained on 35 times more, and with 300,000 it beats the CNN trained on all of it. And the curve has not flattened: the last step, from 1.0 to 3.5 million positions, still added 0.009. That is the evidence behind the recommendation to invest in more data.

## 10. Error analysis

**Where the signal comes from.** The best model was retrained with parts of its input removed.

![ROC AUC by input](figures/ablation.svg)

*Figure 11. Test ROC AUC by input. Player information only: boosted trees given ratings, clock and move number. Board only: Maia-2 with every side feature hidden.*

Player information alone reaches 0.627, the board alone 0.757, and both together 0.774. Most of the signal is the position itself, which is in line with Anderson et al. [8], who reported that the difficulty of the position predicts error better than skill or time.

**Where the model is weaker.**

![Test ROC AUC by player rating](figures/auc_by_rating.svg)

*Figure 12. Test ROC AUC of four models within each rating band.*

The ranking of the models is the same in every rating band, so the gain from deep learning is not confined to one kind of player. By phase of the game, Maia-2 scores 0.808 in the opening, 0.753 in the middlegame and 0.764 in the endgame: the middlegame, where most mistakes happen, is also the hardest to predict. The weakest area overall is strong players after the opening, at about 0.72.

**What the errors look like.**

*Table 14. Three groups of test positions, compared with the whole test set.*

| Group | Positions | Average rating | Average legal moves | Win probability lost by the move |
|---|---|---|---|---|
| Flagged risky, player did go wrong | 17,896 | 1376 | 36.5 | 27.9 points |
| Flagged risky, player found a good move | 26,978 | 1440 | 36.2 | 2.3 points |
| Flagged safe, player went wrong (misses) | 206 | 1878 | 32.8 | 27.8 points |
| All test positions | 447,337 | 1785 | 32.7 | 4.7 points |

"Flagged risky" is the riskiest tenth by predicted probability, and "flagged safe" is the safest tenth.

- **Misses are rare.** In the safest tenth, 44,734 positions, the player went wrong only 206 times.
- **False alarms are hard positions the player solved.** Positions flagged as risky where the player found a good move look like the true positives on every feature: similar ratings, similar numbers of legal moves, similar win probability before the move.
- **The remaining error looks like chance.** The same player in the same position sometimes goes wrong and sometimes does not, and nothing in the input distinguishes the two cases. This puts a ceiling on any model for this task.

## 11. Generalisation

**A different month.** On September 2026, never used for training or tuning, ROC AUC is 0.771 against 0.774 on the test set.

**Skill.** Taking 30,000 test positions and changing only the rating input, the average predicted risk falls smoothly from 22% at a rating of 800 to 5% at 2800, in line with how real players in each band perform.

**Grandmasters.** With no retraining, ROC AUC on all 908,906 grandmaster positions is 0.787. Grandmasters go wrong on 1.9% of moves. In the tenth of their positions the model rates riskiest, they go wrong 7.2% of the time, 3.7 times their average. One example: in Praggnanandhaa (2733) against Gukesh at Norway Chess 2026, the model gave a position a 32% risk, and the move played lost 32 points of win probability. The model therefore learned what makes a position hard, not only how online players behave. Its probabilities are too high for this population, which is discussed in section 13.

## 12. From model to service

To check that the model can be used, not only evaluated, it was wrapped in a small scoring service (`src/service.py`): a position and a list of ratings go in, and the mistake risk for each rating comes out.

*Table 15. Response time of the scoring service.*

| | Graphics card (RTX 5070) | CPU, 8 threads |
|---|---|---|
| Median response, one position for five ratings | 8.3 ms | 18.8 ms |
| 95th percentile | 10.5 ms | 23.6 ms |
| Batch throughput | 30,700 positions per second | 650 positions per second |

The service validates every request (illegal positions, finished games, ratings and time controls outside the trained range are refused) and logs what it scores. Under load, requests that arrive while the model is busy are scored together in one pass.

*Table 16. Load test: 1,000 requests per row over HTTP on one machine.*

| Simultaneous clients | Requests per second | Median | 95th percentile | Errors |
|---|---|---|---|---|
| 1 | 58 | 12 ms | 33 ms | 0 |
| 8 | 281 | 27 ms | 42 ms | 0 |
| 32 | 624 | 50 ms | 61 ms | 0 |
| 64 | 619 | 102 ms | 114 ms | 0 |

Client and server shared one desktop, so a real deployment will differ.

A monitoring script (`src/monitor.py`) checks any new batch of labelled games on ranking, calibration and score drift, and fails if a limit is broken. On the September hold-out month it passes: AUC 0.771, predicted 13.3% against an observed 13.7%. On grandmaster games it raises a calibration and drift alert, which is the known limitation in the next section, caught automatically.

The repository has continuous integration and 39 automated tests covering the label, the board encoding, the features, the split by game, request validation, the service and the headline result.

## 13. Limitations and future work

- **A ceiling exists.** Human error is partly random. Maia, with over 100 times more data, reported 71.7% balanced accuracy [1]; this model reaches 70.2%.
- **Small data.** 4.4 million positions, a small tuning grid, and one or two training runs per model. The scaling curve shows the score is still rising.
- **Sampling.** Each monthly file was read from its beginning until the rating bands filled or the time budget ran out, so the games come from the start of each month and are not a random sample of it. The hold-out month was stopped early and its bands are not balanced: it has few players rated 2400 and above.
- **Grandmaster calibration.** The model ranks grandmaster positions well but predicts mistakes too often: an average of 4.9% against a true 1.9%.
- **Clean pictures only.** The image model was trained on computer-drawn boards. Photographs of physical boards would need a recognition step in front.
- **Label noise.** Engine evaluations are noisy near the 10-point threshold.
- **External comparison.** Maia's 71.7% was measured on its own test set, so that figure is context, not a head-to-head result. Results are not broken down by time control.
- **No from-scratch control for Maia-2.** The Maia-2 architecture was not trained from random weights, so its gain is attributed to pretraining on indirect evidence: the data-scaling curve in section 9.
- **No user study.** Whether practising on flagged positions makes players better is untested.

Two next steps are already tested. Fine-tuning on 60% of the grandmaster games and testing on a held-out 30% lifts AUC on that held-out part from 0.785 to 0.807 and brings the average prediction to 1.7%. Adding the engine's evaluation as one more input lifts the main result from 0.774 to 0.810. After that: more data, the newer Maia-3 weights, and a study of whether training on flagged positions makes players better.

## 14. Conclusion

Human difficulty in chess is predictable from the position, the rating and the clock. The project rests on a dataset built from scratch: 4.8 million raw games read, 4.4 million labelled positions kept, grandmaster games labelled with a separate engine run, and every position drawn as a picture.

The best model reaches a test ROC AUC of 0.774 against a benchmark of 0.704. Its riskiest tenth of positions carries 90 times the mistake rate of its safest, and it holds on a different month and on grandmaster games it never saw. A CNN reading pictures of the board does as well as one reading the encoded position, and neither is improved by making it larger.

For a company, the recommendation is to invest in transfer learning and more data, not in a bigger custom network.

## References

1. McIlroy-Young, R., Sen, S., Kleinberg, J., Anderson, A. (2020). Aligning Superhuman AI with Human Behavior: Chess as a Model System. KDD 2020. arXiv:2006.01855
2. Tang, Z., Jiao, D., McIlroy-Young, R., Kleinberg, J., Sen, S., Anderson, A. (2024). Maia-2: A Unified Model for Human-AI Alignment in Chess. NeurIPS 2024. arXiv:2409.20553
3. Silver, D., et al. (2018). A general reinforcement learning algorithm that masters chess, shogi, and Go through self-play. Science 362, 1140–1144.
4. David, O. E., Netanyahu, N. S., Wolf, L. (2016). DeepChess: End-to-End Deep Neural Network for Automatic Learning in Chess. ICANN 2016. arXiv:1711.09667
5. Oshri, B., Khandwala, N. (2015). Predicting Moves in Chess using Convolutional Neural Networks. Stanford CS231n project report.
6. Rokach, L., Shapira, B. (2026). Blunder prediction in chess. Applied Intelligence 56:92.
7. Björkqvist, S. (2025). FedCSIS 2025 chess puzzle difficulty challenge, winning entry. Annals of Computer Science and Information Systems, vol. 43.
8. Anderson, A., Kleinberg, J., Mullainathan, S. (2016). Assessing Human Error Against a Benchmark of Perfection. KDD 2016. arXiv:1606.04956
9. Ruoss, A., et al. (2024). Grandmaster-Level Chess Without Search. arXiv:2402.04494

**Data and tools.** Lichess open database (CC0); ChessBase Mega Database 2027 (licensed, not redistributed); Stockfish (GPLv3); Maia-2 pretrained weights (MIT licence).

**Reproducibility.** All code is in `src/` and the tests are in `tests/`. `README.md` lists the commands that reproduce the numbers in this report, `docs/MODEL_CARD.md` summarises intended use, speed and monitoring, and `docs/Prior_work_and_novelty.md` records the literature search.
