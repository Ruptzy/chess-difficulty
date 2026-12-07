# How hard is this chess position for a human?

**Predicting human mistakes with deep learning**

Harold Gonzalez · New College · Deep Learning final project · December 3, 2026

## Summary

Chess engines report the best move. They do not report how likely a person is to miss it. This project builds a model that takes a position, the player's rating and their clock, and returns the probability that the next move is a serious mistake.

- **Data, built from scratch:** 4.4 million positions from 93,999 Lichess games, built by hand from the raw monthly game files (4.8 million games read), plus 12,061 grandmaster games that I labelled with Stockfish myself. No prepared dataset was used.
- **Three deep models:** a CNN on pictures of the board, a CNN on the encoded position, and transfer learning from a pretrained network.
- **Best model:** the pretrained Maia-2 network, fine-tuned for this task, reaches a test ROC AUC of 0.774. The best traditional model, gradient-boosted trees, reaches 0.704.
- **What the score means:** in the tenth of positions the model rates riskiest, players go wrong 40% of the time. In the safest tenth, 0.4%.
- **Generalisation:** on 12,061 grandmaster games the model never trained on, ROC AUC is 0.787.
- **Working service:** the model runs behind a tested scoring service that answers in about 8 milliseconds.
- **Main lesson:** the gain came from transfer learning. A network trained from scratch was only a little better than boosted trees, and making it larger did not help.

## 1. Problem and motivation

Every chess site shows an engine evaluation, and it is the same number for a beginner and a grandmaster. Difficulty is personal: a position a grandmaster handles easily can be very hard for a club player.

The task is supervised binary classification. The input is a position, the rating of the player to move, and their remaining clock time. The label is 1 if the move played was a mistake. A mistake is a move after which the player's win probability is at least 10 percentage points lower than before, the definition used by McIlroy-Young et al. (2020). Win probability comes from the engine evaluation through the formula Lichess publishes.

A reliable score has three uses: a training product that picks practice matched to the player's level, a coaching report that separates careless errors from truly hard positions, and a broadcast meter that shows how hard a position is for a human.

## 2. Dataset: built from raw sources

**No prepared dataset was used: nothing from Kaggle or any other ready-made collection.** Every position, label and picture in this project was produced by code in this repository, starting from raw game files, in five steps.

| Step | What was done | Scale |
|---|---|---|
| **1. Stream the raw game files** | The monthly files on database.lichess.org are compressed text files holding every rated game played that month. `src/build_lichess.py` reads one over the network and decompresses it on the fly, without ever storing it in full. | 4.8 million games read for October and November 2026, in about 55 minutes |
| **2. Select games** | Keep a game only if it already carries Stockfish evaluations, is not a bullet game, and has no bot. Cap each of six rating bands, so that beginners and masters are equally represented although masters are rare. | 93,999 games kept, about 1 in 50 |
| **3. Build positions and labels** | Replay each game move by move. For every position, store the board, both ratings, the clock and the time control, and compute the label from the evaluations before and after the move. | 5.7 million raw positions, 4.4 million after filtering |
| **4. Label grandmaster games myself** | Over-the-board grandmaster games come with no evaluations. `src/label_pro.py` ran Stockfish on every position, 100,000 nodes each, on 14 processor threads. | 12,061 games, 924,815 positions labelled (908,906 after filtering), about 2 hours of engine time |
| **5. Draw the image dataset** | `src/train_pixels.py` draws every position as a 128 × 128 colour picture of the board. | 4.4 million pictures, drawn on the graphics card |

A third month, September 2026, was collected the same way and set aside as a hold-out that was never used for training or tuning.

Collecting the data this way is what made the project possible: I did not find a public dataset that combines positions, both players' ratings, clocks and a mistake label, let alone board pictures or labelled grandmaster games.

In total the main dataset has 93,999 games and 4,428,572 positions, of which 13.8% are mistakes.

The split is 80 / 10 / 10 **by game**, not by position. Consecutive positions from one game are nearly identical, so splitting by position would inflate the test score. The test set has 447,337 positions.

Two further test sets check robustness:

- **A separate month.** September 2026, 2,274,568 positions, from 680 thousand games scanned.
- **Grandmaster games.** 12,061 classical over-the-board games from the ChessBase Mega Database (both players rated 2500 or higher, 2022 to 2026), 908,906 positions. Labelled with my own Stockfish run (step 4).

## 3. Preprocessing

All of this is in `src/build_lichess.py` and `src/dataset.py`.

| Step | What was done | Why |
|---|---|---|
| **Missing values** | Games without engine evaluations are dropped at the source, and a position is skipped if the evaluation before or after the move is missing. A missing clock is replaced by a neutral value and marked with a `clock_missing` flag. In the Lichess data no clock is missing; the flag exists for over-the-board games, which record none. | The label cannot be computed without both evaluations. The flag lets the model know a value was filled in. |
| **Filtering** | The first five moves by each player, positions with under 30 seconds on the clock, and positions that are already lost (win probability under 10%) are removed. Mate scores are capped. This takes 5,698,144 raw positions down to 4,428,572. | Opening moves are memorised theory, time scrambles are noise, and a "mistake" in a lost position means nothing. The first two follow the Maia paper. |
| **Label** | Engine evaluations are converted to win probability with the formula Lichess publishes. The label is 1 if the move lowers the mover's win probability by 10 points or more. | Same definition as McIlroy-Young et al. (2020), so results are comparable. |
| **Encoding** | Each board becomes 17 binary planes of 8 × 8: twelve for the piece types of each side, four for castling rights, one for en passant. The board is flipped so the player to move is always at the bottom. | A grid input lets a convolutional network find a pattern wherever it occurs. Flipping halves what the network has to learn. |
| **Normalisation** | Ratings are centred at 1800 and divided by 400. Clock and time control are log-transformed. All 29 side features are then standardised to zero mean and unit variance, using the mean and standard deviation of the **training set only**. Pixel values are centred and scaled to a similar range. | Networks train poorly on inputs of very different sizes. Fitting on the training set alone keeps test information out. |
| **Image sizing** | For the image model every position is drawn as a 128 × 128 RGB picture, 16 pixels per square. | Large enough that the pieces are distinct, small enough to train on 4.4 million pictures, and it reduces cleanly to an 8 × 8 grid. |
| **Augmentation** | Images: one of four board colour schemes, brightness ±10% and pixel noise, on training pictures only. Encoded boards: left-right mirroring, applied only when nobody can castle. | Stops the image model relying on exact pixel values. Mirroring a position with castling rights would create an illegal position. |
| **Class imbalance** | No resampling and no class weights. Rating bands are balanced when the games are collected. | Resampling would distort the predicted probabilities, which need to stay calibrated. The imbalance is handled by the choice of metric. |
| **Split** | 80 / 10 / 10 into training, validation and test, by whole game. | See section 2: prevents leakage between near-identical positions. |

## 4. Exploratory analysis

![Mistake rate by rating and move number](figures/mistake_rate_heatmap.svg)

*Figure 1. Share of moves that are mistakes, by rating band (rows) and move number (columns).*

Mistakes fall with skill and peak in the middle of the game. The worst cell is players under 1200 at moves 10 to 14, at 23%. The best is players rated 2400 and up at moves 6 to 9, at 2%. Overall, players under 1200 go wrong on 21% of moves and players at 2400 and up on 8%.

Two design decisions follow. Rating must be a model input. And because only 13.8% of positions are mistakes, accuracy is the wrong metric: a model that always says "no mistake" would be 86% accurate. I use ROC AUC as the main metric, with average precision and log loss alongside, and I do not resample, so the predicted probabilities stay calibrated.

One expectation did not hold: once positions with under 30 seconds are removed, remaining clock time barely changes the mistake rate.

**Feature importance.** To see which hand-built features carry signal, I shuffled one group of features at a time in the test set and measured how far the boosted-tree benchmark's ROC AUC fell (`src/feature_importance.py`).

![Permutation importance of the hand-built features](figures/feature_importance.svg)

*Figure 2. Drop in test ROC AUC when a feature group is shuffled. Larger means the model relies on it more.*

Material on the board matters most (a drop of 0.123), then the player's rating (0.063) and the move number (0.062). The clock (0.010) and whether the player is in check (0.001) matter least. The largest group is the one that describes the position, which is the first hint that a model able to see the whole board should do better.

**Sample visualisation.** Example inputs for the image model, with mistakes and safe moves side by side, are shown in section 7.

## 5. Related work and what is new

| Source | What this project takes from it |
|---|---|
| McIlroy-Young et al., Maia, KDD 2020 | The task and the 10-point mistake label. Their blunder test: residual CNN 71.7% accuracy, random forest 63.0%, on a balanced test set. |
| Tang et al., Maia-2, NeurIPS 2024 | Pretrained weights for transfer learning. |
| Silver et al., AlphaZero, Science 2018 | Board as a stack of 8 × 8 planes, residual convolutional tower. |
| David et al., DeepChess, ICANN 2016 | Learned rather than hand-built features. |
| Oshri and Khandwala, 2015 | Convolutional networks on piece planes. |

**Which approaches have been used.** Early work fed convolutional networks the board as a stack of piece planes to predict moves (Oshri and Khandwala) or to compare positions (DeepChess). AlphaZero made the deep residual convolutional tower over 8 × 8 planes the standard design. Maia reused that design and trained it on human games, one network per rating band, and Maia-2 replaced the separate networks with one model that takes the player's rating as an input through attention blocks on top of the residual tower. For mistake prediction specifically, published work uses either a residual CNN trained from scratch (Maia) or a frozen pretrained CNN with a learned embedding for each player (Rokach and Shapira).

**Which architectures are most successful.** For board data the residual convolutional tower over piece planes has been the strongest choice since AlphaZero, and every later source here builds on it. In Maia's own blunder test it beat a random forest on hand-built features by almost nine points of accuracy. The most recent gains come from pretraining on very large sets of human games and conditioning on player skill, not from larger towers. That is the reason this project tests both a residual CNN from scratch and transfer learning from Maia-2.

The task itself is not new. Maia ran it on about 454 million positions. A 2026 paper by Rokach and Shapira reports AUC 0.801 with a model that also learns a profile for each individual player. Maia-2 has been fine-tuned before, by the winner of the FedCSIS 2025 competition, to predict puzzle difficulty.

A wide search of papers and public projects (see `Prior_work_and_novelty.md`) did not find three things this project does:

1. Fine-tuning Maia-2 with a mistake output for positions from real games.
2. Comparing hand-built features, a from-scratch CNN and transfer learning on one dataset and one test set.
3. Testing a model trained on online games against grandmaster over-the-board games it never saw.

Prior work also reports accuracy or AUC only. This project adds calibration and a tenth-by-tenth analysis of the predicted probability. "Did not find" is the right strength of claim; the search covered abstracts and project pages, not every full paper.

## 6. Traditional benchmark

I built 29 features by hand: ratings, clock, move number, material for each side, number of legal moves, whether the player is in check, and castling rights. Three model families were tested.

| Model | Test ROC AUC | Average precision | Log loss |
|---|---|---|---|
| Always predict the average | 0.500 | 0.140 | 0.405 |
| Logistic regression | 0.645 | 0.216 | 0.390 |
| Random forest | 0.695 | 0.250 | 0.375 |
| Gradient-boosted trees | **0.704** | **0.258** | **0.372** |

Boosted trees are the benchmark to beat, and every deep model below is scored on the same 447,337 test positions with the same metrics. None of these models sees where the pieces stand, only summary counts. Code: `src/baseline.py`, `src/extra_baselines.py`.

## 7. Deep learning models

**Model A: residual CNN on the encoded position.** The board is encoded as a 17-channel 8 × 8 image: twelve channels for the piece types of each side, four for castling rights, one for en passant. The board is always flipped so the player to move is at the bottom. It passes through 8 residual blocks of 128 filters, the AlphaZero design. The 29 side features are injected after the first convolution and again before the dense head. A CNN fits because mistakes come from local patterns, such as a pin or an undefended piece, that can appear anywhere on the board. The model has 2.7 million parameters.

**Model B: image CNN on board pictures.** To test a true image input, I drew every position as a 128 × 128 colour picture of a chess board, from the side of the player to move, and trained a CNN on the pixels alone. Three strided convolutions reduce the picture to an 8 × 8 grid, one cell per square, followed by the same 8 residual blocks and the same 29 side features. Training pictures are augmented with one of four board colour schemes, random brightness and pixel noise. The model has 2.9 million parameters and is never told what a piece looks like. The pictures are generated on the graphics card during training; 1,000 examples are saved as image files.

![Example board pictures: mistakes in the top row, safe moves in the bottom row](figures/board_images.png)

*Example inputs to the image model. Top row: positions where the player then made a mistake. Bottom row: positions where they did not.*

**Model C: Maia-2, fine-tuned (transfer learning).** Maia-2 was trained by its authors to predict the moves humans play at each rating. I loaded the public weights, replaced the move output with a new two-layer mistake head, and fine-tuned the whole network. It has 23.6 million parameters. Its training data ends in 2023 and mine is from 2026, so the test data cannot have leaked. Transfer learning fits because the pretrained network already encodes how humans of each rating read a position, which is exactly what this task needs and what 4.4 million positions are too few to learn from zero.

## 8. Training and tuning

All three models use the same 80 / 10 / 10 split by game: 3,530,522 training, 450,713 validation and 447,337 test positions.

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
| Parameters | 2.7 million | 2.9 million | 23.6 million |
| Training time | 14 minutes | 23 minutes | 15 minutes |

**Evaluation metrics.** ROC AUC is the main metric because of the class imbalance. Average precision, log loss and the Brier score are reported alongside, and calibration is checked by comparing predicted and observed rates in ten groups.

![Validation AUC by epoch](figures/learning_curves.svg)

*Figure 3. Validation ROC AUC by epoch. Maia-2 (red) is above both CNNs' final scores after one epoch.*

**Hyperparameter tuning.** I tuned the CNN with a manual grid search of eight settings on a 400,000-position subset, scored on the validation set.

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

All eight landed within 0.016 of each other, and the four network sizes, from 0.6 to 4.9 million parameters, within 0.003. Only heavy regularisation (dropout 0.5) clearly hurt. Trained on the full data, the grid winner scores 0.741 on the test set and the final network (128 filters, 8 blocks, learning rate 0.003) scores 0.742. On this problem the size of the network matters far less than what the model knows going in.

Everything trains on one desktop graphics card: an NVIDIA RTX 5070.

## 9. Results

![ROC curves](figures/roc_curves.svg)

*Figure 4. ROC curves on the test set. From the top: Maia-2 fine-tuned, the two CNNs (nearly overlapping), boosted trees, logistic regression. The dashed line is a coin flip.*

| Model | Test ROC AUC | Average precision | Log loss | Signal above chance, vs trees |
|---|---|---|---|---|
| Logistic regression | 0.645 | 0.216 | 0.390 | |
| Random forest | 0.695 | 0.250 | 0.375 | |
| Gradient-boosted trees (benchmark) | 0.704 | 0.258 | 0.372 | baseline |
| CNN on the position | 0.742 | 0.295 | 0.358 | +19% |
| CNN on board pictures | 0.745 | 0.299 | 0.357 | +20% |
| Maia-2 fine-tuned | **0.774** | **0.344** | **0.345** | **+35%** |

Every deep model beats every traditional model on all three metrics. "Signal above chance" is the ROC AUC minus 0.5, compared with the same quantity for the boosted trees.

**Is the result reliable?**

- Bootstrapping the test set 200 times, resampling whole games, gives a 95% interval of 0.772 to 0.777 for Maia-2 and 0.068 to 0.073 for its lead over the trees.
- The image CNN matches the CNN that reads the position (0.745 against 0.742, inside the run-to-run spread for one run), so learning from raw pixels costs nothing. The pictures are clean computer drawings; photos of physical boards were not tested.
- Repeat training runs differ by about 0.001 (Maia-2: 0.774 and 0.775; CNN: 0.742 and 0.741).
- The separate month of games gives 0.771.

**Is the additional complexity justified?** For transfer learning, yes: 0.070 of ROC AUC over the benchmark, a third more signal, for 15 minutes of training, and the lead is far outside the confidence interval. For the from-scratch CNNs, only marginally: they beat the trees by about 0.04 and need a graphics card, while the trees train in under a minute on a CPU. Making the CNN larger is not justified at all, since eight times the parameters changed the score by 0.003.

**What the score means in practice.** Sorting the test positions by predicted risk and cutting them into ten equal groups, the real mistake rate rises from 0.4% in the safest group to 40% in the riskiest, a 90-fold difference. The riskiest tenth alone contains 29% of all mistakes. Predicted probabilities match observed rates across the range, so the output can be shown to a user as a probability.

**Does more data help?** I retrained the Maia-2 model on smaller samples of the training set and scored each on the same test set.

![Test AUC by training-set size](figures/data_scaling.svg)

*Figure 5. Test ROC AUC of fine-tuned Maia-2 by number of training positions. Dashed line: the from-scratch CNN trained on all the data.*

| Training positions | 100,000 | 300,000 | 1,000,000 | 3,530,522 |
|---|---|---|---|---|
| Test ROC AUC | 0.733 | 0.754 | 0.765 | 0.774 |

Two things follow. With only 100,000 positions the fine-tuned model already beats boosted trees trained on 35 times more, and with 300,000 it beats the from-scratch CNN trained on all of it. And the curve has not flattened: each tripling of the data still adds about 0.01, which is the evidence behind the recommendation to invest in more data.

## 10. Error analysis

**Where the signal comes from.** Boosted trees given only player information (ratings, clock, move number) reach 0.627. Maia-2 given only the board reaches 0.757. With both it reaches 0.774. Most of the signal is the position itself.

**What is left.** In the safest tenth, about 44,700 positions, the model was confidently wrong only 206 times. Positions flagged as risky where the player found a good move (26,978 cases) look like the true positives on every feature: they are hard positions the player solved. Accuracy is weakest for strong players after the opening, around 0.72. The remaining error looks like chance: the same player in the same position sometimes goes wrong and sometimes does not.

## 11. Generalisation

**Skill.** Taking 30,000 test positions and changing only the rating input, the average predicted risk falls smoothly from 22% at a rating of 800 to 5% at 2800, in line with how real players in each band perform.

**Grandmasters.** With no retraining, ROC AUC on the grandmaster games is 0.787. Grandmasters go wrong on 1.9% of moves. In the tenth of their positions the model rates riskiest, they go wrong 7.2% of the time, 3.7 times their average. One example: in Praggnanandhaa (2733) against Gukesh at Norway Chess 2026, the model gave a position a 32% risk, and the move played lost 32 points of win probability.

## 12. From model to service

To check that the model can be used, not only evaluated, I wrapped it in a small scoring service (`src/service.py`): a position and a list of ratings go in, mistake risk for each rating comes out.

| | Graphics card (RTX 5070) | CPU, 8 threads |
|---|---|---|
| Median response, one position for five ratings | 8.3 ms | 18.8 ms |
| 95th percentile | 10.5 ms | 23.6 ms |
| Batch throughput | 30,700 positions per second | 650 positions per second |

The service validates every request (illegal positions, finished games, ratings and time controls outside the trained range are refused) and logs what it scores. Under load, requests that arrive while the model is busy are scored together in one pass:

| Simultaneous clients | Requests per second | Median | 95th percentile | Errors |
|---|---|---|---|---|
| 1 | 58 | 12 ms | 33 ms | 0 |
| 8 | 281 | 27 ms | 42 ms | 0 |
| 32 | 624 | 50 ms | 61 ms | 0 |
| 64 | 619 | 102 ms | 114 ms | 0 |

Before batching was added the service topped out at 98 requests per second. Client and server shared one desktop, so a real deployment will differ.

A monitoring script (`src/monitor.py`) checks any new batch of labelled games on ranking, calibration and score drift, and fails if a limit is broken. On the September hold-out month it passes: AUC 0.771, predicted 13.3% against an observed 13.7%. On grandmaster games it raises a calibration and drift alert, which is the known limitation in the next section, caught automatically.

The project is a git repository with continuous integration, and has 39 automated tests covering the label, the board encoding, the features, the split by game, request validation, the service and the headline result. Writing them exposed one documentation error, now corrected: the model uses 29 hand-built features, not 34.

## 13. Limitations and future work

- **A ceiling exists.** Human error is partly random. Maia, with over 100 times more data, reported 71.7% balanced accuracy; this model reaches 70.2%.
- **Small data.** 4.4 million positions, a small tuning grid, and two or three training runs per model. The scaling curve shows the score is still rising.
- **No user study.** Whether practising on flagged positions makes players better is untested.
- **Grandmaster calibration.** The model ranks grandmaster positions well but predicts mistakes too often: an average of 4.9% against a true 1.9%.
- **Label noise.** Engine evaluations are noisy near the 10-point threshold.

Two next steps are already tested. Fine-tuning on 60% of the grandmaster games and testing on a held-out 30% lifts AUC from 0.785 to 0.807 and brings the average prediction to 1.7%. Adding the engine's evaluation as one more input lifts the main result from 0.774 to 0.810. After that: more data, the newer Maia-3 weights, and a study of whether training on flagged positions makes players better.

## 14. Conclusion

Human difficulty in chess is predictable from the position, the rating and the clock. The project rests on a dataset built from scratch: 4.8 million raw games read, 4.4 million labelled positions kept, grandmaster games labelled with my own engine run, and every position drawn as a picture. The best model reaches 0.774 against a benchmark of 0.704, its riskiest tenth carries 90 times the mistake rate of its safest, and it holds on grandmaster games it never saw. For a company, the recommendation is to invest in transfer learning and more data, not in a bigger custom network.

## References

1. McIlroy-Young, R., Sen, S., Kleinberg, J., Anderson, A. (2020). Aligning Superhuman AI with Human Behavior: Chess as a Model System. KDD 2020. arXiv:2006.01855
2. Tang, Z., Jiao, D., McIlroy-Young, R., Kleinberg, J., Sen, S., Anderson, A. (2024). Maia-2: A Unified Model for Human-AI Alignment in Chess. NeurIPS 2024. arXiv:2409.20553
3. Silver, D., et al. (2018). A general reinforcement learning algorithm that masters chess, shogi, and Go through self-play. Science 362, 1140–1144.
4. David, O. E., Netanyahu, N. S., Wolf, L. (2016). DeepChess: End-to-End Deep Neural Network for Automatic Learning in Chess. ICANN 2016. arXiv:1711.09667
5. Oshri, B., Khandwala, N. (2015). Predicting Moves in Chess using Convolutional Neural Networks. Stanford CS231n project report.
6. Rokach, L., Shapira, B. (2026). Blunder prediction in chess. Applied Intelligence 56:92.
7. Björkqvist, S. (2025). FedCSIS 2025 chess puzzle difficulty challenge, winning entry. Annals of Computer Science and Information Systems, vol. 43.

Data and tools: Lichess open database (CC0); ChessBase Mega Database 2027; Stockfish; Maia-2 pretrained weights (MIT licence). Code is in `src/`, tests in `tests/`; `README.md` lists the commands to reproduce every number, `docs/MODEL_CARD.md` summarises intended use, speed and monitoring, and `docs/Prior_work_and_novelty.md` records the literature search.
