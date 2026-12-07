# Ten-minute script

1451 words, about 10 minutes of speech, so 9 to 10 minutes with pauses and slide changes. This is the full-length version. The speaker notes in the slide deck hold a shorter version.

**Slide 1: Title**  
Good morning. I'm Harold Gonzalez. Look at the board on this slide. It is black's turn, the player is rated 588, and my model says there is a 75 percent chance the next move is a serious mistake. The arrow is the move they played, and it was a mistake. That is the project: can a model tell how hard a position is for a human being?

**Slide 2: The problem**  
Chess engines tell you the best move. They do not tell you how likely a person is to miss it. In my data, 13.8 percent of all moves are serious mistakes: 21 percent for players under 1200, and 8 percent for players over 2400. So the goal is one number: the chance that the next move is a mistake, where a mistake is a move that gives up at least ten points of win probability. The judge is Stockfish, the strongest chess engine: it scores the position before and after each move. That number is useful to a training app, a coach, or a broadcaster.

**Slide 3: The dataset**  
I built the dataset myself from raw Lichess game files. I scanned 4.8 million games and kept about 94 thousand: games that already carry Stockfish evaluations, no bullet, no bots, and a balanced mix of ratings. That gives 4.4 million positions, and 13.8 percent of them are mistakes. I split 80, 10, 10 by whole game, so no game appears in both training and test. Every position is also drawn as a 128-pixel picture, so there is an image dataset too. And I ran Stockfish myself on a separate set of grandmaster games, as an extra test.

**Slide 4: Exploring the data**  
Before modelling, I looked at when mistakes happen. The bars show the mistake rate for six rating bands. Players under 1200 go wrong on 21 percent of their moves. Players at 2400 and above, on 8 percent. Mistakes also peak in the middlegame, at 16 percent, against 11 in the opening and 9 in the endgame. Two decisions come from this. Rating has to be an input to every model. And because only about 14 percent of moves are mistakes, I measure with ROC AUC rather than accuracy.

**Slide 5: Literature**  
That is the data. Before building anything, I looked at what had already been done. Five papers shaped the work, and I want to be exact about what is new. The closest is Maia, from 2020. It defined this same mistake label and ran a blunder test where a neural network beat a random forest, 72 percent to 63. Maia-2 gave me pretrained weights. AlphaZero, DeepChess and a Stanford paper showed how to feed a board to a convolutional network. So the task itself is not new. Three things are, as far as I could find. First, fine-tuning Maia-2 to predict mistakes in real games; it has been fine-tuned for puzzle difficulty, not for this. Second, comparing hand-built features, a from-scratch network and transfer learning on one dataset. Third, testing on grandmaster games the model never saw.

**Slide 6: The benchmark**  
First, the benchmark. I built 29 features by hand, from the rating, the clock, material and move number, and tested three traditional models. Logistic regression scores 0.645, random forest 0.695, and boosted trees are best at 0.704, where 0.5 is a coin flip. That is the number deep learning has to beat. All three share one weakness: none of them sees where the pieces actually stand.

**Slide 7: Three deep models**  
I trained three deep models. The first is an image model: a convolutional network that sees only a picture of the board, 128 by 128 pixels, and has to work out from the pixels where the pieces are. The second is the same kind of network reading the position directly, as a 17-layer, eight by eight grid, through eight residual blocks. I chose CNNs because mistakes come from local patterns of pieces. The third is Maia-2, a published network that already models human chess. I gave it a new mistake output and fine-tuned it end to end. All three also get the rating and the clock.

**Slide 8: Training and tuning**  
Training was standard. Both models use cross-entropy loss, the AdamW optimizer and a one-cycle learning rate, with dropout, weight decay and early stopping against overfitting. The chart shows validation AUC by epoch. The CNN climbs over ten epochs to about 0.74. Maia-2 starts above that after one epoch and reaches 0.77 in three. I also tuned the CNN. Eight settings of network size, learning rate and dropout all landed within 0.016 of each other. And making the network eight times bigger, from 0.6 to 4.9 million parameters, moved the score by less than 0.003. So the size of the network barely matters here.

**Slide 9: Results**  
Here are the results on 447 thousand positions the models never saw. These are ROC curves, and higher is better. Boosted trees score 0.704. The CNN on pictures scores 0.745 and the CNN on the position 0.742, so learning from raw images costs nothing. Fine-tuned Maia-2 is best at 0.774. Measured as signal above a coin flip, Maia-2 carries 35 percent more than the benchmark. The result holds on a different month of games, at 0.771. So is the complexity justified? For transfer learning, yes. For a bigger custom network, no.

**Slide 10: What the score means**  
What does that score mean in practice? I sorted the test positions by predicted risk and cut them into ten equal groups. In the safest group, players go wrong 0.4 percent of the time. In the riskiest group, the red bar, it is 40 percent. That is 90 times higher. That one group holds 29 percent of all the mistakes. And the predicted probabilities match the actual rates, so the score can be read as a real probability.

**Slide 11: Error analysis**  
Where does the signal come from, and what is left? Given only player information, rating and clock, the model scores 0.627. Given only the board, 0.757. Together, 0.774. So most of the signal is the position itself. On the error side, in the safest tenth, about 45 thousand positions, the model was confidently wrong only 206 times. Its weakest area is strong players after the opening. What remains looks like chance: the same player in the same position sometimes goes wrong and sometimes does not.

**Slide 12: Does it generalise?**  
Does it generalise? The hardest test I could build was grandmaster games played over the board. The model was trained only on online games and never saw one of these. On about 12 thousand grandmaster games, AUC is 0.787. In the tenth of positions it rates riskiest, grandmasters go wrong 3.7 times as often as their average. One example is on the left. Praggnanandhaa, rated 2733, against Gukesh at Norway Chess. The model flagged this position at 32 percent, and the move played lost 32 points of win probability.

**Slide 13: Real-world use**  
This is what a product would show. It is the position from the first slide. Red squares are where the model is looking: the two queens and the bishop. The bars show the same position for different players: 63 percent risk at a rating of 1000, down to 20 percent at 2600. Across the whole test set the same pattern holds, and it matches how real players at each rating perform. One score supports three uses. A training product that picks practice matched to your level. A coaching report that separates careless errors from truly hard positions. And a broadcast meter that shows how hard a position is for a human, not for an engine. I built it as a working service: it answers in about 8 milliseconds. A possible later use is fair-play screening: flagging games for human review when a player avoids mistakes where their rating says they should struggle. I have not tested that, so it is future work.

**Slide 14: Limits and next steps**  
Three limits. Human error is partly random, so there is a ceiling. My data is small: 4.4 million positions, against hundreds of millions in the published work. And out of the box the model over-predicts grandmaster mistakes: it expects 4.9 percent and the real rate is 1.9. Two next steps are already tested. Fine-tuning on grandmaster games lifts AUC from 0.785 to 0.807 and fixes that calibration. Adding the engine's evaluation as an input reaches 0.810. After that, more data. As the chart shows, the score is still climbing: 0.733 on 100 thousand positions, 0.774 on 3.5 million. Then a study with real users.

**Slide 15: Bottom line**  
To close. Human difficulty in chess is predictable. The best model scores 0.774 against a benchmark of 0.704. The positions it flags as riskiest carry 90 times the mistake rate of the ones it calls safest. And it was built on 4.4 million positions from raw game files. My recommendation to a company: invest in transfer learning and more data, not a bigger custom network. Thank you. I am happy to take questions.
