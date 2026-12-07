# Prior work and what is new

This note records a literature search of papers and public projects, carried out in December 2026. Most details come from abstracts and project pages, not full papers. "Not found" means the search did not turn it up, not proof that it does not exist.

## Summary

The task is not new. Maia's 2020 paper defined this same mistake label and ran a blunder test. What the search did not find is Maia-2 fine-tuned for it, a comparison of hand features, a from-scratch CNN and transfer learning on one dataset, or a test on grandmaster over-the-board games.

## What already exists

| Work | What it did | How this project differs |
|---|---|---|
| McIlroy-Young et al., Maia, KDD 2020 (arxiv.org/abs/2006.01855) | Same label (move loses 10+ points of win probability), board + ratings + clock, 454M positions. Random forest 63.0%, residual CNN 71.7% accuracy on a balanced test set. | All trained from scratch, balanced accuracy only, no calibration, no grandmaster test. |
| Rokach and Shapira, "Blunder prediction in chess", Applied Intelligence 2026 (link.springer.com/article/10.1007/s10489-026-07131-2) | Same label, about 3.9M Lichess moves, frozen pretrained CNN (not Maia) plus a per-player embedding. AUC 0.801. | Needs the player's identity; no clock; network frozen, not fine-tuned; no grandmaster test. Without player identity it reports about 0.78 to 0.79. |
| Anderson, Kleinberg, Mullainathan, KDD 2016 (arxiv.org/abs/1606.04956) | Error prediction in endgames with six or fewer pieces, decision trees. | Tablebase endgames only. |
| Björkqvist, FedCSIS 2025 winner (annals-csis.org/Volume_43/drp/6497.html) | Fine-tuned Maia-2 to predict puzzle difficulty ratings. | Puzzles, not real game positions; no player rating or clock. |
| Hobby projects on GitHub (2025 to 2026) | Boosted trees or small CNNs, AUC around 0.75; one uses the engine evaluation as input and reports 0.871. | Small data or different labels; none use Maia-2 or test on grandmasters. |
| maiachess.com "Blunder Meter", blunder.clinic | Products built from Maia's move probabilities. | No trained mistake classifier documented. |

## What the search did not find anywhere

1. Maia-2 (or Maia) fine-tuned end to end with a mistake output for real game positions.
2. Hand-built features, a from-scratch CNN and a pretrained network compared on the same data and test set.
3. A model trained on online games and tested on grandmaster over-the-board games it never saw.
4. Calibration and decile analysis of the predicted probability (prior work reports accuracy or AUC only).
5. A broadcast "human difficulty meter" as a product.

## How this compares with the closest results

- **Rokach and Shapira report 0.801; this project reports 0.774.** Their model learns a profile for each individual player. This one works for any player from rating and clock alone, and its variant with the engine evaluation as an input reaches 0.810.
- **Maia ran the same task on about 100 times the data.** That is the case for transfer learning: starting from Maia-2 gives a useful model from 4.4 million positions on one graphics card.
- **Maia-3** was released during the project and is the natural next step.
