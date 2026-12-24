# Synthetic Row Detection and Attribution

Given a table that mixes real and synthetic rows, the model answers two questions. Is this row synthetic, and which of nine hidden generators produced it? The final submission scores **0.973** on the public leaderboard of the Tabular Turing competition, the mean of detection AUC and attribution AUC over 38 tables.

<img src="figures/performance.png" width="100%" alt="Attribution of labelled rows and AUC per labelled pair">

## Method

Only 40 of the 342 table and generator pairs have labelled rows, so the training classes are built by imitation.

1. **Simulate.** Imitate all nine generators on random subsets of the real rows, matched in size to the hidden fitting set.
2. **Describe.** Compare every row with held out real rows through value counts, column pairs, donor rows, neighbours, conditional surprise and curves between columns.
3. **Learn.** Train ensemble networks and boosted trees per table on ten classes, real and G1 to G9. Labelled synthetic rows serve only for checks and tuning, never for training.
4. **Compose.** Estimate which generators occur in each test table and turn the class evidence into the final scores.

<img src="figures/roc.png" width="100%" alt="ROC curves for detection and attribution">

<img src="figures/scores.png" width="100%" alt="Synthetic test rows in posterior space and detection scores">

<img src="figures/composition.png" width="100%" alt="Estimated generator mix of the test tables">

## Usage

Place the competition files in `data`, install `requirements.txt` with Python 3.12 and run `tabular_turing.ipynb` from top to bottom. It writes `submission.csv` and all figures in about 7 minutes on a laptop.

## Scope

The notebook trains a compact version of the method on five tables, where it reaches an estimated 0.919 detection and 0.902 attribution AUC against 0.969 and 0.937 for the full ensemble. The submission and the figures come from the saved predictions of the full ensemble in `results`, which uses many more simulated fits, TabICL plausibility features and rows shared between related tables.

Generator names are inferred from the data. The size of the hidden fitting set is read from the rounding of the scaled columns, and the column split of G2 comes largely from a seed search confirmed on the data. The AUC values in the figures weight test rows by the model posterior, so they are estimates and likely optimistic.
