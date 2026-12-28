# Synthetic Row Detection and Attribution

<img src="figures/workflow.png" width="100%" alt="Workflow from data construction through simulation, evidence and models to the submission">

The Dal Tabular Turing Test gives 38 tables in which real rows are mixed with rows from nine hidden generators. For every test row a solution must say whether the row is synthetic and which generator made it.

Only 40 of the 342 pairs of table and generator come with labelled rows, far too few to learn from. So we work out what each generator is, rebuild it on the real rows and learn from our own imitations.

The final submission `sub_v27i` scores **0.987** on the public leaderboard.

## Approach

1. **Identify the generators.** The organisers do not name the nine methods. We recover each one from the data, from a rank noise copy of a single real row to TVAE, CTGAN and TabDDPM.
2. **Simulate.** We fit our copies on random subsets of the released real rows, each the exact size of the hidden fitting set, and sample rows whose generator is known.
3. **Describe every row.** Each row is measured against the remaining real rows. The evidence includes exact value pairs, exact relations between columns, plausibility under a pretrained table model, twins in related tables and the hidden arithmetic of the number columns.
4. **Learn per table.** Neural networks and boosted trees learn to tell real rows from the nine generators, next to networks that read the plain values.
5. **Assemble.** The scores are blended and adjusted to the estimated number of rows of each generator in each test table.

<img src="figures/generators.png" width="100%" alt="The nine generators and how each one makes a synthetic row">

## Results

| Measure | Value |
|---|---|
| Public leaderboard score | 0.987 |
| Score expected by the model itself | 0.985 |
| Detection AUC on the 40 labelled pairs | 0.992 |
| Attribution AUC on the 40 labelled pairs | 0.975 |

**Hidden arithmetic.** In two tables one column is a count and another is the standard deviation of that many whole numbers. Real rows obey this rule, while synthetic rows stay near chance.

<img src="figures/arithmetic.png" width="70%" alt="Share of rows whose standard deviation is attainable from their count of whole numbers">

**Labelled pairs.** Detection and attribution AUC for all 40 pairs that have labels.

<img src="figures/labelled_pairs.png" width="100%" alt="Detection and attribution AUC for every labelled pair">

**ROC per generator.** Labelled rows against the test rows of the same table.

<img src="figures/roc.png" width="90%" alt="ROC curves per generator">

**Confusion and calibration.** Where labelled rows end up, and how well the model predicts its own AUC.

<p>
<img src="figures/confusion.png" width="49%" alt="Mean posterior of labelled rows by true generator">
<img src="figures/calibration.png" width="49%" alt="Observed against expected AUC per labelled pair">
</p>

**Generator mix.** Estimated rows of each generator in each test table.

<img src="figures/composition.png" width="100%" alt="Estimated rows per generator in each test table">

**Remaining loss.** Half of it sits in tables 36, 23, 6 and 27.

<img src="figures/loss_map.png" width="100%" alt="Expected loss per table and generator">

## Reproduce

Place the competition files in `data`, install `requirements.txt` with Python 3.12 and run `tabular_turing.ipynb` from top to bottom. The notebook works at three depths.

| Depth | Needs | Time | Result |
|---|---|---|---|
| Saved scores | competition files | seconds | `submission.csv` identical to the submitted file, all figures |
| Assembly | stored model outputs in `inputs` | two minutes | the submission rebuilt from every trained model, identical in every byte |
| Pipeline in small | the same and `TT_LONG_WAY=1` | five minutes | one simulated fit, every feature group, a short training of every model family |

Two downloads go with the notebook. Both were made from the competition files alone.

| Download | Size | Use |
|---|---|---|
| [Stored model outputs](https://www.kaggle.com/datasets/hrishikeshyadav/tt-repro) on Kaggle | 740 MB | needed for the assembly |
| [Synthetic rows](https://huggingface.co/datasets/Hrishikesh332/tabular_turing_synthetic_rows) on Hugging Face | 3.1 GB, 84 million rows | optional, replaces fitting the nine generators in a full run |

A full retraining takes a few thousand processor hours and was checked in samples of each stage. `pipeline/README.md` lists every check and shows how to restore the synthetic rows.

## Repository

| Path | Content |
|---|---|
| `tabular_turing.ipynb` | submission, rebuild, metrics and figures |
| `src` | helper modules of the notebook |
| `pipeline` | the full method in stage folders, from table facts and generators through features, training and corrections to assembly, with checks and job wrappers |
| `results` | saved scores of the final submission and the tables behind the figures |
| `figures` | the two diagrams and the plots written by the notebook |

Every folder in `pipeline` has its own index of files, and `pipeline/README.md` is the manual with the command of each stage.

## Rule notes

* Only the competition files are used, with no external data and no source data set.
* Test rows are used without labels, which the host allowed.
* The size of the hidden fitting set is read from the rounding of the scaled columns.
* The column split of the splice generator comes from a seed search confirmed on the data. It is never applied to rows, row order or labels.
* TabICL 2.2.1, released before the cutoff date, supplies plausibility features.
* AUC values on labelled pairs weight the test rows by the model posterior, so they are estimates.
