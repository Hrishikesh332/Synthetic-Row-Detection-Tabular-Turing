# Synthetic Row Detection and Attribution

<img src="figures/workflow.png" width="100%" alt="Workflow from data construction through simulation, evidence and models to the submission">

Each of the 38 tables in the Dal Tabular Turing Test mixes real rows with rows from nine hidden generators. For every test row the model says whether it is synthetic and which generator made it. Only 40 of the 342 pairs of table and generator come with labelled rows, so the generators are identified, imitated on the real rows and learned from those imitations.

The final submission `sub_v27i` scores **0.987** on the public leaderboard.

<img src="figures/generators.png" width="100%" alt="The nine generators and how each one makes a synthetic row">

## Results

| Measure | Value |
|---|---|
| Public leaderboard score | 0.987 |
| Score expected by the model itself | 0.985 |
| Detection AUC on the 40 labelled pairs | 0.992 |
| Attribution AUC on the 40 labelled pairs | 0.975 |

**Hidden arithmetic.** In two tables one column is a count and another the standard deviation of that many whole numbers. Real rows obey it, synthetic rows stay near chance.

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

Place the competition files in `data`, install `requirements.txt` with Python 3.12 and run `tabular_turing.ipynb` from top to bottom.

| Depth | Needs | Time | Result |
|---|---|---|---|
| Saved scores | competition files | seconds | `submission.csv` identical to the submitted file, all figures |
| Assembly | stored model outputs in `inputs` | two minutes | the submission rebuilt from every trained model, identical in every byte |
| Pipeline in small | the same and `TT_LONG_WAY=1` | five minutes | one simulated fit, every feature group, a short training of every model family |

The stored model outputs are 740 MB of predictions made from the competition files alone, published as the Kaggle data set [tt repro](https://www.kaggle.com/datasets/hrishikeshyadav/tt-repro). A full retraining takes a few thousand processor hours and was checked in samples of each stage.

The synthetic rows the models were trained on are published as well, as the Hugging Face data set [tabular turing synthetic rows](https://huggingface.co/datasets/Hrishikesh332/tabular_turing_synthetic_rows). It holds 84 million rows in 3.1 GB of Parquet, made from the competition files alone. Nothing above needs it. It replaces the most expensive step of a full run, fitting the nine generators, and `pipeline/README.md` shows the two commands that restore it.

## Repository

| Path | Content |
|---|---|
| `tabular_turing.ipynb` | submission, rebuild, metrics and figures |
| `src` | helper modules of the notebook |
| `pipeline` | the full method in stage folders, from table facts and generators through features, training and corrections to assembly, with checks and job wrappers |
| `results` | saved scores of the final submission and the tables behind the figures |
| `figures` | the two diagrams and the plots written by the notebook |

Every folder in `pipeline` has its own index of files, and `pipeline/README.md` is the manual with the command of each stage.

## Notes

Only the competition files are used, with no external data and no source data set. Test rows are used without labels, which the host allowed. The size of the hidden fitting set is read from the rounding of the scaled columns. The column split of the splice generator comes from a seed search confirmed on the data and never applied to rows, row order or labels. TabICL 2.2.1, released before the cutoff date, supplies plausibility features.

AUC values on labelled pairs weight the test rows by the model posterior, so they are estimates.
