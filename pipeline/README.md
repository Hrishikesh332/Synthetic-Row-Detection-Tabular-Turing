# Pipeline manual

This folder holds the full method behind our selected submission, `sub_v27i.csv`, which scored 0.987 on the public leaderboard. It contains the code for data generation, training and inference, the exact command of every training run, and a record of what we verified.

Only the competition files are read. No external data is used.

* Status: 28 Dec 2026
* Reference file: `sub_v27i.csv`, SHA-256 `de32006bb4742529872829ddf2ee4a11288aa2e89bf40f16346497517e0a2447`
* Check sums of all submitted files: `manifest/sha256.txt`

## Layout

| Folder | Stage |
|---|---|
| `0_shared` | loaders, environment files and guards |
| `1_table_facts` | table sizes, value grids, related tables, column split of G2, likely real test rows |
| `2_generators` | the nine generators and the production of simulated fits, with the experiments that identified them |
| `3_features` | feature groups, with the hidden arithmetic rules per table |
| `4_training` | networks, boosted trees, plain value networks, pair models, detection trees, with plans and commands |
| `5_corrections` | corrections fitted on unlabelled test rows |
| `6_assembly` | blend, generator mix and final scores, with the settings of each submitted file |
| `checks` | labelled pairs, strict hold out, score without labels, loss maps |
| `jobs` | wrappers for Kaggle machines and queues |
| `manifest` | training commands, inventory of simulated fits, list of stored model outputs with check sums |
| `env` | library versions |

Each folder has an index of its files. A few things to know about how the files are kept:

* The scripts call each other by short paths inside one run folder. The notebook lays the files out in the work folder under `code/`, as listed in `layout.csv` (`src/rebuild.py`, function `prepare`). The paths in this manual are paths inside that run folder.
* Only the files that the final submission depends on are kept: the stage scripts named in this manual and everything they import or call.
* Python files are formatted and free of comments. Their behaviour is unchanged, with the same syntax tree as the code that made the submission. Three files that other scripts read as text are kept as they were.

## What the rules ask for

| Requirement | Where it is |
|---|---|
| Data generation code | Stages 1 to 3: `1_table_facts`, `2_generators`, `3_features` |
| Training code | Stage 4: `4_training` and `5_corrections`, with the command of every model in `manifest/trainings.json` |
| Inference code | Stage 5: `6_assembly`, the assembly of the submission file |
| Reproduction of the score | The short way below rebuilds the submitted file byte for byte. See "What is verified" |
| Documented synthetic data generation | Stages 2 and 3, and the optional data set of the stored copies |

## The method in brief

Only 40 of the 342 table and generator pairs have labelled rows, so we simulate the classes ourselves.

1. For every table we imitate the nine generators on random subsets of the released real rows. Each subset has exactly the size of the hidden set the organisers used.
2. Every row, whether a copy, a real row or a test row, is described against the remaining real rows.
3. Per table, neural networks and masked boosted trees learn ten classes (real, G1 to G9) over many such fits.
4. A second model family sees the plain values only, with a reference that never contains the fit set of a copy.
5. The class evidence is combined with the estimated generator mix of each test table into the `synthetic` score and the nine attribution scores.

Labelled synthetic rows are used for checks only.

## Quick start

All commands run inside the run folder `code/` with zsh and Python 3.12. Library versions are in `env/`. Run this once at the beginning, unless the notebook has done it:

```
./setup.sh DATA INPUTS
. ./envx.sh
```

`DATA` is the folder with `train/`, `test/` and `sample_submission.csv`. `INPUTS` is the folder with the stored model outputs. It is only needed to start directly at stage 5. Large files are written to `code/big`.

There are two ways to get the file.

**The short way** takes about two minutes on a laptop. It runs stage 5 alone from the stored model outputs, which are listed with check sums in `manifest/inputs_sub_v27i.txt`. The result is the submitted file byte for byte.

```
( . out/setO.sh; ./out/bt.sh sub_v27i WRITE )
```

**The long way** runs stages 1 to 5. The table facts and a repeated fit came out identical. Networks trained on a graphics chip differ in the last digits from run to run, so the result has the same score level but not the same bytes.

`./out/smoke.sh` runs the long way in small in about five minutes: one simulated fit of T14, every feature group, a scoring pass and short trainings of every model family.

## Stored copies of the generators (optional)

The copies of the nine generators that the models were trained on are also available as a data set:

https://huggingface.co/datasets/Hrishikesh332/tabular_turing_synthetic_rows

It holds about 84 million synthetic rows in 3.1 GB of Parquet, one file per table, made from the competition files only (`out/export_synthetic_rows.py`, `out/export_synthetic_rows_extra.py`). Neither way above needs it. It saves the most expensive part of the long way, which is fitting the generators in stage 3.

```
hf download Hrishikesh332/tabular_turing_synthetic_rows --repo-type dataset --local-dir DS
python out/rows_from_parquet.py DS/data
```

`out/rows_from_parquet.py` writes the folders `rows_tp`, `rows_kp`, `rows_tg`, `rows_tb` and `rows_th` in the form the fit scripts leave them. The features of the copies in `rows_tp` are then computed with `./out/basefeat.sh KS TABLES WORKERS`, which runs the steps of a fit without the simulation. Stages 4 and 5 follow as described below.

The remaining folders under `data` hold the copies of earlier model generations in the same layout, and `archive` holds replaced variants. Both are there to be read and have no restore script.

## The stages in detail

### Stage 1: facts about the tables (run once)

| Output | Script | Content |
|---|---|---|
| `out/ntab.pkl`, `out/ntab27.pkl` | `nexact.py`, `compo3.py`, `out/nsig.py` | Number of original real rows per table, read from the rounding of the standardised values. The hidden fit set has one quarter of the rows. `ntab27` treats T06, T13, T23 and T36 as unknown because their evidence is weak |
| `out/grid2.pkl` | `grid2.py`, `out/grid2_dict.py WRITE` | The raw grid (offset and step) of every numeric column |
| `out/fam2/`, `out/fam4/`, `out/sibmap2/`, `out/sibmap3/`, `out/rfam/` | `fam2.py`, `sibmap.py`, `rfam.py` | Competition tables that were cut from the same data: column maps and shared rows |
| `votes9.pkl` | `g2seed.py`, `g2seedev.py`, `g2bag.py`, `out/g2find3.py` | Column split of generator G2 per table. Candidates come from a seed rule and are chosen by the test rows. T08 and T27 were corrected on 28 Dec. `votes8.pkl` is the older version that older models were trained with |
| `out/preal_w2.pkl`, `out/preal_v27d2.pkl`, `out/preal_v27e2.pkl` | `semi.py`, `semq.py`, `out/mkpreal.py` | Probability that a test row is real, from an earlier run. It selects likely real test rows as further reference rows, as further real examples of the detection trees and as further donors of simulated fits |

### Stage 2: the nine generators as we identified them

The organisers did not name the generators. These are our own identifications, tested against the labelled rows and the test rows.

| | Generator | Module |
|---|---|---|
| G1 | One real row. Numbers are moved by noise in rank space and set to existing values (sd about .036, the older copies used .045 to .05). Categories are redrawn with probability about .2 | `g1pert.py`, `newg.py` |
| G2 | Two real rows glued at one fixed column split, drawn with replacement | `prod.py` |
| G3 | TVAE, loss factor 2, 300 epochs (200 to 250 fit slightly better) | `tvlib.py` |
| G4 | Sequential trees with about 20 rows per leaf, categories as ordered codes, original rare levels kept apart (the older copies used one column per level) | `seqs.py`, `rare.py`, `newg.py` |
| G5 | SMOTE, one step per row, categories from one of both parents | `sm.py` |
| G6 | TabDDPM, cosine schedule with 100 steps in most tables. A second kind with a linear schedule is in the copies too. Its share per table is estimated in `out/g6a_share.pkl` (`out/varev.py`, `out/g6mix.py`) | `ddpm3.py`, `g6v.py` |
| G7 | Adversarial random forest density, leaf 10, five rounds | `arfx.py` |
| G8 | CTGAN, 300 epochs | `ctg1.py` |
| G9 | TabularARGN (`mostlyai-engine` 2.8.2) | `prod_argn4.py` |

### Stage 3: simulated fits and features

One fit is a set of copies of all generators fitted on one random subset of the exact hidden size, plus all feature groups for the copies, the real rows and the test rows.

Folder endings: `*_t` training fits, `*_tg` corrected copies of G1, `*_x` scoring passes f80 to f83 (`out/xpass.sh`). The inventory of all fits with their feature groups is `manifest/fits.csv`.

**Where the fits were made**

* Kaggle processors: `kpush.py NAME k_tpu.py ... --env KS=f1250-f1289 TAB=T27,T17 NNEW=800 G1F=4 VOTES=votes9.pkl MECH=...` makes all nine generators and the processor features. `out/pushnight.sh` made the last ones, and `k_rows.py` makes copies alone. Library versions are pinned inside `k_tpu.py` and `prod_argn4.py`.
* Laptop: `out/night.sh TABLES FIRST LAST BLOCK WORKERS` runs `macfit.sh` and then the arithmetic features. `out/basefeat.sh` computes the features of copies made elsewhere.

**Which rows a fit draws on**

* Fit numbers f1000 to f1999 and f400 to f499 draw the fit rows from the released real rows.
* Numbers f220 to f299 draw them from released rows and likely real test rows. Models that use f220 to f299 enter the attribution only.

**Feature groups**

| Group | Script |
|---|---|
| base | `feat.py` |
| coc | `cooc.py` |
| rel | `rel2.py` |
| raw | `rawf.py` |
| hp | `heapf.py` |
| sib | `sibr.py`, `sibf.py` |
| dgn, dg1, dg3 | `dgen.py`, `dgen1.py`, `dgen3.py` |
| cdr (TabICL 2.2.1) | `k_cdr.py`, `cdr_in.py` |
| likelihood of G1 | `kdp.py` |
| dgp | `dgf.py`, `dgf_in.py` |
| sbn | `sbn.py`, `sbg.py` |
| ari | `arif.py INDIR OUTDIR TABLES FITS` |

The arithmetic features (ari) have one rule module per table (`arithNN.py`, `arithNNv.py`) together with `donor.py` and `twinlib.py`. The number columns of most tables are summaries (count, mean, standard deviation, share) of hidden lists of whole numbers. The rules test whether such a list exists for a row. They were found in the competition files alone.

`out/permfix.py` puts columns of the group raw in the same order for fits made on different machines, and `snapf.py` removes differences in the last digits.

### Stage 4: training

`manifest/trainings.json` holds the command of every model and table that enters the final files. A few models of 27 Dec (a1 to a4, y3) were trained before the arithmetic features got their last extension. A repetition uses the final features.

Environment for all trainings: `. ./envx.sh; export EXACT=1 SEMP=out/preal_w2.pkl MISSOK=1`.

**Networks and trees on the features**

* Networks: `fin3.py`.
* Trees: `lgm.py`.
* Models on corrected copies of G2 (T08, T27): `out/mkg2.py` (tags i9, q9).
* Networks on all fits with the larger donor pool: `out/cmd_r9_*.sh`.
* The weights of all models in the blend are in the settings files named under stage 5.

**Plain value models**

* Arrays: `rawnb.py`. Further rows: `rawadd.py`, `rawplus.py`, `rawkp.py`, `rawrel.py`. Honest reference: `rawfix.py`.
* Networks: `rawnn.py run` with `REF=1 NALL=1 XE=1 DROPR=1+4:-6999:-6000`, folders `out/rawnn*`. Commands of these networks: `manifest/plain_networks.txt`.
* Averages: `nnmix.py` (`LONG=1 ./out/mkn1.sh out/rawnn_n3`).
* Networks with 24,000 instead of 8,000 steps (`out/rawnn_n24`, `out/n24cpu.sh`) join in T10, T14, T15, T24 and T27 only. These are the tables where the label-free score and the labelled rows both prefer them (`out/nnpick.sh`, `out/lablen.py`).
* Other lengths, own shares per table and own weights per table (`out/nnopt.sh`, `out/mkn3.py`, `out/pairlen.py`, `out/pairopt.py`) were tested and not used, because the labelled rows did not confirm the gains of the label-free score.
* Arrays with redrawn copies of G1 and G4: `rawg14.py`. Older networks get the same correction afterwards (`fixnn.py`).
* First against fourth generator: `g14f.py`, `g14x.py` (`G14NEW=1` for the corrected copies). `fix14.py` joins old and new.
* Trees on plain values: `raw9.py`.

**Detection trees**

`dtree.py`, `dtree2.py`, `dtree3.py`. The mean of three trainings is in `out/dtr_k`, the calibration is `out/dtcal.py`.

**Corrections without labels**

All of these are fitted on the unlabelled test rows and on our own copies.

| Output | Script | Content |
|---|---|---|
| `out/g4llr/`, `out/g4w.pkl` | `out/g4ev.py`, `out/g1llr.py`, `out/varev.py` | Likelihood ratio between the right and the older copies of G4, G1 and G6 for every row |
| `out/tilt/` | `tilt.py`, `tiltp.py`, `out/mktilt.sh`, `fitnet.py`, `tiltnet.py`, `out/mktiltn.sh` | Every generator was fitted once per table. The one real fit of G3 and G8 differs from the mean of many simulated fits. The difference is estimated from the test rows with their posterior weights. Three estimates are combined: trees (`f1` to `f4`), an additive model with a prior learned from the simulated fits (`fp`), and features of a network that learned to tell the simulated fits apart (`n1`) |
| `out/hardcomp.pkl`, `out/hardcomp2.pkl` | `out/msc2.py`, `out/t32em.py` | Generators present in T06, T23, T27 and T36. The second file adds the counts of T32 |
| `out/grpopt.pkl`, `out/grpopt2.pkl` | `out/grpw.py`, `out/grpopt.py` | Weights of model groups in single tables, chosen on one half of the rows and scored on the other |

### Stage 5: assembly

```
( . out/setO.sh; ./out/bt.sh sub_v27i WRITE )
```

**Stored inputs of this stage**

| Files | Made by |
|---|---|
| `cv/{tag}_{table}.pkl` | Stage 4, networks and trees. Letters `a` and `b` are two check points of a network, `0` and `p` two ways to score the test rows |
| `out/rawnn_n3` (`sub_v27g`: `out/rawnn_k1`), `out/g14n1`, `out/raw9`, `out/dtr_k` | Stage 4, plain value models, pair models, detection trees |
| `out/g4llr`, `out/tilt` | Stage 4, corrections without labels |
| `out/build21_d24K1.pkl`, `out/build21_a24K1.pkl`, `out/compo3_w3K1.pkl` | Assembly of `sub_v25a` (`out/repro_v25a.sh`), start value of the generator mix |
| `out/build21_p22.pkl`, `out/compo3_w2.pkl`, `out/compo3_w3sub_v27d2.pkl`, `out/compo3_w3sub_v27f2.pkl` | Generator mixes of earlier builds (`compo3.py`, `compo4.py`), used where a correction needs a mix before the new one exists |
| `sv/ic1A0_*.pkl` | In context detection scores of T14 and T30 (`icg.py`, `q_icf.sh`) |

**Settings files**

The settings files build on each other:

| File | Build |
|---|---|
| `out/setO.sh` | final file `sub_v27i` |
| `out/setN.sh` | `sub_v27h`, the same without the learned features for G3 and G8 |
| `out/setM.sh` | `sub_v27g` |
| `out/setL.sh`, `out/setK.sh` | steps in between |
| `out/setJ.sh` | `sub_v27f` |
| `out/setF.sh` | `sub_v27e` |

**What the build does**

`out/bt.sh` calls `out/build27.sh`, which runs these steps in order:

1. `asm24.sh` blends the model outputs per table (`mk23.py`, `post28.py`).
2. `mrgq.sh` merges the groups of tables.
3. `addraw.py` adds the plain value models to the attribution.
4. `adddt.py` adds the detection trees to the detection.
5. `grpfin.py` applies the weights of model groups.
6. `tiltfin.py` applies the corrections of single generators.
7. `hyb.py`, `compo3.py` and `compo4.py` estimate which generators occur in each test table and how many rows each has.
8. `mix3.py` writes the scores and `fmtcheck.py` checks the file.

Inside the scores every generator that is absent from a table keeps a small safety share (`FLD` for the detection, `FLA` for the attribution, chosen with `out/floors.py`).

## What is verified

| Stage | Check | Result |
|---|---|---|
| 5 Assembly | The build command above rebuilds the file from the stored model outputs | `sub_v27i.csv` and `sub_v27g.csv` identical byte for byte (28 Dec 2026) |
| 5 Assembly in an empty folder | `code/out/isotest.sh`: only the code, the competition files and the stored model outputs named in `manifest/`, nothing else from the original machine | `sub_v27i.csv` and `sub_v27g.csv` identical byte for byte (28 Dec 2026, laptop) |
| 5 Assembly on another machine | `code/k_repro.py` in a fresh Kaggle processor session (Linux, Python 3.13, numpy 2.1, pandas 2.3) | `sub_v27i.csv` and `sub_v27g.csv` in about five minutes each. Largest difference of any value 6e-8, rank correlation 1.0 to at least twelve digits in all ten columns, only rows with almost equal scores change places (28 Dec 2026) |
| 3 and 4 in an empty folder | `code/out/smoke.sh`: one simulated fit of T14, every feature group, one scoring pass, short trainings of every model family | All 15 steps run through (28 Dec 2026, laptop) |
| 4 Training | One network (tag n7, table T12) retrained from scratch on a laptop with `code/out/retrain_check.sh T12 n7 r7` and compared by `code/out/retrain_cmp.py`. Networks on a graphics chip are not bit reproducible, so the comparison is at score level | Labelled rows: detection 0.9985 against 0.9985, attribution 0.8848 against 0.8855 (26 Dec 2026) |
| 3 Fits and features | One fit (f1250, table T14, all nine generators and eight feature groups) regenerated in a fresh Kaggle session, compared by `code/out/refit_cmp.py` | Identical in all 109 arrays (26 Dec 2026) |
| 3 Stored copies | The copies restored from the published Parquet files with `code/out/rows_from_parquet.py DATADIR check`, compared with the files the models were trained on | All 6,116 files of the five folders identical, every table and fit (28 Dec 2026) |
| 1 Table facts | Table sizes with `code/out/ntab_check.py`, numeric grids with `code/grid2.py` and `code/out/grid2_dict.py` | Identical for all 38 tables and all 484 numeric columns (26 Dec 2026) |

## Checks we used for decisions

* **Labelled pairs**, the only ground truth: `out/labsub.py`, `out/labmix.py`.
* **Strict hold out fits** whose real rows no training fit has seen: `hoev.py`, `out/strictmain.py`, `out/vcmp.py`, `rawho.py`, `out/lcho.sh`.
* **Expected loss** per table and pair under the posterior: `out/lossmap.py RUN`.
* **Score without labels**: `out/usc.py` scores a file on the unlabelled test rows from the known counts of the generators. It reproduces the public order of the last files.
* **Full simulation** in which one own fit plays the real one and all labels are known: `simtilt2.py`, `out/simcomb.py`, `out/simdev.py`, `simnetA.py`, `simnetB.py`, `simgridn.py`. It chose the strength of the corrections.
* **Do the copies match the real generators?** Column shares of the test rows of each generator against the copies: `out/g3cmp.py`, `out/g3lab.py`, `out/mixall.py`. Checks of this kind found the wrong copies.

## Points that touch the rules

* Test rows are used without labels, as reference rows, donors, real examples and for the generator mix. The host allowed this in forum topic 770661.
* Rows of all 38 tables are used together where tables were cut from the same data. This was allowed in the same topic.
* The size of the hidden fit set is read from the rounding of the scaled columns.
* The column split of G2 uses a seed rule of the generator setting, confirmed by the data. It is never used for rows, row order, row ids or labels. `vote2.pkl` holds the splits found without it.
* The number of rows per generator follows a rule that is visible in the counts of the well separated tables: at most seven generators, at least 30 rows each, equal shares for the large ones. It is estimated for a table as a whole and never used for single rows or their order.
* TabICL 2.2.1 is a public pretrained model released before 14 Dec 2026.
* The source data sets of the tables are not identified or used anywhere. The host ruled this out in topic 772134.
