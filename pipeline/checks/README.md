# Checks

Checks behind every decision: labelled pairs, strict hold out, the score without labels and loss maps.

| File | Purpose |
|---|---|
| `cms.py` | count-matched score of attribution models on the TEST rows without labels.  Only the generators that are there; for every model and table the class … |
| `ev30.py` | build20 evaluation once more, but only on the labelled pairs whose generator really occurs in the test set (the others are not scored on the … |
| `evs.py` | Local score of blends of class-probability models (cv/) with models that give the two scores directly (sv/). |
| `hoev.py` | Strict hold-out: attribution (and detection against held-out real rows) on the copies of split f519, whose fit rows no training split has seen (tags … |
| `lbsim.py` | Expected leaderboard score of any submission file under the calibrated posterior of the current best blend, for two readings of the attribution part |
| `lossmap_run.py` | what is still lost, by table, generator and pair, from the calibrated posterior of a finished run |
| `rawho.py` | strict check of the plain-value models: training copies fitted on real rows that share nothing with the fit set E of the evaluation copies (splits … |
| `usc.py` | label-free score of out/ucmp.py with the confidence of every model taken out: a scale per table (log-normal prior around the common best scale, width … |

2 data files of this folder are listed in `layout.csv`.
