# Identification

Experiments that identified each generator and its settings from the labelled rows and the test rows.

| File | Purpose |
|---|---|
| `g14d.py` | plain values + rank differences, G1 against G4, strict hold-out: trees or network (never both in one process). |
| `g1alt.py` | Forest chain with several ways to turn the prediction into a value (candidates for G1). |
| `g1bn.py` | Which model on binned data gave the G1 rows?  Log density of the labelled rows (bins, ratio to the marginal; within a bin nothing is used) under: … |
| `g3cmp.py` | Which stored recipe of a generator fits the real rows of the test best? |
| `g3lab.py` | Do the labelled rows of a generator deviate more from the simulated fits than one simulated fit deviates from the others?  z of every column bin … |
| `g4code.py` | Generator 4 with categories coded as ordered numbers (order of the levels unknown = random per fit) against one-hot trees: share of rows whose … |
| `g4like.py` | Which tree settings reproduce the labelled rows of generator 4?  Many rows of every variant (own fit sets), multi-class trees over the variants with … |
| `gcheck.py` | Do the labelled rows look like the production copies of their generator?  Log densities under evaluators that were fitted on real rows only … |
| `hypo.py` | Which simulated mechanism do the labelled rows of a generator come from? For one table and one fit subset F: fingerprints of every hypothesis' rows … |
| `mixall.py` | mean z^2 of the posterior-weighted marginals per table and class (out/mixfit.py) for a finished run |
| `ordfind.py` | Visiting order of the columns in one fit of a donor chain (G1, G4), found by maximum likelihood on the rows themselves (statistics only, no seeds). |
| `varev.py` | Which of two stored recipes of a generator made the rows of the test?  Trees between the recipes on plain values + linked pairs (folds over the … |
