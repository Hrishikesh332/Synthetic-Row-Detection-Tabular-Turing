# Features

Feature groups that describe a row against real rows it was not fitted on.

| File | Purpose |
|---|---|
| `cde.py` | Conditional plausibility of every cell under TabICLv2 (BSD-3 code and weights), in context of the reference rows R, out of fold. |
| `cde_l.py` | Light version of the plausibility features for splits that only serve as training data: only a random part of the copies and of the A rows is scored, … |
| `cde_prod.py` | TabICL plausibility features for the real tables: reference rows, pool rows (test, H, L) and copies of split k. |
| `cde_q.py` | Plausibility features (TabICLv2) for the exported splits of a folder.  Context: reference rows and likely-real test rows, at most CTX rows; when the … |
| `cde_x.py` | Plausibility features on another machine: export the encoded rows of a split, run them (k_cde.py on Kaggle), import the result as … |
| `cdr_in.py` | python cdr_in.py DIR OUT |
| `cooc.py` | Exact co-occurrence. Real rows come from entities: exact values of two columns that belong together come back together in other rows (also in numeric … |
| `dgen.py` | Explicit densities of every row under the tree generators: G4 (one CART per column on the earlier columns, leaves of 20 / 5, donors) and G7 … |
| `dgen1.py` | Explicit density of every row under fine sequential trees (G1: leaves of 5, visiting order not known): four orders (file order, reversed, two random … |
| `dgen3.py` | Densities of every row under the sequential tree generators as they were identified: random visiting orders, one-hot categories. |
| `dgf.py` | Compiled version of dgp.py (own histogram trees in numba): explicit densities of every row under the donor chains and the forest density, on random … |
| `dgf_in.py` | python dgf_in.py DIR OUT |
| `dgl.py` | Helpers on the kernels of dgf.py: encoded reference and rows, log density ratios of every column for a given visiting order |
| `feat.py` | Base features of every row set of a split, cached |
| `heapf.py` | Round numbers as features: every number column gets a mixture of lattices (all multiples of m raw steps, shifted by the commonest residue), weights … |
| `hid.py` | Hidden-donor evidence. G1, G2 and G4 copy exact values from the (unreleased) rows the generators were fitted on, so their test rows share rare values … |
| `hid2.py` | Hidden-donor evidence, second version. G1, G2 and G4 copy exact values from the unreleased rows they were fitted on, so two of their rows share a … |
| `kdp.py` | Exact likelihood of the first generator (feature group kdp).  G1 = a real row, every number moved by normal noise in the ranks (sd .045-.05, … |
| `rawf.py` | Raw row as features for the neural network: numeric columns piecewise-linear over quantile bins of the released real rows, categorical columns … |
| `rel.py` | Exact arithmetic relations. In many tables some numeric columns are tied together to the last digit for a part of the real rows (equal raw values, … |
| `rel2.py` | Exact relations between numeric columns, second version: whole families of lines per pair of columns (for example a = b * sqrt(n) for n = 6, 7, 8, … |
| `sbg.py` | feature group sbn of the networks: tolerant match with the rows of related tables (sbn.py) for every row of the exported splits |
| `sbn.py` | Tolerant match with the rows of related tables: is there a row in the related table that could be the real row from which this row was made?  The … |
| `sibf.py` | Rows of related tables as evidence. Several tables were cut from the same original data set, partly with the same rows. Every row of table t is … |
| `sibr.py` | Evidence from related tables with the exact maps of rfam.py (numbers matched on the coarser of the two grids, categories translated): the best … |
| `snapf.py` | Feature values of the new G1 rows (folders *_tg) are set to the nearest value of the original run (folders *_t) where both differ only by rounding (< … |
| `snapg.py` | Numbers of the copies written exactly as the tables write them: every cell goes to the column's exact grid (out/grid2.pkl, grid2.py) and, where the … |
| `xpass.sh` | scoring passes (test and labelled rows only) f84-f87 with the cleaner reference (prod.semp), every group the current models use -> folders *_x |
