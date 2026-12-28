# Settings

Settings of each submitted file and the stored choices they refer to.

| File | Purpose |
|---|---|
| `dtcal.py` | calibration of the detection trees from rows no model has seen (out/hondet_{t}.pkl) and the number of synthetic test rows it implies, against the … |
| `env24.sh` | settings of the 24 Dec assembly (labelled rows: z14, z15, z19-z23) |
| `grpopt.py` | Weights of model groups per table for the last step of the attribution: greedy steps of .1 from the finished mixture (group definitions and score as … |
| `nnopt.sh` | out/nnopt.py with the settings of the final file |
| `nnpick.sh` | out/nnpick.py with the settings of the final file |
| `setF.sh` | settings of sub_v27e (27 Dec, second file): setE.sh plus the models trained on fits with the larger pool of donors (j9 trees, k9 and m9 networks: … |
| `setJ.sh` | settings of sub_v27f (first file of 28 Dec): setF.sh (sub_v27e) with the composition of at most seven generators (compo4.py), the plain-value mixture … |
| `setK.sh` | settings of 28 Dec, second file: setJ.sh plus corrected copies of generator 2 in tables 8 and 27 (new column splits, votes9.pkl): i9 trees, q9 … |
| `setL.sh` | settings of 28 Dec, second file: setK.sh (corrected copies of generator 2 in tables 8 and 27) plus r9 networks with every fit of the larger donor … |
| `setM.sh` | settings of 28 Dec, second file (sub_v27g): setL.sh plus the last corrections: own weights of model groups in six tables (out/grpopt.pkl) and the … |
| `setN.sh` | settings of the final file (28 Dec): setM.sh (sub_v27g) with |
| `setO.sh` | settings of the final file sub_v27i: out/setN.sh (sub_v27h) plus |
| `vcmp.py` | settings of the plain-value network in the strict check |

8 data files of this folder are listed in `layout.csv`.
