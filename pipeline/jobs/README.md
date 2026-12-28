# Jobs

Wrappers that ran the stages on Kaggle machines and in queues on the laptop.

| File | Purpose |
|---|---|
| `k_cdr.py` | Kaggle job (graphics cards): plausibility of every cell given the other cells of its row (TabICLv2), second version. |
| `k_repro.py` | stage 5 of the reproduction package on a fresh Kaggle machine (processor session): code + stored model outputs from a data set, build, comparison … |
| `k_rows.py` | Kaggle job: only the rows of new fits of the generators 2-9 (no features), for the plain-value models raw9.py and rawnn.py. |
| `k_tpu.py` | Kaggle job for a machine with very many processor cores: new fits of all nine generators for whole groups of exact splits, then every processor … |
| `kpush.py` | Push one local script (plus helper modules) as a private Kaggle script kernel. |
| `pushnight.sh` | night of 27/28 Dec: complete fits (all nine generators, every processor feature) with the larger pool of donors on Kaggle processors, private jobs, … |
| `refit_cmp.py` | Compare a regenerated fit with the stored one: copies of every generator (rows_{A}p against rows_{B}p) and every feature group. |
| `t32base.py` | base posterior for the tree corrections (tilt.py) after the prior corrections (tiltp.py) of the named tables |
| `xla_tab.py` | Test in the background of k_tpu.py: does the table model run on the accelerator chips, how fast, and does it give the same numbers as on the … |
