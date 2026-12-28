# Generators

The nine generators as identified, and the production of simulated fits.

| File | Purpose |
|---|---|
| `arfx.py` | Adversarial random forest density with switches (own code): forest that tells real rows from rows resampled inside the leaves, then draw a leaf by … |
| `cheap.py` | rows of the cheap generators (1, 2, 4, 5, 7) from any number of independent fits: every fit uses its own random fit set of the hidden size, drawn … |
| `ctg1.py` | Own implementation of the published CTGAN algorithm (Xu et al. 2019): mode-specific normalisation, conditional vector with |
| `ctg2.py` | Published CTGAN algorithm as in ctg1.py (mode-specific normalisation, conditions from log frequencies, PacGAN critic with gradient penalty), with … |
| `ddpm3.py` | Own implementation of the published TabDDPM algorithm (Kotelnikov et al. 2023) in the form used by synthcity (Apache-2.0): the multinomial loss is |
| `export_synthetic_rows.py` | Writes the stored copies of the five main row folders as Parquet, one file per collection and table, for the published data set |
| `export_synthetic_rows_extra.py` | Writes every remaining folder of stored copies as Parquet, into data or, for replaced variants, archive |
| `g1pert.py` | G1 as a disturbed real row: every number is replaced by the real value a few ranks away, every category redrawn with a small probability. |
| `g6v.py` | generator 6 has two kinds of copies (G6a cosine chain, G6c linear schedule); the unlabelled test rows tell the share of the first kind per table … |
| `g7f.py` | stored fits of f425-485, f1000-1048, f1600-1704 and f1900-1901 were packed (packx.py) with two versions of generator 7, half and half: 410 rows of … |
| `macfit.sh` | new fits on the Mac with all generators except G9 (it runs on Linux only; its class is masked in the training), all processor features, same steps as … |
| `mkex.py` | Copies fitted on sets of the exact hidden size (EXACT=1 in prod.py), written under the names of the sources they replace. |
| `newg.py` | the corrected recipes of the generators 1 and 4 (28 Dec, evidence in out/g4ev.py, out/g1abs.py): generator 1 = one hidden row with rank noise of sd … |
| `prod.py` | Copies of the generators at scale, fitted on the A half of split k (k = 0,1,2,.. as in pool.parts; FULL=1: no held-out rows, files get an 'f' prefix … |
| `prod_argn4.py` | G9 copies for the exact splits: TabularARGN (mostlyai-engine, Apache-2.0) with default settings, fitted on the exact-size fit set of a split … |
| `rows_from_parquet.py` | Restores the stored copies of the generators from the published Parquet files, so that the fits need not be made again |
| `seqs.py` | Sequential donor models with the choices a library might have made. |
| `seqx.py` | More sequential generators: how could a simple library build rows column by column with values copied from real rows, and lose links between … |
| `seqy.py` | Donor models that are not sequential: clusters, forest leaves, neighbourhoods, Gibbs sweeps, swap noise. Every cell is copied from a real row. |
| `seqz.py` | Sequential donor trees that see only some of the earlier columns.  par: None all, ('rand',m) m random earlier columns, ('last',m) the m columns … |
| `sm.py` |  |
| `tabturing/__init__.py` | Detection and generator attribution of synthetic rows in the Dal Tabular Turing Test. |
| `tabturing/config.py` | Locations, table names and generator names used by every stage, and the run controls set by the environment. |
| `tabturing/copies/__init__.py` | Stage B: copies of the nine hidden generators and the in-table posterior they give. |
| `tabturing/copies/copy_sets.py` | Copy set: two separately fitted models of every mechanism, 900 rows each, fitted on the A half of a split. |
| `tabturing/copies/g2_split.py` | G2 glues two donor rows at one fixed column split per table: round(0.4 d) columns come from one donor, the rest |
| `tabturing/copies/grids.py` | Every hidden generator rounds its output to the finest decimal grid of each numeric column; so do the copies. |
| `tabturing/copies/mechanisms.py` | Mechanisms that copy the hidden generators, each checked against the labelled rows with a two-sample test. |
| `tabturing/copies/posterior.py` | In-table posterior over the copy set: one LightGBM per (table, A/B split) learns real vs every copy class on the |
| `tabturing/copies/rows.py` | Copy rows on disk: one gzip CSV per (table, mechanism, A/B split, fitted model). |
| `tabturing/data.py` | Competition files, the deterministic partition of each table's real rows and the value grids of numeric columns. |
| `tabturing/features.py` | Table-agnostic fingerprint features. |
| `tabturing/reference/__init__.py` | Stage A: fingerprint features, a zoo of reference generators and the models built on them. |
| `tabturing/reference/cross_table.py` | Cross-table models, trained leave-one-table-out on the labelled synthetic rows of the other 37 tables. |
| `tabturing/reference/embedding.py` | Zoo embedding: which known generator a row looks like, inside its own table. |
| `tabturing/reference/generators.py` | Reference generators ("zoo"): our own synthetic rows, generated only from the real training rows. |
| `tabturing/reference/in_table.py` | In-table models of stage A, run on every table with all labelled rows known. |
| `tabturing/reference/synthcity_zoo.py` | TabDDPM and adversarial random forest from synthcity (Apache-2.0) as two more zoo generators. |
| `tabturing/submission.py` | Stage C: combine the stage A scores with the copy posterior of stage B into the submission file. |
| `tvlib.py` | Own implementation of the published TVAE (Xu et al. 2019) with the usual default settings: latent size 128, encoder and decoder 128-128, 300 passes … |
