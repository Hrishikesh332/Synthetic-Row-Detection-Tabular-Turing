# Table facts

What can be read from the tables before any model: original table sizes, value grids, related tables, the column split of the splice generator and likely real test rows.

| File | Purpose |
|---|---|
| `exactn.py` | size of the hidden fit set of a table (out/ntab.pkl: candidates N with weights): N/4 rows |
| `fam.py` | Exact column maps and shared rows of two tables of one family. |
| `fam2.py` | Refine the column maps of a family pair from the rows that the two tables share, until nothing changes; then list, for every column pair, how often … |
| `g2all.py` | Exact likelihood ratio G2/real for EVERY column split of a small table (TabICLv2 conditionals, chain rule): log p(xA)+log p(xB)-log p(x). Each … |
| `g2bag.py` | Head-to-head of a few candidate splits of G2: the log likelihood ratio real/glued of TabICL averaged over several draws of the context (much less … |
| `g2fam.py` | Do related tables put the same original columns on the same side of the G2 split? |
| `g2find3.py` | Cleaner version of out/g2find.py: which column split did generator 2 use, and are its rows there at all?  For every split of the rule (seeds … |
| `g2seed.py` | Likelihood ratio G2/real for the splits that the seeds 50400-50430 allow (plus the best split of the earlier votes): test rows, held-out real rows, … |
| `g2seedev.py` | Ranking of the splits scored by g2seed.py: calibrated ratio, test rows weighted with P(real or G2), held-out real rows for comparison, own glued … |
| `grid2.py` | Exact value grids of all numeric columns, searched on the real and test rows together, down to steps of about 3e-6 (the scaled columns are stored … |
| `grid2_dict.py` | out/grid2.pkl = {table: {column: (offset, step) or None}} from the table that grid2.py writes (out/grid2_tab.pkl). |
| `link.py` | Rows shared by two tables of one family. Row pairs that agree on an exactly mapped numeric column: how many of the matched categorical columns agree, … |
| `mkpreal.py` | P(real) of every test row from a finished run, in the order of the test table |
| `nexact.py` | Exact number of rows the z-score scaler was fitted on: raw values are whole numbers m of a decimal step, z = s*m - s*M/n with M = sum of m over the n … |
| `nsig.py` | is the table size N read off the grids significant?  the joint log likelihood of the best N against the same with random fractions (chance); |
| `ntab_check.py` | check: recompute the table size candidates stored in out/ntab.pkl (same steps as compo3.n_table, without reading the stored file) and compare. |
| `poolrows.py` | Real rows of related tables written as rows of t (every column of t must be mapped), pooled with t's own real rows: one population, many more … |
| `poolsplit.py` | Pooled splits (k >= 100): fit rows = a random part of the pooled real rows (own rows + rows of related tables written as rows of t, one row per … |
| `rfam.py` | Exact column maps between two tables cut from the same original data, also when the numbers were stored with a different number of decimals and the … |
| `semi.py` | Likely-real test rows as extra reference rows. Each test row joins with probability p(real), calibrated so that the expected real share of the table … |
| `semq.py` | Purity and coverage of the likely-real rows for several selection rules, from the current posterior. |
| `sibmap.py` | Real rows of a sibling table u written in the columns, units and labels of table t. |
| `twinrel.py` | related rows written as rows of t (out/sctx, out/sctx2): which released row of t is the same original row? |
| `virt.py` | Virtual fit rows: real rows of a sibling table that has every column of t, written on t's own number grids. Used as new, independent fit halves: … |
| `votes2.py` | votescan with rare rows only: a row votes only if its two values occur together at most twice in its own table, so a peak can only come from shared … |
| `votescan.py` | Do two tables share original rows, even if the numbers were stored with a different number of decimals?  The ratio of two columns is known exactly … |
| `xrows.py` | Extra real rows. For tables whose relatives contain every one of their columns, the relatives' released real rows are written as rows of t … |

9 data files of this folder are listed in `layout.csv`.
