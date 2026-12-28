"""Compare a retrained network with the stored one on the scoring rows (test rows + labelled rows) of a table.   python out/retrain_cmp.py TABLE OLDPREFIX NEWPREFIX     files cv/{PREFIX}{a0,b0}_{TABLE}.pkl
Prints per learning-rate cycle: rank correlation of the class evidence, and for both networks the labelled rows against the test rows (detection: weight P(real); attribution: weight P(other generator); weights = mean of both networks)."""

import sys

sys.path.insert(0, '.')
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from mlpf import CL

t, o, n = sys.argv[1:4]
lab = pd.read_csv(f'../train/{t}.csv', usecols=['label']).label
g = sorted(set(lab[lab != 'real']))[0]
cg = [i for i, c in enumerate(CL) if c.startswith(g)]


def wauc(s, wp, wn):
    k = np.argsort(s, kind='mergesort')
    s, wp, wn = s[k], wp[k], wn[k]
    _, st = np.unique(s, return_index=True)
    P, N = np.add.reduceat(wp, st), np.add.reduceat(wn, st)
    return (P * (np.cumsum(N) - N / 2)).sum() / (P.sum() * N.sum())


def mean(pfx, s):
    d = pd.read_pickle(f'cv/{pfx}{s}_{t}.pkl')
    return next(iter(d.values()))[0], np.mean([v[2] for v in d.values()], 0)


for s in ('a0', 'b0'):
    src, Po = mean(o, s)
    src2, Pn = mean(n, s)
    assert np.array_equal(src, src2)
    L = (src == 'L').astype(float)
    te = 1 - L
    M = (Po + Pn) / 2
    wr = te * M[:, 0]
    wo = te * (1 - M[:, 0] - M[:, cg].sum(1)).clip(0)
    c = [spearmanr(np.log(Po[:, i] + 1e-9), np.log(Pn[:, i] + 1e-9)).correlation for i in range(Po.shape[1])]
    r = []
    for P in (Po, Pn):
        pg = P[:, cg].sum(1)
        r += [
            wauc(np.log(1 - P[:, 0] + 1e-9) - np.log(P[:, 0] + 1e-9), L, wr),
            wauc(np.log(pg + 1e-9) - np.log((1 - P[:, 0] - pg).clip(1e-9)), L, wo),
        ]
    print(
        f'{t} cycle {s[0]}: rank correlation of the evidence real %.4f, generators mean %.4f min %.4f | labelled {g} rows: detection stored %.4f retrained %.4f, attribution stored %.4f retrained %.4f | mean abs difference of P(real) %.4f'
        % (c[0], np.mean(c[1:]), min(c[1:]), r[0], r[2], r[1], r[3], np.abs(Po[:, 0] - Pn[:, 0]).mean())
    )
