"""Which of two stored recipes of a generator made the rows of the test?  Trees between the recipes on plain values + linked pairs (folds over the fits); evidence of each recipe in the unlabelled test rows against the half-half mixture (posterior pi of the finished run), next to the evidence that rows of ONE simulated fit of either recipe would give.
python out/varev.py COMPO RUN TABLES G SRC_A SRC_B WORKERS TAG       SRC = dir:name, e.g. rows_tp:G6a rows_tp:G6c"""

import sys, os

A2 = sys.argv[1:]
sys.argv = ['x']
sys.path.insert(0, 'out')
os.environ.update(FULL='1', EXACT='1', SEMP='out/preal_w2.pkl')
sys.path.insert(0, '.')
import numpy as np, pandas as pd, warnings, glob, re

warnings.filterwarnings('ignore')
import lightgbm as lgb
from common_i import *
from joblib import Parallel, delayed
from g4code import setup
from g4like import feats
from sklearn.metrics import roc_auc_score as auc

CO, RUN, TB, g, SA, SB, W, TAG = A2
g = int(g)


def pool(t, src, mx=40):
    d, m = src.split(':')
    o = []
    for dd in [d, 'rows_kp'] if d == 'rows_tp' else [d]:
        for f in sorted(glob.glob(f'{dd}/{t}_f*.pkl')):
            k = int(re.search(r'_f(\d+)', f).group(1))
            if 1100 <= k < 1600 or 200 <= k < 300 or os.path.getsize(f) < 1000:
                continue
            z = pd.read_pickle(f)
            if m in z and len(z[m]) > 100:
                o.append(z[m].iloc[:800])
            if len(o) >= mx:
                return o
    return o


def one(t):
    tr, R, num, cat, h = setup(t)
    te = load(t)[1]
    K = pd.read_pickle(f'out/compo3_{CO}.pkl')[t]
    H = pd.read_pickle(f'out/build21_h24{RUN}.pkl')[t]
    nT = len(te)
    n = np.r_[nT - float(K['S']), np.asarray(K['n'], float)]
    if n[g] < 20:
        return None
    D = pd.DataFrame(np.asarray(H[1], float), index=H[0]).loc['test']
    D = D[~D.index.duplicated()].reindex(te.row_id.values).values
    Q = D + np.log(np.maximum(n, 1e-3) / nT)
    p = np.exp(Q - np.logaddexp.reduce(Q, 1)[:, None])[:, g]
    PA, PB = pool(t, SA), pool(t, SB)
    if len(PA) < 8 or len(PB) < 8:
        return None
    f = feats(R, num, cat)
    F = []
    Y = []
    Z = []
    for i, P in enumerate((PA, PB)):
        for s, x in enumerate(P):
            F.append(f(x))
            Y.append(np.full(len(x), i))
            Z.append(np.full(len(x), s + 1000 * i))
    F = np.vstack(F)
    Y = np.concatenate(Y)
    Z = np.concatenate(Z)
    uz = np.unique(Z)
    fo = dict(zip(uz, np.random.RandomState(0).permutation(len(uz)) % 5))
    fz = np.array([fo[a] for a in Z])
    wt = np.where(Y == 0, 1 / (Y == 0).sum(), 1 / (Y == 1).sum()) * len(Y) / 2
    lb = tr[tr.label == 'G%d' % g]
    X = f(te)
    XL = f(lb) if len(lb) else None
    r = np.zeros(nT)
    q = np.zeros(len(F))
    rl = np.zeros(len(lb))
    for k in range(5):
        a = fz != k
        b = lgb.train(
            dict(
                objective='binary',
                num_leaves=15,
                learning_rate=0.05,
                min_data_in_leaf=100,
                feature_fraction=0.4,
                bagging_fraction=0.6,
                bagging_freq=1,
                lambda_l2=30,
                verbose=-1,
                num_threads=1,
                seed=k,
            ),
            lgb.Dataset(F[a], label=Y[a], weight=wt[a]),
            150,
        )
        q[~a] = b.predict(F[~a])
        r += b.predict(X) / 5
        if len(lb):
            rl += b.predict(XL) / 5
    ev = lambda P, pi: (np.log1p(pi * (2 * (1 - P) - 1)).sum(), np.log1p(pi * (2 * P - 1)).sum())
    eA, eB = ev(r, p)
    m = int(round(n[g]))
    rs = np.random.RandomState(1)
    sim = {0: [], 1: []}
    for i in (0, 1):
        for z in uz[(uz >= 1000) == bool(i)]:
            j = np.where(Z == z)[0]
            j = j[rs.randint(0, len(j), m)]
            sim[i].append(np.log(2 * q[j]).sum() - np.log(2 * (1 - q[j])).sum())
    pd.to_pickle(dict(test=te.row_id.values, pB=r, lab=lb.row_id.values, pBL=rl), f'out/g4llr/{TAG}_{t}.pkl')
    return (
        t,
        m,
        auc(Y, q),
        eA,
        eB,
        np.quantile(sim[0], [0.1, 0.5, 0.9]),
        np.quantile(sim[1], [0.1, 0.5, 0.9]),
        (np.log(2 * (1 - rl)).sum(), np.log(2 * rl).sum()) if len(lb) else None,
    )


if __name__ == '__main__':
    S = np.zeros(2)
    for x in Parallel(int(W), return_as='generator_unordered', batch_size=1)(
        delayed(one)(t) for t in TB.split(',')
    ):
        if x is None:
            continue
        t, m, a, eA, eB, sA, sB, l = x
        S += [eA, eB]
        print(
            f'{t} n {m} AUC between recipes {a:.3f} | evidence A {eA:+.1f} B {eB:+.1f} B-A {eB-eA:+.1f} | one fit of A gives {sA.round(0)} , of B {sB.round(0)}'
            + (f' | labelled A {l[0]:+.1f} B {l[1]:+.1f}' if l else ''),
            flush=True,
        )
    print('sum A %+.1f B %+.1f' % tuple(S))
