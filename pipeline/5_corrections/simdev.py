"""best shares of the per-fit corrections, split by the size of the true deviation of the simulated fit (likelihood gain of its own rows under the correction fitted on all its rows): python out/simdev.py NAME GEN"""

import sys, glob, re, numpy as np, pandas as pd
from joblib import Parallel, delayed

N, G = sys.argv[1], int(sys.argv[2])
D = 'big/simt'
SP = [
    'tree*.5',
    'tree*.2+p1.0*.3',
    'tree*.3+p1.0*.3',
    'tree*.3+p1.0*.4',
    'tree*.4+p1.0*.4',
    'tree*.5+p1.0*.5',
    'p1.0*.5',
    'p1.0*.7',
    'p1.0*1',
    'p2.0*.7',
    'p2.0*1',
    'p4.0*1',
    'tree*.3+p2.0*.5',
    'tree*.3+p1.0*.7',
    'fit*1',
]


def wauc(s, p, w):
    o = np.argsort(s, kind='mergesort')
    s, p, w = s[o], p[o], w[o]
    n = np.where(p, 0, w)
    c = np.cumsum(n) - n / 2
    return (c[p] * w[p]).sum() / w[p].sum() / n.sum()


def one(f):
    t = re.search(r'_(T\d\d)\.pkl', f)[1]
    o = []
    for z in pd.read_pickle(f):
        P = z['P']
        lab = {g: j for j, g in enumerate(P)}
        ye, Le, lc, cn, R = z['ye'].astype(int), z['Le'].astype(float), z['lc'], z['cn'], z['R']
        we = np.array([cn[lab[g]] / (ye == g).sum() for g in ye])
        if ('tree', G) not in R:
            continue

        def au(L):
            s = L + lc
            return np.array(
                [wauc(s[:, lab[g]] - np.logaddexp.reduce(np.delete(s, lab[g], 1), 1), ye == g, we) for g in P]
            )

        b = au(Le)
        dv = R['fit', G][0][ye == G].mean()
        w = np.exp(Le + lc)
        w = w / w.sum(1, keepdims=True)
        r, r0 = R['tree', G]
        v = 0.3 * r - np.log(np.mean(np.exp(0.3 * r0))) + 0.3 * R['p1.0', G][0]
        ev = (we * np.log1p(w[:, lab[G]] * np.expm1(v))).sum()
        for sp in SP:
            v = 0
            for x in sp.split('+'):
                k, q = x.split('*')
                r, r0 = R[k, G]
                v = v + float(q) * r
                if r0 is not None:
                    v = v - np.log(np.mean(np.exp((float(q) * r0).clip(-20, 20))))
            L = Le.copy()
            L[:, lab[G]] += v
            o.append((t, z['f'], sp, dv, ev, cn[lab[G]], (au(L) - b).sum()))
    return o


R = pd.DataFrame(
    sum(Parallel(8)(delayed(one)(f) for f in sorted(glob.glob(f'{D}/{N}_T*.pkl'))), []),
    columns=['t', 'f', 'sp', 'dv', 'ev', 'n', 'S'],
)
u = R.drop_duplicates(['t', 'f'])
for nm, c in (('true deviation', 'dv'), ('evidence', 'ev')):
    q = pd.qcut(R[c].rank(method='dense'), 3, labels=['low', 'mid', 'high'])
    T = R.assign(q=q).groupby(['sp', 'q'], sort=False, observed=True).S.mean().unstack() * 500
    print(N, 'generator', G, 'by', nm, 'cuts', u[c].quantile([0.33, 0.67]).round(3).tolist())
    print(T.reindex(SP)[['low', 'mid', 'high']].round(2).to_string())
print('all')
print((R.groupby('sp', sort=False).S.mean() * 500).round(2).to_string())
