"""combinations of the stored corrections of simtilt2.py: python out/simcomb.py NAME "SPEC;SPEC;.."    SPEC = g:key*w+key*w,g:..   (normalised by the copies for 'tree', the others are normalised already)"""

import sys, os, glob, re, numpy as np, pandas as pd
from joblib import Parallel, delayed

N, S = sys.argv[1:3]
SP = S.split(';')
D = 'big/simt'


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

        def au(L):
            s = L + lc
            return np.array(
                [wauc(s[:, lab[g]] - np.logaddexp.reduce(np.delete(s, lab[g], 1), 1), ye == g, we) for g in P]
            )

        b = au(Le)
        for sp in SP:
            L = Le.copy()
            h = 0
            for it in sp.split(','):
                g, q = it.split(':')
                g = int(g)
                v = 0
                ok = True
                for x in q.split('+'):
                    k, w = x.split('*')
                    if (k, g) not in R:
                        ok = False
                        break
                    r, r0 = R[k, g]
                    v = v + float(w) * r
                    if r0 is not None:
                        v = v - np.log(np.mean(np.exp((float(w) * r0).clip(-20, 20))))
                if ok:
                    L[:, lab[g]] += v
                    h += 1
            d = au(L) - b
            o.append((t, z['f'], sp, h, d.sum(), d.mean()))
    return o


R = pd.DataFrame(
    sum(Parallel(8)(delayed(one)(f) for f in sorted(glob.glob(f'{D}/{N}_T*.pkl'))), []),
    columns=['t', 'f', 'sp', 'h', 'S', 'A'],
)
q = R.groupby(['sp', 't'])[['S', 'A']].mean().reset_index()
nt = q.t.nunique()
r = q.groupby('sp', sort=False).agg(
    score_e3=('S', lambda x: x.sum() * 0.5 / 253 * 1e3),
    A_e3=('A', lambda x: x.mean() * 1e3),
    se=('A', lambda x: x.std() / len(x) ** 0.5 * 1e3),
    better=('A', lambda x: (x > 0).mean()),
)
print(N, nt, 'tables', R.f.nunique(), 'fits')
print(r.reindex([s for s in SP]).round(3).to_string())
