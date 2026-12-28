"""Rows shared by two tables of one family. Row pairs that agree on an exactly mapped numeric column: how many of the matched categorical columns agree, against pairs linked through the next value of that column (control).
python link.py t-u,... [real|all]"""

import sys
from exmap import *
from common_i import *
from joblib import Parallel, delayed


def rows(t, which):
    tr, te, F, n, c = load(t)
    R = tr[tr.label == 'real'][F].reset_index(drop=True)
    return (R if which == 'real' else pd.concat([R, te[F]], ignore_index=True)), F, n, c


def pairs_on(x, y, r, c, shift=0):
    """index pairs (i,j) with x_i = r*y_j + c exactly; shift: use the value `shift` places further among the distinct values of x"""
    ux, ix = np.unique(x, return_inverse=True)
    z = y * r + c
    k, d = near(ux, z)
    ok = d < tolr(z)
    k = k + shift
    ok &= (k >= 0) & (k < len(ux))
    j = np.where(ok)[0]
    k = k[j]
    o = np.argsort(ix, kind='stable')
    s = np.searchsorted(ix[o], np.arange(len(ux) + 1))
    n = (s[1:] - s[:-1])[k]
    J = np.repeat(j, n)
    st = np.repeat(s[k] - np.r_[0, np.cumsum(n)[:-1]], n) + np.arange(n.sum())
    I = o[st]
    return I, J, 1 / np.maximum(n, 1)


def catcodes(t, u, A, B, which):
    f = f'out/sibmap/{t}_{u}.pkl'
    f2 = f'out/sibmap/{u}_{t}.pkl'
    if os.path.exists(f):
        M = pd.read_pickle(f)['lab']
    elif os.path.exists(f2):
        M = {(b, a): {v: k for k, v in m.items()} for (a, b), m in pd.read_pickle(f2)['lab'].items()}
    else:
        return []
    return [
        (a, b, A[a].astype(str).values, B[b].astype(str).map(m).fillna('?').values) for (a, b), m in M.items()
    ]


def one(t, u, which='real'):
    D = pd.read_pickle('out/exmap.pkl')
    d = D[(D.t == t) & (D.u == u) & (D.gain > 0.04)].sort_values('gain', ascending=False).head(4)
    A, F1, n1, c1 = rows(t, which)
    B, F2, n2, c2 = rows(u, which)
    C = catcodes(t, u, A, B, which)
    out = [f'== {t} ({len(A)}) - {u} ({len(B)}), categorical pairs {len(C)}']
    for e in d.itertuples():
        x, y = A[e.a].values, B[e.b].values
        f = pd.Series(x).map(pd.Series(x).value_counts(normalize=True)).values
        res = []
        for sh in (0, 1, -1, 2, -2):
            I, J, _ = pairs_on(x, y, e.r, e.c, sh)
            k = f[I] < 0.02
            I, J = I[k], J[k]
            m = np.zeros(len(I), int)
            for a, b, v, w in C:
                m += v[I] == w[J]
            res.append((len(I), np.bincount(m, minlength=len(C) + 1)))
        out.append(
            f' {e.a}<-{e.b}: linked pairs {res[0][0]}, controls {[r[0] for r in res[1:]]} | pairs by number of agreeing categorical columns {res[0][1].tolist()} control {np.mean([r[1]*res[0][0]/max(r[0],1) for r in res[1:]],0).round(1).tolist()}'
        )
    return '\n'.join(out)


if __name__ == '__main__':
    P = [p.split('-') for p in sys.argv[1].split(',')]
    for s in Parallel(6)(delayed(one)(t, u, sys.argv[2] if len(sys.argv) > 2 else 'real') for t, u in P):
        print(s)
