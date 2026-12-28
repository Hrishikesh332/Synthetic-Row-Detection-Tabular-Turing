"""rows of the cheap generators whose hidden fit set is drawn from ALL rows of the population that are almost surely real: released rows, test rows with p(real) > .9 and the rows of related tables written as rows of t (sibctx.py), without those that are a released row of t as well (twinrel.py).
python rawrel.py TABLES WORKERS "G1:40,G4:40,.."      SSD rawnn/{t}.npz -> the same file with the added rows (F = -5000-s, fit set = permutation with seed 880000+s of the pool); {t}_rel.npz = where every related row stands in the related tables (rawfix.py leaves the rows of the own fit set out of the match with related tables)"""

import sys, time, os

_w = list(sys.argv)
os.environ.update(FULL='1', EXACT='1', SEMP='out/preal_w2.pkl')
sys.argv = ['sbn.py', 'x', _w[2] if len(_w) > 2 else '3']
from sbn import *
from joblib import Parallel, delayed
from rawnb import parts
from cheap import rows_
from twinrel import SRC, codes_
from numba import njit, prange

TH_ = {'T36': 20, 'T23': 22, 'T06': 24, 'T03': 36, 'T13': 38}
USE = {'T03': ['T16'], 'T13': ['T16']}


def own_rows(t):
    """related rows that are not among the released rows of t"""
    S = pd.read_pickle(f'out/{SRC[t]}/{t}.pkl')
    S = S[(S._p > 0.9) & (S._u.isin(USE[t]) if t in USE else True)].reset_index(drop=True)
    tr, te, fe, num, cat = load(t)
    D = tr[tr.label == 'real'].reset_index(drop=True)
    a, b = codes_(S[fe], D[fe], num, fe)
    info = np.array([-np.log2(((D[c].astype(str).value_counts(normalize=True)) ** 2).sum()) for c in fe])
    g = np.zeros(len(S), bool)
    for i in range(0, len(S), 400):
        g[i : i + 400] = ((a[i : i + 400, None] == b[None]) * info).sum(2).max(1) >= TH_[t]
    return S[~g].reset_index(drop=True), int(g.sum())


def big(t):
    """pool of donors, number of released rows and of likely-real test rows in it"""
    tr, te, D, fe, num, cat, X_, isn, h = setup(t)
    p = np.asarray(pd.read_pickle('out/preal_w2.pkl')[t], float)
    T = te[p > 0.9]
    S, k = own_rows(t)
    return pd.concat([D[fe], T[fe], S[fe]], ignore_index=True), len(D), len(T), S


@njit(parallel=True)
def nearest(U, CQ, V, CS):
    o = np.zeros(len(U), np.int64)
    q = np.zeros(len(U))
    for i in prange(len(U)):
        b = 1e9
        for s in range(len(V)):
            x = 0.0
            for j in range(U.shape[1]):
                x += min(abs(U[i, j] - V[s, j]) * 10, 1.0)
            for j in range(CQ.shape[1]):
                x += CQ[i, j] != CS[s, j]
            if x < b:
                b = x
                o[i] = s
        q[i] = b
    return o, q


def places(t, S, fe, isn, num, cat, D):
    """row of every related table that is the same original (or -1): distance 0..2 in shared columns"""
    N, C = parts(S[fe], fe, isn, num, cat, D)
    W = []
    names = []
    for u, jx, ccol, pcs, V, CS, lw, K, KW, Leq, Lne, info in prep(t):
        o, q = nearest(norm.cdf(N[:, jx]).astype(np.float32), C[:, ccol].astype(np.int32), V, CS)
        same = S._u.values == u
        W.append(np.where(same | (q < 0.3), o, -1))
        names.append(u)
        print(
            '  ',
            t,
            u,
            'distance of its own rows',
            np.quantile(q[same], [0.5, 0.9, 0.99]).round(2) if same.any() else '',
            'of the others',
            np.quantile(q[~same], [0.05, 0.25, 0.5]).round(2) if (~same).any() else '',
            flush=True,
        )
    return np.column_stack(W), names


if __name__ == '__main__':
    NF = {a: int(b) for a, b in (x.split(':') for x in _w[3].split(','))}
    M = 1000
    for t in _w[1].split(','):
        t0 = time.time()
        f = f'{OUT}/{t}.npz'
        z = dict(np.load(f, allow_pickle=True))
        tr, te, D, fe, num, cat, X_, isn, h = setup(t)
        if ((z['F'] <= -5000) & (z['F'] > -6000)).any():
            print(t, 'has these rows')
            continue
        U, n, nt, S = big(t)
        W, names = places(t, S, fe, isn, num, cat, D)
        np.savez(f'{OUT}/{t}_rel.npz', W=W, names=np.array(names), n=n, nt=nt, size=len(U))

        def job(s):
            o = rows_(t, 880000 + s, M, U, h, fe, num, cat, [g for g, k in NF.items() if s < k])
            return s, [(int(g[1]),) + parts(v, fe, isn, num, cat, D) for g, v in o.items()]

        N, C, y, F = [z['N']], [z['C']], [z['y']], [z['F']]
        for s, o in Parallel(int(_w[2]), batch_size=1)(delayed(job)(s) for s in range(max(NF.values()))):
            for c, n_, c_ in o:
                N.append(n_)
                C.append(c_)
                y.append(np.full(len(n_), c, z['y'].dtype))
                F.append(np.full(len(n_), -5000 - s, z['F'].dtype))
        z.update(N=np.concatenate(N), C=np.concatenate(C), y=np.concatenate(y), F=np.concatenate(F))
        g = f[:-4] + '_new.npz'
        np.savez(g, **z)
        os.replace(g, f)
        print(
            t,
            'donors',
            n,
            '+',
            nt,
            '+',
            len(S),
            'rows',
            len(z['y']),
            'classes',
            np.bincount(z['y'].astype(int))[1:].tolist(),
            f'{time.time()-t0:.0f}s',
            flush=True,
        )
