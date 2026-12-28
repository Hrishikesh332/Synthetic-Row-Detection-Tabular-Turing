"""Do two tables share original rows, even if the numbers were stored with a different number of decimals?  The ratio of two columns is known exactly from their grids; every pair of rows then votes for the two shifts (c1,c2)
of two column pairs: shared rows all vote for the same cell, everything else spreads out.    python votescan.py WORKERS [t-u,...]   -> out/votescan.pkl"""

import sys, itertools, time
from common_i import *
from tabturing.copies.grids import table_grids
from joblib import Parallel, delayed
from scipy.stats import poisson

q = np.linspace(0.02, 0.98, 97)


def prep(t):
    tr, te, F, num, cat = load(t)
    D = pd.concat([tr[tr.label == 'real'][F], te[F]], ignore_index=True)
    G = table_grids(t)
    O = {}
    for c in num:
        if not G.get(c):
            continue
        g0, s = [float(v) for v in G[c][:2]]
        x = D[c].values.astype(float)
        k = np.round((x - g0) / s)
        f = np.isfinite(k)
        u = len(np.unique(k[f]))
        if u < 6 or np.mean(np.abs((x[f] - g0) / s - k[f]) < 0.05) < 0.97:
            continue
        Q = np.quantile(k[f], q)
        O[c] = (np.where(f, k, np.nan), s, u, Q, pd.Series(k[f]).value_counts(normalize=True).values)
    return O


def cand(A, B):
    """column pairs with the same shape after k_t*fac = k_u + shift (or k_t = k_u*fac + shift), fac a power of ten or two or five"""
    r = []
    for a, (k, s, u, Qa, va) in A.items():
        for b, (l, s2, u2, Qb, vb) in B.items():
            ia, ib = Qa[85] - Qa[10], Qb[85] - Qb[10]
            if ia <= 0 or ib <= 0:
                continue
            for m in (1, 10, 100, 0.1, 0.01):
                if abs(np.log(ia * m / ib)) > 0.12:
                    continue
                fa, fb = (m, 1) if m >= 1 else (1, round(1 / m))
                X, Y = Qa * fa, Qb * fb
                d = np.median(X - Y)
                e = np.abs(X - Y - d) / max(X[85] - X[10], 1)
                if np.mean(e) < 0.06:
                    r.append((np.mean(e), a, b, fa, fb, d, max(X[85] - X[10], 1), max(fa, fb)))
    return r


def vote(t, u, nmax=2300, seed=0):
    A, B = P[t], P[u]
    C = cand(A, B)
    if len(C) < 2:
        return None
    rs = np.random.RandomState(seed)
    na, nb = len(next(iter(A.values()))[0]), len(next(iter(B.values()))[0])
    ia = rs.permutation(na)[:nmax]
    ib = rs.permutation(nb)[:nmax]
    inf = lambda a, b: -np.log(min((A[a][4] ** 2).sum(), 1)) - np.log(min((B[b][4] ** 2).sum(), 1))
    C = sorted(C, key=lambda c: c[0] * 30 - inf(c[1], c[2]) * 0.5)[:7]
    best = (0,)
    for c1, c2 in itertools.combinations(C, 2):
        if c1[1] == c2[1] or c1[2] == c2[2]:
            continue
        E = []
        ms = None
        for e, a, b, fa, fb, d, iqr, cell in (c1, c2):
            x = (A[a][0][ia] * fa).astype(np.float32)
            y = (B[b][0][ib] * fb).astype(np.float32)
            W = max(0.12 * iqr, 3 * cell)
            D = x[:, None] - y[None] - np.float32(d)
            m = np.abs(D) <= W
            ms = m if ms is None else ms & m
            E.append((D, cell, W))
        n = int(ms.sum())
        if n < 30:
            continue
        Z = [np.floor((D[ms] + W) / cell + 0.5).astype(np.int64) for D, cell, W in E]
        h = int(Z[1].max() + 1)
        key = Z[0] * h + Z[1]
        v, ct = np.unique(key, return_counts=True)
        p1 = np.bincount(Z[0]) / n
        p2 = np.bincount(Z[1]) / n
        ex = n * p1[v // h] * p2[v % h]
        ex = np.maximum(ex, 0.3)
        z = (ct - ex) / np.sqrt(ex + 1)
        i = z.argmax()
        s = z[i]
        if s > best[0]:
            best = (float(s), int(ct[i]), float(ex[i]), n, c1[1:3] + c1[3:5], c2[1:3] + c2[3:5])
    return best


FAM = [
    {'T05', 'T11', 'T38'},
    {'T15', 'T32', 'T35'},
    {'T03', 'T13', 'T16'},
    {'T19', 'T20', 'T28'},
    {'T10', 'T37'},
    {'T21', 'T26'},
    {'T02', 'T18'},
    {'T09', 'T17'},
    {'T06', 'T23', 'T36'},
]
known = lambda a, b: any(a in f and b in f for f in FAM)
P = {}


def job(L):
    global P
    T = sorted({x for p in L for x in p})
    P = {t: prep(t) for t in T}
    return [(t, u, vote(t, u)) for t, u in L]


if __name__ == '__main__':
    L = (
        [tuple(x.split('-')) for x in sys.argv[2].split(',')]
        if len(sys.argv) > 2
        else list(itertools.combinations(TABLES, 2))
    )
    W = int(sys.argv[1])
    t0 = time.time()
    if len(sys.argv) <= 3 and len(L) > 100:
        a, b = [int(x) for x in os.environ.get('PART', '0/1').split('/')]
        L = L[a::b]
    R = [r for x in Parallel(W)(delayed(job)(L[i :: W * 3]) for i in range(W * 3)) for r in x]
    R = [r for r in R if r[2] and r[2][0] > 0]
    R.sort(key=lambda r: -r[2][0])
    pd.to_pickle(R, f"out/votescan_{os.environ.get('PART','x').replace('/','_')}.pkl")
    print(f'{time.time()-t0:.0f}s, {len(R)} table pairs with candidates')
    for t, u, b in R[:45]:
        print(
            f'{t}-{u} {"known" if known(t,u) else "NEW  "} z {b[0]:.1f} votes {b[1]} expected {b[2]:.1f}',
            b[4] if len(b) > 4 else '',
            b[5] if len(b) > 5 else '',
        )
