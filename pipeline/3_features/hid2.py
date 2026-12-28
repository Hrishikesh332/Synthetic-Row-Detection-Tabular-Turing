"""Hidden-donor evidence, second version. G1, G2 and G4 copy exact values from the unreleased rows they were fitted on, so two of their rows share a nearly unique value far more often than two real rows do.
New: (1) rows that share two or more rare values with the same other row are natural siblings (or two G2 rows with the same donor), their common cells carry no evidence for G1/G4; (2) values that pile up on the edge of a
column (G6 clips to the hidden range) are left out; (3) cell and row evidence are capped. No labels are used."""

import sys
from hid import *


def rare_pairs(X, n, num_ix, mx=12):
    """pairs of test rows that share a rare value (at most mx test rows have it), per column, and the number of rare columns every pair shares"""
    P = []
    for j in num_ix:
        c = X[:n, j]
        cnt = np.bincount(c, minlength=X[:, j].max() + 1)
        w = np.where((cnt[c] > 1) & (cnt[c] <= mx))[0]
        if len(w) < 2:
            continue
        o = w[np.argsort(c[w], kind='stable')]
        s = np.r_[0, np.where(np.diff(c[o]) != 0)[0] + 1, len(o)]
        for a, b in zip(s[:-1], s[1:]):
            g = o[a:b]
            i, k = np.meshgrid(g, g, indexing='ij')
            q = i != k
            P.append(np.column_stack([i[q], k[q], np.full(q.sum(), j)]))
    if not P:
        return np.zeros((0, 3), int), np.zeros(0, int)
    P = np.concatenate(P)
    key = P[:, 0].astype(np.int64) * n + P[:, 1]
    u, inv, ct = np.unique(key, return_inverse=True, return_counts=True)
    return P, ct[inv]


def cells(T, Rel, F, num, cat, don, rw, nfit, cap=3.0, floor=-1.5):
    """T: test rows, Rel: released real rows; don: probability of being an exact-donor row, rw: probability of being real. -> evidence per cell (n x d)"""
    n = len(T)
    X = codes([T[F], Rel[F]], F, cat)
    uq = [j for j, c in enumerate(F) if c in num and Rel[c].nunique() > 0.4 * len(Rel)]
    P, ct = rare_pairs(X, n, uq)
    E = np.zeros((n, len(F)))
    N = don.sum()
    sib = P[ct >= 2] if len(P) else P
    for j, c in enumerate(F):
        x = X[:, j]
        m = x.max() + 1
        rel = np.bincount(x[n:], minlength=m)
        sg, th = py_fit(rel)
        col = x[:n]
        sd = np.bincount(col, don, minlength=m)[col] - don
        sr = np.bincount(col, rw, minlength=m)[col] - rw + rel[col]
        if len(sib):
            q = sib[sib[:, 2] == j]
            sd = sd - np.bincount(q[:, 0], don[q[:, 1]], minlength=n)
        e = log_bf(sr, np.maximum(sd, 0), rel.sum() + rw.sum(), nfit, N / nfit, sg, th)
        if c in num:
            v = T[c].values.astype(float)
            cnt = np.bincount(col, minlength=m)[col]
            lo, hi = np.nanquantile(v, [0.004, 0.996])
            e = np.where(((v <= lo) | (v >= hi)) & (cnt >= 3) & (rel[col] == 0), 0, e)
        E[:, j] = np.clip(e, floor, cap)
    return E


def total(E, cap=5.0):
    return np.minimum(E.sum(1), cap)


def exact_n(t):
    """size of the hidden fit set (N/4)"""
    from exactn import fitn

    return float(fitn(t))


def cells_(T, Rel, F, num, cat, don, rw, nfit, cap=3.0, floor=-1.5, sibs=2):
    """as cells, with the number of shared rare values from which a pair counts as natural siblings as a parameter (0: never)"""
    n = len(T)
    X = codes([T[F], Rel[F]], F, cat)
    uq = [j for j, c in enumerate(F) if c in num and Rel[c].nunique() > 0.4 * len(Rel)]
    P, ct = rare_pairs(X, n, uq)
    E = np.zeros((n, len(F)))
    N = don.sum()
    sib = P[ct >= sibs] if len(P) and sibs else P[:0]
    for j, c in enumerate(F):
        x = X[:, j]
        m = x.max() + 1
        rel = np.bincount(x[n:], minlength=m)
        sg, th = py_fit(rel)
        col = x[:n]
        sd = np.bincount(col, don, minlength=m)[col] - don
        sr = np.bincount(col, rw, minlength=m)[col] - rw + rel[col]
        if len(sib):
            q = sib[sib[:, 2] == j]
            sd = sd - np.bincount(q[:, 0], don[q[:, 1]], minlength=n)
        e = log_bf(sr, np.maximum(sd, 0), rel.sum() + rw.sum(), nfit, N / nfit, sg, th)
        if c in num:
            v = T[c].values.astype(float)
            cnt = np.bincount(col, minlength=m)[col]
            lo, hi = np.nanquantile(v, [0.004, 0.996])
            e = np.where(((v <= lo) | (v >= hi)) & (cnt >= 3) & (rel[col] == 0), 0, e)
        E[:, j] = np.clip(e, floor, cap)
    return E
