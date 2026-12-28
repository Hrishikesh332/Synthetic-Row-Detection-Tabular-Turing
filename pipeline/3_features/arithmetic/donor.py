"""Donor counts: a copied value still carries the hidden count n of the row it was copied from.   donor(ok, n, N, pre) -> dict of features
ok: {column: matrix rows x len(N), True where the count N[j] fits this single value}, n: the row's own count, N: candidate counts.
  {pre}d_c  |log(n'/n)| of the fitting count nearest to the row's own n (cap+1: none), {pre}s_c its sign;  {pre}m_cd one common count fits both columns, {pre}q_cd its distance from n;
  {pre}gmax largest number of columns that agree on one count, {pre}gown number that agree with the row's own n, {pre}gd distance of the best agreeing count from n"""

import numpy as np
from itertools import combinations


def near(ok, n, N, cap=3.0):
    q = np.log((N + 1.0) / (np.maximum(np.asarray(n, float), 1)[:, None] + 1.0))
    d = np.where(ok, np.abs(q), 99.0)
    k = d.argmin(1)
    i = np.arange(len(k))
    return np.where(d[i, k] < 98, np.clip(q[i, k], -cap, cap), cap + 1)


def donor(ok, n, N, pre, pairs=None, cap=3.0):
    f = {}
    c = list(ok)
    n = np.asarray(n, float)
    own = np.clip(np.rint(n) - N[0], 0, len(N) - 1).astype(int)
    inside = (np.rint(n) >= N[0]) & (np.rint(n) <= N[-1])
    i = np.arange(len(n))
    for a in c:
        x = near(ok[a], n, N, cap)
        f[f'{pre}d_{a}'] = np.abs(x)
        f[f'{pre}s_{a}'] = np.sign(x) * (np.abs(x) <= cap)
    for a, b in combinations(c, 2) if pairs is None else pairs:
        z = ok[a] & ok[b]
        x = near(z, n, N, cap)
        f[f'{pre}m_{a}{b}'] = z.any(1) * 1.0
        f[f'{pre}q_{a}{b}'] = np.abs(x)
    if len(c) > 2:
        S = sum(ok[a].astype(np.int8) for a in c)
        g = S.max(1)
        f[f'{pre}gmax'] = g.astype(float)
        f[f'{pre}gown'] = np.where(inside, S[i, own], 0).astype(float)
        f[f'{pre}gd'] = np.abs(near(S == g[:, None], n, N, cap))
    return f


def donorp(w, ref, N, p, pre, pairs=None, sg=(0.05, 0.2, 0.6), cap=8.0):
    """the same with probabilities: w {column: matrix rows x len(N), P(value | count N[j]) / P(value on the free grid) = fits / chance}, ref: log size of the row, p: prior of the counts.
    {pre}{c}_t0..t2 log ratio of 'count within a spread sg of ref' against 'any count', {pre}{c}_sup log support by any count, {pre}{c}_mu mean of log(count) - ref; {pre}{c}{d} log ratio 'one count for both columns' against 'two counts'; {pre}sum_t0..2, {pre}pairs, {pre}npairs sums
    """
    f = {}
    C = list(w)
    ln = np.log(N)
    p = p / p.sum()
    lg = lambda v: np.log(np.maximum(v, 1e-30))
    T = {}
    ref = np.asarray(ref, float)
    K = []
    for s in sg:
        k = np.exp(-0.5 * ((ln[None] - ref[:, None]) / s) ** 2) * p[None] + 1e-12 * p[None]
        K.append(k / k.sum(1, keepdims=True))
    for c in C:
        a = w[c] * p[None]
        T[c] = a.sum(1)
        none = T[c] <= 1e-12
        for j, k in enumerate(K):
            f[f'{pre}{c}_t{j}'] = np.where(none, 0.0, np.clip(lg((w[c] * k).sum(1)) - lg(T[c]), -cap, cap))
        f[f'{pre}{c}_sup'] = np.clip(lg(T[c]), -cap, cap)
        f[f'{pre}{c}_mu'] = np.where(
            none, 4.0, np.clip((a * ln[None]).sum(1) / np.maximum(T[c], 1e-30) - ref, -3, 3)
        )
    P = []
    for a, b in combinations(C, 2) if pairs is None else pairs:
        v = np.where(
            (T[a] <= 1e-12) | (T[b] <= 1e-12),
            0.0,
            np.clip(lg((w[a] * w[b] * p[None]).sum(1)) - lg(T[a]) - lg(T[b]), -cap, cap),
        )
        f[f'{pre}{a}{b}'] = v
        P.append(v)
    for j in range(len(sg)):
        f[f'{pre}sum_t{j}'] = sum(f[f'{pre}{c}_t{j}'] for c in C)
    if P:
        P = np.array(P)
        f[f'{pre}pairs'] = np.clip(P, -2, 6).sum(0)
        f[f'{pre}npairs'] = (P > 2).sum(0) * 1.0
    return f


def twodonors(
    i8, n8, w8, i14, n14, w14, m, p, pre, sg=(0.05, 0.2, 0.6), B=140, lo=np.log(5.0), hi=np.log(3100.0)
):
    """no column holds the row's own count: two columns with their fitting counts (sparse: row i, count n, weight w): are their donors near each other?  log ratio against independent donors for three spreads, and the two mean log counts"""
    e = np.linspace(lo, hi, B + 1)
    g = (e[1:] + e[:-1]) / 2
    b = lambda n: np.clip(((np.log(n) - lo) / (hi - lo) * B).astype(int), 0, B - 1)
    q = np.bincount(b(np.arange(5, len(p))), p[5:], B) + 1e-9
    q /= q.sum()
    H = []
    for i, n, w in ((i8, n8, w8), (i14, n14, w14)):
        h = np.zeros((m, B))
        np.add.at(h, (i, b(n)), w * p[n])
        s = h.sum(1, keepdims=True)
        H.append((h / np.maximum(s, 1e-300), s[:, 0]))
    f = {}
    none = (H[0][1] <= 0) | (H[1][1] <= 0)
    for j, s in enumerate(sg):
        K = np.exp(-0.5 * ((g[:, None] - g[None]) / s) ** 2)
        K = K / (K @ q)[:, None]
        f[f'{pre}t{j}'] = np.where(
            none, -9.0, np.log(np.maximum((H[0][0] @ K * H[1][0]).sum(1), 1e-9)).clip(-9, 9)
        )
    f[pre + 'm8'], f[pre + 'm14'] = np.where(H[0][1] > 0, H[0][0] @ g, 0.0), np.where(
        H[1][1] > 0, H[1][0] @ g, 0.0
    )
    return f
