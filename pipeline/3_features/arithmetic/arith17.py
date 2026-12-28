"""T17: four number columns are summaries of the same hidden series of n items; n is in no column (7 .. about 2,300, median 190), but it follows from the rounding:
  f08 = a / n (5 decimals), f14 = A / (n-1) = mean of n-1 whole numbers (5 decimals), f10 = their standard deviation (4 decimals; the sum of squares Q is whole, Q = A mod 2, A <= Q <= A^2),
  f04 = 10 / n * sqrt(Z / (n-1)) (4 decimals) with whole Z, and Z is even when n is odd.     All 3,188 released real rows obey all four with one n; free values practically never do with a likely n.
feats(R, D): log ratio  sum_n p(n) * prod P(column | n, real) / P(column | free value on the same grid);  p(n) = distribution of n in the reference rows R (EM over their possible n, smooth in log n).  Zeros and units are constants of the released real rows.
Rows of the related table T09 written as rows of T17 (extra real examples and reference of the exports; virt.py) are read with the zeros and units that the map used there gives them (OLD); they are recognised by their grid in f14.
  a17_all all four columns (first column, high = real);  a17_no8 without f08, a17_no14 f08 + f04 only, a17_no10, a17_no4: which part is broken (G2: each half keeps its own n);  a17_8_14, a17_14_10, a17_14_4, a17_8, a17_14 pairs and single columns (copied values keep a small denominator, smooth ones do not)
  a17_n log of the likeliest n, a17_pn log density of that n in R, a17_same the halves f08 + f04 and f14 + f10 agree in their likeliest n,  a17_n8, a17_n14 smallest denominators"""

import numpy as np, pandas as pd

U8, U14, U10, U4 = (
    (-3.4527792, 9.7934846),
    (-0.8055959, 0.6079836),
    (-0.9344596, 0.2537547),
    (-0.9382268, 0.20772135),
)
O14, O10, O4 = (-0.8086909, 0.5468585), (-0.9427847, 0.2418923), (-0.9544405, 0.1991742)
NMAX = 3000
LO = -9.0
T8, T14 = 5.02e-6, 5.9e-6
_v = lambda D, c: D[c].values.astype(float)


def off(v, u):
    x = (v - u[0]) / u[1] * 1e5
    return np.abs(x - np.rint(x))


def dec(D, old):
    g = lambda c, u, m: np.maximum(np.rint((_v(D, c) - u[0]) / u[1] * m) / m, 0)
    r = lambda c, u: np.maximum((_v(D, c) - u[0]) / u[1], 0)
    y = r('f14', O14 if old else U14)
    y = np.where(y < 2e-6, 0, y)
    z4 = (lambda v: np.where(v < 1.5e-4, 0, v))(r('f04', O4)) if old else g('f04', U4, 1e4)
    b = (lambda v: np.where(v < 1.5e-4, 0, v))(r('f10', O10)) if old else g('f10', U10, 1e4)
    return g('f08', U8, 1e5), y, b, z4, (1.05e-4 if old else 5.05e-5)


def hits(v, k, T):
    """pairs (row, n) with v * (n-k) whole within the rounding"""
    N = np.arange(5, NMAX + 1)
    m = (N - k).astype(float)
    I = [np.zeros(0, int)]
    J = [np.zeros(0, int)]
    for a in range(0, len(v), 1000):
        x = v[a : a + 1000, None] * m
        i, j = np.nonzero(np.abs(x - np.rint(x)) <= m * T + 1e-7)
        I.append(i + a)
        J.append(N[j])
    return np.concatenate(I), np.concatenate(J)


def l10(y, b, n, e):
    m = n - 1.0
    A = np.rint(y * m)
    q = A * A / m
    lo = np.maximum(b - e, 0) ** 2 * (m - 1) + q
    hi = (b + e) ** 2 * (m - 1) + q
    w = np.maximum(hi - lo, 1e-12)
    lo2 = np.maximum(lo, A)
    hi2 = np.minimum(hi, A * A)
    k = np.ceil(lo2 - 1e-6)
    k += (k - A) % 2 != 0
    c = np.maximum(np.floor((hi2 + 1e-6 - k) / 2) + 1, 0)
    return np.where(b <= 0, ((A % m) == 0) * 1.0, np.minimum(2 * c / w, 1e6))


def l4(z, n, e):
    f = (n / 10) ** 2 * (n - 1.0)
    lo = np.maximum(z - e, 0) ** 2 * f
    hi = (z + e) ** 2 * f
    s = 1.0 + (n % 2)
    k = np.ceil((lo - 1e-6) / s) * s
    c = np.maximum(np.floor((hi + 1e-6 - k) / s) + 1, 0)
    return np.where(z <= 0, 1.0, np.minimum(s * c / np.maximum(hi - lo, 1e-12), 1e6))


class Rows:
    def __init__(s, D, old=False):
        s.n = len(D)
        a, y, b, z, e = dec(D, old)
        i, n = hits(a, 0, T8)
        s.i8, s.n8 = i, n
        s.l8 = 0.5 / T8 / n
        s.l84 = l4(z[i], n, e)
        i, n = hits(y, 1, T14)
        s.i14, s.n14 = i, n
        s.l14 = np.where(y[i] > 0, 0.5 / T14 / (n - 1.0), 1.0)
        s.l10 = l10(y[i], b[i], n, e)
        s.l144 = l4(z[i], n, e)
        K = lambda i, n: i.astype(np.int64) * (NMAX + 1) + n
        _, s.a, s.b = np.intersect1d(K(s.i8, s.n8), K(s.i14, s.n14), return_indices=True)

    def sum(s, i, x):
        return np.bincount(i, x, s.n)


def prior(P):
    """density of n; P = list of Rows"""
    I = []
    N = []
    L = []
    o = 0
    for r in P:
        I.append(r.i8[r.a] + o)
        N.append(r.n8[r.a])
        L.append(r.l8[r.a] * r.l14[r.b] * r.l10[r.b] * r.l84[r.a])
        o += r.n
    i, n, L = np.concatenate(I), np.concatenate(N), np.concatenate(L)
    x = np.log(np.arange(1, NMAX + 1))
    g = np.linspace(x[0], x[-1], 300)
    p = np.full(NMAX + 1, 1 / NMAX)
    u, j = np.unique(n, return_inverse=True)
    H = np.exp(-0.5 * ((np.log(u)[:, None] - g[None]) / 0.13) ** 2)
    for _ in range(25):
        w = L * p[n]
        w /= np.bincount(i, w, o)[i] + 1e-300
        d = np.bincount(j, w, len(u)) @ H
        q = np.interp(x, g, d) / np.arange(1, NMAX + 1)
        q = q / q.sum() * 0.98 + 0.02 / np.arange(1, NMAX + 1) / np.log(NMAX)
        q[:6] = 1e-9
        p = np.r_[0, q / q.sum()]
    return p


def table(r, p):
    lg = lambda v: np.log(np.maximum(v, np.exp(LO)))
    f = {}
    J = (r.i8[r.a], r.n8[r.a])
    a, b = r.a, r.b
    all_ = r.l8[a] * r.l14[b] * r.l10[b] * r.l84[a] * p[J[1]]
    f['a17_all'] = lg(r.sum(J[0], all_))
    f['a17_no8'] = lg(r.sum(r.i14, r.l14 * r.l10 * r.l144 * p[r.n14]))
    f['a17_no14'] = lg(r.sum(r.i8, r.l8 * r.l84 * p[r.n8]))
    f['a17_no10'] = lg(r.sum(J[0], r.l8[a] * r.l14[b] * r.l84[a] * p[J[1]]))
    f['a17_no4'] = lg(r.sum(J[0], r.l8[a] * r.l14[b] * r.l10[b] * p[J[1]]))
    f['a17_8_14'] = lg(r.sum(J[0], r.l8[a] * r.l14[b] * p[J[1]]))
    f['a17_14_10'] = lg(r.sum(r.i14, r.l14 * r.l10 * p[r.n14]))
    f['a17_14_4'] = lg(r.sum(r.i14, r.l14 * r.l144 * p[r.n14]))
    f['a17_8'] = lg(r.sum(r.i8, r.l8 * p[r.n8]))
    f['a17_14'] = lg(r.sum(r.i14, r.l14 * p[r.n14]))
    f['a17_cut'] = f['a17_all'] - f['a17_no8'] - f['a17_no14']

    def top(i, n, w):
        o = np.lexsort((w, i))
        i, n, w = i[o], n[o], w[o]
        e = np.r_[i[1:] != i[:-1], True] if len(i) else np.zeros(0, bool)
        t = np.zeros(r.n)
        t[i[e]] = np.where(w[e] > 0, n[e], 0)
        return t

    b1 = top(J[0], J[1], all_)
    b8 = top(r.i8, r.n8, r.l8 * r.l84 * p[r.n8])
    b14 = top(r.i14, r.n14, r.l14 * r.l10 * r.l144 * p[r.n14])
    f['a17_n'] = np.log(np.maximum(b1, 1))
    dn = np.log(p[np.maximum(b1, 1).astype(int)] * np.maximum(b1, 1) + 1e-9)
    f['a17_pn'] = np.where(b1 > 0, dn, -9.0)
    f['a17_same'] = ((b8 == b14) & (b8 > 0)) * 1.0
    mn = lambda i, n: (lambda t: (np.minimum.at(t, i, n), t)[1])(np.full(r.n, NMAX + 1.0))
    f['a17_n8'] = np.log(mn(r.i8, r.n8))
    f['a17_n14'] = np.log(mn(r.i14, r.n14))

    def gap(i, n, j, k):
        t = np.full(r.n, 4.0)
        if len(i) and len(j):
            K = np.sort(i.astype(np.int64) * (NMAX + 1) + n)
            q = j.astype(np.int64) * (NMAX + 1) + k
            p0 = np.searchsorted(K, q)
            for h in (p0 - 1, p0):
                h = np.clip(h, 0, len(K) - 1)
                same = K[h] // (NMAX + 1) == j
                np.minimum.at(t, j[same], np.abs(np.log(k[same] / (K[h[same]] % (NMAX + 1)))))
        return np.minimum(t, 4.0)

    y = b14 > 0
    x = b8 > 0
    f['a17c_b8'] = np.log(np.maximum(b8, 1))
    f['a17c_b14'] = np.log(np.maximum(b14, 1))
    f['a17c_db'] = np.where(x & y, np.clip(np.log(np.maximum(b8, 1) / np.maximum(b14, 1)), -4, 4), 5.0)
    g = r.l10 > 0
    u = r.l84 > 0
    w = r.l144 > 0
    f['a17c_g'] = gap(r.i8, r.n8, r.i14[g], r.n14[g])
    f['a17c_g4'] = gap(r.i8[u], r.n8[u], r.i14[g], r.n14[g])
    f['a17c_1'] = np.log1p(np.bincount(r.i8, minlength=r.n))
    f['a17c_2'] = np.log1p(np.bincount(r.i14[g], minlength=r.n))
    f['a17c_3'] = np.log1p(np.bincount(r.i14[g & w], minlength=r.n))
    return pd.DataFrame(f)


def feats(R, D):
    v = _v(R, 'f14')
    a, b = off(v, U14) < 0.12 + 1.5e-2 * np.abs(v), off(v, O14) < 0.2 + 1.5e-2 * np.abs(v)
    w1, w2 = np.where(a & ~b)[0][:2500], np.where(b & ~a)[0][:2500]
    if len(w1) < 200:
        w1 = np.where(a)[0][:2500]
    p = prior(
        [Rows(R.iloc[w1])] + ([Rows(R.iloc[w2], True)] if len(w2) >= 100 and len(w2) > 0.3 * len(w1) else [])
    )
    F = table(Rows(D), p)
    v = _v(D, 'f14')
    a, b = off(v, U14) < 0.12 + 1.5e-2 * np.abs(v), off(v, O14) < 0.2 + 1.5e-2 * np.abs(v)
    i = np.where(b)[0]
    if len(w2) >= 100 and len(w2) > 0.3 * len(w1) and len(i):
        G = table(Rows(D.iloc[i], True), p)
        G.index = i
        G['a17_all'] -= 3.0 * a[i]
        u = ~a[i] | (G.a17_all.values > F.a17_all.values[i])
        F.loc[i[u]] = G[u]
    return F.astype(np.float32)
