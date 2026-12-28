"""T14: all columns of arith14.py unchanged, new ones for a third hidden series Z of the same N items (the first column = b_all, the evidence of all checks together):
  f01 = excess kurtosis of Z (bias corrected, 4 decimals; smallest value -6 for N = 4, largest value N : 97 % of the real rows keep the limits of their N), f09 = standard deviation of Z (rounded to whole numbers), Z = multiples of ten
  N = 4: f01 and f09 fit a list of multiples of ten in 85 % of the real rows, by chance 2 % (sd up to 600) .. 20 % (sd up to 2000); N = 5 the same up to sd 400
  z_own  log ratio (lists that give both numbers / lists that give the sd and nearly the kurtosis) for the listed N, z_4, z_5 for N = 4, 5 whatever the listed N, z_inf information of the test for the listed N
  k_den  log density of the kurtosis given N (reference rows) , k_rat against the density over all N , k_out distance outside the limits, k_lim closeness to the limit N
  j_own  the same kind of log ratio for f02 (change of the mean between the two parts of X) and f03 (skewness of X) TOGETHER for N = 7 .. 12 (arith14 has it up to 6): the skewness fits the two sums in 94-100 % of the real rows, median ratio 65, 21, 7 for N = 7, 8, 9 ; j_miss no list , j_no f02 impossible for N
  g_*    log density of the other statistics given N against all N (skewness limits +- sqrt N)
  b_*    all checks (f02, f03, f04, f07, f01, f09) in one mixture over the hidden count N = 3 .. 60 per category; skewness of longer lists (N up to 30) through whole sums of squares and cubes ; b_d, b_s, b_o distance to the listed count, b_same.. do two parts mean the same N
feats(R, D): fitted parts from R only
The older part (columns a14_all .. a14_cown), its description:
T14: every row summarises series of the same N items (N = listed count f08 + 1 in the main category; in the others N is hidden and has to be summed out).
  X = whole numbers (level about 45): f02 = mean of the second part / mean of the first part - 1 (6 decimals; the first part has the extra item when N is odd) = whole number / whole number with a denominator that belongs to N;  f03 = skewness of X (4 decimals): only few values are possible for N = 3 .. 6
  Y = whole numbers (-50 .. 50): f04 = first quartile (multiple of 1, .5 or .25 depending on N), f07 = skewness of Y (5 decimals, few values possible for N = 3 .. 5; for N = 4 the same numbers give the fraction of the quartile)
  f05 <= f10 always;  their decimals depend on the category (f06).
feats(R, D): log ratios possible values under the rule / free values on the same grid.  Fitted on the reference rows R: level and spread of the hidden numbers, share of rows that follow the listed count per category, distribution of a hidden N."""

import numpy as np, pandas as pd, numba as nb
from math import comb, factorial

G = dict(
    f01=(0.121034, 0.0000086678),
    f02=(0.0494204, 0.0000143884),
    f07=(-0.3891674, 0.0000123951),
    f05=(-0.6289024, 0.0000793031),
    f10=(-0.6826581, 0.0000740912),
    f09=(-1.0777528, 0.0000546556),
)
SK = (-0.9177257, 1.0344913)
Q4 = (0.12796, 0.0711375)
N8 = (-0.469447, 0.02356141)
NS = np.arange(3, 61)
LV = np.arange(5, 140)
SG = np.exp(np.linspace(np.log(0.7), np.log(60), 14))
RX = {3: 60, 4: 60, 5: 36, 6: 22}
RY = {3: 100, 4: 100, 5: 60}


def dec(D):
    v = lambda c: D[c].values.astype(float)
    K = {c: np.rint((v(c) - z) / u).astype(np.int64) for c, (z, u) in G.items()}
    K['n'] = np.maximum(np.rint((v('f08') - N8[0]) / N8[1]).astype(int) + 1, 1)
    K['sk'] = np.rint((v('f03') - SK[0]) / SK[1] * 1e4).astype(np.int64)
    K['q'] = np.rint((v('f04') - Q4[0]) / Q4[1] * 4).astype(np.int64)
    K['c'] = D.f06.values
    return K


def shapes(N, R):
    P = np.zeros((1, 1), np.int16)
    for _ in range(N - 1):
        m = R + 1 - P[:, -1]
        i = np.repeat(np.arange(len(P)), m)
        o = np.arange(len(i)) - np.repeat(np.cumsum(m) - m, m)
        P = np.c_[P[i], (P[i, -1] + o).astype(np.int16)]
    P = P[P[:, -1] > 0]
    t = np.ones(len(P))
    run = np.ones(len(P))
    for j in range(1, N):
        run = np.where(P[:, j] == P[:, j - 1], run + 1, 1)
        t *= run
    return P, factorial(N) / t


def subsums(P, N, n2):
    """counts of the sums of n2 of the N numbers, as sorted table (rows x C(N, n2))"""
    import itertools

    return np.sort(
        np.column_stack([P[:, list(c)].sum(1) for c in itertools.combinations(range(N), n2)]), 1
    ).astype(np.int32)


class Lat:
    """skewness of N whole numbers: all shapes sorted by the rounded value"""

    def __init__(s, N, R, dc):
        P, mu = shapes(N, R)
        X = P.astype(float)
        d = X - X.mean(1, keepdims=True)
        s2 = (d**2).sum(1)
        g = (d**3).sum(1) / N / (s2 / N) ** 1.5 * np.sqrt(N * (N - 1)) / (N - 2)
        c = np.rint(g * dc).astype(np.int64)
        o = np.argsort(c, kind='stable')
        s.N = N
        s.c, s.P = c[o], P[o]
        s.D = (
            mu[:, None]
            * (2 * np.pi * SG[None] ** 2) ** (-(N - 1) / 2)
            * N**-0.5
            * np.exp(-s2[:, None] / 2 / SG[None] ** 2)
        )[o]
        s.cum = np.vstack([np.zeros(len(SG)), np.cumsum(s.D, 0)])
        s.tot = np.minimum(s.cum[-1], 1)
        s.W = int(dc * 0.06)

    def find(s, k):
        return np.searchsorted(s.c, k), np.searchsorted(s.c, k, side='right')

    def smooth(s, k, q):
        a, b = np.searchsorted(s.c, k - s.W), np.searchsorted(s.c, k + s.W, side='right')
        return np.maximum((s.cum[b] - s.cum[a]) @ q / (2 * s.W + 1), 1e-9)


_C = {}


def lat(kind):
    if kind not in _C:
        _C[kind] = {N: Lat(N, R, 1e4 if kind == 'X' else 1e5) for N, R in (RX if kind == 'X' else RY).items()}
    return _C[kind]


def spread(kind, col, n):
    """mixture over the sd of the hidden numbers, from the reference rows with N = 4, 5"""
    H = []
    for N in (4, 5):
        L = lat(kind)[N]
        i = n == N
        a, b = L.find(col[i])
        h = L.cum[b] - L.cum[a]
        H.append((h / np.maximum(L.smooth(col[i], np.ones(len(SG)) / len(SG))[:, None], 1e-9))[b > a])
    H = np.vstack(H)
    p = np.ones(len(SG)) / len(SG)
    if len(H) < 8:
        return p
    for _ in range(60):
        r = H * p
        r /= r.sum(1, keepdims=True) + 1e-300
        p = r.sum(0) + 0.3
        p /= p.sum()
    return p


@nb.njit(cache=True)
def ratio2(k, N, pl):
    """f02 = k / 1e6 for N items: sum over the possible sums S1 of the first part, P(S1) * [S2 whole] / P(S2 whole by chance)"""
    n1 = (N + 1) // 2
    n2 = N - n1
    r = 1 + k / 1e6
    s = 0.0
    for S1 in range(5 * n1, 139 * n1):
        x = S1 * n2 / n1
        y = r * x
        t = x * 0.51e-6
        if abs(y - np.rint(y)) <= t + 1e-9:
            s += pl[int(S1 / n1 + 0.5) - 5] / n1 / (2 * t)
    return s


@nb.njit(cache=True)
def joint(k, N, pl, a, b, w, sg, T):
    """f02 and f03 of the same N numbers: shapes a..b (weights w, sums sg, subset sums T) with the possible sums S1, S2"""
    n1 = (N + 1) // 2
    n2 = N - n1
    r = 1 + k / 1e6
    s = 0.0
    for S1 in range(5 * n1, 139 * n1):
        x = S1 * n2 / n1
        y = r * x
        S2 = np.rint(y)
        if abs(y - S2) <= x * 0.51e-6 + 1e-9:
            S = S1 + int(S2)
            p = pl[int(S / N + 0.5) - 5] if S < 139 * N and S >= 5 * N else 1e-5
            for j in range(a, b):
                if (S - sg[j]) % N == 0:
                    t = int(S2) - n2 * ((S - sg[j]) // N)
                    m = 0
                    for u in range(T.shape[1]):
                        m += T[j, u] == t
                    s += w[j] * p * m / T.shape[1]
    return s


def all2(k, Ns, pl):
    u, j = np.unique(k, return_inverse=True)
    o = np.empty((len(u), len(Ns)))
    for a, N in enumerate(Ns):
        o[:, a] = _vec2(u, int(N), pl)
    return o[j]


@nb.njit(cache=True)
def _vec2(u, N, pl):
    o = np.empty(len(u))
    for i in range(len(u)):
        o[i] = ratio2(u[i], N, pl)
    return o


def level(k, n):
    """distribution of the level of X from rows with a known N"""
    I = []
    J = []
    W = []
    m = 0
    for r, N in zip(k, n):
        n1 = (N + 1) // 2
        n2 = N - n1
        S = np.arange(5 * n1, 139 * n1)
        x = S * n2 / n1
        y = (1 + r / 1e6) * x
        ok = np.abs(y - np.rint(y)) <= x * 0.51e-6 + 1e-9
        if ok.any() and r != 0:
            j = (S[ok] / n1 + 0.5).astype(int) - 5
            I.append(np.full(len(j), m))
            J.append(j)
            W.append(1 / (1.02e-6 * x[ok]) / n1)
            m += 1
    I, J, W = map(np.concatenate, (I, J, W))
    g = np.exp(-0.5 * ((LV[:, None] - LV[None]) / 1.5) ** 2)
    g /= g.sum(0)
    p = np.ones(len(LV)) / len(LV)
    for _ in range(50):
        r = W * p[J]
        r /= np.bincount(I, r, m)[I] + 1e-300
        p = g @ np.bincount(J, r, len(LV)) + 0.02
        p /= p.sum()
    return p


class Model:
    def __init__(s, R):
        K = dec(R)
        s.nr = K['n']
        vc = pd.Series(K['c']).value_counts()
        s.main = vc.index[0]
        m = (K['c'] == s.main) & (K['n'] >= 3) & (K['n'] <= 20)
        s.pl = level(K['f02'][m][:700], K['n'][m][:700])
        m2 = m & (K['n'] <= 5)
        s.qx = spread('X', K['sk'][m2], K['n'][m2])
        s.qy = spread('Y', K['f07'][m2], K['n'][m2])
        s.pl2 = 0.6 * s.pl + 0.4 / len(LV)
        f = K['q'] % 4
        s.fr = np.full((len(NS), 4), 0.25)
        g = K['c'] == s.main
        for a, N in enumerate(NS):
            i = g & (K['n'] % 4 == N % 4) & (np.abs(np.log(K['n'] / N)) < 0.35)
            c = np.bincount(f[i], minlength=4) + 0.0
            pr = (
                np.array([1, 0.02, 0.02, 0.02])
                if N % 4 == 1
                else np.array([1, 0.02, 1, 0.02]) if N % 4 == 3 else np.ones(4)
            )
            s.fr[a] = (c + 4 * pr / pr.sum()) / (c.sum() + 4)
        i = (K['c'] == s.main) & (K['n'] >= 3) & (K['n'] <= 9)
        y = np.abs(K['f02'][i]) / 1e6 * np.sqrt(K['n'][i])
        s.wr = [
            (N, float(max(np.quantile(y, 0.6) if len(y) > 9 else 0.15, 1e-3) / np.sqrt(N)))
            for N in (3, 4, 5, 6)
        ]
        X, Y, _ = s.parts(K)
        J = X * Y
        s.pi = {}
        n = K['n']
        h = np.where(n <= 60, J[np.arange(len(n)), np.clip(n - 3, 0, len(NS) - 1)], 1.0)
        h[n < 3] = 0
        for c in vc.index:
            i = np.where(K['c'] == c)[0][:1500]
            w = np.array([0.6, 0.3, 0.1])
            p = 1 / NS
            p = p / p.sum()
            g = np.exp(-0.5 * ((np.log(NS)[:, None] - np.log(NS)[None]) / 0.25) ** 2)
            g /= g.sum(0)
            L = J[i]
            hi = h[i]
            for _ in range(60):
                o = L @ p
                r = np.column_stack([w[0] * hi, w[1] * o, np.full(len(i), w[2])])
                z = r.sum(1, keepdims=True)
                r /= z
                w = r.sum(0) + np.array([0.6, 0.3, 0.1])
                w /= w.sum()
                q = ((L * p) / np.maximum(o, 1e-300)[:, None] * r[:, 1:2]).sum(0)
                p = g @ q + 0.3 / NS
                p /= p.sum()
            s.pi[c] = (w, p)

    def parts(s, K):
        """likelihood ratios of the X part (f02, f03) and of the Y part (f04, f07) for every N of NS"""
        nr = len(K['n'])
        X = all2(K['f02'], NS, s.pl2)
        X[:, :] = np.minimum(X, 1e5)
        f = K['q'] % 4
        Y = np.column_stack([s.fr[a][f] / 0.25 for a in range(len(NS))])
        P = {}
        P['x2'] = X.copy()
        P['q'] = Y.copy()
        P['x3'] = np.ones((nr, 4))
        P['y7'] = np.ones((nr, 3))
        r = K['f02'] / 1e6
        for N in RX:
            L = lat('X')[N]
            k = K['sk']
            a, b = L.find(k)
            w = L.D @ s.qx
            cw = np.r_[0, np.cumsum(w)]
            sm = L.smooth(k, s.qx)
            tot = float(L.tot @ s.qx)
            P['x3'][:, N - 3] = (cw[b] - cw[a]) / sm * tot + (1 - tot)
            n2 = N - (N + 1) // 2
            if not hasattr(L, 'T'):
                L.T = subsums(L.P, N, n2)
                L.s = L.P.sum(1).astype(np.int64)
            sc = s.wr[N - 3][1]
            fr = 0.75 * np.exp(-np.abs(r) / sc) / 2 / sc + 0.25 * np.exp(-np.abs(r) / sc / 4) / 8 / sc
            m = np.where((b > a) & (X[:, N - 3] > 0))[0]
            J = _vj(K['f02'], N, s.pl2, a, b, w, L.s, L.T, m) / (1e-6 * fr[m] * sm[m])
            Z = X[:, N - 3] * (1 - tot)
            Z[m] += np.minimum(J, 1e8) * tot
            X[:, N - 3] = Z
        for N in RY:
            L = lat('Y')[N]
            k = K['f07']
            a, b = L.find(k)
            w = L.D @ s.qy
            sm = L.smooth(k, s.qy)
            tot = float(L.tot @ s.qy)
            cw = np.r_[0, np.cumsum(w)]
            P['y7'][:, N - 3] = (cw[b] - cw[a]) / sm * tot + (1 - tot)
            fs = (3 * L.P[:, 1]) % 4 if N == 4 else 2 * (L.P[:, 1] % 2) if N == 3 else np.zeros(len(L.P), int)
            o = np.zeros(nr)
            for h in range(4):
                c = np.r_[0, np.cumsum(w * (fs == h))]
                i = f == h
                o[i] = (c[b] - c[a])[i]
            Y[:, N - 3] = o / sm / 0.25 * tot + (1 - tot) * Y[:, N - 3]
        return X, Y, P


@nb.njit(cache=True)
def _vj(k, N, pl, a, b, w, sg, T, m):
    o = np.empty(len(m))
    for i in range(len(m)):
        o[i] = joint(k[m[i]], N, pl, a[m[i]], b[m[i]], w, sg, T)
    return o


def old_(R, D):
    M = Model(R)
    K = dec(D)
    X, Y, P = M.parts(K)
    n = K['n']
    nr = len(n)
    f = {}
    lg = lambda v: np.log(np.maximum(v, np.exp(-6.0)))
    at = lambda Z: np.where((n >= 3) & (n <= 60), Z[np.arange(nr), np.clip(n - 3, 0, len(NS) - 1)], 1.0)
    w = np.array([M.pi.get(c, M.pi[M.main])[0] for c in K['c']])
    p = np.array([M.pi.get(c, M.pi[M.main])[1] for c in K['c']])
    mix = lambda Z: w[:, 0] * np.where(n < 3, 0, at(Z)) + w[:, 1] * (Z * p).sum(1) + w[:, 2]
    f['a14_all'] = lg(mix(X * Y))
    f['a14_x'] = lg(mix(X))
    f['a14_y'] = lg(mix(Y))
    f['a14_xn'] = lg(at(X))
    f['a14_yn'] = lg(at(Y))
    f['a14_2n'] = lg(at(P['x2']))
    f['a14_3n'] = lg(np.where((n >= 3) & (n <= 6), P['x3'][np.arange(nr), np.clip(n - 3, 0, 3)], 1))
    f['a14_qn'] = lg(at(P['q']))
    f['a14_7n'] = lg(np.where((n >= 3) & (n <= 5), P['y7'][np.arange(nr), np.clip(n - 3, 0, 2)], 1))
    pr = 1 / NS / np.sum(1 / NS)
    f['a14_xany'] = lg((X * pr).sum(1))
    f['a14_yany'] = lg((Y * pr).sum(1))
    f['a14_xcut'] = f['a14_xn'] - f['a14_xany']
    f['a14_ycut'] = f['a14_yn'] - f['a14_yany']
    f['a14_xy'] = f['a14_all'] - f['a14_x'] - f['a14_y']
    b = NS[(X * Y * pr).argmax(1)]
    f['a14_dn'] = np.clip(np.log(b / np.maximum(n, 1)), -2, 2)
    f['a14_ord'] = np.sign(K['f10'] - K['f05']) * 1.0
    f['a14_dec'] = ((K['f05'] % 10 == 0) * 1.0 + (K['f10'] % 10 == 0)) - 2.0 * (K['f05'] == 0) * (
        K['f10'] == 0
    )
    p0 = np.bincount(np.clip(M.nr, 0, 61), minlength=62)[3:61] + 1.0
    g = np.exp(-0.5 * ((np.log(NS)[:, None] - np.log(NS)[None]) / 0.15) ** 2)
    p0 = g @ (p0 / g.sum(0))
    p0 /= p0.sum()
    ln = np.log(NS / np.clip(n, 2, 90)[:, None])
    own = np.arange(nr), np.clip(n - 3, 0, len(NS) - 1)
    c60 = (n >= 3) & (n <= 60)
    ex = lambda Z: np.hstack([Z, np.ones((nr, len(NS) - Z.shape[1]))])
    L = {'2': P['x2'], '3': ex(P['x3']), 'q': P['q'], '7': ex(P['y7']), 'x': X, 'y': Y, 'a': X * Y}
    S = {}
    for c, Z in L.items():
        w = Z * p0 + 1e-12
        S[c] = w.sum(1)
        w /= S[c][:, None]
        f['a14_d' + c] = (w * np.minimum(np.abs(ln), 3)).sum(1)
        f['a14_s' + c] = (w * np.clip(ln, -3, 3)).sum(1)
        f['a14_o' + c] = np.where(c60, w[own], -0.1)
    for c, d in (
        ('2', '3'),
        ('2', 'q'),
        ('2', '7'),
        ('3', '7'),
        ('3', 'q'),
        ('q', '7'),
        ('x', 'y'),
        ('2', 'y'),
        ('3', 'y'),
    ):
        f['a14_same' + c + d] = lg((L[c] * L[d] * p0 + 1e-12).sum(1) / S[c] / S[d])
    B = [np.log(np.maximum(L[c], 1e-3)) > 0.35 for c in ('2', '3', 'q', '7')]
    B = sum(b.astype(int) for b in B)
    f['a14_cbest'] = B.max(1) * 1.0
    f['a14_cown'] = np.where(c60, B[own], -1)
    return pd.DataFrame(f).astype(np.float32)


K1 = (8.66784960266e-06, 60000.0)
K9 = 5.46556455756e-05
Z1, Z9 = -0.74575097, -1.07775279


def codes(D):
    return (
        np.rint((D.f01.values.astype(float) - Z1) / K1[0] - K1[1]),
        np.rint((D.f09.values.astype(float) - Z9) / K9),
        np.maximum(np.rint((D.f08.values.astype(float) - N8[0]) / N8[1]).astype(int) + 1, 1),
    )


@nb.njit(cache=True)
def four(k0, s, t, w):
    """N = 4 whole numbers 0, p, q, r with sd within s +- t: weight of the lists with kurtosis k0 (in 1e-4) and within k0 +- w"""
    n0 = 0.0
    nw = 0.0
    R = int(2.0 * (s + t)) + 2
    lo = max(s - t, 0.0) ** 2 * 3
    hi = (s + t) ** 2 * 3
    for p in range(0, R + 1):
        for q in range(p, R + 1):
            B = 2 * q - (p + 2 * q) / 2.0
            C = p * p + 2.0 * q * q - (p + 2.0 * q) ** 2 / 4.0
            if C > hi:
                break
            d2 = B * B - 3.0 * (C - hi)
            if d2 < 0:
                continue
            c2 = (-B + np.sqrt(d2)) / 1.5
            d1 = B * B - 3.0 * (C - lo)
            c1 = (-B + np.sqrt(d1)) / 1.5 if d1 >= 0 else 0.0
            for c in range(max(int(np.ceil(c1 - 1e-9)), 0), int(np.floor(c2 + 1e-9)) + 1):
                r = q + c
                if r == 0:
                    continue
                m = (p + q + r) / 4.0
                e0 = m * m
                e1 = (p - m) ** 2
                e2 = (q - m) ** 2
                e3 = (r - m) ** 2
                S = e0 + e1 + e2 + e3
                k = 1.5 * (20 * (e0 * e0 + e1 * e1 + e2 * e2 + e3 * e3) / (S * S) - 9) * 1e4
                kr = np.rint(k)
                if abs(kr - k0) <= w:
                    f = 1.0
                    if p == 0:
                        f /= 2
                    if q == p:
                        f /= 2
                    if c == 0:
                        f /= 2
                    if p == 0 and q == 0:
                        f /= 1.5
                    if q == p and c == 0:
                        f /= 1.5
                    nw += f
                    if kr == k0:
                        n0 += f
    return n0, nw


@nb.njit(cache=True)
def five(k0, s, t, w):
    n0 = 0.0
    nw = 0.0
    R = int(2.24 * (s + t)) + 2
    lo = max(s - t, 0.0) ** 2 * 4
    hi = (s + t) ** 2 * 4
    for o in range(0, R + 1):
        for p in range(o, R + 1):
            for q in range(p, R + 1):
                T = o + p + 2.0 * q
                C = o * o + p * p + 2.0 * q * q - T * T / 5
                B = 2 * q - 2 * T / 5
                if C > hi:
                    break
                d2 = B * B - 3.2 * (C - hi)
                if d2 < 0:
                    continue
                c2 = (-B + np.sqrt(d2)) / 1.6
                d1 = B * B - 3.2 * (C - lo)
                c1 = (-B + np.sqrt(d1)) / 1.6 if d1 >= 0 else 0.0
                for c in range(max(int(np.ceil(c1 - 1e-9)), 0), int(np.floor(c2 + 1e-9)) + 1):
                    r = q + c
                    if r == 0:
                        continue
                    m = (o + p + q + r) / 5.0
                    S = 0.0
                    F = 0.0
                    for v in (0, o, p, q, r):
                        e = (v - m) ** 2
                        S += e
                        F += e * e
                    k = 4 / 6.0 * (6 * (5 * F / (S * S) - 3) + 6) * 1e4
                    kr = np.rint(k)
                    if abs(kr - k0) <= w:
                        f = 1.0
                        run = 1
                        for a, b in ((0, o), (o, p), (p, q), (q, r)):
                            if a == b:
                                run += 1
                                f /= run
                            else:
                                run = 1
                        nw += f
                        if kr == k0:
                            n0 += f
    return n0, nw


@nb.njit(cache=True)
def scan(k, s, use, five_, w):
    o = np.zeros((len(k), 2))
    for i in range(len(k)):
        if use[i]:
            o[i] = five(k[i], s[i] / 10, 0.05001, w) if five_ else four(k[i], s[i] / 10, 0.05001, w)
    return o


def ev(k, s, N):
    """ratio hits / expected (1 = no information), expected number of lists per cell"""
    top = 1500.0 if N == 4 else 350.0
    use = (s > 0) & (s <= top) & (k >= (-60000 if N == 4 else -33334)) & (k <= N * 1e4)
    W = 300
    o = scan(k, s, use, N == 5, W)
    x = o[:, 1] / np.minimum(
        2 * W + 1.0,
        np.maximum(np.minimum(k + W, N * 1e4) - np.maximum(k - W, -60000 if N == 4 else -33334) + 1, 1),
    )
    e = np.maximum(x, 2e-3)
    return np.where(use, np.minimum(o[:, 0] / e, 400.0), 1.0), np.where(use, np.minimum(e * 24, 1.0), 1.0)


RH = {5: 24, 6: 24, 7: 23, 8: 20, 9: 16, 10: 14, 11: 12, 12: 10}
_H = {}


def half(m, R):
    """sorted lists of m whole numbers (smallest 0, range <= R): sum mod m, 2nd and 3rd power sums about the mean, number of orders; equal ones merged"""
    if (m, R) in _H:
        return _H[m, R]
    P = np.zeros((1, 1), np.int16)
    for _ in range(m - 1):
        k = R + 1 - P[:, -1]
        i = np.repeat(np.arange(len(P)), k)
        o = np.arange(len(i)) - np.repeat(np.cumsum(k) - k, k)
        P = np.c_[P[i], (P[i, -1] + o).astype(np.int16)]
    t = np.ones(len(P))
    run = np.ones(len(P))
    for j in range(1, m):
        run = np.where(P[:, j] == P[:, j - 1], run + 1, 1)
        t *= run
    X = P.astype(float)
    q = X.sum(1)
    d = X - (q / m)[:, None]
    w = np.prod(np.arange(1, m + 1)) / t
    k = np.column_stack([q % m, np.rint((d**2).sum(1) * m), np.rint((d**3).sum(1) * m * m)]).astype(np.int64)
    u, j = np.unique(k, axis=0, return_inverse=True)
    w = np.bincount(j.ravel(), w)
    o = np.argsort(u[:, 0], kind='stable')
    u, w = u[o], w[o]
    st = np.searchsorted(u[:, 0], np.arange(m + 1))
    _H[m, R] = (st.astype(np.int64), u[:, 1] / m, u[:, 2] / m / m, w)
    return _H[m, R]


@nb.njit(cache=True)
def pair(sk, S1, S2, m1, m2, s1, p1, q1, w1, s2, p2, q2, w2, isg, qs, w):
    N = m1 + m2
    M = (S1 + S2) / N
    a = S1 / m1 - M
    b = S2 / m2 - M
    c2 = m1 * a * a + m2 * b * b
    c3 = m1 * a**3 + m2 * b**3
    f = np.sqrt(N * (N - 1.0)) / (N - 2) * np.sqrt(N * 1.0) * 1e4
    n0 = 0.0
    nw = 0.0
    r1 = S1 % m1
    r2 = S2 % m2
    for i in range(s1[r1], s1[r1 + 1]):
        A2 = p1[i] + c2
        A3 = q1[i] + 3 * a * p1[i] + c3
        for j in range(s2[r2], s2[r2 + 1]):
            e2 = A2 + p2[j]
            if e2 <= 0:
                continue
            g = (A3 + q2[j] + 3 * b * p2[j]) / (e2 * np.sqrt(e2)) * f
            if abs(g - sk) <= w + 0.5:
                v = 0.0
                for k in range(len(isg)):
                    v += qs[k] * np.exp(-e2 * isg[k])
                v *= w1[i] * w2[j]
                nw += v
                if abs(g - sk) <= 0.5001:
                    n0 += v
    return n0, nw


def joint_h(K, N, pl, qx, idx, w=150):
    """ratio (lists with this skewness and sums / lists with these sums and nearly this skewness) for the rows idx; -1 = f02 impossible"""
    n1 = (N + 1) // 2
    n2 = N - n1
    H1, H2 = half(n1, RH[N]), half(n2, RH[N])
    isg = 1 / (2 * SG**2)
    qs = qx / SG ** (N - 1)
    o = np.full(len(K['n']), -1.0)
    S = np.arange(5 * n1, 139 * n1)
    x = S * n2 / n1
    lv = pl[np.clip((S / n1 + 0.5).astype(int) - 5, 0, len(pl) - 1)] / x
    for r in idx:
        if K['f02'][r] == 0:
            cs = [(c, c, 1.0) for c in range(200 * n1, 201 * n1)] if n1 == n2 else [(200 * n1, 200 * n2, 1.0)]
        else:
            y = (1 + K['f02'][r] / 1e6) * x
            a = np.flatnonzero(np.abs(y - np.rint(y)) <= x * 0.51e-6 + 1e-9)
            if not len(a):
                continue
            a = a[np.argsort(-lv[a])[:4]]
            a = a[lv[a] >= 0.05 * lv[a[0]]]
            cs = [(int(S[j]), int(np.rint(y[j])), lv[j]) for j in a]
        n0 = nw = 0.0
        for S1, S2, l in cs:
            u, v = pair(K['sk'][r], S1, S2, n1, n2, *H1, *H2, isg, qs, w)
            n0 += l * u
            nw += l * v
        o[r] = min(n0 / (nw / (2 * w + 1)), 300.0) if nw > 0 else 0.0
    return o


@nb.njit(cache=True)
def moments(sk, f2, n1, n2, pl, tb, dE, top, tail):
    """for every row: ratio possible / expected (sum of squares = S mod 2, sum of cubes = S mod 6 whole) for the skewness of N = n1 + n2 numbers whose part sums give f02; -1 = f02 impossible"""
    N = n1 + n2
    f = np.sqrt(N * (N - 1.0)) / (N - 2) * np.sqrt(N * 1.0) * 1e4
    o = np.full(len(sk), -1.0)
    ns = 94 * n1
    for r in range(len(sk)):
        h = 0.0
        e = 0.0
        y1 = 1 + f2[r] / 1e6
        zero = f2[r] == 0
        cnt = 0
        for S1 in range(5 * n1, ns if not zero else 5 * n1 + n1):
            x = S1 * n2 / n1
            y = y1 * x
            S2 = np.rint(y)
            if abs(y - S2) > x * 0.51e-6 + 1e-9:
                continue
            l = pl[min(max(int(S1 / n1 + 0.5) - 5, 0), len(pl) - 1)] / x if not zero else 1.0
            cnt += 1
            S = S1 + S2
            M = S / N
            a = S1 / n1 - M
            b = S2 / n2 - M
            c2 = n1 * a * a + n2 * b * b
            Q0 = S * S / N
            Q = np.ceil(Q0 + c2 - 1e-9)
            if (Q - S) % 2 != 0:
                Q += 1
            while Q - Q0 <= top:
                E = Q - Q0
                if E > 1e-6:
                    v = l * tb[int(E / dE)]
                    u = E * np.sqrt(E) / f
                    z = 3 * M * Q - 2 * N * M**3 - S
                    c0 = np.ceil(((sk[r] - 0.5) * u + z) / 6 - 1e-9)
                    c1 = np.floor(((sk[r] + 0.5) * u + z) / 6 + 1e-9)
                    if c1 >= c0:
                        h += v * (c1 - c0 + 1)
                    e += v * u / 6
                Q += 2
            h += l * tail
            e += l * tail
        if cnt:
            o[r] = min(h / e, 300.0) if e > 0 else 1.0
    return o


def momtab(K, pl, qx, X):
    """the ratios for N = 7 .. 30 (1 = no information), rows x NS; only where f02 is possible"""
    o = np.ones((len(K['n']), len(NS)))
    isg = 1 / (2 * SG**2)
    for N in range(7, 31):
        i = np.flatnonzero(X[:, N - 3] > 0)
        n1 = (N + 1) // 2
        top = (N - 1) * 100.0
        dE = 0.02 if N < 12 else 0.05
        E = (np.arange(int(top / dE) + 3) + 0.5) * dE
        lt = np.array([(qx / SG ** (N - 1) * np.exp(-e * isg)).sum() for e in E[::10]])
        lt = np.exp(np.interp(E, E[::10], np.log(lt + 1e-300))) * E ** ((N - 3) / 2.0 - 1.5)
        lt /= lt.max()
        te = np.arange((N - 1) * 42.0, top, 2.0)
        tail = (
            (np.interp(te, E, lt) * te**1.5).sum()
            / (np.sqrt(N * (N - 1.0)) / (N - 2) * np.sqrt(N * 1.0) * 1e4)
            / 6
        )
        if len(i):
            v = moments(
                K['sk'][i].astype(float),
                K['f02'][i].astype(float),
                n1,
                N - n1,
                pl,
                lt,
                dE,
                (N - 1) * 42.0,
                tail,
            )
            o[i, N - 3] = np.where(v < 0, 1.0, v)
    return o


def low(N):
    a = np.arange(1, N // 2 + 1) / N
    g = ((1 - 3 * a * (1 - a)) / (a * (1 - a))).min() - 3
    return (N - 1) / ((N - 2) * (N - 3)) * ((N + 1) * g + 6)


LOW = np.array([0, 0, 0, 0] + [low(N) for N in range(4, 401)])


def feats(R, D):
    F = old_(R, D)
    f = {}
    lg = lambda v: np.log(np.maximum(v, 1e-3))
    (kr, sr, nr), (kq, sq_, nq) = codes(R), codes(D)
    a4, e4 = ev(kq, sq_, 4)
    a5, e5 = ev(kq, sq_, 5)
    r4, x4 = ev(kr, sr, 4)
    r5, x5 = ev(kr, sr, 5)
    u = (nr == 4) & (x4 < 0.3)
    w = np.clip((np.sum(r4[u] > 0) + 3) / (u.sum() + 4), 0.5, 0.97)
    own = np.where(nq == 4, a4, np.where(nq == 5, a5, 1.0))
    inf = np.where(nq == 4, e4, np.where(nq == 5, e5, 1.0))
    f['z_own'] = lg(w * own + 1 - w)
    f['z_4'] = lg(0.8 * a4 + 0.2)
    f['z_5'] = lg(0.8 * a5 + 0.2)
    f['z_inf'] = -np.log(np.maximum(inf, 1e-3))
    f['z_miss'] = ((own == 0) & (inf < 0.3)) * 1.0
    f['z_not'] = np.where((nq != 4) & (e4 < 0.2), a4 > 0, 0) * 1.0

    def T(k, n):
        n = np.clip(n, 4, 400)
        l = LOW[n]
        t = (k / 1e4 - l) / (n - l)
        return np.log((np.clip(t, 0, 1) + 0.02) / (1.02 - np.clip(t, 0, 1))), (n - l)

    ok = (nr >= 4) & (kr / 1e4 <= nr + 1e-3)
    U, _ = T(kr[ok], nr[ok])
    ln = np.log(nr[ok])
    G = np.linspace(-4.2, 4.2, 85)
    nn = np.unique(np.clip(nq, 4, 400))
    den = {}
    for n in nn:
        h = np.exp(-0.5 * ((ln - np.log(n)) / 0.18) ** 2)
        K = np.exp(-0.5 * ((G[:, None] - U[None]) / 0.3) ** 2) @ h
        K = K + 0.02 * h.sum() * np.exp(-0.5 * (G / 2.0) ** 2)
        den[n] = np.log(K / (K.sum() * (G[1] - G[0])))

    def lp(k, n):
        o = np.zeros(len(k))
        n = np.clip(n, 4, 400)
        for m in np.unique(n):
            i = n == m
            u, sp = T(k[i], n[i])
            t = np.clip((k[i] / 1e4 - LOW[m]) / sp, 0, 1)
            o[i] = np.interp(u, G, den[m]) + np.log((1 / (t + 0.02) + 1 / (1.02 - t)) / sp)
        return o

    pn = np.array([np.exp(-0.5 * ((ln - np.log(n)) / 0.05) ** 2).sum() + 0.3 for n in nn])
    pn /= pn.sum()
    al = np.zeros(len(kq))
    for n, p in zip(nn, pn):
        out = (kq / 1e4 > n + 1e-3) | (kq / 1e4 < LOW[n] - 1e-3)
        al += p * np.where(out, 0, np.exp(np.minimum(lp(kq, np.full(len(kq), n)), 6)))
    n4 = np.clip(nq, 4, 400)
    out = np.maximum(np.maximum(kq / 1e4 - n4, LOW[n4] - kq / 1e4), 0)
    l = lp(kq, nq)
    f['k_den'] = np.where(out > 1e-3, -6.0, np.minimum(l, 6))
    f['k_rat'] = np.where(out > 1e-3, -4.0, np.minimum(l, 6) - np.log(al + 1e-4))
    f['k_out'] = np.minimum(out, 3.0)
    f['k_lim'] = -np.log10(np.clip(n4 - kq / 1e4, 1e-4, 10.0))
    f['k_whole'] = ((kq == n4 * 1e4) | (np.abs(kq - np.rint(kq / 1e4) * 1e4) < 0.5) & (kq >= 3.9e4)) * 1.0
    for c in ('k_den', 'k_rat', 'k_out', 'k_lim'):
        f[c] = np.where(nq < 4, 0.0, f[c])
    KR, KQ = dec(R), dec(D)
    lr_ = np.log(np.clip(nr, 2, 400))
    lq = np.log(np.clip(nq, 2, 400))
    sq = lambda K, n: dict(
        sx=(K['sk'] / 1e4) / np.sqrt(np.clip(n, 3, 400)),
        sy=(K['f07'] / 1e5) / np.sqrt(np.clip(n, 3, 400)),
        ch=np.arcsinh(K['f02'] / 1e6 * np.sqrt(np.clip(n, 2, 400)) * 8),
        qy=K['q'] / 4 / 20.0,
        sz=np.log1p(np.maximum(np.where(K['n'] > 0, K['s9'], 0), 0)) / 2,
        w5=np.log(np.maximum(K['f05'], 1) + 0.0) / 2,
        w0=np.log(np.maximum(K['f10'], 1) + 0.0) / 2,
    )
    KR['s9'], KQ['s9'] = sr, sq_
    A_, B_ = sq(KR, nr), sq(KQ, nq)
    tot = 0
    for c in A_:
        a, b = A_[c].astype(float), np.clip(B_[c].astype(float), A_[c].min() - 0.3, A_[c].max() + 0.3)
        h = np.clip(
            1.06
            * min(a.std(), np.subtract(*np.percentile(a, [75, 25])) / 1.34 + 0.02)
            * len(a) ** -0.2
            * 1.2,
            0.02,
            1,
        )
        g = np.linspace(a.min() - 0.4, a.max() + 0.4, 160)
        K = np.exp(-0.5 * ((g[:, None] - a[None]) / h) ** 2)
        un = np.unique(lq)
        raw = {}
        free = c in ('sx', 'sy', 'ch')
        base = K.mean(1) + 1e-3
        dn = np.array(
            [
                K @ np.exp(-0.5 * ((lr_ - v) / 0.22) ** 2) / np.exp(-0.5 * ((lr_ - v) / 0.22) ** 2).sum()
                for v in un
            ]
        )
        dn = 0.97 * dn + 0.03 * base[None]
        x = a * np.sqrt(np.clip(nr, 3, 400)) if free else a
        j = np.searchsorted(un, lq)
        y = np.empty(len(b))
        for i, v in enumerate(un):
            k = j == i
            y[k] = np.interp(b[k], g, dn[i])
        if free:
            xq = b * np.sqrt(np.clip(nq, 3, 400))
            gm = np.linspace(x.min() - 0.5, x.max() + 0.5, 300)
            hx = np.clip(1.06 * x.std() * len(x) ** -0.2 * 0.8, 0.02, 2)
            m = np.exp(-0.5 * ((gm[:, None] - x[None]) / hx) ** 2).mean(1) / hx * h + 1e-3
            al_ = np.interp(xq, gm, m) * np.sqrt(np.clip(nq, 3, 400))
        else:
            al_ = np.interp(b, g, base)
        f['g_' + c] = np.clip(np.log(y + 1e-4) - np.log(al_ + 1e-4), -5, 4)
        tot = tot + f['g_' + c]
    f['g_sum'] = tot
    f['g_skx'] = (np.abs(B_['sx']) > 1.0005) * 1.0
    f['g_sky'] = (np.abs(B_['sy']) > 1.0005) * 1.0
    M = Model(R)
    JN = np.ones(len(nq))
    JQ = np.ones(len(nq))
    best = np.zeros(len(nq))
    nb_ = np.zeros(len(nq))
    for N in range(7, 13):
        i = np.flatnonzero(nq == N)
        v = joint_h(KQ, N, M.pl2, M.qx, i)
        JN[i] = np.where(v[i] < 0, 1.0, v[i])
        JQ[i] = v[i]
    f['j_own'] = np.log(0.96 * JN + 0.04)
    f['j_miss'] = ((JN == 0) & (JQ >= 0)) * 1.0
    f['j_no'] = ((nq >= 7) & (nq <= 12) & (JQ < 0)) * 1.0
    tot = f['j_own']

    def table(K, k, s, n, own, r4, r5):
        """likelihood ratios for every N: X part with the joint checks, Y part, Z part (limits and density of the kurtosis, lists of multiples of ten)"""
        X, Y, P = M.parts(K)
        X = X * (0.96 * momtab(K, M.pl2, M.qx, X) + 0.04) if own is None else X
        if own is not None:
            T = momtab(K, M.pl2, M.qx, X)
            for N, v in own.items():
                j = np.flatnonzero(v >= 0)
                T[j, N - 3] = v[j]
            X = X * (0.96 * T + 0.04)
        Z = np.ones((len(n), len(NS)))
        for a, N in enumerate(NS):
            if N < 4:
                Z[:, a] = 0.3
                continue
            out = (k / 1e4 > N + 1e-3) | (k / 1e4 < LOW[N] - 1e-3)
            Z[:, a] = np.where(out, 0.02, np.exp(np.clip(lp2(k, N), -4, 3)))
        Z[:, 1] *= w * r4 + 1 - w
        Z[:, 2] *= w * r5 + 1 - w
        return X, Y, Z, P

    ln4 = np.log(np.clip(nr[ok], 4, 400))
    D2 = {}
    for N in NS[1:]:
        h = np.exp(-0.5 * ((ln4 - np.log(N)) / 0.18) ** 2)
        K_ = np.exp(-0.5 * ((G[:, None] - U[None]) / 0.3) ** 2) @ h
        K_ = K_ + 0.02 * h.sum() * np.exp(-0.5 * (G / 2.0) ** 2)
        D2[N] = np.log(K_ / (K_.sum() * (G[1] - G[0])))
    kg = np.linspace(-6, 60, 3301)
    pm = np.zeros(len(kg))
    pw = np.array([np.exp(-0.5 * ((ln4 - np.log(N)) / 0.05) ** 2).sum() + 0.3 for N in NS[1:]])
    pw /= pw.sum()

    def lden(k, N):
        u, sp = T(k, np.full(len(k), N))
        t = np.clip((k / 1e4 - LOW[N]) / sp, 0, 1)
        return np.interp(u, G, D2[N]) + np.log((1 / (t + 0.02) + 1 / (1.02 - t)) / sp)

    for N, q in zip(NS[1:], pw):
        pm += q * np.where(
            (kg > N + 1e-3) | (kg < LOW[N] - 1e-3), 0, np.exp(np.minimum(lden(kg * 1e4, N), 6))
        )
    lp2 = lambda k, N: np.minimum(lden(k, N), 6) - np.log(np.interp(k / 1e4, kg, pm) + 1e-3)
    ownR = None
    XR_, YR, ZR, _ = table(KR, kr, sr, nr, ownR, r4, r5)
    own = {N: np.where(nq == N, JQ, -1.0) for N in range(7, 13)}
    XQ, YQ, ZQ, PQ = table(KQ, kq, sq_, nq, own, a4, a5)
    LR = XR_ * YR * ZR
    LQ = XQ * YQ * ZQ
    at = lambda Z, n: np.where(
        (n >= 3) & (n <= 60), Z[np.arange(len(n)), np.clip(n - 3, 0, len(NS) - 1)], 1.0
    )
    hr = at(LR, nr)
    hr[nr < 3] = 0
    g3 = np.exp(-0.5 * ((np.log(NS)[:, None] - np.log(NS)[None]) / 0.25) ** 2)
    g3 /= g3.sum(0)
    pi = {}
    for c in pd.unique(KR['c']):
        i = np.where(KR['c'] == c)[0]
        ww = np.array([0.6, 0.3, 0.1])
        p = 1 / NS
        p = p / p.sum()
        for _ in range(60):
            o = LR[i] @ p
            r = np.column_stack([ww[0] * hr[i], ww[1] * o, np.full(len(i), ww[2])])
            z = r.sum(1, keepdims=True)
            r /= z
            ww = r.sum(0) + np.array([0.6, 0.3, 0.1])
            ww /= ww.sum()
            q = ((LR[i] * p) / np.maximum(o, 1e-300)[:, None] * r[:, 1:2]).sum(0)
            p = g3 @ q + 0.3 / NS
            p /= p.sum()
        pi[c] = (ww, p)
    mc = pd.Series(KR['c']).value_counts().index[0]
    WQ = np.array([pi.get(c, pi[mc])[0] for c in KQ['c']])
    pQ = np.array([pi.get(c, pi[mc])[1] for c in KQ['c']])
    l6 = lambda v: np.log(np.maximum(v, np.exp(-6.0)))
    mix = lambda Z: WQ[:, 0] * np.where(nq < 3, 0, at(Z, nq)) + WQ[:, 1] * (Z * pQ).sum(1) + WQ[:, 2]
    f['b_all'] = l6(mix(LQ))
    f['b_x'] = l6(mix(XQ))
    f['b_z'] = l6(mix(ZQ))
    f['b_xz'] = l6(mix(XQ * ZQ))
    f['b_yz'] = l6(mix(YQ * ZQ))
    f['b_xn'] = l6(at(XQ, nq))
    f['b_zn'] = l6(at(ZQ, nq))
    f['b_syn'] = f['b_all'] - f['b_x'] - f['b_z'] - l6(mix(YQ))
    p0 = np.bincount(np.clip(nr, 0, 61), minlength=62)[3:61] + 1.0
    g4 = np.exp(-0.5 * ((np.log(NS)[:, None] - np.log(NS)[None]) / 0.15) ** 2)
    p0 = g4 @ (p0 / g4.sum(0))
    p0 /= p0.sum()
    lnn = np.log(NS / np.clip(nq, 2, 90)[:, None])
    c60 = (nq >= 3) & (nq <= 60)
    ix = np.arange(len(nq)), np.clip(nq - 3, 0, len(NS) - 1)
    SS = {}
    for c, Z in (('x', XQ), ('z', ZQ), ('a', LQ)):
        q = Z * p0 + 1e-12
        SS[c] = q.sum(1)
        q /= SS[c][:, None]
        f['b_d' + c] = (q * np.minimum(np.abs(lnn), 3)).sum(1)
        f['b_s' + c] = (q * np.clip(lnn, -3, 3)).sum(1)
        f['b_o' + c] = np.where(c60, q[ix], -0.1)
        f['b_i' + c] = (q * np.log(np.maximum(q, 1e-12) / p0)).sum(1)
    SS['y'] = (YQ * p0 + 1e-12).sum(1)
    for c, d, A, B in (('x', 'z', XQ, ZQ), ('y', 'z', YQ, ZQ), ('x', 'y', XQ, YQ)):
        f['b_same' + c + d] = l6((A * B * p0 + 1e-12).sum(1) / SS[c] / SS[d])
    G_ = pd.DataFrame(f)
    G_.columns = ['a14_' + c for c in G_.columns]
    G_.insert(0, 'a14_first', G_.a14_b_all.values)
    return pd.concat([G_, F.reset_index(drop=True)], axis=1).astype(np.float32)
