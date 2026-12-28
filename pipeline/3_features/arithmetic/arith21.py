"""T21 (library for T26 and T31): the number columns are summaries of n hidden items (n = f03 + 8).
  f12 = mean of whole numbers x (sum S), f14 = their skewness (adjusted, 5 decimals), f11 = their kurtosis (adjusted excess, 4): there must be a whole sum of squares Q with whole sums of cubes (= S mod 6) and fourth powers (= Q mod 12)
  f02, f10, f09 = c0 + c1*n + c2*j with whole j;  f05, f13 = a/n (5 and 6 decimals);  f04 = entropy (nats, 4 decimals) of the frequencies of K = f06 + 2 types among n items
All released real rows pass every check.  feats(R, D): zeros, steps and coefficients are constants of the released real rows, nothing is fitted per call; no labels, no row order.
Every check: + log(1/chance) when passed (at most 7), - 6 when failed, 0 when it cannot be made."""

import numpy as np, pandas as pd
from numba import njit

EMAX = 34


def _parts():
    """F = sum c*ln(c) of all ways to have e = n - K surplus items, e = 0..EMAX"""
    L = [None] * (EMAX + 1)
    for e in range(EMAX + 1):
        L[e] = [[] for _ in range(e + 1)]
    L[0] = [np.array([0.0])]
    g = lambda d: (d + 1) * np.log(d + 1.0)
    al = [np.array([0.0])]
    for e in range(1, EMAX + 1):
        o = [np.zeros(0)]
        for m in range(1, e + 1):
            r = e - m
            q = [L[r][k] for k in range(0, min(m, r) + 1)]
            o.append(np.concatenate(q) + g(m) if r > 0 else np.array([g(m)]))
        L[e] = [np.unique(np.round(a, 9)) if len(a) else a for a in o]
        al.append(np.unique(np.round(np.concatenate(o), 8)))
    P = np.zeros(EMAX + 2, np.int64)
    P[1:] = np.cumsum([len(a) for a in al])
    return np.concatenate(al), P


FV, FP = _parts()


@njit(cache=True)
def _hit(FV, a, b, F, w, W):
    """is a value of FV[a:b] within w of F; local density of cells of width 2w (window W)"""
    i = a + np.searchsorted(FV[a:b], F - w)
    h = i < b and FV[i] <= F + w
    l = a + np.searchsorted(FV[a:b], F - W)
    r = a + np.searchsorted(FV[a:b], F + W)
    return h, min(1.0, max(r - l, 0.3) * w / W)


@njit(cache=True)
def entropy(FV, FP, n, K, H, dec):
    """H rounded to dec decimals, K types known (K > 0) or not (K = 0)"""
    m = len(n)
    o = np.zeros(m)
    s = 10.0**dec
    E = len(FP) - 2
    for i in range(m):
        nn = n[i]
        if nn < 2:
            o[i] = -6
            continue
        F = nn * (np.log(nn) - H[i])
        w = nn * 0.5 / s * 1.02 + 1e-6
        W = max(nn * 0.01, 0.05)
        if F < -w:
            o[i] = -6
            continue
        if K[i] > 0:
            e = nn - K[i]
            if e < 0 or F > (e + 1) * np.log(e + 1.0) + w:
                o[i] = -6
                continue
            if e <= E:
                h, c = _hit(FV, FP[e], FP[e + 1], F, w, W)
                o[i] = min(7.0, -np.log(max(c, 1e-3))) if h else -6
            continue
        h = False
        c = 0.0
        free = False
        for e in range(0, nn):
            hi = (e + 1) * np.log(e + 1.0)
            k = nn - e
            q = nn // k
            r = nn - q * k
            lo = (k - r) * q * np.log(q) + r * (q + 1) * np.log(q + 1.0)
            if F > hi + w or F < lo - w:
                continue
            if e > E:
                free = True
                break
            a, b = _hit(FV, FP[e], FP[e + 1], F, w, W)
            h = h or a
            c += b if b >= 0.3 * w / W * 1.01 else 0.0
        if free:
            continue
        o[i] = min(7.0, -np.log(min(1.0, max(c, 1e-3)))) if h else -6
    return o


@njit(cache=True)
def solveQ(n, S, G1, G2, e3, e4, qx):
    """number of whole Q for which skewness and kurtosis fit, smallest of them, expected number by chance, number that fit the skewness alone"""
    c3 = c4 = 0
    best = -1
    ex = 0.0
    mu = S / n
    if n < 4:
        return c4, best, 1.0, c3
    for Q in range(abs(S), abs(S) + qx, 2):
        V = float(n) * Q - float(S) * S
        if V <= 0:
            continue
        m2 = V / n / n
        f = (n - 2.0) / np.sqrt(n * (n - 1.0)) * m2**1.5 * n
        p = G1 * f + 3.0 * S * Q / n - 2.0 * S * mu * mu
        w = e3 * f + 1e-7
        z = np.rint((p - S) / 6)
        g = n * m2 * m2 * (n - 2.0) * (n - 3.0) / ((n - 1.0) * (n + 1.0))
        w4 = e4 * g + 1e-7
        ex += min(1.0, w / 3) * min(1.0, w4 / 6)
        if abs(p - S - 6 * z) > w:
            continue
        c3 += 1
        P = S + 6 * z
        q = (
            n * (((G2 * (n - 2) * (n - 3) / (n - 1.0)) - 6) / (n + 1.0) + 3) * m2 * m2
            + 4 * mu * P
            - 6 * mu * mu * Q
            + 3 * n * mu**4
        )
        z = np.rint((q - Q) / 12)
        if abs(q - Q - 12 * z) <= w4:
            c4 += 1
            if best < 0:
                best = Q
    return c4, best, ex, c3


@njit(cache=True)
def squares(n, S, k3, z3, s3, e3, k4, z4, s4, e4):
    m = len(n)
    E = np.zeros(m)
    Qb = np.full(m, -1.0)
    for i in range(m):
        if S[i] == 0 and k3[i] == z3 and k4[i] == z4:
            E[i] = 3
            Qb[i] = 0
            continue
        if abs(S[i]) > 40 * n[i] + 50 or n[i] > 3000:
            E[i] = -6
            continue
        c, b, ex, c3 = solveQ(n[i], S[i], (k3[i] - z3) / s3, (k4[i] - z4) / s4, e3, e4, int(6 * n[i] + 400))
        E[i] = max(1.0, min(7.0, -np.log(max(ex, 1e-4)))) if c else -6
        Qb[i] = b
    return E, Qb


def ev(h, c, cap=7.0):
    return np.where(h, np.minimum(cap, -np.log(np.clip(c, 1e-4, 1))), -6.0)


def lin(v, n, c0, c1, c2, tol):
    """v = c0 + c1*n + c2*j with whole j >= 0"""
    x = (v - c0 - c1 * n) / c2
    j = np.rint(x)
    return ev((np.abs(x - j) * c2 <= tol) & (j >= 0), np.full(len(v), 2 * tol / c2)), j


def frac(k, n, D, tol=0.505):
    n = np.maximum(n, 1)
    return ev(np.abs(D * np.rint(k * n / D) / n - k) <= tol, np.minimum(1, n / D))


def mean(k, n, z, C, tol=0.75):
    S = np.rint((k - z) * n / C)
    return ev(np.abs(k - z - C * S / n) <= tol, np.minimum(1, 2 * tol * n / C)), S


def cand_lin(v, c0, c1, c2, tol, N, jmax=1e9):
    """which counts n' (columns N) fit a single value of the form c0 + c1*n' + c2*j ?"""
    x = (np.asarray(v, float)[:, None] - c0 - c1 * N) / c2
    j = np.rint(x)
    return (np.abs(x - j) * abs(c2) <= tol) & (j >= 0) & (j <= jmax * N)


def cand_frac(k, D, N, tol=0.51, z=0.0):
    k = np.asarray(k, float)[:, None] - z
    return np.abs(D * np.rint(k * N / D) / N - k) <= tol


def near(ok, n, N, cap=3.0):
    """donor count nearest to the row's own n: signed log ratio (cap: none), and whether it is the same"""
    q = np.log((N + 1.0) / (np.asarray(n, float)[:, None] + 1.0))
    d = np.where(ok, np.abs(q), 99.0)
    k = d.argmin(1)
    i = np.arange(len(k))
    return np.where(d[i, k] < 98, np.clip(q[i, k], -cap, cap), cap + 1)


def donors(ok, n, N, cap=3.0):
    """ok: {column: matrix rows x N, which counts n' fit the single value} in column order; n = the row's own count.
    d_: |log(n'/n)| of the nearest n' (cap+1: none), e_: log of the number of n' expected by chance at least that near;  own: columns that fit n itself;
    the largest group of columns with one common n' other than n: g_k its size, g_w its evidence (sum of -log share of fitting n'), g_d its distance;  s_: do neighbouring columns share an n' (other than n)?  t_: number of such pairs among all columns
    """
    n = np.asarray(n, float)
    q = np.abs(np.log((N + 1.0) / (n[:, None] + 1.0))).astype(np.float32)
    own = np.abs(N - n[:, None]) < 0.5
    o = {}
    W = np.zeros(q.shape, np.float32)
    Kc = np.zeros(q.shape, np.int8)
    ow = np.zeros(len(n))
    L = list(ok)
    es = np.zeros(len(n))
    ds = np.zeros(len(n))
    for c in L:
        A = ok[c]
        d = np.where(A, q, 99).min(1)
        de = np.clip(A.mean(1), 0.5 / len(N), 1)
        k = (q <= d[:, None] + 1e-6).sum(1)
        no = d > 90
        o['d_' + c] = np.where(no, cap + 1, np.minimum(d, cap))
        e = np.where(no, 1.0, np.log(np.minimum(de * k, 1.0)))
        o['e_' + c] = e
        W += A * (-np.log(de))[:, None]
        Kc += A
        ow += (A & own).any(1)
        es += np.minimum(e, 0)
        ds += np.minimum(o['d_' + c], 2)
    W[own] = 0
    Kc = np.where(own, 0, Kc)
    i = W.argmax(1)
    r = np.arange(len(n))
    o['g_k'], o['g_w'], o['g_d'] = Kc[r, i], W[r, i], np.minimum(q[r, i], cap)
    o['g_m'] = Kc.max(1)
    o['d_all'], o['e_all'], o['d_own'] = ds / len(L), es, ow
    t = np.zeros(len(n))
    for a in range(len(L)):
        for b in range(a + 1, len(L)):
            h = (ok[L[a]] & ok[L[b]] & ~own).any(1)
            t += h
            if b == a + 1:
                o[f's_{L[a]}_{L[b]}'] = h * 1.0
    o['t_all'] = t
    return o


def code(D, c, z0, u):
    return np.rint((D[c].values.astype(float) - z0) / u)


C = dict(
    f03=(-1.027893439, 0.022809512657),
    f04=(-3.576352572, 0.00014007900812),
    f05=(-0.836114258, 3.4817024312e-05),
    f06=(-1.360581322, 0.060309360916),
    f11=(-0.763082718, 1.6257657796e-05),
    f12=(-2.381024662, 1.0056745713e-05),
    f13=(-0.733543777, 1.4368078229e-05),
    f14=(-4.25811773, 7.4454380824e-06),
)
LIN = dict(
    f02=(0.06435372, -0.022975258, 0.096791750, 5.2e-6),
    f10=(0.00597166, -0.006439206, 0.019199795, 6.6e-6),
    f09=(-0.20847206, -0.019342367, 0.112956150, 2.45e-5),
)


def feats(R, D):
    K = {c: code(D, c, *v) for c, v in C.items()}
    n = np.maximum(K['f03'] + 8, 1).astype(np.int64)
    f = {}
    em, S = mean(K['f12'], n, 357871.806, 501021.3461)
    eq, Q = squares(n, S.astype(np.int64), K['f14'], 565685.0, 1e5, 0.6e-5, K['f11'], 28000.0, 1e4, 0.6e-4)
    eq = np.where(em > 0, eq, 0)
    L = {c: lin(D[c].values.astype(float), n, *v) for c, v in LIN.items()}
    p5, p13 = frac(K['f05'], n, 1e5), frac(K['f13'], n, 1e6)
    eh = entropy(FV, FP, n, np.maximum(K['f06'] + 2, 1).astype(np.int64), (K['f04'] + 2237) / 1e4, 4)
    b = np.rint(K['f13'] * n / 1e6)
    pos = np.where(
        (em > 0) & (eq > 0) & (p13 > 0) & (Q > 0),
        np.where((b <= (Q + S) / 2) & ((b > 0) == (Q + S > 0)), 1.0, -3.0),
        0.0,
    )
    A = [em, eq, p5, p13, eh, pos] + [L[c][0] for c in LIN]
    f['a_all'] = sum(np.clip(x, -6, 5) for x in A)
    f['a_bad'] = sum((x < -1) * 1.0 for x in A)
    f['a_mean'], f['a_sq'], f['a_p5'], f['a_p13'], f['a_ent'], f['a_pos'] = em, eq, p5, p13, eh, pos
    for c in LIN:
        f['a_' + c] = L[c][0]
    f['a_rest'] = np.minimum(np.abs((K['f12'] - 357871.806) * n / 501021.3461 - S) * 2, 1)
    f['a_e'] = np.clip(n - K['f06'] - 2, -5, 60)
    N = np.arange(8, 401.0)
    ok = dict(
        f02=cand_lin(D['f02'].values, *LIN['f02'], N),
        f05=cand_frac(K['f05'], 1e5, N),
        f09=cand_lin(D['f09'].values, *LIN['f09'], N),
        f10=cand_lin(D['f10'].values, *LIN['f10'], N, 12.0),
        f12=cand_frac(K['f12'], 501021.3461, N, 0.75, 357871.806),
        f13=cand_frac(K['f13'], 1e6, N),
    )
    f.update(donors(ok, n, N))
    return pd.DataFrame(f).astype(np.float32)
