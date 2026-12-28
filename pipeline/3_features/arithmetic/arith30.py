"""T30: every row summarises n = f10 + 4 hidden events that all have the same amount A = 600 (f02 + .455).  Event i has the value y_i (unit .01) and the duration T_i = A / y_i.
  f15 = largest y, f12 = second largest y, f07 = range of y, f11 = SD of y (tenths), f06 = excess kurtosis of y (thousandths), f01 = mean of T, f09 = SD of T, f05 = 10 % quantile of T, f16 = mean T of the last n//2 events / mean T of the first ones,
  f03 = SD and f14 = largest of the n - 1 gaps between the events (days, close to whole days), f04 = 100 * slope of T against the day.
n - 3 values are free, nine statistics are given: a solver looks for the list that fits all of them within their rounding (chi-square of the misfit).  Exact for 85-90 % of the released real rows; most of the others fit when one event has its own amount.
The durations are whole seconds and one step is .6 s: for n = 11 and 21 the 10 % quantile is one duration, its code is 0, 2 or 4 modulo 5 in 94 % of the real rows (chance 60 %).
feats(R, D): fitted on R only (densities of the gap ratio, of the trend pair, last digit of f14).  No labels, no row order, no ids."""

import numpy as np, pandas as pd
from itertools import combinations, combinations_with_replacement as cwr
from numba import njit
from scipy.special import betaincinv
from arith03 import rankd, ksg

Z = dict(z15=5.19, z07=5.1, z11=13.26, z01=91.38, z09=19.34, zk=3.293, z05=3.26, z02=0.455, z16=45.5)
ZV = np.array([5.19, 0.0, 5.1, 0.455, 13.26, 3.293, 91.38, 19.34, 3.26])
SDV = np.array([0.29, 0.29, 0.29, 0.29, 0.29, 1.5, 0.29, 0.29, 0.29])
LO = 0.03
CC = ('f15', 'f12', 'f07', 'f02', 'f11', 'f06', 'f01', 'f09', 'f05')


def shapes(m):
    """start shapes: m fractions in [0,1], descending"""
    if m == 1:
        return np.linspace(0, 1, 81)[:, None]
    if m == 2:
        return np.array(list(cwr(np.linspace(1, 0, 33), 2)))
    if m == 3:
        return np.array(list(cwr(np.linspace(1, 0, 16), 3)))
    q = (np.arange(m) + 0.5) / m
    L = []
    for me in (0.03, 0.08, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.92, 0.97):
        for c in (0.7, 1.5, 3, 7, 18, 50, 200):
            L.append(betaincinv(me * c, (1 - me) * c, q)[::-1])
    L = np.nan_to_num(np.array(L))
    E = []
    for k in (1, 2, 3):
        if m > k + 1:
            for f in L[::4]:
                a = f.copy()
                a[-k:] = 0
                E.append(a)
                a = f.copy()
                a[:k] = 1
                E.append(a)
    if m == 4:
        E += list(np.array(list(cwr(np.linspace(1, 0, 8), 4))))
    if m == 5:
        E += list(np.array(list(cwr(np.linspace(1, 0, 6), 5))))
    return np.ascontiguousarray(np.vstack([L, np.array(E)]))


@njit(cache=True)
def _ev(y, A, B, mode, w, n, M, k, fr, o, zv, sv, T, d, R, q):
    mu = 0.0
    for i in range(M):
        mu += w[i] * y[i]
    mu /= n
    s2 = 0.0
    m3 = 0.0
    m4 = 0.0
    tm = 0.0
    for i in range(M):
        e = y[i] - mu
        d[i] = e
        f = e * e
        s2 += w[i] * f
        m3 += w[i] * f * e
        m4 += w[i] * f * f
        T[i] = A / y[i] if not ((mode == 1 and i == 0) or (mode == 2 and i == M - 1)) else B
        tm += w[i] * T[i]
    tm /= n
    ts = 0.0
    for i in range(M):
        u = T[i] - tm
        ts += w[i] * u * u
    s2 = max(s2, 1e-6)
    ts = np.sqrt(max(ts / (n - 1), 1e-9))
    sd = np.sqrt(s2 / (n - 1))
    c1 = (n - 1.0) / ((n - 2.0) * (n - 3.0))
    K = c1 * ((n + 1.0) * (n * m4 / (s2 * s2) - 3.0) + 6.0)
    p = T[k] * (1 - fr) + (T[k + 1] * fr if fr > 0 else 0.0)
    R[0] = y[0] - zv[0]
    R[1] = y[1]
    R[2] = y[0] - y[M - 1] - zv[2]
    R[3] = A / 600.0 - zv[3]
    R[4] = sd * 10 - zv[4]
    R[5] = (K + zv[5]) * 1000
    R[6] = tm - zv[6]
    R[7] = ts - zv[7]
    R[8] = p - zv[8]
    c = 0.0
    for j in range(9):
        R[j] = (R[j] - o[j]) / sv[j]
        r = min(abs(R[j]), 1e4)
        c += np.sqrt(1 + r * r / 4)
    q[0] = mu
    q[1] = s2
    q[2] = m3 / n
    q[3] = m4
    q[4] = tm
    q[5] = ts
    q[6] = sd
    q[7] = p
    return c


@njit(cache=True)
def _order(y, M, k, top, ku, lo0):
    y[0] = max(y[0], LO)
    y[1] = min(y[1], y[0])
    if k >= 2:
        y[k] = min(y[k], y[1])
    if top > k and top >= 2:
        y[top] = min(y[top], y[k] if k >= 1 else y[1])
    y[M - 1] = max(min(y[M - 1], y[top]), LO)
    for i in range(1, M - 1):
        if y[i] < y[M - 1]:
            y[i] = y[M - 1]
    for i in range(2, ku):
        if k > 2:
            y[i] = min(max(y[i], y[k]), y[1])
    for i in range(lo0, M - 1):
        y[i] = min(max(y[i], y[M - 1]), y[top])


@njit(cache=True)
def _chol(H, g, x):
    n = 9
    L = np.zeros((9, 9))
    for i in range(n):
        for j in range(i + 1):
            s = H[i, j]
            for t in range(j):
                s -= L[i, t] * L[j, t]
            if i == j:
                L[i, i] = np.sqrt(max(s, 1e-14))
            else:
                L[i, j] = s / L[j, j]
    for i in range(n):
        s = g[i]
        for t in range(i):
            s -= L[i, t] * x[t]
        x[i] = s / L[i, i]
    for i in range(n - 1, -1, -1):
        s = x[i]
        for t in range(i + 1, n):
            s -= L[t, i] * x[t]
        x[i] = s / L[i, i]


@njit(cache=True)
def _lm(y, A, B, mode, w, n, M, k, fr, top, ku, lo0, o, zv, sv, it, acc, scl):
    P = M + 2
    T = np.zeros(M)
    d = np.zeros(M)
    R = np.zeros(9)
    q = np.zeros(8)
    T2 = np.zeros(M)
    d2 = np.zeros(M)
    R2 = np.zeros(9)
    q2 = np.zeros(8)
    J = np.zeros((9, P))
    JM = np.zeros((9, P))
    sc = np.zeros(P)
    st = np.zeros(P)
    st0 = np.zeros(P)
    H = np.zeros((9, 9))
    g = np.zeros(9)
    x = np.zeros(9)
    yn = np.zeros(M)
    own = np.zeros(P, np.int64)
    _order(y, M, k, top, ku, lo0)
    cost = _ev(y, A, B, mode, w, n, M, k, fr, o, zv, sv, T, d, R, q)
    lam = 1e-2
    c1 = (n - 1.0) / ((n - 2.0) * (n - 3.0))
    used = 0
    for t in range(it):
        mx = 0.0
        for j in range(9):
            mx = max(mx, abs(R[j]))
        if mx < acc or lam > 1e6:
            break
        used += 1
        mu, s2, m3, m4, tm, ts, sd, p = q
        cv = min(max(sd / max(mu, 1e-6), 0.03), 1.0)
        for i in range(M):
            sc[i] = min(max(scl * cv, 0.3 / y[i]), 1.5)
        sc[M] = min(300.0 / A, 1.0)
        sc[M + 1] = min(max(scl * ts / B, 0.02), 1.0)
        a5 = 1000 * c1 * (n + 1) * n
        for j in range(9):
            for i in range(P):
                J[j, i] = 0.0
        J[0, 0] = y[0]
        J[1, 1] = y[1]
        J[2, 0] = y[0]
        J[2, M - 1] = -y[M - 1]
        J[3, M] = A / 600.0
        J[6, M] = tm
        J[7, M] = ts
        J[8, M] = p
        for i in range(M):
            e = d[i]
            J[4, i] = 10 * w[i] * e / ((n - 1) * sd) * y[i]
            J[5, i] = (
                a5 * (4 * w[i] * (e * e * e - m3) / (s2 * s2) - 4 * m4 * w[i] * e / (s2 * s2 * s2)) * y[i]
            )
            J[6, i] = -w[i] / n * T[i]
            J[7, i] = -w[i] * (T[i] - tm) / ((n - 1) * ts) * T[i]
        if mode:
            i = 0 if mode == 1 else M - 1
            J[6, i] = 0.0
            J[7, i] = 0.0
            J[6, M + 1] = w[i] / n * B
            J[7, M + 1] = w[i] * (B - tm) / ((n - 1) * ts) * B
            J[6, M] -= w[i] / n * B
            J[7, M] -= w[i] * (B - tm) / ((n - 1) * ts) * B
        J[8, k] -= (1 - fr) * T[k]
        if fr > 0:
            J[8, k + 1] -= fr * T[k + 1]
        for j in range(9):
            r = min(abs(R[j]), 1e4)
            W = np.sqrt(1 / np.sqrt(1 + r * r / 4))
            g[j] = R[j] * W
            for i in range(P):
                J[j, i] *= W / sv[j] * sc[i]
        for i in range(P):
            own[i] = i
        for rep in range(3):
            for j in range(9):
                for i in range(P):
                    JM[j, i] = 0.0
            for i in range(P):
                b = own[i]
                for j in range(9):
                    JM[j, b] += J[j, i]
            tr = 0.0
            for a in range(9):
                for b in range(a + 1):
                    s = 0.0
                    for i in range(P):
                        s += JM[a, i] * JM[b, i]
                    H[a, b] = s
                    H[b, a] = s
                tr += H[a, a]
            for a in range(9):
                H[a, a] += lam * (tr / 9 + 1e-9)
            _chol(H, g, x)
            for i in range(P):
                s = 0.0
                for j in range(9):
                    s += JM[j, i] * x[j]
                st[i] = s
            if rep == 0:
                for i in range(P):
                    st0[i] = st[i]
            if rep == 2:
                break
            ch = 0
            for i in range(2, M - 1):
                if own[i] != i or i == k or (i == top and top > 1):
                    continue
                if i < ku and k > 2:
                    ub = 1
                    lb = k
                else:
                    ub = top
                    lb = M - 1
                if y[i] >= y[ub] * (1 - 1e-7) and st0[i] * sc[i] < st[ub] * sc[ub]:
                    own[i] = ub
                    ch = 1
                elif y[i] <= y[lb] * (1 + 1e-7) and st0[i] * sc[i] > st[lb] * sc[lb]:
                    own[i] = lb
                    ch = 1
            if ch == 0:
                break
        for i in range(M):
            b = own[i]
            s = min(max(st[b], -2.0), 2.0) * sc[b]
            yn[i] = y[i] * np.exp(-min(max(s, -1.5), 1.5))
        s = min(max(st[M], -2.0), 2.0) * sc[M]
        An = max(A * np.exp(-min(max(s, -1.0), 1.0)), 0.5)
        s = min(max(st[M + 1], -2.0), 2.0) * sc[M + 1]
        Bn = max(B * np.exp(-min(max(s, -1.0), 1.0)), 0.5) if mode else B
        _order(yn, M, k, top, ku, lo0)
        c2 = _ev(yn, An, Bn, mode, w, n, M, k, fr, o, zv, sv, T2, d2, R2, q2)
        if c2 < cost:
            cost = c2
            A = An
            B = Bn
            lam = max(lam * 0.3, 1e-7)
            for i in range(M):
                y[i] = yn[i]
                T[i] = T2[i]
                d[i] = d2[i]
            for j in range(9):
                R[j] = R2[j]
            for j in range(8):
                q[j] = q2[j]
        else:
            lam *= 6
    return cost, A, B, R, used


@njit(cache=True)
def _rows(
    O,
    mode,
    n,
    m,
    w,
    k,
    fr,
    top,
    ku,
    lo0,
    G,
    Ge,
    we,
    ke,
    fe,
    zv,
    sv,
    starts,
    it,
    more,
    acc,
    scl,
    big,
    cC,
    cR,
    cY,
    cA,
    cB,
    cE,
    cU,
):
    M = m + 3
    Me = Ge.shape[1] + 3
    NG = len(G)
    T = np.zeros(max(M, Me))
    y = np.zeros(max(M, Me))
    e = np.zeros(2 * NG)
    pick = np.array([0, 5, 25, 60, 120])
    for r in range(len(O)):
        o = O[r]
        y1 = max(o[0] + zv[0], 0.5)
        y2 = min(max(o[1], 0.3), y1)
        yl = min(max(o[0] + zv[0] - o[2] - zv[2], 0.1), y2)
        Q = o[8] + zv[8]
        S = (o[4] + zv[4]) / 10
        K = o[5] / 1000 - zv[5]
        Mt = o[6] + zv[6]
        St = o[7] + zv[7]
        A = 600 * (o[3] + zv[3])
        if o[3] < 8:
            A = max(600 * min(max(Q * y2 / 600, o[3]), o[3] + 0.95), 1.0)
        lr = np.log(y2 / yl)
        c1 = (n - 1.0) / ((n - 2.0) * (n - 3.0))
        for s in range(2 * NG):
            sh = Ge[s % NG]
            y[0] = y1
            y[1] = y2
            y[Me - 1] = yl
            for i in range(Me - 3):
                y[i + 2] = yl + (y2 - yl) * sh[i] if s < NG else yl * np.exp(lr * sh[i])
            mu = 0.0
            tm = 0.0
            for i in range(Me):
                mu += we[i] * y[i]
                T[i] = A / y[i] if not ((mode == 1 and i == 0) or (mode == 2 and i == Me - 1)) else Mt
                tm += we[i] * T[i]
            mu /= n
            tm /= n
            s2 = 0.0
            m4 = 0.0
            ts = 0.0
            for i in range(Me):
                f = (y[i] - mu) ** 2
                s2 += we[i] * f
                m4 += we[i] * f * f
                ts += we[i] * (T[i] - tm) ** 2
            s2 = max(s2, 1e-6)
            ts = np.sqrt(max(ts / (n - 1), 1e-9))
            sd = np.sqrt(s2 / (n - 1))
            kk = c1 * ((n + 1.0) * (n * m4 / (s2 * s2) - 3.0) + 6.0)
            p = T[ke] * (1 - fe) + (T[ke + 1] * fe if fe > 0 else 0.0)
            e[s] = (
                ((sd - S) / (0.2 + 0.03 * S)) ** 2
                + ((kk - K) / (0.15 + 0.05 * abs(K))) ** 2
                + (np.log(tm / Mt) / (0.015 + 3 / Mt)) ** 2
                + (np.log(ts / St) / (0.04 + 3 / St)) ** 2
                + (np.log(p / Q) / (0.02 + 3 / Q)) ** 2
            )
        od = np.argsort(e)
        cE[r] = e[od[0]]
        best = 1e18
        tot = 0
        for s in range(starts + 1):
            if s < starts:
                j = od[min(pick[s], 2 * NG - 1)]
                sh = G[j % NG]
                yy = np.zeros(M)
                yy[0] = y1
                yy[1] = y2
                yy[M - 1] = yl
                for i in range(m):
                    yy[i + 2] = yl + (y2 - yl) * sh[i] if j < NG else yl * np.exp(lr * sh[i])
                c, a, bb, R, u = _lm(yy, A, Mt, mode, w, n, M, k, fr, top, ku, lo0, o, zv, sv, it, acc, scl)
            else:
                yy = cY[r, :M].copy()
                c, a, bb, R, u = _lm(
                    yy, cA[r], cB[r], mode, w, n, M, k, fr, top, ku, lo0, o, zv, sv, more, acc, scl
                )
            tot += u
            if c < best:
                best = c
                cA[r] = a
                cB[r] = bb
                mx = 0.0
                h = 0.0
                for j in range(9):
                    cR[r, j] = R[j]
                    mx = max(mx, abs(R[j]))
                    h += min(abs(R[j]), 30.0) ** 2
                for i in range(M):
                    cY[r, i] = yy[i]
                cC[r] = h
                if mx < acc:
                    break
            if cC[r] > big:
                break
        cU[r] = tot


def fit(O, n, mode=0, starts=3, it=25, more=40, acc=0.6, scl=0.5, big=2500.0, mm=40, me=14):
    """rows with the same n: chi-square of the best hidden list, residuals, values, amount, misfit of the best smooth shape"""
    m = min(n - 3, mm)
    G = shapes(m)
    w = np.r_[1, 1, np.full(m, (n - 3) / m), 1.0]
    q = min(m, me)
    Ge = G if q == m else shapes(q)
    we = np.r_[1, 1, np.full(q, (n - 3) / q), 1.0]
    pos = 0.1 * (n - 1)

    def where(w):
        cw = np.cumsum(w) - w / 2 - 0.5
        k = int(min(np.searchsorted(cw, pos + 1e-9, side='right') - 1, len(w) - 2))
        return k, float(np.clip((pos - cw[k]) / (cw[k + 1] - cw[k]), 0, 1))

    k, fr = where(w)
    ke, fe = where(we)
    if mode == 1:
        k = min(k + 1, m + 1)
        ke = min(ke + 1, q + 1)
    fr = 0.0 if fr < 1e-6 else fr
    fe = 0.0 if fe < 1e-6 else fe
    if len(Ge) != len(G):
        Ge = np.ascontiguousarray(G[:, np.minimum(((np.arange(q) + 0.5) / q * m).astype(int), m - 1)])
    ku = k if k >= 2 else 2
    top = max((k + 1 if (k >= 1 and fr > 0) else k), 1)
    lo0 = top + 1 if top >= 2 else 2
    N = len(O)
    C = np.zeros(N)
    R = np.zeros((N, 9))
    Y = np.zeros((N, m + 3))
    A = np.zeros(N)
    E = np.zeros(N)
    U = np.zeros(N)
    _rows(
        np.ascontiguousarray(O.astype(float)),
        mode,
        float(n),
        m,
        w,
        k,
        fr,
        top,
        ku,
        lo0,
        G,
        Ge,
        we,
        ke,
        fe,
        ZV,
        SDV,
        starts,
        it,
        more,
        acc,
        scl,
        big,
        C,
        R,
        Y,
        A,
        np.zeros(N),
        E,
        U,
    )
    return C, R, Y, A, E, U


def run(X, **kw):
    n = np.maximum((np.asarray(X['f10']) + 4).astype(int), 4)
    O = np.column_stack([np.asarray(X[c], float) for c in CC])
    N = len(n)
    c = np.full(N, np.nan)
    R = np.full((N, 9), np.nan)
    me = np.full(N, np.nan)
    em = np.full(N, np.nan)
    sk = np.full(N, np.nan)
    L = {}
    us = 0
    for v in np.unique(n):
        i = np.where(n == v)[0]
        a, b, Y, A, e, u = fit(O[i], int(v), **kw)
        us += u.sum()
        c[i] = a
        R[i] = b
        em[i] = e
        m = Y.shape[1] - 3
        w = np.r_[1, 1, np.full(m, (v - 3) / m), 1.0]
        mu = (w * Y).sum(1) / v
        d = Y - mu[:, None]
        me[i] = mu
        sk[i] = (w * d**3).sum(1) / v / np.maximum((w * d * d).sum(1) / v, 1e-9) ** 1.5
        if v <= 9:
            L[int(v)] = (i, Y, A)
    run.used = us
    return c, R, me, sk, em, L


def alt(X, c, lim=4.0, **kw):
    """chi-square when the event with the largest (smallest) y has its own amount; rows with a good fit keep it"""
    n = np.maximum((np.asarray(X['f10']) + 4).astype(int), 4)
    O = np.column_stack([np.asarray(X[k], float) for k in CC])
    o = [c.copy(), c.copy()]
    for v in np.unique(n):
        i = np.where((n == v) & (c > lim))[0]
        if len(i) == 0 or v < 5:
            continue
        for j in (0, 1):
            o[j][i] = np.minimum(c[i], fit(O[i], int(v), mode=j + 1, **kw)[0])
    return o


CO = dict(
    f01=(-1.226071, 14.939492, 13453),
    f02=(-1.682269, 5.031694, 617),
    f03=(-1.052733, 6.476813, 5115),
    f04=(-13.020617, 9.286544, 44167),
    f05=(-1.615172, 5.548275, 2787),
    f06=(-0.420905, 21.439217, 280164),
    f07=(-0.529365, 21.464180, 5853),
    f09=(-0.424403, 17.640991, 39160),
    f10=(-0.585269, 12.311462, 842),
    f11=(-1.273448, 33.442779, 9224),
    f12=(-3.358206, 18.970317, 1055),
    f14=(-1.348627, 5.080243, 1035),
    f15=(-0.700982, 21.640512, 5853),
    f16=(-0.960341, 13.094324, 17753),
)


def codes(X):
    o = {}
    off = np.zeros(len(X))
    for c, (a, b, k) in CO.items():
        x = (X[c].values.astype(float) - a) / (b - a) * k
        r = np.rint(x)
        o[c] = np.maximum(r, 0)
        off = np.maximum(off, np.abs(x - r) if k < 20000 else 0)
    return pd.DataFrame(o), off


def cond(xr, yr, x, y, hx, hy, cut=6.0):
    """log density of y given x (kernel, reference rows xr, yr) minus the log density of y alone"""
    o = np.zeros(len(x))
    for a in range(0, len(x), 2000):
        s = slice(a, a + 2000)
        wx = np.exp(-0.5 * np.minimum(((x[s, None] - xr[None]) / hx) ** 2, 200)) + 1e-9
        ky = np.exp(-0.5 * ((y[s, None] - yr[None]) / hy) ** 2) + 1e-5
        o[s] = np.log((wx * ky).sum(1) / wx.sum(1)) - np.log(ky.mean(1))
    return np.clip(o, -cut, cut)


def ratio1(a, b, x, h, cut=6.0):
    """log ratio of the densities of two samples a (real) and b (chance) at x"""
    f = lambda s: np.concatenate(
        [np.exp(-0.5 * ((x[i : i + 2000, None] - s[None]) / h) ** 2).mean(1) for i in range(0, len(x), 2000)]
    )
    return np.clip(np.log((f(a) + 3e-3) / (f(b) + 3e-3)), -cut, cut)


SUB = {
    v: np.array([[1.0 if j in s else 0.0 for j in range(v)] for s in combinations(range(v), v // 2)])
    for v in (5, 6)
}


def subset(L, r, N):
    """distance of ln f16 to the closest split of the events (n = 5, 6), in units of its error; second value: the same list with chance ratios"""
    d = np.full(N, np.nan)
    d0 = np.full(N, np.nan)
    rng = np.random.default_rng(3)
    for v, a in SUB.items():
        if v not in L:
            continue
        i, Y, A = L[v]
        T = A[:, None] / Y
        h = v // 2
        p = T @ a.T / h
        q = T @ (1 - a).T / (v - h)
        C = np.log(p / q)
        e2 = (T * 0.29 / Y) ** 2
        s = np.sqrt((e2 @ a.T) / h**2 / p**2 + (e2 @ (1 - a).T) / (v - h) ** 2 / q**2 + 1e-6) * (
            1 if v == 5 else 2
        )
        z = np.std(np.log(T), axis=1) + 1e-3
        lr = r[i]
        d[i] = (np.abs(C - lr[:, None]) / s).min(1)
        d0[i] = (np.abs(C - ((lr / z)[rng.permutation(len(i))] * z)[:, None]) / s).min(1)
    return d, d0


def med(x, y, k=60):
    """running median of y over x (reference rows)"""
    o = np.argsort(x, kind='stable')
    q = np.array_split(o, max(len(o) // k, 2))
    g = np.array([np.median(x[i]) for i in q])
    g = g + np.arange(len(g)) * 1e-9
    return g, np.array([np.median(y[i]) for i in q])


def derive(K):
    n = np.maximum(K.f10.values + 4, 4.0)
    A = 600 * (K.f02.values + Z['z02'])
    y1 = K.f15.values + Z['z15']
    y2 = np.maximum(K.f12.values, 0.5)
    yn = np.maximum(K.f15.values - K.f07.values + 0.09, 0.3)
    sd = (K.f11.values + Z['z11']) / 10
    k4 = K.f06.values / 1000 - Z['zk']
    M = K.f01.values + Z['z01']
    S = K.f09.values + Z['z09']
    P = K.f05.values + Z['z05']
    r = np.log((K.f16.values + Z['z16']) / 1000)
    b = K.f04.values - 25640.0
    g = (K.f03.values + 3) / 100
    w = (K.f14.values + 5) / 10
    cv = S / M
    T1 = A / y1
    T2 = A / y2
    Tn = A / yn
    return n, A, y1, y2, yn, sd, k4, M, S, P, r, b, g, w, cv, T1, T2, Tn


def logs(K):
    n, A, y1, y2, yn, sd, k4, M, S, P, r, b, g, w, _, _, _, _ = derive(K)
    L = np.log
    return dict(
        n=L(n),
        A=L(A),
        y1=L(y1),
        y2=L(y2),
        rg=L(K.f07.values + 5.1),
        sd=L(sd),
        k=L(np.maximum(k4 + 4, 0.05)),
        M=L(M),
        S=L(S),
        P=L(P),
        r=np.arcsinh(20 * r),
        b=np.arcsinh(b / 50),
        g=L(g + 0.05),
        w=L(w),
    )


PAIRS = dict(
    gw=lambda v: (v['g'], v['w']),
    ng=lambda v: (v['n'], v['g']),
    nw=lambda v: (v['n'], v['w']),
    y12=lambda v: (v['y1'], v['y2']),
    PA=lambda v: (v['P'], v['A']),
    MP=lambda v: (v['M'], v['P']),
    MA=lambda v: (v['M'], v['A']),
    rs=lambda v: (v['rg'], v['sd']),
    krn=lambda v: (v['k'], v['rg'] - v['sd'], 0.4 * v['n']),
    rb=lambda v: (v['r'], v['b']),
    Sb=lambda v: (v['S'], np.abs(v['b'])),
    PAy=lambda v: (v['A'] - v['P'], v['y2']),
    ysd=lambda v: (v['y1'] - v['sd'], v['y2'] - v['sd']),
    cP=lambda v: (v['S'] - v['M'], v['P'] - v['M']),
)


def feats(R, D):
    KR, _ = codes(R)
    K, off = codes(D)
    c, Rs, me, sk, em, L = run(K, starts=5, it=30, big=4000.0)
    cr, _, _, _, _, LR = run(KR, starts=5, it=30, big=4000.0)
    n, A, y1, y2, yn, sd, k4, M, S, P, r, b, g, w, cv, T1, T2, Tn = derive(K)
    nr, _, _, _, _, _, _, Mr, Sr, _, rr, br, gr, wr, cvr, _, _, _ = derive(KR)
    rng = np.random.default_rng(1)
    c1, c2 = alt(K, c, starts=4, it=25, big=4000.0)
    lg = cond(np.log(nr), np.log(gr / wr), np.log(n), np.log(g / w), 0.15, 0.06)
    p = rng.permutation(len(nr))
    lg0 = ratio1(np.log(gr / wr), np.log(gr / wr[p]), np.log(g / w), 0.08)
    f = 2 / np.sqrt(n)
    fr = 2 / np.sqrt(nr)
    tr = np.arcsinh(r / cv / f * 2)
    tb = np.arcsinh(b / S / f * 2)
    trr = np.arcsinh(rr / cvr / fr * 2)
    tbr = np.arcsinh(br / Sr / fr * 2)
    lt = cond(trr, tbr, tr, tb, 0.35, 0.35)
    lt2 = cond(tbr, trr, tb, tr, 0.35, 0.35)
    h = np.bincount(KR.f14.astype(int) % 10, minlength=10) + 8.0
    h = (h + h[(10 - np.arange(10)) % 10]) / 2
    h = h / h.sum() * 10
    dg = np.log(h)[K.f14.astype(int) % 10]
    pr = np.array(
        [[6.4, 0.4, 6.4, 0.4, 6.4], [6.7, 3.3, 3.3, 3.3, 3.4], [10, 10, 10, 10, 10], [4, 4, 4, 4, 4]]
    )
    gq = lambda n: np.where(
        (n == 11) | (n == 21), 0, np.where((n == 6) | (n == 16) | (n == 26), 1, np.where(n < 44, 2, 3))
    )
    hq = pr.copy()
    np.add.at(hq, (gq(nr), KR.f05.astype(int).values % 5), 1)
    hq = np.log(hq / hq.sum(1, keepdims=True) * 5)
    l5 = hq[gq(n), K.f05.astype(int).values % 5]
    d, d0 = subset(L, r, len(K))
    dr, dr0 = subset(LR, rr, len(KR))
    u = lambda x: np.log(x + 0.1)
    ls = np.zeros(len(K))
    ok = np.isfinite(dr) & (cr < 60)
    i = np.isfinite(d)
    if ok.sum() > 20:
        ls[i] = ratio1(u(dr[ok]), u(dr0[np.isfinite(dr0) & (cr < 60)]), u(d[i]), 0.35, 4.0)
    eq = (K.f15 == K.f07).values
    z2 = (K.f02 == 0).values
    eqr = (KR.f15 == KR.f07).values
    z2r = (KR.f02 == 0).values
    tab = np.array([[((z2r == a) & (eqr == e)).sum() + 0.3 for e in (0, 1)] for a in (0, 1)])
    tab = tab / tab.sum()
    ind = tab.sum(1, keepdims=True) * tab.sum(0, keepdims=True)
    l2 = np.log(tab / ind)[z2 * 1, eq * 1]
    wB = np.clip((P - T1) / np.maximum(T2 - T1, 0.3), -2, 4)
    eB = np.clip(A * 0.29 * np.sqrt(1 / y1**4 + 1 / y2**4) / np.maximum(T2 - T1, 0.3), 0.01, 3)
    fr10 = wB * 10
    zB = np.abs(fr10 - np.clip(np.rint(fr10), 3, 10)) / 10 / eB
    lc = np.log1p(c)
    q = lambda x, a=-8.0, b_=8.0: np.clip(np.nan_to_num(x, nan=0.0, posinf=b_, neginf=a), a, b_)
    type2 = z2 | (K.f02.values < 4)
    zz = (y1 / sd) ** 2
    x2 = np.where(type2, np.clip(np.log(np.maximum(k4, 0.01) / zz), -8, 3), 0)
    x3 = np.where(type2, np.log(zz / n), 0)
    ev = (
        np.where(off > 0.2, -12.0, 0)
        + np.where(type2, np.where(eq & (x2 > -1.4) & (x2 < 0.4), 3.0, -3.0), -1.2 * np.maximum(lc - 1.5, 0))
        + 0.7 * lg
        + 0.5 * lt
        + dg
        + ls
        + l5
    )
    F = dict(
        a30_ev=q(ev, -20, 10),
        a30_c=lc,
        a30_em=np.log1p(em).clip(0, 12),
        a30_mx=np.log1p(np.abs(Rs).max(1)).clip(0, 12),
        a30_lg=lg,
        a30_lt=lt,
        a30_dg=dg,
        a30_ls=ls,
        a30_ds=np.where(i, np.log(np.nan_to_num(d, nan=1.0) + 0.1), 0),
        a30_l2=l2,
        a30_eq=eq,
        a30_n=np.log(n),
        a30_q=q(np.log(S * A / (M * M * sd))),
        a30_vA=q(np.log(sd * M / S)),
        a30_vB=q(np.log(A / P)),
        a30_cv=q(np.log(cv)),
        a30_u1=q(np.log(P / M)),
        a30_u2=q(np.log(T1 / P)),
        a30_u3=q(np.log(T2 / P)),
        a30_u4=q(np.log(Tn / M)),
        a30_rr=q(np.log(sd / (y1 - yn + 0.5))),
        a30_rt=q(np.log(S / (Tn - T1 + 1))),
        a30_pt=q((M - T1) / (Tn - T1 + 1)),
        a30_z1=q((y1 - me) / sd, -3, 30),
        a30_zn=q((me - yn) / sd, -3, 30),
        a30_sk=q(sk, -10, 30),
        a30_k=q(np.arcsinh(k4)),
        a30_kn=q(np.log((k4 + 4) / (n + 4))),
        a30_wB=wB,
        a30_dB=q(wB * 10 + 1 - np.minimum(n, 12), -20, 20) / 4,
        a30_zB=q(np.where((wB > 0.25) & (wB < 1.05), np.log(zB + 0.1), 0)),
        a30_eB=np.log(eB),
        a30_tr=tr,
        a30_tb=tb,
        a30_gw=np.log(g / w),
        a30_x2=x2,
        a30_x3=x3,
        a30_l5=l5,
    )
    l1, l2_ = np.log1p(c1), np.log1p(c2)
    F.update(a30_c1=l1, a30_c2=l2_, a30_cm=np.minimum(l1, l2_), a30_cs=(lc + np.minimum(l1, l2_)) / 2)
    w10 = np.clip(0.1 * (n - 1), 0, 1)
    PA = (1 - w10) * T1 + w10 * T2
    s10 = 600 * 0 + A / np.maximum(P, 1)
    rk = lambda nm, a, b_: np.log1p(np.abs(rankd(KR[nm].values.astype(float), a, b_))) * np.sign(a - b_)
    F.update(
        a30_kP=rk('f05', PA - Z['z05'], K.f05.values.astype(float)),
        a30_kA=rk('f02', P * (1 / ((1 - w10) / y1 + w10 / y2)) / 600 - Z['z02'], K.f02.values.astype(float)),
        a30_ky=rk('f12', s10, K.f12.values.astype(float)),
        a30_kS=rk('f09', sd * M * M / A - Z['z09'], K.f09.values.astype(float)),
        a30_kD=rk('f11', S * A / (M * M) * 10 - Z['z11'], K.f11.values.astype(float)),
        a30_kM=rk('f01', np.sqrt(S * A / sd) - Z['z01'], K.f01.values.astype(float)),
        a30_kR=rk(
            'f07',
            sd
            * np.exp(
                np.interp(
                    np.log(n),
                    *med(np.log(nr), np.log((KR.f07.values + 5.1) / ((KR.f11.values + Z['z11']) / 10))),
                )
            )
            - 5.1,
            K.f07.values.astype(float),
        ),
    )
    a_, b1, b2 = [np.log(v) for v in (A, P, y2)]
    ar, p_r, y2r = (
        np.log(600 * (KR.f02.values + Z['z02'])),
        np.log(KR.f05.values + Z['z05']),
        np.log(np.maximum(KR.f12.values, 0.5)),
    )
    lx = lambda S_, A_, M_: np.log(S_ * A_ / M_**2)
    F.update(
        a30_g1=ksg(
            (np.log((KR.f11.values + Z['z11']) / 10), lx(Sr, np.exp(ar), Mr)), (np.log(sd), lx(S, A, M)), 6
        ),
        a30_g2=ksg(
            (np.log(KR.f07.values + 5.1), np.log(KR.f11.values + Z['z11']), 0.3 * np.log(nr)),
            (np.log(K.f07.values + 5.1), np.log(K.f11.values + Z['z11']), 0.3 * np.log(n)),
            8,
        ),
        a30_g3=ksg((np.log(Mr) - p_r, np.log(Sr / Mr)), (np.log(M) - b1, np.log(cv)), 8),
    )
    L = np.log
    nn = lambda xr, x: np.interp(x, *med(xr, L(nr)))
    own = L(n)
    n3, n14, nk = (
        nn(L(gr), L(g)),
        nn(L(wr), L(w)),
        nn(L((KR.f07.values + 5.1) / ((KR.f11.values + Z['z11']) / 10)), L((K.f07.values + 5.1) / sd)),
    )
    rn = lambda a: np.log1p(np.abs(rankd(nr, np.exp(a), n))) * np.sign(np.exp(a) - n)
    F.update(
        a30_n3=n3 - own,
        a30_n14=n14 - own,
        a30_n34=n3 - n14,
        a30_nk=nk - own,
        a30_rn3=rn(n3),
        a30_rn14=rn(n14),
    )
    aP, aS, aM = L(P * y2), L(M * M * sd / S), L(M * np.maximum(y2 * 0.75, 0.5))
    a0 = L(A)
    F.update(a30_aP=q(aP - a0), a30_aS=q(aS - a0), a30_aPS=q(aP - aS), a30_aM=q(aM - a0))
    ra = lambda a: np.log1p(np.abs(rankd(600 * (KR.f02.values + Z['z02']), np.exp(a), A))) * np.sign(
        np.exp(a) - A
    )
    F.update(a30_raS=ra(aS), a30_raM=ra(aM))
    F.update(
        a30_t1=ksg(
            (np.arcsinh(rr * Sr / cvr / 40), np.arcsinh(br / 40)),
            (np.arcsinh(r * S / cv / 40), np.arcsinh(b / 40)),
            8,
        ),
        a30_t2=ksg(
            (np.arcsinh(2.3 * rr / cvr), np.arcsinh(4 * br / Sr), 0.4 * L(nr)),
            (np.arcsinh(2.3 * r / cv), np.arcsinh(4 * b / S), 0.4 * L(n)),
            8,
        ),
        a30_tc=np.arcsinh(4 * b / 100 * w / L(n) * n / 3.46 / S),
    )
    df = np.maximum(8 - n, 0.5)
    ld = np.log1p(c / df)
    F.update(
        a30_cd=ld,
        a30_cA=np.where(n <= 7, ld, 0),
        a30_cB=np.where((n > 7) & (n < 12), lc, 0),
        a30_cC=np.where((n >= 12) & (n < 20), lc, 0),
        a30_cD=np.where((n >= 20) & (n < 44), lc, 0),
        a30_cE=np.where(n >= 44, lc, 0),
        a30_mA=np.where(n <= 11, np.minimum(l1, l2_), 0),
        a30_df=np.clip(8 - n, 0, 4),
    )
    vr, vq = logs(KR), logs(K)
    F.update({'a30_z' + k_: ksg(f_(vr), f_(vq), 8) for k_, f_ in PAIRS.items()})
    F.update(
        a30_yn=np.arcsinh((K.f15.values - K.f07.values) / 5.0), a30_or=np.arcsinh((y1 - K.f12.values) / 5.0)
    )
    for j in range(9):
        F[f'a30_r{j}'] = np.sign(Rs[:, j]) * np.log1p(np.abs(Rs[:, j])).clip(0, 10)
    return pd.DataFrame({k_: np.asarray(v, float) for k_, v in F.items()}).astype(np.float32)
