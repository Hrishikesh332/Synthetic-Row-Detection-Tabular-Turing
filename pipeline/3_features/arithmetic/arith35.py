"""T35: a row = n items (n = f14 + 8) of k groups (k hidden, 2 <= k <= n); the number columns summarise hidden lists of whole numbers.
  n: f12 = b/n (6 decimals);  f07 = skewness (adjusted, 5 decimals) of n small whole numbers;  f15 = standard error (5 decimals) of n - d whole numbers (d = 0 in 72 %, 1 in 17 %, .. items without a value);  f22 = mean of the second half / mean of the first half of n whole numbers (5 decimals)
  k: f13 = range, f25 = standard error (4 decimals), f28/3 + 1 = number of different values of k whole numbers (mostly 0);  f16 = range, f27 = standard deviation (3 decimals), f05 + 1 = number of different values of another k whole numbers;  one k has to fit both lists
All released real rows have such a k.  feats(R, D): zeros and steps are constants of the released real rows; the shares of clear values of f07 and f22 by n are fitted on R; no labels, no row order.   evidence: log likelihood ratio, - 6 failed, 0 cannot be made"""

import numpy as np, pandas as pd
from numba import njit
from arith21 import code, donors

C = dict(
    f02=(-0.931873155, 0.0053203672682),
    f03=(-1.401780552, 0.0244922345),
    f05=(-1.050427907, 0.1150953251),
    f07=(-6.830899317, 8.0822196875e-06),
    f12=(-1.02980823, 2.4102214456e-05),
    f13=(-0.717483029, 0.0035877041746),
    f14=(-0.907283599, 0.011734593122),
    f15=(-1.292750032, 1.2014816111e-05),
    f16=(-0.811170476, 0.01085769271),
    f22=(-2.931436147, 4.5837898349e-05),
    f25=(-0.564577676, 3.9661740019e-06),
    f27=(-0.964445666, 4.7530721121e-05),
    f28=(-1.046648871, 0.037108007496),
)
KM = 300


def _res():
    r = np.zeros((KM + 1, 2 * KM), np.bool_)
    c = np.zeros(KM + 1)
    for k in range(2, KM + 1):
        s = np.arange(k)
        r[k, (s * (k - s)) % (2 * k)] = True
        c[k] = r[k].sum() / (2.0 * k)
    return r, c


RES, SHR = _res()


@njit(cache=True)
def ratio(V, w, lo, hi, k, RES, SHR):
    """whole numbers within w of V, inside the limits and with a possible residue mod 2k, against the number expected by chance"""
    if V + w < lo - 1e-6 or V - w > hi + 1e-6:
        return 0.0
    a = np.ceil(max(V - w, lo - 1e-6) - 1e-9)
    b = np.floor(min(V + w, hi + 1e-6) + 1e-9)
    e = max(2 * w * SHR[k], 1e-9)
    if b - a > 4 * k:
        return 1.0
    c = 0
    m = 2 * k
    x = a
    while x <= b:
        c += RES[k, int(x - m * np.floor(x / m))]
        x += 1
    return c / e


@njit(cache=True)
def one(V, w, R, k, j0, rel):
    """k numbers with two different values: V = j (k - j) R^2;  j0 = share of j = 1 (one odd entry); rel: width of the background in units of the rounding cell"""
    t = 0.0
    for j in range(1, k):
        if abs(V - j * (k - j) * R * R) <= w:
            t += (j0 if j == 1 else 0.0) + (1 - j0) / (k - 1.0)
    return t * rel


@njit(cache=True)
def two(V, w, R, k, z0, rel):
    """three different values 0, a, R: share z0 with one a and one R only, the rest with any multiplicity"""
    t = 0.0
    n = R - 1.0
    if n < 1:
        return 0.0
    A = k - 1.0
    d = R * R - A * (A * R * R - V)
    dw = A * w
    for s in (-1.0, 1.0):
        lo = (R + s * np.sqrt(max(d - dw, 0.0))) / A
        hi = (R + s * np.sqrt(max(d + dw, 0.0))) / A
        if d + dw < 0:
            continue
        if lo > hi:
            lo, hi = hi, lo
        c = np.floor(min(hi, n) + 1e-7) - np.ceil(max(lo, 1.0) - 1e-7) + 1
        if c > 0:
            t += z0 * c / n
    if z0 < 1 and k <= 14 and R <= 2000:
        m = (k - 1) * (k - 2) / 2.0
        for l in range(1, k - 1):
            for j in range(1, k - l):
                A = j * (k - j) * 1.0
                B = float(j) * l * R
                q = l * (k - l) * R * R - V
                d = B * B - A * q
                dw = A * w
                if d + dw < 0:
                    continue
                for s in (-1.0, 1.0):
                    lo = (B + s * np.sqrt(max(d - dw, 0.0))) / A
                    hi = (B + s * np.sqrt(max(d + dw, 0.0))) / A
                    if lo > hi:
                        lo, hi = hi, lo
                    c = np.floor(min(hi, n) + 1e-7) - np.ceil(max(lo, 1.0) - 1e-7) + 1
                    if c > 0:
                        t += (1 - z0) * c / n / m
    return t * rel


@njit(cache=True)
def side(V, w, R, d, k, x, cell, j0, z0, RES, SHR):
    """likelihood ratio of one list (range R, d + 1 different values) for k numbers;  x = the released standard error or deviation, cell = its rounding step"""
    if d + 1 > k:
        return 0.0
    rel = 2.5 * x / cell
    lo = k * R * R / 2.0
    hi = R * R * float((k // 2) * ((k + 1) // 2))
    if d == 1:
        return one(V, w, R, k, j0, rel)
    if d == 2 and (k <= 14 or z0 > 0.5):
        t = two(V, w, R, k, z0, rel)
        if k <= 14:
            return t
        return t + (1 - z0) * ratio(V, w, lo, hi, k, RES, SHR) * 2.5 / max(0.5 * np.log(hi / lo), 0.2)
    if k == 2:
        return 0.0
    return ratio(V, w, lo, hi, k, RES, SHR) * 2.5 / max(0.5 * np.log(hi / lo), 0.2)


@njit(cache=True)
def groups(n, g, d, RB, se, RC, sd, RES, SHR, pa, pb):
    """log evidence of list B alone, of list C alone, of both with one common k;  best k of each"""
    m = len(n)
    O = np.zeros((m, 3))
    Kb = np.zeros((m, 3))
    for i in range(m):
        zb = (RB[i] == 0) + (se[i] == 0) + (g[i] == 0)
        zc = (RC[i] == 0) + (sd[i] == 0) + (d[i] == 0)
        badb = 0 < zb < 3
        badc = 0 < zc < 3
        sb = sc = sj = 0.0
        mb = mc = mj = 0.0
        wb = wc = wj = 0.0
        tb = tc = tj = 0.0
        if badb:
            O[i, 0] = -6
        if badc:
            O[i, 1] = -6
        if badb or badc:
            O[i, 2] = -6
        km = min(n[i], KM)
        k0 = max(2, min(g[i], d[i]) + 1)
        mm = max(g[i], d[i])
        for k in range(k0, km + 1):
            rb = 1.0 if zb == 3 else 0.0
            rc = 1.0 if zc == 3 else 0.0
            if zb == 0:
                f = k * k * (k - 1.0)
                rb = side(
                    f * se[i] * se[i],
                    f * 2 * se[i] * 0.515e-4 + 1e-7,
                    RB[i],
                    g[i],
                    k,
                    se[i],
                    1.03e-4,
                    0.985,
                    0.925,
                    RES,
                    SHR,
                )
            if zc == 0:
                f = k * (k - 1.0)
                rc = side(
                    f * sd[i] * sd[i],
                    f * 2 * sd[i] * 0.515e-3 + 1e-7,
                    RC[i],
                    d[i],
                    k,
                    sd[i],
                    1.03e-3,
                    0.0,
                    0.0,
                    RES,
                    SHR,
                )
            if k > g[i]:
                h = 1.0 / (1 + pa + pb * g[i])
                p = h * (1 - h) ** (k - max(g[i] + 1, 2))
                wb += p
                sb += p * rb
                mb, tb = (p * rb, k) if p * rb > mb else (mb, tb)
            if k > d[i]:
                h = 1.0 / (1 + pa + pb * d[i])
                p = h * (1 - h) ** (k - max(d[i] + 1, 2))
                wc += p
                sc += p * rc
                mc, tc = (p * rc, k) if p * rc > mc else (mc, tc)
            if k > mm:
                h = 1.0 / (1 + pa + pb * mm)
                p = h * (1 - h) ** (k - max(mm + 1, 2))
                wj += p
                sj += p * rb * rc
                mj, tj = (p * rb * rc, k) if p * rb * rc > mj else (mj, tj)
        if not badb:
            O[i, 0] = np.log(max(sb / max(wb, 1e-9), 1e-4))
        if not badc:
            O[i, 1] = np.log(max(sc / max(wc, 1e-9), 1e-4))
        if not (badb or badc):
            O[i, 2] = np.log(max(sj / max(wj, 1e-9), 1e-4))
        Kb[i] = (tb, tc, tj)
    return O, Kb


@njit(cache=True)
def skewp(n, G, e3, emax=2.5, vmax=60.0):
    """adjusted skewness of n whole numbers, nothing else known: expected number of chance hits up to the smallest variance with a solution (emax: none)"""
    if n < 3 or n > 2000:
        return emax
    E = 0.0
    V0 = 0.0
    step = max(n * 0.25, 1.0)
    nm = n * n * vmax
    while V0 < nm and E < emax:
        V1 = V0 + step
        best = 1e18
        for S in range(0, n):
            q0 = max(int(np.ceil((V0 + S * float(S)) / n)), S)
            q0 += (q0 - S) % 2
            Q = q0
            while True:
                V = n * float(Q) - S * float(S)
                if V >= V1:
                    break
                if V > V0 or (V0 == 0.0 and V > 0):
                    m2 = V / n / n
                    f = (n - 2.0) / np.sqrt(n * (n - 1.0)) * m2**1.5 * n
                    mu = S / n
                    P = G * f + 3.0 * S * Q / n - 2.0 * S * mu * mu
                    w = e3 * f + 1e-9 * abs(P) + 1e-7
                    E += min(1.0, 2 * w / 6)
                    if abs(P - S - 6 * np.rint((P - S) / 6)) <= w and V < best:
                        best = V
                Q += 2
        if best < 1e17:
            return E
        V0 = V1
        step *= 1.3
    return emax


@njit(cache=True)
def clear(n, G, r):
    """per row: expected chance hits up to the first solution for the skewness and for the ratio of the two halves"""
    o = np.zeros((len(n), 2))
    for i in range(len(n)):
        o[i, 0] = skewp(n[i], G[i], 0.515e-5) if G[i] != 0 else -1.0
        a = (n[i] + 1) // 2
        b = n[i] - a
        y = r[i] * b / a
        t = 0.515e-5 * b / a
        e = 0.0
        o[i, 1] = 2.5
        if abs(r[i] - 1) < 1e-9:
            o[i, 1] = -1
            continue
        for q in range(1, 1200):
            e += min(1.0, 2 * t * q)
            if abs(np.rint(y * q) / q - y) <= t:
                o[i, 1] = e
                break
            if e > 2.5:
                break
    return o


MISS = np.array([0.72, 0.165, 0.05, 0.025, 0.015, 0.01, 0.007, 0.005, 0.003])


@njit(cache=True)
def stderr(n, se, RES, SHR, MISS):
    """standard error of n - d whole numbers (d = 0, 1, 2 .. items without a value, shares MISS): hits against chance"""
    o = np.zeros(len(n))
    for i in range(len(n)):
        t = 0.0
        for d in range(len(MISS)):
            m = n[i] - d
            if m < 3 or m > KM:
                t += MISS[d]
                continue
            f = m * m * (m - 1.0)
            t += MISS[d] * ratio(f * se[i] * se[i], f * 2 * se[i] * 0.515e-5 + 1e-7, 0.0, 1e18, m, RES, SHR)
        o[i] = t
    return o


NB = np.array([0, 16, 22, 24, 26, 40, 55, 75, 100, 150, 1e9])
EB = np.array([0, 1e-5, 1e-4, 1e-3, 3e-3, 0.01, 0.03, 0.1, 0.2, 0.4, 0.6, 0.8, 0.95, 1.0001])


def shares(e, n):
    """share of the real rows per n bin and per bin of the chance probability u = 1 - exp(-e), against the width of the bin"""
    u = 1 - np.exp(-e)
    T = np.zeros((len(NB) - 1, len(EB) - 1))
    q = e >= 0
    a = np.clip(np.searchsorted(NB, n, 'right') - 1, 0, len(NB) - 2)
    b = np.clip(np.searchsorted(EB, u, 'right') - 1, 0, len(EB) - 2)
    np.add.at(T, (a[q], b[q]), 1)
    w = np.diff(EB)
    A = T.sum(0)
    A = (A + 5 * w) / (A.sum() + 5)
    T = (T + 15 * A) / (T.sum(1, keepdims=True) + 15)
    return np.log(T / w)


def look(L, e, n):
    u = 1 - np.exp(-e)
    a = np.clip(np.searchsorted(NB, n, 'right') - 1, 0, len(NB) - 2)
    b = np.clip(np.searchsorted(EB, u, 'right') - 1, 0, len(EB) - 2)
    return np.where(e >= 0, np.clip(L[a, b], -6, 8), 0.0)


def _table(nmax):
    """skewness codes of all lists of n' zeros and ones"""
    r = np.arange(8, nmax + 1)
    return [
        np.sort(
            np.unique(np.rint(1e5 * (1 - 2 * p) / np.sqrt(p * (1 - p)) * np.sqrt(m * (m - 1.0)) / (m - 2)))
        )
        for m in r
        for p in [np.arange(1, m) / m]
    ]


NT = 250
TAB = _table(NT)


def base(D):
    K = {c: code(D, c, *v) for c, v in C.items()}
    n = np.clip(K['f14'] + 8, 2, 5000).astype(np.int64)
    return K, n, clear(n, (K['f07'] - 830662) / 1e5, np.maximum((K['f22'] + 34328) / 1e5, 1e-4))


def feats(R, D):
    Kr, nr, cr = base(R)
    K, n, cl = base(D)
    nf = n.astype(float)
    f = {}
    it = lambda x, h=5000: np.clip(np.rint(x), 0, h).astype(np.int64)
    x = K['f12']
    b = np.rint(x * nf / 1e6)
    hit = np.abs(1e6 * b / nf - x) <= 0.505 + 1e-6 * np.abs(x)
    p12 = np.where(x == 0, 0.0, np.where(hit & (b > 0), np.minimum(7.0, np.log(1e6 / nf) - 1.0), -6.0))
    g = it(K['f28'] / 3)
    d = it(K['f05'])
    o3 = np.abs(K['f28'] / 3 - np.rint(K['f28'] / 3)) > 0.01
    o2 = np.abs(K['f03'] / 2 - np.rint(K['f03'] / 2)) > 0.01
    O, Kb = groups(
        n,
        g,
        d,
        np.maximum(K['f13'], 0),
        np.maximum(K['f25'], 0) / 1e4,
        np.maximum(K['f16'], 0),
        np.maximum(K['f27'], 0) / 1e3,
        RES,
        SHR,
        0.6,
        0.25,
    )
    sk, ha = (look(shares(cr[:, j], nr), cl[:, j], nf) for j in (0, 1))
    xe = np.clip(
        np.log(np.maximum(stderr(n, np.maximum(K['f15'] + 7617, 1) / 1e5, RES, SHR, MISS), 2e-3)), -6, 7
    )
    zero = np.where(
        ((K['f12'] > 0) & ((g == 0) | (K['f13'] < 6))) | ((K['f12'] == 0) & (K['f13'] > 35)) | o3 | o2,
        -6.0,
        0.3,
    )
    lim = np.where(
        (K['f03'] / 2 > nf - 6)
        | (g > nf - 4)
        | (d > nf - 5)
        | (d > K['f03'] / 2 + 3)
        | (g > K['f03'] / 2 + 2),
        -6.0,
        0.2,
    )
    A = dict(
        p12=p12,
        skew=sk,
        se=xe,
        half=ha,
        kB=np.clip(O[:, 0], -6, 8),
        kC=np.clip(O[:, 1], -6, 8),
        kBC=np.clip(O[:, 2] - np.maximum(O[:, 0], -6) - np.maximum(O[:, 1], -6), -6, 4),
        zero=zero,
        lim=lim,
    )
    f['a_all'] = sum(A.values())
    f['a_bad'] = (
        sum((A[c] <= -5.9) * 1.0 for c in ('p12', 'se', 'kB', 'kC', 'kBC', 'zero', 'lim'))
        + ((O[:, 2] <= -6) & (A['kBC'] > -5.9) & (A['kB'] > -5.9) & (A['kC'] > -5.9)) * 1.0
    )
    for c, v in A.items():
        f['a_' + c] = v
    f['a_k'] = np.clip(O[:, 2], -9, 14)
    f['k_BC'] = np.log1p(Kb[:, 2])
    f['k_d'] = np.where(
        (Kb[:, 0] > 0) & (Kb[:, 1] > 0), np.clip(np.log((Kb[:, 0] + 1) / (Kb[:, 1] + 1)), -3, 3), 0.0
    )
    f['b_g'] = np.clip(b - g, -10, 3)
    N = np.arange(8, NT + 1.0)
    s7 = K['f07'] - 830662
    ok7 = np.zeros((len(n), len(N)), bool)
    for j, T in enumerate(TAB):
        i = np.clip(np.searchsorted(T, s7), 1, len(T) - 1)
        ok7[:, j] = np.minimum(np.abs(T[i] - s7), np.abs(T[i - 1] - s7)) <= 0.6
    ok7[s7 == 0] = True
    k = x[:, None]
    y = np.rint(k * N / 1e6)
    ok12 = np.abs(1e6 * y / N - k) <= 0.505
    out = n > NT
    for c, v in donors(dict(f07=ok7, f12=ok12), np.minimum(n, NT), N).items():
        if c not in ('g_m', 't_all'):
            f[c] = np.where(out, 0.0, v)
    return pd.DataFrame(f).astype(np.float32)
