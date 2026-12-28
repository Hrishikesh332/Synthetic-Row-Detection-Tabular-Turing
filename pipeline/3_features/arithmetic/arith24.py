"""T24 (same data set as T09 and T17): the number columns are summaries of a hidden list of n items; n is in no column, but n = N - d with N = f06 + 8 and a small d >= 0 (d items of the numbering 0 .. N-1 are missing).
  f01 = 100*a/n, f14 = 100*b/n (2 decimals), f05 = c/n (5 decimals): all 5,248 released real rows, with n <= N (chance for the three together 0.3 %)
  f13 = total A (whole), f02 = A/(n-1) = mean step (2 decimals), f10 = largest step (1 decimal), f11 = sd of the n-1 steps (2 decimals): |f02*(n-1) - A| <= 0.5, bounds between mean, maximum, sd and n
  f03 = span / n (3 decimals), f08 = span rounded to a whole number; f08 = N - 1 (93 %), N, N + 1; about 7 % of the rows have a short span (f08 much smaller than N)
  f12 = skewness (3 decimals), f07 = excess kurtosis (2 decimals) of n numbers: 85 % are lists of two different values, k low ones and n - k high ones, so the pair is a function of k and n
  f04 = standard error of the n numbers present among 0 .. N-1 (3 decimals), f17 = mean of the last floor(n/2) of them / mean of the others (3 decimals): exact for d = 0 and 1, close to the expected value for larger d
  f09 = sd (3 decimals) of n whole numbers, the first 0 and the others >= 1, b of them >= 3
feats(R, D): zeros and steps are constants of the released real rows; fitted on R only: distribution of d given N, spreads of f04 and f17.  For every row the n with the best total support is taken; per part + log(1/chance) when it agrees with that n, -6 when not.
  a24_all sum, a24_ok / a24_bad number of agreeing / failing parts, a24_ok2 failing parts that agree with one common other n (G2: two halves), a24_n, a24_d, one column per part, a24_free the shares alone: is every single one a fraction with a usual n (copied values yes, smooth ones no)
Donor counts (for the attribution): a copied value still carries the n of the row it comes from.  For every element c (single value, or a pair of columns that fixes n' only together) all n' = 4 .. 400 that fit are listed; d_c = log(n'/N) for the one nearest to the row's own N (4 = none), x_cd = one n' fits both elements (1 far from the own N, 2 near it, 0 none); m_all / m_oth largest number of elements that agree on one n' / on one n' far from the row's own"""

import numpy as np, pandas as pd
from numba import njit

C = dict(
    f01=(-1.078710183, 0.00047818264159, 0),
    f02=(-0.824430505, 0.00020080834906, 220),
    f03=(-3.602951397, 0.0036436527611, 0),
    f04=(-2.12445611, 0.0013168482102, 866.0254),
    f05=(-2.109405148, 0.00026149485161, 0),
    f06=(-1.296276691, 0.019761604719, 8),
    f07=(-1.117615252, 0.00049724933555, -204),
    f08=(-1.301228865, 0.019264177927, 0),
    f09=(-1.46498415, 0.0010848428105, 0),
    f10=(-0.581112713, 4.9951171108e-05, 154),
    f11=(-0.619039823, 3.8518532363e-05, 412),
    f12=(-4.065330422, 0.00029396827945, -16941),
    f13=(-0.892813401, 0.00039481738045, 104),
    f14=(-1.48056279, 0.00071785904086, 0),
    f17=(-12.429458066, 0.0064266772564, 1126),
)
COL = [
    'f01',
    'f14',
    'f05',
    'f06',
    'f13',
    'f02',
    'f10',
    'f11',
    'f03',
    'f08',
    'f12',
    'f07',
    'f04',
    'f17',
    'f09',
]
PART = ['s01', 's14', 's05', 'len', 'stp', 'spr', 'spn', 'day', 'shp', 'pos', 'hlf', 'sdx']
NP = len(PART)
BAD = -6.0
CAP = 8.0


@njit(cache=True)
def wh(k, D, n):
    """k = round(D*a/n) for a whole a?"""
    if k <= 0:
        return 0.0
    x = k * n / D
    h = 0.5 * n / D
    return min(-np.log(max(min(1.0, 2 * h), 1e-9)), CAP) if abs(x - np.rint(x)) <= h * 1.04 + 1e-9 else BAD


@njit(cache=True)
def two(n, k):
    """adjusted skewness and excess kurtosis of k ones among n"""
    p = k / n
    q = p * (1 - p)
    g = (1 - 2 * p) / np.sqrt(q) * np.sqrt(n * (n - 1.0)) / (n - 2.0)
    return g, ((n + 1.0) * (1 - 6 * q) / q + 6) * (n - 1.0) / ((n - 2.0) * (n - 3.0))


@njit(cache=True)
def present(n, N, p):
    """standard error * 1000 and ratio of the halves * 1000 of 0..N-1 without the number p (p < 0: nothing missing)"""
    h1 = (n + 1) // 2
    s = 0.0
    q = 0.0
    a = 0.0
    j = 0
    for i in range(N):
        if i == p:
            continue
        j += 1
        s += i
        q += float(i) * i
        if j <= h1:
            a += i
    v = (q - s * s / n) / (n - 1)
    return 1e3 * np.sqrt(v / n), 1e3 * ((s - a) / (n - h1)) / (a / h1) if a > 0 else 0.0


@njit(cache=True)
def sdlist(sd, n, b):
    """sd (thousandths) of n whole numbers, one 0 and the others >= 1, b of them >= 3: possible?, chance (y = x - 1: sum T, sum of squares Q = T + 2 + R, R even, R >= 2b)"""
    lo0 = max(sd - 0.515, 0) / 1e3
    hi0 = (sd + 0.515) / 1e3
    lo = lo0 * lo0 * (n - 1)
    hi = hi0 * hi0 * (n - 1)
    hit = 0
    ex = 0.0
    w = hi - lo
    for T in range(-1 + 2 * b, -1 + 2 * b + max(n - 1 - b, 0) + 6 * b + 1):
        c = T * T / n
        q0 = T + 2.0 + 2 * b
        if hi + c < q0 - 1e-6:
            continue
        if b == 0:
            if lo + c <= q0 + 1e-6:
                hit += 1
            ex += min(1.0, w / 2.0)
            continue
        z = np.ceil((lo + c - q0) / 2 - 1e-6)
        z = max(z, 0.0)
        if q0 + 2 * z <= hi + c + 1e-6:
            hit += 1
        ex += min(1.0, w / 2.0)
    return hit > 0, min(1.0, max(ex, 1e-3))


@njit(cache=True)
def full(v, n, sg4, sg17, E):
    f01, f14, f05, N, A, m, M, s, sp, dy, sk, ku, se, ra, sx = v
    n = int(n)
    N = int(N)
    d = N - n
    E[:] = 0.0
    E[0] = wh(f01, 1e4, n)
    E[1] = wh(f14, 1e4, n)
    E[2] = wh(f05, 1e5, n)
    b = int(np.rint(f14 * n / 1e4))
    w = 0.5 + 0.00515 * (n - 1)
    r = abs(m / 100 * (n - 1) - A)
    E[4] = min(-np.log(min(1.0, 0.6 * w / max(A, 1.0))), CAP) if r <= w else BAD
    if n > 3 and m > 0:
        a = m / 100
        g = M / 10 + 0.06 - a
        lo = max((M / 10 - 0.06 - a), 0.0) * np.sqrt(n - 1.0) / (n - 2.0)
        T = a * (n - 1)
        k = np.floor(T / max(g + a, 1e-6))
        rs = T - k * (g + a)
        hi = (
            np.sqrt(max((k * g * g + (rs - a) ** 2 + max(n - 2 - k, 0.0) * a * a) / (n - 2.0), 0.0))
            if k < n - 1
            else 1e-6
        )
        x = s / 100
        E[5] = 1.0 if (x >= lo * (1 - 1e-3) - 0.01 and x <= hi * (1 + 1e-3) + 0.01) else BAD
        if E[5] > 0 and x < lo * 1.02 + 0.01:
            E[5] = 1.5
    D = sp * n / 1e3
    e = dy - (N - 1)
    if e >= 0:
        E[6] = (
            min(max(np.log(n * 0.15), 0.2), 4.0)
            if abs(D - dy) <= 0.53 + 0.0006 * n
            else (-3.0 if abs(D - dy) <= 1.5 + 0.0006 * n else BAD)
        )
        E[7] = 2.0 if e == 0 else (-0.8 if e == 1 else (-3.0 if e <= 6 else BAD))
    elif dy <= 0.4 * N:
        E[6] = 0.3 if (D >= dy - 0.3 and D <= dy + 1.5 + 0.08 * n) else BAD
        E[7] = -1.5
    else:
        E[6] = BAD
        E[7] = BAD
    G1 = sk / 1e3
    G2 = ku / 1e2
    if n >= 5:
        g = abs(G1)
        lo = 1
        hi = max(n // 2, 1)
        while lo < hi:
            c = (lo + hi) // 2
            if two(n, c)[0] > g + 0.0016:
                lo = c + 1
            else:
                hi = c
        g1, g2 = two(n, lo)
        nx = two(n, min(lo + 1, n - 1))[0]
        pv = two(n, max(lo - 1, 1))[0]
        if abs(g1 - g) <= 0.0016 and abs(g2 - G2) <= 0.0115 and G1 <= 1e-9:
            E[8] = min(-np.log(max(min(1.0, 0.003 / max(abs(pv - nx) / 2, 1e-6)), 1e-4)), 5.0) + 1.0
        elif G1 > 0 or n <= 60:
            E[8] = -2.5 if G1 <= 0 else -1.0
        else:
            E[8] = BAD + 1
        if g > np.sqrt(n * 1.0) + 0.002 or G2 > n + 0.02:
            E[8] = BAD
        c3 = (n - 2.0) / np.sqrt(n * (n - 1.0))
        p = G1 * c3
        K4 = ((G2 * (n - 2.0) * (n - 3.0) / (n - 1.0)) - 6) / (n + 1.0) + 3
        if K4 < p * p + 1 - 0.02:
            E[8] = BAD
    if d == 0:
        a, c = present(n, N, -1)
        E[9] = 5.0 if abs(a - se) <= 0.6 else BAD
        E[10] = 5.0 if abs(c - ra) <= 0.6 else BAD
    elif d == 1 and N <= 120:
        h = 0
        h2 = 0
        j1 = 0
        for p in range(1, N - 1):
            a, c = present(n, N, p)
            x = abs(a - se) <= 0.6
            y = abs(c - ra) <= 0.6
            h += x and y
            h2 += x
            j1 += y
        E[9] = 2.5 if h2 > 0 else BAD
        E[10] = (2.5 if h > 0 else (BAD if j1 == 0 or h2 > 0 else -3.0)) if n > 4 else 0.0
    else:
        mu = np.sqrt((N * N - 1.0) / 12 * (N / (N - 1.0)) / n * (1 + 0.0 * d))
        z = (se / 1e3 - mu) / (sg4 * mu * np.sqrt(d + 0.5) / N)
        E[9] = max(-0.5 * z * z, BAD) + np.log(1 / max(sg4 * np.sqrt(d + 0.5) / N / 0.03, 0.05))
        E[9] = min(max(E[9], BAD), 3.0)
        z = (ra / 1e3 - 3.0) / (sg17 * np.sqrt(d + 0.5) / N + 0.002)
        E[10] = min(
            max(-0.5 * z * z + np.log(1 / max((sg17 * np.sqrt(d + 0.5) / N + 0.002) / 0.25, 0.05)), BAD), 3.0
        )
        if n < 8:
            E[10] = 0.0
    if e >= 0:
        h, c = sdlist(sx, n, b)
        E[11] = min(-np.log(c), 5.0) if h else BAD
    else:
        E[11] = 0.0


@njit(cache=True)
def run(V, lp, sg4, sg17):
    m = len(V)
    K = 6
    O = np.zeros((m, NP + 7))
    E = np.zeros(NP)
    H = np.zeros((K, NP))
    top = np.zeros(K)
    tn = np.zeros(K, np.int64)
    nl = lp.shape[0]
    nd = lp.shape[1]
    for i in range(m):
        v = V[i]
        N = int(v[3])
        top[:] = -1e9
        tn[:] = 0
        il = min(int(np.log(max(N, 8) / 8.0) * 6), nl - 1)
        fr = 0.0
        for n in range(4, max(N, 4) + 1):
            d = N - n
            pr = lp[il, min(d, nd - 1)] if d < nd - 1 else lp[il, nd - 1] - np.log(1.0 + d)
            a = wh(v[0], 1e4, n)
            b = wh(v[1], 1e4, n)
            c = wh(v[2], 1e5, n)
            w = 0.5 + 0.00515 * (n - 1)
            q = 6.0 if abs(v[5] / 100 * (n - 1) - v[4]) <= w else -4.0
            t = max(a, -4.0) + max(b, -4.0) + max(c, -4.0) + q + pr
            j = np.argmin(top)
            if t > top[j]:
                top[j] = t
                tn[j] = n
        g = np.zeros(3)
        for n in range(5, 400):
            for j, D in ((0, 1e4), (1, 1e4), (2, 1e5)):
                x = wh(v[j], D, n)
                if x > 0 and g[j] == 0:
                    g[j] = np.log(400.0 / n)
        bs = -1e9
        bj = 0
        for j in range(K):
            if tn[j] == 0:
                H[j] = BAD
                continue
            full(v, tn[j], sg4, sg17, E)
            d = N - tn[j]
            E[3] = max(lp[il, min(d, nd - 1)] if d < nd - 1 else lp[il, nd - 1] - np.log(1.0 + d), BAD) + 1.5
            H[j] = E
            s = 0.0
            for q in range(NP):
                s += E[q]
            if s > bs:
                bs = s
                bj = j
        s = 0.0
        ok = 0
        bad = 0
        for q in range(NP):
            s += H[bj, q]
            ok += H[bj, q] > 0.9
            bad += H[bj, q] <= -2.9
        ok2 = 0
        for j in range(K):
            if j == bj or tn[j] == 0:
                continue
            z = 0
            for q in (0, 1, 2, 4, 8):
                z += (H[bj, q] <= -2.9) and (H[j, q] > 0.9)
            ok2 = max(ok2, z)
        O[i, 0] = s
        O[i, 1] = ok
        O[i, 2] = bad
        O[i, 3] = ok2
        O[i, 4] = np.log(max(tn[bj], 1))
        O[i, 5] = min(N - tn[bj], 60)
        O[i, 6] = g[0] + g[1] + g[2]
        O[i, 7:] = H[bj]
    return O


EL = ['s01', 's14', 's05', 'skw', 'kur', 'shp', 'stp', 'spn', 'ste', 'day']
NE = len(EL)
XP = [(a, b) for i, a in enumerate((0, 1, 2, 5, 6, 7, 8)) for b in (0, 1, 2, 5, 6, 7, 8)[i + 1 :]]
NX = 401


@njit(cache=True)
def donors(V, XP):
    """d: signed log distance of the nearest n' per element; x: pairs of elements with a common n'"""
    m = len(V)
    npa = len(XP)
    d = np.full((m, NE), 4.0)
    x = np.zeros((m, npa))
    mx = np.zeros((m, 4))
    ok = np.zeros((NE, NX), np.bool_)
    for i in range(m):
        f01, f14, f05, N, A, me, M, s, sp, dy, sk, ku, se, ra, sx = V[i]
        ok[:] = False
        G1 = sk / 1e3
        G2 = ku / 1e2
        g = abs(G1)
        nse = 12 * (se / 1e3) ** 2 - 1
        for n in range(4, NX):
            if f01 > 0:
                ok[0, n] = abs(f01 * n / 1e4 - np.rint(f01 * n / 1e4)) <= 0.5 * n / 1e4 * 1.04 + 1e-9
            if f14 > 0:
                ok[1, n] = abs(f14 * n / 1e4 - np.rint(f14 * n / 1e4)) <= 0.5 * n / 1e4 * 1.04 + 1e-9
            if f05 > 0:
                ok[2, n] = abs(f05 * n / 1e5 - np.rint(f05 * n / 1e5)) <= 0.5 * n / 1e5 * 1.04 + 1e-9
            if n >= 5:
                u = G1 * G1 * (n - 2.0) * (n - 2.0) / (n * (n - 1.0)) + 4
                p = (1 - np.sqrt(max(1 - 4 / u, 0.0))) / 2
                k = np.rint(p * n)
                if k >= 1:
                    a, b = two(n, k)
                    ok[3, n] = abs(a - g) <= 0.0016
                    ok[5, n] = ok[3, n] and abs(b - G2) <= 0.0115 and G1 <= 1e-9
                w = (G2 * (n - 2.0) * (n - 3.0) / (n - 1.0) - 6) / (n + 1.0) + 6
                if w >= 4:
                    p = (1 - np.sqrt(max(1 - 4 / w, 0.0))) / 2
                    k = np.rint(p * n)
                    if k >= 1:
                        a, b = two(n, k)
                        ok[4, n] = abs(b - G2) <= 0.0115
            ok[6, n] = abs(me / 100 * (n - 1) - A) <= 0.5 + 0.00515 * (n - 1)
            ok[7, n] = dy > 0 and abs(sp * n / 1e3 - dy) <= 0.53 + 0.0006 * n
            ok[8, n] = abs(n - nse) <= 0.04 * nse + 1
        ok[9, int(min(max(dy + 1, 4), NX - 1))] = True
        for c in range(NE):
            b = 9.0
            for n in range(4, NX):
                if ok[c, n]:
                    q = np.log(n / N)
                    if abs(q) < abs(b):
                        b = q
            d[i, c] = min(max(b, -3.0), 3.0) if b < 9 else 4.0
        for j in range(npa):
            a, b = XP[j]
            t = 0.0
            for n in range(4, NX):
                if ok[a, n] and ok[b, n]:
                    if n <= N and N - n <= 2 + 0.12 * N:
                        t = 2.0
                        break
                    t = 1.0
            x[i, j] = t
        ba = -1
        bo = -1
        na = 1
        no = 1
        for n in range(4, NX):
            c = int(ok[0, n]) + int(ok[1, n]) + int(ok[2, n]) + int(ok[5, n]) + int(ok[6, n]) + int(ok[7, n])
            if c > ba or (c == ba and abs(np.log(n / N)) < abs(np.log(na / N))):
                ba = c
                na = n
            if (n > N or N - n > 2 + 0.12 * N) and (
                c > bo or (c == bo and abs(np.log(n / N)) < abs(np.log(no / N)))
            ):
                bo = c
                no = n
        mx[i, 0] = ba
        mx[i, 1] = np.log(na / N)
        mx[i, 2] = bo
        mx[i, 3] = np.log(no / N)
    return d, x, mx


def values(D):
    return np.column_stack(
        [np.rint((D[c].values.astype(float) - C[c][0]) / C[c][1]) + C[c][2] for c in COL]
    ).astype(np.float64)


def nbest(V):
    """largest n <= N that explains the shares and the mean step"""
    N = V[:, 3]
    b = np.zeros(len(V))
    h = lambda k, D, n: np.abs(k * n / D - np.rint(k * n / D)) <= 0.5 * n / D * 1.04 + 1e-9
    for d in range(0, 80):
        n = np.maximum(N - d, 4)
        ok = (
            (b == 0)
            & (N - d >= 4)
            & h(V[:, 0], 1e4, n)
            & h(V[:, 1], 1e4, n)
            & h(V[:, 2], 1e5, n)
            & (np.abs(V[:, 5] / 100 * (n - 1) - V[:, 4]) <= 0.5 + 0.00515 * (n - 1))
        )
        b[ok] = n[ok]
    return b


def feats(R, D):
    r = values(R)
    n = nbest(r)
    g = n > 0
    N, k = r[g, 3], n[g]
    d = (N - k).astype(int)
    nl, nd = 36, 42
    x = np.log(np.maximum(N, 8) / 8) * 6
    lp = np.zeros((nl, nd))
    for i in range(nl):
        w = np.exp(-0.5 * ((x - i - 0.5) / 2.0) ** 2) + 1e-9
        h = np.bincount(np.minimum(d, nd - 1), w, nd)
        h = np.convolve(h, [0.08, 0.2, 0.44, 0.2, 0.08], 'same')
        h = h / h.sum() * 0.97 + 0.03 / nd
        lp[i] = np.log(h)
    q = (d >= 2) & (k >= 8)
    mu = np.sqrt((N * N - 1.0) / 12 * (N / (N - 1.0)) / k)
    z = ((r[g, 12] / 1e3 - mu) / (mu * np.sqrt(d + 0.5) / N))[q]
    s4 = 1.4826 * np.median(np.abs(z))
    z = ((r[g, 13] / 1e3 - 3.0) / (np.sqrt(d + 0.5) / N))[q]
    s17 = 1.4826 * np.median(np.abs(z))
    V = values(D)
    O = run(V, lp, max(s4, 0.05), max(s17, 0.05))
    F = pd.DataFrame(
        O,
        columns=['a24_all', 'a24_ok', 'a24_bad', 'a24_ok2', 'a24_n', 'a24_d', 'a24_free']
        + ['a24_' + p for p in PART],
    )
    d, x, mx = donors(V, np.array(XP))
    for j, c in enumerate(EL):
        F['d_' + c] = d[:, j]
    for j, (a, b) in enumerate(XP):
        F[f'x_{EL[a]}_{EL[b]}'] = x[:, j]
    F['m_all'], F['m_alln'], F['m_oth'], F['m_othn'] = mx.T
    return F.astype(np.float32)
