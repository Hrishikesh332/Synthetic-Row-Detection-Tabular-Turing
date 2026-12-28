"""T32: a hidden whole number m (8 .. 392, number of items behind a row) ties f02, f05, f06, f17, f10 and f11 together.
  (f05 + 488) = m * (f02 + 61) exactly (codes in grid steps): m is whole in 100 % of the released real rows (chance 0.2 %);  f06 = standard error and f17 = adjusted skewness (both 5 decimals) of m whole numbers y with hidden sum T:
  V = m*sum(y^2) - T^2 = m^2 (m-1) f06^2 is whole and = T(m-T) mod 2m, the sum of cubes that follows from f17 is = T mod 6 -> for a given m only one T mod m is left; 100 % of the real rows have one, copies hardly ever;  f06 = 0 only together with f17 = 0
  f11 + 3 <= m (number of different groups among the m items);  f12 + 15 >= f22 and >= f03 (equal in 27 %);  f21 is a ratio of small whole numbers with hidden denominator
feats(R, D): zeros and steps are constants of the released real rows; fitted on R only: p(m), log m given f10 and f11, densities of f05 and of the pair f06, f17.
  a32_all sum; a32_25 pair f02, f05; a32_m log m; a32_617 pair f06, f17 with the m of f02, f05; a32_617p the same with p(m) of the reference (m unknown), a32_617h with p(m | f10, f11); a32_10 distance of log m from its value given f10, f11; a32_11 log(m / (f11 + 3)), a32_v violations; a32_0 zeros of f06 and f17; a32_12a, a32_12b f12 against f22 and f03; a32_eq f12 equals one of them; a32_d21 smallest denominator of f21
  a32d_* donor counts (for the attribution): a copied value still carries the hidden m' of the row it was copied from: f05 + 488 = m' * L' (divisors), f06 alone (a standard error of m' whole numbers), f06 and f17 together.  For each: t0, t1, t2 = log ratio of 'm' within 6, 25, 70 % of the size that f10 and f11 give' against 'any m'', sup = log support by any m', sure = share of the most likely m', near / mode = log(m'/size) of the nearest / most likely m';  b56, b5617 = log ratio 'same m' for both' against 'independent m'';  mu = log size from f10 and f11, dm = log((f05+488)/(f02+61)) - mu"""

import numpy as np, pandas as pd
from numba import njit

C = dict(
    f02=(-1.2927821874095526, 0.0015570926725156317),
    f03=(-0.6374992486512288, 0.004263467231825279),
    f05=(-0.7820344292920404, 2.0515958607724882e-05),
    f06=(-1.2899367831107547, 2.0862033844886825e-05),
    f10=(-0.8262964860358385, 0.002255952144270476),
    f11=(-1.6989938963064828, 0.11704853937238402),
    f12=(-0.905246429512947, 0.003444539751528187),
    f17=(-5.615715353566564, 9.513853294704233e-06),
    f21=(-2.2700713533205943, 2.9988924821624025e-05),
    f22=(-0.843393620780758, 0.0059029632002073635),
)
MX = 400
MH = 130


@njit(cache=True)
def pair(m, se, G):
    """standard error and skewness of m whole numbers: hits / expected hits over the sums T = 0 .. m-1 (0: impossible)"""
    f = m * m * (m - 1.0)
    a = max(se - 0.51e-5, 0) ** 2 * f
    b = (se + 0.51e-5) ** 2 * f
    hit = 0
    w = max(b - a, 1e-9)
    s = se * np.sqrt(m)
    h = (m - 1.0) * (m - 2.0) / m * s**3
    d = h * 0.51e-5 + 1e-7
    e = max(w / 2, 1e-9) * min(1.0, 2 * d / 6)
    if s * s * (m - 1) < 0.4:
        return 0.0
    for T in range(m):
        r = (T * (m - T)) % (2 * m)
        v = r + 2.0 * m * np.ceil((a - 1e-6 - r) / (2.0 * m))
        k = 0
        while v <= b + 1e-6 and k < 60:
            H = (m - 1.0) * (m - 2.0) / m * (max(v, 0.0) / (m * (m - 1.0))) ** 1.5
            c = G * H + 3.0 * T * (v + float(T) * T) / m / m - 2.0 * float(T) ** 3 / m / m
            z = (c - T) / 6
            if v > 0 and abs(z - np.rint(z)) * 6 <= H * 0.51e-5 + 1e-7:
                hit += 1
            v += 2.0 * m
            k += 1
    return hit / e


@njit(cache=True)
def pairs(M, se, G, pm, mu, sd, g):
    """per row: ratio for the known m (M, 0 = unknown), averaged over p(m), averaged over p(m | f10, f11)"""
    n = len(M)
    O = np.ones((n, 3))
    for i in range(n):
        if se[i] <= 0:
            continue
        if M[i] >= 8:
            O[i, 0] = pair(M[i], se[i], G[i]) if M[i] <= MX else 1.0
        s = 0.0
        t = 0.0
        q = 0.0
        u = 0.0
        for m in range(8, MH + 1):
            x = pair(m, se[i], G[i])
            w = pm[m]
            z = (np.log(m) - mu[i]) / sd
            y = np.exp(-0.5 * z * z) / m if m >= g[i] else 0.0
            s += w * x
            q += w
            t += y * x
            u += y
        r = 1.0 - min(q, 1.0)
        O[i, 1] = s + r
        o = 0.0
        for m in range(MH + 1, 1200):
            z = (np.log(m) - mu[i]) / sd
            if z > 5:
                break
            o += np.exp(-0.5 * z * z) / m if m >= g[i] else 0.0
        O[i, 2] = (t + o) / max(u + o, 1e-12) if u + o > 0 else 1.0
    return O


def den(v, M=120):
    """smallest denominator of f21 (steps of 1e-5; the zero lies 0.35 steps below the smallest value)"""
    d = np.arange(1, M + 1.0)
    x = (v[:, None] - 0.35) / 1e5 * d
    ok = np.abs(x - np.rint(x)) <= d * 0.56e-5
    return np.where(ok.any(1), ok.argmax(1) + 1, M + 1)


def codes(D):
    K = {c: np.rint((D[c].values.astype(float) - z) / u) for c, (z, u) in C.items()}
    L = np.maximum(K['f02'], -60) + 61
    A = np.maximum(K['f05'], -487) + 488
    return K, L, A


def kde(x, s, g):
    g = np.asarray(g, float)
    h = np.histogram(np.clip(x, g[0], g[-1]), len(g), (g[0] - (g[1] - g[0]) / 2, g[-1] + (g[1] - g[0]) / 2))[
        0
    ].astype(float)
    k = np.exp(-0.5 * (np.subtract.outer(g, g) / s) ** 2)
    p = (k / k.sum(0)) @ h
    return p / p.sum() * 0.98 + 0.02 / len(g)


MM = 300
SG = np.array([0.06, 0.25, 0.7])


@njit(cache=True)
def seone(m, se):
    """standard error alone: allowed values V = m^2 (m-1) se^2 = T(m-T) mod 2m in the rounding window / expected number"""
    f = m * m * (m - 1.0)
    lo = max(se - 0.505e-5, 0) ** 2 * f
    hi = (se + 0.505e-5) ** 2 * f
    w = hi - lo
    hit = 0
    if w > 40:
        return 1.0
    seen = np.zeros(2 * m, np.uint8)
    for T in range(m):
        seen[(T * (m - T)) % (2 * m)] = 1
    cl = seen.sum()
    v = np.ceil(lo - 1e-7)
    while v <= hi + 1e-7:
        if seen[int(v) % (2 * m)]:
            hit += 1
        v += 1
    return hit / max(w * cl / (2.0 * m), 1e-6)


@njit(cache=True)
def lik(A, se, G, al, s1, bl, s2):
    """likelihood of f05 (A = m' L'), of f06 alone, of f06 and f17 for every donor count m'; al, bl = level and slope of log L and log se against log m'"""
    n = len(A)
    O = np.zeros((3, n, MM + 1))
    for i in range(n):
        for m in range(8, MM + 1):
            lm = np.log(m)
            q = int(A[i])
            if q % m == 0:
                L = q // m
                if L >= 61:
                    z = (np.log(L) - al[0] - al[1] * lm) / s1
                    O[0, i, m] = np.exp(-0.5 * z * z) / L / s1 + 1e-9 / L
            if se[i] > 0:
                z = (np.log(se[i]) - bl[0] - bl[1] * lm) / s2
                d = np.exp(-0.5 * z * z) / s2 + 1e-3
                O[1, i, m] = d * seone(m, se[i]) if m <= 60 else d
                O[2, i, m] = d * pair(m, se[i], G[i]) if m <= MH else d
    return O


@njit(cache=True)
def stats(L, ref, p, sg):
    n, M = L.shape
    S = len(sg)
    O = np.zeros((n, S + 4))
    ln = np.log(np.maximum(np.arange(M), 1))
    K = np.zeros((S, M))
    for i in range(n):
        for s in range(S):
            z = 0.0
            for m in range(8, M):
                K[s, m] = p[m] * np.exp(-0.5 * ((ln[m] - ref[i]) / sg[s]) ** 2) + 1e-12
                z += K[s, m]
            for m in range(8, M):
                K[s, m] /= z
        t = 0.0
        b = -1.0
        bm = 8
        q = np.zeros(S)
        dn = 99.0
        for m in range(8, M):
            w = L[i, m]
            if w <= 0:
                continue
            e = p[m] * w
            t += e
            if e > b:
                b = e
                bm = m
            if abs(ln[m] - ref[i]) < abs(dn):
                dn = ln[m] - ref[i]
            for s in range(S):
                q[s] += K[s, m] * w
        if t > 0:
            for s in range(S):
                O[i, s] = np.log(q[s] / t + 1e-4)
            O[i, S] = ln[bm] - ref[i]
            O[i, S + 1] = np.log(t + 1e-9)
            O[i, S + 2] = b / t
            O[i, S + 3] = max(min(dn, 3.0), -3.0)
        else:
            O[i, S + 1] = -20.0
            O[i, S + 3] = 4.0
    return O


def bf(P, Q, p):
    a, b = P @ p, Q @ p
    return np.where((a > 0) & (b > 0), np.log((P * Q) @ p / np.maximum(a * b, 1e-300) + 1e-4), 0.0)


def donors(KR, k, ok, fz, b, K, L, A):
    """KR codes, k counts, ok usable rows of the reference; fz, b = regression of log m on f10 and f11; K, L, A codes of the scored rows"""
    ok = ok & (k <= MM)
    lm = np.log(k[ok])
    g = np.log(np.maximum(np.arange(MM + 1), 1))
    p = np.zeros(MM + 1)
    u, c = np.unique(k[ok].astype(int), return_counts=True)
    for x, y in zip(u, c):
        e = np.exp(-0.5 * ((g[8:] - np.log(x)) / 0.12) ** 2) / np.arange(8, MM + 1)
        p[8:] += y * e / e.sum()
    p = p / p.sum() * 0.98
    p[8:] += 0.02 / (MM - 7)
    f = lambda y: (lambda c: (c, np.std(y - c[0] - c[1] * lm)))(
        np.linalg.lstsq(np.column_stack([np.ones(ok.sum()), lm]), y, rcond=None)[0]
    )
    al, s1 = f(np.log(np.maximum(KR['f02'][ok], -60) + 61))
    bl, s2 = f(np.log(np.maximum(KR['f06'][ok], 1) / 1e5))
    s2 = min(s2, 1.2)
    mu = np.clip(fz(K) @ b, 2, 6.5)
    X = lik(
        np.maximum(A, 1).astype(np.float64),
        np.maximum(K['f06'], 0) / 1e5,
        (K['f17'] - 574456) / 1e5,
        al,
        s1,
        bl,
        s2,
    )
    F = {}
    N = ('t0', 't1', 't2', 'mode', 'sup', 'sure', 'near')
    for j, (nm, use) in enumerate(
        (
            ('f05', ('t0', 't1', 't2', 'sup', 'sure', 'near')),
            ('f06', ('t1', 't2', 'sup', 'mode')),
            ('f617', ('t0', 't1', 't2', 'sup', 'sure', 'mode')),
        )
    ):
        O = stats(X[j], mu, p, SG)
        F.update({f'{nm}_{c}': O[:, N.index(c)] for c in use})
    F['b56'], F['b5617'], F['mu'], F['dm'] = (
        bf(X[0], X[1], p),
        bf(X[0], X[2], p),
        mu,
        np.log(np.clip(A / L, 3, 1500)) - mu,
    )
    return pd.DataFrame({'a32d_' + c: v for c, v in F.items()})


def feats(R, D):
    K, L, A = codes(R)
    KR = K
    m = A / L
    k = np.rint(m)
    ok = (np.abs(m - k) < 1e-6) & (k >= 8) & (k <= MX)
    g = np.log(np.arange(1, MX + 1))
    pm = np.zeros(MX + 1)
    u, c = np.unique(k[ok].astype(int), return_counts=True)
    for a, b in zip(u, c):
        pm[8:] += (
            b
            * np.exp(-0.5 * ((g[7:] - np.log(a)) / 0.1) ** 2)
            / np.arange(8, MX + 1)
            / np.exp(-0.5 * ((g[7:] - np.log(a)) / 0.1) ** 2).__truediv__(np.arange(8, MX + 1)).sum()
        )
    pm = pm / pm.sum() * 0.98
    pm[8:] += 0.02 / (MX - 7)
    ga = np.arange(4, 15, 0.05)
    pa = kde(np.log(A[ok]), 0.2, ga) / 0.05
    f = lambda K: np.column_stack(
        [
            np.ones(len(K['f10'])),
            np.log(np.maximum(K['f10'], 0) + 12),
            np.log(np.maximum(K['f11'], 0) + 3),
            np.log(np.maximum(K['f10'], 0) + 12) ** 2,
            np.log(np.maximum(K['f11'], 0) + 3) ** 2,
            np.log(np.maximum(K['f10'], 0) + 12) * np.log(np.maximum(K['f11'], 0) + 3),
        ]
    )
    Z = f(K)[ok]
    y = np.log(k[ok])
    w = np.ones(ok.sum())
    for _ in range(30):
        b = np.linalg.lstsq(Z * w[:, None], y * w, rcond=None)[0]
        r = y - Z @ b
        s = 1.48 * np.median(np.abs(r))
        w = 1 / np.sqrt(1 + (r / (2.5 * s)) ** 2)
    sd = max(np.sqrt(np.mean(np.clip(r, -3 * s, 3 * s) ** 2)), 0.05)
    z0 = np.mean(K['f06'][ok] == 0)
    zg = np.mean(K['f17'][ok] == 574456)
    kR, okR = k, ok
    K, L, A = codes(D)
    m = A / L
    k = np.rint(m)
    hit = np.abs(m - k) < 1e-6
    lg = lambda v, lo=-8.0, hi=12.0: np.clip(np.log(np.maximum(v, 1e-12)), lo, hi)
    km = np.clip(k, 1, MX).astype(int)
    e25 = np.where(
        hit & (k >= 8) & (k <= MX),
        lg(pm[km] * A / np.interp(np.log(np.maximum(A, 1)), ga, pa)),
        np.where(hit & (k > MX) & (k < 1.5 * MX), 0.0, -8.0),
    )
    mu = f(K) @ b
    g11 = K['f11'] + 3
    M = np.where(hit & (k >= 8), np.minimum(k, 5000), 0).astype(np.int64)
    se, G = np.maximum(K['f06'], 0) / 1e5, (K['f17'] - 574456) / 1e5
    O = pairs(M, se, G, pm, mu, sd, np.minimum(g11, 60))
    zero = (K['f06'] <= 0) | (K['f17'] == 574456)
    e0 = np.where(
        K['f06'] <= 0,
        np.where(K['f17'] == 574456, -np.log(max(zg, 1e-3)), -8.0),
        np.where(K['f17'] == 574456, 0.0, 0.05),
    )
    q = [np.where(K['f06'] <= 0, 0.0, lg(O[:, j], -8.0, 10.0)) for j in range(3)]
    q[0] = np.where(M > 0, q[0], 0.0)
    z = np.where(M > 0, np.clip((np.log(np.maximum(M, 1)) - mu) / sd, -9, 9), 0.0)
    e10 = np.where(M > 0, np.clip(1.0 - 0.5 * z**2, -6, 1.0), 0.0)
    r11 = np.where(M > 0, np.log(np.maximum(M, 1) / np.maximum(g11, 0.5)), 0.0)
    v11 = (M > 0) & (g11 > M)
    d1, d2 = K['f12'] + 15 - K['f22'], K['f12'] + 15 - K['f03']
    eq = ((d1 == 0) & (K['f22'] > 0)) | ((d2 == 0) & (K['f03'] > 0))
    vb = (d1 < 0) * 1.0 + (d2 < 0)
    e12 = np.where(vb > 0, -6.0, np.where(eq, 3.0, -0.2))
    hid = np.where(M > 0, q[0], q[2])
    F = dict(
        all=e25 + hid + e0 + e10 + np.where(v11, -6.0, 0.0) + e12,
        m25=e25,
        m=np.log(np.maximum(M, 1)),
        s617=q[0],
        s617p=q[1],
        s617h=q[2],
        z10=z,
        r11=r11,
        v=v11 * 1.0 + vb,
        s0=e0,
        d12a=np.sign(d1) * np.log1p(np.abs(d1)),
        d12b=np.sign(d2) * np.log1p(np.abs(d2)),
        eq=eq * 1.0,
        d21=np.log(den(K['f21'])),
    )
    return pd.concat(
        [pd.DataFrame({'a32_' + c: v for c, v in F.items()}), donors(KR, kR, okR, f, b, K, L, A)], axis=1
    ).astype(np.float32)
