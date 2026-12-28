"""T04: every row describes a hidden list of n items with x (0.01), y (0.001, nearly the same for all items of a row), r = 60*y/x and a starting time.  n is in no column.
  x: f07 = sum (whole), f25 = min, f13 = 10 % quantile, f05 = 25 % quantile, f22 = quartile distance (0.01), f17 = second largest, f16 = max (0.1), f01 = sd (0.01), f12 = standard error sd/sqrt(n) (0.001)
  y: f10 = sum (0.01), f21 = min, f11 = median, f24 = max (0.001);   r: f18 = 10 % quantile, f04 = quartile distance (0.001), f15 = adjusted skewness (0.01)
  time: f23 = mean distance of two items = A/(n-1), f06 = its sd (0.01), A <= 176;   f08 = K <= n;  f09 = a/n (4 decimals), f19 = entropy of a split k / n (3 decimals)
All 2,618 released real rows have an n that satisfies se, sum, share, entropy and K <= n together; it is unique in 98.9 %.
feats(R, D): zeros and steps are constants of the released real rows; fitted on R: distributions of n/K, A and of the deviation of f04 from its prediction.  Per row the n with the best total support; per part + log(1/chance) when it agrees, -6 when not.
  a_all sum, a_ok / a_bad number of agreeing / failing parts, a_<part>, a_dev* log ratio listed / predicted value;  donor counts: d_c = log(n'/n0) of the count n' that column (pair) c belongs to, n0 = expected n for the listed K; x_cd: one n' fits c and d (2 = the row's own n, 1 = another one)"""

import numpy as np, pandas as pd
from numba import njit

C = dict(
    f01=(-0.950289751, 0.0028815905896, 27),
    f04=(-0.560369084, 0.0011171383974, 24),
    f05=(-3.073652436, 0.0034762026562, 0),
    f06=(-0.920623292, 0.00082832916798, 8),
    f07=(-0.456699004, 0.00062245919168, 10),
    f08=(-0.912030486, 0.025407836361, 2),
    f09=(-0.715350104, 0.00081100504838, 0),
    f10=(-0.552057415, 0.00071793111733, 2),
    f11=(-1.761707235, 0.0095260735738, 0),
    f12=(-1.18085862, 0.0015347246083, 22),
    f13=(-2.413664321, 0.003473189333, 0),
    f15=(-1.47827772, 0.0029578136208, -212),
    f16=(-0.435972969, 0.0028469060221, 45),
    f17=(-2.697949617, 0.018459156458, 16),
    f18=(-1.638284915, 0.0021543931568, 3),
    f19=(-2.247146873, 0.004819278716, 0),
    f21=(-1.680696819, 0.0093090307074, 0),
    f22=(-2.155785623, 0.0051957041918, 0),
    f23=(-0.949141014, 0.00090980026811, 10),
    f24=(-1.872186451, 0.0095251319285, 1),
    f25=(-1.283673171, 0.0030739032775, 0),
)
COL = [
    'f01',
    'f12',
    'f07',
    'f25',
    'f13',
    'f05',
    'f22',
    'f17',
    'f16',
    'f10',
    'f21',
    'f11',
    'f24',
    'f18',
    'f04',
    'f15',
    'f23',
    'f06',
    'f08',
    'f09',
    'f19',
]
PART = ['se', 'sum', 'shr', 'ent', 'K', 'gap', 'gsd', 'ord', 'qua', 'tot', 'sd', 'q10', 'iqr', 'skw']
NP = len(PART)
BAD = -6.0
CAP = 8.0
NM = 1600


@njit(cache=True)
def shr(k, n):
    if k <= 0:
        return 0.0
    x = k * n / 1e4
    h = 0.5 * n / 1e4
    return min(-np.log(max(min(1.0, 2 * h), 1e-9)), CAP) if abs(x - np.rint(x)) <= h * 1.04 + 1e-9 else BAD


@njit(cache=True)
def ent(k, n):
    """is k = 1000 * entropy of a split j / n ?"""
    if k <= 0:
        return 0.3
    if n > 900:
        return 0.0
    lo = 1
    hi = n // 2
    if hi < 1:
        return BAD
    def_ = 0
    while lo < hi:
        m = (lo + hi) // 2
        p = m / n
        h = -1e3 * (p * np.log(p) + (1 - p) * np.log(1 - p))
        if h < k - 0.505:
            lo = m + 1
        else:
            hi = m
    p = lo / n
    h = -1e3 * (p * np.log(p) + (1 - p) * np.log(1 - p))
    ch = min(1.0, (n // 2) / 420.0)
    return -np.log(ch) if abs(h - k) <= 0.505 else BAD


@njit(cache=True)
def lists(n, x1, q10, q25, q75, xs, xm, lo, hi):
    """bounds for the sorted values x_0 .. x_(n-1); False when the quantiles contradict each other"""
    e = 0.0052
    for j in range(n):
        lo[j] = max(x1 - e, 0.0)
        hi[j] = xm + 0.052
    hi[0] = x1 + e
    lo[n - 1] = xm - 0.052
    lo[n - 2] = max(xs - 0.052, lo[n - 2])
    for j in range(n - 1):
        hi[j] = min(hi[j], xs + 0.052)
    hi[0] = min(hi[0], x1 + e)
    ok = True
    for it in range(3):
        for t in range(3):
            q = q10 if t == 0 else (q25 if t == 1 else q75)
            w = e if t < 2 else 2 * e
            h = (n - 1) * (0.1 if t == 0 else (0.25 if t == 1 else 0.75))
            i = int(h + 1e-9)
            f = h - i
            if f < 1e-6:
                lo[i] = max(lo[i], q - w)
                hi[i] = min(hi[i], q + w)
                continue
            hi[i] = min(hi[i], q + w)
            lo[i + 1] = max(lo[i + 1], q - w)
            a = (q - w - (1 - f) * hi[i]) / f
            b = (q + w - (1 - f) * lo[i]) / f
            lo[i + 1] = max(lo[i + 1], a)
            hi[i + 1] = min(hi[i + 1], b)
            a = (q - w - f * hi[i + 1]) / (1 - f)
            b = (q + w - f * lo[i + 1]) / (1 - f)
            lo[i] = max(lo[i], a)
            hi[i] = min(hi[i], b)
        for j in range(1, n):
            lo[j] = max(lo[j], lo[j - 1])
        for j in range(n - 2, -1, -1):
            hi[j] = min(hi[j], hi[j + 1])
    for j in range(n):
        if lo[j] > hi[j] + 0.004 * (1 + lo[j] * 0.02):
            ok = False
        if lo[j] > hi[j]:
            m = (lo[j] + hi[j]) / 2
            lo[j] = m
            hi[j] = m
    return ok


@njit(cache=True)
def spread(n, lo, hi, T):
    """smallest and largest sd of values within the bounds with sum T"""
    s = 0.0
    for j in range(n):
        s += lo[j]
    r = T - s
    q = 0.0
    for j in range(n - 1, -1, -1):
        g = hi[j] - lo[j]
        if r >= g:
            q += hi[j] * hi[j]
            r -= g
        else:
            v = lo[j] + max(r, 0.0)
            q += v * v
            r = 0.0
    a = lo[0]
    b = hi[n - 1]
    for _ in range(26):
        m = (a + b) / 2
        s = 0.0
        for j in range(n):
            s += min(max(m, lo[j]), hi[j])
        if s < T:
            a = m
        else:
            b = m
    z = 0.0
    for j in range(n):
        v = min(max(m, lo[j]), hi[j])
        z += v * v
    return np.sqrt(max(z - T * T / n, 0.0) / (n - 1)), np.sqrt(max(q - T * T / n, 0.0) / (n - 1))


@njit(cache=True)
def quant(n, x, p, lo, hi, yl, yh, up):
    """bound of the p quantile of r = 60 y / x"""
    h = (n - 1) * p
    i = int(h + 1e-9)
    f = h - i
    j = n - 1 - i
    if up:
        a = 60 * yh / max(lo[j], 0.02)
        b = 60 * yh / max(lo[j - 1], 0.02) if f > 1e-9 else 0.0
    else:
        a = 60 * yl / max(hi[j], 0.02)
        b = 60 * yl / max(hi[j - 1], 0.02) if f > 1e-9 else 0.0
    return (1 - f) * a + f * b


@njit(cache=True)
def full(v, n, gA, tol, lo, hi, E, O):
    sd, se, T, x1, q10, q25, iq, xs, xm, S, y1, ym, y2, q1r, iqr, g1, gm, gs, K, f9, f19 = v
    E[:] = 0.0
    O[:] = 0.0
    q75 = q25 + iq
    w = 0.0052 + 0.00052 * np.sqrt(n)
    r = abs(se * np.sqrt(n) - sd)
    E[0] = min(-np.log(min(1.0, 2 * w / max(0.6 * sd, 0.02))), CAP) if r <= w else BAD
    a = n * max(y1 - 0.00052, 0.0)
    b = n * (y2 + 0.00052)
    E[1] = (
        min(max(-np.log(min(1.0, (b - a + 0.01) / max(0.8 * S, 0.02))), 0.2), CAP)
        if (S >= a - 0.0052 and S <= b + 0.0052)
        else BAD
    )
    E[2] = shr(f9, n)
    E[3] = ent(f19, n)
    A = gm * (n - 1) / 100
    A = min(A, 174.5) if A - 0.0052 * (n - 1) <= 176.7 else A
    i = int(A / 2.2)
    E[5] = gA[i] if (i < 80 and i >= 0) else BAD
    b = gs / max(gm * np.sqrt(n - 1.0), 1e-9)
    E[6] = 0.3 if b <= 1.02 else BAD
    bad = (
        (x1 > q10 + 0.011)
        + (q10 > q25 + 0.011)
        + (q75 > xs + 0.07 if n > 4 else xs > q75 + 0.07)
        + (xs > xm + 0.11)
    )
    E[7] = 0.5 if bad == 0 else -2.5 * bad
    if n < 4:
        return
    ok = lists(n, x1, q10, q25, q75, xs, xm, lo, hi)
    sl = 0.0
    sh = 0.0
    for j in range(n):
        sl += lo[j]
        sh += hi[j]
    E[8] = (3.0 if n <= 5 else (0.6 if n <= 8 else 0.3)) if ok else BAD
    if ok:
        E[9] = (
            min(max(-np.log(min(1.0, (sh - sl + 1) / max(0.8 * T, 1.0))), 0.1), CAP)
            if (T >= sl - 0.52 and T <= sh + 0.52)
            else BAD
        )
        O[0] = np.log(max(T + 0.5, 0.05) / ((sl + sh) / 2 + 0.5))
        T1 = min(max(T, sl), sh)
        a, b = spread(n, lo, hi, max(T1 - 0.5, sl))
        c, d = spread(n, lo, hi, min(T1 + 0.5, sh))
        e, f = spread(n, lo, hi, T1)
        a = min(a, c, e)
        b = max(b, d, f)
        O[1] = np.log(max(sd + 0.03, 0.005) / ((a + b) / 2 + 0.03))
        if n <= 8 and T >= sl - 0.52 and T <= sh + 0.52:
            for j in range(n):
                x = lo[j]
                y = hi[j]
                hi[j] = min(y, x + max(T + 0.5 - sl, 0.0) + 1e-6)
                lo[j] = max(x, y - max(sh - T + 0.5, 0.0) - 1e-6)
        E[10] = (
            min(max(-np.log(min(1.0, (b - a + 0.012) / max(0.8 * sd, 0.02))), 0.1), CAP)
            if (sd >= a - 0.0075 and sd <= b + 0.0075)
            else (BAD if (sd < a * 0.985 - 0.02 or sd > b * 1.015 + 0.02) else -2.0)
        )
        yl = max(min(y1, S / n) - 0.00052, 0.0001)
        yh = max(y2, S / n) + 0.00052
        a = quant(n, 0, 0.1, lo, hi, yl, yh, False)
        b = quant(n, 0, 0.1, lo, hi, yl, yh, True)
        O[2] = np.log(max(q1r + 0.02, 0.004) / ((a + b) / 2 + 0.02))
        E[11] = (
            min(max(-np.log(min(1.0, (b - a + 0.002) / max(0.8 * q1r, 0.05))), 0.1), CAP)
            if (q1r >= a * 0.999 - 0.0025 and q1r <= b * 1.001 + 0.0025)
            else BAD
        )
        p = 60 * (S / n) * (1 / max(q25, 0.02) - 1 / max(q75, 0.02))
        O[3] = np.log(max(iqr + 0.03, 0.005) / max(p + 0.03, 0.005))
        t = (
            tol[min(n, 60)]
            + 0.012 / max(q25, 0.02) * (1 + q25 / max(iq, 0.05))
            + (y2 - y1 + 0.001) / max(ym, 0.02)
            + 0.0015 / max(p, 0.002)
        )
        z = abs(O[3]) / t
        E[12] = min(max(-np.log(min(1.0, t)), 0.1), CAP) if z <= 1 else max(-1.5 * z, BAD)
        if n <= 6:
            m = 0.0
            s2 = 0.0
            s3 = 0.0
            for j in range(n):
                m += 1 / max((lo[j] + hi[j]) / 2, 0.02) / n
            for j in range(n):
                u = 1 / max((lo[j] + hi[j]) / 2, 0.02) - m
                s2 += u * u / n
                s3 += u * u * u / n
            g = s3 / max(s2, 1e-12) ** 1.5 * np.sqrt(n * (n - 1.0)) / (n - 2.0)
            O[4] = g1 - g
            w = (
                0.12
                + 3.0 * (hi[n // 2] - lo[n // 2]) / max(sd, 0.05)
                + 2.0 * (y2 - y1) / max(ym, 0.02) / max(sd / max(T / n, 0.05), 0.02)
            )
            if n <= 5:
                E[13] = (
                    min(max(-np.log(min(1.0, w / 2)), 0.1), 4.0)
                    if abs(g1 - g) <= w
                    else max(-2 * abs(g1 - g) / w, -4.0)
                )
    else:
        E[9] = -1.0
        E[10] = -1.0
        E[11] = -1.0
        E[12] = -1.0
    if abs(g1) > np.sqrt(n) + 0.006:
        E[13] = BAD


@njit(cache=True)
def run(V, lp, gA, tol):
    m = len(V)
    KT = 5
    Z = np.zeros((m, NP + 5 + 6))
    E = np.zeros(NP)
    O = np.zeros(5)
    H = np.zeros((KT, NP))
    U = np.zeros((KT, 5))
    top = np.zeros(KT)
    tn = np.zeros(KT, np.int64)
    lo = np.zeros(NM + 5)
    hi = np.zeros(NM + 5)
    nb = lp.shape[0]
    nj = lp.shape[1]
    for i in range(m):
        v = V[i]
        sd, se, T, x1, q10, q25, iq, xs, xm, S, y1, ym, y2, q1r, iqr, g1, gm, gs, K, f9, f19 = v
        top[:] = -1e9
        tn[:] = 0
        ns = (sd / max(se, 1e-4)) ** 2
        nS = S / max(ym, 5e-4)
        n0 = max(int(K), 4)
        n1 = min(int(max(2.2 * n0 + 20, min(max(ns, nS) * 1.05 + 3, 6 * n0 + 60))), NM)
        mu = (q25 + q25 + iq) / 2
        for n in range(4, n1 + 1):
            b = min(int(np.log(max(K, 4.0) / 4) * 5), nb - 1)
            j = min(max(int(np.log(max(n, 1) / max(K, 1.0)) * 20 + 4), 0), nj - 1)
            t = lp[b, j] if n >= K else -9.0
            w = 0.0052 + 0.00052 * np.sqrt(n)
            t += (
                min(-np.log(min(1.0, 2 * w / max(0.6 * sd, 0.02))), CAP)
                if abs(se * np.sqrt(n) - sd) <= w
                else max(-5.0, -1 - abs(np.log(n / max(ns, 0.5))) * 8)
            )
            a = n * max(y1 - 0.00052, 0.0)
            b = n * (y2 + 0.00052)
            t += (
                min(max(-np.log(min(1.0, (b - a + 0.01) / max(0.8 * S, 0.02))), 0.2), CAP)
                if (S >= a - 0.0052 and S <= b + 0.0052)
                else max(-5.0, -1 - abs(np.log(n / max(nS, 0.5))) * 8)
            )
            t += max(shr(f9, n), -4.0) + max(ent(f19, n), -4.0)
            A = gm * (n - 1) / 100
            A = min(A, 174.5) if A - 0.0052 * (n - 1) <= 176.7 else A
            q = int(A / 2.2)
            t += max(gA[q], -4.0) if (q < 80 and q >= 0) else -5.0
            t -= min(abs(np.log((T + 1) / (n * mu + 1))) * 2, 3.0)
            j = np.argmin(top)
            if t > top[j]:
                top[j] = t
                tn[j] = n
        bs = -1e9
        bj = 0
        for j in range(KT):
            if tn[j] == 0:
                H[j] = BAD
                continue
            full(v, tn[j], gA, tol, lo, hi, E, O)
            b = min(int(np.log(max(K, 4.0) / 4) * 5), nb - 1)
            q = min(max(int(np.log(max(tn[j], 1) / max(K, 1.0)) * 20 + 4), 0), nj - 1)
            E[4] = lp[b, q] if tn[j] >= K else BAD
            H[j] = E
            U[j] = O
            s = 0.0
            for q in range(NP):
                s += E[q]
            if s > bs:
                bs = s
                bj = j
        ok = 0
        bad = 0
        for q in range(NP):
            ok += H[bj, q] > 0.45
            bad += H[bj, q] <= -2.4
        n = max(tn[bj], 1)
        Z[i, 0] = bs
        Z[i, 1] = ok
        Z[i, 2] = bad
        Z[i, 3] = np.log(n)
        Z[i, 4] = np.log(n / max(K, 1.0))
        Z[i, 5 : 5 + NP] = H[bj]
        Z[i, 5 + NP : 10 + NP] = U[bj]
        Z[i, 10 + NP] = min(gm * (n - 1) / 100, 300.0) / 100
    return Z


EL = ['se', 'sum', 'shr', 'ent', 'tot', 'gap']
NE = len(EL)
XP = [(a, b) for a in range(NE) for b in range(a + 1, NE)]
NX = 600


@njit(cache=True)
def donors(V, rat, XP):
    m = len(V)
    npa = len(XP)
    d = np.full((m, NE + 3), 4.0)
    x = np.zeros((m, npa))
    ok = np.zeros((NE, NX), np.bool_)
    lo = np.zeros(NX + 5)
    hi = np.zeros(NX + 5)
    for i in range(m):
        sd, se, T, x1, q10, q25, iq, xs, xm, S, y1, ym, y2, q1r, iqr, g1, gm, gs, K, f9, f19 = V[i]
        ok[:] = False
        q75 = q25 + iq
        n0 = max(K, 3.0) * np.exp(rat[min(int(np.log(max(K, 4.0) / 4) * 5), len(rat) - 1)])
        for n in range(3, NX):
            ok[0, n] = abs(se * np.sqrt(n) - sd) <= 0.0052 + 0.00052 * np.sqrt(n)
            ok[1, n] = S >= n * max(y1 - 0.00052, 0.0) - 0.0052 and S <= n * (y2 + 0.00052) + 0.0052
            ok[2, n] = f9 > 0 and shr(f9, n) > 0
            ok[3, n] = f19 > 0 and ent(f19, n) > -1
            a = 0.15 * x1 + 0.15 * q10 + 0.5 * q25 + 0.25 * q75
            b = 0.1 * q10 + 0.15 * q25 + 0.5 * q75 + 0.25 * xs
            ok[4, n] = T >= (n - 2) * a + xs + xm - xm * 0.3 - 1 and T <= (n - 2) * b + xs + xm + xm * 0.3 + 1
            A = gm * (n - 1) / 100
            ok[5, n] = A > 120 and A <= 176.5
        for c in range(NE):
            b = 9.0
            for n in range(3, NX):
                if ok[c, n]:
                    q = np.log(n / n0)
                    if abs(q) < abs(b):
                        b = q
            d[i, c] = min(max(b, -3.0), 3.0) if b < 9 else 4.0
        ns = (sd / max(se, 1e-4)) ** 2
        nS = S / max(ym, 5e-4)
        d[i, NE] = min(max(np.log(max(ns, 0.5) / n0), -4.0), 4.0)
        d[i, NE + 1] = min(max(np.log(max(nS, 0.5) / n0), -4.0), 4.0)
        d[i, NE + 2] = min(max(np.log(max(ns, 0.5) / max(nS, 0.5)), -4.0), 4.0)
        for j in range(npa):
            a, b = XP[j]
            t = 0.0
            for n in range(3, NX):
                if ok[a, n] and ok[b, n]:
                    if n >= K - 0.5 and n <= 1.35 * n0 + 2:
                        t = 2.0
                        break
                    t = 1.0
            x[i, j] = t
    return d, x


def values(D):
    V = {c: np.rint((D[c].values.astype(float) - C[c][0]) / C[c][1]) + C[c][2] for c in COL}
    u = dict(
        f01=100,
        f12=1000,
        f25=100,
        f13=100,
        f05=100,
        f22=100,
        f17=10,
        f16=10,
        f10=100,
        f21=1e3,
        f11=1e3,
        f24=1e3,
        f18=1e3,
        f04=1e3,
        f15=100,
    )
    return np.column_stack([V[c] / u.get(c, 1) for c in COL]).astype(np.float64)


def nfit(V):
    """n of clean rows: smallest n >= K that satisfies se, sum, share and entropy"""
    o = np.zeros(len(V))
    for i, v in enumerate(V):
        sd, se, S, y1, y2, K, f9, f19 = v[0], v[1], v[9], v[10], v[12], v[18], v[19], v[20]
        a = int(max((max(sd - 0.0052, 0) / (se + 0.00052)) ** 2 - 1, 3, K))
        b = int(min(((sd + 0.0052) / max(se - 0.00052, 1e-5)) ** 2 + 2, NM, a + 400))
        n = np.arange(a, b + 1.0)
        ok = (
            (np.abs(se * np.sqrt(n) - sd) <= 0.0052 + 0.00052 * np.sqrt(n))
            & (S >= n * (y1 - 0.00052) - 0.0052)
            & (S <= n * (y2 + 0.00052) + 0.0052)
        )
        x = f9 * n / 1e4
        ok &= np.abs(x - np.rint(x)) <= 0.5 * n / 1e4 * 1.04 + 1e-9
        for q in n[ok].astype(int):
            if q >= 4 and ent(f19, q) > -1:
                o[i] = q
                break
    return o


def feats(R, D):
    r = values(R)
    n = nfit(r)
    g = n > 0
    k, K = n[g], r[g, 18]
    nb, nj = 22, 60
    b = np.minimum((np.log(np.maximum(K, 4) / 4) * 5).astype(int), nb - 1)
    j = np.clip((np.log(k / np.maximum(K, 1)) * 20 + 4).astype(int), 0, nj - 1)
    lp = np.zeros((nb, nj))
    rat = np.zeros(nb)
    bg = np.convolve(np.bincount(j, minlength=nj), np.ones(9) / 9, 'same') + 2.0
    bg /= bg.sum()
    for i in range(nb):
        w = np.exp(-0.5 * ((b - i) / 1.2) ** 2) + 1e-9
        h = np.bincount(j, w, nj)
        h = np.convolve(h, [0.1, 0.2, 0.4, 0.2, 0.1], 'same')
        h = h / h.sum() * 0.98 + 0.02 / nj
        lp[i] = np.clip(np.log(h / (0.5 * bg + 0.5 / nj)), -5, 4)
        o = np.argsort(np.log(k / np.maximum(K, 1)))
        cw = np.cumsum(w[o])
        rat[i] = np.log(k / np.maximum(K, 1))[o][np.searchsorted(cw, cw[-1] / 2)]
    A = r[g, 16] * (k - 1) / 100
    h = np.bincount(np.minimum((A / 2.2).astype(int), 79), minlength=80).astype(float)
    h = np.convolve(h, [0.15, 0.2, 0.3, 0.2, 0.15], 'same') + 0.3
    rs = np.random.RandomState(0)
    q = np.concatenate([A * np.exp(rs.normal(0, 0.35, len(A))) for _ in range(8)])
    u = np.bincount(np.minimum((q / 2.2).astype(int), 79), minlength=80).astype(float)
    u = np.convolve(u, np.ones(7) / 7, 'same') + 0.3
    gA = np.clip(np.log(h / h.sum() / (u / u.sum())), -4, 3)
    gA[int(176.7 / 2.2) + 1 :] = BAD
    q25, q75 = r[g, 5], r[g, 5] + r[g, 6]
    p = 60 * (r[g, 9] / k) * (1 / np.maximum(q25, 0.02) - 1 / np.maximum(q75, 0.02))
    e = np.abs(np.log((r[g, 14] + 0.03) / (p + 0.03)))
    w = (q25 > 1) & (r[g, 12] - r[g, 10] < 0.004)
    tol = np.full(61, 0.05)
    for i in range(4, 61):
        c = w & (np.abs(np.log(np.minimum(k, 60) / i)) < 0.2)
        tol[i] = np.quantile(e[c], 0.98) if c.sum() > 25 else tol[i - 1]
    V = values(D)
    Z = run(V, lp, gA, tol)
    F = pd.DataFrame(
        Z,
        columns=['a_all', 'a_ok', 'a_bad', 'a_n', 'a_nK']
        + ['a_' + p for p in PART]
        + ['a_dvT', 'a_dvsd', 'a_dvq1', 'a_dviq', 'a_dvg', 'a_A'],
    )
    d, x = donors(V, rat, np.array(XP))
    for j, c in enumerate(EL):
        F['d_' + c] = d[:, j]
    F['d_nse'], F['d_nS'], F['d_seS'] = d[:, NE], d[:, NE + 1], d[:, NE + 2]
    for j, (a, b) in enumerate(XP):
        F[f'x_{EL[a]}_{EL[b]}'] = x[:, j]
    return F.fillna(0).clip(-60, 60).astype(np.float32)
