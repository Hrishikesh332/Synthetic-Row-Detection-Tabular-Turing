"""T10: every row describes a hidden list of n amounts (sorted z1 <= .. <= zn, mostly whole numbers) and the n - 1 whole distances (days) between them; n itself is not a column.
  (f05+2)/10 = smallest, (f09+22)/10 = 10 % quantile, (f03+9)/4 = 25 %, (f10+30)/2 = median, f04/4 = quartile distance, (f07+1400)/10 = 90 %, f11+15 / f15+15 / f13+140 = third / second largest / largest, f12+332 = sum,
  f16 = -0.108316128 + 0.000176602357 * standard deviation (no rounding), f08 = 2640 + 1000 * adjusted skewness;  distances: f06+2 = sum, f22+2 = largest, f17/10 = standard deviation;  f01 = 249292 + 500 * slope (amount per day)
  n follows from the upper end: n = 1 + (10 max - 10 p90) / (max - second) up to 11, n = 11 + (10 second - 10 p90) / (second - third) up to 21: whole number in 2,636 of 2,787 released real rows, and for n = 3, 4, 5 all other
  quantiles, sum, sd and skewness follow exactly (844 of 844 rows); n = 6 .. 10: the whole list can be solved from the quantiles and the sum; n = 3, 4: the distances give whole numbers (553 of 553)
feats(R, D): constants are properties of the released real rows; fitted on R: last digits given n, spread of sum / sd / skewness around the interpolated list for n >= 11.
  a_all log evidence of the best n, a_n = log n, a_ok / a_bad number of agreeing / failing parts, a_<part>;  donor counts: d_<element> = log(n' / n) of the nearest n' that this group of copied values fits, x_<a>_<b> one n' fits both (2 the own n, 1 another)"""

import numpy as np, pandas as pd
from numba import njit

C = dict(
    f01=(-9.86770074, 3.9705978713e-05, -249292),
    f03=(-1.118988239, 0.00053443971389, 9),
    f04=(-0.051559492, 2.4752569438e-05, 0),
    f05=(-0.830065075, 0.00024091245657, 2),
    f06=(-0.478417275, 0.00046873955972, 2),
    f07=(-0.122936828, 9.6954507376e-06, 1400),
    f08=(-2.94878343, 0.00089482125634, -2640),
    f09=(-0.992465462, 0.00023305760321, 22),
    f10=(-1.11712898, 0.00084139952855, 30),
    f11=(-0.089326361, 9.8918400524e-05, 15),
    f12=(-0.211591392, 3.1512785275e-05, 332),
    f13=(-0.16007717, 8.3537892932e-05, 140),
    f15=(-0.111987617, 9.8148962044e-05, 15),
    f17=(-0.421699088, 0.00015349076466, 0),
    f22=(-0.437251501, 0.00060556702358, 2),
)
COL = [
    'f05',
    'f09',
    'f03',
    'f10',
    'f04',
    'f07',
    'f11',
    'f15',
    'f13',
    'f12',
    'f16',
    'f08',
    'f06',
    'f22',
    'f17',
    'f01',
]
PART = ['p90', 'p75', 'med', 'p25', 'p10', 'dig', 'sum', 'sd', 'skew', 'gap', 'slope']
NP = len(PART)
BAD = -6.0
CAP = 8.0
NM = 90
EL = ['top', 'p75', 'low', 'mid', 'sum', 'gap']
XP = np.array([(0, 1), (0, 2), (1, 2), (0, 4), (2, 4), (0, 5), (2, 5)])


@njit(cache=True)
def sc(r, t1, t2, w):
    """log evidence of a residual r: exact (t1), rounding of parts (t2) or other, against a wide background w"""
    r = abs(r)
    p = 0.002 / w
    if r <= t1:
        p += 0.95 / (2 * t1)
    if r <= t2:
        p += 0.045 / (2 * t2)
    return min(max(np.log(p * w), BAD), CAP)


@njit(cache=True)
def rng(x, lo, hi, t, w):
    """x must lie between lo and hi (tolerance t)"""
    if x < lo - t or x > hi + t:
        return BAD
    return min(max(np.log(w / (hi - lo + 2 * t)), 0.0), 4.0)


@njit(cache=True)
def top(n, z1, Y, c3, c2, c1):
    t = n - 1.0
    w = 0.3 * abs(Y) + 20
    if n == 3:
        c3 = z1
    if n <= 11:
        return sc(Y - (10 * c1 - t * (c1 - c2)), 1.6, 6.6, w)
    if n <= 21:
        return sc(Y - (10 * c2 - (t - 10) * (c2 - c3)), 1.6, 6.6, w)
    return 0.5 if Y <= 10 * c3 + 6 else BAD


@njit(cache=True)
def q75(n, z1, A, X, Y, c3, c2, c1):
    t = n - 1.0
    U = A + X
    w = 0.3 * abs(U) + 10
    if n == 3:
        c3 = z1
    if n <= 5:
        return sc(U - (4 * c1 - t * (c1 - c2)), 1.6, 4.1, w)
    if n <= 9:
        return sc(U - (4 * c2 - (t - 4) * (c2 - c3)), 1.6, 4.1, w)
    return 0.3 if (U <= 4 * c3 + 3 and 10 * U <= 4 * Y + 30) else BAD


@njit(cache=True)
def low(n, z1, H, A, B, c3, c2, o):
    """10 % and 25 % quantile and median: evidence for p25, p10, median; o: the lowest values z2, z3"""
    o[0] = z1
    o[1] = z1
    if n == 3:
        return (
            sc(A - 2 * z1 - 2 * c2, 1.6, 3.1, 0.3 * A + 10),
            sc(H - 8 * z1 - 2 * c2, 1.6, 6.6, 0.3 * H + 10),
            sc(B - 2 * c2, 1.1, 1.6, 0.3 * B + 10),
        )
    if n == 4:
        return (
            sc(A - z1 - 3 * c3, 1.6, 3.1, 0.3 * A + 10),
            sc(H - 7 * z1 - 3 * c3, 1.6, 6.6, 0.3 * H + 10),
            sc(B - c3 - c2, 1.1, 1.6, 0.3 * B + 10),
        )
    if n == 5:
        o[0] = A / 4.0
        return (
            0.3 if A <= 2 * B + 3 else BAD,
            sc(H - 6 * z1 - A, 1.6, 6.6, 0.3 * H + 10),
            sc(B - 2 * c3, 1.1, 1.6, 0.3 * B + 10),
        )
    m = 0.3 if (B <= 2 * c3 + 1.6 and 2 * B >= A - 3) else BAD
    if n <= 10:
        z2 = (H - (11.0 - n) * z1) / (n - 1.0)
        o[0] = z2
        e = abs(z2 - np.rint(z2)) * (n - 1.0)
        a = (np.log(n - 1.0) * 0.95 if e <= 1.1 else -1.5) if (z2 >= z1 - 1.0 and 4 * z2 <= A + 4) else BAD
        o[1] = (
            A - 3 * z2
            if n == 6
            else (A / 2.0 - z2 if n == 7 else ((A - z2) / 3.0 if n == 8 else (A / 4.0 if n == 9 else z2)))
        )
        return 0.3 if o[1] >= z2 - 1.6 else BAD, a, m
    return (0.3 if 4 * H <= 10 * A + 30 else BAD), (0.3 if H >= 10 * z1 - 1.6 else BAD), m


@njit(cache=True)
def mom(v, m):
    a = 0.0
    for j in range(m):
        a += v[j]
    a /= m
    s = 0.0
    g = 0.0
    for j in range(m):
        d = v[j] - a
        s += d * d
        g += d * d * d
    if s <= 0:
        return 0.0, 0.0
    return np.sqrt(s / (m - 1.0)), (g / m) / (s / m) ** 1.5 * np.sqrt(m * (m - 1.0)) / (m - 2.0)


@njit(cache=True)
def lst(n, z1, H, A, B, X, c3, c2, c1, F, sd, o, v):
    """the ordered list for n = 3 .. 10 (sum and, from 8 on, the standard deviation are used up where needed); returns predicted sum, state (1 good, 0 not ordered)"""
    tl = 1.6
    if n == 3:
        v[0] = z1
        v[1] = c2
        v[2] = c1
        return z1 + c2 + c1, 1
    if n == 4:
        v[0] = z1
        v[1] = c3
        v[2] = c2
        v[3] = c1
        return z1 + c3 + c2 + c1, 1
    if n == 5:
        v[0] = z1
        v[1] = A / 4.0
        v[2] = c3
        v[3] = c2
        v[4] = c1
        return z1 + A / 4.0 + c3 + c2 + c1, 1
    if n == 6:
        v[0] = z1
        v[1] = o[0]
        v[2] = B - c3
        v[3] = c3
        v[4] = c2
        v[5] = c1
        return z1 + o[0] + B + c2 + c1, 1 if (B - c3 >= o[0] - tl and B - c3 <= c3 + tl) else 0
    if n == 7:
        v[0] = z1
        v[1] = o[0]
        v[2] = A / 2.0 - o[0]
        v[3] = B / 2.0
        v[4] = c3
        v[5] = c2
        v[6] = c1
        return z1 + A / 2.0 + B / 2.0 + c3 + c2 + c1, 1 if (v[2] <= v[3] + tl and v[3] <= c3 + tl) else 0
    if n == 8:
        v[0] = z1
        v[1] = o[0]
        v[2] = o[1]
        v[5] = c3
        v[6] = c2
        v[7] = c1
        i = 3
        j = 4
        r = B
        P = z1 + o[0] + o[1] + B + c3 + c2 + c1
    elif n == 9:
        v[0] = z1
        v[1] = o[0]
        v[2] = A / 4.0
        v[4] = B / 2.0
        v[6] = c3
        v[7] = c2
        v[8] = c1
        i = 3
        j = 5
        r = F - (z1 + o[0] + v[2] + v[4] + c3 + c2 + c1)
        P = F
    else:
        z7 = A + X - 3 * c3
        q = F - (z1 + o[0] + B + z7 + c3 + c2 + c1)
        a = (A - q) / 2.0
        v[0] = z1
        v[1] = o[0]
        v[2] = a
        v[3] = q - a
        v[6] = z7
        v[7] = c3
        v[8] = c2
        v[9] = c1
        i = 4
        j = 5
        r = B
        P = F
        if a < o[0] - tl or q - a < a - 2 * tl or q - a > B / 2.0 + tl or z7 < B / 2.0 - tl or z7 > c3 + tl:
            return P, 0
    s = 0.0
    s2 = 0.0
    for k in range(n):
        if k != i and k != j:
            s += v[k]
            s2 += v[k] * v[k]
    S = s + r
    Q = (n - 1.0) * sd * sd + S * S / n - s2
    d2 = 2 * Q - r * r
    t = 4 * (n - 1.0) * sd * 0.004 + 4 * tl * sd * 0.05
    if d2 < -t - 1:
        v[i] = v[j] = r / 2.0
        return P, 0
    d = np.sqrt(max(d2, 0.0))
    v[i] = (r - d) / 2.0
    v[j] = (r + d) / 2.0
    g = 1.6 + t / max(2 * d, 2.0)
    if v[i] < v[i - 1] - g or v[j] > v[j + 1] + g:
        return P, 0
    if n == 9 and (v[3] > v[4] + g or v[5] < v[4] - g):
        return P, 0
    return P, 1


@njit(cache=True)
def pw(n, z1, H, A, B, X, Y, c3, c2, c1):
    """n >= 11: sum, sd, skewness of the list that interpolates the known points"""
    t = n - 1.0
    p = np.array([0.0, 0.1 * t, 0.25 * t, 0.5 * t, 0.75 * t, 0.9 * t, t - 2, t - 1, t])
    q = np.array([z1, H / 10.0, A / 4.0, B / 2.0, (A + X) / 4.0, Y / 10.0, c3, c2, c1])
    o = np.argsort(p)
    p = p[o]
    q = q[o]
    v = np.interp(np.arange(n) * 1.0, p, q)
    s, g = mom(v, n)
    return v.sum(), s, g


@njit(cache=True)
def gap(n, sp, gm, gs):
    """n - 1 whole distances with this sum, largest and standard deviation"""
    if gm > sp + 0.1 or gm * (n - 1.0) < sp - 0.1:
        return BAD
    w = 0.3 * 10 * gs + 20
    if n == 3:
        return sc(10 * gs - 10 * abs(2 * gm - sp) / np.sqrt(2.0), 0.52, 1.1, w)
    if n == 4:
        r = sp - gm
        m = sp / 3.0
        k = 0
        h = 0
        for a in range(int(np.ceil(r / 2.0)), int(min(gm, r)) + 1):
            b = r - a
            k += 1
            if abs(10 * np.sqrt(((gm - m) ** 2 + (a - m) ** 2 + (b - m) ** 2) / 2.0) - 10 * gs) <= 0.52:
                h = 1
                break
        return min(max(np.log(w / (2.0 + min(k * 1.0, w / 2))), 0.3), CAP) if h else BAD
    Q = (n - 2.0) * gs * gs + sp * sp / (n - 1.0)
    r = sp - gm
    k = np.floor(r / gm) if gm > 0 else 0.0
    lo = gm * gm + r * r / (n - 2.0)
    hi = gm * gm * (1 + k) + (r - k * gm) ** 2
    t = 2 * (n - 2.0) * gs * 0.06 + 1.5
    if Q < lo - t or Q > hi + t:
        return BAD
    return min(max(np.log((0.6 * Q + 10) / (hi - lo + 2 * t + 1)), 0.3), 4.0)


@njit(cache=True)
def slope(n, v, sp, gm, gs, sl, sd):
    """n = 3 or 4: is the slope one of the values that the known amounts and distances allow?"""
    b = 500 * sl
    if n == 3:
        h = 0
        R = 0.0
        for i in range(3):
            for j in range(3):
                if i == j:
                    continue
                k = 3 - i - j
                for a in (gm, sp - gm):
                    m = (a + sp) / 3.0
                    s = -m * v[i] + (a - m) * v[k] + (sp - m) * v[j]
                    q = m * m + (a - m) ** 2 + (sp - m) ** 2
                    if q <= 0:
                        continue
                    c = 500 * s / q
                    R = max(R, abs(c))
                    h += abs(b - c) <= 1.6
        return (min(np.log((2 * R + 20) / 40.0), 6.0) + 0.0 if R > 40 else 0.3) if h else BAD
    if n == 4:
        r = sp - gm
        m = sp / 3.0
        h = 0
        R = 0.0
        for a in range(int(np.ceil(r / 2.0)), int(min(gm, r)) + 1):
            c = r - a
            if abs(10 * np.sqrt(((gm - m) ** 2 + (a - m) ** 2 + (c - m) ** 2) / 2.0) - 10 * gs) > 0.52:
                continue
            g = (gm, a * 1.0, c * 1.0)
            for x in range(3):
                for y in range(3):
                    if x == y:
                        continue
                    t1 = g[x]
                    t2 = t1 + g[y]
                    u = (t1 + t2 + sp) / 4.0
                    q = u * u + (t1 - u) ** 2 + (t2 - u) ** 2 + (sp - u) ** 2
                    if q <= 0:
                        continue
                    for i in range(4):
                        for j in range(4):
                            if j == i:
                                continue
                            for k in range(4):
                                if k == i or k == j:
                                    continue
                                l = 6 - i - j - k
                                e = (
                                    500
                                    * (-u * v[i] + (t1 - u) * v[j] + (t2 - u) * v[k] + (sp - u) * v[l])
                                    / q
                                )
                                R = max(R, abs(e))
                                h += abs(b - e) <= 1.6
        return min(max(np.log((2 * R + 20) / 500.0), 0.3), 5.0) if h else BAD
    if sp <= 0 or sd <= 0:
        return 0.0
    return 0.3 if abs(sl) * sp <= 1.02 * sd * np.sqrt(2 * (n - 1.0)) + 1 else BAD


@njit(cache=True)
def run(V, LH, LY, LA, LX, LB, G, XP, NEL):
    N = len(V)
    O = np.zeros((N, 4 + NP))
    d = np.zeros((N, NEL))
    xx = np.zeros((N, len(XP)))
    o = np.zeros(2)
    v = np.zeros(12)
    ok = np.zeros((NEL, NM + 1), np.bool_)
    W = np.zeros((N, 3))
    for i in range(N):
        z1, H, A, B, X, Y, c3, c2, c1, F, sd, sk, sp, gm, gs, sl = V[i]
        z1 /= 10.0
        E = np.zeros(NP)
        best = -1e9
        bn = 3
        BE = np.zeros(NP)
        ok[:] = False
        base = 0.0
        if not (
            z1 <= c1 + 1
            and c3 <= c2 + 0.5
            and c2 <= c1 + 0.5
            and 10 * z1 <= H + 1
            and 4 * H <= 10 * A + 30
            and A <= 2 * B + 3
            and 10 * (A + X) <= 4 * Y + 30
            and 2 * B <= A + X + 3
        ):
            base = BAD
        for n in range(3, NM + 1):
            E[:] = 0.0
            cl = 0 if n <= 10 else (1 if n <= 20 else 2)
            E[0] = top(n, z1, Y, c3, c2, c1)
            E[1] = q75(n, z1, A, X, Y, c3, c2, c1)
            E[3], E[4], E[2] = low(n, z1, H, A, B, c3, c2, o)
            if n == 3 and abs(c3 - z1) > 1:
                E[2] = BAD
            if n >= 6:
                E[5] = (
                    LX[cl, n % 4, int(X) % 4]
                    + LB[cl, n % 2, int(B) % 2]
                    + (LA[cl, n % 4, int(A) % 4] + LH[cl, n % 10, int(H) % 10] if n > 10 else 0.0)
                    + (LY[cl, n % 10, int(Y) % 10] if n > 21 else 0.0)
                )
            E[9] = gap(n, sp, gm, gs)
            if n <= 10:
                S, st = lst(n, z1, H, A, B, X, c3, c2, c1, F, sd, o, v)
                w = 0.3 * abs(S) + 20
                if n == 9 or n == 10:
                    E[6] = 1.5 if st else BAD
                else:
                    E[6] = sc(F - S, 1.1, 0.5 * n + 1.1, w)
                s, g = mom(v, n)
                f = 0.0
                for j in range(n):
                    f = max(f, abs(v[j] - np.rint(v[j])))
                if n <= 7:
                    E[7] = (
                        (
                            sc(s - sd, 0.004, 0.05, 0.3 * sd + 5)
                            if abs(s - sd) <= 0.05
                            else sc(s - sd, 0.3, 1.5, 0.3 * sd + 5) - 1.0
                        )
                        if st
                        else BAD
                    )
                else:
                    E[7] = 1.5 if st else BAD
                a = abs(g - sk)
                E[8] = (
                    (sc(a, 0.0008, 0.02, 2.0) if a <= 0.02 else sc(a, 0.06, 0.25, 2.0) - 1.0) if st else BAD
                )
                E[10] = slope(n, v, sp, gm, gs, sl, sd) if n <= 4 else slope(n, v, sp, gm, gs, sl, sd)
                if n <= 4 and E[10] <= BAD:
                    E[10] = -4.0
            else:
                S, s, g = pw(n, z1, H, A, B, X, Y, c3, c2, c1)
                k = 0 if n <= 12 else (1 if n <= 16 else (2 if n <= 21 else 3))
                r = ((F - S) / max(S, 1.0), np.log(max(sd, 0.1) / max(s, 0.1)), sk - g)
                for j in range(3):
                    u = (r[j] - G[k, j, 0]) / G[k, j, 1]
                    bw = (0.8, 1.2, 3.0)[j]
                    E[6 + j] = (
                        max(-0.7 * np.log(1 + u * u / 2.0) * 2.0 + np.log(bw / (G[k, j, 1] * 2.5)), BAD)
                        if np.isfinite(u)
                        else BAD
                    )
                E[10] = slope(n, v, sp, gm, gs, sl, sd)
            ok[0, n] = E[0] > 0
            ok[1, n] = E[1] > 0
            ok[2, n] = E[3] > 0 and E[4] > 0
            ok[3, n] = E[2] > 0
            ok[4, n] = E[6] > 0
            ok[5, n] = E[9] > 0
            t = E.sum() + base
            if t > best:
                best = t
                bn = n
                BE[:] = E
        u = 0
        q = 0
        for j in range(NP):
            u += BE[j] > 1
            q += BE[j] <= -2.9
        O[i, 0] = best
        O[i, 1] = np.log(bn)
        O[i, 2] = u
        O[i, 3] = q
        O[i, 4:] = BE
        for c in range(NEL):
            be = 9.0
            va = 4.0
            for m in range(3, NM + 1):
                if ok[c, m]:
                    y = np.log(m / bn)
                    if abs(y) < be:
                        be = abs(y)
                        va = y
            d[i, c] = va
        for j in range(len(XP)):
            a, b = XP[j]
            t = 0.0
            if ok[a, bn] and ok[b, bn]:
                t = 2.0
            else:
                for m in range(3, NM + 1):
                    if ok[a, m] and ok[b, m]:
                        t = 1.0
                        break
            xx[i, j] = t
    return O, d, xx


def values(D):
    o = []
    for c in COL:
        x = D[c].values.astype(float)
        if c == 'f16':
            o.append((x + 0.108316128) / 0.000176602357)
            continue
        z, s, k = C[c]
        o.append(np.rint((x - z) / s) + k)
    V = np.column_stack(o)
    V[:, COL.index('f08')] /= 1000.0
    V[:, COL.index('f17')] /= 10.0
    V[:, COL.index('f01')] /= 500.0
    return np.nan_to_num(V, nan=-1e4)


def exact_n(V):
    """n from the upper end where it is exact (3 .. 21), else 0"""
    Y, c3, c2, c1 = V[:, 5], V[:, 6], V[:, 7], V[:, 8]
    with np.errstate(all='ignore'):
        a = 1 + (10 * c1 - Y) / (c1 - c2)
        b = 11 + (10 * c2 - Y) / (c2 - c3)
        f = (c1 > c2) & (np.abs(a - np.rint(a)) * (c1 - c2) <= 1.6) & (a <= 11.4) & (a > 2.5)
        g = (c2 > c3) & (np.abs(b - np.rint(b)) * (c2 - c3) <= 1.6) & (b > 10.6) & (b < 21.4)
    return np.where(
        f,
        np.rint(np.nan_to_num(a, posinf=0, neginf=0)),
        np.where(g, np.rint(np.nan_to_num(b, posinf=0, neginf=0)), 0),
    ).astype(int)


def table(n, r, m, D, al=8.0):
    """log(P(last digit | n mod m, size class) / uniform)"""
    cl = np.select([n <= 10, n <= 20], [0, 1], 2)
    H = np.zeros((3, m, D))
    np.add.at(H, (cl, n % m, r.astype(int) % D), 1.0)
    A = H.sum(0)
    A = (A + 0.05) / (A + 0.05).sum(1, keepdims=True)
    L = np.zeros((3, m, D))
    for c in range(3):
        h = H[c] + al * A
        L[c] = np.log(np.maximum(h / h.sum(1, keepdims=True), 3e-3) * D)
    return np.maximum(L, BAD)


def feats(R, D):
    r = values(R)
    n = exact_n(r)
    w = n >= 6
    r = r[w]
    n = n[w]
    LH = table(n, r[:, 1], 10, 10)
    LY = table(n, r[:, 5], 10, 10)
    LA = table(n, r[:, 2], 4, 4)
    LX = table(n, r[:, 4], 4, 4)
    LB = table(n, r[:, 3], 2, 2)
    G = np.zeros((4, 3, 2))
    z = []
    for x, m in zip(r, n):
        if m >= 11:
            S, s, g = pw(m, x[0] / 10.0, x[1], x[2], x[3], x[4], x[5], x[6], x[7], x[8])
            z.append(
                (
                    0 if m <= 12 else (1 if m <= 16 else 2),
                    (x[9] - S) / max(S, 1.0),
                    np.log(max(x[10], 0.1) / max(s, 0.1)),
                    x[11] - g,
                )
            )
    z = np.array(z)
    for k in range(4):
        u = z[z[:, 0] == min(k, 2)] if k < 3 else z[z[:, 0] == 2]
        for j in range(3):
            m = np.median(u[:, 1 + j])
            s = 1.4826 * np.median(np.abs(u[:, 1 + j] - m))
            G[k, j] = m, max(s, 1e-3) * (1.3 if k == 3 else 1.0)
    V = values(D)
    O, d, x = run(V, LH, LY, LA, LX, LB, G, XP, len(EL))
    F = pd.DataFrame(O, columns=['a_all', 'a_n', 'a_ok', 'a_bad'] + ['a_' + p for p in PART])
    for j, c in enumerate(EL):
        F['d_' + c] = d[:, j]
    for j, (a, b) in enumerate(XP):
        F[f'x_{EL[a]}_{EL[b]}'] = x[:, j]
    with np.errstate(all='ignore'):
        F['b_r'] = np.nan_to_num(np.log1p(np.abs(V[:, 15]) * V[:, 12] / np.maximum(V[:, 10], 1.0)))
    F['b_week'] = (V[:, 12] % 7 == 0) * 1.0 + (V[:, 13] % 7 == 0)
    return F.astype(np.float32)
