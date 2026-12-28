"""T18 (same data set as T02 and T10): every row describes a hidden list of n = f27 + 4 items; the number columns are summaries of several numbers of these items.
  A, whole numbers: f16 = mean (3 decimals), f07 = standard error sd/sqrt(n) (4), f12 = 10 % quantile (1), f11 = 25 % quantile and f24 = quartile distance (quarters), f22 = adjusted kurtosis (5)
     mean * n is whole: 1,064 of the 1,072 released real rows with n <= 200 (22 expected);  n * sum(x^2) = S^2 + (se * n)^2 * (n - 1) agrees modulo 2 n in all 874 rows where it says something (6 % expected)
     quantiles: the fraction of the last decimal follows from n (n = 5, 9, 13 ..: f11 and f24 whole; n = 11, 21 ..: f12 whole; n odd: even numbers of tenths);  n = 4, 5, 6: the list itself can be solved, all rows give whole ordered numbers with the right standard error and kurtosis
  C: f15 = second largest (in tens), f13 = 75 % quantile, f14 + 1200 = 90 % quantile, f05 = mean: n = 4: p90 = 2.8 p75 - 1.8 second, n = 5: p75 = second, n = 11: p90 = second (all rows), n <= 10: p90 >= second, n >= 12: p90 <= second
  D: f17 = second largest, f25 = 90 % quantile: equal for n = 11, f25 >= f17 below and f25 <= f17 above
  E, n - 1 distances: f21 = mean, f06 = sd, f20 = largest (in tens); total = f21 * (n - 1) <= 1.0136e6;  counts f18, f08 + 1, f09 + 1, f04 + 2 <= n
feats(R, D): zeros and steps are constants of the released real rows; fitted on R: distributions of the last digits given n, limit of the total.
  a_all sum of the log evidence, a_ok / a_bad number of agreeing / failing parts, a_<part>;  donor counts: d_<element> = log(n' / n) of the nearest n' the copied value (or pair) fits, x_<a>_<b>: one n' fits both (2 the own n, 1 another one), r_<count> log(count / n)"""

import numpy as np, pandas as pd
from numba import njit

C = dict(
    f01=(-1.91588508, 0.0075757562686, 2),
    f04=(-0.844735643, 0.062807204738, 2),
    f05=(-1.534671507, 4.0080653914e-05, 6),
    f06=(-1.257507375, 1.3000252648e-05, 0),
    f07=(-1.62383481, 2.7773459053e-05, 2189),
    f08=(-0.472588296, 0.023511630021, 1),
    f09=(-0.736360648, 0.046703540826, 1),
    f11=(-3.386951418, 0.017675441353, 4),
    f12=(-3.168355825, 0.0076940288055, 0),
    f13=(-1.363536634, 2.8634076423e-05, 0),
    f14=(-1.386503282, 2.3387630102e-05, 1200),
    f15=(-1.132294507, 0.00016883273468, 0),
    f16=(-3.853011675, 6.5802878504e-05, 2510),
    f17=(-0.697469024, 7.8822589451e-06, 0),
    f18=(-0.503735028, 0.022723068851, 0),
    f20=(-1.705787634, 6.4421876442e-05, 0),
    f21=(-1.279943797, 1.3960346736e-05, 0),
    f22=(-2.54730704, 4.1400340123e-06, -588081),
    f24=(-2.135675057, 0.023393546923, 0),
    f25=(-0.688501171, 8.048534864e-06, 0),
    f27=(-0.319408639, 0.013528600603, 4),
)
COL = [
    'f27',
    'f16',
    'f07',
    'f12',
    'f11',
    'f24',
    'f22',
    'f13',
    'f15',
    'f14',
    'f05',
    'f17',
    'f25',
    'f21',
    'f06',
    'f20',
    'f18',
    'f08',
    'f09',
    'f04',
    'f01',
]
PART = [
    'mean',
    'se',
    'q10',
    'q25',
    'iqr',
    'sol',
    'kur',
    'Crel',
    'Cord',
    'Cdig',
    'Cmean',
    'Dord',
    'Emax',
    'Etot',
    'cnt',
    'q01',
]
NP = len(PART)
BAD = -6.0
CAP = 8.0
NX = 400
EL = ['mean', 'mese', 'qua', 'C', 'D', 'E']
XP = np.array([(0, 2), (1, 2), (0, 3), (1, 3), (2, 3), (3, 4), (1, 5), (3, 5)])


@njit(cache=True)
def wh(x, D, n):
    h = 0.505 * n / D
    return (
        min(-np.log(max(min(1.0, 2 * h), 1e-9)), CAP)
        if abs(x * n / D - np.rint(x * n / D)) <= h + 1e-9
        else BAD
    )


@njit(cache=True)
def sefit(x, se, n):
    """does n * sum of squares = S^2 + (se n)^2 (n-1) agree modulo 2 n ?  returns fit, chance"""
    S = np.rint(x * n / 1e3)
    s = se / 1e4
    q = n * n * (n - 1.0)
    tol = 2 * s * 0.52e-4 * q + 1e-6
    ch = min(1.0, tol / n)
    r = (s * s * q - (n * S - S * S) + tol) % (2.0 * n)
    return r <= 2 * tol, ch


@njit(cache=True)
def ku(v, m):
    a = 0.0
    for j in range(m):
        a += v[j]
    a /= m
    s = 0.0
    f = 0.0
    for j in range(m):
        d = (v[j] - a) ** 2
        s += d
        f += d * d
    if s <= 0:
        return 1e9
    return ((m + 1.0) * (m * f / s / s - 3.0) + 6) * (m - 1.0) / ((m - 2.0) * (m - 3.0))


@njit(cache=True)
def solve(n, P, Q, T, x, se, G, o):
    """n = 4, 5, 6: whole ordered numbers with these quantiles, sum and standard error?  o: solved (0/1), kurtosis agrees (0/1)"""
    o[0] = 0
    o[1] = 0
    S = np.rint(x * n / 1e3)
    X = (S * S + (se / 1e4) ** 2 * n * n * (n - 1.0)) / n
    tl = 2 * (se / 1e4) * 0.6e-4 * n * (n - 1.0) + 0.02
    v = np.zeros(6)
    ok = lambda y: abs(y - np.rint(y)) < 0.01
    if n == 4:
        a = (P - Q) / 6.0
        b = (Q - a) / 3.0
        c = (T - (S - a - b)) / 2.0
        d = S - a - b - c
        if (
            ok(a)
            and ok(b)
            and ok(c)
            and a <= b + 0.01
            and b <= c + 0.01
            and c <= d + 0.01
            and abs(a * a + b * b + c * c + d * d - X) <= tl
        ):
            v[0] = a
            v[1] = b
            v[2] = c
            v[3] = d
            o[0] = 1
            o[1] = 1 if abs(ku(v, 4) * 1e5 - G) <= 6 else 0
    elif n == 5:
        b = Q / 4.0
        a = (P - 4 * b) / 6.0
        d = T / 4.0
        if ok(a) and ok(b) and ok(d) and a <= b + 0.01:
            q = S - a - b - d
            r = X - a * a - b * b - d * d
            z = 2 * r - q * q
            if z > -2 * tl:
                w = np.rint(np.sqrt(max(z, 0.0)))
                if abs(w * w - z) <= 2 * tl + 0.02:
                    c = (q - w) / 2
                    e = (q + w) / 2
                    if ok(c) and b <= c + 0.01 and c <= d + 0.01 and d <= e + 0.01:
                        v[0] = a
                        v[1] = b
                        v[2] = c
                        v[3] = d
                        v[4] = e
                        o[0] = 1
                        o[1] = 1 if abs(ku(v, 5) * 1e5 - G) <= 6 else 0
    else:
        p = P / 5.0
        if ok(p):
            for b in range(int(np.ceil(p / 2 - 0.01)), int(np.floor(Q / 4.0 + 0.01)) + 1):
                a = p - b
                c = Q - 3 * b
                for e in range(int(np.ceil(T / 4.0 - 0.01)), int(np.floor((T - c) / 3.0 + 0.01)) + 1):
                    d = T - 3 * e
                    f = S - a - b - c - d - e
                    if d < c or f < e:
                        continue
                    if abs(a * a + b * b + c * c + d * d + float(e) * e + f * f - X) <= tl:
                        o[0] = 1
                        v[0] = a
                        v[1] = b
                        v[2] = c
                        v[3] = d
                        v[4] = e
                        v[5] = f
                        if abs(ku(v, 6) * 1e5 - G) <= 6:
                            o[1] = 1


@njit(cache=True)
def crel(n, p75, s2, p90):
    """relations of the three upper values of C for this n: -1 broken, 0 nothing exact, 1 exact relation holds"""
    if n == 4:
        return 1 if (abs(p90 - (2.8 * p75 - 1.8 * s2)) <= 3.6 and p75 >= s2 - 1.0) else -1
    if p75 > s2 + 1.0:
        return -1
    if n == 5:
        return 1 if (abs(p75 - s2) <= 1.0 and p90 >= s2 - 1.0) else -1
    if n == 11:
        return 1 if abs(p90 - s2) <= 1.0 else -1
    if n < 11:
        return 0 if p90 >= s2 - 1.0 else -1
    return 0 if p90 <= s2 + 1.0 else -1


@njit(cache=True)
def dig(v, num, den, D):
    """v = D * (x + f * k) with f = num/den: smallest k mod den that fits (-1 none)"""
    r = v % D
    for k in range(den):
        e = D * ((num * k) % den) / den
        d = abs(r - e)
        d = min(d, D - d)
        if d <= 0.51 if (D * num) % den != 0 else d <= 0.01:
            return k
    return -1


@njit(cache=True)
def gaps(m, mu, sd, M, Amax):
    """m distances with mean mu, sd, largest M possible?  returns state and relative width of the allowed range of M"""
    if mu <= 0:
        return (1 if (sd <= 0.6 and M <= 6) else -1), 0.5
    lo = mu + sd * sd * (m - 1.0) / (m * mu)
    hi = mu + sd * (m - 1.0) / np.sqrt(m)
    hi = min(hi, mu * m)
    t = 5.6 + 0.002 * mu * 0 + 1.5 * (1 + sd / mu)
    if mu * m > Amax or sd > mu * np.sqrt(m) + 1.5:
        return -1, 0.5
    return (1 if (M >= lo - t and M <= hi + t) else -1), (hi - lo + 2 * t) / max(M, 1.0)


@njit(cache=True)
def run(V, L10, L25, Lq, Amax, XP, NEL):
    N = len(V)
    O = np.zeros((N, 3 + NP))
    d = np.zeros((N, NEL))
    xx = np.zeros((N, len(XP)))
    so = np.zeros(2)
    ok = np.zeros((NEL, NX + 1), np.bool_)
    for i in range(N):
        n0, x, se, P, Q, I, G, p75, s2, p90, mc, D2, D9, mu, sd, M, c1, c2, c3, c4, q1 = V[i]
        n = int(max(n0, 3))
        E = np.zeros(NP)
        T = Q + I
        s2 = 10 * s2
        M = 10 * M
        cl = 0 if n <= 5 else (1 if n <= 8 else (2 if n <= 14 else (3 if n <= 30 else 4)))
        if n >= 4 and n <= 2000:
            E[0] = wh(x, 1e3, n) if n <= 480 else 0.0
            if E[0] >= 0:
                f, ch = sefit(x, se, n)
                E[1] = (min(-np.log(max(ch, 3e-4)), CAP) if f else BAD) if ch < 0.7 else 0.0
            E[2] = L10[cl, n % 10, int(P) % 10]
            E[3] = L25[cl, n % 4, int(Q) % 4]
            E[4] = Lq[cl, n % 4, int(I) % 4]
            E[15] = L25[cl, n % 4, int(q1) % 4]
            if n <= 6:
                solve(n, P, Q, T, x, se, G, so)
                E[5] = 3.0 if so[0] > 0 else BAD
                E[6] = 6.0 if so[1] > 0 else (BAD if so[0] > 0 else -1.0)
            r = crel(n, p75, s2, p90)
            E[7] = (
                (3.5 if (p90 > s2 + 1.0 or p75 < s2 - 1.0 or n == 4) else 1.0)
                if r == 1
                else (BAD if (r == -1 and n in (4, 5, 11)) else 0.0)
            )
            E[8] = 0.7 if r >= 0 else BAD
            a = dig(p75, (3 * (n - 1)) % 4, 4, 10.0)
            b = dig(p90, (9 * (n - 1)) % 10, 10, 10.0)
            e = (1.4 if n % 4 == 1 else (0.7 if n % 4 == 3 else 0.5)) + (
                2.3 if n % 10 == 1 else (1.6 if n % 10 == 6 else (0.7 if n % 2 == 1 else 0.0))
            )
            E[9] = e if (a >= 0 and b >= 0) else BAD
            if n < 10:
                w = mc * n / 10.0
                E[10] = -np.log(n / 10.0 + 0.02) if abs(w - np.rint(w)) <= 0.051 * n + 1e-6 else BAD
            if n == 11:
                E[11] = 3.0 if abs(D2 - D9) <= 1.5 else BAD
            elif n < 11:
                E[11] = 0.7 if D9 >= D2 - 1.5 else BAD
            else:
                E[11] = 0.7 if D9 <= D2 + 1.5 else BAD
            g, w = gaps(n - 1, mu, sd, M, Amax)
            E[12] = min(-np.log(min(1.0, w + 0.02)), 3.0) if g > 0 else BAD
            E[13] = 0.3 if mu * (n - 1) <= Amax else BAD
            t = 0
            for c in (c1, c2, c3, c4):
                t += c > n
            E[14] = 0.8 if t == 0 else BAD
        else:
            E[0] = BAD
        s = 0.0
        u = 0
        v = 0
        for j in range(NP):
            s += E[j]
            u += E[j] > 1
            v += E[j] <= -2.9
        O[i, 0] = s
        O[i, 1] = u
        O[i, 2] = v
        O[i, 3:] = E
        ok[:] = False
        for m in range(4, NX + 1):
            a = m <= 240 and wh(x, 1e3, m) > 0
            ok[0, m] = a
            if a and m <= 60:
                f, ch = sefit(x, se, m)
                ok[1, m] = f and ch < 0.5
            ok[2, m] = (
                dig(P, (m - 1) % 10, 10, 10.0) >= 0
                and dig(Q, (m - 1) % 4, 4, 4.0) >= 0
                and ((m % 4 != 1 or int(I) % 4 == 0) and (m % 4 != 3 or int(I) % 2 == 0))
            )
            ok[3, m] = (
                crel(m, p75, s2, p90) >= 0
                and dig(p75, (3 * (m - 1)) % 4, 4, 10.0) >= 0
                and dig(p90, (9 * (m - 1)) % 10, 10, 10.0) >= 0
            )
            ok[4, m] = abs(D2 - D9) <= 1.5 if m == 11 else (D9 >= D2 - 1.5 if m < 11 else D9 <= D2 + 1.5)
            ok[5, m] = gaps(m - 1, mu, sd, M, Amax)[0] > 0
        nn = max(n, 4)
        for c in range(NEL):
            be = 9.0
            va = 4.0
            for m in range(4, NX + 1):
                if ok[c, m]:
                    q = np.log(m / nn)
                    if abs(q) < be:
                        be = abs(q)
                        va = q
            d[i, c] = va
        for j in range(len(XP)):
            a, b = XP[j]
            t = 0.0
            if nn <= NX and ok[a, nn] and ok[b, nn]:
                t = 2.0
            else:
                for m in range(4, NX + 1):
                    if ok[a, m] and ok[b, m]:
                        t = 1.0
                        break
            xx[i, j] = t
    return O, d, xx


def values(D):
    return np.column_stack(
        [np.rint((D[c].values.astype(float) - C[c][0]) / C[c][1]) + C[c][2] for c in COL]
    ).astype(np.float64)


def table(n, r, m, D, al):
    """log(P(last digit | n mod m, size class) / uniform) with smoothing towards all sizes"""
    cl = np.select([n <= 5, n <= 8, n <= 14, n <= 30], [0, 1, 2, 3], 4)
    H = np.zeros((5, m, D))
    np.add.at(H, (cl, n % m, r % D), 1.0)
    A = H.sum(0)
    A = (A + 0.02) / (A + 0.02).sum(1, keepdims=True)
    L = np.zeros((5, m, D))
    for c in range(5):
        h = H[c] + al * A
        L[c] = np.log(np.maximum(h / h.sum(1, keepdims=True), 2e-3) * D)
    return np.maximum(L, BAD)


def feats(R, D):
    r = values(R)
    n = r[:, 0].astype(int)
    I = lambda j: r[:, j].astype(int)
    L10 = table(n, I(3), 10, 10, 6.0)
    L25 = table(np.r_[n, n], np.r_[I(4), I(20)], 4, 4, 6.0)
    Lq = table(n, I(5), 4, 4, 6.0)
    A = np.sort(r[:, 13] * (n - 1))
    Amax = float(A[-1] * 1.004)
    V = values(D)
    O, d, x = run(V, L10, L25, Lq, Amax, XP, len(EL))
    F = pd.DataFrame(O, columns=['a_all', 'a_ok', 'a_bad'] + ['a_' + p for p in PART])
    for j, c in enumerate(EL):
        F['d_' + c] = d[:, j]
    for j, (a, b) in enumerate(XP):
        F[f'x_{EL[a]}_{EL[b]}'] = x[:, j]
    n = np.maximum(V[:, 0], 1.0)
    for c, j in (('f18', 16), ('f08', 17), ('f09', 18), ('f04', 19)):
        F['r_' + c] = np.log(np.maximum(V[:, j], 0.5) / n)
    F['r_tot'] = np.log(np.maximum(V[:, 13] * (n - 1), 1.0) / Amax)
    F['a_n'] = np.log(n)
    return F.astype(np.float32)
