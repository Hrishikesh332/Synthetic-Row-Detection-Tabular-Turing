"""T09: all 16 number columns are summaries of one hidden list of n events; event i has a day, a whole number x >= 0 and one of at most 10 categories; n (6 .. about 1,900) is in no column, but several columns give it.
  f06 = T = n + S with S = sum(x); f05 = S/n (4 decimals); f20 = sd of x (4), f08 = f20/sqrt(n) (5), f17 = adjusted skewness (4), f10 = adjusted excess kurtosis (3), f11 = largest x, f22 = share of x >= 2 (5), f03 = mean of 1+x over the events before the median day / mean over the rest (5; the first part has at most floor(n/2) events, fewer with ties)
  f14 = A = days between first and last event, f04 = A/(n-1) = mean gap (5), f19 = sd of the n-1 gaps (4), f07 = number of gaps > 0;   f18 = share of the commonest category (5), f26 = entropy of the category counts (natural log, 4), f12 = share k/n of some kind of event (5)
Whole numbers: sum(x^2) = S mod 2, sum(x^3) = S mod 6, sum(x^4) = sum(x^2) mod 12, sum(gap^2) = A mod 2; bounds tie f11, f22 and f07 to the sums.  All released real rows (7,587) obey every link; copies break most.
feats(R, D): zeros and steps are constants of the released real rows; fitted on R only: p(n), the size of the first part.  For every row the n with the best total support is chosen; per column: + log(1/chance) when it agrees with that n and the columns before it, -6 when not, 0 when nothing can be said.
  a9_all sum of all, a9_ok / a9_bad number of agreeing / failing columns, a9_n log n, a9_fXX per column, a9_ok2 number of columns failing at that n which agree with one common other n (G2: two halves), a9_s, a9_g is every single share / mean a possible value for a usual n (copied values yes, smooth ones no)
  a9d_*  donor counts (for the attribution): a copied share k/n' or mean S/n' still carries the hidden n' of the row it was copied from.  Per column f18, f12, f22, f05, f04: near = log(n'/n) of the fitting n' nearest to the size of the row (n = f06/(1+f05)), t1 = log ratio of 'n' within 20 % of the size' against 'any n'', sup = log support of the value by any n';  f18f12 .. f05f04 = log ratio 'both columns from the same n'' against 'independent n'', pairs / npairs their sum and number over all ten pairs, sum_t0 .. sum_t2 sums over the columns for spreads of 5, 20 and 60 %;  TA, TS, AS = log ratios of the three sizes f06/(1+f05), f14/f04 + 1 and (f20/f08)^2, wT, wA are the first two whole"""

import numpy as np, pandas as pd
from numba import njit

C = dict(
    f03=(-1.87834482563295, 1.859965613277977e-05, 9735),
    f04=(-0.2780736773058624, 6.334695289984317e-06, 100000),
    f05=(-1.7964178462164595, 7.615096481209592e-05, 0),
    f06=(-0.8030352030690039, 0.0009357581562914851, 6),
    f07=(-1.1134587392120847, 0.0211004765880347, 1),
    f08=(-0.9421519957503561, 1.959554112004502e-05, 0),
    f10=(-0.857548519501358, 2.803420245438587e-05, -2800),
    f11=(-0.6210326134248243, 0.013112526961835527, 0),
    f12=(-2.0530610573135966, 6.716208610703203e-05, 0),
    f14=(-2.054993356403854, 0.011771245685964967, 1),
    f17=(-2.0659316189537758, 4.5620927291412154e-05, -3119),
    f18=(-1.7230139132110285, 9.797944932428121e-05, 17647),
    f19=(-0.9570360418618625, 2.65224380086334e-05, 2085),
    f20=(-1.1320598256600818, 2.0283763069932327e-05, 0),
    f22=(-3.0619605377063936, 9.925896740182857e-05, 0),
    f26=(-7.213534869102454, 0.0004384411600964312, 0),
)
COL = [
    'f18',
    'f12',
    'f22',
    'f05',
    'f06',
    'f04',
    'f14',
    'f20',
    'f08',
    'f17',
    'f10',
    'f11',
    'f03',
    'f26',
    'f19',
    'f07',
]
NM = 2500
BAD = -6.0
CAP = 8.0
NT = 36


@njit(cache=True)
def table():
    """tab[n, a, c] = 1 when counts of n events in at most 10 categories with the largest count a can have the entropy c (4 decimals); all partitions, without recursion"""
    tab = np.zeros((NT + 1, NT + 1, 24000), np.uint8)
    p = np.zeros(12, np.int64)
    L = np.zeros((NT + 1, NT + 1))
    for n in range(1, NT + 1):
        for a in range(1, n + 1):
            L[n, a] = -a / n * np.log(a / n)
    for n in range(2, NT + 1):
        for a in range(1, n + 1):
            m = 1
            p[0] = a
            left = n - a
            h = L[n, a]
            while m < 10 and left > 0:
                q = min(left, p[m - 1])
                p[m] = q
                left -= q
                h += L[n, q]
                m += 1
            while True:
                if left == 0:
                    tab[n, a, min(int(np.rint(1e4 * h)), 23999)] = 1
                j = m - 1
                r = left
                while j > 0 and (p[j] == 1 or (p[j] - 1) * (10 - j) < r + p[j]):
                    r += p[j]
                    h -= L[n, p[j]]
                    j -= 1
                if j == 0:
                    break
                h -= L[n, p[j]]
                r += p[j]
                p[j] -= 1
                h += L[n, p[j]]
                r -= p[j]
                m = j + 1
                while m < 10 and r > 0:
                    q = min(r, p[m - 1])
                    p[m] = q
                    r -= q
                    h += L[n, q]
                    m += 1
                left = r
    return tab


@njit(cache=True)
def wh(x, h):
    """x whole within h?  evidence"""
    p = min(1.0, 2 * h)
    return min(-np.log(max(p, 1e-9)), CAP) if abs(x - np.rint(x)) <= h * 1.03 + 1e-7 else BAD


@njit(cache=True)
def sq(lo, hi, par):
    """whole numbers in [lo,hi] with the parity of par: first, number, chance"""
    k = np.ceil(lo - 1e-6)
    k += abs(k - par) % 2
    m = np.floor((hi + 1e-6 - k) / 2) + 1
    return k, max(m, 0.0), min(1.0, max(hi - lo, 1e-9) / 2)


@njit(cache=True)
def full(v, n, tab, pd_, E):
    """evidence of the 16 columns for a given n"""
    f18, f12, f22, f05, T, f04, A, sd, se, sk, ku, M, ra, en, sg, k = v
    E[:] = 0.0
    n1 = n - 1.0
    E[0] = wh(f18 * n, n * 0.5e-5)
    E[1] = wh(f12 * n, n * 0.5e-5) if f12 > 0 else 0.0
    E[2] = wh(f22 * n, n * 0.5e-5) if f22 > 0 else 0.0
    E[3] = wh(f05 * n, n * 0.5e-4)
    S5 = np.rint(f05 * n)
    S6 = T - n
    S = S6
    if E[3] > 0:
        if S5 == S6:
            E[4] = min(np.log(2.5 * T + 1), CAP)
        else:
            E[4] = BAD
            S = S5
    elif S6 < 0:
        E[4] = BAD
        S = S5
    E[5] = wh(f04 * n1, n1 * 0.5e-5)
    A4 = np.rint(f04 * n1)
    a = A
    if E[5] > 0:
        if A4 == A:
            E[6] = min(np.log(1.5 * A + 2), 5.0)
        else:
            E[6] = BAD
            a = A4
    Q = -1.0
    if S >= 0:
        h = 0.515e-4
        l2 = max(sd - h, 0) ** 2 * n1 + S * S / n
        u2 = (sd + h) ** 2 * n1 + S * S / n
        h = 0.515e-5
        l8 = max(se - h, 0) ** 2 * n * n1 + S * S / n
        u8 = (se + h) ** 2 * n * n1 + S * S / n
        q2, m2, p2 = sq(l2, u2, S)
        q8, m8, p8 = sq(l8, u8, S)
        E[7] = min(-np.log(max(p2, 1e-6)), CAP) if m2 > 0 else BAD
        E[8] = min(-np.log(max(p8, 1e-6)), CAP) if m8 > 0 else BAD
        same = max(l2, l8) <= min(u2, u8)
        q, m, p = sq(max(l2, l8), min(u2, u8), S) if same else (0.0, 0.0, 1.0)
        if same and m > 0:
            w = (
                min(
                    -np.log(max((abs(u2 - l2) + abs(u8 - l8)) / 2 / max(2.0 * (sd * sd * n1), 1e-3), 1e-6)),
                    CAP,
                )
                * 0.5
            )
            E[7] = min(max(E[7], 0) + w, CAP)
            E[8] = min(max(E[8], 0) + w, CAP)
            Q = q
        elif E[7] >= E[8] and m2 > 0:
            Q = q2
            m = m2
            E[8] = BAD
        elif m8 > 0:
            Q = q8
            m = m8
            E[7] = BAD
        if Q >= 0 and n > 3:
            b3 = 0.0
            b4 = 0.0
            done = False
            C3 = -1.0
            P4 = -1.0
            mu = S / n
            for j in range(int(min(m, 6))):
                q = Q + 2 * j
                mm = q / n - mu * mu
                if mm <= 1e-12:
                    b3 = 1.0 if sk == 0 else BAD
                    b4 = 0.0
                    done = True
                    C3 = S
                    P4 = S
                    break
                g = n * mm**1.5 * (n - 2) / np.sqrt(n * n1)
                c = sk * g + 3 * mu * q - 2 * n * mu**3
                h = g * 0.515e-4 + 1e-6
                z = np.rint((c - S) / 6)
                if abs(c - S - 6 * z) > h:
                    continue
                e3 = min(-np.log(max(min(1.0, h / 3 * min(m, 6)), 1e-6)), CAP)
                c3 = S + 6 * z
                g4 = n * mm * mm * (n - 2.0) * (n - 3.0) / (n1 * (n + 1.0))
                w4 = ((ku * (n - 2) * (n - 3) / n1) - 6) / (n + 1.0) + 3
                f = n * (w4 * mm * mm + 4 * mu * c3 / n - 6 * mu * mu * q / n + 3 * mu**4)
                h = g4 * 0.515e-3 + 1e-6
                z = np.rint((f - q) / 12)
                o4 = abs(f - q - 12 * z) <= h
                e4 = min(-np.log(max(min(1.0, h / 6), 1e-6)), CAP) if o4 else BAD
                if not done or e3 + e4 > b3 + b4:
                    b3 = e3
                    b4 = e4
                    C3 = c3
                    P4 = q + 12 * z if o4 else -1.0
                    done = True
                    Q = q
            if not done and m <= 6:
                b3 = BAD
            E[9] = b3
            E[10] = b4
            if Q >= S:
                lo = Q / max(S, 1.0)
                hi = np.sqrt(Q)
                if C3 > 0 and Q > 0:
                    lo = max(lo, C3 / Q)
                    hi = min(hi, C3 ** (1 / 3.0))
                if P4 > 0 and C3 > 0:
                    lo = max(lo, P4 / C3)
                    hi = min(hi, P4**0.25)
                lo = np.ceil(lo - 1e-6)
                hi = np.floor(hi + 1e-6)
                E[11] = (
                    min(-np.log(min(1.0, max(np.log((hi + 0.5) / max(lo - 0.5, 0.5)), 1e-3) / 2.5)), 5.0)
                    if lo <= M <= hi
                    else BAD
                )
                if E[2] >= 0:
                    a3 = np.rint(f22 * n)
                    r = Q - S
                    if (
                        2 * a3 > S
                        or r < 2 * a3
                        or (r > 0 and a3 == 0)
                        or (
                            E[11] >= 0
                            and (r > a3 * M * (M - 1) or (a3 > 0 and r < M * (M - 1) + 2 * (a3 - 1)))
                        )
                    ):
                        E[2] = BAD
    TT = n + S
    f0 = n // 2
    s = 0.0
    if TT >= n and ra > 0:
        for d in range(0, min(len(pd_), f0)):
            f = f0 - d
            g = n - f
            r = ra * f / g
            s1 = TT * r / (1 + r)
            h = TT / (1 + r) ** 2 * f / g * 0.515e-5 + 1e-7
            x = np.rint(s1)
            if abs(s1 - x) <= h and x >= f and TT - x >= g:
                s += pd_[d] / min(1.0, 2 * h)
        E[12] = max(min(np.log(s + 1e-9), CAP), BAD)
    if E[0] > 0:
        a1 = int(np.rint(f18 * n))
        c = int(max(min(en, 1e6), -1e6))
        if a1 < 1 or a1 > n:
            E[13] = BAD
        elif n <= NT:
            hit = False
            for j in range(-1, 2):
                if 0 <= c + j < 24000 and tab[n, a1, c + j]:
                    hit = True
            t = tab[n, a1]
            nz = np.nonzero(t)[0]
            E[13] = (
                min(-np.log(min(1.0, 3.0 * len(nz) / max(nz[-1] - nz[0] + 3, 3.0))) + 0.7, CAP)
                if hit and len(nz) > 0
                else BAD
            )
        else:
            p = a1 / n
            q = 1 - p
            hx = (-p * np.log(p) - (q * np.log(q / 9) if q > 0 else 0.0)) * 1e4
            j = n // a1
            rest = n - j * a1
            ln = (-j * p * np.log(p) - (rest / n * np.log(rest / n) if rest > 0 else 0.0)) * 1e4
            E[13] = 0.5 if ln - 1 <= c <= hx + 1 else BAD
    if E[0] > -99 and n > 2:
        l = max(sg - 0.515e-4, 0) ** 2 * (n - 2) + a * a / n1
        u = (sg + 0.515e-4) ** 2 * (n - 2) + a * a / n1
        q, m, p = sq(l, u, a)
        E[14] = min(-np.log(max(p, 1e-6)), CAP) if m > 0 else BAD
        if m > 0:
            lo = np.ceil(a * a / u - 1e-6)
            hi = min(a, n1)
            while hi > lo and hi > 1 and q > (a - hi + 1) ** 2 + hi - 1:
                hi -= 1
            E[15] = min(-np.log(min(1.0, (hi - lo + 1) / max(hi, 1.0))), 4.0) if lo <= k <= hi else BAD
        elif k > min(a, n1):
            E[15] = BAD


@njit(cache=True)
def run(V, lp, pd_, tab):
    m = len(V)
    O = np.zeros((m, 16 + 6))
    E = np.zeros(16)
    B = np.zeros(16)
    K = 8
    top = np.zeros(K)
    tn = np.zeros(K, np.int64)
    H = np.zeros((K, 16))
    for i in range(m):
        v = V[i]
        f18, f12, f22, f05, T, f04, A, sd, se = v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8]
        top[:] = -1e9
        tn[:] = 0
        s1 = 0.0
        s2 = 0.0
        s3 = 0.0
        s4 = 0.0
        s5 = 0.0
        for n in range(5, NM):
            n1 = n - 1.0
            t = lp[n]
            p = np.exp(lp[n])
            a = wh(f18 * n, n * 0.5e-5)
            b = wh(f12 * n, n * 0.5e-5) if f12 > 0 else 0.0
            c = wh(f22 * n, n * 0.5e-5) if f22 > 0 else 0.0
            d = wh(f05 * n, n * 0.5e-4)
            e = wh(f04 * n1, n1 * 0.5e-5)
            if a > BAD:
                s1 += p * np.exp(a)
            if b > BAD:
                s2 += p * np.exp(b)
            if c > BAD:
                s3 += p * np.exp(c)
            if d > BAD:
                s4 += p * np.exp(d)
            if e > BAD:
                s5 += p * np.exp(e)
            t += max(a, -4.0) + max(b, -4.0) + max(c, -4.0) + max(d, -4.0) + max(e, -4.0)
            if d > 0:
                t += 6.0 if T == n + np.rint(f05 * n) else -3.0
            if e > 0:
                t += 4.0 if A == np.rint(f04 * n1) else -3.0
            t += 4.0 if abs(se * np.sqrt(n) - sd) <= 0.52e-4 + 0.52e-5 * np.sqrt(n) else -3.0
            j = np.argmin(top)
            if t > top[j]:
                top[j] = t
                tn[j] = n
        bs = -1e9
        bj = 0
        for j in range(K):
            if tn[j] == 0:
                H[j] = BAD
                continue
            full(v, tn[j], tab, pd_, E)
            H[j] = E
            s = 0.0
            for q in range(16):
                s += E[q]
            s += 0.5 * lp[tn[j]]
            if s > bs:
                bs = s
                bj = j
        B[:] = H[bj]
        ok = 0
        bad = 0
        s = 0.0
        for q in range(16):
            ok += B[q] > 1.0
            bad += B[q] <= BAD + 0.01
            s += B[q]
        ok2 = 0
        for j in range(K):
            if j == bj or tn[j] == 0:
                continue
            z = 0
            for q in range(16):
                z += (B[q] <= BAD + 0.01) and (H[j, q] > 1.0)
            ok2 = max(ok2, z)
        O[i, 0] = s
        O[i, 1] = ok
        O[i, 2] = bad
        O[i, 3] = ok2
        O[i, 4] = (np.log(s1 + 1e-3) + np.log(s2 + 1e-3) + np.log(s3 + 1e-3)) / 3
        O[i, 5] = (np.log(s4 + 1e-3) + np.log(s5 + 1e-3)) / 2
        O[i, 6:] = B
        V[i, 0] = tn[bj]
    return O


def values(D):
    r = {}
    for c, (z, u, o) in C.items():
        r[c] = np.rint((D[c].values.astype(float) - z) / u) + o
    for c, d in dict(
        f18=1e5, f12=1e5, f22=1e5, f04=1e5, f08=1e5, f05=1e4, f20=1e4, f17=1e4, f10=1e3, f03=1e5, f19=1e4
    ).items():
        r[c] = r[c] / d
    return np.column_stack([r[c] for c in COL]).astype(np.float64)


def prior(V):
    """p(n) and p(floor(n/2) - size of the first part) of the reference rows; n from f14/f04 = n from f06/f05"""
    n = V[:, 6] / np.maximum(V[:, 5], 1e-9) + 1
    m = V[:, 4] / (1 + V[:, 3])
    k = np.rint(n)
    g = (np.rint(m) == k) & (k >= 5) & (k < NM)
    k = k[g].astype(int)
    x = np.log(np.arange(1, NM + 1))
    p = np.zeros(NM + 1)
    u, c = np.unique(k, return_counts=True)
    for a, b in zip(u, c):
        p[1:] += b * np.exp(-0.5 * ((x - np.log(a)) / 0.12) ** 2) / np.arange(1, NM + 1)
    p = p / max(p.sum(), 1e-9) * 0.98
    p[5:] += 0.02 / np.arange(5, NM + 1) / np.log(NM / 5)
    p[:5] = 1e-12
    d = np.zeros(60)
    W = V[g]
    for n, T, y in zip(k[k <= 120], W[k <= 120, 4], W[k <= 120, 12]):
        f = np.arange(max(n // 2 - 59, 1), n // 2 + 1)
        q = y * f / (n - f)
        s = T * q / (1 + q)
        h = T / (1 + q) ** 2 * f / (n - f) * 0.515e-5 + 1e-7
        f = f[np.abs(s - np.rint(s)) <= h]
        if len(f):
            np.add.at(d, n // 2 - f, 1 / len(f))
    d = d + 0.3
    return np.log(np.maximum(p, 1e-12)), d / d.sum()


DC = ['f18', 'f12', 'f22', 'f05', 'f04']
PR = [(i, j) for i in range(5) for j in range(i + 1, 5)]
SG = np.array([0.05, 0.2, 0.6])


@njit(cache=True)
def donor(X, ref, p, sg, ni, nj):
    """X = values of the columns DC, ref = log size of the row, p = prior of n'.  Per column: log ratios (n' within a spread sg of ref) / (any n'), nearest n', log support; per pair of columns: log ratio (same n') / (independent n')"""
    m, C = X.shape
    NX = len(p)
    S = len(sg)
    O = np.zeros((m, C * (S + 2) + len(ni)))
    L = np.zeros((C, NX))
    tol = np.array([0.515e-5, 0.515e-5, 0.515e-5, 0.515e-4, 0.515e-5])
    ln = np.log(np.maximum(np.arange(NX), 1))
    K = np.zeros((S, NX))
    for i in range(m):
        for s in range(S):
            z = 0.0
            for n in range(5, NX):
                K[s, n] = p[n] * np.exp(-0.5 * ((ln[n] - ref[i]) / sg[s]) ** 2) + 1e-12
                z += K[s, n]
            for n in range(5, NX):
                K[s, n] /= z
        tot = np.zeros(C)
        for c in range(C):
            v = X[i, c]
            dn = 99.0
            q = np.zeros(S)
            for n in range(5, NX):
                k = v * (n - 1.0 if c == 4 else n * 1.0)
                r = np.rint(k)
                w = 0.0
                if abs(k - r) <= tol[c] * n + 1e-9 and r > 0:
                    w = 1.0 / n
                    tot[c] += p[n] * w
                    d = ln[n] - ref[i]
                    if abs(d) < abs(dn):
                        dn = d
                    for s in range(S):
                        q[s] += K[s, n] * w
                L[c, n] = w
            b = c * (S + 2)
            if tot[c] > 0:
                for s in range(S):
                    O[i, b + s] = np.log(q[s] / tot[c] + 1e-4)
                O[i, b + S] = max(min(dn, 3.0), -3.0)
                O[i, b + S + 1] = np.log(tot[c] * 300)
            else:
                O[i, b + S] = 4.0
                O[i, b + S + 1] = -12.0
        for j in range(len(ni)):
            a, b = ni[j], nj[j]
            if tot[a] > 0 and tot[b] > 0:
                z = 0.0
                for n in range(5, NX):
                    if L[a, n] > 0 and L[b, n] > 0:
                        z += p[n] * L[a, n] * L[b, n]
                O[i, C * (S + 2) + j] = np.log(z / tot[a] / tot[b] + 1e-4)
    return O


def donors(V, lp):
    j = {c: i for i, c in enumerate(COL)}
    g = lambda c: np.maximum(V[:, j[c]], 0)
    f = lambda x: np.log(np.clip(x, 2, 1e5))
    nT = V[:, j['f06']] / (1 + g('f05'))
    nA = g('f14') / np.maximum(V[:, j['f04']], 1e-5) + 1
    nS = (g('f20') / np.maximum(V[:, j['f08']], 1e-5)) ** 2
    lT, lA, lS = f(nT), f(nA), f(nS)
    p = np.exp(lp[:2000])
    p[:5] = 0
    p /= p.sum()
    F = pd.DataFrame(
        donor(
            np.column_stack([g(c) for c in DC]),
            lT,
            p,
            SG,
            np.array([x for x, _ in PR]),
            np.array([y for _, y in PR]),
        ),
        columns=[f'{c}_{k}' for c in DC for k in ('t0', 't1', 't2', 'near', 'sup')]
        + [f'{DC[x]}{DC[y]}' for x, y in PR],
    )
    pr = [f'{DC[x]}{DC[y]}' for x, y in PR]
    G = F[
        [f'{c}_{k}' for c in DC for k in ('near', 't1', 'sup')] + ['f18f12', 'f18f22', 'f12f22', 'f05f04']
    ].copy()
    for s in range(3):
        G[f'sum_t{s}'] = sum(F[f'{c}_t{s}'] for c in DC)
    G['pairs'] = F[pr].clip(-2, 6).sum(axis=1)
    G['npairs'] = (F[pr] > 2).sum(axis=1) * 1.0
    G['TA'], G['TS'], G['AS'] = lT - lA, lT - lS, lA - lS
    G['wT'] = (np.abs(nT - np.rint(nT)) <= V[:, j['f06']] * 0.6e-4 / (1 + g('f05')) ** 2 + 1e-9) * 1.0
    G['wA'] = (np.abs(nA - np.rint(nA)) <= nA / np.maximum(V[:, j['f04']], 1e-5) * 0.55e-5 + 1e-9) * 1.0
    return G.add_prefix('a9d_')


_T = [None]


def feats(R, D):
    if _T[0] is None:
        _T[0] = table()
    lp, pd_ = prior(values(R))
    V = values(D)
    dn = donors(V, lp)
    V[:, [1, 2, 3]] = np.maximum(V[:, [1, 2, 3]], 0)
    V[:, [7, 8, 14]] = np.maximum(V[:, [7, 8, 14]], 0)
    W = V.copy()
    O = run(W, lp, pd_, _T[0])
    F = pd.DataFrame(
        O, columns=['a9_all', 'a9_ok', 'a9_bad', 'a9_ok2', 'a9_s', 'a9_g'] + ['a9_' + c for c in COL]
    )
    F['a9_n'] = np.log(np.maximum(W[:, 0], 1))
    return pd.concat([F, dn], axis=1).astype(np.float32)
