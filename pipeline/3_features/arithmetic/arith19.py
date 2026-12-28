"""T19: the number columns are summaries of a hidden list of n whole numbers x >= 1 in two versions (a: some numbers smaller than in b, sum Ta <= Tb), the same design as T20 and T28 (arith20.py).
  n = f08 + 4 (99.6 %, else slightly larger);  version b: sum Tb = f04 + 5, sd f16 (3 decimals), standard error f11 (4), skewness f15, kurtosis f03 (adjusted, 4), f05 = mean of the first floor(n/2) numbers / mean of the rest (4), f01 = share of x >= 8 (4)
  version a: sum hidden, sd f12, standard error f09, skewness f14, kurtosis f02, halves f07, f13 = share of x >= 9;   f10 is not tied to the others
Whole numbers: n*sum(x^2) - T^2 = T(n-T) mod 2n, sum(x^3) = T mod 6, sum(x^4) = sum(x^2) mod 12.  Released real rows: version b passes every check in 99.9 - 100 %, version a has a sum that passes all four in 99.8 %.
feats(R, D): zeros and steps are constants of the released real rows; fitted on R only: the size of Tb - Ta, the shares given mean, sd, skewness and kurtosis (ridge).  Checks: + log(1/chance) passed, -6 failed, 0 cannot be made.
  a19_all sum, a19_bad failures; a19_n n of the sd columns = n of f08; a19_p1, a19_p2 shares k/n; a19_sb, a19_sa sd = se*sqrt(n); a19_b.. sd, skewness, kurtosis, halves of b; a19_a.. version a (best sum near Tb), a19_hit number of its checks passed, a19_d log(1 + Tb - Ta), a19_c1, a19_c2 the count of large numbers fits the list (exact for n <= 11, else by the distance from its usual value)
  a19d_* donor counts (for the attribution): a copied value still carries the hidden n' of the row it was copied from: shares p1 = f01, p2 = f13 (k/n'), standard deviations sb = f16, sa = f12, standard errors eb = f11, ea = f09, halves hb = f05, ha = f07 (sums of whole numbers over floor(n'/2) and the rest).  For each: t = log ratio of 'n' within 20 % of the n of the row' against 'any n'', near = log(n'/n) of the nearest n' that fits, sup = log support by any n';  pairs: log ratio 'same n' for both' against 'independent n'', pairs / npairs over all 28 pairs; seb, sea = log((sd/se)^2 / n); sum_t0 .. sum_t2 sums for spreads of 5, 20 and 60 %"""

import numpy as np, pandas as pd
from numba import njit
from arith20 import vcand, third, fourth, half, moments, chain, whole, code

C = dict(
    f01=(-1.1044714417892758, 0.0005241936974391923),
    f02=(-3.3702927908749047, 5.2812786465512264e-05),
    f03=(-3.0519942793483588, 4.575242009588858e-05),
    f04=(-0.9113236773957898, 0.004229448623479909),
    f05=(-2.58294284771449, 0.0003281982727616757),
    f07=(-2.6285561211229824, 0.0003363834433447871),
    f08=(-0.9850559958469178, 0.02813815369100743),
    f09=(-1.5348200524507027, 0.0002825926257115231),
    f11=(-1.5477328910693477, 0.0002748928168391772),
    f12=(-2.8026346225994114, 0.0011376361802161892),
    f13=(-0.8821988546754628, 0.0006446215507137767),
    f14=(-3.7480289065762693, 0.00014713066799979175),
    f15=(-3.714643038714153, 0.00013722314227319462),
    f16=(-2.655719276170944, 0.0010281894396108498),
)


@njit(cache=True)
def solve(n, T, Q, C3, P4, c):
    """can a list of n whole numbers >= 1 with these four power sums have k numbers >= c?  returns the smallest and largest such k (-1: no list); no recursion"""
    x = np.zeros(16, np.int64)
    t = np.zeros(17, np.int64)
    q = t.copy()
    u = t.copy()
    p = t.copy()
    lo = 99
    hi = -1
    t[0] = T
    q[0] = Q
    u[0] = C3
    p[0] = P4
    j = 0
    x[0] = int(max(P4, 0) ** 0.25 + 1e-9) + 1
    it = 0
    while j >= 0 and it < 400000:
        it += 1
        k = n - j
        y = x[j]
        if y < 1 or y * k < t[j] or y * y * k < q[j] or y ** 3 * k < u[j] or y ** 4 * k < p[j]:
            j -= 1
            if j >= 0:
                x[j] -= 1
            continue
        a, b, d, e = t[j] - y, q[j] - y * y, u[j] - y**3, p[j] - y**4
        if a < k - 1 or b < k - 1 or d < k - 1 or e < k - 1:
            x[j] -= 1
            continue
        if k == 1:
            if a == 0 and b == 0 and d == 0 and e == 0:
                m = 0
                for z in range(n):
                    m += x[z] >= c
                lo = min(lo, m)
                hi = max(hi, m)
            j -= 1
            if j >= 0:
                x[j] -= 1
            continue
        t[j + 1] = a
        q[j + 1] = b
        u[j + 1] = d
        p[j + 1] = e
        x[j + 1] = y
        j += 1
    return (lo, hi) if hi >= 0 else (-1, -1)


@njit(cache=True)
def counts(n, T, l, h, sk, ku, k, c, NX):
    """is the number k of x >= c possible?  evidence for n <= NX, else 0"""
    m = len(n)
    o = np.zeros(m)
    for i in range(m):
        if n[i] > NX or n[i] < 4 or T[i] < n[i] or moments(n[i], T[i], l[i], h[i], sk[i], ku[i])[0] < 3:
            continue
        V, z, _ = vcand(l[i], h[i], T[i], n[i])
        if z != 1:
            continue
        Q = (V + float(T[i]) * T[i]) / n[i]
        a, _ = third(n[i], T[i], V, sk[i] / 1e4)
        C3 = T[i] + 6 * np.rint((a - T[i]) / 6)
        b, _ = fourth(n[i], T[i], V, C3, ku[i] / 1e4)
        P = Q + 12 * np.rint((b - Q) / 12)
        if P <= 0 or P > 3e6:
            continue
        lo, hi = solve(n[i], T[i], int(np.rint(Q)), int(C3), int(np.rint(P)), c)
        if lo < 0:
            o[i] = -6.0
            continue
        o[i] = np.log((n[i] * 0.6 + 1) / (hi - lo + 1)) if lo <= k[i] <= hi else -6.0
    return o


@njit(cache=True)
def versa(n, Tb, l, h, sk, ku, ha, lq):
    """version a: sums Tb - d, d = 0 .. n-1 with prior exp(lq[d]); evidence of sd, skewness, kurtosis, halves for the best one, checks passed, d, log evidence over all d"""
    m = len(n)
    O = np.zeros((m, 7))
    O[:, 5] = -1
    K = len(lq)
    for i in range(m):
        O[i, :4] = -6.0
        O[i, 6] = -9.0
        if n[i] < 4 or n[i] > 5000:
            continue
        bs = -1e9
        tot = 0.0
        for d in range(0, min(n[i], K)):
            T = Tb[i] - d
            if T < n[i]:
                break
            s, c = moments(n[i], T, l[i], h[i], sk[i], ku[i])
            f, c4 = half(n[i], T, ha[i])
            e = np.zeros(4)
            for j in range(3):
                e[j] = min(7.0, -np.log(max(c[j], 1e-4))) if s > j else (-6.0 if s == j else 0.0)
            e[3] = min(7.0, -np.log(max(c4, 1e-4))) if f else -6.0
            w = e.sum() + lq[d]
            if s == 3 and f:
                tot += np.exp(min(w, 60.0))
            if w > bs:
                bs = w
                O[i, :4] = e
                O[i, 4] = s + (1.0 if f else 0.0)
                O[i, 5] = d
        O[i, 6] = np.log(tot + np.exp(-9.0))
        O[i, 6] = min(O[i, 6], 20.0)
    return O


def read(D):
    K = {c: code(D, c, *v) for c, v in C.items()}
    n0 = np.maximum(K['f08'] + 4, 2).astype(np.int64)
    Tb = np.maximum(K['f04'] + 5, 1).astype(np.int64)
    K = {c: np.clip(v, -1e7, 1e7) for c, v in K.items()}

    def lim(sd, se, n):
        r = np.sqrt(n)
        return np.maximum(np.maximum(sd - 0.51, 0) / 1e3, np.maximum(se - 0.51, 0) / 1e4 * r), np.minimum(
            (sd + 0.51) / 1e3, (se + 0.51) / 1e4 * r
        )

    gap = lambda sd, se, n: np.abs(sd / 1e3 - se / 1e4 * np.sqrt(n)) <= 0.51e-3 + 0.51e-4 * np.sqrt(n)
    q = lambda sd, se: np.clip(np.rint((np.maximum(sd, 0) * 10 / np.maximum(se, 1)) ** 2), 0, 5000)
    nb, na = q(K['f16'], K['f11']), q(K['f12'], K['f09'])
    alt = (
        ~(gap(K['f16'], K['f11'], n0) | gap(K['f12'], K['f09'], n0))
        & (np.abs(na - nb) <= 1 + 0.01 * n0)
        & (nb > n0)
        & (nb <= n0 + 25)
    )
    n = np.where(alt, np.where(gap(K['f16'], K['f11'], np.maximum(nb, 2)), nb, na), n0).astype(np.int64)
    n = np.maximum(n, 2)
    Tb = np.minimum(Tb, 200000)
    return (
        K,
        n,
        n0,
        Tb,
        alt,
        lim(K['f16'], K['f11'], n),
        lim(K['f12'], K['f09'], n),
        gap(K['f16'], K['f11'], n),
        gap(K['f12'], K['f09'], n),
    )


def design(n, T, sd, sk, ku):
    m = T / n
    s = np.clip(sd / 1e3, 0.05, 20)
    z8 = np.clip((7.5 - m) / s, -4, 6)
    z9 = np.clip((8.5 - m) / s, -4, 6)
    g = np.clip(sk / 1e4, -4, 5)
    k = np.clip(ku / 1e4, -6, 15)
    ph = lambda z: 1 / (1 + np.exp(1.7 * z))
    A = [
        np.ones(len(n)),
        m,
        s,
        g,
        k,
        z8,
        z9,
        ph(z8),
        ph(z9),
        ph(z8) * g,
        ph(z9) * g,
        z8 * g,
        z9 * g,
        ph(z8) * k,
        ph(z9) * k,
        s * g,
        m * s,
        m * m,
        s * s,
        g * g,
        z8**2,
        z9**2,
        ph(z8) ** 2,
        ph(z9) ** 2,
    ]
    return np.column_stack(A)


NX = 260
SG = np.array([0.05, 0.2, 0.6])
DC = ['p1', 'p2', 'sb', 'eb', 'sa', 'ea', 'hb', 'ha']
PR = [(i, j) for i in range(8) for j in range(i + 1, 8)]


@njit(cache=True)
def residues():
    """R[n, r] = 1 when r = T(n-T) mod 2n for a whole T, their share"""
    R = np.zeros((41, 82), np.uint8)
    q = np.zeros(41)
    for n in range(2, 41):
        for T in range(n):
            R[n, (T * (n - T)) % (2 * n)] = 1
        q[n] = R[n].sum() / (2.0 * n)
    return R, q


@njit(cache=True)
def quad(lo, hi, n, R, q):
    """whole V in [lo, hi] with an allowed residue: number / expected number"""
    w = hi - lo
    if n > 40 or w > 30:
        return 1.0
    v = np.ceil(lo - 1e-7)
    k = 0
    while v <= hi + 1e-7:
        if R[n, int(v) % (2 * n)]:
            k += 1
        v += 1
    return k / max(w * q[n], 1e-3)


@njit(cache=True)
def halves(x, n):
    """x = (S1/f)/(S2/g) in units of 1e-4 for whole S1 >= f, S2 >= g with mean up to 12: number / expected number"""
    if n > 14:
        return 1.0
    f = n // 2
    g = n - f
    k = 0
    e = 0.0
    for S2 in range(g, 12 * g + 1):
        y = x / 1e4 * S2 * f / g
        h = 0.51e-4 * S2 * f / g
        if y < f - 0.01 or y > 12 * f + 0.01:
            continue
        e += min(1.0, 2 * h)
        if abs(y - np.rint(y)) <= h + 1e-9:
            k += 1
    return k / e if e > 0 else 0.0


@njit(cache=True)
def support(X, sm, ss, R, q, i, L):
    """likelihood of the 8 columns of row i for every n'"""
    L[:] = 0.0
    for n in range(4, NX):
        for c in range(2):
            v = X[i, c]
            r = np.rint(v * n / 1e4)
            if v > 0 and abs(1e4 * r / n - v) <= 0.51 and r > 0:
                L[c, n] = 1.0 / n
        for c in range(2, 6):
            v = X[i, c]
            if v <= 0:
                continue
            if c == 2 or c == 4:
                a = max(v - 0.505, 0) / 1e3
                b = (v + 0.505) / 1e3
                f = n * (n - 1.0)
                d = 1.0
            else:
                a = max(v - 0.505, 0) / 1e4
                b = (v + 0.505) / 1e4
                f = n * n * (n - 1.0)
                z = (np.log(v / 1e4 * np.sqrt(n)) - sm) / ss
                d = np.exp(-0.5 * z * z) + 1e-3
            L[c, n] = d * quad(a * a * f, b * b * f, n, R, q)
        for c in range(6, 8):
            if X[i, c] > 0:
                L[c, n] = halves(X[i, c], n)


@njit(cache=True)
def donor(X, ref, p, sg, ni, nj, sm, ss, R, q):
    m = len(X)
    C = 8
    S = len(sg)
    O = np.zeros((m, C * (S + 2) + len(ni)))
    L = np.zeros((C, NX))
    ln = np.log(np.maximum(np.arange(NX), 1))
    K = np.zeros((S, NX))
    for i in range(m):
        support(X, sm, ss, R, q, i, L)
        tot = np.zeros(C)
        for s in range(S):
            z = 0.0
            for n in range(4, NX):
                K[s, n] = p[n] * np.exp(-0.5 * ((ln[n] - ref[i]) / sg[s]) ** 2) + 1e-12
                z += K[s, n]
            for n in range(4, NX):
                K[s, n] /= z
        for c in range(C):
            dn = 99.0
            w = np.zeros(S)
            for n in range(4, NX):
                l = L[c, n]
                if l <= 0:
                    continue
                tot[c] += p[n] * l
                d = ln[n] - ref[i]
                if abs(d) < abs(dn):
                    dn = d
                for s in range(S):
                    w[s] += K[s, n] * l
            b = c * (S + 2)
            if tot[c] > 0:
                for s in range(S):
                    O[i, b + s] = np.log(w[s] / tot[c] + 1e-4)
                O[i, b + S] = max(min(dn, 3.0), -3.0)
                O[i, b + S + 1] = np.log(tot[c] * (100.0 if c < 2 else 1.0))
            else:
                O[i, b + S] = 4.0
                O[i, b + S + 1] = -12.0
        for j in range(len(ni)):
            a, b = ni[j], nj[j]
            if tot[a] > 0 and tot[b] > 0:
                z = 0.0
                for n in range(4, NX):
                    z += p[n] * L[a, n] * L[b, n]
                O[i, C * (S + 2) + j] = np.log(z / tot[a] / tot[b] + 1e-4)
    return O


def donors(KR, nR, K, n):
    g = np.log(np.maximum(np.arange(NX), 1))
    p = np.zeros(NX)
    u, c = np.unique(np.minimum(nR, NX - 1), return_counts=True)
    for a, b in zip(u, c):
        e = np.exp(-0.5 * ((g[4:] - np.log(a)) / 0.12) ** 2) / np.arange(4, NX)
        p[4:] += b * e / e.sum()
    p = p / p.sum() * 0.98
    p[4:] += 0.02 / (NX - 4)
    v = np.log(np.maximum(KR['f11'], 1) / 1e4 * np.sqrt(nR))
    sm, ss = v.mean(), max(v.std(), 0.1)
    X = np.column_stack(
        [K['f01'], K['f13'], K['f16'], K['f11'], K['f12'], K['f09'], K['f05'] + 2000.0, K['f07'] + 2000.0]
    ).astype(np.float64)
    R_, q_ = residues()
    F = pd.DataFrame(
        donor(
            X,
            np.log(np.maximum(n, 3).astype(float)),
            p,
            SG,
            np.array([x for x, _ in PR]),
            np.array([y for _, y in PR]),
            sm,
            ss,
            R_,
            q_,
        ),
        columns=[f'{c}_{k}' for c in DC for k in ('t0', 't', 't2', 'near', 'sup')]
        + [f'{DC[x]}{DC[y]}' for x, y in PR],
    )
    pr = [f'{DC[x]}{DC[y]}' for x, y in PR]
    G = F[
        [f'{c}_{k}' for c in DC for k in ('t', 'near', 'sup')]
        + ['p1p2', 'p1sb', 'p1eb', 'p2sa', 'sbeb', 'saea', 'sbsa', 'hbha', 'p1hb']
    ].copy()
    r = lambda a, b: np.clip(
        2 * np.log(np.maximum(K[a], 1) * 10 / np.maximum(K[b], 1)) - np.log(np.maximum(n, 1)), -3, 3
    )
    G['seb'], G['sea'] = r('f16', 'f11'), r('f12', 'f09')
    for s, k in enumerate(('t0', 't', 't2')):
        G[f'sum_t{s}'] = sum(F[f'{c}_{k}'] for c in DC)
    G['pairs'] = F[pr].clip(-2, 6).sum(axis=1)
    G['npairs'] = (F[pr] > 1.5).sum(axis=1) * 1.0
    return G.add_prefix('a19d_')


def feats(R, D):
    K, n, _, Tb, _, (lb, hb), (la, ha), _, _ = read(R)
    KR, nR = K, n
    lq = np.log(np.r_[0.33, 0.67 * np.exp(-np.arange(0, 199) / 6.0) / 6])
    V = versa(n, Tb, la, ha, K['f14'] - 20000.0, K['f02'] - 60000.0, K['f07'] + 2000.0, lq)
    d = V[V[:, 4] == 4, 5].astype(int)
    h = np.bincount(np.minimum(d, 199), minlength=200) + 0.0
    x = np.arange(1, 200)
    w = np.exp(-0.5 * ((np.log(x)[:, None] - np.log(x)[None]) / 0.35) ** 2)
    w /= w.sum(0)
    lq = np.log(np.r_[h[0] + 0.5, w @ h[1:] + 0.002] / (h.sum() + 0.9))
    fit = {}
    for nm, (p, T, sd, sk, ku) in dict(
        c1=('f01', Tb, 'f16', K['f15'] - 20771.0, K['f03'] - 60000.0),
        c2=('f13', Tb - np.maximum(V[:, 5], 0), 'f12', K['f14'] - 20000.0, K['f02'] - 60000.0),
    ).items():
        g = (n >= 8) & (V[:, 4] == 4)
        A = design(n, T, K[sd], sk, ku)[g]
        y = K[p][g] / 1e4
        mu, sg = A.mean(0), A.std(0) + 1e-9
        mu[0], sg[0] = 0, 1
        Z = (A - mu) / sg
        w = np.minimum(n[g], 60.0)
        b = np.linalg.solve(
            (Z * w[:, None]).T @ Z + np.eye(Z.shape[1]) * w.mean() * 3, (Z * w[:, None]).T @ y
        )
        r = (y - Z @ b) * np.sqrt(n[g])
        fit[nm] = (mu, sg, b, 1.48 * np.median(np.abs(r)) + 1e-6)
    K, n, n0, Tb, alt, (lb, hb), (la, ha), gb, ga = read(D)
    E = chain(n, Tb, lb, hb, K['f15'] - 20771.0, K['f03'] - 60000.0, K['f05'] + 2000.0)
    V = versa(n, Tb, la, ha, K['f14'] - 20000.0, K['f02'] - 60000.0, K['f07'] + 2000.0, lq)
    Ta = np.maximum(Tb - np.maximum(V[:, 5], 0), 1).astype(np.int64)
    f = {}
    p1, p2 = whole(K['f01'], n, 1e4), whole(K['f13'], n, 1e4)
    p1 = np.where((K['f01'] < 0) | (K['f01'] > 1e4), -6.0, np.where(K['f01'] == 0, 1.0, p1))
    p2 = np.where((K['f13'] < 0) | (K['f13'] > 1e4), -6.0, np.where(K['f13'] == 0, 1.0, p2))
    sb, sa = np.where(gb, 4.0, -6.0), np.where(ga, 4.0, -6.0)
    ln = np.where(n == n0, 1.5, -3.0)
    c1 = counts(n, Tb, lb, hb, K['f15'] - 20771.0, K['f03'] - 60000.0, np.rint(K['f01'] / 1e4 * n), 8, 11)
    c2 = np.where(
        V[:, 4] == 4,
        counts(n, Ta, la, ha, K['f14'] - 20000.0, K['f02'] - 60000.0, np.rint(K['f13'] / 1e4 * n), 9, 11),
        0.0,
    )
    z = {}
    for nm, (p, T, sd, sk, ku) in dict(
        c1=('f01', Tb, 'f16', K['f15'] - 20771.0, K['f03'] - 60000.0),
        c2=('f13', Ta, 'f12', K['f14'] - 20000.0, K['f02'] - 60000.0),
    ).items():
        mu, sg, b, s = fit[nm]
        z[nm] = np.clip((K[p] / 1e4 - ((design(n, T, K[sd], sk, ku) - mu) / sg) @ b) * np.sqrt(n) / s, -9, 9)
    c1 = np.where(c1 == 0, np.clip(1.2 - 0.5 * z['c1'] ** 2, -6, 2), c1)
    c2 = np.where(c2 == 0, np.clip(1.2 - 0.5 * z['c2'] ** 2, -6, 2), c2)
    hid = np.clip(V[:, 6], -9, 16)
    L = [ln, p1, p2, sb, sa] + [E[:, j] for j in range(4)]
    f['a19_all'] = sum(np.clip(x, -6, 5) for x in L) + hid + c1 + c2
    f['a19_bad'] = sum((x < -2) * 1.0 for x in L) + (V[:, 4] < 4) * 1.0 + (c1 < -4) + (c2 < -4)
    f['a19_n'], f['a19_p1'], f['a19_p2'], f['a19_sb'], f['a19_sa'] = ln, p1, p2, sb, sa
    for j, c in enumerate(('sd', 'sk', 'ku', 'ha')):
        f['a19_b' + c] = E[:, j]
    for j, c in enumerate(('sd', 'sk', 'ku', 'ha')):
        f['a19_a' + c] = V[:, j]
    f['a19_hid'], f['a19_hit'], f['a19_d'], f['a19_c1'], f['a19_c2'], f['a19_z1'], f['a19_z2'] = (
        hid,
        V[:, 4],
        np.log1p(np.maximum(V[:, 5], -0.5)),
        c1,
        c2,
        z['c1'],
        z['c2'],
    )
    f['a19_eq'] = sum(
        (K[a] - x == K[b] - y) * 1.0
        for a, x, b, y in (
            ('f12', 0, 'f16', 0),
            ('f09', 0, 'f11', 0),
            ('f14', 20000, 'f15', 20771),
            ('f02', 0, 'f03', 0),
            ('f07', 0, 'f05', 0),
        )
    )
    return pd.concat([pd.DataFrame(f), donors(KR, nR, K, n)], axis=1).astype(np.float32)
