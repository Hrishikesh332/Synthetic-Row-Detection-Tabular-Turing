"""T20 (and, through this library, T28 and T19-like tables): the number columns are summaries of a hidden list of n whole numbers (n in f08), in two versions of the same list.
  version b: mean f01 (3 decimals), sum f11, sd f06 (3), standard error f15 (4), skewness f04 (adjusted, 4), kurtosis f12 (adjusted excess, 4), f14 = mean of the first floor(n/2) numbers / mean of the rest (4)
  version a: sd f05, standard error f10, skewness f17, kurtosis f16, ratio f09, its sum Ta <= Tb is hidden;   f02, f03 = 100*a/n (2 decimals)
Whole numbers x: n*sum(x^2) - T^2 = n(n-1) sd^2 = T(n-T) mod 2n,  sum(x^3) = T mod 6,  sum(x^4) = sum(x^2) mod 12, so every column can be checked with the columns before it.
All released real rows pass (99.5 % and more per check), copies almost never.  feats(R, D): zeros and grid steps are constants of the released real rows, nothing else is fitted; no labels, no row order.
Every check gives + log(1/chance) when passed, - 6 when failed, 0 when it cannot be made because an earlier one failed."""

import numpy as np, pandas as pd
from numba import njit


@njit(cache=True)
def vcand(lo, hi, T, n):
    """V = n*Q - T^2 = n(n-1) sd^2 with sd in [lo, hi], whole and = T(n-T) mod 2n: smallest candidate, number of candidates, chance"""
    a = n * (n - 1.0) * lo * lo
    b = n * (n - 1.0) * hi * hi
    r = (T * (n - T)) % (2 * n)
    j = np.ceil((a - 1e-6 - r) / (2.0 * n))
    V = r + 2.0 * n * j
    k = 0
    f = V
    while V <= b + 1e-6 and k < 50:
        k += 1
        V += 2.0 * n
    return f, k, min(1.0, max(b - a, 1e-3) / (2.0 * n))


@njit(cache=True)
def third(n, T, V, G):
    """sum of cubes from the adjusted skewness G: value, half width of the rounding to 4 decimals"""
    m2 = V / n / n
    c = (n - 2.0) / np.sqrt(n * (n - 1.0)) * m2**1.5 * n
    Q = (V + float(T) * T) / n
    return G * c + 3.0 * T * Q / n - 2.0 * float(T) * T * T / n / n, c * 0.6e-4 + 1e-6


@njit(cache=True)
def fourth(n, T, V, P3, G2):
    m2 = V / n / n
    Q = (V + float(T) * T) / n
    c = n * m2 * m2 * (n - 2.0) * (n - 3.0) / ((n - 1.0) * (n + 1.0))
    m4 = (((G2 * (n - 2) * (n - 3) / (n - 1.0)) - 6) / (n + 1.0) + 3) * m2 * m2
    mu = float(T) / n
    return n * m4 + 4 * mu * P3 - 6 * mu * mu * Q + 3 * n * mu**4, c * 0.6e-4 + 1e-6


@njit(cache=True)
def half(n, T, x):
    """x = (S1/f)/(S2/g), S1+S2=T, f=floor(n/2), g=n-f, x in units of 1e-4: possible?, chance"""
    f = n // 2
    g = n - f
    y = x / 1e4 * f / g
    S1 = np.rint(T * y / (1 + y))
    S2 = T - S1
    if S2 <= 0 or S1 < 0:
        return False, 0.1
    v = S1 / f / (S2 / g) * 1e4
    d = 1e4 * g / f * float(T) / (S2 * S2)
    return abs(np.rint(v) - x) <= 1, min(1.0, 2.0 / d)


@njit(cache=True)
def moments(n, T, lo, hi, sk, ku):
    """how far does the chain sd -> skewness -> kurtosis hold for a list of n whole numbers with the sum T: 0..3 and the chances of the three steps (best over the possible V)"""
    best = 0
    c = np.ones(3)
    V, k, c0 = vcand(lo, hi, T, n)
    c[0] = c0
    if n < 4 or k == 0:
        return 0, c
    best = 1
    for j in range(k):
        W = V + 2.0 * n * j
        if W <= 0:
            if sk == 0.0:
                return 3, c
            continue
        p, w = third(n, T, W, sk / 1e4)
        z = np.rint((p - T) / 6)
        if abs(p - T - 6 * z) > w:
            continue
        if best < 2:
            best = 2
            c[1] = min(1.0, 2 * w / 6 * k)
        P = T + 6 * z
        Q = (W + float(T) * T) / n
        q, w = fourth(n, T, W, P, ku / 1e4)
        z = np.rint((q - Q) / 12)
        if abs(q - Q - 12 * z) <= w:
            c[2] = min(1.0, 2 * w / 12)
            return 3, c
    return best, c


@njit(cache=True)
def chain(n, T, lo, hi, sk, ku, ra):
    """evidence of the four checks sd, skewness, kurtosis, ratio of the halves for given sums T: + log 1/chance, -6 failed, 0 not possible to say"""
    m = len(n)
    E = np.zeros((m, 4))
    for i in range(m):
        if n[i] < 4 or T[i] < 1 or n[i] > 5000:
            E[i, 0] = -6
            E[i, 3] = -6
            continue
        s, c = moments(n[i], T[i], lo[i], hi[i], sk[i], ku[i])
        for j in range(3):
            if s > j:
                E[i, j] = min(7.0, -np.log(max(c[j], 1e-4)))
            elif s == j:
                E[i, j] = -6
        h, c4 = half(n[i], T[i], ra[i])
        E[i, 3] = min(7.0, -np.log(max(c4, 1e-4))) if h else -6
    return E


@njit(cache=True)
def hidden(n, Tb, lo, hi, sk, ku, ra, dmin, dmax):
    """the same for a version whose sum is hidden: Tb+dmin*n .. Tb+dmax*n are tried; columns: most checks passed (0..4), nearest |T-Tb| of a sum with all four, log of the number of sums expected by chance to pass all, number that do"""
    m = len(n)
    O = np.zeros((m, 4))
    for i in range(m):
        O[i, 1] = -1
        if n[i] < 4 or n[i] > 5000:
            continue
        e = 0.0
        bd = 1e9
        for T in range(max(int(Tb[i] + dmin * n[i]), 1), int(Tb[i] + dmax * n[i]) + 1):
            s, c = moments(n[i], T, lo[i], hi[i], sk[i], ku[i])
            h, c4 = half(n[i], T, ra[i])
            e += c[0] * 0.01 * 0.01 * c4 if n[i] < 60 else c[0] * 0.05 * 0.05 * c4
            O[i, 0] = max(O[i, 0], s + (1.0 if h else 0.0))
            if s == 3 and h:
                O[i, 3] += 1
                d = abs(T - Tb[i])
                if d < bd:
                    bd = d
                    O[i, 1] = d
        O[i, 2] = np.log(e + 1e-6)
    return O


def whole(k, n, D, tol=0.505):
    """k = round(D*p/n) for a whole p?   evidence as above"""
    n = np.maximum(n, 1)
    h = np.abs(D * np.rint(k * n / D) / n - k) <= tol
    c = np.minimum(1, n / D)
    return np.where(h, np.minimum(7.0, -np.log(np.maximum(c, 1e-4))), -6.0)


def code(D, c, z0, u):
    return np.rint((D[c].values.astype(float) - z0) / u)


def pairs_equal(L):
    e = np.column_stack([a == b for a, b in L])
    return e.sum(1)


C = dict(
    f01=(-2.610258792, 0.0005952465164),
    f02=(-1.424790222, 0.00047465543571),
    f03=(-0.768412261, 0.0008151231482),
    f04=(-4.853160544, 0.00015102613336),
    f05=(-2.982824866, 0.0011943520667),
    f06=(-2.81445413, 0.001073513326),
    f08=(-1.008481378, 0.021005265203),
    f09=(-3.265232799, 0.00039823597005),
    f10=(-1.59655073, 0.00034691255506),
    f11=(-0.938006234, 0.0031153772347),
    f12=(-1.907020891, 4.6586497547e-05),
    f14=(-3.32652944, 0.00039113088094),
    f15=(-1.60481287, 0.00033575994698),
    f16=(-2.104440358, 5.5867292964e-05),
    f17=(-5.096875404, 0.00016341521504),
)


def feats(R, D):
    """n1 = number of list entries that follows from sum and mean; real rows: n1 = n (99.5 %) or slightly larger (0.5 %)"""
    K = {c: code(D, c, *v) for c, v in C.items()}
    n = np.maximum(K['f08'] + 6, 1).astype(np.int64)
    Ts = np.maximum(K['f11'] + 6, 1).astype(np.int64)
    n1 = np.rint(Ts / np.maximum(1 + K['f01'] / 1e3, 0.1))
    d1 = n1 - n
    n1 = np.clip(
        np.where(np.abs(np.rint(1e3 * (Ts / np.maximum(n1, 1) - 1)) - K['f01']) <= 1, n1, n), 1, 5000
    ).astype(np.int64)
    mean = whole(K['f01'], n1, 1000)
    own = n1 == n
    near = (n1 > n) & (n1 <= n + 25)
    link = np.where(own, 2.5, np.where(near, -3.0, -6.0))
    r = np.sqrt(n1)
    f = {}

    def lim(sd, se):
        return np.maximum(np.maximum(sd - 0.5, 0) / 1e3, np.maximum(se - 0.5, 0) / 1e4 * r), np.minimum(
            (sd + 0.5) / 1e3, (se + 0.5) / 1e4 * r
        )

    lb, hb = lim(K['f06'], K['f15'])
    la, ha = lim(K['f05'], K['f10'])
    sb, sa = np.where(lb <= hb + 2e-6 * r, 4.0, -6.0), np.where(la <= ha + 2e-6 * r, 4.0, -6.0)
    E = chain(n1, Ts, lb, hb, K['f04'] - 25366.0, K['f12'] - 33333.0, K['f14'] + 1333.0)
    H = hidden(n1, Ts, la, ha, K['f17'] - 25366.0, K['f16'] - 33333.0, K['f09'] + 1600.0, -1.0, 0.3)
    hid = np.where(H[:, 3] > 0, np.clip(-H[:, 2] + np.log(np.maximum(H[:, 3], 1)) - 1, 0, 9), -6.0)
    eq = pairs_equal(
        [
            (K['f05'], K['f06']),
            (K['f10'], K['f15']),
            (K['f04'], K['f17']),
            (K['f12'], K['f16']),
            (K['f09'] + 1600, K['f14'] + 1333),
        ]
    )
    p2, p3 = whole(K['f02'], n1, 1e4), whole(K['f03'], n1, 1e4)
    q2, q3 = whole(K['f02'], n, 1e4), whole(K['f03'], n, 1e4)
    L = [mean, link, p2, p3, sb, sa, hid] + [E[:, j] for j in range(4)]
    f['a_all'] = sum(np.clip(x, -6, 4) for x in L)
    f['a_bad'] = sum((x < 0) * 1.0 for x in L)
    f['a_mean'], f['a_link'], f['a_dn'] = mean, link, np.sign(d1) * np.log1p(np.abs(d1))
    f['a_p2'], f['a_p3'], f['a_q2'], f['a_q3'], f['a_sesb'], f['a_sesa'] = p2, p3, q2, q3, sb, sa
    for j, c in enumerate(('sd', 'sk', 'ku', 'ha')):
        f['a_b' + c] = E[:, j]
    f['a_ahit'], f['a_ad'], f['a_ahid'], f['a_eq'] = (
        H[:, 0],
        np.where(H[:, 1] < 0, -3, np.log1p(np.maximum(H[:, 1], 0))),
        hid,
        eq,
    )
    from arith21 import cand_frac, donors

    N = np.arange(6, 301.0)
    sm = n1 > 300
    dn = donors(
        dict(
            f01=cand_frac(K['f01'], 1e3, N), f02=cand_frac(K['f02'], 1e4, N), f03=cand_frac(K['f03'], 1e4, N)
        ),
        np.minimum(n1, 300),
        N,
    )
    for c, x in dn.items():
        f[c] = np.where(sm, 0.0, x)
    for c, sd, se in (('r_a', 'f05', 'f10'), ('r_b', 'f06', 'f15')):
        f[c] = np.clip(np.log(np.square((K[sd] + 0.01) / 1e3 / ((K[se] + 0.01) / 1e4)) / n1), -4, 4)
    f['r_ts'] = np.clip(np.log(np.maximum(Ts / np.maximum(1 + K['f01'] / 1e3, 0.1), 0.5) / n1), -4, 4)
    return pd.DataFrame(f).astype(np.float32)
