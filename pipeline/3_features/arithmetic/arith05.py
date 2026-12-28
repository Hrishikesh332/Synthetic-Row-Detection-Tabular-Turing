"""T05 (and T11 through arith11.py): a row = a hidden list of N entries, each with a size (whole number) and a time (minutes).
  sizes, five columns of one list: smallest (T05: rather the 10 % quantile), third largest, second largest, 90 % quantile (linear interpolation, not rounded: N follows from it to .01), largest;  one more column = their total (known to about 22 units):  all sizes equal (95 % / 85 % of the real rows) -> total = N * size with N >= 5 (T11: 7)
  times: the N - 1 gaps:  largest M, standard deviation s (n - 1 in the denominator), mean (T11: sum S), all rounded to minutes, and c = number of gaps that end on another day:  c <= N - 1,  (n-1) s^2 + S^2/n = sum of squares between its smallest and largest possible value for (S, M, c)
All released real rows pass (one of 1706 misses the gap rule by 4e-5).  feats(R, D): scales are constants of the released real rows; only the rank distances use R.  evidence: + log(1/chance) passed, - 6 failed, 0 cannot be made
Donor columns (w_, r_): a size that was copied together with the total still divides it; distance of every size to the most frequent size of the row in ranks of the reference rows."""

import numpy as np, pandas as pd
from numba import njit

P = dict(
    T05=dict(
        size=dict(
            lo=('f19', -0.0890050700, 5.6652647333e-06),
            x3=('f12', -0.0854822430, 4.3074496989e-06),
            x2=('f13', -0.0871009810, 3.8438011707e-06),
            q=('f09', -0.0929874010, 5.5778809384e-06),
            hi=('f18', -0.0862265390, 3.2966590771e-06),
        ),
        z=1.0,
        tot=('f21', -0.037817600, 2.29440496024e-08),
        M=('f05', -1.416700343, 2.424499141e-05),
        s=('f06', -1.384985773, 5.5553873033e-05),
        m=('f22', -1.584117057, 8.9842757021e-05),
        c=('f07', -0.606918543, 2 * 0.064743439588),
        sum=0,
        nmin=5,
    ),
    T11=dict(
        size=dict(
            lo=('f18', -0.1299419091, 3.244473319954e-06),
            x3=('f11', -0.1295923726, 2.601376441503e-06),
            x2=('f16', -0.1187556178, 2.028879832931e-06),
            q=('f19', -0.1377802005, 3.225149162324e-06),
            hi=('f20', -0.1186734516, 1.833556793311e-06),
        ),
        z=4.0,
        tot=('f12', -0.071961373, 1.73932464883e-08),
        M=('f22', -1.337986847, 2.3063199694e-05),
        s=('f09', -1.286286368, 6.3302456282e-05),
        m=('f06', -1.390533992, 1.2132413694e-05),
        c=('f08', -0.632416321, 3 * 0.029636462295),
        sum=1,
        nmin=7,
    ),
)
DAY = 1440.0


@njit(cache=True)
def qrange(n, S, M, c):
    """smallest and largest sum of squares of n gaps with sum S, largest M, n - c of them shorter than one day"""
    r = max(S - M, 0.0)
    k = n - 1
    if k < 1:
        return M * M, M * M
    sm = min(max(n - c, 0), k) if c >= 1 else k
    big = k - sm
    lo = r * r / k
    if r / k > DAY and sm > 0 and big > 0:
        lo = (r - sm * DAY) ** 2 / big + sm * DAY * DAY
    if M <= 0:
        return 0.0, 0.0
    t = np.floor(r / M)
    hi = t * M * M + (r - t * M) ** 2 if t < k else r * M
    if M > DAY:
        if t > big:
            hi = big * M * M + min(r - big * M, sm * DAY) * DAY
        elif t == big:
            x = r - t * M
            hi = t * M * M + (x * x if x <= DAY else DAY * x)
    return M * M + lo, M * M + hi


@njit(cache=True)
def gap(n, M, s, m, c, is_sum):
    """relative miss of the gap rule for n gaps (0 = possible) and the position of the sum of squares between its limits"""
    if is_sum:
        Sl, Sh = max(m - 0.51, 0.0), m + 0.51
    else:
        Sl, Sh = max(n * (m - 0.51), 0.0), n * (m + 0.51)
    Ml, Mh, sl, sh = max(M - 0.51, 0.0), M + 0.51, max(s - 0.51, 0.0), s + 0.51
    if Sh < Ml:
        return (Ml - Sh) / Ml, -1.0
    a, _ = qrange(n, Sl, Ml, c)
    _, b = qrange(n, Sh, Mh, c)
    ql = (n - 1) * sl * sl + Sl * Sl / n
    qh = (n - 1) * sh * sh + Sh * Sh / n
    mid = 0.5 * (ql + qh)
    p = (mid - a) / max(b - a, 1e-9) if b > a * (1 + 1e-6) else 0.5
    if ql > b:
        return (ql - b) / max(b, 1.0), p
    if qh < a:
        return (a - qh) / max(a, 1.0), p
    return 0.0, p


@njit(cache=True)
def sizes(N, x, qf, e, T, tol):
    """can N entries have these five sizes and this total?   x = lo, x3, x2, q, hi;  qf = quantile without rounding, e = its tolerance"""
    lo, x3, x2, q, hi = x[0], x[1], x[2], qf, x[4]
    if lo == hi:
        return abs(T - N * lo) <= tol + 0.55 * N
    if N <= 10:
        f = 1.1 - 0.1 * N
        g = x2 + f * (hi - x2)
        ok = abs(q - g) <= e
    elif N <= 20:
        f = 2.1 - 0.1 * N
        g = x3 + f * (x2 - x3)
        ok = abs(q - g) <= e
    else:
        ok = q <= x3 + e
    if not ok:
        return False
    if N <= 20:
        a = hi + x2 + x3 + max(N - 5, 0) * lo
        b = hi + x2 + (N - 2) * x3
    else:
        k = int(np.ceil((N - 1) - 0.9 * (N - 1) - 1e-9))
        a = hi + x2 + x3 + max(k - 3, 0) * q + (N - max(k, 3) - k) * lo
        b = hi + x2 + max(k - 2, 0) * x3 + (N - max(k, 2)) * q
    return (T >= a - tol - 0.6 * N) & (T <= b + tol + 0.6 * N)


@njit(cache=True)
def scan(X, qf, eq, T, tol, M, s, m, c, is_sum, grid, nmin):
    """over all N: how many fit the sizes and the total (A), the gaps (B), both; first N of each; smallest and largest N of the gaps"""
    L = len(T)
    o = np.zeros((L, 9))
    for i in range(L):
        nA = nB = nAB = 0
        fA = fAB = lB = hB = 0.0
        best = 9.0
        for N in grid:
            A = N >= nmin and sizes(N, X[i], qf[i], eq[i], T[i], tol[i])
            B = False
            if (
                N - 1 >= c[i]
                and c[i] <= (m[i] + 0.5) * (1.0 if is_sum else N - 1.0) / DAY + 1.0
                and (c[i] > 0 or M[i] < DAY)
            ):
                d, _ = gap(N - 1, M[i], s[i], m[i], c[i], is_sum)
                B = d <= 2e-4 or (M[i] <= 3 and s[i] <= 1)
                if A and d < best:
                    best = d
            if A:
                nA += 1
                if nA == 1:
                    fA = N
            if B:
                nB += 1
                hB = N
                if nB == 1:
                    lB = N
            if A and B:
                nAB += 1
                if nAB == 1:
                    fAB = N
        o[i, 0] = nA
        o[i, 1] = nB
        o[i, 2] = nAB
        o[i, 3] = fA
        o[i, 4] = fAB
        o[i, 5] = lB
        o[i, 6] = hB
        o[i, 7] = best
        N = fAB if nAB else (fA if nA else 0.0)
        if N > 1:
            d, p = gap(N - 1, M[i], s[i], m[i], c[i], is_sum)
            o[i, 8] = p
        else:
            o[i, 8] = -2.0
    return o


def feats(R, D, t='T05'):
    p = P[t]
    num = lambda X, c: X[c].values.astype(float)
    off = np.zeros(len(D))
    f = {}

    def code(X, k, cnt=False, free=None):
        c, z, u = k
        v = num(X, c)
        y = (v - z) / u
        r = np.rint(y)
        if cnt:
            off[:] += (True if free is None else ~free) & (
                np.abs(v - z - r * u)
                > 0.75e-6 + 0.6 * np.abs(np.spacing(v.astype(np.float32))) + 1.5e-10 * np.abs(r)
            )
        return r

    names = list(p['size'])
    x3 = code(D, p['size']['x3'])
    lo = code(D, p['size']['lo'])
    X = np.column_stack(
        [
            code(D, p['size'][k], k != 'q', (np.abs(lo - x3) > 1.5) if k == 'lo' and t == 'T05' else None)
            + p['z']
            for k in names
        ]
    )
    M, s, m, c = [code(D, p[k], True) for k in ('M', 's', 'm', 'c')]
    tc, ta, tb = p['tot']
    v = num(D, tc)
    T = (v - ta) / tb
    sp = lambda v: np.abs(np.spacing(v.astype(np.float32))).astype(float)
    tol = (0.55e-6 + sp(v)) / tb + 1e-6 * np.abs(T)
    qc, qz, qu = p['size']['q']
    qv = num(D, qc)
    qf = (qv - qz) / qu + p['z']
    eq = (0.55e-6 + sp(qv)) / qu + 1e-7 * np.abs(qf)
    X = np.maximum(X, 1)
    M, s, m, c = [np.maximum(a, 0) for a in (M, s, m, c)]
    g = np.unique(np.r_[np.arange(2, 1201), np.rint(np.geomspace(1200, 30000, 150))]).astype(np.int64)
    o = scan(X, qf, eq, T, tol, M, s, m, c.astype(np.int64), p['sum'] == 1, g, p['nmin'])
    nA, nB, nAB, fA, fAB, lB, hB, miss, pos = o.T
    lo, x3, x2, q, hi = X.T
    same = lo == hi
    ordr = (lo <= x3) & (x3 <= x2) & (x2 <= hi) & (lo <= q) & (q <= hi)
    N0 = np.maximum(np.rint(T / lo), 1)
    chance = np.where(
        same,
        np.minimum(1, (2 * tol + 1.1 * N0 + 1) / lo),
        np.where(
            fA <= 10,
            np.minimum(1, 2 * eq * (11 - p['nmin']) / np.maximum(hi - x2, 1)),
            np.where(fA <= 20, np.minimum(1, 20 * eq / np.maximum(x2 - x3, 1)), 0.7),
        ),
    )
    A = dict(
        ord=np.where(ordr, 0.5, -6.0),
        set=np.where(nA > 0, np.minimum(7, -np.log(chance)), -6.0),
        gap=np.where(nB > 0, 0.5, -6.0),
        both=np.where(
            (nA == 0) | (nB == 0),
            0.0,
            np.where(nAB > 0, np.minimum(4.0, np.log(60.0 / np.clip(hB - lB + 1, 1, 60))), -6.0),
        ),
    )
    A['grid'] = np.where(off > 0, -6.0, 3.0)
    f['a_all'] = sum(A.values())
    f['a_bad'] = sum((a <= -5.9) * 1.0 for a in A.values())
    f.update({'a_' + k: a for k, a in A.items()})
    f['off'] = off
    f['b_n'] = np.log(np.where(nAB > 0, fAB, np.where(nA > 0, fA, 1.0)))
    f['b_lo'] = np.log(np.maximum(lB, 1))
    f['b_hi'] = np.log(np.maximum(hB, 1))
    f['b_miss'] = np.log(np.clip(miss, 1e-6, 9.0))
    f['b_pos'] = np.clip(pos, -2, 3)
    f['b_day'] = (c + 1) / np.maximum(np.where(nA > 0, fA, np.maximum(lB, 1)), 1)
    for j, k in enumerate(names):
        x = X[:, j]
        n = T / x
        w = (tol + 0.55 * np.maximum(n, 1) + 0.5) / x
        r = np.abs(n - np.rint(n))
        f['w_' + k] = np.where(
            (2 * w >= 1) | (n < 1.5),
            0.0,
            np.where(
                (r <= w) & (np.rint(n) >= p['nmin']),
                np.minimum(5.0, -np.log(np.minimum(1, 2 * w))),
                -np.minimum(3.0, 1 + np.log(np.maximum(r / w, 1))),
            ),
        )
    cnt = (X[:, :, None] == X[:, None, :]).sum(2)
    j = np.argmax(cnt - 1e-3 * np.abs(np.arange(5) - 2), 1)
    mode = X[np.arange(len(X)), j]
    srt = np.sort(code(R, p['size']['x2']) + p['z'])
    rk = lambda y: (np.searchsorted(srt, y - 0.25, 'left') + np.searchsorted(srt, y + 0.25, 'right')) / 2.0
    rm = rk(mode)
    f['g_k'] = cnt.max(1)
    for i, k in enumerate(names):
        d = rk(X[:, i]) - rm
        f['r_' + k] = np.sign(d) * np.log1p(np.abs(d))
    f['g_w'] = sum((f['w_' + k] > 0) * 1.0 for k in names) - sum((f['w_' + k] < 0) * 1.0 for k in names)
    return pd.DataFrame(f).astype(np.float32)
