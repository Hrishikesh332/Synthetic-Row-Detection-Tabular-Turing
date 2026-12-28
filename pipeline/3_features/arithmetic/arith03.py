"""T03, T13, T16 (same data set): the number columns are summary statistics of a hidden series of n readings x_1..x_n, every x a multiple of 0.1, at times t_1..t_n.
  standard error = SD / sqrt(n) with a whole n (true for 100 % of the released real rows, chance 0.3 %), SD^2 n (n-1) * 100 = n Q - T^2 whole with the residues of whole numbers (100 %, chance 5 %),
  excess kurtosis G2 and skewness G1 (the usual bias corrected formulas) belong to n whole numbers with this SD; longest gap <= duration <= (n-1) * longest gap; slope of x against t (|r| <= 1).
This file: T03 (f02 = SEM, f03 = SD, f04 = slope, f05 = duration, f10 = longest gap) and the common functions; arith13.py and arith16.py use them.
feats(R, D) -> DataFrame, one row per row of D; fitted on the reference rows R only: shares of every n, shares of zero, densities of free pairs.  No labels, no row order, no ids."""

import numpy as np, pandas as pd
from numba import njit

FL = -6.0
NMAX = 100
NS = np.arange(3, NMAX + 1)


def steps(v, z, u):
    x = (np.asarray(v, float) - z) / u
    k = np.rint(x)
    return np.maximum(k, 0).astype(np.int64), np.abs(x - k)


def pair(e, s, n):
    """is SD = SEM*sqrt(n) possible within the rounding of both (e, s in the same raw unit, whole steps)"""
    r = np.sqrt(n)
    return ((e - 0.5) * r <= s + 0.5 + 1e-6) & ((e + 0.5) * r >= s - 0.5 - 1e-6)


def shares(e, s):
    """shares of n among real rows (smoothed) and share of rows without spread"""
    z = (e == 0) & (s == 0)
    n = np.rint((s[~z] / np.maximum(e[~z], 1)) ** 2).astype(int)
    ok = (n >= 3) & (n <= NMAX) & pair(e[~z], s[~z], np.maximum(n, 1))
    h = np.bincount(n[ok], minlength=NMAX + 2).astype(float)[3 : NMAX + 1]
    w = np.convolve(h, [0.05, 0.1, 0.7, 0.1, 0.05], 'same') + 0.3 / (1 + (NS - 3) ** 1.0) + 0.02
    return w / w.sum(), (z.mean() * len(z) + 1) / (len(z) + 2)


def ev_pair(R, D, rng=np.random.default_rng(5)):
    """log ratio of 'both numbers belong to one series' against two free numbers; n that explains the row (0: none), number of n"""
    (er, sr), (e, s) = R, D
    pi, q0 = shares(er, sr)
    a, b = rng.integers(0, len(er), (2, 200000))
    u = (er[a] > 0) & (sr[b] > 0)
    L = np.log((sr[b][u] / er[a][u]) ** 2)
    g = np.linspace(-6, 14, 401)
    f = np.histogram(L, g)[0] / u.sum() / 0.05
    f = np.convolve(f, np.ones(9) / 9, 'same') + 1e-4
    ez, sz = (er == 0).mean() + 1e-3, (sr == 0).mean() + 1e-3
    lr = np.full(len(e), FL)
    n = np.zeros(len(e), int)
    m = (e > 0) & (s > 0)
    P = np.zeros((len(e), len(NS)))
    for j, k in enumerate(NS):
        ok = m & pair(e, s, k)
        w = np.log((s[ok] + 0.5) / (e[ok] - 0.5)) * 2 - np.log((s[ok] - 0.5) / (e[ok] + 0.5)) * 2
        P[ok, j] = (
            pi[j]
            * (1 - q0)
            / ((1 - ez) * (1 - sz))
            / np.maximum(w * f[np.clip(((np.log(k) + 6) / 0.05).astype(int), 0, len(f) - 1)], 1e-6)
        )
    t = P.sum(1)
    lr[m] = np.log(np.maximum(t[m], np.exp(FL)))
    n[m] = np.where(t[m] > 0, NS[P[m].argmax(1)], 0)
    z = (e == 0) & (s == 0)
    lr[z] = np.log(q0 / (ez * sz))
    n[z] = 1
    return np.maximum(lr, FL), n, pi


def classes(lo, hi, n):
    """whole numbers M = n Q - T^2 in [lo, hi] (Q = sum of squares, T = sum, T taken modulo n, same parity): list of (row, T, M)"""
    o = []
    for T in range(n):
        c = (n * T - T * T) % (2 * n)
        M = np.ceil((lo - c) / (2 * n) - 1e-9) * (2 * n) + c
        while True:
            i = np.where((M <= hi + 1e-9) & (M >= 0))[0]
            if not len(i):
                break
            o.append(np.column_stack([i, np.full(len(i), T), M[i]]))
            M = np.where(M <= hi + 1e-9, M + 2 * n, np.inf)
    return np.vstack(o).astype(np.int64) if o else np.zeros((0, 3), np.int64)


def nclasses(n):
    return sum(1 for T in range(n)) / (2 * n)


def dens(n):
    r = np.unique([(n * T - T * T) % (2 * n) for T in range(n)])
    return len(r) / (2 * n)


def window(s, res, n):
    """window of M = SD^2 n (n-1) * 100 for a rounded SD (s steps of size res)"""
    w = n * (n - 1) * 100.0 * res * res
    return np.maximum(s - 0.5, 0) ** 2 * w - 1e-6, (s + 0.5) ** 2 * w + 1e-6


def window_e(e, res, n):
    w = n * n * (n - 1) * 100.0 * res * res
    return np.maximum(e - 0.5, 0) ** 2 * w - 1e-6, (e + 0.5) ** 2 * w + 1e-6


def on_sd(s, res, n, W=window):
    """possible for n readings, and share of possible values around it"""
    lo, hi = W(s.astype(float), res, n)
    r = np.unique([(n * T - T * T) % (2 * n) for T in range(n)])
    ok = np.zeros(len(s), bool)
    for c in r:
        ok |= np.ceil((lo - c) / (2 * n) - 1e-9) * (2 * n) + c <= hi
    return ok, np.minimum(1, (hi - lo + 0.0) * dens(n))


@njit(cache=True)
def _rec(n, M, R, out_k, out_g, out_w, cap):
    """all multisets of n whole numbers with smallest value 0, largest <= R and n*Q - T^2 = M; kurtosis G2, skewness G1, log multiplicity.  x[0]=0 <= x[1] <= .. ; the last two values are solved"""
    x = np.zeros(n, np.int64)
    c = 0
    S = np.zeros(n + 1)
    Q = np.zeros(n + 1)
    lev = 1
    x[1] = -1
    f = np.zeros(n + 2)
    steps = 0
    for i in range(1, n + 2):
        f[i] = f[i - 1] + np.log(i)
    d = n - 2
    while lev >= 1:
        x[lev] += 1
        steps += 1
        if x[lev] > R or steps > 40000000:
            if steps > 40000000:
                return -1
            lev -= 1
            continue
        s = S[lev] + x[lev]
        q = Q[lev] + x[lev] * x[lev]
        if lev < n - 2:
            k = lev + 1
            m = q - s * s / k
            if n * m > M + 1e-6:
                lev -= 1
                continue
            S[lev + 1] = s
            Q[lev + 1] = q
            lev += 1
            x[lev] = x[lev - 1] - 1
            continue
        a = n - 1.0
        b = -2.0 * s
        e = n * q - s * s - M
        D = b * b - 4 * a * e
        if D < 0:
            if x[lev] * (n - 1) > s:
                lev -= 1
            continue
        y = (-b + np.sqrt(D)) / (2 * a)
        yi = np.rint(y)
        if yi < x[lev]:
            if x[lev] * (n - 1) > s:
                lev -= 1
            continue
        if abs(y - yi) < 1e-6 and yi <= R + 0.5:
            T = s + yi
            mu = T / n
            m2 = 0.0
            m3 = 0.0
            m4 = 0.0
            lw = f[n]
            run = 1
            for i in range(n):
                v = (x[i] if i < n - 1 else yi) - mu
                m2 += v * v
                m3 += v * v * v
                m4 += v * v * v * v
            m2 /= n
            m3 /= n
            m4 /= n
            pv = x[0]
            for i in range(1, n):
                v = x[i] if i < n - 1 else int(yi)
                if v == pv:
                    run += 1
                else:
                    lw -= f[run]
                    run = 1
                    pv = v
            lw -= f[run]
            if c >= cap:
                return -1
            out_k[c] = (n - 1.0) / ((n - 2.0) * (n - 3.0)) * ((n + 1.0) * (m4 / (m2 * m2) - 3.0) + 6.0)
            out_g[c] = np.sqrt(n * (n - 1.0)) / (n - 2.0) * m3 / m2**1.5
            out_w[c] = lw
            c += 1
    return c


_buf = (np.zeros(120000), np.zeros(120000), np.zeros(120000))
_MEM = {}
LIM = {4: 200000, 5: 60000, 6: 16000, 7: 13000, 8: 9000, 9: 4200}


def sets(n, M):
    """tables of all multisets with this n and M: kurtosis sorted + cumulated share of the ordered series, skewness sorted + kurtosis + share; None = not enumerated"""
    if n not in LIM or M > LIM[n] or M <= 0:
        return None
    if (n, M) not in _MEM:
        R = int(np.sqrt(2 * M / n) + 1e-9) + 1
        c = _rec(n, int(M), R, *_buf, len(_buf[0]))
        if c < 0:
            _MEM[n, M] = None
        elif c == 0:
            _MEM[n, M] = (np.zeros(0), np.zeros(1), np.zeros(0), np.zeros(0), np.zeros(0))
        else:
            k, g, w = [b[:c].copy() for b in _buf]
            w = np.exp(w - np.logaddexp.reduce(w))
            i = np.argsort(k)
            j = np.argsort(g)
            _MEM[n, M] = (k[i], np.r_[0, np.cumsum(w[i])], g[j], k[j], w[j])
    return _MEM[n, M]


@njit(cache=True)
def _both(gs, ks, w, g, k, tg, tk, o1, o2):
    for r in range(len(g)):
        i = np.searchsorted(gs, g[r] - tg)
        while i < len(gs) and gs[i] <= g[r] + tg:
            o1[r] += w[i]
            if abs(ks[i] - k[r]) <= tk:
                o2[r] += w[i]
            i += 1


def shape(s, res, ns, k, tk, g=None, tg=None, W=window, use=None):
    """for every n in ns: mean over the whole numbers M that the rounded SD allows of  P(kurtosis | n, M), P(skewness | n, M), P(both | n, M);  nan = not enumerated, 0 = impossible"""
    N = len(s)
    o = [np.zeros((N, len(ns))) for _ in range(3)]
    for j, n in enumerate(ns):
        q = np.arange(N) if use is None else np.where(use(n))[0]
        if not len(q):
            continue
        lo, hi = W(s[q].astype(float), res, n)
        c = classes(lo, hi, n)
        c = np.unique(c[:, [0, 2]], axis=0) if len(c) else c[:, :2]
        c = c[c[:, 1] > 0]
        cnt = np.zeros(N)
        miss = np.zeros(N, bool)
        if len(c):
            od = np.argsort(c[:, 1], kind='stable')
            c = c[od]
            cut = np.r_[0, np.flatnonzero(np.diff(c[:, 1])) + 1, len(c)]
            for a, b in zip(cut[:-1], cut[1:]):
                M = int(c[a, 1])
                i = q[c[a:b, 0]]
                t = sets(n, M)
                if t is None:
                    miss[i] = True
                    continue
                cnt[i] += 1
                o[0][i, j] += (
                    t[1][np.searchsorted(t[0], k[i] + tk, 'right')]
                    - t[1][np.searchsorted(t[0], k[i] - tk, 'left')]
                )
                if g is not None and len(t[2]):
                    u, v = np.zeros(len(i)), np.zeros(len(i))
                    _both(t[2], t[3], t[4], g[i], k[i], tg, tk, u, v)
                    o[1][i, j] += u
                    o[2][i, j] += v
        for x in o:
            x[:, j] /= np.maximum(cnt, 1)
            x[miss, j] = np.nan
    return o


def lg(x):
    return np.log(np.maximum(x, np.exp(FL)))


def dens1(x, ref, h, lo=0.01):
    """smooth density of a number column among the reference rows with spread"""
    g = np.linspace(np.min(ref) - 1, np.max(ref) + 1, 1201)
    d = g[1] - g[0]
    c = np.histogram(ref, np.r_[g - d / 2, g[-1] + d / 2])[0].astype(float)
    m = max(1, int(round(3 * h / d)))
    ker = np.exp(-0.5 * (np.arange(-m, m + 1) * d / h) ** 2)
    f = np.convolve(c, ker / ker.sum(), 'same') / len(ref) / d
    return np.maximum(np.interp(x, g, f), lo)


def lattice(k, res, pi, W=window, nn=28):
    """matrix rows x n (n = 3..): possible / chance of a rounded SD (or SEM with W = window_e) alone"""
    o = np.ones((len(k), len(NS)))
    for j, n in enumerate(NS[:nn]):
        a, c = on_sd(k, res, n, W)
        o[:, j] = a / np.maximum(c, 1e-6)
    return o


NE = list(range(4, 10))


def link(k, res, pi, L, x, tx, f0, g=None, tg=None, fg=None, W=window, only=None):
    """log ratio: does the kurtosis x (and the skewness g) belong to n whole numbers with this SD;  n unknown (weights pi and the lattice L of the SD) or known (only)"""
    ns = NE
    j = [n - 3 for n in ns]
    w = L * pi
    if only is not None:
        w = np.where(NS[None] == only[:, None], 1.0, 0.0)
        w[only < 3] = pi
    t = w.sum(1)
    w = w / np.maximum(t, 1e-12)[:, None]
    use = lambda n: w[:, n - 3] > 1e-4
    P = shape(k, res, ns, x, tx, g, tg, W, use)
    rest = 1 - w[:, j].sum(1)
    o = []
    for p, q in zip(
        P, (2 * tx * f0, None if g is None else 2 * tg * fg, None if g is None else 2 * tx * f0 * 2 * tg * fg)
    ):
        if q is None:
            o.append(None)
            continue
        r = np.where(np.isnan(p), 1.0, p / q[:, None])
        o.append(np.where(t > 0, lg((w[:, j] * r).sum(1) + rest), 0.0))
    return o


def known(k, res, n, x, tx, f0, g=None, tg=None, fg=None):
    """the same when n is known: all sets for n <= 9, for larger n the sums of third and fourth powers (whole numbers, = T mod 6 and = Q mod 12)"""
    o = np.zeros(len(k))
    a = (n >= 4) & (n <= 9)
    if a.any():
        r = link(
            k[a],
            res,
            np.ones(len(NS)),
            np.ones((a.sum(), len(NS))),
            x[a],
            tx,
            f0[a],
            None if g is None else g[a],
            tg,
            None if fg is None else fg[a],
            only=n[a],
        )
        o[a] = r[0] if g is None else r[2]
    if g is None:
        return o
    for m in np.unique(n[(n > 9) & (n <= 70)]):
        i = np.where(n == m)[0]
        lo, hi = window(k[i].astype(float), res, int(m))
        c = classes(lo, hi, int(m))
        if not len(c):
            o[i] = FL
            continue
        r, T, M = c[:, 0], c[:, 1].astype(float), c[:, 2].astype(float)
        j = i[r]
        Q = (M + T * T) / m
        u = T / m
        m2 = M / m**2
        b = (m - 2) / np.sqrt(m * (m - 1.0))
        d = (m - 2.0) * (m - 3.0) / ((m - 1.0) * (m + 1.0))
        C3 = m * g[j] * b * m2**1.5 + 3 * u * Q - 2 * m * u**3
        t3 = m * b * m2**1.5 * tg + 1e-6
        C = T + 6 * np.rint((C3 - T) / 6)
        ok = np.abs(C3 - C) <= t3
        k2 = (x[j] * (m - 2.0) * (m - 3.0) / (m - 1.0) - 6) / (m + 1.0) + 3
        C4 = m * k2 * m2 * m2 + 4 * u * C - 6 * u * u * Q + 3 * m * u**4
        t4 = m * m2 * m2 * d * tx + 1e-6
        ok &= np.abs(C4 - Q - 12 * np.rint((C4 - Q) / 12)) <= t4
        ch = np.minimum(1, t3 / 3) * np.minimum(1, t4 / 6)
        h = np.bincount(r, ok * 1.0, len(i))
        e = np.bincount(r, ch, len(i))
        o[i] = np.where(h > 0, np.log(np.maximum(h, 1) / np.clip(e, 1e-6, 1)), FL)
    return o


def gaps(n, gap, dur):
    """duration against longest gap (minutes): log ratio and distance to the largest possible ratio n-1"""
    r = np.log(np.maximum(dur, 0) + 3) - np.log(np.maximum(gap, 0) + 3)
    return r, np.where(n > 1, np.log(np.maximum(n - 1, 1.0)) - r, 0.0)


def minute(x):
    """distance to a whole minute (0..1)"""
    return 2 * np.abs(x - np.rint(x))


def ksg(X, Q, k=4):
    """local dependence of the columns of Q (rows to score) among the reference rows X: log of the number of reference rows in the box of the k-th neighbour against the number expected from the single columns"""
    X, Q = np.column_stack(X).astype(float), np.column_stack(Q).astype(float)
    N, d = X.shape
    o = np.zeros(len(Q))
    for s in range(0, len(Q), 500):
        D = np.abs(Q[s : s + 500, None, :] - X[None])
        M = D.max(2)
        e = np.partition(M, k - 1, axis=1)[:, k - 1] + 1e-9
        o[s : s + 500] = (
            np.log((M <= e[:, None]).sum(1))
            + (d - 1) * np.log(N)
            - np.log((D <= e[:, None, None]).sum(1)).sum(1)
        )
    return o


def single(k, res, pi, W, nn=28, cap=1.0):
    """posterior of n' from one single value (SD or SEM), only the lattice and the shares of n: best n', its share, matrix of the fitting n'"""
    o = np.zeros((len(k), nn))
    ok = np.zeros((len(k), nn), bool)
    for j, n in enumerate(NS[:nn]):
        a, c = on_sd(k, res, n, W)
        ok[:, j] = a
        o[:, j] = pi[j] * a / np.maximum(c, 1e-6)
    t = o.sum(1) + pi[nn:].sum()
    b = o.argmax(1)
    return np.where(o.max(1) > 0, NS[b], 0), o.max(1) / np.maximum(t, 1e-12), ok


def rankd(ref, a, b):
    s = np.sort(ref)
    r = lambda v: (np.searchsorted(s, v, 'left') + np.searchsorted(s, v, 'right')) / 2.0
    return r(a) - r(b)


def donors(er, sr, e, s, res, pi, n):
    """er, sr reference, e, s rows to score (steps); n = n of the pair (0: the two do not belong together)"""
    ns, ps, os_ = single(s, res, pi, window)
    ne, pe, oe = single(e, res, pi, window_e)
    m = (e > 0) & (s > 0)
    lx = np.where(m, 2 * np.log(np.maximum(s, 1) / np.maximum(e, 1)), 0.0)
    nx = np.exp(lx)
    LN = np.log(NS[: os_.shape[1]])
    near = lambda ok: np.where(
        ok.any(1), LN[np.where(ok, np.abs(LN[None] - lx[:, None]), 99.0).argmin(1)] - lx, 2.5
    )
    n2 = np.where(ne > 0, ne, np.maximum(np.rint(nx), 2))
    sd2 = e * np.sqrt(n2)
    r = np.where(m, np.log(np.maximum(sd2, 1)) - np.log(np.maximum(s, 1)), 0.0)
    n1 = np.where(ns > 0, ns, np.maximum(np.rint(nx), 2))
    se1 = s / np.sqrt(n1)
    q = er > 0
    f = dict(
        dn_s=np.where(m, np.clip(near(os_), -2.5, 2.5), 0),
        dn_e=np.where(m, np.clip(near(oe), -2.5, 2.5), 0),
        dn_ps=ps * m,
        dn_pe=pe * m,
        dn_se=np.where(m, np.log(np.maximum(ns, 1.0) / np.maximum(ne, 1.0)), 0),
        dn_same=((os_ & oe).any(1) & m) * 1.0,
        dn_sd=np.clip(r, -3, 3),
        dn_rs=np.where(m, np.log1p(np.abs(rankd(sr[q], sd2, s))), 0),
        dn_re=np.where(m, np.log1p(np.abs(rankd(er[q], se1, e))), 0),
        dn_x=np.where(m, np.clip(lx - np.log(np.maximum(n1, 1)), -3, 3), 0),
    )
    f['dn_rm'] = np.minimum(f['dn_rs'], f['dn_re'])
    return f


Z = dict(
    e=(-1.76082282, 0.000127181224),
    s=(-1.85178904, 0.000047642470),
    d=(-0.89967722, 0.000032788785),
    g=(-1.005804, 0.000083874309),
    c=(0.030437, 1.0),
)


def feats(R, D):
    def dec(X):
        (e, a), (s, b) = steps(X.f02, *Z['e']), steps(X.f03, *Z['s'])
        return (
            e,
            s,
            (a > 0.2) | (b > 0.2),
            (X.f10.values - Z['g'][0]) / 5.5916206e-05 / 15.0 + 0.127,
            (X.f05.values - Z['d'][0]) / Z['d'][1] / 17.361111 + 0.387,
            X.f04.values - Z['c'][0],
        )

    er, sr, _, gr, dr, cr = dec(R)
    e, s, off, gap, dur, C = dec(D)
    lr, n, pi = ev_pair((er, sr), (e, s))
    lr = np.where(off, FL, lr)
    nr = ev_pair((er, sr), (er, sr))[1]
    lt = lattice(s, 1e-5, pi)
    l1 = lg(lt @ pi)
    l2 = lg(lattice(e, 1e-5, pi, window_e) @ pi)
    z = (e == 0) | (s == 0)
    c0 = np.abs(C) < 6e-7
    j = np.clip(n - 3, 0, len(NS) - 1)
    nl = np.where((n >= 3) & (n <= 30), lg(lt[np.arange(len(n)), j]), 0.0)
    L = lambda x: np.log(np.maximum(x, 0) + 1)
    sl = lambda c, t: np.arcsinh(c * (t + 1) / 0.05)
    q = lambda s: np.log(s * 1e-5 + 0.02)
    r, g = gaps(n, gap, dur)
    co = C * (dur + 3) / np.maximum(s * 1e-5 * np.sqrt(np.maximum(n, 2) - 1.0), 0.02)
    ed = ksg((L(gr), L(dr)), (L(gap), L(dur)), 4)
    e9 = ksg((L(gr), L(dr)), (L(gap), L(dur)), 12)
    cs = ksg((sl(cr, dr), q(sr)), (sl(C, dur), q(s)), 8)
    en = ksg((L(gr), 0.3 * L(nr)), (L(gap), 0.3 * L(n)), 8)
    dn = ksg((L(dr), 0.3 * L(nr)), (L(dur), 0.3 * L(n)), 8)
    rest = np.clip(dur - gap, -1, None)
    im = ((gap > dur + 0.1) | ((dur > (n - 1) * gap + 1) & (n > 1))) * 1.0
    tot = np.where(z & c0 & (e == s), lr, np.where(z, -12, lr + nl))
    F = dict(
        a3_all=np.maximum(tot, -12) + np.clip(ed, -5, 5) + np.clip(cs, -4, 4),
        a3_ss=lr,
        a3_nl=nl,
        a3_s=np.where(z, 0, l1),
        a3_e=np.where(z, 0, l2),
        a3_n=np.log(np.maximum(n, 0.5)),
        a3_zero=np.where(z & c0, 1.0, np.where(z | c0, -1.0, 0.0)),
        a3_ed=ed,
        a3_ed12=e9,
        a3_im=im,
        a3_cs=cs,
        a3_en=en,
        a3_dn=dn,
        a3_gd=r,
        a3_gn=g,
        a3_rest=np.log(rest + 2) - np.log(np.maximum(n - 2.0, 1)),
        a3_co=np.arcsinh(co),
        a3_mg=minute(gap),
        a3_md=minute(dur),
    )
    F.update(donors(er, sr, e, s, 1e-5, pi, n))
    return pd.DataFrame(F).astype(np.float32)
