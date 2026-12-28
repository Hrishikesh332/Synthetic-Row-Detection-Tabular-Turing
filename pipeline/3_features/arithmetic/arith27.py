"""T27: every row summarises n = k03 + 8 hidden events of one group (the same kind of events as in T30): duration T_i (whole seconds), amount A_i (hundredths, nearly equal in the group) and speed y_i = A_i / T_i.
  f04 = number of distinct days (k04 + 5 <= n), f02 = middle of the amounts (k02 + .455), f08 = largest amount (k08 + 1 >= k02), f07 = quartile distance of T (.01 min, k07 + 5), f01 = standard error of T (.001 min), f09 = sum of the speeds y_i (whole numbers),
  f06 = ratio of the mean speeds of two parts of the events (1e-4, centre 1).
T_i are whole seconds, so for n % 4 = 1 the quartile distance is a whole number of seconds: k07 + 5 = round(5 m / 3), two of five residues never occur; n % 4 = 3: halves of seconds, else quarters (some residues are more frequent, as found in the released rows).
Checked against T30, whose rows give the mean speed for the same kind of events: ln(f09 / n) depends on A, n and the spread with the same coefficients and the same scatter (.16) in both tables.
feats(R, D): densities fitted on R only; no labels, no row order, no ids."""

import numpy as np, pandas as pd
from scipy.special import ndtr, ndtri
from arith03 import rankd, ksg

CO = dict(
    f01=(-0.296982, 26.660403, 155036),
    f02=(-1.650947, 4.45596, 501),
    f03=(-0.569714, 7.333823, 606),
    f04=(-1.143922, 3.041015, 88),
    f06=(-1.533701, 26.962216, 187477),
    f07=(-0.673088, 15.403081, 8146),
    f08=(-1.661397, 4.429746, 502),
    f09=(-0.581602, 8.904768, 9293),
)
L = np.log


def codes(X):
    o = {}
    off = np.zeros(len(X))
    for c, (a, b, k) in CO.items():
        x = (X[c].values.astype(float) - a) / (b - a) * k
        r = np.rint(x)
        o[c] = r
        off = np.maximum(off, np.abs(x - r) if k < 20000 else 0)
    return pd.DataFrame(o), off


def derive(K):
    n = np.maximum(K.f03.values + 8, 1.0)
    A = np.maximum(K.f02.values, 0) + 0.455
    V = np.maximum(K.f09.values, 0) + 0.3
    y = V / n
    se = np.maximum(K.f01.values, 0) + 3
    sd = se * np.sqrt(n) / 10
    q = np.maximum(K.f07.values, 0) + 5.0
    T = 60 * A / y
    r = L((np.maximum(K.f06.values, 0) + 200) / 1e4)
    dd = np.clip(n - K.f04.values - 5, -20, 600)
    return dict(
        n=L(n),
        A=L(A),
        v=L(V),
        y=L(y),
        se=L(se),
        sd=L(sd),
        q=L(q),
        T=L(T),
        r=r,
        dd=dd,
        d8=K.f08.values - K.f02.values + 1,
        days=L(np.maximum(K.f04.values + 5, 1.0)),
        N=n,
    )


def design(v):
    return np.column_stack(
        [np.ones(len(v['n'])), v['A'], v['A'] ** 2, v['n'], v['n'] ** 2, v['q'], v['sd'], v['q'] * v['A']]
    )


def robust(X, y, it=25):
    w = np.ones(len(y))
    for _ in range(it):
        W = X * w[:, None]
        b = np.linalg.solve(W.T @ X + 1e-6 * np.eye(X.shape[1]), W.T @ y)
        e = y - X @ b
        s = 1.48 * np.median(np.abs(e)) + 1e-9
        w = 1 / (1 + (e / (2.5 * s)) ** 2)
    return b, s


def kde(ref, x, h):
    return (
        np.concatenate(
            [
                np.exp(-0.5 * ((x[i : i + 3000, None] - ref[None]) / h) ** 2).mean(1)
                for i in range(0, len(x), 3000)
            ]
        )
        / h
        / 2.5066
    )


def cdens(xr, yr, x, y, hx, hy):
    """log density of y given x (kernels over the reference rows)"""
    o = np.zeros(len(x))
    for a in range(0, len(x), 2000):
        s = slice(a, a + 2000)
        w = np.exp(-0.5 * np.minimum(((x[s, None] - xr[None]) / hx) ** 2, 300)) + 1e-7
        k = np.exp(-0.5 * ((y[s, None] - yr[None]) / hy) ** 2) / hy / 2.5066 + 1e-4
        o[s] = L((w * k).sum(1) / w.sum(1))
    return o


def score(Xr, yr, X, y, h, hy):
    """normal score of y given the columns X (kernel weights over the reference rows)"""
    o = np.zeros(len(y))
    Xr, X, h = np.column_stack(Xr), np.column_stack(X), np.asarray(h)
    for a in range(0, len(y), 1000):
        s = slice(a, a + 1000)
        w = np.exp(-0.5 * np.minimum((((X[s, None] - Xr[None]) / h) ** 2).sum(2), 200)) + 1e-6
        o[s] = ndtri(np.clip((w * ndtr((y[s, None] - yr[None]) / hy)).sum(1) / w.sum(1), 2e-4, 1 - 2e-4))
    return o


def lattice(q, n):
    """log probability of the residue (modulo 5 steps = 3 seconds) of the quartile distance, given n % 4, against a free value"""
    P = np.zeros((4, 5))
    for m4, den in ((0, 4), (1, 1), (2, 4), (3, 2)):
        for m in range(0, den * 60):
            c = m / den * 5 / 3
            f = np.floor(c + 1e-9)
            g = c - f
            for a, w in (
                [(f + 1, 1.0)]
                if g > 0.5 + 1e-6
                else [(f, 1.0)] if g < 0.5 - 1e-6 else [(f, 0.5), (f + 1, 0.5)]
            ):
                P[m4, int(a) % 5] += w
    P /= P.sum(1, keepdims=True)
    P = 0.985 * P + 0.015 * 0.2
    return L(P[n.astype(int) % 4, q.astype(int) % 5] * 5)


G0 = dict(
    f01=(-0.296982, 0.000173878),
    f02=(-1.650947, 0.012189435),
    f03=(-0.569714, 0.01304214),
    f04=(-1.143922, 0.047556099),
    f07=(-0.680982, 0.001973505),
    f08=(-1.661397, 0.012133752),
)


def dec(D):
    return {c: np.rint((D[c].values.astype(float) - z) / u).astype(int) for c, (z, u) in G0.items()}


def first(R, D):
    r, K = dec(R), dec(D)
    n = np.maximum(K['f03'] + 4, 1)
    ok = ~np.isin((K['f07'] + 1) % 10, [1, 4, 6, 9])
    c1 = n % 4 == 1
    rn = np.maximum(r['f03'] + 4, 1)
    rok = ~np.isin((r['f07'] + 1) % 10, [1, 4, 6, 9])
    f = {}
    p = [
        (rok[rn % 4 == a].sum() + 30 * (1.0 if a == 1 else 0.62)) / ((rn % 4 == a).sum() + 30)
        for a in range(4)
    ]
    p = np.minimum(np.array(p), 0.997)
    q = p[n % 4]
    f['a27_all'] = np.where(ok, np.log(q / 0.6), np.log((1 - q) / 0.4))
    f['a27_all'] = np.maximum(f['a27_all'], -5)
    f['a27_ok'] = ok * 1.0
    f['a27_c1'] = c1 * 1.0
    sh = np.mean(rn % 4 == 1)
    f['a27_donor'] = np.where(ok, sh / np.mean(rok), 0.0)
    f['a27_bad'] = (c1 & ~ok) * 1.0
    f['a27_dist'] = np.clip(n - K['f04'] - 1, -5, 40)
    f['a27_d28'] = np.clip(K['f08'] - K['f02'] + 1, -6, 12)
    rr = (r['f07'] + 1) / (r['f01'] + 3.0)
    ln = np.log(rn)
    h = np.log(np.clip(n, 4, 700))
    g = np.array(
        [
            np.quantile(rr[np.abs(ln - a) < 0.25], 0.98) if (np.abs(ln - a) < 0.25).sum() > 20 else 1.0
            for a in np.log(np.arange(4, 60))
        ]
    )
    f['a27_lim'] = np.clip(
        np.log(np.maximum(K['f07'] + 1, 0) / np.maximum(K['f01'] + 3.0, 1) + 1e-3)
        - np.log(g[np.clip(n, 4, 59) - 4]),
        -4,
        3,
    )
    return pd.DataFrame(f).astype(np.float32)


def feats(R, D):
    KR, _ = codes(R)
    K, off = codes(D)
    r, v = derive(KR), derive(K)
    zr, z = (KR.f02.values == 0), (K.f02.values <= 0)
    ok = ~zr
    F = {}
    b, s = robust(design(r)[ok], r['y'][ok])
    er = (r['y'] - design(r) @ b)[ok]
    e = v['y'] - design(v) @ b
    pe = L(kde(er, e, 0.35 * s) + 0.01)
    pe0 = L(
        kde(np.concatenate([er + d for d in np.random.default_rng(0).normal(0, 0.45, 12)]), e, 0.15) + 0.01
    )
    F['a27_ls'] = np.where(z, 0, pe - pe0)
    F['a27_s'] = np.where(z, 0, np.clip(e, -4, 4))
    F['a27_as'] = np.where(z, 0, np.clip(np.abs(e) / s, 0, 20))
    F['a27_ps'] = np.where(z, 0, pe)
    b1, s1 = robust(np.column_stack([np.ones(ok.sum()), r['A'][ok], r['n'][ok]]), r['y'][ok])
    F['a27_y'] = np.where(
        z, 0, np.clip(v['y'] - np.column_stack([np.ones(len(e)), v['A'], v['n']]) @ b1, -4, 4)
    )
    d8r, d8 = np.arcsinh(r['d8']), np.arcsinh(v['d8'])
    F['a27_l8'] = np.where(v['d8'] < 0, -6.0, cdens(r['n'], d8r, v['n'], d8, 0.45, 0.3) + 1.2)
    F['a27_8'] = np.clip(d8, -7, 7)
    F['a27_8n'] = np.clip(d8 - 0.33 * v['n'], -9, 7)
    lr, l = np.arcsinh(r['dd']), np.arcsinh(v['dd'])
    F['a27_ld'] = np.where(v['dd'] < 0, -6.0, cdens(r['n'], lr, v['n'], l, 0.12, 0.25))
    mr = np.interp(v['n'], *med(r['n'], lr))
    F['a27_dd'] = np.clip(l - mr, -8, 8)
    F['a27_sT'] = np.clip(v['sd'] - v['T'], -6, 6)
    F['a27_qT'] = np.clip(v['q'] - v['T'], -6, 6)
    F['a27_sq'] = np.clip(v['sd'] - v['q'], -5, 8)
    F['a27_T'] = v['T']
    F['a27_r'] = np.clip(v['r'], -4, 4)
    F['a27_rn'] = np.clip(v['r'] * np.exp(0.5 * v['n']), -30, 30)
    F['a27_rq'] = np.clip(np.arcsinh(v['r'] * np.exp(0.5 * v['n'] + v['T'] - v['q'])), -7, 7)
    ar, a = L(np.abs(r['r']) * np.exp(0.5 * r['n']) + 0.05), L(np.abs(v['r']) * np.exp(0.5 * v['n']) + 0.05)
    F['a27_lr'] = cdens(r['q'] - r['T'], ar, v['q'] - v['T'], a, 0.35, 0.3) + 1.3
    F['a27_l'] = lattice(K.f07.values + 5, v['N'])
    F['a27_m4'] = v['N'] % 4
    F['a27_n'] = v['n']
    f = dict(
        yA=lambda u: (u['y'], u['A']),
        yq=lambda u: (u['y'], u['q'] - u['A']),
        yAn=lambda u: (u['y'], u['A'], 0.5 * u['n']),
        sq=lambda u: (u['se'], u['q']),
        sqn=lambda u: (u['sd'], u['q'], 0.5 * u['n']),
        qT=lambda u: (u['q'], u['T']),
        qA=lambda u: (u['q'], u['A']),
        An=lambda u: (u['A'], u['n']),
        vn=lambda u: (u['v'], u['n']),
        vd=lambda u: (u['v'], u['days']),
        sv=lambda u: (u['se'], u['v']),
        rs=lambda u: (np.abs(u['r']), u['sd'] - u['T'] - 0.5 * u['n']),
        d8n=lambda u: (np.arcsinh(u['d8']), u['n']),
        dn=lambda u: (u['dd'], u['n']),
        STq=lambda u: (u['sd'] - u['T'], u['q'] - u['T'], 0.4 * u['n']),
    )
    F.update({'a27_g' + k: ksg(f_(r), f_(v), 8) for k, f_ in f.items()})
    rk = lambda ref, x, y: np.log1p(np.abs(rankd(ref, x, y))) * np.sign(x - y)
    nv = v['v'] - (v['y'] - e)
    F['a27_nv'] = np.clip(nv - v['n'], -4, 4)
    F['a27_rv'] = rk(r['n'], nv, v['n'])
    nd = np.interp(v['days'], *med(r['days'], r['n'], 30))
    F['a27_nd'] = np.clip(nd - v['n'], -3, 3)
    F['a27_vd'] = np.clip(nv - nd, -4, 4)
    F['a27_rd'] = rk(r['n'], nd, v['n'])
    F['a27_rvd'] = rk(r['n'], nv, nd)
    F['a27_k8'] = rk(KR.f02.values, K.f08.values.astype(float), K.f02.values.astype(float))
    F['a27_kq'] = rk(r['q'], np.interp(v['T'], *med(r['T'], r['q'], 80)), v['q'])
    F['a27_ks'] = rk(r['sd'], np.interp(v['q'], *med(r['q'], r['sd'], 80)), v['sd'])
    p = {k: x[ok] for k, x in r.items()}
    U = dict(
        y=score((p['A'], p['n']), er, (v['A'], v['n']), e, (0.5, 0.7), 0.03),
        q=score((p['T'], p['n']), p['q'] - p['T'], (v['T'], v['n']), v['q'] - v['T'], (0.3, 0.7), 0.08),
        sd=score(
            (p['q'] - p['T'], p['n']),
            p['sd'] - p['q'],
            (v['q'] - v['T'], v['n']),
            v['sd'] - v['q'],
            (0.3, 0.7),
            0.1,
        ),
        r=score(
            (p['q'] - p['T'], p['sd'] - p['q']),
            p['r'] * np.exp(0.5 * p['n']),
            (v['q'] - v['T'], v['sd'] - v['q']),
            v['r'] * np.exp(0.5 * v['n']),
            (0.3, 0.5),
            0.08,
        ),
        d=score((p['n'],), p['dd'].astype(float), (v['n'],), v['dd'].astype(float), (0.05,), 0.4),
        m=score((p['n'],), np.arcsinh(p['d8']), (v['n'],), np.arcsinh(v['d8']), (0.35,), 0.2),
    )
    F.update({'a27_u' + k: np.where(z, 0, x) for k, x in U.items()})
    c5 = sum(U[k] ** 2 for k in ('y', 'q', 'sd', 'r', 'd'))
    F['a27_c5'] = np.where(z, 1.5, L(c5 + 0.2))
    F['a27_c6'] = np.where(z, 1.6, L(c5 + U['m'] ** 2 + 0.2))
    F['a27_c4'] = np.where(z, 1.3, L(c5 - U['d'] ** 2 + 0.2))
    F['a27_mu'] = np.where(z, 1.5, np.max([np.abs(x) for x in U.values()], 0))
    F['a27_z'] = z * 1.0
    F['a27_zv'] = np.where(z, np.clip(v['y'], -6, 6), 0)
    ev = (
        F['a27_ls']
        + 1.0 * F['a27_l8']
        + 0.6 * F['a27_ld']
        + F['a27_l']
        + 0.5 * F['a27_gqT']
        + 0.5 * F['a27_gsqn']
        + 0.5 * F['a27_lr']
        + np.where(off > 0.2, -12.0, 0)
    )
    G = {'a27_ev': np.clip(ev, -20, 10)}
    G.update({k: x.values for k, x in first(R, D).items()})
    G.update(F)
    return pd.DataFrame({k: np.asarray(x, float) for k, x in G.items()}).astype(np.float32)


def med(x, y, k=60):
    """running median of y along x"""
    o = np.argsort(x, kind='stable')
    x, y = x[o], y[o]
    k = min(k, max(len(x) // 4, 5))
    c = np.arange(k // 2, len(x) - k // 2, max(k // 6, 1))
    X = np.array([np.median(x[i - k // 2 : i + k // 2]) for i in c])
    Y = np.array([np.median(y[i - k // 2 : i + k // 2]) for i in c])
    return X + np.arange(len(X)) * 1e-9, Y
