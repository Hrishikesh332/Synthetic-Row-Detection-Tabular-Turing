"""T38: f05 = smallest, f04 = a mean, f09 = largest and f12 = total of a hidden list of whole numbers, all four on the same whole-number scale (raw value = whole number, smallest 2); for a list of length one (95 % of the real rows) all four are the same whole number.
Off the whole numbers the copies that mix two rows are caught (real rows 100 %, chance 16 %).  Rows with several entries: f05 <= f09, f12 a multiple of f05, f04 / f05 = n / (n - 1), f09 / f05 in tenths.
f03 is a whole number that belongs to a hidden owner: rows with the same or nearly the same f03 have a similar size of f04, the same f06, f01 (correlation .54 same number, .2 within 10); this links the two column halves of G2.
feats(R, D): shares, levels, neighbour weights are fitted on the reference rows R only."""

import numpy as np, pandas as pd

Z = {
    'f04': (-0.09039065, 6.223636059153e-06),
    'f05': (-0.08850439, 6.277721723687e-06),
    'f09': (-0.09301996, 6.224143109573e-06),
    'f12': (-0.07191946, 3.506619525764e-06),
}
Z3 = (-1.579527, 2.4532571088167406e-05)
FL = -6.0


def whole(X):
    K = {}
    E = {}
    for c, (z, u) in Z.items():
        v = X[c].values.astype(float)
        x = (v - z) / u
        k = np.rint(x)
        tol = (0.62e-6 + np.abs(np.spacing(v.astype(np.float32))).astype(float) * 0.6) / u
        K[c] = k + 2
        E[c] = np.abs(x - k) / tol
    x = (X.f03.values.astype(float) - Z3[0]) / Z3[1]
    K['f03'] = np.rint(x)
    E['f03'] = np.abs(x - K['f03']) / 0.05
    return K, E


def level(R, l, cs, k=8.0):
    m = l.mean()
    T = {}
    r = l - m
    for it in range(3):
        for c in cs:
            x = r + (T[c].reindex(R[c]).values if c in T else 0)
            g = pd.Series(x).groupby(R[c].values)
            T[c] = g.sum() / (g.size() + k)
            r = x - T[c].reindex(R[c]).values
    return lambda D: m + sum(T[c].reindex(D[c]).fillna(0).values for c in cs)


def neigh(kr, er, kq, self_=False, wid=(0, 3, 12), lam=(0.7, 4.0, 5.0)):
    o = np.argsort(kr, kind='stable')
    s = kr[o]
    cs = np.r_[0, np.cumsum(er[o])]
    num, den, pn, pS = [np.zeros(len(kq)) for _ in range(4)]
    for w, la in zip(wid, lam):
        a = np.searchsorted(s, kq - w, 'left')
        b = np.searchsorted(s, kq + w, 'right')
        c = (b - a).astype(float)
        q = cs[b] - cs[a]
        if self_:
            c -= 1
            q = q - er
        num += (q - pS) / la
        den += (c - pn) / la
        pn = c
        pS = q
    return num, den


def catnb(R, D, c, kr, k):
    """log P(category | rows with the same or a close f03) / P(category | f02)"""
    v = np.unique(R[c])
    o = np.zeros(len(D))
    p = np.zeros((len(D), len(v)))
    q = p.copy()
    f2 = R.f02.values
    for j, x in enumerate(v):
        y = (R[c].values == x).astype(float)
        g = pd.Series(y).groupby(f2)
        b = ((g.sum() + 3 * y.mean()) / (g.size() + 3)).reindex(D.f02.values).fillna(y.mean()).values
        n, d = neigh(kr, y, k)
        p[:, j] = (n + 1.0 * b) / (d + 1.0)
        q[:, j] = b
    i = np.searchsorted(v, D[c].values)
    ok = i < len(v)
    i = np.where(ok, i, 0)
    ok &= v[i] == D[c].values
    a = np.arange(len(D))
    return np.where(ok, np.log(np.maximum(p[a, i], 1e-3)) - np.log(np.maximum(q[a, i], 1e-3)), 0.0)


def favour(R, D, v, x, key):
    """a value that is repeated among the reference rows: log P(value | key) / P(value)"""
    n = len(R)
    kr = R[key].astype(int).astype(str).agg('_'.join, axis=1).values
    kd = D[key].astype(int).astype(str).agg('_'.join, axis=1).values
    cv = pd.Series(v).value_counts()
    ck = pd.Series(kr).value_counts()
    j = pd.Series([f'{a:.0f}|{b}' for a, b in zip(v, kr)]).value_counts()
    a = cv.reindex(x).fillna(0).values
    b = ck.reindex(kd).fillna(0).values
    c = j.reindex([f'{p:.0f}|{q}' for p, q in zip(x, kd)]).fillna(0).values
    m = a / n
    return np.where(
        a >= 2, np.log(np.maximum((c + 2 * m) / (b + 2.0), 1e-9)) - np.log(m + 1e-9), 0.0
    ), np.log1p(a)


def feats(R, D):
    KR, ER = whole(R)
    K, E = whole(D)
    g = lambda E: np.column_stack([E[c] <= 1 for c in Z])
    same = (
        lambda K: (np.abs(K['f04'] - K['f05']) < 0.5)
        & (np.abs(K['f09'] - K['f05']) < 0.5)
        & (np.abs(K['f12'] - K['f05']) < 0.5 + (K['f05'] > 1e6) * 3)
    )
    multi = lambda X: X.f06.values
    G, GR = g(E), g(ER)
    s, sR = same(K), same(KR)
    off = (~G).sum(1)
    ch = 0.16
    F = {}
    t = pd.Series((sR & GR.all(1)).astype(float)).groupby(R.f06.values)
    pe = ((t.sum() + 0.9) / (t.size() + 1)).reindex(D.f06.values).fillna(0.9).values
    l = np.where(s & G.all(1), np.log(pe / 0.05), np.log((1 - pe) / 0.95))
    bad = (E['f05'] > 1) * 1 + (E['f12'] > 1) * 1 + (E['f03'] > 1) * 1
    r4, r9, r12 = K['f04'] / K['f05'], K['f09'] / K['f05'], K['f12'] / K['f05']
    n = np.rint(1 / np.maximum(r4 - 1, 1e-4))
    q4 = np.abs(K['f04'] - K['f05'] * (1 + 1 / np.maximum(n, 1)))
    q9 = np.abs(K['f09'] - K['f05'] * np.rint(r9 * 10) / 10)
    q12 = np.abs(K['f12'] - K['f05'] * np.maximum(np.rint(r12), 1))
    rul = np.where(
        s,
        1.0,
        ((q4 < 1.1) * 1.0 + (q9 < 1.1) * 1.0 + (q12 <= 0.5 * np.maximum(np.rint(r12), 1) + 0.6) * 1.0) / 3,
    )
    order = (K['f05'] <= K['f04'] + 0.5) & (K['f05'] <= K['f09'] + 0.5)
    lr, ll = np.log(np.maximum(KR['f05'], 1)), np.log(np.maximum(K['f05'], 1))
    P = level(R, lr, ['f02', 'f08', 'f07'])
    er, e = lr - P(R), ll - P(D)
    s2 = er.var()
    kr, k = KR['f03'], K['f03']
    n0, d0 = neigh(kr, er, kr, True)
    m0 = n0 / (d0 + 1)
    b = np.unique(np.quantile(d0, [0, 0.5, 0.7, 0.8, 0.9, 0.97, 1]))
    c = np.digitize(d0, b[1:-1])
    u = np.unique(c)
    x = np.array([d0[c == j].mean() for j in u])
    y = np.array([((er - m0)[c == j] ** 2).mean() for j in u])
    v = lambda d: np.interp(d, x, y)
    n1, d1 = neigh(kr, er, k)
    mu = n1 / (d1 + 1)
    nb = np.where(k <= 5, 0, 0.5 * np.log(s2 / v(d1)) - 0.5 * (e - mu) ** 2 / v(d1) + 0.5 * e**2 / s2)
    nb = np.clip(nb, FL, 4)
    c6, c1 = [np.where(k <= 5, 0, np.clip(catnb(R, D, c, kr, k), FL, 4)) for c in ('f06', 'f01')]
    f2, cn = favour(R, D, KR['f05'], K['f05'], ['f02'])
    f8, _ = favour(R, D, KR['f05'], K['f05'], ['f02', 'f08'])
    tot = np.clip(l - 4.0 * bad, -12, 6) + nb + c6 + c1 + np.clip(f8, FL, 4)
    F = dict(
        a38_all=np.clip(tot, -15, 15),
        a38_eq=l,
        a38_same=s * 1.0,
        a38_off=off,
        a38_e4=np.minimum(E['f04'], 3),
        a38_e5=np.minimum(E['f05'], 3),
        a38_e9=np.minimum(E['f09'], 3),
        a38_e12=np.minimum(E['f12'], 3),
        a38_e3=np.minimum(E['f03'], 3),
        a38_rule=rul,
        a38_ord=order * 1.0,
        a38_nb=nb,
        a38_nd=np.log1p(d1),
        a38_dv=np.where(d1 > 0, np.abs(e - mu), 1.5),
        a38_c6=c6,
        a38_c1=c1,
        a38_f2=np.clip(f2, FL, 8),
        a38_f8=np.clip(f8, FL, 8),
        a38_cn=cn,
        a38_cross=np.clip(nb + c6 + c1 + np.clip(f8, FL, 4), -12, 12),
    )
    srt = np.sort(KR['f05'])
    rk = lambda v: (np.searchsorted(srt, v - 0.25, 'left') + np.searchsorted(srt, v + 0.25, 'right')) / 2.0
    ra = {c: rk(K[c]) for c in Z}
    pr = [('f04', 'f05'), ('f09', 'f05'), ('f12', 'f05'), ('f04', 'f09'), ('f04', 'f12'), ('f09', 'f12')]
    dd = np.column_stack([np.abs(ra[a] - ra[b]) for a, b in pr])
    eq = np.column_stack([np.abs(K[a] - K[b]) < 0.5 for a, b in pr])
    for j, (a, b) in enumerate(pr):
        F['dn_' + a[1:] + b[1:]] = np.log1p(dd[:, j])
    F['dn_max'] = np.log1p(dd.max(1))
    F['dn_mid'] = np.log1p(np.sort(dd, 1)[:, 2])
    F['dn_eq'] = eq.sum(1) * 1.0
    q = np.sort(np.where(eq, 1e9, dd), 1)[:, 0]
    F['dn_min'] = np.where(q < 1e8, np.log1p(np.minimum(q, 1e8)), -1.0)
    F['dn_sg'] = (
        np.sign(ra['f04'] - ra['f05'])
        + np.sign(ra['f09'] - ra['f05']) * 3
        + np.sign(ra['f12'] - ra['f05']) * 9
    )
    v = np.log(
        np.column_stack(
            [
                np.maximum((D[c].values.astype(float) - Z[c][0]) / Z[c][1] + 2, 0.5)
                for c in ('f05', 'f04', 'f09', 'f12')
            ]
        )
    )
    F['dl_4'], F['dl_9'], F['dl_12'] = [np.clip(v[:, j] - v[:, 0], -4, 4) for j in (1, 2, 3)]
    F['dl_sd'] = np.minimum(v.std(1), 4)
    return pd.DataFrame(F).astype(np.float32)
