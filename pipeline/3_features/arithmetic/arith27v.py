"""T27, second version: all columns of arith27.py and new ones that compare a row with its possible partner rows in the related tables T30 and T04.
Found on the competition files: T27.f02, T30.f02 and T04.f11 are the same quantity (middle amount, equal codes far above chance), and so are the categories, the count, the speeds and the durations: rows of the three tables describe the same hidden groups, with event lists that overlap but are not identical.
Evidence = log of p(row | rows of the partner table) / p(row): a mixture of 'no partner' and kernels around the possible partners (two kinds, close and loose, for T30; one for T04).  All parameters (shares, noise, level table, coefficients, weight of the unlabelled rows) by EM on the reference rows R only.
Partner rows: the released real rows of T30 / T04 (weight 1) and their test rows WITHOUT any label or posterior: one common weight per table, fitted on R.  A27_TEST=0 leaves the test rows out.
Columns: a27_pp old evidence plus partner evidence, a27_pt partner evidence of both tables, a27_p3_* / a27_p4_* partner table T30 / T04: all, and with only some of the columns (a amount, n count, y speed, q durations, ny, c categories) or without one of them (no_*), then the columns of arith27.py"""

import os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, arith27 as A7, arith30 as A3, arith04 as A4
from common_i import load

L = np.log


def rows(t):
    """released real rows and test rows (unlabelled) of a partner table; g = 1 for test rows"""
    tr, te, F, num, cat = load(t)
    X = tr[tr.label == 'real'][F]
    g = np.zeros(len(X), int)
    if os.environ.get('A27_TEST', '1') == '1':
        X = pd.concat([X, te[F]], ignore_index=True)
        g = np.r_[g, np.ones(len(te), int)]
    return X.reset_index(drop=True), g


def stats(K, starts=5, it=30, big=4000.0):
    n = np.maximum((np.asarray(K['f10']) + 4).astype(int), 4)
    O = np.column_stack([np.asarray(K[c], float) for c in A3.CC])
    N = len(n)
    o = {k: np.full(N, np.nan) for k in ('c', 'me', 'q1', 'q2', 'q3', 'sdT')}
    for v in np.unique(n):
        i = np.where(n == v)[0]
        a, b, Y, A, e, u = A3.fit(O[i], int(v), starts=starts, it=it, big=big)
        m = Y.shape[1] - 3
        w = np.r_[1, 1, np.full(m, (v - 3) / m), 1.0]
        T = A[:, None] / np.maximum(Y, 1e-3)
        o['c'][i] = a
        o['me'][i] = (w * Y).sum(1) / v
        cw = np.cumsum(w) - w / 2
        mu = (w * T).sum(1) / v
        o['sdT'][i] = np.sqrt((w * (T - mu[:, None]) ** 2).sum(1) / (v - 1))
        for nm, p in (('q1', 0.25), ('q2', 0.5), ('q3', 0.75)):
            t = p * (v - 1) + 0.5
            o[nm][i] = [np.interp(t, cw, r) for r in T]
    return o


def s30():
    X, g = rows('T30')
    K, _ = A3.codes(X)
    n3, A_, y1, y2, yn, sdy, k4, M, S, P, r3, b3, g3, w3, cv3, T1, T2, Tn = A3.derive(K)
    a = K.f02.values.astype(int)
    A = 60 * (a + 0.455)
    l = lambda v: L(np.maximum(v, 1e-3))
    o = stats(K)
    f = lambda v: np.nan_to_num(L(np.maximum(v, 1e-3)), nan=0.0)
    C = dict(
        ym=l(A / M),
        yP=l(A / P),
        y1=l(y1),
        y2=l(y2),
        yn=l(yn),
        sdy=l(sdy),
        SM=l(S / M),
        PM=l(P / M),
        t=(X.f08.values == 'L753') * 1.0,
        me=f(o['me']),
        iq=f(np.maximum(o['q3'] - o['q1'], 0.05) / o['q2']),
        q2=L(a + 0.455) - f(o['q2']),
        sdT=f(o['sdT'] / o['q2']),
    )
    return dict(
        a=a,
        g=g,
        w=(a > 0) * 1.0,
        n=L(n3),
        C=C,
        c=X.f13.values,
        b=(X.f17.values == 'L957') * 1,
        use=dict(
            y=['me', 'iq', 'q2', 'yP', 'y1', 'y2', 't'],
            q=['iq', 'me', 'q2', 'PM', 'SM', 'sdy', 'yP'],
            sd=['yn', 'SM', 'ym', 'PM', 'sdy', 'sdT', 'iq'],
        ),
    )


def s04():
    X, g = rows('T04')
    k = {c: np.rint((X[c].values.astype(float) - z) / u) + o for c, (z, u, o) in A4.C.items()}
    sd, se = np.maximum(k['f01'], 1), np.maximum(k['f12'], 1)
    n = np.clip((sd * 10 / se) ** 2, 2, 3000)
    a = k['f11'].astype(int)
    l = lambda v: L(np.maximum(v, 1e-3))
    A = L(np.maximum(a, 0) + 0.455)
    C = dict(
        ym=l(np.maximum(k['f07'], 1) / n),
        x0=l(k['f25'] + 20),
        x10=l(k['f13'] + 20),
        x25=l(k['f05'] + 20),
        iq=l(k['f22'] + 10),
        sx=l(sd),
        x2=l(k['f17']),
        T10=l(k['f18']),
        K=l(k['f08']),
        g1=l(k['f23']),
    )
    C['Tmax'] = A - C['x0']
    C['qr'] = l(k['f04']) - C['T10']
    return dict(
        a=a,
        g=g,
        w=(a > 0) * 1.0,
        n=L(n),
        C=C,
        c=X.f20.values,
        b=(X.f03.values == 'L407') * 1,
        use=dict(
            y=['ym', 'sx', 'K', 'g1', 'x0', 'x25'],
            q=['iq', 'qr', 'K', 'x10', 'x2', 'sx'],
            sd=['Tmax', 'x25', 'x10', 'iq', 'K'],
        ),
    )


TG = ('y', 'q', 'sd')


def t27(D):
    K = A7.codes(D)[0]
    v = A7.derive(K)
    return dict(
        a=np.maximum(K.f02.values, 0).astype(int),
        n=v['n'],
        y=v['y'],
        q=v['q'],
        sd=v['sd'],
        c=np.asarray(D['f05']),
        b=np.asarray(D['f10']),
    )


def norm(d, s):
    return np.exp(-0.5 * (d / s) ** 2) / s / 2.5066


base = lambda a, n: np.column_stack([np.ones(len(a)), L(a + 5.0), L(a + 5.0) ** 2, n, n * n])
PRE = dict(y=(), q=('y',), sd=('y', 'q'))


def het(e, w, n, s0, floor):
    """noise variance a + b / count from weighted squared deviations (robust)"""
    t = w / (1 + (e / (2.5 * s0)) ** 2)
    X = np.column_stack([np.ones(len(e)), np.exp(-n) * 20])
    z = e * e * 1.25
    m = t.sum()
    g = (t * z).sum() / max(m, 1e-9)
    A = (X * (t / s0**4)[:, None]).T @ X + 1e-9 * np.eye(2)
    A[0, 0] += 3 / g**2
    A[1, 1] += 3 / g**2
    b = np.linalg.solve(A, (X * (t / s0**4)[:, None]).T @ z + np.array([3 * g * 0.6, 3 * g * 0.6]) / g**2)
    return np.maximum(b, floor**2 * np.array([1.0, 0.02]))


sof = lambda v, n: np.sqrt(v[0] + v[1] * 20 * np.exp(-n))


class Dens:
    """smooth densities of the T27 rows: p(A), p(n | A) and the chain p(z | A, n, earlier ones); scatter depends on the count"""

    def X(s, x, z):
        return np.column_stack([base(np.maximum(x['a'], 1), x['n'])] + [x[p] for p in PRE[z]])

    def __init__(s, x, tg):
        ok = x['a'] > 0
        x = {k: v[ok] for k, v in x.items()}
        s.a, s.n = x['a'].astype(float), x['n']
        s.m = {}
        for z in tg:
            b, sc = A7.robust(s.X(x, z), x[z])
            e = x[z] - s.X(x, z) @ b
            v = np.array([sc**2 * 0.7, sc**2 * 0.3])
            for _ in range(6):
                v = het(e, np.ones(len(e)), x['n'], sof(v, x['n']), 0.3 * sc)
            s.m[z] = (b, v, e / sof(v, x['n']), sc)

    def an(s, x):
        a = x['a'].astype(float)
        o = np.zeros(len(a))
        for i in range(0, len(a), 2000):
            u = slice(i, i + 2000)
            h = np.clip(a[u, None] * 0.1, 8, 30)
            o[u] = (norm(a[u, None] - s.a[None], h) * norm(x['n'][u, None] - s.n[None], 0.4)).mean(1)
        return o

    def __call__(s, x):
        a = x['a'].astype(float)
        m = len(a)
        N = len(s.a)
        o = dict(a=np.zeros(m), n=np.zeros(m))
        E = {}
        for z, (b, v, er, sc) in s.m.items():
            E[z] = np.clip(x[z] - s.X(x, z) @ b, -9, 9)
            t = sof(v, x['n'])
            u = E[z] / t
            o[z] = (
                np.concatenate(
                    [norm(u[i : i + 3000, None] - er[None], 0.35).mean(1) for i in range(0, m, 3000)]
                )
                * 0.97
                + 0.03 * 0.12 / (1 + (u / 4) ** 2)
            ) / t
        for i in range(0, m, 2000):
            u = slice(i, i + 2000)
            d = a[u, None] - s.a[None]
            h = np.clip(a[u, None] * 0.1, 8, 30)
            o['a'][u] = (norm(d, h).sum(1) + 0.3 / 500) / (N + 0.3)
            w = np.exp(-0.5 * (d / 45) ** 2) + 1e-4
            o['n'][u] = (w * norm(x['n'][u, None] - s.n[None], 0.3)).sum(1) / w.sum(1) * 0.97 + 0.03 * 0.2
        return o, E


def pairs(x, r, W=2):
    o = np.argsort(r['a'], kind='stable')
    ra = r['a'][o]
    lo, hi = np.searchsorted(ra, x['a'] - W, 'left'), np.searchsorted(ra, x['a'] + W, 'right')
    lo = np.where(x['a'] > 0, lo, 0)
    hi = np.where(x['a'] > 0, hi, 0)
    c = np.maximum(hi - lo, 0)
    i = np.repeat(np.arange(len(c)), c)
    j = o[np.repeat(lo, c) + np.arange(c.sum()) - np.repeat(np.cumsum(c) - c, c)]
    u = r['w'][j] > 0
    return i[u], j[u]


def wls(X, y, w, s, ridge, b0):
    b = b0.copy()
    for _ in range(2):
        e = y - X @ b
        W = X * (w / (1 + (e / (2.5 * s)) ** 2) / s**2)[:, None]
        b = np.linalg.solve(W.T @ X + np.diag(ridge), W.T @ y + ridge * b0)
    return b


class Twin2:
    def __init__(s, r, x, it=30, nc=2):
        s.r = r
        s.tg = list(TG)
        s.wt = 0.8
        s.N = r['w'].sum()
        s.D = Dens(x, s.tg)
        P = s.D(x)
        ok = x['a'] > 0
        i, j = pairs(x, r)
        d = x['a'][i] - r['a'][j]
        u = r['w'] > 0
        B = base(np.maximum(r['a'], 1), r['n'])
        Z = {}
        for c, t in r['C'].items():
            t = np.asarray(t, float)
            e = (
                t - B @ A7.robust(B[u], t[u])[0]
                if len(np.unique(t)) > 5
                else t - np.average(t, weights=r['w'])
            )
            sc = 1.48 * np.median(np.abs(e[u] - np.median(e[u]))) + 1e-6 if len(np.unique(t)) > 5 else 0.5
            Z[c] = np.clip(e / sc, -6, 6)
        s.G = {z: np.column_stack([np.ones(len(u))] + [Z[c] for c in r['use'][z]]) for z in s.tg}
        s.lv, s.l5, s.l10, s.lb = np.unique(r['c']), np.unique(x['c']), np.unique(x['b']), np.unique(r['b'])
        c5 = np.array([(x['c'][ok] == l).sum() for l in s.l5]) + 1.0
        s.p5 = c5 / c5.sum()
        q = np.array([(x['b'][ok] == l).sum() for l in s.l10]) + 1.0
        s.q10 = q / q.sum()
        s.w0 = r['w'] * np.where(r['g'] > 0, s.wt, 1.0)
        s.nb = np.array([-1, L(12.5), L(25.5), L(60.5), 99])
        k = s.kb(x)
        nx = x['n'][i]
        s.M = []
        for h in range(nc):
            f = (0.35 if h == 0 else 1.0) if nc > 1 else 0.8
            s.M.append(
                dict(
                    w=s.w0.copy(),
                    pk=np.full(4, 0.6 / nc),
                    pd=np.array([0.02, 0.08, 0.8, 0.08, 0.02]),
                    T=np.tile(s.p5, (len(s.lv), 1)),
                    U=np.tile(s.q10, (len(s.lb), 1)),
                    bn=np.array([0.1, 0.95]),
                    vn=np.array([0.02, 0.06]) * (f if nc == 1 else [0.5, 4.0][h]),
                    g={z: np.zeros(s.G[z].shape[1]) for z in s.tg},
                    v={z: s.D.m[z][1] * f for z in s.tg},
                )
            )
        for t in range(it):
            if t % 5 == 0:
                s.share(j, S0 if t else None)
                [s.tilt(m) for m in s.M]
            Q = [s.eps(m, x, i, j, P)['all'] for m in s.M]
            tot = np.zeros(len(ok))
            [np.add.at(tot, i, e) for e in Q]
            den = (1 - sum(m['pk'] for m in s.M)[k] + tot)[i]
            S0 = np.zeros(len(s.r['a']))
            for h, (m, e) in enumerate(zip(s.M, Q)):
                g = e / den
                np.add.at(S0, j, g)
                m0 = (g.sum() + 1) / (ok.sum() + 2)
                m['pk'] = np.array(
                    [(g[k[i] == b].sum() + 10 * m0) / ((ok & (k == b)).sum() + 10) for b in range(4)]
                ).clip(0.01, 0.97 / nc if nc > 1 and h else 0.9)
                c = np.array([g[d == v].sum() for v in range(-2, 3)]) + 0.5
                c = (c + c[::-1]) / 2
                m['pd'] = c / c.sum()
                X = np.column_stack([np.ones(len(i)), r['n'][j]])
                sn = sof(m['vn'], nx)
                m['bn'] = wls(X, nx, g, sn, np.array([1.0, 300.0]), np.array([0, 0.95]))
                m['vn'] = het(nx - X @ m['bn'], g, nx, sn, 0.04)
                if t > 2:
                    for z in s.tg:
                        G = s.G[z][j]
                        sz = sof(m['v'][z], nx)
                        m['g'][z] = wls(
                            G,
                            P[1][z][i],
                            g,
                            sz,
                            np.r_[0.01, np.full(G.shape[1] - 1, 20.0)],
                            np.zeros(G.shape[1]),
                        )
                        m['v'][z] = het(P[1][z][i] - G @ m['g'][z], g, nx, sz, 0.15 * s.D.m[z][3])
                c5, cr = s.ix(s.l5, x['c']), s.ix(s.lv, r['c'])
                C = np.zeros(m['T'].shape)
                u = c5[i] >= 0
                np.add.at(C, (cr[j][u], c5[i][u]), g[u])
                C += (3 if h == 0 else 8) * s.p5
                m['T'] = C / C.sum(1, keepdims=True)
                b5, br = s.ix(s.l10, x['b']), s.ix(s.lb, r['b'])
                C = np.zeros(m['U'].shape)
                u = b5[i] >= 0
                np.add.at(C, (br[j][u], b5[i][u]), g[u])
                C += 3 * s.q10
                m['U'] = C / C.sum(1, keepdims=True)
            a = sum(m['pk'] for m in s.M)
            f = np.minimum(1, 0.97 / a)
            [m.update(pk=m['pk'] * f) for m in s.M]

    def share(s, j, S0):
        """weight of the unlabelled rows of the partner table: how often a reference row has its partner among them, against the released rows"""
        if S0 is None or not s.r['g'].any():
            return
        t = np.mean([m['w'] / np.maximum(s.w0, 1e-9) for m in s.M], 0) * (s.w0 > 0)
        a, b = [S0[s.r['g'] == q].sum() for q in (0, 1)]
        A, B = [t[s.r['g'] == q].sum() for q in (0, 1)]
        r = max(a, 1.0) / max(A, 1.0)
        s.wt = float(np.clip((b + 16 * r) / (B + 20) / r, 0.3, 1.0))
        s.w0 = s.r['w'] * np.where(s.r['g'] > 0, s.wt, 1.0)
        s.N = s.w0.sum()

    def tilt(s, m):
        """how likely a source row of this amount and count has a T27 row at all"""
        r = s.r
        q = m['bn'][0] + m['bn'][1] * r['n']
        a = r['a'].astype(float)
        own = s.D.an(dict(a=r['a'], n=q))
        g = np.zeros(len(a))
        W = s.w0
        for t in range(0, len(a), 1000):
            z = slice(t, t + 1000)
            h = np.clip(a[z, None] * 0.1, 8, 30)
            g[z] = (norm(a[z, None] - a[None], h) * norm(q[z, None] - q[None], 0.4) * W[None]).sum(
                1
            ) / W.sum()
        t = np.clip(own / np.maximum(g, 1e-12), 0.02, 50)
        w = np.where(W > 0, W * t, 0)
        m['w'] = w * W.sum() / w.sum()

    def ix(s, lv, c):
        m = {l: q for q, l in enumerate(lv)}
        return np.array([m.get(l, -1) for l in c])

    def kb(s, x):
        return np.clip(np.digitize(x['n'], s.nb) - 1, 0, 3)

    def eps(s, m, x, i, j, P, parts=False):
        r = s.r
        o, E = P
        nx = x['n'][i]
        d = x['a'][i] - r['a'][j]
        ea = m['pk'][s.kb(x)[i]] * m['w'][j] * m['pd'][np.clip(d + 2, 0, 4)] / s.N / o['a'][i]
        k2 = lambda e, h: 0.87 * norm(e, h) + 0.13 * norm(e, 3 * h)
        en = k2(nx - m['bn'][0] - m['bn'][1] * r['n'][j], sof(m['vn'], nx)) / o['n'][i]
        ez = {z: k2(E[z][i] - s.G[z][j] @ m['g'][z], sof(m['v'][z], nx)) / o[z][i] for z in s.tg}
        c5, cr = s.ix(s.l5, x['c'])[i], s.ix(s.lv, r['c'])[j]
        ec = np.where(c5 >= 0, m['T'][cr, c5] / s.p5[c5], 1.0)
        b5, br = s.ix(s.l10, x['b'])[i], s.ix(s.lb, r['b'])[j]
        eb = np.where(b5 >= 0, m['U'][br, b5] / s.q10[b5], 1.0)
        al = ea * en * ec * eb
        for z in s.tg:
            al = al * ez[z]
        if not parts:
            return dict(all=al)
        one = np.ones(len(i))
        Q = {**{z: ez[z] for z in s.tg}, 'n': en, 'c': ec * eb}
        pr = lambda ks: ea * np.prod([Q.get(k, one) for k in ks], 0)
        O = dict(
            a=ea,
            n=pr('n'),
            y=pr('y'),
            q=pr(['q', 'sd']),
            ny=pr(['n', 'y']),
            c=pr('c'),
            all=al,
            tight=al * (m is s.M[0]),
        )
        O.update({'no_' + z: pr([k for k in Q if k != z]) for z in Q})
        return O

    def lr(s, x):
        i, j = pairs(x, s.r)
        P = s.D(x)
        k = s.kb(x)
        o = {}
        pt = sum(m['pk'] for m in s.M)[k]
        for m in s.M:
            for nm, e in s.eps(m, x, i, j, P, True).items():
                t = np.zeros(len(k))
                np.add.at(t, i, e)
                o[nm] = o.get(nm, 0) + t
        return {nm: np.where(x['a'] > 0, L(1 - pt + t), 0) for nm, t in o.items()}


_S = {}


def src(t):
    k = (t, os.environ.get('A27_TEST', '1'))
    if k not in _S:
        _S[k] = dict(T30=s30, T04=s04)[t]()
    return _S[k]


def feats(R, D):
    F = A7.feats(R, D)
    x, xr = t27(D), t27(R)
    G = {}
    tot = 0
    for t, p in (('T30', 'p3'), ('T04', 'p4')):
        o = Twin2(src(t), xr, nc=2 if t == 'T30' else 1).lr(x)
        tot = tot + o['all']
        G.update({f'a27_{p}_{k}': v for k, v in o.items()})
    H = {'a27_pp': np.clip(F['a27_ev'].values + 2 * tot, -30, 20), 'a27_pt': tot}
    H.update({k: F[k].values for k in F.columns})
    H.update(G)
    return pd.DataFrame(
        {k: np.clip(np.nan_to_num(np.asarray(v, float)), -30, 30) for k, v in H.items()}
    ).astype(np.float32)
