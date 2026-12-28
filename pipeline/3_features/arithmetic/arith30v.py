"""T30, second version: all columns of arith30.py and new ones that compare a row with its possible partner rows in the related tables T04 and T27 (same method as arith27v.py).
Found on the competition files: T30.f02, T04.f11 and T27.f02 are the same quantity (amount), and the rows of the three tables describe the same hidden groups.  The event list of a T30 row is mostly a part (about half) of the list of a T04 row: in certain pairs the largest speed (T30.f15 = T04.f16), the second largest (f12 = f17) and the smallest one (f15 - f07 = f25) are often EXACTLY the same event.
Evidence = log of p(row | rows of the partner table) / p(row): a mixture of 'no partner' and two kinds of kernels around the possible partners.  Chain of the columns: amount, count, mean speed, 10 % quantile and SD of the durations, SD of the speeds, largest, second largest, smallest speed, SD of the gaps; for the three extremes a share of exact agreement.
All parameters (shares, noise, level tables, coefficients, shape of the count kernel, weight of the unlabelled rows) by EM on the reference rows R only.  Rows of T30 itself are never partners.
Partner rows: released real rows (weight 1) and test rows WITHOUT any label or posterior: one common weight per table, fitted on R.  A30_TEST=0 leaves the test rows out.  T04 rows for which no count n satisfies T04's own arithmetic (arith04.nfit) cannot be compared and are skipped.
Columns: a30_pp old evidence plus partner evidence, the columns of arith30.py, a30_ps partner evidence of both tables, a30_p4_* / a30_p7_* partner table T04 / T27: all, with only some columns (a amount, n count, ny, c categories, x extremes, T durations, sp speeds) or without one of them (no_*)"""

import sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, arith27 as A7, arith30 as A3, arith04 as A4
from arith27v import norm, base, het, sof, wls, pairs
from common_i import load

L = np.log
l = lambda v: L(np.maximum(v, 1e-3))
TG = ('y', 'P', 'S', 'sdy', 'y1', 'y2', 'yn', 'g')
RAW = dict(y1=(0.0, 0.19), y2=(0.0, 0.0), yn=(3.0, 0.0))


def rows(t):
    """released real rows and test rows (unlabelled) of a partner table; g = 1 for test rows"""
    tr, te, F, num, cat = load(t)
    X = tr[tr.label == 'real'][F]
    g = np.zeros(len(X), int)
    if os.environ.get('A30_TEST', '1') == '1':
        X = pd.concat([X, te[F]], ignore_index=True)
        g = np.r_[g, np.ones(len(te), int)]
    return X.reset_index(drop=True), g


def t30(D):
    K, _ = A3.codes(D)
    n, A, y1, y2, yn, sd, k4, M, S, P, r, b, g, w, cv, T1, T2, Tn = A3.derive(K)
    m = A / M
    return dict(
        a=np.maximum(K.f02.values, 0).astype(int),
        n=L(n),
        y=l(m),
        P=l(P / M),
        S=l(S / M),
        sdy=l(sd / m),
        y1=L(y1),
        y2=L(y2),
        yn=L(yn + 3),
        g=l(g + 0.05),
        c=np.asarray(D['f13']),
        b=np.asarray(D['f17']),
        t=np.asarray(D['f08']),
    )


def s27():
    X, g = rows('T27')
    K = A7.codes(X)[0]
    v = A7.derive(K)
    a = np.maximum(K.f02.values, 0).astype(int)
    return dict(
        a=a,
        g=g,
        w=(a > 0) * 1.0,
        n=v['n'],
        C=dict(y=v['y'], q=v['q'], sd=v['sd'], dd=np.arcsinh(v['dd']), r=np.abs(v['r'])),
        cat=dict(c=X.f05.values, b=X.f10.values, t=X.f10.values),
        use=dict(
            y=['y', 'q'],
            P=['y', 'q', 'sd'],
            S=['sd', 'q', 'y'],
            sdy=['q', 'sd', 'y', 'r'],
            y1=['y', 'q', 'sd'],
            y2=['y', 'q'],
            yn=['sd', 'q', 'y'],
            g=['dd'],
        ),
        at={},
        n0=((0.0, 1.0, 0.02), (0.0, 0.95, 0.2)),
    )


def s04():
    X, g = rows('T04')
    k = {c: np.rint((X[c].values.astype(float) - z) / u) + o for c, (z, u, o) in A4.C.items()}
    sd, se = np.maximum(k['f01'], 1), np.maximum(k['f12'], 1)
    n = np.clip((sd * 10 / se) ** 2, 2, 3000)
    nx = A4.nfit(A4.values(X))
    w = (nx > 0) * 1.0
    n = np.where(nx > 0, nx, n)
    a = k['f11'].astype(int)
    C = dict(
        ym=l(np.maximum(k['f07'], 1) / n),
        x0=l(k['f25'] + 30),
        x10=l(k['f13'] + 20),
        x25=l(k['f05'] + 20),
        iq=l(k['f22'] + 10),
        sx=l(sd),
        x1=l(k['f16']),
        x2=l(k['f17']),
        T10=l(k['f18']),
        qT=l(k['f04']),
        sk=np.arcsinh(k['f15'] / 50),
        K=l(k['f08']),
        g1=l(k['f23']),
        g2=l(k['f06']),
    )
    return dict(
        a=a,
        g=g,
        w=w * (a > 0),
        n=L(n),
        C=C,
        cat=dict(c=X.f20.values, b=X.f03.values, t=X.f02.values),
        use=dict(
            y=['ym', 'T10', 'x25', 'x10', 'iq'],
            P=['T10', 'x2', 'x1', 'ym', 'iq'],
            S=['x0', 'sk', 'qT', 'x10', 'ym'],
            sdy=['sx', 'iq', 'x0', 'x10'],
            y1=['x1', 'x2', 'sx'],
            y2=['x2', 'x1', 'sx'],
            yn=['x0', 'x10', 'sx'],
            g=['g1', 'g2', 'K'],
        ),
        at=dict(y1=[k['f16'], k['f17']], y2=[k['f17']], yn=[k['f25'] / 10]),
        n0=((L(0.55), 1.0, 0.03), (0.0, 0.95, 0.3)),
    )


class Dens:
    """smooth densities of the target rows: p(A), p(n | A) and the chain p(z | A, n, earlier ones); scatter depends on the count"""

    def X(s, x, k):
        return np.column_stack(
            [base(np.maximum(x['a'], 1), x['n'])]
            + [x[p] for p in s.tg[:k]]
            + ([x[s.tg[k - 1]] ** 2] if k else [])
        )

    def __init__(s, x, tg):
        ok = x['a'] > 0
        x = {k: v[ok] for k, v in x.items()}
        s.a, s.n = x['a'].astype(float), x['n']
        s.m = {}
        s.tg = tg
        for k, z in enumerate(tg):
            b, sc = A7.robust(s.X(x, k), x[z])
            e = x[z] - s.X(x, k) @ b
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
        for k, z in enumerate(s.tg):
            b, v, er, sc = s.m[z]
            E[z] = np.clip(x[z] - s.X(x, k) @ b, -9, 9)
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


class Twin:
    def __init__(s, r, x, it=20, tg=TG, nc=2, cats=('c', 'b', 't'), own=True):
        s.r = r
        s.tg = list(tg)
        s.own = own
        s.D = Dens(x, s.tg)
        P = s.D(x)
        ok = x['a'] > 0
        i, j = pairs(x, r)
        u = r['w'] > 0
        B = base(np.maximum(r['a'], 1), r['n'])
        Z = {}
        s.wt = 0.8
        s.cats = cats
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
        s.sc = {z: s.D.m[z][3] for z in s.tg}
        s.ng = {z: s.G[z].shape[1] + (k if own else 0) for k, z in enumerate(s.tg)}
        s.lv = {c: np.unique(r['cat'][c]) for c in cats}
        s.lx = {c: np.unique(x[c]) for c in cats}
        s.p = {}
        for c in cats:
            q = np.array([(x[c][ok] == v).sum() for v in s.lx[c]]) + 1.0
            s.p[c] = q / q.sum()
        s.w0 = r['w'] * np.where(r['g'] > 0, s.wt, 1.0)
        s.N = s.w0.sum()
        s.nb = np.array([-1, L(12.5), L(25.5), L(60.5), 99])
        k = s.kb(x)
        nx = x['n'][i]
        d = x['a'][i] - r['a'][j]
        s.M = []
        for h in range(nc):
            f = (0.35 if h == 0 else 1.0) if nc > 1 else 0.8
            s.M.append(
                dict(
                    w=s.w0.copy(),
                    pk=np.full(4, 0.6 / nc),
                    pd=np.array([0.05, 0.1, 0.7, 0.1, 0.05]),
                    T={c: np.tile(s.p[c], (len(s.lv[c]), 1)) for c in cats},
                    bn=np.array(r['n0'][h][:2]),
                    vn=np.array([0.4, 0.6]) * r['n0'][h][2] * (1 if h else 1.5),
                    g={z: np.zeros(s.ng[z]) for z in s.tg},
                    v={z: s.D.m[z][1] * f for z in s.tg},
                    nk=None,
                    at={
                        z: np.full((3, len(a)), 0.3 / len(a) if h == 0 else 0.02)
                        for z, a in r['at'].items()
                        if z in s.tg
                    },
                )
            )
        for t in range(it):
            if t % 5 == 0:
                s.share(S0 if t else None)
                [s.tilt(m) for m in s.M]
            if t in (6, 12):
                Q = [s.eps(m, x, i, j, P)['all'] for m in s.M]
                tot = np.zeros(len(ok))
                [np.add.at(tot, i, q) for q in Q]
                den = (1 - sum(m['pk'] for m in s.M)[k] + tot)[i]
                z = sum(Q) / den > (1e-6 if t == 6 else 1e-5)
                i, j, d, nx = i[z], j[z], d[z], nx[z]
            Q = [s.eps(m, x, i, j, P, keep=True) for m in s.M]
            tot = np.zeros(len(ok))
            [np.add.at(tot, i, q['all']) for q in Q]
            den = (1 - sum(m['pk'] for m in s.M)[k] + tot)[i]
            S0 = np.zeros(len(u))
            for h, (m, q) in enumerate(zip(s.M, Q)):
                g = q['all'] / den
                np.add.at(S0, j, g)
                m0 = (g.sum() + 1) / (ok.sum() + 2)
                m['pk'] = np.array(
                    [(g[k[i] == b].sum() + 10 * m0) / ((ok & (k == b)).sum() + 10) for b in range(4)]
                ).clip(0.01, 0.97 / nc if nc > 1 and h else 0.9)
                c = np.array([g[d == v].sum() for v in range(-2, 3)]) + 0.5
                m['pd'] = c / c.sum()
                X = np.column_stack([np.ones(len(i)), r['n'][j]])
                sn = sof(m['vn'], nx)
                b0 = np.array(r['n0'][h][:2])
                m['bn'] = wls(X, nx, g, sn, np.array([1.0, 300.0]), b0)
                m['vn'] = het(nx - X @ m['bn'], g, nx, sn, 0.04)
                for z, (rk, st) in q['at'].items():
                    for a in range(3):
                        e = st == a
                        m['at'][z][a] = (
                            (g[e, None] * rk[e]).sum(0) + 0.5 * np.array([0.2] + [0.05] * (rk.shape[1] - 1))
                        ) / (g[e].sum() + 1.0)
                if t > 4:
                    s.nk(m, r['n'][j], nx - X @ m['bn'], g)
                if t > 2:
                    for z in s.tg:
                        G = s.dm(z, i, j, P)
                        sz = sof(m['v'][z], nx)
                        gg = g * (1 - q['at'][z][0].sum(1)) if z in q['at'] else g
                        m['g'][z] = wls(
                            G,
                            P[1][z][i],
                            gg,
                            sz,
                            np.r_[0.01, np.full(G.shape[1] - 1, 20.0)],
                            np.zeros(G.shape[1]),
                        )
                        m['v'][z] = het(P[1][z][i] - G @ m['g'][z], gg, nx, sz, 0.1 * s.sc[z])
                for ct in cats:
                    cx, cr = s.ix(s.lx[ct], x[ct]), s.ix(s.lv[ct], r['cat'][ct])
                    C = np.zeros(m['T'][ct].shape)
                    u_ = cx[i] >= 0
                    np.add.at(C, (cr[j][u_], cx[i][u_]), g[u_])
                    C += (3 if h == 0 else 8) * s.p[ct]
                    m['T'][ct] = C / C.sum(1, keepdims=True)
            a = sum(m['pk'] for m in s.M)
            f = np.minimum(1, 0.97 / a)
            [m.update(pk=m['pk'] * f) for m in s.M]

    def dm(s, z, i, j, P):
        """regressors of a pair: deviations of the partner's columns and the row's own earlier residuals"""
        k = s.tg.index(z)
        G = s.G[z][j]
        return (
            np.column_stack([G] + [np.clip(P[1][q][i] / s.sc[q], -5, 5) for q in s.tg[:k]])
            if s.own and k
            else G
        )

    GR = np.arange(-3, 3.001, 0.04)

    def nk(s, m, n4, u, g):
        """weighted histogram of the count differences in three size classes, smoothed, with the normal kernel as prior"""
        T = []
        for a, (lo, hi, h) in enumerate(((-9, L(20.5), 0.11), (L(20.5), L(60.5), 0.08), (L(60.5), 99, 0.06))):
            e = (n4 > lo) & (n4 <= hi)
            H = np.bincount(np.clip(np.rint((u[e] + 3) / 0.04).astype(int), 0, 150), g[e], 151)
            q = np.exp(-0.5 * (np.arange(-12, 13) * 0.04 / h) ** 2)
            q /= q.sum()
            H = np.convolve(H, q, 'same') / 0.04
            sg = np.sqrt(np.average(np.clip(u[e], -1, 1) ** 2, weights=g[e] + 1e-9)) if e.any() else 0.3
            pr = 0.87 * norm(s.GR, sg) + 0.13 * norm(s.GR, 3 * sg)
            W = g[e].sum()
            T.append((H + 12 * pr) / (W + 12))
        m['nk'] = np.array(T)

    def kn(s, m, u, n4, sn, k2):
        if m['nk'] is None:
            return k2(u, sn)
        c = (n4 > L(20.5)) * 1 + (n4 > L(60.5)) * 1
        q = np.clip((u + 3) / 0.04, 0, 149.999)
        a = q.astype(int)
        f = q - a
        return m['nk'][c, a] * (1 - f) + m['nk'][c, a + 1] * f

    def share(s, S0):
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
        m = {v: q for q, v in enumerate(lv)}
        return np.array([m.get(v, -1) for v in c])

    def kb(s, x):
        return np.clip(np.digitize(x['n'], s.nb) - 1, 0, 3)

    def eps(s, m, x, i, j, P, parts=False, keep=False):
        r = s.r
        o, E = P
        nx = x['n'][i]
        d = x['a'][i] - r['a'][j]
        ea = m['pk'][s.kb(x)[i]] * m['w'][j] * m['pd'][np.clip(d + 2, 0, 4)] / s.N / o['a'][i]
        k2 = lambda e, h: 0.87 * norm(e, h) + 0.13 * norm(e, 3 * h)
        en = s.kn(m, nx - m['bn'][0] - m['bn'][1] * r['n'][j], r['n'][j], sof(m['vn'], nx), k2) / o['n'][i]
        ez = {}
        at = {}
        st = np.zeros(len(i), int)
        for z in s.tg:
            e = k2(E[z][i] - s.dm(z, i, j, P) @ m['g'][z], sof(m['v'][z], nx)) / o[z][i]
            if z in r['at']:
                add, off = RAW[z]
                v = np.exp(x[z][i])
                f = o[z][i] / np.maximum(v, 1.0)
                R_ = []
                for c in r['at'][z]:
                    q = np.abs(v - add - c[j] - off)
                    R_.append((np.maximum(1 - q, 0) if z == 'yn' else (q <= 0.5) * 1.0) / f)
                R_ = np.column_stack(R_)
                p = m['at'][z][st]
                t = e * (1 - p.sum(1)) + (p * R_).sum(1)
                at[z] = (p * R_ / np.maximum(t, 1e-30)[:, None], st.copy())
                e = t
                st = np.minimum(st + (R_[:, 0] > 0), 2)
            ez[z] = e
        ec = np.ones(len(i))
        for ct in s.cats:
            cx, cr = s.ix(s.lx[ct], x[ct])[i], s.ix(s.lv[ct], r['cat'][ct])[j]
            ec = ec * np.where(cx >= 0, m['T'][ct][cr, cx] / s.p[ct][cx], 1.0)
        al = ea * en * ec
        for z in s.tg:
            al = al * ez[z]
        if not parts:
            return dict(all=al, at=at) if keep else dict(all=al)
        one = np.ones(len(i))
        Q = {**ez, 'n': en, 'c': ec}
        pr = lambda ks: ea * np.prod([Q.get(k, one) for k in ks], 0)
        O = dict(
            a=ea,
            n=pr('n'),
            ny=pr(['n', 'y']),
            c=pr('c'),
            x=pr(['y1', 'y2', 'yn']),
            T=pr(['y', 'P', 'S']),
            sp=pr(['sdy', 'y1', 'y2']),
            all=al,
        )
        O.update({'no_' + z: pr([k for k in Q if k != z]) for z in Q})
        return O

    def lr(s, x):
        o = {}
        k = s.kb(x)
        pt = sum(m['pk'] for m in s.M)[k]
        for a in range(0, len(k), 4000):
            u = np.arange(a, min(a + 4000, len(k)))
            xs = {q: v[u] for q, v in x.items()}
            i, j = pairs(xs, s.r)
            P = s.D(xs)
            for m in s.M:
                for nm, e in s.eps(m, xs, i, j, P, True).items():
                    t = np.zeros(len(u))
                    np.add.at(t, i, e)
                    o.setdefault(nm, np.zeros(len(k)))[u] += t
        return {nm: np.where(x['a'] > 0, L(1 - pt + t), 0) for nm, t in o.items()}


_S = {}


def src(t):
    k = (t, os.environ.get('A30_TEST', '1'))
    if k not in _S:
        _S[k] = dict(T04=s04, T27=s27)[t]()
    return _S[k]


def partner(R, D):
    """partner evidence of the rows D, fitted on the reference rows R"""
    xr, x = t30(R), t30(D)
    G = {}
    tot = 0
    for t, p in (('T04', 'p4'), ('T27', 'p7')):
        o = Twin(src(t), xr).lr(x)
        tot = tot + o['all']
        G.update({f'a30_{p}_{k}': v for k, v in o.items()})
    return pd.DataFrame({'a30_ps': tot, **G})


def join(F, G):
    H = {'a30_pp': np.clip(F['a30_ev'].values + 0.7 * G['a30_ps'].values, -30, 30)}
    H.update({k: F[k].values for k in F.columns})
    H.update({k: np.clip(np.nan_to_num(G[k].values), -30, 30) for k in G.columns})
    return pd.DataFrame(H).astype(np.float32)


def feats(R, D):
    return join(A3.feats(R, D), partner(R, D))
