"""T06: f09 = mean (2 decimals) and f05 = standard deviation (2 decimals) of an unknown number n of whole numbers >= 0.
feats(R, D) -> DataFrame, one row per row of D.  Everything is fitted on the reference rows R only (types = categories f01|f08, shares of every n by EM); no labels, no row order, no ids.
  a6_joint   log P(mean, sd | whole numbers of this type) / P(any grid cell nearby) : high = real rows and rows that kept both numbers of one real row
  a6_x       the same for the mean alone  (mean = T/n possible with a small n)      : copied values keep it, smooth generators do not
  a6_s       the same for the sd alone
  a6_link    a6_joint - a6_x - a6_s : do the two numbers fit TOGETHER (real, G2 inside one part) or only one by one (G1, G4)
  a6_n       smallest n that explains the pair (NM+1 = none), a6_nx / a6_ns the same for one number alone
  a6_q       share of rows of this type whose numbers follow the rule (from R), a6_post = the row's own posterior share of the rule
  a6_zero    sd 0: +1 mean whole, -1 mean not whole, else 0;   a6_neg  1 = the pair is impossible for numbers >= 0 with n <= NM (sd > mean*sqrt(n))
Added: f09 is the SUM T of the n whole numbers (92-100 % of the real rows of the whole-number types; the mean explains far less), exact probabilities of the sd given the sum
  a6_T (first column)  whole evidence: a6_S + a6_Fa - 3 a6_Sx
  a6_S   log P(sd | sum, type) / smooth density of the sd ; a6_Sg the same against the sd of rows with a similar sum (single copied values) ; a6_St smooth density of the sd for this sum and type / all types
  a6_Sn, a6_Sp2, a6_Sp3, a6_Sp5, a6_Sp9, a6_S0  posterior of n (mean log, n = 2, 3, 4-5, 6-9, no rule) ; a6_Sm smallest possible n (60 none) ; a6_Sq share without rule for this type
  a6_Sw  whole / not whole sum for this type ; a6_Sf 0 whole, 2 = k + .32, 1 other ; a6_Sb log sd / sum ; a6_Sx sd too large for numbers >= 0
  a6_Fc  log P(class of the fraction of f09: whole, 7.00, .32, .82, other | all categories), a6_Fa, a6_Ft the same against all rows / against the type alone"""

import numpy as np, pandas as pd

NM = 16
NS = np.arange(2, NM + 1)
HX, HS = 0.0007429312345966457, 0.0025533809227857042
KEY = ('f01', 'f08')
EPS = 0.5 / 100 + 1e-6
_a = np.arange(0, 900)
_A, _B = np.meshgrid(_a, _a)
_L = _A * _A + _A * _B + _B * _B
LOE = np.zeros(400000, bool)
LOE[_L[_L < 400000]] = True
_cl = np.cumsum(LOE)


def decode(R, D):
    return np.rint((D.f09.values - R.f09.min()) / HX).astype(np.int64), np.rint(
        (D.f05.values - R.f05.min()) / HS
    ).astype(np.int64)


def lattice(X, S):
    """for n = 2..NM: is the pair / the mean / the sd possible, and how dense are possible cells around the row (joint = rx*rs, with rs given the mean)"""
    x, s = X / 100.0, S / 100.0
    m = len(X)
    J, JX, JS = [np.zeros((m, len(NS)), bool) for _ in range(3)]
    rx, rs, rs1 = [np.ones((m, len(NS))) for _ in range(3)]
    for i, n in enumerate(NS):
        rx[:, i] = n / 100.0
        T0 = np.rint(n * x)
        w = n * (n - 1)
        lo, hi = w * np.maximum(s - EPS, 0) ** 2, w * (s + EPS) ** 2
        for dT in (-1, 0, 1):
            T = T0 + dT
            a = (np.abs(T / n - x) <= EPS) & (T >= 0)
            JX[:, i] |= a
            if not a.any():
                continue
            r = np.mod(T, n)
            vmin = r * (n - r)
            q = np.ceil((lo + T * T) / n - 1e-9)
            q = q + (np.mod(q - T, 2) != 0)
            for _ in range(60 if n <= 3 else 2):
                V = n * q - T * T
                b = a & (V <= hi + 1e-7)
                if not b.any():
                    break
                ok = (V >= vmin - 1e-6) & (q <= T * T + 1e-6) & (q >= T - 1e-6)
                if n == 2:
                    rt = np.rint(np.sqrt(np.maximum(V, 0)))
                    ok &= np.abs(rt * rt - V) < 0.5
                if n == 3:
                    k = np.rint(V / 2).astype(int)
                    ok &= LOE[np.clip(k, 0, len(LOE) - 1)]
                J[:, i] |= b & ok
                q = q + 2
        rr = np.arange(n)
        base = np.unique(np.mod(np.concatenate([n * rr - rr * rr, n * (rr + n) - (rr + n) ** 2]), 2 * n))
        V = np.ceil(lo - 1e-9)
        for _ in range(int(min(400, 2 * n * 2 + 2)) if n > 3 else 400):
            b = V <= hi + 1e-7
            if not b.any():
                break
            ok = np.isin(np.mod(V, 2 * n), base)
            if n == 2:
                rt = np.rint(np.sqrt(np.maximum(V, 0)))
                ok = np.abs(rt * rt - V) < 0.5
            if n == 3:
                ok = (np.mod(V, 2) == 0) & LOE[np.clip(np.rint(V / 2).astype(int), 0, len(LOE) - 1)]
            JS[:, i] |= b & ok
            V = V + 1
        den = 2 * w * np.maximum(s, 0.05) * 0.01
        if n == 2:
            rs[:, i] = 0.01 / np.sqrt(2)
            rs1[:, i] = 0.01 * np.sqrt(2)
        elif n == 3:
            u = np.clip((w * s * s / 2).astype(int), 0, len(LOE) - 1)
            lo_ = np.maximum(u - 200, 0)
            hi_ = np.minimum(u + 200, len(LOE) - 1)
            d = (_cl[hi_] - _cl[lo_]) / np.maximum(hi_ - lo_, 1)
            rs1[:, i] = np.minimum(1, den / 2 * d)
            rs[:, i] = np.minimum(1, rs1[:, i] * 0.5)
        else:
            rs[:, i] = np.minimum(1, den / (2 * n))
            rs1[:, i] = np.minimum(1, den * len(base) / (2 * n))
    return J, JX, JS, rx, np.maximum(rs, 1e-3), np.maximum(rs1, 1e-3)


def em(F, key, prior=8.0, it=60):
    """shares pi (rows of F: column 0 = 1 for 'no rule', then likelihood ratios of every n) overall and per type, shrunk to the overall shares"""

    def run(F, p0, a):
        p = p0.copy()
        for _ in range(it):
            z = F * p
            z /= z.sum(1, keepdims=True)
            p = z.sum(0) + a * p0
            p /= p.sum()
        return p

    g = run(F, np.full(F.shape[1], 1 / F.shape[1]), 1.0)
    o = {}
    for k in key.columns:
        for l, i in key.groupby(k).indices.items():
            o[k, l] = run(F[i], g if k == key.columns[0] else o[key.columns[0], l.split('|')[0]], prior)
    return g, o


def share(g, o, key):
    return np.array([o.get((key.columns[1], b), o.get((key.columns[0], a), g)) for a, b in key.values])


from scipy.special import gammaln

TM = 49
QM = TM * TM
SM = 3600
N1 = list(range(2, 13)) + [14, 16, 20, 25, 32, 40]
AL = (0.25, 0.7, 2.0, 8.0, 60.0)
_P = {}


def tables():
    """P[c][T, sd code]: probability of the sd (2 decimals) of a list of n whole numbers with sum T, c = (shape a, n); lists of a negative binomial with shape a, given their sum.  Exact, by recursion over (sum, sum of squares)"""
    if _P:
        return _P['P']
    x = np.arange(TM + 1)
    o = []
    for a in AL:
        w = np.exp(gammaln(x + a) - gammaln(a) - gammaln(x + 1))
        f = np.zeros((TM + 1, QM + 1))
        f[x, x * x] = w
        for n in range(2, N1[-1] + 1):
            g = np.zeros_like(f)
            for v in x:
                g[v:, v * v :] += w[v] * f[: TM + 1 - v, : QM + 1 - v * v]
            f = g / g.sum(1).max()
            if n in N1:
                T, Q = np.nonzero(f)
                s = np.rint(100 * np.sqrt(np.maximum(Q - T * T / n, 0) / (n - 1)) + 1e-9).astype(int)
                o.append(np.bincount(T * SM + s, f[T, Q] / f.sum(1)[T], (TM + 1) * SM).reshape(TM + 1, SM))
    _P['P'] = np.array(o, np.float32)
    _P['n'] = np.array([n for a in AL for n in N1])
    return _P['P']


def smo(P, h=0.12):
    """the same tables smoothed along the sd (relative width h), cells of .01"""
    s = np.arange(SM)
    u = np.log(s + 3.0)
    e = np.linspace(u[0], u[-1], 700)
    i = np.searchsorted(e, u).clip(1, 699)
    d = e[1] - e[0]
    k = np.exp(-0.5 * (np.arange(-60, 61) * d / h) ** 2)
    k /= k.sum()
    cnt = np.bincount(i, minlength=700) + 0.0
    nc = np.convolve(cnt, k, 'same')
    o = np.zeros_like(P)
    for t in range(P.shape[0]):
        o[t] = np.convolve(np.bincount(i, P[t], 700), k, 'same')[i] / np.maximum(nc[i], 1e-9)
    return o


def sumfeats(R, D):
    P = tables()
    nn = _P['n']
    C = len(P)
    tb = lambda T: np.digitize(T, [1, 4, 9, 16, 27])

    def dec(Z):
        X, S = decode(R, Z)
        T = X // 100
        return X, S, T, (X % 100 == 0) & (T >= 0) & (T <= TM) & (S >= 0) & (S < SM)

    ty = lambda Z: (Z.f01.astype(str)).values
    X, S, T, w = dec(R)
    tR = ty(R)
    i = np.flatnonzero(w & (T > 0))
    L = P[:, T[i], S[i]].T.astype(float)
    r = np.log((S[i] + 3) / (T[i] * 100.0))
    rg = np.linspace(-8, 1, 181)
    de = np.array([np.exp(-0.5 * ((r - v) / 0.25) ** 2).sum() for v in rg]) / (len(r) * 0.25 * 2.5066) + 1e-4
    g = lambda T, S: np.interp(np.log((S + 3) / (np.maximum(T, 1) * 100.0)), rg, de) / (S + 3.0)
    F = np.column_stack([L, g(T[i], S[i])])

    def run(F, p0, a, it=80):
        p = p0.copy()
        for _ in range(it):
            z = F * p
            z /= z.sum(1, keepdims=True)
            p = z.sum(0) + a * p0
            p /= p.sum()
        return p

    p0 = np.r_[1 / nn**1.3, 0.0]
    p0 /= p0.sum()
    p0[-1] = 0.05
    p0 = run(F, p0 / p0.sum(), 60.0)
    lt = sorted(set(tR) | set(ty(D)))
    W = {}
    kb = tb(T[i])
    pb = [run(F[kb == b], p0, 60.0) if (kb == b).any() else p0 for b in range(6)]
    for l in lt:
        j = tR[i] == l
        q = run(F[j], p0, 30.0) if j.any() else p0
        for b in range(6):
            z = q * pb[b] / np.maximum(p0, 1e-12)
            W[l, b] = z / z.sum()
    XQ, SQ, TQ, wq = dec(D)
    tD = ty(D)
    m = len(D)
    bq = tb(np.maximum(TQ, 0))
    key = pd.Series(tD) + '|' + pd.Series(bq).astype(str)
    f = {k: np.zeros(m) for k in ('S', 'Sg', 'St', 'Sn', 'Sp2', 'Sp3', 'Sp5', 'Sp9', 'S0', 'Sq', 'Sm')}
    lg = lambda v: np.log(np.maximum(v, 1e-9))
    wh = {l: (w[tR == l].sum() + 2 * w.mean()) / ((tR == l).sum() + 2) for l in lt}
    wm = w.mean()
    for kk, ii in key.groupby(key).indices.items():
        l, b = kk.split('|')
        p = W[l, int(b)]
        u = ii[wq[ii] & (TQ[ii] > 0)]
        if not len(u):
            continue
        t, s = TQ[u], SQ[u]
        ca = np.flatnonzero(p[:C] > 1e-4)
        M = np.tensordot(p[ca], P[ca], 1)
        G = smo(M)
        V = np.arange(TM + 1)
        K = np.exp(-0.5 * ((np.log(V[:, None] + 1.0) - np.log(V[None] + 1.0)) / 0.35) ** 2) * (V[None] > 0)
        K /= K.sum(1, keepdims=True)
        N = K @ M
        gg = p[C] * g(t, s)
        a = M[t, s] + gg
        f['S'][u] = lg(a) - lg(G[t, s] + gg)
        f['Sg'][u] = lg(a) - lg(N[t, s] + gg)
        f['St'][u] = lg(G[t, s] + gg) - lg(g(t, s))
        z = P[ca][:, t, s] * p[ca][:, None] / a
        q = nn[ca]
        f['S0'][u] = gg / a
        f['Sn'][u] = np.where(a > gg, (z * np.log(q)[:, None]).sum(0) / np.maximum(1 - gg / a, 1e-6), 0)
        for c, v in (
            ('Sp2', q == 2),
            ('Sp3', q == 3),
            ('Sp5', (q > 3) & (q < 6)),
            ('Sp9', (q > 5) & (q < 10)),
        ):
            f[c][u] = z[v].sum(0)
        f['Sq'][u] = p[C]
    ok = P.reshape(len(AL), len(N1), TM + 1, SM)[2] > 0
    v = wq & (TQ > 0)
    o = ok[:, np.where(v, TQ, 1), np.where(v, SQ, 0)]
    f['Sm'] = np.where(v, np.where(o.any(0), np.array(N1)[o.argmax(0)], 60), 0)
    f['Sw'] = np.array([lg(wh[l] / wm) if a else lg((1 - wh[l]) / (1 - wm)) for l, a in zip(tD, w_ok(XQ))])
    f['Sf'] = np.where(XQ % 100 == 0, 0, np.where(XQ % 100 == 32, 2, 1))
    f['Sb'] = np.where(XQ > 0, np.log((SQ + 1.0) / (XQ + 1.0)), -9.0)
    f['Sx'] = (SQ - 0.51 > (XQ + 0.51) / np.sqrt(2)) * 1.0
    from sklearn.linear_model import LogisticRegression

    cl = lambda X: np.where(
        X == 700, 1, np.where(X % 100 == 0, 0, np.where(X % 100 == 32, 2, np.where(X % 100 == 82, 3, 4)))
    )
    y, yq = cl(X), cl(XQ)
    cs = [c for c in R.columns if c not in ('f05', 'f09')]
    U = [(c, v) for c in cs for v in np.unique(R[c].astype(str).values)]
    H = lambda Z: np.column_stack([(Z[c].astype(str).values == v) * 1.0 for c, v in U])
    lr = LogisticRegression(C=1.0, max_iter=3000).fit(H(R), y)
    pc = np.full((m, 5), 1e-3)
    pc[:, lr.classes_] = np.maximum(lr.predict_proba(H(D)), 1e-3)
    pa = (np.bincount(y, minlength=5) + 1.0) / (len(y) + 5)
    pt = {l: (np.bincount(y[tR == l], minlength=5) + 5 * pa) / ((tR == l).sum() + 5) for l in lt}
    f['Fc'] = np.log(pc[np.arange(m), yq])
    f['Fa'] = f['Fc'] - np.log(pa[yq])
    f['Ft'] = f['Fc'] - np.log(np.array([pt[l][k] for l, k in zip(tD, yq)]))
    q = pd.DataFrame({'a6_' + k: np.asarray(v, float) for k, v in f.items()})
    bad = ~wq | (TQ == 0)
    q.loc[bad, ['a6_S', 'a6_Sg', 'a6_St', 'a6_Sn']] = 0
    q.loc[~wq, ['a6_S0', 'a6_Sm']] = -1
    q.insert(0, 'a6_T', q.a6_S + q.a6_Fa - 3 * q.a6_Sx)
    return q


def w_ok(X):
    return X % 100 == 0


def feats(R, D):
    ky = lambda Z: pd.DataFrame(
        {'a': Z[KEY[0]].astype(str).values, 'b': (Z[KEY[0]].astype(str) + '|' + Z[KEY[1]].astype(str)).values}
    )

    def ratios(Z):
        X, S = decode(R, Z)
        J, JX, JS, rx, rs, rs1 = lattice(X, S)
        one = np.ones((len(X), 1))
        z0 = S == 0
        w = X % 100 == 0
        Fj = np.hstack([one, J / (rx * rs)])
        Fx = np.hstack([one, JX / rx])
        Fs = np.hstack([one, JS / rs1])
        Fj[z0] = 1
        Fs[z0] = 1
        return X, S, J, JX, JS, Fj, Fx, Fs, z0, w

    X, S, J, JX, JS, Fj, Fx, Fs, z0, w = ratios(R)
    k = ky(R)
    u = ~z0
    g, o = em(Fj[u], k[u].reset_index(drop=True))
    X, S, J, JX, JS, Fj, Fx, Fs, z0, w = ratios(D)
    P = share(g, o, ky(D))
    lg = lambda F: np.log((F * P).sum(1))
    first = lambda M: np.where(M.any(1), NS[M.argmax(1)], NM + 1)
    j, x, s = lg(Fj), lg(Fx), lg(Fs)
    zf = np.where(z0, np.where(w, 1, -1), 0)
    q = 1 - P[:, 0]
    post = 1 - P[:, 0] / np.exp(j)
    f = pd.DataFrame(
        dict(
            a6_joint=j,
            a6_x=x,
            a6_s=s,
            a6_link=np.where(z0, 0, j - x - s),
            a6_n=first(J),
            a6_nx=np.where(w, 1, first(JX)),
            a6_ns=first(JS),
            a6_q=q,
            a6_post=np.where(z0, q, post),
            a6_zero=zf,
            a6_neg=((S / 100.0) > (X / 100.0 + 0.005) * np.sqrt(NM) + 0.005) * 1.0,
        )
    )
    f.loc[z0, ['a6_n', 'a6_ns']] = 1
    return pd.concat([sumfeats(R, D), f], axis=1).astype(np.float32)
