"""T17 (and the rows of T09 written as rows of T17): the columns of arith17.py plus two links between f02, f09 and the hidden list of n items, found 27 Dec:
  f02 = entropy (nats, 4 decimals) of the kinds of the same n items whose commonest kind has a items (f08 = a / n; at most 10 kinds).  All released real rows with n <= 30 (326 of 326) pass, a free value passes in 2 %.
  f09 depends on A = f14 (n-1), the length of the list (log loss .83 instead of 1.26).
  The second generator glues f02 f05 f06 f09 f12 f15 of one row to the rest of another row: before, no exact link joined the two halves.
  Up to n = 100 every split of n items into kinds with the largest kind a is listed (weights: Dirichlet-multinomial), for longer lists only the smooth relation is left (entropy of the other kinds given n, a / n, f03, f07, f11, the gaps, f04).
feats(R, D): everything fitted on the reference rows R; zeros, units and the weights of the splits are constants of the released real rows; no labels, no row order.
  h_all  a17_all (capped) + h_con (first column, high = real);  h_con  log odds 'halves of one row' : 'halves of two rows' (trees on pairs of halves of the reference rows), h_conH the same without f09, h_q9  log P(f09 | rest) / P(f09)
  h_q5, h_q15, h_q6, h_q12  the same for f05 f15 f06 f12 given the second half with f01, f13 (weak: .06, .035, .012, .013 nats per row), h_qs their sum
  h_lat  log P(f02 | n, a) / smooth density (0 for n > 100);  h_lat8 the same with the likeliest n of f08 + f04 alone (n <= 60);  h_own  log P(f02) / smooth density over all reference lists: f02 is a value of a short list
  h_t, h_ta  (absolute) residual of the entropy in predicted standard deviations;  h_min, h_max, h_rest  place of the entropy between its limits given the share a / n;  h_A, h_se  length of the list, sd behind the standard error f04;  h_a1 log a"""

import numpy as np, pandas as pd
from math import lgamma
from numba import njit
import arith17 as O

Z2, U2, K2 = 4.34500588e-06, 4.40132813e-04, 16503
NB = 23000
J = 10
AL = 0.3
NX = 100
N8 = 60
EPS = 0.02
CA = ('f03', 'f07', 'f11')
CB = ('f01', 'f13')
CC = ('f05', 'f15', 'f06', 'f12')
LF = np.array([lgamma(i + 1.0) for i in range(60)])
GG = np.r_[0, np.arange(1, 3001) * np.log(np.arange(1, 3001))]
LW = np.array([0.0] + [lgamma(c + AL) - lgamma(c + 1.0) - lgamma(AL) for c in range(1, 401)])


@njit(cache=True)
def splits(n, a, J, lw, g, lf, h):
    """distribution (bins of 1e-4) of the entropy over all splits of n items into at most J kinds, largest kind a"""
    m = n - a
    h[:] = 0.0
    ln = np.log(n)
    if m == 0:
        h[0] = 1.0
        return
    c = np.zeros(J + 1, np.int64)
    mu = np.zeros(J + 1, np.int64)
    rem = np.zeros(J + 1, np.int64)
    W = np.zeros(J + 1)
    S = np.zeros(J + 1)
    c[1] = a
    mu[1] = 1
    rem[1] = m
    W[1] = lw[a]
    S[1] = g[a]
    d = 2
    c[2] = min(a, m) + 1
    t = 0.0
    while d > 1:
        c[d] -= 1
        if c[d] < 1 or c[d] * (J - d + 1) < rem[d - 1]:
            d -= 1
            continue
        x = c[d]
        mu[d] = mu[d - 1] + 1 if x == c[d - 1] else 1
        w = W[d - 1] + lw[x] - np.log(mu[d])
        s = S[d - 1] + g[x]
        r = rem[d - 1] - x
        if r == 0:
            b = int(np.rint((ln - s / n) * 1e4))
            if 0 <= b < len(h):
                e = np.exp(w - lf[J - d])
                h[b] += e
                t += e
        elif d < J:
            W[d] = w
            S[d] = s
            rem[d] = r
            d += 1
            c[d] = min(x, r) + 1
    if t > 0:
        h /= t


@njit(cache=True)
def box(h, w, o, cs):
    """moving average over 2w+1 bins, twice"""
    n = len(h)
    src = h
    for p in range(2):
        cs[0] = 0.0
        for i in range(n):
            cs[i + 1] = cs[i] + src[i]
        for i in range(n):
            a = max(i - w, 0)
            b = min(i + w + 1, n)
            o[i] = (cs[b] - cs[a]) / (2 * w + 1)
        src = o.copy()


@njit(cache=True)
def look(pn, pa, start, k, J, lw, g, lf, nb, mult, marg):
    """exact and smooth distribution at the asked bins: pairs (pn, pa) with requests k[start[i]:start[i+1]]; adds the exact distributions with the weights mult to marg"""
    P = np.zeros(len(k))
    Q = np.zeros(len(k))
    h = np.zeros(nb)
    o = np.zeros(nb)
    cs = np.zeros(nb + 1)
    for i in range(len(pn)):
        splits(pn[i], pa[i], J, lw, g, lf, h)
        if mult[i] > 0:
            marg += mult[i] * h
        if start[i + 1] > start[i]:
            box(h, 200, o, cs)
            for j in range(start[i], start[i + 1]):
                P[j] = h[k[j]]
                Q[j] = o[k[j]]
    return P, Q


def base(D, F):
    """hidden numbers of the rows D from their columns of arith17 (F)"""
    N = lambda c: np.rint(np.exp(F[c].values.astype(float))).astype(np.int64)
    r = lambda c, U, lo=0.0: np.maximum((O._v(D, c) - U[0]) / U[1], lo)
    n, n8 = N('a17_n'), N('a17c_b8')
    s = np.clip(r('f08', O.U8), 1e-3, 1.0)
    k = np.clip(np.rint((O._v(D, 'f02') - Z2) / U2).astype(np.int64) + K2, 0, NB - 1)
    f9 = D['f09'].values.astype(np.int64)
    B = dict(
        n=n,
        n8=n8,
        s=s,
        y=r('f14', O.U14),
        b=r('f10', O.U10),
        z=r('f04', O.U4),
        a=np.rint(s * n).astype(np.int64),
        a8=np.rint(s * n8).astype(np.int64),
        k=k,
        f9=f9,
    )
    B.update({c: D[c].values.astype(float) for c in CA + CB + CC})
    return B


def limits(H, s):
    s = np.clip(s, 0.02, 0.999)
    m = np.floor(1 / s + 1e-9)
    r = np.maximum(1 - m * s, 0)
    lo = -m * s * np.log(s) - np.where(r > 1e-6, r * np.log(np.maximum(r, 1e-9)), 0)
    hm = -s * np.log(s) - (1 - s) * np.log(1 - s)
    return H - lo, hm + (1 - s) * np.log(9.0) - H, (H - hm) / (1 - s)


def exact(rq, q, BR):
    """rq: list of (n, a, bin, weight for the marginal distribution); -> log exact / smooth per request, log marginal / smooth per bin"""
    N, A, K, W = [np.concatenate([x[c] for x in rq]) for c in range(4)]
    ok = (N > 1) & (N <= NX) & (A >= 1) & (A <= N)
    ix = np.where(ok)[0]
    key = N[ix] * 1000 + A[ix]
    o = np.argsort(key, kind='stable')
    ix = ix[o]
    u, st = np.unique(key[o], return_index=True)
    marg = np.zeros(NB)
    P, Q = np.zeros(len(N)), np.zeros(len(N))
    if len(ix):
        P[ix], Q[ix] = look(
            u // 1000,
            u % 1000,
            np.r_[st, len(ix)].astype(np.int64),
            K[ix],
            J,
            LW,
            GG,
            LF,
            NB,
            np.add.reduceat(W[ix], st),
            marg,
        )
    cs = np.zeros(NB + 1)
    o1, o2 = np.zeros(NB), np.zeros(NB)
    box(np.bincount(BR['k'][q][BR['n'][q] > NX], minlength=NB).astype(float), 150, o1, cs)
    marg = marg + o1
    box(marg, 200, o2, cs)
    lat = np.where(ok, np.log(P / np.maximum(Q, 1e-7) + EPS), 0.0)
    return np.split(lat, np.cumsum([len(x[0]) for x in rq])[:-1]), np.log(marg / np.maximum(o2, 1e-3) + EPS)


PR = dict(
    num_leaves=14,
    learning_rate=0.05,
    min_data_in_leaf=30,
    feature_fraction=0.7,
    bagging_fraction=0.7,
    bagging_freq=1,
    lambda_l2=5.0,
    verbose=-1,
    num_threads=2,
    max_bin=127,
    seed=0,
    deterministic=True,
    force_row_wise=True,
)


def stage(BR, BD, K=5):
    """smooth relation: entropy of the other kinds given the second half (mean, spread), f09 given the second half; reference rows out of fold"""
    import lightgbm as lgb

    def half2(B):
        n = np.maximum(B['n'], 2).astype(float)
        return np.column_stack(
            [
                np.log(n),
                B['s'],
                np.log(np.maximum(n * (1 - B['s']), 0.5)),
                np.log(B['y'] + 0.05),
                np.log(B['b'] + 0.1),
                np.log1p(B['y'] * (n - 1)),
                np.log(B['z'] * np.sqrt(n) / 10 + 0.1),
                np.log(B['z'] + 0.1),
            ]
            + [B[c] for c in CA + CB]
        )

    ok = BR['n'] > 1
    XR, XD = half2(BR), half2(BD)
    u = limits(BR['k'] / 1e4, BR['s'])[2]
    l9, y9 = np.unique(BR['f9'], return_inverse=True)
    L = {'f9': l9}
    f = np.random.RandomState(0).randint(0, K, len(u))
    n = len(u)
    m, v, q = np.zeros(n), np.zeros(n), np.zeros((n, len(l9)))
    mD = vD = qD = 0.0

    def fit(y, pr, r, o, D, c=list(range(11)), e=[8, 9, 10]):
        for k in range(K):
            t = ok & (f != k)
            g = lgb.train(dict(PR, **pr), lgb.Dataset(XR[t][:, c], label=y[t], categorical_feature=e), r)
            o[f == k] = g.predict(XR[f == k][:, c])
            D = D + g.predict(XD[:, c]) / K
        return o, D

    m, mD = fit(u, dict(objective='regression'), 160, m, mD)
    v, vD = fit(np.log(np.abs(u - m) + 0.02), dict(objective='regression', min_data_in_leaf=80), 80, v, vD)
    q, qD = fit(y9, dict(objective='multiclass', num_class=len(l9), num_leaves=8), 70, q, qD)
    p = np.log(np.bincount(y9) / n)
    w = lambda m, v, q: dict(m=m, v=np.exp(v) * 1.5, q=np.log(q + 1e-6) - p)
    SR, SD = w(m, v, q), w(mD, vD, qD)
    for c in CC:
        l, y = np.unique(BR[c], return_inverse=True)
        o, d = fit(
            y,
            dict(
                objective='multiclass',
                num_class=len(l),
                num_leaves=8,
                min_data_in_leaf=60,
                cat_smooth=30,
                cat_l2=30,
            ),
            50,
            np.zeros((n, len(l))),
            0.0,
            [0, 1, 3, 4, 5, 6, 8, 9, 10, 11, 12],
            [6, 7, 8, 9, 10],
        )
        p = np.log(np.bincount(y) / n)
        SR[c], SD[c] = np.column_stack([np.log(o + 1e-6) - p, np.zeros(n)]), np.column_stack(
            [np.log(d + 1e-6) - p, np.zeros(len(XD))]
        )
        L[c] = l
    return SR, SD, L


def pairs(H, j, B, i, lat, own, S, L):
    """inputs of the contrast: first half (entropy bin k, f09 and the other categories) of the rows j of H, second half of the rows i of B"""
    k, f9 = H['k'][j], H['f9'][j]
    at = lambda l, x: (lambda e: np.where(l[e] == x, e, len(l)))(np.searchsorted(l, x).clip(0, len(l) - 1))
    n = np.where(B['n'][i] > 1, B['n'][i], np.nan).astype(float)
    s, y, b, z = (B[c][i] for c in 'sybz')
    lo, hi, re = limits(k / 1e4, s)
    no = np.isnan(n)
    t = np.where(no, np.nan, (re - S['m'][i]) / S['v'][i])
    q = np.where(no, np.nan, S['q'][i, np.searchsorted(L['f9'], f9).clip(0, len(L['f9']) - 1)])
    return np.column_stack(
        [k / 1e4, lo, hi, re, lat, own[k], n, s, y * (n - 1), y, b, b / (y + 0.02), z * np.sqrt(n) / 10, z]
        + [B[c][i] for c in CA]
        + [
            t,
            np.abs(t),
            np.where(no, np.nan, S['m'][i]),
            np.where(no, np.nan, S['v'][i]),
            q,
            f9.astype(float),
        ]
        + [S[c][i, at(L[c], H[c][j])] for c in CC]
    )


HN = [6, 8, 12, 17, 18, 19, 20, 21]


def contrast(BR, BD, seed=0, neg=5):
    import lightgbm as lgb

    rng = np.random.RandomState(seed)
    q = np.where(BR['n'] > 1)[0]
    q = q[rng.permutation(len(q))[:9000]]
    i = np.tile(q, neg + 1)
    j = np.concatenate([q] + [rng.permutation(q) for _ in range(neg)])
    t = np.r_[np.ones(len(q)), np.zeros(neg * len(q))]
    nd = len(BD['n'])
    z = np.zeros
    (lr, ld, l8, _), own = exact(
        [
            (BR['n'][i], BR['a'][i], BR['k'][j], z(len(i))),
            (BD['n'], BD['a'], BD['k'], z(nd)),
            (np.where(BD['n8'] <= N8, BD['n8'], 0), BD['a8'], BD['k'], z(nd)),
            (BR['n'][q], BR['a'][q], z(len(q), np.int64), np.ones(len(q))),
        ],
        q,
        BR,
    )
    SR, SD, L = stage(BR, BD)
    a = np.arange(nd)
    XR = pairs(BR, j, BR, i, lr, own, SR, L)
    XD = pairs(BD, a, BD, a, ld, own, SD, L)
    XR[np.ix_(rng.rand(len(i)) < 0.2, HN)] = np.nan
    w = np.where(t > 0, neg, 1.0)
    out = {}
    for nm, cut, rd in (('con', [], 240), ('conH', [21, 22], 160)):
        c = [x for x in range(XR.shape[1]) if x not in cut]
        g = lgb.train(
            dict(
                objective='binary',
                num_leaves=16,
                learning_rate=0.06,
                min_data_in_leaf=60,
                feature_fraction=0.6,
                bagging_fraction=0.7,
                bagging_freq=1,
                lambda_l2=5.0,
                verbose=-1,
                num_threads=2,
                max_bin=127,
                seed=seed,
                deterministic=True,
                force_row_wise=True,
            ),
            lgb.Dataset(
                XR[:, c],
                label=t,
                weight=w,
                categorical_feature=[c.index(x) for x in (14, 15, 16, 22) if x in c],
            ),
            rd,
        )
        out[nm] = g.predict(XD[:, c], raw_score=True)
    return out, ld, l8, own[BD['k']], XD[:, 17], XD[:, 21], XD[:, 23:]


def feats(R, D):
    m = len(D)
    F = O.feats(R, pd.concat([D[R.columns], R], ignore_index=True))
    FR = F.iloc[m:]
    F = F.iloc[:m].reset_index(drop=True)
    BR, BD = base(R, FR), base(D, F)
    c, ld, l8, own, t, q9, qc = contrast(BR, BD)
    lo, hi, re = limits(BD['k'] / 1e4, BD['s'])
    n = BD['n']
    ok = n > 1
    f = {}
    f['h_all'] = np.clip(F.a17_all.values, -9, 3) + c['con']
    f['h_con'], f['h_conH'] = c['con'], c['conH']
    f['h_q9'] = np.where(ok, q9, -0.5)
    f.update({'h_q' + c[1:].lstrip('0'): qc[:, e] for e, c in enumerate(CC)})
    f['h_qs'] = qc.sum(1)
    f['h_lat'] = np.where(ok, ld, -0.5)
    f['h_lat8'] = l8
    f['h_own'] = own
    f['h_t'] = np.where(ok, np.clip(t, -12, 12), 13.0)
    f['h_ta'] = np.abs(f['h_t'])
    f['h_min'], f['h_max'], f['h_rest'] = lo, hi, re
    f['h_A'] = np.where(ok, np.log1p(BD['y'] * (n - 1)), -1.0)
    f['h_se'] = np.where(ok, np.log(BD['z'] * np.sqrt(n) / 10 + 0.1), -4.0)
    f['h_a1'] = np.where(ok, np.log(np.maximum(BD['a'], 1)), -1.0)
    return pd.concat([pd.DataFrame(f), F], axis=1).astype(np.float32)
