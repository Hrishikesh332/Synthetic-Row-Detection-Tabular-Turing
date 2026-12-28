"""Forest chain with several ways to turn the prediction into a value (candidates for G1).
fc(A,num,cat,n,rs, trees,leaf,m,mc,depth, noise, snap, k, enc, order, cl)
 noise: 'boot' residual of a random row (in-sample), 'gauss' normal with the residuals' sd, 'oob' out-of-bag residual of a random row, 'goob' normal with their sd, 'near' residual of one of the k rows with the nearest predictions, 'tree' prediction of one random tree, 'leaf' value of a random row in the leaf of a random tree, 'none'
 snap: 'val' nearest real value, 'pmm' value of one of the k real rows whose (in-sample) prediction is nearest to the noisy prediction, 'no' leave as it is (clipped to the range, rounded to the grid by the caller)"""

import numpy as np, pandas as pd, warnings


def donors(mo, Z, W, N, n, rs, trees, union, inbag):
    """row numbers drawn from the leaves the new rows fall into: leaf of one random tree, or all leaves together (R synthpop style)"""
    from sklearn.ensemble._forest import _generate_sample_indices as gi

    Zf, Wf = Z.astype(np.float32), W.astype(np.float32)
    if not union:
        o = np.empty(n, int)
        r = rs.randint(0, trees, n)
        for j in np.unique(r):
            t = mo.estimators_[j]
            i = gi(t.random_state, N, N) if inbag else np.arange(N)
            la = t.apply(Zf[i])
            w = np.where(r == j)[0]
            lw = t.apply(Wf[w])
            for l in np.unique(lw):
                d = i[la == l]
                u = w[lw == l]
                o[u] = d[rs.randint(0, len(d), len(u))]
        return o
    C = np.zeros((n, N), np.float32)
    for t in mo.estimators_:
        la = t.apply(Zf)
        lw = t.apply(Wf)
        if inbag:
            c = np.bincount(gi(t.random_state, N, N), minlength=N).astype(np.float32)
        else:
            c = np.ones(N, np.float32)
        C += (lw[:, None] == la[None]) * c
    u = rs.rand(n) * C.sum(1)
    return np.array(
        [np.searchsorted(np.cumsum(x), v, 'right') for x, v in zip(C.astype(np.float64), u)]
    ).clip(0, N - 1)


def fc(
    A,
    num,
    cat,
    n,
    rs,
    trees=30,
    leaf=5,
    m=1.0,
    mc='sqrt',
    depth=None,
    noise='boot',
    snap='val',
    k=5,
    enc='onehot',
    order='rand',
    cl=None,
    ns=1.0,
    ct=1.0,
    boot=True,
    cat_='prob',
    bag=True,
):
    from sklearn.ensemble import RandomForestRegressor as RR, RandomForestClassifier as RC

    warnings.filterwarnings('ignore')
    A = A.reset_index(drop=True)
    N = len(A)
    cols = [c for c in A.columns if c in num or c in cat]
    if order == 'rand':
        cols = list(rs.permutation(cols))
    elif order == 'numfirst':
        cols = list(rs.permutation([c for c in cols if c in num])) + list(
            rs.permutation([c for c in cols if c in cat])
        )
    elif order == 'catfirst':
        cols = list(rs.permutation([c for c in cols if c in cat])) + list(
            rs.permutation([c for c in cols if c in num])
        )
    lev = {c: np.array(sorted(A[c].astype(str).unique())) for c in cat}
    code = {c: {v: i for i, v in enumerate(lev[c])} for c in cat}
    Y = {c: (A[c].values.astype(float) if c in num else A[c].astype(str).map(code[c]).values) for c in cols}
    f = lambda c, y: (
        y[:, None] if c in num else (np.eye(len(lev[c]))[y] if enc == 'onehot' else y[:, None].astype(float))
    )
    XA = {c: f(c, Y[c]) for c in cols}
    S, XS = {}, {}
    for q, c in enumerate(cols):
        y = Y[c]
        if q == 0:
            p = rs.randint(0, N, n)
            v = y[p]
        else:
            Z = np.hstack([XA[p] for p in cols[:q]])
            W = np.hstack([XS[p] for p in cols[:q]])
            s = int(rs.randint(1 << 30))
            if c in num:
                if noise == 'knn':
                    D = (
                        (W[:, None, :] - Z[None, :, :])
                        / (Z.std(0) + 1e-9)
                        * np.concatenate(
                            [[1.0] if p in num else np.full(XA[p].shape[1], 0.5) for p in cols[:q]]
                        )
                    ).astype(np.float32)
                    D = (D**2).sum(2) + 1e-9 * rs.rand(n, N)
                    o = np.argpartition(D, k - 1, 1)[:, :k]
                    v = y[o[np.arange(n), rs.randint(0, k, n)]]
                    S[c] = v
                    XS[c] = f(c, v)
                    continue
                mo = RR(
                    trees,
                    min_samples_leaf=leaf,
                    max_features=m,
                    max_depth=depth,
                    random_state=s,
                    n_jobs=1,
                    oob_score=('oob' in noise or snap == 'pmmoob') and boot,
                    bootstrap=boot,
                ).fit(Z, y)
                b = mo.predict(W)
                if noise in ('boot', 'gauss', 'near') or snap == 'pmm':
                    a = mo.predict(Z)
                if noise == 'boot':
                    v = b + ns * (y - a)[rs.randint(0, N, n)]
                elif noise == 'gauss':
                    v = b + ns * rs.randn(n) * (y - a).std()
                elif noise in ('oob', 'goob'):
                    e = y - mo.oob_prediction_
                    e = e[np.isfinite(e)]
                    v = b + ns * (e[rs.randint(0, len(e), n)] if noise == 'oob' else rs.randn(n) * e.std())
                elif noise == 'near':
                    o = np.argsort(np.abs(a[None] - b[:, None]), 1)[:, :k]
                    j = o[np.arange(n), rs.randint(0, k, n)]
                    v = b + (y - a)[j]
                elif noise == 'oobnear':
                    e = y - mo.oob_prediction_
                    a = mo.oob_prediction_
                    o = np.argsort(np.abs(a[None] - b[:, None]), 1)[:, :k]
                    j = o[np.arange(n), rs.randint(0, k, n)]
                    v = b + e[j]
                elif noise == 'tree':
                    P = np.stack([t.predict(W.astype(np.float32)) for t in mo.estimators_])
                    v = P[rs.randint(0, trees, n), np.arange(n)]
                elif noise in ('leaf', 'uni'):
                    v = y[donors(mo, Z, W, N, n, rs, trees, noise == 'uni', boot and bag)]
                else:
                    v = b
                if snap == 'val':
                    o = np.sort(y)
                    i = np.searchsorted(o, v).clip(1, N - 1)
                    v = np.where(np.abs(o[i] - v) < np.abs(o[i - 1] - v), o[i], o[i - 1])
                elif snap == 'pmmoob':
                    a = mo.oob_prediction_.copy()
                    ok = np.where(np.isfinite(a) & (a != 0) | (np.abs(a) > 0))[0]
                    ok = ok if len(ok) > k else np.arange(N)
                    o = ok[
                        np.argsort(np.abs(a[ok][None] - v[:, None]) + 1e-12 * rs.rand(n, len(ok)), 1)[:, :k]
                    ]
                    v = y[o[np.arange(n), rs.randint(0, k, n)]]
                elif snap == 'pmm':
                    o = np.argsort(np.abs(a[None] - v[:, None]) + 1e-12 * rs.rand(n, N), 1)[:, :k]
                    v = y[o[np.arange(n), rs.randint(0, k, n)]]
                else:
                    v = v.clip(y.min(), y.max())
            elif len(np.unique(y)) < 2:
                v = y[rs.randint(0, N, n)]
            else:
                mo = RC(
                    trees,
                    min_samples_leaf=cl or leaf,
                    max_features=mc,
                    max_depth=depth,
                    random_state=s,
                    n_jobs=1,
                    bootstrap=boot,
                ).fit(Z, y)
                if cat_ != 'prob':
                    v = y[donors(mo, Z, W, N, n, rs, trees, cat_ == 'uni', boot and bag)]
                    S[c] = lev[c][v]
                    XS[c] = f(c, v)
                    continue
                p = mo.predict_proba(W)
                if ct != 1:
                    p = p ** (1 / ct)
                    p /= p.sum(1, keepdims=True)
                v = mo.classes_[(p.cumsum(1) > rs.rand(n, 1) * p.sum(1, keepdims=True)).argmax(1)]
        S[c] = v if c in num else lev[c][v]
        XS[c] = f(c, v)
    return pd.DataFrame(S)[[c for c in A.columns if c in S]]


ALT = {
    'boot l1': dict(leaf=1),
    'boot l3': dict(leaf=3),
    'boot l5': dict(leaf=5),
    'boot l10': dict(leaf=10),
    'boot l14': dict(leaf=14),
    'boot l20': dict(leaf=20),
    'gauss l1': dict(leaf=1, noise='gauss'),
    'gauss l5': dict(leaf=5, noise='gauss'),
    'gauss l10': dict(leaf=10, noise='gauss'),
    'oob l1': dict(leaf=1, noise='oob'),
    'oob l5': dict(leaf=5, noise='oob'),
    'goob l1': dict(leaf=1, noise='goob'),
    'goob l5': dict(leaf=5, noise='goob'),
    'near l5': dict(noise='near'),
    'near l1': dict(leaf=1, noise='near'),
    'tree l1': dict(leaf=1, noise='tree'),
    'tree l5': dict(leaf=5, noise='tree'),
    'leaf l1': dict(leaf=1, noise='leaf'),
    'leaf l5': dict(leaf=5, noise='leaf'),
    'pmm l5': dict(noise='none', snap='pmm'),
    'boot l5 sq': dict(leaf=5, m='sqrt'),
    'boot l1 sq': dict(leaf=1, m='sqrt'),
    'boot l5 d8': dict(leaf=5, depth=8),
    'boot l5 pmm': dict(leaf=5, snap='pmm'),
    'boot l5 code': dict(leaf=5, enc='code'),
}
