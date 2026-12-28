"""Adversarial random forest density with switches (own code): forest that tells real rows from rows resampled inside the leaves, then draw a leaf by real coverage and every column inside it independently.
fb: bounds of the truncated normal 'split' (cell of the tree), 'local' (smallest / largest value of the leaf), 'none' (plain normal); dist 'tnorm', 'unif' (uniform on the bounds), 'res' (values of the leaf), 'kde'"""

import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from scipy.special import ndtr, ndtri


def arfx(
    A,
    num,
    cat,
    n,
    rs,
    trees=30,
    leaf=5,
    iters=10,
    fb='split',
    dist='tnorm',
    alpha=0.0,
    mf='sqrt',
    clip=True,
    boot=True,
    delta=0.0,
    oob_only=False,
    cw=1.0,
    rule='cur',
    drop1=False,
    nostop=False,
    split2=None,
    init='marg',
):
    cols = num + cat
    m = len(A)
    fac = {c: pd.factorize(A[c].astype(str), sort=True) for c in cat}
    X = np.column_stack([A[c].values.astype(float) if c in num else fac[c][0].astype(float) for c in cols])
    d = X.shape[1]
    Z = np.column_stack([X[rs.randint(0, m, m), j] for j in range(d)])
    fo = None
    for it in range(iters):
        f = RandomForestClassifier(
            trees,
            min_samples_leaf=leaf,
            min_samples_split=split2 or 2,
            max_features=mf,
            random_state=int(rs.randint(1 << 30)),
            oob_score=boot,
            bootstrap=boot,
            n_jobs=1,
        ).fit(np.r_[X, Z], np.r_[np.ones(m), np.zeros(m)])
        ac = f.oob_score_ if boot else 1.0
        if rule == 'prev' and it > 0 and (ac <= 0.5 + delta or ac > last or it >= iters - 1):
            break
        fo = f
        last = ac
        if ac <= 0.5 + delta and not nostop:
            break
        L = f.apply(X)
        tr = rs.randint(0, trees, m)
        i0 = rs.randint(0, m, m)
        Z = np.empty_like(X)
        for q in range(trees):
            w = np.where(tr == q)[0]
            lq = L[:, q]
            o = np.argsort(lq, kind='stable')
            tg = lq[i0[w]]
            lo, hi = np.searchsorted(lq[o], tg, 'left'), np.searchsorted(lq[o], tg, 'right')
            for j in range(d):
                Z[w, j] = X[o[lo + (rs.rand(len(w)) * (hi - lo)).astype(int)], j]
    L = fo.apply(X)
    out = np.empty((n, d))
    tr = rs.randint(0, trees, n)
    i0 = rs.randint(0, m, n)
    if drop1:
        C1 = np.column_stack(
            [pd.Series(L[:, q]).map(pd.Series(L[:, q]).value_counts()).values for q in range(trees)]
        )
        for q in range(trees):
            w = np.where(tr == q)[0]
            ok = np.where(C1[:, q] > 1)[0]
            i0[w] = ok[rs.randint(0, len(ok), len(w))] if len(ok) else i0[w]
    G0, G1 = X.min(0), X.max(0)
    for q in range(trees):
        w = np.where(tr == q)[0]
        if not len(w):
            continue
        T = fo.estimators_[q].tree_
        lo = np.full((T.node_count, d), -np.inf)
        hi = np.full((T.node_count, d), np.inf)
        for v in range(T.node_count):
            l, r = T.children_left[v], T.children_right[v]
            if l >= 0:
                lo[l], hi[l], lo[r], hi[r] = lo[v], hi[v], lo[v], hi[v]
                lo[l] = lo[v].copy()
                hi[l] = hi[v].copy()
                lo[r] = lo[v].copy()
                hi[r] = hi[v].copy()
                hi[l, T.feature[v]] = min(hi[l, T.feature[v]], T.threshold[v])
                lo[r, T.feature[v]] = max(lo[r, T.feature[v]], T.threshold[v])
        lq = L[:, q]
        o = np.argsort(lq, kind='stable')
        s = lq[o]
        tg = lq[i0[w]]
        a, b = np.searchsorted(s, tg, 'left'), np.searchsorted(s, tg, 'right')
        cnt = b - a
        for j in range(d):
            v = X[o, j]
            if j >= len(num) or dist == 'res':
                x = v[a + (rs.rand(len(w)) * cnt).astype(int)]
                if j >= len(num) and alpha > 0:
                    K = int(X[:, j].max()) + 1
                    y = rs.rand(len(w)) < alpha * K / (cnt + alpha * K)
                    x = np.where(y, rs.randint(0, K, len(w)), x)
                out[w, j] = x
                continue
            cs = np.r_[0, np.cumsum(v)]
            c2 = np.r_[0, np.cumsum((v - v.mean()) ** 2)]
            cm = np.r_[0, np.cumsum(v - v.mean())]
            mu = (cm[b] - cm[a]) / cnt
            va = (c2[b] - c2[a]) / cnt - mu**2
            mu = mu + v.mean()
            sd = np.sqrt(np.maximum(va * cnt / np.maximum(cnt - 1, 1), 0))
            st = np.unique(np.r_[a])
            mn = dict(zip(st, np.minimum.reduceat(v, st)[:])) if 0 else None
            ua, ix = np.unique(a, return_inverse=True)
            ub = b[np.unique(a, return_index=True)[1]]
            lmin = np.array([v[x:y].min() for x, y in zip(ua, ub)])[ix]
            lmax = np.array([v[x:y].max() for x, y in zip(ua, ub)])[ix]
            if fb == 'split':
                l_, h_ = lo[tg, j], hi[tg, j]
            elif fb == 'local':
                l_, h_ = lmin, lmax
            elif fb == 'global':
                l_, h_ = np.maximum(lo[tg, j], G0[j]), np.minimum(hi[tg, j], G1[j])
            else:
                l_, h_ = np.full(len(w), -np.inf), np.full(len(w), np.inf)
            if dist == 'unif':
                x = lmin + (lmax - lmin) * rs.rand(len(w))
            elif dist == 'kde':
                x = v[a + (rs.rand(len(w)) * cnt).astype(int)] + rs.randn(len(w)) * 1.06 * sd * cnt**-0.2
            else:
                S = np.where(sd > 0, sd * cw, 1e-9)
                p0, p1 = ndtr((l_ - mu) / S), ndtr((h_ - mu) / S)
                u = p0 + (p1 - p0) * rs.rand(len(w))
                x = mu + S * ndtri(np.clip(u, 1e-12, 1 - 1e-12))
                x = np.where(
                    sd > 0,
                    np.clip(x, np.where(np.isfinite(l_), l_, -np.inf), np.where(np.isfinite(h_), h_, np.inf)),
                    mu,
                )
            out[w, j] = np.clip(x, G0[j], G1[j]) if clip else x
    S = pd.DataFrame({c: out[:, j] for j, c in enumerate(num)})
    for i, c in enumerate(cat):
        S[c] = np.asarray(fac[c][1])[out[:, len(num) + i].astype(int)]
    return S[cols]
