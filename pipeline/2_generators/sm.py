import numpy as np, pandas as pd
from sklearn.neighbors import NearestNeighbors


def sm(A, num, cat, n, rs, k=5, space='std+cat', catw=0.7, lam='row', catmode='thr', scale='std', lamr=None):
    X = A[num].values.astype(float)
    if scale == 'std':
        X = (X - X.mean(0)) / (X.std(0) + 1e-9)
    elif scale == 'mm':
        X = (X - X.min(0)) / (np.ptp(X, axis=0) + 1e-9)
    elif scale == 'rank':
        X = np.argsort(np.argsort(X, 0), 0) / len(X) * 3.46
    parts = [X]
    if 'cat' in space:
        w = np.median(X.std(0)) / np.sqrt(2) * 1.0 if catw == 'nc' else catw
        parts += [pd.get_dummies(A[c]).values.astype(float) * w for c in cat]
    if space == 'code':
        parts += [pd.factorize(A[c])[0][:, None].astype(float) for c in cat]
    if space == 'codestd':
        parts += [
            ((lambda z: (z - z.mean()) / (z.std() + 1e-9))(pd.factorize(A[c], sort=True)[0].astype(float)))[
                :, None
            ]
            for c in cat
        ]
    E = np.hstack(parts)
    idx = NearestNeighbors(n_neighbors=k + 1).fit(E).kneighbors(E)[1]
    b = rs.randint(0, len(A), n)
    j = idx[b, 1 + rs.randint(0, k, n)]
    L = rs.rand(n) if lamr is None else rs.uniform(*lamr, n)
    S = {}
    for c in num:
        l = L if lam == 'row' else rs.rand(n)
        u, v = A[c].values[b], A[c].values[j]
        S[c] = u + l * (v - u)
    for c in cat:
        u, v = A[c].values[b], A[c].values[j]
        if catmode == 'thr':
            S[c] = np.where(L < 0.5, u, v)
        elif catmode == 'rand':
            S[c] = np.where(rs.rand(n) < 0.5, u, v)
        elif catmode == 'coin':
            S[c] = np.where(np.random.RandomState(int(L[0] * 1e9) % 2**31).rand(n) < 0.5, u, v)
        elif catmode == 'lam':
            S[c] = np.where(rs.rand(n) < L, v, u)
        elif catmode == 'base':
            S[c] = u
        elif catmode == 'nb':
            S[c] = v
        elif catmode == 'mode':
            code, lv = pd.factorize(A[c])
            m = np.stack([(code[idx[b, 1:]] == q).sum(1) for q in range(len(lv))], 1)
            S[c] = np.asarray(lv)[(m + rs.rand(*m.shape) * 0.01).argmax(1)]
        elif catmode == 'interp':
            lv = np.sort(A[c].unique())
            mp = {v_: i for i, v_ in enumerate(lv)}
            cu = np.array([mp[x] for x in u])
            cv = np.array([mp[x] for x in v])
            S[c] = lv[np.clip(np.round(cu + L * (cv - cu)), 0, len(lv) - 1).astype(int)]
    return pd.DataFrame(S)


def knnswap(A, num, cat, n, rs, k=5, p=1.0, catw=1.2, base=True):
    """Every cell is copied from a random row of the neighbourhood of a base row (kNN hot deck / MUNGE without noise)."""
    X = A[num].values.astype(float)
    X = (X - X.mean(0)) / (X.std(0) + 1e-9)
    E = np.hstack([X] + [pd.get_dummies(A[c]).values.astype(float) * catw for c in cat])
    idx = NearestNeighbors(n_neighbors=k + 1).fit(E).kneighbors(E)[1]
    b = rs.randint(0, len(A), n)
    S = {}
    for c in num + cat:
        j = idx[b, rs.randint(0 if base else 1, k + 1, n)]
        j = np.where(rs.rand(n) < p, j, b)
        S[c] = A[c].values[j]
    return pd.DataFrame(S)


def mlogit(A, num, cat, n, rs, leaf=5, order='rand', C=1.0, pmm=False):
    """Sequential model: categories by multinomial logistic regression on the previous columns, numerics by a tree with leaf donors (or predictive mean matching, 5 donors)."""
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.tree import DecisionTreeRegressor

    cols = list(num + cat)
    cols = [cols[i] for i in rs.permutation(len(cols))] if order == 'rand' else sorted(cols)
    S = {}
    enc = lambda D, done: np.hstack(
        [np.zeros((len(D), 1))]
        + [
            (
                ((D[c].astype(float) - A[c].mean()) / (A[c].std() + 1e-9)).values[:, None]
                if c in num
                else (D[c].astype(str).values[:, None] == np.unique(A[c].astype(str))[None]).astype(float)
            )
            for c in done
        ]
    )
    for i, c in enumerate(cols):
        if i == 0:
            S[c] = A[c].values[rs.randint(0, len(A), n)]
            continue
        XA, XS = enc(A, cols[:i]), enc(pd.DataFrame(S), cols[:i])
        if c in cat:
            m = LogisticRegression(C=C, max_iter=300).fit(XA, A[c].astype(str))
            P = m.predict_proba(XS)
            S[c] = m.classes_[(P.cumsum(1) > rs.rand(n)[:, None]).argmax(1)]
        elif pmm:
            m = Ridge(1e-3).fit(XA, A[c])
            a, s = m.predict(XA), m.predict(XS)
            o = np.argsort(a)
            pos = np.searchsorted(a[o], s)
            q = np.clip(pos[:, None] + np.arange(-5, 5), 0, len(a) - 1)
            d = np.abs(a[o][q] - s[:, None])
            near = np.argsort(d, 1)[:, :5]
            S[c] = A[c].values[o[q[np.arange(n), near[np.arange(n), rs.randint(0, 5, n)]]]]
        else:
            m = DecisionTreeRegressor(min_samples_leaf=leaf, random_state=int(rs.randint(1 << 30))).fit(
                XA, A[c]
            )
            la, ls = m.apply(XA), m.apply(XS)
            o = np.argsort(la, kind='stable')
            lo, hi = np.searchsorted(la[o], ls, 'left'), np.searchsorted(la[o], ls, 'right')
            S[c] = A[c].values[o[lo + (rs.rand(n) * (hi - lo)).astype(int)]]
    return pd.DataFrame(S)
