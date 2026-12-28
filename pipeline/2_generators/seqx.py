"""More sequential generators: how could a simple library build rows column by column with values copied from real rows, and lose links between categories?"""

import numpy as np, pandas as pd
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.neighbors import NearestNeighbors


def enc(A, num, cat, rs, how='alpha'):
    X = np.zeros(A.shape)
    M = {}
    for j, c in enumerate(A.columns):
        if c in num:
            X[:, j] = A[c].values.astype(float)
        else:
            v = A[c].astype(str)
            lv = sorted(v.unique()) if how == 'alpha' else list(v.value_counts().index)
            m = {a: i for i, a in enumerate(lv)}
            X[:, j] = v.map(m).values
            M[c] = m
    return X, M


def pick(la, ls, rs):
    """random donor from the same leaf"""
    o = np.argsort(la, kind='stable')
    q = la[o]
    lo = np.searchsorted(q, ls, 'left')
    hi = np.searchsorted(q, ls, 'right')
    return o[lo + (rs.rand(len(ls)) * (hi - lo)).astype(int)]


def treereg(
    A,
    num,
    cat,
    n,
    rs,
    leaf=5,
    order='nat',
    boot=False,
    depth=None,
    par=None,
    catclf=False,
    sm=0.0,
    first='row',
):
    """one regression tree per column on ordinal codes, categories included; par = only the `par` columns with the strongest (mutual) information as predictors"""
    A = A.reset_index(drop=True)
    m = len(A)
    X, _ = enc(A, num, cat, rs)
    d = X.shape[1]
    od = np.arange(d) if order == 'nat' else rs.permutation(d)
    B = rs.randint(0, m, m) if boot else np.arange(m)
    XB = X[B]
    don = np.zeros((n, d), int)
    S = np.zeros((n, d))
    j0 = od[0]
    don[:, j0] = B[rs.randint(0, m, n)]
    S[:, j0] = X[don[:, j0], j0]
    for q in range(1, d):
        j = od[q]
        pr = od[:q]
        T = (DecisionTreeClassifier if catclf and A.columns[j] in cat else DecisionTreeRegressor)(
            min_samples_leaf=leaf, max_depth=depth, random_state=int(rs.randint(1 << 30))
        ).fit(XB[:, pr], XB[:, j])
        don[:, j] = B[pick(T.apply(XB[:, pr]), T.apply(S[:, pr]), rs)]
        S[:, j] = X[don[:, j], j]
    return pd.DataFrame({c: A[c].values[don[:, j]] for j, c in enumerate(A.columns)})


def knnseq(A, num, cat, n, rs, k=5, order='nat', onehot=True, w=1.0):
    """each column copied from one of the k nearest real rows in the space of the columns filled so far"""
    A = A.reset_index(drop=True)
    m = len(A)
    X, M = enc(A, num, cat, rs)
    d = X.shape[1]
    od = np.arange(d) if order == 'nat' else rs.permutation(d)
    Z = []
    for j, c in enumerate(A.columns):
        Z.append(
            ((X[:, j] - X[:, j].mean()) / (X[:, j].std() + 1e-9))[:, None]
            if c in num or not onehot
            else np.eye(int(X[:, j].max()) + 1)[X[:, j].astype(int)] * w
        )
    don = np.zeros((n, d), int)
    don[:, od[0]] = rs.randint(0, m, n)
    for q in range(1, d):
        j = od[q]
        Q = np.hstack([Z[i][don[:, i]] for i in od[:q]])
        P = np.hstack([Z[i] for i in od[:q]])
        ix = (
            NearestNeighbors(n_neighbors=k)
            .fit(P + rs.randn(*P.shape) * 1e-6)
            .kneighbors(Q, return_distance=False)
        )
        don[:, j] = ix[np.arange(n), rs.randint(0, k, n)]
    return pd.DataFrame({c: A[c].values[don[:, j]] for j, c in enumerate(A.columns)})


def pmm(A, num, cat, n, rs, k=5, order='nat', model='tree', iters=0):
    """predictive mean matching: a model predicts the column, the value is copied from one of the k real rows with the nearest predictions; categories: draw from the predicted probabilities. iters>0: chained equations after the first pass"""
    from sklearn.linear_model import Ridge, LogisticRegression
    from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier

    A = A.reset_index(drop=True)
    m = len(A)
    X, M = enc(A, num, cat, rs)
    d = X.shape[1]
    od = np.arange(d) if order == 'nat' else rs.permutation(d)
    c_ = list(A.columns)
    Z = []
    for j, c in enumerate(c_):
        Z.append(
            ((X[:, j] - X[:, j].mean()) / (X[:, j].std() + 1e-9))[:, None]
            if c in num
            else np.eye(int(X[:, j].max()) + 1)[X[:, j].astype(int)]
        )
    don = np.zeros((n, d), int)
    don[:, od[0]] = rs.randint(0, m, n)
    if iters:
        for j in range(d):
            don[:, j] = rs.randint(0, m, n)

    def step(j, pr):
        P, Q = np.hstack([Z[i] for i in pr]), np.hstack([Z[i][don[:, i]] for i in pr])
        sd = int(rs.randint(1 << 30))
        if c_[j] in num:
            mo = (
                Ridge(1.0)
                if model == 'lin'
                else RandomForestRegressor(30, min_samples_leaf=5, random_state=sd)
            )
            mo.fit(P, X[:, j])
            a, b = mo.predict(P), mo.predict(Q)
            o = np.argsort(a)
            i = np.searchsorted(a[o], b)
            w = np.clip(i[:, None] + np.arange(-k, k), 0, m - 1)
            D = np.abs(a[o][w] - b[:, None])
            s = np.argsort(D + 1e-9 * rs.rand(*D.shape), 1)[:, :k]
            r = rs.randint(0, k, n)
            don[:, j] = o[w[np.arange(n), s[np.arange(n), r]]]
        else:
            mo = (
                LogisticRegression(max_iter=300)
                if model == 'lin'
                else RandomForestClassifier(30, min_samples_leaf=5, random_state=sd)
            )
            mo.fit(P, X[:, j])
            p = mo.predict_proba(Q)
            z = mo.classes_[(p.cumsum(1) > rs.rand(n, 1)).argmax(1)].astype(int)
            by = {v: np.where(X[:, j] == v)[0] for v in np.unique(z)}
            don[:, j] = [by[v][rs.randint(len(by[v]))] for v in z]

    if not iters:
        for q in range(1, d):
            step(od[q], od[:q])
    for it in range(iters):
        for j in od:
            step(j, [i for i in range(d) if i != j])
    return pd.DataFrame({c: A[c].values[don[:, j]] for j, c in enumerate(c_)})


def binned(A, num, cat, rs, q, how='quantile'):
    X, M = enc(A, num, cat, rs)
    C = np.zeros(X.shape, int)
    for j, c in enumerate(A.columns):
        if c in num:
            v = X[:, j]
            e = (
                np.unique(np.quantile(v, np.linspace(0, 1, q + 1)[1:-1]))
                if how == 'quantile'
                else np.linspace(v.min(), v.max(), q + 1)[1:-1]
            )
            C[:, j] = np.searchsorted(e, v, 'right')
            C[:, j] = np.unique(C[:, j], return_inverse=True)[1]
        else:
            C[:, j] = X[:, j]
    return C


def decode(A, C, S, rs):
    """a random real value from the same bin (categories: the category itself)"""
    O = {}
    for j, c in enumerate(A.columns):
        by = [np.where(C[:, j] == v)[0] for v in range(C[:, j].max() + 1)]
        v = A[c].values
        O[c] = [v[by[s][rs.randint(len(by[s]))]] for s in S[:, j]]
    return pd.DataFrame(O)


def seqbin(
    A, num, cat, n, rs, q=10, leaf=5, depth=None, trees=1, mf=None, order='nat', how='quantile', avg=False
):
    """numbers cut into q bins, every column drawn from a classification tree / forest on the codes of the columns before it, numbers read back as a random real value of the bin"""
    from sklearn.ensemble import RandomForestClassifier

    A = A.reset_index(drop=True)
    m = len(A)
    C = binned(A, num, cat, rs, q, how)
    d = C.shape[1]
    od = np.arange(d) if order == 'nat' else rs.permutation(d)
    S = np.zeros((n, d), int)
    S[:, od[0]] = C[rs.randint(0, m, n), od[0]]
    for i in range(1, d):
        j, pr = od[i], od[:i]
        sd = int(rs.randint(1 << 30))
        if trees == 1:
            T = DecisionTreeClassifier(
                min_samples_leaf=leaf, max_depth=depth, max_features=mf, random_state=sd
            ).fit(C[:, pr], C[:, j])
            S[:, j] = C[pick(T.apply(C[:, pr]), T.apply(S[:, pr]), rs), j]
        else:
            T = RandomForestClassifier(
                trees, min_samples_leaf=leaf, max_depth=depth, max_features=mf or 'sqrt', random_state=sd
            ).fit(C[:, pr], C[:, j])
            p = T.predict_proba(S[:, pr])
            S[:, j] = T.classes_[(p.cumsum(1) > rs.rand(n, 1) * p.sum(1, keepdims=True)).argmax(1)]
    return decode(A, C, S, rs)


def mi_(a, b):
    J = np.zeros((a.max() + 1, b.max() + 1))
    np.add.at(J, (a, b), 1)
    J /= J.sum()
    E = J.sum(1, keepdims=True) @ J.sum(0, keepdims=True)
    k = J > 0
    return (J[k] * np.log(J[k] / E[k])).sum()


def bn(A, num, cat, n, rs, q=10, par=1, alpha=0.0, order='tree', how='quantile'):
    """Bayesian network on binned data: order='tree' = Chow-Liu tree; otherwise every column gets the `par` earlier columns (natural or random order) with the most information; alpha = pseudo-counts"""
    A = A.reset_index(drop=True)
    m = len(A)
    C = binned(A, num, cat, rs, q, how)
    d = C.shape[1]
    M = np.zeros((d, d))
    for i in range(d):
        for j in range(i):
            M[i, j] = M[j, i] = mi_(C[:, i], C[:, j])
    P = {}
    if order == 'tree':
        r = int(rs.randint(d))
        done = [r]
        P[r] = []
        while len(done) < d:
            rest = [j for j in range(d) if j not in P]
            a, b = max(((i, j) for i in done for j in rest), key=lambda z: M[z])
            P[b] = [a]
            done.append(b)
    else:
        done = list(np.arange(d) if order == 'nat' else rs.permutation(d))
        for i, j in enumerate(done):
            P[j] = sorted(done[:i], key=lambda z: -M[z, j])[:par]
    S = np.zeros((n, d), int)
    K = C.max(0) + 1
    for j in done:
        base = np.bincount(C[:, j], minlength=K[j]) / m
        if not P[j]:
            S[:, j] = rs.choice(K[j], n, p=base)
            continue
        key = lambda Z: sum(
            Z[:, p].astype(np.int64) * int(np.prod([K[x] for x in P[j][:i]])) for i, p in enumerate(P[j])
        )
        kc, ks = key(C), key(S)
        for v in np.unique(ks):
            w = ks == v
            c = np.bincount(C[kc == v, j], minlength=K[j]).astype(float)
            c = c + alpha
            c = c / c.sum() if c.sum() > 0 else base
            S[w, j] = rs.choice(K[j], w.sum(), p=c)
    return decode(A, C, S, rs)


def seq2(
    A,
    num,
    cat,
    n,
    rs,
    nk=dict(trees=10, leaf=1, mf=1 / 3),
    ck=dict(trees=1, leaf=5, mf=None),
    smc=0.0,
    smn=0.0,
    order='nat',
    win=0.0,
):
    """sequential donors with separate settings for numeric and categorical targets; smc / smn = share of cells redrawn from the whole column; win = the donor is replaced by a real value within +-win of the ranks"""
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

    A = A.reset_index(drop=True)
    m = len(A)
    X, _ = enc(A, num, cat, rs)
    d = X.shape[1]
    od = np.arange(d) if order == 'nat' else rs.permutation(d)
    don = np.zeros((n, d), int)
    S = np.zeros((n, d))
    cols = list(A.columns)
    don[:, od[0]] = rs.randint(0, m, n)
    S[:, od[0]] = X[don[:, od[0]], od[0]]
    for q in range(1, d):
        j = od[q]
        pr = od[:q]
        isn = cols[j] in num
        K = nk if isn else ck
        sd = int(rs.randint(1 << 30))
        P, Q = X[:, pr], S[:, pr]
        if K['trees'] == 1:
            T = (DecisionTreeRegressor if isn else DecisionTreeClassifier)(
                min_samples_leaf=K['leaf'], max_features=K['mf'], max_depth=K.get('depth'), random_state=sd
            ).fit(P, X[:, j])
            la, ls = T.apply(P)[:, None], T.apply(Q)[:, None]
        else:
            T = (RandomForestRegressor if isn else RandomForestClassifier)(
                K['trees'],
                min_samples_leaf=K['leaf'],
                max_features=K['mf'] or 1.0,
                max_depth=K.get('depth'),
                bootstrap=K.get('boot', True),
                random_state=sd,
                n_jobs=1,
            ).fit(P, X[:, j])
            la, ls = T.apply(P), T.apply(Q)
        k = rs.randint(0, la.shape[1], n)
        p = np.zeros(n, int)
        for i in range(la.shape[1]):
            w = np.where(k == i)[0]
            if len(w):
                p[w] = pick(la[:, i], ls[w, i], rs)
        if win and isn:
            o = np.argsort(X[:, j], kind='stable')
            pos = np.empty(m, int)
            pos[o] = np.arange(m)
            p = o[(pos[p] + np.round(rs.randn(n) * win * m).astype(int)).clip(0, m - 1)]
        s = smn if isn else smc
        if s:
            z = rs.rand(n) < s
            p = np.where(z, rs.randint(0, m, n), p)
        don[:, j] = p
        S[:, j] = X[p, j]
    return pd.DataFrame({c: A[c].values[don[:, j]] for j, c in enumerate(cols)})
