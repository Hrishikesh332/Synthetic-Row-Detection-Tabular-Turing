"""Donor models that are not sequential: clusters, forest leaves, neighbourhoods, Gibbs sweeps, swap noise. Every cell is copied from a real row."""

import numpy as np, pandas as pd
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors
from seqx import enc, pick


def mat(A, num, cat, rs, w=1.0):
    X, M = enc(A, num, cat, rs)
    Z = []
    for j, c in enumerate(A.columns):
        Z.append(
            ((X[:, j] - X[:, j].mean()) / (X[:, j].std() + 1e-9))[:, None]
            if c in num
            else np.eye(int(X[:, j].max()) + 1)[X[:, j].astype(int)] * w
        )
    return X, np.hstack(Z)


def out(A, don):
    return pd.DataFrame({c: A[c].values[don[:, j]] for j, c in enumerate(A.columns)})


def cluster(A, num, cat, n, rs, K=20, w=1.0):
    """k-means on standardised numbers and one-hot categories, every column drawn independently from the rows of the cluster"""
    A = A.reset_index(drop=True)
    m = len(A)
    X, Z = mat(A, num, cat, rs, w)
    K = min(K, m // 5)
    l = KMeans(K, n_init=2, random_state=int(rs.randint(1 << 30))).fit_predict(Z)
    s = l[rs.randint(0, m, n)]
    return out(A, np.column_stack([pick(l, s, rs) for _ in A.columns]))


def leafmix(A, num, cat, n, rs, leaf=5, trees=20, mf='sqrt', rounds=1, depth=None):
    """forest of real rows against independently shuffled rows (as in ARF); a tree and a leaf (by its real rows), then every column independently from the real rows of the leaf"""
    A = A.reset_index(drop=True)
    m = len(A)
    X, _ = enc(A, num, cat, rs)
    S = np.column_stack([X[rs.randint(0, m, m), j] for j in range(X.shape[1])])
    for r in range(rounds):
        F = RandomForestClassifier(
            trees,
            min_samples_leaf=leaf,
            max_features=mf,
            max_depth=depth,
            random_state=int(rs.randint(1 << 30)),
            n_jobs=1,
        ).fit(np.vstack([X, S]), np.r_[np.ones(m), np.zeros(m)])
        L = F.apply(X)
        if r < rounds - 1:
            k = rs.randint(0, trees, m)
            q = L[rs.randint(0, m, m), k]
            S = np.empty_like(X)
        if r < rounds - 1:
            for i in range(trees):
                w = k == i
                if w.any():
                    for j in range(X.shape[1]):
                        S[w, j] = X[pick(L[:, i], q[w], rs), j]
    k = rs.randint(0, trees, n)
    q = L[rs.randint(0, m, n), k]
    don = np.zeros((n, X.shape[1]), int)
    for i in range(trees):
        w = k == i
        if w.any():
            for j in range(X.shape[1]):
                don[w, j] = pick(L[:, i], q[w], rs)
    return out(A, don)


def nbx(A, num, cat, n, rs, k=5, self_=0.0, w=1.0):
    """a seed row; every cell from a random one of its k nearest rows (or, with probability self_, from the seed itself)"""
    A = A.reset_index(drop=True)
    m = len(A)
    X, Z = mat(A, num, cat, rs, w)
    I = NearestNeighbors(n_neighbors=k + 1).fit(Z).kneighbors(Z, return_distance=False)
    s = rs.randint(0, m, n)
    d = X.shape[1]
    don = I[s[:, None], rs.randint(0, k + 1, (n, d))]
    don = np.where(rs.rand(n, d) < self_, s[:, None], don)
    return out(A, don)


def swap(A, num, cat, n, rs, p=0.2, pc=None, leafp=0.0):
    """a real row, a share p of the cells replaced by the value of a random real row"""
    A = A.reset_index(drop=True)
    m = len(A)
    d = A.shape[1]
    s = rs.randint(0, m, n)
    P = np.array([p if c in num or pc is None else pc for c in A.columns])
    don = np.where(rs.rand(n, d) < P, rs.randint(0, m, (n, d)), s[:, None])
    return out(A, don)


def gibbs(A, num, cat, n, rs, leaf=5, sweeps=1, start='indep', mf=None, leafc=None, order='nat'):
    """every column redrawn from the leaf of a tree on ALL other columns, sweeps times, starting from independent draws, from a real row, or from a sequential pass"""
    A = A.reset_index(drop=True)
    m = len(A)
    X, _ = enc(A, num, cat, rs)
    d = X.shape[1]
    cols = list(A.columns)
    don = rs.randint(0, m, (n, d)) if start == 'indep' else np.repeat(rs.randint(0, m, n)[:, None], d, 1)
    S = np.column_stack([X[don[:, j], j] for j in range(d)])
    T = {}
    od = np.arange(d) if order == 'nat' else rs.permutation(d)
    for r in range(sweeps):
        for j in od:
            pr = [i for i in range(d) if i != j]
            if j not in T:
                isn = cols[j] in num
                T[j] = (DecisionTreeRegressor if isn else DecisionTreeClassifier)(
                    min_samples_leaf=leaf if isn or leafc is None else leafc,
                    max_features=mf,
                    random_state=int(rs.randint(1 << 30)),
                ).fit(X[:, pr], X[:, j])
            don[:, j] = pick(T[j].apply(X[:, pr]), T[j].apply(S[:, pr]), rs)
            S[:, j] = X[don[:, j], j]
    return out(A, don)


def parseq(A, num, cat, n, rs, K=3, leaf=5, leafc=None, how='top', order='nat', depth=None, q=10, c=0.0):
    """sequential trees where every column sees at most K of the columns before it: the K with most mutual information (top), the K just before it (last) or K random ones (rand); c = redrawn cells per row"""
    from seqx import mi_

    A = A.reset_index(drop=True)
    m = len(A)
    X, _ = enc(A, num, cat, rs)
    d = X.shape[1]
    cols = list(A.columns)
    od = np.arange(d) if order == 'nat' else rs.permutation(d)
    don = np.zeros((n, d), int)
    S = np.zeros((n, d))
    don[:, od[0]] = rs.randint(0, m, n)
    S[:, od[0]] = X[don[:, od[0]], od[0]]
    B = np.zeros(X.shape, int)
    for j in range(d):
        v = X[:, j]
        B[:, j] = np.unique(
            (
                np.searchsorted(np.unique(np.quantile(v, np.linspace(0, 1, q + 1)[1:-1])), v, 'right')
                if cols[j] in num
                else v
            ),
            return_inverse=True,
        )[1]
    for i in range(1, d):
        j, pr = od[i], od[:i]
        if len(pr) > K:
            pr = (
                pr[np.argsort([-mi_(B[:, p], B[:, j]) for p in pr])[:K]]
                if how == 'top'
                else pr[-K:] if how == 'last' else rs.permutation(pr)[:K]
            )
        isn = cols[j] in num
        T = (DecisionTreeRegressor if isn else DecisionTreeClassifier)(
            min_samples_leaf=leaf if isn or leafc is None else leafc,
            max_depth=depth,
            random_state=int(rs.randint(1 << 30)),
        ).fit(X[:, pr], X[:, j])
        don[:, j] = pick(T.apply(X[:, pr]), T.apply(S[:, pr]), rs)
        S[:, j] = X[don[:, j], j]
    if c:
        W = rs.rand(n, d) < c / d
        don = np.where(W, rs.randint(0, m, (n, d)), don)
    return out(A, don)


def corrupt(S, A, rs, c=1.0):
    """every cell redrawn from the whole column with probability c/(number of columns): c odd cells per row on average"""
    S = S.reset_index(drop=True).copy()
    n, d = S.shape
    W = rs.rand(n, d) < c / d
    for j, x in enumerate(S.columns):
        v = S[x].values.copy()
        w = np.where(W[:, j])[0]
        v[w] = A[x].values[rs.randint(0, len(A), len(w))]
        S[x] = v
    return S
