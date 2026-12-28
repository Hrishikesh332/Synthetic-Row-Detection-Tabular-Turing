"""Sequential donor trees that see only some of the earlier columns.  par: None all, ('rand',m) m random earlier columns, ('last',m) the m columns visited before, ('mi',m) the m earlier columns with the strongest dependence, ('frac',p) a random share p
reg=True: categories are handled as ordered codes (regression on the code); eps=(en,ec): share of numeric / categorical cells replaced by a value of a random row (after the tree, used further on); 'sqrt' etc. = features per split of a single tree"""

import numpy as np, pandas as pd
from sklearn.tree import (
    DecisionTreeClassifier,
    DecisionTreeRegressor,
    ExtraTreeClassifier,
    ExtraTreeRegressor,
)


def dep(a, ia, b, ib, rs):
    """normalised mutual information of two columns on at most 12 quantile classes"""

    def cl(x, n):
        x = np.asarray(x, float)
        return (
            pd.factorize(x)[0]
            if not n
            else np.searchsorted(np.unique(np.quantile(x, np.linspace(0, 1, 9)[1:-1])), x, 'right')
        )

    T = pd.crosstab(cl(a, ia), cl(b, ib)).values.astype(float)
    p = T / T.sum()
    e = np.outer(p.sum(1), p.sum(0))
    w = p > 0
    h = lambda q: -(q[q > 0] * np.log(q[q > 0])).sum()
    return (p[w] * np.log(p[w] / e[w])).sum() / max(min(h(p.sum(1)), h(p.sum(0))), 1e-9)


def seqp(
    A,
    num,
    cat,
    n,
    rs,
    order='rand',
    leaf=5,
    leafc=None,
    enc='onehot',
    depth=None,
    mfn=None,
    mfc=None,
    par=None,
    reg=False,
    eps=(0.0, 0.0),
    extra=False,
    split=2,
    boot=False,
    first=None,
    firstc=None,
    mln=None,
    cp=0.0,
    pl=0.0,
    crit=None,
):
    cols = [c for c in A.columns if c in num or c in cat]
    cols = list(rs.permutation(cols)) if order == 'rand' else cols
    A = A.iloc[rs.randint(0, len(A), len(A))].reset_index(drop=True) if boot else A.reset_index(drop=True)
    m = len(A)
    code = {c: {v: i for i, v in enumerate(sorted(A[c].astype(str).unique()))} for c in cat}
    cod = lambda c, v: (
        np.asarray(v).astype(float)
        if c in num
        else pd.Series(np.asarray(v).astype(str)).map(code[c]).values.astype(float)
    )

    def E(c, v):
        y = cod(c, v)
        return y[:, None] if c in num or enc != 'onehot' or reg else np.eye(len(code[c]))[y.astype(int)]

    Y = {c: cod(c, A[c].values) for c in cols}
    XA = {c: E(c, A[c].values) for c in cols}
    S, XS = {}, {}
    D = {}
    for q, c in enumerate(cols):
        if q == 0:
            pick = rs.randint(0, m, n)
        else:
            pv = cols[:q]
            if par is None:
                use = pv
            elif par[0] == 'rand':
                use = list(rs.permutation(pv)[: par[1]])
            elif par[0] == 'frac':
                use = list(rs.permutation(pv)[: max(int(round(par[1] * q)), 1)])
            elif par[0] == 'last':
                use = pv[-par[1] :]
            elif par[0] == 'mi':
                sc = []
                for p in pv:
                    k = (min(p, c), max(p, c))
                    if k not in D:
                        D[k] = dep(Y[k[0]], k[0] in num, Y[k[1]], k[1] in num, rs)
                    sc.append(D[k])
                use = [pv[i] for i in np.argsort(sc)[::-1][: par[1]]]
            Z = np.hstack([XA[p] for p in use])
            W = np.hstack([XS[p] for p in use])
            r = c in num or reg
            ml = leaf if c in num else (leafc or leaf)
            C = (
                (ExtraTreeRegressor if extra else DecisionTreeRegressor)
                if r
                else (ExtraTreeClassifier if extra else DecisionTreeClassifier)
            )
            y_ = (Y[c] - Y[c].mean()) / (Y[c].std() + 1e-12) if r else Y[c]
            imp = 1.0 if r else 1 - ((np.bincount(Y[c].astype(int)) / m) ** 2).sum()
            ml = max(int(round(pl * m)), 1) if pl else ml
            T = C(
                min_samples_leaf=ml,
                min_samples_split=split,
                max_depth=depth,
                max_leaf_nodes=mln,
                min_impurity_decrease=cp * imp,
                max_features=mfn if c in num else mfc,
                random_state=int(rs.randint(1 << 30)),
                **({'criterion': crit} if crit and not r else {})
            ).fit(Z, y_)
            la, ls = T.apply(Z), T.apply(W)
            o = np.argsort(la, kind='stable')
            g = la[o]
            lo, hi = np.searchsorted(g, ls, 'left'), np.searchsorted(g, ls, 'right')
            pick = o[lo + (rs.rand(n) * (hi - lo)).astype(int)]
        e = eps[0] if c in num else eps[1]
        if e:
            pick = np.where(rs.rand(n) < e, rs.randint(0, m, n), pick)
        S[c] = A[c].values[pick]
        XS[c] = XA[c][pick]
    return pd.DataFrame(S)[[c for c in A.columns if c in S]]


def pmm2(
    A,
    num,
    cat,
    n,
    rs,
    model=('rf', 30, 5, 1.0),
    k=5,
    cmodel=None,
    order='rand',
    hard=False,
    noise=0.0,
    ctemp=1.0,
    enc='onehot',
    mix=0.0,
    iters=0,
    start='seq',
    cpm=0,
):
    """sequential predictive mean matching: a model predicts the number, the value is copied from one of the k real rows with the nearest predictions (k=0: nearest real value to prediction + residual of a random row); categories drawn from the class probabilities of cmodel"""
    from sklearn.ensemble import (
        RandomForestRegressor,
        RandomForestClassifier,
        HistGradientBoostingRegressor,
        HistGradientBoostingClassifier,
        ExtraTreesRegressor,
        ExtraTreesClassifier,
        GradientBoostingRegressor,
    )
    from sklearn.neighbors import KNeighborsRegressor, KNeighborsClassifier

    cols = [c for c in A.columns if c in num or c in cat]
    cols = list(rs.permutation(cols)) if order == 'rand' else cols
    A = A.reset_index(drop=True)
    m = len(A)
    code = {c: {v: i for i, v in enumerate(sorted(A[c].astype(str).unique()))} for c in cat}
    cmodel = cmodel or model
    Y = {c: (A[c].values.astype(float) if c in num else A[c].astype(str).map(code[c]).values) for c in cols}
    XA = {
        c: (
            ((Y[c] - Y[c].mean()) / (Y[c].std() + 1e-9))[:, None]
            if c in num
            else (np.eye(len(code[c]))[Y[c]] if enc == 'onehot' else Y[c][:, None].astype(float))
        )
        for c in cols
    }
    S, XS = {}, {}

    def mk(q, r):
        s = int(rs.randint(1 << 30))
        a = q[0]
        if a == 'rf':
            return (RandomForestRegressor if r else RandomForestClassifier)(
                q[1],
                min_samples_leaf=q[2],
                max_features=q[3] if r or len(q) < 5 else q[4],
                random_state=s,
                n_jobs=1,
            )
        if a == 'tree':
            return (DecisionTreeRegressor if r else DecisionTreeClassifier)(
                min_samples_leaf=q[1], random_state=s
            )
        if a == 'hgb':
            return (HistGradientBoostingRegressor if r else HistGradientBoostingClassifier)(
                max_iter=q[1], learning_rate=q[2], min_samples_leaf=q[3], random_state=s, early_stopping=False
            )
        if a == 'lgb':
            import lightgbm as L

            return (L.LGBMRegressor if r else L.LGBMClassifier)(
                n_estimators=q[1],
                learning_rate=q[2],
                min_child_samples=q[3],
                num_leaves=q[4],
                random_state=s,
                n_jobs=1,
                verbose=-1,
            )
        if a == 'lrf':
            import lightgbm as L

            return (L.LGBMRegressor if r else L.LGBMClassifier)(
                boosting_type='rf',
                n_estimators=q[1],
                max_depth=q[3],
                num_leaves=128,
                min_child_samples=q[2],
                subsample=0.632,
                subsample_freq=1,
                colsample_bynode=q[4],
                min_split_gain=0.0,
                min_child_weight=0.01,
                random_state=s,
                n_jobs=1,
                verbose=-1,
            )
        if a == 'knn':
            return (KNeighborsRegressor if r else KNeighborsClassifier)(q[1], n_jobs=1)

    plan = [(c, cols[:q]) for q, c in enumerate(cols)] if start == 'seq' else []
    if start != 'seq':
        r0 = rs.randint(0, m, n)
        for c in cols:
            p_ = rs.randint(0, m, n) if start == 'ind' else r0
            S[c] = A[c].values[p_]
            XS[c] = XA[c][p_]
    plan += [(c, [p for p in cols if p != c]) for _ in range(iters) for c in cols]
    for c, pv in plan:
        if not pv:
            pick = rs.randint(0, m, n)
        else:
            Z = np.hstack([XA[p] for p in pv])
            W = np.hstack([XS[p] for p in pv])
            if c in num:
                mo = mk(model, True).fit(Z, Y[c])
                a, b = mo.predict(Z), mo.predict(W)
                o = np.argsort(a + 1e-12 * rs.rand(m) * (np.ptp(a) + 1))
                if k == 0:
                    v = b + (Y[c] - a)[rs.randint(0, m, n)]
                    s_ = np.argsort(Y[c], kind='stable')
                    i = np.searchsorted(Y[c][s_], v).clip(1, m - 1)
                    pick = np.where(np.abs(Y[c][s_[i]] - v) < np.abs(Y[c][s_[i - 1]] - v), s_[i], s_[i - 1])
                else:
                    ro = rs.permutation(m)
                    ar = a[ro]
                    pick = np.empty(n, int)
                    K_ = min(k, m)
                    for u in range(0, n, 512):
                        D = np.abs(ar[None] - b[u : u + 512, None]).astype(np.float64)
                        D += rs.rand(*D.shape) * 1e-9 * (np.ptp(a) + 1e-12)
                        w = np.argpartition(D, K_ - 1, 1)[:, :K_]
                        pick[u : u + 512] = ro[w[np.arange(len(w)), rs.randint(0, K_, len(w))]]
            else:
                if len(np.unique(Y[c])) < 2:
                    pick = rs.randint(0, m, n)
                else:
                    mo = mk(cmodel, False).fit(Z, Y[c])
                    p = mo.predict_proba(W)
                    if cpm:
                        L = lambda q: np.log(q.clip(1e-3, 1 - 1e-3) / (1 - q.clip(1e-3, 1 - 1e-3)))
                        a_, b_ = L(mo.predict_proba(Z)), L(p)
                        ro = rs.permutation(m)
                        pick = np.empty(n, int)
                        K_ = min(cpm, m)
                        for u in range(0, n, 512):
                            D = ((a_[ro][None] - b_[u : u + 512, None]) ** 2).sum(2)
                            D += rs.rand(*D.shape) * 1e-9
                            w = np.argpartition(D, K_ - 1, 1)[:, :K_]
                            pick[u : u + 512] = ro[w[np.arange(len(w)), rs.randint(0, K_, len(w))]]
                        S[c] = A[c].values[pick]
                        XS[c] = XA[c][pick]
                        continue
                    if ctemp != 1:
                        p = p ** (1 / ctemp)
                        p /= p.sum(1, keepdims=True)
                    if mix:
                        p = (1 - mix) * p + mix * (np.bincount(Y[c], minlength=len(code[c])) / m)[mo.classes_]
                    z = mo.classes_[(p.cumsum(1) > rs.rand(n, 1) * p.sum(1, keepdims=True)).argmax(1)]
                    by = {v: np.where(Y[c] == v)[0] for v in np.unique(z)}
                    pick = np.array([by[v][rs.randint(len(by[v]))] for v in z])
        S[c] = A[c].values[pick]
        XS[c] = XA[c][pick]
    return pd.DataFrame(S)[[c for c in A.columns if c in S]]
