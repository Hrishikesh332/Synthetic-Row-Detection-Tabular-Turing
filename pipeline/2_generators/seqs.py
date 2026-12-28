"""Sequential donor models with the choices a library might have made."""

import numpy as np, pandas as pd
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor


def seq(
    A,
    num,
    cat,
    n,
    rs,
    order='nat',
    leaf=5,
    leafc=None,
    enc='code',
    depth=None,
    boot=False,
    trees=1,
    smc=0.0,
    prob=False,
    crit=None,
    feats=None,
    mfn=None,
    mfc=None,
    avg=False,
    tk=None,
    cp=0.0,
):
    cols = [c for c in A.columns if c in num or c in cat] if feats is None else feats
    if order == 'rand':
        cols = list(rs.permutation(cols))
    elif order == 'rev':
        cols = cols[::-1]
    elif order == 'catfirst':
        cols = [c for c in cols if c in cat] + [c for c in cols if c in num]
    elif order == 'numfirst':
        cols = [c for c in cols if c in num] + [c for c in cols if c in cat]
    A = A.iloc[rs.randint(0, len(A), len(A))].reset_index(drop=True) if boot else A.reset_index(drop=True)
    m = len(A)
    code = {}
    for c in cat:
        lv = sorted(A[c].astype(str).unique())
        code[c] = {v: i for i, v in enumerate(lv)}

    def E(D, c):
        if c in num:
            return D[c].values.astype(float)[:, None]
        k = D[c].astype(str).map(code[c]).values.astype(int)
        return np.eye(len(code[c]))[k] if enc == 'onehot' else k[:, None].astype(float)

    S = {cols[0]: A[cols[0]].values[rs.randint(0, m, n)]}
    XA = E(A, cols[0])
    XS = E(pd.DataFrame(S), cols[0])
    for c in cols[1:]:
        y = A[c].values.astype(float) if c in num else A[c].astype(str).map(code[c]).values
        ml = (leafc or leaf) if c in cat else leaf
        sd = int(rs.randint(1 << 30))
        if trees == 1:
            kx = dict(tk or {})
            (
                kx.update(
                    ccp_alpha=cp * (y.var() if c in num else 1 - (np.bincount(y) / len(y)).__pow__(2).sum())
                )
                if cp
                else None
            )
            T = (DecisionTreeRegressor if c in num else DecisionTreeClassifier)(
                **{
                    **dict(
                        min_samples_leaf=ml,
                        max_depth=depth,
                        random_state=sd,
                        max_features=mfn if c in num else mfc,
                    ),
                    **kx,
                }
            ).fit(XA, y)
            la, ls = T.apply(XA)[:, None], T.apply(XS)[:, None]
        else:
            T = (RandomForestRegressor if c in num else RandomForestClassifier)(
                trees,
                min_samples_leaf=ml,
                max_depth=depth,
                random_state=sd,
                max_features=(mfc or 'sqrt') if c in cat else (mfn or 1 / 3),
                n_jobs=1,
            ).fit(XA, y)
            la, ls = T.apply(XA), T.apply(XS)
        if avg and c in cat:
            p = T.predict_proba(XS)
            k = (p.cumsum(1) > rs.rand(n, 1) * p.sum(1, keepdims=True)).argmax(1)
            inv = {i: v for v, i in code[c].items()}
            S[c] = np.array([inv[i] for i in T.classes_[k]], dtype=object)
            XA = np.hstack([XA, E(A, c)])
            XS = np.hstack([XS, E(pd.DataFrame({c: S[c]}), c)])
            continue
        k = rs.randint(0, la.shape[1], n)
        pick = np.zeros(n, int)
        for j in range(la.shape[1]):
            w = np.where(k == j)[0]
            if not len(w):
                continue
            o = np.argsort(la[:, j], kind='stable')
            q = la[o, j]
            lo = np.searchsorted(q, ls[w, j], 'left')
            hi = np.searchsorted(q, ls[w, j], 'right')
            pick[w] = o[lo + (rs.rand(len(w)) * (hi - lo)).astype(int)]
        if smc and c in cat:
            z = rs.rand(n) < smc
            pick = np.where(z, rs.randint(0, m, n), pick)
        S[c] = A[c].values[pick]
        XA = np.hstack([XA, E(A, c)])
        XS = np.hstack([XS, E(pd.DataFrame({c: S[c]}), c)])
    return pd.DataFrame(S)[[c for c in A.columns if c in S]]
