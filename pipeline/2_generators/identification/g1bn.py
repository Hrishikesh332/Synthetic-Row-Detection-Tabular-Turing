"""Which model on binned data gave the G1 rows?  Log density of the labelled rows (bins, ratio to the marginal; within a bin nothing is used) under: chain of boosted trees / forests on bins or raw inputs, Chow-Liu tree, Bayesian networks with up to k parents (greedy, BIC or BDeu), for several numbers of quantile bins.  Control: held-out real rows, G4.
python g1bn.py TABLES GEN BINS MODELS"""

import sys, os, zlib

sys.path.insert(0, '.')
import numpy as np, pandas as pd, warnings

warnings.filterwarnings('ignore')
from common_i import load


def codes(t, g, B, strat='q'):
    tr, te, feats, num, cat = load(t)
    D = tr[tr.label == 'real'].reset_index(drop=True)
    hold = np.random.RandomState(0).permutation(len(D)) < 200
    L = D[hold].reset_index(drop=True) if g == 'real' else tr[tr.label == g].reset_index(drop=True)
    D = D[~hold].reset_index(drop=True)
    X, Q, Y, W, K = [], [], [], [], []
    for c in feats:
        if c in num:
            v, w = D[c].values.astype(float), L[c].values.astype(float)
            e = (
                np.unique(np.quantile(v, np.linspace(0, 1, B + 1)[1:-1]))
                if strat == 'q'
                else np.linspace(v.min(), v.max(), B + 1)[1:-1]
            )
            X.append(v)
            Q.append(w)
            Y.append(np.searchsorted(e, v, 'right'))
            W.append(np.searchsorted(e, w, 'right'))
            K.append(len(e) + 1)
        else:
            lv = {a: i for i, a in enumerate(sorted(pd.concat([D[c], L[c]]).astype(str).unique()))}
            v, w = [x[c].astype(str).map(lv).values for x in (D, L)]
            X.append(v.astype(float))
            Q.append(w.astype(float))
            Y.append(v)
            W.append(w)
            K.append(len(lv))
    return (
        np.column_stack(X),
        np.column_stack(Q),
        np.column_stack(Y).astype(int),
        np.column_stack(W).astype(int),
        np.array(K),
        np.array([c in num for c in feats]),
        feats,
    )


def chain(X, Q, Y, W, K, isn, kind, o):
    n = len(W)
    s = np.zeros(n)
    M = [(np.bincount(Y[:, j], minlength=K[j]) + 0.5) / (len(Y) + 0.5 * K[j]) for j in range(len(K))]
    for i, j in enumerate(o):
        if i == 0 or len(np.unique(Y[:, j])) < 2:
            continue
        raw = kind.endswith('raw')
        f = lambda A, B_: np.hstack(
            [
                (A[:, [p]] if raw else B_[:, [p]].astype(float)) if isn[p] else np.eye(K[p])[B_[:, p]]
                for p in o[:i]
            ]
        )
        Z, V = f(X, Y), f(Q, W)
        y = Y[:, j]
        if kind[:3] == 'lgb':
            import lightgbm as lgb

            m = lgb.LGBMClassifier(n_estimators=100, random_state=0, n_jobs=1, verbose=-1)
        elif kind[:2] == 'rf':
            from sklearn.ensemble import RandomForestClassifier as R

            m = R(100, min_samples_leaf=int(kind[2]), random_state=0, n_jobs=1)
        elif kind[:2] == 'lr':
            from sklearn.linear_model import LogisticRegression as LR

            mu, sd = Z.mean(0), Z.std(0) + 1e-9
            Z, V = (Z - mu) / sd, (V - mu) / sd
            m = LR(max_iter=300)
        m.fit(Z, y)
        P = np.zeros((n, K[j]))
        P[:, m.classes_] = m.predict_proba(V)
        P = 0.95 * P + 0.05 * M[j]
        s += np.log(P[np.arange(n), W[:, j]] / M[j][W[:, j]])
    return s


def bn(Y, W, K, par, M, a=1.0):
    """log density under the network with parent sets par (Laplace smoothing towards the marginal)"""
    n = len(W)
    s = np.zeros(n)
    for j, p in par.items():
        if not p:
            continue
        r = np.zeros(len(Y), int)
        q = np.zeros(n, int)
        R = 1
        for x in p:
            r = r * K[x] + Y[:, x]
            q = q * K[x] + W[:, x]
            R *= K[x]
        T = np.zeros((R, K[j]))
        np.add.at(T, (r, Y[:, j]), 1)
        P = (T + a * K[j] * M[j]) / (T.sum(1, keepdims=True) + a * K[j])
        P = 0.95 * P + 0.05 * M[j]
        s += np.log(P[q, W[:, j]] / M[j][W[:, j]])
    return s


def learn(Y, K, mx, score):
    """greedy structure search: K2 style over a random order is avoided; hill climbing with add only over all pairs, no cycles"""
    d = len(K)
    n = len(Y)
    from scipy.special import gammaln

    def loc(j, p):
        r = np.zeros(n, int)
        R = 1
        for x in p:
            r = r * K[x] + Y[:, x]
            R *= int(K[x])
        if R * K[j] > 4e6:
            return -1e18
        _, r2 = np.unique(r, return_inverse=True)
        T = np.zeros((r2.max() + 1, K[j]))
        np.add.at(T, (r2, Y[:, j]), 1)
        c = T.sum(1, keepdims=True)
        if score == 'bic':
            return (T[T > 0] * np.log((T / c)[T > 0])).sum() - 0.5 * np.log(n) * R * (K[j] - 1)
        e = 10.0
        aj = e / R
        ak = aj / K[j]
        return (gammaln(aj) - gammaln(aj + c)).sum() + (gammaln(ak + T) - gammaln(ak)).sum()

    par = {j: [] for j in range(d)}
    cur = {j: loc(j, []) for j in range(d)}
    C = {}

    def anc(j):
        s = set()
        st = list(par[j])
        while st:
            x = st.pop()
            if x not in s:
                s.add(x)
                st += par[x]
        return s

    G = {(i, j): loc(j, [i]) - cur[j] for j in range(d) for i in range(d) if i != j}
    while True:
        b = max(G.items(), key=lambda x: x[1])
        if b[1] <= 0:
            break
        i, j = b[0]
        if j in anc(i) or len(par[j]) >= mx:
            G[(i, j)] = -1e18
            continue
        par[j].append(i)
        cur[j] += b[1]
        for x in range(d):
            if x != j:
                G[(x, j)] = -1e18 if x in par[j] or len(par[j]) >= mx else loc(j, par[j] + [x]) - cur[j]
    return par


def chow(Y, K):
    d = len(K)
    n = len(Y)
    I = np.zeros((d, d))
    for i in range(d):
        for j in range(i):
            T = np.zeros((K[i], K[j]))
            np.add.at(T, (Y[:, i], Y[:, j]), 1)
            T /= n
            e = np.outer(T.sum(1), T.sum(0))
            w = T > 0
            I[i, j] = I[j, i] = (T[w] * np.log(T[w] / e[w])).sum()
    par = {0: []}
    while len(par) < d:
        a = [(I[i, j], i, j) for i in par for j in range(d) if j not in par]
        _, i, j = max(a)
        par[j] = [i]
    return par


def run(t, g, B, kind, strat='q'):
    X, Q, Y, W, K, isn, feats = codes(t, g, B, strat)
    M = [(np.bincount(Y[:, j], minlength=K[j]) + 0.5) / (len(Y) + 0.5 * K[j]) for j in range(len(K))]
    if kind == 'chow':
        s = bn(Y, W, K, chow(Y, K), M)
    elif kind[:2] == 'bn':
        s = bn(Y, W, K, learn(Y, K, int(kind[2]), kind[3:]), M)
    else:
        s = np.mean(
            [
                chain(X, Q, Y, W, K, isn, kind, o)
                for o in ([list(range(len(K)))] + ([list(range(len(K)))[::-1]] if len(K) < 16 else []))
            ],
            0,
        )
    return t, g, B, kind + ('' if strat == 'q' else ' equal width'), s


if __name__ == '__main__':
    from joblib import Parallel, delayed

    T, g, BS, MO = (
        sys.argv[1].split(','),
        sys.argv[2],
        [int(x) for x in sys.argv[3].split(',')],
        sys.argv[4].split(','),
    )
    R = Parallel(int(os.environ.get('JB', 4)))(delayed(run)(t, g, B, m) for t in T for B in BS for m in MO)
    for t in T:
        r = {(b, m): s for a, _, b, m, s in R if a == t}
        D = pd.DataFrame({b: {m: s.mean() for (b2, m), s in r.items() if b2 == b} for b in BS}).round(2)
        s0 = max(r.values(), key=lambda s: s.mean())
        print(t, g, 'rows', len(s0), 'mean log density (standard error %.2f)' % (s0.std() / len(s0) ** 0.5))
        print(D.to_string(), flush=True)
