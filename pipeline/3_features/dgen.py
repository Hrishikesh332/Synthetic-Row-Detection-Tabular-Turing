"""Explicit densities of every row under the tree generators: G4 (one CART per column on the earlier columns, leaves of 20 / 5, donors) and G7 (adversarial random forest, leaf 10, truncated normals), each averaged over many fits on
random parts of the REFERENCE (R and likely-real test rows) that are as large as the fit set of the copies. Folds: a row of the reference is scored only by fits that did not see its fold; every other row gets a random fold, so
membership leaves no trace. Same rows and order as the other groups.  SEM=1 WITHA=1 MISSOK=1 OLD=.. DGN=dgn_a python dgen.py KS WORKERS [TABLES]  -> {DGN}/{table}_[f]{k}_a.pkl"""

import sys, time
from pool import *
import cde_prod
from prod import halves, FULL, EX, hid_n
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from scipy.stats import norm
from scipy.special import logsumexp

ALL = ['G1a', 'G1b', 'G2', 'G3', 'G4', 'G5', 'G6a', 'G6c', 'G7', 'G8', 'G9']
DGN = os.environ.get('DGN', 'dgn_a')
OLD = [m for m in os.environ.get('OLD', '').split(',') if m]
K = int(os.environ.get('DK', 5))
B4 = int(os.environ.get('B4', 16))
B7 = int(os.environ.get('B7', 4))


def raw_rows(t, k, n=int(os.environ.get('NNEW', 700)), no=int(os.environ.get('NOLD', 400))):
    """same rows in the same order as feat.py: values as numbers (categories as codes of the sorted levels), source, mask of the reference, size of the fit set"""
    tr, te, fe, num, cat = load(t)
    A, R, H = halves(t, k)
    L = tr[tr.label != 'real'].reset_index(drop=True)
    D = {m: cde_prod.rows(m, t, k, cat) for m in ALL}
    D = {m: v.iloc[:n] for m, v in D.items() if v is not None}
    D.update({m: v.iloc[:no] for m in OLD for v in [cde_prod.rows(m, t, k, cat)] if v is not None})
    fr = (
        [('R', R), ('test', te)]
        + ([('A', A)] if os.environ.get('WITHA') == '1' else [])
        + ([('H', H)] if len(H) else [])
        + ([('L', L)] if len(L) else [])
        + list(D.items())
    )
    Q = pd.concat([x[fe] for _, x in fr], ignore_index=True)
    src = np.concatenate([[a] * len(x) for a, x in fr]).astype(str)
    isref = src == 'R'
    if os.environ.get('SEM') == '1':
        from semi import sem_mask

        isref[np.where(src == 'test')[0][sem_mask(t, k)]] = True
    X = np.column_stack(
        [
            (
                pd.to_numeric(Q[c]).astype(float).round(6).values
                if c in num
                else pd.factorize(Q[c].astype(str), sort=True)[0].astype(float)
            )
            for c in fe
        ]
    )
    return X, np.array([c in num for c in fe]), src, isref, (hid_n(t, k, FULL) if EX else len(A)), fe


def window(yS, lS, yQ, lQ, hs):
    """share of the leaf's donors within +-h of the value, for every h"""
    m = len(yS)
    u, ids = np.unique(lS, return_inverse=True)
    iq = np.searchsorted(u, lQ).clip(0, len(u) - 1)
    sv = np.sort(yS)
    key = np.sort(ids.astype(np.int64) * (m + 1) + np.searchsorted(sv, yS, 'left'))
    n = np.bincount(ids)[iq]
    o = []
    for h in hs:
        lo, hi = np.searchsorted(sv, yQ - h, 'left'), np.searchsorted(sv, yQ + h, 'right')
        b = iq.astype(np.int64) * (m + 1)
        o.append((np.searchsorted(key, b + hi, 'left') - np.searchsorted(key, b + lo, 'left')) / n)
    return np.stack(o, 1)


def seq_dens(XS, XQ, isn, hs, rs, leaf=20, leafc=5):
    """shares per column (rows x columns x scales) under one sequential fit in file order"""
    d = XS.shape[1]
    P = np.zeros((len(XQ), d, 2))
    z = np.zeros(len(XS), int), np.zeros(len(XQ), int)
    for j in range(d):
        if j == 0:
            a, b = z
        else:
            T = (DecisionTreeRegressor if isn[j] else DecisionTreeClassifier)(
                min_samples_leaf=leaf if isn[j] else leafc, random_state=int(rs.randint(1 << 30))
            ).fit(XS[:, :j], XS[:, j])
            a, b = T.apply(XS[:, :j]), T.apply(XQ[:, :j])
        P[:, j] = window(XS[:, j], a, XQ[:, j], b, hs[j])
    return P


def arf_dens(X, XQ, isn, hw, rs, trees=30, leaf=10, iters=5):
    """log density per tree (rows x trees) and the density-weighted log term of every column under one adversarial random forest"""
    m, d = X.shape
    Z = np.column_stack([X[rs.randint(0, m, m), j] for j in range(d)])
    for _ in range(iters):
        F = RandomForestClassifier(
            trees,
            min_samples_leaf=leaf,
            max_features='sqrt',
            random_state=int(rs.randint(1 << 30)),
            oob_score=True,
            n_jobs=1,
        ).fit(np.r_[X, Z], np.r_[np.ones(m), np.zeros(m)])
        if F.oob_score_ <= 0.5:
            break
        lv = F.apply(X)
        tq = rs.randint(0, trees, m)
        i0 = rs.randint(0, m, m)
        Z = np.empty_like(X)
        for q in range(trees):
            w = np.where(tq == q)[0]
            lq = lv[:, q]
            o = np.argsort(lq, kind='stable')
            tg = lq[i0[w]]
            lo, hi = np.searchsorted(lq[o], tg, 'left'), np.searchsorted(lq[o], tg, 'right')
            for j in range(d):
                Z[w, j] = X[o[lo + (rs.rand(len(w)) * (hi - lo)).astype(int)], j]
    lv = F.apply(X)
    lQ = F.apply(XQ)
    gl, gh = X.min(0), X.max(0)
    T = np.zeros((len(XQ), trees))
    C = np.zeros((len(XQ), trees, d), np.float32)
    for q in range(trees):
        tr = F.estimators_[q].tree_
        nc = tr.node_count
        lo = np.full((nc, d), -np.inf)
        hi = np.full((nc, d), np.inf)
        for v in range(nc):
            l = tr.children_left[v]
            if l >= 0:
                r = tr.children_right[v]
                f = tr.feature[v]
                lo[l], hi[l], lo[r], hi[r] = lo[v], hi[v], lo[v], hi[v]
                hi[l, f] = min(hi[l, f], tr.threshold[v])
                lo[r, f] = max(lo[r, f], tr.threshold[v])
        n = np.bincount(lv[:, q], minlength=nc).astype(float)
        L = lQ[:, q]
        nl = n[L]
        T[:, q] = np.log(np.maximum(nl, 0.05) / m)
        nn = np.maximum(n, 1)
        for j in range(d):
            x = XQ[:, j]
            if isn[j]:
                s = np.bincount(lv[:, q], X[:, j], nc)
                mu = s / nn
                s2 = np.bincount(lv[:, q], (X[:, j] - mu[lv[:, q]]) ** 2, nc)
                sd = np.sqrt(s2 / np.maximum(n - 1, 1))
                h = hw[j]
                sd_ = np.maximum(sd[L], h * 0.3 + 1e-12)
                mu_ = np.where(nl > 0, mu[L], x)
                a, b = np.maximum(lo[L, j], -1e30), np.minimum(hi[L, j], 1e30)
                num = norm.cdf((np.minimum(x + h, b) - mu_) / sd_) - norm.cdf(
                    (np.maximum(x - h, a) - mu_) / sd_
                )
                den = norm.cdf((b - mu_) / sd_) - norm.cdf((a - mu_) / sd_)
                g = np.log(np.maximum(num / np.maximum(den, 1e-6), 1e-6))
            else:
                nv = int(max(X[:, j].max(), x.max())) + 1
                ct = np.bincount(lv[:, q] * nv + X[:, j].astype(int), minlength=nc * nv).reshape(nc, nv)
                pg = np.bincount(X[:, j].astype(int), minlength=nv) / m
                xi = x.astype(int)
                g = np.log((ct[L, xi] + 0.3 * pg[xi] + 1e-4) / (nl + 0.3))
            T[:, q] += g
            C[:, q, j] = g
    return T, C


def one(t, k):
    f = f'{DGN}/{t}_{"f" if FULL else ""}{k}_a.pkl'
    if os.path.exists(f):
        return
    t0 = time.time()
    X, isn, src, isref, nA, fe = raw_rows(t, k)
    n, d = X.shape
    rs = np.random.RandomState(1000 * k + int(t[1:]))
    fo = rs.randint(0, K, n)
    rs = np.random.RandomState(7000000 + 1000 * k + int(t[1:]))
    Rf = np.where(isref)[0]
    hs = []
    for j in range(d):
        v = X[Rf, j]
        if isn[j]:
            s = np.subtract(*np.quantile(v, [0.84, 0.16])) / 2
            s = s if s > 0 else v.std() + 1e-9
            u = np.unique(v)
            g = np.diff(u).min() if len(u) > 1 else 1.0
            hs.append((max(0.02 * s, 0.51 * g), max(0.2 * s, 0.51 * g)))
        else:
            hs.append((0.25, 0.25))
    S4 = np.zeros((n, d, 2))
    T7 = np.full(n, np.nan)
    C7 = np.zeros((n, d), np.float32)
    mg = np.zeros((n, d, 2))
    ts = [0.0, 0.0]
    for fl in range(K):
        pool_ = Rf[fo[Rf] != fl]
        q = np.where((fo == fl) & (src != 'R'))[0]
        m = min(nA, len(pool_))
        XQ = X[q]
        z = np.zeros(len(pool_), int)
        for j in range(d):
            mg[q, j] = window(X[pool_, j], z, XQ[:, j], np.zeros(len(q), int), hs[j])
        t1 = time.time()
        for b in range(B4):
            i = rs.choice(pool_, m, replace=False)
            S4[q] += seq_dens(X[i], XQ, isn, hs, rs) / B4
        t2 = time.time()
        TT, CC = [], []
        for b in range(B7):
            i = rs.choice(pool_, m, replace=False)
            a, c = arf_dens(X[i], XQ, isn, [h[1] for h in hs], rs)
            TT.append(a)
            CC.append(c)
        TT = np.concatenate(TT, 1)
        CC = np.concatenate(CC, 1)
        ls = logsumexp(TT, axis=1)
        T7[q] = ls - np.log(TT.shape[1])
        w = np.exp(TT - ls[:, None]).astype(np.float32)
        C7[q] = (CC * w[:, :, None]).sum(1)
        ts[0] += t2 - t1
        ts[1] += time.time() - t2
    eps = 0.03
    M = np.log(mg + 1e-4)
    L4 = np.log((1 - eps) * S4 + eps * mg + 1e-5)
    O = {'dg_4a': L4[:, :, 0].sum(1), 'dg_4b': L4[:, :, 1].sum(1), 'dg_7': T7, 'dg_mb': M[:, :, 1].sum(1)}
    O['dg_4b_7'] = O['dg_4b'] - T7
    O['dg_4b_m'] = O['dg_4b'] - O['dg_mb']
    O['dg_7_m'] = T7 - O['dg_mb']
    O['dg_4min'] = (L4[:, :, 1] - M[:, :, 1]).min(1)
    O['dg_7min'] = (C7 - M[:, :, 1]).min(1)
    for j, c in enumerate(fe):
        O[f'dg4_{c}'] = L4[:, j, 1] - M[:, j, 1]
        O[f'dg7_{c}'] = C7[:, j] - M[:, j, 1]
    F = pd.DataFrame(O).astype(np.float32)
    pd.to_pickle({a: F[src == a].reset_index(drop=True) for a in dict.fromkeys(src) if a != 'R'}, f + '.tmp')
    os.replace(f + '.tmp', f)
    print(t, k, F.shape, f'trees {ts[0]:.0f}s forest {ts[1]:.0f}s total {time.time()-t0:.0f}s', flush=True)


if __name__ == '__main__':
    from joblib import Parallel, delayed

    os.makedirs(DGN, exist_ok=True)
    T = sys.argv[3].split(',') if len(sys.argv) > 3 else TABLES
    Parallel(int(sys.argv[2]), batch_size=1)(
        delayed(one)(t, k) for t in T for k in [int(x) for x in sys.argv[1].split(',')]
    )
    print('densities done', flush=True)
