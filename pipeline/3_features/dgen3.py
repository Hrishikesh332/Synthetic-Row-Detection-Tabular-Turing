"""Densities of every row under the sequential tree generators as they were identified: random visiting orders, one-hot categories.
G4 = one tree per column, 20 rows per leaf; G1 = forest per column, 5 rows per leaf (leaf-weighted donors = quantile regression forest). For each of B random orders the shares are averaged over several fits on random parts of the REFERENCE that are as large as the hidden fit set;
G7 = adversarial forest with 5 rows per leaf.  Folds as in dgen.py (a reference row is scored only by fits that did not see its fold).
SEM=1 WITHA=1 MISSOK=1 OLD=.. DG3=dg3_a python dgen3.py KS WORKERS [TABLES]  -> {DG3}/{table}_[f]{k}_a.pkl      env B3 orders, S3 subsets per order, F3 trees of the forest per subset, B73 adversarial forests per fold (0 = none)"""

from dgen import *

DG3 = os.environ.get('DG3', 'dg3_a')
B3, S3, F3, B73 = (
    int(os.environ.get('B3', 8)),
    int(os.environ.get('S3', 4)),
    int(os.environ.get('F3', 4)),
    int(os.environ.get('B73', 2)),
)
from sklearn.ensemble import RandomForestRegressor


def one3(t, k):
    f = f'{DG3}/{t}_{"f" if FULL else ""}{k}_a.pkl'
    if os.path.exists(f):
        return
    t0 = time.time()
    X, isn, src, isref, nA, fe = raw_rows(t, k)
    n, d = X.shape
    rs = np.random.RandomState(1000 * k + int(t[1:]) + 13)
    fo = rs.randint(0, K, n)
    rs = np.random.RandomState(9000000 + 1000 * k + int(t[1:]))
    Rf = np.where(isref)[0]
    hs = []
    for j in range(d):
        v = X[Rf, j]
        if isn[j]:
            s = np.subtract(*np.quantile(v, [0.84, 0.16])) / 2
            s = s if s > 0 else v.std() + 1e-9
            u = np.unique(v)
            g = np.diff(u).min() if len(u) > 1 else 1.0
            hs.append((max(0.03 * s, 0.51 * g), max(0.2 * s, 0.51 * g)))
        else:
            hs.append((0.25, 0.25))
    E = [
        (
            X[:, [j]].astype(np.float32)
            if isn[j]
            else (X[:, [j]] == np.arange(int(X[:, j].max()) + 1)[None]).astype(np.float32)
        )
        for j in range(d)
    ]
    L4 = np.zeros((B3, n, d, 2), np.float32)
    L1 = np.zeros((B3, n, d, 2), np.float32)
    mg = np.zeros((n, d, 2), np.float32)
    T7 = np.full(n, np.nan)
    C7 = np.zeros((n, d), np.float32)
    hw = [h[0] for h in hs]
    tm = [0.0, 0.0]
    for fl in range(K):
        pool_ = Rf[fo[Rf] != fl]
        q = np.where((fo == fl) & (src != 'R'))[0]
        m = min(nA, len(pool_))
        XQ = X[q]
        z = np.zeros(len(pool_), int)
        s = time.time()
        for j in range(d):
            mg[q, j] = window(X[pool_, j], z, XQ[:, j], np.zeros(len(q), int), hs[j])
        for b in range(B3):
            o = rs.permutation(d)
            P4 = np.zeros((len(q), d, 2), np.float32)
            P1 = np.zeros((len(q), d, 2), np.float32)
            P4[:, o[0]] = mg[q, o[0]]
            P1[:, o[0]] = mg[q, o[0]]
            for _ in range(S3):
                i = rs.choice(pool_, m, replace=False)
                for a in range(1, d):
                    c = o[a]
                    pv = o[:a]
                    ZS = np.hstack([E[p][i] for p in pv])
                    ZQ = np.hstack([E[p][q] for p in pv])
                    y = X[i, c]
                    T = (DecisionTreeRegressor if isn[c] else DecisionTreeClassifier)(
                        min_samples_leaf=20, random_state=int(rs.randint(1 << 30))
                    ).fit(ZS, y)
                    P4[:, c] += window(y, T.apply(ZS), XQ[:, c], T.apply(ZQ), hs[c]) / S3
                    F = (RandomForestRegressor if isn[c] else RandomForestClassifier)(
                        F3,
                        min_samples_leaf=5,
                        max_features=1.0 if isn[c] else 'sqrt',
                        random_state=int(rs.randint(1 << 30)),
                        n_jobs=1,
                    ).fit(ZS, y)
                    lS, lQ = F.apply(ZS), F.apply(ZQ)
                    for u in range(F3):
                        P1[:, c] += window(y, lS[:, u], XQ[:, c], lQ[:, u], hs[c]) / (S3 * F3)
            L4[b, q] = P4
            L1[b, q] = P1
        tm[0] += time.time() - s
        s = time.time()
        if B73:
            Ts = []
            Cs = 0
            for b in range(B73):
                i = rs.choice(pool_, m, replace=False)
                T_, C_ = arf_dens(X[i], XQ, isn, hw, rs, leaf=5)
                Ts.append(T_)
                w = np.exp(T_ - logsumexp(T_, axis=1, keepdims=True))
                Cs = Cs + (w[:, :, None] * C_).sum(1) / B73
            T7[q] = logsumexp(np.hstack(Ts), axis=1) - np.log(B73 * Ts[0].shape[1])
            C7[q] = Cs
        tm[1] += time.time() - s
    eps = 0.04
    M = np.log(mg + 1e-4)
    L4 = np.log((1 - eps) * L4 + eps * mg[None] + 1e-5)
    L1 = np.log((1 - eps) * L1 + eps * mg[None] + 1e-5)
    S4, S1 = L4.sum(2), L1.sum(2)
    lme = lambda v: logsumexp(v, axis=0) - np.log(len(v))
    O = {}
    for u, nm in ((0, 'f'), (1, 'c')):
        O['d3_4' + nm] = lme(S4[:, :, u])
        O['d3_1' + nm] = lme(S1[:, :, u])
        O['d3_d' + nm] = O['d3_1' + nm] - O['d3_4' + nm]
        O['d3_md' + nm] = (S1[:, :, u] - S4[:, :, u]).mean(0)
        O['d3_4m' + nm] = S4[:, :, u].mean(0) - M[:, :, u].sum(1)
        O['d3_1m' + nm] = S1[:, :, u].mean(0) - M[:, :, u].sum(1)
        O['d3_xd' + nm] = (S1[:, :, u] - S4[:, :, u]).max(0)
    O['d3_4s'], O['d3_1s'] = S4[:, :, 1].std(0), S1[:, :, 1].std(0)
    A1, A4 = L1.mean(0), L4.mean(0)
    if B73:
        O['d3_7'] = T7
        O['d3_7m'] = T7 - M[:, :, 0].sum(1)
        O['d3_7_4'] = T7 - O['d3_4f']
        O['d3_7_1'] = T7 - O['d3_1f']
    for j, c in enumerate(fe):
        O[f'd3a_{c}'] = A1[:, j, 1] - M[:, j, 1]
        O[f'd3b_{c}'] = A1[:, j, 1] - A4[:, j, 1]
        if isn[j]:
            O[f'd3e_{c}'] = A1[:, j, 0] - A4[:, j, 0]
        if B73:
            O[f'd3g_{c}'] = C7[:, j] - M[:, j, 0]
    F = pd.DataFrame(O).astype(np.float32)
    pd.to_pickle({a: F[src == a].reset_index(drop=True) for a in dict.fromkeys(src) if a != 'R'}, f + '.tmp')
    os.replace(f + '.tmp', f)
    print(t, k, F.shape, 'total %.0fs trees %.0fs adversarial %.0fs' % (time.time() - t0, *tm), flush=True)


if __name__ == '__main__':
    from joblib import Parallel, delayed

    os.makedirs(DG3, exist_ok=True)
    T = sys.argv[3].split(',') if len(sys.argv) > 3 else TABLES
    Parallel(int(sys.argv[2]), batch_size=1)(
        delayed(one3)(t, k) for t in T for k in [int(x) for x in sys.argv[1].split(',')]
    )
    print('densities 3 done', flush=True)
