"""Explicit density of every row under fine sequential trees (G1: leaves of 5, visiting order not known): four orders (file order, reversed, two random ones), each averaged over many fits on random parts of the REFERENCE.
Same rows, folds and sizes as dgen.py.   SEM=1 WITHA=1 MISSOK=1 OLD=.. DG1=dg1_a python dgen1.py KS WORKERS [TABLES]  -> {DG1}/{table}_[f]{k}_a.pkl"""

from dgen import *

DG1 = os.environ.get('DG1', 'dg1_a')
B1 = int(os.environ.get('B1', 8))
LEAF = int(os.environ.get('LEAF1', 5))


def one1(t, k):
    f = f'{DG1}/{t}_{"f" if FULL else ""}{k}_a.pkl'
    if os.path.exists(f):
        return
    t0 = time.time()
    X, isn, src, isref, nA, fe = raw_rows(t, k)
    n, d = X.shape
    rs = np.random.RandomState(1000 * k + int(t[1:]) + 7)
    fo = rs.randint(0, K, n)
    rs = np.random.RandomState(8000000 + 1000 * k + int(t[1:]))
    Rf = np.where(isref)[0]
    hs = []
    ro = np.random.RandomState(int(t[1:]))
    OR = [np.arange(d), np.arange(d)[::-1], ro.permutation(d), ro.permutation(d)]
    for j in range(d):
        v = X[Rf, j]
        if isn[j]:
            s = np.subtract(*np.quantile(v, [0.84, 0.16])) / 2
            s = s if s > 0 else v.std() + 1e-9
            u = np.unique(v)
            g = np.diff(u).min() if len(u) > 1 else 1.0
            hs.append((max(0.02 * s, 0.51 * g), max(0.1 * s, 0.51 * g)))
        else:
            hs.append((0.25, 0.25))
    S = np.zeros((len(OR), n, d, 2), np.float32)
    mg = np.zeros((n, d, 2), np.float32)
    eps = 0.05
    for fl in range(K):
        pool_ = Rf[fo[Rf] != fl]
        q = np.where((fo == fl) & (src != 'R'))[0]
        m = min(nA, len(pool_))
        XQ = X[q]
        z = np.zeros(len(pool_), int)
        for j in range(d):
            mg[q, j] = window(X[pool_, j], z, XQ[:, j], np.zeros(len(q), int), hs[j])
        for a, o in enumerate(OR):
            for b in range(B1):
                i = rs.choice(pool_, m, replace=False)
                p = seq_dens(X[i][:, o], XQ[:, o], isn[o], [hs[j] for j in o], rs, leaf=LEAF, leafc=5) / B1
                S[a][q[:, None], o[None]] += p
    M = np.log(mg + 1e-4)
    L = np.log((1 - eps) * S + eps * mg + 1e-5)
    T = L.sum(2)
    R_ = L[..., 1] - M[None, ..., 1]
    O = {}
    for a in range(len(OR)):
        O[f'd1_{a}a'] = T[a][:, 0]
        O[f'd1_{a}b'] = T[a][:, 1]
    O['d1_ma'] = logsumexp(T[:, :, 0], axis=0)
    O['d1_mb'] = logsumexp(T[:, :, 1], axis=0)
    O['d1_mm'] = O['d1_mb'] - M[:, :, 1].sum(1)
    O['d1_sd'] = T[:, :, 1].std(0)
    O['d1_low'] = (R_ < -1.5).sum(2).mean(0)
    O['d1_min'] = R_.mean(0).min(1)
    c_ = ~isn
    if c_.any():
        O['d1_cat'] = R_[:, :, c_].mean(0).sum(1)
        O['d1_catlow'] = (R_[:, :, c_] < -1.0).mean(0).sum(1)
    if isn.any():
        O['d1_num'] = R_[:, :, isn].mean(0).sum(1)
        O['d1_fine'] = (L[..., 0] - L[..., 1])[:, :, isn].mean(0).sum(1)
    for j, c in enumerate(fe):
        O[f'dg1_{c}'] = R_[:, :, j].mean(0)
        O[f'dgx_{c}'] = R_[:, :, j].min(0)
    F = pd.DataFrame(O).astype(np.float32)
    pd.to_pickle({a: F[src == a].reset_index(drop=True) for a in dict.fromkeys(src) if a != 'R'}, f + '.tmp')
    os.replace(f + '.tmp', f)
    print(t, k, F.shape, f'total {time.time()-t0:.0f}s', flush=True)


if __name__ == '__main__':
    from joblib import Parallel, delayed

    os.makedirs(DG1, exist_ok=True)
    T = sys.argv[3].split(',') if len(sys.argv) > 3 else TABLES
    Parallel(int(sys.argv[2]), batch_size=1)(
        delayed(one1)(t, k) for t in T for k in [int(x) for x in sys.argv[1].split(',')]
    )
    print('densities done', flush=True)
