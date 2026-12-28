"""First against fourth generator on the plain values (trees with rank differences of dependent columns, both generators simulated in any number): strict check in three parts by real rows (slope of the log odds, AUC), then the final model on all released real rows.
python g14f.py TABLES WORKERS THREADS     -> out/g14/{t}.pkl (rid, z = calibrated log odds G1 : G4 of the test and labelled rows, auc, slope)      env M rows per generator, NR rounds, K pairs, SEEDS"""

from g14d import *
import lightgbm as lgb

E_ = lambda k, d: type(d)(os.environ.get(k, d))
M, NR, K, SD = E_('M', 50000), E_('NR', 2000), E_('K', 60), E_('SEEDS', 2)


def fit(a, b, nn, S, TH, seed, NR, val=None):
    ds = lgb.Dataset(
        ext(np.vstack([a, b]), nn, S, K),
        label=np.r_[np.ones(len(a)), np.zeros(len(b))],
        params=dict(max_bin=255, num_threads=TH),
    )
    p = dict(
        objective='binary',
        metric='auc',
        num_leaves=31,
        learning_rate=0.16,
        feature_fraction=0.4,
        bagging_fraction=0.5,
        bagging_freq=1,
        min_data_in_leaf=max(60, len(a) // 150),
        lambda_l2=20.0,
        verbose=-1,
        num_threads=TH,
        seed=seed,
    )
    if val is None:
        return lgb.train(p, ds, NR)
    return lgb.train(
        p,
        ds,
        NR,
        valid_sets=[lgb.Dataset(val[0], label=val[1], reference=ds)],
        callbacks=[lgb.early_stopping(120, verbose=False)],
    )


if __name__ == '__main__':
    GO = E_('G14O', 'out/g14')
    os.makedirs(GO, exist_ok=True)
    W, TH = int(sys.argv[2]), int(sys.argv[3])
    for t in sys.argv[1].split(','):
        if os.path.exists(f'{GO}/{t}.pkl'):
            continue
        t0 = time.time()
        tr, te, D, feats, num, cat, X_, isn, h = setup(t)
        D = D.iloc[np.random.RandomState(11).permutation(len(D))].reset_index(drop=True)
        fo = np.arange(len(D)) % 3
        Z, Y = [], []
        r = []
        nb = []
        for f in range(3):
            U, V = D[fo != f].reset_index(drop=True), D[fo == f].reset_index(drop=True)
            nn, S = pairs(U, feats, isn, num, cat)
            hv = min(h, len(V))
            lf = [max(5, int(round(l * hv / h))) for l in (20, 30)]
            a, b = many(t, M, U, num, cat, feats, min(h, int(0.75 * len(U))), isn, U, W, 1 + 1000 * f, m=1000)
            e1, e4 = many(t, 4000, V, num, cat, feats, hv, isn, U, W, 900000 + 1000 * f, leafs=tuple(lf))
            y = np.r_[np.ones(len(e1)), np.zeros(len(e4))]
            q = fit(a, b, nn, S, TH, f, NR, (ext(np.vstack([e1, e4]), nn, S, K), y))
            nb.append(q.best_iteration)
            z = q.predict(ext(np.vstack([e1, e4]), nn, S, K), raw_score=True)
            r.append(auc(y, z))
            Z.append(z)
            Y.append(y)
        Z, Y = np.concatenate(Z), np.concatenate(Y)
        s = 1.0
        for _ in range(50):
            p = 1 / (1 + np.exp(-s * Z))
            g = ((Y - p) * Z).sum()
            H = (p * (1 - p) * Z * Z).sum()
            s += g / H
        NF = int(1.1 * np.mean(nb))
        nn, S = pairs(D, feats, isn, num, cat)
        lr = tr[tr.label != 'real']
        T = codes(pd.concat([te[feats], lr[feats]]), feats, isn, num, cat, D)
        z = 0
        for e in range(SD):
            a, b = many(t, M, D, num, cat, feats, h, isn, D, W, 500000 + 5000 * e, m=1000)
            z = z + fit(a, b, nn, S, TH, 100 + e, NF).predict(ext(T, nn, S, K), raw_score=True) / SD
        pd.to_pickle(
            dict(rid=np.r_[te.row_id.values, lr.row_id.values], z=z * s, raw=z, auc=r, slope=s),
            f'{GO}/{t}.pkl',
        )
        print(
            t,
            'numbers',
            len(nn),
            'of',
            len(feats),
            'strict AUC',
            np.round(r, 4),
            'slope %.2f' % s,
            'rounds',
            nb,
            f'{time.time()-t0:.0f}s',
            flush=True,
        )
