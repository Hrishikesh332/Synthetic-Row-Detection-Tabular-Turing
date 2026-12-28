"""plain values + rank differences, G1 against G4, strict hold-out: trees or network (never both in one process).   python g14d.py lgb|mlp TABLE ROWS WORKERS THREADS [STEPS|ROUNDS] [K pairs] [HID]"""

import sys, time
from g14n import *
from scipy.stats import norm, spearmanr


def pairs(U, feats, isn, num, cat):
    """number columns (position in the code matrix), pairs of them by dependence, sign of the dependence"""
    X = codes(U, feats, isn, num, cat, U)
    nn = []
    p = 0
    for j, c in enumerate(feats):
        if isn[j]:
            nn.append(p)
            p += 1
        else:
            p += min(U[c].astype(str).nunique(), 40)
    assert p == X.shape[1]
    S = []
    for a, i in enumerate(nn):
        for b, j in enumerate(nn):
            if i < j:
                r = spearmanr(X[:, i], X[:, j])[0]
                S.append((abs(r), a, b, 1.0 if r > 0 else -1.0))
    return nn, sorted(S, reverse=True)


def ext(X, nn, S, K, scale=1.0):
    N = norm.cdf(X[:, nn]).astype(np.float32)
    D = [((N[:, a] - N[:, b]) if s > 0 else (N[:, a] + N[:, b] - 1))[:, None] * scale for _, a, b, s in S[:K]]
    return np.hstack([X, N * scale] + D).astype(np.float32)


def split(t, seed=5, share=0.6):
    tr, te, D, feats, num, cat, X_, isn, h = setup(t)
    D = D.iloc[np.random.RandomState(seed).permutation(len(D))].reset_index(drop=True)
    nU = int(share * len(D))
    return D.iloc[:nU], D.iloc[nU:], feats, num, cat, isn, h


if __name__ == '__main__':
    kind, t, M, W, TH = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
    NR = int(sys.argv[6]) if len(sys.argv) > 6 else 1500
    K = int(sys.argv[7]) if len(sys.argv) > 7 else 60
    HID = int(sys.argv[8]) if len(sys.argv) > 8 else 512
    t0 = time.time()
    U, V, feats, num, cat, isn, h = split(t)
    hs = min(h, int(0.75 * len(U)))
    nn, S = pairs(U, feats, isn, num, cat)
    E1, E4 = many(t, 4000, V, num, cat, feats, min(h, len(V)), isn, U, W, 900000)
    yE = np.r_[np.ones(len(E1)), np.zeros(len(E4))]
    a, b = many(t, M, U, num, cat, feats, hs, isn, U, W, 1, m=1000)
    y = np.r_[np.ones(len(a)), np.zeros(len(b))]
    X, XE = ext(np.vstack([a, b]), nn, S, K), ext(np.vstack([E1, E4]), nn, S, K)
    print(
        t,
        kind,
        'numbers',
        len(nn),
        'of',
        len(feats),
        'rows U',
        len(U),
        'fit set',
        hs,
        'data',
        X.shape,
        f'{time.time()-t0:.0f}s',
        flush=True,
    )
    if kind == 'lgb':
        import lightgbm as lgb

        r = {}
        ds = lgb.Dataset(X, label=y, params=dict(max_bin=255, num_threads=TH))
        dv = lgb.Dataset(XE, label=yE, reference=ds)
        q = lgb.train(
            dict(
                objective='binary',
                metric='auc',
                num_leaves=31,
                learning_rate=0.08,
                feature_fraction=0.4,
                bagging_fraction=0.5,
                bagging_freq=1,
                min_data_in_leaf=60,
                lambda_l2=20.0,
                verbose=-1,
                num_threads=TH,
            ),
            ds,
            NR,
            valid_sets=[dv],
            callbacks=[lgb.record_evaluation(r)],
        )
        u = np.array(r['valid_0']['auc'])
        print(
            t,
            'trees rows',
            len(a),
            'pairs',
            K,
            'AUC by rounds',
            {int(k): round(float(u[int(k) - 1]), 4) for k in np.linspace(NR / 4, NR, 4)},
            'best',
            round(u.max(), 4),
            int(u.argmax()) + 1,
            f'{time.time()-t0:.0f}s',
            flush=True,
        )
        z = q.predict(XE, raw_score=True)
    else:
        import torch

        torch.set_num_threads(TH)
        dev = os.environ.get('DEV', 'cpu')
        z, _ = mlp(
            X,
            y,
            XE,
            yE,
            NR,
            hid=HID,
            dev=dev,
            log=NR // 4,
            drop=float(os.environ.get('DRP', 0.1)),
            lr=float(os.environ.get('LR', 2e-3)),
        )
        print(
            t,
            'network rows',
            len(a),
            'pairs',
            K,
            'AUC %.4f' % auc(yE, z),
            f'{time.time()-t0:.0f}s',
            flush=True,
        )
    np.save(f'out/g14d_{kind}_{t}.npy', np.column_stack([yE, z]))
