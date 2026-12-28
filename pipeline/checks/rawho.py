"""strict check of the plain-value models: training copies fitted on real rows that share nothing with the fit set E of the evaluation copies (splits f500-f512, f600-f610 against f519, f620-f622; tables T27, T36, T33).
python rawho.py data TABLES WORKERS     -> SSD rawnn/{t}ho.npz        python rawho.py trees TABLES THREADS     python rawho.py show TABLES"""

import os, sys, time
from rawnb import *

if __name__ == '__main__':
    kind = sys.argv[1]
    for t in sys.argv[2].split(','):
        t0 = time.time()
        if kind == 'data':
            os.environ.update(SEMP='out/preal_w2.pkl')
            from prod import halves_
            from g14n import gen
            from tabturing.copies.grids import table_grids

            G = table_grids(t)
            tr, te, D, feats, num, cat, X_, isn, h = setup(t)
            E, P, V = halves_(t, 519, True)
            U = P[P.columns.intersection(D.columns)].reset_index(drop=True)
            K = [*range(500, 513), *range(600, 611)]
            EV = [519, 620, 621, 622]
            N, C, y, F = [], [], [], []

            def load1(k):
                o = []
                for m in MM:
                    f = f'rows_ho/{m}_{t}_f{k}.parquet'
                    if os.path.exists(f):
                        S = pd.read_parquet(f)
                        o.append((int(m[1]),) + parts(S[feats], feats, isn, num, cat, D))
                return k, o

            for k, o in Parallel(int(sys.argv[3]))(delayed(load1)(k) for k in K + EV):
                for c, n_, c_ in o:
                    N.append(n_)
                    C.append(c_)
                    y.append(np.full(len(n_), c))
                    F.append(np.full(len(n_), k))

            def ex(s, ev):
                a, b = gen(
                    t,
                    s,
                    800 if ev else 1000,
                    E if ev else U,
                    num,
                    cat,
                    feats,
                    min(h, len(E)) if ev else h,
                    G,
                    (20, 30),
                )
                return parts(a, feats, isn, num, cat, D), parts(b, feats, isn, num, cat, D)

            Z = Parallel(int(sys.argv[3]))(delayed(ex)(820000 + i, i >= 30) for i in range(34))
            for i, (a, b) in enumerate(Z):
                k = EV[i - 30] if i >= 30 else -1 - i
                N.append(a[0])
                C.append(a[1])
                y.append(np.full(len(a[0]), 1))
                F.append(np.full(len(a[0]), k))
                if i < 30:
                    N.append(b[0])
                    C.append(b[1])
                    y.append(np.full(len(b[0]), 4))
                    F.append(np.full(len(b[0]), k))
            np.savez(
                f'{OUT}/{t}ho.npz',
                N=np.concatenate(N),
                C=np.concatenate(C),
                y=np.concatenate(y),
                F=np.concatenate(F),
                fits=np.array(K + EV),
                ev=np.array(EV),
            )
            print(
                t,
                'fit set',
                len(E),
                'donors for training',
                len(U),
                'rows',
                len(np.concatenate(y)),
                'classes',
                np.bincount(np.concatenate(y)),
                f'{time.time()-t0:.0f}s',
                flush=True,
            )
            continue
        from scipy.stats import norm, spearmanr
        from sklearn.metrics import roc_auc_score as auc

        if kind == 'trees':
            import lightgbm as lgb

            TH = int(sys.argv[3])
            z = np.load(f'{OUT}/{t}ho.npz')
            N, C, y, F = z['N'], z['C'], z['y'].astype(int) - 1, z['F']
            h = np.isin(F, z['ev'])
            U = norm.cdf(N).astype(np.float32)
            i = np.random.RandomState(0).permutation(len(N))[:4000]
            S = []
            for a in range(N.shape[1]):
                for b in range(a):
                    r = spearmanr(N[i, a], N[i, b])[0]
                    S.append((abs(r), b, a, 1.0 if r > 0 else -1.0))
            S = sorted(S, reverse=True)[:60]
            O = [
                (C[:, j] == v)[:, None]
                for j in range(C.shape[1])
                for v in range(1, min(C[:, j].max(), 40) + 1)
            ]
            XE = [np.load(f'{OUT}/{t}ho_e.npz')['E']] if os.environ.get('XE') == '1' else []
            X = np.hstack(
                [N]
                + XE
                + [((U[:, a] - U[:, b]) if s > 0 else (U[:, a] + U[:, b] - 1))[:, None] for _, a, b, s in S]
                + [o.astype(np.float32) for o in O]
            ).astype(np.float32)
            w = (1 / np.bincount(y[~h], minlength=9).clip(1))[y[~h]]
            P = dict(
                objective='multiclass',
                num_class=9,
                num_leaves=31,
                learning_rate=0.06,
                feature_fraction=0.35,
                bagging_fraction=0.5,
                bagging_freq=1,
                min_data_in_leaf=150,
                lambda_l2=50.0,
                verbose=-1,
                num_threads=TH,
                max_bin=127,
            )
            L = lgb.train(
                P, lgb.Dataset(X[~h], label=y[~h], weight=w / w.mean()), int(os.environ.get('NR', 500))
            ).predict(X[h], raw_score=True)
            L = L - np.logaddexp.reduce(L, 1)[:, None]
            np.savez(f'out/rawlgb_ho_{t}ho{"_e" if XE else ""}.npz', L=L, y=y[h])
            print(t, 'trees', X.shape, f'{time.time()-t0:.0f}s', flush=True)
        import glob

        PR = [(0, 3), (5, 6), (6, 8), (7, 8), (2, 6), (4, 5), (6, 7), (5, 8), (3, 5), (2, 5), (4, 6), (3, 4)]
        R = {}
        Q = np.load(f'out/rawlgb_ho_{t}ho.npz')
        Y = Q['y']
        W = (1 / np.bincount(Y, minlength=9).clip(1))[Y]

        def ev(L):
            d = {
                f'G{g+1}': auc(Y == g, L[:, g] - np.logaddexp.reduce(np.delete(L, g, 1), 1), sample_weight=W)
                for g in range(9)
            }
            d['rest'] = np.mean(list(d.values()))
            for a, b in PR:
                j = (Y == a) | (Y == b)
                d[f'{a+1}-{b+1}'] = auc(Y[j] == b, (L[:, b] - L[:, a])[j])
            d['logl'] = (W * L[np.arange(len(Y)), Y]).sum() / W.sum()
            return d

        R['trees'] = ev(Q['L'])
        fe = f'out/rawlgb_ho_{t}ho_e.npz'
        if os.path.exists(fe):
            R['trees e'] = ev(np.load(fe)['L'])
        for f in sorted(glob.glob(f'out/rawnn_ho_{t}ho*.npz')):
            q = np.load(f)
            assert (q['y'] == Y).all()
            L = q['L']
            n = os.path.basename(f)[len(f'rawnn_ho_{t}ho') : -4] or 'net'
            R[n] = ev(L)
            M = (L + Q['L']) / 2
            M = M - np.logaddexp.reduce(M, 1)[:, None]
            R[n + ' +trees'] = ev(M)
            if os.path.exists(fe) and os.environ.get('XT') == '1':
                M = (L + np.load(fe)['L']) / 2
                R[n + ' +trees e'] = ev(M - np.logaddexp.reduce(M, 1)[:, None])
        print(t)
        print(pd.DataFrame(R).T.round(4).to_string(), flush=True)
