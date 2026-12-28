"""Full simulation of the fit-specific corrections (tilt.py, tiltp.py): one of my own simulated fits plays the real fit of the table.  Base model = trees on the plain values, trained without these fits; the pseudo test holds as many rows of every generator as the real test;
the correction is learned from these rows alone (posterior of the base model, no labels), the AUC of every attribution column is measured on further rows of the same fit, whose labels are known.
python simtilt.py TABLES WORKERS OUT     env NF pseudo fits per table (5), GT generators to correct (3,6,7,8,9), THR threads of the base model (2)"""

import sys, os

a = sys.argv[1:]
sys.argv = ['x']
sys.path.insert(0, '.')
import numpy as np, pandas as pd, lightgbm as lgb, time
from joblib import Parallel, delayed

os.environ.setdefault('KAP', '1')
import tiltp as TP
from sklearn.metrics import roc_auc_score as auc

D = 'big/rawnn14'
NF = int(os.environ.get('NF', 5))
GT = [int(x) for x in os.environ.get('GT', '3,6,7,8,9').split(',')]
THR = int(os.environ.get('THR', 2))
K = pd.read_pickle('out/compo3_w3sub_v27g2.pkl')
nm = lambda B: B - np.logaddexp.reduce(B, 1)[:, None]
NE = 300


def tree_tilt(X0, Xt, w0, Xe, seed, NR=120, LVS=6):
    """tilt.py: copies against the test rows weighted with the posterior; five models on 80 % of the rows each, mean over the models for the evaluation rows (as for the labelled rows)"""
    r = np.zeros(len(Xe))
    rs = np.random.RandomState(seed)
    fT = rs.randint(0, 5, len(Xt))
    fc = rs.randint(0, 5, len(X0))
    u = w0 > 0.02
    r0 = np.zeros(len(X0))
    for f in range(5):
        tr = fc != f
        ut = u & (fT != f)
        W = np.r_[np.ones(tr.sum()), w0[ut] * tr.sum() / w0[ut].sum()]
        m = lgb.train(
            dict(
                objective='binary',
                learning_rate=0.05,
                num_leaves=LVS,
                min_data_in_leaf=20,
                min_sum_hessian_in_leaf=1.0,
                feature_fraction=0.5,
                bagging_fraction=0.7,
                bagging_freq=1,
                lambda_l2=30,
                num_threads=THR,
                verbose=-1,
                seed=f + seed,
            ),
            lgb.Dataset(
                np.vstack([X0[tr], Xt[ut]]), label=np.r_[np.zeros(tr.sum()), np.ones(ut.sum())], weight=W
            ),
            NR,
        )
        r += m.predict(Xe, raw_score=True) / 5
        r0[fc == f] = m.predict(X0[fc == f], raw_score=True)
    return r, r0


def one(t):
    t0 = time.time()
    z = np.load(f'{D}/{t}.npz', allow_pickle=True)
    y = z['y'].astype(int)
    F = z['F'].astype(int)
    N, C = z['N'], z['C']
    n = np.asarray(K[t]['n'], float)
    P = [g for g in range(1, 10) if n[g - 1] >= 20]
    X = np.hstack([N, C.astype(np.float32)])
    rs = np.random.RandomState(int(t[1:]))
    m = (F >= 1000) & (F < 1050)
    fs = [
        f
        for f in np.unique(F[m])
        if all(
            ((y == g) & (F == f)).sum() >= NE + n[g - 1] * 1.0 + 20 or ((y == g) & (F == f)).sum() >= 500
            for g in P
        )
    ]
    H = list(rs.permutation(fs)[:NF])
    o = []
    ok = (
        np.isin(y, P)
        & ~np.isin(F, H)
        & (((F >= 1000) & (F < 1700)) | ((F >= 200) & (F < 500)) | ((F < 0) & np.isin(y, [1, 2, 4, 5, 7])))
    )
    i = np.concatenate([rs.permutation(np.where(ok & (y == g))[0])[:14000] for g in P])
    lab = {g: j for j, g in enumerate(P)}
    b = lgb.train(
        dict(
            objective='multiclass',
            num_class=len(P),
            num_leaves=31,
            learning_rate=0.08,
            min_data_in_leaf=40,
            feature_fraction=0.6,
            bagging_fraction=0.7,
            bagging_freq=1,
            lambda_l2=10,
            max_bin=127,
            num_threads=THR,
            verbose=-1,
        ),
        lgb.Dataset(X[i], label=np.array([lab[g] for g in y[i]])),
        int(os.environ.get('BR', 220)),
    )
    t1 = time.time()
    cop = {}
    pri = {}
    for g in GT:
        if g not in P:
            continue
        q = (y == g) & (((F >= 1000) & (F < 1700)) | ((F >= 200) & (F < 500))) & ~np.isin(F, H)
        fv, fn = np.unique(F[q], return_counts=True)
        fv = fv[fn >= 150]
        fv = np.sort(rs.permutation(fv)[:60])
        c = np.where(q & np.isin(F, fv))[0]
        cop[g] = (np.sort(rs.permutation(c)[:8000]), fv, c)
    for f in H:
        te, ev = [], []
        for g in P:
            j = rs.permutation(np.where((y == g) & (F == f))[0])
            k = int(round(n[g - 1]))
            k = min(k, len(j) - 200)
            te.append(j[:k])
            ev.append(j[k : k + NE])
        yt = np.concatenate([[g] * len(v) for g, v in zip(P, te)])
        ye = np.concatenate([[g] * len(v) for g, v in zip(P, ev)])
        te, ev = np.concatenate(te), np.concatenate(ev)
        cn = np.array([(yt == g).sum() for g in P], float)
        lc = np.log(cn / cn.sum())
        we = np.array([cn[lab[g]] / (ye == g).sum() for g in ye])
        Lt = np.log(b.predict(X[te]) + 1e-9)
        Le = np.log(b.predict(X[ev]) + 1e-9)
        Q = np.exp(nm(Lt + lc))
        R = {}
        for g in cop:
            c0, fv, c = cop[g]
            w0 = Q[:, lab[g]]
            if w0.sum() < 12:
                continue
            r, r0 = tree_tilt(X[c0], X[te], w0, X[ev], int(f))
            R['tree', g] = (r, r0)
            al = np.r_[c0, c]
            key = (g,)
            XA, XE = TP.bins(N[al], C[al], np.vstack([N[te], N[ev]]), np.vstack([C[te], C[ev]]))
            X0 = XA[: len(c0)]
            Xc = XA[len(c0) :]
            Fc = F[c]
            p = X0.shape[1]
            if key not in pri:
                R2 = np.eye(p, dtype=np.float32) * 2.0
                B = np.array(
                    [
                        TP.newton(
                            X0,
                            Xc[Fc == q].mean(0),
                            float((Fc == q).sum()),
                            R2,
                            np.zeros(p, np.float32),
                            np.zeros(p, np.float32),
                            it=6,
                            tol=0.02,
                        )
                        for q in fv
                    ]
                )
                mu = B.mean(0)
                S = np.cov(B.T)
                S = (1 - TP.AL) * S + TP.AL * np.diag(np.diag(S)) + 1e-3 * np.eye(p)
                pri[key] = (mu, np.linalg.inv(S).astype(np.float32))
            mu, P1 = pri[key]
            Xt, Xe = XE[: len(te)], XE[len(te) :]
            u = np.where(w0 > 0.01)[0]
            bt = mu * 0
            G = w0[u].copy()
            Xu = Xt[u]
            for em in range(4):
                bt = TP.newton(X0, (G @ Xu) / G.sum(), G.sum(), P1, mu, bt, it=3 if em == 0 else 2)
                e = np.exp((Xu @ bt - TP.norm(X0, bt)).clip(-15, 15))
                G = w0[u] * e / (1 - w0[u] + w0[u] * e)
            v = Xe @ bt - TP.norm(X0, bt)
            R['prior', g] = (v, np.zeros(1))

        def au(L):
            s = L + lc
            A = {}
            for g in P:
                j = lab[g]
                q = s[:, j] - np.logaddexp.reduce(np.delete(s, j, 1), 1)
                A[g] = auc(ye == g, q, sample_weight=we)
            return A

        def ll(L):
            s = nm(L + lc)
            return float((we * s[np.arange(len(ye)), [lab[g] for g in ye]]).sum())

        base = au(Le)
        o.append(
            dict(t=t, f=int(f), m='base', gs='-', lam=0, ll=ll(Le), **{f'G{g}': v for g, v in base.items()})
        )
        for kind in ('tree', 'prior'):
            for gs, GS in (('38', (3, 8)), ('all', tuple(GT))) + tuple((str(g), (g,)) for g in GT):
                for lam in (0.25, 0.5, 0.75, 1.0) if gs in ('38', 'all') else (0.5, 1.0):
                    L = Le.copy()
                    hit = 0
                    for g in GS:
                        if (kind, g) in R:
                            r, r0 = R[kind, g]
                            L[:, lab[g]] += lam * r - np.log(np.mean(np.exp((lam * r0).clip(-20, 20))))
                            hit += 1
                    if hit:
                        A = au(L)
                        o.append(
                            dict(
                                t=t,
                                f=int(f),
                                m=kind,
                                gs=gs,
                                lam=lam,
                                ll=ll(L),
                                **{f'G{g}': v for g, v in A.items()},
                            )
                        )
    return t, o, t1 - t0, time.time() - t0


if __name__ == '__main__':
    al = []
    for t, o, s1, s2 in Parallel(int(a[1]), return_as='generator_unordered', batch_size=1)(
        delayed(one)(t) for t in a[0].split(',')
    ):
        al += o
        pd.to_pickle(pd.DataFrame(al), f'out/{a[2]}.pkl')
        d = pd.DataFrame(o)
        g = [c for c in d if c[0] == 'G' and c[1:].isdigit()]
        d['A'] = d[g].mean(1)
        b = d[d.m == 'base'].set_index('f').A
        print(
            t,
            'base %.4f' % b.mean(),
            ' '.join(
                f'{m}-{q}-{l}:{(x.set_index("f").A-b).mean():+.4f}'
                for (m, q, l), x in d[d.gs.isin(['38', 'all'])].groupby(['m', 'gs', 'lam'])
            ),
            f'{s1:.0f}/{s2:.0f}s',
            flush=True,
        )
