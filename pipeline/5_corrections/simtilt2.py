"""simtilt.py for the generators 3 and 8 only, with everything stored for later combinations: corrections of tilt.py (tree) and tiltp.py (prior, several factors KAP on the prior covariance; joint EM of both generators), on further rows of the pseudo-real fit.
python simtilt2.py TABLES WORKERS OUT -> big/simt/{OUT}_{t}.pkl     env NF, THR, GT"""

import sys, os

_a = sys.argv[1:]
sys.argv = ['x']
sys.path.insert(0, '.')
os.environ.setdefault('KAP', '1')
from simtilt import *

a = _a
GT = [int(x) for x in os.environ.get('GT', '3,8').split(',')]
KA = [float(x) for x in os.environ.get('KA', '.25,.5,1,2,4').split(',')]
OD = 'big/simt'
os.makedirs(OD, exist_ok=True)


def one(t):
    t0 = time.time()
    z = np.load(f'{D}/{t}.npz', allow_pickle=True)
    y = z['y'].astype(int)
    F = z['F'].astype(int)
    N, C = z['N'], z['C']
    n = np.asarray(K[t]['n'], float)
    P = [g for g in range(1, 10) if n[g - 1] >= 20]
    G = [g for g in GT if g in P]
    if not G:
        return t, None, 0, 0
    if os.environ.get('G8H'):
        import prod
        from rawnb import setup, parts
        from gcheck import rows

        tr_, te_, D_, fe_, num_, cat_, X_, isn_, h_ = setup(t)
        q8 = []
        for k in range(1000, 1013):
            if not os.path.exists(f'rows_th/{t}_f{k}.pkl'):
                continue
            n8, c8 = parts(rows(t, k, 'rows_th')['G8'][fe_], fe_, isn_, num_, cat_, D_)
            q8.append((n8.astype(N.dtype), c8.astype(C.dtype), k))
        keep = ~((y == 8) & np.isin(F, [k for *_, k in q8]))
        N = np.vstack([N[keep]] + [q[0] for q in q8])
        C = np.vstack([C[keep]] + [q[1] for q in q8])
        y = np.r_[y[keep], np.concatenate([np.full(len(q[0]), 8) for q in q8])]
        F = np.r_[F[keep], np.concatenate([np.full(len(q[0]), q[2]) for q in q8])]
    X = np.hstack([N, C.astype(np.float32)])
    rs = np.random.RandomState(100 + int(t[1:]))
    m = (F >= 1000) & (F < 1050)
    fs = [f for f in np.unique(F[m]) if all(((y == g) & (F == f)).sum() >= 500 for g in P)]
    H = list(rs.permutation([f for f in fs if f < 1013] if os.environ.get('G8H') else fs)[:NF])
    O = []
    lab = {g: j for j, g in enumerate(P)}
    ok = (
        np.isin(y, P)
        & ~np.isin(F, H)
        & ~((y == 8) & (F >= 1000) & (F < 1013) & bool(os.environ.get('G8H')))
        & (((F >= 1000) & (F < 1700)) | ((F >= 200) & (F < 500)) | ((F < 0) & np.isin(y, [1, 2, 4, 5, 7])))
    )
    i = np.concatenate([rs.permutation(np.where(ok & (y == g))[0])[:14000] for g in P])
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
        220,
    )
    t1 = time.time()
    cop = {}
    pri = {}
    for g in G:
        q = (
            (y == g)
            & (((F >= 1000) & (F < 1700)) | ((F >= 200) & (F < 500)))
            & ~np.isin(F, H)
            & ~((g == 8) & (F >= 1000) & (F < 1013) & bool(os.environ.get('G8H')))
        )
        fv, fn = np.unique(F[q], return_counts=True)
        fv = fv[fn >= 150]
        fv = np.sort(rs.permutation(fv)[:80])
        c = np.where(q & np.isin(F, fv))[0]
        cop[g] = (np.sort(rs.permutation(c)[:8000]), fv, c)
    for f in H:
        te, ev = [], []
        for g in P:
            j = rs.permutation(np.where((y == g) & (F == f))[0])
            k = min(int(round(n[g - 1])), len(j) - 200)
            te.append(j[:k])
            ev.append(j[k : k + 400])
        yt = np.concatenate([[g] * len(v) for g, v in zip(P, te)])
        ye = np.concatenate([[g] * len(v) for g, v in zip(P, ev)])
        te, ev = np.concatenate(te), np.concatenate(ev)
        cn = np.array([(yt == g).sum() for g in P], float)
        lc = np.log(cn / cn.sum())
        Lt = np.log(b.predict(X[te]) + 1e-9)
        Le = np.log(b.predict(X[ev]) + 1e-9)
        R = {}
        Q = np.exp(nm(Lt + lc))
        BS = {}
        for g in G:
            c0, fv, c = cop[g]
            w0 = Q[:, lab[g]]
            if w0.sum() < 10:
                continue
            r, r0 = tree_tilt(X[c0], X[te], w0, X[ev], int(f))
            R['tree', g] = (r, r0.astype(np.float32))
            al = np.r_[c0, c]
            XA, XE = TP.bins(N[al], C[al], np.vstack([N[te], N[ev]]), np.vstack([C[te], C[ev]]))
            X0 = XA[: len(c0)]
            Xc = XA[len(c0) :]
            Fc = F[c]
            p = X0.shape[1]
            if g not in pri:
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
                pri[g] = (mu, np.linalg.inv(S).astype(np.float32))
            mu, P1 = pri[g]
            Xt, Xe = XE[: len(te)], XE[len(te) :]
            BS[g] = (X0, Xt, Xe, mu, P1)
            u = np.where(w0 > 0.01)[0]
            Xu = Xt[u]
            for ka in KA:
                bt = mu * 0
                W = w0[u].copy()
                for em in range(4):
                    bt = TP.newton(X0, (W @ Xu) / W.sum(), W.sum(), P1 / ka, mu, bt, it=3 if em == 0 else 2)
                    e = np.exp((Xu @ bt - TP.norm(X0, bt)).clip(-15, 15))
                    W = w0[u] * e / (1 - w0[u] + w0[u] * e)
                R[f'p{ka}', g] = (Xe @ bt - TP.norm(X0, bt), None)
            own = yt == g
            bt = TP.newton(X0, Xt[own].mean(0), float(own.sum()), P1, mu, mu * 0, it=6)
            R['known', g] = (Xe @ bt - TP.norm(X0, bt), None)
            rest = np.setdiff1d(np.where((y == g) & (F == f))[0], ev)
            XR, _ = TP.bins(N[np.r_[c0, c]], C[np.r_[c0, c]], N[rest], C[rest])
            XR = TP.bins(N[np.r_[c0, c]], C[np.r_[c0, c]], N[rest], C[rest])[1]
            bt = TP.newton(X0, XR.mean(0), float(len(rest)), P1, mu, mu * 0, it=6)
            R['fit', g] = (Xe @ bt - TP.norm(X0, bt), None)
        if len(BS) == 2:
            for ka in (0.5, 1, 2):
                bt = {g: BS[g][3] * 0 for g in BS}
                L = Lt.copy()
                for em in range(5):
                    q = np.exp(nm(L + lc))
                    for g in BS:
                        X0, Xt, Xe, mu, P1 = BS[g]
                        W = q[:, lab[g]]
                        bt[g] = TP.newton(
                            X0, (W @ Xt) / W.sum(), W.sum(), P1 / ka, mu, bt[g], it=3 if em == 0 else 2
                        )
                    L = Lt.copy()
                    for g in BS:
                        L[:, lab[g]] += (BS[g][1] @ bt[g] - TP.norm(BS[g][0], bt[g])).clip(-15, 15)
                for g in BS:
                    R[f'j{ka}', g] = (BS[g][2] @ bt[g] - TP.norm(BS[g][0], bt[g]), None)
        O.append(
            dict(
                t=t,
                f=int(f),
                P=P,
                ye=ye.astype(np.int8),
                Le=Le.astype(np.float32),
                lc=lc,
                cn=cn,
                R={k: (v[0].astype(np.float32), v[1]) for k, v in R.items()},
            )
        )
    pd.to_pickle(O, f'{OD}/{a[2]}_{t}.pkl')
    return t, len(O), t1 - t0, time.time() - t0


if __name__ == '__main__':
    for t, o, s1, s2 in Parallel(int(a[1]), return_as='generator_unordered', batch_size=1)(
        delayed(one)(t) for t in a[0].split(',')
    ):
        print(t, o, f'{s1:.0f}/{s2:.0f}s', flush=True)
