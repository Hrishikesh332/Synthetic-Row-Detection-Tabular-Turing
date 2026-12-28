"""TabICLv2 on the features of nx.py, one problem per question instead of one problem for everything:
  D = real against the mixture of generators,  Dg = real against each generator,  Ag = each generator against the mixture of the other ones (the question of the attribution score)
python icg.py KS EVK GROUPS TABLES NAME=MODE:NREAL:NSYN:NFEAT:REPEATS[:opts] ..    opts: t = test rows join the examples, labelled by a draw from their current probability (PRUN)
-> sv/{NAME}_{t}.pkl {split: (src, blown, det, att)}: det = log ratio synthetic/real (n), att = log ratio generator/others (n x 9); None where the mode does not give it"""

import sys
from icb import *


def post(t, run=os.environ.get('PRUN', 'cv:cb6+pl1')):
    """class probabilities of the test rows (real, G1..G9) with the estimated composition"""
    te = load(t)[1]
    c = CO[t]
    pi = np.r_[len(te) - c['S'], np.maximum(c['n'], 0.02)]
    Q = []
    for g in run[3:].split('+'):
        for k, (s_, b_, P) in pd.read_pickle(f'cv/{g}_{t}.pkl').items():
            w = np.asarray(s_).astype(str) == 'test'
            q = P[w].astype(float)
            q[:, CL.index('G6')] += q[:, CL.index('G6b')]
            q = q[:, :10].clip(1e-6)
            Q.append(np.log(q / q.sum(1, keepdims=True)))
    L = np.mean(Q, 0) + np.log(pi)
    return np.exp(L - np.logaddexp.reduce(L, 1)[:, None])


def gain(M, b, w, seed=0):
    s = np.random.RandomState(7 + seed).permutation(len(b))[:30000]
    m = lgb.LGBMClassifier(
        n_estimators=60,
        num_leaves=15,
        learning_rate=0.1,
        colsample_bytree=0.3,
        min_child_samples=30,
        n_jobs=4,
        random_state=0,
        verbose=-1,
    ).fit(M[s], b[s], sample_weight=w[s] / w[s].mean())
    return np.argsort(-m.booster_.feature_importance('gain'))


def icl(Xc, yc, EX, seed, b=1500):
    from tabicl import TabICLClassifier

    e = TabICLClassifier(
        n_estimators=1,
        batch_size=1,
        device=C.DEV,
        random_state=seed,
        norm_methods=[('none', 'power')[seed % 2]],
        kv_cache=True,
    )
    e.fit(Xc, yc)
    lp = np.log((yc == 1).sum() / (yc == 0).sum())
    r = []
    for q in EX:
        p = np.concatenate([e.predict_proba(q[u : u + b])[:, 1] for u in range(0, len(q), b)]).clip(
            1e-5, 1 - 1e-5
        )
        r.append(np.log(p / (1 - p)) - lp)
    del e
    import gc

    gc.collect()
    torch.mps.empty_cache() if C.DEV == 'mps' else None
    return r


def run(t, ks, evk, groups, specs):
    specs = [s for s in specs if not os.path.exists(f'sv/{s[0]}_{t}.pkl')]
    if not specs:
        return
    t0 = time.time()
    M, y, ids, EX, ES, N0 = data(t, ks, evk, groups)
    TT = np.stack(data.test, 1)
    c = CO[t]
    pr = np.r_[1.0, np.maximum(c['pres'], 0.03)]
    nh = np.r_[0, np.maximum(c['n'], 0.3)]
    cnt = np.bincount(y, minlength=10)
    G = [g for g in range(1, 10) if cnt[g]]
    real = np.where(y == 0)[0]
    ORD = {}

    def feats_(key, b, w):
        if key not in ORD:
            ORD[key] = gain(M, b, w)
        return ORD[key]

    for name, mode, nr, ns, nf, rep, opt in specs:
        t2 = time.time()
        PO = post(t) if 't' in opt else None
        det = None
        att = None

        def one(key, pos, neg, wp, wn, npos, nneg, testlab):
            """positives / negatives as row numbers with sampling weights; testlab(draw of classes) -> -1 leave out, 0, 1"""
            idx = np.r_[pos, neg]
            b = np.r_[np.ones(len(pos), int), np.zeros(len(neg), int)]
            w = np.r_[wp / wp.sum(), wn / wn.sum()]
            order = feats_(key, b, w) if False else None
            if key not in ORD:
                ORD[key] = gain(M[idx], b, w)
            keep = ORD[key][:nf]
            med = np.nan_to_num(np.nanmedian(M[idx][:, keep], 0))
            f = lambda X: np.where(np.isfinite(X[:, keep]), X[:, keep], med).astype(np.float32)
            Z = [np.zeros(len(x)) for x in EX]
            EQ = [f(x) for x in EX]
            for i in range(rep):
                rs = np.random.RandomState(300 + i)
                P_ = rs.choice(pos, min(npos, (wp > 0).sum()), replace=False, p=wp / wp.sum())
                if key[0] == 'D':
                    a = rs.permutation(neg)
                    a = a[np.unique(ids[a], return_index=True)[1]]
                    N_ = rs.permutation(a)[:nneg]
                else:
                    N_ = rs.choice(neg, min(nneg, (wn > 0).sum()), replace=False, p=wn / wn.sum())
                Xc = [f(M[P_]), f(M[N_])]
                yc = [np.ones(len(P_), int), np.zeros(len(N_), int)]
                if PO is not None:
                    si = rs.randint(0, TT.shape[1], len(TT))
                    dr = (rs.rand(len(TT))[:, None] > PO.cumsum(1)).sum(1).clip(0, 9)
                    l = testlab(dr)
                    u = l >= 0
                    Xc.append(f(TT[np.arange(len(TT)), si][u]))
                    yc.append(l[u])
                pm = rs.permutation(nf)
                Xc = np.concatenate(Xc)[:, pm]
                yc = np.concatenate(yc).astype(int)
                for z, v in zip(Z, icl(Xc, yc, [q[:, pm] for q in EQ], i)):
                    z += v / rep
            return Z

        if mode == 'D':
            sy = np.where(y > 0)[0]
            det = one(
                'D',
                sy,
                real,
                (pr / pr[1:].sum())[y[sy]] / cnt[y[sy]],
                np.ones(len(real)),
                ns,
                nr,
                lambda d: (d > 0) * 1,
            )
        elif mode == 'Dg':
            LR = []
            for g in G:
                sy = np.where(y == g)[0]
                LR.append(
                    one(
                        f'D{g}',
                        sy,
                        real,
                        np.ones(len(sy)),
                        np.ones(len(real)),
                        ns,
                        nr,
                        lambda d: np.where(d == 0, 0, np.where(d == g, 1, -1)),
                    )
                )
            det = [
                np.logaddexp.reduce(np.stack([LR[i][j] + np.log(pr[g]) for i, g in enumerate(G)], 1), 1)
                for j in range(len(EX))
            ]
            lr = [np.stack([LR[i][j] for i in range(len(G))], 1) for j in range(len(EX))]
        elif mode == 'Ag':
            A = [np.zeros((len(x), 9)) for x in EX]
            for g in G:
                po = np.where(y == g)[0]
                ne = np.where((y > 0) & (y != g))[0]
                z = one(
                    f'A{g}',
                    po,
                    ne,
                    np.ones(len(po)),
                    (nh[y[ne]] / cnt[y[ne]]),
                    ns,
                    nr,
                    lambda d: np.where(d == 0, -1, (d == g) * 1),
                )
                for j in range(len(EX)):
                    A[j][:, g - 1] = z[j]
            att = A
        r = {
            k: (
                s_,
                b_,
                None if det is None else det[j].astype(np.float32),
                None if att is None else att[j].astype(np.float32),
                lr[j].astype(np.float32) if mode == 'Dg' else None,
            )
            for j, (k, s_, b_) in enumerate(ES)
        }
        pd.to_pickle(r, f'sv/{name}_{t}.pkl')
        print(
            t,
            name,
            mode,
            nr,
            ns,
            nf,
            rep,
            opt,
            'queries',
            sum(map(len, EX)),
            '%.0fs' % (time.time() - t2),
            flush=True,
        )


if __name__ == '__main__':
    a = sys.argv
    sp = []
    for x in a[5:]:
        n, v = x.split('=')
        v = v.split(':')
        sp.append((n, v[0], int(v[1]), int(v[2]), int(v[3]), int(v[4]), v[5] if len(v) > 5 else ''))
    for t in a[4].split(','):
        try:
            run(t, [key(x) for x in a[1].split(',')], [key(x) for x in a[2].split(',')], a[3].split(','), sp)
        except Exception as e_:
            import traceback

            print('FAIL', t, repr(e_)[:200], traceback.format_exc()[-400:], flush=True)
            torch.mps.empty_cache()
