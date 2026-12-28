"""TabICLv2 as a detector (real against synthetic) on the features of nx.py; output in the form of cv/TAG_t.pkl so that loc.py can blend it (the synthetic part is spread evenly over the generators).
python icb.py KS EVK GROUPS TABLES NAME=REAL:SYN:NFEAT:NEST[:opts] [NAME=..]      the synthetic rows of the context are drawn with the probability that the generator occurs in the table (out/compo3_w2.pkl)
opts: r = random half of the features in each repeat, d = distinct real rows first"""

import sys
from nx import *

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)) + '/store/lib_icl']
os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')
import cde as C, lightgbm as lgb

CO = pd.read_pickle('out/compo3_w2.pkl')


def data(t, ks, evk, groups):
    M, Y, SK, EX, ES, N0 = [], [], [], [], [], None
    TS = []
    hid = set(halves(t, 0, False)[2].row_id)
    for k in sorted(ks + evk, key=lambda k: -sum(has(t, k, g) for g in groups)):
        X, names, src, bl, full = blk(t, k, groups)
        N0 = N0 or names
        X = align(X, names, N0).astype(np.float32)
        src = np.asarray(src).astype(str)
        if k in evk:
            q = ~np.char.startswith(src, 'o_') & (src != 'R') & (src != 'A')
            EX.append(X[q])
            ES.append((k, src[q], bl[q]))
            continue
        TS.append(X[src == 'test'])
        tn = ~np.isin(src, ['test', 'L', 'H']) & ~np.array([any(a.startswith(d) for d in DROP) for a in src])
        M.append(X[tn])
        Y.append(np.array([CL.index(cl_of(a, b).replace('G6b', 'G6')) for a, b in zip(src[tn], bl[tn])]))
        ra = halves(t, int(str(k).lstrip('f')), str(k)[0] == 'f')[0].row_id.values
        ra = (
            np.array([x for x in ra if x not in hid])
            if str(k)[0] == 'f' and os.environ.get('DROPH') == '1'
            else ra
        )
        id_ = np.full(tn.sum(), '', dtype=object)
        a_ = src[tn] == 'A'
        assert a_.sum() <= len(ra), (t, k, a_.sum(), len(ra))
        id_[a_] = ra[: a_.sum()]
        SK.append(id_)
    data.test = TS
    return np.concatenate(M), np.concatenate(Y), np.concatenate(SK), EX, ES, N0


def preal(t, run=os.environ.get('PRUN', 'cv:cb6+pl1')):
    """probability that a test row is real with the estimated composition: from a finished run (name) or from cross-split models that never saw the held-out real rows (cv:TAG+TAG)"""
    global RUN_
    te = load(t)[1]
    c = CO[t]
    pi = np.r_[len(te) - c['S'], np.maximum(c['n'], 0.02)]
    if run[:3] == 'cv:':
        Q = []
        for g in run[3:].split('+'):
            for k, (s_, b_, P) in pd.read_pickle(f'cv/{g}_{t}.pkl').items():
                w = np.asarray(s_).astype(str) == 'test'
                q = P[w].astype(float)
                q[:, CL.index('G6')] += q[:, CL.index('G6b')]
                q = q[:, :10].clip(1e-6)
                Q.append(np.log(q / q.sum(1, keepdims=True)))
        L = np.mean(Q, 0)
    else:
        if 'RUN_' not in globals():
            RUN_ = pd.read_pickle(f'out/build21_{run}.pkl')
        ix, L = RUN_[t][:2]
        L = pd.DataFrame(L, index=ix).loc['test'].reindex(te.row_id.values).values
    L = L + np.log(pi)
    return np.exp(L[:, 0] - np.logaddexp.reduce(L, 1))


def run(t, ks, evk, groups, specs):
    from tabicl import TabICLClassifier

    specs = [s for s in specs if not os.path.exists(f'cv/{s[0]}_{t}.pkl')]
    if not specs:
        return
    t0 = time.time()
    M, y, sk, EX, ES, N0 = data(t, ks, evk, groups)
    pr = np.r_[1.0, np.maximum(CO[t]['pres'], 0.03)]
    b = (y > 0) * 1
    cnt = np.bincount(y, minlength=len(CL))
    w = np.where(b == 1, (pr / pr[1:].sum())[np.minimum(y, 9)] / cnt[y].clip(1), 1 / cnt[0])
    w = w / w.mean()
    rs = np.random.RandomState(7)
    s = rs.permutation(len(y))[:30000]
    m = lgb.LGBMClassifier(
        n_estimators=80,
        num_leaves=15,
        learning_rate=0.1,
        colsample_bytree=0.3,
        min_child_samples=30,
        n_jobs=4,
        random_state=0,
        verbose=-1,
    ).fit(M[s], b[s], sample_weight=w[s])
    order = np.argsort(-m.booster_.feature_importance('gain'))
    t1 = time.time()
    for name, nr, ns, nf, nest, opt in specs:
        t2 = time.time()
        keep = order[:nf]
        med = np.nan_to_num(np.nanmedian(M[:, keep], 0))
        f = lambda X, c: np.where(np.isfinite(X[:, keep[c]]), X[:, keep[c]], med[c]).astype(np.float32)
        Z = [np.zeros(len(x)) for x in EX]
        for i in range(nest):
            rs = np.random.RandomState(100 + i)
            re = np.where(b == 0)[0]
            sy = np.where(b == 1)[0]
            a = rs.permutation(re)
            a = a[np.unique(sk[a], return_index=True)[1]] if 'd' in opt else a
            a = rs.permutation(a)[:nr]
            ns_ = int(round(ns / nr * len(a))) if 'd' in opt else ns
            p = w[sy] / w[sy].sum()
            d = rs.choice(sy, min(ns_, len(sy)), replace=False, p=p)
            c = np.r_[a, d]
            col = np.sort(rs.permutation(nf)[: nf // 2]) if 'r' in opt else rs.permutation(nf)
            e = TabICLClassifier(
                n_estimators=1,
                batch_size=1,
                device=C.DEV,
                random_state=i,
                norm_methods=[('none', 'power')[i % 2]],
                kv_cache=True,
            )
            Xc, yc = f(M[c], col), b[c]
            if 't' in opt:
                TT = np.stack(data.test, 1)
                pr_ = preal(t)
                si = rs.randint(0, TT.shape[1], len(TT))
                xt = TT[np.arange(len(TT)), si]
                yt = (rs.rand(len(TT)) > pr_) * 1
                use = np.ones(len(TT), bool) if 'u' not in opt else yt == 0
                Xc = np.concatenate([Xc, f(xt[use], col)])
                yc = np.r_[yc, yt[use]]
            e.fit(Xc, yc)
            lp = np.log((yc == 1).sum() / (yc == 0).sum())
            for j, x in enumerate(EX):
                q = f(x, col)
                p = np.concatenate(
                    [e.predict_proba(q[u : u + 1500])[:, 1] for u in range(0, len(q), 1500)]
                ).clip(1e-5, 1 - 1e-5)
                Z[j] += (np.log(p / (1 - p)) - lp) / nest
            del e
            import gc

            gc.collect()
            torch.mps.empty_cache()
        r = {}
        for (k, s_, b_), z in zip(ES, Z):
            p = 1 / (1 + np.exp(-z))
            P = np.repeat(((1 - p) * 0 + p / 9)[:, None], len(CL), 1)
            P[:, 0] = 1 - p
            g6, g = CL.index('G6b'), CL.index('G6')
            P[:, g6] = P[:, g] / 2
            P[:, g] = P[:, g] / 2
            r[k] = (s_, b_, P.astype(np.float32))
        pd.to_pickle(r, f'cv/{name}_{t}.pkl')
        print(
            t,
            name,
            'real',
            len(a),
            'syn',
            len(d),
            'features',
            nf,
            'repeats',
            nest,
            opt,
            'queries',
            sum(map(len, EX)),
            'prepare %.0fs run %.0fs' % (t1 - t0, time.time() - t2),
            flush=True,
        )


if __name__ == '__main__':
    a = sys.argv
    sp = []
    for x in a[5:]:
        n, v = x.split('=')
        v = v.split(':')
        sp.append((n, int(v[0]), int(v[1]), int(v[2]), int(v[3]), v[4] if len(v) > 4 else ''))
    for t in a[4].split(','):
        try:
            run(t, [key(x) for x in a[1].split(',')], [key(x) for x in a[2].split(',')], a[3].split(','), sp)
        except Exception as e_:
            print('FAIL', t, repr(e_)[:200], flush=True)
            torch.mps.empty_cache()
