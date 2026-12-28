"""LightGBM partners with a masked softmax (generators absent from a fit do not compete there); several settings on one loading of the rows.
python lgm.py "NAME:NTR=350,LV=20;NAME2:.." TRAINSPEC EVALSPEC GROUPS TABLE THREADS    -> cv/{NAME}{i}_{t}.pkl
settings: NTR trees, LV leaves, LRT rate, CSB column share, MCS rows per leaf, SBS row share, L2, XT=1 random thresholds, MSK=1 masked objective, LS label smoothing (masked objective), SEED, GAM min gain, BY column share per split, OBJ=1 attribution only (real rows left out, class 'real' masked everywhere), OBJ=2 real against synthetic (-> sv/{NAME}{i}_{t}.pkl, log ratio)"""

import sys, gc, os

if os.environ.get('LGFIN') == '3':
    from fin3 import *
else:
    from fin import *
DEF = dict(
    NTR=350,
    LV=20,
    LRT=0.05,
    CSB=0.15,
    MCS=30,
    SBS=0.6,
    L2=50.0,
    XT=0,
    MSK=1,
    LS=0.0,
    SEED=0,
    GAM=0.0,
    BY=1.0,
    MXB=63,
    SM=0.0,
    OBJ=0,
    GW=1.0,
)


def cfg(s):
    n, _, r = s.partition(':')
    d = dict(DEF)
    d.update({k: type(DEF[k])(float(v)) for k, v in (x.split('=') for x in r.split(',') if x)})
    return n, d


import numba as nb


@nb.njit(parallel=True, fastmath=True, cache=True)
def _gh(P, y, w, pid, A, ls, f, g, h):
    n, K = P.shape
    for i in nb.prange(n):
        a = A[pid[i]]
        m = -1e300
        nk = 0
        for k in range(K):
            if not a[k]:
                nk += 1
                m = max(m, P[i, k])
        s = 0.0
        for k in range(K):
            if not a[k]:
                s += np.exp(P[i, k] - m)
        for k in range(K):
            if a[k]:
                g[i, k] = 0.0
                h[i, k] = 1e-9
                continue
            p = np.exp(P[i, k] - m) / s
            t = (1 - ls) * (1.0 if y[i] == k else 0.0) + ls / nk
            g[i, k] = (p - t) * w[i]
            h[i, k] = max(f * p * (1 - p) * w[i], 1e-9)


def fobj(y, w, pid, A_, ls):
    n, K = len(y), len(CL)
    A = np.zeros((1, K), bool) if A_ is None else np.asarray(A_, bool)
    pd_ = np.zeros(n, np.int64) if pid is None else np.asarray(pid, np.int64)
    y_ = np.asarray(y, np.int64)
    w_ = np.asarray(w, np.float64)
    nb.set_num_threads(min(int(os.environ.get('NBT', 4)), nb.config.NUMBA_NUM_THREADS))

    def g(pred, ds):
        p = np.asfortranarray(pred.reshape(n, K, order='F') if pred.ndim == 1 else pred)
        G = np.empty((n, K), np.float32, order='F')
        H = np.empty((n, K), np.float32, order='F')
        _gh(p, y_, w_, pd_, A, ls, K / (K - 1), G, H)
        return G, H

    return g


def soft(z):
    z = z - z.max(1, keepdims=True)
    p = np.exp(z)
    return (p / p.sum(1, keepdims=True)).astype(np.float32)


if __name__ == '__main__':
    import lightgbm as lgb

    C = [cfg(s) for s in sys.argv[1].split(';') if s]
    TR, EG, G, t, th = (
        spec(sys.argv[2]),
        [spec(x) for x in sys.argv[3].split('|')],
        sys.argv[4].split(','),
        sys.argv[5],
        int(sys.argv[6]),
    )
    EV = list(dict.fromkeys(sum(EG, [])))
    C = [c for c in C if not os.path.exists(f'cv/{c[0]}{len(EG)-1}_{t}.pkl')]
    if not C:
        sys.exit()
    t0 = time.time()
    M, y, w, _, EX, ES, _, N0 = rows_(t, TR, EV, G, [], 4, 0)
    na = rows_.n9
    PX, PS, _ = rows_.extra
    pid, A_ = na if na is not None else (None, None)
    D = None
    print(t, M.shape, 'load %.0fs' % (time.time() - t0), flush=True)
    for name, c in C:
        t1 = time.time()
        P = dict(
            num_class=len(CL),
            num_leaves=c['LV'],
            learning_rate=c['LRT'],
            feature_fraction=c['CSB'],
            feature_fraction_bynode=c['BY'],
            min_data_in_leaf=c['MCS'],
            bagging_fraction=c['SBS'],
            bagging_freq=1,
            lambda_l2=c['L2'],
            max_bin=c['MXB'],
            num_threads=th,
            verbose=-1,
            seed=c['SEED'],
            extra_trees=bool(c['XT']),
            min_gain_to_split=c['GAM'],
            path_smooth=c['SM'],
            force_col_wise=True,
            feature_pre_filter=False,
        )
        if D is None or D.mxb != c['MXB']:
            D = lgb.Dataset(
                M,
                label=y,
                weight=None if c['MSK'] else w,
                params=dict(max_bin=c['MXB'], verbose=-1, num_threads=th, feature_pre_filter=False),
                free_raw_data=False,
            ).construct()
            D.mxb = c['MXB']
        if c['OBJ'] == 1:
            q = np.where(y > 0)[0]
            A2 = np.zeros((1 if A_ is None else len(A_), len(CL)), bool) if A_ is None else A_.copy()
            A2[:, 0] = True
            p2 = np.zeros(len(q), int) if pid is None else pid[q]
            w2 = w[q] / w[q].mean()
            E_ = D.subset(q)
            P['objective'] = fobj(y[q], w2, p2, A2, c['LS'])
            m = lgb.train(P, E_, num_boost_round=c['NTR'])
        elif c['OBJ'] == 2:
            b = (y > 0).astype(np.float32)
            w2 = w.copy()
            w2[y == 0] *= w2[y > 0].sum() / w2[y == 0].sum()
            w2 /= w2.mean()
            D.set_weight(None)
            P.pop('num_class')
            P['objective'] = lambda pr, ds: (lambda p: ((p - b) * w2, np.maximum(p * (1 - p) * w2, 1e-9)))(
                1 / (1 + np.exp(-pr))
            )
            m = lgb.train(P, D, num_boost_round=c['NTR'])
        elif c['MSK']:
            D.set_weight(None)
            P['objective'] = fobj(y, w, pid, A_, c['LS'])
        else:
            D.set_weight(w)
            P['objective'] = 'multiclass'
        if c['OBJ'] == 2:
            z = [m.predict(X, raw_score=True).astype(np.float32) for X in EX]
            Q = {(sf, str(k)): (s_, b_, p, None, None) for (sf, k, s_, b_), p in zip(ES, z)}
            for i, E1 in enumerate(EG):
                pd.to_pickle({key(k): Q[(sf, str(key(k)))] for sf, k in E1}, f'sv/{name}{i}_{t}.pkl')
            pd.to_pickle({}, f'cv/{name}{len(EG)-1}_{t}.done')
            print(
                t,
                name,
                {k: v for k, v in c.items() if v != DEF[k]},
                'train %.0fs' % (time.time() - t1),
                flush=True,
            )
            del m
            gc.collect()
            continue
        if c['OBJ'] == 0:
            m = lgb.train(P, D, num_boost_round=c['NTR'])
        A3 = None
        if c['OBJ'] == 1:
            soft_ = lambda z: np.column_stack([np.full(len(z), 0.1, np.float32), soft(z[:, 1:]) * 0.9])
        else:
            soft_ = soft
        for it in [0] + [int(x) for x in os.environ.get('CK', '').split(',') if x and int(x) < c['NTR']]:
            nm_ = name + (f'q{it}' if it else '')
            kw = dict(num_iteration=it) if it else {}
            pr = (
                (lambda X: soft_(m.predict(X, raw_score=True, num_threads=th, **kw)))
                if c['MSK'] or c['OBJ']
                else (lambda X: m.predict(X, num_threads=th, **kw).astype(np.float32))
            )
            store(nm_, '', t, EG, ES, [pr(X) for X in EX])
            if ALLP and PX:
                pd.to_pickle(
                    {(sf, k): (src, bl, pr(X)) for (sf, k, src, bl), X in zip(PS, PX)}, f'cv/{nm_}p_{t}.pkl'
                )
        print(
            t,
            name,
            {k: v for k, v in c.items() if v != DEF[k]},
            'train %.0fs' % (time.time() - t1),
            flush=True,
        )
        del m
        gc.collect()
