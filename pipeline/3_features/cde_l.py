"""Light version of the plausibility features for splits that only serve as training data: only a random part of the copies and of the A rows is scored, one context per column (all reference rows + 80 % of the likely-real test rows,
the same size as in cde_x with 5 folds). Same features as cde_x(modes=('all',), rall=True).   python cde_l.py INDIR OUTDIR(cde folder) [TABLES] [SPLITS]     env NA, NN, NO = rows per source (real A rows, new copies, old copies)"""

import os, sys, time, glob, warnings

warnings.filterwarnings('ignore')
os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')
import numpy as np, pandas as pd, cde
from cde import est, num_feats


def pick(src, sem, seed, na, nn, no):
    r = np.random.RandomState(seed)
    m = np.zeros(len(src), bool)
    for a in np.unique(src):
        if a in ('test', 'L', 'H', 'R'):
            continue
        w = np.where(src == a)[0]
        n = na if a == 'A' else no if a.startswith('o_') else nn
        m[r.permutation(w)[:n]] = True
    return m


def light(XR, XQ, cols, num, sem, score, seed=0, maxq=6000, maxctx=5000):
    n, m = len(XR), len(XQ)
    rs = np.random.RandomState(seed)
    w = np.where(sem)[0]
    w = rs.permutation(w)[: max(int((maxctx - n) / 0.8), 0)]
    w = w[: int(round(0.8 * len(w)))]
    iq = np.where(score)[0]
    O = {}
    d = len(cols)
    for j, c in enumerate(cols):
        isnum = c in num and len(np.unique(XR[:, j])) > 10
        y = XR[:, j]
        yq = XQ[:, j]
        s = np.subtract(*np.quantile(y, [0.84, 0.16])) / 2 if isnum else 1
        s = s if s > 0 else y.std() + 1e-9
        if not isnum:
            lev = np.unique(y)
            y = np.searchsorted(lev, y)
            yq = np.where(np.isin(yq, lev), np.searchsorted(lev, yq).clip(0, len(lev) - 1), -1)
        use = [i for i in range(d) if i != j]
        ex = w[yq[w] >= 0] if not isnum else w
        CX = np.vstack([XR, XQ[ex]])[:, use]
        CY = np.r_[y, yq[ex]]
        res = np.zeros((len(iq), 3 if isnum else 2), np.float32)
        one = (not isnum) and len(np.unique(CY)) < 2
        e = None
        if not one:
            e = est('r' if isnum else 'c', 0)
            e.kv_cache = e.kv_cache if isnum or len(np.unique(CY)) <= 10 else False
            e.fit(CX, CY)
        for a in range(0, len(iq), maxq):
            z, v = XQ[iq[a : a + maxq]][:, use], yq[iq[a : a + maxq]]
            if one:
                continue
            if isnum:
                out = np.column_stack(num_feats(e.predict(z, output_type='raw_quantiles'), v, s))
            else:
                p = np.zeros((len(z), len(lev)))
                p[:, e.classes_.astype(int)] = e.predict_proba(z)
                v = v.astype(int)
                po = np.where(v >= 0, p[np.arange(len(z)), v.clip(0)], 0)
                out = np.column_stack([np.log(po + 1e-4), (p * (p <= po[:, None] + 1e-9)).sum(1)])
            res[a : a + maxq] = out
        for i, nm in enumerate(('pit', 'l0', 'l1') if isnum else ('lp', 'pv')):
            O[f'{c}__all_{nm}'] = res[:, i]
    F = pd.DataFrame(O).astype(np.float32)
    E = pd.DataFrame(index=F.index)
    l = F[[c for c in F if c.endswith('all_l1') or c.endswith('all_lp')]]
    l0 = F[[c for c in F if c.endswith('all_l0') or c.endswith('all_lp')]]
    p = F[[c for c in F if c.endswith('all_pit')]]
    E['cde_all_sum'] = l.sum(1)
    E['cde_all_min'] = l.min(1)
    E['cde_all_sum0'] = l0.sum(1)
    if p.shape[1]:
        t = (1 - 2 * (p - 0.5).abs()).clip(1e-3, 1)
        E['cde_all_fish'] = -np.log(t).mean(1)
        E['cde_all_z2'] = ((p - 0.5) ** 2).mean(1)
    return iq, pd.concat([F, E.astype(np.float32)], axis=1)


if __name__ == '__main__':
    ind, out = sys.argv[1:3]
    T = sys.argv[3].split(',') if len(sys.argv) > 3 else None
    KS = sys.argv[4].split(',') if len(sys.argv) > 4 else None
    na, nn, no = [int(os.environ.get(a, b)) for a, b in (('NA', 1000), ('NN', 500), ('NO', 130))]
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    F = glob.glob(ind + '/T*.npz')
    key = lambda f: os.path.basename(f)[:-4].split('_')
    F = [f for f in F if (T is None or key(f)[0] in T) and (KS is None or key(f)[1] in KS)]
    F.sort(key=lambda f: ((T.index(key(f)[0]) if T else 0), key(f)[1]))
    for f in F:
        b = '_'.join(key(f))
        g = f'{out}/{b}_a.pkl'
        lock = f'{out}/.{b}.lock'
        if os.path.exists(g):
            continue
        while os.path.exists('out/hold_gpu'):
            time.sleep(5)
        try:
            os.close(os.open(lock, os.O_CREAT | os.O_EXCL))
        except FileExistsError:
            continue
        z = np.load(f)
        c = [str(x) for x in z['cols']]
        nu = [x for x, n in zip(c, z['isnum']) if n]
        src = z['src'].astype(str)
        t1 = time.time()
        sc = pick(src, z['sem'], 1000 + int(z['k']), na, nn, no)
        nc = len(z['XR']) + min(int(z['sem'].sum() * 0.8), 5000)
        cde.KV[0] = nc > float(os.environ.get('BIG', 5500))
        try:
            iq, Q = light(
                z['XR'],
                z['XQ'],
                c,
                nu,
                z['sem'],
                sc,
                seed=1000 + int(z['k']),
                maxq=2500 if cde.KV[0] else int(os.environ.get('MAXQ', 6000)),
            )
        except Exception as e:
            print('FAIL', b, repr(e)[:300], flush=True)
            os.remove(lock)
            continue
        A = np.full((len(src), Q.shape[1]), np.nan, np.float16)
        A[iq] = Q.values
        D = pd.DataFrame(A, columns=Q.columns)
        from common_i import pd as pd_

        pd_.to_pickle({a: D[src == a].reset_index(drop=True) for a in dict.fromkeys(src)}, g)
        os.remove(lock)
        print(
            b,
            'context',
            nc,
            'scored',
            len(iq),
            'of',
            len(src),
            'columns',
            len(c),
            f'{time.time()-t1:.0f}s total {time.time()-t0:.0f}s',
            flush=True,
        )
