"""Plausibility features (TabICLv2) for the exported splits of a folder.  Context: reference rows and likely-real test rows, at most CTX rows; when the reference alone has at least R0 rows it is the whole context and serves every row.
Otherwise the likely-real rows are cut into K folds and a row is scored by a context without its own fold. Splits in FS: test, held-out and labelled rows are scored too; all other splits: only copies and A rows, one context of the same size.
python cde_q.py INDIR OUTDIR TABLES SPLITS|all     env FS (comma list or all), NA, NN, NO rows per source, MAXQ, CTX, R0"""

import sys, glob
import cde
from cde_l import *


def plaus(XR, XQ, cols, num, sem, score, full, seed, maxq, CTX, R0):
    n, m, d = len(XR), len(XQ), len(cols)
    rs = np.random.RandomState(seed)
    w = rs.permutation(np.where(sem)[0])
    O = {}
    CL_ = int(os.environ.get('CTXL', 0))
    if CL_ and not full and n >= CL_:
        K = 1
        ir = rs.permutation(n)[:CL_]
        w = w[:0]
    elif n >= R0:
        K = 1
        ir = rs.permutation(n)[:CTX]
        w = w[:0]
    else:
        K = 5 if n + len(w) < 2500 else 3
        ir = np.arange(n)
        w = w[: int(max((CL_ if CL_ and not full else CTX) - n, 0) / (1 - 1 / K))]
    fq = rs.randint(0, K, m)
    fq[w] = np.arange(len(w)) % K
    if n < R0 and not full:
        fq[:] = 0
        fq[w] = np.arange(len(w)) % K
    qs = np.where(score)[0]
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
        res = np.zeros((m, 3 if isnum else 2), np.float32)
        for f in range(K):
            iq = qs[fq[qs] == f]
            if not len(iq):
                continue
            ex = w[(fq[w] != f) & ((yq[w] >= 0) if not isnum else True)]
            CX = np.vstack([XR[ir], XQ[ex]])[:, use]
            CY = np.r_[y[ir], yq[ex]]
            if not isnum and len(np.unique(CY)) < 2:
                continue
            e = est('r' if isnum else 'c', f)
            e.kv_cache = e.kv_cache if isnum or len(np.unique(CY)) <= 10 else False
            e.fit(CX, CY)
            for a in range(0, len(iq), maxq):
                b = iq[a : a + maxq]
                z, v = XQ[b][:, use], yq[b]
                if isnum:
                    res[b] = np.column_stack(num_feats(e.predict(z, output_type='raw_quantiles'), v, s))
                else:
                    p = np.zeros((len(z), len(lev)))
                    p[:, e.classes_.astype(int)] = e.predict_proba(z)
                    v = v.astype(int)
                    po = np.where(v >= 0, p[np.arange(len(z)), v.clip(0)], 0)
                    res[b] = np.column_stack([np.log(po + 1e-4), (p * (p <= po[:, None] + 1e-9)).sum(1)])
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
    return pd.concat([F, E.astype(np.float32)], axis=1), len(ir) + len(w) * (1 - 1 / K if K > 1 else 0), K


def pick_(src, seed, na, nn, no):
    """rows to be scored: the first rows of every source of copies (so that all feature groups cover the same rows), random real rows"""
    r = np.random.RandomState(seed)
    m = np.zeros(len(src), bool)
    for a in np.unique(src):
        if a in ('test', 'L', 'H', 'R'):
            continue
        w = np.where(src == a)[0]
        m[r.permutation(w)[:na] if a == 'A' else w[: no if a.startswith('o_') else nn]] = True
    return m


if __name__ == '__main__':
    ind, out, T, KS = sys.argv[1], sys.argv[2], sys.argv[3].split(','), sys.argv[4]
    FS = os.environ.get('FS', '2,3').split(',')
    na, nn, no = [int(os.environ.get(a, b)) for a, b in (('NA', 2000), ('NN', 800), ('NO', 200))]
    CTX, R0 = int(os.environ.get('CTX', 2500)), int(os.environ.get('R0', 2000))
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    key = lambda f: os.path.basename(f)[:-4].split('_')
    kk = None if KS == 'all' else KS.split(',')
    L = lambda: sorted(
        [f for f in glob.glob(ind + '/T*.npz') if key(f)[0] in T and (kk is None or key(f)[1] in kk)],
        key=lambda f: (
            (kk.index(key(f)[1]) if kk and os.environ.get('KFIRST') == '1' else 0),
            T.index(key(f)[0]),
            key(f)[1] not in FS,
            key(f)[1],
        ),
    )
    bad = set()
    idle = 0
    while True:
        F = [f for f in L() if not os.path.exists(f'{out}/{"_".join(key(f))}_a.pkl') and f not in bad]
        if not F:
            if idle >= int(os.environ.get('WAIT', 0)):
                break
            time.sleep(10)
            idle += 10
            continue
        idle = 0
        f = F[0]
        t, k = key(f)
        g = f'{out}/{t}_{k}_a.pkl'
        try:
            z = np.load(f)
            XR, XQ = z['XR'], z['XQ']
        except Exception:
            time.sleep(3)
            bad.add(f) if (idle := idle + 1) > 5 else None
            continue
        c = [str(x) for x in z['cols']]
        nu = [x for x, i in zip(c, z['isnum']) if i]
        src = z['src'].astype(str)
        t1 = time.time()
        s0 = 1000 + int(z['k'])
        full = k in FS or FS == ['all']
        ev = k in os.environ.get('EVS', '2,3').split(',')
        sc = pick_(src, s0, 0 if ev else na, nn if full else int(os.environ.get('NL', 300)), no)
        mq = int(os.environ.get('MAXQ', 2500))
        if full:
            sc |= np.isin(src, ['test', 'H', 'L'])
        if 'held' in z.files:
            h_ = z['held']
            sc[: len(h_)] |= h_
        mg = os.environ.get('MERGE')
        old = None
        if mg:
            fo = f'{mg}/{t}_{k}_a.pkl'
            if not os.path.exists(fo):
                bad.add(f)
                print('no earlier pass', t, k, flush=True)
                continue
            from common_i import pd as pd_

            old = pd_.read_pickle(fo)
            wa = np.where(src == 'A')[0]
            assert len(wa) - int(os.environ['VN']) == len(old['A']), (len(wa), len(old['A']))
            sc[:] = False
            sc[wa[len(old['A']) :]] = True
        try:
            Q, nc, K = plaus(XR, XQ, c, nu, z['sem'], sc, full, s0, mq, CTX, R0)
        except Exception as e:
            print('FAIL', t, k, repr(e)[:300], flush=True)
            import gc, torch

            gc.collect()
            (torch.cuda if torch.cuda.is_available() else torch.mps).empty_cache()
            bad.add(f)
            continue
        A = Q.values.astype(np.float16)
        A[~sc] = np.nan
        D = pd.DataFrame(A, columns=list(Q.columns))
        from common_i import pd as pd_

        if old is not None:
            old['A'] = pd.concat([old['A'], D[sc]], ignore_index=True)
            o_ = old
        else:
            o_ = {a: D[src == a].reset_index(drop=True) for a in dict.fromkeys(src)}
        pd_.to_pickle(o_, g + '.tmp')
        os.replace(g + '.tmp', g)
        print(
            t,
            k,
            'full' if full else 'light',
            'context %.0f folds %d' % (nc, K),
            'scored',
            int(sc.sum()),
            'of',
            len(src),
            'columns',
            len(c),
            f'{time.time()-t1:.0f}s total {time.time()-t0:.0f}s',
            flush=True,
        )
    print('plausibility done', len(bad), 'failed')
