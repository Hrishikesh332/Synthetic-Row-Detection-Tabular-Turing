"""Feature values of the new G1 rows (folders *_tg) are set to the nearest value of the original run (folders *_t) where both differ only by rounding (< .002 sd): the same calculation on another processor differs in the last digits, and trees would see that.
python snapf.py TABLES KS   (files are rewritten in place, once: marker in out/snapf/)"""

import sys, os, numpy as np, pandas as pd
from joblib import Parallel, delayed

GR = 'coc rel raw hp sib dgn dg1 dg3 ari cdr cds dgp kdp pkd'.split()


def nearest(v, ref):
    f = np.isfinite(ref)
    u = np.unique(ref[f])
    o = v.copy()
    if len(u) < 1:
        return o
    sd = ref[f].std() + 1e-9
    i = np.searchsorted(u, v).clip(1, max(len(u) - 1, 1)) if len(u) > 1 else np.zeros(len(v), int)
    a = u[i - 1] if len(u) > 1 else u[i]
    b = u[i.clip(0, len(u) - 1)]
    c = np.where(np.abs(v - a) <= np.abs(b - v), a, b)
    h = np.isfinite(v) & (np.abs(c - v) <= 2e-3 * sd)
    o[h] = c[h]
    return o


def one(t, k):
    m = f'out/snapf/{t}_{k}'
    n = 0
    done = open(m).read().split() if os.path.exists(m) else []
    a, b = f'fx_t/{t}_{k}.npz', f'fx_tg/{t}_{k}.npz'
    if 'fx' not in done and os.path.exists(a) and os.path.exists(b):
        from fit import baseX

        za, zb = np.load(a), np.load(b)
        A, B = baseX(za), baseX(zb)
        ca, cb = list(za['cols']), list(zb['cols'])
        for j, c in enumerate(cb):
            if c in ca:
                x = nearest(B[:, j], A[:, ca.index(c)])
                n += int((np.nan_to_num(x) != np.nan_to_num(B[:, j])).sum())
                B[:, j] = x
        np.savez_compressed(
            b[:-4] + '_tmp.npz',
            X=B.astype(np.float32),
            cols=zb['cols'],
            src=zb['src'],
            blown=zb['blown'],
            sem=zb['sem'],
        )
        os.replace(b[:-4] + '_tmp.npz', b)
        done.append('fx')
    for g in GR:
        a, b = f'{g}_t/{t}_{k}_a.pkl', f'{g}_tg/{t}_{k}_a.pkl'
        if g in done or not (os.path.exists(a) and os.path.exists(b)):
            continue
        A, B = pd.read_pickle(a), pd.read_pickle(b)
        R = pd.concat([v for v in A.values()], ignore_index=True)
        for s in B:
            V = B[s].copy()
            for c in V.columns:
                if c in R.columns:
                    v = V[c].values.astype(np.float32)
                    x = nearest(v, R[c].values.astype(np.float32))
                    n += int((np.nan_to_num(x) != np.nan_to_num(v)).sum())
                    V[c] = x
            B[s] = V.astype(np.float32)
        pd.to_pickle(B, b + '.tmp')
        os.replace(b + '.tmp', b)
        done.append(g)
    os.makedirs('out/snapf', exist_ok=True)
    open(m, 'w').write(' '.join(done))
    return t, k, n


if __name__ == '__main__':
    K = [
        f'f{k}'
        for x in sys.argv[2].split(',')
        for k in (range(int(x.split('-')[0]), int(x.split('-')[1]) + 1) if '-' in x else [int(x)])
    ]
    r = Parallel(int(os.environ.get('W', 4)))(
        delayed(one)(t, k) for t in sys.argv[1].split(',') for k in K if os.path.exists(f'fx_tg/{t}_{k}.npz')
    )
    print('files', len(r), 'values moved', sum(x[2] for x in r))
