"""feature group sbn of the networks: tolerant match with the rows of related tables (sbn.py) for every row of the exported splits
python sbg.py IN OUT TABLES FITS THREADS [SOURCES]     IN = folder of the encoded rows (cde_x.py export); files OUT/{table}_{fit}_a.pkl (source -> frame, rows in the order of the other groups)"""

import sys, os, time

_a = sys.argv
TH = _a[5] if len(_a) > 5 else '3'
sys.argv = ['sbn.py', 'x', TH]
from sbn import *
from rawnb import parts


def one(i, o, t, k, SO):
    f = f'{i}/{t}_{k}.npz'
    g = f'{o}/{t}_{k}_a.pkl'
    if os.path.exists(g) or not os.path.exists(f):
        return
    z = np.load(f, allow_pickle=True)
    src = z['src'].astype(str)
    XQ = z['XQ']
    isn = z['isnum'].astype(bool)
    cols = [str(c) for c in z['cols']]
    tr, te, D, fe, num, cat, X_, isn2, h = setup(t)
    w = np.where(src == 'test')[0]
    assert len(w) == len(te) and cols == list(fe) and (np.asarray(isn2, bool) == isn).all(), (t, k)
    Q = {}
    for j, c in enumerate(cols):
        if isn[j]:
            Q[c] = XQ[:, j].astype(float)
            assert np.abs(Q[c][w] - te[c].values.astype(float)).max() < 1e-4 * (
                1 + np.abs(te[c].values.astype(float)).max()
            ), (t, k, c)
        else:
            x = XQ[:, j].astype(int)
            m = dict(zip(x[w], te[c].astype(str)))
            Q[c] = pd.Series(x).map(m).fillna('?').astype(str).values
            assert (Q[c][w] == te[c].astype(str).values).all(), (t, k, c)
    q = np.ones(len(src), bool) if SO is None else np.isin(src, SO)
    N, C = parts(pd.DataFrame(Q)[q], fe, isn2, num, cat, D)
    E, nm = feats(t, [(N, C)], False)
    if not nm:
        return
    F = pd.DataFrame(E[0].astype(np.float16), columns=['sb_' + n for n in nm])
    s = src[q]
    pd.to_pickle({a: F[s == a].reset_index(drop=True) for a in dict.fromkeys(s)}, g + '.tmp')
    os.replace(g + '.tmp', g)
    return (
        t,
        k,
        F.shape,
        {
            a: round(float(F[s == a][[c for c in F if c.endswith('_sum')]].max(1).mean()), 2)
            for a in dict.fromkeys(s)
        },
    )


if __name__ == '__main__':
    i, o, T, K = _a[1:5]
    SO = _a[6].split(',') if len(_a) > 6 else None
    os.makedirs(o, exist_ok=True)
    K = [
        f'f{k}'
        for x in K.replace('f', '').split(',')
        for k in (range(int(x.split('-')[0]), int(x.split('-')[1]) + 1) if '-' in x else [int(x)])
    ]
    n = 0
    for t in T.split(','):
        t0 = time.time()
        for k in K:
            r = one(i, o, t, k, SO)
            if r:
                n += 1
                (k in (K[0],)) and print(*r, flush=True)
        print(t, 'done %.0fs' % (time.time() - t0), flush=True)
    print('files', n)
