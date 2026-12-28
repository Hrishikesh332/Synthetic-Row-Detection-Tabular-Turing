"""plain values of all simulated fits as arrays for rawnn.py (own process: LightGBM and torch never together).  python rawnb.py TABLES WORKERS   -> SSD rawnn/{t}.npz : N numbers as normal scores, C category codes, y class, f fit; the same for the test and labelled rows"""

import os, sys, time
from g14d import *
from gcheck import rows
import glob

OUT = 'big/rawnn'
MM = ['G2', 'G3', 'G4', 'G5', 'G6a', 'G6c', 'G7', 'G8', 'G9']
XR = int(os.environ.get('XR', 30000))


def parts(D, feats, isn, num, cat, ref):
    from scipy.stats import norm

    N, C = [], []
    for j, c in enumerate(feats):
        if isn[j]:
            v = np.sort(ref[c].values.astype(float))
            x = D[c].values.astype(float)
            u = (np.searchsorted(v, x, 'left') + np.searchsorted(v, x, 'right')) / 2 / len(v)
            N.append(norm.ppf(u.clip(0.3 / len(v), 1 - 0.3 / len(v))))
        else:
            lv = {a: i + 1 for i, a in enumerate(ref[c].astype(str).value_counts().index[:60])}
            C.append(D[c].astype(str).map(lv).fillna(0).astype(int).values)
    return (np.column_stack(N) if N else np.zeros((len(D), 0))).astype(np.float32), (
        np.column_stack(C) if C else np.zeros((len(D), 0))
    ).astype(np.int16)


def one(t, k, feats, isn, num, cat, D):
    P = rows(t, k)
    Z = rows(t, k, 'rows_tg')
    o = []
    if 'G1a' in Z:
        o.append((1,) + parts(Z['G1a'][feats], feats, isn, num, cat, D))
    for m in MM:
        if m in P and not (m == 'G2' and k < 500):
            o.append((int(m[1]),) + parts(P[m][feats], feats, isn, num, cat, D))
    return k, o


if __name__ == '__main__':
    for t in sys.argv[1].split(','):
        if os.path.exists(f'{OUT}/{t}.npz'):
            continue
        t0 = time.time()
        tr, te, D, feats, num, cat, X_, isn, h = setup(t)
        fs = sorted(
            {int(f.split('_f')[1][:-4]) for f in glob.glob(f'rows_tp/{t}_f*.pkl') if '/._' not in f},
            key=lambda k: (not 1000 <= k < 1100, not 1600 <= k < 1800, k),
        )[: int(os.environ.get('MAXF', 60))]
        N, C, y, F = [], [], [], []
        for k, o in Parallel(int(sys.argv[2]))(delayed(one)(t, k, feats, isn, num, cat, D) for k in fs):
            for c, n_, c_ in o:
                N.append(n_)
                C.append(c_)
                y.append(np.full(len(n_), c))
                F.append(np.full(len(n_), k))
        if XR:
            from g14n import gen
            from tabturing.copies.grids import table_grids

            G = table_grids(t)

            def ex(s):
                a, b = gen(t, s, 1000, D, num, cat, feats, h, G, (20, 30))
                return parts(a, feats, isn, num, cat, D), parts(b, feats, isn, num, cat, D)

            for s, (a, b) in enumerate(
                Parallel(int(sys.argv[2]))(delayed(ex)(810000 + i) for i in range(XR // 1000))
            ):
                N += [a[0], b[0]]
                C += [a[1], b[1]]
                y += [np.full(len(a[0]), 1), np.full(len(b[0]), 4)]
                F += [np.full(len(a[0]) + len(b[0]), -1 - s)]
        lr = tr[tr.label != 'real']
        T = pd.concat([te[feats], lr[feats]])
        TN, TC = parts(T, feats, isn, num, cat, D)
        np.savez(
            f'{OUT}/{t}.npz',
            N=np.concatenate(N),
            C=np.concatenate(C),
            y=np.concatenate(y),
            F=np.concatenate(F),
            TN=TN,
            TC=TC,
            rid=np.r_[te.row_id.values, lr.row_id.values],
            nT=len(te),
            lab=lr.label.astype(str).values.astype('U4'),
            fits=np.array(fs),
        )
        print(t, 'fits', len(fs), 'rows', len(np.concatenate(y)), f'{time.time()-t0:.0f}s', flush=True)
