"""more rows of the cheap generators for tables with few simulated fits: every 1000 rows come from their own fit on a random fit set of the hidden size.   python rawadd.py TABLES WORKERS "G2:40,G5:40,G7:20"    SSD rawnn/{t}.npz -> the same file with the added rows (F = -2000-s); the old file goes to rawnn/old"""

import sys, time, shutil
from rawnb import *
from cheap import rows_

if __name__ == '__main__':
    NF = {a: int(b) for a, b in (x.split(':') for x in sys.argv[3].split(','))}
    M = 1000
    for t in sys.argv[1].split(','):
        t0 = time.time()
        f = f'{OUT}/{t}.npz'
        z = dict(np.load(f, allow_pickle=True))
        tr, te, D, feats, num, cat, X_, isn, h = setup(t)
        if (z['F'] <= -2000).any():
            print(t, 'has added rows')
            continue
        N, C, y, F = [z['N']], [z['C']], [z['y']], [z['F']]

        def job(s):
            w = [g for g, n in NF.items() if s < n]
            t1 = time.time()
            o = rows_(t, 840000 + s, M, D, h, feats, num, cat, w)
            return (
                s,
                [(int(g[1]),) + parts(v, feats, isn, num, cat, D) for g, v in o.items()],
                time.time() - t1,
            )

        cpu = 0
        for s, o, dt in Parallel(int(sys.argv[2]), batch_size=1)(
            delayed(job)(s) for s in range(max(NF.values()))
        ):
            cpu += dt
            for c, n_, c_ in o:
                N.append(n_)
                C.append(c_)
                y.append(np.full(len(n_), c))
                F.append(np.full(len(n_), -2000 - s))
        z.update(N=np.concatenate(N), C=np.concatenate(C), y=np.concatenate(y), F=np.concatenate(F))
        os.makedirs(f'{OUT}/old', exist_ok=True)
        shutil.move(f, f'{OUT}/old/{t}_noadd.npz')
        np.savez(f, **z)
        print(
            t,
            'rows',
            len(z['y']),
            'classes',
            np.bincount(z['y'].astype(int))[1:].tolist(),
            'cpu %.0fs' % cpu,
            f'{time.time()-t0:.0f}s',
            flush=True,
        )
