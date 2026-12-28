"""more fits of the slow generators for tables with few fits: the older fits f30-f49 and f62 (folder rows_kp, same recipe: out/kpsim.py, classifier old against new .50).
python rawkp.py TABLES      SSD rawnn/{t}.npz -> the same file with the added rows (F = number of the fit); afterwards rawfix.py with FORCE=1"""

import sys, time
from rawnb import *

MK = ['G3', 'G4', 'G5', 'G6a', 'G6c', 'G7', 'G8', 'G9']
if __name__ == '__main__':
    for t in sys.argv[1].split(','):
        t0 = time.time()
        f = f'{OUT}/{t}.npz'
        z = dict(np.load(f, allow_pickle=True))
        if (z['F'] == 30).any():
            print(t, 'has these rows')
            continue
        tr, te, D, fe, num, cat, X_, isn, h = setup(t)
        N, C, y, F = [z['N']], [z['C']], [z['y']], [z['F']]
        c0 = len(z['y'])
        for k in [*range(30, 50), 62]:
            P = rows(t, k, 'rows_kp')
            for m in MK:
                if m in P:
                    n_, c_ = parts(P[m][fe], fe, isn, num, cat, D)
                    N.append(n_.astype(z['N'].dtype))
                    C.append(c_.astype(z['C'].dtype))
                    y.append(np.full(len(n_), int(m[1]), z['y'].dtype))
                    F.append(np.full(len(n_), k, z['F'].dtype))
        z.update(N=np.concatenate(N), C=np.concatenate(C), y=np.concatenate(y), F=np.concatenate(F))
        g = f[:-4] + '_new.npz'
        np.savez(g, **z)
        os.replace(g, f)
        print(
            t,
            'rows',
            c0,
            '->',
            len(z['y']),
            'fits of G3/G6/G8/G9',
            [int((np.unique(z['F'][z['y'] == g]) >= 0).sum()) for g in (3, 6, 8, 9)],
            f'{time.time()-t0:.0f}s',
            flush=True,
        )
