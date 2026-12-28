"""more rows of the cheap generators with a larger pool of donors: released real rows and test rows with p(real) > .9 (no labels, only the posterior of an earlier run); strict check on T33: G1 .922 -> .936, G4 .921 -> .927 with 90 % more donors.
python rawplus.py TABLES WORKERS "G1:40,G4:40,.."      SSD rawnn/{t}.npz -> the same file with the added rows (F = -4000-s); afterwards rawfix.py with FORCE=1"""

import sys, time

W_ = sys.argv
from rawnb import *
from cheap import rows_

if __name__ == '__main__':
    NF = {a: int(b) for a, b in (x.split(':') for x in W_[3].split(','))}
    M = 1000
    os.environ.update(SEMP='out/preal_w2.pkl')
    for t in W_[1].split(','):
        t0 = time.time()
        f = f'{OUT}/{t}.npz'
        z = dict(np.load(f, allow_pickle=True))
        tr, te, D, fe, num, cat, X_, isn, h = setup(t)
        if (z['F'] <= -4000).any():
            print(t, 'has these rows')
            continue
        p = np.asarray(pd.read_pickle('out/preal_w2.pkl')[t], float)
        U = pd.concat([D[fe], te[fe][p > 0.9]], ignore_index=True)

        def job(s):
            o = rows_(t, 860000 + s, M, U, h, fe, num, cat, [g for g, n in NF.items() if s < n])
            return s, [(int(g[1]),) + parts(v, fe, isn, num, cat, D) for g, v in o.items()]

        N, C, y, F = [z['N']], [z['C']], [z['y']], [z['F']]
        for s, o in Parallel(int(W_[2]), batch_size=1)(delayed(job)(s) for s in range(max(NF.values()))):
            for c, n_, c_ in o:
                N.append(n_)
                C.append(c_)
                y.append(np.full(len(n_), c, z['y'].dtype))
                F.append(np.full(len(n_), -4000 - s, z['F'].dtype))
        z.update(N=np.concatenate(N), C=np.concatenate(C), y=np.concatenate(y), F=np.concatenate(F))
        g = f[:-4] + '_new.npz'
        np.savez(g, **z)
        os.replace(g, f)
        print(
            t,
            'donors',
            len(D),
            '->',
            len(U),
            'rows',
            len(z['y']),
            'classes',
            np.bincount(z['y'].astype(int))[1:].tolist(),
            f'{time.time()-t0:.0f}s',
            flush=True,
        )
