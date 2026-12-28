"""Production: the plain-value network with a tenth class "real" (strict check: rawdet.py, out/detblend.py).  Inputs: ranks among all released rows and categories, nothing that depends on a fit.  Real examples: the released rows and artificial real rows (tipop.py) that are no donors, their numbers from released rows that are no donors either.
python rawdetp.py prep TABLES                processor: SSD rawnn_dp/{t}.npz (N, C, F of the real examples)
python rawdetp.py run TABLES                 graphics chip: out/rawdet/{t}.pkl  L = log probabilities of G1..G9, real for test and labelled rows      env ROUT, PSR (.4), SEED, STEPS and the other settings of rawnn.py; RNNX further folders with rows of the generators"""

import sys, os, time

_w = list(sys.argv)
S_ = 'big'
O_ = S_ + '/rawnn_dp'
os.makedirs(O_, exist_ok=True)
if _w[1] == 'prep':
    from rawgn import *

    TP = S_ + '/tipop'
    NS = int(os.environ.get('NS', 60))
    for t in _w[2].split(','):
        if os.path.exists(f'{O_}/{t}.npz') or not os.path.exists(f'{TP}/{t}.npz'):
            continue
        t0 = time.time()
        tr, te, D, fe, num, cat, X_, isn, h = setup(t)
        S = np.load(f'{TP}/{t}.npz')['X']
        L = pd.read_pickle(f'{TP}/{t}_lev.pkl')
        S = pd.DataFrame(
            {
                c: (S[:, j] if c in num else np.array(L[c], dtype=object)[S[:, j].astype(int)])
                for j, c in enumerate(fe)
            }
        )
        m = (len(D) - h) // 2
        n_, c_ = parts(D[fe], fe, isn, num, cat, D)
        N, C, F = [n_], [c_], [np.zeros(len(D), int)]
        for s in range(NS):
            p = np.random.RandomState(31 + s).permutation(len(S))[h : h + m]
            if len(p) < 50:
                break
            r = np.random.RandomState(890000 + 1000 + s).permutation(len(D))
            A2 = D.iloc[r[h : h + len(p)]].reset_index(drop=True)
            n_, c_ = parts(
                pseudo(
                    S.iloc[p].reset_index(drop=True), A2[fe], fe, num, cat, np.random.RandomState(9000 + s)
                ),
                fe,
                isn,
                num,
                cat,
                D,
            )
            N.append(n_)
            C.append(c_)
            F.append(np.full(len(n_), -7000 - s))
        np.savez(
            f'{O_}/{t}.npz', N=np.concatenate(N).astype(np.float32), C=np.concatenate(C), F=np.concatenate(F)
        )
        print(
            t,
            'released',
            len(D),
            'artificial real rows',
            int((np.concatenate(F) < 0).sum()),
            f'{time.time()-t0:.0f}s',
            flush=True,
        )
    sys.exit()
sys.argv = ['rawnn.py']
import numpy as np, pandas as pd, rawnn

RO = os.environ.get('ROUT', 'out/rawdet')
os.makedirs(RO, exist_ok=True)
for t in _w[2].split(','):
    if os.path.exists(f'{RO}/{t}.pkl') or not os.path.exists(f'{O_}/{t}.npz'):
        continue
    t0 = time.time()
    z = rawnn.loadx(t)
    y = z['y'].astype(int) - 1
    F = z['F'].astype(int)
    k = ~(np.isin(y, [0, 3]) & (F >= -6999) & (F <= -6000))
    N, C, y, F = z['N'][k], z['C'][k], y[k], F[k]
    q = np.load(f'{O_}/{t}.npz')
    N = np.concatenate([N, q['N'].astype(N.dtype)])
    C = np.concatenate([C, q['C'].astype(C.dtype)])
    y = np.r_[y, np.full(len(q['F']), 9)]
    F = np.r_[F, q['F'].astype(int)]
    w = rawnn.cweights(y, F, 10)
    L = rawnn.fit(N.astype(np.float32), C, y, w, z['TN'].astype(np.float32), z['TC'], 10)
    pd.to_pickle(
        dict(rid=z['rid'], nT=int(z['nT']), lab=z['lab'].astype(str), L=L.astype(np.float32)), f'{RO}/{t}.pkl'
    )
    print(
        t,
        'rows',
        len(y),
        'classes',
        np.bincount(y, minlength=10).tolist(),
        f'{time.time()-t0:.0f}s',
        flush=True,
    )
