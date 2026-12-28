"""New rows of the generators 1 and 4 in the arrays of the plain-value networks (28 Dec, out/g4ev.py): generator 1 with rank noise of sd .032-.04 (normal or uniform) instead of .045-.05, generator 4 with ordered category codes (random order of the levels per fit; for part of the fits the rare levels split up again) and 20 rows per leaf instead of one-hot trees.
Every simulated fit keeps its number and its hidden rows, only its rows of the two generators are drawn anew; the pseudo rows (F <= -6000) of the two are left out.
python rawg14.py TABLES WORKERS      SSD rawnn/{t}.npz -> rawnn14/{t}.npz ; afterwards RNNO=<rawnn14> FORCE=1 python rawfix.py TABLE WORKERS"""

import sys, os, time

_w = list(sys.argv)
os.environ.update(FULL='1', EXACT='1', SEMP='out/preal_w2.pkl')
sys.argv = ['x']
from rawnb import *
import prod
from g1pert import pert
from seqs import seq
from rare import split_rare, merge_rare
from tabturing.copies.grids import table_grids, round_to_grid
from joblib import Parallel, delayed

NEW = os.environ.get('RNEW', 'big/rawnn14')
W4 = pd.read_pickle('out/g4w.pkl')


def g1(A, num, cat, m, rs):
    u = rs.rand() < 0.4
    return pert(
        A,
        num,
        cat,
        m,
        rs,
        w=float(rs.uniform(0.032, 0.04)) * (3**0.5 if u else 1.0),
        shape='u' if u else 'g',
        eps=float(rs.uniform(0.18, 0.25)),
    )


def g4(A, num, cat, m, rs, w):
    v = rs.choice(3, p=w)
    if v == 0:
        return seq(A, num, cat, m, rs, order='rand', leaf=20, enc='onehot')
    B = A.copy()
    inv = {}
    for c in cat:
        B[c] = B[c].astype(str)
    if v == 2:
        B = split_rare(B, cat, rs)
    for c in cat:
        lv = np.unique(B[c].astype(str))
        p = rs.permutation(len(lv))
        q = {x: '%04d' % p[i] for i, x in enumerate(lv)}
        inv[c] = {b: a for a, b in q.items()}
        B[c] = B[c].astype(str).map(q)
    S = seq(B, num, cat, m, rs, order='rand', leaf=20, enc='code')
    for c in cat:
        S[c] = S[c].map(inv[c])
    return merge_rare(S, cat) if v == 2 else S


if __name__ == '__main__':
    os.makedirs(NEW, exist_ok=True)
    for t in _w[1].split(','):
        t0 = time.time()
        z = dict(np.load(f'{OUT}/{t}.npz', allow_pickle=True))
        tr, te, D, fe, num, cat, X_, isn, h = setup(t)
        G = table_grids(t)
        F = z['F'].astype(int)
        y = z['y'].astype(int)
        ids = [int(k) for k in np.unique(F[np.isin(y, [1, 4])]) if k > -6000]
        n = len(D)
        U = {}
        if any(-5000 < k <= -4000 for k in ids):
            p = np.asarray(pd.read_pickle('out/preal_w2.pkl')[t], float)
            U[4] = pd.concat([D[fe], te[fe][p > 0.9]], ignore_index=True)
        if any(-6000 < k <= -5000 for k in ids):
            import rawrel

            U[5] = rawrel.big(t)[0][fe].reset_index(drop=True)
            assert len(U[5]) == int(np.load(f'{OUT}/{t}_rel.npz')['size'])
        w = W4.get(t)
        w = (
            np.array([0.1, 0.45, 0.45])
            if w is None
            else 0.5 * np.asarray(w) + 0.5 * np.array([0.1, 0.45, 0.45])
        )
        w = w / w.sum()

        def job(k):
            if k >= 0:
                A = prod.fitset(t, k, True)[0][fe].reset_index(drop=True)
                m = 800
            else:
                s = -k
                sd, o, B = (
                    (810000, 1, D[fe])
                    if s < 2000
                    else (
                        (840000, 2000, D[fe])
                        if s < 4000
                        else (860000, 4000, U.get(4)) if s < 5000 else (880000, 5000, U.get(5))
                    )
                )
                A = B.iloc[np.random.RandomState(sd + s - o).permutation(len(B))[:h]].reset_index(drop=True)
                m = 1000
            rs = np.random.RandomState(640000 + (k if k >= 0 else 5000 - k))
            return k, [
                (c,) + parts(round_to_grid(f(A)[fe], num, cat, G)[fe], fe, isn, num, cat, D)
                for c, f in ((1, lambda A: g1(A, num, cat, m, rs)), (4, lambda A: g4(A, num, cat, m, rs, w)))
            ]

        q = ~np.isin(y, [1, 4])
        N, C, Y, K = [z['N'][q]], [z['C'][q]], [z['y'][q]], [z['F'][q]]
        for k, o in Parallel(int(_w[2]), batch_size=1)(delayed(job)(k) for k in ids):
            for c, n_, c_ in o:
                N.append(n_.astype(z['N'].dtype))
                C.append(c_.astype(z['C'].dtype))
                Y.append(np.full(len(n_), c, z['y'].dtype))
                K.append(np.full(len(n_), k, z['F'].dtype))
        z.update(N=np.concatenate(N), C=np.concatenate(C), y=np.concatenate(Y), F=np.concatenate(K))
        np.savez(f'{NEW}/{t}_tmp.npz', **z)
        os.replace(f'{NEW}/{t}_tmp.npz', f'{NEW}/{t}.npz')
        r = f'{NEW}/{t}_rel.npz'
        os.path.exists(f'{OUT}/{t}_rel.npz') and not os.path.exists(r) and os.symlink(
            f'../rawnn/{t}_rel.npz', r
        )
        print(
            t,
            'fits',
            len(ids),
            'hidden rows',
            h,
            'rows',
            len(y),
            '->',
            len(z['y']),
            'per class',
            np.bincount(z['y'].astype(int), minlength=10)[1:].tolist(),
            f'{time.time()-t0:.0f}s',
            flush=True,
        )
