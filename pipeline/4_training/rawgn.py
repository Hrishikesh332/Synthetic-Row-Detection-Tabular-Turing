"""more starting rows for generators 1 and 4: the joint structure of a pseudo-real table comes from rows of a simulated generator (TabDDPM copies), its values from a random part of the real rows (column by column, the order statistics of real rows are put in the order of the simulated rows).
Both generators are then run on the pseudo-real table, so that what is wrong in it is the same in both classes.
strict check:  python rawgn.py ho TABLES WORKERS FITS [sources G6a,G6c]    SSD rawnn/{t}ho.npz -> {t}hg.npz (F = -6000-s)      production:  python rawgn.py run TABLES WORKERS FITS    {t}.npz -> the same file with the added rows (F = -6000-s)"""

import sys, time, os, glob

_w = list(sys.argv)
os.environ.update(FULL='1', EXACT='1', SEMP='out/preal_w2.pkl')
from rawnb import *


def order_like(g, v, rs):
    """values v (real rows) in the order of the simulated values g"""
    o = np.lexsort((rs.rand(len(g)), g))
    r = np.empty(len(g))
    r[o] = np.sort(v)
    return r


def pseudo(S, A, fe, num, cat, rs):
    B = S.iloc[rs.permutation(len(S))[: len(A)]].reset_index(drop=True)
    o = {}
    for c in fe:
        if c in num:
            o[c] = order_like(B[c].values.astype(float), A[c].values.astype(float), rs)
        else:
            o[c] = B[c].values
    return pd.DataFrame(o)[fe]


def pool(U, fe, num, cat, K=30):
    """neighbours of every real row of the pool: normal scores of the numbers, categories as in SMOTE (equal or not)"""
    from scipy.stats import norm, rankdata
    from sklearn.neighbors import NearestNeighbors

    Z = np.column_stack(
        [norm.ppf((rankdata(U[c].astype(float)) - 0.5) / len(U)) for c in fe if c in num] + [np.zeros(len(U))]
    )
    X = [Z] + [(pd.get_dummies(U[c].astype(str)).values.astype(float) / 2**0.5) for c in fe if c not in num]
    X = np.hstack(X)
    return Z, NearestNeighbors(n_neighbors=K + 1).fit(X).kneighbors(X)[1][:, 1:]


def between(PL, U, A, fe, num, cat, rs, k=5, um=1.0):
    """pseudo-real table: random points between real rows of the pool and one of their k nearest neighbours, values = order statistics of the real rows A"""
    Z, NN = PL
    i = rs.randint(0, len(U), len(A))
    j = NN[i, rs.randint(0, k, len(A))]
    u = rs.rand(len(A)) * um
    q = Z[i] + u[:, None] * (Z[j] - Z[i])
    o = {}
    m = 0
    w = rs.rand(len(A)) < u
    for c in fe:
        if c in num:
            o[c] = order_like(q[:, m], A[c].values.astype(float), rs)
            m += 1
        else:
            v = U[c].values
            o[c] = np.where(w, v[j], v[i])
    return pd.DataFrame(o)[fe]


def two(t, rs, A, fe, num, cat, M, G, which=('G1', 'G4')):
    from g1pert import pert
    from seqs import seq
    from tabturing.copies.grids import round_to_grid

    o = {}
    if 'G1' in which:
        o[1] = round_to_grid(
            pert(A[fe], num, cat, M, rs, w=float(rs.uniform(0.045, 0.05)), shape='g', eps=0.2)[fe],
            num,
            cat,
            G,
        )[fe]
    if 'G4' in which:
        o[4] = round_to_grid(
            seq(A[fe], num, cat, M, rs, order='rand', leaf=int(rs.choice([20, 30])), enc='onehot')[fe],
            num,
            cat,
            G,
        )[fe]
    return o


if __name__ == '__main__':
    ho = _w[1] == 'ho'
    M = 1000
    NF = int(_w[4])
    SR = (_w[5] if len(_w) > 5 else 'G6a,G6c').split(',')
    from tabturing.copies.grids import table_grids

    PK_, UM = int(os.environ.get('PK', 5)), float(os.environ.get('UM', 1.0))
    SM = SR == ['SM']
    for t in _w[2].split(','):
        t0 = time.time()
        f = f'{OUT}/{t}{"ho" if ho else ""}.npz'
        z = dict(np.load(f, allow_pickle=True))
        tr, te, D, fe, num, cat, X_, isn, h = setup(t)
        G = table_grids(t)
        if ho:
            from prod import halves_

            E, P, V = halves_(t, 519, True)
            U = P.reset_index(drop=True)
            fs = [
                k
                for k in z['fits']
                if k not in z['ev']
                and not 509 <= k < 520
                and (SM or all(os.path.exists(f'rows_ho/{m}_{t}_f{k}.parquet') for m in SR))
            ]
            rd = lambda k, m: pd.read_parquet(f'rows_ho/{m}_{t}_f{k}.parquet')
            sd = lambda s: 820000 - 1 + 6000 + s
        else:
            U = D
            fs = [int(k) for k in z['fits']]
            rd = lambda k, m: rows(t, k).get(m)
            sd = lambda s: 890000 + s
        Q = U
        if SM and not ho:
            p = np.asarray(pd.read_pickle('out/preal_w2.pkl')[t], float)
            Q = pd.concat([D[fe], te[fe][p > 0.9]], ignore_index=True)
        PL = pool(Q[fe], fe, num, cat) if SM else None

        def job(s):
            r = np.random.RandomState(sd(s))
            A = U.iloc[r.permutation(len(U))[:h]].reset_index(drop=True)
            rs = np.random.RandomState(7000 + s)
            S = None
            if SM:
                q = between(PL, Q, A, fe, num, cat, rs, PK_, UM)
                return s, [
                    (c,) + parts(v, fe, isn, num, cat, D)
                    for c, v in two(t, rs, q, fe, num, cat, M, G).items()
                ]
            for _ in range(20):
                S = rd(int(rs.choice(fs)), str(rs.choice(SR)))
                if S is not None and len(S) >= min(h, 300):
                    break
            if len(S) < h:
                S = pd.concat([S] + [rd(int(rs.choice(fs)), SR[0]) for _ in range(3)], ignore_index=True)
            q = pseudo(S[fe], A[fe], fe, num, cat, rs)
            return s, [
                (c,) + parts(v, fe, isn, num, cat, D) for c, v in two(t, rs, q, fe, num, cat, M, G).items()
            ]

        N, C, y, F = [z['N']], [z['C']], [z['y']], [z['F']]
        for s, o in Parallel(int(_w[3]), batch_size=1)(delayed(job)(s) for s in range(NF)):
            for c, n_, c_ in o:
                N.append(n_)
                C.append(c_)
                y.append(np.full(len(n_), c, z['y'].dtype))
                F.append(np.full(len(n_), -6000 - s, z['F'].dtype))
        z.update(N=np.concatenate(N), C=np.concatenate(C), y=np.concatenate(y), F=np.concatenate(F))
        g = f'{OUT}/{t}{os.environ.get("HX","hg") if ho else "_new"}.npz'
        np.savez(g, **z)
        ho or os.replace(g, f)
        print(
            t,
            'real rows',
            len(U),
            'fit set',
            h,
            'source fits',
            len(fs),
            'rows',
            len(z['y']),
            'classes',
            np.bincount(z['y'].astype(int))[1:].tolist(),
            f'{time.time()-t0:.0f}s',
            flush=True,
        )
