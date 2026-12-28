"""first part of the simulation of learned features for the per-fit corrections (simnetB.py): base model, pseudo test rows and evaluation rows exactly as in simtilt2.py (same random numbers), stored without corrections; env G6A=1: only the first kind of copies of generator 6 (the right one in most tables), OUTN = name of the files
python simnetA.py TABLES WORKERS     -> big/simt/base_{t}.pkl      env NF, THR"""

import sys, os

_a = sys.argv[1:]
sys.argv = ['x']
sys.path.insert(0, '.')
from simtilt import *

a = _a
GT = [3, 8]
OUTN = os.environ.get('OUTN', 'base')
OD = 'big/simt'


def one(t):
    t0 = time.time()
    z = np.load(f'{D}/{t}.npz', allow_pickle=True)
    y = z['y'].astype(int)
    F = z['F'].astype(int)
    N, C = z['N'], z['C']
    n = np.asarray(K[t]['n'], float)
    P = [g for g in range(1, 10) if n[g - 1] >= 20]
    G = [g for g in GT if g in P]
    if not G and OUTN == 'base':
        return t, 0, 0
    if os.environ.get('G6A'):
        one = set(pd.read_pickle('out/g6v_single.pkl').get(t, []))
        i6 = np.where(y == 6)[0]
        s6 = pd.Series(F[i6])
        c6 = s6.groupby(s6).cumcount().values
        n6 = s6.map(s6.value_counts()).values
        bad = i6[(c6 >= n6 / 2) & ~s6.isin(one).values]
        F = F.copy()
        F[bad] = -99999
    X = np.hstack([N, C.astype(np.float32)])
    rs = np.random.RandomState(100 + int(t[1:]))
    m = (F >= 1000) & (F < 1050)
    fs = [
        f
        for f in np.unique(F[m])
        if all(((y == g) & (F == f)).sum() >= (400 if g == 6 and os.environ.get('G6A') else 500) for g in P)
    ]
    H = list(rs.permutation(fs)[:NF])
    O = []
    lab = {g: j for j, g in enumerate(P)}
    ok = (
        np.isin(y, P)
        & ~np.isin(F, H)
        & (
            ((F >= 1000) & (F < 1700))
            | ((F >= 200) & (F < 500))
            | ((F < 0) & (F > -90000) & np.isin(y, [1, 2, 4, 5, 7]))
        )
    )
    i = np.concatenate([rs.permutation(np.where(ok & (y == g))[0])[:14000] for g in P])
    b = lgb.train(
        dict(
            objective='multiclass',
            num_class=len(P),
            num_leaves=31,
            learning_rate=0.08,
            min_data_in_leaf=40,
            feature_fraction=0.6,
            bagging_fraction=0.7,
            bagging_freq=1,
            lambda_l2=10,
            max_bin=127,
            num_threads=THR,
            verbose=-1,
        ),
        lgb.Dataset(X[i], label=np.array([lab[g] for g in y[i]])),
        220,
    )
    cop = {}
    for g in G:
        q = (y == g) & (((F >= 1000) & (F < 1700)) | ((F >= 200) & (F < 500))) & ~np.isin(F, H)
        fv, fn = np.unique(F[q], return_counts=True)
        fv = fv[fn >= 150]
        fv = np.sort(rs.permutation(fv)[:80])
        c = np.where(q & np.isin(F, fv))[0]
        cop[g] = (np.sort(rs.permutation(c)[:8000]), fv, c)
    for f in H:
        te, ev = [], []
        for g in P:
            j = rs.permutation(np.where((y == g) & (F == f))[0])
            k = min(int(round(n[g - 1])), len(j) - 200)
            te.append(j[:k])
            ev.append(j[k : k + 400])
        yt = np.concatenate([[g] * len(v) for g, v in zip(P, te)])
        ye = np.concatenate([[g] * len(v) for g, v in zip(P, ev)])
        te, ev = np.concatenate(te), np.concatenate(ev)
        cn = np.array([(yt == g).sum() for g in P], float)
        O.append(
            dict(
                f=int(f),
                te=te,
                ev=ev,
                yt=yt.astype(np.int8),
                ye=ye.astype(np.int8),
                cn=cn,
                Lt=np.log(b.predict(X[te]) + 1e-9).astype(np.float32),
                Le=np.log(b.predict(X[ev]) + 1e-9).astype(np.float32),
            )
        )
    pd.to_pickle(
        dict(t=t, P=P, H=[int(f) for f in H], O=O, cop=cop, g6a=bool(os.environ.get('G6A'))),
        f'{OD}/{OUTN}_{t}.pkl',
    )
    return t, len(O), time.time() - t0


if __name__ == '__main__':
    for r in Parallel(int(a[1]), return_as='generator_unordered', batch_size=1)(
        delayed(one)(t) for t in a[0].split(',')
    ):
        print(r[0], r[1], f'{r[2]:.0f}s', flush=True)
