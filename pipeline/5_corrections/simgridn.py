"""shares of the three per-fit corrections (trees, additive prior model, learned features) of the generators 3 and 8 in the simulation: python simgridn.py OUT      gain per table in 500 x AUC, best shares, and the gain of shares chosen without the table (leave one table out)"""

import sys, glob, re, itertools

_a = sys.argv[1:]
sys.argv = ['x']
from simnetB import *
from joblib import Parallel, delayed

G = [
    (a, b, c, k)
    for a in (0, 0.15, 0.3, 0.45)
    for b in (0, 0.15, 0.3, 0.45)
    for c in (0, 0.2, 0.3, 0.4, 0.5, 0.7)
    for k in ('net', 'net2')
    if not (c == 0 and k == 'net2')
]


def one(f):
    t = re.search(r'_(T[0-9]+)\.pkl', f)[1]
    Z = pd.read_pickle(f)
    V = {z['f']: z for z in pd.read_pickle(f'{OD}/v1_{t}.pkl')}
    P = Z['P']
    lab = {g: j for j, g in enumerate(P)}
    o_ = []
    for o in Z['O']:
        v = V.get(o['f'])
        if v is None or not np.array_equal(v['ye'], o['ye']):
            continue
        ye = o['ye'].astype(int)
        lc = np.log(o['cn'] / o['cn'].sum())
        we = np.array([o['cn'][lab[g]] / (ye == g).sum() for g in ye])
        R = dict(v['R'])
        R.update(o['R'])
        L0 = o['Le'].astype(float)

        def au(L, g):
            A = L + lc
            j = lab[g]
            s = A[:, j] - np.logaddexp.reduce(np.delete(A, j, 1), 1)
            return wauc(s, ye == g, we)

        b0 = {g: au(L0, g) for g in P}
        for g in (3, 8):
            if ('net', g) not in R:
                continue
            r = []
            for a_, b_, c_, k_ in G:
                x = 0
                for k, s in (('tree', a_), ('p1.0', b_), (k_, c_)):
                    if s:
                        q, q0 = R[k, g]
                        x = (
                            x
                            + s * q.astype(float)
                            - (
                                np.log(np.mean(np.exp((s * q0.astype(float)).clip(-20, 20))))
                                if k == 'tree' and q0 is not None
                                else 0
                            )
                        )
                L = L0.copy()
                L[:, lab[g]] += x
                r.append(500 * sum(au(L, h) - b0[h] for h in P))
            o_.append((t, g, r))
    return o_


if __name__ == '__main__':
    S = [
        x for r in Parallel(6)(delayed(one)(f) for f in sorted(glob.glob(f'{OD}/{_a[0]}_T*.pkl'))) for x in r
    ]
    for g in (3, 8):
        T = sorted({s[0] for s in S if s[1] == g})
        M = np.array([np.mean([s[2] for s in S if s[0] == t and s[1] == g], 0) for t in T])
        m = M.mean(0)
        b = np.argsort(-m)[:6]
        cur = G.index((0.3, 0.15, 0, 'net')) if g == 3 else G.index((0.45, 0.15, 0, 'net'))
        loo = np.mean([M[i, np.argmax(np.delete(M, i, 0).mean(0))] for i in range(len(T))])
        print(
            f'G{g}: near the present shares {m[cur]:.2f} | without net best',
            max((m[i], G[i]) for i in range(len(G)) if G[i][2] == 0),
            '| best',
            [(round(m[i], 2), G[i]) for i in b],
            f'| leave one table out {loo:.2f}',
        )
        d = M - M[:, [cur]]
        print(
            '   gain over the present shares ± se:',
            [(G[i], f'{d[:,i].mean():+.2f}±{d[:,i].std()/len(T)**.5:.2f}') for i in b[:4]],
        )
    if len(_a) > 1:
        K = pd.read_pickle(f'out/compo3_{_a[1]}.pkl')
        for g in (3, 8):
            T = sorted({s[0] for s in S if s[1] == g})
            M = {t: np.mean([s[2] for s in S if s[0] == t and s[1] == g], 0) for t in T}
            nn_ = {t: float(K[t]['n'][g - 1]) for t in T}
            for lo, hi in ((0, 45), (45, 100), (100, 999)):
                q = [t for t in T if lo <= nn_[t] < hi]
                if not q:
                    continue
                m = np.mean([M[t] for t in q], 0)
                b = np.argsort(-m)[:4]
                i = G.index((0.15, 0.15, 0.4, 'net2'))
                j = G.index((0.3, 0.3, 0.7, 'net2'))
                print(
                    f'G{g} rows {lo}-{hi} tables {len(q)}: present-like {m[G.index((.3 if g==3 else .45,.15,0,"net"))]:.2f} | (.15,.15,.4 net2) {m[i]:.2f} | (.3,.3,.7 net2) {m[j]:.2f} | best',
                    [(round(m[k], 2), G[k]) for k in b],
                )
