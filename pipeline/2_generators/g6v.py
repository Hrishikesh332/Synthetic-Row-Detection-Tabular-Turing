"""generator 6 has two kinds of copies (G6a cosine chain, G6c linear schedule); the unlabelled test rows tell the share of the first kind per table (out/varev.py, out/g6mix.py -> out/g6a_share.pkl).  weights(t,y,F): factor for every row of the plain-value arrays (y = 0..8), rows of the first kind come first inside a fit"""

import numpy as np, pandas as pd, os


def weights(t, y, F, f):
    a = pd.read_pickle(f).get(t)
    y = np.asarray(y)
    w = np.ones(len(y))
    if a is None:
        return w
    one = set(pd.read_pickle('out/g6v_single.pkl').get(t, []))
    i = np.where(y == 5)[0]
    s = pd.Series(np.asarray(F)[i].astype(int))
    c = s.groupby(s).cumcount().values
    n = s.map(s.value_counts()).values
    A = c < n / 2
    both = ~s.isin(one).values
    w[i] = np.where(both, np.where(A, 2 * a, 2 * (1 - a)), 1.0)
    return w


if __name__ == '__main__':
    import glob, re
    from joblib import Parallel, delayed
    from common_i import *
    from gcheck import rows

    def look(t):
        z = (
            np.load(f'big/rawnn14/{t}.npz', allow_pickle=True)
            if os.path.exists(f'big/rawnn14/{t}.npz')
            else np.load(f'big/rawnn/{t}.npz', allow_pickle=True)
        )
        y = z['y'].astype(int)
        F = z['F'].astype(int)
        u, n = np.unique(F[y == 6], return_counts=True)
        o = []
        ch = []
        for k, m in zip(u, n):
            if k < 0:
                o.append(int(k))
                continue
            try:
                q = rows(t, int(k)) or rows(t, int(k), 'rows_kp')
                h = [v for v in ('G6a', 'G6c') if v in q and len(q[v])]
            except Exception as e:
                o.append(int(k))
                ch.append(str(e)[:60])
                continue
            if len(h) < 2 or len(q['G6a']) != len(q['G6c']):
                o.append(int(k))
        return t, o, len(u), ch[:1]

    r = Parallel(6)(delayed(look)(t) for t in TABLES)
    pd.to_pickle({t: o for t, o, _, _ in r}, 'out/g6v_single.pkl')
    print([c for *_, c in r if c][:3])
    print({t: (len(o), n, o[:4]) for t, o, n, _ in r})
