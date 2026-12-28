"""Numbers of the copies written exactly as the tables write them: every cell goes to the column's exact grid (out/grid2.pkl, grid2.py) and, where the released or test rows hold that grid point, to the very number they show
(offset + k * step differs from the stored six decimals by 1e-6 in 1 % of the cells, in some columns in 10 %; exact comparisons then call an ordinary value unseen)."""

import os, numpy as np, pandas as pd
from common_i import load
from functools import lru_cache

_f = next(
    (
        p
        for p in (
            'out/grid2.pkl',
            os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out/grid2.pkl'),
            os.path.join(os.path.dirname(os.path.abspath(__file__)), 'grid2.pkl'),
        )
        if os.path.exists(p)
    ),
    None,
)


@lru_cache(3)
def _tab(t):
    g = pd._plain_read_pickle(_f)[t]
    tr, te, F, num, cat = load(t)
    return g, {c: np.unique(np.concatenate([tr[c].values, te[c].values]).astype(float)) for c in num}


def snap(D, t):
    if D is None or _f is None or os.environ.get('SNAP') == '0':
        return D
    g, V = _tab(t)
    D = D.copy()
    for c, q in g.items():
        if q is None or c not in D:
            continue
        a, s = q
        x = D[c].astype(float).values
        x = np.round(a + s * np.round((x - a) / s), 6) + 0.0
        v = V[c]
        i = np.clip(np.searchsorted(v, x), 1, len(v) - 1)
        n = np.where(np.abs(v[i] - x) < np.abs(v[i - 1] - x), v[i], v[i - 1])
        D[c] = np.where(np.abs(n - x) <= min(1.2e-6, 0.45 * s), n, x)
    return D


if __name__ == '__main__':
    import sys, glob

    o = []
    for f in sorted(glob.glob(sys.argv[1])):
        m, t = os.path.basename(f).split('_')[:2]
        D = pd.read_parquet(f)
        S = snap(D, t)
        g, V = _tab(t)
        h = lambda X: np.mean([np.isin(X[c].astype(float).values, V[c]).mean() for c in V])
        hr = lambda X: np.mean(
            ~np.all(
                [np.isin(X[c].astype(float).values, V[c]) for c in V if len(V[c]) < 400]
                or [np.ones(len(X), bool)],
                axis=0,
            )
        )
        o.append((m, t, h(D), h(S), hr(D), hr(S)))
    D = pd.DataFrame(
        o,
        columns=[
            'm',
            't',
            'seen before',
            'seen after',
            'rows with an unseen value in a coarse column, before',
            'after',
        ],
    )
    print(D.groupby('m').mean(numeric_only=True).round(4).to_string())
    print(D[D.m == 'G7'].round(3).to_string())
