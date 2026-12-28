"""Exact value grids of all numeric columns, searched on the real and test rows together, down to steps of about 3e-6 (the scaled columns are stored with six decimals).
out/grid2.pkl = {table: {column: (offset, step) or None}}; compared with the grids used for the copies so far (table_grids)."""

import sys
from common_i import *
from tabturing.copies.grids import table_grids
from tabturing.data import dominant_lattice
from joblib import Parallel, delayed


def cov(v, a, s, tol=1.1e-6):
    return float((np.abs(v - (a + s * np.round((v - a) / s))) < tol).mean())


def refine(u, cnt, a, s, tol=1.6e-6):
    """offset and step by weighted regression on a growing neighbourhood of the most frequent value"""
    span = max(u.max() - a, a - u.min())
    rad = 40 * s
    for _ in range(60):
        w = np.abs(u - a) <= rad
        k = np.round((u[w] - a) / s)
        on = np.abs(u[w] - (a + s * k)) < tol
        if on.sum() >= 4 and np.ptp(k[on]) > 0:
            s, a = np.polyfit(k[on], u[w][on], 1, w=np.sqrt(cnt[w][on]))
        if rad >= span:
            break
        rad *= 2
    return a, s


def find(v, extra=()):
    """largest step for which (nearly) all values are on the grid"""
    u, cnt = np.unique(np.asarray(v, float), return_counts=True)
    if len(u) < 4:
        return None
    d = np.round(np.diff(u), 6)
    d = np.sort(d[d > 1.5e-6])
    if len(d) < 3:
        return None
    gr = np.r_[0, np.cumsum(np.diff(d) > 1.6e-6)]
    md = pd.Series(d).groupby(gr).agg(['mean', 'size']).sort_values('size', ascending=False)
    cand = [x for x in list(md['mean'].values[:8]) + [d[0], np.median(d[:20])]] + list(extra)
    best = None
    starts = [u[cnt.argmax()], u[len(u) // 2], u[len(u) // 4]]
    for s0 in cand:
        for q in (1, 2, 3, 4, 5, 6, 8, 10, 20):
            s = s0 / q
            if s < 2.8e-6:
                continue
            for a in starts[: 3 if s < 5e-5 else 1]:
                a1, s1 = refine(u, cnt, a, s)
                if not 2.5e-6 < s1 < 1e3:
                    continue
                c = cov(v, a1, s1)
                ch = min(2.2e-6 / s1, 1)
                if c >= 0.997 and (c - ch) > 0.12 and (best is None or s1 > best[1] * 1.2):
                    best = (a1, s1, c)
    return best


def one(t):
    tr, te, F, num, cat = load(t)
    G = table_grids(t)
    o = []
    for c in num:
        r = tr[tr.label == 'real'][c].values
        x = te[c].values
        l = tr[tr.label != 'real'][c].values
        g = G[c]
        dl = dominant_lattice(r)
        b = find(np.r_[r, x], ([g[1]] if g is not None else []) + ([dl[1]] if dl else []))
        if g is not None and cov(np.r_[r, x], *g) >= 0.997 and (b is None or g[1] > b[1] * 1.2):
            b = (g[0], g[1], 1.0)
        o.append(
            (
                t,
                c,
                len(np.unique(r)),
                None if g is None else g[1],
                None if g is None else cov(x, *g),
                None if b is None else b[0],
                None if b is None else b[1],
                None if b is None else cov(r, *b[:2]),
                None if b is None else cov(x, *b[:2]),
                None if b is None or not len(l) else cov(l, *b[:2]),
            )
        )
    return o


if __name__ == '__main__':
    T = TABLES if len(sys.argv) < 2 else sys.argv[1].split(',')
    D = pd.DataFrame(
        sum(Parallel(int(os.environ.get('NW', 5)))(delayed(one)(t) for t in T), []),
        columns=[
            't',
            'c',
            'levels',
            'old step',
            'old cov',
            'a',
            'step',
            'cov real',
            'cov test',
            'cov labelled',
        ],
    )
    D.to_pickle('out/grid2_tab.pkl')
    q = D[(D.step.notna()) & (D['old step'].isna() | (D['old step'] < D.step * 0.9))]
    print(len(D), 'columns; finer or no grid so far:', len(q))
    print(q.to_string())
    q = D[D.step.isna() & D['old step'].notna()]
    print('found only by the old search', len(q))
    print(q.to_string())
    print('no grid at all', D[D.step.isna() & D['old step'].isna()].groupby('t').c.apply(list).to_dict())
