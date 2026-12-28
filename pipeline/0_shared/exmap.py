"""Exact affine map between two standardised versions of the same raw column: candidates from pairs of frequent values and of tail values, score = probability mass on which the two value distributions coincide exactly."""

import numpy as np, pandas as pd


def uq(x):
    v, c = np.unique(x[np.isfinite(x)], return_counts=True)
    return v.astype(float), c / c.sum()


def near(B, z):
    k = np.searchsorted(B, z).clip(1, len(B) - 1)
    a = np.abs(B[k] - z) < np.abs(B[k - 1] - z)
    k = np.where(a, k, k - 1)
    return k, np.abs(B[k] - z)


def tolr(z):
    return 3.5e-6 * (1 + np.abs(z))


def overlap(y, fy, x, fx, r, c):
    z = y * r + c
    k, d = near(x, z)
    h = d < tolr(z)
    return np.minimum(fy, fx[k])[h].sum(), h


def exactmap(xv, yv, seed=0, ncand=24000, rtol=0.16):
    """returns r, c with x = r*y + c, the overlap mass, the best overlap of clearly different maps (null), share of y values that hit"""
    rs = np.random.RandomState(seed)
    x, fx = uq(xv)
    y, fy = uq(yv)
    g = np.linspace(0.05, 0.95, 60)
    qx, qy = np.quantile(xv, g), np.quantile(yv, g)
    if np.ptp(qy) < 1e-9 or np.ptp(qx) < 1e-9:
        return None
    r0, c0 = np.polyfit(qy, qx, 1)
    sx = qx[-1] - qx[0]

    def pick(v, f):
        a = np.argsort(-f)[:30]
        return np.unique(np.r_[a, np.arange(min(12, len(v))), np.arange(max(0, len(v) - 12), len(v))])

    ix, iy = pick(x, fx), pick(y, fy)
    X, Y = np.meshgrid(ix, iy, indexing='ij')
    X, Y = X.ravel(), Y.ravel()
    ok = np.abs(y[Y] * r0 + c0 - x[X]) < 0.13 * sx * (1 + np.abs(x[X]) / 3)
    X, Y = X[ok], Y[ok]
    if len(X) < 2:
        return None
    i, j = rs.randint(len(X), size=(2, ncand))
    dy = y[Y[i]] - y[Y[j]]
    k = np.abs(dy) > 0.12 * np.ptp(qy)
    i, j, dy = i[k], j[k], dy[k]
    r = (x[X[i]] - x[X[j]]) / dy
    c = x[X[i]] - r * y[Y[i]]
    k = np.abs(np.log(np.maximum(r, 1e-9) / r0)) < rtol
    r, c = r[k], c[k]
    if not len(r):
        return None
    _, u = np.unique(np.round(np.column_stack([r, c]), 5), axis=0, return_index=True)
    r, c = r[u], c[u]
    t = np.unique(np.r_[np.argsort(-fy)[:60], rs.randint(len(y), size=60)])
    S = np.zeros(len(r))
    for a in range(0, len(r), 2000):
        z = y[t][None] * r[a : a + 2000, None] + c[a : a + 2000, None]
        kk, d = near(x, z.ravel())
        S[a : a + 2000] = (
            (np.minimum(np.broadcast_to(fy[t], z.shape).ravel(), fx[kk]) * (d < tolr(z.ravel())))
            .reshape(z.shape)
            .sum(1)
        )
    o = np.argsort(-S)[:25]
    best = []
    for q in o:
        a, b = r[q], c[q]
        for _ in range(3):
            s, h = overlap(y, fy, x, fx, a, b)
            if h.sum() < 4:
                break
            k, _ = near(x, y[h] * a + b)
            a, b = np.polyfit(y[h], x[k], 1)
        s, h = overlap(y, fy, x, fx, a, b)
        best.append((s, a, b, (h * fy).sum()))
    best.sort(reverse=True)
    s, a, b, hs = best[0]
    nul = [
        overlap(y, fy, x, fx, a, b + e)[0]
        for e in np.r_[-9:0, 1:10]
        * (np.median(np.diff(x)) if len(x) < 200 else np.quantile(np.diff(x), 0.02))
    ]
    return dict(r=a, c=b, mass=s, null=float(np.max(nul)), hit=hs, r0=r0, c0=c0)


if __name__ == '__main__':
    from common_i import *
    from joblib import Parallel, delayed

    O, _ = pd.read_pickle('out/sib.pkl')
    jobs = []
    FAM = [
        ['T03', 'T13', 'T16'],
        ['T05', 'T38'],
        ['T06', 'T23', 'T36'],
        ['T07', 'T25', 'T29'],
        ['T09', 'T17'],
        ['T10', 'T37'],
        ['T12', 'T33'],
        ['T14', 'T18'],
        ['T15', 'T32', 'T35'],
        ['T19', 'T20', 'T28'],
        ['T21', 'T26', 'T31'],
        ['T22', 'T24'],
    ]
    for f in FAM:
        for i, t in enumerate(f):
            for u in f[i + 1 :]:
                jobs.append((t, u))

    def one(t, u):
        A, B = load(t), load(u)
        R, S = A[0][A[0].label == 'real'], B[0][B[0].label == 'real']
        o = []
        for a in A[3]:
            for b in B[3]:
                x, y = R[a].dropna().values, S[b].dropna().values
                g = np.linspace(0.05, 0.95, 40)
                q1, q2 = np.quantile(x, g), np.quantile(y, g)
                if (
                    np.ptp(q1) < 1e-9
                    or np.ptp(q2) < 1e-9
                    or np.abs((q1 - q1.mean()) / q1.std() - (q2 - q2.mean()) / q2.std()).max() > 0.4
                ):
                    continue
                e = exactmap(x, y)
                if e:
                    o.append(dict(t=t, u=u, a=a, b=b, **e))
        return o

    r = [x for q in Parallel(10)(delayed(one)(*p) for p in jobs) for x in q]
    D = pd.DataFrame(r)
    D['gain'] = D.mass - D.null
    D.to_pickle('out/exmap.pkl')
    for (t, u), d in D.groupby(['t', 'u']):
        d = d[(d.gain > 0.04) | (d.mass > 0.5)].sort_values('gain', ascending=False)
        print(
            t,
            u,
            len(d),
            ' | '.join(
                f'{x.a}-{x.b} mass {x.mass:.2f} null {x.null:.2f} r {x.r:.4f}'
                for x in d.head(10).itertuples()
            ),
        )
