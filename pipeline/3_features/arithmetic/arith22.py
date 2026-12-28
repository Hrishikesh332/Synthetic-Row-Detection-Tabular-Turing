"""T22: f05 = a/n and f08 = 2c/n (both rounded to 5 decimals) with whole numbers a, c and the SAME hidden whole number n, and n is slightly below the count M in f09.
feats(R, D) -> DataFrame, one row per row of D.  Fitted on the reference rows R only: distribution of n - M; zero, unit and grid of the columns are constants of the released real rows.
  a22_all    log likelihood ratio of the rule for (f05, f08, f09) together: log sum_n p(n | M) * [f05*n and f08*n/2 whole] / (chance of that for free values)   (-6 = impossible for a real row)
  a22_58     the same for f05 and f08 alone (any n), a22_5m f05 with f09, a22_8m f08 with f09                                 -> says WHICH pair is broken (G2: the two parts of the split; G1, G4: all)
  a22_cnt    number of n that explain the row, a22_dev distance of the best n from its expected value (in sd)
  a22_n5, a22_n8  smallest denominator of f05 / f08 alone (201 = none up to 200): copied values have one, smooth values do not"""

import numpy as np, pandas as pd

Z5, U5, Z8, U8, Z9, H9 = -1.459934, 6.93786, -1.075124, 2 * 2.352774, -0.876817, 0.018816
TOL = 6.5e-6
NMAX = 420


def decode(D):
    return (D.f05.values - Z5) / U5, (D.f08.values - Z8) / U8, np.rint((D.f09.values - Z9) / H9).astype(int)


_N = np.arange(2, NMAX + 1)


def whole(x):
    """matrix rows x n: is x*n whole within the rounding of x to 5 decimals"""
    y = x[:, None] * _N[None]
    return np.abs(y - np.rint(y)) <= _N[None] * TOL


def prior(R):
    """p(n | M): n - M' (M' = code of f09) depends slowly on M'; from the reference rows by kernel weights over log(M'+30)"""
    x, y, m = decode(R)
    J = whole(x) & whole(y)
    lo = np.maximum((m + 24) * 0.8 - 6, 2)
    W = J & (_N[None] >= lo[:, None]) & (_N[None] <= (m + 32)[:, None])
    w = W / np.maximum(W.sum(1, keepdims=True), 1)
    i, j = np.nonzero(W)
    return m[i], _N[j] - m[i], w[i, j]


def feats(R, D):
    pm, pd_, pw = prior(R)
    x, y, m = decode(D)
    A, B = whole(x), whole(y)
    dl = np.arange(-80, 41)
    lm = np.log(np.maximum(pm + 30, 6.0))
    P = np.zeros((len(m), len(_N)))
    sd = np.zeros(len(m))
    mu = np.zeros(len(m))
    for u in np.unique(m):
        k = np.exp(-0.5 * ((lm - np.log(max(u + 30, 6.0))) / 0.08) ** 2) * pw + 1e-12
        h = np.bincount(np.clip(pd_ - dl[0], 0, len(dl) - 1), k, len(dl))
        h = np.convolve(h / h.sum(), [0.05, 0.1, 0.7, 0.1, 0.05], 'same') + 2e-5
        h /= h.sum()
        n = u + dl
        q = (n >= 2) & (n <= NMAX)
        r = np.zeros(len(_N))
        r[n[q] - 2] = h[q]
        i = m == u
        P[i] = r
        mu[i] = (h * dl).sum()
        sd[i] = np.sqrt((h * (dl - mu[i][0]) ** 2).sum())
    ch = np.minimum(1, _N * 2 * TOL)
    fl = lambda v: np.log(np.maximum(v, np.exp(-6.0)))
    U = np.full(len(_N), 1 / len(_N))
    both = A & B
    f = dict(
        a22_all=fl((P * both / ch**2).sum(1) * 1e-3) + np.log(1.0),
        a22_58=fl((U * both / ch**2).sum(1) * 1e-2),
        a22_5m=fl((P * A / ch).sum(1) * 3e-2),
        a22_8m=fl((P * B / ch).sum(1) * 3e-2),
    )
    W = both & (P > 1e-3)
    best = np.where(W.any(1), _N[(P * W).argmax(1)], -1)
    f['a22_cnt'] = np.minimum(W.sum(1), 6)
    f['a22_dev'] = np.where(best > 0, np.abs(best - m - mu) / np.maximum(sd, 0.5), 6.0).clip(0, 6)
    first = lambda M: np.where(M[:, :199].any(1), _N[M[:, :199].argmax(1)], 201)
    f['a22_n5'] = np.log(first(A))
    f['a22_n8'] = np.log(first(B))
    from donor import donor

    own = np.maximum(m + mu, 2.0)
    f.update(donor({'5': A, '8': B}, own, _N, 'a22c_'))
    f['a22c_s5x'] = np.log(first(A)) - np.log(own)
    f['a22c_s8x'] = np.log(first(B)) - np.log(own)
    return pd.DataFrame(f).astype(np.float32)
