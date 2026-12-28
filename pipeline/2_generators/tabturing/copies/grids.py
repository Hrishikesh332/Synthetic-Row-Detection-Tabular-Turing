"""Every hidden generator rounds its output to the finest decimal grid of each numeric column; so do the copies."""

import numpy as np

from ..data import dominant_lattice, finest_lattice, load


def coverage(v, a, s, tol=1.7e-6):
    return (np.abs(v - (a + s * np.round((v - a) / s))) < tol).mean()


def _refine(v, a, s):
    for radius in (200, 2000, 20000, 2e5, 3e6):
        k = np.round((v - a) / s)
        on = (np.abs(v - (a + s * k)) < 3e-6) & (np.abs(k) <= radius)
        if on.sum() >= 3 and np.ptp(k[on]) > 0:
            s, a = np.polyfit(k[on], v[on], 1)
    return a, s


def finest_grid(vals):
    """Finest decimal grid (offset, step) holding every value, or None if the step is below six decimals."""
    v = np.unique(np.asarray(vals, float))
    dl = dominant_lattice(vals)
    candidates = []
    if dl:
        candidates.append((dl[0], dl[1]))
    l3 = finest_lattice(vals, min_frac=0.999)
    if l3:
        candidates.append(l3)
    rs = np.random.RandomState(0)
    x = np.asarray(vals, float)
    for _ in range(4 if dl else 30):
        h = dominant_lattice(x[rs.rand(len(x)) < rs.uniform(0.25, 0.6)])
        if h and h[2] > 0.99:
            candidates.append((h[0], h[1]))
    best = None
    for a, s in candidates:
        for m in (1, 2, 5, 10, 20, 50, 100, 1000):
            s2 = s / m
            if s2 < 6e-6:
                break
            a2, s2 = _refine(v, a, s2)
            if coverage(v, a2, s2) >= (0.9985 if m == 1 and s2 < 3e-5 else 0.9995):
                if best is None or s2 > best[1] * 1.2:
                    best = (a2, s2)
                break
    return best


def table_grids(table):
    """Grid per numeric column of the real rows, widened with the test rows if they leave it."""
    train, test, feats, num, cat = load(table)
    real = train[train.label == "real"]
    out = {}
    for c in num:
        g = finest_grid(real[c].values)
        if g is not None and coverage(test[c].values, *g) < 0.99:
            g = finest_grid(np.r_[real[c].values, test[c].values])
        out[c] = g
    return out


def round_to_grid(S, num, cat, grid):
    S = S.copy()
    for c in num:
        v = S[c].astype(float).values
        g = grid[c]
        if g is not None:
            v = g[0] + g[1] * np.round((v - g[0]) / g[1])
        S[c] = np.round(v, 6) + 0.0
    for c in cat:
        S[c] = S[c].astype(str)
    return S
