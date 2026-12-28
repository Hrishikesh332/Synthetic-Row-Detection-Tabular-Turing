"""Competition files, the deterministic partition of each table's real rows and the value grids of numeric columns."""

import numpy as np
import pandas as pd

from .config import DATA


def load(table):
    """Train and test frames of a table, with its feature, numeric and categorical column names."""
    train = pd.read_csv(DATA / "train" / f"{table}.csv")
    test = pd.read_csv(DATA / "test" / f"{table}.csv")
    feats = [c for c in test.columns if c != "row_id"]
    cat = [c for c in feats if not pd.api.types.is_numeric_dtype(train[c])]
    num = [c for c in feats if c not in cat]
    return train, test, feats, num, cat


def real_parts(table, ab_seed=None, flip=False, hold_frac=0.2):
    """Partition the real training rows of a table into (A, R, H).

    H (20 %) is held out and scored like test rows; it depends on the table only. Without ab_seed, R is every other
    real row and A is None. With ab_seed, the rest is split in halves: A, the rows a reference generator is fitted on,
    and R, the reference the features are computed against (flip swaps the halves).
    """
    train = pd.read_csv(DATA / "train" / f"{table}.csv")
    real = train[train.label == "real"].reset_index(drop=True)
    table_id = int(table[1:])
    held = np.random.RandomState(table_id).rand(len(real)) < hold_frac
    H = real[held].reset_index(drop=True)
    real = real[~held].reset_index(drop=True)
    if ab_seed is None:
        return None, real, H
    in_a = np.random.RandomState(7919 * (ab_seed + 1) + table_id).rand(len(real)) < 0.5
    if flip:
        in_a = ~in_a
    return real[in_a].reset_index(drop=True), real[~in_a].reset_index(drop=True), H


def _approx_gcd(a, b, tol=2.5e-6):
    for _ in range(60):
        if b < 6e-6:
            return 0.0
        r = abs(a - b * np.round(a / b))
        if r < tol:
            return b
        a, b = b, r
    return 0.0


def finest_lattice(vals, tol=1.3e-6, min_frac=0.995):
    """Finest arithmetic lattice a + s * k that holds (almost) every value, or None. Values carry six decimals."""
    u = np.unique(np.asarray(vals, float))
    if len(u) < 2:
        return None
    if len(u) == 2:
        return (u[0], u[1] - u[0])
    d = np.diff(u)
    d = np.unique(np.round(d[d > 1.5e-6], 6))
    if len(d) == 0:
        return None
    g = d[0]
    for x in d[1:40]:
        g = _approx_gcd(max(g, x), min(g, x))
        if g == 0:
            break
    candidates = [g] if g > 0 else []
    candidates += [d[0] / m for m in (1, 2, 3, 4, 5)]
    for s in candidates:
        if s < 6e-6:
            continue
        a = u[np.argmin(np.abs(u - np.median(u)))]
        ok = True
        radius = max(60 * s, 4 * d[0])
        span = max(u.max() - a, a - u.min())
        while True:
            w = np.abs(u - a) <= radius
            if w.sum() >= 3:
                k = np.round((u[w] - a) / s)
                if np.ptp(k) > 0:
                    s2, a2 = np.polyfit(k, u[w], 1)
                    if (np.abs(u[w] - (a2 + s2 * k)) < tol).mean() < min_frac:
                        ok = False
                        break
                    s, a = s2, a2
            if radius >= span:
                break
            radius *= 3
        if not ok:
            continue
        k = np.round((u - a) / s)
        if (np.abs(u - (a + s * k)) < tol).mean() >= min_frac and np.ptp(k) < 3e6 and s > 6e-6:
            return (a, s)
    return None


def dominant_lattice(vals, tol=1.6e-6):
    """Arithmetic lattice (a, s, coverage) holding the largest share of a column's rows, or None.

    Coverage >= 0.995 is an exact lattice; 0.8 to 0.995 is a heaped column with off-lattice exceptions.
    """
    v = np.asarray(vals, float)
    u, cnt = np.unique(v, return_counts=True)
    if len(u) < 3:
        return None
    d = np.round(np.diff(u), 6)
    d = d[d > 1.5e-6]
    if len(d) < 2:
        return None
    ds = np.sort(d)
    group = np.r_[0, np.cumsum(np.diff(ds) > 2.5e-6)]
    modal = pd.Series(ds).groupby(group).agg(["mean", "size"]).sort_values("size", ascending=False)
    candidates = list(modal["mean"].values[:4]) + [ds[0]]
    best = None
    for s0 in candidates:
        for div in (1, 2, 5, 10):
            s = s0 / div
            if s < 6e-6:
                continue
            a = u[cnt.argmax()]
            radius = 40 * s
            span = max(u.max() - a, a - u.min())
            for _ in range(40):
                w = np.abs(u - a) <= radius
                k = np.round((u[w] - a) / s)
                on = np.abs(u[w] - (a + s * k)) < tol * 2
                if on.sum() >= 3 and np.ptp(k[on]) > 0:
                    s, a = np.polyfit(k[on], u[w][on], 1, w=cnt[w][on])
                if radius >= span:
                    break
                radius *= 3
            k = np.round((v - a) / s)
            if np.ptp(k) > 3e6:
                continue
            cov = (np.abs(v - (a + s * k)) < tol).mean()
            if best is None or cov > best[2] + 0.02 or (abs(cov - best[2]) <= 0.02 and s > best[1] * 1.5):
                best = (a, s, cov)
    if best is None or best[2] < 0.8:
        return None
    return best


def snap(v, lattice):
    a, s = lattice
    return np.round(a + s * np.round((np.asarray(v, float) - a) / s), 6)


def float_typed_columns(table, thr=0.01):
    """For every exact-lattice numeric column: True if the test file leaves the lattice, i.e. the raw column was a float.

    Generators that do not round to a column's decimals leave the lattice only in float-typed columns.
    """
    train, test, feats, num, cat = load(table)
    real = train[train.label == "real"]
    out = {}
    for c in num:
        dl = dominant_lattice(real[c].values)
        if dl is not None and dl[2] >= 0.995:
            v = test[c].values
            off = (np.abs(v - (dl[0] + dl[1] * np.round((v - dl[0]) / dl[1]))) >= 1.6e-6).mean()
            out[c] = off >= thr
    return out
