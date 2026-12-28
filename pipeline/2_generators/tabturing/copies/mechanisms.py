"""Mechanisms that copy the hidden generators, each checked against the labelled rows with a two-sample test.

G1 / G4  sequential CART donors (noisy categoricals / coherent categoricals and coarser numerics)
G2       two donor rows glued at one fixed column split per table (see g2_split.py)
G3       TVAE (reference.generators.tvae)
G5       SMOTE with k = 5
G6       diffusion on a 100-knot quantile transform, plus its diverged "blown-up" samples
G7       adversarial random forest
G8       independent columns with smeared, distorted marginals
G9       independent columns through a 100-knot inverse ECDF

Every mechanism has the signature f(A, num, cat, n, rs) -> DataFrame of n rows, fitted on the real rows A.
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import truncnorm
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import QuantileTransformer
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from ..config import DEVICE, SMOKE

torch.set_num_threads(1)


def sequential_cart(A, num, cat, n, rs, leaf=5, smooth=0.0, smooth_cat=None, leaf_cat=None):
    """Columns in random order, each drawn from the training rows in the leaf of a tree on the previous columns.

    With probability `smooth` (`smooth_cat` for categoricals) a cell is drawn from a random row instead.
    """
    cols = list(rs.permutation(num + cat))
    enc = {c: (A[c].values.astype(float) if c in num else pd.factorize(A[c])[0].astype(float)) for c in cols}
    raw = {c: A[c].values for c in cols}
    m = len(A)
    i0 = rs.randint(0, m, n)
    S_enc, S = {cols[0]: enc[cols[0]][i0]}, {cols[0]: raw[cols[0]][i0]}
    for j in range(1, len(cols)):
        c = cols[j]
        XA = np.hstack([enc[p][:, None] for p in cols[:j]])
        XS = np.hstack([S_enc[p][:, None] for p in cols[:j]])
        Tree = DecisionTreeRegressor if c in num else DecisionTreeClassifier
        min_leaf = leaf_cat if (leaf_cat and c in cat) else leaf
        tree = Tree(min_samples_leaf=min_leaf, random_state=int(rs.randint(1 << 30))).fit(XA, enc[c])
        leaf_a, leaf_s = tree.apply(XA), tree.apply(XS)
        order = np.argsort(leaf_a, kind="stable")
        lo = np.searchsorted(leaf_a[order], leaf_s, "left")
        hi = np.searchsorted(leaf_a[order], leaf_s, "right")
        pick = order[lo + (rs.rand(n) * (hi - lo)).astype(int)]
        p_random = smooth_cat if (smooth_cat is not None and c in cat) else smooth
        if p_random:
            z = rs.rand(n) < p_random
            pick = np.where(z, rs.randint(0, m, n), pick)
        S_enc[c], S[c] = enc[c][pick], raw[c][pick]
    return pd.DataFrame(S)


def smote(A, num, cat, n, rs, k=5, standardise=True):
    X = A[num].values.astype(float) if num else np.zeros((len(A), 0))
    if standardise and num:
        X = (X - X.mean(0)) / (X.std(0) + 1e-9)
    E = np.hstack([X] + [pd.get_dummies(A[c]).values.astype(float) * 0.7 for c in cat])
    _, idx = NearestNeighbors(n_neighbors=k + 1).fit(E).kneighbors(E)
    base = rs.randint(0, len(A), n)
    nb = idx[base, 1 + rs.randint(0, k, n)]
    lam = rs.rand(n)
    S = {}
    for c in num:
        a, b = A[c].values[base], A[c].values[nb]
        S[c] = a + lam * (b - a)
    for c in cat:
        a, b = A[c].values[base], A[c].values[nb]
        S[c] = np.where(lam < 0.5, a, b)
    return pd.DataFrame(S)


def smeared_marginals(A, num, cat, n, rs, s=0.3, bw=0.15, flat=0.85, cs=0.35, block=50):
    """Independent columns with smooth, imperfect marginals that stay inside the observed range.

    Each block of rows is another fit: a beta-distorted quantile draw plus kernel noise of bandwidth `bw` for
    numerics, flattened and perturbed level frequencies for categoricals.
    """
    out = []
    for _ in range(0, n, block):
        S = {}
        for c in num:
            x = A[c].values.astype(float)
            lo, hi = x.min(), x.max()
            q = np.sort(x)
            u = rs.beta(*np.exp(rs.normal(0, s, 2)), block)
            v = np.interp(u, np.linspace(0, 1, len(q)), q)
            h = bw * min(x.std(), (np.quantile(x, 0.75) - np.quantile(x, 0.25)) / 1.35 + 0.05 * x.std())
            w = v + h * rs.randn(block)
            for _ in range(20):
                bad = (w <= lo) | (w >= hi)
                if not bad.any():
                    break
                w[bad] = v[bad] + h * rs.randn(bad.sum())
            S[c] = np.clip(w, lo, hi)
        for c in cat:
            f = A[c].value_counts(normalize=True)
            w = f.values**flat * np.exp(rs.normal(0, cs, len(f)))
            S[c] = rs.choice(f.index.values.astype(object), block, p=w / w.sum())
        out.append(pd.DataFrame(S))
    return pd.concat(out, ignore_index=True)[:n]


def quantile_knots(A, num, cat, n, rs, p=0.15, mix=0.0, nq=100):
    """A donor row whose cells are resampled independently with probability p (every cell for a share `mix` of
    the rows); numerics then pass through 100 quantile knots."""
    base = rs.randint(0, len(A), n)
    independent_row = rs.rand(n) < mix
    S = {}
    knots_p = np.linspace(0, 1, min(nq, len(A)))
    for c in num + cat:
        z = (rs.rand(n) < p) | independent_row
        S[c] = A[c].values[np.where(z, rs.randint(0, len(A), n), base)]
    for c in num:
        knots = np.quantile(A[c].values, knots_p)
        x = S[c].astype(float)
        j = np.clip(np.searchsorted(knots, x, "right") - 1, 0, len(knots) - 2)
        S[c] = knots[j] + rs.rand(n) * (knots[j + 1] - knots[j])
    return pd.DataFrame(S)


def clipped_ecdf(A, num, cat, n, rs, lo=0.005, nq=100):
    """Independent columns through a 100-knot inverse ECDF that never leaves the 0.5 % .. 99.5 % quantile range."""
    S = {}
    knots_p = np.linspace(0, 1, min(nq, len(A)))
    for c in num:
        x = A[c].values.astype(float)
        v = np.interp(rs.rand(n), knots_p, np.quantile(x, knots_p))
        S[c] = np.clip(v, np.quantile(x, lo), np.quantile(x, 1 - lo))
    for c in cat:
        f = A[c].value_counts(normalize=True)
        S[c] = rs.choice(f.index.values.astype(object), n, p=f.values / f.values.sum())
    return pd.DataFrame(S)


def _onehot(A, cat):
    levels = [np.unique(A[c].astype(str)) for c in cat]
    blocks = [(A[c].astype(str).values[:, None] == lv[None]).astype(float) for c, lv in zip(cat, levels)]
    return (np.hstack(blocks) if blocks else np.zeros((len(A), 0))), levels


def diffusion(A, num, cat, n, rs, steps=3000, T=100, hidden=256, batch=256, lr=1e-3, nq=100):
    """Gaussian diffusion on quantile-normal numerics and +-1 one-hot categoricals with an MLP denoiser.

    On a GPU (TT_DEVICE) every random draw stays on the CPU, so only the arithmetic changes; if the GPU fails, the fit
    is redone on the CPU from the same state of rs.
    """
    if SMOKE:
        steps = max(20, steps // 100)
    if DEVICE != "cpu":
        state = rs.get_state()
        try:
            return _diffusion(A, num, cat, n, rs, steps, T, hidden, batch, lr, nq, DEVICE)
        except Exception as e:
            print(f"diffusion on {DEVICE} failed, redone on the cpu: {e!r}"[:300], flush=True)
            rs.set_state(state)
    return _diffusion(A, num, cat, n, rs, steps, T, hidden, batch, lr, nq, "cpu")


def _diffusion(A, num, cat, n, rs, steps, T, hidden, batch, lr, nq, device):
    dev = torch.device(device)
    torch.manual_seed(int(rs.randint(1 << 30)))
    if num:
        qt = QuantileTransformer(
            n_quantiles=min(nq, len(A)), output_distribution="normal", subsample=10**9, random_state=0
        ).fit(A[num].values.astype(float))
        XN = qt.transform(A[num].values.astype(float))
    else:
        XN = np.zeros((len(A), 0))
    O, levels = _onehot(A, cat)
    dn = len(num)
    X = torch.tensor(np.hstack([XN, O * 2 - 1]), dtype=torch.float32).to(dev)
    D = X.shape[1]
    beta = torch.linspace(1e-4, min(0.02 * 1000 / T, 0.5), T).to(dev)
    alpha = 1 - beta
    alpha_bar = torch.cumprod(alpha, 0)
    freq = (torch.exp(torch.linspace(0, -6, 16)) * 100 / T * 3).to(dev)
    embed = lambda t: torch.cat([torch.sin(t[:, None] * freq), torch.cos(t[:, None] * freq)], 1)
    net = nn.Sequential(
        nn.Linear(D + 32, hidden),
        nn.SiLU(),
        nn.Linear(hidden, hidden),
        nn.SiLU(),
        nn.Linear(hidden, hidden),
        nn.SiLU(),
        nn.Linear(hidden, D),
    ).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=lr)
    for _ in range(steps):
        x0 = X[torch.randint(0, len(X), (min(batch, len(X)),)).to(dev)]
        t = torch.randint(0, T, (len(x0),)).to(dev)
        e = torch.randn(x0.shape).to(dev)
        xt = alpha_bar[t].sqrt()[:, None] * x0 + (1 - alpha_bar[t]).sqrt()[:, None] * e
        loss = ((net(torch.cat([xt, embed(t.float())], 1)) - e) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        x = torch.randn(n, D).to(dev)
        for t in range(T - 1, -1, -1):
            e = net(torch.cat([x, embed(torch.full((n,), float(t), device=dev))], 1))
            x = (x - beta[t] / (1 - alpha_bar[t]).sqrt() * e) / alpha[t].sqrt() + (
                beta[t].sqrt() * torch.randn(x.shape).to(dev) if t else 0
            )
    r = x.cpu().numpy().astype(float)
    S = {c: v for c, v in zip(num, (qt.inverse_transform(r[:, :dn]) if dn else r[:, :0]).T)}
    st = dn
    for c, lv in zip(cat, levels):
        S[c] = lv[r[:, st : st + len(lv)].argmax(1)]
        st += len(lv)
    return pd.DataFrame(S)


def random_forest_density(A, num, cat, n, rs, trees=30, leaf=5, iters=5, finite=False):
    """Own adversarial random forest: real rows against leaf-resampled rows until the forest cannot tell them apart,
    then draw a leaf by real coverage and sample each column inside it (truncated normal for numerics)."""
    cols = num + cat
    m = len(A)
    factors = {c: pd.factorize(A[c].astype(str), sort=True) for c in cat}
    X = np.column_stack(
        [A[c].values.astype(float) if c in num else factors[c][0].astype(float) for c in cols]
    )
    d = X.shape[1]
    Z = np.column_stack([X[rs.randint(0, m, m), j] for j in range(d)])
    forest = None
    for _ in range(iters):
        forest = RandomForestClassifier(
            trees,
            min_samples_leaf=leaf,
            max_features="sqrt",
            random_state=int(rs.randint(1 << 30)),
            oob_score=True,
            n_jobs=1,
        ).fit(np.r_[X, Z], np.r_[np.ones(m), np.zeros(m)])
        if forest.oob_score_ <= 0.5:
            break
        leaves = forest.apply(X)
        tree_of = rs.randint(0, trees, m)
        i0 = rs.randint(0, m, m)
        Z = np.empty_like(X)
        for q in range(trees):
            w = np.where(tree_of == q)[0]
            lq = leaves[:, q]
            order = np.argsort(lq, kind="stable")
            target = lq[i0[w]]
            lo, hi = np.searchsorted(lq[order], target, "left"), np.searchsorted(lq[order], target, "right")
            for j in range(d):
                Z[w, j] = X[order[lo + (rs.rand(len(w)) * (hi - lo)).astype(int)], j]

    leaves = forest.apply(X)
    out = np.empty((n, d))
    tree_of = rs.randint(0, trees, n)
    i0 = rs.randint(0, m, n)
    global_lo, global_hi = X.min(0), X.max(0)
    for q in range(trees):
        w = np.where(tree_of == q)[0]
        if not len(w):
            continue
        tree = forest.estimators_[q].tree_
        lo = np.full((tree.node_count, d), -np.inf)
        hi = np.full((tree.node_count, d), np.inf)
        for v in range(tree.node_count):
            if tree.children_left[v] >= 0:
                left, right = tree.children_left[v], tree.children_right[v]
                lo[left], hi[left], lo[right], hi[right] = lo[v], hi[v], lo[v], hi[v]
                f = tree.feature[v]
                hi[left, f] = min(hi[left, f], tree.threshold[v])
                lo[right, f] = max(lo[right, f], tree.threshold[v])
        for i in w:
            L = leaves[i0[i], q]
            M = X[leaves[:, q] == L]
            for j in range(d):
                if j >= len(num):
                    out[i, j] = M[rs.randint(len(M)), j]
                    continue
                mu, sd = M[:, j].mean(), M[:, j].std(ddof=1) if len(M) > 1 else 0
                a, b = (
                    (max(lo[L, j], global_lo[j]), min(hi[L, j], global_hi[j]))
                    if finite
                    else (lo[L, j], hi[L, j])
                )
                if not sd > 1e-12:
                    out[i, j] = mu if len(np.unique(M[:, j])) == 1 else M[rs.randint(len(M)), j]
                    continue
                out[i, j] = truncnorm.rvs((a - mu) / sd, (b - mu) / sd, mu, sd, random_state=rs)
    S = {c: out[:, j] for j, c in enumerate(num)}
    S.update({c: np.asarray(factors[c][1])[out[:, len(num) + j].astype(int)] for j, c in enumerate(cat)})
    return pd.DataFrame(S)


def blow_up(D, A, num, cat, rs, p=1.0, sat=0.9, tail=0.7, block=50, cat_dom=0.75):
    """Turn clean diffusion rows into G6's diverged rows.

    Nearly every numeric cell moves onto the fit set's minimum or maximum (the quantile transform clips a diverged
    sample) and each categorical column collapses onto one or two levels. The side per column and the collapsed
    levels are unknown, so they are redrawn for every block of rows.
    """
    D = D.reset_index(drop=True).copy()
    out = []
    for b in range(0, len(D), block):
        S = D.iloc[b : b + block].copy()
        m = len(S)
        hit = rs.rand(m) < p
        for c in num:
            x = A[c].values.astype(float)
            lo, hi = x.min(), x.max()
            h = rs.beta(0.7, 0.7)
            u = rs.rand(m)
            side = rs.rand(m) < h
            v = S[c].values.astype(float).copy()
            q = np.where(side, 1 - rs.rand(m) * 0.03, rs.rand(m) * 0.03)
            near_end = np.quantile(x, q)
            new = np.where(u < sat, np.where(side, hi, lo), np.where(u < sat + (1 - sat) * tail, near_end, v))
            S[c] = np.where(hit, new, v)
        for c in cat:
            levels = A[c].astype(str).unique()
            first, second = levels[rs.randint(len(levels))], levels[rs.randint(len(levels))]
            u = rs.rand(m)
            v = S[c].astype(str).values
            S[c] = np.where(hit, np.where(u < cat_dom, first, np.where(u < cat_dom + 0.2, second, v)), v)
        out.append(S)
    return pd.concat(out, ignore_index=True)
