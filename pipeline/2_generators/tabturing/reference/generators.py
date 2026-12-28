"""Reference generators ("zoo"): our own synthetic rows, generated only from the real training rows.

Each generator is fitted on half A of a table's real rows (see data.real_parts); the other half is the reference the
features are computed against. Every file is seeded from (table, generator, split), so runs are deterministic.
Runs in the generator environment (requirements/generators.txt):

    python -m tabturing.reference.generators T01,T02 0
"""

import sys
import tempfile
import zlib

import numpy as np
import pandas as pd

from ..config import DEVICE, SMOKE, ZOO, finish, out_of_time
from ..data import dominant_lattice, float_typed_columns, load, real_parts, snap

N_ROWS = 100 if SMOKE else 300
OWN = [
    "smote",
    "smoten",
    "smotex",
    "indep",
    "indepn",
    "noise",
    "noise15",
    "noise40",
    "swap",
    "swap10",
    "swap50",
    "cart",
    "cart20",
    "cartnum",
    "hist",
    "histn",
    "gmm",
    "arf",
    "arfn",
    "dsind",
    "ocop",
    "ocopn",
    "ovae",
    "ovaen",
]
NOT_ROUNDED = {
    "smoten",
    "noise",
    "histn",
    "indepn",
    "noise15",
    "noise40",
    "gmm",
    "smotex",
    "arfn",
    "ocopn",
    "ovaen",
}


def round_to_lattice(S, A, num, cat, float_cols, rounds):
    """Snap numerics to the column's exact lattice (integer-typed columns always, float-typed ones if `rounds`)."""
    S = S.copy()
    for c in num:
        v = S[c].astype(float).values
        dl = dominant_lattice(A[c].values)
        if dl is not None and dl[2] >= 0.995 and (rounds or not float_cols.get(c, False)):
            v = snap(v, (dl[0], dl[1]))
        S[c] = np.round(v, 6)
    for c in cat:
        S[c] = S[c].astype(str)
    return S


def smote(A, num, cat, n, rs, k=5, lo=0.0, hi=1.0):
    from sklearn.neighbors import NearestNeighbors

    parts = [A[num].values / (A[num].std().values + 1e-9)] if num else []
    for c in cat:
        parts.append(pd.get_dummies(A[c]).values.astype(float) * 0.7)
    E = np.hstack(parts)
    _, idx = NearestNeighbors(n_neighbors=k + 1).fit(E).kneighbors(E)
    base = rs.randint(0, len(A), n)
    nb = idx[base, 1 + rs.randint(0, k, n)]
    lam = lo + (hi - lo) * rs.rand(n)
    S = {}
    for c in num:
        a, b = A[c].values[base], A[c].values[nb]
        S[c] = a + lam * (b - a)
    for c in cat:
        a, b = A[c].values[base], A[c].values[nb]
        S[c] = np.where(lam < 0.5, a, b)
    return pd.DataFrame(S)


def independent(A, num, cat, n, rs):
    return pd.DataFrame({c: A[c].values[rs.randint(0, len(A), n)] for c in num + cat})


def noise(A, num, cat, n, rs, sd=0.05):
    S = A.iloc[rs.randint(0, len(A), n)][num + cat].reset_index(drop=True)
    for c in num:
        S[c] = S[c].values + rs.randn(n) * sd * A[c].std()
    return S


def swap(A, num, cat, n, rs, p=0.3):
    S = A.iloc[rs.randint(0, len(A), n)][num + cat].reset_index(drop=True)
    for c in num + cat:
        m = rs.rand(n) < p
        v = S[c].values.copy()
        v[m] = A[c].values[rs.randint(0, len(A), m.sum())]
        S[c] = v
    return S


def cart(A, num, cat, n, rs, min_leaf=5, independent_cat=False):
    """Sequential CART (synthpop style): each column is drawn from the training rows in the same leaf."""
    from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

    cols = list(rs.permutation(num + cat))
    if independent_cat:
        cols = list(rs.permutation(num)) + list(cat)
    enc = {c: (A[c].values.astype(float) if c in num else pd.factorize(A[c])[0].astype(float)) for c in cols}
    raw = {c: A[c].values for c in cols}
    S_enc, S = {}, {}
    i0 = rs.randint(0, len(A), n)
    S_enc[cols[0]], S[cols[0]] = enc[cols[0]][i0], raw[cols[0]][i0]
    for j in range(1, len(cols)):
        c, prev = cols[j], cols[:j]
        if independent_cat and c in cat:
            pick = rs.randint(0, len(A), n)
            S_enc[c], S[c] = enc[c][pick], raw[c][pick]
            continue
        XA = np.column_stack([enc[p] for p in prev])
        XS = np.column_stack([S_enc[p] for p in prev])
        Tree = DecisionTreeRegressor if c in num else DecisionTreeClassifier
        tree = Tree(min_samples_leaf=min_leaf, random_state=int(rs.randint(1 << 30))).fit(XA, enc[c])
        leaf_a, leaf_s = tree.apply(XA), tree.apply(XS)
        order = np.argsort(leaf_a, kind="stable")
        lo = np.searchsorted(leaf_a[order], leaf_s, "left")
        hi = np.searchsorted(leaf_a[order], leaf_s, "right")
        pick = order[lo + (rs.rand(n) * (hi - lo)).astype(int)]
        S_enc[c], S[c] = enc[c][pick], raw[c][pick]
    return pd.DataFrame(S)


def histogram(A, num, cat, n, rs, bins=20):
    """Independent columns: histogram bin frequencies, uniform inside a bin."""
    S = {}
    for c in num:
        cnt, edges = np.histogram(A[c].values, bins=bins)
        b = rs.choice(bins, n, p=cnt / cnt.sum())
        S[c] = edges[b] + rs.rand(n) * (edges[b + 1] - edges[b])
    for c in cat:
        S[c] = A[c].values[rs.randint(0, len(A), n)]
    return pd.DataFrame(S)


def gmm(A, num, cat, n, rs, k=10):
    from sklearn.mixture import GaussianMixture

    sd = A[num].std().values + 1e-9 if num else None
    onehots = [pd.get_dummies(A[c]) for c in cat]
    parts = ([A[num].values / sd] if num else []) + [o.values.astype(float) for o in onehots]
    E = np.hstack(parts)
    model = GaussianMixture(
        n_components=min(k, max(2, len(A) // 50)),
        covariance_type="diag" if E.shape[1] > 60 else "full",
        reg_covar=1e-3,
        random_state=int(rs.randint(1 << 30)),
    ).fit(E)
    Sx, _ = model.sample(n)
    Sx = Sx[rs.permutation(n)]
    S, j = {}, len(num)
    for i, c in enumerate(num):
        S[c] = Sx[:, i] * sd[i]
    for c, o in zip(cat, onehots):
        S[c] = o.columns.values[Sx[:, j : j + o.shape[1]].argmax(1)]
        j += o.shape[1]
    return pd.DataFrame(S)


def gaussian_copula(A, num, cat, n, rs, smooth=False):
    """Normal scores per column, one correlation matrix, empirical inverse marginals; categoricals through their
    cumulative-frequency intervals. smooth adds kernel noise to the numeric marginals."""
    from scipy.stats import norm, rankdata

    cols = num + cat
    m = len(A)
    U = np.zeros((m, len(cols)))
    enc = {}
    for j, c in enumerate(cols):
        if c in num:
            U[:, j] = (rankdata(A[c].values, method="average") - 0.5) / m
        else:
            vc = A[c].value_counts()
            p = (vc / vc.sum()).values
            hi = np.cumsum(p)
            lo = hi - p
            pos = pd.Series(np.arange(len(vc)), index=vc.index)[A[c].values].values
            U[:, j] = lo[pos] + rs.rand(m) * (hi[pos] - lo[pos])
            enc[c] = (vc.index.values, hi)
    Z = norm.ppf(np.clip(U, 1e-4, 1 - 1e-4))
    corr = np.corrcoef(Z.T) + 1e-6 * np.eye(len(cols))
    w, V = np.linalg.eigh(corr)
    Us = norm.cdf(rs.randn(n, len(cols)) @ (V * np.sqrt(np.clip(w, 1e-9, None))).T)
    S = {}
    for j, c in enumerate(cols):
        if c in num:
            v = np.quantile(A[c].values, Us[:, j])
            if smooth:
                v = v + rs.randn(n) * 0.05 * A[c].std()
            S[c] = v
        else:
            levels, hi = enc[c]
            S[c] = levels[np.minimum(np.searchsorted(hi, Us[:, j]), len(levels) - 1)]
    return pd.DataFrame(S)


def tvae(A, num, cat, n, seed, clip=True, epochs=150, noise=1.0, redraw=False):
    """Tabular VAE with mode-specific normalisation (Xu et al., 2019), in plain PyTorch.

    Each numeric column becomes a Bayesian-GMM mode one-hot plus a scalar offset; categoricals are one-hot. Sampling
    adds `noise` times the learned sigma to the offsets. redraw re-samples cells that fall outside the fitted range
    instead of leaving them on the range ends; clip clips to the range.

    On a GPU (TT_DEVICE) every random draw stays on the CPU, so only the arithmetic changes; if the GPU fails, the
    same fit is redone on the CPU.
    """
    if SMOKE:
        epochs = max(2, epochs // 50)
    if DEVICE != "cpu":
        try:
            return _tvae(A, num, cat, n, seed, clip, epochs, noise, redraw, DEVICE)
        except Exception as e:
            print(f"tvae on {DEVICE} failed, redone on the cpu: {e!r}"[:300], flush=True)
    return _tvae(A, num, cat, n, seed, clip, epochs, noise, redraw, "cpu")


def _tvae(A, num, cat, n, seed, clip, epochs, noise, redraw, device):
    import torch
    from sklearn.mixture import BayesianGaussianMixture

    torch.set_num_threads(1)
    dev = torch.device(device)
    torch.manual_seed(seed)
    rs = np.random.RandomState(seed)
    blocks, parts, info = [], [], []
    for c in num:
        x = A[c].values.astype(float).reshape(-1, 1)
        g = BayesianGaussianMixture(
            n_components=10,
            weight_concentration_prior_type="dirichlet_process",
            weight_concentration_prior=1e-3,
            n_init=1,
            max_iter=100,
            random_state=seed % 100000,
        ).fit(x)
        valid = np.where(g.weights_ > 0.005)[0]
        mu, sd = g.means_[valid, 0], np.sqrt(g.covariances_[valid].reshape(-1))
        pr = g.predict_proba(x)[:, valid] + 1e-6
        pr /= pr.sum(1, keepdims=True)
        k = (pr.cumsum(1) > rs.rand(len(x), 1)).argmax(1)
        a = np.clip((x[:, 0] - mu[k]) / (4 * sd[k]), -0.99, 0.99)
        onehot = np.zeros((len(x), len(valid)))
        onehot[np.arange(len(x)), k] = 1
        parts += [a.reshape(-1, 1), onehot]
        blocks += [("a", 1), ("s", len(valid))]
        info.append((c, mu, sd))
    cat_levels = {}
    for c in cat:
        levels, inv = np.unique(A[c].values.astype(str), return_inverse=True)
        onehot = np.zeros((len(A), len(levels)))
        onehot[np.arange(len(A)), inv] = 1
        parts.append(onehot)
        blocks.append(("s", len(levels)))
        cat_levels[c] = levels

    nn = torch.nn
    X = torch.tensor(np.hstack(parts), dtype=torch.float32).to(dev)
    D, E = X.shape[1], 64
    encoder = nn.Sequential(nn.Linear(D, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU()).to(dev)
    f_mu, f_logvar = nn.Linear(128, E).to(dev), nn.Linear(128, E).to(dev)
    decoder = nn.Sequential(
        nn.Linear(E, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, D)
    ).to(dev)
    sigma = nn.Parameter((torch.ones(D) * 0.1).to(dev))
    params = list(encoder.parameters()) + list(f_mu.parameters()) + list(f_logvar.parameters())
    opt = torch.optim.Adam(params + list(decoder.parameters()) + [sigma], lr=1e-3, weight_decay=1e-5)
    gen = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        perm = torch.randperm(len(X), generator=gen)
        for i in range(0, len(X), 500):
            xb = X[perm[i : i + 500]]
            h = encoder(xb)
            mu_, lv_ = f_mu(h), f_logvar(h)
            rec = decoder(mu_ + torch.randn(mu_.shape, generator=gen).to(dev) * torch.exp(0.5 * lv_))
            loss, st = 0, 0
            for kind, w in blocks:
                if kind == "a":
                    s_ = sigma[st]
                    loss = (
                        loss
                        + ((xb[:, st] - torch.tanh(rec[:, st])) ** 2 / 2 / (s_**2)).sum()
                        + torch.log(s_) * len(xb)
                    )
                else:
                    loss = loss + nn.functional.cross_entropy(
                        rec[:, st : st + w], xb[:, st : st + w].argmax(1), reduction="sum"
                    )
                st += w
            kl = -0.5 * torch.sum(1 + lv_ - mu_**2 - lv_.exp())
            opt.zero_grad()
            ((2 * loss + kl) / len(xb)).backward()
            opt.step()
            sigma.data.clamp_(0.01, 1.0)
    with torch.no_grad():
        rec = decoder(torch.randn(n, E, generator=gen).to(dev)).cpu().numpy()
        sg = sigma.detach().cpu().numpy()

    S, st = {}, 0
    for c, mu, sd in info:
        base = np.tanh(rec[:, st])
        scale = sg[st] * noise
        st += 1
        k = rec[:, st : st + len(mu)].argmax(1)
        st += len(mu)
        v = np.clip(base + rs.randn(n) * scale, -1, 1) * 4 * sd[k] + mu[k]
        lo, hi = A[c].min(), A[c].max()
        if redraw:
            for _ in range(30):
                bad = (v < lo) | (v > hi)
                if not bad.any():
                    break
                v[bad] = np.clip(base[bad] + rs.randn(bad.sum()) * scale, -1, 1) * 4 * sd[k[bad]] + mu[k[bad]]
        if clip:
            v = np.clip(v, lo, hi)
        S[c] = v
    for c in cat:
        levels = cat_levels[c]
        S[c] = levels[rec[:, st : st + len(levels)].argmax(1)]
        st += len(levels)
    return pd.DataFrame(S)


class _PositionalSeries(pd.Series):
    """arfpy indexes factor_cols both by label and by position (pandas < 3 behaviour)."""

    def __getitem__(self, k):
        if isinstance(k, (int, np.integer)):
            return bool(self.values[k])
        return super().__getitem__(k)


def arf(A, num, cat, n, seed):
    """Adversarial random forest (arfpy): FORDE density estimation and FORGE sampling."""
    if not hasattr(np, "in1d"):
        np.in1d = np.isin
    from arfpy import arf as arfpy

    df = A[num + cat].copy()
    for c in cat:
        df[c] = df[c].astype(object)
    np.random.seed(seed)
    if "random_state" in arfpy.arf.__init__.__code__.co_varnames:
        model = arfpy.arf(x=df, verbose=False, random_state=seed % 100000)
    else:
        model = arfpy.arf(x=df, verbose=False)
    model.forde()
    model.factor_cols = _PositionalSeries(model.factor_cols)
    return model.forge(n=n)


def datasynthesizer_independent(A, num, cat, n, seed):
    """DataSynthesizer in independent-attribute mode without differential-privacy noise."""
    from DataSynthesizer.DataDescriber import DataDescriber
    from DataSynthesizer.DataGenerator import DataGenerator

    with tempfile.TemporaryDirectory() as td:
        csv, description = f"{td}/a.csv", f"{td}/d.json"
        A[num + cat].to_csv(csv, index=False)
        describer = DataDescriber(category_threshold=20)
        describer.describe_dataset_in_independent_attribute_mode(
            dataset_file=csv,
            epsilon=0,
            attribute_to_is_categorical={c: True for c in cat},
            seed=seed % 100000,
        )
        describer.save_dataset_description_to_file(description)
        generator = DataGenerator()
        generator.generate_dataset_in_independent_mode(n, description, seed=seed % 100000)
        return generator.synthetic_dataset


def sample(name, A, num, cat, n, rs, seed):
    """n rows of zoo generator `name` fitted on A."""
    if name in ("smote", "smoten"):
        return smote(A, num, cat, n, rs)
    if name == "smotex":
        return smote(A, num, cat, n, rs, lo=-0.4, hi=1.4)
    if name == "indep":
        return independent(A, num, cat, n, rs)
    if name == "indepn":
        S = independent(A, num, cat, n, rs)
        for c in num:
            S[c] = S[c].values + rs.randn(n) * 0.02 * A[c].std()
        return S
    if name in ("noise", "noise15", "noise40"):
        return noise(A, num, cat, n, rs, sd={"noise": 0.05, "noise15": 0.15, "noise40": 0.4}[name])
    if name in ("swap", "swap10", "swap50"):
        return swap(A, num, cat, n, rs, p={"swap": 0.3, "swap10": 0.1, "swap50": 0.5}[name])
    if name == "cart":
        return cart(A, num, cat, n, rs)
    if name == "cart20":
        return cart(A, num, cat, n, rs, min_leaf=20)
    if name == "cartnum":
        return cart(A, num, cat, n, rs, independent_cat=True)
    if name in ("hist", "histn"):
        return histogram(A, num, cat, n, rs)
    if name == "gmm":
        return gmm(A, num, cat, n, rs)
    if name in ("arf", "arfn"):
        return arf(A, num, cat, n, seed)
    if name == "dsind":
        return datasynthesizer_independent(A, num, cat, n, seed)
    if name in ("ocop", "ocopn"):
        return gaussian_copula(A, num, cat, n, rs, smooth=name == "ocopn")
    if name in ("ovae", "ovaen"):
        return tvae(A, num, cat, n, seed, clip=name == "ovae")
    raise ValueError(f"unknown generator {name}")


def zoo_path(table, name, ab_seed, flip):
    return ZOO / f"{table}_{name}_ab{ab_seed}{'f' if flip else ''}.csv"


def generate(table, name, ab_seed, flip):
    path = zoo_path(table, name, ab_seed, flip)
    if path.exists():
        return
    train, test, feats, num, cat = load(table)
    A, _, _ = real_parts(table, ab_seed, flip)
    seed = zlib.crc32(f"{table}|{name}|{ab_seed}|{flip}".encode()) % (2**31)
    rs = np.random.RandomState(seed)
    np.random.seed(seed)
    S = sample(name, A, num, cat, N_ROWS, rs, seed)
    S = round_to_lattice(S[num + cat], A, num, cat, float_typed_columns(table), name not in NOT_ROUNDED)[
        feats
    ]
    S.insert(0, "row_id", [f"zoo_{name}_{i}" for i in range(len(S))])
    S["label"] = "zoo_" + name
    ZOO.mkdir(parents=True, exist_ok=True)
    S.to_csv(path.with_name(path.name + ".tmp"), index=False)
    path.with_name(path.name + ".tmp").replace(path)


if __name__ == "__main__":
    tables, ab_seed = sys.argv[1].split(","), int(sys.argv[2])
    for flip in (False, True):
        for t in tables:
            for name in OWN:
                if not zoo_path(t, name, ab_seed, flip).exists():
                    finish(not out_of_time())
                    generate(t, name, ab_seed, flip)
                    print(t, name, ab_seed, flip, flush=True)
