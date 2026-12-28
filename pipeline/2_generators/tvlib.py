"""Own implementation of the published TVAE (Xu et al. 2019) with the usual default settings: latent size 128, encoder and decoder 128-128, 300 passes over the fit set in batches of 500 including the incomplete last one, Adam 1e-3 with weight decay 1e-5, reconstruction term doubled, one learned noise level per output that is also used when sampling"""

import numpy as np, pandas as pd


def tvae(
    A,
    num,
    cat,
    n,
    seed,
    epochs=300,
    E=128,
    hid=128,
    full=False,
    lib_order=False,
    bs=500,
    steps=None,
    rf=2.0,
    noise=True,
    snaps=None,
    bye=False,
):
    import torch
    from ctg1 import vgm
    from sklearn.mixture import BayesianGaussianMixture

    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rs = np.random.RandomState(seed)
    blocks, parts, info = [], [], []
    for c in num:
        x = A[c].values.astype(float).reshape(-1, 1)
        g = BayesianGaussianMixture(
            n_components=min(10, len(x)),
            weight_concentration_prior_type='dirichlet_process',
            weight_concentration_prior=1e-3,
            n_init=1,
            max_iter=100,
            random_state=seed % 100000,
        ).fit(x)
        v = np.where(g.weights_ > 0.005)[0]
        mu, sd = g.means_[v, 0], np.sqrt(g.covariances_[v].reshape(-1))
        pr = g.predict_proba(x)[:, v] + 1e-6
        pr /= pr.sum(1, keepdims=True)
        k = (pr.cumsum(1) > rs.rand(len(x), 1)).argmax(1)
        a = np.clip((x[:, 0] - mu[k]) / (4 * sd[k]), -0.99, 0.99)
        parts += [a[:, None], np.eye(len(v))[k]]
        blocks += [('a', 1), ('s', len(v))]
        info.append((c, mu, sd))
    lv = {}
    for c in cat:
        l, i = np.unique(A[c].values.astype(str), return_inverse=True)
        parts.append(np.eye(len(l))[i])
        blocks.append(('s', len(l)))
        lv[c] = l
    nn = torch.nn
    F = nn.functional
    X = torch.tensor(np.hstack(parts), dtype=torch.float32)
    D = X.shape[1]
    enc = nn.Sequential(nn.Linear(D, hid), nn.ReLU(), nn.Linear(hid, hid), nn.ReLU())
    f1, f2 = nn.Linear(hid, E), nn.Linear(hid, E)
    dec = nn.Sequential(nn.Linear(E, hid), nn.ReLU(), nn.Linear(hid, hid), nn.ReLU(), nn.Linear(hid, D))
    sg = nn.Parameter(torch.ones(D) * 0.1)
    opt = torch.optim.Adam(
        [*enc.parameters(), *f1.parameters(), *f2.parameters(), *dec.parameters(), sg],
        lr=1e-3,
        weight_decay=1e-5,
    )
    st = np.cumsum([0] + [w for _, w in blocks])
    ia = torch.tensor([s for (k, _), s in zip(blocks, st) if k == 'a'], dtype=torch.long)
    sf = [(int(s), int(s + w)) for (k, w), s in zip(blocks, st) if k == 's']
    Y = [X[:, a:b].argmax(1) for a, b in sf]

    def sample():
        with torch.no_grad():
            r = dec(torch.randn(n, E)).numpy().astype(float)
            s = sg.detach().numpy().copy()
        S = {}
        q = 0
        for c, mu, sd in info:
            b = np.tanh(r[:, q]) + (rs.randn(n) * s[q] if noise else 0)
            q += 1
            k = r[:, q : q + len(mu)].argmax(1)
            q += len(mu)
            S[c] = np.clip(b, -1, 1) * 4 * sd[k] + mu[k]
        for c in cat:
            l = lv[c]
            S[c] = l[r[:, q : q + len(l)].argmax(1)]
            q += len(l)
        return pd.DataFrame(S)[list(num) + list(cat)]

    def stream():
        if steps is None:
            for _ in range(epochs):
                p = torch.randperm(len(X))
                for i in range(0, len(X), bs):
                    j = p[i : i + bs]
                    if full and len(j) < bs and len(X) >= bs:
                        continue
                    yield j
        else:
            b = min(bs, len(X))
            p = torch.randperm(len(X))
            q_ = 0
            for _ in range(int(steps)):
                if q_ + b > len(X):
                    p = torch.randperm(len(X))
                    q_ = 0
                yield p[q_ : q_ + b]
                q_ += b

    out = {}
    done = 0
    snaps = sorted(snaps) if snaps else None
    if snaps and not bye:
        steps = snaps[-1]
    for j in stream():
        if True:
            x = X[j]
            h = enc(x)
            m, l = f1(h), f2(h)
            r = dec(m + torch.randn_like(m) * torch.exp(0.5 * l))
            s = sg[ia]
            L = ((x[:, ia] - torch.tanh(r[:, ia])) ** 2 / 2 / s**2).sum() + torch.log(s).sum() * len(x)
            for (a, b), y in zip(sf, Y):
                L = L + F.cross_entropy(r[:, a:b], y[j], reduction='sum')
            kl = -0.5 * torch.sum(1 + l - m**2 - l.exp())
            opt.zero_grad()
            ((rf * L + kl) / len(x)).backward()
            opt.step()
            sg.data.clamp_(0.01, 1.0)
            done += 1
            if snaps and done in snaps:
                out[done] = sample()
    return out if snaps else sample()
