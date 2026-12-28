"""Own implementation of the published CTGAN algorithm (Xu et al. 2019): mode-specific normalisation, conditional vector with
log-frequency training-by-sampling, PacGAN critic with gradient penalty."""

import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as Fn


def enc_cat(A, cat):
    lv = [np.unique(A[c].astype(str)) for c in cat]
    O = [(A[c].astype(str).values[:, None] == l[None]).astype(float) for c, l in zip(cat, lv)]
    return (np.hstack(O) if O else np.zeros((len(A), 0))), lv


def mk(num, cat, XN, lv, ks):
    S = {c: XN[:, j] for j, c in enumerate(num)}
    S.update({c: lv[j][ks[j]] for j, c in enumerate(cat)})
    return pd.DataFrame(S)


def vgm(A, num, rs, seed):
    from sklearn.mixture import BayesianGaussianMixture

    info = []
    parts = []
    blocks = []
    for c in num:
        x = A[c].values.astype(float).reshape(-1, 1)
        g = BayesianGaussianMixture(
            n_components=min(10, len(np.unique(x))),
            weight_concentration_prior=1e-3,
            max_iter=100,
            random_state=seed % 99991,
        ).fit(x)
        v = np.where(g.weights_ > 0.005)[0]
        mu = g.means_[v, 0]
        sd = np.sqrt(g.covariances_[v].reshape(-1))
        pr = g.predict_proba(x)[:, v] + 1e-6
        pr /= pr.sum(1, keepdims=True)
        k = (pr.cumsum(1) > rs.rand(len(x), 1)).argmax(1)
        a = np.clip((x[:, 0] - mu[k]) / (4 * sd[k]), -0.99, 0.99)
        oh = np.eye(len(v))[k]
        parts += [a[:, None], oh]
        blocks += [('a', 1), ('m', len(v))]
        info.append((mu, sd))
    return info, parts, blocks


def ctgan(
    A,
    num,
    cat,
    n,
    rs,
    epochs=300,
    bs=500,
    pac=10,
    hid=256,
    clip=True,
    steps=None,
    lr=2e-4,
    logfreq=True,
    conds='orig',
    temp=0.2,
    bgm=None,
    wd=1e-6,
    evalbn=False,
):
    seed = int(rs.randint(1 << 30))
    torch.manual_seed(seed)
    info, parts, blocks = vgm(A, num, rs, seed)
    O, lv = enc_cat(A, cat)
    st = 0
    for v in lv:
        parts.append(O[:, st : st + len(v)])
        blocks.append(('c', len(v)))
        st += len(v)
    X = torch.tensor(np.hstack(parts), dtype=torch.float32)
    D = X.shape[1]
    nc = len(cat)
    K = sum(map(len, lv))
    off = np.cumsum([0] + [len(v) for v in lv])[:-1]
    oX = D - K
    codes = [O[:, off[j] : off[j] + len(lv[j])].argmax(1) for j in range(nc)]
    rowsby = [[np.where(codes[j] == k)[0] for k in range(len(lv[j]))] for j in range(nc)]
    fr = [np.bincount(codes[j], minlength=len(lv[j])) / len(A) for j in range(nc)]
    lf = [np.log(f * len(A) + 1) for f in fr]
    lf = [l / l.sum() for l in lf]

    class Res(nn.Module):
        def __init__(s, i, o):
            super().__init__()
            s.f = nn.Linear(i, o)
            s.b = nn.BatchNorm1d(o)

        def forward(s, x):
            return torch.cat([torch.relu(s.b(s.f(x))), x], 1)

    E = 128
    G = nn.Sequential(Res(E + K, hid), Res(E + K + hid, hid), nn.Linear(E + K + 2 * hid, D))
    C = nn.Sequential(
        nn.Linear((D + K) * pac, hid),
        nn.LeakyReLU(0.2),
        nn.Dropout(0.5),
        nn.Linear(hid, hid),
        nn.LeakyReLU(0.2),
        nn.Dropout(0.5),
        nn.Linear(hid, 1),
    )
    oG = torch.optim.Adam(G.parameters(), lr=lr, betas=(0.5, 0.9), weight_decay=wd)
    oC = torch.optim.Adam(C.parameters(), lr=lr, betas=(0.5, 0.9), weight_decay=wd)

    def act(r):
        o = []
        s = 0
        for k, w in blocks:
            o.append(torch.tanh(r[:, s : s + 1]) if k == 'a' else Fn.gumbel_softmax(r[:, s : s + w], tau=0.2))
            s += w
        return torch.cat(o, 1)

    def cond(m, train):
        c = np.zeros((m, K), np.float32)
        if not nc:
            return torch.tensor(c), None, None
        j = rs.randint(0, nc, m)
        k = np.array(
            [rs.choice(len(lv[q]), p=(lf[q] if (train or conds == 'log') and logfreq else fr[q])) for q in j]
        )
        c[np.arange(m), off[j] + k] = 1
        return torch.tensor(c), j, k

    T = steps or epochs * max(len(A) // bs, 1)
    for it in range(T):
        c, j, k = cond(bs, True)
        f = act(G(torch.cat([torch.randn(bs, E), c], 1)))
        p = rs.permutation(bs)
        if nc:
            idx = np.array([rowsby[j[q]][k[q]][rs.randint(len(rowsby[j[q]][k[q]]))] for q in p])
            real = X[idx]
            cr = c[p]
        else:
            real = X[rs.randint(0, len(X), bs)]
            cr = c
        a = torch.cat([real, cr], 1).view(-1, (D + K) * pac)
        b = torch.cat([f.detach(), c], 1).view(-1, (D + K) * pac)
        e = torch.rand(len(a), 1)
        m = (e * a + (1 - e) * b).requires_grad_(True)
        g = torch.autograd.grad(C(m).sum(), m, create_graph=True)[0]
        l = C(b).mean() - C(a).mean() + 10 * ((g.norm(2, 1) - 1) ** 2).mean()
        oC.zero_grad()
        l.backward()
        oC.step()
        c, j, k = cond(bs, True)
        r = G(torch.cat([torch.randn(bs, E), c], 1))
        f = act(r)
        l = -C(torch.cat([f, c], 1).view(-1, (D + K) * pac)).mean()
        if nc:
            ce = 0
            for q in range(nc):
                w = np.where(j == q)[0]
                if len(w):
                    ce = ce + Fn.cross_entropy(
                        r[w][:, oX + off[q] : oX + off[q] + len(lv[q])], torch.tensor(k[w]), reduction='sum'
                    )
            l = l + ce / bs
        oG.zero_grad()
        l.backward()
        oG.step()
    if evalbn:
        G.eval()
    with torch.no_grad():
        c, _, _ = cond(max(n, 500), False)
        r = act(G(torch.cat([torch.randn(len(c), E), c], 1))).numpy()[:n].astype(float)
    V = []
    s = 0
    for mu, sd in info:
        a = r[:, s]
        s += 1
        k = r[:, s : s + len(mu)].argmax(1)
        s += len(mu)
        V.append(a * 4 * sd[k] + mu[k])
    V = np.column_stack(V) if V else np.zeros((n, 0))
    if clip and len(num):
        V = np.clip(V, A[num].min().values, A[num].max().values)
    ks = []
    for v in lv:
        ks.append(r[:, s : s + len(v)].argmax(1))
        s += len(v)
    return mk(num, cat, V, lv, ks)


def tvae(A, num, cat, n, rs, epochs=300, clip=True):
    from gen_zoo import g_ovae

    return g_ovae(A, num, cat, n, int(rs.randint(1 << 30)), clip=clip, epochs=epochs)
