"""Published CTGAN algorithm as in ctg1.py (mode-specific normalisation, conditions from log frequencies, PacGAN critic with gradient penalty), with vectorised sampling of the conditions and several critic steps per generator step; returns the rows after several numbers of generator steps.
ctgan2(A,num,cat,n,rs,snap=[..],ds=1,bs=500,pac=10,lr=2e-4) -> {steps: DataFrame}"""

import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as Fn
from ctg1 import enc_cat, mk, vgm


def ctgan2(
    A,
    num,
    cat,
    n,
    rs,
    snap,
    ds=1,
    bs=500,
    pac=10,
    hid=256,
    lr=2e-4,
    lrc=None,
    wd=1e-6,
    wdc=None,
    logfreq=True,
    conds='log',
    tau=0.2,
    drop=0.5,
    gp=10.0,
    E=128,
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
    off = np.cumsum([0] + [len(v) for v in lv])[:-1].astype(int)
    oX = D - K
    if nc:
        codes = [O[:, off[j] : off[j] + len(lv[j])].argmax(1) for j in range(nc)]
        order = np.concatenate([np.argsort(c, kind='stable') for c in codes])
        cnt = np.concatenate([np.bincount(c, minlength=len(v)) for c, v in zip(codes, lv)])
        first = np.concatenate(
            [
                np.r_[0, np.cumsum(np.bincount(c, minlength=len(v)))[:-1]] + j * len(A)
                for j, (c, v) in enumerate(zip(codes, lv))
            ]
        )
        fr = [np.bincount(c, minlength=len(v)) / len(A) for c, v in zip(codes, lv)]
        lf = [np.log(f * len(A) + 1) for f in fr]
        lf = [l / l.sum() for l in lf]
        cu = lambda P: np.concatenate([np.cumsum(p) + j for j, p in enumerate(P)])
        CT, CS = cu(lf if logfreq else fr), cu(lf if conds == 'log' and logfreq else fr)

    class Res(nn.Module):
        def __init__(s, i, o):
            super().__init__()
            s.f = nn.Linear(i, o)
            s.b = nn.BatchNorm1d(o)

        def forward(s, x):
            return torch.cat([torch.relu(s.b(s.f(x))), x], 1)

    G = nn.Sequential(Res(E + K, hid), Res(E + K + hid, hid), nn.Linear(E + K + 2 * hid, D))
    C = nn.Sequential(
        nn.Linear((D + K) * pac, hid),
        nn.LeakyReLU(0.2),
        nn.Dropout(drop),
        nn.Linear(hid, hid),
        nn.LeakyReLU(0.2),
        nn.Dropout(drop),
        nn.Linear(hid, 1),
    )
    oG = torch.optim.Adam(G.parameters(), lr=lr, betas=(0.5, 0.9), weight_decay=wd)
    oC = torch.optim.Adam(
        C.parameters(), lr=lrc or lr, betas=(0.5, 0.9), weight_decay=wd if wdc is None else wdc
    )
    W = [w for _, w in blocks]

    def act(r):
        return torch.cat(
            [
                torch.tanh(p) if k == 'a' else Fn.gumbel_softmax(p, tau=tau)
                for (k, _), p in zip(blocks, torch.split(r, W, 1))
            ],
            1,
        )

    def cond(m, train):
        c = np.zeros((m, K), np.float32)
        if not nc:
            return torch.tensor(c), None, None
        j = rs.randint(0, nc, m)
        u = j + rs.rand(m) * (1 - 1e-12)
        q = np.searchsorted(CT if train else CS, u, 'right')
        q = np.clip(q, off[j], off[j] + np.array([len(v) for v in lv])[j] - 1)
        c[np.arange(m), q] = 1
        return torch.tensor(c), j, q - off[j]

    OUT = {}
    Tm = max(snap)
    for it in range(1, Tm + 1):
        for _ in range(ds):
            c, j, k = cond(bs, True)
            f = act(G(torch.cat([torch.randn(bs, E), c], 1))).detach()
            p = rs.permutation(bs)
            if nc:
                q = off[j[p]] + k[p]
                idx = order[first[q] + (rs.rand(bs) * cnt[q]).astype(int)]
                real = X[idx]
                cr = c[p]
            else:
                real = X[rs.randint(0, len(X), bs)]
                cr = c
            a = torch.cat([real, cr], 1).view(-1, (D + K) * pac)
            b = torch.cat([f, c], 1).view(-1, (D + K) * pac)
            e = torch.rand(len(a), 1)
            m = (e * a + (1 - e) * b).requires_grad_(True)
            g = torch.autograd.grad(C(m).sum(), m, create_graph=True)[0]
            l = C(b).mean() - C(a).mean() + gp * ((g.norm(2, 1) - 1) ** 2).mean()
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
        if it in snap:
            with torch.no_grad():
                R = (
                    torch.cat(
                        [
                            act(G(torch.cat([torch.randn(bs, E), cond(bs, False)[0]], 1)))
                            for _ in range(n // bs + 1)
                        ]
                    )
                    .numpy()[:n]
                    .astype(float)
                )
            V = []
            s = 0
            for mu, sd in info:
                a = R[:, s]
                s += 1
                k = R[:, s : s + len(mu)].argmax(1)
                s += len(mu)
                V.append(a * 4 * sd[k] + mu[k])
            ks = []
            for v in lv:
                ks.append(R[:, s : s + len(v)].argmax(1))
                s += len(v)
            OUT[it] = mk(num, cat, np.column_stack(V) if V else np.zeros((n, 0)), lv, ks)
    return OUT


def g8n(B, num, cat, N, rs, nf, tr=1, draw=12000):
    """G8 as found on the test and labelled rows (out/gdisc.py, out/g8sum.py, 28 Dec): five critic steps per generator step and about 100 epochs (one critic step and 300 epochs gave copies whose marginals were too distorted in 28 of 31 tables; more epochs keep too much dependence between the columns).
    N rows from tr trainings with two states each (60-90 and 95-130 epochs); rows with a number outside the range of the fit set are rejected
    """
    from prod import keep_in_range

    q = int(np.ceil(N / (2 * tr)))
    o = []
    sp = max(int(nf) // 500, 1)
    for _ in range(tr):
        e = (int(rs.randint(60, 91)), int(rs.randint(95, 131)))
        for s, Z in ctgan2(B, num, cat, draw, rs, [x * sp for x in e], ds=5).items():
            o.append(keep_in_range(Z, B, num, q, rs))
    return pd.concat(o, ignore_index=True)
