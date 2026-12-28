"""learned features for the per-fit corrections of the generators 3 and 8 (28 Dec).  A network with a narrow last layer learns from the plain values of a copy which of my simulated fits made it.  Its last layer phi(x) (DE numbers) spans the ways in which single fits differ:
log density of fit f against the mean of all fits = z_f . phi(x) - norm.  Three members, each trained on two thirds of the fits; the third it has never seen gives mean and covariance of z (prior); the z of the real fit comes from the test rows (EM as in tiltp.py).
functions: train(N,C,F,seed) -> model, embed(model,N,C) -> members x rows x DE, prior(E0,Ec,Fc,held) , solve(..)"""

import os, time, numpy as np, torch, torch.nn as nn, torch.nn.functional as TF

DEV = os.environ.get('DEV', 'mps' if torch.backends.mps.is_available() else 'cpu')
E_ = lambda k, d: type(d)(os.environ.get(k, d))
DE, ST, BS, LR, WD, DR, HD, KP, SG = (
    E_('DE', 32),
    E_('ST', 1800),
    E_('FBS', 768),
    E_('FLR', 2e-3),
    E_('FWD', 0.02),
    E_('FDR', 0.25),
    E_('FHD', 192),
    E_('FKP', 8),
    E_('FSG', 0.5),
)
M = 3


class Net(nn.Module):
    def __init__(s, dn, cards, nf):
        super().__init__()
        r = lambda *z: nn.Parameter(torch.randn(*z))
        s.dn = dn
        s.f = r(M, 1, dn, KP) if dn else None
        if dn:
            s.f.data *= SG
            s.p = r(M, dn, 2 * KP + 1, 12)
            s.p.data /= (2 * KP + 1) ** 0.5
        s.off = (
            torch.tensor(np.r_[0, np.cumsum(cards)[:-1]].astype(np.int64), device=DEV) if len(cards) else None
        )
        s.e = r(M, int(sum(cards)), 8) if len(cards) else None
        if len(cards):
            s.e.data *= 0.5
        d = dn * 13 + 8 * len(cards)
        s.w1 = r(M, d, HD)
        s.w1.data /= d**0.5
        s.b1 = nn.Parameter(torch.zeros(M, 1, HD))
        s.w2 = r(M, HD, HD)
        s.w2.data /= HD**0.5
        s.b2 = nn.Parameter(torch.zeros(M, 1, HD))
        s.w3 = r(M, HD, DE)
        s.w3.data /= HD**0.5
        s.o = nn.Parameter(torch.zeros(M, DE, nf))
        s.ob = nn.Parameter(torch.zeros(M, 1, nf))
        s.g = nn.Parameter(torch.ones(M, 1, HD))
        s.g2 = nn.Parameter(torch.ones(M, 1, HD))

    def phi(s, x, c):
        h = []
        nz = lambda q, g: q / (q.pow(2).mean(-1, keepdim=True) + 1e-6).sqrt() * g
        if s.dn:
            a = 2 * np.pi * x[..., None] * s.f
            v = torch.cat([torch.sin(a), torch.cos(a), x[..., None]], -1)
            h += [TF.silu(torch.einsum('ebdk,edko->ebdo', v, s.p)).flatten(2), x]
        if s.e is not None:
            ix = c + s.off
            h.append(torch.stack([s.e[i][ix[i]] for i in range(M)]).flatten(2))
        h = torch.cat(h, -1)
        h = TF.dropout(TF.silu(nz(torch.bmm(h, s.w1) + s.b1, s.g)), DR, s.training)
        h = h + TF.dropout(TF.silu(nz(torch.bmm(h, s.w2) + s.b2, s.g2)), DR, s.training)
        return torch.bmm(h, s.w3)

    def forward(s, x, c):
        return torch.bmm(TF.dropout(s.phi(x, c), 0.1, s.training), s.o) + s.ob


def train(N, C, F, seed=0, log=None):
    """N numbers (normal scores), C category codes, F number of the fit of every row"""
    torch.manual_seed(seed)
    rs = np.random.RandomState(seed)
    u, fi = np.unique(F, return_inverse=True)
    fo = rs.permutation(np.arange(len(u)) % M)
    hold = rs.rand(len(F)) < 0.12
    cards = [int(C[:, j].max()) + 2 for j in range(C.shape[1])]
    cl = np.array(cards) - 1
    X = torch.tensor(np.clip(N, -5, 5).astype(np.float32), device=DEV)
    Z = torch.tensor(
        (
            np.clip(C.astype(np.int64), 0, cl[None] if len(cards) else None)
            if len(cards)
            else np.zeros((len(N), 0), np.int64)
        ),
        device=DEV,
    )
    Y = torch.tensor(fi.astype(np.int64), device=DEV)
    w = 1 / np.bincount(fi)[fi]
    net = Net(N.shape[1], cards, len(u)).to(DEV)
    net.cards = cl
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=WD, betas=(0.9, 0.98))
    tr = [np.where((fo[fi] != m) & ~hold)[0] for m in range(M)]
    va = [rs.permutation(np.where((fo[fi] != m) & hold)[0])[:3000] for m in range(M)]
    pt = [w[i] / w[i].sum() for i in tr]
    pw = [np.bincount(fi)[fi[i]].astype(float) ** 0.5 * w[i] for i in tr]
    pt = [q / q.sum() for q in pw]
    nv = min(len(v) for v in va)
    va = torch.tensor(np.stack([v[:nv] for v in va]), device=DEV)
    best = (1e9, None, 0)
    lp = [
        torch.tensor(
            np.log(np.maximum(np.bincount(fi[i], pt[m], len(u)), 1e-12)).astype(np.float32), device=DEV
        )
        for m, i in enumerate(tr)
    ]
    LP = torch.stack(lp)[:, None]
    bad = 0
    draw = np.stack([rs.choice(tr[m], (ST, BS), p=pt[m]) for m in range(M)], 1)
    net.train()
    t0 = time.time()
    for k in range(ST):
        for g_ in opt.param_groups:
            g_['lr'] = LR * min(1, (k + 1) / 100) * (0.5 * (1 + np.cos(np.pi * k / ST)) * 0.95 + 0.05)
        i = torch.tensor(draw[k], device=DEV)
        l = TF.cross_entropy((net(X[i], Z[i]) + LP).flatten(0, 1), Y[i].flatten()) * M
        opt.zero_grad()
        l.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 5.0)
        opt.step()
        if (k + 1) % 150 == 0:
            net.eval()
            with torch.no_grad():
                q = torch.log_softmax(net(X[va], Z[va]) + LP, -1).gather(-1, Y[va][..., None])[..., 0]
                b = LP.expand(-1, nv, -1).gather(-1, Y[va][..., None])[..., 0]
                v = float((b - q).mean())
            net.train()
            if v < best[0]:
                best = (v, {a: t.detach().clone() for a, t in net.state_dict().items()}, k + 1)
                bad = 0
            else:
                bad += 1
            if bad >= 4:
                break
    net.load_state_dict(best[1])
    net.eval()
    net.LP = LP
    net.info = (best[0], best[2], k + 1, time.time() - t0)
    return net, u, fo


def embed(net, N, C, bs=16384):
    o = []
    with torch.no_grad():
        for i in range(0, len(N), bs):
            x = torch.tensor(np.clip(N[i : i + bs], -5, 5).astype(np.float32), device=DEV)[None].expand(
                M, -1, -1
            )
            c = torch.tensor(
                (
                    np.clip(C[i : i + bs].astype(np.int64), 0, net.cards[None])
                    if len(net.cards)
                    else np.zeros((len(x[0]), 0), np.int64)
                ),
                device=DEV,
            )[None].expand(M, -1, -1)
            o.append(net.phi(x, c).cpu().numpy())
    return np.concatenate(o, 1)


def ratios(net, N, C, bs=8192):
    """log p_f(x) / mean of the member's fits, members x rows x fits (fits outside the member's training part: -99)"""
    o = []
    lp = net.LP.cpu().numpy()
    with torch.no_grad():
        for i in range(0, len(N), bs):
            x = torch.tensor(np.clip(N[i : i + bs], -5, 5).astype(np.float32), device=DEV)[None].expand(
                M, -1, -1
            )
            c = torch.tensor(
                (
                    np.clip(C[i : i + bs].astype(np.int64), 0, net.cards[None])
                    if len(net.cards)
                    else np.zeros((len(x[0]), 0), np.int64)
                ),
                device=DEV,
            )[None].expand(M, -1, -1)
            l = net(x, c)
            o.append((l - torch.logsumexp(l + net.LP, -1, keepdim=True)).cpu().numpy())
    q = np.concatenate(o, 1)
    q[np.broadcast_to(lp < -20, q.shape)] = -99
    return q
