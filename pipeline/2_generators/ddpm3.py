"""Own implementation of the published TabDDPM algorithm (Kotelnikov et al. 2023) in the form used by synthcity (Apache-2.0): the multinomial loss is
up-weighted by T, columns with at most 10 distinct values are categorical, larger categoricals enter as quantile-normal label codes, training runs over whole epochs.
 Gaussian diffusion on quantile-normal numerics, multinomial diffusion on
categoricals, cosine schedule with 1000 steps, eps-prediction without clipping, MLP denoiser with a sinusoidal time embedding, annealed AdamW."""

import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as Fn, copy, math
from sklearn.preprocessing import QuantileTransformer


def ddpm(
    A,
    num,
    cat,
    n,
    rs,
    epochs=1000,
    lr=2e-3,
    wd=1e-4,
    batch=1024,
    layers=(256, 256, 256),
    dim_t=128,
    T=1000,
    ema=False,
    anneal=True,
    nq=None,
    sched='cos',
    var_='beta',
    catmode='multi',
    act='relu',
    lib=True,
    mw=None,
    cond=None,
    clip=None,
):
    mw = (T if lib else 1.0) if mw is None else mw
    A = A.copy()
    num0, cat0 = list(num), list(cat)
    codes = {}
    yc = None
    if cond is not None:
        cond = cat[cond] if isinstance(cond, int) else cond
        yl = np.unique(A[cond].astype(str))
        yc = np.searchsorted(yl, A[cond].astype(str).values)
        cat = [c for c in cat if c != cond]
        num = [c for c in num if c != cond]
    if lib:
        for c in cat:
            u = np.unique(A[c].astype(str))
            if len(u) > 10:
                u = rs.permutation(u)
                codes[c] = u
                A[c] = pd.Series(A[c].astype(str)).map({v: i for i, v in enumerate(u)}).values.astype(float)
        disc = [c for c in num if A[c].nunique() <= 10]
        back = {c: {str(v): v for v in A[c].unique()} for c in disc}
        num, cat = [c for c in num if c not in disc] + [c for c in cat if c in codes], [
            c for c in cat if c not in codes
        ] + disc
    torch.manual_seed(int(rs.randint(1 << 30)))
    nq = nq or max(min(len(A) // 30, 1000), 10)
    dn = len(num)
    if dn:
        qt = QuantileTransformer(
            n_quantiles=min(nq, len(A)), output_distribution='normal', subsample=10**9, random_state=0
        ).fit(A[num].values.astype(float))
        XN = torch.tensor(qt.transform(A[num].values.astype(float)), dtype=torch.float32)
    else:
        XN = torch.zeros(len(A), 0)
    lv = [np.unique(A[c].astype(str)) for c in cat]
    K = [len(v) for v in lv]
    dnum = dn
    if catmode == 'gauss' and K:
        OH = [
            (A[c].astype(str).values[:, None] == v[None]).astype(np.float32) * 2 - 1 for c, v in zip(cat, lv)
        ]
        XN = torch.cat([XN, torch.tensor(np.hstack(OH))], 1)
        dn = XN.shape[1]
        Kg = K
        K = []
    XC = torch.tensor(
        (
            np.column_stack([np.searchsorted(v, A[c].astype(str).values) for c, v in zip(cat, lv)])
            if K
            else np.zeros((len(A), 0))
        ),
        dtype=torch.long,
    )
    ab = lambda t: math.cos((t + 0.008) / 1.008 * math.pi / 2) ** 2
    beta = torch.tensor([min(1 - ab((i + 1) / T) / ab(i / T), 0.999) for i in range(T)], dtype=torch.float64)
    al = 1 - beta
    acp = torch.cumprod(al, 0)
    prev = torch.cat([torch.ones(1, dtype=torch.float64), acp[:-1]])
    if sched == 'lin':
        beta = torch.linspace(1e-4 * 1000 / T, min(0.02 * 1000 / T, 0.999), T, dtype=torch.float64)
        al = 1 - beta
        acp = torch.cumprod(al, 0)
        prev = torch.cat([torch.ones(1, dtype=torch.float64), acp[:-1]])
    if sched == 'linraw':
        beta = torch.linspace(1e-4, 0.02, T, dtype=torch.float64)
        al = 1 - beta
        acp = torch.cumprod(al, 0)
        prev = torch.cat([torch.ones(1, dtype=torch.float64), acp[:-1]])
    pvar = beta * (1 - prev) / (1 - acp)
    c1 = beta * prev.sqrt() / (1 - acp)
    c2 = (1 - prev) * al.sqrt() / (1 - acp)
    var = torch.cat([pvar[1:2], beta[1:]]) if var_ == 'beta' else torch.cat([pvar[1:2], pvar[1:]])
    f = lambda v: v.float()
    lal = f(torch.log(al))
    lacp = f(torch.log(acp))
    l1a = f(torch.log(torch.clamp(1 - al, min=1e-40)))
    l1acp = f(torch.log(torch.clamp(1 - acp, min=1e-40)))
    D = dn + sum(K)
    sl = []
    s = dn
    for k in K:
        sl.append(slice(s, s + k))
        s += k

    class Net(nn.Module):
        def __init__(z):
            super().__init__()
            z.p = nn.Linear(D, dim_t)
            z.t = nn.Sequential(nn.Linear(dim_t, dim_t), nn.SiLU(), nn.Linear(dim_t, dim_t))
            z.l = nn.Embedding(len(yl), dim_t) if yc is not None else None
            L = []
            i = dim_t
            for h in layers:
                L += [nn.Linear(i, h), nn.ReLU() if act == 'relu' else nn.SiLU()]
                i = h
            z.m = nn.Sequential(*L, nn.Linear(i, D))

        def forward(z, x, t, y=None):
            h = dim_t // 2
            fr = torch.exp(-math.log(10000) * torch.arange(h).float() / h)
            a = t[:, None].float() * fr[None]
            e = z.t(torch.cat([torch.cos(a), torch.sin(a)], 1))
            e = e if y is None else e + Fn.silu(z.l(y))
            return z.m(z.p(x) + e)

    YT = torch.tensor(yc, dtype=torch.long) if yc is not None else None
    net = Net()
    em = copy.deepcopy(net)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    lae = lambda a, b: torch.logaddexp(a, b)

    def qpred(lx0, t, k):
        return lae(lx0 + lacp[t][:, None], l1acp[t][:, None] - math.log(k))

    def qpost(lx0, lxt, t, k):
        tm = (t - 1).clamp(min=0)
        a = torch.where(t[:, None] == 0, lx0, qpred(lx0, tm, k))
        u = a + lae(lxt + lal[t][:, None], l1a[t][:, None] - math.log(k))
        return u - torch.logsumexp(u, 1, keepdim=True)

    gumb = lambda l: (l - torch.log(-torch.log(torch.rand_like(l) + 1e-30) + 1e-30)).argmax(1)
    loh = lambda i, k: torch.log(Fn.one_hot(i, k).float().clamp(min=1e-30))
    nb = math.ceil(len(A) / batch)
    steps = epochs * nb
    for it in range(steps):
        b = it % nb
        ix = torch.arange(b * batch, min((b + 1) * batch, len(A)))
        t = torch.randint(0, T, (len(ix),))
        x0 = XN[ix]
        e = torch.randn_like(x0)
        xt = f(acp.sqrt())[t][:, None] * x0 + f((1 - acp).sqrt())[t][:, None] * e
        pr = [xt]
        L0 = []
        LT = []
        for j, k in enumerate(K):
            l0 = loh(XC[ix, j], k)
            lt = loh(gumb(qpred(l0, t, k)), k)
            L0.append(l0)
            LT.append(lt)
            pr.append(lt)
        out = net(torch.cat(pr, 1), t, None if YT is None else YT[ix])
        loss = ((out[:, :dn] - e) ** 2).mean() if dn else 0.0
        if K:
            kl = 0
            for j, k in enumerate(K):
                lh = Fn.log_softmax(out[:, sl[j]], 1)
                a = qpost(L0[j], LT[j], t, k)
                b = qpost(lh, LT[j], t, k)
                q = (a.exp() * (a - b)).sum(1)
                dec = -(L0[j].exp() * b).sum(1)
                kl = kl + torch.where(t == 0, dec, q)
            loss = loss + kl.mean() / len(K) * mw
        opt.zero_grad()
        loss.backward()
        opt.step()
        if ema:
            with torch.no_grad():
                for a, b in zip(em.parameters(), net.parameters()):
                    a.mul_(0.999).add_(b, alpha=0.001)
        if anneal:
            for g in opt.param_groups:
                g['lr'] = lr * (1 - (it // nb + 1) / epochs)
    m = em if ema else net
    sr, srm1 = f((1 / acp).sqrt()), f((1 / acp - 1).sqrt())
    C1, C2, V = f(c1), f(c2), f(var)
    with torch.no_grad():
        ys = None if YT is None else YT[torch.tensor(rs.randint(0, len(A), n))]
        x = torch.randn(n, dn)
        lc = [loh(gumb(torch.zeros(n, k)), k) for k in K]
        for i in range(T - 1, -1, -1):
            t = torch.full((n,), i)
            out = m(torch.cat([x] + lc, 1), t, ys)
            new = []
            for j, k in enumerate(K):
                new.append(loh(gumb(qpost(Fn.log_softmax(out[:, sl[j]], 1), lc[j], t, k)), k))
            if dn:
                x0 = sr[i] * x - srm1[i] * out[:, :dn]
                x0 = x0 if clip is None else x0.clamp(-clip, clip)
                x = C1[i] * x0 + C2[i] * x + (V[i].sqrt() * torch.randn_like(x) if i else 0)
            lc = new
    S = {}
    if dn and dnum:
        r0 = np.nan_to_num(x.numpy().astype(float), nan=0.0, posinf=1e6, neginf=-1e6)
        r = r0[:, :dnum]
        S.update({c: v for c, v in zip(num, qt.inverse_transform(r).T)})
        blown = (np.abs(r) > 5.19).mean(1) > 0.5
    if catmode == 'gauss' and cat:
        q = dnum
        for c, v in zip(cat, lv):
            S[c] = v[r0[:, q : q + len(v)].argmax(1)]
            q += len(v)
    for c, v, l in zip(cat, lv, lc):
        S[c] = v[l.argmax(1).numpy()]
    if ys is not None:
        S[cond] = yl[ys.numpy()]
    if lib:
        for c, u in codes.items():
            S[c] = u[np.clip(np.round(np.nan_to_num(np.asarray(S[c], float))), 0, len(u) - 1).astype(int)]
        for c in disc:
            S[c] = np.array([back[c][v] for v in S[c]], float)
    D = pd.DataFrame(S)[num0 + cat0]
    D.attrs['blown'] = blown if dnum else np.zeros(n, bool)
    return D
