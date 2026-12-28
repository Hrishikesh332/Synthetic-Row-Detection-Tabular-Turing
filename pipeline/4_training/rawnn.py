"""Which generator made a row?  Network on the plain values: every number through learned periodic features, categories through embeddings, eight members per model with their own batches; partner of the trees raw9.py.
python rawnn.py check TABLE        last fits kept out, result out/rawnn_ho_{t}.npz        python rawnn.py run TABLES     -> out/rawnn/{t}.pkl (as raw9.py)
REF=1 (NALL=1 ranks among all released rows): arrays {t}_f.npz of rawfix.py (every row described by the released rows without its own fit set); XE=st status of the values, rel match with related tables, 1 both. Without REF the status inputs leak: never use them
XE=1: further inputs from SSD rawnn/{t}_e.npz (sbn.py: tolerant match with related tables, status of the values); XE=st only the status, XE=rel only the match
env STEPS, BS batch per member, HID, ENS, LR, WD, DRO, SIG spread of the periodic features, KP number of them, ED size per column, DEV, SEED, NOISE jitter of the numbers"""

import sys, os, time, numpy as np, torch, torch.nn as nn, torch.nn.functional as TF

E = lambda k, d: type(d)(os.environ.get(k, d))
STEPS, BS, HID, ENS, LR, WD, DRO, SIG, KP, ED, DEV, SEED, NOISE = (
    E('STEPS', 8000),
    E('BS', 384),
    E('HID', 384),
    E('ENS', 8),
    E('LR', 2e-3),
    E('WD', 2e-2),
    E('DRO', 0.15),
    E('SIG', 0.7),
    E('KP', 24),
    E('ED', 12),
    E('DEV', 'mps'),
    E('SEED', 0),
    E('NOISE', 0.0),
)
D_ = os.environ.get('RNND', 'big/rawnn')
torch.set_num_threads(int(os.environ.get('TNT', 2)))
SR = os.environ.get('SIGR', '')
SV = torch.tensor(np.geomspace(*[float(v) for v in SR.split(':')], KP).astype(np.float32)) if SR else SIG
FMASK = E('FMASK', 0.0)
MIX = E('MIX', 0.0)
HMIX = E('HMIX', 0.0)
COLD = E('COLD', 0.0)


class Lin(nn.Module):
    def __init__(s, a, b):
        super().__init__()
        s.w = nn.Parameter(torch.randn(ENS, a, b) / a**0.5)
        s.b = nn.Parameter(torch.zeros(ENS, 1, b))

    def forward(s, x):
        return torch.baddbmm(s.b, x, s.w)


class Net(nn.Module):
    def __init__(s, dn, cards, nc, dx=0):
        super().__init__()
        s.dn = dn
        s.dx = dx
        s.f = nn.Parameter(torch.randn(ENS, 1, dn, KP) * SV) if dn else None
        s.p = nn.Parameter(torch.randn(ENS, dn, 2 * KP + 1, ED) / (2 * KP + 1) ** 0.5) if dn else None
        s.pb = nn.Parameter(torch.zeros(ENS, 1, dn, ED)) if dn else None
        s.off = torch.tensor(np.r_[0, np.cumsum(cards)[:-1]].astype(np.int64)) if len(cards) else None
        s.e = nn.Parameter(torch.randn(ENS, int(sum(cards)), ED) * 0.3) if len(cards) else None
        d = (dn + len(cards)) * ED + dn + dx
        s.l1, s.l2, s.l3, s.o = Lin(d, HID), Lin(HID, HID), Lin(HID, HID), Lin(HID, nc)
        s.n1, s.n2 = nn.LayerNorm(HID), nn.LayerNorm(HID)
        s.fm = ((torch.rand(ENS, 1, dx) < FMASK).float() / FMASK**0.5).to(DEV) if FMASK and dx else None

    def forward(s, x, c, mx=None):
        B = x.shape[1]
        h = []
        ex = x[..., s.dn :]
        x = x[..., : s.dn]
        ex = ex if s.fm is None else ex * s.fm
        dr = s.training and COLD > 0
        mk = (lambda n: (torch.rand(ENS, B, n, device=x.device) > COLD).float() / (1 - COLD)) if dr else None
        if s.dx:
            h.append(ex * mk(s.dx) if dr else ex)
        if s.dn:
            a = 2 * np.pi * x[..., None] * s.f
            v = torch.cat([torch.sin(a), torch.cos(a), x[..., None]], -1)
            v = TF.relu(torch.einsum('ebdk,edko->ebdo', v, s.p) + s.pb)
            m = mk(s.dn) if dr else None
            h += [(v * m[..., None] if dr else v).reshape(ENS, B, -1), x * m if dr else x]
        if s.e is not None:
            ix = c + s.off.to(c.device)
            q = torch.stack([s.e[i][ix[i]] for i in range(ENS)])
            h.append((q * mk(q.shape[2])[..., None] if dr else q).reshape(ENS, B, -1))
        h = torch.cat(h, -1)
        h = h if mx is None or not MIX else mx[0] * h + (1 - mx[0]) * h[:, mx[1]]
        h = TF.silu(s.n1(s.l1(h)))
        h = h if mx is None or not HMIX else mx[0] * h + (1 - mx[0]) * h[:, mx[1]]
        h = TF.dropout(h, DRO, s.training)
        h = h + TF.dropout(TF.silu(s.n2(s.l2(h))), DRO, s.training)
        h = TF.silu(s.l3(h))
        return s.o(h)


class FT(nn.Module):
    """ARCH=ft: attention between the columns; one token per column (number: periodic features + status of its value, category: embedding), one per block of further inputs"""

    def __init__(s, dn, cards, nc, dx):
        super().__init__()
        D = E('FD', 96)
        s.dn = dn
        s.dx = dx
        s.ds = dn if dx >= dn and os.environ.get('XE', '') in ('1', 'st') else 0
        s.f = nn.Parameter(torch.randn(dn, KP) * SV) if dn else None
        s.p = nn.Parameter(torch.randn(dn, 2 * KP + 1, D) / (2 * KP + 1) ** 0.5) if dn else None
        s.pb = nn.Parameter(torch.randn(dn, D) * 0.02) if dn else None
        s.ps = nn.Parameter(torch.randn(dn, D) * 0.1) if s.ds else None
        s.off = torch.tensor(np.r_[0, np.cumsum(cards)[:-1]].astype(np.int64)) if len(cards) else None
        s.e = nn.Embedding(int(sum(cards)), D) if len(cards) else None
        s.ec = nn.Parameter(torch.randn(len(cards), D) * 0.02) if len(cards) else None
        s.nx = dx - s.ds
        s.x = nn.Linear(s.nx, 2 * D) if s.nx > 0 else None
        s.cls = nn.Parameter(torch.randn(1, 1, D) * 0.02)
        s.D = D
        s.t = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    D, 8, 2 * D, dropout=E('FDO', 0.1), activation='gelu', batch_first=True, norm_first=True
                )
                for _ in range(E('FL', 3))
            ]
        )
        s.n = nn.LayerNorm(D)
        s.o = nn.Linear(D, nc)

    def forward(s, x, c):
        x = x[0]
        c = c[0]
        ex = x[:, s.dn :]
        v = x[:, : s.dn]
        h = [s.cls.expand(len(x), -1, -1)]
        if s.dn:
            a = 2 * np.pi * v[..., None] * s.f
            q = torch.cat([torch.sin(a), torch.cos(a), v[..., None]], -1)
            q = torch.einsum('bdk,dko->bdo', q, s.p) + s.pb
            q = q + ex[:, : s.ds, None] * s.ps if s.ds else q
            h.append(q)
        if s.e is not None:
            h.append(s.e(c + s.off.to(c.device)) + s.ec)
        if s.x is not None:
            h.append(s.x(ex[:, s.ds :]).reshape(len(x), 2, s.D))
        h = torch.cat(h, 1)
        for l in s.t:
            h = l(h)
        return s.o(s.n(h[:, 0]))[None]


class FT2(nn.Module):
    """ARCH=ft2: attention between the columns, ENS members, written with plain matrix products (nn.TransformerEncoderLayer and scaled_dot_product_attention give wrong gradients on the graphics chip of the Mac)
    tokens: one per number (periodic features of its normal score + status of the value), one per category, XTK for the further inputs, one for the answer      env FD width, FL layers, FH heads, FDO dropout, FF width of the inner layer (times FD)
    """

    def __init__(s, dn, cards, nc, dx):
        super().__init__()
        D = E('FD', 96)
        s.D = D
        s.H = E('FH', 6)
        s.L = E('FL', 3)
        s.dn = dn
        s.dx = dx
        s.ds = dn if dx >= dn and os.environ.get('XE', '') in ('1', 'st') else 0
        s.nx = dx - s.ds
        s.FX = E('XTK', 2) if s.nx > 0 else 0
        nn_ = lambda *z: nn.Parameter(torch.randn(*z))
        s.do = E('FDO', 0.1)
        F_ = int(E('FF', 2.0) * D)
        s.f = nn.Parameter(torch.randn(ENS, 1, dn, KP) * SV) if dn else None
        s.p = nn.Parameter(torch.randn(ENS, dn, 2 * KP + 1, D) / (2 * KP + 1) ** 0.5) if dn else None
        s.ps = nn.Parameter(torch.randn(ENS, 1, dn, D) * 0.1) if s.ds else None
        s.off = torch.tensor(np.r_[0, np.cumsum(cards)[:-1]].astype(np.int64)) if len(cards) else None
        s.e = nn.Parameter(torch.randn(ENS, int(sum(cards)), D) * 0.5) if len(cards) else None
        s.x = nn.Parameter(torch.randn(ENS, s.nx, s.FX * D) / max(s.nx, 1) ** 0.5) if s.nx > 0 else None
        T = 1 + dn + len(cards) + s.FX
        s.b = nn.Parameter(torch.randn(ENS, 1, T, D) * 0.2)
        s.T = T
        s.q = nn.ParameterList([nn.Parameter(torch.randn(ENS, D, 3 * D) / D**0.5) for _ in range(s.L)])
        s.qo = nn.ParameterList(
            [nn.Parameter(torch.randn(ENS, D, D) / D**0.5 / (2 * s.L) ** 0.5) for _ in range(s.L)]
        )
        s.m1 = nn.ParameterList([nn.Parameter(torch.randn(ENS, D, 2 * F_) / D**0.5) for _ in range(s.L)])
        s.m2 = nn.ParameterList(
            [nn.Parameter(torch.randn(ENS, F_, D) / F_**0.5 / (2 * s.L) ** 0.5) for _ in range(s.L)]
        )
        s.g = nn.ParameterList([nn.Parameter(torch.ones(ENS, 1, 1, D)) for _ in range(2 * s.L + 1)])
        s.o = nn.Parameter(torch.zeros(ENS, 2 * D, nc))
        s.ob = nn.Parameter(torch.zeros(ENS, 1, nc))

    def nrm(s, h, i):
        return h / (h.pow(2).mean(-1, keepdim=True) + 1e-6).sqrt() * s.g[i]

    def mul(s, h, w):
        e, b, t, d = h.shape
        return torch.bmm(h.reshape(e, b * t, d), w).reshape(e, b, t, -1)

    def forward(s, x, c, mx=None):
        e, B = x.shape[:2]
        ex = x[..., s.dn :]
        v = x[..., : s.dn]
        h = [torch.zeros(e, B, 1, s.D, device=x.device)]
        if s.dn:
            a = 2 * np.pi * v[..., None] * s.f
            q = torch.cat([torch.sin(a), torch.cos(a), v[..., None]], -1)
            q = torch.einsum('ebdk,edko->ebdo', q, s.p)
            q = q + ex[..., : s.ds, None] * s.ps if s.ds else q
            h.append(q)
        if s.e is not None:
            ix = c + s.off.to(c.device)
            h.append(torch.stack([s.e[i][ix[i]] for i in range(e)]))
        if s.x is not None:
            h.append(torch.bmm(ex[..., s.ds :], s.x).reshape(e, B, s.FX, s.D))
        h = torch.cat(h, 2) + s.b
        T = h.shape[2]
        dh = s.D // s.H
        for l in range(s.L):
            q, k, v = s.mul(s.nrm(h, 2 * l), s.q[l]).chunk(3, -1)
            r = lambda z: z.reshape(e * B, T, s.H, dh).permute(0, 2, 1, 3).reshape(e * B * s.H, T, dh)
            a = torch.bmm(r(q), r(k).transpose(1, 2)) / dh**0.5
            a = torch.softmax(a, -1)
            o = torch.bmm(a, r(v)).reshape(e * B, s.H, T, dh).permute(0, 2, 1, 3).reshape(e, B, T, s.D)
            h = h + TF.dropout(s.mul(o, s.qo[l]), s.do, s.training)
            u, g = s.mul(s.nrm(h, 2 * l + 1), s.m1[l]).chunk(2, -1)
            h = h + TF.dropout(s.mul(TF.silu(u) * g, s.m2[l]), s.do, s.training)
        h = s.nrm(h, 2 * s.L)
        h = torch.cat([h[:, :, 0], h[:, :, 1:].mean(2)], -1)
        return torch.bmm(h, s.o) + s.ob


AMP = os.environ.get('AMP') == '1' and DEV == 'cuda'
LS = E('LS', 0.0)
GS = (
    torch.amp.GradScaler('cuda', enabled=AMP)
    if DEV == 'cuda'
    else type(
        'G',
        (),
        dict(
            scale=lambda s, l: l,
            unscale_=lambda s, o: None,
            step=lambda s, o: o.step(),
            update=lambda s: None,
        ),
    )()
)
FIT_ID = None
MSK = os.environ.get('MSK') == '1'
PSR = E('PSR', 0.0)


def fgroups(y, F, nc):
    """group of every row = fits with the same generators (artificial donors apart), and the generators of every group"""
    u, fi = np.unique(F, return_inverse=True)
    fi = fi.ravel()
    P = np.zeros((len(u), nc + 1), int)
    P[fi, y] = 1
    P[:, nc] = u <= -6000
    s, g = np.unique(P, axis=0, return_inverse=True)
    return g.ravel()[fi], s


def mweights(y, F, nc):
    """inside a group every generator the same total weight; groups by their number of rows"""
    g, s = fgroups(y, F, nc)
    n = np.zeros((len(s), nc))
    np.add.at(n, (g, y), 1)
    sh = n.sum(1) / n.sum()
    ps = s[:, nc] == 1
    if PSR and ps.any() and (~ps).any():
        sh = np.where(ps, sh / sh[ps].sum() * PSR, sh / sh[~ps].sum() * (1 - PSR))
    if PSH:
        F = np.asarray(F)
        p = (F >= 200) & (F < 300) | (F >= 1401) & (F < 1600) | (F <= -4000) & (F > -6000)
        q = (
            np.where(p, PSH / max(p.mean(), 1e-9), (1 - PSH) / max((~p).mean(), 1e-9))
            if p.any() and (~p).any()
            else np.ones(len(y))
        )
        return (sh / np.maximum((s[:, :nc] > 0).sum(1), 1))[g] / n[g, y] * q
    return (sh / np.maximum((s[:, :nc] > 0).sum(1), 1))[g] / n[g, y]


def fit(N, C, y, w, XN, XC, nc, log=None, X=None, XX=None, G=None, XG=None):
    """X, XX: further plain inputs of the training and of the scored rows; G, XG: many further inputs in half precision (feature groups as normal scores, hyk.py), kept apart to save memory"""
    dn = N.shape[1]
    dx = 0
    if X is not None:
        m, s_ = X[:200000].mean(0), X[:200000].std(0) + 1e-3
        q = lambda a: ((a - m) / s_).clip(-5, 5).astype(np.float32)
        N, XN = np.hstack([N, q(X)]), np.hstack([XN, q(XX)])
        dx = X.shape[1]
    DG = G.shape[1] if G is not None else 0
    dx += DG
    torch.manual_seed(SEED)
    rs = np.random.RandomState(SEED)
    cards = [int(max(C[:, j].max(), XC[:, j].max())) + 1 for j in range(C.shape[1])]
    net = (FT if os.environ.get('ARCH') == 'ft' else FT2 if os.environ.get('ARCH') == 'ft2' else Net)(
        dn, cards, nc, dx
    ).to(DEV)
    op = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=WD)
    sch = torch.optim.lr_scheduler.OneCycleLR(op, LR, total_steps=STEPS, pct_start=0.08)
    TN, TC, TY = (
        torch.tensor(N).to(DEV),
        torch.tensor(C.astype(np.int64)).to(DEV),
        torch.tensor(y.astype(np.int64)).to(DEV),
    )
    TG = torch.tensor(G).to(DEV) if DG else None
    cw = np.cumsum(w / w.sum())
    GI = None
    t0 = time.time()
    BAG = float(os.environ.get('BAG', 0))
    cwb = None
    if BAG and FIT_ID is not None and len(FIT_ID) == len(y):
        u, fi = np.unique(FIT_ID, return_inverse=True)
        cwb = []
        for e in range(ENS):
            m = (np.random.RandomState(1000 * SEED + e).rand(len(u)) < BAG)[fi]
            v = w * m
            cwb.append(np.cumsum(v / v.sum()))
    if MSK and FIT_ID is not None and len(FIT_ID) == len(y):
        g_, s_ = fgroups(y, FIT_ID, nc)
        any_ = s_[:, :nc].any(0)
        GI = torch.tensor(g_.astype(np.int64)).to(DEV)
        GM = torch.tensor((s_[:, :nc] == 0) & any_[None]).to(DEV)
        print(
            '  groups of fits',
            len(s_),
            [
                (
                    ''.join(str(i + 1) for i in range(nc) if r[i]) + ('*' if r[nc] else ''),
                    int((g_ == k).sum()),
                )
                for k, r in enumerate(s_)
            ],
            flush=True,
        )
    for s in range(STEPS):
        if s % 200 == 0:
            ix = torch.tensor(
                np.searchsorted(cw, rs.rand(200 * ENS * BS)).clip(0, len(y) - 1).reshape(200, ENS, BS)
                if cwb is None
                else np.stack(
                    [
                        np.searchsorted(cwb[e], rs.rand(200 * BS)).clip(0, len(y) - 1).reshape(200, BS)
                        for e in range(ENS)
                    ],
                    1,
                )
            ).to(DEV)
        i = ix[s % 200]
        x = TN[i] if TG is None else torch.cat([TN[i], TG[i].float()], -1)
        x = torch.cat([x[..., :dn] + NOISE * torch.randn_like(x[..., :dn]), x[..., dn:]], -1) if NOISE else x
        mx = (
            (float(rs.beta(MIX or HMIX, MIX or HMIX)), torch.tensor(rs.permutation(BS)).to(DEV))
            if MIX or HMIX
            else None
        )
        with torch.autocast('cuda', torch.float16, enabled=AMP):
            l = net(x, TC[i], mx) if mx else net(x, TC[i])
        l = l.float() if GI is None else l.float().masked_fill(GM[GI[i]], -1e4)
        loss = TF.cross_entropy(l.float().reshape(-1, nc), TY[i].reshape(-1), label_smoothing=LS)
        loss = (
            loss
            if not mx
            else mx[0] * loss
            + (1 - mx[0])
            * TF.cross_entropy(l.float().reshape(-1, nc), TY[i][:, mx[1]].reshape(-1), label_smoothing=LS)
        )
        op.zero_grad()
        GS.scale(loss).backward()
        GS.unscale_(op)
        nn.utils.clip_grad_norm_(net.parameters(), 2.0)
        GS.step(op)
        GS.update()
        sch.step()
        if log and (s + 1) % log == 0:
            print('  step', s + 1, 'loss %.4f' % loss.item(), f'{time.time()-t0:.0f}s', flush=True)
    net.eval()
    o = []
    with torch.no_grad():
        for b in range(0, len(XN), 2000):
            x = (
                torch.tensor(
                    XN[b : b + 2000]
                    if not DG
                    else np.hstack([XN[b : b + 2000], XG[b : b + 2000].astype(np.float32)])
                )
                .to(DEV)[None]
                .expand(ENS, -1, -1)
            )
            c = torch.tensor(XC[b : b + 2000].astype(np.int64)).to(DEV)[None].expand(ENS, -1, -1)
            o.append(torch.log_softmax(net(x, c), -1).mean(0).cpu().numpy())
    L = np.concatenate(o)
    return L - np.logaddexp.reduce(L, 1)[:, None]


def held(z):
    if 'ev' in z.files:
        return list(z['ev'])
    f = z['fits']
    q = f[(f >= 1000)]
    a = [k for k in q if k in (1008, 1009, 1010, 1011, 1012)]
    return a


def extra(t):
    f = f'{D_}/{t}_e.npz'
    k = os.environ.get('XE', '')
    if not k or not os.path.exists(f):
        return None, None
    e = np.load(f)
    n = e['names'].astype(str)
    st = np.char.startswith(n, 'st_')
    q = st if k == 'st' else ~st if k == 'rel' else np.ones(len(n), bool)
    return (e['E'][:, q], e['TE'][:, q] if 'TE' in e.files else None) if q.any() else (None, None)


def rank_pairs(N, K, seed=0):
    """the K most dependent pairs of number columns (rank correlation on a part of the rows)"""
    from scipy.stats import rankdata

    i = np.random.RandomState(seed).permutation(len(N))[:20000]
    R = np.column_stack([rankdata(N[i, j]) for j in range(N.shape[1])])
    C = np.corrcoef(R.T)
    return sorted(
        [(abs(C[a, b]), a, b, 1.0 if C[a, b] > 0 else -1.0) for a in range(N.shape[1]) for b in range(a)],
        reverse=True,
    )[:K]


def rank_dif(N, S, sc=0.02):
    """rank differences of dependent columns, fine near zero, logarithmic far away"""
    from scipy.special import ndtr

    U = ndtr(N).astype(np.float32)
    return np.column_stack(
        [np.arcsinh(((U[:, a] - U[:, b]) if s > 0 else (U[:, a] + U[:, b] - 1)) / sc) for _, a, b, s in S]
    ).astype(np.float32)


def loadx(f):
    """arrays of a table; RNNX = further folders ('+' between them) with rows of the same layout (fits on artificial real rows): appended"""
    z = np.load(f'{D_}/{f}.npz', allow_pickle=True)
    z = {a: z[a] for a in z.files}
    n = len(z['y'])
    E_ = [
        np.load(f'{d}/{f}.npz', allow_pickle=True)
        for d in os.environ.get('RNNX', '').split('+')
        if d and os.path.exists(f'{d}/{f}.npz')
    ]
    if E_:
        for a in ('N', 'S', 'M', 'C', 'y', 'F'):
            if a in z:
                assert len(z[a]) == n and all(
                    a in e.files and e[a].shape[1:] == z[a].shape[1:] for e in E_
                ), (f, a)
                z[a] = np.concatenate([z[a]] + [e[a].astype(z[a].dtype) for e in E_])
    return z


def ref_arrays(t):
    z = loadx(t + '_f')
    k = os.environ.get('XE', '')
    use = [('S', 'TS')] * (k in ('1', 'st')) + [('M', 'TM')] * (k in ('1', 'rel') and 'M' in z)
    X = np.hstack([z[a] for a, _ in use]).astype(np.float32) if use else None
    z.pop('S', None)
    z.pop('M', None)
    if os.environ.get('KF'):
        k_ = np.load(f'{D_}/{t}_{os.environ["KF"]}.npz')
        KG = os.environ.get('KG') == '1'
        z['K'] = k_['K'] if KG else k_['K'].astype(np.float32)
        use = use if KG else use + [('K', 'TK')]
        X = X if KG else z['K'] if X is None else np.hstack([X, z['K']])
        if 'TK' in k_.files:
            z['TK'] = k_['TK'].astype(np.float16 if KG else np.float32)
        HAS = k_['has'] if 'has' in k_.files and not k_['has'].all() else None
    if os.environ.get('NALL') == '1':
        o = loadx(t)
        assert len(o['N']) == len(z['N']) and np.array_equal(o['y'], z['y'])
        z['N'] = o['N']
        z['TN'] = np.repeat(o['TN'][None], len(z['TN']), 0) if 'TN' in z else None
    DK = int(os.environ.get('DIFK', 0))
    S_ = rank_pairs(z['N'], DK) if DK and z['N'].shape[1] > 1 else []
    if S_:
        d_ = rank_dif(z['N'], S_)
        X = d_ if X is None else np.hstack([X, d_])
    if os.environ.get('KF') and HAS is not None:
        X = None if X is None else X[HAS]
        print('  rows without the further inputs left out', int((~HAS).sum()), flush=True)
        z.update({a: z[a][HAS] for a in ('N', 'C', 'y', 'F', 'K')})
    if os.environ.get('G7F') == '1':
        import g7f

        k_ = ~g7f.plain(z['y'], z['F'])
        X = None if X is None else X[k_]
        z.update({a: z[a][k_] for a in ('N', 'C', 'y', 'F') + (('K',) if 'K' in z else ())})
    if os.environ.get('DROPF'):
        k_ = ~np.isin(z['F'], [int(v) for v in os.environ['DROPF'].split(',')])
        X = None if X is None else X[k_]
        z.update({a: z[a][k_] for a in ('N', 'C', 'y', 'F') + (('K',) if 'K' in z else ())})
    if os.environ.get('DROPR'):
        k_ = np.ones(len(z['F']), bool)
        for r in os.environ['DROPR'].split(';'):
            c, lo, hi = r.split(':')
            k_ &= ~(
                np.isin(z['y'], [int(v) for v in c.split('+')])
                & (z['F'] >= int(lo))
                & (z['F'] <= int(hi))
                & ~np.isin(z['F'], z['ev'] if 'ev' in z else [])
            )
        X = None if X is None else X[k_]
        z.update({a: z[a][k_] for a in ('N', 'C', 'y', 'F') + (('K',) if 'K' in z else ())})
    if z.get('TN') is None:
        return z, X, None
    TN = z['TN']
    P = len(TN)
    XX = (
        [
            np.hstack(
                [z[b][p] if z[b].ndim == 3 else z[b] for _, b in use] + ([rank_dif(TN[p], S_)] if S_ else [])
            ).astype(np.float32)
            for p in range(P)
        ]
        if use or S_
        else None
    )
    return z, X, (TN, XX)


TAB_ = ''
PSH = E('PSH', 0.0)
WREAL = E('WREAL', 1.0)


def cweights(y, F, nc=9):
    w = cweights_(y, F, nc)
    if os.environ.get('G6W') and TAB_:
        import g6v

        w = w * g6v.weights(TAB_, y, F, os.environ['G6W'])
    return w if WREAL == 1 else w * np.where(np.asarray(y) == nc - 1, WREAL, 1.0)


def cweights_(y, F, nc=9):
    """every generator the same total weight; with PSH the fits with more donors get this share of it"""
    if MSK and F is not None:
        return mweights(y, np.asarray(F), nc)
    w = (1 / np.bincount(y, minlength=nc).clip(1))[y]
    if PSR and PSH and F is not None:
        F = np.asarray(F)
        k = np.where(
            F <= -6000,
            0,
            np.where((F >= 200) & (F < 300) | (F >= 1401) & (F < 1600) | (F <= -4000) & (F > -6000), 1, 2),
        )
        n = np.zeros((3, nc))
        np.add.at(n, (k, y), 1)
        sh = np.array([PSR, (1 - PSR) * PSH, (1 - PSR) * (1 - PSH)])[:, None] * (n > 0)
        sh = sh / sh.sum(0).clip(1e-9)
        return (sh / n.clip(1))[k, y]
    if PSR and F is not None:
        F = np.asarray(F)
        p = F <= -6000
        a, b = np.bincount(y[p], minlength=nc), np.bincount(y[~p], minlength=nc)
        return np.where(
            p, np.where(b > 0, PSR, 1.0)[y] / a.clip(1)[y], np.where(a > 0, 1 - PSR, 1.0)[y] / b.clip(1)[y]
        )
    if not PSH or F is None:
        return w
    F = np.asarray(F)
    p = (F >= 200) & (F < 300) | (F >= 1401) & (F < 1600) | (F <= -4000) & (F > -6000)
    a, b = np.bincount(y[p], minlength=nc), np.bincount(y[~p], minlength=nc)
    return np.where(
        p, np.where(b > 0, PSH, 1.0)[y] / a.clip(1)[y], np.where(a > 0, 1 - PSH, 1.0)[y] / b.clip(1)[y]
    )


if __name__ == '__main__':
    RO = os.environ.get('ROUT', 'out/rawnn')
    os.makedirs(RO, exist_ok=True)
    if os.environ.get('REF') == '1':
        for t in sys.argv[2].split(','):
            if sys.argv[1] == 'run' and os.path.exists(f'{RO}/{t}.pkl'):
                continue
            TAB_ = t
            t0 = time.time()
            z, X, T_ = ref_arrays(t)
            N, C, y, F = z['N'], z['C'], z['y'].astype(int) - 1, z['F']
            if os.environ.get('ONLY'):
                k_ = np.isin(y, [int(v) - 1 for v in os.environ['ONLY'].split('+')])
                N, C, y, F = N[k_], C[k_], y[k_], F[k_]
                X = None if X is None else X[k_]
            if sys.argv[1] == 'check':
                h = np.isin(F, z['ev'])
                w = cweights(y[~h], F[~h])
                FIT_ID = F[~h]
                KG = os.environ.get('KG') == '1' and 'K' in z
                L = fit(
                    N[~h],
                    C[~h],
                    y[~h],
                    w,
                    N[h],
                    C[h],
                    9,
                    log=max(STEPS // 4, 1),
                    X=None if X is None else X[~h],
                    XX=None if X is None else X[h],
                    G=z['K'][~h] if KG else None,
                    XG=z['K'][h] if KG else None,
                )
                np.savez(f'out/rawnn_ho_{t}{os.environ.get("TG","")}.npz', L=L, y=y[h])
                print(t, os.environ.get('TG', ''), 'done', f'{time.time()-t0:.0f}s', flush=True)
                continue
            import pandas as pd

            TN, XX = T_
            P, m, d = TN.shape
            w = cweights(y, F)
            FIT_ID = F
            KG = os.environ.get('KG') == '1' and 'K' in z
            L = (
                fit(
                    N,
                    C,
                    y,
                    w,
                    TN.reshape(P * m, d),
                    np.tile(z['TC'], (P, 1)),
                    9,
                    X=X,
                    XX=None if X is None else np.vstack(XX),
                    G=z['K'] if KG else None,
                    XG=z['TK'].reshape(P * m, -1) if KG else None,
                )
                .reshape(P, m, 9)
                .mean(0)
            )
            L = L - np.logaddexp.reduce(L, 1)[:, None]
            pd.to_pickle(
                dict(rid=z['rid'], nT=int(z['nT']), lab=z['lab'].astype(str), L=L.astype(np.float32)),
                f'{RO}/{t}.pkl',
            )
            print(t, 'rows', len(y), 'honest reference, passes', P, f'{time.time()-t0:.0f}s', flush=True)
        sys.exit()
    for t in sys.argv[2].split(','):
        z = np.load(f'{D_}/{t}.npz', allow_pickle=True)
        rid_ = z['rid'] if 'rid' in z.files else None
        N, C, y, F = z['N'], z['C'], z['y'].astype(int) - 1, z['F']
        t0 = time.time()
        if sys.argv[1] == 'check':
            h = np.isin(F, held(z))
            w = (1 / np.bincount(y[~h], minlength=9).clip(1))[y[~h]]
            E_, _ = extra(t)
            L = fit(
                N[~h],
                C[~h],
                y[~h],
                w,
                N[h],
                C[h],
                9,
                log=max(STEPS // 4, 1),
                X=None if E_ is None else E_[~h],
                XX=None if E_ is None else E_[h],
            )
            np.savez(f'out/rawnn_ho_{t}{os.environ.get("TG","")}.npz', L=L, y=y[h])
            from sklearn.metrics import roc_auc_score as auc

            W = (1 / np.bincount(y[h], minlength=9).clip(1))[y[h]]
            print(
                t,
                'numbers',
                N.shape[1],
                'categories',
                C.shape[1],
                'train rows',
                int((~h).sum()),
                'one against the rest',
                [
                    (
                        round(
                            auc(
                                y[h] == g,
                                L[:, g] - np.logaddexp.reduce(np.delete(L, g, 1), 1),
                                sample_weight=W,
                            ),
                            4,
                        )
                        if (y[h] == g).any()
                        else None
                    )
                    for g in range(9)
                ],
                f'{time.time()-t0:.0f}s',
                flush=True,
            )
        else:
            if os.path.exists(f'out/rawnn/{t}.pkl'):
                continue
            import pandas as pd

            w = (1 / np.bincount(y, minlength=9).clip(1))[y]
            E_, T_ = extra(t)
            L = fit(N, C, y, w, z['TN'], z['TC'], 9, X=E_, XX=T_)
            pd.to_pickle(
                dict(rid=z['rid'], nT=int(z['nT']), lab=z['lab'].astype(str), L=L.astype(np.float32)),
                f'out/rawnn/{t}.pkl',
            )
            print(t, 'rows', len(y), f'{time.time()-t0:.0f}s', flush=True)
