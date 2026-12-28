"""Neural network ensemble on the engineered features, one per table (same rows, classes and weights as fit.py).
python mlpf.py cv  TAG K0 K1 GROUPS TABLES     -> cv/{TAG}_{t}.pkl  (train on split K0, score the copies of split K1, held-out real and labelled rows; same row order as cvcopy.py)
python mlpf.py fit TAG KS    GROUPS TABLES     -> z/{TAG}_{t}.pkl   (like fit.py)
env: DEV (mps/cpu), ENS members, EP epochs, HID, DRP, INP input dropout, LRN, WDC, LSM"""

import sys, math
from fit import *
import torch, torch.nn.functional as TF

E_ = lambda k, d: type(d)(os.environ.get(k, d))
DEV, ENS, EP, HID, DRP, INP, LRN, WDC, LSM, BS = (
    E_('DEV', 'mps'),
    E_('ENS', 8),
    E_('EP', 16),
    E_('HID', 256),
    E_('DRP', 0.3),
    E_('INP', 0.15),
    E_('LRN', 2e-3),
    E_('WDC', 0.03),
    E_('LSM', 0.03),
    E_('BS', 256),
)
RAWN = int(os.environ.get('RAWN', 0))
PLE = os.environ.get('PLE', '')
FBAG = float(os.environ.get('FBAG', 1))
ANCH = None
NOFLAG = None


class Scale:
    """per feature: rank-gauss on the training rows (weighted classes ignored), missing values to 0 plus an indicator where they occur; features without variation are dropped"""

    def __init__(s, X, nq=400, seed=0):
        rs = np.random.RandomState(seed)
        q = rs.choice(len(X), min(len(X), 12000), replace=False)
        S = X[q]
        s.miss = np.isnan(S).mean(0)
        s.q = []
        s.keep = []
        g = np.linspace(0, 1, nq)
        for j in range(X.shape[1] - RAWN):
            v = S[:, j]
            v = np.sort(v[np.isfinite(v)])
            if len(v) < 50 or v[0] == v[-1]:
                continue
            if ANCH is not None and ANCH[j]:
                s.keep.append(j)
                s.q.append(None)
                continue
            u = np.quantile(v, g)
            a = (np.searchsorted(v, u, 'left') + np.searchsorted(v, u, 'right')) / 2 / len(v)
            u, i = np.unique(u, return_index=True)
            a = (np.searchsorted(v, u, 'left') + np.searchsorted(v, u, 'right')) / 2 / len(v)
            s.keep.append(j)
            s.q.append((u, norm.ppf(a.clip(0.0015, 0.9985))))
        s.ind = [j for j in s.keep if 0.002 < s.miss[j] < 0.998 and not (NOFLAG is not None and NOFLAG[j])]

    def __call__(s, X):
        O = np.zeros((len(X), len(s.keep) + len(s.ind)), np.float32)
        for i, (j, q_) in enumerate(zip(s.keep, s.q)):
            v = X[:, j]
            O[:, i] = np.where(np.isfinite(v), v if q_ is None else np.interp(v, *q_), 0)
        for i, j in enumerate(s.ind):
            O[:, len(s.keep) + i] = ~np.isfinite(X[:, j])
        return np.hstack([O, X[:, X.shape[1] - RAWN :].astype(np.float32)]) if RAWN else O


from scipy.stats import norm


class Net(torch.nn.Module):
    """ENS independent networks trained side by side"""

    def __init__(s, d, h, c, e):
        super().__init__()
        s.register_buffer('ed', torch.tensor([float(v) for v in PLE.split(':')]) if PLE else torch.zeros(0))
        m = len(s.ed) - 1 if PLE else 1
        s.register_buffer('fm', (torch.rand(e, 1, d) < FBAG).float() if FBAG < 1 else torch.ones(1, 1, 1))
        _ = s.fm[..., d - RAWN :].fill_(1.0) if RAWN and FBAG < 1 else 0
        d0, d = d, d * m
        W = lambda a, b, g: torch.nn.Parameter(torch.randn(e, a, b) * g / math.sqrt(a))
        B = lambda b: torch.nn.Parameter(torch.zeros(e, 1, b))
        s.sc = torch.nn.Parameter(torch.ones(e, 1, d0))
        s.W1, s.b1, s.W2, s.b2, s.W3, s.b3 = W(d, h, 1.0), B(h), W(h, h, 1.4), B(h), W(h, c, 0.1), B(c)
        s.WL = W(d0, c, 0.01)

    def forward(s, x):
        x = x * s.fm
        if PLE:
            r = ((x[..., None] - s.ed[:-1]) / (s.ed[1:] - s.ed[:-1])).clamp(0, 1) - 0.5
            r = r * s.sc[..., None] * 1.5
            if s.training:
                k = (torch.rand_like(x) > INP).float() / (1 - INP)
                r = r * k[..., None]
                x = x * k
            z = r.flatten(-2)
        else:
            x = x * s.sc
            if s.training:
                x = TF.dropout(x, INP)
            z = x
        h = TF.silu(torch.baddbmm(s.b1, z, s.W1))
        h = TF.dropout(h, DRP, s.training)
        h = TF.silu(torch.baddbmm(s.b2, h, s.W2))
        h = TF.dropout(h, DRP, s.training)
        return torch.baddbmm(s.b3, h, s.W3) + torch.bmm(x, s.WL)


class Muon:
    """Muon for the hidden weight matrices of all members (momentum .95 with Nesterov, orthogonalised by five Newton-Schulz steps, scaled with sqrt(rows/columns) when > 1, decoupled weight decay), AdamW for everything else"""

    def __init__(s, ps, wd=0.0, mu=0.95, steps=5):
        s.ps = list(ps)
        s.mu, s.wd, s.k = mu, wd, steps
        s.b = [torch.zeros_like(p) for p in s.ps]

    @torch.no_grad()
    def step(s, lr):
        for p, b in zip(s.ps, s.b):
            g = p.grad
            b.mul_(s.mu).add_(g)
            u = g + s.mu * b
            t = u.shape[-2] > u.shape[-1]
            X = u.transpose(-1, -2) if t else u
            X = X / (X.flatten(-2).norm(dim=-1)[..., None, None] + 1e-9)
            for _ in range(s.k):
                A = torch.bmm(X, X.transpose(-1, -2))
                B = -4.7750 * A + 2.0315 * torch.bmm(A, A)
                X = 3.4445 * X + torch.bmm(B, X)
            X = X.transpose(-1, -2) if t else X
            p.mul_(1 - lr * s.wd).add_(X, alpha=-lr * max(1, p.shape[-2] / p.shape[-1]) ** 0.5)


PU = float(os.environ.get('PU', 0))


def pu_rows(t, X, names, src, y, w, cl):
    """unlabelled test rows as 'real', the synthetic contamination subtracted: returns weights, weights of the log p(real) term, test rows. Unbiased for the risk of the class 'real'"""
    c = pd.read_pickle('out/compo.pkl')[t]['p']
    U = X[src == 'test']
    wr = w[y == 0].sum()
    ex = np.zeros(len(y), np.float32)
    for g in range(1, 10):
        m = np.isin(y, [i for i, k in enumerate(cl) if k[:2] == f'G{g}' or k[2:4] == f'G{g}'])
        if m.any():
            ex[m] = -PU * wr * c[g] / c[0] * w[m] / w[m].sum()
    w = w.copy()
    w[y == 0] *= 1 - PU
    return (
        np.concatenate([w, np.zeros(len(U))]),
        np.concatenate([ex, np.full(len(U), PU * wr / c[0] / len(U))]).astype(np.float32),
        U,
    )


def train_predict(M, y, w, Xs, nc, seed=0, ex=None, fold=None, fx=None, nf=4, mixt=None):
    """returns the mean probability over the members for every matrix in Xs.  fold: training rows with a number f >= 0 are not seen by the members m with m % nf == f; fx: the same numbers for the rows of Xs, which are then scored by those members only.
    mixt=(pi,V,VU): rows with y = -1 are draws from the known mixture sum_c pi_c p_c (total weight VU, classes have total weights V): exact likelihood of the pooled sample, p_c(x) ~ exp(l_c)/V_c
    """
    seed = seed + int(os.environ.get("SEED0", 0))
    torch.manual_seed(seed)
    sc = Scale(M, seed=seed)
    T = torch.tensor(sc(M), device=DEV)
    Y = torch.tensor(y, device=DEV)
    Wt = torch.tensor(w.astype(np.float32), device=DEV)
    Ex = torch.tensor(ex, device=DEV) if ex is not None else None
    n = len(y)
    Fo = torch.tensor(fold, device=DEV) if fold is not None else None
    me = torch.arange(ENS, device=DEV)[:, None] % nf
    if mixt is not None:
        a_ = np.asarray(mixt[2] * mixt[0] / mixt[1])
        LA, LB = [torch.tensor(np.log(v).astype(np.float32), device=DEV) for v in (1 + a_, a_.clip(1e-9))]
    net = Net(T.shape[1], HID, nc, ENS).to(DEV)
    dec = [p for k, p in net.named_parameters() if k[0] == 'W']
    o = torch.optim.AdamW(
        [
            dict(params=dec, weight_decay=WDC),
            dict(params=[p for k, p in net.named_parameters() if k[0] != 'W'], weight_decay=0.0),
        ],
        lr=LRN,
        betas=(0.9, 0.98),
    )
    MLR = float(os.environ.get('MLR', 0))
    mo = None
    if MLR > 0:
        hid = [net.W1, net.W2]
        mo = Muon(hid, float(os.environ.get('MWD', 0.1)), steps=int(os.environ.get('NSS', 5)))
        o = torch.optim.AdamW(
            [
                dict(params=[net.W3, net.WL], weight_decay=WDC),
                dict(params=[p for k, p in net.named_parameters() if k[0] != 'W'], weight_decay=0.0),
            ],
            lr=LRN,
            betas=(0.9, 0.98),
        )
    st = max(n // BS, 1)
    tot = EP * st
    g = 0
    net.train()
    for ep in range(EP):
        ix = torch.stack([torch.randperm(n) for _ in range(ENS)]).to(DEV)
        for b in range(st):
            r = g / tot
            lr = LRN * min(1, g / (0.05 * tot) + 0.02) * (0.5 + 0.5 * math.cos(math.pi * r))
            g += 1
            for q in o.param_groups:
                q['lr'] = lr
            i = ix[:, b * BS : (b + 1) * BS]
            l = net(T[i])
            if mixt is not None:
                D_ = torch.logsumexp(l + LA, -1)
                yi = Y[i]
                ce = torch.where(
                    yi >= 0,
                    D_ - (1 - LSM) * l.gather(-1, yi.clamp(min=0)[..., None])[..., 0] - LSM * l.mean(-1),
                    D_ - torch.logsumexp(l + LB, -1),
                )
                L = (ce * (Wt[i] if Fo is None else Wt[i] * (Fo[i] != me))).mean() * ENS
            else:
                L = (
                    TF.cross_entropy(
                        l.reshape(-1, nc), Y[i].reshape(-1), reduction='none', label_smoothing=LSM
                    )
                    * (Wt[i] if Fo is None else Wt[i] * (Fo[i] != me)).reshape(-1)
                ).mean() * ENS
            L = (
                L
                if Ex is None
                else L - (torch.log_softmax(l, -1)[..., 0].clamp(min=-6.0) * Ex[i]).mean() * ENS
            )
            net.zero_grad(set_to_none=True)
            L.backward()
            o.step()
            if mo is not None:
                mo.step(lr / LRN * MLR)
    net.eval()
    out = []
    with torch.no_grad():
        for X in Xs:
            Z = torch.tensor(sc(X), device=DEV)
            P = [
                torch.log_softmax(net(Z[a : a + 4096][None].expand(ENS, -1, -1)), -1)
                .mean(0)
                .softmax(-1)
                .cpu()
                .numpy()
                for a in range(0, len(Z), 4096)
            ]
            P = np.concatenate(P)
            if fx is not None and (fx[len(out)] >= 0).any():
                q = np.where(fx[len(out)] >= 0)[0]
                l = (
                    torch.log_softmax(net(Z[torch.tensor(q, device=DEV)][None].expand(ENS, -1, -1)), -1)
                    .cpu()
                    .numpy()
                )
                f = fx[len(out)][q]
                m = np.arange(ENS)[:, None] % nf == f
                P[q] = torch.tensor((l * m[..., None]).sum(0) / m.sum(0)[:, None]).softmax(-1).numpy()
            out.append(P)
    return out


def weights(src, bl):
    y = np.array([CL.index(cl_of(a, b)) for a, b in zip(src, bl)])
    n = np.bincount(y, minlength=len(CL))
    w = 1 / n.clip(1)[y]
    w[y == CL.index('G6b')] *= min(1, n[CL.index('G6b')] / max(n[CL.index('G6')], 1))
    if os.environ.get('SW'):
        pf = pd.read_pickle(os.environ['SW'])
        e = float(os.environ.get('SWE', 1))
        src = np.asarray(src).astype(str)
        for g in ('G1', 'G3', 'G4', 'G7', 'G8'):
            c = y == CL.index(g)
            tot = w[c].sum()
            f = np.zeros(len(y))
            for a in np.unique(src[c]):
                m = c & (src == a)
                f[m] = max(pf.get(a, 0.02), 0.02) ** e / m.sum()
            w[c] = f[c] / f[c].sum() * tot
    return y, w / w.mean()


def sub(src):
    """learning curves: FRS / FRR = share of the synthetic / real training rows that is kept"""
    r = np.random.RandomState(5).rand(len(src))
    fs, fr = float(os.environ.get('FRS', 1)), float(os.environ.get('FRR', 1))
    real = np.isin(src, ['A', 'R'])
    return np.where(real, r < fr, r < fs)


def align(X, nz, names):
    return (
        X
        if nz == names
        else np.column_stack(
            [X[:, nz.index(c)] if c in nz else np.full(len(X), np.nan, np.float32) for c in names]
        )
    )


if __name__ == '__main__':
    if sys.argv[1] == 'cv':
        tag, k0, k1, groups, T = (
            sys.argv[2],
            int(sys.argv[3]),
            int(sys.argv[4]),
            sys.argv[5].split(','),
            sys.argv[6].split(','),
        )
        for t in T:
            out = f'cv/{tag}_{t}.pkl'
            if os.path.exists(out):
                continue
            t0 = time.time()
            X, names, src, bl = block(t, k0, groups)
            tn = ~np.isin(src, ['test', 'L', 'H']) & ~np.array(
                [any(a.startswith(d) for d in DROP) for a in src]
            )
            tn &= sub(src)
            y, w = weights(src[tn], bl[tn])
            nc = len(CL)
            cls = CL
            if os.environ.get('SRC') == '1':
                lab = np.array(
                    [
                        'real' if a in ('A', 'R') else a + ('#b' if b and a != 'o_G6_bl' else '')
                        for a, b in zip(src[tn], bl[tn])
                    ]
                )
                n_ = pd.Series(lab).value_counts()
                lab = np.where(pd.Series(lab).map(n_).values < 30, [a.split('#')[0] for a in lab], lab)
                cls = ['real'] + sorted(set(lab) - {'real'})
                y = np.array([cls.index(a) for a in lab])
                n_ = np.bincount(y)
                w = (1 / n_)[y]
                w /= w.mean()
                nc = len(cls)
            Z, nz, sz, _ = block(t, k1, groups)
            Z = align(Z, nz, names)
            q = (
                ~np.char.startswith(sz.astype(str), 'o_')
                & ((sz != 'A') | (os.environ.get('CVA') == '1'))
                & ((sz != 'test') | (os.environ.get('CVT') == '1'))
                & (sz != 'R')
            )
            t1 = time.time()
            ex = None
            Mx = X[tn]
            if PU > 0:
                w, ex, U = pu_rows(t, X, names, src, y, w, cls)
                Mx = np.concatenate([Mx, U])
                y = np.concatenate([y, np.zeros(len(U), int)])
            P = train_predict(Mx, y, w, [Z[q]], nc, ex=ex)[0]
            pd.to_pickle(dict(src=sz[q], P=P.astype(np.float32), cls=cls, blown=_[q]), out)
            print(t, tag, X[tn].shape, 'load %.0fs train %.0fs' % (t1 - t0, time.time() - t1), flush=True)
    else:
        tag, ks, groups, T = (
            sys.argv[2],
            [x if x[0] == 'f' else int(x) for x in sys.argv[3].split(',')],
            sys.argv[4].split(','),
            sys.argv[5].split(','),
        )
        hs = [k for k in ks if not isinstance(k, str)]
        for t in T:
            out = f'z/{tag}_{t}.pkl'
            if os.path.exists(out):
                continue
            t0 = time.time()
            tr, te, *_ = load(t)
            H = halves(t, hs[0] if hs else 0)[2]
            L = tr[tr.label != 'real'].reset_index(drop=True)
            M, S, B, PX, N0 = [], [], [], [], None
            for k in ks:
                X, names, src, bl = block(t, k, groups)
                N0 = N0 or names
                X = align(X, names, N0)
                PX += (
                    []
                    if str(k) in os.environ.get('NOPRED', '').split(',')
                    else [[X[src == a] for a in ('test', 'H', 'L')]]
                )
                tn = ~np.isin(src, ['test', 'L', 'H']) & ~np.array(
                    [any(a.startswith(d) for d in DROP) for a in src]
                )
                M.append(X[tn])
                S.append(src[tn])
                B.append(bl[tn])
            M = np.concatenate(M)
            y, w = weights(np.concatenate(S), np.concatenate(B))
            t1 = time.time()
            P = train_predict(M, y, w, [np.concatenate(x) for x in PX], len(CL))
            C3 = [np.split(p, np.cumsum([len(v) for v in x])[:2]) for p, x in zip(P, PX)]
            P = np.concatenate(
                [
                    np.mean([c[0] for c in C3], 0),
                    (
                        np.mean([c[1] for c in C3 if len(c[1]) == len(H)], 0)
                        if any(len(c[1]) == len(H) for c in C3)
                        else np.full((len(H), len(CL)), np.nan)
                    ),
                    np.mean([c[2] for c in C3], 0),
                ]
            )
            I = pd.concat(
                [
                    te[['row_id']].assign(part='test', label='test'),
                    H[['row_id']].assign(part='H', label='real'),
                    L[['row_id', 'label']].assign(part='L'),
                ],
                ignore_index=True,
            )[['row_id', 'part', 'label']]
            I.insert(0, 'table', t)
            pd.concat([I, pd.DataFrame(P, columns=['zp_' + c for c in CL])], axis=1).to_pickle(out + '.tmp')
            os.replace(out + '.tmp', out)
            print(t, tag, M.shape, 'load %.0fs train %.0fs' % (t1 - t0, time.time() - t1), flush=True)
