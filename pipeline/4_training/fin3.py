"""(made by mkfin3.py) Final networks per table: one run, two learning-rate cycles. After cycle 1 (few steps) and after cycle 2 the evaluation and scoring rows are predicted -> cv/{TAG}a{i}_{t}.pkl and cv/{TAG}b{i}_{t}.pkl (i = evaluation group), network states -> nets/{TAG}_{t}.pt
python fin.py TAG "q:f50,f51;k-cde:f32" "q:2,3|x:f80,f81" GROUPS TABLES        (specs as in rx.py)
env S1,S2 steps of the cycles (S2=0: one cycle), L1,L2 learning rates, BS batch size, ENS networks, NF folds, HELDS folders whose held-out likely-real test rows are extra real examples (HPR file with a newer P(real), HCUT smallest value: rows that look synthetic by now are dropped), REALW, LIMA, HID, DRP, INP, WDC, LSM, FBAG as in mlpf.py, EMA decay (0 = off).
p(real) of a test row comes only from the networks that were not trained on it; the generators' shares come from all networks"""

import sys
from rx import *
import mlpf

SPILL = os.environ.get('SPILL', 'big/spill')
PMAX = int(os.environ.get('PMAX', 30))


class Rows:
    """float32 rows appended to a file; afterwards a read-only array"""

    def __init__(s):
        os.makedirs(SPILL, exist_ok=True)
        s.f = f'{SPILL}/{os.getpid()}.f32'
        s.h = open(s.f, 'wb')
        s.n = 0
        s.d = None

    def put(s, X):
        X = np.ascontiguousarray(X, dtype=np.float32)
        assert s.d in (None, X.shape[1])
        s.d = X.shape[1]
        s.h.write(X.data)
        s.n += len(X)
        return np.empty((len(X), 0))

    def open(s):
        s.h.close()
        M = np.memmap(s.f, np.float32, 'r', shape=(s.n, s.d))
        os.unlink(s.f)
        return M


def to_gpu(sc, M, step=40000):
    """scaled half-precision matrix on the device, filled piece by piece"""
    T = None
    for a in range(0, len(M), step):
        z = torch.tensor(sc(np.array(M[a : a + step])).astype(np.float16))
        if T is None:
            T = torch.empty((len(M), z.shape[1]), dtype=torch.float16, device=DEV)
        T[a : a + len(z)] = z.to(DEV)
        del z
    return T


S1, S2, L1, L2, RW, EMA = (
    int(os.environ.get('S1', 4000)),
    int(os.environ.get('S2', 5000)),
    float(os.environ.get('L1', 2e-3)),
    float(os.environ.get('L2', 1.5e-3)),
    float(os.environ.get('REALW', 1)),
    float(os.environ.get('EMA', 0)),
)
ALLP = os.environ.get('ALLP') == '1'


def has_(t, k, sf, G):
    """all feature files of a split exist (only the group sib is allowed to be missing: tables without relatives)"""
    return os.path.exists(f'fx_{sf}/{t}_{key(k)}.npz') and all(
        g == 'base' or os.path.exists(f'{g}_{sf}/{t}_{key(k)}_a.pkl') for g in G
    )


G9M = os.environ.get('G9M', '1') == '1'


def mce(l, y, ab):
    """cross entropy with label smoothing in which the classes ab (rows x classes, True = absent from the fit) do not exist"""
    lp = torch.log_softmax(l - 1e4 * ab, -1)
    return -(1 - LSM) * lp.gather(-1, y[..., None])[..., 0] - LSM * (lp * (~ab)).sum(-1) / (~ab).sum(-1)


def absent(src, bl):
    """class numbers without any row in this fit (both kinds of G6 count as one)"""
    c = {cl_of(a, b) for a, b in zip(src, bl)}
    c |= {'G6', 'G6b'} if c & {'G6', 'G6b'} else set()
    return tuple(i for i, x in enumerate(CL) if x not in c)


def train_c(M, y, w, fo, Xs, fx, nc, nf, seed=0, na=None):
    """returns for every cycle the list of probability matrices of Xs"""
    seed = seed + int(os.environ.get('SEED0', 0))
    M = M.pop() if isinstance(M, list) else M
    torch.manual_seed(seed)
    sc = Scale(M, seed=seed)
    T = to_gpu(sc, M)
    del M
    __import__('gc').collect()
    Y = torch.tensor(y, device=DEV)
    Wt = torch.tensor(w.astype(np.float32), device=DEV)
    n = len(y)
    Fo = torch.tensor(fo, device=DEV) if (fo >= 0).any() else None
    me = torch.arange(ENS, device=DEV)[:, None] % nf
    Na = (torch.tensor(na[0], device=DEV), torch.tensor(na[1], device=DEV)) if na is not None else None
    net = Net(T.shape[1], HID, nc, ENS).to(DEV)
    ZX = [torch.tensor(sc(X)) for X in Xs]
    pm = None
    pos = 0
    res = []
    states = []

    def draw():
        nonlocal pm, pos
        if pm is None or pos + BS > n:
            pm = torch.stack([torch.randperm(n) for _ in range(ENS)]).to(DEV)
            pos = 0
        r = pm[:, pos : pos + BS]
        pos += BS
        return r

    def score(nt):
        nt.eval()
        out = []
        with torch.no_grad():
            for Z, f in zip(ZX, fx):
                l = np.concatenate(
                    [
                        torch.log_softmax(nt(Z[a : a + 4096].to(DEV)[None].expand(ENS, -1, -1)), -1)
                        .cpu()
                        .numpy()
                        for a in range(0, len(Z), 4096)
                    ],
                    1,
                )
                P = np.exp(l.mean(0))
                P /= P.sum(1, keepdims=True)
                if (f >= 0).any():
                    m = (f[None] < 0) | (np.arange(ENS)[:, None] % nf == f[None])
                    q = np.exp((l * m[..., None]).sum(0) / m.sum(0)[:, None])
                    q /= q.sum(1, keepdims=True)
                    P = np.column_stack(
                        [q[:, 0], (1 - q[:, 0])[:, None] * P[:, 1:] / P[:, 1:].sum(1, keepdims=True)]
                    )
                out.append(P.astype(np.float32))
        nt.train()
        return out

    ema = {k: v.detach().clone() for k, v in net.named_parameters()} if EMA > 0 else None
    for steps, lr0 in ((S1, L1), (S2, L2)):
        if not steps:
            continue
        dec = [p for k, p in net.named_parameters() if k[0] == 'W']
        o = torch.optim.AdamW(
            [
                dict(params=dec, weight_decay=WDC),
                dict(params=[p for k, p in net.named_parameters() if k[0] != 'W'], weight_decay=0.0),
            ],
            lr=lr0,
            betas=(0.9, 0.98),
        )
        net.train()
        for g in range(steps):
            lr = lr0 * min(1, g / (0.05 * steps) + 0.02) * (0.5 + 0.5 * math.cos(math.pi * g / steps))
            for q in o.param_groups:
                q['lr'] = lr
            i = draw()
            l = net(T[i].float())
            L = (
                (
                    TF.cross_entropy(
                        l.reshape(-1, nc), Y[i].reshape(-1), reduction='none', label_smoothing=LSM
                    )
                    if Na is None
                    else mce(l, Y[i], Na[1][Na[0][i]]).reshape(-1)
                )
                * (Wt[i] if Fo is None else Wt[i] * (Fo[i] != me)).reshape(-1)
            ).mean() * ENS
            net.zero_grad(set_to_none=True)
            L.backward()
            o.step()
            if ema is not None and g % 4 == 3:
                with torch.no_grad():
                    torch._foreach_lerp_(
                        list(ema.values()), [p.detach() for p in net.parameters()], 1 - EMA**4
                    )
        if ema is not None:
            keep = {k: v.detach().clone() for k, v in net.named_parameters()}
            with torch.no_grad():
                for k, p in net.named_parameters():
                    p.copy_(ema[k])
            res.append(score(net))
            with torch.no_grad():
                for k, p in net.named_parameters():
                    p.copy_(keep[k])
        else:
            res.append(score(net))
        states.append({k: v.detach().cpu().half() for k, v in net.state_dict().items()})
    return res, dict(states=states, sc=sc, dim=(T.shape[1], HID, nc, ENS), nf=nf)


def okcols(t, TR, EV, G):
    """columns whose values were computed for the test rows in every split (training, evaluation): these can be put on the scale of the test rows"""
    ok = None
    N0 = None
    for part, L_ in (('tr', TR), ('ev', EV)):
        for sf, k in L_:
            f_, g_, ms = part_(sf, G)
            if part == 'tr' and not has_(t, k, f_, g_):
                continue
            X, names, src, bl = xblk(t, key(k), g_, f_)
            N0 = N0 or names
            X = align(X, names, N0)
            c = np.isfinite(X[np.asarray(src).astype(str) == 'test']).sum(0) >= 30
            if ms:
                g = np.isfinite(X).any(0)
                c = c | ~g
            ok = c if ok is None else ok & c
    return ok


def scored(X, src):
    """were all feature groups computed for the test rows of this split (cde_k has none for them)?"""
    a = np.isfinite(X[src == 'A']).sum(0) >= 30
    b = np.isfinite(X[src == 'test']).sum(0) >= 1
    return int((a & ~b).sum()) <= 2


CUT = float(os.environ.get('CUT', 0.05))


def unprint(t, M, S_, sp, of, OK):
    """inputs that give the split of a REAL row away (more than CUT of their variance between the complete splits) are blanked in place; missing flags that do so are not made"""
    q = np.where((S_ == 'A') & (of == ''))[0]
    u, g = np.unique(sp[q], return_inverse=True)
    n = np.bincount(g)
    bad = np.zeros(M.shape[1], bool)
    nf = np.zeros(M.shape[1], bool)
    from scipy.stats import rankdata, norm as _n

    def bet(v):
        m = np.bincount(g, v) / n
        return (n * (m - v.mean()) ** 2).sum() / n.sum() / (v.var() + 1e-9) if v.var() > 1e-6 else 0.0

    for j in range(M.shape[1]):
        v = M[q, j].astype(float)
        f = np.isfinite(v)
        nf[j] = bet((~f).astype(float)) > CUT
        if f.sum() < 50:
            continue
        if not OK[j]:
            v[f] = _n.ppf((rankdata(v[f]) - 0.5) / f.sum())
        v[~f] = 0
        bad[j] = bet(v) > CUT
    M[:, bad] = np.nan
    mlpf.ANCH = OK
    mlpf.NOFLAG = nf
    print(
        t,
        'scale of the test rows for',
        int(OK.sum()),
        'of',
        len(OK),
        'columns; blanked',
        int(bad.sum()),
        'values and',
        int(nf.sum()),
        'flags that give the split away',
        flush=True,
    )


SKG = [
    (x.split(':')[0], *[int(v) for v in x.split(':')[1].split('-')], tuple(x.split(':')[2].split('+')))
    for x in os.environ.get('SKIPG', '').split(',')
    if x
]


def skipg(sf, k, src):
    q = np.zeros(len(src), bool)
    n = int(''.join(c for c in str(k) if c.isdigit()))
    for f, a, b, S in SKG:
        if f == sf and a <= n <= b:
            q |= np.isin(np.asarray(src).astype(str), S)
    return q


NO6A = {x for x in os.environ.get('NO6A', '').split(',') if x}


def no6a(t, src, bl):
    return (
        ((np.asarray(src).astype(str) == 'G6a') & ~np.asarray(bl).astype(bool))
        if (t in NO6A or 'all' in NO6A)
        else np.zeros(len(src), bool)
    )


def rows_(t, TR, EV, G, HS, NF, lm, RW=1.0):
    """training rows (matrix, class, weight, fold of a test row or -1), evaluation matrices with their sources and folds, feature names"""
    RW_ = Rows()
    M, S, B, ST, FO, N0 = [], [], [], [], [], None
    cand = [x for x in TR if not part_(x[0], G)[2]]
    PICK = {cand[i] for i in np.random.RandomState(5).permutation(len(cand))[:PMAX]}
    EX, ES, FX_ = [], [], []
    PX, PS, PF = [], [], []
    Tf = np.random.RandomState(77 + int(t[1:])).permutation(len(load(t)[1])) % NF
    ALN = os.environ.get('ALN') == '1'
    OK = okcols(t, TR, EV, G) if ALN else None
    SI = []
    N9 = []
    for part, L_ in (('tr', TR), ('ev', EV)):
        for sf, k in L_:
            f_, g_, ms = part_(sf, G)
            if part == 'tr' and not has_(t, k, f_, g_):
                print(t, 'left out: incomplete split', sf, k, flush=True)
                continue
            X, names, src, bl = xblk(t, key(k), g_, f_)
            assert N0 or not ms, 'a complete part has to come first'
            N0 = N0 or names
            X = align(X, names, N0)
            if ALN:
                X = anchor(X, src, OK)
            if part == 'tr':
                q = ~np.isin(src, ['test', 'L', 'H']) & ~np.array(
                    [any(a.startswith(d) for d in DROP) for a in src]
                )
                q = q & ((pd.Series(src).groupby(src).cumcount().values < lm) | (src == 'A')) if lm else q
                q = q & ~skipg(f_, k, src) & ~no6a(t, src, bl)
                M.append(RW_.put(X[q]))
                S.append(src[q])
                B.append(bl[q])
                ST.append(ms)
                FO.append(np.full(int(q.sum()), -1))
                SI.append(f'{sf}:{k}')
                n9_ = absent(src[q], bl[q])
                N9.append(n9_)
                if ALLP and (sf, k) in PICK and (src == 'test').any() and scored(X, src):
                    q2 = np.isin(src, ['test', 'L'])
                    PX.append(X[q2].astype(np.float32))
                    PS.append((sf, key(k), src[q2], bl[q2]))
                    f = np.full(len(src), -1)
                    f[src == 'test'] = Tf if HS and (src == 'test').sum() == len(Tf) else -1
                    PF.append(f[q2])
                if f_ in HS and not 200 <= int(''.join(c for c in str(k) if c.isdigit())) < 300:
                    from semi import held

                    os.environ.setdefault('SEMH', '.4')
                    h = held(t, int(key(k)[1:]), True)
                    h = (
                        h & (pd.read_pickle(os.environ['HPR'])[t] >= float(os.environ.get('HCUT', '.7')))
                        if os.environ.get('HPR')
                        else h
                    )
                    i = np.where(src == 'test')[0]
                    assert len(i) == len(h) and h.any(), (t, sf, k, len(i), len(h))
                    M.append(RW_.put(X[i[h]]))
                    S.append(np.full(int(h.sum()), 'A', dtype=src.dtype))
                    B.append(np.zeros(int(h.sum()), bool))
                    ST.append(ms)
                    FO.append(Tf[h])
                    SI.append(f'{sf}:{k}')
                    N9.append(n9_)
            else:
                q = ~np.char.startswith(src, 'o_') & (src != 'R') & (src != 'A')
                EX.append(X[q].astype(np.float32))
                ES.append((sf, key(k), src[q], bl[q]))
                f = np.full(len(src), -1)
                f[src == 'test'] = Tf if HS and (src == 'test').sum() == len(Tf) else -1
                FX_.append(f[q])
    of = np.repeat(ST, [len(x) for x in M])
    S_, B_ = np.concatenate(S), np.concatenate(B)
    y = np.empty(len(of), int)
    w = np.zeros(len(of))
    M = RW_.open()
    rows_.si = np.repeat(np.array(SI, dtype=object), [len(x) for x in B])
    if ALN:
        unprint(t, M, S_, np.repeat(SI, [len(x) for x in B]), of, OK)
    if G9M:
        pat = sorted(set(N9))
        pid = np.repeat([pat.index(v) for v in N9], [len(x) for x in B])
        of = np.array([f'{u}~{v}' for u, v in zip(of, pid)], dtype=object)
        A_ = np.zeros((len(pat), len(CL)), bool)
        for i, v in enumerate(pat):
            A_[i, list(v)] = True
        rows_.n9 = (pid, A_) if A_.any() else None
        print(
            t,
            'generators absent in part of the fits:',
            {(','.join(CL[c] for c in v) or 'none'): sum(1 for z in N9 if z == v) for v in pat},
            flush=True,
        )
    else:
        rows_.n9 = None
    for u in set(of):
        y[of == u], w[of == u] = weights(S_[of == u], B_[of == u])
        w[of == u] *= np.where(y[of == u] == 0, RW, 1)
        w[of == u] /= w[of == u].mean()
    rows_.extra = (PX, PS, PF)
    return M, y, w, np.concatenate(FO), EX, ES, FX_, N0


def store(tag, sfx, t, EG, ES, P):
    """cv/{tag}{sfx}{i}_{t}.pkl for every evaluation group i; the same rows under several references: mean of the log probabilities"""
    comb = lambda v: (
        v[0][0],
        v[0][1],
        np.exp(
            (lambda l: l - np.log(np.exp(l).sum(1, keepdims=True)))(
                np.mean([np.log(p.clip(1e-9)) for _, _, p in v], 0)
            )
        ).astype(np.float32),
    )
    Q = {(sf, str(k)): (s_, b_, p) for (sf, k, s_, b_), p in zip(ES, P)}
    for i, E_ in enumerate(EG):
        R = {}
        for sf, k in E_:
            R.setdefault(key(k), []).append(Q[(sf, str(key(k)))])
        pd.to_pickle({k: comb(v) for k, v in R.items()}, f'cv/{tag}{sfx}{i}_{t}.pkl')


if __name__ == '__main__':
    tag, TR, EG, G, T = (
        sys.argv[1],
        spec(sys.argv[2]),
        [spec(x) for x in sys.argv[3].split('|')],
        sys.argv[4].split(','),
        sys.argv[5].split(','),
    )
    HS = [x for x in os.environ.get('HELDS', '').split(',') if x]
    NF = int(os.environ.get('NF', 4))
    assert not HS or ENS % NF == 0
    lm = int(os.environ.get('LIMA', 0))
    for t in T:
        EV = list(dict.fromkeys(sum(EG, [])))
        last = f'cv/{tag}{"b" if S2 else "a"}{len(EG)-1}_{t}.pkl'
        if os.path.exists(last):
            continue
        t0 = time.time()
        M, y, w, fo, EX, ES, FX_, N0 = rows_(t, TR, EV, G, HS, NF, lm, RW)
        shp = M.shape
        box = [M]
        del M
        t1 = time.time()
        n_ = len(EX)
        PX, PS, PF = rows_.extra
        R_, st = train_c(box, y, w, fo, EX + PX, FX_ + PF, len(CL), NF, na=rows_.n9)
        if os.environ.get('NOSAVE') != '1':
            nd_ = os.environ.get('NETDIR', 'big/nets_f')
            os.makedirs(nd_, exist_ok=True)
            torch.save(dict(st, names=N0, groups=G, CL=CL), f'{nd_}/{tag}_{t}.pt')
        for sfx, P in zip('ab' if S1 else 'b', R_):
            store(tag, sfx, t, EG, ES, P)
        if ALLP:
            for sfx, P in zip('ab' if S1 else 'b', R_):
                pd.to_pickle(
                    {(sf, k): (s_, b_, p) for (sf, k, s_, b_), p in zip(PS, P[n_:])},
                    f'cv/{tag}{sfx}p_{t}.pkl',
                )
        print(
            t,
            tag,
            shp,
            'real rows',
            int((y == 0).sum()),
            'load %.0fs train %.0fs' % (t1 - t0, time.time() - t1),
            flush=True,
        )
