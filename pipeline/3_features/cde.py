"""Conditional plausibility of every cell under TabICLv2 (BSD-3 code and weights), in context of the reference rows R, out of fold.
fwd: x_j given the columns before it; all: x_j given all other columns. Per cell: PIT (mid) and log mass in a small and a wide window; categories: log p and tail p-value."""

import sys, os, time, warnings

warnings.filterwarnings('ignore')
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), 'store/lib_icl')]
os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')
import numpy as np, pandas as pd, torch

try:
    from tabicl import TabICLRegressor, TabICLClassifier
except ImportError:
    TabICLRegressor = TabICLClassifier = None
KV = [os.environ.get('KV') == '1']
DEV = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
_M = {}


def est(kind, seed, n_est=1):
    C = TabICLClassifier if kind == 'c' else TabICLRegressor
    kw = dict(
        n_estimators=n_est, device=DEV, random_state=seed, use_amp=(os.environ.get('AMP') == '1' or 'auto')
    )
    if n_est == 1:
        kw['norm_methods'] = ['none']
    if KV[0]:
        kw['kv_cache'] = 'kv'
    e = C(**kw)
    if kind not in _M:
        e._load_model()
        e.model_.to(DEV)
        _M[kind] = (e.model_, e.model_path_, e.model_config_)
    e.model_, e.model_path_, e.model_config_ = _M[kind]
    e._load_model = lambda: None
    return e


def encode(R, Q, num, cat):
    """numeric columns as they are, categories as codes ordered by frequency in R (unseen levels: -1)"""
    XR, XQ = [], []
    for c in num + cat:
        if c in num:
            XR.append(R[c].values.astype(np.float32))
            XQ.append(Q[c].values.astype(np.float32))
        else:
            m = {v: i for i, v in enumerate(R[c].astype(str).value_counts().index)}
            XR.append(R[c].astype(str).map(m).values.astype(np.float32))
            XQ.append(Q[c].astype(str).map(m).fillna(-1).values.astype(np.float32))
    return np.column_stack(XR), np.column_stack(XQ)


def num_feats(q, v, s):
    q = np.sort(q, 1)
    f = lambda t, side: (q < t[:, None]).sum(1) if side == 'l' else (q <= t[:, None]).sum(1)
    e = 1e-5
    a, b = f(v - e, 'l'), f(v + e, 'r')
    n = q.shape[1]
    o = [(a + b) / 2 / n]
    for h in (0.02 * s, 0.2 * s):
        lo, hi = f(v - h, 'l'), f(v + h, 'r')
        o.append(np.log((hi - lo + 0.5) / (n + 1)))
    return o


def cde(
    R,
    Q,
    feats,
    num,
    cat,
    modes=('fwd', 'all'),
    K=5,
    seed=0,
    n_est=1,
    maxq=6000,
    sem=None,
    maxctx=5000,
    skip=None,
):
    """Returns float32 frames for the R rows and the Q rows. Every Q row is scored by one random fold's context, like the R rows.
    sem: mask of Q rows (test rows that are very likely real) that join the context of the folds they are not scored in. skip: mask of Q rows that only serve as context.
    """
    cols = [c for c in feats]
    nu = [c for c in cols if c in num]
    ca = [c for c in cols if c in cat]
    XR, XQ = encode(R, Q, nu, ca)
    pos = {c: i for i, c in enumerate(nu + ca)}
    order = [pos[c] for c in cols]
    return cde_x(XR[:, order], XQ[:, order], cols, num, modes, K, seed, n_est, maxq, sem, maxctx, skip)


def cde_x(
    XR,
    XQ,
    cols,
    num,
    modes=('all',),
    K=5,
    seed=0,
    n_est=1,
    maxq=6000,
    sem=None,
    maxctx=5000,
    skip=None,
    rall=None,
):
    """rall: all reference rows are context of every fold and are not scored themselves (they are no training rows any more); folds only keep the sem rows out of their own context"""
    rall = os.environ.get('RALL') == '1' if rall is None else rall
    n, m = len(XR), len(XQ)
    rs = np.random.RandomState(seed)
    fr = rs.permutation(n) % K
    fq = rs.randint(0, K, m)
    O = {}
    score = np.ones(m, bool) if skip is None else ~np.asarray(skip, bool)
    sem = np.zeros(m, bool) if sem is None else np.asarray(sem, bool).copy()
    room = max(int((maxctx - n) / (1 - 1 / K)) if rall else int(maxctx / (1 - 1 / K)) - n, 0)
    w_ = np.where(sem)[0]
    sem[rs.permutation(w_)[room:]] = False
    for j, c in enumerate(cols):
        isnum = c in num and len(np.unique(XR[:, j])) > 10
        y = XR[:, j]
        yq = XQ[:, j]
        s = np.subtract(*np.quantile(y, [0.84, 0.16])) / 2 if isnum else 1
        s = s if s > 0 else y.std() + 1e-9
        if not isnum:
            lev = np.unique(y)
            y = np.searchsorted(lev, y)
            yq = np.where(np.isin(yq, lev), np.searchsorted(lev, yq).clip(0, len(lev) - 1), -1)
        for md in modes:
            use = list(range(j)) if md == 'fwd' else [i for i in range(len(cols)) if i != j]
            if md == 'fwd' and j == 0:
                continue
            res = np.zeros((n + m, 3 if isnum else 2), np.float32)
            for f in range(K):
                tr = np.ones(n, bool) if rall else fr != f
                ir, iq = np.where(~tr)[0] if skip is None else np.zeros(0, int), np.where((fq == f) & score)[
                    0
                ]
                ex = sem & (fq != f) & ((yq >= 0) if not isnum else True)
                CX = np.vstack([XR[tr], XQ[ex]])[:, use]
                CY = np.r_[y[tr], yq[ex]]
                Z = np.vstack([XR[ir], XQ[iq]])[:, use]
                v = np.r_[y[ir], yq[iq]]
                ix = np.r_[ir, n + iq]
                for a in range(0, len(Z), maxq):
                    z, w = Z[a : a + maxq], v[a : a + maxq]
                    if isnum:
                        e = est('r', f, n_est)
                        e.fit(CX, CY)
                        out = np.column_stack(num_feats(e.predict(z, output_type='raw_quantiles'), w, s))
                    else:
                        if len(np.unique(CY)) < 2:
                            out = np.zeros((len(z), 2))
                        else:
                            e = est('c', f, n_est)
                            e.kv_cache = e.kv_cache if len(np.unique(CY)) <= 10 else False
                            e.fit(CX, CY)
                            p = np.zeros((len(z), len(lev)))
                            p[:, e.classes_.astype(int)] = e.predict_proba(z)
                            w = w.astype(int)
                            po = np.where(w >= 0, p[np.arange(len(z)), w.clip(0)], 0)
                            out = np.column_stack([np.log(po + 1e-4), (p * (p <= po[:, None] + 1e-9)).sum(1)])
                    res[ix[a : a + maxq]] = out
            for i, nm in enumerate(('pit', 'l0', 'l1') if isnum else ('lp', 'pv')):
                O[f'{c}__{md}_{nm}'] = res[:, i]
    F = pd.DataFrame(O).astype(np.float32)
    E = pd.DataFrame(index=F.index)
    for md in modes:
        l = F[[c for c in F if c.endswith(f'{md}_l1') or c.endswith(f'{md}_lp')]]
        l0 = F[[c for c in F if c.endswith(f'{md}_l0') or c.endswith(f'{md}_lp')]]
        p = F[[c for c in F if c.endswith(f'{md}_pit')]]
        E[f'cde_{md}_sum'] = l.sum(1)
        E[f'cde_{md}_min'] = l.min(1)
        E[f'cde_{md}_sum0'] = l0.sum(1)
        if p.shape[1]:
            t = (1 - 2 * (p - 0.5).abs()).clip(1e-3, 1)
            E[f'cde_{md}_fish'] = -np.log(t).mean(1)
            E[f'cde_{md}_z2'] = ((p - 0.5) ** 2).mean(1)
    F = pd.concat([F, E.astype(np.float32)], axis=1)
    return F.iloc[:n].reset_index(drop=True), F.iloc[n:].reset_index(drop=True)


def gen_ll(XR, XQ, src, blown, cols, num, K=5, seed=0, maxq=12000, maxctx=2500):
    """Plausibility of every row under every generator: like cde_x (each cell given all other cells), but with the copies of one generator as context instead of real rows. Copy rows are scored by contexts that do not contain
    their fold. The kind of a column and its scale come from the real reference, so the scores under the nine contexts are comparable. Returns the row totals per generator.
    """
    n, m, d = len(XR), len(XQ), len(cols)
    rs = np.random.RandomState(seed)
    fq = rs.randint(0, K, m)
    g_ = np.array([a[2:4] if a.startswith('o_') else a[:2] for a in src])
    isc = np.array([a[0] == 'G' and a[1].isdigit() for a in src])
    O = {}
    kind = [c in num and len(np.unique(XR[:, j])) > 10 for j, c in enumerate(cols)]
    sc = [
        (np.subtract(*np.quantile(XR[:, j], [0.84, 0.16])) / 2 or XR[:, j].std() + 1e-9) if kind[j] else 1
        for j in range(d)
    ]
    for g in [f'G{i}' for i in range(1, 10)]:
        ctx = isc & (g_ == g) & ~blown
        if ctx.sum() < 100:
            ctx = isc & (g_ == g)
        S = np.zeros((m, d, 2), np.float32)
        for j in range(d):
            use = [i for i in range(d) if i != j]
            for f in range(K):
                it = np.where(ctx & (fq != f))[0]
                it = it if len(it) <= maxctx else np.random.RandomState(seed + f).permutation(it)[:maxctx]
                iq = np.where(fq == f)[0]
                CX, CY = XQ[it][:, use], XQ[it, j]
                for a in range(0, len(iq), maxq):
                    q = iq[a : a + maxq]
                    z, w = XQ[q][:, use], XQ[q, j]
                    if kind[j]:
                        if len(np.unique(CY)) < 2:
                            S[q, j] = np.log(0.3 / len(CY))
                            continue
                        e = est('r', f)
                        e.fit(CX, CY)
                        o = np.column_stack(num_feats(e.predict(z, output_type='raw_quantiles'), w, sc[j]))
                        S[q, j, 0] = o[:, 1]
                        S[q, j, 1] = o[:, 2]
                    else:
                        lev = np.unique(CY)
                        pos = np.searchsorted(lev, w).clip(0, len(lev) - 1)
                        ok = lev[pos] == w
                        p = np.zeros((len(z), len(lev)))
                        if len(lev) < 2:
                            p[:] = 1
                        else:
                            e = est('c', f)
                            e.fit(CX, np.searchsorted(lev, CY))
                            p[:, e.classes_.astype(int)] = e.predict_proba(z)
                        S[q, j] = np.log(np.where(ok, p[np.arange(len(z)), pos], 0) + 0.3 / len(CY))[:, None]
        k_ = np.array(kind)
        O[f'gl_{g}_s1'] = S[:, :, 1].sum(1)
        O[f'gl_{g}_s0'] = S[:, :, 0].sum(1)
        O[f'gl_{g}_min'] = S[:, :, 1].min(1)
        O[f'gl_{g}_num'] = S[:, k_, 1].sum(1)
        O[f'gl_{g}_cat'] = S[:, ~k_, 1].sum(1)
    return pd.DataFrame(O).astype(np.float32)
