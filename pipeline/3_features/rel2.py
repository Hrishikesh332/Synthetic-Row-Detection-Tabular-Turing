"""Exact relations between numeric columns, second version: whole families of lines per pair of columns (for example a = b * sqrt(n) for n = 6, 7, 8, ..), sums and products of two columns, one column as a sum of many,
and precise one-column functions of any shape. Each relation has to beat the same search on a shuffled target. The search runs once per table on its released real rows (held-out rows excluded), so all splits share the columns.
SEM=1 WITHA=1 MISSOK=1 OLD=.. REL=rel_c python rel2.py KS WORKERS [TABLES]   ->  {REL}/{table}_[f]{k}_a.pkl  {row source: features}"""

import sys, itertools
from cooc import *
from rel import step, design

REL = os.environ.get('REL', 'rel_c')


def spread(X, cols, w, k=8):
    return all(
        len(np.unique(X[w, c])) >= k and np.unique(X[w, c], return_counts=True)[1].max() <= 0.6 * w.sum()
        for c in cols
    )


def fit_best(F, y, tol, rs, trials, free, polish=True):
    u = np.where(free)[0]
    p = F.shape[1]
    if len(u) < 3 * p + 6:
        return None
    I = u[rs.randint(0, len(u), (trials, p))]
    A = F[I]
    b = y[I]
    ok = np.abs(np.linalg.det(A)) > 1e-6
    if ok.sum() < 3:
        return None
    try:
        W = np.linalg.solve(A[ok], b[ok][..., None])[..., 0]
    except np.linalg.LinAlgError:
        return None
    W = W[np.isfinite(W).all(1) & (np.abs(W) < 100).all(1) & (np.abs(W[:, :-1]).max(1) > 1e-3)]
    if not len(W):
        return None
    Fu, yu = F[u].astype(np.float32), y[u].astype(np.float32)
    c = (np.abs(Fu @ W.T.astype(np.float32) - yu[:, None]) < tol).sum(0)
    w = W[c.argmax()]
    if not polish:
        return w, int(c.max())
    for _ in range(4):
        q = np.abs(F @ w - y) < tol
        if (q & free).sum() < p + 3:
            return None
        w = np.linalg.lstsq(F[q], y[q], rcond=None)[0]
    return w, np.abs(F @ w - y) < tol


def search(X, seed, maxrows=2000, triples=4000, lines=10):
    rs = np.random.RandomState(seed)
    X = X[rs.permutation(len(X))[:maxrows]]
    n, m = X.shape
    nu = [len(np.unique(X[:, j])) for j in range(m)]
    use = [j for j in range(m) if nu[j] >= 12]
    tol = {j: max(1.05 * min(step(X[:, j]), 0.02), 3e-5) for j in use}
    G = []
    expl = np.zeros((m, n), bool)
    for a, c in itertools.combinations(use, 2):
        if nu[a] > nu[c]:
            a, c = c, a
        F = design(X, [a], 'lin')
        y = X[:, c]
        free = np.ones(n, bool)
        L = []
        o = fit_best(F, y[rs.permutation(n)], tol[c], rs, 1200, free, False)
        null = o[1] if o else 0
        cov = np.zeros(n, bool)
        for r in range(lines):
            o = fit_best(F, y, tol[c], rs, 1200, free)
            if o is None:
                break
            w, q = o
            new = q & free
            if new.sum() < max(1.5 * null + 4, 0.012 * n, 12) or not spread(X, [a, c], new, 6):
                break
            L.append(w)
            cov |= q
            free &= np.abs(F @ w - y) > 3 * tol[c]
        if L and cov.mean() >= 0.04:
            G.append(dict(c=c, cols=(a,), kind='lin', W=np.array(L), tol=tol[c], share=cov.mean()))
            expl[c] |= cov
            expl[a] |= cov
    tri = [
        (c, a, b)
        for c in use
        for a, b in itertools.combinations([j for j in range(m) if j != c and nu[j] >= 3], 2)
    ]
    rs.shuffle(tri)
    C = {}
    for c, a, b in tri[:triples]:
        fr = ~expl[c]
        if fr.sum() < 60:
            continue
        for kind, tr in (('lin', 160), ('prod', 220)):
            F = design(X, [a, b], kind)
            o = fit_best(F, X[:, c], tol[c], rs, tr, fr)
            if o is None:
                continue
            w, q = o
            new = q & fr
            if new.sum() < max(0.05 * n, 25) or np.abs(w[:2]).min() < 1e-3 or not spread(X, [c], new):
                continue
            o2 = fit_best(F, X[rs.permutation(n), c], tol[c], rs, tr, np.ones(n, bool), False)
            if o2 and new.sum() < 2 * o2[1] + 10:
                continue
            C.setdefault(c, []).append(
                (new.mean(), dict(c=c, cols=(a, b), kind=kind, W=w[None], tol=tol[c], share=q.mean()))
            )
    for c, l in C.items():
        G += [x[1] for x in sorted(l, key=lambda x: -x[0])[:3]]
    if len(use) >= 4:
        from sklearn.linear_model import QuantileRegressor

        for c in use:
            o = [j for j in use if j != c]
            q0 = rs.permutation(n)[:500]
            try:
                M = QuantileRegressor(quantile=0.5, alpha=0, solver='highs').fit(X[np.ix_(q0, o)], X[q0, c])
            except Exception:
                continue
            nz = [j for j, v in zip(o, M.coef_) if abs(v) > 1e-3]
            if not 3 <= len(nz) <= 14:
                continue
            F = design(X, nz, 'lin')
            w = np.r_[[v for v in M.coef_ if abs(v) > 1e-3], M.intercept_]
            q = np.abs(F @ w - X[:, c]) < 4 * tol[c]
            if q.sum() < max(0.12 * n, 40):
                continue
            w = np.linalg.lstsq(F[q], X[q, c], rcond=None)[0]
            q = np.abs(F @ w - X[:, c]) < 1.5 * tol[c]
            if q.mean() > 0.1:
                G.append(dict(c=c, cols=tuple(nz), kind='lin', W=w[None], tol=1.5 * tol[c], share=q.mean()))
    return G


def func_pairs(X, seed, top=24):
    """ordered pairs (a, c) where xc is a tight function of xa on the real rows: small median distance to the value interpolated from the two nearest other rows"""
    rs = np.random.RandomState(seed)
    X = X[rs.permutation(len(X))[:2500]]
    m = X.shape[1]
    out = []
    for a in range(m):
        if len(np.unique(X[:, a])) < 20:
            continue
        for c in range(m):
            if a == c or len(np.unique(X[:, c])) < 12:
                continue
            r = interp(X[:, a], X[:, c], X[:, a], X[:, c], np.arange(len(X))) / scale(X[:, c])
            q = np.quantile(r, [0.25, 0.5])
            q0 = np.quantile(
                interp(X[:, a], X[rs.permutation(len(X)), c], X[:, a], X[:, c], np.arange(len(X)))
                / scale(X[:, c]),
                [0.25, 0.5],
            )
            g = max(np.log10((q0[0] + 1e-5) / (q[0] + 1e-5)), np.log10((q0[1] + 1e-5) / (q[1] + 1e-5)))
            if g > 0.8:
                out.append((g, a, c))
    return [(a, c) for _, a, c in sorted(out, reverse=True)[:top]]


def scale(v):
    s = np.subtract(*np.quantile(v, [0.84, 0.16])) / 2
    return s if s > 0 else v.std() + 1e-9


def interp(ra, rc, qa, qc, own=None):
    """distance of qc to the reference value(s) at qa: nearest of the neighbours below / above / between (interpolated); own: index of the query row in the reference (left out)"""
    o = np.argsort(ra, kind='stable')
    A, C = ra[o], rc[o]
    n = len(A)
    i = np.searchsorted(A, qa, 'left')
    best = np.full(len(qa), np.inf)
    pos = np.full(len(qa), -1) if own is None else np.where(own >= 0, np.argsort(o)[np.maximum(own, 0)], -1)
    lo = np.full(len(qa), -1)
    hi = np.full(len(qa), -1)
    for s in range(1, 4):
        j = i - s
        ok = (j >= 0) & (j != pos) & (lo < 0)
        lo = np.where(ok, j, lo)
        j = i + s - 1
        ok = (j < n) & (j != pos) & (hi < 0)
        hi = np.where(ok, j, hi)
    for s in range(-4, 5):
        j = i + s
        ok = (j >= 0) & (j < n) & (j != pos)
        jj = j.clip(0, n - 1)
        near = ok & (np.abs(A[jj] - qa) < 1e-6)
        best = np.where(near, np.minimum(best, np.abs(C[jj] - qc)), best)
    l, h = lo.clip(0), hi.clip(0)
    w = (qa - A[l]) / np.maximum(A[h] - A[l], 1e-9)
    mid = np.where((lo >= 0) & (hi >= 0), np.abs(C[l] + (C[h] - C[l]) * w.clip(0, 1) - qc), np.inf)
    return np.where(np.isfinite(best), best, np.minimum(mid, 1e3))


def feats_rel(X, isref, G, FP, names, top=40):
    n = len(X)
    O = {}
    ri = np.where(isref)[0]
    if G:
        H = []
        E = []
        S = []
        nm = []
        for g in G:
            F = design(X, g['cols'], g['kind'])
            r = (X[:, [g['c']]] - F @ g['W'].T) / g['tol']
            i = np.abs(r).argmin(1)
            e = r[np.arange(n), i]
            h = (np.abs(e) < 1.05).astype(float)
            H.append(h)
            E.append(np.sign(e) * np.log10(1 + np.abs(e).clip(0, 1e6)) * (1 - h))
            S.append(np.where(h > 0, g['W'][i, 0], np.nan) if len(g['W']) > 2 else None)
            nm.append(
                f"{names[g['c']]}_{'_'.join(names[j] for j in g['cols'])}{'x' if g['kind']=='prod' else ''}"
            )
        H, E = np.stack(H, 1), np.stack(E, 1)
        p = ((H[ri].sum(0) + 1) / (len(ri) + 4)).clip(0.02, 0.985)
        P = p * (1 - p)
        O['re_n'] = H.sum(1)
        O['re_z'] = (H - p).sum(1) / np.sqrt(P.sum())
        O['re_llr'] = (H * np.log(p / 0.05) + (1 - H) * np.log((1 - p) / 0.95)).sum(1)
        O['re_best'] = (H * np.log(p / 0.05)).max(1)
        O['re_worst'] = ((1 - H) * np.log((1 - p) / 0.95)).min(1)
        O['re_dist'] = np.abs(E).mean(1)
        O['re_wdist'] = (np.abs(E) * P).sum(1) / P.sum()
        pr = [i for i, g in enumerate(G) if len(g['cols']) == 1]
        if len(pr) > 1:
            O['re_lin_n'] = H[:, pr].sum(1)
            O['re_lin_z'] = (H[:, pr] - p[pr]).sum(1) / np.sqrt(P[pr].sum())
        for i in np.argsort(-np.array([g['share'] for g in G]))[:top]:
            O['re_' + nm[i]] = E[:, i]
        for i in range(len(G)):
            if S[i] is not None:
                O['rs_' + nm[i]] = S[i]
    if FP:
        own = np.full(n, -1)
        own[ri] = np.arange(len(ri))
        Z = []
        R_ = []
        for a, c in FP:
            r = np.log10(interp(X[ri, a], X[ri, c], X[:, a], X[:, c], own) / scale(X[ri, c]) + 1e-6)
            O[f'rf_{names[c]}_{names[a]}'] = r
            s = np.sort(r[ri])
            u = (np.searchsorted(s, r, 'left') + np.searchsorted(s, r, 'right') + 1) / (2 * len(s) + 2)
            R_.append(u)
        U = np.stack(R_, 1)
        O['rf_mean'] = U.mean(1)
        O['rf_max'] = U.max(1)
        O['rf_fish'] = -np.log(1 - U).mean(1)
        O['rf_low'] = -np.log(U).mean(1)
    if not O:
        O['re_n'] = np.zeros(n)
    return pd.DataFrame(O).astype(np.float32)


def one(t, k):
    f = f'{REL}/{t}_{"f" if FULL else ""}{k}_a.pkl'
    if os.path.exists(f):
        return
    t0 = time.time()
    tr, te, fe, num, cat = load(t)
    A, R, H = halves(t, k)
    L = tr[tr.label != 'real'].reset_index(drop=True)
    D = {m: cde_prod.rows(m, t, k, cat) for m in ALL}
    D = {m: v[: int(os.environ.get('NNEW', 700))] for m, v in D.items() if v is not None}
    D.update(
        {
            m: v[: int(os.environ.get('NOLD', 400))]
            for m in OLD
            for v in [cde_prod.rows(m, t, k, cat)]
            if v is not None
        }
    )
    fr = (
        [('R', R), ('test', te)]
        + ([('A', A)] if os.environ.get('WITHA') == '1' else [])
        + ([('H', H)] if len(H) else [])
        + ([('L', L)] if len(L) else [])
        + list(D.items())
    )
    nu = [c for c in fe if c in num]
    Q = np.concatenate([x[nu].values.astype(np.float64) for _, x in fr])
    src = np.concatenate([[a] * len(x) for a, x in fr]).astype(str)
    isref = src == 'R'
    if os.environ.get('SEM') == '1':
        from semi import sem_mask

        isref[np.where(src == 'test')[0][sem_mask(t, k)]] = True
    sf = f'{REL}/S_{t}.pkl'
    if os.path.exists(sf):
        G, FP = pd.read_pickle(sf)
    else:
        V = pd.concat([A, R]).sort_values(nu)[nu].values.astype(np.float64)
        G = search(V, 77 + int(t[1:])) if len(nu) > 1 else []
        FP = func_pairs(V, 5) if len(nu) > 1 else []
        pd.to_pickle((G, FP), sf + f'.{k}')
        os.replace(sf + f'.{k}', sf)
    X = feats_rel(Q, isref, G, FP, nu)
    pd.to_pickle(
        {
            a: X[src == a].reset_index(drop=True).clip(-6e4, 6e4).astype(np.float16)
            for a in dict.fromkeys(src)
            if a != 'R'
        },
        f + '.tmp',
    )
    os.replace(f + '.tmp', f)
    print(
        t,
        k,
        X.shape,
        'groups',
        len(G),
        'functions',
        len(FP),
        '|',
        ', '.join(
            f"{nu[g['c']]}~{('*' if g['kind']=='prod' else '+').join(nu[j] for j in g['cols'])}[{len(g['W'])}] {g['share']:.2f}"
            for g in sorted(G, key=lambda g: -g['share'])[:6]
        ),
        '|',
        ' '.join(f'{nu[c]}({nu[a]})' for a, c in FP[:4]),
        f'{time.time()-t0:.0f}s',
        flush=True,
    )


if __name__ == '__main__':
    from joblib import Parallel, delayed

    os.makedirs(REL, exist_ok=True)
    T = sys.argv[3].split(',') if len(sys.argv) > 3 else TABLES
    for k in [int(x) for x in sys.argv[1].split(',')]:
        Parallel(int(sys.argv[2]))(delayed(one)(t, k) for t in T)
    print('relations done', flush=True)
