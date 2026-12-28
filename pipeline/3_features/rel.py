"""Exact arithmetic relations. In many tables some numeric columns are tied together to the last digit for a part of the real rows (equal raw values, sums, products); generators keep such ties only by accident.
Relations are found on the reference rows (R and the likely-real test rows) by exact solutions of minimal samples (RANSAC), refined on their inliers, and every row gets its signed distance to every relation.
SEM=1 WITHA=1 MISSOK=1 OLD=.. REL=rel_a python rel.py KS WORKERS [TABLES]   ->  {REL}/{table}_[f]{k}_a.pkl  {row source: features}"""

import sys, itertools
from cooc import *

REL = os.environ.get('REL', 'rel_a')


def step(v):
    d = np.diff(np.unique(v))
    d = d[d > 2e-6]
    return np.quantile(d, 0.02) if len(d) else 1.0


def nontrivial(X, cols, w):
    """the rows that satisfy a relation must spread over many values in every column of it, otherwise it only describes a frequent value"""
    return all(
        len(np.unique(X[w, c])) >= 8 and pd.Series(X[w, c]).value_counts().iloc[0] <= 0.5 * w.sum()
        for c in cols
    )


def design(X, cols, kind):
    F = X[:, list(cols)]
    if kind == 'prod':
        F = np.column_stack([F, F[:, 0] * F[:, 1]])
    return np.column_stack([F, np.ones(len(X))]).astype(np.float64)


def best(F, y, tol, rs, trials, free):
    """most supported exact solution among random minimal samples of the rows that no earlier relation of these columns explains"""
    n, p = F.shape
    u = np.where(free)[0]
    if len(u) < 3 * p:
        return None
    I = u[rs.randint(0, len(u), (trials, p))]
    A = F[I]
    b = y[I]
    ok = np.abs(np.linalg.det(A)) > 1e-7
    if not ok.any():
        return None
    try:
        W = np.linalg.solve(A[ok], b[ok][..., None])[..., 0]
    except np.linalg.LinAlgError:
        return None
    W = W[np.isfinite(W).all(1) & (np.abs(W) < 200).all(1) & (np.abs(W[:, :-1]) > 1e-4).any(1)]
    if not len(W):
        return None
    c = (
        (np.abs(F[u].astype(np.float32) @ W.T.astype(np.float32) - y[u].astype(np.float32)[:, None]) < tol)
    ).sum(0)
    w = W[c.argmax()]
    for _ in range(3):
        q = np.abs(F @ w - y) < tol
        if q.sum() < p + 3:
            return None
        w = np.linalg.lstsq(F[q], y[q], rcond=None)[0]
    return w, np.abs(F @ w - y) < tol


def search(X, seed, maxrows=1500, budget=1.0):
    """X: reference rows (numeric columns). Returns relations (target, columns, kind, weights, tol, share)"""
    rs = np.random.RandomState(seed)
    X = X[rs.permutation(len(X))[:maxrows]]
    n, m = X.shape
    use = [j for j in range(m) if len(np.unique(X[:, j])) >= 15]
    tol = {j: max(1.05 * min(step(X[:, j]), 0.02), 3e-5) for j in use}
    R_ = []
    expl = np.zeros((m, n), bool)
    for a, c in itertools.combinations(use, 2):
        if len(np.unique(X[:, a])) > len(np.unique(X[:, c])):
            a, c = c, a
        F = design(X, [a], 'lin')
        free = np.ones(n, bool)
        for r in range(4):
            o = best(F, X[:, c], tol[c], rs, 500 if r == 0 else 300, free)
            if o is None:
                break
            w, q = o
            if q.sum() < max(0.035 * n, 20) or not nontrivial(X, [a, c], q):
                break
            R_.append((c, (a,), 'lin', w, tol[c], q.mean()))
            free &= ~q
            expl[c] |= q
            expl[a] |= q
    tri = [(c, a, b) for c in use for a, b in itertools.combinations([j for j in use if j != c], 2)]
    rs.shuffle(tri)
    cnt = {}
    for c, a, b in tri[: int(4000 * budget)]:
        for kind, tr in (('lin', 160), ('prod', 220)):
            F = design(X, [a, b], kind)
            o = best(F, X[:, c], tol[c], rs, tr, ~expl[c])
            if o is None:
                continue
            w, q = o
            new = q & ~expl[c]
            if (
                new.sum() < max(0.07 * n, 30)
                or not nontrivial(X, [a, b, c], new)
                or np.abs(w[:2]).min() < 1e-3
            ):
                continue
            cnt.setdefault(c, []).append((new.mean(), (c, (a, b), kind, w, tol[c], q.mean())))
    for c, l in cnt.items():
        R_ += [x[1] for x in sorted(l, key=lambda x: -x[0])[:4]]
    if len(use) >= 4:
        from sklearn.linear_model import QuantileRegressor

        for c in use:
            o = [j for j in use if j != c]
            q0 = rs.permutation(n)[:500]
            try:
                m_ = QuantileRegressor(quantile=0.5, alpha=0, solver='highs').fit(X[np.ix_(q0, o)], X[q0, c])
            except Exception:
                continue
            nz = [j for j, v in zip(o, m_.coef_) if abs(v) > 1e-3]
            if len(nz) < 3 or len(nz) > 12:
                continue
            F = design(X, nz, 'lin')
            w = np.r_[[v for v in m_.coef_ if abs(v) > 1e-3], m_.intercept_]
            q = np.abs(F @ w - X[:, c]) < 3 * tol[c]
            if q.sum() < max(0.15 * n, 40):
                continue
            w = np.linalg.lstsq(F[q], X[q, c], rcond=None)[0]
            q = np.abs(F @ w - X[:, c]) < tol[c]
            if q.mean() > 0.12:
                R_.append((c, tuple(nz), 'lin', w, tol[c], q.mean()))
    return R_


def feats_rel(X, isref, R_, names, top=36):
    n = len(X)
    O = {}
    if not R_:
        return pd.DataFrame({'re_n': np.zeros(n, np.float32)})
    G = {}
    for r in R_:
        G.setdefault((r[0], r[1], r[2]), []).append(r)
    H = []
    E = []
    nm = []
    sh = []
    for (c, cols, kind), l in G.items():
        F = design(X, cols, kind)
        r = np.stack([(X[:, c] - F @ w) / tol for _, _, _, w, tol, _ in l], 1)
        i = np.abs(r).argmin(1)
        e = r[np.arange(n), i]
        h = (np.abs(e) < 1.02).astype(float)
        H.append(h)
        E.append(np.sign(e) * np.log10(1 + np.abs(e).clip(0, 1e6)) * (1 - h))
        nm.append(f"re_{names[c]}_{'_'.join(names[j] for j in cols)}{'x' if kind=='prod' else ''}")
        sh.append(h[isref].mean())
    H, E, sh = np.stack(H, 1), np.stack(E, 1), np.array(sh)
    p = sh.clip(0.01, 0.99)
    O['re_n'] = H.sum(1)
    O['re_z'] = (H - p).sum(1) / np.sqrt((p * (1 - p)).sum())
    O['re_llr'] = (H * np.log(p / 0.02) + (1 - H) * np.log((1 - p) / 0.98)).sum(1)
    O['re_max'] = (H * np.log(p / 0.02)).max(1)
    O['re_missmax'] = ((1 - H) * np.log((1 - p) / 0.98)).min(1)
    O['re_dist'] = np.abs(E).mean(1)
    P = p * (1 - p)
    O['re_wdist'] = (np.abs(E) * P).sum(1) / P.sum()
    lines = [i for i, x in enumerate(nm) if x.count('_') == 2 and not x.endswith('x')]
    if len(lines) > 1:
        O['re_lin_n'] = H[:, lines].sum(1)
        O['re_lin_z'] = (H[:, lines] - p[lines]).sum(1) / np.sqrt(P[lines].sum())
    for i in np.argsort(-P)[:top]:
        O[nm[i]] = E[:, i]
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
    D = {m: v.iloc[:700] for m, v in D.items() if v is not None}
    D.update({m: v.iloc[:400] for m in OLD for v in [cde_prod.rows(m, t, k, cat)] if v is not None})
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
    R_ = search(Q[isref], 1000 * k + int(t[1:])) if len(nu) > 1 else []
    X = feats_rel(Q, isref, R_, nu)
    pd.to_pickle(
        {**{a: X[src == a].reset_index(drop=True) for a in dict.fromkeys(src) if a != 'R'}}, f + '.tmp'
    )
    os.replace(f + '.tmp', f)
    print(
        t,
        k,
        X.shape,
        'relations',
        len(R_),
        '|',
        ', '.join(
            f"{nu[c]}~{'*'.join(nu[j] for j in cs) if kd=='prod' else '+'.join(nu[j] for j in cs)} {s:.2f}"
            for c, cs, kd, w, tl, s in sorted(R_, key=lambda x: -x[5])[:7]
        ),
        f'{time.time()-t0:.0f}s',
        flush=True,
    )


if __name__ == '__main__':
    from joblib import Parallel, delayed

    os.makedirs(REL, exist_ok=True)
    T = sys.argv[3].split(',') if len(sys.argv) > 3 else TABLES
    Parallel(int(sys.argv[2]))(
        delayed(one)(t, k) for k in [int(x) for x in sys.argv[1].split(',')] for t in T
    )
    print('relations done', flush=True)
