"""Hidden-donor evidence. G1, G2 and G4 copy exact values from the (unreleased) rows the generators were fitted on, so their test rows share rare values with each other far more often than real rows do.
Real values follow a Pitman-Yor law per column (fitted on the released real rows); the number D(v) of hidden rows with value v is Poisson(n_fit p(v)); every exact-donor row in the test set draws one of them.
Cell evidence log P(v | drawn from the hidden rows, uses of v by the other suspected donor rows) / P(v | real). G2 glues two halves of two hidden rows, so for G2 a whole half counts as one value (mixture over the voted splits).
The evidence of a row never uses the row itself; no labels are used (LABPOOL=1 adds the labelled G1/G2/G4 rows to the pool when test rows are scored)."""

import sys, os
import numpy as np, pandas as pd
from scipy.optimize import minimize
from scipy.special import gammaln
from common_i import load, TABLES
from compo import ten, fit_cal, apply_cal, presence, GEN
from pool import CL

VOTE = pd.read_pickle('vote2.pkl')
FIT = float(os.environ.get('NFIT', 0.56))


def py_fit(cnt):
    """Pitman-Yor (sigma, theta) by maximum likelihood from the counts of the distinct values"""
    c = cnt[cnt > 0].astype(float)
    n = c.sum()
    K = len(c)
    u, m = np.unique(c, return_counts=True)
    i = np.arange(1, K)

    def f(v):
        s = 1 / (1 + np.exp(-v[0])) * 0.98
        th = np.exp(v[1])
        return -(
            np.log(th + s * i).sum()
            - (gammaln(th + n) - gammaln(th + 1))
            + (m * (gammaln(u - s) - gammaln(1 - s))).sum()
        )

    b = min(
        (
            minimize(f, x0, method='Nelder-Mead', options=dict(maxiter=120, xatol=0.02, fatol=0.02))
            for x0 in ((-2.0, np.log(K + 1.0)), (0.0, np.log(K * 3 + 1.0)))
        ),
        key=lambda r: r.fun,
    )
    return 1 / (1 + np.exp(-b.x[0])) * 0.98, np.exp(b.x[1])


def touch(M, x):
    """Touchard polynomials T_0..T_M at x (array): moments of a Poisson(x) variable"""
    from math import comb

    T = [np.ones_like(x)]
    for k in range(M):
        T.append(x * sum(comb(k, i) * T[i] for i in range(k + 1)))
    return T


def log_bf(r, m, nR, nfit, rho, sg, th, cap=8):
    """r: real rows with the value (without the row itself), m: expected number of other donor rows with it"""
    p = np.maximum(np.maximum(r, 1) - sg, 0.02) / (nR + th)
    mu = nfit * p
    mp = mu * np.exp(-rho)
    T = touch(cap + 1, mp)
    mm = np.minimum(m, cap - 1e-6)
    a = np.floor(mm).astype(int)
    w = mm - a
    S = np.stack([T[k + 1] / T[k] / mu for k in range(cap + 1)], -1)
    ix = np.arange(len(r))
    return np.log((1 - w) * S[ix, a] + w * S[ix, a + 1])


def codes(fr, cols, cat):
    out = np.zeros((sum(map(len, fr)), len(cols)), np.int64)
    for j, c in enumerate(cols):
        a = pd.concat([f[c] for f in fr], ignore_index=True)
        out[:, j] = pd.factorize(
            a.astype(str) if c in cat else a.astype(float).round(9), use_na_sentinel=False
        )[0]
    return out


def evidence(t, q, p, parts, labpool=False):
    """q: n_test x 10 posterior of the test rows; p: composition; parts: frames to score besides the test rows (dict name -> (frame, is_real_released)). Returns dict name -> (cell evidence n x d, G2 evidence n)"""
    tr, te, F, num, cat = load(t)
    R = tr[tr.label == 'real']
    LB = tr[tr.label.isin(['G1', 'G2', 'G4'])] if labpool else tr.iloc[:0]
    names = list(parts)
    fr = [R, te, LB] + [parts[a][0] for a in names]
    C = codes(fr, F, cat)
    off = np.cumsum([0] + [len(f) for f in fr])
    nr, nt = len(R), len(te)
    nfit = FIT * nr
    ids = dict(zip(R.row_id.values, range(nr)))
    wr = np.r_[np.ones(nr), q[:, 0], np.zeros(len(LB))]
    lb = (LB.label.values == 'G2').astype(float)
    w2 = np.r_[np.zeros(nr), q[:, 2], lb]
    w14 = np.r_[np.zeros(nr), q[:, 1] + q[:, 4], 1 - lb]
    base = slice(0, off[3])
    N14, N2 = w14.sum(), w2.sum()
    nR = wr.sum()
    groups = {'test': (np.arange(off[1], off[2]), np.arange(off[1], off[2]))}
    for i, a in enumerate(names):
        me = (
            np.array([ids.get(x, -1) for x in parts[a][0].row_id.values])
            if parts[a][1]
            else np.full(len(parts[a][0]), -1)
        )
        groups[a] = (np.arange(off[3 + i], off[4 + i]), me)

    def sums(col, use):
        m = col.max() + 1
        return [np.bincount(col[base], weights=w, minlength=m) for w in use]

    def ev(col, wd):
        """evidence of one (super) column for donor weights wd"""
        sr, sd = sums(col, (wr, wd))
        cn = np.bincount(col[:nr], minlength=col.max() + 1)
        sg, th = py_fit(cn)
        N = wd.sum()
        out = {}
        for a, (ix, me) in groups.items():
            v = col[ix]
            ow = np.where(me >= 0, wr[np.maximum(me, 0)], 0)
            od = np.where(me >= 0, wd[np.maximum(me, 0)], 0)
            out[a] = log_bf(sr[v] - ow, np.maximum(sd[v] - od, 0), nR, nfit, N / nfit, sg, th)
        return out

    cell = [ev(C[:, j], w14 + w2) for j in range(len(F))]
    c14 = [ev(C[:, j], w14) for j in range(len(F))]
    E = {a: np.stack([c[a] for c in cell], 1) for a in groups}
    E14 = {a: np.stack([c[a] for c in c14], 1) for a in groups}
    cand, fv = VOTE[t]
    assert list(fv) == list(F) or True
    v = np.array([s for _, s in cand])
    W = np.exp((v - v.max()) / 3)
    W /= W.sum()
    fi = [list(fv).index(c) for c in F]
    mix = {a: [] for a in groups}
    for (S, _), w in zip(cand, W):
        if w < 0.02:
            continue
        S = np.array(S, bool)[fi]
        h = [
            ev(
                pd.factorize(pd.MultiIndex.from_arrays(list(C[:, s].T)))[0] if s.sum() > 1 else C[:, s][:, 0],
                w2,
            )
            for s in (S, ~S)
        ]
        for a in groups:
            mix[a].append(np.log(w) + h[0][a] + h[1][a])
    G2 = {a: np.logaddexp.reduce(np.stack(x), 0) for a, x in mix.items()}
    return {a: (E[a], E14[a], G2[a]) for a in groups}


def calib(t, cv):
    o = pd.read_pickle(f'cv/{cv}_{t}.pkl')
    s = o['src'].astype(str)
    LP = ten(o['P'], CL)
    y = np.array([0 if a == 'H' else -1 if a == 'L' else int(a[1]) for a in s])
    k = y >= 0
    nb = pd.Series(s[k]).map(pd.Series(s[k]).value_counts()).values
    ng = pd.Series(y[k]).map({c: len(set(s[y == c])) for c in range(10)}).values
    return fit_cal(LP[k], y[k], 1 / (nb * ng))


def run(t, tag, cv, labpool=False):
    Z = pd.read_pickle(f'z/{tag}_{t}.pkl')
    tr, te, *_ = load(t)
    X = Z[Z.part == 'test'].set_index('row_id').loc[te.row_id]
    C = apply_cal(ten(X[['zp_' + x for x in CL]].fillna(0).values, CL), calib(t, cv))
    p, pp, S = presence(C, kappa=1500.0)
    q = np.exp(C - C.max(1, keepdims=True)) * p
    q /= q.sum(1, keepdims=True)
    R = tr[tr.label == 'real']
    H = Z[Z.part == 'H'].row_id.values
    L = tr[tr.label != 'real']
    return evidence(t, q, p, dict(R=(R, True), L=(L, False)), labpool), dict(
        p=p,
        q=q,
        L=L.label.values,
        H=np.isin(R.row_id.values, H),
        te=te.row_id.values,
        R=R.row_id.values,
        Lid=L.row_id.values,
    )


if __name__ == '__main__':
    from joblib import Parallel, delayed
    from sklearn.metrics import roc_auc_score as ra

    tag, cv = sys.argv[1:3]
    T = sys.argv[3].split(',') if len(sys.argv) > 3 else TABLES

    def f(t):
        e, i = run(t, tag, cv)
        return t, e, i

    r = Parallel(4)(delayed(f)(t) for t in T)
    pd.to_pickle({t: (e, i) for t, e, i in r}, f'hid_{tag}.pkl')
    rows = []
    for t, e, i in r:
        a = e['R'][0].sum(1)
        b = e['R'][2]
        d = e['R'][0].shape[1]
        for g in sorted(set(i['L'])):
            m = i['L'] == g
            j = int(g[1])
            auc = lambda x, y: ra(np.r_[np.ones(len(x)), np.zeros(len(y))], np.r_[x, y])
            rows.append(
                (
                    t,
                    g,
                    i['p'][j] * len(i['te']),
                    (i['p'][[1, 2, 4]].sum() * len(i['te'])),
                    e['L'][0].sum(1)[m].mean(),
                    a.mean(),
                    auc(e['L'][0].sum(1)[m], a),
                    auc(e['L'][2][m], b),
                )
            )
    D = pd.DataFrame(rows, columns=['t', 'g', 'n_g', 'n_donor', 'ev_L', 'ev_real', 'auc_cells', 'auc_g2'])
    print(D.sort_values(['g', 't']).round(3).to_string(index=False))
