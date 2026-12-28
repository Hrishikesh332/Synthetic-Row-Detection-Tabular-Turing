"""T23 (and T36 through arith36): f04 (f10) = count n, f10 (f01) = standard deviation s of n whole numbers.  Columns of the built-in part of arif.py (same names) plus
  c_*  the same evidence with a mixture that depends on the categories: true count = n / another whole count (2n, 3n, 5, ..) / no whole numbers, shares by a logistic model of all categories (fitted on the reference rows)
  d_*  donor counts: which count N' does the standard deviation alone belong to (posterior over N' = 2 .. 40), how far is it from the row's own n
feats(R, D) with every fitted part from R; grid steps, zeros are constants of the released real rows (arif.Rule)"""

import numpy as np, pandas as pd

MS = np.arange(2, 41)
_U = {}


def rule(t):
    if t not in _U:
        import arif

        _U[t] = arif.Rule(t)
    return _U[t]


def lattice(U, k):
    """possible / chance for every count of MS (rows x counts); k = standard deviation in units of the last decimal"""
    o = np.zeros((len(k), len(MS)))
    for j, m in enumerate(MS):
        c, p = U.cp(k, np.full(len(k), m))
        o[:, j] = c / p
    return o


def softfit(Q, Z, pen=0.35, it=120):
    """shares of the components of a mixture (likelihoods Q, rows x comps) as a multinomial logistic model of the one-hot categories Z; last component = reference"""
    from scipy.optimize import minimize

    n, d = Z.shape
    K = Q.shape[1]

    def f(b):
        B = b.reshape(K - 1, d)
        E = np.c_[Z @ B.T, np.zeros(n)]
        E -= E.max(1, keepdims=True)
        W = np.exp(E)
        W /= W.sum(1, keepdims=True)
        L = (W * Q).sum(1)
        P = W * Q / L[:, None]
        g = ((P - W)[:, : K - 1]).T @ Z
        r = B.copy()
        r[:, 0] *= 0.05
        return -np.log(L).sum() + pen * (B * r).sum() / 1, -(g).ravel() + 2 * pen * r.ravel()

    b = minimize(f, np.zeros((K - 1) * d), jac=True, method='L-BFGS-B', options=dict(maxiter=it)).x.reshape(
        K - 1, d
    )

    def pred(Z2):
        E = np.c_[Z2 @ b.T, np.zeros(len(Z2))]
        E -= E.max(1, keepdims=True)
        W = np.exp(E)
        return W / W.sum(1, keepdims=True)

    return pred


def feats_(t, R, D):
    import arif

    U = rule(t)
    cols = list(R.columns)
    num = [U.d['n'], U.d['s']]
    isn = np.array([c in num for c in cols])
    XR, XQ = R.values.astype(float), D[cols].values.astype(float)
    F = arif.feats(U, XR, XQ, cols, isn)
    F.columns = [c[4:] for c in F.columns]
    a, b = cols.index(num[0]), cols.index(num[1])
    nr, kr, _ = U.dec_(XR[:, a], XR[:, b])
    nq, kq, _ = U.dec_(XQ[:, a], XQ[:, b])
    Ar, Aq = lattice(U, kr), lattice(U, kq)
    lm = np.log(MS)

    def oth(n, A, p):
        h = np.clip(n, 1, 40)
        W = p[0][None] * np.exp(-0.5 * ((lm[None] - np.log(2 * h)[:, None]) / 0.05) ** 2) + p[1]
        W = W * (MS[None] != n[:, None])
        W /= W.sum(1, keepdims=True)
        return (A * W).sum(1)

    base = 1 / MS**1.0
    base /= base.sum()
    pr = (np.array([0.6]), base)
    own = lambda n, A: np.where(
        (n >= 2) & (n <= 40), A[np.arange(len(n)), np.clip(n - 2, 0, len(MS) - 1)], 0.0
    )
    for _ in range(4):
        o = oth(nr, Ar, pr)
        u = (kr > 0) & (nr >= 1) & (own(nr, Ar) == 0)
        W = pr[1] * Ar[u]
        r = W / (W.sum(1, keepdims=True) + 1.0)
        g = np.exp(-0.5 * ((lm[:, None] - lm[None]) / 0.12) ** 2)
        g /= g.sum(0)
        q = g @ r.sum(0) + 3 * base
        pr = (pr[0], q / q.sum())
    nb = lambda n: np.column_stack(
        [n == 0, n == 1, n == 2, n == 3, (n >= 4) & (n <= 5), (n >= 6) & (n <= 9), n >= 10]
    ).astype(float)
    C = [(j, np.unique(XR[:, j])) for j in range(len(cols)) if not isn[j]]
    enc = lambda X, n: np.hstack(
        [np.ones((len(X), 1)), nb(n)] + [(X[:, [j]] == v[None]).astype(float) for j, v in C]
    )
    Q = lambda n, A: np.column_stack([own(n, A), oth(n, A, pr), np.ones(len(n))])
    u = kr > 0
    Qr, Qq = Q(nr, Ar), Q(nq, Aq)
    f = softfit(Qr[u], enc(XR, nr)[u])
    W = f(enc(XQ, nq))
    L = (W * Qq).sum(1)
    z = kq <= 0
    lg = lambda v: np.log(np.maximum(v, 1e-3))
    F['c_lr'] = np.where(z, 0, lg(L))
    F['c_w1'], F['c_w2'], F['c_w3'] = W.T
    F['c_p1'], F['c_p2'], F['c_p3'] = np.where(z, -0.1, (W * Qq / L[:, None]).T)
    F['c_miss'] = np.where(z | (Qq[:, 0] > 0), 0, W[:, 0] * 3)
    p0 = np.bincount(np.clip(nr[kr > 0], 0, 41), minlength=42)[2:41] + 0.5
    g = np.exp(-0.5 * ((lm[:, None] - lm[None]) / 0.12) ** 2)
    g /= g.sum(0)
    p0 = g @ p0
    p0 /= p0.sum()
    P = Aq * p0
    s = P.sum(1)
    fr = 0.35
    h = np.log(np.clip(nq, 1, 45))[:, None]
    q = P / (s + fr)[:, None]
    q0 = P / (s + 1e-9)[:, None]
    F['d_lat'] = lg(s)
    F['d_own'] = np.where((nq >= 2) & (nq <= 40), q[np.arange(len(nq)), np.clip(nq - 2, 0, len(MS) - 1)], 0)
    F['d_abs'] = np.where(s > 0, (q0 * np.minimum(np.abs(lm - h), 3)).sum(1), 3.5)
    F['d_sig'] = np.where(s > 0, (q0 * np.clip(lm - h, -3, 3)).sum(1), 0)
    F['d_free'] = fr / (s + fr)
    F['d_log'] = np.where(s > 0, (q0 * lm).sum(1), 0)
    ok = Aq > 0
    d = np.where(ok, np.abs(lm - h), 9.0)
    j = d.argmin(1)
    F['d_near'] = np.where(ok.any(1), np.clip((lm - h)[np.arange(len(nq)), j], -3, 3), 4)
    for c in ('d_own', 'd_abs', 'd_sig', 'd_near', 'd_lat', 'd_log'):
        F.loc[z, c] = -5.0
    return F.astype(np.float32)


def feats(R, D):
    return feats_('T23', R, D)
