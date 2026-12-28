"""T06, new version (r11): all columns of arith06.py plus w_* and r_*.
The hidden list of a row (seen through rows shared with T23, which has the number n of non-zero entries): k places, n positive entries, k-n zeros; f09 = X = sum of the entries (always below 50), f05 = s = standard deviation of all k entries.
 w_*  whole-number lists with the zeros counted separately: exact P(s | X, type) with components (shape of the entries, n, k-n), shares by EM per type and size of the sum
      w_S log P(s | X) / smooth density, w_Sg the same against rows with similar sums (copied s), w_S0 posterior 'no whole list', w_z posterior mean of log(1 + zeros), w_n mean log n, w_1 posterior of a single entry (s = X/sqrt(k))
 r_*  lists scaled to a largest entry a = 1 (or 7) with ONE more entry and zeros: (a, X-a, 0, .., 0) -> s = sqrt((a^2+(X-a)^2-X^2/k)/(k-1)); a quarter of the rows with decimals and X in (1,2) or (7,14); and one entry of any size with zeros s = X/sqrt(k)
      r_S log evidence of this mixture against the smooth density (shares by EM per type), r_P posterior, r_2, r_3, r_4 .. the pieces for k = 2, 3, 4+, r_d signed distance of s to the nearest rule, r_in the rule could apply
 tw_*  the row's twin among the released real rows of T23 / T36 (all categories and the sd equal, twinlib.py): log P(count of the twin | sum, sd of the row) / P(count | table), number of twins, that probability itself, does not fit, fits
feats(R, D): everything fitted on the reference rows R (tw_*: also on the released real rows of the related tables); grid steps, zeros are constants"""

import os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, arith06
from arith06 import feats as old_, decode

assert hasattr(arith06, 'sumfeats'), 'old draft of arith06.py loaded: ' + arith06.__file__
SM = 3600
XM = 49
QM = XM * XM
AS = (0.35, 1.5)
NG = [(1,), (2,), (3,), (4,), (5,), (6,), (7, 8), (9, 10), (11, 12, 13), (15, 17), (20, 24), (29, 35, 41)]
ZG = [(0,), (1,), (2,), (3,), (4, 5), (6, 7, 8), (10, 13)]
_T = {}


def tables():
    if _T:
        return _T['P']
    from scipy.special import gammaln

    v = np.arange(1, XM + 1)
    gi = {n: i for i, g in enumerate(NG) for n in g}
    P = np.zeros((len(AS), len(NG), len(ZG), XM + 1, SM), np.float32)
    for ia, a in enumerate(AS):
        w = np.exp(gammaln(v - 1 + a) - gammaln(a) - gammaln(v))
        f = np.zeros((XM + 1, QM + 1))
        f[0, 0] = 1.0
        for n in range(1, 42):
            g = np.zeros_like(f)
            for x, p in zip(v, w):
                g[x:, x * x :] += p * f[: XM + 1 - x, : QM + 1 - x * x]
            f = g / g.max()
            if n not in gi:
                continue
            x, q = np.nonzero(f)
            p = f[x, q] / f.sum(1)[x]
            for iz, z in enumerate(ZG):
                for y in z:
                    k = n + y
                    if k < 2:
                        continue
                    s = np.minimum(
                        np.rint(100 * np.sqrt(np.maximum(q - x * x / k, 0) / (k - 1)) + 1e-9).astype(int),
                        SM - 1,
                    )
                    P[ia, gi[n], iz] += (
                        np.bincount(x * SM + s, p, (XM + 1) * SM).reshape(XM + 1, SM)
                        / len(NG[gi[n]])
                        / len(z)
                    )
    _T['P'] = P.reshape(-1, XM + 1, SM)
    c = [(a, g[0], np.log(np.mean(g)), np.mean(z)) for a in AS for g in NG for z in ZG]
    _T['c'] = np.array(c)
    return _T['P']


_u = np.log(np.arange(SM) + 3.0)
_e = np.linspace(_u[0], _u[-1], 700)
_i = np.searchsorted(_e, _u).clip(1, 699)
_d = _e[1] - _e[0]
_k = np.exp(-0.5 * (np.arange(-60, 61) * _d / 0.12) ** 2)
_k /= _k.sum()
_nc = np.convolve(np.bincount(_i, minlength=700) + 0.0, _k, 'same')


def smo(P):
    return np.array(
        [np.convolve(np.bincount(_i, p, 700), _k, 'same')[_i] / np.maximum(_nc[_i], 1e-9) for p in P]
    )


def run(F, p0, a, it=60):
    p = p0.copy()
    for _ in range(it):
        z = F * p
        z /= z.sum(1, keepdims=True) + 1e-300
        p = z.sum(0) + a * p0
        p /= p.sum()
    return p


def ratio_density(X, S, wt=None):
    r = np.log((S + 3.0) / (np.maximum(X, 1) + 3.0))
    rg = np.linspace(-8.5, 1.5, 201)
    wt = np.ones(len(r)) if wt is None else wt
    de = (np.exp(-0.5 * ((rg[:, None] - r[None]) / 0.22) ** 2) * wt[None]).sum(1) / (
        wt.sum() * 0.22 * 2.5066
    ) + 2e-3
    return lambda X, S: np.interp(np.log((S + 3.0) / (np.maximum(X, 1) + 3.0)), rg, de) / (S + 3.0)


def wholes(R, D):
    P = tables()
    cc = _T['c']
    C = len(P)
    tb = lambda T: np.digitize(T, [2, 4, 8, 14, 24])
    lg = lambda v: np.log(np.maximum(v, 1e-9))
    ty = lambda Z: (
        (Z.f07.astype(int).astype(str) + '|' + Z.f01.astype(int).astype(str)).values,
        (
            Z.f07.astype(int).astype(str)
            + '|'
            + Z.f01.astype(int).astype(str)
            + '|'
            + Z.f03.astype(int).astype(str)
        ).values,
    )

    def dec(Z):
        X, S = decode(R, Z)
        T = X // 100
        return X, S, T, (X % 100 == 0) & (T > 0) & (T <= XM) & (S >= 0) & (S < SM)

    X, S, T, w = dec(R)
    r1, r2 = ty(R)
    i = np.flatnonzero(w)
    L = P[:, T[i], S[i]].T.astype(float)
    g = ratio_density(X[i], S[i])
    F = np.column_stack([L, g(X[i], S[i])])
    kb = tb(T[i])
    p0 = np.r_[np.exp(-0.6 * np.arange(C) * 0), 1.0]
    p0 = np.r_[1 / (np.exp(cc[:, 2]) ** 0.7) / (1 + cc[:, 3]), 0]
    p0 /= p0.sum()
    p0 *= 0.8
    p0[-1] = 0.2
    p0 = run(F, p0, 60.0)
    PB = [run(F[kb == b], p0, 50.0) for b in range(6)]
    r1, r2 = r1[i], r2[i]
    W1 = {a: run(F[r1 == a], p0, 25.0) for a in np.unique(r1)}
    W2 = {a: run(F[r2 == a], W1[a.rsplit('|', 1)[0]], 15.0) for a in np.unique(r2)}
    XQ, SQ, TQ, wq = dec(D)
    q1, q2 = ty(D)
    m = len(D)
    f = {k: np.zeros(m) for k in ('S', 'Sg', 'S0', 'z', 'n', '1')}
    bq = tb(np.maximum(TQ, 1))
    key = pd.Series(q2) + '#' + pd.Series(bq).astype(str)
    V = np.arange(XM + 1)
    K = np.exp(-0.5 * ((np.log(V[:, None] + 1.0) - np.log(V[None] + 1.0)) / 0.35) ** 2) * (V[None] > 0)
    K /= K.sum(1, keepdims=True)
    J = []
    for kk, ii in key.groupby(key).indices.items():
        t2, b = kk.split('#')
        b = int(b)
        u = ii[wq[ii]]
        if not len(u):
            continue
        p = W2.get(t2, W1.get(t2.rsplit('|', 1)[0], p0))
        p = p * (PB[b] / np.maximum(p0, 1e-12))
        p /= p.sum()
        J.append((u, p))
    P2 = P.reshape(C, -1)
    for a0 in range(0, len(J), 40):
        BM = (
            np.array([np.where(p[:C] > 1e-4, p[:C], 0) for _, p in J[a0 : a0 + 40]], np.float32) @ P2
        ).reshape(-1, XM + 1, SM)
        for (u, p), M in zip(J[a0 : a0 + 40], BM):
            M = M.astype(float)
            t, s = TQ[u], SQ[u]
            ut, it = np.unique(t, return_inverse=True)
            G = smo(M[ut])
            N = K[ut] @ M
            gg = p[C] * g(XQ[u], s)
            a = M[t, s] + gg
            f['S'][u] = lg(a) - lg(G[it, s] + gg)
            f['Sg'][u] = lg(a) - lg(N[it, s] + gg)
            z = P[:, t, s] * np.where(p[:C] > 1e-4, p[:C], 0)[:, None] / np.maximum(a, 1e-12)
            f['S0'][u] = gg / np.maximum(a, 1e-12)
            f['z'][u] = (z * np.log1p(cc[:, 3])[:, None]).sum(0)
            f['n'][u] = (z * cc[:, 2][:, None]).sum(0)
            f['1'][u] = z[cc[:, 1] == 1].sum(0)
    q = pd.DataFrame({'w_' + a: b for a, b in f.items()})
    q.loc[~wq, 'w_S0'] = -1
    return q


KS = list(range(2, 9))
KX = list(range(2, 13))


def comps(X, S):
    """probability mass of the observed sd cell under every rule (rows x rules); X is known to +-.005"""
    x = X / 100.0
    off = np.linspace(-0.0048, 0.0048, 13)
    o = []

    def mass(a, y, ok, k):
        r = np.zeros(len(x))
        for d in off:
            yy = np.maximum(y + d, 0)
            aa = a if a is not None else 0.0
            q = aa * aa + yy * yy
            t = aa + yy
            r += np.rint(100 * np.sqrt(np.maximum(q - t * t / k, 0) / (k - 1))) == S
        return r / len(off) * ok

    for a in (1.0, 7.0):
        ok = (x > a + 0.004) & (x <= 2 * a + 0.004)
        for k in KS:
            o.append(mass(a, x - a, ok, k))
    ok = (X % 100 != 0) & (x > 0)
    for k in KX:
        o.append(mass(None, x, ok, k))
    return np.array(o).T


NC = 2 * len(KS) + len(KX)


def spikes(R, D):
    ty = lambda Z: (Z.f07.astype(int).astype(str) + '|' + Z.f01.astype(int).astype(str)).values
    X, S = decode(R, R)
    XQ, SQ = decode(R, D)
    rt = ty(R)
    qt = ty(D)
    de = lambda X: (X % 100 != 0)
    u = de(X) & (S > 0)
    g = ratio_density(X[u], S[u])
    reg = lambda X: np.where((X > 100) & (X <= 200), 0, np.where((X > 700) & (X <= 1400), 1, 2))
    E = comps(X, S)
    F = np.column_stack([E, g(X, S)])[u]
    rr = reg(X)[u]
    rk = rt[u]
    p0 = np.r_[np.full(NC, 0.5 / NC), 0.5]
    gl = [run(F[rr == j], p0, 8.0) if (rr == j).any() else p0 for j in range(3)]
    W = {
        (a, j): run(F[(rk == a) & (rr == j)], gl[j], 6.0)
        for a in np.unique(rk)
        for j in range(3)
        if ((rk == a) & (rr == j)).any()
    }
    EQ = comps(XQ, SQ)
    gq = g(XQ, SQ)
    rq = reg(XQ)
    P = np.array([W.get((a, j), gl[j]) for a, j in zip(qt, rq)])
    Z = np.column_stack([EQ, gq]) * P
    s = Z.sum(1)
    lg = lambda v: np.log(np.maximum(v, 1e-9))
    on = de(XQ) & (SQ > 0)
    a = len(KS)
    f = {}
    f['S'] = np.where(on, lg(s) - lg(gq), 0)
    f['P'] = np.where(on, 1 - Z[:, -1] / np.maximum(s, 1e-300), -0.1)
    f['2'] = (Z[:, 0] + Z[:, a]) / np.maximum(s, 1e-300) * on
    f['3'] = (Z[:, 1] + Z[:, a + 1]) / np.maximum(s, 1e-300) * on
    f['4'] = (Z[:, 2:a].sum(1) + Z[:, a + 2 : 2 * a].sum(1)) / np.maximum(s, 1e-300) * on
    f['x'] = Z[:, 2 * a : NC].sum(1) / np.maximum(s, 1e-300) * on
    x = XQ / 100.0
    A = np.where(rq == 1, 7.0, 1.0)
    y = np.clip(x - A, 0, None)
    dd = np.array(
        [SQ / 100.0 - np.sqrt(np.maximum(A * A + y * y - (A + y) ** 2 / k, 0) / (k - 1)) for k in KS]
    )
    j = np.abs(dd).argmin(0)
    f['in'] = (rq < 2) * on * 1.0
    f['d'] = np.where(
        (rq < 2) & on,
        np.sign(dd[j, np.arange(len(x))]) * np.log1p(np.minimum(np.abs(dd[j, np.arange(len(x))]), 0.5) * 50),
        -5,
    )
    mx = np.sqrt(np.maximum(A * A + y * y - (A + y) ** 2 / 2, 0))
    f['hi'] = np.where((rq < 2) & on, np.clip(SQ / 100.0 / np.maximum(mx, 0.02), 0, 2), -1)
    return pd.DataFrame({'r_' + a_: np.asarray(b, float) for a_, b in f.items()})


def feats(R, D):
    from twinlib import twinfeats

    R, D = R.reset_index(drop=True), D.reset_index(drop=True)
    return pd.concat(
        [old_(R, D).reset_index(drop=True), wholes(R, D), spikes(R, D), twinfeats('T06', R, D)], axis=1
    ).astype(np.float32)
