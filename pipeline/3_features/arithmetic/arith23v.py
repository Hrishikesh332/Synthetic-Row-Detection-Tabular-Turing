"""T23 (and T36 through arith36v), new version (r11): all columns of arith23.py plus v_*.
Found through rows that T23 and T06 share (the same standard deviation in both; T06 has the SUM X, T23 the count n): f04 = n is the number of NON-ZERO entries (in lists with decimals: entries >= 1) of a hidden list with k >= n places, f10 = standard deviation of ALL k entries (zeros included), the sum of the list is below 50.
So for whole-number lists s = sqrt((Q - X^2/k)/(k-1)) with n positive whole numbers of sum X <= 49 and k-n zeros; n = 1: s = X/sqrt(k).  In f06 = L136 98 % of the rows of the main types obey it (n = 1: chance .2 % per k).  n = 0: every entry below 1, so s < .7072 (all released rows).
  v_lat  log P(s | n, categories) / smooth density at the same place (exact probabilities of all lists, mixture over the number of zeros, the size of the entries and 'no whole list', shares by EM per type on the reference rows)
  v_own  log P(s | n) / mean of P(s | n') over the counts n' of similar rows (a copied s that belongs to another count)
  v_dep  smooth part: log p(s | n, type) / p(s | type);  v_ln  exact density / p(s | type);  v_lp the whole log density;  v_imp s too large for n entries with sum < 50 (or n = 0 and s > .7072)
  v_z0, v_z1, v_z5, v_non  posterior: no zeros, 1-3 zeros, more zeros, no whole list;  v_dn mean signed log distance to the count that explains s best, v_d0 share of the own count among all counts
  tw_*   the row's twin among the released real rows of T06 (all categories and the sd equal, twinlib.py): log P(count | the twin's sum and sd) / P(count | table), number of twins, that probability itself, does not fit, fits
feats(R, D): every share and density from R (tw_*: also from the released real rows of T06); grid steps, zeros are constants of the released real rows (arif.Rule).  About 7 s for 11,000 rows"""

import os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from arith23 import feats_ as old_, rule

CO = dict(
    T23=dict(n='f04', s='f10', ty=('f06', 'f01', 'f02'), dec=1000),
    T36=dict(n='f10', s='f01', ty=('f05', 'f03', 'f09'), dec=100),
)
XM = 49
QM = XM * XM
NX = 44
ZS = [(0,), (1,), (2,), (3,), (4, 5), (6, 7, 8), (9, 11, 14)]
AS = (0.35, 1.5)
TH = (0.25, 0.55, 0.8, 0.93)
_T = {}


def lists(dec):
    """T[n]: components (shape a, size th, zeros z) x sd code: probability of the sd (in units of the last decimal); n positive whole numbers with sum <= 49"""
    if dec in _T:
        return _T[dec]
    from scipy.special import gammaln

    v = np.arange(1, XM + 1)
    SM = 36 * dec + 1
    T = {}
    for a in AS:
        w = np.exp(gammaln(v - 1 + a) - gammaln(a) - gammaln(v))
        f = np.zeros((XM + 1, QM + 1))
        f[0, 0] = 1.0
        for n in range(1, NX):
            g = np.zeros_like(f)
            for x, p in zip(v, w):
                g[x:, x * x :] += p * f[: XM + 1 - x, : QM + 1 - x * x]
            f = g / g.max()
            x, q = np.nonzero(f)
            p = f[x, q]
            for z in ZS:
                c = [
                    np.minimum(
                        np.rint(
                            dec * np.sqrt(np.maximum(q - x * x / (n + y), 0) / (n + y - 1)) + 1e-7
                        ).astype(int),
                        SM - 1,
                    )
                    for y in z
                    if n + y >= 2
                ]
                for th in TH:
                    pt = p * th ** (x - n * 1.0)
                    pt = pt / pt.sum()
                    o = np.zeros(SM, np.float32)
                    for ci in c:
                        o += np.bincount(ci, pt, SM).astype(np.float32) / len(c)
                    T.setdefault(n, []).append(o)
    _T[dec] = {n: np.array(o) for n, o in T.items()}
    return _T[dec]


CZ = np.array([zi for a in AS for zi in range(len(ZS)) for th in TH])


def smoother(SM, u0):
    u = np.log(np.arange(SM) + u0)
    e = np.linspace(u[0], u[-1], 900)
    i = np.searchsorted(e, u).clip(1, 899)
    d = e[1] - e[0]
    k = np.exp(-0.5 * (np.arange(-80, 81) * d / 0.13) ** 2)
    k /= k.sum()
    nc = np.convolve(np.bincount(i, minlength=900) + 0.0, k, 'same')
    return lambda p: np.convolve(np.bincount(i, p, 900), k, 'same')[i] / np.maximum(nc[i], 1e-9)


def run(F, p0, a, it=60):
    p = p0.copy()
    for _ in range(it):
        z = F * p
        z /= z.sum(1, keepdims=True) + 1e-300
        p = z.sum(0) + a * p0
        p /= p.sum()
    return p


def newfeats(t, R, D):
    c_ = CO[t]
    dc = c_['dec']
    SM = 36 * dc + 1
    u0 = 0.03 * dc
    U = rule(t)
    T = lists(dc)
    smo = smoother(SM, u0)
    dec = lambda Z: U.dec_(Z[c_['n']].values.astype(float), Z[c_['s']].values.astype(float))[:2]
    nr, kr = dec(R)
    nq, kq = dec(D)
    kr, kq = np.minimum(kr, SM - 1), np.minimum(kq, SM - 1)
    nr, nq = np.minimum(nr, NX - 1), np.minimum(nq, NX - 1)
    A, B_, C_ = c_['ty']
    st = lambda Z, c: Z[c].astype(int).astype(str)
    ty = lambda Z: (
        (st(Z, A) + '|' + st(Z, B_)).values,
        (st(Z, A) + '|' + st(Z, B_) + '|' + st(Z, C_)).values,
    )
    r1, r2 = ty(R)
    q1, q2 = ty(D)
    lam = lambda k: np.log(k + u0)
    lr, ln = lam(kr), np.log(nr + 0.7)
    hs, hn = 0.22, 0.30
    GS = np.linspace(lam(0), lam(SM - 1), 260)

    def smooth(w, t1, t2, n, k, cond=True):
        """smooth density of the sd code given n and type: kernels in log s and log n over the reference rows with weights w"""
        o = np.zeros(len(k))
        lk = lam(k)
        key = pd.Series(t2).astype(str) + '#' + (pd.Series(n).astype(str) if cond else '0')
        for kk, ii in key.groupby(key).indices.items():
            a = ii[0]
            wt = (
                w
                * (0.03 + 0.35 * (r1 == t1[a]) + 1.0 * (r2 == t2[a]))
                * (np.exp(-0.5 * ((ln - np.log(n[a] + 0.7)) / hn) ** 2) + 1e-3 if cond else 1.0)
            )
            wt = wt / wt.sum()
            de = (np.exp(-0.5 * ((GS[:, None] - lr[None]) / hs) ** 2) * wt[None]).sum(1) / (hs * 2.5066)
            de = de + 2e-3
            o[ii] = np.interp(lk[ii], GS, de) / (k[ii] + u0)
        return o

    C = len(CZ)
    own = lambda n, k: np.array([T[a][:, b] if a > 0 else np.zeros(C) for a, b in zip(n, k)])
    L = own(nr, kr)
    w = np.ones(len(nr))
    u = nr > 0
    nb = lambda n: np.digitize(n, [2, 3, 5, 9])
    zero = lambda n, k: (n == 0) * (k == 0) * 1.0
    for it in range(3):
        g = smooth(w, r1, r2, nr, kr)
        F = np.column_stack([L, g])
        F[~u, :C] = 0
        F[~u, 0] = zero(nr, kr)[~u]
        p0 = np.full(C + 1, 1 / C * 0.7)
        p0[-1] = 0.3
        p0 = run(F, p0, 10.0)
        W1 = {}
        W2 = {}
        B0 = nb(nr)
        PB = [run(F[B0 == b], p0, 25.0) for b in range(5)]
        for a in np.unique(r1):
            W1[a] = run(F[r1 == a], p0, 10.0)
        for a in np.unique(r2):
            W2[a] = run(F[r2 == a], W1[a.rsplit('|', 1)[0]], 6.0)

        def wt(t1, t2, b):
            p = W2.get(t2, W1.get(t1, p0))
            z = p * (PB[b] / np.maximum(p0, 1e-12)) ** 0.7
            return z / z.sum()

        PR = np.array([wt(a, b, c) for a, b, c in zip(r1, r2, B0)])
        w = np.clip(PR[:, -1] * g / np.maximum((F * PR).sum(1), 1e-300), 0.02, 1)
    m = len(D)
    one = np.ones(len(nr))
    gq = smooth(w, q1, q2, nq, kq)
    gm = smooth(one, q1, q2, nq, kq, False)
    ga = smooth(one, q1, q2, nq, kq)
    f = {
        k: np.zeros(m) for k in ('lat', 'own', 'dep', 'lp', 'imp', 'z0', 'z1', 'z5', 'non', 'dn', 'd0', 'ln')
    }
    lg = lambda v: np.log(np.maximum(v, 1e-12))
    key = pd.Series(q2) + '#' + pd.Series(q1)
    gt = [(kk.split('#'), ii) for kk, ii in key.groupby(key).indices.items()]
    DM = np.zeros((m, NX))
    G = np.zeros(m)
    PO = np.zeros((m, 4))
    ct = np.arange(NX)
    for n in range(1, NX):
        Tn = T[n]
        b = nb(np.array([n]))[0]
        wm = [wt(a[1], a[0], b) for a, _ in gt]
        M = np.array(wm)[:, :C].astype(np.float32) @ Tn
        for j, (_, ii) in enumerate(gt):
            DM[ii, n] = M[j][kq[ii]]
            e = ii[nq[ii] == n]
            if len(e):
                pp = wm[j]
                G[e] = smo(M[j])[kq[e]]
                Z = Tn[:, kq[e]] * pp[:C][:, None]
                PO[e] = np.column_stack(
                    [Z[CZ == 0].sum(0), Z[(CZ > 0) & (CZ < 4)].sum(0), Z[CZ >= 4].sum(0), pp[-1] * gq[e]]
                )
    own_ = DM[np.arange(m), nq]
    for j in np.flatnonzero(nq == 0):
        pp = wt(q1[j], q2[j], 0)
        own_[j] = (1 - pp[-1]) * (kq[j] == 0)
        G[j] = (1 - pp[-1]) * 0.05 / (kq[j] + u0)
        PO[j] = [own_[j], 0, 0, pp[-1] * gq[j]]
    tot = PO.sum(1)
    non = PO[:, 3]
    f['lp'] = lg(tot)
    f['lat'] = lg(tot) - lg(G + non)
    pz = PO / np.maximum(tot, 1e-300)[:, None]
    f['z0'], f['z1'], f['z5'], f['non'] = pz.T
    f['ln'] = lg(tot) - lg(gm)
    ix = {a: i for i, a in enumerate(np.unique(r1))}
    f1 = np.array([np.bincount(nr[r1 == a], minlength=NX) for a in ix])
    fa = np.bincount(nr, minlength=NX) / len(nr)
    FQ = np.array([(f1[ix[a]] + 8 * fa) / (f1[ix[a]].sum() + 8) if a in ix else fa for a in q1])
    dl = np.log(ct + 0.7)[None] - np.log(nq + 0.7)[:, None]
    q = FQ * (np.exp(-0.5 * (dl / 0.45) ** 2) + 0.02)
    q /= q.sum(1, keepdims=True)
    f['own'] = lg(own_ + non) - lg((q * DM).sum(1) + non)
    po = q * DM
    s = po.sum(1)
    ok = s > 0
    po = po / np.maximum(s, 1e-300)[:, None]
    f['dn'] = np.where(ok, (po * dl).sum(1), 0)
    f['d0'] = np.where(ok, po[np.arange(m), nq], -1)
    f['dep'] = lg(ga) - lg(gm)
    k = np.maximum(nq, 1)
    lim = np.where(nq >= 2, (50 - k) / np.sqrt(k), np.where(nq == 1, 35.0, 0.7072))
    f['imp'] = np.where(
        nq == 0, np.log(np.maximum(kq / dc, 0.01) / 0.7072).clip(-3, 3), (kq / dc > lim + 0.6 / dc) * 1.0
    )
    f['imp'] = np.where(
        (nq == 0) & (kq / dc > 0.7072 + 0.6 / dc), 1 + f['imp'], np.where(nq == 0, 0, f['imp'])
    )
    return pd.DataFrame({'v_' + a: np.asarray(b, np.float32) for a, b in f.items()})


def feats_v(t, R, D):
    R, D = R.reset_index(drop=True), D.reset_index(drop=True)
    return pd.concat([old_(t, R, D).reset_index(drop=True), newfeats(t, R, D)], axis=1).astype(np.float32)


def feats(R, D):
    from twinlib import twinfeats

    return pd.concat([feats_v('T23', R, D), twinfeats('T23', R, D)], axis=1).astype(np.float32)
