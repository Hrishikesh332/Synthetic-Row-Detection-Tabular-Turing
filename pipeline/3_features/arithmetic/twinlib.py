"""Rows that T23, T36 and T06 share (cut from the same data set, see sibf.py): the count n of T23 / T36 against the SUM X of T06.  A row of one table with a candidate twin (all categories and the standard deviation equal) among the RELEASED REAL rows of the other table
must have a count that fits to the twin's sum: a list with n non-zero whole numbers of sum X and this standard deviation has to exist (lists with decimals: n <= X, n = 0 only for X < 1, n = 1 for X < 2).  A copy whose count and standard deviation come from different rows keeps the twin but breaks this link.
twinfeats(t, R, D) -> tw_l log (P(count | sum and sd of the twin) / P(count | table)), tw_m log(1 + number of twins), tw_p that probability (-.2 without a twin), tw_x the best twin's, tw_bad / tw_ok a twin whose numbers do not fit / fit; t = T06, T23 or T36.  Uses only the released real rows of the competition files (load), the label maps out/rfam/*.pkl and the reference rows R; no test rows, no ids, no order."""

import os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, arith06
from common_i import load

assert hasattr(arith06, 'sumfeats'), 'old draft of arith06.py loaded: ' + arith06.__file__
XM = 49
QM = XM * XM
NX = 44
ZP = np.r_[0.5, 0.14, 0.08, 0.06, 0.05, 0.04, 0.03, 0.02, 0.02, 0.02, 0.01, 0.01, 0.01, 0.005, 0.005]
_L = {}
_F = {}
CO = dict(
    T23=dict(n='f04', s='f10', dec=1000, flag=('f06', 'L136')),
    T36=dict(n='f10', s='f01', dec=100, flag=('f05', 'L409')),
    T06=dict(x='f09', s='f05', dec=100, flag=('f07', 'L299')),
)
MERGE = {
    ('T06', 'f06'): {'L918': 'L_RARE'},
    ('T36', 'f08'): {'L606': 'L_RARE', 'L618': 'L_RARE'},
    ('T23', 'f07'): {'L824': 'L_RARE'},
}


def released(t):
    if t not in _L:
        tr = load(t)[0]
        _L[t] = tr[tr.label == 'real'].reset_index(drop=True)
    return _L[t]


def numbers(t, Z):
    """(count or 100 * sum, sd in units of the last decimal)"""
    if t == 'T06':
        return arith06.decode(released(t), Z)
    from arith23 import rule

    U = rule(t)
    return U.dec_(Z[CO[t]['n']].values.astype(float), Z[CO[t]['s']].values.astype(float))[:2]


def codebook(t, R):
    """category codes of an export -> labels of the released file: votes of the reference rows whose pair of numbers is unique among the released real rows"""
    S = released(t)
    num = [c for c in R.columns if pd.api.types.is_numeric_dtype(S[c])]
    cat = [c for c in R.columns if c not in num]
    if len(R) and not pd.api.types.is_numeric_dtype(R[cat[0]]):
        return {c: None for c in cat}
    ky = lambda Z: pd.Series(list(map(tuple, np.round(Z[num].values.astype(float), 4))))
    a, b = ky(S), ky(R)
    u = ~a.duplicated(keep=False)
    d = dict(zip(a[u], S.index[u]))
    j = b.map(d)
    ok = j.notna().values
    J = S.loc[j[ok].astype(int)]
    o = {}
    for c in cat:
        T = pd.crosstab(R[c].astype(int).values[ok], J[c].values)
        o[c] = {int(i): T.columns[v.argmax()] for i, v in zip(T.index, T.values)}
    return o


def linkmap(t, u):
    """columns and labels of t -> columns and labels of u:  {column of t: (column of u, {label: label})}, many-to-one maps only in the direction in which they are functions"""
    a, b = sorted((t, u))
    f = {('T06', 'T23'): 'T06_T23', ('T06', 'T36'): 'T06_T36', ('T23', 'T36'): 'T23_T36'}[a, b]
    M = pd.read_pickle(f'out/rfam/{f}.pkl')
    o = []
    for p, q, d, *_ in M['cat']:
        m = d['map']
        o.append((p, q, m, d['dir']))
    return a, b, o


def keys(t, LT, u):
    """common key of the rows of t (labels) and of the released rows of u"""
    a, b, o = linkmap(t, u)
    U = released(u)
    kt, ku = [], []
    for p, q, m, di in o:
        first, second = (LT[p], U[q]) if t == a else (U[p], LT[q])
        mg = lambda tb, c, s: s.astype(str).replace(MERGE.get((tb, c), {}))
        if di == 'w2v':
            x, y = mg(a, p, first), mg(a, p, second.astype(str).map(m).fillna('?'))
        else:
            x, y = mg(b, q, first.astype(str).map(m).fillna('?')), mg(b, q, second)
        kt.append((x if t == a else y).values)
        ku.append((y if t == a else x).values)
    j = lambda v: np.array(['|'.join(r) for r in np.column_stack(v).astype(str)])
    return j(kt), j(ku)


def F():
    if not _F:
        from scipy.special import gammaln

        v = np.arange(1, XM + 1)
        w = np.exp(gammaln(v - 1 + 0.8) - gammaln(0.8) - gammaln(v))
        f = np.zeros((XM + 1, QM + 1))
        f[0, 0] = 1.0
        o = np.zeros((NX, XM + 1, QM + 1), np.float32)
        for n in range(1, NX):
            g = np.zeros_like(f)
            for x, p in zip(v, w):
                g[x:, x * x :] += p * f[: XM + 1 - x, : QM + 1 - x * x]
            f = g / g.max()
            o[n] = f / np.maximum(f.sum(1, keepdims=True), 1e-300)
        _F[0] = o
    return _F[0]


_C = {}


def fit_n(X, k, dec):
    """P(n | sum X (whole), sd code k) over n = 0..43 for one combination; None when no whole list fits"""
    if (X, k, dec) in _C:
        return _C[X, k, dec]
    f = F()
    s = k / dec
    r = np.zeros(NX)
    if X == 0:
        r[0] = 1.0 if k == 0 else 0.0
    else:
        for z, p in enumerate(ZP):
            n = np.arange(1, min(NX, X + 1))
            kk = n + z
            u = kk >= 2
            n, kk = n[u], kk[u]
            if not len(n):
                continue
            q = np.rint((s * s * kk * (kk - 1) + X * X) / kk)
            for d in (-1, 0, 1):
                qq = (q + d).astype(int)
                ok = (qq >= 0) & (qq <= QM)
                v = np.sqrt(np.maximum(qq - X * X / kk, 0) / (kk - 1))
                hit = ok & (np.rint(dec * v + 1e-7).astype(int) == k)
                r[n[hit]] += p * f[n[hit], X, qq[hit]]
        r /= np.arange(NX).clip(1) ** 0.6
    r = r / r.sum() if r.sum() > 0 else None
    _C[X, k, dec] = r
    return r


def pn(X100, k, dec, lk):
    """P(n) for a twin with sum X100/100 and sd code k; lists with decimals: rule n <= X and the pairs lk of linked reference rows (log X, log s, n)"""
    if X100 % 100 == 0:
        r = fit_n(int(X100 // 100), int(k), dec)
        if r is not None:
            return 0.97 * r + 0.03 / NX
    x = X100 / 100.0
    r = np.full(NX, 0.002)
    if x < 0.995:
        r[0] += 1
    elif x < 1.995:
        r[1] += 1
        r[0] += 0.05
    else:
        m = int(min(x + 0.01, NX - 1))
        r[1 : m + 1] += 0.6 / np.arange(1, m + 1) ** 0.5 / np.sum(1 / np.arange(1, m + 1) ** 0.5)
        if len(lk):
            w = np.exp(
                -0.5 * ((lk[:, 0] - np.log(x)) / 0.25) ** 2
                - 0.5 * ((lk[:, 1] - np.log(k / dec + 0.05)) / 0.35) ** 2
            )
            r += 2 * np.bincount(lk[:, 2].astype(int), w, NX) / (w.sum() + 1.0)
    return r / r.sum()


def twinfeats(t, R, D):
    R, D = R.reset_index(drop=True), D.reset_index(drop=True)
    cb = codebook(t, R)
    lab = lambda Z: {
        c: (Z[c].astype(str) if m is None else Z[c].astype(int).map(m).fillna('?')) for c, m in cb.items()
    }
    LR, LD = lab(R), lab(D)
    m = len(D)
    out = {}
    a_ = np.zeros((m, 0))
    others = ('T06',) if t != 'T06' else ('T23', 'T36')
    vr, sr = numbers(t, R)
    vd, sd = numbers(t, D)
    dt = CO[t]['dec']
    P1 = np.zeros(m)
    PX = np.zeros(m)
    Q0 = np.zeros(m)
    cnt = np.zeros(m)
    for u in others:
        kr, ku = keys(t, LR, u)
        kd, _ = keys(t, LD, u)
        vu, su = numbers(u, released(u))
        du = CO[u]['dec']
        dc = max(dt, du)
        idx = {}
        for i, (a, s) in enumerate(zip(ku, su)):
            idx.setdefault((a, int(np.floor(s / (du / 100) + 0.5)) if du > 100 else int(s)), []).append(i)

        def cand(key, s):
            if dt > 100:
                v = [int(np.floor(s / 10 + 0.5))] + ([int(s // 10)] if s % 10 == 5 else [])
            else:
                v = [int(s)]
            return [i for a in v for i in idx.get((key, a), [])]

        nx = lambda v, s, i: (
            (int(v), int(vu[i]), int(s) if dt >= du else int(su[i]))
            if t != 'T06'
            else (int(vu[i]), int(v), int(su[i]) if du >= dt else int(s))
        )
        lk = []
        for i in range(len(R)):
            for j in cand(kr[i], sr[i]):
                n, x, k = nx(vr[i], sr[i], j)
                if x % 100 and x >= 200 and n < NX:
                    lk.append((np.log(x / 100.0), np.log(k / dc + 0.05), n))
        lk = np.array(lk) if lk else np.zeros((0, 3))
        base = np.bincount(np.minimum(vr if t != 'T06' else vu, NX - 1), minlength=NX) + 0.5
        base = base / base.sum()
        memo = {}
        lg = np.log(np.arange(NX) + 0.7)
        for i in range(m):
            c = cand(kd[i], sd[i])
            for j in c:
                n, x, k = nx(vd[i], sd[i], j)
                n = min(n, NX - 1)
                g = (x, k)
                p = memo.get(g)
                if p is None:
                    p = memo[g] = pn(x, k, dc, lk)
                q = base * (np.exp(-0.5 * ((lg - lg[n]) / 0.6) ** 2) + 0.05)
                q /= q.sum()
                cnt[i] += 1
                P1[i] += p[n]
                PX[i] = max(PX[i], p[n])
                Q0[i] += q[n]
    has = cnt > 0
    c = np.maximum(cnt, 1)
    P1 /= c
    Q0 /= c
    return pd.DataFrame(
        dict(
            tw_l=np.where(has, np.log(P1 + 0.004) - np.log(Q0 + 0.004), 0),
            tw_m=np.log1p(cnt),
            tw_p=np.where(has, P1, -0.2),
            tw_x=np.where(has, PX, -0.2),
            tw_bad=np.where(has, PX < 0.01, 0),
            tw_ok=np.where(has, PX >= 0.1, 0),
        )
    ).astype(np.float32)
