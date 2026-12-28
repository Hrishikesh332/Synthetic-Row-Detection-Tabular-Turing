"""Composition of the unlabelled test rows, second version: how common every generator is (over all tables) is learned from the test rows themselves (empirical Bayes) and used as the prior for 'present in this table'.
mixcv / mixz: weighted log-average of cross-split predictions (cv/) and of test posteriors (z/). python compo2.py show "n4=1" "cs=1"        prints the estimated composition
"""

import sys, os
from compo import *
from pool import CL
from common_i import load, TABLES
from sklearn.metrics import roc_auc_score as ra


def spec(s):
    return [(a.split('=')[0], float(a.split('=')[1])) for a in s.split(',')]


def lognorm(L):
    L = L - L.max(1, keepdims=True)
    return L - np.log(np.exp(L).sum(1, keepdims=True))


def mixcv(s, t):
    """-> log posterior (n x 10), source names; labelled rows left out"""
    L = 0
    n = 0
    src = None
    O = {tag: pd.read_pickle(f'cv/{tag}_{t}.pkl') for tag, _ in spec(s)}
    X = {k: np.asarray(o['src']).astype(str) for k, o in O.items()}
    out = ['L', 'test'] + ([] if all((x == 'A').any() for x in X.values()) else ['A'])
    for tag, w in spec(s):
        o, x = O[tag], X[tag]
        q = ~np.isin(x, out)
        assert src is None or (len(src) == q.sum() and (x[q] == src).all()), (t, tag)
        src = x[q]
        L = L + w * lognorm(ten(o['P'], CL)[q])
        n += w
    return lognorm(L / n), src


def zpost(tag, t):
    Z = pd.read_pickle(f'z/{tag}_{t}.pkl') if tag != 's7' else None
    if tag == 's7':
        Q = [pd.read_pickle(f'../work_g/z/s7_{t}_{s}.pkl').fillna(0) for s in ('0', '0f', '1', '1f')]
        z = [c for c in Q[0] if c.startswith('zp_')]
        Z = Q[0].copy()
        Z[z] = np.mean([q[z].values for q in Q], 0)
        cl = lambda c: 'real' if c == 'zp_real' else 'G6' if c == 'zp_G6_bl' else c[3:5]
        P = np.column_stack([Z[[c for c in z if cl(c) == k]].sum(1).values for k in ['real'] + GEN])
        L = np.log(P.clip(1e-5))
    else:
        L = ten(Z[['zp_' + x for x in CL]].fillna(0).values, CL)
    return pd.DataFrame(lognorm(L), index=pd.MultiIndex.from_arrays([Z.part.values, Z.row_id.values]))


def mixz(s, t):
    """-> log posterior of all scored rows (index: part, row_id)"""
    L = None
    n = 0
    for tag, w in spec(s):
        d = zpost(tag, t)
        d = d[~d.index.duplicated()]
        L = w * d if L is None else L + w * d.loc[L.index]
        n += w
    return pd.DataFrame(lognorm(L.values / n), index=L.index)


def calib_w(src):
    y = np.array([0 if a == 'H' else int(a[1]) for a in src])
    nb = pd.Series(src).map(pd.Series(src).value_counts()).values
    ng = pd.Series(y).map({c: len(set(src[y == c])) for c in range(10)}).values
    return y, 1 / (nb * ng)


def fitp(E, S, pin, real, kr, lo, it=80, p0=None):
    """shares for a given set S of present generators, at least `lo` (share) each; real share ~ prior with strength kr rows"""
    n = len(E)
    p = np.zeros(10)
    p[0] = real
    p[1:][S] = (1 - real) / max(S.sum(), 1)
    for _ in range(it):
        R = E * p
        R /= R.sum(1, keepdims=True)
        c = R.sum(0)
        q = c.copy()
        q[0] = (c[0] + kr * real) / (n + kr)
        g = c[1:] / max(c[1:].sum(), 1e-9) * (1 - q[0])
        sm = S & (g < lo)
        if sm.any():
            big = S & ~sm
            rest = max(1 - q[0] - lo * sm.sum(), 1e-6)
            g[sm] = lo
            g[big] = g[big] / max(g[big].sum(), 1e-9) * rest if big.any() else g[big]
        g[~S] = 0
        q[1:] = g
        q /= q.sum()
        if np.abs(q - p).max() < 1e-6:
            p = q
            break
        p = q
    l = (
        np.log((E * p).sum(1) + 1e-300).sum()
        + kr * real * np.log(p[0])
        + kr * (1 - real) * np.log(max(1 - p[0], 1e-9))
    )
    return p, l + (np.log(pin[S]).sum() + np.log(1 - pin[~S]).sum())


def presence2(LR, pin, real=0.78, kr=None, floor=25, temper=1.0, sweeps=4):
    """greedy search over sets of present generators; returns shares averaged over the visited sets (weights = posterior), probability of presence, best set. temper < 1 flattens the likelihood (rows are not independent evidence)"""
    n = len(LR)
    E = np.exp(LR - LR.max(1, keepdims=True))
    lo = min(floor, 0.25 * 0.22 * n) / n
    kr = 3.0 * n if kr is None else kr
    seen = {}

    def get(S):
        k = S.tobytes()
        if k not in seen:
            p, l = fitp(E, S, pin, real, kr, lo)
            seen[k] = (S.copy(), p, l)
        return seen[k]

    p0, _ = fitp(E, np.ones(9, bool), np.full(9, 0.5), real, kr, 1e-6)
    S = p0[1:] >= 0.6 * lo
    if not S.any():
        S[p0[1:].argmax()] = True
    mx = max(int((1 - real) / lo * 0.95), 1)
    if S.sum() > mx:
        S = np.isin(np.arange(9), np.argsort(-p0[1:])[:mx])
    cur = get(S)
    for _ in range(sweeps):
        best = cur
        for i in range(9):
            Z = cur[0].copy()
            Z[i] = ~Z[i]
            if Z.any() and Z.sum() <= mx:
                c = get(Z)
                if c[2] > best[2]:
                    best = c
        if best is cur:
            break
        cur = best
    for i in range(9):
        Z = cur[0].copy()
        Z[i] = ~Z[i]
        if Z.any() and Z.sum() <= mx:
            get(Z)
    l = np.array([v[2] for v in seen.values()])
    w = np.exp(temper * (l - l.max()))
    w /= w.sum()
    p = sum(a * v[1] for a, v in zip(w, seen.values()))
    pp = sum(a * v[0].astype(float) for a, v in zip(w, seen.values()))
    return p, pp, cur[0]


def eb(LRs, rounds=4, verbose=False, **k):
    """prior probability of presence per generator, learned over the tables"""
    pin = np.full(9, 0.6)
    for r in range(rounds):
        o = [presence2(L, pin, **k) for L in LRs]
        new = (np.sum([x[1] for x in o], 0) + 1.0) / (len(LRs) + 2.0)
        d = np.abs(new - pin).max()
        pin = new
        if verbose:
            print('round', r, 'presence prior', dict(zip(GEN, pin.round(2))), flush=True)
        if d < 0.01:
            break
    return pin, o


def syn_score(C, pp, eps):
    L = C - C[:, :1]
    w = np.maximum(pp, eps)
    return np.log((np.exp(L[:, 1:].clip(-40, 40)) * w).sum(1))


def att_score(C, p, eps):
    pi = np.maximum(p[1:] / max(p[1:].sum(), 1e-9), eps)
    E = np.exp((C - C.max(1, keepdims=True))[:, 1:]) + 1e-300
    return np.stack(
        [
            np.log(E[:, j])
            - np.log((E[:, [i for i in range(9) if i != j]] * pi[[i for i in range(9) if i != j]]).sum(1))
            for j in range(9)
        ],
        1,
    )


if __name__ == '__main__':
    zs, cs = sys.argv[2], sys.argv[3]
    T = [t for t in TABLES if all(os.path.exists(f'cv/{a}_{t}.pkl') for a, _ in spec(cs))]
    X = []
    for t in T:
        LP, src = mixcv(cs, t)
        y, w = calib_w(src)
        c = fit_cal(LP, y, w)
        L = mixz(zs, t)
        X.append(apply_cal(L.loc['test'].values, c))
    pin, o = eb(X, verbose=True)
    print('table  n | real | rows per generator (probability of presence)')
    for t, x, (p, pp, S) in zip(T, X, o):
        lab = set(load(t)[0].label)
        print(
            t,
            '%5d | %.2f |' % (len(x), p[0]),
            ' '.join(
                f"{p[1+i]*len(x):5.0f}({pp[i]:.1f}){'*' if g in lab else ' '}" for i, g in enumerate(GEN)
            ),
        )
    print('present pairs %.0f' % sum(x[1].sum() for x in o))
