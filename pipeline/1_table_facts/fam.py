"""Exact column maps and shared rows of two tables of one family.
1 start from an exactly mapped number column (exmap.py)  2 row pairs that agree on a rare value of it  3 for every other pair of number columns: does an exact straight line hold for a share of the linked pairs (RANSAC)? for categorical columns: is there a
relabelling under which linked pairs agree?  4 join on everything, count pairs of rows that agree on all matched columns; control: the same with rows linked through the next value.
python fam.py t-u,...  -> out/fam/{t}_{u}.pkl"""

import sys
from link import *
from scipy.optimize import linear_sum_assignment as lsa


def lineup(x, y, seed=0, trials=6000):
    """exact line x = r*y + c over linked values; returns r, c, number of linked pairs on it"""
    rs = np.random.RandomState(seed)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    n = len(x)
    if n < 8 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    sx, sy = np.ptp(np.quantile(x, [0.05, 0.95])) + 1e-9, np.ptp(np.quantile(y, [0.05, 0.95])) + 1e-9
    i, j = rs.randint(n, size=(2, trials))
    dy = y[i] - y[j]
    k = np.abs(dy) > 0.05 * sy
    i, j, dy = i[k], j[k], dy[k]
    if not len(i):
        return None
    r = (x[i] - x[j]) / dy
    c = x[i] - r * y[i]
    k = (np.abs(r) > 0.25 * sx / sy) & (np.abs(r) < 4 * sx / sy)
    r, c = r[k], c[k]
    if not len(r):
        return None
    s = rs.permutation(n)[:1500]
    H = np.zeros(len(r), int)
    for a in range(0, len(r), 500):
        z = y[s][None] * r[a : a + 500, None] + c[a : a + 500, None]
        H[a : a + 500] = (np.abs(z - x[s][None]) < tolr(z)).sum(1)
    b = np.argsort(-H)[:5]
    best = (0, 0, 0)
    for q in b:
        a_, c_ = r[q], c[q]
        for _ in range(3):
            z = y * a_ + c_
            h = np.abs(z - x) < tolr(z) * 1.5
            if h.sum() < 3 or np.ptp(y[h]) == 0:
                break
            a_, c_ = np.polyfit(y[h], x[h], 1)
        z = y * a_ + c_
        m = int((np.abs(z - x) < tolr(z)).sum())
        best = max(best, (m, a_, c_))
    return best[1], best[2], best[0]


def chance(x, y, r, c, nt, nu, I, J):
    """expected number of the linked pairs on this line if they were random pairs: from permuted partners"""
    rs = np.random.RandomState(1)
    return np.mean(
        [(np.abs(y[J[rs.permutation(len(J))]] * r + c - x[I]) < tolr(x[I])).sum() for _ in range(5)]
    )


def relabel(v, w):
    """best one-to-one relabelling of w to v over linked pairs, and the share of agreeing pairs"""
    M = pd.crosstab(v, w)
    i, j = lsa(-M.values)
    return {M.columns[b]: M.index[a] for a, b in zip(i, j)}, M.values[i, j].sum() / M.values.sum()


def one(t, u, verbose=True):
    D = pd.read_pickle('out/exmap.pkl')
    A, F1, n1, c1 = rows(t, 'real')
    B, F2, n2, c2 = rows(u, 'real')
    d = (
        D[(((D.t == t) & (D.u == u)) | ((D.t == u) & (D.u == t))) & (D.gain > 0.04)]
        .sort_values('gain', ascending=False)
        .head(5)
    )
    best = None
    for e in d.itertuples():
        a, b, r, c = (e.a, e.b, e.r, e.c) if e.t == t else (e.b, e.a, 1 / e.r, -e.c / e.r)
        x, y = A[a].values, B[b].values
        I, J, _ = pairs_on(x, y, r, c)
        f = pd.Series(x).map(pd.Series(x).value_counts()).values
        g = pd.Series(y).map(pd.Series(y).value_counts()).values
        w = f[I] * g[J]
        k = w <= np.quantile(w, 0.7) if len(I) > 300 else np.ones(len(I), bool)
        k &= w <= 60
        I, J = I[k], J[k]
        if len(I) < 10:
            continue
        o = np.random.RandomState(0).permutation(len(I))[:6000]
        I, J = I[o], J[o]
        N = []
        for p in n1:
            for q in n2:
                if p == a or q == b:
                    continue
                l = lineup(A[p].values[I], B[q].values[J])
                if l and l[2] >= max(6, 0.01 * len(I)):
                    ex = chance(A[p].values, B[q].values, l[0], l[1], len(A), len(B), I, J)
                    N.append((l[2] - ex - 3 * np.sqrt(ex + 1), l[2], ex, p, q, l[0], l[1]))
        N.sort(reverse=True)
        s = sum(x[0] for x in N[:5] if x[0] > 0)
        if best is None or s > best[0]:
            best = (s, (a, b, r, c), N, I, J)
    if best is None:
        return f'== {t} {u}: nothing to start from'
    _, st, N, I, J = best
    P = [(st[0], st[1], st[2], st[3])]
    ua, ub = {st[0]}, {st[1]}
    txt = []
    for x in N:
        if x[0] <= 3 or x[3] in ua or x[4] in ub:
            continue
        ua.add(x[3])
        ub.add(x[4])
        P.append((x[3], x[4], x[5], x[6]))
        txt.append(f'{x[3]}<-{x[4]} {x[1]}/{x[2]:.0f} r {x[5]:.4f}')
    C = []
    if c1 and c2:
        S = np.zeros(len(I))
        for p, q, r, c in P[1:]:
            z = B[q].values[J] * r + c
            S += np.abs(z - A[p].values[I]) < tolr(z)
        k = S >= min(2, len(P) - 1) if (S >= 2).sum() >= 40 else S >= 1
        if k.sum() >= 15:
            V = np.zeros((len(c1), len(c2)))
            L = {}
            for i, p in enumerate(c1):
                for j, q in enumerate(c2):
                    v, w = A[p].astype(str).values[I[k]], B[q].astype(str).values[J[k]]
                    m, s = relabel(v, w)
                    w0 = w[np.random.RandomState(0).permutation(len(w))]
                    s0 = pd.Series(w0).map(m).eq(pd.Series(v)).mean()
                    V[i, j] = s - s0 + 0.02 * s
                    L[p, q] = (m, s, s0)
            i, j = lsa(-V)
            C = [(c1[a], c2[b], *L[c1[a], c2[b]]) for a, b in zip(i, j) if V[a, b] > 0.08]
    M = dict(t=t, u=u, num=P, cat=C)
    I2, J2, _ = pairs_on(A[st[0]].values, B[st[1]].values, st[2], st[3])
    K = len(P) - 1 + len(C)

    def count(I, J):
        s = np.zeros(len(I), int)
        for p, q, r, c in P[1:]:
            z = B[q].values[J] * r + c
            s += np.abs(z - A[p].values[I]) < tolr(z) * 1.5
        for p, q, m, *_ in C:
            s += B[q].astype(str).map(m).values[J] == A[p].astype(str).values[I]
        return s

    s = count(I2, J2)
    ctl = []
    for h in (1, -1):
        Ic, Jc, _ = pairs_on(A[st[0]].values, B[st[1]].values, st[2], st[3], h)
        ctl.append(np.bincount(count(Ic, Jc), minlength=K + 1) * len(I2) / max(len(Ic), 1))
    n_ = np.bincount(s, minlength=K + 1)
    full = s >= max(1, K - (1 if K > 3 else 0))
    M['shared_t'] = np.unique(I2[full])
    M['shared_u'] = np.unique(J2[full])
    os.makedirs('out/fam', exist_ok=True)
    pd.to_pickle(M, f'out/fam/{t}_{u}.pkl')
    return f"== {t} ({len(A)}) - {u} ({len(B)}): start {st[0]}<-{st[1]}; exact numbers {len(P)} of {len(n1)}/{len(n2)}: {' '.join(txt)}\n   categorical {' '.join(f'{p}<-{q} {s_:.2f}({s0:.2f})' for p,q,m,s_,s0 in C)}\n   pairs by number of agreeing further columns {n_.tolist()} control {np.mean(ctl,0).round(1).tolist()} | rows of {t} found in {u}: {len(M['shared_t'])} ({len(M['shared_t'])/len(A):.0%}), rows of {u} in {t}: {len(M['shared_u'])} ({len(M['shared_u'])/len(B):.0%})"


if __name__ == '__main__':
    P = [p.split('-') for p in sys.argv[1].split(',')]
    for s in Parallel(10)(delayed(one)(t, u) for t, u in P):
        print(s, flush=True)
