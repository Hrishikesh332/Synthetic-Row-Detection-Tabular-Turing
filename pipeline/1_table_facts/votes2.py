"""votescan with rare rows only: a row votes only if its two values occur together at most twice in its own table, so a peak can only come from shared original rows (or a grid effect), not from frequent combinations.
PART=i/n python votes2.py WORKERS [t-u,...]  -> out/votes2_{i}_{n}.pkl"""

import sys, itertools, time
from votescan import *
import votescan as V


def rare(k1, k2, mx=2):
    f = np.isfinite(k1) & np.isfinite(k2)
    key = pd.Series(np.where(f, k1 * 1e7 + k2, np.nan))
    c = key.map(key.value_counts()).fillna(99).values
    return c <= mx


def vote2(t, u, nmax=2600, seed=0, ncol=7, allc=False):
    A, B = V.P[t], V.P[u]
    C = cand(A, B)
    if len(C) < 2:
        return None
    rs = np.random.RandomState(seed)
    C = sorted(C, key=lambda c: c[0])[: ncol * 3]
    use = []
    for c in C:
        if sum(c[1] == x[1] for x in use) < 2 and sum(c[2] == x[2] for x in use) < 2:
            use.append(c)
    use = use[:ncol]
    out = []
    for c1, c2 in itertools.combinations(use, 2):
        if c1[1] == c2[1] or c1[2] == c2[2]:
            continue
        ra = np.where(rare(A[c1[1]][0], A[c2[1]][0]))[0]
        rb = np.where(rare(B[c1[2]][0], B[c2[2]][0]))[0]
        if len(ra) < 60 or len(rb) < 60:
            continue
        ia, ib = rs.permutation(ra)[:nmax], rs.permutation(rb)[:nmax]
        E = []
        ms = None
        for e, a, b, fa, fb, d, iqr, cell in (c1, c2):
            x = (A[a][0][ia] * fa).astype(np.float32)
            y = (B[b][0][ib] * fb).astype(np.float32)
            W = max(0.10 * iqr, 4 * cell)
            D = x[:, None] - y[None] - np.float32(d)
            m = np.abs(D) <= W
            ms = m if ms is None else ms & m
            E.append((D, cell, W))
        n = int(ms.sum())
        if n < 20:
            continue
        Z = [np.floor((D[ms] + W) / cell + 0.5).astype(np.int64) for D, cell, W in E]
        h = int(Z[1].max() + 1)
        key = Z[0] * h + Z[1]
        v, ct = np.unique(key, return_counts=True)
        p1 = np.bincount(Z[0]) / n
        p2 = np.bincount(Z[1]) / n
        ex = np.maximum(n * p1[v // h] * p2[v % h], 0.3)
        z = (ct - ex) / np.sqrt(ex + 1)
        i = z.argmax()
        a_, b_ = v // h, v % h
        far = (np.abs(a_ - a_[i]) > 2) | (np.abs(b_ - b_[i]) > 2)
        m2 = ct[far].max() if far.any() else 0
        z2 = (ct[i] - m2) / np.sqrt(m2 + 1)
        r, k = np.where(ms)
        hit = key == v[i]
        du = min(len(np.unique(r[hit])), len(np.unique(k[hit])))
        d1 = float(np.median(E[0][0][ms][hit]) + c1[5])
        d2 = float(np.median(E[1][0][ms][hit]) + c2[5])
        out.append((float(z2), int(ct[i]), float(m2), du, len(ia), len(ib), c1[1:5] + (d1,), c2[1:5] + (d2,)))
    if not out:
        return None
    out.sort(key=lambda x: -x[0])
    return out if allc else out[:3]


def job(L):
    T = sorted({x for p in L for x in p})
    V.P = {t: prep(t) for t in T}
    return [(t, u, vote2(t, u)) for t, u in L]


if __name__ == '__main__':
    L = (
        [tuple(x.split('-')) for x in sys.argv[2].split(',')]
        if len(sys.argv) > 2
        else list(itertools.combinations(TABLES, 2))
    )
    W = int(sys.argv[1])
    t0 = time.time()
    a, b = [int(x) for x in os.environ.get('PART', '0/1').split('/')]
    L = L[a::b]
    R = [r for x in Parallel(W)(delayed(job)(L[i :: W * 2]) for i in range(W * 2)) for r in x]
    R = [r for r in R if r[2]]
    R.sort(key=lambda r: -r[2][0][0])
    pd.to_pickle(R, f'out/votes2_{a}_{b}.pkl')
    print(f'{time.time()-t0:.0f}s, {len(R)} table pairs with candidates')
    for t, u, o in R[:40]:
        z = o[0]
        print(
            f'{t}-{u} {"known" if known(t,u) else "NEW  "} z {z[0]:.1f} votes {z[1]} best other shift {z[2]:.0f} distinct rows {z[3]} of {z[4]}/{z[5]}',
            z[6][:4],
            z[7][:4],
            '| next z',
            [round(x[0], 1) for x in o[1:]],
        )
