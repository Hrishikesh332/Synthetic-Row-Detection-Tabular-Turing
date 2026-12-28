"""Refine the column maps of a family pair from the rows that the two tables share, until nothing changes; then list, for every column pair, how often linked rows agree.
python fam2.py t-u,... [show]  -> out/fam2/{t}_{u}.pkl  dict(num=[(a,b,r,c,share)], cat=[(a,b,map,share)], I, J (row pairs, released real rows), score)"""

import sys
from fam import *
from scipy.stats import spearmanr


def score(A, B, num, cat, I, J):
    """log likelihood ratio (nats) of 'same original row' against a chance pair, from the agreeing and disagreeing columns"""
    s = np.zeros(len(I))
    for p, q, r, c, h in num:
        z = B[q].values[J] * r + c
        x = A[p].values[I]
        e = np.abs(z - x) < tolr(x) * 1.5
        f = pd.Series(np.round(A[p].values, 5))
        f = f.map(f.value_counts(normalize=True)).values[I]
        h = min(max(h, 0.05), 0.98)
        s += np.where(
            e, np.log(h / np.maximum(f, 1e-4) + 1), np.log(1 - h + 0.01) - np.log(1 - np.minimum(f, 0.9))
        )
    for p, q, m, h in cat:
        w = B[q].astype(str).map(m).values[J]
        v = A[p].astype(str).values[I]
        e = w == v
        f = A[p].astype(str)
        f = f.map(f.value_counts(normalize=True)).values[I]
        h = min(max(h, 0.05), 0.985)
        s += np.where(e, np.log(h / f), np.log(1 - h + 0.01) - np.log(1 - np.minimum(f, 0.9)))
    return s


def candidates(A, B, num, cat, top=3):
    """row pairs worth scoring: agreement on any of the most informative columns"""
    S = []
    inf = []
    for i, (p, q, r, c, h) in enumerate(num):
        f = pd.Series(np.round(A[p].values, 5)).value_counts(normalize=True)
        inf.append((-(f * np.log(f)).sum() * h, i))
    for _, i in sorted(inf, reverse=True)[:top]:
        p, q, r, c, h = num[i]
        I, J, _ = pairs_on(A[p].values, B[q].values, r, c)
        if len(I) > 4_000_000:
            continue
        S.append(I.astype(np.int64) * len(B) + J)
    if not S:
        return np.zeros(0, int), np.zeros(0, int)
    K = np.unique(np.concatenate(S))
    return K // len(B), K % len(B)


def mutual(I, J, s, thr):
    k = s > thr
    I, J, s = I[k], J[k], s[k]
    o = np.argsort(-s)
    a, b = set(), set()
    keep = []
    for i in o:
        if I[i] in a or J[i] in b:
            continue
        a.add(I[i])
        b.add(J[i])
        keep.append(i)
    return I[keep], J[keep], s[keep]


def refine(t, u, start=None, rounds=4, show=False):
    A, F1, n1, c1 = rows(t, 'real')
    B, F2, n2, c2 = rows(u, 'real')
    M = start or pd.read_pickle(f'out/fam/{t}_{u}.pkl')
    num = [(p, q, r, c, 0.5) for p, q, r, c in M['num']]
    cat = [(p, q, m, s) for p, q, m, s, *_ in M['cat']]
    hist = []
    for it in range(rounds):
        I, J = candidates(A, B, num, cat)
        s = score(A, B, num, cat, I, J)
        I1, J1, s1 = mutual(I, J, s, np.log(len(A) * len(B)) - 3 if it else np.log(len(A) * len(B)) - 5)
        hist.append(len(I1))
        if len(I1) < 12:
            break
        rs = np.random.RandomState(it)
        Jr = J1[rs.permutation(len(J1))]
        cand = []
        for p in n1:
            x = A[p].values[I1]
            for q in n2:
                y = B[q].values[J1]
                l = lineup(x, y, trials=3000)
                if l is None:
                    continue
                r, c, k = l
                e0 = (np.abs(B[q].values[Jr] * r + c - x) < tolr(x) * 1.5).mean()
                sh = (np.abs(y * r + c - x) < tolr(x) * 1.5).mean()
                ok = np.isfinite(x) & np.isfinite(y)
                rho = (
                    abs(spearmanr(x[ok], y[ok])[0])
                    if ok.sum() > 10 and np.ptp(x[ok]) > 0 and np.ptp(y[ok]) > 0
                    else 0
                )
                cand.append((sh - e0 + 0.3 * rho, p, q, r, c, sh, e0, rho))
        cand.sort(reverse=True)
        num = []
        ua, ub = set(), set()
        allc = []
        for g, p, q, r, c, sh, e0, rho in cand:
            if p in ua or q in ub:
                continue
            if sh - e0 > 0.12 or rho > 0.9:
                ua.add(p)
                ub.add(q)
                allc.append((p, q, r, c, sh, e0, rho))
            if (
                sh - e0 > 0.12
                and p in ua
                and (not num or (p, q) != num[-1][:2])
                and (p, q) == (allc[-1][0], allc[-1][1])
            ):
                num.append((p, q, r, c, sh))
        V = np.zeros((len(c1), len(c2)))
        L = {}
        for i, p in enumerate(c1):
            for j, q in enumerate(c2):
                v, w = A[p].astype(str).values[I1], B[q].astype(str).values[J1]
                m, sh = relabel(v, w)
                s0 = pd.Series(w[rs.permutation(len(w))]).map(m).eq(pd.Series(v)).mean()
                V[i, j] = sh - s0
                L[p, q] = (m, sh, s0)
        cat = []
        if len(c1) and len(c2):
            i, j = lsa(-V)
            cat = [
                (c1[a], c2[b], L[c1[a], c2[b]][0], L[c1[a], c2[b]][1]) for a, b in zip(i, j) if V[a, b] > 0.1
            ]
    D = dict(
        t=t,
        u=u,
        num=num,
        cat=cat,
        I=I1,
        J=J1,
        score=s1,
        hist=hist,
        n=(len(A), len(B)),
        allnum=allc if len(I1) >= 12 else [],
    )
    os.makedirs('out/fam2', exist_ok=True)
    pd.to_pickle(D, f'out/fam2/{t}_{u}.pkl')
    txt = (
        f"== {t} ({len(A)}) - {u} ({len(B)}): shared rows per round {hist} = {len(I1)/len(A):.0%} of {t}, {len(I1)/len(B):.0%} of {u}\n   numbers (share exact on linked rows, chance, rank corr.): "
        + ' '.join(f'{p}<-{q} {sh:.2f}/{e0:.2f}/{rho:.2f}' for p, q, r, c, sh, e0, rho in D['allnum'])
        + f"\n   categories: "
        + ' '.join(f'{p}<-{q} {s:.2f}' for p, q, m, s in cat)
        + f"\n   unmatched {t}: {[c for c in F1 if c not in [x[0] for x in D['allnum']]+[x[0] for x in cat]]}  {u}: {[c for c in F2 if c not in [x[1] for x in D['allnum']]+[x[1] for x in cat]]}"
    )
    return txt


if __name__ == '__main__':
    P = [p.split('-') for p in sys.argv[1].split(',')]
    for s in Parallel(4)(delayed(refine)(t, u) for t, u in P):
        print(s, flush=True)
