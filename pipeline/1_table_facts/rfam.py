"""Exact column maps between two tables cut from the same original data, also when the numbers were stored with a different number of decimals and the categories were relabelled.
Start: the two columns that won the vote (votes2.py). Linked rows -> every other column pair -> better links, three rounds.   python rfam.py WORKERS t-u,...  -> out/rfam/{t}_{u}.pkl"""

import sys, itertools, time
from votes2 import *
from scipy.optimize import linear_sum_assignment as lsa

FAC = [
    (1, 1),
    (1, 10),
    (10, 1),
    (1, 100),
    (100, 1),
    (1, 1000),
    (1000, 1),
    (1, 2),
    (2, 1),
    (1, 5),
    (5, 1),
    (1, 4),
    (4, 1),
    (1, 20),
    (20, 1),
    (1, 50),
    (50, 1),
]


def tab(t):
    """integer codes of the number columns (grid) or the plain values (no grid); categories as text; real training rows only"""
    tr, te, F, num, cat = load(t)
    D = tr[tr.label == 'real'][F].reset_index(drop=True)
    G = table_grids(t)
    K = {}
    for c in num:
        x = D[c].values.astype(float)
        g = G.get(c)
        if g:
            g0, s = [float(v) for v in g[:2]]
            k = np.round((x - g0) / s)
            f = np.isfinite(k)
            if np.mean(np.abs((x[f] - g0) / s - k[f]) < 0.05) > 0.97:
                K[c] = (k, g0, s)
                continue
        K[c] = (x, None, None)
    return D, K, num, cat


def window(e, w):
    """most frequent interval of width w: centre and count"""
    e = np.sort(e)
    n = len(e)
    j = np.searchsorted(e, e + w + 1e-6, 'right')
    c = j - np.arange(n)
    i = c.argmax()
    return (e[i] + e[j[i] - 1]) / 2, int(c[i])


def tie(v, cnt):
    """round; exact halves go to the neighbour that is more frequent in the other table"""
    a = np.floor(v + 0.5)
    h = np.abs(v - np.floor(v) - 0.5) < 1e-6
    lo = np.floor(v)
    if h.any():
        use = np.array([cnt.get(x, 0) > cnt.get(y, 0) if z else False for x, y, z in zip(lo, a, h)])
        a = np.where(h & use, lo, a)
    return a


def coarse(kx, ky, fa, fb, d):
    """codes of the two columns on the coarser of the two grids: equal = same original value"""
    cell = max(fa, fb)
    X, Y = kx * fa / cell, (ky * fb + d) / cell
    if cell == 1:
        return np.round(X), np.round(Y)
    if fa == cell:
        x = np.round(X)
        return x, tie(Y, pd.Series(x).value_counts().to_dict())
    y = np.round(Y - (d / cell))
    return tie(X - d / cell, pd.Series(y).value_counts().to_dict()), y


def affpair(A, B, I, J, rs, trials=2500):
    """x = r*y + c over linked rows, for columns without a grid or with an unusual ratio of the steps: (gain, 'aff', r, c, share, chance)"""
    (x, g, s), (y, h, u) = A, B
    a, b = x[I], y[J]
    a = a * s + g if s else a
    b = b * u + h if u else b
    f = np.isfinite(a) & np.isfinite(b)
    a, b = a[f], b[f]
    n = len(a)
    if n < 12 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return None
    m = rs.permutation(n)[:350]
    p, q = a[m], b[m]
    i, j = rs.randint(len(m), size=(2, trials))
    dy = q[i] - q[j]
    sp = np.subtract(*np.quantile(q, [0.9, 0.1]))
    k = np.abs(dy) > 0.25 * max(sp, 1e-9)
    i, j, dy = i[k], j[k], dy[k]
    if len(i) < 20:
        return None
    r = (p[i] - p[j]) / dy
    c = p[i] - r * q[i]
    k = np.abs(r) > 1e-6
    r, c = r[k], c[k]
    tol = lambda r_, x_: np.maximum(
        np.maximum(0.505 * (s or 0), 0.505 * (u or 0) * np.abs(r_)), 4e-6 * (1 + np.abs(x_))
    )
    z = q[None] * r[:, None] + c[:, None]
    H = (np.abs(z - p[None]) <= 2 * tol(r[:, None], p[None])).sum(1)
    best = (0, 0, 0)
    for w in np.argsort(-H)[:6]:
        r_, c_ = r[w], c[w]
        for _ in range(4):
            z = b * r_ + c_
            e = np.abs(z - a) <= 1.6 * tol(r_, a)
            if e.sum() < 5 or np.ptp(b[e]) == 0:
                break
            r_, c_ = np.polyfit(b[e], a[e], 1)
        best = max(best, (int((np.abs(b * r_ + c_ - a) <= 1.1 * tol(r_, a)).sum()), float(r_), float(c_)))
    if best[0] < 8:
        return None
    r_, c_ = best[1:]
    sh = best[0] / n
    ch = np.mean([(np.abs(b[rs.permutation(n)] * r_ + c_ - a) <= 1.1 * tol(r_, a)).mean() for _ in range(3)])
    return (sh - ch, 'aff', (r_, c_), 0, sh, ch)


def numpair(A, B, I, J, rs):
    """best exact relation of two number columns over linked rows: (gain, fa, fb, d, share, chance)"""
    (x, g, s), (y, h, u) = A, B
    best = None
    if s is None or u is None:
        return None
    a, b = x[I], y[J]
    f = np.isfinite(a) & np.isfinite(b)
    if f.sum() < 10:
        return None
    a, b = a[f], b[f]
    sa, sb = np.subtract(*np.quantile(x[np.isfinite(x)], [0.9, 0.1])), np.subtract(
        *np.quantile(y[np.isfinite(y)], [0.9, 0.1])
    )
    if sa <= 0 or sb <= 0:
        return None
    P = [b[rs.permutation(len(b))] for _ in range(3)]
    for fa, fb in FAC:
        if abs(np.log(sa * fa / (sb * fb))) > 0.7:
            continue
        cell = max(fa, fb)
        w = 0 if cell == 1 else cell
        d, c = window(a * fa - b * fb, w)
        ch = np.mean([window(a * fa - p * fb, w)[1] for p in P]) / len(a)
        sh = c / len(a)
        g_ = sh - ch
        if best is None or g_ > best[0] + (0.0 if cell <= max(best[1:3]) else 0.02):
            best = (g_, fa, fb, d, sh, ch)
    return best


def ncodes(A, B, fa, fb, d):
    """comparable codes of two number columns (code or value, grid offset, grid step), for both kinds of maps"""
    (x, g, s), (y, h, u) = A, B
    if fa != 'aff':
        return coarse(x, y, fa, fb, d)
    r, c = fb
    X = x * s + g if s else x
    Y = y * u + h if u else y
    Z = Y * r + c
    if s and (not u or s >= 0.6 * u * abs(r)):
        kx = np.round(x)
        return kx, tie(np.round((Z - g) / s, 5), pd.Series(kx).value_counts().to_dict())
    if u:
        ky = np.round(y)
        return tie(np.round(((X - c) / r - h) / u, 5), pd.Series(ky).value_counts().to_dict()), ky
    fx = np.isfinite(X)
    ux = np.unique(np.round(X[fx], 6))
    cx = np.where(fx, np.searchsorted(ux, np.round(np.where(fx, X, 0), 6)).clip(0, len(ux) - 1), -9e9)
    fz = np.isfinite(Z)
    z = np.where(fz, Z, 0)
    k = np.searchsorted(ux, z).clip(1, len(ux) - 1)
    k = np.where(np.abs(ux[k] - z) < np.abs(ux[k - 1] - z), k, k - 1)
    hit = np.abs(ux[k] - z) < 6e-6 * (1 + np.abs(z))
    w = np.unique(np.round(z, 5), return_inverse=True)[1]
    return cx.astype(float), np.where(fz, np.where(hit, k, len(ux) + 5 + w), -9e9).astype(float)


def catpair(v, w, rs):
    """best translation of the labels over linked rows: one to one, or many to one if one table merged rare labels. returns gain, {'dir': 'w2v'|'v2w', 'map': ..}, share, chance"""
    M = pd.crosstab(v, w)
    A = M.values
    n = A.sum()
    i, j = lsa(-A)
    sh = A[i, j].sum() / n
    P = [pd.crosstab(v, w[rs.permutation(len(w))]).values for _ in range(2)]
    ch = np.mean([(lambda ij: p[ij].sum())(lsa(-p)) for p in P]) / n
    best = (
        sh - ch,
        {'dir': 'w2v', 'map': {M.columns[b]: M.index[a] for a, b in zip(i, j) if A[a, b] > 0}},
        sh,
        ch,
    )
    for d, ax in (('w2v', 0), ('v2w', 1)):
        s2 = A.max(ax).sum() / n
        c2 = np.mean([p.max(ax).sum() for p in P]) / n
        if (s2 - c2) / (1.02 - c2) > (best[2] - best[3]) / (1.02 - best[3]) + 0.03 and s2 > sh + 0.02:
            best = (
                s2 - c2,
                {
                    'dir': d,
                    'map': (
                        {
                            M.columns[b]: M.index[A[:, b].argmax()]
                            for b in range(A.shape[1])
                            if A[:, b].max() > 0
                        }
                        if ax == 0
                        else {
                            M.index[a]: M.columns[A[a].argmax()] for a in range(A.shape[0]) if A[a].max() > 0
                        }
                    ),
                },
                s2,
                c2,
            )
    return best


def catcodes(v, w, m):
    """v labels of t, w labels of u -> comparable labels"""
    v, w = pd.Series(v).astype(str), pd.Series(w).astype(str)
    m = m if 'dir' in m else {'dir': 'w2v', 'map': m}
    if m['dir'] == 'w2v':
        z = w.map(m['map'])
        return v.values, np.where(z.isna(), '?' + w.values, z.astype(str).values)
    z = v.map(m['map'])
    return np.where(z.isna(), '?' + v.values, z.astype(str).values), w.values


def codes_of(DA, KA, DB, KB, num, cat):
    CA, CB, H = [], [], []
    for a, b, fa, fb, d, sh, ch in num:
        x, y = ncodes(KA[a], KB[b], fa, fb, d)
        f, _ = pd.factorize(np.r_[np.where(np.isfinite(x), x, -9e9), np.where(np.isfinite(y), y, -9e9)])
        CA.append(f[: len(x)])
        CB.append(f[len(x) :])
        H.append(sh)
    for a, b, m, sh, ch in cat:
        v, w = catcodes(DA[a], DB[b], m)
        f, _ = pd.factorize(np.r_[v, w])
        CA.append(f[: len(v)])
        CB.append(f[len(v) :])
        H.append(sh)
    return np.stack(CA, 1), np.stack(CB, 1), np.array(H)


def link(CA, CB, H, thr, cap=5000):
    """mutual best row pairs under the log likelihood ratio 'same original row' against chance"""
    n, d = CA.shape
    N = len(CB)
    top = max(CA.max(), CB.max()) + 1
    f = np.stack(
        [np.bincount(np.r_[CA[:, j], CB[:, j]], minlength=top)[CA[:, j]] / (n + N) for j in range(d)], 1
    ).clip(1e-4, 0.95)
    h = np.clip(H, 0.05, 0.985)[None]
    g = np.log(h / f).clip(0, None).astype(np.float32)
    b = (np.log(1 - h + 0.01) - np.log(1 - f)).clip(None, 0).astype(np.float32)
    bi, bs, bj = np.zeros(n, int), np.zeros(n, np.float32), np.full(N, -99.0, np.float32)
    for s in range(0, n, 1000):
        q = slice(s, min(s + 1000, n))
        X = np.zeros((q.stop - s, N), np.float32)
        for j in range(d):
            X += np.where(CA[q, j][:, None] == CB[:, j][None], g[q, j][:, None], b[q, j][:, None])
        a = X.argmax(1)
        bi[q] = a
        bs[q] = X[np.arange(len(a)), a]
        bj = np.maximum(bj, X.max(0))
    k = (bs > thr) & (bs >= bj[bi] - 1e-5)
    return np.where(k)[0], bi[k], bs


def refine(X, num, cat, I=None, J=None, rounds=4, hist=()):
    """links -> maps -> links; X = (DA,KA,na,ca,DB,KB,nb,cb)"""
    rs = np.random.RandomState(0)
    DA, KA, na, ca, DB, KB, nb, cb = X
    hist = list(hist)
    for it in range(rounds):
        if I is None:
            CA, CB, H = codes_of(DA, KA, DB, KB, num, cat)
            I, J, S = link(CA, CB, H, np.log(len(CA) * len(CB)) - (4 if it == 0 else 2))
            hist.append(len(I))
        if len(I) < 12:
            return None
        N = []
        for a in na:
            for b in nb:
                r = numpair(KA[a], KB[b], I, J, rs)
                if not r or r[0] < 0.35:
                    q_ = affpair(KA[a], KB[b], I, J, rs)
                    r = q_ if q_ and (not r or q_[0] > r[0] + 0.05) else r
                if r and r[0] > 0.06:
                    N.append((r[0] / (1 - r[5] + 0.02), a, b) + r[1:])
        N.sort(key=lambda x: -x[0])
        ua, ub = set(), set()
        num = []
        for g, a, b, fa, fb, d, sh, ch in N:
            if a in ua or b in ub or (sh - ch < 0.10):
                continue
            ua.add(a)
            ub.add(b)
            num.append((a, b, fa, fb, d, sh, ch))
        Cc = []
        for a in ca:
            for b in cb:
                g, m, sh, ch = catpair(DA[a].astype(str).values[I], DB[b].astype(str).values[J], rs)
                if g > 0.05:
                    Cc.append((g / (1 - ch + 0.02), a, b, m, sh, ch))
        Cc.sort(key=lambda x: -x[0])
        ua, ub = set(), set()
        cat = []
        for g, a, b, m, sh, ch in Cc:
            if a in ua or b in ub or g < 0.12:
                continue
            ua.add(a)
            ub.add(b)
            cat.append((a, b, m, sh, ch))
        if len(num) + len(cat) < 2:
            return None
        CA, CB, H = codes_of(DA, KA, DB, KB, num, cat)
        I, J, S = link(CA, CB, H, np.log(len(CA) * len(CB)) - 2)
        hist.append(len(I))
    return None if len(I) < 12 else (num, cat, I, J, S, hist)


def build(t, u, start=None, rounds=3, given=None):
    DA, KA, na, ca = tab(t)
    DB, KB, nb, cb = tab(u)
    X = (DA, KA, na, ca, DB, KB, nb, cb)
    out = None
    cands = []
    if given:
        cands.append((given[0], given[1], None, None, ()))
    else:
        if start is None:
            V.P.update({t: prep(t), u: prep(u)})
            start = vote2(t, u, allc=True)
        for st in (start or [])[:4]:
            (a1, b1, f1, g1, d1), (a2, b2, f2, g2, d2) = st[6], st[7]
            num = [(a1, b1, f1, g1, round(d1), 0.9, 0.01), (a2, b2, f2, g2, round(d2), 0.9, 0.01)]
            CA, CB, H = codes_of(DA, KA, DB, KB, num, [])
            key = lambda C: pd.Series(list(map(tuple, C)))
            ka, kb = key(CA), key(CB)
            u1, u2 = ka.value_counts(), kb.value_counts()
            one = {k for k in u1.index[u1.values <= 2] if u2.get(k, 0) in (1, 2)}
            ib = {k: i for i, k in enumerate(kb)}
            I = np.array([i for i, k in enumerate(ka) if k in one])
            J = np.array([ib[k] for k in ka if k in one])
            if len(I) >= 15:
                cands.append((num, [], I, J, (len(I),)))
    for num, cat, I, J, h in cands:
        r = refine(X, num, cat, I, J, rounds, h)
        if r is None:
            continue
        num, cat, I, J, S, hist = r
        q = len(I) * np.sqrt(len(num) + len(cat))
        if out is None or q > out[0]:
            out = (
                q,
                dict(
                    t=t,
                    u=u,
                    num=num,
                    cat=cat,
                    I=I,
                    J=J,
                    S=S,
                    hist=hist,
                    n=(len(DA), len(DB)),
                    na=na,
                    nb=nb,
                    ca=ca,
                    cb=cb,
                ),
            )
    if out is None:
        return None
    os.makedirs('out/rfam', exist_ok=True)
    pd.to_pickle(out[1], f'out/rfam/{t}_{u}.pkl')
    return out[1]


def text(M):
    return (
        f"== {M['t']} ({M['n'][0]}) - {M['u']} ({M['n'][1]}): linked rows per round {M['hist']} = {len(M['I'])/M['n'][0]:.0%} of {M['t']}, {len(M['I'])/M['n'][1]:.0%} of {M['u']}\n   numbers {len(M['num'])} of {len(M['na'])}/{len(M['nb'])}: "
        + ' '.join(
            f"{a}~{b}[{'%.4g'%fb[0] if fa=='aff' else str(fa)+':'+str(fb)}] {s:.2f}/{c:.2f}"
            for a, b, fa, fb, d, s, c in M['num']
        )
        + f"\n   categories {len(M['cat'])} of {len(M['ca'])}/{len(M['cb'])}: "
        + ' '.join(f'{a}~{b} {s:.2f}/{c:.2f}' for a, b, m, s, c in M['cat'])
    )


if __name__ == '__main__':
    L = [x.split('-') for x in sys.argv[2].split(',')]
    GIV = {}
    for f, nu in {
        'T06_T23': [('f05', 'f10', 10, 1, 0, 0.6, 0.02)],
        'T23_T36': [('f10', 'f01', 1, 10, 0, 0.6, 0.02), ('f04', 'f10', 1, 1, 0, 0.6, 0.2)],
        'T06_T36': [('f05', 'f01', 1, 1, 0, 0.6, 0.02)],
    }.items():
        GIV[f] = (nu, [(p, q, m, 0.8, 0.3) for p, q, m, h in pd.read_pickle(f'out/fam4/{f}.pkl')['cat']])
    for r in Parallel(int(sys.argv[1]))(delayed(build)(t, u, given=GIV.get(f'{t}_{u}')) for t, u in L):
        if r:
            print(text(r), flush=True)
