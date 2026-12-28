"""Exact co-occurrence. Real rows come from entities: exact values of two columns that belong together come back together in other rows (also in numeric columns with thousands of values). Generators that draw
cells one by one (G1, G4), glue halves (G2) or interpolate (G5) break such pairs. Every row is compared with the reference (R and the likely-real test rows, a reference row without itself).
SEM=1 WITHA=1 MISSOK=1 OLD=.. COC=coc_a python cooc.py KS WORKERS [TABLES]   ->  {COC}/{table}_[f]{k}_a.pkl  {row source: features}"""

import sys, itertools
from pool import *
import cde_prod
from prod import halves, FULL

ALL = ['G1a', 'G1b', 'G2', 'G3', 'G4', 'G5', 'G6a', 'G6c', 'G7', 'G8', 'G9']
COC = os.environ.get('COC', 'coc_a')
OLD = [m for m in os.environ.get('OLD', '').split(',') if m]


def expected(na, nb, seen, ok, N):
    """P(pair known | both values known) for real rows, as a function of how often the two values occur: means over cells of the two counts, shrunk to the pair's overall rate; from the reference rows (each without itself)"""
    qa, qb = np.digitize(na, [1.5, 2.5, 4.5, 9.5, 29.5, 99.5]), np.digitize(
        nb, [1.5, 2.5, 4.5, 9.5, 29.5, 99.5]
    )
    c = qa * 8 + qb
    r = ok
    m = seen[r].mean() if r.any() else 0.5
    n = np.bincount(c[r], minlength=64)
    s = np.bincount(c[r], seen[r], 64)
    return ((s + 4 * m) / (n + 4))[c]


def feats(C, isref, top=40, twin=None):
    """C: integer codes of the exact values, rows x columns; isref: mask of the reference rows"""
    n, d = C.shape
    N = isref.sum()
    loo = isref.astype(int) if twin is None else (isref | (twin >= 0)).astype(int)
    cn = np.stack([np.bincount(C[isref, j], minlength=C[:, j].max() + 1)[C[:, j]] - loo for j in range(d)], 1)
    known = cn > 0
    rar = -np.log((cn + 0.5) / (N + 1))
    O = {}
    Z = []
    V = []
    Ls = []
    S = []
    I = []
    gain = []
    P = list(itertools.combinations(range(d), 2))
    nm = []
    for a, b in P:
        key = C[:, a].astype(np.int64) * (C[:, b].max() + 1) + C[:, b]
        u, inv = np.unique(key, return_inverse=True)
        nab = np.bincount(inv[isref], minlength=len(u))[inv] - loo
        ok = known[:, a] & known[:, b]
        seen = (nab > 0).astype(float)
        r = isref & ok
        if r.sum() < 30:
            continue
        pe = expected(cn[:, a], cn[:, b], seen, r, N).clip(0.003, 0.997)
        pi = (1 - np.exp(-cn[:, a] * cn[:, b] / N)).clip(0.003, 0.997)
        l = np.where(ok, seen * np.log(pe / pi) + (1 - seen) * np.log((1 - pe) / (1 - pi)), 0.0)
        pm = np.where(ok, np.log((nab + 0.1) / (cn[:, a] * cn[:, b] / N + 0.1)), 0.0)
        Z.append(np.where(ok, seen - pe, 0))
        V.append(np.where(ok, pe * (1 - pe), 0))
        Ls.append(l)
        S.append(pm)
        I.append(np.where(ok, 1 - seen, np.nan))
        gain.append(np.abs(l[r]).mean() * r.sum() / N)
        nm.append((a, b))
    O['co_known'] = known.mean(1)
    if nm:
        Z, V, Ls, S, I = (np.stack(x, 1).astype(np.float32) for x in (Z, V, Ls, S, I))
        O['co_z'] = Z.sum(1) / np.sqrt(V.sum(1) + 0.05)
        O['co_llr'] = Ls.sum(1)
        O['co_llr_min'] = Ls.min(1)
        srt = np.sort(Ls, 1)
        O['co_llr_low3'] = srt[:, :3].sum(1)
        O['co_llr_max'] = srt[:, -1]
        O['co_pmi'] = S.mean(1)
        O['co_pmi_min'] = S.min(1)
        O['co_new'] = np.nansum(I, 1)
        O['co_new_frac'] = np.nanmean(np.column_stack([I, np.zeros(n)]), 1)
        O['co_viol'] = (Ls < -1).sum(1)
        E = np.zeros((n, d), np.float32)
        W = np.zeros((n, d), np.float32)
        for i, (a, b) in enumerate(nm):
            E[:, a] += Ls[:, i]
            E[:, b] += Ls[:, i]
        O['co_col_min'] = E.min(1)
        O['co_col_std'] = E.std(1)
        for j in range(d):
            O[f'co_c{j}'] = E[:, j]
        for i in np.argsort(gain)[::-1][:top]:
            O[f'co_p{nm[i][0]}_{nm[i][1]}'] = np.where(np.isfinite(I[:, i]), S[:, i], np.nan)
    wmax = np.zeros(n, np.float32)
    w2 = np.zeros(n, np.float32)
    m1 = np.zeros(n, np.float32)
    m2 = np.zeros(n, np.float32)
    ri = np.where(isref)[0]
    CR = C[ri]
    tot = np.where(known, rar, 0).sum(1) + 1e-6
    for s in range(0, n, 1500):
        q = np.arange(s, min(s + 1500, n))
        M = np.zeros((len(q), len(ri)), np.float32)
        K = np.zeros((len(q), len(ri)), np.int16)
        for j in range(d):
            e = C[q, j][:, None] == CR[:, j][None]
            M += e * rar[q, j][:, None].astype(np.float32)
            K += e
        pos = np.searchsorted(ri, q if twin is None else np.where(twin[q] >= 0, twin[q], q))
        own = (pos < len(ri)) & (
            ri[pos.clip(0, len(ri) - 1)] == (q if twin is None else np.where(twin[q] >= 0, twin[q], q))
        )
        M[np.where(own)[0], pos[own]] = -1
        b = M.argmax(1)
        wmax[q] = M[np.arange(len(q)), b].clip(0)
        m1[q] = K[np.arange(len(q)), b]
        rest = C[q] != CR[b]
        M2 = np.zeros_like(M)
        for j in range(d):
            M2 += (C[q, j][:, None] == CR[:, j][None]) * (rar[q, j] * rest[:, j])[:, None].astype(np.float32)
        M2[np.where(own)[0], pos[own]] = -1
        b2 = M2.argmax(1)
        w2[q] = M2[np.arange(len(q)), b2].clip(0)
        m2[q] = ((C[q] == CR[b2]) & rest).sum(1)
    O['co_w1'] = wmax
    O['co_w1f'] = wmax / tot
    O['co_m1'] = m1
    O['co_w2'] = w2
    O['co_w2f'] = w2 / tot
    O['co_m2'] = m2
    O['co_w12'] = wmax - w2
    O['co_tot'] = tot
    return pd.DataFrame(O).astype(np.float32)


def frames(t, k, n=int(os.environ.get('NNEW', 700)), no=int(os.environ.get('NOLD', 400))):
    """same rows in the same order as feat.py"""
    tr, te, fe, num, cat = load(t)
    A, R, H = halves(t, k)
    L = tr[tr.label != 'real'].reset_index(drop=True)
    D = {m: cde_prod.rows(m, t, k, cat) for m in ALL}
    D = {m: v.iloc[:n] for m, v in D.items() if v is not None}
    D.update({m: v.iloc[:no] for m in OLD for v in [cde_prod.rows(m, t, k, cat)] if v is not None})
    fr = (
        [('R', R), ('test', te)]
        + ([('A', A)] if os.environ.get('WITHA') == '1' else [])
        + ([('H', H)] if len(H) else [])
        + ([('L', L)] if len(L) else [])
        + list(D.items())
    )
    Q = pd.concat([x[fe] for _, x in fr], ignore_index=True)
    src = np.concatenate([[a] * len(x) for a, x in fr]).astype(str)
    isref = src == 'R'
    if os.environ.get('SEM') == '1':
        from semi import sem_mask

        isref[np.where(src == 'test')[0][sem_mask(t, k)]] = True
    C = np.stack([pd.factorize(Q[c].round(6) if c in num else Q[c].astype(str))[0] for c in fe], 1)
    return C, src, isref, L, fe


def one(t, k):
    f = f'{COC}/{t}_{"f" if FULL else ""}{k}_a.pkl'
    if os.path.exists(f):
        return
    t0 = time.time()
    C, src, isref, L, fe = frames(t, k)
    X = feats(C, isref)
    X = X.rename(
        columns={
            c: (
                f'co_{fe[int(c[4:])]}'
                if c.startswith('co_c') and c[4:].isdigit()
                else (
                    'co_' + '_'.join(fe[int(i)] for i in c[4:].split('_'))
                    if c.startswith('co_p') and c[4:5].isdigit()
                    else c
                )
            )
            for c in X
        }
    )
    pd.to_pickle(
        {
            a: X[src == a].reset_index(drop=True).clip(-6e4, 6e4).astype(np.float16)
            for a in dict.fromkeys(src)
            if a != 'R'
        },
        f + '.tmp',
    )
    os.replace(f + '.tmp', f)
    print(t, k, X.shape, f'{time.time()-t0:.0f}s', flush=True)


if __name__ == '__main__':
    from joblib import Parallel, delayed

    os.makedirs(COC, exist_ok=True)
    T = sys.argv[3].split(',') if len(sys.argv) > 3 else TABLES
    Parallel(int(sys.argv[2]))(
        delayed(one)(t, k) for k in [int(x) for x in sys.argv[1].split(',')] for t in T
    )
    print('co-occurrence done', flush=True)
