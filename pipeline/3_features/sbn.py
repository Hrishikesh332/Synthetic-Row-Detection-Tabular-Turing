"""Tolerant match with the rows of related tables: is there a row in the related table that could be the real row from which this row was made?  The groups sib / sibr count equal values only; the first generator moves every number by normal noise of .0475 in rank space, so the original of its rows is never equal.
For every shared column the distribution of the rank difference between two versions of the same original (linked rows of the released real rows, families of fam2.py / rfam.py) is convolved with that noise; log likelihood of 'made from row s' against independent columns, for every row s of the related table (released real rows, test rows with a high probability of being real).
python sbn.py TABLES THREADS     reads SSD rawnn/{t}.npz, writes rawnn/{t}_e.npz : E (training rows), TE (test and labelled rows), names"""

import os, sys, glob, time

os.environ.update(FULL='1', EXACT='1', SEMP='out/preal_w2.pkl')
TH = int(sys.argv[2]) if len(sys.argv) > 2 else 3
os.environ['NUMBA_NUM_THREADS'] = str(TH)
sys.path.insert(0, '.')
from common_i import *
from g14n import setup
from numba import njit, prange
from scipy.stats import norm

OUT = 'big/rawnn'
SG = 0.0475
B = 1024


def pairs(t):
    """[(u, [(p,q,r,c,share)], [(p,q,label map u->t,share)], linked rows (i of t, j of u))]"""
    from tabturing.copies.grids import table_grids

    o = {}
    for D in ('out/fam2', 'out/rfam_use'):
        for f in sorted(glob.glob(D + '/*.pkl')):
            a, b = os.path.basename(f)[:-4].split('_')
            if t not in (a, b):
                continue
            M = pd.read_pickle(f)
            u = b if a == t else a
            n = len(M['I'])
            if n < 40:
                continue
            if D.endswith('fam2'):
                num = [(p, q, r, c, h) for p, q, r, c, h in M['num']]
                cat = [(p, q, m, h) for p, q, m, h in M['cat']]
            else:
                GA, GB = table_grids(a), table_grids(b)
                num = []
                for p, q, fa, fb, d, h, _ in M['num']:
                    if fa == 'aff':
                        r, c = fb
                    else:
                        ga, sa = [float(v) for v in GA[p][:2]]
                        gb, sb = [float(v) for v in GB[q][:2]]
                        r = sa * fb / (fa * sb)
                        c = ga + sa * d / fa - r * gb
                    num.append((p, q, r, c, h))
                cat = []
                for p, q, m, h, _ in M['cat']:
                    if m.get('dir') == 'v2w':
                        inv = {}
                        [inv.setdefault(v, []).append(k) for k, v in m['map'].items()]
                        cat.append((p, q, inv, h))
                    else:
                        cat.append((p, q, {k: [v] for k, v in m['map'].items()}, h))
            if D.endswith('fam2'):
                cat = [(p, q, {k: [v] for k, v in m.items()}, h) for p, q, m, h in cat]
            I, J = np.asarray(M['I']), np.asarray(M['J'])
            if a != t:
                num = [(q, p, 1 / r, -c / r, h) for p, q, r, c, h in num]
                c2 = []
            if a != t:
                for p, q, m, h in cat:
                    inv = {}
                    [inv.setdefault(v, []).append(k) for k, vs in m.items() for v in vs]
                    c2.append((q, p, inv, h))
                cat = c2
                I, J = J, I
            o[u] = (num, cat, I, J)
    return [(u, *v) for u, v in sorted(o.items(), key=lambda x: -len(x[1][2]))]


@njit(parallel=True, fastmath=True)
def scan(U, CQ, V, CS, lw, K, KW, Leq, Lne, pc):
    """best, second best and total likelihood over the rows of the related table; columns that fit in the best row"""
    n, d = U.shape
    m = CQ.shape[1]
    N = len(lw)
    O = np.zeros((n, 8), np.float32)
    Bn = K.shape[1] - 1
    for i in prange(n):
        b1 = -1e9
        b2 = -1e9
        tot = 0.0
        totw = 0.0
        sb = 0
        for s in range(N):
            l = lw[s]
            w = lw[s]
            for j in range(d):
                x = abs(U[i, j] - V[s, j])
                k = int(x * Bn)
                l += K[j, k]
                w += KW[j, k]
            for j in range(m):
                e = Leq[j] - pc[i, j] if False else 0.0
                if CQ[i, j] == CS[s, j]:
                    q = np.log(Leq[j] / pc[i, j] + 1 - Leq[j])
                    l += q
                    w += q
                else:
                    l += Lne[j]
                    w += Lne[j]
            tot += np.exp(l)
            totw += np.exp(w)
            if l > b1:
                b2 = b1
                b1 = l
                sb = s
            elif l > b2:
                b2 = l
        nc = 0
        na = 0.0
        ne = 0
        for j in range(d):
            x = abs(U[i, j] - V[sb, j])
            nc += x < 0.12
            na += min(x, 0.3)
        for j in range(m):
            ne += CQ[i, j] == CS[sb, j]
        ex = 0
        for j in range(d):
            ex += abs(U[i, j] - V[sb, j]) < 0.0015
        O[i, 0] = b1
        O[i, 1] = b1 - b2
        O[i, 2] = np.log(tot + 1e-12)
        O[i, 3] = np.log(totw + 1e-12)
        O[i, 4] = nc
        O[i, 5] = na
        O[i, 6] = ne
        O[i, 7] = ex
    return O


_P = {}


def prep(t):
    """everything that depends on the table only: rows of the relatives in ranks and codes of t, kernels"""
    if t in _P:
        return _P[t]
    tr, te, D, feats_, num, cat, X_, isn, h = setup(t)
    nc = [c for j, c in enumerate(feats_) if isn[j]]
    cc = [c for j, c in enumerate(feats_) if not isn[j]]
    pr = pd.read_pickle('out/preal_w2.pkl')
    O = []
    rk = lambda c, x: (
        lambda v: (
            (
                np.searchsorted(v, x - 1e-7 * (1 + np.abs(x)), 'left')
                + np.searchsorted(v, x + 1e-7 * (1 + np.abs(x)), 'right')
            )
            / 2
            / len(v)
        )
    )(np.sort(D[c].values.astype(float)))
    for u, num_, cat_, I, J in pairs(t):
        trU, teU = load(u)[:2]
        S = trU[trU.label == 'real'].reset_index(drop=True)
        p = np.asarray(pr[u], float)
        k = p > 0.5
        Z = pd.concat([S, teU[k]], ignore_index=True)
        lw = np.log(np.r_[np.ones(len(S)), p[k]])
        lw = (lw - np.log(np.exp(lw).sum())).astype(np.float32)
        num_ = [x for x in num_ if x[0] in nc and x[4] >= 0.05]
        cat_ = [x for x in cat_ if x[0] in cc and x[3] >= 0.3]
        if len(num_) + len(cat_) < 2:
            continue
        V = (
            np.column_stack(
                [
                    np.where(
                        np.isfinite(Z[q].values.astype(float)), rk(p_, Z[q].values.astype(float) * r + c), 0.5
                    )
                    for p_, q, r, c, h_ in num_
                ]
            ).astype(np.float32)
            if num_
            else np.zeros((len(Z), 0), np.float32)
        )
        K = np.zeros((len(num_), B + 1), np.float32)
        KW = K.copy()
        g = np.arange(B + 1) / B
        for j, (p_, q, r, c, h_) in enumerate(num_):
            a = rk(p_, D[p_].values.astype(float))[I]
            b = V[J, j]
            dl = np.abs(a - b)
            base = np.maximum(2 * (1 - g), 0.05)
            for T_, s in ((K, SG), (KW, 0.11)):
                f = np.array([(norm.pdf((x - dl) / s) + norm.pdf((x + dl) / s)).mean() / s for x in g])
                T_[j] = np.log(np.maximum(0.97 * f + 0.03 * base, 1e-4) / base)
        CS = np.zeros((len(Z), len(cat_)), np.int32)
        ccol = []
        Leq = np.array([0.8 * h_ for *_, h_ in cat_], np.float32) if cat_ else np.zeros(0, np.float32)
        pcs = []
        for j, (p_, q, m, h_) in enumerate(cat_):
            lv = {a: i + 1 for i, a in enumerate(D[p_].astype(str).value_counts().index[:60])}
            z = Z[q].astype(str).map(lambda v: (m.get(v) or ['?'])[0])
            CS[:, j] = z.map(lv).fillna(-1).astype(int).values
            ccol.append(cc.index(p_))
            f = np.bincount(D[p_].astype(str).map(lv).fillna(0).astype(int).values, minlength=61)[:61]
            pcs.append(((f + 0.5) / (f.sum() + 1)).astype(np.float32))
        Lne = np.log(np.maximum(1 - Leq, 0.02)).astype(np.float32)
        O.append(
            (
                u,
                [nc.index(x[0]) for x in num_],
                ccol,
                pcs,
                V,
                CS,
                lw,
                K,
                KW,
                Leq,
                Lne,
                f'numbers {len(num_)} cats {len(cat_)} links {len(I)} rows {len(Z)}',
            )
        )
    _P[t] = O
    return O


def feats(t, rows, say=True):
    """rows = list of (N normal scores, C category codes) in the coding of rawnb.py -> features, names"""
    F = [[] for _ in rows]
    nm = []
    for u, jx, ccol, pcs, V, CS, lw, K, KW, Leq, Lne, info in prep(t):
        for a, (N, C) in enumerate(rows):
            CQ = C[:, ccol].astype(np.int32) if ccol else np.zeros((len(N), 0), np.int32)
            pc = (
                np.column_stack([pcs[j][CQ[:, j].clip(0, 60)] for j in range(len(ccol))])
                if ccol
                else np.zeros((len(N), 0), np.float32)
            )
            F[a].append(
                scan(
                    norm.cdf(N[:, jx]).astype(np.float32),
                    CQ,
                    V,
                    CS,
                    lw,
                    K,
                    KW,
                    Leq,
                    Lne,
                    pc.astype(np.float32),
                )
            )
        nm += [f'{u}_{x}' for x in ('best', 'gap', 'sum', 'sumw', 'near', 'dev', 'cats', 'equal')]
        say and print(' ', t, u, info, flush=True)
    return ([np.column_stack(f).astype(np.float32) for f in F], nm) if nm else (None, nm)


def status(t, rows):
    """is the value of a number column one of the released real values, and how often is it there?  read back from the mid rank (u = (left+right)/2n is unique for every block of equal values and for every gap)"""
    tr, te, D, feats_, num, cat, X_, isn, h = setup(t)
    nc = [c for j, c in enumerate(feats_) if isn[j]]
    F = [np.zeros((len(N), len(nc) + 2), np.float32) for N, _ in rows]
    for j, c in enumerate(nc):
        v = np.sort(D[c].values.astype(float))
        n = len(v)
        u, l, m = np.unique(v, return_index=True, return_counts=True)
        tab = np.zeros(2 * n + 1, np.float32)
        tab[2 * l + m] = m
        edge = max(1, int(np.ceil(0.3)))
        for a, (N, _) in enumerate(rows):
            s = np.rint(norm.cdf(N[:, j].astype(float)) * 2 * n).astype(int).clip(0, 2 * n)
            k = tab[s]
            F[a][:, j] = np.where(k > 0, np.log(np.maximum(k, 1) / n * 200 + 0.1), -4.0)
    for f in F:
        q = f[:, : len(nc)] > -4
        f[:, -2] = q.mean(1)
        f[:, -1] = np.where(q, f[:, : len(nc)], 0).sum(1) / np.maximum(q.sum(1), 1)
    return F, [f'st_{c}' for c in nc] + ['st_share', 'st_mean']


if __name__ == '__main__':
    for key in sys.argv[1].split(','):
        t = key[:3]
        f = f'{OUT}/{key}_e.npz'
        if os.path.exists(f) and os.environ.get('FORCE') != '1':
            continue
        while not os.path.exists(f'{OUT}/{key}.npz'):
            time.sleep(5)
        t0 = time.time()
        z = np.load(f'{OUT}/{key}.npz')
        R_ = [(z['N'], z['C'])] + ([(z['TN'], z['TC'])] if 'TN' in z.files else [])
        E, nm = feats(t, R_[1:] if os.environ.get('LOOK') == '1' else R_)
        if os.environ.get('LOOK') != '1' and z['N'].shape[1]:
            S_, ns = status(t, R_)
            E = [np.hstack([a, b]) for a, b in zip(E, S_)] if E else S_
            nm = nm + ns
        if not nm:
            print(t, 'no relatives')
            continue
        if os.environ.get('LOOK') == '1':
            nT = int(z['nT'])
            lab = z['lab'].astype(str)
            T_ = E[0]
            p = np.asarray(pd.read_pickle('out/preal_w2.pkl')[t], float)
            print(t, f'{time.time()-t0:.0f}s')
            for j, n in enumerate(nm):
                if n.split('_')[1] in ('sum', 'gap', 'equal'):
                    print(
                        '  ',
                        n,
                        'real test rows',
                        np.quantile(T_[:nT][p > 0.9][:, j], [0.5, 0.75, 0.9]).round(1),
                        'synthetic test rows',
                        np.quantile(T_[:nT][p < 0.1][:, j], [0.5, 0.75, 0.9]).round(1),
                        *[
                            f'{g} {np.quantile(T_[nT:][lab==g][:,j],[.5,.75,.9]).round(1)}'
                            for g in sorted(set(lab))
                        ],
                    )
            continue
        np.savez(f, E=E[0], **(dict(TE=E[1]) if len(E) > 1 else {}), names=np.array(nm))
        y = z['y'].astype(int)
        from sklearn.metrics import roc_auc_score as auc

        print(
            key,
            E[0].shape,
            f'{time.time()-t0:.0f}s',
            *[
                f'{n} 1-4 {auc(np.r_[np.ones((y==1).sum()),np.zeros((y==4).sum())],np.r_[E[0][y==1][:,j],E[0][y==4][:,j]]):.3f}'
                for j, n in enumerate(nm)
                if n.endswith(('_sum', '_best'))
            ],
            flush=True,
        )
