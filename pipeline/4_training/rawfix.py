"""Arrays of the plain-value network with an honest reference.  A copy contains exact values of the rows it was fitted on; counted among ALL released real rows such a value always exists there, for the rows of the hidden fit it does not. Here every simulated row is described by the released real rows WITHOUT the fit set of its own fit,
the test rows by random parts of the same size (PASS passes): normal score of the rank, and how often the exact value occurs in that reference.
python rawfix.py KEYS      reads SSD rawnn/{key}.npz (rawnb.py, rawadd.py, rawold.py, rawho.py: ranks among all released rows, from which the position is read back exactly) -> {key}_f.npz : N, S (status), y, F, C, M (match with related tables), test arrays with a first axis of passes"""

import os, sys, time

os.environ.update(FULL='1', EXACT='1', SEMP='out/preal_w2.pkl')
_a = sys.argv
sys.argv = ['sbn.py', 'x', _a[2] if len(_a) > 2 else '3']
sys.path.insert(0, '.')
from sbn import *
from scipy.stats import norm
import prod

PASS = int(os.environ.get('PASS', 6))
OUT = os.environ.get('RNNO', OUT)
NU = [0, 0]


def fit_rows(t, f, n, h, ho, D):
    """positions (among the released real rows) of the fit set of fit id f; None = unknown fit"""
    ix = pd.Series(np.arange(n), index=D.row_id.astype(str))
    if f >= 0:
        if 200 <= f < 300 or 1401 <= f < 1600:
            return prod.pool_A(t, int(f))[0]
        if 30 <= f < 70 or 300 <= f < 500 or 1000 <= f < 2000:
            p = np.random.RandomState(90001 + 1000 * f + int(t[1:])).permutation(n)
            return np.sort(p[: prod.hid_n(t, int(f), True)])
        if 500 <= f < 700:
            a = prod.fitset(t, int(f), True)[0].row_id.astype(str)
            return ix.reindex(a).dropna().astype(int).values
        return None
    s = -int(f)
    if s >= 6000 and not ho:
        return np.sort(np.random.RandomState(890000 + s - 6000).permutation(n)[:h])
    if s >= 5000:
        p = np.random.RandomState(880000 + s - 5000).permutation(NU[1])[:h]
        return np.sort(p[p < n])
    if s >= 4000:
        p = np.random.RandomState(860000 + s - 4000).permutation(NU[0])[:h]
        return np.sort(p[p < n])
    if ho:
        return None
    seed, off = {0: (810000, 1), 2: (840000, 2000)}[2 if s >= 2000 else 0]
    return np.random.RandomState(seed + s - off).permutation(n)[:h]


def main(key, W=3):
    t = key[:3]
    ho = len(key) > 3
    t0 = time.time()
    z = np.load(f'{OUT}/{key}.npz', allow_pickle=True)
    tr, te, D, fe, num, cat, X_, isn, h = setup(t)
    nc = [c for j, c in enumerate(fe) if isn[j]]
    n = len(D)
    NU[0] = n + int((np.asarray(pd.read_pickle('out/preal_w2.pkl')[t], float) > 0.9).sum())
    NU[1] = int(np.load(f'{OUT}/{t}_rel.npz')['size']) if os.path.exists(f'{OUT}/{t}_rel.npz') else 0
    V = [np.sort(D[c].values.astype(float)) for c in nc]
    O = [np.argsort(np.argsort(D[c].values.astype(float), kind='stable'), kind='stable') for c in nc]
    B = [(np.searchsorted(v, v, 'left'), np.searchsorted(v, v, 'right')) for v in V]
    big = 2 * n

    def pos(N):
        u = norm.cdf(N.astype(float)) * big
        s = np.rint(u).astype(int)
        return np.where(u < 0.8, 0, np.where(u > big - 0.8, big, s)).astype(np.int32)

    T1 = [np.full(big + 1, -1, np.int32) for _ in nc]
    for j, (l, r) in enumerate(B):
        T1[j][l + r] = l

    def table(j, out):
        """new mid rank and count for every old position when the rows `out` are taken out of the reference"""
        m = np.zeros(n + 1, int)
        m[1:] = np.cumsum(np.bincount(O[j][out], minlength=n))
        s = np.arange(big + 1)
        l = T1[j]
        ex = l >= 0
        L = np.where(ex, l, s // 2)
        R = np.where(ex, s - l, s // 2)
        L2, R2 = L - m[L.clip(0, n)], R - m[R.clip(0, n)]
        k = n - len(out)
        u = (L2 + R2) / 2 / k
        return norm.ppf(u.clip(0.3 / k, 1 - 0.3 / k)).astype(np.float32), (R2 - L2).astype(np.float32), k

    st = lambda c, k: np.where(c > 0, np.log(c.clip(1) / k * 200 + 0.1), -4.0).astype(np.float32)
    P = pos(z['N'])
    F = z['F'].astype(int)
    N2 = np.empty_like(z['N'])
    S2 = np.empty_like(z['N'])
    chk = []
    y = z['y'].astype(int)
    if ho:
        ev = [int(x) for x in z['ev']]
        E_ = fit_rows(t, ev[0], n, h, False, D)
        hold = np.unique(np.concatenate([fit_rows(t, k, n, h, False, D) for k in ev]))
        U = np.setdiff1d(np.arange(n), hold)
        rng = np.random.RandomState(5)
        PO = prod.halves_(t, 519, True)[1]
        ixd = pd.Series(np.arange(n), index=D.row_id.astype(str))
        fs = {}
    if ho:
        for f in np.unique(F):
            if f not in ev:
                fs[f] = (
                    fit_rows(t, f, n, h, False, D)
                    if f >= 0
                    else ixd.reindex(
                        PO.row_id.astype(str).values[
                            np.random.RandomState(820000 - 1 - f).permutation(len(PO))[:h]
                        ]
                    )
                    .dropna()
                    .astype(int)
                    .values
                )
        need = min(len(np.setdiff1d(U, A)) for A in fs.values())
        print(key, 'released donors', len(U), 'reference', need, 'rows', flush=True)
    for f in np.unique(F):
        w = np.where(F == f)[0]
        if ho:
            A = None if f in ev else fs[f]
            keep_ = rng.permutation(U if f in ev else np.setdiff1d(U, A))[:need]
            out = np.setdiff1d(np.arange(n), keep_)
        else:
            out = fit_rows(t, f, n, h, False, D)
            A = out
            out = np.random.RandomState(int(abs(f)) + 17).permutation(n)[:h] if out is None else out
        for j in range(len(nc)):
            a, c, k = table(j, out)
            N2[w, j] = a[P[w, j]]
            S2[w, j] = st(c[P[w, j]], k)
        g = w[np.isin(y[w], [4])]
        if len(g) and A is not None and not ho:
            inA = 0.0
            for j in range(len(nc)):
                c0 = table(j, np.setdiff1d(np.arange(n), A))[1]
                inA += (c0[P[g, j]] > 0).mean() / max(len(nc), 1)
            chk.append((f, inA))
    o = dict(N=N2, S=np.hstack([S2, (S2 > -4).mean(1, keepdims=True)]) if len(nc) else S2, C=z['C'], y=y, F=F)
    if ho:
        o.update(ev=z['ev'], fits=z['fits'])
    else:
        PT = pos(z['TN'])
        TN = np.empty((PASS,) + z['TN'].shape, np.float32)
        TS = np.empty_like(TN)
        r = np.random.RandomState(99)
        for p in range(PASS):
            out = r.permutation(n)[:h]
            for j in range(len(nc)):
                a, c, k = table(j, out)
                TN[p, :, j] = a[PT[:, j]]
                TS[p, :, j] = st(c[PT[:, j]], k)
        o.update(
            TN=TN,
            TS=np.concatenate([TS, (TS > -4).mean(2, keepdims=True)], 2) if len(nc) else TS,
            TC=z['TC'],
            rid=z['rid'],
            nT=z['nT'],
            lab=z['lab'],
            fits=z['fits'],
        )
    E, nm = feats(t, [(z['N'], z['C'])] + ([] if ho else [(z['TN'], z['TC'])]), False)
    if nm and ((F <= -5000) & (F > -6000)).any():
        R = np.load(f'{OUT}/{t}_rel.npz')
        PR_ = prep(t)
        ko = float(os.environ.get('KEEP', 0.2))
        assert [str(x) for x in R['names']] == [p[0] for p in PR_]
        for f in np.unique(F[(F <= -5000) & (F > -6000)]):
            q = np.random.RandomState(880000 - f - 5000).permutation(NU[1])[:h]
            q = q[q >= int(R['n']) + int(R['nt'])] - int(R['n']) - int(R['nt'])
            q = q[np.random.RandomState(890000 - f).rand(len(q)) > ko]
            w = np.where(F == f)[0]
            old = [p[6].copy() for p in PR_]
            for i, p in enumerate(PR_):
                e = R['W'][q, i]
                p[6][e[e >= 0]] = -60.0
            E[0][w] = feats(t, [(z['N'][w], z['C'][w])], False)[0][0]
            for p, l in zip(PR_, old):
                p[6][:] = l
    if nm and ((F <= -6000) & (F > -7000)).any():
        r = np.random.RandomState(77)
        for c in np.unique(y[(F <= -6000) & (F > -7000)]):
            w = np.where((F <= -6000) & (F > -7000) & (y == c))[0]
            q = np.where((F > -5000) & (y == c) & ~np.isin(F, z['ev'] if ho else []))[0]
            E[0][w] = E[0][r.choice(q, len(w))]
    if nm:
        o['M'] = E[0]
        o['names'] = np.array(nm)
    if nm and not ho:
        o['TM'] = E[1]
    np.savez(f'{OUT}/{key}_f.npz', **o)
    c = pd.DataFrame(chk, columns=['f', 'in']) if chk else pd.DataFrame(dict(f=[0], **{'in': [np.nan]}))
    kind = np.where(
        c.f >= 1000,
        'new',
        np.where(
            c.f >= 0,
            'old',
            np.where(
                c.f > -2000,
                'xr',
                np.where(
                    c.f > -4000, 'add', np.where(c.f > -5000, 'plus', np.where(c.f > -6000, 'rel', 'gen'))
                ),
            ),
        ),
    )
    print(
        key,
        'rows',
        len(y),
        'released',
        n,
        'fit',
        h,
        '| values of G4 rows found in their own fit set:',
        {a: round(float(c['in'][kind == a].mean()), 3) for a in sorted(set(kind))},
        '| value exists in the reference:',
        {
            f'G{g}': round(float((S2[y == g] > -4).mean()), 3)
            for g in range(1, 10)
            if (y == g).any() and len(nc)
        },
        *([] if ho or not len(nc) else ['test %.3f' % (TS[:, : int(z['nT'])] > -4).mean()]),
        f'{time.time()-t0:.0f}s',
        flush=True,
    )


if __name__ == '__main__':
    for key in _a[1].split(','):
        if os.path.exists(f'{OUT}/{key}_f.npz') and os.environ.get('FORCE') != '1':
            continue
        main(key)
