"""Base features of every row set of a split, cached: python feat.py KS WORKERS [TABLES] [NPER]  -> fx/{table}_[f]{k}.npz (X, cols, src, blown). src: R, H, L, test or the mechanism."""

import sys
from pool import *
import cde_prod
from prod import halves, FULL

ALL = ['G1a', 'G1b', 'G2', 'G3', 'G4', 'G5', 'G6a', 'G6c', 'G7', 'G8', 'G9']
FX = os.environ.get('FX', 'fx')
OLD = [m for m in os.environ.get('OLD', '').split(',') if m]


def kfold_matrix(t, ref, frames, K, seed):
    """Describe every row by one fold of the reference that does not contain it. Reference rows and all other rows go through exactly the same code (leaving a reference row out one at a time leaves a
    numeric fingerprint that a classifier finds). frames: list of (name, rows); ref: list of (frame index, row index) of the rows that form the reference.
    """
    Q = pd.concat([f for _, f in frames], ignore_index=True)
    st = np.cumsum([0] + [len(f) for _, f in frames])
    ri = np.concatenate([st[i] + np.asarray(ix) for i, ix in ref])
    rs = np.random.RandomState(seed)
    fo = rs.permutation(len(Q)) % K
    fo[ri] = rs.permutation(len(ri)) % K
    isr = np.zeros(len(Q), bool)
    isr[ri] = True
    out = None
    slow = lambda c: c.startswith('dep') or c.endswith('__dep') or c.endswith('__dl')
    keep = TF._dependency
    nr = np.where(~isr)[0]
    rr = np.where(isr)[0]
    info, X = matrix(t, Q.iloc[rr].reset_index(drop=True), [('Q', Q.iloc[nr].reset_index(drop=True))])
    cols = list(X.columns)
    out = np.full((len(Q), len(cols)), np.nan, np.float32)
    V = X.values.astype(np.float32)
    pt = info.part.values
    out[rr] = V[pt == 'R']
    out[nr] = V[pt == 'X']
    fast = [i for i, c in enumerate(cols) if not slow(c)]
    out[:, fast] = np.nan
    try:
        TF._dependency = lambda *a, **k: None
        for f in range(K):
            q = np.where(fo == f)[0]
            info, X = matrix(
                t,
                Q.iloc[np.where(isr & (fo != f))[0]].reset_index(drop=True),
                [('Q', Q.iloc[q].reset_index(drop=True))],
            )
            V = X.values[info.part.values == 'X'].astype(np.float32)
            c = list(X.columns)
            for i in fast:
                if cols[i] in c:
                    out[q, i] = V[:, c.index(cols[i])]
    finally:
        TF._dependency = keep
    return out, cols


def one(t, k, n=int(os.environ.get('NNEW', 700))):
    f = f'{FX}/{t}_{"f" if FULL else ""}{k}.npz'
    if os.path.exists(f):
        return
    t0 = time.time()
    tr, te, feats, num, cat = load(t)
    A, R, H = halves(t, k)
    L = tr[tr.label != 'real'].reset_index(drop=True)
    D = {m: cde_prod.rows(m, t, k, cat) for m in ALL}
    miss = [m for m in ALL if D[m] is None]
    D.update(
        {
            m: v.iloc[: int(os.environ.get('NOLD', 400))]
            for m in OLD
            for v in [cde_prod.rows(m, t, k, cat)]
            if v is not None
        }
    )
    if (
        miss
        and os.environ.get('MISSOK') != '2'
        and not (
            os.environ.get('MISSOK') == '1'
            and all(
                any(o[2:4] == m[:2] for o in D if o.startswith('o_') and D[o] is not None)
                or m == 'G6a'
                and D['G6c'] is not None
                for m in miss
            )
        )
    ):
        print('skip', t, k, 'missing', miss, flush=True)
        return
    D = {m: v for m, v in D.items() if v is not None}
    fr = (
        [('T_', te)]
        + ([('H', H)] if len(H) else [])
        + ([('L', L)] if len(L) else [])
        + [(m, D[m].iloc[:n]) for m in D]
    )
    sm = np.zeros(len(te), bool)
    if os.environ.get('SEM') == '1':
        from semi import sem_mask

        sm = sem_mask(t, k)
    KF = int(os.environ.get('KF', 0))
    if KF:
        fr = (
            [('R', R[feats]), ('test', te[feats])]
            + ([('A', A[feats])] if os.environ.get('WITHA') == '1' else [])
            + [(a, v[feats]) for a, v in fr[1:]]
        )
        Z, cols = kfold_matrix(
            t, [(0, np.arange(len(R))), (1, np.where(sm)[0])], fr, KF, 1000 * k + int(t[1:])
        )
        src = np.concatenate([[a] * len(v) for a, v in fr]).astype(str)
        bl = np.zeros(len(src), bool)
        for m in [x for x in ('G6a', 'G6c') if x in D and 'blown' in D[x].columns]:
            bl[src == m] = D[m].blown.values[:n].astype(bool)
        (np.savez_compressed if os.environ.get('ZIP') == '1' else np.savez)(
            f[:-4] + '_tmp.npz', X=Z, cols=np.array(cols), src=src, blown=bl, sem=sm
        )
        os.replace(f[:-4] + '_tmp.npz', f)
        print(t, k, Z.shape, f'{time.time()-t0:.0f}s', flush=True)
        return
    if os.environ.get('WITHA') == '1':
        fr.insert(1, ('A', A))
    if sm.any():
        fr[0] = ('T_', te[~sm])
        R = pd.concat([R, te[sm]], ignore_index=True)
    info, X = matrix(t, R, fr)
    part, lab = info.part.values, info.label.values
    r, q = part == 'R', part == 'X'
    V = X.values.astype(np.float32)
    n0 = r.sum() - sm.sum()
    VR, VQ = V[r], V[q]
    lq = lab[q]
    VT = np.zeros((len(te), V.shape[1]), np.float32)
    VT[sm] = VR[n0:]
    VT[~sm] = VQ[lq == 'T_']
    o = lq != 'T_'
    src = np.r_[['R'] * n0, ['test'] * len(te), lq[o]].astype(str)
    Z = np.concatenate([VR[:n0], VT, VQ[o]])
    bl = np.zeros(len(src), bool)
    for m in [x for x in ('G6a', 'G6c') if x in D and 'blown' in D[x].columns]:
        bl[src == m] = D[m].blown.values[:n].astype(bool)
    if os.environ.get('SMALL') == '1':
        w = src != 'R'
        Z, src, bl = Z[w], src[w], bl[w]
        big = ~(np.nanmax(np.abs(Z), 0) <= 64)
        np.savez_compressed(
            f[:-4] + '_tmp.npz',
            X16=Z[:, ~big].astype(np.float16),
            X32=Z[:, big],
            big=big,
            cols=np.array(list(X.columns)),
            src=src,
            blown=bl,
            sem=sm,
        )
        os.replace(f[:-4] + '_tmp.npz', f)
        print(t, k, Z.shape, 'large', big.sum(), f'{time.time()-t0:.0f}s', flush=True)
        return
    (np.savez_compressed if os.environ.get('ZIP') == '1' else np.savez)(
        f[:-4] + '_tmp.npz', X=Z, cols=np.array(list(X.columns)), src=src, blown=bl, sem=sm
    )
    os.replace(f[:-4] + '_tmp.npz', f)
    print(t, k, Z.shape, f'{time.time()-t0:.0f}s', flush=True)


if __name__ == '__main__':
    from joblib import Parallel, delayed

    os.makedirs(FX, exist_ok=True)
    T = sys.argv[3].split(',') if len(sys.argv) > 3 else TABLES
    Parallel(int(sys.argv[2]))(
        delayed(one)(t, k) for k in [int(x) for x in sys.argv[1].split(',')] for t in T
    )
    print('features done', flush=True)
