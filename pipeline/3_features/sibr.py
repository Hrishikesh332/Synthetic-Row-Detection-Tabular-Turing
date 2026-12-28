"""Evidence from related tables with the exact maps of rfam.py (numbers matched on the coarser of the two grids, categories translated): the best related row as 'the same original row', what it leaves open, and the
exact co-occurrence of value pairs against the related table's rows. Every row of the split goes through the same calculation.
SEM=1 WITHA=1 MISSOK=1 OLD=.. SIB=sib_r python sibr.py KS WORKERS TABLES"""

import sys, glob, time
from rfam import tab, coarse, ncodes, catcodes, table_grids
from sibf import allrows, outs, best, feats, halves, FULL, SIB
from semi import sem_mask
from common_i import *

RF = os.environ.get('RFAM', 'out/rfam_use')


def maps(t):
    O = []
    for f in sorted(glob.glob(f'{RF}/*.pkl')):
        a, b = os.path.basename(f)[:-4].split('_')
        if t not in (a, b):
            continue
        M = pd.read_pickle(f)
        O.append((b if a == t else a, M['num'], M['cat'], len(M['I']), a == t))
    return sorted(O, key=lambda x: -x[3])


def ik(x, g):
    """integer code on the grid; values off the grid (some synthetic rows) get codes of their own"""
    g0, s = [float(v) for v in g[:2]]
    v = (x.astype(float) - g0) / s
    k = np.round(v)
    return np.where(np.isfinite(v) & (np.abs(v - k) > 0.1), v, k)


def trip(v, g):
    """(code, offset, step) on a grid, or (value, None, None)"""
    v = v.values.astype(float)
    return (
        (ik(v, g), float(g[0]), float(g[1]))
        if g
        and np.mean(
            np.abs((lambda w: w - np.round(w))(((v - float(g[0])) / float(g[1]))[np.isfinite(v)])) < 0.05
        )
        > 0.5
        else (v, None, None)
    )


def codes(Q, S, t, u, num, cat, fwd):
    """Q rows of t, S rows of u -> integer codes of the shared columns, equal = same original value"""
    GT, GU = table_grids(t), table_grids(u)
    CQ, CS, H, nm = [], [], [], []
    for a, b, fa, fb, d, sh, ch in num:
        p, q = (a, b) if fwd else (b, a)
        A_, B_ = trip(Q[p], GT.get(p)), trip(S[q], GU.get(q))
        x, y = ncodes(A_, B_, fa, fb, d) if fwd else ncodes(B_, A_, fa, fb, d)[::-1]
        f, _ = pd.factorize(
            np.round(np.r_[np.where(np.isfinite(x), x, -9e9), np.where(np.isfinite(y), y, -9e9)], 3)
        )
        CQ.append(f[: len(x)])
        CS.append(f[len(x) :])
        H.append(sh)
        nm.append(p)
    for a, b, m, sh, ch in cat:
        p, q = (a, b) if fwd else (b, a)
        v, w = catcodes(Q[p], S[q], m) if fwd else catcodes(S[q], Q[p], m)[::-1]
        f, _ = pd.factorize(np.r_[v, w])
        CQ.append(f[: len(v)])
        CS.append(f[len(v) :])
        H.append(sh)
        nm.append(p)
    return np.stack(CQ, 1).astype(np.int64), np.stack(CS, 1).astype(np.int64), H, nm


def one(t, k):
    f = f'{SIB}/{t}_{"f" if FULL else ""}{k}_a.pkl'
    if os.path.exists(f) and os.environ.get('FORCE') != '1':
        return
    U = maps(t)
    if not U:
        return
    Q, src, L, fe, _ = allrows(t, k)
    F = []
    tot = []
    t0 = time.time()
    tws = {}
    if os.environ.get('XV') == '1' and FULL and not 200 <= k < 300:
        import xrows

        q_ = xrows.extra(t, k, xrows.XN[t]) if t in xrows.XN else None
        if q_:
            v, vi, kp = q_
            w = np.where(src == 'A')[0][-len(vi) :]
            tws = {u_: np.where((v['u'][vi] == u_) & ~kp)[0] for u_ in set(v['u'])}
    for i, (u, nm, cm, ns, fwd) in enumerate(U):
        B, T, _, _, _ = load(u)
        S = B[B.label == 'real'].reset_index(drop=True)
        T = T[sem_mask(u, k)].reset_index(drop=True)
        CQ, CS, H, cols = codes(Q, pd.concat([S, T], ignore_index=True), t, u, nm, cm, fwd)
        ns_ = len(S)
        p = f's{i}_'
        tw = None
        if len(tws.get(u, [])):
            tw = np.full(len(Q), -1)
            tw[w[tws[u]]] = v['ui'][vi][tws[u]]
        O, _ = best(CQ, CS[:ns_], H, ref=src == 'R', twin=tw)
        N = pd.DataFrame(O, columns=[p + x for x in 'llr eq ne gap eqmax rest resteq part'.split()])
        O2, _ = best(CQ, CS[ns_:], H, ref=src == 'R')
        N2 = pd.DataFrame(O2[:, [0, 1, 3, 5]], columns=[p + x for x in 'tllr teq tgap trest'.split()])
        C = np.concatenate([CS, CQ])
        C = np.stack([pd.factorize(C[:, j])[0] for j in range(C.shape[1])], 1)
        isref = np.arange(len(C)) < len(CS)
        W = (
            feats(C, isref, top=20, twin=None if tw is None else np.r_[np.full(len(CS), -1), tw])
            .iloc[len(CS) :]
            .reset_index(drop=True)
        )
        W.columns = [p + c for c in W.columns]
        F += [N, N2, W]
        tot.append(np.maximum(O[:, 0], O2[:, 0]))
    X = pd.concat(F, axis=1)
    X['s_best'] = np.max(tot, 0)
    X['s_sum'] = np.sum([np.clip(x, -3, None) for x in tot], 0)
    X = X.astype(np.float32).clip(-6e4, 6e4)
    os.makedirs(SIB, exist_ok=True)
    pd.to_pickle(
        {n_: X[src == a].reset_index(drop=True).astype(np.float16) for n_, a in outs(src).items()}, f + '.tmp'
    )
    os.replace(f + '.tmp', f)
    return t, k, [(u, len(nm), len(cm), ns) for u, nm, cm, ns, _ in U], X.shape[1], f'{time.time()-t0:.0f}s'


if __name__ == '__main__':
    from joblib import Parallel, delayed
    import time

    for r in Parallel(int(sys.argv[2]))(
        delayed(one)(t, int(k)) for t in sys.argv[3].split(',') for k in sys.argv[1].split(',')
    ):
        if r:
            print(r, flush=True)
