"""Rows of related tables as evidence. Several tables were cut from the same original data set, partly with the same rows. Every row of table t is compared with the real rows of its sibling tables (released real rows and likely-real test rows),
written in the columns, units and labels of t (maps from fam2.py). Copies of the generators are fitted on the A half, whose rows are found in the sibling as often as any other real row, so the simulation carries over unchanged.
SEM=1 WITHA=1 MISSOK=1 OLD=.. SIB=sib_a python sibf.py KS WORKERS TABLES   -> {SIB}/{table}_[f]{k}_a.pkl"""

import sys, os
from cooc import *
from exmap import near, tolr
import glob

SIB = os.environ.get('SIB', 'sib_a')
MAPS = os.environ.get('MAPS', 'out/fam2')


def maps(t, minrows=40):
    """siblings of t: list of (u, numeric maps (p,q,r,c,share), categorical maps (p,q,{label of u: label of t},share), number of shared rows)"""
    o = []
    for f in sorted(glob.glob(f'{MAPS}/*.pkl')):
        a, b = os.path.basename(f)[:-4].split('_')
        if t not in (a, b):
            continue
        M = pd.read_pickle(f)
        if len(M['I']) < minrows:
            continue
        if a == t:
            o.append((b, [(p, q, r, c, h) for p, q, r, c, h in M['num']], M['cat'], len(M['I'])))
        else:
            o.append(
                (
                    a,
                    [(q, p, 1 / r, -c / r, h) for p, q, r, c, h in M['num']],
                    [(q, p, {v: k for k, v in m.items()}, h) for p, q, m, h in M['cat']],
                    len(M['I']),
                )
            )
    return sorted(o, key=lambda x: -x[3])


def allrows(t, k, n=int(os.environ.get('NNEW', 700)), no=int(os.environ.get('NOLD', 400))):
    """same rows in the same order as feat.py / cooc.py"""
    if os.environ.get('ADDZ'):
        ky = f'{t}_{"f" if FULL else ""}{k}'
        ln = {a_: len(v) for a_, v in pd.read_pickle(f"{os.environ['OLDSIB']}/{ky}_a.pkl").items()}
        tr, te, fe, num, cat = load(t)
        A, R, H = halves(t, k)
        L = tr[tr.label != 'real'].reset_index(drop=True)
        B = {'test': te, 'A': A, 'H': H, 'L': L}
        fr = [('R', R)]
        for a_, m in ln.items():
            v = B[a_] if a_ in B else cde_prod.rows(a_, t, k, cat)
            assert v is not None and len(v) >= m, (t, k, a_)
            fr.append((a_, v.iloc[:m]))
        o_ = os.environ['ROWSA']
        os.environ['ROWSA'] = os.environ['ADDZ']
        try:
            fr += [
                ('z:' + a_, v)
                for a_ in os.environ.get('NEWS', 'G1a,G1b,G2').split(',')
                for v in [cde_prod.rows(a_, t, k, cat)]
                if v is not None
            ]
        finally:
            os.environ['ROWSA'] = o_
        return (
            pd.concat([x[fe] for _, x in fr], ignore_index=True),
            np.concatenate([[a_] * len(x) for a_, x in fr]).astype(str),
            L,
            fe,
            num,
        )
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
    return (
        pd.concat([x[fe] for _, x in fr], ignore_index=True),
        np.concatenate([[a] * len(x) for a, x in fr]).astype(str),
        L,
        fe,
        num,
    )


def outs(src):
    """{name in the file: name of the source}: everything except the reference, for renewed copies only these and the rows needed for checks"""
    u = list(dict.fromkeys(src))
    return (
        {a.replace('z:', ''): a for a in u if a.startswith('z:') or a in ('test', 'L', 'H')}
        if os.environ.get('ADDZ')
        else {a: a for a in u if a != 'R'}
    )


def codes(Q, S, nm, cm):
    """integer codes of the shared columns for the rows Q of t and the rows S of the sibling; values of S are snapped to equal values of Q"""
    CQ, CS = [], []
    for p, q, r, c, h in nm:
        v = Q[p].values.astype(float)
        ux, ix = np.unique(np.round(v, 6), return_inverse=True)
        z = S[q].values.astype(float) * r + c
        fin = np.isfinite(z)
        kk, dd = near(ux[np.isfinite(ux)], np.where(fin, z, 0))
        hit = fin & (dd < tolr(z) * 1.5)
        zz = np.round(z, 5)
        u2, i2 = np.unique(zz, return_inverse=True)
        CQ.append(ix)
        CS.append(np.where(hit, kk, len(ux) + i2))
    for p, q, m, h in cm:
        v = Q[p].astype(str).values
        w = S[q].astype(str).map(m)
        w = np.where(w.isna(), '?' + S[q].astype(str).values, w.astype(str).values)
        f, _ = pd.factorize(np.r_[v, w])
        CQ.append(f[: len(v)])
        CS.append(f[len(v) :])
    return np.stack(CQ, 1).astype(np.int64), np.stack(CS, 1).astype(np.int64)


def best(CQ, CS, share, self_=None, ref=None, twin=None):
    """best sibling row as 'the same original row': log likelihood ratio (value frequencies from the related rows and the reference rows `ref` of the own table only: counting the copies would make the values of the rows they were fitted on look common), agreeing / disagreeing columns, runner-up; then the best row for the columns that the best row leaves open"""
    n, d = CQ.shape
    N = len(CS)
    top = max(CQ.max(), CS.max()) + 1
    ref = np.ones(n, bool) if ref is None else ref
    f = np.stack(
        [
            (np.bincount(np.r_[CS[:, j], CQ[ref, j]], minlength=top)[CQ[:, j]] + (~ref)) / (N + ref.sum() + 1)
            for j in range(d)
        ],
        1,
    ).clip(1e-4, 0.95)
    h = np.clip(np.asarray(share), 0.05, 0.985)[None]
    g = np.log(h / f).astype(np.float32).clip(0, None)
    b = (np.log(1 - h + 0.01) - np.log(1 - f)).astype(np.float32).clip(None, 0)
    O = np.zeros((n, 8), np.float32)
    J = np.zeros(n, int)
    for s in range(0, n, 1200):
        q = slice(s, min(s + 1200, n))
        m = q.stop - s
        X = np.zeros((m, N), np.float32)
        K = np.zeros((m, N), np.int8)
        for j in range(d):
            e = CQ[q, j][:, None] == CS[:, j][None]
            X += np.where(e, g[q, j][:, None], b[q, j][:, None])
            K += e
        if twin is not None:
            z = np.where(twin[q] >= 0)[0]
            X[z, twin[q][z]] = -99
            K[z, twin[q][z]] = 0
        a = X.argmax(1)
        r = np.arange(m)
        O[q, 0] = X[r, a]
        O[q, 1] = K[r, a]
        O[q, 2] = d - K[r, a]
        J[q] = a
        X[r, a] = -99
        O[q, 3] = O[q, 0] - X.max(1)
        O[q, 4] = K.max(1)
        rest = CQ[q] != CS[a]
        Y = np.zeros((m, N), np.float32)
        K2 = np.zeros((m, N), np.int8)
        for j in range(d):
            e = (CQ[q, j][:, None] == CS[:, j][None]) & rest[:, j][:, None]
            Y += e * g[q, j][:, None]
            K2 += e
        if twin is not None:
            Y[z, twin[q][z]] = -1
        a2 = Y.argmax(1)
        O[q, 5] = Y[r, a2]
        O[q, 6] = K2[r, a2]
        O[q, 7] = (g[q] * ~rest).sum(1)
    return O, J


def one(t, k):
    f = f'{SIB}/{t}_{"f" if FULL else ""}{k}_a.pkl'
    if os.path.exists(f) and os.environ.get('FORCE') != '1':
        return
    U = maps(t)
    if not U:
        return
    from semi import sem_mask

    Q, src, L, fe, num = allrows(t, k)
    F = []
    tot = []
    for i, (u, nm, cm, ns) in enumerate(U):
        B, T, _, _, _ = load(u)
        S = B[B.label == 'real'].reset_index(drop=True)
        T = T[sem_mask(u, k)].reset_index(drop=True)
        d = len(nm) + len(cm)
        sh = [x[4] for x in nm] + [x[3] for x in cm]
        CQ, CS = codes(Q, pd.concat([S, T], ignore_index=True), nm, cm)
        ns_ = len(S)
        p = f's{i}_'
        O, _ = best(CQ, CS[:ns_], sh, ref=src == 'R')
        N = pd.DataFrame(O, columns=[p + x for x in 'llr eq ne gap eqmax rest resteq part'.split()])
        O2, _ = best(CQ, CS[ns_:], sh, ref=src == 'R')
        N2 = pd.DataFrame(O2[:, [0, 1, 3, 5]], columns=[p + x for x in 'tllr teq tgap trest'.split()])
        C = np.concatenate([CS, CQ])
        C = np.stack([pd.factorize(C[:, j])[0] for j in range(C.shape[1])], 1)
        isref = np.arange(len(C)) < len(CS)
        W = feats(C, isref, top=20).iloc[len(CS) :].reset_index(drop=True)
        W.columns = [p + c for c in W.columns]
        F += [N, N2, W]
        tot.append(np.maximum(O[:, 0], O2[:, 0]))
    X = pd.concat(F, axis=1)
    X['s_best'] = np.max(tot, 0)
    X['s_sum'] = np.sum([np.clip(x, -3, None) for x in tot], 0)
    X = X.astype(np.float32)
    os.makedirs(SIB, exist_ok=True)
    pd.to_pickle(
        {n_: X[src == a].reset_index(drop=True).astype(np.float16) for n_, a in outs(src).items()}, f
    )
    return t, k, [(u, len(nm), len(cm), ns) for u, nm, cm, ns in U], X.shape[1]


if __name__ == '__main__':
    from joblib import Parallel, delayed

    for r in Parallel(int(sys.argv[2]))(
        delayed(one)(t, int(k)) for t in sys.argv[3].split(',') for k in sys.argv[1].split(',')
    ):
        if r:
            print(r, flush=True)
