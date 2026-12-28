"""Generator 4 with categories coded as ordered numbers (order of the levels unknown = random per fit) against one-hot trees: share of rows whose combination of two linked category columns never occurs in the real rows, labelled rows against copies.
python out/g4code.py TABLES FITS WORKERS"""

import sys, os

A0 = sys.argv[1:]
sys.argv = ['x']
os.environ.update(FULL='1', EXACT='1', SEMP='out/preal_w2.pkl')
sys.path.insert(0, '.')
import numpy as np, pandas as pd, warnings

warnings.filterwarnings('ignore')
from common_i import load
from joblib import Parallel, delayed
from seqs import seq

_GR = {}


def setup(t):
    tr, te, fe, num, cat = load(t)
    num = list(num)
    cat = list(cat)
    R = tr[tr.label == 'real'].reset_index(drop=True)
    N = pd.read_pickle('out/ntab27.pkl')[t]
    h = int(round(np.average(np.asarray(N[0], float), weights=np.asarray(N[2], float)) / 4))
    return tr, R, num, cat, h


def shuffle_codes(A, cat, rs):
    """the levels get random names, so that the sorted names are a random order of the levels"""
    B = A.copy()
    inv = {}
    for c in cat:
        lv = np.unique(A[c].astype(str))
        p = rs.permutation(len(lv))
        m = {v: '%04d' % p[i] for i, v in enumerate(lv)}
        inv[c] = {w: v for v, w in m.items()}
        B[c] = A[c].astype(str).map(m)
    return B, inv


def fit(t, V, s):
    tr, R, num, cat, h = setup(t)
    rs = np.random.RandomState(1000 + s)
    fe = [c for c in tr.columns if c in num + cat]
    A = R[fe].iloc[rs.permutation(len(R))[: min(h, len(R) * 3 // 4)]].reset_index(drop=True)
    for c in cat:
        A[c] = A[c].astype(str)
    if V.get('rare'):
        from rare import split_rare

        A = split_rare(A, cat, rs)
    kw = {k: v for k, v in V.items() if k not in ('shuf', 'rare', 'fun')}
    fun = V.get('fun', 'seq')
    if fun != 'seq':
        inv = None
        B = A
        if V.get('shuf'):
            B, inv = shuffle_codes(A, cat, rs)
        n_ = int(os.environ.get('NGEN', '1300'))
        if fun == 'arf':
            from arfx import arfx

            S = arfx(B, num, cat, n_, rs, **{**dict(trees=30, leaf=10, iters=5), **kw})
        elif fun == 'sm':
            from sm import sm

            S = sm(B, num, cat, n_, rs, **kw)
        elif fun == 'pert':
            from g1pert import pert

            S = pert(B, num, cat, n_, rs, **kw)
        if inv:
            for c in cat:
                S[c] = S[c].map(inv[c])
        if V.get('rare'):
            from rare import merge_rare

            S = merge_rare(S, cat)
        if fun in ('sm', 'arf'):
            from tabturing.copies.grids import table_grids, round_to_grid

            if t not in _GR:
                _GR[t] = table_grids(t)
            S = round_to_grid(S, num, cat, _GR[t])
        return S[fe]
    if V.get('shuf'):
        B, inv = shuffle_codes(A, cat, rs)
        S = seq(B, num, cat, 2000, rs, **kw)
    else:
        S = seq(A, num, cat, 2000, rs, **kw)
        inv = None
    if inv:
        for c in cat:
            S[c] = S[c].map(inv[c])
    if V.get('rare'):
        from rare import merge_rare

        S = merge_rare(S, cat)
    return S[fe]


VAR = {
    'one-hot 20': dict(leaf=20, enc='onehot', order='rand'),
    'code 20': dict(leaf=20, enc='code', order='rand', shuf=True),
    'code 20 nat': dict(leaf=20, enc='code', order='nat', shuf=True),
    'code 10': dict(leaf=10, enc='code', order='rand', shuf=True),
    'code 5': dict(leaf=5, enc='code', order='rand', shuf=True),
    'code 5 nat': dict(leaf=5, enc='code', order='nat', shuf=True),
    'code 30': dict(leaf=30, enc='code', order='rand', shuf=True),
}


def novel(R, S, cat):
    """per row: number of category pairs whose combination never occurs among the real rows, only pairs where at least 98.5 % of held-out real rows are known; and the same restricted to levels with at least 5 % share in both columns"""
    o = np.zeros(len(S))
    f = np.zeros(len(S))
    h = len(R) // 2
    k = 0
    for i, a in enumerate(cat):
        for b in cat[i + 1 :]:
            kr = R[a].astype(str) + '|' + R[b].astype(str)
            known = set(kr)
            u = R[a].nunique() * R[b].nunique()
            if len(known) > 0.6 * u or (~kr[:h].isin(set(kr[h:]))).mean() > 0.015:
                continue
            k += 1
            ks = S[a].astype(str) + '|' + S[b].astype(str)
            n = ~ks.isin(known).values
            o += n
            sa = S[a].astype(str).map(R[a].astype(str).value_counts(normalize=True)).fillna(0).values
            sb = S[b].astype(str).map(R[b].astype(str).value_counts(normalize=True)).fillna(0).values
            f += n & (np.minimum(sa, sb) >= 0.05)
    return o, f, k


if __name__ == '__main__':
    for t in A0[0].split(','):
        tr, R, num, cat, h = setup(t)
        K = int(A0[1])
        L = tr[tr.label == 'G4']
        o, f, k = novel(R, L, cat) if len(L) else (np.zeros(1), np.zeros(1), 0)
        print(
            t,
            'hidden rows',
            h,
            'numbers',
            len(num),
            'categories',
            len(cat),
            'linked pairs',
            k,
            '| labelled G4: rows with an unknown pair %.3f, with two or more %.3f, frequent levels %.3f, mean number %.2f'
            % ((o > 0).mean(), (o > 1).mean(), (f > 0).mean(), o.mean()),
            flush=True,
        )
        J = [(v, s) for v in VAR for s in range(K)]
        X = Parallel(int(A0[2]))(delayed(fit)(t, VAR[v], s) for v, s in J)
        for v in VAR:
            q = [novel(R, x, cat) for (w, s), x in zip(J, X) if w == v]
            A = np.array([[(o > 0).mean(), (o > 1).mean(), (f > 0).mean(), o.mean()] for o, f, _ in q])
            print(
                '   %-12s' % v,
                'unknown pair %.3f (sd %.3f)  two or more %.3f  frequent levels %.3f (sd %.3f)  mean number %.2f'
                % (
                    A[:, 0].mean(),
                    A[:, 0].std(),
                    A[:, 1].mean(),
                    A[:, 2].mean(),
                    A[:, 2].std(),
                    A[:, 3].mean(),
                ),
                flush=True,
            )
