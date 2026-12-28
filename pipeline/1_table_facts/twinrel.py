"""related rows written as rows of t (out/sctx, out/sctx2): which released row of t is the same original row?   twins(t) -> (rows with p > .9 as DataFrame of the feature columns, index of the twin among the released rows or -1)
Same original: equal in every category column that is compared and in all but SLACK of the number columns, at least one number with many different values among the equal ones (so that chance hits are rare)"""

import os, sys

sys.path.insert(0, '.')
from common_i import *

SRC = {
    'T36': 'sctx',
    'T23': 'sctx',
    'T06': 'sctx',
    'T03': 'sctx2',
    'T05': 'sctx2',
    'T11': 'sctx2',
    'T13': 'sctx2',
    'T16': 'sctx2',
    'T38': 'sctx2',
}


def codes_(A, B, num, cols):
    """equal values get equal numbers in both frames"""
    a = np.zeros((len(A), len(cols)), np.int64)
    b = np.zeros((len(B), len(cols)), np.int64)
    for j, c in enumerate(cols):
        x = (
            np.r_[A[c].astype(float).round(5).values, B[c].astype(float).round(5).values]
            if c in num
            else np.r_[A[c].astype(str).values, B[c].astype(str).values]
        )
        u = pd.factorize(x)[0]
        a[:, j], b[:, j] = u[: len(A)], u[len(A) :]
    return a, b


def twins(t, say=False):
    S = pd.read_pickle(f'out/{SRC[t]}/{t}.pkl')
    S = S[S._p > 0.9].reset_index(drop=True)
    tr, te, fe, num, cat = load(t)
    D = tr[tr.label == 'real'].reset_index(drop=True)
    a, b = codes_(S[fe], D[fe], num, fe)
    w = np.array([np.log2(D[c].astype(str).nunique()) for c in fe])
    info = np.array([-np.log2(((D[c].astype(str).value_counts(normalize=True)) ** 2).sum()) for c in fe])
    best = np.full(len(S), -1)
    sc = np.zeros(len(S))
    ne = np.zeros(len(S), int)
    for i in range(0, len(S), 400):
        e = a[i : i + 400, None] == b[None]
        s = (e * info).sum(2)
        k = s.argmax(1)
        r = np.arange(len(k))
        best[i : i + 400] = k
        sc[i : i + 400] = s[r, k]
        ne[i : i + 400] = e[r, k].sum(1)
    if say:
        c, _ = codes_(D[fe], D[fe], num, fe)
        z = np.zeros(len(D))
        zn = np.zeros(len(D), int)
        for i in range(0, len(D), 400):
            e = c[i : i + 400, None] == c[None]
            s = (e * info).sum(2)
            r = np.arange(len(s))
            s[r, i + r] = -1
            k = s.argmax(1)
            z[i : i + 400] = s[r, k]
            zn[i : i + 400] = e[r, k].sum(1)
        q = np.arange(0, info.sum() + 2, 2)
        print(t, 'columns', len(fe), 'bits in all', info.sum().round(1), 'rows', len(S))
        print('   bits  related', np.histogram(sc, q)[0].tolist())
        print('   bits  released', np.histogram(z, q)[0].tolist())
    return S, best, sc, info


if __name__ == '__main__':
    for t in SRC:
        twins(t, True)
