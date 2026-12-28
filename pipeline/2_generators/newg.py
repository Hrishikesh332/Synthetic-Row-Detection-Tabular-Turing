"""the corrected recipes of the generators 1 and 4 (28 Dec, evidence in out/g4ev.py, out/g1abs.py): generator 1 = one hidden row with rank noise of sd .032-.04 (normal, or uniform of the same sd) and categories redrawn with .18-.25; generator 4 = sequential trees with ordered category codes (random order of the levels), for part of the fits with the rare levels split up"""

import numpy as np, pandas as pd
from g1pert import pert
from seqs import seq
from rare import split_rare, merge_rare

_W = None


def w4(t):
    global _W
    if _W is None:
        _W = pd.read_pickle('out/g4w.pkl')
    w = _W.get(t)
    p = np.array([0.1, 0.45, 0.45])
    w = p if w is None else 0.5 * np.asarray(w) + 0.5 * p
    return w / w.sum()


def g1(A, num, cat, m, rs):
    u = rs.rand() < 0.4
    return pert(
        A,
        num,
        cat,
        m,
        rs,
        w=float(rs.uniform(0.032, 0.04)) * (3**0.5 if u else 1.0),
        shape='u' if u else 'g',
        eps=float(rs.uniform(0.18, 0.25)),
    )


def g4(A, num, cat, m, rs, w, leaf=20):
    v = rs.choice(3, p=w)
    if v == 0:
        return seq(A, num, cat, m, rs, order='rand', leaf=leaf, enc='onehot')
    B = A.copy()
    inv = {}
    for c in cat:
        B[c] = B[c].astype(str)
    if v == 2:
        B = split_rare(B, cat, rs)
    for c in cat:
        lv = np.unique(B[c].astype(str))
        p = rs.permutation(len(lv))
        q = {x: '%04d' % p[i] for i, x in enumerate(lv)}
        inv[c] = {b: a for a, b in q.items()}
        B[c] = B[c].astype(str).map(q)
    S = seq(B, num, cat, m, rs, order='rand', leaf=leaf, enc='code')
    for c in cat:
        S[c] = S[c].map(inv[c])
    return merge_rare(S, cat) if v == 2 else S
