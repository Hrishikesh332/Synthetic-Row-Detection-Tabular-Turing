"""L_RARE was merged after generation (levels below 1 % of the rows), so a generator saw many small levels. Split it into pseudo-levels before fitting and merge it back afterwards."""

import numpy as np


def split_rare(A, cat, rs, top=0.009):
    A = A.copy()
    for c in cat:
        v = A[c].astype(str).values.astype(object)
        m = v == 'L_RARE'
        M = m.mean()
        if M <= top:
            A[c] = v
            continue
        r = 1 - top / M
        p = top * r ** np.arange(400)
        p /= p.sum()
        v[m] = ['L_RARE~%d' % i for i in rs.choice(400, m.sum(), p=p)]
        A[c] = v
    return A


def merge_rare(S, cat):
    S = S.copy()
    for c in cat:
        v = S[c].astype(str).values.astype(object)
        S[c] = ['L_RARE' if x.startswith('L_RARE~') else x for x in v]
    return S
